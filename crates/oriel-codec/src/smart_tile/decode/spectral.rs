//! The two passes of a tile sent low frequencies first.

use anyhow::{bail, Context, Result};

use crate::smart_tile::color::{ycbcr420_cfl_to_bgra_tile, ycbcr420_to_bgra_tile};
use crate::smart_tile::dct::{apply_inv_superblock_wht_dcs, idct_8x8, C4, ZIGZAG};
use crate::smart_tile::decode::dct::DctDecodeScratch;
use crate::smart_tile::decode::plane::read_coeff;
use crate::smart_tile::decode::tile::{TileAt, TileReader};
use crate::smart_tile::format::SPECTRAL_SPLIT;
use crate::smart_tile::loop_filter::deblock_and_sao_plane;
use crate::smart_tile::planes::{FullPlanes, Grid};

/// Cached Pass-1 quantized spectral base coefficients (`zi = 0..SPECTRAL_SPLIT`) for an Intra
/// tile awaiting Spectral Pass 2 (`MODE_FLAG_SPECTRAL_HF`).
pub(crate) struct DecoderSpectralTile {
    quality: u8,
    is_scc: bool,
    /// How much of the luma to add to Cb and Cr, for `is_scc`.
    chroma_from_luma: (i8, i8),
    /// Quantized Pass-1 coefficients (`(num_luma + 2 * num_chroma) * SPECTRAL_SPLIT` `i16`s).
    q_base: Vec<i16>,
}

impl TileReader<'_> {
    /// Decode a tile's low frequencies, and return them for `spectral_hf_tile`.
    pub(super) fn spectral_base_tile(
        &mut self,
        at: TileAt,
        is_scc: bool,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<DecoderSpectralTile> {
        let (quality, chroma_from_luma) = if is_scc {
            let weights = self.chroma_from_luma("MODE_DCT_SCC_INTRA spectral")?;
            (self.packet.quality, weights)
        } else {
            (self.tile_quality()?, (0, 0))
        };
        let (luma_q, chroma_q) = self.quant.tables(quality);
        let Grid { luma, chroma } = Grid::new(at.tw, at.th, 1);
        let blocks = luma.count() + 2 * chroma.count();
        let mut q_base = Vec::with_capacity(blocks * SPECTRAL_SPLIT);
        for (out, plane, quant) in [
            (&mut sc.full.recon.y[..], luma, luma_q),
            (&mut sc.full.recon.cb[..], chroma, chroma_q),
            (&mut sc.full.recon.cr[..], chroma, chroma_q),
        ] {
            decode_plane_spectral_base(
                self.packet.raw,
                &mut self.pos,
                out,
                plane.dim,
                plane.x,
                plane.y,
                quant,
                !is_scc,
                &mut q_base,
            )?;
        }
        let state = DecoderSpectralTile {
            quality,
            is_scc,
            chroma_from_luma,
            q_base,
        };
        state.show(at, &sc.full.recon, bgra, self.packet.size.0);
        Ok(state)
    }

    /// Decode the rest of a tile whose low frequencies came earlier, as `state`.
    pub(super) fn spectral_hf_tile(
        &mut self,
        at: TileAt,
        is_scc: bool,
        state: Option<DecoderSpectralTile>,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let (tx, ty) = (at.tx, at.ty);
        let scc = if is_scc { "SCC " } else { "" };
        let state = state.with_context(|| {
            format!("spectral HF {scc}tile ({tx}, {ty}) has no cached base state")
        })?;
        if state.is_scc != is_scc {
            let other = if is_scc { "non-SCC" } else { "SCC" };
            bail!("spectral HF {scc}tile ({tx}, {ty}) mismatched {other} base state");
        }
        let (luma_q, chroma_q) = self.quant.tables(state.quality);
        let Grid { luma, chroma } = Grid::new(at.tw, at.th, 1);
        let luma_len = luma.count() * SPECTRAL_SPLIT;
        let chroma_len = chroma.count() * SPECTRAL_SPLIT;
        if state.q_base.len() != luma_len + 2 * chroma_len {
            bail!("spectral HF {scc}tile ({tx}, {ty}) cache length mismatch");
        }
        let (base_y, base_c) = state.q_base.split_at(luma_len);
        let (base_cb, base_cr) = base_c.split_at(chroma_len);
        for (base, out, plane, quant) in [
            (base_y, &mut sc.full.recon.y[..], luma, luma_q),
            (base_cb, &mut sc.full.recon.cb[..], chroma, chroma_q),
            (base_cr, &mut sc.full.recon.cr[..], chroma, chroma_q),
        ] {
            decode_plane_spectral_hf(
                self.packet.raw,
                &mut self.pos,
                base,
                out,
                plane.dim,
                plane.x,
                plane.y,
                quant,
                !is_scc,
            )?;
        }
        state.show(at, &sc.full.recon, bgra, self.packet.size.0);
        Ok(())
    }
}

impl DecoderSpectralTile {
    fn show(&self, at: TileAt, recon: &FullPlanes, bgra: &mut [u8], width: u32) {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        if self.is_scc {
            let (acb, acr) = self.chroma_from_luma;
            ycbcr420_cfl_to_bgra_tile(y, cb, cr, None, acb, acr, bgra, width, x0, top, tw, th);
        } else {
            ycbcr420_to_bgra_tile(y, cb, cr, None, bgra, width, x0, top, tw, th);
        }
    }
}

/// Decode Spectral Pass 1 (`zi = 0..SPECTRAL_SPLIT`) for an Intra plane, storing the quantized
/// Pass-1 coefficients (with inverse-WHT'd DC) into `out_q_base` (`count * SPECTRAL_SPLIT` `i16`s)
/// and reconstructing the Pass-1 preview into `recon_plane`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_plane_spectral_base(
    data: &[u8],
    pos: &mut usize,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
    out_q_base: &mut Vec<i16>,
) -> Result<()> {
    let mut prev_dc = 0i32;
    let count = blocks_x * blocks_y;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    let mut dcs = [0i32; 64];
    let base_start = out_q_base.len();
    out_q_base.resize(base_start + count * SPECTRAL_SPLIT, 0);

    for i in 0..count {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        let dc_delta = read_coeff(data, pos)?;
        let dc = if in_sb && !((by & 1) == 0 && (bx & 1) == 0) {
            dc_delta
        } else {
            let v = prev_dc.saturating_add(dc_delta);
            prev_dc = v;
            v
        };
        dcs[i] = dc;

        if *pos >= data.len() {
            bail!("unexpected EOF reading spectral base DCT RLE token");
        }
        let first_tok = data[*pos];
        *pos += 1;
        if first_tok != 0 {
            let mut tok = first_tok;
            let mut zi = 1usize;
            loop {
                let run = (tok - 1) as usize;
                zi += run;
                if zi >= SPECTRAL_SPLIT {
                    bail!("spectral base DCT RLE run overflow");
                }
                let c = read_coeff(data, pos)?;
                out_q_base[base_start + i * SPECTRAL_SPLIT + zi] =
                    c.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                zi += 1;
                if zi >= SPECTRAL_SPLIT {
                    break;
                }
                if *pos >= data.len() {
                    bail!("unexpected EOF reading spectral base DCT RLE token");
                }
                tok = data[*pos];
                *pos += 1;
                if tok == 0 {
                    break;
                }
            }
        }
    }
    apply_inv_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);
    for (i, &dc) in dcs.iter().enumerate().take(count) {
        out_q_base[base_start + i * SPECTRAL_SPLIT] =
            dc.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let q_sl = &out_q_base
                [base_start + b_idx * SPECTRAL_SPLIT..base_start + (b_idx + 1) * SPECTRAL_SPLIT];
            let deq0 = (q_sl[0] as i32)
                .saturating_mul(quant[0])
                .clamp(-32_768, 32_768);
            let mut has_ac = false;
            let mut dequant = [0i32; 64];
            dequant[0] = deq0;
            for zi in 1..SPECTRAL_SPLIT {
                let c = q_sl[zi] as i32;
                if c != 0 {
                    has_ac = true;
                    let zz = ZIGZAG[zi];
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                }
            }
            if !has_ac {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
    Ok(())
}

/// Decode Spectral Pass 2 (`zi = SPECTRAL_SPLIT..64`) for an Intra plane, combining with
/// cached Pass-1 quantized coefficients `q_base` in the DCT domain for 100% bit-exact full IDCT.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_plane_spectral_hf(
    data: &[u8],
    pos: &mut usize,
    q_base: &[i16],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
) -> Result<()> {
    let count = blocks_x * blocks_y;
    if q_base.len() < count * SPECTRAL_SPLIT {
        bail!("spectral base cache size mismatch");
    }
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let q_sl = &q_base[b_idx * SPECTRAL_SPLIT..(b_idx + 1) * SPECTRAL_SPLIT];
            let deq0 = (q_sl[0] as i32)
                .saturating_mul(quant[0])
                .clamp(-32_768, 32_768);
            let mut has_ac = false;
            let mut dequant = [0i32; 64];
            dequant[0] = deq0;
            for zi in 1..SPECTRAL_SPLIT {
                let c = q_sl[zi] as i32;
                if c != 0 {
                    has_ac = true;
                    let zz = ZIGZAG[zi];
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                }
            }

            if *pos >= data.len() {
                bail!("unexpected EOF reading spectral HF DCT RLE token");
            }
            let first_tok = data[*pos];
            *pos += 1;
            if first_tok != 0 {
                has_ac = true;
                let mut tok = first_tok;
                let mut zi = SPECTRAL_SPLIT;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 64 {
                        bail!("spectral HF DCT RLE run overflow");
                    }
                    let zz = ZIGZAG[zi];
                    let c = read_coeff(data, pos)?;
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 64 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading spectral HF DCT RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }

            if !has_ac {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
    Ok(())
}
