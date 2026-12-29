//! Decoding planes of coefficients.

use anyhow::{bail, Result};

use crate::smart_tile::dct::{
    apply_inv_superblock_wht_dcs, iadst_8x8, idct_16x16, idct_16x8, idct_8x16, idct_8x8, C4,
    ZIGZAG, ZIGZAG_16, ZIGZAG_16X8, ZIGZAG_8X16,
};
use crate::smart_tile::format::{
    PLANE_MODE_ADST, PLANE_MODE_CBP, PLANE_MODE_DENSE, PLANE_MODE_PLANAR_FLAG, PLANE_MODE_TX16,
    PLANE_MODE_TX16X8, PLANE_MODE_TX8X16, PLANE_MODE_ZERO,
};
use crate::smart_tile::loop_filter::{
    deblock_16x16_plane, deblock_and_sao_plane, deblock_rect_plane,
};
use crate::smart_tile::predict::fill_planar_pred_64;

#[inline]
pub(super) fn read_coeff(data: &[u8], pos: &mut usize) -> Result<i32> {
    if *pos >= data.len() {
        bail!("unexpected EOF reading DCT coefficient");
    }
    let tag = data[*pos];
    *pos += 1;
    if tag == 0x80 {
        if *pos + 2 > data.len() {
            bail!("unexpected EOF reading i16 DCT coefficient");
        }
        let v = i16::from_le_bytes([data[*pos], data[*pos + 1]]) as i32;
        *pos += 2;
        Ok(v)
    } else {
        Ok(tag as i8 as i32)
    }
}

/// Decode a `PLANE_MODE_TX16` 64x64 luma plane (4x4 grid of 16x16 DCT blocks).
fn decode_plane_tx16(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
) -> Result<()> {
    if *pos + 2 > data.len() {
        bail!("unexpected EOF reading TX16 CBP bitmask");
    }
    let cbp = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
    *pos += 2;

    let mut prev_dc = 0i32;
    for by in 0..4usize {
        for bx in 0..4usize {
            let b_idx = by * 4 + bx;
            if (cbp & (1u16 << b_idx)) == 0 {
                if let Some(ref_p) = ref_plane {
                    for r in 0..16 {
                        let ro = (by * 16 + r) * 64 + bx * 16;
                        recon_plane[ro..ro + 16].copy_from_slice(&ref_p[ro..ro + 16]);
                    }
                } else {
                    for r in 0..16 {
                        let ro = (by * 16 + r) * 64 + bx * 16;
                        recon_plane[ro..ro + 16].fill(128);
                    }
                }
                continue;
            }
            let dc_delta = read_coeff(data, pos)?;
            let dc = prev_dc.saturating_add(dc_delta);
            prev_dc = dc;
            let mut dequant = [0i32; 256];
            dequant[0] = dc.saturating_mul(quant8[0]).clamp(-32_768, 32_768);
            if *pos >= data.len() {
                bail!("unexpected EOF reading TX16 RLE token");
            }
            let mut tok = data[*pos];
            *pos += 1;
            if tok != 0 {
                let mut zi = 1usize;
                loop {
                    if tok == 255 {
                        zi += 254;
                        if zi >= 256 {
                            bail!("TX16 RLE skip overflow");
                        }
                    } else {
                        let run = (tok - 1) as usize;
                        zi += run;
                        if zi >= 256 {
                            bail!("TX16 RLE run overflow");
                        }
                        let zz = ZIGZAG_16[zi];
                        let step = quant8[((zz >> 4) >> 1) * 8 + ((zz & 15) >> 1)];
                        let c = read_coeff(data, pos)?;
                        dequant[zz] = c.saturating_mul(step).clamp(-32_768, 32_768);
                        zi += 1;
                        if zi >= 256 {
                            break;
                        }
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading TX16 RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }
            let idct = idct_16x16(&dequant);
            if let Some(ref_p) = ref_plane {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        recon_plane[ro + c] = (ref_p[ro + c] + idct[r * 16 + c]).clamp(0, 255);
                    }
                }
            } else {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        recon_plane[ro + c] = (idct[r * 16 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    deblock_16x16_plane(recon_plane, quant8[0]);
    Ok(())
}

/// Decode a `PLANE_MODE_ADST` 64x64 luma plane (8x8 grid of 8x8 2D ADST blocks).
fn decode_plane_adst(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
) -> Result<()> {
    if *pos + 8 > data.len() {
        bail!("unexpected EOF reading ADST CBP bitmask");
    }
    let cbp = u64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos += 8;

    for by in 0..8usize {
        for bx in 0..8usize {
            let b_idx = by * 8 + bx;
            if (cbp & (1u64 << b_idx)) == 0 {
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let ro = (by * 8 + r) * 64 + bx * 8;
                        recon_plane[ro..ro + 8].copy_from_slice(&ref_p[ro..ro + 8]);
                    }
                } else {
                    for r in 0..8 {
                        let ro = (by * 8 + r) * 64 + bx * 8;
                        recon_plane[ro..ro + 8].fill(128);
                    }
                }
                continue;
            }
            let c0 = read_coeff(data, pos)?;
            let mut dequant = [0i32; 64];
            dequant[0] = c0.saturating_mul(quant8[0]).clamp(-32_768, 32_768);
            if *pos >= data.len() {
                bail!("unexpected EOF reading ADST AC token");
            }
            let mut tok = data[*pos];
            *pos += 1;
            if tok != 0 {
                let mut zi = 1usize;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 64 {
                        bail!("ADST RLE run overflow");
                    }
                    let zz = ZIGZAG[zi];
                    let v = read_coeff(data, pos)?;
                    dequant[zz] = v.saturating_mul(quant8[zz]).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 64 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading ADST AC token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }
            let inv = iadst_8x8(&dequant);
            if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        recon_plane[ro + c] = (ref_p[ro + c] + inv[r * 8 + c]).clamp(0, 255);
                    }
                }
            } else {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        recon_plane[ro + c] = (inv[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
    Ok(())
}

/// Decode a `PLANE_MODE_TX16X8` or `PLANE_MODE_TX8X16` 64x64 luma plane.
fn decode_plane_rect(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    is_16x8: bool,
) -> Result<()> {
    if *pos + 4 > data.len() {
        bail!("unexpected EOF reading rectangular TX CBP bitmask");
    }
    let cbp = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    let (bw, bh, nx, ny) = if is_16x8 {
        (16, 8, 4, 8)
    } else {
        (8, 16, 8, 4)
    };
    let zz_table = if is_16x8 { &ZIGZAG_16X8 } else { &ZIGZAG_8X16 };

    let mut prev_dc = 0i32;
    for by in 0..ny {
        for bx in 0..nx {
            let b_idx = by * nx + bx;
            if (cbp & (1u32 << b_idx)) == 0 {
                if let Some(ref_p) = ref_plane {
                    for r in 0..bh {
                        let ro = (by * bh + r) * 64 + bx * bw;
                        recon_plane[ro..ro + bw].copy_from_slice(&ref_p[ro..ro + bw]);
                    }
                } else {
                    for r in 0..bh {
                        let ro = (by * bh + r) * 64 + bx * bw;
                        recon_plane[ro..ro + bw].fill(128);
                    }
                }
                continue;
            }
            let dc_delta = read_coeff(data, pos)?;
            let dc = prev_dc.saturating_add(dc_delta);
            prev_dc = dc;
            let mut dequant = [0i32; 128];
            dequant[0] = dc.saturating_mul(quant8[0]).clamp(-32_768, 32_768);
            if *pos >= data.len() {
                bail!("unexpected EOF reading rectangular TX RLE token");
            }
            let mut tok = data[*pos];
            *pos += 1;
            if tok != 0 {
                let mut zi = 1usize;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 128 {
                        bail!("rectangular TX RLE run overflow");
                    }
                    let zz = zz_table[zi];
                    let step = if is_16x8 {
                        quant8[(zz >> 4) * 8 + ((zz & 15) >> 1)]
                    } else {
                        quant8[((zz >> 3) >> 1) * 8 + (zz & 7)]
                    };
                    let v = read_coeff(data, pos)?;
                    dequant[zz] = v.saturating_mul(step).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 128 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading rectangular TX RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
            }
            let idct = if is_16x8 {
                idct_16x8(&dequant)
            } else {
                idct_8x16(&dequant)
            };
            if let Some(ref_p) = ref_plane {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        recon_plane[ro + c] = (ref_p[ro + c] + idct[r * bw + c]).clamp(0, 255);
                    }
                }
            } else {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        recon_plane[ro + c] = (idct[r * bw + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    deblock_rect_plane(recon_plane, bw, bh, quant8[0]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_plane(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
) -> Result<()> {
    decode_plane_ext(
        data,
        pos,
        ref_plane,
        recon_plane,
        plane_dim,
        blocks_x,
        blocks_y,
        quant,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_plane_ext(
    data: &[u8],
    pos: &mut usize,
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
) -> Result<()> {
    if *pos >= data.len() {
        bail!("unexpected EOF reading DCT plane mode");
    }
    let raw_plane_mode = data[*pos];
    *pos += 1;
    let mut planar_buf = [0i32; 64 * 64];
    let (plane_mode, ref_plane) = if (raw_plane_mode & PLANE_MODE_PLANAR_FLAG) != 0 {
        if !apply_loop_filter
            || ref_plane.is_some()
            || plane_dim != 64
            || blocks_x != 8
            || blocks_y != 8
        {
            bail!("invalid PLANE_MODE_PLANAR_FLAG on non-64x64-Intra non-SCC plane");
        }
        if *pos + 4 > data.len() {
            bail!("unexpected EOF reading planar intra prediction corners");
        }
        fill_planar_pred_64(
            &mut planar_buf,
            data[*pos],
            data[*pos + 1],
            data[*pos + 2],
            data[*pos + 3],
        );
        *pos += 4;
        (
            raw_plane_mode & !PLANE_MODE_PLANAR_FLAG,
            Some(planar_buf.as_slice()),
        )
    } else {
        (raw_plane_mode, ref_plane)
    };
    let count = blocks_x * blocks_y;

    if plane_mode == PLANE_MODE_TX16 {
        if !apply_loop_filter || plane_dim != 64 || blocks_x != 8 || blocks_y != 8 {
            bail!("invalid PLANE_MODE_TX16 on non-64x64 non-SCC plane");
        }
        return decode_plane_tx16(data, pos, ref_plane, recon_plane, quant);
    }

    if plane_mode == PLANE_MODE_ADST {
        if !apply_loop_filter || plane_dim != 64 || blocks_x != 8 || blocks_y != 8 {
            bail!("invalid PLANE_MODE_ADST on non-64x64 non-SCC plane");
        }
        return decode_plane_adst(data, pos, ref_plane, recon_plane, quant);
    }

    if plane_mode == PLANE_MODE_TX16X8 || plane_mode == PLANE_MODE_TX8X16 {
        if !apply_loop_filter || plane_dim != 64 || blocks_x != 8 || blocks_y != 8 {
            bail!("invalid rectangular TX plane mode on non-64x64 non-SCC plane");
        }
        return decode_plane_rect(
            data,
            pos,
            ref_plane,
            recon_plane,
            quant,
            plane_mode == PLANE_MODE_TX16X8,
        );
    }

    if plane_mode == PLANE_MODE_ZERO {
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8]
                            .copy_from_slice(&ref_p[row_off..row_off + 8]);
                    }
                } else {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8].fill(128);
                    }
                }
            }
        }
        if apply_loop_filter {
            deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
        }
        return Ok(());
    }

    if plane_mode == PLANE_MODE_CBP {
        let mask_bytes = count.div_ceil(8);
        if *pos + mask_bytes > data.len() {
            bail!("unexpected EOF reading DCT CBP bitmask");
        }
        let mut cbp_bytes = [0u8; 8];
        cbp_bytes[..mask_bytes].copy_from_slice(&data[*pos..*pos + mask_bytes]);
        *pos += mask_bytes;
        let cbp = u64::from_le_bytes(cbp_bytes);
        if count < 64 && (cbp >> count) != 0 {
            bail!("DCT CBP bitmask sets bits beyond {count} blocks");
        }
        let mut prev_dc = 0i32;
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let b_idx = by * blocks_x + bx;
                if (cbp & (1u64 << b_idx)) == 0 {
                    if let Some(ref_p) = ref_plane {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            recon_plane[row_off..row_off + 8]
                                .copy_from_slice(&ref_p[row_off..row_off + 8]);
                        }
                    } else {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            recon_plane[row_off..row_off + 8].fill(128);
                        }
                    }
                    continue;
                }
                let dc_delta = read_coeff(data, pos)?;
                let dc = prev_dc.saturating_add(dc_delta);
                prev_dc = dc;
                let deq0 = dc.saturating_mul(quant[0]).clamp(-32_768, 32_768);
                if *pos >= data.len() {
                    bail!("unexpected EOF reading CBP DCT RLE token");
                }
                let first_tok = data[*pos];
                *pos += 1;
                if first_tok == 0 {
                    let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                    let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                    if let Some(ref_p) = ref_plane {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            for c in 0..8 {
                                let idx = row_off + c;
                                recon_plane[idx] = (ref_p[idx] + dc_spatial).clamp(0, 255);
                            }
                        }
                    } else {
                        let v = (dc_spatial + 128).clamp(0, 255);
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            recon_plane[row_off..row_off + 8].fill(v);
                        }
                    }
                } else {
                    let mut dequant = [0i32; 64];
                    dequant[0] = deq0;
                    let mut tok = first_tok;
                    let mut zi = 1usize;
                    loop {
                        let run = (tok - 1) as usize;
                        zi += run;
                        if zi >= 64 {
                            bail!("CBP DCT RLE run overflow");
                        }
                        let zz = ZIGZAG[zi];
                        let c = read_coeff(data, pos)?;
                        dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                        zi += 1;
                        if zi >= 64 {
                            break;
                        }
                        if *pos >= data.len() {
                            bail!("unexpected EOF reading CBP DCT RLE token");
                        }
                        tok = data[*pos];
                        *pos += 1;
                        if tok == 0 {
                            break;
                        }
                    }
                    let idct = idct_8x8(&dequant);
                    if let Some(ref_p) = ref_plane {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            for c in 0..8 {
                                let idx = row_off + c;
                                recon_plane[idx] = (ref_p[idx] + idct[r * 8 + c]).clamp(0, 255);
                            }
                        }
                    } else {
                        for r in 0..8 {
                            let row_off = (by * 8 + r) * plane_dim + bx * 8;
                            for c in 0..8 {
                                recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                            }
                        }
                    }
                }
            }
        }
        if apply_loop_filter {
            deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
        }
        return Ok(());
    }

    if plane_mode != PLANE_MODE_DENSE {
        bail!("unknown DCT plane mode: {plane_mode}");
    }

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    let mut ac_blocks: [std::mem::MaybeUninit<[i32; 64]>; 64] =
        [const { std::mem::MaybeUninit::uninit() }; 64];
    let mut has_ac = [false; 64];
    let mut dcs = [0i32; 64];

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
            bail!("unexpected EOF reading DCT RLE token");
        }
        let first_tok = data[*pos];
        *pos += 1;
        if first_tok != 0 {
            let blk = ac_blocks[i].write([0i32; 64]);
            has_ac[i] = true;
            let mut tok = first_tok;
            let mut zi = 1usize;
            loop {
                let run = (tok - 1) as usize;
                zi += run;
                if zi >= 64 {
                    bail!("DCT RLE run overflow");
                }
                let zz = ZIGZAG[zi];
                let c = read_coeff(data, pos)?;
                blk[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                zi += 1;
                if zi >= 64 {
                    break;
                }
                if *pos >= data.len() {
                    bail!("unexpected EOF reading DCT RLE token");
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

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let deq0 = dcs[b_idx].saturating_mul(quant[0]).clamp(-32_768, 32_768);
            if !has_ac[b_idx] {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            let idx = row_off + c;
                            recon_plane[idx] = (ref_p[idx] + dc_spatial).clamp(0, 255);
                        }
                    }
                } else {
                    let v = (dc_spatial + 128).clamp(0, 255);
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        recon_plane[row_off..row_off + 8].fill(v);
                    }
                }
            } else {
                let dequant = unsafe { ac_blocks[b_idx].assume_init_mut() };
                dequant[0] = deq0;
                let idct = idct_8x8(dequant);
                if let Some(ref_p) = ref_plane {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            let idx = row_off + c;
                            recon_plane[idx] = (ref_p[idx] + idct[r * 8 + c]).clamp(0, 255);
                        }
                    }
                } else {
                    for r in 0..8 {
                        let row_off = (by * 8 + r) * plane_dim + bx * 8;
                        for c in 0..8 {
                            recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                        }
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

/// Decodes only the `8x8` Inter-DCT blocks belonging to active `16x16` quadrants in `dirty_mask`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_plane_masked(
    data: &[u8],
    pos: &mut usize,
    ref_plane: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    sb_cols: usize,
    is_chroma: bool,
    dirty_mask: u16,
    quant: &[i32; 64],
) -> Result<()> {
    let mut prev_dc = 0i32;
    for by in 0..blocks_y {
        let sby = if is_chroma { by } else { by >> 1 };
        for bx in 0..blocks_x {
            let sbx = if is_chroma { bx } else { bx >> 1 };
            let sb_idx = sby * sb_cols + sbx;
            if (dirty_mask & (1u16 << sb_idx)) == 0 {
                continue;
            }
            let dc_delta = read_coeff(data, pos)?;
            let dc = prev_dc.saturating_add(dc_delta);
            prev_dc = dc;
            let deq0 = dc.saturating_mul(quant[0]).clamp(-32_768, 32_768);

            if *pos >= data.len() {
                bail!("unexpected EOF reading masked DCT RLE token");
            }
            let first_tok = data[*pos];
            *pos += 1;
            if first_tok == 0 {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + dc_spatial).clamp(0, 255);
                    }
                }
            } else {
                let mut dequant = [0i32; 64];
                dequant[0] = deq0;
                let mut tok = first_tok;
                let mut zi = 1usize;
                loop {
                    let run = (tok - 1) as usize;
                    zi += run;
                    if zi >= 64 {
                        bail!("masked DCT RLE run overflow");
                    }
                    let zz = ZIGZAG[zi];
                    let c = read_coeff(data, pos)?;
                    dequant[zz] = c.saturating_mul(quant[zz]).clamp(-32_768, 32_768);
                    zi += 1;
                    if zi >= 64 {
                        break;
                    }
                    if *pos >= data.len() {
                        bail!("unexpected EOF reading masked DCT RLE token");
                    }
                    tok = data[*pos];
                    *pos += 1;
                    if tok == 0 {
                        break;
                    }
                }
                let idct = idct_8x8(&dequant);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + idct[r * 8 + c]).clamp(0, 255);
                    }
                }
            }
        }
    }
    Ok(())
}
