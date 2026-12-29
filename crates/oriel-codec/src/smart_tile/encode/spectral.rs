//! Lossy tiles in two passes: the low frequencies first, the rest when there is time.

use crate::smart_tile::color::{ycbcr420_cfl_to_bgra_tile, ycbcr420_to_bgra_tile};
use crate::smart_tile::dct::{apply_fwd_superblock_wht_dcs, dct_8x8, idct_8x8, C4, ZIGZAG};
use crate::smart_tile::encode::plane::write_coeff;
use crate::smart_tile::format::{
    MODE_DCT_INTRA, MODE_DCT_SCC_INTRA, MODE_FLAG_SPECTRAL_HF, SPECTRAL_SPLIT,
};
use crate::smart_tile::loop_filter::deblock_and_sao_plane;
use crate::smart_tile::quant::{
    build_quant_table, quantize_div, BASE_CHROMA_QUANT, BASE_LUMA_QUANT,
};

/// Returns `true` iff natural 8x8 DCT index `k = row * 8 + col` belongs to Spectral Pass 1
/// (`ZIGZAG[0..SPECTRAL_SPLIT]`, which is the exact 4x4 upper-left triangle `row + col <= 3`).
#[inline]
const fn is_spectral_base_natural(k: usize) -> bool {
    ((k >> 3) + (k & 7)) <= 3
}

/// Serialize Spectral Pass 1 (`zi = 0..SPECTRAL_SPLIT`) for one quantized 8x8 block.
#[inline]
fn encode_rle_block_spectral_base(q_block: &[i32; 64], prev_dc: &mut i32, out: &mut Vec<u8>) {
    let dc = q_block[0];
    write_coeff(out, dc - *prev_dc);
    *prev_dc = dc;

    let mut last_nz = 0usize;
    for zi in (1..SPECTRAL_SPLIT).rev() {
        if q_block[ZIGZAG[zi]] != 0 {
            last_nz = zi;
            break;
        }
    }
    if last_nz == 0 {
        out.push(0); // EOB immediately
        return;
    }

    let mut zeros = 0u8;
    for zi in 1..=last_nz {
        let v = q_block[ZIGZAG[zi]];
        if v == 0 {
            zeros += 1;
        } else {
            out.push(zeros + 1);
            write_coeff(out, v);
            zeros = 0;
        }
    }
    if last_nz < SPECTRAL_SPLIT - 1 {
        out.push(0); // EOB
    }
}

/// Serialize Spectral Pass 2 (`zi = SPECTRAL_SPLIT..64`) for one quantized 8x8 block.
#[inline]
fn encode_rle_block_spectral_hf(q_block: &[i32; 64], out: &mut Vec<u8>) {
    let mut last_nz = 0usize;
    for zi in (SPECTRAL_SPLIT..64).rev() {
        if q_block[ZIGZAG[zi]] != 0 {
            last_nz = zi;
            break;
        }
    }
    if last_nz == 0 {
        out.push(0); // No HF coefficients in this block
        return;
    }

    let mut zeros = 0u8;
    for zi in SPECTRAL_SPLIT..=last_nz {
        let v = q_block[ZIGZAG[zi]];
        if v == 0 {
            zeros += 1;
        } else {
            out.push(zeros + 1);
            write_coeff(out, v);
            zeros = 0;
        }
    }
    if last_nz < 63 {
        out.push(0); // EOB
    }
}

/// Returns `true` if any packed GPU quantized block in `words` (`num_blocks * 32` `i32`s)
/// has a non-zero high-frequency coefficient (`zi in SPECTRAL_SPLIT..64`).
pub(crate) fn packed_blocks_have_hf(words: &[i32], num_blocks: usize) -> bool {
    for i in 0..num_blocks {
        let blk = &words[i * 32..i * 32 + 32];
        for (j, &w) in blk.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let k0 = j * 2;
            let k1 = k0 + 1;
            let wu = w as u32;
            if !is_spectral_base_natural(k0) && (wu & 0xFFFF) != 0 {
                return true;
            }
            if !is_spectral_base_natural(k1) && (wu >> 16) != 0 {
                return true;
            }
        }
    }
    false
}

/// Packs `q_blocks` (`count` blocks of `[i32; 64]`) into the GPU-compatible `i16x2` layout
/// (`count * 32` `i32` words) for compact `EncoderSpectralState` caching.
fn pack_qblocks_i16x2(q_blocks: &[[i32; 64]], out_words: &mut Vec<i32>) {
    out_words.reserve(q_blocks.len() * 32);
    for blk in q_blocks {
        for j in 0..32 {
            let q0 = blk[j * 2].clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u32;
            let q1 = blk[j * 2 + 1].clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16 as u32;
            out_words.push((q0 | (q1 << 16)) as i32);
        }
    }
}

/// Serialize Spectral Pass 1 (`zi = 0..SPECTRAL_SPLIT`) from packed `i16x2` blocks.
pub(crate) fn encode_plane_packed_spectral_base(
    words: &[i32],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    let count = blocks_x * blocks_y;
    let mut dcs = [0i32; 64];
    for (i, dc) in dcs.iter_mut().enumerate().take(count) {
        *dc = (words[i * 32] as u32 & 0xFFFF) as u16 as i16 as i32;
    }
    apply_fwd_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for (i, &dc) in dcs.iter().enumerate().take(count) {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        let mut zero_pred = 0i32;
        let pred = if in_sb && ((by & 1) != 0 || (bx & 1) != 0) {
            &mut zero_pred
        } else {
            &mut prev_dc
        };
        let blk = &words[i * 32..i * 32 + 32];
        let mut q = [0i32; 64];
        // Only unpack the 4 rows (`0..4`) that contain `is_spectral_base_natural(k)`.
        for j in 0..16 {
            let w = blk[j] as u32;
            q[j * 2] = (w & 0xFFFF) as u16 as i16 as i32;
            q[j * 2 + 1] = (w >> 16) as u16 as i16 as i32;
        }
        q[0] = dc;
        encode_rle_block_spectral_base(&q, pred, out);
    }
}

/// Serialize Spectral Pass 2 (`zi = SPECTRAL_SPLIT..64`) from cached packed `i16x2` blocks.
pub(crate) fn encode_plane_packed_spectral_hf(
    words: &[i32],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    let count = blocks_x * blocks_y;
    for i in 0..count {
        let blk = &words[i * 32..i * 32 + 32];
        let mut q = [0i32; 64];
        for (j, &w) in blk.iter().enumerate() {
            let wu = w as u32;
            q[j * 2] = (wu & 0xFFFF) as u16 as i16 as i32;
            q[j * 2 + 1] = (wu >> 16) as u16 as i16 as i32;
        }
        encode_rle_block_spectral_hf(&q, out);
    }
}

/// Forward-DCT + quantize a full Intra plane, reconstruct the **Pass-1 Spectral Base** (`zi < SPECTRAL_SPLIT`)
/// into `recon_plane`, and append the full quantized `i16x2` blocks (`0..64`) into `out_packed`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_intra_plane_spectral_pass1(
    cur_plane: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
    out_packed: &mut Vec<i32>,
) {
    let count = blocks_x * blocks_y;
    let mut q_blocks_uninit: [std::mem::MaybeUninit<[i32; 64]>; 64] =
        [const { std::mem::MaybeUninit::uninit() }; 64];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [0i32; 64];
            for r in 0..8 {
                let row_off = (by * 8 + r) * plane_dim + bx * 8;
                for c in 0..8 {
                    block[r * 8 + c] = cur_plane[row_off + c] - 128;
                }
            }
            let dct = dct_8x8(&block);
            let q_slot = q_blocks_uninit[by * blocks_x + bx].write([0i32; 64]);
            let mut dequant_base = [0i32; 64];
            let q0 = quantize_div(dct[0], quant[0]);
            q_slot[0] = q0;
            dequant_base[0] = (q0 * quant[0]).clamp(-32_768, 32_768);
            let mut has_base_ac = false;
            for i in 1..64 {
                let qv = quantize_div(dct[i], quant[i]);
                q_slot[i] = qv;
                if qv != 0 && is_spectral_base_natural(i) {
                    has_base_ac = true;
                    dequant_base[i] = (qv * quant[i]).clamp(-32_768, 32_768);
                }
            }
            if !has_base_ac {
                let col0 = dequant_base[0].wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let idct = idct_8x8(&dequant_base);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        recon_plane[row_off + c] = (idct[r * 8 + c] + 128).clamp(0, 255);
                    }
                }
            }
        }
    }
    let q_blocks_init =
        unsafe { std::slice::from_raw_parts(q_blocks_uninit.as_ptr() as *const [i32; 64], count) };
    pack_qblocks_i16x2(q_blocks_init, out_packed);
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
}

/// Reconstructs the exact full-DCT Intra plane (`zi = 0..64`) from cached packed `i16x2` blocks.
/// Used by the encoder on Spectral Pass 2 so encoder and decoder stay 100% bit-identical.
#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_plane_from_packed(
    words: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
) {
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let blk = &words[b_idx * 32..b_idx * 32 + 32];
            let q0 = (blk[0] as u32 & 0xFFFF) as u16 as i16 as i32;
            let deq0 = q0.saturating_mul(quant[0]).clamp(-32_768, 32_768);
            let ac_bits = blk[1..]
                .iter()
                .fold((blk[0] as u32) >> 16, |acc, &w| acc | w as u32);
            if ac_bits == 0 {
                let col0 = deq0.wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                let v = (dc_spatial + 128).clamp(0, 255);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    recon_plane[row_off..row_off + 8].fill(v);
                }
            } else {
                let mut dequant = [0i32; 64];
                dequant[0] = deq0;
                for (j, &w) in blk.iter().enumerate() {
                    let wu = w as u32;
                    let k0 = j * 2;
                    let k1 = k0 + 1;
                    if k0 > 0 {
                        let c0 = (wu & 0xFFFF) as u16 as i16 as i32;
                        if c0 != 0 {
                            dequant[k0] = c0.saturating_mul(quant[k0]).clamp(-32_768, 32_768);
                        }
                    }
                    let c1 = (wu >> 16) as u16 as i16 as i32;
                    if c1 != 0 {
                        dequant[k1] = c1.saturating_mul(quant[k1]).clamp(-32_768, 32_768);
                    }
                }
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
}

/// Cached full quantized 8x8 DCT blocks (`0..64`, packed `i16x2`) from Spectral Pass 1,
/// allowing Pass 2 (`MODE_FLAG_SPECTRAL_HF`) to emit `zi = SPECTRAL_SPLIT..64` with zero
/// extra forward DCT work on CPU or GPU.
pub(crate) struct EncoderSpectralTile {
    pub(super) quality: u8,
    pub(super) is_scc: bool,
    pub(super) alpha_cb: i8,
    pub(super) alpha_cr: i8,
    /// Packed `i16x2` quantized blocks (`(num_luma + 2 * num_chroma) * 32` `i32` words).
    pub(super) q_words: Vec<i32>,
}

/// Emit Spectral Pass 2 (`MODE_FLAG_SPECTRAL_HF`) for a cached tile and reconstruct its
/// bit-exact full-DCT pixels (`zi = 0..64`) into `dst_bgra` at `(dst_x0, dst_y0)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_and_reconstruct_spectral_hf_tile(
    state: &EncoderSpectralTile,
    tw: u32,
    th: u32,
    dst_bgra: &mut [u8],
    dst_w: u32,
    dst_x0: u32,
    dst_y0: u32,
    out: &mut Vec<u8>,
) {
    let mode = if state.is_scc {
        MODE_DCT_SCC_INTRA | MODE_FLAG_SPECTRAL_HF
    } else {
        MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_HF
    };
    out.push(mode);

    let luma_bx = (tw as usize).div_ceil(8);
    let luma_by = (th as usize).div_ceil(8);
    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
    let num_luma = luma_bx * luma_by;
    let num_chroma = chroma_bx * chroma_by;
    let luma_end = num_luma * 32;
    let cb_end = luma_end + num_chroma * 32;
    let cr_end = cb_end + num_chroma * 32;

    encode_plane_packed_spectral_hf(&state.q_words[..luma_end], luma_bx, luma_by, out);
    encode_plane_packed_spectral_hf(&state.q_words[luma_end..cb_end], chroma_bx, chroma_by, out);
    encode_plane_packed_spectral_hf(&state.q_words[cb_end..cr_end], chroma_bx, chroma_by, out);

    let luma_q = build_quant_table(&BASE_LUMA_QUANT, state.quality);
    let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, state.quality);
    let mut recon_y = [0i32; 64 * 64];
    let mut recon_cb = [0i32; 32 * 32];
    let mut recon_cr = [0i32; 32 * 32];
    let apply_loop_filter = !state.is_scc;
    reconstruct_intra_plane_from_packed(
        &state.q_words[..luma_end],
        &mut recon_y,
        64,
        luma_bx,
        luma_by,
        &luma_q,
        apply_loop_filter,
    );
    reconstruct_intra_plane_from_packed(
        &state.q_words[luma_end..cb_end],
        &mut recon_cb,
        32,
        chroma_bx,
        chroma_by,
        &chroma_q,
        apply_loop_filter,
    );
    reconstruct_intra_plane_from_packed(
        &state.q_words[cb_end..cr_end],
        &mut recon_cr,
        32,
        chroma_bx,
        chroma_by,
        &chroma_q,
        apply_loop_filter,
    );
    if state.is_scc {
        ycbcr420_cfl_to_bgra_tile(
            &recon_y,
            &recon_cb,
            &recon_cr,
            None,
            state.alpha_cb,
            state.alpha_cr,
            dst_bgra,
            dst_w,
            dst_x0,
            dst_y0,
            tw,
            th,
        );
    } else {
        ycbcr420_to_bgra_tile(
            &recon_y, &recon_cb, &recon_cr, None, dst_bgra, dst_w, dst_x0, dst_y0, tw, th,
        );
    }
}
