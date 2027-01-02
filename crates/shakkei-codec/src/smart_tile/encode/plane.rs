//! Coding planes of coefficients, and what the decoder will make of them.

use crate::smart_tile::dct::{
    adst_8x8, apply_fwd_superblock_wht_dcs, dct_16x16, dct_16x8, dct_8x16, dct_8x8, iadst_8x8,
    idct_16x16, idct_16x8, idct_8x16, idct_8x8, C4, ZIGZAG, ZIGZAG_16, ZIGZAG_16X8, ZIGZAG_8X16,
};
use crate::smart_tile::encode::choose::try_select_planar_intra_pred;
use crate::smart_tile::format::{
    PLANE_MODE_ADST, PLANE_MODE_CBP, PLANE_MODE_DENSE, PLANE_MODE_PLANAR_FLAG, PLANE_MODE_TX16,
    PLANE_MODE_TX16X8, PLANE_MODE_TX8X16, PLANE_MODE_ZERO,
};
use crate::smart_tile::loop_filter::{
    deblock_16x16_plane, deblock_and_sao_plane, deblock_rect_plane,
};
use crate::smart_tile::predict::fill_planar_pred_64;
use crate::smart_tile::quant::{quantize_div, quantize_div_deadzone};
use crate::smart_tile::simd::{self, try_avx2};

/// Write a quantized signed coefficient using 1 byte for `[-127, 127]` or 3 bytes (`0x80` + i16 LE).
#[inline]
pub(super) fn write_coeff(out: &mut Vec<u8>, v: i32) {
    if (-127..=127).contains(&v) {
        out.push(v as i8 as u8);
    } else {
        out.push(0x80);
        let clamped = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
}

/// Serialize one quantized 8x8 block (DC delta-coded against `prev_dc`, AC zero-run + EOB).
fn encode_rle_block(q_block: &[i32; 64], prev_dc: &mut i32, out: &mut Vec<u8>) {
    let dc = q_block[0];
    write_coeff(out, dc - *prev_dc);
    *prev_dc = dc;

    let flags = q_block.map(|v| u8::from(v != 0));
    let nonzero = flags.as_chunks::<8>().0.iter().rev().fold(0, |mask, &f| {
        // Gathers the lowest bit of each byte in the highest one.
        mask << 8 | u64::from_le_bytes(f).wrapping_mul(0x0102_0408_1020_4080) >> 56
    });
    write_runs(nonzero, |i| q_block[i], out);
}

/// Write the AC coefficients of a block: for each of those that are not zero its distance from
/// the one before, in zigzag order, and its value. The end is marked unless the last one is
/// there. Bit `i` of `nonzero` tells whether coefficient `i`, in natural order, is not zero.
#[inline(always)]
fn write_runs(nonzero: u64, value: impl Fn(usize) -> i32, out: &mut Vec<u8>) {
    let mut ac = nonzero & !1;
    let mut zigzag = 0u64;
    while ac != 0 {
        zigzag |= 1 << UNZIGZAG[ac.trailing_zeros() as usize];
        ac &= ac - 1;
    }
    let mut last = 0;
    while zigzag != 0 {
        let at = zigzag.trailing_zeros();
        zigzag &= zigzag - 1;
        out.push((at - last) as u8);
        write_coeff(out, value(ZIGZAG[at as usize]));
        last = at;
    }
    if last < 63 {
        out.push(0); // EOB
    }
}

/// Where in zigzag order each coefficient of an 8x8 block is.
const UNZIGZAG: [u8; 64] = {
    let mut table = [0; 64];
    let mut at = 0;
    while at < 64 {
        table[ZIGZAG[at]] = at as u8;
        at += 1;
    }
    table
};

/// Encode a 64x64 non-SCC luma plane using `TX_16x16` (4x4 grid of 16x16 integer DCT blocks
/// with a 16-bit CBP bitmask) and reconstruct into `recon_plane` bit-identically.
pub(crate) fn encode_and_reconstruct_plane_tx16(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    planar_corners: Option<[u8; 4]>,
    out: &mut Vec<u8>,
) {
    let mut q_blocks = [[0i32; 256]; 16];
    let mut cbp = 0u16;
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let noise_gate = if is_true_inter && quant8[0] >= 18 {
        2
    } else if is_true_inter && quant8[0] >= 10 {
        1
    } else {
        0
    };
    for by in 0..4usize {
        for bx in 0..4usize {
            let b_idx = by * 4 + bx;
            let mut block = [0i32; 256];
            if let Some(ref_p) = ref_plane {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        let mut d = cur_plane[ro + c] - ref_p[ro + c];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        block[r * 16 + c] = d;
                    }
                }
            } else {
                for r in 0..16 {
                    let ro = (by * 16 + r) * 64 + bx * 16;
                    for c in 0..16 {
                        block[r * 16 + c] = cur_plane[ro + c] - 128;
                    }
                }
            }
            let dct = dct_16x16(&block);
            let mut dequant = [0i32; 256];
            let mut any_nz = false;
            for r in 0..16 {
                for c in 0..16 {
                    let k = r * 16 + c;
                    let step = quant8[(r >> 1) * 8 + (c >> 1)];
                    let qv = if is_true_inter && quant8[0] >= 7 && k > 0 {
                        quantize_div_deadzone(dct[k], step)
                    } else {
                        quantize_div(dct[k], step)
                    };
                    q_blocks[b_idx][k] = qv;
                    if qv != 0 {
                        any_nz = true;
                        dequant[k] = qv.saturating_mul(step).clamp(-32_768, 32_768);
                    }
                }
            }
            if any_nz {
                cbp |= 1u16 << b_idx;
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
            } else if let Some(ref_p) = ref_plane {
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
        }
    }

    if cbp == 0 && planar_corners.is_none() {
        out.push(PLANE_MODE_ZERO);
        deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
        return;
    }

    let flag = if planar_corners.is_some() {
        PLANE_MODE_PLANAR_FLAG
    } else {
        0
    };
    out.push(PLANE_MODE_TX16 | flag);
    if let Some(corners) = planar_corners {
        out.extend_from_slice(&corners);
    }
    out.extend_from_slice(&cbp.to_le_bytes());

    let mut prev_dc = 0i32;
    for (b_idx, qb) in q_blocks.iter().enumerate() {
        if (cbp & (1u16 << b_idx)) == 0 {
            continue;
        }
        let dc = qb[0];
        write_coeff(out, dc - prev_dc);
        prev_dc = dc;

        let mut last_nz = 0usize;
        for zi in (1..256).rev() {
            if qb[ZIGZAG_16[zi]] != 0 {
                last_nz = zi;
                break;
            }
        }
        if last_nz == 0 {
            out.push(0);
            continue;
        }
        let mut zeros = 0usize;
        for zi in 1..=last_nz {
            let v = qb[ZIGZAG_16[zi]];
            if v == 0 {
                zeros += 1;
            } else {
                while zeros >= 254 {
                    out.push(255); // skip 254 zeros
                    zeros -= 254;
                }
                out.push((zeros + 1) as u8);
                write_coeff(out, v);
                zeros = 0;
            }
        }
        if last_nz < 255 {
            out.push(0);
        }
    }
    deblock_16x16_plane(recon_plane, quant8[0]);
}

/// Encode and reconstruct a 64x64 luma plane using 8x8 2D `ADST` (`PLANE_MODE_ADST`).
pub(crate) fn encode_and_reconstruct_plane_adst(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    planar_corners: Option<[u8; 4]>,
    out: &mut Vec<u8>,
) {
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let noise_gate = if is_true_inter && quant8[0] >= 18 {
        2
    } else if is_true_inter && quant8[0] >= 10 {
        1
    } else {
        0
    };
    let mut cbp = 0u64;
    let mut q_blocks = [[0i32; 64]; 64];
    for by in 0..8usize {
        for bx in 0..8usize {
            let b_idx = by * 8 + bx;
            let mut blk = [0i32; 64];
            if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        let mut d = cur_plane[ro + c] - ref_p[ro + c];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        blk[r * 8 + c] = d;
                    }
                }
            } else {
                for r in 0..8 {
                    let ro = (by * 8 + r) * 64 + bx * 8;
                    for c in 0..8 {
                        blk[r * 8 + c] = cur_plane[ro + c] - 128;
                    }
                }
            }
            let tr = adst_8x8(&blk);
            let mut any_nz = false;
            let mut dequant = [0i32; 64];
            for k in 0..64 {
                let step = quant8[k];
                let qv = if is_true_inter && quant8[0] >= 7 && k > 0 {
                    quantize_div_deadzone(tr[k], step)
                } else {
                    quantize_div(tr[k], step)
                };
                q_blocks[b_idx][k] = qv;
                if qv != 0 {
                    any_nz = true;
                    dequant[k] = qv.saturating_mul(step).clamp(-32_768, 32_768);
                }
            }
            if any_nz {
                cbp |= 1u64 << b_idx;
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
            } else if let Some(ref_p) = ref_plane {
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
        }
    }

    if cbp == 0 && planar_corners.is_none() {
        out.push(PLANE_MODE_ZERO);
        deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
        return;
    }

    let flag = if planar_corners.is_some() {
        PLANE_MODE_PLANAR_FLAG
    } else {
        0
    };
    out.push(PLANE_MODE_ADST | flag);
    if let Some(corners) = planar_corners {
        out.extend_from_slice(&corners);
    }
    out.extend_from_slice(&cbp.to_le_bytes());

    // DST-VII (ADST) has no DC basis, so code qb[0] directly (zero-centered) instead of prev_dc delta.
    for (b_idx, qb) in q_blocks.iter().enumerate() {
        if (cbp & (1u64 << b_idx)) == 0 {
            continue;
        }
        let mut zero_dc = 0i32;
        encode_rle_block(qb, &mut zero_dc, out);
    }
    deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
}

/// Encode and reconstruct a 64x64 luma plane using rectangular `16x8` or `8x16` DCT
/// (`PLANE_MODE_TX16X8` when `is_16x8 == true`, `PLANE_MODE_TX8X16` when `false`).
pub(crate) fn encode_and_reconstruct_plane_rect(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    quant8: &[i32; 64],
    planar_corners: Option<[u8; 4]>,
    is_16x8: bool,
    out: &mut Vec<u8>,
) {
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let noise_gate = if is_true_inter && quant8[0] >= 18 {
        2
    } else if is_true_inter && quant8[0] >= 10 {
        1
    } else {
        0
    };
    let (bw, bh, nx, ny) = if is_16x8 {
        (16, 8, 4, 8)
    } else {
        (8, 16, 8, 4)
    };
    let zz_table = if is_16x8 { &ZIGZAG_16X8 } else { &ZIGZAG_8X16 };
    let mut cbp = 0u32;
    let mut q_blocks = [[0i32; 128]; 32];

    for by in 0..ny {
        for bx in 0..nx {
            let b_idx = by * nx + bx;
            let mut blk = [0i32; 128];
            if let Some(ref_p) = ref_plane {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        let mut d = cur_plane[ro + c] - ref_p[ro + c];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        blk[r * bw + c] = d;
                    }
                }
            } else {
                for r in 0..bh {
                    let ro = (by * bh + r) * 64 + bx * bw;
                    for c in 0..bw {
                        blk[r * bw + c] = cur_plane[ro + c] - 128;
                    }
                }
            }
            let dct = if is_16x8 {
                dct_16x8(&blk)
            } else {
                dct_8x16(&blk)
            };
            let mut any_nz = false;
            let mut dequant = [0i32; 128];
            for r in 0..bh {
                for c in 0..bw {
                    let k = r * bw + c;
                    let step = if is_16x8 {
                        quant8[r * 8 + (c >> 1)]
                    } else {
                        quant8[(r >> 1) * 8 + c]
                    };
                    let qv = if is_true_inter && quant8[0] >= 7 && k > 0 {
                        quantize_div_deadzone(dct[k], step)
                    } else {
                        quantize_div(dct[k], step)
                    };
                    q_blocks[b_idx][k] = qv;
                    if qv != 0 {
                        any_nz = true;
                        dequant[k] = qv.saturating_mul(step).clamp(-32_768, 32_768);
                    }
                }
            }
            if any_nz {
                cbp |= 1u32 << b_idx;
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
            } else if let Some(ref_p) = ref_plane {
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
        }
    }

    if cbp == 0 && planar_corners.is_none() {
        out.push(PLANE_MODE_ZERO);
        deblock_and_sao_plane(recon_plane, 64, 8, 8, quant8[0]);
        return;
    }

    let flag = if planar_corners.is_some() {
        PLANE_MODE_PLANAR_FLAG
    } else {
        0
    };
    let mode = if is_16x8 {
        PLANE_MODE_TX16X8
    } else {
        PLANE_MODE_TX8X16
    };
    out.push(mode | flag);
    if let Some(corners) = planar_corners {
        out.extend_from_slice(&corners);
    }
    out.extend_from_slice(&cbp.to_le_bytes());

    let mut prev_dc = 0i32;
    for (b_idx, qb) in q_blocks.iter().enumerate() {
        if (cbp & (1u32 << b_idx)) == 0 {
            continue;
        }
        let dc = qb[0];
        write_coeff(out, dc - prev_dc);
        prev_dc = dc;
        let mut last_nz = 0usize;
        for zi in (1..128).rev() {
            if qb[zz_table[zi]] != 0 {
                last_nz = zi;
                break;
            }
        }
        if last_nz == 0 {
            out.push(0);
            continue;
        }
        let mut zeros = 0usize;
        for zi in 1..=last_nz {
            let v = qb[zz_table[zi]];
            if v == 0 {
                zeros += 1;
            } else {
                out.push((zeros + 1) as u8);
                write_coeff(out, v);
                zeros = 0;
            }
        }
        if last_nz < 127 {
            out.push(0);
        }
    }
    deblock_rect_plane(recon_plane, bw, bh, quant8[0]);
}

#[inline]
pub(crate) fn encode_plane_qblocks(
    q_blocks: &mut [[i32; 64]],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    let count = blocks_x * blocks_y;
    let mut cbp = 0u64;
    for (i, blk) in q_blocks.iter().enumerate().take(count) {
        if blk.iter().any(|&v| v != 0) {
            cbp |= 1u64 << i;
        }
    }
    if cbp == 0 {
        out.push(PLANE_MODE_ZERO);
        return;
    }
    let mask_bytes = count.div_ceil(8);
    let zero_blocks = count - cbp.count_ones() as usize;
    if zero_blocks * 2 > mask_bytes {
        out.push(PLANE_MODE_CBP);
        out.extend_from_slice(&cbp.to_le_bytes()[..mask_bytes]);
        let mut prev_dc = 0i32;
        for (i, blk) in q_blocks.iter().enumerate().take(count) {
            if (cbp & (1u64 << i)) != 0 {
                encode_rle_block(blk, &mut prev_dc, out);
            }
        }
        return;
    }

    out.push(PLANE_MODE_DENSE);
    let mut dcs = [0i32; 64];
    for i in 0..count {
        dcs[i] = q_blocks[i][0];
    }
    apply_fwd_superblock_wht_dcs(&mut dcs[..count], blocks_x, blocks_y);

    let mut prev_dc = 0i32;
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for i in 0..count {
        let by = i / blocks_x;
        let bx = i % blocks_x;
        let in_sb = by < sb_y * 2 && bx < sb_x * 2;
        if in_sb && (by & 1) == 0 && (bx & 1) == 0 {
            let dc = dcs[i];
            q_blocks[i][0] = dc;
            encode_rle_block(&q_blocks[i], &mut prev_dc, out);
        } else if in_sb {
            // Superblock WHT detail coefficient (w01, w10, w11) is already zero-centered!
            let mut zero_pred = 0i32;
            q_blocks[i][0] = dcs[i];
            encode_rle_block(&q_blocks[i], &mut zero_pred, out);
        } else {
            let dc = dcs[i];
            q_blocks[i][0] = dc;
            encode_rle_block(&q_blocks[i], &mut prev_dc, out);
        }
    }
}

/// For each block of 64 coefficients, two in each word, which of them are not zero.
pub(crate) fn nonzero_packed(blocks: &[[i32; 32]], masks: &mut [u64]) {
    try_avx2!(nonzero_packed(blocks, masks));
    simd::nonzero_packed_scalar(blocks, masks);
}

/// Like [`encode_plane_qblocks`], but reads blocks straight from the GPU's packed layout (32 words
/// per block, two `i16` coefficients per word in natural order) and emits identical bytes.
/// Finds the coefficients that are not zero in one scan, and visits only those.
pub(crate) fn encode_plane_packed(
    words: &[i32],
    blocks_x: usize,
    blocks_y: usize,
    out: &mut Vec<u8>,
) {
    #[inline(always)]
    fn write_rle_packed(blk: &[i32], nonzero: u64, dc: i32, prev_dc: &mut i32, out: &mut Vec<u8>) {
        out.reserve(256);
        write_coeff(out, dc - *prev_dc);
        *prev_dc = dc;
        let value = |i: usize| i32::from((blk[i >> 1] as u32 >> ((i & 1) << 4)) as i16);
        write_runs(nonzero, value, out);
    }

    let count = blocks_x * blocks_y;
    let mut cbp = 0u64;
    let mut nonzero = [0u64; 64];
    nonzero_packed(words[..count * 32].as_chunks().0, &mut nonzero);
    for (i, &nonzero) in nonzero.iter().enumerate() {
        cbp |= u64::from(nonzero != 0) << i;
    }
    if cbp == 0 {
        out.push(PLANE_MODE_ZERO);
        return;
    }
    let mask_bytes = count.div_ceil(8);
    let zero_blocks = count - cbp.count_ones() as usize;
    if zero_blocks * 2 > mask_bytes {
        out.push(PLANE_MODE_CBP);
        out.extend_from_slice(&cbp.to_le_bytes()[..mask_bytes]);
        let mut prev_dc = 0i32;
        let mut rem = cbp;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            let bit = 1u64 << i;
            rem &= !bit;
            let blk = &words[i * 32..i * 32 + 32];
            let dc = (blk[0] as u32 & 0xFFFF) as u16 as i16 as i32;
            if nonzero[i] & !1 == 0 {
                write_coeff(out, dc - prev_dc);
                prev_dc = dc;
                out.push(0);
            } else {
                write_rle_packed(blk, nonzero[i], dc, &mut prev_dc, out);
            }
        }
        return;
    }

    out.push(PLANE_MODE_DENSE);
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
        // Superblock WHT detail coefficients (w01, w10, w11) are already zero-centered.
        let mut zero_pred = 0i32;
        let pred = if in_sb && ((by & 1) != 0 || (bx & 1) != 0) {
            &mut zero_pred
        } else {
            &mut prev_dc
        };
        let blk = &words[i * 32..i * 32 + 32];
        if nonzero[i] & !1 == 0 {
            write_coeff(out, dc - *pred);
            *pred = dc;
            out.push(0); // EOB immediately
        } else {
            write_rle_packed(blk, nonzero[i], dc, pred, out);
        }
    }
}

/// Encode a single plane (`plane_w x plane_w`, 64 or 32) of 8x8 DCT blocks and reconstruct
/// the exact decoded plane in-place (into `recon_plane`) so encoder and decoder stay bit-identical.
pub(crate) fn encode_and_reconstruct_plane_ext(
    cur_plane: &[i32],
    ref_plane: Option<&[i32]>,
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    quant: &[i32; 64],
    apply_loop_filter: bool,
    out: &mut Vec<u8>,
) {
    let mut planar_buf = [0i32; 64 * 64];
    let (eff_ref, planar_corners) = if ref_plane.is_none()
        && apply_loop_filter
        && plane_dim == 64
        && blocks_x == 8
        && blocks_y == 8
    {
        if let Some(corners) = try_select_planar_intra_pred(cur_plane) {
            fill_planar_pred_64(
                &mut planar_buf,
                corners[0],
                corners[1],
                corners[2],
                corners[3],
            );
            (Some(planar_buf.as_slice()), Some(corners))
        } else {
            (None, None)
        }
    } else {
        (ref_plane, None)
    };
    let ref_plane = eff_ref;
    let is_true_inter = ref_plane.is_some() && planar_corners.is_none();
    let use_deadzone = is_true_inter && apply_loop_filter && quant[0] >= 7;
    let noise_gate = if use_deadzone && quant[0] >= 18 {
        2
    } else if use_deadzone && quant[0] >= 10 {
        1
    } else {
        0
    };
    let mode_pos = out.len();
    let count = blocks_x * blocks_y;
    let mut q_blocks = [[0i32; 64]; 64];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [0i32; 64];
            if let Some(ref_p) = ref_plane {
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        let mut d = cur_plane[idx] - ref_p[idx];
                        if noise_gate > 0 && d.abs() <= noise_gate {
                            d = 0;
                        }
                        block[r * 8 + c] = d;
                    }
                }
            } else {
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        block[r * 8 + c] = cur_plane[row_off + c] - 128;
                    }
                }
            }
            let dct = dct_8x8(&block);
            let q_slot = &mut q_blocks[by * blocks_x + bx];
            let mut dequant = [0i32; 64];
            let q0 = quantize_div(dct[0], quant[0]);
            q_slot[0] = q0;
            dequant[0] = q0 * quant[0];
            let mut has_ac = false;
            for i in 1..64 {
                let qv = if use_deadzone {
                    quantize_div_deadzone(dct[i], quant[i])
                } else {
                    quantize_div(dct[i], quant[i])
                };
                q_slot[i] = qv;
                if qv != 0 {
                    has_ac = true;
                    dequant[i] = qv * quant[i];
                }
            }

            if !has_ac {
                let col0 = dequant[0].wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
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
    let q_blocks = &mut q_blocks[..count];
    if let Some(corners) = planar_corners {
        let mut tmp_plane = Vec::with_capacity(256);
        encode_plane_qblocks(q_blocks, blocks_x, blocks_y, &mut tmp_plane);
        debug_assert!(!tmp_plane.is_empty());
        out.push(tmp_plane[0] | PLANE_MODE_PLANAR_FLAG);
        out.extend_from_slice(&corners);
        out.extend_from_slice(&tmp_plane[1..]);
    } else {
        let _ = mode_pos;
        encode_plane_qblocks(q_blocks, blocks_x, blocks_y, out);
    }
    if apply_loop_filter {
        deblock_and_sao_plane(recon_plane, plane_dim, blocks_x, blocks_y, quant[0]);
    }
}

/// Encodes and reconstructs only the `8x8` Inter-DCT blocks belonging to active `16x16` quadrants
/// in `dirty_mask`. Uses raster-order DC prediction across active blocks and skips loop filtering
/// so untouched static UI quadrants stay completely isolated and bit-exact.
pub(super) fn encode_and_reconstruct_plane_masked(
    cur_plane: &[i32],
    ref_plane: &[i32],
    recon_plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    sb_cols: usize,
    is_chroma: bool,
    dirty_mask: u16,
    quant: &[i32; 64],
    out: &mut Vec<u8>,
) {
    let mut prev_dc = 0i32;
    for by in 0..blocks_y {
        let sby = if is_chroma { by } else { by >> 1 };
        for bx in 0..blocks_x {
            let sbx = if is_chroma { bx } else { bx >> 1 };
            let sb_idx = sby * sb_cols + sbx;
            if (dirty_mask & (1u16 << sb_idx)) == 0 {
                continue;
            }
            let noise_gate = if quant[0] >= 18 {
                2
            } else if quant[0] >= 10 {
                1
            } else {
                0
            };
            let mut block = [0i32; 64];
            for r in 0..8 {
                let row_off = (by * 8 + r) * plane_dim + bx * 8;
                for c in 0..8 {
                    let idx = row_off + c;
                    let mut d = cur_plane[idx] - ref_plane[idx];
                    if noise_gate > 0 && d.abs() <= noise_gate {
                        d = 0;
                    }
                    block[r * 8 + c] = d;
                }
            }
            let dct = dct_8x8(&block);
            let mut q_blk = [0i32; 64];
            let mut dequant = [0i32; 64];
            let q0 = quantize_div(dct[0], quant[0]);
            q_blk[0] = q0;
            dequant[0] = q0 * quant[0];
            let mut has_ac = false;
            for i in 1..64 {
                let qv = if quant[0] >= 7 {
                    quantize_div_deadzone(dct[i], quant[i])
                } else {
                    quantize_div(dct[i], quant[i])
                };
                q_blk[i] = qv;
                if qv != 0 {
                    has_ac = true;
                    dequant[i] = qv * quant[i];
                }
            }
            encode_rle_block(&q_blk, &mut prev_dc, out);

            if !has_ac {
                let col0 = dequant[0].wrapping_mul(C4).wrapping_add(1 << 10) >> 11;
                let dc_spatial = col0.wrapping_mul(C4).wrapping_add(1 << 16) >> 17;
                for r in 0..8 {
                    let row_off = (by * 8 + r) * plane_dim + bx * 8;
                    for c in 0..8 {
                        let idx = row_off + c;
                        recon_plane[idx] = (ref_plane[idx] + dc_spatial).clamp(0, 255);
                    }
                }
            } else {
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
}
