//! Exact tiles: raw, against the reference, predicted, or as a Rice-coded rest.

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::encode::screen::{tile_is_opaque, write_scc_or_lossless_tile};
use crate::smart_tile::format::{
    MODE_FLAG_ALPHA, MODE_FLAG_LOSSLESS_MED, MODE_FLAG_SUBTRACT_GREEN, MODE_LOSSLESS_RAW,
    MODE_LOSSLESS_RESIDUAL, MODE_LOSSLESS_XOR, RICE_MAX_UNARY, TILE_SIZE,
};
use crate::smart_tile::pixels::xor_encode_row;
use crate::smart_tile::predict::med_predict;
use crate::smart_tile::{simd, use_simd};

#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::screen::{try_write_palette_tile, try_write_text_ramp_core};

pub(crate) fn count_identical_pixels(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                simd::avx2::count_identical_pixels(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe {
                simd::neon::count_identical_pixels(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th)
            };
        }
    }
    #[allow(unreachable_code)]
    simd::count_identical_pixels_scalar(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_lossless_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    force_raw: bool,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let row_bytes = tw as usize * 4;
    let use_xor = if force_raw {
        false
    } else {
        // Count unchanged pixels: if >= 40% are identical, XOR produces long zero runs for LZ4.
        let same = count_identical_pixels(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th);
        let total = (tw as usize) * (th as usize);
        same * 5 >= total * 2
    };

    if use_xor {
        out.push(MODE_LOSSLESS_XOR);
        out.reserve(row_bytes * (th as usize));
        for py in 0..(th as usize) {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            xor_encode_row(
                &mut ref_bgra[off..off + row_bytes],
                &cur_bgra[off..off + row_bytes],
                out,
            );
        }
    } else {
        write_lossless_raw_or_med(cur_bgra, fb_w, x0, y0, tw, th, out);
        for py in 0..(th as usize) {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            ref_bgra[off..off + row_bytes].copy_from_slice(&cur_bgra[off..off + row_bytes]);
        }
    }
}

/// What `MED` leaves of a row of pixels below the row `above`, less green in red and blue.
fn med_residuals(row: &[u8], above: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn with_avx2(row: &[u8], above: &[u8], out: &mut [u8]) {
            med_residuals_any(row, above, out);
        }
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            return unsafe { with_avx2(row, above, out) };
        }
    }
    med_residuals_any(row, above, out);
}

#[inline(always)]
fn med_residuals_any(row: &[u8], above: &[u8], out: &mut [u8]) {
    // Left of the first pixel is nothing, which leaves the one above it.
    for ((o, &x), &t) in out.iter_mut().zip(row).zip(above).take(4) {
        *o = x.wrapping_sub(t);
    }
    let left = row.iter().zip(above);
    let here = row[4..].iter().zip(&above[4..]);
    for ((o, (&x, &t)), (&l, &tl)) in out[4..].iter_mut().zip(here).zip(left) {
        *o = x.wrapping_sub(med_predict(l, t, tl));
    }
    for px in out.as_chunks_mut::<4>().0 {
        px[0] = px[0].wrapping_sub(px[1]);
        px[2] = px[2].wrapping_sub(px[1]);
    }
}

/// Emit a raw lossless tile using either JPEG-LS/JXL `MED + Subtract-Green` (`MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED`)
/// when it lowers pixel residual energy on photos/gradients, or plain `MODE_LOSSLESS_RAW`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lossless_raw_or_med(
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let row_bytes = tw_u * 4;

    // Quick subsampled check: use MED + Subtract-Green when it lowers L1 gradient energy
    // (including alpha energy on translucent tiles, with threshold scaled to sample count).
    let use_med = if tw_u >= 8 && th_u >= 8 {
        let mut raw_energy = 0u32;
        let mut med_energy = 0u32;
        let mut sample_count = 0u32;
        for py in (1..th_u).step_by(4) {
            let row = (y0 as usize + py) * stride + (x0 as usize) * 4;
            let prev_row = row - stride;
            for px in (1..tw_u).step_by(4) {
                let p = row + px * 4;
                let pl = p - 4;
                let pt = prev_row + px * 4;
                let ptl = pt - 4;
                let rb = cur_bgra[p].wrapping_sub(cur_bgra[pl]) as i8;
                let rg = cur_bgra[p + 1].wrapping_sub(cur_bgra[pl + 1]) as i8;
                let rr = cur_bgra[p + 2].wrapping_sub(cur_bgra[pl + 2]) as i8;
                let ra = cur_bgra[p + 3].wrapping_sub(cur_bgra[pl + 3]) as i8;
                raw_energy += rb.unsigned_abs() as u32
                    + rg.unsigned_abs() as u32
                    + rr.unsigned_abs() as u32
                    + ra.unsigned_abs() as u32;

                let mb = cur_bgra[p].wrapping_sub(med_predict(
                    cur_bgra[pl],
                    cur_bgra[pt],
                    cur_bgra[ptl],
                ));
                let mg = cur_bgra[p + 1].wrapping_sub(med_predict(
                    cur_bgra[pl + 1],
                    cur_bgra[pt + 1],
                    cur_bgra[ptl + 1],
                ));
                let mr = cur_bgra[p + 2].wrapping_sub(med_predict(
                    cur_bgra[pl + 2],
                    cur_bgra[pt + 2],
                    cur_bgra[ptl + 2],
                ));
                let ma = cur_bgra[p + 3].wrapping_sub(med_predict(
                    cur_bgra[pl + 3],
                    cur_bgra[pt + 3],
                    cur_bgra[ptl + 3],
                ));
                let mb_sg = mb.wrapping_sub(mg) as i8;
                let mr_sg = mr.wrapping_sub(mg) as i8;
                med_energy += mb_sg.unsigned_abs() as u32
                    + (mg as i8).unsigned_abs() as u32
                    + mr_sg.unsigned_abs() as u32
                    + (ma as i8).unsigned_abs() as u32;
                sample_count += 1;
            }
        }
        let min_energy = (sample_count / 4).max(8);
        med_energy * 10 < raw_energy * 8 && raw_energy >= min_energy
    } else {
        false
    };

    if use_med {
        out.push(MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED);
        out.reserve(row_bytes * th_u);
        let mut above = [0u8; TILE_SIZE as usize * 4].as_slice();
        let mut residuals = [0u8; TILE_SIZE as usize * 4];
        for row in cur_bgra[y0 as usize * stride + x0 as usize * 4..]
            .chunks(stride)
            .take(th_u)
        {
            let row = &row[..row_bytes];
            med_residuals(row, above, &mut residuals[..row_bytes]);
            out.extend_from_slice(&residuals[..row_bytes]);
            above = row;
        }
    } else {
        out.push(MODE_LOSSLESS_RAW);
        out.reserve(row_bytes * th_u);
        for py in 0..th_u {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            out.extend_from_slice(&cur_bgra[off..off + row_bytes]);
        }
    }
}

/// Encode an extracted 64x64 VRAM tile via `MODE_PALETTE` -> `MODE_TEXT_RAMP` -> `XOR/RAW`.
/// Returns `Some((has_err, recon_tile_64x64))` only when `MODE_TEXT_RAMP` had `has_err == true`
/// so the VRAM caller can scatter the exact ramp reconstruction back to VRAM `ref_bgra`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu-encoder")]
pub(super) fn write_lossless_tile_extracted(
    cur_tile_64: &[u8],
    ref_tile_64: &[u8],
    tw: u32,
    th: u32,
    force_raw: bool,
    allow_ramp: bool,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) -> Option<(bool, [u8; 16384])> {
    let is_opaque = tile_is_opaque(cur_tile_64, 64, 0, 0, tw, th);
    if try_write_palette_tile(
        None,
        cur_tile_64,
        64,
        0,
        0,
        tw,
        th,
        is_opaque,
        row_cache,
        out,
    ) {
        return None;
    }
    if allow_ramp && is_opaque {
        if let Some((has_err, lut, indices)) =
            try_write_text_ramp_core(cur_tile_64, 64, 0, 0, tw, th, row_cache, out)
        {
            if has_err {
                let mut recon = [0u8; 16384];
                for py in 0..(th as usize) {
                    let row_off = py * 256;
                    for px in 0..(tw as usize) {
                        let p = row_off + px * 4;
                        let c = lut[indices[py * 64 + px] as usize].to_le_bytes();
                        recon[p..p + 4].copy_from_slice(&c);
                    }
                }
                return Some((true, recon));
            }
            return None;
        }
    }

    let stride = 64usize * 4;
    let row_bytes = tw as usize * 4;
    let use_xor = if force_raw {
        false
    } else {
        let same = count_identical_pixels(ref_tile_64, cur_tile_64, 64, 0, 0, tw, th);
        let total = (tw as usize) * (th as usize);
        same * 5 >= total * 2
    };

    if use_xor {
        out.push(MODE_LOSSLESS_XOR);
        out.reserve(row_bytes * (th as usize));
        for py in 0..(th as usize) {
            let off = py * stride;
            for b in 0..row_bytes {
                out.push(cur_tile_64[off + b] ^ ref_tile_64[off + b]);
            }
        }
    } else {
        write_lossless_raw_or_med(cur_tile_64, 64, 0, 0, tw, th, out);
    }
    None
}

#[inline]
fn zigzag_i8(d: i8) -> u8 {
    ((d << 1) ^ (d >> 7)) as u8
}

struct RiceBitWriter<'a> {
    out: &'a mut Vec<u8>,
    acc: u64,
    bits: u32,
}

impl<'a> RiceBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.acc = (self.acc << count) | (val as u64);
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            self.out.push((self.acc >> self.bits) as u8);
        }
    }

    #[inline]
    fn write_rice(&mut self, u: u8, k: u8) {
        let q = (u >> k) as u32;
        if q < RICE_MAX_UNARY {
            // `q` zero bits followed by a `1` bit = value `1` in `q + 1` bits.
            self.write_bits(1, q + 1);
            if k > 0 {
                let rem = (u & ((1u8 << k) - 1)) as u32;
                self.write_bits(rem, k as u32);
            }
        } else {
            // Escape: 15 zero bits + `1` bit + raw 8-bit `u`.
            self.write_bits(1, RICE_MAX_UNARY + 1);
            self.write_bits(u as u32, 8);
        }
    }

    fn finish(mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.out.push((self.acc << pad) as u8);
            self.bits = 0;
        }
    }
}

/// Encode a lossless refinement tile reusing the lossy `ref_bgra` preview already on the client
/// via 16x16 sub-block adaptive Golomb-Rice coding (`u16` non-zero sub-block skip mask + per-sub-block
/// 3-bit `k in 0..=5`), falling back to `MODE_SOLID` / `MODE_PALETTE` / `XOR` / `RAW` when estimated
/// LZ4-compressed fallback size is smaller (eliminating DCT-ringing residual bloat on flat UI).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lossless_refinement_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    row_cache: &mut RowColorCache,
    samples: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let has_alpha = !tile_is_opaque(cur_bgra, fb_w, x0, y0, tw, th);
    let channels = if has_alpha { 4usize } else { 3usize };
    let tw_u = tw as usize;
    let th_u = th as usize;
    let num_pixels = tw_u * th_u;
    let raw_bytes = num_pixels * 4;

    // 1. Estimate LZ4-compressed fallback cost (`MODE_SOLID`, `MODE_PALETTE`, or `RAW/XOR + LZ4`)
    //    in one quick scan over `cur_bgra` so DCT ringing on flat UI never emits 1-4 KB Rice blocks.
    let mut uniq_colors = [0u32; 16];
    let mut n_uniq = 0usize;
    let mut overflow_palette = false;
    let mut horiz_transitions = 0usize;
    for py in 0..th_u {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let mut prev_c = 0u32;
        for px in 0..tw_u {
            let p = row_off + px * 4;
            let c = u32::from_le_bytes([
                cur_bgra[p],
                cur_bgra[p + 1],
                cur_bgra[p + 2],
                if has_alpha { cur_bgra[p + 3] } else { 255 },
            ]);
            if px > 0 && c != prev_c {
                horiz_transitions += 1;
            }
            prev_c = c;
            if !overflow_palette {
                let mut found = false;
                for &uc in &uniq_colors[..n_uniq] {
                    if uc == c {
                        found = true;
                        break;
                    }
                }
                if !found {
                    if n_uniq < 16 {
                        uniq_colors[n_uniq] = c;
                        n_uniq += 1;
                    } else {
                        overflow_palette = true;
                    }
                }
            }
        }
    }

    let est_fallback_bytes = if !overflow_palette && n_uniq <= 1 {
        5usize
    } else if !overflow_palette {
        let bits = if n_uniq <= 2 {
            1usize
        } else if n_uniq <= 4 {
            2
        } else {
            4
        };
        let raw_pal = 2 + n_uniq * channels + th_u * (tw_u * bits).div_ceil(8);
        let lz4_pal = 20 + n_uniq * channels + (horiz_transitions * bits).div_ceil(4);
        lz4_pal.min(raw_pal)
    } else {
        (horiz_transitions * 4 + 48).min((raw_bytes * 7) / 8)
    };

    // 1b. Decide whether JPEG XL / WebP Subtract-Green `(B-G, G, R-G)` lowers residual L1 energy.
    let mut raw_sad = 0u32;
    let mut sg_sad = 0u32;
    for py in 0..th_u {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..tw_u {
            let p = row_off + px * 4;
            let db = cur_bgra[p].wrapping_sub(ref_bgra[p]) as i8;
            let dg = cur_bgra[p + 1].wrapping_sub(ref_bgra[p + 1]) as i8;
            let dr = cur_bgra[p + 2].wrapping_sub(ref_bgra[p + 2]) as i8;
            raw_sad +=
                db.unsigned_abs() as u32 + dg.unsigned_abs() as u32 + dr.unsigned_abs() as u32;
            let db_sg = (db as u8).wrapping_sub(dg as u8) as i8;
            let dr_sg = (dr as u8).wrapping_sub(dg as u8) as i8;
            sg_sad += db_sg.unsigned_abs() as u32
                + dg.unsigned_abs() as u32
                + dr_sg.unsigned_abs() as u32;
        }
    }
    let use_subtract_green = sg_sad < raw_sad;

    // 2. Partition into up to 16 `16x16` sub-blocks, skipping exact-zero sub-blocks via `nonzero_mask`
    //    and selecting the optimal Rice parameter `k in 0..=5` independently per sub-block.
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    let num_sbs = sb_cols * sb_rows;

    samples.clear();
    let mut sb_offsets = [(0usize, 0usize); 16];
    let mut sb_best_k = [0u8; 16];
    let mut nonzero_mask = 0u16;
    let mut total_bits = 0usize;

    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            let sb_idx = sby * sb_cols + sbx;
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            let start = samples.len();
            let mut costs = [0usize; 6];
            let mut any_nz = false;

            for py in py0..py1 {
                let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                for px in px0..px1 {
                    let p = row_off + px * 4;
                    let mut deltas = [0i8; 4];
                    let db = cur_bgra[p].wrapping_sub(ref_bgra[p]);
                    let dg = cur_bgra[p + 1].wrapping_sub(ref_bgra[p + 1]);
                    let dr = cur_bgra[p + 2].wrapping_sub(ref_bgra[p + 2]);
                    if use_subtract_green {
                        deltas[0] = db.wrapping_sub(dg) as i8;
                        deltas[1] = dg as i8;
                        deltas[2] = dr.wrapping_sub(dg) as i8;
                    } else {
                        deltas[0] = db as i8;
                        deltas[1] = dg as i8;
                        deltas[2] = dr as i8;
                    }
                    if has_alpha {
                        deltas[3] = cur_bgra[p + 3].wrapping_sub(ref_bgra[p + 3]) as i8;
                    }
                    for &d in &deltas[..channels] {
                        if d != 0 {
                            any_nz = true;
                        }
                        let u = zigzag_i8(d);
                        samples.push(u);
                        for k in 0..6u8 {
                            let q = (u >> k) as u32;
                            costs[k as usize] += if q < RICE_MAX_UNARY {
                                (q + 1 + k as u32) as usize
                            } else {
                                (RICE_MAX_UNARY + 1 + 8) as usize
                            };
                        }
                    }
                }
            }
            let end = samples.len();
            sb_offsets[sb_idx] = (start, end);
            if any_nz {
                nonzero_mask |= 1u16 << sb_idx;
                let bk = (0..6u8).min_by_key(|&k| costs[k as usize]).unwrap();
                sb_best_k[sb_idx] = bk;
                total_bits += 3 + costs[bk as usize];
            } else {
                samples.truncate(start);
                sb_offsets[sb_idx] = (start, start);
            }
        }
    }

    let encoded_bytes = total_bits.div_ceil(8);

    if encoded_bytes + 5 < est_fallback_bytes && encoded_bytes <= u16::MAX as usize {
        let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
        let sg_flag = if use_subtract_green {
            MODE_FLAG_SUBTRACT_GREEN
        } else {
            0
        };
        out.push(MODE_LOSSLESS_RESIDUAL | alpha_flag | sg_flag);
        out.extend_from_slice(&nonzero_mask.to_le_bytes());
        out.extend_from_slice(&(encoded_bytes as u16).to_le_bytes());

        if encoded_bytes > 0 {
            let start_len = out.len();
            out.reserve(encoded_bytes);
            let mut bw = RiceBitWriter::new(out);
            for sb_idx in 0..num_sbs {
                if (nonzero_mask & (1u16 << sb_idx)) != 0 {
                    let bk = sb_best_k[sb_idx];
                    bw.write_bits(bk as u32, 3);
                    let (s, e) = sb_offsets[sb_idx];
                    for &u in &samples[s..e] {
                        bw.write_rice(u, bk);
                    }
                }
            }
            bw.finish();
            debug_assert_eq!(out.len() - start_len, encoded_bytes);
        }

        let row_bytes = tw_u * 4;
        for py in 0..th_u {
            let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
            ref_bgra[off..off + row_bytes].copy_from_slice(&cur_bgra[off..off + row_bytes]);
        }
    } else {
        let _ = write_scc_or_lossless_tile(
            ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, !has_alpha, false, false, false, row_cache,
            None, out,
        );
    }
}
