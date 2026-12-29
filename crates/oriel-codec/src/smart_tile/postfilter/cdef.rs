//! Ringing around edges in video tiles, removed along their direction.

use crate::pool;
use crate::smart_tile::format::TILE_SIZE;
#[cfg(target_arch = "x86_64")]
use crate::smart_tile::use_simd;

/// AV1 CDEF non-linear constrain function: smooths small ringing deltas (`|diff| < threshold`)
/// while clamping large true edges back toward `0` so edges stay razor-sharp.
#[cfg(test)]
#[inline]
pub(crate) fn cdef_constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold <= 0 || diff == 0 {
        return 0;
    }
    let shift = (damping - (31 - (threshold as u32).leading_zeros() as i32)).max(0);
    let ad = diff.abs();
    let damp = (threshold - (ad >> shift)).max(0);
    diff.signum() * ad.min(damp)
}

/// Build a branchless lookup table for `cdef_constrain(diff, strength, damping)` over
/// `diff in -255..=255` (indexed by `(diff + 255) as usize`).
pub(crate) fn build_cdef_lut(strength: i32, damping: i32) -> [i16; 511] {
    let mut lut = [0i16; 511];
    let shift = if strength > 0 {
        (damping - (31 - (strength as u32).leading_zeros() as i32)).max(0)
    } else {
        0
    };
    for diff in -255..=255i32 {
        let v = if strength <= 0 || diff == 0 {
            0
        } else {
            let ad = diff.abs();
            let damp = (strength - (ad >> shift)).max(0);
            diff.signum() * ad.min(damp)
        };
        lut[(diff + 255) as usize] = v as i16;
    }
    lut
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cdef_constrain_16_avx2(
    diff: std::arch::x86_64::__m256i,
    thresh_v: std::arch::x86_64::__m256i,
    shift_v: std::arch::x86_64::__m128i,
    zero: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let ad = _mm256_abs_epi16(diff);
    let damp = _mm256_max_epi16(
        zero,
        _mm256_sub_epi16(thresh_v, _mm256_sra_epi16(ad, shift_v)),
    );
    let mag = _mm256_min_epi16(ad, damp);
    _mm256_sign_epi16(mag, diff)
}

/// Process 4 opaque BGRA pixels (`ci..ci+16`) using AVX2, bit-exact with the scalar CDEF loop.
/// Caller must ensure `ci`, `ci±poff`, `ci±soff` each have 16 readable bytes in `tile_copy`
/// and `dst` has 16 writable bytes in `bgra`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cdef_filter_4px_avx2(
    tile_copy: &[u8],
    ci: usize,
    poff: isize,
    soff: isize,
    bgra: &mut [u8],
    dst: usize,
    pri_t_v: std::arch::x86_64::__m256i,
    pri_s_v: std::arch::x86_64::__m128i,
    sec_t_v: std::arch::x86_64::__m256i,
    sec_s_v: std::arch::x86_64::__m128i,
    zero: std::arch::x86_64::__m256i,
    eight: std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    let ptr = tile_copy.as_ptr();
    let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(ptr.add(ci) as *const __m128i));
    let p1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize + poff) as *const __m128i
    ));
    let p2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize - poff) as *const __m128i
    ));
    let s1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize + soff) as *const __m128i
    ));
    let s2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        ptr.offset(ci as isize - soff) as *const __m128i
    ));

    let cp1 = cdef_constrain_16_avx2(_mm256_sub_epi16(p1, c), pri_t_v, pri_s_v, zero);
    let cp2 = cdef_constrain_16_avx2(_mm256_sub_epi16(p2, c), pri_t_v, pri_s_v, zero);
    let cs1 = cdef_constrain_16_avx2(_mm256_sub_epi16(s1, c), sec_t_v, sec_s_v, zero);
    let cs2 = cdef_constrain_16_avx2(_mm256_sub_epi16(s2, c), sec_t_v, sec_s_v, zero);

    let pri_sum = _mm256_slli_epi16::<2>(_mm256_add_epi16(cp1, cp2));
    let sec_sum = _mm256_slli_epi16::<1>(_mm256_add_epi16(cs1, cs2));
    let sum = _mm256_add_epi16(pri_sum, sec_sum);
    // Match scalar rounding: `(sum + 8 - i32::from(sum < 0)) >> 4`.
    let neg = _mm256_cmpgt_epi16(zero, sum); // -1 where sum < 0, 0 otherwise
    let rounded = _mm256_add_epi16(_mm256_add_epi16(sum, eight), neg);
    let adj = _mm256_srai_epi16::<4>(rounded);
    let out16 = _mm256_add_epi16(c, adj);
    let packed = _mm_packus_epi16(
        _mm256_castsi256_si128(out16),
        _mm256_extracti128_si256::<1>(out16),
    );
    _mm_storeu_si128(bgra.as_mut_ptr().add(dst) as *mut __m128i, packed);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn apply_cdef_band_avx2(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    base_pri: i32,
    damping: i32,
) {
    use std::arch::x86_64::*;
    const DIRS: [(isize, isize); 4] = [(1, 0), (1, 1), (0, 1), (1, -1)];
    const TILE_W: usize = 64;
    let stride = w * 4;
    let cdef_params = |strength: i32| -> (i16, i64) {
        let t = strength.max(1);
        let sh = (damping - (31 - (t as u32).leading_zeros() as i32)).max(0);
        (t as i16, sh as i64)
    };
    let (pri_t_full, pri_s_full) = cdef_params(base_pri.min(24));
    let (sec_t_full, sec_s_full) = cdef_params((base_pri.min(24) / 3).max(1));
    let pri_scaled_s = (base_pri + 4).min(24);
    let (pri_t_scaled, pri_s_scaled) = cdef_params(pri_scaled_s);
    let (sec_t_scaled, sec_s_scaled) = cdef_params((pri_scaled_s / 3).max(1));
    let pri_lut_full = build_cdef_lut(base_pri.min(24), damping);
    let sec_lut_full = build_cdef_lut((base_pri.min(24) / 3).max(1), damping);
    let pri_lut_scaled = build_cdef_lut(pri_scaled_s, damping);
    let sec_lut_scaled = build_cdef_lut((pri_scaled_s / 3).max(1), damping);
    let zero = _mm256_setzero_si256();
    let eight = _mm256_set1_epi16(8);
    let pri_tv_full = _mm256_set1_epi16(pri_t_full);
    let pri_sv_full = _mm_set_epi64x(0, pri_s_full);
    let sec_tv_full = _mm256_set1_epi16(sec_t_full);
    let sec_sv_full = _mm_set_epi64x(0, sec_s_full);
    let pri_tv_scaled = _mm256_set1_epi16(pri_t_scaled);
    let pri_sv_scaled = _mm_set_epi64x(0, pri_s_scaled);
    let sec_tv_scaled = _mm256_set1_epi16(sec_t_scaled);
    let sec_sv_scaled = _mm_set_epi64x(0, sec_s_scaled);

    let mut tile_copy = [0u8; TILE_W * TILE_W * 4];

    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize - base_y0;
        let abs_y0 = ty * TILE_SIZE as usize;
        let th = (h - abs_y0).min(TILE_SIZE as usize);
        if th < 4 {
            continue;
        }
        for tx in 0..cols {
            let scale = tile_video_scale[ty * cols + tx];
            if scale == 0 {
                continue;
            }
            let x0 = tx * TILE_SIZE as usize;
            let tw = (w - x0).min(TILE_SIZE as usize);
            if tw < 4 {
                continue;
            }
            let (pri_tv, pri_sv, sec_tv, sec_sv, pri_lut, sec_lut) = if scale >= 2 {
                (
                    pri_tv_scaled,
                    pri_sv_scaled,
                    sec_tv_scaled,
                    sec_sv_scaled,
                    &pri_lut_scaled,
                    &sec_lut_scaled,
                )
            } else {
                (
                    pri_tv_full,
                    pri_sv_full,
                    sec_tv_full,
                    sec_sv_full,
                    &pri_lut_full,
                    &sec_lut_full,
                )
            };

            let mut all_opaque = true;
            for py in 0..th {
                let src = (y0 + py) * stride + x0 * 4;
                let dst = py * TILE_W * 4;
                let src_row = &bgra[src..src + tw * 4];
                tile_copy[dst..dst + tw * 4].copy_from_slice(src_row);
                if all_opaque {
                    let mut alpha_and = 0xFFu8;
                    for p in src_row.as_chunks::<4>().0 {
                        alpha_and &= p[3];
                    }
                    all_opaque = alpha_and == 255;
                }
            }

            let bx_count = tw / 8;
            let by_count = th / 8;
            for by in 0..by_count {
                let by0 = by * 8;
                let r_start = usize::from(by0 == 0);
                let r_end = if by0 + 8 >= th { th - 1 } else { by0 + 8 } - by0;
                for bx in 0..bx_count {
                    let bx0 = bx * 8;
                    let mut dir_cost = [0i32; 4];
                    for r in [1usize, 3, 5] {
                        let row_base = (by0 + r) * TILE_W;
                        for c in [1usize, 3, 5] {
                            let y_c = tile_copy[(row_base + bx0 + c) * 4 + 1] as i32;
                            let g_e = tile_copy[(row_base + bx0 + c + 1) * 4 + 1] as i32;
                            let g_w = tile_copy[(row_base + bx0 + c - 1) * 4 + 1] as i32;
                            let g_s = tile_copy[(row_base + TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_n = tile_copy[(row_base - TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_se = tile_copy[(row_base + TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_nw = tile_copy[(row_base - TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            let g_ne = tile_copy[(row_base - TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_sw = tile_copy[(row_base + TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            dir_cost[0] += (y_c - g_e).abs() + (y_c - g_w).abs();
                            dir_cost[1] += (y_c - g_se).abs() + (y_c - g_nw).abs();
                            dir_cost[2] += (y_c - g_s).abs() + (y_c - g_n).abs();
                            dir_cost[3] += (y_c - g_ne).abs() + (y_c - g_sw).abs();
                        }
                    }
                    let mut best_dir = 0usize;
                    for d in 1..4 {
                        if dir_cost[d] < dir_cost[best_dir] {
                            best_dir = d;
                        }
                    }
                    let (pdx, pdy) = DIRS[best_dir];
                    let (sdx, sdy) = DIRS[(best_dir + 2) & 3];
                    let poff = (pdy * TILE_W as isize + pdx) * 4;
                    let soff = (sdy * TILE_W as isize + sdx) * 4;

                    let c_start = usize::from(bx0 == 0);
                    let c_end = if bx0 + 8 >= tw { tw - 1 } else { bx0 + 8 } - bx0;

                    if all_opaque {
                        for r in r_start..r_end {
                            let py = by0 + r;
                            let dst_row = (y0 + py) * stride + x0 * 4;
                            let ci_row = py * TILE_W * 4;
                            let mut c = c_start;
                            while c + 4 <= c_end {
                                let px = bx0 + c;
                                cdef_filter_4px_avx2(
                                    &tile_copy,
                                    ci_row + px * 4,
                                    poff,
                                    soff,
                                    bgra,
                                    dst_row + px * 4,
                                    pri_tv,
                                    pri_sv,
                                    sec_tv,
                                    sec_sv,
                                    zero,
                                    eight,
                                );
                                c += 4;
                            }
                            while c < c_end {
                                let px = bx0 + c;
                                let ci = ci_row + px * 4;
                                let p1 = (ci as isize + poff) as usize;
                                let p2 = (ci as isize - poff) as usize;
                                let s1 = (ci as isize + soff) as usize;
                                let s2 = (ci as isize - soff) as usize;
                                let dst = dst_row + px * 4;
                                for ch in 0..3 {
                                    let center = tile_copy[ci + ch] as i32;
                                    let base = (255 - center) as usize;
                                    let sum = 4
                                        * (pri_lut[base + tile_copy[p1 + ch] as usize] as i32
                                            + pri_lut[base + tile_copy[p2 + ch] as usize] as i32)
                                        + 2 * (sec_lut[base + tile_copy[s1 + ch] as usize] as i32
                                            + sec_lut[base + tile_copy[s2 + ch] as usize] as i32);
                                    let adj = (sum + 8 - i32::from(sum < 0)) >> 4;
                                    bgra[dst + ch] = (center + adj).clamp(0, 255) as u8;
                                }
                                c += 1;
                            }
                        }
                    } else {
                        for r in r_start..r_end {
                            let py = by0 + r;
                            let dst_row = (y0 + py) * stride + x0 * 4;
                            let ci_row = py * TILE_W * 4;
                            for c in c_start..c_end {
                                let px = bx0 + c;
                                let ci = ci_row + px * 4;
                                let p1 = (ci as isize + poff) as usize;
                                let p2 = (ci as isize - poff) as usize;
                                let s1 = (ci as isize + soff) as usize;
                                let s2 = (ci as isize - soff) as usize;
                                if tile_copy[ci + 3] < 255
                                    || tile_copy[p1 + 3] < 255
                                    || tile_copy[p2 + 3] < 255
                                    || tile_copy[s1 + 3] < 255
                                    || tile_copy[s2 + 3] < 255
                                {
                                    continue;
                                }
                                let dst = dst_row + px * 4;
                                for ch in 0..3 {
                                    let center = tile_copy[ci + ch] as i32;
                                    let base = (255 - center) as usize;
                                    let sum = 4
                                        * (pri_lut[base + tile_copy[p1 + ch] as usize] as i32
                                            + pri_lut[base + tile_copy[p2 + ch] as usize] as i32)
                                        + 2 * (sec_lut[base + tile_copy[s1 + ch] as usize] as i32
                                            + sec_lut[base + tile_copy[s2 + ch] as usize] as i32);
                                    let adj = (sum + 8 - i32::from(sum < 0)) >> 4;
                                    bgra[dst + ch] = (center + adj).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn apply_cdef_band(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    base_pri: i32,
    damping: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                apply_cdef_band_avx2(
                    bgra,
                    w,
                    h,
                    cols,
                    ty_start,
                    ty_end,
                    base_y0,
                    tile_video_scale,
                    base_pri,
                    damping,
                );
            }
            return;
        }
    }
    const DIRS: [(isize, isize); 4] = [(1, 0), (1, 1), (0, 1), (1, -1)];
    const TILE_W: usize = 64;
    let stride = w * 4;
    let pri_lut_full = build_cdef_lut(base_pri.min(24), damping);
    let sec_lut_full = build_cdef_lut((base_pri.min(24) / 3).max(1), damping);
    let pri_scaled_s = (base_pri + 4).min(24);
    let pri_lut_scaled = build_cdef_lut(pri_scaled_s, damping);
    let sec_lut_scaled = build_cdef_lut((pri_scaled_s / 3).max(1), damping);
    let mut tile_copy = [0u8; TILE_W * TILE_W * 4];

    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize - base_y0;
        let abs_y0 = ty * TILE_SIZE as usize;
        let th = (h - abs_y0).min(TILE_SIZE as usize);
        if th < 4 {
            continue;
        }
        for tx in 0..cols {
            let scale = tile_video_scale[ty * cols + tx];
            if scale == 0 {
                continue;
            }
            let x0 = tx * TILE_SIZE as usize;
            let tw = (w - x0).min(TILE_SIZE as usize);
            if tw < 4 {
                continue;
            }
            let (pri_lut, sec_lut) = if scale >= 2 {
                (&pri_lut_scaled, &sec_lut_scaled)
            } else {
                (&pri_lut_full, &sec_lut_full)
            };

            let mut all_opaque = true;
            for py in 0..th {
                let src = (y0 + py) * stride + x0 * 4;
                let dst = py * TILE_W * 4;
                let src_row = &bgra[src..src + tw * 4];
                tile_copy[dst..dst + tw * 4].copy_from_slice(src_row);
                if all_opaque {
                    let mut alpha_and = 0xFFu8;
                    for p in src_row.as_chunks::<4>().0 {
                        alpha_and &= p[3];
                    }
                    all_opaque = alpha_and == 255;
                }
            }

            let bx_count = tw / 8;
            let by_count = th / 8;
            for by in 0..by_count {
                let by0 = by * 8;
                let r_start = usize::from(by0 == 0);
                let r_end = if by0 + 8 >= th { th - 1 } else { by0 + 8 } - by0;
                for bx in 0..bx_count {
                    let bx0 = bx * 8;
                    let mut dir_cost = [0i32; 4];
                    for r in [1usize, 3, 5] {
                        let row_base = (by0 + r) * TILE_W;
                        for c in [1usize, 3, 5] {
                            let y_c = tile_copy[(row_base + bx0 + c) * 4 + 1] as i32;
                            let g_e = tile_copy[(row_base + bx0 + c + 1) * 4 + 1] as i32;
                            let g_w = tile_copy[(row_base + bx0 + c - 1) * 4 + 1] as i32;
                            let g_s = tile_copy[(row_base + TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_n = tile_copy[(row_base - TILE_W + bx0 + c) * 4 + 1] as i32;
                            let g_se = tile_copy[(row_base + TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_nw = tile_copy[(row_base - TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            let g_ne = tile_copy[(row_base - TILE_W + bx0 + c + 1) * 4 + 1] as i32;
                            let g_sw = tile_copy[(row_base + TILE_W + bx0 + c - 1) * 4 + 1] as i32;
                            dir_cost[0] += (y_c - g_e).abs() + (y_c - g_w).abs();
                            dir_cost[1] += (y_c - g_se).abs() + (y_c - g_nw).abs();
                            dir_cost[2] += (y_c - g_s).abs() + (y_c - g_n).abs();
                            dir_cost[3] += (y_c - g_ne).abs() + (y_c - g_sw).abs();
                        }
                    }
                    let mut best_dir = 0usize;
                    for d in 1..4 {
                        if dir_cost[d] < dir_cost[best_dir] {
                            best_dir = d;
                        }
                    }
                    let (pdx, pdy) = DIRS[best_dir];
                    let (sdx, sdy) = DIRS[(best_dir + 2) & 3];
                    let poff = (pdy * TILE_W as isize + pdx) * 4;
                    let soff = (sdy * TILE_W as isize + sdx) * 4;

                    let c_start = usize::from(bx0 == 0);
                    let c_end = if bx0 + 8 >= tw { tw - 1 } else { bx0 + 8 } - bx0;

                    for r in r_start..r_end {
                        let py = by0 + r;
                        let dst_row = (y0 + py) * stride + x0 * 4;
                        let ci_row = py * TILE_W * 4;
                        for c in c_start..c_end {
                            let px = bx0 + c;
                            let ci = ci_row + px * 4;
                            let p1 = (ci as isize + poff) as usize;
                            let p2 = (ci as isize - poff) as usize;
                            let s1 = (ci as isize + soff) as usize;
                            let s2 = (ci as isize - soff) as usize;
                            if !all_opaque
                                && (tile_copy[ci + 3] < 255
                                    || tile_copy[p1 + 3] < 255
                                    || tile_copy[p2 + 3] < 255
                                    || tile_copy[s1 + 3] < 255
                                    || tile_copy[s2 + 3] < 255)
                            {
                                continue;
                            }
                            let dst = dst_row + px * 4;
                            for ch in 0..3 {
                                let center = tile_copy[ci + ch] as i32;
                                let base = (255 - center) as usize;
                                let sum = 4
                                    * (pri_lut[base + tile_copy[p1 + ch] as usize] as i32
                                        + pri_lut[base + tile_copy[p2 + ch] as usize] as i32)
                                    + 2 * (sec_lut[base + tile_copy[s1 + ch] as usize] as i32
                                        + sec_lut[base + tile_copy[s2 + ch] as usize] as i32);
                                let adj = (sum + 8 - i32::from(sum < 0)) >> 4;
                                bgra[dst + ch] = (center + adj).clamp(0, 255) as u8;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Display-only AV1 CDEF (Constrained Directional Enhancement Filter) over non-SCC lossy video
/// tiles (`tile_video_scale > 0`). Detects the dominant 4-way edge direction (`0°, 45°, 90°, 135°`)
/// per 8x8 block and applies constrained directional deringing along the edge, leaving `self.bgra`,
/// translucent pixels, and all lossless/SCC UI tiles 100% untouched.
pub(crate) fn apply_cdef_video_tiles(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
    quality: u8,
) {
    if tile_video_scale.len() != cols * rows || w < 4 || h < 4 {
        return;
    }
    let base_pri = (((70i32 - quality as i32) * 12) / 50).clamp(2, 12);
    let damping = 5i32;
    let active_tiles = tile_video_scale.iter().filter(|&&s| s > 0).count();
    let num_workers = if active_tiles >= 48 && rows >= 4 {
        pool::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        apply_cdef_band(
            bgra,
            w,
            h,
            cols,
            0,
            rows,
            0,
            tile_video_scale,
            base_pri,
            damping,
        );
        return;
    }
    let stride = w * 4;
    let ranges = pool::split_balanced(rows, num_workers);
    let mut rem: &mut [u8] = bgra;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            apply_cdef_band(
                band,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
                base_pri,
                damping,
            );
        });
    }
    pool::par_run_scoped(jobs);
}
