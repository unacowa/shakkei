//! Architecture-specific SIMD kernels for `SmartTile` (`x86_64` AVX2 and `aarch64` NEON)
//! plus scalar reference implementations.
//!
//! **Bit-Exactness Invariant:**
//! Every SIMD kernel in this module is 100% bit-identical to its scalar reference counterpart.
//! Because `SmartTile` relies on zero encoder/decoder reference drift across `x86_64` and `aarch64`,
//! these kernels use exact 32-bit fixed-point arithmetic matching the scalar definitions.

use super::color::{rgb_to_ycbcr, ycbcr_to_rgb};
use super::dct::{dct_1d, idct_1d, C1, C2, C3, C4, C5, C6, C7};

/// `return` what the AVX2 kernel does, if the CPU can run it.
macro_rules! try_avx2 {
    ($kernel:ident($($arg:expr),* $(,)?)) => {
        #[cfg(target_arch = "x86_64")]
        if crate::smart_tile::use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, and nothing else is needed.
            return unsafe { crate::smart_tile::simd::avx2::$kernel($($arg),*) };
        }
    };
}

/// `return` what the NEON kernel does, on aarch64.
macro_rules! try_neon {
    ($kernel:ident($($arg:expr),* $(,)?)) => {
        #[cfg(target_arch = "aarch64")]
        if crate::smart_tile::use_simd() {
            // SAFETY: every aarch64 CPU that Linux runs on has NEON.
            return unsafe { crate::smart_tile::simd::neon::$kernel($($arg),*) };
        }
    };
}

pub(super) use {try_avx2, try_neon};

// ---------------------------------------------------------------------------
// Scalar reference implementations (exposed for fallback & bit-exactness tests)
// ---------------------------------------------------------------------------

pub(crate) fn dct_8x8_scalar(input: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for r in 0..8 {
        let off = r * 8;
        let row = dct_1d(
            [
                input[off],
                input[off + 1],
                input[off + 2],
                input[off + 3],
                input[off + 4],
                input[off + 5],
                input[off + 6],
                input[off + 7],
            ],
            11,
        );
        tmp[off..off + 8].copy_from_slice(&row);
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        let col = dct_1d(
            [
                tmp[c],
                tmp[8 + c],
                tmp[16 + c],
                tmp[24 + c],
                tmp[32 + c],
                tmp[40 + c],
                tmp[48 + c],
                tmp[56 + c],
            ],
            17,
        );
        for r in 0..8 {
            out[r * 8 + c] = col[r];
        }
    }
    out
}

pub(crate) fn idct_8x8_scalar(coeffs: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for c in 0..8 {
        let col = idct_1d(
            [
                coeffs[c],
                coeffs[8 + c],
                coeffs[16 + c],
                coeffs[24 + c],
                coeffs[32 + c],
                coeffs[40 + c],
                coeffs[48 + c],
                coeffs[56 + c],
            ],
            11,
        );
        for r in 0..8 {
            tmp[r * 8 + c] = col[r];
        }
    }
    let mut out = [0i32; 64];
    for r in 0..8 {
        let off = r * 8;
        let row = idct_1d(
            [
                tmp[off],
                tmp[off + 1],
                tmp[off + 2],
                tmp[off + 3],
                tmp[off + 4],
                tmp[off + 5],
                tmp[off + 6],
                tmp[off + 7],
            ],
            17,
        );
        out[off..off + 8].copy_from_slice(&row);
    }
    out
}

pub(crate) fn nonzero_packed_scalar(blocks: &[[i32; 32]], masks: &mut [u64]) {
    for (blk, mask) in blocks.iter().zip(masks) {
        *mask = 0;
        for (i, &w) in blk.iter().enumerate() {
            *mask |= (u64::from(w as u16 != 0) | u64::from(w >> 16 != 0) << 1) << (i * 2);
        }
    }
}

pub(crate) fn bgra_tile_to_ycbcr420_scalar(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 32 * 32],
    cr_plane: &mut [i32; 32 * 32],
) {
    let stride = fb_w as usize * 4;
    let mut cb_full = [0i32; 64 * 64];
    let mut cr_full = [0i32; 64 * 64];

    for py in 0..64usize {
        let sy = (y0 as usize) + py.min(th as usize - 1);
        let row_base = sy * stride;
        for px in 0..64usize {
            let sx = (x0 as usize) + px.min(tw as usize - 1);
            let idx = row_base + sx * 4;
            let b = bgra[idx] as i32;
            let g = bgra[idx + 1] as i32;
            let r = bgra[idx + 2] as i32;
            let (y, cb, cr) = rgb_to_ycbcr(r, g, b);
            let out_idx = py * 64 + px;
            y_plane[out_idx] = y;
            cb_full[out_idx] = cb;
            cr_full[out_idx] = cr;
        }
    }

    for cy in 0..32usize {
        let y2 = cy * 2;
        for cx in 0..32usize {
            let x2 = cx * 2;
            let i00 = y2 * 64 + x2;
            let i01 = i00 + 1;
            let i10 = i00 + 64;
            let i11 = i10 + 1;
            cb_plane[cy * 32 + cx] =
                (cb_full[i00] + cb_full[i01] + cb_full[i10] + cb_full[i11] + 2) >> 2;
            cr_plane[cy * 32 + cx] =
                (cr_full[i00] + cr_full[i01] + cr_full[i10] + cr_full[i11] + 2) >> 2;
        }
    }
}

/// Extract a motion-predicted tile from `bgra` at half-pixel coordinates `(x0_hpel, y0_hpel)`
/// (where `x0_hpel = 2 * sx + hx`, `y0_hpel = 2 * sy + hy`, `hx, hy in {0, 1}`) into padded
/// 64x64 Y and 32x32 Cb/Cr planes using bit-exact integer bilinear interpolation.
pub(crate) fn bgra_tile_to_ycbcr420_hpel_scalar(
    bgra: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 32 * 32],
    cr_plane: &mut [i32; 32 * 32],
) {
    let sx = x0_hpel >> 1;
    let sy = y0_hpel >> 1;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    if hx == 0 && hy == 0 {
        bgra_tile_to_ycbcr420_scalar(bgra, fb_w, sx, sy, tw, th, y_plane, cb_plane, cr_plane);
        return;
    }

    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    let mut cb_full = [0i32; 64 * 64];
    let mut cr_full = [0i32; 64 * 64];

    for py in 0..64usize {
        let cy0 = py.min(max_y);
        let cy1 = (cy0 + hy).min(max_y);
        let row0 = (sy as usize + cy0) * stride;
        let row1 = (sy as usize + cy1) * stride;
        for px in 0..64usize {
            let cx0 = px.min(max_x);
            let cx1 = (cx0 + hx).min(max_x);
            let col0 = (sx as usize + cx0) * 4;
            let col1 = (sx as usize + cx1) * 4;
            let i00 = row0 + col0;
            let i01 = row0 + col1;
            let i10 = row1 + col0;
            let i11 = row1 + col1;
            let (b, g, r) = match (hx, hy) {
                (1, 0) => (
                    (bgra[i00] as i32 + bgra[i01] as i32 + 1) >> 1,
                    (bgra[i00 + 1] as i32 + bgra[i01 + 1] as i32 + 1) >> 1,
                    (bgra[i00 + 2] as i32 + bgra[i01 + 2] as i32 + 1) >> 1,
                ),
                (0, 1) => (
                    (bgra[i00] as i32 + bgra[i10] as i32 + 1) >> 1,
                    (bgra[i00 + 1] as i32 + bgra[i10 + 1] as i32 + 1) >> 1,
                    (bgra[i00 + 2] as i32 + bgra[i10 + 2] as i32 + 1) >> 1,
                ),
                _ => (
                    (bgra[i00] as i32 + bgra[i01] as i32 + bgra[i10] as i32 + bgra[i11] as i32 + 2)
                        >> 2,
                    (bgra[i00 + 1] as i32
                        + bgra[i01 + 1] as i32
                        + bgra[i10 + 1] as i32
                        + bgra[i11 + 1] as i32
                        + 2)
                        >> 2,
                    (bgra[i00 + 2] as i32
                        + bgra[i01 + 2] as i32
                        + bgra[i10 + 2] as i32
                        + bgra[i11 + 2] as i32
                        + 2)
                        >> 2,
                ),
            };
            let (y, cb, cr) = rgb_to_ycbcr(r, g, b);
            let out_idx = py * 64 + px;
            y_plane[out_idx] = y;
            cb_full[out_idx] = cb;
            cr_full[out_idx] = cr;
        }
    }

    for cy in 0..32usize {
        let y2 = cy * 2;
        for cx in 0..32usize {
            let x2 = cx * 2;
            let i00 = y2 * 64 + x2;
            let i01 = i00 + 1;
            let i10 = i00 + 64;
            let i11 = i10 + 1;
            cb_plane[cy * 32 + cx] =
                (cb_full[i00] + cb_full[i01] + cb_full[i10] + cb_full[i11] + 2) >> 2;
            cr_plane[cy * 32 + cx] =
                (cr_full[i00] + cr_full[i01] + cr_full[i10] + cr_full[i11] + 2) >> 2;
        }
    }
}

pub(crate) fn ycbcr420_to_bgra_tile_scalar(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 32 * 32],
    cr_plane: &[i32; 32 * 32],
    a_plane: Option<&[i32; 64 * 64]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    let stride = fb_w as usize * 4;
    for py in 0..(th as usize) {
        let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let cy = py >> 1;
        for px in 0..(tw as usize) {
            let y_idx = py * 64 + px;
            let y = y_plane[y_idx];
            let c_idx = cy * 32 + (px >> 1);
            let (mut r, mut g, mut b) = ycbcr_to_rgb(y, cb_plane[c_idx], cr_plane[c_idx]);
            let a = match a_plane {
                Some(ap) => {
                    let av = ap[y_idx].clamp(0, 255) as u8;
                    r = r.min(av);
                    g = g.min(av);
                    b = b.min(av);
                    av
                }
                None => 255,
            };
            let dst = row_base + px * 4;
            bgra[dst] = b;
            bgra[dst + 1] = g;
            bgra[dst + 2] = r;
            bgra[dst + 3] = a;
        }
    }
}

pub(crate) fn ycbcr420_cfl_to_bgra_tile_scalar(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 32 * 32],
    cr_plane: &[i32; 32 * 32],
    a_plane: Option<&[i32; 64 * 64]>,
    alpha_cb: i8,
    alpha_cr: i8,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    if tw == 0 || th == 0 {
        return;
    }
    let stride = fb_w as usize * 4;
    let max_x = (tw as usize) - 1;
    let max_y = (th as usize) - 1;
    let acb = alpha_cb as i32;
    let acr = alpha_cr as i32;

    for py in 0..(th as usize) {
        let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let cy = py >> 1;
        let py0 = cy * 2;
        let py1 = (py0 + 1).min(max_y);
        for px in 0..(tw as usize) {
            let y_idx = py * 64 + px;
            let y = y_plane[y_idx];
            let cx = px >> 1;
            let px0 = cx * 2;
            let px1 = (px0 + 1).min(max_x);
            let y_avg = (y_plane[py0 * 64 + px0]
                + y_plane[py0 * 64 + px1]
                + y_plane[py1 * 64 + px0]
                + y_plane[py1 * 64 + px1]
                + 2)
                >> 2;
            let y_ac = y - y_avg;
            let c_idx = cy * 32 + cx;
            let cb = (cb_plane[c_idx] + ((acb * y_ac + 32) >> 6)).clamp(0, 255);
            let cr = (cr_plane[c_idx] + ((acr * y_ac + 32) >> 6)).clamp(0, 255);
            let (mut r, mut g, mut b) = ycbcr_to_rgb(y, cb, cr);
            let a = match a_plane {
                Some(ap) => {
                    let av = ap[y_idx].clamp(0, 255) as u8;
                    r = r.min(av);
                    g = g.min(av);
                    b = b.min(av);
                    av
                }
                None => 255,
            };
            let dst = row_base + px * 4;
            bgra[dst] = b;
            bgra[dst + 1] = g;
            bgra[dst + 2] = r;
            bgra[dst + 3] = a;
        }
    }
}

pub(crate) fn bgra_tile_to_ycbcr420_half_scalar(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 32 * 32],
    cb_plane: &mut [i32; 16 * 16],
    cr_plane: &mut [i32; 16 * 16],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    let mut cb_half = [0i32; 32 * 32];
    let mut cr_half = [0i32; 32 * 32];

    for hy in 0..32usize {
        let sy0 = (y0 as usize) + (hy * 2).min(max_y);
        let sy1 = (y0 as usize) + (hy * 2 + 1).min(max_y);
        let row0 = sy0 * stride;
        let row1 = sy1 * stride;
        for hx in 0..32usize {
            let sx0 = (x0 as usize) + (hx * 2).min(max_x);
            let sx1 = (x0 as usize) + (hx * 2 + 1).min(max_x);
            let i00 = row0 + sx0 * 4;
            let i01 = row0 + sx1 * 4;
            let i10 = row1 + sx0 * 4;
            let i11 = row1 + sx1 * 4;
            let b = (bgra[i00] as i32 + bgra[i01] as i32 + bgra[i10] as i32 + bgra[i11] as i32 + 2)
                >> 2;
            let g = (bgra[i00 + 1] as i32
                + bgra[i01 + 1] as i32
                + bgra[i10 + 1] as i32
                + bgra[i11 + 1] as i32
                + 2)
                >> 2;
            let r = (bgra[i00 + 2] as i32
                + bgra[i01 + 2] as i32
                + bgra[i10 + 2] as i32
                + bgra[i11 + 2] as i32
                + 2)
                >> 2;
            let (y, cb, cr) = rgb_to_ycbcr(r, g, b);
            let out_idx = hy * 32 + hx;
            y_plane[out_idx] = y;
            cb_half[out_idx] = cb;
            cr_half[out_idx] = cr;
        }
    }

    for cy in 0..16usize {
        let y2 = cy * 2;
        for cx in 0..16usize {
            let x2 = cx * 2;
            let i00 = y2 * 32 + x2;
            let i01 = i00 + 1;
            let i10 = i00 + 32;
            let i11 = i10 + 1;
            cb_plane[cy * 16 + cx] =
                (cb_half[i00] + cb_half[i01] + cb_half[i10] + cb_half[i11] + 2) >> 2;
            cr_plane[cy * 16 + cx] =
                (cr_half[i00] + cr_half[i01] + cr_half[i10] + cr_half[i11] + 2) >> 2;
        }
    }
}

pub(crate) fn ycbcr420_half_to_bgra_tile_scalar(
    y_plane: &[i32; 32 * 32],
    cb_plane: &[i32; 16 * 16],
    cr_plane: &[i32; 16 * 16],
    a_plane: Option<&[i32; 32 * 32]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    let stride = fb_w as usize * 4;
    let max_hx = (tw as usize).div_ceil(2).saturating_sub(1);
    let max_hy = (th as usize).div_ceil(2).saturating_sub(1);
    for py in 0..(th as usize) {
        let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let hy0 = py >> 1;
        let hy1 = if (py & 1) == 0 {
            hy0
        } else {
            (hy0 + 1).min(max_hy)
        };
        let r0 = hy0 * 32;
        let r1 = hy1 * 32;
        let cy = hy0 >> 1;
        for px in 0..(tw as usize) {
            let hx0 = px >> 1;
            let hx1 = if (px & 1) == 0 {
                hx0
            } else {
                (hx0 + 1).min(max_hx)
            };
            let y =
                (y_plane[r0 + hx0] + y_plane[r0 + hx1] + y_plane[r1 + hx0] + y_plane[r1 + hx1] + 2)
                    >> 2;
            let c_idx = cy * 16 + (hx0 >> 1);
            let (mut r, mut g, mut b) = ycbcr_to_rgb(y, cb_plane[c_idx], cr_plane[c_idx]);
            let a = match a_plane {
                Some(ap) => {
                    let av_i = (ap[r0 + hx0] + ap[r0 + hx1] + ap[r1 + hx0] + ap[r1 + hx1] + 2) >> 2;
                    let av = av_i.clamp(0, 255) as u8;
                    r = r.min(av);
                    g = g.min(av);
                    b = b.min(av);
                    av
                }
                None => 255,
            };
            let dst = row_base + px * 4;
            bgra[dst] = b;
            bgra[dst + 1] = g;
            bgra[dst + 2] = r;
            bgra[dst + 3] = a;
        }
    }
}

pub(crate) fn bgra_tile_to_ycbcr420_quarter_scalar(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 16 * 16],
    cb_plane: &mut [i32; 8 * 8],
    cr_plane: &mut [i32; 8 * 8],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    let mut cb_quarter = [0i32; 16 * 16];
    let mut cr_quarter = [0i32; 16 * 16];

    for qy in 0..16usize {
        let base_y = qy * 4;
        for qx in 0..16usize {
            let base_x = qx * 4;
            let mut sum_b = 0i32;
            let mut sum_g = 0i32;
            let mut sum_r = 0i32;
            for dy in 0..4usize {
                let sy = (y0 as usize) + (base_y + dy).min(max_y);
                let row = sy * stride;
                for dx in 0..4usize {
                    let sx = (x0 as usize) + (base_x + dx).min(max_x);
                    let idx = row + sx * 4;
                    sum_b += bgra[idx] as i32;
                    sum_g += bgra[idx + 1] as i32;
                    sum_r += bgra[idx + 2] as i32;
                }
            }
            let b = (sum_b + 8) >> 4;
            let g = (sum_g + 8) >> 4;
            let r = (sum_r + 8) >> 4;
            let (y, cb, cr) = rgb_to_ycbcr(r, g, b);
            let out_idx = qy * 16 + qx;
            y_plane[out_idx] = y;
            cb_quarter[out_idx] = cb;
            cr_quarter[out_idx] = cr;
        }
    }

    for cy in 0..8usize {
        let y2 = cy * 2;
        for cx in 0..8usize {
            let x2 = cx * 2;
            let i00 = y2 * 16 + x2;
            let i01 = i00 + 1;
            let i10 = i00 + 16;
            let i11 = i10 + 1;
            cb_plane[cy * 8 + cx] =
                (cb_quarter[i00] + cb_quarter[i01] + cb_quarter[i10] + cb_quarter[i11] + 2) >> 2;
            cr_plane[cy * 8 + cx] =
                (cr_quarter[i00] + cr_quarter[i01] + cr_quarter[i10] + cr_quarter[i11] + 2) >> 2;
        }
    }
}

pub(crate) fn ycbcr420_quarter_to_bgra_tile_scalar(
    y_plane: &[i32; 16 * 16],
    cb_plane: &[i32; 8 * 8],
    cr_plane: &[i32; 8 * 8],
    a_plane: Option<&[i32; 16 * 16]>,
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) {
    let stride = fb_w as usize * 4;
    let max_qx = (tw as usize).div_ceil(4).saturating_sub(1);
    let max_qy = (th as usize).div_ceil(4).saturating_sub(1);
    for py in 0..(th as usize) {
        let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let qy0 = py >> 2;
        let qy1 = (qy0 + 1).min(max_qy);
        let wy = (py & 3) as i32;
        let wy0 = 4 - wy;
        let r0 = qy0 * 16;
        let r1 = qy1 * 16;
        let cy = qy0 >> 1;
        for px in 0..(tw as usize) {
            let qx0 = px >> 2;
            let qx1 = (qx0 + 1).min(max_qx);
            let wx = (px & 3) as i32;
            let wx0 = 4 - wx;
            let top = y_plane[r0 + qx0] * wx0 + y_plane[r0 + qx1] * wx;
            let bot = y_plane[r1 + qx0] * wx0 + y_plane[r1 + qx1] * wx;
            let y = (top * wy0 + bot * wy + 8) >> 4;
            let c_idx = cy * 8 + (qx0 >> 1);
            let (mut r, mut g, mut b) = ycbcr_to_rgb(y, cb_plane[c_idx], cr_plane[c_idx]);
            let a = match a_plane {
                Some(ap) => {
                    let a_top = ap[r0 + qx0] * wx0 + ap[r0 + qx1] * wx;
                    let a_bot = ap[r1 + qx0] * wx0 + ap[r1 + qx1] * wx;
                    let av = ((a_top * wy0 + a_bot * wy + 8) >> 4).clamp(0, 255) as u8;
                    r = r.min(av);
                    g = g.min(av);
                    b = b.min(av);
                    av
                }
                None => 255,
            };
            let dst = row_base + px * 4;
            bgra[dst] = b;
            bgra[dst + 1] = g;
            bgra[dst + 2] = r;
            bgra[dst + 3] = a;
        }
    }
}

pub(crate) fn tile_equals_shifted_scalar(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> bool {
    let stride = fb_w as usize * 4;
    let row_bytes = tw as usize * 4;
    for py in 0..(th as usize) {
        let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_off = (dy as usize + py) * stride + (dx as usize) * 4;
        if src_fb[s_off..s_off + row_bytes] != dst_fb[d_off..d_off + row_bytes] {
            return false;
        }
    }
    true
}

pub(crate) fn tile_is_opaque_scalar(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> bool {
    let stride = fb_w as usize * 4;
    for py in 0..(th as usize) {
        let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            if bgra[row_base + px * 4 + 3] != 255 {
                return false;
            }
        }
    }
    true
}

pub(crate) fn count_identical_pixels_scalar(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> usize {
    let stride = fb_w as usize * 4;
    let mut same = 0usize;
    for py in 0..(th as usize) {
        let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = off + px * 4;
            if ref_bgra[p..p + 4] == cur_bgra[p..p + 4] {
                same += 1;
            }
        }
    }
    same
}

#[inline(always)]
pub(crate) fn xor_encode_row_scalar(ref_row: &mut [u8], cur_row: &[u8], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + cur_row.len(), 0);
    let dst = &mut out[start..start + cur_row.len()];
    for ((d, r), &c) in dst.iter_mut().zip(ref_row.iter_mut()).zip(cur_row.iter()) {
        *d = c ^ *r;
        *r = c;
    }
}

#[inline(always)]
pub(crate) fn xor_decode_row_scalar(dst_row: &mut [u8], src_row: &[u8]) {
    for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
        *d ^= s;
    }
}

pub(crate) fn deblock_and_sao_plane_scalar(
    plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    q_dc: i32,
) {
    let beta = (q_dc + 4).clamp(6, 36);
    let tc = ((q_dc + 3) >> 2).clamp(1, 10);
    let active_w = (blocks_x * 8).min(plane_dim);
    let active_h = (blocks_y * 8).min(plane_dim);

    for by in 0..blocks_y {
        for r in 0..8 {
            let y = by * 8 + r;
            if y >= active_h {
                continue;
            }
            let row_off = y * plane_dim;
            for bx in 1..blocks_x {
                let x = bx * 8;
                let p1 = plane[row_off + x - 2];
                let p0 = plane[row_off + x - 1];
                let q0 = plane[row_off + x];
                let q1 = plane[row_off + x + 1];
                if (p0 - q0).abs() < beta
                    && (p1 - p0).abs() < (beta >> 1)
                    && (q1 - q0).abs() < (beta >> 1)
                {
                    let delta = (((q0 - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                    plane[row_off + x - 1] = (p0 + delta).clamp(0, 255);
                    plane[row_off + x] = (q0 - delta).clamp(0, 255);
                    let delta1 = (delta >> 1).clamp(-(tc >> 1), tc >> 1);
                    plane[row_off + x - 2] = (p1 + delta1).clamp(0, 255);
                    plane[row_off + x + 1] = (q1 - delta1).clamp(0, 255);
                }
            }
        }
    }

    for bx in 0..blocks_x {
        for c in 0..8 {
            let x = bx * 8 + c;
            if x >= active_w {
                continue;
            }
            for by in 1..blocks_y {
                let y = by * 8;
                let p1 = plane[(y - 2) * plane_dim + x];
                let p0 = plane[(y - 1) * plane_dim + x];
                let q0 = plane[y * plane_dim + x];
                let q1 = plane[(y + 1) * plane_dim + x];
                if (p0 - q0).abs() < beta
                    && (p1 - p0).abs() < (beta >> 1)
                    && (q1 - q0).abs() < (beta >> 1)
                {
                    let delta = (((q0 - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                    plane[(y - 1) * plane_dim + x] = (p0 + delta).clamp(0, 255);
                    plane[y * plane_dim + x] = (q0 - delta).clamp(0, 255);
                    let delta1 = (delta >> 1).clamp(-(tc >> 1), tc >> 1);
                    plane[(y - 2) * plane_dim + x] = (p1 + delta1).clamp(0, 255);
                    plane[(y + 1) * plane_dim + x] = (q1 - delta1).clamp(0, 255);
                }
            }
        }
    }

    let sao_thresh = (beta >> 1).max(3);
    for by in 0..blocks_y {
        for r in 0..8 {
            let y = by * 8 + r;
            if y >= active_h {
                continue;
            }
            let row_off = y * plane_dim;
            for bx in 0..blocks_x {
                let base = row_off + bx * 8;
                let mut line = [0i32; 8];
                line.copy_from_slice(&plane[base..base + 8]);
                for c in 1..7usize {
                    let prev = line[c - 1];
                    let cur = line[c];
                    let next = line[c + 1];
                    let d_left = cur - prev;
                    let d_right = cur - next;
                    if d_left.abs() < sao_thresh && d_right.abs() < sao_thresh {
                        if d_left > 0 && d_right > 0 {
                            let step = ((d_left.min(d_right) + 1) >> 2).clamp(1, 2);
                            plane[base + c] = (cur - step).clamp(0, 255);
                        } else if d_left < 0 && d_right < 0 {
                            let step = (((-d_left).min(-d_right) + 1) >> 2).clamp(1, 2);
                            plane[base + c] = (cur + step).clamp(0, 255);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;
