//! BGRA to YCbCr and back, for tiles of full, half and quarter size, with half-pixel motion.

use crate::smart_tile::{simd, use_simd};

/// Predicts a 64x64 tile's 4:2:0 YCbCr reference planes from `prev_bgra` using 4 independent
/// `32x32` quadrant half-pel motion vectors `quad_mvs = [TL, TR, BL, BR]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn bgra_tile_to_ycbcr420_quad_mvs(
    prev_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    quad_mvs: [(i8, i8); 4],
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 32 * 32],
    cr_plane: &mut [i32; 32 * 32],
) {
    let stride = fb_w as usize * 4;
    for (q_idx, &(dx_h, dy_h)) in quad_mvs.iter().enumerate() {
        let qx = (q_idx & 1) * 32;
        let qy = (q_idx >> 1) * 32;
        let sx_h = ((x0 as i32 + qx as i32) * 2 - dx_h as i32) as usize;
        let sy_h = ((y0 as i32 + qy as i32) * 2 - dy_h as i32) as usize;
        let bx = sx_h >> 1;
        let by = sy_h >> 1;
        let hx = sx_h & 1;
        let hy = sy_h & 1;

        for cy in 0..16usize {
            let py0 = cy * 2;
            let py1 = py0 + 1;
            for cx in 0..16usize {
                let px0 = cx * 2;
                let px1 = px0 + 1;
                let mut cb_sum = 0i32;
                let mut cr_sum = 0i32;
                for &(py, px) in &[(py0, px0), (py0, px1), (py1, px0), (py1, px1)] {
                    let sy0 = (by + py) * stride;
                    let sy1 = (by + py + hy) * stride;
                    let sx0 = (bx + px) * 4;
                    let sx1 = (bx + px + hx) * 4;
                    let (r, g, b) = if hx == 0 && hy == 0 {
                        let p = sy0 + sx0;
                        (
                            prev_bgra[p + 2] as i32,
                            prev_bgra[p + 1] as i32,
                            prev_bgra[p] as i32,
                        )
                    } else {
                        let p00 = sy0 + sx0;
                        let p01 = sy0 + sx1;
                        let p10 = sy1 + sx0;
                        let p11 = sy1 + sx1;
                        let b = (prev_bgra[p00] as i32
                            + prev_bgra[p01] as i32
                            + prev_bgra[p10] as i32
                            + prev_bgra[p11] as i32
                            + 2)
                            >> 2;
                        let g = (prev_bgra[p00 + 1] as i32
                            + prev_bgra[p01 + 1] as i32
                            + prev_bgra[p10 + 1] as i32
                            + prev_bgra[p11 + 1] as i32
                            + 2)
                            >> 2;
                        let r = (prev_bgra[p00 + 2] as i32
                            + prev_bgra[p01 + 2] as i32
                            + prev_bgra[p10 + 2] as i32
                            + prev_bgra[p11 + 2] as i32
                            + 2)
                            >> 2;
                        (r, g, b)
                    };
                    let (yv, cbv, crv) = rgb_to_ycbcr(r, g, b);
                    y_plane[(qy + py) * 64 + (qx + px)] = yv;
                    cb_sum += cbv;
                    cr_sum += crv;
                }
                let c_idx = ((qy >> 1) + cy) * 32 + ((qx >> 1) + cx);
                cb_plane[c_idx] = (cb_sum + 2) >> 2;
                cr_plane[c_idx] = (cr_sum + 2) >> 2;
            }
        }
    }
}

/// Converts a BGRA tile at half-pel origin `(x0_hpel, y0_hpel)` into full-resolution 4:4:4 YCbCr
/// planes (`64x64` each, padded by repeating edge pixels) for `FLAG_CHROMA_444`.
#[allow(clippy::too_many_arguments)]
pub(super) fn bgra_tile_to_ycbcr444_hpel(
    bgra: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    tw: u32,
    th: u32,
    y_plane: &mut [i32; 64 * 64],
    cb_plane: &mut [i32; 64 * 64],
    cr_plane: &mut [i32; 64 * 64],
) {
    let stride = fb_w as usize * 4;
    let max_x = (tw as usize).saturating_sub(1);
    let max_y = (th as usize).saturating_sub(1);
    let base_x = (x0_hpel >> 1) as usize;
    let base_y = (y0_hpel >> 1) as usize;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    for py in 0..64usize {
        let sy0 = base_y + py.min(max_y);
        let sy1 = base_y + (py + hy).min(max_y);
        let row0 = sy0 * stride;
        let row1 = sy1 * stride;
        for px in 0..64usize {
            let sx0 = base_x + px.min(max_x);
            let sx1 = base_x + (px + hx).min(max_x);
            let (r, g, b) = if hx == 0 && hy == 0 {
                let p = row0 + sx0 * 4;
                (bgra[p + 2] as i32, bgra[p + 1] as i32, bgra[p] as i32)
            } else {
                let p00 = row0 + sx0 * 4;
                let p01 = row0 + sx1 * 4;
                let p10 = row1 + sx0 * 4;
                let p11 = row1 + sx1 * 4;
                let b =
                    (bgra[p00] as i32 + bgra[p01] as i32 + bgra[p10] as i32 + bgra[p11] as i32 + 2)
                        >> 2;
                let g = (bgra[p00 + 1] as i32
                    + bgra[p01 + 1] as i32
                    + bgra[p10 + 1] as i32
                    + bgra[p11 + 1] as i32
                    + 2)
                    >> 2;
                let r = (bgra[p00 + 2] as i32
                    + bgra[p01 + 2] as i32
                    + bgra[p10 + 2] as i32
                    + bgra[p11 + 2] as i32
                    + 2)
                    >> 2;
                (r, g, b)
            };
            let (yv, cbv, crv) = rgb_to_ycbcr(r, g, b);
            let idx = py * 64 + px;
            y_plane[idx] = yv;
            cb_plane[idx] = cbv;
            cr_plane[idx] = crv;
        }
    }
}

/// Converts full-resolution 4:4:4 YCbCr (+ optional Alpha) planes back to BGRA.
#[allow(clippy::too_many_arguments)]
pub(super) fn ycbcr444_to_bgra_tile(
    y_plane: &[i32; 64 * 64],
    cb_plane: &[i32; 64 * 64],
    cr_plane: &[i32; 64 * 64],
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
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let idx = py * 64 + px;
            let a = a_plane.map_or(255, |ap| ap[idx].clamp(0, 255) as u8);
            let (r, g, b) = ycbcr_to_rgb(y_plane[idx], cb_plane[idx], cr_plane[idx]);
            let p = row_off + px * 4;
            bgra[p] = b.min(a);
            bgra[p + 1] = g.min(a);
            bgra[p + 2] = r.min(a);
            bgra[p + 3] = a;
        }
    }
}

#[inline]
pub(super) fn rgb_to_ycbcr(r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    let y = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255);
    let cb = (((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128).clamp(0, 255);
    let cr = (((128 * r - 107 * g - 21 * b + 128) >> 8) + 128).clamp(0, 255);
    (y, cb, cr)
}

#[inline]
pub(super) fn ycbcr_to_rgb(y: i32, cb: i32, cr: i32) -> (u8, u8, u8) {
    let c = cb - 128;
    let d = cr - 128;
    let r = (y + ((359 * d + 128) >> 8)).clamp(0, 255) as u8;
    let g = (y - ((88 * c + 183 * d + 128) >> 8)).clamp(0, 255) as u8;
    let b = (y + ((454 * c + 128) >> 8)).clamp(0, 255) as u8;
    (r, g, b)
}

/// Extract a tile `(x0, y0, tw, th)` from a BGRA framebuffer into padded 64x64 Y and 32x32 Cb/Cr planes.
/// Edge pixels are replicated to fill partial tiles so 8x8 DCT blocks have no artificial sharp borders.
#[allow(clippy::too_many_arguments)]
pub(super) fn bgra_tile_to_ycbcr420(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::bgra_tile_to_ycbcr420(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::bgra_tile_to_ycbcr420_scalar(bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane);
}

/// Extract a motion-predicted tile `(x0_hpel, y0_hpel)` (half-pixel units: `2 * sx + hx`, `2 * sy + hy`)
/// into padded 64x64 Y and 32x32 Cb/Cr planes using bit-exact integer bilinear interpolation.
#[allow(clippy::too_many_arguments)]
pub(super) fn bgra_tile_to_ycbcr420_hpel(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420_hpel(
                    bgra, fb_w, x0_hpel, y0_hpel, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    simd::bgra_tile_to_ycbcr420_hpel_scalar(
        bgra, fb_w, x0_hpel, y0_hpel, tw, th, y_plane, cb_plane, cr_plane,
    );
}

/// Write reconstructed 64x64 Y + 32x32 Cb/Cr (+ optional 64x64 Alpha) planes back into a BGRA tile.
/// When `a_plane` is `Some`, RGB channels are clamped to `<= A` to preserve valid premultiplied ARGB8888.
#[allow(clippy::too_many_arguments)]
pub(super) fn ycbcr420_to_bgra_tile(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::ycbcr420_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::ycbcr420_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ycbcr420_cfl_to_bgra_tile(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_cfl_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0,
                    tw, th,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            unsafe {
                simd::neon::ycbcr420_cfl_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0,
                    tw, th,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    simd::ycbcr420_cfl_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0, tw, th,
    );
}

/// Extract the alpha channel of a tile `(x0, y0, tw, th)` into a padded 64x64 plane.
pub(super) fn bgra_tile_to_alpha(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 64 * 64],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for py in 0..64usize {
        let sy = (y0 as usize) + py.min(max_y);
        let row_base = sy * stride;
        for px in 0..64usize {
            let sx = (x0 as usize) + px.min(max_x);
            a_plane[py * 64 + px] = bgra[row_base + sx * 4 + 3] as i32;
        }
    }
}

/// Extract the alpha channel of a motion-predicted tile `(x0_hpel, y0_hpel)` into a padded 64x64 plane.
pub(super) fn bgra_tile_to_alpha_hpel(
    bgra: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 64 * 64],
) {
    let sx = x0_hpel >> 1;
    let sy = y0_hpel >> 1;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    if hx == 0 && hy == 0 {
        bgra_tile_to_alpha(bgra, fb_w, sx, sy, tw, th, a_plane);
        return;
    }
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for py in 0..64usize {
        let cy0 = py.min(max_y);
        let cy1 = (cy0 + hy).min(max_y);
        let row0 = (sy as usize + cy0) * stride;
        let row1 = (sy as usize + cy1) * stride;
        for px in 0..64usize {
            let cx0 = px.min(max_x);
            let cx1 = (cx0 + hx).min(max_x);
            let a00 = bgra[row0 + (sx as usize + cx0) * 4 + 3] as i32;
            let a01 = bgra[row0 + (sx as usize + cx1) * 4 + 3] as i32;
            let a10 = bgra[row1 + (sx as usize + cx0) * 4 + 3] as i32;
            let a11 = bgra[row1 + (sx as usize + cx1) * 4 + 3] as i32;
            a_plane[py * 64 + px] = match (hx, hy) {
                (1, 0) => (a00 + a01 + 1) >> 1,
                (0, 1) => (a00 + a10 + 1) >> 1,
                _ => (a00 + a01 + a10 + a11 + 2) >> 2,
            };
        }
    }
}

/// Extract a 2x2-downsampled tile `(x0, y0, tw, th)` into padded 32x32 Y and 16x16 Cb/Cr planes.
/// Used for progressive fast motion/scroll encoding at HiDPI (4x fewer pixels & DCT blocks).
#[allow(clippy::too_many_arguments)]
pub(super) fn bgra_tile_to_ycbcr420_half(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420_half(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    simd::bgra_tile_to_ycbcr420_half_scalar(
        bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
    );
}

/// Write reconstructed 32x32 Y + 16x16 Cb/Cr (+ optional 32x32 Alpha) planes back into a BGRA tile
/// using deterministic integer bilinear upscaling (bit-identical on encoder and decoder).
#[allow(clippy::too_many_arguments)]
pub(super) fn ycbcr420_half_to_bgra_tile(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_half_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    simd::ycbcr420_half_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
    );
}

/// Extract a 2x2-downsampled alpha plane `(32x32)` for a tile `(x0, y0, tw, th)`.
pub(super) fn bgra_tile_to_alpha_half(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 32 * 32],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for hy in 0..32usize {
        let sy0 = (y0 as usize) + (hy * 2).min(max_y);
        let sy1 = (y0 as usize) + (hy * 2 + 1).min(max_y);
        let row0 = sy0 * stride;
        let row1 = sy1 * stride;
        for hx in 0..32usize {
            let sx0 = (x0 as usize) + (hx * 2).min(max_x);
            let sx1 = (x0 as usize) + (hx * 2 + 1).min(max_x);
            let a00 = bgra[row0 + sx0 * 4 + 3] as i32;
            let a01 = bgra[row0 + sx1 * 4 + 3] as i32;
            let a10 = bgra[row1 + sx0 * 4 + 3] as i32;
            let a11 = bgra[row1 + sx1 * 4 + 3] as i32;
            a_plane[hy * 32 + hx] = (a00 + a01 + a10 + a11 + 2) >> 2;
        }
    }
}

/// Extract a 4x4-downsampled tile `(x0, y0, tw, th)` into padded 16x16 Y and 8x8 Cb/Cr planes.
/// Used as a heavy-congestion fallback for large HiDPI video/motion updates (16x fewer pixels).
#[allow(clippy::too_many_arguments)]
pub(super) fn bgra_tile_to_ycbcr420_quarter(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::bgra_tile_to_ycbcr420_quarter(
                    bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
                );
            }
            return;
        }
    }
    simd::bgra_tile_to_ycbcr420_quarter_scalar(
        bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane,
    );
}

/// Write reconstructed 16x16 Y + 8x8 Cb/Cr (+ optional 16x16 Alpha) planes back into a BGRA tile
/// using deterministic integer 4x4 bilinear upscaling (bit-identical on encoder and decoder).
#[allow(clippy::too_many_arguments)]
pub(super) fn ycbcr420_quarter_to_bgra_tile(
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::ycbcr420_quarter_to_bgra_tile(
                    y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
                );
            }
            return;
        }
    }
    simd::ycbcr420_quarter_to_bgra_tile_scalar(
        y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
    );
}

/// Extract a 4x4-downsampled alpha plane `(16x16)` for a tile `(x0, y0, tw, th)`.
pub(super) fn bgra_tile_to_alpha_quarter(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    a_plane: &mut [i32; 16 * 16],
) {
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    for qy in 0..16usize {
        let base_y = qy * 4;
        for qx in 0..16usize {
            let base_x = qx * 4;
            let mut sum_a = 0i32;
            for dy in 0..4usize {
                let sy = (y0 as usize) + (base_y + dy).min(max_y);
                let row = sy * stride;
                for dx in 0..4usize {
                    let sx = (x0 as usize) + (base_x + dx).min(max_x);
                    sum_a += bgra[row + sx * 4 + 3] as i32;
                }
            }
            a_plane[qy * 16 + qx] = (sum_a + 8) >> 4;
        }
    }
}

/// Converts reconstructed 4:2:0 YCbCr (+ optional Alpha) planes back to BGRA, writing **only**
/// pixels inside `16x16` quadrants whose bit is set in `dirty_mask`.
#[allow(clippy::too_many_arguments)]
pub(super) fn ycbcr420_to_bgra_tile_masked(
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
    dirty_mask: u16,
) {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            if (dirty_mask & (1u16 << (sby * sb_cols + sbx))) == 0 {
                continue;
            }
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            for py in py0..py1 {
                let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
                let cy = py >> 1;
                for px in px0..px1 {
                    let y_idx = py * 64 + px;
                    let c_idx = cy * 32 + (px >> 1);
                    let (mut r, mut g, mut b) =
                        ycbcr_to_rgb(y_plane[y_idx], cb_plane[c_idx], cr_plane[c_idx]);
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
    }
}
