use super::*;
use std::arch::aarch64::*;

/// The 4 values of `v` from `at`.
#[target_feature(enable = "neon")]
#[inline]
fn load(v: &[i32], at: usize) -> int32x4_t {
    let v = &v[at..at + 4];
    // SAFETY: `v` is 16 bytes to read.
    unsafe { vld1q_s32(v.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store(v: &mut [i32], at: usize, x: int32x4_t) {
    let v = &mut v[at..at + 4];
    // SAFETY: `v` is 16 bytes to write.
    unsafe { vst1q_s32(v.as_mut_ptr(), x) }
}

/// The 2 values of `v` from `at`.
#[target_feature(enable = "neon")]
#[inline]
fn load2(v: &[i32], at: usize) -> int32x2_t {
    let v = &v[at..at + 2];
    // SAFETY: `v` is 8 bytes to read.
    unsafe { vld1_s32(v.as_ptr()) }
}

/// The 4 pixels of `v` from the byte at `at`.
#[target_feature(enable = "neon")]
#[inline]
fn load_pixels(v: &[u8], at: usize) -> uint32x4_t {
    let v = &v[at..at + 16];
    // SAFETY: `v` is 16 bytes to read, and bytes need no alignment.
    vreinterpretq_u32_u8(unsafe { vld1q_u8(v.as_ptr()) })
}

#[target_feature(enable = "neon")]
#[inline]
fn store_pixels(v: &mut [u8], at: usize, x: uint32x4_t) {
    let v = &mut v[at..at + 16];
    // SAFETY: `v` is 16 bytes to write, and bytes need no alignment.
    unsafe { vst1q_u8(v.as_mut_ptr(), vreinterpretq_u8_u32(x)) }
}

#[target_feature(enable = "neon")]
#[inline]
fn transpose_4x4_s32(
    r0: &mut int32x4_t,
    r1: &mut int32x4_t,
    r2: &mut int32x4_t,
    r3: &mut int32x4_t,
) {
    let t0 = vtrnq_s32(*r0, *r1);
    let t1 = vtrnq_s32(*r2, *r3);
    *r0 = vcombine_s32(vget_low_s32(t0.0), vget_low_s32(t1.0));
    *r1 = vcombine_s32(vget_low_s32(t0.1), vget_low_s32(t1.1));
    *r2 = vcombine_s32(vget_high_s32(t0.0), vget_high_s32(t1.0));
    *r3 = vcombine_s32(vget_high_s32(t0.1), vget_high_s32(t1.1));
}

#[target_feature(enable = "neon")]
#[inline]
fn dct_1d_4cols(
    r0: &mut int32x4_t,
    r1: &mut int32x4_t,
    r2: &mut int32x4_t,
    r3: &mut int32x4_t,
    r4: &mut int32x4_t,
    r5: &mut int32x4_t,
    r6: &mut int32x4_t,
    r7: &mut int32x4_t,
    shift: i32,
) {
    let round = vdupq_n_s32(1i32 << (shift - 1));
    let neg_shift = vdupq_n_s32(-shift);

    let s0 = vaddq_s32(*r0, *r7);
    let s1 = vaddq_s32(*r1, *r6);
    let s2 = vaddq_s32(*r2, *r5);
    let s3 = vaddq_s32(*r3, *r4);
    let d0 = vsubq_s32(*r0, *r7);
    let d1 = vsubq_s32(*r1, *r6);
    let d2 = vsubq_s32(*r2, *r5);
    let d3 = vsubq_s32(*r3, *r4);

    let y0 = vaddq_s32(
        vmulq_n_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)), C4),
        round,
    );
    let y1 = vaddq_s32(
        vaddq_s32(
            vaddq_s32(vmulq_n_s32(d0, C1), vmulq_n_s32(d1, C3)),
            vaddq_s32(vmulq_n_s32(d2, C5), vmulq_n_s32(d3, C7)),
        ),
        round,
    );
    let y2 = vaddq_s32(
        vsubq_s32(
            vaddq_s32(vmulq_n_s32(s0, C2), vmulq_n_s32(s1, C6)),
            vaddq_s32(vmulq_n_s32(s2, C6), vmulq_n_s32(s3, C2)),
        ),
        round,
    );
    let y3 = vaddq_s32(
        vsubq_s32(
            vsubq_s32(vmulq_n_s32(d0, C3), vmulq_n_s32(d1, C7)),
            vaddq_s32(vmulq_n_s32(d2, C1), vmulq_n_s32(d3, C5)),
        ),
        round,
    );
    let y4 = vaddq_s32(
        vmulq_n_s32(vsubq_s32(vaddq_s32(s0, s3), vaddq_s32(s1, s2)), C4),
        round,
    );
    let y5 = vaddq_s32(
        vaddq_s32(
            vsubq_s32(vmulq_n_s32(d0, C5), vmulq_n_s32(d1, C1)),
            vaddq_s32(vmulq_n_s32(d2, C7), vmulq_n_s32(d3, C3)),
        ),
        round,
    );
    let y6 = vaddq_s32(
        vsubq_s32(
            vaddq_s32(vmulq_n_s32(s0, C6), vmulq_n_s32(s2, C2)),
            vaddq_s32(vmulq_n_s32(s1, C2), vmulq_n_s32(s3, C6)),
        ),
        round,
    );
    let y7 = vaddq_s32(
        vsubq_s32(
            vaddq_s32(vmulq_n_s32(d0, C7), vmulq_n_s32(d2, C3)),
            vaddq_s32(vmulq_n_s32(d1, C5), vmulq_n_s32(d3, C1)),
        ),
        round,
    );

    *r0 = vshlq_s32(y0, neg_shift);
    *r1 = vshlq_s32(y1, neg_shift);
    *r2 = vshlq_s32(y2, neg_shift);
    *r3 = vshlq_s32(y3, neg_shift);
    *r4 = vshlq_s32(y4, neg_shift);
    *r5 = vshlq_s32(y5, neg_shift);
    *r6 = vshlq_s32(y6, neg_shift);
    *r7 = vshlq_s32(y7, neg_shift);
}

#[target_feature(enable = "neon")]
#[inline]
fn idct_1d_4cols(
    r0: &mut int32x4_t,
    r1: &mut int32x4_t,
    r2: &mut int32x4_t,
    r3: &mut int32x4_t,
    r4: &mut int32x4_t,
    r5: &mut int32x4_t,
    r6: &mut int32x4_t,
    r7: &mut int32x4_t,
    shift: i32,
) {
    let round = vdupq_n_s32(1i32 << (shift - 1));
    let neg_shift = vdupq_n_s32(-shift);

    let a0 = vmulq_n_s32(vaddq_s32(*r0, *r4), C4);
    let a1 = vmulq_n_s32(vsubq_s32(*r0, *r4), C4);
    let b0 = vaddq_s32(vmulq_n_s32(*r2, C2), vmulq_n_s32(*r6, C6));
    let b1 = vsubq_s32(vmulq_n_s32(*r2, C6), vmulq_n_s32(*r6, C2));

    let e0 = vaddq_s32(a0, b0);
    let e1 = vaddq_s32(a1, b1);
    let e2 = vsubq_s32(a1, b1);
    let e3 = vsubq_s32(a0, b0);

    let o0 = vaddq_s32(
        vaddq_s32(vmulq_n_s32(*r1, C1), vmulq_n_s32(*r3, C3)),
        vaddq_s32(vmulq_n_s32(*r5, C5), vmulq_n_s32(*r7, C7)),
    );
    let o1 = vsubq_s32(
        vsubq_s32(vmulq_n_s32(*r1, C3), vmulq_n_s32(*r3, C7)),
        vaddq_s32(vmulq_n_s32(*r5, C1), vmulq_n_s32(*r7, C5)),
    );
    let o2 = vaddq_s32(
        vsubq_s32(vmulq_n_s32(*r1, C5), vmulq_n_s32(*r3, C1)),
        vaddq_s32(vmulq_n_s32(*r5, C7), vmulq_n_s32(*r7, C3)),
    );
    let o3 = vsubq_s32(
        vaddq_s32(vmulq_n_s32(*r1, C7), vmulq_n_s32(*r5, C3)),
        vaddq_s32(vmulq_n_s32(*r3, C5), vmulq_n_s32(*r7, C1)),
    );

    *r0 = vshlq_s32(vaddq_s32(vaddq_s32(e0, o0), round), neg_shift);
    *r1 = vshlq_s32(vaddq_s32(vaddq_s32(e1, o1), round), neg_shift);
    *r2 = vshlq_s32(vaddq_s32(vaddq_s32(e2, o2), round), neg_shift);
    *r3 = vshlq_s32(vaddq_s32(vaddq_s32(e3, o3), round), neg_shift);
    *r4 = vshlq_s32(vaddq_s32(vsubq_s32(e3, o3), round), neg_shift);
    *r5 = vshlq_s32(vaddq_s32(vsubq_s32(e2, o2), round), neg_shift);
    *r6 = vshlq_s32(vaddq_s32(vsubq_s32(e1, o1), round), neg_shift);
    *r7 = vshlq_s32(vaddq_s32(vsubq_s32(e0, o0), round), neg_shift);
}

#[target_feature(enable = "neon")]
pub(crate) fn dct_8x8(input: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    // Transpose 8x8 via two 4x4 blocks per half and run 1D row DCTs
    for half in 0..2 {
        let r_base = half * 4;
        let mut l0 = load(input, r_base * 8);
        let mut l1 = load(input, (r_base + 1) * 8);
        let mut l2 = load(input, (r_base + 2) * 8);
        let mut l3 = load(input, (r_base + 3) * 8);
        let mut h0 = load(input, r_base * 8 + 4);
        let mut h1 = load(input, (r_base + 1) * 8 + 4);
        let mut h2 = load(input, (r_base + 2) * 8 + 4);
        let mut h3 = load(input, (r_base + 3) * 8 + 4);
        transpose_4x4_s32(&mut l0, &mut l1, &mut l2, &mut l3);
        transpose_4x4_s32(&mut h0, &mut h1, &mut h2, &mut h3);
        dct_1d_4cols(
            &mut l0, &mut l1, &mut l2, &mut l3, &mut h0, &mut h1, &mut h2, &mut h3, 11,
        );
        transpose_4x4_s32(&mut l0, &mut l1, &mut l2, &mut l3);
        transpose_4x4_s32(&mut h0, &mut h1, &mut h2, &mut h3);
        store(&mut tmp, r_base * 8, l0);
        store(&mut tmp, (r_base + 1) * 8, l1);
        store(&mut tmp, (r_base + 2) * 8, l2);
        store(&mut tmp, (r_base + 3) * 8, l3);
        store(&mut tmp, r_base * 8 + 4, h0);
        store(&mut tmp, (r_base + 1) * 8 + 4, h1);
        store(&mut tmp, (r_base + 2) * 8 + 4, h2);
        store(&mut tmp, (r_base + 3) * 8 + 4, h3);
    }

    let mut out = [0i32; 64];
    for col_half in 0..2 {
        let c_off = col_half * 4;
        let mut r0 = load(&tmp, c_off);
        let mut r1 = load(&tmp, 8 + c_off);
        let mut r2 = load(&tmp, 16 + c_off);
        let mut r3 = load(&tmp, 24 + c_off);
        let mut r4 = load(&tmp, 32 + c_off);
        let mut r5 = load(&tmp, 40 + c_off);
        let mut r6 = load(&tmp, 48 + c_off);
        let mut r7 = load(&tmp, 56 + c_off);
        dct_1d_4cols(
            &mut r0, &mut r1, &mut r2, &mut r3, &mut r4, &mut r5, &mut r6, &mut r7, 17,
        );
        store(&mut out, c_off, r0);
        store(&mut out, 8 + c_off, r1);
        store(&mut out, 16 + c_off, r2);
        store(&mut out, 24 + c_off, r3);
        store(&mut out, 32 + c_off, r4);
        store(&mut out, 40 + c_off, r5);
        store(&mut out, 48 + c_off, r6);
        store(&mut out, 56 + c_off, r7);
    }
    out
}

#[target_feature(enable = "neon")]
pub(crate) fn idct_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for col_half in 0..2 {
        let c_off = col_half * 4;
        let mut r0 = load(coeffs, c_off);
        let mut r1 = load(coeffs, 8 + c_off);
        let mut r2 = load(coeffs, 16 + c_off);
        let mut r3 = load(coeffs, 24 + c_off);
        let mut r4 = load(coeffs, 32 + c_off);
        let mut r5 = load(coeffs, 40 + c_off);
        let mut r6 = load(coeffs, 48 + c_off);
        let mut r7 = load(coeffs, 56 + c_off);
        idct_1d_4cols(
            &mut r0, &mut r1, &mut r2, &mut r3, &mut r4, &mut r5, &mut r6, &mut r7, 11,
        );
        store(&mut tmp, c_off, r0);
        store(&mut tmp, 8 + c_off, r1);
        store(&mut tmp, 16 + c_off, r2);
        store(&mut tmp, 24 + c_off, r3);
        store(&mut tmp, 32 + c_off, r4);
        store(&mut tmp, 40 + c_off, r5);
        store(&mut tmp, 48 + c_off, r6);
        store(&mut tmp, 56 + c_off, r7);
    }

    let mut out = [0i32; 64];
    for half in 0..2 {
        let r_base = half * 4;
        let mut r0 = load(&tmp, r_base * 8);
        let mut r1 = load(&tmp, (r_base + 1) * 8);
        let mut r2 = load(&tmp, (r_base + 2) * 8);
        let mut r3 = load(&tmp, (r_base + 3) * 8);
        let mut r4 = load(&tmp, r_base * 8 + 4);
        let mut r5 = load(&tmp, (r_base + 1) * 8 + 4);
        let mut r6 = load(&tmp, (r_base + 2) * 8 + 4);
        let mut r7 = load(&tmp, (r_base + 3) * 8 + 4);
        transpose_4x4_s32(&mut r0, &mut r1, &mut r2, &mut r3);
        transpose_4x4_s32(&mut r4, &mut r5, &mut r6, &mut r7);
        idct_1d_4cols(
            &mut r0, &mut r1, &mut r2, &mut r3, &mut r4, &mut r5, &mut r6, &mut r7, 17,
        );
        transpose_4x4_s32(&mut r0, &mut r1, &mut r2, &mut r3);
        transpose_4x4_s32(&mut r4, &mut r5, &mut r6, &mut r7);
        store(&mut out, r_base * 8, r0);
        store(&mut out, (r_base + 1) * 8, r1);
        store(&mut out, (r_base + 2) * 8, r2);
        store(&mut out, (r_base + 3) * 8, r3);
        store(&mut out, r_base * 8 + 4, r4);
        store(&mut out, (r_base + 1) * 8 + 4, r5);
        store(&mut out, (r_base + 2) * 8 + 4, r6);
        store(&mut out, (r_base + 3) * 8 + 4, r7);
    }
    out
}

#[target_feature(enable = "neon")]
#[inline]
fn rgb_to_ycbcr_4px(b: int32x4_t, g: int32x4_t, r: int32x4_t) -> (int32x4_t, int32x4_t, int32x4_t) {
    let zero = vdupq_n_s32(0);
    let max255 = vdupq_n_s32(255);
    let c128 = vdupq_n_s32(128);

    let y_num = vaddq_s32(
        vaddq_s32(vmulq_n_s32(r, 77), vmulq_n_s32(g, 150)),
        vaddq_s32(vmulq_n_s32(b, 29), c128),
    );
    let y = vminq_s32(vmaxq_s32(vshrq_n_s32(y_num, 8), zero), max255);

    let cb_num = vaddq_s32(
        vaddq_s32(vmulq_n_s32(r, -43), vmulq_n_s32(g, -85)),
        vaddq_s32(vshlq_n_s32(b, 7), c128),
    );
    let cb = vminq_s32(
        vmaxq_s32(vaddq_s32(vshrq_n_s32(cb_num, 8), c128), zero),
        max255,
    );

    let cr_num = vaddq_s32(
        vaddq_s32(vshlq_n_s32(r, 7), vmulq_n_s32(g, -107)),
        vaddq_s32(vmulq_n_s32(b, -21), c128),
    );
    let cr = vminq_s32(
        vmaxq_s32(vaddq_s32(vshrq_n_s32(cr_num, 8), c128), zero),
        max255,
    );

    (y, cb, cr)
}

#[target_feature(enable = "neon")]
pub(crate) fn bgra_tile_to_ycbcr420(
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
    if tw < 64 {
        bgra_tile_to_ycbcr420_scalar(bgra, fb_w, x0, y0, tw, th, y_plane, cb_plane, cr_plane);
        return;
    }
    let stride = fb_w as usize * 4;
    let mask_ff = vdupq_n_u32(0xFF);
    let two = vdupq_n_s32(2);
    let mut cb_full = [0i32; 64 * 64];
    let mut cr_full = [0i32; 64 * 64];

    for py in 0..64usize {
        let sy = (y0 as usize) + py.min(th as usize - 1);
        let row = &bgra[sy * stride + (x0 as usize) * 4..][..256];
        let out_row = py * 64;
        for chunk in 0..16usize {
            let px = chunk * 4;
            let pix = load_pixels(row, px * 4);
            let b = vreinterpretq_s32_u32(vandq_u32(pix, mask_ff));
            let g = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(pix, 8), mask_ff));
            let r = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(pix, 16), mask_ff));
            let (y, cb, cr) = rgb_to_ycbcr_4px(b, g, r);
            let dst_off = out_row + px;
            store(y_plane, dst_off, y);
            store(&mut cb_full, dst_off, cb);
            store(&mut cr_full, dst_off, cr);
        }
    }

    for cy in 0..32usize {
        let r0 = (cy * 2) * 64;
        let r1 = r0 + 64;
        let out_base = cy * 32;
        for chunk in 0..8usize {
            let cx = chunk * 4;
            let src_off0 = r0 + cx * 2;
            let src_off1 = r1 + cx * 2;

            let cb_0a = load(&cb_full, src_off0);
            let cb_0b = load(&cb_full, src_off0 + 4);
            let cb_1a = load(&cb_full, src_off1);
            let cb_1b = load(&cb_full, src_off1 + 4);
            let cb_sum = vpaddq_s32(vaddq_s32(cb_0a, cb_1a), vaddq_s32(cb_0b, cb_1b));
            store(
                cb_plane,
                out_base + cx,
                vshrq_n_s32(vaddq_s32(cb_sum, two), 2),
            );

            let cr_0a = load(&cr_full, src_off0);
            let cr_0b = load(&cr_full, src_off0 + 4);
            let cr_1a = load(&cr_full, src_off1);
            let cr_1b = load(&cr_full, src_off1 + 4);
            let cr_sum = vpaddq_s32(vaddq_s32(cr_0a, cr_1a), vaddq_s32(cr_0b, cr_1b));
            store(
                cr_plane,
                out_base + cx,
                vshrq_n_s32(vaddq_s32(cr_sum, two), 2),
            );
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn ycbcr420_to_bgra_tile(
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
    if tw < 64 {
        ycbcr420_to_bgra_tile_scalar(
            y_plane, cb_plane, cr_plane, a_plane, bgra, fb_w, x0, y0, tw, th,
        );
        return;
    }
    let stride = fb_w as usize * 4;
    let zero = vdupq_n_s32(0);
    let max255 = vdupq_n_s32(255);
    let c128 = vdupq_n_s32(128);
    let alpha_opaque = vdupq_n_u32(0xFF00_0000);

    for py in 0..(th as usize) {
        let dst_row = &mut bgra[(y0 as usize + py) * stride + (x0 as usize) * 4..][..256];
        let y_row = &y_plane[py * 64..][..64];
        let c_row = (py >> 1) * 32;
        for chunk in 0..16usize {
            let px = chunk * 4;
            let y = load(y_row, px);
            let c_idx = c_row + (px >> 1);
            let cb_2 = load2(cb_plane, c_idx);
            let cr_2 = load2(cr_plane, c_idx);
            let cb_z = vzip_s32(cb_2, cb_2);
            let cr_z = vzip_s32(cr_2, cr_2);
            let cb = vcombine_s32(cb_z.0, cb_z.1);
            let cr = vcombine_s32(cr_z.0, cr_z.1);

            let c = vsubq_s32(cb, c128);
            let d = vsubq_s32(cr, c128);

            let r_raw = vaddq_s32(y, vshrq_n_s32(vaddq_s32(vmulq_n_s32(d, 359), c128), 8));
            let g_raw = vsubq_s32(
                y,
                vshrq_n_s32(
                    vaddq_s32(vaddq_s32(vmulq_n_s32(c, 88), vmulq_n_s32(d, 183)), c128),
                    8,
                ),
            );
            let b_raw = vaddq_s32(y, vshrq_n_s32(vaddq_s32(vmulq_n_s32(c, 454), c128), 8));

            let mut r = vminq_s32(vmaxq_s32(r_raw, zero), max255);
            let mut g = vminq_s32(vmaxq_s32(g_raw, zero), max255);
            let mut b = vminq_s32(vmaxq_s32(b_raw, zero), max255);

            let a_shifted = match a_plane {
                Some(ap) => {
                    let a_load = load(ap, py * 64 + px);
                    let av = vminq_s32(vmaxq_s32(a_load, zero), max255);
                    r = vminq_s32(r, av);
                    g = vminq_s32(g, av);
                    b = vminq_s32(b, av);
                    vshlq_n_u32(vreinterpretq_u32_s32(av), 24)
                }
                None => alpha_opaque,
            };

            let bgra_px = vorrq_u32(
                vorrq_u32(
                    vreinterpretq_u32_s32(b),
                    vshlq_n_u32(vreinterpretq_u32_s32(g), 8),
                ),
                vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(r), 16), a_shifted),
            );
            store_pixels(dst_row, px * 4, bgra_px);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn ycbcr420_cfl_to_bgra_tile(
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
    if tw < 64 || th == 0 {
        super::ycbcr420_cfl_to_bgra_tile_scalar(
            y_plane, cb_plane, cr_plane, a_plane, alpha_cb, alpha_cr, bgra, fb_w, x0, y0, tw, th,
        );
        return;
    }
    let stride = fb_w as usize * 4;
    let max_y = (th as usize) - 1;
    let zero = vdupq_n_s32(0);
    let two = vdupq_n_s32(2);
    let c32 = vdupq_n_s32(32);
    let max255 = vdupq_n_s32(255);
    let c128 = vdupq_n_s32(128);
    let alpha_opaque = vdupq_n_u32(0xFF00_0000);
    let acb = alpha_cb as i32;
    let acr = alpha_cr as i32;

    for py in 0..(th as usize) {
        let dst_row = &mut bgra[(y0 as usize + py) * stride + (x0 as usize) * 4..][..256];
        let partner_py = (py ^ 1).min(max_y);
        let y_row = &y_plane[py * 64..][..64];
        let y_pair_row = &y_plane[partner_py * 64..][..64];
        let c_row = (py >> 1) * 32;
        for chunk in 0..16usize {
            let px = chunk * 4;
            let y = load(y_row, px);
            let y_pair = load(y_pair_row, px);
            let vsum = vaddq_s32(y, y_pair);
            let vswap = vrev64q_s32(vsum);
            let y_avg = vshrq_n_s32(vaddq_s32(vaddq_s32(vsum, vswap), two), 2);
            let y_ac = vsubq_s32(y, y_avg);

            let c_idx = c_row + (px >> 1);
            let cb_2 = load2(cb_plane, c_idx);
            let cr_2 = load2(cr_plane, c_idx);
            let cb_z = vzip_s32(cb_2, cb_2);
            let cr_z = vzip_s32(cr_2, cr_2);
            let cb_base = vcombine_s32(cb_z.0, cb_z.1);
            let cr_base = vcombine_s32(cr_z.0, cr_z.1);

            let dcb = vshrq_n_s32(vaddq_s32(vmulq_n_s32(y_ac, acb), c32), 6);
            let dcr = vshrq_n_s32(vaddq_s32(vmulq_n_s32(y_ac, acr), c32), 6);
            let cb = vminq_s32(vmaxq_s32(vaddq_s32(cb_base, dcb), zero), max255);
            let cr = vminq_s32(vmaxq_s32(vaddq_s32(cr_base, dcr), zero), max255);

            let c = vsubq_s32(cb, c128);
            let d = vsubq_s32(cr, c128);

            let r_raw = vaddq_s32(y, vshrq_n_s32(vaddq_s32(vmulq_n_s32(d, 359), c128), 8));
            let g_raw = vsubq_s32(
                y,
                vshrq_n_s32(
                    vaddq_s32(vaddq_s32(vmulq_n_s32(c, 88), vmulq_n_s32(d, 183)), c128),
                    8,
                ),
            );
            let b_raw = vaddq_s32(y, vshrq_n_s32(vaddq_s32(vmulq_n_s32(c, 454), c128), 8));

            let mut r = vminq_s32(vmaxq_s32(r_raw, zero), max255);
            let mut g = vminq_s32(vmaxq_s32(g_raw, zero), max255);
            let mut b = vminq_s32(vmaxq_s32(b_raw, zero), max255);

            let a_shifted = match a_plane {
                Some(ap) => {
                    let a_load = load(ap, py * 64 + px);
                    let av = vminq_s32(vmaxq_s32(a_load, zero), max255);
                    r = vminq_s32(r, av);
                    g = vminq_s32(g, av);
                    b = vminq_s32(b, av);
                    vshlq_n_u32(vreinterpretq_u32_s32(av), 24)
                }
                None => alpha_opaque,
            };

            let bgra_px = vorrq_u32(
                vorrq_u32(
                    vreinterpretq_u32_s32(b),
                    vshlq_n_u32(vreinterpretq_u32_s32(g), 8),
                ),
                vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(r), 16), a_shifted),
            );
            store_pixels(dst_row, px * 4, bgra_px);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) fn tile_equals_shifted(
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
    let chunks16 = row_bytes / 16;
    for py in 0..(th as usize) {
        let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_off = (dy as usize + py) * stride + (dx as usize) * 4;
        let sp = &src_fb[s_off..][..row_bytes];
        let dp = &dst_fb[d_off..][..row_bytes];
        for c in 0..chunks16 {
            let va = vreinterpretq_u8_u32(load_pixels(sp, c * 16));
            let vb = vreinterpretq_u8_u32(load_pixels(dp, c * 16));
            let diff = veorq_u8(va, vb);
            if vmaxvq_u8(diff) != 0 {
                return false;
            }
        }
        let rem_start = chunks16 * 16;
        if rem_start < row_bytes
            && src_fb[s_off + rem_start..s_off + row_bytes]
                != dst_fb[d_off + rem_start..d_off + row_bytes]
        {
            return false;
        }
    }
    true
}

#[target_feature(enable = "neon")]
pub(crate) fn tile_is_opaque(bgra: &[u8], fb_w: u32, x0: u32, y0: u32, tw: u32, th: u32) -> bool {
    let stride = fb_w as usize * 4;
    let pixels = tw as usize;
    let chunks4 = pixels / 4;
    let alpha_mask = vdupq_n_u32(0xFF00_0000);
    for py in 0..(th as usize) {
        let row_base = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let row = &bgra[row_base..][..pixels * 4];
        for c in 0..chunks4 {
            let v = load_pixels(row, c * 16);
            let masked = vandq_u32(v, alpha_mask);
            if vminvq_u32(masked) != 0xFF00_0000 {
                return false;
            }
        }
        for px in (chunks4 * 4)..pixels {
            if bgra[row_base + px * 4 + 3] != 255 {
                return false;
            }
        }
    }
    true
}

#[target_feature(enable = "neon")]
pub(crate) fn count_identical_pixels(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> usize {
    let stride = fb_w as usize * 4;
    let pixels = tw as usize;
    let chunks4 = pixels / 4;
    let mut same = 0usize;
    for py in 0..(th as usize) {
        let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let rp = &ref_bgra[off..][..pixels * 4];
        let cp = &cur_bgra[off..][..pixels * 4];
        for c in 0..chunks4 {
            let vr = load_pixels(rp, c * 16);
            let vc = load_pixels(cp, c * 16);
            let eq = vceqq_u32(vr, vc);
            let ones = vshrq_n_u32(eq, 31);
            same += vaddvq_u32(ones) as usize;
        }
        for px in (chunks4 * 4)..pixels {
            let p = off + px * 4;
            if ref_bgra[p..p + 4] == cur_bgra[p..p + 4] {
                same += 1;
            }
        }
    }
    same
}
