//! Predictions that both sides compute from what the decoder has.

/// A 64x64 bilinear Planar / H / V prediction plane from 4 corner luma values
/// `(c00, c10, c01, c11)` using exact integer arithmetic (`63 * 63 = 3969`).
#[inline]
pub(super) fn planar_pred_64(c00: u8, c10: u8, c01: u8, c11: u8) -> [i32; 64 * 64] {
    let mut pred = [0; 64 * 64];
    let a = c00 as i32;
    let b = c10 as i32;
    let c = c01 as i32;
    let d = c11 as i32;
    for y in 0..64usize {
        let wy0 = (63 - y) as i32;
        let wy1 = y as i32;
        let row = y * 64;
        for x in 0..64usize {
            let wx0 = (63 - x) as i32;
            let wx1 = x as i32;
            let top = a * wx0 + b * wx1;
            let bot = c * wx0 + d * wx1;
            pred[row + x] = (top * wy0 + bot * wy1 + 1984) / 3969;
        }
    }
    pred
}

#[inline]
pub(super) fn eval_text_ramp_lut(c_bg: u32, c_fg: u32) -> [u32; 16] {
    let bg = c_bg.to_le_bytes();
    let fg = c_fg.to_le_bytes();
    let mut lut = [0u32; 16];
    for t in 0..16u32 {
        let inv = 15 - t;
        let b = (((bg[0] as u32 * inv + fg[0] as u32 * t) * 4369 + 32768) >> 16) as u8;
        let g = (((bg[1] as u32 * inv + fg[1] as u32 * t) * 4369 + 32768) >> 16) as u8;
        let r = (((bg[2] as u32 * inv + fg[2] as u32 * t) * 4369 + 32768) >> 16) as u8;
        lut[t as usize] = u32::from_le_bytes([b, g, r, 255]);
    }
    lut
}

/// JPEG-LS / JPEG XL Modular `MED` (Median Edge Detector) causal gradient predictor: the smaller
/// of `l` and `t` if `tl` is at least the larger, the larger if `tl` is at most the smaller, and
/// `l + t - tl` between. In bytes throughout and without a branch, for the compiler to do many at
/// once.
#[inline(always)]
pub(super) fn med_predict(l: u8, t: u8, tl: u8) -> u8 {
    let (min, max) = (l.min(t), l.max(t));
    l.wrapping_add(t).wrapping_sub(tl.max(min).min(max))
}
