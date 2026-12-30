//! Quantizer tables and rounding.

/// Standard JPEG Annex K luminance quantization matrix (Q=50 baseline).
pub(super) const BASE_LUMA_QUANT: [u32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Softer chrominance quantization matrix: halves DC/low-AC steps relative to JPEG Annex K so
/// saturated yellow/purple gradients do not band into 32x32 chroma blocks or red/blue blotches
/// at Half-Res (`Q50`). Must match `BASE_CHROMA_Q` in `smart_tile_vram.rs`.
pub(super) const BASE_CHROMA_QUANT: [u32; 64] = [
    8, 8, 10, 14, 18, 24, 30, 36, 8, 9, 12, 16, 22, 28, 34, 40, 10, 12, 16, 20, 26, 32, 38, 44, 14,
    16, 20, 26, 32, 38, 44, 48, 18, 22, 26, 32, 38, 44, 48, 52, 24, 28, 32, 38, 44, 48, 52, 56, 30,
    34, 38, 44, 48, 52, 56, 58, 36, 40, 44, 48, 52, 56, 58, 60,
];

pub(super) fn build_quant_table(base: &[u32; 64], quality: u8) -> [i32; 64] {
    let q = quality.clamp(1, 100) as u32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut table = [1i32; 64];
    for i in 0..64 {
        let v = ((base[i] * scale + 50) / 100).clamp(1, 255);
        table[i] = v as i32;
    }
    table
}

#[inline]
pub(super) fn quantize_div(val: i32, q: i32) -> i32 {
    if val >= 0 {
        (val + (q >> 1)) / q
    } else {
        -((-val + (q >> 1)) / q)
    }
}

/// AV1 / JPEG XL-style Inter AC quantization with a `0.375 * q` rounding bias (wider zero
/// deadzone `[0, 0.625 * q)`), suppressing near-zero temporal AC noise/shimmer on Inter video.
#[inline]
pub(super) fn quantize_div_deadzone(val: i32, q: i32) -> i32 {
    let bias = (q * 3) >> 3;
    if val >= 0 {
        (val + bias) / q
    } else {
        -((-val + bias) / q)
    }
}
