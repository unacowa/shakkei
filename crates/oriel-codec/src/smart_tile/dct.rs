//! Integer transforms, forward and inverse, with the order their coefficients are sent in.

use crate::smart_tile::{simd, use_simd};

// Orthonormal 8-point DCT basis constants scaled by 16384 (1 << 14):
// C4 = round(1/sqrt(8) * 16384) = round(0.5 * cos(4*pi/16) * 16384) = 5793
// Ck = round(0.5 * cos(k*pi/16) * 16384)
pub(super) const C1: i32 = 8034;

pub(super) const C2: i32 = 7568;

pub(super) const C3: i32 = 6811;

pub(super) const C4: i32 = 5793;

pub(super) const C5: i32 = 4551;

pub(super) const C6: i32 = 3135;

pub(super) const C7: i32 = 1598;

#[inline]
pub(super) fn dct_1d(x: [i32; 8], shift: u32) -> [i32; 8] {
    let round = 1i32 << (shift - 1);
    let s0 = x[0] + x[7];
    let s1 = x[1] + x[6];
    let s2 = x[2] + x[5];
    let s3 = x[3] + x[4];
    let d0 = x[0] - x[7];
    let d1 = x[1] - x[6];
    let d2 = x[2] - x[5];
    let d3 = x[3] - x[4];

    [
        (C4 * (s0 + s1 + s2 + s3) + round) >> shift,
        (C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3 + round) >> shift,
        (C2 * s0 + C6 * s1 - C6 * s2 - C2 * s3 + round) >> shift,
        (C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3 + round) >> shift,
        (C4 * (s0 - s1 - s2 + s3) + round) >> shift,
        (C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3 + round) >> shift,
        (C6 * s0 - C2 * s1 + C2 * s2 - C6 * s3 + round) >> shift,
        (C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3 + round) >> shift,
    ]
}

#[inline]
pub(super) fn idct_1d(x: [i32; 8], shift: u32) -> [i32; 8] {
    let round = 1i32 << (shift - 1);
    let a0 = C4.wrapping_mul(x[0].wrapping_add(x[4]));
    let a1 = C4.wrapping_mul(x[0].wrapping_sub(x[4]));
    let b0 = C2.wrapping_mul(x[2]).wrapping_add(C6.wrapping_mul(x[6]));
    let b1 = C6.wrapping_mul(x[2]).wrapping_sub(C2.wrapping_mul(x[6]));

    let e0 = a0.wrapping_add(b0);
    let e1 = a1.wrapping_add(b1);
    let e2 = a1.wrapping_sub(b1);
    let e3 = a0.wrapping_sub(b0);

    let o0 = C1
        .wrapping_mul(x[1])
        .wrapping_add(C3.wrapping_mul(x[3]))
        .wrapping_add(C5.wrapping_mul(x[5]))
        .wrapping_add(C7.wrapping_mul(x[7]));
    let o1 = C3
        .wrapping_mul(x[1])
        .wrapping_sub(C7.wrapping_mul(x[3]))
        .wrapping_sub(C1.wrapping_mul(x[5]))
        .wrapping_sub(C5.wrapping_mul(x[7]));
    let o2 = C5
        .wrapping_mul(x[1])
        .wrapping_sub(C1.wrapping_mul(x[3]))
        .wrapping_add(C7.wrapping_mul(x[5]))
        .wrapping_add(C3.wrapping_mul(x[7]));
    let o3 = C7
        .wrapping_mul(x[1])
        .wrapping_sub(C5.wrapping_mul(x[3]))
        .wrapping_add(C3.wrapping_mul(x[5]))
        .wrapping_sub(C1.wrapping_mul(x[7]));

    [
        e0.wrapping_add(o0).wrapping_add(round) >> shift,
        e1.wrapping_add(o1).wrapping_add(round) >> shift,
        e2.wrapping_add(o2).wrapping_add(round) >> shift,
        e3.wrapping_add(o3).wrapping_add(round) >> shift,
        e3.wrapping_sub(o3).wrapping_add(round) >> shift,
        e2.wrapping_sub(o2).wrapping_add(round) >> shift,
        e1.wrapping_sub(o1).wrapping_add(round) >> shift,
        e0.wrapping_sub(o0).wrapping_add(round) >> shift,
    ]
}

/// Forward 2D 8x8 integer DCT. Input values are in `[-255, 255]`.
pub fn dct_8x8(input: &[i32; 64]) -> [i32; 64] {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { simd::avx2::dct_8x8(input) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe { simd::neon::dct_8x8(input) };
        }
    }
    #[allow(unreachable_code)]
    simd::dct_8x8_scalar(input)
}

/// Inverse 2D 8x8 integer DCT.
pub fn idct_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { simd::avx2::idct_8x8(coeffs) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe { simd::neon::idct_8x8(coeffs) };
        }
    }
    #[allow(unreachable_code)]
    simd::idct_8x8_scalar(coeffs)
}

pub(super) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Reversible integer 2x2 lifting Walsh-Hadamard transform over 4 quantized 8x8 DC coefficients
/// `(d00, d01, d10, d11)` representing a 16x16 superblock.
/// Maps identical `[c, c, c, c]` blocks to `(c, 0, 0, 0)` with zero dynamic-range expansion and 100% lossless inverse!
#[inline]
fn fwd_wht_2x2_reversible(d00: i32, d01: i32, d10: i32, d11: i32) -> (i32, i32, i32, i32) {
    let h0 = d01 - d00;
    let l0 = d00 + (h0 >> 1);
    let h1 = d11 - d10;
    let l1 = d10 + (h1 >> 1);
    let w10 = l1 - l0;
    let w00 = l0 + (w10 >> 1);
    let w11 = h1 - h0;
    let w01 = h0 + (w11 >> 1);
    (w00, w01, w10, w11)
}

#[inline]
fn inv_wht_2x2_reversible(w00: i32, w01: i32, w10: i32, w11: i32) -> (i32, i32, i32, i32) {
    let h0 = w01.wrapping_sub(w11 >> 1);
    let h1 = h0.wrapping_add(w11);
    let l0 = w00.wrapping_sub(w10 >> 1);
    let l1 = l0.wrapping_add(w10);
    let d00 = l0.wrapping_sub(h0 >> 1);
    let d01 = d00.wrapping_add(h0);
    let d10 = l1.wrapping_sub(h1 >> 1);
    let d11 = d10.wrapping_add(h1);
    (d00, d01, d10, d11)
}

#[inline]
pub(super) fn apply_fwd_superblock_wht_dcs(dcs: &mut [i32], blocks_x: usize, blocks_y: usize) {
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for sy in 0..sb_y {
        let r0 = (sy * 2) * blocks_x;
        let r1 = r0 + blocks_x;
        for sx in 0..sb_x {
            let c0 = sx * 2;
            let (w00, w01, w10, w11) = fwd_wht_2x2_reversible(
                dcs[r0 + c0],
                dcs[r0 + c0 + 1],
                dcs[r1 + c0],
                dcs[r1 + c0 + 1],
            );
            dcs[r0 + c0] = w00;
            dcs[r0 + c0 + 1] = w01;
            dcs[r1 + c0] = w10;
            dcs[r1 + c0 + 1] = w11;
        }
    }
}

#[inline]
pub(super) fn apply_inv_superblock_wht_dcs(dcs: &mut [i32], blocks_x: usize, blocks_y: usize) {
    let sb_x = blocks_x / 2;
    let sb_y = blocks_y / 2;
    for sy in 0..sb_y {
        let r0 = (sy * 2) * blocks_x;
        let r1 = r0 + blocks_x;
        for sx in 0..sb_x {
            let c0 = sx * 2;
            let (d00, d01, d10, d11) = inv_wht_2x2_reversible(
                dcs[r0 + c0],
                dcs[r0 + c0 + 1],
                dcs[r1 + c0],
                dcs[r1 + c0 + 1],
            );
            dcs[r0 + c0] = d00;
            dcs[r0 + c0 + 1] = d01;
            dcs[r1 + c0] = d10;
            dcs[r1 + c0 + 1] = d11;
        }
    }
}

/// Exact Q13 orthonormal 8-point DCT-II basis `round(8192 * alpha(k) * cos((2n+1)*k*pi/16))`.
const DCT8_BASIS: [[i32; 8]; 8] = [
    [2896, 2896, 2896, 2896, 2896, 2896, 2896, 2896],
    [4017, 3406, 2276, 799, -799, -2276, -3406, -4017],
    [3784, 1567, -1567, -3784, -3784, -1567, 1567, 3784],
    [3406, -799, -4017, -2276, 2276, 4017, 799, -3406],
    [2896, -2896, -2896, 2896, 2896, -2896, -2896, 2896],
    [2276, -4017, 799, 3406, -3406, -799, 4017, -2276],
    [1567, -3784, 3784, -1567, -1567, 3784, -3784, 1567],
    [799, -2276, 3406, -4017, 4017, -3406, 2276, -799],
];

/// Exact Q13 orthonormal 8-point ADST (DST-VII) basis
/// `round(8192 * sqrt(4/17) * sin((n+1)*(2k+1)*pi/17))` (max orthogonality error `5.2e-5`).
const ADST8_BASIS: [[i32; 8]; 8] = [
    [730, 1435, 2092, 2677, 3171, 3557, 3822, 3957],
    [2092, 3557, 3957, 3171, 1435, -730, -2677, -3822],
    [3171, 3822, 1435, -2092, -3957, -2677, 730, 3557],
    [3822, 2092, -2677, -3557, 730, 3957, 1435, -3171],
    [3957, -730, -3822, 1435, 3557, -2092, -3171, 2677],
    [3557, -3171, -730, 3822, -2677, -1435, 3957, -2092],
    [2677, -3957, 3171, -730, -2092, 3822, -3557, 1435],
    [1435, -2677, 3557, -3957, 3822, -3171, 2092, -730],
];

/// Exact Q13 orthonormal 16-point DCT-II basis `round(8192 * alpha(k) * cos((2n+1)*k*pi/32))`
/// where `alpha(0) = 1/4` (`2048`) and `alpha(k>0) = sqrt(2/16)` (`~2896.3`).
const DCT16_BASIS: [[i32; 16]; 16] = [
    [
        2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048,
        2048,
    ],
    [
        2882, 2772, 2555, 2240, 1838, 1365, 840, 284, -284, -840, -1365, -1838, -2240, -2555,
        -2772, -2882,
    ],
    [
        2841, 2408, 1609, 565, -565, -1609, -2408, -2841, -2841, -2408, -1609, -565, 565, 1609,
        2408, 2841,
    ],
    [
        2772, 1838, 284, -1365, -2555, -2882, -2240, -840, 840, 2240, 2882, 2555, 1365, -284,
        -1838, -2772,
    ],
    [
        2676, 1108, -1108, -2676, -2676, -1108, 1108, 2676, 2676, 1108, -1108, -2676, -2676, -1108,
        1108, 2676,
    ],
    [
        2555, 284, -2240, -2772, -840, 1838, 2882, 1365, -1365, -2882, -1838, 840, 2772, 2240,
        -284, -2555,
    ],
    [
        2408, -565, -2841, -1609, 1609, 2841, 565, -2408, -2408, 565, 2841, 1609, -1609, -2841,
        -565, 2408,
    ],
    [
        2240, -1365, -2772, 284, 2882, 840, -2555, -1838, 1838, 2555, -840, -2882, -284, 2772,
        1365, -2240,
    ],
    [
        2048, -2048, -2048, 2048, 2048, -2048, -2048, 2048, 2048, -2048, -2048, 2048, 2048, -2048,
        -2048, 2048,
    ],
    [
        1838, -2555, -840, 2882, -284, -2772, 1365, 2240, -2240, -1365, 2772, 284, -2882, 840,
        2555, -1838,
    ],
    [
        1609, -2841, 565, 2408, -2408, -565, 2841, -1609, -1609, 2841, -565, -2408, 2408, 565,
        -2841, 1609,
    ],
    [
        1365, -2882, 1838, 840, -2772, 2240, 284, -2555, 2555, -284, -2240, 2772, -840, -1838,
        2882, -1365,
    ],
    [
        1108, -2676, 2676, -1108, -1108, 2676, -2676, 1108, 1108, -2676, 2676, -1108, -1108, 2676,
        -2676, 1108,
    ],
    [
        840, -2240, 2882, -2555, 1365, 284, -1838, 2772, -2772, 1838, -284, -1365, 2555, -2882,
        2240, -840,
    ],
    [
        565, -1609, 2408, -2841, 2841, -2408, 1609, -565, -565, 1609, -2408, 2841, -2841, 2408,
        -1609, 565,
    ],
    [
        284, -840, 1365, -1838, 2240, -2555, 2772, -2882, 2882, -2772, 2555, -2240, 1838, -1365,
        840, -284,
    ],
];

/// Generate the 256-entry zig-zag scan order for a 16x16 DCT block at compile time.
pub(super) const ZIGZAG_16: [usize; 256] = {
    let mut table = [0usize; 256];
    let mut idx = 0usize;
    let mut s = 0usize;
    while s <= 30 {
        if (s & 1) == 0 {
            let mut r = if s < 15 { s } else { 15 };
            let r_min = s.saturating_sub(15);
            loop {
                let c = s - r;
                table[idx] = r * 16 + c;
                idx += 1;
                if r == r_min {
                    break;
                }
                r -= 1;
            }
        } else {
            let mut c = if s < 15 { s } else { 15 };
            let c_min = s.saturating_sub(15);
            loop {
                let r = s - c;
                table[idx] = r * 16 + c;
                idx += 1;
                if c == c_min {
                    break;
                }
                c -= 1;
            }
        }
        s += 1;
    }
    table
};

/// Forward 2D 16x16 orthonormal integer DCT (deterministic 32-bit fixed-point).
pub(super) fn dct_16x16(input: &[i32; 256]) -> [i32; 256] {
    let mut tmp = [0i32; 256];
    for r in 0..16 {
        let ro = r * 16;
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 256];
    for c in 0..16 {
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += tmp[n * 16 + c] * basis[n];
            }
            out[k * 16 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D 16x16 orthonormal integer DCT (overflow-safe `i64` accumulation).
pub(super) fn idct_16x16(coeffs: &[i32; 256]) -> [i32; 256] {
    let mut tmp = [0i32; 256];
    for c in 0..16 {
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (coeffs[k * 16 + c] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            tmp[n * 16 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 256];
    for r in 0..16 {
        let ro = r * 16;
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (tmp[ro + k] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// Compile-time diagonal zig-zag scan order for an `8x16` (rows=8, cols=16) `TX_16x8` block.
pub(super) const ZIGZAG_16X8: [usize; 128] = {
    let mut table = [0usize; 128];
    let mut idx = 0usize;
    let mut s = 0usize;
    while s <= 22 {
        if (s & 1) == 0 {
            let mut r = if s < 7 { s } else { 7 };
            let r_min = s.saturating_sub(15);
            loop {
                let c = s - r;
                table[idx] = r * 16 + c;
                idx += 1;
                if r == r_min {
                    break;
                }
                r -= 1;
            }
        } else {
            let mut c = if s < 15 { s } else { 15 };
            let c_min = s.saturating_sub(7);
            loop {
                let r = s - c;
                table[idx] = r * 16 + c;
                idx += 1;
                if c == c_min {
                    break;
                }
                c -= 1;
            }
        }
        s += 1;
    }
    table
};

/// Compile-time diagonal zig-zag scan order for a `16x8` (rows=16, cols=8) `TX_8x16` block.
pub(super) const ZIGZAG_8X16: [usize; 128] = {
    let mut table = [0usize; 128];
    let mut idx = 0usize;
    let mut s = 0usize;
    while s <= 22 {
        if (s & 1) == 0 {
            let mut r = if s < 15 { s } else { 15 };
            let r_min = s.saturating_sub(7);
            loop {
                let c = s - r;
                table[idx] = r * 8 + c;
                idx += 1;
                if r == r_min {
                    break;
                }
                r -= 1;
            }
        } else {
            let mut c = if s < 7 { s } else { 7 };
            let c_min = s.saturating_sub(15);
            loop {
                let r = s - c;
                table[idx] = r * 8 + c;
                idx += 1;
                if c == c_min {
                    break;
                }
                c -= 1;
            }
        }
        s += 1;
    }
    table
};

/// Forward 2D 8x8 orthonormal integer ADST (DST-VII).
pub(super) fn adst_8x8(input: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for r in 0..8 {
        let ro = r * 8;
        for k in 0..8 {
            let basis = &ADST8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        for k in 0..8 {
            let basis = &ADST8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += tmp[n * 8 + c] * basis[n];
            }
            out[k * 8 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D 8x8 orthonormal integer ADST (overflow-safe `i64` accumulation).
pub(super) fn iadst_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0i32; 64];
    for c in 0..8 {
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (coeffs[k * 8 + c] as i64) * (ADST8_BASIS[k][n] as i64);
            }
            tmp[n * 8 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 64];
    for r in 0..8 {
        let ro = r * 8;
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (tmp[ro + k] as i64) * (ADST8_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// Forward 2D rectangular `16x8` (width=16, height=8) orthonormal integer DCT.
pub(super) fn dct_16x8(input: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for r in 0..8 {
        let ro = r * 16;
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 128];
    for c in 0..16 {
        for k in 0..8 {
            let basis = &DCT8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += tmp[n * 16 + c] * basis[n];
            }
            out[k * 16 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D rectangular `16x8` (width=16, height=8) orthonormal integer DCT.
pub(super) fn idct_16x8(coeffs: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for c in 0..16 {
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (coeffs[k * 16 + c] as i64) * (DCT8_BASIS[k][n] as i64);
            }
            tmp[n * 16 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 128];
    for r in 0..8 {
        let ro = r * 16;
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (tmp[ro + k] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}

/// Forward 2D rectangular `8x16` (width=8, height=16) orthonormal integer DCT.
pub(super) fn dct_8x16(input: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for r in 0..16 {
        let ro = r * 8;
        for k in 0..8 {
            let basis = &DCT8_BASIS[k];
            let mut sum = 0i32;
            for n in 0..8 {
                sum += input[ro + n] * basis[n];
            }
            tmp[ro + k] = (sum + 1024) >> 11;
        }
    }
    let mut out = [0i32; 128];
    for c in 0..8 {
        for k in 0..16 {
            let basis = &DCT16_BASIS[k];
            let mut sum = 0i32;
            for n in 0..16 {
                sum += tmp[n * 8 + c] * basis[n];
            }
            out[k * 8 + c] = (sum + 16_384) >> 15;
        }
    }
    out
}

/// Inverse 2D rectangular `8x16` (width=8, height=16) orthonormal integer DCT.
pub(super) fn idct_8x16(coeffs: &[i32; 128]) -> [i32; 128] {
    let mut tmp = [0i32; 128];
    for c in 0..8 {
        for n in 0..16 {
            let mut sum = 0i64;
            for k in 0..16 {
                sum += (coeffs[k * 8 + c] as i64) * (DCT16_BASIS[k][n] as i64);
            }
            tmp[n * 8 + c] = ((sum + 1024) >> 11).clamp(-131_072, 131_072) as i32;
        }
    }
    let mut out = [0i32; 128];
    for r in 0..16 {
        let ro = r * 8;
        for n in 0..8 {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += (tmp[ro + k] as i64) * (DCT8_BASIS[k][n] as i64);
            }
            out[ro + n] = ((sum + 16_384) >> 15).clamp(-1024, 1024) as i32;
        }
    }
    out
}
