//! Smoothing of block edges inside a tile. Part of the reference: both sides must agree.

use crate::smart_tile::simd;
#[cfg(target_arch = "x86_64")]
use crate::smart_tile::use_simd;

/// In-loop 4-tap deblocking across the 16x16 transform boundaries (`x = 16, 32, 48` and `y = 16, 32, 48`).
pub(super) fn deblock_16x16_plane(plane: &mut [i32], q0: i32) {
    let beta = (q0 + 4).clamp(6, 36);
    let tc = ((q0 + 3) >> 2).clamp(1, 10);
    // Vertical boundaries
    for y in 0..64usize {
        let ro = y * 64;
        for bx in 1..4usize {
            let x = bx * 16;
            let p1 = plane[ro + x - 2];
            let p0 = plane[ro + x - 1];
            let q0v = plane[ro + x];
            let q1 = plane[ro + x + 1];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                let d1 = (d >> 1).clamp(-(tc >> 1), tc >> 1);
                plane[ro + x - 2] = (p1 + d1).clamp(0, 255);
                plane[ro + x - 1] = (p0 + d).clamp(0, 255);
                plane[ro + x] = (q0v - d).clamp(0, 255);
                plane[ro + x + 1] = (q1 - d1).clamp(0, 255);
            }
        }
    }
    // Horizontal boundaries
    for x in 0..64usize {
        for by in 1..4usize {
            let y = by * 16;
            let p1 = plane[(y - 2) * 64 + x];
            let p0 = plane[(y - 1) * 64 + x];
            let q0v = plane[y * 64 + x];
            let q1 = plane[(y + 1) * 64 + x];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                let d1 = (d >> 1).clamp(-(tc >> 1), tc >> 1);
                plane[(y - 2) * 64 + x] = (p1 + d1).clamp(0, 255);
                plane[(y - 1) * 64 + x] = (p0 + d).clamp(0, 255);
                plane[y * 64 + x] = (q0v - d).clamp(0, 255);
                plane[(y + 1) * 64 + x] = (q1 - d1).clamp(0, 255);
            }
        }
    }
}

/// In-loop 4-tap deblocking across rectangular `bw x bh` transform boundaries on a 64x64 plane.
pub(super) fn deblock_rect_plane(plane: &mut [i32], bw: usize, bh: usize, q0: i32) {
    let beta = (q0 + 4).clamp(6, 36);
    let tc = ((q0 + 3) >> 2).clamp(1, 10);
    let nx = 64 / bw;
    let ny = 64 / bh;
    for y in 0..64usize {
        let ro = y * 64;
        for bx in 1..nx {
            let x = bx * bw;
            let p1 = plane[ro + x - 2];
            let p0 = plane[ro + x - 1];
            let q0v = plane[ro + x];
            let q1 = plane[ro + x + 1];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                plane[ro + x - 1] = (p0 + d).clamp(0, 255);
                plane[ro + x] = (q0v - d).clamp(0, 255);
            }
        }
    }
    for x in 0..64usize {
        for by in 1..ny {
            let y = by * bh;
            let p1 = plane[(y - 2) * 64 + x];
            let p0 = plane[(y - 1) * 64 + x];
            let q0v = plane[y * 64 + x];
            let q1 = plane[(y + 1) * 64 + x];
            if (p0 - q0v).abs() < beta
                && (p1 - p0).abs() < (beta >> 1)
                && (q1 - q0v).abs() < (beta >> 1)
            {
                let d = (((q0v - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                plane[(y - 1) * 64 + x] = (p0 + d).clamp(0, 255);
                plane[y * 64 + x] = (q0v - d).clamp(0, 255);
            }
        }
    }
}

/// HEVC-style in-loop 4-tap 8x8 boundary deblocking filter (`[p1, p0 | q0, q1]`) combined with
/// edge-preserving Sample Adaptive Offset (SAO) anti-ringing damping.
/// Eliminates 8x8 block grid edges inside the temporal reference loop while preserving sharp 1-px UI text.
pub(super) fn deblock_and_sao_plane(
    plane: &mut [i32],
    plane_dim: usize,
    blocks_x: usize,
    blocks_y: usize,
    q_dc: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                simd::avx2::deblock_and_sao_plane(plane, plane_dim, blocks_x, blocks_y, q_dc);
            }
            return;
        }
    }
    simd::deblock_and_sao_plane_scalar(plane, plane_dim, blocks_x, blocks_y, q_dc);
}
