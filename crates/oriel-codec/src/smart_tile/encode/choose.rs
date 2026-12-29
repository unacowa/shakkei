//! Cheap measurements that decide how a tile or plane is coded.

use crate::smart_tile::color::rgb_to_ycbcr;
use crate::smart_tile::format::{PLANE_MODE_TX16, PLANE_MODE_TX16X8, PLANE_MODE_TX8X16};

/// Computes gentle JPEG XL-style psychovisual per-tile quality delta (`+4` smooth gradients/faces,
/// `0` normal, `-4` very busy texture/action on congested links `< Q76`, disabled at `>= Q82`)
/// from 2x2 subsampled luma gradients. Avoids jarring tile-to-tile clarity popping on local links.
/// Matches the GPU VRAM WGSL `encode_vram_tiles_batch` AQ reduction bit-for-bit.
#[inline]
pub(crate) fn compute_tile_aq_delta_q(cur_y: &[i32; 64 * 64], frame_quality: u8) -> i8 {
    if frame_quality >= 82 {
        return 0;
    }
    let mut grad_sum = 0i32;
    for cy in 0..32usize {
        let row0 = (cy * 2) * 64;
        let row1 = row0 + 64;
        for cx in 0..32usize {
            let px0 = cx * 2;
            let y00 = cur_y[row0 + px0];
            let y01 = cur_y[row0 + px0 + 1];
            let y10 = cur_y[row1 + px0];
            grad_sum += (y01 - y00).abs() + (y10 - y00).abs();
        }
    }
    let avg_grad = grad_sum >> 11;
    if avg_grad <= 3 {
        4
    } else if avg_grad > 24 && frame_quality < 76 {
        -4
    } else {
        0
    }
}

#[inline]
fn solve_cfl_q6(sum_yy: i32, sum_yc: i32) -> i8 {
    if sum_yy < 256 {
        return 0;
    }
    let mut uyy = sum_yy as u32;
    let mut ayc = sum_yc.unsigned_abs();
    if uyy > 1_048_576 {
        uyy >>= 6;
        ayc >>= 6;
    }
    let mag = (((ayc << 6) + (uyy >> 1)) / uyy).min(127) as i32;
    if sum_yc < 0 {
        (-mag) as i8
    } else {
        mag as i8
    }
}

/// Bit-exact 32-bit integer least-squares Chroma-from-Luma `(alpha_cb, alpha_cr)` fitter
/// matching the GPU WGSL `solve_cfl_q6` reduction bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_cfl_alphas_cpu(
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    recon_y: &[i32; 64 * 64],
    recon_cb: &[i32; 32 * 32],
    recon_cr: &[i32; 32 * 32],
) -> (i8, i8) {
    if tw == 0 || th == 0 {
        return (0, 0);
    }
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let max_x = tw_u - 1;
    let max_y = th_u - 1;
    let mut sum_yy: i32 = 0;
    let mut sum_ycb: i32 = 0;
    let mut sum_ycr: i32 = 0;

    for py in 0..th_u {
        let row_off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
        let cy = py >> 1;
        let py0 = cy * 2;
        let py1 = (py0 + 1).min(max_y);
        for px in 0..tw_u {
            let p = row_off + px * 4;
            let b = cur_bgra[p] as i32;
            let g = cur_bgra[p + 1] as i32;
            let r = cur_bgra[p + 2] as i32;
            let (_, cur_cb, cur_cr) = rgb_to_ycbcr(r, g, b);

            let cx = px >> 1;
            let px0 = cx * 2;
            let px1 = (px0 + 1).min(max_x);
            let y_avg = (recon_y[py0 * 64 + px0]
                + recon_y[py0 * 64 + px1]
                + recon_y[py1 * 64 + px0]
                + recon_y[py1 * 64 + px1]
                + 2)
                >> 2;
            let y_ac = recon_y[py * 64 + px] - y_avg;
            let c_idx = cy * 32 + cx;
            sum_yy += y_ac * y_ac;
            sum_ycb += y_ac * (cur_cb - recon_cb[c_idx]);
            sum_ycr += y_ac * (cur_cr - recon_cr[c_idx]);
        }
    }
    (solve_cfl_q6(sum_yy, sum_ycb), solve_cfl_q6(sum_yy, sum_ycr))
}

/// Fast directional gradient classifier for 64x64 non-SCC luma planes:
/// selects `PLANE_MODE_TX16` (smooth isotropic), `PLANE_MODE_TX16X8` (horizontal stripes/bands),
/// `PLANE_MODE_TX8X16` (vertical stripes/columns), or `0` (standard 8x8 DCT).
#[inline]
pub(crate) fn classify_luma_tx_64(plane: &[i32; 64 * 64]) -> u8 {
    let mut h_sum = 0u32;
    let mut v_sum = 0u32;
    let mut count = 0u32;
    for y in (0..62usize).step_by(3) {
        let row0 = y * 64;
        let row1 = (y + 1) * 64;
        for x in (0..62usize).step_by(3) {
            let p = plane[row0 + x];
            h_sum += (plane[row0 + x + 1] - p).unsigned_abs();
            v_sum += (plane[row1 + x] - p).unsigned_abs();
            count += 1;
        }
    }
    let h_avg = h_sum / count.max(1);
    let v_avg = v_sum / count.max(1);
    if (h_avg + v_avg) <= 6 {
        PLANE_MODE_TX16
    } else if h_avg * 2 < v_avg && h_avg <= 6 {
        PLANE_MODE_TX16X8
    } else if v_avg * 2 < h_avg && v_avg <= 6 {
        PLANE_MODE_TX8X16
    } else {
        0
    }
}

/// Evaluates whether 2D Planar / H / V corner prediction beats flat `128` by >= 25% SAD on a
/// 64x64 Intra luma plane. Returns `Some([c00, c10, c01, c11])` when beneficial.
#[inline]
pub(crate) fn try_select_planar_intra_pred(cur_plane: &[i32]) -> Option<[u8; 4]> {
    let c00 = cur_plane[0].clamp(0, 255) as u8;
    let c10 = cur_plane[63].clamp(0, 255) as u8;
    let c01 = cur_plane[63 * 64].clamp(0, 255) as u8;
    let c11 = cur_plane[63 * 64 + 63].clamp(0, 255) as u8;
    // Skip if corners are near-flat 128 (standard DC already handles it with 0 extra bytes).
    let a = c00 as i32;
    let b = c10 as i32;
    let c = c01 as i32;
    let d = c11 as i32;
    let mut flat_sad = 0i32;
    let mut planar_sad = 0i32;
    for sy in 0..8usize {
        let y = sy * 8 + 4;
        let wy0 = (63 - y) as i32;
        let wy1 = y as i32;
        let row = y * 64;
        for sx in 0..8usize {
            let x = sx * 8 + 4;
            let wx0 = (63 - x) as i32;
            let wx1 = x as i32;
            let v = cur_plane[row + x];
            let p = ((a * wx0 + b * wx1) * wy0 + (c * wx0 + d * wx1) * wy1 + 1984) / 3969;
            flat_sad += (v - 128).abs();
            planar_sad += (v - p).abs();
        }
    }
    if planar_sad * 4 < flat_sad * 3 && (flat_sad - planar_sad) >= 256 {
        Some([c00, c10, c01, c11])
    } else {
        None
    }
}

/// Computes an exact 16-bit mask of which `16x16` quadrants within a `(tw, th)` tile changed
/// between `ref_bgra` and `cur_bgra`. Every changed quadrant (even by `1..3`) is marked so smooth
/// or dark video regions never freeze into stale `16x16` sub-tile blocks, while genuinely static
/// UI quadrants (`diff == 0`) remain untouched and bit-exact.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_dirty_16x16_mask(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    ref_y0: u32,
    cur_y0: u32,
    tw: u32,
    th: u32,
) -> u16 {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    let mut exact_mask = 0u16;
    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            let mut changed = false;
            for py in py0..py1 {
                let r_row = (ref_y0 as usize + py) * stride + (x0 as usize) * 4;
                let c_row = (cur_y0 as usize + py) * stride + (x0 as usize) * 4;
                let row_bytes = (px1 - px0) * 4;
                if ref_bgra[r_row + px0 * 4..r_row + px0 * 4 + row_bytes]
                    != cur_bgra[c_row + px0 * 4..c_row + px0 * 4 + row_bytes]
                {
                    changed = true;
                    break;
                }
            }
            if changed {
                exact_mask |= 1u16 << (sby * sb_cols + sbx);
            }
        }
    }
    exact_mask
}

/// Returns `true` if at least 16 pixels in the tile changed by `>= 6` in any channel
/// (distinguishing real video motion from subtle `+/-1..3` ambient glow or dither).
#[inline]
pub(super) fn tile_has_strong_motion(
    prev_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> bool {
    let stride = fb_w as usize * 4;
    let row_bytes = (tw as usize) * 4;
    let mut strong_px = 0u32;
    for py in 0..(th as usize) {
        let off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let a = &prev_bgra[off..off + row_bytes];
        let b = &cur_bgra[off..off + row_bytes];
        if a == b {
            continue;
        }
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            if pa != pb
                && (pa[0].abs_diff(pb[0]) >= 6
                    || pa[1].abs_diff(pb[1]) >= 6
                    || pa[2].abs_diff(pb[2]) >= 6
                    || pa[3].abs_diff(pb[3]) >= 6)
            {
                strong_px += 1;
                if strong_px >= 16 {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether an 8x8 block of `cur` for which `sent` holds is plain where `pred` is not. Predicting it
/// would leave specks of what was there: the rounding errors of a large difference, with nothing
/// around to hide them. `DIM` is the width of the planes.
pub(super) fn old_content_would_show<const DIM: usize>(
    cur: &[i32],
    pred: &[i32],
    sent: impl Fn(usize, usize) -> bool,
) -> bool {
    // Limits as in `old_content_shows` of the shaders.
    let varies = |plane: &[i32], (bx, by): (usize, usize), limit: i32| {
        let (mut low, mut high) = (i32::MAX, i32::MIN);
        for row in plane[by * 8 * DIM..].chunks(DIM).take(8) {
            for &y in &row[bx * 8..][..8] {
                (low, high) = (low.min(y), high.max(y));
            }
        }
        high - low > limit
    };
    (0..DIM / 8)
        .flat_map(|by| (0..DIM / 8).map(move |bx| (bx, by)))
        .any(|at| sent(at.0, at.1) && varies(pred, at, 16) && !varies(cur, at, 2))
}

pub(super) fn should_use_inter_tile_half(cur_y: &[i32; 32 * 32], ref_y: &[i32; 32 * 32]) -> bool {
    let mut sum_y: i64 = 0;
    let mut inter_sad: i64 = 0;
    for i in (0..1024).step_by(2) {
        sum_y += cur_y[i] as i64;
        inter_sad += (cur_y[i] - ref_y[i]).abs() as i64;
    }
    let mean = (sum_y / 512) as i32;
    let mut intra_sad: i64 = 0;
    for i in (0..1024).step_by(2) {
        intra_sad += (cur_y[i] - mean).abs() as i64;
    }
    inter_sad * 10 <= intra_sad * 9 && !old_content_would_show::<32>(cur_y, ref_y, |_, _| true)
}

pub(super) fn should_use_inter_tile_quarter(
    cur_y: &[i32; 16 * 16],
    ref_y: &[i32; 16 * 16],
) -> bool {
    let mut sum_y: i64 = 0;
    let mut inter_sad: i64 = 0;
    for i in 0..256 {
        sum_y += cur_y[i] as i64;
        inter_sad += (cur_y[i] - ref_y[i]).abs() as i64;
    }
    let mean = (sum_y / 256) as i32;
    let mut intra_sad: i64 = 0;
    for &y in cur_y {
        intra_sad += (y - mean).abs() as i64;
    }
    inter_sad * 10 <= intra_sad * 9 && !old_content_would_show::<16>(cur_y, ref_y, |_, _| true)
}

/// Compare temporal residual energy vs. spatial intra energy on the luma plane.
pub(super) fn should_use_inter_tile(cur_y: &[i32; 64 * 64], ref_y: &[i32; 64 * 64]) -> bool {
    // Sample every 4th pixel for speed (1024 samples per tile).
    let mut sum_y: i64 = 0;
    let mut inter_sad: i64 = 0;
    for i in (0..4096).step_by(4) {
        sum_y += cur_y[i] as i64;
        inter_sad += (cur_y[i] - ref_y[i]).abs() as i64;
    }
    let mean = (sum_y / 1024) as i32;
    let mut intra_sad: i64 = 0;
    for i in (0..4096).step_by(4) {
        intra_sad += (cur_y[i] - mean).abs() as i64;
    }
    inter_sad * 10 <= intra_sad * 9 && !old_content_would_show::<64>(cur_y, ref_y, |_, _| true)
}
