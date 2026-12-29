//! Edges between video tiles.

use crate::pool;
use crate::smart_tile::format::TILE_SIZE;

#[inline]
#[allow(clippy::too_many_arguments)]
fn deblock_seam_6tap(
    bgra: &mut [u8],
    p2_o: usize,
    p1_o: usize,
    p0_o: usize,
    q0_o: usize,
    q1_o: usize,
    q2_o: usize,
    thresh: i32,
    max_d: i32,
    wide: bool,
) {
    // Preserve premultiplied-alpha invariant (`RGB <= A`): skip spans containing translucent pixels.
    if (bgra[p1_o + 3] & bgra[p0_o + 3] & bgra[q0_o + 3] & bgra[q1_o + 3]) != 255 {
        return;
    }
    let wide = wide && (bgra[p2_o + 3] & bgra[q2_o + 3]) == 255;
    let flat_thresh = ((thresh * 3) >> 2).max(16);
    for c in 0..3 {
        let p1 = bgra[p1_o + c] as i32;
        let p0 = bgra[p0_o + c] as i32;
        let q0 = bgra[q0_o + c] as i32;
        let q1 = bgra[q1_o + c] as i32;
        let d_seam = (q0 - p0).abs();
        if d_seam == 0 || d_seam >= thresh || (p1 - p0).abs() >= thresh || (q1 - q0).abs() >= thresh
        {
            continue;
        }
        if wide {
            let p2 = bgra[p2_o + c] as i32;
            let q2 = bgra[q2_o + c] as i32;
            if (p1 - p0).abs() <= flat_thresh
                && (p2 - p0).abs() <= flat_thresh
                && (q1 - q0).abs() <= flat_thresh
                && (q2 - q0).abs() <= flat_thresh
            {
                // AV1-style wide 6-tap flat-region filter: eliminates Half/Quarter-Res clamped
                // border cliffs while remaining invariant on true linear gradients.
                let np0 = (2 * p1 + 3 * p0 + 3 * q0 + 4) >> 3;
                let nq0 = (3 * p0 + 3 * q0 + 2 * q1 + 4) >> 3;
                let np1 = (3 * p2 + 3 * p1 + p0 + q0 + 4) >> 3;
                let nq1 = (p0 + q0 + 3 * q1 + 3 * q2 + 4) >> 3;
                let np2 = (6 * p2 + p1 + q0 + 4) >> 3;
                let nq2 = (p0 + q1 + 6 * q2 + 4) >> 3;
                bgra[p0_o + c] = np0.clamp(0, 255) as u8;
                bgra[q0_o + c] = nq0.clamp(0, 255) as u8;
                bgra[p1_o + c] = np1.clamp(0, 255) as u8;
                bgra[q1_o + c] = nq1.clamp(0, 255) as u8;
                bgra[p2_o + c] = np2.clamp(0, 255) as u8;
                bgra[q2_o + c] = nq2.clamp(0, 255) as u8;
                continue;
            }
        }
        let delta = (((q0 - p0) * 3 + (p1 - q1) + 4) >> 3).clamp(-max_d, max_d);
        if delta == 0 {
            continue;
        }
        bgra[p0_o + c] = (p0 + delta).clamp(0, 255) as u8;
        bgra[q0_o + c] = (q0 - delta).clamp(0, 255) as u8;
        bgra[p1_o + c] = (p1 + (delta >> 1)).clamp(0, 255) as u8;
        bgra[q1_o + c] = (q1 - (delta >> 1)).clamp(0, 255) as u8;
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_horizontal_seam_row(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    q_term: i32,
) {
    let stride = w * 4;
    let abs_y = ty * TILE_SIZE as usize;
    if abs_y < 3 || abs_y + 3 > h {
        return;
    }
    let y = abs_y - base_y0;
    for tx in 0..cols {
        let s_t = tile_video_scale[(ty - 1) * cols + tx];
        let s_b = tile_video_scale[ty * cols + tx];
        if s_t == 0 || s_b == 0 {
            continue;
        }
        let x0 = tx * TILE_SIZE as usize;
        let x1 = (x0 + TILE_SIZE as usize).min(w);
        let max_s = s_t.max(s_b) as i32;
        let thresh = (18 + q_term + max_s * 8).clamp(18, 68);
        let max_d = thresh / 2;
        let wide = max_s >= 2;
        for x in x0..x1 {
            let col_off = x * 4;
            deblock_seam_6tap(
                bgra,
                (y - 3) * stride + col_off,
                (y - 2) * stride + col_off,
                (y - 1) * stride + col_off,
                y * stride + col_off,
                (y + 1) * stride + col_off,
                (y + 2) * stride + col_off,
                thresh,
                max_d,
                wide,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_band(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    q_term: i32,
) {
    let stride = w * 4;
    // 1. Vertical 64x64 seams (`x = tx * 64`)
    for ty in ty_start..ty_end {
        let abs_y0 = ty * TILE_SIZE as usize;
        let y0 = abs_y0 - base_y0;
        let y1 = (abs_y0 + TILE_SIZE as usize).min(h) - base_y0;
        for tx in 1..cols {
            let s_l = tile_video_scale[ty * cols + (tx - 1)];
            let s_r = tile_video_scale[ty * cols + tx];
            if s_l == 0 || s_r == 0 {
                continue;
            }
            let x = tx * TILE_SIZE as usize;
            if x < 3 || x + 3 > w {
                continue;
            }
            let max_s = s_l.max(s_r) as i32;
            let thresh = (18 + q_term + max_s * 8).clamp(18, 68);
            let max_d = thresh / 2;
            let wide = max_s >= 2;
            for y in y0..y1 {
                let row = y * stride;
                deblock_seam_6tap(
                    bgra,
                    row + (x - 3) * 4,
                    row + (x - 2) * 4,
                    row + (x - 1) * 4,
                    row + x * 4,
                    row + (x + 1) * 4,
                    row + (x + 2) * 4,
                    thresh,
                    max_d,
                    wide,
                );
            }
        }
    }
    // 2. Horizontal 64x64 seams strictly inside this band (`ty > ty_start`).
    for ty in (ty_start + 1)..ty_end {
        deblock_horizontal_seam_row(bgra, w, h, cols, ty, base_y0, tile_video_scale, q_term);
    }
}

/// Adaptive 6-tap cross-tile deblocking filter across shared `64x64` vertical and horizontal seams
/// between adjacent non-SCC video tiles (`tile_video_scale > 0`). Smooths DC quantization steps
/// and clamped Half/Quarter-Res border seams without touching lossless or SCC UI tiles.
pub(crate) fn deblock_cross_tile_video_seams(
    bgra: &mut [u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
    quality: u8,
) {
    let q_term = (95i32 - quality as i32).max(0) / 2;
    let active_tiles = tile_video_scale.iter().filter(|&&s| s > 0).count();
    let num_workers = if active_tiles >= 64 && rows >= 6 {
        pool::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        deblock_band(bgra, w, h, cols, 0, rows, 0, tile_video_scale, q_term);
        return;
    }
    let stride = w * 4;
    let ranges = pool::split_balanced(rows, num_workers);
    let mut cross_seams = Vec::with_capacity(ranges.len());
    let mut rem: &mut [u8] = bgra;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        if ty_start > 0 {
            cross_seams.push(ty_start);
        }
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            deblock_band(
                band,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
                q_term,
            );
        });
    }
    pool::par_run_scoped(jobs);
    for ty in cross_seams {
        deblock_horizontal_seam_row(bgra, w, h, cols, ty, 0, tile_video_scale, q_term);
    }
}
