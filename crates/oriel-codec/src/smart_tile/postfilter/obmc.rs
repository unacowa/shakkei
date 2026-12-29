//! Edges between tiles that moved differently, blended with each other's prediction.

use crate::pool;
use crate::smart_tile::format::TILE_SIZE;

/// AV1-style Overlapped Block Motion Compensation (OBMC) across shared `64x64` video tile
/// boundaries whose local motion vectors differ. Feathers a 4-pixel strip on each side of the seam
/// using the neighbor's half-pel motion prediction from `prev_bgra` (gated by a 36-level edge
/// threshold so foreground silhouettes are not ghosted), leaving `self.bgra` and UI untouched.
#[inline]
#[allow(clippy::too_many_arguments)]
fn obmc_blend_pixel(
    dst: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    px: usize,
    py: usize,
    base_y0: usize,
    dx_px: i32,
    dy_px: i32,
    weight: i32,
) {
    let sx = px as i32 - dx_px;
    let sy = py as i32 - dy_px;
    if sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
        return;
    }
    let d_off = (py - base_y0) * stride + px * 4;
    if dst[d_off + 3] < 255 {
        return;
    }
    let p00 = sy as usize * stride + sx as usize * 4;
    if prev_bgra[p00 + 3] < 255 {
        return;
    }
    let pb = prev_bgra[p00] as i32;
    let pg = prev_bgra[p00 + 1] as i32;
    let pr = prev_bgra[p00 + 2] as i32;
    let db = (dst[d_off] as i32 - pb).abs();
    let dg = (dst[d_off + 1] as i32 - pg).abs();
    let dr = (dst[d_off + 2] as i32 - pr).abs();
    if db.max(dg).max(dr) >= 36 {
        return;
    }
    let w_own = 16 - weight;
    dst[d_off] = ((dst[d_off] as i32 * w_own + pb * weight + 8) >> 4) as u8;
    dst[d_off + 1] = ((dst[d_off + 1] as i32 * w_own + pg * weight + 8) >> 4) as u8;
    dst[d_off + 2] = ((dst[d_off + 2] as i32 * w_own + pr * weight + 8) >> 4) as u8;
}

#[allow(clippy::too_many_arguments)]
fn apply_obmc_horizontal_seam_row(
    bgra: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    ty: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    local_mvs: &[[(i8, i8); 4]],
) {
    const WEIGHTS: [i32; 4] = [6, 4, 2, 1];
    let stride = w * 4;
    let y = ty * TILE_SIZE as usize;
    let bot_h = (h - y).min(WEIGHTS.len());
    let top_h = y.min(WEIGHTS.len());
    for tx in 0..cols {
        let t_idx = (ty - 1) * cols + tx;
        let b_idx = ty * cols + tx;
        if tile_video_scale[t_idx] == 0 || tile_video_scale[b_idx] == 0 {
            continue;
        }
        let x0 = tx * TILE_SIZE as usize;
        let x1 = (x0 + TILE_SIZE as usize).min(w);
        let x_mid = (x0 + 32).min(x1);
        for (xs, xe, slot_t, slot_b) in [(x0, x_mid, 2, 0), (x_mid, x1, 3, 1)] {
            if xs >= xe {
                continue;
            }
            let mv_t = local_mvs[t_idx][slot_t];
            let mv_b = local_mvs[b_idx][slot_b];
            if mv_t == mv_b {
                continue;
            }
            let t_dx = (mv_t.0 as i32 + 1) >> 1;
            let t_dy = (mv_t.1 as i32 + 1) >> 1;
            let b_dx = (mv_b.0 as i32 + 1) >> 1;
            let b_dy = (mv_b.1 as i32 + 1) >> 1;
            for (d, &wt) in WEIGHTS[..bot_h].iter().enumerate() {
                for x in xs..xe {
                    obmc_blend_pixel(
                        bgra,
                        prev_bgra,
                        w,
                        h,
                        stride,
                        x,
                        y + d,
                        base_y0,
                        t_dx,
                        t_dy,
                        wt,
                    );
                }
            }
            for (d, &wt) in WEIGHTS[..top_h].iter().enumerate() {
                for x in xs..xe {
                    obmc_blend_pixel(
                        bgra,
                        prev_bgra,
                        w,
                        h,
                        stride,
                        x,
                        y - 1 - d,
                        base_y0,
                        b_dx,
                        b_dy,
                        wt,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_obmc_band(
    bgra: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
    local_mvs: &[[(i8, i8); 4]],
) {
    const WEIGHTS: [i32; 4] = [6, 4, 2, 1];
    let stride = w * 4;
    // 1. Vertical 64x64 seams (`x = tx * 64`): top half uses [TR vs TL], bottom half uses [BR vs BL].
    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize;
        let y1 = (y0 + TILE_SIZE as usize).min(h);
        let y_mid = (y0 + 32).min(y1);
        for tx in 1..cols {
            let l_idx = ty * cols + (tx - 1);
            let r_idx = ty * cols + tx;
            if tile_video_scale[l_idx] == 0 || tile_video_scale[r_idx] == 0 {
                continue;
            }
            let x = tx * TILE_SIZE as usize;
            let right_w = (w - x).min(WEIGHTS.len());
            let left_w = x.min(WEIGHTS.len());
            for (ys, ye, slot_l, slot_r) in [(y0, y_mid, 1, 0), (y_mid, y1, 3, 2)] {
                if ys >= ye {
                    continue;
                }
                let mv_l = local_mvs[l_idx][slot_l];
                let mv_r = local_mvs[r_idx][slot_r];
                if mv_l == mv_r {
                    continue;
                }
                let l_dx = (mv_l.0 as i32 + 1) >> 1;
                let l_dy = (mv_l.1 as i32 + 1) >> 1;
                let r_dx = (mv_r.0 as i32 + 1) >> 1;
                let r_dy = (mv_r.1 as i32 + 1) >> 1;
                for y in ys..ye {
                    for (d, &wt) in WEIGHTS[..right_w].iter().enumerate() {
                        obmc_blend_pixel(
                            bgra,
                            prev_bgra,
                            w,
                            h,
                            stride,
                            x + d,
                            y,
                            base_y0,
                            l_dx,
                            l_dy,
                            wt,
                        );
                    }
                    for (d, &wt) in WEIGHTS[..left_w].iter().enumerate() {
                        obmc_blend_pixel(
                            bgra,
                            prev_bgra,
                            w,
                            h,
                            stride,
                            x - 1 - d,
                            y,
                            base_y0,
                            r_dx,
                            r_dy,
                            wt,
                        );
                    }
                }
            }
        }
    }

    // 2. Horizontal 64x64 seams strictly inside this band (`ty > ty_start`).
    for ty in (ty_start + 1)..ty_end {
        apply_obmc_horizontal_seam_row(
            bgra,
            prev_bgra,
            w,
            h,
            cols,
            ty,
            base_y0,
            tile_video_scale,
            local_mvs,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_obmc_video_seams(
    bgra: &mut [u8],
    prev_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
    local_mvs: &[[(i8, i8); 4]],
) {
    if tile_video_scale.len() != cols * rows
        || local_mvs.len() != cols * rows
        || prev_bgra.len() != bgra.len()
    {
        return;
    }
    let active_tiles = tile_video_scale.iter().filter(|&&s| s > 0).count();
    let num_workers = if active_tiles >= 48 && rows >= 4 {
        pool::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        apply_obmc_band(
            bgra,
            prev_bgra,
            w,
            h,
            cols,
            0,
            rows,
            0,
            tile_video_scale,
            local_mvs,
        );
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
            apply_obmc_band(
                band,
                prev_bgra,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
                local_mvs,
            );
        });
    }
    pool::par_run_scoped(jobs);
    // Cross-band horizontal seams (3-5 seams total, runs serially on main thread with zero overlap).
    for ty in cross_seams {
        apply_obmc_horizontal_seam_row(
            bgra,
            prev_bgra,
            w,
            h,
            cols,
            ty,
            0,
            tile_video_scale,
            local_mvs,
        );
    }
}
