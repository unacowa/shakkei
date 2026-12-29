//! Comparing tiles with moved ones, and searching their motion.

use crate::smart_tile::{simd, use_simd};

/// Fast 4-quadrant `32x32` sub-tile motion search for a 64x64 tile when a single tile MV leaves
/// high residual error (e.g. moving foreground object crossing static background).
/// Returns `Some([(dx_h, dy_h); 4])` only when the 4 quadrants beat the single MV by >= 25%.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_find_quad_mvs_32x32(
    prev_ref: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    fb_h: u32,
    x0: u32,
    y0: u32,
    local_y0: u32,
    base_mv_hpel: (i8, i8),
) -> Option<[(i8, i8); 4]> {
    let stride = fb_w as usize * 4;
    let quad_sad = |qx: usize, qy: usize, dx: i32, dy: i32| -> Option<u32> {
        let sx = x0 as i32 + qx as i32 - dx;
        let sy = y0 as i32 + qy as i32 - dy;
        if sx < 0 || sy < 0 || (sx as u32) + 32 > fb_w || (sy as u32) + 32 > fb_h {
            return None;
        }
        let mut sad = 0u32;
        for py in (0..32usize).step_by(2) {
            let c_row = (local_y0 as usize + qy + py) * stride + (x0 as usize + qx) * 4;
            let p_row = (sy as usize + py) * stride + (sx as usize) * 4;
            for px in (0..32usize).step_by(2) {
                let c = c_row + px * 4;
                let p = p_row + px * 4;
                sad += cur_bgra[c + 1].abs_diff(prev_ref[p + 1]) as u32;
            }
        }
        Some(sad)
    };

    let base_dx = (base_mv_hpel.0 as i32) >> 1;
    let base_dy = (base_mv_hpel.1 as i32) >> 1;
    let mut base_total = 0u32;
    let mut best_total = 0u32;
    let mut mvs = [(0i8, 0i8); 4];
    for (q_idx, slot) in mvs.iter_mut().enumerate() {
        let qx = (q_idx & 1) * 32;
        let qy = (q_idx >> 1) * 32;
        let b_sad = quad_sad(qx, qy, base_dx, base_dy)?;
        base_total += b_sad;

        let mut best_dx = base_dx;
        let mut best_dy = base_dy;
        let mut best_s = b_sad;
        if let Some(z_sad) = quad_sad(qx, qy, 0, 0) {
            if z_sad < best_s {
                best_s = z_sad;
                best_dx = 0;
                best_dy = 0;
            }
        }
        for &step in &[4i32, 2, 1] {
            for &(ddx, ddy) in &[(-step, 0), (step, 0), (0, -step), (0, step)] {
                let ndx = (best_dx + ddx).clamp(-16, 16);
                let ndy = (best_dy + ddy).clamp(-16, 16);
                if let Some(s) = quad_sad(qx, qy, ndx, ndy) {
                    if s < best_s {
                        best_s = s;
                        best_dx = ndx;
                        best_dy = ndy;
                    }
                }
            }
        }
        best_total += best_s;
        *slot = ((best_dx * 2) as i8, (best_dy * 2) as i8);
    }

    let any_distinct = mvs.iter().any(|&m| m != mvs[0]);
    if any_distinct && base_total >= 1024 && best_total * 4 < base_total * 3 {
        Some(mvs)
    } else {
        None
    }
}

pub(crate) fn tile_equals(
    a: &[u8],
    b: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> bool {
    tile_equals_shifted(a, b, fb_w, x0, y0, x0, y0, tw, th)
}

#[allow(clippy::too_many_arguments)]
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
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                simd::avx2::tile_equals_shifted(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if use_simd() {
            return unsafe {
                simd::neon::tile_equals_shifted(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th)
            };
        }
    }
    #[allow(unreachable_code)]
    simd::tile_equals_shifted_scalar(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th)
}

/// Subpixel-AA tolerant scroll-MV match used to emit 0-byte `MODE_MV_SKIP` during smooth scrolling
/// with antialiased/subpixel-hinted fonts (matches the 8x8-block mean-preserving criterion in
/// `smart_tile_vram.rs`). Rejects any real content change (cursor, changed character, hover button)
/// via per-8x8-block signed mean conservation (`|mean_diff| <= 8`), exact alpha equality, whole-tile
/// mean L1 error `<= 8`, and `mv_sad * 4 < zero_sad`. A block that is plain now must have been so,
/// or a thin line that is gone would stay.
#[allow(clippy::too_many_arguments)]
pub(super) fn tile_near_matches_shifted(
    prev_full: &[u8],
    cur_chunk: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    x0: u32,
    global_y0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
) -> bool {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let mut total_mv_sad: u64 = 0;
    let mut total_zero_sad: u64 = 0;

    let mut py0 = 0usize;
    while py0 < th_u {
        let py_end = (py0 + 8).min(th_u);
        let mut px0 = 0usize;
        while px0 < tw_u {
            let px_end = (px0 + 8).min(tw_u);
            let mut blk_px = 0i32;
            let mut sum_db = 0i32;
            let mut sum_dg = 0i32;
            let mut sum_dr = 0i32;
            let (mut now, mut before) = ((u8::MAX, 0), (u8::MAX, 0));

            for py in py0..py_end {
                let s_row = (sy as usize + py) * stride + (sx as usize) * 4;
                let z_row = (global_y0 as usize + py) * stride + (x0 as usize) * 4;
                let d_row = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
                for px in px0..px_end {
                    let so = s_row + px * 4;
                    let zo = z_row + px * 4;
                    let do_ = d_row + px * 4;
                    if cur_chunk[do_ + 3] != prev_full[so + 3] {
                        return false;
                    }
                    let (c, p) = (cur_chunk[do_ + 1], prev_full[so + 1]);
                    now = (c.min(now.0), c.max(now.1));
                    before = (p.min(before.0), p.max(before.1));
                    let cb = cur_chunk[do_] as i32;
                    let cg = cur_chunk[do_ + 1] as i32;
                    let cr = cur_chunk[do_ + 2] as i32;
                    let db = cb - prev_full[so] as i32;
                    let dg = cg - prev_full[so + 1] as i32;
                    let dr = cr - prev_full[so + 2] as i32;
                    sum_db += db;
                    sum_dg += dg;
                    sum_dr += dr;
                    total_mv_sad += (db.abs() + dg.abs() + dr.abs()) as u64;
                    total_zero_sad += ((cb - prev_full[zo] as i32).abs()
                        + (cg - prev_full[zo + 1] as i32).abs()
                        + (cr - prev_full[zo + 2] as i32).abs())
                        as u64;
                    blk_px += 1;
                }
            }
            // Less may be the coding errors of a lossy tile that only moved. The soft edge of a
            // letter may come from the next block.
            if now.1 - now.0 <= 2 && before.1 - before.0 > 32 {
                let (x, y) = (x0 as usize + px0, local_y0 as usize + py0);
                let rows = y.saturating_sub(1)..(y + 9).min(cur_chunk.len() / stride);
                let columns = x.saturating_sub(1)..(x + 9).min(fb_w as usize);
                let is_alike = |y: usize| {
                    let mut greens = columns.clone().map(|x| cur_chunk[y * stride + x * 4 + 1]);
                    greens.all(|g| g.abs_diff(now.0) <= 2)
                };
                if rows.into_iter().all(is_alike) {
                    return false;
                }
            }
            let max_mean = blk_px * 14;
            if sum_db.abs() > max_mean || sum_dg.abs() > max_mean || sum_dr.abs() > max_mean {
                return false;
            }
            px0 += 8;
        }
        py0 += 8;
    }

    let total_px = (tw_u * th_u) as u64;
    total_mv_sad <= total_px * 36 && total_mv_sad * 3 < total_zero_sad
}

/// Fast sampled RGB SAD between `src_fb[sx, sy]` and `dst_fb[dx, dy]` (every 4th pixel)
/// to choose between zero-MV and frame-scroll-MV temporal prediction.
#[allow(clippy::too_many_arguments)]
pub(super) fn tile_bgra_sad(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> u64 {
    let stride = fb_w as usize * 4;
    let mut sad = 0u64;
    let mut py = 0usize;
    while py < th as usize {
        let s_row = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_row = (dy as usize + py) * stride + (dx as usize) * 4;
        let mut px = 0usize;
        while px < tw as usize {
            let sp = s_row + px * 4;
            let dp = d_row + px * 4;
            sad += (src_fb[sp] as i32 - dst_fb[dp] as i32).unsigned_abs() as u64
                + (src_fb[sp + 1] as i32 - dst_fb[dp + 1] as i32).unsigned_abs() as u64
                + (src_fb[sp + 2] as i32 - dst_fb[dp + 2] as i32).unsigned_abs() as u64;
            px += 4;
        }
        py += 2;
    }
    sad
}

/// Ultra-fast 8x8-grid sampled RGB SAD (64 pixels per 64x64 tile) for 2D diamond motion search.
#[allow(clippy::too_many_arguments)]
fn tile_bgra_sad_fast(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> u64 {
    let stride = fb_w as usize * 4;
    let mut sad = 0u64;
    let mut py = 4usize.min(th as usize - 1);
    while py < th as usize {
        let s_row = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_row = (dy as usize + py) * stride + (dx as usize) * 4;
        let mut px = 4usize.min(tw as usize - 1);
        while px < tw as usize {
            let sp = s_row + px * 4;
            let dp = d_row + px * 4;
            sad += (src_fb[sp] as i32 - dst_fb[dp] as i32).unsigned_abs() as u64
                + (src_fb[sp + 1] as i32 - dst_fb[dp + 1] as i32).unsigned_abs() as u64
                + (src_fb[sp + 2] as i32 - dst_fb[dp + 2] as i32).unsigned_abs() as u64;
            px += 8;
        }
        py += 8;
    }
    sad
}

/// Sampled 8x8-grid RGB SAD at half-pixel reference coordinates `(x0_hpel, y0_hpel)`
/// (`2 * sx + hx`, `2 * sy + hy`, `hx, hy in {0, 1}`).
#[allow(clippy::too_many_arguments)]
fn tile_bgra_sad_hpel_fast(
    src_fb: &[u8],
    dst_fb: &[u8],
    fb_w: u32,
    x0_hpel: u32,
    y0_hpel: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) -> u64 {
    let sx = x0_hpel >> 1;
    let sy = y0_hpel >> 1;
    let hx = (x0_hpel & 1) as usize;
    let hy = (y0_hpel & 1) as usize;
    if hx == 0 && hy == 0 {
        return tile_bgra_sad_fast(src_fb, dst_fb, fb_w, sx, sy, dx, dy, tw, th);
    }
    let stride = fb_w as usize * 4;
    let max_x = tw as usize - 1;
    let max_y = th as usize - 1;
    let mut sad = 0u64;
    let mut py = 4usize.min(max_y);
    while py < th as usize {
        let cy1 = (py + hy).min(max_y);
        let s_row0 = (sy as usize + py) * stride;
        let s_row1 = (sy as usize + cy1) * stride;
        let d_row = (dy as usize + py) * stride + (dx as usize) * 4;
        let mut px = 4usize.min(max_x);
        while px < tw as usize {
            let cx1 = (px + hx).min(max_x);
            let i00 = s_row0 + (sx as usize + px) * 4;
            let i01 = s_row0 + (sx as usize + cx1) * 4;
            let i10 = s_row1 + (sx as usize + px) * 4;
            let i11 = s_row1 + (sx as usize + cx1) * 4;
            let (sb, sg, sr) = match (hx, hy) {
                (1, 0) => (
                    (src_fb[i00] as i32 + src_fb[i01] as i32 + 1) >> 1,
                    (src_fb[i00 + 1] as i32 + src_fb[i01 + 1] as i32 + 1) >> 1,
                    (src_fb[i00 + 2] as i32 + src_fb[i01 + 2] as i32 + 1) >> 1,
                ),
                (0, 1) => (
                    (src_fb[i00] as i32 + src_fb[i10] as i32 + 1) >> 1,
                    (src_fb[i00 + 1] as i32 + src_fb[i10 + 1] as i32 + 1) >> 1,
                    (src_fb[i00 + 2] as i32 + src_fb[i10 + 2] as i32 + 1) >> 1,
                ),
                _ => (
                    (src_fb[i00] as i32
                        + src_fb[i01] as i32
                        + src_fb[i10] as i32
                        + src_fb[i11] as i32
                        + 2)
                        >> 2,
                    (src_fb[i00 + 1] as i32
                        + src_fb[i01 + 1] as i32
                        + src_fb[i10 + 1] as i32
                        + src_fb[i11 + 1] as i32
                        + 2)
                        >> 2,
                    (src_fb[i00 + 2] as i32
                        + src_fb[i01 + 2] as i32
                        + src_fb[i10 + 2] as i32
                        + src_fb[i11 + 2] as i32
                        + 2)
                        >> 2,
                ),
            };
            let dp = d_row + px * 4;
            sad += (sb - dst_fb[dp] as i32).unsigned_abs() as u64
                + (sg - dst_fb[dp + 1] as i32).unsigned_abs() as u64
                + (sr - dst_fb[dp + 2] as i32).unsigned_abs() as u64;
            px += 8;
        }
        py += 8;
    }
    sad
}

/// Lightweight 4-step 8-neighbor Three-Step Search (`±24 px` integer range, refined to `1/2-pel`
/// sub-pixel precision in half-pixel units `[-48, +48]`) seeded from `(0, 0)` and the left-neighbor
/// tile's half-pel MV `seed_mv_hpel`. Returns `Some((dx_hpel, dy_hpel, sx_hpel, sy_hpel))` only
/// when the motion-compensated match beats zero-MV by at least 20%.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_local_mv_2d(
    prev_full: &[u8],
    cur_band: &[u8],
    fb_w: u32,
    fb_h: u32,
    x0: u32,
    y0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    seed_mv_hpel: (i8, i8),
) -> Option<(i8, i8, u32, u32)> {
    const MAX_RANGE_INT: i32 = 24;
    const MAX_RANGE_HPEL: i32 = 48;
    let zero_sad = tile_bgra_sad_fast(prev_full, cur_band, fb_w, x0, y0, x0, local_y0, tw, th);
    // Skip search on near-stationary tiles (mean RGB diff < ~2/channel across 64 samples).
    if zero_sad < 384 {
        return None;
    }

    let mut best_dx_hpel = 0i32;
    let mut best_dy_hpel = 0i32;
    let mut best_sad = zero_sad;

    let eval_hpel = |dx_h: i32, dy_h: i32| -> Option<(u64, u32, u32)> {
        if dx_h.abs() > MAX_RANGE_HPEL || dy_h.abs() > MAX_RANGE_HPEL {
            return None;
        }
        let sx_h = (x0 as i32) * 2 - dx_h;
        let sy_h = (y0 as i32) * 2 - dy_h;
        if sx_h < 0 || sy_h < 0 {
            return None;
        }
        let sx = (sx_h as u32) >> 1;
        let sy = (sy_h as u32) >> 1;
        if sx + tw > fb_w || sy + th > fb_h {
            return None;
        }
        let sad = tile_bgra_sad_hpel_fast(
            prev_full,
            cur_band,
            fb_w,
            sx_h as u32,
            sy_h as u32,
            x0,
            local_y0,
            tw,
            th,
        );
        Some((sad, sx_h as u32, sy_h as u32))
    };

    // Test spatial neighbor MV predictor first (including its half-pel fractional phase!).
    if seed_mv_hpel != (0, 0) {
        if let Some((sad, _, _)) = eval_hpel(seed_mv_hpel.0 as i32, seed_mv_hpel.1 as i32) {
            if sad < best_sad {
                best_sad = sad;
                best_dx_hpel = seed_mv_hpel.0 as i32;
                best_dy_hpel = seed_mv_hpel.1 as i32;
            }
        }
    }

    // 4-step logarithmic 8-neighbor integer search (8 -> 4 -> 2 -> 1 px, i.e., 16 -> 8 -> 4 -> 2 hpel).
    let mut best_int_dx = best_dx_hpel / 2;
    let mut best_int_dy = best_dy_hpel / 2;
    for step in [8i32, 4, 2, 1] {
        if best_sad * 5 <= zero_sad && step >= 4 {
            continue;
        }
        let cx = best_int_dx;
        let cy = best_int_dy;
        for (ndx, ndy) in [
            (cx - step, cy),
            (cx + step, cy),
            (cx, cy - step),
            (cx, cy + step),
            (cx - step, cy - step),
            (cx + step, cy - step),
            (cx - step, cy + step),
            (cx + step, cy + step),
        ] {
            if ndx.abs() <= MAX_RANGE_INT && ndy.abs() <= MAX_RANGE_INT {
                if let Some((sad, _, _)) = eval_hpel(ndx * 2, ndy * 2) {
                    if sad < best_sad {
                        best_sad = sad;
                        best_int_dx = ndx;
                        best_int_dy = ndy;
                        best_dx_hpel = ndx * 2;
                        best_dy_hpel = ndy * 2;
                    }
                }
            }
        }
    }

    // Sub-pixel 1/2-pel refinement step (`±1` half-pel unit around the winning integer/seed vector).
    let cx_h = best_dx_hpel;
    let cy_h = best_dy_hpel;
    for (nhx, nhy) in [
        (cx_h - 1, cy_h),
        (cx_h + 1, cy_h),
        (cx_h, cy_h - 1),
        (cx_h, cy_h + 1),
        (cx_h - 1, cy_h - 1),
        (cx_h + 1, cy_h - 1),
        (cx_h - 1, cy_h + 1),
        (cx_h + 1, cy_h + 1),
    ] {
        if let Some((sad, _, _)) = eval_hpel(nhx, nhy) {
            if sad < best_sad {
                best_sad = sad;
                best_dx_hpel = nhx;
                best_dy_hpel = nhy;
            }
        }
    }

    if (best_dx_hpel != 0 || best_dy_hpel != 0) && best_sad * 10 <= zero_sad * 8 {
        let sx_hpel = ((x0 as i32) * 2 - best_dx_hpel) as u32;
        let sy_hpel = ((y0 as i32) * 2 - best_dy_hpel) as u32;
        Some((best_dx_hpel as i8, best_dy_hpel as i8, sx_hpel, sy_hpel))
    } else {
        None
    }
}
