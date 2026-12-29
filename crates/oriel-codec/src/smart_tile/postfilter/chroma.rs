//! Color of tiles sent in half or quarter size, without the staircase of its large pixels.

use crate::pool;
use crate::smart_tile::format::TILE_SIZE;

/// Display-only bilinear chroma upsampling smoother for Half-Res (`scale=2`, 4x4 chroma blocks)
/// and Quarter-Res (`scale=4`, 8x8 chroma blocks) video tiles. Reads unmodified block-center
/// `(Co, Cg)` chroma from `ref_bgra` (never mutating it) and writes smoothly interpolated
/// `(Co, Cg)` back into `disp` while keeping every pixel's exact luma `Y` and alpha untouched.
/// Eliminates the 4x4 / 8x8 nearest-neighbor red/green staircase on colored edges and gradients
/// with zero wire-format or encoder/decoder reference changes.
#[allow(clippy::too_many_arguments)]
fn smooth_scaled_chroma_band(
    disp: &mut [u8],
    ref_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    ty_start: usize,
    ty_end: usize,
    base_y0: usize,
    tile_video_scale: &[u8],
) {
    let stride = w * 4;
    const W8: [i32; 8] = [7, 5, 3, 1, 1, 3, 5, 7];

    #[inline(always)]
    fn sample_cocg(buf: &[u8], off: usize) -> (i32, i32) {
        let b = buf[off] as i32;
        let g = buf[off + 1] as i32;
        let r = buf[off + 2] as i32;
        let co = r - b;
        let cg = g - (b + (co >> 1));
        (co, cg)
    }

    #[inline(always)]
    fn write_cocg_keep_y(disp: &mut [u8], off: usize, new_co: i32, new_cg: i32) {
        let b = disp[off] as i32;
        let g = disp[off + 1] as i32;
        let r = disp[off + 2] as i32;
        let co_cur = r - b;
        let tmp_cur = b + (co_cur >> 1);
        let cg_cur = g - tmp_cur;
        let y = tmp_cur + (cg_cur >> 1);
        let tmp_new = y - (new_cg >> 1);
        let ng = (tmp_new + new_cg).clamp(0, 255) as u8;
        let nb_raw = tmp_new - (new_co >> 1);
        let nb = nb_raw.clamp(0, 255) as u8;
        let nr = (nb_raw + new_co).clamp(0, 255) as u8;
        disp[off] = nb;
        disp[off + 1] = ng;
        disp[off + 2] = nr;
    }

    // 16 + 2 halo max along each axis for a 64x64 tile at bs=4.
    let mut co_grid = [0i32; 18 * 18];
    let mut cg_grid = [0i32; 18 * 18];
    let mut valid_grid = [false; 18 * 18];

    for ty in ty_start..ty_end {
        let y0 = ty * TILE_SIZE as usize;
        let local_y0 = y0 - base_y0;
        let th = (h - y0).min(TILE_SIZE as usize);
        for tx in 0..cols {
            let scale = tile_video_scale[ty * cols + tx];
            if scale < 2 {
                continue;
            }
            let bs = if scale == 2 { 4usize } else { 8usize };
            let x0 = tx * TILE_SIZE as usize;
            let tw = (w - x0).min(TILE_SIZE as usize);
            let nbx = tw.div_ceil(bs);
            let nby = th.div_ceil(bs);
            let gw = nbx + 2;
            let half_bs = bs / 2;

            // Sample block centers (plus 1-block halo when neighbor is also a video tile).
            let mut any_invalid_inner = false;
            for gy in 0..(nby + 2) {
                let sy_raw = y0 as isize + (gy as isize - 1) * bs as isize + half_bs as isize;
                if sy_raw < 0 || sy_raw >= h as isize {
                    for gx in 0..gw {
                        valid_grid[gy * gw + gx] = false;
                    }
                    continue;
                }
                let sy = sy_raw as usize;
                let nty = sy / TILE_SIZE as usize;
                let row_off = sy * stride;
                let is_inner_y = gy >= 1 && gy <= nby;
                for gx in 0..gw {
                    let sx_raw = x0 as isize + (gx as isize - 1) * bs as isize + half_bs as isize;
                    let idx = gy * gw + gx;
                    if sx_raw < 0 || sx_raw >= w as isize {
                        valid_grid[idx] = false;
                        if is_inner_y && gx >= 1 && gx <= nbx {
                            any_invalid_inner = true;
                        }
                        continue;
                    }
                    let sx = sx_raw as usize;
                    let ntx = sx / TILE_SIZE as usize;
                    let off = row_off + sx * 4;
                    if tile_video_scale[nty * cols + ntx] == 0 || ref_bgra[off + 3] < 255 {
                        valid_grid[idx] = false;
                        if is_inner_y && gx >= 1 && gx <= nbx {
                            any_invalid_inner = true;
                        }
                        continue;
                    }
                    let (co, cg) = sample_cocg(ref_bgra, off);
                    co_grid[idx] = co;
                    cg_grid[idx] = cg;
                    valid_grid[idx] = true;
                }
            }
            if any_invalid_inner {
                // Skip rare translucent/edge tiles with invalid interior block centers.
                continue;
            }
            // Clamp invalid border halo slots to the nearest interior sample so the pixel loop
            // runs completely branch-free.
            for gx in 1..=nbx {
                if !valid_grid[gx] {
                    co_grid[gx] = co_grid[gw + gx];
                    cg_grid[gx] = cg_grid[gw + gx];
                }
                let bot = (nby + 1) * gw + gx;
                if !valid_grid[bot] {
                    co_grid[bot] = co_grid[nby * gw + gx];
                    cg_grid[bot] = cg_grid[nby * gw + gx];
                }
            }
            for gy in 1..=nby {
                let left = gy * gw;
                if !valid_grid[left] {
                    co_grid[left] = co_grid[left + 1];
                    cg_grid[left] = cg_grid[left + 1];
                }
                let right = left + nbx + 1;
                if !valid_grid[right] {
                    co_grid[right] = co_grid[right - 1];
                    cg_grid[right] = cg_grid[right - 1];
                }
            }
            // Corners
            for (cy, cx, ny, nx) in [
                (0usize, 0usize, 1usize, 1usize),
                (0, nbx + 1, 1, nbx),
                (nby + 1, 0, nby, 1),
                (nby + 1, nbx + 1, nby, nbx),
            ] {
                let ci = cy * gw + cx;
                if !valid_grid[ci] {
                    let ni = ny * gw + nx;
                    co_grid[ci] = co_grid[ni];
                    cg_grid[ci] = cg_grid[ni];
                }
            }

            if bs == 4 && tw == 64 && th == 64 {
                // Fast separable C1 quadratic B-spline (`B2`, sum=128, nonnegative/zero-ringing)
                // across the 16x16 chroma block grid (+1 block halo on each side). Eliminates the
                // piecewise-linear `x%4==1` kink dip that bilinear interpolation leaves on colored edges.
                const B2: [[i32; 3]; 4] = [[49, 78, 1], [25, 94, 9], [9, 94, 25], [1, 78, 49]];
                let mut row_co = [[0i32; 64]; 18];
                let mut row_cg = [[0i32; 64]; 18];
                let mut row_flat = [false; 18];
                for gy in 0..18usize {
                    let g_off = gy * 18;
                    let mut all_same = true;
                    let c0_co = co_grid[g_off];
                    let c0_cg = cg_grid[g_off];
                    for gx in 1..18usize {
                        if co_grid[g_off + gx] != c0_co || cg_grid[g_off + gx] != c0_cg {
                            all_same = false;
                            break;
                        }
                    }
                    row_flat[gy] = all_same;
                    if all_same {
                        row_co[gy].fill(c0_co);
                        row_cg[gy].fill(c0_cg);
                        continue;
                    }
                    for bx in 0..16usize {
                        let gx = bx + 1;
                        let cl = co_grid[g_off + gx - 1];
                        let cc = co_grid[g_off + gx];
                        let cr = co_grid[g_off + gx + 1];
                        let gl = cg_grid[g_off + gx - 1];
                        let gc = cg_grid[g_off + gx];
                        let gr = cg_grid[g_off + gx + 1];
                        let px0 = bx * 4;
                        if cl == cc && cr == cc && gl == gc && gr == gc {
                            row_co[gy][px0..px0 + 4].fill(cc);
                            row_cg[gy][px0..px0 + 4].fill(gc);
                        } else {
                            for (ix, w3) in B2.iter().enumerate() {
                                row_co[gy][px0 + ix] =
                                    (cl * w3[0] + cc * w3[1] + cr * w3[2] + 64) >> 7;
                                row_cg[gy][px0 + ix] =
                                    (gl * w3[0] + gc * w3[1] + gr * w3[2] + 64) >> 7;
                            }
                        }
                    }
                }
                for by in 0..16usize {
                    let gy = by + 1;
                    let py0 = local_y0 + by * 4;
                    let u_flat = row_flat[gy - 1];
                    let c_flat = row_flat[gy];
                    let d_flat = row_flat[gy + 1];
                    let u_co = &row_co[gy - 1];
                    let c_co = &row_co[gy];
                    let d_co = &row_co[gy + 1];
                    let u_cg = &row_cg[gy - 1];
                    let c_cg = &row_cg[gy];
                    let d_cg = &row_cg[gy + 1];
                    if u_flat
                        && c_flat
                        && d_flat
                        && u_co[0] == c_co[0]
                        && d_co[0] == c_co[0]
                        && u_cg[0] == c_cg[0]
                        && d_cg[0] == c_cg[0]
                    {
                        continue;
                    }
                    for (iy, w3) in B2.iter().enumerate() {
                        let row_base = (py0 + iy) * stride + x0 * 4;
                        for px in 0..64usize {
                            let d_off = row_base + px * 4;
                            if disp[d_off + 3] < 255 {
                                continue;
                            }
                            let nco =
                                (u_co[px] * w3[0] + c_co[px] * w3[1] + d_co[px] * w3[2] + 64) >> 7;
                            let ncg =
                                (u_cg[px] * w3[0] + c_cg[px] * w3[1] + d_cg[px] * w3[2] + 64) >> 7;
                            write_cocg_keep_y(disp, d_off, nco, ncg);
                        }
                    }
                }
                continue;
            }

            // General path for edge tiles or Quarter-Res (bs=8).
            let w_shift = if bs == 4 { 3 } else { 4 };
            let w_sum = 1i32 << w_shift;
            let round_s = w_sum >> 1;
            const W4: [i32; 4] = [3, 1, 1, 3];
            for py in 0..th {
                let by = py / bs;
                let iy = py & (bs - 1);
                let gy = by + 1;
                let dny: isize = if iy < half_bs { -1 } else { 1 };
                let wy = if bs == 4 { W4[iy] } else { W8[iy] };
                let wy0 = w_sum - wy;
                let row_off = (local_y0 + py) * stride + x0 * 4;
                let gy_n = (gy as isize + dny) as usize;
                let row_c = gy * gw;
                let row_n = gy_n * gw;
                for px in 0..tw {
                    let d_off = row_off + px * 4;
                    if disp[d_off + 3] < 255 {
                        continue;
                    }
                    let bx = px / bs;
                    let ix = px & (bs - 1);
                    let gx = bx + 1;
                    let dnx: isize = if ix < half_bs { -1 } else { 1 };
                    let gx_n = (gx as isize + dnx) as usize;
                    let wx = if bs == 4 { W4[ix] } else { W8[ix] };
                    let wx0 = w_sum - wx;
                    let idx_cc = row_c + gx;
                    let idx_x = row_c + gx_n;
                    let idx_y = row_n + gx;
                    let idx_xy = row_n + gx_n;
                    let top_co = (co_grid[idx_cc] * wx0 + co_grid[idx_x] * wx + round_s) >> w_shift;
                    let bot_co = (co_grid[idx_y] * wx0 + co_grid[idx_xy] * wx + round_s) >> w_shift;
                    let new_co = (top_co * wy0 + bot_co * wy + round_s) >> w_shift;
                    let top_cg = (cg_grid[idx_cc] * wx0 + cg_grid[idx_x] * wx + round_s) >> w_shift;
                    let bot_cg = (cg_grid[idx_y] * wx0 + cg_grid[idx_xy] * wx + round_s) >> w_shift;
                    let new_cg = (top_cg * wy0 + bot_cg * wy + round_s) >> w_shift;
                    write_cocg_keep_y(disp, d_off, new_co, new_cg);
                }
            }
        }
    }
}

pub(crate) fn smooth_scaled_chroma_video_tiles(
    disp: &mut [u8],
    ref_bgra: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    tile_video_scale: &[u8],
) {
    if tile_video_scale.len() != cols * rows || ref_bgra.len() != disp.len() || w == 0 || h == 0 {
        return;
    }
    let active_scaled = tile_video_scale.iter().filter(|&&s| s >= 2).count();
    let num_workers = if active_scaled >= 48 && rows >= 4 {
        pool::codec_pool_threads().clamp(1, 6)
    } else {
        1
    };
    if num_workers <= 1 {
        smooth_scaled_chroma_band(disp, ref_bgra, w, h, cols, 0, rows, 0, tile_video_scale);
        return;
    }
    let stride = w * 4;
    let ranges = pool::split_balanced(rows, num_workers);
    let mut rem: &mut [u8] = disp;
    let mut jobs = Vec::with_capacity(ranges.len());
    for (ty_start, ty_end) in ranges {
        let base_y0 = ty_start * TILE_SIZE as usize;
        let band_h = (ty_end * TILE_SIZE as usize).min(h).saturating_sub(base_y0);
        let split_at = (band_h * stride).min(rem.len());
        let (band, rest) = rem.split_at_mut(split_at);
        rem = rest;
        jobs.push(move || {
            smooth_scaled_chroma_band(
                band,
                ref_bgra,
                w,
                h,
                cols,
                ty_start,
                ty_end,
                base_y0,
                tile_video_scale,
            );
        });
    }
    pool::par_run_scoped(jobs);
}
