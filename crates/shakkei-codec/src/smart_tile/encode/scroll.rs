//! Finding by how much a part of the window has scrolled.

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::smart_tile::encode::tile::DirtyTile;
use crate::smart_tile::pixels::CopyRectOp;

/// The move that most lines made, with their number. Of several the shortest, as lines that repeat
/// also match further away.
pub(crate) fn most_voted(votes: HashMap<isize, usize>) -> Option<(isize, usize)> {
    votes
        .into_iter()
        .max_by_key(|&(d, v)| (v, Reverse(d.unsigned_abs()), d))
}

fn hash_row_strip(
    bgra: &[u8],
    width: usize,
    y: usize,
    x_start: usize,
    x_end: usize,
) -> (u64, bool) {
    let stride = width * 4;
    let base = y * stride;
    let step = ((x_end - x_start) / 96).max(1);
    let mut h: u64 = 0xcbf29ce484222325;
    let first_off = base + x_start * 4;
    let first_px = u32::from_ne_bytes([
        bgra[first_off],
        bgra[first_off + 1],
        bgra[first_off + 2],
        bgra[first_off + 3],
    ]);
    let mut uniform = true;
    let mut x = x_start;
    while x < x_end {
        let off = base + x * 4;
        let px = u32::from_ne_bytes([bgra[off], bgra[off + 1], bgra[off + 2], bgra[off + 3]]);
        if px != first_px {
            uniform = false;
        }
        h ^= px as u64;
        h = h.wrapping_mul(0x100000001b3);
        x += step;
    }
    (h, uniform)
}

fn hash_col_strip(
    bgra: &[u8],
    width: usize,
    x: usize,
    y_start: usize,
    y_end: usize,
) -> (u64, bool) {
    let stride = width * 4;
    let step = ((y_end - y_start) / 96).max(1);
    let mut h: u64 = 0xcbf29ce484222325;
    let first_off = y_start * stride + x * 4;
    let first_px = u32::from_ne_bytes([
        bgra[first_off],
        bgra[first_off + 1],
        bgra[first_off + 2],
        bgra[first_off + 3],
    ]);
    let mut uniform = true;
    let mut y = y_start;
    while y < y_end {
        let off = y * stride + x * 4;
        let px = u32::from_ne_bytes([bgra[off], bgra[off + 1], bgra[off + 2], bgra[off + 3]]);
        if px != first_px {
            uniform = false;
        }
        h ^= px as u64;
        h = h.wrapping_mul(0x100000001b3);
        y += step;
    }
    (h, uniform)
}

/// Whether tiles changed in three rows on end. To look for a scroll takes long, and what changes
/// in fewer rows is rather a line of text that is being typed, together with a status bar.
pub(crate) fn is_taller_than_text(changed: &[DirtyTile]) -> bool {
    let has_row = |ty: usize| changed.binary_search_by_key(&ty, |t| t.1).is_ok();
    changed
        .iter()
        .any(|&(_, ty, ..)| has_row(ty + 1) && has_row(ty + 2))
}

/// Detect a dominant vertical or horizontal scroll sub-rectangle between `prev` and `cur`, given
/// the pixel columns `[start, end)` outside which nothing changed, so that content filling only
/// one side of a wide window is found too.
pub(crate) fn detect_scroll_in_changed_columns(
    prev: &[u8],
    cur: &[u8],
    width: u32,
    height: u32,
    changed: (usize, usize),
) -> Option<CopyRectOp> {
    let w = width as usize;
    let h = height as usize;
    if w < 192 || h < 192 || prev.len() != cur.len() {
        return None;
    }
    if let Some(op) = detect_vertical_scroll(prev, cur, w, h, changed) {
        return Some(op);
    }
    detect_horizontal_scroll(prev, cur, w, h)
}

fn detect_vertical_scroll(
    prev: &[u8],
    cur: &[u8],
    w: usize,
    h: usize,
    changed: (usize, usize),
) -> Option<CopyRectOp> {
    // Bands without a changed column cannot show a scroll.
    let bands = [(w / 4, (w * 3) / 4), (w / 6, w / 2), (w / 2, (w * 5) / 6)]
        .into_iter()
        .filter(|&(x_start, x_end)| x_start < changed.1 && changed.0 < x_end);
    // The fixed bands miss short lines at the edge of a wide window (a terminal's `ls` or `tree`).
    let changed_band = (changed.0, changed.1.min(changed.0 + w / 2));
    let changed_first = changed.1 - changed.0 <= w / 2;

    // 1. Fast exact-hash band probe (handles both small and huge page-down scrolls).
    let probes = changed_first
        .then_some(changed_band)
        .into_iter()
        .chain(bands)
        .chain((!changed_first).then_some(changed_band));
    for (x_start, x_end) in probes.clone() {
        if x_end <= x_start + 32 {
            continue;
        }
        if let Some(op) = detect_vertical_scroll_band(prev, cur, w, h, x_start, x_end) {
            return Some(op);
        }
    }
    // 2. Subpixel/smooth-scroll resilient 1D row-profile SAD fallback (for Chromium/VS Code
    //    where fractional smooth scrolling perturbs antialiased font pixels by a few levels), and
    //    for a `prev` still holding lossy tiles.
    for (x_start, x_end) in probes {
        if x_end <= x_start + 32 {
            continue;
        }
        if let Some(op) = detect_vertical_scroll_fuzzy(prev, cur, w, h, x_start, x_end) {
            return Some(op);
        }
    }
    None
}

/// Compute a 4-segment mean-luma profile for row `y` across `[x_start, x_end)`.
/// Invariant to small subpixel antialiasing differences during fractional smooth scrolling.
fn row_luma_profile(bgra: &[u8], width: usize, y: usize, x_start: usize, x_end: usize) -> [i32; 4] {
    let stride = width * 4;
    let base = y * stride;
    let span = x_end - x_start;
    let seg_w = (span / 4).max(1);
    let step = (seg_w / 16).max(1);
    let mut prof = [0i32; 4];
    for (s, prof) in prof.iter_mut().enumerate() {
        let sx0 = x_start + s * seg_w;
        let sx1 = (sx0 + seg_w).min(x_end);
        let mut sum = 0i32;
        let mut cnt = 0i32;
        let mut x = sx0;
        while x < sx1 {
            let off = base + x * 4;
            let b = bgra[off] as i32;
            let g = bgra[off + 1] as i32;
            let r = bgra[off + 2] as i32;
            sum += (r + 2 * g + b) >> 2;
            cnt += 1;
            x += step;
        }
        *prof = if cnt > 0 { sum / cnt } else { 0 };
    }
    prof
}

#[inline]
fn profile_sad(a: &[i32; 4], b: &[i32; 4]) -> i32 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() + (a[3] - b[3]).abs()
}

/// Fuzzy vertical scroll detector using 1D row-luma profile correlation.
/// Catches Chromium/VS Code fractional smooth-scrolling even when every antialiased pixel shifts slightly.
fn detect_vertical_scroll_fuzzy(
    prev: &[u8],
    cur: &[u8],
    w: usize,
    h: usize,
    x_start: usize,
    x_end: usize,
) -> Option<CopyRectOp> {
    let mut prev_prof = Vec::with_capacity(h);
    let mut cur_prof = Vec::with_capacity(h);
    for y in 0..h {
        prev_prof.push(row_luma_profile(prev, w, y, x_start, x_end));
        cur_prof.push(row_luma_profile(cur, w, y, x_start, x_end));
    }

    // Focus search on rows that actually changed (skip static top/bottom bars).
    let max_dy = (h / 3).min(240) as isize;
    let y_lo = (h / 8).max(16);
    let y_hi = h.saturating_sub(y_lo);
    if y_hi <= y_lo + 64 {
        return None;
    }

    // Baseline SAD at dy = 0 (how much the band changed without shifting).
    let mut base_sad: i64 = 0;
    let mut changed_samples = 0usize;
    for y in (y_lo..y_hi).step_by(2) {
        let d = profile_sad(&cur_prof[y], &prev_prof[y]);
        base_sad += d as i64;
        if d > 2 {
            changed_samples += 1;
        }
    }
    if changed_samples < 12 || base_sad < 80 {
        return None;
    }

    // Coarse-to-fine search over dy in [-max_dy, max_dy] (excluding 0).
    let mut best_dy: isize = 0;
    let mut best_sad: i64 = i64::MAX;

    // Coarse pass: test every integer dy (so odd smooth-scroll deltas never lose to line-height harmonics).
    for dy in -max_dy..=max_dy {
        if dy == 0 {
            continue;
        }
        let mut sad: i64 = 0;
        let mut count: i64 = 0;
        for y in (y_lo..y_hi).step_by(4) {
            let py = y as isize - dy;
            if py >= 0 && (py as usize) < h {
                sad += profile_sad(&cur_prof[y], &prev_prof[py as usize]) as i64;
                count += 1;
            }
        }
        if count > 0 {
            let norm_sad = sad * ((y_hi - y_lo) as i64 / 2) / count;
            if norm_sad < best_sad {
                best_sad = norm_sad;
                best_dy = dy;
            }
        }
    }

    // Fine pass: refine +/- 2 pixels around best_dy.
    let center = best_dy;
    for dy in (center - 2).max(-max_dy)..=(center + 2).min(max_dy) {
        if dy == 0 {
            continue;
        }
        let mut sad: i64 = 0;
        let mut count: i64 = 0;
        for y in (y_lo..y_hi).step_by(2) {
            let py = y as isize - dy;
            if py >= 0 && (py as usize) < h {
                sad += profile_sad(&cur_prof[y], &prev_prof[py as usize]) as i64;
                count += 1;
            }
        }
        if count > 0 {
            let norm_sad = sad * ((y_hi - y_lo) as i64 / 2) / count;
            if norm_sad < best_sad {
                best_sad = norm_sad;
                best_dy = dy;
            }
        }
    }

    // Require shifting by best_dy (allowing fractional subpixel interpolation between `py` and
    // `py +/- 1` for smooth-scrolling + subpixel font rendering) to explain at least 65% of the
    // row-profile difference.
    let subpel_prof_sad = |y: usize, dy: isize| -> i32 {
        let py = y as isize - dy;
        let p0 = prev_prof[py as usize];
        let p_prev = prev_prof[(py - 1).clamp(0, (h - 1) as isize) as usize];
        let p_next = prev_prof[(py + 1).clamp(0, (h - 1) as isize) as usize];
        let mut s_prev = 0i32;
        let mut s_next = 0i32;
        for k in 0..4 {
            let c = cur_prof[y][k];
            let lo0 = p0[k].min(p_prev[k]);
            let hi0 = p0[k].max(p_prev[k]);
            s_prev += if c < lo0 {
                lo0 - c
            } else if c > hi0 {
                c - hi0
            } else {
                0
            };
            let lo1 = p0[k].min(p_next[k]);
            let hi1 = p0[k].max(p_next[k]);
            s_next += if c < lo1 {
                lo1 - c
            } else if c > hi1 {
                c - hi1
            } else {
                0
            };
        }
        s_prev.min(s_next)
    };

    let mut subpel_sad: i64 = 0;
    let mut subpel_cnt: i64 = 0;
    for y in (y_lo..y_hi).step_by(2) {
        let py = y as isize - best_dy;
        if py >= 0 && (py as usize) < h {
            subpel_sad += subpel_prof_sad(y, best_dy) as i64;
            subpel_cnt += 1;
        }
    }
    let eff_best_sad = if subpel_cnt > 0 {
        best_sad.min(subpel_sad * ((y_hi - y_lo) as i64 / 2) / subpel_cnt)
    } else {
        best_sad
    };
    if best_dy == 0 || eff_best_sad * 100 > base_sad * 35 {
        return None;
    }

    // Find the longest contiguous vertical span where shifted row profiles match closely.
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut gap = 0usize;

    for y in 0..h {
        let py = y as isize - best_dy;
        let matches = if py >= 0 && (py as usize) < h {
            let d_shift = subpel_prof_sad(y, best_dy);
            let d_zero = profile_sad(&cur_prof[y], &prev_prof[y]);
            // Match if shifted error is small AND either it actually moved or is part of uniform spacing.
            d_shift <= 20 && (d_shift <= d_zero || d_zero <= 2)
        } else {
            false
        };
        if matches {
            if run_len == 0 {
                run_start = y;
            }
            run_len = (y - run_start) + 1;
            gap = 0;
            if run_len > best_len {
                best_len = run_len;
                best_start = run_start;
            }
        } else {
            gap += 1;
            if gap > 2 {
                run_len = 0;
                gap = 0;
            }
        }
    }

    if best_len < 64 {
        return None;
    }

    // Refine horizontal bounds in 16-pixel columns using approximate pixel match
    // (mean per-channel error <= 14 across sample rows, allowing up to 25% overlay rows).
    let stride = w * 4;
    let cols = w / 16;
    let mut sample_rows = Vec::with_capacity(12);
    let step_y = (best_len / 12).max(1);
    let mut sy = best_start;
    while sy < best_start + best_len && sample_rows.len() < 12 {
        sample_rows.push(sy);
        sy += step_y;
    }
    if sample_rows.is_empty() {
        return None;
    }

    let max_mismatches = sample_rows.len() / 4;
    let mut col_matches = vec![false; cols];
    for (c, matches) in col_matches.iter_mut().enumerate() {
        let x0 = c * 16;
        let mut mismatches = 0usize;
        for &y in &sample_rows {
            let py = (y as isize - best_dy) as usize;
            let py_prev = py.saturating_sub(1);
            let py_next = (py + 1).min(h - 1);
            let c_off = y * stride + x0 * 4;
            let p_off = py * stride + x0 * 4;
            let p_prev_off = py_prev * stride + x0 * 4;
            let p_next_off = py_next * stride + x0 * 4;
            // Sample 4 pixels across the 16-pixel column using subpixel vertical interval distance
            // so 0.1..0.9px fractional smooth-scrolling on high-contrast AA text still matches cleanly.
            let mut err_sum = 0u32;
            for px in (0..16).step_by(4) {
                let co = c_off + px * 4;
                let po = p_off + px * 4;
                let p0 = p_prev_off + px * 4;
                let p1 = p_next_off + px * 4;
                for ch in 0..3 {
                    let c = cur[co + ch];
                    let mid = prev[po + ch];
                    let lo = mid.min(prev[p0 + ch]).min(prev[p1 + ch]);
                    let hi = mid.max(prev[p0 + ch]).max(prev[p1 + ch]);
                    err_sum += if c < lo {
                        (lo - c) as u32
                    } else if c > hi {
                        (c - hi) as u32
                    } else {
                        0
                    };
                }
            }
            // 4 pixels * 3 channels = 12 channels; mean <= 14 -> sum <= 168.
            if err_sum > 168 {
                mismatches += 1;
                if mismatches > max_mismatches {
                    break;
                }
            }
        }
        *matches = mismatches <= max_mismatches;
    }

    let mut bx_start = 0usize;
    let mut bx_len = 0usize;
    let mut cx_start = 0usize;
    let mut cx_len = 0usize;
    for (c, &m) in col_matches.iter().enumerate() {
        if m {
            if cx_len == 0 {
                cx_start = c;
            }
            cx_len += 1;
            if cx_len > bx_len {
                bx_len = cx_len;
                bx_start = cx_start;
            }
        } else {
            cx_len = 0;
        }
    }

    let rect_x = bx_start * 16;
    let rect_w = bx_len * 16;
    if rect_w < 128 || rect_w * best_len < 64 * 64 * 6 {
        return None;
    }

    let src_y = (best_start as isize - best_dy) as usize;
    Some(CopyRectOp {
        dst_x: rect_x as u16,
        dst_y: best_start as u16,
        w: rect_w as u16,
        h: best_len as u16,
        src_x: rect_x as u16,
        src_y: src_y as u16,
    })
}

fn detect_vertical_scroll_band(
    prev: &[u8],
    cur: &[u8],
    w: usize,
    h: usize,
    x_start: usize,
    x_end: usize,
) -> Option<CopyRectOp> {
    let mut prev_hashes = Vec::with_capacity(h);
    let mut cur_hashes = Vec::with_capacity(h);
    let mut prev_map: HashMap<u64, usize> = HashMap::with_capacity(h);

    for y in 0..h {
        let (ph, p_unif) = hash_row_strip(prev, w, y, x_start, x_end);
        let (ch, c_unif) = hash_row_strip(cur, w, y, x_start, x_end);
        prev_hashes.push((ph, p_unif));
        cur_hashes.push((ch, c_unif));
        if !p_unif {
            prev_map.entry(ph).or_insert(y);
        }
    }

    let max_dy = (h / 2) as isize;
    let mut votes: HashMap<isize, usize> = HashMap::new();
    for y in 0..h {
        let (ch, c_unif) = cur_hashes[y];
        if c_unif || ch == prev_hashes[y].0 {
            continue;
        }
        if let Some(&py) = prev_map.get(&ch) {
            let dy = y as isize - py as isize;
            if dy != 0 && dy.abs() <= max_dy {
                *votes.entry(dy).or_insert(0) += 1;
            }
        }
    }

    let (best_dy, best_votes) = most_voted(votes)?;
    if best_votes < 24 {
        return None;
    }

    // Find the longest contiguous vertical run of rows matching `cur[y] == prev[y - best_dy]`
    // in the probed strip (allowing uniform background rows inside the scrolled viewport).
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut run_non_uniform = 0usize;
    let mut best_non_uniform = 0usize;

    for y in 0..h {
        let py = y as isize - best_dy;
        let matches = if py >= 0 && (py as usize) < h {
            let (ch, c_unif) = cur_hashes[y];
            let (ph, _) = prev_hashes[py as usize];
            ch == ph && (c_unif || ch != prev_hashes[y].0)
        } else {
            false
        };
        if matches {
            if run_len == 0 {
                run_start = y;
                run_non_uniform = 0;
            }
            run_len += 1;
            if !cur_hashes[y].1 {
                run_non_uniform += 1;
            }
            if run_len > best_len {
                best_len = run_len;
                best_start = run_start;
                best_non_uniform = run_non_uniform;
            }
        } else {
            run_len = 0;
        }
    }

    if best_len < 64 || best_non_uniform < 16 {
        return None;
    }

    // Refine horizontal bounds `[x_left, x_right)` in 16-pixel columns to exclude fixed sidebars/borders.
    // Allow up to 25% mismatched sample rows per column so small floating badges/overlays don't
    // reject the scroll rect (the dirty-tile pass automatically fixes any overlay tiles losslessly).
    let stride = w * 4;
    let cols = w / 16;
    let mut sample_rows = Vec::with_capacity(12);
    let step_y = (best_len / 12).max(1);
    let mut sy = best_start;
    while sy < best_start + best_len && sample_rows.len() < 12 {
        if !cur_hashes[sy].1 {
            sample_rows.push(sy);
        }
        sy += step_y;
    }
    if sample_rows.is_empty() {
        return None;
    }

    let max_mismatches = sample_rows.len() / 4;
    let mut col_matches = vec![false; cols];
    for (c, matches) in col_matches.iter_mut().enumerate() {
        let x0 = c * 16;
        let mut mismatches = 0usize;
        for &y in &sample_rows {
            let py = (y as isize - best_dy) as usize;
            let c_off = y * stride + x0 * 4;
            let p_off = py * stride + x0 * 4;
            if cur[c_off..c_off + 64] != prev[p_off..p_off + 64] {
                mismatches += 1;
                if mismatches > max_mismatches {
                    break;
                }
            }
        }
        *matches = mismatches <= max_mismatches;
    }

    // Find longest contiguous matching column span.
    let mut bx_start = 0usize;
    let mut bx_len = 0usize;
    let mut cx_start = 0usize;
    let mut cx_len = 0usize;
    for (c, &m) in col_matches.iter().enumerate() {
        if m {
            if cx_len == 0 {
                cx_start = c;
            }
            cx_len += 1;
            if cx_len > bx_len {
                bx_len = cx_len;
                bx_start = cx_start;
            }
        } else {
            cx_len = 0;
        }
    }

    let rect_x = bx_start * 16;
    let rect_w = bx_len * 16;
    if rect_w < 128 || rect_w * best_len < 64 * 64 * 6 {
        return None;
    }

    let src_y = (best_start as isize - best_dy) as usize;
    Some(CopyRectOp {
        dst_x: rect_x as u16,
        dst_y: best_start as u16,
        w: rect_w as u16,
        h: best_len as u16,
        src_x: rect_x as u16,
        src_y: src_y as u16,
    })
}

fn detect_horizontal_scroll(prev: &[u8], cur: &[u8], w: usize, h: usize) -> Option<CopyRectOp> {
    let y_start = h / 4;
    let y_end = (h * 3) / 4;

    let mut prev_hashes = Vec::with_capacity(w);
    let mut cur_hashes = Vec::with_capacity(w);
    let mut prev_map: HashMap<u64, usize> = HashMap::with_capacity(w);

    for x in 0..w {
        let (ph, p_unif) = hash_col_strip(prev, w, x, y_start, y_end);
        let (ch, c_unif) = hash_col_strip(cur, w, x, y_start, y_end);
        prev_hashes.push((ph, p_unif));
        cur_hashes.push((ch, c_unif));
        if !p_unif {
            prev_map.entry(ph).or_insert(x);
        }
    }

    let max_dx = (w / 2) as isize;
    let mut votes: HashMap<isize, usize> = HashMap::new();
    for x in 0..w {
        let (ch, c_unif) = cur_hashes[x];
        if c_unif || ch == prev_hashes[x].0 {
            continue;
        }
        if let Some(&px) = prev_map.get(&ch) {
            let dx = x as isize - px as isize;
            if dx != 0 && dx.abs() <= max_dx {
                *votes.entry(dx).or_insert(0) += 1;
            }
        }
    }

    let (best_dx, best_votes) = most_voted(votes)?;
    if best_votes < 24 {
        return None;
    }

    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut run_non_uniform = 0usize;
    let mut best_non_uniform = 0usize;

    for x in 0..w {
        let px = x as isize - best_dx;
        let matches = if px >= 0 && (px as usize) < w {
            let (ch, c_unif) = cur_hashes[x];
            let (ph, _) = prev_hashes[px as usize];
            ch == ph && (c_unif || ch != prev_hashes[x].0)
        } else {
            false
        };
        if matches {
            if run_len == 0 {
                run_start = x;
                run_non_uniform = 0;
            }
            run_len += 1;
            if !cur_hashes[x].1 {
                run_non_uniform += 1;
            }
            if run_len > best_len {
                best_len = run_len;
                best_start = run_start;
                best_non_uniform = run_non_uniform;
            }
        } else {
            run_len = 0;
        }
    }

    if best_len < 64 || best_non_uniform < 16 {
        return None;
    }

    // Refine vertical bounds in 16-pixel rows.
    let stride = w * 4;
    let rows = h / 16;
    let mut sample_cols = Vec::with_capacity(12);
    let step_x = (best_len / 12).max(1);
    let mut sx = best_start;
    while sx < best_start + best_len && sample_cols.len() < 12 {
        if !cur_hashes[sx].1 {
            sample_cols.push(sx);
        }
        sx += step_x;
    }
    if sample_cols.is_empty() {
        return None;
    }

    let mut row_matches = vec![false; rows];
    for (r, matches) in row_matches.iter_mut().enumerate() {
        let y0 = r * 16;
        let mut ok = true;
        'outer: for dy in (0..16).step_by(4) {
            let y = y0 + dy;
            for &x in &sample_cols {
                let px = (x as isize - best_dx) as usize;
                let c_off = y * stride + x * 4;
                let p_off = y * stride + px * 4;
                if cur[c_off..c_off + 4] != prev[p_off..p_off + 4] {
                    ok = false;
                    break 'outer;
                }
            }
        }
        *matches = ok;
    }

    let mut by_start = 0usize;
    let mut by_len = 0usize;
    let mut cy_start = 0usize;
    let mut cy_len = 0usize;
    for (r, &m) in row_matches.iter().enumerate() {
        if m {
            if cy_len == 0 {
                cy_start = r;
            }
            cy_len += 1;
            if cy_len > by_len {
                by_len = cy_len;
                by_start = cy_start;
            }
        } else {
            cy_len = 0;
        }
    }

    let rect_y = by_start * 16;
    let rect_h = by_len * 16;
    if rect_h < 128 || best_len * rect_h < 64 * 64 * 6 {
        return None;
    }

    let src_x = (best_start as isize - best_dx) as usize;
    Some(CopyRectOp {
        dst_x: best_start as u16,
        dst_y: rect_y as u16,
        w: best_len as u16,
        h: rect_h as u16,
        src_x: src_x as u16,
        src_y: rect_y as u16,
    })
}
