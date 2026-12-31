//! Tiles of text and icons: solid, few colors, antialiased text.

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::encode::intrabc::{
    emit_subblock_intrabc, plan_subblock_intrabc, try_write_whole_tile_intrabc, IntraBcHashTable,
};
use crate::smart_tile::encode::lossless::write_lossless_tile;
use crate::smart_tile::format::{MODE_FLAG_ALPHA, MODE_PALETTE, MODE_SOLID, MODE_TEXT_RAMP};
use crate::smart_tile::pixels::fill_bgra_tile_u32;
use crate::smart_tile::predict::eval_text_ramp_lut;
use crate::smart_tile::simd::{self, try_avx2, try_neon};

pub(super) const CPU_SCAN_OPAQUE: u8 = 1 << 0;

pub(super) const CPU_SCAN_SOLID: u8 = 1 << 1;

pub(super) const CPU_SCAN_SCC: u8 = 1 << 2;

pub(crate) fn tile_is_opaque(bgra: &[u8], fb_w: u32, x0: u32, y0: u32, tw: u32, th: u32) -> bool {
    try_avx2!(tile_is_opaque(bgra, fb_w, x0, y0, tw, th));
    try_neon!(tile_is_opaque(bgra, fb_w, x0, y0, tw, th));
    simd::tile_is_opaque_scalar(bgra, fb_w, x0, y0, tw, th)
}

/// What `classify_cpu_tile` counts in a row of pixels.
struct RowScan {
    /// Bits set in every pixel.
    common_bits: u32,
    /// Pixels like the one before.
    equal: u32,
    /// Pixels of which a color differs by 16 or more from the one before.
    sharp: u32,
}

fn scan_row(row: &[[u8; 4]]) -> RowScan {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn with_avx2(row: &[[u8; 4]]) -> RowScan {
            scan_row_any(row)
        }
        if crate::smart_tile::use_simd() && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            return unsafe { with_avx2(row) };
        }
    }
    scan_row_any(row)
}

#[inline(always)]
fn scan_row_any(row: &[[u8; 4]]) -> RowScan {
    let common_bits = row
        .iter()
        .fold(u32::MAX, |bits, px| bits & u32::from_le_bytes(*px));
    let (mut equal, mut sharp) = (0, 0);
    for (px, before) in row[1..].iter().zip(row) {
        let (a, b) = (u32::from_le_bytes(*px), u32::from_le_bytes(*before));
        let step = |shift: u32| ((a >> shift) & 0xFF).abs_diff((b >> shift) & 0xFF);
        equal += u32::from(a == b);
        sharp += u32::from(step(0).max(step(8)).max(step(16)) >= 16);
    }
    RowScan {
        common_bits,
        equal,
        sharp,
    }
}

/// Single-pass zero-allocation CPU tile scan returning `(CPU_SCAN_*, first_px_u32)`.
pub(super) fn classify_cpu_tile(
    bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> (u8, u32) {
    if tw == 0 || th == 0 {
        return (CPU_SCAN_OPAQUE | CPU_SCAN_SOLID, 0xFF00_0000);
    }
    let stride = fb_w as usize * 4;
    let first_off = (y0 as usize) * stride + (x0 as usize) * 4;
    let first_px = u32::from_le_bytes([
        bgra[first_off],
        bgra[first_off + 1],
        bgra[first_off + 2],
        bgra[first_off + 3],
    ]);
    let mut and_mask = u32::MAX;
    let mut horiz_eq = 0u32;
    let mut sharp_step = 0u32;
    let mut vert_neq = 0u32;
    let mut prev_row_first = first_px;

    for row in bgra[first_off..].chunks(stride).take(th as usize) {
        let row = row[..tw as usize * 4].as_chunks::<4>().0;
        let counts = scan_row(row);
        and_mask &= counts.common_bits;
        horiz_eq += counts.equal;
        sharp_step += counts.sharp;
        let row_first = u32::from_le_bytes(row[0]);
        vert_neq += u32::from(row_first != prev_row_first);
        prev_row_first = row_first;
    }
    let all_same = vert_neq == 0 && horiz_eq == (tw - 1) * th;

    let mut flags = 0u8;
    if (and_mask & 0xFF00_0000) == 0xFF00_0000 {
        flags |= CPU_SCAN_OPAQUE;
    }
    if all_same {
        flags |= CPU_SCAN_SOLID;
    } else {
        let pairs = tw.saturating_sub(1) * th;
        let has_bimodal_runs = pairs > 0
            && horiz_eq * 100 >= pairs * 68
            && sharp_step >= 1
            && sharp_step * 4 >= (pairs - horiz_eq);
        let is_clean_h_divider = horiz_eq == pairs && vert_neq <= 2;
        if has_bimodal_runs || is_clean_h_divider {
            flags |= CPU_SCAN_SCC;
        }
    }
    (flags, first_px)
}

#[inline]
pub(super) fn write_solid_tile(
    solid_px: u32,
    is_opaque: bool,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) {
    let b = solid_px.to_le_bytes();
    if is_opaque && b[3] == 255 {
        out.push(MODE_SOLID);
        out.extend_from_slice(&b[..3]);
        row_cache.insert(u32::from_le_bytes([b[0], b[1], b[2], 255]));
    } else {
        out.push(MODE_SOLID | MODE_FLAG_ALPHA);
        out.extend_from_slice(&b);
        row_cache.insert(solid_px);
    }
}

/// Attempt lossless `MODE_SOLID` (1 color) or `MODE_PALETTE` (`2..=16` exact colors) with
/// per-row `RowColorCache` inheritance and XOR-above-row index prediction.
pub(super) fn try_write_palette_tile(
    mut ref_bgra: Option<&mut [u8]>,
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) -> bool {
    if tw == 0 || th == 0 {
        return false;
    }
    let stride = fb_w as usize * 4;
    let mut uniq_colors = [0u32; 16];
    let mut uniq_counts = [0u32; 16];
    let mut n_uniq = 0usize;
    // Most pixels have the color of the one before.
    let mut last = (0u32, 0usize);

    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let c = u32::from_le_bytes([
                cur_bgra[p],
                cur_bgra[p + 1],
                cur_bgra[p + 2],
                if is_opaque { 255 } else { cur_bgra[p + 3] },
            ]);
            if c == last.0 && n_uniq > 0 {
                uniq_counts[last.1] += 1;
                continue;
            }
            let found = uniq_colors[..n_uniq].iter().position(|&uc| uc == c);
            if let Some(idx) = found {
                uniq_counts[idx] += 1;
                last = (c, idx);
            } else {
                if n_uniq >= 16 {
                    return false;
                }
                uniq_colors[n_uniq] = c;
                uniq_counts[n_uniq] = 1;
                last = (c, n_uniq);
                n_uniq += 1;
            }
        }
    }

    if n_uniq == 1 {
        write_solid_tile(uniq_colors[0], is_opaque, row_cache, out);
        if let Some(rf) = ref_bgra.as_deref_mut() {
            fill_bgra_tile_u32(rf, fb_w, x0, y0, tw, th, uniq_colors[0]);
        }
        return true;
    }

    // Build canonical palette: inherited colors from `row_cache` first (in ascending cache slot
    // order, signaled via 2-byte `cache_mask`), followed by new literal colors sorted by frequency.
    let mut cache_mask = 0u16;
    let mut is_cached = [false; 16];
    let mut palette = [0u32; 16];
    let mut pal_len = 0usize;

    for (ci, &cc) in row_cache
        .colors
        .iter()
        .enumerate()
        .take(row_cache.len as usize)
    {
        if is_opaque && (cc >> 24) != 0xFF {
            continue;
        }
        for ui in 0..n_uniq {
            if !is_cached[ui] && uniq_colors[ui] == cc {
                is_cached[ui] = true;
                cache_mask |= 1u16 << ci;
                palette[pal_len] = cc;
                pal_len += 1;
                break;
            }
        }
    }
    let num_cached = pal_len;
    let mut uncached: [(u32, u32); 16] = [(0, 0); 16];
    let mut num_uncached = 0usize;
    for ui in 0..n_uniq {
        if !is_cached[ui] {
            uncached[num_uncached] = (uniq_colors[ui], uniq_counts[ui]);
            num_uncached += 1;
        }
    }
    // Insertion sort descending by count (tie-break ascending by color u32 for determinism).
    for i in 1..num_uncached {
        let item = uncached[i];
        let mut j = i;
        while j > 0
            && (item.1 > uncached[j - 1].1
                || (item.1 == uncached[j - 1].1 && item.0 < uncached[j - 1].0))
        {
            uncached[j] = uncached[j - 1];
            j -= 1;
        }
        uncached[j] = item;
    }
    for &(c, _) in &uncached[..num_uncached] {
        palette[pal_len] = c;
        pal_len += 1;
    }
    debug_assert_eq!(pal_len, n_uniq);

    let (bits_per_idx, idx_bits_code): (usize, u8) = if pal_len <= 2 {
        (1, 0)
    } else if pal_len <= 4 {
        (2, 1)
    } else {
        (4, 2)
    };
    let hdr0 =
        (idx_bits_code << 6) | (if cache_mask != 0 { 1 << 5 } else { 0 }) | ((pal_len - 1) as u8);

    out.push(MODE_PALETTE | if is_opaque { 0 } else { MODE_FLAG_ALPHA });
    out.push(hdr0);
    if cache_mask != 0 {
        out.extend_from_slice(&cache_mask.to_le_bytes());
    }
    for &c in &palette[num_cached..pal_len] {
        let b = c.to_le_bytes();
        if is_opaque {
            out.extend_from_slice(&b[..3]);
        } else {
            out.extend_from_slice(&b);
        }
    }

    let row_packed_bytes = (tw as usize * bits_per_idx).div_ceil(8);
    out.reserve((th as usize) * row_packed_bytes);
    let mut prev_packed = [0u8; 32];
    let mut cur_packed = [0u8; 32];
    let mut last = (palette[0], 0);

    for py in 0..(th as usize) {
        cur_packed[..row_packed_bytes].fill(0);
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let c = u32::from_le_bytes([
                cur_bgra[p],
                cur_bgra[p + 1],
                cur_bgra[p + 2],
                if is_opaque { 255 } else { cur_bgra[p + 3] },
            ]);
            if c != last.0 {
                let at = palette[..pal_len].iter().position(|&pc| pc == c);
                last = (c, at.unwrap_or(0));
            }
            let idx = last.1 as u8;
            let bit_pos = px * bits_per_idx;
            cur_packed[bit_pos >> 3] |= idx << (bit_pos & 7);
        }
        for b in 0..row_packed_bytes {
            out.push(cur_packed[b] ^ prev_packed[b]);
            prev_packed[b] = cur_packed[b];
        }
        if let Some(rf) = ref_bgra.as_deref_mut() {
            let row_bytes = tw as usize * 4;
            rf[row_off..row_off + row_bytes]
                .copy_from_slice(&cur_bgra[row_off..row_off + row_bytes]);
        }
    }

    for &c in palette[..pal_len].iter().rev() {
        row_cache.insert(c);
    }
    true
}

/// Attempt 2-endpoint 4-bit linear blend ramp (`MODE_TEXT_RAMP`) for opaque antialiased text tiles
/// whose intermediate FreeType/GTK shades overflow a 16-color exact palette (`max_ch_err <= 8`).
/// Not for a tile with an area of another colour that the ramp lacks, such as the highlighted line of
/// an editor: a slightly wrong shade is invisible at the edge of a letter, but not there.
/// Returns `Some((has_residual_err, lut, indices_64x64))` when emitted.
pub(super) fn try_write_text_ramp_core(
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    row_cache: &mut RowColorCache,
    out: &mut Vec<u8>,
) -> Option<(bool, [u32; 16], [u8; 4096])> {
    /// Letters have a few such pixels too.
    const MAX_FLAT_ERRORS: u32 = 16;
    let total_px = (tw as usize) * (th as usize);
    if total_px < 4 {
        return None;
    }
    let stride = fb_w as usize * 4;

    // 1. Boyer-Moore majority vote over horizontal matching pairs to find flat background `c_bg`.
    let mut cand_bg = u32::from_le_bytes([
        cur_bgra[(y0 as usize) * stride + (x0 as usize) * 4],
        cur_bgra[(y0 as usize) * stride + (x0 as usize) * 4 + 1],
        cur_bgra[(y0 as usize) * stride + (x0 as usize) * 4 + 2],
        255,
    ]);
    let mut vote = 0u32;
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let mut prev = u32::from_le_bytes([
            cur_bgra[row_off],
            cur_bgra[row_off + 1],
            cur_bgra[row_off + 2],
            255,
        ]);
        for px in 1..(tw as usize) {
            let p = row_off + px * 4;
            let cur = u32::from_le_bytes([cur_bgra[p], cur_bgra[p + 1], cur_bgra[p + 2], 255]);
            if cur == prev {
                if vote == 0 {
                    cand_bg = cur;
                    vote = 1;
                } else if cur == cand_bg {
                    vote += 1;
                } else {
                    vote -= 1;
                }
            }
            prev = cur;
        }
    }

    // 2. Verify `c_bg` frequency and locate foreground endpoint `c_fg` at maximum L1 distance.
    let bg_b = cand_bg.to_le_bytes();
    let mut bg_count = 0usize;
    let mut best_fg = cand_bg;
    let mut best_dist = 0u32;
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let cur = u32::from_le_bytes([cur_bgra[p], cur_bgra[p + 1], cur_bgra[p + 2], 255]);
            if cur == cand_bg {
                bg_count += 1;
            } else {
                let d = cur_bgra[p].abs_diff(bg_b[0]) as u32
                    + cur_bgra[p + 1].abs_diff(bg_b[1]) as u32
                    + cur_bgra[p + 2].abs_diff(bg_b[2]) as u32;
                if d > best_dist || (d == best_dist && cur > best_fg) {
                    best_dist = d;
                    best_fg = cur;
                }
            }
        }
    }
    if bg_count * 4 < total_px || best_dist < 24 || best_fg == cand_bg {
        return None;
    }

    let fg_b = best_fg.to_le_bytes();
    let spans = [
        fg_b[0] as i32 - bg_b[0] as i32,
        fg_b[1] as i32 - bg_b[1] as i32,
        fg_b[2] as i32 - bg_b[2] as i32,
    ];
    let mut dom_ch = 0usize;
    if spans[1].abs() > spans[dom_ch].abs() {
        dom_ch = 1;
    }
    if spans[2].abs() > spans[dom_ch].abs() {
        dom_ch = 2;
    }
    let dom_span = spans[dom_ch];
    if dom_span.abs() < 8 {
        return None;
    }
    let dom_bg = bg_b[dom_ch] as i32;
    let abs_span = dom_span.abs();
    let sign_span = dom_span.signum();

    let lut = eval_text_ramp_lut(cand_bg, best_fg);
    let row_packed_bytes = (tw as usize).div_ceil(2);
    let mut packed_xor = [0u8; 64 * 32];
    let mut prev_packed = [0u8; 32];
    let mut cur_packed = [0u8; 32];
    let mut indices = [0u8; 4096];
    let mut tile_max_err = 0u8;
    let mut flat_errors = 0;

    for py in 0..(th as usize) {
        cur_packed[..row_packed_bytes].fill(0);
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        for px in 0..(tw as usize) {
            let p = row_off + px * 4;
            let b = cur_bgra[p];
            let g = cur_bgra[p + 1];
            let r = cur_bgra[p + 2];
            let cur = u32::from_le_bytes([b, g, r, 255]);
            let t = if cur == cand_bg {
                0u8
            } else if cur == best_fg {
                15u8
            } else {
                let delta = (cur_bgra[p + dom_ch] as i32 - dom_bg) * sign_span;
                let t_est = ((delta * 15 + (abs_span >> 1)) / abs_span).clamp(0, 15) as usize;
                let lo = t_est.saturating_sub(1);
                let hi = (t_est + 1).min(15);
                let mut best_t = t_est as u8;
                let mut best_l1 = u32::MAX;
                let mut best_merr = u8::MAX;
                for (ti, &lut_c) in lut.iter().enumerate().take(hi + 1).skip(lo) {
                    let lc = lut_c.to_le_bytes();
                    let eb = b.abs_diff(lc[0]);
                    let eg = g.abs_diff(lc[1]);
                    let er = r.abs_diff(lc[2]);
                    let l1 = eb as u32 + eg as u32 + er as u32;
                    if l1 < best_l1 {
                        best_l1 = l1;
                        best_merr = eb.max(eg).max(er);
                        best_t = ti as u8;
                    }
                }
                if best_merr > 8 {
                    return None;
                }
                tile_max_err = tile_max_err.max(best_merr);
                let same_as = |q: usize| cur_bgra[q..q + 3] == cur_bgra[p..p + 3];
                if best_merr > 0 && px > 0 && py > 0 && same_as(p - 4) && same_as(p - stride) {
                    flat_errors += 1;
                    if flat_errors > MAX_FLAT_ERRORS {
                        return None;
                    }
                }
                best_t
            };
            indices[py * 64 + px] = t;
            cur_packed[px >> 1] |= t << ((px & 1) * 4);
        }
        let dst_row = py * row_packed_bytes;
        for b_idx in 0..row_packed_bytes {
            packed_xor[dst_row + b_idx] = cur_packed[b_idx] ^ prev_packed[b_idx];
            prev_packed[b_idx] = cur_packed[b_idx];
        }
    }

    let bg_hit = row_cache.find(cand_bg);
    let fg_hit = row_cache.find(best_fg);
    let endpoint_hdr =
        (if bg_hit.is_some() { 0x01 } else { 0 }) | (if fg_hit.is_some() { 0x02 } else { 0 });
    out.push(MODE_TEXT_RAMP);
    out.push(endpoint_hdr);
    if let Some(ci) = bg_hit {
        out.push(ci);
    } else {
        out.extend_from_slice(&bg_b[..3]);
    }
    if let Some(ci) = fg_hit {
        out.push(ci);
    } else {
        out.extend_from_slice(&fg_b[..3]);
    }
    out.extend_from_slice(&packed_xor[..(th as usize) * row_packed_bytes]);

    row_cache.insert(best_fg);
    row_cache.insert(cand_bg);
    Some((tile_max_err > 0, lut, indices))
}

/// Encode a screen-content or lossless tile (`MODE_INTRABC` whole -> `MODE_PALETTE` ->
/// `MODE_INTRABC` 8x8 / `MODE_TEXT_RAMP` -> `XOR/RAW`).
/// Returns `true` iff `MODE_TEXT_RAMP` was chosen with non-zero (`<= 8`) AA quantization error
/// so the caller marks the tile for idle lossless cleanup.
pub(super) fn write_scc_or_lossless_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    is_scc: bool,
    force_raw: bool,
    allow_ramp: bool,
    row_cache: &mut RowColorCache,
    intrabc: Option<(&mut IntraBcHashTable, u32)>,
    out: &mut Vec<u8>,
) -> bool {
    if is_scc {
        if let Some((ref ibc, y_offset)) = intrabc {
            if try_write_whole_tile_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, y_offset, ibc, out,
            ) {
                return false;
            }
        }
    }
    if try_write_palette_tile(
        Some(ref_bgra),
        cur_bgra,
        fb_w,
        x0,
        y0,
        tw,
        th,
        is_opaque,
        row_cache,
        out,
    ) {
        if is_scc {
            if let Some((ibc, _)) = intrabc {
                ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
            }
        }
        return false;
    }

    let ibc_plan = if is_scc && tw >= 8 && th >= 8 {
        intrabc.as_ref().map(|&(ref ibc, y_offset)| {
            plan_subblock_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, y_offset, ibc,
            )
        })
    } else {
        None
    };

    if let Some(ref plan) = ibc_plan {
        let unmatched_non_solid = plan.non_solid_subs.saturating_sub(plan.matched_count);
        if plan.matched_count >= 2 && (!allow_ramp || !is_opaque || unmatched_non_solid <= 3) {
            emit_subblock_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, plan, out,
            );
            if let Some((ibc, _)) = intrabc {
                ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
            }
            return false;
        }
    }

    if allow_ramp && is_opaque {
        if let Some((has_err, lut, indices)) =
            try_write_text_ramp_core(cur_bgra, fb_w, x0, y0, tw, th, row_cache, out)
        {
            let stride = fb_w as usize * 4;
            for py in 0..(th as usize) {
                let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                for px in 0..(tw as usize) {
                    let p = row_off + px * 4;
                    let c = lut[indices[py * 64 + px] as usize].to_le_bytes();
                    ref_bgra[p..p + 4].copy_from_slice(&c);
                }
            }
            if is_scc {
                if let Some((ibc, _)) = intrabc {
                    ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
                }
            }
            return has_err;
        }
    }

    if let Some(ref plan) = ibc_plan {
        if plan.matched_count >= 2 || plan.bg_count >= 16 {
            emit_subblock_intrabc(
                ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, is_opaque, plan, out,
            );
            if let Some((ibc, _)) = intrabc {
                ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
            }
            return false;
        }
    }

    write_lossless_tile(ref_bgra, cur_bgra, fb_w, x0, y0, tw, th, force_raw, out);
    if is_scc {
        if let Some((ibc, _)) = intrabc {
            ibc.insert_tile(ref_bgra, fb_w, x0, y0, tw, th);
        }
    }
    false
}
