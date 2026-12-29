//! Blocks that repeat earlier pixels of the same packet.

use crate::smart_tile::encode::motion::tile_equals_shifted;
use crate::smart_tile::format::{MODE_FLAG_ALPHA, MODE_INTRABC};

const IBC_KX: u64 = 0x517C_C1B7_2722_0A95;

const IBC_KX8: u64 = IBC_KX.wrapping_pow(8);

const IBC_KY: u64 = 0xBF58_476D_1CE4_E5B9;

const IBC_KY8: u64 = IBC_KY.wrapping_pow(8);

const IBC_SETS: usize = 2048;

#[derive(Clone, Copy, Default)]
struct IntraBcEntry {
    tag: u32,
    src_x: u16,
    src_local_y: u16,
}

/// 2-way set-associative L1-resident (`32 KiB`) hash table of non-solid 8x8 blocks in the
/// current horizontal band (`Way 0` retains first occurrence; `Way 1` holds MRU occurrence).
pub(crate) struct IntraBcHashTable {
    sets: [[IntraBcEntry; 2]; IBC_SETS],
}

impl IntraBcHashTable {
    pub(crate) fn new() -> Self {
        Self {
            sets: [[IntraBcEntry::default(); 2]; IBC_SETS],
        }
    }

    #[inline]
    fn split_hash(h: u64) -> (usize, u32) {
        let idx = (h as usize) & (IBC_SETS - 1);
        let tag = ((h >> 16) as u32) | 1; // bit 0 = 1 reserves 0 for empty slot
        (idx, tag)
    }

    #[inline]
    fn insert(&mut self, h: u64, src_x: u16, src_local_y: u16) {
        let (idx, tag) = Self::split_hash(h);
        let set = &mut self.sets[idx];
        let entry = IntraBcEntry {
            tag,
            src_x,
            src_local_y,
        };
        if set[0].tag == 0 {
            set[0] = entry;
        } else if set[0].tag == tag && set[0].src_x == src_x && set[0].src_local_y == src_local_y {
            // Already present in pinned slot
        } else {
            set[1] = entry;
        }
    }

    #[inline]
    pub(crate) fn lookup(&self, h: u64) -> [Option<(u32, u32)>; 2] {
        let (idx, tag) = Self::split_hash(h);
        let set = &self.sets[idx];
        // Test MRU Way 1 first, then pinned first-occurrence Way 0.
        let w1 = (set[1].tag == tag).then_some((set[1].src_x as u32, set[1].src_local_y as u32));
        let w0 = (set[0].tag == tag).then_some((set[0].src_x as u32, set[0].src_local_y as u32));
        [w1, w0]
    }

    /// Index all non-solid 8x8 pixel windows of a reconstructed screen-content tile in `O(tw * th)`
    /// via a 2D Rabin-Karp rolling hash over `Z / 2^64 Z` (exact match to `hash_8x8_direct`).
    pub(crate) fn insert_tile(
        &mut self,
        ref_bgra: &[u8],
        fb_w: u32,
        x0: u32,
        local_y0: u32,
        tw: u32,
        th: u32,
    ) {
        let w = tw as usize;
        let h = th as usize;
        if w < 8 || h < 8 || (x0 + tw) > u16::MAX as u32 || (local_y0 + th) > u16::MAX as u32 {
            return;
        }
        let stride = fb_w as usize * 4;
        let nx = w - 7;
        let ny = h - 7;

        let mut px_grid = [[0u32; 64]; 64];
        let mut h_rows = [[0u64; 57]; 64];
        let mut h_solid = [[false; 57]; 64];

        for py in 0..h {
            let row_off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
            let mut ph_row = [0u64; 64];
            for px in 0..w {
                let p = row_off + px * 4;
                let c = u32::from_le_bytes([
                    ref_bgra[p],
                    ref_bgra[p + 1],
                    ref_bgra[p + 2],
                    ref_bgra[p + 3],
                ]);
                px_grid[py][px] = c;
                ph_row[px] = ibc_px_hash(c);
            }
            // Horizontal right-to-left identical-pixel run count for O(1) solid-strip test.
            let mut run = 1u8;
            if nx - 1 < w {
                // Check tail `w-7..w`
                for px in ((w - 7)..(w - 1)).rev() {
                    run = if px_grid[py][px] == px_grid[py][px + 1] {
                        run + 1
                    } else {
                        1
                    };
                }
            }
            for px in (0..nx).rev() {
                run = if px + 1 < w && px_grid[py][px] == px_grid[py][px + 1] {
                    run.saturating_add(1)
                } else {
                    1
                };
                h_solid[py][px] = run >= 8;
            }
            let mut acc = 0u64;
            for &ph in &ph_row[..8] {
                acc = acc.wrapping_mul(IBC_KX).wrapping_add(ph);
            }
            h_rows[py][0] = acc;
            for px in 1..nx {
                acc = acc
                    .wrapping_mul(IBC_KX)
                    .wrapping_add(ph_row[px + 7])
                    .wrapping_sub(ph_row[px - 1].wrapping_mul(IBC_KX8));
                h_rows[py][px] = acc;
            }
        }

        for px in 0..nx {
            let mut v_solid_run = 0u8;
            for py in 0..7 {
                if h_solid[py][px] && (py == 0 || px_grid[py][px] == px_grid[py - 1][px]) {
                    v_solid_run += 1;
                } else if h_solid[py][px] {
                    v_solid_run = 1;
                } else {
                    v_solid_run = 0;
                }
            }
            let mut acc2d = 0u64;
            for r in &h_rows[..8] {
                acc2d = acc2d.wrapping_mul(IBC_KY).wrapping_add(r[px]);
            }
            for py in 0..ny {
                let bot = py + 7;
                if h_solid[bot][px] && (bot == 0 || px_grid[bot][px] == px_grid[bot - 1][px]) {
                    v_solid_run = v_solid_run.saturating_add(1);
                } else if h_solid[bot][px] {
                    v_solid_run = 1;
                } else {
                    v_solid_run = 0;
                }
                if v_solid_run < 8 {
                    self.insert(
                        acc2d,
                        (x0 + px as u32) as u16,
                        (local_y0 + py as u32) as u16,
                    );
                }
                if py + 1 < ny {
                    acc2d = acc2d
                        .wrapping_mul(IBC_KY)
                        .wrapping_add(h_rows[py + 8][px])
                        .wrapping_sub(h_rows[py][px].wrapping_mul(IBC_KY8));
                }
            }
        }
    }
}

#[inline]
fn ibc_px_hash(c: u32) -> u64 {
    let v = (c as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    v ^ (v >> 32)
}

/// Compute `(is_solid, exact_2d_hash)` for a single 8x8 BGRA block at `(x, y)`.
#[inline]
pub(crate) fn hash_8x8_direct(
    bgra: &[u8],
    fb_w: u32,
    x: u32,
    y: u32,
    force_opaque_alpha: bool,
) -> (bool, u64) {
    let stride = fb_w as usize * 4;
    let p0 = (y as usize) * stride + (x as usize) * 4;
    let first = u32::from_le_bytes([
        bgra[p0],
        bgra[p0 + 1],
        bgra[p0 + 2],
        if force_opaque_alpha {
            255
        } else {
            bgra[p0 + 3]
        },
    ]);
    let mut all_same = true;
    let mut acc2d = 0u64;
    for dy in 0..8usize {
        let row_off = (y as usize + dy) * stride + (x as usize) * 4;
        let mut row_h = 0u64;
        for dx in 0..8usize {
            let p = row_off + dx * 4;
            let c = u32::from_le_bytes([
                bgra[p],
                bgra[p + 1],
                bgra[p + 2],
                if force_opaque_alpha { 255 } else { bgra[p + 3] },
            ]);
            if c != first {
                all_same = false;
            }
            row_h = row_h.wrapping_mul(IBC_KX).wrapping_add(ibc_px_hash(c));
        }
        acc2d = acc2d.wrapping_mul(IBC_KY).wrapping_add(row_h);
    }
    (all_same, acc2d)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn block_8x8_equals(
    src_bgra: &[u8],
    dst_bgra: &[u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    force_opaque_alpha: bool,
) -> bool {
    let stride = fb_w as usize * 4;
    for py in 0..8usize {
        let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_off = (dy as usize + py) * stride + (dx as usize) * 4;
        if !force_opaque_alpha {
            if src_bgra[s_off..s_off + 32] != dst_bgra[d_off..d_off + 32] {
                return false;
            }
        } else {
            for px in 0..8usize {
                let sp = s_off + px * 4;
                let dp = d_off + px * 4;
                if src_bgra[sp..sp + 3] != dst_bgra[dp..dp + 3] || src_bgra[sp + 3] != 255 {
                    return false;
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_write_whole_tile_intrabc(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    y_offset: u32,
    ibc: &IntraBcHashTable,
    out: &mut Vec<u8>,
) -> bool {
    if tw < 8 || th < 8 {
        return false;
    }
    let band_px_h = (ref_bgra.len() / (fb_w as usize * 4)) as u32;
    let sub_cols = (tw / 8) as usize;
    let sub_rows = (th / 8) as usize;

    // Anchor on the first non-solid 8x8 grid sub-block to probe candidate whole-tile copies in O(1).
    for by in 0..sub_rows {
        let off_y = (by as u32) * 8;
        for bx in 0..sub_cols {
            let off_x = (bx as u32) * 8;
            let (solid, h) =
                hash_8x8_direct(cur_bgra, fb_w, x0 + off_x, local_y0 + off_y, is_opaque);
            if solid {
                continue;
            }
            for cand in ibc.lookup(h).into_iter().flatten() {
                let (sx_b, sy_b) = cand;
                if sx_b < off_x || sy_b < off_y {
                    continue;
                }
                let cand_sx = sx_b - off_x;
                let cand_sy = sy_b - off_y;
                let global_sy = cand_sy + y_offset;
                if cand_sx + tw > fb_w
                    || cand_sy + th > band_px_h
                    || cand_sx > u16::MAX as u32
                    || global_sy > u16::MAX as u32
                {
                    continue;
                }
                // Enforce strict raster causality (also implies disjointness from `(x0, local_y0, tw, th)`),
                // ensuring every tile touched by `(cand_sx, cand_sy, tw, th)` has already been decoded.
                let causal = cand_sy + th <= local_y0
                    || (cand_sy + th <= local_y0 + th && cand_sx + tw <= x0);
                if !causal {
                    continue;
                }
                if tile_equals_shifted(
                    ref_bgra, cur_bgra, fb_w, cand_sx, cand_sy, x0, local_y0, tw, th,
                ) {
                    out.push(MODE_INTRABC | if is_opaque { 0 } else { MODE_FLAG_ALPHA });
                    out.push(0); // sub_hdr = 0 (whole-tile copy)
                    out.extend_from_slice(&(cand_sx as u16).to_le_bytes());
                    out.extend_from_slice(&(global_sy as u16).to_le_bytes());
                    let stride = fb_w as usize * 4;
                    let row_bytes = tw as usize * 4;
                    for py in 0..(th as usize) {
                        let off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
                        ref_bgra[off..off + row_bytes]
                            .copy_from_slice(&cur_bgra[off..off + row_bytes]);
                    }
                    return true;
                }
            }
            return false;
        }
    }
    false
}

pub(super) struct SubBlockIntraBcPlan {
    bg_mask: u64,
    bg_color: u32,
    copy_mask: u64,
    coords: [(u16, u16); 64],
    pub(super) matched_count: usize,
    pub(super) bg_count: usize,
    pub(super) non_solid_subs: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_subblock_intrabc(
    ref_bgra: &[u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    y_offset: u32,
    ibc: &IntraBcHashTable,
) -> SubBlockIntraBcPlan {
    let band_px_h = (ref_bgra.len() / (fb_w as usize * 4)) as u32;
    let stride = fb_w as usize * 4;
    let sub_cols = (tw as usize).div_ceil(8);
    let sub_rows = (th as usize).div_ceil(8);
    let mut plan = SubBlockIntraBcPlan {
        bg_mask: 0,
        bg_color: 0,
        copy_mask: 0,
        coords: [(0, 0); 64],
        matched_count: 0,
        bg_count: 0,
        non_solid_subs: 0,
    };

    let mut solid_sub_mask = 0u64;
    let mut solid_sub_colors = [0u32; 64];

    // Tiny 128-entry stack hash table for intra-tile matches from earlier sub-blocks `< sidx`.
    let mut intra_tags = [0u32; 128];
    let mut intra_pos = [(0u16, 0u16); 128];

    for by in 0..sub_rows {
        let dst_local_y = local_y0 + (by as u32) * 8;
        let bh = (local_y0 + th - dst_local_y).min(8);
        for bx in 0..sub_cols {
            let sidx = by * sub_cols + bx;
            let dst_x = x0 + (bx as u32) * 8;
            let bw = (x0 + tw - dst_x).min(8);
            if bw == 8 && bh == 8 {
                let (solid, h) = hash_8x8_direct(cur_bgra, fb_w, dst_x, dst_local_y, is_opaque);
                if solid {
                    let p0 = (dst_local_y as usize) * stride + (dst_x as usize) * 4;
                    solid_sub_mask |= 1u64 << sidx;
                    solid_sub_colors[sidx] = u32::from_le_bytes([
                        cur_bgra[p0],
                        cur_bgra[p0 + 1],
                        cur_bgra[p0 + 2],
                        if is_opaque { 255 } else { cur_bgra[p0 + 3] },
                    ]);
                } else {
                    plan.non_solid_subs += 1;
                    let mut hit: Option<(u16, u16)> = None;

                    // 1. Search external causal tiles in `ibc`.
                    for (cand_sx, cand_sy) in ibc.lookup(h).into_iter().flatten() {
                        let global_sy = cand_sy + y_offset;
                        if cand_sx + 8 > fb_w
                            || cand_sy + 8 > band_px_h
                            || cand_sx > u16::MAX as u32
                            || global_sy > u16::MAX as u32
                        {
                            continue;
                        }
                        let disjoint = cand_sx + 8 <= x0
                            || x0 + tw <= cand_sx
                            || cand_sy + 8 <= local_y0
                            || local_y0 + th <= cand_sy;
                        if disjoint
                            && block_8x8_equals(
                                ref_bgra,
                                cur_bgra,
                                fb_w,
                                cand_sx,
                                cand_sy,
                                dst_x,
                                dst_local_y,
                                is_opaque,
                            )
                        {
                            hit = Some((cand_sx as u16, global_sy as u16));
                            break;
                        }
                    }

                    // 2. Search already-completed intra-tile sub-blocks `< sidx`.
                    if hit.is_none() {
                        let i_slot = (h as usize) & 127;
                        let i_tag = ((h >> 16) as u32) | 1;
                        if intra_tags[i_slot] == i_tag {
                            let (isx, isy) =
                                (intra_pos[i_slot].0 as u32, intra_pos[i_slot].1 as u32);
                            let global_sy = isy + y_offset;
                            let causal_in_tile = isx >= x0
                                && isx + 8 <= x0 + tw
                                && isy >= local_y0
                                && isy + 8 <= local_y0 + th
                                && (isy + 8 <= dst_local_y
                                    || (isy + 8 <= dst_local_y + 8 && isx + 8 <= dst_x));
                            if causal_in_tile
                                && isx <= u16::MAX as u32
                                && global_sy <= u16::MAX as u32
                                && block_8x8_equals(
                                    cur_bgra,
                                    cur_bgra,
                                    fb_w,
                                    isx,
                                    isy,
                                    dst_x,
                                    dst_local_y,
                                    is_opaque,
                                )
                            {
                                hit = Some((isx as u16, global_sy as u16));
                            }
                        }
                    }

                    if let Some(coord) = hit {
                        plan.copy_mask |= 1u64 << sidx;
                        plan.coords[plan.matched_count] = coord;
                        plan.matched_count += 1;
                    } else if dst_x <= u16::MAX as u32 && dst_local_y <= u16::MAX as u32 {
                        let i_slot = (h as usize) & 127;
                        intra_tags[i_slot] = ((h >> 16) as u32) | 1;
                        intra_pos[i_slot] = (dst_x as u16, dst_local_y as u16);
                    }
                }
            }
        }
    }

    // Identify dominant solid 8x8 background color so solid background sub-blocks cost 0 literal bytes.
    if solid_sub_mask != 0 {
        let mut uniq_c = [0u32; 64];
        let mut uniq_n = [0u8; 64];
        let mut n_u = 0usize;
        let num_subs = sub_cols * sub_rows;
        for (sidx, &c) in solid_sub_colors.iter().enumerate().take(num_subs) {
            if (solid_sub_mask & (1u64 << sidx)) != 0 {
                let mut found = None;
                for (i, &uc) in uniq_c.iter().enumerate().take(n_u) {
                    if uc == c {
                        found = Some(i);
                        break;
                    }
                }
                if let Some(i) = found {
                    uniq_n[i] += 1;
                } else {
                    uniq_c[n_u] = c;
                    uniq_n[n_u] = 1;
                    n_u += 1;
                }
            }
        }
        let mut best_i = 0usize;
        for i in 1..n_u {
            if uniq_n[i] > uniq_n[best_i] {
                best_i = i;
            }
        }
        let dom_bg = uniq_c[best_i];
        plan.bg_color = dom_bg;
        for (sidx, &c) in solid_sub_colors.iter().enumerate().take(num_subs) {
            if (solid_sub_mask & (1u64 << sidx)) != 0 && c == dom_bg {
                plan.bg_mask |= 1u64 << sidx;
                plan.bg_count += 1;
            }
        }
    }
    plan
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_subblock_intrabc(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    is_opaque: bool,
    plan: &SubBlockIntraBcPlan,
    out: &mut Vec<u8>,
) {
    let stride = fb_w as usize * 4;
    let sub_cols = (tw as usize).div_ceil(8);
    let sub_rows = (th as usize).div_ceil(8);
    let ch_bytes = if is_opaque { 3usize } else { 4usize };

    out.push(MODE_INTRABC | if is_opaque { 0 } else { MODE_FLAG_ALPHA });
    out.push(1); // sub_hdr = 1 (bg_mask + optional bg_color + copy_mask + coords + literals)
    out.extend_from_slice(&plan.bg_mask.to_le_bytes());
    if plan.bg_mask != 0 {
        let b = plan.bg_color.to_le_bytes();
        if is_opaque {
            out.extend_from_slice(&b[..3]);
        } else {
            out.extend_from_slice(&b);
        }
    }
    out.extend_from_slice(&plan.copy_mask.to_le_bytes());
    for &(sx, sy) in &plan.coords[..plan.matched_count] {
        out.extend_from_slice(&sx.to_le_bytes());
        out.extend_from_slice(&sy.to_le_bytes());
    }
    let skip_mask = plan.bg_mask | plan.copy_mask;
    for by in 0..sub_rows {
        let dst_local_y = local_y0 + (by as u32) * 8;
        let bh = (local_y0 + th - dst_local_y).min(8) as usize;
        for bx in 0..sub_cols {
            let sidx = by * sub_cols + bx;
            if (skip_mask & (1u64 << sidx)) != 0 {
                continue;
            }
            let dst_x = x0 + (bx as u32) * 8;
            let bw = (x0 + tw - dst_x).min(8) as usize;
            for py in 0..bh {
                let row_off = (dst_local_y as usize + py) * stride + (dst_x as usize) * 4;
                if is_opaque {
                    for px in 0..bw {
                        let p = row_off + px * 4;
                        out.extend_from_slice(&cur_bgra[p..p + 3]);
                    }
                } else {
                    out.extend_from_slice(&cur_bgra[row_off..row_off + bw * ch_bytes]);
                }
            }
        }
    }

    let row_bytes = tw as usize * 4;
    for py in 0..(th as usize) {
        let off = (local_y0 as usize + py) * stride + (x0 as usize) * 4;
        ref_bgra[off..off + row_bytes].copy_from_slice(&cur_bgra[off..off + row_bytes]);
    }
}
