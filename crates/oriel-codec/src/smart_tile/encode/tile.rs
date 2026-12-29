//! Coding tiles on the CPU: choosing a mode for each and writing it.

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::color::{
    bgra_tile_to_alpha, bgra_tile_to_alpha_half, bgra_tile_to_alpha_hpel,
    bgra_tile_to_alpha_quarter, bgra_tile_to_ycbcr420, bgra_tile_to_ycbcr420_half,
    bgra_tile_to_ycbcr420_hpel, bgra_tile_to_ycbcr420_quad_mvs, bgra_tile_to_ycbcr420_quarter,
    bgra_tile_to_ycbcr444_hpel, ycbcr420_cfl_to_bgra_tile, ycbcr420_half_to_bgra_tile,
    ycbcr420_quarter_to_bgra_tile, ycbcr420_to_bgra_tile, ycbcr420_to_bgra_tile_masked,
    ycbcr444_to_bgra_tile,
};
use crate::smart_tile::encode::choose::{
    classify_luma_tx_64, compute_dirty_16x16_mask, compute_tile_aq_delta_q, fit_cfl_alphas_cpu,
    should_use_inter_tile, should_use_inter_tile_half, should_use_inter_tile_quarter,
    tile_has_strong_motion, try_select_planar_intra_pred,
};
use crate::smart_tile::encode::intrabc::IntraBcHashTable;
use crate::smart_tile::encode::motion::{
    search_local_mv_2d, tile_bgra_sad, tile_equals_shifted, tile_near_matches_shifted,
    try_find_quad_mvs_32x32,
};
use crate::smart_tile::encode::plane::{
    encode_and_reconstruct_plane, encode_and_reconstruct_plane_adst,
    encode_and_reconstruct_plane_ext, encode_and_reconstruct_plane_masked,
    encode_and_reconstruct_plane_rect, encode_and_reconstruct_plane_tx16, encode_plane_packed,
};
use crate::smart_tile::encode::screen::{
    classify_cpu_tile, write_scc_or_lossless_tile, write_solid_tile, CPU_SCAN_OPAQUE, CPU_SCAN_SCC,
    CPU_SCAN_SOLID,
};
use crate::smart_tile::encode::spectral::{
    encode_intra_plane_spectral_pass1, encode_plane_packed_spectral_base, packed_blocks_have_hf,
    EncoderSpectralTile,
};
use crate::smart_tile::encode::track::{TileFidelity, TileTrack, MOTION_STREAK_THRESHOLD};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER,
    MODE_DCT_INTRA, MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER,
    MODE_DCT_SCC_INTRA, MODE_FLAG_ALPHA, MODE_FLAG_LOCAL_MV, MODE_FLAG_MV, MODE_FLAG_SPECTRAL_BASE,
    MODE_FLAG_SUBBLOCK_MASK, MODE_MV_SKIP, PLANE_MODE_TX16, PLANE_MODE_TX16X8, PLANE_MODE_TX8X16,
    SUBTILE_MV_SENTINEL, TILE_SIZE,
};
use crate::smart_tile::pixels::{copy_tile_from_prev, fill_bgra_tile_u32};
use crate::smart_tile::predict::fill_planar_pred_64;
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};

/// Reusable plane buffers for `write_subblock_masked_dct_inter_tile` so border tiles
/// avoid zero-initializing 192 KiB on the stack per tile.
#[cfg(feature = "gpu-encoder")]
pub(super) struct SubblockDctScratch {
    pub(super) cur_y: [i32; 64 * 64],
    pub(super) cur_cb: [i32; 32 * 32],
    pub(super) cur_cr: [i32; 32 * 32],
    pub(super) cur_a: [i32; 64 * 64],
    pub(super) ref_y: [i32; 64 * 64],
    pub(super) ref_cb: [i32; 32 * 32],
    pub(super) ref_cr: [i32; 32 * 32],
    pub(super) ref_a: [i32; 64 * 64],
    pub(super) recon_y: [i32; 64 * 64],
    pub(super) recon_cb: [i32; 32 * 32],
    pub(super) recon_cr: [i32; 32 * 32],
    pub(super) recon_a: [i32; 64 * 64],
}

#[cfg(feature = "gpu-encoder")]
impl SubblockDctScratch {
    pub(super) fn new() -> Self {
        Self {
            cur_y: [0; 64 * 64],
            cur_cb: [0; 32 * 32],
            cur_cr: [0; 32 * 32],
            cur_a: [0; 64 * 64],
            ref_y: [0; 64 * 64],
            ref_cb: [0; 32 * 32],
            ref_cr: [0; 32 * 32],
            ref_a: [0; 64 * 64],
            recon_y: [0; 64 * 64],
            recon_cb: [0; 32 * 32],
            recon_cr: [0; 32 * 32],
            recon_a: [0; 64 * 64],
        }
    }
}

/// Encodes a partial video-border tile using `MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK`,
/// updating `ref_bgra` only inside active `16x16` quadrants so adjacent static UI stays bit-exact.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_subblock_masked_dct_inter_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    local_y0: u32,
    tw: u32,
    th: u32,
    has_alpha: bool,
    dirty_mask: u16,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    cur_y: &mut [i32; 64 * 64],
    cur_cb: &mut [i32; 32 * 32],
    cur_cr: &mut [i32; 32 * 32],
    cur_a: &mut [i32; 64 * 64],
    ref_y: &mut [i32; 64 * 64],
    ref_cb: &mut [i32; 32 * 32],
    ref_cr: &mut [i32; 32 * 32],
    ref_a: &mut [i32; 64 * 64],
    recon_y: &mut [i32; 64 * 64],
    recon_cb: &mut [i32; 32 * 32],
    recon_cr: &mut [i32; 32 * 32],
    recon_a: &mut [i32; 64 * 64],
    out: &mut Vec<u8>,
) {
    let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
    out.push(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK | alpha_flag);
    out.extend_from_slice(&dirty_mask.to_le_bytes());

    bgra_tile_to_ycbcr420(cur_bgra, fb_w, x0, local_y0, tw, th, cur_y, cur_cb, cur_cr);
    bgra_tile_to_ycbcr420(ref_bgra, fb_w, x0, local_y0, tw, th, ref_y, ref_cb, ref_cr);
    if has_alpha {
        bgra_tile_to_alpha(cur_bgra, fb_w, x0, local_y0, tw, th, cur_a);
        bgra_tile_to_alpha(ref_bgra, fb_w, x0, local_y0, tw, th, ref_a);
    }

    let luma_bx = (tw as usize).div_ceil(8);
    let luma_by = (th as usize).div_ceil(8);
    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
    let sb_cols = (tw as usize).div_ceil(16);

    encode_and_reconstruct_plane_masked(
        cur_y, ref_y, recon_y, 64, luma_bx, luma_by, sb_cols, false, dirty_mask, luma_q, out,
    );
    encode_and_reconstruct_plane_masked(
        cur_cb, ref_cb, recon_cb, 32, chroma_bx, chroma_by, sb_cols, true, dirty_mask, chroma_q,
        out,
    );
    encode_and_reconstruct_plane_masked(
        cur_cr, ref_cr, recon_cr, 32, chroma_bx, chroma_by, sb_cols, true, dirty_mask, chroma_q,
        out,
    );
    if has_alpha {
        encode_and_reconstruct_plane_masked(
            cur_a, ref_a, recon_a, 64, luma_bx, luma_by, sb_cols, false, dirty_mask, luma_q, out,
        );
    }
    ycbcr420_to_bgra_tile_masked(
        recon_y,
        recon_cb,
        recon_cr,
        if has_alpha { Some(recon_a) } else { None },
        ref_bgra,
        fb_w,
        x0,
        local_y0,
        tw,
        th,
        dirty_mask,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_tile_batch(
    ref_bgra: &mut [u8],
    prev_ref_full: Option<&[u8]>,
    prev_src_chunk: Option<&[u8]>,
    cur_bgra: &[u8],
    tiles: &mut [TileTrack],
    fb_w: u32,
    fb_h: u32,
    y_offset: u32,
    tidx_offset: usize,
    items: &[(usize, usize, u32, u32, u32, u32, usize)],
    is_keyframe: bool,
    lossy_keyframe: bool,
    resizing: bool,
    quality: u8,
    massive_motion: bool,
    allow_spectral: bool,
    allow_aq: bool,
    allow_var_tx: bool,
    allow_inter_var_tx: bool,
    allow_chroma_444: bool,
    prefer_half_res: bool,
    prefer_quarter_res: bool,
    allow_single_frame_scaled: bool,
    frame_mv: Option<(i16, i16)>,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    row_cache: &mut RowColorCache,
    mut intrabc: Option<&mut IntraBcHashTable>,
    out: &mut Vec<u8>,
    used_lossy: &mut bool,
    used_local_mv: &mut bool,
    spectral_out: &mut Vec<(usize, EncoderSpectralTile)>,
    cache_out: &mut Vec<(u32, u32)>,
) {
    let mut cur_y = [0i32; 64 * 64];
    let mut cur_cb = [0i32; 32 * 32];
    let mut cur_cr = [0i32; 32 * 32];
    let mut cur_a = [0i32; 64 * 64];
    let mut ref_y = [0i32; 64 * 64];
    let mut ref_cb = [0i32; 32 * 32];
    let mut ref_cr = [0i32; 32 * 32];
    let mut ref_a = [0i32; 64 * 64];
    let mut recon_y = [0i32; 64 * 64];
    let mut recon_cb = [0i32; 32 * 32];
    let mut recon_cr = [0i32; 32 * 32];
    let mut recon_a = [0i32; 64 * 64];

    let mut cur_hy = [0i32; 32 * 32];
    let mut cur_hcb = [0i32; 16 * 16];
    let mut cur_hcr = [0i32; 16 * 16];
    let mut cur_ha = [0i32; 32 * 32];
    let mut ref_hy = [0i32; 32 * 32];
    let mut ref_hcb = [0i32; 16 * 16];
    let mut ref_hcr = [0i32; 16 * 16];
    let mut ref_ha = [0i32; 32 * 32];
    let mut recon_hy = [0i32; 32 * 32];
    let mut recon_hcb = [0i32; 16 * 16];
    let mut recon_hcr = [0i32; 16 * 16];
    let mut recon_ha = [0i32; 32 * 32];

    let mut cur_qy = [0i32; 16 * 16];
    let mut cur_qcb = [0i32; 8 * 8];
    let mut cur_qcr = [0i32; 8 * 8];
    let mut cur_qa = [0i32; 16 * 16];
    let mut ref_qy = [0i32; 16 * 16];
    let mut ref_qcb = [0i32; 8 * 8];
    let mut ref_qcr = [0i32; 8 * 8];
    let mut ref_qa = [0i32; 16 * 16];
    let mut recon_qy = [0i32; 16 * 16];
    let mut recon_qcb = [0i32; 8 * 8];
    let mut recon_qcr = [0i32; 8 * 8];
    let mut recon_qa = [0i32; 16 * 16];

    let mut last_local_mv: (i8, i8) = (0, 0);

    for &(tx, ty, x0, y0, tw, th, tidx) in items {
        row_cache.advance_tile(tx as u32, ty as u32);
        let local_y0 = y0 - y_offset;
        let local_tidx = tidx - tidx_offset;
        out.extend_from_slice(&(tx as u16).to_le_bytes());
        out.extend_from_slice(&(ty as u16).to_le_bytes());

        let mv_src: Option<(u32, u32)> = match (prev_ref_full, frame_mv) {
            (Some(_), Some((dx, dy))) => {
                let sx = x0 as i32 - dx as i32;
                let sy = y0 as i32 - dy as i32;
                if sx >= 0 && sy >= 0 && (sx as u32) + tw <= fb_w && (sy as u32) + th <= fb_h {
                    Some((sx as u32, sy as u32))
                } else {
                    None
                }
            }
            _ => None,
        };

        // Fast exact or subpixel-AA near-match per-tile Motion Skip: 0 pixel bytes, preserves
        // razor-sharp text across smooth scrolling; near-skips refine bit-exact on idle.
        if let (Some(prev_full), Some((sx, sy))) = (prev_ref_full, mv_src) {
            if tile_equals_shifted(prev_full, cur_bgra, fb_w, sx, sy, x0, local_y0, tw, th) {
                out.push(MODE_MV_SKIP);
                copy_tile_from_prev(prev_full, ref_bgra, fb_w, sx, sy, x0, local_y0, tw, th);
                tiles[local_tidx].fidelity = TileFidelity::Lossless;
                continue;
            }
            if !is_keyframe
                && tile_near_matches_shifted(
                    prev_full, cur_bgra, fb_w, sx, sy, x0, y0, local_y0, tw, th,
                )
            {
                out.push(MODE_MV_SKIP);
                copy_tile_from_prev(prev_full, ref_bgra, fb_w, sx, sy, x0, local_y0, tw, th);
                tiles[local_tidx].fidelity = TileFidelity::TextRamp;
                *used_lossy = true;
                continue;
            }
        }

        let (scan_flags, solid_px) = classify_cpu_tile(cur_bgra, fb_w, x0, local_y0, tw, th);
        let is_solid = (scan_flags & CPU_SCAN_SOLID) != 0;
        let is_scc_raw = (scan_flags & CPU_SCAN_SCC) != 0;
        let inside_video_interior = frame_mv.is_none() && tiles[local_tidx].motion_streak >= 4 && {
            let cols = fb_w.div_ceil(TILE_SIZE) as usize;
            let mut n = 0u8;
            if tx > 0 && local_tidx > 0 && tiles[local_tidx - 1].motion_streak >= 4 {
                n += 1;
            }
            if tx + 1 < cols
                && local_tidx + 1 < tiles.len()
                && tiles[local_tidx + 1].motion_streak >= 4
            {
                n += 1;
            }
            if local_tidx >= cols && tiles[local_tidx - cols].motion_streak >= 4 {
                n += 1;
            }
            if local_tidx + cols < tiles.len() && tiles[local_tidx + cols].motion_streak >= 4 {
                n += 1;
            }
            n >= 2
        };
        let is_scc = is_scc_raw && !inside_video_interior;
        let is_opaque = (scan_flags & CPU_SCAN_OPAQUE) != 0;

        if is_solid {
            write_solid_tile(solid_px, is_opaque, row_cache, out);
            fill_bgra_tile_u32(ref_bgra, fb_w, x0, local_y0, tw, th, solid_px);
            tiles[local_tidx].fidelity = TileFidelity::Lossless;
            continue;
        }

        let scc_exempt_lossy = is_scc
            && !lossy_keyframe
            && !resizing
            && quality > 28
            && (items.len() <= 64 || frame_mv.is_some())
            && (tiles[local_tidx].motion_streak < MOTION_STREAK_THRESHOLD || frame_mv.is_some());
        let is_strong_tile = is_keyframe
            || tiles[local_tidx].is_dct()
            || tile_has_strong_motion(ref_bgra, cur_bgra, fb_w, x0, local_y0, tw, th);
        let wants_lossy = !scc_exempt_lossy
            && if is_keyframe {
                lossy_keyframe
            } else {
                tiles[local_tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                    || (massive_motion && is_strong_tile)
            };
        let has_alpha = wants_lossy && !is_opaque;
        let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };

        // Video-border partial tiles: if only a proper subset of 16x16 quadrants changed,
        // update only those active quadrants at Full-Res so adjacent static UI stays 100% lossless.
        if !is_keyframe && wants_lossy {
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            let cmp_base: &[u8] = if tiles[local_tidx].is_lossy() {
                prev_src_chunk.unwrap_or(&*ref_bgra)
            } else {
                &*ref_bgra
            };
            let dirty_mask =
                compute_dirty_16x16_mask(cmp_base, cur_bgra, fb_w, x0, local_y0, local_y0, tw, th);
            if dirty_mask != 0 && dirty_mask != all_sbs_mask {
                let prev_was_scaled = matches!(
                    tiles[local_tidx].fidelity,
                    TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
                );
                let eff_mask = if prev_was_scaled {
                    all_sbs_mask
                } else {
                    dirty_mask
                };
                *used_lossy = true;
                write_subblock_masked_dct_inter_tile(
                    ref_bgra,
                    cur_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                    has_alpha,
                    eff_mask,
                    luma_q,
                    chroma_q,
                    &mut cur_y,
                    &mut cur_cb,
                    &mut cur_cr,
                    &mut cur_a,
                    &mut ref_y,
                    &mut ref_cb,
                    &mut ref_cr,
                    &mut ref_a,
                    &mut recon_y,
                    &mut recon_cb,
                    &mut recon_cr,
                    &mut recon_a,
                    out,
                );
                tiles[local_tidx].fidelity = TileFidelity::FullDct {
                    q: quality,
                    scc: is_scc,
                };
                continue;
            }
        }

        // Pick the best temporal predictor:
        // 1. Frame scroll MV `(sx, sy)` if a scroll was detected, else
        // 2. Lightweight per-tile 2D diamond search + 1/2-pel refinement `(local_dx_hpel, local_dy_hpel)`.
        // `pred_x_hpel` and `pred_y_hpel` are in half-pixel units (`2 * sx + hx`, `2 * sy + hy`).
        let (pred_buf, pred_x_hpel, pred_y_hpel, mv_flag, local_mv): (
            &[u8],
            u32,
            u32,
            u8,
            Option<(i8, i8)>,
        ) = if wants_lossy {
            if let (Some(prev_full), Some((sx, sy))) = (prev_ref_full, mv_src) {
                let mv_sad = tile_bgra_sad(prev_full, cur_bgra, fb_w, sx, sy, x0, local_y0, tw, th);
                let zero_sad =
                    tile_bgra_sad(ref_bgra, cur_bgra, fb_w, x0, local_y0, x0, local_y0, tw, th);
                if mv_sad < zero_sad {
                    (prev_full, sx * 2, sy * 2, MODE_FLAG_MV, None)
                } else {
                    (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
                }
            } else if let Some(prev_full) = prev_ref_full {
                if let Some((ldx_h, ldy_h, sx_h, sy_h)) = search_local_mv_2d(
                    prev_full,
                    cur_bgra,
                    fb_w,
                    fb_h,
                    x0,
                    y0,
                    local_y0,
                    tw,
                    th,
                    last_local_mv,
                ) {
                    last_local_mv = (ldx_h, ldy_h);
                    (
                        prev_full,
                        sx_h,
                        sy_h,
                        MODE_FLAG_LOCAL_MV,
                        Some((ldx_h, ldy_h)),
                    )
                } else {
                    (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
                }
            } else {
                (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
            }
        } else {
            (ref_bgra, x0 * 2, local_y0 * 2, 0, None)
        };
        let pred_x = pred_x_hpel >> 1;
        let pred_y = pred_y_hpel >> 1;

        let in_video_cluster = tiles[local_tidx].motion_streak >= MOTION_STREAK_THRESHOLD && {
            let cols = fb_w.div_ceil(TILE_SIZE) as usize;
            let mut n = 0u8;
            if tx > 0
                && local_tidx > 0
                && tiles[local_tidx - 1].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            if tx + 1 < cols
                && local_tidx + 1 < tiles.len()
                && tiles[local_tidx + 1].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            if local_tidx >= cols
                && tiles[local_tidx - cols].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            if local_tidx + cols < tiles.len()
                && tiles[local_tidx + cols].motion_streak >= MOTION_STREAK_THRESHOLD
            {
                n += 1;
            }
            n >= 2
        };
        let tile_scaled_ok =
            lossy_keyframe || resizing || allow_single_frame_scaled || in_video_cluster;

        if wants_lossy && prefer_quarter_res && tile_scaled_ok {
            *used_lossy = true;
            bgra_tile_to_ycbcr420_quarter(
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                &mut cur_qy,
                &mut cur_qcb,
                &mut cur_qcr,
            );
            if !is_keyframe {
                bgra_tile_to_ycbcr420_quarter(
                    pred_buf,
                    fb_w,
                    pred_x,
                    pred_y,
                    tw,
                    th,
                    &mut ref_qy,
                    &mut ref_qcb,
                    &mut ref_qcr,
                );
            }
            if has_alpha {
                bgra_tile_to_alpha_quarter(cur_bgra, fb_w, x0, local_y0, tw, th, &mut cur_qa);
                if !is_keyframe {
                    bgra_tile_to_alpha_quarter(pred_buf, fb_w, pred_x, pred_y, tw, th, &mut ref_qa);
                }
            }

            let use_inter = !is_keyframe && should_use_inter_tile_quarter(&cur_qy, &ref_qy);
            let qw = (tw as usize).div_ceil(4);
            let qh = (th as usize).div_ceil(4);
            let luma_bx = qw.div_ceil(8);
            let luma_by = qh.div_ceil(8);
            let chroma_bx = qw.div_ceil(2).div_ceil(8);
            let chroma_by = qh.div_ceil(2).div_ceil(8);

            if use_inter {
                out.push(MODE_DCT_QUARTER_INTER | alpha_flag | mv_flag);
                if let Some((ldx, ldy)) = local_mv {
                    out.push(ldx as u8);
                    out.push(ldy as u8);
                    *used_local_mv = true;
                }
                encode_and_reconstruct_plane(
                    &cur_qy,
                    Some(&ref_qy),
                    &mut recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcb,
                    Some(&ref_qcb),
                    &mut recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcr,
                    Some(&ref_qcr),
                    &mut recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_qa,
                        Some(&ref_qa),
                        &mut recon_qa,
                        16,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            } else {
                out.push(MODE_DCT_QUARTER_INTRA | alpha_flag);
                encode_and_reconstruct_plane(
                    &cur_qy,
                    None,
                    &mut recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcb,
                    None,
                    &mut recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_qcr,
                    None,
                    &mut recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_qa,
                        None,
                        &mut recon_qa,
                        16,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            }

            ycbcr420_quarter_to_bgra_tile(
                &recon_qy,
                &recon_qcb,
                &recon_qcr,
                if has_alpha { Some(&recon_qa) } else { None },
                ref_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
            );
            tiles[local_tidx].fidelity = TileFidelity::QuarterDct { scc: is_scc };
        } else if wants_lossy && prefer_half_res && !is_scc && tile_scaled_ok {
            *used_lossy = true;
            bgra_tile_to_ycbcr420_half(
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                &mut cur_hy,
                &mut cur_hcb,
                &mut cur_hcr,
            );
            if !is_keyframe {
                bgra_tile_to_ycbcr420_half(
                    pred_buf,
                    fb_w,
                    pred_x,
                    pred_y,
                    tw,
                    th,
                    &mut ref_hy,
                    &mut ref_hcb,
                    &mut ref_hcr,
                );
            }
            if has_alpha {
                bgra_tile_to_alpha_half(cur_bgra, fb_w, x0, local_y0, tw, th, &mut cur_ha);
                if !is_keyframe {
                    bgra_tile_to_alpha_half(pred_buf, fb_w, pred_x, pred_y, tw, th, &mut ref_ha);
                }
            }

            let use_inter = !is_keyframe && should_use_inter_tile_half(&cur_hy, &ref_hy);
            let hw = (tw as usize).div_ceil(2);
            let hh = (th as usize).div_ceil(2);
            let luma_bx = hw.div_ceil(8);
            let luma_by = hh.div_ceil(8);
            let chroma_bx = hw.div_ceil(2).div_ceil(8);
            let chroma_by = hh.div_ceil(2).div_ceil(8);

            if use_inter {
                out.push(MODE_DCT_HALF_INTER | alpha_flag | mv_flag);
                if let Some((ldx, ldy)) = local_mv {
                    out.push(ldx as u8);
                    out.push(ldy as u8);
                    *used_local_mv = true;
                }
                encode_and_reconstruct_plane(
                    &cur_hy,
                    Some(&ref_hy),
                    &mut recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcb,
                    Some(&ref_hcb),
                    &mut recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcr,
                    Some(&ref_hcr),
                    &mut recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_ha,
                        Some(&ref_ha),
                        &mut recon_ha,
                        32,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            } else {
                out.push(MODE_DCT_HALF_INTRA | alpha_flag);
                encode_and_reconstruct_plane(
                    &cur_hy,
                    None,
                    &mut recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcb,
                    None,
                    &mut recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                encode_and_reconstruct_plane(
                    &cur_hcr,
                    None,
                    &mut recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane(
                        &cur_ha,
                        None,
                        &mut recon_ha,
                        32,
                        luma_bx,
                        luma_by,
                        luma_q,
                        out,
                    );
                }
            }

            ycbcr420_half_to_bgra_tile(
                &recon_hy,
                &recon_hcb,
                &recon_hcr,
                if has_alpha { Some(&recon_ha) } else { None },
                ref_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
            );
            tiles[local_tidx].fidelity = TileFidelity::HalfDct { scc: is_scc };
        } else if wants_lossy {
            debug_assert!(!(allow_aq && allow_chroma_444));
            *used_lossy = true;
            let luma_bx = (tw as usize).div_ceil(8);
            let luma_by = (th as usize).div_ceil(8);
            let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
            let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
            let apply_loop_filter = !is_scc;
            if has_alpha {
                bgra_tile_to_alpha(cur_bgra, fb_w, x0, local_y0, tw, th, &mut cur_a);
                if !is_keyframe {
                    bgra_tile_to_alpha_hpel(
                        pred_buf,
                        fb_w,
                        pred_x_hpel,
                        pred_y_hpel,
                        tw,
                        th,
                        &mut ref_a,
                    );
                }
            }

            if allow_chroma_444 && !is_scc {
                let mut cur_cb444 = [0i32; 64 * 64];
                let mut cur_cr444 = [0i32; 64 * 64];
                let mut ref_cb444 = [0i32; 64 * 64];
                let mut ref_cr444 = [0i32; 64 * 64];
                let mut recon_cb444 = [0i32; 64 * 64];
                let mut recon_cr444 = [0i32; 64 * 64];
                bgra_tile_to_ycbcr444_hpel(
                    cur_bgra,
                    fb_w,
                    x0 * 2,
                    local_y0 * 2,
                    tw,
                    th,
                    &mut cur_y,
                    &mut cur_cb444,
                    &mut cur_cr444,
                );
                if !is_keyframe {
                    bgra_tile_to_ycbcr444_hpel(
                        pred_buf,
                        fb_w,
                        pred_x_hpel,
                        pred_y_hpel,
                        tw,
                        th,
                        &mut ref_y,
                        &mut ref_cb444,
                        &mut ref_cr444,
                    );
                }
                let use_inter = !is_keyframe && should_use_inter_tile(&cur_y, &ref_y);
                if use_inter {
                    out.push(MODE_DCT_INTER | alpha_flag | mv_flag);
                    if let Some((ldx, ldy)) = local_mv {
                        out.push(ldx as u8);
                        out.push(ldy as u8);
                        *used_local_mv = true;
                    }
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        Some(&ref_y),
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        luma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cb444,
                        Some(&ref_cb444),
                        &mut recon_cb444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cr444,
                        Some(&ref_cr444),
                        &mut recon_cr444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    if has_alpha {
                        encode_and_reconstruct_plane_ext(
                            &cur_a,
                            Some(&ref_a),
                            &mut recon_a,
                            64,
                            luma_bx,
                            luma_by,
                            luma_q,
                            true,
                            out,
                        );
                    }
                } else {
                    out.push(MODE_DCT_INTRA | alpha_flag);
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        None,
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        luma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cb444,
                        None,
                        &mut recon_cb444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    encode_and_reconstruct_plane_ext(
                        &cur_cr444,
                        None,
                        &mut recon_cr444,
                        64,
                        luma_bx,
                        luma_by,
                        chroma_q,
                        true,
                        out,
                    );
                    if has_alpha {
                        encode_and_reconstruct_plane_ext(
                            &cur_a,
                            None,
                            &mut recon_a,
                            64,
                            luma_bx,
                            luma_by,
                            luma_q,
                            true,
                            out,
                        );
                    }
                }
                ycbcr444_to_bgra_tile(
                    &recon_y,
                    &recon_cb444,
                    &recon_cr444,
                    if has_alpha { Some(&recon_a) } else { None },
                    ref_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
                tiles[local_tidx].fidelity = TileFidelity::FullDct {
                    q: quality,
                    scc: false,
                };
                continue;
            }

            bgra_tile_to_ycbcr420(
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                &mut cur_y,
                &mut cur_cb,
                &mut cur_cr,
            );
            let mut quad_mvs: Option<[(i8, i8); 4]> = None;
            if !is_keyframe {
                if allow_inter_var_tx
                    && !is_scc
                    && !has_alpha
                    && tw == TILE_SIZE
                    && th == TILE_SIZE
                    && frame_mv.is_none()
                {
                    if let Some(prev_ref) = prev_ref_full {
                        if let Some(qm) = try_find_quad_mvs_32x32(
                            prev_ref,
                            cur_bgra,
                            fb_w,
                            fb_h,
                            x0,
                            y0,
                            local_y0,
                            local_mv.unwrap_or((0, 0)),
                        ) {
                            bgra_tile_to_ycbcr420_quad_mvs(
                                prev_ref,
                                fb_w,
                                x0,
                                y0,
                                qm,
                                &mut ref_y,
                                &mut ref_cb,
                                &mut ref_cr,
                            );
                            quad_mvs = Some(qm);
                        }
                    }
                }
                if quad_mvs.is_none() {
                    bgra_tile_to_ycbcr420_hpel(
                        pred_buf,
                        fb_w,
                        pred_x_hpel,
                        pred_y_hpel,
                        tw,
                        th,
                        &mut ref_y,
                        &mut ref_cb,
                        &mut ref_cr,
                    );
                }
            }

            let use_inter = !is_keyframe && should_use_inter_tile(&cur_y, &ref_y);
            let mut cfl_patch_pos: Option<usize> = None;
            let (aq_delta, tile_eff_q, aq_lq_buf, aq_cq_buf) = if allow_aq && !is_scc {
                let dq = compute_tile_aq_delta_q(&cur_y, quality);
                let eq = (quality as i32 + dq as i32).clamp(20, 95) as u8;
                if dq != 0 {
                    (
                        dq,
                        eq,
                        Some(build_quant_table(&BASE_LUMA_QUANT, eq)),
                        Some(build_quant_table(&BASE_CHROMA_QUANT, eq)),
                    )
                } else {
                    (0, quality, None, None)
                }
            } else {
                (0, quality, None, None)
            };
            let tile_lq = aq_lq_buf.as_ref().unwrap_or(luma_q);
            let tile_cq = aq_cq_buf.as_ref().unwrap_or(chroma_q);

            if use_inter {
                let m = if is_scc {
                    MODE_DCT_SCC_INTER
                } else {
                    MODE_DCT_INTER
                };
                if let Some(qm) = quad_mvs {
                    out.push(m | alpha_flag | MODE_FLAG_LOCAL_MV);
                    out.push(SUBTILE_MV_SENTINEL as u8);
                    for (dx_h, dy_h) in qm {
                        out.push(dx_h as u8);
                        out.push(dy_h as u8);
                    }
                    *used_local_mv = true;
                } else {
                    out.push(m | alpha_flag | mv_flag);
                    if let Some((ldx, ldy)) = local_mv {
                        out.push(ldx as u8);
                        out.push(ldy as u8);
                        *used_local_mv = true;
                    }
                }
                if allow_aq && !is_scc {
                    out.push(aq_delta as u8);
                }
                if is_scc {
                    cfl_patch_pos = Some(out.len());
                    out.extend_from_slice(&[0, 0]);
                }
                if allow_inter_var_tx && !is_scc && tw == 64 && th == 64 {
                    let mut res_y = [0i32; 64 * 64];
                    for i in 0..(64 * 64) {
                        res_y[i] = cur_y[i] - ref_y[i];
                    }
                    match classify_luma_tx_64(&res_y) {
                        PLANE_MODE_TX16 if (!allow_aq || aq_delta >= 4) => {
                            encode_and_reconstruct_plane_tx16(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                tile_lq,
                                None,
                                out,
                            );
                        }
                        PLANE_MODE_TX16X8 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                tile_lq,
                                None,
                                true,
                                out,
                            );
                        }
                        PLANE_MODE_TX8X16 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                tile_lq,
                                None,
                                false,
                                out,
                            );
                        }
                        _ => {
                            encode_and_reconstruct_plane_ext(
                                &cur_y,
                                Some(&ref_y),
                                &mut recon_y,
                                64,
                                luma_bx,
                                luma_by,
                                tile_lq,
                                apply_loop_filter,
                                out,
                            );
                        }
                    }
                } else {
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        Some(&ref_y),
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
                encode_and_reconstruct_plane_ext(
                    &cur_cb,
                    Some(&ref_cb),
                    &mut recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                encode_and_reconstruct_plane_ext(
                    &cur_cr,
                    Some(&ref_cr),
                    &mut recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane_ext(
                        &cur_a,
                        Some(&ref_a),
                        &mut recon_a,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
            } else if allow_spectral && !has_alpha {
                let m = if is_scc {
                    MODE_DCT_SCC_INTRA
                } else {
                    MODE_DCT_INTRA
                };
                let num_luma = luma_bx * luma_by;
                let num_chroma = chroma_bx * chroma_by;
                let total_blocks = num_luma + 2 * num_chroma;
                let mut packed_q = Vec::with_capacity(total_blocks * 32);
                encode_intra_plane_spectral_pass1(
                    &cur_y,
                    &mut recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    tile_lq,
                    apply_loop_filter,
                    &mut packed_q,
                );
                encode_intra_plane_spectral_pass1(
                    &cur_cb,
                    &mut recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    &mut packed_q,
                );
                encode_intra_plane_spectral_pass1(
                    &cur_cr,
                    &mut recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    &mut packed_q,
                );
                let (alpha_cb, alpha_cr) = if is_scc {
                    let (acb, acr) = fit_cfl_alphas_cpu(
                        cur_bgra, fb_w, x0, local_y0, tw, th, &recon_y, &recon_cb, &recon_cr,
                    );
                    ycbcr420_cfl_to_bgra_tile(
                        &recon_y, &recon_cb, &recon_cr, None, acb, acr, ref_bgra, fb_w, x0,
                        local_y0, tw, th,
                    );
                    (acb, acr)
                } else {
                    ycbcr420_to_bgra_tile(
                        &recon_y, &recon_cb, &recon_cr, None, ref_bgra, fb_w, x0, local_y0, tw, th,
                    );
                    (0, 0)
                };
                let luma_end = num_luma * 32;
                let cb_end = luma_end + num_chroma * 32;
                let cr_end = cb_end + num_chroma * 32;
                if packed_blocks_have_hf(&packed_q, total_blocks) {
                    out.push(m | MODE_FLAG_SPECTRAL_BASE);
                    if allow_aq && !is_scc {
                        out.push(aq_delta as u8);
                    }
                    if is_scc {
                        out.push(alpha_cb as u8);
                        out.push(alpha_cr as u8);
                    }
                    encode_plane_packed_spectral_base(&packed_q[..luma_end], luma_bx, luma_by, out);
                    encode_plane_packed_spectral_base(
                        &packed_q[luma_end..cb_end],
                        chroma_bx,
                        chroma_by,
                        out,
                    );
                    encode_plane_packed_spectral_base(
                        &packed_q[cb_end..cr_end],
                        chroma_bx,
                        chroma_by,
                        out,
                    );
                    spectral_out.push((
                        tidx,
                        EncoderSpectralTile {
                            quality: tile_eff_q,
                            is_scc,
                            alpha_cb,
                            alpha_cr,
                            q_words: packed_q,
                        },
                    ));
                    tiles[local_tidx].fidelity = TileFidelity::SpectralBase {
                        q: tile_eff_q,
                        scc: is_scc,
                    };
                } else {
                    out.push(m);
                    if allow_aq && !is_scc {
                        out.push(aq_delta as u8);
                    }
                    if is_scc {
                        out.push(alpha_cb as u8);
                        out.push(alpha_cr as u8);
                    }
                    encode_plane_packed(&packed_q[..luma_end], luma_bx, luma_by, out);
                    encode_plane_packed(&packed_q[luma_end..cb_end], chroma_bx, chroma_by, out);
                    encode_plane_packed(&packed_q[cb_end..cr_end], chroma_bx, chroma_by, out);
                    tiles[local_tidx].fidelity = TileFidelity::FullDct {
                        q: tile_eff_q,
                        scc: is_scc,
                    };
                }
                continue;
            } else {
                let m = if is_scc {
                    MODE_DCT_SCC_INTRA
                } else {
                    MODE_DCT_INTRA
                };
                out.push(m | alpha_flag);
                if allow_aq && !is_scc {
                    out.push(aq_delta as u8);
                }
                if is_scc {
                    cfl_patch_pos = Some(out.len());
                    out.extend_from_slice(&[0, 0]);
                }
                if allow_var_tx && !is_scc && tw == 64 && th == 64 {
                    let tx_choice = classify_luma_tx_64(&cur_y);
                    let mut planar_buf = [0i32; 64 * 64];
                    let (p_ref, corners) = if let Some(c) = try_select_planar_intra_pred(&cur_y) {
                        fill_planar_pred_64(&mut planar_buf, c[0], c[1], c[2], c[3]);
                        (Some(planar_buf.as_slice()), Some(c))
                    } else {
                        (None, None)
                    };
                    match tx_choice {
                        PLANE_MODE_TX16 if (!allow_aq || aq_delta >= 4) => {
                            encode_and_reconstruct_plane_tx16(
                                &cur_y,
                                p_ref,
                                &mut recon_y,
                                tile_lq,
                                corners,
                                out,
                            );
                        }
                        PLANE_MODE_TX16X8 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                p_ref,
                                &mut recon_y,
                                tile_lq,
                                corners,
                                true,
                                out,
                            );
                        }
                        PLANE_MODE_TX8X16 => {
                            encode_and_reconstruct_plane_rect(
                                &cur_y,
                                p_ref,
                                &mut recon_y,
                                tile_lq,
                                corners,
                                false,
                                out,
                            );
                        }
                        _ => {
                            if let (Some(p_slice), Some(c)) = (p_ref, corners) {
                                let mut tl_sad = 0u32;
                                let mut br_sad = 0u32;
                                for y in (0..32usize).step_by(4) {
                                    for x in (0..32usize).step_by(4) {
                                        let i0 = y * 64 + x;
                                        let i1 = (y + 32) * 64 + (x + 32);
                                        tl_sad += (cur_y[i0] - p_slice[i0]).unsigned_abs();
                                        br_sad += (cur_y[i1] - p_slice[i1]).unsigned_abs();
                                    }
                                }
                                if br_sad >= 256 && tl_sad * 2 < br_sad {
                                    encode_and_reconstruct_plane_adst(
                                        &cur_y,
                                        Some(p_slice),
                                        &mut recon_y,
                                        tile_lq,
                                        Some(c),
                                        out,
                                    );
                                } else {
                                    encode_and_reconstruct_plane_ext(
                                        &cur_y,
                                        None,
                                        &mut recon_y,
                                        64,
                                        luma_bx,
                                        luma_by,
                                        tile_lq,
                                        apply_loop_filter,
                                        out,
                                    );
                                }
                            } else {
                                encode_and_reconstruct_plane_ext(
                                    &cur_y,
                                    None,
                                    &mut recon_y,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                    apply_loop_filter,
                                    out,
                                );
                            }
                        }
                    }
                } else {
                    encode_and_reconstruct_plane_ext(
                        &cur_y,
                        None,
                        &mut recon_y,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
                encode_and_reconstruct_plane_ext(
                    &cur_cb,
                    None,
                    &mut recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                encode_and_reconstruct_plane_ext(
                    &cur_cr,
                    None,
                    &mut recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                    apply_loop_filter,
                    out,
                );
                if has_alpha {
                    encode_and_reconstruct_plane_ext(
                        &cur_a,
                        None,
                        &mut recon_a,
                        64,
                        luma_bx,
                        luma_by,
                        tile_lq,
                        apply_loop_filter,
                        out,
                    );
                }
            }

            if let Some(patch_pos) = cfl_patch_pos {
                let (alpha_cb, alpha_cr) = fit_cfl_alphas_cpu(
                    cur_bgra, fb_w, x0, local_y0, tw, th, &recon_y, &recon_cb, &recon_cr,
                );
                out[patch_pos] = alpha_cb as u8;
                out[patch_pos + 1] = alpha_cr as u8;
                ycbcr420_cfl_to_bgra_tile(
                    &recon_y,
                    &recon_cb,
                    &recon_cr,
                    if has_alpha { Some(&recon_a) } else { None },
                    alpha_cb,
                    alpha_cr,
                    ref_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            } else {
                ycbcr420_to_bgra_tile(
                    &recon_y,
                    &recon_cb,
                    &recon_cr,
                    if has_alpha { Some(&recon_a) } else { None },
                    ref_bgra,
                    fb_w,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            tiles[local_tidx].fidelity = TileFidelity::FullDct {
                q: quality.max(tile_eff_q),
                scc: is_scc,
            };
        } else {
            let allow_ramp = is_scc && is_opaque && !resizing && quality > 28;
            let ibc_ctx = intrabc.as_deref_mut().map(|t| (t, y_offset));
            let mode_pos = out.len();
            let ramp_lossy = write_scc_or_lossless_tile(
                ref_bgra,
                cur_bgra,
                fb_w,
                x0,
                local_y0,
                tw,
                th,
                is_opaque,
                is_scc,
                is_keyframe,
                allow_ramp,
                row_cache,
                ibc_ctx,
                out,
            );
            if tw == TILE_SIZE && th == TILE_SIZE && is_cacheable_lossless_mode(out[mode_pos]) {
                cache_out.push((x0, y0));
            }
            if ramp_lossy {
                *used_lossy = true;
            }
            tiles[local_tidx].fidelity = if ramp_lossy {
                TileFidelity::TextRamp
            } else {
                TileFidelity::Lossless
            };
        }
    }
}
