//! Writing the packet of a frame encoded in video memory.

use std::collections::HashMap;

use crate::pool;
use crate::smart_tile::caches::{RowColorCache, TileRingCache};
use crate::smart_tile::encode::lossless::{
    write_lossless_refinement_tile, write_lossless_tile_extracted,
};
use crate::smart_tile::encode::plane::encode_plane_packed;
use crate::smart_tile::encode::refresh::write_fullres_dct_refinement_tile;
use crate::smart_tile::encode::screen::{classify_cpu_tile, write_solid_tile, CPU_SCAN_SCC};
use crate::smart_tile::encode::spectral::{
    emit_and_reconstruct_spectral_hf_tile, encode_plane_packed_spectral_base,
    packed_blocks_have_hf, EncoderSpectralTile,
};
use crate::smart_tile::encode::tile::{
    encode_tile_batch, write_subblock_masked_dct_inter_tile, SubblockDctScratch,
};
use crate::smart_tile::encode::track::{TileFidelity, TileTrack};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER,
    MODE_DCT_INTRA, MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER,
    MODE_DCT_SCC_INTRA, MODE_FLAG_CACHE_HIT, MODE_FLAG_LOCAL_MV, MODE_FLAG_SPECTRAL_BASE,
    MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::vram;

/// What the tiles of one VRAM encode pass are packed from.
#[derive(Clone, Copy)]
pub(super) struct VramPackInput<'a> {
    pub(super) dirty_tiles: &'a [(usize, usize, u32, u32, u32, u32, usize, u32, u32)],
    pub(super) cmds: &'a [vram::VramTileCmd],
    pub(super) mv_res: &'a [u32],
    pub(super) qblocks_flat: &'a [i32],
    pub(super) extract_bytes: &'a [u8],
    pub(super) num_changed: usize,
    pub(super) settled_s1_end: usize,
    pub(super) is_keyframe: bool,
    pub(super) lossy_keyframe: bool,
    pub(super) resize_active: bool,
    pub(super) quality: u8,
    pub(super) scale: u32,
    pub(super) allow_aq: bool,
    pub(super) allow_spectral: bool,
    pub(super) prefer_half_res: bool,
    pub(super) prefer_quarter_res: bool,
    pub(super) allow_single_frame_lossy: bool,
    pub(super) allow_single_frame_scaled: bool,
    pub(super) luma_q: &'a [i32; 64],
    pub(super) chroma_q: &'a [i32; 64],
}

impl VramPackInput<'_> {
    /// Whether the tile has unchanged 16x16 blocks, so that only the others are sent.
    fn is_partly_dirty(&self, cmd_idx: usize) -> bool {
        let (_, _, _, _, tw, th, _, sflags, _) = self.dirty_tiles[cmd_idx];
        let mask = sflags >> 16;
        let all = (1u32 << (tw.div_ceil(16) * th.div_ceil(16))) - 1;
        !self.is_keyframe && mask != 0 && mask != all
    }
}

/// Changes to the encoder made by packing tiles, besides the packet and the tile cache.
#[derive(Default)]
pub(super) struct PackEffects {
    pub(super) any_lossy: bool,
    pub(super) any_local_mv: bool,
    /// CPU-reconstructed tiles to copy back into the VRAM reference.
    pub(super) scatter_rects: Vec<vram::TileRect>,
    pub(super) scatter_pixels: Vec<u8>,
}

/// Pack every tile of the pass on the codec pool, one job per tile row, with output identical to
/// packing them in order. Returns `false` (nothing done) if the pass is small or not eligible.
pub(super) fn pack_vram_rows(
    input: &VramPackInput<'_>,
    cols: usize,
    tiles: &mut [TileTrack],
    spectral: &mut HashMap<usize, EncoderSpectralTile>,
    tile_cache: &mut TileRingCache,
    out: &mut Vec<u8>,
    effects: &mut PackEffects,
) -> bool {
    const MIN_TILES: usize = 64;
    // A row must not depend on the others. The row color cache restarts at each row, but settled
    // tiles, listed behind the changed ones, read `spectral`: they are packed in order afterwards.
    let (dirty, settled) = input.dirty_tiles.split_at(input.num_changed);
    // In the last row that may have used the color cache, they would share it.
    let last_color_row = dirty
        .iter()
        .zip(input.cmds)
        .rfind(|(_, c)| c.batch_idx == u32::MAX)
        .map(|(t, _)| t.1);
    if dirty.len() < MIN_TILES
        || settled.iter().any(|t| Some(t.1) == last_color_row)
        || pool::codec_pool_threads() < 2
        || !dirty
            .windows(2)
            .all(|w| (w[0].1, w[0].0) < (w[1].1, w[1].0))
    {
        return false;
    }

    struct PackedRow {
        out: Vec<u8>,
        tiles: Vec<TileTrack>,
        spectral: HashMap<usize, EncoderSpectralTile>,
        effects: PackEffects,
    }
    let mut start = 0;
    let rows: Vec<_> = dirty
        .chunk_by(|a, b| a.1 == b.1)
        .map(|row| {
            start += row.len();
            (start - row.len()..start, row[0].1 * cols)
        })
        .collect();
    let slots: Vec<std::sync::Mutex<Option<PackedRow>>> =
        rows.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let before: &[TileTrack] = tiles;
    let pack_row = |i: usize, cache: &mut TileRingCache| {
        let (row, base) = &rows[i];
        let mut packed = PackedRow {
            out: Vec::with_capacity(row.len() * 1024),
            tiles: before[*base..*base + cols].to_vec(),
            spectral: HashMap::new(),
            effects: PackEffects::default(),
        };
        pack_vram_tiles(
            input,
            row.clone(),
            &mut packed.tiles,
            *base,
            &mut packed.spectral,
            cache,
            &mut packed.out,
            &mut packed.effects,
        );
        *slots[i].lock().unwrap() = Some(packed);
    };
    let pack_row = &pack_row;
    // Tiles read back for the CPU use the tile cache unless they are partly dirty. The decoder
    // repeats its order, so the rows with such tiles are one job.
    let (cached, free): (Vec<_>, Vec<_>) = (0..rows.len()).partition(|&i| {
        rows[i].0.clone().any(|t| {
            let c = &input.cmds[t];
            c.extract_idx != u32::MAX
                && !((c.flags & vram::CMD_FLAG_WANTS_LOSSY) != 0 && input.is_partly_dirty(t))
        })
    });
    let cache_in_order = &mut *tile_cache;
    let mut jobs: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(1 + free.len());
    if !cached.is_empty() {
        jobs.push(Box::new(move || {
            for i in cached {
                pack_row(i, &mut *cache_in_order);
            }
        }));
    }
    for i in free {
        jobs.push(Box::new(move || {
            let mut unused_cache = TileRingCache::default();
            pack_row(i, &mut unused_cache);
            debug_assert_eq!(unused_cache.num_slots, 0);
        }));
    }
    pool::par_run_scoped(jobs);

    for ((row, base), slot) in rows.into_iter().zip(slots) {
        let packed = slot.into_inner().unwrap().unwrap();
        out.extend_from_slice(&packed.out);
        tiles[base..base + cols].copy_from_slice(&packed.tiles);
        for tile in &dirty[row] {
            spectral.remove(&tile.6);
        }
        spectral.extend(packed.spectral);
        effects.any_lossy |= packed.effects.any_lossy;
        effects.any_local_mv |= packed.effects.any_local_mv;
        effects.scatter_rects.extend(packed.effects.scatter_rects);
        effects
            .scatter_pixels
            .extend_from_slice(&packed.effects.scatter_pixels);
    }
    if !settled.is_empty() {
        let range = input.num_changed..input.dirty_tiles.len();
        pack_vram_tiles(input, range, tiles, 0, spectral, tile_cache, out, effects);
    }
    true
}

/// Pack the tiles `range` of a VRAM encode pass, in order. `tiles` starts at tile `tile_base`.
pub(super) fn pack_vram_tiles(
    input: &VramPackInput<'_>,
    range: std::ops::Range<usize>,
    tiles: &mut [TileTrack],
    tile_base: usize,
    spectral: &mut HashMap<usize, EncoderSpectralTile>,
    tile_cache: &mut TileRingCache,
    out: &mut Vec<u8>,
    effects: &mut PackEffects,
) {
    let VramPackInput {
        dirty_tiles,
        cmds,
        mv_res,
        qblocks_flat,
        extract_bytes,
        num_changed,
        settled_s1_end,
        is_keyframe,
        lossy_keyframe,
        resize_active,
        quality,
        scale,
        allow_aq,
        allow_spectral,
        prefer_half_res,
        prefer_quarter_res,
        allow_single_frame_lossy,
        allow_single_frame_scaled,
        luma_q,
        chroma_q,
    } = *input;
    let PackEffects {
        any_lossy,
        any_local_mv,
        scatter_rects: alpha_scatter_rects,
        scatter_pixels: alpha_scatter_pixels,
    } = effects;
    let mut refine_ref_local: Vec<u8> = Vec::new();
    let mut refine_samples = Vec::new();
    let mut row_cache = RowColorCache::new();
    let mut sb_scratch: Option<Box<SubblockDctScratch>> = None;

    for (cmd_idx, &(tx, ty, x0, y0, tw, th, tidx, sflags, solid_px)) in dirty_tiles
        .iter()
        .enumerate()
        .take(range.end)
        .skip(range.start)
    {
        let cmd = cmds[cmd_idx];
        let mv_word = mv_res[cmd_idx];
        if (mv_word & vram::MV_RESULT_SKIP) != 0 {
            spectral.remove(&tidx);
            row_cache.advance_tile(tx as u32, ty as u32);
            out.extend_from_slice(&(tx as u16).to_le_bytes());
            out.extend_from_slice(&(ty as u16).to_le_bytes());
            out.push(MODE_MV_SKIP);
            if (mv_word & vram::MV_RESULT_NEAR_SKIP) != 0 {
                tiles[tidx - tile_base].fidelity = if cmd.flags & vram::CMD_FLAG_JUST_MOVE != 0 {
                    TileFidelity::HalfDct { scc: true }
                } else {
                    TileFidelity::TextRamp
                };
                *any_lossy = true;
            } else {
                tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
            }
            tiles[tidx - tile_base].last_mv_hpel = (0, 0);
            continue;
        }

        let wants_lossy = (cmd.flags & vram::CMD_FLAG_WANTS_LOSSY) != 0;
        let is_opaque = (cmd.flags & vram::CMD_FLAG_OPAQUE) != 0;
        let is_solid = (cmd.flags & vram::CMD_FLAG_SOLID) != 0;
        let is_scc_hint = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
        let force_fullres = (cmd.flags & vram::CMD_FLAG_FORCE_FULLRES) != 0;

        if cmd.batch_idx != u32::MAX {
            spectral.remove(&tidx);
            row_cache.advance_tile(tx as u32, ty as u32);
            *any_lossy = true;
            out.extend_from_slice(&(tx as u16).to_le_bytes());
            out.extend_from_slice(&(ty as u16).to_le_bytes());

            let q_tile_base = cmd.q_word_offset as usize;
            let q_hdr = qblocks_flat[q_tile_base] as u32;
            let use_inter = (q_hdr & 1) != 0;
            let is_scc_dct = (q_hdr & 2) != 0;
            let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
            let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
            let aq_delta = ((q_hdr >> 24) & 0xFF) as i8;
            let q_blocks_base = q_tile_base + 1;

            let mv_flag = (mv_word & 0xFF) as u8;
            let eff_scale = if is_scc_dct || force_fullres {
                1
            } else {
                scale
            };
            let tile_eff_q = if allow_aq && eff_scale == 1 && !is_scc_dct {
                (quality as i32 + aq_delta as i32).clamp(20, 95) as u8
            } else {
                quality
            };
            let (mode_inter, mode_intra, scaled_w, scaled_h) = if is_scc_dct {
                (
                    MODE_DCT_SCC_INTER,
                    MODE_DCT_SCC_INTRA,
                    tw as usize,
                    th as usize,
                )
            } else {
                match eff_scale {
                    4 => (
                        MODE_DCT_QUARTER_INTER,
                        MODE_DCT_QUARTER_INTRA,
                        (tw as usize).div_ceil(4),
                        (th as usize).div_ceil(4),
                    ),
                    2 => (
                        MODE_DCT_HALF_INTER,
                        MODE_DCT_HALF_INTRA,
                        (tw as usize).div_ceil(2),
                        (th as usize).div_ceil(2),
                    ),
                    _ => (MODE_DCT_INTER, MODE_DCT_INTRA, tw as usize, th as usize),
                }
            };
            let luma_bx = scaled_w.div_ceil(8);
            let luma_by = scaled_h.div_ceil(8);
            let chroma_bx = scaled_w.div_ceil(2).div_ceil(8);
            let chroma_by = scaled_h.div_ceil(2).div_ceil(8);
            let num_luma = luma_bx * luma_by;
            let num_chroma = chroma_bx * chroma_by;
            let luma_end = q_blocks_base + num_luma * 32;
            let cb_end = luma_end + num_chroma * 32;
            let cr_end = cb_end + num_chroma * 32;

            let emit_spectral_base = allow_spectral
                && eff_scale == 1
                && !use_inter
                && packed_blocks_have_hf(
                    &qblocks_flat[q_blocks_base..cr_end],
                    num_luma + 2 * num_chroma,
                );

            tiles[tidx - tile_base].fidelity = if emit_spectral_base {
                TileFidelity::SpectralBase {
                    q: tile_eff_q,
                    scc: is_scc_dct || is_scc_hint,
                }
            } else {
                match eff_scale {
                    4 => TileFidelity::QuarterDct { scc: is_scc_hint },
                    2 => TileFidelity::HalfDct { scc: is_scc_hint },
                    _ => TileFidelity::FullDct {
                        q: quality.max(tile_eff_q),
                        scc: is_scc_dct || is_scc_hint,
                    },
                }
            };

            if use_inter {
                out.push(mode_inter | mv_flag);
                if mv_flag == MODE_FLAG_LOCAL_MV {
                    let ldx = ((mv_word >> 8) & 0xFF) as u8;
                    let ldy = ((mv_word >> 16) & 0xFF) as u8;
                    out.push(ldx);
                    out.push(ldy);
                    tiles[tidx - tile_base].last_mv_hpel = (ldx as i8, ldy as i8);
                    *any_local_mv = true;
                } else {
                    tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                }
            } else {
                tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                out.push(if emit_spectral_base {
                    mode_intra | MODE_FLAG_SPECTRAL_BASE
                } else {
                    mode_intra
                });
            }
            if allow_aq && eff_scale == 1 && !is_scc_dct {
                out.push(aq_delta as u8);
            }
            if is_scc_dct {
                out.push(alpha_cb);
                out.push(alpha_cr);
            }

            if emit_spectral_base {
                encode_plane_packed_spectral_base(
                    &qblocks_flat[q_blocks_base..luma_end],
                    luma_bx,
                    luma_by,
                    out,
                );
                encode_plane_packed_spectral_base(
                    &qblocks_flat[luma_end..cb_end],
                    chroma_bx,
                    chroma_by,
                    out,
                );
                encode_plane_packed_spectral_base(
                    &qblocks_flat[cb_end..cr_end],
                    chroma_bx,
                    chroma_by,
                    out,
                );
                spectral.insert(
                    tidx,
                    EncoderSpectralTile {
                        quality: tile_eff_q,
                        is_scc: is_scc_dct,
                        alpha_cb: alpha_cb as i8,
                        alpha_cr: alpha_cr as i8,
                        q_words: qblocks_flat[q_blocks_base..cr_end].to_vec(),
                    },
                );
            } else {
                encode_plane_packed(
                    &qblocks_flat[q_blocks_base..luma_end],
                    luma_bx,
                    luma_by,
                    out,
                );
                encode_plane_packed(&qblocks_flat[luma_end..cb_end], chroma_bx, chroma_by, out);
                encode_plane_packed(&qblocks_flat[cb_end..cr_end], chroma_bx, chroma_by, out);
            }
        } else if !wants_lossy && is_solid {
            spectral.remove(&tidx);
            row_cache.advance_tile(tx as u32, ty as u32);
            out.extend_from_slice(&(tx as u16).to_le_bytes());
            out.extend_from_slice(&(ty as u16).to_le_bytes());
            write_solid_tile(solid_px, is_opaque, &mut row_cache, out);
            tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
            tiles[tidx - tile_base].last_mv_hpel = (0, 0);
        } else if !wants_lossy {
            row_cache.advance_tile(tx as u32, ty as u32);
            out.extend_from_slice(&(tx as u16).to_le_bytes());
            out.extend_from_slice(&(ty as u16).to_le_bytes());
            let ex_base = (cmd.extract_idx as usize) * 32768;
            let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
            let ref_tile = &extract_bytes[ex_base + 16384..ex_base + 32768];
            if cmd_idx >= num_changed && cmd_idx < settled_s1_end {
                // Stage-1 settled refinement: emit cached Spectral Pass 2 HF if
                // pending, else upgrade Half/Quarter-Res -> Full-Res at packet quality.
                let mut ref_local = [0u8; 16384];
                if let Some(spec) = spectral.remove(&tidx) {
                    emit_and_reconstruct_spectral_hf_tile(
                        &spec,
                        tw,
                        th,
                        &mut ref_local,
                        64,
                        0,
                        0,
                        out,
                    );
                    tiles[tidx - tile_base].fidelity = TileFidelity::FullDct {
                        q: spec.quality.max(74),
                        scc: spec.is_scc,
                    };
                } else {
                    ref_local.copy_from_slice(ref_tile);
                    let scc_hint = tiles[tidx - tile_base].fidelity.is_scc_hint() || is_scc_hint;
                    write_fullres_dct_refinement_tile(
                        &mut ref_local,
                        cur_tile,
                        64,
                        0,
                        0,
                        tw,
                        th,
                        scc_hint,
                        allow_aq,
                        luma_q,
                        chroma_q,
                        out,
                    );
                    tiles[tidx - tile_base].fidelity = TileFidelity::FullDct {
                        q: quality,
                        scc: scc_hint,
                    };
                }
                tiles[tidx - tile_base].motion_streak = 0;
                tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                *any_lossy = true;
                alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                alpha_scatter_pixels.extend_from_slice(&ref_local);
            } else if cmd_idx >= settled_s1_end {
                spectral.remove(&tidx);
                if tw == TILE_SIZE && th == TILE_SIZE {
                    if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                        out.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                        out.extend_from_slice(&slot.to_le_bytes());
                        tiles[tidx - tile_base].motion_streak = 0;
                        tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                        tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
                        continue;
                    }
                }
                let mode_pos = out.len();
                // Stage-2 settled refinement: lossless residual against client preview.
                refine_ref_local.clear();
                refine_ref_local.extend_from_slice(ref_tile);
                write_lossless_refinement_tile(
                    &mut refine_ref_local,
                    cur_tile,
                    64,
                    0,
                    0,
                    tw,
                    th,
                    &mut row_cache,
                    &mut refine_samples,
                    out,
                );
                if tw == TILE_SIZE && th == TILE_SIZE && is_cacheable_lossless_mode(out[mode_pos]) {
                    tile_cache.insert_tile64(cur_tile, true);
                }
                tiles[tidx - tile_base].motion_streak = 0;
                tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
            } else if !is_keyframe && (sflags & vram::SCAN_FLAG_STRONG_MOTION) == 0 {
                spectral.remove(&tidx);
                if tw == TILE_SIZE && th == TILE_SIZE {
                    if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                        out.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                        out.extend_from_slice(&slot.to_le_bytes());
                        tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                        tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
                        continue;
                    }
                }
                let mode_pos = out.len();
                // Subtle +/-1..3 update (e.g. YouTube ambient glow): signed modular
                // Golomb-Rice residual compresses 5-10x smaller than bitwise XOR.
                refine_ref_local.clear();
                refine_ref_local.extend_from_slice(ref_tile);
                write_lossless_refinement_tile(
                    &mut refine_ref_local,
                    cur_tile,
                    64,
                    0,
                    0,
                    tw,
                    th,
                    &mut row_cache,
                    &mut refine_samples,
                    out,
                );
                if tw == TILE_SIZE && th == TILE_SIZE && is_cacheable_lossless_mode(out[mode_pos]) {
                    tile_cache.insert_tile64(cur_tile, true);
                }
                tiles[tidx - tile_base].last_mv_hpel = (0, 0);
                tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
            } else {
                spectral.remove(&tidx);
                if !is_keyframe && tw == TILE_SIZE && th == TILE_SIZE {
                    if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                        out.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                        out.extend_from_slice(&slot.to_le_bytes());
                        tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
                        continue;
                    }
                }
                let mode_pos = out.len();
                let (cflags, _) = classify_cpu_tile(cur_tile, 64, 0, 0, tw, th);
                let allow_ramp = (cflags & CPU_SCAN_SCC) != 0 && !resize_active && quality > 28;
                if let Some((ramp_lossy, ramp_recon)) = write_lossless_tile_extracted(
                    cur_tile,
                    ref_tile,
                    tw,
                    th,
                    is_keyframe,
                    allow_ramp,
                    &mut row_cache,
                    out,
                ) {
                    tiles[tidx - tile_base].fidelity = if ramp_lossy {
                        TileFidelity::TextRamp
                    } else {
                        TileFidelity::Lossless
                    };
                    *any_lossy |= ramp_lossy;
                    alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                    alpha_scatter_pixels.extend_from_slice(&ramp_recon);
                } else {
                    if tw == TILE_SIZE
                        && th == TILE_SIZE
                        && is_cacheable_lossless_mode(out[mode_pos])
                    {
                        tile_cache.insert_tile64(cur_tile, true);
                    }
                    tiles[tidx - tile_base].fidelity = TileFidelity::Lossless;
                }
            }
        } else {
            spectral.remove(&tidx);
            // Video-border partial tile (16x16 sub-block mask) or semi-transparent
            // lossy alpha tile: encode on 64x64 local buffer and scatter back to VRAM.
            let ex_base = (cmd.extract_idx as usize) * 32768;
            let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
            let mut ref_local = [0u8; 16384];
            ref_local.copy_from_slice(&extract_bytes[ex_base + 16384..ex_base + 32768]);
            let sb_dirty_mask = (sflags >> 16) as u16;
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            if !is_keyframe && sb_dirty_mask != 0 && sb_dirty_mask != all_sbs_mask {
                // If this border tile scrolled in as Half/Quarter-Res, upgrade all
                // quadrants to Full-Res once so the static UI half de-blurs, then
                // crop strictly to `sb_dirty_mask` on every subsequent video frame.
                let prev_was_scaled = matches!(
                    tiles[tidx - tile_base].fidelity,
                    TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
                );
                let eff_mask = if prev_was_scaled {
                    all_sbs_mask
                } else {
                    sb_dirty_mask
                };
                row_cache.advance_tile(tx as u32, ty as u32);
                out.extend_from_slice(&(tx as u16).to_le_bytes());
                out.extend_from_slice(&(ty as u16).to_le_bytes());
                let sb = sb_scratch.get_or_insert_with(|| Box::new(SubblockDctScratch::new()));
                write_subblock_masked_dct_inter_tile(
                    &mut ref_local,
                    cur_tile,
                    64,
                    0,
                    0,
                    tw,
                    th,
                    !is_opaque,
                    eff_mask,
                    luma_q,
                    chroma_q,
                    &mut sb.cur_y,
                    &mut sb.cur_cb,
                    &mut sb.cur_cr,
                    &mut sb.cur_a,
                    &mut sb.ref_y,
                    &mut sb.ref_cb,
                    &mut sb.ref_cr,
                    &mut sb.ref_a,
                    &mut sb.recon_y,
                    &mut sb.recon_cb,
                    &mut sb.recon_cr,
                    &mut sb.recon_a,
                    out,
                );
                *any_lossy = true;
                tiles[tidx - tile_base].fidelity = TileFidelity::FullDct {
                    q: quality,
                    scc: is_scc_hint,
                };
                tiles[tidx - tile_base].last_mv_hpel = (0, 0);
            } else {
                let mut dummy_track = [tiles[tidx - tile_base]];
                let mut local_lossy = false;
                let mut local_mv_unused = false;
                let mut spectral_unused = Vec::new();
                let mut cache_local = Vec::new();
                encode_tile_batch(
                    &mut ref_local,
                    None,
                    None,
                    cur_tile,
                    &mut dummy_track,
                    64,
                    64,
                    0,
                    0,
                    &[(tx, ty, 0, 0, tw, th, 0)],
                    is_keyframe,
                    lossy_keyframe,
                    resize_active,
                    quality,
                    allow_single_frame_lossy,
                    false,
                    allow_aq,
                    false,
                    false,
                    false,
                    prefer_half_res,
                    prefer_quarter_res,
                    allow_single_frame_scaled,
                    None,
                    luma_q,
                    chroma_q,
                    &mut row_cache,
                    None,
                    out,
                    &mut local_lossy,
                    &mut local_mv_unused,
                    &mut spectral_unused,
                    &mut cache_local,
                );
                if !cache_local.is_empty() && tw == TILE_SIZE && th == TILE_SIZE {
                    tile_cache.insert_tile64(&ref_local, true);
                }
                *any_lossy |= local_lossy;
                tiles[tidx - tile_base].fidelity = dummy_track[0].fidelity;
                tiles[tidx - tile_base].last_mv_hpel = (0, 0);
            }
            alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
            alpha_scatter_pixels.extend_from_slice(&ref_local);
        }
    }
}
