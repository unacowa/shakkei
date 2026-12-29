//! A frame in ordinary memory, start to end.

use std::time::Instant;

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::encode::choose::tile_has_strong_motion;
use crate::smart_tile::encode::frame::{all_tiles, tile_at, FrameStart, PacketHeader};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::gpu_batch::encode_tiles_with_gpu;
use crate::smart_tile::encode::lossless::write_lossless_refinement_tile;
use crate::smart_tile::encode::motion::tile_equals;
use crate::smart_tile::encode::refresh::{
    write_fullres_dct_refinement_tile, SETTLED_REFINE_MAX_RAW_BYTES,
};
use crate::smart_tile::encode::scroll::detect_scroll_in_changed_columns;
use crate::smart_tile::encode::spectral::emit_and_reconstruct_spectral_hf_tile;
use crate::smart_tile::encode::tile::{encode_tiles, DirtyTile, TileBand, TileOutput, TilePolicy};
use crate::smart_tile::encode::track::{
    damaged_tile_mask, remap_tiles_preserve_overlap, TileFidelity, TileTrack,
    MOTION_STREAK_THRESHOLD, SPECTRAL_BURST_MIN_TILES,
};
use crate::smart_tile::encode::{SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, FLAG_PREV_REF, MODE_FLAG_CACHE_HIT, MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::pixels::{mark_stale, resize_bgra_preserve_overlap, sync_stale_tiles};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, use_gpu};

impl SmartTileEncoder {
    /// Like [`Self::encode`], given which pixels changed since the previous frame passed to this
    /// encoder: `damage` rectangles `(x, y, w, h)`, or `None` for anywhere. Tiles outside the
    /// damage are taken as unchanged without comparing them, so damage that misses a change
    /// leaves the client showing stale pixels until the tile is damaged again.
    pub fn encode_with_damage(
        &mut self,
        width: u32,
        height: u32,
        bgra: &[u8],
        quality: u8,
        damage: Option<&[(u32, u32, u32, u32)]>,
    ) -> SmartTilePacket {
        let size = (width, height);
        let expected_len = (width as usize) * (height as usize) * 4;
        assert_eq!(bgra.len(), expected_len, "BGRA buffer size mismatch");
        let t_start = Instant::now();
        let now = self.now();
        #[cfg(feature = "gpu-encoder")]
        self.leave_vram(size);
        let start = self.start_cpu_frame(now, size, expected_len, quality);

        let has_source = (!start.is_keyframe || start.preserve_overlap)
            && self.source_live
            && self.source_bgra.len() == expected_len;
        let changed = self.find_changed_tiles(now, bgra, start, has_source, damage);
        let t_scanned = Instant::now();
        let frame_mv = self.find_scroll(bgra, start, &changed);
        let t_probed = Instant::now();

        let kind = self.judge_frame(now, start, frame_mv.is_some(), changed.iter().map(|t| t.6));
        let quality = kind.quality;
        let quant = (
            &build_quant_table(&BASE_LUMA_QUANT, quality),
            &build_quant_table(&BASE_CHROMA_QUANT, quality),
        );
        let full_res = !self.scaling.half && !self.scaling.quarter;
        let large = changed.len() >= SPECTRAL_BURST_MIN_TILES;
        let allow_chroma_444 = quality >= 85 && !start.is_keyframe && full_res;
        let allow_var_tx = full_res && !allow_chroma_444;
        let mut policy = TilePolicy {
            is_keyframe: start.is_keyframe,
            lossy_keyframe: start.lossy_keyframe,
            resizing: self.resizing,
            quality,
            quant,
            // Next to a video, what changes once stays exact.
            allow_single_frame_lossy: kind.massive_motion && !kind.has_video,
            allow_single_frame_scaled: kind.full_screen_video && !kind.has_video,
            prefer_half_res: self.scaling.half,
            prefer_quarter_res: self.scaling.quarter,
            allow_spectral: kind.is_burst && quality < 82 && large,
            allow_aq: !start.is_keyframe && full_res && quality < 82 && large,
            allow_var_tx,
            allow_inter_var_tx: allow_var_tx,
            allow_chroma_444,
            frame_mv,
        };
        let num_changed = changed.len();
        self.write_header(&PacketHeader {
            start,
            quality,
            allow_aq: policy.allow_aq,
            allow_chroma_444,
            frame_mv,
            num_tiles: num_changed,
        });

        let has_prev_ref = frame_mv.is_some() || (!start.is_keyframe && kind.massive_motion);
        if has_prev_ref {
            sync_stale_tiles(
                &mut self.prev_ref_bgra,
                &self.ref_bgra,
                &mut self.prev_ref_stale,
                width,
                height,
            );
        }
        #[cfg(test)]
        assert!(
            !has_prev_ref || self.prev_ref_bgra == self.ref_bgra,
            "a changed reference tile was not marked stale"
        );
        for &(.., tidx) in &changed {
            self.spectral_pending.remove(&tidx);
            mark_stale(&mut self.prev_ref_stale, tidx);
            mark_stale(&mut self.source_stale, tidx);
        }
        let t_ref_copied = Instant::now();

        let to_encode = if !start.is_keyframe && full_res {
            self.restore_cached_tiles(bgra, changed)
        } else {
            changed
        };
        let any_restored = to_encode.len() < num_changed;
        let mut tail = self.encode_changed_tiles(
            &mut policy,
            bgra,
            &to_encode,
            has_source,
            has_prev_ref,
            any_restored,
        );
        let t_tiles = Instant::now();
        if !start.is_keyframe && (quality > 28 || num_changed < 120) {
            self.refine_settled_tiles(now, bgra, &policy, num_changed, &mut tail);
        }
        let t_refined = Instant::now();
        let used_lossy = tail.used_lossy;

        // Only keep a lossless source copy when at least one tile is lossy and awaits idle refresh.
        if used_lossy || self.has_pending_lossless_refresh() {
            sync_stale_tiles(
                &mut self.source_bgra,
                bgra,
                &mut self.source_stale,
                width,
                height,
            );
            self.source_live = true;
            #[cfg(test)]
            assert!(
                damage.is_some() || self.source_bgra == bgra,
                "a changed source tile was not marked stale"
            );
        }

        let t_source_copied = Instant::now();
        let payload = compress_packet_adaptive(&self.scratch_packet, used_lossy);
        let us = |from: Instant, to: Instant| to.duration_since(from).as_micros() as u64;
        tracing::debug!(
            tiles = num_changed,
            raw_bytes = self.scratch_packet.len(),
            scan_us = us(t_start, t_scanned),
            probe_us = us(t_scanned, t_probed),
            ref_copy_us = us(t_probed, t_ref_copied),
            tiles_us = us(t_ref_copied, t_tiles),
            refine_us = us(t_tiles, t_refined),
            source_copy_us = us(t_refined, t_source_copied),
            compress_us = t_source_copied.elapsed().as_micros() as u64,
            "encoded CPU frame"
        );
        SmartTilePacket {
            is_keyframe: start.is_keyframe,
            used_lossy,
            had_copy_rect: frame_mv.is_some(),
            dirty_tiles: num_changed,
            payload,
        }
    }

    /// Bring the reference, and the last frame if it is needed, back from video memory.
    #[cfg(feature = "gpu-encoder")]
    fn leave_vram(&mut self, size: (u32, u32)) {
        self.flush_h264_reference();
        if !self.vram_resident || size != (self.width, self.height) {
            return;
        }
        if let Some(vs) = self.vram_state.as_ref() {
            if let Some(reference) = vs.download_ref_bgra() {
                self.ref_bgra = reference;
            }
            if self.has_pending_lossless_refresh() {
                if let Some(source) = vs.download_cur_bgra() {
                    self.source_bgra = source;
                    self.source_live = true;
                }
            }
        }
        self.prev_ref_stale.clear();
        self.source_stale.clear();
        self.vram_resident = false;
        self.vram_state = None;
    }

    /// Decide whether this frame is a keyframe, and prepare the encoder for it if so.
    fn start_cpu_frame(
        &mut self,
        now: Instant,
        (width, height): (u32, u32),
        expected_len: usize,
        quality: u8,
    ) -> FrameStart {
        let quality = quality.clamp(20, 95);
        let (old_w, old_h) = (self.width, self.height);
        let (is_resize, lossy) = self.note_size(now, (width, height), quality);
        let num_tiles = (width.div_ceil(TILE_SIZE) * height.div_ceil(TILE_SIZE)) as usize;
        let is_keyframe = (width, height) != (old_w, old_h)
            || self.ref_bgra.len() != expected_len
            || self.tiles.len() != num_tiles;
        #[cfg(feature = "gpu-encoder")]
        let is_keyframe = std::mem::take(&mut self.pictures.lost) || is_keyframe;
        #[cfg(feature = "gpu-encoder")]
        {
            self.vram_stage1_bytes_per_tile = 0;
        }
        let old_len = (old_w as usize) * (old_h as usize) * 4;
        let start = FrameStart {
            quality,
            is_keyframe,
            lossy_keyframe: is_keyframe && lossy,
            preserve_overlap: is_resize && !self.vram_resident && self.ref_bgra.len() == old_len,
        };
        if !is_keyframe {
            return start;
        }
        self.width = width;
        self.height = height;
        self.vram_resident = false;
        #[cfg(feature = "gpu-encoder")]
        {
            self.vram_state = None;
        }
        if start.preserve_overlap {
            let resize =
                |old: &[u8]| resize_bgra_preserve_overlap(old, old_w, old_h, width, height);
            self.ref_bgra = resize(&self.ref_bgra);
            if self.source_live && self.source_bgra.len() == old_len {
                self.source_bgra = resize(&self.source_bgra);
            } else {
                self.source_bgra.clear();
            }
            self.tiles = remap_tiles_preserve_overlap(&self.tiles, old_w, old_h, width, height);
        } else {
            self.ref_bgra.resize(expected_len, 0);
            self.source_bgra.clear();
            self.tiles.clear();
            self.tiles.resize(num_tiles, TileTrack::default());
            self.tile_cache.clear();
        }
        self.prev_ref_stale.clear();
        self.source_stale.clear();
        self.scaling.reset(start.lossy_keyframe);
        self.no_scroll_streak = 0;
        self.spectral_pending.clear();
        start
    }

    /// Compare the frame with what the client has, and note for each tile whether it moves.
    fn find_changed_tiles(
        &mut self,
        now: Instant,
        bgra: &[u8],
        start: FrameStart,
        has_source: bool,
        damage: Option<&[(u32, u32, u32, u32)]>,
    ) -> Vec<DirtyTile> {
        let (width, height) = (self.width, self.height);
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let damaged = damage
            .filter(|_| !start.is_keyframe)
            .map(|rects| damaged_tile_mask(rects, width, height, cols, rows));
        let all = start.is_keyframe && !start.preserve_overlap;
        let mut changed = Vec::new();
        for tile in all_tiles((width, height)) {
            let (_, _, x0, y0, tw, th, tidx) = tile;
            let track = &mut self.tiles[tidx];
            // The reference of a lossy tile never equals the source. Compared with it, the tile
            // would be sent again with every frame as long as anything else changes.
            let before = if has_source && track.is_lossy() {
                &self.source_bgra
            } else {
                &self.ref_bgra
            };
            let maybe_changed = damaged.as_ref().is_none_or(|mask| mask[tidx]);
            if !all && !(maybe_changed && !tile_equals(before, bgra, width, x0, y0, tw, th)) {
                track.note_rest(now);
                continue;
            }
            let strong = start.is_keyframe
                || !has_source
                || tile_has_strong_motion(&self.source_bgra, bgra, width, x0, y0, tw, th);
            track.note_change(now, start.is_keyframe, strong);
            changed.push(tile);
        }
        changed
    }

    /// How far most of what changed has moved. Each tile decides on its own whether it moved too.
    fn find_scroll(
        &mut self,
        bgra: &[u8],
        start: FrameStart,
        changed: &[DirtyTile],
    ) -> Option<(i16, i16)> {
        let could_scroll = !start.is_keyframe && changed.len() >= 12;
        // After some frames without a scroll, as in a video, look for one only now and then.
        let looks = could_scroll && !(3..10).contains(&self.no_scroll_streak);
        let frame_mv = looks
            .then(|| {
                let columns = changed.iter().fold(
                    (self.width as usize, 0),
                    |(start, end), &(_, _, x0, _, tw, _, _)| {
                        (start.min(x0 as usize), end.max((x0 + tw) as usize))
                    },
                );
                let size = (self.width, self.height);
                detect_scroll_in_changed_columns(&self.ref_bgra, bgra, size.0, size.1, columns)
            })
            .flatten()
            .and_then(|op| {
                let dx = i16::try_from(op.dst_x as i32 - op.src_x as i32).ok()?;
                let dy = i16::try_from(op.dst_y as i32 - op.src_y as i32).ok()?;
                Some((dx, dy)).filter(|&mv| mv != (0, 0))
            });
        self.note_scroll(could_scroll, frame_mv.is_some());
        frame_mv
    }

    /// Write the tiles that the client still has from before, as when a menu closes or an earlier
    /// tab comes back. Returns the others.
    fn restore_cached_tiles(&mut self, bgra: &[u8], mut tiles: Vec<DirtyTile>) -> Vec<DirtyTile> {
        if self.tile_cache.index.is_empty() {
            return tiles;
        }
        let width = self.width;
        let mut pixels = [0u8; 16384];
        tiles.retain(|&(tx, ty, x0, y0, tw, th, tidx)| {
            let track = &mut self.tiles[tidx];
            if (tw, th) != (TILE_SIZE, TILE_SIZE) || track.motion_streak >= MOTION_STREAK_THRESHOLD
            {
                return true;
            }
            let slot = self.tile_cache.lookup_fb(bgra, width, x0, y0, &mut pixels);
            let Some(slot) = slot else {
                return true;
            };
            let packet = &mut self.scratch_packet;
            packet.extend_from_slice(&(tx as u16).to_le_bytes());
            packet.extend_from_slice(&(ty as u16).to_le_bytes());
            packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
            packet.extend_from_slice(&slot.to_le_bytes());
            let _ = self
                .tile_cache
                .copy_slot_to_fb(slot, &mut self.ref_bgra, width, x0, y0);
            track.fidelity = TileFidelity::Lossless;
            track.motion_streak = 0;
            false
        });
        tiles
    }

    /// Encode `tiles` on the GPU if there are many that it can do, or else on the CPU.
    #[cfg_attr(
        not(feature = "gpu-encoder"),
        expect(unused_variables, reason = "only the GPU minds restored tiles")
    )]
    fn encode_changed_tiles(
        &mut self,
        policy: &mut TilePolicy<'_>,
        bgra: &[u8],
        tiles: &[DirtyTile],
        has_source: bool,
        has_prev_ref: bool,
        any_restored: bool,
    ) -> PacketTail {
        let (width, height) = (self.width, self.height);
        let mut out = TileOutput {
            bytes: std::mem::take(&mut self.scratch_packet),
            ..TileOutput::default()
        };
        let mut frame = TileBand {
            reference: &mut self.ref_bgra,
            prev_ref: None,
            prev_src: has_source.then_some(&self.source_bgra),
            cur: bgra,
            tiles: &mut self.tiles,
            size: (width, height),
            y_offset: 0,
            tidx_offset: 0,
        };
        #[cfg(not(feature = "gpu-encoder"))]
        let done = false;
        #[cfg(feature = "gpu-encoder")]
        let mut done = false;
        #[cfg(feature = "gpu-encoder")]
        if !policy.is_keyframe
            && !policy.allow_spectral
            && !policy.allow_aq
            && !policy.allow_chroma_444
            && !policy.prefer_half_res
            && !policy.prefer_quarter_res
            && tiles.len() >= gpu::GPU_MIN_BATCH_TILES
        {
            // The GPU has none. Without it, the packet is to be the same.
            policy.allow_inter_var_tx = false;
            let engine = (!any_restored && use_gpu()).then(gpu::global_gpu_engine);
            if let Some(engine) = engine.flatten() {
                let (frame, prev_ref) = (frame.reborrow(), &mut self.prev_ref_bgra);
                done = encode_tiles_with_gpu(
                    engine,
                    policy,
                    frame,
                    prev_ref,
                    has_prev_ref,
                    tiles,
                    &mut out,
                )
                .is_some();
            }
        }
        if !done {
            frame.prev_ref = has_prev_ref.then_some(&self.prev_ref_bgra);
            encode_tiles(policy, frame, tiles, &mut out);
        }
        self.spectral_pending.extend(out.spectral);
        for (x0, y0) in out.cached {
            self.tile_cache
                .insert_fb(&self.ref_bgra, width, x0, y0, true);
        }
        self.scratch_packet = out.bytes;
        if out.used_local_mv {
            self.scratch_packet[1] |= FLAG_PREV_REF;
        }
        PacketTail {
            used_lossy: out.used_lossy,
            row_cache: out.row_cache,
        }
    }

    /// Append lossy tiles that have come to rest, such as what loaded next to a video: some
    /// sharper, some exact.
    fn refine_settled_tiles(
        &mut self,
        now: Instant,
        bgra: &[u8],
        policy: &TilePolicy<'_>,
        num_changed: usize,
        tail: &mut PacketTail,
    ) {
        let size = (self.width, self.height);
        let cols = size.0.div_ceil(TILE_SIZE) as usize;
        let rows = size.1.div_ceil(TILE_SIZE) as usize;
        let (mut to_sharpen, to_finish) =
            Self::settled_refine_candidates(&self.tiles, cols, rows, policy.quality, now);
        if policy.allow_chroma_444 {
            // They would have to be sent without the subsampling that sharpening uses.
            to_sharpen.clear();
        }
        let start = self.scratch_packet.len();
        let is_full = |packet: &[u8]| packet.len() - start >= SETTLED_REFINE_MAX_RAW_BYTES;
        let mut refined = 0;
        for (tx, ty, tidx) in to_sharpen {
            if is_full(&self.scratch_packet) {
                break;
            }
            self.sharpen_tile(bgra, policy, tile_at(size, tx, ty), tail);
            mark_stale(&mut self.prev_ref_stale, tidx);
            refined += 1;
        }
        let mut residuals = Vec::new();
        for (tx, ty, tidx) in to_finish {
            if is_full(&self.scratch_packet) {
                break;
            }
            self.finish_tile(bgra, tile_at(size, tx, ty), tail, &mut residuals);
            mark_stale(&mut self.prev_ref_stale, tidx);
            refined += 1;
        }
        if refined > 0 {
            self.patch_tile_count(num_changed + refined);
        }
    }

    /// Send the high frequencies that a tile lacks, or the tile at full resolution.
    fn sharpen_tile(
        &mut self,
        bgra: &[u8],
        policy: &TilePolicy<'_>,
        (tx, ty, x0, y0, tw, th, tidx): DirtyTile,
        tail: &mut PacketTail,
    ) {
        let track = &mut self.tiles[tidx];
        let (reference, width) = (&mut self.ref_bgra, self.width);
        let out = &mut self.scratch_packet;
        tail.begin_tile(tx, ty, out);
        track.fidelity = if let Some(late) = self.spectral_pending.remove(&tidx) {
            emit_and_reconstruct_spectral_hf_tile(&late, tw, th, reference, width, x0, y0, out);
            TileFidelity::FullDct {
                q: late.quality.max(74),
                scc: late.is_scc,
            }
        } else {
            let scc = track.fidelity.is_scc_hint();
            write_fullres_dct_refinement_tile(
                reference,
                bgra,
                width,
                x0,
                y0,
                tw,
                th,
                scc,
                policy.allow_aq,
                policy.quant.0,
                policy.quant.1,
                out,
            );
            TileFidelity::FullDct {
                q: policy.quality,
                scc,
            }
        };
        track.motion_streak = 0;
        tail.used_lossy = true;
    }

    /// Make a tile exact.
    fn finish_tile(
        &mut self,
        bgra: &[u8],
        (tx, ty, x0, y0, tw, th, tidx): DirtyTile,
        tail: &mut PacketTail,
        residuals: &mut Vec<u8>,
    ) {
        let (reference, width) = (&mut self.ref_bgra, self.width);
        let out = &mut self.scratch_packet;
        tail.begin_tile(tx, ty, out);
        let mode_pos = out.len();
        let row_cache = &mut tail.row_cache;
        write_lossless_refinement_tile(
            reference, bgra, width, x0, y0, tw, th, row_cache, residuals, out,
        );
        if (tw, th) == (TILE_SIZE, TILE_SIZE) && is_cacheable_lossless_mode(out[mode_pos]) {
            self.tile_cache.insert_fb(reference, width, x0, y0, true);
        }
        self.spectral_pending.remove(&tidx);
        self.tiles[tidx].fidelity = TileFidelity::Lossless;
        self.tiles[tidx].motion_streak = 0;
    }
}

/// Where the packet stands after the tiles that changed.
struct PacketTail {
    used_lossy: bool,
    row_cache: RowColorCache,
}

impl PacketTail {
    fn begin_tile(&mut self, tx: usize, ty: usize, packet: &mut Vec<u8>) {
        self.row_cache.advance_tile(tx as u32, ty as u32);
        packet.extend_from_slice(&(tx as u16).to_le_bytes());
        packet.extend_from_slice(&(ty as u16).to_le_bytes());
    }
}
