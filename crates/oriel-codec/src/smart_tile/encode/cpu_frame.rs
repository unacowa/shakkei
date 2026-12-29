//! A frame in ordinary memory, start to end.

use std::time::Instant;

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::encode::choose::tile_has_strong_motion;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::gpu_batch::encode_tiles_with_gpu;
use crate::smart_tile::encode::intrabc::IntraBcHashTable;
use crate::smart_tile::encode::lossless::write_lossless_refinement_tile;
use crate::smart_tile::encode::motion::tile_equals;
use crate::smart_tile::encode::refresh::{
    write_fullres_dct_refinement_tile, SETTLED_REFINE_MAX_RAW_BYTES,
};
use crate::smart_tile::encode::scroll::detect_scroll_in_changed_columns;
use crate::smart_tile::encode::spectral::{
    emit_and_reconstruct_spectral_hf_tile, EncoderSpectralTile,
};
use crate::smart_tile::encode::tile::encode_tile_batch;
use crate::smart_tile::encode::track::{
    damaged_tile_mask, remap_tiles_preserve_overlap, TileFidelity, TileTrack,
    FULL_SCREEN_VIDEO_WINDOW, MOTION_STREAK_THRESHOLD, MOTION_WINDOW, RESIZE_CONGESTED_QUALITY,
    RESIZE_LOSSY_WINDOW, SPECTRAL_BURST_MIN_TILES,
};
use crate::smart_tile::encode::{SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, FLAG_CHROMA_444, FLAG_FRAME_MV, FLAG_KEYFRAME, FLAG_PREV_REF,
    FLAG_RESIZE_OVERLAP, FLAG_TILE_AQ, MODE_FLAG_CACHE_HIT, MODE_MV_SKIP, PACKET_VERSION,
    TILE_SIZE,
};
use crate::smart_tile::pixels::{mark_stale, resize_bgra_preserve_overlap, sync_stale_tiles};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
use crate::smart_tile::{apply_test_overrides, snapshot_test_overrides};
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
        let expected_len = (width as usize) * (height as usize) * 4;
        assert_eq!(bgra.len(), expected_len, "BGRA buffer size mismatch");

        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let total_tiles = cols * rows;
        let t_start = Instant::now();
        let now = self.now();

        #[cfg(feature = "gpu-encoder")]
        self.flush_h264_reference();
        #[cfg(feature = "gpu-encoder")]
        if self.vram_resident && width == self.width && height == self.height {
            if let Some(vs) = self.vram_state.as_ref() {
                if let Some(dl_ref) = vs.download_ref_bgra() {
                    self.ref_bgra = dl_ref;
                }
                if self.has_pending_lossless_refresh() {
                    if let Some(dl_cur) = vs.download_cur_bgra() {
                        self.source_bgra = dl_cur;
                        self.source_live = true;
                    }
                }
            }
            self.prev_ref_stale.clear();
            self.source_stale.clear();
            self.vram_resident = false;
            self.vram_state = None;
        }

        let old_w = self.width;
        let old_h = self.height;
        let is_resize = old_w != 0 && old_h != 0 && (width != old_w || height != old_h);
        let rapid_resize = is_resize
            && self
                .last_resize
                .is_some_and(|t| now.duration_since(t) <= RESIZE_LOSSY_WINDOW);
        if is_resize {
            self.last_resize = Some(now);
        }

        let is_keyframe = width != old_w
            || height != old_h
            || self.ref_bgra.len() != expected_len
            || self.tiles.len() != total_tiles;
        #[cfg(feature = "gpu-encoder")]
        let is_keyframe = std::mem::take(&mut self.picture_lost) || is_keyframe;

        let quality = quality.clamp(20, 95);
        let lossy_keyframe = is_keyframe
            && is_resize
            && (self.resizing || rapid_resize || quality <= RESIZE_CONGESTED_QUALITY);

        let old_expected_len = (old_w as usize) * (old_h as usize) * 4;
        let preserve_overlap =
            is_resize && !self.vram_resident && self.ref_bgra.len() == old_expected_len;

        if is_keyframe {
            self.width = width;
            self.height = height;
            self.vram_resident = false;
            #[cfg(feature = "gpu-encoder")]
            {
                self.vram_state = None;
            }
            if preserve_overlap {
                self.ref_bgra =
                    resize_bgra_preserve_overlap(&self.ref_bgra, old_w, old_h, width, height);
                if self.source_live && self.source_bgra.len() == old_expected_len {
                    self.source_bgra = resize_bgra_preserve_overlap(
                        &self.source_bgra,
                        old_w,
                        old_h,
                        width,
                        height,
                    );
                } else {
                    self.source_bgra.clear();
                }
                self.tiles = remap_tiles_preserve_overlap(&self.tiles, old_w, old_h, width, height);
            } else {
                self.ref_bgra.resize(expected_len, 0);
                self.source_bgra.clear();
                self.tiles.clear();
                self.tiles.resize(total_tiles, TileTrack::default());
                self.tile_cache.clear();
            }
            self.prev_ref_stale.clear();
            self.source_stale.clear();
            if !lossy_keyframe {
                self.in_half_res = false;
                self.in_quarter_res = false;
            }
            self.no_scroll_streak = 0;
            self.full_screen_video_streak = 0;
            self.last_full_screen_motion = None;
            self.spectral_pending.clear();
        }
        #[cfg(feature = "gpu-encoder")]
        {
            self.vram_stage1_bytes_per_tile = 0;
        }

        // 1. Identify dirty 64x64 tiles and update per-tile motion streaks.
        let source_valid = (!is_keyframe || preserve_overlap)
            && self.source_live
            && self.source_bgra.len() == expected_len;
        let damaged = damage
            .filter(|_| !is_keyframe)
            .map(|rects| damaged_tile_mask(rects, width, height, cols, rows));
        let force_all_dirty = is_keyframe && !preserve_overlap;
        let mut dirty_tiles = Vec::new();
        let mut tile_strong = vec![false; total_tiles];
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (height - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let tidx = ty * cols + tx;

                // A lossy tile's reference holds a DCT approximation that never equals the source,
                // so compare it against the last lossless source frame instead; otherwise it would be
                // re-encoded (lossy) on every frame for as long as anything else keeps changing.
                let cmp_base = if source_valid && self.tiles[tidx].is_lossy() {
                    &self.source_bgra
                } else {
                    &self.ref_bgra
                };
                let maybe_changed = damaged.as_ref().is_none_or(|mask| mask[tidx]);
                let dirty = force_all_dirty
                    || (maybe_changed && !tile_equals(cmp_base, bgra, width, x0, y0, tw, th));
                if dirty {
                    let strong = is_keyframe
                        || !source_valid
                        || tile_has_strong_motion(&self.source_bgra, bgra, width, x0, y0, tw, th);
                    tile_strong[tidx] = strong;
                    let tr = &mut self.tiles[tidx];
                    if is_keyframe {
                        tr.motion_streak = 0;
                    } else if !strong && !tr.is_dct() && tr.motion_streak < MOTION_STREAK_THRESHOLD
                    {
                        // Subtle +/-1..5 change on a static/UI tile (e.g. YouTube ambient glow):
                        // do not escalate into continuous video motion streak. Active video tiles
                        // keep their streak across dark/slow scenes so they never explode into
                        // expensive lossless tiles mid-video.
                        tr.motion_streak = 1;
                    } else if let Some(prev_t) = tr.last_change {
                        if now.duration_since(prev_t) <= MOTION_WINDOW {
                            tr.motion_streak = tr.motion_streak.saturating_add(1);
                        } else {
                            tr.motion_streak = 1;
                        }
                    } else {
                        tr.motion_streak = 1;
                    }
                    tr.last_change = Some(now);
                    dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx));
                } else if let Some(prev_t) = self.tiles[tidx].last_change {
                    if now.duration_since(prev_t) > MOTION_WINDOW {
                        self.tiles[tidx].motion_streak = 0;
                    }
                }
            }
        }

        let t_scanned = Instant::now();

        // 2. Detect dominant scroll motion vector `(mv_dx, mv_dy)` for per-tile motion compensation.
        //    Unlike global CopyRect, each tile independently tests `(mv_dx, mv_dy)` against an
        //    unmodified snapshot of the previous reference frame, so stationary UI can never be
        //    pulled along while scrolled tiles get 0-byte lossless MV-Skip or small MV-Inter residuals.
        let can_scroll = !is_keyframe && dirty_tiles.len() >= 12;
        if !can_scroll {
            self.no_scroll_streak = 0;
        }
        let should_probe_scroll =
            can_scroll && (self.no_scroll_streak < 3 || self.no_scroll_streak >= 10);

        let frame_mv: Option<(i16, i16)> = if should_probe_scroll {
            let changed = dirty_tiles.iter().fold(
                (width as usize, 0),
                |(start, end), &(_, _, x0, _, tw, _, _)| {
                    (start.min(x0 as usize), end.max((x0 + tw) as usize))
                },
            );
            detect_scroll_in_changed_columns(&self.ref_bgra, bgra, width, height, changed).and_then(
                |op| {
                    let dx = op.dst_x as i32 - op.src_x as i32;
                    let dy = op.dst_y as i32 - op.src_y as i32;
                    if (dx != 0 || dy != 0)
                        && dx >= i16::MIN as i32
                        && dx <= i16::MAX as i32
                        && dy >= i16::MIN as i32
                        && dy <= i16::MAX as i32
                    {
                        Some((dx as i16, dy as i16))
                    } else {
                        None
                    }
                },
            )
        } else {
            None
        };
        if frame_mv.is_some() {
            self.no_scroll_streak = 0;
        } else if can_scroll {
            self.no_scroll_streak = if self.no_scroll_streak >= 10 {
                3
            } else {
                self.no_scroll_streak + 1
            };
        }
        let t_probed = Instant::now();
        // Count active video tiles (used to distinguish single-frame bursts from continuous video).
        let active_video_count = if !is_keyframe {
            dirty_tiles
                .iter()
                .filter(|&&(_, _, _, _, _, _, tidx)| {
                    self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                })
                .count()
        } else {
            0
        };
        // Large motion/scroll/video updates immediately enter fast progressive lossy mode.
        let massive_motion = !is_keyframe && dirty_tiles.len() >= (total_tiles / 12).clamp(12, 48);
        let is_single_frame_burst = active_video_count < 16;
        // Cap single-frame burst DCT quality at Q64 when >= 120 tiles change at once
        // (e.g. scrolling a fully lossless photo page or starting a large video after idle)
        // so Frame 1 is ~2.5x smaller and never starves priority-100 audio; idle refinement
        // restores bit-exact lossless 35-120ms later once motion stops. Never cap sustained
        // video frames, or large HiDPI videos get permanently forced into Half-Res at Q64.
        let quality = if massive_motion && dirty_tiles.len() >= 120 && is_single_frame_burst {
            quality.min(64)
        } else {
            quality
        };
        let enable_local_mv = !is_keyframe && frame_mv.is_none() && massive_motion;
        let is_hidpi = width >= 1600 || height >= 1000;
        let full_screen_video =
            !is_keyframe && frame_mv.is_none() && dirty_tiles.len() * 2 >= total_tiles;
        if full_screen_video {
            if self
                .last_full_screen_motion
                .is_some_and(|t| now.duration_since(t) <= FULL_SCREEN_VIDEO_WINDOW)
            {
                self.full_screen_video_streak = self.full_screen_video_streak.saturating_add(1);
            } else {
                self.full_screen_video_streak = 1;
            }
            self.last_full_screen_motion = Some(now);
        } else {
            self.full_screen_video_streak = 0;
        }
        let allow_scaled_dct = massive_motion || lossy_keyframe;
        let sustained_full_screen_lossy = lossy_keyframe
            || (full_screen_video && (self.resizing || self.full_screen_video_streak >= 2));

        // Congestion-driven half-res (with 2-frame motion hysteresis): keep uncongested scrolling
        // and one-shot UI tab/page switches at crisp full-res, and drop to half-res on sustained
        // full-screen HiDPI video (>= 2 frames) when congested (`quality <= 68`), active resizes,
        // or moderate congestion (`quality <= 56`). Allow exiting back to full-res at `quality >= 74`
        // once bandwidth headroom returns even while full-screen video continues playing.
        if !is_hidpi || !allow_scaled_dct {
            self.in_half_res = false;
        } else if quality <= 56 || (sustained_full_screen_lossy && quality <= 68) {
            self.in_half_res = true;
        } else if (quality >= 74 && !self.resizing && !lossy_keyframe)
            || (quality >= 68 && !sustained_full_screen_lossy)
        {
            self.in_half_res = false;
        }
        let prefer_half_res = self.in_half_res;

        // Under sustained Wi-Fi congestion on large HiDPI video/motion/resize frames, drop to 4x4 quarter-res
        // DCT (6 blocks per 64x64 tile) with hysteresis (enter <= 28, exit >= 40) so we don't
        // oscillate across the quarter-res <-> half-res bandwidth cliff every few frames.
        if !is_hidpi || !allow_scaled_dct {
            self.in_quarter_res = false;
        } else if quality <= 28 {
            self.in_quarter_res = true;
        } else if quality >= 40 {
            self.in_quarter_res = false;
        }
        let prefer_quarter_res = self.in_quarter_res;
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);

        let dirty_tile_count = dirty_tiles.len();
        for &(_, _, _, _, _, _, tidx) in &dirty_tiles {
            self.spectral_pending.remove(&tidx);
        }
        let allow_spectral =
            is_single_frame_burst && quality < 82 && dirty_tile_count >= SPECTRAL_BURST_MIN_TILES;
        let allow_aq = !is_keyframe
            && !prefer_half_res
            && !prefer_quarter_res
            && quality < 82
            && dirty_tile_count >= SPECTRAL_BURST_MIN_TILES;
        let allow_chroma_444 =
            quality >= 85 && !is_keyframe && !prefer_half_res && !prefer_quarter_res;
        let has_active_video_tiles = !is_keyframe
            && dirty_tiles.iter().any(|&(_, _, _, _, _, _, tidx)| {
                self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
            });
        let allow_single_frame_scaled = full_screen_video && !has_active_video_tiles;
        // Once a video region is actively streaming (`has_active_video_tiles`), do NOT let
        // `massive_motion` pull single-frame static UI updates outside the video into lossy DCT.
        let allow_single_frame_lossy = massive_motion && !has_active_video_tiles;
        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        let mut flags = 0u8;
        if is_keyframe {
            flags |= FLAG_KEYFRAME;
        }
        if preserve_overlap {
            flags |= FLAG_RESIZE_OVERLAP;
        }
        if frame_mv.is_some() {
            flags |= FLAG_FRAME_MV;
        }
        if allow_aq {
            flags |= FLAG_TILE_AQ;
        }
        if allow_chroma_444 {
            flags |= FLAG_CHROMA_444;
        }
        self.scratch_packet.push(flags);
        self.scratch_packet.push(quality);
        self.scratch_packet.push(0); // 0 copy rects
        if let Some((mv_dx, mv_dy)) = frame_mv {
            self.scratch_packet.extend_from_slice(&mv_dx.to_le_bytes());
            self.scratch_packet.extend_from_slice(&mv_dy.to_le_bytes());
        }
        self.scratch_packet
            .extend_from_slice(&(dirty_tile_count as u32).to_le_bytes());

        let need_prev_ref = frame_mv.is_some() || enable_local_mv;
        if need_prev_ref {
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
            !need_prev_ref || self.prev_ref_bgra == self.ref_bgra,
            "a changed reference tile was not marked stale"
        );
        for &(_, _, _, _, _, _, tidx) in &dirty_tiles {
            mark_stale(&mut self.prev_ref_stale, tidx);
            mark_stale(&mut self.source_stale, tidx);
        }

        let t_ref_copied = Instant::now();

        // Check Persistent Tile Cache (AV1 Golden-Frame) before encoding: restores previously
        // seen lossless 64x64 tiles (e.g. tab switch back, closed popup/menu) in 7 bytes!
        #[cfg(feature = "gpu-encoder")]
        let mut any_cache_hit = false;
        if !is_keyframe
            && !prefer_half_res
            && !prefer_quarter_res
            && !self.tile_cache.index.is_empty()
        {
            let mut cache_scratch = [0u8; 16384];
            let mut remaining = Vec::with_capacity(dirty_tiles.len());
            for item in dirty_tiles {
                let (tx, ty, x0, y0, tw, th, tidx) = item;
                if tw == TILE_SIZE
                    && th == TILE_SIZE
                    && self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                {
                    if let Some(slot) =
                        self.tile_cache
                            .lookup_fb(bgra, width, x0, y0, &mut cache_scratch)
                    {
                        self.scratch_packet
                            .extend_from_slice(&(tx as u16).to_le_bytes());
                        self.scratch_packet
                            .extend_from_slice(&(ty as u16).to_le_bytes());
                        self.scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                        self.scratch_packet.extend_from_slice(&slot.to_le_bytes());
                        let _ = self.tile_cache.copy_slot_to_fb(
                            slot,
                            &mut self.ref_bgra,
                            width,
                            x0,
                            y0,
                        );
                        self.tiles[tidx].fidelity = TileFidelity::Lossless;
                        self.tiles[tidx].motion_streak = 0;
                        #[cfg(feature = "gpu-encoder")]
                        {
                            any_cache_hit = true;
                        }
                        continue;
                    }
                }
                remaining.push(item);
            }
            dirty_tiles = remaining;
        }

        let num_workers = if dirty_tiles.len() >= 48 && rows >= 4 {
            std::thread::available_parallelism()
                .map(|n| n.get().min(4))
                .unwrap_or(1)
        } else {
            1
        };

        let resize_active = self.resizing;
        let prev_src_full: Option<&[u8]> = if source_valid {
            Some(self.source_bgra.as_slice())
        } else {
            None
        };
        #[cfg(not(feature = "gpu-encoder"))]
        let gpu_encoded: Option<(bool, bool, RowColorCache, Vec<(u32, u32)>)> = None;
        #[cfg(feature = "gpu-encoder")]
        let gpu_encoded = if use_gpu()
            && !is_keyframe
            && !any_cache_hit
            && !allow_spectral
            && !allow_aq
            && !allow_chroma_444
            && !prefer_half_res
            && !prefer_quarter_res
            && dirty_tiles.len() >= gpu::GPU_MIN_BATCH_TILES
        {
            let prev_ref_buf = &mut self.prev_ref_bgra;
            gpu::global_gpu_engine().and_then(|engine| {
                encode_tiles_with_gpu(
                    engine,
                    &mut self.ref_bgra,
                    prev_ref_buf,
                    frame_mv.is_some() || enable_local_mv,
                    prev_src_full,
                    bgra,
                    &mut self.tiles,
                    width,
                    height,
                    &dirty_tiles,
                    quality,
                    resize_active,
                    allow_single_frame_lossy,
                    frame_mv,
                    &luma_q,
                    &chroma_q,
                    &mut self.scratch_packet,
                    || {},
                )
            })
        } else {
            None
        };

        #[cfg(feature = "gpu-encoder")]
        let gpu_batch_window = !is_keyframe
            && !allow_spectral
            && !allow_aq
            && !allow_chroma_444
            && !prefer_half_res
            && !prefer_quarter_res
            && dirty_tiles.len() >= gpu::GPU_MIN_BATCH_TILES;
        #[cfg(not(feature = "gpu-encoder"))]
        let gpu_batch_window = false;
        let allow_var_tx = !prefer_half_res && !prefer_quarter_res && !allow_chroma_444;
        let allow_inter_var_tx = allow_var_tx && !gpu_batch_window;
        let (mut used_lossy, used_local_mv, mut tail_row_cache) =
            if let Some((g_lossy, g_lmv, g_row_cache, g_cached_tiles)) = gpu_encoded {
                for (cx0, cy0) in g_cached_tiles {
                    self.tile_cache
                        .insert_fb(&self.ref_bgra, width, cx0, cy0, true);
                }
                (g_lossy, g_lmv, g_row_cache)
            } else {
                let prev_ref_slice: Option<&[u8]> = if need_prev_ref {
                    Some(self.prev_ref_bgra.as_slice())
                } else {
                    None
                };
                if num_workers > 1 {
                    // Partition dirty tiles by horizontal tile-row bands so each worker owns
                    // a disjoint mutable slice of `self.ref_bgra` and `self.tiles` with zero locks.
                    let rows_per_band = rows.div_ceil(num_workers);
                    let stride = width as usize * 4;
                    let mut band_tiles: Vec<Vec<(usize, usize, u32, u32, u32, u32, usize)>> =
                        vec![Vec::new(); num_workers];
                    for item in dirty_tiles {
                        let band = (item.1 / rows_per_band).min(num_workers - 1);
                        band_tiles[band].push(item);
                    }

                    let mut ref_rem = self.ref_bgra.as_mut_slice();
                    let mut tile_rem = self.tiles.as_mut_slice();
                    let mut band_slices = Vec::with_capacity(num_workers);
                    let mut start_row = 0usize;
                    #[allow(clippy::needless_range_loop)]
                    for band_idx in 0..num_workers {
                        if start_row >= rows {
                            break;
                        }
                        let end_row = ((band_idx + 1) * rows_per_band).min(rows);
                        let y_offset = ((start_row as u32) * TILE_SIZE).min(height);
                        let y_end = ((end_row as u32) * TILE_SIZE).min(height);
                        let px_rows = (y_end - y_offset) as usize;
                        let byte_len = px_rows * stride;
                        let (ref_chunk, next_ref) = ref_rem.split_at_mut(byte_len);
                        ref_rem = next_ref;

                        let tile_len = (end_row - start_row) * cols;
                        let (tile_chunk, next_tiles) = tile_rem.split_at_mut(tile_len);
                        tile_rem = next_tiles;

                        let cur_start_byte = (y_offset as usize) * stride;
                        let cur_chunk = &bgra[cur_start_byte..cur_start_byte + byte_len];
                        let prev_src_chunk =
                            prev_src_full.map(|s| &s[cur_start_byte..cur_start_byte + byte_len]);
                        band_slices.push((
                            ref_chunk,
                            cur_chunk,
                            prev_src_chunk,
                            tile_chunk,
                            y_offset,
                            start_row * cols,
                            std::mem::take(&mut band_tiles[band_idx]),
                        ));
                        start_row = end_row;
                    }

                    let test_overrides = snapshot_test_overrides();
                    let mut band_outputs: Vec<(
                        Vec<u8>,
                        bool,
                        bool,
                        RowColorCache,
                        Vec<(usize, EncoderSpectralTile)>,
                        Vec<(u32, u32)>,
                    )> = Vec::with_capacity(num_workers);
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(num_workers);
                        for (
                            ref_chunk,
                            cur_chunk,
                            prev_src_chunk,
                            tile_chunk,
                            y_offset,
                            tidx_offset,
                            items,
                        ) in band_slices
                        {
                            handles.push(s.spawn(move || {
                                apply_test_overrides(test_overrides);
                                let mut out = Vec::with_capacity(items.len() * 512);
                                let mut local_lossy = false;
                                let mut local_mv_used = false;
                                let mut row_cache = RowColorCache::new();
                                let mut intrabc = Box::new(IntraBcHashTable::new());
                                let mut spectral_out = Vec::new();
                                let mut cache_out = Vec::new();
                                encode_tile_batch(
                                    ref_chunk,
                                    prev_ref_slice,
                                    prev_src_chunk,
                                    cur_chunk,
                                    tile_chunk,
                                    width,
                                    height,
                                    y_offset,
                                    tidx_offset,
                                    &items,
                                    is_keyframe,
                                    lossy_keyframe,
                                    resize_active,
                                    quality,
                                    allow_single_frame_lossy,
                                    allow_spectral,
                                    allow_aq,
                                    allow_var_tx,
                                    allow_inter_var_tx,
                                    allow_chroma_444,
                                    prefer_half_res,
                                    prefer_quarter_res,
                                    allow_single_frame_scaled,
                                    frame_mv,
                                    &luma_q,
                                    &chroma_q,
                                    &mut row_cache,
                                    Some(&mut intrabc),
                                    &mut out,
                                    &mut local_lossy,
                                    &mut local_mv_used,
                                    &mut spectral_out,
                                    &mut cache_out,
                                );
                                (
                                    out,
                                    local_lossy,
                                    local_mv_used,
                                    row_cache,
                                    spectral_out,
                                    cache_out,
                                )
                            }));
                        }
                        for h in handles {
                            band_outputs.push(h.join().expect("SmartTile worker panicked"));
                        }
                    });

                    let mut any_lossy = false;
                    let mut any_local_mv = false;
                    let mut last_cache = RowColorCache::new();
                    for (chunk_out, lossy, lmv, band_cache, band_spectral, band_cached_tiles) in
                        band_outputs
                    {
                        if !chunk_out.is_empty() {
                            last_cache = band_cache;
                        }
                        self.scratch_packet.extend_from_slice(&chunk_out);
                        any_lossy |= lossy;
                        any_local_mv |= lmv;
                        for (tidx, spec) in band_spectral {
                            self.spectral_pending.insert(tidx, spec);
                        }
                        for (cx0, cy0) in band_cached_tiles {
                            self.tile_cache
                                .insert_fb(&self.ref_bgra, width, cx0, cy0, true);
                        }
                    }
                    (any_lossy, any_local_mv, last_cache)
                } else {
                    let mut any_lossy = false;
                    let mut any_local_mv = false;
                    let mut row_cache = RowColorCache::new();
                    let mut intrabc = Box::new(IntraBcHashTable::new());
                    let mut spectral_out = Vec::new();
                    let mut cache_out = Vec::new();
                    encode_tile_batch(
                        &mut self.ref_bgra,
                        prev_ref_slice,
                        prev_src_full,
                        bgra,
                        &mut self.tiles,
                        width,
                        height,
                        0,
                        0,
                        &dirty_tiles,
                        is_keyframe,
                        lossy_keyframe,
                        resize_active,
                        quality,
                        allow_single_frame_lossy,
                        allow_spectral,
                        allow_aq,
                        allow_var_tx,
                        allow_inter_var_tx,
                        allow_chroma_444,
                        prefer_half_res,
                        prefer_quarter_res,
                        allow_single_frame_scaled,
                        frame_mv,
                        &luma_q,
                        &chroma_q,
                        &mut row_cache,
                        Some(&mut intrabc),
                        &mut self.scratch_packet,
                        &mut any_lossy,
                        &mut any_local_mv,
                        &mut spectral_out,
                        &mut cache_out,
                    );
                    for (tidx, spec) in spectral_out {
                        self.spectral_pending.insert(tidx, spec);
                    }
                    for (cx0, cy0) in cache_out {
                        self.tile_cache
                            .insert_fb(&self.ref_bgra, width, cx0, cy0, true);
                    }
                    (any_lossy, any_local_mv, row_cache)
                }
            };

        if used_local_mv {
            self.scratch_packet[1] |= FLAG_PREV_REF;
        }

        let t_tiles = Instant::now();

        // Piggyback 2-stage refinement of settled lossy tiles (e.g. UI/images loaded beside a
        // playing video) so they sharpen rapidly while the video keeps streaming.
        // Note: Stage-2 lossless refinement works regardless of `allow_chroma_444`; only Stage-1
        // 4:2:0 DCT refinement is gated on `!allow_chroma_444`.
        if !is_keyframe && (quality > 28 || dirty_tile_count < 120) {
            let (s1_refine, s2_refine) =
                Self::settled_refine_candidates(&self.tiles, cols, rows, quality, now);
            let run_s1 = !allow_chroma_444 && !s1_refine.is_empty();
            if run_s1 || !s2_refine.is_empty() {
                let raw_start = self.scratch_packet.len();
                let mut refined = 0usize;
                if run_s1 {
                    for &(tx, ty, tidx) in &s1_refine {
                        if self.scratch_packet.len() - raw_start >= SETTLED_REFINE_MAX_RAW_BYTES {
                            break;
                        }
                        tail_row_cache.advance_tile(tx as u32, ty as u32);
                        let x0 = (tx as u32) * TILE_SIZE;
                        let y0 = (ty as u32) * TILE_SIZE;
                        let tw = (width - x0).min(TILE_SIZE);
                        let th = (height - y0).min(TILE_SIZE);
                        self.scratch_packet
                            .extend_from_slice(&(tx as u16).to_le_bytes());
                        self.scratch_packet
                            .extend_from_slice(&(ty as u16).to_le_bytes());
                        if let Some(spec) = self.spectral_pending.remove(&tidx) {
                            emit_and_reconstruct_spectral_hf_tile(
                                &spec,
                                tw,
                                th,
                                &mut self.ref_bgra,
                                width,
                                x0,
                                y0,
                                &mut self.scratch_packet,
                            );
                            self.tiles[tidx].fidelity = TileFidelity::FullDct {
                                q: spec.quality.max(74),
                                scc: spec.is_scc,
                            };
                        } else {
                            let is_scc = self.tiles[tidx].fidelity.is_scc_hint();
                            write_fullres_dct_refinement_tile(
                                &mut self.ref_bgra,
                                bgra,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                                is_scc,
                                allow_aq,
                                &luma_q,
                                &chroma_q,
                                &mut self.scratch_packet,
                            );
                            self.tiles[tidx].fidelity = TileFidelity::FullDct {
                                q: quality,
                                scc: is_scc,
                            };
                        }
                        self.tiles[tidx].motion_streak = 0;
                        used_lossy = true;
                        mark_stale(&mut self.prev_ref_stale, tidx);
                        refined += 1;
                    }
                }
                if !s2_refine.is_empty() {
                    let mut residual_samples =
                        Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
                    for &(tx, ty, tidx) in &s2_refine {
                        if self.scratch_packet.len() - raw_start >= SETTLED_REFINE_MAX_RAW_BYTES {
                            break;
                        }
                        tail_row_cache.advance_tile(tx as u32, ty as u32);
                        let x0 = (tx as u32) * TILE_SIZE;
                        let y0 = (ty as u32) * TILE_SIZE;
                        let tw = (width - x0).min(TILE_SIZE);
                        let th = (height - y0).min(TILE_SIZE);
                        self.scratch_packet
                            .extend_from_slice(&(tx as u16).to_le_bytes());
                        self.scratch_packet
                            .extend_from_slice(&(ty as u16).to_le_bytes());
                        let mode_pos = self.scratch_packet.len();
                        write_lossless_refinement_tile(
                            &mut self.ref_bgra,
                            bgra,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                            &mut tail_row_cache,
                            &mut residual_samples,
                            &mut self.scratch_packet,
                        );
                        if tw == TILE_SIZE
                            && th == TILE_SIZE
                            && is_cacheable_lossless_mode(self.scratch_packet[mode_pos])
                        {
                            self.tile_cache
                                .insert_fb(&self.ref_bgra, width, x0, y0, true);
                        }
                        self.spectral_pending.remove(&tidx);
                        self.tiles[tidx].fidelity = TileFidelity::Lossless;
                        self.tiles[tidx].motion_streak = 0;
                        mark_stale(&mut self.prev_ref_stale, tidx);
                        refined += 1;
                    }
                }
                self.patch_tile_count(dirty_tile_count + refined);
            }
        }

        let t_refined = Instant::now();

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
            tiles = dirty_tile_count,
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
            is_keyframe,
            used_lossy,
            had_copy_rect: frame_mv.is_some(),
            dirty_tiles: dirty_tile_count,
            payload,
        }
    }
}
