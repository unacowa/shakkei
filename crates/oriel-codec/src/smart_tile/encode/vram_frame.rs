//! A frame in video memory, start to end: scan, choose, encode on the GPU, pack.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::pool;
use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::compression::{compress_packet_adaptive, compress_packet_parallel};
use crate::smart_tile::encode::lossless::write_lossless_tile_extracted;
use crate::smart_tile::encode::picture::PictureTile;
use crate::smart_tile::encode::plane::encode_plane_packed;
use crate::smart_tile::encode::screen::{classify_cpu_tile, write_solid_tile, CPU_SCAN_SCC};
use crate::smart_tile::encode::track::{
    remap_tiles_preserve_overlap, TileFidelity, TileTrack, FULL_SCREEN_VIDEO_WINDOW,
    MOTION_STREAK_THRESHOLD, MOTION_WINDOW, RESIZE_CONGESTED_QUALITY, RESIZE_LOSSY_WINDOW,
    SPECTRAL_BURST_MIN_TILES,
};
use crate::smart_tile::encode::vram_pack::{
    pack_vram_rows, pack_vram_tiles, PackEffects, VramPackInput,
};
use crate::smart_tile::encode::{EncodeFrameStats, SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, FLAG_FRAME_MV, FLAG_KEYFRAME, FLAG_PREV_REF, FLAG_RESIZE_OVERLAP,
    FLAG_TILE_AQ, MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_CACHE_HIT, MODE_FLAG_LOCAL_MV, MODE_MV_SKIP, PACKET_VERSION, TILE_SIZE,
};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
use crate::smart_tile::{rans, use_gpu, vram};

/// Moves the speed of a scroll is taken from.
const SCROLL_SPEED_MOVES: usize = 4;

/// Once a fast scroll slows down, this many of its blurred tiles get sharp per frame.
const SHARPEN_TILES_PER_FRAME: usize = 250;

/// Fewer changed tiles than this are never sent as an H.264 picture.
const H264_MIN_TILES: usize = 64;

impl SmartTilePacket {
    /// This packet appended to the picture of the same frame, if there is one.
    fn behind(self, picture: Option<Self>) -> Self {
        let Some(mut whole) = picture else {
            return self;
        };
        whole.payload.extend_from_slice(&self.payload);
        whole.dirty_tiles += self.dirty_tiles;
        whole
    }
}

impl SmartTileEncoder {
    /// Encode a GPU-resident `GpuTextureFrame` (`Dmabuf` window) directly in VRAM without copying
    /// full window framebuffers to CPU memory. Falls back to `read_to_cpu_bgra` only if GPU
    /// compute is disabled (`FORCE_DISABLE_GPU`) or VRAM allocation fails.
    pub fn encode_gpu_texture(
        &mut self,
        frame: &vram::GpuTextureFrame,
        quality: u8,
    ) -> Result<SmartTilePacket> {
        let width = frame.width;
        let height = frame.height;
        if width == 0 || height == 0 {
            bail!("empty GpuTextureFrame");
        }
        if !use_gpu() {
            self.vram_resident = false;
            self.vram_state = None;
            let cpu_bgra = frame
                .read_to_cpu_bgra()
                .context("failed to read GpuTextureFrame for CPU fallback")?;
            return Ok(self.encode(width, height, &cpu_bgra, quality));
        }

        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let total_tiles = cols * rows;
        let now = self.now();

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

        let mut is_keyframe = width != old_w
            || height != old_h
            || self.tiles.len() != total_tiles
            || self.picture_lost;

        // `cur_buf` only holds the previous frame's source if the last frame was VRAM-encoded too.
        let cur_holds_prev_source = self.vram_resident;

        if self.vram_state.is_none() {
            self.vram_state = Some(Box::new(vram::VramWindowState::new(Arc::clone(
                &frame.engine,
            ))));
        }

        if is_keyframe {
            // The overlap of the old frame may be kept.
            self.flush_h264_reference();
        }
        let reference_lost = std::mem::take(&mut self.picture_lost);

        if !is_keyframe && !self.vram_resident {
            let expected_len = (width as usize) * (height as usize) * 4;
            if self.ref_bgra.len() == expected_len {
                if !self
                    .vram_state
                    .as_mut()
                    .unwrap()
                    .upload_ref_bgra(width, height, &self.ref_bgra)
                {
                    is_keyframe = true;
                }
            } else {
                is_keyframe = true;
            }
        }

        let quality = quality.clamp(20, 95);
        let lossy_keyframe = is_keyframe
            && is_resize
            && (self.resizing || rapid_resize || quality <= RESIZE_CONGESTED_QUALITY);

        let preserve_overlap = is_resize
            && !reference_lost
            && self.vram_resident
            && self
                .vram_state
                .as_mut()
                .unwrap()
                .resize_preserve_overlap(width, height);

        if is_keyframe {
            self.width = width;
            self.height = height;
            if preserve_overlap {
                self.tiles = remap_tiles_preserve_overlap(&self.tiles, old_w, old_h, width, height);
            } else {
                self.tiles.clear();
                self.tiles.resize(total_tiles, TileTrack::default());
                self.tile_cache.clear();
            }
            if !lossy_keyframe {
                self.in_half_res = false;
                self.in_quarter_res = false;
            }
            self.no_scroll_streak = 0;
            self.full_screen_video_streak = 0;
            self.last_full_screen_motion = None;
            self.spectral_pending.clear();
        }
        self.vram_stage1_bytes_per_tile = 0;
        if is_keyframe {
            // A new decoder may start here.
            self.h264_job = None;
            self.h264 = None;
            self.h264_half = None;
            self.h264_tiles.clear();
        }
        // Release any CPU-side full-frame buffers once VRAM-resident.
        if !self.ref_bgra.is_empty() {
            self.ref_bgra = Vec::new();
        }
        if !self.prev_ref_bgra.is_empty() {
            self.prev_ref_bgra = Vec::new();
        }
        if !self.source_bgra.is_empty() {
            self.source_bgra = Vec::new();
        }
        self.vram_resident = true;

        // VRAM scroll summaries cost < 0.08ms inside Pass 1; always probe so a preceding
        // non-scroll animation (e.g. streaming agent pane) never disables scroll detection.
        let probe_scroll = !is_keyframe;
        // The scan reads the reference for the fast path, but it may still lack H.264 pictures.
        let enable_fast_ui =
            !is_keyframe && !self.in_half_res && !self.in_quarter_res && self.h264_tiles.is_empty();
        let force_all_dirty = is_keyframe && !preserve_overlap;

        let vram_state = self.vram_state.as_mut().unwrap();
        vram_state.strict_scroll = self.h264_enabled;
        vram_state.expect_picture = self
            .last_picture
            .filter(|t| !is_keyframe && now.duration_since(*t) < MOTION_WINDOW)
            .map(|_| self.in_fast_scroll);
        if !self.h264_tiles.is_empty() {
            vram_state.mark_reference_stale();
        }
        let t_start = Instant::now();
        let Some((scan_words_slice, gpu_scroll_mv, fast_extract_slice)) = self
            .vram_state
            .as_mut()
            .unwrap()
            .ingest_and_scan(frame, force_all_dirty, probe_scroll, enable_fast_ui)
        else {
            self.vram_resident = false;
            self.vram_state = None;
            let cpu_bgra = frame
                .read_to_cpu_bgra()
                .context("failed to read GpuTextureFrame after VRAM scan failure")?;
            return Ok(self.encode(width, height, &cpu_bgra, quality));
        };

        // Owned copies: `self` is needed again before the scan's last use.
        let scan_words_slice = scan_words_slice.to_vec();
        let fast_extract_slice = fast_extract_slice.to_vec();
        let vram_state = self.vram_state.as_mut().unwrap();
        // A small change, such as a scroll bar appearing, does not end a scroll.
        if gpu_scroll_mv.is_some()
            || (vram_state.holds_previous_frame()
                && scan_words_slice
                    .iter()
                    .step_by(2)
                    .filter(|&&flags| flags & vram::SCAN_FLAG_SRC_CHANGED != 0)
                    .count()
                    < 12)
        {
            vram_state.hold_frame(frame);
        }
        let t_scanned = Instant::now();
        self.scan_took = t_scanned.duration_since(t_start);
        self.detail_pending = false;
        // Without a move, a fast scroll goes on: one of its frames may share too little with the
        // one before.
        // A move after a skipped frame is longer, not faster.
        let frames = self.last_vram_frame.replace(now).map_or(1.0, |last| {
            (now.duration_since(last).as_secs_f32() * 60.0).clamp(1.0, 6.0)
        });
        // An app moves by uneven steps even when the fingers do not, so one step is no speed.
        if frames >= 6.0 {
            self.recent_moves.clear();
        }
        if let Some((dx, dy)) = gpu_scroll_mv {
            self.recent_moves.truncate(SCROLL_SPEED_MOVES - 1);
            let distance = f32::from(dx.unsigned_abs().max(dy.unsigned_abs()));
            self.recent_moves.push_front((distance, frames));
        }
        let min_speed = self.half_size_scroll.unwrap_or(f32::INFINITY);
        let fast_scroll = self.h264_enabled
            && !is_keyframe
            && width as u64 * height as u64 >= self.half_size_min_pixels
            && gpu_scroll_mv.map_or(self.in_fast_scroll, |_| {
                let (distance, frames) = self
                    .recent_moves
                    .iter()
                    .fold((0.0, 0.0), |sum, m| (sum.0 + m.0, sum.1 + m.1));
                let speed = distance / frames;
                if self.in_fast_scroll {
                    speed >= min_speed / 2.0
                } else {
                    speed >= min_speed && self.recent_moves.len() == SCROLL_SPEED_MOVES
                }
            });
        let mut dirty_tiles = Vec::new();
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (height - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let tidx = ty * cols + tx;
                let flags = scan_words_slice[tidx * 2];
                let solid_px = scan_words_slice[tidx * 2 + 1];
                // Lossy tiles never match their DCT reference; judge them by source changes only.
                let dirty_flag = if cur_holds_prev_source && self.tiles[tidx].is_lossy() {
                    vram::SCAN_FLAG_SRC_CHANGED
                } else {
                    vram::SCAN_FLAG_DIRTY
                };
                let dirty = force_all_dirty || (flags & dirty_flag) != 0;
                if dirty {
                    let strong = is_keyframe
                        || !cur_holds_prev_source
                        || (flags & vram::SCAN_FLAG_STRONG_MOTION) != 0;
                    let tr = &mut self.tiles[tidx];
                    if is_keyframe {
                        tr.motion_streak = 0;
                    } else if !strong && !tr.is_dct() && tr.motion_streak < MOTION_STREAK_THRESHOLD
                    {
                        // Subtle +/-1..5 change on a static/UI tile (e.g. YouTube ambient glow):
                        // do not escalate into continuous video motion streak. Active video tiles
                        // keep their streak across dark/slow scenes so they never explode into
                        // expensive CPU lossless readback/encoding mid-video.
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
                    dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx, flags, solid_px));
                } else if let Some(prev_t) = self.tiles[tidx].last_change {
                    if now.duration_since(prev_t) > MOTION_WINDOW {
                        self.tiles[tidx].motion_streak = 0;
                    }
                }
            }
        }

        let can_scroll = !is_keyframe && dirty_tiles.len() >= 12;
        if !can_scroll {
            self.no_scroll_streak = 0;
        }
        let frame_mv = if can_scroll && probe_scroll {
            gpu_scroll_mv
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
        // A picture costs the same however little of it changes, so it only pays for a large part.
        // It has no alpha: tiles at the translucent edge of a window go into a packet behind it.
        let opaque = |t: &(usize, usize, u32, u32, u32, u32, usize, u32, u32)| {
            (t.7 & vram::SCAN_FLAG_OPAQUE) != 0
        };
        let num_opaque = dirty_tiles.iter().filter(|t| opaque(t)).count();
        let as_picture = self.h264_enabled
            && !is_keyframe
            && !self.resizing
            && (frame_mv.is_none() || fast_scroll)
            && num_opaque >= H264_MIN_TILES
            && num_opaque * 4 >= total_tiles;
        self.in_fast_scroll = as_picture && fast_scroll;
        // The picture replaces what would have moved.
        let frame_mv = frame_mv.filter(|_| !self.in_fast_scroll);
        let mut picture = None;
        if as_picture {
            let preview = !self.in_fast_scroll
                && width as u64 * height as u64 >= self.half_size_min_pixels
                && self.preview_after.is_some_and(|after| {
                    self.last_picture
                        .is_none_or(|t| now.duration_since(t) >= after)
                });
            let goes_on = self
                .last_picture
                .replace(now)
                .is_some_and(|t| now.duration_since(t) < MOTION_WINDOW);
            self.detail_pending = preview;
            let half_size = self.in_fast_scroll || preview;
            let (shown, rest): (Vec<_>, Vec<_>) = dirty_tiles
                .iter()
                .copied()
                .partition(|t| half_size || opaque(t));
            // A picture of the full size has no tiles that keep their alpha.
            if (!half_size && self.h264_tiles.contains(&PictureTile::KeepsAlpha))
                || rest.iter().any(|t| {
                    self.h264_tiles
                        .get(t.6)
                        .is_some_and(|&t| t != PictureTile::Absent)
                })
            {
                self.flush_h264_reference();
                if self.picture_lost {
                    return self.encode_gpu_texture(frame, quality);
                }
            }
            let shown = shown.iter().map(|t| {
                let kind = if opaque(t) {
                    PictureTile::Opaque
                } else {
                    PictureTile::KeepsAlpha
                };
                (t.6, kind)
            });
            // Nothing may follow in the same packet, or refer to the picture right away.
            let background = self.background_pictures && goes_on && !preview && rest.is_empty();
            match self.encode_h264_picture(shown, quality, half_size, background) {
                Ok(packet) if rest.is_empty() => return Ok(packet),
                Ok(packet) => {
                    picture = Some(packet);
                    dirty_tiles = rest;
                }
                Err(e) => {
                    self.disable_h264(&e);
                    return self.encode_gpu_texture(frame, quality);
                }
            }
        }
        // The tiles behind a picture only need themselves in the reference.
        if picture.is_none() {
            self.flush_h264_reference();
            if self.picture_lost {
                return self.encode_gpu_texture(frame, quality);
            }
        }
        // Count active video tiles (used to distinguish single-frame bursts from continuous video).
        let active_video_count = if !is_keyframe {
            dirty_tiles
                .iter()
                .filter(|&&(_, _, _, _, _, _, tidx, _, _)| {
                    self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                })
                .count()
        } else {
            0
        };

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
        let enable_local_mv =
            !is_keyframe && frame_mv.is_none() && massive_motion && picture.is_none();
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

        if !is_hidpi || !allow_scaled_dct {
            self.in_quarter_res = false;
        } else if quality <= 28 {
            self.in_quarter_res = true;
        } else if quality >= 40 {
            self.in_quarter_res = false;
        }
        let prefer_quarter_res = self.in_quarter_res;

        let scale: u32 = if prefer_quarter_res {
            4
        } else if prefer_half_res {
            2
        } else {
            1
        };
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);

        // Append settled lossy tiles (Stage-1 fast Q80 Full-Res de-blur + Stage-2 lossless lock-in)
        // so static UI/images loaded beside a playing video sharpen rapidly without pausing video.
        let num_changed = dirty_tiles.len();
        let has_active_video_tiles = !is_keyframe
            && dirty_tiles.iter().any(|&(_, _, _, _, _, _, tidx, _, _)| {
                self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
            });
        let allow_single_frame_scaled = full_screen_video && !has_active_video_tiles;
        // Allow large bursts of newly-strong tiles (e.g. expanding/maximizing a video or a hard
        // scene cut covering >= 64 fresh tiles) to enter lossy DCT immediately instead of dumping
        // 1+ MB of CPU lossless readback tiles while another region of the video is already playing.
        let new_strong_tiles = if has_active_video_tiles {
            dirty_tiles
                .iter()
                .filter(|&&(_, _, _, _, _, _, tidx, sflags, _)| {
                    self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                        && (!cur_holds_prev_source || (sflags & vram::SCAN_FLAG_STRONG_MOTION) != 0)
                })
                .count()
        } else {
            0
        };
        let allow_single_frame_lossy =
            massive_motion && (!has_active_video_tiles || new_strong_tiles >= 64);
        let mut num_settled_s1 = 0usize;
        let mut num_settled_s2 = 0usize;
        if !is_keyframe && picture.is_none() && (quality > 28 || num_changed < 120) {
            let (s1_refine, s2_refine) =
                Self::settled_refine_candidates(&self.tiles, cols, rows, quality, now);
            for (tx, ty, tidx) in s1_refine {
                let x0 = (tx as u32) * TILE_SIZE;
                let y0 = (ty as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let flags = scan_words_slice[tidx * 2];
                let solid_px = scan_words_slice[tidx * 2 + 1];
                dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx, flags, solid_px));
                num_settled_s1 += 1;
            }
            for (tx, ty, tidx) in s2_refine {
                let x0 = (tx as u32) * TILE_SIZE;
                let y0 = (ty as u32) * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let flags = scan_words_slice[tidx * 2];
                let solid_px = scan_words_slice[tidx * 2 + 1];
                dirty_tiles.push((tx, ty, x0, y0, tw, th, tidx, flags, solid_px));
                num_settled_s2 += 1;
            }
        }
        let settled_s1_end = num_changed + num_settled_s1;
        let settled_total = num_settled_s1 + num_settled_s2;

        let allow_aq = scale == 1 && !is_keyframe && quality < 82;
        let dirty_tile_count = dirty_tiles.len();
        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        let mut pkt_flags = 0u8;
        if is_keyframe {
            pkt_flags |= FLAG_KEYFRAME;
        }
        if preserve_overlap {
            pkt_flags |= FLAG_RESIZE_OVERLAP;
        }
        if frame_mv.is_some() {
            pkt_flags |= FLAG_FRAME_MV;
        }
        if allow_aq {
            pkt_flags |= FLAG_TILE_AQ;
        }
        self.scratch_packet.push(pkt_flags);
        self.scratch_packet.push(quality);
        self.scratch_packet.push(0); // 0 copy rects
        if let Some((mv_dx, mv_dy)) = frame_mv {
            self.scratch_packet.extend_from_slice(&mv_dx.to_le_bytes());
            self.scratch_packet.extend_from_slice(&mv_dy.to_le_bytes());
        }
        self.scratch_packet
            .extend_from_slice(&(dirty_tile_count as u32).to_le_bytes());

        // Single-pass Fast-UI path: when `1..=FAST_UI_MAX_TILES` lossless UI/cursor tiles changed,
        // Pass 1 already extracted their `(cur, ref)` pixels into `fast_extract_slice`, so we skip
        // the second synchronous `execute_encode_pass` + `dev.poll` roundtrip completely and commit
        // `cur -> ref` asynchronously on the GPU queue!
        let can_fast_ui = enable_fast_ui
            && !dirty_tiles.is_empty()
            && dirty_tiles.len() <= vram::FAST_UI_MAX_TILES
            && frame_mv.is_none()
            && !massive_motion
            && dirty_tiles
                .iter()
                .all(|&(_, _, _, _, _, _, tidx, sflags, _)| {
                    let wants_lossy = self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD;
                    let is_solid = (sflags & vram::SCAN_FLAG_SOLID) != 0;
                    let slot_plus1 = ((sflags >> 8) & 0xFF) as usize;
                    !wants_lossy
                        && (is_solid
                            || (slot_plus1 > 0 && slot_plus1 * 32768 <= fast_extract_slice.len()))
                });

        if can_fast_ui {
            let mut commit_rects = Vec::with_capacity(dirty_tiles.len());
            let mut recon_scatter_rects = Vec::new();
            let mut recon_scatter_pixels = Vec::new();
            let mut row_cache = RowColorCache::new();
            let mut fast_used_lossy = false;
            for &(tx, ty, x0, y0, tw, th, tidx, sflags, solid_px) in &dirty_tiles {
                self.spectral_pending.remove(&tidx);
                row_cache.advance_tile(tx as u32, ty as u32);
                self.scratch_packet
                    .extend_from_slice(&(tx as u16).to_le_bytes());
                self.scratch_packet
                    .extend_from_slice(&(ty as u16).to_le_bytes());
                if (sflags & vram::SCAN_FLAG_SOLID) != 0 {
                    write_solid_tile(
                        solid_px,
                        (sflags & vram::SCAN_FLAG_OPAQUE) != 0,
                        &mut row_cache,
                        &mut self.scratch_packet,
                    );
                    self.tiles[tidx].fidelity = TileFidelity::Lossless;
                    commit_rects.push(vram::TileRect { x0, y0, tw, th });
                } else {
                    let slot = (((sflags >> 8) & 0xFF) as usize) - 1;
                    let ex_base = slot * 32768;
                    let cur_tile = &fast_extract_slice[ex_base..ex_base + 16384];
                    let ref_tile = &fast_extract_slice[ex_base + 16384..ex_base + 32768];
                    if tw == TILE_SIZE
                        && th == TILE_SIZE
                        && self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                    {
                        if let Some(slot) = self.tile_cache.lookup_tile64(cur_tile) {
                            self.scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                            self.scratch_packet.extend_from_slice(&slot.to_le_bytes());
                            self.tiles[tidx].fidelity = TileFidelity::Lossless;
                            commit_rects.push(vram::TileRect { x0, y0, tw, th });
                            continue;
                        }
                    }
                    let mode_pos = self.scratch_packet.len();
                    let (cflags, _) = classify_cpu_tile(cur_tile, 64, 0, 0, tw, th);
                    if let Some((ramp_lossy, ramp_recon)) = write_lossless_tile_extracted(
                        cur_tile,
                        ref_tile,
                        tw,
                        th,
                        false,
                        (cflags & CPU_SCAN_SCC) != 0 && quality > 28,
                        &mut row_cache,
                        &mut self.scratch_packet,
                    ) {
                        self.tiles[tidx].fidelity = if ramp_lossy {
                            TileFidelity::TextRamp
                        } else {
                            TileFidelity::Lossless
                        };
                        fast_used_lossy |= ramp_lossy;
                        recon_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                        recon_scatter_pixels.extend_from_slice(&ramp_recon);
                    } else {
                        if tw == TILE_SIZE
                            && th == TILE_SIZE
                            && is_cacheable_lossless_mode(self.scratch_packet[mode_pos])
                        {
                            self.tile_cache.insert_tile64(cur_tile, true);
                        }
                        self.tiles[tidx].fidelity = TileFidelity::Lossless;
                        commit_rects.push(vram::TileRect { x0, y0, tw, th });
                    }
                }
            }
            let vs = self.vram_state.as_mut().unwrap();
            vs.commit_cur_to_ref_tiles(&commit_rects);
            if !recon_scatter_rects.is_empty() {
                vs.scatter_recon_tiles(&recon_scatter_rects, &recon_scatter_pixels);
            }
            self.last_stats = EncodeFrameStats {
                extract_tiles: dirty_tile_count,
                ..EncodeFrameStats::default()
            };
            let payload = compress_packet_adaptive(&self.scratch_packet, fast_used_lossy);
            return Ok(SmartTilePacket {
                is_keyframe: false,
                used_lossy: fast_used_lossy,
                had_copy_rect: false,
                dirty_tiles: dirty_tile_count,
                payload,
            }
            .behind(picture));
        }

        // Where a fast scroll's pictures of half the size have moved to.
        let is_half = |t: &TileTrack| matches!(t.fidelity, TileFidelity::HalfDct { .. });
        let blurred: Vec<bool> = if self.h264_half.is_some() && self.tiles.iter().any(is_half) {
            self.tiles.iter().map(is_half).collect()
        } else {
            Vec::new()
        };
        let comes_from_blurred = |x0: u32, y0: u32, tw: u32, th: u32| {
            let Some((dx, dy)) = frame_mv.filter(|_| !blurred.is_empty()) else {
                return false;
            };
            let (x, y) = (x0 as i32 - dx as i32, y0 as i32 - dy as i32);
            if x < 0 || y < 0 || x as u32 + tw > width || y as u32 + th > height {
                return false;
            }
            let last = |at: i32, len: u32| (at as u32 + len - 1) / TILE_SIZE;
            (y as u32 / TILE_SIZE..=last(y, th)).any(|ty| {
                (x as u32 / TILE_SIZE..=last(x, tw))
                    .any(|tx| blurred[ty as usize * cols + tx as usize])
            })
        };
        let mut sharpened = 0usize;

        let mut cmds = Vec::with_capacity(dirty_tile_count);
        let mut num_lossy_opaque = 0usize;
        let mut num_extract = 0usize;
        let mut num_partial_border = 0usize;
        let mut next_q_word_offset = 0u32;
        for (i, &(_tx, _ty, x0, y0, tw, th, tidx, sflags, _solid_px)) in
            dirty_tiles.iter().enumerate()
        {
            let is_opaque = (sflags & vram::SCAN_FLAG_OPAQUE) != 0;
            let is_solid = (sflags & vram::SCAN_FLAG_SOLID) != 0;
            let is_scc_raw = (sflags & vram::SCAN_FLAG_SCC) != 0;
            // Sustained video motion (streak >= 4) inside a Half-Res video should not flip to
            // Full-Res SCC, which creates a visible 64x64 Half-Res/Full-Res checkerboard.
            // Require >= 2 cardinal neighbors also at streak >= 4 so stray animated UI tiles
            // completely outside the video (e.g. hover/ambient glow/cursor) keep Full-Res SCC!
            let inside_video_interior =
                frame_mv.is_none() && self.tiles[tidx].motion_streak >= 4 && {
                    let mut n = 0u8;
                    if _tx > 0 && self.tiles[tidx - 1].motion_streak >= 4 {
                        n += 1;
                    }
                    if _tx + 1 < cols && self.tiles[tidx + 1].motion_streak >= 4 {
                        n += 1;
                    }
                    if _ty > 0 && self.tiles[tidx - cols].motion_streak >= 4 {
                        n += 1;
                    }
                    if _ty + 1 < rows && self.tiles[tidx + cols].motion_streak >= 4 {
                        n += 1;
                    }
                    n >= 2
                };
            let is_scc = is_scc_raw && !inside_video_interior;
            // On VRAM GPU, avoid reading back massive full-window batches (e.g. Chromium tab
            // switches, photo-page scrolls, or large video starts > 64 tiles) to a single CPU
            // thread (1-2 MB lossless bursts that stall tab switches and starve audio). Small and
            // medium flat-UI updates (`<= 64` tiles) keep instant lossless Palette / TextRamp.
            let scc_exempt_lossy = is_scc
                && !lossy_keyframe
                && !self.resizing
                && quality > 28
                && if frame_mv.is_some() {
                    num_changed <= 24
                } else {
                    num_changed <= 64 && self.tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD
                };
            let is_strong = is_keyframe
                || !cur_holds_prev_source
                || (sflags & vram::SCAN_FLAG_STRONG_MOTION) != 0;
            // During massive bursts (>= 120 dirty tiles) or congested full-screen video
            // (quality <= 28, or >= 64 non-streak dirty tiles), keep non-strong dirty tiles on
            // the GPU lossy path instead of falling back to 4+ KB/tile lossless Golomb-Rice
            // (which caused 1.2-1.6 MB spikes and starved audio at quality=22). Small ambient-glow
            // and single-frame UI updates stay lossless, and idle refresh still restores lossless.
            let massive_lossy_burst = num_changed >= 120
                && ((allow_single_frame_lossy && num_changed >= 240)
                    || quality <= 28
                    || (full_screen_video && new_strong_tiles >= 64));
            let wants_lossy = !is_solid
                && !scc_exempt_lossy
                && if is_keyframe {
                    lossy_keyframe
                } else {
                    i < num_changed
                        && (self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                            || (allow_single_frame_lossy && is_strong)
                            || massive_lossy_burst)
                };

            let in_video_cluster = self.tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD && {
                let mut n = 0u8;
                if _tx > 0 && self.tiles[tidx - 1].motion_streak >= MOTION_STREAK_THRESHOLD {
                    n += 1;
                }
                if _tx + 1 < cols && self.tiles[tidx + 1].motion_streak >= MOTION_STREAK_THRESHOLD {
                    n += 1;
                }
                if _ty > 0 && self.tiles[tidx - cols].motion_streak >= MOTION_STREAK_THRESHOLD {
                    n += 1;
                }
                if _ty + 1 < rows
                    && self.tiles[tidx + cols].motion_streak >= MOTION_STREAK_THRESHOLD
                {
                    n += 1;
                }
                n >= 2
            };
            let tile_scaled_ok = lossy_keyframe
                || self.resizing
                || allow_single_frame_scaled
                || in_video_cluster
                || (quality <= 28 && num_changed >= 120);
            let force_fullres = wants_lossy && scale > 1 && !tile_scaled_ok;

            let mut cflags = 0u32;
            if wants_lossy {
                cflags |= vram::CMD_FLAG_WANTS_LOSSY;
            }
            if is_opaque {
                cflags |= vram::CMD_FLAG_OPAQUE;
            }
            if is_solid {
                cflags |= vram::CMD_FLAG_SOLID;
            }
            if is_keyframe {
                cflags |= vram::CMD_FLAG_INTRA_ONLY;
            }
            let emit_scc = is_scc
                && (frame_mv.is_some()
                    || (!in_video_cluster
                        && !(full_screen_video && self.full_screen_video_streak >= 2)));
            if emit_scc {
                cflags |= vram::CMD_FLAG_SCC;
            }
            if force_fullres {
                cflags |= vram::CMD_FLAG_FORCE_FULLRES;
            }
            if wants_lossy && !is_keyframe && frame_mv.is_none() {
                let (mut sdx, mut sdy) = self.tiles[tidx].last_mv_hpel;
                if sdx == 0 && sdy == 0 && _tx > 0 {
                    (sdx, sdy) = self.tiles[tidx - 1].last_mv_hpel;
                }
                if sdx == 0 && sdy == 0 && _ty > 0 {
                    (sdx, sdy) = self.tiles[tidx - cols].last_mv_hpel;
                }
                cflags |= ((sdx as u8 as u32) << 16) | ((sdy as u8 as u32) << 24);
            }

            let sb_dirty_mask = (sflags >> 16) as u16;
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            // Only use the CPU 16x16 sub-block masked path when the tile could actually border
            // non-video / static UI. Interior video tiles (all in-bounds cardinal neighbors actively
            // streaming video) have no static UI to protect; keeping them on the GPU batch avoids
            // massive VRAM->CPU readbacks, single-threaded Full-Res DCT spikes (40-65 ms), and
            // Half-Res <-> Full-Res thrashing whenever one sub-block happens not to change.
            let all_neighbors_active_video = self.tiles[tidx].motion_streak
                >= MOTION_STREAK_THRESHOLD
                && (_tx == 0 || self.tiles[tidx - 1].motion_streak >= MOTION_STREAK_THRESHOLD)
                && (_tx + 1 == cols
                    || self.tiles[tidx + 1].motion_streak >= MOTION_STREAK_THRESHOLD)
                && (_ty == 0 || self.tiles[tidx - cols].motion_streak >= MOTION_STREAK_THRESHOLD)
                && (_ty + 1 == rows
                    || self.tiles[tidx + cols].motion_streak >= MOTION_STREAK_THRESHOLD);
            let is_partial_border = !is_keyframe
                && wants_lossy
                && !all_neighbors_active_video
                && !(quality <= 28 && num_changed >= 120)
                && sb_dirty_mask != 0
                && sb_dirty_mask != all_sbs_mask;
            if is_partial_border {
                num_partial_border += 1;
            }
            if i >= num_changed {
                cflags |= vram::CMD_FLAG_NO_MV_SKIP;
            } else if is_opaque && comes_from_blurred(x0, y0, tw, th) {
                sharpened += 1;
                cflags |= if sharpened > SHARPEN_TILES_PER_FRAME {
                    vram::CMD_FLAG_JUST_MOVE
                } else {
                    vram::CMD_FLAG_SHARPEN
                };
            }

            let (batch_idx, extract_idx, q_word_offset) =
                if wants_lossy && is_opaque && !is_partial_border {
                    let eff_scale = if (emit_scc && scale <= 2) || force_fullres {
                        1
                    } else {
                        scale
                    };
                    let q_off = next_q_word_offset;
                    next_q_word_offset += vram::qblocks_words_per_tile(eff_scale) as u32;
                    let b = num_lossy_opaque as u32;
                    num_lossy_opaque += 1;
                    (b, u32::MAX, q_off)
                } else if !wants_lossy && is_solid {
                    (u32::MAX, u32::MAX, 0)
                } else {
                    let e = num_extract as u32;
                    num_extract += 1;
                    (u32::MAX, e, 0)
                };

            cmds.push(vram::VramTileCmd {
                x0,
                y0,
                tw,
                th,
                flags: cflags,
                batch_idx,
                extract_idx,
                q_word_offset,
            });
        }

        let allow_spectral =
            is_single_frame_burst && quality < 82 && num_changed >= SPECTRAL_BURST_MIN_TILES;
        let mut effects = PackEffects::default();
        let mut packed_in_parallel = false;
        let tiles_slice = &mut self.tiles[..];
        let spectral_pending = &mut self.spectral_pending;
        let tile_cache = &mut self.tile_cache;
        let out_buf = &mut self.scratch_packet;
        let parallel_gpu_pack = num_lossy_opaque == dirty_tiles.len()
            && num_extract == 0
            && !allow_spectral
            && num_lossy_opaque >= 64
            && settled_total == 0
            && dirty_tiles.windows(2).all(|w| w[0].1 <= w[1].1);
        let mut chunked_payload: Option<Vec<u8>> = None;

        let t_submit = Instant::now();
        let mut t_gpu_done = t_submit;
        let pass_res = self.vram_state.as_mut().unwrap().execute_encode_pass(
            &cmds,
            num_lossy_opaque,
            num_extract,
            scale,
            allow_spectral,
            allow_aq,
            quality,
            frame_mv,
            enable_local_mv,
            &luma_q,
            &chroma_q,
            |mv_res, qblocks_flat, extract_bytes| {
                t_gpu_done = Instant::now();
                if parallel_gpu_pack {
                    let mut any_lossy = false;
                    let mut any_local_mv = false;
                    for (cmd_idx, cmd) in cmds.iter().enumerate() {
                        let mv_word = mv_res[cmd_idx];
                        if (mv_word & vram::MV_RESULT_SKIP) != 0 {
                            if (mv_word & vram::MV_RESULT_NEAR_SKIP) != 0 {
                                any_lossy = true;
                            }
                            continue;
                        }
                        any_lossy = true;
                        let q_hdr = qblocks_flat[cmd.q_word_offset as usize] as u32;
                        let use_inter = (q_hdr & 1) != 0;
                        if use_inter && (mv_word & 0xFF) as u8 == MODE_FLAG_LOCAL_MV {
                            any_local_mv = true;
                        }
                    }
                    if any_local_mv {
                        out_buf[1] |= FLAG_PREV_REF;
                    }
                    let hdr_bytes = out_buf.as_slice();
                    let num_workers = pool::codec_pool_threads().clamp(2, 6);
                    // Split evenly across distinct tile rows present in `dirty_tiles` so every
                    // band is balanced and maps to a disjoint full-width pixel row band.
                    let mut row_ranges: Vec<(usize, usize, u16)> = Vec::new();
                    let mut ri = 0usize;
                    while ri < dirty_tiles.len() {
                        let cur_ty = dirty_tiles[ri].1;
                        let r_start = ri;
                        while ri < dirty_tiles.len() && dirty_tiles[ri].1 == cur_ty {
                            ri += 1;
                        }
                        row_ranges.push((r_start, ri, cur_ty as u16));
                    }
                    let split = pool::split_balanced(row_ranges.len(), num_workers);
                    let mut bands: Vec<(usize, usize, u16, u16)> = Vec::with_capacity(split.len());
                    for (r0, r1) in split {
                        let s_idx = row_ranges[r0].0;
                        let e_idx = row_ranges[r1 - 1].1;
                        let ty_start = row_ranges[r0].2;
                        let ty_end = row_ranges[r1 - 1].2 + 1;
                        bands.push((s_idx, e_idx, ty_start, ty_end));
                    }
                    let dirty_ref = &dirty_tiles;
                    let cmds_ref = &cmds;
                    if bands.len() >= 2 {
                        let result_slots: Vec<
                            std::sync::Mutex<
                                Option<(
                                    usize,
                                    Vec<u8>,
                                    u16,
                                    u16,
                                    u16,
                                    Vec<(usize, TileFidelity, (i8, i8))>,
                                )>,
                            >,
                        > = (0..bands.len())
                            .map(|_| std::sync::Mutex::new(None))
                            .collect();
                        let jobs: Vec<_> = bands
                            .iter()
                            .enumerate()
                            .zip(result_slots.iter())
                            .map(|((bi, &(s_idx, e_idx, ty_start, ty_end)), slot)| {
                                move || {
                                    let mut raw = Vec::with_capacity(
                                        (e_idx - s_idx).saturating_mul(2048) + 64,
                                    );
                                    if bi == 0 {
                                        raw.extend_from_slice(hdr_bytes);
                                    }
                                    let mut tracks = Vec::with_capacity(e_idx - s_idx);
                                    for cmd_idx in s_idx..e_idx {
                                        let (tx, ty, _x0, _y0, tw, th, tidx, _sflags, _solid) =
                                            dirty_ref[cmd_idx];
                                        let cmd = cmds_ref[cmd_idx];
                                        let mv_word = mv_res[cmd_idx];
                                        raw.extend_from_slice(&(tx as u16).to_le_bytes());
                                        raw.extend_from_slice(&(ty as u16).to_le_bytes());
                                        if (mv_word & vram::MV_RESULT_SKIP) != 0 {
                                            raw.push(MODE_MV_SKIP);
                                            let fid = if (mv_word & vram::MV_RESULT_NEAR_SKIP) != 0
                                            {
                                                TileFidelity::TextRamp
                                            } else {
                                                TileFidelity::Lossless
                                            };
                                            tracks.push((tidx, fid, (0, 0)));
                                            continue;
                                        }
                                        let is_scc_hint = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
                                        let force_fullres =
                                            (cmd.flags & vram::CMD_FLAG_FORCE_FULLRES) != 0;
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
                                        let tile_eff_q =
                                            if allow_aq && eff_scale == 1 && !is_scc_dct {
                                                (quality as i32 + aq_delta as i32).clamp(20, 95)
                                                    as u8
                                            } else {
                                                quality
                                            };
                                        let (mode_inter, mode_intra, scaled_w, scaled_h) =
                                            if is_scc_dct {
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
                                                    _ => (
                                                        MODE_DCT_INTER,
                                                        MODE_DCT_INTRA,
                                                        tw as usize,
                                                        th as usize,
                                                    ),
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
                                        let fid = match eff_scale {
                                            4 => TileFidelity::QuarterDct { scc: is_scc_hint },
                                            2 => TileFidelity::HalfDct { scc: is_scc_hint },
                                            _ => TileFidelity::FullDct {
                                                q: quality.max(tile_eff_q),
                                                scc: is_scc_dct || is_scc_hint,
                                            },
                                        };
                                        let lmv = if use_inter {
                                            raw.push(mode_inter | mv_flag);
                                            if mv_flag == MODE_FLAG_LOCAL_MV {
                                                let ldx = ((mv_word >> 8) & 0xFF) as u8;
                                                let ldy = ((mv_word >> 16) & 0xFF) as u8;
                                                raw.push(ldx);
                                                raw.push(ldy);
                                                (ldx as i8, ldy as i8)
                                            } else {
                                                (0, 0)
                                            }
                                        } else {
                                            raw.push(mode_intra);
                                            (0, 0)
                                        };
                                        if allow_aq && eff_scale == 1 && !is_scc_dct {
                                            raw.push(aq_delta as u8);
                                        }
                                        if is_scc_dct {
                                            raw.push(alpha_cb);
                                            raw.push(alpha_cr);
                                        }
                                        encode_plane_packed(
                                            &qblocks_flat[q_blocks_base..luma_end],
                                            luma_bx,
                                            luma_by,
                                            &mut raw,
                                        );
                                        encode_plane_packed(
                                            &qblocks_flat[luma_end..cb_end],
                                            chroma_bx,
                                            chroma_by,
                                            &mut raw,
                                        );
                                        encode_plane_packed(
                                            &qblocks_flat[cb_end..cr_end],
                                            chroma_bx,
                                            chroma_by,
                                            &mut raw,
                                        );
                                        tracks.push((tidx, fid, lmv));
                                    }
                                    let orig_len = raw.len();
                                    let comp = compress_packet_adaptive(&raw, any_lossy);
                                    *slot.lock().unwrap() = Some((
                                        orig_len,
                                        comp,
                                        (e_idx - s_idx) as u16,
                                        ty_start,
                                        ty_end,
                                        tracks,
                                    ));
                                }
                            })
                            .collect();
                        pool::par_run_scoped(jobs);
                        let mut total_raw = 0usize;
                        let mut chunks = Vec::with_capacity(bands.len());
                        for slot in result_slots {
                            let (orig_len, comp, tile_count, ty_start, ty_end, tracks) =
                                slot.into_inner().unwrap().unwrap();
                            total_raw += orig_len;
                            chunks.push((orig_len, comp, tile_count, ty_start, ty_end));
                            for (tidx, fid, lmv) in tracks {
                                spectral_pending.remove(&tidx);
                                tiles_slice[tidx].fidelity = fid;
                                tiles_slice[tidx].last_mv_hpel = lmv;
                            }
                        }
                        chunked_payload = Some(rans::assemble_chunked_packet(total_raw, &chunks));
                        return (any_lossy, any_local_mv);
                    }
                }
                let input = VramPackInput {
                    dirty_tiles: &dirty_tiles,
                    cmds: &cmds,
                    mv_res,
                    qblocks_flat,
                    extract_bytes,
                    num_changed,
                    settled_s1_end,
                    is_keyframe,
                    lossy_keyframe,
                    resize_active: self.resizing,
                    quality,
                    scale,
                    allow_aq,
                    allow_spectral,
                    prefer_half_res,
                    prefer_quarter_res,
                    allow_single_frame_lossy,
                    allow_single_frame_scaled,
                    luma_q: &luma_q,
                    chroma_q: &chroma_q,
                };
                packed_in_parallel = !(cfg!(test) && self.force_serial_pack)
                    && pack_vram_rows(
                        &input,
                        cols,
                        tiles_slice,
                        spectral_pending,
                        tile_cache,
                        out_buf,
                        &mut effects,
                    );
                if !packed_in_parallel {
                    pack_vram_tiles(
                        &input,
                        0..dirty_tiles.len(),
                        tiles_slice,
                        0,
                        spectral_pending,
                        tile_cache,
                        out_buf,
                        &mut effects,
                    );
                }
                (effects.any_lossy, effects.any_local_mv)
            },
        );

        let (used_lossy, used_local_mv) = pass_res.context("VRAM SmartTile encode pass failed")?;
        let t_packed = Instant::now();

        self.packed_in_parallel = packed_in_parallel;
        if !effects.scatter_rects.is_empty() {
            self.vram_state
                .as_mut()
                .unwrap()
                .scatter_recon_tiles(&effects.scatter_rects, &effects.scatter_pixels);
        }

        if used_local_mv {
            self.scratch_packet[1] |= FLAG_PREV_REF;
        }

        self.last_stats = EncodeFrameStats {
            gpu_tiles: num_lossy_opaque,
            extract_tiles: num_extract,
            partial_border_tiles: num_partial_border,
            settled_tiles: settled_total,
        };
        let payload = chunked_payload
            .unwrap_or_else(|| compress_packet_parallel(&self.scratch_packet, used_lossy));
        let us = |from: Instant, to: Instant| to.duration_since(from).as_micros() as u64;
        tracing::debug!(
            tiles = dirty_tile_count,
            extracted = num_extract,
            raw_bytes = self.scratch_packet.len(),
            packed_in_parallel,
            ?frame_mv,
            scan_us = us(t_start, t_scanned),
            plan_us = us(t_scanned, t_submit),
            gpu_us = us(t_submit, t_gpu_done),
            pack_us = us(t_gpu_done, t_packed),
            compress_us = t_packed.elapsed().as_micros() as u64,
            "encoded VRAM frame"
        );
        Ok(SmartTilePacket {
            is_keyframe,
            used_lossy,
            had_copy_rect: frame_mv.is_some(),
            dirty_tiles: dirty_tile_count,
            payload,
        }
        .behind(picture))
    }
}
