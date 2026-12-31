//! A frame in video memory, start to end: scan, choose, encode on the GPU, pack.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::compression::{compress_packet_adaptive, compress_packet_parallel};
use crate::smart_tile::encode::frame::{all_tiles, tile_at, FrameKind, FrameStart, PacketHeader};
use crate::smart_tile::encode::gpu_tile::GpuTilePolicy;
use crate::smart_tile::encode::lossless::write_lossless_tile_extracted;
use crate::smart_tile::encode::picture::PictureTile;
use crate::smart_tile::encode::screen::{classify_cpu_tile, write_solid_tile, CPU_SCAN_SCC};
use crate::smart_tile::encode::tile::{moved_from, DirtyTile, TilePolicy};
use crate::smart_tile::encode::track::{
    damaged_tile_mask, remap_tiles_preserve_overlap, TileFidelity, TileTrack,
    MOTION_STREAK_THRESHOLD, MOTION_WINDOW, SPECTRAL_BURST_MIN_TILES,
};
use crate::smart_tile::encode::vram_pack::{
    pack_vram_chunks, pack_vram_rows, pack_vram_tiles, PackOutput, ScannedTile, VramPackInput,
};
use crate::smart_tile::encode::{EncodeFrameStats, SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, FLAG_PREV_REF, MODE_FLAG_CACHE_HIT, MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::history::HistoryHeader;
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
use crate::smart_tile::{use_gpu, vram};

/// Moves the speed of a scroll is taken from.
const SCROLL_SPEED_MOVES: usize = 4;

/// Once a fast scroll slows down, this many of its blurred tiles get sharp per frame.
const SHARPEN_TILES_PER_FRAME: usize = 250;

/// Fewer changed tiles than this are never sent as an H.264 picture.
const H264_MIN_TILES: usize = 64;

/// Whether changes of `num_changed` tiles are enough for an H.264 picture.
pub(super) fn fills_a_picture(num_changed: usize, num_tiles: usize) -> bool {
    num_changed >= H264_MIN_TILES && num_changed * 4 >= num_tiles
}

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

/// What the scan found.
struct Scan {
    /// For each tile its `vram::SCAN_FLAG_*` and its colour, if it has only one.
    words: Vec<u32>,
    /// How far most of what changed has moved.
    frame_mv: Option<(i16, i16)>,
    /// The pixels of a few tiles, if hardly any changed.
    pixels: Vec<u8>,
    /// The tiles were compared with the frame before, not only with the reference.
    has_source: bool,
    /// Few enough tiles may be sent from `pixels` alone.
    allow_fast_ui: bool,
}

impl Scan {
    fn tile(&self, (tx, ty, x0, y0, tw, th, tidx): DirtyTile) -> ScannedTile {
        ScannedTile {
            tx,
            ty,
            x0,
            y0,
            tw,
            th,
            tidx,
            flags: self.words[tidx * 2],
            solid_px: self.words[tidx * 2 + 1],
        }
    }

    /// A tile now, and as the client has it, if the scan read it back.
    fn read_back(&self, tile: &ScannedTile) -> Option<(&[u8], &[u8])> {
        let slot = ((tile.flags >> 8) & 0xFF).checked_sub(1)? as usize;
        let pixels = self.pixels.get(slot * 32768..(slot + 1) * 32768)?;
        Some(pixels.split_at(16384))
    }
}

/// The rows of a frame from the first to the last that moved with it, by what most tiles of a row
/// say: some, such as those of a scroll bar, say something else. Rather too few than too many: a
/// row that moves is still kept once it gets there, but one that stays would replace others.
fn rows_that_moved(changed: &[ScannedTile], mv_res: &[u32]) -> Option<(u32, u32)> {
    let mut rows = Vec::new();
    let mut results = mv_res;
    for tiles in changed.chunk_by(|a, b| a.ty == b.ty) {
        let (here, rest) = results.split_at(tiles.len());
        results = rest;
        let (y0, th) = (tiles[0].y0, tiles[0].th);
        let moved = here.iter().filter(|&mv| mv & vram::MV_RESULT_SKIP != 0);
        let num_moved = moved.count();
        // Where something stays above or below, only tiles with something in both parts can tell:
        // others see too many rows as still, or as moved.
        let (mut starts, mut ends) = (Vec::new(), Vec::new());
        for rows in here.iter().filter_map(|&mv| vram::known_rows(mv, th)) {
            if rows.start > 0 && rows.start < th {
                starts.push(rows.start);
            } else if rows.end > 0 && rows.end < th {
                ends.push(rows.end);
            }
        }
        if (num_moved + starts.len().max(ends.len())) * 2 > here.len() {
            starts.sort_unstable();
            ends.sort_unstable_by(|a, b| b.cmp(a));
            let start = starts.get(starts.len() / 4);
            let end = ends.get(ends.len() / 4);
            rows.push(if starts.len() > ends.len() {
                (y0 + start.unwrap_or(&0), y0 + th)
            } else {
                (y0, y0 + end.unwrap_or(&th))
            });
        }
    }
    let (top, bottom) = (rows.first()?.0, rows.last()?.1);
    (top < bottom).then_some((top, bottom))
}

/// What became of the changes of a frame that are large enough for an H.264 picture.
enum Picture {
    /// All are in it.
    Whole(SmartTilePacket),
    /// Tiles with alpha are left for a packet behind it.
    Part(SmartTilePacket),
    /// The reference is lost, or there is no encoder any more: start over.
    Failed,
}

/// The tiles of a frame, and how they are to be coded.
struct VramFrame<'a> {
    kind: FrameKind,
    policy: TilePolicy<'a>,
    /// Those that changed, then settled ones to sharpen, then settled ones to make exact.
    tiles: Vec<ScannedTile>,
    num_changed: usize,
    settled_s1_end: usize,
    /// Tiles that began to change a lot next to a video.
    num_new_strong: usize,
    has_source: bool,
    /// Tiles have 1/`scale` of the resolution.
    scale: u32,
}

/// The commands for the GPU, one for each tile.
#[derive(Default)]
struct VramPlan {
    cmds: Vec<vram::VramTileCmd>,
    num_transformed: usize,
    num_read_back: usize,
    num_partial_border: usize,
    /// Tiles left blurred by a fast scroll that get sharp now.
    num_sharpened: usize,
    /// Where the next transformed tile goes in the output.
    next_word: u32,
}

impl SmartTileEncoder {
    /// [`Self::encode_gpu_texture_with_damage`] for a frame that may differ anywhere.
    pub fn encode_gpu_texture(
        &mut self,
        frame: &vram::GpuTextureFrame,
        quality: u8,
    ) -> Result<SmartTilePacket> {
        self.encode_gpu_texture_with_damage(frame, quality, None)
    }

    /// Encode a GPU-resident `GpuTextureFrame` (`Dmabuf` window) directly in VRAM without copying
    /// full window framebuffers to CPU memory. Falls back to `read_to_cpu_bgra` only if GPU
    /// compute is disabled (`FORCE_DISABLE_GPU`) or VRAM allocation fails.
    ///
    /// `damage` is as for [`Self::encode_with_damage`]. After an error it must be `None`.
    pub fn encode_gpu_texture_with_damage(
        &mut self,
        frame: &vram::GpuTextureFrame,
        quality: u8,
        damage: Option<&[(u32, u32, u32, u32)]>,
    ) -> Result<SmartTilePacket> {
        let size = (frame.width, frame.height);
        if size.0 == 0 || size.1 == 0 {
            bail!("empty GpuTextureFrame");
        }
        if !use_gpu() {
            return self.encode_read_back(frame, quality);
        }
        let now = self.now();
        let had_source = self.vram_resident;
        let start = self.start_vram_frame(now, frame, quality);
        let to_scan = self.tiles_to_scan(damage.filter(|_| had_source && !start.is_keyframe));
        let Some(scan) = self.scan_frame(now, frame, start, had_source, &to_scan) else {
            return self.encode_read_back(frame, quality);
        };
        let t_scanned = Instant::now();
        let is_fast = self.note_speed(now, start, scan.frame_mv);
        let mut changed = self.find_changed_vram_tiles(now, start, &scan);
        self.note_position(&scan, changed.len());
        let could_scroll = !start.is_keyframe && changed.len() >= vram::SCROLL_MIN_TILES;
        let frame_mv = scan.frame_mv.filter(|_| could_scroll);
        self.note_scroll(could_scroll, frame_mv.is_some());

        let as_picture = self.is_worth_a_picture(start, &changed, frame_mv.is_some(), is_fast);
        self.pictures.in_fast_scroll = as_picture && is_fast;
        // The picture replaces what would have moved.
        let frame_mv = frame_mv.filter(|_| !self.pictures.in_fast_scroll);
        let mut picture = None;
        if as_picture {
            match self.encode_as_picture(now, start.quality, &mut changed) {
                Picture::Whole(packet) => {
                    self.release_previous_frame();
                    return Ok(packet);
                }
                Picture::Part(packet) => picture = Some(packet),
                Picture::Failed => return self.encode_gpu_texture(frame, quality),
            }
        } else {
            // Not needed behind a picture: its tiles only need themselves in the reference.
            self.flush_h264_reference();
            if self.pictures.lost {
                return self.encode_gpu_texture(frame, quality);
            }
        }

        let kind = self.judge_frame(
            now,
            start,
            frame_mv.is_some(),
            changed.iter().map(|t| t.tidx),
        );
        let quant = (
            &build_quant_table(&BASE_LUMA_QUANT, kind.quality),
            &build_quant_table(&BASE_CHROMA_QUANT, kind.quality),
        );
        let has_picture = picture.is_some();
        let mut frame = self.choose_policy(start, kind, changed, frame_mv, quant, scan.has_source);
        if !start.is_keyframe && !has_picture && (kind.quality > 28 || frame.num_changed < 120) {
            self.add_settled_tiles(now, &scan, &mut frame);
        }
        let history = self.open_history(now, frame.policy.frame_mv);
        self.write_header(&PacketHeader {
            start,
            quality: kind.quality,
            allow_aq: frame.policy.allow_aq,
            allow_chroma_444: false,
            frame_mv,
            history,
            num_tiles: frame.tiles.len(),
        });
        let packet = if self.can_send_scanned(&scan, &frame) {
            self.encode_scanned_tiles(&scan, &frame)
        } else {
            self.encode_vram_tiles(&frame, has_picture, history, t_scanned)?
        };
        self.release_previous_frame();
        Ok(packet.behind(picture))
    }

    /// Follow the contents of the window, also when they move in an H.264 picture.
    fn note_position(&mut self, scan: &Scan, num_changed: usize) {
        let Some(vram_state) = &mut self.vram_state else {
            return;
        };
        if let Some(mv) = scan.frame_mv {
            vram_state.note_moved(mv);
        } else if num_changed * 2 >= self.tiles.len() {
            vram_state.forget_scroll_region();
        }
    }

    /// Get ready to keep what scrolls out of sight.
    fn open_history(
        &mut self,
        now: Instant,
        frame_mv: Option<(i16, i16)>,
    ) -> Option<HistoryHeader> {
        frame_mv.filter(|&(dx, _)| dx == 0)?;
        Some(self.vram_state.as_mut()?.open_kept_rows(now))
    }

    /// The app may be waiting for its buffer.
    fn release_previous_frame(&mut self) {
        if let Some(vram_state) = &mut self.vram_state {
            vram_state.release_previous_frame();
        }
    }

    /// Encode a frame in ordinary memory because the GPU cannot.
    fn encode_read_back(
        &mut self,
        frame: &vram::GpuTextureFrame,
        quality: u8,
    ) -> Result<SmartTilePacket> {
        self.vram_resident = false;
        self.vram_state = None;
        let bgra = frame
            .read_to_cpu_bgra()
            .context("failed to read GpuTextureFrame for the CPU")?;
        Ok(self.encode(frame.width, frame.height, &bgra, quality))
    }

    /// Decide whether this frame is a keyframe, and prepare the encoder for it if so.
    fn start_vram_frame(
        &mut self,
        now: Instant,
        frame: &vram::GpuTextureFrame,
        quality: u8,
    ) -> FrameStart {
        let (width, height) = (frame.width, frame.height);
        let quality = quality.clamp(20, 95);
        let (old_w, old_h) = (self.width, self.height);
        let (is_resize, lossy) = self.note_size(now, (width, height), quality);
        let num_tiles = (width.div_ceil(TILE_SIZE) * height.div_ceil(TILE_SIZE)) as usize;
        let mut is_keyframe = (width, height) != (old_w, old_h)
            || self.tiles.len() != num_tiles
            || self.pictures.lost;
        if is_keyframe {
            // The overlap of the old frame may be kept.
            self.flush_h264_reference();
        }
        let reference_lost = std::mem::take(&mut self.pictures.lost);

        let vram_state = self
            .vram_state
            .get_or_insert_with(|| Box::new(vram::VramWindowState::new(Arc::clone(&frame.engine))));
        if !is_keyframe && !self.vram_resident {
            let expected_len = (width as usize) * (height as usize) * 4;
            is_keyframe = self.ref_bgra.len() != expected_len
                || !vram_state.upload_ref_bgra(width, height, &self.ref_bgra);
        }
        let start = FrameStart {
            quality,
            is_keyframe,
            lossy_keyframe: is_keyframe && lossy,
            preserve_overlap: is_resize
                && !reference_lost
                && self.vram_resident
                && vram_state.resize_preserve_overlap(width, height),
        };
        if is_keyframe {
            self.width = width;
            self.height = height;
            vram_state.forget_kept_rows();
            if start.preserve_overlap {
                self.tiles = remap_tiles_preserve_overlap(&self.tiles, old_w, old_h, width, height);
            } else {
                self.tiles.clear();
                self.tiles.resize(num_tiles, TileTrack::default());
                self.tile_cache.clear();
            }
            self.scaling.reset(start.lossy_keyframe);
            self.no_scroll_streak = 0;
            self.spectral_pending.clear();
            // A new decoder may start here.
            self.pictures.job = None;
            self.pictures.encoder = None;
            self.pictures.half_encoder = None;
            self.pictures.tiles.clear();
        }
        self.vram_stage1_bytes_per_tile = 0;
        // All of the window is in video memory now.
        self.ref_bgra = Vec::new();
        self.prev_ref_bgra = Vec::new();
        self.source_bgra = Vec::new();
        self.vram_resident = true;
        start
    }

    /// The tiles that may have changed, and those that the client does not have exactly: the rest
    /// of the frame is as the scan before left it, so scanning it would find nothing.
    fn tiles_to_scan(&self, damage: Option<&[(u32, u32, u32, u32)]>) -> Vec<u32> {
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let rows = self.height.div_ceil(TILE_SIZE) as usize;
        let damaged = damage.map(|d| damaged_tile_mask(d, self.width, self.height, cols, rows));
        let is_scanned =
            |&t: &usize| damaged.as_ref().is_none_or(|d| d[t]) || self.tiles[t].is_lossy();
        let tiles = (0..self.tiles.len()).filter(is_scanned);
        tiles.map(|t| t as u32).collect()
    }

    /// Compare the tiles `to_scan` with the frame before on the GPU. Returns `None` if that failed.
    fn scan_frame(
        &mut self,
        now: Instant,
        frame: &vram::GpuTextureFrame,
        start: FrameStart,
        has_source: bool,
        to_scan: &[u32],
    ) -> Option<Scan> {
        // The scan reads the reference for the fast path, but it may still lack H.264 pictures.
        let allow_fast_ui = !start.is_keyframe
            && !self.scaling.half
            && !self.scaling.quarter
            && self.pictures.tiles.is_empty();
        let all = start.is_keyframe && !start.preserve_overlap;
        let vram_state = self.vram_state.as_mut()?;
        vram_state.strict_scroll = self.pictures.enabled;
        let may_be_picture = !start.is_keyframe && fills_a_picture(to_scan.len(), self.tiles.len());
        vram_state.expect_picture = self
            .pictures
            .last
            .filter(|t| may_be_picture && now.duration_since(*t) < MOTION_WINDOW)
            .map(|_| self.pictures.in_fast_scroll);
        if !self.pictures.tiles.is_empty() {
            vram_state.mark_reference_stale();
        }
        let t_start = Instant::now();
        let (words, frame_mv, pixels) =
            vram_state.ingest_and_scan(frame, to_scan, all, !start.is_keyframe, allow_fast_ui)?;
        let scan = Scan {
            words: words.to_vec(),
            frame_mv,
            pixels: pixels.to_vec(),
            has_source,
            allow_fast_ui,
        };
        // A small change, such as a scroll bar appearing, does not end a scroll.
        let is_changed = |flags: &&u32| **flags & vram::SCAN_FLAG_SRC_CHANGED != 0;
        if frame_mv.is_some()
            || (vram_state.holds_previous_frame()
                && scan.words.iter().step_by(2).filter(is_changed).count() < 12)
        {
            vram_state.hold_frame(frame);
        }
        self.pictures.scan_took = t_start.elapsed();
        self.pictures.detail_pending = false;
        Some(scan)
    }

    /// Note how far the frame moved. Returns whether it scrolls too fast to be read.
    fn note_speed(
        &mut self,
        now: Instant,
        start: FrameStart,
        frame_mv: Option<(i16, i16)>,
    ) -> bool {
        let num_pixels = u64::from(self.width) * u64::from(self.height);
        let pictures = &mut self.pictures;
        // A move after a skipped frame is longer, not faster.
        let last = pictures.last_vram_frame.replace(now);
        let frames = last.map_or(1.0, |last| {
            (now.duration_since(last).as_secs_f32() * 60.0).clamp(1.0, 6.0)
        });
        // An app moves by uneven steps even when the fingers do not, so one step is no speed.
        let moves = &mut pictures.recent_moves;
        if frames >= 6.0 {
            moves.clear();
        }
        if let Some((dx, dy)) = frame_mv {
            moves.truncate(SCROLL_SPEED_MOVES - 1);
            let distance = f32::from(dx.unsigned_abs().max(dy.unsigned_abs()));
            moves.push_front((distance, frames));
        }
        if !pictures.enabled || start.is_keyframe || num_pixels < pictures.half_size_min_pixels {
            return false;
        }
        // Without a move, a fast scroll goes on: one of its frames may share too little with the
        // one before.
        if frame_mv.is_none() {
            return pictures.in_fast_scroll;
        }
        let (distance, frames) = moves
            .iter()
            .fold((0.0, 0.0), |sum, m| (sum.0 + m.0, sum.1 + m.1));
        let speed = distance / frames;
        let min_speed = pictures.half_size_scroll.unwrap_or(f32::INFINITY);
        if pictures.in_fast_scroll {
            speed >= min_speed / 2.0
        } else {
            speed >= min_speed && moves.len() == SCROLL_SPEED_MOVES
        }
    }

    /// Note for each tile whether it moves, and return those that changed.
    fn find_changed_vram_tiles(
        &mut self,
        now: Instant,
        start: FrameStart,
        scan: &Scan,
    ) -> Vec<ScannedTile> {
        let all = start.is_keyframe && !start.preserve_overlap;
        let mut changed = Vec::new();
        for tile in all_tiles((self.width, self.height)) {
            let tile = scan.tile(tile);
            let track = &mut self.tiles[tile.tidx];
            // Lossy tiles never match their DCT reference; judge them by source changes only.
            let flag = if scan.has_source && track.is_lossy() {
                vram::SCAN_FLAG_SRC_CHANGED
            } else {
                vram::SCAN_FLAG_DIRTY
            };
            if !all && !tile.is(flag) {
                track.note_rest(now);
                continue;
            }
            let strong =
                start.is_keyframe || !scan.has_source || tile.is(vram::SCAN_FLAG_STRONG_MOTION);
            track.note_change(now, start.is_keyframe, strong);
            changed.push(tile);
        }
        changed
    }

    /// Whether to send the changes as an H.264 picture. It costs the same however little of it
    /// changes, so it only pays for a large part. It has no alpha: tiles at the translucent edge of
    /// a window go into a packet behind it.
    fn is_worth_a_picture(
        &self,
        start: FrameStart,
        changed: &[ScannedTile],
        scrolls: bool,
        is_fast: bool,
    ) -> bool {
        let is_opaque = |t: &&ScannedTile| t.is(vram::SCAN_FLAG_OPAQUE);
        let num_opaque = changed.iter().filter(is_opaque).count();
        self.pictures.enabled
            && !start.is_keyframe
            && !self.resizing
            && (!scrolls || is_fast)
            && fills_a_picture(num_opaque, self.tiles.len())
    }

    /// Send `changed` as an H.264 picture, and leave in it what does not fit into one.
    fn encode_as_picture(
        &mut self,
        now: Instant,
        quality: u8,
        changed: &mut Vec<ScannedTile>,
    ) -> Picture {
        let num_pixels = u64::from(self.width) * u64::from(self.height);
        let pictures = &mut self.pictures;
        let last = pictures.last.replace(now);
        let since = last.map(|t| now.duration_since(t));
        let preview = !pictures.in_fast_scroll
            && num_pixels >= pictures.half_size_min_pixels
            && pictures
                .preview_after
                .is_some_and(|after| since.is_none_or(|t| t >= after));
        let goes_on = since.is_some_and(|t| t < MOTION_WINDOW);
        pictures.detail_pending = preview;
        let half_size = pictures.in_fast_scroll || preview;
        let is_opaque = |t: &ScannedTile| t.is(vram::SCAN_FLAG_OPAQUE);
        let (shown, rest): (Vec<_>, Vec<_>) = changed
            .iter()
            .copied()
            .partition(|t| half_size || is_opaque(t));
        let is_in_picture = |t: &ScannedTile| {
            let kind = pictures.tiles.get(t.tidx);
            kind.is_some_and(|&kind| kind != PictureTile::Absent)
        };
        // A picture of the full size has no tiles that keep their alpha.
        if (!half_size && pictures.tiles.contains(&PictureTile::KeepsAlpha))
            || rest.iter().any(is_in_picture)
        {
            self.flush_h264_reference();
            if self.pictures.lost {
                return Picture::Failed;
            }
        }
        let shown = shown.iter().map(|t| {
            let kind = if is_opaque(t) {
                PictureTile::Opaque
            } else {
                PictureTile::KeepsAlpha
            };
            (t.tidx, kind)
        });
        // Nothing may follow in the same packet, or refer to the picture right away.
        let background = self.pictures.background && goes_on && !preview && rest.is_empty();
        match self.encode_h264_picture(shown, quality, half_size, background) {
            Ok(packet) if rest.is_empty() => Picture::Whole(packet),
            Ok(packet) => {
                *changed = rest;
                Picture::Part(packet)
            }
            Err(e) => {
                self.disable_h264(&e);
                Picture::Failed
            }
        }
    }

    /// Choose how the tiles of a frame may be coded.
    fn choose_policy<'a>(
        &self,
        start: FrameStart,
        kind: FrameKind,
        tiles: Vec<ScannedTile>,
        frame_mv: Option<(i16, i16)>,
        quant: (&'a [i32; 64], &'a [i32; 64]),
        has_source: bool,
    ) -> VramFrame<'a> {
        let num_changed = tiles.len();
        let scale = match self.scaling {
            _ if self.scaling.quarter => 4,
            _ if self.scaling.half => 2,
            _ => 1,
        };
        // A large burst next to a video, such as one that is maximised, may be lossy at once too:
        // read back as exact tiles, it would take more than a megabyte.
        let num_new_strong = if kind.has_video {
            let is_new = |t: &&ScannedTile| {
                self.tiles[t.tidx].motion_streak < MOTION_STREAK_THRESHOLD
                    && (!has_source || t.is(vram::SCAN_FLAG_STRONG_MOTION))
            };
            tiles.iter().filter(is_new).count()
        } else {
            0
        };
        VramFrame {
            kind,
            policy: TilePolicy {
                is_keyframe: start.is_keyframe,
                lossy_keyframe: start.lossy_keyframe,
                resizing: self.resizing,
                quality: kind.quality,
                quant,
                allow_single_frame_lossy: kind.massive_motion
                    && (!kind.has_video || num_new_strong >= 64),
                allow_single_frame_scaled: kind.full_screen_video && !kind.has_video,
                prefer_half_res: self.scaling.half,
                prefer_quarter_res: self.scaling.quarter,
                // The rest comes when a tile rests, but in a scroll it moves on without it.
                allow_spectral: kind.is_burst
                    && frame_mv.is_none()
                    && kind.quality < 82
                    && num_changed >= SPECTRAL_BURST_MIN_TILES,
                allow_aq: scale == 1 && !start.is_keyframe && kind.quality < 82,
                allow_var_tx: false,
                allow_inter_var_tx: false,
                allow_chroma_444: false,
                frame_mv,
                num_changed,
            },
            tiles,
            num_changed,
            settled_s1_end: num_changed,
            num_new_strong,
            has_source,
            scale,
        }
    }

    /// Append lossy tiles that have come to rest, such as what loaded next to a video: some to
    /// sharpen, some to make exact.
    fn add_settled_tiles(&self, now: Instant, scan: &Scan, frame: &mut VramFrame<'_>) {
        let size = (self.width, self.height);
        let cols = size.0.div_ceil(TILE_SIZE) as usize;
        let rows = size.1.div_ceil(TILE_SIZE) as usize;
        let quality = frame.kind.quality;
        let (to_sharpen, to_finish) =
            Self::settled_refine_candidates(&self.tiles, cols, rows, quality, now);
        frame.settled_s1_end += to_sharpen.len();
        let settled = to_sharpen.into_iter().chain(to_finish);
        let settled = settled.map(|(tx, ty, _)| scan.tile(tile_at(size, tx, ty)));
        frame.tiles.extend(settled);
    }

    /// Whether the scan read back all there is to send: a few exact tiles, such as a cursor. That
    /// saves a second round trip to the GPU.
    fn can_send_scanned(&self, scan: &Scan, frame: &VramFrame<'_>) -> bool {
        scan.allow_fast_ui
            && (1..=vram::FAST_UI_MAX_TILES).contains(&frame.tiles.len())
            && frame.policy.frame_mv.is_none()
            && !frame.kind.massive_motion
            && frame.tiles.iter().all(|t| {
                let is_solid = t.is(vram::SCAN_FLAG_SOLID);
                (is_solid || scan.read_back(t).is_some())
                    && (is_solid
                        || t.is(vram::SCAN_FLAG_SCC)
                        || self.tiles[t.tidx].motion_streak < MOTION_STREAK_THRESHOLD)
            })
    }

    /// Encode the tiles that the scan read back.
    fn encode_scanned_tiles(&mut self, scan: &Scan, frame: &VramFrame<'_>) -> SmartTilePacket {
        let mut exact = Vec::with_capacity(frame.tiles.len());
        let mut inexact = Vec::new();
        let mut inexact_pixels = Vec::new();
        let mut row_cache = RowColorCache::new();
        let mut used_lossy = false;
        let packet = &mut self.scratch_packet;
        for (i, tile) in frame.tiles.iter().enumerate() {
            self.spectral_pending.remove(&tile.tidx);
            row_cache.advance_tile(tile.tx as u32, tile.ty as u32);
            packet.extend_from_slice(&(tile.tx as u16).to_le_bytes());
            packet.extend_from_slice(&(tile.ty as u16).to_le_bytes());
            let fidelity = &mut self.tiles[tile.tidx].fidelity;
            *fidelity = TileFidelity::Lossless;
            let Some((cur, reference)) = scan
                .read_back(tile)
                .filter(|_| !tile.is(vram::SCAN_FLAG_SOLID))
            else {
                let is_opaque = tile.is(vram::SCAN_FLAG_OPAQUE);
                write_solid_tile(tile.solid_px, is_opaque, &mut row_cache, packet);
                exact.push(tile.rect());
                continue;
            };
            let slot = tile.is_full().then(|| self.tile_cache.lookup_tile64(cur));
            if let Some(slot) = slot.flatten() {
                packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                packet.extend_from_slice(&slot.to_le_bytes());
                exact.push(tile.rect());
                continue;
            }
            let mode_pos = packet.len();
            let (tw, th) = (tile.tw, tile.th);
            let (flags, _) = classify_cpu_tile(cur, 64, 0, 0, tw, th);
            // A settled tile is here to become exact, which a ramp may not be.
            let allow_ramp =
                (flags & CPU_SCAN_SCC) != 0 && frame.kind.quality > 28 && i < frame.num_changed;
            let shown = write_lossless_tile_extracted(
                cur,
                reference,
                tw,
                th,
                false,
                allow_ramp,
                &mut row_cache,
                packet,
            );
            if let Some((is_ramp, shown)) = shown {
                if is_ramp {
                    *fidelity = TileFidelity::TextRamp;
                    used_lossy = true;
                }
                inexact.push(tile.rect());
                inexact_pixels.extend_from_slice(&shown);
            } else {
                if tile.is_full() && is_cacheable_lossless_mode(packet[mode_pos]) {
                    self.tile_cache.insert_tile64(cur, true);
                }
                exact.push(tile.rect());
            }
        }
        if let Some(vram_state) = &mut self.vram_state {
            vram_state.commit_cur_to_ref_tiles(&exact);
            if !inexact.is_empty() {
                vram_state.scatter_recon_tiles(&inexact, &inexact_pixels);
            }
        }
        self.last_stats = EncodeFrameStats {
            extract_tiles: frame.tiles.len(),
            ..EncodeFrameStats::default()
        };
        SmartTilePacket {
            is_keyframe: false,
            used_lossy,
            had_copy_rect: false,
            dirty_tiles: frame.tiles.len(),
            payload: compress_packet_adaptive(&self.scratch_packet, used_lossy),
        }
    }

    /// Encode the tiles on the GPU, and those it cannot do on the CPU.
    fn encode_vram_tiles(
        &mut self,
        frame: &VramFrame<'_>,
        has_picture: bool,
        history: Option<HistoryHeader>,
        t_scanned: Instant,
    ) -> Result<SmartTilePacket> {
        let VramFrame { policy, scale, .. } = *frame;
        let plan = self.plan_vram_tiles(frame);
        let num_tiles = frame.tiles.len();
        // Not in a scroll, where the client decodes a single chunk with one copy of the frame less.
        let in_chunks = policy.frame_mv.is_none()
            && plan.num_transformed == num_tiles
            && !policy.allow_spectral
            && num_tiles >= 64
            && num_tiles == frame.num_changed
            && frame.tiles.is_sorted_by_key(|t| t.ty);
        let allow_local_mv = !policy.is_keyframe
            && policy.frame_mv.is_none()
            && frame.kind.massive_motion
            && !has_picture;
        let cols = self.width.div_ceil(TILE_SIZE) as usize;

        let mut out = PackOutput::default();
        out.tiles.bytes = std::mem::take(&mut self.scratch_packet);
        let mut packed_in_parallel = false;
        let mut chunked = None;
        let mut moved_rows = None;
        let mut known_tiles = 0;
        let t_submit = Instant::now();
        let mut t_gpu_done = t_submit;
        let vram_state = self.vram_state.as_mut().context("no VRAM state")?;
        let done = vram_state.execute_encode_pass(
            &plan.cmds,
            plan.num_transformed,
            plan.num_read_back,
            scale,
            policy.allow_spectral,
            policy.allow_aq,
            policy.quality,
            policy.frame_mv,
            allow_local_mv,
            policy.quant.0,
            policy.quant.1,
            |mv_res, qblocks_flat, extract_bytes| {
                t_gpu_done = Instant::now();
                let is_known = |mv: &&u32| **mv & vram::MV_RESULT_KNOWN_ROWS != 0;
                known_tiles = mv_res[..num_tiles].iter().filter(is_known).count();
                moved_rows = rows_that_moved(&frame.tiles[..frame.num_changed], mv_res);
                let input = VramPackInput {
                    dirty_tiles: &frame.tiles,
                    num_changed: frame.num_changed,
                    settled_s1_end: frame.settled_s1_end,
                    scrolls: policy.frame_mv.is_some(),
                    cmds: &plan.cmds,
                    mv_res,
                    qblocks_flat,
                    extract_bytes,
                    gpu: GpuTilePolicy {
                        quality: policy.quality,
                        scale,
                        allow_aq: policy.allow_aq,
                        allow_spectral: policy.allow_spectral,
                    },
                    cpu: TilePolicy {
                        allow_spectral: false,
                        frame_mv: None,
                        // Which tiles stay exact is planned already.
                        num_changed: usize::MAX,
                        ..policy
                    },
                };
                let (tiles, spectral) = (&mut self.tiles[..], &mut self.spectral_pending);
                if in_chunks {
                    chunked = pack_vram_chunks(&input, tiles, spectral, &mut out.tiles);
                    if chunked.is_some() {
                        return;
                    }
                }
                let cache = &mut self.tile_cache;
                packed_in_parallel = !(cfg!(test) && self.force_serial_pack)
                    && pack_vram_rows(&input, cols, tiles, spectral, cache, &mut out);
                if !packed_in_parallel {
                    let range = 0..num_tiles;
                    pack_vram_tiles(&input, range, tiles, 0, spectral, cache, &mut out);
                }
            },
        );
        self.scratch_packet = std::mem::take(&mut out.tiles.bytes);
        done.context("VRAM SmartTile encode pass failed")?;
        let t_packed = Instant::now();
        let mut history = history;
        if let (Some(history), Some((_, dy))) = (&mut history, policy.frame_mv) {
            *history = vram_state
                .keep_rows(*history, dy, moved_rows)
                .context("no rows kept")?;
            // Behind the start of the header and the motion vector.
            self.scratch_packet[8..8 + HistoryHeader::LEN].copy_from_slice(&history.to_bytes());
        }
        self.packed_in_parallel = packed_in_parallel;
        if !out.scatter_rects.is_empty() {
            vram_state.scatter_recon_tiles(&out.scatter_rects, &out.scatter_pixels);
        }
        if out.tiles.used_local_mv {
            self.scratch_packet[1] |= FLAG_PREV_REF;
        }
        self.last_stats = EncodeFrameStats {
            gpu_tiles: plan.num_transformed,
            extract_tiles: plan.num_read_back,
            partial_border_tiles: plan.num_partial_border,
            settled_tiles: num_tiles - frame.num_changed,
            known_tiles,
        };
        let used_lossy = out.tiles.used_lossy;
        let payload =
            chunked.unwrap_or_else(|| compress_packet_parallel(&self.scratch_packet, used_lossy));
        let us = |from: Instant, to: Instant| to.duration_since(from).as_micros() as u64;
        tracing::debug!(
            tiles = num_tiles,
            extracted = plan.num_read_back,
            known_tiles,
            raw_bytes = self.scratch_packet.len(),
            packed_in_parallel,
            frame_mv = ?policy.frame_mv,
            scrolls_between = ?history.map(|h| (h.top, h.bottom)),
            scan_us = self.pictures.scan_took.as_micros() as u64,
            plan_us = us(t_scanned, t_submit),
            gpu_us = us(t_submit, t_gpu_done),
            pack_us = us(t_gpu_done, t_packed),
            compress_us = t_packed.elapsed().as_micros() as u64,
            "encoded VRAM frame"
        );
        Ok(SmartTilePacket {
            is_keyframe: policy.is_keyframe,
            used_lossy,
            had_copy_rect: policy.frame_mv.is_some(),
            dirty_tiles: num_tiles,
            payload,
        })
    }

    /// Decide for each tile whether the GPU transforms it or the CPU gets it, and how.
    fn plan_vram_tiles(&self, frame: &VramFrame<'_>) -> VramPlan {
        // Where a fast scroll's pictures of half the size have moved to.
        let is_half = |t: &TileTrack| matches!(t.fidelity, TileFidelity::HalfDct { .. });
        let blurred: Vec<bool> =
            if self.pictures.half_encoder.is_some() && self.tiles.iter().any(is_half) {
                self.tiles.iter().map(is_half).collect()
            } else {
                Vec::new()
            };
        let mut plan = VramPlan {
            cmds: Vec::with_capacity(frame.tiles.len()),
            ..VramPlan::default()
        };
        for i in 0..frame.tiles.len() {
            self.plan_vram_tile(frame, i, &blurred, &mut plan);
        }
        plan
    }

    fn plan_vram_tile(
        &self,
        frame: &VramFrame<'_>,
        i: usize,
        blurred: &[bool],
        plan: &mut VramPlan,
    ) {
        let VramFrame {
            policy,
            kind,
            num_changed,
            num_new_strong,
            scale,
            ..
        } = *frame;
        let tile = &frame.tiles[i];
        let track = &self.tiles[tile.tidx];
        let scrolls = policy.frame_mv.is_some();
        let streaming = track.motion_streak >= MOTION_STREAK_THRESHOLD;
        let congested_burst = policy.quality <= 28 && num_changed >= 120;
        let is_opaque = tile.is(vram::SCAN_FLAG_OPAQUE);
        let is_solid = tile.is(vram::SCAN_FLAG_SOLID);
        // Text inside a video at less than full resolution would stand out as sharp squares.
        let is_scc = tile.is(vram::SCAN_FLAG_SCC)
            && (scrolls || num_changed <= TilePolicy::FEW_TILES || !self.is_inside_video(tile, 4));
        // Small changes of flat content stay exact. Many tiles read back for the CPU would take too
        // long, and give megabytes.
        let may_be_exact = !policy.lossy_keyframe && !self.resizing;
        // It is so little that a low quality would hardly save anything.
        let at_edge = may_be_exact
            && is_opaque
            && i < num_changed
            && (is_scc || tile.is(vram::SCAN_FLAG_RUNS))
            && policy
                .frame_mv
                .is_some_and(|mv| self.is_at_scroll_edge(tile, mv));
        let is_small_change = if scrolls {
            num_changed <= 24 && policy.quality > 28
        } else {
            policy.keeps_text_exact()
        };
        let sharp = at_edge || (may_be_exact && is_scc && is_small_change);
        let is_strong =
            policy.is_keyframe || !frame.has_source || tile.is(vram::SCAN_FLAG_STRONG_MOTION);
        // Then even tiles that hardly changed are lossy.
        let is_burst = num_changed >= 120
            && ((policy.allow_single_frame_lossy && num_changed >= 240)
                || policy.quality <= 28
                || (kind.full_screen_video && num_new_strong >= 64));
        let wants_lossy = !is_solid
            && !sharp
            && if policy.is_keyframe {
                policy.lossy_keyframe
            } else {
                i < num_changed
                    && (streaming || (policy.allow_single_frame_lossy && is_strong) || is_burst)
            };
        let in_video = self.is_inside_video(tile, MOTION_STREAK_THRESHOLD);
        let may_scale = policy.lossy_keyframe
            || self.resizing
            || policy.allow_single_frame_scaled
            || in_video
            || congested_burst;
        let force_fullres = wants_lossy && scale > 1 && !may_scale;
        let long_video = kind.full_screen_video && self.scaling.full_screen_streak >= 2;
        let as_scc = is_scc && (scrolls || !(in_video || long_video));

        let mut flags = 0;
        for (set, flag) in [
            (wants_lossy, vram::CMD_FLAG_WANTS_LOSSY),
            (is_opaque, vram::CMD_FLAG_OPAQUE),
            (is_solid, vram::CMD_FLAG_SOLID),
            (policy.is_keyframe, vram::CMD_FLAG_INTRA_ONLY),
            (as_scc, vram::CMD_FLAG_SCC),
            (force_fullres, vram::CMD_FLAG_FORCE_FULLRES),
            (at_edge, vram::CMD_FLAG_PARTLY_MOVED),
        ] {
            if set {
                flags |= flag;
            }
        }
        if wants_lossy && !policy.is_keyframe && !scrolls {
            let (dx, dy) = self.expected_motion(tile);
            flags |= u32::from(dx as u8) << 16 | u32::from(dy as u8) << 24;
        }
        if i < num_changed && policy.frame_mv.is_some_and(|(dx, _)| dx == 0) {
            flags |= vram::CMD_FLAG_KNOWN_ROWS;
        }
        if i >= num_changed {
            flags |= vram::CMD_FLAG_NO_MV_SKIP;
        } else if is_opaque && self.comes_from_blurred(tile, policy.frame_mv, blurred) {
            plan.num_sharpened += 1;
            flags |= if plan.num_sharpened > SHARPEN_TILES_PER_FRAME {
                vram::CMD_FLAG_JUST_MOVE
            } else {
                vram::CMD_FLAG_SHARPEN
            };
        }
        // Only the CPU can leave out blocks that did not change, which matters where a video
        // borders on something still. Inside one, the GPU is much faster.
        let is_partial_border = !policy.is_keyframe
            && !scrolls
            && wants_lossy
            && !congested_burst
            && tile.partly_dirty().is_some()
            && !self.is_surrounded_by_video(tile);
        plan.num_partial_border += usize::from(is_partial_border);

        let mut cmd = vram::VramTileCmd {
            x0: tile.x0,
            y0: tile.y0,
            tw: tile.tw,
            th: tile.th,
            flags,
            batch_idx: u32::MAX,
            extract_idx: u32::MAX,
            q_word_offset: 0,
        };
        if wants_lossy && is_opaque && !is_partial_border {
            let scale = if (as_scc && scale <= 2) || force_fullres {
                1
            } else {
                scale
            };
            cmd.batch_idx = plan.num_transformed as u32;
            cmd.q_word_offset = plan.next_word;
            plan.num_transformed += 1;
            plan.next_word += vram::qblocks_words_per_tile(scale) as u32;
        } else if wants_lossy || !is_solid {
            cmd.extract_idx = plan.num_read_back as u32;
            plan.num_read_back += 1;
        }
        plan.cmds.push(cmd);
    }

    /// The tiles left, right, above and below of `tile`.
    fn tiles_next_to(&self, tile: &ScannedTile) -> impl Iterator<Item = &TileTrack> {
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let tidx = tile.tidx;
        [
            (tile.tx > 0).then(|| tidx - 1),
            (tile.tx + 1 < cols).then_some(tidx + 1),
            (tile.ty > 0).then(|| tidx - cols),
            Some(tidx + cols),
        ]
        .into_iter()
        .filter_map(|tidx| self.tiles.get(tidx?))
    }

    /// Whether the tile is at an edge of what a slow scroll moves, where new content comes in: next
    /// to tiles that only moved in the last frame that scrolled, or at the edge of the window. The
    /// content moves on as it is sent here, so any error in it would travel along and be seen for
    /// as long as the window scrolls.
    fn is_at_scroll_edge(&self, tile: &ScannedTile, mv @ (dx, dy): (i16, i16)) -> bool {
        /// Beyond, there is too much new content to send it exactly.
        const MAX_STEP: u16 = TILE_SIZE as u16;
        if dx.unsigned_abs().max(dy.unsigned_abs()) > MAX_STEP {
            return false;
        }
        let place = (tile.x0, tile.y0, tile.tw, tile.th);
        moved_from(mv, (self.width, self.height), place).is_none()
            || (!self.tiles[tile.tidx].just_moved && self.tiles_next_to(tile).any(|t| t.just_moved))
    }

    /// Whether the tile and at least two next to it changed in each of the last `streak` frames.
    fn is_inside_video(&self, tile: &ScannedTile, streak: u8) -> bool {
        let moving = |t: &TileTrack| t.motion_streak >= streak;
        moving(&self.tiles[tile.tidx])
            && self.tiles_next_to(tile).filter(|t| moving(t)).count() >= 2
    }

    /// Whether the tile and all next to it are a video.
    fn is_surrounded_by_video(&self, tile: &ScannedTile) -> bool {
        let moving = |t: &TileTrack| t.motion_streak >= MOTION_STREAK_THRESHOLD;
        moving(&self.tiles[tile.tidx]) && self.tiles_next_to(tile).all(moving)
    }

    /// The last motion of the tile, or else of the one to the left, or above.
    fn expected_motion(&self, tile: &ScannedTile) -> (i8, i8) {
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let before = [
            Some(tile.tidx),
            (tile.tx > 0).then(|| tile.tidx - 1),
            (tile.ty > 0).then(|| tile.tidx - cols),
        ];
        let mut motions = before
            .into_iter()
            .flatten()
            .map(|tidx| self.tiles[tidx].last_mv_hpel);
        motions.find(|&mv| mv != (0, 0)).unwrap_or_default()
    }

    /// Whether any of the tile's pixels came from a tile that is `blurred`.
    fn comes_from_blurred(
        &self,
        tile: &ScannedTile,
        frame_mv: Option<(i16, i16)>,
        blurred: &[bool],
    ) -> bool {
        let Some((dx, dy)) = frame_mv.filter(|_| !blurred.is_empty()) else {
            return false;
        };
        // The part of a tile at the edge of the window that comes from inside counts as well.
        let tiles_from = |start: u32, len: u32, step: i16, size: u32| {
            let start = start as i32 - i32::from(step);
            let end = (start + len as i32).min(size as i32);
            let tile = TILE_SIZE as i32;
            (start.max(0) / tile) as usize..(end + tile - 1).max(0) as usize / TILE_SIZE as usize
        };
        let columns = tiles_from(tile.x0, tile.tw, dx, self.width);
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        tiles_from(tile.y0, tile.th, dy, self.height)
            .any(|ty| columns.clone().any(|tx| blurred[ty * cols + tx]))
    }
}
