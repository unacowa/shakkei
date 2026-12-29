//! The decoder of one window: it keeps the reference, and the picture to show made from it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};

use crate::h264;
use crate::smart_tile::caches::TileRingCache;
use crate::smart_tile::decode::band::{chunks_are_bands, decode_bands};
use crate::smart_tile::decode::copies::{PendingTile, PendingTiles};
use crate::smart_tile::decode::dct::{DctDecodeScratch, TileMvs};
use crate::smart_tile::decode::filter::Filters;
use crate::smart_tile::decode::packet::{
    read_copy_rect, read_frame_mv, read_tile_count, Contents, Header,
};
use crate::smart_tile::decode::spectral::DecoderSpectralTile;
use crate::smart_tile::decode::tile::{PacketTiles, TileDone};
use crate::smart_tile::format::{
    validate_frame_dims, FLAG_CHROMA_444, FLAG_FRAME_MV, FLAG_KEYFRAME, FLAG_RESIZE_OVERLAP,
    FLAG_TILE_AQ, H264_MAGIC, MAX_DECODED_FRAME_BYTES, TILE_SIZE,
};
use crate::smart_tile::pixels::{
    apply_copy_rect, mark_stale, resize_bgra_preserve_overlap, sync_stale_tiles, CopyRectOp,
};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};

mod band;
mod copies;
mod dct;
mod filter;
pub(super) mod lossless;
mod packet;
mod picture;
pub(super) mod plane;
mod screen;
pub(super) mod spectral;
mod tile;
mod tiles;

/// A framebuffer of `len` bytes that nobody else uses. Its contents are arbitrary.
fn unused_frame(spare: &mut Vec<Arc<Vec<u8>>>, len: usize) -> Arc<Vec<u8>> {
    spare.retain(|b| b.len() == len);
    let frame = match spare.iter().position(|b| Arc::strong_count(b) == 1) {
        Some(i) => spare.swap_remove(i),
        None => Arc::new(vec![0; len]),
    };
    // One on screen and one waiting to be, at most.
    spare.truncate(2);
    frame
}

/// Mark the tiles that `rects` (`(x, y, w, h)`, inside the frame) touch.
fn mark_stale_rects(stale: &mut [bool], cols: usize, rects: &[(i32, i32, i32, i32)]) {
    let tile = TILE_SIZE as usize;
    for &(x, y, w, h) in rects {
        let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
        for ty in y / tile..(y + h).div_ceil(tile) {
            for tx in x / tile..(x + w).div_ceil(tile).min(cols) {
                mark_stale(stale, ty * cols + tx);
            }
        }
    }
}

/// What one packet changed so far.
#[derive(Default)]
struct Changes {
    /// Rectangles `(x, y, w, h)`.
    damage: Vec<(i32, i32, i32, i32)>,
    /// The tiles whose pixels are there, if the packet replaces the whole frame; else empty.
    decoded: Vec<bool>,
    /// The tiles' own motion vectors; empty without a previous frame to move from.
    mvs: Vec<TileMvs>,
    any_mvs: bool,
}

impl Changes {
    fn whole_frame(&self) -> bool {
        !self.decoded.is_empty()
    }
}

/// Per-window `SmartTile` decoder.
#[derive(Default)]
pub struct SmartTileDecoder {
    width: u32,
    height: u32,
    pub(super) bgra: Arc<Vec<u8>>,
    /// Display-only post-filtered framebuffer ring (3 slots so the decoder can reuse a buffer
    /// while the UI thread holds the previous frame instead of allocating/freeing 8+ MB per frame;
    /// `bgra` itself remains 100% bit-exact for temporal Inter/residual decode).
    display_bgra_ring: [Arc<Vec<u8>>; 3],
    display_ring_idx: usize,
    /// Per-tile non-SCC video lossy scale (`0` = lossless/SCC/TextRamp, `1` = Full-Res DCT,
    /// `2` = Half-Res DCT, `4` = Quarter-Res DCT) used to gate cross-tile `64x64` deblocking.
    pub(super) tile_video_scale: Vec<u8>,
    /// Quality level of the most recent non-SCC video DCT tile, preserved across lossless refresh
    /// packets so cross-tile deblocking strength does not abruptly pop during refinement.
    last_video_quality: u8,
    /// The filters of the picture shown last, if it had any.
    shown_with: Option<Filters>,
    /// Reusable snapshot of `bgra` before the current frame, populated when `FLAG_FRAME_MV | FLAG_PREV_REF` is set.
    prev_bgra: Arc<Vec<u8>>,
    /// Framebuffers the UI may still be showing, for later frames to use once it is not.
    spare_bgra: Vec<Arc<Vec<u8>>>,
    /// Tiles where `prev_bgra` may differ from `bgra`; empty when nothing is known.
    prev_stale: Vec<bool>,
    /// Lazily allocated DCT plane scratch buffers so lossless frames avoid zeroing ~104 KiB on the stack.
    dct_scratch: Option<Box<DctDecodeScratch>>,
    /// Reusable per-worker DCT scratch pool for parallel row-band decode of `CHUNKED_MAGIC_BIT` packets.
    parallel_dct_scratch: Vec<Box<DctDecodeScratch>>,
    /// Sparse cache of Pass-1 spectral base coefficients for tiles awaiting Pass-2 HF refinement.
    pub(super) spectral_cache: HashMap<usize, DecoderSpectralTile>,
    /// Deterministic 512-slot Persistent Tile Cache kept in lockstep with `SmartTileEncoder`.
    pub(super) tile_cache: Box<TileRingCache>,
    h264: Option<h264::Decoder>,
    /// The decoder of the pictures of half the size.
    h264_half: Option<h264::Decoder>,
}

impl SmartTileDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode a `SmartTile` packet into the persistent reference BGRA framebuffer and return a clone.
    pub fn decode(&mut self, width: u32, height: u32, payload: &[u8]) -> Result<Vec<u8>> {
        let _ = self.decode_with_damage(width, height, payload)?;
        Ok((*self.bgra).clone())
    }

    /// Give back the framebuffers that only motion needs, after the last one is over.
    pub fn release_spare_frames(&mut self) {
        self.spare_bgra = Vec::new();
        self.display_bgra_ring = Default::default();
        self.prev_bgra = Arc::default();
        self.prev_stale.clear();
    }

    /// Decode a `SmartTile` packet into the persistent BGRA framebuffer, returning a shared
    /// `Arc<Vec<u8>>` (zero-copy when the UI thread has finished presenting the previous frame)
    /// and the list of damaged physical pixel rectangles `(x, y, w, h)` for partial compositor damage.
    pub fn decode_with_damage(
        &mut self,
        width: u32,
        height: u32,
        payload: &[u8],
    ) -> Result<(Arc<Vec<u8>>, Vec<(i32, i32, i32, i32)>)> {
        let t_start = Instant::now();
        let expected_len = validate_frame_dims(width, height)?;
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let max_tiles = cols * rows;
        if payload.starts_with(&H264_MAGIC.to_le_bytes()) {
            let (mut damage, rest) = self.decode_h264_picture(width, height, &payload[4..])?;
            if rest.starts_with(&H264_MAGIC.to_le_bytes()) {
                bail!("H.264 picture inside another one");
            }
            if !rest.is_empty() {
                damage.extend(self.decode_with_damage(width, height, rest)?.1);
            }
            self.show_with(None, &mut damage);
            return Ok((Arc::clone(&self.bgra), damage));
        }
        let max_uncompressed = expected_len
            .saturating_add(max_tiles.saturating_mul(32))
            .saturating_add(4096)
            .min(MAX_DECODED_FRAME_BYTES + 2 * 1024 * 1024);
        let (header, mut contents) = Contents::unpack(payload, max_uncompressed)?;
        let t_raw = Instant::now();

        let mut pending = self.swap_frames(width, height, header, &contents);
        let mut changes = self.fit_frame(width, height, header);
        let mut pos = Header::LEN;
        for _ in 0..header.num_copy_rects {
            let op = read_copy_rect(&contents.raw, &mut pos, (width, height))?;
            self.copy_rect(op, &mut changes);
        }
        let frame_mv = if header.has(FLAG_FRAME_MV) {
            Some(read_frame_mv(&contents.raw, &mut pos)?)
        } else {
            None
        };
        // Left empty, so that the next snapshot is a full copy, if decoding fails below.
        let mut prev_stale = std::mem::take(&mut self.prev_stale);
        mark_stale_rects(&mut prev_stale, cols, &changes.damage);
        if header.has_prev() {
            if pending.tiles.is_empty() {
                self.snapshot_frame(&mut prev_stale);
            }
            changes.mvs.resize(max_tiles, [(0, 0); 4]);
        }
        let num_tiles = read_tile_count(&contents.raw, &mut pos, max_tiles)?;

        let quality = header.quality;
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);
        if !contents.chunks.is_empty() && !chunks_are_bands(&contents.chunks, rows, num_tiles, pos)
        {
            contents.join()?;
            let len = contents.raw.len();
            bail!("chunked SmartTile band metadata invalid for parallel decode (raw len {len})");
        }
        let packet = PacketTiles {
            raw: &contents.raw,
            size: (width, height),
            quality,
            quant: (&luma_q, &chroma_q),
            has_tile_aq: header.has(FLAG_TILE_AQ),
            chroma_444: header.has(FLAG_CHROMA_444),
            has_prev: header.has_prev(),
            frame_mv,
        };
        if contents.chunks.is_empty() {
            self.decode_tiles(packet, pos, num_tiles, &mut pending, &mut changes)?;
        } else {
            let done = decode_bands(
                &contents.chunks,
                pos,
                packet,
                &self.prev_bgra,
                Arc::make_mut(&mut self.bgra).as_mut_slice(),
                &mut self.parallel_dct_scratch,
            )?;
            for tile in done {
                self.spectral_cache
                    .remove(&(tile.at.ty as usize * cols + tile.at.tx as usize));
                self.tile_done(tile, packet, &mut changes);
            }
        }

        let filters = self.filters(quality, changes.any_mvs);
        let slot = filters.any().then(|| self.unused_display_slot());
        let shown = slot
            .and_then(|i| Arc::get_mut(&mut self.display_bgra_ring[i]))
            .map(|d| d.as_mut_slice());
        let bgra = Arc::make_mut(&mut self.bgra);
        pending.finish(bgra, &self.prev_bgra, packet, shown)?;
        mark_stale_rects(&mut prev_stale, cols, &changes.damage);
        self.prev_stale = prev_stale;
        self.show_with(filters.any().then_some(filters), &mut changes.damage);
        tracing::debug!(
            tiles = num_tiles,
            decompress_us = t_raw.duration_since(t_start).as_micros() as u64,
            tiles_us = t_raw.elapsed().as_micros() as u64,
            "decoded SmartTile tiles"
        );
        let Some(slot) = slot else {
            return Ok((Arc::clone(&self.bgra), changes.damage));
        };
        self.apply_filters(filters, slot, &changes.mvs);
        Ok((Arc::clone(&self.display_bgra_ring[slot]), changes.damage))
    }

    /// With most tiles changing in a scroll, the frame before it becomes the snapshot as it is
    /// and this one is written to another framebuffer: one copy of the frame instead of two.
    /// Returns what that leaves to be copied, or nothing for any other frame.
    fn swap_frames(
        &mut self,
        width: u32,
        height: u32,
        header: Header,
        contents: &Contents,
    ) -> PendingTiles {
        let max_tiles = (width.div_ceil(TILE_SIZE) * height.div_ceil(TILE_SIZE)) as usize;
        let len = width as usize * height as usize * 4;
        let mut pos = Header::LEN;
        let raw = &contents.raw;
        if !header.has(FLAG_FRAME_MV)
            || header.has(FLAG_KEYFRAME)
            || header.num_copy_rects != 0
            || !contents.chunks.is_empty()
            || (width, height) != (self.width, self.height)
            || self.bgra.len() != len
        {
            return PendingTiles::default();
        }
        let (Ok((dx, dy)), Ok(tiles)) = (
            read_frame_mv(raw, &mut pos),
            read_tile_count(raw, &mut pos, max_tiles),
        ) else {
            return PendingTiles::default();
        };
        if tiles * 2 < max_tiles {
            return PendingTiles::default();
        }
        self.spare_bgra.push(std::mem::take(&mut self.prev_bgra));
        let frame = unused_frame(&mut self.spare_bgra, len);
        self.prev_bgra = std::mem::replace(&mut self.bgra, frame);
        self.prev_stale.clear();
        self.prev_stale.resize(max_tiles, false);
        PendingTiles {
            tiles: vec![PendingTile::Unchanged; max_tiles],
            mv: (dx.into(), dy.into()),
            later: Vec::new(),
        }
    }

    /// Give the frame its size, and forget what a keyframe replaces.
    fn fit_frame(&mut self, width: u32, height: u32, header: Header) -> Changes {
        let (old_w, old_h) = (self.width, self.height);
        let len = width as usize * height as usize * 4;
        let bgra = Arc::make_mut(&mut self.bgra);
        let resized = (width, height) != (old_w, old_h);
        if !header.has(FLAG_KEYFRAME) && !resized && bgra.len() == len {
            return Changes::default();
        }
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let mut decoded = vec![false; cols * rows];
        if header.has(FLAG_KEYFRAME)
            && header.has(FLAG_RESIZE_OVERLAP)
            && resized
            && old_w > 0
            && old_h > 0
            && bgra.len() == (old_w as usize) * (old_h as usize) * 4
        {
            *bgra = resize_bgra_preserve_overlap(bgra, old_w, old_h, width, height);
            let old_cols = old_w.div_ceil(TILE_SIZE) as usize;
            let old_rows = old_h.div_ceil(TILE_SIZE) as usize;
            let has_scales = self.tile_video_scale.len() == old_cols * old_rows;
            let mut scales = vec![0u8; cols * rows];
            for ty in 0..rows {
                for tx in 0..cols {
                    // Tiles that were there in full.
                    let right = ((tx as u32 + 1) * TILE_SIZE).min(width);
                    let bottom = ((ty as u32 + 1) * TILE_SIZE).min(height);
                    if right <= old_w && bottom <= old_h {
                        decoded[ty * cols + tx] = true;
                        if has_scales {
                            scales[ty * cols + tx] = self.tile_video_scale[ty * old_cols + tx];
                        }
                    }
                }
            }
            self.tile_video_scale = scales;
        } else {
            bgra.resize(len, 0);
            self.tile_video_scale.clear();
            self.tile_video_scale.resize(cols * rows, 0);
            self.tile_cache.clear();
        }
        self.spectral_cache.clear();
        self.width = width;
        self.height = height;
        Changes {
            damage: vec![(0, 0, width as i32, height as i32)],
            decoded,
            ..Changes::default()
        }
    }

    fn copy_rect(&mut self, op: CopyRectOp, changes: &mut Changes) {
        let bgra = Arc::make_mut(&mut self.bgra);
        apply_copy_rect(bgra, self.width, self.height, op);
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let tile = TILE_SIZE as usize;
        let (x, y) = (op.dst_x as usize, op.dst_y as usize);
        for ty in y / tile..(y + op.h as usize).div_ceil(tile) {
            for tx in x / tile..(x + op.w as usize).div_ceil(tile) {
                let tidx = ty * cols + tx;
                self.tile_video_scale[tidx] = 0;
                self.spectral_cache.remove(&tidx);
            }
        }
        if !changes.whole_frame() {
            let rect = (op.dst_x, op.dst_y, op.w, op.h);
            changes
                .damage
                .push((rect.0.into(), rect.1.into(), rect.2.into(), rect.3.into()));
        }
    }

    /// Make `prev_bgra` the frame as it is now, before tiles are decoded into it.
    fn snapshot_frame(&mut self, stale: &mut Vec<bool>) {
        if Arc::get_mut(&mut self.prev_bgra).is_none() {
            // Still on screen.
            let frame = unused_frame(&mut self.spare_bgra, self.bgra.len());
            self.spare_bgra
                .push(std::mem::replace(&mut self.prev_bgra, frame));
            stale.clear();
        }
        let prev = Arc::get_mut(&mut self.prev_bgra).expect("just made unique");
        sync_stale_tiles(prev, &self.bgra, stale, self.width, self.height);
        #[cfg(test)]
        assert!(
            *self.prev_bgra == *self.bgra,
            "a decoded tile was not marked stale"
        );
    }

    /// The rectangle `(x, y, w, h)` of a tile and what is up to `margin` pixels from it.
    fn rect_around(&self, tidx: usize, margin: u32) -> (i32, i32, i32, i32) {
        let cols = self.width.div_ceil(TILE_SIZE);
        let (x, y) = (
            tidx as u32 % cols * TILE_SIZE,
            tidx as u32 / cols * TILE_SIZE,
        );
        let (l, t) = (x.saturating_sub(margin), y.saturating_sub(margin));
        let r = (x + TILE_SIZE + margin).min(self.width);
        let b = (y + TILE_SIZE + margin).min(self.height);
        (l as i32, t as i32, (r - l) as i32, (b - t) as i32)
    }

    /// Take note of a decoded tile.
    fn tile_done(&mut self, tile: TileDone, packet: PacketTiles, changes: &mut Changes) {
        let tidx = tile.at.ty as usize * packet.cols() + tile.at.tx as usize;
        if let Some(mvs) = tile.mvs {
            changes.mvs[tidx] = mvs;
            changes.any_mvs = true;
        }
        let old_scale = std::mem::replace(&mut self.tile_video_scale[tidx], tile.video_scale);
        if tile.video_scale > 0 {
            self.last_video_quality = packet.quality;
        }
        if changes.whole_frame() {
            changes.decoded[tidx] = true;
            return;
        }
        // The filters across the edges of video tiles reach up to 4 pixels into the next ones.
        let margin = if old_scale > 0 || tile.video_scale > 0 {
            4
        } else {
            0
        };
        changes.damage.push(self.rect_around(tidx, margin));
    }
}
