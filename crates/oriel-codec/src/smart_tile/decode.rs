//! The decoder of one window: it keeps the reference, and the picture to show made from it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::smart_tile::caches::{RowColorCache, TileRingCache};
use crate::smart_tile::color::{
    bgra_tile_to_alpha_half, bgra_tile_to_alpha_hpel, bgra_tile_to_alpha_quarter,
    bgra_tile_to_ycbcr420_half, bgra_tile_to_ycbcr420_hpel, bgra_tile_to_ycbcr420_quad_mvs,
    bgra_tile_to_ycbcr420_quarter, bgra_tile_to_ycbcr444_hpel, ycbcr420_cfl_to_bgra_tile,
    ycbcr420_half_to_bgra_tile, ycbcr420_quarter_to_bgra_tile, ycbcr420_to_bgra_tile,
    ycbcr444_to_bgra_tile,
};
use crate::smart_tile::compression::{decompress_lz4_bounded, decompress_single_lz4_or_rans};
use crate::smart_tile::decode::band::decode_gpu_batch_band;
use crate::smart_tile::decode::copies::{
    decode_masked_tile, end_of_batch_tile, skip_masked_tile, LaterTile, PacketTiles, PendingTile,
    PendingTiles,
};
use crate::smart_tile::decode::lossless::{
    decode_lossless_med_tile, decode_lossless_residual_tile,
};
use crate::smart_tile::decode::plane::{decode_plane, decode_plane_ext};
use crate::smart_tile::decode::screen::{
    decode_intrabc_tile, decode_palette_tile, decode_solid_tile, decode_text_ramp_tile,
};
use crate::smart_tile::decode::spectral::{decode_plane_spectral_base, decode_plane_spectral_hf};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, validate_frame_dims, FLAG_CHROMA_444, FLAG_FRAME_MV, FLAG_KEYFRAME,
    FLAG_PREV_REF, FLAG_RESIZE_OVERLAP, FLAG_TILE_AQ, H264_MAGIC, MAX_DECODED_FRAME_BYTES,
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_ALPHA, MODE_FLAG_LOCAL_MV, MODE_FLAG_MV, MODE_FLAG_SUBBLOCK_MASK, MODE_INTRABC,
    MODE_LOSSLESS_RAW, MODE_LOSSLESS_RESIDUAL, MODE_LOSSLESS_XOR, MODE_MV_SKIP, MODE_PALETTE,
    MODE_SOLID, MODE_TEXT_RAMP, PACKET_VERSION, SPECTRAL_SPLIT, SUBTILE_MV_SENTINEL, TILE_SIZE,
};
use crate::smart_tile::pixels::{
    apply_copy_rect, copy_tile_from_prev, mark_stale, resize_bgra_preserve_overlap,
    sync_stale_tiles, xor_decode_row, CopyRectOp,
};
use crate::smart_tile::postfilter::cdef::apply_cdef_video_tiles;
use crate::smart_tile::postfilter::chroma::smooth_scaled_chroma_video_tiles;
use crate::smart_tile::postfilter::has_adjacent_video_seams;
use crate::smart_tile::postfilter::obmc::apply_obmc_video_seams;
use crate::smart_tile::postfilter::seams::deblock_cross_tile_video_seams;
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
use crate::smart_tile::rans;
use crate::{h264, pool};

mod band;
mod copies;
pub(super) mod lossless;
mod picture;
pub(super) mod plane;
mod screen;
pub(super) mod spectral;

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

struct DctDecodeScratch {
    ref_y: [i32; 64 * 64],
    ref_cb: [i32; 32 * 32],
    ref_cr: [i32; 32 * 32],
    ref_a: [i32; 64 * 64],
    recon_y: [i32; 64 * 64],
    recon_cb: [i32; 32 * 32],
    recon_cr: [i32; 32 * 32],
    recon_a: [i32; 64 * 64],
    ref_hy: [i32; 32 * 32],
    ref_hcb: [i32; 16 * 16],
    ref_hcr: [i32; 16 * 16],
    ref_ha: [i32; 32 * 32],
    recon_hy: [i32; 32 * 32],
    recon_hcb: [i32; 16 * 16],
    recon_hcr: [i32; 16 * 16],
    recon_ha: [i32; 32 * 32],
    ref_qy: [i32; 16 * 16],
    ref_qcb: [i32; 8 * 8],
    ref_qcr: [i32; 8 * 8],
    ref_qa: [i32; 16 * 16],
    recon_qy: [i32; 16 * 16],
    recon_qcb: [i32; 8 * 8],
    recon_qcr: [i32; 8 * 8],
    recon_qa: [i32; 16 * 16],
    ref_cb444: [i32; 64 * 64],
    ref_cr444: [i32; 64 * 64],
    recon_cb444: [i32; 64 * 64],
    recon_cr444: [i32; 64 * 64],
}

impl Default for DctDecodeScratch {
    fn default() -> Self {
        Self {
            ref_y: [0; 64 * 64],
            ref_cb: [0; 32 * 32],
            ref_cr: [0; 32 * 32],
            ref_a: [0; 64 * 64],
            recon_y: [0; 64 * 64],
            recon_cb: [0; 32 * 32],
            recon_cr: [0; 32 * 32],
            recon_a: [0; 64 * 64],
            ref_hy: [0; 32 * 32],
            ref_hcb: [0; 16 * 16],
            ref_hcr: [0; 16 * 16],
            ref_ha: [0; 32 * 32],
            recon_hy: [0; 32 * 32],
            recon_hcb: [0; 16 * 16],
            recon_hcr: [0; 16 * 16],
            recon_ha: [0; 32 * 32],
            ref_qy: [0; 16 * 16],
            ref_qcb: [0; 8 * 8],
            ref_qcr: [0; 8 * 8],
            ref_qa: [0; 16 * 16],
            recon_qy: [0; 16 * 16],
            recon_qcb: [0; 8 * 8],
            recon_qcr: [0; 8 * 8],
            recon_qa: [0; 16 * 16],
            ref_cb444: [0; 64 * 64],
            ref_cr444: [0; 64 * 64],
            recon_cb444: [0; 64 * 64],
            recon_cr444: [0; 64 * 64],
        }
    }
}

/// Cached Pass-1 quantized spectral base coefficients (`zi = 0..SPECTRAL_SPLIT`) for an Intra
/// tile awaiting Spectral Pass 2 (`MODE_FLAG_SPECTRAL_HF`).
pub(super) struct DecoderSpectralTile {
    quality: u8,
    is_scc: bool,
    alpha_cb: i8,
    alpha_cr: i8,
    /// Quantized Pass-1 coefficients (`(num_luma + 2 * num_chroma) * SPECTRAL_SPLIT` `i16`s).
    q_base: Vec<i16>,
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
            return Ok((Arc::clone(&self.bgra), damage));
        }
        let max_uncompressed = expected_len
            .saturating_add(max_tiles.saturating_mul(32))
            .saturating_add(4096)
            .min(MAX_DECODED_FRAME_BYTES + 2 * 1024 * 1024);

        let is_chunked_payload = payload.len() >= 4
            && (u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]])
                & rans::CHUNKED_MAGIC_BIT)
                != 0;
        let (chunk_total_raw, chunk_spans, chunk0_raw, fallback_raw) = if is_chunked_payload {
            let (total_raw, spans) = rans::parse_chunked_spans(payload, max_uncompressed)
                .context("failed to parse chunked SmartTile header")?;
            let raw0 = decompress_single_lz4_or_rans(spans[0].comp, spans[0].orig_len)
                .context("failed to decompress chunked SmartTile chunk 0")?;
            if raw0.len() != spans[0].orig_len {
                bail!(
                    "chunk 0 decoded to {} bytes, expected {}",
                    raw0.len(),
                    spans[0].orig_len
                );
            }
            (total_raw, Some(spans), Some(raw0), None)
        } else {
            let buf = decompress_lz4_bounded(payload, max_uncompressed)
                .context("failed to decompress SmartTile packet")?;
            (buf.len(), None, None, Some(buf))
        };
        let header_buf: &[u8] = chunk0_raw
            .as_deref()
            .or(fallback_raw.as_deref())
            .expect("either chunk0 or full raw buffer is present");
        if header_buf.len() < 8 {
            bail!("SmartTile packet too short: {} bytes", header_buf.len());
        }
        let version = header_buf[0];
        if version != PACKET_VERSION {
            bail!("unsupported SmartTile packet version: {version}");
        }
        let flags = header_buf[1];
        if (flags & !0x3F) != 0 {
            bail!("reserved SmartTile header flag bits set: {flags:#x}");
        }
        if (flags & FLAG_TILE_AQ) != 0 && (flags & FLAG_CHROMA_444) != 0 {
            bail!("invalid mutually exclusive SmartTile flags FLAG_TILE_AQ | FLAG_CHROMA_444");
        }
        let quality = header_buf[2];
        let num_copy_rects = header_buf[3] as usize;
        if num_copy_rects > 16 {
            bail!("SmartTile copy_rect count {num_copy_rects} exceeds limit 16");
        }
        let mut pos = 4usize;

        // If this is a chunked packet that cannot take the fused parallel path (e.g. CopyRect or 4:4:4),
        // assemble the full contiguous `raw` buffer using the persistent pool and decode serially.
        let header_min_len =
            4 + num_copy_rects * 12 + if (flags & FLAG_FRAME_MV) != 0 { 4 } else { 0 } + 4;
        let can_fast_chunked = chunk_spans.as_ref().is_some_and(|spans| {
            num_copy_rects == 0
                && (flags & FLAG_CHROMA_444) == 0
                && header_buf.len() >= header_min_len
                && spans.len() >= 2
                && spans.len() <= 8
                // `compress_packet_parallel` cuts anywhere.
                && spans.iter().any(|s| s.tile_count > 0)
        });
        let raw_holder: Vec<u8>;
        let raw: &[u8] = if let Some(ref buf) = fallback_raw {
            buf.as_slice()
        } else if can_fast_chunked {
            chunk0_raw.as_deref().unwrap()
        } else {
            let spans = chunk_spans.as_ref().unwrap();
            let raw0 = chunk0_raw.as_deref().unwrap();
            let mut full = vec![0u8; chunk_total_raw];
            full[..raw0.len()].copy_from_slice(raw0);
            let mut rem = &mut full[raw0.len()..];
            let mut dst_slices = Vec::with_capacity(spans.len() - 1);
            for s in &spans[1..] {
                let (head, tail) = rem.split_at_mut(s.orig_len);
                dst_slices.push(head);
                rem = tail;
            }
            let res_slots: Vec<std::sync::Mutex<Option<Result<()>>>> = (1..spans.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let jobs: Vec<_> = spans[1..]
                .iter()
                .zip(dst_slices)
                .zip(res_slots.iter())
                .map(|((span, dst), slot)| {
                    move || {
                        let r = (|| {
                            let dec = decompress_single_lz4_or_rans(span.comp, span.orig_len)?;
                            if dec.len() != span.orig_len {
                                bail!(
                                    "chunk decoded to {} bytes, expected {}",
                                    dec.len(),
                                    span.orig_len
                                );
                            }
                            dst.copy_from_slice(&dec);
                            Ok(())
                        })();
                        *slot.lock().unwrap() = Some(r);
                    }
                })
                .collect();
            pool::par_run_scoped(jobs);
            for slot in res_slots {
                slot.into_inner().unwrap().unwrap()?;
            }
            raw_holder = full;
            raw_holder.as_slice()
        };

        let t_raw = Instant::now();
        // With most tiles changing in a scroll, the frame before it becomes the snapshot as it is
        // and this one is written to another framebuffer: one copy of the frame instead of two.
        let mut pending = PendingTiles::default();
        if (flags & (FLAG_KEYFRAME | FLAG_FRAME_MV)) == FLAG_FRAME_MV
            && num_copy_rects == 0
            && !can_fast_chunked
            && (width, height) == (self.width, self.height)
            && self.bgra.len() == expected_len
            && raw.len() >= 12
        {
            let tiles = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            if tiles * 2 >= max_tiles && tiles <= max_tiles {
                self.spare_bgra.push(std::mem::take(&mut self.prev_bgra));
                let frame = unused_frame(&mut self.spare_bgra, expected_len);
                self.prev_bgra = std::mem::replace(&mut self.bgra, frame);
                self.prev_stale.clear();
                self.prev_stale.resize(max_tiles, false);
                pending.tiles = vec![PendingTile::Unchanged; max_tiles];
                let mv = |i: usize| i32::from(i16::from_le_bytes([raw[i], raw[i + 1]]));
                pending.mv = (mv(4), mv(6));
            }
        }
        let bgra_mut = Arc::make_mut(&mut self.bgra);
        let full_damage = (flags & FLAG_KEYFRAME) != 0
            || width != self.width
            || height != self.height
            || bgra_mut.len() != expected_len;
        let mut decoded_tile_mask = Vec::new();
        if full_damage {
            let old_w = self.width;
            let old_h = self.height;
            let preserve_overlap = (flags & FLAG_KEYFRAME) != 0
                && (flags & FLAG_RESIZE_OVERLAP) != 0
                && (width != old_w || height != old_h)
                && old_w > 0
                && old_h > 0
                && bgra_mut.len() == (old_w as usize) * (old_h as usize) * 4;
            decoded_tile_mask.resize(max_tiles, false);
            if preserve_overlap {
                let old_cols = old_w.div_ceil(TILE_SIZE) as usize;
                let old_rows = old_h.div_ceil(TILE_SIZE) as usize;
                let mut new_scales = vec![0u8; max_tiles];
                *bgra_mut = resize_bgra_preserve_overlap(bgra_mut, old_w, old_h, width, height);
                for ty in 0..rows {
                    let y0 = (ty as u32) * TILE_SIZE;
                    let th = (height - y0).min(TILE_SIZE);
                    if y0 + th > old_h {
                        continue;
                    }
                    for tx in 0..cols {
                        let x0 = (tx as u32) * TILE_SIZE;
                        let tw = (width - x0).min(TILE_SIZE);
                        if x0 + tw <= old_w {
                            decoded_tile_mask[ty * cols + tx] = true;
                            if ty < old_rows
                                && tx < old_cols
                                && self.tile_video_scale.len() == old_cols * old_rows
                            {
                                new_scales[ty * cols + tx] =
                                    self.tile_video_scale[ty * old_cols + tx];
                            }
                        }
                    }
                }
                self.tile_video_scale = new_scales;
            } else {
                bgra_mut.resize(expected_len, 0);
                self.tile_video_scale.clear();
                self.tile_video_scale.resize(max_tiles, 0);
                self.tile_cache.clear();
            }
            self.spectral_cache.clear();
            self.width = width;
            self.height = height;
        }

        let mut damage = Vec::new();
        if full_damage {
            damage.push((0, 0, width as i32, height as i32));
        }

        // 1. Apply CopyRect ops in-place.
        for _ in 0..num_copy_rects {
            if pos + 12 > raw.len() {
                bail!("unexpected EOF reading CopyRectOp");
            }
            let op = CopyRectOp {
                dst_x: u16::from_le_bytes([raw[pos], raw[pos + 1]]),
                dst_y: u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]),
                w: u16::from_le_bytes([raw[pos + 4], raw[pos + 5]]),
                h: u16::from_le_bytes([raw[pos + 6], raw[pos + 7]]),
                src_x: u16::from_le_bytes([raw[pos + 8], raw[pos + 9]]),
                src_y: u16::from_le_bytes([raw[pos + 10], raw[pos + 11]]),
            };
            pos += 12;
            if op.w == 0
                || op.h == 0
                || (op.src_x as u32 + op.w as u32) > width
                || (op.dst_x as u32 + op.w as u32) > width
                || (op.src_y as u32 + op.h as u32) > height
                || (op.dst_y as u32 + op.h as u32) > height
            {
                bail!(
                    "SmartTile CopyRectOp out of bounds: src=({},{}) dst=({},{}) size={}x{} frame={}x{}",
                    op.src_x, op.src_y, op.dst_x, op.dst_y, op.w, op.h, width, height
                );
            }
            apply_copy_rect(bgra_mut, width, height, op);
            if op.w > 0 && op.h > 0 && self.tile_video_scale.len() == cols * rows {
                let tx0 = (op.dst_x as usize) / (TILE_SIZE as usize);
                let ty0 = (op.dst_y as usize) / (TILE_SIZE as usize);
                let tx1 = ((op.dst_x as usize + op.w as usize).saturating_sub(1)
                    / (TILE_SIZE as usize))
                    .min(cols - 1);
                let ty1 = ((op.dst_y as usize + op.h as usize).saturating_sub(1)
                    / (TILE_SIZE as usize))
                    .min(rows - 1);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let idx = ty * cols + tx;
                        self.tile_video_scale[idx] = 0;
                        self.spectral_cache.remove(&idx);
                    }
                }
            }
            if !full_damage {
                damage.push((op.dst_x as i32, op.dst_y as i32, op.w as i32, op.h as i32));
            }
        }

        // 2. Optional frame-level scroll motion vector `(mv_dx, mv_dy)` and/or previous-frame snapshot.
        let frame_mv: Option<(i16, i16)> = if (flags & FLAG_FRAME_MV) != 0 {
            if pos + 4 > raw.len() {
                bail!("unexpected EOF reading SmartTile frame MV");
            }
            let dx = i16::from_le_bytes([raw[pos], raw[pos + 1]]);
            let dy = i16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
            pos += 4;
            Some((dx, dy))
        } else {
            None
        };
        let has_prev_snapshot = (flags & (FLAG_FRAME_MV | FLAG_PREV_REF)) != 0;
        // Left empty, so that the next snapshot is a full copy, if decoding fails below.
        let mut prev_stale = std::mem::take(&mut self.prev_stale);
        mark_stale_rects(&mut prev_stale, cols, &damage);
        let mut frame_local_mvs: Vec<[(i8, i8); 4]> = Vec::new();
        let mut any_local_mv_decoded = false;
        if has_prev_snapshot && pending.tiles.is_empty() {
            if Arc::get_mut(&mut self.prev_bgra).is_none() {
                // Still on screen.
                let frame = unused_frame(&mut self.spare_bgra, expected_len);
                self.spare_bgra
                    .push(std::mem::replace(&mut self.prev_bgra, frame));
                prev_stale.clear();
            }
            sync_stale_tiles(
                Arc::get_mut(&mut self.prev_bgra).expect("just made unique"),
                bgra_mut,
                &mut prev_stale,
                width,
                height,
            );
            #[cfg(test)]
            assert!(
                *self.prev_bgra == *bgra_mut,
                "a decoded tile was not marked stale"
            );
        }
        if has_prev_snapshot {
            frame_local_mvs.resize(max_tiles, [(0, 0); 4]);
        }

        if pos + 4 > raw.len() {
            bail!("unexpected EOF reading SmartTile tile count");
        }
        let num_tiles =
            u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        pos += 4;
        if num_tiles > max_tiles {
            bail!("SmartTile tile count {num_tiles} exceeds grid maximum {max_tiles}");
        }

        let luma_q = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, quality);
        let has_tile_aq = (flags & FLAG_TILE_AQ) != 0;
        let is_chroma_444 = (flags & FLAG_CHROMA_444) != 0;
        let mut spectral_q_cache: Option<(u8, [i32; 64], [i32; 64])> = None;
        let stride = width as usize * 4;
        let dct_scratch = &mut self.dct_scratch;
        let mut row_cache = RowColorCache::new();
        let packet = PacketTiles {
            raw,
            size: (width, height),
            quality,
            quant: (&luma_q, &chroma_q),
            has_tile_aq,
            frame_mv,
        };

        let can_parallel_decode = can_fast_chunked
            && chunk_spans.as_ref().is_some_and(|spans| {
                num_tiles >= 64 && {
                    let mut tile_sum = 0usize;
                    let mut prev_ty_end = 0usize;
                    let mut ok = true;
                    for (bi, s) in spans.iter().enumerate() {
                        let ts = s.ty_start as usize;
                        let te = s.ty_end as usize;
                        if s.tile_count == 0
                            || ts >= te
                            || te > rows
                            || ts < prev_ty_end
                            || (bi == 0 && pos > s.orig_len)
                        {
                            ok = false;
                            break;
                        }
                        prev_ty_end = te;
                        tile_sum += s.tile_count as usize;
                    }
                    ok && tile_sum == num_tiles
                }
            });

        if can_parallel_decode {
            let spans = chunk_spans.as_ref().unwrap();
            let raw0 = chunk0_raw.as_deref().unwrap();
            let num_bands = spans.len();
            while self.parallel_dct_scratch.len() < num_bands {
                self.parallel_dct_scratch
                    .push(Box::new(DctDecodeScratch::default()));
            }
            let prev_ref: &[u8] = &self.prev_bgra;
            let header_end = pos;

            // Split `bgra_mut` into disjoint full-width row bands matching `[ty_start, ty_end)`.
            let mut band_slices: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(num_bands);
            let mut rem: &mut [u8] = bgra_mut;
            let mut cur_y = 0usize;
            for sp in spans {
                let ts = sp.ty_start as usize;
                let te = sp.ty_end as usize;
                let skip_y = (ts * TILE_SIZE as usize).saturating_sub(cur_y);
                if skip_y > 0 {
                    let (_, after_skip) = rem.split_at_mut(skip_y * stride);
                    rem = after_skip;
                }
                let base_y0 = ts * TILE_SIZE as usize;
                let end_y = (te * TILE_SIZE as usize).min(height as usize);
                let band_h = end_y - base_y0;
                let (band, rest) = rem.split_at_mut(band_h * stride);
                rem = rest;
                cur_y = end_y;
                band_slices.push((ts, te, band));
            }
            let scratches: Vec<&mut DctDecodeScratch> = self
                .parallel_dct_scratch
                .iter_mut()
                .take(num_bands)
                .map(|b| b.as_mut())
                .collect();

            let result_slots: Vec<
                std::sync::Mutex<
                    Option<Result<Vec<(usize, u8, Option<[(i8, i8); 4]>, (i32, i32, i32, i32))>>>,
                >,
            > = (0..num_bands)
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let jobs: Vec<_> = spans
                .iter()
                .enumerate()
                .zip(band_slices)
                .zip(scratches)
                .zip(result_slots.iter())
                .map(|((((bi, sp), (ts, te, band)), sc), slot)| {
                    let tile_count = sp.tile_count as usize;
                    let base_y0 = (ts as u32) * TILE_SIZE;
                    let lq = &luma_q;
                    let cq = &chroma_q;
                    let comp = sp.comp;
                    let orig_len = sp.orig_len;
                    move || {
                        // Chunk 0 is already decompressed and hot in L2 cache; chunks 1..N fuse
                        // decompression + tile decode in the same worker with zero inter-stage barrier.
                        let res = if bi == 0 {
                            decode_gpu_batch_band(
                                &raw0[header_end..],
                                tile_count,
                                ts as u32,
                                te as u32,
                                base_y0,
                                width,
                                height,
                                cols,
                                quality,
                                has_tile_aq,
                                has_prev_snapshot,
                                frame_mv,
                                prev_ref,
                                band,
                                lq,
                                cq,
                                sc,
                            )
                        } else {
                            decompress_single_lz4_or_rans(comp, orig_len).and_then(|dec| {
                                if dec.len() != orig_len {
                                    bail!(
                                        "chunk decoded to {} bytes, expected {orig_len}",
                                        dec.len()
                                    );
                                }
                                decode_gpu_batch_band(
                                    &dec,
                                    tile_count,
                                    ts as u32,
                                    te as u32,
                                    base_y0,
                                    width,
                                    height,
                                    cols,
                                    quality,
                                    has_tile_aq,
                                    has_prev_snapshot,
                                    frame_mv,
                                    prev_ref,
                                    band,
                                    lq,
                                    cq,
                                    sc,
                                )
                            })
                        };
                        *slot.lock().unwrap() = Some(res);
                    }
                })
                .collect();
            pool::par_run_scoped(jobs);

            for slot in result_slots {
                for (tidx, new_video_scale, tile_lmv, dmg_rect) in
                    slot.into_inner().unwrap().unwrap()?
                {
                    self.spectral_cache.remove(&tidx);
                    if let Some(lmv) = tile_lmv {
                        if tidx < frame_local_mvs.len() {
                            frame_local_mvs[tidx] = lmv;
                            any_local_mv_decoded = true;
                        }
                    }
                    let prev_video_scale = if tidx < self.tile_video_scale.len() {
                        let prev = self.tile_video_scale[tidx];
                        self.tile_video_scale[tidx] = new_video_scale;
                        prev
                    } else {
                        0
                    };
                    if new_video_scale > 0 {
                        self.last_video_quality = quality;
                    }
                    if !full_damage {
                        if prev_video_scale > 0 || new_video_scale > 0 {
                            let dx0 = (dmg_rect.0 - 4).max(0);
                            let dy0 = (dmg_rect.1 - 4).max(0);
                            let dx1 = (dmg_rect.0 + dmg_rect.2 + 4).min(width as i32);
                            let dy1 = (dmg_rect.1 + dmg_rect.3 + 4).min(height as i32);
                            damage.push((dx0, dy0, dx1 - dx0, dy1 - dy0));
                        } else {
                            damage.push(dmg_rect);
                        }
                    }
                    if !decoded_tile_mask.is_empty() {
                        decoded_tile_mask[tidx] = true;
                    }
                }
            }
            pos = raw.len();
        } else if can_fast_chunked {
            // Valid chunked header whose band metadata failed parallel validation; assemble full raw and decode serially.
            let spans = chunk_spans.as_ref().unwrap();
            let raw0 = chunk0_raw.as_deref().unwrap();
            let mut full = vec![0u8; chunk_total_raw];
            full[..raw0.len()].copy_from_slice(raw0);
            let mut rem = &mut full[raw0.len()..];
            let mut dst_slices = Vec::with_capacity(spans.len() - 1);
            for s in &spans[1..] {
                let (head, tail) = rem.split_at_mut(s.orig_len);
                dst_slices.push(head);
                rem = tail;
            }
            let res_slots: Vec<std::sync::Mutex<Option<Result<()>>>> = (1..spans.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let jobs: Vec<_> = spans[1..]
                .iter()
                .zip(dst_slices)
                .zip(res_slots.iter())
                .map(|((span, dst), slot)| {
                    move || {
                        let r = (|| {
                            let dec = decompress_single_lz4_or_rans(span.comp, span.orig_len)?;
                            if dec.len() != span.orig_len {
                                bail!(
                                    "chunk decoded to {} bytes, expected {}",
                                    dec.len(),
                                    span.orig_len
                                );
                            }
                            dst.copy_from_slice(&dec);
                            Ok(())
                        })();
                        *slot.lock().unwrap() = Some(r);
                    }
                })
                .collect();
            pool::par_run_scoped(jobs);
            for slot in res_slots {
                slot.into_inner().unwrap().unwrap()?;
            }
            let raw = full.as_slice();
            bail!(
                "chunked SmartTile band metadata invalid for parallel decode (raw len {})",
                raw.len()
            );
        } else {
            for _ in 0..num_tiles {
                if pos + 5 > raw.len() {
                    bail!("unexpected EOF reading SmartTile tile header");
                }
                let tx = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as u32;
                let ty = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as u32;
                let mode = raw[pos + 4];
                pos += 5;
                row_cache.advance_tile(tx, ty);

                let x0 = tx * TILE_SIZE;
                let y0 = ty * TILE_SIZE;
                if x0 >= width || y0 >= height {
                    bail!("SmartTile out of bounds: ({tx}, {ty}) for {width}x{height}");
                }
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let row_bytes = tw as usize * 4;

                let has_alpha = (mode & MODE_FLAG_ALPHA) != 0;
                let use_mv = (mode & MODE_FLAG_MV) != 0;
                let bit5 = (mode & MODE_FLAG_LOCAL_MV) != 0;
                let bit4 = (mode & MODE_FLAG_SUBBLOCK_MASK) != 0;
                let base_mode = mode & 0x0F;
                let is_intra_spectral_capable =
                    matches!(base_mode, MODE_DCT_INTRA | MODE_DCT_SCC_INTRA);
                let is_spectral_base = is_intra_spectral_capable && bit4;
                let is_spectral_hf = is_intra_spectral_capable && bit5;
                let use_subtract_green = base_mode == MODE_LOSSLESS_RESIDUAL && bit4;
                let use_lossless_med = base_mode == MODE_LOSSLESS_RAW && bit4;
                let is_cache_hit = base_mode == MODE_MV_SKIP && bit4;
                let has_subblock_mask = !is_intra_spectral_capable
                    && !use_subtract_green
                    && !use_lossless_med
                    && !is_cache_hit
                    && bit4;
                let use_local_mv = !is_intra_spectral_capable && bit5;
                if is_spectral_base && is_spectral_hf {
                    bail!(
                        "invalid SmartTile mode with both SPECTRAL_BASE and SPECTRAL_HF: {mode:#x}"
                    );
                }
                if (is_spectral_base || is_spectral_hf) && (use_mv || has_alpha) {
                    bail!("invalid SmartTile spectral mode flags: {mode:#x}");
                }
                if use_mv && use_local_mv {
                    bail!("invalid SmartTile mode with both MV and LOCAL_MV flags: {mode}");
                }
                if has_subblock_mask && (base_mode != MODE_DCT_INTER || use_mv || use_local_mv) {
                    bail!("invalid MODE_FLAG_SUBBLOCK_MASK on SmartTile mode: {mode:#x}");
                }
                let tidx = (ty as usize) * cols + (tx as usize);
                if !is_spectral_base && !is_spectral_hf {
                    self.spectral_cache.remove(&tidx);
                }
                let mv_src = |x0: u32, y0: u32, tw: u32, th: u32| -> Result<(u32, u32)> {
                    let (dx, dy) = frame_mv.context("tile uses MV without FLAG_FRAME_MV")?;
                    let sx = x0 as i32 - dx as i32;
                    let sy = y0 as i32 - dy as i32;
                    if sx < 0 || sy < 0 || (sx as u32) + tw > width || (sy as u32) + th > height {
                        bail!("SmartTile MV ({dx}, {dy}) out of bounds at ({x0}, {y0})");
                    }
                    Ok((sx as u32, sy as u32))
                };
                let mut tile_decoded_lmv: Option<[(i8, i8); 4]> = None;
                let mut read_local_mv_hpel_src = |pos: &mut usize| -> Result<(u32, u32)> {
                    if !has_prev_snapshot {
                        bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
                    }
                    if *pos + 2 > raw.len() {
                        bail!("unexpected EOF reading SmartTile local MV");
                    }
                    let dx_h_i8 = raw[*pos] as i8;
                    let dy_h_i8 = raw[*pos + 1] as i8;
                    let dx_h = dx_h_i8 as i32;
                    let dy_h = dy_h_i8 as i32;
                    *pos += 2;
                    let sx_h = (x0 as i32) * 2 - dx_h;
                    let sy_h = (y0 as i32) * 2 - dy_h;
                    if sx_h < 0 || sy_h < 0 {
                        bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
                    }
                    let sx = (sx_h as u32) >> 1;
                    let sy = (sy_h as u32) >> 1;
                    if sx + tw > width || sy + th > height {
                        bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
                    }
                    tile_decoded_lmv = Some([(dx_h_i8, dy_h_i8); 4]);
                    Ok((sx_h as u32, sy_h as u32))
                };
                let mut batch_end = (!pending.tiles.is_empty() && !is_chroma_444)
                    .then(|| end_of_batch_tile(raw, pos, mode, has_tile_aq, tw, th))
                    .flatten();
                if base_mode == MODE_INTRABC || pending.tiles.get(tidx) == Some(&PendingTile::Later)
                {
                    // Reads other tiles, or the tile came before.
                    pending.finish(bgra_mut, &self.prev_bgra, packet, None)?;
                    batch_end = None;
                } else if base_mode != MODE_MV_SKIP && !has_subblock_mask && batch_end.is_none() {
                    pending.finish_tile(bgra_mut, &self.prev_bgra, tidx, cols, stride);
                } else if is_cache_hit {
                    if let Some(tile) = pending.tiles.get_mut(tidx) {
                        *tile = PendingTile::Done;
                    }
                }
                match base_mode {
                    _ if batch_end.is_some() => {
                        let (start, end) = (pos - 5, batch_end.unwrap());
                        pending.tiles[tidx] = PendingTile::Later;
                        pending.later.push((tidx, start, LaterTile::Batch { end }));
                        pos = end;
                    }
                    MODE_LOSSLESS_RAW
                        if use_lossless_med && !has_alpha && !use_mv && !use_local_mv =>
                    {
                        decode_lossless_med_tile(raw, &mut pos, bgra_mut, width, x0, y0, tw, th)?;
                    }
                    MODE_LOSSLESS_RAW if !has_alpha && !use_mv && !use_local_mv => {
                        let needed = row_bytes * th as usize;
                        if pos + needed > raw.len() {
                            bail!("unexpected EOF reading lossless raw tile");
                        }
                        for py in 0..(th as usize) {
                            let dst = (y0 as usize + py) * stride + (x0 as usize) * 4;
                            bgra_mut[dst..dst + row_bytes]
                                .copy_from_slice(&raw[pos..pos + row_bytes]);
                            pos += row_bytes;
                        }
                    }
                    MODE_LOSSLESS_XOR if !has_alpha && !use_mv && !use_local_mv => {
                        let needed = row_bytes * th as usize;
                        if pos + needed > raw.len() {
                            bail!("unexpected EOF reading lossless XOR tile");
                        }
                        for py in 0..(th as usize) {
                            let dst = (y0 as usize + py) * stride + (x0 as usize) * 4;
                            xor_decode_row(
                                &mut bgra_mut[dst..dst + row_bytes],
                                &raw[pos..pos + row_bytes],
                            );
                            pos += row_bytes;
                        }
                    }
                    MODE_MV_SKIP if is_cache_hit && !has_alpha && !use_mv && !use_local_mv => {
                        if tw != TILE_SIZE || th != TILE_SIZE {
                            bail!("MODE_FLAG_CACHE_HIT requires full 64x64 tile, got {tw}x{th}");
                        }
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading SmartTile cache hit slot");
                        }
                        let slot = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
                        pos += 2;
                        self.tile_cache
                            .copy_slot_to_fb(slot, bgra_mut, width, x0, y0)?;
                    }
                    MODE_MV_SKIP if !has_alpha && !use_mv && !use_local_mv => {
                        let (sx, sy) = mv_src(x0, y0, tw, th)?;
                        match pending.tiles.get_mut(tidx) {
                            Some(tile) if *tile != PendingTile::Done => *tile = PendingTile::Moved,
                            _ => copy_tile_from_prev(
                                &self.prev_bgra,
                                bgra_mut,
                                width,
                                sx,
                                sy,
                                x0,
                                y0,
                                tw,
                                th,
                            ),
                        }
                    }
                    MODE_LOSSLESS_RESIDUAL if !use_mv && !use_local_mv => {
                        decode_lossless_residual_tile(
                            raw,
                            &mut pos,
                            has_alpha,
                            use_subtract_green,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_SOLID if !use_mv && !use_local_mv => {
                        decode_solid_tile(
                            raw,
                            &mut pos,
                            has_alpha,
                            &mut row_cache,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_PALETTE if !use_mv && !use_local_mv => {
                        decode_palette_tile(
                            raw,
                            &mut pos,
                            has_alpha,
                            &mut row_cache,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_TEXT_RAMP if !has_alpha && !use_mv && !use_local_mv => {
                        decode_text_ramp_tile(
                            raw,
                            &mut pos,
                            &mut row_cache,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_INTRABC if !use_mv && !use_local_mv => {
                        decode_intrabc_tile(
                            raw,
                            &mut pos,
                            has_alpha,
                            &decoded_tile_mask,
                            cols,
                            bgra_mut,
                            width,
                            height,
                            x0,
                            y0,
                            tw,
                            th,
                        )?;
                    }
                    MODE_DCT_SCC_INTRA if is_spectral_base => {
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_DCT_SCC_INTRA spectral CfL weights");
                        }
                        let alpha_cb = raw[pos] as i8;
                        let alpha_cr = raw[pos + 1] as i8;
                        pos += 2;
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let total_blocks = luma_bx * luma_by + 2 * chroma_bx * chroma_by;
                        let mut q_base = Vec::with_capacity(total_blocks * SPECTRAL_SPLIT);
                        decode_plane_spectral_base(
                            raw,
                            &mut pos,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            &luma_q,
                            false,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            raw,
                            &mut pos,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            raw,
                            &mut pos,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                            &mut q_base,
                        )?;
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            alpha_cb,
                            alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                        self.spectral_cache.insert(
                            tidx,
                            DecoderSpectralTile {
                                quality,
                                is_scc: true,
                                alpha_cb,
                                alpha_cr,
                                q_base,
                            },
                        );
                    }
                    MODE_DCT_SCC_INTRA if is_spectral_hf => {
                        let state = self.spectral_cache.remove(&tidx).with_context(|| {
                            format!("spectral HF SCC tile ({tx}, {ty}) has no cached base state")
                        })?;
                        if !state.is_scc {
                            bail!(
                                "spectral HF SCC tile ({tx}, {ty}) mismatched non-SCC base state"
                            );
                        }
                        let (tile_lq, tile_cq) = match spectral_q_cache {
                            Some((q, ref lq, ref cq)) if q == state.quality => (lq, cq),
                            _ => {
                                spectral_q_cache = Some((
                                    state.quality,
                                    build_quant_table(&BASE_LUMA_QUANT, state.quality),
                                    build_quant_table(&BASE_CHROMA_QUANT, state.quality),
                                ));
                                let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                (lq, cq)
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let luma_len = luma_bx * luma_by * SPECTRAL_SPLIT;
                        let chroma_len = chroma_bx * chroma_by * SPECTRAL_SPLIT;
                        if state.q_base.len() != luma_len + 2 * chroma_len {
                            bail!("spectral HF SCC tile ({tx}, {ty}) cache length mismatch");
                        }
                        decode_plane_spectral_hf(
                            raw,
                            &mut pos,
                            &state.q_base[..luma_len],
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                            false,
                        )?;
                        decode_plane_spectral_hf(
                            raw,
                            &mut pos,
                            &state.q_base[luma_len..luma_len + chroma_len],
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            false,
                        )?;
                        decode_plane_spectral_hf(
                            raw,
                            &mut pos,
                            &state.q_base[luma_len + chroma_len..],
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            false,
                        )?;
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            state.alpha_cb,
                            state.alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_SCC_INTRA if !use_mv && !use_local_mv => {
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_DCT_SCC_INTRA CfL weights");
                        }
                        let alpha_cb = raw[pos] as i8;
                        let alpha_cr = raw[pos + 1] as i8;
                        pos += 2;
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        decode_plane_ext(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            &luma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        if has_alpha {
                            decode_plane_ext(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_a,
                                64,
                                luma_bx,
                                luma_by,
                                &luma_q,
                                false,
                            )?;
                        }
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            if has_alpha { Some(&sc.recon_a) } else { None },
                            alpha_cb,
                            alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_SCC_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx * 2, sy * 2)
                        } else if use_local_mv {
                            let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                            (&self.prev_bgra, sx_h, sy_h)
                        } else {
                            (&*bgra_mut, x0 * 2, y0 * 2)
                        };
                        if pos + 2 > raw.len() {
                            bail!("unexpected EOF reading MODE_DCT_SCC_INTER CfL weights");
                        }
                        let alpha_cb = raw[pos] as i8;
                        let alpha_cr = raw[pos + 1] as i8;
                        pos += 2;
                        bgra_tile_to_ycbcr420_hpel(
                            pred_buf,
                            width,
                            px0_hpel,
                            py0_hpel,
                            tw,
                            th,
                            &mut sc.ref_y,
                            &mut sc.ref_cb,
                            &mut sc.ref_cr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha_hpel(
                                pred_buf,
                                width,
                                px0_hpel,
                                py0_hpel,
                                tw,
                                th,
                                &mut sc.ref_a,
                            );
                        }
                        decode_plane_ext(
                            raw,
                            &mut pos,
                            Some(&sc.ref_y),
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            &luma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            raw,
                            &mut pos,
                            Some(&sc.ref_cb),
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        decode_plane_ext(
                            raw,
                            &mut pos,
                            Some(&sc.ref_cr),
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                            false,
                        )?;
                        if has_alpha {
                            decode_plane_ext(
                                raw,
                                &mut pos,
                                Some(&sc.ref_a),
                                &mut sc.recon_a,
                                64,
                                luma_bx,
                                luma_by,
                                &luma_q,
                                false,
                            )?;
                        }
                        ycbcr420_cfl_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            if has_alpha { Some(&sc.recon_a) } else { None },
                            alpha_cb,
                            alpha_cr,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_INTRA if is_spectral_base => {
                        let tile_q = if has_tile_aq {
                            if pos >= raw.len() {
                                bail!("unexpected EOF reading AQ delta_q");
                            }
                            let dq = raw[pos] as i8;
                            pos += 1;
                            (quality as i32 + dq as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (tile_lq, tile_cq) = if tile_q == quality {
                            (&luma_q, &chroma_q)
                        } else {
                            match spectral_q_cache {
                                Some((q, ref lq, ref cq)) if q == tile_q => (lq, cq),
                                _ => {
                                    spectral_q_cache = Some((
                                        tile_q,
                                        build_quant_table(&BASE_LUMA_QUANT, tile_q),
                                        build_quant_table(&BASE_CHROMA_QUANT, tile_q),
                                    ));
                                    let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                    (lq, cq)
                                }
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let total_blocks = luma_bx * luma_by + 2 * chroma_bx * chroma_by;
                        let mut q_base = Vec::with_capacity(total_blocks * SPECTRAL_SPLIT);
                        decode_plane_spectral_base(
                            raw,
                            &mut pos,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                            true,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            raw,
                            &mut pos,
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                            &mut q_base,
                        )?;
                        decode_plane_spectral_base(
                            raw,
                            &mut pos,
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                            &mut q_base,
                        )?;
                        ycbcr420_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                        self.spectral_cache.insert(
                            tidx,
                            DecoderSpectralTile {
                                quality: tile_q,
                                is_scc: false,
                                alpha_cb: 0,
                                alpha_cr: 0,
                                q_base,
                            },
                        );
                    }
                    MODE_DCT_INTRA if is_spectral_hf => {
                        let state = self.spectral_cache.remove(&tidx).with_context(|| {
                            format!("spectral HF tile ({tx}, {ty}) has no cached base state")
                        })?;
                        if state.is_scc {
                            bail!("spectral HF tile ({tx}, {ty}) mismatched SCC base state");
                        }
                        let (tile_lq, tile_cq) = match spectral_q_cache {
                            Some((q, ref lq, ref cq)) if q == state.quality => (lq, cq),
                            _ => {
                                spectral_q_cache = Some((
                                    state.quality,
                                    build_quant_table(&BASE_LUMA_QUANT, state.quality),
                                    build_quant_table(&BASE_CHROMA_QUANT, state.quality),
                                ));
                                let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                (lq, cq)
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let luma_len = luma_bx * luma_by * SPECTRAL_SPLIT;
                        let chroma_len = chroma_bx * chroma_by * SPECTRAL_SPLIT;
                        if state.q_base.len() != luma_len + 2 * chroma_len {
                            bail!("spectral HF tile ({tx}, {ty}) cache length mismatch");
                        }
                        decode_plane_spectral_hf(
                            raw,
                            &mut pos,
                            &state.q_base[..luma_len],
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                            true,
                        )?;
                        decode_plane_spectral_hf(
                            raw,
                            &mut pos,
                            &state.q_base[luma_len..luma_len + chroma_len],
                            &mut sc.recon_cb,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                        )?;
                        decode_plane_spectral_hf(
                            raw,
                            &mut pos,
                            &state.q_base[luma_len + chroma_len..],
                            &mut sc.recon_cr,
                            32,
                            chroma_bx,
                            chroma_by,
                            tile_cq,
                            true,
                        )?;
                        ycbcr420_to_bgra_tile(
                            &sc.recon_y,
                            &sc.recon_cb,
                            &sc.recon_cr,
                            None,
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_INTRA if !use_mv && !use_local_mv => {
                        let tile_q = if has_tile_aq {
                            if pos >= raw.len() {
                                bail!("unexpected EOF reading AQ delta_q");
                            }
                            let dq = raw[pos] as i8;
                            pos += 1;
                            (quality as i32 + dq as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (tile_lq, tile_cq) = if tile_q == quality {
                            (&luma_q, &chroma_q)
                        } else {
                            match spectral_q_cache {
                                Some((q, ref lq, ref cq)) if q == tile_q => (lq, cq),
                                _ => {
                                    spectral_q_cache = Some((
                                        tile_q,
                                        build_quant_table(&BASE_LUMA_QUANT, tile_q),
                                        build_quant_table(&BASE_CHROMA_QUANT, tile_q),
                                    ));
                                    let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                    (lq, cq)
                                }
                            }
                        };
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_y,
                            64,
                            luma_bx,
                            luma_by,
                            tile_lq,
                        )?;
                        if is_chroma_444 {
                            decode_plane(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cb444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cr444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    raw,
                                    &mut pos,
                                    None,
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr444_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb444,
                                &sc.recon_cr444,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        } else {
                            decode_plane(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cb,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_cr,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    raw,
                                    &mut pos,
                                    None,
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr420_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb,
                                &sc.recon_cr,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        }
                    }
                    MODE_DCT_INTER if has_subblock_mask => {
                        let start = pos;
                        if let Some(tile) = pending.tiles.get_mut(tidx) {
                            skip_masked_tile(raw, &mut pos, has_alpha, tw, th)?;
                            *tile = PendingTile::Later;
                            pending
                                .later
                                .push((tidx, start, LaterTile::Masked { has_alpha }));
                        } else {
                            let sc = dct_scratch
                                .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                            let quant = (&luma_q, &chroma_q);
                            let at = (x0, y0, tw, th);
                            decode_masked_tile(
                                raw, &mut pos, quant, has_alpha, bgra_mut, width, at, sc,
                            )?;
                        }
                    }
                    MODE_DCT_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let luma_bx = (tw as usize).div_ceil(8);
                        let luma_by = (th as usize).div_ceil(8);
                        let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                        let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                        let mut quad_mvs: Option<[(i8, i8); 4]> = None;
                        let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx * 2, sy * 2)
                        } else if use_local_mv {
                            if !has_prev_snapshot {
                                bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
                            }
                            if pos < raw.len() && (raw[pos] as i8) == SUBTILE_MV_SENTINEL {
                                if tw != TILE_SIZE || th != TILE_SIZE || is_chroma_444 || has_alpha
                                {
                                    bail!("invalid 32x32 sub-tile MV on non-64x64/444/alpha tile");
                                }
                                if pos + 9 > raw.len() {
                                    bail!("unexpected EOF reading 32x32 sub-tile MVs");
                                }
                                pos += 1;
                                let mut qm = [(0i8, 0i8); 4];
                                for (q_idx, slot) in qm.iter_mut().enumerate() {
                                    let dx_h = raw[pos] as i8;
                                    let dy_h = raw[pos + 1] as i8;
                                    pos += 2;
                                    let qx = ((q_idx & 1) * 32) as i32;
                                    let qy = ((q_idx >> 1) * 32) as i32;
                                    let sx_h = (x0 as i32 + qx) * 2 - dx_h as i32;
                                    let sy_h = (y0 as i32 + qy) * 2 - dy_h as i32;
                                    if sx_h < 0 || sy_h < 0 {
                                        bail!("32x32 sub-tile MV out of bounds (negative)");
                                    }
                                    let sx_max = ((sx_h as u32) >> 1) + 32 + ((sx_h as u32) & 1);
                                    let sy_max = ((sy_h as u32) >> 1) + 32 + ((sy_h as u32) & 1);
                                    if sx_max > width || sy_max > height {
                                        bail!("32x32 sub-tile MV out of bounds");
                                    }
                                    *slot = (dx_h, dy_h);
                                }
                                tile_decoded_lmv = Some(qm);
                                quad_mvs = Some(qm);
                                (&self.prev_bgra, x0 * 2, y0 * 2)
                            } else {
                                let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                                (&self.prev_bgra, sx_h, sy_h)
                            }
                        } else {
                            (&*bgra_mut, x0 * 2, y0 * 2)
                        };
                        let tile_q = if has_tile_aq {
                            if pos >= raw.len() {
                                bail!("unexpected EOF reading AQ delta_q");
                            }
                            let dq = raw[pos] as i8;
                            pos += 1;
                            (quality as i32 + dq as i32).clamp(20, 95) as u8
                        } else {
                            quality
                        };
                        let (tile_lq, tile_cq) = if tile_q == quality {
                            (&luma_q, &chroma_q)
                        } else {
                            match spectral_q_cache {
                                Some((q, ref lq, ref cq)) if q == tile_q => (lq, cq),
                                _ => {
                                    spectral_q_cache = Some((
                                        tile_q,
                                        build_quant_table(&BASE_LUMA_QUANT, tile_q),
                                        build_quant_table(&BASE_CHROMA_QUANT, tile_q),
                                    ));
                                    let (_, ref lq, ref cq) = spectral_q_cache.as_ref().unwrap();
                                    (lq, cq)
                                }
                            }
                        };
                        if is_chroma_444 {
                            bgra_tile_to_ycbcr444_hpel(
                                pred_buf,
                                width,
                                px0_hpel,
                                py0_hpel,
                                tw,
                                th,
                                &mut sc.ref_y,
                                &mut sc.ref_cb444,
                                &mut sc.ref_cr444,
                            );
                            if has_alpha {
                                bgra_tile_to_alpha_hpel(
                                    pred_buf,
                                    width,
                                    px0_hpel,
                                    py0_hpel,
                                    tw,
                                    th,
                                    &mut sc.ref_a,
                                );
                            }
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_y),
                                &mut sc.recon_y,
                                64,
                                luma_bx,
                                luma_by,
                                tile_lq,
                            )?;
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_cb444),
                                &mut sc.recon_cb444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_cr444),
                                &mut sc.recon_cr444,
                                64,
                                luma_bx,
                                luma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    raw,
                                    &mut pos,
                                    Some(&sc.ref_a),
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr444_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb444,
                                &sc.recon_cr444,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        } else {
                            if let Some(qm) = quad_mvs {
                                bgra_tile_to_ycbcr420_quad_mvs(
                                    pred_buf,
                                    width,
                                    x0,
                                    y0,
                                    qm,
                                    &mut sc.ref_y,
                                    &mut sc.ref_cb,
                                    &mut sc.ref_cr,
                                );
                            } else {
                                bgra_tile_to_ycbcr420_hpel(
                                    pred_buf,
                                    width,
                                    px0_hpel,
                                    py0_hpel,
                                    tw,
                                    th,
                                    &mut sc.ref_y,
                                    &mut sc.ref_cb,
                                    &mut sc.ref_cr,
                                );
                            }
                            if has_alpha {
                                bgra_tile_to_alpha_hpel(
                                    pred_buf,
                                    width,
                                    px0_hpel,
                                    py0_hpel,
                                    tw,
                                    th,
                                    &mut sc.ref_a,
                                );
                            }
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_y),
                                &mut sc.recon_y,
                                64,
                                luma_bx,
                                luma_by,
                                tile_lq,
                            )?;
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_cb),
                                &mut sc.recon_cb,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_cr),
                                &mut sc.recon_cr,
                                32,
                                chroma_bx,
                                chroma_by,
                                tile_cq,
                            )?;
                            if has_alpha {
                                decode_plane(
                                    raw,
                                    &mut pos,
                                    Some(&sc.ref_a),
                                    &mut sc.recon_a,
                                    64,
                                    luma_bx,
                                    luma_by,
                                    tile_lq,
                                )?;
                            }
                            ycbcr420_to_bgra_tile(
                                &sc.recon_y,
                                &sc.recon_cb,
                                &sc.recon_cr,
                                if has_alpha { Some(&sc.recon_a) } else { None },
                                bgra_mut,
                                width,
                                x0,
                                y0,
                                tw,
                                th,
                            );
                        }
                    }
                    MODE_DCT_HALF_INTRA if !use_mv && !use_local_mv => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let hw = (tw as usize).div_ceil(2);
                        let hh = (th as usize).div_ceil(2);
                        let luma_bx = hw.div_ceil(8);
                        let luma_by = hh.div_ceil(8);
                        let chroma_bx = hw.div_ceil(2).div_ceil(8);
                        let chroma_by = hh.div_ceil(2).div_ceil(8);
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_hy,
                            32,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_hcb,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_hcr,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_ha,
                                32,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_half_to_bgra_tile(
                            &sc.recon_hy,
                            &sc.recon_hcb,
                            &sc.recon_hcr,
                            if has_alpha { Some(&sc.recon_ha) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_HALF_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let hw = (tw as usize).div_ceil(2);
                        let hh = (th as usize).div_ceil(2);
                        let luma_bx = hw.div_ceil(8);
                        let luma_by = hh.div_ceil(8);
                        let chroma_bx = hw.div_ceil(2).div_ceil(8);
                        let chroma_by = hh.div_ceil(2).div_ceil(8);
                        let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx, sy)
                        } else if use_local_mv {
                            let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                            (&self.prev_bgra, sx_h >> 1, sy_h >> 1)
                        } else {
                            (&*bgra_mut, x0, y0)
                        };
                        bgra_tile_to_ycbcr420_half(
                            pred_buf,
                            width,
                            px0,
                            py0,
                            tw,
                            th,
                            &mut sc.ref_hy,
                            &mut sc.ref_hcb,
                            &mut sc.ref_hcr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha_half(
                                pred_buf,
                                width,
                                px0,
                                py0,
                                tw,
                                th,
                                &mut sc.ref_ha,
                            );
                        }
                        decode_plane(
                            raw,
                            &mut pos,
                            Some(&sc.ref_hy),
                            &mut sc.recon_hy,
                            32,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            Some(&sc.ref_hcb),
                            &mut sc.recon_hcb,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            Some(&sc.ref_hcr),
                            &mut sc.recon_hcr,
                            16,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_ha),
                                &mut sc.recon_ha,
                                32,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_half_to_bgra_tile(
                            &sc.recon_hy,
                            &sc.recon_hcb,
                            &sc.recon_hcr,
                            if has_alpha { Some(&sc.recon_ha) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_QUARTER_INTRA if !use_mv && !use_local_mv => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let qw = (tw as usize).div_ceil(4);
                        let qh = (th as usize).div_ceil(4);
                        let luma_bx = qw.div_ceil(8);
                        let luma_by = qh.div_ceil(8);
                        let chroma_bx = qw.div_ceil(2).div_ceil(8);
                        let chroma_by = qh.div_ceil(2).div_ceil(8);
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_qy,
                            16,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_qcb,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            None,
                            &mut sc.recon_qcr,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                raw,
                                &mut pos,
                                None,
                                &mut sc.recon_qa,
                                16,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_quarter_to_bgra_tile(
                            &sc.recon_qy,
                            &sc.recon_qcb,
                            &sc.recon_qcr,
                            if has_alpha { Some(&sc.recon_qa) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    MODE_DCT_QUARTER_INTER => {
                        let sc = dct_scratch
                            .get_or_insert_with(|| Box::new(DctDecodeScratch::default()));
                        let qw = (tw as usize).div_ceil(4);
                        let qh = (th as usize).div_ceil(4);
                        let luma_bx = qw.div_ceil(8);
                        let luma_by = qh.div_ceil(8);
                        let chroma_bx = qw.div_ceil(2).div_ceil(8);
                        let chroma_by = qh.div_ceil(2).div_ceil(8);
                        let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                            let (sx, sy) = mv_src(x0, y0, tw, th)?;
                            (&self.prev_bgra, sx, sy)
                        } else if use_local_mv {
                            let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                            (&self.prev_bgra, sx_h >> 1, sy_h >> 1)
                        } else {
                            (&*bgra_mut, x0, y0)
                        };
                        bgra_tile_to_ycbcr420_quarter(
                            pred_buf,
                            width,
                            px0,
                            py0,
                            tw,
                            th,
                            &mut sc.ref_qy,
                            &mut sc.ref_qcb,
                            &mut sc.ref_qcr,
                        );
                        if has_alpha {
                            bgra_tile_to_alpha_quarter(
                                pred_buf,
                                width,
                                px0,
                                py0,
                                tw,
                                th,
                                &mut sc.ref_qa,
                            );
                        }
                        decode_plane(
                            raw,
                            &mut pos,
                            Some(&sc.ref_qy),
                            &mut sc.recon_qy,
                            16,
                            luma_bx,
                            luma_by,
                            &luma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            Some(&sc.ref_qcb),
                            &mut sc.recon_qcb,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        decode_plane(
                            raw,
                            &mut pos,
                            Some(&sc.ref_qcr),
                            &mut sc.recon_qcr,
                            8,
                            chroma_bx,
                            chroma_by,
                            &chroma_q,
                        )?;
                        if has_alpha {
                            decode_plane(
                                raw,
                                &mut pos,
                                Some(&sc.ref_qa),
                                &mut sc.recon_qa,
                                16,
                                luma_bx,
                                luma_by,
                                &luma_q,
                            )?;
                        }
                        ycbcr420_quarter_to_bgra_tile(
                            &sc.recon_qy,
                            &sc.recon_qcb,
                            &sc.recon_qcr,
                            if has_alpha { Some(&sc.recon_qa) } else { None },
                            bgra_mut,
                            width,
                            x0,
                            y0,
                            tw,
                            th,
                        );
                    }
                    _ => bail!("unknown SmartTile mode: {mode}"),
                }
                if tw == TILE_SIZE && th == TILE_SIZE && is_cacheable_lossless_mode(mode) {
                    self.tile_cache.insert_fb(bgra_mut, width, x0, y0, false);
                }
                if let Some(lmv) = tile_decoded_lmv {
                    if tidx < frame_local_mvs.len() {
                        frame_local_mvs[tidx] = lmv;
                        any_local_mv_decoded = true;
                    }
                }
                if is_chroma_444 && (is_spectral_base || is_spectral_hf) {
                    bail!("invalid SmartTile spectral mode combined with FLAG_CHROMA_444");
                }
                let new_video_scale = if has_subblock_mask || is_chroma_444 {
                    0
                } else {
                    match base_mode {
                        MODE_DCT_INTRA | MODE_DCT_INTER => 1,
                        MODE_DCT_HALF_INTRA | MODE_DCT_HALF_INTER => 2,
                        MODE_DCT_QUARTER_INTRA | MODE_DCT_QUARTER_INTER => 4,
                        _ => 0,
                    }
                };
                let prev_video_scale = if tidx < self.tile_video_scale.len() {
                    let prev = self.tile_video_scale[tidx];
                    self.tile_video_scale[tidx] = new_video_scale;
                    prev
                } else {
                    0
                };
                if new_video_scale > 0 {
                    self.last_video_quality = quality;
                }
                if !full_damage {
                    if prev_video_scale > 0 || new_video_scale > 0 {
                        // Expand damage by 4px on each side so compositor repaints both OBMC (+/-4px)
                        // and cross-tile 64x64 deblocking (+/-3px) transitions on both sides of seams.
                        let dx0 = x0.saturating_sub(4);
                        let dy0 = y0.saturating_sub(4);
                        let dx1 = (x0 + tw + 4).min(width);
                        let dy1 = (y0 + th + 4).min(height);
                        damage.push((
                            dx0 as i32,
                            dy0 as i32,
                            (dx1 - dx0) as i32,
                            (dy1 - dy0) as i32,
                        ));
                    } else {
                        damage.push((x0 as i32, y0 as i32, tw as i32, th as i32));
                    }
                }
                if !decoded_tile_mask.is_empty() {
                    decoded_tile_mask[tidx] = true;
                }
            }
        }
        if pos != raw.len() {
            bail!(
                "SmartTile packet has {} trailing byte(s) after {} tile(s)",
                raw.len() - pos,
                num_tiles
            );
        }

        // Display-only post-filtering on non-SCC lossy video tiles:
        // 1. Cross-tile 64x64 deblocking between adjacent video tiles.
        // 2. AV1-style CDEF (Constrained Directional Enhancement Filter) to remove DCT mosquito
        //    noise along edges without blurring them.
        // Leaves `self.bgra` (the temporal reference buffer) and all lossless/SCC UI untouched.
        let any_video = self.tile_video_scale.iter().any(|&s| s > 0);
        let deblock_q = if self.last_video_quality > 0 {
            self.last_video_quality
        } else {
            quality
        };
        let run_obmc = any_video && deblock_q <= 72 && any_local_mv_decoded && has_prev_snapshot;
        let run_chroma_smooth = self.tile_video_scale.iter().any(|&s| s >= 2);
        let run_deblock = has_adjacent_video_seams(&self.tile_video_scale, cols, rows);
        let run_cdef = any_video && deblock_q <= 68;
        let mut slot_idx = None;
        if run_obmc || run_chroma_smooth || run_deblock || run_cdef {
            let len = self.display_bgra_ring.len();
            let idx = (0..len)
                .map(|off| (self.display_ring_idx + off) % len)
                .find(|&i| Arc::strong_count(&self.display_bgra_ring[i]) == 1)
                .unwrap_or(self.display_ring_idx);
            self.display_ring_idx = (idx + 1) % len;
            let slot = &mut self.display_bgra_ring[idx];
            if slot.len() != expected_len || Arc::get_mut(slot).is_none() {
                *slot = Arc::new(vec![0; expected_len]);
            }
            slot_idx = Some(idx);
        }
        let mut disp = slot_idx
            .and_then(|i| Arc::get_mut(&mut self.display_bgra_ring[i]))
            .map(|d| d.as_mut_slice());

        pending.finish(bgra_mut, &self.prev_bgra, packet, disp.as_deref_mut())?;
        mark_stale_rects(&mut prev_stale, cols, &damage);
        self.prev_stale = prev_stale;

        tracing::debug!(
            tiles = num_tiles,
            decompress_us = t_raw.duration_since(t_start).as_micros() as u64,
            tiles_us = t_raw.elapsed().as_micros() as u64,
            "decoded SmartTile tiles"
        );

        if let (Some(disp), Some(slot_idx)) = (disp, slot_idx) {
            if run_obmc {
                apply_obmc_video_seams(
                    disp,
                    &self.prev_bgra,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                    &frame_local_mvs,
                );
            }
            if run_chroma_smooth {
                smooth_scaled_chroma_video_tiles(
                    disp,
                    &self.bgra,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                );
            }
            if run_deblock {
                deblock_cross_tile_video_seams(
                    disp,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                    deblock_q,
                );
            }
            if run_cdef {
                apply_cdef_video_tiles(
                    disp,
                    width as usize,
                    height as usize,
                    cols,
                    rows,
                    &self.tile_video_scale,
                    deblock_q,
                );
            }
            Ok((Arc::clone(&self.display_bgra_ring[slot_idx]), damage))
        } else {
            Ok((Arc::clone(&self.bgra), damage))
        }
    }
}
