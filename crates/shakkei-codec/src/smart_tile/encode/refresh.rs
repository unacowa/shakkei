//! Making lossy tiles exact again, a few at a time, once they rest.

use std::time::{Duration, Instant};

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::encode::dct::write_sharpened_tile;
use crate::smart_tile::encode::frame::all_tiles;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::gpu_tile::{GpuTile, GpuTilePolicy};
use crate::smart_tile::encode::lossless::write_lossless_refinement_tile;
use crate::smart_tile::encode::scaling::Scaling;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::spectral::emit_and_reconstruct_spectral_hf_tile;
use crate::smart_tile::encode::tile::DirtyTile;
use crate::smart_tile::encode::track::{TileFidelity, TileTrack};
use crate::smart_tile::encode::{SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, MODE_FLAG_CACHE_HIT, MODE_MV_SKIP, PACKET_VERSION, TILE_SIZE,
};
use crate::smart_tile::pixels::mark_stale;
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
use crate::smart_tile::rans;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::vram;

/// How long a lossy tile must stay unchanged before it is refined inside a regular frame
/// while other regions (e.g. a playing video) keep the window from going idle.
pub(crate) const SETTLED_REFINE_DELAY: Duration = Duration::from_millis(150);

/// Maximum settled lossy tiles refined losslessly per regular frame (bounded further by raw bytes).
const SETTLED_REFINE_MAX_TILES: usize = 12;

/// Maximum settled Half/Quarter-Res tiles upgraded via fast Stage-1 Full-Res DCT (at packet
/// quality) per regular frame when a large static region settles beside a playing video.
const SETTLED_STAGE1_MAX_TILES: usize = 24;

/// Raw (pre-LZ4) byte cap for settled refinement tiles appended to a single regular frame.
pub(super) const SETTLED_REFINE_MAX_RAW_BYTES: usize = 48 * 1024;

/// Maximum number of tiles upgraded per progressive refinement packet (`DEFAULT_REFRESH_MAX_BYTES`
/// remains the primary compressed byte cap on high-entropy frames, while low-byte UI/Stage-1 DCT
/// packets can upgrade up to 384 tiles at once instead of trickling 48 tiles at a time).
pub const DEFAULT_REFRESH_CHUNK_TILES: usize = 384;

/// Target compressed byte budget per progressive lossless refinement packet.
/// Prevents high-entropy paused-video frames from producing 300–550 KB Wi-Fi bursts.
pub const DEFAULT_REFRESH_MAX_BYTES: usize = 48 * 1024;

/// Full-Res DCT quality used by the fast 35 ms Stage-1 progressive de-blur pass.
const STAGE1_DCT_QUALITY: u8 = 80;

/// Next progressive idle-refinement stage pending on a [`SmartTileEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshStage {
    /// Fast `35 ms` Stage-1 Full-Res `Q80` `MODE_DCT(_SCC)_INTER` de-blur pass for Half-Res,
    /// Quarter-Res, or low-Q (`Q < 74`) tiles.
    FastDct,
    /// `120 ms` Stage-2 bit-exact lossless residual/palette lock-in pass.
    Lossless,
}

/// Hierarchical 16-phase 4x4 Bayer spatial dispersion key (subdivided recursively across 8 bit
/// levels up to 256x256 tiles) so any prefix of progressive refresh tiles updates top, middle,
/// and bottom of the window uniformly instead of wiping top-to-bottom.
#[inline]
fn bayer_rank_2d(tx: usize, ty: usize) -> u32 {
    let mut bayer16 = 0u32;
    for lvl in 0..8usize {
        let bx = ((tx >> lvl) & 1) as u32;
        let by = ((ty >> lvl) & 1) as u32;
        let b2 = ((bx ^ by) << 1) | by;
        bayer16 |= b2 << ((7 - lvl) * 2);
    }
    (bayer16 << 16) | (((ty as u32) & 0xFF) << 8) | ((tx as u32) & 0xFF)
}

impl SmartTileEncoder {
    /// Returns the next progressive refinement stage pending on this window (`Some(RefreshStage::FastDct)`
    /// for 35 ms Full-Res Q80 de-blur, `Some(RefreshStage::Lossless)` for 120 ms lossless lock-in,
    /// or `None` when every tile is already 100% lossless).
    pub fn pending_refresh_stage(&self) -> Option<RefreshStage> {
        let mut any_lossy = false;
        for t in &self.tiles {
            if t.fidelity.needs_stage1_dct() {
                return Some(RefreshStage::FastDct);
            }
            if t.fidelity.is_lossy() {
                any_lossy = true;
            }
        }
        if any_lossy {
            Some(RefreshStage::Lossless)
        } else {
            None
        }
    }

    /// Returns `true` if any tile is currently displaying non-lossless pixels and awaits idle refresh.
    pub fn has_pending_lossless_refresh(&self) -> bool {
        self.pending_refresh_stage().is_some()
    }

    /// Lossy tiles left unchanged for at least `SETTLED_REFINE_DELAY`, eligible for refinement
    /// inside a regular frame while other regions (e.g. a playing video) stay active.
    /// Returns `(stage1_fast_dct, stage2_lossless)` ordered SCC-first in hierarchical Bayer order:
    /// small settled sets (`<= limit`) go straight to lossless; large settled sets run fast
    /// Full-Res DCT de-blurring (at packet quality) on up to `SETTLED_STAGE1_MAX_TILES` tiles
    /// alongside lossless lock-in.
    pub(super) fn settled_refine_candidates(
        tiles: &[TileTrack],
        cols: usize,
        rows: usize,
        quality: u8,
        now: Instant,
    ) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize, usize)>) {
        let lossless_limit = if quality <= 40 {
            8
        } else {
            SETTLED_REFINE_MAX_TILES
        };
        let mut all_settled: Vec<(bool, u32, bool, usize, usize, usize)> = Vec::new();
        for ty in 0..rows {
            for tx in 0..cols {
                let tidx = ty * cols + tx;
                let t = &tiles[tidx];
                if !t.is_lossy() {
                    continue;
                }
                let settled = t
                    .last_change
                    .is_none_or(|lc| now.duration_since(lc) >= SETTLED_REFINE_DELAY);
                if settled {
                    all_settled.push((
                        !t.fidelity.is_scc_hint(),
                        bayer_rank_2d(tx, ty),
                        t.fidelity.needs_stage1_dct(),
                        tx,
                        ty,
                        tidx,
                    ));
                }
            }
        }
        all_settled.sort_unstable_by_key(|&(non_scc, rank, ..)| (non_scc, rank));
        if all_settled.len() <= lossless_limit {
            let lossless = all_settled
                .into_iter()
                .map(|(_, _, _, tx, ty, tidx)| (tx, ty, tidx))
                .collect();
            return (Vec::new(), lossless);
        }
        let mut stage1 = Vec::new();
        let mut lossless = Vec::new();
        for (_, _, _, tx, ty, tidx) in all_settled {
            let needs_inframe_s1 = matches!(
                tiles[tidx].fidelity,
                TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
            );
            if needs_inframe_s1 && stage1.len() < SETTLED_STAGE1_MAX_TILES {
                stage1.push((tx, ty, tidx));
            } else if lossless.len() < lossless_limit {
                lossless.push((tx, ty, tidx));
            }
            if stage1.len() >= SETTLED_STAGE1_MAX_TILES && lossless.len() >= lossless_limit {
                break;
            }
        }
        (stage1, lossless)
    }

    /// Encode a progressive refinement chunk for up to `max_tiles` tiles, stopping early once the
    /// compressed packet approaches `max_compressed_bytes`.
    ///
    /// - **Stage 1 (`RefreshStage::FastDct`)**: When any tile is Half-Res, Quarter-Res, or low-Q
    ///   (`Q < 74`), upgrades those tiles in hierarchical 4x4 Bayer order (SCC UI/text first) to
    ///   crisp Full-Res `Q80` `MODE_DCT(_SCC)_INTER` (`used_lossy = true`).
    /// - **Stage 2 (`RefreshStage::Lossless`)**: Refines remaining lossy / `TextRamp` tiles in
    ///   hierarchical 4x4 Bayer order to 100% bit-exact lossless (`used_lossy = false`).
    /// - Returns `None` once every tile is lossless.
    pub fn encode_lossless_refresh(
        &mut self,
        max_tiles: usize,
        max_compressed_bytes: usize,
    ) -> Option<SmartTilePacket> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let stage = self.pending_refresh_stage()?;
        #[cfg(feature = "gpu-encoder")]
        {
            if stage == RefreshStage::FastDct {
                if let Some(packet) = self.sharpen_as_picture() {
                    return Some(packet);
                }
            }
            self.flush_h264_reference();
            if self.pictures.lost {
                // The next frame may be long in coming: send the last one again.
                let frame = self.vram_state.as_ref()?.download_cur_bgra()?;
                return Some(self.encode(self.width, self.height, &frame, STAGE1_DCT_QUALITY));
            }
        }
        let mut tiles = self.collect_refresh_candidates(stage);
        tiles.truncate(max_tiles.max(1));
        let budget = Budget::new(max_compressed_bytes.max(16 * 1024));
        let packet = match stage {
            #[cfg(feature = "gpu-encoder")]
            RefreshStage::FastDct if self.vram_resident => {
                self.sharpen_in_vram(&tiles, budget.bytes)
            }
            #[cfg(feature = "gpu-encoder")]
            RefreshStage::Lossless if self.vram_resident => self.finish_in_vram(&tiles, budget),
            RefreshStage::FastDct => self.sharpen(&tiles, budget),
            RefreshStage::Lossless => self.finish(&tiles, budget),
        };
        // Until every tile is exact, motion may go on: what it moves is then told apart from what
        // is new only by the frame before, not by the reference.
        #[cfg(feature = "gpu-encoder")]
        if self.pending_refresh_stage().is_none() {
            if let Some(vs) = &mut self.vram_state {
                vs.release_frames();
            }
        }
        packet
    }

    /// The tiles that `stage` has something to do for: text first, and otherwise spread over the
    /// window.
    fn collect_refresh_candidates(&self, stage: RefreshStage) -> Vec<DirtyTile> {
        let mut tiles: Vec<DirtyTile> = all_tiles((self.width, self.height))
            .filter(|&(.., tidx)| {
                let fidelity = self.tiles[tidx].fidelity;
                match stage {
                    RefreshStage::FastDct => fidelity.needs_stage1_dct(),
                    RefreshStage::Lossless => fidelity.is_lossy(),
                }
            })
            .collect();
        tiles.sort_unstable_by_key(|&(tx, ty, .., tidx)| {
            let is_scc = self.tiles[tidx].fidelity.is_scc_hint();
            (!is_scc, bayer_rank_2d(tx, ty))
        });
        tiles
    }

    /// Start a packet with `num_tiles` tiles, or 0 if their number is not known yet.
    fn start_refresh(&mut self, num_tiles: usize) {
        let packet = &mut self.scratch_packet;
        packet.clear();
        packet.extend([PACKET_VERSION, 0, STAGE1_DCT_QUALITY, 0]);
        packet.extend_from_slice(&(num_tiles as u32).to_le_bytes());
    }

    fn begin_refresh_tile(&mut self, tx: usize, ty: usize) {
        let packet = &mut self.scratch_packet;
        packet.extend_from_slice(&(tx as u16).to_le_bytes());
        packet.extend_from_slice(&(ty as u16).to_le_bytes());
    }

    fn end_refresh(
        &mut self,
        num_tiles: usize,
        used_lossy: bool,
        payload: Option<Vec<u8>>,
    ) -> Option<SmartTilePacket> {
        if num_tiles == 0 {
            return None;
        }
        let payload = payload.unwrap_or_else(|| {
            self.patch_tile_count(num_tiles);
            compress_packet_adaptive(&self.scratch_packet, used_lossy)
        });
        Some(SmartTilePacket {
            is_keyframe: false,
            used_lossy,
            had_copy_rect: false,
            dirty_tiles: num_tiles,
            payload,
        })
    }

    /// Send `tiles` at full resolution, in ordinary memory.
    fn sharpen(&mut self, tiles: &[DirtyTile], mut budget: Budget) -> Option<SmartTilePacket> {
        let quant = (
            &build_quant_table(&BASE_LUMA_QUANT, STAGE1_DCT_QUALITY),
            &build_quant_table(&BASE_CHROMA_QUANT, STAGE1_DCT_QUALITY),
        );
        self.start_refresh(0);
        let mut num_tiles = 0;
        for &(tx, ty, x0, y0, tw, th, tidx) in tiles {
            mark_stale(&mut self.prev_ref_stale, tidx);
            self.begin_refresh_tile(tx, ty);
            let track = &mut self.tiles[tidx];
            track.fidelity = write_sharpened_tile(
                self.spectral_pending.remove(&tidx),
                track.fidelity.is_scc_hint(),
                false,
                STAGE1_DCT_QUALITY,
                quant,
                &mut self.ref_bgra,
                &self.source_bgra,
                self.width,
                (x0, y0, tw, th),
                &mut self.scratch_packet,
            );
            num_tiles += 1;
            if budget.is_spent(&mut self.scratch_packet, num_tiles, true) {
                break;
            }
        }
        self.end_refresh(num_tiles, true, budget.payload)
    }

    /// Send the most important of `tiles` at full resolution, in video memory.
    #[cfg(feature = "gpu-encoder")]
    fn sharpen_in_vram(
        &mut self,
        tiles: &[DirtyTile],
        byte_budget: usize,
    ) -> Option<SmartTilePacket> {
        // They are all encoded at once, so their size can only be guessed from the last ones.
        let batch = match self.vram_stage1_bytes_per_tile {
            0 => 32,
            bytes => (byte_budget / bytes.max(96)).max(16),
        };
        let tiles = &tiles[..tiles.len().min(batch)];
        if tiles.is_empty() {
            return None;
        }
        self.start_refresh(tiles.len());
        let mut scatter_rects = Vec::new();
        let mut scatter_pixels = Vec::new();
        let mut to_encode = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let &(tx, ty, x0, y0, tw, th, tidx) = tile;
            let Some(late) = self.spectral_pending.remove(&tidx) else {
                to_encode.push(*tile);
                continue;
            };
            // What these lack needs no GPU.
            self.begin_refresh_tile(tx, ty);
            let mut shown = [0u8; 16384];
            let (to, out) = (&mut shown, &mut self.scratch_packet);
            emit_and_reconstruct_spectral_hf_tile(&late, tw, th, to, 64, 0, 0, out);
            self.tiles[tidx].fidelity = TileFidelity::FullDct {
                q: late.quality.max(74),
                scc: late.is_scc,
            };
            scatter_rects.push(vram::TileRect { x0, y0, tw, th });
            scatter_pixels.extend_from_slice(&shown);
        }
        if !to_encode.is_empty() {
            self.sharpen_on_gpu(&to_encode, &mut scatter_rects, &mut scatter_pixels)?;
        }
        if !scatter_rects.is_empty() {
            let vram_state = self.vram_state.as_mut()?;
            vram_state.scatter_recon_tiles(&scatter_rects, &scatter_pixels);
        }
        let packet = self.end_refresh(tiles.len(), true, None)?;
        self.vram_stage1_bytes_per_tile = (packet.payload.len() / tiles.len()).max(96);
        Some(packet)
    }

    /// Encode `tiles` at full resolution on the GPU, and those with alpha on the CPU.
    #[cfg(feature = "gpu-encoder")]
    fn sharpen_on_gpu(
        &mut self,
        tiles: &[DirtyTile],
        scatter_rects: &mut Vec<vram::TileRect>,
        scatter_pixels: &mut Vec<u8>,
    ) -> Option<()> {
        let quant = (
            &build_quant_table(&BASE_LUMA_QUANT, STAGE1_DCT_QUALITY),
            &build_quant_table(&BASE_CHROMA_QUANT, STAGE1_DCT_QUALITY),
        );
        let vram_state = self.vram_state.as_mut()?;
        let (mut num_transformed, mut num_read_back) = (0, 0);
        let mut cmds = Vec::with_capacity(tiles.len());
        for &(_, _, x0, y0, tw, th, tidx) in tiles {
            let scan = vram_state.scan_flags(tidx);
            let is_scc =
                self.tiles[tidx].fidelity.is_scc_hint() || (scan & vram::SCAN_FLAG_SCC) != 0;
            let mut cmd = vram::VramTileCmd {
                x0,
                y0,
                tw,
                th,
                flags: vram::CMD_FLAG_WANTS_LOSSY,
                batch_idx: u32::MAX,
                extract_idx: u32::MAX,
                q_word_offset: 0,
            };
            if is_scc {
                cmd.flags |= vram::CMD_FLAG_SCC;
            }
            if (scan & vram::SCAN_FLAG_OPAQUE) != 0 {
                cmd.flags |= vram::CMD_FLAG_OPAQUE;
                cmd.batch_idx = num_transformed;
                cmd.q_word_offset = num_transformed * vram::qblocks_words_per_tile(1) as u32;
                num_transformed += 1;
            } else {
                cmd.extract_idx = num_read_back;
                num_read_back += 1;
            }
            cmds.push(cmd);
        }
        vram_state.execute_encode_pass(
            &cmds,
            num_transformed as usize,
            num_read_back as usize,
            1,
            false,
            false,
            STAGE1_DCT_QUALITY,
            None,
            false,
            quant.0,
            quant.1,
            |_, qblocks_flat, extract_bytes| {
                let out = &mut self.scratch_packet;
                for (&(tx, ty, x0, y0, tw, th, tidx), cmd) in tiles.iter().zip(&cmds) {
                    out.extend_from_slice(&(tx as u16).to_le_bytes());
                    out.extend_from_slice(&(ty as u16).to_le_bytes());
                    let is_scc = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
                    let fidelity = &mut self.tiles[tidx].fidelity;
                    if (cmd.flags & vram::CMD_FLAG_OPAQUE) != 0 {
                        let tile = GpuTile {
                            words: &qblocks_flat[cmd.q_word_offset as usize..],
                            size: (tw, th),
                            mv_flag: 0,
                            local_mv: (0, 0),
                            scc_hint: is_scc,
                            full_res: true,
                        };
                        let policy = GpuTilePolicy {
                            quality: STAGE1_DCT_QUALITY,
                            scale: 1,
                            allow_aq: false,
                            allow_spectral: false,
                        };
                        *fidelity = tile.write(policy, out).fidelity;
                        continue;
                    }
                    let pixels = &extract_bytes[cmd.extract_idx as usize * 32768..][..32768];
                    let (cur, reference) = pixels.split_at(16384);
                    let mut shown = [0u8; 16384];
                    shown.copy_from_slice(reference);
                    *fidelity = write_sharpened_tile(
                        None,
                        is_scc,
                        false,
                        STAGE1_DCT_QUALITY,
                        quant,
                        &mut shown,
                        cur,
                        64,
                        (0, 0, tw, th),
                        out,
                    );
                    scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                    scatter_pixels.extend_from_slice(&shown);
                }
            },
        )
    }

    /// Make `tiles` exact, in ordinary memory.
    fn finish(&mut self, tiles: &[DirtyTile], mut budget: Budget) -> Option<SmartTilePacket> {
        self.start_refresh(0);
        let mut num_tiles = 0;
        let mut residuals = Vec::new();
        let mut row_cache = RowColorCache::new();
        let mut pixels = [0u8; 16384];
        for &(tx, ty, x0, y0, tw, th, tidx) in tiles {
            mark_stale(&mut self.prev_ref_stale, tidx);
            row_cache.advance_tile(tx as u32, ty as u32);
            self.begin_refresh_tile(tx, ty);
            let (cur, width) = (&self.source_bgra, self.width);
            let (reference, cache) = (&mut self.ref_bgra, &mut self.tile_cache);
            let out = &mut self.scratch_packet;
            let track = &mut self.tiles[tidx];
            track.fidelity = TileFidelity::Lossless;
            track.motion_streak = 0;
            num_tiles += 1;
            let is_full = (tw, th) == (TILE_SIZE, TILE_SIZE);
            let slot = is_full.then(|| cache.lookup_fb(cur, width, x0, y0, &mut pixels));
            if let Some(slot) = slot.flatten() {
                out.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                out.extend_from_slice(&slot.to_le_bytes());
                let _ = cache.copy_slot_to_fb(slot, reference, width, x0, y0);
                continue;
            }
            let mode_pos = out.len();
            let row_cache = &mut row_cache;
            write_lossless_refinement_tile(
                reference,
                cur,
                width,
                x0,
                y0,
                tw,
                th,
                row_cache,
                &mut residuals,
                out,
            );
            if is_full && is_cacheable_lossless_mode(out[mode_pos]) {
                cache.insert_fb(reference, width, x0, y0, true);
            }
            self.spectral_pending.remove(&tidx);
            if budget.is_spent(out, num_tiles, false) {
                break;
            }
        }
        if num_tiles > 0 && !self.has_pending_lossless_refresh() {
            self.scaling = Scaling::default();
            self.no_scroll_streak = 0;
            self.source_live = false;
        }
        self.end_refresh(num_tiles, false, budget.payload)
    }

    /// Make `tiles` exact, in video memory.
    #[cfg(feature = "gpu-encoder")]
    fn finish_in_vram(
        &mut self,
        tiles: &[DirtyTile],
        mut budget: Budget,
    ) -> Option<SmartTilePacket> {
        if tiles.is_empty() {
            return None;
        }
        self.start_refresh(0);
        let rects: Vec<vram::TileRect> = tiles
            .iter()
            .map(|&(_, _, x0, y0, tw, th, _)| vram::TileRect { x0, y0, tw, th })
            .collect();
        let vram_state = self.vram_state.as_mut()?;
        let mut num_tiles = 0;
        vram_state.gather_refresh_tiles(&rects, |extract_bytes| {
            let out = &mut self.scratch_packet;
            let cache = &mut self.tile_cache;
            let mut residuals = Vec::new();
            let mut shown = [0u8; 16384];
            let mut row_cache = RowColorCache::new();
            for (&(tx, ty, _, _, tw, th, tidx), pixels) in
                tiles.iter().zip(extract_bytes.as_chunks::<32768>().0)
            {
                let (cur, reference) = pixels.split_at(16384);
                row_cache.advance_tile(tx as u32, ty as u32);
                out.extend_from_slice(&(tx as u16).to_le_bytes());
                out.extend_from_slice(&(ty as u16).to_le_bytes());
                let track = &mut self.tiles[tidx];
                track.fidelity = TileFidelity::Lossless;
                track.motion_streak = 0;
                num_tiles += 1;
                let is_full = (tw, th) == (TILE_SIZE, TILE_SIZE);
                if let Some(slot) = is_full.then(|| cache.lookup_tile64(cur)).flatten() {
                    out.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                    out.extend_from_slice(&slot.to_le_bytes());
                    continue;
                }
                let mode_pos = out.len();
                shown.copy_from_slice(reference);
                let (to, row_cache) = (&mut shown, &mut row_cache);
                write_lossless_refinement_tile(
                    to,
                    cur,
                    64,
                    0,
                    0,
                    tw,
                    th,
                    row_cache,
                    &mut residuals,
                    out,
                );
                if is_full && is_cacheable_lossless_mode(out[mode_pos]) {
                    cache.insert_tile64(cur, true);
                }
                self.spectral_pending.remove(&tidx);
                if budget.is_spent(out, num_tiles, false) {
                    break;
                }
            }
        })?;
        vram_state.commit_cur_to_ref_tiles(&rects[..num_tiles]);
        if num_tiles > 0 && !self.has_pending_lossless_refresh() {
            self.scaling = Scaling::default();
            self.no_scroll_streak = 0;
            self.vram_stage1_bytes_per_tile = 0;
        }
        self.end_refresh(num_tiles, false, budget.payload)
    }
}

/// Ends a packet once its compressed size comes to `bytes`. To compress it after every tile would
/// take too long, so the next time is guessed from the last.
struct Budget {
    bytes: usize,
    /// The size before compression to look again at.
    next_check: usize,
    /// The packet, once the budget is spent.
    payload: Option<Vec<u8>>,
}

impl Budget {
    fn new(bytes: usize) -> Self {
        Self {
            bytes,
            next_check: bytes,
            payload: None,
        }
    }

    fn is_spent(&mut self, packet: &mut [u8], num_tiles: usize, used_lossy: bool) -> bool {
        if packet.len() < self.next_check {
            return false;
        }
        packet[4..8].copy_from_slice(&(num_tiles as u32).to_le_bytes());
        let compressed = if used_lossy {
            compress_packet_adaptive(packet, true)
        } else {
            lz4_flex::compress_prepend_size(packet)
        };
        if compressed.len() < self.bytes {
            let ratio = (packet.len() / compressed.len().max(1)).clamp(1, 32);
            let more = (self.bytes - compressed.len()) * ratio;
            self.next_check = packet.len() + more.max(16 * 1024);
            return false;
        }
        self.payload = Some(if used_lossy {
            compressed
        } else {
            rans::compress_lz4_body_with_rans(packet.len(), &compressed).unwrap_or(compressed)
        });
        true
    }
}
