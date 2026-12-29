//! Making lossy tiles exact again, a few at a time, once they rest.

use std::time::{Duration, Instant};

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::color::{
    bgra_tile_to_alpha, bgra_tile_to_ycbcr420, ycbcr420_cfl_to_bgra_tile, ycbcr420_to_bgra_tile,
};
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::encode::choose::{fit_cfl_alphas_cpu, should_use_inter_tile};
use crate::smart_tile::encode::lossless::write_lossless_refinement_tile;
use crate::smart_tile::encode::plane::encode_and_reconstruct_plane_ext;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::plane::encode_plane_packed;
use crate::smart_tile::encode::screen::tile_is_opaque;
use crate::smart_tile::encode::spectral::emit_and_reconstruct_spectral_hf_tile;
use crate::smart_tile::encode::track::{TileFidelity, TileTrack};
use crate::smart_tile::encode::{SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, MODE_DCT_INTER, MODE_DCT_INTRA, MODE_DCT_SCC_INTER,
    MODE_DCT_SCC_INTRA, MODE_FLAG_ALPHA, MODE_FLAG_CACHE_HIT, MODE_MV_SKIP, PACKET_VERSION,
    TILE_SIZE,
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
            self.flush_h264_reference();
            if self.picture_lost {
                // The next frame may be long in coming: send the last one again.
                let frame = self.vram_state.as_ref()?.download_cur_bgra()?;
                return Some(self.encode(self.width, self.height, &frame, STAGE1_DCT_QUALITY));
            }
        }
        let tile_limit = max_tiles.max(1);
        let byte_budget = max_compressed_bytes.max(16 * 1024);
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let rows = self.height.div_ceil(TILE_SIZE) as usize;

        let packet = match stage {
            RefreshStage::FastDct => {
                self.encode_stage1_dct_refresh(cols, rows, tile_limit, byte_budget)
            }
            RefreshStage::Lossless => {
                self.encode_stage2_lossless_refresh(cols, rows, tile_limit, byte_budget)
            }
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

    fn collect_refresh_candidates(
        &self,
        cols: usize,
        rows: usize,
        stage: RefreshStage,
        tile_limit: usize,
    ) -> Vec<(usize, usize, u32, u32, u32, u32, usize)> {
        let mut cands: Vec<(bool, u32, usize, usize, u32, u32, u32, u32, usize)> = Vec::new();
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (self.height - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let tidx = ty * cols + tx;
                let fid = self.tiles[tidx].fidelity;
                let eligible = match stage {
                    RefreshStage::FastDct => fid.needs_stage1_dct(),
                    RefreshStage::Lossless => fid.is_lossy(),
                };
                if !eligible {
                    continue;
                }
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (self.width - x0).min(TILE_SIZE);
                cands.push((
                    !fid.is_scc_hint(),
                    bayer_rank_2d(tx, ty),
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                ));
            }
        }
        cands.sort_unstable_by_key(|&(non_scc, rank, ..)| (non_scc, rank));
        cands
            .into_iter()
            .take(tile_limit)
            .map(|(_, _, tx, ty, x0, y0, tw, th, tidx)| (tx, ty, x0, y0, tw, th, tidx))
            .collect()
    }

    fn encode_stage1_dct_refresh(
        &mut self,
        cols: usize,
        rows: usize,
        tile_limit: usize,
        byte_budget: usize,
    ) -> Option<SmartTilePacket> {
        let luma_q = build_quant_table(&BASE_LUMA_QUANT, STAGE1_DCT_QUALITY);
        let chroma_q = build_quant_table(&BASE_CHROMA_QUANT, STAGE1_DCT_QUALITY);

        #[cfg(feature = "gpu-encoder")]
        if self.vram_resident {
            let vram_batch_limit = if self.vram_stage1_bytes_per_tile == 0 {
                tile_limit.min(32)
            } else {
                (byte_budget / self.vram_stage1_bytes_per_tile.max(96))
                    .clamp(16.min(tile_limit), tile_limit)
            };
            let candidates = self.collect_refresh_candidates(
                cols,
                rows,
                RefreshStage::FastDct,
                vram_batch_limit,
            );
            if candidates.is_empty() {
                return None;
            }
            let vram_state = self.vram_state.as_mut()?;

            let mut spectral_cands = Vec::new();
            let mut normal_cands = Vec::new();
            for &cand in &candidates {
                if self.spectral_pending.contains_key(&cand.6) {
                    spectral_cands.push(cand);
                } else {
                    normal_cands.push(cand);
                }
            }

            let refresh_count = candidates.len();
            self.scratch_packet.clear();
            self.scratch_packet.push(PACKET_VERSION);
            self.scratch_packet.push(0);
            self.scratch_packet.push(STAGE1_DCT_QUALITY);
            self.scratch_packet.push(0);
            self.scratch_packet
                .extend_from_slice(&(refresh_count as u32).to_le_bytes());

            let mut alpha_scatter_rects: Vec<vram::TileRect> = Vec::new();
            let mut alpha_scatter_pixels: Vec<u8> = Vec::new();

            // Spectral Pass 2 (HF 10..64) needs ZERO GPU forward DCT: serialize cached `q_words`
            // directly on CPU and scatter bit-exact reconstructed tiles back to VRAM `ref_buf`.
            for &(tx, ty, x0, y0, tw, th, tidx) in &spectral_cands {
                if let Some(spec) = self.spectral_pending.remove(&tidx) {
                    self.scratch_packet
                        .extend_from_slice(&(tx as u16).to_le_bytes());
                    self.scratch_packet
                        .extend_from_slice(&(ty as u16).to_le_bytes());
                    let mut ref_local = [0u8; 16384];
                    emit_and_reconstruct_spectral_hf_tile(
                        &spec,
                        tw,
                        th,
                        &mut ref_local,
                        64,
                        0,
                        0,
                        &mut self.scratch_packet,
                    );
                    self.tiles[tidx].fidelity = TileFidelity::FullDct {
                        q: spec.quality.max(74),
                        scc: spec.is_scc,
                    };
                    alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                    alpha_scatter_pixels.extend_from_slice(&ref_local);
                }
            }

            if !normal_cands.is_empty() {
                let mut cmds = Vec::with_capacity(normal_cands.len());
                let mut num_lossy_opaque = 0usize;
                let mut num_extract = 0usize;
                let mut next_q_word_offset = 0u32;
                for &(_tx, _ty, x0, y0, tw, th, tidx) in &normal_cands {
                    let sflags = vram_state.scan_flags(tidx);
                    let is_opaque = (sflags & vram::SCAN_FLAG_OPAQUE) != 0;
                    let is_scc = self.tiles[tidx].fidelity.is_scc_hint()
                        || (sflags & vram::SCAN_FLAG_SCC) != 0;
                    let mut cflags = vram::CMD_FLAG_WANTS_LOSSY;
                    if is_opaque {
                        cflags |= vram::CMD_FLAG_OPAQUE;
                    }
                    if is_scc {
                        cflags |= vram::CMD_FLAG_SCC;
                    }
                    let (batch_idx, extract_idx, q_word_offset) = if is_opaque {
                        let q_off = next_q_word_offset;
                        next_q_word_offset += vram::qblocks_words_per_tile(1) as u32;
                        let b = num_lossy_opaque as u32;
                        num_lossy_opaque += 1;
                        (b, u32::MAX, q_off)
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

                let out_buf = &mut self.scratch_packet;
                let tiles_slice = &mut self.tiles;

                vram_state.execute_encode_pass(
                    &cmds,
                    num_lossy_opaque,
                    num_extract,
                    1,
                    false,
                    false,
                    STAGE1_DCT_QUALITY,
                    None,
                    false,
                    &luma_q,
                    &chroma_q,
                    |_mv_res, qblocks_flat, extract_bytes| {
                        for (cmd_idx, &(tx, ty, x0, y0, tw, th, tidx)) in
                            normal_cands.iter().enumerate()
                        {
                            let cmd = cmds[cmd_idx];
                            let is_opaque = (cmd.flags & vram::CMD_FLAG_OPAQUE) != 0;
                            let is_scc_hint = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
                            out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                            out_buf.extend_from_slice(&(ty as u16).to_le_bytes());

                            if is_opaque {
                                let q_tile_base = cmd.q_word_offset as usize;
                                let q_hdr = qblocks_flat[q_tile_base] as u32;
                                let use_inter = (q_hdr & 1) != 0;
                                let is_scc_dct = (q_hdr & 2) != 0;
                                let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
                                let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
                                let q_blocks_base = q_tile_base + 1;

                                let luma_bx = (tw as usize).div_ceil(8);
                                let luma_by = (th as usize).div_ceil(8);
                                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                                let num_luma = luma_bx * luma_by;
                                let num_chroma = chroma_bx * chroma_by;

                                if use_inter {
                                    out_buf.push(if is_scc_dct {
                                        MODE_DCT_SCC_INTER
                                    } else {
                                        MODE_DCT_INTER
                                    });
                                } else {
                                    out_buf.push(if is_scc_dct {
                                        MODE_DCT_SCC_INTRA
                                    } else {
                                        MODE_DCT_INTRA
                                    });
                                }
                                if is_scc_dct {
                                    out_buf.push(alpha_cb);
                                    out_buf.push(alpha_cr);
                                }

                                let luma_end = q_blocks_base + num_luma * 32;
                                let cb_end = luma_end + num_chroma * 32;
                                let cr_end = cb_end + num_chroma * 32;
                                encode_plane_packed(
                                    &qblocks_flat[q_blocks_base..luma_end],
                                    luma_bx,
                                    luma_by,
                                    out_buf,
                                );
                                encode_plane_packed(
                                    &qblocks_flat[luma_end..cb_end],
                                    chroma_bx,
                                    chroma_by,
                                    out_buf,
                                );
                                encode_plane_packed(
                                    &qblocks_flat[cb_end..cr_end],
                                    chroma_bx,
                                    chroma_by,
                                    out_buf,
                                );
                                tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                    q: STAGE1_DCT_QUALITY,
                                    scc: is_scc_dct || is_scc_hint,
                                };
                            } else {
                                let ex_base = (cmd.extract_idx as usize) * 32768;
                                let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
                                let mut ref_local = [0u8; 16384];
                                ref_local.copy_from_slice(
                                    &extract_bytes[ex_base + 16384..ex_base + 32768],
                                );
                                write_fullres_dct_refinement_tile(
                                    &mut ref_local,
                                    cur_tile,
                                    64,
                                    0,
                                    0,
                                    tw,
                                    th,
                                    is_scc_hint,
                                    false,
                                    &luma_q,
                                    &chroma_q,
                                    out_buf,
                                );
                                tiles_slice[tidx].fidelity = TileFidelity::FullDct {
                                    q: STAGE1_DCT_QUALITY,
                                    scc: is_scc_hint,
                                };
                                alpha_scatter_rects.push(vram::TileRect { x0, y0, tw, th });
                                alpha_scatter_pixels.extend_from_slice(&ref_local);
                            }
                        }
                    },
                )?;
            }

            if !alpha_scatter_rects.is_empty() {
                vram_state.scatter_recon_tiles(&alpha_scatter_rects, &alpha_scatter_pixels);
            }

            let payload = compress_packet_adaptive(&self.scratch_packet, true);
            self.vram_stage1_bytes_per_tile = (payload.len() / refresh_count.max(1)).max(96);
            return Some(SmartTilePacket {
                is_keyframe: false,
                used_lossy: true,
                had_copy_rect: false,
                dirty_tiles: refresh_count,
                payload,
            });
        }

        let candidates =
            self.collect_refresh_candidates(cols, rows, RefreshStage::FastDct, tile_limit);
        if candidates.is_empty() {
            return None;
        }

        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        self.scratch_packet.push(0);
        self.scratch_packet.push(STAGE1_DCT_QUALITY);
        self.scratch_packet.push(0);
        self.scratch_packet.extend_from_slice(&0u32.to_le_bytes());

        let mut refresh_count = 0usize;
        let mut next_check_raw_len = byte_budget;
        let mut ready_payload: Option<Vec<u8>> = None;

        for &(tx, ty, x0, y0, tw, th, tidx) in &candidates {
            mark_stale(&mut self.prev_ref_stale, tidx);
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
                    self.width,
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
                    &self.source_bgra,
                    self.width,
                    x0,
                    y0,
                    tw,
                    th,
                    is_scc,
                    false,
                    &luma_q,
                    &chroma_q,
                    &mut self.scratch_packet,
                );
                self.tiles[tidx].fidelity = TileFidelity::FullDct {
                    q: STAGE1_DCT_QUALITY,
                    scc: is_scc,
                };
            }
            refresh_count += 1;

            if self.scratch_packet.len() >= next_check_raw_len {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                let compressed = compress_packet_adaptive(&self.scratch_packet, true);
                if compressed.len() >= byte_budget {
                    ready_payload = Some(compressed);
                    break;
                }
                let remaining_comp = byte_budget - compressed.len();
                let raw_per_comp =
                    (self.scratch_packet.len() / compressed.len().max(1)).clamp(1, 32);
                let extra_raw = (remaining_comp * raw_per_comp).max(16 * 1024);
                next_check_raw_len = self.scratch_packet.len() + extra_raw;
            }
        }
        if refresh_count == 0 {
            return None;
        }

        let payload = match ready_payload {
            Some(p) => p,
            None => {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                compress_packet_adaptive(&self.scratch_packet, true)
            }
        };
        Some(SmartTilePacket {
            is_keyframe: false,
            used_lossy: true,
            had_copy_rect: false,
            dirty_tiles: refresh_count,
            payload,
        })
    }

    fn encode_stage2_lossless_refresh(
        &mut self,
        cols: usize,
        rows: usize,
        tile_limit: usize,
        byte_budget: usize,
    ) -> Option<SmartTilePacket> {
        let candidates =
            self.collect_refresh_candidates(cols, rows, RefreshStage::Lossless, tile_limit);
        if candidates.is_empty() {
            return None;
        }

        #[cfg(feature = "gpu-encoder")]
        if self.vram_resident {
            let vram_state = self.vram_state.as_mut()?;
            let rects: Vec<vram::TileRect> = candidates
                .iter()
                .map(|&(_tx, _ty, x0, y0, tw, th, _tidx)| vram::TileRect { x0, y0, tw, th })
                .collect();

            self.scratch_packet.clear();
            self.scratch_packet.push(PACKET_VERSION);
            self.scratch_packet.push(0);
            self.scratch_packet.push(80);
            self.scratch_packet.push(0);
            self.scratch_packet.extend_from_slice(&0u32.to_le_bytes());

            let scratch_packet = &mut self.scratch_packet;
            let tiles_slice = &mut self.tiles;
            let tile_cache = &mut self.tile_cache;
            let mut refresh_count = 0usize;
            let mut ready_payload: Option<Vec<u8>> = None;

            vram_state.gather_refresh_tiles(&rects, |extract_bytes| {
                let mut next_check_raw_len = byte_budget;
                let mut residual_samples =
                    Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
                let mut ref_local = [0u8; 16384];
                let mut row_cache = RowColorCache::new();

                for (idx, &(tx, ty, _x0, _y0, tw, th, tidx)) in candidates.iter().enumerate() {
                    row_cache.advance_tile(tx as u32, ty as u32);
                    let ex_base = idx * 32768;
                    let cur_tile = &extract_bytes[ex_base..ex_base + 16384];
                    ref_local.copy_from_slice(&extract_bytes[ex_base + 16384..ex_base + 32768]);

                    scratch_packet.extend_from_slice(&(tx as u16).to_le_bytes());
                    scratch_packet.extend_from_slice(&(ty as u16).to_le_bytes());
                    if tw == TILE_SIZE && th == TILE_SIZE {
                        if let Some(slot) = tile_cache.lookup_tile64(cur_tile) {
                            scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                            scratch_packet.extend_from_slice(&slot.to_le_bytes());
                            tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                            tiles_slice[tidx].motion_streak = 0;
                            refresh_count += 1;
                            continue;
                        }
                    }
                    let mode_pos = scratch_packet.len();
                    write_lossless_refinement_tile(
                        &mut ref_local,
                        cur_tile,
                        64,
                        0,
                        0,
                        tw,
                        th,
                        &mut row_cache,
                        &mut residual_samples,
                        scratch_packet,
                    );
                    if tw == TILE_SIZE
                        && th == TILE_SIZE
                        && is_cacheable_lossless_mode(scratch_packet[mode_pos])
                    {
                        tile_cache.insert_tile64(cur_tile, true);
                    }
                    tiles_slice[tidx].fidelity = TileFidelity::Lossless;
                    tiles_slice[tidx].motion_streak = 0;
                    self.spectral_pending.remove(&tidx);
                    refresh_count += 1;

                    if scratch_packet.len() >= next_check_raw_len {
                        scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                        let compressed = lz4_flex::compress_prepend_size(scratch_packet);
                        if compressed.len() >= byte_budget {
                            let final_pkt = rans::compress_lz4_body_with_rans(
                                scratch_packet.len(),
                                &compressed,
                            )
                            .unwrap_or(compressed);
                            ready_payload = Some(final_pkt);
                            break;
                        }
                        let remaining_comp = byte_budget - compressed.len();
                        let raw_per_comp =
                            (scratch_packet.len() / compressed.len().max(1)).clamp(1, 32);
                        let extra_raw = (remaining_comp * raw_per_comp).max(16 * 1024);
                        next_check_raw_len = scratch_packet.len() + extra_raw;
                    }
                }
            })?;

            if refresh_count == 0 {
                return None;
            }
            vram_state.commit_cur_to_ref_tiles(&rects[..refresh_count]);
            if !self.has_pending_lossless_refresh() {
                self.in_half_res = false;
                self.in_quarter_res = false;
                self.no_scroll_streak = 0;
                self.full_screen_video_streak = 0;
                self.last_full_screen_motion = None;
                self.vram_stage1_bytes_per_tile = 0;
            }
            let payload = match ready_payload {
                Some(p) => p,
                None => {
                    self.scratch_packet[4..8]
                        .copy_from_slice(&(refresh_count as u32).to_le_bytes());
                    compress_packet_adaptive(&self.scratch_packet, false)
                }
            };
            return Some(SmartTilePacket {
                is_keyframe: false,
                used_lossy: false,
                had_copy_rect: false,
                dirty_tiles: refresh_count,
                payload,
            });
        }

        self.scratch_packet.clear();
        self.scratch_packet.push(PACKET_VERSION);
        self.scratch_packet.push(0); // not keyframe
        self.scratch_packet.push(80);
        self.scratch_packet.push(0); // 0 copy rects
        self.scratch_packet.extend_from_slice(&0u32.to_le_bytes()); // patched once tile count is known

        let mut refresh_count = 0usize;
        let mut next_check_raw_len = byte_budget;
        let mut ready_payload: Option<Vec<u8>> = None;
        let mut residual_samples =
            Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
        let mut row_cache = RowColorCache::new();

        let mut cache_scratch = [0u8; 16384];
        for &(tx, ty, x0, y0, tw, th, tidx) in &candidates {
            mark_stale(&mut self.prev_ref_stale, tidx);
            row_cache.advance_tile(tx as u32, ty as u32);
            self.scratch_packet
                .extend_from_slice(&(tx as u16).to_le_bytes());
            self.scratch_packet
                .extend_from_slice(&(ty as u16).to_le_bytes());
            if tw == TILE_SIZE && th == TILE_SIZE {
                if let Some(slot) = self.tile_cache.lookup_fb(
                    &self.source_bgra,
                    self.width,
                    x0,
                    y0,
                    &mut cache_scratch,
                ) {
                    self.scratch_packet.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
                    self.scratch_packet.extend_from_slice(&slot.to_le_bytes());
                    let _ = self.tile_cache.copy_slot_to_fb(
                        slot,
                        &mut self.ref_bgra,
                        self.width,
                        x0,
                        y0,
                    );
                    self.tiles[tidx].fidelity = TileFidelity::Lossless;
                    self.tiles[tidx].motion_streak = 0;
                    refresh_count += 1;
                    continue;
                }
            }
            let mode_pos = self.scratch_packet.len();
            write_lossless_refinement_tile(
                &mut self.ref_bgra,
                &self.source_bgra,
                self.width,
                x0,
                y0,
                tw,
                th,
                &mut row_cache,
                &mut residual_samples,
                &mut self.scratch_packet,
            );
            if tw == TILE_SIZE
                && th == TILE_SIZE
                && is_cacheable_lossless_mode(self.scratch_packet[mode_pos])
            {
                self.tile_cache
                    .insert_fb(&self.ref_bgra, self.width, x0, y0, true);
            }
            self.tiles[tidx].fidelity = TileFidelity::Lossless;
            self.tiles[tidx].motion_streak = 0;
            self.spectral_pending.remove(&tidx);
            refresh_count += 1;

            if self.scratch_packet.len() >= next_check_raw_len {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                let compressed = lz4_flex::compress_prepend_size(&self.scratch_packet);
                if compressed.len() >= byte_budget {
                    let final_pkt =
                        rans::compress_lz4_body_with_rans(self.scratch_packet.len(), &compressed)
                            .unwrap_or(compressed);
                    ready_payload = Some(final_pkt);
                    break;
                }
                let remaining_comp = byte_budget - compressed.len();
                let raw_per_comp =
                    (self.scratch_packet.len() / compressed.len().max(1)).clamp(1, 32);
                let extra_raw = (remaining_comp * raw_per_comp).max(16 * 1024);
                next_check_raw_len = self.scratch_packet.len() + extra_raw;
            }
        }
        if refresh_count == 0 {
            return None;
        }

        if !self.has_pending_lossless_refresh() {
            self.in_half_res = false;
            self.in_quarter_res = false;
            self.no_scroll_streak = 0;
            self.full_screen_video_streak = 0;
            self.last_full_screen_motion = None;
            self.source_live = false;
        }

        let payload = match ready_payload {
            Some(p) => p,
            None => {
                self.scratch_packet[4..8].copy_from_slice(&(refresh_count as u32).to_le_bytes());
                compress_packet_adaptive(&self.scratch_packet, false)
            }
        };
        Some(SmartTilePacket {
            is_keyframe: false,
            used_lossy: false,
            had_copy_rect: false,
            dirty_tiles: refresh_count,
            payload,
        })
    }
}

/// Encode a single Full-Res `Q80` Stage-1 DCT refinement tile (`MODE_DCT(_SCC)_INTER` or `INTRA`)
/// from `cur_bgra` against `ref_bgra`, updating `ref_bgra` bit-identically to `SmartTileDecoder`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_fullres_dct_refinement_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    is_scc: bool,
    emit_aq_zero: bool,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    out: &mut Vec<u8>,
) {
    let has_alpha = !tile_is_opaque(cur_bgra, fb_w, x0, y0, tw, th);
    let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
    let mut cur_y = [0i32; 64 * 64];
    let mut cur_cb = [0i32; 32 * 32];
    let mut cur_cr = [0i32; 32 * 32];
    let mut ref_y = [0i32; 64 * 64];
    let mut ref_cb = [0i32; 32 * 32];
    let mut ref_cr = [0i32; 32 * 32];
    let mut recon_y = [0i32; 64 * 64];
    let mut recon_cb = [0i32; 32 * 32];
    let mut recon_cr = [0i32; 32 * 32];
    let mut cur_a = [0i32; 64 * 64];
    let mut ref_a = [0i32; 64 * 64];
    let mut recon_a = [0i32; 64 * 64];

    bgra_tile_to_ycbcr420(
        cur_bgra,
        fb_w,
        x0,
        y0,
        tw,
        th,
        &mut cur_y,
        &mut cur_cb,
        &mut cur_cr,
    );
    bgra_tile_to_ycbcr420(
        ref_bgra,
        fb_w,
        x0,
        y0,
        tw,
        th,
        &mut ref_y,
        &mut ref_cb,
        &mut ref_cr,
    );
    if has_alpha {
        bgra_tile_to_alpha(cur_bgra, fb_w, x0, y0, tw, th, &mut cur_a);
        bgra_tile_to_alpha(ref_bgra, fb_w, x0, y0, tw, th, &mut ref_a);
    }

    let use_inter = should_use_inter_tile(&cur_y, &ref_y);
    let luma_bx = (tw as usize).div_ceil(8);
    let luma_by = (th as usize).div_ceil(8);
    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
    let apply_loop_filter = !is_scc;
    let mut cfl_patch_pos: Option<usize> = None;

    if use_inter {
        let m = if is_scc {
            MODE_DCT_SCC_INTER
        } else {
            MODE_DCT_INTER
        };
        out.push(m | alpha_flag);
        if emit_aq_zero && !is_scc {
            out.push(0);
        }
        if is_scc {
            cfl_patch_pos = Some(out.len());
            out.extend_from_slice(&[0, 0]);
        }
        encode_and_reconstruct_plane_ext(
            &cur_y,
            Some(&ref_y),
            &mut recon_y,
            64,
            luma_bx,
            luma_by,
            luma_q,
            apply_loop_filter,
            out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cb,
            Some(&ref_cb),
            &mut recon_cb,
            32,
            chroma_bx,
            chroma_by,
            chroma_q,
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
            chroma_q,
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
                luma_q,
                apply_loop_filter,
                out,
            );
        }
    } else {
        let m = if is_scc {
            MODE_DCT_SCC_INTRA
        } else {
            MODE_DCT_INTRA
        };
        out.push(m | alpha_flag);
        if emit_aq_zero && !is_scc {
            out.push(0);
        }
        if is_scc {
            cfl_patch_pos = Some(out.len());
            out.extend_from_slice(&[0, 0]);
        }
        encode_and_reconstruct_plane_ext(
            &cur_y,
            None,
            &mut recon_y,
            64,
            luma_bx,
            luma_by,
            luma_q,
            apply_loop_filter,
            out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cb,
            None,
            &mut recon_cb,
            32,
            chroma_bx,
            chroma_by,
            chroma_q,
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
            chroma_q,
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
                luma_q,
                apply_loop_filter,
                out,
            );
        }
    }

    if let Some(patch_pos) = cfl_patch_pos {
        let (alpha_cb, alpha_cr) = fit_cfl_alphas_cpu(
            cur_bgra, fb_w, x0, y0, tw, th, &recon_y, &recon_cb, &recon_cr,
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
            y0,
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
            y0,
            tw,
            th,
        );
    }
}
