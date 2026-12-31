//! The encoder of one window: it keeps the picture the client has, and sends what differs.

use std::collections::HashMap;
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

use crate::smart_tile::caches::TileRingCache;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::picture::Pictures;
use crate::smart_tile::encode::scaling::Scaling;
use crate::smart_tile::encode::spectral::EncoderSpectralTile;
use crate::smart_tile::encode::track::TileTrack;
use crate::smart_tile::format::{FLAG_FRAME_MV, FLAG_HISTORY};
use crate::smart_tile::history::HistoryHeader;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::vram;

pub(super) mod choose;
mod cpu_frame;
mod dct;
pub(super) mod frame;
#[cfg(feature = "gpu-encoder")]
pub(super) mod gpu_batch;
#[cfg(feature = "gpu-encoder")]
mod gpu_tile;
pub(super) mod intrabc;
pub(super) mod lossless;
pub(super) mod motion;
#[cfg(feature = "gpu-encoder")]
pub(super) mod picture;
pub(super) mod plane;
pub(super) mod refresh;
mod scaling;
pub(super) mod screen;
pub(super) mod scroll;
pub(super) mod spectral;
pub(super) mod tile;
pub(super) mod track;
#[cfg(feature = "gpu-encoder")]
mod vram_frame;
#[cfg(feature = "gpu-encoder")]
mod vram_pack;

/// Output of `SmartTileEncoder::encode` or `encode_lossless_refresh`.
pub struct SmartTilePacket {
    pub is_keyframe: bool,
    pub used_lossy: bool,
    pub had_copy_rect: bool,
    pub dirty_tiles: usize,
    pub payload: Vec<u8>,
}

/// Per-frame diagnostic counters from the VRAM encode path (for server debug logs).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EncodeFrameStats {
    pub gpu_tiles: usize,
    pub extract_tiles: usize,
    pub partial_border_tiles: usize,
    pub settled_tiles: usize,
    /// Tiles all of whose rows the client had, here or elsewhere.
    pub known_tiles: usize,
}

/// Per-window adaptive `SmartTile` encoder.
#[derive(Default)]
pub struct SmartTileEncoder {
    width: u32,
    height: u32,
    /// Bit-exact reconstructed reference framebuffer matching the client decoder (empty when `vram_resident`).
    pub(super) ref_bgra: Vec<u8>,
    /// Reusable snapshot of `ref_bgra` before the current frame, used only when a frame MV is active.
    pub(super) prev_ref_bgra: Vec<u8>,
    /// Most recent lossless source framebuffer (used for automatic idle lossless refinement when CPU-resident).
    pub(super) source_bgra: Vec<u8>,
    /// `source_bgra` holds the last frame, rather than an old one kept only for its allocation.
    source_live: bool,
    /// Tiles where `prev_ref_bgra` may differ from `ref_bgra`; empty when nothing is known.
    prev_ref_stale: Vec<bool>,
    /// Tiles where `source_bgra` may differ from the last frame; empty when nothing is known.
    source_stale: Vec<bool>,
    /// Persistent VRAM buffers when encoding zero-copy GPU `Dmabuf` textures.
    #[cfg(feature = "gpu-encoder")]
    pub(super) vram_state: Option<Box<vram::VramWindowState>>,
    /// True when `ref_bgra` and `source_bgra` reside in `vram_state` on the GPU rather than CPU RAM.
    pub(super) vram_resident: bool,
    pub(super) tiles: Vec<TileTrack>,
    pub(super) scratch_packet: Vec<u8>,
    pub(super) scaling: Scaling,
    /// Consecutive full-screen (>= 80% dirty) frames with no scroll detected;
    /// throttles scroll probing to 1-in-8 frames during full-screen video playback.
    no_scroll_streak: u8,
    /// Adaptive compressed bytes-per-tile estimate for VRAM Stage-1 DCT batches (`0` = uninitialized).
    #[cfg(feature = "gpu-encoder")]
    vram_stage1_bytes_per_tile: usize,
    /// Timestamp of the last window dimension change, used to detect active drag-resizing.
    last_resize: Option<Instant>,
    /// True while the client compositor reports `xdg_toplevel::State::Resizing` (interactive drag).
    resizing: bool,
    /// Sparse cache of Pass-1 quantized blocks for tiles in `TileFidelity::SpectralBase`.
    pub(super) spectral_pending: HashMap<usize, EncoderSpectralTile>,
    /// Deterministic 512-slot Persistent Tile Cache kept in lockstep with `SmartTileDecoder`.
    pub(super) tile_cache: Box<TileRingCache>,
    #[cfg(feature = "gpu-encoder")]
    pub(super) pictures: Pictures,
    /// The rows of the last VRAM pass were packed in parallel.
    #[cfg(feature = "gpu-encoder")]
    pub(super) packed_in_parallel: bool,
    /// Pack VRAM passes in order, to compare with parallel packing in tests.
    #[cfg(feature = "gpu-encoder")]
    pub(super) force_serial_pack: bool,
    /// Diagnostic counters from the most recent VRAM encode pass.
    pub(super) last_stats: EncodeFrameStats,
    /// Optional deterministic clock for unit tests so unoptimized debug runs never expire
    /// `MOTION_WINDOW` / `FULL_SCREEN_VIDEO_WINDOW` / `SETTLED_REFINE_DELAY` under CPU load.
    #[cfg(test)]
    pub(super) test_clock: Option<Instant>,
}

impl SmartTileEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Diagnostic counters recorded by the most recent VRAM encode call.
    pub fn last_frame_stats(&self) -> EncodeFrameStats {
        self.last_stats
    }

    #[inline]
    pub(super) fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(t) = self.test_clock {
            return t;
        }
        Instant::now()
    }

    #[cfg(test)]
    pub(super) fn enable_test_clock(&mut self) {
        self.test_clock = Some(Instant::now());
    }

    #[cfg(test)]
    pub(super) fn advance_test_clock(&mut self, delta: Duration) {
        let base = self.test_clock.unwrap_or_else(Instant::now);
        self.test_clock = Some(base + delta);
    }

    /// Whether the last frame went out in half the size only, and [`Self::encode_detail`] must
    /// follow.
    pub fn detail_pending(&self) -> bool {
        #[cfg(feature = "gpu-encoder")]
        return self.pictures.detail_pending;
        #[cfg(not(feature = "gpu-encoder"))]
        false
    }

    /// Update whether the client is actively performing an interactive resize drag.
    pub fn set_resizing(&mut self, resizing: bool) {
        self.resizing = resizing;
    }

    /// Rewrite the `u32` tile count in `scratch_packet` (located after any frame MV).
    fn patch_tile_count(&mut self, count: usize) {
        let mut off = 4;
        if (self.scratch_packet[1] & FLAG_FRAME_MV) != 0 {
            off += 4;
        }
        if (self.scratch_packet[1] & FLAG_HISTORY) != 0 {
            off += HistoryHeader::LEN;
        }
        self.scratch_packet[off..off + 4].copy_from_slice(&(count as u32).to_le_bytes());
    }

    /// Encode a new `BGRA` frame at the given DCT quality (`1..=100`).
    pub fn encode(&mut self, width: u32, height: u32, bgra: &[u8], quality: u8) -> SmartTilePacket {
        self.encode_with_damage(width, height, bgra, quality, None)
    }
}
