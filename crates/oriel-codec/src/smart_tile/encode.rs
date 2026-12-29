//! The encoder of one window: it keeps the picture the client has, and sends what differs.

use std::collections::HashMap;
#[cfg(feature = "gpu-encoder")]
use std::collections::VecDeque;
#[cfg(any(test, feature = "gpu-encoder"))]
use std::time::Duration;
use std::time::Instant;

#[cfg(feature = "gpu-encoder")]
use crate::h264;
use crate::smart_tile::caches::TileRingCache;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::picture::{H264Done, PendingPicture, PictureTile};
use crate::smart_tile::encode::spectral::EncoderSpectralTile;
use crate::smart_tile::encode::track::TileTrack;
use crate::smart_tile::format::FLAG_FRAME_MV;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::vram;

pub(super) mod choose;
mod cpu_frame;
#[cfg(feature = "gpu-encoder")]
pub(super) mod gpu_batch;
pub(super) mod intrabc;
pub(super) mod lossless;
pub(super) mod motion;
#[cfg(feature = "gpu-encoder")]
pub(super) mod picture;
pub(super) mod plane;
pub(super) mod refresh;
pub(super) mod screen;
pub(super) mod scroll;
pub(super) mod spectral;
mod tile;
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
    /// Hysteresis latch for 2x2 half-res mode on HiDPI (enter under congestion/full-screen video,
    /// exit when uncongested so normal scrolling stays sharp at full resolution).
    pub(super) in_half_res: bool,
    /// Hysteresis latch for 4x4 quarter-res congestion mode (enter <= 28, exit >= 40)
    /// to prevent oscillating across the quarter-res <-> half-res bandwidth cliff.
    pub(super) in_quarter_res: bool,
    /// Consecutive full-screen (>= 80% dirty) frames with no scroll detected;
    /// throttles scroll probing to 1-in-8 frames during full-screen video playback.
    no_scroll_streak: u8,
    /// Consecutive non-scroll full-screen (`>= 50%` dirty) motion frames within `MOTION_WINDOW`;
    /// prevents one-shot UI tab switches at `57..=68` from dropping immediately into Half-Res blur.
    pub(super) full_screen_video_streak: u8,
    /// Timestamp of the last non-scroll full-screen motion frame.
    pub(super) last_full_screen_motion: Option<Instant>,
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
    /// Send changes of a large part of the window as H.264 pictures (`set_h264`).
    #[cfg(feature = "gpu-encoder")]
    pub(super) h264_enabled: bool,
    #[cfg(feature = "gpu-encoder")]
    pub(super) h264: Option<h264::Encoder>,
    /// The encoder of the pictures of half the size, a stream of their own.
    #[cfg(feature = "gpu-encoder")]
    h264_half: Option<h264::Encoder>,
    /// See [`Self::set_slow_network`].
    #[cfg(feature = "gpu-encoder")]
    slow_network: bool,
    /// The picture being encoded in the background.
    #[cfg(feature = "gpu-encoder")]
    h264_job: Option<std::sync::mpsc::Receiver<H264Done>>,
    #[cfg(feature = "gpu-encoder")]
    pending_picture: Option<PendingPicture>,
    /// The client lacks a picture that failed in the background, or the reference lacks one that
    /// the client has. Either way they differ, and the next frame must be whole.
    #[cfg(feature = "gpu-encoder")]
    pub(super) picture_lost: bool,
    #[cfg(feature = "gpu-encoder")]
    background_pictures: bool,
    /// The last picture had half the size.
    #[cfg(feature = "gpu-encoder")]
    h264_last_half: bool,
    /// A fast scroll is being sent in pictures of half the size.
    #[cfg(feature = "gpu-encoder")]
    pub(super) in_fast_scroll: bool,
    #[cfg(feature = "gpu-encoder")]
    pub(super) half_size_min_pixels: u64,
    /// See [`Self::set_half_size`].
    #[cfg(feature = "gpu-encoder")]
    half_size_scroll: Option<f32>,
    /// See [`Self::set_half_size`].
    #[cfg(feature = "gpu-encoder")]
    preview_after: Option<Duration>,
    /// How long the last VRAM scan took, for the log.
    #[cfg(feature = "gpu-encoder")]
    scan_took: Duration,
    /// When an H.264 picture was last sent.
    #[cfg(feature = "gpu-encoder")]
    last_picture: Option<Instant>,
    /// The last frame went out in half the size only, and its full picture must follow.
    detail_pending: bool,
    /// When the last VRAM frame was encoded.
    #[cfg(feature = "gpu-encoder")]
    last_vram_frame: Option<Instant>,
    /// Pixels moved and the time they took in 1/60 s, newest first.
    #[cfg(feature = "gpu-encoder")]
    recent_moves: VecDeque<(f32, f32)>,
    /// Tiles last sent in an H.264 picture whose pixels the VRAM reference lacks so far (empty
    /// for none). Every further picture repeats them, so its reconstruction has them all.
    #[cfg(feature = "gpu-encoder")]
    h264_tiles: Vec<PictureTile>,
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
        self.detail_pending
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
        self.scratch_packet[off..off + 4].copy_from_slice(&(count as u32).to_le_bytes());
    }

    /// Encode a new `BGRA` frame at the given DCT quality (`1..=100`).
    pub fn encode(&mut self, width: u32, height: u32, bgra: &[u8], quality: u8) -> SmartTilePacket {
        self.encode_with_damage(width, height, bgra, quality, None)
    }
}
