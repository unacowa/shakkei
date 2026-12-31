//! What the encoder remembers of each tile: how exact the client's copy is, and its motion.

use std::time::{Duration, Instant};

use crate::smart_tile::format::TILE_SIZE;

/// Minimum dirty tile count in a single frame to engage Spectral Progressive Pass 1 on Intra tiles
/// (tab switches, new windows, photo-page scrolls, scene cuts), keeping small/medium updates
/// single-pass while engaging on full-window / large-pane bursts (`>= 96` tiles = ~20% of 1080p).
pub(super) const SPECTRAL_BURST_MIN_TILES: usize = 96;

/// Window after a tile's last change during which a subsequent change increments its motion streak.
pub(super) const MOTION_WINDOW: Duration = Duration::from_millis(220);

/// Window after a dimension change during which a subsequent resize switches to lossy DCT intra
/// keyframes so drag-resizing stays responsive on slower connections (refined losslessly when idle).
pub(super) const RESIZE_LOSSY_WINDOW: Duration = Duration::from_millis(600);

/// Quality threshold at or below which even a single resize uses a lossy DCT intra keyframe
/// (adaptive congestion control has already detected a slow/congested link).
pub(super) const RESIZE_CONGESTED_QUALITY: u8 = 68;

/// Number of consecutive motion updates before an opaque tile switches to lossy DCT.
pub(crate) const MOTION_STREAK_THRESHOLD: u8 = 2;

/// Progressive fidelity state of a 64x64 tile currently displayed on the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum TileFidelity {
    #[default]
    Lossless,
    /// 2-endpoint 4-bit antialiased text ramp (`1 <= max_err <= 8`; already crisp, skips Stage-1 DCT).
    TextRamp,
    /// Full-resolution 1x1 DCT (`q` in `20..=95`).
    FullDct { q: u8, scc: bool },
    /// JPEG XL-style Spectral Progressive Pass-1 base (`zi = 0..SPECTRAL_SPLIT` at quality `q`),
    /// awaiting Pass-2 HF refinement (`zi = SPECTRAL_SPLIT..64`) in Stage 1 (`35 ms`).
    SpectralBase { q: u8, scc: bool },
    /// 2x2 downsampled Half-Res DCT.
    HalfDct { scc: bool },
    /// 4x4 downsampled Quarter-Res DCT.
    QuarterDct { scc: bool },
}

impl TileFidelity {
    #[inline]
    pub(super) const fn is_lossy(self) -> bool {
        !matches!(self, Self::Lossless)
    }

    #[inline]
    pub(super) const fn needs_stage1_dct(self) -> bool {
        match self {
            Self::Lossless | Self::TextRamp => false,
            Self::FullDct { q, .. } => q < 74,
            Self::SpectralBase { .. } | Self::HalfDct { .. } | Self::QuarterDct { .. } => true,
        }
    }

    #[inline]
    pub(super) const fn is_scc_hint(self) -> bool {
        match self {
            Self::Lossless => false,
            Self::TextRamp => true,
            Self::FullDct { scc, .. }
            | Self::SpectralBase { scc, .. }
            | Self::HalfDct { scc }
            | Self::QuarterDct { scc } => scc,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct TileTrack {
    pub(crate) motion_streak: u8,
    pub(crate) last_change: Option<Instant>,
    pub(crate) fidelity: TileFidelity,
    /// Last converged local half-pel motion vector `(dx_h, dy_h)` for temporal/spatial GPU MV seeding.
    #[cfg(feature = "gpu-encoder")]
    pub(super) last_mv_hpel: (i8, i8),
    /// When it last changed in a scroll, the tile only moved.
    #[cfg(feature = "gpu-encoder")]
    pub(super) just_moved: bool,
}

impl TileTrack {
    #[inline]
    pub(crate) const fn is_lossy(&self) -> bool {
        self.fidelity.is_lossy()
    }

    #[inline]
    pub(super) const fn is_dct(&self) -> bool {
        matches!(
            self.fidelity,
            TileFidelity::FullDct { .. }
                | TileFidelity::SpectralBase { .. }
                | TileFidelity::HalfDct { .. }
                | TileFidelity::QuarterDct { .. }
        )
    }

    /// It keeps changing.
    #[inline]
    pub(super) const fn is_streaming(&self) -> bool {
        self.motion_streak >= MOTION_STREAK_THRESHOLD
    }

    /// It has kept changing for longer, and is lossy for that. A line of text that someone types in
    /// changes as often, but stays exact.
    #[inline]
    pub(super) const fn is_blurred_video(&self) -> bool {
        self.motion_streak >= 4 && self.is_dct()
    }

    /// The tile changed. `strong` is false if hardly anyone would see it, as with the glow next to
    /// a video: that does not make a still tile a moving one. It does keep a moving one moving, so
    /// that a dark scene does not turn a video into large exact tiles.
    pub(super) fn note_change(&mut self, now: Instant, is_keyframe: bool, strong: bool) {
        let weak = !strong && !self.is_dct() && self.motion_streak < MOTION_STREAK_THRESHOLD;
        let last = self.last_change.replace(now);
        let goes_on = last.is_some_and(|t| now.duration_since(t) <= MOTION_WINDOW);
        self.motion_streak = if is_keyframe {
            0
        } else if goes_on && !weak {
            self.motion_streak.saturating_add(1)
        } else {
            1
        };
    }

    /// The tile did not change.
    pub(super) fn note_rest(&mut self, now: Instant) {
        if self
            .last_change
            .is_some_and(|t| now.duration_since(t) > MOTION_WINDOW)
        {
            self.motion_streak = 0;
        }
    }
}

/// Per tile (row-major, `cols` x `rows`), whether any of the `rects` `(x, y, w, h)` touches it.
pub(crate) fn damaged_tile_mask(
    rects: &[(u32, u32, u32, u32)],
    width: u32,
    height: u32,
    cols: usize,
    rows: usize,
) -> Vec<bool> {
    let mut mask = vec![false; cols * rows];
    for &(x, y, w, h) in rects {
        if w == 0 || h == 0 || x >= width || y >= height {
            continue;
        }
        let x1 = x.saturating_add(w).min(width);
        let y1 = y.saturating_add(h).min(height);
        let (tx0, tx1) = ((x / TILE_SIZE) as usize, ((x1 - 1) / TILE_SIZE) as usize);
        let (ty0, ty1) = ((y / TILE_SIZE) as usize, ((y1 - 1) / TILE_SIZE) as usize);
        for ty in ty0..=ty1 {
            mask[ty * cols + tx0..=ty * cols + tx1].fill(true);
        }
    }
    mask
}

/// Remap per-tile tracking state across a resize that preserves `(0..old_w, 0..old_h)`.
/// Only tiles lying completely inside the previous bounds keep their prior tracking state;
/// edge/newly-exposed tiles reset to default so they are compared cleanly against `ref_bgra`.
pub(super) fn remap_tiles_preserve_overlap(
    old: &[TileTrack],
    old_w: u32,
    old_h: u32,
    new_w: u32,
    new_h: u32,
) -> Vec<TileTrack> {
    let old_cols = old_w.div_ceil(TILE_SIZE) as usize;
    let old_rows = old_h.div_ceil(TILE_SIZE) as usize;
    let new_cols = new_w.div_ceil(TILE_SIZE) as usize;
    let new_rows = new_h.div_ceil(TILE_SIZE) as usize;
    let mut out = vec![TileTrack::default(); new_cols * new_rows];
    if old.len() != old_cols * old_rows {
        return out;
    }
    for ty in 0..new_rows {
        let y0 = (ty as u32) * TILE_SIZE;
        let th = (new_h - y0).min(TILE_SIZE);
        if ty >= old_rows || y0 + th > old_h {
            continue;
        }
        for tx in 0..new_cols {
            let x0 = (tx as u32) * TILE_SIZE;
            let tw = (new_w - x0).min(TILE_SIZE);
            if tx < old_cols && x0 + tw <= old_w {
                out[ty * new_cols + tx] = old[ty * old_cols + tx];
            }
        }
    }
    out
}
