//! What frames in ordinary memory and frames in video memory have in common.

use std::time::Instant;

use crate::smart_tile::encode::scaling::FrameMotion;
use crate::smart_tile::encode::tile::DirtyTile;
use crate::smart_tile::encode::track::{
    MOTION_STREAK_THRESHOLD, RESIZE_CONGESTED_QUALITY, RESIZE_LOSSY_WINDOW,
};
use crate::smart_tile::encode::SmartTileEncoder;
use crate::smart_tile::format::{
    FLAG_CHROMA_444, FLAG_FRAME_MV, FLAG_HISTORY, FLAG_KEYFRAME, FLAG_RESIZE_OVERLAP, FLAG_TILE_AQ,
    PACKET_VERSION, TILE_SIZE,
};
use crate::smart_tile::history::HistoryHeader;

/// How a frame follows the one before it.
#[derive(Clone, Copy)]
pub(super) struct FrameStart {
    /// Between 20 and 95.
    pub(super) quality: u8,
    pub(super) is_keyframe: bool,
    pub(super) lossy_keyframe: bool,
    /// A keyframe that only has what differs where the old and the new size overlap.
    pub(super) preserve_overlap: bool,
}

/// What the tiles that changed say about a frame.
#[derive(Clone, Copy)]
pub(super) struct FrameKind {
    pub(super) quality: u8,
    /// So much changed that it is a scroll, a video, or a new page.
    pub(super) massive_motion: bool,
    /// Hardly any of it has been changing for long.
    pub(super) is_burst: bool,
    /// Some of it has.
    pub(super) has_video: bool,
    /// Most of the window changed without scrolling.
    pub(super) full_screen_video: bool,
}

/// The fields of the packet's header that differ between frames.
#[derive(Clone, Copy)]
pub(super) struct PacketHeader {
    pub(super) start: FrameStart,
    pub(super) quality: u8,
    pub(super) allow_aq: bool,
    pub(super) allow_chroma_444: bool,
    pub(super) frame_mv: Option<(i16, i16)>,
    pub(super) history: Option<HistoryHeader>,
    pub(super) num_tiles: usize,
}

/// The tile `(tx, ty)` of a frame.
pub(super) fn tile_at((width, height): (u32, u32), tx: usize, ty: usize) -> DirtyTile {
    let (x0, y0) = (tx as u32 * TILE_SIZE, ty as u32 * TILE_SIZE);
    let tw = (width - x0).min(TILE_SIZE);
    let th = (height - y0).min(TILE_SIZE);
    let tidx = ty * width.div_ceil(TILE_SIZE) as usize + tx;
    (tx, ty, x0, y0, tw, th, tidx)
}

/// All tiles of a frame, row by row.
pub(in crate::smart_tile) fn all_tiles(size: (u32, u32)) -> impl Iterator<Item = DirtyTile> {
    let cols = size.0.div_ceil(TILE_SIZE) as usize;
    let rows = size.1.div_ceil(TILE_SIZE) as usize;
    (0..rows).flat_map(move |ty| (0..cols).map(move |tx| tile_at(size, tx, ty)))
}

impl SmartTileEncoder {
    /// Note the size of a new frame. Returns whether it is a new one, and whether a keyframe for it
    /// is to be lossy: during a drag, or on a slow network.
    pub(super) fn note_size(
        &mut self,
        now: Instant,
        (width, height): (u32, u32),
        quality: u8,
    ) -> (bool, bool) {
        let is_first = self.width == 0 || self.height == 0;
        if is_first || (width, height) == (self.width, self.height) {
            return (false, false);
        }
        let last = self.last_resize.replace(now);
        let again = last.is_some_and(|t| now.duration_since(t) <= RESIZE_LOSSY_WINDOW);
        let lossy = self.resizing || again || quality <= RESIZE_CONGESTED_QUALITY;
        (true, lossy)
    }

    /// Count the frames without a scroll that could have had one.
    pub(super) fn note_scroll(&mut self, could_scroll: bool, scrolled: bool) {
        self.no_scroll_streak = match self.no_scroll_streak {
            _ if scrolled || !could_scroll => 0,
            10.. => 3,
            n => n + 1,
        };
    }

    /// Judge a frame by the tiles that `changed`, and choose its resolution.
    pub(super) fn judge_frame(
        &mut self,
        now: Instant,
        start: FrameStart,
        scrolled: bool,
        changed: impl ExactSizeIterator<Item = usize>,
    ) -> FrameKind {
        let (num_tiles, num_changed) = (self.tiles.len(), changed.len());
        let is_update = !start.is_keyframe;
        let streaming = |i: &usize| self.tiles[*i].motion_streak >= MOTION_STREAK_THRESHOLD;
        let num_streaming = if is_update {
            changed.filter(streaming).count()
        } else {
            0
        };
        let massive_motion = is_update && num_changed >= (num_tiles / 12).clamp(12, 48);
        let is_burst = num_streaming < 16;
        // A burst after a pause must not starve the sound, and it gets exact soon. A video must not
        // be held at this quality: it would never leave half the resolution.
        let quality = if massive_motion && num_changed >= 120 && is_burst {
            start.quality.min(64)
        } else {
            start.quality
        };
        let full_screen_video = is_update && !scrolled && num_changed * 2 >= num_tiles;
        self.scaling.update(
            now,
            &FrameMotion {
                size: (self.width, self.height),
                quality,
                massive_motion,
                full_screen_video,
                lossy_keyframe: start.lossy_keyframe,
                resizing: self.resizing,
            },
        );
        FrameKind {
            quality,
            massive_motion,
            is_burst,
            has_video: num_streaming > 0,
            full_screen_video,
        }
    }

    /// Start `scratch_packet` over with a header.
    pub(super) fn write_header(&mut self, header: &PacketHeader) {
        let mut flags = 0;
        for (set, flag) in [
            (header.start.is_keyframe, FLAG_KEYFRAME),
            (header.start.preserve_overlap, FLAG_RESIZE_OVERLAP),
            (header.frame_mv.is_some(), FLAG_FRAME_MV),
            (header.history.is_some(), FLAG_HISTORY),
            (header.allow_aq, FLAG_TILE_AQ),
            (header.allow_chroma_444, FLAG_CHROMA_444),
        ] {
            if set {
                flags |= flag;
            }
        }
        let packet = &mut self.scratch_packet;
        packet.clear();
        // The last byte counts rectangles to copy, which are not used any more.
        packet.extend([PACKET_VERSION, flags, header.quality, 0]);
        if let Some((dx, dy)) = header.frame_mv {
            packet.extend_from_slice(&dx.to_le_bytes());
            packet.extend_from_slice(&dy.to_le_bytes());
        }
        if let Some(history) = header.history {
            packet.extend(history.to_bytes());
        }
        packet.extend_from_slice(&(header.num_tiles as u32).to_le_bytes());
    }
}
