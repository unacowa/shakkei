//! When tiles are sent in less than full resolution.

use std::time::{Duration, Instant};

/// Window between consecutive non-scroll full-screen updates that counts as sustained video/motion
/// for the 2-frame Half-Res hysteresis latch.
const FULL_SCREEN_VIDEO_WINDOW: Duration = Duration::from_millis(500);

/// Whether that is so now. The conditions to start and to stop differ: going back and forth every
/// few frames looks worse than either.
#[derive(Default)]
pub(in crate::smart_tile) struct Scaling {
    /// Half the width and height.
    pub(in crate::smart_tile) half: bool,
    /// A quarter of them.
    pub(in crate::smart_tile) quarter: bool,
    /// Frames in a row that changed most of the window without scrolling it.
    pub(in crate::smart_tile) full_screen_streak: u8,
    /// The last of these.
    pub(in crate::smart_tile) last_full_screen: Option<Instant>,
}

/// What a new frame is like.
pub(super) struct FrameMotion {
    pub(super) size: (u32, u32),
    pub(super) quality: u8,
    /// Enough changed at once to be motion.
    pub(super) massive_motion: bool,
    /// Most of the window changed without scrolling.
    pub(super) full_screen_video: bool,
    pub(super) lossy_keyframe: bool,
    pub(super) resizing: bool,
}

impl Scaling {
    /// Start over with a keyframe.
    pub(super) fn reset(&mut self, lossy_keyframe: bool) {
        *self = Self {
            half: self.half && lossy_keyframe,
            quarter: self.quarter && lossy_keyframe,
            full_screen_streak: 0,
            last_full_screen: None,
        };
    }

    pub(super) fn update(&mut self, now: Instant, frame: &FrameMotion) {
        let &FrameMotion {
            size: (width, height),
            quality,
            lossy_keyframe,
            resizing,
            ..
        } = frame;
        if frame.full_screen_video {
            let goes_on = self
                .last_full_screen
                .is_some_and(|t| now.duration_since(t) <= FULL_SCREEN_VIDEO_WINDOW);
            self.full_screen_streak = if goes_on {
                self.full_screen_streak.saturating_add(1)
            } else {
                1
            };
            self.last_full_screen = Some(now);
        } else {
            self.full_screen_streak = 0;
        }

        let is_hidpi = width >= 1600 || height >= 1000;
        if !is_hidpi || !(frame.massive_motion || lossy_keyframe) {
            self.half = false;
            self.quarter = false;
            return;
        }
        // Half the resolution only for video that fills a congested window, for resizing, and
        // under moderate congestion. Scrolling and switching a tab or a page once stay sharp.
        let sustained = lossy_keyframe
            || (frame.full_screen_video && (resizing || self.full_screen_streak >= 2));
        if quality <= 56 || (sustained && quality <= 68) {
            self.half = true;
        } else if (quality >= 74 && !resizing && !lossy_keyframe) || (quality >= 68 && !sustained) {
            self.half = false;
        }
        // Six blocks for a tile, for a network that is hardly there.
        if quality <= 28 {
            self.quarter = true;
        } else if quality >= 40 {
            self.quarter = false;
        }
    }
}
