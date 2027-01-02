//! Framebuffers to write the next frame into while the UI still shows the last one.

use std::sync::Arc;

use crate::smart_tile::format::TILE_SIZE;
use crate::smart_tile::pixels::{mark_stale, sync_stale_tiles};

/// `(x, y, w, h)`, inside the frame.
pub(super) type Rect = (i32, i32, i32, i32);

/// A framebuffer that was the reference once, or a copy of it.
#[derive(Default)]
struct OldFrame {
    pixels: Arc<Vec<u8>>,
    /// The tiles that may differ from the reference; empty when nothing is known.
    stale: Vec<bool>,
}

#[derive(Default)]
pub(super) struct OldFrames {
    /// The reference before the last change of framebuffers.
    prev: OldFrame,
    /// The latest is the last one. The UI may still be showing some.
    spare: Vec<OldFrame>,
    /// Filtered copies of the reference, for display only. Enough of them that one is free while
    /// the UI holds the picture before.
    shown: [OldFrame; 3],
    next_shown: usize,
}

impl OldFrames {
    pub(super) fn prev(&self) -> &[u8] {
        &self.prev.pixels
    }

    fn all(&mut self) -> impl Iterator<Item = &mut OldFrame> {
        let others = self.shown.iter_mut().chain([&mut self.prev]);
        self.spare.iter_mut().chain(others)
    }

    /// A filtered copy that is not on screen, if there is one, or a new one of `len` bytes.
    pub(super) fn unused_shown(&mut self, len: usize) -> usize {
        let count = self.shown.len();
        let idx = (0..count)
            .map(|off| (self.next_shown + off) % count)
            .find(|&i| Arc::strong_count(&self.shown[i].pixels) == 1)
            .unwrap_or(self.next_shown);
        self.next_shown = (idx + 1) % count;
        let slot = &mut self.shown[idx];
        if slot.pixels.len() != len || Arc::get_mut(&mut slot.pixels).is_none() {
            *slot = OldFrame {
                pixels: Arc::new(vec![0; len]),
                stale: Vec::new(),
            };
        }
        idx
    }

    pub(super) fn shown(&self, slot: usize) -> Arc<Vec<u8>> {
        Arc::clone(&self.shown[slot].pixels)
    }

    /// The frame before, the copy in `slot` to write to, and its tiles that may differ from the
    /// reference.
    pub(super) fn prev_and_shown(&mut self, slot: usize) -> (&[u8], &mut Vec<u8>, &mut Vec<bool>) {
        let OldFrame { pixels, stale } = &mut self.shown[slot];
        let pixels = Arc::get_mut(pixels).expect("made unique");
        (&self.prev.pixels, pixels, stale)
    }

    /// Take note of a tile that changed in the reference.
    pub(super) fn tile_changed(&mut self, tidx: usize) {
        self.all().for_each(|f| mark_stale(&mut f.stale, tidx));
    }

    /// Take note of the tiles that `rects` touch.
    pub(super) fn changed(&mut self, cols: usize, rects: &[Rect]) {
        let tile = TILE_SIZE as usize;
        for &(x, y, w, h) in rects {
            let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
            for ty in y / tile..(y + h).div_ceil(tile) {
                for tx in x / tile..(x + w).div_ceil(tile).min(cols) {
                    self.tile_changed(ty * cols + tx);
                }
            }
        }
    }

    /// Any tile of the reference may have changed, or its size.
    pub(super) fn all_changed(&mut self) {
        self.all().for_each(|f| f.stale.clear());
    }

    /// Make `frame` the previous one, and replace it with a framebuffer of `tiles` tiles that
    /// nobody else uses. Returns which of them differ.
    pub(super) fn swap(&mut self, frame: &mut Arc<Vec<u8>>, tiles: usize) -> Vec<bool> {
        self.spare.push(std::mem::take(&mut self.prev));
        self.spare.retain(|f| f.pixels.len() == frame.len());
        let mut spares = self.spare.iter_mut();
        let unused = spares.rposition(|f| Arc::get_mut(&mut f.pixels).is_some());
        let mut next = match unused {
            Some(i) => self.spare.remove(i),
            None => OldFrame {
                pixels: Arc::new(vec![0; frame.len()]),
                stale: Vec::new(),
            },
        };
        // One on screen and one waiting to be, at most.
        let excess = self.spare.len().saturating_sub(2);
        self.spare.drain(..excess);
        self.prev = OldFrame {
            pixels: std::mem::replace(frame, next.pixels),
            stale: vec![false; tiles],
        };
        if next.stale.len() != tiles {
            next.stale = vec![true; tiles];
        }
        next.stale
    }

    /// Like [`Self::swap`], with the contents of `frame` in the new one too, except for the
    /// tiles that are to be `overwritten`.
    pub(super) fn swap_and_copy(
        &mut self,
        frame: &mut Arc<Vec<u8>>,
        (width, height): (u32, u32),
        overwritten: impl Fn(usize) -> bool,
    ) {
        let tiles = width.div_ceil(TILE_SIZE) * height.div_ceil(TILE_SIZE);
        let mut stale = self.swap(frame, tiles as usize);
        for (tidx, stale) in stale.iter_mut().enumerate() {
            *stale &= !overwritten(tidx);
        }
        let next = Arc::get_mut(frame).expect("nobody else uses it");
        sync_stale_tiles(next, &self.prev.pixels, &mut stale, width, height);
        #[cfg(test)]
        assert!(
            (0..tiles as usize).any(overwritten) || *next == *self.prev.pixels,
            "a decoded tile was not marked stale"
        );
    }

    /// Make sure that `frame` can be written to.
    pub(super) fn unshare(
        &mut self,
        frame: &mut Arc<Vec<u8>>,
        size: (u32, u32),
        overwritten: impl Fn(usize) -> bool,
    ) {
        if Arc::get_mut(frame).is_none() {
            self.swap_and_copy(frame, size, overwritten);
        }
    }
}
