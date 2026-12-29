//! The picture to show: the reference with its video tiles smoothed.

use std::sync::Arc;

use crate::smart_tile::decode::dct::TileMvs;
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::format::TILE_SIZE;
use crate::smart_tile::postfilter::cdef::apply_cdef_video_tiles;
use crate::smart_tile::postfilter::chroma::smooth_scaled_chroma_video_tiles;
use crate::smart_tile::postfilter::has_adjacent_video_seams;
use crate::smart_tile::postfilter::obmc::apply_obmc_video_seams;
use crate::smart_tile::postfilter::seams::deblock_cross_tile_video_seams;

/// Which filters a frame needs.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Filters {
    quality: u8,
    obmc: bool,
    chroma: bool,
    seams: bool,
    cdef: bool,
}

impl Filters {
    pub(super) fn any(self) -> bool {
        self.obmc || self.chroma || self.seams || self.cdef
    }
}

impl SmartTileDecoder {
    /// The filters for the frame as it is now. `any_mvs` tells whether tiles of the last packet
    /// moved by themselves.
    pub(super) fn filters(&self, quality: u8, any_mvs: bool) -> Filters {
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let rows = self.height.div_ceil(TILE_SIZE) as usize;
        let scales = &self.tile_video_scale;
        let any_video = scales.iter().any(|&s| s > 0);
        let quality = if self.last_video_quality > 0 {
            self.last_video_quality
        } else {
            quality
        };
        Filters {
            quality,
            obmc: any_video && quality <= 72 && any_mvs,
            chroma: scales.iter().any(|&s| s >= 2),
            seams: has_adjacent_video_seams(scales, cols, rows),
            cdef: any_video && quality <= 68,
        }
    }

    /// Take note of the filters of the picture to be shown, and add to `damage` the tiles that
    /// look different by them alone.
    pub(super) fn show_with(
        &mut self,
        filters: Option<Filters>,
        damage: &mut Vec<(i32, i32, i32, i32)>,
    ) {
        let before = std::mem::replace(&mut self.shown_with, filters);
        // The motion that `obmc` blends by is that of one packet.
        let blends = |f: Option<Filters>| f.is_some_and(|f| f.obmc);
        if before == filters && !blends(filters) {
            return;
        }
        let videos = (0..self.tile_video_scale.len()).filter(|&i| self.tile_video_scale[i] > 0);
        damage.extend(videos.map(|i| self.rect_around(i, 4)));
    }

    /// A framebuffer of `display_bgra_ring` that is not on screen, if there is one.
    pub(super) fn unused_display_slot(&mut self) -> usize {
        let ring = &mut self.display_bgra_ring;
        let idx = (0..ring.len())
            .map(|off| (self.display_ring_idx + off) % ring.len())
            .find(|&i| Arc::strong_count(&ring[i]) == 1)
            .unwrap_or(self.display_ring_idx);
        self.display_ring_idx = (idx + 1) % ring.len();
        let slot = &mut ring[idx];
        if slot.len() != self.bgra.len() || Arc::get_mut(slot).is_none() {
            *slot = Arc::new(vec![0; self.bgra.len()]);
        }
        idx
    }

    /// Smooth the copy of the frame in `slot`. The frame itself, which the next ones build on,
    /// stays as it is.
    pub(super) fn apply_filters(&mut self, filters: Filters, slot: usize, mvs: &[TileMvs]) {
        let (w, h) = (self.width as usize, self.height as usize);
        let cols = self.width.div_ceil(TILE_SIZE) as usize;
        let rows = self.height.div_ceil(TILE_SIZE) as usize;
        let scales = &self.tile_video_scale;
        let shown = Arc::get_mut(&mut self.display_bgra_ring[slot]).expect("made unique");
        if filters.obmc {
            apply_obmc_video_seams(shown, &self.prev_bgra, w, h, cols, rows, scales, mvs);
        }
        if filters.chroma {
            smooth_scaled_chroma_video_tiles(shown, &self.bgra, w, h, cols, rows, scales);
        }
        if filters.seams {
            deblock_cross_tile_video_seams(shown, w, h, cols, rows, scales, filters.quality);
        }
        // Takes the noise of the transform away along edges.
        if filters.cdef {
            apply_cdef_video_tiles(shown, w, h, cols, rows, scales, filters.quality);
        }
    }
}
