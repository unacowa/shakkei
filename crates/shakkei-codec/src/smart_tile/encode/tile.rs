//! Coding tiles on the CPU: deciding how to code each of them.

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::encode::choose::{compute_dirty_16x16_mask, tile_has_strong_motion};
use crate::smart_tile::encode::dct::{write_subblock_masked_dct_inter_tile, TileScratch};
use crate::smart_tile::encode::intrabc::IntraBcHashTable;
use crate::smart_tile::encode::motion::{
    search_local_mv_2d, tile_bgra_sad, tile_equals_shifted, tile_near_matches_shifted,
};
use crate::smart_tile::encode::screen::{
    classify_cpu_tile, write_scc_or_lossless_tile, write_solid_tile, CPU_SCAN_OPAQUE, CPU_SCAN_SCC,
    CPU_SCAN_SOLID,
};
use crate::smart_tile::encode::spectral::EncoderSpectralTile;
use crate::smart_tile::encode::track::{TileFidelity, TileTrack, MOTION_STREAK_THRESHOLD};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, MODE_FLAG_LOCAL_MV, MODE_FLAG_MV, MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::pixels::{copy_tile_from_prev, fill_bgra_tile_u32};
use crate::smart_tile::{apply_test_overrides, snapshot_test_overrides};

/// How the tiles of a frame may be coded; the same for all of them.
#[derive(Clone, Copy)]
pub(in crate::smart_tile) struct TilePolicy<'a> {
    pub(in crate::smart_tile) is_keyframe: bool,
    pub(in crate::smart_tile) lossy_keyframe: bool,
    /// The window is being resized.
    pub(in crate::smart_tile) resizing: bool,
    pub(in crate::smart_tile) quality: u8,
    /// The quantisers of `quality` for luma and chroma.
    pub(in crate::smart_tile) quant: (&'a [i32; 64], &'a [i32; 64]),
    /// So much changed that tiles may be lossy the first time they do.
    pub(in crate::smart_tile) allow_single_frame_lossy: bool,
    /// Likewise for less than full resolution.
    pub(in crate::smart_tile) allow_single_frame_scaled: bool,
    pub(in crate::smart_tile) prefer_half_res: bool,
    pub(in crate::smart_tile) prefer_quarter_res: bool,
    /// Low frequencies first, the rest in a later packet.
    pub(in crate::smart_tile) allow_spectral: bool,
    /// Tiles may have a quality of their own.
    pub(in crate::smart_tile) allow_aq: bool,
    /// Transforms larger than 8x8, for tiles without a prediction and for those with one.
    pub(in crate::smart_tile) allow_var_tx: bool,
    pub(in crate::smart_tile) allow_inter_var_tx: bool,
    pub(in crate::smart_tile) allow_chroma_444: bool,
    /// How far the whole frame moved.
    pub(in crate::smart_tile) frame_mv: Option<(i16, i16)>,
    /// How many tiles changed in the whole frame.
    pub(in crate::smart_tile) num_changed: usize,
}

impl<'a> TilePolicy<'a> {
    /// So few tiles are hardly a video, and even the lowest quality would save nothing.
    pub(super) const FEW_TILES: usize = 8;

    /// Whether text that does not scroll stays exact however often it changes, as when someone
    /// types. A lossy tile shifts the colours around what changed, and is often larger: flat
    /// content with sharp edges is what exact tiles are good at, and a DCT is not.
    pub(super) fn keeps_text_exact(&self) -> bool {
        /// More would fill a slow link, which only the quality of lossy tiles adapts to.
        const MAX_TILES: usize = 64;
        self.frame_mv.is_none()
            && !self.lossy_keyframe
            && !self.resizing
            && (self.num_changed <= Self::FEW_TILES
                || (self.num_changed <= MAX_TILES && self.quality > 28))
    }

    /// With nothing special allowed.
    #[cfg(all(test, feature = "gpu-encoder"))]
    pub(in crate::smart_tile) fn new(quality: u8, quant: (&'a [i32; 64], &'a [i32; 64])) -> Self {
        Self {
            is_keyframe: false,
            lossy_keyframe: false,
            resizing: false,
            quality,
            quant,
            allow_single_frame_lossy: false,
            allow_single_frame_scaled: false,
            prefer_half_res: false,
            prefer_quarter_res: false,
            allow_spectral: false,
            allow_aq: false,
            allow_var_tx: false,
            allow_inter_var_tx: false,
            allow_chroma_444: false,
            frame_mv: None,
            num_changed: usize::MAX,
        }
    }
}

/// The rows of tiles that one thread encodes. All but `prev_ref` hold just these rows.
pub(in crate::smart_tile) struct TileBand<'a> {
    /// What the client has; kept up to date.
    pub(in crate::smart_tile) reference: &'a mut [u8],
    /// The whole reference as it was before this frame.
    pub(in crate::smart_tile) prev_ref: Option<&'a [u8]>,
    /// The frame before this one, if it is known.
    pub(in crate::smart_tile) prev_src: Option<&'a [u8]>,
    pub(in crate::smart_tile) cur: &'a [u8],
    pub(in crate::smart_tile) tiles: &'a mut [TileTrack],
    /// The size of the whole frame.
    pub(in crate::smart_tile) size: (u32, u32),
    /// The first row of pixels and the first tile of the band.
    pub(in crate::smart_tile) y_offset: u32,
    pub(in crate::smart_tile) tidx_offset: usize,
}

impl<'a> TileBand<'a> {
    /// A whole frame cut into bands of `rows` rows of tiles, the last of them maybe less.
    pub(super) fn split(self, rows: usize) -> Vec<Self> {
        let width = self.size.0;
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let num_tiles = rows * cols;
        let num_bytes = rows * TILE_SIZE as usize * width as usize * 4;
        let prev_src = |i: usize| self.prev_src.and_then(|p| p.chunks(num_bytes).nth(i));
        self.reference
            .chunks_mut(num_bytes)
            .zip(self.cur.chunks(num_bytes))
            .zip(self.tiles.chunks_mut(num_tiles))
            .enumerate()
            .map(|(i, ((reference, cur), tiles))| Self {
                reference,
                prev_ref: self.prev_ref,
                prev_src: prev_src(i),
                cur,
                tiles,
                size: self.size,
                y_offset: (i * rows) as u32 * TILE_SIZE,
                tidx_offset: i * num_tiles,
            })
            .collect()
    }

    /// The same band, lent out.
    #[cfg(feature = "gpu-encoder")]
    pub(super) fn reborrow(&mut self) -> TileBand<'_> {
        TileBand {
            reference: self.reference,
            tiles: self.tiles,
            ..*self
        }
    }

    pub(super) fn place(&self, (tx, _, x0, y0, tw, th, tidx): DirtyTile) -> TileAt {
        TileAt {
            tx,
            x0,
            y0,
            top: y0 - self.y_offset,
            tw,
            th,
            tidx,
            local: tidx - self.tidx_offset,
        }
    }

    /// The 16x16 blocks to send of a tile that only partly changed, as at the border of a video:
    /// what is next to it stays exact.
    pub(super) fn partly_changed(&self, at: TileAt) -> Option<u16> {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let track = &self.tiles[at.local];
        let blocks = tw.div_ceil(16) * th.div_ceil(16);
        let all = u16::MAX >> (16 - blocks);
        let before = match self.prev_src {
            Some(prev_src) if track.is_lossy() => prev_src,
            _ => &*self.reference,
        };
        let mask = compute_dirty_16x16_mask(before, self.cur, self.size.0, x0, top, top, tw, th);
        if mask == 0 || mask == all {
            return None;
        }
        let was_scaled = matches!(
            track.fidelity,
            TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
        );
        Some(if was_scaled { all } else { mask })
    }
}

/// Where the pixels of a tile were before the frame moved by `(dx, dy)`, unless that is outside.
pub(super) fn moved_from(
    (dx, dy): (i16, i16),
    (width, height): (u32, u32),
    (x0, y0, tw, th): (u32, u32, u32, u32),
) -> Option<(u32, u32)> {
    let sx = u32::try_from(x0 as i32 - i32::from(dx)).ok()?;
    let sy = u32::try_from(y0 as i32 - i32::from(dy)).ok()?;
    (sx + tw <= width && sy + th <= height).then_some((sx, sy))
}

/// What encoding tiles adds to the packet, and what the encoder has to remember of them.
#[derive(Default)]
pub(in crate::smart_tile) struct TileOutput {
    pub(in crate::smart_tile) bytes: Vec<u8>,
    pub(in crate::smart_tile) used_lossy: bool,
    pub(in crate::smart_tile) used_local_mv: bool,
    pub(in crate::smart_tile) row_cache: RowColorCache,
    /// Tiles whose high frequencies are still to be sent.
    pub(in crate::smart_tile) spectral: Vec<(usize, EncoderSpectralTile)>,
    /// The places of the tiles that belong into the tile cache.
    pub(in crate::smart_tile) cached: Vec<(u32, u32)>,
}

impl TileOutput {
    /// Write the place of the next tile.
    pub(super) fn begin_tile(&mut self, tx: usize, ty: usize) {
        self.row_cache.advance_tile(tx as u32, ty as u32);
        self.bytes.extend_from_slice(&(tx as u16).to_le_bytes());
        self.bytes.extend_from_slice(&(ty as u16).to_le_bytes());
    }

    /// Add the tiles that follow.
    pub(super) fn append(&mut self, next: Self) {
        if !next.bytes.is_empty() {
            self.row_cache = next.row_cache;
        }
        self.bytes.extend_from_slice(&next.bytes);
        self.used_lossy |= next.used_lossy;
        self.used_local_mv |= next.used_local_mv;
        self.spectral.extend(next.spectral);
        self.cached.extend(next.cached);
    }
}

/// `(tx, ty, x0, y0, tw, th, tidx)` of a tile that changed.
pub(in crate::smart_tile) type DirtyTile = (usize, usize, u32, u32, u32, u32, usize);

/// The place of a tile.
#[derive(Clone, Copy)]
pub(super) struct TileAt {
    pub(super) tx: usize,
    pub(super) x0: u32,
    pub(super) y0: u32,
    /// `y0` within the band.
    pub(super) top: u32,
    pub(super) tw: u32,
    pub(super) th: u32,
    pub(super) tidx: usize,
    /// `tidx` within the band.
    pub(super) local: usize,
}

impl TileAt {
    pub(super) fn is_full(&self) -> bool {
        self.tw == TILE_SIZE && self.th == TILE_SIZE
    }
}

/// Pixels that a tile can be predicted from.
#[derive(Clone, Copy)]
pub(super) struct Predictor {
    /// From the previous reference; else from the tile's own place in the band.
    pub(super) from_prev: bool,
    /// In half pixels.
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) mv_flag: u8,
    pub(super) local_mv: Option<(i8, i8)>,
}

/// Encode the tiles `items` of a whole frame, on several threads if there are many. Each has rows
/// of tiles of its own, so they share nothing.
pub(super) fn encode_tiles(
    policy: &TilePolicy<'_>,
    frame: TileBand<'_>,
    items: &[DirtyTile],
    out: &mut TileOutput,
) {
    let encode_band = |band: TileBand<'_>, items: &[DirtyTile], out: &mut TileOutput| {
        let mut intrabc = Box::new(IntraBcHashTable::new());
        let mut scratch = Box::default();
        encode_tile_batch(policy, band, items, Some(&mut intrabc), &mut scratch, out);
    };
    let rows = frame.size.1.div_ceil(TILE_SIZE) as usize;
    let threads = if items.len() >= 48 && rows >= 4 {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
    } else {
        1
    };
    if threads == 1 {
        encode_band(frame, items, out);
        return;
    }
    let rows = rows.div_ceil(threads);
    let test_overrides = snapshot_test_overrides();
    std::thread::scope(|s| {
        let jobs: Vec<_> = frame
            .split(rows)
            .into_iter()
            .zip(split_rows(items, |item| item.1, rows))
            .map(|(band, items)| {
                s.spawn(move || {
                    apply_test_overrides(test_overrides);
                    let mut out = TileOutput {
                        bytes: Vec::with_capacity(items.len() * 512),
                        ..TileOutput::default()
                    };
                    encode_band(band, items, &mut out);
                    out
                })
            })
            .collect();
        for job in jobs {
            out.append(job.join().expect("SmartTile worker panicked"));
        }
    });
}

/// `items`, ordered by the row of tiles that `row` tells, cut into those of every `rows` rows.
pub(super) fn split_rows<T>(
    mut items: &[T],
    row: impl Fn(&T) -> usize,
    rows: usize,
) -> impl Iterator<Item = &[T]> {
    (1..).map(move |band| {
        let (these, rest) = items.split_at(items.partition_point(|t| row(t) < band * rows));
        items = rest;
        these
    })
}

/// Encode the tiles `items` of `band`, in order.
pub(super) fn encode_tile_batch(
    policy: &TilePolicy<'_>,
    band: TileBand<'_>,
    items: &[DirtyTile],
    intrabc: Option<&mut IntraBcHashTable>,
    scratch: &mut TileScratch,
    out: &mut TileOutput,
) {
    let mut coder = TileCoder {
        policy,
        band,
        batch_len: items.len(),
        intrabc,
        out,
        scratch,
        last_local_mv: (0, 0),
    };
    for &item in items {
        coder.encode_tile(item);
    }
}

pub(super) struct TileCoder<'a> {
    pub(super) policy: &'a TilePolicy<'a>,
    pub(super) band: TileBand<'a>,
    batch_len: usize,
    intrabc: Option<&'a mut IntraBcHashTable>,
    pub(super) out: &'a mut TileOutput,
    pub(super) scratch: &'a mut TileScratch,
    /// The motion found last, where the search for the next one starts.
    last_local_mv: (i8, i8),
}

impl TileCoder<'_> {
    fn encode_tile(&mut self, item: DirtyTile) {
        let (tx, ty, x0, y0, tw, th, _) = item;
        let at = self.band.place(item);
        self.out.begin_tile(tx, ty);

        let mv_src = self.band.prev_ref.and(self.policy.frame_mv);
        let mv_src = mv_src.and_then(|mv| moved_from(mv, self.band.size, (x0, y0, tw, th)));
        if let Some(src) = mv_src {
            if self.skip_moved_tile(at, src) {
                return;
            }
        }
        let p = self.policy;
        let (width, _) = self.band.size;
        let (scan, solid_px) = classify_cpu_tile(self.band.cur, width, x0, at.top, tw, th);
        let is_opaque = (scan & CPU_SCAN_OPAQUE) != 0;
        if (scan & CPU_SCAN_SOLID) != 0 {
            let out = &mut *self.out;
            write_solid_tile(solid_px, is_opaque, &mut out.row_cache, &mut out.bytes);
            fill_bgra_tile_u32(self.band.reference, width, x0, at.top, tw, th, solid_px);
            self.track(at).fidelity = TileFidelity::Lossless;
            return;
        }
        let is_scc = (scan & CPU_SCAN_SCC) != 0
            && (p.frame_mv.is_some()
                || p.num_changed <= TilePolicy::FEW_TILES
                || !self.is_among(at, TileTrack::is_blurred_video));
        if !self.wants_lossy(at, is_scc) {
            self.lossless_tile(at, is_scc, is_opaque);
            return;
        }

        self.out.used_lossy = true;
        let has_alpha = !is_opaque;
        if !p.is_keyframe {
            if let Some(mask) = self.band.partly_changed(at) {
                if self.masked_tile(at, is_scc, has_alpha, mask) {
                    return;
                }
            }
        }
        let pred = self.find_predictor(at, mv_src);
        let scaled_ok = p.lossy_keyframe
            || p.resizing
            || p.allow_single_frame_scaled
            || self.is_among(at, TileTrack::is_streaming);
        let fidelity = if p.prefer_quarter_res && scaled_ok {
            self.quarter_tile(at, pred, has_alpha);
            TileFidelity::QuarterDct { scc: is_scc }
        } else if p.prefer_half_res && !is_scc && scaled_ok {
            self.half_tile(at, pred, has_alpha);
            TileFidelity::HalfDct { scc: is_scc }
        } else if p.allow_chroma_444 && !is_scc {
            self.full_tile_444(at, pred, has_alpha);
            TileFidelity::FullDct {
                q: p.quality,
                scc: false,
            }
        } else {
            self.full_tile(at, pred, is_scc, has_alpha)
        };
        self.track(at).fidelity = fidelity;
    }

    fn track(&mut self, at: TileAt) -> &mut TileTrack {
        &mut self.band.tiles[at.local]
    }

    /// Write a tile that only moved with the frame, exactly or up to the smoothing of its text,
    /// which gets exact when idle. Returns `false` if there is more to it.
    fn skip_moved_tile(&mut self, at: TileAt, (sx, sy): (u32, u32)) -> bool {
        let TileAt {
            x0,
            y0,
            top,
            tw,
            th,
            ..
        } = at;
        let (width, cur) = (self.band.size.0, self.band.cur);
        let Some(prev) = self.band.prev_ref else {
            return false;
        };
        let fidelity = if tile_equals_shifted(prev, cur, width, sx, sy, x0, top, tw, th) {
            TileFidelity::Lossless
        } else if !self.policy.is_keyframe
            && tile_near_matches_shifted(prev, cur, width, sx, sy, x0, y0, top, tw, th)
        {
            self.out.used_lossy = true;
            TileFidelity::TextRamp
        } else {
            return false;
        };
        self.out.bytes.push(MODE_MV_SKIP);
        copy_tile_from_prev(prev, self.band.reference, width, sx, sy, x0, top, tw, th);
        self.track(at).fidelity = fidelity;
        true
    }

    /// Whether the tile keeps changing and at least two next to it are `video`.
    fn is_among(&self, at: TileAt, video: impl Fn(&TileTrack) -> bool) -> bool {
        let cols = self.band.size.0.div_ceil(TILE_SIZE) as usize;
        let tiles = &*self.band.tiles;
        let (i, moving) = (at.local, |i: usize| video(&tiles[i]));
        let left = at.tx > 0 && i > 0 && moving(i - 1);
        let right = at.tx + 1 < cols && i + 1 < tiles.len() && moving(i + 1);
        let above = i >= cols && moving(i - cols);
        let below = i + cols < tiles.len() && moving(i + cols);
        tiles[i].is_streaming()
            && [left, right, above, below]
                .into_iter()
                .filter(|&n| n)
                .count()
                >= 2
    }

    fn wants_lossy(&self, at: TileAt, is_scc: bool) -> bool {
        let p = self.policy;
        let track = &self.band.tiles[at.local];
        let scrolling = p.frame_mv.is_some();
        let streaming = track.motion_streak >= MOTION_STREAK_THRESHOLD;
        let sharp = is_scc
            && (p.keeps_text_exact()
                || (!p.lossy_keyframe
                    && !p.resizing
                    && p.quality > 28
                    && (self.batch_len <= 64 || scrolling)
                    && (!streaming || scrolling)));
        if sharp {
            return false;
        }
        if p.is_keyframe {
            return p.lossy_keyframe;
        }
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let (reference, cur) = (&*self.band.reference, self.band.cur);
        streaming
            || (p.allow_single_frame_lossy
                && (track.is_dct()
                    || tile_has_strong_motion(reference, cur, self.band.size.0, x0, top, tw, th)))
    }

    fn masked_tile(&mut self, at: TileAt, is_scc: bool, has_alpha: bool, mask: u16) -> bool {
        let streaming = self.track(at).motion_streak >= MOTION_STREAK_THRESHOLD;
        let written = write_subblock_masked_dct_inter_tile(
            self.band.reference,
            self.band.cur,
            self.band.size.0,
            (at.x0, at.top, at.tw, at.th),
            (streaming, has_alpha),
            mask,
            self.policy.quant,
            &mut self.scratch.full,
            &mut self.out.bytes,
        );
        if written {
            self.track(at).fidelity = TileFidelity::FullDct {
                q: self.policy.quality,
                scc: is_scc,
            };
        }
        written
    }

    /// The pixels most like the tile: where the frame moved it from, if it moved, else what a
    /// search around its place finds in the frame before.
    fn find_predictor(&mut self, at: TileAt, mv_src: Option<(u32, u32)>) -> Predictor {
        let TileAt {
            x0,
            y0,
            top,
            tw,
            th,
            ..
        } = at;
        let here = Predictor {
            from_prev: false,
            x: x0 * 2,
            y: top * 2,
            mv_flag: 0,
            local_mv: None,
        };
        let Some(prev) = self.band.prev_ref else {
            return here;
        };
        let (cur, (width, height)) = (self.band.cur, self.band.size);
        if let Some((sx, sy)) = mv_src {
            let moved = tile_bgra_sad(prev, cur, width, sx, sy, x0, top, tw, th);
            let still = tile_bgra_sad(self.band.reference, cur, width, x0, top, x0, top, tw, th);
            if moved >= still {
                return here;
            }
            return Predictor {
                from_prev: true,
                x: sx * 2,
                y: sy * 2,
                mv_flag: MODE_FLAG_MV,
                local_mv: None,
            };
        }
        let near = self.last_local_mv;
        let Some((dx, dy, x, y)) =
            search_local_mv_2d(prev, cur, width, height, x0, y0, top, tw, th, near)
        else {
            return here;
        };
        self.last_local_mv = (dx, dy);
        Predictor {
            from_prev: true,
            x,
            y,
            mv_flag: MODE_FLAG_LOCAL_MV,
            local_mv: Some((dx, dy)),
        }
    }

    fn lossless_tile(&mut self, at: TileAt, is_scc: bool, is_opaque: bool) {
        let p = self.policy;
        let allow_ramp = is_scc && is_opaque && !p.resizing && p.quality > 28;
        let y_offset = self.band.y_offset;
        let intrabc = self.intrabc.as_deref_mut().map(|t| (t, y_offset));
        let out = &mut *self.out;
        let mode_pos = out.bytes.len();
        let ramp = write_scc_or_lossless_tile(
            self.band.reference,
            self.band.cur,
            self.band.size.0,
            at.x0,
            at.top,
            at.tw,
            at.th,
            is_opaque,
            is_scc,
            p.is_keyframe,
            allow_ramp,
            &mut out.row_cache,
            intrabc,
            &mut out.bytes,
        );
        if at.is_full() && is_cacheable_lossless_mode(out.bytes[mode_pos]) {
            out.cached.push((at.x0, at.y0));
        }
        out.used_lossy |= ramp;
        self.track(at).fidelity = if ramp {
            TileFidelity::TextRamp
        } else {
            TileFidelity::Lossless
        };
    }
}
