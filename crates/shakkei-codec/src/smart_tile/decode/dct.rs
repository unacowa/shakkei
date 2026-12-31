//! Tiles of transformed blocks: where they are predicted from, and their planes.

use anyhow::{bail, Context, Result};

use crate::smart_tile::color::{
    bgra_tile_to_alpha_half, bgra_tile_to_alpha_hpel, bgra_tile_to_alpha_quarter,
    bgra_tile_to_ycbcr420_half, bgra_tile_to_ycbcr420_hpel, bgra_tile_to_ycbcr420_quad_mvs,
    bgra_tile_to_ycbcr420_quarter, bgra_tile_to_ycbcr444_hpel, ycbcr420_cfl_to_bgra_tile,
    ycbcr420_half_to_bgra_tile, ycbcr420_quarter_to_bgra_tile, ycbcr420_to_bgra_tile,
    ycbcr444_to_bgra_tile,
};
use crate::smart_tile::decode::plane::decode_plane_ext;
use crate::smart_tile::decode::tile::{TileAt, TileMode, TileReader};
use crate::smart_tile::format::{
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MOVED_ABOVE, SUBTILE_MV_SENTINEL, TILE_SIZE,
};
use crate::smart_tile::history::KeptRows;
use crate::smart_tile::pixels::copy_tile_from_prev;
use crate::smart_tile::planes::{
    FullPlanes, FullPlanes444, Grid, HalfPlanes, Planes, QuarterPlanes,
};

/// The planes of one tile, and of what it is predicted from: too large for the stack of every
/// call.
#[derive(Default)]
pub(super) struct PlanePair<P> {
    pub(super) refs: P,
    pub(super) recon: P,
}

#[derive(Default)]
pub(super) struct DctDecodeScratch {
    pub(super) full: PlanePair<FullPlanes>,
    half: PlanePair<HalfPlanes>,
    quarter: PlanePair<QuarterPlanes>,
    full_444: Option<Box<PlanePair<FullPlanes444>>>,
}

/// The four motion vectors of a tile, in half pixels.
pub(super) type TileMvs = [(i8, i8); 4];

/// Which pixels a tile is predicted from.
#[derive(Clone, Copy)]
enum Prediction {
    /// Its own place in the frame that is being decoded.
    Here,
    /// This place in the previous frame, in half pixels.
    Prev(u32, u32),
    /// A place in the previous frame for each quarter of it.
    Quads(TileMvs),
}

struct DctTile<'a> {
    mode: TileMode,
    at: TileAt,
    /// Of no meaning in the intra modes.
    pred: Prediction,
    /// The frame before.
    prev: &'a [u8],
}

impl TileReader<'_> {
    /// Where the tile comes from if the whole frame moved.
    pub(super) fn frame_mv_source(&self, at: TileAt) -> Result<(u32, u32)> {
        let TileAt { x0, y0, tw, th, .. } = at;
        let (width, height) = self.packet.size;
        let (dx, dy) = self
            .packet
            .frame_mv
            .context("tile uses MV without FLAG_FRAME_MV")?;
        let sx = x0 as i32 - dx as i32;
        let sy = y0 as i32 - dy as i32;
        if sx < 0 || sy < 0 || (sx as u32) + tw > width || (sy as u32) + th > height {
            bail!("SmartTile MV ({dx}, {dy}) out of bounds at ({x0}, {y0})");
        }
        Ok((sx as u32, sy as u32))
    }

    /// Read which part of a tile is new, and move the rest of it with the frame. Returns the place
    /// and size of the new part.
    pub(super) fn partly_moved_tile(
        &mut self,
        at: TileAt,
        prev: &[u8],
        bgra: &mut [u8],
    ) -> Result<(u32, u32, u32, u32)> {
        let Some(part) = self.packet.raw[self.pos..].first_chunk::<4>() else {
            bail!("unexpected EOF reading the new part of a SmartTile");
        };
        self.pos += part.len();
        let [x, y, w, h] = part.map(u32::from);
        let TileAt { x0, y0, tw, th, .. } = at;
        let (right, bottom) = (x + w, y + h);
        if w == 0 || h == 0 || right > tw || bottom > th {
            bail!("invalid new part of a {tw}x{th} SmartTile: {w}x{h} at ({x}, {y})");
        }
        let around = [
            (0, 0, tw, y),
            (0, bottom, tw, th - bottom),
            (0, y, x, h),
            (right, y, tw - right, h),
        ];
        for (x, y, tw, th) in around {
            if tw == 0 || th == 0 {
                continue;
            }
            let (x0, y0) = (x0 + x, y0 + y);
            let rest = TileAt {
                x0,
                y0,
                tw,
                th,
                ..at
            };
            let (sx, sy) = self.frame_mv_source(rest)?;
            copy_tile_from_prev(prev, bgra, self.packet.size.0, sx, sy, x0, y0, tw, th);
        }
        Ok((x0 + x, y0 + y, w, h))
    }

    /// Decode a tile of rows that are all known: some moved with the frame, some stayed as they
    /// were in `prev`, and some are among those `kept`.
    pub(super) fn known_rows_tile(
        &mut self,
        at: TileAt,
        prev: &[u8],
        kept: Option<&KeptRows>,
        bgra: &mut [u8],
    ) -> Result<()> {
        let Some(&[first, last]) = self.packet.raw[self.pos..].first_chunk() else {
            bail!("unexpected EOF reading the known rows of a SmartTile");
        };
        self.pos += 2;
        let TileAt { x0, y0, tw, th, .. } = at;
        let (from, to) = (u32::from(first & !MOVED_ABOVE), u32::from(last));
        if from > to || to > th {
            bail!("invalid known rows of a {tw}x{th} SmartTile: {from} and {to}");
        }
        let width = self.packet.size.0;
        for (y, th, moved) in [
            (0, from, first & MOVED_ABOVE != 0),
            (to, th - to, first & MOVED_ABOVE == 0),
        ] {
            let y0 = y0 + y;
            let rows = TileAt { y0, th, ..at };
            if th == 0 {
                continue;
            }
            let (sx, sy) = if moved {
                self.frame_mv_source(rows)?
            } else {
                (x0, y0)
            };
            copy_tile_from_prev(prev, bgra, width, sx, sy, x0, y0, tw, th);
        }
        if from < to {
            let (kept, top) = kept
                .zip(self.packet.kept_row)
                .context("SmartTile of rows that were not kept")?;
            for y in y0 + from..y0 + to {
                let row = kept.row(top, y).context("SmartTile row out of bounds")?;
                let (x, len) = (x0 as usize * 4, tw as usize * 4);
                bgra[y as usize * width as usize * 4 + x..][..len]
                    .copy_from_slice(&row[x..][..len]);
            }
        }
        Ok(())
    }

    /// Read one motion vector for the whole tile.
    fn local_mv(&mut self, at: TileAt) -> Result<(Prediction, TileMvs)> {
        let TileAt { x0, y0, tw, th, .. } = at;
        let (width, height) = self.packet.size;
        let Some(&[dx, dy]) = self.packet.raw[self.pos..].first_chunk() else {
            bail!("unexpected EOF reading SmartTile local MV");
        };
        let (dx, dy) = (dx as i8, dy as i8);
        self.pos += 2;
        let sx = (x0 as i32) * 2 - i32::from(dx);
        let sy = (y0 as i32) * 2 - i32::from(dy);
        if sx < 0 || sy < 0 || ((sx as u32) >> 1) + tw > width || ((sy as u32) >> 1) + th > height {
            bail!("SmartTile local MV ({dx}, {dy}) out of bounds at ({x0}, {y0})");
        }
        Ok((Prediction::Prev(sx as u32, sy as u32), [(dx, dy); 4]))
    }

    /// Read a motion vector for each quarter of the tile.
    fn quad_mvs(&mut self, at: TileAt, has_alpha: bool) -> Result<TileMvs> {
        let (raw, (width, height)) = (self.packet.raw, self.packet.size);
        if at.tw != TILE_SIZE || at.th != TILE_SIZE || self.packet.chroma_444 || has_alpha {
            bail!("invalid 32x32 sub-tile MV on non-64x64/444/alpha tile");
        }
        if self.pos + 9 > raw.len() {
            bail!("unexpected EOF reading 32x32 sub-tile MVs");
        }
        self.pos += 1;
        let mut mvs = [(0i8, 0i8); 4];
        for (quad, mv) in mvs.iter_mut().enumerate() {
            let (dx, dy) = (raw[self.pos] as i8, raw[self.pos + 1] as i8);
            self.pos += 2;
            let sx = (at.x0 as i32 + (quad as i32 & 1) * 32) * 2 - i32::from(dx);
            let sy = (at.y0 as i32 + (quad as i32 >> 1) * 32) * 2 - i32::from(dy);
            if sx < 0 || sy < 0 {
                bail!("32x32 sub-tile MV out of bounds (negative)");
            }
            let right = ((sx as u32) >> 1) + 32 + ((sx as u32) & 1);
            let bottom = ((sy as u32) >> 1) + 32 + ((sy as u32) & 1);
            if right > width || bottom > height {
                bail!("32x32 sub-tile MV out of bounds");
            }
            *mv = (dx, dy);
        }
        Ok(mvs)
    }

    /// Read what a tile is predicted from, and its motion vectors if it has its own.
    fn prediction(&mut self, mode: TileMode, at: TileAt) -> Result<(Prediction, Option<TileMvs>)> {
        if mode.frame_mv {
            let (sx, sy) = self.frame_mv_source(at)?;
            return Ok((Prediction::Prev(sx * 2, sy * 2), None));
        }
        if !mode.local_mv {
            return Ok((Prediction::Here, None));
        }
        if !self.packet.has_prev {
            bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
        }
        let next = self.packet.raw.get(self.pos).map(|&b| b as i8);
        if mode.base == MODE_DCT_INTER && next == Some(SUBTILE_MV_SENTINEL) {
            let mvs = self.quad_mvs(at, mode.has_alpha)?;
            return Ok((Prediction::Quads(mvs), Some(mvs)));
        }
        let (prediction, mvs) = self.local_mv(at)?;
        Ok((prediction, Some(mvs)))
    }

    /// Read how much of the luma to add to each chroma plane.
    pub(super) fn chroma_from_luma(&mut self, what: &str) -> Result<(i8, i8)> {
        let Some(&[cb, cr]) = self.packet.raw[self.pos..].first_chunk() else {
            bail!("unexpected EOF reading {what} CfL weights");
        };
        self.pos += 2;
        Ok((cb as i8, cr as i8))
    }

    /// Decode a tile of any of the `MODE_DCT_*` modes, except for the masked and the spectral
    /// ones, into `bgra`. `prev` is the frame before. Returns the tile's own motion vectors.
    pub(super) fn dct_tile(
        &mut self,
        mode: TileMode,
        at: TileAt,
        prev: &[u8],
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<Option<TileMvs>> {
        let (pred, mvs) = self.prediction(mode, at)?;
        let tile = DctTile {
            mode,
            at,
            pred,
            prev,
        };
        match mode.base {
            MODE_DCT_INTRA | MODE_DCT_INTER if self.packet.chroma_444 => {
                self.full_tile_444(tile, bgra, sc)?;
            }
            MODE_DCT_INTRA | MODE_DCT_INTER => self.full_tile(tile, bgra, sc)?,
            MODE_DCT_SCC_INTRA | MODE_DCT_SCC_INTER => self.screen_tile(tile, bgra, sc)?,
            MODE_DCT_HALF_INTRA | MODE_DCT_HALF_INTER => self.half_tile(tile, bgra, sc)?,
            MODE_DCT_QUARTER_INTRA | MODE_DCT_QUARTER_INTER => self.quarter_tile(tile, bgra, sc)?,
            _ => unreachable!("not a DCT mode"),
        }
        Ok(mvs)
    }

    fn full_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let packet = self.packet;
        let width = packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        let PlanePair { refs, recon } = &mut sc.full;
        let quality = self.tile_quality()?;
        tile.load_420(width, bgra, refs);
        let (grid, quant) = (Grid::new(tw, th, 1), self.quant.tables(quality));
        decode_planes(
            packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            recon,
            true,
        )?;
        let alpha = tile.mode.has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr420_to_bgra_tile(y, cb, cr, alpha, bgra, width, x0, top, tw, th);
        Ok(())
    }

    /// With as much colour as brightness.
    fn full_tile_444(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let packet = self.packet;
        let width = packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        let PlanePair { refs, recon } = sc.full_444.get_or_insert_default().as_mut();
        let quality = self.tile_quality()?;
        if tile.mode.is_inter() {
            let (src, x, y) = tile.source(bgra);
            let (ry, rcb, rcr) = (&mut refs.y, &mut refs.cb, &mut refs.cr);
            bgra_tile_to_ycbcr444_hpel(src, width, x, y, tw, th, ry, rcb, rcr);
            if tile.mode.has_alpha {
                bgra_tile_to_alpha_hpel(src, width, x, y, tw, th, &mut refs.a);
            }
        }
        let (grid, quant) = (Grid::new_444(tw, th), self.quant.tables(quality));
        decode_planes(
            packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            recon,
            true,
        )?;
        let alpha = tile.mode.has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr444_to_bgra_tile(y, cb, cr, alpha, bgra, width, x0, top, tw, th);
        Ok(())
    }

    /// Text and other sharp edges: chroma is partly predicted from luma, and nothing smoothed.
    fn screen_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let packet = self.packet;
        let width = packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        let PlanePair { refs, recon } = &mut sc.full;
        let (acb, acr) = self.chroma_from_luma(if tile.mode.is_inter() {
            "MODE_DCT_SCC_INTER"
        } else {
            "MODE_DCT_SCC_INTRA"
        })?;
        tile.load_420(width, bgra, refs);
        let (grid, quant) = (Grid::new(tw, th, 1), packet.quant);
        decode_planes(
            packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            recon,
            false,
        )?;
        let alpha = tile.mode.has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr420_cfl_to_bgra_tile(y, cb, cr, alpha, acb, acr, bgra, width, x0, top, tw, th);
        Ok(())
    }

    fn half_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let packet = self.packet;
        let width = packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        let PlanePair { refs, recon } = &mut sc.half;
        if tile.mode.is_inter() {
            let (src, x, y) = tile.source(bgra);
            let (x, y) = (x >> 1, y >> 1);
            let (ry, rcb, rcr) = (&mut refs.y, &mut refs.cb, &mut refs.cr);
            bgra_tile_to_ycbcr420_half(src, width, x, y, tw, th, ry, rcb, rcr);
            if tile.mode.has_alpha {
                bgra_tile_to_alpha_half(src, width, x, y, tw, th, &mut refs.a);
            }
        }
        let (grid, quant) = (Grid::new(tw, th, 2), packet.quant);
        decode_planes(
            packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            recon,
            true,
        )?;
        let alpha = tile.mode.has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr420_half_to_bgra_tile(y, cb, cr, alpha, bgra, width, x0, top, tw, th);
        Ok(())
    }

    fn quarter_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let packet = self.packet;
        let width = packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        let PlanePair { refs, recon } = &mut sc.quarter;
        if tile.mode.is_inter() {
            let (src, x, y) = tile.source(bgra);
            let (x, y) = (x >> 1, y >> 1);
            let (ry, rcb, rcr) = (&mut refs.y, &mut refs.cb, &mut refs.cr);
            bgra_tile_to_ycbcr420_quarter(src, width, x, y, tw, th, ry, rcb, rcr);
            if tile.mode.has_alpha {
                bgra_tile_to_alpha_quarter(src, width, x, y, tw, th, &mut refs.a);
            }
        }
        let (grid, quant) = (Grid::new(tw, th, 4), packet.quant);
        decode_planes(
            packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            recon,
            true,
        )?;
        let alpha = tile.mode.has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr420_quarter_to_bgra_tile(y, cb, cr, alpha, bgra, width, x0, top, tw, th);
        Ok(())
    }
}

impl DctTile<'_> {
    /// The framebuffer to predict from, and the place in it in half pixels.
    fn source<'a>(&'a self, bgra: &'a [u8]) -> (&'a [u8], u32, u32) {
        match self.pred {
            Prediction::Here => (bgra, self.at.x0 * 2, self.at.top * 2),
            Prediction::Prev(x, y) => (self.prev, x, y),
            Prediction::Quads(_) => (self.prev, self.at.x0 * 2, self.at.y0 * 2),
        }
    }

    /// Fill the reference planes if the tile is predicted from any.
    fn load_420(&self, width: u32, bgra: &[u8], refs: &mut FullPlanes) {
        if !self.mode.is_inter() {
            return;
        }
        let TileAt { x0, y0, tw, th, .. } = self.at;
        let (src, sx, sy) = self.source(bgra);
        let (ry, rcb, rcr) = (&mut refs.y, &mut refs.cb, &mut refs.cr);
        if let Prediction::Quads(mvs) = self.pred {
            bgra_tile_to_ycbcr420_quad_mvs(src, width, x0, y0, mvs, ry, rcb, rcr);
        } else {
            bgra_tile_to_ycbcr420_hpel(src, width, sx, sy, tw, th, ry, rcb, rcr);
        }
        if self.mode.has_alpha {
            bgra_tile_to_alpha_hpel(src, width, sx, sy, tw, th, &mut refs.a);
        }
    }
}

/// Decode the planes of one tile, on top of `refs` in the inter modes.
fn decode_planes<const L: usize, const C: usize>(
    raw: &[u8],
    pos: &mut usize,
    mode: TileMode,
    grid: Grid,
    quant: (&[i32; 64], &[i32; 64]),
    refs: &Planes<L, C>,
    recon: &mut Planes<L, C>,
    loop_filter: bool,
) -> Result<()> {
    let planes = refs.all().into_iter().zip(recon.all_mut());
    for ((before, out), (blocks, quant)) in planes
        .zip(grid.planes(quant))
        .take(3 + usize::from(mode.has_alpha))
    {
        decode_plane_ext(
            raw,
            pos,
            mode.is_inter().then_some(before),
            out,
            blocks.dim,
            blocks.x,
            blocks.y,
            quant,
            loop_filter,
        )?;
    }
    Ok(())
}
