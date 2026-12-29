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
    SUBTILE_MV_SENTINEL, TILE_SIZE,
};

/// The planes of one tile, too large for the stack of every call.
pub(super) struct DctDecodeScratch {
    pub(super) ref_y: [i32; 64 * 64],
    pub(super) ref_cb: [i32; 32 * 32],
    pub(super) ref_cr: [i32; 32 * 32],
    pub(super) ref_a: [i32; 64 * 64],
    pub(super) recon_y: [i32; 64 * 64],
    pub(super) recon_cb: [i32; 32 * 32],
    pub(super) recon_cr: [i32; 32 * 32],
    pub(super) recon_a: [i32; 64 * 64],
    ref_hy: [i32; 32 * 32],
    ref_hcb: [i32; 16 * 16],
    ref_hcr: [i32; 16 * 16],
    ref_ha: [i32; 32 * 32],
    recon_hy: [i32; 32 * 32],
    recon_hcb: [i32; 16 * 16],
    recon_hcr: [i32; 16 * 16],
    recon_ha: [i32; 32 * 32],
    ref_qy: [i32; 16 * 16],
    ref_qcb: [i32; 8 * 8],
    ref_qcr: [i32; 8 * 8],
    ref_qa: [i32; 16 * 16],
    recon_qy: [i32; 16 * 16],
    recon_qcb: [i32; 8 * 8],
    recon_qcr: [i32; 8 * 8],
    recon_qa: [i32; 16 * 16],
    ref_cb444: [i32; 64 * 64],
    ref_cr444: [i32; 64 * 64],
    recon_cb444: [i32; 64 * 64],
    recon_cr444: [i32; 64 * 64],
}

impl Default for DctDecodeScratch {
    fn default() -> Self {
        Self {
            ref_y: [0; 64 * 64],
            ref_cb: [0; 32 * 32],
            ref_cr: [0; 32 * 32],
            ref_a: [0; 64 * 64],
            recon_y: [0; 64 * 64],
            recon_cb: [0; 32 * 32],
            recon_cr: [0; 32 * 32],
            recon_a: [0; 64 * 64],
            ref_hy: [0; 32 * 32],
            ref_hcb: [0; 16 * 16],
            ref_hcr: [0; 16 * 16],
            ref_ha: [0; 32 * 32],
            recon_hy: [0; 32 * 32],
            recon_hcb: [0; 16 * 16],
            recon_hcr: [0; 16 * 16],
            recon_ha: [0; 32 * 32],
            ref_qy: [0; 16 * 16],
            ref_qcb: [0; 8 * 8],
            ref_qcr: [0; 8 * 8],
            ref_qa: [0; 16 * 16],
            recon_qy: [0; 16 * 16],
            recon_qcb: [0; 8 * 8],
            recon_qcr: [0; 8 * 8],
            recon_qa: [0; 16 * 16],
            ref_cb444: [0; 64 * 64],
            ref_cr444: [0; 64 * 64],
            recon_cb444: [0; 64 * 64],
            recon_cr444: [0; 64 * 64],
        }
    }
}

/// The four motion vectors of a tile, in half pixels.
pub(super) type TileMvs = [(i8, i8); 4];

/// The 8x8 blocks of a tile's planes at 1/`scale` of its size.
#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub(super) luma: Blocks,
    pub(super) chroma: Blocks,
}

#[derive(Clone, Copy)]
pub(super) struct Blocks {
    /// The width of the buffer that holds the plane.
    pub(super) dim: usize,
    pub(super) x: usize,
    pub(super) y: usize,
}

impl Grid {
    pub(super) fn new(at: TileAt, scale: usize) -> Self {
        let w = (at.tw as usize).div_ceil(scale);
        let h = (at.th as usize).div_ceil(scale);
        Self {
            luma: Blocks {
                dim: 64 / scale,
                x: w.div_ceil(8),
                y: h.div_ceil(8),
            },
            chroma: Blocks {
                dim: 32 / scale,
                x: w.div_ceil(2).div_ceil(8),
                y: h.div_ceil(2).div_ceil(8),
            },
        }
    }
}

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

/// Y, Cb, Cr and alpha.
type Planes<'a> = [&'a [i32]; 4];
type PlanesMut<'a> = [&'a mut [i32]; 4];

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
        let quality = self.tile_quality()?;
        tile.load_420(self.packet.size.0, bgra, sc);
        let refs: Planes = [&sc.ref_y, &sc.ref_cb, &sc.ref_cr, &sc.ref_a];
        let out: PlanesMut = [
            &mut sc.recon_y,
            &mut sc.recon_cb,
            &mut sc.recon_cr,
            &mut sc.recon_a,
        ];
        let grid = Grid::new(tile.at, 1);
        let quant = self.quant.tables(quality);
        decode_planes(
            self.packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            out,
            true,
        )?;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        ycbcr420_to_bgra_tile(
            &sc.recon_y,
            &sc.recon_cb,
            &sc.recon_cr,
            tile.mode.has_alpha.then_some(&sc.recon_a),
            bgra,
            self.packet.size.0,
            x0,
            top,
            tw,
            th,
        );
        Ok(())
    }

    /// With as much colour as brightness.
    fn full_tile_444(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let width = self.packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        let quality = self.tile_quality()?;
        if tile.mode.is_inter() {
            let (src, sx, sy) = tile.source(bgra);
            let (ry, rcb, rcr) = (&mut sc.ref_y, &mut sc.ref_cb444, &mut sc.ref_cr444);
            bgra_tile_to_ycbcr444_hpel(src, width, sx, sy, tw, th, ry, rcb, rcr);
            if tile.mode.has_alpha {
                bgra_tile_to_alpha_hpel(src, width, sx, sy, tw, th, &mut sc.ref_a);
            }
        }
        let refs: Planes = [&sc.ref_y, &sc.ref_cb444, &sc.ref_cr444, &sc.ref_a];
        let out: PlanesMut = [
            &mut sc.recon_y,
            &mut sc.recon_cb444,
            &mut sc.recon_cr444,
            &mut sc.recon_a,
        ];
        let luma = Grid::new(tile.at, 1).luma;
        let grid = Grid { luma, chroma: luma };
        let quant = self.quant.tables(quality);
        decode_planes(
            self.packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            out,
            true,
        )?;
        ycbcr444_to_bgra_tile(
            &sc.recon_y,
            &sc.recon_cb444,
            &sc.recon_cr444,
            tile.mode.has_alpha.then_some(&sc.recon_a),
            bgra,
            width,
            x0,
            top,
            tw,
            th,
        );
        Ok(())
    }

    /// Text and other sharp edges: chroma is partly predicted from luma, and nothing smoothed.
    fn screen_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let (alpha_cb, alpha_cr) = self.chroma_from_luma(if tile.mode.is_inter() {
            "MODE_DCT_SCC_INTER"
        } else {
            "MODE_DCT_SCC_INTRA"
        })?;
        tile.load_420(self.packet.size.0, bgra, sc);
        let refs: Planes = [&sc.ref_y, &sc.ref_cb, &sc.ref_cr, &sc.ref_a];
        let out: PlanesMut = [
            &mut sc.recon_y,
            &mut sc.recon_cb,
            &mut sc.recon_cr,
            &mut sc.recon_a,
        ];
        let grid = Grid::new(tile.at, 1);
        let quant = self.packet.quant;
        decode_planes(
            self.packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            out,
            false,
        )?;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        ycbcr420_cfl_to_bgra_tile(
            &sc.recon_y,
            &sc.recon_cb,
            &sc.recon_cr,
            tile.mode.has_alpha.then_some(&sc.recon_a),
            alpha_cb,
            alpha_cr,
            bgra,
            self.packet.size.0,
            x0,
            top,
            tw,
            th,
        );
        Ok(())
    }

    fn half_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let width = self.packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        if tile.mode.is_inter() {
            let (src, sx, sy) = tile.source(bgra);
            let (sx, sy) = (sx >> 1, sy >> 1);
            let (ry, rcb, rcr) = (&mut sc.ref_hy, &mut sc.ref_hcb, &mut sc.ref_hcr);
            bgra_tile_to_ycbcr420_half(src, width, sx, sy, tw, th, ry, rcb, rcr);
            if tile.mode.has_alpha {
                bgra_tile_to_alpha_half(src, width, sx, sy, tw, th, &mut sc.ref_ha);
            }
        }
        let refs: Planes = [&sc.ref_hy, &sc.ref_hcb, &sc.ref_hcr, &sc.ref_ha];
        let out: PlanesMut = [
            &mut sc.recon_hy,
            &mut sc.recon_hcb,
            &mut sc.recon_hcr,
            &mut sc.recon_ha,
        ];
        let grid = Grid::new(tile.at, 2);
        let quant = self.packet.quant;
        decode_planes(
            self.packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            out,
            true,
        )?;
        ycbcr420_half_to_bgra_tile(
            &sc.recon_hy,
            &sc.recon_hcb,
            &sc.recon_hcr,
            tile.mode.has_alpha.then_some(&sc.recon_ha),
            bgra,
            width,
            x0,
            top,
            tw,
            th,
        );
        Ok(())
    }

    fn quarter_tile(
        &mut self,
        tile: DctTile,
        bgra: &mut [u8],
        sc: &mut DctDecodeScratch,
    ) -> Result<()> {
        let width = self.packet.size.0;
        let TileAt {
            x0, top, tw, th, ..
        } = tile.at;
        if tile.mode.is_inter() {
            let (src, sx, sy) = tile.source(bgra);
            let (sx, sy) = (sx >> 1, sy >> 1);
            let (ry, rcb, rcr) = (&mut sc.ref_qy, &mut sc.ref_qcb, &mut sc.ref_qcr);
            bgra_tile_to_ycbcr420_quarter(src, width, sx, sy, tw, th, ry, rcb, rcr);
            if tile.mode.has_alpha {
                bgra_tile_to_alpha_quarter(src, width, sx, sy, tw, th, &mut sc.ref_qa);
            }
        }
        let refs: Planes = [&sc.ref_qy, &sc.ref_qcb, &sc.ref_qcr, &sc.ref_qa];
        let out: PlanesMut = [
            &mut sc.recon_qy,
            &mut sc.recon_qcb,
            &mut sc.recon_qcr,
            &mut sc.recon_qa,
        ];
        let grid = Grid::new(tile.at, 4);
        let quant = self.packet.quant;
        decode_planes(
            self.packet.raw,
            &mut self.pos,
            tile.mode,
            grid,
            quant,
            refs,
            out,
            true,
        )?;
        ycbcr420_quarter_to_bgra_tile(
            &sc.recon_qy,
            &sc.recon_qcb,
            &sc.recon_qcr,
            tile.mode.has_alpha.then_some(&sc.recon_qa),
            bgra,
            width,
            x0,
            top,
            tw,
            th,
        );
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
    fn load_420(&self, width: u32, bgra: &[u8], sc: &mut DctDecodeScratch) {
        if !self.mode.is_inter() {
            return;
        }
        let TileAt { x0, y0, tw, th, .. } = self.at;
        let (src, sx, sy) = self.source(bgra);
        let (ry, rcb, rcr) = (&mut sc.ref_y, &mut sc.ref_cb, &mut sc.ref_cr);
        if let Prediction::Quads(mvs) = self.pred {
            bgra_tile_to_ycbcr420_quad_mvs(src, width, x0, y0, mvs, ry, rcb, rcr);
        } else {
            bgra_tile_to_ycbcr420_hpel(src, width, sx, sy, tw, th, ry, rcb, rcr);
        }
        if self.mode.has_alpha {
            bgra_tile_to_alpha_hpel(src, width, sx, sy, tw, th, &mut sc.ref_a);
        }
    }
}

/// Decode the planes of one tile, on top of `refs` in the inter modes.
#[allow(clippy::too_many_arguments)]
fn decode_planes(
    raw: &[u8],
    pos: &mut usize,
    mode: TileMode,
    grid: Grid,
    (luma_q, chroma_q): (&[i32; 64], &[i32; 64]),
    refs: Planes,
    out: PlanesMut,
    loop_filter: bool,
) -> Result<()> {
    let layout = [
        (grid.luma, luma_q),
        (grid.chroma, chroma_q),
        (grid.chroma, chroma_q),
        (grid.luma, luma_q),
    ];
    let planes = refs.into_iter().zip(out).zip(layout);
    for ((reference, out), (blocks, quant)) in planes.take(3 + usize::from(mode.has_alpha)) {
        decode_plane_ext(
            raw,
            pos,
            mode.is_inter().then_some(reference),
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
