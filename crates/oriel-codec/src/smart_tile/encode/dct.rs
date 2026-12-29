//! Coding tiles as transformed blocks.

use crate::smart_tile::color::{
    bgra_tile_to_alpha, bgra_tile_to_alpha_half, bgra_tile_to_alpha_hpel,
    bgra_tile_to_alpha_quarter, bgra_tile_to_ycbcr420, bgra_tile_to_ycbcr420_half,
    bgra_tile_to_ycbcr420_hpel, bgra_tile_to_ycbcr420_quad_mvs, bgra_tile_to_ycbcr420_quarter,
    bgra_tile_to_ycbcr444_hpel, ycbcr420_cfl_to_bgra_tile, ycbcr420_half_to_bgra_tile,
    ycbcr420_quarter_to_bgra_tile, ycbcr420_to_bgra_tile, ycbcr420_to_bgra_tile_masked,
    ycbcr444_to_bgra_tile,
};
use crate::smart_tile::encode::choose::{
    classify_luma_tx_64, compute_tile_aq_delta_q, fit_cfl_alphas_cpu, old_content_would_show,
    should_use_inter_tile, should_use_inter_tile_half, should_use_inter_tile_quarter,
    try_select_planar_intra_pred,
};
use crate::smart_tile::encode::motion::try_find_quad_mvs_32x32;
use crate::smart_tile::encode::plane::{
    encode_and_reconstruct_plane_adst, encode_and_reconstruct_plane_ext,
    encode_and_reconstruct_plane_masked, encode_and_reconstruct_plane_rect,
    encode_and_reconstruct_plane_tx16, encode_plane_packed,
};
use crate::smart_tile::encode::screen::tile_is_opaque;
use crate::smart_tile::encode::spectral::{
    emit_and_reconstruct_spectral_hf_tile, encode_intra_plane_spectral_pass1,
    encode_plane_packed_spectral_base, packed_blocks_have_hf, EncoderSpectralTile,
};
use crate::smart_tile::encode::tile::{Predictor, TileAt, TileBand, TileCoder, TileOutput};
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::format::{
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_ALPHA, MODE_FLAG_LOCAL_MV, MODE_FLAG_SPECTRAL_BASE, MODE_FLAG_SUBBLOCK_MASK,
    PLANE_MODE_TX16, PLANE_MODE_TX16X8, PLANE_MODE_TX8X16, SUBTILE_MV_SENTINEL,
};
use crate::smart_tile::planes::{
    FullPlanes, FullPlanes444, Grid, HalfPlanes, Planes, QuarterPlanes,
};
use crate::smart_tile::predict::fill_planar_pred_64;
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};

/// The planes of a tile, of what it is predicted from, and of what the client gets to see.
#[derive(Default)]
pub(super) struct PlaneSets<P> {
    cur: P,
    pred: P,
    recon: P,
}

/// Buffers for the planes of one tile, to be used again for the next.
#[derive(Default)]
pub(super) struct TileScratch {
    pub(super) full: PlaneSets<FullPlanes>,
    half: PlaneSets<HalfPlanes>,
    quarter: PlaneSets<QuarterPlanes>,
    full_444: Option<Box<PlaneSets<FullPlanes444>>>,
}

/// The quantisers for luma and for chroma.
type Quant<'a> = (&'a [i32; 64], &'a [i32; 64]);

/// Encodes a partial video-border tile using `MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK`,
/// updating `ref_bgra` only inside active `16x16` quadrants so adjacent static UI stays bit-exact.
/// Returns `false`, with nothing written, if what was there before would show through. In a video
/// (`streaming`) that is gone with the next frame, and the interface beside it matters more.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_subblock_masked_dct_inter_tile(
    ref_bgra: &mut [u8],
    cur_bgra: &[u8],
    fb_w: u32,
    (x0, y0, tw, th): (u32, u32, u32, u32),
    (streaming, has_alpha): (bool, bool),
    dirty_mask: u16,
    quant: Quant,
    PlaneSets { cur, pred, recon }: &mut PlaneSets<FullPlanes>,
    out: &mut Vec<u8>,
) -> bool {
    for (planes, bgra) in [(&mut *cur, cur_bgra), (&mut *pred, &*ref_bgra)] {
        let (y, cb, cr) = (&mut planes.y, &mut planes.cb, &mut planes.cr);
        bgra_tile_to_ycbcr420(bgra, fb_w, x0, y0, tw, th, y, cb, cr);
        if has_alpha {
            bgra_tile_to_alpha(bgra, fb_w, x0, y0, tw, th, &mut planes.a);
        }
    }
    let sb_cols = (tw as usize).div_ceil(16);
    let is_sent = |bx: usize, by: usize| {
        bx / 2 < sb_cols
            && dirty_mask
                .checked_shr((by / 2 * sb_cols + bx / 2) as u32)
                .is_some_and(|m| m & 1 != 0)
    };
    if !streaming && old_content_would_show::<64>(&cur.y, &pred.y, is_sent) {
        return false;
    }
    let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
    out.push(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK | alpha_flag);
    out.extend_from_slice(&dirty_mask.to_le_bytes());
    let grid = Grid::new(tw, th, 1);
    let layout = grid
        .planes(quant)
        .into_iter()
        .zip([false, true, true, false]);
    let planes = cur.all().into_iter().zip(pred.all()).zip(recon.all_mut());
    for (((cur, pred), recon), ((blocks, quant), is_chroma)) in
        planes.zip(layout).take(3 + usize::from(has_alpha))
    {
        encode_and_reconstruct_plane_masked(
            cur, pred, recon, blocks.dim, blocks.x, blocks.y, sb_cols, is_chroma, dirty_mask,
            quant, out,
        );
    }
    let alpha = has_alpha.then_some(&recon.a);
    let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
    ycbcr420_to_bgra_tile_masked(y, cb, cr, alpha, ref_bgra, fb_w, x0, y0, tw, th, dirty_mask);
    true
}

/// Send a tile that is on the client with something lacking again, or what it lacks if that is known
/// (`late`): `reference` gets what the client shows then. Returns how good that is.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_sharpened_tile(
    late: Option<EncoderSpectralTile>,
    is_scc: bool,
    allow_aq: bool,
    quality: u8,
    quant: Quant,
    reference: &mut [u8],
    cur: &[u8],
    fb_w: u32,
    (x0, y0, tw, th): (u32, u32, u32, u32),
    out: &mut Vec<u8>,
) -> TileFidelity {
    if let Some(late) = late {
        emit_and_reconstruct_spectral_hf_tile(&late, tw, th, reference, fb_w, x0, y0, out);
        return TileFidelity::FullDct {
            q: late.quality.max(74),
            scc: late.is_scc,
        };
    }
    let has_alpha = !tile_is_opaque(cur, fb_w, x0, y0, tw, th);
    let mut sets = PlaneSets::<FullPlanes>::default();
    for (planes, bgra) in [(&mut sets.cur, cur), (&mut sets.pred, &*reference)] {
        let (y, cb, cr) = (&mut planes.y, &mut planes.cb, &mut planes.cr);
        bgra_tile_to_ycbcr420(bgra, fb_w, x0, y0, tw, th, y, cb, cr);
        if has_alpha {
            bgra_tile_to_alpha(bgra, fb_w, x0, y0, tw, th, &mut planes.a);
        }
    }
    let PlaneSets {
        cur: tile,
        pred,
        recon,
    } = &mut sets;
    let is_inter = should_use_inter_tile(&tile.y, &pred.y);
    let mode = match (is_scc, is_inter) {
        (true, true) => MODE_DCT_SCC_INTER,
        (true, false) => MODE_DCT_SCC_INTRA,
        (false, true) => MODE_DCT_INTER,
        (false, false) => MODE_DCT_INTRA,
    };
    out.push(mode | if has_alpha { MODE_FLAG_ALPHA } else { 0 });
    let after_mode = out.len();
    if is_scc {
        // Known only once the planes are coded.
        out.extend([0, 0]);
    } else if allow_aq {
        out.push(0);
    }
    let (grid, pred) = (Grid::new(tw, th, 1), is_inter.then_some(&*pred));
    code_planes(
        0..plane_count(has_alpha),
        grid,
        quant,
        tile,
        pred,
        recon,
        !is_scc,
        out,
    );
    let alpha = has_alpha.then_some(&recon.a);
    let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
    if is_scc {
        let (acb, acr) = fit_cfl_alphas_cpu(cur, fb_w, x0, y0, tw, th, y, cb, cr);
        out[after_mode..after_mode + 2].copy_from_slice(&[acb as u8, acr as u8]);
        ycbcr420_cfl_to_bgra_tile(y, cb, cr, alpha, acb, acr, reference, fb_w, x0, y0, tw, th);
    } else {
        ycbcr420_to_bgra_tile(y, cb, cr, alpha, reference, fb_w, x0, y0, tw, th);
    }
    TileFidelity::FullDct {
        q: quality,
        scc: is_scc,
    }
}

/// Code the planes `range` of Y, Cb, Cr and alpha, on top of `pred` if there is one.
#[allow(clippy::too_many_arguments)]
fn code_planes<const L: usize, const C: usize>(
    range: std::ops::Range<usize>,
    grid: Grid,
    quant: Quant,
    cur: &Planes<L, C>,
    pred: Option<&Planes<L, C>>,
    recon: &mut Planes<L, C>,
    loop_filter: bool,
    out: &mut Vec<u8>,
) {
    let (cur, pred) = (cur.all(), pred.map(Planes::all));
    let (recon, layout) = (recon.all_mut(), grid.planes(quant));
    for i in range {
        let (blocks, quant) = layout[i];
        encode_and_reconstruct_plane_ext(
            cur[i],
            pred.map(|p| p[i]),
            recon[i],
            blocks.dim,
            blocks.x,
            blocks.y,
            quant,
            loop_filter,
            out,
        );
    }
}

/// How many planes a tile has.
fn plane_count(has_alpha: bool) -> usize {
    3 + usize::from(has_alpha)
}

/// The quality of one tile.
struct TileQuant {
    /// Sent with the tile if tiles have a quality of their own.
    delta: Option<i8>,
    quality: u8,
    /// If they are not those of the packet.
    tables: Option<([i32; 64], [i32; 64])>,
}

impl TileQuant {
    fn new(quality: u8, delta: Option<i8>) -> Self {
        let delta_q = delta.unwrap_or(0);
        if delta_q == 0 {
            return Self {
                delta,
                quality,
                tables: None,
            };
        }
        let quality = (i32::from(quality) + i32::from(delta_q)).clamp(20, 95) as u8;
        let luma = build_quant_table(&BASE_LUMA_QUANT, quality);
        let chroma = build_quant_table(&BASE_CHROMA_QUANT, quality);
        Self {
            delta,
            quality,
            tables: Some((luma, chroma)),
        }
    }

    fn tables<'a>(&'a self, packet: Quant<'a>) -> Quant<'a> {
        self.tables.as_ref().map_or(packet, |(l, c)| (l, c))
    }
}

/// Code the luma of a full tile in transforms larger than 8x8 if `choice`, one of `PLANE_MODE_*`,
/// is one. `corners` are those of `pred` if that is a gradient and not another picture.
#[allow(clippy::too_many_arguments)]
fn code_large_luma(
    choice: u8,
    quant: &TileQuant,
    luma_q: &[i32; 64],
    cur: &[i32],
    pred: Option<&[i32]>,
    corners: Option<[u8; 4]>,
    recon: &mut [i32],
    out: &mut Vec<u8>,
) -> bool {
    match choice {
        PLANE_MODE_TX16 if quant.delta.is_none_or(|d| d >= 4) => {
            encode_and_reconstruct_plane_tx16(cur, pred, recon, luma_q, corners, out);
        }
        PLANE_MODE_TX16X8 | PLANE_MODE_TX8X16 => {
            let wide = choice == PLANE_MODE_TX16X8;
            encode_and_reconstruct_plane_rect(cur, pred, recon, luma_q, corners, wide, out);
        }
        _ => return false,
    }
    true
}

/// Whether a tile fits a gradient in its top left quarter, but no longer in the opposite one.
fn drifts_from_gradient(cur: &[i32], gradient: &[i32]) -> bool {
    let mut top_left = 0u32;
    let mut bottom_right = 0u32;
    for y in (0..32usize).step_by(4) {
        for x in (0..32usize).step_by(4) {
            let i0 = y * 64 + x;
            let i1 = (y + 32) * 64 + (x + 32);
            top_left += (cur[i0] - gradient[i0]).unsigned_abs();
            bottom_right += (cur[i1] - gradient[i1]).unsigned_abs();
        }
    }
    bottom_right >= 256 && top_left * 2 < bottom_right
}

impl TileBand<'_> {
    /// The pixels that `pred` is a place in.
    fn pixels(&self, pred: Predictor) -> &[u8] {
        match self.prev_ref {
            Some(prev) if pred.from_prev => prev,
            _ => self.reference,
        }
    }

    /// A motion of its own for each quarter of the tile, if they are worth it.
    fn find_quad_mvs(&self, at: TileAt, pred: Predictor) -> Option<[(i8, i8); 4]> {
        let (width, height) = self.size;
        let near = pred.local_mv.unwrap_or((0, 0));
        try_find_quad_mvs_32x32(
            self.prev_ref?,
            self.cur,
            width,
            height,
            at.x0,
            at.y0,
            at.top,
            near,
        )
    }
}

impl TileOutput {
    /// Write the mode of a tile, and its motion if it has a prediction.
    fn write_mode(&mut self, (inter, intra): (u8, u8), pred: Option<Predictor>, has_alpha: bool) {
        let alpha_flag = if has_alpha { MODE_FLAG_ALPHA } else { 0 };
        let Some(pred) = pred else {
            self.bytes.push(intra | alpha_flag);
            return;
        };
        self.bytes.push(inter | alpha_flag | pred.mv_flag);
        if let Some((dx, dy)) = pred.local_mv {
            self.bytes.extend_from_slice(&[dx as u8, dy as u8]);
            self.used_local_mv = true;
        }
    }
}

impl TileCoder<'_> {
    /// Code a tile at 1/4 of its width and height.
    pub(super) fn quarter_tile(&mut self, at: TileAt, pred: Predictor, has_alpha: bool) {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let (width, p) = (self.band.size.0, self.policy);
        let sets = &mut self.scratch.quarter;
        let load = |to: &mut QuarterPlanes, bgra: &[u8], x: u32, y: u32| {
            bgra_tile_to_ycbcr420_quarter(
                bgra, width, x, y, tw, th, &mut to.y, &mut to.cb, &mut to.cr,
            );
            if has_alpha {
                bgra_tile_to_alpha_quarter(bgra, width, x, y, tw, th, &mut to.a);
            }
        };
        load(&mut sets.cur, self.band.cur, x0, top);
        let inter = !p.is_keyframe && {
            load(
                &mut sets.pred,
                self.band.pixels(pred),
                pred.x >> 1,
                pred.y >> 1,
            );
            should_use_inter_tile_quarter(&sets.cur.y, &sets.pred.y)
        };
        let modes = (MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA);
        self.out.write_mode(modes, inter.then_some(pred), has_alpha);
        code_planes(
            0..plane_count(has_alpha),
            Grid::new(tw, th, 4),
            p.quant,
            &sets.cur,
            inter.then_some(&sets.pred),
            &mut sets.recon,
            true,
            &mut self.out.bytes,
        );
        let recon = &sets.recon;
        let alpha = has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr420_quarter_to_bgra_tile(
            y,
            cb,
            cr,
            alpha,
            self.band.reference,
            width,
            x0,
            top,
            tw,
            th,
        );
    }

    /// Code a tile at 1/2 of its width and height.
    pub(super) fn half_tile(&mut self, at: TileAt, pred: Predictor, has_alpha: bool) {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let (width, p) = (self.band.size.0, self.policy);
        let sets = &mut self.scratch.half;
        let load = |to: &mut HalfPlanes, bgra: &[u8], x: u32, y: u32| {
            bgra_tile_to_ycbcr420_half(
                bgra, width, x, y, tw, th, &mut to.y, &mut to.cb, &mut to.cr,
            );
            if has_alpha {
                bgra_tile_to_alpha_half(bgra, width, x, y, tw, th, &mut to.a);
            }
        };
        load(&mut sets.cur, self.band.cur, x0, top);
        let inter = !p.is_keyframe && {
            load(
                &mut sets.pred,
                self.band.pixels(pred),
                pred.x >> 1,
                pred.y >> 1,
            );
            should_use_inter_tile_half(&sets.cur.y, &sets.pred.y)
        };
        let modes = (MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA);
        self.out.write_mode(modes, inter.then_some(pred), has_alpha);
        code_planes(
            0..plane_count(has_alpha),
            Grid::new(tw, th, 2),
            p.quant,
            &sets.cur,
            inter.then_some(&sets.pred),
            &mut sets.recon,
            true,
            &mut self.out.bytes,
        );
        let recon = &sets.recon;
        let alpha = has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr420_half_to_bgra_tile(
            y,
            cb,
            cr,
            alpha,
            self.band.reference,
            width,
            x0,
            top,
            tw,
            th,
        );
    }

    /// Code a tile with as much chroma as luma.
    pub(super) fn full_tile_444(&mut self, at: TileAt, pred: Predictor, has_alpha: bool) {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let (width, p) = (self.band.size.0, self.policy);
        let sets = self.scratch.full_444.get_or_insert_default().as_mut();
        let load = |to: &mut FullPlanes444, bgra: &[u8], x: u32, y: u32| {
            bgra_tile_to_ycbcr444_hpel(
                bgra, width, x, y, tw, th, &mut to.y, &mut to.cb, &mut to.cr,
            );
            if has_alpha {
                bgra_tile_to_alpha_hpel(bgra, width, x, y, tw, th, &mut to.a);
            }
        };
        load(&mut sets.cur, self.band.cur, x0 * 2, top * 2);
        let inter = !p.is_keyframe && {
            load(&mut sets.pred, self.band.pixels(pred), pred.x, pred.y);
            should_use_inter_tile(&sets.cur.y, &sets.pred.y)
        };
        let modes = (MODE_DCT_INTER, MODE_DCT_INTRA);
        self.out.write_mode(modes, inter.then_some(pred), has_alpha);
        code_planes(
            0..plane_count(has_alpha),
            Grid::new_444(tw, th),
            p.quant,
            &sets.cur,
            inter.then_some(&sets.pred),
            &mut sets.recon,
            true,
            &mut self.out.bytes,
        );
        let recon = &sets.recon;
        let alpha = has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        ycbcr444_to_bgra_tile(
            y,
            cb,
            cr,
            alpha,
            self.band.reference,
            width,
            x0,
            top,
            tw,
            th,
        );
    }

    /// Code a tile in full resolution. Returns how good that is.
    pub(super) fn full_tile(
        &mut self,
        at: TileAt,
        pred: Predictor,
        is_scc: bool,
        has_alpha: bool,
    ) -> TileFidelity {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let (width, p) = (self.band.size.0, self.policy);
        let PlaneSets {
            cur,
            pred: before,
            recon,
        } = &mut self.scratch.full;
        let (y, cb, cr) = (&mut cur.y, &mut cur.cb, &mut cur.cr);
        bgra_tile_to_ycbcr420(self.band.cur, width, x0, top, tw, th, y, cb, cr);
        if has_alpha {
            bgra_tile_to_alpha(self.band.cur, width, x0, top, tw, th, &mut cur.a);
        }
        let large_inter = p.allow_inter_var_tx && !is_scc && at.is_full();
        let mut quads = None;
        if !p.is_keyframe {
            let (y, cb, cr) = (&mut before.y, &mut before.cb, &mut before.cr);
            if large_inter && !has_alpha && p.frame_mv.is_none() {
                quads = self.band.find_quad_mvs(at, pred);
            }
            if let (Some(mvs), Some(prev)) = (quads, self.band.prev_ref) {
                bgra_tile_to_ycbcr420_quad_mvs(prev, width, x0, at.y0, mvs, y, cb, cr);
            } else {
                let bgra = self.band.pixels(pred);
                bgra_tile_to_ycbcr420_hpel(bgra, width, pred.x, pred.y, tw, th, y, cb, cr);
                if has_alpha {
                    let a = &mut before.a;
                    bgra_tile_to_alpha_hpel(bgra, width, pred.x, pred.y, tw, th, a);
                }
            }
        }
        let inter = !p.is_keyframe && should_use_inter_tile(&cur.y, &before.y);
        let has_delta = p.allow_aq && !is_scc;
        let delta = has_delta.then(|| compute_tile_aq_delta_q(&cur.y, p.quality));
        let quant = TileQuant::new(p.quality, delta);
        if !inter && p.allow_spectral && !has_alpha {
            return self.spectral_tile(at, is_scc, &quant);
        }

        let modes = if is_scc {
            (MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA)
        } else {
            (MODE_DCT_INTER, MODE_DCT_INTRA)
        };
        match quads {
            Some(mvs) if inter => {
                let bytes = &mut self.out.bytes;
                bytes.push(MODE_DCT_INTER | MODE_FLAG_LOCAL_MV);
                bytes.push(SUBTILE_MV_SENTINEL as u8);
                bytes.extend(mvs.iter().flat_map(|&(dx, dy)| [dx as u8, dy as u8]));
                self.out.used_local_mv = true;
            }
            _ => self.out.write_mode(modes, inter.then_some(pred), has_alpha),
        }
        let out = &mut self.out.bytes;
        out.extend(quant.delta.map(|d| d as u8));
        let weights_at = out.len();
        if is_scc {
            out.extend_from_slice(&[0, 0]);
        }

        let tables = quant.tables(p.quant);
        let grid = Grid::new(tw, th, 1);
        let before = inter.then_some(&*before);
        let large = if let Some(before) = before.filter(|_| large_inter) {
            let mut rest = [0i32; 64 * 64];
            for ((rest, cur), before) in rest.iter_mut().zip(&cur.y).zip(&before.y) {
                *rest = cur - before;
            }
            let (choice, before) = (classify_luma_tx_64(&rest), Some(&before.y[..]));
            code_large_luma(
                choice,
                &quant,
                tables.0,
                &cur.y,
                before,
                None,
                &mut recon.y,
                out,
            )
        } else if !inter && p.allow_var_tx && !is_scc && at.is_full() {
            code_large_intra_luma(&quant, tables.0, &cur.y, &mut recon.y, out)
        } else {
            false
        };
        // Sharp edges stay as they are.
        let loop_filter = !is_scc;
        let planes = usize::from(large)..plane_count(has_alpha);
        code_planes(planes, grid, tables, cur, before, recon, loop_filter, out);

        let alpha = has_alpha.then_some(&recon.a);
        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        let to = &mut *self.band.reference;
        if is_scc {
            let (acb, acr) = fit_cfl_alphas_cpu(self.band.cur, width, x0, top, tw, th, y, cb, cr);
            out[weights_at..weights_at + 2].copy_from_slice(&[acb as u8, acr as u8]);
            ycbcr420_cfl_to_bgra_tile(y, cb, cr, alpha, acb, acr, to, width, x0, top, tw, th);
        } else {
            ycbcr420_to_bgra_tile(y, cb, cr, alpha, to, width, x0, top, tw, th);
        }
        TileFidelity::FullDct {
            q: p.quality.max(quant.quality),
            scc: is_scc,
        }
    }

    /// Code the low frequencies of the tile in `scratch.full`, and all others too if they are few.
    fn spectral_tile(&mut self, at: TileAt, is_scc: bool, quant: &TileQuant) -> TileFidelity {
        let TileAt {
            x0, top, tw, th, ..
        } = at;
        let width = self.band.size.0;
        let PlaneSets { cur, recon, .. } = &mut self.scratch.full;
        let grid = Grid::new(tw, th, 1);
        let layout = grid.planes(quant.tables(self.policy.quant));
        let blocks = grid.luma.count() + 2 * grid.chroma.count();
        let mut packed = Vec::with_capacity(blocks * 32);
        let planes = cur.all().into_iter().zip(recon.all_mut()).zip(layout);
        for ((cur, recon), (blocks, quant)) in planes.take(3) {
            encode_intra_plane_spectral_pass1(
                cur,
                recon,
                blocks.dim,
                blocks.x,
                blocks.y,
                quant,
                !is_scc,
                &mut packed,
            );
        }

        let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
        let to = &mut *self.band.reference;
        let (mut alpha_cb, mut alpha_cr) = (0, 0);
        if is_scc {
            (alpha_cb, alpha_cr) =
                fit_cfl_alphas_cpu(self.band.cur, width, x0, top, tw, th, y, cb, cr);
            ycbcr420_cfl_to_bgra_tile(
                y, cb, cr, None, alpha_cb, alpha_cr, to, width, x0, top, tw, th,
            );
        } else {
            ycbcr420_to_bgra_tile(y, cb, cr, None, to, width, x0, top, tw, th);
        }

        let has_rest = packed_blocks_have_hf(&packed, blocks);
        let mode = if is_scc {
            MODE_DCT_SCC_INTRA
        } else {
            MODE_DCT_INTRA
        };
        let out = &mut self.out.bytes;
        out.push(mode | if has_rest { MODE_FLAG_SPECTRAL_BASE } else { 0 });
        out.extend(quant.delta.map(|d| d as u8));
        if is_scc {
            out.extend_from_slice(&[alpha_cb as u8, alpha_cr as u8]);
        }
        let mut words = &packed[..];
        for (blocks, _) in layout.into_iter().take(3) {
            let (plane, rest) = words.split_at(blocks.count() * 32);
            words = rest;
            if has_rest {
                encode_plane_packed_spectral_base(plane, blocks.x, blocks.y, out);
            } else {
                encode_plane_packed(plane, blocks.x, blocks.y, out);
            }
        }
        let q = quant.quality;
        if !has_rest {
            return TileFidelity::FullDct { q, scc: is_scc };
        }
        let state = EncoderSpectralTile {
            quality: q,
            is_scc,
            alpha_cb,
            alpha_cr,
            q_words: packed,
        };
        self.out.spectral.push((at.tidx, state));
        TileFidelity::SpectralBase { q, scc: is_scc }
    }
}

/// Code the luma of a tile without a prediction in larger transforms, on top of a gradient
/// between its corners if there is one, if either suits it better than 8x8 blocks.
fn code_large_intra_luma(
    quant: &TileQuant,
    luma_q: &[i32; 64],
    cur: &[i32; 64 * 64],
    recon: &mut [i32],
    out: &mut Vec<u8>,
) -> bool {
    let choice = classify_luma_tx_64(cur);
    let mut gradient = [0i32; 64 * 64];
    let corners = try_select_planar_intra_pred(cur);
    if let Some([c0, c1, c2, c3]) = corners {
        fill_planar_pred_64(&mut gradient, c0, c1, c2, c3);
    }
    let pred = corners.map(|_| &gradient[..]);
    if code_large_luma(choice, quant, luma_q, cur, pred, corners, recon, out) {
        return true;
    }
    if corners.is_none() || !drifts_from_gradient(cur, &gradient) {
        return false;
    }
    encode_and_reconstruct_plane_adst(cur, pred, recon, luma_q, corners, out);
    true
}
