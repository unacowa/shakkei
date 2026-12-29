//! Decoding one band of tile rows of a packet cut into chunks.

use anyhow::{bail, Context, Result};

use crate::smart_tile::color::{
    bgra_tile_to_ycbcr420_half, bgra_tile_to_ycbcr420_hpel, bgra_tile_to_ycbcr420_quad_mvs,
    bgra_tile_to_ycbcr420_quarter, ycbcr420_cfl_to_bgra_tile, ycbcr420_half_to_bgra_tile,
    ycbcr420_quarter_to_bgra_tile, ycbcr420_to_bgra_tile,
};
use crate::smart_tile::decode::plane::{decode_plane, decode_plane_ext};
use crate::smart_tile::decode::DctDecodeScratch;
use crate::smart_tile::format::{
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_ALPHA, MODE_FLAG_LOCAL_MV, MODE_FLAG_MV, MODE_FLAG_SUBBLOCK_MASK, MODE_MV_SKIP,
    SUBTILE_MV_SENTINEL, TILE_SIZE,
};
use crate::smart_tile::pixels::copy_tile_from_prev;
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};

/// Decode one tile-row band (`ty_start..ty_end`) of a `CHUNKED_MAGIC_BIT` GPU-packed packet into
/// its disjoint full-width `band_bgra` slice without touching shared decoder state.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_gpu_batch_band(
    raw: &[u8],
    tile_count: usize,
    ty_start: u32,
    ty_end: u32,
    base_y0: u32,
    width: u32,
    height: u32,
    cols: usize,
    quality: u8,
    has_tile_aq: bool,
    has_prev_snapshot: bool,
    frame_mv: Option<(i16, i16)>,
    prev_bgra: &[u8],
    band_bgra: &mut [u8],
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    sc: &mut DctDecodeScratch,
) -> Result<Vec<(usize, u8, Option<[(i8, i8); 4]>, (i32, i32, i32, i32))>> {
    let mut pos = 0usize;
    let mut q_cache: Option<(u8, [i32; 64], [i32; 64])> = None;
    let mut out = Vec::with_capacity(tile_count);

    let mv_src = |x0: u32, y0: u32, tw: u32, th: u32| -> Result<(u32, u32)> {
        let (dx, dy) = frame_mv.context("tile uses MV without FLAG_FRAME_MV")?;
        let sx = x0 as i32 - dx as i32;
        let sy = y0 as i32 - dy as i32;
        if sx < 0 || sy < 0 || (sx as u32) + tw > width || (sy as u32) + th > height {
            bail!("SmartTile MV ({dx}, {dy}) out of bounds at ({x0}, {y0})");
        }
        Ok((sx as u32, sy as u32))
    };

    for _ in 0..tile_count {
        if pos + 5 > raw.len() {
            bail!("unexpected EOF reading chunked SmartTile tile header");
        }
        let tx = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as u32;
        let ty = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as u32;
        let mode = raw[pos + 4];
        pos += 5;

        if ty < ty_start || ty >= ty_end {
            bail!("chunked SmartTile ({tx}, {ty}) outside band rows {ty_start}..{ty_end}");
        }
        let x0 = tx * TILE_SIZE;
        let y0 = ty * TILE_SIZE;
        if x0 >= width || y0 >= height {
            bail!("SmartTile out of bounds: ({tx}, {ty}) for {width}x{height}");
        }
        let local_y0 = y0 - base_y0;
        let tw = (width - x0).min(TILE_SIZE);
        let th = (height - y0).min(TILE_SIZE);
        let tidx = (ty as usize) * cols + (tx as usize);

        let has_alpha = (mode & MODE_FLAG_ALPHA) != 0;
        let use_mv = (mode & MODE_FLAG_MV) != 0;
        let bit5 = (mode & MODE_FLAG_LOCAL_MV) != 0;
        let bit4 = (mode & MODE_FLAG_SUBBLOCK_MASK) != 0;
        let base_mode = mode & 0x0F;
        if has_alpha || bit4 {
            bail!("unsupported flag in chunked GPU batch tile mode: {mode:#x}");
        }
        let is_intra_spectral_capable = matches!(base_mode, MODE_DCT_INTRA | MODE_DCT_SCC_INTRA);
        if is_intra_spectral_capable && bit5 {
            bail!("unsupported spectral HF flag in chunked GPU batch tile mode: {mode:#x}");
        }
        let use_local_mv = !is_intra_spectral_capable && bit5;
        if use_mv && use_local_mv {
            bail!("invalid SmartTile mode with both MV and LOCAL_MV flags: {mode}");
        }

        let mut tile_decoded_lmv: Option<[(i8, i8); 4]> = None;
        let mut read_local_mv_hpel_src = |pos: &mut usize| -> Result<(u32, u32)> {
            if !has_prev_snapshot {
                bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
            }
            if *pos + 2 > raw.len() {
                bail!("unexpected EOF reading SmartTile local MV");
            }
            let dx_h_i8 = raw[*pos] as i8;
            let dy_h_i8 = raw[*pos + 1] as i8;
            let dx_h = dx_h_i8 as i32;
            let dy_h = dy_h_i8 as i32;
            *pos += 2;
            let sx_h = (x0 as i32) * 2 - dx_h;
            let sy_h = (y0 as i32) * 2 - dy_h;
            if sx_h < 0 || sy_h < 0 {
                bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
            }
            let sx = (sx_h as u32) >> 1;
            let sy = (sy_h as u32) >> 1;
            if sx + tw > width || sy + th > height {
                bail!("SmartTile local MV ({dx_h}, {dy_h}) out of bounds at ({x0}, {y0})");
            }
            tile_decoded_lmv = Some([(dx_h_i8, dy_h_i8); 4]);
            Ok((sx_h as u32, sy_h as u32))
        };

        let read_tile_q =
            |pos: &mut usize, q_cache: &mut Option<(u8, [i32; 64], [i32; 64])>| -> Result<u8> {
                if has_tile_aq {
                    if *pos >= raw.len() {
                        bail!("unexpected EOF reading AQ delta_q");
                    }
                    let dq = raw[*pos] as i8;
                    *pos += 1;
                    let tq = (quality as i32 + dq as i32).clamp(20, 95) as u8;
                    if tq != quality && !matches!(q_cache, Some((q, _, _)) if *q == tq) {
                        *q_cache = Some((
                            tq,
                            build_quant_table(&BASE_LUMA_QUANT, tq),
                            build_quant_table(&BASE_CHROMA_QUANT, tq),
                        ));
                    }
                    Ok(tq)
                } else {
                    Ok(quality)
                }
            };

        match base_mode {
            MODE_MV_SKIP if !use_mv && !use_local_mv => {
                let (sx, sy) = mv_src(x0, y0, tw, th)?;
                copy_tile_from_prev(prev_bgra, band_bgra, width, sx, sy, x0, local_y0, tw, th);
            }
            MODE_DCT_SCC_INTRA if !use_mv && !use_local_mv => {
                if pos + 2 > raw.len() {
                    bail!("unexpected EOF reading MODE_DCT_SCC_INTRA CfL weights");
                }
                let alpha_cb = raw[pos] as i8;
                let alpha_cr = raw[pos + 1] as i8;
                pos += 2;
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                decode_plane_ext(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    luma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                ycbcr420_cfl_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    alpha_cb,
                    alpha_cr,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_SCC_INTER => {
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx * 2, sy * 2)
                } else if use_local_mv {
                    let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                    (prev_bgra, sx_h, sy_h)
                } else {
                    (&*band_bgra, x0 * 2, local_y0 * 2)
                };
                if pos + 2 > raw.len() {
                    bail!("unexpected EOF reading MODE_DCT_SCC_INTER CfL weights");
                }
                let alpha_cb = raw[pos] as i8;
                let alpha_cr = raw[pos + 1] as i8;
                pos += 2;
                bgra_tile_to_ycbcr420_hpel(
                    pred_buf,
                    width,
                    px0_hpel,
                    py0_hpel,
                    tw,
                    th,
                    &mut sc.ref_y,
                    &mut sc.ref_cb,
                    &mut sc.ref_cr,
                );
                decode_plane_ext(
                    raw,
                    &mut pos,
                    Some(&sc.ref_y),
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    luma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cb),
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                decode_plane_ext(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cr),
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                    false,
                )?;
                ycbcr420_cfl_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    alpha_cb,
                    alpha_cr,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_INTRA if !use_mv && !use_local_mv => {
                let tile_q = read_tile_q(&mut pos, &mut q_cache)?;
                let (tile_lq, tile_cq) = if tile_q == quality {
                    (luma_q, chroma_q)
                } else {
                    let (_, ref lq, ref cq) = q_cache.as_ref().unwrap();
                    (lq, cq)
                };
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    tile_lq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                ycbcr420_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_INTER => {
                let luma_bx = (tw as usize).div_ceil(8);
                let luma_by = (th as usize).div_ceil(8);
                let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                let mut quad_mvs: Option<[(i8, i8); 4]> = None;
                let (pred_buf, px0_hpel, py0_hpel): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx * 2, sy * 2)
                } else if use_local_mv {
                    if !has_prev_snapshot {
                        bail!("tile uses LOCAL_MV without FLAG_PREV_REF");
                    }
                    if pos < raw.len() && (raw[pos] as i8) == SUBTILE_MV_SENTINEL {
                        if tw != TILE_SIZE || th != TILE_SIZE {
                            bail!("invalid 32x32 sub-tile MV on non-64x64 tile");
                        }
                        if pos + 9 > raw.len() {
                            bail!("unexpected EOF reading 32x32 sub-tile MVs");
                        }
                        pos += 1;
                        let mut qm = [(0i8, 0i8); 4];
                        for (q_idx, slot) in qm.iter_mut().enumerate() {
                            let dx_h = raw[pos] as i8;
                            let dy_h = raw[pos + 1] as i8;
                            pos += 2;
                            let qx = ((q_idx & 1) * 32) as i32;
                            let qy = ((q_idx >> 1) * 32) as i32;
                            let sx_h = (x0 as i32 + qx) * 2 - dx_h as i32;
                            let sy_h = (y0 as i32 + qy) * 2 - dy_h as i32;
                            if sx_h < 0 || sy_h < 0 {
                                bail!("32x32 sub-tile MV out of bounds (negative)");
                            }
                            let sx_max = ((sx_h as u32) >> 1) + 32 + ((sx_h as u32) & 1);
                            let sy_max = ((sy_h as u32) >> 1) + 32 + ((sy_h as u32) & 1);
                            if sx_max > width || sy_max > height {
                                bail!("32x32 sub-tile MV out of bounds");
                            }
                            *slot = (dx_h, dy_h);
                        }
                        tile_decoded_lmv = Some(qm);
                        quad_mvs = Some(qm);
                        (prev_bgra, x0 * 2, y0 * 2)
                    } else {
                        let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                        (prev_bgra, sx_h, sy_h)
                    }
                } else {
                    (&*band_bgra, x0 * 2, local_y0 * 2)
                };
                let tile_q = read_tile_q(&mut pos, &mut q_cache)?;
                let (tile_lq, tile_cq) = if tile_q == quality {
                    (luma_q, chroma_q)
                } else {
                    let (_, ref lq, ref cq) = q_cache.as_ref().unwrap();
                    (lq, cq)
                };
                if let Some(qm) = quad_mvs {
                    bgra_tile_to_ycbcr420_quad_mvs(
                        pred_buf,
                        width,
                        x0,
                        y0,
                        qm,
                        &mut sc.ref_y,
                        &mut sc.ref_cb,
                        &mut sc.ref_cr,
                    );
                } else {
                    bgra_tile_to_ycbcr420_hpel(
                        pred_buf,
                        width,
                        px0_hpel,
                        py0_hpel,
                        tw,
                        th,
                        &mut sc.ref_y,
                        &mut sc.ref_cb,
                        &mut sc.ref_cr,
                    );
                }
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_y),
                    &mut sc.recon_y,
                    64,
                    luma_bx,
                    luma_by,
                    tile_lq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cb),
                    &mut sc.recon_cb,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_cr),
                    &mut sc.recon_cr,
                    32,
                    chroma_bx,
                    chroma_by,
                    tile_cq,
                )?;
                ycbcr420_to_bgra_tile(
                    &sc.recon_y,
                    &sc.recon_cb,
                    &sc.recon_cr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_HALF_INTRA if !use_mv && !use_local_mv => {
                let hw = (tw as usize).div_ceil(2);
                let hh = (th as usize).div_ceil(2);
                let luma_bx = hw.div_ceil(8);
                let luma_by = hh.div_ceil(8);
                let chroma_bx = hw.div_ceil(2).div_ceil(8);
                let chroma_by = hh.div_ceil(2).div_ceil(8);
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_half_to_bgra_tile(
                    &sc.recon_hy,
                    &sc.recon_hcb,
                    &sc.recon_hcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_HALF_INTER => {
                let hw = (tw as usize).div_ceil(2);
                let hh = (th as usize).div_ceil(2);
                let luma_bx = hw.div_ceil(8);
                let luma_by = hh.div_ceil(8);
                let chroma_bx = hw.div_ceil(2).div_ceil(8);
                let chroma_by = hh.div_ceil(2).div_ceil(8);
                let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx, sy)
                } else if use_local_mv {
                    let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                    (prev_bgra, sx_h >> 1, sy_h >> 1)
                } else {
                    (&*band_bgra, x0, local_y0)
                };
                bgra_tile_to_ycbcr420_half(
                    pred_buf,
                    width,
                    px0,
                    py0,
                    tw,
                    th,
                    &mut sc.ref_hy,
                    &mut sc.ref_hcb,
                    &mut sc.ref_hcr,
                );
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_hy),
                    &mut sc.recon_hy,
                    32,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_hcb),
                    &mut sc.recon_hcb,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_hcr),
                    &mut sc.recon_hcr,
                    16,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_half_to_bgra_tile(
                    &sc.recon_hy,
                    &sc.recon_hcb,
                    &sc.recon_hcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_QUARTER_INTRA if !use_mv && !use_local_mv => {
                let qw = (tw as usize).div_ceil(4);
                let qh = (th as usize).div_ceil(4);
                let luma_bx = qw.div_ceil(8);
                let luma_by = qh.div_ceil(8);
                let chroma_bx = qw.div_ceil(2).div_ceil(8);
                let chroma_by = qh.div_ceil(2).div_ceil(8);
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    None,
                    &mut sc.recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_quarter_to_bgra_tile(
                    &sc.recon_qy,
                    &sc.recon_qcb,
                    &sc.recon_qcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            MODE_DCT_QUARTER_INTER => {
                let qw = (tw as usize).div_ceil(4);
                let qh = (th as usize).div_ceil(4);
                let luma_bx = qw.div_ceil(8);
                let luma_by = qh.div_ceil(8);
                let chroma_bx = qw.div_ceil(2).div_ceil(8);
                let chroma_by = qh.div_ceil(2).div_ceil(8);
                let (pred_buf, px0, py0): (&[u8], u32, u32) = if use_mv {
                    let (sx, sy) = mv_src(x0, y0, tw, th)?;
                    (prev_bgra, sx, sy)
                } else if use_local_mv {
                    let (sx_h, sy_h) = read_local_mv_hpel_src(&mut pos)?;
                    (prev_bgra, sx_h >> 1, sy_h >> 1)
                } else {
                    (&*band_bgra, x0, local_y0)
                };
                bgra_tile_to_ycbcr420_quarter(
                    pred_buf,
                    width,
                    px0,
                    py0,
                    tw,
                    th,
                    &mut sc.ref_qy,
                    &mut sc.ref_qcb,
                    &mut sc.ref_qcr,
                );
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_qy),
                    &mut sc.recon_qy,
                    16,
                    luma_bx,
                    luma_by,
                    luma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_qcb),
                    &mut sc.recon_qcb,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                decode_plane(
                    raw,
                    &mut pos,
                    Some(&sc.ref_qcr),
                    &mut sc.recon_qcr,
                    8,
                    chroma_bx,
                    chroma_by,
                    chroma_q,
                )?;
                ycbcr420_quarter_to_bgra_tile(
                    &sc.recon_qy,
                    &sc.recon_qcb,
                    &sc.recon_qcr,
                    None,
                    band_bgra,
                    width,
                    x0,
                    local_y0,
                    tw,
                    th,
                );
            }
            _ => bail!("unsupported mode in chunked GPU batch tile: {mode:#x}"),
        }

        let new_video_scale = match base_mode {
            MODE_DCT_INTRA | MODE_DCT_INTER => 1,
            MODE_DCT_HALF_INTRA | MODE_DCT_HALF_INTER => 2,
            MODE_DCT_QUARTER_INTRA | MODE_DCT_QUARTER_INTER => 4,
            _ => 0,
        };
        out.push((
            tidx,
            new_video_scale,
            tile_decoded_lmv,
            (x0 as i32, y0 as i32, tw as i32, th as i32),
        ));
    }

    if pos != raw.len() {
        bail!(
            "chunked SmartTile band has {} trailing byte(s) after {} tile(s)",
            raw.len() - pos,
            tile_count
        );
    }
    Ok(out)
}
