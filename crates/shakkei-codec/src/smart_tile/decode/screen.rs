//! Tiles of text and icons, and blocks that repeat earlier pixels.

use anyhow::{bail, Context, Result};

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::format::TILE_SIZE;
use crate::smart_tile::pixels::fill_bgra_tile_u32;
use crate::smart_tile::predict::eval_text_ramp_lut;

pub(super) fn decode_solid_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    row_cache: &mut RowColorCache,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    let need = if has_alpha { 4 } else { 3 };
    if *pos + need > raw.len() {
        bail!("unexpected EOF reading MODE_SOLID tile");
    }
    let b = raw[*pos];
    let g = raw[*pos + 1];
    let r = raw[*pos + 2];
    let a = if has_alpha { raw[*pos + 3] } else { 255 };
    *pos += need;
    let color = u32::from_le_bytes([b, g, r, a]);
    fill_bgra_tile_u32(bgra_mut, fb_w, x0, y0, tw, th, color);
    row_cache.insert(color);
    Ok(())
}

/// The pixels of a tile, row by row, and those of the rows below it.
fn tile_rows(
    bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
) -> impl Iterator<Item = &mut [[u8; 4]]> {
    let (stride, x0) = (fb_w as usize, x0 as usize);
    let pixels = bgra.as_chunks_mut::<4>().0;
    pixels[y0 as usize * stride..]
        .chunks_mut(stride)
        .map(move |row| &mut row[x0..x0 + tw as usize])
}

/// The indices of one row of pixels, of 1, 2 or 4 `bits`, packed as `diff` from the row above,
/// which is in `packed`.
fn unpack_row(packed: &mut [u8; 32], diff: &[u8], bits: usize) -> [u8; 64] {
    fn unpack<const N: usize>(packed: &[u8; 32], out: &mut [u8; 64]) {
        let bits = 8 / N;
        for (out, &byte) in out.as_chunks_mut::<N>().0.iter_mut().zip(packed) {
            for (i, out) in out.iter_mut().enumerate() {
                *out = (byte >> (i * bits)) & ((1 << bits) - 1);
            }
        }
    }
    for (packed, diff) in packed.iter_mut().zip(diff) {
        *packed ^= diff;
    }
    let mut out = [0; 64];
    match bits {
        1 => unpack::<8>(packed, &mut out),
        2 => unpack::<4>(packed, &mut out),
        _ => unpack::<2>(packed, &mut out),
    }
    out
}

pub(super) fn decode_palette_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    row_cache: &mut RowColorCache,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos >= raw.len() {
        bail!("unexpected EOF reading MODE_PALETTE header");
    }
    let hdr0 = raw[*pos];
    *pos += 1;
    if (hdr0 & 0x10) != 0 {
        bail!("reserved bit set in MODE_PALETTE hdr0: {hdr0:#x}");
    }
    let idx_bits_code = hdr0 >> 6;
    let has_cache_mask = (hdr0 & 0x20) != 0;
    let pal_len = ((hdr0 & 0x0F) as usize) + 1;
    if pal_len < 2 {
        bail!("invalid MODE_PALETTE length {pal_len} (< 2)");
    }
    let bits_per_idx = match idx_bits_code {
        0 if pal_len <= 2 => 1usize,
        1 if (3..=4).contains(&pal_len) => 2usize,
        2 if (5..=16).contains(&pal_len) => 4usize,
        _ => bail!("invalid MODE_PALETTE idx_bits_code={idx_bits_code} for pal_len={pal_len}"),
    };

    let mut palette = [0u32; 16];
    let mut filled = 0usize;
    if has_cache_mask {
        if *pos + 2 > raw.len() {
            bail!("unexpected EOF reading MODE_PALETTE cache_mask");
        }
        let mask = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]);
        *pos += 2;
        if mask == 0 {
            bail!("empty cache_mask with has_cache_mask flag set in MODE_PALETTE");
        }
        let valid_mask = if row_cache.len >= 16 {
            u16::MAX
        } else {
            (1u16 << row_cache.len) - 1
        };
        if (mask & !valid_mask) != 0 {
            bail!(
                "MODE_PALETTE cache_mask {mask:#x} exceeds row_cache len {}",
                row_cache.len
            );
        }
        let num_cached = mask.count_ones() as usize;
        if num_cached > pal_len {
            bail!("MODE_PALETTE cache_mask count {num_cached} exceeds pal_len {pal_len}");
        }
        for (ci, &c) in row_cache.colors.iter().enumerate() {
            if (mask & (1u16 << ci)) != 0 {
                if !has_alpha && (c >> 24) != 0xFF {
                    bail!("opaque MODE_PALETTE referenced translucent cached color");
                }
                palette[filled] = c;
                filled += 1;
            }
        }
    }

    let lit_count = pal_len - filled;
    let color_bytes = if has_alpha { 4usize } else { 3usize };
    if *pos + lit_count * color_bytes > raw.len() {
        bail!("unexpected EOF reading MODE_PALETTE colors");
    }
    for _ in 0..lit_count {
        let b = raw[*pos];
        let g = raw[*pos + 1];
        let r = raw[*pos + 2];
        let a = if has_alpha { raw[*pos + 3] } else { 255 };
        *pos += color_bytes;
        palette[filled] = u32::from_le_bytes([b, g, r, a]);
        filled += 1;
    }

    let row_packed_bytes = (tw as usize * bits_per_idx).div_ceil(8);
    let plane_bytes = (th as usize) * row_packed_bytes;
    if *pos + plane_bytes > raw.len() {
        bail!("unexpected EOF reading MODE_PALETTE index plane");
    }

    let plane = &raw[*pos..*pos + plane_bytes];
    *pos += plane_bytes;
    let rows = tile_rows(bgra_mut, fb_w, x0, y0, tw);
    let colors = palette.map(u32::to_le_bytes);
    let mut packed = [0u8; 32];
    for (row, diff) in rows.zip(plane.chunks_exact(row_packed_bytes)) {
        let indices = unpack_row(&mut packed, diff, bits_per_idx);
        let indices = &indices[..row.len()];
        let all_valid = indices
            .iter()
            .fold(true, |ok, &i| ok & (usize::from(i) < pal_len));
        let valid = if all_valid {
            row.len()
        } else {
            indices
                .iter()
                .take_while(|&&i| usize::from(i) < pal_len)
                .count()
        };
        for (px, &i) in row.iter_mut().zip(&indices[..valid]) {
            *px = colors[usize::from(i & 15)];
        }
        if let Some(idx) = indices.get(valid) {
            bail!("MODE_PALETTE pixel index {idx} out of range {pal_len}");
        }
    }

    for &c in palette[..pal_len].iter().rev() {
        row_cache.insert(c);
    }
    Ok(())
}

pub(super) fn decode_text_ramp_tile(
    raw: &[u8],
    pos: &mut usize,
    row_cache: &mut RowColorCache,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos >= raw.len() {
        bail!("unexpected EOF reading MODE_TEXT_RAMP header");
    }
    let hdr = raw[*pos];
    *pos += 1;
    if (hdr & !0x03) != 0 {
        bail!("invalid MODE_TEXT_RAMP endpoint_hdr: {hdr:#x}");
    }
    let read_ep = |pos: &mut usize, cached: bool| -> Result<u32> {
        if cached {
            if *pos >= raw.len() {
                bail!("unexpected EOF reading MODE_TEXT_RAMP cache index");
            }
            let ci = raw[*pos];
            *pos += 1;
            if ci >= row_cache.len {
                bail!(
                    "MODE_TEXT_RAMP cache index {ci} exceeds row_cache len {}",
                    row_cache.len
                );
            }
            let c = row_cache.colors[ci as usize];
            if (c >> 24) != 0xFF {
                bail!("MODE_TEXT_RAMP referenced translucent cached color");
            }
            Ok(c)
        } else {
            if *pos + 3 > raw.len() {
                bail!("unexpected EOF reading MODE_TEXT_RAMP endpoint RGB");
            }
            let c = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], 255]);
            *pos += 3;
            Ok(c)
        }
    };
    let c_bg = read_ep(pos, (hdr & 0x01) != 0)?;
    let c_fg = read_ep(pos, (hdr & 0x02) != 0)?;
    if c_bg == c_fg {
        bail!("invalid MODE_TEXT_RAMP with identical endpoints");
    }

    let row_packed_bytes = (tw as usize).div_ceil(2);
    let plane_bytes = (th as usize) * row_packed_bytes;
    if *pos + plane_bytes > raw.len() {
        bail!("unexpected EOF reading MODE_TEXT_RAMP plane");
    }

    let lut = eval_text_ramp_lut(c_bg, c_fg);
    let plane = &raw[*pos..*pos + plane_bytes];
    *pos += plane_bytes;
    let rows = tile_rows(bgra_mut, fb_w, x0, y0, tw);
    let colors = lut.map(u32::to_le_bytes);
    let mut packed = [0u8; 32];
    for (row, diff) in rows.zip(plane.chunks_exact(row_packed_bytes)) {
        let indices = unpack_row(&mut packed, diff, 4);
        for (px, &i) in row.iter_mut().zip(&indices) {
            *px = colors[usize::from(i & 15)];
        }
    }

    row_cache.insert(c_fg);
    row_cache.insert(c_bg);
    Ok(())
}

fn validate_intrabc_ext_tiles(
    sx: u32,
    sy: u32,
    bw: u32,
    bh: u32,
    decoded_tile_mask: &[bool],
    cols: usize,
) -> Result<()> {
    if decoded_tile_mask.is_empty() || bw == 0 || bh == 0 {
        return Ok(());
    }
    let stx0 = (sx / TILE_SIZE) as usize;
    let stx1 = ((sx + bw - 1) / TILE_SIZE) as usize;
    let sty0 = (sy / TILE_SIZE) as usize;
    let sty1 = ((sy + bh - 1) / TILE_SIZE) as usize;
    for sty in sty0..=sty1 {
        for stx in stx0..=stx1 {
            if !decoded_tile_mask[sty * cols + stx] {
                bail!("MODE_INTRABC referenced un-decoded keyframe tile ({stx}, {sty})");
            }
        }
    }
    Ok(())
}

pub(super) fn decode_intrabc_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    decoded_tile_mask: &[bool],
    cols: usize,
    bgra_mut: &mut [u8],
    fb_w: u32,
    fb_h: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos >= raw.len() {
        bail!("unexpected EOF reading MODE_INTRABC sub_hdr");
    }
    let sub_hdr = raw[*pos];
    *pos += 1;
    let stride = fb_w as usize * 4;

    match sub_hdr {
        0 => {
            if *pos + 4 > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC whole-tile coords");
            }
            let sx = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]) as u32;
            let sy = u16::from_le_bytes([raw[*pos + 2], raw[*pos + 3]]) as u32;
            *pos += 4;
            if sx + tw > fb_w || sy + th > fb_h {
                bail!("MODE_INTRABC whole-tile source ({sx}, {sy}) out of bounds");
            }
            let disjoint = sx + tw <= x0 || x0 + tw <= sx || sy + th <= y0 || y0 + th <= sy;
            if !disjoint {
                bail!(
                    "MODE_INTRABC whole-tile source ({sx}, {sy}) overlaps destination ({x0}, {y0})"
                );
            }
            validate_intrabc_ext_tiles(sx, sy, tw, th, decoded_tile_mask, cols)?;
            let copy_bytes = tw as usize * 4;
            for py in 0..(th as usize) {
                let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
                let d_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                bgra_mut.copy_within(s_off..s_off + copy_bytes, d_off);
                if !has_alpha {
                    for px in 0..(tw as usize) {
                        bgra_mut[d_off + px * 4 + 3] = 255;
                    }
                }
            }
            Ok(())
        }
        1 => {
            if *pos + 8 > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC bg_mask");
            }
            let bg_mask = u64::from_le_bytes([
                raw[*pos],
                raw[*pos + 1],
                raw[*pos + 2],
                raw[*pos + 3],
                raw[*pos + 4],
                raw[*pos + 5],
                raw[*pos + 6],
                raw[*pos + 7],
            ]);
            *pos += 8;
            let ch_bytes = if has_alpha { 4usize } else { 3usize };
            let mut bg_px = [0u8, 0, 0, 255];
            if bg_mask != 0 {
                if *pos + ch_bytes > raw.len() {
                    bail!("unexpected EOF reading MODE_INTRABC bg_color");
                }
                bg_px[0] = raw[*pos];
                bg_px[1] = raw[*pos + 1];
                bg_px[2] = raw[*pos + 2];
                if has_alpha {
                    bg_px[3] = raw[*pos + 3];
                }
                *pos += ch_bytes;
            }
            if *pos + 8 > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC copy_mask");
            }
            let copy_mask = u64::from_le_bytes([
                raw[*pos],
                raw[*pos + 1],
                raw[*pos + 2],
                raw[*pos + 3],
                raw[*pos + 4],
                raw[*pos + 5],
                raw[*pos + 6],
                raw[*pos + 7],
            ]);
            *pos += 8;
            let sub_cols = (tw as usize).div_ceil(8);
            let sub_rows = (th as usize).div_ceil(8);
            let num_subs = sub_cols * sub_rows;
            if (bg_mask | copy_mask) == 0 {
                bail!("invalid zero bg_mask|copy_mask in MODE_INTRABC");
            }
            if (bg_mask & copy_mask) != 0 {
                bail!("overlapping bg_mask and copy_mask in MODE_INTRABC");
            }
            if num_subs < 64 && ((bg_mask | copy_mask) >> num_subs) != 0 {
                bail!("MODE_INTRABC mask sets bits beyond {num_subs} sub-blocks");
            }

            let num_copied = copy_mask.count_ones() as usize;
            let mut coord_pos = *pos;
            let mut lit_pos = coord_pos
                .checked_add(num_copied * 4)
                .context("MODE_INTRABC coord stream overflow")?;
            if lit_pos > raw.len() {
                bail!("unexpected EOF reading MODE_INTRABC coords");
            }

            for by in 0..sub_rows {
                let dst_y = y0 + (by as u32) * 8;
                let bh = (y0 + th - dst_y).min(8);
                for bx in 0..sub_cols {
                    let sidx = by * sub_cols + bx;
                    let dst_x = x0 + (bx as u32) * 8;
                    let bw = (x0 + tw - dst_x).min(8);
                    let bit = 1u64 << sidx;
                    if (bg_mask & bit) != 0 {
                        for py in 0..(bh as usize) {
                            let d_off = (dst_y as usize + py) * stride + (dst_x as usize) * 4;
                            for px in 0..(bw as usize) {
                                let p = d_off + px * 4;
                                bgra_mut[p..p + 4].copy_from_slice(&bg_px);
                            }
                        }
                    } else if (copy_mask & bit) != 0 {
                        let sx = u16::from_le_bytes([raw[coord_pos], raw[coord_pos + 1]]) as u32;
                        let sy =
                            u16::from_le_bytes([raw[coord_pos + 2], raw[coord_pos + 3]]) as u32;
                        coord_pos += 4;
                        if sx + bw > fb_w || sy + bh > fb_h {
                            bail!("MODE_INTRABC sub-block source ({sx}, {sy}) out of bounds");
                        }
                        let disjoint_tile =
                            sx + bw <= x0 || x0 + tw <= sx || sy + bh <= y0 || y0 + th <= sy;
                        if disjoint_tile {
                            validate_intrabc_ext_tiles(sx, sy, bw, bh, decoded_tile_mask, cols)?;
                        } else {
                            let valid_intra = sx >= x0
                                && sx + bw <= x0 + tw
                                && sy >= y0
                                && sy + bh <= y0 + th
                                && (sy + bh <= dst_y
                                    || (sy + bh <= dst_y + bh && sx + bw <= dst_x));
                            if !valid_intra {
                                bail!(
                                    "non-causal intra-tile MODE_INTRABC source ({sx}, {sy}) for dst ({dst_x}, {dst_y})"
                                );
                            }
                        }
                        let copy_bytes = bw as usize * 4;
                        for py in 0..(bh as usize) {
                            let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
                            let d_off = (dst_y as usize + py) * stride + (dst_x as usize) * 4;
                            bgra_mut.copy_within(s_off..s_off + copy_bytes, d_off);
                            if !has_alpha {
                                for px in 0..(bw as usize) {
                                    bgra_mut[d_off + px * 4 + 3] = 255;
                                }
                            }
                        }
                    } else {
                        let need = (bw as usize) * (bh as usize) * ch_bytes;
                        if lit_pos + need > raw.len() {
                            bail!("unexpected EOF reading MODE_INTRABC literals");
                        }
                        for py in 0..(bh as usize) {
                            let d_off = (dst_y as usize + py) * stride + (dst_x as usize) * 4;
                            if has_alpha {
                                let row_len = bw as usize * 4;
                                bgra_mut[d_off..d_off + row_len]
                                    .copy_from_slice(&raw[lit_pos..lit_pos + row_len]);
                                lit_pos += row_len;
                            } else {
                                for px in 0..(bw as usize) {
                                    let p = d_off + px * 4;
                                    bgra_mut[p] = raw[lit_pos];
                                    bgra_mut[p + 1] = raw[lit_pos + 1];
                                    bgra_mut[p + 2] = raw[lit_pos + 2];
                                    bgra_mut[p + 3] = 255;
                                    lit_pos += 3;
                                }
                            }
                        }
                    }
                }
            }
            *pos = lit_pos;
            Ok(())
        }
        _ => bail!("invalid MODE_INTRABC sub_hdr: {sub_hdr}"),
    }
}
