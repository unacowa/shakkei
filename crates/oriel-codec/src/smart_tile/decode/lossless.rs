//! Exact tiles: predicted, or as a Rice-coded rest.

use anyhow::{bail, Result};

use crate::smart_tile::format::RICE_MAX_UNARY;
use crate::smart_tile::predict::med_predict;

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_lossless_med_tile(
    raw: &[u8],
    pos: &mut usize,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    let stride = fb_w as usize * 4;
    let tw_u = tw as usize;
    let th_u = th as usize;
    let needed = tw_u * th_u * 4;
    if *pos + needed > raw.len() {
        bail!("unexpected EOF reading lossless MED tile");
    }
    for py in 0..th_u {
        let row = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let prev_row = if py > 0 { row - stride } else { 0 };
        for px in 0..tw_u {
            let p = row + px * 4;
            let d0 = raw[*pos];
            let d1 = raw[*pos + 1];
            let d2 = raw[*pos + 2];
            let d3 = raw[*pos + 3];
            *pos += 4;
            let res = [d0.wrapping_add(d1), d1, d2.wrapping_add(d1), d3];
            for c in 0..4 {
                let l = if px > 0 { bgra_mut[p - 4 + c] } else { 0 };
                let t = if py > 0 {
                    bgra_mut[prev_row + px * 4 + c]
                } else {
                    0
                };
                let tl = if px > 0 && py > 0 {
                    bgra_mut[prev_row + (px - 1) * 4 + c]
                } else {
                    0
                };
                bgra_mut[p + c] = med_predict(l, t, tl).wrapping_add(res[c]);
            }
        }
    }
    Ok(())
}

#[inline]
fn unzigzag_u8(u: u8) -> i8 {
    ((u >> 1) ^ 0u8.wrapping_sub(u & 1)) as i8
}

struct RiceBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> RiceBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, need: u32) -> Result<()> {
        while self.bits < need {
            if self.byte_pos >= self.data.len() {
                bail!("unexpected EOF reading lossless residual bitstream");
            }
            self.acc = (self.acc << 8) | (self.data[self.byte_pos] as u64);
            self.byte_pos += 1;
            self.bits += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Result<u32> {
        if count == 0 {
            return Ok(0);
        }
        self.ensure_bits(count)?;
        self.bits -= count;
        let mask = (1u64 << count) - 1;
        Ok(((self.acc >> self.bits) & mask) as u32)
    }

    #[inline]
    fn read_rice(&mut self, k: u8) -> Result<u8> {
        let mut q = 0u32;
        loop {
            let bit = self.read_bits(1)?;
            if bit == 1 {
                break;
            }
            q += 1;
            if q > RICE_MAX_UNARY {
                bail!("invalid Rice unary prefix in lossless residual");
            }
        }
        if q < RICE_MAX_UNARY {
            let rem = self.read_bits(k as u32)?;
            Ok(((q << k) | rem) as u8)
        } else {
            Ok(self.read_bits(8)? as u8)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_lossless_residual_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    use_subtract_green: bool,
    bgra_mut: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<()> {
    if *pos + 4 > raw.len() {
        bail!("unexpected EOF reading lossless residual header");
    }
    let nonzero_mask = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]);
    let bitstream_len = u16::from_le_bytes([raw[*pos + 2], raw[*pos + 3]]) as usize;
    *pos += 4;

    let tw_u = tw as usize;
    let th_u = th as usize;
    let sb_cols = tw_u.div_ceil(16);
    let sb_rows = th_u.div_ceil(16);
    let num_sbs = sb_cols * sb_rows;
    if num_sbs < 16 && (nonzero_mask >> num_sbs) != 0 {
        bail!("lossless residual nonzero_mask sets bits beyond {num_sbs} sub-blocks");
    }
    if nonzero_mask == 0 && bitstream_len != 0 {
        bail!("non-empty bitstream with zero nonzero_mask in lossless residual");
    }
    if *pos + bitstream_len > raw.len() {
        bail!("unexpected EOF reading lossless residual payload");
    }
    let bitstream = &raw[*pos..*pos + bitstream_len];
    *pos += bitstream_len;

    let stride = fb_w as usize * 4;
    let channels = if has_alpha { 4usize } else { 3usize };
    let mut br = RiceBitReader::new(bitstream);

    for sby in 0..sb_rows {
        let py0 = sby * 16;
        let py1 = (py0 + 16).min(th_u);
        for sbx in 0..sb_cols {
            let sb_idx = sby * sb_cols + sbx;
            let px0 = sbx * 16;
            let px1 = (px0 + 16).min(tw_u);
            if (nonzero_mask & (1u16 << sb_idx)) == 0 {
                if !has_alpha {
                    for py in py0..py1 {
                        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                        for px in px0..px1 {
                            bgra_mut[row_off + px * 4 + 3] = 255;
                        }
                    }
                }
            } else {
                let k = br.read_bits(3)? as u8;
                if k > 5 {
                    bail!("invalid sub-block Rice parameter k={k} in lossless residual");
                }
                for py in py0..py1 {
                    let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
                    for px in px0..px1 {
                        let p = row_off + px * 4;
                        if use_subtract_green {
                            let d0 = unzigzag_u8(br.read_rice(k)?) as u8;
                            let d1 = unzigzag_u8(br.read_rice(k)?) as u8;
                            let d2 = unzigzag_u8(br.read_rice(k)?) as u8;
                            bgra_mut[p] = bgra_mut[p].wrapping_add(d0.wrapping_add(d1));
                            bgra_mut[p + 1] = bgra_mut[p + 1].wrapping_add(d1);
                            bgra_mut[p + 2] = bgra_mut[p + 2].wrapping_add(d2.wrapping_add(d1));
                            if has_alpha {
                                let d3 = unzigzag_u8(br.read_rice(k)?) as u8;
                                bgra_mut[p + 3] = bgra_mut[p + 3].wrapping_add(d3);
                            } else {
                                bgra_mut[p + 3] = 255;
                            }
                        } else {
                            for c in 0..channels {
                                let u = br.read_rice(k)?;
                                let d = unzigzag_u8(u) as u8;
                                bgra_mut[p + c] = bgra_mut[p + c].wrapping_add(d);
                            }
                            if !has_alpha {
                                bgra_mut[p + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
