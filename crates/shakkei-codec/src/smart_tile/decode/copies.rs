//! Decoding tiles straight into the frame that is shown, while the reference catches up.

use anyhow::{bail, Result};

use crate::pool;
use crate::smart_tile::color::{
    bgra_tile_to_alpha, bgra_tile_to_ycbcr420, ycbcr420_to_bgra_tile_masked,
};
use crate::smart_tile::decode::band::decode_band;
use crate::smart_tile::decode::dct::{DctDecodeScratch, PlanePair};
use crate::smart_tile::decode::plane::{decode_plane_masked, read_coeff};
use crate::smart_tile::decode::tile::PacketTiles;
use crate::smart_tile::format::{
    MODE_DCT_INTER, MODE_DCT_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA, MODE_FLAG_MV,
    PLANE_MODE_CBP, PLANE_MODE_DENSE, PLANE_MODE_ZERO, TILE_SIZE,
};
use crate::smart_tile::pixels::{copy_bytes, outgrows_cache, sync_stale_tiles};
use crate::smart_tile::planes::Grid;

/// Read the mask of a tile that only changes in some of its 16x16 blocks.
fn read_subblock_mask(raw: &[u8], pos: &mut usize, tw: u32, th: u32) -> Result<u16> {
    if *pos + 2 > raw.len() {
        bail!("unexpected EOF reading MODE_FLAG_SUBBLOCK_MASK dirty_mask");
    }
    let dirty_mask = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]);
    *pos += 2;
    let num_sbs = (tw as usize).div_ceil(16) * (th as usize).div_ceil(16);
    if dirty_mask == 0 {
        bail!("MODE_FLAG_SUBBLOCK_MASK with zero dirty_mask");
    }
    if num_sbs < 16 && (dirty_mask >> num_sbs) != 0 {
        bail!("MODE_FLAG_SUBBLOCK_MASK dirty_mask sets bits beyond {num_sbs} sub-blocks");
    }
    Ok(dirty_mask)
}

/// Move `pos` past one block of zero runs and coefficients.
fn skip_dct_block(raw: &[u8], pos: &mut usize) -> Result<()> {
    read_coeff(raw, pos)?;
    let mut zi = 1usize;
    while zi < 64 {
        let Some(&tok) = raw.get(*pos) else {
            bail!("unexpected EOF reading DCT RLE token");
        };
        *pos += 1;
        if tok == 0 {
            break;
        }
        zi += tok as usize;
        if zi > 64 {
            bail!("DCT RLE run overflow");
        }
        read_coeff(raw, pos)?;
    }
    Ok(())
}

/// The position after a DCT tile of `mode` whose contents start at `pos`, if
/// `decode_band` can decode it by itself. `None` too for a malformed one, to be
/// reported by whoever decodes it.
pub(super) fn end_of_batch_tile(
    raw: &[u8],
    mut pos: usize,
    mode: u8,
    has_tile_aq: bool,
    tw: u32,
    th: u32,
) -> Option<usize> {
    pos += match mode & !MODE_FLAG_MV {
        MODE_DCT_INTRA if mode & MODE_FLAG_MV == 0 => usize::from(has_tile_aq),
        MODE_DCT_INTER => usize::from(has_tile_aq),
        MODE_DCT_SCC_INTRA if mode & MODE_FLAG_MV == 0 => 2,
        MODE_DCT_SCC_INTER => 2,
        _ => return None,
    };
    let blocks = |w: u32, h: u32| w.div_ceil(8) as usize * h.div_ceil(8) as usize;
    let chroma = blocks(tw.div_ceil(2), th.div_ceil(2));
    for count in [blocks(tw, th), chroma, chroma] {
        let plane_mode = *raw.get(pos)?;
        pos += 1;
        let coded = match plane_mode {
            PLANE_MODE_ZERO => 0,
            PLANE_MODE_DENSE => count,
            PLANE_MODE_CBP => {
                let mask = raw.get(pos..pos + count.div_ceil(8))?;
                pos += mask.len();
                mask.iter().map(|b| b.count_ones() as usize).sum()
            }
            _ => return None,
        };
        for _ in 0..coded {
            skip_dct_block(raw, &mut pos).ok()?;
        }
    }
    Some(pos)
}

/// Move `pos` past a tile that `decode_masked_tile` would decode.
pub(super) fn skip_masked_tile(
    raw: &[u8],
    pos: &mut usize,
    has_alpha: bool,
    tw: u32,
    th: u32,
) -> Result<()> {
    let dirty_mask = read_subblock_mask(raw, pos, tw, th)?;
    let sb_cols = (tw as usize).div_ceil(16);
    // 8x8 blocks of the luma, both chroma and the alpha planes.
    let luma = ((tw as usize).div_ceil(8), (th as usize).div_ceil(8), 1);
    let chroma = (
        (tw as usize).div_ceil(2).div_ceil(8),
        (th as usize).div_ceil(2).div_ceil(8),
        0,
    );
    let planes = [luma, chroma, chroma, luma];
    for (blocks_x, blocks_y, shift) in planes.into_iter().take(3 + usize::from(has_alpha)) {
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let sb_idx = (by >> shift) * sb_cols + (bx >> shift);
                if dirty_mask & (1u16 << sb_idx) == 0 {
                    continue;
                }
                skip_dct_block(raw, pos)?;
            }
        }
    }
    Ok(())
}

/// Decode a tile that only changes in some of its 16x16 blocks, on top of what `bgra` holds.
pub(super) fn decode_masked_tile(
    raw: &[u8],
    pos: &mut usize,
    quant: (&[i32; 64], &[i32; 64]),
    has_alpha: bool,
    bgra: &mut [u8],
    width: u32,
    (x0, y0, tw, th): (u32, u32, u32, u32),
    sc: &mut DctDecodeScratch,
) -> Result<()> {
    let mask = read_subblock_mask(raw, pos, tw, th)?;
    let PlanePair { refs, recon } = &mut sc.full;
    let (y, cb, cr) = (&mut refs.y, &mut refs.cb, &mut refs.cr);
    bgra_tile_to_ycbcr420(bgra, width, x0, y0, tw, th, y, cb, cr);
    if has_alpha {
        bgra_tile_to_alpha(bgra, width, x0, y0, tw, th, &mut refs.a);
    }
    let sb_cols = (tw as usize).div_ceil(16);
    let layout = Grid::new(tw, th, 1).planes(quant);
    let planes = refs.all().into_iter().zip(recon.all_mut());
    for (((before, out), (blocks, quant)), is_chroma) in planes
        .zip(layout)
        .zip([false, true, true, false])
        .take(3 + usize::from(has_alpha))
    {
        decode_plane_masked(
            raw, pos, before, out, blocks.dim, blocks.x, blocks.y, sb_cols, is_chroma, mask, quant,
        )?;
    }
    let alpha = has_alpha.then_some(&recon.a);
    let (y, cb, cr) = (&recon.y, &recon.cb, &recon.cr);
    ycbcr420_to_bgra_tile_masked(y, cb, cr, alpha, bgra, width, x0, y0, tw, th, mask);
    Ok(())
}

/// More threads than this copy no faster: the memory is what they wait for, each of them
/// spending CPU time on it.
const MAX_COPIERS: usize = 2;

/// Tiles of a frame decoded into another framebuffer than the one before it (`prev`), and what
/// they still need from there. Copying them all at the end takes one pass over the frame, which
/// the codec pool can share.
#[derive(Default)]
pub(super) struct PendingTiles {
    /// Empty when the frame is decoded in place.
    pub(super) tiles: Vec<PendingTile>,
    pub(super) mv: (i32, i32),
    /// Tiles to decode on top, and where in the packet they start.
    pub(super) later: Vec<(usize, usize, LaterTile)>,
}

#[derive(Clone, Copy)]
pub(super) enum LaterTile {
    /// For `decode_masked_tile`, from its mask on.
    Masked { has_alpha: bool },
    /// For `decode_band`, from its header on.
    Batch { end: usize },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingTile {
    Unchanged,
    Moved,
    /// Unchanged, except for what `PendingTiles::later` adds.
    Later,
    /// What `PendingTiles::later` holds for it replaces all of it, without reading it.
    Replaced,
    Done,
}

impl PendingTiles {
    /// Copy what the tiles of one row in `band` need, starting with tile `first`.
    fn copy_row(
        &self,
        band: &mut [u8],
        prev: &[u8],
        tiles: std::ops::Range<usize>,
        cols: usize,
        stride: usize,
        bypass: bool,
    ) {
        let tile = TILE_SIZE as usize;
        let top = tiles.start / cols * tile;
        let first = tiles.start % cols;
        let states = &self.tiles[tiles];
        for (py, row) in band.chunks_exact_mut(stride).enumerate() {
            let mut x = first;
            for run in states.chunk_by(|a, b| a == b) {
                let (from, to) = (x * tile * 4, ((x + run.len()) * tile * 4).min(stride));
                x += run.len();
                let (dx, dy) = match run[0] {
                    PendingTile::Unchanged | PendingTile::Later => (0, 0),
                    PendingTile::Moved => self.mv,
                    PendingTile::Replaced | PendingTile::Done => continue,
                };
                let src = (top + py) as isize * stride as isize + from as isize
                    - dy as isize * stride as isize
                    - dx as isize * 4;
                let src = src as usize;
                copy_bytes(&mut row[from..to], &prev[src..src + to - from], bypass);
            }
        }
    }

    /// Bring one tile up to date before it is decoded on top.
    pub(super) fn finish_tile(
        &mut self,
        bgra: &mut [u8],
        prev: &[u8],
        tidx: usize,
        cols: usize,
        stride: usize,
    ) {
        if self.tiles.get(tidx).is_none_or(|&t| t == PendingTile::Done) {
            return;
        }
        let band = TILE_SIZE as usize * stride;
        let top = tidx / cols * band;
        let end = (top + band).min(bgra.len());
        self.copy_row(
            &mut bgra[top..end],
            prev,
            tidx..tidx + 1,
            cols,
            stride,
            false,
        );
        self.tiles[tidx] = PendingTile::Done;
    }

    /// Bring all tiles up to date; from here on the frame is decoded in place. `copy`, if any,
    /// becomes a copy of the frame, from which only its `stale` tiles differ.
    pub(super) fn finish(
        &mut self,
        bgra: &mut [u8],
        prev: &[u8],
        packet: PacketTiles,
        copy: Option<(&mut Vec<u8>, &mut Vec<bool>)>,
    ) -> Result<()> {
        let (width, height) = packet.size;
        if self.tiles.is_empty() {
            if let Some((copy, stale)) = copy {
                sync_stale_tiles(copy, bgra, stale, width, height);
            }
            return Ok(());
        }
        let cols = packet.cols();
        let stride = width as usize * 4;
        let band_bytes = TILE_SIZE as usize * stride;
        let result = std::sync::Mutex::new(Ok(()));
        let failed = &result;
        // Most of a frame that moves is stale.
        let mut copies = copy.map(|(copy, stale)| {
            stale.clear();
            stale.resize(self.tiles.len(), false);
            copy.chunks_mut(band_bytes)
        });
        let mut decodes = vec![false; bgra.len().div_ceil(band_bytes)];
        for (tidx, ..) in &self.later {
            decodes[tidx / cols] = true;
        }
        let bypass = outgrows_cache(bgra.len());
        let this = &*self;
        let finish_band = |(ty, band, copy): (usize, &mut [u8], Option<&mut [u8]>)| {
            // What is read again right away is better kept in the cache.
            let once = bypass && copy.is_none() && !decodes[ty];
            this.copy_row(band, prev, ty * cols..(ty + 1) * cols, cols, stride, once);
            for &(tidx, pos, kind) in &this.later {
                if tidx / cols == ty {
                    let decoded = decode_later_tile(packet, prev, band, tidx, pos, kind);
                    if decoded.is_err() {
                        *failed.lock().unwrap() = decoded;
                    }
                }
            }
            if let Some(copy) = copy {
                copy_bytes(copy, band, bypass);
            }
        };
        let bands = bgra.chunks_mut(band_bytes).enumerate().map(|(ty, band)| {
            let copy = copies.as_mut().and_then(|c| c.next());
            (ty, band, copy)
        });
        let (decoding, copying): (Vec<_>, Vec<_>) = bands.partition(|&(ty, ..)| decodes[ty]);
        let copiers = copying.len().min(MAX_COPIERS);
        let copying = std::sync::Mutex::new(copying.into_iter());
        let (finish_band, copying) = (&finish_band, &copying);
        // Each job takes the band that is its own, or those that are left to copy.
        let own = decoding.into_iter().map(Some);
        let jobs = std::iter::repeat_with(|| None)
            .take(copiers)
            .chain(own)
            .map(|own| {
                move || {
                    if let Some(band) = own {
                        return finish_band(band);
                    }
                    loop {
                        let next = copying.lock().unwrap().next();
                        let Some(band) = next else {
                            return;
                        };
                        finish_band(band);
                    }
                }
            })
            .collect();
        pool::par_run_scoped(jobs);
        self.tiles.clear();
        self.later.clear();
        result.into_inner().unwrap()
    }
}

/// Decode one tile into `band`, its row of tiles.
fn decode_later_tile(
    packet: PacketTiles,
    prev: &[u8],
    band: &mut [u8],
    tidx: usize,
    mut pos: usize,
    kind: LaterTile,
) -> Result<()> {
    let (width, height) = packet.size;
    let cols = packet.cols();
    let (tx, ty) = ((tidx % cols) as u32, (tidx / cols) as u32);
    let (x0, y0) = (tx * TILE_SIZE, ty * TILE_SIZE);
    let (raw, quant) = (packet.raw, packet.quant);
    DECODE_SCRATCH.with_borrow_mut(|sc| match kind {
        LaterTile::Masked { has_alpha } => {
            let tw = (width - x0).min(TILE_SIZE);
            let th = (height - y0).min(TILE_SIZE);
            let at = (x0, 0, tw, th);
            decode_masked_tile(raw, &mut pos, quant, has_alpha, band, width, at, sc)
        }
        LaterTile::Batch { end } => {
            let packet = PacketTiles {
                raw: &raw[pos..end],
                ..packet
            };
            decode_band(packet, 1, ty..ty + 1, prev, band, sc).map(|_| ())
        }
    })
}

thread_local! {
    /// For the codec pool's threads, which stay.
    static DECODE_SCRATCH: std::cell::RefCell<Box<DctDecodeScratch>> = std::cell::RefCell::default();
}
