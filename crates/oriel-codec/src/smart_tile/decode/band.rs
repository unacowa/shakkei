//! Decoding the bands of tile rows of a packet cut into chunks, each by itself.

use anyhow::{bail, Result};

use crate::pool;
use crate::smart_tile::compression::decompress_single_lz4_or_rans;
use crate::smart_tile::decode::dct::DctDecodeScratch;
use crate::smart_tile::decode::tile::{PacketTiles, TileAt, TileDone, TileMode, TileReader};
use crate::smart_tile::format::{
    MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA,
    MODE_FLAG_ALPHA, MODE_FLAG_SUBBLOCK_MASK, MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::pixels::copy_tile_from_prev;
use crate::smart_tile::rans::ChunkCompSpan;

/// Whether every chunk holds tile rows of its own, `num_tiles` tiles in all, so that they can be
/// decoded at the same time.
pub(super) fn chunks_are_bands(
    chunks: &[ChunkCompSpan],
    rows: usize,
    num_tiles: usize,
    header_end: usize,
) -> bool {
    let mut tiles = 0usize;
    let mut last_row = 0usize;
    for chunk in chunks {
        let (start, end) = (chunk.ty_start as usize, chunk.ty_end as usize);
        if chunk.tile_count == 0 || start >= end || end > rows || start < last_row {
            return false;
        }
        last_row = end;
        tiles += chunk.tile_count as usize;
    }
    num_tiles >= 64 && header_end <= chunks[0].orig_len && tiles == num_tiles
}

/// Decompress and decode every chunk on a thread of its own. `packet.raw` holds only the first
/// chunk, whose tiles start at `header_end`.
pub(super) fn decode_bands(
    chunks: &[ChunkCompSpan],
    header_end: usize,
    packet: PacketTiles,
    prev: &[u8],
    bgra: &mut [u8],
    scratches: &mut Vec<Box<DctDecodeScratch>>,
) -> Result<Vec<TileDone>> {
    let (width, height) = packet.size;
    let stride = width as usize * 4;
    if scratches.len() < chunks.len() {
        scratches.resize_with(chunks.len(), Default::default);
    }
    let slots: Vec<_> = chunks.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let mut rest = bgra;
    let mut y = 0usize;
    let jobs: Vec<_> = chunks
        .iter()
        .enumerate()
        .zip(scratches)
        .zip(&slots)
        .map(|(((i, chunk), sc), slot)| {
            let top = chunk.ty_start as usize * TILE_SIZE as usize;
            let bottom = (chunk.ty_end as usize * TILE_SIZE as usize).min(height as usize);
            let (_, after) = std::mem::take(&mut rest).split_at_mut((top - y) * stride);
            let (band, after) = after.split_at_mut((bottom - top) * stride);
            rest = after;
            y = bottom;
            move || {
                let mut decode = |raw: &[u8]| {
                    let packet = PacketTiles { raw, ..packet };
                    let rows = u32::from(chunk.ty_start)..u32::from(chunk.ty_end);
                    decode_band(packet, chunk.tile_count as usize, rows, prev, band, sc)
                };
                // The first chunk is decompressed already. The others are decoded while they are
                // still in the cache of the thread that decompressed them.
                let result = if i == 0 {
                    decode(&packet.raw[header_end..])
                } else {
                    decompress_chunk(chunk).and_then(|raw| decode(&raw))
                };
                *slot.lock().unwrap() = Some(result);
            }
        })
        .collect();
    pool::par_run_scoped(jobs);

    let mut done = Vec::new();
    for slot in slots {
        done.extend(slot.into_inner().unwrap().unwrap()?);
    }
    Ok(done)
}

pub(super) fn decompress_chunk(chunk: &ChunkCompSpan) -> Result<Vec<u8>> {
    let raw = decompress_single_lz4_or_rans(chunk.comp, chunk.orig_len)?;
    if raw.len() != chunk.orig_len {
        let expected = chunk.orig_len;
        bail!("chunk decoded to {} bytes, expected {expected}", raw.len());
    }
    Ok(raw)
}

/// Decode the tiles of `packet.raw`, all of them in `rows`, into `band`, which holds just those
/// rows. Only the modes that the GPU encoder writes are allowed.
pub(super) fn decode_band(
    packet: PacketTiles,
    tile_count: usize,
    rows: std::ops::Range<u32>,
    prev: &[u8],
    band: &mut [u8],
    sc: &mut DctDecodeScratch,
) -> Result<Vec<TileDone>> {
    let mut reader = TileReader::new(packet, 0);
    let mut done = Vec::with_capacity(tile_count);
    for _ in 0..tile_count {
        let Some(((tx, ty), mode)) = reader.tile_header() else {
            bail!("unexpected EOF reading chunked SmartTile tile header");
        };
        if !rows.contains(&ty) {
            let (start, end) = (rows.start, rows.end);
            bail!("chunked SmartTile ({tx}, {ty}) outside band rows {start}..{end}");
        }
        let at = TileAt::new((tx, ty), packet.size, rows.start * TILE_SIZE)?;
        if mode & (MODE_FLAG_ALPHA | MODE_FLAG_SUBBLOCK_MASK) != 0 {
            bail!("unsupported flag in chunked GPU batch tile mode: {mode:#x}");
        }
        let mode = TileMode::new(mode);
        if mode.spectral_hf {
            let mode = mode.bits;
            bail!("unsupported spectral HF flag in chunked GPU batch tile mode: {mode:#x}");
        }
        let mode = mode.check()?;
        let mut mvs = None;
        match mode.base {
            MODE_MV_SKIP if !mode.moved() => {
                let (sx, sy) = reader.frame_mv_source(at)?;
                let TileAt {
                    x0, top, tw, th, ..
                } = at;
                copy_tile_from_prev(prev, band, packet.size.0, sx, sy, x0, top, tw, th);
            }
            MODE_DCT_INTRA | MODE_DCT_SCC_INTRA | MODE_DCT_HALF_INTRA | MODE_DCT_QUARTER_INTRA
                if !mode.moved() =>
            {
                mvs = reader.dct_tile(mode, at, prev, band, sc)?;
            }
            MODE_DCT_INTER | MODE_DCT_SCC_INTER | MODE_DCT_HALF_INTER | MODE_DCT_QUARTER_INTER => {
                mvs = reader.dct_tile(mode, at, prev, band, sc)?;
            }
            _ => bail!(
                "unsupported mode in chunked GPU batch tile: {:#x}",
                mode.bits
            ),
        }
        done.push(TileDone {
            at,
            video_scale: mode.video_scale(),
            mvs,
        });
    }
    let left = packet.raw.len() - reader.pos;
    if left != 0 {
        bail!("chunked SmartTile band has {left} trailing byte(s) after {tile_count} tile(s)");
    }
    Ok(done)
}
