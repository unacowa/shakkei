//! Decoding the tiles of a packet one after another.

use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::decode::copies::{
    decode_masked_tile, end_of_batch_tile, skip_masked_tile, LaterTile, PendingTile, PendingTiles,
};
use crate::smart_tile::decode::lossless::{
    decode_lossless_med_tile, decode_lossless_residual_tile,
};
use crate::smart_tile::decode::screen::{
    decode_intrabc_tile, decode_palette_tile, decode_solid_tile, decode_text_ramp_tile,
};
use crate::smart_tile::decode::tile::{PacketTiles, TileAt, TileDone, TileMode, TileReader};
use crate::smart_tile::decode::{Changes, SmartTileDecoder};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, MODE_DCT_HALF_INTER, MODE_DCT_HALF_INTRA, MODE_DCT_INTER,
    MODE_DCT_INTRA, MODE_DCT_QUARTER_INTER, MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTER,
    MODE_DCT_SCC_INTRA, MODE_INTRABC, MODE_LOSSLESS_RAW, MODE_LOSSLESS_RESIDUAL, MODE_LOSSLESS_XOR,
    MODE_MV_SKIP, MODE_PALETTE, MODE_SOLID, MODE_TEXT_RAMP,
};
use crate::smart_tile::pixels::{copy_tile_from_prev, xor_decode_row};

impl SmartTileDecoder {
    /// Decode the `num_tiles` tiles that start at `pos`, up to the end of the packet.
    pub(super) fn decode_tiles(
        &mut self,
        packet: PacketTiles,
        pos: usize,
        num_tiles: usize,
        pending: &mut PendingTiles,
        changes: &mut Changes,
    ) -> Result<()> {
        let mut reader = TileReader::new(packet, pos);
        let mut row_cache = RowColorCache::new();
        for _ in 0..num_tiles {
            let Some(((tx, ty), mode)) = reader.tile_header() else {
                bail!("unexpected EOF reading SmartTile tile header");
            };
            row_cache.advance_tile(tx, ty);
            let at = TileAt::new((tx, ty), packet.size, 0)?;
            let mode = TileMode::new(mode).check()?;
            let tile = self.decode_tile(&mut reader, mode, at, pending, &mut row_cache, changes)?;
            self.tile_done(tile, packet, changes);
        }
        let left = packet.raw.len() - reader.pos;
        if left != 0 {
            bail!("SmartTile packet has {left} trailing byte(s) after {num_tiles} tile(s)");
        }
        Ok(())
    }

    fn decode_tile(
        &mut self,
        reader: &mut TileReader,
        mode: TileMode,
        at: TileAt,
        pending: &mut PendingTiles,
        row_cache: &mut RowColorCache,
        changes: &Changes,
    ) -> Result<TileDone> {
        let packet = reader.packet;
        let raw = packet.raw;
        let (width, height) = packet.size;
        let TileAt { x0, y0, tw, th, .. } = at;
        let cols = packet.cols();
        let tidx = at.ty as usize * cols + at.tx as usize;
        let spectral = mode.spectral_base || mode.spectral_hf;
        let mut done = TileDone {
            at,
            video_scale: if packet.chroma_444 {
                0
            } else {
                mode.video_scale()
            },
            mvs: None,
            moved: mode.bits == MODE_MV_SKIP,
        };
        let bgra = Arc::make_mut(&mut self.bgra).as_mut_slice();
        let prev = self.old.prev();
        let spectral_state = if mode.spectral_base {
            None
        } else {
            self.spectral_cache.remove(&tidx)
        };

        let is_later = matches!(
            pending.tiles.get(tidx),
            Some(PendingTile::Later | PendingTile::Replaced)
        );
        if mode.base == MODE_INTRABC || is_later {
            // Reads other tiles, or the tile came before.
            pending.finish(bgra, prev, packet, None)?;
        } else if !pending.tiles.is_empty() {
            let batch_end = (!packet.chroma_444)
                .then(|| end_of_batch_tile(raw, reader.pos, mode.bits, packet.has_tile_aq, tw, th));
            if let Some(end) = batch_end.flatten() {
                let start = reader.pos - 5;
                // Without a motion vector, it is predicted from what it holds.
                pending.tiles[tidx] = if mode.is_inter() && !mode.moved() {
                    PendingTile::Later
                } else {
                    PendingTile::Replaced
                };
                pending.later.push((tidx, start, LaterTile::Batch { end }));
                reader.pos = end;
                return Ok(done);
            }
            if mode.cache_hit || mode.is_of_known_rows() {
                pending.tiles[tidx] = PendingTile::Done;
            } else if mode.base != MODE_MV_SKIP && !mode.masked {
                pending.finish_tile(bgra, prev, tidx, cols, width as usize * 4);
            }
        }

        let (x0, y0, tw, th) = if mode.is_partly_moved() {
            reader.partly_moved_tile(at, prev, bgra)?
        } else {
            (x0, y0, tw, th)
        };
        let pos = &mut reader.pos;
        let alpha = mode.has_alpha;
        let scratch = &mut self.dct_scratch;
        match mode.base {
            MODE_DCT_INTER if mode.masked => {
                if let Some(tile) = pending.tiles.get_mut(tidx) {
                    let start = *pos;
                    skip_masked_tile(raw, pos, alpha, tw, th)?;
                    *tile = PendingTile::Later;
                    let later = LaterTile::Masked { has_alpha: alpha };
                    pending.later.push((tidx, start, later));
                } else {
                    let sc = scratch.get_or_insert_default();
                    let at = (x0, y0, tw, th);
                    decode_masked_tile(raw, pos, packet.quant, alpha, bgra, width, at, sc)?;
                }
            }
            MODE_DCT_INTER | MODE_DCT_SCC_INTER | MODE_DCT_HALF_INTER | MODE_DCT_QUARTER_INTER => {
                let sc = scratch.get_or_insert_default();
                done.mvs = reader.dct_tile(mode, at, prev, bgra, sc)?;
            }
            _ if mode.is_of_known_rows() => {
                reader.known_rows_tile(at, prev, self.kept_rows.as_ref(), bgra)?;
            }
            // The other modes need no other frame.
            _ if mode.moved() && !mode.is_partly_moved() => {
                bail!("unknown SmartTile mode: {}", mode.bits)
            }
            MODE_DCT_INTRA | MODE_DCT_SCC_INTRA if spectral => {
                let is_scc = mode.base == MODE_DCT_SCC_INTRA;
                let sc = scratch.get_or_insert_default();
                if mode.spectral_base {
                    let state = reader.spectral_base_tile(at, is_scc, bgra, sc)?;
                    self.spectral_cache.insert(tidx, state);
                } else {
                    reader.spectral_hf_tile(at, is_scc, spectral_state, bgra, sc)?;
                }
                if packet.chroma_444 {
                    bail!("invalid SmartTile spectral mode combined with FLAG_CHROMA_444");
                }
            }
            MODE_DCT_INTRA | MODE_DCT_SCC_INTRA | MODE_DCT_HALF_INTRA | MODE_DCT_QUARTER_INTRA => {
                let sc = scratch.get_or_insert_default();
                reader.dct_tile(mode, at, prev, bgra, sc)?;
            }
            MODE_LOSSLESS_RESIDUAL => {
                let green = mode.subtract_green;
                decode_lossless_residual_tile(raw, pos, alpha, green, bgra, width, x0, y0, tw, th)?;
            }
            MODE_SOLID => {
                decode_solid_tile(raw, pos, alpha, row_cache, bgra, width, x0, y0, tw, th)?;
            }
            MODE_PALETTE => {
                decode_palette_tile(raw, pos, alpha, row_cache, bgra, width, x0, y0, tw, th)?;
            }
            MODE_INTRABC => {
                let decoded = &changes.decoded;
                decode_intrabc_tile(
                    raw, pos, alpha, decoded, cols, bgra, width, height, x0, y0, tw, th,
                )?;
            }
            // The modes below have no alpha of their own.
            _ if alpha => bail!("unknown SmartTile mode: {}", mode.bits),
            MODE_LOSSLESS_RAW if mode.lossless_med => {
                decode_lossless_med_tile(raw, pos, bgra, width, x0, y0, tw, th)?;
            }
            MODE_LOSSLESS_RAW | MODE_LOSSLESS_XOR => {
                let xor = mode.base == MODE_LOSSLESS_XOR;
                let row_bytes = tw as usize * 4;
                let Some(data) = raw.get(*pos..*pos + row_bytes * th as usize) else {
                    let what = if xor { "XOR" } else { "raw" };
                    bail!("unexpected EOF reading lossless {what} tile");
                };
                *pos += data.len();
                let rows = bgra[y0 as usize * width as usize * 4..].chunks_mut(width as usize * 4);
                for (row, data) in rows.zip(data.chunks_exact(row_bytes)) {
                    let row = &mut row[x0 as usize * 4..][..row_bytes];
                    if xor {
                        xor_decode_row(row, data);
                    } else {
                        row.copy_from_slice(data);
                    }
                }
            }
            MODE_MV_SKIP if mode.cache_hit => {
                if !at.is_full() {
                    bail!("MODE_FLAG_CACHE_HIT requires full 64x64 tile, got {tw}x{th}");
                }
                let slot = raw[*pos..]
                    .first_chunk()
                    .context("unexpected EOF reading SmartTile cache hit slot")?;
                *pos += 2;
                let slot = u16::from_le_bytes(*slot);
                self.tile_cache.copy_slot_to_fb(slot, bgra, width, x0, y0)?;
            }
            MODE_MV_SKIP => {
                let (sx, sy) = reader.frame_mv_source(at)?;
                match pending.tiles.get_mut(tidx) {
                    Some(tile) if *tile != PendingTile::Done => *tile = PendingTile::Moved,
                    _ => copy_tile_from_prev(prev, bgra, width, sx, sy, x0, y0, tw, th),
                }
            }
            MODE_TEXT_RAMP => {
                decode_text_ramp_tile(raw, pos, row_cache, bgra, width, x0, y0, tw, th)?;
            }
            _ => bail!("unknown SmartTile mode: {}", mode.bits),
        }
        if at.is_full() && !mode.moved() && is_cacheable_lossless_mode(mode.bits) {
            self.tile_cache.insert_fb(bgra, width, x0, y0, false);
        }
        Ok(done)
    }
}
