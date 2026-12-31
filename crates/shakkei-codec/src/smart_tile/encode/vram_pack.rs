//! Writing the packet of a frame encoded in video memory.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Mutex;

use crate::pool;
use crate::smart_tile::caches::{RowColorCache, TileRingCache};
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::encode::dct::{
    write_sharpened_tile, write_subblock_masked_dct_inter_tile, TileScratch,
};
use crate::smart_tile::encode::gpu_tile::{GpuTile, GpuTilePolicy, WrittenTile};
use crate::smart_tile::encode::lossless::{
    write_lossless_refinement_tile, write_lossless_tile_extracted,
};
use crate::smart_tile::encode::screen::{classify_cpu_tile, write_solid_tile, CPU_SCAN_SCC};
use crate::smart_tile::encode::spectral::EncoderSpectralTile;
use crate::smart_tile::encode::tile::{encode_tile_batch, TileBand, TileOutput, TilePolicy};
use crate::smart_tile::encode::track::{TileFidelity, TileTrack, MOTION_STREAK_THRESHOLD};
use crate::smart_tile::format::{
    is_cacheable_lossless_mode, FLAG_PREV_REF, MODE_FLAG_CACHE_HIT, MODE_FLAG_LOCAL_MV,
    MODE_FLAG_MV, MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::{rans, vram};

/// Bytes of one tile that was read back.
const TILE_BYTES: usize = 64 * 64 * 4;

/// A tile to send, and what the scan found in it.
#[derive(Clone, Copy)]
pub(super) struct ScannedTile {
    pub(super) tx: usize,
    pub(super) ty: usize,
    pub(super) x0: u32,
    pub(super) y0: u32,
    pub(super) tw: u32,
    pub(super) th: u32,
    pub(super) tidx: usize,
    /// `vram::SCAN_FLAG_*`, and from bit 16 on the 16x16 blocks that changed.
    pub(super) flags: u32,
    /// The colour, if there is only one.
    pub(super) solid_px: u32,
}

impl ScannedTile {
    pub(super) fn is(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    pub(super) fn is_full(&self) -> bool {
        self.tw == TILE_SIZE && self.th == TILE_SIZE
    }

    pub(super) fn rect(&self) -> vram::TileRect {
        vram::TileRect {
            x0: self.x0,
            y0: self.y0,
            tw: self.tw,
            th: self.th,
        }
    }

    /// The 16x16 blocks that changed, if some did not.
    pub(super) fn partly_dirty(&self) -> Option<u16> {
        let mask = (self.flags >> 16) as u16;
        (mask != 0 && mask != self.all_blocks()).then_some(mask)
    }

    fn all_blocks(&self) -> u16 {
        u16::MAX >> (16 - self.tw.div_ceil(16) * self.th.div_ceil(16))
    }
}

/// What the tiles of one VRAM encode pass are packed from.
#[derive(Clone, Copy)]
pub(super) struct VramPackInput<'a> {
    /// Tiles that changed, then settled ones to sharpen, then settled ones to make exact.
    pub(super) dirty_tiles: &'a [ScannedTile],
    pub(super) num_changed: usize,
    pub(super) settled_s1_end: usize,
    pub(super) scrolls: bool,
    pub(super) cmds: &'a [vram::VramTileCmd],
    pub(super) mv_res: &'a [u32],
    pub(super) qblocks_flat: &'a [i32],
    pub(super) extract_bytes: &'a [u8],
    /// For the tiles that the GPU transformed, and for those left to the CPU.
    pub(super) gpu: GpuTilePolicy,
    pub(super) cpu: TilePolicy<'a>,
}

impl<'a> VramPackInput<'a> {
    /// The blocks to send of a tile with unchanged ones.
    fn partly_dirty(&self, tile: &ScannedTile) -> Option<u16> {
        tile.partly_dirty().filter(|_| !self.cpu.is_keyframe)
    }

    /// The tile now, and as the client has it.
    fn read_back(&self, i: usize) -> (&'a [u8], &'a [u8]) {
        let base = self.cmds[i].extract_idx as usize * 2 * TILE_BYTES;
        self.extract_bytes[base..base + 2 * TILE_BYTES].split_at(TILE_BYTES)
    }

    /// Tiles read back for the CPU use the tile cache if they are sent as a whole.
    fn may_use_tile_cache(&self, i: usize) -> bool {
        let (tile, cmd, mv) = (&self.dirty_tiles[i], &self.cmds[i], self.mv_res[i]);
        if cmd.extract_idx == u32::MAX
            || mv & (vram::MV_RESULT_SKIP | vram::MV_RESULT_KNOWN_ROWS) != 0
        {
            false
        } else if cmd.flags & vram::CMD_FLAG_PARTLY_MOVED != 0 {
            let [_, _, w, h] = vram::new_part(mv);
            (w, h) == (tile.tw, tile.th)
        } else {
            cmd.flags & vram::CMD_FLAG_WANTS_LOSSY == 0 || self.partly_dirty(tile).is_none()
        }
    }

    /// What a tile is that only moved with the frame, exactly or nearly.
    fn moved_fidelity(&self, i: usize) -> TileFidelity {
        if self.mv_res[i] & vram::MV_RESULT_NEAR_SKIP == 0 {
            TileFidelity::Lossless
        } else if self.cmds[i].flags & vram::CMD_FLAG_JUST_MOVE != 0 {
            // Still blurred: a later frame has to sharpen it.
            TileFidelity::HalfDct { scc: true }
        } else {
            TileFidelity::TextRamp
        }
    }

    fn write_gpu_tile(&self, i: usize, out: &mut Vec<u8>) -> WrittenTile {
        let (tile, cmd) = (&self.dirty_tiles[i], &self.cmds[i]);
        let [mv_flag, dx, dy, _] = self.mv_res[i].to_le_bytes();
        let tile = GpuTile {
            words: &self.qblocks_flat[cmd.q_word_offset as usize..],
            size: (tile.tw, tile.th),
            mv_flag,
            local_mv: (dx as i8, dy as i8),
            scc_hint: (cmd.flags & vram::CMD_FLAG_SCC) != 0,
            full_res: (cmd.flags & vram::CMD_FLAG_FORCE_FULLRES) != 0,
        };
        tile.write(self.gpu, out)
    }
}

/// The packet so far, and what the VRAM reference has to learn from it.
#[derive(Default)]
pub(super) struct PackOutput {
    pub(super) tiles: TileOutput,
    /// CPU-reconstructed tiles to copy back into the VRAM reference.
    pub(super) scatter_rects: Vec<vram::TileRect>,
    pub(super) scatter_pixels: Vec<u8>,
}

/// Pack a pass whose tiles were all transformed on the GPU as a chunked packet, each chunk with
/// rows of tiles of its own, packed and compressed on the codec pool. `out` holds the header.
/// Returns `None` (nothing done) if the tiles are all in one row.
pub(super) fn pack_vram_chunks(
    input: &VramPackInput<'_>,
    tiles: &mut [TileTrack],
    spectral: &mut HashMap<usize, EncoderSpectralTile>,
    out: &mut TileOutput,
) -> Option<Vec<u8>> {
    struct Chunk {
        raw_len: usize,
        compressed: Vec<u8>,
        tracks: Vec<(TileFidelity, (i8, i8))>,
    }
    // As many rows for each chunk, of those that have any tiles.
    let mut start = 0;
    let rows: Vec<Range<usize>> = input
        .dirty_tiles
        .chunk_by(|a, b| a.ty == b.ty)
        .map(|row| {
            start += row.len();
            start - row.len()..start
        })
        .collect();
    let num_chunks = pool::codec_pool_threads().clamp(2, 6);
    let chunks: Vec<Range<usize>> = pool::split_balanced(rows.len(), num_chunks)
        .into_iter()
        .map(|(first, end)| rows[first].start..rows[end - 1].end)
        .collect();
    if chunks.len() < 2 {
        return None;
    }

    // The chunks are compressed, the first with the header, before all of them are written.
    let is_exact = |mv: u32| mv & vram::MV_RESULT_SKIP != 0 && mv & vram::MV_RESULT_NEAR_SKIP == 0;
    out.used_lossy |= !input.mv_res[..input.cmds.len()]
        .iter()
        .all(|&mv| is_exact(mv));
    out.used_local_mv |= input.cmds.iter().zip(input.mv_res).any(|(cmd, &mv)| {
        mv & vram::MV_RESULT_SKIP == 0
            && input.qblocks_flat[cmd.q_word_offset as usize] & 1 != 0
            && mv as u8 == MODE_FLAG_LOCAL_MV
    });
    if out.used_local_mv {
        out.bytes[1] |= FLAG_PREV_REF;
    }
    let (header, used_lossy) = (&out.bytes, out.used_lossy);
    let slots: Vec<Mutex<Option<Chunk>>> = chunks.iter().map(|_| Mutex::new(None)).collect();
    let jobs: Vec<_> = chunks
        .iter()
        .zip(&slots)
        .enumerate()
        .map(|(n, (range, slot))| {
            move || {
                let mut raw = Vec::with_capacity(range.len() * 2048 + 64);
                if n == 0 {
                    raw.extend_from_slice(header);
                }
                let mut tracks = Vec::with_capacity(range.len());
                for i in range.clone() {
                    let tile = &input.dirty_tiles[i];
                    raw.extend_from_slice(&(tile.tx as u16).to_le_bytes());
                    raw.extend_from_slice(&(tile.ty as u16).to_le_bytes());
                    let mv = input.mv_res[i];
                    tracks.push(if mv & vram::MV_RESULT_SKIP != 0 {
                        raw.push(MODE_MV_SKIP);
                        (input.moved_fidelity(i), (0, 0))
                    } else {
                        let written = input.write_gpu_tile(i, &mut raw);
                        (written.fidelity, written.local_mv.unwrap_or_default())
                    });
                }
                *slot.lock().unwrap() = Some(Chunk {
                    raw_len: raw.len(),
                    compressed: compress_packet_adaptive(&raw, used_lossy),
                    tracks,
                });
            }
        })
        .collect();
    pool::par_run_scoped(jobs);

    let mut total_raw = 0;
    let mut packed = Vec::with_capacity(chunks.len());
    for (range, slot) in chunks.into_iter().zip(slots) {
        let chunk = slot.into_inner().unwrap().unwrap();
        let in_chunk = &input.dirty_tiles[range];
        for (tile, (fidelity, last_mv)) in in_chunk.iter().zip(chunk.tracks) {
            spectral.remove(&tile.tidx);
            tiles[tile.tidx].fidelity = fidelity;
            tiles[tile.tidx].last_mv_hpel = last_mv;
        }
        total_raw += chunk.raw_len;
        let (first, last) = (
            in_chunk[0].ty as u16,
            in_chunk[in_chunk.len() - 1].ty as u16,
        );
        let num_tiles = in_chunk.len() as u16;
        packed.push((chunk.raw_len, chunk.compressed, num_tiles, first, last + 1));
    }
    Some(rans::assemble_chunked_packet(total_raw, &packed))
}

/// Pack every tile of the pass on the codec pool, one job per tile row, with output identical to
/// packing them in order. Returns `false` (nothing done) if the pass is small or not eligible.
pub(super) fn pack_vram_rows(
    input: &VramPackInput<'_>,
    cols: usize,
    tiles: &mut [TileTrack],
    spectral: &mut HashMap<usize, EncoderSpectralTile>,
    tile_cache: &mut TileRingCache,
    out: &mut PackOutput,
) -> bool {
    const MIN_TILES: usize = 64;
    // A row must not depend on the others. The row color cache restarts at each row, but settled
    // tiles, listed behind the changed ones, read `spectral`: they are packed in order afterwards.
    let (dirty, settled) = input.dirty_tiles.split_at(input.num_changed);
    // In the last row that may have used the color cache, they would share it.
    let last_color_row = dirty
        .iter()
        .zip(input.cmds)
        .rfind(|(_, c)| c.batch_idx == u32::MAX)
        .map(|(t, _)| t.ty);
    if dirty.len() < MIN_TILES
        || settled.iter().any(|t| Some(t.ty) == last_color_row)
        || pool::codec_pool_threads() < 2
        || !dirty
            .windows(2)
            .all(|w| (w[0].ty, w[0].tx) < (w[1].ty, w[1].tx))
    {
        return false;
    }

    struct PackedRow {
        out: PackOutput,
        tiles: Vec<TileTrack>,
        spectral: HashMap<usize, EncoderSpectralTile>,
    }
    let mut start = 0;
    let rows: Vec<_> = dirty
        .chunk_by(|a, b| a.ty == b.ty)
        .map(|row| {
            start += row.len();
            (start - row.len()..start, row[0].ty * cols)
        })
        .collect();
    let slots: Vec<std::sync::Mutex<Option<PackedRow>>> =
        rows.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let before: &[TileTrack] = tiles;
    let pack_row = |i: usize, cache: &mut TileRingCache| {
        let (row, base) = &rows[i];
        let mut packed = PackedRow {
            out: PackOutput::default(),
            tiles: before[*base..*base + cols].to_vec(),
            spectral: HashMap::new(),
        };
        packed.out.tiles.bytes.reserve(row.len() * 1024);
        pack_vram_tiles(
            input,
            row.clone(),
            &mut packed.tiles,
            *base,
            &mut packed.spectral,
            cache,
            &mut packed.out,
        );
        *slots[i].lock().unwrap() = Some(packed);
    };
    let pack_row = &pack_row;
    // The decoder repeats the order of the tile cache, so the rows that may use it are one job.
    let (cached, free): (Vec<_>, Vec<_>) =
        (0..rows.len()).partition(|&i| rows[i].0.clone().any(|t| input.may_use_tile_cache(t)));
    let cache_in_order = &mut *tile_cache;
    let mut jobs: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(1 + free.len());
    if !cached.is_empty() {
        jobs.push(Box::new(move || {
            for i in cached {
                pack_row(i, &mut *cache_in_order);
            }
        }));
    }
    for i in free {
        jobs.push(Box::new(move || {
            let mut unused_cache = TileRingCache::default();
            pack_row(i, &mut unused_cache);
            debug_assert_eq!(unused_cache.num_slots, 0);
        }));
    }
    pool::par_run_scoped(jobs);

    let packed_rows: Vec<PackedRow> = slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap().unwrap())
        .collect();
    let bytes = packed_rows.iter().map(|r| r.out.tiles.bytes.len()).sum();
    out.tiles.bytes.reserve(bytes);
    for ((row, base), packed) in rows.into_iter().zip(packed_rows) {
        tiles[base..base + cols].copy_from_slice(&packed.tiles);
        for tile in &dirty[row] {
            spectral.remove(&tile.tidx);
        }
        spectral.extend(packed.spectral);
        out.tiles.append(packed.out.tiles);
        out.scatter_rects.extend(packed.out.scatter_rects);
        out.scatter_pixels
            .extend_from_slice(&packed.out.scatter_pixels);
    }
    if !settled.is_empty() {
        let range = input.num_changed..input.dirty_tiles.len();
        pack_vram_tiles(input, range, tiles, 0, spectral, tile_cache, out);
    }
    true
}

/// Pack the tiles `range` of a VRAM encode pass, in order. `tiles` starts at tile `tile_base`.
pub(super) fn pack_vram_tiles(
    input: &VramPackInput<'_>,
    range: Range<usize>,
    tiles: &mut [TileTrack],
    tile_base: usize,
    spectral: &mut HashMap<usize, EncoderSpectralTile>,
    tile_cache: &mut TileRingCache,
    out: &mut PackOutput,
) {
    out.tiles.row_cache = RowColorCache::new();
    let mut packer = TilePacker {
        input,
        tile_cache,
        out,
        residuals: Vec::new(),
        scratch: None,
    };
    for i in range {
        let tidx = input.dirty_tiles[i].tidx;
        let high_frequencies = spectral.remove(&tidx);
        let track = &mut tiles[tidx - tile_base];
        if let Some(tile) = packer.pack(i, track, high_frequencies) {
            spectral.insert(tidx, tile);
        }
    }
}

struct TilePacker<'a> {
    input: &'a VramPackInput<'a>,
    tile_cache: &'a mut TileRingCache,
    out: &'a mut PackOutput,
    residuals: Vec<u8>,
    /// For tiles that the CPU transforms; there are seldom any.
    scratch: Option<Box<TileScratch>>,
}

impl TilePacker<'_> {
    /// Write tile `i`. `late` is what an earlier packet left out of it; what this one leaves out
    /// is returned.
    fn pack(
        &mut self,
        i: usize,
        track: &mut TileTrack,
        late: Option<EncoderSpectralTile>,
    ) -> Option<EncoderSpectralTile> {
        let (tile, cmd) = (&self.input.dirty_tiles[i], &self.input.cmds[i]);
        let out = &mut self.out.tiles;
        let just_moved = self.input.mv_res[i] & vram::MV_RESULT_SKIP != 0;
        if self.input.scrolls && i < self.input.num_changed {
            track.just_moved = just_moved;
        }
        if just_moved {
            self.moved_tile(i, track);
        } else if self.input.mv_res[i] & vram::MV_RESULT_KNOWN_ROWS != 0 {
            self.known_rows_tile(i, track);
        } else if cmd.batch_idx != u32::MAX {
            out.begin_tile(tile.tx, tile.ty);
            let written = self.input.write_gpu_tile(i, &mut out.bytes);
            out.used_lossy = true;
            out.used_local_mv |= written.local_mv.is_some();
            track.fidelity = written.fidelity;
            track.last_mv_hpel = written.local_mv.unwrap_or_default();
            return written.spectral;
        } else if (cmd.flags & vram::CMD_FLAG_PARTLY_MOVED) != 0 {
            self.partly_moved_tile(i, track);
        } else if (cmd.flags & vram::CMD_FLAG_WANTS_LOSSY) != 0 {
            self.lossy_tile(i, track);
        } else if (cmd.flags & vram::CMD_FLAG_SOLID) != 0 {
            out.begin_tile(tile.tx, tile.ty);
            let is_opaque = (cmd.flags & vram::CMD_FLAG_OPAQUE) != 0;
            write_solid_tile(tile.solid_px, is_opaque, &mut out.row_cache, &mut out.bytes);
            track.fidelity = TileFidelity::Lossless;
            track.last_mv_hpel = (0, 0);
        } else if i >= self.input.settled_s1_end {
            self.residual_tile(i, track);
            track.motion_streak = 0;
        } else if i >= self.input.num_changed {
            self.sharpened_tile(i, track, late);
        } else if !self.input.cpu.is_keyframe && !tile.is(vram::SCAN_FLAG_STRONG_MOTION) {
            // A change too small to see, such as the glow next to a video.
            self.residual_tile(i, track);
        } else {
            self.lossless_tile(i, track);
        }
        None
    }

    /// A tile that only moved with the frame, exactly or nearly.
    fn moved_tile(&mut self, i: usize, track: &mut TileTrack) {
        let tile = &self.input.dirty_tiles[i];
        self.out.tiles.begin_tile(tile.tx, tile.ty);
        self.out.tiles.bytes.push(MODE_MV_SKIP);
        track.fidelity = self.input.moved_fidelity(i);
        self.out.tiles.used_lossy |= track.is_lossy();
        track.last_mv_hpel = (0, 0);
    }

    /// A tile of which the client has every row, here or elsewhere.
    fn known_rows_tile(&mut self, i: usize, track: &mut TileTrack) {
        let (tile, cmd) = (&self.input.dirty_tiles[i], &self.input.cmds[i]);
        let result = self.input.mv_res[i];
        let out = &mut self.out.tiles;
        out.begin_tile(tile.tx, tile.ty);
        out.bytes.push(MODE_MV_SKIP | MODE_FLAG_MV);
        out.bytes.extend_from_slice(&result.to_le_bytes()[..2]);
        track.fidelity = if result & vram::MV_RESULT_NEAR_SKIP != 0
            && cmd.flags & (vram::CMD_FLAG_WANTS_LOSSY | vram::CMD_FLAG_JUST_MOVE)
                == vram::CMD_FLAG_WANTS_LOSSY
        {
            TileFidelity::FullDct {
                q: self.input.cpu.quality,
                scc: cmd.flags & vram::CMD_FLAG_SCC != 0,
            }
        } else {
            self.input.moved_fidelity(i)
        };
        out.used_lossy |= track.is_lossy();
        track.last_mv_hpel = (0, 0);
    }

    /// Send a settled tile again, at full resolution and the quality of the packet, or with the
    /// high frequencies it lacks.
    fn sharpened_tile(
        &mut self,
        i: usize,
        track: &mut TileTrack,
        late: Option<EncoderSpectralTile>,
    ) {
        let tile = &self.input.dirty_tiles[i];
        let (cur, reference) = self.input.read_back(i);
        let out = &mut self.out.tiles;
        out.begin_tile(tile.tx, tile.ty);
        let mut shown = [0u8; TILE_BYTES];
        if late.is_none() {
            shown.copy_from_slice(reference);
        }
        let policy = &self.input.cpu;
        let scc =
            track.fidelity.is_scc_hint() || (self.input.cmds[i].flags & vram::CMD_FLAG_SCC) != 0;
        track.fidelity = write_sharpened_tile(
            late,
            scc,
            policy.allow_aq,
            policy.quality,
            policy.quant,
            &mut shown,
            cur,
            64,
            (0, 0, tile.tw, tile.th),
            &mut out.bytes,
        );
        out.used_lossy = true;
        track.motion_streak = 0;
        track.last_mv_hpel = (0, 0);
        self.scatter(tile, &shown);
    }

    /// Make a tile exact by sending how it differs from what the client has.
    fn residual_tile(&mut self, i: usize, track: &mut TileTrack) {
        let tile = &self.input.dirty_tiles[i];
        let (cur, reference) = self.input.read_back(i);
        self.out.tiles.begin_tile(tile.tx, tile.ty);
        track.fidelity = TileFidelity::Lossless;
        track.last_mv_hpel = (0, 0);
        if self.cached_tile(tile, cur) {
            return;
        }
        let out = &mut self.out.tiles;
        let mode_pos = out.bytes.len();
        let mut shown = [0u8; TILE_BYTES];
        shown.copy_from_slice(reference);
        write_lossless_refinement_tile(
            &mut shown,
            cur,
            64,
            0,
            0,
            tile.tw,
            tile.th,
            &mut out.row_cache,
            &mut self.residuals,
            &mut out.bytes,
        );
        self.keep_tile(tile, cur, mode_pos);
    }

    fn lossless_tile(&mut self, i: usize, track: &mut TileTrack) {
        let tile = &self.input.dirty_tiles[i];
        let policy = &self.input.cpu;
        let (cur, reference) = self.input.read_back(i);
        self.out.tiles.begin_tile(tile.tx, tile.ty);
        track.fidelity = TileFidelity::Lossless;
        if !policy.is_keyframe && self.cached_tile(tile, cur) {
            return;
        }
        let out = &mut self.out.tiles;
        let mode_pos = out.bytes.len();
        let (scan, _) = classify_cpu_tile(cur, 64, 0, 0, tile.tw, tile.th);
        let allow_ramp = (scan & CPU_SCAN_SCC) != 0 && !policy.resizing && policy.quality > 28;
        let shown = write_lossless_tile_extracted(
            cur,
            reference,
            tile.tw,
            tile.th,
            policy.is_keyframe,
            allow_ramp,
            &mut out.row_cache,
            &mut out.bytes,
        );
        let Some((is_ramp, shown)) = shown else {
            self.keep_tile(tile, cur, mode_pos);
            return;
        };
        if is_ramp {
            track.fidelity = TileFidelity::TextRamp;
            out.used_lossy = true;
        }
        self.scatter(tile, &shown);
    }

    /// Send exactly what the frame lacks of a tile once it has moved.
    fn partly_moved_tile(&mut self, i: usize, track: &mut TileTrack) {
        let tile = &self.input.dirty_tiles[i];
        let part = vram::new_part(self.input.mv_res[i]);
        let [x, y, w, h] = part;
        if (w, h) == (tile.tw, tile.th) {
            return self.lossless_tile(i, track);
        }
        let (cur, _) = self.input.read_back(i);
        let mut new = [0u8; TILE_BYTES];
        let (left, row_bytes) = (x as usize * 4, w as usize * 4);
        let rows = cur.as_chunks::<256>().0[y as usize..][..h as usize].iter();
        for (to, from) in new.as_chunks_mut::<256>().0.iter_mut().zip(rows) {
            to[..row_bytes].copy_from_slice(&from[left..][..row_bytes]);
        }
        let out = &mut self.out.tiles;
        out.begin_tile(tile.tx, tile.ty);
        let mode_pos = out.bytes.len();
        // `force_raw`: there is no reference for this part.
        let cache = &mut out.row_cache;
        let shown =
            write_lossless_tile_extracted(&new, &new, w, h, true, true, cache, &mut out.bytes);
        out.bytes[mode_pos] |= MODE_FLAG_MV;
        let part = part.map(|v| v as u8);
        out.bytes.splice(mode_pos + 1..mode_pos + 1, part);
        track.fidelity = self.input.moved_fidelity(i);
        track.last_mv_hpel = (0, 0);
        if let Some((_, shown)) = shown {
            if !track.is_lossy() {
                track.fidelity = TileFidelity::TextRamp;
            }
            self.out.scatter_rects.push(vram::TileRect {
                x0: tile.x0 + x,
                y0: tile.y0 + y,
                tw: w,
                th: h,
            });
            self.out.scatter_pixels.extend_from_slice(&shown);
        }
        self.out.tiles.used_lossy |= track.is_lossy();
    }

    /// A lossy tile that the GPU could not do: one with alpha, or one at the border of a video, of
    /// which only the blocks that changed are sent.
    fn lossy_tile(&mut self, i: usize, track: &mut TileTrack) {
        let (tile, cmd) = (&self.input.dirty_tiles[i], &self.input.cmds[i]);
        let policy = &self.input.cpu;
        let (cur, reference) = self.input.read_back(i);
        let mut shown = [0u8; TILE_BYTES];
        shown.copy_from_slice(reference);
        let out = &mut self.out.tiles;
        let scratch = self.scratch.get_or_insert_default();
        if let Some(mask) = self.input.partly_dirty(tile) {
            // What scrolled in at less than full resolution gets sharp as a whole, once.
            let was_scaled = matches!(
                track.fidelity,
                TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
            );
            out.begin_tile(tile.tx, tile.ty);
            let is_scc = (cmd.flags & vram::CMD_FLAG_SCC) != 0;
            let streaming = track.motion_streak >= MOTION_STREAK_THRESHOLD;
            let written = write_subblock_masked_dct_inter_tile(
                &mut shown,
                cur,
                64,
                (0, 0, tile.tw, tile.th),
                (streaming, (cmd.flags & vram::CMD_FLAG_OPAQUE) == 0),
                if was_scaled { tile.all_blocks() } else { mask },
                policy.quant,
                &mut scratch.full,
                &mut out.bytes,
            );
            out.used_lossy = true;
            track.fidelity = if written {
                TileFidelity::FullDct {
                    q: policy.quality,
                    scc: is_scc,
                }
            } else {
                write_sharpened_tile(
                    None,
                    is_scc,
                    policy.allow_aq,
                    policy.quality,
                    policy.quant,
                    &mut shown,
                    cur,
                    64,
                    (0, 0, tile.tw, tile.th),
                    &mut out.bytes,
                )
            };
        } else {
            let band = TileBand {
                reference: &mut shown,
                prev_ref: None,
                prev_src: None,
                cur,
                tiles: std::slice::from_mut(track),
                size: (TILE_SIZE, TILE_SIZE),
                y_offset: 0,
                tidx_offset: 0,
            };
            let item = (tile.tx, tile.ty, 0, 0, tile.tw, tile.th, 0);
            encode_tile_batch(policy, band, &[item], None, scratch, out);
            if !out.cached.is_empty() {
                out.cached.clear();
                self.tile_cache.insert_tile64(&shown, true);
            }
        }
        track.last_mv_hpel = (0, 0);
        self.scatter(tile, &shown);
    }

    /// Write that the tile is one of those the client keeps, if it is.
    fn cached_tile(&mut self, tile: &ScannedTile, cur: &[u8]) -> bool {
        let slot = tile.is_full().then(|| self.tile_cache.lookup_tile64(cur));
        let Some(slot) = slot.flatten() else {
            return false;
        };
        let out = &mut self.out.tiles.bytes;
        out.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
        out.extend_from_slice(&slot.to_le_bytes());
        true
    }

    /// Keep an exact tile, as the client does, if the mode written at `mode_pos` says so.
    fn keep_tile(&mut self, tile: &ScannedTile, cur: &[u8], mode_pos: usize) {
        if tile.is_full() && is_cacheable_lossless_mode(self.out.tiles.bytes[mode_pos]) {
            self.tile_cache.insert_tile64(cur, true);
        }
    }

    /// Put into the VRAM reference what the client shows now.
    fn scatter(&mut self, tile: &ScannedTile, shown: &[u8]) {
        self.out.scatter_rects.push(tile.rect());
        self.out.scatter_pixels.extend_from_slice(shown);
    }
}
