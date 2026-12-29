//! A packet before its tiles: decompression, the header and the areas that only moved.

use anyhow::{bail, Context, Result};

use crate::pool;
use crate::smart_tile::compression::{decompress_lz4_bounded, decompress_single_lz4_or_rans};
use crate::smart_tile::decode::band::decompress_chunk;
use crate::smart_tile::format::{
    FLAG_CHROMA_444, FLAG_FRAME_MV, FLAG_PREV_REF, FLAG_TILE_AQ, PACKET_VERSION,
};
use crate::smart_tile::pixels::CopyRectOp;
use crate::smart_tile::rans::{self, ChunkCompSpan};

/// The start of every packet.
#[derive(Clone, Copy)]
pub(super) struct Header {
    flags: u8,
    pub(super) quality: u8,
    pub(super) num_copy_rects: usize,
}

impl Header {
    /// Its size.
    pub(super) const LEN: usize = 4;

    fn parse(raw: &[u8]) -> Result<Self> {
        if raw.len() < 8 {
            bail!("SmartTile packet too short: {} bytes", raw.len());
        }
        let (version, flags, quality) = (raw[0], raw[1], raw[2]);
        if version != PACKET_VERSION {
            bail!("unsupported SmartTile packet version: {version}");
        }
        if (flags & !0x3F) != 0 {
            bail!("reserved SmartTile header flag bits set: {flags:#x}");
        }
        let num_copy_rects = raw[3] as usize;
        let header = Self {
            flags,
            quality,
            num_copy_rects,
        };
        if header.has(FLAG_TILE_AQ) && header.has(FLAG_CHROMA_444) {
            bail!("invalid mutually exclusive SmartTile flags FLAG_TILE_AQ | FLAG_CHROMA_444");
        }
        if num_copy_rects > 16 {
            bail!("SmartTile copy_rect count {num_copy_rects} exceeds limit 16");
        }
        Ok(header)
    }

    pub(super) fn has(self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    /// Whether tiles may come from the frame before.
    pub(super) fn has_prev(self) -> bool {
        self.has(FLAG_FRAME_MV | FLAG_PREV_REF)
    }

    /// The size of everything in front of the tiles.
    fn len_with_rects(self) -> usize {
        let frame_mv = if self.has(FLAG_FRAME_MV) { 4 } else { 0 };
        Self::LEN + self.num_copy_rects * 12 + frame_mv + 4
    }
}

/// The contents of a packet, as far as they are decompressed before its tiles are decoded.
pub(super) struct Contents<'a> {
    /// Everything, or the first of `chunks`.
    pub(super) raw: Vec<u8>,
    /// Chunks to be decompressed by whoever decodes their tiles; else empty.
    pub(super) chunks: Vec<ChunkCompSpan<'a>>,
}

impl<'a> Contents<'a> {
    pub(super) fn unpack(payload: &'a [u8], max_uncompressed: usize) -> Result<(Header, Self)> {
        let is_chunked = payload
            .first_chunk()
            .is_some_and(|w| u32::from_le_bytes(*w) & rans::CHUNKED_MAGIC_BIT != 0);
        if !is_chunked {
            let raw = decompress_lz4_bounded(payload, max_uncompressed)
                .context("failed to decompress SmartTile packet")?;
            let header = Header::parse(&raw)?;
            let chunks = Vec::new();
            return Ok((header, Self { raw, chunks }));
        }
        let (_, chunks) = rans::parse_chunked_spans(payload, max_uncompressed)
            .context("failed to parse chunked SmartTile header")?;
        let raw = decompress_single_lz4_or_rans(chunks[0].comp, chunks[0].orig_len)
            .context("failed to decompress chunked SmartTile chunk 0")?;
        if raw.len() != chunks[0].orig_len {
            let (len, expected) = (raw.len(), chunks[0].orig_len);
            bail!("chunk 0 decoded to {len} bytes, expected {expected}");
        }
        let header = Header::parse(&raw)?;
        let mut contents = Self { raw, chunks };
        let by_band = header.num_copy_rects == 0
            && !header.has(FLAG_CHROMA_444)
            && contents.raw.len() >= header.len_with_rects()
            && (2..=8).contains(&contents.chunks.len())
            // `compress_packet_parallel` cuts anywhere.
            && contents.chunks.iter().any(|c| c.tile_count > 0);
        if !by_band {
            contents.join()?;
        }
        Ok((header, contents))
    }

    /// Decompress the chunks that are left.
    pub(super) fn join(&mut self) -> Result<()> {
        let chunks = std::mem::take(&mut self.chunks);
        let mut all = vec![0u8; chunks.iter().map(|c| c.orig_len).sum()];
        let (first, mut rest) = all.split_at_mut(self.raw.len());
        first.copy_from_slice(&self.raw);
        let slots: Vec<_> = chunks
            .iter()
            .map(|_| std::sync::Mutex::new(Ok(())))
            .collect();
        let jobs = chunks[1..]
            .iter()
            .zip(&slots)
            .map(|(chunk, slot)| {
                let (dst, after) = std::mem::take(&mut rest).split_at_mut(chunk.orig_len);
                rest = after;
                move || {
                    *slot.lock().unwrap() =
                        decompress_chunk(chunk).map(|raw| dst.copy_from_slice(&raw));
                }
            })
            .collect();
        pool::par_run_scoped(jobs);
        for slot in slots {
            slot.into_inner().unwrap()?;
        }
        self.raw = all;
        Ok(())
    }
}

/// Read one area that moved, all of it inside the frame before and after.
pub(super) fn read_copy_rect(
    raw: &[u8],
    pos: &mut usize,
    (width, height): (u32, u32),
) -> Result<CopyRectOp> {
    let Some(bytes) = raw[*pos..].first_chunk::<12>() else {
        bail!("unexpected EOF reading CopyRectOp");
    };
    *pos += 12;
    let field = |i: usize| u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
    let op = CopyRectOp {
        dst_x: field(0),
        dst_y: field(1),
        w: field(2),
        h: field(3),
        src_x: field(4),
        src_y: field(5),
    };
    let fits = |start: u16, len: u16, size: u32| u32::from(start) + u32::from(len) <= size;
    if op.w == 0
        || op.h == 0
        || !fits(op.src_x, op.w, width)
        || !fits(op.dst_x, op.w, width)
        || !fits(op.src_y, op.h, height)
        || !fits(op.dst_y, op.h, height)
    {
        bail!(
            "SmartTile CopyRectOp out of bounds: src=({},{}) dst=({},{}) size={}x{} frame={}x{}",
            op.src_x,
            op.src_y,
            op.dst_x,
            op.dst_y,
            op.w,
            op.h,
            width,
            height
        );
    }
    Ok(op)
}

/// Read how far the whole frame moved.
pub(super) fn read_frame_mv(raw: &[u8], pos: &mut usize) -> Result<(i16, i16)> {
    let Some(&[x0, x1, y0, y1]) = raw[*pos..].first_chunk() else {
        bail!("unexpected EOF reading SmartTile frame MV");
    };
    *pos += 4;
    Ok((i16::from_le_bytes([x0, x1]), i16::from_le_bytes([y0, y1])))
}

/// Read how many tiles follow.
pub(super) fn read_tile_count(raw: &[u8], pos: &mut usize, max_tiles: usize) -> Result<usize> {
    let Some(&count) = raw[*pos..].first_chunk() else {
        bail!("unexpected EOF reading SmartTile tile count");
    };
    *pos += 4;
    let count = u32::from_le_bytes(count) as usize;
    if count > max_tiles {
        bail!("SmartTile tile count {count} exceeds grid maximum {max_tiles}");
    }
    Ok(count)
}
