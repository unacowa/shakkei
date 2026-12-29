//! The entropy stage around a whole packet: LZ4, then rANS where it pays.

use anyhow::{bail, Context, Result};

use crate::smart_tile::rans;

#[cfg(feature = "gpu-encoder")]
use crate::pool;

/// Compress a `SmartTile` packet using Zstd-style two-stage `LZ4 + 4-way interleaved rANS`
/// and emit whichever representation is strictly smallest.
/// Small lossless UI/cursor packets (`< 8 KB` LZ4) skip the rANS pass for sub-millisecond latency,
/// while lossy frames, cold keyframes, and idle lossless refresh chunks all benefit from rANS.
pub(super) fn compress_packet_adaptive(raw: &[u8], used_lossy: bool) -> Vec<u8> {
    let lz4 = lz4_flex::compress_prepend_size(raw);
    let try_rans = if used_lossy {
        raw.len() >= 128
    } else {
        lz4.len() >= 8192
    };
    if try_rans && raw.len() < (rans::RANS_MAGIC_BIT as usize) {
        if let Some(lz4_rans) = rans::compress_lz4_body_with_rans(raw.len(), &lz4) {
            return lz4_rans;
        }
    }
    lz4
}

/// Like `compress_packet_adaptive`, but a large packet is cut into pieces for the codec pool. They
/// name no tiles, so that the decoder joins them before it reads any.
#[cfg(feature = "gpu-encoder")]
pub(super) fn compress_packet_parallel(raw: &[u8], used_lossy: bool) -> Vec<u8> {
    const MIN_PIECE: usize = 48 * 1024;
    let pieces = (raw.len() / MIN_PIECE).min(pool::codec_pool_threads().min(8));
    if pieces < 2 {
        return compress_packet_adaptive(raw, used_lossy);
    }
    let raw_pieces: Vec<&[u8]> = raw.chunks(raw.len().div_ceil(pieces)).collect();
    let mut chunks = vec![(0, Vec::new(), 0, 0, 0); raw_pieces.len()];
    let jobs = raw_pieces
        .iter()
        .zip(&mut chunks)
        .map(|(piece, chunk)| {
            move || {
                let comp = compress_packet_adaptive(piece, used_lossy);
                *chunk = (piece.len(), comp, 0, 0, 0);
            }
        })
        .collect();
    pool::par_run_scoped(jobs);
    rans::assemble_chunked_packet(raw.len(), &chunks)
}

/// Decompress a size-prepended LZ4 or 4-way interleaved rANS payload while enforcing `max_uncompressed` BEFORE allocating.
pub fn decompress_lz4_bounded(payload: &[u8], max_uncompressed: usize) -> Result<Vec<u8>> {
    if payload.len() < 4 {
        bail!(
            "LZ4 payload too short for size prefix: {} bytes",
            payload.len()
        );
    }
    let header_word = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if (header_word & rans::RANS_MAGIC_BIT) != 0 {
        return rans::decompress_rans_bounded(payload, max_uncompressed);
    }
    if (header_word & rans::CHUNKED_MAGIC_BIT) != 0 {
        return rans::decompress_chunked_bounded(
            payload,
            max_uncompressed,
            decompress_single_lz4_or_rans,
        );
    }
    let declared = header_word as usize;
    if declared > max_uncompressed {
        bail!("LZ4 declared uncompressed size {declared} exceeds limit {max_uncompressed}");
    }
    lz4_flex::decompress(&payload[4..], declared)
        .context("failed to decompress bounded LZ4 payload")
}

/// Decompress a single non-chunked LZ4 or 4-way interleaved rANS payload (rejects nested chunks).
pub(super) fn decompress_single_lz4_or_rans(
    payload: &[u8],
    max_uncompressed: usize,
) -> Result<Vec<u8>> {
    if payload.len() < 4 {
        bail!(
            "chunk payload too short for size prefix: {} bytes",
            payload.len()
        );
    }
    let header_word = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if (header_word & rans::RANS_MAGIC_BIT) != 0 {
        return rans::decompress_rans_bounded(payload, max_uncompressed);
    }
    if (header_word & rans::CHUNKED_MAGIC_BIT) != 0 {
        bail!("nested CHUNKED_MAGIC_BIT payloads are not allowed");
    }
    let declared = header_word as usize;
    if declared > max_uncompressed {
        bail!("LZ4 declared uncompressed size {declared} exceeds limit {max_uncompressed}");
    }
    lz4_flex::decompress(&payload[4..], declared)
        .context("failed to decompress bounded LZ4 payload")
}
