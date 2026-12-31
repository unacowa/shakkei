//! What a packet is made of: versions, flags, tile and plane modes, limits.

use anyhow::{bail, Context, Result};

/// Tile edge length in pixels (must be a multiple of 16 for 4:2:0 8x8 DCT blocks).
pub const TILE_SIZE: u32 = 64;

pub(super) const PACKET_VERSION: u8 = 8;

/// First word of a packet that carries an H.264 picture: a bitmap of the tiles it replaces, the
/// picture's length, the picture, then possibly a packet with the frame's translucent tiles. No other packet starts like this, as `rans`' magic bits exclude each other.
pub(super) const H264_MAGIC: u32 = u32::MAX;

/// What a packet for a window of this size is coded with, for statistics.
pub fn packet_codec(width: u32, height: u32, payload: &[u8]) -> &'static str {
    if !payload.starts_with(&H264_MAGIC.to_le_bytes()) {
        return "SmartTile";
    }
    let tiles = width.div_ceil(TILE_SIZE) as usize * height.div_ceil(TILE_SIZE) as usize;
    let len = payload[4..]
        .get(tiles.div_ceil(8)..)
        .and_then(<[u8]>::first_chunk);
    if len.is_some_and(|&len| u32::from_le_bytes(len) & H264_HALF_SIZE != 0) {
        "H.264 half"
    } else {
        "H.264"
    }
}

/// Set in an H.264 picture's length if the picture has half the size of the window. A second
/// bitmap then follows the length, of the tiles that keep the alpha they have: a scroll does not
/// change the translucent edge of a window, and the lossless refresh repairs what else might.
pub(super) const H264_HALF_SIZE: u32 = 1 << 31;

/// Columns and rows of the H.264 picture of a window. One of the full size is 4:2:0, which needs
/// both to be even.
pub(super) fn h264_picture_size(width: u32, height: u32, half_size: bool) -> (u32, u32) {
    let halves = (width.div_ceil(2), height.div_ceil(2));
    if half_size {
        halves
    } else {
        (halves.0 * 2, halves.1 * 2)
    }
}

pub(super) const FLAG_KEYFRAME: u8 = 1 << 0;

/// Frame carries a dominant scroll motion vector `(mv_dx, mv_dy)` (`i16`, `i16`) after copy rects,
/// allowing tiles to use `MODE_MV_SKIP` or `MODE_FLAG_MV` against the previous reference frame.
pub(super) const FLAG_FRAME_MV: u8 = 1 << 1;

/// At least one tile in this frame uses `MODE_FLAG_LOCAL_MV` against the previous reference frame,
/// so the decoder must snapshot `bgra` before decoding tiles.
pub(super) const FLAG_PREV_REF: u8 = 1 << 2;

/// Resize keyframe that preserves the 2D overlapping rectangle `(0..min_w, 0..min_h)` from the
/// previous frame's reference buffer (zero-filling newly exposed right/bottom strips) so unchanged
/// top-left tiles can be skipped (0 bytes) across window resizes.
pub(super) const FLAG_RESIZE_OVERLAP: u8 = 1 << 3;

/// JPEG XL-style per-tile Adaptive Quantization: every non-SCC Full-Res DCT tile (`MODE_DCT_INTRA`
/// or `MODE_DCT_INTER`, excluding `MODE_FLAG_SUBBLOCK_MASK` and `MODE_FLAG_SPECTRAL_HF`) carries a
/// 1-byte signed `delta_q: i8` offset (`{-4, 0, +4}`) applied to the packet's base `quality`.
pub(super) const FLAG_TILE_AQ: u8 = 1 << 4;

/// High-quality 4:4:4 Chroma Mode (`quality >= 85`): non-SCC Full-Res `MODE_DCT_INTRA` and
/// `MODE_DCT_INTER` tiles (excluding `MODE_FLAG_SUBBLOCK_MASK`) encode full 64x64 Cb/Cr planes
/// with zero chroma subsampling for crisp colored text/icons/charts on local links.
pub(super) const FLAG_CHROMA_444: u8 = 1 << 5;

/// The frame moved up or down, and `HistoryHeader` follows its motion vector: tiles may use rows
/// that were kept when they scrolled out of sight.
pub(super) const FLAG_HISTORY: u8 = 1 << 6;

pub(super) const MODE_LOSSLESS_RAW: u8 = 0;

pub(super) const MODE_LOSSLESS_XOR: u8 = 1;

pub(super) const MODE_DCT_INTRA: u8 = 2;

pub(super) const MODE_DCT_INTER: u8 = 3;

pub(super) const MODE_DCT_HALF_INTRA: u8 = 4;

pub(super) const MODE_DCT_HALF_INTER: u8 = 5;

pub(super) const MODE_DCT_QUARTER_INTRA: u8 = 6;

pub(super) const MODE_DCT_QUARTER_INTER: u8 = 7;

/// Lossless signed modular residual (`cur - ref`) encoded with Golomb-Rice coding
/// so idle refinement reuses the lossy preview already on the client.
pub(super) const MODE_LOSSLESS_RESIDUAL: u8 = 8;

/// Exact bit-for-bit copy of `(x0 - mv_dx, y0 - mv_dy, tw, th)` from the previous reference frame.
pub(super) const MODE_MV_SKIP: u8 = 9;

/// AV1-style Screen Content Coding: single solid color fill (`3 B` `[B,G,R]` or `4 B` `[B,G,R,A]`).
pub(super) const MODE_SOLID: u8 = 10;

/// AV1-style Screen Content Coding: `2..=16` color exact palette with per-row Neighbor Color Cache
/// inheritance (`u16` bitmask) and 1/2/4-bit packed indices XOR-predicted against the row above.
pub(super) const MODE_PALETTE: u8 = 11;

/// Practical Screen Content Coding adaptation for FreeType/GTK antialiased text: 2-endpoint
/// linear blend ramp (`c_bg`, `c_fg`, 4-bit `t in 0..=15` XOR-above-row plane).
pub(super) const MODE_TEXT_RAMP: u8 = 12;

/// AV1-style Screen Content Coding: causal 2D Intra Block Copy (`sub_hdr = 0` whole-tile copy,
/// `sub_hdr = 1` `u64`-masked 8x8 2D sub-block copy + contiguous block-planar unmatched literals).
pub(super) const MODE_INTRABC: u8 = 13;

/// AV1-style Screen-Content Full-Res Intra DCT: gates off in-loop deblocking/SAO and reconstructs
/// 4:4:4 colored text/UI edges via 2-byte Q6 Chroma-from-Luma `(alpha_cb, alpha_cr)` weights.
pub(super) const MODE_DCT_SCC_INTRA: u8 = 14;

/// AV1-style Screen-Content Full-Res Inter DCT: gates off in-loop deblocking/SAO and reconstructs
/// 4:4:4 colored text/UI edges via 2-byte Q6 Chroma-from-Luma `(alpha_cb, alpha_cr)` weights.
pub(super) const MODE_DCT_SCC_INTER: u8 = 15;

/// Bit flag OR'd onto Full-Res `MODE_DCT_INTER` (zero-MV) to carry a 2-byte `u16` `dirty_16x16_mask`
/// so video-border tiles update only active `16x16` quadrants and leave adjacent static UI untouched.
pub(super) const MODE_FLAG_SUBBLOCK_MASK: u8 = 1 << 4;

/// Bit flag OR'd onto `MODE_DCT_INTRA` / `MODE_DCT_SCC_INTRA` for JPEG XL-style Spectral Progressive
/// Pass 1 (DC + low-AC zig-zag indices `0..SPECTRAL_SPLIT`). Disjoint from `MODE_FLAG_SUBBLOCK_MASK`
/// because Intra modes never carry a sub-block mask.
pub(super) const MODE_FLAG_SPECTRAL_BASE: u8 = 1 << 4;

/// Bit flag OR'd onto `MODE_LOSSLESS_RESIDUAL` to enable JPEG XL / WebP-style Subtract-Green
/// reversible color decorrelation `(B-G, G, R-G)` before Golomb-Rice coding. Disjoint from
/// `MODE_FLAG_SUBBLOCK_MASK` and `MODE_FLAG_SPECTRAL_BASE` because it only applies to mode 8.
pub(super) const MODE_FLAG_SUBTRACT_GREEN: u8 = 1 << 4;

/// Bit flag OR'd onto `MODE_LOSSLESS_RAW` to enable JPEG-LS / JPEG XL Modular `MED` gradient
/// prediction + Subtract-Green `(B-G, G, R-G)` before LZ4+rANS. Disjoint from other bit-4 flags.
pub(super) const MODE_FLAG_LOSSLESS_MED: u8 = 1 << 4;

/// Bit flag OR'd onto `MODE_MV_SKIP` for Persistent Tile Cache / AV1 Golden-Frame hit: restores a
/// previously decoded lossless 64x64 tile in 2 bytes (`slot: u16`) from the lockstep ring cache.
pub(super) const MODE_FLAG_CACHE_HIT: u8 = 1 << 4;

/// Bit flag OR'd onto any `MODE_DCT_*INTER` tile mode to carry a per-tile 2D motion vector
/// `(dx: i8, dy: i8)` for panning video and moving objects.
pub(super) const MODE_FLAG_LOCAL_MV: u8 = 1 << 5;

/// Bit flag OR'd onto `MODE_DCT_INTRA` / `MODE_DCT_SCC_INTRA` for JPEG XL-style Spectral Progressive
/// Pass 2 (high-AC zig-zag indices `SPECTRAL_SPLIT..64`), accumulated onto cached Pass-1 coefficients
/// in the DCT domain with zero duplicate bits and 100% bit-exact parity with single-pass Full-Res DCT.
pub(super) const MODE_FLAG_SPECTRAL_HF: u8 = 1 << 5;

/// Zig-zag cutoff between Spectral Pass 1 (`0..10`, exact 4x4 upper-left frequency triangle
/// `row + col <= 3`) and Spectral Pass 2 (`10..64`, remaining 54 high-frequency AC coefficients).
pub(super) const SPECTRAL_SPLIT: usize = 10;

/// Bit flag OR'd onto any `MODE_DCT_*INTER` tile mode to predict from `(x0 - mv_dx, y0 - mv_dy)`
/// in the previous reference frame instead of `(x0, y0)`. On an exact mode (raw, solid, palette or
/// text ramp), four bytes `x, y, width, height` follow the mode: only this part of the tile is
/// coded, and the rest is copied from there. On `MODE_MV_SKIP`, two bytes follow: rows up to the
/// first of them stayed where they are, those from the second one on moved with the frame, and
/// those between come from the rows kept. With [`MOVED_ABOVE`] in the first byte, the upper rows
/// moved and the lower ones stayed.
pub(super) const MODE_FLAG_MV: u8 = 1 << 6;

/// See [`MODE_FLAG_MV`].
pub(super) const MOVED_ABOVE: u8 = 1 << 7;

/// Bit flag OR'd onto any `MODE_DCT_*` or `MODE_LOSSLESS_RESIDUAL` tile mode to indicate an alpha plane is included.
pub(super) const MODE_FLAG_ALPHA: u8 = 1 << 7;

/// Maximum supported framebuffer width/height in pixels for untrusted decoded frames.
pub const MAX_FRAME_DIM: u32 = 16_384;

/// Maximum allowed decoded BGRA framebuffer size in bytes (128 MiB).
pub const MAX_DECODED_FRAME_BYTES: usize = 128 * 1024 * 1024;

/// Validate decoded frame dimensions and return `width * height * 4` without overflow.
pub fn validate_frame_dims(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 || width > MAX_FRAME_DIM || height > MAX_FRAME_DIM {
        bail!("invalid frame dimensions: {width}x{height} (max {MAX_FRAME_DIM})");
    }
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .context("frame dimension byte-size overflow")?;
    if bytes > MAX_DECODED_FRAME_BYTES {
        bail!("decoded frame too large: {bytes} bytes (max {MAX_DECODED_FRAME_BYTES})");
    }
    Ok(bytes)
}

/// Sentinel first byte (`0x80` = `-128`) in `MODE_DCT_INTER | MODE_FLAG_LOCAL_MV` indicating
/// 4 independent `32x32` quadrant half-pel motion vectors (`[(dx_h, dy_h); 4]` = 8 bytes).
pub(super) const SUBTILE_MV_SENTINEL: i8 = i8::MIN;

pub(super) const PLANE_MODE_DENSE: u8 = 0;

pub(super) const PLANE_MODE_CBP: u8 = 1;

pub(super) const PLANE_MODE_ZERO: u8 = 2;

/// Variable transform size: 4x4 grid of 16x16 integer DCT blocks (`TX_16x16`) with a 16-bit CBP
/// bitmask for smooth non-SCC 64x64 luma planes (4x fewer block boundaries, higher compaction).
pub(super) const PLANE_MODE_TX16: u8 = 3;

/// 8x8 grid of 8x8 2D Asymmetric Discrete Sine Transform (`ADST`, DST-VII) blocks with a 64-bit
/// CBP bitmask for edge-growing residuals on non-SCC 64x64 luma planes.
pub(super) const PLANE_MODE_ADST: u8 = 4;

/// Rectangular `16x8` DCT (`TX_16x8`, 4x8 grid of 32 blocks with 32-bit CBP) for horizontally
/// smooth / vertically detailed non-SCC 64x64 luma planes.
pub(super) const PLANE_MODE_TX16X8: u8 = 5;

/// Rectangular `8x16` DCT (`TX_8x16`, 8x4 grid of 32 blocks with 32-bit CBP) for vertically
/// smooth / horizontally detailed non-SCC 64x64 luma planes.
pub(super) const PLANE_MODE_TX8X16: u8 = 6;

/// Bit flag OR'd onto `PLANE_MODE_*` for Full-Res 64x64 Intra luma planes to carry 4 corner bytes
/// `[c00, c10, c01, c11]` defining a 2D bilinear Planar / H / V predictor (AV1 SMOOTH_PRED).
pub(super) const PLANE_MODE_PLANAR_FLAG: u8 = 0x80;

#[inline]
pub(super) const fn is_cacheable_lossless_mode(mode: u8) -> bool {
    matches!(
        mode & 0x0F,
        MODE_LOSSLESS_RAW
            | MODE_LOSSLESS_XOR
            | MODE_LOSSLESS_RESIDUAL
            | MODE_PALETTE
            | MODE_INTRABC
    )
}

pub(super) const RICE_MAX_UNARY: u32 = 15;
