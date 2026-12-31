//! Pure-Rust adaptive `SmartTile` desktop & video codec (`VideoCodec::SmartTile`).
//!
//! Combines:
//! - Sub-region vertical & horizontal scroll detection (`CopyRectOp`) for near-zero-bandwidth
//!   lossless scrolling even inside windows with fixed toolbars and sidebars.
//! - 64x64 dirty-tile skipping so unchanged regions cost 0 bytes.
//! - Per-tile adaptive lossless (raw/XOR BGRA) vs. lossy 8x8 integer DCT on 4:2:0 YCbCr
//!   with both Intra (I-tile) and zero-MV Inter-frame residual (P-tile) prediction.
//! - Bit-exact encoder/decoder reference reconstruction (zero drift across x86_64/aarch64)
//!   and automatic lossless refinement on idle.

mod caches;
mod color;
mod compression;
mod dct;
mod decode;
#[cfg(feature = "gpu-encoder")]
pub mod dmabuf;
mod encode;
mod format;
#[cfg(feature = "gpu-encoder")]
pub mod gpu;
mod history;
mod loop_filter;
mod pixels;
mod planes;
mod postfilter;
mod predict;
mod quant;
pub mod rans;
mod simd;
#[cfg(test)]
mod tests;
#[cfg(feature = "gpu-encoder")]
pub mod vram;

pub use compression::decompress_lz4_bounded;
pub use dct::{dct_8x8, idct_8x8};
pub use decode::{Moved, SmartTileDecoder};
#[cfg(feature = "gpu-encoder")]
pub use encode::picture::PendingPicture;
pub use encode::refresh::{RefreshStage, DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES};
pub use encode::{EncodeFrameStats, SmartTileEncoder, SmartTilePacket};
pub use format::{
    packet_codec, validate_frame_dims, MAX_DECODED_FRAME_BYTES, MAX_FRAME_DIM, TILE_SIZE,
};
pub use pixels::{apply_copy_rect, copy_frame, xor_decode_row, xor_encode_row, CopyRectOp};

#[cfg(test)]
thread_local! {
    static FORCE_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_DISABLE_GPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
#[inline]
fn snapshot_test_overrides() -> (bool, bool) {
    (FORCE_SCALAR.get(), FORCE_DISABLE_GPU.get())
}

#[cfg(not(test))]
#[inline]
const fn snapshot_test_overrides() -> (bool, bool) {
    (false, false)
}

#[cfg(test)]
#[inline]
fn apply_test_overrides(overrides: (bool, bool)) {
    FORCE_SCALAR.set(overrides.0);
    FORCE_DISABLE_GPU.set(overrides.1);
}

#[cfg(not(test))]
#[inline]
const fn apply_test_overrides(_overrides: (bool, bool)) {}

#[inline]
fn use_simd() -> bool {
    #[cfg(test)]
    {
        !FORCE_SCALAR.get()
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
#[cfg(feature = "gpu-encoder")]
fn use_gpu() -> bool {
    #[cfg(test)]
    {
        !FORCE_DISABLE_GPU.get() && !FORCE_SCALAR.get()
    }
    #[cfg(not(test))]
    {
        true
    }
}
