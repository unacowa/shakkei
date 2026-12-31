//! Text that changes again and again, as when someone types.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
use std::time::Duration;

use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::SmartTileEncoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, tests::h264::uploaded};

const SIZE: (u32, u32) = (700, 500);
const PAPER: [u8; 4] = [230, 239, 243, 255];

/// Lines of smoothed text on tinted paper, `letters` long in the row `row` of tiles, and a noisy
/// picture of `noise` x `noise` pixels at the lower right, which changes with `letters`.
fn page(letters: u32, row: u32, noise: u32) -> Vec<u8> {
    let (w, h) = SIZE;
    let mut buf = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let is_last_line = y / 20 == row * 64 / 20 + 1;
            let in_text = (20..w - 20).contains(&x) && (!is_last_line || x < 20 + letters * 9);
            let shape = (x / 9 * 31 + y / 20 * 17 + x % 9 / 2 * 5 + y % 20 / 4 * 11) % 7;
            let in_picture = x >= w - noise && y >= h - noise;
            buf.extend(if in_picture {
                let v = (x ^ (letters * 37))
                    .wrapping_mul(y + letters)
                    .wrapping_mul(2_654_435_761);
                [(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, 255]
            } else if in_text && (4..16).contains(&(y % 20)) && x % 9 < 7 && shape < 2 {
                [51, 34, 34, 255]
            } else if in_text && (4..16).contains(&(y % 20)) && x % 9 < 7 && shape == 2 {
                [140, 136, 138, 255]
            } else {
                PAPER
            });
        }
    }
    buf
}

/// Show each of `frames` 50 ms after the one before. Returns the last packet's size, and whether
/// each was exact on the client.
fn show(
    enc: &mut SmartTileEncoder,
    quality: u8,
    in_vram: bool,
    frames: impl Iterator<Item = Vec<u8>>,
) -> Option<(usize, Vec<bool>)> {
    #[cfg(feature = "gpu-encoder")]
    let engine = in_vram.then(|| gpu::SmartTileGpuEngine::try_new_any().map(Arc::new));
    #[cfg(not(feature = "gpu-encoder"))]
    assert!(!in_vram);
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let (mut bytes, mut exact) = (0, Vec::new());
    for source in frames {
        enc.advance_test_clock(Duration::from_millis(50));
        #[cfg(feature = "gpu-encoder")]
        let pkt = if let Some(engine) = &engine {
            let frame = uploaded(engine.as_ref()?, SIZE, &source);
            enc.encode_gpu_texture(&frame, quality).unwrap()
        } else {
            enc.encode(SIZE.0, SIZE.1, &source, quality)
        };
        #[cfg(not(feature = "gpu-encoder"))]
        let pkt = enc.encode(SIZE.0, SIZE.1, &source, quality);
        let shown = dec.decode(SIZE.0, SIZE.1, &pkt.payload).unwrap();
        bytes = pkt.payload.len();
        exact.push(near(&shown, &source));
    }
    Some((bytes, exact))
}

/// Whether the paper has its colour, and nothing is further off than smoothed text may be.
fn near(shown: &[u8], source: &[u8]) -> bool {
    let (shown, source) = (shown.as_chunks::<4>().0, source.as_chunks::<4>().0);
    shown
        .iter()
        .zip(source)
        .all(|(a, b)| a == b || (*b != PAPER && a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 8)))
}

fn paths() -> impl Iterator<Item = bool> {
    [false, true]
        .into_iter()
        .take(1 + usize::from(cfg!(feature = "gpu-encoder")))
}

#[test]
fn typing_never_shifts_the_colour_of_the_paper() {
    for in_vram in paths() {
        for quality in [90, 60, 22] {
            let mut enc = SmartTileEncoder::new();
            let frames = (1..30).map(|n| page(n, 2, 0));
            let Some((bytes, exact)) = show(&mut enc, quality, in_vram, frames) else {
                return;
            };
            // The first frame may be lossy.
            assert!(
                exact[1..].iter().all(|e| *e),
                "vram {in_vram}, quality {quality}: {exact:?}"
            );
            assert!(bytes < 1500, "{bytes} bytes for a letter");
        }
    }
}

#[test]
fn a_small_video_stays_lossy() {
    for in_vram in paths() {
        let mut enc = SmartTileEncoder::new();
        let frames = (1..12).map(|n| page(n, 2, 100));
        let Some((_, exact)) = show(&mut enc, 60, in_vram, frames) else {
            return;
        };
        assert!(!exact[8..].iter().any(|e| *e), "vram {in_vram}: {exact:?}");
    }
}
