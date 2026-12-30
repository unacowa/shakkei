//! Lossy pictures of motion, and their way back to exact pixels.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::smart_tile::apply_test_overrides;
use crate::smart_tile::color::bgra_tile_to_ycbcr420;
use crate::smart_tile::decode::spectral::{decode_plane_spectral_base, decode_plane_spectral_hf};
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::plane::encode_and_reconstruct_plane_ext;
use crate::smart_tile::encode::refresh::{
    RefreshStage, DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES, SETTLED_REFINE_DELAY,
};
use crate::smart_tile::encode::spectral::{
    encode_intra_plane_spectral_pass1, encode_plane_packed_spectral_base,
    encode_plane_packed_spectral_hf, packed_blocks_have_hf,
};
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::encode::{SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{SPECTRAL_SPLIT, TILE_SIZE};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, vram};

#[test]
fn continuous_motion_uses_lossy_dct_and_idle_refresh_restores_exact_pixels() {
    let w = 256u32;
    let h = 256u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    let make_frame = |phase: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                buf[idx] = ((x + phase * 5) & 0xFF) as u8;
                buf[idx + 1] = ((y + phase * 3) & 0xFF) as u8;
                buf[idx + 2] = (((x ^ y) + phase * 7) & 0xFF) as u8;
                buf[idx + 3] = 255;
            }
        }
        buf
    };

    let f0 = make_frame(0);
    let p0 = enc.encode(w, h, &f0, 75);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    // Consecutive motion frames trigger lossy DCT (I/P tiles) with zero encoder/decoder drift.
    let f1 = make_frame(1);
    let p1 = enc.encode(w, h, &f1, 75);
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(
        d1, enc.ref_bgra,
        "encoder and decoder reference must match bit-for-bit"
    );

    let f2 = make_frame(2);
    let p2 = enc.encode(w, h, &f2, 75);
    assert!(p2.used_lossy);
    assert!(enc.has_pending_lossless_refresh());
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(d2, enc.ref_bgra, "P-tile reference must stay bit-exact");
    // Verify visual quality is close to source.
    let mut total_err: u64 = 0;
    for (a, b) in d2.iter().zip(f2.iter()) {
        total_err += a.abs_diff(*b) as u64;
    }
    let mean_err = total_err as f64 / f2.len() as f64;
    assert!(mean_err < 10.0, "mean channel error too high: {mean_err}");

    // Chunked idle lossless refinement restores 100% exact pixels.
    let mut refresh_chunks = 0usize;
    while let Some(refresh) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &refresh.payload).unwrap();
        refresh_chunks += 1;
    }
    assert!(
        refresh_chunks >= 1,
        "should emit at least one refresh chunk"
    );
    assert!(!enc.has_pending_lossless_refresh());
    assert_eq!(*dec.bgra, f2);
}

#[test]
fn transparent_tiles_use_lossy_alpha_dct_and_refine_losslessly() {
    // Test full-res (128x128), half-res (1600x1000 @ q=60), and quarter-res (1600x1000 @ q=26).
    for &(w, h, q) in &[(128u32, 128u32, 60u8), (1600, 1000, 60), (1600, 1000, 26)] {
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();

        let make_frame = |step: u32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    // Mix of transparent border (A=0), semi-transparent body (A=160), and gradient.
                    let a = if x < 16 || y < 16 {
                        0u8
                    } else {
                        ((120 + ((x + y + step * 7) % 100)) as u8).min(240)
                    };
                    // Valid premultiplied ARGB8888 (B, G, R <= A).
                    let b = (((x + step * 11) & 0xFF) as u8).min(a);
                    let g = (((y + step * 13) & 0xFF) as u8).min(a);
                    let r = ((((x ^ y) + step * 17) & 0xFF) as u8).min(a);
                    buf[idx] = b;
                    buf[idx + 1] = g;
                    buf[idx + 2] = r;
                    buf[idx + 3] = a;
                }
            }
            buf
        };

        let f0 = make_frame(0);
        let p0 = enc.encode(w, h, &f0, q);
        assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

        // Consecutive motion frames use lossy alpha DCT (I-tile & P-tile) with bit-exact ref.
        let mut saw_lossy = false;
        let mut last_frame = f0;
        for step in 1..=3u32 {
            last_frame = make_frame(step);
            let pkt = enc.encode(w, h, &last_frame, q);
            saw_lossy |= pkt.used_lossy;
            let out = dec.decode(w, h, &pkt.payload).unwrap();
            assert_eq!(
                out, enc.ref_bgra,
                "alpha DCT reference drift for {w}x{h} q={q} step={step}"
            );
            // Every reconstructed pixel must remain valid premultiplied ARGB8888 (B, G, R <= A).
            for px in out.as_chunks::<4>().0 {
                assert!(
                    px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3],
                    "invalid premultiplied pixel {:?} for {w}x{h} q={q}",
                    px
                );
            }
        }
        assert!(saw_lossy, "expected lossy alpha DCT for {w}x{h} q={q}");

        // Idle lossless refinement restores 100% bit-exact RGBA pixels.
        while let Some(chunk) =
            enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = dec.decode(w, h, &chunk.payload).unwrap();
        }
        assert!(!enc.has_pending_lossless_refresh());
        assert_eq!(*dec.bgra, last_frame);
    }
}

#[test]
fn static_ui_tile_beside_playing_video_settles_without_idle() {
    apply_test_overrides((false, true));
    let w = 1920u32;
    let h = 1080u32;
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let cols = w.div_ceil(TILE_SIZE) as usize;
    let ui_tidx = cols + 1; // tile (1, 1): outside the video region

    let make_frame = |video_seed: u32, ui_phase: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        let mut rng = video_seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let px = if x >= 384 && y >= 192 {
                    rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    let n = (rng >> 24) as u8;
                    [
                        n,
                        (n / 2).wrapping_add(x as u8),
                        (n / 3).wrapping_add(y as u8),
                    ]
                } else if ui_phase > 0 && (64..128).contains(&x) && (64..128).contains(&y) {
                    // Sharp text-like pattern that DCT cannot reproduce exactly.
                    let on = ((x + ui_phase) * 7 + y * 3) % 5 < 2;
                    if on {
                        [250, 250, 250]
                    } else {
                        [20, 30, 40]
                    }
                } else {
                    [35, 35, 40]
                };
                buf[idx..idx + 4].copy_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        buf
    };

    let mut decode_and_check = |enc: &SmartTileEncoder, pkt: &SmartTilePacket| -> Vec<u8> {
        let out = dec.decode(w, h, &pkt.payload).unwrap();
        assert_eq!(out, enc.ref_bgra, "decoder must track encoder reference");
        out
    };

    let f = make_frame(0, 0);
    let p0 = enc.encode(w, h, &f, 50);
    decode_and_check(&enc, &p0);
    for i in 1..3 {
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode(w, h, &make_frame(i, 0), 50);
        decode_and_check(&enc, &pkt);
    }

    // 1. Single-frame UI update mid-playback must stay immediately lossless (never caught
    //    in the playing video's `massive_motion` lossy mode).
    enc.advance_test_clock(Duration::from_millis(16));
    let p = enc.encode(w, h, &make_frame(3, 1), 50);
    decode_and_check(&enc, &p);
    assert!(
        !enc.tiles[ui_tidx].is_lossy(),
        "single-frame static UI tile outside video must stay lossless"
    );

    // 2. A second consecutive change on that UI tile (e.g. a brief UI animation) enters
    //    lossy mode and then settles back to lossless without waiting for video idle.
    enc.advance_test_clock(Duration::from_millis(16));
    let p_anim = enc.encode(w, h, &make_frame(4, 2), 50);
    decode_and_check(&enc, &p_anim);
    assert!(enc.tiles[ui_tidx].is_lossy());
    let changed_at = enc.tiles[ui_tidx].last_change;

    // Video keeps playing; the unchanged UI tile must not be re-encoded every frame.
    for i in 5..8 {
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode(w, h, &make_frame(i, 2), 50);
        decode_and_check(&enc, &pkt);
        assert_eq!(
            enc.tiles[ui_tidx].last_change, changed_at,
            "unchanged lossy UI tile was treated as dirty"
        );
    }

    // Once settled, it is refined losslessly inside a regular video frame.
    enc.advance_test_clock(SETTLED_REFINE_DELAY + Duration::from_millis(20));
    let src = make_frame(8, 2);
    let pkt = enc.encode(w, h, &src, 50);
    let out = decode_and_check(&enc, &pkt);
    assert!(!enc.tiles[ui_tidx].is_lossy(), "UI tile should be refined");
    for y in 64..128usize {
        let off = (y * w as usize + 64) * 4;
        assert_eq!(
            out[off..off + 256],
            src[off..off + 256],
            "UI row {y} not lossless"
        );
    }
    apply_test_overrides((false, false));
}

#[test]
fn hidpi_progressive_half_res_motion_and_chunked_lossless_refinement() {
    let w = 1920u32;
    let h = 1080u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    let make_frame = |shift: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                if x < 128 || y < 64 {
                    // Stationary toolbar & sidebar
                    buf[idx] = 35;
                    buf[idx + 1] = 35;
                    buf[idx + 2] = 40;
                    buf[idx + 3] = 255;
                } else {
                    let sy = y + shift;
                    let lum = if (sy % 32) < 16 { 220u8 } else { 30u8 };
                    buf[idx] = lum;
                    buf[idx + 1] = lum;
                    buf[idx + 2] = lum;
                    buf[idx + 3] = 255;
                }
            }
        }
        buf
    };

    let f0 = make_frame(0);
    let p0 = enc.encode(w, h, &f0, 75);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    let f1 = make_frame(12);
    let p1 = enc.encode(w, h, &f1, 75);
    assert!(p1.used_lossy);
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(
        d1, enc.ref_bgra,
        "half-res DCT reference must match bit-for-bit"
    );

    // Second motion frame exercises half-res P-tiles.
    let f2 = make_frame(24);
    let p2 = enc.encode(w, h, &f2, 75);
    assert!(p2.used_lossy);
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(
        d2, enc.ref_bgra,
        "half-res P-tile reference must stay bit-exact"
    );

    // Progressive chunked refinement should take multiple small chunks and end 100% lossless.
    let mut chunks = 0usize;
    while let Some(chunk) = enc.encode_lossless_refresh(16, DEFAULT_REFRESH_MAX_BYTES) {
        assert!(chunk.dirty_tiles <= 16);
        let _ = dec.decode(w, h, &chunk.payload).unwrap();
        chunks += 1;
    }
    assert!(
        chunks >= 2,
        "expected multiple progressive chunks, got {chunks}"
    );
    assert_eq!(*dec.bgra, f2);
}

#[test]
fn quarter_res_congestion_fallback_stays_bit_exact_and_refines_losslessly() {
    let w = 1600u32;
    let h = 1000u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    let make_frame = |phase: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                buf[idx] = ((x.wrapping_mul(3) + phase * 11) & 0xFF) as u8;
                buf[idx + 1] = ((y.wrapping_mul(5) + phase * 7) & 0xFF) as u8;
                buf[idx + 2] = (((x ^ y) + phase * 13) & 0xFF) as u8;
                buf[idx + 3] = 255;
            }
        }
        buf
    };

    let f0 = make_frame(0);
    let p0 = enc.encode(w, h, &f0, 75);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    // Heavy congestion quality (<= 28) on massive HiDPI motion triggers quarter-res DCT.
    let f1 = make_frame(1);
    let p1_half = {
        let mut enc_half = SmartTileEncoder::new();
        let _ = enc_half.encode(w, h, &f0, 75);
        enc_half.encode(w, h, &f1, 48)
    };
    let p1 = enc.encode(w, h, &f1, 28);
    assert!(p1.used_lossy);
    assert!(
        p1.payload.len() < p1_half.payload.len(),
        "quarter-res at q=28 ({}) should be smaller than half-res at q=48 ({})",
        p1.payload.len(),
        p1_half.payload.len()
    );
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(
        d1, enc.ref_bgra,
        "quarter-res I-tile reference must match bit-for-bit"
    );

    // Second congested frame exercises quarter-res P-tiles.
    let f2 = make_frame(2);
    let p2 = enc.encode(w, h, &f2, 26);
    assert!(p2.used_lossy);
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(
        d2, enc.ref_bgra,
        "quarter-res P-tile reference must stay bit-exact"
    );

    // Idle lossless refinement restores 100% exact pixels.
    while let Some(chunk) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &chunk.payload).unwrap();
    }
    assert_eq!(*dec.bgra, f2);
}

#[test]
fn lossless_refresh_respects_byte_budget_on_high_entropy_frames() {
    let w = 640u32;
    let h = 480u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // Deterministic pseudo-random photographic-like high-entropy noise.
    let make_noisy = |seed_init: u64| -> Vec<u8> {
        let mut s = seed_init;
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for px in buf.as_chunks_mut::<4>().0 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            px[0] = (s >> 16) as u8;
            px[1] = (s >> 24) as u8;
            px[2] = (s >> 32) as u8;
            px[3] = 255;
        }
        buf
    };

    let f0 = make_noisy(1);
    let p0 = enc.encode(w, h, &f0, 70);
    let _ = dec.decode(w, h, &p0.payload).unwrap();

    let f1 = make_noisy(2);
    let p1 = enc.encode(w, h, &f1, 40);
    assert!(p1.used_lossy);
    let _ = dec.decode(w, h, &p1.payload).unwrap();

    let mut max_chunk_bytes = 0usize;
    let mut chunks = 0usize;
    while let Some(chunk) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        max_chunk_bytes = max_chunk_bytes.max(chunk.payload.len());
        assert!(
            chunk.dirty_tiles < DEFAULT_REFRESH_CHUNK_TILES,
            "high-entropy chunk should stop early well below 48 tiles, got {}",
            chunk.dirty_tiles
        );
        let _ = dec.decode(w, h, &chunk.payload).unwrap();
        chunks += 1;
    }
    assert!(chunks >= 4, "expected byte-budgeted chunks, got {chunks}");
    assert!(
        max_chunk_bytes <= DEFAULT_REFRESH_MAX_BYTES + 32 * 1024,
        "chunk size {max_chunk_bytes} exceeded budget ceiling"
    );
    assert_eq!(*dec.bgra, f1);
}

#[test]
fn lossless_residual_refinement_reuses_lossy_preview_and_saves_bandwidth() {
    let w = 256u32;
    let h = 256u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // Smooth photographic-like gradient with subtle noise (realistic video/photo content).
    let make_photo = |phase: u32| -> Vec<u8> {
        let mut s = 0x1234_5678_9abc_def0u64 ^ (phase as u64);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let jitter = ((s >> 58) as i32) - 3; // [-3, +3] subtle film grain
                let idx = ((y * w + x) * 4) as usize;
                buf[idx] = ((x as i32 + phase as i32 * 5 + jitter).clamp(0, 255)) as u8;
                buf[idx + 1] = ((y as i32 + phase as i32 * 3 + jitter).clamp(0, 255)) as u8;
                buf[idx + 2] =
                    (((x as i32 + y as i32) / 2 + phase as i32 * 2 + jitter).clamp(0, 255)) as u8;
                buf[idx + 3] = 255;
            }
        }
        buf
    };

    let f0 = make_photo(0);
    let p0 = enc.encode(w, h, &f0, 75);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    let f1 = make_photo(1);
    let p1 = enc.encode(w, h, &f1, 75);
    let _ = dec.decode(w, h, &p1.payload).unwrap();

    let f2 = make_photo(2);
    let p2 = enc.encode(w, h, &f2, 75);
    assert!(p2.used_lossy);
    let _ = dec.decode(w, h, &p2.payload).unwrap();

    // Measure total lossless refinement bytes vs. raw LZ4 size of the same frame.
    let raw_lz4_len = lz4_flex::compress_prepend_size(&f2).len();
    let mut total_refresh_bytes = 0usize;
    while let Some(chunk) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        total_refresh_bytes += chunk.payload.len();
        let _ = dec.decode(w, h, &chunk.payload).unwrap();
    }
    assert_eq!(
        *dec.bgra, f2,
        "lossless residual refinement must be 100% bit-exact"
    );
    assert!(
        total_refresh_bytes < (raw_lz4_len * 3) / 4,
        "expected Golomb-Rice lossless residual ({total_refresh_bytes} B) to significantly beat raw LZ4 ({raw_lz4_len} B)"
    );
}

#[test]
fn two_stage_bayer_progressive_refresh_and_half_res_hysteresis() {
    #[cfg(feature = "gpu-encoder")]
    let _ = gpu::global_gpu_engine();

    let w = 1600u32;
    let h = 1024u32;
    let make_photo = |phase: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let wave =
                    (((x * (5 + phase * 2) + y * (3 + phase * 3)) ^ (phase * 71)) % 193) as u8;
                let fine = (((x * 13) ^ (y * 17) ^ (phase * 29)) & 0x3F) as u8;
                buf[i] = wave.wrapping_add(fine);
                buf[i + 1] = ((y * 255 / h) as u8).wrapping_add(fine / 2);
                buf[i + 2] = ((x * 255 / w) as u8).wrapping_add(wave / 2);
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let f0 = make_photo(0);
    let f1 = make_photo(1);
    let f2 = make_photo(2);

    // 1. 2-Frame Half-Res motion hysteresis at Q=64:
    //    Frame 1 (one-shot tab/page switch) stays crisp Full-Res; Frame 2 enters Half-Res.
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let p0 = enc.encode(w, h, &f0, 80);
    let _ = dec.decode(w, h, &p0.payload).unwrap();

    let p1 = enc.encode(w, h, &f1, 64);
    assert!(
        !enc.scaling.half,
        "single full-screen update at Q=64 must stay Full-Res (2-frame hysteresis)"
    );
    assert_eq!(enc.scaling.full_screen_streak, 1);
    assert_eq!(dec.decode(w, h, &p1.payload).unwrap(), enc.ref_bgra);

    // Keep frame-2 within `FULL_SCREEN_VIDEO_WINDOW` even in slow unoptimized debug builds.
    enc.scaling.last_full_screen = Some(Instant::now());
    let p2 = enc.encode(w, h, &f2, 64);
    assert!(
        enc.scaling.half,
        "second consecutive full-screen motion frame at Q=64 should enter Half-Res"
    );
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(d2, enc.ref_bgra);

    // 2. Stage-1 (FastDct) fires first, upgrades Half-Res -> Full-Res Q80 uniformly across
    //    top and bottom halves via hierarchical Bayer order, then Stage-2 finishes lossless.
    assert_eq!(enc.pending_refresh_stage(), Some(RefreshStage::FastDct));
    let half_mse = |buf: &[u8], y_start: u32, y_end: u32| -> f64 {
        let mut sum = 0f64;
        let mut n = 0usize;
        for y in y_start..y_end {
            let row = (y * w * 4) as usize;
            for x in 0..(w as usize) {
                let o = row + x * 4;
                for c in 0..3 {
                    let d = buf[o + c] as f64 - f2[o + c] as f64;
                    sum += d * d;
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f64
    };

    let init_top = half_mse(&d2, 0, h / 2);
    let init_bot = half_mse(&d2, h / 2, h);

    // Run first partial Stage-1 chunk (120 tiles out of 400 = 30% of screen).
    let s1_a = enc
        .encode_lossless_refresh(120, 512 * 1024)
        .expect("expected Stage-1 FastDct chunk");
    assert!(s1_a.used_lossy, "Stage-1 chunk must report used_lossy=true");
    assert_eq!(s1_a.dirty_tiles, 120);
    let after_a = dec.decode(w, h, &s1_a.payload).unwrap();
    assert_eq!(
        after_a, enc.ref_bgra,
        "Stage-1 CPU reference must be bit-exact"
    );

    let mid_top = half_mse(&after_a, 0, h / 2);
    let mid_bot = half_mse(&after_a, h / 2, h);
    let top_ratio = mid_top / init_top;
    let bot_ratio = mid_bot / init_bot;
    assert!(
        top_ratio < 0.92 && bot_ratio < 0.92,
        "Bayer Stage-1 partial chunk must improve BOTH top ({init_top:.1} -> {mid_top:.1}, {top_ratio:.3}) and bottom ({init_bot:.1} -> {mid_bot:.1}, {bot_ratio:.3}) halves"
    );
    let balance = (bot_ratio / top_ratio).max(top_ratio / bot_ratio);
    assert!(
        balance < 1.15,
        "expected near-1.00x top/bottom relative improvement balance from Bayer ordering, got {balance:.3}x"
    );

    let mut saw_stage2 = false;
    while let Some(rp) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        if !rp.used_lossy {
            saw_stage2 = true;
        }
        let d = dec.decode(w, h, &rp.payload).unwrap();
        assert_eq!(d, enc.ref_bgra, "progressive refresh must stay bit-exact");
    }
    assert!(saw_stage2, "must run Stage-2 lossless lock-in");
    assert_eq!(enc.pending_refresh_stage(), None);
    assert_eq!(*dec.bgra, f2);

    // 3. Verify VRAM Stage-1 + Stage-2 bit-exactness when a GPU engine is available.
    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("bayer_stage1_vram_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gframe = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            width: w,
            height: h,
            crop_x: 0,
            crop_y: 0,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: None,
        };
        let upload = |src: &[u8]| {
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                src,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        };
        let mut venc = SmartTileEncoder::new();
        let mut vdec = SmartTileDecoder::new();
        upload(&f0);
        let _ = vdec
            .decode(w, h, &venc.encode_gpu_texture(&gframe, 80).unwrap().payload)
            .unwrap();
        upload(&f1);
        let _ = vdec
            .decode(w, h, &venc.encode_gpu_texture(&gframe, 52).unwrap().payload)
            .unwrap();
        assert!(
            venc.scaling.half,
            "Q=52 <= 56 should enter Half-Res immediately on frame 1"
        );
        assert_eq!(venc.pending_refresh_stage(), Some(RefreshStage::FastDct));

        let mut saw_vram_s1 = false;
        let mut saw_vram_s2 = false;
        while let Some(rp) =
            venc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            if rp.used_lossy {
                saw_vram_s1 = true;
            } else {
                saw_vram_s2 = true;
            }
            let _ = vdec.decode(w, h, &rp.payload).unwrap();
        }
        assert!(saw_vram_s1 && saw_vram_s2);
        assert_eq!(venc.pending_refresh_stage(), None);
        assert_eq!(
            *vdec.bgra, f1,
            "VRAM 2-stage Bayer refresh must converge bit-exact"
        );
    }
}

#[test]
fn large_uncongested_video_stays_full_res_and_recovers_from_half_res() {
    let w = 1600u32;
    let h = 1024u32; // 25x16 = 400 tiles (>= 120, is_hidpi = true)
    let make_frame = |phase: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        let p = phase as f64;
        let freq_y = 0.011 + p * 0.008;
        let freq_x = 0.007 + p * 0.006;
        for y in 0..h {
            let fy = y as f64;
            let row_env = 128.0 + 90.0 * (fy * freq_y + p * 1.9).sin();
            for x in 0..w {
                let fx = x as f64;
                let col_env = 128.0 + 90.0 * (fx * freq_x + p * 2.3).cos();
                let tex = (((x.wrapping_mul(17) ^ y.wrapping_mul(29) ^ phase.wrapping_mul(53))
                    & 0x1F) as f64)
                    - 16.0;
                let i = ((y * w + x) * 4) as usize;
                buf[i] = (row_env * 0.6 + col_env * 0.4 + tex).clamp(4.0, 250.0) as u8;
                buf[i + 1] = (row_env * 0.35 + col_env * 0.65 - tex).clamp(4.0, 250.0) as u8;
                buf[i + 2] =
                    (128.0 + 80.0 * ((fx * 0.013 - fy * 0.009) * (1.0 + p * 0.4)).sin() + tex)
                        .clamp(4.0, 250.0) as u8;
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let frames: Vec<Vec<u8>> = (0..6).map(make_frame).collect();
    let assert_all_full_res = |enc: &SmartTileEncoder, label: &str| {
        assert!(!enc.scaling.half, "{label}: must stay out of Half-Res");
        assert!(
            !enc.scaling.quarter,
            "{label}: must stay out of Quarter-Res"
        );
        for (idx, tile) in enc.tiles.iter().enumerate() {
            assert!(
                !matches!(
                    tile.fidelity,
                    TileFidelity::HalfDct { .. }
                        | TileFidelity::QuarterDct { .. }
                        | TileFidelity::SpectralBase { .. }
                ),
                "{label}: tile {idx} dropped fidelity unexpectedly: {:?}",
                tile.fidelity
            );
        }
    };

    // CPU path: sustained Q80 full-screen video stays full-res across frames,
    // enters Half-Res under Q64 congestion, and exits back to full-res at Q80.
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let p0 = enc.encode(w, h, &frames[0], 80);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), enc.ref_bgra);

    enc.advance_test_clock(Duration::from_millis(16));
    let p1 = enc.encode(w, h, &frames[1], 80);
    assert_eq!(dec.decode(w, h, &p1.payload).unwrap(), enc.ref_bgra);
    assert!(!enc.scaling.half, "frame 1 at Q80 must stay full-res");

    enc.advance_test_clock(Duration::from_millis(16));
    let p2 = enc.encode(w, h, &frames[2], 80);
    assert_eq!(dec.decode(w, h, &p2.payload).unwrap(), enc.ref_bgra);
    assert_all_full_res(&enc, "CPU frame 2 at Q80");

    enc.advance_test_clock(Duration::from_millis(16));
    let p3 = enc.encode(w, h, &frames[3], 80);
    assert_eq!(dec.decode(w, h, &p3.payload).unwrap(), enc.ref_bgra);
    assert_all_full_res(&enc, "CPU frame 3 at Q80");

    // Temporary congestion drop at Q64 enters Half-Res on sustained video.
    enc.advance_test_clock(Duration::from_millis(16));
    let p4 = enc.encode(w, h, &frames[4], 64);
    assert_eq!(dec.decode(w, h, &p4.payload).unwrap(), enc.ref_bgra);
    assert!(
        enc.scaling.half,
        "CPU Q64 sustained video should enter Half-Res"
    );

    // Recovery to Q80 exits Half-Res even while full-screen video continues.
    enc.advance_test_clock(Duration::from_millis(16));
    let p5 = enc.encode(w, h, &frames[5], 80);
    assert_eq!(dec.decode(w, h, &p5.payload).unwrap(), enc.ref_bgra);
    assert_all_full_res(&enc, "CPU recovery frame 5 at Q80");

    // VRAM path: mirror the same uncongested playback + recovery check when a GPU exists.
    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("large_video_full_res_vram_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gframe = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            width: w,
            height: h,
            crop_x: 0,
            crop_y: 0,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: None,
        };
        let upload = |src: &[u8]| {
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                src,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        };
        let mut venc = SmartTileEncoder::new();
        venc.enable_test_clock();
        let mut vdec = SmartTileDecoder::new();
        for (i, frame) in frames.iter().enumerate() {
            upload(frame);
            let q = if i == 4 { 64 } else { 80 };
            if i > 0 {
                venc.advance_test_clock(Duration::from_millis(16));
            }
            let pkt = venc.encode_gpu_texture(&gframe, q).unwrap();
            let _ = vdec.decode(w, h, &pkt.payload).unwrap();
            match i {
                2 | 3 => assert_all_full_res(&venc, &format!("VRAM frame {i} at Q80")),
                4 => assert!(
                    venc.scaling.half,
                    "VRAM Q64 sustained video should enter Half-Res"
                ),
                5 => assert_all_full_res(&venc, "VRAM recovery frame 5 at Q80"),
                _ => {}
            }
        }
    }
}

#[test]
fn spectral_progressive_dct_is_bit_exact_saves_pass1_bandwidth_and_matches_cpu_and_vram() {
    // 960x576 = 15x9 = 135 tiles (>= SPECTRAL_BURST_MIN_TILES = 65):
    // Left half: rich high-frequency photographic texture.
    // Right half: crisp high-contrast black-on-white & colored code text (tests Gibbs ringing + CfL).
    let (w, h) = (960u32, 576u32);
    let make_page = |seed: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                if x < w / 2 {
                    let a =
                        ((x.wrapping_mul(17) ^ y.wrapping_mul(29)).wrapping_add(seed * 41)) & 0xFF;
                    let r = (((x * 3 + y * 5 + seed * 19) & 0xFF) as i32 + ((a as i32) >> 1) - 64)
                        .clamp(0, 255) as u8;
                    let g = (((x * 7 + y * 2 + seed * 37) & 0xFF) as i32
                        + (((a * 3) as i32) & 0x7F)
                        - 64)
                        .clamp(0, 255) as u8;
                    let b = (((x * 5 + y * 9 + seed * 53) & 0xFF) as i32 + ((a as i32) & 0x3F) - 32)
                        .clamp(0, 255) as u8;
                    fb[i] = b;
                    fb[i + 1] = g;
                    fb[i + 2] = r;
                    fb[i + 3] = 255;
                } else {
                    // Crisp 1-2px glyphs on pure white (top) and dark IDE background (bottom)
                    let is_dark = y >= h / 2;
                    let bg = if is_dark {
                        [0x1e, 0x1e, 0x1e, 255]
                    } else {
                        [0xff, 0xff, 0xff, 255]
                    };
                    let gx = x.wrapping_add(seed * 7);
                    let gy = y.wrapping_add(seed * 5);
                    if (gy % 12 >= 2 && gy % 12 <= 9)
                        && (gx % 8 == 2 || (gy % 12 == 5 && (gx % 8) >= 2 && (gx % 8) <= 5))
                    {
                        let fg = if is_dark {
                            [0x38, 0x55, 0xf2, 255] // vivid red syntax text
                        } else {
                            [0x00, 0x00, 0x00, 255] // pure black on pure white
                        };
                        fb[i..i + 4].copy_from_slice(&fg);
                    } else {
                        fb[i..i + 4].copy_from_slice(&bg);
                    }
                }
            }
        }
        fb
    };

    let page0 = vec![0x20u8; (w * h * 4) as usize];
    let page1 = make_page(1);
    let mut page2 = make_page(17);
    for px in page2.as_chunks_mut::<4>().0 {
        px[0] = 255 - px[0];
        px[1] = 255 - px[1];
        px[2] = 255 - px[2];
    }
    let page3 = make_page(31);

    // 1. Direct single-tile check: Spectral Pass 1 + Pass 2 MUST be 100% bit-identical to
    //    single-pass Full-Res `MODE_DCT_INTRA` (non-SCC) and `MODE_DCT_SCC_INTRA` (SCC).
    for &(is_scc, tile_x, tile_y) in &[
        (false, 0u32, 0u32),
        (true, w / 2, 0u32),
        (true, w / 2, h / 2),
    ] {
        let q = 75u8;
        let lq = build_quant_table(&BASE_LUMA_QUANT, q);
        let cq = build_quant_table(&BASE_CHROMA_QUANT, q);

        let mut cur_y = [0i32; 64 * 64];
        let mut cur_cb = [0i32; 32 * 32];
        let mut cur_cr = [0i32; 32 * 32];
        bgra_tile_to_ycbcr420(
            &page1,
            w,
            tile_x,
            tile_y,
            64,
            64,
            &mut cur_y,
            &mut cur_cb,
            &mut cur_cr,
        );

        // Single-pass reference
        let mut single_y = [0i32; 64 * 64];
        let mut single_cb = [0i32; 32 * 32];
        let mut single_cr = [0i32; 32 * 32];
        let mut single_out = Vec::new();
        encode_and_reconstruct_plane_ext(
            &cur_y,
            None,
            &mut single_y,
            64,
            8,
            8,
            &lq,
            !is_scc,
            &mut single_out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cb,
            None,
            &mut single_cb,
            32,
            4,
            4,
            &cq,
            !is_scc,
            &mut single_out,
        );
        encode_and_reconstruct_plane_ext(
            &cur_cr,
            None,
            &mut single_cr,
            32,
            4,
            4,
            &cq,
            !is_scc,
            &mut single_out,
        );

        // Spectral Pass 1 -> Pass 2
        let mut base_y = [0i32; 64 * 64];
        let mut base_cb = [0i32; 32 * 32];
        let mut base_cr = [0i32; 32 * 32];
        let mut packed = Vec::new();
        encode_intra_plane_spectral_pass1(&cur_y, &mut base_y, 64, 8, 8, &lq, !is_scc, &mut packed);
        encode_intra_plane_spectral_pass1(
            &cur_cb,
            &mut base_cb,
            32,
            4,
            4,
            &cq,
            !is_scc,
            &mut packed,
        );
        encode_intra_plane_spectral_pass1(
            &cur_cr,
            &mut base_cr,
            32,
            4,
            4,
            &cq,
            !is_scc,
            &mut packed,
        );

        let luma_end = 64 * 32;
        let cb_end = luma_end + 16 * 32;
        let cr_end = cb_end + 16 * 32;
        assert!(
            packed_blocks_have_hf(&packed, 96),
            "expected non-zero HF on test tile"
        );

        let mut base_wire = Vec::new();
        encode_plane_packed_spectral_base(&packed[..luma_end], 8, 8, &mut base_wire);
        encode_plane_packed_spectral_base(&packed[luma_end..cb_end], 4, 4, &mut base_wire);
        encode_plane_packed_spectral_base(&packed[cb_end..cr_end], 4, 4, &mut base_wire);

        let mut hf_wire = Vec::new();
        encode_plane_packed_spectral_hf(&packed[..luma_end], 8, 8, &mut hf_wire);
        encode_plane_packed_spectral_hf(&packed[luma_end..cb_end], 4, 4, &mut hf_wire);
        encode_plane_packed_spectral_hf(&packed[cb_end..cr_end], 4, 4, &mut hf_wire);

        assert!(
            base_wire.len() < single_out.len() * 60 / 100,
            "Pass 1 spectral base ({} B) should be <60% of single-pass full DCT ({} B)",
            base_wire.len(),
            single_out.len(),
        );

        // Decode Pass 1 -> verify bit-exact match with encoder Pass 1
        let mut dec_base_y = [0i32; 64 * 64];
        let mut dec_base_cb = [0i32; 32 * 32];
        let mut dec_base_cr = [0i32; 32 * 32];
        let mut q_base = Vec::new();
        let mut bpos = 0usize;
        decode_plane_spectral_base(
            &base_wire,
            &mut bpos,
            &mut dec_base_y,
            64,
            8,
            8,
            &lq,
            !is_scc,
            &mut q_base,
        )
        .unwrap();
        decode_plane_spectral_base(
            &base_wire,
            &mut bpos,
            &mut dec_base_cb,
            32,
            4,
            4,
            &cq,
            !is_scc,
            &mut q_base,
        )
        .unwrap();
        decode_plane_spectral_base(
            &base_wire,
            &mut bpos,
            &mut dec_base_cr,
            32,
            4,
            4,
            &cq,
            !is_scc,
            &mut q_base,
        )
        .unwrap();
        assert_eq!(bpos, base_wire.len());
        assert_eq!(dec_base_y, base_y);
        assert_eq!(dec_base_cb, base_cb);
        assert_eq!(dec_base_cr, base_cr);

        // Decode Pass 2 -> verify 100% bit-exact match with single-pass Full-Res DCT!
        let mut dec_full_y = [0i32; 64 * 64];
        let mut dec_full_cb = [0i32; 32 * 32];
        let mut dec_full_cr = [0i32; 32 * 32];
        let mut hpos = 0usize;
        decode_plane_spectral_hf(
            &hf_wire,
            &mut hpos,
            &q_base[..64 * SPECTRAL_SPLIT],
            &mut dec_full_y,
            64,
            8,
            8,
            &lq,
            !is_scc,
        )
        .unwrap();
        decode_plane_spectral_hf(
            &hf_wire,
            &mut hpos,
            &q_base[64 * SPECTRAL_SPLIT..80 * SPECTRAL_SPLIT],
            &mut dec_full_cb,
            32,
            4,
            4,
            &cq,
            !is_scc,
        )
        .unwrap();
        decode_plane_spectral_hf(
            &hf_wire,
            &mut hpos,
            &q_base[80 * SPECTRAL_SPLIT..],
            &mut dec_full_cr,
            32,
            4,
            4,
            &cq,
            !is_scc,
        )
        .unwrap();
        assert_eq!(hpos, hf_wire.len());
        assert_eq!(
            dec_full_y, single_y,
            "Pass 1+2 Y must be bit-identical to single-pass DCT (is_scc={is_scc})"
        );
        assert_eq!(
            dec_full_cb, single_cb,
            "Pass 1+2 Cb must be bit-identical to single-pass DCT"
        );
        assert_eq!(
            dec_full_cr, single_cr,
            "Pass 1+2 Cr must be bit-identical to single-pass DCT"
        );
    }

    // 2. Full encoder/decoder lifecycle (Tab switch burst -> SpectralBase -> Stage-1 HF ->
    //    Stage-2 Lossless + interruption before Pass 2) on BOTH CPU and VRAM GPU!
    let run_lifecycle =
        |label: &str,
         mut enc_fn: Box<dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket>| {
            let mut enc = SmartTileEncoder::new();
            // Page switches a second apart are not motion, however fast this machine is.
            enc.enable_test_clock();
            let mut dec = SmartTileDecoder::new();

            let p0 = enc_fn(&mut enc, &page0, 75);
            dec.decode(w, h, &p0.payload).unwrap();

            // Tab switch burst (135 dirty tiles >= SPECTRAL_BURST_MIN_TILES)
            let p1 = enc_fn(&mut enc, &page1, 75);
            assert!(
                p1.used_lossy,
                "{label}: 135-tile tab switch should use lossy spectral base"
            );
            let spectral_count = enc
                .tiles
                .iter()
                .filter(|t| matches!(t.fidelity, TileFidelity::SpectralBase { .. }))
                .count();
            assert!(
                spectral_count >= 60,
                "{label}: expected >= 60 SpectralBase tiles on tab switch, got {spectral_count}"
            );
            assert_eq!(
                enc.pending_refresh_stage(),
                Some(RefreshStage::FastDct),
                "{label}: SpectralBase tiles must schedule Stage-1 FastDct"
            );
            let d1 = dec.decode(w, h, &p1.payload).unwrap();
            assert_eq!(
                dec.spectral_cache.len(),
                spectral_count,
                "{label}: decoder spectral cache count must match encoder"
            );
            if !enc.vram_resident {
                assert_eq!(
                    d1, enc.ref_bgra,
                    "{label}: Pass 1 decoder/encoder ref drift"
                );
            }

            // Stage-1 Pass 2 (Spectral HF): drain all FastDct chunks
            let mut hf_bytes = 0usize;
            while enc.pending_refresh_stage() == Some(RefreshStage::FastDct) {
                let pkt = enc.encode_lossless_refresh(512, 512 * 1024).unwrap();
                hf_bytes += pkt.payload.len();
                let d_hf = dec.decode(w, h, &pkt.payload).unwrap();
                if !enc.vram_resident {
                    assert_eq!(
                        d_hf, enc.ref_bgra,
                        "{label}: Pass 2 HF decoder/encoder ref drift"
                    );
                }
            }
            assert!(
                enc.spectral_pending.is_empty() && dec.spectral_cache.is_empty(),
                "{label}: spectral caches must be empty after Stage-1 Pass 2 completes"
            );
            assert!(
                hf_bytes > 0,
                "{label}: expected non-empty HF refinement bytes"
            );

            // Stage-2 Lossless lock-in
            let mut final_img = Vec::new();
            while let Some(pkt) = enc.encode_lossless_refresh(512, 512 * 1024) {
                final_img = dec.decode(w, h, &pkt.payload).unwrap();
            }
            assert_eq!(
                final_img, page1,
                "{label}: Stage-2 lossless refresh must restore 100% bit-exact page1"
            );

            // Interruption safety: switch to page2 (SpectralBase pending), then immediately switch
            // to page3 BEFORE Pass 2 lands, then drain to lossless!
            enc.advance_test_clock(Duration::from_secs(1));
            let p2 = enc_fn(&mut enc, &page2, 75);
            dec.decode(w, h, &p2.payload).unwrap();
            assert!(
                !enc.spectral_pending.is_empty(),
                "{label}: page2 should queue SpectralBase"
            );

            let p3 = enc_fn(&mut enc, &page3, 75);
            let d3 = dec.decode(w, h, &p3.payload).unwrap();
            if !enc.vram_resident {
                assert_eq!(
                    d3, enc.ref_bgra,
                    "{label}: interrupted SpectralBase must stay bit-exact"
                );
            }
            let mut final3 = d3;
            while let Some(pkt) = enc.encode_lossless_refresh(512, 512 * 1024) {
                final3 = dec.decode(w, h, &pkt.payload).unwrap();
            }
            assert_eq!(
                final3, page3,
                "{label}: interrupted SpectralBase must converge to bit-exact page3"
            );
        };

    run_lifecycle(
        "CPU",
        Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
    );

    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("spectral_vram_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gframe = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            texture: tex.clone(),
            view,
            width: w,
            height: h,
            crop_x: 0,
            crop_y: 0,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: None,
        };
        run_lifecycle(
            "VRAM",
            Box::new(move |enc, bgra, q| {
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bgra,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
                enc.encode_gpu_texture(&gframe, q).unwrap()
            }),
        );
    }
}
