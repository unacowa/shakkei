//! Damage, scrolls and motion vectors.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
use std::time::Duration;

use crate::smart_tile::compression::decompress_lz4_bounded;
use crate::smart_tile::decode::{Moved, SmartTileDecoder};
use crate::smart_tile::encode::frame::all_tiles;
use crate::smart_tile::encode::refresh::{
    RefreshStage, DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES,
};
use crate::smart_tile::encode::scroll::{detect_scroll_in_changed_columns, is_taller_than_text};
use crate::smart_tile::encode::track::damaged_tile_mask;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::encode::SmartTileEncoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::format::TILE_SIZE;
use crate::smart_tile::format::{FLAG_PREV_REF, MAX_DECODED_FRAME_BYTES};
use crate::smart_tile::{apply_test_overrides, rans};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, vram};

#[test]
fn damaged_tile_mask_marks_touched_tiles() {
    // 3x2 tiles over a 150x100 frame.
    let mask = damaged_tile_mask(&[(60, 10, 10, 10), (140, 90, 50, 50)], 150, 100, 3, 2);
    assert_eq!(mask, vec![true, true, false, false, false, true]);
    assert_eq!(damaged_tile_mask(&[], 150, 100, 3, 2), vec![false; 6]);
    assert_eq!(
        damaged_tile_mask(&[(500, 500, 10, 10), (0, 0, 0, 10)], 150, 100, 3, 2),
        vec![false; 6]
    );
}

#[test]
fn encode_with_damage_compares_only_damaged_tiles() {
    let (w, h) = (256u32, 128u32);
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let mut frame = vec![0x40u8; (w * h * 4) as usize];
    let key = enc.encode_with_damage(w, h, &frame, 90, Some(&[]));
    assert!(key.is_keyframe, "damage never skips a keyframe's tiles");
    assert_eq!(key.dirty_tiles, 8);
    dec.decode(w, h, &key.payload).unwrap();

    let paint = |frame: &mut [u8], x: u32, y: u32, v: u8| {
        let i = ((y * w + x) * 4) as usize;
        frame[i..i + 4].copy_from_slice(&[v, v, v, 0xff]);
    };
    // Two tiles change; damage names one of them and an unchanged one.
    paint(&mut frame, 10, 10, 0x90);
    paint(&mut frame, 200, 100, 0x90);
    let pkt = enc.encode_with_damage(w, h, &frame, 90, Some(&[(0, 0, 20, 20), (70, 70, 4, 4)]));
    assert!(!pkt.is_keyframe);
    assert_eq!(pkt.dirty_tiles, 1);
    let out = dec.decode(w, h, &pkt.payload).unwrap();
    assert_eq!(
        &out[((10 * w + 10) * 4) as usize..][..4],
        &[0x90, 0x90, 0x90, 0xff]
    );
    // The undamaged change is trusted away, as a compositor would.
    assert_eq!(&out[((100 * w + 200) * 4) as usize..][..4], &[0x40; 4]);

    // Full damage finds it.
    let pkt = enc.encode_with_damage(w, h, &frame, 90, None);
    assert_eq!(pkt.dirty_tiles, 1);
    let out = dec.decode(w, h, &pkt.payload).unwrap();
    assert_eq!(
        &out[((100 * w + 200) * 4) as usize..][..4],
        &[0x90, 0x90, 0x90, 0xff]
    );

    // No damage: nothing is encoded.
    let pkt = enc.encode_with_damage(w, h, &frame, 90, Some(&[]));
    assert_eq!(pkt.dirty_tiles, 0);
}

#[test]
fn a_scroll_is_looked_for_in_three_rows_on_end() {
    let may_scroll = |rows: &[usize]| {
        let changed: Vec<_> = all_tiles((3840, 2160))
            .filter(|&(tx, ty, ..)| tx < 9 && rows.contains(&ty))
            .collect();
        is_taller_than_text(&changed)
    };
    // A highlighted line of text with a status bar, wherever they meet the tiles.
    assert!(!may_scroll(&[1, 2, 32, 33]));
    assert!(!may_scroll(&[0, 33]));
    assert!(!may_scroll(&[]));
    assert!(may_scroll(&[1, 2, 3]));
    assert!(may_scroll(&[0, 5, 31, 32, 33]));
}

/// Two parts of the window moved, by as many lines each.
#[test]
fn of_two_equal_scrolls_the_shorter_is_found_every_time() {
    let (w, h) = (512usize, 512usize);
    let screen = |parts: [(usize, usize); 2]| {
        let mut px = vec![255u8; w * h * 4];
        for (part, top) in parts {
            for y in 0..120 {
                for x in 0..w {
                    let n = ((part + y) * 40_503 + x * 9_176).wrapping_mul(2_654_435_761);
                    let at = ((top + y) * w + x) * 4;
                    px[at..at + 3].fill((n >> 20) as u8);
                }
            }
        }
        px
    };
    let prev = screen([(0, 20), (1000, 300)]);
    for (first, second, dy) in [(60, 308, 8), (28, 340, 8), (28, 292, 8)] {
        let cur = screen([(0, first), (1000, second)]);
        // A hash map has another order each time.
        for _ in 0..20 {
            let op = detect_scroll_in_changed_columns(&prev, &cur, w as u32, h as u32, (0, w));
            let op = op.expect("no scroll found");
            assert_eq!(i32::from(op.dst_y) - i32::from(op.src_y), dy);
        }
    }
}

/// Short lines at the left edge of a 4K terminal, scrolled one line.
#[test]
fn short_lines_at_the_left_edge_of_a_wide_window_scroll_as_a_move() {
    let (w, h, line_h) = (3840u32, 2160u32, 19usize);
    let screen = |first_line: usize| {
        let mut px = vec![40u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            let line = first_line + y / line_h;
            for x in 0..(20 + line * 7 % 25) * 10 {
                // Pseudo-random strokes, so that no two lines look alike.
                let stroke = (line * 40_503 + (x / 2) * 9_176 + (y % line_h / 2) * 30_011)
                    .wrapping_mul(2_654_435_761);
                if y % line_h > 3 && (stroke >> 20) % 7 < 2 {
                    let off = (y * w as usize + x) * 4;
                    px[off..off + 3].fill(220);
                }
            }
        }
        px.iter_mut().skip(3).step_by(4).for_each(|a| *a = 255);
        px
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let first = enc.encode(w, h, &screen(0), 90);
    dec.decode(w, h, &first.payload).expect("keyframe");
    // Lines arriving slowly, then every frame.
    for step in 1..13 {
        let cur = screen(step);
        let gap_ms = if step < 5 { 1000 } else { 16 };
        enc.advance_test_clock(Duration::from_millis(gap_ms));
        let pkt = enc.encode(w, h, &cur, 90);
        assert!(pkt.had_copy_rect, "step {step}: not sent as a move");
        assert!(
            pkt.payload.len() < 20_000,
            "step {step}: {} bytes",
            pkt.payload.len()
        );
        let out = dec.decode(w, h, &pkt.payload).expect("scroll");
        assert_eq!(
            enc.ref_bgra, *out,
            "step {step}: client differs from server"
        );
    }
}

#[test]
fn vertical_subregion_scroll_uses_copy_rect_and_stays_lossless() {
    let w = 512u32;
    let h = 512u32;
    let mut frame1 = vec![0u8; (w * h * 4) as usize];
    // Fixed left sidebar (0..96) + fixed top bar (0..48) + scrolling text-like pattern.
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            if x < 96 || y < 48 {
                // Textured fixed sidebar & top bar (distinct per row/col so shifting breaks match).
                frame1[idx] = (40 + ((y * 7 + x) % 50)) as u8;
                frame1[idx + 1] = 40;
                frame1[idx + 2] = 45;
                frame1[idx + 3] = 255;
            } else {
                // Distinct per-row pattern so scroll hashes are unique.
                let v = ((y.wrapping_mul(37) ^ x.wrapping_mul(17)) & 0xFF) as u8;
                frame1[idx] = v;
                frame1[idx + 1] = v.wrapping_add((y & 0xFF) as u8);
                frame1[idx + 2] = v.wrapping_mul(3);
                frame1[idx + 3] = 255;
            }
        }
    }

    // Scroll content region (x >= 96, y >= 48) UP by 24 pixels.
    let mut frame2 = frame1.clone();
    let dy = 24u32;
    for y in 48..(h - dy) {
        for x in 96..w {
            let src = (((y + dy) * w + x) * 4) as usize;
            let dst = ((y * w + x) * 4) as usize;
            frame2[dst..dst + 4].copy_from_slice(&frame1[src..src + 4]);
        }
    }
    // Newly revealed strip at the bottom.
    for y in (h - dy)..h {
        for x in 96..w {
            let dst = ((y * w + x) * 4) as usize;
            frame2[dst] = 200;
            frame2[dst + 1] = 180;
            frame2[dst + 2] = 160;
            frame2[dst + 3] = 255;
        }
    }

    let op = detect_scroll_in_changed_columns(&frame1, &frame2, w, h, (0, w as usize))
        .expect("should detect vertical scroll");
    assert_eq!(op.src_y as i32 - op.dst_y as i32, dy as i32);
    assert!(op.dst_x >= 96);
    assert!(op.dst_y >= 48);

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    let p1 = enc.encode(w, h, &frame1, 80);
    assert!(p1.is_keyframe);
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(d1, frame1);

    let p2 = enc.encode(w, h, &frame2, 80);
    assert!(!p2.is_keyframe);
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(d2, enc.ref_bgra);
    // Purely stationary sidebar tile column (x = 0..64) must remain 100% untouched even before refresh.
    for y in 0..h {
        for x in 0..64u32 {
            let idx = ((y * w + x) * 4) as usize;
            assert_eq!(&d2[idx..idx + 4], &frame2[idx..idx + 4]);
        }
    }
    while let Some(refresh) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &refresh.payload).unwrap();
    }
    assert_eq!(*dec.bgra, frame2);
}

#[test]
fn per_tile_mv_skip_and_mv_inter_handle_scroll_without_pulling_stationary_ui() {
    let w = 640u32;
    let h = 512u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // Stationary left sidebar (x < 100, straddling tile col 1) + stationary top bar (y < 40)
    // + richly textured scrolling content area.
    let make_frame = |scroll_y: u32, jitter: i32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                if x < 100 || y < 40 {
                    buf[idx] = (40 + ((y * 7 + x * 3) % 50)) as u8;
                    buf[idx + 1] = 42;
                    buf[idx + 2] = 48;
                    buf[idx + 3] = 255;
                } else {
                    let sy = y + scroll_y;
                    let hi = (sy >> 8).wrapping_mul(19);
                    let v = ((sy.wrapping_mul(37) ^ x.wrapping_mul(17) ^ hi) & 0xFF) as i32;
                    buf[idx] = (v + jitter).clamp(0, 255) as u8;
                    buf[idx + 1] = (((v + ((sy.wrapping_mul(3) + hi) as i32 & 0xFF)) & 0xFF)
                        + jitter)
                        .clamp(0, 255) as u8;
                    buf[idx + 2] = (((v * 3 + hi as i32) & 0xFF) + jitter).clamp(0, 255) as u8;
                    buf[idx + 3] = 255;
                }
            }
        }
        buf
    };

    let f0 = make_frame(0, 0);
    let p0 = enc.encode(w, h, &f0, 80);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    // 1. Exact scroll by 24px: interior scrolled tiles use 0-byte lossless MODE_MV_SKIP.
    let f1 = make_frame(24, 0);
    let p1 = enc.encode(w, h, &f1, 80);
    assert!(p1.had_copy_rect, "should detect frame scroll MV");
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(d1, enc.ref_bgra);
    // Interior scrolled region (x >= 128, y in 64..h-64) must already be 100% bit-exact lossless!
    for y in 64..(h - 64) {
        for x in 128..w {
            let idx = ((y * w + x) * 4) as usize;
            assert_eq!(&d1[idx..idx + 4], &f1[idx..idx + 4]);
        }
    }
    // Stationary sidebar (x < 100, including straddling tile x=64..100) must not be pulled along.
    for y in 0..h {
        for x in 0..64u32 {
            let idx = ((y * w + x) * 4) as usize;
            assert_eq!(&d1[idx..idx + 4], &f1[idx..idx + 4]);
        }
    }

    // 2. Smooth scroll with subpixel antialiasing jitter (+2): exercises MV-Inter DCT residual.
    let f2 = make_frame(48, 2);
    let p2 = enc.encode(w, h, &f2, 76);
    assert!(p2.had_copy_rect, "should detect smooth-scroll MV");
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(
        d2, enc.ref_bgra,
        "MV-Inter DCT reference must stay bit-exact"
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
fn local_2d_mv_handles_diagonal_panning_video_with_bit_exact_reference() {
    let w = 640u32;
    let h = 512u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // Richly textured 2D landscape panning diagonally by (+9, +7) per frame with subtle film grain.
    let make_pan_frame = |step: i32| -> Vec<u8> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (step as u64);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let grain = ((s >> 61) as i32) - 2; // [-2, +2]
                let wx = x as i32 - step * 9;
                let wy = y as i32 - step * 7;
                // Multi-frequency 2D texture so diagonal pan has a sharp unique SAD minimum.
                let pat1 = ((wx.wrapping_mul(5) + wy.wrapping_mul(3)) & 63) * 3;
                let pat2 = (((wx >> 3) ^ (wy >> 3)).wrapping_mul(29) & 127) + 40;
                let idx = ((y * w + x) * 4) as usize;
                buf[idx] = (pat1 + grain).clamp(0, 255) as u8;
                buf[idx + 1] = (pat2 + grain).clamp(0, 255) as u8;
                buf[idx + 2] = (((pat1 + pat2) / 2) + grain).clamp(0, 255) as u8;
                buf[idx + 3] = 255;
            }
        }
        buf
    };

    let f0 = make_pan_frame(0);
    let p0 = enc.encode(w, h, &f0, 75);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    let f1 = make_pan_frame(1);
    let p1 = enc.encode(w, h, &f1, 60);
    assert!(
        !p1.had_copy_rect,
        "diagonal pan should not trigger 1D scroll MV"
    );
    assert!(p1.used_lossy);
    let raw1 = decompress_lz4_bounded(&p1.payload, MAX_DECODED_FRAME_BYTES).unwrap();
    assert_ne!(
        raw1[1] & FLAG_PREV_REF,
        0,
        "expected diagonal pan to use per-tile 2D local MVs (FLAG_PREV_REF)"
    );
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(
        d1, enc.ref_bgra,
        "2D local MV reference must match bit-for-bit"
    );

    let f2 = make_pan_frame(2);
    let p2 = enc.encode(w, h, &f2, 50);
    assert!(p2.used_lossy);
    let d2 = dec.decode(w, h, &p2.payload).unwrap();
    assert_eq!(
        d2, enc.ref_bgra,
        "consecutive 2D local MV frame must stay bit-exact"
    );

    while let Some(chunk) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &chunk.payload).unwrap();
    }
    assert_eq!(*dec.bgra, f2);
}

#[test]
fn subpixel_hpel_motion_and_rans_entropy_coding_are_bit_exact() {
    // 1. Verify 4-way interleaved rANS roundtrip across empty, constant, sparse, and dense random payloads.
    assert_eq!(
        rans::decompress_rans_bounded(&rans::compress_rans_prepend_size(&[]), 1024).unwrap(),
        Vec::<u8>::new()
    );
    let const_buf = vec![42u8; 777];
    assert_eq!(
        rans::decompress_rans_bounded(&rans::compress_rans_prepend_size(&const_buf), 1024).unwrap(),
        const_buf
    );

    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut skew_buf = Vec::with_capacity(8195);
    for _ in 0..8195 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let r = (rng >> 56) as u8;
        // Realistic skewed DCT RLE symbol distribution (zeros & small tokens dominate)
        skew_buf.push(if r < 150 {
            0
        } else if r < 210 {
            1
        } else if r < 240 {
            255
        } else {
            r
        });
    }
    let rans_comp = rans::compress_rans_prepend_size(&skew_buf);
    let lz4_comp = lz4_flex::compress_prepend_size(&skew_buf);
    assert!(
        rans_comp.len() < lz4_comp.len(),
        "expected rANS ({} B) to compress skewed DCT distribution smaller than LZ4 ({} B)",
        rans_comp.len(),
        lz4_comp.len()
    );
    assert_eq!(
        rans::decompress_rans_bounded(&rans_comp, 16384).unwrap(),
        skew_buf
    );

    // 2. Verify fractional half-pixel (`1.5 px`, `-2.5 px`) diagonal panning video across GPU, AVX2 SIMD, and Scalar!
    let w = 640u32;
    let h = 512u32;
    let world_w = (w * 2 + 128) as usize;
    let world_h = (h * 2 + 128) as usize;
    let mut world = vec![0u8; world_w * world_h * 3];
    for wy in 0..world_h {
        for wx in 0..world_w {
            let idx = (wy * world_w + wx) * 3;
            let v0 = (((wx * 3 + wy * 5) >> 1) & 0xFF) as u8;
            let v1 = (((wx ^ wy) >> 1) & 0xFF) as u8;
            let v2 = (((wx * 7).wrapping_sub(wy * 3) >> 2) & 0xFF) as u8;
            world[idx] = v0;
            world[idx + 1] = v1;
            world[idx + 2] = v2;
        }
    }
    // Sample `world` at half-pixel shifts `(step * 3, step * 5)` (i.e. +1.5 px, +2.5 px per frame!)
    let sample_hpel_frame = |step: usize| -> Vec<u8> {
        let ox = 32 + step * 3;
        let oy = 32 + step * 5;
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let wx = ox + x * 2;
                let wy = oy + y * 2;
                let widx = (wy * world_w + wx) * 3;
                let didx = (y * w as usize + x) * 4;
                fb[didx] = world[widx];
                fb[didx + 1] = world[widx + 1];
                fb[didx + 2] = world[widx + 2];
                fb[didx + 3] = 255;
            }
        }
        fb
    };

    let f0 = sample_hpel_frame(0);
    let f1 = sample_hpel_frame(1);
    let f2 = sample_hpel_frame(2);

    let (p1_scal, p2_scal, enc_scal, p1_simd, p2_simd, enc_simd) = {
        struct OverrideReset;
        impl Drop for OverrideReset {
            fn drop(&mut self) {
                apply_test_overrides((false, false));
            }
        }
        let _reset = OverrideReset;
        apply_test_overrides((true, true));
        let mut enc_scal = SmartTileEncoder::new();
        let _ = enc_scal.encode(w, h, &f0, 75);
        let p1_scal = enc_scal.encode(w, h, &f1, 75);
        let p2_scal = enc_scal.encode(w, h, &f2, 75);

        apply_test_overrides((false, true));
        let mut enc_simd = SmartTileEncoder::new();
        let _ = enc_simd.encode(w, h, &f0, 75);
        let p1_simd = enc_simd.encode(w, h, &f1, 75);
        let p2_simd = enc_simd.encode(w, h, &f2, 75);
        (p1_scal, p2_scal, enc_scal, p1_simd, p2_simd, enc_simd)
    };

    assert_eq!(
        p1_simd.payload, p1_scal.payload,
        "Half-pel SIMD vs Scalar packet 1 mismatch"
    );
    assert_eq!(
        p2_simd.payload, p2_scal.payload,
        "Half-pel SIMD vs Scalar packet 2 mismatch"
    );
    assert_eq!(enc_simd.ref_bgra, enc_scal.ref_bgra);

    let mut dec_clean = SmartTileDecoder::new();
    let mut enc_gpu = SmartTileEncoder::new();
    let p0_gpu = enc_gpu.encode(w, h, &f0, 75);
    let d0 = dec_clean.decode(w, h, &p0_gpu.payload).unwrap();
    assert_eq!(
        d0, enc_gpu.ref_bgra,
        "Decoded frame 0 must match GPU encoder reference"
    );

    let p1_gpu = enc_gpu.encode(w, h, &f1, 75);
    let d1 = dec_clean.decode(w, h, &p1_gpu.payload).unwrap();
    assert_eq!(
        d1, enc_gpu.ref_bgra,
        "Decoded frame 1 must match GPU encoder reference"
    );

    let p2_gpu = enc_gpu.encode(w, h, &f2, 75);
    let d2 = dec_clean.decode(w, h, &p2_gpu.payload).unwrap();

    assert_eq!(
        p1_gpu.payload, p1_simd.payload,
        "Half-pel GPU vs SIMD packet 1 mismatch"
    );
    assert_eq!(
        p2_gpu.payload, p2_simd.payload,
        "Half-pel GPU vs SIMD packet 2 mismatch"
    );
    assert_eq!(
        d2, enc_gpu.ref_bgra,
        "Decoded frame 2 must match GPU encoder reference"
    );
    assert_eq!(
        d2, enc_scal.ref_bgra,
        "Decoded frame 2 must match Scalar encoder reference"
    );

    // Verify that the lossy half-pel packets actually engaged two-stage LZ4 + rANS entropy coding!
    let hdr1 = u32::from_le_bytes([
        p1_gpu.payload[0],
        p1_gpu.payload[1],
        p1_gpu.payload[2],
        p1_gpu.payload[3],
    ]);
    assert_ne!(
        hdr1 & rans::RANS_MAGIC_BIT,
        0,
        "Expected lossy SmartTilePacket to select LZ4 + 4-way rANS compression"
    );
}

#[test]
fn smooth_scroll_antialiased_text_stays_crisp_with_near_mv_skip_and_converges_losslessly() {
    let w = 640u32;
    let h = 512u32;

    // Render antialiased text lines at fractional subpixel vertical offset `scroll_y`
    // (simulating smooth-scrolling with FreeType/Skia subpixel glyph hinting).
    let make_smooth_scroll_frame = |scroll_y: f32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for px in fb.as_chunks_mut::<4>().0 {
            *px = [0x1e, 0x1e, 0x1e, 255];
        }
        // Stationary left sidebar (x < 80)
        for y in 0..h {
            for x in 0..80u32 {
                let o = ((y * w + x) * 4) as usize;
                fb[o..o + 4].copy_from_slice(&[0x28, 0x28, 0x2c, 255]);
            }
        }
        // Smooth-scrolled antialiased horizontal/vertical glyph strokes in main pane
        // with realistic varying line lengths and indentation (like code/prose).
        for y in 0..h {
            let wy = y as f32 + scroll_y;
            let line_idx = (wy / 24.0).floor() as i32;
            let local_y = wy - (line_idx as f32) * 24.0;
            let line_hash = (line_idx.wrapping_mul(2654435761u32 as i32) as u32) >> 16;
            let indent = 96 + ((line_hash & 3) * 36);
            let line_end = (indent + 120 + ((line_hash >> 2) % 340)).min(w - 16);
            for x in indent..line_end {
                let ch_idx = (x - 96) / 10;
                let lx = (x - 96) % 10;
                let seed = (line_idx.wrapping_mul(31) ^ (ch_idx as i32).wrapping_mul(17)) & 7;
                // Continuous fractional coverage in [0, 1] along Y for realistic ~2px AA strokes
                let top_bar = (1.5 - (local_y - 5.5).abs()).clamp(0.0, 1.0);
                let mid_bar = (1.5 - (local_y - 11.5).abs()).clamp(0.0, 1.0);
                let stem = if (4.0..=15.0).contains(&local_y) && (lx == 2 || lx == 3) {
                    1.0
                } else {
                    0.0
                };
                let cov = if (1..=7).contains(&lx) {
                    let base = if seed & 1 != 0 { top_bar } else { mid_bar };
                    base.max(stem)
                } else {
                    0.0
                };
                if cov > 0.0 {
                    let o = ((y * w + x) * 4) as usize;
                    let fg: [f32; 3] = match seed % 3 {
                        0 => [214.0, 156.0, 86.0],
                        1 => [176.0, 201.0, 78.0],
                        _ => [212.0, 212.0, 212.0],
                    };
                    for c in 0..3 {
                        fb[o + c] = (30.0 + (fg[c] - 30.0) * cov).round() as u8;
                    }
                }
            }
        }
        fb
    };

    // 1. CPU path: 6 consecutive fractional smooth-scroll frames (13.4 px/frame) at Q=60
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let f0 = make_smooth_scroll_frame(0.0);
    let p0 = enc.encode(w, h, &f0, 80);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    let mut last_frame = f0;
    let mut total_scroll_bytes = 0usize;
    for step in 1..=6u32 {
        let f = make_smooth_scroll_frame(step as f32 * 13.4);
        let pkt = enc.encode(w, h, &f, 60);
        assert!(
            pkt.had_copy_rect,
            "step {step} should detect smooth scroll MV"
        );
        total_scroll_bytes += pkt.payload.len();
        let d = dec.decode(w, h, &pkt.payload).unwrap();
        assert_eq!(
            d, enc.ref_bgra,
            "smooth scroll step {step} must stay bit-exact"
        );
        // Never trigger Stage-1 DCT on smooth-scrolled AA text (stays crisp full-res!)
        assert_ne!(
            enc.pending_refresh_stage(),
            Some(RefreshStage::FastDct),
            "smooth-scrolled AA text should not degrade into low-Q/Half-Res DCT"
        );
        last_frame = f;
    }
    assert!(
        total_scroll_bytes < 60 * 1024,
        "6 smooth-scroll frames should stay very compact via near MV-Skip, got {total_scroll_bytes} B"
    );
    while let Some(rp) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &rp.payload).unwrap();
    }
    assert_eq!(
        *dec.bgra, last_frame,
        "smooth scroll must converge 100% lossless on idle"
    );

    // 2. VRAM GPU path: identical fractional smooth-scroll sequence
    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth_scroll_vram_tex"),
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
        let vf0 = make_smooth_scroll_frame(0.0);
        upload(&vf0);
        let _ = vdec
            .decode(w, h, &venc.encode_gpu_texture(&gframe, 80).unwrap().payload)
            .unwrap();
        let mut v_last = vf0;
        for step in 1..=6u32 {
            let f = make_smooth_scroll_frame(step as f32 * 13.4);
            upload(&f);
            let pkt = venc.encode_gpu_texture(&gframe, 60).unwrap();
            assert!(
                pkt.had_copy_rect,
                "VRAM step {step} should detect smooth scroll MV"
            );
            let _ = vdec.decode(w, h, &pkt.payload).unwrap();
            // Already-on-screen scrolled tiles (top rows) must stay crisp via MODE_MV_SKIP
            // (Lossless/TextRamp) without dropping into Half/Quarter-Res DCT.
            let cols = (w / TILE_SIZE) as usize;
            let mut crisp_scrolled = 0usize;
            let mut total_scrolled = 0usize;
            for ty in 0..5usize {
                for tx in 2..9usize {
                    total_scrolled += 1;
                    let fid = venc.tiles[ty * cols + tx].fidelity;
                    assert!(
                        !matches!(fid, TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }),
                        "VRAM scrolled tile ({tx},{ty}) on step {step} dropped to scaled DCT: {fid:?}"
                    );
                    if matches!(fid, TileFidelity::Lossless | TileFidelity::TextRamp) {
                        crisp_scrolled += 1;
                    }
                }
            }
            assert!(
                crisp_scrolled * 10 >= total_scrolled * 8,
                "expected >= 80% of VRAM scrolled tiles to stay crisp via MV-Skip on step {step}, got {crisp_scrolled}/{total_scrolled}"
            );
            v_last = f;
        }
        while let Some(rp) =
            venc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = vdec.decode(w, h, &rp.payload).unwrap();
        }
        assert_eq!(
            *vdec.bgra, v_last,
            "VRAM smooth scroll must converge 100% lossless on idle"
        );
    }
}

/// Paragraphs of dark text on white with wide gaps, `offset` pixels down a long page, and a thin
/// line in each gap if `ruled`.
fn paragraphs((w, h): (u32, u32), page: u32, offset: u32, ruled: bool) -> Vec<u8> {
    let mut buf = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let wy = y + offset;
            let cell = (wy / 20 + page).wrapping_mul(7919) ^ (x / 10).wrapping_mul(104_729);
            let ink = wy % 190 < 100
                && (3..17).contains(&(wy % 20))
                && (cell >> ((x % 10 / 2) + (wy % 20 / 4))) & 1 == 1;
            buf.extend_from_slice(&match ink {
                true => [30, 30, 30, 255],
                false if ruled && wy % 190 == 140 => [200, 200, 200, 255],
                false => [255; 4],
            });
        }
    }
    buf
}

/// The largest error in the 16x16 blocks of `src` that are white, as is all within 8 pixels of
/// them: what rings around letters does not count, wherever it scrolls to.
fn error_on_plain_blocks(src: &[u8], shown: &[u8], (w, h): (u32, u32)) -> u8 {
    let row = |buf: &[u8], x: u32, y: u32, len: u32| -> Vec<u8> {
        buf[((y * w + x) * 4) as usize..][..len as usize * 4].to_vec()
    };
    let mut worst = 0;
    for by in (16..h - 32).step_by(16) {
        for bx in (16..w - 32).step_by(16) {
            if (by - 8..by + 24).any(|y| row(src, bx - 8, y, 32) != [255; 128]) {
                continue;
            }
            for y in by..by + 16 {
                let darkest = row(shown, bx, y, 16).into_iter().min();
                worst = worst.max(255 - darkest.unwrap());
            }
        }
    }
    worst
}

/// The jumps are too far for most of a tile to be found again, as in a fast scroll, and `0` is
/// another page, as behind another tab.
const JUMPS: [u32; 9] = [917, 917, 480, 0, 970, 333, 0, 610, 45];

fn check_plain_blocks(size: (u32, u32), mut encode: impl FnMut(&[u8]) -> Vec<u8>) {
    let mut dec = SmartTileDecoder::new();
    let (mut page, mut offset) = (0, 200);
    let first = paragraphs(size, page, offset, false);
    dec.decode(size.0, size.1, &encode(&first)).unwrap();
    let mut errors = Vec::new();
    for (i, jump) in JUMPS.into_iter().enumerate() {
        page += u32::from(jump == 0) * 1000;
        offset += if jump == 0 { 77 } else { jump };
        // The lines go away again while the text only moves.
        let src = paragraphs(size, page, offset, i % 2 == 0);
        let shown = dec.decode(size.0, size.1, &encode(&src)).unwrap();
        errors.push((jump, error_on_plain_blocks(&src, &shown, size)));
    }
    assert!(
        errors.iter().all(|e| e.1 <= 4),
        "remains of old text on plain blocks: {errors:?}"
    );
}

#[test]
fn text_leaves_no_specks_where_the_page_is_plain_after_a_jump() {
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let size = (1600, 1200);
    check_plain_blocks(size, |src| {
        enc.advance_test_clock(Duration::from_millis(16));
        enc.encode(size.0, size.1, src, 90).payload.to_vec()
    });
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn text_leaves_no_specks_where_the_page_is_plain_after_a_jump_on_vram() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping specks test: no wgpu adapter available");
        return;
    };
    let size = (1600, 1200);
    let extent = wgpu::Extent3d {
        width: size.0,
        height: size.1,
        depth_or_array_layers: 1,
    };
    let texture = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("specks_tex"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let frame = vram::GpuTextureFrame {
        engine: Arc::clone(&engine),
        view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        texture: texture.clone(),
        crop_x: 0,
        crop_y: 0,
        width: size.0,
        height: size.1,
        rb_swizzle: false,
        memory: vram::FrameMemory::Private,
        hold: None,
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    check_plain_blocks(size, |src| {
        engine.queue().write_texture(
            texture.as_image_copy(),
            src,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.0 * 4),
                rows_per_image: Some(size.1),
            },
            extent,
        );
        enc.advance_test_clock(Duration::from_millis(16));
        enc.encode_gpu_texture(&frame, 90).unwrap().payload.to_vec()
    });
}

/// Moving the tiles that a packet moved, in the picture before, gives the picture after it.
#[test]
fn what_moved_is_in_the_picture_before() {
    let (w, h) = (1000usize, 700usize);
    // Text-like strokes below a bar and beside another, in a window with odd edges.
    let screen = |top: usize| {
        let mut px = vec![255u8; w * h * 4];
        for (i, p) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            let y = if y < 50 || x < 90 { y } else { y + top };
            let n = (y * 40_503 + x / 2 * 9_176).wrapping_mul(2_654_435_761);
            if y % 20 > 5 && (n >> 20) % 7 < 2 {
                p[..3].fill((n >> 24) as u8 & 63);
            }
        }
        px
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let mut before = Vec::new();
    let mut moved_tiles = 0;
    let mut top = 0;
    for step in [0, 3, 40, 64, 1, 130, 40, 0, 7, 7, 7] {
        top += step;
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode(w as u32, h as u32, &screen(top), 90);
        let after = dec.decode(w as u32, h as u32, &pkt.payload).unwrap();
        if let Some(Moved { by, tiles }) = dec.moved() {
            for tile in (0..tiles.len()).filter(|&t| tiles[t]) {
                moved_tiles += 1;
                let (x, y) = (tile % w.div_ceil(64) * 64, tile / w.div_ceil(64) * 64);
                let len = (w - x).min(64) * 4;
                for row in y..(y + 64).min(h) {
                    let at = (row * w + x) * 4;
                    let from = (row as i32 - by.1) as usize * w + (x as i32 - by.0) as usize;
                    assert!(
                        after[at..at + len] == before[from * 4..from * 4 + len],
                        "top {top}, tile {tile}"
                    );
                }
            }
        }
        before = after;
    }
    assert!(moved_tiles > 500, "only {moved_tiles} tiles moved");
}
