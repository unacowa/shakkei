//! What the decoder does to the picture it shows, not to the reference.

use std::sync::Arc;
use std::time::Duration;

use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::refresh::{DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES};
use crate::smart_tile::encode::SmartTileEncoder;
use crate::smart_tile::format::TILE_SIZE;
use crate::smart_tile::postfilter::cdef::{
    apply_cdef_band, apply_cdef_video_tiles, build_cdef_lut, cdef_constrain,
};
use crate::smart_tile::postfilter::chroma::smooth_scaled_chroma_video_tiles;

#[test]
fn cross_tile_video_deblock_smooths_64x64_seams_without_touching_ui_or_ref() {
    let w = 1280u32;
    let h = 768u32;
    let make_frame = |phase: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                if x < 128 {
                    // Crisp flat UI sidebar with 1px border at x=127 and sharp text bars.
                    let is_border = x == 127 || (y % 24 == 0) || ((x % 16 == 4) && (y % 24 < 12));
                    if is_border {
                        fb[o..o + 4].copy_from_slice(&[235, 235, 235, 255]);
                    } else {
                        fb[o..o + 4].copy_from_slice(&[30, 30, 34, 255]);
                    }
                } else {
                    // Moving band-limited natural video waves + soft highlights across
                    // 64x64 tile boundaries so low-Q scaled DCT creates real tile-seam steps.
                    let fx = (x as f64 + phase as f64 * 23.0) / 36.0;
                    let fy = (y as f64 + phase as f64 * 17.0) / 31.0;
                    let r =
                        (128.0 + 72.0 * fx.sin() + 34.0 * (fx * 1.9 + fy).cos()).clamp(8.0, 248.0);
                    let g =
                        (120.0 + 68.0 * fy.cos() + 32.0 * (fx - fy * 1.7).sin()).clamp(8.0, 248.0);
                    let b = (115.0 + 64.0 * (fx * 1.3 + fy * 1.5).sin()).clamp(8.0, 248.0);
                    fb[o] = b as u8;
                    fb[o + 1] = g as u8;
                    fb[o + 2] = r as u8;
                    fb[o + 3] = 255;
                }
            }
        }
        fb
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // Keyframe
    let f0 = make_frame(0);
    let p0 = enc.encode(w, h, &f0, 80);
    let (d0, _) = dec.decode_with_damage(w, h, &p0.payload).unwrap();
    assert_eq!(*dec.bgra, enc.ref_bgra);
    assert_eq!(*d0, f0);

    // 4 consecutive video frames at low quality (Q=28) so video region enters Half/Quarter-Res DCT.
    let mut last_frame = f0;
    let mut last_disp = d0;
    for step in 1..=4u32 {
        let f = make_frame(step);
        let pkt = enc.encode(w, h, &f, 28);
        let (disp, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
        assert_eq!(
            *dec.bgra, enc.ref_bgra,
            "decoder reference buffer must remain 100% bit-exact on step {step}"
        );
        last_frame = f;
        last_disp = disp;
    }

    // 1. UI sidebar (x < 128) must be 100% bit-exact untouched by cross-tile video deblocking.
    for y in 0..h {
        for x in 0..128u32 {
            let o = ((y * w + x) * 4) as usize;
            assert_eq!(
                &last_disp[o..o + 4],
                &last_frame[o..o + 4],
                "cross-tile video deblocking touched lossless UI pixel ({x}, {y})"
            );
        }
    }

    // 2. Measure 64x64 seam discontinuity error (step error vs ground-truth gradient)
    // inside the video region (x >= 192) before vs after display-only deblocking.
    let seam_step_err_mse = |buf: &[u8]| -> f64 {
        let mut sum = 0.0f64;
        let mut n = 0u64;
        for tx in 3..(w / TILE_SIZE) {
            let bx = tx * TILE_SIZE;
            for y in 0..h {
                let o0 = ((y * w + (bx - 1)) * 4) as usize;
                let o1 = ((y * w + bx) * 4) as usize;
                for c in 0..3 {
                    let d_rec = buf[o1 + c] as f64 - buf[o0 + c] as f64;
                    let d_src = last_frame[o1 + c] as f64 - last_frame[o0 + c] as f64;
                    let err = d_rec - d_src;
                    sum += err * err;
                    n += 1;
                }
            }
        }
        for ty in 1..(h / TILE_SIZE) {
            let by = ty * TILE_SIZE;
            for x in 192..w {
                let o0 = (((by - 1) * w + x) * 4) as usize;
                let o1 = ((by * w + x) * 4) as usize;
                for c in 0..3 {
                    let d_rec = buf[o1 + c] as f64 - buf[o0 + c] as f64;
                    let d_src = last_frame[o1 + c] as f64 - last_frame[o0 + c] as f64;
                    let err = d_rec - d_src;
                    sum += err * err;
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f64
    };

    let raw_seam_mse = seam_step_err_mse(&dec.bgra);
    let filt_seam_mse = seam_step_err_mse(&last_disp);
    assert!(
        filt_seam_mse < raw_seam_mse * 0.90,
        "expected cross-tile deblocking to reduce 64x64 seam step error by >= 10% (raw={raw_seam_mse:.2}, filtered={filt_seam_mse:.2})"
    );

    // 3. After idle lossless refresh completes, decode_with_damage must return zero-copy exact ref.
    let mut final_disp = last_disp;
    while let Some(rp) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let (d, _) = dec.decode_with_damage(w, h, &rp.payload).unwrap();
        assert_eq!(*dec.bgra, enc.ref_bgra);
        final_disp = d;
    }
    assert!(
        Arc::ptr_eq(&final_disp, &dec.bgra),
        "after lossless convergence, display_bgra must be zero-copy Arc::clone(&dec.bgra)"
    );
    assert_eq!(*final_disp, last_frame);
}

#[test]
fn cdef_lut_and_multiband_match_reference() {
    for strength in 1..=24 {
        let lut = build_cdef_lut(strength, 5);
        for diff in -255..=255i32 {
            assert_eq!(
                lut[(diff + 255) as usize] as i32,
                cdef_constrain(diff, strength, 5),
                "CDEF LUT mismatch for strength={strength} diff={diff}"
            );
        }
    }
    // Non-multiple-of-64 grid large enough to trigger multi-threaded band splitting (>= 48 tiles, >= 4 rows).
    let w = 540usize;
    let h = 390usize;
    let cols = w.div_ceil(TILE_SIZE as usize);
    let rows = h.div_ceil(TILE_SIZE as usize);
    assert!(cols * rows >= 48 && rows >= 4);
    let mut frame_mt = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            frame_mt[off] = ((x * 13 + y * 7) % 256) as u8;
            frame_mt[off + 1] = (((x * 5) ^ (y * 11)) % 256) as u8;
            frame_mt[off + 2] = ((x * 3 + y * 17) % 256) as u8;
            frame_mt[off + 3] = 255;
        }
    }
    let mut frame_st = frame_mt.clone();
    let scales: Vec<u8> = (0..cols * rows)
        .map(|i| match i % 5 {
            0 => 0,
            1 => 2,
            _ => 1,
        })
        .collect();
    let base_pri = (((70i32 - 50i32) * 12) / 50).clamp(2, 12);
    apply_cdef_band(&mut frame_st, w, h, cols, 0, rows, 0, &scales, base_pri, 5);
    apply_cdef_video_tiles(&mut frame_mt, w, h, cols, rows, &scales, 50);
    assert_eq!(frame_mt, frame_st, "multi-band CDEF must match single-band");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn cdef_avx2_matches_scalar_lut_bit_exact() {
    use crate::smart_tile::postfilter::cdef::apply_cdef_band_avx2;
    use crate::smart_tile::FORCE_SCALAR;

    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let w = 136usize;
    let h = 136usize;
    let cols = w.div_ceil(TILE_SIZE as usize);
    let rows = h.div_ceil(TILE_SIZE as usize);
    let mut scales = vec![1u8; cols * rows];
    scales[1] = 2;
    scales[cols] = 4;
    let mut base = vec![0u8; w * h * 4];
    let mut rng = 0x1234_5678_9abc_def0u64;
    for y in 0..h {
        for x in 0..w {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let i = (y * w + x) * 4;
            base[i] = (rng >> 56) as u8;
            base[i + 1] = (rng >> 48) as u8;
            base[i + 2] = (rng >> 40) as u8;
            base[i + 3] = if x == 20 && y == 20 { 128 } else { 255 };
        }
    }
    for quality in [28u8, 50, 64] {
        let base_pri = (((70i32 - quality as i32) * 12) / 50).clamp(2, 12);
        let mut avx = base.clone();
        let mut scalar = base.clone();
        // SAFETY: the CPU has AVX2, as checked above.
        unsafe {
            apply_cdef_band_avx2(&mut avx, w, h, cols, 0, rows, 0, &scales, base_pri, 5);
        }
        // Temporarily force scalar path via `with_simd_override` or run helper with SIMD off.
        let prev = FORCE_SCALAR.with(|c| {
            let p = c.get();
            c.set(true);
            p
        });
        apply_cdef_band(&mut scalar, w, h, cols, 0, rows, 0, &scales, base_pri, 5);
        FORCE_SCALAR.with(|c| c.set(prev));
        assert_eq!(
            avx, scalar,
            "CDEF AVX2 mismatch vs scalar LUT at Q{quality}"
        );
    }
}

#[test]
fn smooth_scaled_chroma_removes_4x4_staircase_and_keeps_grayscale_exact() {
    let w = 128usize;
    let h = 128usize;
    let cols = 2usize;
    let rows = 2usize;
    let scales = [2u8; 4];

    // 1. Grayscale must be untouched bit-for-bit.
    let mut gray_ref = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let v = ((x * 2 + y) & 0xFF) as u8;
            let i = (y * w + x) * 4;
            gray_ref[i] = v;
            gray_ref[i + 1] = v;
            gray_ref[i + 2] = v;
            gray_ref[i + 3] = 255;
        }
    }
    let mut gray_disp = gray_ref.clone();
    smooth_scaled_chroma_video_tiles(&mut gray_disp, &gray_ref, w, h, cols, rows, &scales);
    assert_eq!(gray_disp, gray_ref, "grayscale must remain bit-exact");

    // 2. 4x4 block-quantized red/green gradient should smooth across x%4==3->0 boundaries
    //    while leaving ref_bgra untouched.
    let mut color_ref = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let bx = (x / 4) as i32;
            let by = (y / 4) as i32;
            let r = (128 + (bx - 16) * 4).clamp(20, 235) as u8;
            let g = (128 - (by - 16) * 4).clamp(20, 235) as u8;
            let b = 120u8;
            let i = (y * w + x) * 4;
            color_ref[i] = b;
            color_ref[i + 1] = g;
            color_ref[i + 2] = r;
            color_ref[i + 3] = 255;
        }
    }
    let color_orig = color_ref.clone();
    let mut color_disp = color_ref.clone();
    smooth_scaled_chroma_video_tiles(&mut color_disp, &color_ref, w, h, cols, rows, &scales);
    assert_eq!(color_ref, color_orig, "reference buffer must never mutate");

    let boundary_ratio = |buf: &[u8]| -> (f64, f64) {
        let (mut c_sum, mut c_n, mut i_sum, mut i_n) = (0u64, 0u64, 0u64, 0u64);
        for y in 8..(h - 8) {
            for x in 8..(w - 9) {
                let o = (y * w + x) * 4;
                let d = ((buf[o + 2] as i32 - buf[o + 1] as i32)
                    - (buf[o + 6] as i32 - buf[o + 5] as i32))
                    .unsigned_abs() as u64;
                if x % 4 == 3 {
                    c_sum += d;
                    c_n += 1;
                } else {
                    i_sum += d;
                    i_n += 1;
                }
            }
        }
        (c_sum as f64 / c_n as f64, i_sum as f64 / i_n as f64)
    };
    let (b_before, i_before) = boundary_ratio(&color_orig);
    let (b_after, i_after) = boundary_ratio(&color_disp);
    assert_eq!(i_before, 0.0);
    assert!(
        b_before > 3.5,
        "expected sharp 4x4 step before, got {b_before}"
    );
    assert!(
        b_after < b_before * 0.45,
        "expected smoothed 4x4 step after: before={b_before:.2} after={b_after:.2}"
    );
    assert!(
        i_after > 0.5,
        "expected smooth interpolation inside 4x4 block: {i_after:.2}"
    );
}

/// The window copies only the damage of each picture, so that has to cover what the filters did to
/// tiles that were not sent again.
#[test]
fn damage_covers_what_the_filters_change_in_tiles_not_sent_again() {
    let (w, h) = (512u32, 256u32);
    // Two videos side by side; each stands still while its phase does.
    let make_frame = |left: u32, right: u32| -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            let phase = if x < 256 { left } else { right } as f32;
            let (fx, fy) = (x as f32 / 9.0 + phase * 1.7, y as f32 / 7.0 - phase * 1.1);
            let grain = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) >> 28;
            let v = 120.0 + 70.0 * fx.sin() + 40.0 * (fx * 0.3 + fy).cos();
            buf.extend_from_slice(&[v as u8, (v * 0.8) as u8 + grain as u8, 255 - v as u8, 255]);
        }
        buf
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let mut window = vec![0u8; (w * h * 4) as usize];
    let mut stale = Vec::new();
    // The quality decides on the filters: both play, then only the right one.
    let qualities = [90, 60, 60, 60, 60, 60, 74, 90, 90, 60, 40, 90];
    for (i, quality) in (0u32..).zip(qualities) {
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode(w, h, &make_frame(i.min(5), i), quality);
        let (shown, damage) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
        for (x, y, dw, dh) in damage {
            for row in y..y + dh {
                let at = ((row * w as i32 + x) * 4) as usize;
                let end = at + dw as usize * 4;
                window[at..end].copy_from_slice(&shown[at..end]);
            }
        }
        let wrong = window.iter().zip(&*shown).filter(|(a, b)| a != b).count();
        if wrong > 0 {
            stale.push((i, quality, wrong));
        }
        window.copy_from_slice(&shown);
    }
    assert!(stale.is_empty(), "(frame, quality, stale bytes): {stale:?}");
}

/// Copying the frame for the filters takes longer than decoding what a scroll adds to it.
#[test]
fn a_scroll_is_shown_without_a_copy() {
    let (w, h) = (640u32, 512u32);
    // Sharp enough for tiles of the full size, and no two rows alike.
    let page = |scrolled: u32| -> Vec<u8> {
        let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y + scrolled)));
        let shade = |(x, y): (u32, u32)| {
            let grain = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(1_640_531_527)) >> 27;
            let v = 110.0 + 60.0 * (x as f32 / 9.0).sin() + 50.0 * (y as f32 / 7.0).cos();
            [v as u8, (v * 0.8) as u8 + grain as u8, 220 - v as u8, 255]
        };
        pixels.flat_map(shade).collect()
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let mut coded = 0;
    for i in 0..8 {
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode(w, h, &page(i * 24), 60);
        coded += usize::from(i > 0 && pkt.used_lossy);
        let (shown, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
        assert!(Arc::ptr_eq(&shown, &dec.bgra), "frame {i}");
    }
    assert!(coded >= 5, "only {coded} frames had lossy tiles");
}
