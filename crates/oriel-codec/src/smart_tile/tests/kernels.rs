//! Fast versions (AVX2, NEON, shaders) against the plain ones.

use std::time::{Duration, Instant};

use crate::smart_tile::color::{
    bgra_tile_to_alpha, bgra_tile_to_alpha_half, bgra_tile_to_alpha_quarter, bgra_tile_to_ycbcr420,
    bgra_tile_to_ycbcr420_half, bgra_tile_to_ycbcr420_hpel, bgra_tile_to_ycbcr420_quarter,
    ycbcr420_cfl_to_bgra_tile, ycbcr420_half_to_bgra_tile, ycbcr420_quarter_to_bgra_tile,
    ycbcr420_to_bgra_tile,
};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::compression::decompress_lz4_bounded;
use crate::smart_tile::dct::{dct_8x8, idct_8x8};
use crate::smart_tile::decode::SmartTileDecoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::gpu_batch::encode_tiles_with_gpu;
use crate::smart_tile::encode::lossless::count_identical_pixels;
use crate::smart_tile::encode::motion::{tile_equals, tile_equals_shifted};
use crate::smart_tile::encode::screen::tile_is_opaque;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::scroll::detect_scroll_in_changed_columns;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::tile::{TileBand, TileOutput, TilePolicy};
use crate::smart_tile::encode::SmartTileEncoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::format::{FLAG_FRAME_MV, FLAG_PREV_REF, PACKET_VERSION};
use crate::smart_tile::format::{MAX_DECODED_FRAME_BYTES, TILE_SIZE};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::gpu;
use crate::smart_tile::loop_filter::deblock_and_sao_plane;
use crate::smart_tile::pixels::{xor_decode_row, xor_encode_row};
use crate::smart_tile::postfilter::cdef::{apply_cdef_band, apply_cdef_band_avx2};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
use crate::smart_tile::{apply_test_overrides, simd, FORCE_SCALAR};

#[test]
fn simd_kernels_match_scalar_bit_for_bit() {
    let mut rng = 0x853c_49e6_748f_ea9bu64;
    let mut next_u32 = || -> u32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };

    // 1. 2D 8x8 DCT and IDCT bit-exactness across 256 random blocks (including full [-255, 255] & [-32768, 32768] bounds).
    for iter in 0..256 {
        let mut input = [0i32; 64];
        for v in &mut input {
            *v = match iter {
                0 => -255,
                1 => 255,
                _ => (next_u32() % 511) as i32 - 255,
            };
        }
        let dct_simd = dct_8x8(&input);
        let dct_ref = simd::dct_8x8_scalar(&input);
        assert_eq!(dct_simd, dct_ref, "DCT mismatch on iteration {iter}");

        let idct_simd = idct_8x8(&dct_simd);
        let idct_ref = simd::idct_8x8_scalar(&dct_ref);
        assert_eq!(idct_simd, idct_ref, "IDCT mismatch on iteration {iter}");
    }

    // Also test full valid DCT output range (e.g. DC up to 32768, AC coefficients in [-4096, 4096]) on IDCT.
    let mut extreme_coeffs = [0i32; 64];
    extreme_coeffs[0] = 32_768;
    for (i, v) in extreme_coeffs.iter_mut().enumerate().skip(1) {
        *v = if i % 2 == 0 { 4096 } else { -4096 };
    }
    assert_eq!(
        idct_8x8(&extreme_coeffs),
        simd::idct_8x8_scalar(&extreme_coeffs)
    );

    // 2. Full-res and half-res BGRA <-> YCbCr 4:2:0 conversions (with and without alpha, full 64x64 and partial tiles).
    let fb_w = 140u32;
    let fb_h = 140u32;
    let mut src_bgra = vec![0u8; (fb_w * fb_h * 4) as usize];
    for b in &mut src_bgra {
        *b = (next_u32() & 0xFF) as u8;
    }

    for &(x0, y0, tw, th) in &[
        (0u32, 0u32, 64u32, 64u32),
        (12, 8, 64, 53),
        (64, 64, 45, 37),
    ] {
        // Full-res forward
        let mut y_simd = [0i32; 64 * 64];
        let mut cb_simd = [0i32; 32 * 32];
        let mut cr_simd = [0i32; 32 * 32];
        let mut y_ref = [0i32; 64 * 64];
        let mut cb_ref = [0i32; 32 * 32];
        let mut cr_ref = [0i32; 32 * 32];

        bgra_tile_to_ycbcr420(
            &src_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
            &mut y_simd,
            &mut cb_simd,
            &mut cr_simd,
        );
        simd::bgra_tile_to_ycbcr420_scalar(
            &src_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
            &mut y_ref,
            &mut cb_ref,
            &mut cr_ref,
        );
        assert_eq!(y_simd, y_ref);
        assert_eq!(cb_simd, cb_ref);
        assert_eq!(cr_simd, cr_ref);

        // Full-res inverse (opaque & transparent)
        let mut a_plane = [0i32; 64 * 64];
        bgra_tile_to_alpha(&src_bgra, fb_w, x0, y0, tw, th, &mut a_plane);

        for alpha_opt in [None, Some(&a_plane)] {
            let mut out_simd = vec![0u8; src_bgra.len()];
            let mut out_ref = vec![0u8; src_bgra.len()];
            ycbcr420_to_bgra_tile(
                &y_simd,
                &cb_simd,
                &cr_simd,
                alpha_opt,
                &mut out_simd,
                fb_w,
                x0,
                y0,
                tw,
                th,
            );
            simd::ycbcr420_to_bgra_tile_scalar(
                &y_ref,
                &cb_ref,
                &cr_ref,
                alpha_opt,
                &mut out_ref,
                fb_w,
                x0,
                y0,
                tw,
                th,
            );
            assert_eq!(out_simd, out_ref);
        }

        // Half-res forward
        let mut hy_simd = [0i32; 32 * 32];
        let mut hcb_simd = [0i32; 16 * 16];
        let mut hcr_simd = [0i32; 16 * 16];
        let mut hy_ref = [0i32; 32 * 32];
        let mut hcb_ref = [0i32; 16 * 16];
        let mut hcr_ref = [0i32; 16 * 16];

        bgra_tile_to_ycbcr420_half(
            &src_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
            &mut hy_simd,
            &mut hcb_simd,
            &mut hcr_simd,
        );
        simd::bgra_tile_to_ycbcr420_half_scalar(
            &src_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
            &mut hy_ref,
            &mut hcb_ref,
            &mut hcr_ref,
        );
        assert_eq!(hy_simd, hy_ref);
        assert_eq!(hcb_simd, hcb_ref);
        assert_eq!(hcr_simd, hcr_ref);

        // Half-res inverse (opaque & transparent)
        let mut ha_plane = [0i32; 32 * 32];
        bgra_tile_to_alpha_half(&src_bgra, fb_w, x0, y0, tw, th, &mut ha_plane);

        for alpha_opt in [None, Some(&ha_plane)] {
            let mut out_simd = vec![0u8; src_bgra.len()];
            let mut out_ref = vec![0u8; src_bgra.len()];
            ycbcr420_half_to_bgra_tile(
                &hy_simd,
                &hcb_simd,
                &hcr_simd,
                alpha_opt,
                &mut out_simd,
                fb_w,
                x0,
                y0,
                tw,
                th,
            );
            simd::ycbcr420_half_to_bgra_tile_scalar(
                &hy_ref,
                &hcb_ref,
                &hcr_ref,
                alpha_opt,
                &mut out_ref,
                fb_w,
                x0,
                y0,
                tw,
                th,
            );
            assert_eq!(out_simd, out_ref);
        }

        // Quarter-res forward & inverse (opaque & transparent)
        let mut qy_simd = [0i32; 16 * 16];
        let mut qcb_simd = [0i32; 8 * 8];
        let mut qcr_simd = [0i32; 8 * 8];
        let mut qy_ref = [0i32; 16 * 16];
        let mut qcb_ref = [0i32; 8 * 8];
        let mut qcr_ref = [0i32; 8 * 8];

        bgra_tile_to_ycbcr420_quarter(
            &src_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
            &mut qy_simd,
            &mut qcb_simd,
            &mut qcr_simd,
        );
        simd::bgra_tile_to_ycbcr420_quarter_scalar(
            &src_bgra,
            fb_w,
            x0,
            y0,
            tw,
            th,
            &mut qy_ref,
            &mut qcb_ref,
            &mut qcr_ref,
        );
        assert_eq!(qy_simd, qy_ref);
        assert_eq!(qcb_simd, qcb_ref);
        assert_eq!(qcr_simd, qcr_ref);

        let mut qa_plane = [0i32; 16 * 16];
        bgra_tile_to_alpha_quarter(&src_bgra, fb_w, x0, y0, tw, th, &mut qa_plane);
        for alpha_opt in [None, Some(&qa_plane)] {
            let mut out_simd = vec![0u8; src_bgra.len()];
            let mut out_ref = vec![0u8; src_bgra.len()];
            ycbcr420_quarter_to_bgra_tile(
                &qy_simd,
                &qcb_simd,
                &qcr_simd,
                alpha_opt,
                &mut out_simd,
                fb_w,
                x0,
                y0,
                tw,
                th,
            );
            simd::ycbcr420_quarter_to_bgra_tile_scalar(
                &qy_ref,
                &qcb_ref,
                &qcr_ref,
                alpha_opt,
                &mut out_ref,
                fb_w,
                x0,
                y0,
                tw,
                th,
            );
            assert_eq!(out_simd, out_ref);
        }
    }

    // 3. tile_equals_shifted, tile_is_opaque, count_identical_pixels, and xor_encode/decode_row.
    let mut other_bgra = src_bgra.clone();
    for &(tw, th) in &[(64u32, 64u32), (61, 47), (15, 9)] {
        assert!(tile_equals(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th));
        assert_eq!(
            tile_equals(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
            simd::tile_equals_scalar(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th)
        );
        assert_eq!(
            count_identical_pixels(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
            (tw * th) as usize
        );
    }

    // Flip every 3rd pixel and test count_identical_pixels + tile_equals
    for (i, px) in other_bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if i % 3 == 0 {
            px[1] ^= 0x55;
        }
    }
    for &(tw, th) in &[(64u32, 64u32), (61, 47), (15, 9)] {
        assert_eq!(
            tile_equals(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
            simd::tile_equals_scalar(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th)
        );
        assert_eq!(
            count_identical_pixels(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th),
            simd::count_identical_pixels_scalar(&src_bgra, &other_bgra, fb_w, 4, 4, tw, th)
        );
        assert_eq!(
            tile_is_opaque(&src_bgra, fb_w, 4, 4, tw, th),
            simd::tile_is_opaque_scalar(&src_bgra, fb_w, 4, 4, tw, th)
        );
    }

    // Test opaque detection when all alphas are 255 vs. one non-255 pixel at the tail
    let mut opaque_buf = vec![255u8; (fb_w * fb_h * 4) as usize];
    assert!(tile_is_opaque(&opaque_buf, fb_w, 0, 0, 64, 64));
    assert!(tile_is_opaque(&opaque_buf, fb_w, 0, 0, 61, 47));
    // Perturb the very last pixel's alpha in a 61x47 partial tile
    let last_alpha_idx = ((46 * fb_w + 60) * 4 + 3) as usize;
    opaque_buf[last_alpha_idx] = 254;
    assert!(!tile_is_opaque(&opaque_buf, fb_w, 0, 0, 61, 47));
    assert_eq!(
        tile_is_opaque(&opaque_buf, fb_w, 0, 0, 61, 47),
        simd::tile_is_opaque_scalar(&opaque_buf, fb_w, 0, 0, 61, 47)
    );

    // Test XOR encode/decode row across non-multiple-of-32 lengths
    for len in [256usize, 244, 63, 7, 1] {
        let mut ref_simd = src_bgra[..len].to_vec();
        let mut ref_scalar = ref_simd.clone();
        let cur = &other_bgra[..len];
        let mut out_simd = Vec::new();
        let mut out_scalar = Vec::new();

        xor_encode_row(&mut ref_simd, cur, &mut out_simd);
        simd::xor_encode_row_scalar(&mut ref_scalar, cur, &mut out_scalar);
        assert_eq!(out_simd, out_scalar);
        assert_eq!(ref_simd, ref_scalar);

        let mut dec_simd = src_bgra[..len].to_vec();
        xor_decode_row(&mut dec_simd, &out_simd);
        assert_eq!(&dec_simd[..], cur);
    }

    // Test deblock_and_sao_plane SIMD vs Scalar across full-res, half-res, quarter-res, and partial block grids
    for &(pdim, bx, by, q_dc) in &[
        (64usize, 8usize, 8usize, 8i32),
        (64, 7, 5, 24),
        (32, 4, 4, 16),
        (32, 3, 2, 32),
        (16, 2, 2, 40),
        (8, 1, 1, 12),
    ] {
        let mut p_simd = vec![0i32; pdim * pdim];
        for (k, v) in p_simd.iter_mut().enumerate() {
            *v = (((k * 37) ^ ((k >> 3) * 19)) & 0xFF) as i32;
        }
        let mut p_scal = p_simd.clone();
        deblock_and_sao_plane(&mut p_simd, pdim, bx, by, q_dc);
        simd::deblock_and_sao_plane_scalar(&mut p_scal, pdim, bx, by, q_dc);
        assert_eq!(
            p_simd, p_scal,
            "deblock_and_sao_plane SIMD vs Scalar mismatch for pdim={pdim} {bx}x{by} q_dc={q_dc}"
        );
    }

    // Quick throughput sanity check comparing SIMD vs Scalar kernels.
    let iters = 2000usize;
    let sample_block = [42i32; 64];
    let t0 = Instant::now();
    let mut acc_simd = 0i32;
    for _ in 0..iters {
        let d = dct_8x8(&sample_block);
        let id = idct_8x8(&d);
        acc_simd = acc_simd.wrapping_add(id[0]);
    }
    let d_simd = t0.elapsed();

    let t1 = Instant::now();
    let mut acc_scalar = 0i32;
    for _ in 0..iters {
        let d = simd::dct_8x8_scalar(&sample_block);
        let id = simd::idct_8x8_scalar(&d);
        acc_scalar = acc_scalar.wrapping_add(id[0]);
    }
    let d_scalar = t1.elapsed();
    assert_eq!(acc_simd, acc_scalar);

    let mut y_p = [0i32; 64 * 64];
    let mut cb_p = [0i32; 32 * 32];
    let mut cr_p = [0i32; 32 * 32];
    let mut out_fb = src_bgra.clone();
    let c_iters = 400usize;
    let tc0 = Instant::now();
    for _ in 0..c_iters {
        bgra_tile_to_ycbcr420(
            &src_bgra, fb_w, 0, 0, 64, 64, &mut y_p, &mut cb_p, &mut cr_p,
        );
        ycbcr420_to_bgra_tile(&y_p, &cb_p, &cr_p, None, &mut out_fb, fb_w, 0, 0, 64, 64);
    }
    let dc_simd = tc0.elapsed();

    let tc1 = Instant::now();
    for _ in 0..c_iters {
        simd::bgra_tile_to_ycbcr420_scalar(
            &src_bgra, fb_w, 0, 0, 64, 64, &mut y_p, &mut cb_p, &mut cr_p,
        );
        simd::ycbcr420_to_bgra_tile_scalar(
            &y_p,
            &cb_p,
            &cr_p,
            None,
            &mut out_fb,
            fb_w,
            0,
            0,
            64,
            64,
        );
    }
    let dc_scalar = tc1.elapsed();
    println!(
        "SIMD vs Scalar: DCT+IDCT {:?} vs {:?} ({:.2}x), YCbCr420 {:?} vs {:?} ({:.2}x)",
        d_simd,
        d_scalar,
        d_scalar.as_secs_f64() / d_simd.as_secs_f64().max(1e-9),
        dc_simd,
        dc_scalar,
        dc_scalar.as_secs_f64() / dc_simd.as_secs_f64().max(1e-9),
    );

    // Additional kernel benchmarks: Half-res YCbCr, tile_equals, tile_is_opaque, count_identical_pixels, xor_encode/decode
    let mut hy_p = [0i32; 32 * 32];
    let mut hcb_p = [0i32; 16 * 16];
    let mut hcr_p = [0i32; 16 * 16];
    let th0 = Instant::now();
    for _ in 0..c_iters {
        bgra_tile_to_ycbcr420_half(
            &src_bgra, fb_w, 0, 0, 64, 64, &mut hy_p, &mut hcb_p, &mut hcr_p,
        );
        ycbcr420_half_to_bgra_tile(&hy_p, &hcb_p, &hcr_p, None, &mut out_fb, fb_w, 0, 0, 64, 64);
    }
    let dh_simd = th0.elapsed();

    let th1 = Instant::now();
    for _ in 0..c_iters {
        simd::bgra_tile_to_ycbcr420_half_scalar(
            &src_bgra, fb_w, 0, 0, 64, 64, &mut hy_p, &mut hcb_p, &mut hcr_p,
        );
        simd::ycbcr420_half_to_bgra_tile_scalar(
            &hy_p,
            &hcb_p,
            &hcr_p,
            None,
            &mut out_fb,
            fb_w,
            0,
            0,
            64,
            64,
        );
    }
    let dh_scalar = th1.elapsed();

    // Tile opaque check (10000 tiles)
    opaque_buf[last_alpha_idx] = 255;
    let op_iters = 10_000usize;
    let top0 = Instant::now();
    let mut op_acc = 0usize;
    for _ in 0..op_iters {
        op_acc += std::hint::black_box(tile_is_opaque(&opaque_buf, fb_w, 0, 0, 64, 64)) as usize;
    }
    let dop_simd = top0.elapsed();

    let top1 = Instant::now();
    for _ in 0..op_iters {
        op_acc += std::hint::black_box(simd::tile_is_opaque_scalar(&opaque_buf, fb_w, 0, 0, 64, 64))
            as usize;
    }
    let dop_scalar = top1.elapsed();
    assert_eq!(op_acc, op_iters * 2);

    // Count identical pixels (5000 tiles)
    let id_iters = 5_000usize;
    let tid0 = Instant::now();
    let mut id_acc_s = 0usize;
    for _ in 0..id_iters {
        id_acc_s += std::hint::black_box(count_identical_pixels(
            &src_bgra,
            &other_bgra,
            fb_w,
            0,
            0,
            64,
            64,
        ));
    }
    let did_simd = tid0.elapsed();

    let tid1 = Instant::now();
    let mut id_acc_r = 0usize;
    for _ in 0..id_iters {
        id_acc_r += std::hint::black_box(simd::count_identical_pixels_scalar(
            &src_bgra,
            &other_bgra,
            fb_w,
            0,
            0,
            64,
            64,
        ));
    }
    let did_scalar = tid1.elapsed();
    assert_eq!(id_acc_s, id_acc_r);

    // 1080p full-frame XOR delta encode + decode (1920x1080 * 4 = 8.29 MB, 100 frames)
    let xor_len = 1920 * 1080 * 4;
    let mut xor_ref = vec![0xAAu8; xor_len];
    let xor_cur = vec![0x55u8; xor_len];
    let mut xor_out = Vec::with_capacity(xor_len);
    let xor_iters = 100usize;
    let tx0 = Instant::now();
    for _ in 0..xor_iters {
        xor_out.clear();
        xor_encode_row(
            std::hint::black_box(&mut xor_ref),
            std::hint::black_box(&xor_cur),
            &mut xor_out,
        );
        xor_decode_row(
            std::hint::black_box(&mut xor_ref),
            std::hint::black_box(&xor_out),
        );
    }
    let dx_simd = tx0.elapsed();

    let tx1 = Instant::now();
    for _ in 0..xor_iters {
        xor_out.clear();
        simd::xor_encode_row_scalar(
            std::hint::black_box(&mut xor_ref),
            std::hint::black_box(&xor_cur),
            &mut xor_out,
        );
        simd::xor_decode_row_scalar(
            std::hint::black_box(&mut xor_ref),
            std::hint::black_box(&xor_out),
        );
    }
    let dx_scalar = tx1.elapsed();

    println!(
        "Half-res YCbCr420: {:?} vs {:?} ({:.2}x)\n\
         tile_is_opaque (10k tiles): {:?} vs {:?} ({:.2}x)\n\
         count_identical_pixels (5k tiles): {:?} vs {:?} ({:.2}x)\n\
         1080p XOR encode+decode (100 frames): {:?} vs {:?} ({:.2}x)",
        dh_simd,
        dh_scalar,
        dh_scalar.as_secs_f64() / dh_simd.as_secs_f64().max(1e-9),
        dop_simd,
        dop_scalar,
        dop_scalar.as_secs_f64() / dop_simd.as_secs_f64().max(1e-9),
        did_simd,
        did_scalar,
        did_scalar.as_secs_f64() / did_simd.as_secs_f64().max(1e-9),
        dx_simd,
        dx_scalar,
        dx_scalar.as_secs_f64() / dx_simd.as_secs_f64().max(1e-9),
    );

    // End-to-end 1080p (1920x1080) SmartTileEncoder & SmartTileDecoder benchmark:
    // 1. Full-res 1080p lossy DCT motion sequence (q = 75)
    // 2. Half-res 1080p lossy DCT motion sequence (q = 50)
    // 3. Stationary/partial UI frame diffing (95% unchanged tiles)
    let w = 1920u32;
    let h = 1080u32;
    let frames: Vec<Vec<u8>> = (0..6u32)
        .map(|step| {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                let row = (y * w * 4) as usize;
                for x in 0..w {
                    let idx = row + (x * 4) as usize;
                    buf[idx] = ((x.wrapping_mul(3) + step * 11) & 0xFF) as u8;
                    buf[idx + 1] = ((y.wrapping_mul(5) + step * 7) & 0xFF) as u8;
                    buf[idx + 2] = (((x ^ y) + step * 13) & 0xFF) as u8;
                    buf[idx + 3] = 255;
                }
            }
            buf
        })
        .collect();

    let run_e2e = |force_scalar: bool,
                   disable_gpu: bool,
                   quality: u8|
     -> (Duration, Duration, usize, usize, Vec<u8>) {
        struct OverrideReset;
        impl Drop for OverrideReset {
            fn drop(&mut self) {
                apply_test_overrides((false, false));
            }
        }
        let _reset = OverrideReset;
        apply_test_overrides((force_scalar, disable_gpu));
        let mut enc = SmartTileEncoder::new();
        // Modes depend on the time between frames, which a loaded machine stretches.
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        // Prime with keyframe + first motion frame
        let p0 = enc.encode(w, h, &frames[0], quality);
        let _ = dec.decode(w, h, &p0.payload).unwrap();
        let p1 = enc.encode(w, h, &frames[1], quality);
        let _ = dec.decode(w, h, &p1.payload).unwrap();

        let mut enc_time = Duration::ZERO;
        let mut dec_time = Duration::ZERO;
        let mut total_pkt_bytes = 0usize;
        let mut total_lz4_only_bytes = 0usize;
        let mut last_dec = Vec::new();
        for f in &frames[2..6] {
            let t_e = Instant::now();
            enc.advance_test_clock(Duration::from_millis(16));
            let pkt = enc.encode(w, h, f, quality);
            enc_time += t_e.elapsed();
            total_pkt_bytes += pkt.payload.len();
            let raw = decompress_lz4_bounded(&pkt.payload, MAX_DECODED_FRAME_BYTES).unwrap();
            total_lz4_only_bytes += lz4_flex::compress_prepend_size(&raw).len();

            let t_d = Instant::now();
            let (buf, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
            dec_time += t_d.elapsed();
            last_dec = (*buf).clone();
        }
        drop(_reset);
        (
            enc_time / 4,
            dec_time / 4,
            total_pkt_bytes / 4,
            total_lz4_only_bytes / 4,
            last_dec,
        )
    };

    let (e_full_gpu, _d_full_gpu, pkt_full_bytes, lz4_full_bytes, out_full_gpu) =
        run_e2e(false, false, 75);
    let (e_full_simd, d_full_simd, _, _, out_full_simd) = run_e2e(false, true, 75);
    let (e_full_scal, d_full_scal, _, _, out_full_scal) = run_e2e(true, true, 75);
    assert_eq!(
        out_full_simd, out_full_scal,
        "end-to-end 1080p full-res SIMD vs Scalar must be bit-identical"
    );
    assert_eq!(
        out_full_gpu, out_full_simd,
        "end-to-end 1080p full-res GPU vs SIMD must be bit-identical"
    );

    let (e_half_simd, d_half_simd, pkt_half_bytes, lz4_half_bytes, out_half_simd) =
        run_e2e(false, true, 50);
    let (e_half_scal, d_half_scal, _, _, out_half_scal) = run_e2e(true, true, 50);
    assert_eq!(
        out_half_simd, out_half_scal,
        "end-to-end 1080p half-res must be bit-identical"
    );

    // Without the GPU encoder, the "GPU" run above takes the SIMD path.
    #[cfg(feature = "gpu-encoder")]
    if let Some(eng) = gpu::global_gpu_engine() {
        if let Ok(lt) = eng.last_timing.lock() {
            println!(
                "GPU 1080p Stage Breakdown: PCIe Upload {:?} | GPU Compute+Readback {:?} | CPU RLE+Scatter {:?}",
                lt.0, lt.1, lt.2
            );
        }
    }
    println!(
        "1080p Full-Res Motion (per frame): Encode GPU {:?} | SIMD {:?} | Scalar {:?} (GPU {:.2}x vs Scalar, {:.2}x vs SIMD) | Decode SIMD {:?} vs Scalar {:?} ({:.2}x) | Bandwidth: {} B (rANS) vs {} B (LZ4)\n\
         1080p Half-Res Motion (per frame): Encode SIMD {:?} vs Scalar {:?} ({:.2}x) | Decode SIMD {:?} vs Scalar {:?} ({:.2}x) | Bandwidth: {} B (rANS) vs {} B (LZ4)",
        e_full_gpu, e_full_simd, e_full_scal,
        e_full_scal.as_secs_f64() / e_full_gpu.as_secs_f64().max(1e-9),
        e_full_simd.as_secs_f64() / e_full_gpu.as_secs_f64().max(1e-9),
        d_full_simd, d_full_scal, d_full_scal.as_secs_f64() / d_full_simd.as_secs_f64().max(1e-9),
        pkt_full_bytes, lz4_full_bytes,
        e_half_simd, e_half_scal, e_half_scal.as_secs_f64() / e_half_simd.as_secs_f64().max(1e-9),
        d_half_simd, d_half_scal, d_half_scal.as_secs_f64() / d_half_simd.as_secs_f64().max(1e-9),
        pkt_half_bytes, lz4_half_bytes,
    );
}

/// Predicting from between two pixels, chroma predicted from luma, and comparing with a tile that
/// moved.
#[test]
fn prediction_kernels_match_scalar() {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut noise = |len: usize| -> Vec<u8> {
        let next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 32) as u8
        };
        std::iter::repeat_with(next).take(len).collect()
    };
    const FB_W: u32 = 140;
    let len = (FB_W * FB_W * 4) as usize;
    let (src, dst) = (noise(len), noise(len));
    let new_planes = || ([0i32; 64 * 64], [0i32; 32 * 32], [0i32; 32 * 32]);
    for (x0, y0, tw, th) in [
        (0, 0, 64, 64),
        (12, 7, 64, 53),
        (65, 64, 45, 37),
        (3, 2, 1, 1),
    ] {
        for (hx, hy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let (x, y) = (x0 * 2 + hx, y0 * 2 + hy);
            let (mut fast, mut plain) = (new_planes(), new_planes());
            let (py, cb, cr) = (&mut fast.0, &mut fast.1, &mut fast.2);
            bgra_tile_to_ycbcr420_hpel(&src, FB_W, x, y, tw, th, py, cb, cr);
            let (py, cb, cr) = (&mut plain.0, &mut plain.1, &mut plain.2);
            simd::bgra_tile_to_ycbcr420_hpel_scalar(&src, FB_W, x, y, tw, th, py, cb, cr);
            assert!(fast == plain, "{tw}x{th} at half pixels {x},{y}");
        }

        let (mut py, mut cb, mut cr) = new_planes();
        bgra_tile_to_ycbcr420(&src, FB_W, x0, y0, tw, th, &mut py, &mut cb, &mut cr);
        let mut alpha = [0i32; 64 * 64];
        bgra_tile_to_alpha(&src, FB_W, x0, y0, tw, th, &mut alpha);
        for (acb, acr) in [(0, 0), (17, -23), (64, -64), (127, -128)] {
            for alpha in [None, Some(&alpha)] {
                let (mut fast, mut plain) = (dst.clone(), dst.clone());
                ycbcr420_cfl_to_bgra_tile(
                    &py, &cb, &cr, alpha, acb, acr, &mut fast, FB_W, x0, y0, tw, th,
                );
                simd::ycbcr420_cfl_to_bgra_tile_scalar(
                    &py, &cb, &cr, alpha, acb, acr, &mut plain, FB_W, x0, y0, tw, th,
                );
                assert!(fast == plain, "{tw}x{th} with alphas {acb},{acr}");
            }
        }

        // The tile moved, and then a single byte of it differs.
        let (sx, sy) = (x0 + 9, y0 + 5);
        let at = |x: u32, y: u32| ((y * FB_W + x) * 4) as usize;
        let mut moved = dst.clone();
        for row in 0..th {
            let from = at(sx, sy + row)..at(sx + tw, sy + row);
            moved[at(x0, y0 + row)..at(x0 + tw, y0 + row)].copy_from_slice(&src[from]);
        }
        let equals = |moved: &[u8]| {
            let fast = tile_equals_shifted(&src, moved, FB_W, sx, sy, x0, y0, tw, th);
            let plain = simd::tile_equals_shifted_scalar(&src, moved, FB_W, sx, sy, x0, y0, tw, th);
            assert_eq!(fast, plain, "{tw}x{th} from {sx},{sy}");
            fast
        };
        assert!(equals(&moved));
        for (x, y) in [(0, 0), (tw - 1, 0), (tw / 2, th / 2), (tw - 1, th - 1)] {
            let byte = at(x0 + x, y0 + y) + 3;
            moved[byte] ^= 1;
            assert!(!equals(&moved));
            moved[byte] ^= 1;
        }
    }
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn gpu_compute_shaders_match_cpu_bit_for_bit() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any() else {
        println!(
            "No Vulkan/GLES wgpu adapter available in test environment; skipping GPU shader test"
        );
        return;
    };
    println!(
        "Testing SmartTile GPU compute shaders on adapter '{}' ({:?})",
        engine.adapter_name, engine.device_type
    );

    // Verify full end-to-end `encode_tiles_with_gpu` vs CPU `encode_tile_batch` bit-exactness!
    let ew = 640u32;
    let eh = 512u32;
    let make_frame = |step: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (ew * eh * 4) as usize];
        for y in 0..eh {
            for x in 0..ew {
                let idx = ((y * ew + x) * 4) as usize;
                buf[idx] = ((x.wrapping_mul(5) + step * 13) & 0xFF) as u8;
                buf[idx + 1] = ((y.wrapping_mul(7) + step * 9) & 0xFF) as u8;
                buf[idx + 2] = (((x ^ y) + step * 17) & 0xFF) as u8;
                buf[idx + 3] = 255;
            }
        }
        buf
    };
    let f0 = make_frame(0);
    let f1 = make_frame(1);
    let f2 = make_frame(2);

    // Encode sequence with GPU enabled (using `engine` directly if global_gpu_engine skipped llvmpipe)
    let (p1_cpu, p2_cpu, enc_cpu) = {
        struct OverrideReset;
        impl Drop for OverrideReset {
            fn drop(&mut self) {
                apply_test_overrides((false, false));
            }
        }
        let _reset = OverrideReset;
        apply_test_overrides((false, true));
        let mut enc_cpu = SmartTileEncoder::new();
        let _ = enc_cpu.encode(ew, eh, &f0, 75);
        let p1_cpu = enc_cpu.encode(ew, eh, &f1, 75);
        let p2_cpu = enc_cpu.encode(ew, eh, &f2, 75);
        (p1_cpu, p2_cpu, enc_cpu)
    };

    // Now run the exact same sequence through `encode_tiles_with_gpu` using `engine`.
    let mut enc_gpu = SmartTileEncoder::new();
    let _ = enc_gpu.encode(ew, eh, &f0, 75);
    for (frame, cpu_pkt) in [(&f1, &p1_cpu), (&f2, &p2_cpu)] {
        let ecols = ew.div_ceil(TILE_SIZE) as usize;
        let erows = eh.div_ceil(TILE_SIZE) as usize;
        let mut dirty = Vec::new();
        let now = Instant::now();
        for ty in 0..erows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (eh - y0).min(TILE_SIZE);
            for tx in 0..ecols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (ew - x0).min(TILE_SIZE);
                let tidx = ty * ecols + tx;
                if !tile_equals(&enc_gpu.ref_bgra, frame, ew, x0, y0, tw, th) {
                    enc_gpu.tiles[tidx].motion_streak =
                        enc_gpu.tiles[tidx].motion_streak.saturating_add(1);
                    enc_gpu.tiles[tidx].last_change = Some(now);
                    dirty.push((tx, ty, x0, y0, tw, th, tidx));
                }
            }
        }
        enc_gpu.prev_ref_bgra.resize(frame.len(), 0);
        enc_gpu.prev_ref_bgra.copy_from_slice(&enc_gpu.ref_bgra);
        let detected_mv =
            detect_scroll_in_changed_columns(&enc_gpu.ref_bgra, frame, ew, eh, (0, ew as usize))
                .and_then(|op| {
                    let dx = op.dst_x as i32 - op.src_x as i32;
                    let dy = op.dst_y as i32 - op.src_y as i32;
                    if dx != 0 || dy != 0 {
                        Some((dx as i16, dy as i16))
                    } else {
                        None
                    }
                });
        let lq = build_quant_table(&BASE_LUMA_QUANT, 75);
        let cq = build_quant_table(&BASE_CHROMA_QUANT, 75);
        let mut raw_pkt = vec![PACKET_VERSION, 0, 75, 0];
        if let Some((dx, dy)) = detected_mv {
            raw_pkt[1] |= FLAG_FRAME_MV;
            raw_pkt.extend_from_slice(&dx.to_le_bytes());
            raw_pkt.extend_from_slice(&dy.to_le_bytes());
        }
        raw_pkt.extend_from_slice(&(dirty.len() as u32).to_le_bytes());
        let policy = TilePolicy {
            allow_single_frame_lossy: true,
            frame_mv: detected_mv,
            ..TilePolicy::new(75, (&lq, &cq))
        };
        let frame_band = TileBand {
            reference: &mut enc_gpu.ref_bgra,
            prev_ref: None,
            prev_src: None,
            cur: frame,
            tiles: &mut enc_gpu.tiles,
            size: (ew, eh),
            y_offset: 0,
            tidx_offset: 0,
        };
        let mut out = TileOutput {
            bytes: raw_pkt,
            ..TileOutput::default()
        };
        let prev_ref = &mut enc_gpu.prev_ref_bgra;
        encode_tiles_with_gpu(
            &engine, &policy, frame_band, prev_ref, true, &dirty, &mut out,
        )
        .expect("GPU batch encode should succeed");
        let mut raw_pkt = out.bytes;
        if out.used_local_mv {
            raw_pkt[1] |= FLAG_PREV_REF;
        }
        let gpu_payload = compress_packet_adaptive(&raw_pkt, out.used_lossy);
        assert_eq!(
            gpu_payload, cpu_pkt.payload,
            "GPU compute shader encoded packet must be 100% bit-identical to CPU!"
        );
    }
    assert_eq!(
        enc_gpu.ref_bgra, enc_cpu.ref_bgra,
        "GPU and CPU reference framebuffers must match bit-for-bit!"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn cdef_avx2_matches_scalar_lut_bit_exact() {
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
