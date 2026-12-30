//! Transforms, planes and the ways to code them.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;

use crate::smart_tile::caches::{RowColorCache, TILE_CACHE_SLOTS};
use crate::smart_tile::dct::{
    adst_8x8, dct_16x16, dct_16x8, dct_8x16, dct_8x8, iadst_8x8, idct_16x16, idct_16x8, idct_8x16,
    idct_8x8,
};
use crate::smart_tile::decode::lossless::{
    decode_lossless_med_tile, decode_lossless_residual_tile,
};
use crate::smart_tile::decode::plane::decode_plane_ext;
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::choose::{
    classify_luma_tx_64, compute_tile_aq_delta_q, try_select_planar_intra_pred,
};
use crate::smart_tile::encode::lossless::{
    write_lossless_raw_or_med, write_lossless_refinement_tile,
};
use crate::smart_tile::encode::motion::try_find_quad_mvs_32x32;
use crate::smart_tile::encode::plane::{
    encode_and_reconstruct_plane_adst, encode_and_reconstruct_plane_ext,
    encode_and_reconstruct_plane_rect, encode_and_reconstruct_plane_tx16, encode_plane_packed,
    encode_plane_qblocks,
};
use crate::smart_tile::encode::track::MOTION_STREAK_THRESHOLD;
use crate::smart_tile::encode::SmartTileEncoder;
use crate::smart_tile::format::{
    FLAG_CHROMA_444, FLAG_KEYFRAME, FLAG_PREV_REF, FLAG_TILE_AQ, MODE_DCT_INTER,
    MODE_FLAG_CACHE_HIT, MODE_FLAG_LOCAL_MV, MODE_FLAG_LOSSLESS_MED, MODE_FLAG_SUBTRACT_GREEN,
    MODE_LOSSLESS_RAW, MODE_LOSSLESS_RESIDUAL, MODE_MV_SKIP, PACKET_VERSION, PLANE_MODE_ADST,
    PLANE_MODE_CBP, PLANE_MODE_PLANAR_FLAG, PLANE_MODE_TX16, PLANE_MODE_TX16X8, PLANE_MODE_TX8X16,
    PLANE_MODE_ZERO, SUBTILE_MV_SENTINEL,
};
use crate::smart_tile::predict::fill_planar_pred_64;
use crate::smart_tile::quant::{
    build_quant_table, quantize_div, quantize_div_deadzone, BASE_LUMA_QUANT,
};
use crate::smart_tile::rans;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, vram};

#[test]
fn dct_idct_8x8_roundtrip_is_accurate() {
    let mut block = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            block[r * 8 + c] = ((r * 19 + c * 13) % 200) as i32 - 100;
        }
    }
    let coeffs = dct_8x8(&block);
    let recon = idct_8x8(&coeffs);
    for i in 0..64 {
        assert!(
            (block[i] - recon[i]).abs() <= 2,
            "mismatch at {i}: orig={}, recon={}",
            block[i],
            recon[i]
        );
    }
}

#[test]
fn packed_plane_encoder_matches_unpacked() {
    let mut rng = 0x1234_5678u32;
    let mut next = || {
        rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        rng >> 8
    };
    for (bx, by) in [(8usize, 8usize), (4, 4), (3, 5), (8, 3), (1, 1), (7, 8)] {
        for density in [0u32, 2, 10, 60] {
            let count = bx * by;
            let mut words = vec![0i32; count * 32];
            let mut blocks = vec![[0i32; 64]; count];
            for b in 0..count {
                for c in 0..64 {
                    let v = if c == 0 {
                        (next() % 2001) as i32 - 1000
                    } else if next() % 100 < density {
                        let mag = if next() % 10 == 0 { 3000 } else { 40 };
                        (next() % (2 * mag + 1)) as i32 - mag as i32
                    } else {
                        0
                    };
                    blocks[b][c] = v;
                    let w = &mut words[b * 32 + c / 2];
                    let bits = (v as i16 as u16 as u32) << (16 * (c % 2));
                    *w = (*w as u32 | bits) as i32;
                }
            }
            let mut expected = Vec::new();
            encode_plane_qblocks(&mut blocks, bx, by, &mut expected);
            let mut got = Vec::new();
            encode_plane_packed(&words, bx, by, &mut got);
            assert_eq!(got, expected, "{bx}x{by} density {density}");
        }
    }
}

#[test]
fn av1_and_jxl_suite_all_8_features_roundtrip_bit_exact_and_reject_bad_packets() {
    // 1. TX_16x16 orthonormal integer DCT/IDCT accuracy & exact bit-exact plane roundtrip.
    let mut blk16 = [0i32; 256];
    for r in 0..16 {
        for c in 0..16 {
            blk16[r * 16 + c] = ((r as i32 * 9 + c as i32 * 5) - 100).clamp(-128, 127);
        }
    }
    let fwd = dct_16x16(&blk16);
    let inv = idct_16x16(&fwd);
    for i in 0..256 {
        assert!(
            (blk16[i] - inv[i]).abs() <= 1,
            "TX_16x16 roundtrip error > 1 at {i}: {} vs {}",
            blk16[i],
            inv[i]
        );
    }

    // 2. Planar / H / V directional Intra prediction + TX_16x16 plane bit-exactness.
    let mut grad_y = [0i32; 64 * 64];
    for y in 0..64usize {
        for x in 0..64usize {
            grad_y[y * 64 + x] = (20 + x * 2 + y) as i32;
        }
    }
    let corners = try_select_planar_intra_pred(&grad_y).expect("gradient must trigger planar");
    let mut planar_pred = [0i32; 64 * 64];
    fill_planar_pred_64(
        &mut planar_pred,
        corners[0],
        corners[1],
        corners[2],
        corners[3],
    );
    let lq = build_quant_table(&BASE_LUMA_QUANT, 75);
    let mut enc_recon = [0i32; 64 * 64];
    let mut tx16_wire = Vec::new();
    encode_and_reconstruct_plane_tx16(
        &grad_y,
        Some(&planar_pred),
        &mut enc_recon,
        &lq,
        Some(corners),
        &mut tx16_wire,
    );
    assert_eq!(tx16_wire[0], PLANE_MODE_TX16 | PLANE_MODE_PLANAR_FLAG);
    // Linear gradient predicted by planar should have near-zero residual!
    assert!(
        tx16_wire.len() < 32,
        "planar + TX_16x16 linear gradient should compress to < 32 B, got {} B",
        tx16_wire.len()
    );
    let mut dec_recon = [0i32; 64 * 64];
    let mut pos = 0usize;
    decode_plane_ext(
        &tx16_wire,
        &mut pos,
        None,
        &mut dec_recon,
        64,
        8,
        8,
        &lq,
        true,
    )
    .unwrap();
    assert_eq!(pos, tx16_wire.len());
    assert_eq!(
        dec_recon, enc_recon,
        "TX_16x16 + Planar decoder must match encoder bit-exact"
    );

    // 3. Subtract-Green MODE_LOSSLESS_RESIDUAL saves bandwidth on correlated luma residuals.
    let mut ref_bgra = vec![0u8; 64 * 64 * 4];
    let mut cur_bgra = vec![0u8; 64 * 64 * 4];
    for i in 0..(64 * 64) {
        let p = i * 4;
        let base = ((i * 3 + (i >> 6) * 5) & 0xFF) as u8;
        ref_bgra[p] = base;
        ref_bgra[p + 1] = base.wrapping_add(17);
        ref_bgra[p + 2] = base.wrapping_add(43);
        ref_bgra[p + 3] = 255;
        let delta = ((i % 7) as i8) - 3;
        cur_bgra[p] = ref_bgra[p].wrapping_add(delta as u8);
        cur_bgra[p + 1] = ref_bgra[p + 1].wrapping_add(delta as u8);
        cur_bgra[p + 2] = ref_bgra[p + 2].wrapping_add(delta as u8);
        cur_bgra[p + 3] = 255;
    }
    let mut cache = RowColorCache::new();
    let mut samples = Vec::new();
    let mut res_wire = Vec::new();
    let mut ref_copy = ref_bgra.clone();
    write_lossless_refinement_tile(
        &mut ref_copy,
        &cur_bgra,
        64,
        0,
        0,
        64,
        64,
        &mut cache,
        &mut samples,
        &mut res_wire,
    );
    assert_eq!(
        res_wire[0],
        MODE_LOSSLESS_RESIDUAL | MODE_FLAG_SUBTRACT_GREEN,
        "correlated RGB residual should select Subtract-Green"
    );
    let mut rpos = 1usize;
    let mut dec_bgra = ref_bgra.clone();
    decode_lossless_residual_tile(
        &res_wire,
        &mut rpos,
        false,
        true,
        &mut dec_bgra,
        64,
        0,
        0,
        64,
        64,
    )
    .unwrap();
    assert_eq!(
        dec_bgra, cur_bgra,
        "Subtract-Green residual must decode 100% bit-exact"
    );

    // 4. 4-Context Split rANS roundtrip on structured DCT-like byte stream.
    let mut dct_stream = Vec::with_capacity(4096);
    for i in 0..1024usize {
        dct_stream.push(0); // EOB
        dct_stream.push(((i % 5) + 1) as u8); // run token 1..5
        dct_stream.push(if (i & 1) == 0 { 1 } else { 255 }); // +-1 coeff
        dct_stream.push(0); // EOB
    }
    let lz4 = lz4_flex::compress_prepend_size(&dct_stream);
    if let Some(rans_pkt) = rans::compress_lz4_body_with_rans(dct_stream.len(), &lz4) {
        let round = rans::decompress_rans_bounded(&rans_pkt, dct_stream.len() + 64).unwrap();
        assert_eq!(
            round, dct_stream,
            "4-context rANS roundtrip must be bit-exact"
        );
    }

    // 5. JPEG XL AQ delta_q differentiation (smooth vs busy texture on congested Q=68, off at Q>=82).
    let smooth_dq = compute_tile_aq_delta_q(&grad_y, 68);
    assert_eq!(
        smooth_dq, 4,
        "smooth gradient at Q68 should get AQ delta_q = +4"
    );
    let mut noisy_y = [0i32; 64 * 64];
    for (i, slot) in noisy_y.iter_mut().enumerate() {
        *slot = if ((i ^ (i >> 6)) & 1) == 0 { 220 } else { 30 };
    }
    let noisy_dq = compute_tile_aq_delta_q(&noisy_y, 68);
    assert_eq!(
        noisy_dq, -4,
        "high-frequency texture at Q68 should get AQ delta_q = -4"
    );
    assert_eq!(
        compute_tile_aq_delta_q(&noisy_y, 85),
        0,
        "AQ disabled on high-Q local links"
    );

    // 6. CBP bitmask & all-zero plane + malformed CBP/TX16/Planar rejection.
    let mut all_zero = [[0i32; 64]; 64];
    let mut zero_wire = Vec::new();
    encode_plane_qblocks(&mut all_zero, 8, 8, &mut zero_wire);
    assert_eq!(zero_wire, vec![PLANE_MODE_ZERO]);

    let mut bad_pos = 0usize;
    let mut dummy_recon = [0i32; 64 * 64];
    // Invalid TX16 on SCC (`apply_loop_filter = false`)
    assert!(decode_plane_ext(
        &[PLANE_MODE_TX16, 0, 0],
        &mut bad_pos,
        None,
        &mut dummy_recon,
        64,
        8,
        8,
        &lq,
        false
    )
    .is_err());
    // Invalid Planar on Inter (`ref_plane.is_some()`)
    bad_pos = 0;
    assert!(decode_plane_ext(
        &[PLANE_MODE_PLANAR_FLAG | PLANE_MODE_ZERO, 0, 0, 0, 0],
        &mut bad_pos,
        Some(&grad_y),
        &mut dummy_recon,
        64,
        8,
        8,
        &lq,
        true
    )
    .is_err());
    // Invalid CBP setting bits beyond 4 blocks (2x2 chroma)
    bad_pos = 0;
    assert!(decode_plane_ext(
        &[PLANE_MODE_CBP, 0xFF],
        &mut bad_pos,
        None,
        &mut dummy_recon,
        32,
        2,
        2,
        &lq,
        true
    )
    .is_err());
}

#[test]
fn av1_and_jxl_wave2_all_7_features_roundtrip_bit_exact_and_reject_bad_packets() {
    let lq = build_quant_table(&BASE_LUMA_QUANT, 75);

    // #2 Inter AC quantization deadzone & #5 temporal micro-noise gate.
    assert_eq!(quantize_div(6, 10), 1);
    assert_eq!(quantize_div_deadzone(6, 10), 0);
    assert_eq!(quantize_div_deadzone(-6, 10), 0);
    assert_eq!(quantize_div_deadzone(7, 10), 1);
    let low_q = build_quant_table(&BASE_LUMA_QUANT, 40);
    assert!(low_q[0] >= 18);
    let ref_y = [120i32; 64 * 64];
    let mut noisy_y = [120i32; 64 * 64];
    for (i, slot) in noisy_y.iter_mut().enumerate() {
        *slot = 120 + if (i & 1) == 0 { 1 } else { -1 };
    }
    let mut recon_y = [0i32; 64 * 64];
    let mut gated_wire = Vec::new();
    encode_and_reconstruct_plane_ext(
        &noisy_y,
        Some(&ref_y),
        &mut recon_y,
        64,
        8,
        8,
        &low_q,
        true,
        &mut gated_wire,
    );
    assert_eq!(
        gated_wire,
        vec![PLANE_MODE_ZERO],
        "temporal micro-noise gate should suppress +-1 video sensor noise to PLANE_MODE_ZERO"
    );

    // #3 JPEG-LS / JPEG XL MED gradient predictor + Subtract-Green lossless raw.
    let mut grad_bgra = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let p = (y * 64 + x) * 4;
            grad_bgra[p] = (20 + x * 2 + y) as u8;
            grad_bgra[p + 1] = (40 + x * 2 + y) as u8;
            grad_bgra[p + 2] = (60 + x * 2 + y) as u8;
            grad_bgra[p + 3] = 255;
        }
    }
    let mut med_wire = Vec::new();
    write_lossless_raw_or_med(&grad_bgra, 64, 0, 0, 64, 64, &mut med_wire);
    assert_eq!(
        med_wire[0],
        MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED,
        "smooth RGB gradient should select MED + Subtract-Green"
    );
    let med_lz4 = lz4_flex::compress_prepend_size(&med_wire);
    assert!(
        med_lz4.len() < 512,
        "MED gradient tile should LZ4-compress far below 16 KiB, got {} B",
        med_lz4.len()
    );
    let mut med_dec = vec![0u8; 64 * 64 * 4];
    let mut mpos = 1usize;
    decode_lossless_med_tile(&med_wire, &mut mpos, &mut med_dec, 64, 0, 0, 64, 64).unwrap();
    assert_eq!(mpos, med_wire.len());
    assert_eq!(
        med_dec, grad_bgra,
        "MED lossless decode must be 100% bit-exact"
    );

    // #1 Persistent Tile Cache (512-slot lockstep ring cache for instant tab-switch-back).
    let (cw, ch) = (256u32, 128u32);
    let mut tab_a = vec![0u8; (cw * ch * 4) as usize];
    let mut tab_b = vec![0u8; (cw * ch * 4) as usize];
    for y in 0..ch as usize {
        for x in 0..cw as usize {
            let p = (y * cw as usize + x) * 4;
            // Rich non-solid pattern for Tab A
            tab_a[p] = ((x * 5 + y * 3) & 0xFF) as u8;
            tab_a[p + 1] = (((x * 7) ^ (y * 11)) & 0xFF) as u8;
            tab_a[p + 2] = ((x * 13 + y * 2) & 0xFF) as u8;
            tab_a[p + 3] = 255;
            // Distinct rich pattern for Tab B
            tab_b[p] = ((x * 11 + y * 17 + 80) & 0xFF) as u8;
            tab_b[p + 1] = ((x * 3 + y * 19 + 40) & 0xFF) as u8;
            tab_b[p + 2] = (((x * 17) ^ (y * 5)) & 0xFF) as u8;
            tab_b[p + 3] = 255;
        }
    }
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let p1 = enc.encode(cw, ch, &tab_a, 80);
    dec.decode(cw, ch, &p1.payload).unwrap();
    assert_eq!(dec.bgra.as_slice(), tab_a.as_slice());
    let p2 = enc.encode(cw, ch, &tab_b, 80);
    dec.decode(cw, ch, &p2.payload).unwrap();
    assert_eq!(dec.bgra.as_slice(), tab_b.as_slice());
    // Simulate pausing on Tab B (> MOTION_WINDOW_MS) before switching back to Tab A.
    for t in &mut enc.tiles {
        t.motion_streak = 0;
    }
    // Switching back to Tab A should hit the persistent tile cache for all 8 tiles!
    let p3 = enc.encode(cw, ch, &tab_a, 80);
    dec.decode(cw, ch, &p3.payload).unwrap();
    assert_eq!(
        dec.bgra.as_slice(),
        tab_a.as_slice(),
        "Persistent Tile Cache switch-back must be 100% lossless"
    );
    assert_eq!(dec.bgra.as_slice(), enc.ref_bgra.as_slice());
    assert!(
        p3.payload.len() < 160,
        "Tab-switch-back of 8 rich 64x64 tiles should be tiny via cache hits, got {} B",
        p3.payload.len()
    );

    // #4 32x32 Sub-Tile Motion Vectors (moving object crossing static background).
    let (qw, qh) = (128u32, 128u32);
    let mut prev_q = vec![0u8; (qw * qh * 4) as usize];
    let mut cur_q = vec![0u8; (qw * qh * 4) as usize];
    for y in 0..qh as usize {
        for x in 0..qw as usize {
            let p = (y * qw as usize + x) * 4;
            // Smooth natural-image-like 2D luminance/color variation (realistic video texture)
            let fx = (x as f32 * 0.18).sin() * 55.0 + (y as f32 * 0.14).cos() * 55.0;
            let v = (128.0 + fx).clamp(0.0, 255.0) as u8;
            prev_q[p] = v;
            prev_q[p + 1] = ((128.0 + (x as f32 * 0.11 + y as f32 * 0.17).sin() * 90.0)
                .clamp(0.0, 255.0)) as u8;
            prev_q[p + 2] = v.saturating_add(20);
            prev_q[p + 3] = 255;
        }
    }
    cur_q.copy_from_slice(&prev_q);
    // Move right half of tile (64, 64) — i.e., x in 96..128, y in 64..128 — by (+6, +4)
    for y in 64..128usize {
        for x in 96..128usize {
            let dst = (y * qw as usize + x) * 4;
            let src = ((y - 4) * qw as usize + (x - 6)) * 4;
            cur_q[dst..dst + 4].copy_from_slice(&prev_q[src..src + 4]);
        }
    }
    let qm = try_find_quad_mvs_32x32(&prev_q, &cur_q, qw, qh, 64, 64, 64, (0, 0))
        .expect("split static/moving 64x64 tile should trigger 32x32 quad MVs");
    assert_eq!(qm[0], (0, 0));
    assert_eq!(qm[2], (0, 0));
    assert_eq!(qm[1], (12, 8));
    assert_eq!(qm[3], (12, 8));

    // #6 4:4:4 Chroma Mode (`FLAG_CHROMA_444` at quality >= 85).
    let (fw, fh) = (256u32, 128u32);
    let mut f444_a = vec![0u8; (fw * fh * 4) as usize];
    let mut f444_b = vec![0u8; (fw * fh * 4) as usize];
    for y in 0..fh as usize {
        for x in 0..fw as usize {
            let p = (y * fw as usize + x) * 4;
            // Photographic multi-color texture (>16 colors, non-SCC) with sharp 1px chroma detail
            let base = ((x * 3 + y * 5) & 0x7F) as u8;
            let red = ((x + y) & 1) == 0;
            f444_a[p] = if red {
                20 + (base >> 2)
            } else {
                180 + (base >> 2)
            };
            f444_a[p + 1] = 80 + (base >> 1);
            f444_a[p + 2] = if red {
                180 + (base >> 2)
            } else {
                20 + (base >> 2)
            };
            f444_a[p + 3] = 255;
            f444_b[p] = if !red {
                24 + (base >> 2)
            } else {
                176 + (base >> 2)
            };
            f444_b[p + 1] = 84 + (base >> 1);
            f444_b[p + 2] = if !red {
                176 + (base >> 2)
            } else {
                24 + (base >> 2)
            };
            f444_b[p + 3] = 255;
        }
    }
    let mut enc444 = SmartTileEncoder::new();
    let mut dec444 = SmartTileDecoder::new();
    let k444 = enc444.encode(fw, fh, &f444_a, 88);
    dec444.decode(fw, fh, &k444.payload).unwrap();
    // Trigger motion streak >= 2 so lossy DCT runs at Q=88 -> FLAG_CHROMA_444
    let m1 = enc444.encode(fw, fh, &f444_b, 88);
    dec444.decode(fw, fh, &m1.payload).unwrap();
    let m2 = enc444.encode(fw, fh, &f444_a, 88);
    dec444.decode(fw, fh, &m2.payload).unwrap();
    let m3 = enc444.encode(fw, fh, &f444_b, 88);
    assert!(
        m3.used_lossy,
        "Q=88 motion frame should encode as lossy DCT"
    );
    assert_ne!(
        enc444.scratch_packet[1] & FLAG_CHROMA_444,
        0,
        "Q=88 motion frame should set FLAG_CHROMA_444"
    );
    dec444.decode(fw, fh, &m3.payload).unwrap();
    assert_eq!(
        dec444.bgra.as_slice(),
        enc444.ref_bgra.as_slice(),
        "4:4:4 chroma decode must match encoder bit-exact"
    );

    // #7 ADST + Rectangular TX_16x8 & TX_8x16 transforms: accuracy, classification & roundtrip.
    let mut blk8 = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            blk8[r * 8 + c] = ((r as i32 + 1) * (c as i32 + 1) * 3 - 80).clamp(-128, 127);
        }
    }
    let adst_inv = iadst_8x8(&adst_8x8(&blk8));
    for i in 0..64 {
        assert!(
            (blk8[i] - adst_inv[i]).abs() <= 1,
            "ADST 8x8 roundtrip err > 1 at {i}: {} vs {}",
            blk8[i],
            adst_inv[i]
        );
    }
    let mut blk128 = [0i32; 128];
    for (i, slot) in blk128.iter_mut().enumerate() {
        *slot = ((i as i32 * 7) % 200) - 100;
    }
    let r16x8 = idct_16x8(&dct_16x8(&blk128));
    let r8x16 = idct_8x16(&dct_8x16(&blk128));
    for i in 0..128 {
        assert!((blk128[i] - r16x8[i]).abs() <= 1, "TX_16x8 err > 1 at {i}");
        assert!((blk128[i] - r8x16[i]).abs() <= 1, "TX_8x16 err > 1 at {i}");
    }

    let mut h_stripes = [0i32; 64 * 64];
    let mut v_stripes = [0i32; 64 * 64];
    for y in 0..64usize {
        for x in 0..64usize {
            h_stripes[y * 64 + x] = if (y & 2) == 0 { 200 } else { 40 };
            v_stripes[y * 64 + x] = if (x & 2) == 0 { 200 } else { 40 };
        }
    }
    assert_eq!(classify_luma_tx_64(&h_stripes), PLANE_MODE_TX16X8);
    assert_eq!(classify_luma_tx_64(&v_stripes), PLANE_MODE_TX8X16);

    // Roundtrip plane encode/decode for ADST, TX_16x8, and TX_8x16.
    for &(mode, plane) in &[
        (PLANE_MODE_ADST, &h_stripes),
        (PLANE_MODE_TX16X8, &h_stripes),
        (PLANE_MODE_TX8X16, &v_stripes),
    ] {
        let mut enc_r = [0i32; 64 * 64];
        let mut dec_r = [0i32; 64 * 64];
        let mut wire = Vec::new();
        match mode {
            PLANE_MODE_ADST => {
                encode_and_reconstruct_plane_adst(plane, None, &mut enc_r, &lq, None, &mut wire)
            }
            PLANE_MODE_TX16X8 => encode_and_reconstruct_plane_rect(
                plane, None, &mut enc_r, &lq, None, true, &mut wire,
            ),
            PLANE_MODE_TX8X16 => encode_and_reconstruct_plane_rect(
                plane, None, &mut enc_r, &lq, None, false, &mut wire,
            ),
            _ => unreachable!(),
        }
        assert_eq!(wire[0], mode);
        let mut pos = 0usize;
        decode_plane_ext(&wire, &mut pos, None, &mut dec_r, 64, 8, 8, &lq, true).unwrap();
        assert_eq!(pos, wire.len());
        assert_eq!(dec_r, enc_r, "plane mode {mode} must decode bit-exact");
    }

    // Malformed packet rejection for new plane modes.
    let mut dummy_recon = [0i32; 64 * 64];
    for &bad_mode in &[PLANE_MODE_ADST, PLANE_MODE_TX16X8, PLANE_MODE_TX8X16] {
        let mut bad_pos = 0usize;
        assert!(
            decode_plane_ext(
                &[bad_mode, 0, 0, 0, 0, 0, 0, 0, 0],
                &mut bad_pos,
                None,
                &mut dummy_recon,
                64,
                8,
                8,
                &lq,
                false
            )
            .is_err(),
            "plane mode {bad_mode} must be rejected on SCC planes"
        );
        bad_pos = 0;
        assert!(
            decode_plane_ext(
                &[bad_mode, 0],
                &mut bad_pos,
                None,
                &mut dummy_recon,
                64,
                8,
                8,
                &lq,
                true
            )
            .is_err(),
            "truncated CBP for plane mode {bad_mode} must be rejected"
        );
    }

    // Regression test: TextRamp (antialiased text) + semi-transparent tiles + VRAM/CPU lockstep.
    // Ensures `MODE_PALETTE | MODE_FLAG_TEXT_RAMP` never desyncs `tile_cache` between encoder & decoder!
    let (tw_w, tw_h) = (256u32, 128u32);
    let mut ui_a = vec![0u8; (tw_w * tw_h * 4) as usize];
    let mut ui_b = vec![0u8; (tw_w * tw_h * 4) as usize];
    for y in 0..tw_h as usize {
        for x in 0..tw_w as usize {
            let p = (y * tw_w as usize + x) * 4;
            if x < 128 {
                // Left half: smooth 24-shade grayscale antialiased text ramp on dark bg (triggers TextRamp!)
                let t = ((x + y) % 24) as u8;
                let v = 30 + t * 8;
                ui_a[p] = v;
                ui_a[p + 1] = v;
                ui_a[p + 2] = v;
                ui_a[p + 3] = 255;
                let v2 = 20 + (((x * 2 + y) % 24) as u8) * 9;
                ui_b[p] = v2;
                ui_b[p + 1] = v2;
                ui_b[p + 2] = v2;
                ui_b[p + 3] = 255;
            } else {
                // Right half: rich multi-color lossless UI (inserted into tile_cache)
                ui_a[p] = ((x * 5 + y * 3) & 0xFF) as u8;
                ui_a[p + 1] = (((x * 7) ^ (y * 11)) & 0xFF) as u8;
                ui_a[p + 2] = ((x * 13 + y * 2) & 0xFF) as u8;
                ui_a[p + 3] = if y >= 64 { 200 } else { 255 }; // semi-transparent bottom-right!
                ui_b[p] = ((x * 11 + y * 17 + 60) & 0xFF) as u8;
                ui_b[p + 1] = ((x * 3 + y * 19 + 30) & 0xFF) as u8;
                ui_b[p + 2] = (((x * 17) ^ (y * 5)) & 0xFF) as u8;
                ui_b[p + 3] = if y >= 64 { 180 } else { 255 };
            }
        }
    }
    let mut enc_lock = SmartTileEncoder::new();
    let mut dec_lock = SmartTileDecoder::new();
    let lp1 = enc_lock.encode(tw_w, tw_h, &ui_a, 80);
    dec_lock.decode(tw_w, tw_h, &lp1.payload).unwrap();
    assert_eq!(enc_lock.tile_cache.next_slot, dec_lock.tile_cache.next_slot);
    assert_eq!(dec_lock.bgra.as_slice(), enc_lock.ref_bgra.as_slice());

    let lp2 = enc_lock.encode(tw_w, tw_h, &ui_b, 80);
    dec_lock.decode(tw_w, tw_h, &lp2.payload).unwrap();
    assert_eq!(enc_lock.tile_cache.next_slot, dec_lock.tile_cache.next_slot);
    assert_eq!(dec_lock.bgra.as_slice(), enc_lock.ref_bgra.as_slice());

    for t in &mut enc_lock.tiles {
        t.motion_streak = 0;
    }
    let lp3 = enc_lock.encode(tw_w, tw_h, &ui_a, 80);
    dec_lock.decode(tw_w, tw_h, &lp3.payload).unwrap();
    assert_eq!(
        enc_lock.tile_cache.next_slot, dec_lock.tile_cache.next_slot,
        "CPU tile_cache must stay in lockstep across TextRamp + alpha + cache hits"
    );
    assert_eq!(dec_lock.bgra.as_slice(), enc_lock.ref_bgra.as_slice());

    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("tile_cache_lockstep_vram_tex"),
            size: wgpu::Extent3d {
                width: tw_w,
                height: tw_h,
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
            width: tw_w,
            height: tw_h,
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
                    bytes_per_row: Some(tw_w * 4),
                    rows_per_image: Some(tw_h),
                },
                wgpu::Extent3d {
                    width: tw_w,
                    height: tw_h,
                    depth_or_array_layers: 1,
                },
            );
        };
        let mut venc = SmartTileEncoder::new();
        let mut vdec = SmartTileDecoder::new();
        upload(&ui_a);
        let vp1 = venc.encode_gpu_texture(&gframe, 80).unwrap();
        vdec.decode(tw_w, tw_h, &vp1.payload).unwrap();
        assert_eq!(
            venc.tile_cache.next_slot, vdec.tile_cache.next_slot,
            "VRAM keyframe tile_cache must stay in lockstep across TextRamp + alpha"
        );
        upload(&ui_b);
        let vp2 = venc.encode_gpu_texture(&gframe, 80).unwrap();
        vdec.decode(tw_w, tw_h, &vp2.payload).unwrap();
        assert_eq!(
            venc.tile_cache.next_slot, vdec.tile_cache.next_slot,
            "VRAM delta tile_cache must stay in lockstep across TextRamp + alpha"
        );
        for t in &mut venc.tiles {
            t.motion_streak = 0;
        }
        upload(&ui_a);
        let vp3 = venc.encode_gpu_texture(&gframe, 80).unwrap();
        vdec.decode(tw_w, tw_h, &vp3.payload).unwrap();
        assert_eq!(
            venc.tile_cache.next_slot, vdec.tile_cache.next_slot,
            "VRAM switch-back tile_cache must stay in lockstep"
        );
        // Right half (x >= 128) is 100% lossless and must match ui_a bit-exact!
        for y in 0..tw_h as usize {
            let row = y * tw_w as usize * 4;
            assert_eq!(
                &vdec.bgra[row + 128 * 4..row + tw_w as usize * 4],
                &ui_a[row + 128 * 4..row + tw_w as usize * 4],
                "VRAM cache-hit right-half row {y} must match ui_a bit-exact"
            );
        }
    }
}

#[test]
fn audit_wave2_end_to_end_and_adversarial_validation() {
    // 1. End-to-end 32x32 quad-MVs + OBMC 4px damage expansion on a <32-tile window.
    let (qw, qh) = (128u32, 128u32);
    let mut qf0 = vec![0u8; (qw * qh * 4) as usize];
    for y in 0..qh as usize {
        for x in 0..qw as usize {
            let p = (y * qw as usize + x) * 4;
            let fx = (x as f32 * 0.18).sin() * 55.0 + (y as f32 * 0.14).cos() * 55.0;
            let v = (128.0 + fx).clamp(0.0, 255.0) as u8;
            qf0[p] = v;
            qf0[p + 1] = ((128.0 + (x as f32 * 0.11 + y as f32 * 0.17).sin() * 90.0)
                .clamp(0.0, 255.0)) as u8;
            qf0[p + 2] = v.saturating_add(20);
            qf0[p + 3] = 255;
        }
    }
    let mut qf1 = qf0.clone();
    // Left half of tile (1, 1) shifts (+2, 0); right half shifts (+6, +4) -> full 64x64 quad-MV tile!
    for y in 64..128usize {
        for x in 64..96usize {
            let dst = (y * qw as usize + x) * 4;
            let src = (y * qw as usize + (x - 2)) * 4;
            qf1[dst..dst + 4].copy_from_slice(&qf0[src..src + 4]);
        }
        for x in 96..128usize {
            let dst = (y * qw as usize + x) * 4;
            let src = ((y - 4) * qw as usize + (x - 6)) * 4;
            qf1[dst..dst + 4].copy_from_slice(&qf0[src..src + 4]);
        }
    }
    let mut qenc = SmartTileEncoder::new();
    let mut qdec = SmartTileDecoder::new();
    let qp0 = qenc.encode(qw, qh, &qf0, 70);
    qdec.decode(qw, qh, &qp0.payload).unwrap();
    // Force motion_streak >= 2 on tile (1, 1) so lossy Inter + quad-MV search fires.
    for t in &mut qenc.tiles {
        t.motion_streak = MOTION_STREAK_THRESHOLD;
    }
    let qp1 = qenc.encode(qw, qh, &qf1, 70);
    let (_, q_dmg) = qdec.decode_with_damage(qw, qh, &qp1.payload).unwrap();
    assert_eq!(qdec.bgra.as_slice(), qenc.ref_bgra.as_slice());
    assert!(
        q_dmg.iter().any(|&(dx, dy, _, _)| dx == 60 && dy == 60),
        "video tile (64,64) damage must expand by 4px to (60,60) for OBMC, got {q_dmg:?}"
    );

    // 2. End-to-end opaque Intra TX_16x16 / TX_16x8 / TX_8x16 / ADST on a <96-tile resize keyframe.
    let (iw, ih) = (256u32, 64u32); // 4 opaque 64x64 tiles
    let mut intra_fb = vec![0u8; (iw * ih * 4) as usize];
    for y in 0..ih as usize {
        for x in 0..iw as usize {
            let p = (y * iw as usize + x) * 4;
            let v = match x / 64 {
                0 => (40 + (x % 64) + y) as u8, // smooth -> TX_16x16
                1 => {
                    if (y & 2) == 0 {
                        200
                    } else {
                        40
                    }
                } // H-stripes -> TX_16x8
                2 => {
                    if (x & 2) == 0 {
                        200
                    } else {
                        40
                    }
                } // V-stripes -> TX_8x16
                _ => {
                    // Edge-growing residual in BR quadrant -> ADST
                    let lx = x % 64;
                    if lx >= 32 && y >= 32 {
                        ((lx * 7 + y * 11) & 0xFF) as u8
                    } else {
                        120
                    }
                }
            };
            intra_fb[p] = v;
            intra_fb[p + 1] = v.saturating_add((x & 7) as u8);
            intra_fb[p + 2] = v.saturating_sub((y & 7) as u8);
            intra_fb[p + 3] = 255;
        }
    }
    let mut ienc = SmartTileEncoder::new();
    let mut idec = SmartTileDecoder::new();
    let init_pkt = ienc.encode(64, 64, &vec![0u8; 64 * 64 * 4], 72);
    idec.decode(64, 64, &init_pkt.payload).unwrap();
    ienc.set_resizing(true);
    let ip0 = ienc.encode(iw, ih, &intra_fb, 72);
    assert!(
        ip0.used_lossy,
        "resize keyframe should encode opaque Intra DCT"
    );
    idec.decode(iw, ih, &ip0.payload).unwrap();
    assert_eq!(
        idec.bgra.as_slice(),
        ienc.ref_bgra.as_slice(),
        "opaque Intra variable-TX frame must decode 100% bit-exact"
    );

    // 3. FLAG_CHROMA_444 on partial edge tiles (150x90), semi-transparent alpha, and no cross-tile blur.
    let (pw, ph) = (150u32, 90u32);
    let mut p444_a = vec![0u8; (pw * ph * 4) as usize];
    let mut p444_b = vec![0u8; (pw * ph * 4) as usize];
    for y in 0..ph as usize {
        for x in 0..pw as usize {
            let p = (y * pw as usize + x) * 4;
            let base = ((x * 3 + y * 5) & 0x7F) as u8;
            let red = ((x + y) & 1) == 0;
            p444_a[p] = if red {
                20 + (base >> 2)
            } else {
                180 + (base >> 2)
            };
            p444_a[p + 1] = 80 + (base >> 1);
            p444_a[p + 2] = if red {
                180 + (base >> 2)
            } else {
                20 + (base >> 2)
            };
            p444_a[p + 3] = if x >= 128 { 190 } else { 255 };
            p444_b[p] = if !red {
                24 + (base >> 2)
            } else {
                176 + (base >> 2)
            };
            p444_b[p + 1] = 84 + (base >> 1);
            p444_b[p + 2] = if !red {
                176 + (base >> 2)
            } else {
                24 + (base >> 2)
            };
            p444_b[p + 3] = if x >= 128 { 170 } else { 255 };
        }
    }
    let mut penc = SmartTileEncoder::new();
    let mut pdec = SmartTileDecoder::new();
    for f in [&p444_a, &p444_b, &p444_a, &p444_b] {
        let pkt = penc.encode(pw, ph, f, 88);
        pdec.decode(pw, ph, &pkt.payload).unwrap();
        assert_eq!(pdec.bgra.as_slice(), penc.ref_bgra.as_slice());
    }
    assert!(
        pdec.tile_video_scale.iter().all(|&s| s == 0),
        "FLAG_CHROMA_444 tiles must not trigger cross-tile video deblocking blur"
    );

    // 4. MED lossless on smooth alpha-only shadow gradient & partial edge tiles (15x13 and 5x5).
    let mut alpha_grad = vec![0u8; 15 * 13 * 4];
    for y in 0..13usize {
        for x in 0..15usize {
            let p = (y * 15 + x) * 4;
            alpha_grad[p + 3] = (20 + x * 8 + y * 6) as u8;
        }
    }
    let mut med_a_wire = Vec::new();
    write_lossless_raw_or_med(&alpha_grad, 15, 0, 0, 15, 13, &mut med_a_wire);
    assert_eq!(
        med_a_wire[0],
        MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED,
        "smooth alpha-only gradient on partial 15x13 tile should select MED"
    );
    let mut med_a_dec = vec![0u8; 15 * 13 * 4];
    let mut apos = 1usize;
    decode_lossless_med_tile(&med_a_wire, &mut apos, &mut med_a_dec, 15, 0, 0, 15, 13).unwrap();
    assert_eq!(med_a_dec, alpha_grad);

    let tiny = vec![42u8; 5 * 5 * 4];
    let mut tiny_wire = Vec::new();
    write_lossless_raw_or_med(&tiny, 5, 0, 0, 5, 5, &mut tiny_wire);
    assert_eq!(
        tiny_wire[0], MODE_LOSSLESS_RAW,
        "<8x8 tile must fall back to RAW"
    );

    // 5. TileRingCache wrap-around & eviction past TILE_CACHE_SLOTS (256 slots).
    let (ww, wh) = (1024u32, 1280u32); // 16 * 20 = 320 > 256 tiles!
    let mut big_a = vec![0u8; (ww * wh * 4) as usize];
    let mut big_b = vec![0u8; (ww * wh * 4) as usize];
    for y in 0..wh as usize {
        for x in 0..ww as usize {
            let p = (y * ww as usize + x) * 4;
            let tx = x / 64;
            let ty = y / 64;
            big_a[p] = ((x * 3 + tx * 17) & 0xFF) as u8;
            big_a[p + 1] = ((y * 5 + ty * 23) & 0xFF) as u8;
            big_a[p + 2] = (((x ^ y) + tx * 7 + ty * 11) & 0xFF) as u8;
            big_a[p + 3] = 255;
            big_b[p] = big_a[p].wrapping_add(37);
            big_b[p + 1] = big_a[p + 1].wrapping_add(73);
            big_b[p + 2] = big_a[p + 2].wrapping_add(111);
            big_b[p + 3] = 255;
        }
    }
    let mut wenc = SmartTileEncoder::new();
    let mut wdec = SmartTileDecoder::new();
    let wp1 = wenc.encode(ww, wh, &big_a, 80);
    wdec.decode(ww, wh, &wp1.payload).unwrap();
    assert_eq!(wenc.tile_cache.num_slots, TILE_CACHE_SLOTS);
    assert_eq!(wenc.tile_cache.next_slot, wdec.tile_cache.next_slot);
    // Switch 2 tiles: one evicted (tile 0) and one still resident (tile 319) -> back to big_a.
    let mut partial_b = big_a.clone();
    for &(tx, ty) in &[(0usize, 0usize), (15usize, 19usize)] {
        for py in 0..64usize {
            let off = ((ty * 64 + py) * ww as usize + tx * 64) * 4;
            partial_b[off..off + 256].copy_from_slice(&big_b[off..off + 256]);
        }
    }
    let wp2 = wenc.encode(ww, wh, &partial_b, 80);
    wdec.decode(ww, wh, &wp2.payload).unwrap();
    for t in &mut wenc.tiles {
        t.motion_streak = 0;
    }
    let wp3 = wenc.encode(ww, wh, &big_a, 80);
    wdec.decode(ww, wh, &wp3.payload).unwrap();
    assert_eq!(wenc.tile_cache.next_slot, wdec.tile_cache.next_slot);
    assert_eq!(wdec.bgra.as_slice(), big_a.as_slice());

    // 6. Malformed / adversarial packet rejection tests.
    let pack = |raw: &[u8]| lz4_flex::compress_prepend_size(raw);
    let mut adec = SmartTileDecoder::new();
    // (a) Reserved flag bit 7 set
    assert!(adec
        .decode(64, 64, &pack(&[PACKET_VERSION, 0x80, 75, 0, 0, 0, 0, 0]))
        .is_err());
    // (b) Mutually exclusive FLAG_TILE_AQ | FLAG_CHROMA_444
    assert!(adec
        .decode(
            64,
            64,
            &pack(&[
                PACKET_VERSION,
                FLAG_TILE_AQ | FLAG_CHROMA_444,
                85,
                0,
                0,
                0,
                0,
                0
            ])
        )
        .is_err());
    // (c) Out-of-bounds CopyRectOp
    let mut oob_cr = vec![PACKET_VERSION, 0, 75, 1];
    oob_cr.extend_from_slice(&60000u16.to_le_bytes()); // dst_x
    oob_cr.extend_from_slice(&0u16.to_le_bytes()); // dst_y
    oob_cr.extend_from_slice(&64u16.to_le_bytes()); // w
    oob_cr.extend_from_slice(&64u16.to_le_bytes()); // h
    oob_cr.extend_from_slice(&0u16.to_le_bytes()); // src_x
    oob_cr.extend_from_slice(&0u16.to_le_bytes()); // src_y
    oob_cr.extend_from_slice(&0u32.to_le_bytes()); // 0 tiles
    assert!(adec.decode(64, 64, &pack(&oob_cr)).is_err());
    // (d) Trailing garbage byte after 0 tiles
    assert!(adec
        .decode(
            64,
            64,
            &pack(&[PACKET_VERSION, FLAG_KEYFRAME, 75, 0, 0, 0, 0, 0, 0xAA])
        )
        .is_err());
    // (e) OOB cache hit slot & truncated cache hit
    let mut oob_cache = vec![PACKET_VERSION, 0, 75, 0];
    oob_cache.extend_from_slice(&1u32.to_le_bytes());
    oob_cache.extend_from_slice(&0u16.to_le_bytes());
    oob_cache.extend_from_slice(&0u16.to_le_bytes());
    oob_cache.push(MODE_MV_SKIP | MODE_FLAG_CACHE_HIT);
    oob_cache.extend_from_slice(&99u16.to_le_bytes());
    assert!(adec.decode(64, 64, &pack(&oob_cache)).is_err());
    oob_cache.pop(); // truncated 1-byte slot
    assert!(adec.decode(64, 64, &pack(&oob_cache)).is_err());
    // (f) Truncated SUBTILE_MV_SENTINEL quad-MV packet
    let mut bad_qmv = vec![PACKET_VERSION, FLAG_PREV_REF, 75, 0];
    bad_qmv.extend_from_slice(&1u32.to_le_bytes());
    bad_qmv.extend_from_slice(&0u16.to_le_bytes());
    bad_qmv.extend_from_slice(&0u16.to_le_bytes());
    bad_qmv.push(MODE_DCT_INTER | MODE_FLAG_LOCAL_MV);
    bad_qmv.push(SUBTILE_MV_SENTINEL as u8);
    bad_qmv.extend_from_slice(&[0, 0, 0]); // truncated (< 8 MV bytes)
    assert!(adec.decode(64, 64, &pack(&bad_qmv)).is_err());
    // (g) PLANE_MODE_PLANAR_FLAG on SCC (apply_loop_filter = false)
    let lq = build_quant_table(&BASE_LUMA_QUANT, 75);
    let mut ppos = 0usize;
    let mut pre = [0i32; 64 * 64];
    assert!(decode_plane_ext(
        &[PLANE_MODE_PLANAR_FLAG | PLANE_MODE_ZERO, 0, 0, 0, 0],
        &mut ppos,
        None,
        &mut pre,
        64,
        8,
        8,
        &lq,
        false
    )
    .is_err());
    // (h) Truncated MED payload
    let mut mpos = 1usize;
    let mut mdec = vec![0u8; 64 * 64 * 4];
    assert!(decode_lossless_med_tile(
        &[MODE_LOSSLESS_RAW | MODE_FLAG_LOSSLESS_MED, 1, 2, 3],
        &mut mpos,
        &mut mdec,
        64,
        0,
        0,
        64,
        64
    )
    .is_err());
}
