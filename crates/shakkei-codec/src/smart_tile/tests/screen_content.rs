//! Tiles of text and icons: solid, palette, text ramp, copies within the tile row, small blocks.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;

use crate::smart_tile::apply_test_overrides;
use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::color::{
    bgra_tile_to_ycbcr420, ycbcr420_cfl_to_bgra_tile, ycbcr420_to_bgra_tile,
};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::compression::decompress_lz4_bounded;
use crate::smart_tile::decode::lossless::decode_lossless_residual_tile;
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::choose::fit_cfl_alphas_cpu;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::gpu_batch::encode_tiles_with_gpu;
use crate::smart_tile::encode::intrabc::{hash_8x8_direct, IntraBcHashTable};
use crate::smart_tile::encode::lossless::write_lossless_refinement_tile;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::motion::tile_equals;
use crate::smart_tile::encode::plane::encode_and_reconstruct_plane_ext;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::tile::{TileBand, TileOutput, TilePolicy};
use crate::smart_tile::encode::SmartTileEncoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::format::FLAG_PREV_REF;
use crate::smart_tile::format::{
    FLAG_KEYFRAME, MAX_DECODED_FRAME_BYTES, MODE_FLAG_SUBTRACT_GREEN, MODE_LOSSLESS_RESIDUAL,
    MODE_PALETTE, PACKET_VERSION, TILE_SIZE,
};
use crate::smart_tile::quant::{build_quant_table, BASE_CHROMA_QUANT, BASE_LUMA_QUANT};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, vram};

#[test]
fn scc_solid_palette_cache_and_text_ramp_roundtrip_and_band_parity() {
    // Non-multiple-of-64 grid: 9x6 = 54 tiles (>= 48 tiles and >= 4 rows so multi-threaded
    // horizontal band workers and per-row RowColorCache both run!).
    let (w, h) = (540u32, 330u32);
    let cols = w.div_ceil(TILE_SIZE) as usize;
    let rows = h.div_ceil(TILE_SIZE) as usize;

    let make_scc_frame = |variant: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        let bg = if variant == 0 {
            [0x1e, 0x1e, 0x1e, 255]
        } else {
            [0xf7, 0xf5, 0xf4, 255]
        };
        let fg = if variant == 0 {
            [0xd6, 0x9c, 0x56, 255]
        } else {
            [0x24, 0x1e, 0x1a, 255]
        };
        for ty in 0..rows {
            let y0 = (ty as u32) * TILE_SIZE;
            let th = (h - y0).min(TILE_SIZE);
            for tx in 0..cols {
                let x0 = (tx as u32) * TILE_SIZE;
                let tw = (w - x0).min(TILE_SIZE);
                let kind = (tx + ty * 2 + variant as usize) % 6;
                for py in 0..th {
                    for px in 0..tw {
                        let idx = (((y0 + py) * w + (x0 + px)) * 4) as usize;
                        let c = match kind {
                            // 0: Opaque solid
                            0 => bg,
                            // 1: Translucent premultiplied solid
                            1 => [40, 60, 80, 160],
                            // 2: 2-color crisp border/panel (1-bit palette)
                            2 => {
                                if px == 0 || py == 0 || px == 16 {
                                    fg
                                } else {
                                    bg
                                }
                            }
                            // 3: 4-color UI badge (2-bit palette, inherits bg & fg from row cache)
                            3 => match (px / 8 + py / 8) % 4 {
                                0 => bg,
                                1 => fg,
                                2 => [0x3c, 0x3c, 0x3c, 255],
                                _ => [0xb0, 0xc9, 0x4e, 255],
                            },
                            // 4: 11-color syntax icon (4-bit palette)
                            4 => {
                                if px < 44 && py < 44 && (px % 4 == 0) && (py % 4 == 0) {
                                    let k = ((px / 4 + py / 4) % 10) as u8;
                                    [20 + k * 20, 40 + k * 15, 220 - k * 15, 255]
                                } else {
                                    bg
                                }
                            }
                            // 5: Antialiased text ramp (> 20 unique intermediate shades due to ±2 gamma tweak)
                            _ => {
                                if (6..56).contains(&px)
                                    && (8..52).contains(&py)
                                    && (py % 12 < 8)
                                    && (px % 7 >= 2)
                                {
                                    let t = ((px * 3 + py * 5) % 15 + 1).min(15);
                                    let inv = 15 - t;
                                    let mut b =
                                        (((bg[0] as u32 * inv + fg[0] as u32 * t) * 4369 + 32768)
                                            >> 16) as u8;
                                    let g = (((bg[1] as u32 * inv + fg[1] as u32 * t) * 4369
                                        + 32768)
                                        >> 16) as u8;
                                    let r = (((bg[2] as u32 * inv + fg[2] as u32 * t) * 4369
                                        + 32768)
                                        >> 16) as u8;
                                    if (2..14).contains(&t) && (px & 1) == 0 {
                                        b = b.saturating_add(2);
                                    }
                                    [b, g, r, 255]
                                } else {
                                    bg
                                }
                            }
                        };
                        fb[idx..idx + 4].copy_from_slice(&c);
                    }
                }
            }
        }
        fb
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    let f0 = make_scc_frame(0);
    let p0 = enc.encode(w, h, &f0, 80);
    let raw0 = decompress_lz4_bounded(&p0.payload, MAX_DECODED_FRAME_BYTES).unwrap();
    // Verify raw uncompressed packet is dramatically smaller than 54 * 16 KiB = 884 KiB!
    assert!(
        raw0.len() < 90 * 1024,
        "SCC modes should shrink pre-LZ4 packet drastically, got {} B",
        raw0.len()
    );
    let d0 = dec.decode(w, h, &p0.payload).unwrap();
    assert_eq!(d0.as_slice(), enc.ref_bgra.as_slice());
    for (a, b) in d0.iter().zip(f0.iter()) {
        assert!(a.abs_diff(*b) <= 2, "AA ramp error exceeded 2: {a} vs {b}");
    }

    // One-shot full UI theme switch at Q=60: SCC exempts tiles from blurry Half-Res DCT!
    let f1 = make_scc_frame(1);
    let p1 = enc.encode(w, h, &f1, 60);
    let d1 = dec.decode(w, h, &p1.payload).unwrap();
    assert_eq!(d1.as_slice(), enc.ref_bgra.as_slice());
    for (a, b) in d1.iter().zip(f1.iter()) {
        assert!(
            a.abs_diff(*b) <= 2,
            "Frame-1 UI switch should be visually lossless (<=2 err), got {a} vs {b}"
        );
    }

    // Idle lossless refresh cleans up the ±2 gamma tweak on AA text ramp tiles bit-identically.
    let mut latest = d1;
    while let Some(rp) = enc.encode_lossless_refresh(64, 256 * 1024) {
        latest = dec.decode(w, h, &rp.payload).unwrap();
    }
    assert_eq!(latest, f1);
}

#[test]
fn scc_intrabc_2d_subblock_and_whole_tile_deduplicate_glyphs_and_icons() {
    // 1. Verify 2D Rabin-Karp rolling hash matches `hash_8x8_direct` at arbitrary (px, py) offsets.
    {
        let mut tile = vec![0x1eu8; 64 * 64 * 4];
        for y in 0..64u32 {
            for x in 0..64u32 {
                let i = ((y * 64 + x) * 4) as usize;
                if (5..49).contains(&x) && (7..53).contains(&y) && ((x * 3 + y * 5) % 4 == 0) {
                    tile[i] = ((x * 17 + y * 3) & 0xFF) as u8;
                    tile[i + 1] = ((x * 9 + y * 29) & 0xFF) as u8;
                    tile[i + 2] = ((x * 31 + y * 11) & 0xFF) as u8;
                }
                tile[i + 3] = 255;
            }
        }
        let mut ibc = IntraBcHashTable::new();
        ibc.insert_tile(&tile, 64, 0, 0, 64, 64);
        for &(px, py) in &[(5u32, 7u32), (11, 13), (23, 19), (37, 41), (41, 45)] {
            let (solid, h) = hash_8x8_direct(&tile, 64, px, py, true);
            assert!(!solid);
            let hits = ibc.lookup(h);
            assert!(
                hits.into_iter().flatten().any(|c| c == (px, py)),
                "rolling 2D hash failed to index non-8-aligned position ({px}, {py})"
            );
        }
    }

    // 2. Build a multi-band 640x384 (10x6 = 60 tiles) dark-mode code/icon canvas where each
    // non-empty tile contains > 24 multicolored antialiased shades (exceeding 16-color
    // MODE_PALETTE and 2-endpoint MODE_TEXT_RAMP), with repeated 8x8 glyph stamps placed at
    // non-8-aligned pixel coordinates AND repeated whole 64x64 tiles.
    let (w, h) = (640u32, 384u32);
    let mut fb = vec![0u8; (w * h * 4) as usize];
    for px in fb.as_chunks_mut::<4>().0 {
        *px = [0x1e, 0x1e, 0x1e, 255];
    }

    let stamp_glyph = |fb: &mut [u8], x0: u32, y0: u32, kind: u32| {
        for dy in 0..8u32 {
            for dx in 0..8u32 {
                if (dx + dy * 2 + kind).is_multiple_of(3)
                    && (1..7).contains(&dx)
                    && (1..7).contains(&dy)
                {
                    let i = (((y0 + dy) * w + (x0 + dx)) * 4) as usize;
                    // Mix of blue, orange, purple, and teal antialiased shades (>24 colors/tile)
                    let c = match (dx + dy + kind) % 4 {
                        0 => [
                            0xd6 - (dx as u8 * 7),
                            0x9c - (dy as u8 * 5),
                            0x56 + (dx as u8 * 4),
                            255,
                        ],
                        1 => [
                            0x78 + (dy as u8 * 6),
                            0x91 - (dx as u8 * 4),
                            0xce - (dy as u8 * 5),
                            255,
                        ],
                        2 => [
                            0xc0 - (dx as u8 * 5),
                            0x86 + (dy as u8 * 6),
                            0xc5 - (dx as u8 * 3),
                            255,
                        ],
                        _ => [
                            0xb0 - (dy as u8 * 4),
                            0xc9 - (dx as u8 * 5),
                            0x4e + (dy as u8 * 6),
                            255,
                        ],
                    };
                    fb[i..i + 4].copy_from_slice(&c);
                }
            }
        }
    };

    for ty in 0..6u32 {
        for tx in 0..10u32 {
            let bx = tx * 64;
            let by = ty * 64;
            if tx == 5 && ty >= 1 {
                // Exact whole-tile duplicate of (tx=1, ty) -> exercises `sub_hdr == 0`!
                for py in 0..64u32 {
                    let s = (((by + py) * w + 64) * 4) as usize;
                    let d = (((by + py) * w + bx) * 4) as usize;
                    fb.copy_within(s..s + 64 * 4, d);
                }
                continue;
            }
            // Stamp 10 repeated glyphs per tile: source tile `tx == 0` places them at
            // non-8-aligned `(3, 5)` offsets (`IntraBcHashTable::insert_tile` indexes all offsets),
            // while later tiles `tx >= 1` place them on 8x8 sub-block boundaries + intra-tile repeats!
            let off_x = if tx == 0 { 3 } else { 0 };
            let off_y = if tx == 0 { 5 } else { 0 };
            for g in 0..10u32 {
                let gx = bx + off_x + (g % 5) * 8;
                let gy = by + off_y + (g / 5) * 24;
                let kind = (g + (ty % 2) * 3) % 6;
                stamp_glyph(&mut fb, gx, gy, kind);
            }
        }
    }

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let pkt = enc.encode(w, h, &fb, 80);
    assert!(
        !pkt.used_lossy,
        "IntraBC multi-color code canvas should encode 100% losslessly on frame 1"
    );
    let raw = decompress_lz4_bounded(&pkt.payload, MAX_DECODED_FRAME_BYTES).unwrap();
    // Verify raw pre-LZ4 stream is drastically smaller than 60 * 16,384 = 983,040 B
    assert!(
        raw.len() < 420_000,
        "expected IntraBC to shrink pre-LZ4 multi-color stream (<420 KB), got {} B",
        raw.len()
    );
    // Compare against pure 1D LZ4 of the raw BGRA buffer:
    let lz4_1d = lz4_flex::compress_prepend_size(&fb).len();
    assert!(
        pkt.payload.len() * 10 < lz4_1d * 8,
        "2D IntraBC packet ({} B) should beat 1D scanline LZ4 ({} B) by >20%",
        pkt.payload.len(),
        lz4_1d
    );
    let decoded = dec.decode(w, h, &pkt.payload).unwrap();
    assert_eq!(decoded, fb, "IntraBC decode must be 100% bit-exact");
}

#[test]
fn scc_dct_no_deblock_and_cfl_match_across_scalar_simd_gpu_and_vram() {
    // Non-multiple-of-64 grid (610x350 -> 10x6 = 60 tiles, odd bottom edge 350%64 = 30)
    // populated with high-chroma colored code glyphs on dark #1e1e1e background.
    let (w, h) = (610u32, 350u32);
    let make_colored_code_motion = |step: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let bg = [0x1e, 0x1e, 0x1e, 255];
                // Colored 1-2px antialiased glyph strokes shifting diagonally per step
                let gx = x.wrapping_add(step * 5);
                let gy = y.wrapping_add(step * 3);
                if (gy % 14 >= 2 && gy % 14 <= 10)
                    && (gx % 9 == 2 || (gy % 14 == 6 && (gx % 9) >= 2 && (gx % 9) <= 6))
                {
                    // Saturating vivid red/orange or electric blue per tile column
                    let fg = if ((x / 64 + y / 64 + step) & 1) == 0 {
                        [0x40, 0x50, 0xf2, 255] // vivid red #f25040
                    } else {
                        [0xf5, 0x8a, 0x28, 255] // electric blue #288af5
                    };
                    fb[i..i + 4].copy_from_slice(&fg);
                } else {
                    fb[i..i + 4].copy_from_slice(&bg);
                }
            }
        }
        fb
    };

    let f0 = make_colored_code_motion(0);
    let f1 = make_colored_code_motion(1);
    let f2 = make_colored_code_motion(2); // motion_streak == 2 and a low quality -> triggers MODE_DCT_SCC_*!
    let f3 = make_colored_code_motion(3); // consecutive MODE_DCT_SCC_INTER!

    // 1. CPU SIMD vs CPU Scalar bit-exact encoder & decoder parity!
    let (p2_simd, p3_simd, ref_simd) = {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                apply_test_overrides((false, false));
            }
        }
        let _r = Reset;
        apply_test_overrides((false, true)); // SIMD on, GPU off
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        let _ = dec
            .decode(w, h, &enc.encode(w, h, &f0, 68).payload)
            .unwrap();
        enc.advance_test_clock(Duration::from_millis(16));
        let _ = dec
            .decode(w, h, &enc.encode(w, h, &f1, 68).payload)
            .unwrap();
        enc.advance_test_clock(Duration::from_millis(16));
        let p2 = enc.encode(w, h, &f2, 28);
        assert!(
            p2.used_lossy,
            "motion_streak>=2 SCC at a low quality should use MODE_DCT_SCC"
        );
        let d2 = dec.decode(w, h, &p2.payload).unwrap();
        assert_eq!(d2, enc.ref_bgra);
        enc.advance_test_clock(Duration::from_millis(16));
        let p3 = enc.encode(w, h, &f3, 24); // Q=24 tests SCC staying Full-Res while the frame is half-res!
        let d3 = dec.decode(w, h, &p3.payload).unwrap();
        assert_eq!(d3, enc.ref_bgra);
        (p2, p3, enc.ref_bgra)
    };

    {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                apply_test_overrides((false, false));
            }
        }
        let _r = Reset;
        apply_test_overrides((true, true)); // Scalar only
        let mut enc_sc = SmartTileEncoder::new();
        enc_sc.enable_test_clock();
        let mut dec_sc = SmartTileDecoder::new();
        let _ = dec_sc
            .decode(w, h, &enc_sc.encode(w, h, &f0, 68).payload)
            .unwrap();
        enc_sc.advance_test_clock(Duration::from_millis(16));
        let _ = dec_sc
            .decode(w, h, &enc_sc.encode(w, h, &f1, 68).payload)
            .unwrap();
        enc_sc.advance_test_clock(Duration::from_millis(16));
        let p2_sc = enc_sc.encode(w, h, &f2, 28);
        enc_sc.advance_test_clock(Duration::from_millis(16));
        let p3_sc = enc_sc.encode(w, h, &f3, 24);
        assert_eq!(
            p2_sc.payload, p2_simd.payload,
            "Scalar vs SIMD MODE_DCT_SCC packet mismatch"
        );
        assert_eq!(p3_sc.payload, p3_simd.payload);
        let _ = dec_sc.decode(w, h, &p2_sc.payload).unwrap();
        let d3_sc = dec_sc.decode(w, h, &p3_sc.payload).unwrap();
        assert_eq!(
            d3_sc, ref_simd,
            "Scalar vs SIMD CfL BGRA reconstruction mismatch"
        );
    }

    // 2. Verify CfL + no-deblock substantially improves colored-glyph chroma MSE over plain 4:2:0 DCT + deblock!
    {
        let lq = build_quant_table(&BASE_LUMA_QUANT, 68);
        let cq = build_quant_table(&BASE_CHROMA_QUANT, 68);
        let mut cy = [0i32; 4096];
        let mut ccb = [0i32; 1024];
        let mut ccr = [0i32; 1024];
        bgra_tile_to_ycbcr420(&f2, w, 0, 0, 64, 64, &mut cy, &mut ccb, &mut ccr);

        let mut ry_old = [0i32; 4096];
        let mut rcb_old = [0i32; 1024];
        let mut rcr_old = [0i32; 1024];
        let mut tmp = Vec::new();
        encode_and_reconstruct_plane_ext(&cy, None, &mut ry_old, 64, 8, 8, &lq, true, &mut tmp);
        encode_and_reconstruct_plane_ext(&ccb, None, &mut rcb_old, 32, 4, 4, &cq, true, &mut tmp);
        encode_and_reconstruct_plane_ext(&ccr, None, &mut rcr_old, 32, 4, 4, &cq, true, &mut tmp);
        let mut out_old = vec![0u8; 64 * 64 * 4];
        ycbcr420_to_bgra_tile(
            &ry_old,
            &rcb_old,
            &rcr_old,
            None,
            &mut out_old,
            64,
            0,
            0,
            64,
            64,
        );

        let mut ry_scc = [0i32; 4096];
        let mut rcb_scc = [0i32; 1024];
        let mut rcr_scc = [0i32; 1024];
        tmp.clear();
        encode_and_reconstruct_plane_ext(&cy, None, &mut ry_scc, 64, 8, 8, &lq, false, &mut tmp);
        encode_and_reconstruct_plane_ext(&ccb, None, &mut rcb_scc, 32, 4, 4, &cq, false, &mut tmp);
        encode_and_reconstruct_plane_ext(&ccr, None, &mut rcr_scc, 32, 4, 4, &cq, false, &mut tmp);
        let (acb, acr) = fit_cfl_alphas_cpu(&f2, w, 0, 0, 64, 64, &ry_scc, &rcb_scc, &rcr_scc);
        assert!(
            acb != 0 || acr != 0,
            "expected non-zero CfL weights on vivid colored text"
        );
        let mut out_scc = vec![0u8; 64 * 64 * 4];
        ycbcr420_cfl_to_bgra_tile(
            &ry_scc,
            &rcb_scc,
            &rcr_scc,
            None,
            acb,
            acr,
            &mut out_scc,
            64,
            0,
            0,
            64,
            64,
        );

        let rgb_se = |recon: &[u8]| -> u64 {
            let mut se = 0u64;
            for py in 0..64usize {
                for px in 0..64usize {
                    let s = (py * w as usize + px) * 4;
                    let d = (py * 64 + px) * 4;
                    for c in 0..3 {
                        let e = f2[s + c].abs_diff(recon[d + c]) as u64;
                        se += e * e;
                    }
                }
            }
            se
        };
        let se_old = rgb_se(&out_old);
        let se_scc = rgb_se(&out_scc);
        assert!(
            se_scc * 2 < se_old,
            "expected SCC DCT + CfL squared error ({se_scc}) to be < 50% of 4:2:0+deblock ({se_old})"
        );
    }

    // 3. Hardware GPU batch shader (`smart_tile_gpu`) & zero-copy VRAM (`smart_tile_vram`) parity!
    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        // 3a. `encode_tiles_with_gpu` bit-exact packet & ref parity vs CPU `p2_simd`!
        {
            let mut enc_g = SmartTileEncoder::new();
            enc_g.enable_test_clock();
            let _ = enc_g.encode(w, h, &f0, 68);
            enc_g.advance_test_clock(Duration::from_millis(16));
            let _ = enc_g.encode(w, h, &f1, 68);
            enc_g.advance_test_clock(Duration::from_millis(16));
            let ecols = w.div_ceil(TILE_SIZE) as usize;
            let erows = h.div_ceil(TILE_SIZE) as usize;
            let mut dirty = Vec::new();
            let now = enc_g.now();
            for ty in 0..erows {
                let y0 = (ty as u32) * TILE_SIZE;
                let th = (h - y0).min(TILE_SIZE);
                for tx in 0..ecols {
                    let x0 = (tx as u32) * TILE_SIZE;
                    let tw = (w - x0).min(TILE_SIZE);
                    let tidx = ty * ecols + tx;
                    if !tile_equals(&enc_g.ref_bgra, &f2, w, x0, y0, tw, th) {
                        enc_g.tiles[tidx].motion_streak =
                            enc_g.tiles[tidx].motion_streak.saturating_add(1);
                        enc_g.tiles[tidx].last_change = Some(now);
                        dirty.push((tx, ty, x0, y0, tw, th, tidx));
                    }
                }
            }
            enc_g.prev_ref_bgra.resize(f2.len(), 0);
            enc_g.prev_ref_bgra.copy_from_slice(&enc_g.ref_bgra);
            let lq = build_quant_table(&BASE_LUMA_QUANT, 28);
            let cq = build_quant_table(&BASE_CHROMA_QUANT, 28);
            let mut raw_pkt = vec![PACKET_VERSION, 0, 28, 0];
            raw_pkt.extend_from_slice(&(dirty.len() as u32).to_le_bytes());
            let policy = TilePolicy {
                allow_single_frame_lossy: true,
                frame_mv: None,
                ..TilePolicy::new(28, (&lq, &cq))
            };
            let frame_band = TileBand {
                reference: &mut enc_g.ref_bgra,
                prev_ref: None,
                prev_src: None,
                cur: &f2,
                tiles: &mut enc_g.tiles,
                size: (w, h),
                y_offset: 0,
                tidx_offset: 0,
            };
            let mut out = TileOutput {
                bytes: raw_pkt,
                ..TileOutput::default()
            };
            let prev_ref = &mut enc_g.prev_ref_bgra;
            encode_tiles_with_gpu(
                &engine, &policy, frame_band, prev_ref, true, &dirty, &mut out,
            )
            .expect("GPU SCC DCT batch encode should succeed");
            let mut raw_pkt = out.bytes;
            if out.used_local_mv {
                raw_pkt[1] |= FLAG_PREV_REF;
            }
            let gpu_payload = compress_packet_adaptive(&raw_pkt, out.used_lossy);
            assert_eq!(
                gpu_payload, p2_simd.payload,
                "smart_tile_gpu MODE_DCT_SCC packet must match CPU bit-for-bit"
            );
        }

        // 3b. `encode_gpu_texture` (VRAM) zero-drift across Q=68 (scale=1) & Q=28, 24 (scaled down, override -> scale=1 SCC) + lossless idle convergence!
        {
            let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("test_scc_vram_cfl"),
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
            let gf = vram::GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: tex.clone(),
                view,
                crop_x: 0,
                crop_y: 0,
                width: w,
                height: h,
                rb_swizzle: false,
                memory: vram::FrameMemory::Private,
                hold: None,
            };
            let mut venc = SmartTileEncoder::new();
            venc.enable_test_clock();
            let mut vdec = SmartTileDecoder::new();
            for (frame, q) in [(&f0, 68u8), (&f1, 68), (&f2, 28), (&f3, 24)] {
                venc.advance_test_clock(Duration::from_millis(16));
                engine.queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    frame,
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
                let pkt = venc.encode_gpu_texture(&gf, q).unwrap();
                let dec_fb = vdec.decode(w, h, &pkt.payload).unwrap();
                let vram_ref = venc
                    .vram_state
                    .as_ref()
                    .unwrap()
                    .download_ref_bgra()
                    .unwrap();
                assert_eq!(
                    dec_fb, vram_ref,
                    "VRAM vs Decoder drift on MODE_DCT_SCC at Q={q}"
                );
            }
            let mut final_fb = Vec::new();
            while let Some(rp) = venc.encode_lossless_refresh(64, 512 * 1024) {
                final_fb = vdec.decode(w, h, &rp.payload).unwrap();
            }
            assert_eq!(final_fb, f3);
        }
    }
}

#[test]
fn subblock_16x16_rice_and_lz4_fallback_beat_global_rice_and_reject_bad_headers() {
    // 1. Mixed natural tile (3 exact-zero 16x16 quadrants + 1 textured quadrant with ±6 deltas):
    //    16x16 sub-block Rice skips the 3 zero quadrants (`nonzero_mask` has 4 bits set out of 16).
    {
        let w = 64u32;
        let mut cur = vec![0u8; 64 * 64 * 4];
        for y in 0..64u32 {
            for x in 0..64u32 {
                let i = ((y * 64 + x) * 4) as usize;
                cur[i] = ((x * 7 + y * 5) & 0xFF) as u8;
                cur[i + 1] = (((x * 11) ^ (y * 13)) & 0xFF) as u8;
                cur[i + 2] = ((x * 3 + y * 17) & 0xFF) as u8;
                cur[i + 3] = 255;
            }
        }
        let mut rf = cur.clone();
        // Perturb only top-left 32x32 (4 of the 16 sub-blocks) with ±6 error
        for y in 0..32u32 {
            for x in 0..32u32 {
                let i = ((y * 64 + x) * 4) as usize;
                rf[i] = rf[i].wrapping_add(((x + y) % 11) as u8).wrapping_sub(5);
            }
        }
        let mut dec_buf = rf.clone();
        let mut samples = Vec::new();
        let mut cache = RowColorCache::new();
        let mut tile_body = Vec::new();
        write_lossless_refinement_tile(
            &mut rf,
            &cur,
            w,
            0,
            0,
            64,
            64,
            &mut cache,
            &mut samples,
            &mut tile_body,
        );
        assert_eq!(tile_body[0] & 0x0F, MODE_LOSSLESS_RESIDUAL);
        let mask = u16::from_le_bytes([tile_body[1], tile_body[2]]);
        assert_eq!(
            mask.count_ones(),
            4,
            "only 4 of 16 sub-blocks had non-zero deltas"
        );
        // Tile-global Rice would need >= 2100 B (~1152 B just for the 12 zero sub-blocks + ~1026 B for the 4 active sub-blocks)!
        assert!(
            tile_body.len() < 1150,
            "expected 16x16 sub-block skip to stay < 1150 B (<55% of global Rice), got {} B",
            tile_body.len()
        );
        let mut pos = 1usize;
        decode_lossless_residual_tile(
            &tile_body,
            &mut pos,
            false,
            (tile_body[0] & MODE_FLAG_SUBTRACT_GREEN) != 0,
            &mut dec_buf,
            w,
            0,
            0,
            64,
            64,
        )
        .unwrap();
        assert_eq!(pos, tile_body.len());
        assert_eq!(dec_buf, cur);
    }

    // 2. DCT-ringing-polluted flat UI card (3 colors in `cur`, noisy ringing in `ref`):
    //    LZ4-aware fallback estimator picks `MODE_PALETTE` instead of bloated Rice!
    {
        let mut cur = vec![0u8; 64 * 64 * 4];
        let mut rf = vec![0u8; 64 * 64 * 4];
        for y in 0..64u32 {
            for x in 0..64u32 {
                let i = ((y * 64 + x) * 4) as usize;
                let c = if x == 0 || y == 0 {
                    [0x3c, 0x3c, 0x3c, 255]
                } else if (8..24).contains(&y) && (8..40).contains(&x) {
                    [0xd6, 0x9c, 0x56, 255]
                } else {
                    [0x1e, 0x1e, 0x1e, 255]
                };
                cur[i..i + 4].copy_from_slice(&c);
                // Simulate ±4 DCT ringing noise everywhere in `rf`
                let ring = (((x * 13 + y * 7) % 9) as i8 - 4) as u8;
                rf[i] = c[0].wrapping_add(ring);
                rf[i + 1] = c[1].wrapping_sub(ring);
                rf[i + 2] = c[2].wrapping_add(ring / 2);
                rf[i + 3] = 255;
            }
        }
        let mut samples = Vec::new();
        let mut cache = RowColorCache::new();
        let mut tile_body = Vec::new();
        write_lossless_refinement_tile(
            &mut rf,
            &cur,
            64,
            0,
            0,
            64,
            64,
            &mut cache,
            &mut samples,
            &mut tile_body,
        );
        assert_eq!(
            tile_body[0], MODE_PALETTE,
            "ringing-polluted flat UI card should fall back to compact MODE_PALETTE"
        );
    }

    // 3. Adversarial residual headers rejected cleanly.
    let wrap = |w: u32, h: u32, body: &[u8]| -> Result<Vec<u8>> {
        let mut raw = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(body);
        SmartTileDecoder::new().decode(w, h, &lz4_flex::compress_prepend_size(&raw))
    };
    // 3a. 20x20 partial tile has 2x2 = 4 sub-blocks -> bit 4 (0x0010) is out of range!
    assert!(wrap(
        20,
        20,
        &[MODE_LOSSLESS_RESIDUAL, 0x10, 0x00, 0x01, 0x00, 0x00]
    )
    .is_err());
    // 3b. nonzero_mask == 0 with non-zero bitstream_len
    assert!(wrap(
        32,
        32,
        &[MODE_LOSSLESS_RESIDUAL, 0x00, 0x00, 0x01, 0x00, 0x00]
    )
    .is_err());
    // 3c. sub-block Rice parameter k = 6 (top 3 bits 0b110 = 0xC0) > 5
    assert!(wrap(
        16,
        16,
        &[MODE_LOSSLESS_RESIDUAL, 0x01, 0x00, 0x01, 0x00, 0xC0]
    )
    .is_err());
}
