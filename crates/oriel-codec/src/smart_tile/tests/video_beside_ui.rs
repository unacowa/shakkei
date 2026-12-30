//! Moving pictures beside an interface that must stay exact.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
use std::time::Duration;

use crate::smart_tile::compression::compress_packet_adaptive;
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::choose::compute_dirty_16x16_mask;
use crate::smart_tile::encode::refresh::{
    DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES, SETTLED_REFINE_DELAY,
};
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::encode::{SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{
    FLAG_KEYFRAME, MODE_DCT_INTER, MODE_DCT_INTRA, MODE_FLAG_MV, MODE_FLAG_SUBBLOCK_MASK,
    PACKET_VERSION, TILE_SIZE,
};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, vram};

#[test]
fn subblock_16x16_mask_stops_video_spillover_onto_adjacent_ui_and_rejects_bad_masks() {
    let w = 512u32;
    let h = 512u32;
    // Mixed-content window: crisp colored UI header + text at y=64..96, playing video at
    // y=100..480 (straddling tile row ty=1 = y=64..128 and left border x=100..480!).
    let make_frame = |phase: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                if (100..480).contains(&y) && (100..480).contains(&x) {
                    let fx = (x as f64 + phase as f64 * 17.0) / 32.0;
                    let fy = (y as f64 + phase as f64 * 13.0) / 29.0;
                    fb[o] = (128.0 + 90.0 * (fx + fy).sin()).clamp(4.0, 250.0) as u8;
                    fb[o + 1] = (120.0 + 85.0 * fy.cos()).clamp(4.0, 250.0) as u8;
                    fb[o + 2] = (130.0 + 95.0 * fx.sin()).clamp(4.0, 250.0) as u8;
                    fb[o + 3] = 255;
                } else if (68..92).contains(&y) && (x % 8 == 2 || y == 74 || y == 86) {
                    // Crisp red/cyan UI text strokes in y=64..96 (same 64x64 tile as video y=100!)
                    fb[o..o + 4].copy_from_slice(&[64, 196, 248, 255]);
                } else {
                    fb[o..o + 4].copy_from_slice(&[30, 30, 34, 255]);
                }
            }
        }
        fb
    };

    // 1. CPU path: verify zero spillover in y=64..96 and x=64..96 across 6 video frames at Q=30.
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let f0 = make_frame(0);
    let p0 = enc.encode(w, h, &f0, 80);
    assert_eq!(dec.decode(w, h, &p0.payload).unwrap(), f0);

    let mut last_f = f0.clone();
    for step in 1..=6u32 {
        let f = make_frame(step);
        let pkt = enc.encode(w, h, &f, 30);
        let (disp, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
        assert_eq!(
            *dec.bgra, enc.ref_bgra,
            "CPU sub-block masked frame {step} must stay bit-exact with reference"
        );
        // Every pixel in y=64..96 (top two 16x16 quadrant rows of border tile row ty=1)
        // MUST remain 100% bit-exact lossless — zero video spillover!
        for y in 64..96u32 {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                assert_eq!(
                    &disp[o..o + 4],
                    &f0[o..o + 4],
                    "video spilled onto static UI pixel ({x}, {y}) on CPU step {step}"
                );
            }
        }
        // Same for left static margin x=64..96 (left two 16x16 quadrant cols of border col tx=1)
        for y in 0..h {
            for x in 64..96u32 {
                let o = ((y * w + x) * 4) as usize;
                assert_eq!(
                    &disp[o..o + 4],
                    &f0[o..o + 4],
                    "video spilled onto left UI margin pixel ({x}, {y}) on CPU step {step}"
                );
            }
        }
        last_f = f;
    }
    while let Some(rp) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &rp.payload).unwrap();
    }
    assert_eq!(*dec.bgra, last_f);

    // 2. VRAM GPU path: identical spillover-free guarantee.
    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("subblock_mask_vram_tex"),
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
        let mut v_last = f0.clone();
        for step in 1..=6u32 {
            let f = make_frame(step);
            upload(&f);
            let pkt = venc.encode_gpu_texture(&gframe, 30).unwrap();
            let (disp, _) = vdec.decode_with_damage(w, h, &pkt.payload).unwrap();
            for y in 64..96u32 {
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    assert_eq!(
                        &disp[o..o + 4],
                        &f0[o..o + 4],
                        "video spilled onto static UI pixel ({x}, {y}) on VRAM step {step}"
                    );
                }
            }
            v_last = f;
        }
        while let Some(rp) =
            venc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
        {
            let _ = vdec.decode(w, h, &rp.payload).unwrap();
        }
        assert_eq!(
            *vdec.bgra, v_last,
            "VRAM sub-block masked frames must converge lossless"
        );
    }

    // 3. Adversarial malformed MODE_FLAG_SUBBLOCK_MASK packets must be cleanly rejected.
    let mut bad_dec = SmartTileDecoder::new();
    let seed_pkt = compress_packet_adaptive(
        &[
            PACKET_VERSION,
            FLAG_KEYFRAME,
            80,
            0,
            0,
            0,
            0,
            0, // 0 tiles
        ],
        false,
    );
    let _ = bad_dec.decode(40, 28, &seed_pkt).unwrap();

    let make_bad_tile = |mode: u8, extra: &[u8]| -> Vec<u8> {
        let mut raw = vec![PACKET_VERSION, 0, 60, 0, 1, 0, 0, 0, 0, 0, 0, 0, mode];
        raw.extend_from_slice(extra);
        compress_packet_adaptive(&raw, false)
    };
    // Zero mask
    assert!(bad_dec
        .decode(
            40,
            28,
            &make_bad_tile(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK, &[0, 0])
        )
        .is_err());
    // Out-of-bounds mask bit (40x28 has 3x2 = 6 sub-blocks -> bit 6 invalid)
    assert!(bad_dec
        .decode(
            40,
            28,
            &make_bad_tile(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK, &[1 << 6, 0])
        )
        .is_err());
    // Truncated mask header
    assert!(bad_dec
        .decode(
            40,
            28,
            &make_bad_tile(MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK, &[1])
        )
        .is_err());
    // Invalid mode combination (Intra + SUBBLOCK_MASK)
    assert!(bad_dec
        .decode(
            40,
            28,
            &make_bad_tile(MODE_DCT_INTRA | MODE_FLAG_SUBBLOCK_MASK, &[1, 0])
        )
        .is_err());
    // Invalid flag combination (MV + SUBBLOCK_MASK)
    assert!(bad_dec
        .decode(
            40,
            28,
            &make_bad_tile(
                MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK | MODE_FLAG_MV,
                &[1, 0]
            ),
        )
        .is_err());
}

#[test]
fn mixed_content_scrolled_video_crops_edges_and_converges_all_static_tiles_on_cpu_and_vram() {
    let w = 1280u32;
    let h = 768u32;
    let cols = (w / TILE_SIZE) as usize; // 20
    let rows = (h / TILE_SIZE) as usize; // 12

    // Realistic mixed-content browser window:
    // - Top navbar (y < 96), left sidebar (x < 192), right comments (x >= 1024), bottom feed (y >= 576)
    // - Non-64-aligned <video> rectangle at x=204..1012, y=108..564 (straddling tile borders on all 4 sides)
    let make_page =
        |scroll_y: u32, video_phase: u32, card_ver: u32, spinner_phase: u32| -> Vec<u8> {
            let mut fb = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                let wy = y + scroll_y;
                for x in 0..w {
                    let o = ((y * w + x) * 4) as usize;
                    if (204..1012).contains(&x) && (108..564).contains(&y) {
                        // Moving video inside non-64-aligned rectangle
                        let fx = (x as f64 + video_phase as f64 * 19.0) / 34.0;
                        let fy = (y as f64 + video_phase as f64 * 11.0) / 29.0;
                        fb[o] = (128.0 + 92.0 * (fx + fy).sin()).clamp(8.0, 248.0) as u8;
                        fb[o + 1] = (120.0 + 84.0 * fy.cos()).clamp(8.0, 248.0) as u8;
                        fb[o + 2] = (130.0 + 96.0 * fx.sin()).clamp(8.0, 248.0) as u8;
                        fb[o + 3] = 255;
                    } else if card_ver > 0 && (0..64).contains(&x) && (320..384).contains(&y) {
                        // Single-frame static card update at tile (0, 5) outside video
                        let p = ((x * 5 + y * 9 + card_ver * 41) & 0xFF) as u8;
                        fb[o..o + 4].copy_from_slice(&[p, p.wrapping_add(50), 210, 255]);
                    } else if spinner_phase > 0
                        && (1152..1216).contains(&x)
                        && (320..384).contains(&y)
                    {
                        // Isolated 1-tile animated UI widget at tile (18, 5) outside video
                        let p = ((x * 7 + y * 13 + spinner_phase * 37) & 0xFF) as u8;
                        fb[o..o + 4].copy_from_slice(&[200, p, p.wrapping_add(80), 255]);
                    } else {
                        // Crisp static UI text/cards/thumbnails outside video
                        let is_text = ((wy % 20) == 6 || (wy % 20) == 12) && ((x % 9) < 5);
                        let is_thumb = (1040..1260).contains(&x) && ((wy % 96) < 48);
                        if is_thumb {
                            fb[o] = ((x.wrapping_mul(3) + wy) & 0xFF) as u8;
                            fb[o + 1] = ((x ^ wy) & 0xFF) as u8;
                            fb[o + 2] = ((wy.wrapping_mul(5)) & 0xFF) as u8;
                            fb[o + 3] = 255;
                        } else if is_text {
                            fb[o..o + 4].copy_from_slice(&[228, 228, 234, 255]);
                        } else {
                            fb[o..o + 4].copy_from_slice(&[28, 28, 32, 255]);
                        }
                    }
                }
            }
            fb
        };

    let is_strictly_outside_video = |tx: usize, ty: usize| -> bool {
        // Video spans x=204..1012 (tx=3..=15) and y=108..564 (ty=1..=8)
        !(3..16).contains(&tx) || !(1..9).contains(&ty)
    };

    // Helper that runs the full mixed-content lifecycle on any encoder closure (CPU or VRAM).
    let run_scenario =
        |label: &str,
         mut encode_step: Box<dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket>,
         check_cpu_ref: bool| {
            let mut enc = SmartTileEncoder::new();
            enc.enable_test_clock();
            let mut dec = SmartTileDecoder::new();

            // Keyframe
            let f0 = make_page(0, 0, 0, 0);
            let p0 = encode_step(&mut enc, &f0, 80);
            let (d0, _) = dec.decode_with_damage(w, h, &p0.payload).unwrap();
            assert_eq!(*d0, f0, "{label}: keyframe mismatch");

            // Phase 1: Scroll video into view for 3 frames at Half-Res Q=48
            for s in 1..=3u32 {
                enc.advance_test_clock(Duration::from_millis(16));
                let f = make_page(s * 36, s, 0, 0);
                let pkt = encode_step(&mut enc, &f, 48);
                let _ = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
                if check_cpu_ref {
                    assert_eq!(*dec.bgra, enc.ref_bgra, "{label}: scroll {s} ref mismatch");
                }
            }

            // Phase 2: Stop scrolling (scroll_y=108), wait past SETTLED_REFINE_DELAY, then
            // play 25 consecutive video frames at Q=48 (no idle!).
            enc.advance_test_clock(SETTLED_REFINE_DELAY + Duration::from_millis(20));
            let mut top_border_snapshot = Vec::new();
            let mut last_disp = d0;
            let mut last_src = f0;
            for v in 4..=28u32 {
                enc.advance_test_clock(Duration::from_millis(16));
                let f = make_page(108, v, 0, 0);
                let pkt = encode_step(&mut enc, &f, 48);
                let (disp, _) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
                if check_cpu_ref {
                    assert_eq!(
                        *dec.bgra, enc.ref_bgra,
                        "{label}: video frame {v} ref mismatch"
                    );
                }
                if v == 12 {
                    // Snapshot top border UI strip y=64..96 (inside border tile row ty=1)
                    // after initial border Half-Res -> Full-Res upgrade has landed, and what
                    // the scroll left beside the video got exact.
                    let start = (64 * w * 4) as usize;
                    let end = (96 * w * 4) as usize;
                    top_border_snapshot = disp[start..end].to_vec();
                } else if v > 12 {
                    // Across frames 13..=28, top border UI strip y=64..96 MUST remain
                    // 100% frozen untouched (video cropped to 16x16 quadrants even after scroll!).
                    let start = (64 * w * 4) as usize;
                    let end = (96 * w * 4) as usize;
                    assert_eq!(
                        &disp[start..end],
                        &top_border_snapshot[..],
                        "{label}: top video-border UI strip mutated on video frame {v}"
                    );
                }
                last_disp = disp;
                last_src = f;
            }

            // Assert 100% of static tiles strictly outside the video converged to Lossless
            // and match ground-truth pixels bit-for-bit (ZERO stray static tiles stuck lossy!).
            let mut stray_lossy = Vec::new();
            for ty in 0..rows {
                for tx in 0..cols {
                    if !is_strictly_outside_video(tx, ty) {
                        continue;
                    }
                    let tidx = ty * cols + tx;
                    if enc.tiles[tidx].is_lossy() {
                        stray_lossy.push((tx, ty, enc.tiles[tidx].fidelity));
                    }
                    let x0 = (tx as u32) * TILE_SIZE;
                    let y0 = (ty as u32) * TILE_SIZE;
                    for py in 0..TILE_SIZE {
                        let off = (((y0 + py) * w + x0) * 4) as usize;
                        assert_eq!(
                        &last_disp[off..off + (TILE_SIZE as usize * 4)],
                        &last_src[off..off + (TILE_SIZE as usize * 4)],
                        "{label}: stray static tile ({tx},{ty}) row {py} not bit-exact lossless"
                    );
                    }
                }
            }
            assert!(
                stray_lossy.is_empty(),
                "{label}: stray static tiles outside video remained lossy: {stray_lossy:?}"
            );

            // Phase 3a: Single-frame static card update at (0, 5) outside video must stay Lossless!
            enc.advance_test_clock(Duration::from_millis(16));
            let f_card = make_page(108, 29, 1, 0);
            let p_card = encode_step(&mut enc, &f_card, 48);
            let _ = dec.decode_with_damage(w, h, &p_card.payload).unwrap();
            assert!(
                !enc.tiles[5 * cols].is_lossy(),
                "{label}: single-frame static card update outside video was caught as lossy"
            );

            // Phase 3b: Isolated 1-tile animated UI widget at (18, 5) outside video must NEVER
            // drop into Half-Res or Quarter-Res (2D video-cluster gating).
            for sp in 1..=5u32 {
                enc.advance_test_clock(Duration::from_millis(16));
                let f_sp = make_page(108, 29 + sp, 1, sp);
                let p_sp = encode_step(&mut enc, &f_sp, 48);
                let _ = dec.decode_with_damage(w, h, &p_sp.payload).unwrap();
                let fid = enc.tiles[5 * cols + 18].fidelity;
                assert!(
                !matches!(fid, TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }),
                "{label}: isolated 1-tile UI widget outside video dropped to scaled DCT: {fid:?}"
            );
            }
        };

    // 1. Run full mixed-content lifecycle on CPU path
    run_scenario(
        "CPU",
        Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
        true,
    );

    // 2. Run full mixed-content lifecycle on VRAM GPU path
    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("mixed_content_vram_tex"),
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
        run_scenario(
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
            false,
        );
    }
}

#[test]
fn mixed_content_ambient_glow_outside_video_stays_lossless_and_preserves_16x16_crop() {
    let w = 1280u32;
    let h = 768u32;
    let cols = (w / TILE_SIZE) as usize;
    let rows = (h / TILE_SIZE) as usize;

    // Simulates a browser video player with YouTube-style Ambient Mode glow extending
    // 1-2 full tiles outside the <video> rect (shifting background pixels by +/-1..2 RGB
    // every frame) with crisp text/UI sitting on top of the glow.
    let make_ambient_frame = |phase: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        let glow = (phase % 3) as u8; // +/-1..2 subtle ambient glow tick every frame
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                if (204..1012).contains(&x) && (108..564).contains(&y) {
                    let fx = (x as f64 + phase as f64 * 17.0) / 30.0;
                    let fy = (y as f64 + phase as f64 * 13.0) / 27.0;
                    fb[o] = (128.0 + 90.0 * (fx + fy).sin()).clamp(8.0, 248.0) as u8;
                    fb[o + 1] = (120.0 + 85.0 * fy.cos()).clamp(8.0, 248.0) as u8;
                    fb[o + 2] = (130.0 + 95.0 * fx.sin()).clamp(8.0, 248.0) as u8;
                    fb[o + 3] = 255;
                } else {
                    let in_halo = (64..1152).contains(&x) && (0..640).contains(&y);
                    let is_text = ((y % 20) == 6 || (y % 20) == 12) && ((x % 9) < 5);
                    if is_text {
                        fb[o..o + 4].copy_from_slice(&[230, 230, 236, 255]);
                    } else if in_halo {
                        // Subtle +/-1..2 ambient glow on a smooth radial gradient
                        let grad = ((x / 16 + y / 16) & 15) as u8;
                        fb[o] = 24 + grad + glow;
                        fb[o + 1] = 22 + (grad / 2) + (glow / 2);
                        fb[o + 2] = 28 + grad + glow;
                        fb[o + 3] = 255;
                    } else {
                        fb[o..o + 4].copy_from_slice(&[26, 26, 30, 255]);
                    }
                }
            }
        }
        fb
    };

    let is_strictly_outside_video =
        |tx: usize, ty: usize| -> bool { !(3..16).contains(&tx) || !(1..9).contains(&ty) };

    let run_ambient = |label: &str,
                       mut encode_step: Box<
        dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket,
    >| {
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let f0 = make_ambient_frame(0);
        let p0 = encode_step(&mut enc, &f0, 80);
        let _ = dec.decode_with_damage(w, h, &p0.payload).unwrap();

        for step in 1..=8u32 {
            let f = make_ambient_frame(step);
            let pkt = encode_step(&mut enc, &f, 45);
            let _ = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
        }

        // Every tile 1-2 tiles outside the video (even inside the animated Ambient Mode
        // glow halo!) must stay crisp lossless/TextRamp — NEVER video DCT!
        for ty in 0..rows {
            for tx in 0..cols {
                if !is_strictly_outside_video(tx, ty) {
                    continue;
                }
                let fid = enc.tiles[ty * cols + tx].fidelity;
                assert!(
                    matches!(fid, TileFidelity::Lossless | TileFidelity::TextRamp),
                    "{label}: ambient-glow tile ({tx},{ty}) outside video was caught as video DCT: {fid:?}"
                );
            }
        }

        // Border tile (tx=6, ty=1) above the video (y=64..96 is Ambient Mode UI, y=108..128 is video)
        // must stay FullDct (16x16 cropped) rather than dropping to HalfDct!
        let border_fid = enc.tiles[cols + 6].fidelity;
        assert!(
            !matches!(
                border_fid,
                TileFidelity::HalfDct { .. } | TileFidelity::QuarterDct { .. }
            ),
            "{label}: video border tile with ambient glow dropped to scaled DCT: {border_fid:?}"
        );
    };

    run_ambient(
        "CPU",
        Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
    );

    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("ambient_glow_vram_tex"),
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
        run_ambient(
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

#[test]
fn panning_blurred_interior_video_tile_is_not_dropped_by_ambient_filter() {
    let (w, h) = (1280u32, 768u32);
    let cols = (w / TILE_SIZE) as usize;

    // Active video covers cols 4..16, rows 2..10; interior tile (9, 5) changes subtly
    // (+/-3 per frame, below the strong-motion threshold of 6) like a blurred panning wall.
    let make_frame = |phase: u32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        let drift = (phase * 3) as u8;
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let tx = x / TILE_SIZE;
                let ty = y / TILE_SIZE;
                let in_video = (4..16).contains(&tx) && (2..10).contains(&ty);
                let in_blurred_tile = tx == 9 && ty == 5;
                let in_outside_glow = tx == 9 && ty == 1;
                if in_blurred_tile {
                    let base = 100u8.saturating_add(drift);
                    let grad = (((x % 64) / 16) as u8) + (((y % 64) / 16) as u8);
                    fb[o..o + 4].copy_from_slice(&[base + grad, base + grad, base + grad, 255]);
                } else if in_outside_glow {
                    let glow = ((phase % 2) * 3) as u8;
                    let grad = (((x % 64) / 16) as u8) + (((y % 64) / 16) as u8);
                    fb[o..o + 4].copy_from_slice(&[
                        100 + glow + grad,
                        100 + glow + grad,
                        100 + glow + grad,
                        255,
                    ]);
                } else if in_video {
                    let fx = (x as f64 + phase as f64 * 17.0) / 28.0;
                    let fy = (y as f64 + phase as f64 * 13.0) / 25.0;
                    fb[o] = (128.0 + 90.0 * (fx + fy).sin()).clamp(8.0, 248.0) as u8;
                    fb[o + 1] = (120.0 + 85.0 * fy.cos()).clamp(8.0, 248.0) as u8;
                    fb[o + 2] = (130.0 + 95.0 * fx.sin()).clamp(8.0, 248.0) as u8;
                    fb[o + 3] = 255;
                } else {
                    fb[o..o + 4].copy_from_slice(&[24, 24, 28, 255]);
                }
            }
        }
        fb
    };

    let check_path = |label: &str,
                      mut encode_step: Box<
        dyn FnMut(&mut SmartTileEncoder, &[u8], u8) -> SmartTilePacket,
    >| {
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        let interior_off = (((5 * 64 + 32) * w + (9 * 64 + 32)) * 4) as usize;
        for step in 0..=4u32 {
            if step > 0 {
                enc.advance_test_clock(Duration::from_millis(16));
            }
            let f = make_frame(step);
            let pkt = encode_step(&mut enc, &f, 84);
            let decoded = dec.decode(w, h, &pkt.payload).unwrap();
            let got = decoded[interior_off];
            let want = f[interior_off];
            assert!(
                got.abs_diff(want) <= 2,
                "{label}: blurred interior video tile froze on step {step} (got {got}, want {want})"
            );
        }
        let outside_fid = enc.tiles[cols + 9].fidelity;
        assert!(
            matches!(outside_fid, TileFidelity::Lossless | TileFidelity::TextRamp),
            "{label}: external ambient-glow tile promoted to DCT: {outside_fid:?}"
        );
    };

    check_path(
        "CPU",
        Box::new(move |enc, bgra, q| enc.encode(w, h, bgra, q)),
    );

    #[cfg(feature = "gpu-encoder")]
    if let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("blurred_pan_vram_tex"),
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
        check_path(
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

#[test]
fn dirty_16x16_mask_includes_subtle_changes_without_freezing_subblocks() {
    let (w, h) = (64u32, 64u32);
    let prev = vec![100u8; (w * h * 4) as usize];
    let mut cur = prev.clone();
    // Quadrant (0, 0): strong change (+12)
    cur[0] = 112;
    // Quadrant (1, 0): subtle change (+2) that previously got dropped and frozen
    cur[16 * 4] = 102;
    // All other 14 quadrants stay bit-identical.
    let mask = compute_dirty_16x16_mask(&prev, &cur, w, 0, 0, 0, w, h);
    assert_eq!(mask, (1 << 0) | (1 << 1));
}
