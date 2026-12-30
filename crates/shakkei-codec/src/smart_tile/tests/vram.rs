//! Frames that stay in video memory.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::pool;
use crate::smart_tile::compression::decompress_lz4_bounded;
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::refresh::{
    DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES, SETTLED_REFINE_DELAY,
};
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::encode::SmartTileEncoder;
use crate::smart_tile::format::{FLAG_FRAME_MV, TILE_SIZE};
use crate::smart_tile::tests::h264::uploaded;
use crate::smart_tile::{gpu, vram, FORCE_SCALAR};

#[test]
fn vram_scroll_at_changing_speed_stays_in_lockstep_and_predicts_steady_moves() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping scroll prediction test: no wgpu adapter available");
        return;
    };
    let (w, h) = (1270u32, 950u32);
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("test_scroll_prediction_tex"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let frame = vram::GpuTextureFrame {
        engine: Arc::clone(&engine),
        texture: tex.clone(),
        view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
        crop_x: 0,
        crop_y: 0,
        width: w,
        height: h,
        rb_swizzle: false,
        memory: vram::FrameMemory::Private,
        hold: None,
    };
    // Text and a photo-like column under a fixed header; the header's tiles never change.
    let make_frame = |offset: u32| -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let wy = y + offset;
                let cell = (wy / 20).wrapping_mul(7919) ^ (x / 10).wrapping_mul(104_729);
                let ink = !cell.is_multiple_of(5)
                    && (3..17).contains(&(wy % 20))
                    && (cell >> ((x % 10 / 2) + (wy % 20 / 4))) & 1 == 1;
                let px = if y < 128 {
                    [90, (x / 5) as u8, 40, 255]
                } else if (900..1100).contains(&x) {
                    let n = (x.wrapping_mul(2_654_435_761) ^ wy.wrapping_mul(40_503)) >> 29;
                    [(wy / 3 + n) as u8, (x / 2 + n) as u8, 120, 255]
                } else if ink {
                    [30, 30, 30, 255]
                } else {
                    [250, 250, 250, 255]
                };
                buf.extend_from_slice(&px);
            }
        }
        buf
    };

    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    // Steady, then a pixel faster, slowing down, standing still, and back up.
    let mut steps = vec![0i32, 0];
    steps.extend([12; 8]);
    steps.extend([13; 5]);
    steps.extend([11, 9, 6, 3, 1, 0, 0, -7, -7, -7, -40, -40, -40]);
    // More than half the picture at once, straight after a repeated move.
    steps.extend([90, 90, 90, 560, 560, -90]);
    let mut offset = 200i32;
    let mut wrong_moves = 0;
    for (i, step) in steps.iter().enumerate() {
        offset += step;
        let src = make_frame(offset as u32);
        engine.queue().write_texture(
            tex.as_image_copy(),
            &src,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode_gpu_texture(&frame, 90).unwrap();
        let shown = dec.decode(w, h, &pkt.payload).unwrap();
        let reference = enc.vram_state.as_ref().unwrap().download_ref_bgra();
        assert!(reference.unwrap() == shown, "client drifted at frame {i}");
        // Flags, quality and copy rects precede the vector.
        let packet = decompress_lz4_bounded(&pkt.payload, 1 << 24).unwrap();
        if packet[1] & FLAG_FRAME_MV != 0 {
            let mv = |at: usize| i16::from_le_bytes([packet[at], packet[at + 1]]) as i32;
            wrong_moves += i32::from((mv(4), mv(6)) != (0, -step));
        } else {
            wrong_moves += i32::from(step.abs() > 1);
        }
    }
    assert_eq!(wrong_moves, 0);
    let predicted = enc.vram_state.as_ref().unwrap().predicted_scrolls;
    eprintln!("{predicted} of {} scrolls predicted", steps.len());
    // 7 + 4 + 2 + 2 + 2 + 1 frames repeat the move before them.
    assert_eq!(predicted, 18);
    enc.advance_test_clock(Duration::from_millis(300));
    let mut shown = Vec::new();
    while let Some(pkt) = enc.encode_lossless_refresh(64, 1 << 20) {
        shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
    }
    assert!(shown == make_frame(offset as u32), "not lossless when idle");
}

#[test]
fn vram_rows_packed_in_parallel_match_serial_packing_byte_for_byte() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping parallel packing test: no wgpu adapter available");
        return;
    };
    if pool::codec_pool_threads() < 2 {
        eprintln!("Skipping parallel packing test: single-threaded codec pool");
        return;
    }
    // Partial tiles at the right and bottom edges.
    let (w, h) = (1910u32, 1070u32);
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("test_parallel_pack_tex"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let frame = vram::GpuTextureFrame {
        engine: Arc::clone(&engine),
        texture: tex.clone(),
        view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
        crop_x: 0,
        crop_y: 0,
        width: w,
        height: h,
        rb_swizzle: false,
        memory: vram::FrameMemory::Private,
        hold: None,
    };
    // Per tile: solid, few colors, antialiased text, noise, or a gradient. The left half of
    // most tiles never changes, as between two pages of text.
    let make_page = |page: u32| -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let (tx, ty) = (x / 64, y / 64);
                let pick = (tx * 31 + ty * 17 + page * 7).wrapping_mul(2_654_435_761) >> 16;
                let variant = (pick >> 4) % 40;
                let (u, v) = (x % 64, y % 64);
                let noise = (u * 73 + v * 151 + variant * 911).wrapping_mul(2_654_435_761);
                let px = match pick % 8 {
                    1..=6 if (tx + ty) % 4 != 0 && u < 32 => [250, 250, 250, 255],
                    0 => [variant as u8, 40, 90, 255],
                    1 | 2 => {
                        let on = (noise >> 20) & 3;
                        [on as u8 * 60, 20 + variant as u8, on as u8 * 30, 255]
                    }
                    3..=5 => {
                        let ink = ((noise >> 18) % 24) as u8;
                        let stroke = v % 16 < 11 && (u / 3) % 3 == 0;
                        let grey = if stroke { 255 - ink * 10 } else { 255 };
                        [grey, grey, grey, 255]
                    }
                    6 => [
                        (noise >> 8) as u8,
                        (noise >> 16) as u8,
                        (noise >> 24) as u8,
                        255,
                    ],
                    _ => [(u * 3) as u8, (v * 3) as u8, variant as u8 * 5, 255],
                };
                buf.extend_from_slice(&px);
            }
        }
        buf
    };

    let (mut serial, mut parallel) = (SmartTileEncoder::new(), SmartTileEncoder::new());
    serial.enable_test_clock();
    parallel.enable_test_clock();
    serial.force_serial_pack = true;
    let mut dec = SmartTileDecoder::new();
    let (mut in_parallel, mut partly_dirty) = (0, 0);
    // Slow page switches (lossless), then a fast burst (lossy), at both quality extremes.
    // Then only the upper part keeps changing, and the rest settles meanwhile.
    let pages = [0u32, 1, 2, 1, 0, 3, 4, 5, 0, 1, 2, 3, 0, 2];
    let upper = (0..24).map(|i| 3 + i % 3);
    let mut settled_beside = 0;
    for (i, page) in pages.into_iter().chain(upper).enumerate() {
        let mut src = make_page(page);
        if i > pages.len() {
            let fixed = (w * 640 * 4) as usize;
            src[fixed..].copy_from_slice(&make_page(3)[fixed..]);
        }
        engine.queue().write_texture(
            tex.as_image_copy(),
            &src,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        let step = Duration::from_millis(if (7..11).contains(&i) || i > pages.len() {
            16
        } else {
            400
        });
        serial.advance_test_clock(step);
        parallel.advance_test_clock(step);
        let quality = if i % 3 == 2 { 60 } else { 85 };
        let a = serial.encode_gpu_texture(&frame, quality).unwrap();
        let b = parallel.encode_gpu_texture(&frame, quality).unwrap();
        assert!(!serial.packed_in_parallel);
        if parallel.packed_in_parallel {
            in_parallel += 1;
            settled_beside += parallel.last_stats.settled_tiles;
            partly_dirty += parallel.last_stats.partial_border_tiles;
        }
        assert!(
            serial.scratch_packet == parallel.scratch_packet,
            "tiles of frame {i} differ"
        );
        assert!(a.payload == b.payload, "packet {i} differs");
        assert_eq!(a.used_lossy, b.used_lossy);
        assert!(serial.tile_cache.slots_slab == parallel.tile_cache.slots_slab);
        assert_eq!(serial.tile_cache.next_slot, parallel.tile_cache.next_slot);
        let shown = dec.decode(w, h, &b.payload).unwrap();
        let reference = parallel.vram_state.as_ref().unwrap().download_ref_bgra();
        assert!(
            reference.unwrap() == shown,
            "client drifted after frame {i}"
        );
        // Settle now and then, so later passes start from every tile fidelity.
        if i % 4 == 1 && i < pages.len() {
            serial.advance_test_clock(Duration::from_millis(400));
            parallel.advance_test_clock(Duration::from_millis(400));
            loop {
                let a = serial.encode_lossless_refresh(64, 1 << 20);
                let b = parallel.encode_lossless_refresh(64, 1 << 20);
                assert_eq!(a.is_some(), b.is_some());
                let (Some(a), Some(b)) = (a, b) else { break };
                assert!(a.payload == b.payload, "refresh after frame {i} differs");
                dec.decode(w, h, &b.payload).unwrap();
            }
        }
    }
    eprintln!(
        "{in_parallel} passes in parallel, {partly_dirty} partly dirty and {settled_beside} settled tiles"
    );
    assert!(settled_beside >= 20, "only {settled_beside} settled tiles");
    assert!(
        in_parallel >= 8,
        "only {in_parallel} passes ran in parallel"
    );
    assert!(
        // In the frames that scroll, the GPU takes them.
        partly_dirty >= 100,
        "only {partly_dirty} partly dirty tiles"
    );
}

#[test]
fn vram_static_ui_tile_beside_playing_video_settles_without_idle() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping VRAM settle test: no wgpu adapter available");
        return;
    };
    let (w, h) = (1920u32, 1080u32);
    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("test_vram_settle_tex"),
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
    let upload = |bgra: &[u8]| {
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
    };
    let frame = vram::GpuTextureFrame {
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

    let cols = w.div_ceil(TILE_SIZE) as usize;
    let ui_tidx = cols + 1;
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let mut step = |enc: &mut SmartTileEncoder, src: &[u8]| -> Vec<u8> {
        upload(src);
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode_gpu_texture(&frame, 50).unwrap();
        dec.decode(w, h, &pkt.payload).unwrap().to_vec()
    };

    for i in 0..3 {
        step(&mut enc, &make_frame(i, 0));
    }
    // 1. Single-frame UI update mid-playback stays immediately lossless on VRAM too.
    step(&mut enc, &make_frame(3, 1));
    assert!(enc.vram_resident);
    assert!(
        !enc.tiles[ui_tidx].is_lossy(),
        "single-frame static UI tile outside video must stay lossless (VRAM)"
    );
    // 2. A second consecutive change enters lossy mode and settles without idle.
    step(&mut enc, &make_frame(4, 2));
    assert!(enc.tiles[ui_tidx].is_lossy());
    let changed_at = enc.tiles[ui_tidx].last_change;
    for i in 5..8 {
        step(&mut enc, &make_frame(i, 2));
        assert_eq!(
            enc.tiles[ui_tidx].last_change, changed_at,
            "unchanged lossy UI tile was treated as dirty (VRAM)"
        );
    }
    enc.advance_test_clock(SETTLED_REFINE_DELAY + Duration::from_millis(20));
    let src = make_frame(8, 2);
    let out = step(&mut enc, &src);
    assert!(
        !enc.tiles[ui_tidx].is_lossy(),
        "UI tile should be refined (VRAM)"
    );
    for y in 64..128usize {
        let off = (y * w as usize + 64) * 4;
        assert_eq!(
            out[off..off + 256],
            src[off..off + 256],
            "UI row {y} not lossless"
        );
    }
    // Remaining lossy video converges bit-exactly via idle refresh.
    while let Some(pkt) =
        enc.encode_lossless_refresh(DEFAULT_REFRESH_CHUNK_TILES, DEFAULT_REFRESH_MAX_BYTES)
    {
        let _ = dec.decode(w, h, &pkt.payload).unwrap();
    }
    assert!(*dec.bgra == src, "VRAM stream must converge losslessly");
}

#[test]
fn vram_resident_gpu_texture_encoding_is_bit_exact_and_zero_cpu_buffer() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping VRAM texture test: no wgpu adapter available");
        return;
    };

    let (crop_x, crop_y) = (16u32, 12u32);
    let (w, h) = (1600u32, 1024u32);
    let (tex_w, tex_h) = (w + crop_x + 8, h + crop_y + 8);

    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("test_vram_win_tex"),
        size: wgpu::Extent3d {
            width: tex_w,
            height: tex_h,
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

    let upload_window_to_tex = |win_bgra: &[u8]| {
        let mut padded = vec![77u8; (tex_w * tex_h * 4) as usize];
        for y in 0..h as usize {
            let s = y * (w as usize) * 4;
            let d = ((crop_y as usize + y) * (tex_w as usize) + (crop_x as usize)) * 4;
            padded[d..d + (w as usize) * 4].copy_from_slice(&win_bgra[s..s + (w as usize) * 4]);
        }
        engine.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tex_w * 4),
                rows_per_image: Some(tex_h),
            },
            wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: 1,
            },
        );
    };

    let make_scene = |shift_x: i32, shift_y: i32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let idx = ((y as u32 * w + x as u32) * 4) as usize;
                // Top-left 128x128: solid UI header; bottom-right 64x64: translucent alpha badge
                if x < 128 && y < 128 {
                    fb[idx] = 40;
                    fb[idx + 1] = 44;
                    fb[idx + 2] = 52;
                    fb[idx + 3] = 255;
                } else if x >= (w as i32 - 64) && y >= (h as i32 - 64) {
                    let a = 180u8;
                    fb[idx] = (((x + shift_x) * 3) as u8).min(a);
                    fb[idx + 1] = (((y + shift_y) * 5) as u8).min(a);
                    fb[idx + 2] = 120u8.min(a);
                    fb[idx + 3] = a;
                } else {
                    let sx = (x + shift_x).rem_euclid(512);
                    let sy = (y + shift_y).rem_euclid(512);
                    fb[idx] = ((sx * 5 + sy * 3) & 0xFF) as u8;
                    fb[idx + 1] = (((sx * 7) ^ (sy * 11)) & 0xFF) as u8;
                    fb[idx + 2] = ((sx * 13 + sy * 17) & 0xFF) as u8;
                    fb[idx + 3] = 255;
                }
            }
        }
        fb
    };

    let gpu_frame = vram::GpuTextureFrame {
        engine: Arc::clone(&engine),
        texture: tex.clone(),
        view,
        crop_x,
        crop_y,
        width: w,
        height: h,
        rb_swizzle: false,
        memory: vram::FrameMemory::Private,
        hold: None,
    };

    let assert_frames_eq = |got: &[u8], exp: &[u8], label: &str| {
        assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
        if got != exp {
            for i in (0..got.len()).step_by(4) {
                if got[i..i + 4] != exp[i..i + 4] {
                    let px_idx = (i / 4) as u32;
                    let x = px_idx % w;
                    let y = px_idx / w;
                    panic!(
                        "{label}: first pixel mismatch at ({x}, {y}) tile=({}, {}): got={:?} exp={:?}",
                        x / 64,
                        y / 64,
                        &got[i..i + 4],
                        &exp[i..i + 4]
                    );
                }
            }
        }
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // 1. Keyframe (solid + lossless + alpha)
    let f0 = make_scene(0, 0);
    upload_window_to_tex(&f0);
    let pkt0 = enc.encode_gpu_texture(&gpu_frame, 75).unwrap();
    assert!(pkt0.is_keyframe);
    assert_eq!(
        enc.ref_bgra.capacity(),
        0,
        "CPU ref_bgra must stay unallocated"
    );
    assert_eq!(
        enc.source_bgra.capacity(),
        0,
        "CPU source_bgra must stay unallocated"
    );
    let dec0 = dec.decode(w, h, &pkt0.payload).unwrap().to_vec();
    assert_frames_eq(&dec0, &f0, "Keyframe");

    // 2. Small 1-tile cursor blink update
    let mut f_cursor = f0.clone();
    for py in 16..32 {
        for px in 16..24 {
            let idx = ((py * w + px) * 4) as usize;
            f_cursor[idx..idx + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    upload_window_to_tex(&f_cursor);
    let pkt_cur = enc.encode_gpu_texture(&gpu_frame, 75).unwrap();
    assert_eq!(pkt_cur.dirty_tiles, 1);
    let dec_cur = dec.decode(w, h, &pkt_cur.payload).unwrap().to_vec();
    assert_frames_eq(&dec_cur, &f_cursor, "Single-tile UI update");

    // 3. Vertical scroll (+32 px) -> exercises GPU scroll detector + MV_SKIP
    let mut f_scroll = f_cursor.clone();
    let stride = (w * 4) as usize;
    for y in (160..(h as usize - 96)).rev() {
        let src = (y - 32) * stride + 128 * 4;
        let dst = y * stride + 128 * 4;
        let len = (w as usize - 256) * 4;
        f_scroll.copy_within(src..src + len, dst);
    }
    upload_window_to_tex(&f_scroll);
    let pkt_scr = enc.encode_gpu_texture(&gpu_frame, 75).unwrap();
    assert!(
        pkt_scr.had_copy_rect,
        "Expected GPU scroll summary to detect vertical scroll"
    );
    let dec_scr = dec.decode(w, h, &pkt_scr.payload).unwrap().to_vec();
    let vram_ref_scr = enc
        .vram_state
        .as_ref()
        .unwrap()
        .download_ref_bgra()
        .unwrap();
    assert_frames_eq(
        &dec_scr,
        &vram_ref_scr,
        "Zero drift after GPU scroll encode",
    );

    // 4. Full-res (Q=75), Half-res (Q=50), and Quarter-res (Q=26) motion frames + 1/2-pel local MV!
    let mut last_src = f_scroll;
    for &(step, q) in &[(1, 75u8), (2, 75u8), (3, 50u8), (4, 26u8), (5, 78u8)] {
        last_src = make_scene(step * 5, step * 3);
        upload_window_to_tex(&last_src);
        let pkt = enc.encode_gpu_texture(&gpu_frame, q).unwrap();
        assert!(pkt.used_lossy);
        assert_eq!(enc.ref_bgra.capacity(), 0);
        assert_eq!(enc.source_bgra.capacity(), 0);
        let dec_frame = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
        let vram_ref = enc
            .vram_state
            .as_ref()
            .unwrap()
            .download_ref_bgra()
            .unwrap();
        assert_frames_eq(
            &dec_frame,
            &vram_ref,
            &format!("VRAM vs Decoder step={step} Q={q}"),
        );
    }

    // 5. Progressive idle lossless refresh directly from VRAM -> 100% bit-identical to `last_src`!
    assert!(enc.has_pending_lossless_refresh());
    let mut chunks = 0usize;
    let mut latest_dec = Vec::new();
    while let Some(ref_pkt) = enc.encode_lossless_refresh(48, 256 * 1024) {
        latest_dec = dec.decode(w, h, &ref_pkt.payload).unwrap();
        chunks += 1;
        assert!(chunks <= 64);
    }
    assert!(!enc.has_pending_lossless_refresh());
    assert_eq!(enc.ref_bgra.capacity(), 0);
    assert_eq!(enc.source_bgra.capacity(), 0);
    let vram_final = enc
        .vram_state
        .as_ref()
        .unwrap()
        .download_ref_bgra()
        .unwrap();
    assert_frames_eq(
        &latest_dec,
        &last_src,
        "Final idle lossless refresh (decoder)",
    );
    assert_frames_eq(
        &vram_final,
        &last_src,
        "Final idle lossless refresh (VRAM ref)",
    );
}

#[cfg(unix)]
#[test]
fn partial_tile_half_and_quarter_res_zero_drift_across_cpu_and_all_gpus() {
    use std::os::unix::fs::MetadataExt;

    // Non-multiple-of-64 HiDPI dimensions: right edge has `tw = 30`, bottom edge has `th = 32`
    // (matching `2560x1440` where `1440 % 64 == 32`).
    let (w, h) = (1630u32, 1056u32);
    let make_frame = |step: i32| -> Vec<u8> {
        let mut fb = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let idx = ((y as u32 * w + x as u32) * 4) as usize;
                let sx = (x + step * 7).rem_euclid(512);
                let sy = (y + step * 5).rem_euclid(512);
                fb[idx] = ((sx * 9 + sy * 5) & 0xFF) as u8;
                fb[idx + 1] = (((sx * 11) ^ (sy * 13)) & 0xFF) as u8;
                fb[idx + 2] = ((sx * 17 + sy * 19 + step * 23) & 0xFF) as u8;
                fb[idx + 3] = 255;
            }
        }
        fb
    };

    // 1. Verify CPU encoder vs scalar/SIMD decoder has zero drift and exact lossless refresh.
    {
        let mut enc = SmartTileEncoder::new();
        let mut dec_simd = SmartTileDecoder::new();
        let mut dec_scalar = SmartTileDecoder::new();
        let mut last = Vec::new();
        for &(step, q) in &[(0, 78u8), (1, 78), (2, 50), (3, 24), (4, 50)] {
            last = make_frame(step);
            let pkt = enc.encode(w, h, &last, q);
            let d_simd = dec_simd.decode(w, h, &pkt.payload).unwrap();
            FORCE_SCALAR.set(true);
            let d_scalar = dec_scalar.decode(w, h, &pkt.payload).unwrap();
            FORCE_SCALAR.set(false);
            assert_eq!(
                d_simd.as_slice(),
                d_scalar.as_slice(),
                "CPU SIMD vs scalar decode mismatch at step={step} Q={q}"
            );
            assert_eq!(
                d_simd.as_slice(),
                enc.ref_bgra.as_slice(),
                "CPU encoder ref vs decoder mismatch at step={step} Q={q}"
            );
        }
        let mut final_dec = Vec::new();
        while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
            final_dec = dec_simd.decode(w, h, &rpkt.payload).unwrap().to_vec();
        }
        assert_eq!(
            final_dec, last,
            "CPU partial-tile stream failed to converge losslessly"
        );
    }

    // 2. Verify every available hardware DRM render node (both discrete and integrated GPUs,
    // e.g. AMD wave64 and Intel SIMD16/32) maintains zero VRAM reference drift across
    // Full-Res (`Q=78`), Half-Res (`Q=50`), and Quarter-Res (`Q=24`).
    let mut engines: Vec<(String, Arc<gpu::SmartTileGpuEngine>)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/dev/dri") {
        let mut paths: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("renderD"))
            })
            .collect();
        paths.sort();
        for path in paths {
            if let Ok(meta) = std::fs::metadata(&path) {
                if let Some(eng) = gpu::engine_for_drm_dev(meta.rdev()) {
                    engines.push((path.display().to_string(), eng));
                }
            }
        }
    }
    if engines.is_empty() {
        if let Some(eng) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) {
            engines.push(("fallback".into(), eng));
        }
    }

    for (label, engine) in engines {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_partial_vram"),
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
        let gpu_frame = vram::GpuTextureFrame {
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

        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let mut last = Vec::new();
        for &(step, q) in &[(0, 78u8), (1, 78), (2, 50), (3, 24), (4, 50)] {
            last = make_frame(step);
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &last,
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
            let pkt = enc.encode_gpu_texture(&gpu_frame, q).unwrap();
            let dec_bgra = dec.decode(w, h, &pkt.payload).unwrap();
            let vram_ref = enc
                .vram_state
                .as_ref()
                .unwrap()
                .download_ref_bgra()
                .unwrap();
            if dec_bgra.as_slice() != vram_ref.as_slice() {
                for i in (0..last.len()).step_by(4) {
                    if dec_bgra[i..i + 4] != vram_ref[i..i + 4] {
                        let px = (i / 4) as u32;
                        panic!(
                            "VRAM drift on {label} at step={step} Q={q} pixel ({}, {}): dec={:?} vram_ref={:?}",
                            px % w,
                            px / w,
                            &dec_bgra[i..i + 4],
                            &vram_ref[i..i + 4]
                        );
                    }
                }
            }
        }

        let mut latest_dec = Vec::new();
        while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
            latest_dec = dec.decode(w, h, &rpkt.payload).unwrap().to_vec();
        }
        assert_eq!(
            latest_dec, last,
            "VRAM idle lossless refresh failed to converge bit-identically on {label}"
        );
    }
}

/// Motion along the top and left edges of a large window only: what is decoded there widens its
/// damage beyond the frame, and must still be found in the copy of the frame before.
#[test]
fn vram_motion_at_the_top_left_edges_stays_in_lockstep() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping edge motion test: no wgpu adapter available");
        return;
    };
    let (w, h) = (3840u32, 2160u32);
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("test_edge_motion_tex"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let frame = vram::GpuTextureFrame {
        engine: Arc::clone(&engine),
        texture: tex.clone(),
        view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
        crop_x: 0,
        crop_y: 0,
        width: w,
        height: h,
        rb_swizzle: false,
        memory: vram::FrameMemory::Private,
        hold: None,
    };
    // Columns that move by different steps, so that the tiles look into the frame before.
    let make_frame = |step: u32| -> Vec<u8> {
        let mut px = vec![200u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..if y < TILE_SIZE { w } else { TILE_SIZE } {
                let at = ((y * w + x) * 4) as usize;
                let speed = 1 + (x + y) / 96 % 4;
                let (fx, fy) = ((x + speed * step) as f32, (y + 2 * step) as f32);
                let v = 128.0 + (fx * 0.18).sin() * 50.0 + (fy * 0.14).cos() * 50.0;
                let v = v as u8;
                px[at..at + 4].copy_from_slice(&[v, 255 - v, v / 2, 255]);
            }
        }
        px
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    let mut dec = SmartTileDecoder::new();
    let mut widened = 0;
    for step in 0..16 {
        engine.queue().write_texture(
            tex.as_image_copy(),
            &make_frame(step),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode_gpu_texture(&frame, 80).unwrap();
        let (_, damage) = dec.decode_with_damage(w, h, &pkt.payload).unwrap();
        let reference = enc.vram_state.as_ref().unwrap().download_ref_bgra();
        assert!(
            reference.unwrap() == *dec.bgra,
            "client drifted at step {step}"
        );
        assert!(
            damage.iter().all(|r| r.0 >= 0 && r.1 >= 0),
            "damage outside the frame at step {step}: {damage:?}"
        );
        widened += u32::from(damage.contains(&(0, 0, 68, 68)));
    }
    assert!(widened >= 5, "only {widened} frames widened their damage");
}

#[test]
fn interior_video_tiles_with_partial_subblocks_stay_on_gpu_batch() {
    let Some(engine) = gpu::global_gpu_engine_arc() else {
        return;
    };
    let w = 640u32;
    let h = 448u32;
    let cols = (w / TILE_SIZE) as usize;
    let rows = (h / TILE_SIZE) as usize;
    let total_tiles = cols * rows;
    let make_frame = |phase: u32, freeze_tl_quad: bool| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let ly = y % TILE_SIZE;
                let lx = x % TILE_SIZE;
                let eff_phase = if freeze_tl_quad && lx < 16 && ly < 16 {
                    phase.saturating_sub(1)
                } else {
                    phase
                };
                let off = ((y * w + x) * 4) as usize;
                buf[off] = ((x * 3 + eff_phase * 29 + y) % 256) as u8;
                buf[off + 1] = ((y * 5 + eff_phase * 17) % 256) as u8;
                buf[off + 2] = (((x ^ y) * 7 + eff_phase * 23) % 256) as u8;
                buf[off + 3] = 255;
            }
        }
        buf
    };
    let upload = |bgra: &[u8]| -> vram::GpuTextureFrame {
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("partial_subblock_test"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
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
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        vram::GpuTextureFrame {
            engine: engine.clone(),
            texture: tex,
            view,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: None,
        }
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let t0 = Instant::now();
    for i in 0..5u32 {
        enc.test_clock = Some(t0 + Duration::from_millis(i as u64 * 16));
        let freeze_tl = i == 4;
        let px = make_frame(i + 1, freeze_tl);
        let gf = upload(&px);
        let pkt = enc.encode_gpu_texture(&gf, 50).unwrap();
        let _ = dec.decode(w, h, &pkt.payload).unwrap();
    }
    let st = enc.last_frame_stats();
    assert_eq!(
        st.partial_border_tiles, 0,
        "interior video tiles with one unchanged 16x16 quadrant must stay on GPU batch: {st:?}"
    );
    assert_eq!(st.extract_tiles, 0, "no CPU tile extract expected: {st:?}");
    assert_eq!(
        st.gpu_tiles, total_tiles,
        "all tiles should use GPU batch: {st:?}"
    );
}

#[test]
fn rotating_video_does_not_trigger_false_scroll_mv_on_vram() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        return;
    };
    let w = 640u32;
    let h = 512u32;
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let make_frame = |step: u32| -> Vec<u8> {
        let angle = step as f32 * 0.035;
        let (sin_a, cos_a) = angle.sin_cos();
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let dy = y as f32 - cy;
            for x in 0..w {
                let dx = x as f32 - cx;
                // Smooth rolling horizon gradient + high-frequency rotated scene detail.
                let rx = dx * cos_a - dy * sin_a;
                let ry = dx * sin_a + dy * cos_a;
                let sky = (128.0 - ry * 0.42).clamp(16.0, 236.0);
                let stripe = ((rx * 0.14).sin() * (ry * 0.14).cos() * 48.0).round();
                let ridge = (((rx * 0.025).sin() * 60.0 + 40.0) - ry).clamp(-40.0, 40.0);
                let luma = (sky + stripe + ridge).clamp(0.0, 255.0);
                let i = ((y * w + x) * 4) as usize;
                buf[i] = (luma * 1.05).clamp(0.0, 255.0) as u8;
                buf[i + 1] = luma as u8;
                buf[i + 2] = (luma * 0.92).clamp(0.0, 255.0) as u8;
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("rotating_video_vram_tex"),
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
    let upload = |bgra: &[u8]| {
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
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let t0 = Instant::now();
    for step in 0..8u32 {
        enc.test_clock = Some(t0 + Duration::from_millis(step as u64 * 16));
        let px = make_frame(step);
        upload(&px);
        let pkt = enc.encode_gpu_texture(&gf, 50).unwrap();
        let _ = dec.decode(w, h, &pkt.payload).unwrap();
        if step > 0 {
            assert!(
                !pkt.had_copy_rect,
                "rotating video step {step} must not emit false global scroll MV (copy_rect=true)"
            );
        }
    }
}

#[test]
fn panning_high_contrast_photo_at_q95_avoids_stale_near_skip_squares_on_vram() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        return;
    };
    let w = 640u32;
    let h = 512u32;
    // Thin bright green vertical blades over pure black shifted by a constant pan (5, 3)/frame.
    // Previously, `near_skip` matched non-SCC lossy tiles whose 8x8 mean error cancelled out
    // and froze stale Q64 pixels at Q95 (`mae=5..6, max_G=76`).
    let make_frame = |step: u32| -> Vec<u8> {
        let dx = step * 5;
        let dy = step * 3;
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let sy = (y + dy) % h;
            for x in 0..w {
                let sx = (x + dx) % w;
                let i = ((y * w + x) * 4) as usize;
                buf[i + 3] = 255;
                if (120..520).contains(&sx) && (96..416).contains(&sy) {
                    let wave = ((sx as f32 * 0.45 + sy as f32 * 0.08).sin()).max(0.0);
                    let blade = wave.powi(3);
                    let g = (blade * 240.0) as u8;
                    let r = (blade * blade * 165.0) as u8;
                    let b = (blade * 48.0) as u8;
                    buf[i] = b;
                    buf[i + 1] = g;
                    buf[i + 2] = r;
                }
            }
        }
        buf
    };

    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("near_skip_q95_tex"),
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
    let upload = |bgra: &[u8]| {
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
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let t0 = Instant::now();
    let mut last_src = Vec::new();
    let mut last_out = Vec::new();
    for step in 0..8u32 {
        enc.test_clock = Some(t0 + Duration::from_millis(step as u64 * 16));
        let frame = make_frame(step);
        upload(&frame);
        let pkt = enc.encode_gpu_texture(&gf, 95).unwrap();
        last_out = dec.decode(w, h, &pkt.payload).unwrap();
        last_src = frame;
    }
    let cols = (w / TILE_SIZE) as usize;
    let mut worst_tile_mae = 0.0f64;
    let mut max_g_err = 0i32;
    for ty in 0..(h / TILE_SIZE) {
        for tx in 0..(w / TILE_SIZE) {
            let fid = enc.tiles[ty as usize * cols + tx as usize].fidelity;
            if (3..7).contains(&tx) && (3..5).contains(&ty) {
                assert!(
                    fid != TileFidelity::TextRamp,
                    "Q95 panning non-SCC interior tile ({tx},{ty}) must not use near MV-skip"
                );
            }
            let mut sum = 0u64;
            for py in 0..TILE_SIZE {
                for px in 0..TILE_SIZE {
                    let i = (((ty * TILE_SIZE + py) * w) + tx * TILE_SIZE + px) as usize * 4;
                    for c in 0..3 {
                        let d = (last_out[i + c] as i32 - last_src[i + c] as i32).abs();
                        sum += d as u64;
                        if c == 1 {
                            max_g_err = max_g_err.max(d);
                        }
                    }
                }
            }
            let mae = sum as f64 / (TILE_SIZE as f64 * TILE_SIZE as f64 * 3.0);
            worst_tile_mae = worst_tile_mae.max(mae);
        }
    }
    assert!(
        worst_tile_mae <= 6.0 && max_g_err <= 36,
        "Q95 panning high-contrast tiles retained excessive error: worst_tile_mae={worst_tile_mae:.2}, max_g_err={max_g_err}"
    );
}

#[test]
fn vram_scc_tile_in_half_res_video_cluster_does_not_overflow_qblocks() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        return;
    };
    // Full-screen Half-Res (Q50, scale=2) video with embedded crisp two-tone UI tiles
    // (matching `SCAN_FLAG_SCC` inside `in_video_cluster` with `frame_mv == None`).
    // Previously `q_word_offset` used raw `is_scc` while `total_q_words` used gated
    // `CMD_FLAG_SCC`, panicking with index-out-of-bounds in `encode_gpu_texture`.
    let w = 640u32;
    let h = 512u32;
    let make_frame = |step: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let tx = x / TILE_SIZE;
                let ty = y / TILE_SIZE;
                let i = ((y * w + x) * 4) as usize;
                let is_scc_tile = (2..6).contains(&tx) && (2..5).contains(&ty);
                if is_scc_tile {
                    // Crisp 2-color bars moving each frame so it stays SCC + dirty every frame.
                    let shift = (step * 7) as i32;
                    let on = ((x as i32 + shift) / 4 + (y as i32 / 8)) & 1 == 0;
                    let c = if on { 240u8 } else { 20u8 };
                    buf[i] = c;
                    buf[i + 1] = c;
                    buf[i + 2] = c;
                } else {
                    let px = x.wrapping_add(step * 9) as f32;
                    let py = y.wrapping_add(step * 5) as f32;
                    buf[i] = ((px * 0.17 + py * 0.11).sin() * 120.0 + 128.0) as u8;
                    buf[i + 1] = ((px * 0.13 - py * 0.19).cos() * 120.0 + 128.0) as u8;
                    buf[i + 2] = ((px * 0.09 + py * 0.23).sin() * 120.0 + 128.0) as u8;
                }
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("scc_half_res_qblocks_tex"),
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
    let upload = |bgra: &[u8]| {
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
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let t0 = Instant::now();
    for step in 0..6u32 {
        enc.test_clock = Some(t0 + Duration::from_millis(step as u64 * 16));
        upload(&make_frame(step));
        let pkt = enc.encode_gpu_texture(&gf, 50).unwrap();
        let _ = dec.decode(w, h, &pkt.payload).unwrap();
    }
}

/// A photo's reference is lossy and never matches the frame, but where the frame only moved,
/// the reference may too: a scroll must not code the whole photo again and again.
#[test]
fn a_scrolled_photo_is_coded_once() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        return;
    };
    let (w, h) = (1024u32, 768u32);
    let noise = |x: u32, y: u32| {
        let n =
            (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263)).wrapping_mul(1_274_126_177);
        ((n >> 24) & 31) as f32
    };
    let make_frame = |step: u32| -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let py = y + step * 28;
                // A faint change of the photo itself, late in the scroll.
                let faint = step >= 9 && (300..400).contains(&x) && (520..600).contains(&py);
                let base = if faint { 98.0 } else { 90.0 };
                let (fx, fy) = (x as f32, py as f32);
                let v =
                    |a: f32, b: f32| ((fx * a + fy * b).sin() * 60.0 + base + noise(x, py)) as u8;
                // Something that stays where it is.
                if x >= 900 && y < 40 {
                    buf.extend_from_slice(&[30, (step * 20) as u8, 200, 255]);
                } else {
                    buf.extend_from_slice(&[
                        v(0.011, 0.017),
                        v(0.013, -0.009),
                        v(-0.007, 0.021),
                        255,
                    ]);
                }
            }
        }
        buf
    };
    let texture = |bgra: &[u8], held: bool| {
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let texture = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("scrolled_photo_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        engine.queue().write_texture(
            texture.as_image_copy(),
            bgra,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: held.then(|| Arc::new(()) as _),
        }
    };
    let mean = |img: &[u8], (x0, y0, x1, y1): (u32, u32, u32, u32)| {
        let mut sum = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += u64::from(img[((y * w + x) * 4 + 1) as usize]);
            }
        }
        sum as f64 / f64::from((x1 - x0) * (y1 - y0))
    };
    let run = |held: bool| {
        let mut enc = SmartTileEncoder::new();
        let mut dec = SmartTileDecoder::new();
        let t0 = Instant::now();
        let mut bytes = 0;
        let mut shown = Vec::new();
        for step in 0..14u32 {
            enc.test_clock = Some(t0 + Duration::from_millis(u64::from(step) * 16));
            let bgra = make_frame(step);
            let pkt = enc.encode_gpu_texture(&texture(&bgra, held), 90).unwrap();
            shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
            if step < 5 {
                continue;
            }
            assert!(pkt.had_copy_rect, "step {step}: no scroll found");
            bytes += pkt.payload.len();
            let error: u64 = shown
                .iter()
                .zip(&bgra)
                .map(|(a, b)| u64::from(a.abs_diff(*b)))
                .sum();
            let error = error as f64 / f64::from(w * h * 3);
            assert!(error < 8.0, "step {step}: off by {error:.2}");
            let faint = (300, 520 - step * 28, 400, 600 - step * 28);
            let off = (mean(&shown, faint) - mean(&bgra, faint)).abs();
            assert!(off < 1.0, "step {step}: missed a faint change by {off:.2}");
        }
        // The scroll goes on after a pause too short to make more than a few tiles exact.
        for i in 0..3u64 {
            enc.test_clock = Some(t0 + Duration::from_millis(400 + i * 5));
            let pkt = enc.encode_lossless_refresh(4, 8 << 20).unwrap();
            dec.decode(w, h, &pkt.payload).unwrap();
        }
        enc.test_clock = Some(t0 + Duration::from_millis(420));
        let pkt = enc
            .encode_gpu_texture(&texture(&make_frame(14), held), 90)
            .unwrap();
        assert!(pkt.had_copy_rect, "no scroll found after a pause");
        dec.decode(w, h, &pkt.payload).unwrap();
        let resumed = pkt.payload.len();
        // A longer pause makes everything exact.
        for i in 0..400u64 {
            enc.test_clock = Some(t0 + Duration::from_millis(2_000 + i * 50));
            let Some(pkt) = enc.encode_lossless_refresh(4096, 8 << 20) else {
                break;
            };
            shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
        }
        assert!(shown == make_frame(14), "not exact after a pause");
        assert!(!enc.vram_state.as_ref().unwrap().holds_a_frame());
        (bytes, resumed)
    };
    let (coded_again, coded_once) = (run(false), run(true));
    for (once, again) in [(coded_once.0, coded_again.0), (coded_once.1, coded_again.1)] {
        assert!(once * 3 < again * 2, "{once} bytes instead of {again}");
    }
}

/// Any change of a window, with the rectangles an app would name, looks the same to the client
/// whether the encoder scans only those or everything: the packets are the same bytes. Some frames
/// are skipped, and the next one then has their damage too.
#[test]
fn vram_scan_of_the_damage_finds_all_that_a_full_scan_does() {
    type Rects = Vec<(u32, u32, u32, u32)>;

    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping damage scan test: no wgpu adapter available");
        return;
    };
    let texture = |bgra: &[u8], (w, h): (u32, u32)| {
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let texture = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("damaged_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        engine.queue().write_texture(
            texture.as_image_copy(),
            bgra,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: Some(Arc::new(()) as _),
        }
    };
    let run = |seed: u64, h264: bool| {
        let mut state = seed;
        let mut rng = move |below: u32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32 % below
        };
        let mut size = (1100u32, 830u32);
        let mut page = vec![250u8; (size.0 * size.1 * 4) as usize];
        let [mut by_damage, mut by_scan] = [(); 2].map(|()| {
            let mut enc = SmartTileEncoder::new();
            enc.set_h264(h264);
            enc.test_clock = Some(Instant::now());
            enc
        });
        by_scan.test_clock = by_damage.test_clock;
        let mut dec = SmartTileDecoder::new();
        let mut skipped: Rects = Vec::new();
        let (mut num_small, mut num_scrolls) = (0, 0);
        // What goes on, and for how many frames more.
        let (mut scene, mut rest) = (0, 0);
        let mut caret = (0, 0);
        for step in 0..160 {
            if rest == 0 {
                (scene, rest) = (rng(8), 1 + rng(9));
                caret = (rng(size.0 - 40), rng(size.1 - 40));
            }
            rest -= 1;
            let (w, h) = size;
            let row = |x: u32, y: u32| ((y * w + x) * 4) as usize;
            let mut damage: Rects = Vec::new();
            match scene {
                // Typing, or a caret that blinks.
                0..=2 => {
                    let (x, y) = (caret.0.min(w - 12), caret.1);
                    let ink = [0, 120, 250][rng(3) as usize];
                    for y in y..y + 16 {
                        page[row(x, y)..row(x + 2 + y % 7, y)].fill(ink);
                    }
                    caret.0 = x + 9 * u32::from(scene > 0);
                    damage.push((x, y, 12, 16));
                }
                // Several places at once, some with alpha, some with more damage than change.
                3 => {
                    for _ in 0..1 + rng(4) {
                        let (rw, rh) = (1 + rng(300), 1 + rng(200));
                        let (x, y) = (rng(w - rw), rng(h - rh));
                        let (value, noise) = (rng(256) as u8, 1 + rng(60));
                        for py in y..y + rh / 2 {
                            for px in page[row(x, py)..row(x + rw, py)].as_chunks_mut::<4>().0 {
                                *px = [value; 4];
                                px[1] = value.saturating_sub(rng(noise) as u8);
                            }
                        }
                        damage.push((x, y, rw, rh));
                    }
                }
                // Text scrolls in a part of the window.
                4 | 5 => {
                    let (y0, by) = (64 + rng(2), 12);
                    for y in y0..h - by {
                        page.copy_within(row(100, y + by)..row(w - 50, y + by), row(100, y));
                    }
                    for y in h - by..h {
                        for x in (100..w - 50).step_by(4) {
                            let ink = [20, 250][(rng(3) / 2) as usize];
                            page[row(x, y)..row(x + 2, y)].fill(ink);
                        }
                    }
                    damage.push((100, y0, w - 150, h - y0));
                }
                // Another page.
                6 => {
                    rest = 0;
                    let cell = 3 + rng(20);
                    for (i, px) in page.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let (x, y) = (i as u32 % w, i as u32 / w);
                        let v = (x / cell).wrapping_mul(7919) ^ (y / cell).wrapping_mul(104_729);
                        *px = [v as u8, (v >> 3) as u8, (x / 5) as u8, 255];
                    }
                    damage.push((0, 0, i32::MAX as u32, i32::MAX as u32));
                }
                // Nothing at all, or another size.
                _ => {
                    if rest == 0 && rng(2) == 0 {
                        size = (900 + rng(300), 700 + rng(200));
                        page = vec![rng(256) as u8; (size.0 * size.1 * 4) as usize];
                        skipped.clear();
                    }
                }
            }
            if rng(5) == 0 {
                skipped.append(&mut damage);
                continue;
            }
            damage.append(&mut skipped);

            let pause = [16, 16, 16, 60, 400][rng(5) as usize];
            by_damage.advance_test_clock(Duration::from_millis(pause));
            by_scan.test_clock = by_damage.test_clock;
            let frame = texture(&page, size);
            let quality = [90, 90, 60, 25][rng(4) as usize];
            let pkt = by_damage
                .encode_gpu_texture_with_damage(&frame, quality, Some(&damage))
                .unwrap();
            let full = by_scan.encode_gpu_texture(&frame, quality).unwrap();
            let case = format!("seed {seed}, h264 {h264}, step {step}, scene {scene}");
            assert!(pkt.payload == full.payload, "other packet: {case}");
            num_small += u32::from(!pkt.is_keyframe && pkt.dirty_tiles < 12);
            num_scrolls += u32::from(pkt.had_copy_rect);
            let mut shown = dec.decode(size.0, size.1, &pkt.payload).unwrap().to_vec();
            if rng(4) != 0 {
                continue;
            }
            let max_tiles = [3, 4096][rng(2) as usize];
            for _ in 0..[2, 4096][rng(2) as usize] {
                let pkt = by_damage.encode_lossless_refresh(max_tiles, 1 << 20);
                let full = by_scan.encode_lossless_refresh(max_tiles, 1 << 20);
                let payload = pkt.map(|p| p.payload);
                assert!(
                    payload == full.map(|p| p.payload),
                    "other refresh after {case}"
                );
                let Some(payload) = payload else {
                    assert!(shown == page, "not exact after {case}");
                    break;
                };
                shown = dec.decode(size.0, size.1, &payload).unwrap().to_vec();
            }
        }
        assert!(num_small > 25, "only {num_small} small changes");
        assert!(num_scrolls > 3, "only {num_scrolls} scrolls");
    };
    for seed in 1..=2 {
        run(seed, false);
        run(seed, true);
    }
}

/// Lines of small grey letters on white, below a header that stays.
fn text_page((w, h): (u32, u32), offset: u32) -> Vec<u8> {
    const HEADER: u32 = 80;
    let shade = |x: u32, y: u32| {
        let (line, row) = (y / 28, y % 28);
        let (letter, column) = (x / 10, x % 10);
        if !(5..18).contains(&row) || column > 7 {
            return 255;
        }
        let n = (letter.wrapping_mul(374_761_393) ^ line.wrapping_mul(668_265_263))
            .wrapping_mul(1_274_126_177);
        let stroke = (column / 2 + (row - 5) / 3 * 4) % 20;
        let soft = if column % 2 == 0 { 0 } else { 96 };
        if n >> (stroke + 4) & 3 == 3 {
            32 + soft
        } else {
            255
        }
    };
    let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
    pixels
        .flat_map(|(x, y)| {
            let v = if y < HEADER {
                64 + (y / 8) as u8
            } else {
                shade(x, y - HEADER + offset)
            };
            [v, v, v, 255]
        })
        .collect()
}

/// On a slow link the quality is low. What a scroll brings in at the edge is then moved on as it
/// is, frame after frame: the noise around its letters would travel with them.
#[test]
fn text_that_scrolls_in_brings_no_noise_along() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        return;
    };
    let size @ (w, h) = (1024u32, 760u32);
    for down in [true, false] {
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        let mut dec = SmartTileDecoder::new();
        let (mut src, mut shown, mut bytes) = (Vec::new(), Vec::new(), Vec::new());
        for step in 0..24 {
            src = text_page(size, if down { step * 7 } else { 1000 - step * 7 });
            enc.advance_test_clock(Duration::from_millis(16));
            let frame = uploaded(&engine, size, &src);
            let pkt = enc.encode_gpu_texture(&frame, 45).unwrap();
            assert_eq!(pkt.had_copy_rect, step > 0, "step {step}");
            bytes.push(pkt.payload.len());
            shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
        }
        // The first step below the header is not exact: only then is it known what moves.
        let came_in = if down { h - 23 * 7..h } else { 80..80 + 22 * 7 };
        let rows = (came_in.start * w * 4) as usize..(came_in.end * w * 4) as usize;
        let off = shown[rows.clone()].iter().zip(&src[rows]);
        let worst = off.map(|(a, b)| a.abs_diff(*b)).max();
        eprintln!("down {down}: off by up to {worst:?}, bytes {bytes:?}");
        assert!(worst <= Some(8), "noise came along: off by {worst:?}");
    }
}
