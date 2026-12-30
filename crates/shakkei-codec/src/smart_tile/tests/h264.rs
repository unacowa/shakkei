//! Large changes sent as H.264 pictures.

use std::sync::Arc;
use std::time::Duration;

use crate::h264;
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::picture::PendingPicture;
use crate::smart_tile::encode::SmartTileEncoder;
use crate::smart_tile::format::{H264_MAGIC, TILE_SIZE};
use crate::smart_tile::{gpu, vram};

#[test]
fn vram_h264_pictures_stay_in_lockstep_and_converge_losslessly() {
    check_h264_lockstep(false, false, false);
}

/// The same with pictures encoded in the background, sometimes while the next frame already is.
#[test]
fn vram_h264_pictures_in_the_background_stay_in_lockstep() {
    check_h264_lockstep(true, false, false);
}

/// The same on a network that gets slower and faster every other frame.
#[test]
fn vram_h264_pictures_stay_in_lockstep_while_the_network_changes() {
    check_h264_lockstep(false, true, false);
    check_h264_lockstep(true, true, false);
}

/// The same with both sides giving back what they can after every step.
#[test]
fn vram_h264_pictures_stay_in_lockstep_after_releasing_buffers() {
    check_h264_lockstep(false, false, true);
    check_h264_lockstep(true, false, true);
}

/// Two clients that must end up with the same: one that is done with a picture at once, and one
/// that still shows the last two.
#[derive(Default)]
struct Clients {
    quick: SmartTileDecoder,
    slow: SmartTileDecoder,
    shown: [Arc<Vec<u8>>; 2],
}

impl Clients {
    fn decode(&mut self, width: u32, height: u32, payload: &[u8]) -> anyhow::Result<Vec<u8>> {
        let picture = self.quick.decode(width, height, payload)?;
        let shown = self.slow.decode_with_damage(width, height, payload)?.0;
        assert!(*self.slow.bgra == picture, "a shown picture is in the way");
        self.shown.rotate_left(1);
        self.shown[1] = shown;
        Ok(picture)
    }

    fn release_spare_frames(&mut self) {
        self.quick.release_spare_frames();
        self.slow.release_spare_frames();
    }
}

fn check_h264_lockstep(background: bool, network_changes: bool, releases: bool) {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping H.264 test: no wgpu adapter available");
        return;
    };
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    enc.set_h264(true);
    enc.set_half_size(Some(250.0), Some(Duration::from_millis(200)));
    enc.set_background_pictures(background);
    // A packet whose picture was still being encoded when the next frame came, and its size.
    let mut late: Option<(PendingPicture, u32, u32)> = None;
    let mut in_background = 0;
    let mut dec = Clients::default();
    let (mut pictures, mut tile_packets, mut moves) = (0, 0, 0);
    // What to do after a step: width, height, page, scroll offset and cursor position.
    enum Then {
        Nothing,
        Check,
        Settle,
    }
    use Then::*;
    let steps = [
        // Partial tiles and a YUV stride wider than the window at the edges.
        (1910u32, 1070u32, 0u32, 0u32, 0u32, Check),
        (1910, 1070, 1, 0, 0, Check),
        (1910, 1070, 1, 0, 1, Check),
        // Pictures in a row, with the reference left behind.
        (1910, 1070, 2, 0, 0, Nothing),
        (1910, 1070, 3, 0, 0, Nothing),
        (1910, 1070, 3, 0, 2, Check),
        (1910, 1070, 4, 0, 0, Nothing),
        // A scroll and a small change straight after a picture.
        (1910, 1070, 4, 100, 0, Check),
        (1910, 1070, 5, 0, 0, Settle),
        (1910, 1070, 6, 0, 0, Nothing),
        // A resize keeps the overlap of both sizes.
        (1281, 963, 6, 0, 0, Check),
        (1281, 963, 7, 0, 0, Settle),
        (1281, 963, 8, 0, 0, Nothing),
        (1281, 963, 8, 0, 3, Settle),
        // Fast scrolls after pictures that the reference lacks, and a jump that shares nothing.
        (1910, 1070, 9, 0, 0, Check),
        (1910, 1070, 10, 0, 0, Nothing),
        (1910, 1070, 11, 0, 0, Nothing),
        (1910, 1070, 11, 300, 0, Check),
        (1910, 1070, 11, 800, 0, Check),
        (1910, 1070, 12, 0, 0, Check),
        (1910, 1070, 12, 450, 0, Settle),
        // From here on, scrolls that stay fast go into pictures of half the size, but not a
        // jump after a pause or the first moves.
        (1910, 1070, 12, 900, 0, Check),
        (1910, 1070, 12, 1350, 0, Nothing),
        (1910, 1070, 12, 1750, 0, Nothing),
        (1910, 1070, 12, 2150, 0, Check),
        (1910, 1070, 12, 2550, 0, Check),
        (1910, 1070, 12, 2950, 0, Nothing),
        // One short step in between changes nothing.
        (1910, 1070, 12, 3000, 0, Check),
        (1910, 1070, 12, 3400, 0, Nothing),
        (1910, 1070, 12, 3440, 0, Nothing),
        (1910, 1070, 12, 3460, 0, Nothing),
        // Slower, after a picture that the reference lacks.
        (1910, 1070, 12, 3470, 0, Check),
        (1910, 1070, 12, 3475, 0, Settle),
        // Odd sizes, and slower after a picture that the reference has.
        (1281, 963, 12, 3475, 0, Check),
        (1281, 963, 12, 3075, 0, Check),
        (1281, 963, 12, 2675, 0, Check),
        (1281, 963, 12, 2275, 0, Check),
        (1281, 963, 12, 1875, 0, Check),
        (1281, 963, 12, 1475, 0, Nothing),
        (1281, 963, 12, 1465, 0, Nothing),
        (1281, 963, 12, 1455, 0, Check),
        (1281, 963, 12, 1445, 4, Settle),
        // Another page after a pause is previewed in half the size, one right after it not.
        (1281, 963, 13, 0, 0, Check),
        (1281, 963, 14, 0, 0, Settle),
        (1281, 963, 15, 0, 0, Nothing),
        (1281, 963, 15, 10, 0, Settle),
        (1281, 963, 16, 0, 0, Settle),
    ];
    const HALF_SIZE_FROM: usize = 21;
    let mut half_size = Vec::new();
    let mut previews = Vec::new();
    for (i, (w, h, page, offset, cursor, then)) in steps.into_iter().enumerate() {
        // Text of varied colors, a gradient strip, and a margin that never changes.
        let mut src = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let wy = y + offset;
                let cell = ((wy / 20).wrapping_mul(7919)
                    ^ (x / 10).wrapping_mul(104_729)
                    ^ page.wrapping_mul(31_337))
                .wrapping_mul(2_654_435_761)
                    >> 12;
                let ink = (3..17).contains(&(wy % 20))
                    && (cell >> ((x % 10 / 2) + (wy % 20 / 4))) & 1 == 1;
                let at_cursor = cursor > 0 && x / 8 == 20 + cursor && y / 20 == 10;
                src.extend_from_slice(&if at_cursor {
                    [0, 0, 0, 255]
                } else if x >= w - 2 && page > 2 && !background {
                    // The translucent edge of a window.
                    [(wy / 9 + page) as u8, 40, 60, 128]
                } else if x < 130 {
                    [240, 240, 235, 255]
                } else if x > w - 200 {
                    [(wy / 4) as u8, (x / 2) as u8, (page * 40) as u8, 255]
                } else if ink {
                    [(cell >> 9) as u8, 30, (cell >> 14) as u8, 255]
                } else {
                    [250, 250, 250, 255]
                });
            }
        }
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_h264_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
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
        let frame = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            view: tex.create_view(&wgpu::TextureViewDescriptor::default()),
            texture: tex,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: None,
        };
        enc.set_slow_network(network_changes && i % 4 >= 2);
        let fast = i >= HALF_SIZE_FROM;
        enc.advance_test_clock(Duration::from_millis(if fast { 16 } else { 50 }));
        if i == HALF_SIZE_FROM {
            enc.pictures.half_size_min_pixels = 0;
        }
        let mut pkt = enc.encode_gpu_texture(&frame, 90).unwrap();
        if enc.pictures.in_fast_scroll {
            half_size.push(i);
        }
        if enc.detail_pending() {
            previews.push(i);
            assert!(late.is_none());
            dec.decode(w, h, &pkt.payload).unwrap();
            pkt = enc.encode_detail(&frame, 90).unwrap();
            assert!(!enc.detail_pending());
        }
        if let Some((picture, w, h)) = late.take() {
            let payload = picture.0.blocking_recv().unwrap().0;
            dec.decode(w, h, &payload).unwrap();
        }
        if let Some(picture) = enc.take_pending_picture() {
            assert!(background && pkt.payload.is_empty());
            in_background += 1;
            if matches!(then, Nothing) {
                late = Some((picture, w, h));
                pictures += 1;
                continue;
            }
            pkt.payload = picture.0.blocking_recv().unwrap().0;
        }
        let is_picture = pkt.payload.starts_with(&H264_MAGIC.to_le_bytes());
        if is_picture {
            pictures += 1;
        } else {
            tile_packets += 1;
        }
        moves += i32::from(pkt.had_copy_rect);
        let shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
        if is_picture {
            // Its colours are coarser than its brightness.
            let luma = |bgra: &[u8]| {
                let [b, g, r] = [0, 1, 2].map(|i| f64::from(bgra[i]));
                0.0722 * b + 0.7152 * g + 0.2126 * r
            };
            let pixels = shown.as_chunks::<4>().0.iter().zip(src.as_chunks::<4>().0);
            let squares = pixels.map(|(a, b)| (luma(a) - luma(b)).powi(2));
            let mse = squares.sum::<f64>() / f64::from(w * h);
            let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
            eprintln!("step {i}: {} bytes, {psnr:.1} dB", pkt.payload.len());
            let expected = if enc.pictures.in_fast_scroll {
                12.0
            } else {
                34.0
            };
            assert!(psnr > expected, "picture of step {i} is off: {psnr:.1} dB");
        }
        if releases {
            enc.release_change_buffers();
            dec.release_spare_frames();
        }
        if matches!(then, Nothing) {
            continue;
        }
        enc.flush_h264_reference();
        let reference = enc.vram_state.as_ref().unwrap().download_ref_bgra();
        assert!(reference.unwrap() == shown, "client drifted after step {i}");
        if matches!(then, Settle) {
            enc.advance_test_clock(Duration::from_millis(400));
            let mut settled = shown;
            while let Some(pkt) = enc.encode_lossless_refresh(64, 1 << 20) {
                settled = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
            }
            assert!(settled == src, "step {i} did not become lossless");
        }
    }
    eprintln!("{pictures} pictures, {tile_packets} tile packets");
    assert!(pictures >= 7, "only {pictures} pictures");
    assert!(
        in_background >= if background { 9 } else { 0 },
        "only {in_background} pictures in the background"
    );
    assert_eq!(half_size, [25, 26, 27, 28, 29, 30, 37, 38, 39, 40]);
    assert_eq!(previews, [42, 44, 46]);
    assert_eq!(moves, 15, "fast scrolls missed");
    assert!(tile_packets >= 5, "only {tile_packets} tile packets");
}

/// The server fails to bring its reference up to date with a picture: whatever comes next, a
/// change, a refinement or a resize, the client must end up with the right pixels.
#[test]
fn a_lost_reference_starts_the_window_over() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping lost reference test: no wgpu adapter available");
        return;
    };
    let make_frame = |w: u32, h: u32, page: u32, cursor: u32| -> (Vec<u8>, _) {
        let src: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let cell = (y / 20 + page * 77).wrapping_mul(7919) ^ (x / 10 * 104_729);
                let ink = y % 20 > 3 && (cell >> (x % 10 / 2 + y % 20 / 4)) & 1 == 1;
                let at_cursor = x / 8 == 30 + cursor && y / 20 == 20;
                let grey = if ink != at_cursor { 30 } else { 250 };
                [grey, grey, grey, 255]
            })
            .collect();
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let texture = engine.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_lost_reference_tex"),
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
            &src,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        let frame = vram::GpuTextureFrame {
            engine: Arc::clone(&engine),
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
            rb_swizzle: false,
            memory: vram::FrameMemory::Private,
            hold: None,
        };
        (src, frame)
    };
    let (w, h) = (1280u32, 960u32);
    let small_change = Some((w, h, 1u32, 1u32));
    let large_change = Some((w, h, 2, 0));
    let resize = Some((w - 100, h - 60, 1, 0));
    for (what, next) in [
        ("a small change", small_change),
        ("a large change", large_change),
        ("a resize", resize),
        ("nothing", None),
    ] {
        for fail_upload in [false, true] {
            let mut enc = SmartTileEncoder::new();
            enc.enable_test_clock();
            enc.set_h264(true);
            enc.set_half_size(None, None);
            let mut dec = SmartTileDecoder::new();
            let (_, frame) = make_frame(w, h, 0, 0);
            let first = enc.encode_gpu_texture(&frame, 80).unwrap();
            dec.decode(w, h, &first.payload).unwrap();
            enc.advance_test_clock(Duration::from_millis(500));
            let (mut src, frame) = make_frame(w, h, 1, 0);
            let picture = enc.encode_gpu_texture(&frame, 80).unwrap();
            assert!(picture.payload.starts_with(&H264_MAGIC.to_le_bytes()));
            dec.decode(w, h, &picture.payload).unwrap();
            if fail_upload {
                enc.vram_state.as_mut().unwrap().fail_upload = true;
            } else {
                // It has no reconstruction yet.
                enc.pictures.encoder = Some(h264::Encoder::new(w, h, false, true).unwrap());
            }
            enc.advance_test_clock(Duration::from_millis(16));
            let what = format!("{what} after a lost reference ({fail_upload})");
            // What the client shows is what the server predicts the next tiles from.
            let in_step = |enc: &SmartTileEncoder, shown: &[u8]| {
                let vram_state = enc.vram_state.as_ref();
                let reference = vram_state.map(|v| v.download_ref_bgra().unwrap());
                let reference = reference.as_ref().unwrap_or(&enc.ref_bgra);
                assert!(shown == reference, "the client drifted: {what}");
            };
            let mut size = (w, h);
            if let Some((w, h, page, cursor)) = next {
                let frame;
                (src, frame) = make_frame(w, h, page, cursor);
                size = (w, h);
                let packet = enc.encode_gpu_texture(&frame, 80).unwrap();
                dec.decode(w, h, &packet.payload).unwrap();
                enc.flush_h264_reference();
                if !enc.pictures.lost {
                    in_step(&enc, &dec.bgra);
                }
            }
            enc.advance_test_clock(Duration::from_millis(500));
            while let Some(packet) = enc.encode_lossless_refresh(64, 1 << 20) {
                dec.decode(size.0, size.1, &packet.payload).unwrap();
                in_step(&enc, &dec.bgra);
            }
            assert!(*dec.bgra == src, "{what} left wrong pixels");
            assert!(enc.pictures.enabled, "{what} gave up on pictures");
        }
    }
}

/// A packet holds one picture at most, however often a broken server repeats it.
#[test]
fn a_picture_inside_a_picture_is_refused() {
    const SIZE: u32 = 64;
    let mut dec = SmartTileDecoder::new();
    let page = vec![255u8; (SIZE * SIZE * 4) as usize];
    let keyframe = SmartTileEncoder::new().encode(SIZE, SIZE, &page, 80);
    dec.decode(SIZE, SIZE, &keyframe.payload).unwrap();

    let mut data = Vec::new();
    let grey = vec![128u8; (SIZE * SIZE * 3) as usize];
    h264::Encoder::new(SIZE, SIZE, false, true)
        .unwrap()
        .encode(&grey, SIZE as usize, 30, &mut data)
        .unwrap();
    let mut picture = H264_MAGIC.to_le_bytes().to_vec();
    picture.push(1);
    picture.extend_from_slice(&(data.len() as u32).to_le_bytes());
    picture.extend_from_slice(&data);
    dec.decode(SIZE, SIZE, &picture).unwrap();
    assert!(dec.decode(SIZE, SIZE, &picture.repeat(20_000)).is_err());
}

/// Fine detail everywhere, which half the size cannot show.
fn detailed_page((w, h): (u32, u32), offset: u32) -> Vec<u8> {
    let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y + offset)));
    pixels
        .flat_map(|(x, y)| {
            let n = ((x / 2).wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            let v = (y / 16 % 128) as u8 + (n >> 25) as u8;
            [v, v ^ 8, v / 2, 255]
        })
        .collect()
}

pub(super) fn uploaded(
    engine: &Arc<gpu::SmartTileGpuEngine>,
    (w, h): (u32, u32),
    bgra: &[u8],
) -> vram::GpuTextureFrame {
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let texture = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("scroll_tex"),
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
        engine: Arc::clone(engine),
        view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        texture,
        crop_x: 0,
        crop_y: 0,
        width: w,
        height: h,
        rb_swizzle: false,
        memory: vram::FrameMemory::Private,
        hold: Some(Arc::new(())),
    }
}

/// A fast scroll that stops: its last frame was blurred, and all of it must get sharp at once, not
/// a few tiles at a time.
#[test]
fn what_a_fast_scroll_blurred_gets_sharp_at_once_when_it_stops() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping H.264 test: no wgpu adapter available");
        return;
    };
    let (w, h) = (1920u32, 1280u32);
    // Also with an edge that has to keep its alpha.
    for alpha in [255, 128] {
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        enc.set_h264(true);
        enc.set_half_size(Some(250.0), None);
        enc.pictures.half_size_min_pixels = 0;
        let mut dec = SmartTileDecoder::new();
        let error = |shown: &[u8], src: &[u8]| {
            let off = shown.iter().zip(src).map(|(a, b)| a.abs_diff(*b) as u64);
            off.sum::<u64>() as f64 / f64::from(w * h * 3)
        };
        let (mut src, mut errors) = (Vec::new(), Vec::new());
        for step in 0..8 {
            src = detailed_page((w, h), step * 300);
            for px in src[..(w * 4 * 8) as usize].as_chunks_mut::<4>().0 {
                *px = [px[0] / 2, px[1] / 2, px[2] / 2, alpha];
            }
            enc.advance_test_clock(Duration::from_millis(16));
            let frame = uploaded(&engine, (w, h), &src);
            let pkt = enc.encode_gpu_texture(&frame, 90).unwrap();
            errors.push(error(&dec.decode(w, h, &pkt.payload).unwrap(), &src));
        }
        assert!(enc.pictures.in_fast_scroll);
        enc.advance_test_clock(Duration::from_millis(40));
        let pkt = enc.encode_lossless_refresh(384, 48 * 1024).unwrap();
        errors.push(error(&dec.decode(w, h, &pkt.payload).unwrap(), &src));
        eprintln!("off by {errors:.1?}");
        assert!(errors[7] > errors[3] * 2.0, "the scroll was not blurred");
        assert!(errors[8] < errors[3] * 1.3, "still blurred");
        enc.advance_test_clock(Duration::from_millis(400));
        let mut shown = Vec::new();
        while let Some(pkt) = enc.encode_lossless_refresh(4096, 8 << 20) {
            shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
        }
        assert!(shown == src, "not exact after a pause");
    }
}

/// A slow scroll after a fast one: more tiles are blurred than one frame can sharpen, and all of
/// them must get sharp while it goes on.
#[test]
fn what_a_fast_scroll_blurred_gets_sharp_during_a_slow_one() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping H.264 test: no wgpu adapter available");
        return;
    };
    let (w, h) = (1920u32, 1280u32);
    let mut enc = SmartTileEncoder::new();
    enc.enable_test_clock();
    enc.set_h264(true);
    enc.set_half_size(Some(250.0), None);
    enc.pictures.half_size_min_pixels = 0;
    let mut dec = SmartTileDecoder::new();
    let screen = |offset| detailed_page((w, h), offset);
    let texture = |bgra: &[u8]| uploaded(&engine, (w, h), bgra);
    let mut offset = 0;
    // How far off the picture is after each step, and the part that is replaced in one of them.
    let (mut errors, mut errors_in_part) = (Vec::new(), Vec::new());
    let part = |y: u32| (y * w + w / 2) as usize * 4..(y * w + w) as usize * 4;
    let (mut src, mut shown) = (Vec::new(), Vec::new());
    for step in 0..18 {
        offset += match step {
            0 => 0,
            1..8 => 300,
            _ => 4,
        };
        src = screen(offset);
        if step >= 10 {
            // Another page opens beside the one that scrolls.
            let other = screen(offset + 100_000);
            for y in h / 2..h {
                src[part(y)].copy_from_slice(&other[part(y)]);
            }
        }
        enc.advance_test_clock(Duration::from_millis(16));
        let pkt = enc.encode_gpu_texture(&texture(&src), 90).unwrap();
        shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
        assert_eq!(enc.pictures.in_fast_scroll, (4..10).contains(&step));
        let off = shown.iter().zip(&src).map(|(a, b)| a.abs_diff(*b) as u64);
        errors.push(off.sum::<u64>() as f64 / f64::from(w * h * 3));
        let off = (h / 2..h).flat_map(|y| shown[part(y)].iter().zip(&src[part(y)]));
        let off: u64 = off.map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
        errors_in_part.push(off as f64 / f64::from(w * h / 4 * 3));
    }
    eprintln!("off by {errors:.1?}, in the part {errors_in_part:.1?}");
    assert!(
        errors_in_part[10] < errors_in_part[9] * 1.1,
        "what was replaced shows the old page moved"
    );
    let (sharp, blurred, now) = (errors[3], errors[9], errors[17]);
    assert!(blurred > sharp * 2.0, "the fast scroll was not blurred");
    assert!(now < sharp * 1.1, "still blurred: off by {now:.1}");
    enc.advance_test_clock(Duration::from_millis(400));
    while let Some(pkt) = enc.encode_lossless_refresh(4096, 8 << 20) {
        shown = dec.decode(w, h, &pkt.payload).unwrap().to_vec();
    }
    assert!(shown == src, "not exact after a pause");
}

/// A slow scroll after a fast one: what comes in at the bottom shares tiles with what the fast one
/// left blurred. It must arrive whole, and the blur must not move on with it.
#[test]
fn a_slow_scroll_takes_no_blur_along_from_the_edge() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        eprintln!("Skipping H.264 test: no wgpu adapter available");
        return;
    };
    let size @ (w, h) = (1920u32, 1264u32);
    // Letters on black, some lines with few colours and some with many.
    let code = |offset: u32| -> Vec<u8> {
        let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y + offset)));
        let color = |(x, y): (u32, u32)| {
            let (line, row, letter, column) = (y / 21, y % 21, x / 9, x % 9);
            let n = letter.wrapping_mul(7919) ^ line.wrapping_mul(104_729);
            let is_ink = (60..700).contains(&x) && (4..16).contains(&row) && column < 7;
            if !is_ink || n >> ((column / 2 + row / 3 * 4) % 23) & 1 == 0 {
                [30, 30, 30, 255]
            } else if line.is_multiple_of(2) {
                [200, (n % 3 * 80) as u8, 220, 255]
            } else {
                [(x * 3) as u8, (y * 11) as u8, (n * 40) as u8, 255]
            }
        };
        pixels.flat_map(color).collect()
    };
    for step in [7, 40] {
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        enc.set_h264(true);
        enc.set_half_size(Some(250.0), None);
        enc.pictures.half_size_min_pixels = 0;
        let mut dec = SmartTileDecoder::new();
        let mut offset = 0;
        for i in 0..24 {
            offset += match i {
                0 => 0,
                1..8 => 300,
                _ => step,
            };
            let src = code(offset);
            enc.advance_test_clock(Duration::from_millis(16));
            let frame = uploaded(&engine, size, &src);
            let pkt = enc.encode_gpu_texture(&frame, 90).unwrap();
            let shown = dec.decode(w, h, &pkt.payload).unwrap();
            if i < 8 || enc.pictures.in_fast_scroll {
                assert!(i < 12, "still a fast scroll in frame {i}");
                continue;
            }
            let reference = enc.vram_state.as_ref().unwrap().download_ref_bgra();
            assert!(reference.unwrap() == shown, "client drifted at frame {i}");
            // The last row of tiles.
            let rows = (h / TILE_SIZE * TILE_SIZE * w * 4) as usize..;
            let off = shown[rows.clone()].iter().zip(&src[rows]);
            let worst = off.map(|(a, b)| a.abs_diff(*b)).max();
            assert!(worst <= Some(8), "step {step}, frame {i}: off by {worst:?}");
        }
    }
}
