//! Windows that change their size.

use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::SmartTileEncoder;

#[test]
fn lossy_resize_keyframes_shrink_bandwidth_and_refine_losslessly() {
    let make_textured_frame = |w: u32, h: u32, seed: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                // Smooth gradients + fine texture so lossless is large while DCT compresses well.
                let wave = (((x + seed) * 3) ^ ((y + seed) * 5)) & 0x3F;
                buf[i] = ((x * 255 / w.max(1)) as u8).wrapping_add(wave as u8);
                buf[i + 1] = ((y * 255 / h.max(1)) as u8).wrapping_add((wave / 2) as u8);
                buf[i + 2] = (((x + y) * 127 / (w + h).max(1)) as u8).wrapping_add(30);
                buf[i + 3] = 255;
            }
        }
        buf
    };

    // 1. Congested single resize (quality <= RESIZE_CONGESTED_QUALITY) immediately uses lossy DCT intra.
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let f0 = make_textured_frame(320, 240, 0);
    let p0 = enc.encode(320, 240, &f0, 80);
    assert!(p0.is_keyframe && !p0.used_lossy);
    assert_eq!(
        dec.decode(320, 240, &p0.payload).unwrap().as_slice(),
        f0.as_slice()
    );

    let f1 = make_textured_frame(384, 256, 7);
    let p_congested = enc.encode(384, 256, &f1, 48);
    assert!(p_congested.is_keyframe);
    assert!(
        p_congested.used_lossy,
        "congested resize should use lossy DCT intra"
    );
    let dec1 = dec.decode(384, 256, &p_congested.payload).unwrap().to_vec();
    assert_eq!(dec1.len(), f1.len());

    // Compare payload size against a fresh lossless keyframe of the same frame.
    let mut lossless_enc = SmartTileEncoder::new();
    let p_lossless = lossless_enc.encode(384, 256, &f1, 80);
    assert!(
        p_congested.payload.len() * 2 < p_lossless.payload.len(),
        "lossy resize keyframe ({} B) should be much smaller than lossless ({} B)",
        p_congested.payload.len(),
        p_lossless.payload.len()
    );

    // Idle lossless refresh must converge to bit-identical pixels.
    assert!(enc.has_pending_lossless_refresh());
    let mut latest = dec1;
    while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
        latest = dec.decode(384, 256, &rpkt.payload).unwrap().to_vec();
    }
    assert_eq!(
        latest, f1,
        "idle refresh after lossy resize must be bit-exact"
    );

    // 2. Rapid consecutive resizes even at high quality (80) switch to lossy DCT intra.
    let mut enc2 = SmartTileEncoder::new();
    let mut dec2 = SmartTileDecoder::new();
    let a = make_textured_frame(256, 192, 1);
    let b = make_textured_frame(320, 240, 2);
    let c = make_textured_frame(384, 288, 3);
    let pa = enc2.encode(256, 192, &a, 80);
    let pb = enc2.encode(320, 240, &b, 80);
    let pc = enc2.encode(384, 288, &c, 80);
    assert!(!pa.used_lossy);
    assert!(
        !pb.used_lossy,
        "first resize at high quality stays lossless"
    );
    assert!(
        pc.is_keyframe && pc.used_lossy,
        "rapid second resize becomes lossy"
    );
    let _ = dec2.decode(256, 192, &pa.payload).unwrap();
    let _ = dec2.decode(320, 240, &pb.payload).unwrap();
    let mut latest2 = dec2.decode(384, 288, &pc.payload).unwrap().to_vec();
    while let Some(rpkt) = enc2.encode_lossless_refresh(64, 512 * 1024) {
        latest2 = dec2.decode(384, 288, &rpkt.payload).unwrap().to_vec();
    }
    assert_eq!(latest2, c);
}

#[test]
fn resize_preserves_unchanged_2d_overlap_on_grow_and_shrink() {
    // Generate a deterministic textured canvas so cropping/expanding preserves exact top-left pixels.
    let sample_canvas = |w: u32, h: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                buf[i] = ((x * 7 + y * 3) & 0xFF) as u8;
                buf[i + 1] = (((x * 5) ^ (y * 11)) & 0xFF) as u8;
                buf[i + 2] = ((x + y * 13) & 0xFF) as u8;
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    // Initial 256x192 (4x3 = 12 tiles)
    let f0 = sample_canvas(256, 192);
    let p0 = enc.encode(256, 192, &f0, 80);
    assert_eq!(p0.dirty_tiles, 12);
    assert_eq!(
        dec.decode(256, 192, &p0.payload).unwrap().as_slice(),
        f0.as_slice()
    );

    // Grow to 320x256 (5x4 = 20 tiles): top-left 12 tiles are identical -> only 8 new tiles sent!
    let f1 = sample_canvas(320, 256);
    let p1 = enc.encode(320, 256, &f1, 80);
    assert!(p1.is_keyframe);
    assert_eq!(
        p1.dirty_tiles, 8,
        "unchanged top-left 4x3 tiles should be skipped on grow"
    );
    assert_eq!(
        dec.decode(320, 256, &p1.payload).unwrap().as_slice(),
        f1.as_slice()
    );

    // Shrink to 200x150 (non-64-aligned, 4x3 = 12 tiles): every remaining pixel is unchanged -> 0 dirty tiles!
    let f2 = sample_canvas(200, 150);
    let p2 = enc.encode(200, 150, &f2, 80);
    assert!(p2.is_keyframe);
    assert_eq!(
        p2.dirty_tiles, 0,
        "shrinking to an unchanged top-left crop should send 0 tiles"
    );
    assert_eq!(
        dec.decode(200, 150, &p2.payload).unwrap().as_slice(),
        f2.as_slice()
    );

    // Grow back from non-64-aligned 200x150 to 270x200 (5x4 = 20 tiles) at congested Q=45:
    // top-left 3x2 = 6 full tiles inside (0..200, 0..150) are unchanged and skipped,
    // while newly exposed + partial edge tiles are lossy DCT intra and refine bit-identically.
    let f3 = sample_canvas(270, 200);
    let p3 = enc.encode(270, 200, &f3, 45);
    assert!(p3.is_keyframe && p3.used_lossy);
    assert_eq!(
        p3.dirty_tiles, 14,
        "only newly exposed and partial edge tiles (20 - 6 = 14) should be sent"
    );
    let mut latest = dec.decode(270, 200, &p3.payload).unwrap().to_vec();
    while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
        latest = dec.decode(270, 200, &rpkt.payload).unwrap().to_vec();
    }
    assert_eq!(
        latest, f3,
        "idle refresh after overlap-preserving lossy resize must be bit-exact"
    );
}

#[test]
fn explicit_resizing_hint_makes_first_resize_lossy_even_at_high_quality() {
    let make_frame = |w: u32, h: u32, seed: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                buf[i] = ((x * 3 + seed) & 0xFF) as u8;
                buf[i + 1] = ((y * 5 + seed) & 0xFF) as u8;
                buf[i + 2] = (((x ^ y) + seed) & 0xFF) as u8;
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();
    let f0 = make_frame(256, 192, 0);
    let p0 = enc.encode(256, 192, &f0, 80);
    assert!(!p0.used_lossy);
    let _ = dec.decode(256, 192, &p0.payload).unwrap();

    enc.set_resizing(true);
    let f1 = make_frame(320, 256, 17);
    let p1 = enc.encode(320, 256, &f1, 80);
    assert!(p1.is_keyframe);
    assert!(
        p1.used_lossy,
        "first resize while resizing=true should immediately use lossy DCT intra"
    );
    let mut latest = dec.decode(320, 256, &p1.payload).unwrap().to_vec();
    enc.set_resizing(false);
    while let Some(rpkt) = enc.encode_lossless_refresh(64, 512 * 1024) {
        latest = dec.decode(320, 256, &rpkt.payload).unwrap().to_vec();
    }
    assert_eq!(latest, f1);
}
