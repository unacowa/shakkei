//! Packets that are damaged, or cut into parts.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
#[cfg(feature = "gpu-encoder")]
use std::time::{Duration, Instant};

#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::compression::{compress_packet_adaptive, decompress_lz4_bounded};
use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::encode::SmartTileEncoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::format::MODE_FLAG_SUBBLOCK_MASK;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::format::MODE_MV_SKIP;
use crate::smart_tile::format::{
    FLAG_FRAME_MV, FLAG_KEYFRAME, FLAG_PREV_REF, MAX_FRAME_DIM, MODE_DCT_INTER, MODE_DCT_INTRA,
    MODE_DCT_QUARTER_INTRA, MODE_DCT_SCC_INTRA, MODE_FLAG_ALPHA, MODE_FLAG_LOCAL_MV, MODE_FLAG_MV,
    MODE_FLAG_SPECTRAL_BASE, MODE_FLAG_SPECTRAL_HF, MODE_INTRABC, MODE_LOSSLESS_RAW,
    MODE_LOSSLESS_XOR, MODE_PALETTE, MODE_SOLID, MODE_TEXT_RAMP, PACKET_VERSION, PLANE_MODE_DENSE,
};
use crate::smart_tile::pixels::{apply_copy_rect, CopyRectOp};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, rans, vram};

#[test]
fn parallel_band_slicing_handles_non_divisible_tile_row_counts() {
    // 1008x310 has 16x5 = 80 tiles (>= 48 dirty tiles -> triggers 4-worker parallel path),
    // where 5 rows / 4 workers leaves the 4th band past the bottom of the framebuffer.
    let w = 1008u32;
    let h = 310u32;
    let mut enc = SmartTileEncoder::new();
    let mut dec = SmartTileDecoder::new();

    let frame = vec![123u8; (w * h * 4) as usize];
    let pkt = enc.encode(w, h, &frame, 80);
    assert!(pkt.is_keyframe);
    let decoded = dec.decode(w, h, &pkt.payload).unwrap();
    assert_eq!(decoded, frame);
}

#[test]
fn decoder_rejects_adversarial_packets_and_handles_tiny_dimensions() {
    let mut dec = SmartTileDecoder::new();

    // 1. Zero or huge dimensions rejected before allocation.
    assert!(dec.decode(0, 64, &[0, 0, 0, 0]).is_err());
    assert!(dec.decode(MAX_FRAME_DIM + 1, 64, &[0, 0, 0, 0]).is_err());
    assert!(dec.decode(16_384, 16_384, &[0, 0, 0, 0]).is_err());

    // 2. LZ4 decompression bomb (declared 4 GiB uncompressed size) rejected before allocation.
    let bomb = [0xFFu8, 0xFF, 0xFF, 0xFF, 0x00, 0x00];
    assert!(dec.decode(64, 64, &bomb).is_err());

    // 3. Uncapped num_tiles DoS rejected against grid maximum.
    let mut bad_tiles = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
    bad_tiles.extend_from_slice(&10_000u32.to_le_bytes()); // 64x64 has max 1 tile
    let bad_tiles_lz4 = lz4_flex::compress_prepend_size(&bad_tiles);
    assert!(dec.decode(64, 64, &bad_tiles_lz4).is_err());

    // 4. Conflicting MV + LOCAL_MV flags rejected.
    let mut bad_mv = vec![PACKET_VERSION, FLAG_FRAME_MV | FLAG_PREV_REF, 80, 0];
    bad_mv.extend_from_slice(&0i16.to_le_bytes());
    bad_mv.extend_from_slice(&0i16.to_le_bytes());
    bad_mv.extend_from_slice(&1u32.to_le_bytes());
    bad_mv.extend_from_slice(&0u16.to_le_bytes());
    bad_mv.extend_from_slice(&0u16.to_le_bytes());
    bad_mv.push(MODE_DCT_INTER | MODE_FLAG_MV | MODE_FLAG_LOCAL_MV);
    let bad_mv_lz4 = lz4_flex::compress_prepend_size(&bad_mv);
    assert!(dec.decode(64, 64, &bad_mv_lz4).is_err());

    // 5. Crafted huge dc_delta in DCT block cannot panic with i32 overflow.
    let mut overflow_dct = vec![PACKET_VERSION, FLAG_KEYFRAME, 20, 0];
    overflow_dct.extend_from_slice(&1u32.to_le_bytes());
    overflow_dct.extend_from_slice(&0u16.to_le_bytes());
    overflow_dct.extend_from_slice(&0u16.to_le_bytes());
    overflow_dct.push(MODE_DCT_QUARTER_INTRA);
    for &plane_blocks in &[4usize, 1, 1] {
        // 3 planes for quarter-res (4 Y + 1 Cb + 1 Cr): PLANE_MODE_DENSE + escaped i16::MAX DC + EOB
        overflow_dct.push(PLANE_MODE_DENSE);
        for _ in 0..plane_blocks {
            overflow_dct.push(0x80);
            overflow_dct.extend_from_slice(&i16::MAX.to_le_bytes());
            overflow_dct.push(0);
        }
    }
    let overflow_lz4 = lz4_flex::compress_prepend_size(&overflow_dct);
    assert!(dec.decode(64, 64, &overflow_lz4).is_ok());

    // 6. Tiny edge dimensions (1x1, 3x5) roundtrip cleanly without panics.
    for &(w, h) in &[(1u32, 1u32), (3, 5)] {
        let mut enc = SmartTileEncoder::new();
        let mut tiny_dec = SmartTileDecoder::new();
        let f0 = vec![77u8; (w * h * 4) as usize];
        let p0 = enc.encode(w, h, &f0, 75);
        assert_eq!(tiny_dec.decode(w, h, &p0.payload).unwrap(), f0);
    }

    // 7. Public apply_copy_rect safely ignores undersized slices.
    let mut small = vec![0u8; 16];
    apply_copy_rect(
        &mut small,
        64,
        64,
        CopyRectOp {
            dst_x: 0,
            dst_y: 8,
            w: 32,
            h: 32,
            src_x: 0,
            src_y: 0,
        },
    );
}

#[test]
fn scc_decoder_rejects_adversarial_palette_and_text_ramp_packets() {
    let wrap = |tile_body: &[u8]| -> Vec<u8> {
        let mut raw = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
        raw.extend_from_slice(&1u32.to_le_bytes()); // 1 tile
        raw.extend_from_slice(&0u16.to_le_bytes()); // tx = 0
        raw.extend_from_slice(&0u16.to_le_bytes()); // ty = 0
        raw.extend_from_slice(tile_body);
        lz4_flex::compress_prepend_size(&raw)
    };

    let mut dec = SmartTileDecoder::new();
    // 1. MODE_PALETTE with pal_len = 1 (hdr0 = 0x00)
    assert!(dec.decode(16, 16, &wrap(&[MODE_PALETTE, 0x00])).is_err());
    // 2. MODE_PALETTE with reserved bit 0x10 set
    assert!(dec.decode(16, 16, &wrap(&[MODE_PALETTE, 0x11])).is_err());
    // 3. MODE_PALETTE with idx_bits_code = 3
    assert!(dec.decode(16, 16, &wrap(&[MODE_PALETTE, 0xC5])).is_err());
    // 4. MODE_PALETTE referencing non-existent row_cache entry
    assert!(dec
        .decode(16, 16, &wrap(&[MODE_PALETTE, 0x21, 0x01, 0x00, 10, 20, 30]))
        .is_err());
    // 5. MODE_PALETTE 3-color (2-bit) with out-of-range pixel index 3 (0b11)
    let mut bad_idx = vec![MODE_PALETTE, (1 << 6) | 2, 0, 0, 0, 10, 10, 10, 20, 20, 20];
    bad_idx.resize(bad_idx.len() + 4 * 16, 0xFF);
    assert!(dec.decode(16, 16, &wrap(&bad_idx)).is_err());
    // 6. MODE_TEXT_RAMP with reserved bits in endpoint_hdr
    assert!(dec.decode(16, 16, &wrap(&[MODE_TEXT_RAMP, 0x04])).is_err());
    // 7. MODE_TEXT_RAMP with identical bg and fg endpoints
    let mut same_ep = vec![MODE_TEXT_RAMP, 0x00, 50, 60, 70, 50, 60, 70];
    same_ep.resize(same_ep.len() + 8 * 16, 0);
    assert!(dec.decode(16, 16, &wrap(&same_ep)).is_err());
    // 8. MODE_TEXT_RAMP with MODE_FLAG_ALPHA (disallowed)
    assert!(dec
        .decode(16, 16, &wrap(&[MODE_TEXT_RAMP | MODE_FLAG_ALPHA, 0x00]))
        .is_err());
}

#[test]
fn scc_decoder_rejects_adversarial_intrabc_packets() {
    let wrap_two_tiles =
        |tile0_body: &[u8], tile1_tx: u16, tile1_ty: u16, tile1_body: &[u8]| -> Vec<u8> {
            let mut raw = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0];
            raw.extend_from_slice(&2u32.to_le_bytes());
            raw.extend_from_slice(&0u16.to_le_bytes());
            raw.extend_from_slice(&0u16.to_le_bytes());
            raw.extend_from_slice(tile0_body);
            raw.extend_from_slice(&tile1_tx.to_le_bytes());
            raw.extend_from_slice(&tile1_ty.to_le_bytes());
            raw.extend_from_slice(tile1_body);
            lz4_flex::compress_prepend_size(&raw)
        };

    let mut dec = SmartTileDecoder::new();
    let solid0 = [MODE_SOLID, 10, 20, 30];

    // 1. Keyframe tile (0, 0) trying whole-tile copy from un-decoded future tile (64, 0)
    let future_whole = [MODE_INTRABC, 0, 64, 0, 0, 0];
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&future_whole, 1, 0, &solid0))
        .is_err());

    // 2. Whole-tile copy overlapping destination tile (64, 0) via sx = 32
    let overlap_whole = [MODE_INTRABC, 0, 32, 0, 0, 0];
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &overlap_whole))
        .is_err());

    // 3. Whole-tile copy out of frame bounds (sx = 80 on width = 128, tw = 64)
    let oob_whole = [MODE_INTRABC, 0, 80, 0, 0, 0];
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &oob_whole))
        .is_err());

    // 4. Sub-block IntraBC with zero bg_mask and zero copy_mask
    let mut zero_mask = vec![MODE_INTRABC, 1];
    zero_mask.extend_from_slice(&0u64.to_le_bytes());
    zero_mask.extend_from_slice(&0u64.to_le_bytes());
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &zero_mask))
        .is_err());

    // 4b. Sub-block IntraBC with overlapping bg_mask and copy_mask
    let mut overlap_masks = vec![MODE_INTRABC, 1];
    overlap_masks.extend_from_slice(&1u64.to_le_bytes());
    overlap_masks.extend_from_slice(&[10, 20, 30]);
    overlap_masks.extend_from_slice(&1u64.to_le_bytes());
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &overlap_masks))
        .is_err());

    // 5. Sub-block IntraBC on partial 16x16 edge tile setting bit 5 (>= 4 sub-blocks)
    let mut high_bit = vec![MODE_INTRABC, 1];
    high_bit.extend_from_slice(&0u64.to_le_bytes());
    high_bit.extend_from_slice(&(1u64 << 5).to_le_bytes());
    assert!(dec
        .decode(80, 16, &wrap_two_tiles(&solid0, 1, 0, &high_bit))
        .is_err());

    // 6. Sub-block IntraBC with non-causal intra-tile self-reference (sidx 0 copying from itself)
    let mut self_sub = vec![MODE_INTRABC, 1];
    self_sub.extend_from_slice(&0u64.to_le_bytes());
    self_sub.extend_from_slice(&1u64.to_le_bytes());
    self_sub.extend_from_slice(&64u16.to_le_bytes());
    self_sub.extend_from_slice(&0u16.to_le_bytes());
    self_sub.resize(self_sub.len() + 63 * 64 * 3, 0);
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &self_sub))
        .is_err());

    // 7. Unknown sub_hdr = 2
    assert!(dec
        .decode(128, 64, &wrap_two_tiles(&solid0, 1, 0, &[MODE_INTRABC, 2]))
        .is_err());
}

/// A tile of which only a part is new while the rest moves with the frame.
#[test]
fn a_partly_moved_tile_names_its_new_part() {
    // The frame moves by (0, dy), and a tile in the second column is partly green.
    let packet = |dy: i16, mode: u8, part: &[u8]| {
        let mut raw = vec![PACKET_VERSION, FLAG_FRAME_MV, 80, 0, 0, 0];
        raw.extend(dy.to_le_bytes());
        raw.extend([1, 0, 0, 0]);
        raw.extend([1, 0, 0, 0, mode]);
        raw.extend(part);
        raw.extend([0, 255, 0]);
        lz4_flex::compress_prepend_size(&raw)
    };
    let (w, h) = (128u32, 64u32);
    let tile: Vec<u8> = (0..64).flat_map(|y| [y, 0, 0, 255].repeat(64)).collect();
    let decode = |packet: &[u8]| {
        let mut dec = SmartTileDecoder::new();
        let mut first = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0, 2, 0, 0, 0];
        for tx in 0..2 {
            first.extend([tx, 0, 0, 0, MODE_LOSSLESS_RAW]);
            first.extend(&tile);
        }
        dec.decode(w, h, &lz4_flex::compress_prepend_size(&first))
            .unwrap();
        dec.decode(w, h, packet).map(|shown| shown.to_vec())
    };
    let moved = MODE_SOLID | MODE_FLAG_MV;
    let before = decode(&packet(0, moved, &[0, 0, 1, 1])).unwrap();
    let shown = decode(&packet(-10, moved, &[3, 54, 61, 10])).unwrap_err();
    // Left of the new part, the last ten rows came from outside.
    assert!(shown.to_string().contains("out of bounds"), "{shown}");
    let shown = decode(&packet(-10, moved, &[0, 54, 64, 10])).unwrap();
    let px = |frame: &[u8], x: u32, y: u32| {
        let at = ((y * w + x) * 4) as usize;
        [frame[at], frame[at + 1], frame[at + 2], frame[at + 3]]
    };
    for y in 0..h {
        for x in 0..w {
            let expected = match (x, y) {
                (64.., 54..) => [0, 255, 0, 255],
                (64.., _) => px(&before, x, y + 10),
                _ => px(&before, x, y),
            };
            assert_eq!(px(&shown, x, y), expected, "({x}, {y})");
        }
    }
    for part in [[0, 0, 0, 4], [0, 0, 4, 0], [60, 0, 5, 64], [0, 255, 64, 2]] {
        assert!(decode(&packet(0, moved, &part)).is_err(), "{part:?}");
    }
    let xor = MODE_LOSSLESS_XOR | MODE_FLAG_MV;
    assert!(decode(&packet(0, xor, &[0, 0, 1, 1])).is_err());
    assert!(decode(&packet(0, moved, &[])).is_err());
}

#[test]
fn spectral_progressive_decoder_rejects_malformed_packets() {
    let make_pkt = |mode: u8, body: &[u8]| -> Vec<u8> {
        let mut raw = vec![PACKET_VERSION, 0, 75, 0, 1, 0, 0, 0, 0, 0, 0, 0, mode];
        raw.extend_from_slice(body);
        lz4_flex::compress_prepend_size(&raw)
    };

    let mut dec = SmartTileDecoder::new();
    // Initialize 64x64 frame with a solid tile.
    let init = make_pkt(MODE_SOLID, &[10, 20, 30]);
    dec.decode(64, 64, &init).unwrap();

    // 1. Orphan MODE_FLAG_SPECTRAL_HF without prior base state.
    assert!(dec
        .decode(
            64,
            64,
            &make_pkt(MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_HF, &[0; 96])
        )
        .is_err());
    assert!(dec
        .decode(
            64,
            64,
            &make_pkt(MODE_DCT_SCC_INTRA | MODE_FLAG_SPECTRAL_HF, &[0; 96])
        )
        .is_err());

    // 2. Both SPECTRAL_BASE and SPECTRAL_HF set simultaneously.
    assert!(dec
        .decode(
            64,
            64,
            &make_pkt(
                MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE | MODE_FLAG_SPECTRAL_HF,
                &[0; 256]
            )
        )
        .is_err());

    // 3. Spectral flags combined with ALPHA or MV.
    assert!(dec
        .decode(
            64,
            64,
            &make_pkt(
                MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE | MODE_FLAG_ALPHA,
                &[0; 256]
            )
        )
        .is_err());
    assert!(dec
        .decode(
            64,
            64,
            &make_pkt(
                MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE | MODE_FLAG_MV,
                &[0; 256]
            )
        )
        .is_err());

    // 4. Valid non-SCC Spectral Base followed by mismatched SCC Spectral HF -> Err!
    let mut base_body = Vec::new();
    // 96 blocks (64 Y + 16 Cb + 16 Cr), each DC=0, EOB=0
    for _ in 0..96 {
        base_body.push(0);
        base_body.push(0);
    }
    dec.decode(
        64,
        64,
        &make_pkt(MODE_DCT_INTRA | MODE_FLAG_SPECTRAL_BASE, &base_body),
    )
    .unwrap();
    assert_eq!(dec.spectral_cache.len(), 1);
    assert!(dec
        .decode(
            64,
            64,
            &make_pkt(MODE_DCT_SCC_INTRA | MODE_FLAG_SPECTRAL_HF, &[0; 96])
        )
        .is_err());
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn tiles_listed_twice_in_a_scroll_decode_in_order() {
    let (w, h) = (256u32, 256u32);
    let old: Vec<u8> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| [x as u8, y as u8, (x * y) as u8, 255]))
        .collect();
    let mut dec = SmartTileDecoder::new();
    let key = SmartTileEncoder::new().encode(w, h, &old, 80);
    dec.decode(w, h, &key.payload).unwrap();
    // Two moved tiles, a partly changed one, and that one again, first moved, then partly
    // changed on top.
    let tile = |tx: u16, ty: u16, mode: u8| {
        let mut t = vec![tx as u8, 0, ty as u8, 0, mode];
        if mode != MODE_MV_SKIP {
            t.extend([1, 0]); // the first 16x16 block
            for _ in 0..4 + 1 + 1 {
                t.extend([5, 0]); // one DC coefficient per 8x8 block
            }
        }
        t
    };
    let masked = MODE_DCT_INTER | MODE_FLAG_SUBBLOCK_MASK;
    let list = [
        (0, 1, MODE_MV_SKIP),
        (1, 1, MODE_MV_SKIP),
        (2, 1, masked),
        (2, 1, MODE_MV_SKIP),
        (3, 1, masked),
        (2, 1, masked),
        (0, 2, MODE_MV_SKIP),
        (1, 2, MODE_MV_SKIP),
        (2, 2, MODE_MV_SKIP),
    ];
    let packet = |list: &[(u16, u16, u8)]| {
        let mut raw = vec![PACKET_VERSION, FLAG_FRAME_MV, 60, 0, 0, 0, 8, 0];
        raw.extend((list.len() as u32).to_le_bytes());
        raw.extend(list.iter().flat_map(|&(x, y, m)| tile(x, y, m)));
        compress_packet_adaptive(&raw, true)
    };
    // Few tiles are decoded in place, so one at a time gives the expected result, as long
    // as each move starts from the old frame.
    let mut expected = old.clone();
    for ty in 0..4u32 {
        for tx in 0..4u32 {
            let modes: Vec<_> = list
                .iter()
                .filter(|t| (u32::from(t.0), u32::from(t.1)) == (tx, ty))
                .collect();
            // What follows the last move is all that counts.
            let from = modes.iter().rposition(|t| t.2 == MODE_MV_SKIP).unwrap_or(0);
            let mut one = SmartTileDecoder::new();
            one.decode(w, h, &key.payload).unwrap();
            let mut out = old.clone();
            for &&t in &modes[from..] {
                out = one.decode(w, h, &packet(&[t])).unwrap();
            }
            for y in ty * 64..(ty + 1) * 64 {
                let row = ((y * w + tx * 64) * 4) as usize;
                expected[row..row + 256].copy_from_slice(&out[row..row + 256]);
            }
        }
    }
    let got = dec.decode(w, h, &packet(&list)).unwrap();
    assert!(got == expected);
    assert!(got != old);
}

#[test]
#[cfg(feature = "gpu-encoder")]
fn chunked_gpu_batch_roundtrip_matches_serial_decode_and_rejects_nested() {
    let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
        return;
    };
    let w = 1024u32;
    let h = 640u32;
    let tex = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("chunked_roundtrip_tex"),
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
    let make_frame = |step: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let tx = (x as i32 + (step * 7) as i32) as f32;
                let ty = (y as i32 + (step * 5) as i32) as f32;
                let v = 128.0 + 70.0 * (tx * 0.03).sin() * (ty * 0.04).cos();
                buf[i] = (v + 25.0 * (tx * 0.02).cos()).clamp(0.0, 255.0) as u8;
                buf[i + 1] = v.clamp(0.0, 255.0) as u8;
                buf[i + 2] = (v - 20.0 * (ty * 0.03).sin()).clamp(0.0, 255.0) as u8;
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let wrap_lz4 = |raw: &[u8]| -> Vec<u8> {
        let mut out = (raw.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(&lz4_flex::compress(raw));
        out
    };
    for quality in [95u8, 50] {
        let mut enc = SmartTileEncoder::new();
        let mut dec_par = SmartTileDecoder::new();
        let mut dec_ser = SmartTileDecoder::new();
        let mut saw_chunked = false;
        let t0 = Instant::now();
        for step in 0..6u32 {
            enc.test_clock = Some(t0 + Duration::from_millis(step as u64 * 16));
            let px = make_frame(step);
            engine.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &px,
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
            let pkt = enc.encode_gpu_texture(&gf, quality).unwrap();
            let header_word = u32::from_le_bytes([
                pkt.payload[0],
                pkt.payload[1],
                pkt.payload[2],
                pkt.payload[3],
            ]);
            let out_par = dec_par.decode_with_damage(w, h, &pkt.payload).unwrap().0;
            if (header_word & rans::CHUNKED_MAGIC_BIT) != 0 {
                saw_chunked = true;
                // Re-wrap the exact raw bytes as a single LZ4 packet so `dec_ser` takes the serial path.
                let raw = decompress_lz4_bounded(&pkt.payload, 32 * 1024 * 1024).unwrap();
                let ser_pkt = wrap_lz4(&raw);
                let out_ser = dec_ser.decode_with_damage(w, h, &ser_pkt).unwrap().0;
                assert_eq!(
                    &*out_par, &*out_ser,
                    "parallel chunked decode diverged from serial at Q{quality} step {step}"
                );
            } else {
                let out_ser = dec_ser.decode_with_damage(w, h, &pkt.payload).unwrap().0;
                assert_eq!(&*out_par, &*out_ser);
            }
        }
        assert!(
            saw_chunked,
            "expected CHUNKED_MAGIC_BIT packet during Q{quality} full-frame video"
        );
    }

    // Nested CHUNKED_MAGIC_BIT inside a chunk must be rejected.
    let inner = rans::assemble_chunked_packet(
        8,
        &[
            (4, wrap_lz4(&[1, 2, 3, 4]), 1, 0, 1),
            (4, wrap_lz4(&[5, 6, 7, 8]), 1, 1, 2),
        ],
    );
    let nested =
        rans::assemble_chunked_packet(16, &[(8, inner.clone(), 2, 0, 1), (8, inner, 2, 1, 2)]);
    assert!(decompress_lz4_bounded(&nested, 1024).is_err());
}
