//! Many lossy tiles of a frame in ordinary memory, transformed on the GPU.

use crate::smart_tile::caches::RowColorCache;
use crate::smart_tile::encode::choose::{compute_dirty_16x16_mask, tile_has_strong_motion};
use crate::smart_tile::encode::intrabc::IntraBcHashTable;
use crate::smart_tile::encode::motion::{
    search_local_mv_2d, tile_bgra_sad, tile_equals_shifted, tile_near_matches_shifted,
};
use crate::smart_tile::encode::plane::encode_plane_qblocks;
use crate::smart_tile::encode::screen::{
    classify_cpu_tile, CPU_SCAN_OPAQUE, CPU_SCAN_SCC, CPU_SCAN_SOLID,
};
use crate::smart_tile::encode::tile::encode_tile_batch;
use crate::smart_tile::encode::track::{TileFidelity, TileTrack, MOTION_STREAK_THRESHOLD};
use crate::smart_tile::format::{
    MODE_DCT_INTER, MODE_DCT_INTRA, MODE_DCT_SCC_INTER, MODE_DCT_SCC_INTRA, MODE_FLAG_LOCAL_MV,
    MODE_FLAG_MV, MODE_MV_SKIP, TILE_SIZE,
};
use crate::smart_tile::pixels::copy_tile_from_prev;
use crate::smart_tile::{apply_test_overrides, gpu, snapshot_test_overrides};

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tiles_with_gpu(
    engine: &gpu::SmartTileGpuEngine,
    ref_bgra: &mut [u8],
    prev_ref_buf: &mut Vec<u8>,
    has_prev_ref: bool,
    prev_src_full: Option<&[u8]>,
    cur_bgra: &[u8],
    tiles: &mut [TileTrack],
    fb_w: u32,
    fb_h: u32,
    items: &[(usize, usize, u32, u32, u32, u32, usize)],
    quality: u8,
    resizing: bool,
    massive_motion: bool,
    frame_mv: Option<(i16, i16)>,
    luma_q: &[i32; 64],
    chroma_q: &[i32; 64],
    out: &mut Vec<u8>,
    on_submitted: impl FnOnce(),
) -> Option<(bool, bool, RowColorCache, Vec<(u32, u32)>)> {
    #[allow(clippy::large_enum_variant)]
    enum TilePlan {
        MvSkip {
            tx: usize,
            ty: usize,
            x0: u32,
            y0: u32,
            tw: u32,
            th: u32,
            tidx: usize,
            sx: u32,
            sy: u32,
            near_skip: bool,
        },
        GpuOpaqueLossy {
            tx: usize,
            ty: usize,
            x0: u32,
            y0: u32,
            tw: u32,
            th: u32,
            tidx: usize,
            batch_idx: usize,
        },
        CpuFallback {
            item: (usize, usize, u32, u32, u32, u32, usize),
        },
    }

    let mut plans = Vec::with_capacity(items.len());
    let mut gpu_descs = Vec::with_capacity(items.len());
    let mut needs_prev_copy_on_cpu = false;
    let rows_per_band = if items.len() >= 48 && fb_h.div_ceil(TILE_SIZE) >= 4 {
        let num_workers = std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(1);
        (fb_h.div_ceil(TILE_SIZE) as usize).div_ceil(num_workers)
    } else {
        usize::MAX
    };

    for &item in items {
        let (tx, ty, x0, y0, tw, th, tidx) = item;
        let mv_src: Option<(u32, u32)> = match (has_prev_ref, frame_mv) {
            (true, Some((dx, dy))) => {
                let sx = x0 as i32 - dx as i32;
                let sy = y0 as i32 - dy as i32;
                if sx >= 0 && sy >= 0 && (sx as u32) + tw <= fb_w && (sy as u32) + th <= fb_h {
                    Some((sx as u32, sy as u32))
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((sx, sy)) = mv_src {
            let exact = tile_equals_shifted(ref_bgra, cur_bgra, fb_w, sx, sy, x0, y0, tw, th);
            let near = !exact
                && tile_near_matches_shifted(ref_bgra, cur_bgra, fb_w, sx, sy, x0, y0, y0, tw, th);
            if exact || near {
                needs_prev_copy_on_cpu = true;
                plans.push(TilePlan::MvSkip {
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                    sx,
                    sy,
                    near_skip: near,
                });
                continue;
            }
        }

        let (scan_flags, _) = classify_cpu_tile(cur_bgra, fb_w, x0, y0, tw, th);
        let is_solid = (scan_flags & CPU_SCAN_SOLID) != 0;
        let is_scc = (scan_flags & CPU_SCAN_SCC) != 0;
        let is_opaque = (scan_flags & CPU_SCAN_OPAQUE) != 0;
        let scc_exempt_lossy = is_scc
            && !resizing
            && quality > 28
            && (items.len() <= 64 || frame_mv.is_some())
            && (tiles[tidx].motion_streak < MOTION_STREAK_THRESHOLD || frame_mv.is_some());
        let strong_cmp_base: &[u8] = if tiles[tidx].is_lossy() {
            prev_src_full.unwrap_or(&*ref_bgra)
        } else {
            &*ref_bgra
        };
        let is_strong_tile =
            tile_has_strong_motion(strong_cmp_base, cur_bgra, fb_w, x0, y0, tw, th);
        let wants_lossy = !is_solid
            && !scc_exempt_lossy
            && (tiles[tidx].motion_streak >= MOTION_STREAK_THRESHOLD
                || (massive_motion && is_strong_tile));
        let is_partial_border = if wants_lossy && is_opaque {
            let sb_cols = (tw as usize).div_ceil(16);
            let sb_rows = (th as usize).div_ceil(16);
            let num_sbs = sb_cols * sb_rows;
            let all_sbs_mask = if num_sbs == 16 {
                u16::MAX
            } else {
                (1u16 << num_sbs) - 1
            };
            let cmp_base: &[u8] = if tiles[tidx].is_lossy() {
                prev_src_full.unwrap_or(&*ref_bgra)
            } else {
                &*ref_bgra
            };
            let dm = compute_dirty_16x16_mask(cmp_base, cur_bgra, fb_w, x0, y0, y0, tw, th);
            dm != 0 && dm != all_sbs_mask
        } else {
            false
        };
        if !wants_lossy || !is_opaque || is_partial_border {
            if has_prev_ref {
                needs_prev_copy_on_cpu = true;
            }
            plans.push(TilePlan::CpuFallback { item });
            continue;
        }

        // Perform 2D motion estimation across up to 4 parallel bands when `gpu_descs.len() >= 48`.
        // `pred_x` and `pred_y` are in half-pixel (1/2-pel) units (`2 * sx + hx`, `2 * sy + hy`).
        let batch_idx = gpu_descs.len();
        gpu_descs.push(gpu::GpuTileDesc {
            x0,
            y0,
            tw,
            th,
            pred_x: x0 * 2,
            pred_y: y0 * 2,
            has_alpha: 0,
            use_inter: 1 | if is_scc { 2 } else { 0 },
        });
        plans.push(TilePlan::GpuOpaqueLossy {
            tx,
            ty,
            x0,
            y0,
            tw,
            th,
            tidx,
            batch_idx,
        });
    }

    if gpu_descs.len() < gpu::GPU_MIN_BATCH_TILES {
        return None;
    }

    if needs_prev_copy_on_cpu && (!has_prev_ref || prev_ref_buf.len() != ref_bgra.len()) {
        prev_ref_buf.resize(ref_bgra.len(), 0);
        prev_ref_buf.copy_from_slice(ref_bgra);
    }
    let prev_ref_full: Option<&[u8]> = if needs_prev_copy_on_cpu {
        Some(prev_ref_buf.as_slice())
    } else {
        None
    };

    let prepare_descs = |ref_slice: &[u8],
                         descs: &mut [gpu::GpuTileDesc]|
     -> Vec<(u8, Option<(i8, i8)>)> {
        let eval_mv_range = |slice: &mut [gpu::GpuTileDesc]| {
            let mut last_mv: (i8, i8) = (0, 0);
            let mut cur_b = usize::MAX;
            for desc in slice.iter_mut() {
                let ty = (desc.y0 / TILE_SIZE) as usize;
                let b = ty / rows_per_band;
                if b != cur_b {
                    cur_b = b;
                    last_mv = (0, 0);
                }
                let mv_src_in_bounds = if let (true, Some((dx, dy))) = (has_prev_ref, frame_mv) {
                    let sx = desc.x0 as i32 - dx as i32;
                    let sy = desc.y0 as i32 - dy as i32;
                    if sx >= 0
                        && sy >= 0
                        && (sx as u32) + desc.tw <= fb_w
                        && (sy as u32) + desc.th <= fb_h
                    {
                        Some((sx as u32, sy as u32))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((sx, sy)) = mv_src_in_bounds {
                    let mv_sad = tile_bgra_sad(
                        ref_slice, cur_bgra, fb_w, sx, sy, desc.x0, desc.y0, desc.tw, desc.th,
                    );
                    let zero_sad = tile_bgra_sad(
                        ref_slice, cur_bgra, fb_w, desc.x0, desc.y0, desc.x0, desc.y0, desc.tw,
                        desc.th,
                    );
                    if mv_sad < zero_sad {
                        desc.pred_x = sx * 2;
                        desc.pred_y = sy * 2;
                        desc.has_alpha = MODE_FLAG_MV as u32;
                    }
                } else if has_prev_ref {
                    if let Some((ldx, ldy, sx, sy)) = search_local_mv_2d(
                        ref_slice, cur_bgra, fb_w, fb_h, desc.x0, desc.y0, desc.y0, desc.tw,
                        desc.th, last_mv,
                    ) {
                        last_mv = (ldx, ldy);
                        desc.pred_x = sx;
                        desc.pred_y = sy;
                        desc.has_alpha = (MODE_FLAG_LOCAL_MV as u32)
                            | ((ldx as u8 as u32) << 8)
                            | ((ldy as u8 as u32) << 16);
                    }
                }
            }
        };

        if rows_per_band < usize::MAX && descs.len() >= 48 {
            // Split `descs` at exact band boundaries so each worker computes identical `last_local_mv` chains.
            let mut band_splits = Vec::with_capacity(4);
            let mut rem = &mut descs[..];
            let mut next_band = 1usize;
            while !rem.is_empty() && next_band < 4 {
                let split_pos = rem
                    .iter()
                    .position(|d| ((d.y0 / TILE_SIZE) as usize) >= next_band * rows_per_band);
                if let Some(pos) = split_pos {
                    let (head, tail) = rem.split_at_mut(pos);
                    if !head.is_empty() {
                        band_splits.push(head);
                    }
                    rem = tail;
                }
                next_band += 1;
            }
            if !rem.is_empty() {
                band_splits.push(rem);
            }
            let test_overrides = snapshot_test_overrides();
            std::thread::scope(|s| {
                for chunk in band_splits {
                    s.spawn(move || {
                        apply_test_overrides(test_overrides);
                        eval_mv_range(chunk);
                    });
                }
            });
        } else {
            eval_mv_range(descs);
        }

        let mut mv_info = Vec::with_capacity(descs.len());
        for d in descs.iter_mut() {
            let packed = d.has_alpha;
            d.has_alpha = 0;
            let flag = (packed & 0xFF) as u8;
            let lmv = if flag == MODE_FLAG_LOCAL_MV {
                let ldx = ((packed >> 8) & 0xFF) as u8 as i8;
                let ldy = ((packed >> 16) & 0xFF) as u8 as i8;
                Some((ldx, ldy))
            } else {
                None
            };
            mv_info.push((flag, lmv));
        }
        mv_info
    };

    let stride = fb_w as usize * 4;
    let total_rows = fb_h.div_ceil(TILE_SIZE) as usize;
    let cols = fb_w.div_ceil(TILE_SIZE) as usize;
    let mut used_lossy = false;
    let mut used_local_mv = false;
    let mut tail_cache = RowColorCache::new();
    let mut cached_tiles: Vec<(u32, u32)> = Vec::new();

    let apply_plan_range = |plan_slice: &[TilePlan],
                            batch_mv_info: &[(u8, Option<(i8, i8)>)],
                            ref_chunk: &mut [u8],
                            cur_chunk: &[u8],
                            tile_chunk: &mut [TileTrack],
                            y_offset: u32,
                            tidx_offset: usize,
                            qblocks_flat: &[i32],
                            recon_flat: &[u8],
                            row_cache: &mut RowColorCache,
                            intrabc: &mut IntraBcHashTable,
                            out_buf: &mut Vec<u8>,
                            local_lossy: &mut bool,
                            local_mv_used: &mut bool,
                            local_cache_out: &mut Vec<(u32, u32)>| {
        let unpack_blk = |words: &[i32]| -> [i32; 64] {
            let mut blk = [0i32; 64];
            for i in 0..32 {
                let w = words[i] as u32;
                blk[i * 2] = (w & 0xFFFF) as u16 as i16 as i32;
                blk[i * 2 + 1] = (w >> 16) as u16 as i16 as i32;
            }
            blk
        };

        for plan in plan_slice {
            match *plan {
                TilePlan::MvSkip {
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                    sx,
                    sy,
                    near_skip,
                } => {
                    row_cache.advance_tile(tx as u32, ty as u32);
                    out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                    out_buf.extend_from_slice(&(ty as u16).to_le_bytes());
                    out_buf.push(MODE_MV_SKIP);
                    copy_tile_from_prev(
                        prev_ref_full.unwrap(),
                        ref_chunk,
                        fb_w,
                        sx,
                        sy,
                        x0,
                        y0 - y_offset,
                        tw,
                        th,
                    );
                    if near_skip {
                        tile_chunk[tidx - tidx_offset].fidelity = TileFidelity::TextRamp;
                        *local_lossy = true;
                    } else {
                        tile_chunk[tidx - tidx_offset].fidelity = TileFidelity::Lossless;
                    }
                }
                TilePlan::GpuOpaqueLossy {
                    tx,
                    ty,
                    x0,
                    y0,
                    tw,
                    th,
                    tidx,
                    batch_idx,
                    ..
                } => {
                    row_cache.advance_tile(tx as u32, ty as u32);
                    *local_lossy = true;
                    out_buf.extend_from_slice(&(tx as u16).to_le_bytes());
                    out_buf.extend_from_slice(&(ty as u16).to_le_bytes());

                    let (mv_flag, local_mv) = batch_mv_info[batch_idx];
                    let q_tile_base = batch_idx * 3073;
                    let q_hdr = qblocks_flat[q_tile_base] as u32;
                    let use_inter = (q_hdr & 1) != 0;
                    let is_scc_dct = (q_hdr & 2) != 0;
                    let alpha_cb = ((q_hdr >> 8) & 0xFF) as u8;
                    let alpha_cr = ((q_hdr >> 16) & 0xFF) as u8;
                    let q_blocks_base = q_tile_base + 1;

                    let luma_bx = (tw as usize).div_ceil(8);
                    let luma_by = (th as usize).div_ceil(8);
                    let chroma_bx = ((tw as usize).div_ceil(2)).div_ceil(8);
                    let chroma_by = ((th as usize).div_ceil(2)).div_ceil(8);
                    let num_luma = luma_bx * luma_by;
                    let num_chroma = chroma_bx * chroma_by;

                    if use_inter {
                        let m = if is_scc_dct {
                            MODE_DCT_SCC_INTER
                        } else {
                            MODE_DCT_INTER
                        };
                        out_buf.push(m | mv_flag);
                        if let Some((ldx, ldy)) = local_mv {
                            out_buf.push(ldx as u8);
                            out_buf.push(ldy as u8);
                            *local_mv_used = true;
                        }
                    } else {
                        out_buf.push(if is_scc_dct {
                            MODE_DCT_SCC_INTRA
                        } else {
                            MODE_DCT_INTRA
                        });
                    }
                    if is_scc_dct {
                        out_buf.push(alpha_cb);
                        out_buf.push(alpha_cr);
                    }

                    let mut seq_blk = 0usize;
                    let mut plane_blks = [[0i32; 64]; 64];
                    for blk_dst in plane_blks.iter_mut().take(num_luma) {
                        let s = q_blocks_base + seq_blk * 32;
                        *blk_dst = unpack_blk(&qblocks_flat[s..s + 32]);
                        seq_blk += 1;
                    }
                    encode_plane_qblocks(&mut plane_blks[..num_luma], luma_bx, luma_by, out_buf);

                    for blk_dst in plane_blks.iter_mut().take(num_chroma) {
                        let s = q_blocks_base + seq_blk * 32;
                        *blk_dst = unpack_blk(&qblocks_flat[s..s + 32]);
                        seq_blk += 1;
                    }
                    encode_plane_qblocks(
                        &mut plane_blks[..num_chroma],
                        chroma_bx,
                        chroma_by,
                        out_buf,
                    );

                    for blk_dst in plane_blks.iter_mut().take(num_chroma) {
                        let s = q_blocks_base + seq_blk * 32;
                        *blk_dst = unpack_blk(&qblocks_flat[s..s + 32]);
                        seq_blk += 1;
                    }
                    encode_plane_qblocks(
                        &mut plane_blks[..num_chroma],
                        chroma_bx,
                        chroma_by,
                        out_buf,
                    );

                    // Scatter reconstructed 64x64 BGRA tile back into `ref_chunk`.
                    let tile_byte_base = batch_idx * 4096 * 4;
                    let row_bytes = tw as usize * 4;
                    let rel_y0 = (y0 - y_offset) as usize;
                    for py in 0..(th as usize) {
                        let src_off = tile_byte_base + py * 64 * 4;
                        let dst_off = (rel_y0 + py) * stride + (x0 as usize) * 4;
                        ref_chunk[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&recon_flat[src_off..src_off + row_bytes]);
                    }
                    tile_chunk[tidx - tidx_offset].fidelity = TileFidelity::FullDct {
                        q: quality,
                        scc: is_scc_dct,
                    };
                }
                TilePlan::CpuFallback { item } => {
                    let prev_src_chunk = prev_src_full.map(|s| {
                        let start = (y_offset as usize) * stride;
                        &s[start..start + cur_chunk.len()]
                    });
                    let mut spectral_unused = Vec::new();
                    encode_tile_batch(
                        ref_chunk,
                        prev_ref_full,
                        prev_src_chunk,
                        cur_chunk,
                        tile_chunk,
                        fb_w,
                        fb_h,
                        y_offset,
                        tidx_offset,
                        std::slice::from_ref(&item),
                        false,
                        false,
                        resizing,
                        quality,
                        massive_motion,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        false,
                        frame_mv,
                        luma_q,
                        chroma_q,
                        row_cache,
                        Some(intrabc),
                        out_buf,
                        local_lossy,
                        local_mv_used,
                        &mut spectral_unused,
                        local_cache_out,
                    );
                }
            }
        }
    };

    let plan_ty = |p: &TilePlan| -> usize {
        match *p {
            TilePlan::MvSkip { ty, .. } => ty,
            TilePlan::GpuOpaqueLossy { ty, .. } => ty,
            TilePlan::CpuFallback { item } => item.1,
        }
    };

    engine.encode_fullres_tiles_batch_with(
        cur_bgra,
        ref_bgra,
        prev_ref_full,
        fb_w,
        fb_h,
        &mut gpu_descs,
        luma_q,
        chroma_q,
        prepare_descs,
        on_submitted,
        |ref_bgra, batch_mv_info, qblocks_flat, recon_flat| {
            let mv_info_ref = batch_mv_info.as_slice();
            if rows_per_band < usize::MAX && plans.len() >= 48 {
                let num_workers = total_rows.div_ceil(rows_per_band).max(1);
                let mut band_slices = Vec::with_capacity(num_workers);
                let mut ref_rem = &mut ref_bgra[..];
                let mut tile_rem = &mut tiles[..];
                let mut plan_rem = &plans[..];
                let mut start_row = 0usize;

                while start_row < total_rows {
                    let end_row = (start_row + rows_per_band).min(total_rows);
                    let y_offset = (start_row as u32) * TILE_SIZE;
                    let y_end = ((end_row as u32) * TILE_SIZE).min(fb_h);
                    let byte_len = ((y_end - y_offset) as usize) * stride;
                    let (ref_chunk, next_ref) = ref_rem.split_at_mut(byte_len);
                    ref_rem = next_ref;

                    let tile_len = (end_row - start_row) * cols;
                    let (tile_chunk, next_tiles) = tile_rem.split_at_mut(tile_len);
                    tile_rem = next_tiles;

                    let split_pos = plan_rem
                        .iter()
                        .position(|p| plan_ty(p) >= end_row)
                        .unwrap_or(plan_rem.len());
                    let (plan_chunk, next_plans) = plan_rem.split_at(split_pos);
                    plan_rem = next_plans;

                    let cur_start_byte = (y_offset as usize) * stride;
                    let cur_chunk = &cur_bgra[cur_start_byte..cur_start_byte + byte_len];
                    band_slices.push((
                        plan_chunk,
                        ref_chunk,
                        cur_chunk,
                        tile_chunk,
                        y_offset,
                        start_row * cols,
                    ));
                    start_row = end_row;
                }

                let test_overrides = snapshot_test_overrides();
                let mut band_outputs = Vec::with_capacity(band_slices.len());
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(band_slices.len());
                    for (plan_chunk, ref_chunk, cur_chunk, tile_chunk, y_offset, tidx_offset) in
                        band_slices
                    {
                        handles.push(s.spawn(move || {
                            apply_test_overrides(test_overrides);
                            let mut local_out = Vec::with_capacity(plan_chunk.len() * 512);
                            let mut l_lossy = false;
                            let mut l_mv = false;
                            let mut band_cache = RowColorCache::new();
                            let mut band_ibc = Box::new(IntraBcHashTable::new());
                            let mut band_cached = Vec::new();
                            apply_plan_range(
                                plan_chunk,
                                mv_info_ref,
                                ref_chunk,
                                cur_chunk,
                                tile_chunk,
                                y_offset,
                                tidx_offset,
                                qblocks_flat,
                                recon_flat,
                                &mut band_cache,
                                &mut band_ibc,
                                &mut local_out,
                                &mut l_lossy,
                                &mut l_mv,
                                &mut band_cached,
                            );
                            (local_out, l_lossy, l_mv, band_cache, band_cached)
                        }));
                    }
                    for h in handles {
                        band_outputs.push(h.join().expect("SmartTile RLE worker panicked"));
                    }
                });

                for (chunk_out, l_lossy, l_mv, band_cache, band_cached) in band_outputs {
                    if !chunk_out.is_empty() {
                        tail_cache = band_cache;
                    }
                    out.extend_from_slice(&chunk_out);
                    used_lossy |= l_lossy;
                    used_local_mv |= l_mv;
                    cached_tiles.extend(band_cached);
                }
            } else {
                let mut single_ibc = Box::new(IntraBcHashTable::new());
                apply_plan_range(
                    &plans,
                    mv_info_ref,
                    ref_bgra,
                    cur_bgra,
                    tiles,
                    0,
                    0,
                    qblocks_flat,
                    recon_flat,
                    &mut tail_cache,
                    &mut single_ibc,
                    out,
                    &mut used_lossy,
                    &mut used_local_mv,
                    &mut cached_tiles,
                );
            }
        },
    )?;

    Some((used_lossy, used_local_mv, tail_cache, cached_tiles))
}
