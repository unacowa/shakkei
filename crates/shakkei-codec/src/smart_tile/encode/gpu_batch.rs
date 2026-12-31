//! Many lossy tiles of a frame in ordinary memory, transformed on the GPU.

use crate::smart_tile::encode::choose::tile_has_strong_motion;
use crate::smart_tile::encode::gpu_tile::{GpuTile, GpuTilePolicy};
use crate::smart_tile::encode::intrabc::IntraBcHashTable;
use crate::smart_tile::encode::motion::{
    search_local_mv_2d, tile_bgra_sad, tile_equals_shifted, tile_near_matches_shifted,
};
use crate::smart_tile::encode::screen::{
    classify_cpu_tile, CPU_SCAN_OPAQUE, CPU_SCAN_SCC, CPU_SCAN_SOLID,
};
use crate::smart_tile::encode::tile::{
    encode_tile_batch, moved_from, split_rows, DirtyTile, TileBand, TileOutput, TilePolicy,
};
use crate::smart_tile::encode::track::{TileFidelity, MOTION_STREAK_THRESHOLD};
use crate::smart_tile::format::{MODE_FLAG_LOCAL_MV, MODE_FLAG_MV, MODE_MV_SKIP, TILE_SIZE};
use crate::smart_tile::pixels::copy_tile_from_prev;
use crate::smart_tile::{apply_test_overrides, gpu, snapshot_test_overrides};

/// Words of the shader's output for each tile: a header and 96 blocks.
const WORDS_PER_TILE: usize = 1 + 96 * 32;

/// How to code a tile.
enum TilePlan {
    /// It only moved with the frame; `exact` if not a single pixel differs.
    Moved {
        from: (u32, u32),
        exact: bool,
    },
    /// As the `n`th tile of the batch.
    Gpu(usize),
    Cpu,
}

/// The motion a tile is predicted with: the flag for its mode, and the vector if it has its own.
type Motion = (u8, (i8, i8));

struct Plans {
    tiles: Vec<(DirtyTile, TilePlan)>,
    batch: Vec<gpu::GpuTileDesc>,
    /// The reference is needed as it was before this frame.
    need_prev_ref: bool,
}

/// What came back from the GPU.
#[derive(Clone, Copy)]
struct GpuResult<'a> {
    motions: &'a [Motion],
    words: &'a [i32],
    /// The tiles as the client gets to see them.
    pixels: &'a [u8],
}

/// Encode the tiles `items` of `frame` with the help of the GPU. `prev_ref` holds the reference as
/// it is now if `has_prev_ref`; else it is filled if needed. Returns `None` (nothing done) if the
/// GPU has too little to do, or failed.
pub(in crate::smart_tile) fn encode_tiles_with_gpu(
    engine: &gpu::SmartTileGpuEngine,
    policy: &TilePolicy<'_>,
    frame: TileBand<'_>,
    prev_ref: &mut Vec<u8>,
    has_prev_ref: bool,
    items: &[DirtyTile],
    out: &mut TileOutput,
) -> Option<()> {
    // The CPU's share is coded as it always was with a batch.
    let policy = &TilePolicy {
        allow_single_frame_scaled: false,
        allow_var_tx: false,
        allow_inter_var_tx: false,
        ..*policy
    };
    let mut plans = plan_tiles(policy, &frame, has_prev_ref, items);
    if plans.batch.len() < gpu::GPU_MIN_BATCH_TILES {
        return None;
    }
    if plans.need_prev_ref && (!has_prev_ref || prev_ref.len() != frame.reference.len()) {
        prev_ref.clear();
        prev_ref.extend_from_slice(frame.reference);
    }
    let prev_ref = plans.need_prev_ref.then_some(prev_ref.as_slice());

    let (width, height) = frame.size;
    let rows = height.div_ceil(TILE_SIZE) as usize;
    let rows_per_band = if items.len() >= 48 && rows >= 4 {
        rows.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get().min(4)))
    } else {
        rows
    };
    let TileBand {
        reference,
        prev_src,
        cur,
        tiles,
        size,
        ..
    } = frame;
    engine.encode_fullres_tiles_batch_with(
        cur,
        reference,
        prev_ref,
        width,
        height,
        &mut plans.batch,
        policy.quant.0,
        policy.quant.1,
        |prev, batch| {
            let frame_mv = policy.frame_mv;
            if has_prev_ref {
                find_motions(frame_mv, prev, cur, size, rows_per_band, batch)
            } else {
                vec![(0, (0, 0)); batch.len()]
            }
        },
        || {},
        |reference, motions, words, pixels| {
            let gpu = GpuResult {
                motions: &motions,
                words,
                pixels,
            };
            let frame = TileBand {
                reference,
                prev_ref,
                prev_src,
                cur,
                tiles,
                size,
                y_offset: 0,
                tidx_offset: 0,
            };
            write_tiles(policy, frame, &plans.tiles, rows_per_band, gpu, out);
        },
    )
}

/// Decide how to code each of `items`, before anything of the reference changes.
fn plan_tiles(
    policy: &TilePolicy<'_>,
    frame: &TileBand<'_>,
    has_prev_ref: bool,
    items: &[DirtyTile],
) -> Plans {
    let mut plans = Plans {
        tiles: Vec::with_capacity(items.len()),
        batch: Vec::with_capacity(items.len()),
        need_prev_ref: false,
    };
    let (width, cur, reference) = (frame.size.0, frame.cur, &*frame.reference);
    let frame_mv = policy.frame_mv.filter(|_| has_prev_ref);
    for &item in items {
        let (_, _, x0, y0, tw, th, _) = item;
        let from = frame_mv.and_then(|mv| moved_from(mv, frame.size, (x0, y0, tw, th)));
        if let Some((sx, sy)) = from {
            let exact = tile_equals_shifted(reference, cur, width, sx, sy, x0, y0, tw, th);
            if exact || tile_near_matches_shifted(reference, cur, width, sx, sy, x0, y0, y0, tw, th)
            {
                plans.need_prev_ref = true;
                let from = (sx, sy);
                plans.tiles.push((item, TilePlan::Moved { from, exact }));
                continue;
            }
        }
        let plan = if let Some(is_scc) = plan_for_gpu(policy, frame, items.len(), item) {
            plans.batch.push(gpu::GpuTileDesc {
                x0,
                y0,
                tw,
                th,
                pred_x: x0 * 2,
                pred_y: y0 * 2,
                has_alpha: 0,
                use_inter: 1 | if is_scc { 2 } else { 0 },
            });
            TilePlan::Gpu(plans.batch.len() - 1)
        } else {
            plans.need_prev_ref |= has_prev_ref;
            TilePlan::Cpu
        };
        plans.tiles.push((item, plan));
    }
    plans
}

/// Whether the tile is screen content, if it is one for the GPU: lossy, opaque, and changed all
/// over.
fn plan_for_gpu(
    policy: &TilePolicy<'_>,
    frame: &TileBand<'_>,
    num_items: usize,
    item: DirtyTile,
) -> Option<bool> {
    let (_, _, x0, y0, tw, th, tidx) = item;
    let (width, cur, track) = (frame.size.0, frame.cur, &frame.tiles[tidx]);
    let (scan, _) = classify_cpu_tile(cur, width, x0, y0, tw, th);
    let is_scc = (scan & CPU_SCAN_SCC) != 0;
    let scrolling = policy.frame_mv.is_some();
    let streaming = track.motion_streak >= MOTION_STREAK_THRESHOLD;
    let sharp = is_scc
        && (policy.keeps_text_exact()
            || (!policy.resizing
                && policy.quality > 28
                && (num_items <= 64 || scrolling)
                && (!streaming || scrolling)));
    if sharp || (scan & CPU_SCAN_SOLID) != 0 || (scan & CPU_SCAN_OPAQUE) == 0 {
        return None;
    }
    let before = match frame.prev_src {
        Some(prev_src) if track.is_lossy() => prev_src,
        _ => &*frame.reference,
    };
    let lossy = streaming
        || (policy.allow_single_frame_lossy
            && tile_has_strong_motion(before, cur, width, x0, y0, tw, th));
    (lossy && frame.partly_changed(frame.place(item)).is_none()).then_some(is_scc)
}

/// Let each tile of the batch point to the pixels most like it: where the frame moved it from, or
/// what a search around its place finds.
fn find_motions(
    frame_mv: Option<(i16, i16)>,
    prev: &[u8],
    cur: &[u8],
    size: (u32, u32),
    rows_per_band: usize,
    batch: &mut [gpu::GpuTileDesc],
) -> Vec<Motion> {
    let (width, height) = size;
    let band_of = |tile: &gpu::GpuTileDesc| (tile.y0 / TILE_SIZE) as usize / rows_per_band;
    // Each search starts at the last vector found in the same band.
    let find_in_band = |tiles: &mut [gpu::GpuTileDesc], motions: &mut [Motion]| {
        let mut last_mv = (0, 0);
        for (tile, motion) in tiles.iter_mut().zip(motions) {
            let gpu::GpuTileDesc { x0, y0, tw, th, .. } = *tile;
            let from = frame_mv.and_then(|mv| moved_from(mv, size, (x0, y0, tw, th)));
            if let Some((sx, sy)) = from {
                let moved = tile_bgra_sad(prev, cur, width, sx, sy, x0, y0, tw, th);
                let still = tile_bgra_sad(prev, cur, width, x0, y0, x0, y0, tw, th);
                if moved < still {
                    (tile.pred_x, tile.pred_y) = (sx * 2, sy * 2);
                    motion.0 = MODE_FLAG_MV;
                }
            } else if let Some((dx, dy, x, y)) =
                search_local_mv_2d(prev, cur, width, height, x0, y0, y0, tw, th, last_mv)
            {
                last_mv = (dx, dy);
                (tile.pred_x, tile.pred_y) = (x, y);
                *motion = (MODE_FLAG_LOCAL_MV, last_mv);
            }
        }
    };
    let mut motions = vec![(0, (0, 0)); batch.len()];
    let in_parallel = batch.len() >= 48;
    let find_in_band = &find_in_band;
    let test_overrides = snapshot_test_overrides();
    std::thread::scope(|s| {
        let mut rest = &mut motions[..];
        for tiles in batch.chunk_by_mut(|a, b| band_of(a) == band_of(b)) {
            let motions = rest
                .split_off_mut(..tiles.len())
                .expect("one for each tile");
            if in_parallel {
                s.spawn(move || {
                    apply_test_overrides(test_overrides);
                    find_in_band(tiles, motions);
                });
            } else {
                find_in_band(tiles, motions);
            }
        }
    });
    motions
}

/// Write all tiles in order, on one thread for each band of rows.
fn write_tiles(
    policy: &TilePolicy<'_>,
    frame: TileBand<'_>,
    tiles: &[(DirtyTile, TilePlan)],
    rows_per_band: usize,
    gpu: GpuResult<'_>,
    out: &mut TileOutput,
) {
    if frame.size.1.div_ceil(TILE_SIZE) as usize <= rows_per_band {
        write_band(policy, frame, tiles, gpu, out);
        return;
    }
    let test_overrides = snapshot_test_overrides();
    std::thread::scope(|s| {
        let jobs: Vec<_> = frame
            .split(rows_per_band)
            .into_iter()
            .zip(split_rows(tiles, |(item, _)| item.1, rows_per_band))
            .map(|(band, tiles)| {
                s.spawn(move || {
                    apply_test_overrides(test_overrides);
                    let mut out = TileOutput {
                        bytes: Vec::with_capacity(tiles.len() * 512),
                        ..TileOutput::default()
                    };
                    write_band(policy, band, tiles, gpu, &mut out);
                    out
                })
            })
            .collect();
        for job in jobs {
            out.append(job.join().expect("SmartTile worker panicked"));
        }
    });
}

fn write_band(
    policy: &TilePolicy<'_>,
    mut band: TileBand<'_>,
    tiles: &[(DirtyTile, TilePlan)],
    gpu: GpuResult<'_>,
    out: &mut TileOutput,
) {
    let mut intrabc = Box::new(IntraBcHashTable::new());
    let mut scratch = Box::default();
    for (item, plan) in tiles {
        let &(tx, ty, x0, _, tw, th, _) = item;
        let at = band.place(*item);
        let fidelity = match *plan {
            TilePlan::Cpu => {
                let (items, intrabc) = (std::slice::from_ref(item), Some(intrabc.as_mut()));
                encode_tile_batch(policy, band.reborrow(), items, intrabc, &mut scratch, out);
                continue;
            }
            TilePlan::Moved { from, exact } => {
                out.begin_tile(tx, ty);
                let prev = band.prev_ref.expect("moved tiles need it");
                let width = band.size.0;
                copy_tile_from_prev(
                    prev,
                    band.reference,
                    width,
                    from.0,
                    from.1,
                    x0,
                    at.top,
                    tw,
                    th,
                );
                out.bytes.push(MODE_MV_SKIP);
                out.used_lossy |= !exact;
                if exact {
                    TileFidelity::Lossless
                } else {
                    TileFidelity::TextRamp
                }
            }
            TilePlan::Gpu(n) => {
                out.begin_tile(tx, ty);
                let (mv_flag, local_mv) = gpu.motions[n];
                let tile = GpuTile {
                    words: &gpu.words[n * WORDS_PER_TILE..],
                    size: (tw, th),
                    mv_flag,
                    local_mv,
                    scc_hint: false,
                    full_res: true,
                };
                let policy = GpuTilePolicy {
                    quality: policy.quality,
                    scale: 1,
                    allow_aq: false,
                    allow_spectral: false,
                };
                let written = tile.write(policy, &mut out.bytes);
                out.used_lossy = true;
                out.used_local_mv |= written.local_mv.is_some();
                let stride = band.size.0 as usize * 4;
                let row = x0 as usize * 4..(x0 + tw) as usize * 4;
                let tile = &gpu.pixels[n * (64 * 64 * 4)..];
                for (to, from) in band.reference[at.top as usize * stride..]
                    .chunks_mut(stride)
                    .zip(tile.chunks(64 * 4))
                    .take(th as usize)
                {
                    to[row.clone()].copy_from_slice(&from[..row.len()]);
                }
                written.fidelity
            }
        };
        band.tiles[at.local].fidelity = fidelity;
    }
}
