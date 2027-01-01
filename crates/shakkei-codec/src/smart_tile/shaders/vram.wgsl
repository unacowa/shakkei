const C1: i32 = 8034;
const C2: i32 = 7568;
const C3: i32 = 6811;
const C4: i32 = 5793;
const C5: i32 = 4551;
const C6: i32 = 3135;
const C7: i32 = 1598;

fn rgb_to_y(r: i32, g: i32, b: i32) -> i32 {
    return clamp((77 * r + 150 * g + 29 * b + 128) >> 8u, 0, 255);
}

fn rgb_to_cb(r: i32, g: i32, b: i32) -> i32 {
    return clamp((((-43 * r - 85 * g + 128 * b + 128) >> 8u) + 128), 0, 255);
}

fn rgb_to_cr(r: i32, g: i32, b: i32) -> i32 {
    return clamp((((128 * r - 107 * g - 21 * b + 128) >> 8u) + 128), 0, 255);
}

fn ycbcr_to_bgra(y: i32, cb: i32, cr: i32, a_in: i32) -> u32 {
    let c = cb - 128;
    let d = cr - 128;
    let av = clamp(a_in, 0, 255);
    let r = min(clamp(y + ((359 * d + 128) >> 8u), 0, 255), av);
    let g = min(clamp(y - ((88 * c + 183 * d + 128) >> 8u), 0, 255), av);
    let b = min(clamp(y + ((454 * c + 128) >> 8u), 0, 255), av);
    return u32(b) | (u32(g) << 8u) | (u32(r) << 16u) | (u32(av) << 24u);
}

fn quantize_div(val: i32, q: i32) -> i32 {
    let half = q >> 1u;
    if (val >= 0) {
        return (val + half) / q;
    } else {
        return -((-val + half) / q);
    }
}

fn quantize_div_deadzone(val: i32, q: i32) -> i32 {
    let bias = (q * 3) >> 3u;
    if (val >= 0) {
        return (val + bias) / q;
    } else {
        return -((-val + bias) / q);
    }
}

fn pack_i16x2(v0: i32, v1: i32) -> i32 {
    return bitcast<i32>((u32(v0) & 0xFFFFu) | ((u32(v1) & 0xFFFFu) << 16u));
}

fn unpack_i16_lo(packed: i32) -> i32 {
    return (packed << 16u) >> 16u;
}

fn unpack_i16_hi(packed: i32) -> i32 {
    return packed >> 16u;
}

fn solve_cfl_q6(sum_yy: i32, sum_yc: i32) -> i32 {
    if (sum_yy < 256) {
        return 0;
    }
    var uyy = u32(sum_yy);
    var ayc = u32(abs(sum_yc));
    if (uyy > 1048576u) {
        uyy = uyy >> 6u;
        ayc = ayc >> 6u;
    }
    let mag = min(((ayc << 6u) + (uyy >> 1u)) / uyy, 127u);
    return select(i32(mag), -i32(mag), sum_yc < 0);
}

// ---------------------------------------------------------------------------
// Kernel 1: Ingest `texture_2d<f32>` (cropped) -> `cur_bgra` + Dirty/Opaque/Solid Scan
// One workgroup for each tile in `ingest_tiles`.
// ---------------------------------------------------------------------------

struct IngestParams {
    fb_w: u32,
    fb_h: u32,
    cols: u32,
    rows: u32,
    crop_x: u32,
    crop_y: u32,
    pixel_flags: u32,
    is_keyframe: u32,
}

struct ScanOutBuffer {
    dirty_count: atomic<u32>,
    fast_count: atomic<u32>,
    tiles: array<u32>,
}

@group(0) @binding(0) var<uniform> ingest_params: IngestParams;
@group(0) @binding(1) var ingest_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> ingest_ref_bgra: array<u32>;
@group(0) @binding(3) var<storage, read_write> ingest_cur_bgra: array<u32>;
@group(0) @binding(4) var<storage, read_write> ingest_scan_out: ScanOutBuffer;
@group(0) @binding(5) var<storage, read_write> ingest_fast_extract: array<u32>;
@group(0) @binding(6) var<storage, read> ingest_tiles: array<u32>;

var<workgroup> wg_scan_dirty: atomic<u32>;
var<workgroup> wg_scan_sb_dirty: atomic<u32>;
var<workgroup> wg_scan_strong_px: atomic<u32>;
var<workgroup> wg_scan_src_changed: atomic<u32>;
var<workgroup> wg_scan_non_opaque: atomic<u32>;
var<workgroup> wg_scan_non_solid: atomic<u32>;
var<workgroup> wg_scan_horiz_eq: atomic<u32>;
var<workgroup> wg_scan_sharp_step: atomic<u32>;
var<workgroup> wg_row_first: array<u32, 64>;
var<workgroup> wg_row_px: array<u32, 128>;
var<workgroup> wg_top_left_px: u32;
var<workgroup> wg_fast_slot: u32;

// Red and blue are swapped.
const PIXELS_RGBA: u32 = 1u;
// The alpha means nothing.
const PIXELS_OPAQUE: u32 = 2u;

fn load_tex_bgra(x: u32, y: u32, crop_x: u32, crop_y: u32, pixel_flags: u32) -> u32 {
    let c = textureLoad(ingest_tex, vec2<i32>(i32(crop_x + x), i32(crop_y + y)), 0);
    return pack_bgra(c, pixel_flags);
}

fn pack_bgra(c: vec4<f32>, pixel_flags: u32) -> u32 {
    let r = u32(clamp(c.x * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(c.y * 255.0 + 0.5, 0.0, 255.0));
    let b = u32(clamp(c.z * 255.0 + 0.5, 0.0, 255.0));
    let is_opaque = (pixel_flags & PIXELS_OPAQUE) != 0u;
    let a = select(u32(clamp(c.w * 255.0 + 0.5, 0.0, 255.0)), 255u, is_opaque);
    if ((pixel_flags & PIXELS_RGBA) != 0u) {
        return r | (g << 8u) | (b << 16u) | (a << 24u);
    }
    return b | (g << 8u) | (r << 16u) | (a << 24u);
}

@compute @workgroup_size(64, 1, 1)
fn ingest_and_scan_vram(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tidx = ingest_tiles[wid.x];
    let tx = tidx % ingest_params.cols;
    let ty = tidx / ingest_params.cols;
    let x0 = tx * 64u;
    let y0 = ty * 64u;
    let tw = min(ingest_params.fb_w - x0, 64u);
    let th = min(ingest_params.fb_h - y0, 64u);

    if (lid.x == 0u) {
        atomicStore(&wg_scan_dirty, 0u);
        atomicStore(&wg_scan_sb_dirty, 0u);
        atomicStore(&wg_scan_strong_px, 0u);
        atomicStore(&wg_scan_src_changed, 0u);
        atomicStore(&wg_scan_non_opaque, 0u);
        atomicStore(&wg_scan_non_solid, 0u);
        atomicStore(&wg_scan_horiz_eq, 0u);
        atomicStore(&wg_scan_sharp_step, 0u);
        wg_top_left_px = load_tex_bgra(
            x0,
            y0,
            ingest_params.crop_x,
            ingest_params.crop_y,
            ingest_params.pixel_flags,
        );
    }
    workgroupBarrier();

    let solid_ref = wg_top_left_px;
    let px = lid.x;
    let py = lid.x;
    let force_dirty = (ingest_params.is_keyframe & 1u) != 0u;
    let sb_cols = (tw + 15u) >> 4u;
    var col_dirty = select(0u, 1u, force_dirty && px < tw);
    var col_sb_dirty = 0u;
    var col_strong_px = 0u;
    var col_src_changed = select(0u, 1u, force_dirty && px < tw);
    var col_non_opaque = 0u;
    var col_non_solid = 0u;
    var col_horiz_eq = 0u;
    var col_sharp_step = 0u;
    let sbx = px >> 4u;

    // Iterate rows with adjacent lanes reading/writing adjacent pixels `x0 + px` so
    // texture loads and storage buffer reads/writes are fully coalesced.
    for (var row = 0u; row < th; row = row + 1u) {
        let wbase = (row & 1u) * 64u;
        var cur_px = 0u;
        if (px < tw) {
            let idx = (y0 + row) * ingest_params.fb_w + (x0 + px);
            cur_px = load_tex_bgra(
                x0 + px,
                y0 + row,
                ingest_params.crop_x,
                ingest_params.crop_y,
                ingest_params.pixel_flags,
            );
            if (px == 0u) {
                wg_row_first[row] = cur_px;
            }
            let prev_src_px = ingest_cur_bgra[idx];
            if (cur_px != prev_src_px) {
                let sb_bit = 1u << ((row >> 4u) * sb_cols + sbx);
                col_src_changed = 1u;
                col_sb_dirty = col_sb_dirty | sb_bit;
                let sdb = abs(i32(cur_px & 0xFFu) - i32(prev_src_px & 0xFFu));
                let sdg = abs(i32((cur_px >> 8u) & 0xFFu) - i32((prev_src_px >> 8u) & 0xFFu));
                let sdr = abs(i32((cur_px >> 16u) & 0xFFu) - i32((prev_src_px >> 16u) & 0xFFu));
                let sda = abs(i32((cur_px >> 24u) & 0xFFu) - i32((prev_src_px >> 24u) & 0xFFu));
                let smax = max(max(sdb, sdg), max(sdr, sda));
                if (smax >= 6) {
                    col_strong_px = col_strong_px + 1u;
                }
            }
            ingest_cur_bgra[idx] = cur_px;
            if (col_dirty == 0u && cur_px != ingest_ref_bgra[idx]) {
                col_dirty = 1u;
            }
            if ((cur_px & 0xFF000000u) != 0xFF000000u) {
                col_non_opaque = 1u;
            }
            if (cur_px != solid_ref) {
                col_non_solid = 1u;
            }
        }
        wg_row_px[wbase + px] = cur_px;
        workgroupBarrier();
        if (px > 0u && px < tw) {
            let prev_px = wg_row_px[wbase + px - 1u];
            if (cur_px == prev_px) {
                col_horiz_eq = col_horiz_eq + 1u;
            } else {
                let db = abs(i32(cur_px & 0xFFu) - i32(prev_px & 0xFFu));
                let dg = abs(i32((cur_px >> 8u) & 0xFFu) - i32((prev_px >> 8u) & 0xFFu));
                let dr = abs(i32((cur_px >> 16u) & 0xFFu) - i32((prev_px >> 16u) & 0xFFu));
                if (max(db, max(dg, dr)) >= 16) {
                    col_sharp_step = col_sharp_step + 1u;
                }
            }
        }
    }
    if (col_dirty != 0u) {
        atomicOr(&wg_scan_dirty, 1u);
    }
    if (col_sb_dirty != 0u) {
        atomicOr(&wg_scan_sb_dirty, col_sb_dirty);
    }
    if (col_strong_px != 0u) {
        atomicAdd(&wg_scan_strong_px, col_strong_px);
    }
    if (col_src_changed != 0u) {
        atomicOr(&wg_scan_src_changed, 1u);
    }
    if (col_non_opaque != 0u) {
        atomicOr(&wg_scan_non_opaque, 1u);
    }
    if (col_non_solid != 0u) {
        atomicOr(&wg_scan_non_solid, 1u);
    }
    if (col_horiz_eq != 0u) {
        atomicAdd(&wg_scan_horiz_eq, col_horiz_eq);
    }
    if (col_sharp_step != 0u) {
        atomicAdd(&wg_scan_sharp_step, col_sharp_step);
    }
    workgroupBarrier();

    if (lid.x == 0u) {
        let dirty = atomicLoad(&wg_scan_dirty);
        let opaque = select(2u, 0u, atomicLoad(&wg_scan_non_opaque) != 0u);
        let solid = select(4u, 0u, atomicLoad(&wg_scan_non_solid) != 0u);
        let src_changed = select(0u, 8u, atomicLoad(&wg_scan_src_changed) != 0u);
        var scc = 0u;
        var runs = 0u;
        if (solid == 0u) {
            let horiz_eq = atomicLoad(&wg_scan_horiz_eq);
            let sharp_step = atomicLoad(&wg_scan_sharp_step);
            let pairs = select(0u, (tw - 1u) * th, tw > 1u);
            runs = select(0u, 64u, horiz_eq * 5u >= pairs * 2u); // SCAN_FLAG_RUNS
            let has_bimodal = pairs > 0u
                && horiz_eq * 100u >= pairs * 68u
                && sharp_step >= 1u
                && sharp_step * 4u >= (pairs - horiz_eq);
            var clean_h_div = false;
            if (!has_bimodal && horiz_eq == pairs) {
                var vneq = 0u;
                for (var r = 1u; r < th; r = r + 1u) {
                    if (wg_row_first[r] != wg_row_first[r - 1u]) {
                        vneq = vneq + 1u;
                    }
                }
                clean_h_div = vneq <= 2u;
            }
            if (has_bimodal || clean_h_div) {
                scc = 16u; // SCAN_FLAG_SCC = 1 << 4
            }
        }
        var slot = 0xFFFFu;
        if (dirty != 0u) {
            atomicAdd(&ingest_scan_out.dirty_count, 1u);
            if ((ingest_params.is_keyframe & 2u) != 0u && solid == 0u) {
                slot = atomicAdd(&ingest_scan_out.fast_count, 1u);
            }
        }
        wg_fast_slot = slot;
        let slot_enc = select(0u, (slot + 1u) << 8u, slot < 8u);
        let strong_motion = select(0u, 32u, atomicLoad(&wg_scan_strong_px) >= 16u);
        let sb_dirty = atomicLoad(&wg_scan_sb_dirty) & 0xFFFFu;
        ingest_scan_out.tiles[tidx * 2u] = dirty | opaque | solid | src_changed | scc | runs | strong_motion | slot_enc | (sb_dirty << 16u);
        ingest_scan_out.tiles[tidx * 2u + 1u] = solid_ref;
    }
    workgroupBarrier();

    if (wg_fast_slot < 8u) {
        let out_base = wg_fast_slot * 8192u;
        for (var i = py; i < 4096u; i = i + 64u) {
            let r = i >> 6u;
            let c = i & 63u;
            if (r < th && c < tw) {
                let fb_idx = (y0 + r) * ingest_params.fb_w + (x0 + c);
                ingest_fast_extract[out_base + i] = ingest_cur_bgra[fb_idx];
                ingest_fast_extract[out_base + 4096u + i] = ingest_ref_bgra[fb_idx];
            } else {
                ingest_fast_extract[out_base + i] = 0u;
                ingest_fast_extract[out_base + 4096u + i] = 0u;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Row & Column Scroll Hash + 4-Segment Luma Profile Summaries
// Outputs `(fb_h + fb_w) * 4` u32s: `[prev_hash, cur_hash, prev_prof, cur_prof]`.
// ---------------------------------------------------------------------------

struct ScrollParams {
    fb_w: u32,
    fb_h: u32,
    dx: i32,
    dy: i32,
    // `dx, dy` is the previous frame's scroll and `check_predicted_scroll` ran.
    predicted: u32,
    // The reference is stale, and the last frame's own lines are known.
    skip_ref: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> scroll_params: ScrollParams;
@group(0) @binding(1) var<storage, read> scroll_ref_bgra: array<u32>;
@group(0) @binding(2) var<storage, read> scroll_cur_bgra: array<u32>;
@group(0) @binding(3) var<storage, read_write> scroll_out: array<u32>;
@group(0) @binding(4) var<storage, read> scroll_scan_meta: array<u32>;

fn px_luma_fast(px: u32) -> u32 {
    let b = px & 0xFFu;
    let g = (px >> 8u) & 0xFFu;
    let r = (px >> 16u) & 0xFFu;
    return (r + 2u * g + b) >> 2u;
}

@compute @workgroup_size(64, 1, 1)
fn compute_scroll_summaries(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    if (scroll_scan_meta[0] < 12u) {
        return;
    }
    let idx = gid.x;
    let w = scroll_params.fb_w;
    let h = scroll_params.fb_h;
    // The next frame still needs this one's lines, but the reference's are of no use then.
    let use_ref = scroll_params.skip_ref == 0u
        && (scroll_params.predicted == 0u || scroll_out[(w + h) * 4u] == 0u);

    if (idx < h) {
        let y = idx;
        let x_start = w >> 2u;
        let x_end = (w * 3u) >> 2u;
        let span = max(x_end - x_start, 1u);
        let h_step = max(span >> 6u, 1u);
        let row_base = y * w;

        var ph: u32 = 2166136261u;
        var ch: u32 = 2166136261u;
        var p_first = 0u;
        if (use_ref) { p_first = scroll_ref_bgra[row_base + x_start] & 0x00FFFFFFu; }
        let c_first = scroll_cur_bgra[row_base + x_start] & 0x00FFFFFFu;
        var p_non_unif = 0u;
        var c_non_unif = 0u;
        for (var x = x_start; x < x_end; x = x + h_step) {
            var pv = 0u;
            if (use_ref) { pv = scroll_ref_bgra[row_base + x] & 0x00FFFFFFu; }
            let cv = scroll_cur_bgra[row_base + x] & 0x00FFFFFFu;
            if (pv != p_first) { p_non_unif = 1u; }
            if (cv != c_first) { c_non_unif = 1u; }
            ph = (ph ^ pv) * 16777619u;
            ch = (ch ^ cv) * 16777619u;
        }

        // Cover 4 independent vertical bands across [8%, 92%] of the window width so split-pane
        // scrolling (left sidebar, center editor, or right chat panel) is detected cleanly.
        let p_x_start = w / 12u;
        let p_x_end = w - p_x_start;
        let p_span = max(p_x_end - p_x_start, 1u);
        let seg_w = max(p_span >> 2u, 1u);
        let p_step = max(seg_w >> 4u, 1u);
        var p_prof: u32 = 0u;
        var c_prof: u32 = 0u;
        for (var s = 0u; s < 4u; s = s + 1u) {
            let sx0 = p_x_start + s * seg_w;
            let sx1 = min(sx0 + seg_w, p_x_end);
            var p_sum = 0u;
            var c_sum = 0u;
            var cnt = 0u;
            for (var x = sx0; x < sx1; x = x + p_step) {
                if (use_ref) { p_sum = p_sum + px_luma_fast(scroll_ref_bgra[row_base + x]); }
                c_sum = c_sum + px_luma_fast(scroll_cur_bgra[row_base + x]);
                cnt = cnt + 1u;
            }
            let pm = select(0u, p_sum / cnt, cnt > 0u) & 0xFFu;
            let cm = select(0u, c_sum / cnt, cnt > 0u) & 0xFFu;
            p_prof = p_prof | (pm << (s * 8u));
            c_prof = c_prof | (cm << (s * 8u));
        }

        let out_base = y * 4u;
        scroll_out[out_base] = (ph & 0xFFFFFFFEu) | p_non_unif;
        scroll_out[out_base + 1u] = (ch & 0xFFFFFFFEu) | c_non_unif;
        scroll_out[out_base + 2u] = p_prof;
        scroll_out[out_base + 3u] = c_prof;
    }

    if (idx < w) {
        let x = idx;
        let y_start = h >> 2u;
        let y_end = (h * 3u) >> 2u;
        let span = max(y_end - y_start, 1u);
        let h_step = max(span >> 6u, 1u);

        var ph: u32 = 2166136261u;
        var ch: u32 = 2166136261u;
        var p_first = 0u;
        if (use_ref) { p_first = scroll_ref_bgra[y_start * w + x] & 0x00FFFFFFu; }
        let c_first = scroll_cur_bgra[y_start * w + x] & 0x00FFFFFFu;
        var p_non_unif = 0u;
        var c_non_unif = 0u;
        for (var y = y_start; y < y_end; y = y + h_step) {
            var pv = 0u;
            if (use_ref) { pv = scroll_ref_bgra[y * w + x] & 0x00FFFFFFu; }
            let cv = scroll_cur_bgra[y * w + x] & 0x00FFFFFFu;
            if (pv != p_first) { p_non_unif = 1u; }
            if (cv != c_first) { c_non_unif = 1u; }
            ph = (ph ^ pv) * 16777619u;
            ch = (ch ^ cv) * 16777619u;
        }

        let seg_h = max(span >> 2u, 1u);
        let p_step = max(seg_h >> 4u, 1u);
        var p_prof: u32 = 0u;
        var c_prof: u32 = 0u;
        for (var s = 0u; s < 4u; s = s + 1u) {
            let sy0 = y_start + s * seg_h;
            let sy1 = min(sy0 + seg_h, y_end);
            var p_sum = 0u;
            var c_sum = 0u;
            var cnt = 0u;
            for (var y = sy0; y < sy1; y = y + p_step) {
                if (use_ref) { p_sum = p_sum + px_luma_fast(scroll_ref_bgra[y * w + x]); }
                c_sum = c_sum + px_luma_fast(scroll_cur_bgra[y * w + x]);
                cnt = cnt + 1u;
            }
            let pm = select(0u, p_sum / cnt, cnt > 0u) & 0xFFu;
            let cm = select(0u, c_sum / cnt, cnt > 0u) & 0xFFu;
            p_prof = p_prof | (pm << (s * 8u));
            c_prof = c_prof | (cm << (s * 8u));
        }

        let out_base = (h + x) * 4u;
        scroll_out[out_base] = (ph & 0xFFFFFFFEu) | p_non_unif;
        scroll_out[out_base + 1u] = (ch & 0xFFFFFFFEu) | c_non_unif;
        scroll_out[out_base + 2u] = p_prof;
        scroll_out[out_base + 3u] = c_prof;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2a: Does the frame move by the previous frame's scroll `(dx, dy)` again?
// Writes 1 behind the summaries if so: those of the reference then need no computing. The move must
// match clearly better than one pixel less or more: a changed speed is left to the full search.
// ---------------------------------------------------------------------------

var<workgroup> pscr_sum: array<atomic<u32>, 20>;

@compute @workgroup_size(64, 1, 1)
fn check_predicted_scroll(
    @builtin(local_invocation_index) lane: u32,
) {
    let w = scroll_params.fb_w;
    let h = scroll_params.fb_h;
    let dx = scroll_params.dx;
    let dy = scroll_params.dy;
    let vert = dx == 0;
    // `along` is the scroll axis, `across` the one split into 4 bands, as in `verify_scroll_mv`.
    let along = select(w, h, vert);
    let d = select(dx, dy, vert);
    let a_step = select(1u, w, vert);
    let c_step = select(w, 1u, vert);
    let c_start = select(h >> 2u, w / 12u, vert);
    let c_end = select((h * 3u) >> 2u, w - w / 12u, vert);
    let seg = (c_end - c_start) >> 2u;
    let lo = max(i32(along >> 3u), max(0, d) + 1);
    let hi = min(i32(along - (along >> 3u)), i32(along) + min(0, d) - 1);
    let usable = seg > 0u && hi > lo && scroll_scan_meta[0] >= 12u;

    if (lane < 20u) {
        atomicStore(&pscr_sum[lane], 0u);
    }
    workgroupBarrier();
    if (usable) {
        for (var band = 0u; band < 4u; band = band + 1u) {
            var acc = array<u32, 5>();
            for (var k = lane; k < 512u; k = k + 64u) {
                let c = c_start + band * seg + ((k & 15u) * seg) / 16u;
                let a = u32(lo) + ((k >> 4u) * u32(hi - lo)) / 32u;
                let at = c * c_step + a * a_step;
                let from_px = c * c_step + u32(i32(a) - d) * a_step;
                let cp = scroll_cur_bgra[at];
                let zero = px_rgb_sad(cp, scroll_ref_bgra[at]);
                let moved = px_rgb_sad(cp, scroll_ref_bgra[from_px]);
                acc[0] = acc[0] + zero;
                acc[1] = acc[1] + moved;
                acc[2] = acc[2] + px_rgb_sad(cp, scroll_ref_bgra[from_px - a_step]);
                acc[3] = acc[3] + px_rgb_sad(cp, scroll_ref_bgra[from_px + a_step]);
                if (zero >= 6u && moved * 2u < zero) {
                    acc[4] = acc[4] + 1u;
                }
            }
            for (var i = 0u; i < 5u; i = i + 1u) {
                atomicAdd(&pscr_sum[band * 5u + i], acc[i]);
            }
        }
    }
    workgroupBarrier();
    if (lane == 0u) {
        var any_band = false;
        var total_zero = 0u;
        var total_moved = 0u;
        for (var band = 0u; band < 4u; band = band + 1u) {
            let zero = atomicLoad(&pscr_sum[band * 5u]);
            let moved = atomicLoad(&pscr_sum[band * 5u + 1u]);
            let less = atomicLoad(&pscr_sum[band * 5u + 2u]);
            let more = atomicLoad(&pscr_sum[band * 5u + 3u]);
            let matched = atomicLoad(&pscr_sum[band * 5u + 4u]);
            total_zero = total_zero + zero;
            total_moved = total_moved + moved;
            if (zero >= 128u && moved * 100u <= zero * 35u && matched >= 8u
                && moved * 2u < min(less, more)) {
                any_band = true;
            }
        }
        let ok = any_band && total_moved * 100u <= total_zero * 65u;
        scroll_out[(w + h) * 4u] = select(0u, 1u, ok);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2b: 2D Pixel Verification for Fuzzy Scroll Candidates
// Dispatched as 1 workgroup ONLY when the 1D luma-profile search proposes a
// fuzzy candidate `(dx, dy)`. Rejects rotating/panning/zooming video whose 1D
// band averages happened to align while actual 2D pixels do not.
// Outputs 12 u32s (4 bands x [zero_sad, shift_sad, matched_samples]).
// ---------------------------------------------------------------------------

var<workgroup> vscr_zero: array<u32, 64>;
var<workgroup> vscr_shift: array<u32, 64>;
var<workgroup> vscr_match: array<u32, 64>;

fn px_rgb_sad(a: u32, b: u32) -> u32 {
    let db = abs(i32(a & 0xFFu) - i32(b & 0xFFu));
    let dg = abs(i32((a >> 8u) & 0xFFu) - i32((b >> 8u) & 0xFFu));
    let dr = abs(i32((a >> 16u) & 0xFFu) - i32((b >> 16u) & 0xFFu));
    return u32(db + dg + dr);
}

fn px_rgb_subpel_sad(c: u32, p0: u32, p1: u32) -> u32 {
    var s: u32 = 0u;
    for (var sh = 0u; sh <= 16u; sh = sh + 8u) {
        let cv = i32((c >> sh) & 0xFFu);
        let a = i32((p0 >> sh) & 0xFFu);
        let b = i32((p1 >> sh) & 0xFFu);
        let lo = min(a, b);
        let hi = max(a, b);
        if (cv < lo) {
            s = s + u32(lo - cv);
        } else if (cv > hi) {
            s = s + u32(cv - hi);
        }
    }
    return s;
}

@compute @workgroup_size(64, 1, 1)
fn verify_scroll_mv(
    @builtin(local_invocation_index) lane: u32,
) {
    let w = scroll_params.fb_w;
    let h = scroll_params.fb_h;
    let dx = scroll_params.dx;
    let dy = scroll_params.dy;
    let out_base = (w + h) * 4u;
    let is_vert = (dx == 0 && dy != 0);

    for (var band = 0u; band < 4u; band = band + 1u) {
        var acc_z: u32 = 0u;
        var acc_s: u32 = 0u;
        var acc_m: u32 = 0u;

        if (is_vert) {
            let x_start = w / 12u;
            let x_end = w - x_start;
            let seg_w = max((x_end - x_start) >> 2u, 1u);
            let bx0 = x_start + band * seg_w;
            let bx1 = min(bx0 + seg_w, x_end);
            let y_lo = max(i32(h >> 3u), max(0, dy) + 1);
            let y_hi = min(i32(h - (h >> 3u)), i32(h) + min(0, dy) - 1);
            if (bx1 > bx0 && y_hi > y_lo) {
                let bw = bx1 - bx0;
                let yh = u32(y_hi - y_lo);
                for (var k = lane; k < 512u; k = k + 64u) {
                    let ix = k & 15u;
                    let iy = k >> 4u;
                    let x = bx0 + (ix * bw) / 16u;
                    let y = u32(y_lo) + (iy * yh) / 32u;
                    let py = u32(i32(y) - dy);
                    let cp = scroll_cur_bgra[y * w + x];
                    let pz = scroll_ref_bgra[y * w + x];
                    let p0 = scroll_ref_bgra[py * w + x];
                    let pp = scroll_ref_bgra[(py - 1u) * w + x];
                    let pn = scroll_ref_bgra[(py + 1u) * w + x];
                    let dz = px_rgb_sad(cp, pz);
                    let ds = min(px_rgb_sad(cp, p0), min(px_rgb_subpel_sad(cp, p0, pp), px_rgb_subpel_sad(cp, p0, pn)));
                    acc_z = acc_z + dz;
                    acc_s = acc_s + ds;
                    if (dz >= 6u && ds * 2u < dz) {
                        acc_m = acc_m + 1u;
                    }
                }
            }
        } else if (dx != 0 && dy == 0) {
            let y_start = h >> 2u;
            let y_end = (h * 3u) >> 2u;
            let seg_h = max((y_end - y_start) >> 2u, 1u);
            let by0 = y_start + band * seg_h;
            let by1 = min(by0 + seg_h, y_end);
            let x_lo = max(i32(w >> 3u), max(0, dx) + 1);
            let x_hi = min(i32(w - (w >> 3u)), i32(w) + min(0, dx) - 1);
            if (by1 > by0 && x_hi > x_lo) {
                let bh = by1 - by0;
                let xw = u32(x_hi - x_lo);
                for (var k = lane; k < 512u; k = k + 64u) {
                    let iy = k & 15u;
                    let ix = k >> 4u;
                    let y = by0 + (iy * bh) / 16u;
                    let x = u32(x_lo) + (ix * xw) / 32u;
                    let px_i = u32(i32(x) - dx);
                    let cp = scroll_cur_bgra[y * w + x];
                    let pz = scroll_ref_bgra[y * w + x];
                    let p0 = scroll_ref_bgra[y * w + px_i];
                    let pp = scroll_ref_bgra[y * w + (px_i - 1u)];
                    let pn = scroll_ref_bgra[y * w + (px_i + 1u)];
                    let dz = px_rgb_sad(cp, pz);
                    let ds = min(px_rgb_sad(cp, p0), min(px_rgb_subpel_sad(cp, p0, pp), px_rgb_subpel_sad(cp, p0, pn)));
                    acc_z = acc_z + dz;
                    acc_s = acc_s + ds;
                    if (dz >= 6u && ds * 2u < dz) {
                        acc_m = acc_m + 1u;
                    }
                }
            }
        }

        vscr_zero[lane] = acc_z;
        vscr_shift[lane] = acc_s;
        vscr_match[lane] = acc_m;
        workgroupBarrier();

        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (lane < s) {
                vscr_zero[lane] = vscr_zero[lane] + vscr_zero[lane + s];
                vscr_shift[lane] = vscr_shift[lane] + vscr_shift[lane + s];
                vscr_match[lane] = vscr_match[lane] + vscr_match[lane + s];
            }
            workgroupBarrier();
        }
        if (lane == 0u) {
            let base = out_base + band * 3u;
            scroll_out[base] = vscr_zero[0];
            scroll_out[base + 1u] = vscr_shift[0];
            scroll_out[base + 2u] = vscr_match[0];
        }
        workgroupBarrier();
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Per-Tile MV Skip, 1/2-Pel 2D Motion Search, & Sparse Tile Extract
// ---------------------------------------------------------------------------

struct VramPrepParams {
    fb_w: u32,
    fb_h: u32,
    num_cmds: u32,
    scale: u32,
    frame_dx: i32,
    frame_dy: i32,
    has_frame_mv: u32,
    mode: u32,
    prev_crop_x: u32,
    prev_crop_y: u32,
    prev_pixel_flags: u32,
    // The rows kept of what scrolled out of sight: how many there are, and which belongs to the
    // top of the frame.
    kept_rows: u32,
    kept_row: u32,
    // How far off a colour may be in them, for a tile that would be sent exactly and for others.
    kept_error: u32,
    kept_error_lossy: u32,
    _pad: u32,
}

struct VramTileCmd {
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    flags: u32,
    batch_idx: u32,
    extract_idx: u32,
    q_word_offset: u32,
}

struct VramTileDesc {
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    pred_x: u32,
    pred_y: u32,
    pred_from_prev: u32,
    use_inter: u32,
}

@group(0) @binding(0) var<uniform> prep_params: VramPrepParams;
@group(0) @binding(1) var<storage, read> prep_cmds: array<VramTileCmd>;
@group(0) @binding(2) var<storage, read> prep_cur_bgra: array<u32>;
@group(0) @binding(3) var<storage, read> prep_prev_ref_bgra: array<u32>;
@group(0) @binding(4) var<storage, read_write> prep_ref_bgra: array<u32>;
@group(0) @binding(5) var<storage, read_write> prep_descs: array<VramTileDesc>;
@group(0) @binding(6) var<storage, read_write> prep_mv_results: array<u32>;
@group(0) @binding(7) var<storage, read_write> prep_extract_out: array<u32>;
// The previous frame as the app drew it.
@group(0) @binding(8) var prep_prev_tex: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> prep_kept: array<u32>;

var<workgroup> wg_mv_diff: atomic<u32>;
var<workgroup> wg_sad_acc: array<u32, 64>;
var<workgroup> wg_sad_acc2: array<u32, 64>;
// Sums of 8 rows of one column: blue and green packed, red.
var<workgroup> wg_col_sums: array<vec2<i32>, 512>;
// The least and greatest green of the same pixels: now, and in the moved reference.
var<workgroup> wg_col_ranges: array<vec4<u32>, 512>;
var<workgroup> wg_is_skip: u32;
// The part of a tile that the moved frame lacks: left, top, right and bottom.
var<workgroup> wg_new_part: array<atomic<u32>, 4>;
// For each row of a tile, a bit whether it moved with the frame, stayed, or is among those kept
// (two words each); then the same rows again, if they are so only nearly.
var<workgroup> wg_known: array<atomic<u32>, 6>;
var<workgroup> wg_nearly: array<atomic<u32>, 6>;

fn first_unset(lo: u32, hi: u32) -> u32 {
    return select(countTrailingZeros(~lo), 32u + countTrailingZeros(~hi), lo == 0xFFFFFFFFu);
}

fn last_unset_end(lo: u32, hi: u32) -> u32 {
    return select(64u - countLeadingZeros(~hi), 32u - countLeadingZeros(~lo), hi == 0xFFFFFFFFu);
}

// The bits `first..end`.
fn row_bits(first: u32, end: u32) -> vec2<u32> {
    let lo = vec2<u32>(min(first, 32u), min(end, 32u));
    let hi = vec2<u32>(max(first, 32u) - 32u, max(end, 32u) - 32u);
    return vec2<u32>(
        insertBits(0u, 0xFFFFFFFFu, lo.x, lo.y - lo.x),
        insertBits(0u, 0xFFFFFFFFu, hi.x, hi.y - hi.x),
    );
}

// The rows of a tile if the upper ones are of kind `above` and the lower ones of kind `below`,
// with only rows kept between them: where those start and end, or 0xFFFFFFFF.
fn known_rows(above: u32, below: u32, th: u32) -> vec2<u32> {
    let first = min(first_unset(atomicLoad(&wg_known[above * 2u]), atomicLoad(&wg_known[above * 2u + 1u])), th);
    let below_from = last_unset_end(atomicLoad(&wg_known[below * 2u]), atomicLoad(&wg_known[below * 2u + 1u]));
    let end = max(first, below_from);
    let kept = vec2<u32>(atomicLoad(&wg_known[4]), atomicLoad(&wg_known[5]));
    if (any((row_bits(first, end) & ~kept) != vec2<u32>(0u, 0u))) {
        return vec2<u32>(0xFFFFFFFFu, 0u);
    }
    return vec2<u32>(first, end);
}

fn nearly(kind: u32, rows: vec2<u32>) -> bool {
    let bits = vec2<u32>(atomicLoad(&wg_nearly[kind * 2u]), atomicLoad(&wg_nearly[kind * 2u + 1u]));
    return any((row_bits(rows.x, rows.y) & bits) != vec2<u32>(0u, 0u));
}

// Whether nothing is drawn within 8 pixels. A trace of something else would stand out there, and
// rounding leaves none so far away.
fn is_plain_around(color: u32, x: u32, y: u32, fb_w: u32, fb_h: u32) -> bool {
    for (var by = max(y, 8u) - 8u; by < min(y + 9u, fb_h); by = by + 1u) {
        for (var bx = max(x, 8u) - 8u; bx <= min(x + 8u, fb_w - 1u); bx = bx + 1u) {
            if (prep_cur_bgra[by * fb_w + bx] != color) {
                return false;
            }
        }
    }
    return true;
}

fn color_error(a: u32, b: u32) -> u32 {
    let d = abs(vec4<i32>(unpack4xU8(a)) - vec4<i32>(unpack4xU8(b)));
    return u32(max(max(d.x, d.y), max(d.z, d.w * 256)));
}

fn sample_hpel_sad_lane(
    sx_h: u32,
    sy_h: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    fb_w: u32,
    lane: u32,
) -> u32 {
    let max_x = tw - 1u;
    let max_y = th - 1u;
    let py = min(4u, max_y) + (lane >> 3u) * 8u;
    let px = min(4u, max_x) + (lane & 7u) * 8u;
    if (py >= th || px >= tw) {
        return 0u;
    }
    let sx = sx_h >> 1u;
    let sy = sy_h >> 1u;
    let hx = sx_h & 1u;
    let hy = sy_h & 1u;

    let dp = prep_cur_bgra[(y0 + py) * fb_w + (x0 + px)];
    let db = i32(dp & 0xFFu);
    let dg = i32((dp >> 8u) & 0xFFu);
    let dr = i32((dp >> 16u) & 0xFFu);

    let p00 = prep_prev_ref_bgra[(sy + py) * fb_w + (sx + px)];
    var sb = i32(p00 & 0xFFu);
    var sg = i32((p00 >> 8u) & 0xFFu);
    var sr = i32((p00 >> 16u) & 0xFFu);

    if (hx != 0u || hy != 0u) {
        let cx1 = min(px + hx, max_x);
        let cy1 = min(py + hy, max_y);
        if (hx == 1u && hy == 0u) {
            let p01 = prep_prev_ref_bgra[(sy + py) * fb_w + (sx + cx1)];
            sb = (sb + i32(p01 & 0xFFu) + 1) >> 1u;
            sg = (sg + i32((p01 >> 8u) & 0xFFu) + 1) >> 1u;
            sr = (sr + i32((p01 >> 16u) & 0xFFu) + 1) >> 1u;
        } else if (hx == 0u && hy == 1u) {
            let p10 = prep_prev_ref_bgra[(sy + cy1) * fb_w + (sx + px)];
            sb = (sb + i32(p10 & 0xFFu) + 1) >> 1u;
            sg = (sg + i32((p10 >> 8u) & 0xFFu) + 1) >> 1u;
            sr = (sr + i32((p10 >> 16u) & 0xFFu) + 1) >> 1u;
        } else {
            let p01 = prep_prev_ref_bgra[(sy + py) * fb_w + (sx + cx1)];
            let p10 = prep_prev_ref_bgra[(sy + cy1) * fb_w + (sx + px)];
            let p11 = prep_prev_ref_bgra[(sy + cy1) * fb_w + (sx + cx1)];
            sb = (sb + i32(p01 & 0xFFu) + i32(p10 & 0xFFu) + i32(p11 & 0xFFu) + 2) >> 2u;
            sg = (sg + i32((p01 >> 8u) & 0xFFu) + i32((p10 >> 8u) & 0xFFu) + i32((p11 >> 8u) & 0xFFu) + 2) >> 2u;
            sr = (sr + i32((p01 >> 16u) & 0xFFu) + i32((p10 >> 16u) & 0xFFu) + i32((p11 >> 16u) & 0xFFu) + 2) >> 2u;
        }
    }
    return u32(abs(sb - db) + abs(sg - dg) + abs(sr - dr));
}

@compute @workgroup_size(64, 1, 1)
fn prepare_vram_tile_mvs(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cmd_idx = wid.x;
    if (cmd_idx >= prep_params.num_cmds) {
        return;
    }
    let cmd = prep_cmds[cmd_idx];
    let lane = lid.x;
    let fb_w = prep_params.fb_w;
    let fb_h = prep_params.fb_h;
    let wants_lossy = (cmd.flags & 1u) != 0u;
    let is_opaque = (cmd.flags & 2u) != 0u;
    let is_solid = (cmd.flags & 4u) != 0u;
    let intra_only = (cmd.flags & 8u) != 0u;
    let is_scc = (cmd.flags & 16u) != 0u;
    let no_mv_skip = (cmd.flags & 64u) != 0u;
    let is_gpu_lossy = cmd.batch_idx != 0xFFFFFFFFu;
    // A lossy reference never matches the frame. What the app drew does if it only moved, and then
    // coding it again could only repeat the error that is there: every frame of a scroll did that
    // for all photos on the page. A pause makes them exact.
    let check_source = (prep_params.mode & 4u) != 0u && (cmd.flags & 512u) == 0u;
    // The reference buffers were swapped: `prep_ref_bgra` holds nothing of use yet, and every
    // tile of the frame must be written to it from `prep_prev_ref_bgra` or the new frame.
    let swapped = (prep_params.mode & 2u) != 0u;

    if ((cmd.flags & 128u) != 0u) {
        if (lane < cmd.tw) {
            let base = cmd.y0 * fb_w + cmd.x0 + lane;
            for (var py = 0u; py < cmd.th; py = py + 1u) {
                prep_ref_bgra[base + py * fb_w] = prep_prev_ref_bgra[base + py * fb_w];
            }
        }
        return;
    }

    if (lane == 0u) {
        atomicStore(&wg_mv_diff, 0u);
        wg_is_skip = 0u;
    }
    workgroupBarrier();

    var mv_in_bounds = false;
    var mv_sx = 0u;
    var mv_sy = 0u;
    if (prep_params.has_frame_mv != 0u && !no_mv_skip) {
        let sx_i = i32(cmd.x0) - prep_params.frame_dx;
        let sy_i = i32(cmd.y0) - prep_params.frame_dy;
        if (sx_i >= 0 && sy_i >= 0 && u32(sx_i) + cmd.tw <= fb_w && u32(sy_i) + cmd.th <= fb_h) {
            mv_in_bounds = true;
            mv_sx = u32(sx_i);
            mv_sy = u32(sy_i);
        }
    }

    // Subpixel-AA tolerant near MV-skip preserves crisp scrolled text/UI (`is_scc`) without
    // discarding non-SCC lossy video/photo tiles (which can leave stale high-error 64x64 squares).
    let allow_near = !intra_only && is_opaque && (!is_gpu_lossy || is_scc);
    // As in `ingest_and_scan_vram`, adjacent lanes walk adjacent pixels down the rows so buffer
    // accesses coalesce; one row per lane made this kernel several times slower. One walk compares
    // for both kinds of skip and already moves the tile, as most tiles of a scroll are skipped: in
    // a swapped reference, whatever else happens to the tile replaces all of it.
    var mv_sad = 0u;
    var skip_zero_sad = 0u;
    if (mv_in_bounds && lane < cmd.tw) {
        let s_base = mv_sy * fb_w + mv_sx + lane;
        let d_base = cmd.y0 * fb_w + cmd.x0 + lane;
        var diff = 0u;
        var sum_db = 0;
        var sum_dg = 0;
        var sum_dr = 0;
        var ranges = vec4<u32>(255u, 0u, 255u, 0u);
        for (var py = 0u; py < cmd.th; py = py + 1u) {
            let d_idx = d_base + py * fb_w;
            let cp = prep_cur_bgra[d_idx];
            let sp = prep_prev_ref_bgra[s_base + py * fb_w];
            if (swapped) {
                prep_ref_bgra[d_idx] = sp;
            }
            if (check_source && (diff & 4u) == 0u) {
                let c = textureLoad(
                    prep_prev_tex,
                    vec2<i32>(
                        i32(prep_params.prev_crop_x + mv_sx + lane),
                        i32(prep_params.prev_crop_y + mv_sy + py),
                    ),
                    0,
                );
                if (pack_bgra(c, prep_params.prev_pixel_flags) != cp) {
                    diff = diff | 4u;
                }
            }
            if (cp != sp) {
                diff = diff | 1u;
                if (!allow_near && !swapped && (!check_source || (diff & 4u) != 0u)) {
                    break;
                }
            }
            if (allow_near) {
                let zp = prep_prev_ref_bgra[d_idx];
                if ((cp >> 24u) != (sp >> 24u)) {
                    diff = diff | 2u;
                }
                let cb = i32(cp & 0xFFu);
                let cg = i32((cp >> 8u) & 0xFFu);
                let cr = i32((cp >> 16u) & 0xFFu);
                let db = cb - i32(sp & 0xFFu);
                let dg = cg - i32((sp >> 8u) & 0xFFu);
                let dr = cr - i32((sp >> 16u) & 0xFFu);
                let green = vec2<u32>((cp >> 8u) & 0xFFu, (sp >> 8u) & 0xFFu);
                ranges = vec4<u32>(
                    min(ranges.x, green.x), max(ranges.y, green.x),
                    min(ranges.z, green.y), max(ranges.w, green.y),
                );
                sum_db = sum_db + db;
                sum_dg = sum_dg + dg;
                sum_dr = sum_dr + dr;
                mv_sad = mv_sad + u32(abs(db) + abs(dg) + abs(dr));
                skip_zero_sad = skip_zero_sad
                    + u32(abs(cb - i32(zp & 0xFFu))
                        + abs(cg - i32((zp >> 8u) & 0xFFu))
                        + abs(cr - i32((zp >> 16u) & 0xFFu)));
                if ((py & 7u) == 7u || py + 1u == cmd.th) {
                    wg_col_sums[(py & 56u) * 8u + lane] =
                        vec2<i32>((sum_db + 2048) | ((sum_dg + 2048) << 12u), sum_dr);
                    wg_col_ranges[(py & 56u) * 8u + lane] = ranges;
                    sum_db = 0;
                    sum_dg = 0;
                    sum_dr = 0;
                    ranges = vec4<u32>(255u, 0u, 255u, 0u);
                }
            }
        }
        if (diff != 0u) {
            atomicOr(&wg_mv_diff, diff);
        }
    }
    workgroupBarrier();

    let mv_diff = atomicLoad(&wg_mv_diff);
    let exact_skip = mv_in_bounds && (mv_diff & 1u) == 0u;
    var near_skip = mv_in_bounds && !exact_skip && check_source && (mv_diff & 4u) == 0u;
    // A tile where a scroll brings back what it took out of sight, or beside something that stays.
    // Its rows are told apart one by one: such a tile is rarely as high as what comes back.
    // This is before the looser test below, which may miss a thin line at the edge of what stays.
    let may_be_known = !exact_skip && !near_skip && (cmd.flags & 2048u) != 0u;
    if (may_be_known && prep_params.has_frame_mv != 0u) {
        if (lane == 0u) {
            for (var i = 0u; i < 6u; i = i + 1u) {
                atomicStore(&wg_known[i], 0xFFFFFFFFu);
                atomicStore(&wg_nearly[i], 0u);
            }
        }
        workgroupBarrier();
        let sx = i32(cmd.x0 + lane) - prep_params.frame_dx;
        let has_column = lane < cmd.tw && sx >= 0 && sx < i32(fb_w);
        let max_error = select(prep_params.kept_error, prep_params.kept_error_lossy, is_gpu_lossy);
        var known = array<vec2<u32>, 3>();
        var near = array<vec2<u32>, 3>();
        for (var py = 0u; lane < cmd.tw && py < cmd.th; py = py + 1u) {
            let d_idx = (cmd.y0 + py) * fb_w + cmd.x0 + lane;
            let cp = prep_cur_bgra[d_idx];
            let word = py >> 5u;
            let bit = 1u << (py & 31u);
            for (var kind = 0u; kind < 2u; kind = kind + 1u) {
                let from_x = select(i32(cmd.x0 + lane), sx, kind == 0u);
                let from_y = i32(cmd.y0 + py) - select(0, prep_params.frame_dy, kind == 0u);
                if (!has_column || from_y < 0 || from_y >= i32(fb_h)) {
                    continue;
                }
                let shown = prep_prev_ref_bgra[u32(from_y) * fb_w + u32(from_x)];
                if (shown == cp) {
                    known[kind][word] |= bit;
                } else if (check_source && (kind == 0u || color_error(shown, cp) <= max_error)) {
                    // A tile that nearly moved may have left traces, which must not stay in place.
                    let c = textureLoad(
                        prep_prev_tex,
                        vec2<i32>(
                            i32(prep_params.prev_crop_x) + from_x,
                            i32(prep_params.prev_crop_y) + from_y,
                        ),
                        0,
                    );
                    if (pack_bgra(c, prep_params.prev_pixel_flags) == cp) {
                        known[kind][word] |= bit;
                        near[kind][word] |= bit;
                    }
                }
            }
            if (prep_params.kept_rows != 0u) {
                let row = (prep_params.kept_row + cmd.y0 + py) % prep_params.kept_rows;
                let kept = prep_kept[row * fb_w + cmd.x0 + lane];
                if (kept == cp) {
                    known[2][word] |= bit;
                } else if (color_error(kept, cp) <= max_error) {
                    known[2][word] |= bit;
                    near[2][word] |= bit;
                }
            }
        }
        if (lane < cmd.tw) {
            let rows = row_bits(0u, cmd.th);
            for (var i = 0u; i < 6u; i = i + 1u) {
                atomicAnd(&wg_known[i], known[i >> 1u][i & 1u] | ~rows[i & 1u]);
                atomicOr(&wg_nearly[i], near[i >> 1u][i & 1u]);
            }
        }
        workgroupBarrier();
        // What stays is where the scroll brings something in, or else where it takes it out.
        var moved_above = prep_params.frame_dy < 0;
        var rows = known_rows(select(1u, 0u, moved_above), select(0u, 1u, moved_above), cmd.th);
        if (rows.x > 64u) {
            moved_above = !moved_above;
            rows = known_rows(select(1u, 0u, moved_above), select(0u, 1u, moved_above), cmd.th);
        }
        if (rows.x <= 64u && nearly(2u, rows)) {
            // Rounding leaves the mean of an 8x8 block as it was, and a coarse quantiser nearly so,
            // however far off single pixels are. If that differs, so does what was drawn, such as a
            // pale highlight, or the title of a header that the row was under when it left.
            let px0 = (lane & 7u) * 8u;
            let px_end = min(px0 + 8u, cmd.tw);
            let py0 = max(lane & 56u, rows.x);
            let py_end = min((lane & 56u) + 8u, rows.y);
            var sum = vec3<i32>(0, 0, 0);
            var count = 0u;
            for (var py = py0; py < py_end; py = py + 1u) {
                let row = (prep_params.kept_row + cmd.y0 + py) % prep_params.kept_rows;
                for (var px = px0; px < px_end; px = px + 1u) {
                    let cp = prep_cur_bgra[(cmd.y0 + py) * fb_w + cmd.x0 + px];
                    let kept = prep_kept[row * fb_w + cmd.x0 + px];
                    sum = sum + vec3<i32>(unpack4xU8(cp).xyz) - vec3<i32>(unpack4xU8(kept).xyz);
                    count = count + 1u;
                    if (color_error(kept, cp) > 4u
                        && is_plain_around(cp, cmd.x0 + px, cmd.y0 + py, fb_w, fb_h))
                    {
                        atomicOr(&wg_mv_diff, 16u);
                        break;
                    }
                }
            }
            // At most as far off as a tile that nearly moved.
            let limit = i32(max(count, 8u) * min(max_error, 42u));
            if (any(abs(sum) * 3 > vec3<i32>(limit))) {
                atomicOr(&wg_mv_diff, 16u);
            }
        }
        workgroupBarrier();
        if (rows.x <= 64u && (atomicLoad(&wg_mv_diff) & 16u) == 0u) {
            for (var py = 0u; lane < cmd.tw && py < cmd.th; py = py + 1u) {
                let d_idx = (cmd.y0 + py) * fb_w + cmd.x0 + lane;
                if (py >= rows.x && py < rows.y) {
                    let row = (prep_params.kept_row + cmd.y0 + py) % prep_params.kept_rows;
                    prep_ref_bgra[d_idx] = prep_kept[row * fb_w + cmd.x0 + lane];
                } else if ((py < rows.x) == moved_above) {
                    let sy = u32(i32(cmd.y0 + py) - prep_params.frame_dy);
                    prep_ref_bgra[d_idx] = prep_prev_ref_bgra[sy * fb_w + u32(sx)];
                } else {
                    prep_ref_bgra[d_idx] = prep_prev_ref_bgra[d_idx];
                }
            }
            if (lane == 0u) {
                let above = vec2<u32>(0u, rows.x);
                let below = vec2<u32>(rows.y, cmd.th);
                let is_near = nearly(2u, rows)
                    || nearly(0u, select(below, above, moved_above))
                    || nearly(1u, select(above, below, moved_above));
                prep_mv_results[cmd_idx] = 0x20000000u | select(0u, 0x40000000u, is_near)
                    | rows.x | select(0u, 128u, moved_above) | (rows.y << 8u);
                if (is_gpu_lossy) {
                    prep_descs[cmd.batch_idx] = VramTileDesc(
                        cmd.x0, cmd.y0, cmd.tw, cmd.th,
                        cmd.x0 * 2u, cmd.y0 * 2u, 0u, 0xFFFFFFFFu,
                    );
                }
            }
            return;
        }
    }
    workgroupBarrier();

    if (mv_in_bounds && !exact_skip && !near_skip && allow_near) {
        // No 8x8 block may differ much on average, or be plain now and not before, or a thin line
        // that is gone would stay. Limits as in `tile_near_matches_shifted`.
        let px0 = (lane & 7u) * 8u;
        let py0 = lane & 56u;
        if (px0 < cmd.tw && py0 < cmd.th) {
            let px_end = min(px0 + 8u, cmd.tw);
            let blk_px = (px_end - px0) * (min(py0 + 8u, cmd.th) - py0);
            var sum = vec3<i32>(0, 0, 0);
            var ranges = vec4<u32>(255u, 0u, 255u, 0u);
            for (var px = px0; px < px_end; px = px + 1u) {
                let c = wg_col_sums[py0 * 8u + px];
                sum = sum + vec3<i32>((c.x & 4095) - 2048, (c.x >> 12u) - 2048, c.y);
                let r = wg_col_ranges[py0 * 8u + px];
                ranges = vec4<u32>(
                    min(ranges.x, r.x), max(ranges.y, r.y),
                    min(ranges.z, r.z), max(ranges.w, r.w),
                );
            }
            var old_shows = ranges.y - ranges.x <= 2u && ranges.w - ranges.z > 32u;
            if (old_shows) {
                // Unless it is the soft edge of a letter, which may come from the next block.
                let x = cmd.x0 + px0;
                let y = cmd.y0 + py0;
                for (var by = max(y, 1u) - 1u; by < min(y + 9u, fb_h); by = by + 1u) {
                    for (var bx = max(x, 1u) - 1u; bx < min(x + 9u, fb_w); bx = bx + 1u) {
                        let green = (prep_cur_bgra[by * fb_w + bx] >> 8u) & 0xFFu;
                        old_shows = old_shows && green <= ranges.x + 2u && green + 2u >= ranges.x;
                    }
                }
            }
            if (any(abs(sum) > vec3<i32>(i32(blk_px) * 14)) || old_shows) {
                atomicOr(&wg_mv_diff, 2u);
            }
        }
        wg_sad_acc[lane] = mv_sad;
        wg_sad_acc2[lane] = skip_zero_sad;
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (lane < s) {
                wg_sad_acc[lane] = wg_sad_acc[lane] + wg_sad_acc[lane + s];
                wg_sad_acc2[lane] = wg_sad_acc2[lane] + wg_sad_acc2[lane + s];
            }
            workgroupBarrier();
        }
        let total_mv_sad = wg_sad_acc[0];
        let total_zero_sad = wg_sad_acc2[0];
        let total_px = cmd.tw * cmd.th;
        near_skip = (atomicLoad(&wg_mv_diff) & 2u) == 0u
            && total_mv_sad <= total_px * 36u
            && total_mv_sad * 3u < total_zero_sad;
        workgroupBarrier();
    }

    if (exact_skip || near_skip) {
        if (lane < cmd.tw && !swapped) {
            let s_base = mv_sy * fb_w + mv_sx + lane;
            let d_base = cmd.y0 * fb_w + cmd.x0 + lane;
            for (var py = 0u; py < cmd.th; py = py + 1u) {
                prep_ref_bgra[d_base + py * fb_w] = prep_prev_ref_bgra[s_base + py * fb_w];
            }
        }
        if (lane == 0u) {
            prep_mv_results[cmd_idx] = select(0x80000000u, 0xC0000000u, near_skip);
            if (is_gpu_lossy) {
                prep_descs[cmd.batch_idx] = VramTileDesc(
                    cmd.x0, cmd.y0, cmd.tw, cmd.th,
                    cmd.x0 * 2u, cmd.y0 * 2u, 0u, 0xFFFFFFFFu,
                );
            }
            wg_is_skip = 1u;
        }
    }
    workgroupBarrier();
    if (wg_is_skip != 0u) {
        return;
    }

    // Of a tile at the edge where a scroll brings in new content, only that content is sent.
    let is_partly_moved = (cmd.flags & 1024u) != 0u && prep_params.has_frame_mv != 0u;
    if (is_partly_moved) {
        if (lane == 0u) {
            atomicStore(&wg_new_part[0], 64u);
            atomicStore(&wg_new_part[1], 64u);
            atomicStore(&wg_new_part[2], 0u);
            atomicStore(&wg_new_part[3], 0u);
        }
        workgroupBarrier();
        let sx = i32(cmd.x0 + lane) - prep_params.frame_dx;
        let has_column = lane < cmd.tw && sx >= 0 && sx < i32(fb_w);
        var top = 64u;
        var bottom = 0u;
        for (var py = 0u; lane < cmd.tw && py < cmd.th; py = py + 1u) {
            let sy = i32(cmd.y0 + py) - prep_params.frame_dy;
            var is_known = false;
            if (has_column && sy >= 0 && sy < i32(fb_h)) {
                let cp = prep_cur_bgra[(cmd.y0 + py) * fb_w + cmd.x0 + lane];
                is_known = cp == prep_prev_ref_bgra[u32(sy) * fb_w + u32(sx)];
                if (!is_known && check_source) {
                    let c = textureLoad(
                        prep_prev_tex,
                        vec2<i32>(
                            i32(prep_params.prev_crop_x) + sx,
                            i32(prep_params.prev_crop_y) + sy,
                        ),
                        0,
                    );
                    is_known = pack_bgra(c, prep_params.prev_pixel_flags) == cp;
                    if (is_known) {
                        atomicOr(&wg_mv_diff, 8u);
                    }
                }
            }
            if (!is_known) {
                top = min(top, py);
                bottom = py + 1u;
            }
        }
        if (top < bottom) {
            atomicMin(&wg_new_part[0], lane);
            atomicMin(&wg_new_part[1], top);
            atomicMax(&wg_new_part[2], lane + 1u);
            atomicMax(&wg_new_part[3], bottom);
        }
        workgroupBarrier();
        // At least one pixel.
        let x0 = min(atomicLoad(&wg_new_part[0]), cmd.tw - 1u);
        let y0 = min(atomicLoad(&wg_new_part[1]), cmd.th - 1u);
        let x1 = max(atomicLoad(&wg_new_part[2]), x0 + 1u);
        let y1 = max(atomicLoad(&wg_new_part[3]), y0 + 1u);
        for (var py = 0u; lane < cmd.tw && py < cmd.th; py = py + 1u) {
            let d_idx = (cmd.y0 + py) * fb_w + cmd.x0 + lane;
            if (lane >= x0 && lane < x1 && py >= y0 && py < y1) {
                prep_ref_bgra[d_idx] = prep_cur_bgra[d_idx];
            } else {
                let sy = u32(i32(cmd.y0 + py) - prep_params.frame_dy);
                prep_ref_bgra[d_idx] = prep_prev_ref_bgra[sy * fb_w + u32(sx)];
            }
        }
        if (lane == 0u) {
            let near = select(0u, 0x40000000u, (atomicLoad(&wg_mv_diff) & 8u) != 0u);
            prep_mv_results[cmd_idx] =
                near | x0 | (y0 << 6u) | ((x1 - x0 - 1u) << 12u) | ((y1 - y0 - 1u) << 18u);
        }
    }

    var pred_x_h = cmd.x0 * 2u;
    var pred_y_h = cmd.y0 * 2u;
    var pred_from_prev = select(0u, 1u, swapped);
    var mv_res = 0u;

    // Frame-scroll MV vs Zero-MV check for lossy opaque tiles
    if (is_gpu_lossy && mv_in_bounds) {
        var my_mv_sad = 0u;
        var my_zero_sad = 0u;
        if (lane < cmd.tw && (lane & 3u) == 0u) {
            let s_col = mv_sy * fb_w + mv_sx + lane;
            let z_col = cmd.y0 * fb_w + cmd.x0 + lane;
            for (var py = 0u; py < cmd.th; py = py + 2u) {
                let cp = prep_cur_bgra[z_col + py * fb_w];
                let sp = prep_prev_ref_bgra[s_col + py * fb_w];
                let zp = prep_prev_ref_bgra[z_col + py * fb_w];
                let cb = i32(cp & 0xFFu); let cg = i32((cp >> 8u) & 0xFFu); let cr = i32((cp >> 16u) & 0xFFu);
                my_mv_sad = my_mv_sad + u32(abs(i32(sp & 0xFFu) - cb) + abs(i32((sp >> 8u) & 0xFFu) - cg) + abs(i32((sp >> 16u) & 0xFFu) - cr));
                my_zero_sad = my_zero_sad + u32(abs(i32(zp & 0xFFu) - cb) + abs(i32((zp >> 8u) & 0xFFu) - cg) + abs(i32((zp >> 16u) & 0xFFu) - cr));
            }
        }
        wg_sad_acc[lane] = my_mv_sad;
        wg_sad_acc2[lane] = my_zero_sad;
    } else {
        wg_sad_acc[lane] = 0u;
        wg_sad_acc2[lane] = 0u;
    }
    workgroupBarrier();

    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            wg_sad_acc[lane] = wg_sad_acc[lane] + wg_sad_acc[lane + s];
            wg_sad_acc2[lane] = wg_sad_acc2[lane] + wg_sad_acc2[lane + s];
        }
        workgroupBarrier();
    }
    // Every lane must read the reduced totals before any lane reuses `wg_sad_acc`
    // (implementations that don't run all 64 lanes in lockstep, e.g. lavapipe, race here).
    let frame_mv_sad = wg_sad_acc[0];
    let frame_zero_sad = wg_sad_acc2[0];
    workgroupBarrier();

    if (is_gpu_lossy && mv_in_bounds && frame_mv_sad < frame_zero_sad) {
        pred_x_h = mv_sx * 2u;
        pred_y_h = mv_sy * 2u;
        pred_from_prev = 1u;
        mv_res = 64u; // MODE_FLAG_MV = 1 << 6
    }

    // Parallel 2D logarithmic diamond + 1/2-pel motion estimation
    let do_local_mv = is_gpu_lossy && (prep_params.has_frame_mv == 0u) && ((prep_params.mode & 1u) != 0u);
    if (do_local_mv) {
        wg_sad_acc[lane] = sample_hpel_sad_lane(cmd.x0 * 2u, cmd.y0 * 2u, cmd.x0, cmd.y0, cmd.tw, cmd.th, fb_w, lane);
    }
    workgroupBarrier();
    if (do_local_mv) {
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (lane < s) {
                wg_sad_acc[lane] = wg_sad_acc[lane] + wg_sad_acc[lane + s];
            }
            workgroupBarrier();
        }
    }
    let zero_sad = wg_sad_acc[0];
    workgroupBarrier();
    var best_sad = zero_sad;
    var best_int_dx: i32 = 0;
    var best_int_dy: i32 = 0;
    var best_dx_h: i32 = 0;
    var best_dy_h: i32 = 0;

    if (do_local_mv && zero_sad >= 384u) {
        // Test temporal/spatial neighbor MV seed packed in `cmd.flags` bits 16..31 (`i8` half-pel).
        let raw_sx = (cmd.flags >> 16u) & 0xFFu;
        let raw_sy = (cmd.flags >> 24u) & 0xFFu;
        var seed_dx_h = select(i32(raw_sx), i32(raw_sx) - 256, raw_sx >= 128u);
        var seed_dy_h = select(i32(raw_sy), i32(raw_sy) - 256, raw_sy >= 128u);
        if (prep_params.scale > 1u) {
            // Align odd half-pel seeds to integer pixels when Half/Quarter-Res truncates `pred >> 1`.
            seed_dx_h = (seed_dx_h / 2) * 2;
            seed_dy_h = (seed_dy_h / 2) * 2;
        }
        let seed_sx_h = i32(cmd.x0) * 2 - seed_dx_h;
        let seed_sy_h = i32(cmd.y0) * 2 - seed_dy_h;
        let seed_valid = (seed_dx_h != 0 || seed_dy_h != 0)
            && abs(seed_dx_h) <= 48
            && abs(seed_dy_h) <= 48
            && seed_sx_h >= 0
            && seed_sy_h >= 0
            && (u32(seed_sx_h) >> 1u) + cmd.tw <= fb_w
            && (u32(seed_sy_h) >> 1u) + cmd.th <= fb_h;
        if (seed_valid) {
            wg_sad_acc[lane] = sample_hpel_sad_lane(u32(seed_sx_h), u32(seed_sy_h), cmd.x0, cmd.y0, cmd.tw, cmd.th, fb_w, lane);
        } else {
            wg_sad_acc[lane] = 0x0FFFFFFFu;
        }
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (lane < s) {
                wg_sad_acc[lane] = wg_sad_acc[lane] + wg_sad_acc[lane + s];
            }
            workgroupBarrier();
        }
        let seed_sad = wg_sad_acc[0];
        workgroupBarrier();
        if (seed_valid && seed_sad < best_sad) {
            best_sad = seed_sad;
            best_int_dx = seed_dx_h / 2;
            best_int_dy = seed_dy_h / 2;
            best_dx_h = seed_dx_h;
            best_dy_h = seed_dy_h;
        }

        let steps = array<i32, 4>(8, 4, 2, 1);
        let dirs_x = array<i32, 8>(-1, 1, 0, 0, -1, 1, -1, 1);
        let dirs_y = array<i32, 8>(0, 0, -1, 1, -1, -1, 1, 1);

        for (var st_idx = 0u; st_idx < 4u; st_idx = st_idx + 1u) {
            let step = steps[st_idx];
            let skip_step = (best_sad * 5u <= zero_sad) && (step >= 4);
            let cx = best_int_dx;
            let cy = best_int_dy;
            for (var d = 0u; d < 8u; d = d + 1u) {
                let ndx = cx + dirs_x[d] * step;
                let ndy = cy + dirs_y[d] * step;
                let dx_h = ndx * 2;
                let dy_h = ndy * 2;
                let sx_h = i32(cmd.x0) * 2 - dx_h;
                let sy_h = i32(cmd.y0) * 2 - dy_h;
                let valid = !skip_step
                    && abs(ndx) <= 24
                    && abs(ndy) <= 24
                    && sx_h >= 0
                    && sy_h >= 0
                    && (u32(sx_h) >> 1u) + cmd.tw <= fb_w
                    && (u32(sy_h) >> 1u) + cmd.th <= fb_h;
                if (valid) {
                    wg_sad_acc[lane] = sample_hpel_sad_lane(u32(sx_h), u32(sy_h), cmd.x0, cmd.y0, cmd.tw, cmd.th, fb_w, lane);
                } else {
                    wg_sad_acc[lane] = 0x0FFFFFFFu;
                }
                workgroupBarrier();
                for (var s = 32u; s > 0u; s = s >> 1u) {
                    if (lane < s) {
                        wg_sad_acc[lane] = wg_sad_acc[lane] + wg_sad_acc[lane + s];
                    }
                    workgroupBarrier();
                }
                let cand_sad = wg_sad_acc[0];
                workgroupBarrier();
                if (valid && cand_sad < best_sad) {
                    best_sad = cand_sad;
                    best_int_dx = ndx;
                    best_int_dy = ndy;
                    best_dx_h = dx_h;
                    best_dy_h = dy_h;
                }
            }
        }

        // Half-pel refinement when encoding at full resolution (`scale == 1`)
        if (prep_params.scale == 1u) {
            let cx_h = best_dx_h;
            let cy_h = best_dy_h;
            for (var d = 0u; d < 8u; d = d + 1u) {
                let nhx = cx_h + dirs_x[d];
                let nhy = cy_h + dirs_y[d];
                let sx_h = i32(cmd.x0) * 2 - nhx;
                let sy_h = i32(cmd.y0) * 2 - nhy;
                let valid = abs(nhx) <= 48
                    && abs(nhy) <= 48
                    && sx_h >= 0
                    && sy_h >= 0
                    && (u32(sx_h) >> 1u) + cmd.tw <= fb_w
                    && (u32(sy_h) >> 1u) + cmd.th <= fb_h;
                if (valid) {
                    wg_sad_acc[lane] = sample_hpel_sad_lane(u32(sx_h), u32(sy_h), cmd.x0, cmd.y0, cmd.tw, cmd.th, fb_w, lane);
                } else {
                    wg_sad_acc[lane] = 0x0FFFFFFFu;
                }
                workgroupBarrier();
                for (var s = 32u; s > 0u; s = s >> 1u) {
                    if (lane < s) {
                        wg_sad_acc[lane] = wg_sad_acc[lane] + wg_sad_acc[lane + s];
                    }
                    workgroupBarrier();
                }
                let cand_sad = wg_sad_acc[0];
                workgroupBarrier();
                if (valid && cand_sad < best_sad) {
                    best_sad = cand_sad;
                    best_dx_h = nhx;
                    best_dy_h = nhy;
                }
            }
        }

        if ((best_dx_h != 0 || best_dy_h != 0) && best_sad * 10u <= zero_sad * 8u) {
            pred_x_h = u32(i32(cmd.x0) * 2 - best_dx_h);
            pred_y_h = u32(i32(cmd.y0) * 2 - best_dy_h);
            pred_from_prev = 1u;
            let ldx_u8 = u32(best_dx_h) & 0xFFu;
            let ldy_u8 = u32(best_dy_h) & 0xFFu;
            mv_res = 32u | (ldx_u8 << 8u) | (ldy_u8 << 16u); // MODE_FLAG_LOCAL_MV = 1 << 5
        }
    }

    if (lane == 0u && !is_partly_moved) {
        prep_mv_results[cmd_idx] = mv_res;
        if (is_gpu_lossy) {
            let scc_dct_bit = select(0u, 2u, is_scc && prep_params.scale <= 2u);
            let force_fullres_bit = select(0u, 4u, (cmd.flags & 32u) != 0u);
            prep_descs[cmd.batch_idx] = VramTileDesc(
                cmd.x0, cmd.y0, cmd.tw, cmd.th,
                pred_x_h, pred_y_h, pred_from_prev | (cmd.q_word_offset << 1u),
                select(1u, 0u, intra_only) | scc_dct_bit | force_fullres_bit,
            );
        }
    }

    // Solid lossless UI tiles update `ref_bgra` directly in VRAM with 0 PCIe readback!
    if (!wants_lossy && is_solid) {
        if (lane < cmd.tw) {
            let base = cmd.y0 * fb_w + cmd.x0 + lane;
            for (var py = 0u; py < cmd.th; py = py + 1u) {
                prep_ref_bgra[base + py * fb_w] = prep_cur_bgra[base + py * fb_w];
            }
        }
    } else if (cmd.extract_idx != 0xFFFFFFFFu) {
        // Pack `(cur_tile, ref_tile)` into `prep_extract_out` (8192 u32s per extracted tile)
        let out_base = cmd.extract_idx * 8192u;
        for (var i = lane; i < 4096u; i = i + 64u) {
            let py = i >> 6u;
            let px = i & 63u;
            if (py < cmd.th && px < cmd.tw) {
                let fb_idx = (cmd.y0 + py) * fb_w + (cmd.x0 + px);
                let cp = prep_cur_bgra[fb_idx];
                var rp = 0u;
                // What the client shows there now.
                if (swapped || is_partly_moved) {
                    rp = prep_prev_ref_bgra[fb_idx];
                } else {
                    rp = prep_ref_bgra[fb_idx];
                }
                prep_extract_out[out_base + i] = cp;
                prep_extract_out[out_base + 4096u + i] = rp;
                if (is_partly_moved) {
                    // The reference is complete.
                } else if (!wants_lossy) {
                    prep_ref_bgra[fb_idx] = cp;
                } else if (swapped) {
                    prep_ref_bgra[fb_idx] = rp;
                }
            } else {
                prep_extract_out[out_base + i] = 0u;
                prep_extract_out[out_base + 4096u + i] = 0u;
            }
        }
    } else if (swapped && !is_gpu_lossy) {
        // Only the move was wanted, and it did not match: the reference stays as it was.
        if (lane < cmd.tw) {
            let base = cmd.y0 * fb_w + cmd.x0 + lane;
            for (var py = 0u; py < cmd.th; py = py + 1u) {
                prep_ref_bgra[base + py * fb_w] = prep_prev_ref_bgra[base + py * fb_w];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Unified VRAM Tile Encoder (Full-Res 1x, Half-Res 2x, Quarter-Res 4x)
// Reconstructs BGRA directly into `vram_ref_bgra` in VRAM!
// ---------------------------------------------------------------------------

struct VramBatchParams {
    fb_w: u32,
    fb_h: u32,
    num_tiles: u32,
    scale: u32,
    luma_q: array<vec4<i32>, 16>,
    chroma_q: array<vec4<i32>, 16>,
}

@group(0) @binding(0) var<uniform> vtb_params: VramBatchParams;
@group(0) @binding(1) var<storage, read> vtb_descs: array<VramTileDesc>;
@group(0) @binding(2) var<storage, read> vtb_cur_bgra: array<u32>;
@group(0) @binding(3) var<storage, read> vtb_prev_ref_bgra: array<u32>;
@group(0) @binding(4) var<storage, read_write> vtb_qblocks: array<i32>;
@group(0) @binding(5) var<storage, read_write> vtb_ref_bgra: array<u32>;

var<workgroup> vwg_y_packed: array<i32, 4096>;
var<workgroup> vwg_c_packed: array<u32, 1024>;
var<workgroup> vwg_inter_sum: array<i32, 64>;
var<workgroup> vwg_inter_sad: array<i32, 64>;
var<workgroup> vwg_intra_sad: array<i32, 64>;
var<workgroup> vwg_use_inter: u32;
var<workgroup> vwg_multi_blk: array<i32, 512>;
var<workgroup> vwg_multi_tmp: array<i32, 512>;
var<workgroup> vwg_multi_ref: array<i32, 512>;

fn vget_luma_q(idx: u32) -> i32 {
    let v = vtb_params.luma_q[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn vget_chroma_q(idx: u32) -> i32 {
    let v = vtb_params.chroma_q[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn read_pred_px(idx: u32, from_prev: u32) -> u32 {
    if (from_prev != 0u) {
        return vtb_prev_ref_bgra[idx];
    }
    return vtb_ref_bgra[idx];
}

fn vsample_pred_rgb_hpel(
    base_sx: u32,
    base_sy: u32,
    px: u32,
    py: u32,
    max_x: u32,
    max_y: u32,
    hx: u32,
    hy: u32,
    fb_w: u32,
    from_prev: u32,
) -> vec3<i32> {
    let cx0 = min(px, max_x);
    let cy0 = min(py, max_y);
    let p00 = read_pred_px((base_sy + cy0) * fb_w + (base_sx + cx0), from_prev);
    let b00 = i32(p00 & 0xFFu);
    let g00 = i32((p00 >> 8u) & 0xFFu);
    let r00 = i32((p00 >> 16u) & 0xFFu);
    if (hx == 0u && hy == 0u) {
        return vec3<i32>(r00, g00, b00);
    }
    let cx1 = min(cx0 + hx, max_x);
    let cy1 = min(cy0 + hy, max_y);
    if (hx == 1u && hy == 0u) {
        let p01 = read_pred_px((base_sy + cy0) * fb_w + (base_sx + cx1), from_prev);
        return vec3<i32>(
            (r00 + i32((p01 >> 16u) & 0xFFu) + 1) >> 1u,
            (g00 + i32((p01 >> 8u) & 0xFFu) + 1) >> 1u,
            (b00 + i32(p01 & 0xFFu) + 1) >> 1u,
        );
    }
    if (hx == 0u && hy == 1u) {
        let p10 = read_pred_px((base_sy + cy1) * fb_w + (base_sx + cx0), from_prev);
        return vec3<i32>(
            (r00 + i32((p10 >> 16u) & 0xFFu) + 1) >> 1u,
            (g00 + i32((p10 >> 8u) & 0xFFu) + 1) >> 1u,
            (b00 + i32(p10 & 0xFFu) + 1) >> 1u,
        );
    }
    let p01 = read_pred_px((base_sy + cy0) * fb_w + (base_sx + cx1), from_prev);
    let p10 = read_pred_px((base_sy + cy1) * fb_w + (base_sx + cx0), from_prev);
    let p11 = read_pred_px((base_sy + cy1) * fb_w + (base_sx + cx1), from_prev);
    return vec3<i32>(
        (r00 + i32((p01 >> 16u) & 0xFFu) + i32((p10 >> 16u) & 0xFFu) + i32((p11 >> 16u) & 0xFFu) + 2) >> 2u,
        (g00 + i32((p01 >> 8u) & 0xFFu) + i32((p10 >> 8u) & 0xFFu) + i32((p11 >> 8u) & 0xFFu) + 2) >> 2u,
        (b00 + i32(p01 & 0xFFu) + i32(p10 & 0xFFu) + i32(p11 & 0xFFu) + 2) >> 2u,
    );
}

const BASE_LUMA_Q: array<u32, 64> = array<u32, 64>(
    16u, 11u, 10u, 16u, 24u, 40u, 51u, 61u,
    12u, 12u, 14u, 19u, 26u, 58u, 60u, 55u,
    14u, 13u, 16u, 24u, 40u, 57u, 69u, 56u,
    14u, 17u, 22u, 29u, 51u, 87u, 80u, 62u,
    18u, 22u, 37u, 56u, 68u, 109u, 103u, 77u,
    24u, 35u, 55u, 64u, 81u, 104u, 113u, 92u,
    49u, 64u, 78u, 87u, 103u, 121u, 120u, 101u,
    72u, 92u, 95u, 98u, 112u, 100u, 103u, 99u,
);

const BASE_CHROMA_Q: array<u32, 64> = array<u32, 64>(
    8u, 8u, 10u, 14u, 18u, 24u, 30u, 36u,
    8u, 9u, 12u, 16u, 22u, 28u, 34u, 40u,
    10u, 12u, 16u, 20u, 26u, 32u, 38u, 44u,
    14u, 16u, 20u, 26u, 32u, 38u, 44u, 48u,
    18u, 22u, 26u, 32u, 38u, 44u, 48u, 52u,
    24u, 28u, 32u, 38u, 44u, 48u, 52u, 56u,
    30u, 34u, 38u, 44u, 48u, 52u, 56u, 58u,
    36u, 40u, 44u, 48u, 52u, 56u, 58u, 60u,
);

fn aq_quant_step(is_y: bool, k: u32, q_scale: u32) -> i32 {
    let base = select(BASE_CHROMA_Q[k], BASE_LUMA_Q[k], is_y);
    return i32(clamp((base * q_scale + 50u) / 100u, 1u, 255u));
}

// Whether 8x8 block `blk` is plain where its prediction is not: specks of the old content would show
// on it. Limits as in `old_content_would_show`.
fn old_content_shows(blk: u32, dim: u32) -> bool {
    let base = (blk / (dim / 8u)) * 8u * dim + (blk % (dim / 8u)) * 8u;
    var low = vec2<i32>(65535);
    var high = vec2<i32>(-65535);
    for (var k = 0u; k < 64u; k = k + 1u) {
        let px = vwg_y_packed[base + (k >> 3u) * dim + (k & 7u)];
        let y = vec2<i32>(unpack_i16_lo(px), unpack_i16_hi(px));
        low = min(low, y);
        high = max(high, y);
    }
    return high.x - low.x <= 2 && high.y - low.y > 16;
}

@compute @workgroup_size(64, 1, 1)
fn encode_vram_tiles_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tidx = wid.x;
    if (tidx >= vtb_params.num_tiles) {
        return;
    }
    let desc = vtb_descs[tidx];
    if (desc.use_inter == 0xFFFFFFFFu) {
        return;
    }
    let lane = lid.x;
    let pred_from_prev = desc.pred_from_prev & 1u;
    let qout_tile_base = desc.pred_from_prev >> 1u;
    let fb_w = vtb_params.fb_w;
    let raw_scale = vtb_params.scale & 0xFFu;
    let allow_spectral = (vtb_params.scale & 0x100u) != 0u;
    let allow_aq = (vtb_params.scale & 0x200u) != 0u;
    let frame_q = i32((vtb_params.scale >> 16u) & 0xFFu);
    let is_scc_dct = (raw_scale <= 2u) && ((desc.use_inter & 2u) != 0u);
    let force_fullres = (desc.use_inter & 4u) != 0u;
    let scale = select(raw_scale, 1u, is_scc_dct || force_fullres);
    let max_x = desc.tw - 1u;
    let max_y = desc.th - 1u;
    let base_sx = desc.pred_x >> 1u;
    let base_sy = desc.pred_y >> 1u;
    let hx = desc.pred_x & 1u;
    let hy = desc.pred_y & 1u;

    var my_sum_y = 0;
    var my_inter_sad = 0;
    var my_grad = 0;
    var sample_count = 1024;

    if (scale == 1u) {
        for (var qidx = lane; qidx < 1024u; qidx = qidx + 64u) {
            let cy = qidx >> 5u;
            let cx = qidx & 31u;
            let py0 = cy * 2u;
            let py1 = py0 + 1u;
            let px0 = cx * 2u;
            let px1 = px0 + 1u;

            let sy0 = desc.y0 + min(py0, max_y);
            let sy1 = desc.y0 + min(py1, max_y);
            let sx0 = desc.x0 + min(px0, max_x);
            let sx1 = desc.x0 + min(px1, max_x);

            let p00 = vtb_cur_bgra[sy0 * fb_w + sx0];
            let p01 = vtb_cur_bgra[sy0 * fb_w + sx1];
            let p10 = vtb_cur_bgra[sy1 * fb_w + sx0];
            let p11 = vtb_cur_bgra[sy1 * fb_w + sx1];

            let b00 = i32(p00 & 0xFFu); let g00 = i32((p00 >> 8u) & 0xFFu); let r00 = i32((p00 >> 16u) & 0xFFu);
            let b01 = i32(p01 & 0xFFu); let g01 = i32((p01 >> 8u) & 0xFFu); let r01 = i32((p01 >> 16u) & 0xFFu);
            let b10 = i32(p10 & 0xFFu); let g10 = i32((p10 >> 8u) & 0xFFu); let r10 = i32((p10 >> 16u) & 0xFFu);
            let b11 = i32(p11 & 0xFFu); let g11 = i32((p11 >> 8u) & 0xFFu); let r11 = i32((p11 >> 16u) & 0xFFu);

            let y00 = rgb_to_y(r00, g00, b00);
            let y01 = rgb_to_y(r01, g01, b01);
            let y10 = rgb_to_y(r10, g10, b10);
            let y11 = rgb_to_y(r11, g11, b11);
            my_grad = my_grad + abs(y01 - y00) + abs(y10 - y00);

            let cb_cur = (rgb_to_cb(r00, g00, b00) + rgb_to_cb(r01, g01, b01) + rgb_to_cb(r10, g10, b10) + rgb_to_cb(r11, g11, b11) + 2) >> 2u;
            let cr_cur = (rgb_to_cr(r00, g00, b00) + rgb_to_cr(r01, g01, b01) + rgb_to_cr(r10, g10, b10) + rgb_to_cr(r11, g11, b11) + 2) >> 2u;

            let rgb00 = vsample_pred_rgb_hpel(base_sx, base_sy, px0, py0, max_x, max_y, hx, hy, fb_w, pred_from_prev);
            let rgb01 = vsample_pred_rgb_hpel(base_sx, base_sy, px1, py0, max_x, max_y, hx, hy, fb_w, pred_from_prev);
            let rgb10 = vsample_pred_rgb_hpel(base_sx, base_sy, px0, py1, max_x, max_y, hx, hy, fb_w, pred_from_prev);
            let rgb11 = vsample_pred_rgb_hpel(base_sx, base_sy, px1, py1, max_x, max_y, hx, hy, fb_w, pred_from_prev);

            let ry00 = rgb_to_y(rgb00.x, rgb00.y, rgb00.z);
            let ry01 = rgb_to_y(rgb01.x, rgb01.y, rgb01.z);
            let ry10 = rgb_to_y(rgb10.x, rgb10.y, rgb10.z);
            let ry11 = rgb_to_y(rgb11.x, rgb11.y, rgb11.z);

            vwg_y_packed[py0 * 64u + px0] = pack_i16x2(y00, ry00);
            vwg_y_packed[py0 * 64u + px1] = pack_i16x2(y01, ry01);
            vwg_y_packed[py1 * 64u + px0] = pack_i16x2(y10, ry10);
            vwg_y_packed[py1 * 64u + px1] = pack_i16x2(y11, ry11);

            let cb_ref = (rgb_to_cb(rgb00.x, rgb00.y, rgb00.z) + rgb_to_cb(rgb01.x, rgb01.y, rgb01.z) + rgb_to_cb(rgb10.x, rgb10.y, rgb10.z) + rgb_to_cb(rgb11.x, rgb11.y, rgb11.z) + 2) >> 2u;
            let cr_ref = (rgb_to_cr(rgb00.x, rgb00.y, rgb00.z) + rgb_to_cr(rgb01.x, rgb01.y, rgb01.z) + rgb_to_cr(rgb10.x, rgb10.y, rgb10.z) + rgb_to_cr(rgb11.x, rgb11.y, rgb11.z) + 2) >> 2u;
            vwg_c_packed[qidx] = u32(cb_cur) | (u32(cr_cur) << 8u) | (u32(cb_ref) << 16u) | (u32(cr_ref) << 24u);

            if ((cx & 1u) == 0u) {
                my_sum_y = my_sum_y + y00 + y10;
                my_inter_sad = my_inter_sad + abs(y00 - ry00) + abs(y10 - ry10);
            }
        }
    } else if (scale == 2u) {
        sample_count = 1024;
        for (var hidx = lane; hidx < 1024u; hidx = hidx + 64u) {
            let hy_p = hidx >> 5u;
            let hx_p = hidx & 31u;
            let oy0 = min(hy_p * 2u, max_y);
            let oy1 = min(hy_p * 2u + 1u, max_y);
            let ox0 = min(hx_p * 2u, max_x);
            let ox1 = min(hx_p * 2u + 1u, max_x);

            let c00 = vtb_cur_bgra[(desc.y0 + oy0) * fb_w + (desc.x0 + ox0)];
            let c01 = vtb_cur_bgra[(desc.y0 + oy0) * fb_w + (desc.x0 + ox1)];
            let c10 = vtb_cur_bgra[(desc.y0 + oy1) * fb_w + (desc.x0 + ox0)];
            let c11 = vtb_cur_bgra[(desc.y0 + oy1) * fb_w + (desc.x0 + ox1)];
            let cb = (i32(c00 & 0xFFu) + i32(c01 & 0xFFu) + i32(c10 & 0xFFu) + i32(c11 & 0xFFu) + 2) >> 2u;
            let cg = (i32((c00 >> 8u) & 0xFFu) + i32((c01 >> 8u) & 0xFFu) + i32((c10 >> 8u) & 0xFFu) + i32((c11 >> 8u) & 0xFFu) + 2) >> 2u;
            let cr = (i32((c00 >> 16u) & 0xFFu) + i32((c01 >> 16u) & 0xFFu) + i32((c10 >> 16u) & 0xFFu) + i32((c11 >> 16u) & 0xFFu) + 2) >> 2u;
            let cy_v = rgb_to_y(cr, cg, cb);
            let ccb_v = rgb_to_cb(cr, cg, cb);
            let ccr_v = rgb_to_cr(cr, cg, cb);

            let r00 = read_pred_px((base_sy + oy0) * fb_w + (base_sx + ox0), pred_from_prev);
            let r01 = read_pred_px((base_sy + oy0) * fb_w + (base_sx + ox1), pred_from_prev);
            let r10 = read_pred_px((base_sy + oy1) * fb_w + (base_sx + ox0), pred_from_prev);
            let r11 = read_pred_px((base_sy + oy1) * fb_w + (base_sx + ox1), pred_from_prev);
            let rb = (i32(r00 & 0xFFu) + i32(r01 & 0xFFu) + i32(r10 & 0xFFu) + i32(r11 & 0xFFu) + 2) >> 2u;
            let rg = (i32((r00 >> 8u) & 0xFFu) + i32((r01 >> 8u) & 0xFFu) + i32((r10 >> 8u) & 0xFFu) + i32((r11 >> 8u) & 0xFFu) + 2) >> 2u;
            let rr = (i32((r00 >> 16u) & 0xFFu) + i32((r01 >> 16u) & 0xFFu) + i32((r10 >> 16u) & 0xFFu) + i32((r11 >> 16u) & 0xFFu) + 2) >> 2u;
            let ry_v = rgb_to_y(rr, rg, rb);
            let rcb_v = rgb_to_cb(rr, rg, rb);
            let rcr_v = rgb_to_cr(rr, rg, rb);

            vwg_y_packed[hidx] = pack_i16x2(cy_v, ry_v);
            vwg_c_packed[hidx] = u32(ccb_v) | (u32(ccr_v) << 8u) | (u32(rcb_v) << 16u) | (u32(rcr_v) << 24u);
            my_sum_y = my_sum_y + cy_v;
            my_inter_sad = my_inter_sad + abs(cy_v - ry_v);
        }
    } else {
        sample_count = 256;
        for (var qidx = lane; qidx < 256u; qidx = qidx + 64u) {
            let qy_p = qidx >> 4u;
            let qx_p = qidx & 15u;
            var csb = 0; var csg = 0; var csr = 0;
            var rsb = 0; var rsg = 0; var rsr = 0;
            for (var dy = 0u; dy < 4u; dy = dy + 1u) {
                let oy = min(qy_p * 4u + dy, max_y);
                for (var dx = 0u; dx < 4u; dx = dx + 1u) {
                    let ox = min(qx_p * 4u + dx, max_x);
                    let cp = vtb_cur_bgra[(desc.y0 + oy) * fb_w + (desc.x0 + ox)];
                    let rp = read_pred_px((base_sy + oy) * fb_w + (base_sx + ox), pred_from_prev);
                    csb = csb + i32(cp & 0xFFu); csg = csg + i32((cp >> 8u) & 0xFFu); csr = csr + i32((cp >> 16u) & 0xFFu);
                    rsb = rsb + i32(rp & 0xFFu); rsg = rsg + i32((rp >> 8u) & 0xFFu); rsr = rsr + i32((rp >> 16u) & 0xFFu);
                }
            }
            let cb = (csb + 8) >> 4u; let cg = (csg + 8) >> 4u; let cr = (csr + 8) >> 4u;
            let rb = (rsb + 8) >> 4u; let rg = (rsg + 8) >> 4u; let rr = (rsr + 8) >> 4u;
            let cy_v = rgb_to_y(cr, cg, cb);
            let ry_v = rgb_to_y(rr, rg, rb);
            vwg_y_packed[qidx] = pack_i16x2(cy_v, ry_v);
            vwg_c_packed[qidx] = u32(rgb_to_cb(cr, cg, cb))
                | (u32(rgb_to_cr(cr, cg, cb)) << 8u)
                | (u32(rgb_to_cb(rr, rg, rb)) << 16u)
                | (u32(rgb_to_cr(rr, rg, rb)) << 24u);
            my_sum_y = my_sum_y + cy_v;
            my_inter_sad = my_inter_sad + abs(cy_v - ry_v);
        }
    }
    vwg_inter_sum[lane] = my_sum_y;
    vwg_inter_sad[lane] = my_inter_sad;
    workgroupBarrier();

    // Downsample chroma 2x2 in LDS for scale == 2 (32x32 -> 16x16) and scale == 4 (16x16 -> 8x8)
    var c_down_tmp: array<u32, 4>;
    if (scale == 2u) {
        for (var sub = 0u; sub < 4u; sub = sub + 1u) {
            let ci = sub * 64u + lane;
            let cy = ci >> 4u;
            let cx = ci & 15u;
            let i00 = (cy * 2u) * 32u + (cx * 2u);
            let p00 = vwg_c_packed[i00];
            let p01 = vwg_c_packed[i00 + 1u];
            let p10 = vwg_c_packed[i00 + 32u];
            let p11 = vwg_c_packed[i00 + 33u];
            let ccb = ((p00 & 0xFFu) + (p01 & 0xFFu) + (p10 & 0xFFu) + (p11 & 0xFFu) + 2u) >> 2u;
            let ccr = (((p00 >> 8u) & 0xFFu) + ((p01 >> 8u) & 0xFFu) + ((p10 >> 8u) & 0xFFu) + ((p11 >> 8u) & 0xFFu) + 2u) >> 2u;
            let rcb = (((p00 >> 16u) & 0xFFu) + ((p01 >> 16u) & 0xFFu) + ((p10 >> 16u) & 0xFFu) + ((p11 >> 16u) & 0xFFu) + 2u) >> 2u;
            let rcr = (((p00 >> 24u) & 0xFFu) + ((p01 >> 24u) & 0xFFu) + ((p10 >> 24u) & 0xFFu) + ((p11 >> 24u) & 0xFFu) + 2u) >> 2u;
            c_down_tmp[sub] = ccb | (ccr << 8u) | (rcb << 16u) | (rcr << 24u);
        }
    } else if (scale == 4u) {
        let cy = lane >> 3u;
        let cx = lane & 7u;
        let i00 = (cy * 2u) * 16u + (cx * 2u);
        let p00 = vwg_c_packed[i00];
        let p01 = vwg_c_packed[i00 + 1u];
        let p10 = vwg_c_packed[i00 + 16u];
        let p11 = vwg_c_packed[i00 + 17u];
        let ccb = ((p00 & 0xFFu) + (p01 & 0xFFu) + (p10 & 0xFFu) + (p11 & 0xFFu) + 2u) >> 2u;
        let ccr = (((p00 >> 8u) & 0xFFu) + ((p01 >> 8u) & 0xFFu) + ((p10 >> 8u) & 0xFFu) + ((p11 >> 8u) & 0xFFu) + 2u) >> 2u;
        let rcb = (((p00 >> 16u) & 0xFFu) + ((p01 >> 16u) & 0xFFu) + ((p10 >> 16u) & 0xFFu) + ((p11 >> 16u) & 0xFFu) + 2u) >> 2u;
        let rcr = (((p00 >> 24u) & 0xFFu) + ((p01 >> 24u) & 0xFFu) + ((p10 >> 24u) & 0xFFu) + ((p11 >> 24u) & 0xFFu) + 2u) >> 2u;
        c_down_tmp[0] = ccb | (ccr << 8u) | (rcb << 16u) | (rcr << 24u);
    }
    workgroupBarrier();
    if (scale == 2u) {
        for (var sub = 0u; sub < 4u; sub = sub + 1u) {
            vwg_c_packed[sub * 64u + lane] = c_down_tmp[sub];
        }
    } else if (scale == 4u) {
        vwg_c_packed[lane] = c_down_tmp[0];
    }

    for (var stride_r = 32u; stride_r > 0u; stride_r = stride_r >> 1u) {
        if (lane < stride_r) {
            vwg_inter_sum[lane] = vwg_inter_sum[lane] + vwg_inter_sum[lane + stride_r];
            vwg_inter_sad[lane] = vwg_inter_sad[lane] + vwg_inter_sad[lane + stride_r];
        }
        workgroupBarrier();
    }
    let mean_y = vwg_inter_sum[0] / sample_count;
    let total_inter_sad = vwg_inter_sad[0];

    var my_intra_sad = 0;
    if (scale == 1u) {
        for (var sidx = lane; sidx < 1024u; sidx = sidx + 64u) {
            let cur_y_val = unpack_i16_lo(vwg_y_packed[sidx * 4u]);
            my_intra_sad = my_intra_sad + abs(cur_y_val - mean_y);
        }
    } else if (scale == 2u) {
        for (var sidx = lane; sidx < 1024u; sidx = sidx + 64u) {
            let cur_y_val = unpack_i16_lo(vwg_y_packed[sidx]);
            my_intra_sad = my_intra_sad + abs(cur_y_val - mean_y);
        }
    } else {
        for (var sidx = lane; sidx < 256u; sidx = sidx + 64u) {
            let cur_y_val = unpack_i16_lo(vwg_y_packed[sidx]);
            my_intra_sad = my_intra_sad + abs(cur_y_val - mean_y);
        }
    }
    if (lane < 64u / (scale * scale) && old_content_shows(lane, 64u / scale)) {
        // More than all of the tile can add up to, so that it is not predicted.
        my_intra_sad = my_intra_sad - 1048576;
    }
    vwg_intra_sad[lane] = my_intra_sad;
    workgroupBarrier();

    for (var stride_r = 32u; stride_r > 0u; stride_r = stride_r >> 1u) {
        if (lane < stride_r) {
            vwg_intra_sad[lane] = vwg_intra_sad[lane] + vwg_intra_sad[lane + stride_r];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let total_intra_sad = vwg_intra_sad[0];
        vwg_use_inter = select(0u, 1u, ((desc.use_inter & 1u) != 0u) && (total_inter_sad * 10 <= total_intra_sad * 9));
    }
    workgroupBarrier();

    let is_inter = vwg_use_inter != 0u;
    let do_aq = allow_aq && (scale == 1u) && !is_scc_dct && (frame_q >= 20) && (frame_q < 82);
    vwg_inter_sum[lane] = my_grad;
    workgroupBarrier();
    for (var sr_aq = 32u; sr_aq > 0u; sr_aq = sr_aq >> 1u) {
        if (do_aq && lane < sr_aq) {
            vwg_inter_sum[lane] = vwg_inter_sum[lane] + vwg_inter_sum[lane + sr_aq];
        }
        workgroupBarrier();
    }
    var aq_delta = 0;
    if (do_aq) {
        let avg_grad = vwg_inter_sum[0] >> 11u;
        if (avg_grad <= 3) {
            aq_delta = 4;
        } else if (avg_grad > 24 && frame_q < 76) {
            aq_delta = -4;
        }
    }
    let eff_q = u32(clamp(frame_q + aq_delta, 20, 95));
    let aq_q_scale = select(200u - 2u * eff_q, 5000u / eff_q, eff_q < 50u);
    let use_aq_table = do_aq && (aq_delta != 0);

    let y_stride = 64u / scale;
    let c_stride = 32u / scale;
    let scaled_w = (desc.tw + scale - 1u) / scale;
    let scaled_h = (desc.th + scale - 1u) / scale;
    let luma_bx = (scaled_w + 7u) >> 3u;
    let luma_by = (scaled_h + 7u) >> 3u;
    let chroma_w = (scaled_w + 1u) >> 1u;
    let chroma_h = (scaled_h + 1u) >> 1u;
    let chroma_bx = (chroma_w + 7u) >> 3u;
    let chroma_by = (chroma_h + 7u) >> 3u;
    let num_luma = luma_bx * luma_by;
    let num_chroma = chroma_bx * chroma_by;
    let total_active_blocks = num_luma + 2u * num_chroma;

    if (lane == 0u) {
        let hdr_u = select(0u, 1u, is_inter) | ((u32(aq_delta) & 0xFFu) << 24u);
        vtb_qblocks[qout_tile_base] = bitcast<i32>(hdr_u);
    }
    let qout_blocks_base = qout_tile_base + 1u;
    let do_spectral = allow_spectral && (scale == 1u) && !is_inter;

    let num_batches = (total_active_blocks + 7u) >> 3u;
    for (var b_batch = 0u; b_batch < num_batches; b_batch = b_batch + 1u) {
        for (var sub = 0u; sub < 8u; sub = sub + 1u) {
            let elem = sub * 64u + lane;
            let local_blk = elem >> 6u;
            let k = elem & 63u;
            let br = k >> 3u;
            let bc = k & 7u;
            let seq_blk = b_batch * 8u + local_blk;

            if (seq_blk < total_active_blocks) {
                let is_y = seq_blk < num_luma;
                let is_cb = !is_y && (seq_blk < num_luma + num_chroma);
                if (is_y) {
                    let by = seq_blk / luma_bx;
                    let bx = seq_blk % luma_bx;
                    let p_idx = (by * 8u + br) * y_stride + (bx * 8u + bc);
                    let yp = vwg_y_packed[p_idx];
                    let cur_y = unpack_i16_lo(yp);
                    let rv = select(128, unpack_i16_hi(yp), is_inter);
                    vwg_multi_ref[elem] = rv;
                    var diff_y = cur_y - rv;
                    let q0_y = select(vget_luma_q(0u), aq_quant_step(true, 0u, aq_q_scale), use_aq_table);
                    let ng_y = select(select(0, 1, q0_y >= 10), 2, q0_y >= 18);
                    if (is_inter && !is_scc_dct && ng_y > 0 && abs(diff_y) <= ng_y) {
                        diff_y = 0;
                    }
                    vwg_multi_blk[elem] = diff_y;
                } else {
                    let c_seq = select(seq_blk - num_luma - num_chroma, seq_blk - num_luma, is_cb);
                    let by = c_seq / chroma_bx;
                    let bx = c_seq % chroma_bx;
                    let p_idx = (by * 8u + br) * c_stride + (bx * 8u + bc);
                    let cp = vwg_c_packed[p_idx];
                    let cur_c = i32(select((cp >> 8u) & 0xFFu, cp & 0xFFu, is_cb));
                    let ref_c = i32(select((cp >> 24u) & 0xFFu, (cp >> 16u) & 0xFFu, is_cb));
                    let rv = select(128, ref_c, is_inter);
                    vwg_multi_ref[elem] = rv;
                    // Preserve gentle chroma slopes on smooth saturated gradients (no chroma noise gate).
                    vwg_multi_blk[elem] = cur_c - rv;
                }
            }
        }
        workgroupBarrier();

        let local_blk = lane >> 3u;
        let line_idx = lane & 7u;
        let seq_blk_lane = b_batch * 8u + local_blk;
        let is_y_lane = seq_blk_lane < num_luma;
        let is_cb_lane = !is_y_lane && (seq_blk_lane < num_luma + num_chroma);

        if (seq_blk_lane < total_active_blocks) {
            let ro = local_blk * 64u + line_idx * 8u;
            let x0 = vwg_multi_blk[ro];
            let x1 = vwg_multi_blk[ro + 1u];
            let x2 = vwg_multi_blk[ro + 2u];
            let x3 = vwg_multi_blk[ro + 3u];
            let x4 = vwg_multi_blk[ro + 4u];
            let x5 = vwg_multi_blk[ro + 5u];
            let x6 = vwg_multi_blk[ro + 6u];
            let x7 = vwg_multi_blk[ro + 7u];

            let s0 = x0 + x7; let s1 = x1 + x6; let s2 = x2 + x5; let s3 = x3 + x4;
            let d0 = x0 - x7; let d1 = x1 - x6; let d2 = x2 - x5; let d3 = x3 - x4;

            vwg_multi_tmp[ro]      = (C4 * (s0 + s1 + s2 + s3) + 1024) >> 11u;
            vwg_multi_tmp[ro + 1u] = (C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3 + 1024) >> 11u;
            vwg_multi_tmp[ro + 2u] = (C2 * s0 + C6 * s1 - C6 * s2 - C2 * s3 + 1024) >> 11u;
            vwg_multi_tmp[ro + 3u] = (C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3 + 1024) >> 11u;
            vwg_multi_tmp[ro + 4u] = (C4 * (s0 - s1 - s2 + s3) + 1024) >> 11u;
            vwg_multi_tmp[ro + 5u] = (C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3 + 1024) >> 11u;
            vwg_multi_tmp[ro + 6u] = (C6 * s0 - C2 * s1 + C2 * s2 - C6 * s3 + 1024) >> 11u;
            vwg_multi_tmp[ro + 7u] = (C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3 + 1024) >> 11u;
        }
        workgroupBarrier();

        if (seq_blk_lane < total_active_blocks) {
            let co = local_blk * 64u + line_idx;
            let x0 = vwg_multi_tmp[co];
            let x1 = vwg_multi_tmp[co + 8u];
            let x2 = vwg_multi_tmp[co + 16u];
            let x3 = vwg_multi_tmp[co + 24u];
            let x4 = vwg_multi_tmp[co + 32u];
            let x5 = vwg_multi_tmp[co + 40u];
            let x6 = vwg_multi_tmp[co + 48u];
            let x7 = vwg_multi_tmp[co + 56u];

            let s0 = x0 + x7; let s1 = x1 + x6; let s2 = x2 + x5; let s3 = x3 + x4;
            let d0 = x0 - x7; let d1 = x1 - x6; let d2 = x2 - x5; let d3 = x3 - x4;

            vwg_multi_blk[co]       = (C4 * (s0 + s1 + s2 + s3) + 65536) >> 17u;
            vwg_multi_blk[co + 8u]  = (C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3 + 65536) >> 17u;
            vwg_multi_blk[co + 16u] = (C2 * s0 + C6 * s1 - C6 * s2 - C2 * s3 + 65536) >> 17u;
            vwg_multi_blk[co + 24u] = (C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3 + 65536) >> 17u;
            vwg_multi_blk[co + 32u] = (C4 * (s0 - s1 - s2 + s3) + 65536) >> 17u;
            vwg_multi_blk[co + 40u] = (C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3 + 65536) >> 17u;
            vwg_multi_blk[co + 48u] = (C6 * s0 - C2 * s1 + C2 * s2 - C6 * s3 + 65536) >> 17u;
            vwg_multi_blk[co + 56u] = (C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3 + 65536) >> 17u;
        }
        workgroupBarrier();

        for (var sub = 0u; sub < 4u; sub = sub + 1u) {
            let pair_idx = sub * 64u + lane;
            let p_blk = pair_idx >> 5u;
            let p_k = pair_idx & 31u;
            let seq_blk = b_batch * 8u + p_blk;
            if (seq_blk < total_active_blocks) {
                let is_y = seq_blk < num_luma;
                let k0 = p_k * 2u;
                let k1 = k0 + 1u;
                let e0 = p_blk * 64u + k0;
                let e1 = e0 + 1u;
                let q0_step = select(
                    select(vget_chroma_q(k0), vget_luma_q(k0), is_y),
                    aq_quant_step(is_y, k0, aq_q_scale),
                    use_aq_table,
                );
                let q1_step = select(
                    select(vget_chroma_q(k1), vget_luma_q(k1), is_y),
                    aq_quant_step(is_y, k1, aq_q_scale),
                    use_aq_table,
                );
                let q0_plane = select(
                    select(vget_chroma_q(0u), vget_luma_q(0u), is_y),
                    aq_quant_step(is_y, 0u, aq_q_scale),
                    use_aq_table,
                );
                let dz = is_inter && !is_scc_dct && is_y && q0_plane >= 7;
                let q0 = select(quantize_div(vwg_multi_blk[e0], q0_step), quantize_div_deadzone(vwg_multi_blk[e0], q0_step), dz && k0 > 0u);
                let q1 = select(quantize_div(vwg_multi_blk[e1], q1_step), quantize_div_deadzone(vwg_multi_blk[e1], q1_step), dz);
                let packed = (u32(q0) & 0xFFFFu) | ((u32(q1) & 0xFFFFu) << 16u);
                vtb_qblocks[qout_blocks_base + seq_blk * 32u + p_k] = bitcast<i32>(packed);
                let deq0 = clamp(q0 * q0_step, -32768, 32768);
                let deq1 = clamp(q1 * q1_step, -32768, 32768);
                let base0 = ((k0 >> 3u) + (k0 & 7u)) <= 3u;
                let base1 = ((k1 >> 3u) + (k1 & 7u)) <= 3u;
                vwg_multi_blk[e0] = select(deq0, 0, do_spectral && !base0);
                vwg_multi_blk[e1] = select(deq1, 0, do_spectral && !base1);
            }
        }
        workgroupBarrier();

        if (seq_blk_lane < total_active_blocks) {
            let co = local_blk * 64u + line_idx;
            let x0 = vwg_multi_blk[co];
            let x1 = vwg_multi_blk[co + 8u];
            let x2 = vwg_multi_blk[co + 16u];
            let x3 = vwg_multi_blk[co + 24u];
            let x4 = vwg_multi_blk[co + 32u];
            let x5 = vwg_multi_blk[co + 40u];
            let x6 = vwg_multi_blk[co + 48u];
            let x7 = vwg_multi_blk[co + 56u];

            let a0 = C4 * (x0 + x4); let a1 = C4 * (x0 - x4);
            let b0 = C2 * x2 + C6 * x6; let b1 = C6 * x2 - C2 * x6;
            let e0 = a0 + b0; let e1 = a1 + b1; let e2 = a1 - b1; let e3 = a0 - b0;
            let o0 = C1 * x1 + C3 * x3 + C5 * x5 + C7 * x7;
            let o1 = C3 * x1 - C7 * x3 - C1 * x5 - C5 * x7;
            let o2 = C5 * x1 - C1 * x3 + C7 * x5 + C3 * x7;
            let o3 = C7 * x1 - C5 * x3 + C3 * x5 - C1 * x7;

            vwg_multi_tmp[co]       = (e0 + o0 + 1024) >> 11u;
            vwg_multi_tmp[co + 8u]  = (e1 + o1 + 1024) >> 11u;
            vwg_multi_tmp[co + 16u] = (e2 + o2 + 1024) >> 11u;
            vwg_multi_tmp[co + 24u] = (e3 + o3 + 1024) >> 11u;
            vwg_multi_tmp[co + 32u] = (e3 - o3 + 1024) >> 11u;
            vwg_multi_tmp[co + 40u] = (e2 - o2 + 1024) >> 11u;
            vwg_multi_tmp[co + 48u] = (e1 - o1 + 1024) >> 11u;
            vwg_multi_tmp[co + 56u] = (e0 - o0 + 1024) >> 11u;
        }
        workgroupBarrier();

        var y_out: array<i32, 8>;
        if (seq_blk_lane < total_active_blocks) {
            let ro = local_blk * 64u + line_idx * 8u;
            let x0 = vwg_multi_tmp[ro];
            let x1 = vwg_multi_tmp[ro + 1u];
            let x2 = vwg_multi_tmp[ro + 2u];
            let x3 = vwg_multi_tmp[ro + 3u];
            let x4 = vwg_multi_tmp[ro + 4u];
            let x5 = vwg_multi_tmp[ro + 5u];
            let x6 = vwg_multi_tmp[ro + 6u];
            let x7 = vwg_multi_tmp[ro + 7u];

            let a0 = C4 * (x0 + x4); let a1 = C4 * (x0 - x4);
            let b0 = C2 * x2 + C6 * x6; let b1 = C6 * x2 - C2 * x6;
            let e0 = a0 + b0; let e1 = a1 + b1; let e2 = a1 - b1; let e3 = a0 - b0;
            let o0 = C1 * x1 + C3 * x3 + C5 * x5 + C7 * x7;
            let o1 = C3 * x1 - C7 * x3 - C1 * x5 - C5 * x7;
            let o2 = C5 * x1 - C1 * x3 + C7 * x5 + C3 * x7;
            let o3 = C7 * x1 - C5 * x3 + C3 * x5 - C1 * x7;

            y_out[0] = clamp(vwg_multi_ref[ro]      + ((e0 + o0 + 65536) >> 17u), 0, 255);
            y_out[1] = clamp(vwg_multi_ref[ro + 1u] + ((e1 + o1 + 65536) >> 17u), 0, 255);
            y_out[2] = clamp(vwg_multi_ref[ro + 2u] + ((e2 + o2 + 65536) >> 17u), 0, 255);
            y_out[3] = clamp(vwg_multi_ref[ro + 3u] + ((e3 + o3 + 65536) >> 17u), 0, 255);
            y_out[4] = clamp(vwg_multi_ref[ro + 4u] + ((e3 - o3 + 65536) >> 17u), 0, 255);
            y_out[5] = clamp(vwg_multi_ref[ro + 5u] + ((e2 - o2 + 65536) >> 17u), 0, 255);
            y_out[6] = clamp(vwg_multi_ref[ro + 6u] + ((e1 - o1 + 65536) >> 17u), 0, 255);
            y_out[7] = clamp(vwg_multi_ref[ro + 7u] + ((e0 - o0 + 65536) >> 17u), 0, 255);

            if (is_y_lane) {
                let by = seq_blk_lane / luma_bx;
                let bx = seq_blk_lane % luma_bx;
                let dst_base = (by * 8u + line_idx) * y_stride + bx * 8u;
                for (var c = 0u; c < 8u; c = c + 1u) {
                    vwg_y_packed[dst_base + c] = y_out[c];
                }
            } else if (is_cb_lane) {
                let c_seq = seq_blk_lane - num_luma;
                let by = c_seq / chroma_bx;
                let bx = c_seq % chroma_bx;
                let dst_base = (by * 8u + line_idx) * c_stride + bx * 8u;
                for (var c = 0u; c < 8u; c = c + 1u) {
                    let c_idx = dst_base + c;
                    vwg_c_packed[c_idx] = (vwg_c_packed[c_idx] & 0xFFFFFF00u) | u32(y_out[c]);
                }
            }
        }
        // Cb and Cr blocks can fall in the same 8-block batch (always in scale 2/4 and on partial
        // scale 1 tiles) and update adjacent bytes of the same `vwg_c_packed` u32 across subgroups.
        workgroupBarrier();
        if (seq_blk_lane < total_active_blocks && !is_y_lane && !is_cb_lane) {
            let c_seq = seq_blk_lane - num_luma - num_chroma;
            let by = c_seq / chroma_bx;
            let bx = c_seq % chroma_bx;
            let dst_base = (by * 8u + line_idx) * c_stride + bx * 8u;
            for (var c = 0u; c < 8u; c = c + 1u) {
                let c_idx = dst_base + c;
                vwg_c_packed[c_idx] = (vwg_c_packed[c_idx] & 0xFFFF00FFu) | (u32(y_out[c]) << 8u);
            }
        }
        workgroupBarrier();
    }

    // In-loop 4-tap 8x8 deblocking + 1D SAO anti-ringing across active plane stride
    // (Gated OFF on screen-content DCT tiles `is_scc_dct` to keep 1px UI/glyph edges sharp).
    let luma_q0 = select(vget_luma_q(0u), aq_quant_step(true, 0u, aq_q_scale), use_aq_table);
    let beta_y = clamp(luma_q0 + 4, 6, 36);
    let tc_y = clamp((luma_q0 + 3) >> 2u, 1, 10);
    let chroma_q0 = select(vget_chroma_q(0u), aq_quant_step(false, 0u, aq_q_scale), use_aq_table);
    let beta_c = clamp(chroma_q0 + 4, 6, 36);
    let tc_c = clamp((chroma_q0 + 3) >> 2u, 1, 10);

    let active_yh = min(luma_by * 8u, y_stride);
    if (!is_scc_dct && lane < active_yh) {
        let row_off = lane * y_stride;
        for (var bx = 1u; bx < luma_bx; bx = bx + 1u) {
            let x = bx * 8u;
            let p1 = vwg_y_packed[row_off + x - 2u];
            let p0 = vwg_y_packed[row_off + x - 1u];
            let q0 = vwg_y_packed[row_off + x];
            let q1 = vwg_y_packed[row_off + x + 1u];
            if (abs(p0 - q0) < beta_y && abs(p1 - p0) < (beta_y >> 1u) && abs(q1 - q0) < (beta_y >> 1u)) {
                let delta = clamp(((q0 - p0) * 3 + (p1 - q1) + 4) >> 3u, -tc_y, tc_y);
                let delta1 = clamp(delta >> 1u, -(tc_y >> 1u), tc_y >> 1u);
                vwg_y_packed[row_off + x - 2u] = clamp(p1 + delta1, 0, 255);
                vwg_y_packed[row_off + x - 1u] = clamp(p0 + delta, 0, 255);
                vwg_y_packed[row_off + x]      = clamp(q0 - delta, 0, 255);
                vwg_y_packed[row_off + x + 1u] = clamp(q1 - delta1, 0, 255);
            }
        }
    }
    let active_ch = min(chroma_by * 8u, c_stride);
    if (!is_scc_dct && lane < active_ch) {
        let row_off = lane * c_stride;
        for (var bx = 1u; bx < chroma_bx; bx = bx + 1u) {
            let x = bx * 8u;
            let cp_p1 = vwg_c_packed[row_off + x - 2u];
            let cp_p0 = vwg_c_packed[row_off + x - 1u];
            let cp_q0 = vwg_c_packed[row_off + x];
            let cp_q1 = vwg_c_packed[row_off + x + 1u];

            var cb_p1 = i32(cp_p1 & 0xFFu); var cr_p1 = i32((cp_p1 >> 8u) & 0xFFu);
            var cb_p0 = i32(cp_p0 & 0xFFu); var cr_p0 = i32((cp_p0 >> 8u) & 0xFFu);
            var cb_q0 = i32(cp_q0 & 0xFFu); var cr_q0 = i32((cp_q0 >> 8u) & 0xFFu);
            var cb_q1 = i32(cp_q1 & 0xFFu); var cr_q1 = i32((cp_q1 >> 8u) & 0xFFu);

            if (abs(cb_p0 - cb_q0) < beta_c && abs(cb_p1 - cb_p0) < (beta_c >> 1u) && abs(cb_q1 - cb_q0) < (beta_c >> 1u)) {
                let d = clamp(((cb_q0 - cb_p0) * 3 + (cb_p1 - cb_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cb_p1 = clamp(cb_p1 + d1, 0, 255); cb_p0 = clamp(cb_p0 + d, 0, 255);
                cb_q0 = clamp(cb_q0 - d, 0, 255);  cb_q1 = clamp(cb_q1 - d1, 0, 255);
            }
            if (abs(cr_p0 - cr_q0) < beta_c && abs(cr_p1 - cr_p0) < (beta_c >> 1u) && abs(cr_q1 - cr_q0) < (beta_c >> 1u)) {
                let d = clamp(((cr_q0 - cr_p0) * 3 + (cr_p1 - cr_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cr_p1 = clamp(cr_p1 + d1, 0, 255); cr_p0 = clamp(cr_p0 + d, 0, 255);
                cr_q0 = clamp(cr_q0 - d, 0, 255);  cr_q1 = clamp(cr_q1 - d1, 0, 255);
            }
            vwg_c_packed[row_off + x - 2u] = u32(cb_p1) | (u32(cr_p1) << 8u);
            vwg_c_packed[row_off + x - 1u] = u32(cb_p0) | (u32(cr_p0) << 8u);
            vwg_c_packed[row_off + x]      = u32(cb_q0) | (u32(cr_q0) << 8u);
            vwg_c_packed[row_off + x + 1u] = u32(cb_q1) | (u32(cr_q1) << 8u);
        }
    }
    workgroupBarrier();

    let active_yw = min(luma_bx * 8u, y_stride);
    if (!is_scc_dct && lane < active_yw) {
        let x = lane;
        for (var by = 1u; by < luma_by; by = by + 1u) {
            let y = by * 8u;
            let p1 = vwg_y_packed[(y - 2u) * y_stride + x];
            let p0 = vwg_y_packed[(y - 1u) * y_stride + x];
            let q0 = vwg_y_packed[y * y_stride + x];
            let q1 = vwg_y_packed[(y + 1u) * y_stride + x];
            if (abs(p0 - q0) < beta_y && abs(p1 - p0) < (beta_y >> 1u) && abs(q1 - q0) < (beta_y >> 1u)) {
                let delta = clamp(((q0 - p0) * 3 + (p1 - q1) + 4) >> 3u, -tc_y, tc_y);
                let delta1 = clamp(delta >> 1u, -(tc_y >> 1u), tc_y >> 1u);
                vwg_y_packed[(y - 2u) * y_stride + x] = clamp(p1 + delta1, 0, 255);
                vwg_y_packed[(y - 1u) * y_stride + x] = clamp(p0 + delta, 0, 255);
                vwg_y_packed[y * y_stride + x]        = clamp(q0 - delta, 0, 255);
                vwg_y_packed[(y + 1u) * y_stride + x] = clamp(q1 - delta1, 0, 255);
            }
        }
    }
    let active_cw = min(chroma_bx * 8u, c_stride);
    if (!is_scc_dct && lane < active_cw) {
        let x = lane;
        for (var by = 1u; by < chroma_by; by = by + 1u) {
            let y = by * 8u;
            let cp_p1 = vwg_c_packed[(y - 2u) * c_stride + x];
            let cp_p0 = vwg_c_packed[(y - 1u) * c_stride + x];
            let cp_q0 = vwg_c_packed[y * c_stride + x];
            let cp_q1 = vwg_c_packed[(y + 1u) * c_stride + x];

            var cb_p1 = i32(cp_p1 & 0xFFu); var cr_p1 = i32((cp_p1 >> 8u) & 0xFFu);
            var cb_p0 = i32(cp_p0 & 0xFFu); var cr_p0 = i32((cp_p0 >> 8u) & 0xFFu);
            var cb_q0 = i32(cp_q0 & 0xFFu); var cr_q0 = i32((cp_q0 >> 8u) & 0xFFu);
            var cb_q1 = i32(cp_q1 & 0xFFu); var cr_q1 = i32((cp_q1 >> 8u) & 0xFFu);

            if (abs(cb_p0 - cb_q0) < beta_c && abs(cb_p1 - cb_p0) < (beta_c >> 1u) && abs(cb_q1 - cb_q0) < (beta_c >> 1u)) {
                let d = clamp(((cb_q0 - cb_p0) * 3 + (cb_p1 - cb_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cb_p1 = clamp(cb_p1 + d1, 0, 255); cb_p0 = clamp(cb_p0 + d, 0, 255);
                cb_q0 = clamp(cb_q0 - d, 0, 255);  cb_q1 = clamp(cb_q1 - d1, 0, 255);
            }
            if (abs(cr_p0 - cr_q0) < beta_c && abs(cr_p1 - cr_p0) < (beta_c >> 1u) && abs(cr_q1 - cr_q0) < (beta_c >> 1u)) {
                let d = clamp(((cr_q0 - cr_p0) * 3 + (cr_p1 - cr_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cr_p1 = clamp(cr_p1 + d1, 0, 255); cr_p0 = clamp(cr_p0 + d, 0, 255);
                cr_q0 = clamp(cr_q0 - d, 0, 255);  cr_q1 = clamp(cr_q1 - d1, 0, 255);
            }
            vwg_c_packed[(y - 2u) * c_stride + x] = u32(cb_p1) | (u32(cr_p1) << 8u);
            vwg_c_packed[(y - 1u) * c_stride + x] = u32(cb_p0) | (u32(cr_p0) << 8u);
            vwg_c_packed[y * c_stride + x]        = u32(cb_q0) | (u32(cr_q0) << 8u);
            vwg_c_packed[(y + 1u) * c_stride + x] = u32(cb_q1) | (u32(cr_q1) << 8u);
        }
    }
    workgroupBarrier();

    let sao_thresh_y = max(beta_y >> 1u, 3);
    if (!is_scc_dct && lane < active_yh) {
        let row_off = lane * y_stride;
        for (var bx = 0u; bx < luma_bx; bx = bx + 1u) {
            let base = row_off + bx * 8u;
            var line: array<i32, 8>;
            for (var c = 0u; c < 8u; c = c + 1u) {
                line[c] = vwg_y_packed[base + c];
            }
            for (var c = 1u; c < 7u; c = c + 1u) {
                let cur = line[c];
                let d_left = cur - line[c - 1u];
                let d_right = cur - line[c + 1u];
                if (abs(d_left) < sao_thresh_y && abs(d_right) < sao_thresh_y) {
                    if (d_left > 0 && d_right > 0) {
                        let step = clamp((min(d_left, d_right) + 1) >> 2u, 1, 2);
                        vwg_y_packed[base + c] = clamp(cur - step, 0, 255);
                    } else if (d_left < 0 && d_right < 0) {
                        let step = clamp((min(-d_left, -d_right) + 1) >> 2u, 1, 2);
                        vwg_y_packed[base + c] = clamp(cur + step, 0, 255);
                    }
                }
            }
        }
    }
    let sao_thresh_c = max(beta_c >> 1u, 3);
    if (!is_scc_dct && lane < active_ch) {
        let row_off = lane * c_stride;
        for (var bx = 0u; bx < chroma_bx; bx = bx + 1u) {
            let base = row_off + bx * 8u;
            var cb_line: array<i32, 8>;
            var cr_line: array<i32, 8>;
            for (var c = 0u; c < 8u; c = c + 1u) {
                let cp = vwg_c_packed[base + c];
                cb_line[c] = i32(cp & 0xFFu);
                cr_line[c] = i32((cp >> 8u) & 0xFFu);
            }
            for (var c = 1u; c < 7u; c = c + 1u) {
                var cb_out = cb_line[c];
                let cb_dl = cb_out - cb_line[c - 1u];
                let cb_dr = cb_out - cb_line[c + 1u];
                if (abs(cb_dl) < sao_thresh_c && abs(cb_dr) < sao_thresh_c) {
                    if (cb_dl > 0 && cb_dr > 0) {
                        let step = clamp((min(cb_dl, cb_dr) + 1) >> 2u, 1, 2);
                        cb_out = clamp(cb_out - step, 0, 255);
                    } else if (cb_dl < 0 && cb_dr < 0) {
                        let step = clamp((min(-cb_dl, -cb_dr) + 1) >> 2u, 1, 2);
                        cb_out = clamp(cb_out + step, 0, 255);
                    }
                }
                var cr_out = cr_line[c];
                let cr_dl = cr_out - cr_line[c - 1u];
                let cr_dr = cr_out - cr_line[c + 1u];
                if (abs(cr_dl) < sao_thresh_c && abs(cr_dr) < sao_thresh_c) {
                    if (cr_dl > 0 && cr_dr > 0) {
                        let step = clamp((min(cr_dl, cr_dr) + 1) >> 2u, 1, 2);
                        cr_out = clamp(cr_out - step, 0, 255);
                    } else if (cr_dl < 0 && cr_dr < 0) {
                        let step = clamp((min(-cr_dl, -cr_dr) + 1) >> 2u, 1, 2);
                        cr_out = clamp(cr_out + step, 0, 255);
                    }
                }
                vwg_c_packed[base + c] = u32(cb_out) | (u32(cr_out) << 8u);
            }
        }
    }
    workgroupBarrier();

    // Chroma-from-Luma (CfL) Q6 least-squares fitting on screen-content DCT tiles (`is_scc_dct`).
    var my_cfl_yy: i32 = 0;
    var my_cfl_ycb: i32 = 0;
    var my_cfl_ycr: i32 = 0;
    if (is_scc_dct) {
        for (var idx = lane; idx < 4096u; idx = idx + 64u) {
            let py = idx >> 6u;
            let px = idx & 63u;
            if (py < desc.th && px < desc.tw) {
                let src_px = vtb_cur_bgra[(desc.y0 + py) * fb_w + (desc.x0 + px)];
                let sb = i32(src_px & 0xFFu);
                let sg = i32((src_px >> 8u) & 0xFFu);
                let sr = i32((src_px >> 16u) & 0xFFu);
                let cur_cb = rgb_to_cb(sr, sg, sb);
                let cur_cr = rgb_to_cr(sr, sg, sb);

                let cy = py >> 1u;
                let cx = px >> 1u;
                let py0 = cy * 2u;
                let py1 = min(py0 + 1u, max_y);
                let px0 = cx * 2u;
                let px1 = min(px0 + 1u, max_x);
                let y_avg = (vwg_y_packed[py0 * 64u + px0]
                    + vwg_y_packed[py0 * 64u + px1]
                    + vwg_y_packed[py1 * 64u + px0]
                    + vwg_y_packed[py1 * 64u + px1] + 2) >> 2u;
                let y_ac = vwg_y_packed[idx] - y_avg;
                let rc = vwg_c_packed[cy * 32u + cx];
                let rec_cb = i32(rc & 0xFFu);
                let rec_cr = i32((rc >> 8u) & 0xFFu);
                my_cfl_yy = my_cfl_yy + y_ac * y_ac;
                my_cfl_ycb = my_cfl_ycb + y_ac * (cur_cb - rec_cb);
                my_cfl_ycr = my_cfl_ycr + y_ac * (cur_cr - rec_cr);
            }
        }
    }
    vwg_inter_sum[lane] = my_cfl_yy;
    vwg_inter_sad[lane] = my_cfl_ycb;
    vwg_intra_sad[lane] = my_cfl_ycr;
    workgroupBarrier();

    for (var sr_cfl = 32u; sr_cfl > 0u; sr_cfl = sr_cfl >> 1u) {
        if (is_scc_dct && lane < sr_cfl) {
            vwg_inter_sum[lane] = vwg_inter_sum[lane] + vwg_inter_sum[lane + sr_cfl];
            vwg_inter_sad[lane] = vwg_inter_sad[lane] + vwg_inter_sad[lane + sr_cfl];
            vwg_intra_sad[lane] = vwg_intra_sad[lane] + vwg_intra_sad[lane + sr_cfl];
        }
        workgroupBarrier();
    }

    var alpha_cb: i32 = 0;
    var alpha_cr: i32 = 0;
    if (is_scc_dct) {
        alpha_cb = solve_cfl_q6(vwg_inter_sum[0], vwg_inter_sad[0]);
        alpha_cr = solve_cfl_q6(vwg_inter_sum[0], vwg_intra_sad[0]);
        if (lane == 0u) {
            let hdr_u = select(0u, 1u, is_inter)
                | 2u
                | ((u32(alpha_cb) & 0xFFu) << 8u)
                | ((u32(alpha_cr) & 0xFFu) << 16u);
            vtb_qblocks[qout_tile_base] = bitcast<i32>(hdr_u);
        }
    }

    // Write reconstructed BGRA directly into `vtb_ref_bgra` in VRAM!
    let max_scaled_x = max(scaled_w, 1u) - 1u;
    let max_scaled_y = max(scaled_h, 1u) - 1u;
    for (var idx = lane; idx < 4096u; idx = idx + 64u) {
        let py = idx >> 6u;
        let px = idx & 63u;
        if (py < desc.th && px < desc.tw) {
            var y_val = 0;
            var cp = 0u;
            if (scale == 1u) {
                y_val = vwg_y_packed[idx];
                cp = vwg_c_packed[(py >> 1u) * 32u + (px >> 1u)];
            } else if (scale == 2u) {
                let hy0 = py >> 1u;
                let hy1 = select(min(hy0 + 1u, max_scaled_y), hy0, (py & 1u) == 0u);
                let hx0 = px >> 1u;
                let hx1 = select(min(hx0 + 1u, max_scaled_x), hx0, (px & 1u) == 0u);
                y_val = (vwg_y_packed[hy0 * 32u + hx0]
                    + vwg_y_packed[hy0 * 32u + hx1]
                    + vwg_y_packed[hy1 * 32u + hx0]
                    + vwg_y_packed[hy1 * 32u + hx1] + 2) >> 2u;
                cp = vwg_c_packed[(hy0 >> 1u) * 16u + (hx0 >> 1u)];
            } else {
                let qy0 = py >> 2u;
                let qy1 = min(qy0 + 1u, max_scaled_y);
                let wy = i32(py & 3u);
                let wy0 = 4 - wy;
                let qx0 = px >> 2u;
                let qx1 = min(qx0 + 1u, max_scaled_x);
                let wx = i32(px & 3u);
                let wx0 = 4 - wx;
                let r0 = qy0 * 16u;
                let r1 = qy1 * 16u;
                let top = vwg_y_packed[r0 + qx0] * wx0 + vwg_y_packed[r0 + qx1] * wx;
                let bot = vwg_y_packed[r1 + qx0] * wx0 + vwg_y_packed[r1 + qx1] * wx;
                y_val = (top * wy0 + bot * wy + 8) >> 4u;
                cp = vwg_c_packed[(qy0 >> 1u) * 8u + (qx0 >> 1u)];
            }
            var cb_val = i32(cp & 0xFFu);
            var cr_val = i32((cp >> 8u) & 0xFFu);
            if (is_scc_dct) {
                let cy = py >> 1u;
                let cx = px >> 1u;
                let py0 = cy * 2u;
                let py1 = min(py0 + 1u, max_y);
                let px0 = cx * 2u;
                let px1 = min(px0 + 1u, max_x);
                let y_avg = (vwg_y_packed[py0 * 64u + px0]
                    + vwg_y_packed[py0 * 64u + px1]
                    + vwg_y_packed[py1 * 64u + px0]
                    + vwg_y_packed[py1 * 64u + px1] + 2) >> 2u;
                let y_ac = y_val - y_avg;
                cb_val = clamp(cb_val + ((alpha_cb * y_ac + 32) >> 6u), 0, 255);
                cr_val = clamp(cr_val + ((alpha_cr * y_ac + 32) >> 6u), 0, 255);
            }
            vtb_ref_bgra[(desc.y0 + py) * fb_w + (desc.x0 + px)] = ycbcr_to_bgra(y_val, cb_val, cr_val, 255);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Refresh / Alpha Tile Gather & Scatter Helpers
// mode == 0: gather `(cur_tile, ref_tile)` into `tile_io` for idle lossless refresh
// mode == 1: commit `cur_bgra -> ref_bgra` in VRAM for refined tiles
// mode == 2: scatter `tile_io[i * 4096 ..]` into `ref_bgra` for rare alpha tiles
// ---------------------------------------------------------------------------

struct TileSyncParams {
    fb_w: u32,
    fb_h: u32,
    num_rects: u32,
    mode: u32,
}

struct TileRect {
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
}

@group(0) @binding(0) var<uniform> sync_params: TileSyncParams;
@group(0) @binding(1) var<storage, read> sync_rects: array<TileRect>;
@group(0) @binding(2) var<storage, read> sync_cur_bgra: array<u32>;
@group(0) @binding(3) var<storage, read_write> sync_ref_bgra: array<u32>;
@group(0) @binding(4) var<storage, read_write> sync_tile_io: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn sync_vram_tiles(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ridx = wid.x;
    if (ridx >= sync_params.num_rects) {
        return;
    }
    let rect = sync_rects[ridx];
    let lane = lid.x;
    let fb_w = sync_params.fb_w;

    if (sync_params.mode == 0u) {
        let base_out = ridx * 8192u;
        for (var i = lane; i < 4096u; i = i + 64u) {
            let py = i >> 6u;
            let px = i & 63u;
            if (py < rect.th && px < rect.tw) {
                let fb_idx = (rect.y0 + py) * fb_w + (rect.x0 + px);
                sync_tile_io[base_out + i] = sync_cur_bgra[fb_idx];
                sync_tile_io[base_out + 4096u + i] = sync_ref_bgra[fb_idx];
            } else {
                sync_tile_io[base_out + i] = 0u;
                sync_tile_io[base_out + 4096u + i] = 0u;
            }
        }
    } else if (sync_params.mode == 1u) {
        if (lane < rect.th) {
            let row = (rect.y0 + lane) * fb_w + rect.x0;
            for (var px = 0u; px < rect.tw; px = px + 1u) {
                sync_ref_bgra[row + px] = sync_cur_bgra[row + px];
            }
        }
    } else {
        let base_in = ridx * 4096u;
        for (var i = lane; i < 4096u; i = i + 64u) {
            let py = i >> 6u;
            let px = i & 63u;
            if (py < rect.th && px < rect.tw) {
                let fb_idx = (rect.y0 + py) * fb_w + (rect.x0 + px);
                sync_ref_bgra[fb_idx] = sync_tile_io[base_in + i];
            }
        }
    }
}
