struct TileDesc {
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    pred_x: u32,
    pred_y: u32,
    has_alpha: u32,
    use_inter: u32,
}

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

// ---------------------------------------------------------------------------
// Batched Full-Res 64x64 Tile Encoder Pipeline (Y + Cb + Cr)
// Workgroup size: 64 threads (8x8). Each workgroup processes ONE 64x64 tile:
// 1. Extracts 64x64 BGRA from `cur_bgra` (and `pred_bgra` if `use_inter != 0`),
//    converts to BT.601 YCbCr 4:2:0, and computes the 64x64 Y + 32x32 Cb + 32x32 Cr residuals.
// 2. Loops over all 80 8x8 DCT blocks (64 Y + 16 Cb + 16 Cr):
//    - Forward 2D 8x8 DCT -> Quantize -> store to `tile_qblocks[tidx * 96 + blk]`
//    - Dequantize -> Inverse 2D 8x8 IDCT -> Reconstruct clamped [0..255] Y, Cb, Cr planes
// 3. Converts reconstructed 64x64 Y + 32x32 Cb/Cr back to `recon_bgra` in-place!
// ---------------------------------------------------------------------------

struct TileBatchParams {
    fb_w: u32,
    fb_h: u32,
    num_tiles: u32,
    _pad0: u32,
    luma_q: array<vec4<i32>, 16>,
    chroma_q: array<vec4<i32>, 16>,
}

@group(0) @binding(0) var<uniform> tb_params: TileBatchParams;
@group(0) @binding(1) var<storage, read> tb_descs: array<TileDesc>;
@group(0) @binding(2) var<storage, read> tb_cur_bgra: array<u32>;
@group(0) @binding(3) var<storage, read> tb_pred_bgra: array<u32>;
@group(0) @binding(4) var<storage, read_write> tb_qblocks: array<i32>;
@group(0) @binding(5) var<storage, read_write> tb_recon_bgra: array<u32>;

// Pack two 16-bit signed integers `[-255, 255]` into one `i32` (`low 16 bits = v0`, `high 16 bits = v1`).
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

fn sample_pred_rgb_hpel(
    base_sx: u32,
    base_sy: u32,
    px: u32,
    py: u32,
    max_x: u32,
    max_y: u32,
    hx: u32,
    hy: u32,
    fb_w: u32,
) -> vec3<i32> {
    let cx0 = min(px, max_x);
    let cy0 = min(py, max_y);
    let p00 = tb_pred_bgra[(base_sy + cy0) * fb_w + (base_sx + cx0)];
    let b00 = i32(p00 & 0xFFu);
    let g00 = i32((p00 >> 8u) & 0xFFu);
    let r00 = i32((p00 >> 16u) & 0xFFu);
    if (hx == 0u && hy == 0u) {
        return vec3<i32>(r00, g00, b00);
    }
    let cx1 = min(cx0 + hx, max_x);
    let cy1 = min(cy0 + hy, max_y);
    if (hx == 1u && hy == 0u) {
        let p01 = tb_pred_bgra[(base_sy + cy0) * fb_w + (base_sx + cx1)];
        return vec3<i32>(
            (r00 + i32((p01 >> 16u) & 0xFFu) + 1) >> 1u,
            (g00 + i32((p01 >> 8u) & 0xFFu) + 1) >> 1u,
            (b00 + i32(p01 & 0xFFu) + 1) >> 1u,
        );
    }
    if (hx == 0u && hy == 1u) {
        let p10 = tb_pred_bgra[(base_sy + cy1) * fb_w + (base_sx + cx0)];
        return vec3<i32>(
            (r00 + i32((p10 >> 16u) & 0xFFu) + 1) >> 1u,
            (g00 + i32((p10 >> 8u) & 0xFFu) + 1) >> 1u,
            (b00 + i32(p10 & 0xFFu) + 1) >> 1u,
        );
    }
    let p01 = tb_pred_bgra[(base_sy + cy0) * fb_w + (base_sx + cx1)];
    let p10 = tb_pred_bgra[(base_sy + cy1) * fb_w + (base_sx + cx0)];
    let p11 = tb_pred_bgra[(base_sy + cy1) * fb_w + (base_sx + cx1)];
    return vec3<i32>(
        (r00 + i32((p01 >> 16u) & 0xFFu) + i32((p10 >> 16u) & 0xFFu) + i32((p11 >> 16u) & 0xFFu) + 2) >> 2u,
        (g00 + i32((p01 >> 8u) & 0xFFu) + i32((p10 >> 8u) & 0xFFu) + i32((p11 >> 8u) & 0xFFu) + 2) >> 2u,
        (b00 + i32(p01 & 0xFFu) + i32(p10 & 0xFFu) + i32(p11 & 0xFFu) + 2) >> 2u,
    );
}

// Total workgroup shared memory:
// - `wg_y_packed`: 4096 i32s (16 KB) -> low 16 bits = cur_y, high 16 bits = ref_y
// - `wg_c_packed`: 1024 i32s (4 KB)  -> byte 0 = cur_cb, byte 1 = cur_cr, byte 2 = ref_cb, byte 3 = ref_cr
// - `wg_multi_blk` + `wg_multi_tmp` + `wg_multi_ref`: 3 * 512 i32s (6 KB)
// - `wg_inter_sum` + `wg_inter_sad` + `wg_intra_sad`: 3 * 64 i32s (0.75 KB)
// Total = 26.75 KB -> fits 2 workgroups per RDNA2 LDS (64 KB), doubling CU occupancy!
var<workgroup> wg_y_packed: array<i32, 4096>;
var<workgroup> wg_c_packed: array<u32, 1024>;
var<workgroup> wg_inter_sum: array<i32, 64>;
var<workgroup> wg_inter_sad: array<i32, 64>;
var<workgroup> wg_intra_sad: array<i32, 64>;
var<workgroup> wg_use_inter: u32;
var<workgroup> wg_multi_blk: array<i32, 512>;
var<workgroup> wg_multi_tmp: array<i32, 512>;
var<workgroup> wg_multi_ref: array<i32, 512>;

fn get_luma_q(idx: u32) -> i32 {
    let v = tb_params.luma_q[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn get_chroma_q(idx: u32) -> i32 {
    let v = tb_params.chroma_q[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

// Whether 8x8 block `blk` is plain where its prediction is not: specks of the old content would show
// on it. Limits as in `old_content_would_show`.
fn old_content_shows(blk: u32, dim: u32) -> bool {
    let base = (blk / (dim / 8u)) * 8u * dim + (blk % (dim / 8u)) * 8u;
    var low = vec2<i32>(65535);
    var high = vec2<i32>(-65535);
    for (var k = 0u; k < 64u; k = k + 1u) {
        let px = wg_y_packed[base + (k >> 3u) * dim + (k & 7u)];
        let y = vec2<i32>(unpack_i16_lo(px), unpack_i16_hi(px));
        low = min(low, y);
        high = max(high, y);
    }
    return high.x - low.x <= 2 && high.y - low.y > 16;
}

@compute @workgroup_size(64, 1, 1)
fn encode_fullres_tiles_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tidx = wid.x;
    if (tidx >= tb_params.num_tiles) {
        return;
    }
    let desc = tb_descs[tidx];
    let lane = lid.x;
    let max_x = desc.tw - 1u;
    let max_y = desc.th - 1u;

    // 1. Extract 64x64 Y and 32x32 Cb/Cr from cur_bgra & pred_bgra in a single pass!
    var my_sum_y = 0;
    var my_inter_sad = 0;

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

        let p00 = tb_cur_bgra[sy0 * tb_params.fb_w + sx0];
        let p01 = tb_cur_bgra[sy0 * tb_params.fb_w + sx1];
        let p10 = tb_cur_bgra[sy1 * tb_params.fb_w + sx0];
        let p11 = tb_cur_bgra[sy1 * tb_params.fb_w + sx1];

        let b00 = i32(p00 & 0xFFu); let g00 = i32((p00 >> 8u) & 0xFFu); let r00 = i32((p00 >> 16u) & 0xFFu);
        let b01 = i32(p01 & 0xFFu); let g01 = i32((p01 >> 8u) & 0xFFu); let r01 = i32((p01 >> 16u) & 0xFFu);
        let b10 = i32(p10 & 0xFFu); let g10 = i32((p10 >> 8u) & 0xFFu); let r10 = i32((p10 >> 16u) & 0xFFu);
        let b11 = i32(p11 & 0xFFu); let g11 = i32((p11 >> 8u) & 0xFFu); let r11 = i32((p11 >> 16u) & 0xFFu);

        let y00 = rgb_to_y(r00, g00, b00);
        let y01 = rgb_to_y(r01, g01, b01);
        let y10 = rgb_to_y(r10, g10, b10);
        let y11 = rgb_to_y(r11, g11, b11);

        let cb_cur = (rgb_to_cb(r00, g00, b00) + rgb_to_cb(r01, g01, b01) + rgb_to_cb(r10, g10, b10) + rgb_to_cb(r11, g11, b11) + 2) >> 2u;
        let cr_cur = (rgb_to_cr(r00, g00, b00) + rgb_to_cr(r01, g01, b01) + rgb_to_cr(r10, g10, b10) + rgb_to_cr(r11, g11, b11) + 2) >> 2u;

        let base_sx = desc.pred_x >> 1u;
        let base_sy = desc.pred_y >> 1u;
        let hx = desc.pred_x & 1u;
        let hy = desc.pred_y & 1u;
        let rgb00 = sample_pred_rgb_hpel(base_sx, base_sy, px0, py0, max_x, max_y, hx, hy, tb_params.fb_w);
        let rgb01 = sample_pred_rgb_hpel(base_sx, base_sy, px1, py0, max_x, max_y, hx, hy, tb_params.fb_w);
        let rgb10 = sample_pred_rgb_hpel(base_sx, base_sy, px0, py1, max_x, max_y, hx, hy, tb_params.fb_w);
        let rgb11 = sample_pred_rgb_hpel(base_sx, base_sy, px1, py1, max_x, max_y, hx, hy, tb_params.fb_w);
        let rr00 = rgb00.x; let rg00 = rgb00.y; let rb00 = rgb00.z;
        let rr01 = rgb01.x; let rg01 = rgb01.y; let rb01 = rgb01.z;
        let rr10 = rgb10.x; let rg10 = rgb10.y; let rb10 = rgb10.z;
        let rr11 = rgb11.x; let rg11 = rgb11.y; let rb11 = rgb11.z;

        let ry00 = rgb_to_y(rr00, rg00, rb00);
        let ry01 = rgb_to_y(rr01, rg01, rb01);
        let ry10 = rgb_to_y(rr10, rg10, rb10);
        let ry11 = rgb_to_y(rr11, rg11, rb11);

        wg_y_packed[py0 * 64u + px0] = pack_i16x2(y00, ry00);
        wg_y_packed[py0 * 64u + px1] = pack_i16x2(y01, ry01);
        wg_y_packed[py1 * 64u + px0] = pack_i16x2(y10, ry10);
        wg_y_packed[py1 * 64u + px1] = pack_i16x2(y11, ry11);

        let cb_ref = (rgb_to_cb(rr00, rg00, rb00) + rgb_to_cb(rr01, rg01, rb01) + rgb_to_cb(rr10, rg10, rb10) + rgb_to_cb(rr11, rg11, rb11) + 2) >> 2u;
        let cr_ref = (rgb_to_cr(rr00, rg00, rb00) + rgb_to_cr(rr01, rg01, rb01) + rgb_to_cr(rr10, rg10, rb10) + rgb_to_cr(rr11, rg11, rb11) + 2) >> 2u;
        wg_c_packed[qidx] = u32(cb_cur) | (u32(cr_cur) << 8u) | (u32(cb_ref) << 16u) | (u32(cr_ref) << 24u);

        if ((cx & 1u) == 0u) {
            my_sum_y = my_sum_y + y00 + y10;
            my_inter_sad = my_inter_sad + abs(y00 - ry00) + abs(y10 - ry10);
        }
    }
    wg_inter_sum[lane] = my_sum_y;
    wg_inter_sad[lane] = my_inter_sad;
    workgroupBarrier();

    // Reduce sum_y across 64 threads using a 6-step parallel tree reduction.
    for (var stride_r = 32u; stride_r > 0u; stride_r = stride_r >> 1u) {
        if (lane < stride_r) {
            wg_inter_sum[lane] = wg_inter_sum[lane] + wg_inter_sum[lane + stride_r];
            wg_inter_sad[lane] = wg_inter_sad[lane] + wg_inter_sad[lane + stride_r];
        }
        workgroupBarrier();
    }
    let mean_y = wg_inter_sum[0] / 1024;
    let total_inter_sad = wg_inter_sad[0];

    var my_intra_sad = 0;
    for (var sidx = lane; sidx < 1024u; sidx = sidx + 64u) {
        let cur_y_val = unpack_i16_lo(wg_y_packed[sidx * 4u]);
        my_intra_sad = my_intra_sad + abs(cur_y_val - mean_y);
    }
    if (old_content_shows(lane, 64u)) {
        // More than all of the tile can add up to, so that it is not predicted.
        my_intra_sad = my_intra_sad - 1048576;
    }
    wg_intra_sad[lane] = my_intra_sad;
    workgroupBarrier();

    for (var stride_r = 32u; stride_r > 0u; stride_r = stride_r >> 1u) {
        if (lane < stride_r) {
            wg_intra_sad[lane] = wg_intra_sad[lane] + wg_intra_sad[lane + stride_r];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let total_intra_sad = wg_intra_sad[0];
        let use_inter = select(0u, 1u, ((desc.use_inter & 1u) != 0u) && (total_inter_sad * 10 <= total_intra_sad * 9));
        wg_use_inter = use_inter;
    }
    workgroupBarrier();

    let is_inter = wg_use_inter != 0u;
    let is_scc_dct = (desc.use_inter & 2u) != 0u;
    let luma_bx = (desc.tw + 7u) >> 3u;
    let luma_by = (desc.th + 7u) >> 3u;
    let chroma_w = (desc.tw + 1u) >> 1u;
    let chroma_h = (desc.th + 1u) >> 1u;
    let chroma_bx = (chroma_w + 7u) >> 3u;
    let chroma_by = (chroma_h + 7u) >> 3u;
    let num_luma = luma_bx * luma_by;
    let num_chroma = chroma_bx * chroma_by;
    let total_active_blocks = num_luma + 2u * num_chroma;

    let qout_tile_base = tidx * 3073u;
    if (lane == 0u) {
        tb_qblocks[qout_tile_base] = select(0, 1, is_inter);
    }
    let qout_blocks_base = qout_tile_base + 1u;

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
                    let p_idx = (by * 8u + br) * 64u + (bx * 8u + bc);
                    let yp = wg_y_packed[p_idx];
                    let cur_y = unpack_i16_lo(yp);
                    let rv = select(128, unpack_i16_hi(yp), is_inter);
                    wg_multi_ref[elem] = rv;
                    var diff_y = cur_y - rv;
                    let q0_y = get_luma_q(0u);
                    let ng_y = select(select(0, 1, q0_y >= 10), 2, q0_y >= 18);
                    if (is_inter && !is_scc_dct && ng_y > 0 && abs(diff_y) <= ng_y) {
                        diff_y = 0;
                    }
                    wg_multi_blk[elem] = diff_y;
                } else {
                    let c_seq = select(seq_blk - num_luma - num_chroma, seq_blk - num_luma, is_cb);
                    let by = c_seq / chroma_bx;
                    let bx = c_seq % chroma_bx;
                    let p_idx = (by * 8u + br) * 32u + (bx * 8u + bc);
                    let cp = wg_c_packed[p_idx];
                    let cur_c = i32(select((cp >> 8u) & 0xFFu, cp & 0xFFu, is_cb));
                    let ref_c = i32(select((cp >> 24u) & 0xFFu, (cp >> 16u) & 0xFFu, is_cb));
                    let rv = select(128, ref_c, is_inter);
                    wg_multi_ref[elem] = rv;
                    var diff_c = cur_c - rv;
                    let q0_c = get_chroma_q(0u);
                    let ng_c = select(select(0, 1, q0_c >= 10), 2, q0_c >= 18);
                    if (is_inter && !is_scc_dct && ng_c > 0 && abs(diff_c) <= ng_c) {
                        diff_c = 0;
                    }
                    wg_multi_blk[elem] = diff_c;
                }
            }
        }
        workgroupBarrier();

        // Forward 1D DCT along rows (shift = 11): 64 threads = 8 blocks * 8 rows/block!
        let local_blk = lane >> 3u;
        let line_idx = lane & 7u;
        let seq_blk_lane = b_batch * 8u + local_blk;
        let is_y_lane = seq_blk_lane < num_luma;
        let is_cb_lane = !is_y_lane && (seq_blk_lane < num_luma + num_chroma);

        if (seq_blk_lane < total_active_blocks) {
            let ro = local_blk * 64u + line_idx * 8u;
            let x0 = wg_multi_blk[ro];
            let x1 = wg_multi_blk[ro + 1u];
            let x2 = wg_multi_blk[ro + 2u];
            let x3 = wg_multi_blk[ro + 3u];
            let x4 = wg_multi_blk[ro + 4u];
            let x5 = wg_multi_blk[ro + 5u];
            let x6 = wg_multi_blk[ro + 6u];
            let x7 = wg_multi_blk[ro + 7u];

            let s0 = x0 + x7;
            let s1 = x1 + x6;
            let s2 = x2 + x5;
            let s3 = x3 + x4;
            let d0 = x0 - x7;
            let d1 = x1 - x6;
            let d2 = x2 - x5;
            let d3 = x3 - x4;

            wg_multi_tmp[ro]      = (C4 * (s0 + s1 + s2 + s3) + 1024) >> 11u;
            wg_multi_tmp[ro + 1u] = (C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3 + 1024) >> 11u;
            wg_multi_tmp[ro + 2u] = (C2 * s0 + C6 * s1 - C6 * s2 - C2 * s3 + 1024) >> 11u;
            wg_multi_tmp[ro + 3u] = (C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3 + 1024) >> 11u;
            wg_multi_tmp[ro + 4u] = (C4 * (s0 - s1 - s2 + s3) + 1024) >> 11u;
            wg_multi_tmp[ro + 5u] = (C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3 + 1024) >> 11u;
            wg_multi_tmp[ro + 6u] = (C6 * s0 - C2 * s1 + C2 * s2 - C6 * s3 + 1024) >> 11u;
            wg_multi_tmp[ro + 7u] = (C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3 + 1024) >> 11u;
        }
        workgroupBarrier();

        // Forward 1D DCT along columns (shift = 17): 64 threads = 8 blocks * 8 columns/block!
        if (seq_blk_lane < total_active_blocks) {
            let co = local_blk * 64u + line_idx;
            let x0 = wg_multi_tmp[co];
            let x1 = wg_multi_tmp[co + 8u];
            let x2 = wg_multi_tmp[co + 16u];
            let x3 = wg_multi_tmp[co + 24u];
            let x4 = wg_multi_tmp[co + 32u];
            let x5 = wg_multi_tmp[co + 40u];
            let x6 = wg_multi_tmp[co + 48u];
            let x7 = wg_multi_tmp[co + 56u];

            let s0 = x0 + x7;
            let s1 = x1 + x6;
            let s2 = x2 + x5;
            let s3 = x3 + x4;
            let d0 = x0 - x7;
            let d1 = x1 - x6;
            let d2 = x2 - x5;
            let d3 = x3 - x4;

            wg_multi_blk[co]       = (C4 * (s0 + s1 + s2 + s3) + 65536) >> 17u;
            wg_multi_blk[co + 8u]  = (C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3 + 65536) >> 17u;
            wg_multi_blk[co + 16u] = (C2 * s0 + C6 * s1 - C6 * s2 - C2 * s3 + 65536) >> 17u;
            wg_multi_blk[co + 24u] = (C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3 + 65536) >> 17u;
            wg_multi_blk[co + 32u] = (C4 * (s0 - s1 - s2 + s3) + 65536) >> 17u;
            wg_multi_blk[co + 40u] = (C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3 + 65536) >> 17u;
            wg_multi_blk[co + 48u] = (C6 * s0 - C2 * s1 + C2 * s2 - C6 * s3 + 65536) >> 17u;
            wg_multi_blk[co + 56u] = (C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3 + 65536) >> 17u;
        }
        workgroupBarrier();

        // Quantize + pack pairs to `tb_qblocks` + dequantize in-place!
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
                let q0_step = select(get_chroma_q(k0), get_luma_q(k0), is_y);
                let q1_step = select(get_chroma_q(k1), get_luma_q(k1), is_y);
                let q0_plane = select(get_chroma_q(0u), get_luma_q(0u), is_y);
                let dz = is_inter && !is_scc_dct && q0_plane >= 7;
                let q0 = select(quantize_div(wg_multi_blk[e0], q0_step), quantize_div_deadzone(wg_multi_blk[e0], q0_step), dz && k0 > 0u);
                let q1 = select(quantize_div(wg_multi_blk[e1], q1_step), quantize_div_deadzone(wg_multi_blk[e1], q1_step), dz);
                let packed = (u32(q0) & 0xFFFFu) | ((u32(q1) & 0xFFFFu) << 16u);
                tb_qblocks[qout_blocks_base + seq_blk * 32u + p_k] = bitcast<i32>(packed);
                wg_multi_blk[e0] = clamp(q0 * q0_step, -32768, 32768);
                wg_multi_blk[e1] = clamp(q1 * q1_step, -32768, 32768);
            }
        }
        workgroupBarrier();

        // Inverse 1D IDCT along columns (shift = 11): 64 threads = 8 blocks * 8 columns/block!
        if (seq_blk_lane < total_active_blocks) {
            let co = local_blk * 64u + line_idx;
            let x0 = wg_multi_blk[co];
            let x1 = wg_multi_blk[co + 8u];
            let x2 = wg_multi_blk[co + 16u];
            let x3 = wg_multi_blk[co + 24u];
            let x4 = wg_multi_blk[co + 32u];
            let x5 = wg_multi_blk[co + 40u];
            let x6 = wg_multi_blk[co + 48u];
            let x7 = wg_multi_blk[co + 56u];

            let a0 = C4 * (x0 + x4);
            let a1 = C4 * (x0 - x4);
            let b0 = C2 * x2 + C6 * x6;
            let b1 = C6 * x2 - C2 * x6;
            let e0 = a0 + b0;
            let e1 = a1 + b1;
            let e2 = a1 - b1;
            let e3 = a0 - b0;

            let o0 = C1 * x1 + C3 * x3 + C5 * x5 + C7 * x7;
            let o1 = C3 * x1 - C7 * x3 - C1 * x5 - C5 * x7;
            let o2 = C5 * x1 - C1 * x3 + C7 * x5 + C3 * x7;
            let o3 = C7 * x1 - C5 * x3 + C3 * x5 - C1 * x7;

            wg_multi_tmp[co]       = (e0 + o0 + 1024) >> 11u;
            wg_multi_tmp[co + 8u]  = (e1 + o1 + 1024) >> 11u;
            wg_multi_tmp[co + 16u] = (e2 + o2 + 1024) >> 11u;
            wg_multi_tmp[co + 24u] = (e3 + o3 + 1024) >> 11u;
            wg_multi_tmp[co + 32u] = (e3 - o3 + 1024) >> 11u;
            wg_multi_tmp[co + 40u] = (e2 - o2 + 1024) >> 11u;
            wg_multi_tmp[co + 48u] = (e1 - o1 + 1024) >> 11u;
            wg_multi_tmp[co + 56u] = (e0 - o0 + 1024) >> 11u;
        }
        workgroupBarrier();

        // Inverse 1D IDCT along rows (shift = 17) + Reconstruct plane: 64 threads = 8 blocks * 8 rows/block!
        var y_out: array<i32, 8>;
        if (seq_blk_lane < total_active_blocks) {
            let ro = local_blk * 64u + line_idx * 8u;
            let x0 = wg_multi_tmp[ro];
            let x1 = wg_multi_tmp[ro + 1u];
            let x2 = wg_multi_tmp[ro + 2u];
            let x3 = wg_multi_tmp[ro + 3u];
            let x4 = wg_multi_tmp[ro + 4u];
            let x5 = wg_multi_tmp[ro + 5u];
            let x6 = wg_multi_tmp[ro + 6u];
            let x7 = wg_multi_tmp[ro + 7u];

            let a0 = C4 * (x0 + x4);
            let a1 = C4 * (x0 - x4);
            let b0 = C2 * x2 + C6 * x6;
            let b1 = C6 * x2 - C2 * x6;
            let e0 = a0 + b0;
            let e1 = a1 + b1;
            let e2 = a1 - b1;
            let e3 = a0 - b0;

            let o0 = C1 * x1 + C3 * x3 + C5 * x5 + C7 * x7;
            let o1 = C3 * x1 - C7 * x3 - C1 * x5 - C5 * x7;
            let o2 = C5 * x1 - C1 * x3 + C7 * x5 + C3 * x7;
            let o3 = C7 * x1 - C5 * x3 + C3 * x5 - C1 * x7;

            y_out[0] = clamp(wg_multi_ref[ro]      + ((e0 + o0 + 65536) >> 17u), 0, 255);
            y_out[1] = clamp(wg_multi_ref[ro + 1u] + ((e1 + o1 + 65536) >> 17u), 0, 255);
            y_out[2] = clamp(wg_multi_ref[ro + 2u] + ((e2 + o2 + 65536) >> 17u), 0, 255);
            y_out[3] = clamp(wg_multi_ref[ro + 3u] + ((e3 + o3 + 65536) >> 17u), 0, 255);
            y_out[4] = clamp(wg_multi_ref[ro + 4u] + ((e3 - o3 + 65536) >> 17u), 0, 255);
            y_out[5] = clamp(wg_multi_ref[ro + 5u] + ((e2 - o2 + 65536) >> 17u), 0, 255);
            y_out[6] = clamp(wg_multi_ref[ro + 6u] + ((e1 - o1 + 65536) >> 17u), 0, 255);
            y_out[7] = clamp(wg_multi_ref[ro + 7u] + ((e0 - o0 + 65536) >> 17u), 0, 255);

            if (is_y_lane) {
                let by = seq_blk_lane / luma_bx;
                let bx = seq_blk_lane % luma_bx;
                let dst_base = (by * 8u + line_idx) * 64u + bx * 8u;
                for (var c = 0u; c < 8u; c = c + 1u) {
                    wg_y_packed[dst_base + c] = y_out[c];
                }
            } else if (is_cb_lane) {
                let c_seq = seq_blk_lane - num_luma;
                let by = c_seq / chroma_bx;
                let bx = c_seq % chroma_bx;
                let dst_base = (by * 8u + line_idx) * 32u + bx * 8u;
                for (var c = 0u; c < 8u; c = c + 1u) {
                    let c_idx = dst_base + c;
                    wg_c_packed[c_idx] = (wg_c_packed[c_idx] & 0xFFFFFF00u) | u32(y_out[c]);
                }
            }
        }
        // On partial tiles (`tw <= 48` or `th <= 48`), Cb and Cr blocks can land in the same
        // 8-block batch and update adjacent bytes of `wg_c_packed` across subgroups.
        workgroupBarrier();
        if (seq_blk_lane < total_active_blocks && !is_y_lane && !is_cb_lane) {
            let c_seq = seq_blk_lane - num_luma - num_chroma;
            let by = c_seq / chroma_bx;
            let bx = c_seq % chroma_bx;
            let dst_base = (by * 8u + line_idx) * 32u + bx * 8u;
            for (var c = 0u; c < 8u; c = c + 1u) {
                let c_idx = dst_base + c;
                wg_c_packed[c_idx] = (wg_c_packed[c_idx] & 0xFFFF00FFu) | (u32(y_out[c]) << 8u);
            }
        }
        workgroupBarrier();
    }

    // 2b. In-loop 4-tap 8x8 boundary deblocking filter across reconstructed Y (`wg_y_packed`) and Cb/Cr (`wg_c_packed`).
    //     Gated OFF on screen-content DCT tiles (`is_scc_dct`) to preserve sharp 1px UI/glyph edges.
    let luma_q0 = get_luma_q(0u);
    let beta_y = clamp(luma_q0 + 4, 6, 36);
    let tc_y = clamp((luma_q0 + 3) >> 2u, 1, 10);
    let chroma_q0 = get_chroma_q(0u);
    let beta_c = clamp(chroma_q0 + 4, 6, 36);
    let tc_c = clamp((chroma_q0 + 3) >> 2u, 1, 10);

    // Vertical 8x8 boundaries on Y (lane = row `0..63`) and Cb/Cr (lane `0..31` = row `0..31`)
    let active_yh = min(luma_by * 8u, 64u);
    if (!is_scc_dct && lane < active_yh) {
        let row_off = lane * 64u;
        for (var bx = 1u; bx < luma_bx; bx = bx + 1u) {
            let x = bx * 8u;
            let p1 = wg_y_packed[row_off + x - 2u];
            let p0 = wg_y_packed[row_off + x - 1u];
            let q0 = wg_y_packed[row_off + x];
            let q1 = wg_y_packed[row_off + x + 1u];
            if (abs(p0 - q0) < beta_y && abs(p1 - p0) < (beta_y >> 1u) && abs(q1 - q0) < (beta_y >> 1u)) {
                let delta = clamp(((q0 - p0) * 3 + (p1 - q1) + 4) >> 3u, -tc_y, tc_y);
                let delta1 = clamp(delta >> 1u, -(tc_y >> 1u), tc_y >> 1u);
                wg_y_packed[row_off + x - 2u] = clamp(p1 + delta1, 0, 255);
                wg_y_packed[row_off + x - 1u] = clamp(p0 + delta, 0, 255);
                wg_y_packed[row_off + x]      = clamp(q0 - delta, 0, 255);
                wg_y_packed[row_off + x + 1u] = clamp(q1 - delta1, 0, 255);
            }
        }
    }
    let active_ch = min(chroma_by * 8u, 32u);
    if (!is_scc_dct && lane < active_ch) {
        let row_off = lane * 32u;
        for (var bx = 1u; bx < chroma_bx; bx = bx + 1u) {
            let x = bx * 8u;
            let cp_p1 = wg_c_packed[row_off + x - 2u];
            let cp_p0 = wg_c_packed[row_off + x - 1u];
            let cp_q0 = wg_c_packed[row_off + x];
            let cp_q1 = wg_c_packed[row_off + x + 1u];

            var cb_p1 = i32(cp_p1 & 0xFFu); var cr_p1 = i32((cp_p1 >> 8u) & 0xFFu);
            var cb_p0 = i32(cp_p0 & 0xFFu); var cr_p0 = i32((cp_p0 >> 8u) & 0xFFu);
            var cb_q0 = i32(cp_q0 & 0xFFu); var cr_q0 = i32((cp_q0 >> 8u) & 0xFFu);
            var cb_q1 = i32(cp_q1 & 0xFFu); var cr_q1 = i32((cp_q1 >> 8u) & 0xFFu);

            if (abs(cb_p0 - cb_q0) < beta_c && abs(cb_p1 - cb_p0) < (beta_c >> 1u) && abs(cb_q1 - cb_q0) < (beta_c >> 1u)) {
                let d = clamp(((cb_q0 - cb_p0) * 3 + (cb_p1 - cb_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cb_p1 = clamp(cb_p1 + d1, 0, 255);
                cb_p0 = clamp(cb_p0 + d, 0, 255);
                cb_q0 = clamp(cb_q0 - d, 0, 255);
                cb_q1 = clamp(cb_q1 - d1, 0, 255);
            }
            if (abs(cr_p0 - cr_q0) < beta_c && abs(cr_p1 - cr_p0) < (beta_c >> 1u) && abs(cr_q1 - cr_q0) < (beta_c >> 1u)) {
                let d = clamp(((cr_q0 - cr_p0) * 3 + (cr_p1 - cr_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cr_p1 = clamp(cr_p1 + d1, 0, 255);
                cr_p0 = clamp(cr_p0 + d, 0, 255);
                cr_q0 = clamp(cr_q0 - d, 0, 255);
                cr_q1 = clamp(cr_q1 - d1, 0, 255);
            }
            wg_c_packed[row_off + x - 2u] = u32(cb_p1) | (u32(cr_p1) << 8u);
            wg_c_packed[row_off + x - 1u] = u32(cb_p0) | (u32(cr_p0) << 8u);
            wg_c_packed[row_off + x]      = u32(cb_q0) | (u32(cr_q0) << 8u);
            wg_c_packed[row_off + x + 1u] = u32(cb_q1) | (u32(cr_q1) << 8u);
        }
    }
    workgroupBarrier();

    // Horizontal 8x8 boundaries on Y (lane = col `0..63`) and Cb/Cr (lane `0..31` = col `0..31`)
    let active_yw = min(luma_bx * 8u, 64u);
    if (!is_scc_dct && lane < active_yw) {
        let x = lane;
        for (var by = 1u; by < luma_by; by = by + 1u) {
            let y = by * 8u;
            let p1 = wg_y_packed[(y - 2u) * 64u + x];
            let p0 = wg_y_packed[(y - 1u) * 64u + x];
            let q0 = wg_y_packed[y * 64u + x];
            let q1 = wg_y_packed[(y + 1u) * 64u + x];
            if (abs(p0 - q0) < beta_y && abs(p1 - p0) < (beta_y >> 1u) && abs(q1 - q0) < (beta_y >> 1u)) {
                let delta = clamp(((q0 - p0) * 3 + (p1 - q1) + 4) >> 3u, -tc_y, tc_y);
                let delta1 = clamp(delta >> 1u, -(tc_y >> 1u), tc_y >> 1u);
                wg_y_packed[(y - 2u) * 64u + x] = clamp(p1 + delta1, 0, 255);
                wg_y_packed[(y - 1u) * 64u + x] = clamp(p0 + delta, 0, 255);
                wg_y_packed[y * 64u + x]        = clamp(q0 - delta, 0, 255);
                wg_y_packed[(y + 1u) * 64u + x] = clamp(q1 - delta1, 0, 255);
            }
        }
    }
    let active_cw = min(chroma_bx * 8u, 32u);
    if (!is_scc_dct && lane < active_cw) {
        let x = lane;
        for (var by = 1u; by < chroma_by; by = by + 1u) {
            let y = by * 8u;
            let cp_p1 = wg_c_packed[(y - 2u) * 32u + x];
            let cp_p0 = wg_c_packed[(y - 1u) * 32u + x];
            let cp_q0 = wg_c_packed[y * 32u + x];
            let cp_q1 = wg_c_packed[(y + 1u) * 32u + x];

            var cb_p1 = i32(cp_p1 & 0xFFu); var cr_p1 = i32((cp_p1 >> 8u) & 0xFFu);
            var cb_p0 = i32(cp_p0 & 0xFFu); var cr_p0 = i32((cp_p0 >> 8u) & 0xFFu);
            var cb_q0 = i32(cp_q0 & 0xFFu); var cr_q0 = i32((cp_q0 >> 8u) & 0xFFu);
            var cb_q1 = i32(cp_q1 & 0xFFu); var cr_q1 = i32((cp_q1 >> 8u) & 0xFFu);

            if (abs(cb_p0 - cb_q0) < beta_c && abs(cb_p1 - cb_p0) < (beta_c >> 1u) && abs(cb_q1 - cb_q0) < (beta_c >> 1u)) {
                let d = clamp(((cb_q0 - cb_p0) * 3 + (cb_p1 - cb_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cb_p1 = clamp(cb_p1 + d1, 0, 255);
                cb_p0 = clamp(cb_p0 + d, 0, 255);
                cb_q0 = clamp(cb_q0 - d, 0, 255);
                cb_q1 = clamp(cb_q1 - d1, 0, 255);
            }
            if (abs(cr_p0 - cr_q0) < beta_c && abs(cr_p1 - cr_p0) < (beta_c >> 1u) && abs(cr_q1 - cr_q0) < (beta_c >> 1u)) {
                let d = clamp(((cr_q0 - cr_p0) * 3 + (cr_p1 - cr_q1) + 4) >> 3u, -tc_c, tc_c);
                let d1 = clamp(d >> 1u, -(tc_c >> 1u), tc_c >> 1u);
                cr_p1 = clamp(cr_p1 + d1, 0, 255);
                cr_p0 = clamp(cr_p0 + d, 0, 255);
                cr_q0 = clamp(cr_q0 - d, 0, 255);
                cr_q1 = clamp(cr_q1 - d1, 0, 255);
            }
            wg_c_packed[(y - 2u) * 32u + x] = u32(cb_p1) | (u32(cr_p1) << 8u);
            wg_c_packed[(y - 1u) * 32u + x] = u32(cb_p0) | (u32(cr_p0) << 8u);
            wg_c_packed[y * 32u + x]        = u32(cb_q0) | (u32(cr_q0) << 8u);
            wg_c_packed[(y + 1u) * 32u + x] = u32(cb_q1) | (u32(cr_q1) << 8u);
        }
    }
    workgroupBarrier();

    // 2c. Edge-preserving Sample Adaptive Offset (SAO) 1D Edge Offset anti-ringing damping
    //     along each 8-pixel line inside 8x8 blocks (Y on lanes 0..63, Cb/Cr on lanes 0..31).
    let sao_thresh_y = max(beta_y >> 1u, 3);
    if (!is_scc_dct && lane < active_yh) {
        let row_off = lane * 64u;
        for (var bx = 0u; bx < luma_bx; bx = bx + 1u) {
            let base = row_off + bx * 8u;
            var line: array<i32, 8>;
            for (var c = 0u; c < 8u; c = c + 1u) {
                line[c] = wg_y_packed[base + c];
            }
            for (var c = 1u; c < 7u; c = c + 1u) {
                let cur = line[c];
                let d_left = cur - line[c - 1u];
                let d_right = cur - line[c + 1u];
                if (abs(d_left) < sao_thresh_y && abs(d_right) < sao_thresh_y) {
                    if (d_left > 0 && d_right > 0) {
                        let step = clamp((min(d_left, d_right) + 1) >> 2u, 1, 2);
                        wg_y_packed[base + c] = clamp(cur - step, 0, 255);
                    } else if (d_left < 0 && d_right < 0) {
                        let step = clamp((min(-d_left, -d_right) + 1) >> 2u, 1, 2);
                        wg_y_packed[base + c] = clamp(cur + step, 0, 255);
                    }
                }
            }
        }
    }
    let sao_thresh_c = max(beta_c >> 1u, 3);
    if (!is_scc_dct && lane < active_ch) {
        let row_off = lane * 32u;
        for (var bx = 0u; bx < chroma_bx; bx = bx + 1u) {
            let base = row_off + bx * 8u;
            var cb_line: array<i32, 8>;
            var cr_line: array<i32, 8>;
            for (var c = 0u; c < 8u; c = c + 1u) {
                let cp = wg_c_packed[base + c];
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
                wg_c_packed[base + c] = u32(cb_out) | (u32(cr_out) << 8u);
            }
        }
    }
    workgroupBarrier();

    // 2d. Chroma-from-Luma (CfL) Q6 least-squares fitting on screen-content DCT tiles (`is_scc_dct`).
    var my_cfl_yy: i32 = 0;
    var my_cfl_ycb: i32 = 0;
    var my_cfl_ycr: i32 = 0;
    if (is_scc_dct) {
        for (var idx = lane; idx < 4096u; idx = idx + 64u) {
            let py = idx >> 6u;
            let px = idx & 63u;
            if (py < desc.th && px < desc.tw) {
                let src_px = tb_cur_bgra[(desc.y0 + py) * tb_params.fb_w + (desc.x0 + px)];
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
                let y_avg = (wg_y_packed[py0 * 64u + px0]
                    + wg_y_packed[py0 * 64u + px1]
                    + wg_y_packed[py1 * 64u + px0]
                    + wg_y_packed[py1 * 64u + px1] + 2) >> 2u;
                let y_ac = wg_y_packed[idx] - y_avg;
                let rc = wg_c_packed[cy * 32u + cx];
                let rec_cb = i32(rc & 0xFFu);
                let rec_cr = i32((rc >> 8u) & 0xFFu);
                my_cfl_yy = my_cfl_yy + y_ac * y_ac;
                my_cfl_ycb = my_cfl_ycb + y_ac * (cur_cb - rec_cb);
                my_cfl_ycr = my_cfl_ycr + y_ac * (cur_cr - rec_cr);
            }
        }
    }
    wg_inter_sum[lane] = my_cfl_yy;
    wg_inter_sad[lane] = my_cfl_ycb;
    wg_intra_sad[lane] = my_cfl_ycr;
    workgroupBarrier();

    for (var sr_cfl = 32u; sr_cfl > 0u; sr_cfl = sr_cfl >> 1u) {
        if (is_scc_dct && lane < sr_cfl) {
            wg_inter_sum[lane] = wg_inter_sum[lane] + wg_inter_sum[lane + sr_cfl];
            wg_inter_sad[lane] = wg_inter_sad[lane] + wg_inter_sad[lane + sr_cfl];
            wg_intra_sad[lane] = wg_intra_sad[lane] + wg_intra_sad[lane + sr_cfl];
        }
        workgroupBarrier();
    }

    var alpha_cb: i32 = 0;
    var alpha_cr: i32 = 0;
    if (is_scc_dct) {
        alpha_cb = solve_cfl_q6(wg_inter_sum[0], wg_inter_sad[0]);
        alpha_cr = solve_cfl_q6(wg_inter_sum[0], wg_intra_sad[0]);
        if (lane == 0u) {
            let hdr_u = select(0u, 1u, is_inter)
                | 2u
                | ((u32(alpha_cb) & 0xFFu) << 8u)
                | ((u32(alpha_cr) & 0xFFu) << 16u);
            tb_qblocks[qout_tile_base] = bitcast<i32>(hdr_u);
        }
    }

    // 3. Reconstruct 64x64 BGRA tile into `tb_recon_bgra[tidx * 4096 + py * 64 + px]`
    let tile_px_base = tidx * 4096u;
    for (var idx = lane; idx < 4096u; idx = idx + 64u) {
        let py = idx >> 6u;
        let px = idx & 63u;
        if (py < desc.th && px < desc.tw) {
            let y_val = wg_y_packed[idx];
            let cy = py >> 1u;
            let cx = px >> 1u;
            let c_idx = cy * 32u + cx;
            let cp = wg_c_packed[c_idx];
            var cb_val = i32(cp & 0xFFu);
            var cr_val = i32((cp >> 8u) & 0xFFu);
            if (is_scc_dct) {
                let py0 = cy * 2u;
                let py1 = min(py0 + 1u, max_y);
                let px0 = cx * 2u;
                let px1 = min(px0 + 1u, max_x);
                let y_avg = (wg_y_packed[py0 * 64u + px0]
                    + wg_y_packed[py0 * 64u + px1]
                    + wg_y_packed[py1 * 64u + px0]
                    + wg_y_packed[py1 * 64u + px1] + 2) >> 2u;
                let y_ac = y_val - y_avg;
                cb_val = clamp(cb_val + ((alpha_cb * y_ac + 32) >> 6u), 0, 255);
                cr_val = clamp(cr_val + ((alpha_cr * y_ac + 32) >> 6u), 0, 255);
            }
            tb_recon_bgra[tile_px_base + idx] = ycbcr_to_bgra(y_val, cb_val, cr_val, 255);
        }
    }
}
