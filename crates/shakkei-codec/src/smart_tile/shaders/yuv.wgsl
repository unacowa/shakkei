struct Params { fb_w: u32, fb_h: u32, stride_words: u32, half_size: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bgra: array<u32>;
@group(0) @binding(2) var<storage, read_write> planes: array<u32>;

fn pixel(x: u32, y: u32) -> vec3<i32> {
    let px = bgra[min(y, params.fb_h - 1u) * params.fb_w + min(x, params.fb_w - 1u)];
    return vec3<i32>(vec3<u32>(px, px >> 8u, px >> 16u) & vec3<u32>(0xFFu));
}

fn mean_of_four(x: u32, y: u32) -> vec3<i32> {
    let at = vec2<u32>(x, y) * 2u;
    return (pixel(at.x, at.y) + pixel(at.x + 1u, at.y) + pixel(at.x, at.y + 1u)
        + pixel(at.x + 1u, at.y + 1u) + 2) >> vec3<u32>(2u);
}

// Full-range BT.709.
fn luma(px: vec3<i32>) -> u32 {
    return u32((13933 * px.z + 46871 * px.y + 4732 * px.x + 32768) >> 16u);
}

fn chroma(px: vec3<i32>) -> vec2<u32> {
    let cb = ((-7509 * px.z - 25259 * px.y + 32768 * px.x + 32768) >> 16u) + 128;
    let cr = ((32768 * px.z - 29763 * px.y - 3005 * px.x + 32768) >> 16u) + 128;
    return vec2<u32>(clamp(vec2<i32>(cb, cr), vec2<i32>(0), vec2<i32>(255)));
}

// Four pixels of a row; the last column and row are repeated past the edge. A picture of half the
// size is 4:4:4. One of the full size is 4:2:0, so its colours are those of the half size.
@compute @workgroup_size(16, 4, 1)
fn bgra_to_yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    let half_size = params.half_size != 0u;
    let rows = (params.fb_h + 1u) / 2u * select(2u, 1u, half_size);
    let stride = params.stride_words;
    if (id.x >= stride || id.y >= rows) {
        return;
    }
    var y = 0u;
    for (var i = 0u; i < 4u; i++) {
        let x = id.x * 4u + i;
        if (half_size) {
            y |= luma(mean_of_four(x, id.y)) << (i * 8u);
        } else {
            y |= luma(pixel(x, id.y)) << (i * 8u);
        }
    }
    planes[id.y * stride + id.x] = y;
    // One in four has the chroma of all with 4:2:0.
    let step = select(2u, 1u, half_size);
    if (any(id.xy % step != vec2<u32>(0u))) {
        return;
    }
    let at = id.xy / step;
    var c = vec2<u32>(0u);
    for (var i = 0u; i < 4u; i++) {
        c |= chroma(mean_of_four(at.x * 4u + i, at.y)) << vec2<u32>(i * 8u);
    }
    let cb = stride * rows + at.y * (stride / step) + at.x;
    planes[cb] = c.x;
    planes[cb + (stride / step) * (rows / step)] = c.y;
}
