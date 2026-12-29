struct Params { fb_w: u32, fb_h: u32, stride_words: u32, half_size: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bgra: array<u32>;
@group(0) @binding(2) var<storage, read_write> planes: array<u32>;

fn pixel(x: u32, y: u32) -> vec3<i32> {
    let px = bgra[min(y, params.fb_h - 1u) * params.fb_w + min(x, params.fb_w - 1u)];
    return vec3<i32>(vec3<u32>(px, px >> 8u, px >> 16u) & vec3<u32>(0xFFu));
}

// Full-range BT.709 for four pixels of a row; the last column is repeated past the edge.
@compute @workgroup_size(16, 4, 1)
fn bgra_to_yuv444(@builtin(global_invocation_id) id: vec3<u32>) {
    let rows = select(params.fb_h, (params.fb_h + 1u) / 2u, params.half_size != 0u);
    if (id.x >= params.stride_words || id.y >= rows) {
        return;
    }
    var y = 0u;
    var cb = 0u;
    var cr = 0u;
    for (var i = 0u; i < 4u; i++) {
        let x = id.x * 4u + i;
        var px: vec3<i32>;
        if (params.half_size != 0u) {
            let at = vec2<u32>(x, id.y) * 2u;
            px = (pixel(at.x, at.y) + pixel(at.x + 1u, at.y) + pixel(at.x, at.y + 1u)
                + pixel(at.x + 1u, at.y + 1u) + 2) >> vec3<u32>(2u);
        } else {
            px = pixel(x, id.y);
        }
        let b = px.x;
        let g = px.y;
        let r = px.z;
        let shift = i * 8u;
        y |= u32((13933 * r + 46871 * g + 4732 * b + 32768) >> 16u) << shift;
        cb |= u32(clamp(((-7509 * r - 25259 * g + 32768 * b + 32768) >> 16u) + 128, 0, 255)) << shift;
        cr |= u32(clamp(((32768 * r - 29763 * g - 3005 * b + 32768) >> 16u) + 128, 0, 255)) << shift;
    }
    let at = id.y * params.stride_words + id.x;
    let plane = params.stride_words * rows;
    planes[at] = y;
    planes[at + plane] = cb;
    planes[at + 2u * plane] = cr;
}
