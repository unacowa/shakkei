//! Drawing one picture over another on the CPU.

pub(super) fn blit_rgba_over_scaled(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: i32,
    oy: i32,
    target_w: u32,
    target_h: u32,
) {
    if src_w == 0 || src_h == 0 || target_w == 0 || target_h == 0 {
        return;
    }
    let x_scale = src_w as f64 / target_w as f64;
    let y_scale = src_h as f64 / target_h as f64;
    for ty in 0..(target_h as i32) {
        let dy = ty + oy;
        if dy < 0 || dy >= dst_h as i32 {
            continue;
        }
        let sy = ((ty as f64 + 0.5) * y_scale)
            .floor()
            .clamp(0.0, (src_h - 1) as f64) as u32;
        for tx in 0..(target_w as i32) {
            let dx = tx + ox;
            if dx < 0 || dx >= dst_w as i32 {
                continue;
            }
            let sx = ((tx as f64 + 0.5) * x_scale)
                .floor()
                .clamp(0.0, (src_w - 1) as f64) as u32;
            let s_idx = ((sy * src_w + sx) * 4) as usize;
            let d_idx = ((dy as u32 * dst_w + dx as u32) * 4) as usize;
            let sa = src[s_idx + 3] as u32;
            if sa == 255 {
                dst[d_idx..d_idx + 4].copy_from_slice(&src[s_idx..s_idx + 4]);
            } else if sa > 0 {
                let inv = 255 - sa;
                dst[d_idx] = ((src[s_idx] as u32 * sa + dst[d_idx] as u32 * inv) / 255) as u8;
                dst[d_idx + 1] =
                    ((src[s_idx + 1] as u32 * sa + dst[d_idx + 1] as u32 * inv) / 255) as u8;
                dst[d_idx + 2] =
                    ((src[s_idx + 2] as u32 * sa + dst[d_idx + 2] as u32 * inv) / 255) as u8;
                dst[d_idx + 3] = (sa + (dst[d_idx + 3] as u32 * inv) / 255) as u8;
            }
        }
    }
}

pub(super) fn blit_rgba_over(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: i32,
    oy: i32,
) {
    for sy in 0..(src_h as i32) {
        let dy = sy + oy;
        if dy < 0 || dy >= dst_h as i32 {
            continue;
        }
        for sx in 0..(src_w as i32) {
            let dx = sx + ox;
            if dx < 0 || dx >= dst_w as i32 {
                continue;
            }
            let s_idx = ((sy as u32 * src_w + sx as u32) * 4) as usize;
            let d_idx = ((dy as u32 * dst_w + dx as u32) * 4) as usize;
            let sa = src[s_idx + 3] as u32;
            if sa == 255 {
                dst[d_idx..d_idx + 4].copy_from_slice(&src[s_idx..s_idx + 4]);
            } else if sa > 0 {
                let inv = 255 - sa;
                dst[d_idx] = ((src[s_idx] as u32 * sa + dst[d_idx] as u32 * inv) / 255) as u8;
                dst[d_idx + 1] =
                    ((src[s_idx + 1] as u32 * sa + dst[d_idx + 1] as u32 * inv) / 255) as u8;
                dst[d_idx + 2] =
                    ((src[s_idx + 2] as u32 * sa + dst[d_idx + 2] as u32 * inv) / 255) as u8;
                dst[d_idx + 3] = (sa + (dst[d_idx + 3] as u32 * inv) / 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blit_rgba_over_scaled_upscales_1x_subsurface_into_2x_canvas() {
        // 2x1 opaque source: left pixel blue, right pixel red.
        let src = [
            255u8, 0, 0, 255, // (0,0)
            0, 0, 255, 255, // (1,0)
        ];
        let mut dst = vec![0u8; 4 * 2 * 4];
        blit_rgba_over_scaled(&mut dst, 4, 2, &src, 2, 1, 0, 0, 4, 2);
        // Columns 0,1 should be blue; columns 2,3 should be red on both rows.
        for y in 0..2 {
            for x in 0..2 {
                let idx = (y * 4 + x) * 4;
                assert_eq!(&dst[idx..idx + 4], &[255, 0, 0, 255]);
            }
            for x in 2..4 {
                let idx = (y * 4 + x) * 4;
                assert_eq!(&dst[idx..idx + 4], &[0, 0, 255, 255]);
            }
        }
    }
}
