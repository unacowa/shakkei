//! Copying, comparing and filling BGRA pixels.

use crate::pool;
use crate::smart_tile::format::TILE_SIZE;
use crate::smart_tile::simd::{self, try_avx2};

/// In-place rectangular pixel copy (used for lossless scroll acceleration).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRectOp {
    pub dst_x: u16,
    pub dst_y: u16,
    pub w: u16,
    pub h: u16,
    pub src_x: u16,
    pub src_y: u16,
}

/// Apply an in-place rectangular BGRA copy on a `width x height` framebuffer,
/// safely handling overlapping upward, downward, leftward, and rightward shifts.
pub fn apply_copy_rect(bgra: &mut [u8], width: u32, height: u32, op: CopyRectOp) {
    let w = op.w as usize;
    let h = op.h as usize;
    let sx = op.src_x as usize;
    let sy = op.src_y as usize;
    let dx = op.dst_x as usize;
    let dy = op.dst_y as usize;
    let fb_w = width as usize;
    let fb_h = height as usize;

    let Some(needed) = fb_w.checked_mul(fb_h).and_then(|px| px.checked_mul(4)) else {
        return;
    };
    if bgra.len() < needed
        || w == 0
        || h == 0
        || sx + w > fb_w
        || dx + w > fb_w
        || sy + h > fb_h
        || dy + h > fb_h
        || (sx == dx && sy == dy)
    {
        return;
    }

    let row_bytes = w * 4;
    let stride = fb_w * 4;
    if dy > sy {
        // Copying downward: iterate bottom-to-top to avoid overwriting source rows.
        for row in (0..h).rev() {
            let src_off = (sy + row) * stride + sx * 4;
            let dst_off = (dy + row) * stride + dx * 4;
            bgra.copy_within(src_off..src_off + row_bytes, dst_off);
        }
    } else {
        // Copying upward or horizontally: iterate top-to-bottom.
        for row in 0..h {
            let src_off = (sy + row) * stride + sx * 4;
            let dst_off = (dy + row) * stride + dx * 4;
            bgra.copy_within(src_off..src_off + row_bytes, dst_off);
        }
    }
}

/// Resize a tightly-packed `BGRA` framebuffer from `(old_w, old_h)` to `(new_w, new_h)` while
/// preserving the 2D overlapping rectangle `(0..old_w.min(new_w), 0..old_h.min(new_h))` and
/// zero-filling any newly exposed right/bottom strips.
pub(super) fn resize_bgra_preserve_overlap(
    old: &[u8],
    old_w: u32,
    old_h: u32,
    new_w: u32,
    new_h: u32,
) -> Vec<u8> {
    let expected_new = (new_w as usize) * (new_h as usize) * 4;
    let mut out = vec![0u8; expected_new];
    let expected_old = (old_w as usize) * (old_h as usize) * 4;
    if old_w == 0 || old_h == 0 || old.len() != expected_old {
        return out;
    }
    let copy_row_bytes = (old_w.min(new_w) as usize) * 4;
    let copy_h = old_h.min(new_h) as usize;
    let old_stride = (old_w as usize) * 4;
    let new_stride = (new_w as usize) * 4;
    for y in 0..copy_h {
        let src = y * old_stride;
        let dst = y * new_stride;
        out[dst..dst + copy_row_bytes].copy_from_slice(&old[src..src + copy_row_bytes]);
    }
    out
}

/// Whether copying a frame of `len` bytes leaves nothing of its start in the cache, as the frame
/// and its copy go through it. Then the copy may as well bypass it, which spares reading what is
/// about to be overwritten. `memcpy` does so too, but sees only one row at a time.
pub(super) fn outgrows_cache(len: usize) -> bool {
    static CACHE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let size = || {
        let size =
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index3/size").ok()?;
        let kib: usize = size.trim().strip_suffix('K')?.parse().ok()?;
        Some(kib * 1024)
    };
    CACHE.get_or_init(size).is_some_and(|cache| len * 2 > cache)
}

/// `dst.copy_from_slice(src)`, past the cache if `bypass`.
pub(super) fn copy_bytes(dst: &mut [u8], src: &[u8], bypass: bool) {
    if bypass {
        try_avx2!(copy_streamed(dst, src));
    }
    dst.copy_from_slice(src);
}

/// `dst.copy_from_slice(src)` on the codec pool, for whole frames.
pub fn copy_frame(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let part = dst.len().div_ceil(16).max(1 << 20).next_multiple_of(4096);
    let jobs = dst
        .chunks_mut(part)
        .zip(src.chunks(part))
        .map(|(d, s)| move || d.copy_from_slice(s))
        .collect();
    pool::par_run_scoped(jobs);
}

/// More threads than this copy no faster: the memory is what they wait for, each of them
/// spending CPU time on it.
pub(super) const MAX_COPIERS: usize = 2;

/// `sync_stale_tiles` for a copy to show, which is hardly read again: most of a large one may be
/// written past the cache, and by more than one thread.
pub(super) fn sync_shown_tiles(
    copy: &mut Vec<u8>,
    frame: &[u8],
    stale: &mut Vec<bool>,
    width: u32,
    height: u32,
) {
    if copy.len() != frame.len() || !mostly_stale(stale) {
        return sync_stale_tiles(copy, frame, stale, width, height);
    }
    let bypass = outgrows_cache(frame.len());
    let part = frame.len().div_ceil(MAX_COPIERS).max(1 << 20);
    let jobs = copy
        .chunks_mut(part)
        .zip(frame.chunks(part))
        .map(|(d, s)| move || copy_bytes(d, s, bypass))
        .collect();
    pool::par_run_scoped(jobs);
    let tiles = width.div_ceil(TILE_SIZE) * height.div_ceil(TILE_SIZE);
    stale.clear();
    stale.resize(tiles as usize, false);
}

/// Whether one large copy is faster than one of each stale tile.
fn mostly_stale(stale: &[bool]) -> bool {
    stale.iter().filter(|&&s| s).count() * 2 >= stale.len()
}

pub(super) fn mark_stale(stale: &mut [bool], tidx: usize) {
    if let Some(stale) = stale.get_mut(tidx) {
        *stale = true;
    }
}

/// Make `copy` equal to `frame`, copying only the `stale` tiles, or everything when `stale` does
/// not describe a frame of this size.
pub(super) fn sync_stale_tiles(
    copy: &mut Vec<u8>,
    frame: &[u8],
    stale: &mut Vec<bool>,
    width: u32,
    height: u32,
) {
    let cols = width.div_ceil(TILE_SIZE) as usize;
    let rows = height.div_ceil(TILE_SIZE) as usize;
    // One large copy runs at about twice the speed of many short ones.
    if copy.len() != frame.len() || stale.len() != cols * rows || mostly_stale(stale) {
        copy.clear();
        copy.extend_from_slice(frame);
        stale.clear();
        stale.resize(cols * rows, false);
        return;
    }
    let (tile, stride) = (TILE_SIZE as usize, width as usize * 4);
    for (ty, row) in stale.chunks_mut(cols).enumerate() {
        let y1 = ((ty + 1) * tile).min(height as usize);
        let mut tx = 0;
        while tx < cols {
            let run = row[tx..].iter().take_while(|&&s| s).count();
            if run > 0 {
                let (x0, x1) = (tx * tile * 4, ((tx + run) * tile * 4).min(stride));
                for y in ty * tile..y1 {
                    copy[y * stride + x0..y * stride + x1]
                        .copy_from_slice(&frame[y * stride + x0..y * stride + x1]);
                }
            }
            tx += run + 1;
        }
        row.fill(false);
    }
}

pub(super) fn copy_tile_from_prev(
    src_fb: &[u8],
    dst_fb: &mut [u8],
    fb_w: u32,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
    tw: u32,
    th: u32,
) {
    let stride = fb_w as usize * 4;
    let row_bytes = tw as usize * 4;
    for py in 0..(th as usize) {
        let s_off = (sy as usize + py) * stride + (sx as usize) * 4;
        let d_off = (dy as usize + py) * stride + (dx as usize) * 4;
        dst_fb[d_off..d_off + row_bytes].copy_from_slice(&src_fb[s_off..s_off + row_bytes]);
    }
}

pub fn xor_encode_row(ref_row: &mut [u8], cur_row: &[u8], out: &mut Vec<u8>) {
    try_avx2!(xor_encode_row(ref_row, cur_row, out));
    simd::xor_encode_row_scalar(ref_row, cur_row, out);
}

pub fn xor_decode_row(dst_row: &mut [u8], src_row: &[u8]) {
    try_avx2!(xor_decode_row(dst_row, src_row));
    simd::xor_decode_row_scalar(dst_row, src_row);
}

#[inline]
pub(super) fn fill_bgra_tile_u32(
    dst_bgra: &mut [u8],
    fb_w: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    color: u32,
) {
    let stride = fb_w as usize * 4;
    let px_bytes = color.to_le_bytes();
    for py in 0..(th as usize) {
        let row_off = (y0 as usize + py) * stride + (x0 as usize) * 4;
        let row = &mut dst_bgra[row_off..row_off + tw as usize * 4];
        row.as_chunks_mut().0.fill(px_bytes);
    }
}
