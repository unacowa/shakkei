//! Taking `wl_shm` buffers in without copying whole frames.
//!
//! A surface's frames live in a few reusable buffers. An incoming frame is compared in place with
//! the latest one, and only the tiles that changed are written, to a buffer nobody reads any more
//! (along with the tiles it missed while others were written). Frames still being read are never
//! modified.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::sync::Arc;

use crate::damage::{DamageRect, FrameDamage};

const TILE: usize = 64;
/// The latest frame, one being encoded, and one to write the next frame to.
const MAX_BUFFERS: usize = 3;

/// Pixels of a mapped `wl_shm` buffer.
pub struct ShmSource<'a> {
    pub bytes: &'a [u8],
    pub offset: usize,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    /// The fourth byte of each pixel is undefined and reads as opaque.
    pub opaque: bool,
}

impl ShmSource<'_> {
    /// The mapping holds every row.
    pub fn is_complete(&self) -> bool {
        let row = self.width * 4;
        self.width > 0
            && self.height > 0
            && self.stride >= row
            && self.offset + (self.height - 1) * self.stride + row <= self.bytes.len()
    }

    /// Write every row to `out`, `stride` bytes apart. `out` is only written, as reading mapped
    /// VRAM back is slow. Stays on the calling thread: smithay guards only that one against a
    /// client that shrinks its pool meanwhile.
    pub fn write_to(&self, out: &mut [u8], stride: usize) {
        for (y, dst) in out.chunks_mut(stride).take(self.height).enumerate() {
            let src = self.row(y, 0, self.width);
            let dst = &mut dst[..src.len()];
            if self.opaque {
                let dst = dst.as_chunks_mut::<4>().0;
                for (dst, src) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                    let alpha = u32::from_ne_bytes([0, 0, 0, 0xFF]);
                    *dst = (u32::from_ne_bytes(*src) | alpha).to_ne_bytes();
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
    }

    fn row(&self, y: usize, x0: usize, x1: usize) -> &[u8] {
        let start = self.offset + y * self.stride;
        &self.bytes[start + x0 * 4..start + x1 * 4]
    }
}

struct Buffer {
    pixels: Arc<Vec<u8>>,
    /// Tiles that may differ from the latest frame.
    stale: Vec<bool>,
}

/// The reusable frames of one surface.
#[derive(Default)]
pub struct ShmFrames {
    width: usize,
    height: usize,
    buffers: Vec<Buffer>,
}

impl ShmFrames {
    /// Take `src` in as the next frame, given its `damage` since the previous one. Returns the
    /// frame and the damage narrowed to rectangles around the tiles that really changed, or `None` when the
    /// mapping is too small.
    pub fn import(
        &mut self,
        src: &ShmSource,
        damage: &FrameDamage,
    ) -> Option<(Arc<Vec<u8>>, FrameDamage)> {
        if !src.is_complete() {
            return None;
        }
        if (self.width, self.height) != (src.width, src.height) {
            self.buffers.clear();
            (self.width, self.height) = (src.width, src.height);
        }
        let cols = src.width.div_ceil(TILE);
        let rows = src.height.div_ceil(TILE);
        let damaged = damaged_tiles(damage, src.width, src.height, cols, rows);

        let latest = self.buffers.last().map(|b| Arc::clone(&b.pixels));
        let changed = match &latest {
            Some(latest) => changed_tiles(src, latest, &damaged, cols),
            None => damaged,
        };
        drop(latest);
        for buffer in &mut self.buffers {
            for (stale, &changed) in buffer.stale.iter_mut().zip(&changed) {
                *stale |= changed;
            }
        }

        let free = self
            .buffers
            .iter_mut()
            .rposition(|b| Arc::get_mut(&mut b.pixels).is_some());
        let buffer = match free {
            Some(i) => {
                let mut buffer = self.buffers.remove(i);
                #[expect(
                    clippy::expect_used,
                    reason = "found by `get_mut` above, and nobody can have cloned it since"
                )]
                let out = Arc::get_mut(&mut buffer.pixels).expect("checked to be unshared");
                copy_tiles(src, out, &buffer.stale, cols);
                buffer.stale.fill(false);
                buffer
            }
            None => Buffer {
                pixels: Arc::new(copy_frame(src)),
                stale: vec![false; cols * rows],
            },
        };
        if self.buffers.len() >= MAX_BUFFERS {
            self.buffers.remove(0);
        }
        let pixels = Arc::clone(&buffer.pixels);
        self.buffers.push(buffer);
        Some((pixels, tile_damage(&changed, src.width, src.height, cols)))
    }
}

/// The `damaged` tiles whose pixels in `src` differ from `latest`.
fn changed_tiles(src: &ShmSource, latest: &[u8], damaged: &[bool], cols: usize) -> Vec<bool> {
    let mut changed = vec![false; damaged.len()];
    for (ty, damaged) in damaged.chunks(cols).enumerate() {
        let mut same: Vec<usize> = (0..cols).filter(|&tx| damaged[tx]).collect();
        // Row by row across the tiles, which is the order memory is prefetched in.
        for y in ty * TILE..((ty + 1) * TILE).min(src.height) {
            same.retain(|&tx| {
                let (x0, x1) = (tx * TILE, ((tx + 1) * TILE).min(src.width));
                let at = y * src.width * 4;
                let equal = pixels_equal(
                    &latest[at + x0 * 4..at + x1 * 4],
                    src.row(y, x0, x1),
                    src.opaque,
                );
                changed[ty * cols + tx] |= !equal;
                equal
            });
        }
    }
    changed
}

/// Copy the marked tiles of `src` to `out`.
fn copy_tiles(src: &ShmSource, out: &mut [u8], tiles: &[bool], cols: usize) {
    // One large copy runs at about twice the speed of many short ones.
    if src.stride == src.width * 4 && tiles.iter().filter(|&&t| t).count() * 2 >= tiles.len() {
        copy_pixels(
            out,
            &src.bytes[src.offset..src.offset + out.len()],
            src.opaque,
        );
        return;
    }
    for (ty, tiles) in tiles.chunks(cols).enumerate() {
        for y in ty * TILE..((ty + 1) * TILE).min(src.height) {
            let mut tx = 0;
            while tx < cols {
                let run = tiles[tx..].iter().take_while(|&&t| t).count();
                if run > 0 {
                    let (x0, x1) = (tx * TILE, ((tx + run) * TILE).min(src.width));
                    let at = y * src.width * 4;
                    copy_pixels(
                        &mut out[at + x0 * 4..at + x1 * 4],
                        src.row(y, x0, x1),
                        src.opaque,
                    );
                }
                tx += run + 1;
            }
        }
    }
}

fn pixels_equal(a: &[u8], b: &[u8], opaque: bool) -> bool {
    if !opaque {
        return a == b;
    }
    let color = u32::from_ne_bytes([0xFF, 0xFF, 0xFF, 0]);
    let diff = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .fold(0, |acc, (a, b)| {
            acc | (u32::from_ne_bytes(*a) ^ u32::from_ne_bytes(*b))
        });
    diff & color == 0
}

fn copy_pixels(dst: &mut [u8], src: &[u8], opaque: bool) {
    dst.copy_from_slice(src);
    if opaque {
        for px in dst.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }
}

fn copy_frame(src: &ShmSource) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.width * src.height * 4);
    for y in 0..src.height {
        out.extend_from_slice(src.row(y, 0, src.width));
    }
    if src.opaque {
        for px in out.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }
    out
}

fn damaged_tiles(
    damage: &FrameDamage,
    width: usize,
    height: usize,
    cols: usize,
    rows: usize,
) -> Vec<bool> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the size of a `wl_shm` buffer, which the protocol gives as i32"
    )]
    let (frame_width, frame_height) = (width as u32, height as u32);
    let Some(rects) = damage.clipped_rects(frame_width, frame_height) else {
        return vec![true; cols * rows];
    };
    let mut tiles = vec![false; cols * rows];
    for (x, y, w, h) in rects {
        if w == 0 || h == 0 {
            continue;
        }
        let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
        for ty in y / TILE..=(y + h - 1) / TILE {
            tiles[ty * cols + x / TILE..=ty * cols + (x + w - 1) / TILE].fill(true);
        }
    }
    tiles
}

/// Damage covering `tiles`: one rectangle for each run of tile rows changed in the same columns.
fn tile_damage(tiles: &[bool], width: usize, height: usize, cols: usize) -> FrameDamage {
    let mut damage = FrameDamage::empty();
    let mut open: Option<(usize, usize, usize, usize)> = None;
    let mut close = |open: Option<(usize, usize, usize, usize)>| {
        if let Some((x0, x1, y0, y1)) = open {
            let (x, y) = (x0 * TILE, y0 * TILE);
            let (w, h) = ((x1 * TILE).min(width) - x, (y1 * TILE).min(height) - y);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "inside a `wl_shm` buffer, whose size the protocol gives as i32"
            )]
            let int = |n: usize| n as i32;
            damage.add(DamageRect::new(
                (int(x), int(y)).into(),
                (int(w), int(h)).into(),
            ));
        }
    };
    for (ty, row) in tiles.chunks(cols).enumerate() {
        let span = row
            .iter()
            .position(|&c| c)
            .zip(row.iter().rposition(|&c| c).map(|x| x + 1));
        open = match (open, span) {
            (Some((x0, x1, y0, _)), Some(s)) if (x0, x1) == s => Some((x0, x1, y0, ty + 1)),
            (prev, span) => {
                close(prev);
                span.map(|(x0, x1)| (x0, x1, ty, ty + 1))
            }
        };
    }
    close(open);
    damage
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "small numbers chosen by the tests"
)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 33) as usize % n
        }
    }

    /// Random edits, with readers holding on to frames for a while: every frame is exact, frames
    /// handed out never change, and the damage covers every difference from the previous frame.
    #[test]
    fn frames_are_exact_immutable_and_fully_damaged() {
        for opaque in [false, true] {
            let (w, h, stride, offset) = (300usize, 200usize, 300 * 4 + 32, 16);
            let mut rng = Rng(7);
            let mut mapping = vec![9u8; offset + stride * h];
            let mut frames = ShmFrames::default();
            let mut held: Vec<(Arc<Vec<u8>>, Vec<u8>)> = Vec::new();
            let mut prev: Option<Vec<u8>> = None;
            for step in 0..400 {
                let mut damage = FrameDamage::empty();
                for _ in 0..rng.below(4) {
                    let (x, y) = (rng.below(w), rng.below(h));
                    let (rw, rh) = (1 + rng.below(w - x), 1 + rng.below((h - y).min(40)));
                    // Few values, so that edits often restore earlier pixels.
                    let v = rng.below(3) as u8;
                    for row in y..y + rh {
                        let at = offset + row * stride;
                        mapping[at + x * 4..at + (x + rw) * 4].fill(v);
                    }
                    damage.add(DamageRect::new(
                        (x as i32, y as i32).into(),
                        (rw as i32, rh as i32).into(),
                    ));
                }
                if step == 0 || rng.below(20) == 0 {
                    damage = FrameDamage::Full;
                }
                let src = ShmSource {
                    bytes: &mapping,
                    offset,
                    stride,
                    width: w,
                    height: h,
                    opaque,
                };
                let (frame, out_damage) = frames.import(&src, &damage).unwrap();
                let expected = copy_frame(&src);
                assert!(*frame == expected, "step {step}: wrong pixels");
                if let Some(prev) = &prev {
                    let (cols, rows) = (w.div_ceil(TILE), h.div_ceil(TILE));
                    let tiles = damaged_tiles(&out_damage, w, h, cols, rows);
                    for (i, (a, b)) in prev.chunks(4).zip(expected.chunks(4)).enumerate() {
                        assert!(
                            a == b || tiles[i / w / TILE * cols + i % w / TILE],
                            "step {step}: pixel {i} changed outside the damage"
                        );
                    }
                }
                for (frame, copy) in &held {
                    assert!(**frame == *copy, "step {step}: a held frame changed");
                }
                prev = Some(expected.clone());
                held.push((frame, expected));
                while held.len() > rng.below(6) {
                    held.remove(0);
                }
                assert!(frames.buffers.len() <= MAX_BUFFERS);
            }
        }
    }

    /// A small change under full-window damage is reported as small, whichever buffer it lands in.
    #[test]
    fn damage_narrows_to_the_changed_tiles() {
        let (w, h) = (640usize, 640usize);
        let mut mapping = vec![1u8; w * h * 4];
        let mut frames = ShmFrames::default();
        let mut held = Vec::new();
        for step in 0..12usize {
            mapping[(100 * w + 200) * 4] = step as u8 + 2;
            let src = ShmSource {
                bytes: &mapping,
                offset: 0,
                stride: w * 4,
                width: w,
                height: h,
                opaque: false,
            };
            let mut damage = FrameDamage::empty();
            damage.add(DamageRect::from_size((w as i32, h as i32).into()));
            let (frame, damage) = frames.import(&src, &damage).unwrap();
            if step > 0 {
                assert_eq!(
                    damage.clipped_rects(w as u32, h as u32),
                    Some(vec![(192, 64, 64, 64)]),
                    "step {step}"
                );
            }
            held.push(frame);
            if held.len() > 1 + step % 2 {
                held.remove(0);
            }
        }
    }

    #[test]
    fn a_mapping_too_small_for_the_frame_is_refused() {
        let bytes = vec![0u8; 100];
        let src = ShmSource {
            bytes: &bytes,
            offset: 0,
            stride: 40,
            width: 10,
            height: 3,
            opaque: false,
        };
        assert!(ShmFrames::default()
            .import(&src, &FrameDamage::Full)
            .is_none());
    }
}
