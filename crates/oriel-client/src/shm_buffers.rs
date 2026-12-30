//! The buffers of one surface, reused so that a new frame costs only its changed pixels.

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

use crate::link::{tinted, Look};
use oriel_codec::smart_tile::copy_frame;
use smithay_client_toolkit::reexports::client::protocol::{wl_shm, wl_surface::WlSurface};
use smithay_client_toolkit::shm::{
    slot::{Buffer, SlotPool},
    Shm,
};

const TILE: usize = 64;
/// One on screen, one the host compositor may still be reading, and one to draw to.
const MAX_BUFFERS: usize = 3;

/// The tiles in which a buffer's pixels are older than the latest frame.
#[derive(Clone)]
struct Stale {
    width: usize,
    height: usize,
    tiles: Vec<bool>,
}

impl Stale {
    fn none(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            tiles: vec![false; width.div_ceil(TILE) * height.div_ceil(TILE)],
        }
    }

    /// Mark the tiles `damage` touches, or all of them when it is empty (a full frame).
    fn mark(&mut self, damage: &[(i32, i32, i32, i32)]) {
        if damage.is_empty() {
            self.tiles.fill(true);
        }
        let cols = self.width.div_ceil(TILE);
        for &(x, y, w, h) in damage {
            let clamp = |v: i32, max: usize| usize::try_from(v).map_or(0, |v| v.min(max));
            let (x0, x1) = (clamp(x, self.width), clamp(x.saturating_add(w), self.width));
            let (y0, y1) = (
                clamp(y, self.height),
                clamp(y.saturating_add(h), self.height),
            );
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            for ty in y0 / TILE..=(y1 - 1) / TILE {
                self.tiles[ty * cols + x0 / TILE..=ty * cols + (x1 - 1) / TILE].fill(true);
            }
        }
    }

    /// Copy the marked tiles of `frame` to `canvas`, and unmark them.
    fn refresh(&mut self, canvas: &mut [u8], frame: &[u8]) {
        // One large copy runs at about twice the speed of many short ones.
        if self.tiles.iter().filter(|&&t| t).count() * 2 >= self.tiles.len() {
            // On one core: several are no faster, and take ten times the CPU time.
            canvas.copy_from_slice(frame);
            self.tiles.fill(false);
            return;
        }
        let cols = self.width.div_ceil(TILE);
        let stride = self.width * 4;
        for (ty, tiles) in self.tiles.chunks_mut(cols).enumerate() {
            for y in ty * TILE..((ty + 1) * TILE).min(self.height) {
                let mut tx = 0;
                while tx < cols {
                    let run = tiles[tx..].iter().take_while(|&&t| t).count();
                    if run > 0 {
                        let (from, to) = (tx * TILE * 4, ((tx + run) * TILE * 4).min(stride));
                        canvas[y * stride + from..y * stride + to]
                            .copy_from_slice(&frame[y * stride + from..y * stride + to]);
                    }
                    tx += run + 1;
                }
            }
            tiles.fill(false);
        }
    }
}

#[derive(Default)]
pub(crate) struct SurfaceBuffers {
    size: (u32, u32),
    /// Oldest first.
    buffers: Vec<(Buffer, Stale)>,
    /// The memory of `buffers`.
    pool: Option<SlotPool>,
    /// The last frame as it came, while it is shown in another look.
    untinted: Option<Vec<u8>>,
}

impl SurfaceBuffers {
    /// Forget what the buffers hold, after a frame was not drawn.
    pub(crate) fn clear(&mut self) {
        self.buffers.clear();
    }

    /// Attach a buffer holding `bgra` to `surface`. It differs from the frame of the last call
    /// only within `damage` (empty: anywhere). `false` if no buffer could be allocated.
    pub(crate) fn attach(
        &mut self,
        surface: &WlSurface,
        shm: &Shm,
        (width, height): (u32, u32),
        format: wl_shm::Format,
        bgra: &[u8],
        damage: &[(i32, i32, i32, i32)],
    ) -> bool {
        if self.size != (width, height) {
            *self = Self {
                size: (width, height),
                pool: self.pool.take(),
                ..Self::default()
            };
        }
        for (_, stale) in &mut self.buffers {
            stale.mark(damage);
        }
        match self.draw_shm(shm, (width, height), format, bgra) {
            Some(buffer) => buffer.attach_to(surface).is_ok(),
            None => false,
        }
    }

    /// Attach the last frame again in another look, or as it came. The pixels are read back from
    /// the buffer on screen, so frames cost nothing extra while there is no need for this.
    /// `false` if there is nothing to change.
    pub(crate) fn tint(&mut self, surface: &WlSurface, shm: &Shm, look: Option<Look>) -> bool {
        let frame = match self.untinted.take() {
            None if look.is_none() => return false,
            None => self.last_frame(),
            frame => frame,
        };
        let Some(frame) = frame else {
            return false;
        };
        let changed = look.map(|look| tinted(&frame, look));
        let bgra = changed.as_ref().unwrap_or(&frame);
        let format = wl_shm::Format::Argb8888;
        let attached = self.attach(surface, shm, self.size, format, bgra, &[]);
        self.untinted = look.map(|_| frame);
        attached
    }

    pub(crate) fn is_tinted(&self) -> bool {
        self.untinted.is_some()
    }

    /// Forget the frame kept by [`Self::tint`], for a new one. If there was one, the new frame
    /// differs from what is on screen everywhere.
    pub(crate) fn forget_tint(&mut self) -> bool {
        self.untinted.take().is_some()
    }

    /// The pixels last attached.
    fn last_frame(&mut self) -> Option<Vec<u8>> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let slot = self.buffers.last()?.0.slot();
        // The compositor only reads it, too.
        let canvas = self.pool.as_mut()?.raw_data_mut(&slot);
        canvas.get(..width * height * 4).map(<[u8]>::to_vec)
    }

    fn draw_shm(
        &mut self,
        shm: &Shm,
        (width, height): (u32, u32),
        format: wl_shm::Format,
        bgra: &[u8],
    ) -> Option<&Buffer> {
        let needed = width as usize * height as usize * 4;
        if self.pool.is_none() {
            self.pool = Some(SlotPool::new(needed, shm).ok()?);
        }
        let pool = self.pool.as_mut()?;
        // The newest released buffer misses the fewest tiles.
        let free = self
            .buffers
            .iter()
            .rposition(|(buffer, _)| buffer.canvas(pool).is_some());
        let entry = match free {
            Some(i) => {
                let (buffer, mut stale) = self.buffers.remove(i);
                stale.refresh(&mut buffer.canvas(pool)?[..needed], &bgra[..needed]);
                (buffer, stale)
            }
            None => {
                let int = |n: usize| i32::try_from(n).ok();
                let (columns, rows) = (int(width as usize)?, int(height as usize)?);
                let (buffer, canvas) = pool
                    .create_buffer(columns, rows, int(width as usize * 4)?, format)
                    .ok()?;
                copy_frame(&mut canvas[..needed], &bgra[..needed]);
                (buffer, Stale::none(width as usize, height as usize))
            }
        };
        if self.buffers.len() >= MAX_BUFFERS {
            self.buffers.remove(0);
        }
        self.buffers.push(entry);
        self.buffers.last().map(|(buffer, _)| buffer)
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "small numbers chosen by the tests"
)]
mod tests {
    use super::*;

    /// Two canvases refreshed in an irregular order both end up exact.
    #[test]
    fn refreshing_stale_tiles_reproduces_the_frame() {
        let (w, h) = (200usize, 150usize);
        let mut frame = vec![0u8; w * h * 4];
        let mut canvases = [
            (frame.clone(), Stale::none(w, h)),
            (frame.clone(), Stale::none(w, h)),
        ];
        for step in 0..200usize {
            let (x, y) = (step * 37 % w, step * 53 % h);
            let (rw, rh) = (
                (step * 13 % 90 + 1).min(w - x),
                (step * 7 % 70 + 1).min(h - y),
            );
            for row in y..y + rh {
                frame[(row * w + x) * 4..(row * w + x + rw) * 4].fill(step as u8);
            }
            // Damage may reach outside the frame.
            let grow = (step % 3 * 5) as i32;
            let damage = if step % 41 == 40 {
                vec![]
            } else {
                vec![(
                    x as i32 - grow,
                    y as i32 - grow,
                    rw as i32 + 2 * grow,
                    rh as i32 + 2 * grow,
                )]
            };
            for (_, stale) in &mut canvases {
                stale.mark(&damage);
            }
            let (canvas, stale) = &mut canvases[usize::from(step % 5 < 2)];
            stale.refresh(canvas, &frame);
            assert!(*canvas == frame, "step {step}");
        }
    }
}
