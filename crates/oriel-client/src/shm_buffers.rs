//! The buffers of one surface, reused so that a new frame costs only its changed pixels. They
//! are `wl_shm` buffers until ones the host compositor's GPU reads in place are ready.

use crate::gpu_buffers::{hold, is_held, GpuBuffers, Import, ImportState, Memory};
use crate::window::ClientApp;
use oriel_proto::smart_tile::{copy_frame, copy_rows};
use smithay_client_toolkit::reexports::client::protocol::{
    wl_buffer::WlBuffer, wl_shm, wl_surface::WlSurface,
};
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::shm::slot::{Buffer, SlotPool};
use std::sync::{mpsc, Arc};

const TILE: usize = 64;
/// One on screen, one the host compositor may still be reading, and one to draw to.
const MAX_BUFFERS: usize = 3;
/// Frames of one size after which it is worth preparing GPU buffers: not while resizing.
const SETTLED_FRAMES: u32 = 8;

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
            let clamp = |v: i32, max: usize| (v.max(0) as usize).min(max);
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

    /// Copy the marked tiles of `frame` to `canvas`, whose rows are `pitch` bytes apart, and
    /// unmark them.
    fn refresh(&mut self, canvas: &mut [u8], pitch: usize, frame: &[u8]) {
        // One large copy runs at about twice the speed of many short ones.
        if self.tiles.iter().filter(|&&t| t).count() * 2 >= self.tiles.len() {
            copy_rows(canvas, pitch, frame, self.width * 4);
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
                        canvas[y * pitch + from..y * pitch + to]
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
pub struct SurfaceBuffers {
    size: (u32, u32),
    /// Frames drawn at this size.
    drawn: u32,
    /// Oldest first.
    buffers: Vec<(Buffer, Stale)>,
    /// Oldest first.
    gpu: Vec<GpuBuffer>,
    /// The next one of `gpu`.
    preparing: Option<Preparing>,
}

struct GpuBuffer {
    buffer: WlBuffer,
    memory: Memory,
    stale: Stale,
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

enum Preparing {
    Memory(mpsc::Receiver<std::io::Result<Memory>>),
    Import(Memory, Arc<Import>),
}

impl SurfaceBuffers {
    /// Forget what the buffers hold, after a frame was not drawn.
    pub fn clear(&mut self) {
        self.buffers.clear();
        for gpu in &mut self.gpu {
            gpu.stale.mark(&[]);
        }
    }

    /// Attach a buffer holding `bgra` to `surface`. It differs from the frame of the last call
    /// only within `damage` (empty: anywhere). `false` if no buffer could be allocated.
    #[allow(clippy::too_many_arguments)]
    pub fn attach(
        &mut self,
        surface: &WlSurface,
        pool: &mut SlotPool,
        gpu: Option<&mut GpuBuffers>,
        qh: &QueueHandle<ClientApp>,
        (width, height): (u32, u32),
        format: wl_shm::Format,
        bgra: &[u8],
        damage: &[(i32, i32, i32, i32)],
    ) -> bool {
        if self.size != (width, height) {
            *self = Self {
                size: (width, height),
                ..Self::default()
            };
        }
        self.drawn = self.drawn.saturating_add(1);
        for (_, stale) in &mut self.buffers {
            stale.mark(damage);
        }
        for gpu in &mut self.gpu {
            gpu.stale.mark(damage);
        }
        let needed = width as usize * height as usize * 4;
        if let Some(gpu) = gpu.filter(|g| g.suits(width, height)) {
            self.prepare(gpu, qh);
        }
        // The newest released buffer misses the fewest tiles.
        if let Some(i) = self.gpu.iter().rposition(|g| !is_held(&g.buffer)) {
            let mut gpu = self.gpu.remove(i);
            let (stale, pitch) = (&mut gpu.stale, gpu.memory.pitch);
            gpu.memory
                .write(|canvas| stale.refresh(canvas, pitch, &bgra[..needed]));
            hold(&gpu.buffer);
            surface.attach(Some(&gpu.buffer), 0, 0);
            self.gpu.push(gpu);
            if self.gpu.len() == MAX_BUFFERS {
                self.buffers.clear();
            }
            return true;
        }
        match self.draw_shm(pool, (width, height), format, bgra) {
            Some(buffer) => buffer.attach_to(surface).is_ok(),
            None => false,
        }
    }

    /// Take the next step towards another GPU buffer. Only this window's frames drive it, so
    /// each step waits for one.
    fn prepare(&mut self, gpu: &mut GpuBuffers, qh: &QueueHandle<ClientApp>) {
        let (width, height) = self.size;
        self.preparing = match self.preparing.take() {
            None if self.drawn >= SETTLED_FRAMES && self.gpu.len() < MAX_BUFFERS => {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || tx.send(Memory::new(width, height)));
                Some(Preparing::Memory(rx))
            }
            None => None,
            Some(Preparing::Memory(rx)) => match rx.try_recv() {
                Ok(Ok(memory)) => {
                    let import = gpu.import(&memory, qh);
                    Some(Preparing::Import(memory, import))
                }
                Err(mpsc::TryRecvError::Empty) => Some(Preparing::Memory(rx)),
                Ok(Err(err)) => {
                    gpu.give_up(&err.to_string());
                    None
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    gpu.give_up("the thread allocating memory died");
                    None
                }
            },
            Some(Preparing::Import(memory, import)) => match import.take() {
                ImportState::Waiting => Some(Preparing::Import(memory, import)),
                ImportState::Refused => {
                    gpu.give_up("the compositor refused a buffer");
                    None
                }
                ImportState::Done(buffer) => {
                    let mut stale = Stale::none(width as usize, height as usize);
                    stale.mark(&[]);
                    self.gpu.push(GpuBuffer {
                        buffer,
                        memory,
                        stale,
                    });
                    None
                }
            },
        };
    }

    fn draw_shm(
        &mut self,
        pool: &mut SlotPool,
        (width, height): (u32, u32),
        format: wl_shm::Format,
        bgra: &[u8],
    ) -> Option<&Buffer> {
        let needed = width as usize * height as usize * 4;
        let pitch = width as usize * 4;
        // The newest released buffer misses the fewest tiles.
        let free = self
            .buffers
            .iter()
            .rposition(|(buffer, _)| buffer.canvas(pool).is_some());
        let entry = match free {
            Some(i) => {
                let (buffer, mut stale) = self.buffers.remove(i);
                stale.refresh(&mut buffer.canvas(pool)?[..needed], pitch, &bgra[..needed]);
                (buffer, stale)
            }
            None => {
                let (buffer, canvas) = pool
                    .create_buffer(width as i32, height as i32, pitch as i32, format)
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
        // One with longer rows, as GPU buffers have.
        let pitch = w * 4 + 224;
        let mut padded = vec![7u8; pitch * h];
        let mut padded_stale = Stale::none(w, h);
        padded_stale.mark(&[]);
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
            padded_stale.mark(&damage);
            let (canvas, stale) = &mut canvases[usize::from(step % 5 < 2)];
            stale.refresh(canvas, w * 4, &frame);
            assert!(*canvas == frame, "step {step}");
            if step % 3 == 0 {
                padded_stale.refresh(&mut padded, pitch, &frame);
                for (y, row) in padded.chunks(pitch).enumerate() {
                    assert!(row[..w * 4] == frame[y * w * 4..(y + 1) * w * 4], "row {y}");
                    assert!(row[w * 4..].iter().all(|&b| b == 7), "padding of row {y}");
                }
            }
        }
    }
}
