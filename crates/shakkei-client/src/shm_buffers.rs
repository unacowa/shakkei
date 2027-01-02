//! The buffers of one surface, reused so that a new frame costs only its changed pixels. They
//! are `wl_shm` buffers until ones in the memory of the host compositor's GPU are ready.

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

use crate::gpu_buffers::{hold, is_held, GpuBuffers, Import, ImportState};
use crate::gpu_images::{Area, Image, Moves, Uploader};
use crate::link::{tinted, Look};
use crate::window::ClientApp;
use anyhow::{anyhow, Result};
use shakkei_codec::smart_tile::{copy_frame, Moved};
use smithay_client_toolkit::reexports::client::protocol::{
    wl_buffer::WlBuffer, wl_shm, wl_surface::WlSurface,
};
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::shm::{
    slot::{Buffer, SlotPool},
    Shm,
};
use std::sync::{mpsc, Arc};
use tracing::debug;

const TILE: usize = 64;
/// One on screen, one the host compositor may still be reading, and one to draw to.
const MAX_BUFFERS: usize = 3;
/// Frames of one size after which it is worth preparing GPU buffers: not while resizing.
const SETTLED_FRAMES: u32 = 8;
/// Frames in a row on the GPU after which `wl_shm` buffers that had to help out are let go. Mesa
/// keeps its spare buffers as long.
const SPARE_FRAMES: u32 = 20;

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

    /// Unmark the tiles that `moved`, and return where they are now, as few areas.
    fn take_moved(&mut self, moved: &Moved) -> Vec<Area> {
        let mut taken = self.clone();
        if taken.tiles.len() != moved.tiles.len() {
            return Vec::new();
        }
        for ((taken, marked), &moved) in taken
            .tiles
            .iter_mut()
            .zip(&mut self.tiles)
            .zip(&moved.tiles)
        {
            *taken &= moved;
            *marked &= !*taken;
        }
        taken.runs()
    }

    /// The marked tiles, as few areas.
    fn areas(&self) -> Vec<Area> {
        let int = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        if self.is_mostly_marked() {
            return vec![(0, 0, int(self.width), int(self.height))];
        }
        self.runs()
    }

    /// The marked tiles, as areas of one row each.
    fn runs(&self) -> Vec<Area> {
        let int = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let mut areas = Vec::new();
        for (ty, tiles) in self.tiles.chunks(self.width.div_ceil(TILE)).enumerate() {
            let (y0, y1) = (ty * TILE, ((ty + 1) * TILE).min(self.height));
            let mut tx = 0;
            for run in tiles.chunk_by(|a, b| a == b) {
                let (x0, x1) = (tx * TILE, ((tx + run.len()) * TILE).min(self.width));
                if run[0] {
                    areas.push((int(x0), int(y0), int(x1 - x0), int(y1 - y0)));
                }
                tx += run.len();
            }
        }
        areas
    }

    /// Whether to copy the whole frame: that runs at about twice the speed of many short copies.
    fn is_mostly_marked(&self) -> bool {
        self.tiles.iter().filter(|&&t| t).count() * 2 >= self.tiles.len()
    }

    /// Copy the marked tiles of `frame` to `canvas`, and unmark them.
    fn refresh(&mut self, canvas: &mut [u8], frame: &[u8]) {
        if self.is_mostly_marked() {
            // On one core: several are no faster, and take ten times the CPU time.
            canvas.copy_from_slice(frame);
        } else {
            let stride = self.width * 4;
            for (x, y, width, height) in self.areas() {
                let (x, len) = (x as usize * 4, width as usize * 4);
                for row in y as usize..(y + height) as usize {
                    let at = row * stride + x;
                    canvas[at..at + len].copy_from_slice(&frame[at..at + len]);
                }
            }
        }
        self.tiles.fill(false);
    }
}

#[derive(Default)]
pub(crate) struct SurfaceBuffers {
    size: (u32, u32),
    /// Frames drawn at this size.
    drawn: u32,
    /// Oldest first.
    buffers: Vec<(Buffer, Stale)>,
    /// The memory of `buffers`. A pool never shrinks, so it goes when they are not needed.
    pool: Option<SlotPool>,
    /// Keep those for as many frames on the GPU: a while ago the compositor held all of `gpu`.
    spare_for: u32,
    gpu: OnGpu,
    /// The last frame is in the newest buffer of `gpu`, rather than of `buffers`.
    on_gpu: bool,
    /// The last frame as it came, while it is shown in another look.
    untinted: Option<Vec<u8>>,
}

/// The way to buffers on the GPU. Only this window's frames drive it, so each step waits for one.
#[derive(Default)]
enum OnGpu {
    #[default]
    Unused,
    Making(mpsc::Receiver<Result<(Uploader, Vec<Image>)>>),
    Importing(GpuFrames, Vec<(Image, Arc<Import>)>),
    Ready(GpuFrames),
}

struct GpuFrames {
    /// Goes first: that waits until the GPU has finished with the images.
    uploader: Uploader,
    /// Oldest first.
    buffers: Vec<GpuBuffer>,
}

struct GpuBuffer {
    buffer: WlBuffer,
    image: Image,
    stale: Stale,
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

impl GpuFrames {
    /// Draw `frame` to the released buffer that misses the fewest tiles: the newest one. `None`
    /// if the compositor holds them all. What `moved` since the last frame, the GPU moves.
    fn draw(&mut self, frame: &[u8], moved: Option<&Moved>) -> Result<Option<&WlBuffer>> {
        let Some(i) = self.buffers.iter().rposition(|b| !is_held(&b.buffer)) else {
            return Ok(None);
        };
        // On an error it stays, for the uploader to outlive what the GPU may be doing with it.
        self.buffers[i..].rotate_left(1);
        let Some((next, others)) = self.buffers.split_last_mut() else {
            return Ok(None);
        };
        // Not the last frame if that one was the only buffer left.
        let last = others.last().filter(|_| i < others.len());
        let moves = moved.zip(last).map(|(moved, last)| Moves {
            from: &last.image,
            by: moved.by,
            to: next.stale.take_moved(moved),
        });
        // Else a copy of the whole frame draws them too.
        let moves = moves.filter(|m| !m.to.is_empty() && !next.stale.is_mostly_marked());
        let areas = next.stale.areas();
        if !areas.is_empty() {
            next.stale.refresh(self.uploader.staging()?, frame);
        }
        if !areas.is_empty() || moves.is_some() {
            self.uploader.draw(&mut next.image, moves, &areas)?;
        }
        hold(&next.buffer);
        Ok(Some(&next.buffer))
    }
}

impl SurfaceBuffers {
    /// Forget what the buffers hold, after a frame was not drawn.
    pub(crate) fn clear(&mut self) {
        self.buffers.clear();
        self.mark_gpu(&[]);
    }

    /// Whether the newest buffer on the GPU is older than the last frame.
    fn is_behind(&self) -> bool {
        let OnGpu::Ready(frames) = &self.gpu else {
            return true;
        };
        let newest = frames.buffers.last();
        newest.is_none_or(|b| b.stale.tiles.contains(&true))
    }

    fn mark_gpu(&mut self, damage: &[(i32, i32, i32, i32)]) {
        if let OnGpu::Importing(frames, _) | OnGpu::Ready(frames) = &mut self.gpu {
            for buffer in &mut frames.buffers {
                buffer.stale.mark(damage);
            }
        }
    }

    /// Attach a buffer holding `bgra` to `surface`. It differs from the frame of the last call
    /// only within `damage` (empty: anywhere), of which `moved` was elsewhere in that frame.
    /// `false` if no buffer could be allocated.
    pub(crate) fn attach(
        &mut self,
        surface: &WlSurface,
        shm: &Shm,
        mut gpu: Option<&mut GpuBuffers>,
        qh: &QueueHandle<ClientApp>,
        (width, height): (u32, u32),
        format: wl_shm::Format,
        bgra: &[u8],
        damage: &[(i32, i32, i32, i32)],
        moved: Option<&Moved>,
    ) -> bool {
        if self.size != (width, height) {
            *self = Self {
                size: (width, height),
                pool: self.pool.take(),
                ..Self::default()
            };
        }
        self.drawn = self.drawn.saturating_add(1);
        for (_, stale) in &mut self.buffers {
            stale.mark(damage);
        }
        // The newest buffer has the last frame, unless one was not drawn or drawn elsewhere.
        let moved = moved.filter(|_| self.on_gpu && !self.is_behind());
        self.mark_gpu(damage);
        let needed = width as usize * height as usize * 4;
        let drawn = match (self.prepare(gpu.as_deref_mut(), qh), &mut self.gpu) {
            (Ok(()), OnGpu::Ready(frames)) => frames.draw(&bgra[..needed], moved),
            (prepared, _) => prepared.map(|()| None),
        };
        match drawn {
            Ok(Some(buffer)) => {
                surface.attach(Some(buffer), 0, 0);
                self.on_gpu = true;
                self.spare_for = self.spare_for.saturating_sub(1);
                if self.spare_for == 0 {
                    self.buffers.clear();
                    self.pool = None;
                }
                return true;
            }
            Ok(None) => {
                if matches!(self.gpu, OnGpu::Ready(_)) {
                    self.spare_for = SPARE_FRAMES;
                }
            }
            Err(err) => {
                self.gpu = OnGpu::Unused;
                if let Some(gpu) = gpu {
                    gpu.give_up(&err);
                }
            }
        }
        self.on_gpu = false;
        match self.draw_shm(shm, (width, height), format, bgra) {
            Some(buffer) => buffer.attach_to(surface).is_ok(),
            None => false,
        }
    }

    /// Attach the last frame again in another look, or as it came. The pixels are read back from
    /// the buffer on screen, so frames cost nothing extra while there is no need for this.
    /// `false` if there is nothing to change.
    pub(crate) fn tint(
        &mut self,
        surface: &WlSurface,
        shm: &Shm,
        qh: &QueueHandle<ClientApp>,
        look: Option<Look>,
    ) -> bool {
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
        let attached = self.attach(surface, shm, None, qh, self.size, format, bgra, &[], None);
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
        if self.on_gpu {
            let OnGpu::Ready(frames) = &mut self.gpu else {
                return None;
            };
            let image = &mut frames.buffers.last_mut()?.image;
            return frames.uploader.read(image).ok().map(<[u8]>::to_vec);
        }
        let slot = self.buffers.last()?.0.slot();
        // The compositor only reads it, too.
        let canvas = self.pool.as_mut()?.raw_data_mut(&slot);
        canvas.get(..width * height * 4).map(<[u8]>::to_vec)
    }

    /// Take the next step towards buffers on the GPU.
    fn prepare(&mut self, gpu: Option<&mut GpuBuffers>, qh: &QueueHandle<ClientApp>) -> Result<()> {
        let size @ (width, height) = self.size;
        let Some((gpu, (shared, offer))) = gpu.and_then(|g| {
            let found = g.for_size(width, height)?;
            Some((g, found))
        }) else {
            if !matches!(self.gpu, OnGpu::Ready(_)) {
                self.gpu = OnGpu::Unused;
            }
            return Ok(());
        };
        self.gpu = match std::mem::take(&mut self.gpu) {
            OnGpu::Unused if self.drawn >= SETTLED_FRAMES => {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let make = || {
                        let gpu = shared.get(&offer)?;
                        let images = (0..MAX_BUFFERS).map(|_| Image::new(&gpu, size));
                        Ok((Uploader::new(&gpu, size)?, images.collect::<Result<_>>()?))
                    };
                    tx.send(make())
                });
                OnGpu::Making(rx)
            }
            OnGpu::Making(rx) => match rx.try_recv() {
                Ok(made) => {
                    let (uploader, images) = made?;
                    let size = (i32::try_from(width)?, i32::try_from(height)?);
                    let import = |image: Image| {
                        let import = gpu.import(&image, size, qh);
                        (image, import)
                    };
                    let frames = GpuFrames {
                        uploader,
                        buffers: Vec::new(),
                    };
                    OnGpu::Importing(frames, images.into_iter().map(import).collect())
                }
                Err(mpsc::TryRecvError::Empty) => OnGpu::Making(rx),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(anyhow!("the thread making images died"));
                }
            },
            OnGpu::Importing(mut frames, mut left) => {
                while let Some((image, import)) = left.pop() {
                    match import.take() {
                        ImportState::Waiting => {
                            left.push((image, import));
                            break;
                        }
                        ImportState::Refused => {
                            return Err(anyhow!("the compositor refused a buffer"));
                        }
                        ImportState::Done(buffer) => {
                            let mut stale = Stale::none(width as usize, height as usize);
                            stale.mark(&[]);
                            frames.buffers.push(GpuBuffer {
                                buffer,
                                image,
                                stale,
                            });
                        }
                    }
                }
                if left.is_empty() {
                    debug!(width, height, "frames go through the GPU");
                    OnGpu::Ready(frames)
                } else {
                    OnGpu::Importing(frames, left)
                }
            }
            same => same,
        };
        Ok(())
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
            let areas = stale.areas();
            let marked =
                (0..w * h).filter(|i| stale.tiles[i / w / TILE * w.div_ceil(TILE) + i % w / TILE]);
            let covered: u32 = areas.iter().map(|&(_, _, w, h)| w * h).sum();
            assert!(covered as usize == marked.count() || covered as usize == w * h);
            stale.refresh(canvas, &frame);
            assert!(*canvas == frame, "step {step}");
        }
    }
}
