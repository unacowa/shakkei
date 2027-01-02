//! Takes in the buffers apps commit, and what changed in them.

use crate::shm_frames::ShmFrames;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use smithay::backend::allocator::Buffer as _;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Client, Resource};
use smithay::utils::{Logical, Rectangle, Transform};
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::{
    add_pre_commit_hook, get_role, with_states, BufferAssignment, CompositorClientState,
    CompositorHandler, CompositorState, SurfaceAttributes,
};
use smithay::wayland::dmabuf::get_dmabuf;
use smithay::wayland::drm_syncobj::DrmSyncobjCachedState;
use smithay::wayland::seat::CURSOR_IMAGE_ROLE;
use smithay::wayland::shm::{with_buffer_contents, ShmHandler, ShmState};
use smithay::wayland::viewporter::ViewportCachedState;
use smithay::xwayland::XWaylandClientData;
use tracing::debug;

use crate::damage::{surface_damage_to_frame, FrameDamage, SurfaceView};
use crate::gpu::{BgraFrame, FramePixels, ImportedFrame};
use crate::shm_frames::ShmSource;

use super::readback::ReadbackJobState;
use super::run::ClientState;
use super::surface_tree::surface_logical_size;
use super::AppState;

/// What surfaces show, by `WlSurface::id()`.
#[derive(Default)]
pub(super) struct Buffers {
    /// The frame of each surface, on the CPU or in VRAM.
    pub(super) frames: HashMap<ObjectId, ImportedFrame>,
    /// Generation of each entry in `frames`, bumped whenever a new buffer is stored.
    pub(super) gens: HashMap<ObjectId, u64>,
    next_gen: u64,
    /// Damage reported since the surface's frame was last composited.
    damage: HashMap<ObjectId, SurfaceDamageState>,
    /// Reusable frames of each surface that commits `wl_shm` buffers.
    shm_frames: HashMap<ObjectId, ShmFrames>,
    /// Surfaces with large `wl_shm` buffers, which may be taken into VRAM.
    shm_uploads: HashMap<ObjectId, ShmUpload>,
}

impl Buffers {
    /// What [`AppState::take_surface_damage`] would take, if anything was reported.
    pub(super) fn pending_damage(&self, id: &ObjectId) -> Option<&FrameDamage> {
        self.damage.get(id).map(|state| &state.pending)
    }
}

/// Damage a surface's clients reported since its frame was last composited.
#[derive(Default)]
pub(super) struct SurfaceDamageState {
    pending: FrameDamage,
    /// How the stored frame was derived from its buffer; damage is relative to a frame with
    /// the same view.
    view: Option<SurfaceView>,
}

impl CompositorHandler for AppState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        if let Some(state) = client.get_data::<ClientState>() {
            return &state.compositor_state;
        }
        if let Some(state) = client.get_data::<XWaylandClientData>() {
            return &state.compositor_state;
        }
        panic!("unknown Wayland client data type");
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        add_pre_commit_hook::<Self, _>(surface, |state, _dh, surface| {
            state.queue_buffer_readback(surface);
        });
    }

    fn commit(&mut self, surface: &WlSurface) {
        self.popups.commit(surface);
        self.forget_removed_cursor(surface);

        let state = with_states(surface, |states| {
            let (buffer, damage, scale, transform) = {
                let mut attrs = states.cached_state.get::<SurfaceAttributes>();
                let current = attrs.current();
                let buffer = match current.buffer.take() {
                    Some(BufferAssignment::NewBuffer(buf)) => Some(buf),
                    _ => None,
                };
                // Drained on every commit: smithay appends each commit's damage to the
                // current state, which would otherwise grow for the surface's lifetime.
                let damage = std::mem::take(&mut current.damage);
                (
                    buffer,
                    damage,
                    current.buffer_scale,
                    Transform::from(current.buffer_transform),
                )
            };
            let viewport_src = states
                .cached_state
                .get::<ViewportCachedState>()
                .current()
                .src;
            let release_point = states
                .cached_state
                .get::<DrmSyncobjCachedState>()
                .current()
                .release_point
                .take();
            // Always consumed, so a job never outlives the commit it was merged into.
            let readback_job = states
                .cached_state
                .get::<ReadbackJobState>()
                .current()
                .job
                .take();
            (
                buffer,
                damage,
                scale,
                transform,
                viewport_src,
                release_point,
                readback_job,
            )
        });
        let (buffer_opt, damage, scale, transform, viewport_src, release_point, readback_job) =
            state;
        let readback_frame = readback_job.and_then(|id| self.take_readback(surface, id));

        if let Some(buffer) = buffer_opt {
            // Set when the frame came with its exact damage.
            let mut shm_damage: Option<FrameDamage> = None;
            let mut shm_uploaded = false;
            let (frame, crop): (Option<ImportedFrame>, _) = if let Ok(dmabuf) = get_dmabuf(&buffer)
            {
                // Imported/blitted before this commit was applied (see `queue_buffer_readback`).
                let crop = buffer_crop(viewport_src, dmabuf.size(), scale, transform);
                (readback_frame, crop)
            } else {
                let size = shm_buffer_size(&buffer);
                let crop = size.and_then(|(w, h)| {
                    buffer_crop(viewport_src, (w as i32, h as i32).into(), scale, transform)
                });
                match (size, crop) {
                    (Some((w, h)), None) => {
                        let view = SurfaceView {
                            frame_size: (w, h),
                            logical_size: surface_logical_size(surface, w, h),
                            buffer_scale: scale,
                            transform,
                            crop: None,
                        };
                        let pixels = match self.upload_shm_frame(surface, &buffer, &damage, &view) {
                            Some(handle) => {
                                shm_uploaded = true;
                                Some(FramePixels::Gpu(handle))
                            }
                            None => {
                                let frame = self.import_shm_frame(surface, &buffer, &damage, &view);
                                shm_damage = frame.as_ref().map(|(_, damage)| damage.clone());
                                frame.map(|(pixels, _)| FramePixels::Cpu(pixels))
                            }
                        };
                        (pixels.map(|pixels| (w, h, pixels)), None)
                    }
                    (_, Some(rect)) => {
                        let frame = read_shm_buffer(&buffer).map(|f| crop_frame(&f, rect));
                        let frame = frame.map(|(w, h, px)| (w, h, FramePixels::Cpu(Arc::new(px))));
                        (frame, crop)
                    }
                    (None, None) => (None, None),
                }
            };
            if get_dmabuf(&buffer).is_ok() {
                let buffer_use = self.gpu.use_buffer(buffer, release_point);
                let app_frame = match &frame {
                    Some((_, _, FramePixels::Gpu(handle))) => handle.app_frame(),
                    _ => None,
                };
                // Of a copied one, the use is over.
                if let Some(app_frame) = app_frame {
                    app_frame.keep(buffer_use);
                }
            } else {
                buffer.release();
            }
            if shm_damage.is_none() {
                self.buffers.shm_frames.remove(&surface.id());
            }
            if !shm_uploaded {
                if let Some(state) = self.buffers.shm_uploads.get_mut(&surface.id()) {
                    state.texture_current = false;
                }
            }
            match frame {
                Some(frame) => {
                    let (w, h) = (frame.0, frame.1);
                    let view = SurfaceView {
                        frame_size: (w, h),
                        logical_size: surface_logical_size(surface, w, h),
                        buffer_scale: scale,
                        transform,
                        crop,
                    };
                    self.record_surface_damage(surface, &damage, shm_damage, view);
                    self.store_surface_buffer(surface, frame);
                }
                // The stored frame stays behind the client's, which the next commit's
                // damage is relative to.
                None => {
                    self.buffers.damage.entry(surface.id()).or_default().pending =
                        FrameDamage::Full;
                }
            }
        }

        self.surface_contents_updated(surface);
        self.constrained_surface_changed(surface);
    }

    fn destroyed(&mut self, surface: &WlSurface) {
        self.forget_surface_buffer(&surface.id());
        self.gpu.surface_buffers.remove(&surface.id());
        self.pending_kde_decorations.remove(&surface.id());
        self.drop_readbacks(surface);
        self.constrained_surface_changed(surface);
    }
}

/// `wl_shm` buffers smaller than this always stay on the CPU.
const SHM_UPLOAD_MIN_PIXELS: u64 = 1_000_000;

/// This many large changes, each this soon after the one before, start the uploads. Apps that
/// draw on the GPU often show their first few frames through `wl_shm`; taking those into VRAM
/// would only set up an encoder there that takes memory from the frames that follow.
const SHM_UPLOAD_STREAK: u32 = 4;

const SHM_UPLOAD_START: Duration = Duration::from_millis(250);

/// The uploads go on until there was no large change for this long.
const SHM_UPLOAD_KEEP: Duration = Duration::from_secs(1);

/// Whether a surface's `wl_shm` buffers are being taken into VRAM.
#[derive(Default)]
pub(super) struct ShmUpload {
    active: bool,
    last_large: Option<std::time::Instant>,
    /// Large changes in quick succession, up to `last_large`.
    streak: u32,
    /// The surface's texture holds its latest buffer, so only damage needs uploading.
    texture_current: bool,
}

impl AppState {
    /// Add one commit's damage to what `surface` has pending for its next composite. A frame
    /// derived from its buffer differently than the last one is damaged as a whole.
    fn record_surface_damage(
        &mut self,
        surface: &WlSurface,
        damage: &[smithay::wayland::compositor::Damage],
        exact: Option<FrameDamage>,
        view: SurfaceView,
    ) {
        let entry = self.buffers.damage.entry(surface.id()).or_default();
        let frame_damage = if entry.view.as_ref() == Some(&view) {
            exact.unwrap_or_else(|| surface_damage_to_frame(damage, &view))
        } else {
            FrameDamage::Full
        };
        entry.pending.merge(frame_damage);
        entry.view = Some(view);
    }

    /// Take the damage pending for the surface `id`.
    pub(super) fn take_surface_damage(&mut self, id: &ObjectId) -> FrameDamage {
        self.buffers
            .damage
            .get_mut(id)
            .map(|state| std::mem::replace(&mut state.pending, FrameDamage::empty()))
            .unwrap_or(FrameDamage::Full)
    }

    /// If `surface` is a cursor and this commit takes its picture away, forget the picture.
    /// Windows and popups are unmapped where they lose theirs.
    fn forget_removed_cursor(&mut self, surface: &WlSurface) {
        let removed = get_role(surface) == Some(CURSOR_IMAGE_ROLE)
            && with_states(surface, |states| {
                let mut attrs = states.cached_state.get::<SurfaceAttributes>();
                matches!(attrs.current().buffer, Some(BufferAssignment::Removed))
            });
        if removed {
            self.forget_surface_buffer(&surface.id());
        }
    }

    /// Drop the stored frame of the surface `id` and everything derived from it.
    pub(super) fn forget_surface_buffer(&mut self, id: &ObjectId) {
        self.buffers.frames.remove(id);
        self.buffers.gens.remove(id);
        self.buffers.damage.remove(id);
        self.buffers.shm_frames.remove(id);
        self.buffers.shm_uploads.remove(id);
    }

    /// While much of a large `wl_shm` surface keeps changing, take its frames into VRAM, where
    /// they are scanned and encoded faster. Returns `None` for frames to handle on the CPU,
    /// which is quicker for small changes such as typing.
    fn upload_shm_frame(
        &mut self,
        surface: &WlSurface,
        buffer: &WlBuffer,
        damage: &[smithay::wayland::compositor::Damage],
        view: &SurfaceView,
    ) -> Option<crate::gpu::GpuFrameHandle> {
        let (w, h) = view.frame_size;
        if u64::from(w) * u64::from(h) < SHM_UPLOAD_MIN_PIXELS {
            return None;
        }
        let gpu = self.gpu.importer.as_mut()?;
        let same_view = self
            .buffers
            .damage
            .get(&surface.id())
            .is_some_and(|state| state.view.as_ref() == Some(view));
        let rects = if same_view {
            surface_damage_to_frame(damage, view).clipped_rects(w, h)
        } else {
            None
        };
        let area = rects.as_ref().map_or(u64::MAX, |rects| {
            rects.iter().map(|r| u64::from(r.2) * u64::from(r.3)).sum()
        });

        let now = std::time::Instant::now();
        let state = self.buffers.shm_uploads.entry(surface.id()).or_default();
        let since_large = state.last_large.map(|at| now.duration_since(at));
        if area >= u64::from(w) * u64::from(h) / 4 {
            state.streak = match since_large {
                Some(since) if since < SHM_UPLOAD_START => state.streak + 1,
                _ => 1,
            };
            state.last_large = Some(now);
        }
        state.active = if state.active {
            since_large.is_some_and(|since| since < SHM_UPLOAD_KEEP)
        } else {
            state.streak >= SHM_UPLOAD_STREAK && state.last_large == Some(now)
        };
        if !state.active {
            return None;
        }

        let rects: Vec<Rectangle<i32, smithay::utils::Buffer>> = match rects {
            Some(rects) if state.texture_current => rects
                .iter()
                .map(|r| {
                    Rectangle::new(
                        (r.0 as i32, r.1 as i32).into(),
                        (r.2 as i32, r.3 as i32).into(),
                    )
                })
                .collect(),
            _ => Vec::new(),
        };
        let written = shm_source(buffer, |src| gpu.write_shm(src)).flatten();
        let direct = written.is_some();
        let handle = written
            .or_else(|| with_states(surface, |states| gpu.import_shm(buffer, states, &rects)));
        state.texture_current = handle.is_some() && !direct;
        debug!(
            width = w,
            height = h,
            direct,
            format = ?with_buffer_contents(buffer, |_, _, spec| spec.format).ok(),
            upload_us = now.elapsed().as_micros() as u64,
            "uploaded shm buffer"
        );
        if handle.is_some() {
            self.ensure_gpu_trim_timer();
        }
        handle
    }

    /// Take the uncropped `wl_shm` buffer committed to `surface` in as a frame, with the damage
    /// narrowed to tiles that may really have changed.
    fn import_shm_frame(
        &mut self,
        surface: &WlSurface,
        buffer: &WlBuffer,
        damage: &[smithay::wayland::compositor::Damage],
        view: &SurfaceView,
    ) -> Option<(Arc<Vec<u8>>, FrameDamage)> {
        let started = std::time::Instant::now();
        let same_view = self
            .buffers
            .damage
            .get(&surface.id())
            .is_some_and(|state| state.view.as_ref() == Some(view));
        let damage = if same_view {
            surface_damage_to_frame(damage, view)
        } else {
            FrameDamage::Full
        };
        let frames = self.buffers.shm_frames.entry(surface.id()).or_default();
        let imported = shm_source(buffer, |src| frames.import(src, &damage)).flatten();
        debug!(
            width = view.frame_size.0,
            height = view.frame_size.1,
            read_us = started.elapsed().as_micros() as u64,
            "read shm buffer"
        );
        imported
    }

    fn store_surface_buffer(&mut self, surface: &WlSurface, (w, h, pixels): ImportedFrame) {
        if w > 0 && h > 0 {
            self.buffers.next_gen += 1;
            self.buffers
                .gens
                .insert(surface.id(), self.buffers.next_gen);
            self.buffers.frames.insert(surface.id(), (w, h, pixels));
        }
    }

    /// Re-emit the cursor or recomposite the window owning `surface` after its contents changed.
    fn surface_contents_updated(&mut self, surface: &WlSurface) {
        self.cursor_surface_updated(surface);

        let Some(window_id) = self.window_for_surface(surface) else {
            return;
        };

        if let Some(tracked) = self.windows.get_mut(&window_id) {
            tracked.window.on_commit();
            if let Some(toplevel) = tracked.window.toplevel() {
                let root_surface = toplevel.wl_surface().clone();
                self.recomposite_window(window_id, &root_surface);
            }
        } else if self.popup_windows.contains_key(&window_id) {
            self.recomposite_popup(window_id);
        } else if self.x11.windows.contains_key(&window_id) {
            self.recomposite_x11_window(window_id, surface);
        } else if self.x11.popups.contains_key(&window_id) {
            self.recomposite_x11_popup(window_id, surface);
        }
    }
}

/// Run `f` on the pixels of a `wl_shm` buffer.
fn shm_source<T>(buffer: &WlBuffer, f: impl FnOnce(&ShmSource) -> T) -> Option<T> {
    with_buffer_contents(buffer, |ptr, len, spec| {
        f(&ShmSource {
            // SAFETY: smithay keeps the `len` bytes at `ptr` mapped while this closure runs, and
            // handles the SIGBUS if the app truncates them. The app may write to them meanwhile,
            // which Rust does not allow for a slice, strictly speaking. Any byte is a valid `u8`,
            // so what can happen in practice is a torn frame, which the app's next commit
            // replaces, and `f` only compares and copies the pixels. Copying through the raw pointer first would be sound, at the cost of a copy.
            bytes: unsafe { std::slice::from_raw_parts(ptr, len) },
            offset: spec.offset.max(0) as usize,
            stride: spec.stride.max(0) as usize,
            width: spec.width.max(0) as usize,
            height: spec.height.max(0) as usize,
            opaque: spec.format == wl_shm::Format::Xrgb8888,
        })
    })
    .ok()
}

/// The region of a buffer selected by a `wp_viewport` source rectangle, in buffer pixels, or
/// `None` when the whole buffer is used. Clients such as Chromium allocate padded buffers and
/// crop them this way.
pub(super) fn buffer_crop(
    src: Option<Rectangle<f64, Logical>>,
    buffer_size: smithay::utils::Size<i32, smithay::utils::Buffer>,
    buffer_scale: i32,
    transform: Transform,
) -> Option<Rectangle<f64, smithay::utils::Buffer>> {
    let src = src?;
    let scale = buffer_scale.max(1);
    let surface_size = buffer_size.to_logical(scale, transform).to_f64();
    let full = Rectangle::from_size(buffer_size.to_f64());
    let rect = src
        .to_buffer(f64::from(scale), transform, &surface_size)
        .intersection(full)?;
    (rect != full).then_some(rect)
}

/// Crop a CPU frame to `rect` (buffer pixels, rounded to whole pixels).
fn crop_frame((w, h, bgra): &BgraFrame, rect: Rectangle<f64, smithay::utils::Buffer>) -> BgraFrame {
    let x = (rect.loc.x.round().max(0.0) as u32).min(*w);
    let y = (rect.loc.y.round().max(0.0) as u32).min(*h);
    let cw = (rect.size.w.round().max(1.0) as u32).min(w - x);
    let ch = (rect.size.h.round().max(1.0) as u32).min(h - y);
    let mut out = Vec::with_capacity((cw * ch * 4) as usize);
    for row in y..y + ch {
        let start = ((row * w + x) * 4) as usize;
        out.extend_from_slice(&bgra[start..start + (cw * 4) as usize]);
    }
    (cw, ch, out)
}

/// Width and height of a `wl_shm` buffer.
fn shm_buffer_size(buffer: &WlBuffer) -> Option<(u32, u32)> {
    with_buffer_contents(buffer, |_, _, spec| {
        (spec.width.max(0) as u32, spec.height.max(0) as u32)
    })
    .ok()
}

/// Copy a `wl_shm` buffer into tightly packed BGRA rows.
fn read_shm_buffer(buffer: &WlBuffer) -> Option<(u32, u32, Vec<u8>)> {
    let started = std::time::Instant::now();
    with_buffer_contents(buffer, |ptr, len, spec| {
        let width = spec.width.max(0) as u32;
        let height = spec.height.max(0) as u32;
        let stride = spec.stride.max(0) as usize;
        let opaque = spec.format == wl_shm::Format::Xrgb8888;
        let mut bgra = vec![0u8; (width * height * 4) as usize];
        // SAFETY: see `shm_source`.
        let src = unsafe { std::slice::from_raw_parts(ptr, len) };
        for y in 0..(height as usize) {
            let row_start = spec.offset.max(0) as usize + y * stride;
            let row_bytes = (width as usize) * 4;
            let dst_start = y * row_bytes;
            if row_start + row_bytes <= src.len() {
                bgra[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&src[row_start..row_start + row_bytes]);
                if opaque {
                    for px in bgra[dst_start..dst_start + row_bytes]
                        .as_chunks_mut::<4>()
                        .0
                    {
                        px[3] = 0xFF;
                    }
                }
            }
        }
        debug!(
            width,
            height,
            read_us = started.elapsed().as_micros() as u64,
            "read shm buffer"
        );
        (width, height, bgra)
    })
    .ok()
}

impl BufferHandler for AppState {
    fn buffer_destroyed(&mut self, buffer: &WlBuffer) {
        if get_dmabuf(buffer).is_ok() {
            self.forget_destroyed_buffers();
        }
    }
}

impl ShmHandler for AppState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_crop_maps_viewport_source_to_buffer_pixels() {
        let size = (2226, 2459).into();
        // Chromium-style padded buffer at buffer scale 1 with a source crop.
        let src = Rectangle::new((0.0, 0.0).into(), (1826.0, 2036.0).into());
        let crop = buffer_crop(Some(src), size, 1, Transform::Normal).unwrap();
        assert_eq!(
            crop,
            Rectangle::new((0.0, 0.0).into(), (1826.0, 2036.0).into())
        );
        // Source coordinates are surface-local, so buffer scale 2 doubles them.
        let src = Rectangle::new((10.0, 20.0).into(), (500.0, 600.0).into());
        let crop = buffer_crop(Some(src), size, 2, Transform::Normal).unwrap();
        assert_eq!(
            crop,
            Rectangle::new((20.0, 40.0).into(), (1000.0, 1200.0).into())
        );
        // No source, or a source covering the whole buffer, needs no crop.
        assert_eq!(buffer_crop(None, size, 1, Transform::Normal), None);
        let whole = Rectangle::new((0.0, 0.0).into(), (2226.0, 2459.0).into());
        assert_eq!(buffer_crop(Some(whole), size, 1, Transform::Normal), None);
    }

    #[test]
    fn crop_frame_copies_selected_rows() {
        // 3x2 frame whose pixel bytes encode their index.
        let bgra: Vec<u8> = (0..6u8).flat_map(|i| [i; 4]).collect();
        let rect = Rectangle::new((1.0, 0.0).into(), (2.0, 2.0).into());
        let (w, h, out) = crop_frame(&(3, 2, bgra), rect);
        assert_eq!((w, h), (2, 2));
        let firsts: Vec<u8> = out.chunks(4).map(|p| p[0]).collect();
        assert_eq!(firsts, vec![1, 2, 4, 5]);
    }
}
