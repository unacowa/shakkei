//! Puts the surfaces of a window together into the picture clients are sent.

use std::sync::Arc;

use shakkei_codec::downscale::{scaled_size, BoxDownscaler};
use shakkei_proto::{FrameRect, WindowId};
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::Rectangle;
use smithay::wayland::compositor::{
    with_states, with_surface_tree_downward, SubsurfaceCachedState, TraversalAction,
};
use smithay::wayland::shell::xdg::{SurfaceCachedState, XdgPopupSurfaceData};
use tracing::{debug, info, warn};

use crate::damage::{DamageRect, FrameDamage};
use crate::gpu::{CompositeLayer, FramePixels};
use crate::windows::{self};

use super::blit::{blit_rgba_over, blit_rgba_over_scaled};
use super::surface_tree::{
    clamp_window_geometry, surface_logical_size, surface_logical_size_from_states,
};
use super::xdg::toplevel_names;
use super::AppState;

/// Frames made smaller for a client whose screen shows them so.
pub(super) struct Downscale {
    /// See `CompositorCommand::SetServerDownscale`.
    enabled: bool,
    scaler: BoxDownscaler,
    /// Recent downscaled frames, reused once nothing else holds them.
    pool: Vec<Arc<Vec<u8>>>,
}

impl Default for Downscale {
    fn default() -> Self {
        Self {
            enabled: true,
            scaler: BoxDownscaler::default(),
            pool: Vec::new(),
        }
    }
}

/// Everything a composite of a surface tree depends on, cheap to compute without touching pixels.
/// Clients such as Firefox commit at vsync rate without attaching new buffers (to drive frame
/// callbacks), so comparing this first avoids GPU readbacks and full-window blends per commit.
#[derive(Clone, PartialEq)]
pub(super) struct CompositeSignature {
    /// Per surface with a buffer, in paint order.
    surfaces: Vec<SurfaceSignature>,
    scale_bits: (u64, u64),
    geometry: FrameRect,
    input_bounds: FrameRect,
    opaque: FrameRect,
}

impl CompositeSignature {
    /// Whether both composites place the same surfaces at the same sizes and positions, so only
    /// the damage of the surfaces themselves differs between them.
    fn same_layout(&self, other: &Self) -> bool {
        self.scale_bits == other.scale_bits
            && self.surfaces.len() == other.surfaces.len()
            && self
                .surfaces
                .iter()
                .zip(&other.surfaces)
                .all(|(a, b)| a.same_placement(b))
    }

    /// Whether the window-level metadata sent along with a frame is unchanged.
    fn same_metadata(&self, other: &Self) -> bool {
        self.geometry == other.geometry
            && self.input_bounds == other.input_bounds
            && self.opaque == other.opaque
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SurfaceSignature {
    id: ObjectId,
    /// Buffer generation.
    gen: u64,
    buffer_size: (u32, u32),
    logical_size: (u32, u32),
    /// Position in the tree (logical).
    pos: (i32, i32),
}

impl SurfaceSignature {
    fn same_placement(&self, other: &Self) -> bool {
        self.id == other.id
            && self.buffer_size == other.buffer_size
            && self.logical_size == other.logical_size
            && self.pos == other.pos
    }
}

pub(super) type CachedFrame = windows::Frame<FramePixels>;

/// The picture to make of a surface tree.
struct Layout {
    /// The size of the root surface, which the picture covers.
    logical_size: (u32, u32),
    /// The size the surfaces are put together in, and its scale.
    composite_size: (u32, u32),
    scale: (f64, f64),
    /// The smaller size the result is sent in, if any.
    downscale_to: Option<(u32, u32)>,
    signature: CompositeSignature,
}

impl Layout {
    fn has_subsurfaces(&self) -> bool {
        self.signature.surfaces.len() > 1
    }

    fn frame(&self, pixels: FramePixels) -> CachedFrame {
        let (width, height) = self.downscale_to.unwrap_or(self.composite_size);
        CachedFrame {
            width,
            height,
            logical_width: self.logical_size.0,
            logical_height: self.logical_size.1,
            geometry: self.signature.geometry,
            input_bounds: self.signature.input_bounds,
            opaque: self.signature.opaque,
            pixels,
        }
    }
}

impl AppState {
    pub(super) fn set_server_downscale(&mut self, enabled: bool) {
        if self.downscale.enabled != enabled {
            info!(enabled, "server-side HiDPI frame downscaling changed");
            self.downscale.enabled = enabled;
            self.recomposite_all();
        }
    }

    /// The buffered surfaces of the tree under `root` as `CompositeSignature::surfaces`.
    fn tree_buffer_signature(&self, root: &WlSurface) -> Vec<SurfaceSignature> {
        let mut out = Vec::new();
        with_surface_tree_downward(
            root,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                let id = surf.id();
                if let Some((sw, sh, _)) = self.buffers.frames.get(&id) {
                    let (log_w, log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let gen = self.buffers.gens.get(&id).copied().unwrap_or(0);
                    out.push(SurfaceSignature {
                        id,
                        gen,
                        buffer_size: (*sw, *sh),
                        logical_size: (log_w, log_h),
                        pos: (nx, ny),
                    });
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        out
    }

    /// Composite surface frames, bottom to top, onto a transparent `width`x`height` frame:
    /// on the GPU when any frame is in VRAM, otherwise on the CPU.
    fn composite_layers(
        &mut self,
        width: u32,
        height: u32,
        layers: &[CompositeLayer],
    ) -> FramePixels {
        // A tree of only CPU frames is blended where it already is.
        let any_in_vram = layers
            .iter()
            .any(|(pixels, ..)| matches!(pixels, FramePixels::Gpu(_)));
        if let Some(gpu) = self.gpu.importer.as_mut().filter(|_| any_in_vram) {
            if let Some(handle) = gpu.composite(width, height, layers) {
                self.ensure_gpu_trim_timer();
                return FramePixels::Gpu(handle);
            }
        }

        FramePixels::Cpu(Arc::new(blend_layers(width, height, layers)))
    }

    /// How the tree under `root`, a window or popup shown at `display_scale`, is to be drawn;
    /// `None` before the root has a picture.
    fn layout(&self, root: &WlSurface, display_scale: f64, kind: TreeKind) -> Option<Layout> {
        let root_id = root.id();
        let &(root_w, root_h, _) = self.buffers.frames.get(&root_id)?;
        let (log_w, log_h) = surface_logical_size(root, root_w, root_h);
        let root_scale = scale_of((root_w, root_h), (log_w, log_h));

        let xdg_geo = with_states(root, |states| {
            states
                .cached_state
                .get::<SurfaceCachedState>()
                .current()
                .geometry
        });
        let surfaces = self.tree_buffer_signature(root);
        // Whether some subsurface renders at another scale than the root surface (Firefox:
        // an integer-scale root surface for the shadow, fractional-scale content on top).
        let mixed_scale = kind == TreeKind::Window
            && surfaces.iter().any(|surface| {
                let scale = scale_of(surface.buffer_size, surface.logical_size);
                surface.id != root_id
                    && ((scale.0 - root_scale.0).abs() > 0.01
                        || (scale.1 - root_scale.1).abs() > 0.01)
            });
        // Surfaces at mixed scales are composited at the client's display scale, so each
        // is resampled at most once: the client shows the frame at that scale. Otherwise
        // the root's own scale needs no resampling at all.
        let (scale, composite_size) = if mixed_scale {
            let scale = (display_scale, display_scale);
            (scale, size_at((log_w, log_h), scale))
        } else {
            (root_scale, (root_w, root_h))
        };
        // An app rendering above its window's display scale (an integer-scale app on a
        // fractional-scale display) is downscaled to that scale here: the client would scale
        // it down anyway, after it crossed the network.
        let downscale_to = (self.downscale.enabled && !mixed_scale)
            .then(|| {
                downscale_target(
                    (log_w, log_h),
                    (root_w, root_h),
                    root_scale.0.min(root_scale.1),
                    display_scale,
                )
            })
            .flatten();
        let sent_scale = downscale_to.map_or(scale, |size| scale_of(size, (log_w, log_h)));
        let signature = CompositeSignature {
            surfaces,
            scale_bits: (sent_scale.0.to_bits(), sent_scale.1.to_bits()),
            // The whole surface is streamed, drop shadow included, and the client is told
            // where the window sits inside it, so its own compositor sees the same geometry.
            geometry: clamp_window_geometry(xdg_geo, log_w, log_h),
            input_bounds: self.tree_input_bounds(root, log_w, log_h),
            opaque: self.tree_opaque_rect(root, log_w, log_h),
        };
        Some(Layout {
            logical_size: (log_w, log_h),
            composite_size,
            scale,
            downscale_to,
            signature,
        })
    }

    /// The surfaces of `layout`, bottom to top, each with its place in the composite.
    fn layers(&self, root: &WlSurface, layout: &Layout) -> Vec<(ObjectId, CompositeLayer)> {
        let root_id = root.id();
        let (scale_x, scale_y) = layout.scale;
        let layer = |surface: &SurfaceSignature| {
            let &(width, height, ref pixels) = self.buffers.frames.get(&surface.id)?;
            let x = (f64::from(surface.pos.0) * scale_x).round() as i32;
            let y = (f64::from(surface.pos.1) * scale_y).round() as i32;
            let (dst_w, dst_h) = if surface.id == root_id {
                layout.composite_size
            } else {
                size_at(surface.logical_size, layout.scale)
            };
            let dst = Rectangle::new((x, y).into(), (dst_w as i32, dst_h as i32).into());
            Some((surface.id.clone(), (pixels.clone(), width, height, dst)))
        };
        let surfaces = layout.signature.surfaces.iter();
        surfaces.filter_map(layer).collect()
    }

    /// Recomposite every Wayland window and popup, e.g. after a setting that changes how
    /// frames are built.
    fn recomposite_all(&mut self) {
        let windows: Vec<(WindowId, WlSurface)> = self
            .windows
            .iter()
            .filter_map(|(id, t)| Some((*id, t.window.toplevel()?.wl_surface().clone())))
            .collect();
        for (window_id, root_surface) in windows {
            self.recomposite_window(window_id, &root_surface);
        }
        let popups: Vec<WindowId> = self.popup_windows.keys().copied().collect();
        for window_id in popups {
            self.recomposite_popup(window_id);
        }
    }

    /// Box-downscale a `src_size` frame to `out` pixels, on the GPU if the frame is in VRAM.
    /// `prev` is the previous frame at `out` size and `damage` (in `out` pixels) what changed
    /// since it; on the CPU only that is filtered again.
    fn downscale_frame(
        &mut self,
        frame: &FramePixels,
        src_size: (u32, u32),
        out: (u32, u32),
        prev: Option<&FramePixels>,
        damage: &FrameDamage,
    ) -> FramePixels {
        if let (FramePixels::Gpu(handle), Some(gpu)) = (frame, self.gpu.importer.as_mut()) {
            if let Some(scaled) = gpu.downscale(handle, out.0, out.1) {
                return FramePixels::Gpu(scaled);
            }
            debug!(
                ?src_size,
                ?out,
                "GPU downscale unavailable; downscaling on the CPU"
            );
        }
        let src = frame.to_cpu_bgra();
        let len = (out.0 * out.1 * 4) as usize;
        if src.len() < (src_size.0 * src_size.1 * 4) as usize {
            warn!(?src_size, bytes = src.len(), "frame too short to downscale");
            return FramePixels::Cpu(Arc::new(vec![0u8; len]));
        }

        // Reuse a pooled buffer nothing else holds any more.
        let free = self
            .downscale
            .pool
            .iter()
            .position(|b| Arc::strong_count(b) == 1 && b.len() == len);
        let mut buf = free
            .and_then(|i| Arc::try_unwrap(self.downscale.pool.swap_remove(i)).ok())
            .unwrap_or_else(|| vec![0u8; len]);

        match (prev, damage.clipped_rects(out.0, out.1)) {
            (Some(FramePixels::Cpu(prev)), Some(rects)) if prev.len() == len => {
                buf.copy_from_slice(prev);
                self.downscale
                    .scaler
                    .downscale_rects(&src, src_size, &mut buf, out, &rects);
            }
            _ => self
                .downscale
                .scaler
                .downscale(&src, src_size, &mut buf, out),
        }

        let buf = Arc::new(buf);
        self.downscale.pool.push(Arc::clone(&buf));
        if self.downscale.pool.len() > DOWNSCALE_POOL_SIZE {
            self.downscale.pool.remove(0);
        }
        FramePixels::Cpu(buf)
    }

    pub(super) fn recomposite_window(&mut self, window_id: WindowId, root_surface: &WlSurface) {
        let display_scale = self
            .windows
            .get(&window_id)
            .map_or(self.screen.display_scale, |w| w.scale_factor);
        let Some(layout) = self.layout(root_surface, display_scale, TreeKind::Window) else {
            return;
        };
        let Some(tracked) = self.windows.get_mut(&window_id) else {
            return;
        };
        let sig = &layout.signature;
        if tracked.last_composite_sig.as_ref() == Some(sig) {
            return;
        }
        let prev_sig = tracked.last_composite_sig.replace(sig.clone());
        let same_layout = prev_sig.as_ref().is_some_and(|prev| prev.same_layout(sig));
        let same_metadata = prev_sig
            .as_ref()
            .is_some_and(|prev| prev.same_metadata(sig));
        let announced = self.ledger.is_announced(window_id);
        if !same_layout {
            debug!(
                window_id,
                size = ?layout.composite_size,
                geometry = ?sig.geometry,
                surfaces = ?sig.surfaces,
                "window surface tree changed"
            );
        }

        let layers = self.layers(root_surface, &layout);
        let damage = self.take_layers_damage(&layers, &layout, same_layout);
        // The client attached new buffers without damaging anything: nothing to send.
        if damage.is_empty() && announced && same_metadata {
            if !layout.has_subsurfaces() && layout.downscale_to.is_none() {
                // Drop the old buffer for the identical new one, so it can be reused.
                let pixels = self.buffers.frames[&root_surface.id()].2.clone();
                self.ledger.replace_pixels(window_id, pixels);
            }
            return;
        }

        let composite = self.draw_window(window_id, root_surface, &layout, layers, &damage);
        if let Some(tracked) = self.windows.get_mut(&window_id) {
            if tracked.downscaled_to != layout.downscale_to {
                debug!(
                    window_id,
                    rendered = ?layout.composite_size,
                    streamed = ?layout.downscale_to.unwrap_or(layout.composite_size),
                    logical = ?layout.logical_size,
                    display_scale,
                    "window frame downscaling changed"
                );
                tracked.downscaled_to = layout.downscale_to;
            }
        }

        if !announced {
            let (title, app_id) = toplevel_names(root_surface);
            self.ledger.set_names(window_id, title, app_id);
        }
        let frame = layout.frame(composite);
        let is_new = self.is_changed_in(window_id, &frame, &damage);
        let events = self.ledger.commit(window_id, frame, damage, is_new);
        self.tell(events);
        if !announced && self.ledger.is_announced(window_id) {
            // Its own relationship, and those of the dialogs that waited for it.
            self.resync_dialogs();
        }
    }

    /// Whether `frame` differs from the last one of the window inside `damage`.
    pub(super) fn is_changed_in(
        &self,
        window_id: WindowId,
        frame: &CachedFrame,
        damage: &FrameDamage,
    ) -> bool {
        let size = (frame.width, frame.height);
        self.ledger
            .frame(window_id)
            .is_some_and(|last| frame.pixels.differs_in(&last.pixels, size, damage))
    }

    /// What changed of the picture of `layout` since the last one: the surfaces' own damage
    /// when they kept their places, otherwise everything.
    fn take_layers_damage(
        &mut self,
        layers: &[(ObjectId, CompositeLayer)],
        layout: &Layout,
        same_layout: bool,
    ) -> FrameDamage {
        let mut damage = if same_layout {
            FrameDamage::empty()
        } else {
            FrameDamage::Full
        };
        for (id, (_, width, height, dst)) in layers {
            let surface_damage = self.take_surface_damage(id);
            if same_layout {
                damage.merge(surface_damage.placed(*width, *height, *dst));
            }
        }
        match layout.downscale_to {
            Some((width, height)) if damage != FrameDamage::Full => {
                let out = DamageRect::from_size((width as i32, height as i32).into());
                let (from_w, from_h) = layout.composite_size;
                damage.placed(from_w, from_h, out)
            }
            _ => damage,
        }
    }

    /// The pixels of window `window_id`, of which `damage` changed.
    fn draw_window(
        &mut self,
        window_id: WindowId,
        root_surface: &WlSurface,
        layout: &Layout,
        layers: Vec<(ObjectId, CompositeLayer)>,
        damage: &FrameDamage,
    ) -> FramePixels {
        let (width, height) = layout.composite_size;
        let composite = if layout.has_subsurfaces() {
            let layers: Vec<CompositeLayer> = layers.into_iter().map(|(_, layer)| layer).collect();
            let started = std::time::Instant::now();
            let composite = self.composite_layers(width, height, &layers);
            debug!(
                layers = layers.len(),
                composite_us = started.elapsed().as_micros() as u64,
                in_vram = matches!(composite, FramePixels::Gpu(_)),
                "composited window"
            );
            composite
        } else {
            // Zero-copy fast path for single-surface windows (both VRAM Dmabuf and SHM).
            self.buffers.frames[&root_surface.id()].2.clone()
        };
        let Some(out) = layout.downscale_to else {
            return composite;
        };
        let prev = self
            .ledger
            .frame(window_id)
            .filter(|f| (f.width, f.height) == out)
            .map(|f| f.pixels.clone());
        self.downscale_frame(&composite, (width, height), out, prev.as_ref(), damage)
    }

    pub(super) fn recomposite_popup(&mut self, window_id: WindowId) {
        let Some(popup) = self.popup_windows.get(&window_id) else {
            return;
        };
        let root_surface = popup.surface.wl_surface().clone();
        let display_scale = self.window_scale_for_surface(&root_surface);
        let Some(layout) = self.layout(&root_surface, display_scale, TreeKind::Popup) else {
            return;
        };
        let acked_geo = with_states(&root_surface, |states| {
            states
                .data_map
                .get::<XdgPopupSurfaceData>()
                .and_then(|d| d.lock().ok())
                .and_then(|attr| attr.last_acked.as_ref().map(|c| c.state.geometry))
        });
        if let Some(g) = acked_geo.filter(|g| g.size.w > 0 && g.size.h > 0) {
            self.ledger
                .set_popup_position(window_id, (g.loc.x, g.loc.y));
        }
        if let Some(popup) = self.popup_windows.get_mut(&window_id) {
            if popup.last_composite_sig.as_ref() == Some(&layout.signature) {
                return;
            }
            popup.last_composite_sig = Some(layout.signature.clone());
        }

        // On the CPU, which is quick enough for something this small.
        let layers = self.layers(&root_surface, &layout).into_iter();
        let layers: Vec<CompositeLayer> = layers.map(|(_, layer)| layer).collect();
        let (width, height) = layout.composite_size;
        let mut bgra = blend_layers(width, height, &layers);
        if let Some(out) = layout.downscale_to {
            let mut scaled = vec![0u8; (out.0 * out.1 * 4) as usize];
            self.downscale
                .scaler
                .downscale(&bgra, (width, height), &mut scaled, out);
            bgra = scaled;
        }
        let frame = layout.frame(FramePixels::Cpu(Arc::new(bgra)));
        let events = self.ledger.commit_popup(window_id, frame);
        self.tell(events);
    }
}

/// Put `layers`, bottom to top, onto a transparent `width`x`height` frame.
fn blend_layers(width: u32, height: u32, layers: &[CompositeLayer]) -> Vec<u8> {
    let mut buf = vec![0u8; (width * height * 4) as usize];
    for (pixels, sw, sh, dst) in layers {
        let srgba = pixels.to_cpu_bgra();
        let (dst_w, dst_h) = (dst.size.w as u32, dst.size.h as u32);
        if dst_w == *sw && dst_h == *sh {
            blit_rgba_over(
                &mut buf, width, height, &srgba, *sw, *sh, dst.loc.x, dst.loc.y,
            );
        } else {
            blit_rgba_over_scaled(
                &mut buf, width, height, &srgba, *sw, *sh, dst.loc.x, dst.loc.y, dst_w, dst_h,
            );
        }
    }
    buf
}

fn scale_of((width, height): (u32, u32), logical: (u32, u32)) -> (f64, f64) {
    (
        f64::from(width) / f64::from(logical.0),
        f64::from(height) / f64::from(logical.1),
    )
}

fn size_at((width, height): (u32, u32), scale: (f64, f64)) -> (u32, u32) {
    (
        ((f64::from(width) * scale.0).round() as u32).max(1),
        ((f64::from(height) * scale.1).round() as u32).max(1),
    )
}

/// Only windows are drawn at the display scale when their surfaces' scales differ.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TreeKind {
    Window,
    Popup,
}

/// Downscaled frames kept for reuse (see `AppState::downscale_frame`).
const DOWNSCALE_POOL_SIZE: usize = 4;

/// How far above its display scale a frame must be rendered before it is downscaled; absorbs
/// the rounding of fractional-scale buffer sizes.
const DOWNSCALE_TOLERANCE: f64 = 0.05;

/// The size to downscale a `phys` frame of a `logical` surface rendered at `frame_scale` to,
/// for a window shown at `display_scale`; `None` if it isn't rendered above that scale.
fn downscale_target(
    (log_w, log_h): (u32, u32),
    (phys_w, phys_h): (u32, u32),
    frame_scale: f64,
    display_scale: f64,
) -> Option<(u32, u32)> {
    if log_w == 0 || log_h == 0 || frame_scale <= display_scale + DOWNSCALE_TOLERANCE {
        return None;
    }
    let (w, h) = scaled_size(log_w, log_h, display_scale);
    (w < phys_w && h < phys_h).then_some((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscale_target_only_for_frames_above_the_display_scale() {
        // Integer-scale app on a 120% display: 2x frame streamed at 1.2x.
        assert_eq!(
            downscale_target((800, 600), (1600, 1200), 2.0, 1.2),
            Some((960, 720))
        );
        // Fractional-scale app already at 1.2x (with buffer-size rounding).
        assert_eq!(downscale_target((801, 601), (961, 721), 1.1998, 1.2), None);
        // At or below the display scale.
        assert_eq!(downscale_target((800, 600), (1600, 1200), 2.0, 2.0), None);
        assert_eq!(downscale_target((800, 600), (800, 600), 1.0, 1.5), None);
        // Within the tolerance.
        assert_eq!(downscale_target((800, 600), (1000, 750), 1.25, 1.22), None);
        // 150%: 2x -> 1.5x.
        assert_eq!(
            downscale_target((101, 51), (202, 102), 2.0, 1.5),
            Some((152, 77))
        );
        assert_eq!(downscale_target((0, 10), (0, 20), 2.0, 1.2), None);
    }
}
