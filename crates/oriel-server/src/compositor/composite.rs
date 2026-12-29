//! Puts the surfaces of a window together into the picture clients are sent.

use crate::downscale::BoxDownscaler;
use std::sync::Arc;

use oriel_proto::{FrameRect, WindowId};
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
use crate::downscale::scaled_size;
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

#[derive(Clone, PartialEq)]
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
        FramePixels::Cpu(Arc::new(buf))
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

        match (prev, damage) {
            (Some(FramePixels::Cpu(prev)), FrameDamage::Rects(rects)) if prev.len() == len => {
                buf.copy_from_slice(prev);
                self.downscale
                    .scaler
                    .downscale_rects(&src, src_size, &mut buf, out, rects);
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
        let root_id = root_surface.id();
        let Some((surf_w, surf_h, _)) = self.buffers.frames.get(&root_id) else {
            return;
        };
        let surf_w = *surf_w;
        let surf_h = *surf_h;
        let (root_log_w, root_log_h) = surface_logical_size(root_surface, surf_w, surf_h);
        let root_sx = surf_w as f64 / root_log_w as f64;
        let root_sy = surf_h as f64 / root_log_h as f64;

        let xdg_geo = with_states(root_surface, |states| {
            states
                .cached_state
                .get::<SurfaceCachedState>()
                .current()
                .geometry
        });
        // Stream the whole surface, drop shadow included, and tell the client where the
        // window sits inside it so its own compositor sees the same window geometry.
        let geometry = clamp_window_geometry(xdg_geo, root_log_w, root_log_h);
        let input_bounds = self.tree_input_bounds(root_surface, root_log_w, root_log_h);
        let opaque = self.tree_opaque_rect(root_surface, root_log_w, root_log_h);
        let (win_log_w, win_log_h) = (geometry.width, geometry.height);

        let mut sub_info = Vec::new();
        let mut has_subsurfaces = false;
        // Whether some subsurface renders at another scale than the root surface (Firefox:
        // an integer-scale root surface for the shadow, fractional-scale content on top).
        let mut mixed_scale = false;
        with_surface_tree_downward(
            root_surface,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == root_surface {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.buffers.frames.get(&surf.id()) {
                    let dst_x = (nx as f64 * root_sx).round() as i32;
                    let dst_y = (ny as f64 * root_sy).round() as i32;
                    if surf != root_surface {
                        has_subsurfaces = true;
                        let (log_w, log_h) = surface_logical_size_from_states(states, *sw, *sh);
                        let sub_sx = *sw as f64 / log_w as f64;
                        let sub_sy = *sh as f64 / log_h as f64;
                        if (sub_sx - root_sx).abs() > 0.01 || (sub_sy - root_sy).abs() > 0.01 {
                            mixed_scale = true;
                        }
                    }
                    sub_info.push((surf == root_surface, *sw, *sh, dst_x, dst_y));
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );

        // Surfaces at mixed scales are composited at the client's display scale, so each
        // is resampled at most once: the client shows the frame at that scale. Otherwise
        // the root's own scale needs no resampling at all.
        let (comp_sx, comp_sy) = if mixed_scale {
            let scale = self
                .windows
                .get(&window_id)
                .map(|w| w.scale_factor)
                .unwrap_or(self.screen.display_scale);
            (scale, scale)
        } else {
            (root_sx, root_sy)
        };
        let (win_phys_w, win_phys_h) = if mixed_scale {
            (
                ((root_log_w as f64 * comp_sx).round() as u32).max(1),
                ((root_log_h as f64 * comp_sy).round() as u32).max(1),
            )
        } else {
            (surf_w, surf_h)
        };

        // An app rendering above its window's display scale (an integer-scale app on a
        // fractional-scale display) is downscaled to that scale here: the client would scale
        // it down anyway, after it crossed the network.
        let downscale_to = if self.downscale.enabled && !mixed_scale {
            let display_scale = self
                .windows
                .get(&window_id)
                .map(|w| w.scale_factor)
                .unwrap_or(self.screen.display_scale);
            downscale_target(
                (root_log_w, root_log_h),
                (surf_w, surf_h),
                root_sx.min(root_sy),
                display_scale,
            )
        } else {
            None
        };
        let (frame_w, frame_h) = downscale_to.unwrap_or((win_phys_w, win_phys_h));

        let sig = CompositeSignature {
            surfaces: self.tree_buffer_signature(root_surface),
            scale_bits: match downscale_to {
                Some((w, h)) => (
                    (f64::from(w) / f64::from(root_log_w)).to_bits(),
                    (f64::from(h) / f64::from(root_log_h)).to_bits(),
                ),
                None => (comp_sx.to_bits(), comp_sy.to_bits()),
            },
            geometry,
            input_bounds,
            opaque,
        };
        let Some(tracked) = self.windows.get_mut(&window_id) else {
            return;
        };
        if tracked.last_composite_sig.as_ref() == Some(&sig) {
            return;
        }
        let prev_sig = tracked.last_composite_sig.replace(sig.clone());
        let announced = self.ledger.is_announced(window_id);

        // Each buffered surface, bottom to top, with its destination rectangle.
        let mut layers: Vec<(ObjectId, CompositeLayer)> = Vec::new();
        with_surface_tree_downward(
            root_surface,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == root_surface {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, spixels)) = self.buffers.frames.get(&surf.id()) {
                    let (sub_log_w, sub_log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let dst_x = (nx as f64 * comp_sx).round() as i32;
                    let dst_y = (ny as f64 * comp_sy).round() as i32;
                    let (dst_w, dst_h) = if surf == root_surface {
                        (win_phys_w, win_phys_h)
                    } else {
                        (
                            ((sub_log_w as f64 * comp_sx).round() as u32).max(1),
                            ((sub_log_h as f64 * comp_sy).round() as u32).max(1),
                        )
                    };
                    let dst =
                        Rectangle::new((dst_x, dst_y).into(), (dst_w as i32, dst_h as i32).into());
                    layers.push((surf.id(), (spixels.clone(), *sw, *sh, dst)));
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );

        // What changed since the last composite: the surfaces' own damage when they kept their
        // places, otherwise everything.
        let same_layout = prev_sig.as_ref().is_some_and(|prev| prev.same_layout(&sig));
        let mut damage = if same_layout {
            FrameDamage::empty()
        } else {
            FrameDamage::Full
        };
        for (id, (_, sw, sh, dst)) in &layers {
            let surface_damage = self.take_surface_damage(id);
            if same_layout {
                damage.merge(surface_damage.placed(*sw, *sh, *dst));
            }
        }
        if downscale_to.is_some() && damage != FrameDamage::Full {
            let out = DamageRect::from_size((frame_w as i32, frame_h as i32).into());
            damage = damage.placed(win_phys_w, win_phys_h, out);
        }

        // The client attached new buffers without damaging anything: nothing to send.
        let metadata_unchanged = prev_sig
            .as_ref()
            .is_some_and(|prev| prev.same_metadata(&sig));
        if damage.is_empty() && announced && metadata_unchanged {
            if !has_subsurfaces && downscale_to.is_none() {
                // Drop the old buffer for the identical new one, so it can be reused.
                let pixels = self.buffers.frames[&root_id].2.clone();
                self.ledger.replace_pixels(window_id, pixels);
            }
            return;
        }

        let composite: FramePixels = if !has_subsurfaces {
            // Zero-copy fast path for single-surface windows (both VRAM Dmabuf and SHM).
            self.buffers.frames[&root_id].2.clone()
        } else {
            let layers: Vec<CompositeLayer> = layers.into_iter().map(|(_, layer)| layer).collect();
            let started = std::time::Instant::now();
            let count = layers.len();
            let out = self.composite_layers(win_phys_w, win_phys_h, &layers);
            debug!(
                layers = count,
                composite_us = started.elapsed().as_micros() as u64,
                "composited window"
            );
            out
        };
        let in_vram = matches!(composite, FramePixels::Gpu(_));
        let composite = match downscale_to {
            Some(out) => {
                let prev = self
                    .ledger
                    .frame(window_id)
                    .filter(|f| (f.width, f.height) == out)
                    .map(|f| f.pixels.clone());
                self.downscale_frame(
                    &composite,
                    (win_phys_w, win_phys_h),
                    out,
                    prev.as_ref(),
                    &damage,
                )
            }
            None => composite,
        };

        let Some(tracked) = self.windows.get_mut(&window_id) else {
            return;
        };
        if tracked.downscaled_to != downscale_to {
            debug!(
                window_id,
                rendered = ?(win_phys_w, win_phys_h),
                streamed = ?(frame_w, frame_h),
                logical = ?(root_log_w, root_log_h),
                display_scale = tracked.scale_factor,
                in_vram,
                "window frame downscaling changed"
            );
            tracked.downscaled_to = downscale_to;
        }
        if sub_info != tracked.last_sub_info {
            debug!(
                window_id,
                win_phys_w,
                win_phys_h,
                win_log_w,
                win_log_h,
                ?geometry,
                ?sub_info,
                "window surface tree changed"
            );
            tracked.last_sub_info = sub_info;
        }

        let new_frame = CachedFrame {
            width: frame_w,
            height: frame_h,
            logical_width: root_log_w,
            logical_height: root_log_h,
            geometry,
            input_bounds,
            opaque,
            pixels: composite,
        };

        let announcing = !announced;
        if announcing {
            let (title, app_id) = toplevel_names(root_surface);
            self.ledger.set_names(window_id, title, app_id);
        }
        let events = self.ledger.commit(window_id, new_frame, damage);
        self.tell(events);
        if announcing && self.ledger.is_announced(window_id) {
            // Its own relationship, and those of the dialogs that waited for it.
            self.resync_dialogs();
        }
    }

    pub(super) fn recomposite_popup(&mut self, window_id: WindowId) {
        let Some(popup) = self.popup_windows.get(&window_id) else {
            return;
        };
        let root_surface = popup.surface.wl_surface().clone();
        let root_id = root_surface.id();
        let Some((surf_w, surf_h, _)) = self.buffers.frames.get(&root_id) else {
            return;
        };
        let surf_w = *surf_w;
        let surf_h = *surf_h;
        let (root_log_w, root_log_h) = surface_logical_size(&root_surface, surf_w, surf_h);
        let root_sx = surf_w as f64 / root_log_w as f64;
        let root_sy = surf_h as f64 / root_log_h as f64;

        let acked_geo = with_states(&root_surface, |states| {
            states
                .data_map
                .get::<XdgPopupSurfaceData>()
                .and_then(|d| d.lock().ok())
                .and_then(|attr| attr.last_acked.as_ref().map(|c| c.state.geometry))
        });

        let xdg_geo = with_states(&root_surface, |states| {
            states
                .cached_state
                .get::<SurfaceCachedState>()
                .current()
                .geometry
        });
        // Like toplevels, stream the whole popup surface (popovers draw their own shadow)
        // along with where the popup's window rectangle sits inside it.
        let geometry = clamp_window_geometry(xdg_geo, root_log_w, root_log_h);
        let input_bounds = self.tree_input_bounds(&root_surface, root_log_w, root_log_h);
        let opaque = self.tree_opaque_rect(&root_surface, root_log_w, root_log_h);
        let (pop_phys_w, pop_phys_h) = (surf_w, surf_h);
        // Downscaled like its toplevel (see `recomposite_window`).
        let downscale_to = if self.downscale.enabled {
            downscale_target(
                (root_log_w, root_log_h),
                (surf_w, surf_h),
                root_sx.min(root_sy),
                self.window_scale_for_surface(&root_surface),
            )
        } else {
            None
        };
        let (frame_w, frame_h) = downscale_to.unwrap_or((pop_phys_w, pop_phys_h));

        let sig = CompositeSignature {
            surfaces: self.tree_buffer_signature(&root_surface),
            scale_bits: match downscale_to {
                Some((w, h)) => (
                    (f64::from(w) / f64::from(root_log_w)).to_bits(),
                    (f64::from(h) / f64::from(root_log_h)).to_bits(),
                ),
                None => (root_sx.to_bits(), root_sy.to_bits()),
            },
            geometry,
            input_bounds,
            opaque,
        };
        if let Some(popup) = self.popup_windows.get_mut(&window_id) {
            if let Some(g) = acked_geo {
                if g.size.w > 0 && g.size.h > 0 {
                    self.ledger
                        .set_popup_position(window_id, (g.loc.x, g.loc.y));
                }
            }
            if popup.last_composite_sig.as_ref() == Some(&sig) {
                return;
            }
            popup.last_composite_sig = Some(sig);
        }

        let mut bgra = vec![0u8; (pop_phys_w * pop_phys_h * 4) as usize];
        with_surface_tree_downward(
            &root_surface,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == &root_surface {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, spixels)) = self.buffers.frames.get(&surf.id()) {
                    let sbgra = spixels.to_cpu_bgra();
                    let (sub_log_w, sub_log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let dst_x = (nx as f64 * root_sx).round() as i32;
                    let dst_y = (ny as f64 * root_sy).round() as i32;
                    let (dst_w, dst_h) = if surf == &root_surface {
                        (*sw, *sh)
                    } else {
                        (
                            ((sub_log_w as f64 * root_sx).round() as u32).max(1),
                            ((sub_log_h as f64 * root_sy).round() as u32).max(1),
                        )
                    };
                    if dst_w == *sw && dst_h == *sh {
                        blit_rgba_over(
                            &mut bgra, pop_phys_w, pop_phys_h, &sbgra, *sw, *sh, dst_x, dst_y,
                        );
                    } else {
                        blit_rgba_over_scaled(
                            &mut bgra, pop_phys_w, pop_phys_h, &sbgra, *sw, *sh, dst_x, dst_y,
                            dst_w, dst_h,
                        );
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );

        if let Some(out) = downscale_to {
            let mut scaled = vec![0u8; (out.0 * out.1 * 4) as usize];
            self.downscale
                .scaler
                .downscale(&bgra, (pop_phys_w, pop_phys_h), &mut scaled, out);
            bgra = scaled;
        }

        let new_frame = CachedFrame {
            width: frame_w,
            height: frame_h,
            logical_width: root_log_w,
            logical_height: root_log_h,
            geometry,
            input_bounds,
            opaque,
            pixels: FramePixels::Cpu(Arc::new(bgra)),
        };
        let events = self.ledger.commit_popup(window_id, new_frame);
        self.tell(events);
    }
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
