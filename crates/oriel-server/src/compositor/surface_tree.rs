//! Sizes and regions of a surface and its subsurfaces.

use oriel_proto::FrameRect;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::{Logical, Point, Rectangle};
use smithay::wayland::compositor::{
    with_states, with_surface_tree_downward, RectangleKind, RegionAttributes,
    SubsurfaceCachedState, SurfaceAttributes, TraversalAction,
};
use smithay::wayland::viewporter::ViewportCachedState;

use super::AppState;

impl AppState {
    /// The largest rectangle of a window that one of its surfaces declared opaque, empty if
    /// none. What is drawn over it keeps it opaque.
    pub(super) fn tree_opaque_rect(
        &self,
        tree_root: &WlSurface,
        log_w: u32,
        log_h: u32,
    ) -> FrameRect {
        let mut largest = FrameRect::NONE;
        with_surface_tree_downward(
            tree_root,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == tree_root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.surface_buffers.get(&surf.id()) {
                    let (sub_w, sub_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let mut attrs = states.cached_state.get::<SurfaceAttributes>();
                    let o = opaque_region_rect(
                        attrs.current().opaque_region.as_ref(),
                        sub_w,
                        sub_h,
                        (nx, ny),
                        (log_w, log_h),
                    );
                    if area(&o) > area(&largest) {
                        largest = o;
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        largest
    }

    /// Bounding box of the input regions of every mapped surface in the tree under
    /// `tree_root` (each surface's whole area when it set no input region), relative to the
    /// root and clipped to a `log_w` x `log_h` frame: [`FrameRect::NONE`] when no surface
    /// takes input. Subsurfaces have input regions of their own, so the root's alone would
    /// miss input on a subsurface reaching past it.
    pub(super) fn tree_input_bounds(
        &self,
        tree_root: &WlSurface,
        log_w: u32,
        log_h: u32,
    ) -> FrameRect {
        let mut bounds: Option<(i32, i32, i32, i32)> = None;
        with_surface_tree_downward(
            tree_root,
            (0, 0),
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == tree_root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.surface_buffers.get(&surf.id()) {
                    let (sub_w, sub_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let mut attrs = states.cached_state.get::<SurfaceAttributes>();
                    let b =
                        input_region_bounds(attrs.current().input_region.as_ref(), sub_w, sub_h);
                    if !b.is_empty() {
                        let (x0, y0) = (nx + b.x, ny + b.y);
                        let (x1, y1) = (x0 + b.width as i32, y0 + b.height as i32);
                        bounds = Some(match bounds {
                            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
                            None => (x0, y0, x1, y1),
                        });
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        let Some((x0, y0, x1, y1)) = bounds else {
            return FrameRect::NONE;
        };
        let (x0, y0) = (x0.max(0), y0.max(0));
        let (x1, y1) = (x1.min(log_w as i32), y1.min(log_h as i32));
        if x1 <= x0 || y1 <= y0 {
            return FrameRect::NONE;
        }
        FrameRect {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        }
    }

    pub(super) fn hit_test_tree(
        &self,
        tree_root: &WlSurface,
        base: (i32, i32),
        x: f64,
        y: f64,
    ) -> Option<(WlSurface, Point<f64, Logical>, Point<f64, Logical>)> {
        let ix = x as i32;
        let iy = y as i32;
        let mut hit = None;
        with_surface_tree_downward(
            tree_root,
            base,
            |surf, states, (ox, oy)| {
                let (nx, ny) = if surf == tree_root {
                    (*ox, *oy)
                } else {
                    let mut sub_state = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = sub_state.current().location;
                    (ox + loc.x, oy + loc.y)
                };
                if let Some((sw, sh, _)) = self.surface_buffers.get(&surf.id()) {
                    let (log_w, log_h) = surface_logical_size_from_states(states, *sw, *sh);
                    let lx = ix - nx;
                    let ly = iy - ny;
                    if lx >= 0 && lx < log_w as i32 && ly >= 0 && ly < log_h as i32 {
                        let mut attrs = states
                            .cached_state
                            .get::<smithay::wayland::compositor::SurfaceAttributes>();
                        let accepts = match attrs.current().input_region.as_ref() {
                            None => true,
                            Some(reg) => reg.contains((lx, ly)),
                        };
                        if accepts {
                            hit = Some((
                                surf.clone(),
                                Point::<f64, Logical>::from((nx as f64, ny as f64)),
                                Point::<f64, Logical>::from((x, y)),
                            ));
                        }
                    }
                }
                TraversalAction::DoChildren((nx, ny))
            },
            |_, _, _| {},
            |_, _, _| true,
        );
        hit
    }
}

/// The `xdg_surface` window geometry clamped to a `log_w` x `log_h` surface, or the whole
/// surface when the app set none.
pub(super) fn clamp_window_geometry(
    geo: Option<Rectangle<i32, Logical>>,
    log_w: u32,
    log_h: u32,
) -> FrameRect {
    // Clip each axis to the surface: a part outside it is cut off, not shifted inside.
    let clip = |start: i32, len: i32, max: u32| -> Option<(i32, u32)> {
        let max = max.min(i32::MAX as u32) as i32;
        let lo = start.clamp(0, max);
        let hi = start.saturating_add(len).clamp(0, max);
        (hi > lo).then(|| (lo, (hi - lo) as u32))
    };
    match geo {
        Some(g) if g.size.w > 0 && g.size.h > 0 => {
            match (
                clip(g.loc.x, g.size.w, log_w),
                clip(g.loc.y, g.size.h, log_h),
            ) {
                (Some((x, width)), Some((y, height))) => FrameRect {
                    x,
                    y,
                    width,
                    height,
                },
                // Entirely outside the surface: treat the whole surface as the window.
                _ => FrameRect::full(log_w, log_h),
            }
        }
        _ => FrameRect::full(log_w, log_h),
    }
}

/// Bounding box of the added rectangles of a surface's input region, clamped to a
/// `log_w` x `log_h` surface: the whole surface when the app set no input region, and a
/// zero-size rectangle (no input, as for a click-through surface) when it set an empty one.
fn input_region_bounds(region: Option<&RegionAttributes>, log_w: u32, log_h: u32) -> FrameRect {
    let Some(region) = region else {
        return FrameRect::full(log_w, log_h);
    };
    let mut bounds: Option<(i32, i32, i32, i32)> = None;
    for (kind, r) in &region.rects {
        if !matches!(kind, RectangleKind::Add) || r.size.w <= 0 || r.size.h <= 0 {
            continue;
        }
        let x0 = r.loc.x.max(0);
        let y0 = r.loc.y.max(0);
        let x1 = r.loc.x.saturating_add(r.size.w).min(log_w as i32);
        let y1 = r.loc.y.saturating_add(r.size.h).min(log_h as i32);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        bounds = Some(match bounds {
            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
            None => (x0, y0, x1, y1),
        });
    }
    match bounds {
        Some((x0, y0, x1, y1)) => FrameRect {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        },
        None => FrameRect::NONE,
    }
}

pub(super) fn area(r: &FrameRect) -> u64 {
    u64::from(r.width) * u64::from(r.height)
}

/// The largest added rectangle of a `w` x `h` surface's opaque region that nothing was
/// subtracted from later, placed at `at` and clamped to the surface and to `frame`. Empty when
/// the app declared none.
fn opaque_region_rect(
    region: Option<&RegionAttributes>,
    w: u32,
    h: u32,
    at: (i32, i32),
    frame: (u32, u32),
) -> FrameRect {
    let rects = region.map_or(&[][..], |r| &r.rects);
    let clamp = |v: i32, size: u32, at: i32, frame: u32| {
        (v.clamp(0, size as i32) + at).clamp(0, frame as i32)
    };
    let mut largest = FrameRect::NONE;
    for (i, (kind, r)) in rects.iter().enumerate() {
        let cut = rects[i + 1..]
            .iter()
            .any(|(k, later)| matches!(k, RectangleKind::Subtract) && later.overlaps(*r));
        if !matches!(kind, RectangleKind::Add) || cut {
            continue;
        }
        let x0 = clamp(r.loc.x, w, at.0, frame.0);
        let y0 = clamp(r.loc.y, h, at.1, frame.1);
        let x1 = clamp(r.loc.x.saturating_add(r.size.w), w, at.0, frame.0);
        let y1 = clamp(r.loc.y.saturating_add(r.size.h), h, at.1, frame.1);
        let rect = FrameRect {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0) as u32,
            height: (y1 - y0).max(0) as u32,
        };
        if area(&rect) > area(&largest) {
            largest = rect;
        }
    }
    largest
}

pub(super) fn surface_logical_size_from_states(
    states: &smithay::wayland::compositor::SurfaceData,
    buf_w: u32,
    buf_h: u32,
) -> (u32, u32) {
    let vp_size = {
        let mut vp = states.cached_state.get::<ViewportCachedState>();
        let cur = vp.current();
        if let Some(dst) = cur.dst {
            if dst.w > 0 && dst.h > 0 {
                Some((dst.w as u32, dst.h as u32))
            } else {
                None
            }
        } else if let Some(src) = cur.src {
            if src.size.w > 0.0 && src.size.h > 0.0 {
                Some((
                    src.size.w.round().max(1.0) as u32,
                    src.size.h.round().max(1.0) as u32,
                ))
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(size) = vp_size {
        return size;
    }
    let buf_scale = {
        let mut attrs = states
            .cached_state
            .get::<smithay::wayland::compositor::SurfaceAttributes>();
        attrs.current().buffer_scale.max(1) as u32
    };
    ((buf_w / buf_scale).max(1), (buf_h / buf_scale).max(1))
}

pub(super) fn surface_logical_size(surface: &WlSurface, buf_w: u32, buf_h: u32) -> (u32, u32) {
    with_states(surface, |states| {
        surface_logical_size_from_states(states, buf_w, buf_h)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    #[test]
    fn window_geometry_excludes_shadow_and_stays_inside_surface() {
        // libadwaita-style: 1000x700 window inside a 1060x760 surface with shadow.
        assert_eq!(
            clamp_window_geometry(Some(rect(30, 30, 1000, 700)), 1060, 760),
            FrameRect {
                x: 30,
                y: 30,
                width: 1000,
                height: 700
            }
        );
        // Geometry hanging past the surface is clipped to it.
        assert_eq!(
            clamp_window_geometry(Some(rect(-5, 10, 2000, 2000)), 800, 600),
            FrameRect {
                x: 0,
                y: 10,
                width: 800,
                height: 590
            }
        );
        // A negative offset is clipped, not shifted: only (0,0)-(50,100) is visible.
        assert_eq!(
            clamp_window_geometry(Some(rect(-50, 0, 100, 100)), 800, 600),
            FrameRect {
                x: 0,
                y: 0,
                width: 50,
                height: 100
            }
        );
        // No (or empty) geometry means the whole surface is the window.
        assert_eq!(
            clamp_window_geometry(None, 640, 480),
            FrameRect::full(640, 480)
        );
        assert_eq!(
            clamp_window_geometry(Some(rect(0, 0, 0, 10)), 640, 480),
            FrameRect::full(640, 480)
        );
    }

    #[test]
    fn the_largest_whole_rectangle_of_an_opaque_region_is_used() {
        let at = |region: &RegionAttributes, pos| {
            let o = opaque_region_rect(Some(region), 200, 100, pos, (200, 100));
            (o.x, o.y, o.width, o.height)
        };
        assert!(opaque_region_rect(None, 200, 100, (0, 0), (200, 100)).is_empty());
        // Rounded top corners: a strip between them and the rest below.
        let mut region = RegionAttributes {
            rects: vec![
                (RectangleKind::Add, rect(10, 0, 180, 10)),
                (RectangleKind::Add, rect(0, 10, 500, 500)),
            ],
        };
        assert_eq!(at(&region, (0, 0)), (0, 10, 200, 90));
        assert_eq!(at(&region, (50, 20)), (50, 30, 150, 70));
        assert_eq!(at(&region, (300, 0)), (0, 0, 0, 0));
        // A hole in the largest one leaves the strip.
        region
            .rects
            .push((RectangleKind::Subtract, rect(50, 50, 5, 5)));
        assert_eq!(at(&region, (0, 0)), (10, 0, 180, 10));
    }

    #[test]
    fn input_bounds_cover_added_rects_only() {
        assert_eq!(input_region_bounds(None, 100, 80), FrameRect::full(100, 80));
        let region = RegionAttributes {
            rects: vec![
                (RectangleKind::Add, rect(18, 18, 1024, 724)),
                (RectangleKind::Subtract, rect(0, 0, 40, 40)),
                (RectangleKind::Add, rect(1040, 18, 100, 10)),
            ],
        };
        assert_eq!(
            input_region_bounds(Some(&region), 1060, 760),
            FrameRect {
                x: 18,
                y: 18,
                width: 1042,
                height: 724
            }
        );
        // An empty region (or one that only subtracts) takes no input at all.
        let empty = RegionAttributes { rects: vec![] };
        assert_eq!(input_region_bounds(Some(&empty), 100, 80), FrameRect::NONE);
        let subtract_only = RegionAttributes {
            rects: vec![(RectangleKind::Subtract, rect(0, 0, 10, 10))],
        };
        assert_eq!(
            input_region_bounds(Some(&subtract_only), 100, 80),
            FrameRect::NONE
        );
    }
}
