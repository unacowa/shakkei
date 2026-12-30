//! Apps that lock the pointer in place or confine it. The user's own desktop does that, asked by
//! the client; an app hears that it worked only once that is so. As in KWin and Mutter, only
//! the app under the pointer can have it, and loses it with the pointer.

use shakkei_proto::pointer::{ConstraintKind, PointerConstraint, RelativeMotion, MAX_REGION_RECTS};
use shakkei_proto::{FrameRect, WindowId};
use smithay::backend::input::InputTime;
use smithay::input::pointer::{PointerHandle, RelativeMotionEvent};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::{IsAlive, Logical, Point, Rectangle, Size};
use smithay::wayland::compositor::{
    get_parent, with_states, CompositorHandler, RectangleKind, RegionAttributes,
    SubsurfaceCachedState,
};
use smithay::wayland::pointer_constraints::{
    with_pointer_constraint, ConstraintRemove, PointerConstraint as AppConstraint,
    PointerConstraintsHandler,
};
use smithay::wayland::seat::WaylandFocus;

use super::events::CompositorEvent;
use super::surface_tree::surface_logical_size;
use super::AppState;

/// What the client is asked to do with the pointer.
#[derive(Default)]
pub(super) struct Constraint {
    /// As clients were last told, with the surface it is on.
    told: Option<(WlSurface, PointerConstraint)>,
    /// That of `told`, if there is one.
    last_id: u32,
}

impl Constraint {
    pub(super) fn event(&self) -> CompositorEvent {
        CompositorEvent::PointerConstraint {
            constraint: self.told.as_ref().map(|(_, told)| told.clone()),
            warp: None,
        }
    }

    fn surface(&self) -> Option<&WlSurface> {
        self.told.as_ref().map(|(surface, _)| surface)
    }
}

impl AppState {
    /// The pointer, or what the app under it wants, may have changed.
    pub(super) fn update_pointer_constraint(&mut self) {
        let mut wanted = self.wanted_constraint();
        if wanted == self.constraint.told {
            return;
        }
        let same = match (&self.constraint.told, &wanted) {
            (Some((surface, told)), Some((wanted_surface, wanted))) => {
                surface == wanted_surface
                    && told.kind == wanted.kind
                    && told.window_id == wanted.window_id
            }
            _ => false,
        };
        if !same {
            self.end_pointer_constraint();
            self.constraint.last_id = self.constraint.last_id.wrapping_add(1);
            if let Some((_, wanted)) = &mut wanted {
                wanted.id = self.constraint.last_id;
            }
        }
        self.constraint.told = wanted;
        let _ = self.event_tx.send(self.constraint.event());
    }

    /// `surface` shows something else, or is gone.
    pub(super) fn constrained_surface_changed(&mut self, surface: &WlSurface) {
        if self.constraint.surface() == Some(surface) {
            self.update_pointer_constraint();
        }
    }

    /// The constraint of the surface under the pointer, with the last id.
    fn wanted_constraint(&self) -> Option<(WlSurface, PointerConstraint)> {
        let pointer = self.seat.get_pointer()?;
        let surface = pointer.current_focus()?.wl_surface()?.into_owned();
        if !surface.alive() {
            return None;
        }
        let (kind, region) = with_pointer_constraint(&surface, &pointer, |constraint| {
            let constraint = constraint?;
            let kind = match &*constraint {
                AppConstraint::Locked(_) => ConstraintKind::Lock,
                AppConstraint::Confined(_) => ConstraintKind::Confine,
            };
            Some((kind, constraint.region().cloned()))
        })?;
        let (window_id, offset, size) = self.place_in_window(&surface)?;
        let whole_window = region.is_none() && get_parent(&surface).is_none();
        let region = (!whole_window).then(|| region_in_window(region.as_ref(), offset, size));
        let constraint = PointerConstraint {
            id: self.constraint.last_id,
            window_id,
            kind,
            region,
        };
        Some((surface, constraint))
    }

    /// Where in which window `surface` is, if it is shown.
    fn place_in_window(
        &self,
        surface: &WlSurface,
    ) -> Option<(WindowId, Point<i32, Logical>, Size<i32, Logical>)> {
        let &(width, height, _) = self.buffers.frames.get(&surface.id())?;
        let (width, height) = surface_logical_size(surface, width, height);
        let size = Size::from((
            i32::try_from(width).unwrap_or(i32::MAX),
            i32::try_from(height).unwrap_or(i32::MAX),
        ));
        let mut offset = Point::default();
        let mut cur = surface.clone();
        loop {
            if let Some(&window_id) = self.surface_to_window.get(&cur.id()) {
                return Some((window_id, offset, size));
            }
            let parent = get_parent(&cur)?;
            offset += with_states(&cur, |states| {
                let mut state = states.cached_state.get::<SubsurfaceCachedState>();
                state.current().location
            });
            cur = parent;
        }
    }

    /// Tell the app that its constraint is over, if it was in effect. One for a single use
    /// (`oneshot`) is gone then.
    fn end_pointer_constraint(&mut self) {
        if let (Some(surface), Some(pointer)) = (self.constraint.surface(), self.seat.get_pointer())
        {
            with_pointer_constraint(surface, &pointer, |constraint| {
                if let Some(constraint) = constraint {
                    constraint.deactivate();
                }
            });
        }
    }

    /// The client is gone, and the user has the pointer back. The next one is asked anew.
    pub(super) fn release_pointer_constraint(&mut self) {
        self.end_pointer_constraint();
        if self.constraint.told.take().is_some() {
            let _ = self.event_tx.send(self.constraint.event());
        }
        self.update_pointer_constraint();
    }

    /// The client's compositor applied constraint `id`, or no longer does.
    pub(super) fn pointer_constrained(&mut self, id: u32, active: bool) {
        self.update_pointer_constraint();
        let told = self.constraint.told.as_ref();
        let (Some((surface, _)), Some(pointer)) = (
            told.filter(|(_, told)| told.id == id),
            self.seat.get_pointer(),
        ) else {
            return;
        };
        if active {
            with_pointer_constraint(surface, &pointer, |constraint| {
                if let Some(constraint) = constraint {
                    constraint.activate();
                }
            });
        } else {
            self.end_pointer_constraint();
            self.update_pointer_constraint();
        }
    }

    /// The kind of the constraint in effect.
    pub(super) fn active_constraint(&self) -> Option<ConstraintKind> {
        let (surface, told) = self.constraint.told.as_ref()?;
        let pointer = self.seat.get_pointer()?;
        with_pointer_constraint(surface, &pointer, |constraint| {
            constraint?.is_active().then_some(told.kind)
        })
    }

    /// The pointing device moved while a constraint is in effect.
    pub(super) fn relative_motion(&mut self, motion: RelativeMotion) {
        let (Some(motion), Some(pointer)) = (motion.checked(), self.seat.get_pointer()) else {
            return;
        };
        let (Some((window_id, x, y)), Some(_)) =
            (self.last_pointer_motion, self.active_constraint())
        else {
            return;
        };
        let (focus, _) = self.pointer_target(window_id, x, y);
        let event = RelativeMotionEvent {
            delta: motion.delta.into(),
            delta_unaccel: motion.unaccelerated.into(),
            // The clock of all other input here.
            time: InputTime::from_micros(self.start_time.elapsed().as_micros() as u64),
        };
        pointer.relative_motion(self, focus, &event);
        pointer.frame(self);
    }

    /// Where in the window the app that let go of `constraint` had its own cursor. Some apps lock
    /// the pointer for a moment only to move it, and do not wait for the answer: the client's
    /// compositor knows whether there was a lock.
    fn cursor_hint(&self, surface: &WlSurface, constraint: &AppConstraint) -> Option<(f64, f64)> {
        let AppConstraint::Locked(locked) = constraint else {
            return None;
        };
        let hint = locked.cursor_position_hint()?;
        let client_scale = self
            .client_compositor_state(&surface.client()?)
            .client_scale();
        let hint = hint.downscale(client_scale);
        let (_, offset, size) = self.place_in_window(surface)?;
        let inside = Rectangle::from_size(size.to_f64()).contains(hint);
        let hint = hint + offset.to_f64();
        inside.then_some((hint.x, hint.y))
    }
}

/// `region` of a surface as rectangles in its window.
fn region_in_window(
    region: Option<&RegionAttributes>,
    offset: Point<i32, Logical>,
    size: Size<i32, Logical>,
) -> Vec<(bool, FrameRect)> {
    let whole = Rectangle::from_size(size);
    let place = |(kind, rect): (RectangleKind, Rectangle<i32, Logical>)| {
        let rect = rect.intersection(whole).filter(|rect| !rect.is_empty())?;
        let rect = FrameRect {
            x: rect.loc.x.saturating_add(offset.x),
            y: rect.loc.y.saturating_add(offset.y),
            width: rect.size.w.unsigned_abs(),
            height: rect.size.h.unsigned_abs(),
        };
        Some((matches!(kind, RectangleKind::Add), rect))
    };
    match region {
        None => place((RectangleKind::Add, whole)).into_iter().collect(),
        Some(region) => {
            let rects = region.rects.iter().copied().filter_map(place);
            rects.take(MAX_REGION_RECTS).collect()
        }
    }
}

impl PointerConstraintsHandler for AppState {
    fn new_constraint(&mut self, _: &WlSurface, _: &PointerHandle<Self>) {
        self.update_pointer_constraint();
    }

    fn remove_constraint(
        &mut self,
        surface: &WlSurface,
        _: &PointerHandle<Self>,
        remove: ConstraintRemove,
    ) {
        if self.constraint.surface() != Some(surface) {
            return;
        }
        let warp = match &remove {
            ConstraintRemove::Destroyed(constraint) => self.cursor_hint(surface, constraint),
            // The pointer is locked by the caller: not a word to it here.
            ConstraintRemove::PointerLeave(_) => None,
        };
        self.constraint.told = None;
        let _ = self.event_tx.send(CompositorEvent::PointerConstraint {
            constraint: None,
            warp,
        });
    }
}
