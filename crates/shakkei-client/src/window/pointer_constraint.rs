//! Locks the pointer in place or confines it for the app in a window, with the local
//! compositor's own protocols. That one decides when: while the window is active and has the
//! pointer, and until the user takes the pointer back.

use shakkei_proto::pointer::{ConstraintKind, PointerConstraint, RelativeMotion};
use shakkei_proto::{ControlMessage, FrameRect, WindowId};
use smithay_client_toolkit::compositor::Region;
use smithay_client_toolkit::seat::pointer_constraints::{
    PointerConstraintsHandler, PointerConstraintsState,
};
use smithay_client_toolkit::seat::relative_pointer::{
    RelativeMotionEvent, RelativePointerHandler, RelativePointerState,
};
use smithay_client_toolkit::shell::WaylandSurface;
use tracing::debug;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::{wl_pointer::WlPointer, wl_surface::WlSurface};
use wayland_client::{Connection, QueueHandle};
use wayland_protocols::wp::pointer_constraints::zv1::client::{
    zwp_confined_pointer_v1::ZwpConfinedPointerV1, zwp_locked_pointer_v1::ZwpLockedPointerV1,
    zwp_pointer_constraints_v1::Lifetime,
};
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::ZwpRelativePointerV1;

use super::ClientApp;

pub(super) struct Constraints {
    manager: PointerConstraintsState,
    relative: RelativePointerState,
    /// What the server last asked for.
    wanted: Option<PointerConstraint>,
    held: Option<Held>,
}

/// The constraint the local compositor has been asked for.
struct Held {
    object: Object,
    relative: Option<ZwpRelativePointerV1>,
    /// It is in effect.
    active: bool,
}

enum Object {
    Lock(ZwpLockedPointerV1),
    Confine(ZwpConfinedPointerV1),
}

impl Drop for Held {
    /// The compositor lets go of the pointer.
    fn drop(&mut self) {
        match &self.object {
            Object::Lock(lock) => lock.destroy(),
            Object::Confine(confine) => confine.destroy(),
        }
        if let Some(relative) = &self.relative {
            relative.destroy();
        }
    }
}

impl Constraints {
    pub(super) fn bind(globals: &GlobalList, qh: &QueueHandle<ClientApp>) -> Self {
        Self {
            manager: PointerConstraintsState::bind(globals, qh),
            relative: RelativePointerState::bind(globals, qh),
            wanted: None,
            held: None,
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.held.as_ref().is_some_and(|held| held.active)
    }

    pub(super) fn window_closed(&mut self, window_id: WindowId) {
        self.wanted
            .take_if(|wanted| wanted.window_id == window_id)
            .and_then(|_| self.held.take());
    }

    /// The server does not want one any more, or is not there.
    pub(super) fn clear(&mut self) {
        self.wanted = None;
        self.held = None;
    }
}

impl ClientApp {
    /// See [`ControlMessage::PointerConstraint`].
    pub(super) fn constrain_pointer(
        &mut self,
        constraint: Option<PointerConstraint>,
        warp: Option<(f64, f64)>,
    ) {
        let id = |constraint: &Option<PointerConstraint>| constraint.as_ref().map(|c| c.id);
        let same = id(&self.constraints.wanted) == id(&constraint);
        if let (false, Some(warp)) = (same, warp) {
            self.warp_on_release(warp);
        }
        let changed = self.constraints.wanted != constraint;
        self.constraints.wanted = constraint;
        if !same {
            self.constraints.held = None;
            self.hold_pointer();
        } else if changed {
            self.move_constraint();
        }
    }

    /// Ask the local compositor for the constraint the server wants. Without the protocols it
    /// takes, the server never hears that it is in effect, and nor does the app.
    pub(super) fn hold_pointer(&mut self) {
        let (Some(wanted), Some(pointer)) = (
            &self.constraints.wanted,
            self.cursor.themed_pointer.as_ref().map(|tp| tp.pointer()),
        ) else {
            return;
        };
        let Some(surface) = self.surface_of(wanted.window_id) else {
            return;
        };
        let region = self.region(wanted);
        let region = region.as_ref().map(Region::wl_region);
        let (manager, qh) = (&self.constraints.manager, &self.wl.qh);
        let relative = self.constraints.relative.get_relative_pointer(pointer, qh);
        let lifetime = Lifetime::Persistent;
        let object = match (wanted.kind, &relative) {
            (ConstraintKind::Lock, Ok(_)) => manager
                .lock_pointer(surface, pointer, region, lifetime, qh)
                .map(Object::Lock),
            // Nothing would move at all.
            (ConstraintKind::Lock, Err(_)) => return,
            (ConstraintKind::Confine, _) => manager
                .confine_pointer(surface, pointer, region, lifetime, qh)
                .map(Object::Confine),
        };
        match object {
            Ok(object) => {
                self.constraints.held = Some(Held {
                    object,
                    relative: relative.ok(),
                    active: false,
                });
            }
            Err(error) => {
                debug!(%error, "the compositor cannot constrain the pointer");
                if let Ok(relative) = relative {
                    relative.destroy();
                }
            }
        }
    }

    /// The pointer is gone, and the constraint with it.
    pub(super) fn lose_pointer(&mut self) {
        if self.constraints.is_active() {
            self.tell_constrained(false);
        }
        self.constraints.held = None;
    }

    /// The app wants the constraint in another region of the window.
    fn move_constraint(&self) {
        let (Some(wanted), Some(held)) = (&self.constraints.wanted, &self.constraints.held) else {
            return;
        };
        let region = self.region(wanted);
        let region = region.as_ref().map(Region::wl_region);
        match &held.object {
            Object::Lock(lock) => lock.set_region(region),
            Object::Confine(confine) => confine.set_region(region),
        }
        self.apply_constraint_state(wanted.window_id);
    }

    /// Have the compositor put the pointer at `(x, y)` in the window as the lock ends.
    fn warp_on_release(&self, (x, y): (f64, f64)) {
        if let (Some(wanted), Some(held)) = (&self.constraints.wanted, &self.constraints.held) {
            if let (Object::Lock(lock), true) = (&held.object, x.is_finite() && y.is_finite()) {
                lock.set_cursor_position_hint(x, y);
                self.apply_constraint_state(wanted.window_id);
            }
        }
    }

    /// The compositor takes hints and regions with the surface's next commit.
    fn apply_constraint_state(&self, window_id: WindowId) {
        let waits = |w: &super::remote::RemoteWindow| w.pending_resize_prev.is_some();
        if self.windows.get(&window_id).is_some_and(waits) {
            // The next picture's commit does: see `ClientApp::tint`.
            return;
        }
        if let Some(surface) = self.surface_of(window_id) {
            surface.commit();
        }
    }

    fn surface_of(&self, window_id: WindowId) -> Option<&WlSurface> {
        let window = self.windows.get(&window_id).map(|w| w.window.wl_surface());
        let popup = || self.popups.get(&window_id).map(|p| p.popup.wl_surface());
        window.or_else(popup)
    }

    fn region(&self, constraint: &PointerConstraint) -> Option<Region> {
        let rects = constraint.region.as_ref()?;
        let region = Region::new(&self.wl.compositor_state).ok()?;
        for &(add, rect) in rects {
            let FrameRect { x, y, .. } = rect;
            let [width, height] =
                [rect.width, rect.height].map(|side| i32::try_from(side).unwrap_or(i32::MAX));
            if add {
                region.add(x, y, width, height);
            } else {
                region.subtract(x, y, width, height);
            }
        }
        Some(region)
    }

    fn tell_constrained(&self, active: bool) {
        if let Some(PointerConstraint { id, .. }) = self.constraints.wanted {
            let message = ControlMessage::PointerConstrained { id, active };
            let _ = self.ctrl_tx.send(message);
        }
    }

    /// The compositor says that the constraint took effect or ended.
    fn constrained(&mut self, is_held: impl Fn(&Object) -> bool, active: bool) {
        // Not one that has been given up in the meantime.
        let held = self.constraints.held.as_mut();
        if let Some(held) = held.filter(|held| is_held(&held.object)) {
            held.active = active;
            self.tell_constrained(active);
        }
    }
}

impl PointerConstraintsHandler for ClientApp {
    fn confined(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        confined: &ZwpConfinedPointerV1,
        _: &WlSurface,
        _: &WlPointer,
    ) {
        self.constrained(|o| matches!(o, Object::Confine(c) if c == confined), true);
    }

    fn unconfined(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        confined: &ZwpConfinedPointerV1,
        _: &WlSurface,
        _: &WlPointer,
    ) {
        self.constrained(|o| matches!(o, Object::Confine(c) if c == confined), false);
    }

    fn locked(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        locked: &ZwpLockedPointerV1,
        _: &WlSurface,
        _: &WlPointer,
    ) {
        self.constrained(|o| matches!(o, Object::Lock(l) if l == locked), true);
    }

    fn unlocked(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        locked: &ZwpLockedPointerV1,
        _: &WlSurface,
        _: &WlPointer,
    ) {
        self.constrained(|o| matches!(o, Object::Lock(l) if l == locked), false);
    }
}

impl RelativePointerHandler for ClientApp {
    fn relative_pointer_motion(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &ZwpRelativePointerV1,
        _: &WlPointer,
        event: RelativeMotionEvent,
    ) {
        if self.constraints.is_active() {
            let motion = RelativeMotion {
                delta: event.delta,
                unaccelerated: event.delta_unaccel,
            };
            let _ = self.ctrl_tx.send(ControlMessage::RelativeMotion(motion));
        }
    }
}
