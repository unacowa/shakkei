//! What the keyboard, the pointer and tablet tools can be over: a Wayland surface or an X11
//! window.

use std::sync::Arc;

use smithay::backend::input::{InputTime, KeyState, TabletToolDescriptor};
use smithay::input::dnd::{DndFocus, OfferData, Source};
use smithay::input::keyboard::{KeyboardTarget, KeysymHandle, ModifiersState};
use smithay::input::pointer::{
    AxisFrame, ButtonEvent, GestureHoldBeginEvent, GestureHoldEndEvent, GesturePinchBeginEvent,
    GesturePinchEndEvent, GesturePinchUpdateEvent, GestureSwipeBeginEvent, GestureSwipeEndEvent,
    GestureSwipeUpdateEvent, MotionEvent, PointerTarget, RelativeMotionEvent,
};
use smithay::input::tablet::tool::{
    AxisFrame as TabletAxisFrame, ButtonEvent as TabletButtonEvent, DownEvent as TabletDownEvent,
    MotionEvent as TabletMotionEvent, TabletToolTarget, UpEvent as TabletUpEvent,
};
use smithay::input::tablet::Tablet;
use smithay::input::Seat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::utils::{IsAlive, Logical, Point, Serial};
use smithay::wayland::seat::WaylandFocus;
use smithay::wayland::selection::data_device::WlOfferData;
use smithay::xwayland::xwm::XwmOfferData;
use smithay::xwayland::X11Surface;

use crate::text_input::TextInputHandler;

use super::AppState;

/// Keyboard focus target supporting both native Wayland surfaces and XWayland `X11Surface`s.
/// Using `X11Surface` as a `KeyboardTarget` ensures Smithay sends `XSetInputFocus` and
/// `WM_TAKE_FOCUS` to X11 clients (required for X11 menus/popups in Chromium, GTK, etc.).
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "short-lived, and a box would mean an allocation on every focus change"
)]
pub(super) enum KeyboardFocusTarget {
    Wayland(WlSurface),
    X11(X11Surface),
}

impl IsAlive for KeyboardFocusTarget {
    fn alive(&self) -> bool {
        match self {
            Self::Wayland(s) => s.alive(),
            Self::X11(s) => s.alive(),
        }
    }
}

impl WaylandFocus for KeyboardFocusTarget {
    fn wl_surface(&self) -> Option<std::borrow::Cow<'_, WlSurface>> {
        match self {
            Self::Wayland(s) => Some(std::borrow::Cow::Borrowed(s)),
            Self::X11(s) => s.wl_surface().map(std::borrow::Cow::Owned),
        }
    }
}

impl KeyboardTarget<AppState> for KeyboardFocusTarget {
    fn enter(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        keys: Vec<KeysymHandle<'_>>,
        serial: Serial,
    ) {
        match self {
            Self::Wayland(s) => {
                KeyboardTarget::enter(s, seat, data, keys, serial);
                data.text_fields.inputs.set_focus(Some(s));
                data.text_field_changed();
            }
            Self::X11(s) => KeyboardTarget::enter(s, seat, data, keys, serial),
        }
    }

    fn leave(&self, seat: &Seat<AppState>, data: &mut AppState, serial: Serial) {
        match self {
            Self::Wayland(s) => {
                data.text_fields.inputs.set_focus(None);
                data.text_field_changed();
                KeyboardTarget::leave(s, seat, data, serial);
            }
            Self::X11(s) => KeyboardTarget::leave(s, seat, data, serial),
        }
    }

    fn key(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        key: KeysymHandle<'_>,
        state: KeyState,
        serial: Serial,
        time: InputTime,
    ) {
        match self {
            Self::Wayland(s) => KeyboardTarget::key(s, seat, data, key, state, serial, time),
            Self::X11(s) => KeyboardTarget::key(s, seat, data, key, state, serial, time),
        }
    }

    fn modifiers(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        modifiers: ModifiersState,
        serial: Serial,
    ) {
        match self {
            Self::Wayland(s) => KeyboardTarget::modifiers(s, seat, data, modifiers, serial),
            Self::X11(s) => KeyboardTarget::modifiers(s, seat, data, modifiers, serial),
        }
    }
}

/// Pointer focus target: a native Wayland surface or an XWayland window. Drags reach X11
/// windows only through `X11Surface`, whose drag target smithay's window manager turns into
/// XDND.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "short-lived, and a box would mean an allocation on every pointer move"
)]
pub(crate) enum PointerFocusTarget {
    Wayland(WlSurface),
    X11(X11Surface),
}

impl PointerFocusTarget {
    fn inner(&self) -> &dyn PointerTarget<AppState> {
        match self {
            Self::Wayland(s) => s,
            Self::X11(s) => s,
        }
    }
}

impl IsAlive for PointerFocusTarget {
    fn alive(&self) -> bool {
        match self {
            Self::Wayland(s) => s.alive(),
            Self::X11(s) => s.alive(),
        }
    }
}

impl WaylandFocus for PointerFocusTarget {
    fn wl_surface(&self) -> Option<std::borrow::Cow<'_, WlSurface>> {
        match self {
            Self::Wayland(s) => Some(std::borrow::Cow::Borrowed(s)),
            Self::X11(s) => s.wl_surface().map(std::borrow::Cow::Owned),
        }
    }
}

impl PointerTarget<AppState> for PointerFocusTarget {
    fn enter(&self, seat: &Seat<AppState>, data: &mut AppState, event: &MotionEvent) {
        self.inner().enter(seat, data, event)
    }
    fn motion(&self, seat: &Seat<AppState>, data: &mut AppState, event: &MotionEvent) {
        self.inner().motion(seat, data, event)
    }
    fn relative_motion(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &RelativeMotionEvent,
    ) {
        self.inner().relative_motion(seat, data, event)
    }
    fn button(&self, seat: &Seat<AppState>, data: &mut AppState, event: &ButtonEvent) {
        self.inner().button(seat, data, event)
    }
    fn axis(&self, seat: &Seat<AppState>, data: &mut AppState, frame: AxisFrame) {
        self.inner().axis(seat, data, frame)
    }
    fn frame(&self, seat: &Seat<AppState>, data: &mut AppState) {
        self.inner().frame(seat, data)
    }
    fn gesture_swipe_begin(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureSwipeBeginEvent,
    ) {
        self.inner().gesture_swipe_begin(seat, data, event)
    }
    fn gesture_swipe_update(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureSwipeUpdateEvent,
    ) {
        self.inner().gesture_swipe_update(seat, data, event)
    }
    fn gesture_swipe_end(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureSwipeEndEvent,
    ) {
        self.inner().gesture_swipe_end(seat, data, event)
    }
    fn gesture_pinch_begin(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GesturePinchBeginEvent,
    ) {
        self.inner().gesture_pinch_begin(seat, data, event)
    }
    fn gesture_pinch_update(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GesturePinchUpdateEvent,
    ) {
        self.inner().gesture_pinch_update(seat, data, event)
    }
    fn gesture_pinch_end(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GesturePinchEndEvent,
    ) {
        self.inner().gesture_pinch_end(seat, data, event)
    }
    fn gesture_hold_begin(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureHoldBeginEvent,
    ) {
        self.inner().gesture_hold_begin(seat, data, event)
    }
    fn gesture_hold_end(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        event: &GestureHoldEndEvent,
    ) {
        self.inner().gesture_hold_end(seat, data, event)
    }
    fn leave(&self, seat: &Seat<AppState>, data: &mut AppState, serial: Serial, time: InputTime) {
        self.inner().leave(seat, data, serial, time)
    }
}

impl TabletToolTarget<AppState> for PointerFocusTarget {
    fn proximity_in(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        tablet: &Tablet,
        serial: Serial,
    ) {
        match self {
            Self::Wayland(s) => {
                TabletToolTarget::proximity_in(s, seat, data, tool_descriptor, tablet, serial)
            }
            Self::X11(s) => {
                TabletToolTarget::proximity_in(s, seat, data, tool_descriptor, tablet, serial)
            }
        }
    }

    fn proximity_out(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::proximity_out(s, seat, data, tool_descriptor),
            Self::X11(s) => TabletToolTarget::proximity_out(s, seat, data, tool_descriptor),
        }
    }

    fn down(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletDownEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::down(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::down(s, seat, data, tool_descriptor, event),
        }
    }

    fn up(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletUpEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::up(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::up(s, seat, data, tool_descriptor, event),
        }
    }

    fn motion(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletMotionEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::motion(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::motion(s, seat, data, tool_descriptor, event),
        }
    }

    fn axis(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        frame: TabletAxisFrame,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::axis(s, seat, data, tool_descriptor, frame),
            Self::X11(s) => TabletToolTarget::axis(s, seat, data, tool_descriptor, frame),
        }
    }

    fn button(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        event: &TabletButtonEvent,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::button(s, seat, data, tool_descriptor, event),
            Self::X11(s) => TabletToolTarget::button(s, seat, data, tool_descriptor, event),
        }
    }

    fn frame(
        &self,
        seat: &Seat<AppState>,
        data: &mut AppState,
        tool_descriptor: &TabletToolDescriptor,
        time: InputTime,
    ) {
        match self {
            Self::Wayland(s) => TabletToolTarget::frame(s, seat, data, tool_descriptor, time),
            Self::X11(s) => TabletToolTarget::frame(s, seat, data, tool_descriptor, time),
        }
    }
}

/// A drag's offer to a [`PointerFocusTarget`].
pub(crate) enum PointerOfferData<S: Source> {
    Wayland(WlOfferData<S>),
    X11(XwmOfferData<S>),
}

impl<S: Source> OfferData for PointerOfferData<S> {
    fn disable(&self) {
        match self {
            Self::Wayland(o) => o.disable(),
            Self::X11(o) => o.disable(),
        }
    }

    fn drop(&self) {
        match self {
            Self::Wayland(o) => o.drop(),
            Self::X11(o) => o.drop(),
        }
    }

    fn validated(&self) -> bool {
        match self {
            Self::Wayland(o) => o.validated(),
            Self::X11(o) => o.validated(),
        }
    }
}

impl DndFocus<AppState> for PointerFocusTarget {
    type OfferData<S>
        = PointerOfferData<S>
    where
        S: Source;

    fn enter<S: Source>(
        &self,
        data: &mut AppState,
        dh: &DisplayHandle,
        source: Arc<S>,
        seat: &Seat<AppState>,
        location: Point<f64, Logical>,
        serial: &Serial,
    ) -> Option<PointerOfferData<S>> {
        data.note_drag_source(&source);
        if data.drags.x11_settling.is_some() && matches!(self, Self::X11(_)) {
            // Entering an X11 window would unmap smithay's XDND proxy; see
            // `AppState::settle_x11_drag`. The drag enters it once the file list is read.
            return None;
        }
        match self {
            Self::Wayland(s) => DndFocus::enter(s, data, dh, source, seat, location, serial)
                .map(PointerOfferData::Wayland),
            Self::X11(s) => DndFocus::enter(s, data, dh, source, seat, location, serial)
                .map(PointerOfferData::X11),
        }
    }

    fn motion<S: Source>(
        &self,
        data: &mut AppState,
        offer: Option<&mut PointerOfferData<S>>,
        seat: &Seat<AppState>,
        location: Point<f64, Logical>,
        time: InputTime,
    ) {
        match (self, offer) {
            (Self::Wayland(s), Some(PointerOfferData::Wayland(o))) => {
                DndFocus::motion(s, data, Some(o), seat, location, time)
            }
            (Self::Wayland(s), None) => DndFocus::motion::<S>(s, data, None, seat, location, time),
            (Self::X11(s), Some(PointerOfferData::X11(o))) => {
                DndFocus::motion(s, data, Some(o), seat, location, time)
            }
            (Self::X11(s), None) => DndFocus::motion::<S>(s, data, None, seat, location, time),
            _ => {}
        }
    }

    fn leave<S: Source>(
        &self,
        data: &mut AppState,
        offer: Option<&mut PointerOfferData<S>>,
        seat: &Seat<AppState>,
    ) {
        match (self, offer) {
            (Self::Wayland(s), Some(PointerOfferData::Wayland(o))) => {
                DndFocus::leave(s, data, Some(o), seat)
            }
            (Self::Wayland(s), None) => DndFocus::leave::<S>(s, data, None, seat),
            (Self::X11(s), Some(PointerOfferData::X11(o))) => {
                DndFocus::leave(s, data, Some(o), seat)
            }
            (Self::X11(s), None) => DndFocus::leave::<S>(s, data, None, seat),
            _ => {}
        }
    }

    fn drop<S: Source>(
        &self,
        data: &mut AppState,
        offer: Option<&mut PointerOfferData<S>>,
        seat: &Seat<AppState>,
    ) {
        match (self, offer) {
            (Self::Wayland(s), Some(PointerOfferData::Wayland(o))) => {
                DndFocus::drop(s, data, Some(o), seat)
            }
            (Self::Wayland(s), None) => DndFocus::drop::<S>(s, data, None, seat),
            (Self::X11(s), Some(PointerOfferData::X11(o))) => {
                DndFocus::drop(s, data, Some(o), seat)
            }
            (Self::X11(s), None) => DndFocus::drop::<S>(s, data, None, seat),
            _ => {}
        }
    }
}
