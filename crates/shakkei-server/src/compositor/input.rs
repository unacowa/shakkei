//! The pointer, and what the client's input is for.

use shakkei_proto::pointer::ConstraintKind;
use shakkei_proto::WindowId;
use smithay::backend::input::{Axis, AxisSource, ButtonState, InputTime};
use smithay::desktop::PopupManager;
use smithay::input::pointer::{AxisFrame, ButtonEvent, CursorImageStatus, MotionEvent};
use smithay::input::{Seat, SeatHandler, SeatState};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::{Logical, Point, Serial};
use smithay::wayland::seat::WaylandFocus;
use smithay::wayland::selection::data_device::set_data_device_focus;
use smithay::wayland::selection::primary_selection::set_primary_focus;

use super::cursor::CursorOf;
use super::focus::{KeyboardFocusTarget, PointerFocusTarget};
use super::keyboard::clear_keyboard_focus_and_keys;
use super::AppState;

impl AppState {
    /// The surface under surface-local `x`/`y` of remote window `window_id` (with its
    /// origin) and the pointer location in compositor space.
    pub(super) fn pointer_target(
        &self,
        window_id: WindowId,
        x: f64,
        y: f64,
    ) -> (
        Option<(PointerFocusTarget, Point<f64, Logical>)>,
        Point<f64, Logical>,
    ) {
        let wayland = |(s, origin, loc)| (PointerFocusTarget::Wayland(s), origin, loc);
        let focus_and_loc = if let Some(tw) = self.windows.get(&window_id) {
            tw.window
                .toplevel()
                .and_then(|t| self.hit_test_tree(t.wl_surface(), (0, 0), x, y))
                .map(wayland)
        } else if let Some(tp) = self.popup_windows.get(&window_id) {
            self.hit_test_tree(tp.surface.wl_surface(), (0, 0), x, y)
                .map(wayland)
        } else if let Some(xw) = self.x11.windows.get(&window_id) {
            let ox = xw.geo.loc.x as f64;
            let oy = xw.geo.loc.y as f64;
            xw.surface.wl_surface().map(|_| {
                (
                    PointerFocusTarget::X11(xw.surface.clone()),
                    Point::<f64, Logical>::from((ox, oy)),
                    Point::<f64, Logical>::from((ox + x, oy + y)),
                )
            })
        } else if let Some(xp) = self.x11.popups.get(&window_id) {
            let ox = xp.geo.loc.x as f64;
            let oy = xp.geo.loc.y as f64;
            xp.surface.wl_surface().map(|_| {
                (
                    PointerFocusTarget::X11(xp.surface.clone()),
                    Point::<f64, Logical>::from((ox, oy)),
                    Point::<f64, Logical>::from((ox + x, oy + y)),
                )
            })
        } else {
            None
        };

        match focus_and_loc {
            Some((surf, origin, loc)) => (Some((surf, origin)), loc),
            None => (None, (x, y).into()),
        }
    }

    /// Move the session's pointer to surface-local `x`/`y` of `window_id`.
    pub(super) fn move_pointer(
        &mut self,
        window_id: WindowId,
        x: f64,
        y: f64,
        serial: Serial,
        time_ms: u32,
    ) {
        if let Some(pointer) = self.seat.get_pointer() {
            let (focus, location) = self.pointer_target(window_id, x, y);
            pointer.motion(
                self,
                focus,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
            self.update_pointer_constraint();
        }
    }

    pub(super) fn pointer_motion(
        &mut self,
        window_id: WindowId,
        x: f64,
        y: f64,
        serial: Serial,
        time_ms: u32,
    ) {
        self.focused_window_id = window_id;
        let last_window = self.last_pointer_motion.map(|(window_id, ..)| window_id);
        if last_window == Some(window_id) && self.active_constraint() == Some(ConstraintKind::Lock)
        {
            // Told with a button: a locked pointer does not move.
            return;
        }
        self.last_pointer_motion = Some((window_id, x, y));
        if self.drags.holds_pointer() {
            return;
        }
        self.drags.back_over_a_window();
        self.move_pointer(window_id, x, y, serial, time_ms);
    }

    pub(super) fn pointer_leave(&mut self, window_id: WindowId, serial: Serial, time_ms: u32) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        // Ignore a stale leave if the pointer already entered another window.
        let owner = pointer
            .current_focus()
            .and_then(|f| self.window_for_surface(&*f.wl_surface()?));
        if owner == Some(window_id) {
            self.pointer_to_nowhere(serial, time_ms);
        }
    }

    pub(super) fn scroll(&mut self, window_id: WindowId, frame: AxisFrame) {
        self.focused_window_id = window_id;
        if let Some(pointer) = self.seat.get_pointer() {
            pointer.axis(self, frame);
            pointer.frame(self);
        }
    }

    /// Let go of everything the client held: it is gone.
    pub(super) fn release_input(&mut self, serial: Serial, time_ms: u32) {
        self.presence.client_left();
        self.release_pointer_constraint();
        self.release_all_tablets_and_tools(serial, time_ms);
        if let Some(pointer) = self.seat.get_pointer() {
            let held: Vec<u32> = self.pressed_buttons.drain().collect();
            for button in held {
                pointer.button(
                    self,
                    &ButtonEvent {
                        button,
                        state: ButtonState::Released,
                        serial,
                        time: InputTime::from_millis(time_ms),
                    },
                );
            }
            pointer.frame(self);
        }
        if let Some(keyboard) = self.seat.get_keyboard() {
            clear_keyboard_focus_and_keys(self, &keyboard, serial, time_ms);
        }
    }

    /// Move the pointer off every surface, keeping its location (during a drag grab
    /// `PointerLeave` cannot tell which window the pointer is in).
    pub(super) fn pointer_to_nowhere(&mut self, serial: Serial, time_ms: u32) {
        self.pointer_to_nowhere_moved(serial, time_ms, (0.0, 0.0));
    }

    /// `pointer_to_nowhere`, moving the pointer by `delta` as well.
    pub(super) fn pointer_to_nowhere_moved(
        &mut self,
        serial: Serial,
        time_ms: u32,
        delta: (f64, f64),
    ) {
        if let Some(pointer) = self.seat.get_pointer() {
            let location = pointer.current_location() + Point::from(delta);
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
            self.update_pointer_constraint();
        }
    }

    pub(super) fn keyboard_focus_target_for_window(
        &mut self,
        window_id: WindowId,
    ) -> Option<KeyboardFocusTarget> {
        if let Some(tracked) = self.windows.get(&window_id) {
            tracked
                .window
                .toplevel()
                .map(|t| KeyboardFocusTarget::Wayland(t.wl_surface().clone()))
        } else if let Some(popup) = self.popup_windows.get(&window_id) {
            Some(KeyboardFocusTarget::Wayland(
                popup.surface.wl_surface().clone(),
            ))
        } else if let Some(xw) = self.x11.windows.get(&window_id) {
            self.x11.last_focused = Some(window_id);
            Some(KeyboardFocusTarget::X11(xw.surface.clone()))
        } else {
            self.x11
                .popups
                .get(&window_id)
                .map(|xp| KeyboardFocusTarget::X11(xp.surface.clone()))
        }
    }

    pub(super) fn focus_window_on_press(&mut self, window_id: WindowId, serial: Serial) {
        if let Some(keyboard) = self.seat.get_keyboard() {
            if let Some(tracked) = self.windows.get(&window_id) {
                if let Some(toplevel) = tracked.window.toplevel() {
                    let root_surface = toplevel.wl_surface().clone();
                    let target = KeyboardFocusTarget::Wayland(root_surface.clone());
                    if keyboard.current_focus().as_ref() != Some(&target) {
                        keyboard.set_focus(self, Some(target), serial);
                    }
                    for (popup, _) in PopupManager::popups_for_surface(&root_surface) {
                        let _ = PopupManager::dismiss_popup(&root_surface, &popup);
                    }
                }
            } else if let Some(xw) = self.x11.windows.get(&window_id) {
                self.x11.last_focused = Some(window_id);
                let x11_surf = xw.surface.clone();
                let has_child_popup = self.ledger.popups_of(window_id).next().is_some();
                let target = KeyboardFocusTarget::X11(x11_surf.clone());
                if keyboard.current_focus().as_ref() != Some(&target) {
                    keyboard.set_focus(self, Some(target), serial);
                }
                if !x11_surf.is_activated() {
                    let _ = x11_surf.set_activated(true);
                    if !has_child_popup {
                        if let Some(xwm) = self.x11.wm.as_mut() {
                            let _ = xwm.raise_window(&x11_surf);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn emit_raw_pointer_button(
        &mut self,
        serial: Serial,
        time_ms: u32,
        button: u32,
        pressed: bool,
    ) {
        if let Some(pointer) = self.seat.get_pointer() {
            let state = if pressed {
                ButtonState::Pressed
            } else {
                ButtonState::Released
            };
            pointer.button(
                self,
                &ButtonEvent {
                    button,
                    state,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
        }
    }

    /// Press or release `button` over `window_id`; a press focuses and raises the window.
    pub(super) fn pointer_button(
        &mut self,
        serial: Serial,
        time_ms: u32,
        window_id: WindowId,
        button: u32,
        pressed: bool,
    ) {
        self.focused_window_id = window_id;
        if pressed {
            self.focus_window_on_press(window_id, serial);
        }
        let other_held = self.any_emulated_tool_holds(None, button);
        let emit = if pressed {
            self.pressed_buttons.insert(button) && !other_held
        } else {
            self.pressed_buttons.remove(&button) && !other_held
        };
        if emit {
            self.emit_raw_pointer_button(serial, time_ms, button, pressed);
        }
    }
}

impl SeatHandler for AppState {
    type KeyboardFocus = KeyboardFocusTarget;
    type PointerFocus = PointerFocusTarget;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn focus_changed(&mut self, seat: &Seat<Self>, focused: Option<&KeyboardFocusTarget>) {
        let dh = &self.display_handle;
        let client = focused
            .and_then(|f| f.wl_surface())
            .and_then(|s| dh.get_client(s.id()).ok());
        set_data_device_focus(dh, seat, client.clone());
        set_primary_focus(dh, seat, client);
    }
    fn cursor_image(&mut self, _seat: &Seat<Self>, image: CursorImageStatus) {
        self.set_cursor(CursorOf::Pointer, image);
    }
}

/// Linux evdev code of the left mouse button, which host drags are held with.
pub(super) const BTN_LEFT: u32 = 0x110;

/// The scroll as the app would get it from the client's own compositor.
pub(super) fn scroll_frame(
    time: InputTime,
    (dx, dy): (f64, f64),
    source: Option<shakkei_proto::ScrollSource>,
    v120: (i32, i32),
    stop: (bool, bool),
) -> AxisFrame {
    use shakkei_proto::ScrollSource;
    let (source, v120) = match source {
        Some(ScrollSource::Wheel) => (AxisSource::Wheel, v120),
        Some(ScrollSource::WheelTilt) => (AxisSource::WheelTilt, v120),
        Some(ScrollSource::Finger) => (AxisSource::Finger, (0, 0)),
        Some(ScrollSource::Continuous) => (AxisSource::Continuous, (0, 0)),
        // Unknown: whole wheel steps are large.
        None if dx.abs() >= 10.0 || dy.abs() >= 10.0 => (
            AxisSource::Wheel,
            ((dx * 8.0).round() as i32, (dy * 8.0).round() as i32),
        ),
        None => (AxisSource::Continuous, (0, 0)),
    };
    let mut frame = AxisFrame::new(time).source(source);
    for (axis, value, steps, stop) in [
        (Axis::Horizontal, dx, v120.0, stop.0),
        (Axis::Vertical, dy, v120.1, stop.1),
    ] {
        if value != 0.0 {
            frame = frame.value(axis, value);
        }
        if steps != 0 {
            frame = frame.v120(axis, steps);
        }
        if stop {
            frame = frame.stop(axis);
        }
    }
    frame
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrolls_keep_the_source_the_client_saw() {
        use shakkei_proto::ScrollSource;
        let t = InputTime::from_millis(1);
        // A fast touchpad swipe must not turn into animated wheel steps.
        let f = scroll_frame(
            t,
            (0.0, 24.0),
            Some(ScrollSource::Finger),
            (0, 0),
            (false, false),
        );
        assert_eq!(
            (f.source, f.axis, f.v120),
            (Some(AxisSource::Finger), (0.0, 24.0), None)
        );
        let f = scroll_frame(
            t,
            (0.0, 0.0),
            Some(ScrollSource::Finger),
            (0, 0),
            (false, true),
        );
        assert_eq!((f.axis, f.stop), ((0.0, 0.0), (false, true)));
        // Fractions of a step from a high-resolution wheel stay wheel steps.
        let f = scroll_frame(
            t,
            (0.0, 1.875),
            Some(ScrollSource::Wheel),
            (0, 15),
            (false, false),
        );
        assert_eq!((f.source, f.v120), (Some(AxisSource::Wheel), Some((0, 15))));
        // Without a source, large scrolls count as wheel steps.
        let f = scroll_frame(t, (0.0, 15.0), None, (0, 0), (false, false));
        assert_eq!(
            (f.source, f.v120),
            (Some(AxisSource::Wheel), Some((0, 120)))
        );
        let f = scroll_frame(t, (0.0, 2.0), None, (0, 0), (false, false));
        assert_eq!((f.source, f.v120), (Some(AxisSource::Continuous), None));
    }
}
