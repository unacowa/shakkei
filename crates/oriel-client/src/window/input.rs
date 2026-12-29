//! Seats, keyboard, pointer and input method, and whether the user is there.

use std::collections::HashSet;

use oriel_proto::text_input::TextInputEdit;
use oriel_proto::{ControlMessage, ScrollSource, WindowId};
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::seat::{
    keyboard::{KeyEvent, KeyboardHandler, Keysym, Modifiers, RawModifiers},
    pointer::{
        AxisScroll, CursorIcon, PointerEvent, PointerEventKind, PointerHandler, ThemeSpec, BTN_LEFT,
    },
    Capability, SeatHandler, SeatState,
};
use wayland_client::globals::GlobalList;
use wayland_client::protocol::{wl_keyboard, wl_pointer, wl_seat, wl_surface};
use wayland_client::{Connection, Proxy, QueueHandle};
use wayland_protocols::ext::idle_notify::v1::client::{
    ext_idle_notification_v1::{self, ExtIdleNotificationV1},
    ext_idle_notifier_v1::ExtIdleNotifierV1,
};

use crate::stats;
use crate::text_input::{TextInput, TextInputHandler};

use super::cursor::ActiveCursor;
use super::ClientApp;

/// The user counts as idle after this long without input (what Chromium uses, too).
const USER_IDLE_AFTER_MS: u32 = 5000;

pub(super) struct Input {
    pub(super) seat: Option<wl_seat::WlSeat>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    /// The local input method, for the remote apps' text fields.
    pub(super) text_input: TextInput,
    idle_notifier: Option<ExtIdleNotifierV1>,
    /// Tells when the user stops and resumes using this computer, in any app.
    pub(super) idle_notification: Option<ExtIdleNotificationV1>,
    pub(super) focused_window_id: WindowId,
    pub(super) pointer_window_id: WindowId,
    pub(super) last_button_serial: u32,
    pub(super) last_input_serial: u32,
    pub(super) pressed_buttons: HashSet<u32>,
}

impl Input {
    pub(super) fn bind(
        globals: &GlobalList,
        qh: &QueueHandle<ClientApp>,
        share_activity: bool,
    ) -> Self {
        Self {
            seat: None,
            keyboard: None,
            text_input: TextInput::bind(globals, qh),
            idle_notifier: share_activity
                .then(|| globals.bind(qh, 1..=1, ()).ok())
                .flatten(),
            idle_notification: None,
            focused_window_id: 1,
            pointer_window_id: 1,
            last_button_serial: 0,
            last_input_serial: 0,
            pressed_buttons: HashSet::new(),
        }
    }
}

impl ClientApp {
    pub(super) fn release_pressed_buttons(&mut self, window_id: WindowId) {
        for button in self.input.pressed_buttons.drain() {
            let _ = self.ctrl_tx.send(ControlMessage::PointerButton {
                window_id,
                button,
                pressed: false,
            });
        }
    }
}

impl SeatHandler for ClientApp {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.wl.seat_state
    }

    fn new_seat(&mut self, _: &Connection, qh: &QueueHandle<Self>, seat: wl_seat::WlSeat) {
        if self.input.seat.is_none() {
            self.input.seat = Some(seat.clone());
        }
        self.ensure_tablet_seat(qh, &seat);
    }

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if self.input.seat.is_none() {
            self.input.seat = Some(seat.clone());
        }
        self.ensure_tablet_seat(qh, &seat);
        if self.input.idle_notification.is_none() {
            if let Some(notifier) = &self.input.idle_notifier {
                self.input.idle_notification =
                    Some(notifier.get_idle_notification(USER_IDLE_AFTER_MS, &seat, qh, ()));
                let _ = self.ctrl_tx.send(ControlMessage::UserIdle { idle: false });
            }
        }
        if self.clipboard.device.is_none() {
            if let Some(mgr) = &self.clipboard.manager {
                self.clipboard.device = Some(mgr.get_data_device(qh, &seat));
            }
        }
        if self.clipboard.primary_device.is_none() {
            if let Some(mgr) = &self.clipboard.primary_manager {
                self.clipboard.primary_device = Some(mgr.get_selection_device(qh, &seat));
            }
        }
        if capability == Capability::Keyboard && self.input.keyboard.is_none() {
            self.input.text_input.add_seat(&seat, qh);
            // Held keys repeat here, at the local compositor's delay and rate, rather than
            // in the remote apps: there a release delayed by the network would make an app
            // repeat a key that was only tapped.
            if let Ok(kbd) = self.wl.seat_state.get_keyboard_with_repeat(
                qh,
                &seat,
                None,
                self.wl.loop_handle.clone(),
                Box::new(|app: &mut ClientApp, _, event: KeyEvent| {
                    let _ = app.ctrl_tx.send(ControlMessage::KeyRepeat {
                        window_id: app.input.focused_window_id,
                        keycode: event.raw_code,
                    });
                }),
            ) {
                self.input.keyboard = Some(kbd);
            }
        }
        if capability == Capability::Pointer && self.cursor.themed_pointer.is_none() {
            let cursor_surf = self.wl.compositor_state.create_surface(qh);
            if let Ok(tp) = self.wl.seat_state.get_pointer_with_theme::<_, ()>(
                qh,
                &seat,
                self.wl.shm.wl_shm(),
                cursor_surf,
                ThemeSpec::System,
            ) {
                self.cursor.themed_pointer = Some(tp);
            }
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard {
            if let Some(kbd) = self.input.keyboard.take() {
                kbd.release();
            }
            self.input.text_input.remove_seat();
        }
        if capability == Capability::Pointer {
            self.cursor.themed_pointer = None;
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl KeyboardHandler for ClientApp {
    fn enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        surface: &wl_surface::WlSurface,
        serial: u32,
        raw: &[u32],
        _: &[Keysym],
    ) {
        self.input.last_input_serial = serial;
        self.reassert_clipboard(serial);
        let surf_id = surface.id().protocol_id();
        if let Some(&window_id) = self.surface_to_remote.get(&surf_id) {
            self.input.focused_window_id = window_id;
            let _ = self.ctrl_tx.send(ControlMessage::KeyboardEnter {
                window_id,
                pressed_keys: raw.to_vec(),
            });
        }
    }

    fn leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        surface: &wl_surface::WlSurface,
        _: u32,
    ) {
        let window_id = self
            .surface_to_remote
            .get(&surface.id().protocol_id())
            .copied()
            .unwrap_or(self.input.focused_window_id);
        let _ = self
            .ctrl_tx
            .send(ControlMessage::KeyboardLeave { window_id });
        self.stats.shortcut.leave();
    }

    fn press_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        self.input.last_input_serial = serial;
        if self.stats.shortcut.press(event.raw_code) {
            stats::set_visible(!stats::visible());
            self.stats.drawn = None;
            return;
        }
        let _ = self.ctrl_tx.send(ControlMessage::KeyEvent {
            window_id: self.input.focused_window_id,
            keycode: event.raw_code,
            pressed: true,
        });
    }

    fn release_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        self.input.last_input_serial = serial;
        if self.stats.shortcut.release(event.raw_code) {
            return;
        }
        let _ = self.ctrl_tx.send(ControlMessage::KeyEvent {
            window_id: self.input.focused_window_id,
            keycode: event.raw_code,
            pressed: false,
        });
    }

    // From version 10 of wl_keyboard the compositor repeats held keys itself, and reports a rate
    // of 0 so that clients do not. Older ones use the `get_keyboard_with_repeat` callback.
    fn repeat_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        event: KeyEvent,
    ) {
        let _ = self.ctrl_tx.send(ControlMessage::KeyRepeat {
            window_id: self.input.focused_window_id,
            keycode: event.raw_code,
        });
    }

    fn update_modifiers(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        modifiers: Modifiers,
        _: RawModifiers,
        _: u32,
    ) {
        self.stats.shortcut.modifiers = modifiers.ctrl && modifiers.alt && modifiers.shift;
    }
}

impl TextInputHandler for ClientApp {
    fn text_input(&mut self) -> &mut TextInput {
        &mut self.input.text_input
    }

    fn window_of(&self, surface: &wl_surface::WlSurface) -> Option<WindowId> {
        let id = surface.id().protocol_id();
        self.surface_to_remote.get(&id).copied()
    }

    fn text_edited(&mut self, field_id: u32, edit: TextInputEdit) {
        let _ = self
            .ctrl_tx
            .send(ControlMessage::TextInputEdit { field_id, edit });
    }
}

impl PointerHandler for ClientApp {
    fn pointer_frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _pointer: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for event in events {
            let surf_id = event.surface.id().protocol_id();
            let Some(&window_id) = self.surface_to_remote.get(&surf_id) else {
                continue;
            };
            match event.kind {
                PointerEventKind::Enter { serial } => {
                    self.input.last_input_serial = serial;
                    self.cursor.enter_serial = serial;
                    self.input.pointer_window_id = window_id;
                    self.cursor.current = ActiveCursor::Named(CursorIcon::Default);
                    let resize_icon = self.windows.get(&window_id).and_then(|win| {
                        win.border_resize_edge(event.position.0, event.position.1)
                            .map(|(_, icon)| icon)
                    });
                    if let Some(icon) = resize_icon {
                        self.cursor.border_resize = true;
                        if let Some(tp) = &self.cursor.themed_pointer {
                            let _ = tp.set_cursor(&self.wl.conn, icon);
                        }
                    } else {
                        self.cursor.border_resize = false;
                        self.apply_active_cursor();
                    }
                    let _ = self.ctrl_tx.send(ControlMessage::PointerMotion {
                        window_id,
                        x: event.position.0,
                        y: event.position.1,
                    });
                }
                PointerEventKind::Motion { .. } => {
                    self.input.pointer_window_id = window_id;
                    // With a button held (a drag in the remote app, which reports positions
                    // outside the window too) the edges are not for resizing.
                    let resize_icon = self
                        .windows
                        .get(&window_id)
                        .filter(|_| self.input.pressed_buttons.is_empty())
                        .and_then(|win| {
                            win.border_resize_edge(event.position.0, event.position.1)
                                .map(|(_, icon)| icon)
                        });
                    if let Some(icon) = resize_icon {
                        self.cursor.border_resize = true;
                        if let Some(tp) = &self.cursor.themed_pointer {
                            let _ = tp.set_cursor(&self.wl.conn, icon);
                        }
                    } else if self.cursor.border_resize {
                        self.cursor.border_resize = false;
                        self.apply_active_cursor();
                    }
                    let _ = self.ctrl_tx.send(ControlMessage::PointerMotion {
                        window_id,
                        x: event.position.0,
                        y: event.position.1,
                    });
                }
                PointerEventKind::Press { button, serial, .. } => {
                    self.input.last_button_serial = serial;
                    self.input.last_input_serial = serial;
                    self.input.focused_window_id = window_id;
                    if button == BTN_LEFT {
                        if let (Some(seat), Some(win)) =
                            (&self.input.seat, self.windows.get(&window_id))
                        {
                            if let Some((edge, _)) =
                                win.border_resize_edge(event.position.0, event.position.1)
                            {
                                win.window.resize(seat, serial, edge);
                                continue;
                            }
                        }
                    }
                    self.input.pressed_buttons.insert(button);
                    let _ = self.ctrl_tx.send(ControlMessage::PointerMotion {
                        window_id,
                        x: event.position.0,
                        y: event.position.1,
                    });
                    let _ = self.ctrl_tx.send(ControlMessage::PointerButton {
                        window_id,
                        button,
                        pressed: true,
                    });
                }
                PointerEventKind::Release { button, serial, .. } => {
                    self.input.last_input_serial = serial;
                    self.input.pressed_buttons.remove(&button);
                    let _ = self.ctrl_tx.send(ControlMessage::PointerButton {
                        window_id,
                        button,
                        pressed: false,
                    });
                }
                PointerEventKind::Axis {
                    time,
                    horizontal,
                    vertical,
                    source,
                } => {
                    let dx = if horizontal.absolute != 0.0 {
                        horizontal.absolute
                    } else {
                        horizontal.discrete as f64 * 15.0
                    };
                    let dy = if vertical.absolute != 0.0 {
                        vertical.absolute
                    } else {
                        vertical.discrete as f64 * 15.0
                    };
                    let source = source.and_then(|s| match s {
                        wl_pointer::AxisSource::Wheel => Some(ScrollSource::Wheel),
                        wl_pointer::AxisSource::Finger => Some(ScrollSource::Finger),
                        wl_pointer::AxisSource::Continuous => Some(ScrollSource::Continuous),
                        wl_pointer::AxisSource::WheelTilt => Some(ScrollSource::WheelTilt),
                        _ => None,
                    });
                    // Older compositors count whole steps only.
                    let steps = |a: &AxisScroll| match a.value120 {
                        0 => a.discrete.saturating_mul(120),
                        v => v,
                    };
                    let v120 = (steps(&horizontal), steps(&vertical));
                    let stop = (horizontal.stop, vertical.stop);
                    tracing::debug!(
                        window_id,
                        time,
                        dx,
                        dy,
                        ?source,
                        ?v120,
                        ?stop,
                        "scroll input"
                    );
                    if dx != 0.0 || dy != 0.0 || stop.0 || stop.1 {
                        let _ = self.ctrl_tx.send(ControlMessage::PointerAxis {
                            window_id,
                            dx,
                            dy,
                            source,
                            v120,
                            stop,
                        });
                    }
                }
                PointerEventKind::Leave { .. } => {
                    self.cursor.border_resize = false;
                    self.cursor.current = ActiveCursor::Named(CursorIcon::Default);
                    if self.drags.outgoing.is_some() {
                        // Starting our drag took the pointer; the button stays held in the
                        // session's drag, which the data device events now move.
                        continue;
                    }
                    self.release_pressed_buttons(window_id);
                    let _ = self
                        .ctrl_tx
                        .send(ControlMessage::PointerLeave { window_id });
                }
            }
        }
    }
}

impl Dispatch2<ExtIdleNotificationV1, ClientApp> for () {
    fn event(
        &self,
        app: &mut ClientApp,
        _proxy: &ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        let idle = match event {
            ext_idle_notification_v1::Event::Idled => true,
            ext_idle_notification_v1::Event::Resumed => false,
            _ => return,
        };
        let _ = app.ctrl_tx.send(ControlMessage::UserIdle { idle });
    }
}
