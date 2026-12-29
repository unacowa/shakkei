//! What the rest of the server asks of the compositor.

use std::os::unix::io::OwnedFd;

use oriel_proto::selection::ReceivedClipboard;
use oriel_proto::text_input::TextInputEdit;
use oriel_proto::{
    config, LaunchState, TabletToolFrame, TabletToolType, WindowId, WINDOW_LAUNCH_ID_BASE,
};
use smithay::backend::input::{ButtonState, InputTime, KeyState};
use smithay::input::keyboard::{FilterResult, Keycode};
use smithay::input::pointer::{ButtonEvent, MotionEvent};
use smithay::utils::SERIAL_COUNTER;
use smithay::wayland::seat::WaylandFocus;
use smithay::wayland::selection::primary_selection::set_primary_selection;
use smithay::wayland::selection::SelectionTarget;
use tracing::{debug, info};

use crate::text_input::TextInputHandler;

use super::activation::WindowInfo;
use super::drag::{DragData, HostDragSource};
use super::events::{CompositorEvent, SelectionFetcher};
use super::input::{scroll_frame, BTN_LEFT};
use super::keyboard::{clear_keyboard_focus_and_keys, repeat_held_key, sync_keyboard_enter};
use super::scale::sanitize_scale;
use super::selection::{HostClipboard, SelectionOwner};
use super::AppState;

/// Commands sent from the QUIC server loop to the headless compositor.
#[derive(Debug)]
pub enum CompositorCommand {
    /// A session app's selection was read, on another thread: the event that tells it.
    SelectionRead(CompositorEvent),
    /// The session (its settings portal, its announcement to the services) is up, so the
    /// initial command can launch without racing the portals it reads settings from.
    SessionReady,
    ConfigureWindow {
        window_id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
        maximized: bool,
        fullscreen: bool,
        activated: bool,
        tiled: bool,
        resizing: bool,
    },
    SetDisplayScale {
        scale_factor: f64,
    },
    /// Whether frames an app renders above its window's display scale (an integer-scale app on
    /// a fractional-scale display) are box-downscaled to that scale before streaming.
    SetServerDownscale {
        enabled: bool,
    },
    /// See [`oriel_proto::ControlMessage::UserIdle`].
    SetUserIdle {
        idle: bool,
    },
    CloseWindow {
        window_id: WindowId,
    },
    PointerMotion {
        window_id: WindowId,
        x: f64,
        y: f64,
    },
    PointerLeave {
        window_id: WindowId,
    },
    TabletAdded {
        tablet_id: u32,
        name: String,
        usb_id: Option<(u32, u32)>,
        path: Option<String>,
    },
    TabletRemoved {
        tablet_id: u32,
    },
    TabletToolAdded {
        tool_id: u32,
        tool_type: TabletToolType,
        hardware_serial: u64,
        hardware_id_wacom: u64,
        capabilities: u32,
    },
    TabletToolRemoved {
        tool_id: u32,
    },
    TabletToolFrame(TabletToolFrame),
    PointerButton {
        window_id: WindowId,
        button: u32,
        pressed: bool,
    },
    PointerAxis {
        window_id: WindowId,
        dx: f64,
        dy: f64,
        source: Option<oriel_proto::ScrollSource>,
        v120: (i32, i32),
        stop: (bool, bool),
    },
    KeyEvent {
        window_id: WindowId,
        keycode: u32,
        pressed: bool,
    },
    /// The client auto-repeated held key `keycode` (see `ControlMessage::KeyRepeat`).
    KeyRepeat {
        window_id: WindowId,
        keycode: u32,
    },
    KeyboardEnter {
        window_id: WindowId,
        pressed_keys: Vec<u32>,
    },
    KeyboardLeave {
        window_id: WindowId,
    },
    /// See [`oriel_proto::ControlMessage::TextInputEdit`].
    TextInputEdit {
        field_id: u32,
        edit: TextInputEdit,
    },
    /// The client's clipboard changed; types not held locally are fetched with `fetch`.
    SetClipboard {
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
    },
    /// The client pastes type `mime` of the session selection `offer_id`: have its owner
    /// write it to `fd` (dropped unanswered when the offer is no longer current).
    ReadSelection {
        offer_id: u64,
        mime: String,
        fd: OwnedFd,
        /// Whether the offer is still current (otherwise `fd` is dropped unanswered).
        found: tokio::sync::oneshot::Sender<bool>,
    },
    /// A client drag entered remote window `window_id` at surface-local `x`/`y`; types not
    /// held locally are fetched with `fetch`.
    DragStart {
        window_id: WindowId,
        x: f64,
        y: f64,
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
    },
    DragMotion {
        window_id: WindowId,
        x: f64,
        y: f64,
    },
    DragLeave,
    DragDrop,
    /// The client's continuation of a session app's drag left the remote windows.
    OutgoingDragLeave,
    /// The client's continuation of a session app's drag ended outside the remote windows.
    OutgoingDragEnd,
    /// The client's primary selection changed; its text is fetched with `fetch`.
    SetPrimarySelection {
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
    },
    LaunchApp {
        launch_id: u64,
        name: Option<String>,
        exec: String,
    },
    TerminateApp {
        launch_id: u64,
        force: bool,
    },
    /// Reply with the open windows, for `oriel-server windows`.
    ListWindows {
        reply: tokio::sync::oneshot::Sender<Vec<WindowInfo>>,
    },
    AppExited {
        launch_id: u64,
        code: i32,
    },
    /// Reply with the events that describe the current session state (see
    /// `snapshot_events`) and emit [`CompositorEvent::SnapshotTaken`] on the event stream.
    Snapshot {
        sync_id: u64,
        reply: tokio::sync::oneshot::Sender<Vec<CompositorEvent>>,
    },
    /// Reply with the events needed to re-create and paint a single announced window
    /// (and any of its open popups) when a client reattaches it.
    SnapshotWindow {
        window_id: WindowId,
        reply: tokio::sync::oneshot::Sender<Vec<CompositorEvent>>,
    },
    /// Release every held pointer button and key and clear keyboard focus, e.g. when the
    /// client that was driving input goes away mid-press.
    ReleaseInput,
    /// The user clicked notification action `action_key` posted by process `pid`, and the
    /// client's desktop issued `local_token` for raising its window. Replies with the
    /// session token to hand the app (see [`PendingClick`]).
    NotificationClicked {
        pid: Option<u32>,
        default_action: bool,
        local_token: String,
        reply: tokio::sync::oneshot::Sender<String>,
    },
    /// The app received the click with `session_token`: start waiting for it to activate a
    /// window (see [`CLICK_FALLBACK_DELAY`]).
    NotificationActionDelivered {
        session_token: String,
    },
}

impl CompositorCommand {
    /// Whether the user caused this command with an input device, so they are not idle.
    fn is_user_input(&self) -> bool {
        matches!(
            self,
            Self::PointerMotion { .. }
                | Self::PointerButton { .. }
                | Self::PointerAxis { .. }
                | Self::TabletToolFrame(_)
                | Self::KeyEvent { .. }
                | Self::KeyRepeat { .. }
                | Self::TextInputEdit { .. }
                | Self::DragStart { .. }
                | Self::DragMotion { .. }
                | Self::DragDrop
        )
    }
}

impl AppState {
    pub(super) fn handle_command(&mut self, cmd: CompositorCommand) {
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        if cmd.is_user_input() {
            if let Some(idle) = &mut self.idle_notifier_state {
                idle.notify_activity(&self.seat);
            }
        }
        match cmd {
            CompositorCommand::ConfigureWindow {
                window_id,
                width,
                height,
                scale_factor,
                maximized,
                fullscreen,
                activated,
                tiled,
                resizing,
            } => self.configure_window(
                serial,
                window_id,
                width,
                height,
                scale_factor,
                maximized,
                fullscreen,
                activated,
                tiled,
                resizing,
            ),
            CompositorCommand::SessionReady => {
                self.initial_session_ready = true;
                self.maybe_launch_initial_command();
            }
            CompositorCommand::SetDisplayScale { scale_factor } => {
                let scale = sanitize_scale(scale_factor);
                if (self.display_scale - scale).abs() > 0.005 {
                    debug!(
                        old = self.display_scale,
                        new = scale,
                        "updating session display scale"
                    );
                    self.display_scale = scale;
                    self.update_output_and_xwayland_scale();
                }
            }
            // Nobody counts as idle while the user is active on the client's computer; the
            // idle time then starts over from the moment they stopped.
            CompositorCommand::SetUserIdle { idle } => {
                if let Some(state) = &mut self.idle_notifier_state {
                    state.set_is_inhibited(!idle && config::get().presence.follows_client());
                }
            }
            CompositorCommand::SetServerDownscale { enabled } => {
                if self.downscale_hidpi != enabled {
                    info!(enabled, "server-side HiDPI frame downscaling changed");
                    self.downscale_hidpi = enabled;
                    self.recomposite_all();
                }
            }
            CompositorCommand::CloseWindow { window_id } => {
                debug!(window_id, "CloseWindow command received from client");
                if let Some(tracked) = self.windows.get(&window_id) {
                    if let Some(toplevel) = tracked.window.toplevel() {
                        toplevel.send_close();
                    }
                } else if let Some(popup) = self.popup_windows.get(&window_id) {
                    popup.surface.send_popup_done();
                } else if let Some(xwin) = self.x11_windows.get(&window_id) {
                    let _ = xwin.surface.close();
                } else if let Some(xpop) = self.x11_popups.get(&window_id) {
                    let _ = xpop.surface.close();
                }
            }
            CompositorCommand::PointerMotion { .. }
            | CompositorCommand::PointerButton { .. }
            | CompositorCommand::PointerAxis { .. }
                if self.outgoing_drag_ending() => {}
            CompositorCommand::PointerMotion { window_id, x, y }
                if self.x11_drag_settling.is_some() =>
            {
                // See `settle_x11_drag`; replayed by `resume_x11_drag`.
                self.focused_window_id = window_id;
                self.last_pointer_motion = Some((window_id, x, y));
            }
            CompositorCommand::PointerMotion { window_id, x, y } => {
                self.focused_window_id = window_id;
                self.last_pointer_motion = Some((window_id, x, y));
                if let Some(drag) = self.outgoing_drag.as_mut() {
                    // Back over a remote window.
                    drag.outside = false;
                }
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
                }
            }
            CompositorCommand::DragStart {
                window_id,
                x,
                y,
                clip,
                fetch,
            } => {
                let source = HostDragSource::new(clip, fetch, self.event_tx.clone());
                self.start_host_drag(window_id, x, y, source, serial, time_ms);
            }
            CompositorCommand::DragMotion { window_id, x, y } => {
                if self.host_drag_active() {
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
                    }
                }
            }
            CompositorCommand::DragLeave => self.cancel_host_drag(serial, time_ms),
            CompositorCommand::OutgoingDragLeave => self.outgoing_drag_left(serial, time_ms),
            CompositorCommand::OutgoingDragEnd => self.end_outgoing_drag(serial, time_ms),
            CompositorCommand::DragDrop => {
                if self.host_drag_active() {
                    if let Some(pointer) = self.seat.get_pointer() {
                        // The drag grab drops once no button is held.
                        pointer.button(
                            self,
                            &ButtonEvent {
                                serial,
                                time: InputTime::from_millis(time_ms),
                                button: BTN_LEFT,
                                state: ButtonState::Released,
                            },
                        );
                        pointer.frame(self);
                    }
                }
            }
            CompositorCommand::PointerLeave { window_id } => {
                if let Some(pointer) = self.seat.get_pointer() {
                    // Ignore a stale leave if the pointer already entered another window.
                    let owner = pointer
                        .current_focus()
                        .and_then(|f| self.window_for_surface(&*f.wl_surface()?));
                    if owner == Some(window_id) {
                        let location = pointer.current_location();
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
                    }
                }
            }
            CompositorCommand::PointerButton {
                window_id,
                button,
                pressed,
            } => self.pointer_button(serial, time_ms, window_id, button, pressed),
            CompositorCommand::TabletAdded {
                tablet_id,
                name,
                usb_id,
                path,
            } => self.handle_tablet_added(tablet_id, name, usb_id, path),
            CompositorCommand::TabletRemoved { tablet_id } => self.handle_tablet_removed(tablet_id),
            CompositorCommand::TabletToolAdded {
                tool_id,
                tool_type,
                hardware_serial,
                hardware_id_wacom,
                capabilities,
            } => self.handle_tablet_tool_added(
                tool_id,
                tool_type,
                hardware_serial,
                hardware_id_wacom,
                capabilities,
            ),
            CompositorCommand::TabletToolRemoved { tool_id } => {
                self.handle_tablet_tool_removed(tool_id, serial, time_ms)
            }
            CompositorCommand::TabletToolFrame(frame) => {
                self.handle_tablet_tool_frame(frame, serial, time_ms)
            }
            CompositorCommand::PointerAxis {
                window_id,
                dx,
                dy,
                source,
                v120,
                stop,
            } => {
                self.focused_window_id = window_id;
                debug!(window_id, dx, dy, ?source, ?v120, ?stop, "scroll input");
                if let Some(pointer) = self.seat.get_pointer() {
                    let time = InputTime::from_millis(time_ms);
                    pointer.axis(self, scroll_frame(time, (dx, dy), source, v120, stop));
                    pointer.frame(self);
                }
            }
            CompositorCommand::KeyEvent {
                window_id,
                keycode,
                pressed,
            } => {
                self.focused_window_id = window_id;
                if let Some(keyboard) = self.seat.get_keyboard() {
                    if let Some(target) = self.keyboard_focus_target_for_window(window_id) {
                        if keyboard.current_focus().as_ref() != Some(&target) {
                            keyboard.set_focus(self, Some(target), serial);
                        }
                    }
                    let state = if pressed {
                        KeyState::Pressed
                    } else {
                        KeyState::Released
                    };
                    let xkb_keycode = Keycode::from(keycode.saturating_add(8));
                    // Guard against duplicate presses that would double-increment XKB modifier refcounts.
                    if pressed && keyboard.pressed_keys().contains(&xkb_keycode) {
                        return;
                    }
                    keyboard.input::<(), _>(
                        self,
                        xkb_keycode,
                        state,
                        serial,
                        InputTime::from_millis(time_ms),
                        |_, _, _| FilterResult::Forward,
                    );
                }
            }
            CompositorCommand::KeyRepeat { window_id, keycode } => {
                if let Some(keyboard) = self.seat.get_keyboard() {
                    // Only repeat into the window the key was pressed in; after a focus
                    // change the key is no longer held there.
                    let focus_matches = match (
                        keyboard.current_focus(),
                        self.keyboard_focus_target_for_window(window_id),
                    ) {
                        (Some(curr), Some(t)) => curr == t,
                        _ => false,
                    };
                    if focus_matches {
                        repeat_held_key(self, &keyboard, keycode, time_ms);
                    }
                }
            }
            CompositorCommand::KeyboardEnter {
                window_id,
                pressed_keys,
            } => {
                self.focused_window_id = window_id;
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = self.keyboard_focus_target_for_window(window_id);
                    sync_keyboard_enter(self, &keyboard, target, &pressed_keys, serial, time_ms);
                }
                // The client forgot the field, or never knew it, and the focus may not have
                // moved here.
                self.sent_text_field = None;
                self.text_field_changed();
            }
            CompositorCommand::KeyboardLeave { window_id } => {
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = self.keyboard_focus_target_for_window(window_id);
                    let focus_matches = match (keyboard.current_focus(), target.as_ref()) {
                        (Some(curr), Some(t)) => curr == *t,
                        (_, None) => self.focused_window_id == window_id,
                        (None, Some(_)) => true,
                    };
                    if focus_matches {
                        clear_keyboard_focus_and_keys(self, &keyboard, serial, time_ms);
                    }
                }
            }
            CompositorCommand::TextInputEdit { field_id, edit } => {
                self.text_inputs.edit(field_id, edit);
            }
            CompositorCommand::SelectionRead(event) => {
                if self.is_current_selection(&event) {
                    let sent = match &event {
                        CompositorEvent::ClipboardOffer { .. } => &mut self.sent_clipboard,
                        _ => &mut self.sent_primary,
                    };
                    *sent = Some(event.clone());
                    let _ = self.event_tx.send(event);
                }
            }
            CompositorCommand::SetClipboard { clip, fetch } => {
                self.set_host_clipboard(HostClipboard { clip, fetch });
            }
            CompositorCommand::ReadSelection {
                offer_id,
                mime,
                fd,
                found,
            } => {
                if self.owned_clipboard_offer == Some(offer_id) {
                    let _ = found.send(true);
                    self.request_owned_clipboard(mime, fd);
                } else if let Some(drag) = self
                    .outgoing_drag
                    .as_ref()
                    .filter(|d| d.offer_id == offer_id)
                {
                    let _ = found.send(true);
                    match &drag.data {
                        DragData::Source(source) => source.send(&mime, fd),
                        DragData::X11(requests) => {
                            let _ = requests.send((mime, fd));
                        }
                    }
                    let _ = self.display_handle.flush_clients();
                } else {
                    let _ = found.send(false);
                }
            }
            CompositorCommand::SetPrimarySelection { clip, fetch } => {
                let mimes = clip.mime_types();
                self.primary_serial += 1;
                self.primary_owner = SelectionOwner::RemoteHost;
                self.primary_data = Some(HostClipboard { clip, fetch });
                set_primary_selection(&self.display_handle, &self.seat, mimes.clone(), ());
                if let Some(xwm) = self.xwm.as_mut() {
                    let _ = xwm.new_selection(SelectionTarget::Primary, Some(mimes));
                }
            }
            CompositorCommand::LaunchApp {
                launch_id,
                name,
                exec,
            } => self.launch_app(launch_id, name, exec),
            CompositorCommand::ListWindows { reply } => {
                let _ = reply.send(self.list_windows());
            }
            CompositorCommand::TerminateApp { launch_id, force } => {
                if launch_id >= WINDOW_LAUNCH_ID_BASE {
                    let wid = launch_id & !WINDOW_LAUNCH_ID_BASE;
                    if let Some(tracked) = self.windows.get(&wid) {
                        if let Some(toplevel) = tracked.window.toplevel() {
                            toplevel.send_close();
                        }
                    } else if let Some(xwin) = self.x11_windows.get(&wid) {
                        let _ = xwin.surface.close();
                    }
                } else if let Some(app) = self.launched_apps.get(&launch_id) {
                    if !matches!(app.state, LaunchState::Exited(_)) && app.pgid > 0 {
                        let sig = if force { libc::SIGKILL } else { libc::SIGTERM };
                        unsafe {
                            libc::kill(-app.pgid, sig);
                        }
                    }
                }
            }
            CompositorCommand::AppExited { launch_id, code } => self.app_exited(launch_id, code),
            CompositorCommand::Snapshot { sync_id, reply } => {
                // The marker goes out on the shared event stream at the exact point the
                // snapshot is taken, so the requesting connection can tell which streamed
                // events are older than the snapshot.
                let events = self.snapshot_events();
                let _ = self
                    .event_tx
                    .send(CompositorEvent::SnapshotTaken { sync_id });
                let _ = reply.send(events);
            }
            CompositorCommand::SnapshotWindow { window_id, reply } => {
                let events = self.ledger.snapshot_of(window_id);
                let _ = reply.send(events.into_iter().map(Into::into).collect());
            }
            CompositorCommand::NotificationClicked {
                pid,
                default_action,
                local_token,
                reply,
            } => {
                let token = self.begin_notification_click(pid, default_action, local_token);
                let _ = reply.send(token);
            }
            CompositorCommand::NotificationActionDelivered { session_token } => {
                self.schedule_click_fallback(session_token);
            }
            CompositorCommand::ReleaseInput => {
                if let Some(state) = &mut self.idle_notifier_state {
                    state.set_is_inhibited(false);
                }
                self.release_all_tablets_and_tools(serial, time_ms);
                if let Some(pointer) = self.seat.get_pointer() {
                    let held: Vec<u32> = self.pressed_buttons.drain().collect();
                    for button in held {
                        pointer.button(
                            self,
                            &ButtonEvent {
                                button,
                                state: smithay::backend::input::ButtonState::Released,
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_input_from_the_user_counts_as_activity() {
        for cmd in [
            CompositorCommand::PointerMotion {
                window_id: 1,
                x: 0.0,
                y: 0.0,
            },
            CompositorCommand::KeyEvent {
                window_id: 1,
                keycode: 30,
                pressed: true,
            },
            CompositorCommand::DragDrop,
        ] {
            assert!(cmd.is_user_input(), "{cmd:?}");
        }
        // Sent by the client or the server on its own, also while the user is away.
        for cmd in [
            CompositorCommand::SessionReady,
            CompositorCommand::SetDisplayScale { scale_factor: 1.5 },
            CompositorCommand::SetUserIdle { idle: false },
            CompositorCommand::PointerLeave { window_id: 1 },
            CompositorCommand::KeyboardLeave { window_id: 1 },
            CompositorCommand::ReleaseInput,
        ] {
            assert!(!cmd.is_user_input(), "{cmd:?}");
        }
    }
}
