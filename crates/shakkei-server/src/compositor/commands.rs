//! What the rest of the server asks of the compositor.

use std::os::unix::io::OwnedFd;

use shakkei_proto::pointer::RelativeMotion;
use shakkei_proto::selection::ReceivedClipboard;
use shakkei_proto::text_input::TextInputEdit;
use shakkei_proto::{TabletToolFrame, TabletToolType, WindowId};
use smithay::backend::input::InputTime;
use smithay::utils::SERIAL_COUNTER;
use tracing::debug;

use super::activation::WindowInfo;
use super::drag::HostDragSource;
use super::events::{CompositorEvent, SelectionFetcher};
use super::input::scroll_frame;
use super::selection::HostClipboard;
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
    /// See [`shakkei_proto::ControlMessage::UserIdle`].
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
    /// See [`shakkei_proto::ControlMessage::PointerConstrained`].
    PointerConstrained {
        id: u32,
        active: bool,
    },
    RelativeMotion(RelativeMotion),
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
        source: Option<shakkei_proto::ScrollSource>,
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
    /// See [`shakkei_proto::ControlMessage::TextInputEdit`].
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
    /// See [`shakkei_proto::ControlMessage::LaunchApp`].
    LaunchApp {
        exec: String,
    },
    /// Reply with the open windows, for `shakkei-server windows`.
    ListWindows {
        reply: tokio::sync::oneshot::Sender<Vec<WindowInfo>>,
    },
    /// An app wants to see a window.
    Share(shakkei_desktop::share::Request),
    /// The launch with process group `pgid` exited.
    AppExited {
        pgid: i32,
    },
    /// Reply with the events that describe the current session state (see
    /// `snapshot_events`) and emit [`CompositorEvent::SnapshotTaken`] on the event stream.
    Snapshot {
        sync_id: u64,
        reply: tokio::sync::oneshot::Sender<Vec<CompositorEvent>>,
    },
    /// Reply with the picture of a window or popup, for a client that could not decode it.
    Picture {
        window_id: WindowId,
        reply: tokio::sync::oneshot::Sender<Option<CompositorEvent>>,
    },
    /// Release every held pointer button and key and clear keyboard focus, e.g. when the
    /// client that was driving input goes away mid-press.
    ReleaseInput,
    /// The server ends: stop, which takes the display from the apps still there.
    Stop,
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
                | Self::RelativeMotion(_)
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
        use CompositorCommand as C;
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        if cmd.is_user_input() {
            self.presence.user_did_something(&self.seat);
        }
        match cmd {
            C::ConfigureWindow {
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
            C::CloseWindow { window_id } => self.close_window(window_id),
            C::ListWindows { reply } => {
                let _ = reply.send(self.list_windows());
            }

            C::Share(request) => self.share_request(request),

            C::SetDisplayScale { scale_factor } => self.set_display_scale(scale_factor),
            C::SetServerDownscale { enabled } => self.set_server_downscale(enabled),

            // The session's drag is over for the client, which moves its own pointer now.
            C::PointerMotion { .. }
            | C::RelativeMotion(_)
            | C::PointerButton { .. }
            | C::PointerAxis { .. }
                if self.outgoing_drag_ending() => {}
            C::PointerMotion { window_id, x, y } => {
                self.pointer_motion(window_id, x, y, serial, time_ms);
            }
            C::PointerLeave { window_id } => self.pointer_leave(window_id, serial, time_ms),
            C::PointerConstrained { id, active } => self.pointer_constrained(id, active),
            C::RelativeMotion(motion) => self.relative_motion(motion),
            C::PointerButton {
                window_id,
                button,
                pressed,
            } => self.pointer_button(serial, time_ms, window_id, button, pressed),
            C::PointerAxis {
                window_id,
                dx,
                dy,
                source,
                v120,
                stop,
            } => {
                debug!(window_id, dx, dy, ?source, ?v120, ?stop, "scroll input");
                let time = InputTime::from_millis(time_ms);
                self.scroll(window_id, scroll_frame(time, (dx, dy), source, v120, stop));
            }
            C::ReleaseInput => self.release_input(serial, time_ms),
            C::SetUserIdle { idle } => self.presence.client_says_idle(idle),

            C::TabletAdded {
                tablet_id,
                name,
                usb_id,
                path,
            } => self.handle_tablet_added(tablet_id, name, usb_id, path),
            C::TabletRemoved { tablet_id } => self.handle_tablet_removed(tablet_id),
            C::TabletToolAdded {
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
            C::TabletToolRemoved { tool_id } => {
                self.handle_tablet_tool_removed(tool_id, serial, time_ms);
            }
            C::TabletToolFrame(frame) => self.handle_tablet_tool_frame(frame, serial, time_ms),

            C::KeyEvent {
                window_id,
                keycode,
                pressed,
            } => self.key_event(window_id, keycode, pressed, serial, time_ms),
            C::KeyRepeat { window_id, keycode } => self.key_repeat(window_id, keycode, time_ms),
            C::KeyboardEnter {
                window_id,
                pressed_keys,
            } => {
                self.keyboard_enter(window_id, &pressed_keys, serial, time_ms);
                self.tell_text_field_again();
            }
            C::KeyboardLeave { window_id } => self.keyboard_leave(window_id, serial, time_ms),
            C::TextInputEdit { field_id, edit } => self.edit_text_field(field_id, edit),

            C::SelectionRead(event) => self.selection_read(event),
            C::SetClipboard { clip, fetch } => {
                self.set_host_clipboard(HostClipboard { clip, fetch });
            }
            C::SetPrimarySelection { clip, fetch } => {
                self.set_host_primary(HostClipboard { clip, fetch });
            }
            C::ReadSelection {
                offer_id,
                mime,
                fd,
                found,
            } => {
                let _ = found.send(self.read_offer(offer_id, mime, fd));
            }

            C::DragStart {
                window_id,
                x,
                y,
                clip,
                fetch,
            } => {
                let source = HostDragSource::new(clip, fetch, self.event_tx.clone());
                self.start_host_drag(window_id, x, y, source, serial, time_ms);
            }
            C::DragMotion { window_id, x, y } => {
                self.move_host_drag(window_id, x, y, serial, time_ms);
            }
            C::DragLeave => self.cancel_host_drag(serial, time_ms),
            C::DragDrop => self.drop_host_drag(serial, time_ms),
            C::OutgoingDragLeave => self.outgoing_drag_left(serial, time_ms),
            C::OutgoingDragEnd => self.end_outgoing_drag(serial, time_ms),

            C::SessionReady => self.session_ready(),
            C::LaunchApp { exec } => self.launch_app(&exec),
            C::AppExited { pgid } => self.launches.exited(pgid),

            C::NotificationClicked {
                pid,
                default_action,
                local_token,
                reply,
            } => {
                let _ = reply.send(self.begin_notification_click(pid, default_action, local_token));
            }
            C::NotificationActionDelivered { session_token } => {
                self.schedule_click_fallback(session_token);
            }

            C::Stop => self.stopping = true,

            C::Snapshot { sync_id, reply } => {
                // The marker goes out on the shared event stream at the exact point the
                // snapshot is taken, so the requesting connection can tell which streamed
                // events are older than the snapshot.
                let events = self.snapshot_events();
                let _ = self
                    .event_tx
                    .send(CompositorEvent::SnapshotTaken { sync_id });
                let _ = reply.send(events);
            }
            C::Picture { window_id, reply } => {
                let _ = reply.send(self.ledger.picture_of(window_id).map(Into::into));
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
