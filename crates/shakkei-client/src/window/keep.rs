//! What the windows show and do while the connection is poor or lost, and how they are taken up
//! again by the next one (see [`crate::link`]).

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::collections::HashSet;
use std::time::{Duration, Instant};

use shakkei_proto::{ControlMessage, WindowId};
use smithay_client_toolkit::data_device_manager::data_device::DataDeviceHandler;
use smithay_client_toolkit::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay_client_toolkit::shell::WaylandSurface;
use tokio::sync::mpsc;

use crate::link::{Look, FIRST_WINDOW_WAIT, LOST, LOST_TITLE, POOR};

use super::drag::IncomingDragEvent;
use super::remote::RemoteWindow;
use super::{ClientApp, ClientUiEvent};

/// A clipboard offer this soon after connecting is the server repeating its last one.
const REPEATED_OFFER: Duration = Duration::from_secs(2);

/// How long an app whose window was resized meanwhile may take to draw it in its new size.
const NEW_SIZE_WAIT: Duration = Duration::from_secs(1);

pub(super) struct Keep {
    /// There is no connection: `ctrl_tx` leads nowhere, so that input is dropped.
    pub(super) lost: bool,
    unconfirmed: Option<Unconfirmed>,
    /// When the connection was made.
    connected_at: Instant,
}

impl Keep {
    pub(super) fn new() -> Self {
        Self {
            lost: false,
            unconfirmed: None,
            connected_at: Instant::now(),
        }
    }
}

/// Windows and popups from before the connection was lost, until the server names them again.
#[derive(Debug, Default, PartialEq)]
struct Unconfirmed {
    ids: HashSet<WindowId>,
    /// The server has named a window. It names all of them before the first
    /// [`ClientUiEvent::WindowParent`], of which it sends one for each.
    named_one: bool,
}

impl Unconfirmed {
    /// Follow the server's events. The windows and popups it no longer has, once that is known.
    fn heard(&mut self, event: &ClientUiEvent) -> Option<HashSet<WindowId>> {
        match event {
            ClientUiEvent::WindowCreated { window_id, .. }
            | ClientUiEvent::PopupCreated { window_id, .. } => {
                self.named_one = true;
                self.ids.remove(window_id);
                None
            }
            ClientUiEvent::WindowParent { .. } => Some(std::mem::take(&mut self.ids)),
            _ => None,
        }
    }
}

impl RemoteWindow {
    pub(super) fn show_title(&self, lost: bool) {
        let mark = if lost { LOST_TITLE } else { "" };
        self.window.set_title(format!("{}{mark}", self.title));
    }
}

impl ClientApp {
    /// Look at `event` before it is handled. `false` if it must not be.
    pub(super) fn keep_before(&mut self, event: &ClientUiEvent) -> bool {
        if self.keep.lost {
            if let ClientUiEvent::FrameReady { window_id } = event {
                // Decoded just before the connection was given up.
                self.latest_frames.take(*window_id);
                return false;
            }
        }
        if let ClientUiEvent::ClipboardOffer { .. } = event {
            // Nobody copies in the session without a client: what was copied here since the
            // last one is newer. Which of the two it is may only show at the next focus.
            self.clipboard.older = self.keep.connected_at.elapsed() < REPEATED_OFFER;
            return !(self.clipboard.older && self.clipboard.is_local());
        }
        if let Some(unconfirmed) = &mut self.keep.unconfirmed {
            let gone = unconfirmed.heard(event);
            if let ClientUiEvent::WindowCreated { window_id, .. }
            | ClientUiEvent::PopupCreated { window_id, .. } = event
            {
                self.show_again(*window_id);
            }
            if let Some(gone) = gone {
                self.keep.unconfirmed = None;
                self.close_locally(gone);
            }
        }
        true
    }

    /// The server still has this window or popup.
    fn show_again(&mut self, window_id: WindowId) {
        if let Some(win) = self.windows.get_mut(&window_id) {
            win.show_title(false);
            if let Some((size, since)) = &mut win.pending_resize_prev {
                // Drop the server's picture in the old size, and wait for the one in the new.
                *size = (win.geometry.width, win.geometry.height);
                *since = Instant::now() + NEW_SIZE_WAIT;
                let timer = Timer::from_duration(NEW_SIZE_WAIT);
                let _ = self.wl.loop_handle.insert_source(timer, move |_, _, app| {
                    app.give_up_new_size(window_id);
                    TimeoutAction::Drop
                });
                return;
            }
        }
        self.tint(window_id, None);
    }

    /// The app may not take the new size at all.
    fn give_up_new_size(&mut self, window_id: WindowId) {
        let waiting = self
            .windows
            .get_mut(&window_id)
            .filter(|win| !self.keep.lost && win.shm_buffers.is_tinted());
        if let Some(win) = waiting {
            win.pending_resize_prev = None;
            self.tint(window_id, None);
            let _ = self
                .ctrl_tx
                .send(ControlMessage::ResendWindow { window_id });
        }
    }

    pub(super) fn link_poor(&mut self, poor: bool) {
        self.tint_all(poor.then_some(POOR));
    }

    pub(super) fn link_lost(&mut self) {
        // What is sent from now on is dropped, rather than delivered late.
        self.ctrl_tx = mpsc::unbounded_channel().0;
        self.keep = Keep {
            lost: true,
            ..Keep::new()
        };
        self.latest_frames.clear();
        // The server lets go of all keys and buttons.
        self.input.pressed_buttons.clear();
        // The user gets the pointer back. The server asks again if the app still wants it.
        self.constraints.clear();
        self.stats.shortcut.leave();
        self.end_incoming_drag(IncomingDragEvent::Leave);
        self.drags.finishing.clear();
        self.end_outgoing_drag();
        // Ends what the input method was composing. The server names the field again.
        self.input.text_input.set_field(0, None);
        // Nothing of a session that cannot be reached keeps the screen on.
        self.idle_inhibit.clear();
        self.tint_all(Some(LOST));
        for win in self.windows.values_mut() {
            win.pace.forget();
            win.show_title(true);
        }
    }

    /// Go on with a new connection. The windows stay as they are until the server names them.
    pub(super) fn link_restored(
        &mut self,
        ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
        same_server: bool,
    ) {
        self.ctrl_tx = ctrl_tx;
        self.keep.lost = false;
        let ids = self.windows.keys().chain(self.popups.keys()).copied();
        let ids: HashSet<WindowId> = ids.collect();
        if same_server {
            self.keep.unconfirmed = Some(Unconfirmed {
                ids,
                named_one: false,
            });
            let timer = Timer::from_duration(FIRST_WINDOW_WAIT);
            let _ = self.wl.loop_handle.insert_source(timer, |_, _, app| {
                if let Some(none) = app.keep.unconfirmed.take_if(|u| !u.named_one) {
                    app.close_locally(none.ids);
                }
                TimeoutAction::Drop
            });
        } else {
            self.close_locally(ids);
            self.latest_frames.forget_closed();
        }
        self.tell_server_everything();
    }

    /// What a server has heard from a client that has been connected all the time.
    fn tell_server_everything(&mut self) {
        self.keep.connected_at = Instant::now();
        self.scale.last_sent = 0.0;
        self.maybe_send_display_scale();
        if self.input.idle_notification.is_some() {
            let _ = self.ctrl_tx.send(ControlMessage::UserIdle { idle: false });
        }
        self.tablets.announce(&self.ctrl_tx);
        for (&window_id, win) in self.windows.iter().filter(|(_, w)| w.configured) {
            let _ = self.ctrl_tx.send(win.configured_message(window_id));
        }
        let focus = self.input.focused_window_id;
        if self.windows.get(&focus).is_some_and(|w| w.activated) {
            // Keys held since before count as released.
            let _ = self.ctrl_tx.send(ControlMessage::KeyboardEnter {
                window_id: focus,
                pressed_keys: Vec::new(),
            });
        }
        if self.clipboard.held.is_none() {
            // It may have changed in the meantime.
            if let Some(device) = self.clipboard.device.as_ref().map(|d| d.inner().clone()) {
                let (conn, qh) = (self.wl.conn.clone(), self.wl.qh.clone());
                DataDeviceHandler::selection(self, &conn, &qh, &device);
            }
        }
    }

    /// Close windows and popups here only.
    pub(super) fn close_locally(&mut self, ids: impl IntoIterator<Item = WindowId>) {
        for window_id in ids {
            self.handle_ui_event(ClientUiEvent::WindowClosed { window_id });
        }
    }

    fn tint_all(&mut self, look: Option<Look>) {
        let ids: Vec<WindowId> = self
            .windows
            .keys()
            .chain(self.popups.keys())
            .copied()
            .collect();
        for window_id in ids {
            self.tint(window_id, look);
        }
    }

    /// Show the last picture of a window or popup with `look`, or as it came.
    fn tint(&mut self, window_id: WindowId, look: Option<Look>) {
        let (surface, buffers) = if let Some(win) = self.windows.get_mut(&window_id) {
            if win.pending_resize_prev.is_some() {
                // The compositor takes the next picture for the answer to its new size, and
                // would move the window if it still had the old one.
                return;
            }
            (win.window.wl_surface().clone(), &mut win.shm_buffers)
        } else if let Some(popup) = self.popups.get_mut(&window_id) {
            (popup.popup.wl_surface().clone(), &mut popup.shm_buffers)
        } else {
            return;
        };
        // The scale and size set for that picture still hold.
        if buffers.tint(&surface, &self.wl.shm, &self.wl.qh, look) {
            surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
            surface.commit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(window_id: WindowId) -> ClientUiEvent {
        ClientUiEvent::WindowCreated {
            window_id,
            title: String::new(),
            app_id: String::new(),
            width: 1,
            height: 1,
            maximized: false,
            fullscreen: false,
            server_side_decoration: false,
        }
    }

    #[test]
    fn windows_the_server_does_not_name_again_are_gone() {
        let mut kept = Unconfirmed {
            ids: HashSet::from([1, 2, 3, 4]),
            named_one: false,
        };
        assert_eq!(kept.heard(&window(2)), None);
        // One opened in the meantime.
        assert_eq!(kept.heard(&window(9)), None);
        let popup = ClientUiEvent::PopupCreated {
            window_id: 4,
            parent_id: 2,
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
        assert_eq!(kept.heard(&popup), None);
        assert!(kept.named_one);
        let end = ClientUiEvent::WindowParent {
            window_id: 2,
            parent_id: None,
            modal: false,
        };
        assert_eq!(kept.heard(&end), Some(HashSet::from([1, 3])));
    }
}
