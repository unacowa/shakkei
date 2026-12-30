//! The size and state the host compositor gives the windows, on their way to the server.

use std::time::{Duration, Instant};

use shakkei_proto::ControlMessage;
use smithay_client_toolkit::shell::{
    xdg::{
        popup::{Popup, PopupConfigure, PopupHandler},
        window::{Window, WindowConfigure, WindowHandler},
    },
    WaylandSurface,
};
use tracing::debug;
use wayland_client::{Connection, Proxy, QueueHandle};

use super::ClientApp;

/// Minimum interval between intermediate resize `WindowConfigured` messages during a drag (~30 Hz).
const MIN_INTERVAL: Duration = Duration::from_millis(33);

/// Safety ceiling for holding a deferred resize configure while waiting for a previous resize frame.
const MAX_WAIT: Duration = Duration::from_millis(120);

/// When the server hears of a window's sizes while the window is being resized: no more often
/// than the app draws them.
#[derive(Default)]
pub(super) struct ConfigurePace {
    last_sent: Option<Instant>,
    awaiting_frame: bool,
    /// The newest `WindowConfigured` that waits for its time.
    deferred: Option<ControlMessage>,
}

impl ConfigurePace {
    fn since_last(&self, now: Instant) -> Duration {
        self.last_sent
            .map_or(MAX_WAIT, |t| now.saturating_duration_since(t))
    }

    /// The window has a new configuration, which is `urgent` or just another size. Returns
    /// `msg` if the server is to hear of it now.
    fn configured(
        &mut self,
        msg: ControlMessage,
        now: Instant,
        urgent: bool,
        resizing: bool,
    ) -> Option<ControlMessage> {
        if !urgent && (self.awaiting_frame || self.since_last(now) < MIN_INTERVAL) {
            self.deferred = Some(msg);
            return None;
        }
        self.sent(now);
        self.awaiting_frame = resizing;
        Some(msg)
    }

    /// The server was told of the window's configuration in another way.
    pub(super) fn sent(&mut self, now: Instant) {
        self.deferred = None;
        self.last_sent = Some(now);
    }

    /// The message to send now, if one has waited long enough.
    fn due(&mut self, now: Instant, resizing: bool) -> Option<ControlMessage> {
        let since = self.since_last(now);
        if since < MAX_WAIT && (self.awaiting_frame || since < MIN_INTERVAL) {
            return None;
        }
        let msg = self.deferred.take()?;
        self.last_sent = Some(now);
        self.awaiting_frame = resizing;
        Some(msg)
    }

    /// The app has drawn. Returns the message to send now, if any.
    pub(super) fn frame_shown(&mut self, now: Instant, resizing: bool) -> Option<ControlMessage> {
        self.awaiting_frame = false;
        self.due(now, resizing)
    }

    /// Nobody is there to hear what waits.
    pub(super) fn forget(&mut self) {
        self.deferred = None;
        self.awaiting_frame = false;
    }
}

impl ClientApp {
    pub(super) fn flush_pending_resizes(&mut self) {
        let now = Instant::now();
        for win in self.windows.values_mut() {
            if let Some(msg) = win.pace.due(now, win.resizing) {
                let _ = self.ctrl_tx.send(msg);
            }
        }
    }
}

impl WindowHandler for ClientApp {
    fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, window: &Window) {
        let surf_id = window.wl_surface().id().protocol_id();
        if let Some(&window_id) = self.surface_to_remote.get(&surf_id) {
            if self.keep.lost {
                // Out of the way for now. It comes back with the connection if the app runs on.
                self.close_locally([window_id]);
                return;
            }
            let _ = self
                .ctrl_tx
                .send(ControlMessage::WindowClosed { window_id });
        }
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        window: &Window,
        configure: WindowConfigure,
        _serial: u32,
    ) {
        let surf_id = window.wl_surface().id().protocol_id();
        let Some(&window_id) = self.surface_to_remote.get(&surf_id) else {
            return;
        };
        let Some(win) = self.windows.get_mut(&window_id) else {
            return;
        };

        let maximized = configure.is_maximized();
        let fullscreen = configure.is_fullscreen();
        let activated = configure.is_activated();
        let tiled = configure.is_tiled();
        let dictated = win.maximized || win.fullscreen || win.tiled;
        let (new_w, new_h) = match configure.new_size {
            (Some(w), Some(h)) => (w.get(), h.get()),
            // Only the app knows the size it had before.
            _ if dictated && !(maximized || fullscreen || tiled) => (0, 0),
            (w, h) => (
                w.map_or(win.width, |v| v.get()),
                h.map_or(win.height, |v| v.get()),
            ),
        };
        let resizing = configure.is_resizing();

        let old_size = (win.width, win.height);
        let size_changed = new_w != win.width || new_h != win.height;
        let non_size_changed = maximized != win.maximized
            || fullscreen != win.fullscreen
            || activated != win.activated
            || tiled != win.tiled
            || resizing != win.resizing;

        win.width = new_w;
        win.height = new_h;
        win.maximized = maximized;
        win.fullscreen = fullscreen;
        win.activated = activated;
        win.tiled = tiled;
        win.resizing = resizing;

        let first = !win.configured;
        win.configured = true;
        if !first && size_changed {
            win.pending_resize_prev = Some((old_size, Instant::now()));
        }

        let frame = win.pending_frame.take();
        if let Some(frame) = &frame {
            win.show(frame, &self.wl, self.gpu_buffers.as_mut());
        } else if first {
            win.show_blank(&self.wl, self.gpu_buffers.as_mut());
        } else {
            win.obey_geometry();
            // Only a commit makes the acknowledged state the window's. A new size waits for its
            // picture, and so does a tinted one: see `ClientApp::tint`.
            if !size_changed && win.pending_resize_prev.is_none() {
                win.window.commit();
            }
        }

        if non_size_changed || size_changed || first {
            let msg = win.configured_message(window_id);
            let urgent = first || non_size_changed;
            let redraws = size_changed && resizing;
            if let Some(msg) = win.pace.configured(msg, Instant::now(), urgent, redraws) {
                debug!(
                    window_id,
                    new_w,
                    new_h,
                    scale_factor = win.effective_scale,
                    maximized,
                    fullscreen,
                    activated,
                    tiled,
                    resizing,
                    "host configure -> WindowConfigured"
                );
                let _ = self.ctrl_tx.send(msg);
            }
        }
        if first {
            // Mapped now: dialogs waiting for this window can be attached to it.
            self.apply_waiting_dialog_parents();
        }
    }
}

impl PopupHandler for ClientApp {
    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        popup: &Popup,
        _config: PopupConfigure,
    ) {
        let surf_id = popup.wl_surface().id().protocol_id();
        let Some(&window_id) = self.surface_to_remote.get(&surf_id) else {
            return;
        };
        let Some(rp) = self.popups.get_mut(&window_id) else {
            return;
        };
        rp.configured = true;
        if let Some(frame) = rp.pending_frame.take() {
            rp.show(&frame, &self.wl, self.gpu_buffers.as_mut());
        }
    }

    fn done(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, popup: &Popup) {
        let surf_id = popup.wl_surface().id().protocol_id();
        if let Some(window_id) = self.surface_to_remote.remove(&surf_id) {
            self.popups.remove(&window_id);
            let _ = self
                .ctrl_tx
                .send(ControlMessage::WindowClosed { window_id });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_go_out_no_faster_than_the_app_draws_them() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let msg = |window_id| ControlMessage::ResendWindow { window_id };
        let id = |msg: Option<ControlMessage>| match msg {
            Some(ControlMessage::ResendWindow { window_id }) => Some(window_id),
            _ => None,
        };
        let mut pace = ConfigurePace::default();
        assert_eq!(id(pace.configured(msg(1), at(0), false, true)), Some(1));
        // Not drawn yet, so the next sizes wait, and only the last of them counts.
        assert_eq!(id(pace.configured(msg(2), at(40), false, true)), None);
        assert_eq!(id(pace.configured(msg(3), at(50), false, true)), None);
        assert_eq!(id(pace.due(at(60), true)), None);
        assert_eq!(id(pace.frame_shown(at(70), true)), Some(3));
        // Drawn at once, but the last message is too fresh.
        assert_eq!(id(pace.frame_shown(at(75), true)), None);
        assert_eq!(id(pace.configured(msg(4), at(80), false, true)), None);
        assert_eq!(id(pace.due(at(102), true)), None);
        assert_eq!(id(pace.due(at(103), true)), Some(4));
        // An app that does not draw holds nothing up for ever.
        assert_eq!(id(pace.configured(msg(5), at(150), false, true)), None);
        assert_eq!(id(pace.due(at(222), true)), None);
        assert_eq!(id(pace.due(at(223), true)), Some(5));
        // Being maximized does not wait, and outdates what does.
        assert_eq!(id(pace.configured(msg(6), at(230), false, true)), None);
        assert_eq!(id(pace.configured(msg(7), at(231), true, false)), Some(7));
        assert_eq!(id(pace.due(at(999), false)), None);
    }
}
