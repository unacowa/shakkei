//! The size and state the host compositor gives the windows, on their way to the server.

use std::time::{Duration, Instant};

use oriel_proto::ControlMessage;
use smithay_client_toolkit::shell::{
    xdg::{
        popup::{Popup, PopupConfigure, PopupHandler},
        window::{Window, WindowConfigure, WindowHandler},
    },
    WaylandSurface,
};
use tracing::debug;
use wayland_client::{Connection, Proxy, QueueHandle};

use crate::video::Frame;

use super::frames::draw_surface;
use super::remote::apply_frame_rects;
use super::ClientApp;

/// Minimum interval between intermediate resize `WindowConfigured` messages during a drag (~30 Hz).
pub(super) const RESIZE_CONFIGURE_MIN_INTERVAL: Duration = Duration::from_millis(33);

/// Safety ceiling for holding a deferred resize configure while waiting for a previous resize frame.
const RESIZE_CONFIGURE_MAX_WAIT: Duration = Duration::from_millis(120);

impl ClientApp {
    pub(super) fn flush_pending_resizes(&mut self) {
        let now = Instant::now();
        for win in self.windows.values_mut() {
            if win.deferred_configure.is_none() {
                continue;
            }
            let elapsed = win
                .last_configure_sent
                .map_or(RESIZE_CONFIGURE_MAX_WAIT, |t| {
                    now.saturating_duration_since(t)
                });
            let ready = (!win.awaiting_resize_frame && elapsed >= RESIZE_CONFIGURE_MIN_INTERVAL)
                || elapsed >= RESIZE_CONFIGURE_MAX_WAIT;
            if ready {
                if let Some(msg) = win.deferred_configure.take() {
                    let _ = self.ctrl_tx.send(msg);
                    win.last_configure_sent = Some(now);
                    win.awaiting_resize_frame = win.resizing;
                }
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

        let new_w = configure.new_size.0.map(|v| v.get()).unwrap_or(win.width);
        let new_h = configure.new_size.1.map(|v| v.get()).unwrap_or(win.height);
        let maximized = configure.is_maximized();
        let fullscreen = configure.is_fullscreen();
        let activated = configure.is_activated();
        let tiled = configure.is_tiled();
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
            win.apply_frame_rects(&self.wl.compositor_state, &frame.shape);
        }
        if let Some(frame) = frame.or_else(|| first.then(|| Frame::blank(new_w, new_h))) {
            let surf = win.window.wl_surface().clone();
            draw_surface(
                &self.wl.shm,
                self.gpu_buffers.as_mut(),
                &self.wl.qh,
                &mut win.shm_buffers,
                &surf,
                win.viewport.as_ref(),
                &frame,
            );
        }

        let scale_factor = win.effective_scale;
        if non_size_changed || size_changed || first {
            let msg = ControlMessage::WindowConfigured {
                window_id,
                width: new_w,
                height: new_h,
                scale_factor,
                maximized,
                fullscreen,
                activated,
                tiled,
                resizing,
            };
            let now = Instant::now();
            let send_now = first
                || non_size_changed
                || (!win.awaiting_resize_frame
                    && win.last_configure_sent.is_none_or(|t| {
                        now.saturating_duration_since(t) >= RESIZE_CONFIGURE_MIN_INTERVAL
                    }));
            if send_now {
                debug!(
                    window_id,
                    new_w,
                    new_h,
                    scale_factor,
                    maximized,
                    fullscreen,
                    activated,
                    tiled,
                    resizing,
                    "host configure -> WindowConfigured"
                );
                win.deferred_configure = None;
                win.last_configure_sent = Some(now);
                win.awaiting_resize_frame = size_changed && resizing;
                let _ = self.ctrl_tx.send(msg);
            } else {
                win.deferred_configure = Some(msg);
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
            apply_frame_rects(
                rp.popup.xdg_surface(),
                rp.popup.wl_surface(),
                &self.wl.compositor_state,
                &frame.shape,
                &mut rp.input_bounds,
                &mut rp.opaque,
            );
            let surf = rp.popup.wl_surface().clone();
            draw_surface(
                &self.wl.shm,
                self.gpu_buffers.as_mut(),
                &self.wl.qh,
                &mut rp.shm_buffers,
                &surf,
                rp.viewport.as_ref(),
                &frame,
            );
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
