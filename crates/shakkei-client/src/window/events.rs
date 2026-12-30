//! What the server and the connection say to the windows.

use shakkei_proto::WindowId;
use smithay_client_toolkit::shell::{
    xdg::{
        popup::Popup,
        window::{DecorationMode, WindowDecorations},
        XdgPositioner, XdgShell, XdgSurface,
    },
    WaylandSurface,
};
use tracing::{debug, info, warn};
use wayland_client::Proxy;
use wayland_protocols::xdg::shell::client::{
    xdg_positioner::{Anchor, ConstraintAdjustment, Gravity},
    xdg_toplevel::ResizeEdge,
};

use crate::stats;

use super::remote::{RemotePopup, RemoteWindow};
use super::{ClientApp, ClientUiEvent};

/// What window rules of the compositor can match to treat remote windows differently, like
/// giving them another title bar color.
const WINDOW_TAG: &str = "shakkei";

/// The app id a window gets here. A marked one differs from that of the same app on this
/// computer: task bars take the icon from the app installed here, and group by app id.
/// Its last part is still the app's own name, which is what tools that treat apps differently
/// often compare (xremap).
fn shown_app_id(app_id: &str, mark: bool) -> String {
    if mark {
        format!("shakkei.{app_id}")
    } else {
        app_id.to_owned()
    }
}

impl ClientApp {
    pub(super) fn handle_ui_event(&mut self, event: ClientUiEvent) {
        if !self.keep_before(&event) {
            return;
        }
        match event {
            ClientUiEvent::WindowCreated {
                window_id,
                title,
                app_id,
                width,
                height,
                maximized,
                fullscreen,
                server_side_decoration,
            } => {
                let decoration = if server_side_decoration {
                    DecorationMode::Server
                } else {
                    DecorationMode::Client
                };
                if self.windows.contains_key(&window_id) {
                    self.set_decoration(window_id, decoration);
                    self.rename_window(window_id, title, app_id);
                } else {
                    let (size, state) = ((width, height), (maximized, fullscreen));
                    self.open_window(window_id, (title, app_id), size, state, decoration);
                }
            }
            ClientUiEvent::IdleInhibit { window_id, active } => {
                let surface = self.windows.get(&window_id).map(|w| w.window.wl_surface());
                self.idle_inhibit
                    .set(window_id, active, surface, &self.wl.qh);
            }
            ClientUiEvent::WindowParent {
                window_id,
                parent_id,
                modal,
            } => self.dialog_parent_changed(window_id, parent_id, modal),
            ClientUiEvent::PopupCreated {
                window_id,
                parent_id,
                x,
                y,
                width,
                height,
            } => self.open_popup(window_id, parent_id, (x, y), (width, height)),
            ClientUiEvent::PopupRepositioned {
                window_id,
                x,
                y,
                width,
                height,
            } => self.move_popup(window_id, (x, y), (width, height)),
            ClientUiEvent::StartMove { window_id } => {
                self.release_pressed_buttons(window_id);
                if let (Some(seat), Some(win)) = (&self.input.seat, self.windows.get(&window_id)) {
                    win.window.move_(seat, self.input.last_button_serial);
                }
            }
            ClientUiEvent::StartResize { window_id, edge } => {
                self.release_pressed_buttons(window_id);
                if let (Some(seat), Some(win)) = (&self.input.seat, self.windows.get(&window_id)) {
                    let edge = ResizeEdge::try_from(edge).unwrap_or(ResizeEdge::BottomRight);
                    win.window.resize(seat, self.input.last_button_serial, edge);
                }
            }
            ClientUiEvent::SetMaximized {
                window_id,
                maximized,
            } => match self.windows.get(&window_id) {
                Some(win) if maximized => win.window.set_maximized(),
                Some(win) => win.window.unset_maximized(),
                None => {}
            },
            ClientUiEvent::SetMinimized { window_id } => {
                if let Some(win) = self.windows.get(&window_id) {
                    win.window.set_minimized();
                }
            }
            ClientUiEvent::SetFullscreen {
                window_id,
                fullscreen,
            } => match self.windows.get(&window_id) {
                Some(win) if fullscreen => win.window.set_fullscreen(None),
                Some(win) => win.window.unset_fullscreen(),
                None => {}
            },
            ClientUiEvent::ShowWindowMenu { window_id, x, y } => {
                if let (Some(seat), Some(win)) = (&self.input.seat, self.windows.get(&window_id)) {
                    win.window
                        .show_window_menu(seat, self.input.last_button_serial, (x, y));
                }
            }
            ClientUiEvent::ActivateWindow {
                window_id,
                activation_token,
            } => self.activate_window(window_id, activation_token),
            ClientUiEvent::TextField { window_id, field } => {
                self.input.text_input.set_field(window_id, field);
            }
            ClientUiEvent::WindowClosed { window_id } => self.window_closed(window_id),
            ClientUiEvent::FrameReady { window_id } => self.frame_ready(window_id),
            ClientUiEvent::CursorChanged { window_id, cursor } => {
                self.cursor_changed(window_id, cursor);
            }
            ClientUiEvent::PointerConstraint { constraint, warp } => {
                self.constrain_pointer(constraint, warp);
            }
            ClientUiEvent::TabletToolCursorChanged { tool_id, cursor } => {
                self.tablet_tool_cursor_changed(tool_id, cursor);
            }
            ClientUiEvent::ClipboardOffer { clip, fetch } => self.clipboard_offered(clip, fetch),
            ClientUiEvent::PrimarySelectionText { text } => self.primary_offered(text),
            ClientUiEvent::RemoteDragStart {
                window_id,
                clip,
                fetch,
            } => self.start_outgoing_drag(window_id, clip, fetch),
            ClientUiEvent::DragFinished { offer_id } => self.drag_finished(offer_id),
            ClientUiEvent::AppIconsUpdated { entries } => self.app_icons_updated(entries),
            ClientUiEvent::LinkPoor(poor) => self.link_poor(poor),
            ClientUiEvent::LinkLost => self.link_lost(),
            ClientUiEvent::LinkRestored {
                ctrl_tx,
                same_server,
            } => self.link_restored(ctrl_tx, same_server),
            ClientUiEvent::Disconnected => {
                debug!("server disconnected; exiting Wayland client loop");
                self.exit = true;
            }
        }
        let _ = self.wl.conn.flush();
    }

    fn open_window(
        &mut self,
        window_id: WindowId,
        (title, app_id): (String, String),
        size: (u32, u32),
        (maximized, fullscreen): (bool, bool),
        decoration: DecorationMode,
    ) {
        let wl = &self.wl;
        let surface = wl.compositor_state.create_surface(&wl.qh);
        self.surface_to_remote
            .insert(surface.id().protocol_id(), window_id);
        let viewport = wl
            .viewporter
            .as_ref()
            .map(|vp| vp.get_viewport(&surface, &wl.qh, ()));
        let fractional_scale = wl
            .fractional_scale_manager
            .as_ref()
            .map(|fsm| fsm.get_fractional_scale(&surface, &wl.qh, window_id));
        let decorations = match decoration {
            DecorationMode::Server => WindowDecorations::RequestServer,
            DecorationMode::Client => WindowDecorations::RequestClient,
        };
        let window = wl.xdg_shell.create_window(surface, decorations, &wl.qh);
        let title = if title.is_empty() {
            format!("Shakkei #{window_id}")
        } else {
            title
        };
        window.set_title(&title);
        let has_app_id = !app_id.is_empty();
        if has_app_id {
            window.set_app_id(shown_app_id(&app_id, self.mark_windows));
        }
        if let Some(tags) = &wl.toplevel_tag_manager {
            // Lets tools on this desktop tell the windows `shakkei-server windows` lists.
            tags.set_toplevel_description(
                window.xdg_toplevel(),
                format!("Shakkei window {window_id}"),
            );
            if self.mark_windows {
                tags.set_toplevel_tag(window.xdg_toplevel(), WINDOW_TAG.into());
            }
        }
        let raw_scale = self.current_max_output_scale();
        let scales = (raw_scale, self.scale.cap.apply(raw_scale));
        let names = (title, app_id);
        self.idle_inhibit
            .window_created(window_id, window.wl_surface(), &self.wl.qh);
        self.windows.insert(
            window_id,
            RemoteWindow::new(
                window,
                viewport,
                fractional_scale,
                scales,
                names,
                size,
                decoration,
            ),
        );
        if has_app_id {
            self.request_app_icons();
            // Before the initial commit, so that `app_id` and icon take effect together.
            self.apply_window_icon(window_id, false);
        }
        if let Some(win) = self.windows.get(&window_id) {
            // Before the initial commit, so that the window never shows in another state.
            if maximized {
                win.window.set_maximized();
            }
            if fullscreen {
                win.window.set_fullscreen(None);
            }
            win.window.commit();
        }
        self.frame_ready(window_id);
    }

    fn rename_window(&mut self, window_id: WindowId, title: String, app_id: String) {
        let Some(win) = self.windows.get_mut(&window_id) else {
            return;
        };
        if !title.is_empty() {
            win.title = title;
            win.show_title(false);
        }
        if !app_id.is_empty() && win.app_id != app_id {
            win.window
                .set_app_id(shown_app_id(&app_id, self.mark_windows));
            win.app_id = app_id;
            win.applied_icon = None;
            win.has_pixel_icon = false;
            self.apply_window_icon(window_id, true);
        }
    }

    fn open_popup(
        &mut self,
        window_id: WindowId,
        parent_id: WindowId,
        position: (i32, i32),
        size: (u32, u32),
    ) {
        if self.popups.contains_key(&window_id) {
            return;
        }
        let window = self.windows.get(&parent_id).map(|w| w.window.xdg_surface());
        let popup = || self.popups.get(&parent_id).map(|p| p.popup.xdg_surface());
        let Some(parent) = window.or_else(popup) else {
            warn!(window_id, parent_id, "PopupCreated for unknown parent_id");
            return;
        };
        let wl = &self.wl;
        let Some(positioner) = popup_positioner(&wl.xdg_shell, position, size) else {
            return;
        };
        match Popup::new(
            parent,
            &positioner,
            &wl.qh,
            &wl.compositor_state,
            &wl.xdg_shell,
        ) {
            Ok(popup) => {
                let surface = popup.wl_surface();
                self.surface_to_remote
                    .insert(surface.id().protocol_id(), window_id);
                let viewport = wl
                    .viewporter
                    .as_ref()
                    .map(|vp| vp.get_viewport(surface, &wl.qh, ()));
                self.popups
                    .insert(window_id, RemotePopup::new(popup, viewport));
                self.frame_ready(window_id);
            }
            Err(err) => warn!(window_id, error = %err, "failed to create sctk Popup"),
        }
    }

    fn move_popup(&mut self, window_id: WindowId, position: (i32, i32), size: (u32, u32)) {
        if let Some(rp) = self.popups.get_mut(&window_id) {
            if let Some(positioner) = popup_positioner(&self.wl.xdg_shell, position, size) {
                let token = rp.next_token;
                rp.next_token = rp.next_token.wrapping_add(1);
                rp.popup.reposition(&positioner, token);
            }
        }
    }

    /// The app may switch between drawing its own title bar and leaving it to the desktop.
    fn set_decoration(&mut self, window_id: WindowId, decoration: DecorationMode) {
        let window = self.windows.get_mut(&window_id);
        if let Some(win) = window.filter(|win| win.decoration != decoration) {
            win.decoration = decoration;
            win.window.request_decoration_mode(Some(decoration));
            // Otherwise the next picture's commit does: see `ClientApp::tint`.
            if win.pending_resize_prev.is_none() {
                win.window.commit();
            }
        }
    }

    fn activate_window(&mut self, window_id: WindowId, activation_token: String) {
        match (&self.wl.activation, self.windows.get(&window_id)) {
            (Some(activation), Some(win)) => {
                info!(window_id, "activating window for a notification click");
                activation.activate::<Self>(win.window.wl_surface(), activation_token);
            }
            (None, _) => {
                info!(
                    window_id,
                    "local compositor has no xdg-activation; window not raised"
                );
            }
            (_, None) => debug!(window_id, "window to activate is gone"),
        }
    }

    fn window_closed(&mut self, window_id: WindowId) {
        self.idle_inhibit.window_closed(window_id);
        self.constraints.window_closed(window_id);
        if let Some(win) = self.windows.remove(&window_id) {
            self.surface_to_remote
                .remove(&win.window.wl_surface().id().protocol_id());
            // xdg-shell gives the closed window's children its own parent.
            for child in self.windows.values_mut() {
                if child.host_parent == Some(window_id) {
                    child.host_parent = win.host_parent;
                }
            }
        }
        if let Some(rp) = self.popups.remove(&window_id) {
            self.surface_to_remote
                .remove(&rp.popup.wl_surface().id().protocol_id());
        }
        self.tablets.window_closed(window_id);
        self.latest_frames.close(window_id);
        stats::closed(window_id);
        self.apply_waiting_dialog_parents();
    }
}

/// Places a popup of `size` with its corner at `position` in its parent, or where the host
/// compositor finds room for it.
fn popup_positioner(
    xdg_shell: &XdgShell,
    (x, y): (i32, i32),
    (width, height): (u32, u32),
) -> Option<XdgPositioner> {
    let positioner = XdgPositioner::new(xdg_shell).ok()?;
    positioner.set_size(width.max(1) as i32, height.max(1) as i32);
    positioner.set_anchor_rect(x, y, 1, 1);
    positioner.set_anchor(Anchor::TopLeft);
    positioner.set_gravity(Gravity::BottomRight);
    positioner.set_constraint_adjustment(
        ConstraintAdjustment::FlipX
            | ConstraintAdjustment::FlipY
            | ConstraintAdjustment::SlideX
            | ConstraintAdjustment::SlideY,
    );
    positioner.set_reactive();
    Some(positioner)
}
