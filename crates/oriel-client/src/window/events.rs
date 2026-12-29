//! What the server and the connection say to the windows.

use std::time::{Duration, Instant};

use oriel_proto::{ControlMessage, FrameRect, WindowId, SUPPORTED_TEXT_MIMES};
use smithay_client_toolkit::seat::pointer::CursorIcon;
use smithay_client_toolkit::shell::{
    xdg::{
        popup::Popup,
        window::{DecorationMode, WindowDecorations},
        XdgPositioner, XdgSurface,
    },
    WaylandSurface,
};
use tracing::{debug, info, warn};
use wayland_client::{Proxy, WEnum};
use wayland_protocols::xdg::shell::client::{
    xdg_positioner::{Anchor, ConstraintAdjustment, Gravity},
    xdg_toplevel::ResizeEdge,
};

use crate::shm_buffers::SurfaceBuffers;
use crate::stats;

use super::configure::RESIZE_CONFIGURE_MIN_INTERVAL;
use super::cursor::ActiveCursor;
use super::drag::IncomingDragEvent;
use super::frames::{draw_surface, monotonic_ns, PresentedFrame};
use super::remote::{apply_frame_rects, RemotePopup, RemoteWindow};
use super::{ClientApp, ClientUiEvent};

/// What window rules of the compositor can match to treat remote windows differently, like
/// giving them another title bar color.
const WINDOW_TAG: &str = "oriel";

/// The app id a window gets here. A marked one differs from that of the same app on this
/// computer: task bars take the icon from the app installed here, and group by app id.
/// Its last part is still the app's own name, which is what tools that treat apps differently
/// often compare (xremap).
fn shown_app_id(app_id: &str, mark: bool) -> String {
    if mark {
        format!("oriel.{app_id}")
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
            } => {
                if let Some(existing) = self.windows.get_mut(&window_id) {
                    if !title.is_empty() {
                        existing.title = title;
                        existing.show_title(false);
                    }
                    let app_id_changed = !app_id.is_empty() && existing.app_id != app_id;
                    if app_id_changed {
                        existing
                            .window
                            .set_app_id(shown_app_id(&app_id, self.mark_windows));
                        existing.app_id = app_id;
                        existing.applied_icon = None;
                        existing.has_pixel_icon = false;
                    }
                    if app_id_changed {
                        self.apply_window_icon(window_id, true);
                    }
                    return;
                }
                let wl_surf = self.wl.compositor_state.create_surface(&self.wl.qh);
                let surf_id = wl_surf.id().protocol_id();
                let viewport = self
                    .wl
                    .viewporter
                    .as_ref()
                    .map(|vp| vp.get_viewport(&wl_surf, &self.wl.qh, ()));
                let fractional_scale = self
                    .wl
                    .fractional_scale_manager
                    .as_ref()
                    .map(|fsm| fsm.get_fractional_scale(&wl_surf, &self.wl.qh, window_id));
                let initial_raw = self.current_max_output_scale();
                let initial_effective = self.scale.cap.apply(initial_raw);
                let window = self.wl.xdg_shell.create_window(
                    wl_surf,
                    WindowDecorations::RequestClient,
                    &self.wl.qh,
                );
                let title = if title.is_empty() {
                    format!("Oriel #{window_id}")
                } else {
                    title
                };
                window.set_title(&title);
                if !app_id.is_empty() {
                    window.set_app_id(shown_app_id(&app_id, self.mark_windows));
                }
                if let Some(tags) = &self.wl.toplevel_tag_manager {
                    // Lets tools on this desktop tell the windows `oriel-server windows` lists.
                    tags.set_toplevel_description(
                        window.xdg_toplevel(),
                        format!("Oriel window {window_id}"),
                    );
                    if self.mark_windows {
                        tags.set_toplevel_tag(window.xdg_toplevel(), WINDOW_TAG.into());
                    }
                }

                self.surface_to_remote.insert(surf_id, window_id);
                let has_app_id = !app_id.is_empty();
                if has_app_id && self.icons.apps.is_empty() && !self.icons.requested {
                    self.icons.requested = true;
                    let _ = self.ctrl_tx.send(ControlMessage::ListApps);
                }
                self.windows.insert(
                    window_id,
                    RemoteWindow {
                        window,
                        viewport,
                        fractional_scale,
                        raw_scale: initial_raw,
                        effective_scale: initial_effective,
                        has_fractional_scale: false,
                        title,
                        app_id,
                        applied_icon: None,
                        has_pixel_icon: false,
                        configured: false,
                        width: width.max(64),
                        height: height.max(64),
                        maximized: false,
                        fullscreen: false,
                        activated: true,
                        tiled: false,
                        resizing: false,
                        last_configure_sent: None,
                        awaiting_resize_frame: false,
                        deferred_configure: None,
                        pending_frame: None,
                        pending_resize_prev: None,
                        shm_buffers: SurfaceBuffers::default(),
                        frame_size: (0, 0),
                        geometry: FrameRect::full(0, 0),
                        input_bounds: None,
                        opaque: None,
                        dialog_parent: None,
                        host_parent: None,
                        modal: false,
                        xdg_dialog: None,
                        stats_overlay: None,
                    },
                );
                if has_app_id {
                    // Apply icon before the initial commit so both `app_id` and `icon`
                    // take effect in a single initial surface commit.
                    self.apply_window_icon(window_id, false);
                }
                if let Some(win) = self.windows.get(&window_id) {
                    win.window.commit();
                }
            }
            ClientUiEvent::WindowParent {
                window_id,
                parent_id,
                modal,
            } => {
                let Some(win) = self.windows.get_mut(&window_id) else {
                    return;
                };
                win.dialog_parent = parent_id;
                win.modal = modal;
                self.apply_dialog_parent(window_id);
                // A link changing can unblock others waiting on a loop it would have made.
                self.apply_waiting_dialog_parents();
            }
            ClientUiEvent::PopupCreated {
                window_id,
                parent_id,
                x,
                y,
                width,
                height,
            } => {
                if self.popups.contains_key(&window_id) {
                    return;
                }
                let parent_xdg = self
                    .windows
                    .get(&parent_id)
                    .map(|w| w.window.xdg_surface().clone())
                    .or_else(|| {
                        self.popups
                            .get(&parent_id)
                            .map(|p| p.popup.xdg_surface().clone())
                    });
                let Some(parent_xdg) = parent_xdg else {
                    warn!(window_id, parent_id, "PopupCreated for unknown parent_id");
                    return;
                };

                let Ok(positioner) = XdgPositioner::new(&self.wl.xdg_shell) else {
                    return;
                };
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

                match Popup::new(
                    &parent_xdg,
                    &positioner,
                    &self.wl.qh,
                    &self.wl.compositor_state,
                    &self.wl.xdg_shell,
                ) {
                    Ok(popup) => {
                        let surf_id = popup.wl_surface().id().protocol_id();
                        let viewport = self
                            .wl
                            .viewporter
                            .as_ref()
                            .map(|vp| vp.get_viewport(popup.wl_surface(), &self.wl.qh, ()));
                        self.surface_to_remote.insert(surf_id, window_id);
                        self.popups.insert(
                            window_id,
                            RemotePopup {
                                popup,
                                viewport,
                                configured: false,
                                pending_frame: None,
                                shm_buffers: SurfaceBuffers::default(),
                                next_token: 1,
                                input_bounds: None,
                                opaque: None,
                            },
                        );
                    }
                    Err(err) => warn!(window_id, error = %err, "failed to create sctk Popup"),
                }
            }
            ClientUiEvent::PopupRepositioned {
                window_id,
                x,
                y,
                width,
                height,
            } => {
                if let Some(rp) = self.popups.get_mut(&window_id) {
                    if let Ok(positioner) = XdgPositioner::new(&self.wl.xdg_shell) {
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
                        let token = rp.next_token;
                        rp.next_token = rp.next_token.wrapping_add(1);
                        rp.popup.reposition(&positioner, token);
                    }
                }
            }
            ClientUiEvent::StartMove { window_id } => {
                self.release_pressed_buttons(window_id);
                if let (Some(seat), Some(win)) = (&self.input.seat, self.windows.get(&window_id)) {
                    win.window.move_(seat, self.input.last_button_serial);
                }
            }
            ClientUiEvent::StartResize { window_id, edge } => {
                self.release_pressed_buttons(window_id);
                if let (Some(seat), Some(win)) = (&self.input.seat, self.windows.get(&window_id)) {
                    if let WEnum::Value(resize_edge) = WEnum::from(edge) {
                        win.window
                            .resize(seat, self.input.last_button_serial, resize_edge);
                    } else {
                        win.window.resize(
                            seat,
                            self.input.last_button_serial,
                            ResizeEdge::BottomRight,
                        );
                    }
                }
            }
            ClientUiEvent::SetMaximized {
                window_id,
                maximized,
            } => {
                if let Some(win) = self.windows.get(&window_id) {
                    if maximized {
                        win.window.set_maximized();
                    } else {
                        win.window.unset_maximized();
                    }
                }
            }
            ClientUiEvent::SetMinimized { window_id } => {
                if let Some(win) = self.windows.get(&window_id) {
                    win.window.set_minimized();
                }
            }
            ClientUiEvent::ActivateWindow {
                window_id,
                activation_token,
            } => match (&self.wl.activation, self.windows.get(&window_id)) {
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
            },
            ClientUiEvent::SetFullscreen {
                window_id,
                fullscreen,
            } => {
                if let Some(win) = self.windows.get(&window_id) {
                    if fullscreen {
                        win.window.set_fullscreen(None);
                    } else {
                        win.window.unset_fullscreen();
                    }
                }
            }
            ClientUiEvent::ShowWindowMenu { window_id, x, y } => {
                if let (Some(seat), Some(win)) = (&self.input.seat, self.windows.get(&window_id)) {
                    win.window
                        .show_window_menu(seat, self.input.last_button_serial, (x, y));
                }
            }
            ClientUiEvent::TextField { window_id, field } => {
                self.input.text_input.set_field(window_id, field);
            }
            ClientUiEvent::SetDecorationMode {
                window_id,
                server_side,
            } => {
                if let Some(win) = self.windows.get(&window_id) {
                    win.window.request_decoration_mode(Some(if server_side {
                        DecorationMode::Server
                    } else {
                        DecorationMode::Client
                    }));
                    // Otherwise the next picture's commit does: see `ClientApp::tint`.
                    if win.pending_resize_prev.is_none() {
                        win.window.commit();
                    }
                }
            }
            ClientUiEvent::WindowClosed { window_id } => {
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
                for tool in self.tablets.tools.values_mut() {
                    if tool.current_window_id == Some(window_id) {
                        tool.current_window_id = None;
                        tool.border_resize_active = false;
                        tool.tip_down = false;
                        tool.pressed_buttons.clear();
                        tool.last_pos = None;
                    }
                }
                self.latest_frames.take(window_id);
                stats::closed(window_id);
                self.apply_waiting_dialog_parents();
            }
            ClientUiEvent::FrameReady { window_id } => {
                let Some(frame) = self.latest_frames.take(window_id) else {
                    return;
                };
                let report = stats::drawing(window_id);
                if let Some(win) = self.windows.get_mut(&window_id) {
                    if !win.configured {
                        win.pending_frame = Some(frame);
                    } else {
                        win.awaiting_resize_frame = false;
                        if win.deferred_configure.is_some()
                            && win
                                .last_configure_sent
                                .is_none_or(|t| t.elapsed() >= RESIZE_CONFIGURE_MIN_INTERVAL)
                        {
                            if let Some(msg) = win.deferred_configure.take() {
                                let _ = self.ctrl_tx.send(msg);
                                win.last_configure_sent = Some(Instant::now());
                                win.awaiting_resize_frame = win.resizing;
                            }
                        }
                        // The configured size is the window geometry, without the shadow.
                        let win_size = (frame.shape.geometry.width, frame.shape.geometry.height);
                        if let Some((prev_size, since)) = win.pending_resize_prev {
                            if win_size == prev_size
                                && win_size != (win.width, win.height)
                                && since.elapsed() < Duration::from_millis(250)
                            {
                                win.shm_buffers.clear();
                                return;
                            }
                            win.pending_resize_prev = None;
                        }
                        win.apply_frame_rects(&self.wl.compositor_state, &frame.shape);
                        let surf = win.window.wl_surface().clone();
                        if let Some(presentation) = self.wl.presentation.as_ref().filter(|_| report)
                        {
                            let drawn = PresentedFrame {
                                window_id,
                                drawn_ns: monotonic_ns(),
                            };
                            presentation.feedback(&surf, &self.wl.qh, drawn);
                        }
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
                } else if let Some(rp) = self.popups.get_mut(&window_id) {
                    if !rp.configured {
                        rp.pending_frame = Some(frame);
                    } else {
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
            }
            ClientUiEvent::CursorUpdate {
                window_id,
                visible,
                shape_name,
            } => {
                if window_id == self.input.pointer_window_id
                    || window_id == self.input.focused_window_id
                {
                    let icon = shape_name
                        .parse::<CursorIcon>()
                        .unwrap_or(CursorIcon::Default);
                    self.cursor.current = if visible {
                        ActiveCursor::Named(icon)
                    } else {
                        ActiveCursor::Hidden
                    };
                    if !self.cursor.border_resize {
                        self.apply_active_cursor();
                    }
                }
            }
            ClientUiEvent::CursorBitmap {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                if window_id == self.input.pointer_window_id
                    || window_id == self.input.focused_window_id
                {
                    self.cursor.current = ActiveCursor::Bitmap {
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    };
                    if !self.cursor.border_resize {
                        self.apply_active_cursor();
                    }
                }
            }
            ClientUiEvent::TabletToolCursorUpdate {
                tool_id,
                visible,
                shape_name,
            } => {
                let border_active = if let Some(tool) = self.tablets.tools.get_mut(&tool_id) {
                    let icon = shape_name
                        .parse::<CursorIcon>()
                        .unwrap_or(CursorIcon::Default);
                    tool.last_cursor = if visible {
                        ActiveCursor::Named(icon)
                    } else {
                        ActiveCursor::Hidden
                    };
                    Some(tool.border_resize_active)
                } else {
                    None
                };
                if border_active == Some(false) {
                    self.apply_tablet_tool_cursor(tool_id);
                }
            }
            ClientUiEvent::TabletToolCursorBitmap {
                tool_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                let border_active = if let Some(tool) = self.tablets.tools.get_mut(&tool_id) {
                    tool.last_cursor = ActiveCursor::Bitmap {
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    };
                    Some(tool.border_resize_active)
                } else {
                    None
                };
                if border_active == Some(false) {
                    self.apply_tablet_tool_cursor(tool_id);
                }
            }
            ClientUiEvent::ClipboardOffer { clip, fetch } => {
                debug!(
                    mimes = ?clip.mimes,
                    text = clip.text.as_ref().map(String::len),
                    files = clip.files.as_ref().map(Vec::len),
                    "server clipboard changed"
                );
                // `send_request` answers from `self.clipboard.held`, so it changes only along
                // with the source.
                if let (Some(mgr), Some(data_device)) =
                    (&self.clipboard.manager, &self.clipboard.device)
                {
                    let mut mimes = clip.mime_types();
                    mimes.push(self.clipboard.marker.clone());
                    let source = mgr.create_copy_paste_source(&self.wl.qh, mimes);
                    source.set_selection(data_device, self.input.last_input_serial);
                    self.clipboard.source = Some(source);
                    self.clipboard.held = Some((clip, fetch));
                    self.clipboard.confirmed = false;
                }
            }
            ClientUiEvent::RemoteDragStart {
                window_id,
                clip,
                fetch,
            } => {
                self.start_outgoing_drag(window_id, clip, fetch);
            }
            ClientUiEvent::DragFinished { offer_id } => {
                // Forget relays that already gave up (their receiver is gone).
                self.drags
                    .finishing
                    .retain(|_, tx| tx.send(IncomingDragEvent::Ping).is_ok());
                if let Some(events) = self.drags.finishing.remove(&offer_id) {
                    let _ = events.send(IncomingDragEvent::Finished);
                } else if let Some(drag) = self
                    .drags
                    .incoming
                    .as_ref()
                    .filter(|d| d.offer_id == offer_id)
                {
                    let _ = drag.events.send(IncomingDragEvent::Finished);
                }
            }
            ClientUiEvent::PrimarySelectionText { text } => {
                if !text.is_empty()
                    && (self.clipboard.primary_source.is_none()
                        || text != self.clipboard.primary_text)
                {
                    self.clipboard.primary_text = text;
                    if let (Some(mgr), Some(primary_device)) = (
                        &self.clipboard.primary_manager,
                        &self.clipboard.primary_device,
                    ) {
                        let source =
                            mgr.create_selection_source(&self.wl.qh, SUPPORTED_TEXT_MIMES.to_vec());
                        source.set_selection(primary_device, self.input.last_input_serial);
                        self.clipboard.primary_source = Some(source);
                    }
                }
            }
            ClientUiEvent::AppIconsUpdated { entries } => {
                self.icons.apps = entries;
                self.icons.decoded.clear();
                let pending: Vec<WindowId> = self
                    .windows
                    .iter()
                    .filter(|(_, w)| !w.has_pixel_icon && !w.app_id.is_empty())
                    .map(|(&id, _)| id)
                    .collect();
                for window_id in pending {
                    self.apply_window_icon(window_id, true);
                }
            }
            ClientUiEvent::SetMaxScale { cap } => {
                if self.scale.cap != cap {
                    self.scale.cap = cap;
                    self.reapply_scale_cap();
                }
            }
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
}
