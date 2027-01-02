//! XWayland: its windows, menus and window manager.

use smithay::xwayland::XWaylandEvent;
use std::collections::HashMap;
use std::ffi::OsString;
use std::os::unix::io::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Stdio;

use anyhow::{Context, Result};
use shakkei_proto::{FrameRect, WindowId};
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Client, DisplayHandle, Resource};
use smithay::utils::{Logical, Rectangle, Size, SERIAL_COUNTER};
use smithay::wayland::selection::data_device::{
    request_data_device_client_selection, set_data_device_selection,
};
use smithay::wayland::selection::primary_selection::{
    request_primary_client_selection, set_primary_selection,
};
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::xwayland_shell::{XWaylandShellHandler, XWaylandShellState};
use smithay::xwayland::xwm::{
    Reorder, ResizeEdge as X11ResizeEdge, WmWindowProperty, WmWindowType, X11Window, XwmId,
};
use smithay::xwayland::{X11Surface, X11Wm, XWayland, XwmHandler};
use tracing::{debug, info, warn};

use crate::damage::FrameDamage;
use crate::windows::Ask;

use super::commands::CompositorCommand;
use super::composite::CachedFrame;
use super::drag::DragData;
use super::events::CompositorEvent;
use super::focus::KeyboardFocusTarget;
use super::scale::sanitize_scale;
use super::selection::{
    pick_preferred_text_mime, read_selection_fd_bounded, ClipboardRequest, SelectionOwner,
};
use super::AppState;

/// The embedded XWayland and its windows.
pub(super) struct X11 {
    pub(super) wm: Option<X11Wm>,
    /// For reading X11 selections `wm` cannot convert.
    pub(super) display: Option<crate::x11_selection::X11Display>,
    pub(super) client: Option<Client>,
    pub(super) scale: f64,
    pub(super) windows: HashMap<WindowId, TrackedX11Window>,
    pub(super) popups: HashMap<WindowId, TrackedX11Popup>,
    pub(super) id_by_win: HashMap<X11Window, WindowId>,
    pub(super) last_focused: Option<WindowId>,
    /// Where the next window goes that asks for no place.
    next_pos: (i32, i32),
}

impl Default for X11 {
    fn default() -> Self {
        Self {
            wm: None,
            display: None,
            client: None,
            scale: 1.0,
            windows: HashMap::new(),
            popups: HashMap::new(),
            id_by_win: HashMap::new(),
            last_focused: None,
            next_pos: (100, 100),
        }
    }
}

pub(super) struct TrackedX11Window {
    pub(super) surface: X11Surface,
    pub(super) geo: Rectangle<i32, Logical>,
    /// The size to go back to, while the client's desktop decides it (maximized, for one).
    pub(super) own_size: Option<Size<i32, Logical>>,
    /// Whether the window asked to be modal before it was mapped; see
    /// [`crate::x11_selection::X11Display::is_modal`].
    pub(super) modal_at_map: bool,
}

pub(super) struct TrackedX11Popup {
    pub(super) surface: X11Surface,
    pub(super) geo: Rectangle<i32, Logical>,
}

impl AppState {
    /// Start XWayland, if it is installed. Apps started before it is ready find no `DISPLAY`,
    /// so the session's first command waits.
    pub(super) fn start_xwayland(&mut self) {
        let (xwayland, client, xauth_path) = match spawn_xwayland_with_auth(&self.display_handle) {
            Ok(Some(started)) => started,
            Ok(None) => return,
            Err(err) => {
                warn!(error = %err, "failed to start XWayland; continuing in Wayland-only mode");
                return;
            }
        };
        self.x11.client = Some(client.clone());
        let inserted = self
            .loop_handle
            .insert_source(xwayland, move |event, _, state| {
                match event {
                    XWaylandEvent::Ready {
                        x11_socket,
                        display_number,
                    } => state.xwayland_ready(x11_socket, display_number, &client, xauth_path.clone()),
                    XWaylandEvent::Error => {
                        warn!("XWayland exited unexpectedly; clearing X11 state and continuing Wayland-only");
                        state.cleanup_xwayland_state();
                    }
                }
                state.x11_settled();
            });
        match inserted {
            Ok(_) => self.launches.wait_for_x11(),
            Err(err) => {
                warn!(error = ?err, "failed to insert XWayland event source; continuing Wayland-only");
            }
        }
    }

    fn xwayland_ready(
        &mut self,
        x11_socket: UnixStream,
        display_number: u32,
        client: &Client,
        xauth_path: Option<PathBuf>,
    ) {
        let disp = format!(":{display_number}");
        let socket_path = PathBuf::from(format!("/tmp/.X11-unix/X{display_number}"));
        let _ = crate::session::set_mode(&socket_path, 0o600);
        crate::session::set_x11_env(disp.clone(), xauth_path.clone());
        match X11Wm::start_wm(
            self.loop_handle.clone(),
            &self.display_handle,
            x11_socket,
            client.clone(),
        ) {
            Ok(wm) => {
                self.x11.wm = Some(wm);
                let x11_display =
                    crate::x11_selection::X11Display::new(display_number, xauth_path.clone());
                x11_display.prepare_props();
                self.x11.display = Some(x11_display);
                self.x11.scale = sanitize_scale(self.screen.display_scale);
                self.apply_xwayland_scale();
                info!(
                    display = %disp,
                    xauthority = ?xauth_path,
                    scale = self.x11.scale,
                    "embedded XWayland window manager ready"
                );
            }
            Err(err) => {
                warn!(
                    error = ?err,
                    display = %disp,
                    "failed to attach X11 window manager to XWayland"
                );
            }
        }
    }
}

impl AppState {
    fn alloc_x11_position(&mut self, w: i32, h: i32) -> (i32, i32) {
        let (x, y) = self.x11.next_pos;
        let next_x = if x + 40 + w.min(800) > self.screen.size.0 {
            100
        } else {
            x + 40
        };
        let next_y = if y + 40 + h.min(600) > self.screen.size.1 {
            100
        } else {
            y + 40
        };
        self.x11.next_pos = (next_x, next_y);
        self.ensure_virtual_output_size(x + w + 64, y + h + 64);
        (x, y)
    }

    fn cleanup_xwayland_state(&mut self) {
        crate::session::clear_x11_env();
        self.x11.wm = None;
        self.x11.display = None;
        self.x11.client = None;
        if self
            .drags
            .outgoing
            .as_ref()
            .is_some_and(|d| matches!(d.data, DragData::X11(_)))
        {
            self.drags.outgoing = None;
        }
        let x11_wins: Vec<X11Window> = self.x11.id_by_win.keys().copied().collect();
        for win in x11_wins {
            self.remove_x11_window(win);
        }
    }

    pub(super) fn recomposite_x11_window(&mut self, window_id: WindowId, wl_surface: &WlSurface) {
        let Some((w, h, pixels_ref)) = self.buffers.frames.get(&wl_surface.id()) else {
            return;
        };
        let (w, h) = (*w, *h);
        if w == 0 || h == 0 {
            return;
        }
        let x11_scale = sanitize_scale(self.x11.scale);
        let log_w = ((w as f64 / x11_scale).round() as u32).max(1);
        let log_h = ((h as f64 / x11_scale).round() as u32).max(1);
        let Some(xwin) = self.x11.windows.get(&window_id) else {
            return;
        };
        let (title, app_id) = x11_names(&xwin.surface, window_id);
        let new_frame = CachedFrame {
            width: w,
            height: h,
            logical_width: log_w,
            logical_height: log_h,
            geometry: FrameRect::full(log_w, log_h),
            input_bounds: FrameRect::full(log_w, log_h),
            opaque: FrameRect::NONE,
            pixels: pixels_ref.clone(),
        };
        let told = self.ledger.set_names(window_id, title, app_id);
        self.tell(told);
        let announced = self.ledger.is_announced(window_id);
        let is_new = self
            .buffers
            .pending_damage(&wl_surface.id())
            .is_some_and(|damage| self.is_changed_in(window_id, &new_frame, damage));
        let prev = self.ledger.frame(window_id);
        if announced && !is_new && prev == Some(&new_frame) {
            return;
        }
        let same_layout = prev.is_some_and(|prev| {
            (
                prev.width,
                prev.height,
                prev.logical_width,
                prev.logical_height,
            ) == (w, h, log_w, log_h)
        });
        let surface_damage = self.take_surface_damage(&wl_surface.id());
        let damage = if same_layout {
            surface_damage
        } else {
            FrameDamage::Full
        };
        // A new buffer without damage: the client's contents are unchanged.
        if damage.is_empty() && announced {
            self.ledger.replace_pixels(window_id, new_frame.pixels);
            return;
        }
        // Compared above if it was announced.
        let events = self
            .ledger
            .commit(window_id, new_frame, damage, is_new || announced);
        self.tell(events);
        if !announced {
            self.resync_dialogs();
        }
    }

    pub(super) fn recomposite_x11_popup(&mut self, window_id: WindowId, wl_surface: &WlSurface) {
        let Some((w, h, pixels_ref)) = self.buffers.frames.get(&wl_surface.id()) else {
            return;
        };
        let (w, h) = (*w, *h);
        if w == 0 || h == 0 {
            return;
        }
        let x11_scale = sanitize_scale(self.x11.scale);
        let log_w = ((w as f64 / x11_scale).round() as u32).max(1);
        let log_h = ((h as f64 / x11_scale).round() as u32).max(1);
        let new_frame = CachedFrame {
            width: w,
            height: h,
            logical_width: log_w,
            logical_height: log_h,
            geometry: FrameRect::full(log_w, log_h),
            input_bounds: FrameRect::full(log_w, log_h),
            opaque: FrameRect::NONE,
            pixels: pixels_ref.clone(),
        };
        let events = self.ledger.commit_popup(window_id, new_frame);
        self.tell(events);
    }

    fn find_x11_parent(&self, window: &X11Surface) -> Option<(WindowId, Rectangle<i32, Logical>)> {
        let announced = |id: WindowId| {
            let parent = self.x11.windows.get(&id)?;
            self.ledger.is_announced(id).then_some((id, parent))
        };
        let focused = self.x11.last_focused.and_then(announced);
        let mut all = self.x11.windows.keys().copied().filter_map(announced);
        let transient_for = window
            .is_transient_for()
            .and_then(|w| self.x11.id_by_win.get(&w))
            .and_then(|&id| announced(id));
        let same_process = window.pid().and_then(|pid| {
            let same = |(_, p): &(WindowId, &TrackedX11Window)| p.surface.pid() == Some(pid);
            focused.filter(same).or_else(|| all.clone().find(same))
        });
        transient_for
            .or(same_process)
            .or(focused)
            .or_else(|| all.next())
            .map(|(id, parent)| (id, parent.geo))
    }

    fn remove_x11_window(&mut self, x11_win: X11Window) {
        let Some(window_id) = self.x11.id_by_win.remove(&x11_win) else {
            return;
        };
        let (surface, is_window) = if let Some(xwin) = self.x11.windows.remove(&window_id) {
            if self.x11.last_focused == Some(window_id) {
                self.x11.last_focused = self.x11.windows.keys().next().copied();
            }
            (xwin.surface, true)
        } else if let Some(xpop) = self.x11.popups.remove(&window_id) {
            debug!(window_id, x11_win, "removing X11 popup");
            (xpop.surface, false)
        } else {
            return;
        };
        if let Some(wl) = surface.wl_surface() {
            self.surface_to_window.remove(&wl.id());
            self.forget_surface_buffer(&wl.id());
        }
        self.forget_window(window_id);
        if is_window {
            self.resync_dialogs();
        }
    }
}

/// The title and app id of an X11 window. An X11 window always has a title.
fn x11_names(surface: &X11Surface, window_id: WindowId) -> (String, String) {
    let app_id = x11_app_id(&surface.class(), &surface.instance());
    let title = Some(surface.title())
        .filter(|title| !title.is_empty())
        .or_else(|| Some(app_id.clone()).filter(|app_id| !app_id.is_empty()))
        .unwrap_or_else(|| format!("X11 Window #{window_id}"));
    (title, app_id)
}

impl XWaylandShellHandler for AppState {
    fn xwayland_shell_state(&mut self) -> &mut XWaylandShellState {
        &mut self.xwayland_shell_state
    }

    fn surface_associated(&mut self, _xwm: XwmId, wl_surface: WlSurface, surface: X11Surface) {
        let x11_win = surface.window_id();
        debug!(
            x11_win,
            wl_id = ?wl_surface.id(),
            tracked = self.x11.id_by_win.contains_key(&x11_win),
            "XWayland surface_associated"
        );
        if let Some(&window_id) = self.x11.id_by_win.get(&x11_win) {
            self.surface_to_window.insert(wl_surface.id(), window_id);
            if self.x11.windows.contains_key(&window_id) {
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = KeyboardFocusTarget::X11(surface.clone());
                    if keyboard.current_focus().as_ref() != Some(&target) {
                        keyboard.set_focus(self, Some(target), SERIAL_COUNTER.next_serial());
                    }
                }
                self.recomposite_x11_window(window_id, &wl_surface);
            } else if self.x11.popups.contains_key(&window_id) {
                self.recomposite_x11_popup(window_id, &wl_surface);
            }
        }
    }
}

fn x11_app_id(class: &str, instance: &str) -> String {
    if !class.is_empty() && !instance.is_empty() && class.eq_ignore_ascii_case(instance) {
        instance.to_string()
    } else if !class.is_empty() {
        class.to_string()
    } else {
        instance.to_string()
    }
}

fn x11_resize_edge_to_xdg(edge: X11ResizeEdge) -> u32 {
    match edge {
        X11ResizeEdge::Top => xdg_toplevel::ResizeEdge::Top as u32,
        X11ResizeEdge::Bottom => xdg_toplevel::ResizeEdge::Bottom as u32,
        X11ResizeEdge::Left => xdg_toplevel::ResizeEdge::Left as u32,
        X11ResizeEdge::Right => xdg_toplevel::ResizeEdge::Right as u32,
        X11ResizeEdge::TopLeft => xdg_toplevel::ResizeEdge::TopLeft as u32,
        X11ResizeEdge::TopRight => xdg_toplevel::ResizeEdge::TopRight as u32,
        X11ResizeEdge::BottomLeft => xdg_toplevel::ResizeEdge::BottomLeft as u32,
        X11ResizeEdge::BottomRight => xdg_toplevel::ResizeEdge::BottomRight as u32,
    }
}

impl XwmHandler for AppState {
    fn xwm_state(&mut self, _xwm: XwmId) -> &mut X11Wm {
        self.x11.wm.as_mut().expect("X11Wm not initialized")
    }

    fn new_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn new_override_redirect_window(&mut self, _xwm: XwmId, _window: X11Surface) {}

    fn map_window_request(&mut self, _xwm: XwmId, window: X11Surface) {
        let x11_win = window.window_id();
        if self.x11.id_by_win.contains_key(&x11_win) {
            let _ = window.set_mapped(true);
            return;
        }
        if window.window_type() == Some(WmWindowType::Dnd) {
            // A drag icon, not shown (see `mapped_override_redirect_window`).
            let _ = window.set_mapped(true);
            return;
        }
        let mut geo = window.last_configure();
        let is_popup_type = matches!(
            window.window_type(),
            Some(
                WmWindowType::PopupMenu
                    | WmWindowType::DropdownMenu
                    | WmWindowType::Menu
                    | WmWindowType::Tooltip
                    | WmWindowType::Notification
            )
        );
        if is_popup_type {
            if let Some((parent_id, parent_geo)) = self.find_x11_parent(&window) {
                if let Err(err) = window.set_mapped(true) {
                    warn!(error = ?err, x11_win, "failed to map X11 popup window");
                    return;
                }
                if geo.size.w > 0 && geo.size.h > 0 {
                    let _ = window.configure(geo);
                }
                let window_id = self.alloc_window_id();
                let wl_opt = window.wl_surface();
                if let Some(ref wl) = wl_opt {
                    self.surface_to_window.insert(wl.id(), window_id);
                }
                self.x11.id_by_win.insert(x11_win, window_id);
                let rel_pos = (geo.loc.x - parent_geo.loc.x, geo.loc.y - parent_geo.loc.y);
                debug!(
                    window_id,
                    parent_id,
                    x11_win,
                    ?rel_pos,
                    w = geo.size.w,
                    h = geo.size.h,
                    "mapped managed X11 popup window"
                );
                self.x11.popups.insert(
                    window_id,
                    TrackedX11Popup {
                        surface: window,
                        geo,
                    },
                );
                self.ledger.add_popup(window_id, parent_id, rel_pos);
                if let Some(wl) = wl_opt {
                    self.recomposite_x11_popup(window_id, &wl);
                }
                return;
            }
        }

        if geo.size.w <= 0 {
            geo.size.w = 800;
        }
        if geo.size.h <= 0 {
            geo.size.h = 600;
        }
        let (px, py) = self.alloc_x11_position(geo.size.w, geo.size.h);
        geo.loc = (px, py).into();

        // Before the window is activated, which replaces its `_NET_WM_STATE`.
        let modal_at_map = self
            .x11
            .display
            .as_ref()
            .is_some_and(|d| d.is_modal(x11_win));
        if let Err(err) = window.set_mapped(true) {
            warn!(error = ?err, x11_win, "failed to map X11 window");
            return;
        }
        let _ = window.configure(geo);
        let _ = window.set_activated(true);
        if let Some(xwm) = self.x11.wm.as_mut() {
            let _ = xwm.raise_window(&window);
        }
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_focus(
                self,
                Some(KeyboardFocusTarget::X11(window.clone())),
                SERIAL_COUNTER.next_serial(),
            );
        }

        let window_id = self.alloc_window_id();
        // Smithay's `X11Surface::is_decorated()` returns `true` when the X11 client
        // draws its own decorations (`_MOTIF_WM_HINTS` decorations == 0), so SSD is the inverse.
        let is_csd = window.is_decorated();
        let ssd = !is_csd;
        debug!(
            window_id,
            x11_win,
            class = %window.class(),
            instance = %window.instance(),
            is_csd,
            ssd,
            "X11 map_window_request decoration mode"
        );
        let wl_opt = window.wl_surface();
        if let Some(ref wl) = wl_opt {
            self.surface_to_window.insert(wl.id(), window_id);
        }
        // Before mapping, a window asks with its `_NET_WM_STATE` instead of a message.
        let (maximized, fullscreen) = (window.is_maximized(), window.is_fullscreen());
        self.x11.id_by_win.insert(x11_win, window_id);
        self.x11.last_focused = Some(window_id);
        self.x11.windows.insert(
            window_id,
            TrackedX11Window {
                surface: window,
                geo,
                own_size: None,
                modal_at_map,
            },
        );
        self.ledger.add_toplevel(window_id, ssd);
        if maximized {
            self.ask(window_id, Ask::Maximized(true));
        }
        if fullscreen {
            self.ask(window_id, Ask::Fullscreen(true));
        }
        if let Some(wl) = wl_opt {
            self.recomposite_x11_window(window_id, &wl);
        }
    }

    fn mapped_override_redirect_window(&mut self, _xwm: XwmId, window: X11Surface) {
        let x11_win = window.window_id();
        if self.x11.id_by_win.contains_key(&x11_win) {
            return;
        }
        if window.window_type() == Some(WmWindowType::Dnd) {
            // A drag icon that follows the pointer. Shown as a popup it would be under the
            // client's pointer and take its focus (ending the drag continued there); Wayland
            // drag icons are not shown either.
            return;
        }
        let geo = window.last_configure();
        let window_id = self.alloc_window_id();
        let wl_opt = window.wl_surface();
        if let Some(ref wl) = wl_opt {
            self.surface_to_window.insert(wl.id(), window_id);
        }
        self.x11.id_by_win.insert(x11_win, window_id);

        if let Some((parent_id, parent_geo)) = self.find_x11_parent(&window) {
            let rel_pos = (geo.loc.x - parent_geo.loc.x, geo.loc.y - parent_geo.loc.y);
            debug!(
                window_id,
                parent_id,
                x11_win,
                win_type = ?window.window_type(),
                ?geo,
                ?parent_geo,
                ?rel_pos,
                has_wl = wl_opt.is_some(),
                "mapped X11 override-redirect popup"
            );
            self.x11.popups.insert(
                window_id,
                TrackedX11Popup {
                    surface: window,
                    geo,
                },
            );
            self.ledger.add_popup(window_id, parent_id, rel_pos);
            if let Some(wl) = wl_opt {
                self.recomposite_x11_popup(window_id, &wl);
            }
        } else {
            // Orphaned override-redirect window (e.g., splash screen or dmenu) -> borderless toplevel.
            self.x11.windows.insert(
                window_id,
                TrackedX11Window {
                    surface: window,
                    geo,
                    own_size: None,
                    // Override-redirect: not managed, so never modal.
                    modal_at_map: false,
                },
            );
            self.ledger.add_toplevel(window_id, false);
            if let Some(wl) = wl_opt {
                self.recomposite_x11_window(window_id, &wl);
            }
        }
    }

    fn unmapped_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.remove_x11_window(window.window_id());
    }

    fn destroyed_window(&mut self, _xwm: XwmId, window: X11Surface) {
        self.remove_x11_window(window.window_id());
    }

    fn configure_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        x: Option<i32>,
        y: Option<i32>,
        w: Option<u32>,
        h: Option<u32>,
        _reorder: Option<Reorder>,
    ) {
        let mut geo = window.last_configure();
        if let Some(x) = x {
            geo.loc.x = x;
        }
        if let Some(y) = y {
            geo.loc.y = y;
        }
        if let Some(w) = w {
            geo.size.w = w.max(1) as i32;
        }
        if let Some(h) = h {
            geo.size.h = h.max(1) as i32;
        }
        self.ensure_virtual_output_size(geo.loc.x + geo.size.w + 64, geo.loc.y + geo.size.h + 64);
        let _ = window.configure(geo);
        if let Some(&wid) = self.x11.id_by_win.get(&window.window_id()) {
            if let Some(xwin) = self.x11.windows.get_mut(&wid) {
                xwin.geo = geo;
            }
        }
    }

    fn configure_notify(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        geometry: Rectangle<i32, Logical>,
        _above: Option<X11Window>,
    ) {
        let Some(&wid) = self.x11.id_by_win.get(&window.window_id()) else {
            return;
        };
        if let Some(xwin) = self.x11.windows.get_mut(&wid) {
            xwin.geo = geometry;
        } else if let Some(xpop) = self.x11.popups.get_mut(&wid) {
            let resized = xpop.geo.size != geometry.size;
            xpop.geo = geometry;
            let parent = self.ledger.parent_of(wid);
            let parent_loc = parent
                .and_then(|id| self.x11.windows.get(&id))
                .map(|p| p.geo.loc)
                .unwrap_or_else(|| (0, 0).into());
            let new_rel = (geometry.loc.x - parent_loc.x, geometry.loc.y - parent_loc.y);
            if resized || self.ledger.popup_position(wid) != Some(new_rel) {
                let size = (geometry.size.w.max(1) as u32, geometry.size.h.max(1) as u32);
                let told = self.ledger.move_popup(wid, new_rel, size);
                self.tell(told);
            }
        }
    }

    fn property_notify(&mut self, _xwm: XwmId, window: X11Surface, property: WmWindowProperty) {
        if property == WmWindowProperty::TransientFor {
            if let Some(&wid) = self.x11.id_by_win.get(&window.window_id()) {
                self.sync_dialog_of(wid);
            }
            return;
        }
        if !matches!(
            property,
            WmWindowProperty::Title | WmWindowProperty::Class | WmWindowProperty::MotifHints
        ) {
            return;
        }
        let Some(&wid) = self.x11.id_by_win.get(&window.window_id()) else {
            return;
        };
        if !self.x11.windows.contains_key(&wid) {
            return;
        }
        if property == WmWindowProperty::MotifHints {
            let is_csd = window.is_decorated();
            let ssd = !is_csd;
            debug!(
                window_id = wid,
                class = %window.class(),
                instance = %window.instance(),
                is_csd,
                ssd,
                "X11 MotifHints updated"
            );
            let told = self.ledger.set_decoration(wid, ssd);
            self.tell(told);
            return;
        }
        let (title, app_id) = x11_names(&window, wid);
        let told = self.ledger.set_names(wid, title, app_id);
        self.tell(told);
    }

    fn maximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            self.ask(window_id, Ask::Maximized(true));
        }
    }

    fn unmaximize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            self.ask(window_id, Ask::Maximized(false));
        }
    }

    fn fullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            self.ask(window_id, Ask::Fullscreen(true));
        }
    }

    fn unfullscreen_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            self.ask(window_id, Ask::Fullscreen(false));
        }
    }

    fn minimize_request(&mut self, _xwm: XwmId, window: X11Surface) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            let _ = self
                .event_tx
                .send(CompositorEvent::SetMinimized { window_id });
        }
    }

    fn move_request(&mut self, _xwm: XwmId, window: X11Surface, _button: u32) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::StartMove { window_id });
        }
    }

    fn resize_request(
        &mut self,
        _xwm: XwmId,
        window: X11Surface,
        _button: u32,
        resize_edge: X11ResizeEdge,
    ) {
        if let Some(&window_id) = self.x11.id_by_win.get(&window.window_id()) {
            let _ = self.event_tx.send(CompositorEvent::StartResize {
                window_id,
                edge: x11_resize_edge_to_xdg(resize_edge),
            });
        }
    }

    fn allow_selection_access(&mut self, _xwm: XwmId, _selection: SelectionTarget) -> bool {
        true
    }

    fn send_selection(
        &mut self,
        _xwm: XwmId,
        selection: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
    ) {
        let owner = match selection {
            SelectionTarget::Clipboard => self.selections.clipboard_owner,
            SelectionTarget::Primary => self.selections.primary_owner,
        };
        match owner {
            SelectionOwner::RemoteHost => self.serve_host_selection(selection, &mime_type, fd),
            SelectionOwner::WaylandClient => match selection {
                SelectionTarget::Clipboard => {
                    let _ = request_data_device_client_selection(&self.seat, mime_type, fd);
                    let _ = self.display_handle.flush_clients();
                }
                SelectionTarget::Primary => {
                    let _ = request_primary_client_selection(&self.seat, mime_type, fd);
                    let _ = self.display_handle.flush_clients();
                }
            },
            SelectionOwner::X11Client | SelectionOwner::None => {}
        }
    }

    fn new_selection(&mut self, _xwm: XwmId, selection: SelectionTarget, mime_types: Vec<String>) {
        match selection {
            SelectionTarget::Clipboard => {
                self.selections.clipboard_owner = SelectionOwner::X11Client;
                self.selections.clipboard_data = None;
                self.selections.owned_offer = None;
                set_data_device_selection(&self.display_handle, &self.seat, mime_types.clone(), ());
            }
            SelectionTarget::Primary => {
                self.selections.primary_serial += 1;
                self.selections.primary_owner = SelectionOwner::X11Client;
                self.selections.primary_data = None;
                set_primary_selection(&self.display_handle, &self.seat, mime_types.clone(), ());
            }
        }

        if selection == SelectionTarget::Clipboard {
            if let Some(req) = ClipboardRequest::for_mimes(&mime_types) {
                self.selections.owned_offer = Some(req.offer_id);
                let display = self.x11.display.clone();
                req.spawn_reader(self.cmd_tx.clone(), |mime, fd| {
                    let Some(display) = display.clone() else {
                        return false;
                    };
                    // Text is only sent along when small: stop reading just past the
                    // limit instead of buffering huge text.
                    let max = if pick_preferred_text_mime(std::slice::from_ref(&mime)).is_some() {
                        shakkei_proto::selection::INLINE_TEXT_MAX + 1
                    } else {
                        usize::MAX
                    };
                    std::thread::spawn(move || display.read_clipboard_to(&mime, &fd, max));
                    true
                });
            }
        } else if let Some(mime) = pick_preferred_text_mime(&mime_types) {
            if let Ok((read_pipe, write_pipe)) = std::io::pipe() {
                let write_fd: OwnedFd = write_pipe.into();
                if let Some(xwm) = self.x11.wm.as_mut() {
                    if xwm.send_selection(selection, mime, write_fd).is_ok() {
                        let (read, serial) = (self.cmd_tx.clone(), self.selections.primary_serial);
                        let read_fd: OwnedFd = read_pipe.into();
                        std::thread::spawn(move || {
                            if let Some(text) = read_selection_fd_bounded(read_fd) {
                                let text = CompositorEvent::PrimarySelectionText { serial, text };
                                let _ = read.send(CompositorCommand::SelectionRead(text));
                            }
                        });
                    }
                }
            }
        }
    }

    fn cleared_selection(&mut self, _xwm: XwmId, selection: SelectionTarget) {
        match selection {
            SelectionTarget::Clipboard => {
                if self.selections.clipboard_owner == SelectionOwner::X11Client {
                    self.selections.clipboard_owner = SelectionOwner::None;
                }
            }
            SelectionTarget::Primary => {
                if self.selections.primary_owner == SelectionOwner::X11Client {
                    self.selections.primary_serial += 1;
                    self.selections.primary_owner = SelectionOwner::None;
                }
            }
        }
    }

    fn disconnected(&mut self, _xwm: XwmId) {
        warn!("X11Wm lost connection to XWayland; clearing X11 session state");
        self.cleanup_xwayland_state();
    }
}

fn spawn_xwayland_with_auth(
    dh: &DisplayHandle,
) -> Result<Option<(XWayland, Client, Option<PathBuf>)>> {
    let runtime_dir = crate::session::session_runtime_dir();
    let shim_dir = runtime_dir.as_ref().map(|d| d.join("bin"));
    let Some(real_xwayland) = crate::session::find_xwayland_binary(shim_dir.as_deref()) else {
        warn!("Xwayland binary not found in PATH; continuing in Wayland-only mode");
        return Ok(None);
    };

    let xauth_and_path = if let Some(ref rdir) = runtime_dir {
        let xauth = rdir.join("Xauthority");
        let bin_dir = crate::session::write_xwayland_auth_shim(rdir, &real_xwayland, &xauth)?;
        let mut new_path = OsString::from(&bin_dir);
        if let Some(old_path) = std::env::var_os("PATH") {
            new_path.push(":");
            new_path.push(old_path);
        }
        Some((xauth, new_path))
    } else {
        None
    };

    // Scan free X11 display slots so we can pre-generate an exact MIT-MAGIC-COOKIE-1
    // Xauthority file for the chosen display number before launching Xwayland.
    for display_num in 0..64u32 {
        let mut envs: Vec<(OsString, OsString)> = Vec::new();
        let xauth_path = if let Some((ref xauth, ref new_path)) = xauth_and_path {
            crate::session::write_xauthority_file(xauth, display_num)?;
            envs.push((OsString::from("PATH"), new_path.clone()));
            Some(xauth.clone())
        } else {
            None
        };

        match XWayland::spawn(
            dh,
            Some(display_num),
            envs,
            std::iter::empty::<OsString>(),
            false, // disable abstract Unix sockets for multi-user isolation
            Stdio::null(),
            Stdio::null(),
            |_| {},
        ) {
            Ok((xwayland, client)) => {
                // Defense-in-depth: restrict filesystem X11 socket inode to owner-only (0600).
                let sock_path = PathBuf::from(format!("/tmp/.X11-unix/X{display_num}"));
                let _ = crate::session::set_mode(&sock_path, 0o600);
                return Ok(Some((xwayland, client, xauth_path)));
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::AddrInUse
                        | std::io::ErrorKind::AlreadyExists
                        | std::io::ErrorKind::PermissionDenied
                ) =>
            {
                continue;
            }
            Err(err) => {
                return Err(err).context("failed to spawn XWayland");
            }
        }
    }

    anyhow::bail!("no free X11 display slot available in range :0..:63")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x11_resize_edge_maps_to_xdg_edges() {
        assert_eq!(
            x11_resize_edge_to_xdg(X11ResizeEdge::Top),
            xdg_toplevel::ResizeEdge::Top as u32
        );
        assert_eq!(
            x11_resize_edge_to_xdg(X11ResizeEdge::BottomRight),
            xdg_toplevel::ResizeEdge::BottomRight as u32
        );
        assert_eq!(
            x11_resize_edge_to_xdg(X11ResizeEdge::TopLeft),
            xdg_toplevel::ResizeEdge::TopLeft as u32
        );
    }

    #[test]
    fn x11_app_id_prefers_instance_when_case_variant_of_class() {
        assert_eq!(x11_app_id("XTerm", "xterm"), "xterm");
        assert_eq!(x11_app_id("firefox", "Navigator"), "firefox");
        assert_eq!(x11_app_id("", "xterm"), "xterm");
    }
}
