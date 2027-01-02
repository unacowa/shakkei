//! What windows of every kind, Wayland and X11, have in common.

use shakkei_proto::WindowId;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::Serial;
use smithay::wayland::compositor::{get_parent, with_states};
use smithay::wayland::shell::xdg::dialog::ToplevelDialogHint;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use tracing::debug;

use crate::gpu::FramePixels;
use crate::windows::{self, Ask, DialogOf};

use super::focus::KeyboardFocusTarget;
use super::scale::sanitize_scale;
use super::AppState;

impl AppState {
    /// Ask the app to close the window or popup, as its close button does.
    pub(super) fn close_window(&mut self, window_id: WindowId) {
        debug!(window_id, "CloseWindow command received from client");
        if let Some(tracked) = self.windows.get(&window_id) {
            if let Some(toplevel) = tracked.window.toplevel() {
                toplevel.send_close();
            }
        } else if let Some(popup) = self.popup_windows.get(&window_id) {
            popup.surface.send_popup_done();
        } else if let Some(xwin) = self.x11.windows.get(&window_id) {
            let _ = xwin.surface.close();
        } else if let Some(xpop) = self.x11.popups.get(&window_id) {
            let _ = xpop.surface.close();
        }
    }

    pub(super) fn alloc_window_id(&mut self) -> WindowId {
        let id = self.next_window_id;
        self.next_window_id += 1;
        id
    }

    /// Tell clients what the ledger says happened.
    pub(super) fn tell(&mut self, events: impl IntoIterator<Item = windows::Event<FramePixels>>) {
        for event in events {
            self.shares.note(&event, &self.ledger);
            let _ = self.event_tx.send(event.into());
        }
    }

    /// Forget window or popup `window_id`, whose handle is already gone, and the popups on
    /// it.
    pub(super) fn forget_window(&mut self, window_id: WindowId) {
        let (popups, events) = self.ledger.remove(window_id);
        self.tell(events);
        for popup_id in popups {
            if let Some(popup) = self.popup_windows.remove(&popup_id) {
                let surf_id = popup.surface.wl_surface().id();
                self.surface_to_window.remove(&surf_id);
                self.forget_surface_buffer(&surf_id);
            } else if let Some(xpop) = self.x11.popups.remove(&popup_id) {
                self.x11.id_by_win.retain(|_, id| *id != popup_id);
                if let Some(wl) = xpop.surface.wl_surface() {
                    self.surface_to_window.remove(&wl.id());
                    self.forget_surface_buffer(&wl.id());
                }
            }
            self.release_tools_for_window(popup_id);
        }
        self.release_tools_for_window(window_id);
        self.update_pointer_constraint();
    }

    /// The window `surface` belongs to, walking up subsurface parents.
    pub(super) fn window_for_surface(&self, surface: &WlSurface) -> Option<WindowId> {
        let mut cur = surface.clone();
        loop {
            if let Some(&wid) = self.surface_to_window.get(&cur.id()) {
                return Some(wid);
            }
            cur = get_parent(&cur)?;
        }
    }

    /// Apply the client's size, scale and state for a window: configure an `xdg_toplevel`, or move
    /// and restack an X11 window, and rescale its surfaces when the scale changed. A size of 0
    /// is the app's to choose.
    pub(super) fn configure_window(
        &mut self,
        serial: Serial,
        window_id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
        maximized: bool,
        fullscreen: bool,
        activated: bool,
        tiled: bool,
        resizing: bool,
    ) {
        if activated {
            self.note_activated(window_id);
        }
        let scale = sanitize_scale(scale_factor);
        let mut scale_updated = false;
        let mut toplevel_surface: Option<WlSurface> = None;
        self.ledger.answered(window_id, maximized, fullscreen);
        if let Some(tracked) = self.windows.get_mut(&window_id) {
            if (tracked.scale_factor - scale).abs() > 0.005 {
                tracked.scale_factor = scale;
                scale_updated = true;
            }
            if let Some(toplevel) = tracked.window.toplevel() {
                toplevel_surface = Some(toplevel.wl_surface().clone());
                debug!(
                    window_id,
                    width,
                    height,
                    scale,
                    maximized,
                    fullscreen,
                    activated,
                    tiled,
                    resizing,
                    "ConfigureWindow -> remote toplevel"
                );
                toplevel.with_pending_state(|state| {
                    state.size =
                        (width > 0 && height > 0).then_some((width as i32, height as i32).into());
                    if maximized {
                        state.states.set(xdg_toplevel::State::Maximized);
                    } else {
                        state.states.unset(xdg_toplevel::State::Maximized);
                    }
                    if fullscreen {
                        state.states.set(xdg_toplevel::State::Fullscreen);
                    } else {
                        state.states.unset(xdg_toplevel::State::Fullscreen);
                    }
                    if activated {
                        state.states.set(xdg_toplevel::State::Activated);
                    } else {
                        state.states.unset(xdg_toplevel::State::Activated);
                    }
                    if resizing {
                        state.states.set(xdg_toplevel::State::Resizing);
                    } else {
                        state.states.unset(xdg_toplevel::State::Resizing);
                    }
                    for edge in [
                        xdg_toplevel::State::TiledLeft,
                        xdg_toplevel::State::TiledRight,
                        xdg_toplevel::State::TiledTop,
                        xdg_toplevel::State::TiledBottom,
                    ] {
                        if tiled {
                            state.states.set(edge);
                        } else {
                            state.states.unset(edge);
                        }
                    }
                });
                toplevel.send_pending_configure();
            }
        } else if let Some(xwin) = self.x11.windows.get_mut(&window_id) {
            let mut geo = xwin.geo;
            // X11 has no way to let an app choose, so it gets back the size it had.
            let own_size = xwin.own_size.take().unwrap_or(geo.size);
            geo.size = if width == 0 || height == 0 {
                own_size
            } else {
                (width as i32, height as i32).into()
            };
            if maximized || fullscreen || tiled {
                xwin.own_size = Some(own_size);
            }
            let min_w = geo.loc.x + geo.size.w + 64;
            let min_h = geo.loc.y + geo.size.h + 64;
            xwin.geo = geo;
            let surf = xwin.surface.clone();
            let has_child_popup = self.ledger.popups_of(window_id).next().is_some();
            let _ = surf.set_maximized(maximized);
            let _ = surf.set_fullscreen(fullscreen);
            if activated || !has_child_popup {
                let _ = surf.set_activated(activated);
            }
            let _ = surf.configure(geo);
            if activated && !has_child_popup {
                if let Some(xwm) = self.x11.wm.as_mut() {
                    let _ = xwm.raise_window(&surf);
                }
                if let Some(keyboard) = self.seat.get_keyboard() {
                    let target = KeyboardFocusTarget::X11(surf.clone());
                    if keyboard.current_focus().as_ref() != Some(&target) {
                        keyboard.set_focus(self, Some(target), serial);
                    }
                }
            }
            self.ensure_virtual_output_size(min_w, min_h);
        }
        if scale_updated {
            if let Some(root) = toplevel_surface {
                Self::apply_surface_tree_scale(&root, scale);
            }
            let child_popups: Vec<WlSurface> = self
                .ledger
                .popups_of(window_id)
                .filter_map(|id| self.popup_windows.get(&id))
                .map(|p| p.surface.wl_surface().clone())
                .collect();
            for pop_surf in child_popups {
                Self::apply_surface_tree_scale(&pop_surf, scale);
            }
            if self.focused_window_id == window_id {
                if let Some(cs) = self.cursor.surface.clone() {
                    Self::apply_surface_tree_scale(&cs, scale);
                }
            }
            let tool_cursor_surfs: Vec<WlSurface> = self
                .tablets
                .tools
                .values()
                .filter(|t| t.current_window_id == Some(window_id))
                .filter_map(|t| t.cursor.surface.clone())
                .collect();
            for cs in tool_cursor_surfs {
                Self::apply_surface_tree_scale(&cs, scale);
            }
            self.update_output_and_xwayland_scale();
        }
    }

    /// The current dialog relationship of toplevel `window_id`, Wayland or X11.
    fn current_dialog_of(&self, window_id: WindowId) -> Option<DialogOf> {
        let dialog_of = if let Some(tracked) = self.windows.get(&window_id) {
            let toplevel = tracked.window.toplevel()?;
            let parent_id = toplevel
                .parent()
                .and_then(|p| self.surface_to_window.get(&p.id()).copied())
                .filter(|pid| self.windows.contains_key(pid));
            let modal = with_states(toplevel.wl_surface(), |states| {
                states
                    .data_map
                    .get::<XdgToplevelSurfaceData>()
                    .and_then(|d| d.lock().ok())
                    .is_some_and(|d| d.dialog_hint == ToplevelDialogHint::Modal)
            });
            DialogOf { parent_id, modal }
        } else {
            let xwin = self.x11.windows.get(&window_id)?;
            let parent_id = xwin
                .surface
                .is_transient_for()
                .and_then(|w| self.x11.id_by_win.get(&w).copied())
                .filter(|pid| self.x11.windows.contains_key(pid));
            // Smithay never records `_NET_WM_STATE_MODAL` (its `is_popup` is always
            // false), so modality is what the window asked for when it was mapped.
            DialogOf {
                parent_id,
                modal: xwin.modal_at_map,
            }
        };
        // A window can't be its own dialog, nor one of a window no client has heard of.
        let parent = |p: &WindowId| *p != window_id && self.ledger.is_announced(*p);
        Some(DialogOf {
            parent_id: dialog_of.parent_id.filter(parent),
            ..dialog_of
        })
    }

    /// Re-check every toplevel's dialog relationship, after a toplevel was announced or went
    /// away: dialogs of a parent that wasn't announced yet get linked to it, and dialogs of
    /// a parent that is gone are unlinked.
    pub(super) fn resync_dialogs(&mut self) {
        let ids: Vec<WindowId> = self
            .windows
            .keys()
            .chain(self.x11.windows.keys())
            .copied()
            .collect();
        for window_id in ids {
            self.sync_dialog_of(window_id);
        }
    }

    /// Tell clients about toplevel `window_id`'s dialog relationship if it changed since
    /// they last heard. Before the window is announced this does nothing; announcing calls
    /// it again.
    pub(super) fn sync_dialog_of(&mut self, window_id: WindowId) {
        let Some(current) = self.current_dialog_of(window_id) else {
            return;
        };
        let told = self.ledger.set_dialog_of(window_id, current);
        if told.is_some() {
            debug!(window_id, ?current, "toplevel dialog relationship changed");
        }
        self.tell(told);
    }

    /// Ask clients for `ask` on behalf of the app of window `window_id`.
    /// The app hears the answer when a client configures the window.
    pub(super) fn ask(&mut self, window_id: WindowId, ask: Ask) {
        let told = self.ledger.ask(window_id, ask);
        self.tell(told);
    }
}
