//! Wayland windows and popups (`xdg_shell`), their decorations and dialogs.

use smithay::desktop::{PopupKind, Window};
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as DecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::{Mode as KdeDecorationMode, OrgKdeKwinServerDecoration};
use smithay::reexports::wayland_server::{Resource, WEnum};
use smithay::reexports::wayland_server::protocol::{wl_output, wl_seat};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::{Logical, Point, SERIAL_COUNTER, Serial};
use smithay::wayland::compositor::with_states;
use smithay::wayland::shell::kde::decoration::{KdeDecorationHandler, KdeDecorationState};
use smithay::wayland::shell::xdg::{PopupSurface, PositionerState, ToplevelSurface, XdgShellHandler, XdgShellState, XdgToplevelSurfaceData};
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
use smithay::wayland::shell::xdg::dialog::{ToplevelDialogHint, XdgDialogHandler};
use tracing::debug;

use crate::windows::Ask;

use super::composite::CompositeSignature;
use super::events::CompositorEvent;
use super::focus::KeyboardFocusTarget;
use super::scale::sanitize_scale;
use super::AppState;

pub(super) fn toplevel_names(surface: &WlSurface) -> (String, String) {
    with_states(surface, |states| {
        let data = states
            .data_map
            .get::<XdgToplevelSurfaceData>()
            .and_then(|d| d.lock().ok());
        data.map(|d| {
            (
                d.title.clone().unwrap_or_default(),
                d.app_id.clone().unwrap_or_default(),
            )
        })
        .unwrap_or_default()
    })
}

/// The handles of a Wayland toplevel. What clients are told of it is in the ledger, as for
/// the three kinds below.
pub(super) struct TrackedWindow {
    pub(super) window: Window,
    pub(super) scale_factor: f64,
    pub(super) last_sub_info: Vec<(bool, u32, u32, i32, i32)>,
    /// Inputs of the last composite; an equal signature means the composite would be identical.
    pub(super) last_composite_sig: Option<CompositeSignature>,
    /// The size frames were last downscaled to, if they were (for logging changes).
    pub(super) downscaled_to: Option<(u32, u32)>,
}

pub(super) struct TrackedPopup {
    pub(super) surface: PopupSurface,
    pub(super) last_composite_sig: Option<CompositeSignature>,
}

impl AppState {
    /// Tell the client the new title or app ID of a window it already shows. Neither comes with
    /// a frame: an app may change them while its contents stay the same.
    fn sync_toplevel_names(&mut self, surface: &ToplevelSurface) {
        let Some(&window_id) = self.surface_to_window.get(&surface.wl_surface().id()) else {
            return;
        };
        let (title, app_id) = toplevel_names(surface.wl_surface());
        let told = self.ledger.set_names(window_id, title, app_id);
        self.tell(told);
    }
}

impl XdgShellHandler for AppState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        let window_id = self.alloc_window_id();
        let surf_id = surface.wl_surface().id();

        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Activated);
        });
        surface.send_configure();

        let initial_scale = sanitize_scale(self.screen.display_scale);
        let wl_surface = surface.wl_surface().clone();
        Self::apply_surface_tree_scale(&wl_surface, initial_scale);
        let window = Window::new_wayland_window(surface);
        self.space.map_element(window.clone(), (0, 0), false);
        let initial_ssd = self
            .pending_kde_decorations
            .remove(&surf_id)
            .unwrap_or(false);
        self.surface_to_window.insert(surf_id.clone(), window_id);
        // An inhibitor may have been made before its surface got this role.
        self.idle_inhibitors_changed();
        self.windows.insert(
            window_id,
            TrackedWindow {
                window,
                scale_factor: initial_scale,
                last_sub_info: Vec::new(),
                last_composite_sig: None,
                downscaled_to: None,
            },
        );
        self.ledger.add_toplevel(window_id, initial_ssd);
        self.focused_window_id = window_id;
        if let Some(keyboard) = self.seat.get_keyboard() {
            let serial = SERIAL_COUNTER.next_serial();
            keyboard.set_focus(self, Some(KeyboardFocusTarget::Wayland(wl_surface)), serial);
        }
        debug!(window_id, ?surf_id, "new xdg_toplevel registered");
    }

    fn parent_changed(&mut self, surface: ToplevelSurface) {
        if let Some(&window_id) = self.surface_to_window.get(&surface.wl_surface().id()) {
            self.sync_dialog_of(window_id);
        }
    }

    fn title_changed(&mut self, surface: ToplevelSurface) {
        self.sync_toplevel_names(&surface);
    }

    fn app_id_changed(&mut self, surface: ToplevelSurface) {
        self.sync_toplevel_names(&surface);
    }

    fn toplevel_destroyed(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        self.forget_surface_buffer(&surf_id);
        self.pending_kde_decorations.remove(&surf_id);
        if let Some(window_id) = self.surface_to_window.remove(&surf_id) {
            if let Some(tracked) = self.windows.remove(&window_id) {
                self.space.unmap_elem(&tracked.window);
            }
            self.forget_window(window_id);
            self.resync_dialogs();
            debug!(window_id, "xdg_toplevel destroyed");
        }
    }

    fn move_request(&mut self, surface: ToplevelSurface, _seat: wl_seat::WlSeat, _serial: Serial) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::StartMove { window_id });
        }
    }

    fn resize_request(
        &mut self,
        surface: ToplevelSurface,
        _seat: wl_seat::WlSeat,
        _serial: Serial,
        edges: xdg_toplevel::ResizeEdge,
    ) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self.event_tx.send(CompositorEvent::StartResize {
                window_id,
                edge: edges as u32,
            });
        }
    }

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            debug!(window_id, "remote app requested maximize");
            self.ask(window_id, Ask::Maximized(true));
        }
    }

    fn unmaximize_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Maximized);
        });
        surface.send_pending_configure();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            self.ask(window_id, Ask::Maximized(false));
        }
    }

    fn minimize_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let _ = self
                .event_tx
                .send(CompositorEvent::SetMinimized { window_id });
        }
    }

    fn fullscreen_request(
        &mut self,
        surface: ToplevelSurface,
        _output: Option<wl_output::WlOutput>,
    ) {
        let surf_id = surface.wl_surface().id();
        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Fullscreen);
        });
        surface.send_pending_configure();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            self.ask(window_id, Ask::Fullscreen(true));
        }
    }

    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        let surf_id = surface.wl_surface().id();
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Fullscreen);
        });
        surface.send_pending_configure();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            self.ask(window_id, Ask::Fullscreen(false));
        }
    }

    fn show_window_menu(
        &mut self,
        surface: ToplevelSurface,
        _seat: wl_seat::WlSeat,
        _serial: Serial,
        location: Point<i32, Logical>,
    ) {
        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            // Frames carry the whole surface, so surface-local coordinates match the client's.
            let _ = self.event_tx.send(CompositorEvent::ShowWindowMenu {
                window_id,
                x: location.x,
                y: location.y,
            });
        }
    }

    fn new_popup(&mut self, surface: PopupSurface, positioner: PositionerState) {
        let window_id = self.alloc_window_id();
        let surf_id = surface.wl_surface().id();

        let parent_id = surface
            .get_parent_surface()
            .and_then(|p| self.surface_to_window.get(&p.id()).copied())
            .unwrap_or(1);

        let parent_scale = self
            .windows
            .get(&parent_id)
            .map(|w| w.scale_factor)
            .unwrap_or(self.screen.display_scale);
        Self::apply_surface_tree_scale(surface.wl_surface(), parent_scale);

        let geo = positioner.get_geometry();
        surface.with_pending_state(|state| {
            state.geometry = geo;
            state.positioner = positioner;
        });
        let _ = self.popups.track_popup(PopupKind::Xdg(surface.clone()));
        let _ = surface.send_configure();
        debug!(window_id, parent_id, ?geo, "Wayland xdg_popup created");

        self.surface_to_window.insert(surf_id.clone(), window_id);
        // An inhibitor may have been made before its surface got this role.
        self.idle_inhibitors_changed();
        self.popup_windows.insert(
            window_id,
            TrackedPopup {
                surface,
                last_composite_sig: None,
            },
        );
        self.ledger
            .add_popup(window_id, parent_id, (geo.loc.x, geo.loc.y));
    }

    fn popup_destroyed(&mut self, surface: PopupSurface) {
        let surf_id = surface.wl_surface().id();
        self.forget_surface_buffer(&surf_id);
        if let Some(window_id) = self.surface_to_window.remove(&surf_id) {
            if self.popup_windows.remove(&window_id).is_some() {
                self.forget_window(window_id);
            }
        }
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: wl_seat::WlSeat, _serial: Serial) {}

    fn reposition_request(
        &mut self,
        surface: PopupSurface,
        positioner: PositionerState,
        token: u32,
    ) {
        let geo = positioner.get_geometry();
        surface.with_pending_state(|state| {
            state.geometry = geo;
        });
        surface.send_repositioned(token);

        let surf_id = surface.wl_surface().id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let size = (geo.size.w.max(1) as u32, geo.size.h.max(1) as u32);
            let told = self
                .ledger
                .move_popup(window_id, (geo.loc.x, geo.loc.y), size);
            self.tell(told);
        }
    }
}

impl AppState {
    fn update_window_decoration_mode(
        &mut self,
        surface: &WlSurface,
        server_side: bool,
        record_pending: bool,
    ) {
        let surf_id = surface.id();
        if let Some(&window_id) = self.surface_to_window.get(&surf_id) {
            let told = self.ledger.set_decoration(window_id, server_side);
            self.tell(told);
        } else if record_pending {
            self.pending_kde_decorations.insert(surf_id, server_side);
        }
    }
}

impl XdgDecorationHandler for AppState {
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        // Default to CSD until the client explicitly requests SSD via `request_mode`.
        // Qt/KDE apps (konsole, dolphin, kcalc, kwrite) explicitly call `set_mode(ServerSide)`,
        // whereas GTK3 apps (e.g., lxterminal) draw their own CSD header/titlebar if not told CSD.
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(DecorationMode::ClientSide);
        });
        toplevel.send_pending_configure();
    }

    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: DecorationMode) {
        let server_side = mode == DecorationMode::ServerSide;
        debug!(?mode, server_side, "xdg-decoration request_mode");
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
        });
        toplevel.send_pending_configure();
        self.update_window_decoration_mode(toplevel.wl_surface(), server_side, false);
    }

    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(DecorationMode::ClientSide);
        });
        toplevel.send_pending_configure();
        self.update_window_decoration_mode(toplevel.wl_surface(), false, false);
    }

    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        // Smithay already reset the mode; the toplevel draws its own decorations again.
        self.update_window_decoration_mode(toplevel.wl_surface(), false, false);
    }
}

impl KdeDecorationHandler for AppState {
    fn kde_decoration_state(&self) -> &KdeDecorationState {
        &self.kde_decoration_state
    }

    fn new_decoration(&mut self, surface: &WlSurface, decoration: &OrgKdeKwinServerDecoration) {
        // Advertise Mode::Server by default (matching KWin) so GTK3 apps loaded with
        // `window-decorations-gtk-module` (e.g. lxterminal) drop their Adwaita CSD headerbar.
        debug!(surf_id = ?surface.id(), "kde-decoration new_decoration -> Mode::Server");
        decoration.mode(KdeDecorationMode::Server);
        self.update_window_decoration_mode(surface, true, true);
    }

    fn request_mode(
        &mut self,
        surface: &WlSurface,
        decoration: &OrgKdeKwinServerDecoration,
        mode: WEnum<KdeDecorationMode>,
    ) {
        let WEnum::Value(mode) = mode else {
            return;
        };
        debug!(surf_id = ?surface.id(), ?mode, "kde-decoration request_mode");
        decoration.mode(mode);
        self.update_window_decoration_mode(surface, mode == KdeDecorationMode::Server, true);
    }

    fn release(&mut self, _decoration: &OrgKdeKwinServerDecoration, surface: &WlSurface) {
        self.pending_kde_decorations.remove(&surface.id());
        self.update_window_decoration_mode(surface, false, false);
    }
}

impl XdgDialogHandler for AppState {
    fn dialog_hint_changed(&mut self, toplevel: ToplevelSurface, _hint: ToplevelDialogHint) {
        if let Some(&window_id) = self.surface_to_window.get(&toplevel.wl_surface().id()) {
            self.sync_dialog_of(window_id);
        }
    }
}
