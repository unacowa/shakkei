//! Whether the user is away, for apps to know, and apps that keep the screen on.

use crate::idle_inhibit::IdleInhibitors;
use calloop::LoopHandle;
use shakkei_proto::config::PresenceMode;
use smithay::input::Seat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::wayland::idle_inhibit::IdleInhibitHandler;
use smithay::wayland::idle_inhibit::IdleInhibitManagerState;
use smithay::wayland::idle_notify::{IdleNotifierHandler, IdleNotifierState};

use super::events::CompositorEvent;
use super::AppState;

/// Whether the user is there, and whether apps keep the screen on.
pub(super) struct Presence {
    /// Absent if apps are not to know when the user is away.
    notifier: Option<IdleNotifierState<AppState>>,
    /// Whether what the client says about its user counts.
    follows_client: bool,
    pub(super) inhibitors: IdleInhibitors,
}

impl Presence {
    pub(super) fn new(
        dh: &DisplayHandle,
        loop_handle: LoopHandle<'static, AppState>,
        mode: PresenceMode,
    ) -> Self {
        let notifier = mode
            .tells_apps()
            .then(|| IdleNotifierState::new(dh, loop_handle));
        IdleInhibitManagerState::new::<AppState>(dh);
        Self {
            notifier,
            follows_client: mode.follows_client(),
            inhibitors: IdleInhibitors::default(),
        }
    }

    pub(super) fn user_did_something(&mut self, seat: &Seat<AppState>) {
        if let Some(notifier) = &mut self.notifier {
            notifier.notify_activity(seat);
        }
    }

    /// Nobody counts as idle while the user is active on the client's computer; the idle time
    /// then starts over from the moment they stopped.
    pub(super) fn client_says_idle(&mut self, idle: bool) {
        if let Some(notifier) = &mut self.notifier {
            notifier.set_is_inhibited(!idle && self.follows_client);
        }
    }

    /// With no client, only what apps see of the user counts: nothing.
    pub(super) fn client_left(&mut self) {
        if let Some(notifier) = &mut self.notifier {
            notifier.set_is_inhibited(false);
        }
    }
}

/// Tells apps how long the user has been away (ext-idle-notify-v1), e.g. for a chat app's
/// presence. With no client connected no input arrives, so the user counts as away.
impl IdleNotifierHandler for AppState {
    fn idle_notifier_state(&mut self) -> &mut IdleNotifierState<Self> {
        self.presence
            .notifier
            .as_mut()
            .expect("only its own global calls this")
    }
}

/// Apps ask to keep the screen on while a window shows (see [`crate::idle_inhibit`]).
impl IdleInhibitHandler for AppState {
    fn inhibit(&mut self, surface: WlSurface) {
        self.presence.inhibitors.add(surface);
        self.idle_inhibitors_changed();
    }

    fn uninhibit(&mut self, surface: WlSurface) {
        self.presence.inhibitors.remove(&surface);
        self.idle_inhibitors_changed();
    }
}

impl AppState {
    pub(super) fn idle_inhibitors_changed(&mut self) {
        let surfaces = self.presence.inhibitors.surfaces().to_vec();
        let windows = surfaces
            .iter()
            .filter_map(|surface| self.window_for_surface(surface))
            .collect();
        for (window_id, active) in self.presence.inhibitors.set_windows(windows) {
            let _ = self
                .event_tx
                .send(CompositorEvent::IdleInhibit { window_id, active });
        }
    }
}
