//! Which window comes to the front: activation tokens, and clicks on notifications.

use smithay::reexports::wayland_server::DisplayHandle;
use std::collections::HashMap;
use std::time::{Duration, Instant};

use calloop::timer::{TimeoutAction, Timer};
use shakkei_proto::WindowId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::wayland::xdg_activation::{
    XdgActivationHandler, XdgActivationState, XdgActivationToken, XdgActivationTokenData,
};
use tracing::{debug, info, warn};

use super::events::CompositorEvent;
use super::launches::launch_owning_process;
use super::AppState;

/// Who may bring a window to the front, and in which order they were there.
pub(super) struct Activation {
    state: XdgActivationState,
    /// See [`PendingClick`].
    clicks: Vec<PendingClick>,
    /// When each window was last activated (a counter), for raising an app's most recent one.
    focus_order: HashMap<WindowId, u64>,
    focus_counter: u64,
}

impl Activation {
    pub(super) fn new(dh: &DisplayHandle) -> Self {
        Self {
            state: XdgActivationState::new::<AppState>(dh),
            clicks: Vec::new(),
            focus_order: HashMap::new(),
            focus_counter: 0,
        }
    }
}

/// How long after a notification click its app may activate a window.
const CLICK_ACTIVATION_WINDOW: Duration = Duration::from_secs(10);

/// How long after a click on a notification itself reached its app we wait for the app to
/// activate a window before raising one of its windows ourselves.
const CLICK_FALLBACK_DELAY: Duration = Duration::from_secs(1);

/// A notification click whose app may raise a window with the client's token.
///
/// The app is handed `session_token` with the click (the spec's `ActivationToken`), and may
/// activate a surface with it, or with a token of its own (Electron's `win.focus()` asks for
/// a new one) while the click is pending. Either way, the client raises that window with
/// `local_token`, which its desktop issued for the click, so the desktop's focus-stealing
/// prevention still applies. If the app activates nothing after a click on the
/// notification itself, the most recently focused window of the posting process is raised
/// (as GNOME Shell does for local apps). The click stays pending after that, so a slow app
/// can still raise the window it wants.
pub(super) struct PendingClick {
    session_token: XdgActivationToken,
    local_token: String,
    pid: Option<i32>,
    default_action: bool,
    /// A window was already raised for it without the app asking.
    fallback_done: bool,
    at: Instant,
}

/// An open window, as `shakkei-server windows` lists it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WindowInfo {
    pub id: WindowId,
    pub title: String,
    pub app_id: String,
    /// The app's process, if known. A service manager can tell from it which app this is.
    pub pid: Option<i32>,
}

impl AppState {
    pub(super) fn note_activated(&mut self, window_id: WindowId) {
        self.activation.focus_counter += 1;
        self.activation
            .focus_order
            .insert(window_id, self.activation.focus_counter);
        if self.activation.focus_order.len() > 1024 {
            let (windows, x11) = (&self.windows, &self.x11.windows);
            self.activation
                .focus_order
                .retain(|id, _| windows.contains_key(id) || x11.contains_key(id));
        }
    }

    /// Forget clicks and session tokens too old to activate anything.
    fn expire_activations(&mut self) {
        self.activation
            .clicks
            .retain(|c| c.at.elapsed() < CLICK_ACTIVATION_WINDOW);
        self.activation
            .state
            .retain_tokens(|_, data| data.timestamp.elapsed() < CLICK_ACTIVATION_WINDOW);
    }

    /// Record a notification click (see [`PendingClick`]) and return the session token for
    /// its app.
    pub(super) fn begin_notification_click(
        &mut self,
        pid: Option<u32>,
        default_action: bool,
        local_token: String,
    ) -> String {
        self.expire_activations();
        let (token, _) = self.activation.state.create_external_token(None);
        let token = token.clone();
        self.activation.clicks.push(PendingClick {
            session_token: token.clone(),
            local_token,
            pid: pid.and_then(|p| i32::try_from(p).ok()),
            default_action,
            fallback_done: false,
            at: Instant::now(),
        });
        token.as_str().to_string()
    }

    /// The click with `session_token` reached its app: if it was on the notification itself,
    /// raise one of the app's windows unless the app activates one soon.
    pub(super) fn schedule_click_fallback(&mut self, session_token: String) {
        let token = XdgActivationToken::from(session_token);
        if !self
            .activation
            .clicks
            .iter()
            .any(|c| c.session_token == token && c.default_action)
        {
            return;
        }
        let timer = Timer::from_duration(CLICK_FALLBACK_DELAY);
        if let Err(err) = self.loop_handle.insert_source(timer, move |_, _, app| {
            app.raise_for_unanswered_click(&token);
            TimeoutAction::Drop
        }) {
            warn!(error = %err, "failed to schedule notification click fallback");
        }
    }

    /// The click with `token` is still pending: its app raised nothing, so raise its most
    /// recently focused window.
    fn raise_for_unanswered_click(&mut self, token: &XdgActivationToken) {
        let Some(click) = self
            .activation
            .clicks
            .iter_mut()
            .find(|c| &c.session_token == token && !c.fallback_done)
        else {
            return;
        };
        click.fallback_done = true;
        let (pid, local_token) = (click.pid, click.local_token.clone());
        let Some(pid) = pid else {
            debug!("notification click from an unknown process; no window to raise");
            return;
        };
        match self.most_recent_window_of(pid) {
            Some(window_id) => {
                info!(
                    window_id,
                    pid, "raising the window of a clicked notification's app"
                );
                let _ = self.event_tx.send(CompositorEvent::ActivateWindow {
                    window_id,
                    activation_token: local_token,
                });
            }
            None => debug!(pid, "clicked notification's app has no window to raise"),
        }
    }

    /// The process of each announced toplevel, Wayland and X11.
    fn window_pids(&self) -> Vec<(WindowId, Option<i32>)> {
        let announced = self.ledger.announced_toplevels().map(|(id, _)| id);
        announced
            .filter_map(|id| {
                if let Some(w) = self.windows.get(&id) {
                    let pid = w
                        .window
                        .toplevel()
                        .and_then(|t| t.wl_surface().client())
                        .and_then(|c| c.get_credentials(&self.display_handle).ok())
                        .map(|creds| creds.pid);
                    return Some((id, pid));
                }
                let w = self.x11.windows.get(&id)?;
                // Not every X11 app sets `_NET_WM_PID`; the X server knows its clients' processes.
                let pid = w.surface.pid().or_else(|| w.surface.get_client_pid().ok());
                let pid = pid.and_then(|p| i32::try_from(p).ok());
                Some((id, pid.filter(|&p| p > 0)))
            })
            .collect()
    }

    /// The announced toplevels that are not dialogs of another window, oldest first.
    pub(super) fn list_windows(&self) -> Vec<WindowInfo> {
        self.window_pids()
            .into_iter()
            .filter_map(|(id, pid)| {
                let toplevel = self.ledger.toplevel(id)?;
                toplevel.dialog_of.parent_id.is_none().then(|| WindowInfo {
                    id,
                    title: toplevel.title.clone(),
                    app_id: toplevel.app_id.clone(),
                    pid,
                })
            })
            .collect()
    }

    /// The most recently focused (else newest) window of process `pid`, or failing that, of
    /// the launch `pid` belongs to (a Flatpak app's bus traffic comes from its D-Bus proxy).
    fn most_recent_window_of(&self, pid: i32) -> Option<WindowId> {
        let windows = self.window_pids();
        let rank = |id: &WindowId| {
            (
                self.activation.focus_order.get(id).copied().unwrap_or(0),
                *id,
            )
        };
        let best = |ids: Vec<WindowId>| ids.into_iter().max_by_key(rank);
        let same_pid: Vec<WindowId> = windows
            .iter()
            .filter(|(_, p)| *p == Some(pid))
            .map(|(id, _)| *id)
            .collect();
        if !same_pid.is_empty() {
            return best(same_pid);
        }
        let launch = launch_owning_process(&self.launches.groups, pid)?;
        best(
            windows
                .iter()
                .filter(|(_, p)| {
                    p.is_some_and(|p| {
                        launch_owning_process(&self.launches.groups, p) == Some(launch)
                    })
                })
                .map(|(id, _)| *id)
                .collect(),
        )
    }

    /// Whether processes `a` and `b` are one app: the same process, or the same launch.
    fn same_app(&self, a: i32, b: i32) -> bool {
        a == b
            || launch_owning_process(&self.launches.groups, a)
                .is_some_and(|l| launch_owning_process(&self.launches.groups, b) == Some(l))
    }
}

impl XdgActivationHandler for AppState {
    fn activation_state(&mut self) -> &mut XdgActivationState {
        &mut self.activation.state
    }

    fn token_created(&mut self, _token: XdgActivationToken, _data: XdgActivationTokenData) -> bool {
        // Apps' own tokens count only while a click from them is pending (see
        // `request_activation`); drop old ones so they cannot pile up.
        self.expire_activations();
        true
    }

    fn request_activation(
        &mut self,
        token: XdgActivationToken,
        token_data: XdgActivationTokenData,
        surface: WlSurface,
    ) {
        self.activation.state.remove_token(&token);
        self.expire_activations();
        let Some(window_id) = self
            .windows
            .iter()
            .find(|(_, w)| {
                w.window
                    .toplevel()
                    .is_some_and(|t| t.wl_surface() == &surface)
            })
            .map(|(&id, _)| id)
        else {
            debug!("activation request for a surface that is no toplevel");
            return;
        };
        let surface_pid = surface
            .client()
            .and_then(|c| c.get_credentials(&self.display_handle).ok())
            .map(|creds| creds.pid);
        // The click this token came with, else the newest pending click from the app
        // activating its own window with a token of its own.
        let pos = self
            .activation
            .clicks
            .iter()
            .position(|c| c.session_token == token)
            .or_else(|| {
                if token_data.timestamp.elapsed() >= CLICK_ACTIVATION_WINDOW {
                    return None;
                }
                let surface_pid = surface_pid?;
                self.activation
                    .clicks
                    .iter()
                    .rposition(|c| c.pid.is_some_and(|p| self.same_app(p, surface_pid)))
            });
        let Some(pos) = pos else {
            debug!(
                window_id,
                "activation request with no notification click; ignored"
            );
            return;
        };
        let click = self.activation.clicks.remove(pos);
        self.activation.state.remove_token(&click.session_token);
        info!(
            window_id,
            default_action = click.default_action,
            own_token = click.session_token != token,
            after_fallback = click.fallback_done,
            "app activated a window for a notification click"
        );
        let _ = self.event_tx.send(CompositorEvent::ActivateWindow {
            window_id,
            activation_token: click.local_token,
        });
    }
}
