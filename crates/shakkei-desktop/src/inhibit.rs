//! The session's `org.freedesktop.ScreenSaver` and `org.freedesktop.PowerManagement.Inhibit`:
//! apps ask here to keep the screen on or the computer awake, and the client asks the same of
//! its own desktop while it is connected (see [`crate::local`]).
//!
//! As in PowerDevil, a request lasts until the app takes it back or leaves the bus. These
//! requests name no window; the ones that do come over Wayland (`zwp_idle_inhibit_manager_v1`)
//! and are the compositor's.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

use std::sync::{Arc, Mutex, PoisonError};

use futures_util::StreamExt;
use shakkei_proto::desktop::{clamp_text, IdleInhibit, InhibitKind, SessionInhibitor};
use shakkei_proto::ControlMessage;
use tracing::{debug, info};
use zbus::object_server::SignalEmitter;

use crate::dbus::claim;
use crate::ClientSender;

const SCREEN_SAVER_NAME: &str = "org.freedesktop.ScreenSaver";
/// The spec's path, and the one KDE's apps use.
const SCREEN_SAVER_PATHS: [&str; 2] = ["/org/freedesktop/ScreenSaver", "/ScreenSaver"];
const POWER_NAME: &str = "org.freedesktop.PowerManagement.Inhibit";
const POWER_PATH: &str = "/org/freedesktop/PowerManagement/Inhibit";
/// Most requests held at once; an app that leaks them gets errors beyond this.
const MAX_HELD: usize = 256;

/// The requests apps hold. Clones share one state; without [`Inhibit::serve`] there are none.
#[derive(Clone, Default)]
pub struct Inhibit {
    state: Arc<Mutex<State>>,
}

#[derive(Default)]
struct State {
    held: Vec<Held>,
    last_cookie: u32,
    client: Option<ClientSender>,
}

struct Held {
    cookie: u32,
    /// The unique bus name of the app's connection.
    owner: String,
    inhibitor: SessionInhibitor,
}

impl State {
    /// Tell the client what is held now.
    fn publish(&self) {
        if let Some(client) = &self.client {
            let list = self.held.iter().map(|h| h.inhibitor.clone()).collect();
            client.send(ControlMessage::IdleInhibit(IdleInhibit::Session(list)));
        }
    }

    fn has(&self, kind: InhibitKind) -> bool {
        self.held.iter().any(|h| h.inhibitor.kind == kind)
    }
}

impl Inhibit {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn add(
        &self,
        kind: InhibitKind,
        owner: Option<String>,
        app: String,
        reason: String,
    ) -> zbus::fdo::Result<u32> {
        let mut state = self.state();
        let Some(owner) = owner.filter(|_| state.held.len() < MAX_HELD) else {
            return Err(zbus::fdo::Error::LimitsExceeded("too many requests".into()));
        };
        let cookie = loop {
            state.last_cookie = state.last_cookie.wrapping_add(1);
            let cookie = state.last_cookie;
            if cookie != 0 && state.held.iter().all(|h| h.cookie != cookie) {
                break cookie;
            }
        };
        let inhibitor = SessionInhibitor {
            kind,
            app: clamp_text(app),
            reason: clamp_text(reason),
        };
        debug!(?inhibitor, cookie, "an app asks to stay awake");
        state.held.push(Held {
            cookie,
            owner,
            inhibitor,
        });
        state.publish();
        Ok(cookie)
    }

    /// Whether a request ended.
    fn remove(&self, ended: impl Fn(&Held) -> bool) -> bool {
        let mut state = self.state();
        let before = state.held.len();
        state.held.retain(|h| !ended(h));
        let changed = state.held.len() != before;
        if changed {
            state.publish();
        }
        changed
    }

    /// Answer the apps on `conn`. A name another program has is left to it.
    pub(crate) fn serve(
        &self,
        conn: &zbus::blocking::Connection,
        runtime: &tokio::runtime::Handle,
    ) -> zbus::Result<()> {
        for path in SCREEN_SAVER_PATHS {
            conn.object_server().at(path, ScreenSaver(self.clone()))?;
        }
        conn.object_server().at(POWER_PATH, Power(self.clone()))?;
        let served = [claim(conn, SCREEN_SAVER_NAME), claim(conn, POWER_NAME)];
        if !served.contains(&true) {
            return Ok(());
        }
        // A request ends with the app's connection, as in PowerDevil.
        let (this, conn) = (self.clone(), conn.inner().clone());
        runtime.spawn(async move {
            let Ok(dbus) = zbus::fdo::DBusProxy::new(&conn).await else {
                return;
            };
            let Ok(mut owners) = dbus.receive_name_owner_changed().await else {
                return;
            };
            let emitter = SignalEmitter::new(&conn, POWER_PATH).ok();
            while let Some(change) = owners.next().await {
                let Ok(args) = change.args() else {
                    continue;
                };
                if args.new_owner().is_some() {
                    continue;
                }
                let name = args.name().as_str();
                if this.remove(|h| h.owner == name) {
                    let held = this.state().has(InhibitKind::Sleep);
                    if let Some(emitter) = &emitter {
                        let _ = Power::has_inhibit_changed(emitter, held).await;
                    }
                }
            }
        });
        info!("answering apps that ask to keep the screen on");
        Ok(())
    }

    pub(crate) fn attach(&self, client: ClientSender) {
        let mut state = self.state();
        state.client = Some(client);
        state.publish();
    }

    pub(crate) fn detach(&self, generation: u64) {
        let mut state = self.state();
        if state
            .client
            .as_ref()
            .is_some_and(|c| c.generation == generation)
        {
            state.client = None;
        }
    }
}

fn sender(header: &zbus::message::Header<'_>) -> Option<String> {
    header.sender().map(ToString::to_string)
}

struct ScreenSaver(Inhibit);

#[zbus::interface(name = "org.freedesktop.ScreenSaver")]
impl ScreenSaver {
    fn inhibit(
        &self,
        #[zbus(header)] header: zbus::message::Header<'_>,
        application_name: String,
        reason_for_inhibit: String,
    ) -> zbus::fdo::Result<u32> {
        let (kind, owner) = (InhibitKind::Screen, sender(&header));
        self.0
            .add(kind, owner, application_name, reason_for_inhibit)
    }

    fn un_inhibit(&self, cookie: u32) {
        self.0
            .remove(|h| h.cookie == cookie && h.inhibitor.kind == InhibitKind::Screen);
    }

    /// The session has no screen saver that could be active.
    fn get_active(&self) -> bool {
        false
    }

    fn simulate_user_activity(&self) {}
}

struct Power(Inhibit);

#[zbus::interface(name = "org.freedesktop.PowerManagement.Inhibit")]
impl Power {
    async fn inhibit(
        &self,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
        application: String,
        reason: String,
    ) -> zbus::fdo::Result<u32> {
        let cookie = self
            .0
            .add(InhibitKind::Sleep, sender(&header), application, reason)?;
        let _ = Self::has_inhibit_changed(&emitter, true).await;
        Ok(cookie)
    }

    async fn un_inhibit(&self, #[zbus(signal_emitter)] emitter: SignalEmitter<'_>, cookie: u32) {
        if self
            .0
            .remove(|h| h.cookie == cookie && h.inhibitor.kind == InhibitKind::Sleep)
        {
            let held = self.0.state().has(InhibitKind::Sleep);
            let _ = Self::has_inhibit_changed(&emitter, held).await;
        }
    }

    fn has_inhibit(&self) -> bool {
        self.0.state().has(InhibitKind::Sleep)
    }

    #[zbus(signal)]
    async fn has_inhibit_changed(
        emitter: &SignalEmitter<'_>,
        has_inhibit: bool,
    ) -> zbus::Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc;

    fn lists(rx: &mut mpsc::UnboundedReceiver<ControlMessage>) -> Vec<Vec<String>> {
        std::iter::from_fn(|| rx.try_recv().ok())
            .map(|msg| match msg {
                ControlMessage::IdleInhibit(IdleInhibit::Session(list)) => {
                    list.into_iter().map(|i| i.app).collect()
                }
                other => panic!("unexpected {other:?}"),
            })
            .collect()
    }

    #[test]
    fn a_client_gets_what_is_held_and_every_change() {
        let inhibit = Inhibit::default();
        let screen = InhibitKind::Screen;
        let a = inhibit
            .add(screen, Some(":1.1".into()), "a".into(), "video".into())
            .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        inhibit.attach(ClientSender { tx, generation: 1 });
        assert_eq!(lists(&mut rx), vec![vec!["a"]]);

        let b = inhibit
            .add(screen, Some(":1.2".into()), "b".into(), "call".into())
            .unwrap();
        assert_ne!(a, b);
        // The app left the bus without taking its request back.
        assert!(inhibit.remove(|h| h.owner == ":1.1"));
        assert!(!inhibit.remove(|h| h.cookie == a));
        assert_eq!(lists(&mut rx), vec![vec!["a", "b"], vec!["b"]]);

        // A client that took over is not cut off by the end of the one before.
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        inhibit.attach(ClientSender {
            tx: tx2,
            generation: 2,
        });
        inhibit.detach(1);
        assert!(inhibit.remove(|h| h.cookie == b));
        assert_eq!(lists(&mut rx2), vec![vec!["b"], vec![]]);
    }

    #[test]
    fn a_call_without_a_sender_holds_nothing() {
        let inhibit = Inhibit::default();
        assert!(inhibit
            .add(InhibitKind::Sleep, None, "a".into(), String::new())
            .is_err());
        assert!(!inhibit.state().has(InhibitKind::Sleep));
    }
}
