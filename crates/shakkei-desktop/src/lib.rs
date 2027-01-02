//! What a desktop's shell does for apps over D-Bus, for a session whose windows are shown
//! somewhere else: notifications, settings, the password store, the list of apps, the tray, screen
//! sharing.
//!
//! The session's end is [`Desktop`]; the end on the computer that shows the windows is
//! [`local`]. Between them go `shakkei_proto` messages, over whatever the caller connects them with.

pub mod apps;
mod dbus;
pub mod inhibit;
pub mod local;
pub mod media;
pub mod notifications;
pub mod settings_portal;
pub mod share;
pub mod tray;
pub mod wallet;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use shakkei_proto::ControlMessage;
use tokio::sync::{mpsc, oneshot};
use tracing::warn;

/// Turns the client desktop's `xdg-activation` token for a click into one of the session for
/// the app with the given process id, so that the app may raise a window with it.
pub type TokenExchange =
    Arc<dyn Fn(Option<u32>, String) -> oneshot::Receiver<String> + Send + Sync>;

/// Where messages for one client connection go.
#[derive(Clone)]
pub(crate) struct ClientSender {
    tx: mpsc::UnboundedSender<ControlMessage>,
    /// Tells the connections apart: a client that took over must not be detached by the end
    /// of the one before.
    pub(crate) generation: u64,
}

impl ClientSender {
    pub(crate) fn send(&self, msg: ControlMessage) {
        let _ = self.tx.send(msg);
    }
}

/// The desktop services of one session that talk to its client. Clones share one state.
#[derive(Clone, Default)]
pub struct Desktop {
    pub notifications: notifications::Notifications,
    tray: tray::Tray,
    inhibit: inhibit::Inhibit,
    media: media::Media,
    pub screen_share: share::ScreenShare,
    last_generation: Arc<AtomicU64>,
}

impl Desktop {
    /// Start the services on the session bus at `dbus_address`. Must run before apps start, in
    /// a Tokio runtime. A service that cannot start is left out with a warning.
    pub fn serve(&self, dbus_address: &str) {
        if let Err(err) = self.notifications.serve(dbus_address) {
            warn!(error = %err, "notification service not started; remote apps cannot show notifications");
        }
        if let Err(err) = self.serve_shell(dbus_address) {
            warn!(error = %format!("{err:#}"), "tray and screen saver service not started");
        }
    }

    /// The services that share one connection.
    fn serve_shell(&self, dbus_address: &str) -> Result<()> {
        let runtime = tokio::runtime::Handle::try_current().context("no Tokio runtime")?;
        let conn = zbus::blocking::connection::Builder::address(dbus_address)
            .context("invalid D-Bus address")?
            .build()
            .context("failed to connect to the session bus")?;
        self.tray.serve(&conn, &runtime)?;
        self.inhibit.serve(&conn, &runtime)?;
        self.media.serve(conn.inner(), &runtime);
        Ok(())
    }

    /// Show the session's tray on the client behind `tx` from now on, everything there is first.
    /// Dropping the link ends it.
    pub fn attach(
        &self,
        tx: mpsc::UnboundedSender<ControlMessage>,
        tokens: TokenExchange,
    ) -> ClientLink {
        let generation = self.last_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let sender = ClientSender { tx, generation };
        self.tray.attach(sender.clone(), tokens);
        self.inhibit.attach(sender.clone());
        self.media.attach(sender);
        self.screen_share.attach(generation);
        ClientLink {
            desktop: self.clone(),
            generation,
        }
    }
}

/// One client connection's use of the [`Desktop`].
pub struct ClientLink {
    desktop: Desktop,
    generation: u64,
}

impl ClientLink {
    /// What the client's user did: [`ControlMessage::Tray`] or [`ControlMessage::Media`].
    pub fn client_sent(&self, msg: ControlMessage) {
        match msg {
            ControlMessage::Tray(msg) => self.desktop.tray.client_sent(msg),
            ControlMessage::Media(msg) => self.desktop.media.client_sent(msg),
            _ => {}
        }
    }
}

impl Drop for ClientLink {
    fn drop(&mut self) {
        self.desktop.tray.detach(self.generation);
        self.desktop.inhibit.detach(self.generation);
        self.desktop.media.detach(self.generation);
        self.desktop.screen_share.detach(self.generation);
    }
}
