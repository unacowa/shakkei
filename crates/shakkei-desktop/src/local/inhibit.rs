//! Asks the local desktop to keep the screen on or the computer awake for the session's apps,
//! with the same calls a local app makes. The local desktop drops the requests by itself when
//! this process leaves the bus.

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

use shakkei_proto::desktop::{InhibitKind, SessionInhibitor};
use tracing::debug;
use zbus::Connection;

use crate::dbus::call;

/// `(bus name and interface, object path)` of the local service for a kind of request.
fn service(kind: InhibitKind) -> (&'static str, &'static str) {
    match kind {
        InhibitKind::Screen => (
            "org.freedesktop.ScreenSaver",
            "/org/freedesktop/ScreenSaver",
        ),
        InhibitKind::Sleep => (
            "org.freedesktop.PowerManagement.Inhibit",
            "/org/freedesktop/PowerManagement/Inhibit",
        ),
    }
}

#[derive(Default)]
pub(crate) struct LocalInhibit {
    /// Connected at the first request, so that sessions without one never connect.
    conn: Option<Connection>,
    /// What the local desktop holds for the session, with its cookies.
    held: Vec<(SessionInhibitor, u32)>,
}

impl LocalInhibit {
    /// Make the local desktop hold exactly `wanted`.
    pub(crate) async fn set(&mut self, mut wanted: Vec<SessionInhibitor>) {
        // Keep what is wanted still; end the rest.
        let mut ended = Vec::new();
        for (inhibitor, cookie) in std::mem::take(&mut self.held) {
            match wanted.iter().position(|w| *w == inhibitor) {
                Some(index) => {
                    wanted.swap_remove(index);
                    self.held.push((inhibitor, cookie));
                }
                None => ended.push((inhibitor, cookie)),
            }
        }
        if ended.is_empty() && wanted.is_empty() {
            return;
        }
        let conn = match &self.conn {
            Some(conn) => conn.clone(),
            None => match Connection::session().await {
                Ok(conn) => self.conn.insert(conn).clone(),
                Err(err) => {
                    debug!(error = %err, "no local session bus to keep the screen on with");
                    return;
                }
            },
        };
        for (inhibitor, cookie) in ended {
            let (name, path) = service(inhibitor.kind);
            let _ = call(&conn, name, path, name, "UnInhibit", &(cookie,)).await;
        }
        for inhibitor in wanted {
            let (name, path) = service(inhibitor.kind);
            let body = (inhibitor.app.as_str(), inhibitor.reason.as_str());
            let cookie = match call(&conn, name, path, name, "Inhibit", &body).await {
                Ok(reply) => reply.body().deserialize::<u32>(),
                Err(err) => Err(err),
            };
            match cookie {
                Ok(cookie) => self.held.push((inhibitor, cookie)),
                // A desktop without the service does not turn the screen off this way either.
                Err(err) => debug!(error = %err, "the local desktop took no request to stay awake"),
            }
        }
    }

    pub(crate) async fn close(&mut self) {
        self.set(Vec::new()).await;
        if let Some(conn) = self.conn.take() {
            let _ = conn.close().await;
        }
    }
}
