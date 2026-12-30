//! Calls to other programs on a bus, which may answer late or never.

use std::time::Duration;

use serde::de::DeserializeOwned;
use zbus::zvariant::{as_value, DynamicType, Type};
use zbus::Connection;

/// How long an app may take to answer before the call counts as failed.
pub(crate) const CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// Call `method` and wait for the reply, at most [`CALL_TIMEOUT`].
pub(crate) async fn call<B>(
    conn: &Connection,
    destination: &str,
    path: &str,
    interface: &str,
    method: &str,
    body: &B,
) -> zbus::Result<zbus::Message>
where
    B: serde::Serialize + DynamicType,
{
    let call = conn.call_method(Some(destination), path, Some(interface), method, body);
    tokio::time::timeout(CALL_TIMEOUT, call)
        .await
        .map_err(|_| zbus::Error::Failure(format!("{interface}.{method} timed out")))?
}

/// Property `name`, read into its own type: going through `Value` costs tens of bytes per byte
/// of an image. `None` when the app has no such property or it has another type.
pub(crate) async fn get<T>(
    conn: &Connection,
    destination: &str,
    path: &str,
    interface: &str,
    name: &str,
) -> Option<T>
where
    T: DeserializeOwned + Type,
{
    const PROPERTIES: &str = "org.freedesktop.DBus.Properties";
    let reply = call(
        conn,
        destination,
        path,
        PROPERTIES,
        "Get",
        &(interface, name),
    )
    .await
    .ok()?;
    let body = reply.body();
    let value: as_value::Deserialize<'_, T> = body.deserialize().ok()?;
    Some(value.0)
}

/// Claim `name` unless another program has it; the session works without.
pub(crate) fn claim(conn: &zbus::blocking::Connection, name: &'static str) -> bool {
    use zbus::fdo::{RequestNameFlags, RequestNameReply};
    let flags = RequestNameFlags::DoNotQueue.into();
    match conn.request_name_with_flags(name, flags) {
        Ok(RequestNameReply::PrimaryOwner | RequestNameReply::AlreadyOwner) => true,
        Ok(_) => {
            tracing::warn!(name, "bus name is taken by another program");
            false
        }
        Err(err) => {
            tracing::warn!(name, error = %err, "failed to claim bus name");
            false
        }
    }
}

/// A connection of this process to the local session bus, for one thing it shows there.
/// Its work runs on the Tokio runtime: zbus would otherwise start a thread for each.
pub(crate) struct OwnConnection {
    pub(crate) conn: Connection,
    ticker: tokio::task::JoinHandle<()>,
}

impl OwnConnection {
    pub(crate) async fn session() -> zbus::Result<Self> {
        let conn = zbus::connection::Builder::session()?
            .internal_executor(false)
            .build()
            .await?;
        let executor = conn.clone();
        let ticker = tokio::spawn(async move {
            loop {
                executor.executor().tick().await;
            }
        });
        Ok(Self { conn, ticker })
    }

    /// Leave the bus, which takes back everything shown through the connection.
    pub(crate) async fn close(self) {
        let _ = self.conn.close().await;
        self.ticker.abort();
    }
}
