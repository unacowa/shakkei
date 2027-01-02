//! Asks this computer's own `org.freedesktop.portal.ScreenCast` to share a screen. Its desktop
//! lets the user pick one, shows that it is shared, and can end that.

use std::collections::HashMap;
use std::future::Future;
use std::os::fd::OwnedFd;

use anyhow::{bail, Context, Result};
use futures_util::{stream, Stream, StreamExt};
use zbus::proxy::CacheProperties;
use zbus::zvariant::{OwnedObjectPath, OwnedValue, Value};
use zbus::Proxy;

use crate::dbus::OwnConnection;

const PORTAL: &str = "org.freedesktop.portal.Desktop";
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
const SCREEN_CAST: &str = "org.freedesktop.portal.ScreenCast";
/// Of `types`.
const MONITOR: u32 = 1;
/// Of `cursor_mode`: the pointer is not shown, or is part of the picture.
const CURSOR_HIDDEN: u32 = 1;
const CURSOR_EMBEDDED: u32 = 2;

type Options = HashMap<&'static str, Value<'static>>;
type Results = HashMap<String, OwnedValue>;

/// A screen the user agreed to share.
pub struct SharedScreen {
    /// A connection to `PipeWire` that shows nothing else.
    pub pipewire: OwnedFd,
    pub node_id: u32,
}

/// The portal, for one share.
pub struct ScreenPortal(OwnConnection);

impl ScreenPortal {
    pub async fn connect() -> Result<Self> {
        let bus = OwnConnection::session().await;
        Ok(Self(bus.context("no session bus")?))
    }

    /// Whether this computer's desktop can share a screen.
    pub async fn has_screens(&self) -> Result<bool> {
        let portal = zbus::proxy::Builder::<Proxy<'_>>::new(&self.0.conn)
            .destination(PORTAL)?
            .path(PORTAL_PATH)?
            .interface(SCREEN_CAST)?
            .cache_properties(CacheProperties::No)
            .build()
            .await?;
        let types: u32 = portal.get_property("AvailableSourceTypes").await?;
        Ok(types & MONITOR != 0)
    }

    /// Let the user pick a screen; `None` if they refuse. The stream has something
    /// once the share has ended. Both the question and the share end with [`Self::close`].
    pub async fn ask(
        &self,
        with_pointer: bool,
    ) -> Result<Option<(SharedScreen, impl Stream<Item = ()>)>> {
        let conn = &self.0.conn;
        let portal = Proxy::new(conn, PORTAL, PORTAL_PATH, SCREEN_CAST).await?;

        let options = HashMap::from([("session_handle_token", Value::from("shakkei"))]);
        let call = |options| async { portal.call("CreateSession", &(options,)).await };
        let Some(created) = self.request("create", options, call).await? else {
            bail!("the portal made no session");
        };
        let session = created.get("session_handle").context("no session")?;
        // A string, by a mistake the portal cannot take back.
        let session = <&str>::try_from(session).map(OwnedObjectPath::try_from)??;
        let interface = "org.freedesktop.portal.Session";
        let session_proxy = Proxy::new(conn, PORTAL, session.clone(), interface).await?;
        let closed = session_proxy.receive_signal("Closed").await?;
        // Without the portal the user could not end it.
        let bus = zbus::fdo::DBusProxy::new(conn).await?;
        let of_portal = [(0, PORTAL)];
        let gone = bus.receive_name_owner_changed_with_args(&of_portal);
        let ended = stream::select(closed.map(|_| ()), gone.await?.map(|_| ()));

        let cursor = if with_pointer {
            CURSOR_EMBEDDED
        } else {
            CURSOR_HIDDEN
        };
        let options = HashMap::from([
            ("types", Value::from(MONITOR)),
            ("multiple", Value::from(false)),
            ("cursor_mode", Value::from(cursor)),
        ]);
        let call = |options| async { portal.call("SelectSources", &(&session, options)).await };
        if self.request("select", options, call).await?.is_none() {
            bail!("the portal has no screens");
        }

        let call = |options| async { portal.call("Start", &(&session, "", options)).await };
        let Some(mut started) = self.request("start", Options::new(), call).await? else {
            return Ok(None);
        };
        let streams = started.remove("streams").context("no streams")?;
        let streams: Vec<(u32, Results)> = streams.try_into().context("odd streams")?;
        let (node_id, _) = streams.into_iter().next().context("no stream")?;

        let options = Options::new();
        let pipewire: zbus::zvariant::OwnedFd = portal
            .call("OpenPipeWireRemote", &(&session, options))
            .await?;
        let pipewire = pipewire.into();
        Ok(Some((SharedScreen { pipewire, node_id }, ended)))
    }

    /// Make a request of the portal with `call`, and wait for its results; `None` if the user
    /// refuses. `name` is not used twice.
    async fn request<C, F>(
        &self,
        name: &str,
        mut options: Options,
        call: C,
    ) -> Result<Option<Results>>
    where
        C: FnOnce(Options) -> F,
        F: Future<Output = zbus::Result<OwnedObjectPath>>,
    {
        let conn = &self.0.conn;
        let me = conn.unique_name().context("no name on the bus")?;
        let me = me.trim_start_matches(':').replace('.', "_");
        let token = format!("shakkei_{name}");
        // Listens before it asks, or the answer could come first.
        let path = format!("{PORTAL_PATH}/request/{me}/{token}");
        let interface = "org.freedesktop.portal.Request";
        let request = Proxy::new(conn, PORTAL, path, interface).await?;
        let mut responses = request.receive_signal("Response").await?;
        options.insert("handle_token", Value::from(token));
        call(options).await?;
        let response = responses.next().await.context("the portal is gone")?;
        let (response, results): (u32, Results) = response.body().deserialize()?;
        match response {
            0 => Ok(Some(results)),
            1 => Ok(None),
            _ => bail!("the portal failed to {name}"),
        }
    }

    pub async fn close(self) {
        self.0.close().await;
    }
}
