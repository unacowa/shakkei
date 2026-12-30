//! The session's system tray: `org.kde.StatusNotifierWatcher` on the session bus, and the host
//! that reads the apps' items for the client, which shows them in its own desktop's tray
//! (see [`crate::local`]).
//!
//! As in Plasma's watcher, a host always counts as registered, so apps never fall back to the
//! X11 tray, and an item is known by `service + path`. The client asks for a menu when its
//! desktop opens it; nothing of a menu is kept here.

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

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use futures_util::StreamExt;
use shakkei_proto::desktop::{
    clamp_text, MenuNode, MenuReply, MenuRequest, MenuValue, TrayAction, TrayIcon, TrayImage,
    TrayItem, TrayMessage, MAX_DESKTOP_FILE_BYTES, MAX_DESKTOP_ITEMS, MAX_MENU_NODES,
    MAX_MENU_PROPERTIES, MAX_TRAY_IMAGES, MAX_TRAY_IMAGE_DIM,
};
use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use zbus::object_server::SignalEmitter;
use zbus::zvariant::{OwnedObjectPath, OwnedValue, Value};
use zbus::Connection;

use crate::dbus::{call, claim, get};
use crate::{ClientSender, TokenExchange};

const WATCHER_NAME: &str = "org.kde.StatusNotifierWatcher";
const WATCHER_PATH: &str = "/StatusNotifierWatcher";
const ITEM_INTERFACE: &str = "org.kde.StatusNotifierItem";
const MENU_INTERFACE: &str = "com.canonical.dbusmenu";
const DEFAULT_ITEM_PATH: &str = "/StatusNotifierItem";
/// Bus names of the items a client shows (see [`crate::local`]). Never an app's: a client on
/// the session's own bus would otherwise show its own items again, without end.
pub(crate) const MIRROR_NAME_PREFIX: &str = "org.shakkei.StatusNotifierItem-";
/// Submenus deeper than this are left out.
const MAX_MENU_DEPTH: u16 = 8;

/// `(width, height, ARGB32 big-endian)`, as `IconPixmap` carries images.
pub(crate) type Pixmap = (i32, i32, Vec<u8>);

/// The session's tray. Clones share one state; without [`Tray::serve`] it stays empty.
#[derive(Clone, Default)]
pub struct Tray {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Inner {
    events: OnceLock<mpsc::UnboundedSender<Event>>,
    /// `RegisteredStatusNotifierItems`.
    registered: Mutex<Vec<String>>,
}

enum Event {
    Register {
        service: String,
        owner: String,
        path: String,
    },
    Fetched {
        id: u32,
        item: Option<Box<Fetched>>,
    },
    Attach(ClientSender, TokenExchange),
    Detach(u64),
    Client(TrayMessage),
}

struct Fetched {
    item: TrayItem,
    menu_path: Option<String>,
}

impl Tray {
    fn send(&self, event: Event) {
        if let Some(events) = self.inner.events.get() {
            let _ = events.send(event);
        }
    }

    fn registered(&self) -> std::sync::MutexGuard<'_, Vec<String>> {
        self.inner
            .registered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Become the session's tray on `conn`. Must run before apps start: those that find no
    /// watcher use the X11 tray instead, which nothing shows.
    pub(crate) fn serve(
        &self,
        conn: &zbus::blocking::Connection,
        runtime: &tokio::runtime::Handle,
    ) -> zbus::Result<()> {
        if self.inner.events.get().is_some() {
            return Ok(());
        }
        conn.object_server()
            .at(WATCHER_PATH, Watcher(self.clone()))?;
        if !claim(conn, WATCHER_NAME) {
            return Ok(());
        }
        let (tx, rx) = mpsc::unbounded_channel();
        if self.inner.events.set(tx.clone()).is_err() {
            return Ok(());
        }
        let host = Host {
            conn: conn.inner().clone(),
            tray: self.clone(),
            events: tx,
            items: HashMap::new(),
            last_id: 0,
            client: None,
        };
        runtime.spawn(host.run(rx));
        info!(bus_name = WATCHER_NAME, "tray started");
        Ok(())
    }

    /// Show the items on the client behind `client` from now on.
    pub(crate) fn attach(&self, client: ClientSender, tokens: TokenExchange) {
        self.send(Event::Attach(client, tokens));
    }

    pub(crate) fn detach(&self, generation: u64) {
        self.send(Event::Detach(generation));
    }

    /// What the client's user did with an item.
    pub(crate) fn client_sent(&self, msg: TrayMessage) {
        self.send(Event::Client(msg));
    }
}

struct Watcher(Tray);

#[zbus::interface(name = "org.kde.StatusNotifierWatcher")]
impl Watcher {
    /// `service` is a bus name, or (libappindicator) the object path of the caller's item.
    async fn register_status_notifier_item(
        &self,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(connection)] conn: &Connection,
        service: String,
    ) {
        let sender = header.sender().map(ToString::to_string);
        let (service, path) = if service.starts_with('/') {
            let Some(sender) = sender else {
                return;
            };
            (sender, service)
        } else {
            (service, DEFAULT_ITEM_PATH.to_string())
        };
        if service.starts_with(MIRROR_NAME_PREFIX) {
            debug!(service, "not showing a client's own tray item");
            return;
        }
        let owner = if service.starts_with(':') {
            Some(service.clone())
        } else {
            name_owner(conn, &service).await
        };
        let Some(owner) = owner else {
            debug!(service, "tray item registered by a name nobody owns");
            return;
        };
        self.0.send(Event::Register {
            service,
            owner,
            path,
        });
    }

    fn register_status_notifier_host(&self, _service: String) {}

    #[zbus(property)]
    fn registered_status_notifier_items(&self) -> Vec<String> {
        self.0.registered().clone()
    }

    #[zbus(property)]
    fn is_status_notifier_host_registered(&self) -> bool {
        true
    }

    #[zbus(property)]
    fn protocol_version(&self) -> i32 {
        0
    }

    #[zbus(signal)]
    async fn status_notifier_item_registered(
        emitter: &SignalEmitter<'_>,
        service: &str,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn status_notifier_item_unregistered(
        emitter: &SignalEmitter<'_>,
        service: &str,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn status_notifier_host_registered(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

/// Every signal of `interface` on the bus.
async fn signals(conn: &Connection, interface: &str) -> zbus::Result<zbus::MessageStream> {
    let rule = format!("type='signal',interface='{interface}'");
    zbus::MessageStream::for_match_rule(rule.as_str(), conn, Some(256)).await
}

async fn name_owner(conn: &Connection, name: &str) -> Option<String> {
    let name = zbus::names::BusName::try_from(name).ok()?;
    let dbus = zbus::fdo::DBusProxy::new(conn).await.ok()?;
    Some(dbus.get_name_owner(name).await.ok()?.to_string())
}

struct Item {
    /// `service + path`, what the watcher lists.
    registered_as: String,
    /// The unique name of the app's connection.
    owner: String,
    path: String,
    menu_path: Option<String>,
    /// What the client was told; `None` until the app has answered once.
    shown: Option<TrayItem>,
    fetching: bool,
    /// The app signalled a change while its properties were being read.
    stale: bool,
}

struct Client {
    sender: ClientSender,
    tokens: TokenExchange,
}

struct Host {
    conn: Connection,
    tray: Tray,
    events: mpsc::UnboundedSender<Event>,
    items: HashMap<u32, Item>,
    last_id: u32,
    client: Option<Client>,
}

impl Host {
    async fn run(mut self, mut events: mpsc::UnboundedReceiver<Event>) {
        let (Ok(mut item_signals), Ok(mut menu_signals)) = (
            signals(&self.conn, ITEM_INTERFACE).await,
            signals(&self.conn, MENU_INTERFACE).await,
        ) else {
            warn!("tray cannot listen to the apps' signals");
            return;
        };
        let owners = async {
            let dbus = zbus::fdo::DBusProxy::new(&self.conn).await?;
            dbus.receive_name_owner_changed().await
        };
        let Ok(mut owners) = owners.await else {
            warn!("tray cannot watch the apps' connections");
            return;
        };
        let emitter = SignalEmitter::new(&self.conn, WATCHER_PATH).ok();
        if let Some(emitter) = &emitter {
            let _ = Watcher::status_notifier_host_registered(emitter).await;
        }
        loop {
            tokio::select! {
                event = events.recv() => match event {
                    Some(event) => self.handle(event, emitter.as_ref()).await,
                    None => break,
                },
                Some(Ok(msg)) = item_signals.next() => {
                    let header = msg.header();
                    let (Some(sender), Some(path)) = (header.sender(), header.path()) else {
                        continue;
                    };
                    let ids: Vec<u32> = self
                        .items
                        .iter()
                        .filter(|(_, i)| i.owner == sender.as_str() && i.path == path.as_str())
                        .map(|(id, _)| *id)
                        .collect();
                    for id in ids {
                        self.fetch(id);
                    }
                }
                Some(Ok(msg)) = menu_signals.next() => self.menu_signal(&msg),
                Some(change) = owners.next() => {
                    let Ok(args) = change.args() else {
                        continue;
                    };
                    if args.new_owner().is_none() {
                        self.owner_gone(args.name().as_str(), emitter.as_ref()).await;
                    }
                }
            }
        }
    }

    fn to_client(&self, msg: TrayMessage) {
        if let Some(client) = &self.client {
            client.sender.send(ControlMessage::Tray(msg));
        }
    }

    async fn handle(&mut self, event: Event, emitter: Option<&SignalEmitter<'_>>) {
        match event {
            Event::Register {
                service,
                owner,
                path,
            } => {
                let known = self
                    .items
                    .values()
                    .any(|i| i.owner == owner && i.path == path);
                if known || self.items.len() >= MAX_DESKTOP_ITEMS {
                    return;
                }
                self.last_id = self.last_id.wrapping_add(1);
                let id = self.last_id;
                self.items.insert(
                    id,
                    Item {
                        registered_as: format!("{service}{path}"),
                        owner,
                        path,
                        menu_path: None,
                        shown: None,
                        fetching: false,
                        stale: false,
                    },
                );
                self.fetch(id);
            }
            Event::Fetched { id, item: fetched } => {
                let Some(item) = self.items.get_mut(&id) else {
                    return;
                };
                item.fetching = false;
                let first = item.shown.is_none();
                match fetched {
                    Some(fetched) => {
                        let Fetched {
                            item: new,
                            menu_path,
                        } = *fetched;
                        item.menu_path = menu_path;
                        if item.shown.as_ref() != Some(&new) {
                            item.shown = Some(new.clone());
                            self.to_client(TrayMessage::Item(Box::new(new)));
                        }
                    }
                    // Not an item after all (Plasma's watcher checks the same way).
                    None if first => {
                        self.items.remove(&id);
                        return;
                    }
                    None => {}
                }
                let Some(item) = self.items.get_mut(&id) else {
                    return;
                };
                if first {
                    let registered_as = item.registered_as.clone();
                    self.tray.registered().push(registered_as.clone());
                    if let Some(emitter) = emitter {
                        let _ =
                            Watcher::status_notifier_item_registered(emitter, &registered_as).await;
                    }
                }
                if std::mem::take(&mut item.stale) {
                    self.fetch(id);
                }
            }
            Event::Attach(sender, tokens) => {
                self.client = Some(Client { sender, tokens });
                for item in self.items.values().filter_map(|i| i.shown.clone()) {
                    self.to_client(TrayMessage::Item(Box::new(item)));
                }
            }
            Event::Detach(generation) => {
                if self
                    .client
                    .as_ref()
                    .is_some_and(|c| c.sender.generation == generation)
                {
                    self.client = None;
                }
            }
            Event::Client(msg) => self.client_sent(msg),
        }
    }

    /// Read the item's properties again, off this task: an app may take long to answer.
    fn fetch(&mut self, id: u32) {
        let Some(item) = self.items.get_mut(&id) else {
            return;
        };
        if item.fetching {
            item.stale = true;
            return;
        }
        item.fetching = true;
        let (conn, events) = (self.conn.clone(), self.events.clone());
        let (owner, path) = (item.owner.clone(), item.path.clone());
        tokio::spawn(async move {
            let item = fetch_item(&conn, id, &owner, &path).await.map(Box::new);
            let _ = events.send(Event::Fetched { id, item });
        });
    }

    async fn owner_gone(&mut self, name: &str, emitter: Option<&SignalEmitter<'_>>) {
        let gone: Vec<u32> = self
            .items
            .iter()
            .filter(|(_, i)| i.owner == name)
            .map(|(id, _)| *id)
            .collect();
        for id in gone {
            let Some(item) = self.items.remove(&id) else {
                continue;
            };
            if item.shown.is_none() {
                continue;
            }
            self.tray.registered().retain(|r| *r != item.registered_as);
            if let Some(emitter) = emitter {
                let _ =
                    Watcher::status_notifier_item_unregistered(emitter, &item.registered_as).await;
            }
            self.to_client(TrayMessage::Removed { id });
        }
    }

    /// `LayoutUpdated` or `ItemsPropertiesUpdated` of some app's menu.
    fn menu_signal(&self, msg: &zbus::Message) {
        if self.client.is_none() {
            return;
        }
        let header = msg.header();
        let (Some(sender), Some(path), Some(member)) =
            (header.sender(), header.path(), header.member())
        else {
            return;
        };
        let Some((&id, _)) = self.items.iter().find(|(_, i)| {
            i.owner == sender.as_str() && i.menu_path.as_deref() == Some(path.as_str())
        }) else {
            return;
        };
        let body = msg.body();
        match member.as_str() {
            "LayoutUpdated" => {
                if let Ok((revision, parent)) = body.deserialize::<(u32, i32)>() {
                    self.to_client(TrayMessage::MenuChanged {
                        id,
                        revision,
                        parent,
                    });
                }
            }
            "ItemsPropertiesUpdated" => {
                type Updated = Vec<(i32, HashMap<String, OwnedValue>)>;
                type Removed = Vec<(i32, Vec<String>)>;
                if let Ok((updated, removed)) = body.deserialize::<(Updated, Removed)>() {
                    let updated = updated
                        .into_iter()
                        .take(MAX_MENU_NODES)
                        .map(|(entry, properties)| (entry, menu_properties(&properties)))
                        .collect();
                    let removed = removed
                        .into_iter()
                        .take(MAX_MENU_NODES)
                        .map(|(entry, names)| {
                            let names = names.into_iter().take(MAX_MENU_PROPERTIES);
                            (entry, names.map(clamp_text).collect())
                        })
                        .collect();
                    self.to_client(TrayMessage::MenuProperties {
                        id,
                        updated,
                        removed,
                    });
                }
            }
            _ => {}
        }
    }

    fn client_sent(&self, msg: TrayMessage) {
        let Some(client) = &self.client else {
            return;
        };
        match msg {
            TrayMessage::Action {
                id,
                action,
                activation_token,
            } => {
                let Some(item) = self.items.get(&id) else {
                    return;
                };
                let conn = self.conn.clone();
                let (owner, path) = (item.owner.clone(), item.path.clone());
                let menu_path = item.menu_path.clone();
                let tokens = client.tokens.clone();
                tokio::spawn(async move {
                    if let Some(local_token) = activation_token {
                        provide_token(&conn, &owner, &path, &tokens, local_token).await;
                    }
                    let result = match action {
                        TrayAction::Activate => item_call(&conn, &owner, &path, "Activate").await,
                        TrayAction::SecondaryActivate => {
                            item_call(&conn, &owner, &path, "SecondaryActivate").await
                        }
                        TrayAction::ContextMenu => {
                            item_call(&conn, &owner, &path, "ContextMenu").await
                        }
                        TrayAction::Scroll { delta, orientation } => {
                            let body = (delta, orientation.as_str());
                            call(&conn, &owner, &path, ITEM_INTERFACE, "Scroll", &body).await
                        }
                        TrayAction::MenuEvent { entry, event } => {
                            let Some(menu_path) = menu_path else {
                                return;
                            };
                            let body = (entry, event.as_str(), Value::from(0i32), 0u32);
                            call(&conn, &owner, &menu_path, MENU_INTERFACE, "Event", &body).await
                        }
                    };
                    if let Err(err) = result {
                        debug!(error = %err, "tray item did not take the user's action");
                    }
                });
            }
            TrayMessage::MenuRequest { id, request, what } => {
                let sender = client.sender.clone();
                let target = self
                    .items
                    .get(&id)
                    .and_then(|i| Some((i.owner.clone(), i.menu_path.clone()?)));
                let conn = self.conn.clone();
                tokio::spawn(async move {
                    let reply = match target {
                        Some((owner, path)) => menu_request(&conn, &owner, &path, what).await,
                        None => None,
                    };
                    let reply = reply.unwrap_or(MenuReply::Failed);
                    sender.send(ControlMessage::Tray(TrayMessage::MenuReply {
                        request,
                        reply,
                    }));
                });
            }
            // Server -> Client messages.
            TrayMessage::Item(_)
            | TrayMessage::Removed { .. }
            | TrayMessage::MenuChanged { .. }
            | TrayMessage::MenuProperties { .. }
            | TrayMessage::MenuReply { .. } => {}
        }
    }
}

/// `Activate` and the like take the position of the click, which the session cannot know.
async fn item_call(
    conn: &Connection,
    owner: &str,
    path: &str,
    method: &str,
) -> zbus::Result<zbus::Message> {
    call(conn, owner, path, ITEM_INTERFACE, method, &(0i32, 0i32)).await
}

/// Give the app a token of the session for the click the client's desktop allowed, as Plasma
/// does before `Activate`.
async fn provide_token(
    conn: &Connection,
    owner: &str,
    path: &str,
    tokens: &TokenExchange,
    local_token: String,
) {
    let pid = async {
        let name = zbus::names::BusName::try_from(owner).ok()?;
        let dbus = zbus::fdo::DBusProxy::new(conn).await.ok()?;
        dbus.get_connection_unix_process_id(name).await.ok()
    };
    let pid = pid.await;
    let Ok(Ok(token)) =
        tokio::time::timeout(crate::dbus::CALL_TIMEOUT, tokens(pid, local_token)).await
    else {
        return;
    };
    // Items older than the method do not have it.
    let method = "ProvideXdgActivationToken";
    let _ = call(
        conn,
        owner,
        path,
        ITEM_INTERFACE,
        method,
        &(token.as_str(),),
    )
    .await;
}

async fn menu_request(
    conn: &Connection,
    owner: &str,
    path: &str,
    what: MenuRequest,
) -> Option<MenuReply> {
    match what {
        MenuRequest::AboutToShow { parent } => {
            let reply = call(conn, owner, path, MENU_INTERFACE, "AboutToShow", &(parent,)).await;
            let needs_update = reply.ok()?.body().deserialize::<bool>().ok()?;
            Some(MenuReply::AboutToShow { needs_update })
        }
        MenuRequest::Layout { parent, depth } => {
            let body = (parent, depth, Vec::<&str>::new());
            let reply = call(conn, owner, path, MENU_INTERFACE, "GetLayout", &body)
                .await
                .ok()?;
            let body = reply.body();
            let (revision, root): (u32, Layout) = body.deserialize().ok()?;
            Some(MenuReply::Layout {
                revision,
                nodes: flatten_menu(&root),
            })
        }
    }
}

/// An entry of a menu as `GetLayout` gives it: `(ia{sv}av)`, the children as variants of the
/// same.
type Layout = (i32, HashMap<String, OwnedValue>, Vec<OwnedValue>);

/// The entries of a `GetLayout` reply, parents first.
fn flatten_menu(root: &Layout) -> Vec<MenuNode> {
    let (id, properties, children) = root;
    let mut nodes = vec![MenuNode {
        id: *id,
        depth: 0,
        properties: menu_properties(properties),
    }];
    // Last child first, so the first one is taken next.
    let mut todo: Vec<(&Value<'_>, u16)> = children.iter().rev().map(|c| (&**c, 1)).collect();
    while let Some((value, depth)) = todo.pop() {
        if nodes.len() >= MAX_MENU_NODES {
            break;
        }
        let Value::Structure(entry) = unwrap_variant(value) else {
            continue;
        };
        let [Value::I32(id), Value::Dict(properties), Value::Array(children)] = entry.fields()
        else {
            continue;
        };
        let properties = properties
            .iter()
            .filter_map(|(name, value)| match name {
                Value::Str(name) => Some((name.as_str(), value)),
                _ => None,
            })
            .filter_map(|(name, value)| Some((clamp_text(name.to_string()), menu_value(value)?)))
            .take(MAX_MENU_PROPERTIES)
            .collect();
        nodes.push(MenuNode {
            id: *id,
            depth,
            properties,
        });
        if depth < MAX_MENU_DEPTH {
            let children: Vec<&Value<'_>> = children.iter().collect();
            todo.extend(children.into_iter().rev().map(|c| (c, depth + 1)));
        }
    }
    nodes
}

fn unwrap_variant<'a, 'v>(mut value: &'a Value<'v>) -> &'a Value<'v> {
    while let Value::Value(inner) = value {
        value = inner;
    }
    value
}

fn menu_properties(properties: &HashMap<String, OwnedValue>) -> Vec<(String, MenuValue)> {
    properties
        .iter()
        .filter_map(|(name, value)| Some((clamp_text(name.clone()), menu_value(value)?)))
        .take(MAX_MENU_PROPERTIES)
        .collect()
}

/// A menu property the client can show; the spec's types only.
fn menu_value(value: &Value<'_>) -> Option<MenuValue> {
    Some(match unwrap_variant(value) {
        Value::Str(s) => MenuValue::Str(clamp_text(s.to_string())),
        Value::Bool(b) => MenuValue::Bool(*b),
        Value::I32(i) => MenuValue::Int(*i),
        Value::Array(array) if array.len() <= MAX_DESKTOP_FILE_BYTES => {
            let mut bytes = Vec::new();
            let mut keys = Vec::new();
            for element in array.iter() {
                match element {
                    Value::U8(b) => bytes.push(*b),
                    Value::Array(combination) => keys.push(
                        combination
                            .iter()
                            .filter_map(|key| match key {
                                Value::Str(key) => Some(clamp_text(key.to_string())),
                                _ => None,
                            })
                            .take(8)
                            .collect(),
                    ),
                    _ => return None,
                }
            }
            if keys.is_empty() {
                MenuValue::Bytes(bytes)
            } else {
                keys.truncate(8);
                MenuValue::Keys(keys)
            }
        }
        _ => return None,
    })
}

/// The item's properties, each read on its own (see [`get`]). `None` when the app answers
/// none of the ones an item must have.
async fn fetch_item(conn: &Connection, id: u32, owner: &str, path: &str) -> Option<Fetched> {
    let text = |name: &'static str| async move {
        let value: Option<String> = get(conn, owner, path, ITEM_INTERFACE, name).await;
        value.map(clamp_text)
    };
    let pixmaps = |name: &'static str| async move {
        let value: Option<Vec<Pixmap>> = get(conn, owner, path, ITEM_INTERFACE, name).await;
        value.unwrap_or_default()
    };
    let tooltip = async {
        type ToolTip = (String, Vec<Pixmap>, String, String);
        let value: Option<ToolTip> = get(conn, owner, path, ITEM_INTERFACE, "ToolTip").await;
        value.unwrap_or_default()
    };
    let menu = get::<OwnedObjectPath>(conn, owner, path, ITEM_INTERFACE, "Menu");
    let is_menu = get::<bool>(conn, owner, path, ITEM_INTERFACE, "ItemIsMenu");
    let (category, app_id, title, status, theme_path) = tokio::join!(
        text("Category"),
        text("Id"),
        text("Title"),
        text("Status"),
        text("IconThemePath")
    );
    let (icon_name, overlay_name, attention_name) = tokio::join!(
        text("IconName"),
        text("OverlayIconName"),
        text("AttentionIconName")
    );
    let (icon, overlay, attention, tooltip, menu, is_menu) = tokio::join!(
        pixmaps("IconPixmap"),
        pixmaps("OverlayIconPixmap"),
        pixmaps("AttentionIconPixmap"),
        tooltip,
        menu,
        is_menu
    );
    if app_id.is_none() && status.is_none() && icon_name.is_none() && icon.is_empty() {
        return None;
    }
    // Libappindicator says "/NO_DBUSMENU" when the item has none.
    let menu_path = menu
        .map(|path| path.as_str().to_string())
        .filter(|path| path != "/" && path != "/NO_DBUSMENU");
    let has_menu = menu_path.is_some();
    let (tooltip_icon_name, tooltip_pixmaps, tooltip_title, tooltip_text) = tooltip;
    // Looking an icon up reads the themes' directories.
    let item = tokio::task::spawn_blocking(move || {
        let theme_path = theme_path.unwrap_or_default();
        let make = |name: Option<String>, pixmaps: Vec<Pixmap>| {
            tray_icon(name.unwrap_or_default(), pixmaps, &theme_path)
        };
        TrayItem {
            id,
            category: category.unwrap_or_default(),
            app_id: app_id.unwrap_or_default(),
            title: title.unwrap_or_default(),
            status: status.unwrap_or_else(|| "Active".to_string()),
            icon: make(icon_name, icon),
            overlay_icon: make(overlay_name, overlay),
            attention_icon: make(attention_name, attention),
            tooltip_icon: make(Some(clamp_text(tooltip_icon_name)), tooltip_pixmaps),
            tooltip_title: clamp_text(tooltip_title),
            tooltip_text: clamp_text(tooltip_text),
            item_is_menu: is_menu.unwrap_or(false),
            has_menu,
        }
    })
    .await
    .ok()?;
    Some(Fetched { item, menu_path })
}

/// The icon for the client: the name, and pictures in case its theme lacks the name. The app's
/// own pixels when it gave any, else the file the name stands for here.
fn tray_icon(name: String, pixmaps: Vec<Pixmap>, theme_path: &str) -> TrayIcon {
    let mut images: Vec<TrayImage> = pixmaps
        .into_iter()
        .filter_map(|(width, height, data)| argb_image(width, height, data))
        .collect();
    // The largest ones serve every size of tray.
    images.sort_by_key(|image| match image {
        TrayImage::Argb { width, .. } => std::cmp::Reverse(*width),
        TrayImage::File { .. } => std::cmp::Reverse(0),
    });
    images.truncate(MAX_TRAY_IMAGES);
    if images.is_empty() && !name.is_empty() {
        let file =
            icon_in_theme_path(&name, theme_path).or_else(|| crate::apps::lookup_icon(&name));
        if let Some((mime, data)) = file {
            let image = TrayImage::File { mime, data };
            images.extend(image.is_valid().then_some(image));
        }
    }
    TrayIcon { name, images }
}

/// The app's pixels as a [`TrayImage::Argb`], scaled down when larger than
/// [`MAX_TRAY_IMAGE_DIM`].
fn argb_image(width: i32, height: i32, data: Vec<u8>) -> Option<TrayImage> {
    let (w, h) = (usize::try_from(width).ok()?, usize::try_from(height).ok()?);
    if w == 0 || h == 0 || w > 4096 || h > 4096 || data.len() != w * h * 4 {
        return None;
    }
    let max = MAX_TRAY_IMAGE_DIM as usize;
    let factor = w.max(h).div_ceil(max);
    let (out_w, out_h, data) = if factor <= 1 {
        (w, h, data)
    } else {
        let (out_w, out_h) = (w.div_ceil(factor), h.div_ceil(factor));
        let mut out = Vec::with_capacity(out_w * out_h * 4);
        for oy in 0..out_h {
            for ox in 0..out_w {
                // Colour weighted by alpha, so transparent pixels do not darken the edges.
                let (mut a, mut r, mut g, mut b, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);
                for y in oy * factor..((oy + 1) * factor).min(h) {
                    let row = data.get(y * w * 4..(y + 1) * w * 4)?;
                    for x in ox * factor..((ox + 1) * factor).min(w) {
                        let &[pa, pr, pg, pb] = row.get(x * 4..x * 4 + 4)? else {
                            return None;
                        };
                        let alpha = u32::from(pa);
                        a += alpha;
                        r += u32::from(pr) * alpha;
                        g += u32::from(pg) * alpha;
                        b += u32::from(pb) * alpha;
                        n += 1;
                    }
                }
                let channel = |sum: u32| u8::try_from(sum.checked_div(a)?).ok();
                let alpha = u8::try_from(a.checked_div(n)?).ok()?;
                match (channel(r), channel(g), channel(b)) {
                    (Some(r), Some(g), Some(b)) => out.extend([alpha, r, g, b]),
                    _ => out.extend([0, 0, 0, 0]),
                }
            }
        }
        (out_w, out_h, out)
    };
    let image = TrayImage::Argb {
        width: u32::try_from(out_w).ok()?,
        height: u32::try_from(out_h).ok()?,
        data,
    };
    image.is_valid().then_some(image)
}

/// The icon file `name` in the app's own `IconThemePath`: directly in it (Chromium, Electron),
/// or laid out as a theme (libappindicator). The largest file wins, SVG first.
fn icon_in_theme_path(name: &str, theme_path: &str) -> Option<(String, Vec<u8>)> {
    if Path::new(name).is_absolute() {
        return crate::apps::lookup_icon(name);
    }
    if theme_path.is_empty() || name.contains('/') {
        return None;
    }
    let mut found: Vec<(bool, u64, PathBuf)> = Vec::new();
    let mut dirs = vec![(PathBuf::from(theme_path), 0u8)];
    while let Some((dir, depth)) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten().take(4096) {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                if depth < 3 {
                    dirs.push((path, depth + 1));
                }
                continue;
            }
            let extension = path.extension().and_then(|e| e.to_str());
            let is_svg = extension == Some("svg");
            if (is_svg || extension == Some("png"))
                && path.file_stem().and_then(|s| s.to_str()) == Some(name)
            {
                found.push((is_svg, meta.len(), path));
            }
        }
    }
    let (_, _, path) = found.into_iter().max()?;
    crate::apps::lookup_icon(path.to_str()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zbus::zvariant::{Array, Dict, StructureBuilder};

    fn root(id: i32, children: Vec<Value<'static>>) -> Layout {
        let children = children
            .into_iter()
            .map(|c| OwnedValue::try_from(c).unwrap())
            .collect();
        (id, HashMap::new(), children)
    }

    fn entry(id: i32, label: &str, children: Vec<Value<'static>>) -> Value<'static> {
        let mut properties = HashMap::new();
        properties.insert("label".to_string(), Value::from(label.to_string()));
        properties.insert("enabled".to_string(), Value::from(true));
        let structure = StructureBuilder::new()
            .add_field(id)
            .append_field(Value::Dict(Dict::from(properties)))
            .append_field(Value::Array(Array::from(children)))
            .build()
            .unwrap();
        Value::Value(Box::new(Value::Structure(structure)))
    }

    #[test]
    fn a_menu_is_listed_parents_first_with_depths() {
        let root = root(
            0,
            vec![
                entry(
                    1,
                    "a",
                    vec![entry(11, "a1", vec![]), entry(12, "a2", vec![])],
                ),
                entry(2, "b", vec![]),
            ],
        );
        let nodes = flatten_menu(&root);
        let order: Vec<(i32, u16)> = nodes.iter().map(|n| (n.id, n.depth)).collect();
        assert_eq!(order, vec![(0, 0), (1, 1), (11, 2), (12, 2), (2, 1)]);
        assert!(nodes[1]
            .properties
            .contains(&("label".to_string(), MenuValue::Str("a".to_string()))));
    }

    #[test]
    fn menus_nested_without_end_are_cut() {
        let mut deep = entry(99, "leaf", vec![]);
        for id in 0..20 {
            deep = entry(id, "x", vec![deep]);
        }
        let nodes = flatten_menu(&root(100, vec![deep]));
        assert_eq!(nodes.len(), usize::from(MAX_MENU_DEPTH) + 1);
    }

    #[test]
    fn large_pixmaps_are_scaled_down_and_wrong_sizes_dropped() {
        let image = argb_image(512, 512, vec![255; 512 * 512 * 4]).unwrap();
        let TrayImage::Argb {
            width,
            height,
            data,
        } = image
        else {
            panic!("not pixels");
        };
        assert_eq!((width, height), (256, 256));
        assert!(data.iter().all(|&b| b == 255));
        assert!(argb_image(16, 16, vec![0; 10]).is_none());
        assert!(argb_image(-1, 16, Vec::new()).is_none());
    }

    #[test]
    fn menu_values_keep_the_types_of_the_spec() {
        assert_eq!(menu_value(&Value::from(3i32)), Some(MenuValue::Int(3)));
        let png = Value::Array(Array::from(vec![1u8, 2, 3]));
        assert_eq!(menu_value(&png), Some(MenuValue::Bytes(vec![1, 2, 3])));
        let keys = Value::Array(Array::from(vec![vec!["Control", "q"]]));
        assert_eq!(
            menu_value(&keys),
            Some(MenuValue::Keys(vec![vec!["Control".into(), "q".into()]]))
        );
        assert_eq!(menu_value(&Value::from(1.5f64)), None);
    }
}
