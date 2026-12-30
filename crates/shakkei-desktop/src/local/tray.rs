//! The session's tray items, each shown as a `StatusNotifierItem` on the local session bus.
//!
//! Each item has a connection of its own, as the items of local apps do: hosts expect the
//! item at `/StatusNotifierItem`. An icon keeps its name when the local theme has it, so it
//! follows the local theme like a local app's; the pixels are for when it has not.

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
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::StreamExt;
use shakkei_proto::desktop::{
    MenuNode, MenuReply, MenuRequest, MenuValue, TrayAction, TrayIcon, TrayImage, TrayItem,
    TrayMessage, MAX_DESKTOP_ITEMS,
};
use shakkei_proto::ControlMessage;
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, warn};
use zbus::object_server::SignalEmitter;
use zbus::zvariant::{
    Array, Dict, ObjectPath, OwnedObjectPath, OwnedValue, StructureBuilder, Value,
};
use zbus::Connection;

use super::IconDecoder;
use crate::dbus::{call, OwnConnection};
use crate::tray::{Pixmap, MIRROR_NAME_PREFIX};

const WATCHER_NAME: &str = "org.kde.StatusNotifierWatcher";
const WATCHER_PATH: &str = "/StatusNotifierWatcher";
const ITEM_PATH: &str = "/StatusNotifierItem";
const MENU_PATH: &str = "/MenuBar";
/// What KDE's items say when they have no menu.
const NO_MENU_PATH: &str = "/NO_DBUSMENU";
/// How long the local desktop waits for the app's answer about a menu before it opens what it
/// has. Plasma itself gives a local app's `AboutToShow` 3 s.
const MENU_TIMEOUT: Duration = Duration::from_secs(3);
/// The size icon files are drawn at: enough for a tray on a display scaled by two.
const ICON_FILE_SIZE: u32 = 64;

type Layout = (i32, HashMap<String, OwnedValue>, Vec<OwnedValue>);
type Pending = Arc<Mutex<HashMap<u32, oneshot::Sender<MenuReply>>>>;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An icon as the local desktop gets it.
#[derive(Clone, Default, PartialEq)]
struct LocalIcon {
    /// Empty unless the local theme has the icon.
    name: String,
    pixmaps: Vec<Pixmap>,
}

#[derive(Clone, Default)]
struct Shown {
    item: TrayItem,
    icon: LocalIcon,
    overlay: LocalIcon,
    attention: LocalIcon,
    tooltip: LocalIcon,
}

struct LocalItem {
    own: OwnConnection,
    conn: Connection,
    shown: Arc<Mutex<Shown>>,
    /// Registers the item again when a watcher appears.
    watcher_task: tokio::task::JoinHandle<()>,
}

pub(crate) struct LocalTray {
    to_server: mpsc::UnboundedSender<ControlMessage>,
    decode_icon: IconDecoder,
    items: HashMap<u32, LocalItem>,
    pending: Pending,
    last_request: Arc<AtomicU32>,
}

impl LocalTray {
    pub(crate) fn new(
        to_server: mpsc::UnboundedSender<ControlMessage>,
        decode_icon: IconDecoder,
    ) -> Self {
        Self {
            to_server,
            decode_icon,
            items: HashMap::new(),
            pending: Arc::default(),
            last_request: Arc::default(),
        }
    }

    pub(crate) async fn handle(&mut self, msg: TrayMessage) {
        match msg {
            TrayMessage::Item(item) => self.show(*item).await,
            TrayMessage::Removed { id } => {
                if let Some(item) = self.items.remove(&id) {
                    item.remove().await;
                }
            }
            TrayMessage::MenuChanged {
                id,
                revision,
                parent,
            } => {
                let Some(item) = self.items.get(&id) else {
                    return;
                };
                if let Ok(emitter) = SignalEmitter::new(&item.conn, MENU_PATH) {
                    let _ = Menu::layout_updated(&emitter, revision, parent).await;
                }
            }
            TrayMessage::MenuProperties {
                id,
                updated,
                removed,
            } => {
                let Some(item) = self.items.get(&id) else {
                    return;
                };
                let updated = updated
                    .into_iter()
                    .map(|(entry, properties)| (entry, menu_properties(properties)))
                    .collect();
                if let Ok(emitter) = SignalEmitter::new(&item.conn, MENU_PATH) {
                    let _ = Menu::items_properties_updated(&emitter, updated, removed).await;
                }
            }
            TrayMessage::MenuReply { request, reply } => {
                if let Some(waiting) = lock(&self.pending).remove(&request) {
                    let _ = waiting.send(reply);
                }
            }
            // Client -> Server messages.
            TrayMessage::MenuRequest { .. } | TrayMessage::Action { .. } => {}
        }
    }

    /// Take every item out of the local tray.
    pub(crate) async fn close(&mut self) {
        for (_, item) in self.items.drain() {
            item.remove().await;
        }
    }

    async fn show(&mut self, item: TrayItem) {
        let id = item.id;
        let decode = Arc::clone(&self.decode_icon);
        // Looking icons up reads the themes' directories, and decoding takes a moment.
        let shown = tokio::task::spawn_blocking(move || Shown {
            icon: local_icon(&item.icon, &decode),
            overlay: local_icon(&item.overlay_icon, &decode),
            attention: local_icon(&item.attention_icon, &decode),
            tooltip: local_icon(&item.tooltip_icon, &decode),
            item,
        })
        .await;
        let Ok(shown) = shown else {
            return;
        };
        if let Some(existing) = self.items.get(&id) {
            existing.update(shown).await;
            return;
        }
        if self.items.len() >= MAX_DESKTOP_ITEMS {
            return;
        }
        match self.create(shown).await {
            Ok(item) => {
                self.items.insert(id, item);
            }
            Err(err) => {
                debug!(error = %err, "cannot show a tray item on the local session bus");
            }
        }
    }

    async fn create(&self, shown: Shown) -> zbus::Result<LocalItem> {
        let id = shown.item.id;
        let name = format!("{MIRROR_NAME_PREFIX}{}-{id}", std::process::id());
        let shown = Arc::new(Mutex::new(shown));
        let item = Item {
            id,
            shown: Arc::clone(&shown),
            to_server: self.to_server.clone(),
            token: Mutex::new(None),
        };
        let menu = Menu {
            id,
            to_server: self.to_server.clone(),
            pending: Arc::clone(&self.pending),
            last_request: Arc::clone(&self.last_request),
            entries: Mutex::default(),
        };
        let own = OwnConnection::session().await?;
        let conn = own.conn.clone();
        let served = async {
            conn.object_server().at(ITEM_PATH, item).await?;
            conn.object_server().at(MENU_PATH, menu).await?;
            conn.request_name(name.as_str()).await
        };
        if let Err(err) = served.await {
            own.close().await;
            return Err(err);
        }
        register(&conn, &name).await;
        let watcher_task = tokio::spawn(register_with_new_watchers(conn.clone(), name));
        Ok(LocalItem {
            own,
            conn,
            shown,
            watcher_task,
        })
    }
}

/// Tell the local tray about the item. Without a tray it is simply not shown.
async fn register(conn: &Connection, name: &str) {
    let method = "RegisterStatusNotifierItem";
    if let Err(err) = call(
        conn,
        WATCHER_NAME,
        WATCHER_PATH,
        WATCHER_NAME,
        method,
        &(name,),
    )
    .await
    {
        debug!(error = %err, "no local tray to show an item in");
    }
}

/// A tray that starts later (or again) knows nothing of the item, as with local apps.
async fn register_with_new_watchers(conn: Connection, name: String) {
    let Ok(dbus) = zbus::fdo::DBusProxy::new(&conn).await else {
        return;
    };
    let Ok(mut owners) = dbus
        .receive_name_owner_changed_with_args(&[(0, WATCHER_NAME)])
        .await
    else {
        return;
    };
    while let Some(change) = owners.next().await {
        if change.args().is_ok_and(|args| args.new_owner().is_some()) {
            register(&conn, &name).await;
        }
    }
}

impl LocalItem {
    async fn remove(self) {
        self.watcher_task.abort();
        self.own.close().await;
    }

    /// Replace what the item shows, and tell the tray what changed.
    async fn update(&self, new: Shown) {
        let old = std::mem::replace(&mut *lock(&self.shown), new.clone());
        let Ok(emitter) = SignalEmitter::new(&self.conn, ITEM_PATH) else {
            return;
        };
        let result = async {
            if old.item.title != new.item.title {
                Item::new_title(&emitter).await?;
            }
            if old.icon != new.icon {
                Item::new_icon(&emitter).await?;
            }
            if old.attention != new.attention {
                Item::new_attention_icon(&emitter).await?;
            }
            if old.overlay != new.overlay {
                Item::new_overlay_icon(&emitter).await?;
            }
            if old.tooltip != new.tooltip
                || old.item.tooltip_title != new.item.tooltip_title
                || old.item.tooltip_text != new.item.tooltip_text
            {
                Item::new_tool_tip(&emitter).await?;
            }
            if old.item.has_menu != new.item.has_menu {
                Item::new_menu(&emitter).await?;
            }
            if old.item.status != new.item.status {
                Item::new_status(&emitter, &new.item.status).await?;
            }
            zbus::Result::Ok(())
        };
        if let Err(err) = result.await {
            warn!(error = %err, "failed to tell the local tray of a changed item");
        }
    }
}

/// The icon for the local tray: by name when the local theme has it, and always as pixels.
fn local_icon(icon: &TrayIcon, decode: &IconDecoder) -> LocalIcon {
    let named = !icon.name.is_empty()
        && !Path::new(&icon.name).is_absolute()
        && crate::apps::lookup_icon(&icon.name).is_some();
    let pixmaps = icon
        .images
        .iter()
        .filter(|image| image.is_valid())
        .filter_map(|image| match image {
            TrayImage::Argb {
                width,
                height,
                data,
            } => Some((
                i32::try_from(*width).ok()?,
                i32::try_from(*height).ok()?,
                data.clone(),
            )),
            // The local theme draws a named icon itself, as for a local app.
            TrayImage::File { .. } if named => None,
            TrayImage::File { data, .. } => {
                let (width, height, mut pixels) = decode(data, ICON_FILE_SIZE)?;
                for pixel in pixels.as_chunks_mut::<4>().0 {
                    // RGBA to ARGB.
                    pixel.rotate_right(1);
                }
                Some((
                    i32::try_from(width).ok()?,
                    i32::try_from(height).ok()?,
                    pixels,
                ))
            }
        })
        .collect();
    LocalIcon {
        name: if named {
            icon.name.clone()
        } else {
            String::new()
        },
        pixmaps,
    }
}

struct Item {
    id: u32,
    shown: Arc<Mutex<Shown>>,
    to_server: mpsc::UnboundedSender<ControlMessage>,
    /// The local desktop's `xdg-activation` token for the click that follows.
    token: Mutex<Option<String>>,
}

impl Item {
    fn act(&self, action: TrayAction) {
        let _ = self
            .to_server
            .send(ControlMessage::Tray(TrayMessage::Action {
                id: self.id,
                action,
                activation_token: lock(&self.token).take(),
            }));
    }
}

#[zbus::interface(name = "org.kde.StatusNotifierItem")]
impl Item {
    #[zbus(property(emits_changed_signal = "false"))]
    fn category(&self) -> String {
        lock(&self.shown).item.category.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn id(&self) -> String {
        lock(&self.shown).item.app_id.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn title(&self) -> String {
        lock(&self.shown).item.title.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn status(&self) -> String {
        lock(&self.shown).item.status.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn icon_theme_path(&self) -> String {
        String::new()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn menu(&self) -> OwnedObjectPath {
        let path = if lock(&self.shown).item.has_menu {
            MENU_PATH
        } else {
            NO_MENU_PATH
        };
        ObjectPath::from_static_str_unchecked(path).into()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn item_is_menu(&self) -> bool {
        lock(&self.shown).item.item_is_menu
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn icon_name(&self) -> String {
        lock(&self.shown).icon.name.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn icon_pixmap(&self) -> Vec<Pixmap> {
        lock(&self.shown).icon.pixmaps.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn overlay_icon_name(&self) -> String {
        lock(&self.shown).overlay.name.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn overlay_icon_pixmap(&self) -> Vec<Pixmap> {
        lock(&self.shown).overlay.pixmaps.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn attention_icon_name(&self) -> String {
        lock(&self.shown).attention.name.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn attention_icon_pixmap(&self) -> Vec<Pixmap> {
        lock(&self.shown).attention.pixmaps.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn attention_movie_name(&self) -> String {
        String::new()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn tool_tip(&self) -> (String, Vec<Pixmap>, String, String) {
        let shown = lock(&self.shown);
        (
            shown.tooltip.name.clone(),
            shown.tooltip.pixmaps.clone(),
            shown.item.tooltip_title.clone(),
            shown.item.tooltip_text.clone(),
        )
    }

    fn provide_xdg_activation_token(&self, token: String) {
        *lock(&self.token) = Some(token);
    }

    fn context_menu(&self, _x: i32, _y: i32) {
        self.act(TrayAction::ContextMenu);
    }

    fn activate(&self, _x: i32, _y: i32) {
        self.act(TrayAction::Activate);
    }

    fn secondary_activate(&self, _x: i32, _y: i32) {
        self.act(TrayAction::SecondaryActivate);
    }

    fn scroll(&self, delta: i32, orientation: String) {
        let orientation = shakkei_proto::desktop::clamp_text(orientation);
        self.act(TrayAction::Scroll { delta, orientation });
    }

    #[zbus(signal)]
    async fn new_title(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_attention_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_overlay_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_menu(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_tool_tip(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_status(emitter: &SignalEmitter<'_>, status: &str) -> zbus::Result<()>;
}

/// The item's menu for the local desktop. Each question goes to the app when it is asked, so
/// opening a menu costs the round trips a local app's menu costs calls.
struct Menu {
    id: u32,
    to_server: mpsc::UnboundedSender<ControlMessage>,
    pending: Pending,
    last_request: Arc<AtomicU32>,
    /// The properties of the entries last sent, for `GetGroupProperties`.
    entries: Mutex<HashMap<i32, Vec<(String, MenuValue)>>>,
}

impl Menu {
    async fn ask(&self, what: MenuRequest) -> Option<MenuReply> {
        let request = self.last_request.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        lock(&self.pending).insert(request, tx);
        let msg = TrayMessage::MenuRequest {
            id: self.id,
            request,
            what,
        };
        let _ = self.to_server.send(ControlMessage::Tray(msg));
        let reply = tokio::time::timeout(MENU_TIMEOUT, rx).await;
        lock(&self.pending).remove(&request);
        reply.ok()?.ok()
    }

    fn event_from_user(&self, entry: i32, event: String) {
        // Hovering is not worth a message for each entry the pointer crosses.
        if event == "hovered" {
            return;
        }
        let _ = self
            .to_server
            .send(ControlMessage::Tray(TrayMessage::Action {
                id: self.id,
                action: TrayAction::MenuEvent {
                    entry,
                    event: shakkei_proto::desktop::clamp_text(event),
                },
                activation_token: None,
            }));
    }
}

#[zbus::interface(name = "com.canonical.dbusmenu")]
impl Menu {
    async fn get_layout(
        &self,
        parent_id: i32,
        recursion_depth: i32,
        _property_names: Vec<String>,
    ) -> zbus::fdo::Result<(u32, Layout)> {
        let what = MenuRequest::Layout {
            parent: parent_id,
            depth: recursion_depth,
        };
        let Some(MenuReply::Layout { revision, nodes }) = self.ask(what).await else {
            return Err(zbus::fdo::Error::Failed("the app did not answer".into()));
        };
        let layout = nest_menu(&nodes)
            .ok_or_else(|| zbus::fdo::Error::Failed("the app sent no menu".into()))?;
        let mut entries = lock(&self.entries);
        if parent_id == 0 {
            entries.clear();
        }
        for node in nodes {
            entries.insert(node.id, node.properties);
        }
        Ok((revision, layout))
    }

    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        _property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedValue>)> {
        let entries = lock(&self.entries);
        entries
            .iter()
            .filter(|(id, _)| ids.is_empty() || ids.contains(id))
            .map(|(id, properties)| (*id, menu_properties(properties.clone())))
            .collect()
    }

    fn get_property(&self, id: i32, name: String) -> zbus::fdo::Result<OwnedValue> {
        let entries = lock(&self.entries);
        entries
            .get(&id)
            .and_then(|properties| properties.iter().find(|(n, _)| *n == name))
            .and_then(|(_, value)| menu_value(value.clone()))
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs("no such property".into()))
    }

    fn event(&self, id: i32, event_id: String, _data: Value<'_>, _timestamp: u32) {
        self.event_from_user(id, event_id);
    }

    fn event_group(&self, events: Vec<(i32, String, Value<'_>, u32)>) -> Vec<i32> {
        for (id, event_id, _, _) in events.into_iter().take(64) {
            self.event_from_user(id, event_id);
        }
        Vec::new()
    }

    async fn about_to_show(&self, id: i32) -> bool {
        let reply = self.ask(MenuRequest::AboutToShow { parent: id }).await;
        matches!(reply, Some(MenuReply::AboutToShow { needs_update: true }))
    }

    async fn about_to_show_group(&self, ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        let mut need_update = Vec::new();
        for id in ids.into_iter().take(64) {
            if self.about_to_show(id).await {
                need_update.push(id);
            }
        }
        (need_update, Vec::new())
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn text_direction(&self) -> &str {
        "ltr"
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn status(&self) -> &str {
        "normal"
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn icon_theme_path(&self) -> Vec<String> {
        Vec::new()
    }

    #[zbus(signal)]
    async fn items_properties_updated(
        emitter: &SignalEmitter<'_>,
        updated: Vec<(i32, HashMap<String, OwnedValue>)>,
        removed: Vec<(i32, Vec<String>)>,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn layout_updated(
        emitter: &SignalEmitter<'_>,
        revision: u32,
        parent: i32,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn item_activation_requested(
        emitter: &SignalEmitter<'_>,
        id: i32,
        timestamp: u32,
    ) -> zbus::Result<()>;
}

fn menu_value(value: MenuValue) -> Option<OwnedValue> {
    let value = match value {
        MenuValue::Str(s) => Value::from(s),
        MenuValue::Bool(b) => Value::from(b),
        MenuValue::Int(i) => Value::from(i),
        MenuValue::Bytes(bytes) => Value::Array(Array::from(bytes)),
        MenuValue::Keys(keys) => Value::Array(Array::from(keys)),
    };
    OwnedValue::try_from(value).ok()
}

fn menu_properties(properties: Vec<(String, MenuValue)>) -> HashMap<String, OwnedValue> {
    properties
        .into_iter()
        .filter_map(|(name, value)| Some((name, menu_value(value)?)))
        .collect()
}

/// The tree `GetLayout` answers with, from entries listed parents first (see [`MenuNode`]).
/// Built from the last entry backwards, so no call nests as deep as the menu.
fn nest_menu(nodes: &[MenuNode]) -> Option<Layout> {
    // Finished entries per depth, last one first.
    let mut finished: Vec<Vec<OwnedValue>> = Vec::new();
    let mut root = None;
    for node in nodes.iter().rev() {
        let depth = usize::from(node.depth);
        if finished.len() < depth + 2 {
            finished.resize_with(depth + 2, Vec::new);
        }
        let mut children = std::mem::take(finished.get_mut(depth + 1)?);
        children.reverse();
        let properties = menu_properties(node.properties.clone());
        if depth == 0 {
            root = Some((node.id, properties, children));
            continue;
        }
        let properties: HashMap<String, Value<'_>> = properties
            .into_iter()
            .map(|(name, value)| (name, Value::from(value)))
            .collect();
        let children: Vec<Value<'_>> = children.into_iter().map(Value::from).collect();
        let entry = StructureBuilder::new()
            .add_field(node.id)
            .append_field(Value::Dict(Dict::from(properties)))
            .append_field(Value::Array(Array::from(children)))
            .build()
            .ok()?;
        let entry = OwnedValue::try_from(Value::Structure(entry)).ok()?;
        finished.get_mut(depth)?.push(entry);
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: i32, depth: u16) -> MenuNode {
        MenuNode {
            id,
            depth,
            properties: vec![("label".into(), MenuValue::Str(format!("entry {id}")))],
        }
    }

    fn ids(children: &[OwnedValue]) -> Vec<i32> {
        children
            .iter()
            .map(|child| {
                let Value::Structure(entry) = &**child else {
                    panic!("not an entry");
                };
                let [Value::I32(id), ..] = entry.fields() else {
                    panic!("no id");
                };
                *id
            })
            .collect()
    }

    #[test]
    fn a_flat_list_becomes_the_tree_again() {
        let nodes = [node(0, 0), node(1, 1), node(11, 2), node(12, 2), node(2, 1)];
        let (id, _, children) = nest_menu(&nodes).unwrap();
        assert_eq!(id, 0);
        assert_eq!(ids(&children), vec![1, 2]);
        let Value::Structure(first) = &*children[0] else {
            panic!("not an entry");
        };
        let Value::Array(grandchildren) = &first.fields()[2] else {
            panic!("no children");
        };
        assert_eq!(grandchildren.len(), 2);
        assert_eq!(grandchildren.signature().to_string(), "av");
    }

    #[test]
    fn an_empty_answer_is_no_menu() {
        assert!(nest_menu(&[]).is_none());
    }

    #[test]
    fn icons_keep_pixels_and_drop_names_the_theme_lacks() {
        let decode: IconDecoder = Arc::new(|_, _| Some((1, 1, vec![1, 2, 3, 4])));
        let icon = TrayIcon {
            name: "surely-no-theme-has-this-icon-name".into(),
            images: vec![
                TrayImage::Argb {
                    width: 1,
                    height: 1,
                    data: vec![9, 8, 7, 6],
                },
                TrayImage::File {
                    mime: "image/png".into(),
                    data: vec![0],
                },
            ],
        };
        let local = local_icon(&icon, &decode);
        assert_eq!(local.name, "");
        assert_eq!(
            local.pixmaps,
            vec![(1, 1, vec![9, 8, 7, 6]), (1, 1, vec![4, 1, 2, 3])]
        );
    }
}
