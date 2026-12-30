//! The session's media players (`org.mpris.MediaPlayer2.*`), read for the client, which shows
//! them on its own session bus (see [`crate::local`]), so that the media keys and the player
//! controls of the client's desktop work on them. The same idea as KDE Connect's `mprisremote`.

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
use std::sync::{Arc, OnceLock};

use futures_util::StreamExt;
use shakkei_proto::desktop::{
    clamp_text, MediaAction, MediaMessage, MediaPlayer, MAX_DESKTOP_FILE_BYTES, MAX_DESKTOP_ITEMS,
};
use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use zbus::zvariant::{ObjectPath, OwnedValue, Value};
use zbus::Connection;

use crate::dbus::call;
use crate::ClientSender;

const NAME_PREFIX: &str = "org.mpris.MediaPlayer2.";
/// Bus names of the players a client shows (see [`crate::local`]). Never an app's: a client on
/// the session's own bus would otherwise show its own players again, without end.
pub(crate) const MIRROR_NAME_PREFIX: &str = "org.mpris.MediaPlayer2.shakkei.";
const PATH: &str = "/org/mpris/MediaPlayer2";
const ROOT_INTERFACE: &str = "org.mpris.MediaPlayer2";
const PLAYER_INTERFACE: &str = "org.mpris.MediaPlayer2.Player";
const PROPERTIES: &str = "org.freedesktop.DBus.Properties";

/// The session's media players. Clones share one state; without [`Media::serve`] there are none.
#[derive(Clone, Default)]
pub struct Media {
    events: Arc<OnceLock<mpsc::UnboundedSender<Event>>>,
}

enum Event {
    Fetched {
        id: u32,
        player: Option<Box<Fetched>>,
    },
    Attach(ClientSender),
    Detach(u64),
    Client(MediaMessage),
}

struct Fetched {
    player: MediaPlayer,
    /// The file behind a local `mpris:artUrl`.
    art_path: Option<PathBuf>,
}

impl Media {
    fn send(&self, event: Event) {
        if let Some(events) = self.events.get() {
            let _ = events.send(event);
        }
    }

    /// Start watching the players on `conn`.
    pub(crate) fn serve(&self, conn: &Connection, runtime: &tokio::runtime::Handle) {
        let (tx, rx) = mpsc::unbounded_channel();
        if self.events.set(tx.clone()).is_err() {
            return;
        }
        let watch = Watch {
            conn: conn.clone(),
            events: tx,
            players: HashMap::new(),
            last_id: 0,
            client: None,
        };
        runtime.spawn(watch.run(rx));
        info!("watching the session's media players");
    }

    pub(crate) fn attach(&self, client: ClientSender) {
        self.send(Event::Attach(client));
    }

    pub(crate) fn detach(&self, generation: u64) {
        self.send(Event::Detach(generation));
    }

    /// What the client's user asked of a player.
    pub(crate) fn client_sent(&self, msg: MediaMessage) {
        self.send(Event::Client(msg));
    }
}

struct Player {
    /// The well-known name, which the player is called by.
    name: String,
    /// The unique name, which its signals come from.
    owner: String,
    shown: Option<MediaPlayer>,
    art_path: Option<PathBuf>,
    fetching: bool,
    stale: bool,
}

struct Watch {
    conn: Connection,
    events: mpsc::UnboundedSender<Event>,
    players: HashMap<u32, Player>,
    last_id: u32,
    client: Option<ClientSender>,
}

impl Watch {
    async fn run(mut self, mut events: mpsc::UnboundedReceiver<Event>) {
        let Ok(dbus) = zbus::fdo::DBusProxy::new(&self.conn).await else {
            return;
        };
        let rule = |interface: &str| format!("type='signal',interface='{interface}',path='{PATH}'");
        let (changes, seeks) = (rule(PROPERTIES), rule(PLAYER_INTERFACE));
        let (Ok(mut owners), Ok(mut changes), Ok(mut seeks)) = (
            dbus.receive_name_owner_changed().await,
            zbus::MessageStream::for_match_rule(changes.as_str(), &self.conn, Some(256)).await,
            zbus::MessageStream::for_match_rule(seeks.as_str(), &self.conn, Some(64)).await,
        ) else {
            warn!("cannot watch the session's media players");
            return;
        };
        for name in dbus.list_names().await.unwrap_or_default() {
            if let Ok(owner) = dbus.get_name_owner(name.inner().clone()).await {
                self.appeared(name.as_str(), owner.as_str());
            }
        }
        loop {
            tokio::select! {
                event = events.recv() => match event {
                    Some(event) => self.handle(event),
                    None => break,
                },
                Some(change) = owners.next() => {
                    let Ok(args) = change.args() else {
                        continue;
                    };
                    let name = args.name().as_str();
                    if !name.starts_with(NAME_PREFIX) {
                        continue;
                    }
                    self.vanished(name);
                    if let Some(owner) = args.new_owner().as_ref() {
                        self.appeared(name, owner.as_str());
                    }
                }
                Some(Ok(msg)) = changes.next() => {
                    if let Some(id) = self.sender_of(&msg) {
                        self.fetch(id);
                    }
                }
                Some(Ok(msg)) = seeks.next() => {
                    let Some(id) = self.sender_of(&msg) else {
                        continue;
                    };
                    let seeked = msg.header().member().is_some_and(|m| m.as_str() == "Seeked");
                    if let (true, Ok(position_us)) = (seeked, msg.body().deserialize::<i64>()) {
                        if let Some(shown) = self.players.get_mut(&id).and_then(|p| p.shown.as_mut()) {
                            shown.position_us = position_us;
                        }
                        self.to_client(MediaMessage::Position { id, position_us });
                    }
                }
            }
        }
    }

    fn to_client(&self, msg: MediaMessage) {
        if let Some(client) = &self.client {
            client.send(ControlMessage::Media(msg));
        }
    }

    fn sender_of(&self, msg: &zbus::Message) -> Option<u32> {
        let header = msg.header();
        let sender = header.sender()?.as_str();
        let (id, _) = self.players.iter().find(|(_, p)| p.owner == sender)?;
        Some(*id)
    }

    fn appeared(&mut self, name: &str, owner: &str) {
        if !name.starts_with(NAME_PREFIX)
            || name.starts_with(MIRROR_NAME_PREFIX)
            || self.players.len() >= MAX_DESKTOP_ITEMS
        {
            return;
        }
        self.last_id = self.last_id.wrapping_add(1);
        let id = self.last_id;
        self.players.insert(
            id,
            Player {
                name: name.to_string(),
                owner: owner.to_string(),
                shown: None,
                art_path: None,
                fetching: false,
                stale: false,
            },
        );
        self.fetch(id);
    }

    fn vanished(&mut self, name: &str) {
        let gone: Vec<u32> = self
            .players
            .iter()
            .filter(|(_, p)| p.name == name)
            .map(|(id, _)| *id)
            .collect();
        for id in gone {
            if self.players.remove(&id).is_some_and(|p| p.shown.is_some()) {
                self.to_client(MediaMessage::Removed { id });
            }
        }
    }

    /// Read the player's properties again, off this task: an app may take long to answer.
    fn fetch(&mut self, id: u32) {
        let Some(player) = self.players.get_mut(&id) else {
            return;
        };
        if player.fetching {
            player.stale = true;
            return;
        }
        player.fetching = true;
        let (conn, events, name) = (self.conn.clone(), self.events.clone(), player.name.clone());
        tokio::spawn(async move {
            let player = fetch_player(&conn, id, &name).await.map(Box::new);
            let _ = events.send(Event::Fetched { id, player });
        });
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Fetched {
                id,
                player: fetched,
            } => {
                let Some(player) = self.players.get_mut(&id) else {
                    return;
                };
                player.fetching = false;
                let again = std::mem::take(&mut player.stale);
                if let Some(fetched) = fetched {
                    let Fetched {
                        player: new,
                        art_path,
                    } = *fetched;
                    let art_changed = player.art_path != art_path;
                    player.art_path = art_path.clone();
                    if player.shown.as_ref() != Some(&new) {
                        player.shown = Some(new.clone());
                        self.to_client(MediaMessage::Player(Box::new(new)));
                    }
                    if art_changed {
                        self.send_art(id, art_path);
                    }
                }
                if again {
                    self.fetch(id);
                }
            }
            Event::Attach(client) => {
                self.client = Some(client);
                let shown: Vec<(u32, MediaPlayer, Option<PathBuf>)> = self
                    .players
                    .iter()
                    .filter_map(|(id, p)| Some((*id, p.shown.clone()?, p.art_path.clone())))
                    .collect();
                for (id, player, art_path) in shown {
                    self.to_client(MediaMessage::Player(Box::new(player)));
                    if art_path.is_some() {
                        self.send_art(id, art_path);
                    }
                    // Where the track is now, not where it was when something last changed.
                    self.fetch_position(id);
                }
            }
            Event::Detach(generation) => {
                if self
                    .client
                    .as_ref()
                    .is_some_and(|c| c.generation == generation)
                {
                    self.client = None;
                }
            }
            Event::Client(MediaMessage::Action { id, action }) => {
                let Some(player) = self.players.get(&id) else {
                    return;
                };
                let (conn, name) = (self.conn.clone(), player.name.clone());
                tokio::spawn(async move {
                    if let Err(err) = act(&conn, &name, action).await {
                        debug!(error = %err, "media player did not take the user's request");
                    }
                });
            }
            // Server -> Client messages.
            Event::Client(_) => {}
        }
    }

    /// Send the picture of the current track; reading it may block.
    fn send_art(&self, id: u32, art_path: Option<PathBuf>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        tokio::spawn(async move {
            let data = match art_path {
                Some(path) => tokio::task::spawn_blocking(move || read_art(&path))
                    .await
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                None => Vec::new(),
            };
            client.send(ControlMessage::Media(MediaMessage::Art { id, data }));
        });
    }

    fn fetch_position(&self, id: u32) {
        let (Some(client), Some(player)) = (self.client.clone(), self.players.get(&id)) else {
            return;
        };
        let (conn, name) = (self.conn.clone(), player.name.clone());
        tokio::spawn(async move {
            let position: Option<i64> =
                crate::dbus::get(&conn, &name, PATH, PLAYER_INTERFACE, "Position").await;
            if let Some(position_us) = position {
                client.send(ControlMessage::Media(MediaMessage::Position {
                    id,
                    position_us,
                }));
            }
        });
    }
}

fn read_art(path: &Path) -> Option<Vec<u8>> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_DESKTOP_FILE_BYTES as u64 {
        return None;
    }
    std::fs::read(path).ok()
}

async fn act(conn: &Connection, name: &str, action: MediaAction) -> zbus::Result<()> {
    let method = |method: &'static str| call(conn, name, PATH, PLAYER_INTERFACE, method, &());
    match action {
        MediaAction::Play => method("Play").await?,
        MediaAction::Pause => method("Pause").await?,
        MediaAction::PlayPause => method("PlayPause").await?,
        MediaAction::Stop => method("Stop").await?,
        MediaAction::Next => method("Next").await?,
        MediaAction::Previous => method("Previous").await?,
        MediaAction::Seek { offset_us } => {
            call(conn, name, PATH, PLAYER_INTERFACE, "Seek", &(offset_us,)).await?
        }
        MediaAction::SetPosition {
            track_id,
            position_us,
        } => {
            let track = ObjectPath::try_from(track_id.as_str())?;
            let body = (track, position_us);
            call(conn, name, PATH, PLAYER_INTERFACE, "SetPosition", &body).await?
        }
        MediaAction::SetVolume { volume } => {
            let body = (PLAYER_INTERFACE, "Volume", Value::from(volume));
            call(conn, name, PATH, PROPERTIES, "Set", &body).await?
        }
        MediaAction::Raise => call(conn, name, PATH, ROOT_INTERFACE, "Raise", &()).await?,
    };
    Ok(())
}

type Properties = HashMap<String, OwnedValue>;

async fn get_all(conn: &Connection, name: &str, interface: &str) -> Option<Properties> {
    let reply = call(conn, name, PATH, PROPERTIES, "GetAll", &(interface,)).await;
    reply.ok()?.body().deserialize().ok()
}

fn text(properties: &Properties, name: &str) -> String {
    match properties.get(name).map(|v| &**v) {
        Some(Value::Str(s)) => clamp_text(s.to_string()),
        Some(Value::ObjectPath(p)) => clamp_text(p.to_string()),
        _ => String::new(),
    }
}

fn flag(properties: &Properties, name: &str) -> bool {
    matches!(properties.get(name).map(|v| &**v), Some(Value::Bool(true)))
}

fn number(properties: &Properties, name: &str, default: f64) -> f64 {
    match properties.get(name).map(|v| &**v) {
        Some(Value::F64(n)) if n.is_finite() => *n,
        _ => default,
    }
}

/// Players give times as `x`, and some as `t` or `i`.
fn micros(value: Option<&Value<'_>>) -> i64 {
    match value {
        Some(Value::I64(n)) => *n,
        Some(Value::U64(n)) => i64::try_from(*n).unwrap_or(0),
        Some(Value::I32(n)) => i64::from(*n),
        Some(Value::U32(n)) => i64::from(*n),
        _ => 0,
    }
}

/// `None` when the name is no player (it answers neither interface).
async fn fetch_player(conn: &Connection, id: u32, name: &str) -> Option<Fetched> {
    let (root, player) = tokio::join!(
        get_all(conn, name, ROOT_INTERFACE),
        get_all(conn, name, PLAYER_INTERFACE)
    );
    if root.is_none() && player.is_none() {
        return None;
    }
    let (root, player) = (root.unwrap_or_default(), player.unwrap_or_default());
    let metadata: Properties = match player.get("Metadata").map(|v| &**v) {
        Some(Value::Dict(dict)) => dict
            .iter()
            .filter_map(|(key, value)| match key {
                Value::Str(key) => Some((key.to_string(), OwnedValue::try_from(value).ok()?)),
                _ => None,
            })
            .collect(),
        _ => Properties::new(),
    };
    let artists = match metadata.get("xesam:artist").map(|v| unwrap_variant(v)) {
        Some(Value::Array(artists)) => artists
            .iter()
            .filter_map(|artist| match artist {
                Value::Str(artist) => Some(clamp_text(artist.to_string())),
                _ => None,
            })
            .take(16)
            .collect(),
        Some(Value::Str(artist)) => vec![clamp_text(artist.to_string())],
        _ => Vec::new(),
    };
    let meta_text = |key: &str| match metadata.get(key).map(|v| unwrap_variant(v)) {
        Some(Value::Str(s)) => clamp_text(s.to_string()),
        Some(Value::ObjectPath(p)) => clamp_text(p.to_string()),
        _ => String::new(),
    };
    let art = meta_text("mpris:artUrl");
    let (art_url, art_path) = if art.starts_with("http://") || art.starts_with("https://") {
        (art, None)
    } else {
        (String::new(), crate::notifications::file_uri_path(&art))
    };
    let player = MediaPlayer {
        id,
        identity: text(&root, "Identity"),
        desktop_entry: text(&root, "DesktopEntry"),
        playback_status: text(&player, "PlaybackStatus"),
        track_id: meta_text("mpris:trackid"),
        title: meta_text("xesam:title"),
        artists,
        album: meta_text("xesam:album"),
        url: meta_text("xesam:url"),
        art_url,
        length_us: micros(metadata.get("mpris:length").map(|v| unwrap_variant(v))),
        position_us: micros(player.get("Position").map(|v| &**v)),
        rate: number(&player, "Rate", 1.0),
        volume: number(&player, "Volume", 1.0),
        can_go_next: flag(&player, "CanGoNext"),
        can_go_previous: flag(&player, "CanGoPrevious"),
        can_play: flag(&player, "CanPlay"),
        can_pause: flag(&player, "CanPause"),
        can_seek: flag(&player, "CanSeek"),
        can_control: flag(&player, "CanControl"),
        can_raise: flag(&root, "CanRaise"),
    };
    Some(Fetched { player, art_path })
}

fn unwrap_variant<'a, 'v>(mut value: &'a Value<'v>) -> &'a Value<'v> {
    while let Value::Value(inner) = value {
        value = inner;
    }
    value
}
