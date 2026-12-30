//! The session's media players, each shown as an `org.mpris.MediaPlayer2` player on the local
//! session bus, with a connection of its own as the spec's fixed object path demands.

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
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use shakkei_proto::desktop::{
    MediaAction, MediaMessage, MediaPlayer, MAX_DESKTOP_FILE_BYTES, MAX_DESKTOP_ITEMS,
};
use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;
use tracing::debug;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::{ObjectPath, OwnedValue, Value};
use zbus::Connection;

use crate::dbus::OwnConnection;
use crate::media::MIRROR_NAME_PREFIX;

const PATH: &str = "/org/mpris/MediaPlayer2";
const PLAYER_INTERFACE: &str = "org.mpris.MediaPlayer2.Player";
const ART_DIR_PREFIX: &str = "shakkei-client-art-";
/// The spec's track id for "no track".
const NO_TRACK: &str = "/org/mpris/MediaPlayer2/TrackList/NoTrack";

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Shown {
    player: MediaPlayer,
    /// When `player.position_us` was true.
    position_at: Instant,
    /// The picture of the track, in a file of this process.
    art_file: Option<PathBuf>,
}

impl Shown {
    /// The session says where the track is only when something changes; in between it plays on.
    fn position_us(&self) -> i64 {
        if self.player.playback_status != "Playing" {
            return self.player.position_us;
        }
        let elapsed = self.position_at.elapsed().as_secs_f64() * 1e6 * self.player.rate;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a float to integer cast saturates"
        )]
        let position = self.player.position_us.saturating_add(elapsed as i64);
        match self.player.length_us {
            length if length > 0 => position.min(length),
            _ => position,
        }
    }

    fn track_id(&self) -> ObjectPath<'static> {
        ObjectPath::try_from(self.player.track_id.clone())
            .unwrap_or_else(|_| ObjectPath::from_static_str_unchecked(NO_TRACK))
    }

    fn metadata(&self) -> HashMap<String, OwnedValue> {
        let p = &self.player;
        let mut metadata: HashMap<String, Value<'_>> = HashMap::new();
        metadata.insert("mpris:trackid".into(), Value::from(self.track_id()));
        if p.length_us > 0 {
            metadata.insert("mpris:length".into(), Value::from(p.length_us));
        }
        let art = match &self.art_file {
            Some(file) => format!("file://{}", file.display()),
            None => p.art_url.clone(),
        };
        let texts = [
            ("xesam:title", &p.title),
            ("xesam:album", &p.album),
            ("xesam:url", &p.url),
            ("mpris:artUrl", &art),
        ];
        for (key, text) in texts {
            if !text.is_empty() {
                metadata.insert(key.into(), Value::from(text.clone()));
            }
        }
        if !p.artists.is_empty() {
            metadata.insert("xesam:artist".into(), Value::from(p.artists.clone()));
        }
        metadata
            .into_iter()
            .filter_map(|(key, value)| Some((key, OwnedValue::try_from(value).ok()?)))
            .collect()
    }

    /// The `Player` properties that announce their changes, by name.
    fn properties(&self) -> Vec<(&'static str, Value<'static>)> {
        let p = &self.player;
        vec![
            ("PlaybackStatus", Value::from(p.playback_status.clone())),
            ("Rate", Value::from(p.rate)),
            ("Metadata", Value::from(self.metadata())),
            ("Volume", Value::from(p.volume)),
            ("CanGoNext", Value::from(p.can_go_next)),
            ("CanGoPrevious", Value::from(p.can_go_previous)),
            ("CanPlay", Value::from(p.can_play)),
            ("CanPause", Value::from(p.can_pause)),
            ("CanSeek", Value::from(p.can_seek)),
        ]
    }
}

struct LocalPlayer {
    own: OwnConnection,
    conn: Connection,
    shown: Arc<Mutex<Shown>>,
}

pub(crate) struct LocalMedia {
    to_server: mpsc::UnboundedSender<ControlMessage>,
    players: HashMap<u32, LocalPlayer>,
    /// Where the pictures of tracks are kept, once there is one.
    art_dir: Option<PathBuf>,
    art_count: u32,
}

impl LocalMedia {
    pub(crate) fn new(to_server: mpsc::UnboundedSender<ControlMessage>) -> Self {
        Self {
            to_server,
            players: HashMap::new(),
            art_dir: None,
            art_count: 0,
        }
    }

    pub(crate) async fn handle(&mut self, msg: MediaMessage) {
        match msg {
            MediaMessage::Player(player) => self.show(*player).await,
            MediaMessage::Position { id, position_us } => {
                let Some(player) = self.players.get(&id) else {
                    return;
                };
                {
                    let mut shown = lock(&player.shown);
                    shown.player.position_us = position_us;
                    shown.position_at = Instant::now();
                }
                if let Ok(emitter) = SignalEmitter::new(&player.conn, PATH) {
                    let _ = Player::seeked(&emitter, position_us).await;
                }
            }
            MediaMessage::Art { id, data } => self.set_art(id, data).await,
            MediaMessage::Removed { id } => {
                if let Some(player) = self.players.remove(&id) {
                    player.remove().await;
                }
            }
            // Client -> Server.
            MediaMessage::Action { .. } => {}
        }
    }

    /// Take every player off the local bus, and the pictures with them.
    pub(crate) async fn close(&mut self) {
        for (_, player) in self.players.drain() {
            player.remove().await;
        }
        if let Some(dir) = self.art_dir.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    async fn show(&mut self, player: MediaPlayer) {
        let id = player.id;
        if let Some(existing) = self.players.get(&id) {
            let changed = {
                let mut shown = lock(&existing.shown);
                let before = shown.properties();
                shown.player = player;
                shown.position_at = Instant::now();
                let after = shown.properties();
                changed_properties(before, after)
            };
            emit_changed(&existing.conn, changed).await;
            return;
        }
        if self.players.len() >= MAX_DESKTOP_ITEMS {
            return;
        }
        let shown = Arc::new(Mutex::new(Shown {
            player,
            position_at: Instant::now(),
            art_file: None,
        }));
        let name = format!("{MIRROR_NAME_PREFIX}instance{}_{id}", std::process::id());
        let root = Root {
            id,
            shown: Arc::clone(&shown),
            to_server: self.to_server.clone(),
        };
        let controls = Player {
            id,
            shown: Arc::clone(&shown),
            to_server: self.to_server.clone(),
        };
        let own = async {
            let own = OwnConnection::session().await?;
            let served = async {
                own.conn.object_server().at(PATH, root).await?;
                own.conn.object_server().at(PATH, controls).await?;
                own.conn.request_name(name.as_str()).await
            };
            match served.await {
                Ok(()) => Ok(own),
                Err(err) => {
                    own.close().await;
                    Err(err)
                }
            }
        };
        match own.await {
            Ok(own) => {
                let conn = own.conn.clone();
                self.players.insert(id, LocalPlayer { own, conn, shown });
            }
            Err(err) => debug!(error = %err, "cannot show a media player on the local session bus"),
        }
    }

    async fn set_art(&mut self, id: u32, data: Vec<u8>) {
        let Some(player) = self.players.get(&id) else {
            return;
        };
        let file = if data.is_empty() || data.len() > MAX_DESKTOP_FILE_BYTES {
            None
        } else {
            self.art_count = self.art_count.wrapping_add(1);
            let count = self.art_count;
            let dir = self.art_dir.get_or_insert_with(art_dir).clone();
            // A new name each time: desktops keep pictures by their address.
            tokio::task::spawn_blocking(move || {
                write_private(&dir, &format!("{id}-{count}"), &data)
            })
            .await
            .ok()
            .flatten()
        };
        let (changed, old) = {
            let mut shown = lock(&player.shown);
            let before = shown.properties();
            let old = std::mem::replace(&mut shown.art_file, file);
            (changed_properties(before, shown.properties()), old)
        };
        if let Some(old) = old {
            let _ = std::fs::remove_file(old);
        }
        emit_changed(&player.conn, changed).await;
    }
}

/// A directory of this process for the pictures, where other users cannot read.
fn art_dir() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join(format!("{ART_DIR_PREFIX}{}", std::process::id()))
}

/// A client that was killed left its pictures behind: remove those of processes that are gone.
fn remove_stale_art_dirs(own: &std::path::Path) {
    let Some(entries) = own.parent().and_then(|base| std::fs::read_dir(base).ok()) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let pid = name.to_str().and_then(|n| n.strip_prefix(ART_DIR_PREFIX));
        let Some(pid) = pid.and_then(|pid| pid.parse::<u32>().ok()) else {
            continue;
        };
        if !std::path::Path::new(&format!("/proc/{pid}")).exists() {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

fn write_private(dir: &std::path::Path, name: &str, data: &[u8]) -> Option<PathBuf> {
    use std::io::Write;
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    if std::fs::DirBuilder::new().mode(0o700).create(dir).is_ok() {
        remove_stale_art_dirs(dir);
    }
    let path = dir.join(name);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .ok()?;
    file.write_all(data).ok()?;
    Some(path)
}

fn changed_properties(
    before: Vec<(&'static str, Value<'static>)>,
    after: Vec<(&'static str, Value<'static>)>,
) -> HashMap<&'static str, Value<'static>> {
    after
        .into_iter()
        .zip(before)
        .filter(|((_, new), (_, old))| new != old)
        .map(|(new, _)| new)
        .collect()
}

async fn emit_changed(conn: &Connection, changed: HashMap<&'static str, Value<'static>>) {
    if changed.is_empty() {
        return;
    }
    let body = (PLAYER_INTERFACE, changed, Vec::<&str>::new());
    let properties = "org.freedesktop.DBus.Properties";
    let _ = conn
        .emit_signal(None::<()>, PATH, properties, "PropertiesChanged", &body)
        .await;
}

impl LocalPlayer {
    async fn remove(self) {
        if let Some(file) = lock(&self.shown).art_file.take() {
            let _ = std::fs::remove_file(file);
        }
        self.own.close().await;
    }
}

struct Root {
    id: u32,
    shown: Arc<Mutex<Shown>>,
    to_server: mpsc::UnboundedSender<ControlMessage>,
}

#[zbus::interface(name = "org.mpris.MediaPlayer2")]
impl Root {
    fn raise(&self) {
        let (id, action) = (self.id, MediaAction::Raise);
        let _ = self
            .to_server
            .send(ControlMessage::Media(MediaMessage::Action { id, action }));
    }

    fn quit(&self) {}

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_quit(&self) -> bool {
        false
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_raise(&self) -> bool {
        lock(&self.shown).player.can_raise
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn has_track_list(&self) -> bool {
        false
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn identity(&self) -> String {
        lock(&self.shown).player.identity.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn desktop_entry(&self) -> String {
        lock(&self.shown).player.desktop_entry.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn supported_uri_schemes(&self) -> Vec<String> {
        Vec::new()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn supported_mime_types(&self) -> Vec<String> {
        Vec::new()
    }
}

struct Player {
    id: u32,
    shown: Arc<Mutex<Shown>>,
    to_server: mpsc::UnboundedSender<ControlMessage>,
}

impl Player {
    fn act(&self, action: MediaAction) {
        let id = self.id;
        let _ = self
            .to_server
            .send(ControlMessage::Media(MediaMessage::Action { id, action }));
    }
}

// Changes are announced by `emit_changed`, for all properties of one update at once.
#[zbus::interface(name = "org.mpris.MediaPlayer2.Player")]
impl Player {
    fn next(&self) {
        self.act(MediaAction::Next);
    }

    fn previous(&self) {
        self.act(MediaAction::Previous);
    }

    fn pause(&self) {
        self.act(MediaAction::Pause);
    }

    fn play_pause(&self) {
        self.act(MediaAction::PlayPause);
    }

    fn stop(&self) {
        self.act(MediaAction::Stop);
    }

    fn play(&self) {
        self.act(MediaAction::Play);
    }

    fn seek(&self, offset: i64) {
        self.act(MediaAction::Seek { offset_us: offset });
    }

    fn set_position(&self, track_id: ObjectPath<'_>, position: i64) {
        // The local id stands for "no track" when the app's is no object path.
        let track_id = match track_id.as_str() {
            NO_TRACK => lock(&self.shown).player.track_id.clone(),
            other => other.to_string(),
        };
        self.act(MediaAction::SetPosition {
            track_id,
            position_us: position,
        });
    }

    fn open_uri(&self, _uri: String) {}

    #[zbus(signal)]
    async fn seeked(emitter: &SignalEmitter<'_>, position: i64) -> zbus::Result<()>;

    #[zbus(property(emits_changed_signal = "false"))]
    fn playback_status(&self) -> String {
        lock(&self.shown).player.playback_status.clone()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn rate(&self) -> f64 {
        lock(&self.shown).player.rate
    }

    #[zbus(property)]
    fn set_rate(&self, _rate: f64) {}

    #[zbus(property(emits_changed_signal = "false"))]
    fn metadata(&self) -> HashMap<String, OwnedValue> {
        lock(&self.shown).metadata()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn volume(&self) -> f64 {
        lock(&self.shown).player.volume
    }

    #[zbus(property)]
    fn set_volume(&self, volume: f64) {
        if volume.is_finite() {
            self.act(MediaAction::SetVolume {
                volume: volume.max(0.0),
            });
        }
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn position(&self) -> i64 {
        lock(&self.shown).position_us()
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn minimum_rate(&self) -> f64 {
        1.0
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn maximum_rate(&self) -> f64 {
        1.0
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_go_next(&self) -> bool {
        lock(&self.shown).player.can_go_next
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_go_previous(&self) -> bool {
        lock(&self.shown).player.can_go_previous
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_play(&self) -> bool {
        lock(&self.shown).player.can_play
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_pause(&self) -> bool {
        lock(&self.shown).player.can_pause
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_seek(&self) -> bool {
        lock(&self.shown).player.can_seek
    }

    #[zbus(property(emits_changed_signal = "false"))]
    fn can_control(&self) -> bool {
        lock(&self.shown).player.can_control
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(status: &str, position_us: i64, length_us: i64) -> Shown {
        Shown {
            player: MediaPlayer {
                playback_status: status.into(),
                position_us,
                length_us,
                rate: 1.0,
                title: "a".into(),
                ..MediaPlayer::default()
            },
            position_at: Instant::now() - std::time::Duration::from_secs(10),
            art_file: None,
        }
    }

    #[test]
    fn position_runs_on_only_while_playing() {
        assert_eq!(shown("Paused", 5_000_000, 0).position_us(), 5_000_000);
        let playing = shown("Playing", 5_000_000, 0).position_us();
        assert!((15_000_000..16_000_000).contains(&playing));
        assert_eq!(
            shown("Playing", 5_000_000, 8_000_000).position_us(),
            8_000_000
        );
    }

    #[test]
    fn only_changed_properties_are_announced() {
        let before = shown("Paused", 0, 0);
        let mut after = shown("Playing", 9, 0);
        after.player.title = "b".into();
        let changed = changed_properties(before.properties(), after.properties());
        let mut names: Vec<&str> = changed.keys().copied().collect();
        names.sort_unstable();
        assert_eq!(names, ["Metadata", "PlaybackStatus"]);
    }

    #[test]
    fn a_track_id_that_is_no_path_becomes_no_track() {
        let mut shown = shown("Paused", 0, 0);
        shown.player.track_id = "not a path".into();
        assert_eq!(shown.track_id().as_str(), NO_TRACK);
    }
}
