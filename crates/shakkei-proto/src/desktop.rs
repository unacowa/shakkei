//! What a desktop's shell shows of the session's apps besides their windows: tray items, media
//! players, and requests to keep the screen on. See `shakkei-desktop` for both ends.
//!
//! Everything here is state the server sends again in full to a client that connects, or a
//! request that refers to that state by id.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used
)]

use serde::{Deserialize, Serialize};

/// Most tray items or media players shown at once.
pub const MAX_DESKTOP_ITEMS: usize = 64;
/// Longest text (title, label, tooltip, URL) in these messages, in bytes.
pub const MAX_DESKTOP_TEXT_BYTES: usize = 4096;
/// Largest side of a [`TrayImage::Argb`].
pub const MAX_TRAY_IMAGE_DIM: u32 = 256;
/// Largest [`TrayImage::File`], and the largest picture in a menu or of an album.
pub const MAX_DESKTOP_FILE_BYTES: usize = 512 * 1024;
/// Most sizes of one tray icon.
pub const MAX_TRAY_IMAGES: usize = 4;
/// Most entries of one menu, submenus included.
pub const MAX_MENU_NODES: usize = 2048;
/// Most properties of one menu entry.
pub const MAX_MENU_PROPERTIES: usize = 32;

/// `text` cut to [`MAX_DESKTOP_TEXT_BYTES`] on a character boundary.
pub fn clamp_text(mut text: String) -> String {
    if text.len() > MAX_DESKTOP_TEXT_BYTES {
        let mut end = MAX_DESKTOP_TEXT_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// One picture of a tray icon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrayImage {
    /// Pixels as `StatusNotifierItem` carries them: ARGB32, big-endian, rows top to bottom.
    Argb {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    /// A PNG or SVG file from the server's icon theme.
    File { mime: String, data: Vec<u8> },
}

impl TrayImage {
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Argb {
                width,
                height,
                data,
            } => {
                (1..=MAX_TRAY_IMAGE_DIM).contains(width)
                    && (1..=MAX_TRAY_IMAGE_DIM).contains(height)
                    && u64::try_from(data.len()).ok()
                        == Some(u64::from(*width) * u64::from(*height) * 4)
            }
            Self::File { mime, data } => {
                matches!(mime.as_str(), "image/png" | "image/svg+xml")
                    && !data.is_empty()
                    && data.len() <= MAX_DESKTOP_FILE_BYTES
            }
        }
    }
}

/// An icon of a tray item: the name the app gave, and pictures for a client whose theme lacks it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayIcon {
    pub name: String,
    /// At most [`MAX_TRAY_IMAGES`].
    pub images: Vec<TrayImage>,
}

impl TrayIcon {
    pub fn is_empty(&self) -> bool {
        self.name.is_empty() && self.images.is_empty()
    }
}

/// A `StatusNotifierItem` of an app in the session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayItem {
    /// Names the item in every other [`TrayMessage`]; never reused within a session.
    pub id: u32,
    pub category: String,
    /// The app's own name for the item (`Id`).
    pub app_id: String,
    pub title: String,
    /// `Passive`, `Active` or `NeedsAttention`.
    pub status: String,
    pub icon: TrayIcon,
    pub overlay_icon: TrayIcon,
    pub attention_icon: TrayIcon,
    pub tooltip_icon: TrayIcon,
    pub tooltip_title: String,
    pub tooltip_text: String,
    /// The item only has a menu: a primary click opens it too.
    pub item_is_menu: bool,
    pub has_menu: bool,
}

/// A value of a menu entry's property (`com.canonical.dbusmenu`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MenuValue {
    Str(String),
    Bool(bool),
    Int(i32),
    /// `icon-data`: a PNG file.
    Bytes(Vec<u8>),
    /// `shortcut`: key combinations, each a list of key names.
    Keys(Vec<Vec<String>>),
}

/// One entry of a menu. A layout lists them parents first, each directly followed by its
/// subtree, so `depth` alone gives the tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuNode {
    pub id: i32,
    /// `0` for the entry the layout was asked for.
    pub depth: u16,
    pub properties: Vec<(String, MenuValue)>,
}

/// A request about a tray item's menu, answered with [`TrayMessage::MenuReply`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MenuRequest {
    /// `AboutToShow`: the menu below entry `parent` is about to open.
    AboutToShow { parent: i32 },
    /// `GetLayout`.
    Layout {
        parent: i32,
        /// How many levels below `parent`, `-1` for all.
        depth: i32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MenuReply {
    /// Whether the app changed the menu for this opening.
    AboutToShow {
        needs_update: bool,
    },
    Layout {
        revision: u32,
        nodes: Vec<MenuNode>,
    },
    /// The app did not answer, or has no such entry.
    Failed,
}

/// What the user did to a tray item on the client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrayAction {
    /// Screen positions are the client's and mean nothing in the session, so none is sent.
    Activate,
    SecondaryActivate,
    ContextMenu,
    Scroll {
        delta: i32,
        /// `horizontal` or `vertical`.
        orientation: String,
    },
    /// `Event` on a menu entry, e.g. `clicked`.
    MenuEvent {
        entry: i32,
        event: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrayMessage {
    /// Server -> Client: an item appeared or changed.
    Item(Box<TrayItem>),
    /// Server -> Client: the item is gone.
    Removed { id: u32 },
    /// Server -> Client: the menu below `parent` changed (`LayoutUpdated`).
    MenuChanged { id: u32, revision: u32, parent: i32 },
    /// Server -> Client: properties of menu entries changed (`ItemsPropertiesUpdated`).
    MenuProperties {
        id: u32,
        updated: Vec<(i32, Vec<(String, MenuValue)>)>,
        removed: Vec<(i32, Vec<String>)>,
    },
    /// Server -> Client: the answer to the [`TrayMessage::MenuRequest`] numbered `request`.
    MenuReply { request: u32, reply: MenuReply },
    /// Client -> Server.
    MenuRequest {
        id: u32,
        request: u32,
        what: MenuRequest,
    },
    /// Client -> Server. `activation_token` is an `xdg-activation` token of the client's
    /// desktop for this click, so the app may raise a window.
    Action {
        id: u32,
        action: TrayAction,
        activation_token: Option<String>,
    },
}

/// A media player (`org.mpris.MediaPlayer2`) of the session.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaPlayer {
    /// Names the player in every other [`MediaMessage`]; never reused within a session.
    pub id: u32,
    pub identity: String,
    pub desktop_entry: String,
    /// `Playing`, `Paused` or `Stopped`.
    pub playback_status: String,
    pub track_id: String,
    pub title: String,
    pub artists: Vec<String>,
    pub album: String,
    pub url: String,
    /// The app's `mpris:artUrl` when the client can fetch it itself (`http`, `https`). A local
    /// file comes in [`MediaMessage::Art`] instead.
    pub art_url: String,
    /// Microseconds; `0` when unknown.
    pub length_us: i64,
    /// Where the track was when this was sent. The client counts on from here while playing.
    pub position_us: i64,
    pub rate: f64,
    pub volume: f64,
    pub can_go_next: bool,
    pub can_go_previous: bool,
    pub can_play: bool,
    pub can_pause: bool,
    pub can_seek: bool,
    pub can_control: bool,
    pub can_raise: bool,
}

/// What the user asked of a media player on the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MediaAction {
    Play,
    Pause,
    PlayPause,
    Stop,
    Next,
    Previous,
    /// Relative, in microseconds.
    Seek {
        offset_us: i64,
    },
    SetPosition {
        track_id: String,
        position_us: i64,
    },
    SetVolume {
        volume: f64,
    },
    Raise,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MediaMessage {
    /// Server -> Client: a player appeared or changed.
    Player(Box<MediaPlayer>),
    /// Server -> Client: the track jumped (`Seeked`) without anything else changing.
    Position { id: u32, position_us: i64 },
    /// Server -> Client: the picture of the current track when it is a file in the session,
    /// at most [`MAX_DESKTOP_FILE_BYTES`]; empty when there is none any more.
    Art { id: u32, data: Vec<u8> },
    /// Server -> Client.
    Removed { id: u32 },
    /// Client -> Server.
    Action { id: u32, action: MediaAction },
}

/// What an app asked to keep from happening while the user is idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InhibitKind {
    /// The screen turning off or locking (`org.freedesktop.ScreenSaver`).
    Screen,
    /// The computer going to sleep (`org.freedesktop.PowerManagement.Inhibit`).
    Sleep,
}

/// One request an app made over D-Bus, which names no window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInhibitor {
    pub kind: InhibitKind,
    pub app: String,
    pub reason: String,
}

/// Server -> Client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdleInhibit {
    /// Whether a surface of the window holds a `zwp_idle_inhibitor_v1`. It counts while the
    /// client's desktop shows the window.
    Window { window_id: u64, active: bool },
    /// Every request made over D-Bus, replacing the list sent before.
    Session(Vec<SessionInhibitor>),
}
