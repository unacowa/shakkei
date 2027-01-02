//! The settings a user may write by hand, in `$XDG_CONFIG_HOME/shakkei/config.toml` (else
//! `~/.config/shakkei/config.toml`) of the computer they are for.
//!
//! Read once at startup. An environment variable, where an item has one, wins over the file, and
//! the file over the default. A mistake costs only the item it is in: that one keeps its default.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::ffi::OsString;
use std::fmt::Display;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use toml::{Table, Value};

use crate::screen::MAX_SCREEN_SIDE;
use crate::StreamLimits;

/// Whose activity keeps the user from counting as away in the apps of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenceMode {
    /// Any use of the client's computer.
    Client,
    /// Only input to the session's windows.
    Session,
    /// Never away: apps cannot ask.
    Active,
}

impl PresenceMode {
    const NAMES: [(&'static str, Self); 3] = [
        ("client", Self::Client),
        ("session", Self::Session),
        ("active", Self::Active),
    ];

    /// Whether apps can ask how long the user has been away.
    pub fn tells_apps(self) -> bool {
        self != Self::Active
    }

    /// Whether what the client says about its user counts.
    pub fn follows_client(self) -> bool {
        self == Self::Client
    }
}

impl Display for PresenceMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = Self::NAMES.iter().find(|(_, mode)| mode == self);
        write!(f, "\"{}\"", name.map_or("", |(name, _)| name))
    }
}

/// `[performance]`: how the server sends windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Performance {
    /// Send changes of a large part of a window as H.264 pictures.
    pub h264: bool,
    /// Send scrolls too fast to read in half the size.
    pub fast_scroll_half_size: bool,
    /// From how many pixels in a 60th of a second a scroll is that fast.
    pub fast_scroll_speed: u32,
    /// First show a large change after a pause, like another page, in half the size.
    pub page_preview: bool,
    /// How long that pause is, in milliseconds.
    pub page_preview_after_ms: u32,
    /// The lowest picture quality on a slow network.
    pub min_quality: u8,
    /// The picture quality before anything is known about the network.
    pub start_quality: u8,
    /// How long after its last change a window gets its exact pixels, in milliseconds.
    pub full_quality_after_ms: u32,
    /// The most frames of a window on their way at once.
    pub max_frames_in_flight: u8,
}

impl Performance {
    /// The scroll speed from which on scrolls are sent in half the size, if ever.
    pub fn half_size_scroll(&self) -> Option<f32> {
        self.fast_scroll_half_size
            .then_some(self.fast_scroll_speed as f32)
    }

    /// The pause after which a large change is first shown in half the size, if ever.
    pub fn preview_after(&self) -> Option<Duration> {
        self.page_preview
            .then_some(Duration::from_millis(self.page_preview_after_ms.into()))
    }
}

/// The largest scale the client asks apps to draw at, where its display's is larger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderScaleCap {
    #[default]
    Uncapped,
    Scale200,
    Scale150,
    Scale100,
}

impl RenderScaleCap {
    pub fn as_max_factor(self) -> Option<f64> {
        match self {
            Self::Uncapped => None,
            Self::Scale200 => Some(2.0),
            Self::Scale150 => Some(1.5),
            Self::Scale100 => Some(1.0),
        }
    }

    pub fn apply(self, raw_scale: f64) -> f64 {
        let s = if raw_scale.is_finite() && raw_scale >= 1.0 {
            raw_scale
        } else {
            1.0
        };
        match self.as_max_factor() {
            Some(cap) => s.min(cap).max(1.0),
            None => s.min(4.0),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "uncapped" | "none" | "auto" | "0" => Some(Self::Uncapped),
            "2" | "2.0" | "2x" | "2.0x" | "200%" => Some(Self::Scale200),
            "1.5" | "1.5x" | "150%" => Some(Self::Scale150),
            "1" | "1.0" | "1x" | "1.0x" | "100%" => Some(Self::Scale100),
            _ => None,
        }
    }
}

impl Display for RenderScaleCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_max_factor().unwrap_or(0.0))
    }
}

/// `[client]`: how the client shows windows, and what it tells the server.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Client {
    /// Tell the server when this computer is in use or not.
    pub share_activity: bool,
    /// How long a frame may be held back to show frames at an even pace, in milliseconds.
    pub max_smoothing_ms: u32,
    /// Hand frames to the compositor in GPU buffers.
    pub gpu_buffers: bool,
    /// Show the latency statistics from the start.
    pub show_statistics: bool,
    /// Set the windows apart from those of this computer: a badge on the icon, an app id of
    /// their own, and a tag that window rules can match.
    pub mark_windows: bool,
    pub max_scale: RenderScaleCap,
    /// Have the server scale frames down that apps draw larger than the display shows them, as
    /// those that only know whole scales do at 120%.
    pub downscale_hidpi: bool,
    /// The highest picture quality on a fast network.
    pub max_quality: u8,
    /// The most the server may send for windows, in MB/s (0: no limit).
    pub stream_limit_mbs: u32,
    /// The most file transfers may take each way, in MB/s (0: no limit).
    pub transfer_limit_mbs: u32,
    /// Let apps of the session use the cameras of this computer.
    pub camera: bool,
    /// Let apps of the session ask to share the screen of this computer. Its desktop asks the
    /// user each time.
    pub share_screen: bool,
    /// The longest side of the pictures of a shared screen, in pixels.
    pub max_screen_side: u32,
}

impl Client {
    /// What the server has to know of the limits.
    pub fn stream_limits(&self) -> StreamLimits {
        let bytes = |mbs: u32| u64::from(mbs) * 1_000_000;
        StreamLimits {
            max_video_quality: self.max_quality,
            streaming_bps: bytes(self.stream_limit_mbs),
            transfer_bps: bytes(self.transfer_limit_mbs),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub presence: PresenceMode,
    pub performance: Performance,
    pub client: Client,
}

impl Config {
    pub const DEFAULT: Self = Self {
        presence: PresenceMode::Client,
        performance: Performance {
            h264: true,
            fast_scroll_half_size: true,
            fast_scroll_speed: 250,
            page_preview: true,
            page_preview_after_ms: 200,
            min_quality: 22,
            // Above the AQ/spectral threshold (82) and below CPU-only 4:4:4 (85), so fast links
            // stay crisp and GPU-batched from the start while real congestion backs off.
            start_quality: 84,
            full_quality_after_ms: 120,
            max_frames_in_flight: 8,
        },
        client: Client {
            share_activity: true,
            max_smoothing_ms: 24,
            gpu_buffers: true,
            show_statistics: false,
            mark_windows: true,
            max_scale: RenderScaleCap::Uncapped,
            downscale_hidpi: true,
            max_quality: 90,
            stream_limit_mbs: 0,
            transfer_limit_mbs: 0,
            camera: false,
            share_screen: false,
            // Much less work than 3840, and small text is still sharp, unlike at 1920.
            max_screen_side: 2560,
        },
    };
}

impl Default for Config {
    fn default() -> Self {
        Self::DEFAULT
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// The settings of this process: the defaults unless [`Loaded::install`] was called.
pub fn get() -> &'static Config {
    CONFIG.get().unwrap_or(&Config::DEFAULT)
}

/// The user's directory for Shakkei's settings (`$XDG_CONFIG_HOME/shakkei`, else `~/.config/shakkei`).
pub fn dir() -> Option<PathBuf> {
    match std::env::var_os("XDG_CONFIG_HOME").filter(|dir| !dir.is_empty()) {
        Some(dir) => Some(PathBuf::from(dir).join("shakkei")),
        None => Some(PathBuf::from(std::env::var_os("HOME")?).join(".config/shakkei")),
    }
}

/// An item's value in effect, and what set it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    pub value: String,
    pub source: &'static str,
}

/// Something wrong with the settings, and what it is in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub item: String,
    pub reason: String,
}

/// The settings with what `shakkei-server config` tells about them.
#[derive(Debug)]
pub struct Loaded {
    pub config: Config,
    pub path: Option<PathBuf>,
    pub found: bool,
    pub items: Vec<Item>,
    pub problems: Vec<Problem>,
}

/// Read the user's settings.
pub fn load() -> Loaded {
    load_from(dir().map(|dir| dir.join("config.toml")), |name| {
        std::env::var_os(name)
    })
}

fn load_from(path: Option<PathBuf>, env: impl Fn(&str) -> Option<OsString>) -> Loaded {
    let text = path.as_deref().map(std::fs::read_to_string);
    let mut problems = Vec::new();
    let mut found = true;
    let text = match text {
        Some(Ok(text)) => text,
        Some(Err(err)) if err.kind() != std::io::ErrorKind::NotFound => {
            problems.push(Problem {
                item: "config.toml".into(),
                reason: format!("cannot be read, so nothing in it counts: {err}"),
            });
            String::new()
        }
        _ => {
            found = false;
            String::new()
        }
    };
    let (config, items) = parse(&text, env, &mut problems);
    Loaded {
        config,
        path,
        found,
        items,
        problems,
    }
}

impl Loaded {
    /// Make these the settings of this process, and log what is wrong with them.
    pub fn install(self) {
        for Problem { item, reason } in &self.problems {
            tracing::warn!(item, reason, "setting ignored");
        }
        if self.found {
            let path = self.path.as_deref().unwrap_or(Path::new("")).display();
            tracing::info!(%path, "read settings");
        }
        let _ = CONFIG.set(self.config);
    }

    /// Everything about the settings, for people. The items of `sections` are listed.
    pub fn describe(&self, sections: &[&str]) -> String {
        let mut out = match &self.path {
            Some(path) if self.found => format!("file: {}\n", path.display()),
            Some(path) => format!("file: {} (none, using the defaults)\n", path.display()),
            None => "file: none, as neither XDG_CONFIG_HOME nor HOME is set\n".into(),
        };
        for item in &self.items {
            if sections.contains(&item.name.split('.').next().unwrap_or("")) {
                out += &format!("{} = {}  ({})\n", item.name, item.value, item.source);
            }
        }
        for Problem { item, reason } in &self.problems {
            out += &format!("error: {item}: {reason}\n");
        }
        out
    }
}

/// Reads one section, noting the value of each item and the problems.
struct Section<'a> {
    name: &'static str,
    table: Table,
    items: &'a mut Vec<Item>,
    problems: &'a mut Vec<Problem>,
}

impl<'a> Section<'a> {
    fn new(
        name: &'static str,
        file: &mut Table,
        items: &'a mut Vec<Item>,
        problems: &'a mut Vec<Problem>,
    ) -> Self {
        let table = match file.remove(name) {
            Some(Value::Table(table)) => table,
            Some(_) => {
                problems.push(Problem {
                    item: name.into(),
                    reason: format!("must be a section: [{name}]"),
                });
                Table::new()
            }
            None => Table::new(),
        };
        Self {
            name,
            table,
            items,
            problems,
        }
    }

    /// `env` is the value from the environment, if the item's variable is set.
    fn item<T: Display>(
        &mut self,
        key: &str,
        default: T,
        env: Option<Result<T, String>>,
        parse: impl Fn(&Value) -> Result<T, String>,
    ) -> T {
        let name = format!("{}.{key}", self.name);
        let (mut value, mut source) = (default, "default");
        let from_file = self.table.remove(key).map(|v| parse(&v));
        for (from, new_source) in [(from_file, "file"), (env, "environment")] {
            match from {
                Some(Ok(new)) => (value, source) = (new, new_source),
                Some(Err(reason)) => self.problems.push(Problem {
                    item: name.clone(),
                    reason,
                }),
                None => {}
            }
        }
        self.items.push(Item {
            name,
            value: value.to_string(),
            source,
        });
        value
    }

    fn switch(&mut self, key: &str, default: bool, env: Option<Result<bool, String>>) -> bool {
        self.item(key, default, env, |v| {
            v.as_bool()
                .ok_or_else(|| format!("must be true or false, not {v}"))
        })
    }

    fn number<T>(&mut self, key: &str, default: T, range: RangeInclusive<T>) -> T
    where
        T: Display + Copy + PartialOrd + TryFrom<i64>,
    {
        self.item(key, default, None, |v| {
            v.as_integer()
                .and_then(|n| T::try_from(n).ok())
                .filter(|n| range.contains(n))
                .ok_or_else(|| {
                    let (from, to) = (range.start(), range.end());
                    format!("must be a whole number from {from} to {to}, not {v}")
                })
        })
    }
}

impl Drop for Section<'_> {
    fn drop(&mut self) {
        for (key, _) in std::mem::take(&mut self.table) {
            self.problems.push(Problem {
                item: format!("{}.{key}", self.name),
                reason: "there is no such item".into(),
            });
        }
    }
}

fn parse(
    text: &str,
    env: impl Fn(&str) -> Option<OsString>,
    problems: &mut Vec<Problem>,
) -> (Config, Vec<Item>) {
    let mut file = text.parse::<Table>().unwrap_or_else(|err| {
        let line = err
            .span()
            .and_then(|span| text.get(..span.start))
            .map_or(0, |before| before.matches('\n').count() + 1);
        problems.push(Problem {
            item: "config.toml".into(),
            reason: format!(
                "not valid TOML at line {line}, so nothing in it counts: {}",
                err.message()
            ),
        });
        Table::new()
    });
    let env_switch = |name: &str| {
        env(name).map(|v| match v.to_str() {
            Some("1" | "true") => Ok(true),
            Some("0" | "false") => Ok(false),
            _ => Err(format!("${name} must be 1 or 0")),
        })
    };
    let mut items = Vec::new();
    let default = Config::DEFAULT;

    let mut s = Section::new("presence", &mut file, &mut items, problems);
    let presence = s.item("mode", default.presence, None, |v| {
        PresenceMode::NAMES
            .iter()
            .find(|(name, _)| v.as_str() == Some(name))
            .map(|&(_, mode)| mode)
            .ok_or_else(|| format!("must be \"client\", \"session\" or \"active\", not {v}"))
    });
    drop(s);

    let d = default.performance;
    let mut s = Section::new("performance", &mut file, &mut items, problems);
    let mut performance = Performance {
        h264: s.switch("h264", d.h264, env_switch("SHAKKEI_H264")),
        fast_scroll_half_size: s.switch("fast_scroll_half_size", d.fast_scroll_half_size, None),
        fast_scroll_speed: s.number("fast_scroll_speed", d.fast_scroll_speed, 50..=5000),
        page_preview: s.switch("page_preview", d.page_preview, None),
        page_preview_after_ms: s.number(
            "page_preview_after_ms",
            d.page_preview_after_ms,
            100..=5000,
        ),
        min_quality: s.number("min_quality", d.min_quality, 22..=80),
        start_quality: s.number("start_quality", d.start_quality, 22..=95),
        full_quality_after_ms: s.number(
            "full_quality_after_ms",
            d.full_quality_after_ms,
            35..=5000,
        ),
        max_frames_in_flight: s.number("max_frames_in_flight", d.max_frames_in_flight, 3..=16),
    };
    if performance.start_quality < performance.min_quality {
        s.problems.push(Problem {
            item: "performance.start_quality".into(),
            reason: format!(
                "must not be below min_quality ({})",
                performance.min_quality
            ),
        });
        // Above every allowed `min_quality`.
        performance.start_quality = d.start_quality;
        for item in s.items.iter_mut() {
            if item.name == "performance.start_quality" {
                (item.value, item.source) = (d.start_quality.to_string(), "default");
            }
        }
    }
    drop(s);

    let d = default.client;
    let mut s = Section::new("client", &mut file, &mut items, problems);
    let client = Client {
        share_activity: s.switch("share_activity", d.share_activity, None),
        max_smoothing_ms: s.number("max_smoothing_ms", d.max_smoothing_ms, 0..=33),
        // Set to anything, the variable means no.
        gpu_buffers: s.switch(
            "gpu_buffers",
            d.gpu_buffers,
            env("SHAKKEI_SHM_ONLY").map(|_| Ok(false)),
        ),
        show_statistics: s.switch("show_statistics", d.show_statistics, None),
        mark_windows: s.switch("mark_windows", d.mark_windows, None),
        max_scale: s.item("max_scale", d.max_scale, None, |v| {
            let number = v
                .as_float()
                .map(|n| n.to_string())
                .or_else(|| v.as_integer().map(|n| n.to_string()));
            number
                .and_then(|n| RenderScaleCap::from_name(&n))
                .ok_or_else(|| format!("must be 1, 1.5, 2 or 0 for no limit, not {v}"))
        }),
        downscale_hidpi: s.switch("downscale_hidpi", d.downscale_hidpi, None),
        max_quality: s.number("max_quality", d.max_quality, 22..=95),
        stream_limit_mbs: s.number("stream_limit_mbs", d.stream_limit_mbs, 0..=10_000),
        transfer_limit_mbs: s.number("transfer_limit_mbs", d.transfer_limit_mbs, 0..=10_000),
        camera: s.switch("camera", d.camera, None),
        share_screen: s.switch("share_screen", d.share_screen, None),
        max_screen_side: s.number("max_screen_side", d.max_screen_side, 640..=MAX_SCREEN_SIDE),
    };
    drop(s);

    for (key, value) in file {
        problems.push(Problem {
            reason: if value.is_table() {
                "there is no such section".into()
            } else {
                "must be in a section: [presence], [performance] or [client]".into()
            },
            item: key,
        });
    }
    let config = Config {
        presence,
        performance,
        client,
    };
    (config, items)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str, env: &[(&str, &str)]) -> (Config, Vec<Item>, Vec<(String, String)>) {
        let mut problems = Vec::new();
        let (config, items) = parse(
            text,
            |name| {
                let var = env.iter().find(|(n, _)| *n == name);
                var.map(|(_, v)| v.into())
            },
            &mut problems,
        );
        let problems = problems.into_iter().map(|p| (p.item, p.reason));
        (config, items, problems.collect())
    }

    #[test]
    fn without_a_file_everything_is_as_before() {
        let missing =
            std::env::temp_dir().join(format!("shakkei-no-config-{}", std::process::id()));
        let loaded = load_from(Some(missing), |_| None);
        assert!(!loaded.found && loaded.problems.is_empty());
        assert!(loaded.items.iter().all(|i| i.source == "default"));
        let c = loaded.config;
        assert_eq!(c, Config::DEFAULT);
        assert_eq!(&c, get());
        // The constants these were before they became settings.
        assert_eq!(c.performance.half_size_scroll(), Some(250.0));
        assert_eq!(
            c.performance.preview_after(),
            Some(Duration::from_millis(200))
        );
        let p = c.performance;
        assert!(p.h264);
        assert_eq!(
            (p.min_quality, p.start_quality, p.full_quality_after_ms),
            (22, 84, 120)
        );
        assert_eq!((p.max_frames_in_flight, c.client.max_smoothing_ms), (8, 24));
        assert!(c.client.gpu_buffers && c.client.share_activity && !c.client.show_statistics);
    }

    #[test]
    fn every_item_is_read() {
        let (config, items, problems) = read(
            r#"
            [presence]
            mode = "session"      # a comment
            [performance]
            h264 = false
            fast_scroll_half_size = false
            fast_scroll_speed = 400
            page_preview = false
            page_preview_after_ms = 300
            min_quality = 40
            start_quality = 70
            full_quality_after_ms = 500
            max_frames_in_flight = 4
            [client]
            share_activity = false
            max_smoothing_ms = 0
            gpu_buffers = false
            show_statistics = true
            mark_windows = false
            max_scale = 1.5
            downscale_hidpi = false
            max_quality = 80
            stream_limit_mbs = 5
            transfer_limit_mbs = 2
            camera = true
            share_screen = true
            max_screen_side = 1920
            "#,
            &[],
        );
        assert_eq!(problems, []);
        assert!(items.iter().all(|i| i.source == "file"), "{items:?}");
        assert_eq!(
            config,
            Config {
                presence: PresenceMode::Session,
                performance: Performance {
                    h264: false,
                    fast_scroll_half_size: false,
                    fast_scroll_speed: 400,
                    page_preview: false,
                    page_preview_after_ms: 300,
                    min_quality: 40,
                    start_quality: 70,
                    full_quality_after_ms: 500,
                    max_frames_in_flight: 4,
                },
                client: Client {
                    share_activity: false,
                    max_smoothing_ms: 0,
                    gpu_buffers: false,
                    show_statistics: true,
                    mark_windows: false,
                    max_scale: RenderScaleCap::Scale150,
                    downscale_hidpi: false,
                    max_quality: 80,
                    stream_limit_mbs: 5,
                    transfer_limit_mbs: 2,
                    camera: true,
                    share_screen: true,
                    max_screen_side: 1920,
                },
            }
        );
        assert_eq!(
            config.client.stream_limits(),
            StreamLimits {
                max_video_quality: 80,
                streaming_bps: 5_000_000,
                transfer_bps: 2_000_000,
            }
        );
        assert_eq!(config.performance.half_size_scroll(), None);
        assert_eq!(config.performance.preview_after(), None);
    }

    #[test]
    fn a_mistake_costs_only_its_item() {
        let (config, _, problems) = read(
            r#"
            h264 = false
            [presence]
            mode = "away"
            [performance]
            h264 = "yes"
            min_quality = 5
            fast_scroll_speed = -1
            max_frames_in_flight = 300
            full_quality_after_ms = 1.5
            page_previews = false
            page_preview = false
            [chrome]
            x = 1
            [client]
            max_smoothing_ms = 10
            "#,
            &[],
        );
        let mut expected = Config::DEFAULT;
        expected.performance.page_preview = false;
        expected.client.max_smoothing_ms = 10;
        assert_eq!(config, expected);
        let names: Vec<_> = problems.iter().map(|(item, _)| item.as_str()).collect();
        assert_eq!(
            names,
            [
                "presence.mode",
                "performance.h264",
                "performance.fast_scroll_speed",
                "performance.min_quality",
                "performance.full_quality_after_ms",
                "performance.max_frames_in_flight",
                "performance.page_previews",
                "chrome",
                "h264",
            ]
        );
        assert_eq!(problems[3].1, "must be a whole number from 22 to 80, not 5");
    }

    #[test]
    fn an_item_that_no_longer_exists_is_only_reported() {
        let file = "[performance]\nscroll_two_stage = false\nmin_quality = 40";
        let (config, _, problems) = read(file, &[]);
        let mut expected = Config::DEFAULT;
        expected.performance.min_quality = 40;
        assert_eq!(config, expected);
        let reason = "there is no such item".to_string();
        let item = "performance.scroll_two_stage".to_string();
        assert_eq!(problems, [(item, reason)]);
    }

    #[test]
    fn the_first_quality_is_never_below_the_lowest() {
        let text = "[performance]\nmin_quality = 60\nstart_quality = 50";
        let (config, items, problems) = read(text, &[]);
        assert_eq!(config.performance.min_quality, 60);
        assert_eq!(config.performance.start_quality, 84);
        assert_eq!(problems.len(), 1);
        let start = items
            .iter()
            .find(|i| i.name == "performance.start_quality")
            .unwrap();
        assert_eq!((start.value.as_str(), start.source), ("84", "default"));
    }

    #[test]
    fn a_broken_file_leaves_the_defaults() {
        let (config, _, problems) = read("[performance]\nh264 = false\nmin_quality = \n", &[]);
        assert_eq!(config, Config::DEFAULT);
        assert_eq!(problems.len(), 1);
        assert!(problems[0].1.contains("line 3"), "{problems:?}");
        // The environment still counts.
        assert!(
            !read("[", &[("SHAKKEI_H264", "0")]).0.performance.h264,
            "from the environment"
        );
    }

    #[test]
    fn the_environment_wins_over_the_file() {
        let file = "[performance]\nh264 = false\n[client]\ngpu_buffers = true";
        let env = [("SHAKKEI_H264", "1"), ("SHAKKEI_SHM_ONLY", "")];
        let (config, items, problems) = read(file, &env);
        assert_eq!(problems, []);
        assert!(config.performance.h264);
        assert!(!config.client.gpu_buffers);
        let from_env = items.iter().filter(|i| i.source == "environment");
        assert_eq!(from_env.count(), 2);
        // A value that says nothing leaves the file's.
        let (config, _, problems) = read(file, &[("SHAKKEI_H264", "maybe")]);
        assert!(!config.performance.h264);
        assert_eq!(problems.len(), 1);
    }

    #[test]
    fn a_largest_scale_is_one_of_four() {
        let scale = |value: &str| {
            let (config, items, problems) = read(&format!("[client]\nmax_scale = {value}"), &[]);
            let item = items.iter().find(|i| i.name == "client.max_scale").unwrap();
            // What is shown can be written back.
            assert_eq!(
                RenderScaleCap::from_name(&item.value),
                Some(config.client.max_scale)
            );
            (config.client.max_scale, problems.len())
        };
        assert_eq!(scale("0"), (RenderScaleCap::Uncapped, 0));
        assert_eq!(scale("1"), (RenderScaleCap::Scale100, 0));
        assert_eq!(scale("1.5"), (RenderScaleCap::Scale150, 0));
        assert_eq!(scale("2.0"), (RenderScaleCap::Scale200, 0));
        assert_eq!(scale("3"), (RenderScaleCap::Uncapped, 1));
        assert_eq!(scale("\"2x\""), (RenderScaleCap::Uncapped, 1));
    }

    #[test]
    fn without_a_file_the_stream_has_the_servers_own_limits() {
        let limits = Config::DEFAULT.client.stream_limits();
        assert_eq!(limits, StreamLimits::default());
    }

    #[test]
    fn presence_modes() {
        let mode = |name: &str| {
            let (config, _, problems) = read(&format!("[presence]\nmode = \"{name}\""), &[]);
            assert_eq!(problems, []);
            assert_eq!(config.presence.to_string(), format!("\"{name}\""));
            let mode = config.presence;
            (mode.tells_apps(), mode.follows_client())
        };
        assert_eq!(mode("client"), (true, true));
        assert_eq!(mode("session"), (true, false));
        assert_eq!(mode("active"), (false, false));
    }

    #[test]
    fn the_examples_are_valid_and_show_the_defaults() {
        // Set where the launcher is kept next to this source.
        let Some(files) = std::env::var_os("SHAKKEI_CONFIG_EXAMPLES") else {
            return;
        };
        for path in std::env::split_paths(&files) {
            let loaded = load_from(Some(path), |_| None);
            assert!(loaded.found && loaded.problems.is_empty(), "{loaded:?}");
            let mut config = loaded.config;
            // Off unless the owner of the computer says otherwise, as the launcher's do.
            config.client.camera = Config::DEFAULT.client.camera;
            config.client.share_screen = Config::DEFAULT.client.share_screen;
            assert_eq!(config, Config::DEFAULT);
        }
    }
}
