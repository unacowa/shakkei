//! Keeps the server's desktop settings the same as the local desktop's: color scheme, accent
//! color, contrast and titlebar buttons.

use std::time::Duration;

use shakkei_proto::{is_valid_accent_color, is_valid_button_layout, ControlMessage};
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Send the settings now and whenever they change, until the receiver is gone.
pub(crate) async fn watch(tx: mpsc::UnboundedSender<ControlMessage>) {
    use tokio::io::{AsyncBufReadExt, BufReader};

    // 1. Start the change monitor before the initial query so a change made while the
    //    query runs is still seen (its line is buffered in the pipe until we read it).
    let monitor = spawn_settings_monitor();

    // 2. Query and send the initial settings.
    let mut synced = DesktopSettingsSync::default();
    if !synced.sync(&tx, SettingsMask::ALL, true).await {
        return;
    }

    let Some((mut child, using_dbus_monitor)) = monitor else {
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        return;
    };
    let mut lines = BufReader::new(stdout).lines();

    // Trailing-edge debounce: wait 80ms after the last trigger line so KDE/portal
    // finishes updating its cached settings before we re-query.
    let mut pending = SettingsMask::default();
    let debounce = tokio::time::sleep(Duration::from_secs(3600));
    tokio::pin!(debounce);

    loop {
        tokio::select! {
            line_res = lines.next_line() => {
                match line_res {
                    Ok(Some(line)) => {
                        let triggered = monitor_line_triggers(&line, using_dbus_monitor);
                        if triggered.any() {
                            pending = pending.union(triggered);
                            debounce
                                .as_mut()
                                .reset(tokio::time::Instant::now() + Duration::from_millis(80));
                        }
                    }
                    Ok(None) => {
                        tracing::debug!("local desktop-settings watcher stream closed");
                        break;
                    }
                    Err(err) => {
                        warn!(error = %err, "local desktop-settings watcher read error");
                        break;
                    }
                }
            }
            () = &mut debounce, if pending.any() => {
                let mask = std::mem::take(&mut pending);
                if !synced.sync(&tx, mask, false).await {
                    break;
                }
            }
        }
    }
}

/// Parse an XDG `org.freedesktop.appearance` `color-scheme` (`uint32 0|1|2`) from
/// `gdbus call` or `gdbus monitor` output.
fn parse_gdbus_color_scheme(text: &str) -> Option<u32> {
    if let Some(idx) = text.find("uint32 ") {
        let rest = &text[idx + "uint32 ".len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        let val: u32 = digits.parse().ok()?;
        return (val <= 2).then_some(val);
    }
    if let Some(idx) = text.rfind('<') {
        let rest = &text[idx + 1..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            let val: u32 = digits.parse().ok()?;
            return (val <= 2).then_some(val);
        }
    }
    None
}

/// Parse an XDG `org.freedesktop.appearance` `contrast` (`uint32 0|1`) from `gdbus call`
/// output.
fn parse_gdbus_contrast(text: &str) -> Option<u32> {
    let idx = text.find("uint32 ")?;
    let digits: String = text[idx + "uint32 ".len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok().filter(|v| *v <= 1)
}

/// Parse an XDG `org.freedesktop.appearance` `accent-color` (`(ddd)`) from `gdbus call`
/// output such as `(<<(0.2, 0.4, 1.0)>>,)`. Returns `Some(None)` for a parsed but
/// out-of-range triple, which the spec defines as "no accent".
fn parse_gdbus_accent_color(text: &str) -> Option<Option<[f64; 3]>> {
    let start = text.match_indices('(').map(|(i, _)| i + 1).find(|&i| {
        text[i..]
            .trim_start()
            .starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '.')
    })?;
    let end = start + text[start..].find(')')?;
    let parts: Vec<f64> = text[start..end]
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .ok()?;
    let rgb: [f64; 3] = parts.try_into().ok()?;
    Some(is_valid_accent_color(&rgb).then_some(rgb))
}

fn find_on_path(binary: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    std::env::split_paths(&path_var)
        .map(|dir| dir.join(binary))
        .find(|candidate| candidate.is_file())
}

/// Parse a GNOME `button-layout` string from `gdbus call` (`(<<'a:b,c'>>,)`) or
/// `gsettings get` (`'a:b,c'`) output. Returns `None` unless it looks like a layout.
fn parse_button_layout(text: &str) -> Option<String> {
    let start = text.find('\'')? + 1;
    let len = text[start..].find('\'')?;
    let layout = &text[start..start + len];
    is_valid_button_layout(layout).then(|| layout.to_string())
}

/// GNOME's `org.gnome.desktop.wm.preferences` `button-layout` schema default.
const GNOME_DEFAULT_BUTTON_LAYOUT: &str = "appmenu:close";

/// Whether `XDG_CURRENT_DESKTOP` (a `:`-separated list) names GNOME.
fn is_gnome_desktop(current_desktop: Option<&str>) -> bool {
    current_desktop.is_some_and(|d| d.split(':').any(|e| e.eq_ignore_ascii_case("gnome")))
}

/// Decide whether a locally read layout reflects the user's desktop. Outside GNOME, the
/// portal and `gsettings` report GNOME's schema default when nothing set the key; that
/// value would hide minimize/maximize on the server, so treat it as "no preference" and
/// keep the server default.
fn effective_button_layout(layout: String, gnome: bool) -> Option<String> {
    (gnome || layout != GNOME_DEFAULT_BUTTON_LAYOUT).then_some(layout)
}

/// Run a short-lived command and return its stdout if it exits successfully within 5s.
async fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let fut = tokio::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(Duration::from_secs(5), fut)
        .await
        .ok()?
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

async fn read_portal_setting(namespace: &str, key: &str) -> Option<String> {
    command_stdout(
        "gdbus",
        &[
            "call",
            "--session",
            "--dest",
            "org.freedesktop.portal.Desktop",
            "--object-path",
            "/org/freedesktop/portal/desktop",
            "--method",
            "org.freedesktop.portal.Settings.Read",
            namespace,
            key,
        ],
    )
    .await
}

async fn query_local_color_scheme() -> Option<u32> {
    let stdout = read_portal_setting("org.freedesktop.appearance", "color-scheme").await?;
    parse_gdbus_color_scheme(&stdout)
}

/// Read the local accent color. Returns `None` if it could not be read (including a
/// portal with no accent at all), and `Some(None)` for an explicitly unset accent.
async fn query_local_accent_color() -> Option<Option<[f64; 3]>> {
    let stdout = read_portal_setting("org.freedesktop.appearance", "accent-color").await?;
    parse_gdbus_accent_color(&stdout)
}

async fn query_local_contrast() -> Option<u32> {
    let stdout = read_portal_setting("org.freedesktop.appearance", "contrast").await?;
    parse_gdbus_contrast(&stdout)
}

/// Read the local titlebar button layout from the settings portal, else straight from
/// GSettings. Returns `None` if neither could be read, and `Some(None)` when the desktop
/// has no real preference (see [`effective_button_layout`]).
async fn query_local_button_layout() -> Option<Option<String>> {
    const SCHEMA: &str = "org.gnome.desktop.wm.preferences";
    let layout = match read_portal_setting(SCHEMA, "button-layout")
        .await
        .as_deref()
        .and_then(parse_button_layout)
    {
        Some(layout) => layout,
        None => command_stdout("gsettings", &["get", SCHEMA, "button-layout"])
            .await
            .as_deref()
            .and_then(parse_button_layout)?,
    };
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").ok();
    Some(effective_button_layout(
        layout,
        is_gnome_desktop(desktop.as_deref()),
    ))
}

/// Which synced desktop settings to (re-)query.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SettingsMask {
    scheme: bool,
    button_layout: bool,
    accent_color: bool,
    contrast: bool,
}

impl SettingsMask {
    const ALL: Self = Self {
        scheme: true,
        button_layout: true,
        accent_color: true,
        contrast: true,
    };

    fn any(self) -> bool {
        self.scheme || self.button_layout || self.accent_color || self.contrast
    }

    fn union(self, other: Self) -> Self {
        Self {
            scheme: self.scheme || other.scheme,
            button_layout: self.button_layout || other.button_layout,
            accent_color: self.accent_color || other.accent_color,
            contrast: self.contrast || other.contrast,
        }
    }
}

/// Tracks the last desktop settings sent to the server and sends only changes.
#[derive(Default)]
struct DesktopSettingsSync {
    scheme: Option<u32>,
    /// Last layout sent: `None` until the first send, `Some(None)` for "no preference".
    button_layout: Option<Option<String>>,
    /// Last accent sent: `None` until the first send, `Some(None)` for "no accent".
    accent_color: Option<Option<[f64; 3]>>,
    contrast: Option<u32>,
}

impl DesktopSettingsSync {
    /// Send `scheme` if it changed. Returns `false` once the receiver is gone.
    fn send_scheme(&mut self, tx: &mpsc::UnboundedSender<ControlMessage>, scheme: u32) -> bool {
        if self.scheme == Some(scheme) {
            return true;
        }
        info!(scheme, "syncing local color-scheme to server");
        self.scheme = Some(scheme);
        tx.send(ControlMessage::ColorScheme { scheme }).is_ok()
    }

    /// Send `layout` (`None` = no preference) if it changed. Returns `false` once the
    /// receiver is gone.
    fn send_button_layout(
        &mut self,
        tx: &mpsc::UnboundedSender<ControlMessage>,
        layout: Option<String>,
    ) -> bool {
        if self.button_layout.as_ref() == Some(&layout) {
            return true;
        }
        match &layout {
            Some(layout) => info!(%layout, "syncing local titlebar button layout to server"),
            None => info!("no local titlebar button layout preference; using server default"),
        }
        self.button_layout = Some(layout.clone());
        tx.send(ControlMessage::ButtonLayout { layout }).is_ok()
    }

    /// Send `rgb` (`None` = no accent) if it changed. Returns `false` once the receiver
    /// is gone.
    fn send_accent_color(
        &mut self,
        tx: &mpsc::UnboundedSender<ControlMessage>,
        rgb: Option<[f64; 3]>,
    ) -> bool {
        if self.accent_color == Some(rgb) {
            return true;
        }
        info!(?rgb, "syncing local accent-color to server");
        self.accent_color = Some(rgb);
        tx.send(ControlMessage::AccentColor { rgb }).is_ok()
    }

    /// Send `contrast` if it changed. Returns `false` once the receiver is gone.
    fn send_contrast(&mut self, tx: &mpsc::UnboundedSender<ControlMessage>, contrast: u32) -> bool {
        if self.contrast == Some(contrast) {
            return true;
        }
        info!(contrast, "syncing local contrast to server");
        self.contrast = Some(contrast);
        tx.send(ControlMessage::Contrast { contrast }).is_ok()
    }

    /// Re-query the settings in `mask` (concurrently) and send those that changed.
    /// On the `initial` sync an unreadable button layout, accent or contrast counts as
    /// "no preference", so the server drops any value a previous client synced. Returns
    /// `false` once the receiver is gone.
    async fn sync(
        &mut self,
        tx: &mpsc::UnboundedSender<ControlMessage>,
        mask: SettingsMask,
        initial: bool,
    ) -> bool {
        let (new_scheme, new_layout, new_accent, new_contrast) = tokio::join!(
            async {
                if mask.scheme {
                    query_local_color_scheme().await
                } else {
                    None
                }
            },
            async {
                if mask.button_layout {
                    query_local_button_layout().await
                } else {
                    None
                }
            },
            async {
                if mask.accent_color {
                    query_local_accent_color().await
                } else {
                    None
                }
            },
            async {
                if mask.contrast {
                    query_local_contrast().await
                } else {
                    None
                }
            },
        );
        if let Some(scheme) = new_scheme {
            if !self.send_scheme(tx, scheme) {
                return false;
            }
        }
        let new_layout = if initial && mask.button_layout {
            Some(new_layout.flatten())
        } else {
            new_layout
        };
        if let Some(layout) = new_layout {
            if !self.send_button_layout(tx, layout) {
                return false;
            }
        }
        let new_accent = if initial && mask.accent_color {
            Some(new_accent.flatten())
        } else {
            new_accent
        };
        if let Some(rgb) = new_accent {
            if !self.send_accent_color(tx, rgb) {
                return false;
            }
        }
        let new_contrast = if initial && mask.contrast {
            Some(new_contrast.unwrap_or(0))
        } else {
            new_contrast
        };
        if let Some(contrast) = new_contrast {
            if !self.send_contrast(tx, contrast) {
                return false;
            }
        }
        true
    }
}

/// Which settings a line of `dbus-monitor` / `gdbus monitor` output says changed.
fn monitor_line_triggers(line: &str, using_dbus_monitor: bool) -> SettingsMask {
    let appearance = |key: &str| {
        if using_dbus_monitor {
            // dbus-monitor prints signal arguments on separate lines.
            line.contains(key)
        } else {
            line.contains("org.freedesktop.appearance") && line.contains(key)
        }
    };
    // A KDE palette change can switch both the color scheme and the accent.
    let kde_palette = using_dbus_monitor && line.contains("member=notifyChange");
    SettingsMask {
        scheme: kde_palette || appearance("color-scheme"),
        button_layout: line.contains("button-layout"),
        accent_color: kde_palette || appearance("accent-color"),
        contrast: appearance("'contrast'") || appearance("\"contrast\""),
    }
}

fn spawn_settings_monitor() -> Option<(tokio::process::Child, bool)> {
    use tokio::process::Command;

    // Watch for live setting changes on the local session D-Bus:
    // - `org.freedesktop.portal.Settings.SettingChanged` (GNOME / KDE / standard XDG portal)
    // - `org.kde.KGlobalSettings.notifyChange` (KDE Plasma palette/color-scheme switches)
    let dbus_monitor = find_on_path("dbus-monitor");
    let stdbuf = find_on_path("stdbuf");
    let using_dbus_monitor = dbus_monitor.is_some();

    let mut cmd = if let Some(ref mon_bin) = dbus_monitor {
        let args = [
            "--session",
            "type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged'",
            "type='signal',interface='org.kde.KGlobalSettings',member='notifyChange'",
        ];
        if let Some(ref sb) = stdbuf {
            let mut c = Command::new(sb);
            c.arg("-oL").arg(mon_bin).args(args);
            c
        } else {
            let mut c = Command::new(mon_bin);
            c.args(args);
            c
        }
    } else {
        let args = [
            "monitor",
            "--session",
            "--dest",
            "org.freedesktop.portal.Desktop",
            "--object-path",
            "/org/freedesktop/portal/desktop",
        ];
        if let Some(ref sb) = stdbuf {
            let mut c = Command::new(sb);
            c.args(["-oL", "gdbus"]).args(args);
            c
        } else {
            let mut c = Command::new("gdbus");
            c.args(args);
            c
        }
    };

    // `kill_on_drop` only helps when the `Child` is dropped. A client that is killed or
    // crashes drops nothing, and the monitor runs on forever: hundreds of them piled up
    // during testing.
    // Have the kernel kill it when the client goes. The death signal follows the spawning
    // thread, a tokio worker here, which lives until the process exits; it survives the
    // `stdbuf` exec.
    let parent = rustix::process::getpid().as_raw_nonzero().get();
    // SAFETY: pre_exec runs in the forked child before exec; prctl and getppid are
    // async-signal-safe, and no error path allocates (another thread may have held the
    // malloc lock at fork time).
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            // The client may have died before the death signal was set.
            if libc::getppid() != parent {
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }

    match cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => Some((child, using_dbus_monitor)),
        Err(err) => {
            warn!(error = %err, "local desktop-settings watcher unavailable");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_gdbus_color_scheme_extracts_valid_values() {
        assert_eq!(parse_gdbus_color_scheme("(<<uint32 1>>,)"), Some(1));
        assert_eq!(
            parse_gdbus_color_scheme(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 2>)"
            ),
            Some(2)
        );
        assert_eq!(parse_gdbus_color_scheme("(<<uint32 0>>,)"), Some(0));
        assert_eq!(parse_gdbus_color_scheme("(<1>,)"), Some(1));
        assert_eq!(parse_gdbus_color_scheme("(<<2>>,)"), Some(2));
        assert_eq!(parse_gdbus_color_scheme("(<<uint32 9>>,)"), None);
        assert_eq!(parse_gdbus_color_scheme("unrelated"), None);
    }

    #[test]
    fn parse_button_layout_accepts_portal_and_gsettings_output() {
        assert_eq!(
            parse_button_layout("(<<'appmenu:minimize,maximize,close'>>,)\n").as_deref(),
            Some("appmenu:minimize,maximize,close")
        );
        assert_eq!(
            parse_button_layout("'icon:minimize,maximize,close'\n").as_deref(),
            Some("icon:minimize,maximize,close")
        );
        assert_eq!(
            parse_button_layout("'close,minimize:'").as_deref(),
            Some("close,minimize:")
        );
        assert_eq!(parse_button_layout("(<<''>>,)"), None);
        assert_eq!(parse_button_layout("'evil\ninjection:close'"), None);
        assert_eq!(parse_button_layout("unrelated"), None);
    }

    #[test]
    fn effective_button_layout_drops_gnome_default_outside_gnome() {
        assert!(is_gnome_desktop(Some("GNOME")));
        assert!(is_gnome_desktop(Some("ubuntu:GNOME")));
        assert!(!is_gnome_desktop(Some("KDE")));
        assert!(!is_gnome_desktop(Some("sway")));
        assert!(!is_gnome_desktop(None));

        let default = || GNOME_DEFAULT_BUTTON_LAYOUT.to_string();
        assert_eq!(effective_button_layout(default(), true), Some(default()));
        assert_eq!(effective_button_layout(default(), false), None);
        assert_eq!(
            effective_button_layout("icon:minimize,maximize,close".into(), false).as_deref(),
            Some("icon:minimize,maximize,close")
        );
    }

    #[test]
    fn monitor_line_triggers_only_the_changed_setting() {
        let mask = |scheme, button_layout, accent_color, contrast| SettingsMask {
            scheme,
            button_layout,
            accent_color,
            contrast,
        };
        // dbus-monitor: arguments arrive on their own lines.
        assert_eq!(
            monitor_line_triggers("   string \"color-scheme\"", true),
            mask(true, false, false, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"button-layout\"", true),
            mask(false, true, false, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"accent-color\"", true),
            mask(false, false, true, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"contrast\"", true),
            mask(false, false, false, true)
        );
        assert_eq!(
            monitor_line_triggers(
                "signal time=1 sender=:1.5 -> destination=(null destination) path=/KGlobalSettings; interface=org.kde.KGlobalSettings; member=notifyChange",
                true
            ),
            mask(true, false, true, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"gtk-theme\"", true),
            SettingsMask::default()
        );
        // gdbus monitor: one line per signal.
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.gnome.desktop.wm.preferences', 'button-layout', <'close:'>)",
                false
            ),
            mask(false, true, false, false)
        );
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 1>)",
                false
            ),
            mask(true, false, false, false)
        );
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'accent-color', <(0.2, 0.4, 1.0)>)",
                false
            ),
            mask(false, false, true, false)
        );
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'contrast', <uint32 1>)",
                false
            ),
            mask(false, false, false, true)
        );
    }

    #[test]
    fn parses_gdbus_accent_color_and_contrast() {
        assert_eq!(
            parse_gdbus_accent_color("(<<(0.25, 0.5, 1.0)>>,)"),
            Some(Some([0.25, 0.5, 1.0]))
        );
        assert_eq!(
            parse_gdbus_accent_color("(<(0.2078431, 0.5176471, 0.8941177)>,)"),
            Some(Some([0.2078431, 0.5176471, 0.8941177]))
        );
        // Out-of-range components mean "no accent".
        assert_eq!(
            parse_gdbus_accent_color("(<<(-1.0, -1.0, -1.0)>>,)"),
            Some(None)
        );
        assert_eq!(parse_gdbus_accent_color("(<<uint32 1>>,)"), None);
        assert_eq!(parse_gdbus_accent_color("unrelated"), None);
        assert_eq!(parse_gdbus_contrast("(<<uint32 1>>,)"), Some(1));
        assert_eq!(parse_gdbus_contrast("(<<uint32 0>>,)"), Some(0));
        assert_eq!(parse_gdbus_contrast("(<<uint32 7>>,)"), None);
    }

    /// Run by `settings_monitor_dies_with_the_client` in a child process, which it then
    /// kills. `PATH` holds only a fake `dbus-monitor` that sleeps, so no D-Bus is needed.
    #[tokio::test]
    #[ignore = "helper for settings_monitor_dies_with_the_client"]
    async fn settings_monitor_pdeathsig_helper() {
        // Does nothing under `--include-ignored`; only the parent test sets this.
        let Some(dir) = std::env::var_os("SHAKKEI_PDEATHSIG_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let (child, using_dbus_monitor) = spawn_settings_monitor().unwrap();
        assert!(using_dbus_monitor);
        std::fs::write(dir.join("monitor.pid"), child.id().unwrap().to_string()).unwrap();
        tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        drop(child);
    }

    #[test]
    fn settings_monitor_dies_with_the_client() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::{Duration, Instant};

        let dir =
            std::env::temp_dir().join(format!("shakkei-monitor-pdeathsig-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sleep = find_on_path("sleep").expect("sleep not on PATH");
        let fake = dir.join("dbus-monitor");
        std::fs::write(&fake, format!("#!/bin/sh\nexec {} 60\n", sleep.display())).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let pid_file = dir.join("monitor.pid");

        let mut helper = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "desktop_settings::tests::settings_monitor_pdeathsig_helper",
            ])
            .env("SHAKKEI_PDEATHSIG_DIR", &dir)
            .env("PATH", &dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let started = Instant::now();
        let pid = loop {
            if let Some(pid) = std::fs::read_to_string(&pid_file)
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
            {
                break pid;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "monitor never started"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let gone = |pid: i32| {
            std::fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |stat| {
                stat.rsplit(')')
                    .next()
                    .is_some_and(|s| s.trim_start().starts_with('Z'))
            })
        };
        // Otherwise the test would pass without the death signal doing anything.
        assert!(!gone(pid), "fake monitor {pid} was not running");

        // Like a crash or SIGKILL: no destructors run, so `kill_on_drop` can't help.
        helper.kill().unwrap();
        helper.wait().unwrap();

        let started = Instant::now();
        while !gone(pid) && started.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        let died = gone(pid);
        if !died {
            // Still ours: it never died, so its PID can't have been reused.
            // SAFETY: takes no pointers.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(died, "settings monitor {pid} outlived the client");
    }
}
