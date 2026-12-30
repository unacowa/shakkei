//! Shakkei is the user's graphical session, run the way other compositors run theirs
//! (<https://systemd.io/DESKTOP_ENVIRONMENTS/>).
//!
//! It uses the user's own runtime directory, D-Bus, PipeWire and settings, and tells the systemd
//! user manager and D-Bus where the display is, so whatever they start appears in this session.
//! Everything else is the services' own units, which `graphical-session.target` starts and stops.
//! A user has one graphical session at a time: next to another one this refuses to start.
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
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use tracing::{info, warn};

use crate::session::SessionEnvInfo;

/// How long the session waits for Xwayland, so what starts with it finds both displays.
const XWAYLAND_WAIT: Duration = Duration::from_secs(3);

/// The other graphical session this user has, if any, in words for the user.
fn other_session() -> Option<String> {
    let target = output(
        "systemctl",
        &["--user", "is-active", "graphical-session.target"],
    )
    .unwrap_or_default();
    if !matches!(target.trim(), "" | "inactive" | "failed" | "unknown") {
        return Some("graphical-session.target is active".to_owned());
    }
    // Compositors that do not use the target are still known to logind.
    // SAFETY: geteuid(2) has no preconditions and cannot fail.
    let uid = unsafe { libc::geteuid() }.to_string();
    let ids = output(
        "loginctl",
        &["show-user", &uid, "--property=Sessions", "--value"],
    )?;
    let mut args = vec!["show-session"];
    args.extend(ids.split_whitespace());
    if args.len() == 1 {
        return None;
    }
    args.extend(["-p", "Id", "-p", "Type", "-p", "Class", "-p", "State"]);
    graphical_login(&output("loginctl", &args)?)
}

/// The first graphical login of a user in `loginctl show-session` output (one block of
/// `key=value` lines per session).
fn graphical_login(sessions: &str) -> Option<String> {
    sessions.split("\n\n").find_map(|session| {
        let get = |key: &str| {
            session
                .lines()
                .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
                .unwrap_or_default()
        };
        let graphical = matches!(get("Type"), "wayland" | "x11" | "mir");
        (graphical && get("Class") == "user" && get("State") != "closing")
            .then(|| format!("login session {} ({})", get("Id"), get("Type")))
    })
}

/// Fails, with the reason in the unit's status, while the user has another graphical session.
pub(crate) fn refuse_second_session() -> Result<()> {
    if let Some(other) = other_session() {
        notify_systemd(&format!(
            "STATUS=another graphical session is running: {other}"
        ));
        bail!(
            "this user already has a graphical session ({other}), and there can be only one; \
             log out of it first"
        );
    }
    Ok(())
}

/// The variables that tell programs where this session is, as far as they are known.
fn session_vars(info: &SessionEnvInfo) -> Vec<(&'static str, OsString)> {
    let mut vars: Vec<(&'static str, OsString)> = vec![
        ("XDG_SESSION_TYPE", "wayland".into()),
        // GTK 3 takes the settings and file dialogs from the portals, which Shakkei answers.
        ("GTK_USE_PORTAL", "1".into()),
        ("PULSE_SINK", crate::audio::VIRTUAL_SINK_NAME.into()),
        ("PULSE_SOURCE", crate::audio::VIRTUAL_MIC_NAME.into()),
    ];
    if let Some(socket) = &info.wayland_socket {
        vars.push(("WAYLAND_DISPLAY", socket.clone()));
    }
    if let Some(display) = &info.x11_display {
        vars.push(("DISPLAY", display.into()));
    }
    if let Some(xauthority) = &info.xauthority {
        vars.push(("XAUTHORITY", xauthority.into()));
    }
    if let Some(desktop) = &info.xdg_current_desktop {
        vars.push(("XDG_CURRENT_DESKTOP", desktop.into()));
        // What startplasma sets next to `KDE`. Without it apps take the desktop for KDE 4, and
        // Chromium looks for that version's password store.
        if crate::session::desktop_list_has(desktop, "kde") {
            let version = match crate::wallet::find_wallet_daemon() {
                Some(_) => "6",
                None => "5",
            };
            vars.push(("KDE_SESSION_VERSION", version.into()));
            vars.push(("KDE_FULL_SESSION", "true".into()));
        }
    }
    vars
}

/// Every variable [`session_vars`] can set.
const SESSION_VARS: &[&str] = &[
    "XDG_SESSION_TYPE",
    "GTK_USE_PORTAL",
    "PULSE_SINK",
    "PULSE_SOURCE",
    "WAYLAND_DISPLAY",
    "DISPLAY",
    "XAUTHORITY",
    "XDG_CURRENT_DESKTOP",
    "KDE_SESSION_VERSION",
    "KDE_FULL_SESSION",
];

/// Point a program the server itself starts at the session, as [`announce`] does for the others.
pub(crate) fn apply_env(cmd: &mut Command, info: &SessionEnvInfo) {
    for name in SESSION_VARS {
        cmd.env_remove(name);
    }
    cmd.envs(session_vars(info));
}

/// Tell the systemd user manager and D-Bus where the session is, once Xwayland is up too.
pub(crate) fn announce(expect_x11: bool) {
    let deadline = Instant::now() + XWAYLAND_WAIT;
    let info = loop {
        let Some(info) = crate::session::session_env() else {
            return;
        };
        if !expect_x11 || info.x11_display.is_some() || Instant::now() >= deadline {
            break info;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let vars = session_vars(&info);
    let status = Command::new("dbus-update-activation-environment")
        .arg("--systemd")
        .args(vars.iter().map(|(name, _)| name))
        .envs(vars.iter().map(|(name, value)| (name, value)))
        .stdin(Stdio::null())
        .status();
    match status {
        Ok(status) if status.success() => info!(?vars, "graphical session announced"),
        Ok(status) => warn!(%status, "failed to announce the session; services won't find it"),
        Err(err) => warn!(error = %err, "failed to announce the session; services won't find it"),
    }
}

/// Take back what [`announce`] set, so nothing looks for a display that is gone.
pub(crate) fn withdraw() {
    let mut args = vec!["--user", "unset-environment"];
    args.extend(SESSION_VARS);
    if output("systemctl", &args).is_none() {
        warn!("failed to remove the session from the systemd user environment");
    }
}

/// Tell systemd that a `Type=notify` unit is ready. Does nothing outside one.
pub fn notify_ready() {
    notify_systemd("READY=1");
}

/// Send `state` to the service manager (sd_notify(3)), if it asked for it.
fn notify_systemd(state: &str) {
    let Some(path) = std::env::var_os("NOTIFY_SOCKET") else {
        return;
    };
    let address = match path.as_bytes().strip_prefix(b"@") {
        Some(name) => SocketAddr::from_abstract_name(name),
        None => SocketAddr::from_pathname(&path),
    };
    let sent = address
        .and_then(|address| UnixDatagram::unbound()?.send_to_addr(state.as_bytes(), &address));
    if let Err(err) = sent {
        warn!(error = %err, state, "failed to notify systemd");
    }
}

/// Standard output of a command that succeeds.
fn output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    // `systemctl is-active` prints the state and fails when it isn't "active".
    let answered = out.status.success() || !out.stdout.is_empty();
    answered.then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The user's own session bus: the `bus` socket in the host runtime directory, if one
/// is listening there.
pub fn user_bus_address(host_runtime_dir: &Path) -> Option<String> {
    use std::os::unix::fs::FileTypeExt;
    let path = host_runtime_dir.join("bus");
    let is_socket = std::fs::metadata(&path)
        .map(|meta| meta.file_type().is_socket())
        .unwrap_or(false);
    is_socket.then(|| format!("unix:path={}", path.display()))
}

/// The user's own bus, which a graphical session cannot do without.
pub(crate) fn user_bus(host_runtime_dir: &Path) -> Result<String> {
    user_bus_address(host_runtime_dir)
        .context("the user has no D-Bus session bus; is the systemd user manager running?")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_users_graphical_login_is_another_session() {
        let ssh = "Id=3\nType=tty\nClass=user\nState=active\n";
        let greeter = "Id=c1\nType=wayland\nClass=greeter\nState=active\n";
        let ending = "Id=2\nType=wayland\nClass=user\nState=closing\n";
        let plasma = "Id=1\nType=wayland\nClass=user\nState=online\n";
        assert_eq!(graphical_login(""), None);
        assert_eq!(graphical_login(&[ssh, greeter, ending].join("\n")), None);
        assert_eq!(
            graphical_login(&[ssh, plasma].join("\n")).as_deref(),
            Some("login session 1 (wayland)")
        );
    }

    #[test]
    fn every_announced_variable_is_withdrawn() {
        let info = SessionEnvInfo {
            runtime_dir: "/run/user/1/shakkei-session-2".into(),
            wayland_socket: Some("wayland-1".into()),
            x11_display: Some(":0".into()),
            xauthority: Some("/run/user/1/shakkei-session-2/Xauthority".into()),
            xdg_current_desktop: Some("SHAKKEI:KDE".into()),
            ..SessionEnvInfo::default()
        };
        let vars = session_vars(&info);
        assert_eq!(vars.len(), SESSION_VARS.len());
        assert!(vars.iter().all(|(name, _)| SESSION_VARS.contains(name)));
        // The user's own runtime directory and bus stay as they are.
        let mut cmd = Command::new("true");
        apply_env(&mut cmd, &info);
        assert!(!cmd
            .get_envs()
            .any(|(name, _)| name == "XDG_RUNTIME_DIR" || name == "DBUS_SESSION_BUS_ADDRESS"));
    }
}
