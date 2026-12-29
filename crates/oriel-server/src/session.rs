//! What the server's session has of its own.
//!
//! Validates the host `XDG_RUNTIME_DIR` (refusing any `/tmp` fallback) and creates a private
//! `0700` directory in it for Oriel's own files (the file transfer mount, Xwayland's cookie).
//! Everything else is the user's: see [`crate::login_session`]. Also keeps the desktop
//! settings the client synced, and gives the programs the server starts their environment.

use std::ffi::{OsStr, OsString};
use std::fs::{self, DirBuilder, Permissions};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{bail, Context, Result};
use tracing::{info, warn};

/// The session's paths, displays and synced settings.
#[derive(Debug, Clone, Default)]
pub struct SessionEnvInfo {
    pub runtime_dir: PathBuf,
    pub dbus_address: Option<String>,
    pub wayland_socket: Option<OsString>,
    pub x11_display: Option<String>,
    pub xauthority: Option<PathBuf>,
    pub xdg_current_desktop: Option<String>,
    pub color_scheme: Option<u32>,
    /// Client-synced `org.gnome.desktop.wm.preferences` `button-layout`.
    pub button_layout: Option<String>,
    /// Client-synced `org.freedesktop.appearance` `accent-color` (`None`: no preference).
    pub accent_color: Option<[f64; 3]>,
    /// Client-synced `org.freedesktop.appearance` `contrast`.
    pub contrast: Option<u32>,
}

/// The desktop settings a client synced, in the form [`serve_desktop_settings`] takes.
struct SyncedSettings {
    scheme: Option<u32>,
    button_layout: String,
    accent_color: Option<[f64; 3]>,
    contrast: Option<u32>,
}

impl SyncedSettings {
    /// What apps get until a client syncs its settings.
    fn before_sync() -> Self {
        Self {
            scheme: None,
            button_layout: DEFAULT_BUTTON_LAYOUT.to_string(),
            accent_color: None,
            contrast: None,
        }
    }
}

impl SessionEnvInfo {
    fn synced_settings(&self) -> SyncedSettings {
        SyncedSettings {
            scheme: self.color_scheme,
            button_layout: self
                .button_layout
                .clone()
                .unwrap_or_else(|| DEFAULT_BUTTON_LAYOUT.to_string()),
            accent_color: self.accent_color,
            contrast: self.contrast,
        }
    }
}

/// Serializes updates of the synced settings, so the last one is also the last one served.
static SETTINGS_LOCK: Mutex<()> = Mutex::new(());

static SESSION_INFO: OnceLock<Mutex<SessionEnvInfo>> = OnceLock::new();
/// The session's settings backend, next to the synced settings it serves.
static SETTINGS_PORTAL: OnceLock<crate::settings_portal::SettingsPortal> = OnceLock::new();

/// Validate and return the host `XDG_RUNTIME_DIR`.
///
/// Fails fast if `XDG_RUNTIME_DIR` is unset, is not a real directory, is not
/// owned by the current effective UID, or is accessible by group/other.
pub fn validate_host_runtime_dir() -> Result<PathBuf> {
    let raw = std::env::var_os("XDG_RUNTIME_DIR").context(
        "XDG_RUNTIME_DIR is not set; refusing to fall back to /tmp (ensure a user runtime directory is configured)",
    )?;
    let path = PathBuf::from(&raw);
    if !path.is_absolute() {
        bail!(
            "XDG_RUNTIME_DIR ({}) must be an absolute path",
            path.display()
        );
    }

    let meta = fs::symlink_metadata(&path).with_context(|| {
        format!(
            "XDG_RUNTIME_DIR ({}) does not exist or cannot be inspected",
            path.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        bail!(
            "XDG_RUNTIME_DIR ({}) must be a directory (not a symlink or file)",
            path.display()
        );
    }

    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "XDG_RUNTIME_DIR ({}) is owned by uid {}, expected current uid {}",
            path.display(),
            meta.uid(),
            euid
        );
    }

    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        bail!(
            "XDG_RUNTIME_DIR ({}) has insecure permissions {:04o}; expected 0700",
            path.display(),
            mode
        );
    }

    Ok(path)
}

/// Path to the daemon control socket in the validated host `XDG_RUNTIME_DIR`.
pub fn control_socket_path(host_runtime_dir: &Path) -> PathBuf {
    host_runtime_dir.join("oriel.sock")
}

/// Path to the daemon log file in the validated host `XDG_RUNTIME_DIR`.
pub fn daemon_log_path(host_runtime_dir: &Path) -> PathBuf {
    host_runtime_dir.join("oriel-server.log")
}

/// Explicitly set Unix permissions on a path (bypassing process umask).
pub fn set_mode(path: &Path, mode: u32) -> Result<()> {
    fs::set_permissions(path, Permissions::from_mode(mode))
        .with_context(|| format!("failed to chmod {:04o} {}", mode, path.display()))
}

/// Create a directory with strict `0700` permissions.
pub fn create_private_dir(path: &Path) -> Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
        .with_context(|| format!("failed to create directory {}", path.display()))?;
    set_mode(path, 0o700)?;
    Ok(())
}

/// Owns the session's own directory and its lock, and takes back what the session announced.
pub struct SessionGuard {
    desktop: oriel_desktop::Desktop,
    runtime_dir: PathBuf,
    /// The file transfer mount in the session directory, unmounted once the compositor and
    /// its apps are gone (they may have files open in it).
    xfer_mount: Option<Arc<oriel_proto::xfer_fuse::XferMount>>,
    /// Exclusive `flock` on the session's lock file for the server's lifetime, telling
    /// other servers' [`reap_stale_sessions`] that this session is live.
    _lock: Option<fs::File>,
}

impl SessionGuard {
    /// Become the user's graphical session (see [`crate::login_session`]): only a directory for
    /// Oriel's own files, everything else is the user's.
    pub fn init(host_runtime_dir: &Path) -> Result<Self> {
        crate::login_session::refuse_second_session()?;
        let dbus_address = crate::login_session::user_bus(host_runtime_dir)?;
        let (runtime_dir, lock) = create_session_dir(host_runtime_dir)?;
        std::env::remove_var("DISPLAY");
        std::env::remove_var("XAUTHORITY");
        let _ = SESSION_INFO.set(Mutex::new(SessionEnvInfo {
            runtime_dir: runtime_dir.clone(),
            dbus_address: Some(dbus_address.clone()),
            xdg_current_desktop: Some(desktop_names()),
            ..SessionEnvInfo::default()
        }));
        serve_desktop_settings(&SyncedSettings::before_sync());
        let desktop = oriel_desktop::Desktop::default();
        if let Err(err) = desktop.notifications.serve(&dbus_address) {
            warn!(error = %err, "notification service not started; remote apps cannot show notifications");
        }
        if let Err(err) = SETTINGS_PORTAL
            .get_or_init(Default::default)
            .serve(&dbus_address)
        {
            warn!(error = %err, "settings portal backend not started");
        }
        Ok(Self {
            desktop,
            runtime_dir,
            xfer_mount: None,
            _lock: lock,
        })
    }

    /// Hand the session's file transfer mount to the guard, which unmounts it on drop.
    pub fn set_xfer_mount(&mut self, mount: Arc<oriel_proto::xfer_fuse::XferMount>) {
        self.xfer_mount = Some(mount);
    }

    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    /// The session's desktop services, for the client connections.
    pub fn desktop(&self) -> oriel_desktop::Desktop {
        self.desktop.clone()
    }

    /// Record the Wayland socket name once the headless compositor is ready, and announce the
    /// session to the user's services, which start on demand.
    pub fn announce(&self, socket_name: &OsStr, xwayland: bool) {
        if let Some(mut info) = SESSION_INFO.get().and_then(|lock| lock.lock().ok()) {
            info.wayland_socket = Some(socket_name.to_os_string());
        }
        crate::login_session::announce(xwayland);
    }
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        crate::login_session::withdraw();
        // The process still holds the lock, so these are its own.
        let host_runtime_dir = self.runtime_dir.parent().unwrap_or(&self.runtime_dir);
        if let Some(socket) = session_env().and_then(|info| info.wayland_socket) {
            let mut lock = socket.clone();
            lock.push(".lock");
            let _ = fs::remove_file(host_runtime_dir.join(socket));
            let _ = fs::remove_file(host_runtime_dir.join(lock));
        }
        crate::audio::remove_virtual_audio_devices();
        if let Some(mount) = self.xfer_mount.take() {
            mount.unmount();
        }
        if let Err(err) = fs::remove_dir_all(&self.runtime_dir) {
            if err.kind() != std::io::ErrorKind::NotFound {
                warn!(
                    path = %self.runtime_dir.display(),
                    error = %err,
                    "failed to remove session runtime directory"
                );
            }
        }
    }
}

/// Create this server's session directory and lock it, after cleaning up those of servers that
/// are gone.
fn create_session_dir(host_runtime_dir: &Path) -> Result<(PathBuf, Option<fs::File>)> {
    reap_stale_sessions(host_runtime_dir);
    let runtime_dir = host_runtime_dir.join(format!("{SESSION_DIR_PREFIX}{}", std::process::id()));
    if runtime_dir.exists() {
        remove_session_dir(&runtime_dir).ok();
    }
    create_private_dir(&runtime_dir)?;
    let lock = match lock_session_dir(&runtime_dir) {
        Ok(lock) => Some(lock),
        Err(err) => {
            warn!(error = %err, "failed to lock session directory");
            None
        }
    };
    Ok((runtime_dir, lock))
}

/// Name of the file transfer mount inside a session directory.
pub const XFER_MOUNT_DIR: &str = "oriel-xfer";

/// Remove a session directory, first detaching a transfer mount a crashed server left
/// in it (`remove_dir_all` cannot remove a dead mount).
fn remove_session_dir(dir: &Path) -> std::io::Result<()> {
    oriel_proto::xfer_fuse::unmount_stale(&dir.join(XFER_MOUNT_DIR));
    fs::remove_dir_all(dir)
}

/// Session runtime directories are `<host XDG_RUNTIME_DIR>/<prefix><server pid>`.
const SESSION_DIR_PREFIX: &str = "oriel-session-";

/// A session's lock file: its server holds an exclusive `flock` on it while it runs.
const SESSION_LOCK_FILE: &str = ".lock";

/// Create the session's lock file and take an exclusive `flock` on it, held as long as
/// the returned file stays open. Rust opens files close-on-exec, so launched apps don't
/// inherit the lock and can't keep a dead session looking live.
fn lock_session_dir(runtime_dir: &Path) -> std::io::Result<fs::File> {
    use std::os::fd::AsRawFd;
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(runtime_dir.join(SESSION_LOCK_FILE))?;
    // SAFETY: flock(2) on a file descriptor we own.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(file)
}

/// Whether the server of session directory `dir` (pid `server`) is still running: its
/// lock file is locked. Sessions of servers from before lock files fall back to
/// [`is_running_server`].
fn session_is_live(dir: &Path, server: u32) -> bool {
    use std::os::fd::AsRawFd;
    let Ok(file) = fs::File::open(dir.join(SESSION_LOCK_FILE)) else {
        return is_running_server(server);
    };
    // SAFETY: flock(2) on a file descriptor we own; closing it releases our lock.
    let locked = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) } != 0;
    locked && std::io::Error::last_os_error().raw_os_error() == Some(libc::EWOULDBLOCK)
}

/// Whether `pid` is a running Oriel server (its executable may have been replaced
/// by an upgrade, which Linux reports as `oriel-server (deleted)`).
fn is_running_server(pid: u32) -> bool {
    fs::read_link(format!("/proc/{pid}/exe")).is_ok_and(|exe| {
        exe.file_name()
            .is_some_and(|name| name.as_bytes().starts_with(b"oriel-server"))
    })
}

/// The server pid of a session runtime directory `<host_runtime_dir>/<prefix><pid>`.
fn session_dir_server_pid(host_runtime_dir: &Path, dir: &Path) -> Option<u32> {
    if dir.parent()? != host_runtime_dir {
        return None;
    }
    dir.file_name()?
        .to_str()?
        .strip_prefix(SESSION_DIR_PREFIX)?
        .parse()
        .ok()
}

/// Remove the session directories of servers that are no longer running. A server killed
/// outright (`SIGKILL`, a crash) leaves its own behind.
fn reap_stale_sessions(host_runtime_dir: &Path) {
    let Ok(entries) = fs::read_dir(host_runtime_dir) else {
        return;
    };
    for dir in entries.flatten().map(|entry| entry.path()) {
        let Some(server) = session_dir_server_pid(host_runtime_dir, &dir) else {
            continue;
        };
        if server == std::process::id() || session_is_live(&dir, server) {
            continue;
        }
        match remove_session_dir(&dir) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => warn!(
                path = %dir.display(),
                error = %err,
                "failed to remove stale session runtime directory"
            ),
        }
        info!(
            path = %dir.display(),
            "cleaned up stale session of an exited server"
        );
    }
}

/// `XDG_CURRENT_DESKTOP` for apps: Oriel's own name first, so `.desktop` entries and apps
/// can target it, then the host desktop (`base`, itself a `:`-separated list) whose
/// platform integration (Qt/GTK themes) the session imitates.
fn session_desktop_names(base: Option<&str>) -> String {
    let mut names = vec![crate::apps::DESKTOP_NAME];
    names.extend(
        base.unwrap_or("")
            .split(':')
            .map(str::trim)
            .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case(crate::apps::DESKTOP_NAME)),
    );
    names.join(":")
}

/// `XDG_CURRENT_DESKTOP` for this host's session: the inherited one, else the desktop whose
/// portal is installed.
fn desktop_names() -> String {
    let inherited = std::env::var("XDG_CURRENT_DESKTOP")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let installed = || {
        let has = |portal: &str| {
            [
                "/usr/libexec",
                "/usr/lib",
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib/aarch64-linux-gnu",
            ]
            .iter()
            .any(|dir| Path::new(dir).join(portal).is_file())
        };
        if has("xdg-desktop-portal-kde") {
            Some("KDE".to_string())
        } else if has("xdg-desktop-portal-gtk") {
            Some("GNOME".to_string())
        } else {
            None
        }
    };
    session_desktop_names(inherited.or_else(installed).as_deref())
}

/// Whether the `:`-separated desktop list `desktops` names `name` (ignoring case).
pub(crate) fn desktop_list_has(desktops: &str, name: &str) -> bool {
    desktops
        .split(':')
        .any(|d| d.trim().eq_ignore_ascii_case(name))
}

fn find_xdg_data_path(rel_path: &str) -> Option<PathBuf> {
    let data_dirs = std::env::var_os("XDG_DATA_DIRS")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("/usr/local/share:/usr/share"));
    for dir in std::env::split_paths(&data_dirs) {
        let candidate = dir.join(rel_path);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    let fallback = Path::new("/usr/share").join(rel_path);
    fallback.exists().then_some(fallback)
}

/// GNOME's `color-scheme` and `gtk-theme` for a client color scheme (`0` = no preference,
/// `1` = prefer dark, `2` = prefer light).
fn gnome_appearance(scheme: u32, has_breeze_gtk: bool) -> (&'static str, &'static str) {
    match (scheme, has_breeze_gtk) {
        (1, true) => ("prefer-dark", "Breeze-Dark"),
        (1, false) => ("prefer-dark", "Adwaita-dark"),
        (2, true) => ("prefer-light", "Breeze"),
        (2, false) => ("prefer-light", "Adwaita"),
        (_, true) => ("default", "Breeze"),
        (_, false) => ("default", "Adwaita"),
    }
}

/// Titlebar button layout served to GTK/Chromium/Firefox through the settings portal
/// until the client syncs its own. GNOME's schema default is `appmenu:close`, which
/// hides minimize and maximize; Oriel windows support both, so show them.
const DEFAULT_BUTTON_LAYOUT: &str = "appmenu:minimize,maximize,close";

/// Serve the synced settings from our settings portal backend, to portal-using apps (GTK3 with
/// `GTK_USE_PORTAL=1`, sandboxed apps, Chromium, Firefox) ahead of the other backends.
fn serve_desktop_settings(synced: &SyncedSettings) {
    let SyncedSettings {
        scheme,
        ref button_layout,
        accent_color,
        contrast,
    } = *synced;
    let has_breeze_gtk = find_xdg_data_path("themes/Breeze-Dark").is_some();
    let portal = SETTINGS_PORTAL.get_or_init(Default::default);
    portal.update(&crate::settings_portal::DesktopSettings {
        appearance: scheme.map(|scheme| {
            let (gnome_color_scheme, gtk_theme) = gnome_appearance(scheme, has_breeze_gtk);
            crate::settings_portal::Appearance {
                color_scheme: scheme,
                gnome_color_scheme,
                gtk_theme,
            }
        }),
        button_layout,
        accent_color,
        contrast,
    });
}

/// Record a client-synced setting with `update`, then serve the full synced state. Returns
/// whether there is a session to serve it to.
fn update_synced_settings(update: impl FnOnce(&mut SessionEnvInfo)) -> bool {
    let _guard = SETTINGS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut info) = SESSION_INFO.get().and_then(|lock| lock.lock().ok()) else {
        return false;
    };
    update(&mut info);
    let synced = info.synced_settings();
    drop(info);
    serve_desktop_settings(&synced);
    true
}

/// Apply the client-synced `org.freedesktop.appearance` `color-scheme`
/// (`0` = no preference, `1` = prefer dark, `2` = prefer light).
pub fn apply_color_scheme(scheme: u32) {
    if scheme > 2 {
        warn!(scheme, "ignoring invalid client color-scheme value");
        return;
    }
    if update_synced_settings(|info| info.color_scheme = Some(scheme)) {
        info!(scheme, "applied synced client color-scheme");
    }
}

/// Apply the client-synced `org.freedesktop.appearance` `accent-color` (`None` = no
/// preference: the server's own accent stands).
pub fn apply_accent_color(rgb: Option<[f64; 3]>) {
    if rgb.is_some_and(|rgb| !oriel_proto::is_valid_accent_color(&rgb)) {
        warn!(?rgb, "ignoring invalid client accent-color value");
        return;
    }
    if update_synced_settings(|info| info.accent_color = rgb) {
        info!(?rgb, "applied synced client accent-color");
    }
}

/// Apply the client-synced `org.freedesktop.appearance` `contrast` (`0` = no preference,
/// `1` = higher contrast).
pub fn apply_contrast(contrast: u32) {
    if contrast > 1 {
        warn!(contrast, "ignoring invalid client contrast value");
        return;
    }
    if update_synced_settings(|info| info.contrast = Some(contrast)) {
        info!(contrast, "applied synced client contrast");
    }
}

/// Apply the client-synced titlebar `button-layout` (`None` = the client has no preference,
/// use [`DEFAULT_BUTTON_LAYOUT`]).
pub fn apply_button_layout(layout: Option<&str>) {
    if let Some(layout) = layout {
        if !oriel_proto::is_valid_button_layout(layout) {
            warn!(layout, "ignoring invalid client button-layout value");
            return;
        }
    }
    if update_synced_settings(|info| info.button_layout = layout.map(str::to_string)) {
        info!(
            layout = layout.unwrap_or(DEFAULT_BUTTON_LAYOUT),
            from_client = layout.is_some(),
            "applied titlebar button-layout"
        );
    }
}

/// The session's paths and displays as far as they are known.
pub(crate) fn session_env() -> Option<SessionEnvInfo> {
    let info = SESSION_INFO.get()?.lock().ok()?;
    Some(info.clone())
}

/// The address of the session's D-Bus, once there is a session.
pub fn session_dbus_address() -> Option<String> {
    SESSION_INFO
        .get()
        .and_then(|lock| lock.lock().ok())
        .and_then(|info| info.dbus_address.clone())
}

/// The directory for Oriel's own files, once there is a session.
pub fn session_runtime_dir() -> Option<PathBuf> {
    SESSION_INFO
        .get()
        .and_then(|lock| lock.lock().ok())
        .map(|info| info.runtime_dir.clone())
}

/// Record the active XWayland `DISPLAY` and `XAUTHORITY` paths so subsequent
/// GUI applications automatically inherit them.
pub fn set_x11_env(display: String, xauthority: Option<PathBuf>) {
    if let Some(lock) = SESSION_INFO.get() {
        if let Ok(mut info) = lock.lock() {
            info.x11_display = Some(display);
            info.xauthority = xauthority;
        }
    }
}

/// Clear `DISPLAY` and `XAUTHORITY` from the session environment (e.g., if
/// XWayland exits unexpectedly).
pub fn clear_x11_env() {
    if let Some(lock) = SESSION_INFO.get() {
        if let Ok(mut info) = lock.lock() {
            info.x11_display = None;
            info.xauthority = None;
        }
    }
}

/// Apply the active XWayland `DISPLAY` and `XAUTHORITY` to `cmd`.
/// Returns `true` if an XWayland display is currently active.
pub fn apply_x11_env(cmd: &mut Command) -> bool {
    let Some(lock) = SESSION_INFO.get() else {
        return false;
    };
    let Ok(info) = lock.lock() else {
        return false;
    };
    let Some(disp) = &info.x11_display else {
        return false;
    };
    cmd.env("DISPLAY", disp);
    if let Some(xauth) = &info.xauthority {
        cmd.env("XAUTHORITY", xauth);
    } else {
        cmd.env_remove("XAUTHORITY");
    }
    true
}

/// Fill `buf` with cryptographically secure random bytes via `getrandom(2)`.
pub fn fill_random_bytes(buf: &mut [u8]) -> Result<()> {
    let mut filled = 0;
    while filled < buf.len() {
        let ret = unsafe {
            libc::getrandom(
                buf[filled..].as_mut_ptr().cast::<libc::c_void>(),
                buf.len() - filled,
                0,
            )
        };
        if ret < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err).context("getrandom(2) failed");
        }
        filled += ret as usize;
    }
    Ok(())
}

/// Locate the real `Xwayland` executable on `PATH` (excluding any session shim dir).
pub fn find_xwayland_binary(exclude_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if let Some(excl) = exclude_dir {
                if dir == excl {
                    continue;
                }
            }
            let candidate = dir.join("Xwayland");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for fallback in ["/usr/bin/Xwayland", "/usr/local/bin/Xwayland"] {
        let p = Path::new(fallback);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

/// Write a per-session `MIT-MAGIC-COOKIE-1` Xauthority file (mode `0600`) for
/// `display_num` using 128 bits of CSPRNG entropy from `getrandom(2)`.
pub fn write_xauthority_file(path: &Path, display_num: u32) -> Result<()> {
    let mut cookie = [0u8; 16];
    fill_random_bytes(&mut cookie).context("failed to generate Xauthority cookie")?;

    let hostname = read_hostname();
    let display_str = display_num.to_string();
    let mut data = Vec::with_capacity(128);
    // FamilyLocal (256) with local hostname
    if !hostname.is_empty() {
        append_xauth_record(
            &mut data,
            256,
            hostname.as_bytes(),
            display_str.as_bytes(),
            &cookie,
        );
    }
    // FamilyWild (65535) so local clients connecting via unix socket match regardless of hostname
    append_xauth_record(&mut data, 65535, &[], display_str.as_bytes(), &cookie);

    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = fs::remove_file(path);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("failed to create Xauthority file {}", path.display()))?;
    file.write_all(&data)
        .with_context(|| format!("failed to write Xauthority file {}", path.display()))?;
    set_mode(path, 0o600)?;
    Ok(())
}

fn append_xauth_record(
    out: &mut Vec<u8>,
    family: u16,
    address: &[u8],
    display_num: &[u8],
    cookie: &[u8],
) {
    const AUTH_NAME: &[u8] = b"MIT-MAGIC-COOKIE-1";
    out.extend_from_slice(&family.to_be_bytes());
    out.extend_from_slice(&(address.len() as u16).to_be_bytes());
    out.extend_from_slice(address);
    out.extend_from_slice(&(display_num.len() as u16).to_be_bytes());
    out.extend_from_slice(display_num);
    out.extend_from_slice(&(AUTH_NAME.len() as u16).to_be_bytes());
    out.extend_from_slice(AUTH_NAME);
    out.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
    out.extend_from_slice(cookie);
}

fn read_hostname() -> String {
    let mut buf = [0u8; 256];
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast::<libc::c_char>(), buf.len()) };
    if rc != 0 {
        return String::new();
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

fn sh_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn is_valid_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Remove environment variables that a packaging wrapper (e.g. Nix) injected solely for
/// `oriel-server`'s own `dlopen` GPU drivers so host child apps keep their native drivers.
fn strip_wrapper_env(cmd: &mut Command) {
    let Some(list) = std::env::var_os("ORIEL_WRAPPER_UNSET_ENV") else {
        return;
    };
    if let Some(list_str) = list.to_str() {
        for name in list_str.split(',').filter(|n| is_valid_env_name(n)) {
            cmd.env_remove(name);
        }
    }
    cmd.env_remove("ORIEL_WRAPPER_UNSET_ENV");
}

/// Create a `0700` wrapper script `<runtime_dir>/bin/Xwayland` that execs the
/// real `Xwayland` binary with `-auth <xauth_path>` so Smithay's `XWayland::spawn`
/// enforces MIT-MAGIC-COOKIE-1 authentication.
pub fn write_xwayland_auth_shim(
    runtime_dir: &Path,
    real_xwayland: &Path,
    xauth_path: &Path,
) -> Result<PathBuf> {
    let bin_dir = runtime_dir.join("bin");
    create_private_dir(&bin_dir)?;
    let shim_path = bin_dir.join("Xwayland");
    let real_str = real_xwayland
        .to_str()
        .context("Xwayland binary path must be valid UTF-8")?;
    let xauth_str = xauth_path
        .to_str()
        .context("Xauthority path must be valid UTF-8")?;
    let unset_line = std::env::var("ORIEL_WRAPPER_UNSET_ENV")
        .ok()
        .map(|list| {
            let mut vars: Vec<&str> = list.split(',').filter(|n| is_valid_env_name(n)).collect();
            vars.push("ORIEL_WRAPPER_UNSET_ENV");
            format!("unset {}\n", vars.join(" "))
        })
        .unwrap_or_default();
    let script = format!(
        "#!/bin/sh\n{}exec {} -auth {} \"$@\"\n",
        unset_line,
        sh_single_quote(real_str),
        sh_single_quote(xauth_str),
    );
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = fs::remove_file(&shim_path);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o700)
        .open(&shim_path)
        .with_context(|| {
            format!(
                "failed to create Xwayland auth shim {}",
                shim_path.display()
            )
        })?;
    file.write_all(script.as_bytes())?;
    set_mode(&shim_path, 0o700)?;
    Ok(bin_dir)
}

/// Point a program the server itself starts at the session (see
/// [`crate::login_session::apply_env`]).
pub fn apply_session_env(cmd: &mut Command) {
    strip_wrapper_env(cmd);
    crate::login_session::apply_env(cmd, &session_env().unwrap_or_default());
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn session_desktop_names_puts_oriel_first_and_keeps_host_desktop() {
        assert_eq!(session_desktop_names(None), "ORIEL");
        assert_eq!(session_desktop_names(Some("KDE")), "ORIEL:KDE");
        assert_eq!(
            session_desktop_names(Some("Oriel:ubuntu:GNOME")),
            "ORIEL:ubuntu:GNOME"
        );
        assert!(desktop_list_has("ORIEL:KDE", "kde"));
        assert!(!desktop_list_has("ORIEL:GNOME", "kde"));
    }

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            create_private_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn locked_sessions_are_live_whatever_their_server_binary() {
        let host = TestTempDir::new("oriel-session-lock-test");
        // A pid that is no oriel-server: only the lock can say it's live.
        let session = host.0.join(format!("{SESSION_DIR_PREFIX}999999997"));
        create_private_dir(&session).unwrap();
        let lock = lock_session_dir(&session).unwrap();
        assert!(session_is_live(&session, 999_999_997));
        reap_stale_sessions(&host.0);
        assert!(session.exists(), "a locked session must not be reaped");

        drop(lock);
        // Other tests spawn processes in parallel. A child forked before it execs shares
        // our lock file's open file description (close-on-exec only closes it at exec),
        // so the lock can briefly outlive `drop`: wait for it to go, and reap again if a
        // fork held it just then.
        let deadline = Instant::now() + Duration::from_secs(5);
        while session.exists() && Instant::now() < deadline {
            if !session_is_live(&session, 999_999_997) {
                reap_stale_sessions(&host.0);
            } else {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        assert!(!session.exists(), "an unlocked session must be reaped");
    }

    #[test]
    fn reap_keeps_sessions_of_running_servers_and_other_dirs() {
        let host = TestTempDir::new("oriel-reap-keep-test");
        let other = host.0.join("not-a-session");
        let mine = host
            .0
            .join(format!("{SESSION_DIR_PREFIX}{}", std::process::id()));
        create_private_dir(&other).unwrap();
        create_private_dir(&mine).unwrap();
        reap_stale_sessions(&host.0);
        assert!(other.exists());
        assert!(mine.exists());
    }

    #[test]
    fn sh_single_quote_escapes_shell_metacharacters() {
        assert_eq!(sh_single_quote("/usr/bin/Xwayland"), "'/usr/bin/Xwayland'");
        assert_eq!(sh_single_quote("a'b"), "'a'\\''b'");
        assert_eq!(
            sh_single_quote("dir with spaces/$HOME/`id`"),
            "'dir with spaces/$HOME/`id`'"
        );
    }

    #[test]
    fn xauthority_file_has_valid_records_and_0600_mode() {
        let dir = TestTempDir::new("oriel-xauth-test");
        let xauth = dir.0.join("Xauthority");

        write_xauthority_file(&xauth, 12).unwrap();

        let meta = fs::metadata(&xauth).unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);

        let bytes = fs::read(&xauth).unwrap();
        // Parse at least one MIT-MAGIC-COOKIE-1 record for display "12" with a 16-byte cookie.
        let mut cursor = 0;
        let mut records = 0;
        while cursor < bytes.len() {
            let family = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            let addr_len = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2 + addr_len;
            let num_len = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            assert_eq!(&bytes[cursor..cursor + num_len], b"12");
            cursor += num_len;
            let name_len = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            assert_eq!(&bytes[cursor..cursor + name_len], b"MIT-MAGIC-COOKIE-1");
            cursor += name_len;
            let data_len = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            assert_eq!(data_len, 16);
            cursor += data_len;
            assert!(family == 256 || family == 65535);
            records += 1;
        }
        assert!(records >= 1);
    }

    #[test]
    fn xwayland_auth_shim_passes_auth_flag_via_child_path() {
        let dir = TestTempDir::new("oriel-xshim-test");
        let xauth = dir.0.join("Xauthority");
        write_xauthority_file(&xauth, 7).unwrap();

        let fake_xwayland = Path::new("/bin/echo");
        let bin_dir = write_xwayland_auth_shim(&dir.0, fake_xwayland, &xauth).unwrap();

        let output = Command::new("Xwayland")
            .arg(":7")
            .arg("-rootless")
            .env_clear()
            .env("PATH", &bin_dir)
            .output()
            .unwrap();
        assert!(output.status.success());
        let stdout = String::from_utf8_lossy(&output.stdout);
        let expected = format!("-auth {} :7 -rootless\n", xauth.display());
        assert_eq!(stdout, expected);
    }

    #[test]
    fn apply_session_env_sets_xdg_session_type_wayland() {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("printf '%s' \"$XDG_SESSION_TYPE\"")
            .env("XDG_SESSION_TYPE", "tty");
        apply_session_env(&mut cmd);
        let output = cmd.output().unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout), "wayland");
    }
}
