//! Apps started for the client, and which window belongs to which.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::os::unix::process::CommandExt;
use std::process::Command;

use anyhow::Result;
use calloop::channel::Sender as CalloopSender;
use oriel_proto::{LaunchState, WindowId};
use tracing::{error, info};

use super::commands::CompositorCommand;
use super::events::CompositorEvent;
use super::AppState;

pub(super) struct LaunchedApp {
    pub(super) launch_id: u64,
    pub(super) name: String,
    pub(super) pgid: i32,
    pub(super) state: LaunchState,
    pub(super) linked_window_id: Option<WindowId>,
}

impl AppState {
    /// Start `exec` in the session and announce it as launching (or as failed). A `launch_id`
    /// of 0 gets the next server-assigned id.
    pub(super) fn launch_app(&mut self, launch_id: u64, name: Option<String>, exec: String) {
        let id = if launch_id == 0 {
            let v = self.next_server_launch_id;
            self.next_server_launch_id += 1;
            v
        } else {
            launch_id
        };
        let display_name = name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| derive_exec_display_name(&exec));
        match spawn_gui_shell(&self.socket_name, &exec, id, self.cmd_tx.clone()) {
            Ok(pgid) => {
                self.launched_apps.insert(
                    id,
                    LaunchedApp {
                        launch_id: id,
                        name: display_name.clone(),
                        pgid,
                        state: LaunchState::Launching,
                        linked_window_id: None,
                    },
                );
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: id,
                    name: display_name,
                    state: LaunchState::Launching,
                });
            }
            Err(err) => {
                error!(error = %err, exec, "failed to launch remote application");
                let _ = self.event_tx.send(CompositorEvent::AppState {
                    launch_id: id,
                    name: display_name,
                    state: LaunchState::Exited(1),
                });
            }
        }
    }

    /// Announce that a launched app exited, and give the window it opened, if any, an entry of
    /// its own.
    pub(super) fn app_exited(&mut self, launch_id: u64, code: i32) {
        if let Some(app) = self.launched_apps.remove(&launch_id) {
            let _ = self.event_tx.send(CompositorEvent::AppState {
                launch_id,
                name: app.name.clone(),
                state: LaunchState::Exited(code),
            });
            if let Some(wid) = app.linked_window_id {
                let entry = self.ledger.give_entry(wid, &app.name);
                self.tell(entry);
            }
        }
    }

    /// Launch the initial command once XWayland has settled and the session is ready.
    pub(super) fn maybe_launch_initial_command(&mut self) {
        if self.initial_x11_settled
            && self.initial_session_ready
            && !self.pending_initial_command.is_empty()
        {
            let cmd = std::mem::take(&mut self.pending_initial_command);
            spawn_gui_command(&self.socket_name, &cmd);
        }
    }
}

pub(super) fn spawn_gui_command(socket_name: &OsString, command: &[String]) {
    if let Err(err) = crate::audio::ensure_virtual_audio_devices() {
        tracing::warn!(error = %err, "no virtual audio devices; apps cannot be heard");
    }
    let mut proc = Command::new(&command[0]);
    proc.args(&command[1..]);
    apply_gui_env(&mut proc, socket_name);
    match proc.spawn() {
        Ok(child) => info!(pid = child.id(), cmd = ?command, "launched target application"),
        Err(err) => error!(error = %err, cmd = ?command, "failed to launch target application"),
    }
}

fn derive_exec_display_name(exec: &str) -> String {
    let tokens: Vec<&str> = exec.split_whitespace().collect();
    if let Some(first) = tokens.first() {
        let base = std::path::Path::new(first)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(first);
        if base == "flatpak" {
            if let Some(app_id) = tokens
                .iter()
                .skip(1)
                .find(|t| !t.starts_with('-') && **t != "run")
            {
                return app_id.rsplit('.').next().unwrap_or(app_id).to_string();
            }
        }
        return base.to_string();
    }
    exec.to_string()
}

fn spawn_gui_shell(
    socket_name: &OsString,
    exec: &str,
    launch_id: u64,
    cmd_tx: CalloopSender<CompositorCommand>,
) -> Result<i32> {
    if let Err(err) = crate::audio::ensure_virtual_audio_devices() {
        tracing::warn!(error = %err, "no virtual audio devices; apps cannot be heard");
    }
    let mut proc = Command::new("/bin/sh");
    proc.arg("-c").arg(exec);
    apply_gui_env(&mut proc, socket_name);
    unsafe {
        proc.pre_exec(|| {
            libc::setpgid(0, 0);
            Ok(())
        });
    }
    let mut child = proc.spawn()?;
    let pid = child.id() as i32;
    info!(pid, launch_id, exec, "launched remote application");
    std::thread::Builder::new()
        .name(format!("oriel-wait-{launch_id}"))
        .spawn(move || {
            let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(1);
            let _ = cmd_tx.send(CompositorCommand::AppExited { launch_id, code });
        })
        .ok();
    Ok(pid)
}

/// Link a newly announced window to the launch it belongs to and mark that launch
/// `Running`. Returns the launch's id and name, or `None` if the window should get its own
/// entry.
///
/// Launches run in their own process group (`spawn_gui_shell`), so a window belongs to the
/// still-launching app whose group contains, or whose group leader is an ancestor of, the
/// window's client process. Without a client pid this only guesses when exactly one launch
/// is pending, so a launch that never opens a window can't swallow another app's window.
pub(super) fn claim_launch_for_window(
    apps: &mut BTreeMap<u64, LaunchedApp>,
    client_pid: Option<i32>,
    window_id: WindowId,
) -> Option<(u64, String)> {
    let is_pending =
        |app: &LaunchedApp| app.state == LaunchState::Launching && app.linked_window_id.is_none();
    let launch_id = match client_pid.filter(|&pid| pid > 0) {
        Some(pid) => {
            let owner = launch_owning_process(apps, pid)?;
            apps.get(&owner).filter(|app| is_pending(app))?.launch_id
        }
        None => {
            let mut pending = apps.values().filter(|app| is_pending(app));
            match (pending.next(), pending.next()) {
                (Some(app), None) => app.launch_id,
                _ => return None,
            }
        }
    };
    let app = apps.get_mut(&launch_id)?;
    app.state = LaunchState::Running;
    app.linked_window_id = Some(window_id);
    Some((app.launch_id, app.name.clone()))
}

/// The launch whose process group contains `pid`, or whose group leader is an ancestor of
/// `pid` (for children that moved to a new process group).
pub(super) fn launch_owning_process(apps: &BTreeMap<u64, LaunchedApp>, pid: i32) -> Option<u64> {
    let by_group = |pgid: i32| {
        apps.values()
            .find(|app| app.pgid > 0 && app.pgid == pgid)
            .map(|app| app.launch_id)
    };
    // SAFETY: getpgid only reads process state.
    let pgid = unsafe { libc::getpgid(pid) };
    if let Some(id) = (pgid > 0).then(|| by_group(pgid)).flatten() {
        return Some(id);
    }
    let mut cur = pid;
    for _ in 0..64 {
        if let Some(id) = by_group(cur) {
            return Some(id);
        }
        cur = parent_pid(cur).filter(|&ppid| ppid > 1)?;
    }
    None
}

fn parent_pid(pid: i32) -> Option<i32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat_ppid(&stat)
}

/// Parse the parent pid from `/proc/<pid>/stat` (`pid (comm) state ppid ...`; `comm` may
/// contain spaces and parentheses).
fn parse_stat_ppid(stat: &str) -> Option<i32> {
    let after_comm = &stat[stat.rfind(')')? + 1..];
    after_comm.split_whitespace().nth(1)?.parse().ok()
}

fn apply_gui_env(proc: &mut Command, socket_name: &OsString) {
    crate::session::apply_session_env(proc);
    proc.env("WAYLAND_DISPLAY", socket_name);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pgid no process can have (above Linux's maximum pid).
    const UNRELATED_PGID: i32 = 1 << 30;

    fn launch(launch_id: u64, pgid: i32) -> (u64, LaunchedApp) {
        let app = LaunchedApp {
            launch_id,
            name: format!("app {launch_id}"),
            pgid,
            state: LaunchState::Launching,
            linked_window_id: None,
        };
        (launch_id, app)
    }

    /// A `sleep` in its own process group, like `spawn_gui_shell` starts apps.
    fn spawn_group_leader() -> std::process::Child {
        use std::os::unix::process::CommandExt;
        Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("spawn sleep")
    }

    #[test]
    fn window_links_to_the_launch_owning_its_process_not_the_oldest() {
        let mut child = spawn_group_leader();
        let pid = child.id() as i32;
        // Launch 1 never opens a window; launch 2's process opens one.
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID), launch(2, pid)]);

        let claimed = claim_launch_for_window(&mut apps, Some(pid), 7);
        assert_eq!(claimed, Some((2, "app 2".to_string())));
        assert_eq!(apps[&2].state, LaunchState::Running);
        assert_eq!(apps[&2].linked_window_id, Some(7));
        assert_eq!(apps[&1].state, LaunchState::Launching);

        // A second window from the same app gets its own entry.
        assert_eq!(claim_launch_for_window(&mut apps, Some(pid), 8), None);
        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn window_from_an_unrelated_process_claims_nothing() {
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID)]);
        let own_pid = std::process::id() as i32;
        assert_eq!(claim_launch_for_window(&mut apps, Some(own_pid), 7), None);
        assert_eq!(apps[&1].state, LaunchState::Launching);
    }

    #[test]
    fn window_from_a_descendant_process_links_to_its_launch() {
        // This test process descends from its parent; treat the parent as the launch.
        let parent = parent_pid(std::process::id() as i32).expect("parent pid");
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID), launch(2, parent)]);
        let own_pid = std::process::id() as i32;
        assert_eq!(launch_owning_process(&apps, own_pid), Some(2));
        assert!(claim_launch_for_window(&mut apps, Some(own_pid), 7).is_some());
    }

    #[test]
    fn window_without_a_pid_only_links_when_one_launch_is_pending() {
        let mut apps = BTreeMap::from([launch(1, UNRELATED_PGID), launch(2, UNRELATED_PGID)]);
        assert_eq!(claim_launch_for_window(&mut apps, None, 7), None);
        apps.remove(&1);
        assert_eq!(
            claim_launch_for_window(&mut apps, None, 7),
            Some((2, "app 2".to_string()))
        );
    }

    #[test]
    fn parses_ppid_from_proc_stat_with_odd_comm() {
        let stat = "1234 (we (ird) name) S 42 1234 1234 0";
        assert_eq!(parse_stat_ppid(stat), Some(42));
        assert_eq!(parse_stat_ppid("garbage"), None);
    }
}
