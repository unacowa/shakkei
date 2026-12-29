//! Apps started for the client, and which process belongs to which.

use std::collections::HashSet;
use std::ffi::OsString;
use std::os::unix::process::CommandExt;
use std::process::Command;

use anyhow::Result;
use calloop::channel::Sender as CalloopSender;
use tracing::{error, info, warn};

use super::commands::CompositorCommand;
use super::AppState;

/// The apps started for the client, and the one the session starts with.
pub(super) struct Launches {
    /// The process groups of the apps started for the client that still run.
    pub(super) groups: HashSet<i32>,
    /// The command to launch once `x11_settled` and `session_ready` (see
    /// [`AppState::maybe_launch_initial_command`]).
    initial_command: Vec<String>,
    /// XWayland is ready, failed, or not used, so X11 apps find their `DISPLAY`.
    x11_settled: bool,
    /// [`CompositorCommand::SessionReady`] arrived.
    session_ready: bool,
}

impl Launches {
    pub(super) fn new(initial_command: Vec<String>) -> Self {
        Self {
            groups: HashSet::new(),
            initial_command,
            x11_settled: true,
            session_ready: false,
        }
    }

    /// The launch with process group `pgid` exited.
    pub(super) fn exited(&mut self, pgid: i32) {
        self.groups.remove(&pgid);
    }

    /// Hold the initial command until XWayland is ready.
    pub(super) fn wait_for_x11(&mut self) {
        self.x11_settled = false;
    }
}

impl AppState {
    /// Start `exec` in the session, in a process group of its own.
    pub(super) fn launch_app(&mut self, exec: &str) {
        match spawn_gui_shell(&self.socket_name, exec, self.cmd_tx.clone()) {
            Ok(pgid) => {
                self.launches.groups.insert(pgid);
            }
            Err(err) => error!(error = %err, exec, "failed to launch remote application"),
        }
    }

    pub(super) fn session_ready(&mut self) {
        self.launches.session_ready = true;
        self.maybe_launch_initial_command();
    }

    /// XWayland is ready, or will not be.
    pub(super) fn x11_settled(&mut self) {
        self.launches.x11_settled = true;
        self.maybe_launch_initial_command();
    }

    /// Launch the initial command also if XWayland or the session never reported ready.
    pub(super) fn launch_initial_command_anyway(&mut self) {
        if self.launches.initial_command.is_empty() {
            return;
        }
        warn!(
            xwayland_ready = self.launches.x11_settled,
            session_ready = self.launches.session_ready,
            "timed out waiting for XWayland/session startup; launching initial command anyway"
        );
        let cmd = std::mem::take(&mut self.launches.initial_command);
        spawn_gui_command(&self.socket_name, &cmd);
    }

    /// Launch the initial command once XWayland has settled and the session is ready.
    fn maybe_launch_initial_command(&mut self) {
        if self.launches.x11_settled
            && self.launches.session_ready
            && !self.launches.initial_command.is_empty()
        {
            let cmd = std::mem::take(&mut self.launches.initial_command);
            spawn_gui_command(&self.socket_name, &cmd);
        }
    }
}

fn spawn_gui_command(socket_name: &OsString, command: &[String]) {
    if let Err(err) = crate::audio::ensure_virtual_audio_devices() {
        warn!(error = %err, "no virtual audio devices; apps cannot be heard");
    }
    let mut proc = Command::new(&command[0]);
    proc.args(&command[1..]);
    apply_gui_env(&mut proc, socket_name);
    match proc.spawn() {
        Ok(child) => info!(pid = child.id(), cmd = ?command, "launched target application"),
        Err(err) => error!(error = %err, cmd = ?command, "failed to launch target application"),
    }
}

fn spawn_gui_shell(
    socket_name: &OsString,
    exec: &str,
    cmd_tx: CalloopSender<CompositorCommand>,
) -> Result<i32> {
    if let Err(err) = crate::audio::ensure_virtual_audio_devices() {
        warn!(error = %err, "no virtual audio devices; apps cannot be heard");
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
    info!(pid, exec, "launched remote application");
    std::thread::Builder::new()
        .name(format!("oriel-wait-{pid}"))
        .spawn(move || {
            let status = child.wait();
            info!(pid, ?status, "launched application exited");
            let _ = cmd_tx.send(CompositorCommand::AppExited { pgid: pid });
        })
        .ok();
    Ok(pid)
}

/// The launch (its process group) that `pid` is in, or whose group leader is an ancestor of
/// `pid` (for children that moved to a new process group).
pub(super) fn launch_owning_process(launches: &HashSet<i32>, pid: i32) -> Option<i32> {
    // SAFETY: getpgid only reads process state.
    let pgid = unsafe { libc::getpgid(pid) };
    if launches.contains(&pgid) {
        return Some(pgid);
    }
    let mut cur = pid;
    for _ in 0..64 {
        if launches.contains(&cur) {
            return Some(cur);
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

    #[test]
    fn a_process_belongs_to_the_launch_it_descends_from() {
        // This test process descends from its parent; treat the parent as the launch.
        let own_pid = i32::try_from(std::process::id()).unwrap();
        let parent = parent_pid(own_pid).expect("parent pid");
        let launches = HashSet::from([UNRELATED_PGID, parent]);
        assert_eq!(launch_owning_process(&launches, own_pid), Some(parent));
        let launches = HashSet::from([UNRELATED_PGID]);
        assert_eq!(launch_owning_process(&launches, own_pid), None);
    }

    #[test]
    fn parses_ppid_from_proc_stat_with_odd_comm() {
        let stat = "1234 (we (ird) name) S 42 1234 1234 0";
        assert_eq!(parse_stat_ppid(stat), Some(42));
        assert_eq!(parse_stat_ppid("garbage"), None);
    }
}
