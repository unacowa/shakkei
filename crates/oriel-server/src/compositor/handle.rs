//! Starting the compositor on a thread of its own, and reaching it from the others.

use std::ffi::OsString;

use anyhow::{Context, Result};
use calloop::channel::{self, Channel, Sender as CalloopSender};
use oriel_proto::config::PresenceMode;
use tokio::sync::mpsc;
use tracing::error;

use crate::gpu::GpuMode;

use super::commands::CompositorCommand;
use super::events::CompositorEvent;
use super::run::run_compositor_loop;

/// Handle to interact with the running compositor thread.
#[derive(Clone)]
pub struct CompositorHandle {
    pub socket_name: OsString,
    pub cmd_tx: CalloopSender<CompositorCommand>,
}

/// Sends commands to the compositor thread.
pub type CommandSender = CalloopSender<CompositorCommand>;

/// Resolves once the compositor thread has stopped, however it stopped: returning (on an
/// error) or panicking, or failing to start.
/// The session cannot go on without it: its apps have lost their display.
pub type CompositorExited = tokio::sync::oneshot::Receiver<()>;

/// How to run the compositor.
#[derive(Debug, Clone)]
pub struct Options {
    /// Launched in the session once that is ready, unless empty.
    pub command: Vec<String>,
    /// Run XWayland for X11 apps.
    pub xwayland: bool,
    pub gpu: GpuMode,
    /// Whose activity keeps the user from counting as away.
    pub presence: PresenceMode,
}

/// Start the headless Smithay Wayland compositor on a background OS thread.
pub fn start_compositor(
    options: Options,
) -> Result<(
    CompositorHandle,
    mpsc::UnboundedReceiver<CompositorEvent>,
    CompositorExited,
)> {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    // Dropped when the thread ends, also by unwinding from a panic.
    let (alive_tx, exited_rx) = tokio::sync::oneshot::channel::<()>();
    let (cmd_tx, cmd_rx): (CalloopSender<CompositorCommand>, Channel<CompositorCommand>) =
        channel::channel();

    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<OsString>>(1);
    let cmd_tx_loop = cmd_tx.clone();

    std::thread::Builder::new()
        .name("oriel-comp".into())
        .spawn(move || {
            let _alive = alive_tx;
            if let Err(err) =
                run_compositor_loop(options, event_tx, cmd_rx, cmd_tx_loop, ready_tx.clone())
            {
                error!(error = %err, "headless compositor exited with error");
                let _ = ready_tx.send(Err(err));
            }
        })
        .context("failed to spawn compositor thread")?;

    let socket_name = ready_rx
        .recv()
        .context("compositor thread terminated before signaling ready")??;

    Ok((
        CompositorHandle {
            socket_name,
            cmd_tx,
        },
        event_rx,
        exited_rx,
    ))
}
