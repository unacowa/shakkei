//! Native Wayland rootless multi-window & unbounded `xdg_popup` presenter
//! built on `smithay-client-toolkit` (`sctk`).

use std::collections::HashMap;

use shakkei_proto::{ControlMessage, WindowId};
use tokio::sync::mpsc;

use crate::gpu_buffers::GpuBuffers;
use crate::idle_inhibit::IdleInhibit;
use crate::video::Mailbox;

mod clipboard;
mod configure;
mod cursor;
mod dialogs;
mod drag;
mod events;
mod frames;
mod icons;
mod input;
mod keep;
#[cfg(test)]
mod on_screen;
mod pointer_constraint;
mod remote;
mod run;
mod scale;
mod stats_overlay;
mod tablet;
mod ui_channel;
mod wayland;

pub use cursor::{ActiveCursor, CursorImage};
pub use run::run_event_loop;
pub use ui_channel::{create_ui_channel, ClientUiEvent, LatestFrames, UiReceiver, UiSender};

/// The state of the UI thread. What only one part needs is in that part's struct.
pub(crate) struct ClientApp {
    wl: wayland::Wayland,
    input: input::Input,
    cursor: cursor::Cursor,
    constraints: pointer_constraint::Constraints,
    tablets: tablet::Tablets,
    clipboard: clipboard::Clipboard,
    drags: drag::Drags,
    icons: icons::Icons,
    stats: stats_overlay::Stats,
    scale: scale::Scale,
    keep: keep::Keep,
    idle_inhibit: IdleInhibit,

    windows: HashMap<WindowId, remote::RemoteWindow>,
    popups: HashMap<WindowId, remote::RemotePopup>,
    surface_to_remote: HashMap<u32, WindowId>,
    latest_frames: Mailbox,
    /// Absent when the compositor has no `linux-dmabuf`, or the user wants none (`gpu_buffers`).
    pub(crate) gpu_buffers: Option<GpuBuffers>,
    /// See [`shakkei_proto::config::Client::mark_windows`].
    mark_windows: bool,

    /// To the server; to nowhere while the connection is lost.
    ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
    exit: bool,
}

impl Drop for ClientApp {
    fn drop(&mut self) {
        self.constraints.clear();
        self.popups.clear();
        self.windows.clear();
        self.surface_to_remote.clear();
        self.drags = drag::Drags::default();
        self.clipboard.source = None;
        self.clipboard.primary_source = None;
        self.cursor.surface.destroy();
        self.tablets.destroy();
        let _ = self.wl.conn.flush();
        crate::xfer::unregister_live_sources(&self.wl.conn);
    }
}
