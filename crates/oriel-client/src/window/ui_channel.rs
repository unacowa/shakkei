//! What the tasks of the connection send to the UI thread, and how.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use oriel_proto::selection::ReceivedClipboard;
use oriel_proto::text_input::TextField;
use oriel_proto::{ControlMessage, WindowId};
use smithay_client_toolkit::reexports::calloop::{
    channel::{self, Channel, Sender as CalloopSender},
    EventLoop,
};
use tokio::sync::mpsc;

use crate::hosts::RenderScaleCap;
use crate::icon::AppIconEntry;
use crate::video::{Frame, Mailbox};

/// Events sent from the QUIC/GStreamer receiver tasks to the Wayland UI thread.
#[derive(Debug)]
pub enum ClientUiEvent {
    WindowCreated {
        window_id: WindowId,
        title: String,
        app_id: String,
        width: u32,
        height: u32,
    },
    WindowParent {
        window_id: WindowId,
        parent_id: Option<WindowId>,
        modal: bool,
    },
    PopupCreated {
        window_id: WindowId,
        parent_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    PopupRepositioned {
        window_id: WindowId,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    StartMove {
        window_id: WindowId,
    },
    StartResize {
        window_id: WindowId,
        edge: u32,
    },
    SetMaximized {
        window_id: WindowId,
        maximized: bool,
    },
    SetMinimized {
        window_id: WindowId,
    },
    /// See [`ControlMessage::ActivateWindow`](oriel_proto::ControlMessage::ActivateWindow).
    ActivateWindow {
        window_id: WindowId,
        activation_token: String,
    },
    SetFullscreen {
        window_id: WindowId,
        fullscreen: bool,
    },
    ShowWindowMenu {
        window_id: WindowId,
        x: i32,
        y: i32,
    },
    SetDecorationMode {
        window_id: WindowId,
        server_side: bool,
    },
    /// See [`ControlMessage::TextField`].
    TextField {
        window_id: WindowId,
        field: Option<TextField>,
    },
    WindowClosed {
        window_id: WindowId,
    },
    /// Signals that a new decoded frame is available in the per-window latest-frame mailbox.
    FrameReady {
        window_id: WindowId,
    },
    CursorUpdate {
        window_id: WindowId,
        visible: bool,
        shape_name: String,
    },
    CursorBitmap {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        hotspot_x: i32,
        hotspot_y: i32,
        bgra: Vec<u8>,
    },
    TabletToolCursorUpdate {
        tool_id: u32,
        visible: bool,
        shape_name: String,
    },
    TabletToolCursorBitmap {
        tool_id: u32,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        hotspot_x: i32,
        hotspot_y: i32,
        bgra: Vec<u8>,
    },
    /// The server's clipboard changed (files already presented locally).
    ClipboardOffer {
        clip: ReceivedClipboard,
        fetch: crate::xfer::SelectionFetcher,
    },
    /// An app in remote window `window_id` started a drag (files already presented
    /// locally): continue it on the local desktop.
    RemoteDragStart {
        window_id: WindowId,
        clip: ReceivedClipboard,
        fetch: crate::xfer::SelectionFetcher,
    },
    /// The remote app the local drag with offer `offer_id` was dropped on is done with it.
    DragFinished {
        offer_id: u64,
    },
    PrimarySelectionText {
        text: String,
    },
    AppIconsUpdated {
        entries: Vec<AppIconEntry>,
    },
    SetMaxScale {
        cap: RenderScaleCap,
    },
    /// Nothing has arrived from the server for a while, or something has again.
    LinkPoor(bool),
    /// The connection is gone. The windows stay, waiting for `LinkRestored`.
    LinkLost,
    /// There is a new connection, which `ctrl_tx` leads to.
    LinkRestored {
        ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
        /// The windows are those from before: the server has been running all the time.
        same_server: bool,
    },
    Disconnected,
}

/// Sender handle used by background tasks to wake and message the Wayland event loop.
/// Video frames are coalesced per window into a 1-slot latest-frame mailbox so stale
/// decoded frames never accumulate in the UI channel.
#[derive(Clone)]
pub struct UiSender {
    tx: CalloopSender<ClientUiEvent>,
    latest_frames: Mailbox,
}

impl UiSender {
    pub fn send(
        &self,
        event: ClientUiEvent,
    ) -> Result<(), std::sync::mpsc::SendError<ClientUiEvent>> {
        self.tx.send(event)
    }

    pub(crate) fn push_frame(&self, window_id: WindowId, frame: Frame) {
        if self.latest_frames.put(window_id, frame) {
            let _ = self.tx.send(ClientUiEvent::FrameReady { window_id });
        }
    }
}

/// Receiver pair passed into `run_event_loop`.
pub struct UiReceiver {
    pub(super) rx: Channel<ClientUiEvent>,
    pub(super) latest_frames: Mailbox,
}

/// Create a `calloop` channel pair for sending `ClientUiEvent`s to the Wayland event loop.
pub fn create_ui_channel() -> (UiSender, UiReceiver) {
    let (tx, rx) = channel::channel();
    let latest_frames = Mailbox::default();
    (
        UiSender {
            tx,
            latest_frames: latest_frames.clone(),
        },
        UiReceiver { rx, latest_frames },
    )
}

/// The latest decoded frame of each window, as a [`UiReceiver`] would present it.
#[derive(Clone)]
pub struct LatestFrames(Mailbox);

impl LatestFrames {
    /// `(width, height, bgra)` of `window_id`'s latest frame, taking it.
    pub fn take(&self, window_id: WindowId) -> Option<(u32, u32, Arc<Vec<u8>>)> {
        let frame = self.0.take(window_id)?;
        Some((frame.width, frame.height, frame.bgra))
    }
}

impl UiReceiver {
    /// Deliver the events to a plain channel instead of a Wayland event loop, from a
    /// thread of their own, for running a client without a display (integration tests).
    pub fn into_headless(self) -> (std::sync::mpsc::Receiver<ClientUiEvent>, LatestFrames) {
        let (tx, rx) = std::sync::mpsc::channel();
        let frames = LatestFrames(self.latest_frames.clone());
        let ui_rx = self.rx;
        std::thread::Builder::new()
            .name("oriel-ui-headless".into())
            .spawn(move || {
                let Ok(mut event_loop) = EventLoop::<bool>::try_new() else {
                    return;
                };
                let inserted = event_loop
                    .handle()
                    .insert_source(ui_rx, move |event, _, closed| match event {
                        channel::Event::Msg(event) => {
                            if tx.send(event).is_err() {
                                *closed = true;
                            }
                        }
                        channel::Event::Closed => *closed = true,
                    });
                if inserted.is_err() {
                    return;
                }
                let mut closed = false;
                while !closed {
                    if event_loop
                        .dispatch(Some(Duration::from_millis(100)), &mut closed)
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .expect("failed to spawn the headless UI thread");
        (rx, frames)
    }
}
