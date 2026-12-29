//! What the compositor tells the rest of the server, and how each event reaches a client that
//! was not listening.

use std::os::unix::io::OwnedFd;
use std::path::PathBuf;
use std::sync::Arc;

use oriel_proto::text_input::TextField;
use oriel_proto::{FrameRect, LaunchState, WindowId};

use crate::damage::FrameDamage;
use crate::gpu::FramePixels;
use crate::windows::{self};

use super::AppState;

/// Events emitted by the headless compositor to the QUIC server loop.
#[derive(Debug, Clone)]
pub enum CompositorEvent {
    WindowCreated {
        window_id: WindowId,
        title: String,
        app_id: String,
        width: u32,
        height: u32,
    },
    /// See [`ControlMessage::WindowParent`].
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
    PopupFrame {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        geometry: FrameRect,
        input_bounds: FrameRect,
        opaque: FrameRect,
        bgra: Vec<u8>,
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
    /// See [`oriel_proto::ControlMessage::TextField`].
    TextField {
        window_id: WindowId,
        field: Option<TextField>,
    },
    WindowConfigured {
        window_id: WindowId,
        width: u32,
        height: u32,
        scale_factor: f64,
    },
    WindowClosed {
        window_id: WindowId,
    },
    FrameCommitted {
        window_id: WindowId,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        geometry: FrameRect,
        input_bounds: FrameRect,
        opaque: FrameRect,
        pixels: FramePixels,
        /// What changed since the window's previous `FrameCommitted`.
        damage: FrameDamage,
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
    /// A session app's clipboard selection changed (see `oriel_proto::selection`): the
    /// types it offers, its text when small, and its files (local paths from its
    /// `text/uri-list`).
    ClipboardOffer {
        offer_id: u64,
        mimes: Vec<String>,
        text: Option<String>,
        paths: Option<Vec<PathBuf>>,
    },
    /// An app in remote window `window_id` started a drag that can leave the session (see
    /// `oriel_proto::selection::has_interchange_mime`); the client continues it on its
    /// desktop. `paths` are the files from its `text/uri-list`.
    DragOffer {
        window_id: WindowId,
        offer_id: u64,
        mimes: Vec<String>,
        paths: Option<Vec<PathBuf>>,
    },
    /// The client's drag with offer `offer_id` is over: the app it was dropped on is done
    /// with it, or it ended without a drop.
    DragFinished {
        offer_id: u64,
    },
    /// The session's primary selection is `text`. `serial` tells one selection from the next.
    PrimarySelectionText {
        serial: u64,
        text: String,
    },
    AppState {
        launch_id: u64,
        name: String,
        state: LaunchState,
    },
    /// See [`ControlMessage::AppWindow`](oriel_proto::ControlMessage::AppWindow).
    AppWindow {
        launch_id: u64,
        window_id: WindowId,
    },
    /// See [`ControlMessage::ActivateWindow`](oriel_proto::ControlMessage::ActivateWindow).
    ActivateWindow {
        window_id: WindowId,
        activation_token: String,
    },
    /// Emitted at the exact point a [`CompositorCommand::Snapshot`] with this id was taken.
    /// Every event before it is already reflected in the snapshot.
    SnapshotTaken {
        sync_id: u64,
    },
    /// See [`oriel_proto::desktop::IdleInhibit::Window`].
    IdleInhibit {
        window_id: WindowId,
        active: bool,
    },
}

/// How an event reaches a client that was not listening when it was sent: one that just
/// connected, or one that fell behind. See [`crate::resync`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Replay {
    /// It tells how the session is. The snapshot tells that too, as far as it is still
    /// true, so an event from before the snapshot is dropped.
    State,
    /// The newest picture of a window (`popup` false) or popup: state, but kept until the
    /// snapshot, because a later picture can take the place of an unread one.
    Picture { popup: bool, window_id: WindowId },
    /// It asks for something once. No snapshot tells it, so it is never dropped, and is
    /// sent after the snapshot that names its window.
    Request,
    /// Where in the stream snapshot `sync_id` was taken.
    Marker(u64),
}

impl CompositorEvent {
    /// Every event is classified here: what is `State` must be in
    /// `AppState::snapshot_events`.
    pub(crate) fn replay(&self) -> Replay {
        match self {
            Self::WindowCreated { .. }
            | Self::WindowParent { .. }
            | Self::PopupCreated { .. }
            | Self::PopupRepositioned { .. }
            | Self::SetDecorationMode { .. }
            | Self::TextField { .. }
            | Self::WindowConfigured { .. }
            | Self::WindowClosed { .. }
            | Self::CursorUpdate { .. }
            | Self::CursorBitmap { .. }
            | Self::TabletToolCursorUpdate { .. }
            | Self::TabletToolCursorBitmap { .. }
            | Self::ClipboardOffer { .. }
            | Self::PrimarySelectionText { .. }
            | Self::AppState { .. }
            | Self::AppWindow { .. }
            | Self::IdleInhibit { .. } => Replay::State,
            Self::FrameCommitted { window_id, .. } => Replay::Picture {
                popup: false,
                window_id: *window_id,
            },
            Self::PopupFrame { window_id, .. } => Replay::Picture {
                popup: true,
                window_id: *window_id,
            },
            // The two an app can ask for before anyone listens are also repeated by the
            // snapshot until a client answers: see `Ledger::ask`.
            Self::SetMaximized { .. }
            | Self::SetFullscreen { .. }
            | Self::StartMove { .. }
            | Self::StartResize { .. }
            | Self::SetMinimized { .. }
            | Self::ShowWindowMenu { .. }
            | Self::DragOffer { .. }
            | Self::DragFinished { .. }
            | Self::ActivateWindow { .. } => Replay::Request,
            Self::SnapshotTaken { sync_id } => Replay::Marker(*sync_id),
        }
    }
}

/// Fetches type `mime` of the client's selection `offer_id` into the pipe `fd`.
#[derive(Clone)]
pub struct SelectionFetcher(pub Arc<dyn Fn(u64, String, OwnedFd) + Send + Sync>);

impl std::fmt::Debug for SelectionFetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SelectionFetcher")
    }
}

impl From<windows::Event<FramePixels>> for CompositorEvent {
    fn from(event: windows::Event<FramePixels>) -> Self {
        use windows::{Ask, Event};
        match event {
            Event::Created {
                id,
                title,
                app_id,
                width,
                height,
            } => Self::WindowCreated {
                window_id: id,
                title,
                app_id,
                width,
                height,
            },
            Event::Decoration { id, server_side } => Self::SetDecorationMode {
                window_id: id,
                server_side,
            },
            Event::Parent { id, dialog_of } => Self::WindowParent {
                window_id: id,
                parent_id: dialog_of.parent_id,
                modal: dialog_of.modal,
            },
            Event::Resized {
                id,
                width,
                height,
                scale_factor,
            } => Self::WindowConfigured {
                window_id: id,
                width,
                height,
                scale_factor,
            },
            Event::Asked { id, ask } => match ask {
                Ask::Maximized(maximized) => Self::SetMaximized {
                    window_id: id,
                    maximized,
                },
                Ask::Fullscreen(fullscreen) => Self::SetFullscreen {
                    window_id: id,
                    fullscreen,
                },
            },
            Event::Frame { id, frame, damage } => Self::FrameCommitted {
                window_id: id,
                width: frame.width,
                height: frame.height,
                logical_width: frame.logical_width,
                logical_height: frame.logical_height,
                geometry: frame.geometry,
                input_bounds: frame.input_bounds,
                opaque: frame.opaque,
                pixels: frame.pixels,
                damage,
            },
            Event::PopupCreated {
                id,
                parent_id,
                x,
                y,
                width,
                height,
            } => Self::PopupCreated {
                window_id: id,
                parent_id,
                x,
                y,
                width,
                height,
            },
            Event::PopupMoved {
                id,
                x,
                y,
                width,
                height,
            } => Self::PopupRepositioned {
                window_id: id,
                x,
                y,
                width,
                height,
            },
            Event::PopupFrame { id, frame } => Self::PopupFrame {
                window_id: id,
                width: frame.width,
                height: frame.height,
                logical_width: frame.logical_width,
                logical_height: frame.logical_height,
                geometry: frame.geometry,
                input_bounds: frame.input_bounds,
                opaque: frame.opaque,
                bgra: Arc::unwrap_or_clone(frame.pixels.to_cpu_bgra()),
            },
            Event::Closed { id } => Self::WindowClosed { window_id: id },
            Event::Program {
                launch_id,
                name,
                state,
            } => Self::AppState {
                launch_id,
                name,
                state,
            },
            Event::ProgramWindow { launch_id, id } => Self::AppWindow {
                launch_id,
                window_id: id,
            },
        }
    }
}

impl AppState {
    /// Events that bring a freshly connected (or resyncing) client up to date: every
    /// running app, and every window and popup.
    pub(super) fn snapshot_events(&self) -> Vec<CompositorEvent> {
        let mut events = Vec::new();
        for app in self.launched_apps.values() {
            if !matches!(app.state, LaunchState::Exited(_)) {
                events.push(CompositorEvent::AppState {
                    launch_id: app.launch_id,
                    name: app.name.clone(),
                    state: app.state,
                });
                if let Some(window_id) = app.linked_window_id {
                    events.push(CompositorEvent::AppWindow {
                        launch_id: app.launch_id,
                        window_id,
                    });
                }
            }
        }
        events.extend(self.ledger.snapshot().into_iter().map(Into::into));
        events.extend(self.sent_cursor.clone());
        let tools = self.tablet_tools.values();
        events.extend(tools.filter_map(|tool| tool.sent_cursor.clone()));
        // Also that there is none: the client may have missed that it went away.
        let (window_id, field) = match &self.sent_text_field {
            Some((window_id, field)) => (*window_id, Some(field.clone())),
            None => (self.focused_window_id, None),
        };
        events.push(CompositorEvent::TextField { window_id, field });
        let selections = [&self.sent_clipboard, &self.sent_primary];
        let current = |event: &&CompositorEvent| self.is_current_selection(event);
        events.extend(selections.into_iter().flatten().filter(current).cloned());
        // Also of those that do not: the client may have missed that one stopped.
        let toplevels = self.ledger.announced_toplevels();
        events.extend(
            toplevels.map(|(window_id, _)| CompositorEvent::IdleInhibit {
                window_id,
                active: self.idle_inhibitors.holds(window_id),
            }),
        );
        events
    }
}
