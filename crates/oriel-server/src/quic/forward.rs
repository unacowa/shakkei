//! Tells the client the compositor's events, and remembers what it was told.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use oriel_proto::xfer::XferOwner;
use oriel_proto::{
    config, write_control_message, ControlMessage, FrameRect, LaunchState, VideoCodec, WindowId,
};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, warn};

use crate::compositor::{CompositorCommand, CompositorEvent};
use crate::media::WindowVideoEncoder;
use crate::video::link_rate::LinkRate;
use crate::video::{spawn_window_video_pipeline, RawVideoFrame, WindowVideoPipeline};

use super::offers::spawn_clipboard_worker;

struct PopupEncoderState {
    encoder: WindowVideoEncoder,
    width: u32,
    height: u32,
    logical_width: u32,
    logical_height: u32,
    geometry: FrameRect,
    input_bounds: FrameRect,
    opaque: FrameRect,
    last_update: Instant,
    last_refresh_sent: Option<Instant>,
}

/// How long after its last change a window or popup gets its exact pixels.
fn full_quality_after() -> Duration {
    Duration::from_millis(config::get().performance.full_quality_after_ms.into())
}

const POPUP_STAGE1_REFRESH_DELAY: Duration = Duration::from_millis(35);

const POPUP_REFRESH_CHUNK_PACING: Duration = Duration::from_millis(4);

/// Forwards compositor events to one display client and tracks what that client has been
/// told, so a snapshot can retract windows and programs it missed the end of.
pub(super) struct EventForwarder {
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    video_pipelines: HashMap<WindowId, WindowVideoPipeline>,
    popup_encoders: HashMap<WindowId, PopupEncoderState>,
    /// Windows and popups announced to the client and not closed since.
    announced_windows: HashSet<WindowId>,
    /// Popup `window_id -> parent_id` mapping so popups of detached windows stay suppressed.
    popup_parents: HashMap<WindowId, WindowId>,
    /// Server-wide set of detached GUI toplevel windows (persists across reconnects).
    detached_windows: Arc<std::sync::Mutex<HashSet<WindowId>>>,
    /// When `true`, all existing toplevels in the initial snapshot are marked detached.
    detach_initial_snapshot: bool,
    /// Programs (launched apps, window entries) the client shows as live, by launch id.
    live_programs: HashMap<u64, String>,
    /// The session's clipboard offer and primary selection the client was last told, so
    /// that a snapshot does not tell them again: the client may have a newer one since.
    told_clipboard: Option<u64>,
    told_primary: Option<u64>,
    /// The client has been sent a snapshot.
    synced: bool,
    /// Clipboard changes, applied in order by [`spawn_clipboard_worker`].
    clipboard_tx: mpsc::UnboundedSender<CompositorEvent>,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
    link_rate: Arc<Mutex<LinkRate>>,
    active_audio_streams: Arc<AtomicUsize>,
}

impl EventForwarder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        conn: quinn::Connection,
        selected_codec: VideoCodec,
        xfer_owner: Arc<XferOwner>,
        out_tx: mpsc::UnboundedSender<ControlMessage>,
        detached_windows: Arc<std::sync::Mutex<HashSet<WindowId>>>,
        detach_initial_snapshot: bool,
        limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
        streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
        active_audio_streams: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            conn,
            clipboard_tx: spawn_clipboard_worker(xfer_owner, out_tx),
            selected_codec,
            session_start: Instant::now(),
            video_pipelines: HashMap::new(),
            popup_encoders: HashMap::new(),
            announced_windows: HashSet::new(),
            popup_parents: HashMap::new(),
            detached_windows,
            detach_initial_snapshot,
            live_programs: HashMap::new(),
            told_clipboard: None,
            told_primary: None,
            synced: false,
            limits_rx,
            streaming_limiter,
            link_rate: Arc::default(),
            active_audio_streams,
        }
    }

    fn is_detached(&self, window_id: WindowId) -> bool {
        self.detached_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&window_id)
    }

    /// Detach a remote GUI window from this display client: abort its video pipeline,
    /// close the local window (and any child popups), and keep it alive on the server.
    pub(super) async fn detach_window(
        &mut self,
        send: &mut quinn::SendStream,
        window_id: WindowId,
    ) -> Result<()> {
        self.detached_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(window_id);
        if let Some(pipeline) = self.video_pipelines.remove(&window_id) {
            pipeline.task.abort();
        }
        self.close_child_popups(send, window_id).await?;
        if self.announced_windows.remove(&window_id) {
            write_control_message(send, &ControlMessage::WindowClosed { window_id }).await?;
        }
        write_control_message(
            send,
            &ControlMessage::WindowDetached {
                window_id,
                detached: true,
            },
        )
        .await
    }

    async fn close_child_popups(
        &mut self,
        send: &mut quinn::SendStream,
        root_parent_id: WindowId,
    ) -> Result<()> {
        let mut parents = vec![root_parent_id];
        while let Some(parent_id) = parents.pop() {
            let child_popups: Vec<WindowId> = self
                .popup_parents
                .iter()
                .filter_map(|(&pid, &parent)| (parent == parent_id).then_some(pid))
                .collect();
            for popup_id in child_popups {
                self.popup_parents.remove(&popup_id);
                self.popup_encoders.remove(&popup_id);
                if self.announced_windows.remove(&popup_id) {
                    write_control_message(
                        send,
                        &ControlMessage::WindowClosed {
                            window_id: popup_id,
                        },
                    )
                    .await?;
                }
                parents.push(popup_id);
            }
        }
        Ok(())
    }

    /// Reattach a previously detached remote GUI window and replay its current state and
    /// latest frame from the compositor.
    pub(super) async fn attach_window(
        &mut self,
        send: &mut quinn::SendStream,
        cmd_tx: &calloop::channel::Sender<CompositorCommand>,
        window_id: WindowId,
    ) -> Result<()> {
        self.detached_windows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&window_id);
        write_control_message(
            send,
            &ControlMessage::WindowDetached {
                window_id,
                detached: false,
            },
        )
        .await?;
        let (reply_tx, reply_rx) = oneshot::channel();
        if cmd_tx
            .send(CompositorCommand::SnapshotWindow {
                window_id,
                reply: reply_tx,
            })
            .is_err()
        {
            return Ok(());
        }
        if let Ok(events) = reply_rx.await {
            for ev in events {
                self.forward(send, ev).await?;
            }
        }
        Ok(())
    }

    /// Start the picture of a window or popup over, with a new encoder and stream: the client
    /// could not decode a frame, and the later ones build on it.
    pub(super) async fn resend_window(
        &mut self,
        send: &mut quinn::SendStream,
        cmd_tx: &calloop::channel::Sender<CompositorCommand>,
        window_id: WindowId,
    ) -> Result<()> {
        if !self.announced_windows.contains(&window_id) {
            return Ok(());
        }
        warn!(
            window_id,
            "the client could not decode a frame; starting over"
        );
        if let Some(pipeline) = self.video_pipelines.remove(&window_id) {
            pipeline.task.abort();
        }
        self.popup_encoders.remove(&window_id);
        let (reply, snapshot) = oneshot::channel();
        // Without an answer, the next frame of the window starts over all the same.
        let _ = cmd_tx.send(CompositorCommand::SnapshotWindow { window_id, reply });
        for ev in snapshot.await.unwrap_or_default() {
            if let CompositorEvent::FrameCommitted { window_id: id, .. }
            | CompositorEvent::PopupFrame { window_id: id, .. } = ev
            {
                if id == window_id {
                    self.forward(send, ev).await?;
                }
            }
        }
        Ok(())
    }

    /// The popup whose pending progressive refresh is due next, and how long until it is.
    pub(super) fn next_popup_refresh(&self) -> Option<(WindowId, Duration)> {
        self.popup_encoders
            .iter()
            .filter_map(|(&wid, st)| {
                let stage = st.encoder.pending_refresh_stage()?;
                let target_delay = match stage {
                    oriel_codec::smart_tile::RefreshStage::FastDct => POPUP_STAGE1_REFRESH_DELAY,
                    oriel_codec::smart_tile::RefreshStage::Lossless => full_quality_after(),
                };
                let stage_wait = target_delay.saturating_sub(st.last_update.elapsed());
                let pace_wait = st.last_refresh_sent.map_or(Duration::ZERO, |t| {
                    POPUP_REFRESH_CHUNK_PACING.saturating_sub(t.elapsed())
                });
                Some((wid, stage_wait.max(pace_wait)))
            })
            .min_by_key(|&(_, wait)| wait)
    }

    pub(super) async fn send_popup_lossless_refresh(
        &mut self,
        send: &mut quinn::SendStream,
        wid: WindowId,
    ) -> Result<()> {
        let pts_ns = self.session_start.elapsed().as_nanos() as u64;
        let Some(st) = self.popup_encoders.get_mut(&wid) else {
            return Ok(());
        };
        let Some(frame) = st
            .encoder
            .encode_lossless_refresh(st.width, st.height, pts_ns)
        else {
            st.last_refresh_sent = Some(Instant::now());
            return Ok(());
        };
        st.last_refresh_sent = Some(Instant::now());
        write_control_message(
            send,
            &ControlMessage::PopupFrame {
                window_id: wid,
                width: frame.width,
                height: frame.height,
                logical_width: st.logical_width,
                logical_height: st.logical_height,
                geometry: st.geometry,
                input_bounds: st.input_bounds,
                opaque: st.opaque,
                is_keyframe: frame.is_keyframe,
                bgra: frame.data,
            },
        )
        .await
    }

    pub(super) fn ack_frame(&self, window_id: WindowId, pts_ns: u64) {
        if let Some(pipeline) = self.video_pipelines.get(&window_id) {
            pipeline.ack_frame(pts_ns);
        }
    }

    pub(super) fn frame_arrived(
        &self,
        window_id: WindowId,
        pts_ns: u64,
        first_ns: u64,
        last_ns: u64,
    ) {
        debug!(window_id, pts_ns, first_ns, last_ns, "frame arrived");
        self.link_rate
            .lock()
            .unwrap()
            .arrived(window_id, pts_ns, first_ns, last_ns);
        for pipeline in self.video_pipelines.values() {
            pipeline.link_changed();
        }
    }

    pub(super) fn set_window_resizing(&self, window_id: WindowId, resizing: bool) {
        if let Some(pipeline) = self.video_pipelines.get(&window_id) {
            pipeline.set_resizing(resizing);
        }
    }

    /// Bring the client in line with `snapshot`: retract what it shows that no longer
    /// exists, then replay the snapshot (re-announcing what already exists is idempotent).
    pub(super) async fn apply_snapshot(
        &mut self,
        send: &mut quinn::SendStream,
        snapshot: Vec<CompositorEvent>,
    ) -> Result<()> {
        let live_toplevels: HashSet<WindowId> = snapshot
            .iter()
            .filter_map(|ev| match ev {
                CompositorEvent::WindowCreated { window_id, .. } => Some(*window_id),
                _ => None,
            })
            .collect();
        let mut detached_now: Vec<WindowId> = {
            let mut detached = self
                .detached_windows
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            detached.retain(|id| live_toplevels.contains(id));
            if self.detach_initial_snapshot {
                detached.extend(live_toplevels.iter().copied());
                self.detach_initial_snapshot = false;
            }
            detached.iter().copied().collect()
        };
        detached_now.sort_unstable();

        let (stale_windows, stale_programs) =
            stale_entries(&self.announced_windows, &self.live_programs, &snapshot);
        for window_id in stale_windows {
            self.forward(send, CompositorEvent::WindowClosed { window_id })
                .await?;
        }
        for (launch_id, name) in stale_programs {
            // The real exit code is unknown; clients only use it to drop the entry.
            self.forward(
                send,
                CompositorEvent::AppState {
                    launch_id,
                    name,
                    state: LaunchState::Exited(0),
                },
            )
            .await?;
        }
        for ev in snapshot {
            if let (false, CompositorEvent::PrimarySelectionText { serial, .. }) =
                (self.synced, &ev)
            {
                // A client that just connected has a selection of its own, and nothing
                // says the session's is the newer one.
                self.told_primary = Some(*serial);
            }
            self.forward(send, ev).await?;
        }
        self.synced = true;
        for window_id in detached_now {
            write_control_message(
                send,
                &ControlMessage::WindowDetached {
                    window_id,
                    detached: true,
                },
            )
            .await?;
        }
        Ok(())
    }

    pub(super) async fn forward(
        &mut self,
        send: &mut quinn::SendStream,
        ev: CompositorEvent,
    ) -> Result<()> {
        match ev {
            CompositorEvent::WindowCreated {
                window_id,
                title,
                app_id,
                width,
                height,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                self.announced_windows.insert(window_id);
                write_control_message(
                    send,
                    &ControlMessage::WindowCreated {
                        window_id,
                        title,
                        app_id,
                        width,
                        height,
                    },
                )
                .await?;
            }
            CompositorEvent::PopupCreated {
                window_id,
                parent_id,
                x,
                y,
                width,
                height,
            } => {
                if self.is_detached(parent_id) || !self.announced_windows.contains(&parent_id) {
                    return Ok(());
                }
                self.popup_parents.insert(window_id, parent_id);
                // From a snapshot, a popup the client has is only put where it is now.
                let message = if self.announced_windows.insert(window_id) {
                    ControlMessage::PopupCreated {
                        window_id,
                        parent_id,
                        x,
                        y,
                        width,
                        height,
                    }
                } else {
                    ControlMessage::PopupRepositioned {
                        window_id,
                        x,
                        y,
                        width,
                        height,
                    }
                };
                write_control_message(send, &message).await?;
            }
            CompositorEvent::PopupRepositioned {
                window_id,
                x,
                y,
                width,
                height,
            } => {
                if !self.announced_windows.contains(&window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::PopupRepositioned {
                        window_id,
                        x,
                        y,
                        width,
                        height,
                    },
                )
                .await?;
            }
            CompositorEvent::PopupFrame {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                geometry,
                input_bounds,
                opaque,
                bgra,
            } => {
                if !self.announced_windows.contains(&window_id) {
                    return Ok(());
                }
                let selected_codec = self.selected_codec;
                let st =
                    self.popup_encoders
                        .entry(window_id)
                        .or_insert_with(|| PopupEncoderState {
                            encoder: WindowVideoEncoder::new(selected_codec),
                            width,
                            height,
                            logical_width,
                            logical_height,
                            geometry,
                            input_bounds,
                            opaque,
                            last_update: Instant::now(),
                            last_refresh_sent: None,
                        });
                st.width = width;
                st.height = height;
                st.logical_width = logical_width;
                st.logical_height = logical_height;
                st.geometry = geometry;
                st.input_bounds = input_bounds;
                st.opaque = opaque;
                st.last_update = Instant::now();
                st.last_refresh_sent = None;
                let pts_ns = self.session_start.elapsed().as_nanos() as u64;
                let frame = st.encoder.encode_bgra(width, height, pts_ns, &bgra, 80);
                write_control_message(
                    send,
                    &ControlMessage::PopupFrame {
                        window_id,
                        width: frame.width,
                        height: frame.height,
                        logical_width,
                        logical_height,
                        geometry,
                        input_bounds,
                        opaque,
                        is_keyframe: frame.is_keyframe,
                        bgra: frame.data,
                    },
                )
                .await?;
            }
            CompositorEvent::StartMove { window_id } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::StartMove { window_id }).await?;
            }
            CompositorEvent::StartResize { window_id, edge } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::StartResize { window_id, edge })
                    .await?;
            }
            CompositorEvent::SetMaximized {
                window_id,
                maximized,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::SetMaximized {
                        window_id,
                        maximized,
                    },
                )
                .await?;
            }
            CompositorEvent::ActivateWindow {
                window_id,
                activation_token,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::ActivateWindow {
                        window_id,
                        activation_token,
                    },
                )
                .await?;
            }
            CompositorEvent::SetMinimized { window_id } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::SetMinimized { window_id }).await?;
            }
            CompositorEvent::SetFullscreen {
                window_id,
                fullscreen,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::SetFullscreen {
                        window_id,
                        fullscreen,
                    },
                )
                .await?;
            }
            CompositorEvent::AppWindow {
                launch_id,
                window_id,
            } => {
                write_control_message(
                    send,
                    &ControlMessage::AppWindow {
                        launch_id,
                        window_id,
                    },
                )
                .await?;
            }
            CompositorEvent::WindowParent {
                window_id,
                parent_id,
                modal,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::WindowParent {
                        window_id,
                        parent_id,
                        modal,
                    },
                )
                .await?;
            }
            CompositorEvent::ShowWindowMenu { window_id, x, y } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::ShowWindowMenu { window_id, x, y })
                    .await?;
            }
            CompositorEvent::TextField { window_id, field } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(send, &ControlMessage::TextField { window_id, field })
                    .await?;
            }
            CompositorEvent::SetDecorationMode {
                window_id,
                server_side,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::SetDecorationMode {
                        window_id,
                        server_side,
                    },
                )
                .await?;
            }
            CompositorEvent::WindowConfigured {
                window_id,
                width,
                height,
                scale_factor,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::WindowConfigured {
                        window_id,
                        width,
                        height,
                        scale_factor,
                        maximized: false,
                        fullscreen: false,
                        activated: true,
                        tiled: false,
                        resizing: false,
                    },
                )
                .await?;
            }
            CompositorEvent::WindowClosed { window_id } => {
                self.detached_windows
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&window_id);
                self.popup_parents.remove(&window_id);
                if let Some(pipeline) = self.video_pipelines.remove(&window_id) {
                    pipeline.task.abort();
                }
                self.popup_encoders.remove(&window_id);
                if self.announced_windows.remove(&window_id) {
                    write_control_message(send, &ControlMessage::WindowClosed { window_id })
                        .await?;
                }
                self.close_child_popups(send, window_id).await?;
            }
            CompositorEvent::CursorUpdate {
                window_id,
                visible,
                shape_name,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::CursorUpdate {
                        window_id,
                        visible,
                        shape_name,
                    },
                )
                .await?;
            }
            CompositorEvent::CursorBitmap {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                write_control_message(
                    send,
                    &ControlMessage::CursorBitmap {
                        window_id,
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    },
                )
                .await?;
            }
            CompositorEvent::TabletToolCursorUpdate {
                tool_id,
                visible,
                shape_name,
            } => {
                write_control_message(
                    send,
                    &ControlMessage::TabletToolCursorUpdate {
                        tool_id,
                        visible,
                        shape_name,
                    },
                )
                .await?;
            }
            CompositorEvent::TabletToolCursorBitmap {
                tool_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                write_control_message(
                    send,
                    &ControlMessage::TabletToolCursorBitmap {
                        tool_id,
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    },
                )
                .await?;
            }
            CompositorEvent::ClipboardOffer { offer_id, .. }
                if self.told_clipboard.replace(offer_id) == Some(offer_id) => {}
            ev @ (CompositorEvent::ClipboardOffer { .. } | CompositorEvent::DragOffer { .. }) => {
                let _ = self.clipboard_tx.send(ev);
            }
            CompositorEvent::DragFinished { offer_id } => {
                write_control_message(send, &ControlMessage::DragFinished { offer_id }).await?;
            }
            CompositorEvent::PrimarySelectionText { serial, text } => {
                if self.told_primary.replace(serial) != Some(serial) {
                    write_control_message(send, &ControlMessage::PrimarySelectionText { text })
                        .await?;
                }
            }
            CompositorEvent::AppState {
                launch_id,
                name,
                state,
            } => {
                if matches!(state, LaunchState::Exited(_)) {
                    self.live_programs.remove(&launch_id);
                } else {
                    self.live_programs.insert(launch_id, name.clone());
                }
                write_control_message(
                    send,
                    &ControlMessage::AppState {
                        launch_id,
                        name,
                        state,
                    },
                )
                .await?;
            }
            CompositorEvent::FrameCommitted {
                window_id,
                width,
                height,
                logical_width,
                logical_height,
                geometry,
                input_bounds,
                opaque,
                pixels,
                damage,
            } => {
                if self.is_detached(window_id) {
                    return Ok(());
                }
                let (conn, selected_codec, session_start) =
                    (&self.conn, self.selected_codec, self.session_start);
                if self
                    .video_pipelines
                    .get(&window_id)
                    .is_some_and(|p| p.task.is_finished())
                {
                    warn!(window_id, "respawning finished video pipeline");
                    self.video_pipelines.remove(&window_id);
                }
                let pipeline = self.video_pipelines.entry(window_id).or_insert_with(|| {
                    spawn_window_video_pipeline(
                        window_id,
                        conn.clone(),
                        selected_codec,
                        session_start,
                        self.limits_rx.clone(),
                        Arc::clone(&self.streaming_limiter),
                        Arc::clone(&self.link_rate),
                        Arc::clone(&self.active_audio_streams),
                    )
                });
                pipeline.push_frame(RawVideoFrame {
                    captured_pts_ns: session_start.elapsed().as_nanos() as u64,
                    width,
                    height,
                    logical_width,
                    logical_height,
                    geometry,
                    input_bounds,
                    opaque,
                    pixels,
                    damage,
                });
            }
            CompositorEvent::IdleInhibit { window_id, active } => {
                let state = oriel_proto::desktop::IdleInhibit::Window { window_id, active };
                write_control_message(send, &ControlMessage::IdleInhibit(state)).await?;
            }
            CompositorEvent::SnapshotTaken { .. } => {}
        }
        Ok(())
    }

    pub(super) fn shutdown(&mut self) {
        for (_, pipeline) in self.video_pipelines.drain() {
            pipeline.task.abort();
        }
        self.popup_encoders.clear();
        self.popup_parents.clear();
    }
}

/// What a client tracking `announced_windows` and `live_programs` shows that `snapshot`
/// no longer contains: windows/popups to close and programs to mark exited.
fn stale_entries(
    announced_windows: &HashSet<WindowId>,
    live_programs: &HashMap<u64, String>,
    snapshot: &[CompositorEvent],
) -> (Vec<WindowId>, Vec<(u64, String)>) {
    let mut windows = HashSet::new();
    let mut programs = HashSet::new();
    for ev in snapshot {
        match ev {
            CompositorEvent::WindowCreated { window_id, .. }
            | CompositorEvent::PopupCreated { window_id, .. } => {
                windows.insert(*window_id);
            }
            CompositorEvent::AppState {
                launch_id, state, ..
            } if !matches!(state, LaunchState::Exited(_)) => {
                programs.insert(*launch_id);
            }
            _ => {}
        }
    }
    let mut stale_windows: Vec<WindowId> = announced_windows
        .iter()
        .filter(|id| !windows.contains(*id))
        .copied()
        .collect();
    stale_windows.sort_unstable();
    let mut stale_programs: Vec<(u64, String)> = live_programs
        .iter()
        .filter(|(id, _)| !programs.contains(*id))
        .map(|(id, name)| (*id, name.clone()))
        .collect();
    stale_programs.sort_unstable();
    (stale_windows, stale_programs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app_state(launch_id: u64, state: LaunchState) -> CompositorEvent {
        CompositorEvent::AppState {
            launch_id,
            name: format!("app {launch_id}"),
            state,
        }
    }

    #[test]
    fn stale_entries_are_what_the_client_shows_but_the_snapshot_lacks() {
        let announced = HashSet::from([1, 2, 3, 4]);
        let live = HashMap::from([
            (10, "app 10".to_string()),
            (11, "app 11".to_string()),
            (12, "app 12".to_string()),
        ]);
        let snapshot = vec![
            CompositorEvent::WindowCreated {
                window_id: 1,
                title: String::new(),
                app_id: String::new(),
                width: 1,
                height: 1,
            },
            CompositorEvent::PopupCreated {
                window_id: 3,
                parent_id: 1,
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            // New since the client last heard: not stale, just announced by the replay.
            CompositorEvent::WindowCreated {
                window_id: 5,
                title: String::new(),
                app_id: String::new(),
                width: 1,
                height: 1,
            },
            app_state(10, LaunchState::Running),
            app_state(12, LaunchState::Exited(0)),
        ];

        let (windows, programs) = stale_entries(&announced, &live, &snapshot);
        assert_eq!(windows, vec![2, 4]);
        assert_eq!(
            programs,
            vec![(11, "app 11".to_string()), (12, "app 12".to_string())]
        );
    }
}
