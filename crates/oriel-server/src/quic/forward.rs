//! Tells the client the compositor's events, and remembers what it was told.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use oriel_proto::rate_limit::RateLimiter;
use oriel_proto::xfer::XferOwner;
use oriel_proto::{write_control_message, ControlMessage, StreamLimits, VideoCodec, WindowId};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, warn};

use crate::compositor::{CompositorCommand, CompositorEvent};
use crate::video::link_rate::LinkRate;
use crate::video::{
    spawn_window_video_pipeline, RawVideoFrame, VideoSettings, WindowVideoPipeline,
};

use super::messages::message_of;
use super::offers::spawn_clipboard_worker;
use super::popups::{PopupPictures, PopupShape};

/// Forwards compositor events to one display client and tracks what that client has been
/// told, so a snapshot can retract windows it missed the end of.
pub(super) struct EventForwarder {
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    video_settings: VideoSettings,
    video_pipelines: HashMap<WindowId, WindowVideoPipeline>,
    popups: PopupPictures,
    /// Windows and popups announced to the client and not closed since.
    announced_windows: HashSet<WindowId>,
    /// The session's clipboard offer and primary selection the client was last told, so
    /// that a snapshot does not tell them again: the client may have a newer one since.
    told_clipboard: Option<u64>,
    told_primary: Option<u64>,
    /// The client has been sent a snapshot.
    synced: bool,
    /// Clipboard changes, applied in order by [`spawn_clipboard_worker`].
    clipboard_tx: mpsc::UnboundedSender<CompositorEvent>,
    limits_rx: watch::Receiver<StreamLimits>,
    streaming_limiter: Arc<RateLimiter>,
    link_rate: Arc<Mutex<LinkRate>>,
    active_audio_streams: Arc<AtomicUsize>,
}

impl EventForwarder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        conn: quinn::Connection,
        selected_codec: VideoCodec,
        video_settings: VideoSettings,
        xfer_owner: Arc<XferOwner>,
        out_tx: mpsc::UnboundedSender<ControlMessage>,
        limits_rx: watch::Receiver<StreamLimits>,
        streaming_limiter: Arc<RateLimiter>,
        active_audio_streams: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            conn,
            clipboard_tx: spawn_clipboard_worker(xfer_owner, out_tx),
            selected_codec,
            session_start: Instant::now(),
            video_settings,
            video_pipelines: HashMap::new(),
            popups: PopupPictures::new(selected_codec, video_settings.full_quality_after),
            announced_windows: HashSet::new(),
            told_clipboard: None,
            told_primary: None,
            synced: false,
            limits_rx,
            streaming_limiter,
            link_rate: Arc::default(),
            active_audio_streams,
        }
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
        self.forget_picture(window_id);
        let (reply, picture) = oneshot::channel();
        // Without an answer, the next frame of the window starts over all the same.
        let _ = cmd_tx.send(CompositorCommand::Picture { window_id, reply });
        if let Ok(Some(picture)) = picture.await {
            self.forward(send, picture).await?;
        }
        Ok(())
    }

    /// The popup whose pending progressive refresh is due next, and how long until it is.
    pub(super) fn next_popup_refresh(&self) -> Option<(WindowId, Duration)> {
        self.popups.next_refresh()
    }

    pub(super) async fn send_popup_refresh(
        &mut self,
        send: &mut quinn::SendStream,
        window_id: WindowId,
    ) -> Result<()> {
        match self.popups.refresh(window_id) {
            Some(message) => write_control_message(send, &message).await,
            None => Ok(()),
        }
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
        late: bool,
    ) {
        debug!(window_id, pts_ns, first_ns, last_ns, late, "frame arrived");
        self.link_rate
            .lock()
            .unwrap()
            .arrived(window_id, pts_ns, first_ns, last_ns, late);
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
        for window_id in stale_windows(&self.announced_windows, &snapshot) {
            self.forward(send, CompositorEvent::WindowClosed { window_id })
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
        Ok(())
    }

    pub(super) async fn forward(
        &mut self,
        send: &mut quinn::SendStream,
        ev: CompositorEvent,
    ) -> Result<()> {
        let message = match ev {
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
                let frame = RawVideoFrame {
                    captured_pts_ns: self.session_start.elapsed().as_nanos() as u64,
                    width,
                    height,
                    logical_width,
                    logical_height,
                    geometry,
                    input_bounds,
                    opaque,
                    pixels,
                    damage,
                };
                self.pipeline(window_id).push_frame(frame);
                None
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
                let shape = PopupShape {
                    width,
                    height,
                    logical_width,
                    logical_height,
                    geometry,
                    input_bounds,
                    opaque,
                };
                let known = self.announced_windows.contains(&window_id);
                known.then(|| self.popups.show(window_id, shape, &bgra))
            }
            CompositorEvent::ClipboardOffer { offer_id, .. }
                if self.told_clipboard.replace(offer_id) == Some(offer_id) =>
            {
                None
            }
            ev @ (CompositorEvent::ClipboardOffer { .. } | CompositorEvent::DragOffer { .. }) => {
                let _ = self.clipboard_tx.send(ev);
                None
            }
            CompositorEvent::PrimarySelectionText { serial, .. }
                if self.told_primary.replace(serial) == Some(serial) =>
            {
                None
            }
            ev => self.note(ev).and_then(message_of),
        };
        match message {
            Some(message) => write_control_message(send, &message).await,
            None => Ok(()),
        }
    }

    /// Keep up which windows and popups the client has. Gives the event to tell it, which for
    /// a popup it has is where that is now, and for one it has no place for, none.
    fn note(&mut self, ev: CompositorEvent) -> Option<CompositorEvent> {
        match ev {
            CompositorEvent::WindowCreated { window_id, .. } => {
                self.announced_windows.insert(window_id);
            }
            CompositorEvent::PopupCreated {
                window_id,
                parent_id,
                x,
                y,
                width,
                height,
            } => {
                if !self.announced_windows.contains(&parent_id) {
                    return None;
                }
                if !self.announced_windows.insert(window_id) {
                    return Some(CompositorEvent::PopupRepositioned {
                        window_id,
                        x,
                        y,
                        width,
                        height,
                    });
                }
            }
            CompositorEvent::PopupRepositioned { window_id, .. } => {
                if !self.announced_windows.contains(&window_id) {
                    return None;
                }
            }
            CompositorEvent::WindowClosed { window_id } => {
                self.forget_picture(window_id);
                if !self.announced_windows.remove(&window_id) {
                    return None;
                }
            }
            _ => {}
        }
        Some(ev)
    }

    /// What sends the picture of `window_id`, started if need be.
    fn pipeline(&mut self, window_id: WindowId) -> &WindowVideoPipeline {
        if self
            .video_pipelines
            .get(&window_id)
            .is_some_and(|p| p.task.is_finished())
        {
            warn!(window_id, "respawning finished video pipeline");
            self.video_pipelines.remove(&window_id);
        }
        self.video_pipelines.entry(window_id).or_insert_with(|| {
            spawn_window_video_pipeline(
                window_id,
                self.video_settings,
                self.conn.clone(),
                self.selected_codec,
                self.session_start,
                self.limits_rx.clone(),
                Arc::clone(&self.streaming_limiter),
                Arc::clone(&self.link_rate),
                Arc::clone(&self.active_audio_streams),
            )
        })
    }

    /// Forget what was sent of the picture of `window_id`.
    fn forget_picture(&mut self, window_id: WindowId) {
        if let Some(pipeline) = self.video_pipelines.remove(&window_id) {
            pipeline.task.abort();
        }
        self.popups.forget(window_id);
    }

    pub(super) fn shutdown(self) {
        for pipeline in self.video_pipelines.into_values() {
            pipeline.task.abort();
        }
    }
}
/// The windows and popups in `announced`, which a client was told of, that `snapshot` no
/// longer names.
fn stale_windows(announced: &HashSet<WindowId>, snapshot: &[CompositorEvent]) -> Vec<WindowId> {
    let named: HashSet<WindowId> = snapshot
        .iter()
        .filter_map(|ev| match ev {
            CompositorEvent::WindowCreated { window_id, .. }
            | CompositorEvent::PopupCreated { window_id, .. } => Some(*window_id),
            _ => None,
        })
        .collect();
    let mut stale: Vec<WindowId> = announced.difference(&named).copied().collect();
    stale.sort_unstable();
    stale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_windows_are_what_the_client_shows_but_the_snapshot_lacks() {
        let window = |window_id| CompositorEvent::WindowCreated {
            window_id,
            title: String::new(),
            app_id: String::new(),
            width: 1,
            height: 1,
        };
        let popup = CompositorEvent::PopupCreated {
            window_id: 3,
            parent_id: 1,
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
        // Window 5 is new since the client last heard: not stale, just announced.
        let snapshot = [window(1), popup, window(5)];
        assert_eq!(
            stale_windows(&HashSet::from([1, 2, 3, 4]), &snapshot),
            [2, 4]
        );
    }
}
