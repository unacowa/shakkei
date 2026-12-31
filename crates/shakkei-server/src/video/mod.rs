//! The way of the pictures of a window or popup to the client: newest frame → encode → as much as
//! the network and the client take → its own QUIC stream.
//!
//! - `quality`: how good the next lossy frame may be.
//! - `pacing`: how many frames may be on their way.
//! - `link_rate`: what the network carries, measured from the frames.
//! - `send`: writing a frame to QUIC.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use shakkei_codec::smart_tile::RefreshStage;
use shakkei_proto::config::Performance;
use shakkei_proto::{write_stream_header, FrameRect, StreamHeader, VideoCodec, WindowId};
use tokio::sync::{watch, Notify};
use tracing::warn;

use crate::damage::FrameDamage;
use crate::gpu::FramePixels;
use crate::media::{EncodedFrame, WindowVideoEncoder};

pub(crate) mod link_rate;
mod pacing;
mod quality;
mod send;
#[cfg(test)]
mod sim;

use link_rate::LinkRate;
use send::{OutgoingFrame, VideoSender};

/// Safety timeout for waiting on a `FrameAck` so a stalled ack can never permanently deadlock a stream.
const FRAME_ACK_TIMEOUT: Duration = Duration::from_millis(400);

/// The settings the video of a window follows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoSettings {
    pub(crate) min_quality: u8,
    pub(crate) start_quality: u8,
    /// How long after its last change a window gets its exact pixels.
    pub(crate) full_quality_after: Duration,
    /// The most frames of a window on their way at once.
    pub(crate) max_frames_in_flight: usize,
}

impl From<&Performance> for VideoSettings {
    fn from(performance: &Performance) -> Self {
        Self {
            min_quality: performance.min_quality,
            start_quality: performance.start_quality,
            full_quality_after: Duration::from_millis(performance.full_quality_after_ms.into()),
            max_frames_in_flight: performance.max_frames_in_flight.into(),
        }
    }
}

pub(crate) struct RawVideoFrame {
    /// Monotonic session-relative capture timestamp stamped when the frame arrives from the compositor.
    pub(crate) captured_pts_ns: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) logical_width: u32,
    pub(crate) logical_height: u32,
    pub(crate) geometry: FrameRect,
    pub(crate) input_bounds: FrameRect,
    pub(crate) opaque: FrameRect,
    pub(crate) pixels: crate::gpu::FramePixels,
    /// What changed since the frame before it.
    pub(crate) damage: FrameDamage,
}

/// What joins the stages of a frame in the flight record.
fn frame_id(window_id: WindowId, pts_ns: u64) -> u64 {
    pts_ns ^ window_id.rotate_left(48)
}

pub(crate) struct WindowVideoPipeline {
    window_id: WindowId,
    link_rate: Arc<Mutex<LinkRate>>,
    latest_frame: Arc<Mutex<Option<RawVideoFrame>>>,
    notify: Arc<Notify>,
    ack_tx: watch::Sender<u64>,
    resizing: Arc<AtomicBool>,
    pub(crate) task: tokio::task::JoinHandle<()>,
}

impl Drop for WindowVideoPipeline {
    fn drop(&mut self) {
        // Nobody will report the frames of a closed window.
        self.link_rate.lock().unwrap().forget(self.window_id);
    }
}

impl WindowVideoPipeline {
    pub(crate) fn push_frame(&self, mut frame: RawVideoFrame) {
        let mut latest = self.latest_frame.lock().unwrap();
        // A frame replaced before it was encoded still counts: the next encode is relative
        // to the frame encoded before it.
        if let Some(skipped) = latest.take() {
            if (skipped.width, skipped.height) == (frame.width, frame.height) {
                let mut damage = skipped.damage;
                damage.merge(std::mem::take(&mut frame.damage));
                frame.damage = damage;
            } else {
                frame.damage = FrameDamage::Full;
            }
        }
        *latest = Some(frame);
        drop(latest);
        self.notify.notify_one();
    }

    pub(crate) fn ack_frame(&self, pts_ns: u64) {
        if shakkei_proto::flight::recording() {
            self.link_rate
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .decoded(self.window_id, pts_ns, Instant::now());
        }
        self.ack_tx.send_modify(|cur| {
            if pts_ns > *cur {
                *cur = pts_ns;
            }
        });
    }

    /// Let a frame waiting for room on the network look again.
    pub(crate) fn link_changed(&self) {
        self.ack_tx.send_modify(|_| {});
    }

    pub(crate) fn set_resizing(&self, resizing: bool) {
        let was_resizing = self.resizing.swap(resizing, Ordering::Relaxed);
        if was_resizing && !resizing {
            // Wake the idle loop so pending lossless refinement arms right after a resize drag ends.
            self.notify.notify_one();
        }
    }
}

pub(crate) fn spawn_window_video_pipeline(
    window_id: WindowId,
    settings: VideoSettings,
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    limits_rx: watch::Receiver<shakkei_proto::StreamLimits>,
    streaming_limiter: Arc<shakkei_proto::rate_limit::RateLimiter>,
    link_rate: Arc<Mutex<LinkRate>>,
    active_audio_streams: Arc<AtomicUsize>,
) -> WindowVideoPipeline {
    let latest_frame = Arc::new(Mutex::new(None));
    let notify = Arc::new(Notify::new());
    let (ack_tx, ack_rx) = watch::channel(0u64);
    let resizing = Arc::new(AtomicBool::new(false));
    let task = tokio::spawn(run_window_video_pipeline(
        window_id,
        settings,
        conn,
        selected_codec,
        session_start,
        latest_frame.clone(),
        notify.clone(),
        ack_rx,
        resizing.clone(),
        limits_rx,
        streaming_limiter,
        link_rate.clone(),
        active_audio_streams,
    ));
    WindowVideoPipeline {
        window_id,
        link_rate,
        latest_frame,
        notify,
        ack_tx,
        resizing,
        task,
    }
}

/// The window's pipeline is over: its stream or its client is gone.
pub(super) struct Ended;

/// How a picture sits in its window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Layout {
    pub(super) logical_width: u32,
    pub(super) logical_height: u32,
    pub(super) geometry: FrameRect,
    pub(super) input_bounds: FrameRect,
    pub(super) opaque: FrameRect,
}

/// What the pipeline encodes next.
#[derive(Clone, Copy, PartialEq)]
enum Work {
    /// The newest frame of the window.
    Frame,
    /// The full picture of a frame whose preview was sent.
    Detail,
    /// Better pixels for a window that stopped changing.
    Refresh,
}

/// How the wait for room on the network went.
struct Waited {
    ack_timed_out: bool,
    elapsed: Duration,
    /// Whether audio was playing when the wait began.
    audio_active: bool,
}

struct Encoded {
    layout: Layout,
    frame: EncodedFrame,
    /// Rectangles the frame's damage named; `None` for full damage or an idle refresh.
    damage_rects: Option<usize>,
    layout_changed: bool,
}

// Changes of more than a megapixel take buffers of several times the window's size, which are
// kept for the next one. After a longer break, making new ones adds a few milliseconds to it.
const LARGE_CHANGE_TILES: usize = 256;
const LARGE_BUFFERS_TTL: Duration = Duration::from_secs(60);
const STAGE1_REFRESH_DELAY: Duration = Duration::from_millis(35);

/// One window's frames on their way from the compositor to the client.
struct Pipeline {
    window_id: WindowId,
    session_start: Instant,
    settings: VideoSettings,
    latest_frame: Arc<Mutex<Option<RawVideoFrame>>>,
    resizing: Arc<AtomicBool>,
    /// `None` only while a frame is being encoded on another thread.
    encoder: Option<WindowVideoEncoder>,
    /// Pixels and size of a frame whose preview was sent and whose full picture comes next.
    pending_detail: Option<(FramePixels, u32, u32)>,
    last_pts_ns: u64,
    /// Size in pixels and layout of the last frame.
    last_dims: Option<(u32, u32, Layout)>,
    last_motion_frame_at: Instant,
    tx: VideoSender,
    /// A frame whose picture is still being encoded. Meanwhile the next frame is prepared.
    pending: Option<OutgoingFrame>,
    refining_stage: Option<RefreshStage>,
    /// After a failed encode, the next frame's damage no longer describes what the encoder has.
    damage_valid: bool,
    release_buffers_at: Option<tokio::time::Instant>,
}

impl Pipeline {
    fn is_resizing(&self) -> bool {
        self.resizing.load(Ordering::Relaxed)
    }

    fn has_new_frame(&self) -> bool {
        self.latest_frame.lock().unwrap().is_some()
    }

    /// Wait until a new frame is available in the 1-slot mailbox, or stream 2-stage progressive
    /// refinement (35ms Full-Res Q80 de-blur, 120ms lossless lock-in).
    async fn next_work(&mut self, notify: &Notify) -> Result<Work, Ended> {
        if self.pending_detail.is_some() {
            return Ok(Work::Detail);
        }
        loop {
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.has_new_frame() {
                self.refining_stage = None;
                return Ok(Work::Frame);
            }
            if let Some(out) = &mut self.pending {
                tokio::select! {
                    _ = notified => continue,
                    () = out.finish() => {}
                }
                if let Some(out) = self.pending.take() {
                    self.tx.send(out).await?;
                }
                continue;
            }
            let pending_stage = if !self.is_resizing() && self.last_dims.is_some() {
                self.encoder
                    .as_ref()
                    .and_then(|e| e.pending_refresh_stage())
            } else {
                None
            };
            if let Some(stage) = pending_stage {
                let target_delay = match stage {
                    RefreshStage::FastDct => STAGE1_REFRESH_DELAY,
                    RefreshStage::Lossless => self.settings.full_quality_after,
                };
                let wait = if self.refining_stage == Some(stage) {
                    Duration::ZERO
                } else {
                    target_delay.saturating_sub(self.last_motion_frame_at.elapsed())
                };
                if wait.is_zero() {
                    self.refining_stage = Some(stage);
                    return Ok(Work::Refresh);
                }
                tokio::select! {
                    _ = notified => {}
                    res = self.tx.ack_rx.changed() => {
                        res.map_err(|_| Ended)?;
                        self.tx.prune_acked();
                    }
                    _ = tokio::time::sleep(wait) => {
                        if !self.has_new_frame() {
                            self.refining_stage = Some(stage);
                            return Ok(Work::Refresh);
                        }
                    }
                }
            } else {
                tokio::select! {
                    _ = notified => {}
                    res = self.tx.ack_rx.changed() => {
                        res.map_err(|_| Ended)?;
                        self.tx.prune_acked();
                    }
                    () = async { tokio::time::sleep_until(self.release_buffers_at.unwrap()).await },
                        if self.release_buffers_at.is_some() =>
                    {
                        self.release_buffers().await?;
                    }
                }
            }
        }
    }

    /// Give back the buffers of a large change that was long ago.
    async fn release_buffers(&mut self) -> Result<(), Ended> {
        self.release_buffers_at = None;
        let mut enc = self.encoder.take().unwrap();
        let released = tokio::task::spawn_blocking(move || {
            enc.release_change_buffers();
            enc
        });
        let Ok(enc) = released.await else {
            warn!(
                window_id = self.window_id,
                "releasing the video encoder's buffers panicked"
            );
            return Err(Ended);
        };
        self.encoder = Some(enc);
        tokio::task::spawn_blocking(shakkei_proto::heap::trim);
        Ok(())
    }

    /// Enforce end-to-end in-flight frame cap before taking/encoding the newest frame.
    /// Any newer frames arriving while waiting overwrite `latest_frame` in place.
    async fn wait_for_room(&mut self, work: Work) -> Result<Waited, Ended> {
        self.tx.prune_acked();
        if self.tx.too_many_frames(self.is_resizing(), 1) {
            if let Some(out) = self.pending.take() {
                self.tx.send(out).await?;
            }
        }
        let mut waited = false;
        let mut ack_timed_out = false;
        let start = Instant::now();
        let audio_active = self.tx.moment().audio_active;
        while work != Work::Detail && self.tx.must_wait(self.is_resizing(), work == Work::Refresh) {
            waited = true;
            match tokio::time::timeout(FRAME_ACK_TIMEOUT, self.tx.ack_rx.changed()).await {
                Ok(Ok(())) => self.tx.prune_acked(),
                Ok(Err(_)) => return Err(Ended),
                Err(_) => {
                    ack_timed_out = true;
                    self.tx.pacer.ack_overdue();
                }
            }
        }
        Ok(Waited {
            ack_timed_out,
            elapsed: if waited {
                start.elapsed()
            } else {
                Duration::ZERO
            },
            audio_active,
        })
    }

    /// The full picture of the frame whose preview went out last.
    async fn encode_detail(&mut self) -> Result<Option<Encoded>, Ended> {
        let (Some((pixels, width, height)), Some((_, _, layout))) =
            (self.pending_detail.take(), self.last_dims)
        else {
            return Ok(None);
        };
        // One nanosecond after the move tells the client's pacer they are the same frame.
        let pts_ns = self.last_pts_ns + 1;
        self.last_pts_ns = pts_ns;
        let mut enc = self.encoder.take().unwrap();
        let q = self.tx.pacer.quality();
        let encoded_res = tokio::task::spawn_blocking(move || {
            let res = enc.encode_detail(width, height, pts_ns, &pixels, q);
            (enc, res)
        })
        .await;
        let (enc, frame_res) = match encoded_res {
            Ok(pair) => pair,
            Err(err) => {
                warn!(window_id = self.window_id, error = %err, "video scroll detail task panicked");
                return Err(Ended);
            }
        };
        self.encoder = Some(enc);
        self.damage_valid = frame_res.is_ok();
        match frame_res {
            Ok(frame) => Ok(Some(Encoded {
                layout,
                frame,
                damage_rects: None,
                layout_changed: false,
            })),
            Err(err) => {
                warn!(window_id = self.window_id, error = %format!("{err:#}"), "video scroll detail encode failed");
                Ok(None)
            }
        }
    }

    /// Better pixels for what the window shows since it stopped changing.
    async fn encode_refresh(&mut self) -> Result<Option<Encoded>, Ended> {
        // Re-check mailbox in case a new frame arrived while waiting for credit.
        if self.has_new_frame() {
            self.refining_stage = None;
            return Ok(None);
        }
        let Some((width, height, layout)) = self.last_dims else {
            self.refining_stage = None;
            return Ok(None);
        };
        let pts_ns = (self.session_start.elapsed().as_nanos() as u64)
            .max(self.last_pts_ns.saturating_add(1));
        let mut enc = self.encoder.take().unwrap();
        let encoded_res = tokio::task::spawn_blocking(move || {
            let frame = enc.encode_lossless_refresh(width, height, pts_ns);
            (enc, frame)
        })
        .await;
        let (enc, frame_opt) = match encoded_res {
            Ok(pair) => pair,
            Err(err) => {
                warn!(window_id = self.window_id, error = %err, "video lossless refresh task panicked");
                return Err(Ended);
            }
        };
        let next_stage = enc.pending_refresh_stage();
        self.encoder = Some(enc);
        if next_stage.is_none() {
            self.refining_stage = None;
        } else if next_stage != self.refining_stage {
            // Stage 1 finished; wait until `full_quality_after` before Stage 2 lossless lock-in.
            self.refining_stage = None;
        }
        let Some(frame) = frame_opt else {
            self.refining_stage = None;
            self.last_motion_frame_at = Instant::now();
            return Ok(None);
        };
        self.last_pts_ns = pts_ns;
        Ok(Some(Encoded {
            layout,
            frame,
            damage_rects: None,
            layout_changed: false,
        }))
    }

    /// The newest frame of the window, taken AFTER acquiring credit so stale intermediate
    /// frames are skipped.
    async fn encode_latest(&mut self, waited: &Waited) -> Result<Option<Encoded>, Ended> {
        let Some(raw) = self.latest_frame.lock().unwrap().take() else {
            return Ok(None);
        };
        let now = Instant::now();
        let max_quality = self.tx.max_quality();
        self.tx.pacer.rested(
            &pacing::Moment {
                now,
                audio_active: waited.audio_active,
            },
            now.saturating_duration_since(self.last_motion_frame_at),
            max_quality,
        );
        self.last_motion_frame_at = now;
        let pts_ns = raw.captured_pts_ns.max(self.last_pts_ns.saturating_add(1));
        self.last_pts_ns = pts_ns;
        let layout = Layout {
            logical_width: raw.logical_width,
            logical_height: raw.logical_height,
            geometry: raw.geometry,
            input_bounds: raw.input_bounds,
            opaque: raw.opaque,
        };
        let layout_changed = self.last_dims.is_none_or(|(_, _, last)| last != layout);
        self.last_dims = Some((raw.width, raw.height, layout));

        // Encode off the async runtime thread so control/input latency stays unaffected.
        let mut enc = self.encoder.take().unwrap();
        enc.set_resizing(self.is_resizing());
        let q = self.tx.pacer.quality();
        let damage = if self.damage_valid {
            raw.damage
        } else {
            FrameDamage::Full
        };
        let damage_rects = match &damage {
            FrameDamage::Rects(rects) => Some(rects.len()),
            _ => None,
        };
        enc.set_slow_network(self.tx.pacer.link_is_slow());
        let encoded_res = tokio::task::spawn_blocking(move || {
            let res = enc.encode_frame(raw.width, raw.height, pts_ns, &raw.pixels, &damage, q);
            let detail = (res.is_ok() && enc.detail_pending())
                .then_some((raw.pixels, raw.width, raw.height));
            (enc, res, detail)
        });
        // Its picture is being encoded at the same time, and has to go out first.
        if let Some(out) = self.pending.take() {
            self.tx.send(out).await?;
        }
        let (enc, frame_res) = match encoded_res.await {
            Ok((enc, res, detail)) => {
                self.pending_detail = detail;
                (enc, res)
            }
            Err(err) => {
                warn!(window_id = self.window_id, error = %err, "video encoder task panicked");
                return Err(Ended);
            }
        };
        self.encoder = Some(enc);
        self.damage_valid = frame_res.is_ok();
        match frame_res {
            Ok(frame) => Ok(Some(Encoded {
                layout,
                frame,
                damage_rects,
                layout_changed,
            })),
            Err(err) => {
                warn!(window_id = self.window_id, error = %format!("{err:#}"), "video frame encode failed");
                Ok(None)
            }
        }
    }

    async fn run(&mut self, notify: &Notify) -> Result<(), Ended> {
        loop {
            let work = self.next_work(notify).await?;
            let waited = self.wait_for_room(work).await?;
            let encode_start = Instant::now();
            let prev_motion_frame_at = self.last_motion_frame_at;
            let encoded = match work {
                Work::Detail => self.encode_detail().await?,
                Work::Refresh => self.encode_refresh().await?,
                Work::Frame => self.encode_latest(&waited).await?,
            };
            let Some(encoded) = encoded else {
                continue;
            };
            let frame = encoded.frame;
            let encode_elapsed = encode_start.elapsed();
            // A scroll keeps what left the window, however small it is.
            if frame.dirty_tiles >= LARGE_CHANGE_TILES || frame.had_copy_rect {
                self.release_buffers_at = Some(tokio::time::Instant::now() + LARGE_BUFFERS_TTL);
            }

            // Skip empty no-op delta frames so they never consume an in-flight credit slot, wake the
            // client decoder, or reset the client frame pacer's interval anchor.
            if work != Work::Refresh
                && !frame.is_keyframe
                && frame.dirty_tiles == 0
                && !frame.had_copy_rect
                && !encoded.layout_changed
            {
                self.last_motion_frame_at = prev_motion_frame_at;
                continue;
            }

            let out = OutgoingFrame {
                frame,
                layout: encoded.layout,
                is_refresh: work == Work::Refresh,
                is_detail: work == Work::Detail,
                damage_rects: encoded.damage_rects,
                encode_start,
                encode_elapsed,
                lost: false,
                ack_wait_elapsed: waited.elapsed,
                ack_timed_out: waited.ack_timed_out,
                enc_stats: self
                    .encoder
                    .as_ref()
                    .map(|e| e.last_frame_stats())
                    .unwrap_or_default(),
            };
            // Send it, unless its picture is still being encoded.
            if out.frame.picture.is_some() {
                self.pending = Some(out);
            } else {
                self.tx.send(out).await?;
            }
        }
    }
}

async fn run_window_video_pipeline(
    window_id: WindowId,
    settings: VideoSettings,
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    latest_frame: Arc<Mutex<Option<RawVideoFrame>>>,
    notify: Arc<Notify>,
    ack_rx: watch::Receiver<u64>,
    resizing: Arc<AtomicBool>,
    limits_rx: watch::Receiver<shakkei_proto::StreamLimits>,
    streaming_limiter: Arc<shakkei_proto::rate_limit::RateLimiter>,
    link_rate: Arc<Mutex<LinkRate>>,
    active_audio_streams: Arc<AtomicUsize>,
) {
    let mut stream = match conn.open_uni().await {
        Ok(s) => s,
        Err(err) => {
            warn!(window_id, error = %err, "failed to open video uni stream");
            return;
        }
    };
    let _ = stream.set_priority(0);
    if let Err(err) = write_stream_header(
        &mut stream,
        &StreamHeader::Video {
            window_id,
            codec: selected_codec,
        },
    )
    .await
    {
        warn!(window_id, error = %err, "failed to write video StreamHeader");
        return;
    }
    let mut pipeline = Pipeline {
        window_id,
        session_start,
        settings,
        latest_frame,
        resizing,
        encoder: Some(WindowVideoEncoder::new(selected_codec)),
        pending_detail: None,
        last_pts_ns: 0,
        last_dims: None,
        last_motion_frame_at: Instant::now(),
        tx: VideoSender::new(
            window_id,
            session_start,
            &settings,
            conn,
            stream,
            ack_rx,
            limits_rx,
            streaming_limiter,
            link_rate,
            active_audio_streams,
        ),
        pending: None,
        refining_stage: None,
        damage_valid: true,
        release_buffers_at: None,
    };
    // Dropping the stream finishes it.
    let _ = pipeline.run(&notify).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::damage::DamageRect;

    #[tokio::test]
    async fn a_frame_has_the_damage_of_those_skipped_before_it() {
        let rect = |x: i32| DamageRect::new((x, 0).into(), (4, 4).into());
        let part = |x: i32| FrameDamage::Rects(vec![rect(x)]);
        let damage_after = |frames: Vec<(u32, FrameDamage)>| {
            let pipeline = WindowVideoPipeline {
                window_id: 1,
                link_rate: Arc::default(),
                latest_frame: Arc::default(),
                notify: Arc::default(),
                ack_tx: watch::channel(0).0,
                resizing: Arc::default(),
                task: tokio::spawn(async {}),
            };
            for (width, damage) in frames {
                pipeline.push_frame(RawVideoFrame {
                    captured_pts_ns: 0,
                    width,
                    height: 50,
                    logical_width: width,
                    logical_height: 50,
                    geometry: FrameRect::full(width, 50),
                    input_bounds: FrameRect::full(width, 50),
                    opaque: FrameRect::NONE,
                    pixels: FramePixels::Cpu(Arc::default()),
                    damage,
                });
            }
            let newest = pipeline.latest_frame.lock().unwrap().take();
            newest.map(|frame| frame.damage)
        };
        let all = FrameDamage::Rects(vec![rect(0), rect(10), rect(20)]);
        let small = vec![(100, part(0)), (100, part(10)), (100, part(20))];
        assert_eq!(damage_after(small), Some(all));
        let after_whole = vec![(100, FrameDamage::Full), (100, part(0))];
        assert_eq!(damage_after(after_whole), Some(FrameDamage::Full));
        let resized = vec![(90, part(0)), (100, part(0))];
        assert_eq!(damage_after(resized), Some(FrameDamage::Full));
    }
}
