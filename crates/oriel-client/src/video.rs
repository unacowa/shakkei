//! The way of a picture through the client: receive → decode → pace → newest per window, from
//! where the UI thread takes it. Knows nothing of Wayland.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use oriel_codec::smart_tile::packet_codec;
use oriel_proto::{
    config, read_video_frame_timed, ControlMessage, FrameRect, VideoCodec, VideoFrameHeader,
    WindowId,
};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, Notify};
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::media::{DecodedFrame, WindowVideoDecoder};
use crate::stats;
use crate::window::UiSender;

/// `(x, y, width, height)` in pixels of the picture.
pub(crate) type DamageRect = (i32, i32, i32, i32);

/// More changed rectangles than this are handled as the one around them all.
pub(crate) const MAX_DAMAGE_RECTS: usize = 32;

/// How a picture sits in its window, in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FrameShape {
    pub(crate) logical_width: u32,
    pub(crate) logical_height: u32,
    /// The window rectangle, without the shadow the app draws around it.
    pub(crate) geometry: FrameRect,
    pub(crate) input_bounds: FrameRect,
    pub(crate) opaque: FrameRect,
}

impl From<&VideoFrameHeader> for FrameShape {
    fn from(hdr: &VideoFrameHeader) -> Self {
        Self {
            logical_width: hdr.logical_width,
            logical_height: hdr.logical_height,
            geometry: hdr.geometry,
            input_bounds: hdr.input_bounds,
            opaque: hdr.opaque,
        }
    }
}

/// A decoded picture of a window or popup.
pub(crate) struct Frame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) shape: FrameShape,
    pub(crate) bgra: Arc<Vec<u8>>,
    /// What changed since the frame before. Empty: anything.
    pub(crate) damage: Vec<DamageRect>,
}

impl Frame {
    fn new(decoded: DecodedFrame, shape: FrameShape) -> Self {
        Self {
            width: decoded.width,
            height: decoded.height,
            shape,
            bgra: decoded.bgra,
            damage: decoded.damage,
        }
    }

    /// What a window shows before its app has drawn anything.
    pub(crate) fn blank(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            shape: FrameShape {
                logical_width: width,
                logical_height: height,
                geometry: FrameRect::full(width, height),
                input_bounds: FrameRect::full(width, height),
                opaque: FrameRect::NONE,
            },
            bgra: Arc::new(vec![0; (width * height * 4) as usize]),
            damage: Vec::new(),
        }
    }

    /// Take the place of `older`, the frame before, which is not shown: what changed in it has
    /// to be drawn with this one.
    fn replace(&mut self, older: &Self) {
        if (self.width, self.height) != (older.width, older.height)
            || self.damage.is_empty()
            || older.damage.is_empty()
        {
            self.damage.clear();
            return;
        }
        self.damage.extend_from_slice(&older.damage);
        if self.damage.len() > MAX_DAMAGE_RECTS {
            self.damage = vec![bounding_box(&self.damage)];
        }
    }
}

/// The rectangle around all of `rects`.
pub(crate) fn bounding_box(rects: &[DamageRect]) -> DamageRect {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (i32::MAX, i32::MAX, 0, 0);
    for &(x, y, width, height) in rects {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x.saturating_add(width));
        max_y = max_y.max(y.saturating_add(height));
    }
    (min_x, min_y, (max_x - min_x).max(1), (max_y - min_y).max(1))
}

#[derive(Default)]
struct Newest {
    frames: HashMap<WindowId, Frame>,
    /// Windows and popups that are gone. Ids are not used twice.
    closed: HashSet<WindowId>,
}

/// The newest frame of each window and popup that the UI thread has not taken yet. The first one
/// can come before the message that opens the window, and the last one after it was closed.
#[derive(Clone, Default)]
pub(crate) struct Mailbox(Arc<Mutex<Newest>>);

impl Mailbox {
    fn newest(&self) -> MutexGuard<'_, Newest> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `false` if there was a frame already, so that the UI thread knows it has one to take, or
    /// if the window is closed.
    pub(crate) fn put(&self, window_id: WindowId, mut frame: Frame) -> bool {
        let mut newest = self.newest();
        if newest.closed.contains(&window_id) {
            return false;
        }
        let older = newest.frames.remove(&window_id);
        if let Some(older) = &older {
            frame.replace(older);
        }
        newest.frames.insert(window_id, frame);
        if older.is_some() {
            stats::dropped(window_id);
        }
        older.is_none()
    }

    pub(crate) fn take(&self, window_id: WindowId) -> Option<Frame> {
        self.newest().frames.remove(&window_id)
    }

    /// Keep no more frames of `window_id`.
    pub(crate) fn close(&self, window_id: WindowId) {
        let mut newest = self.newest();
        newest.frames.remove(&window_id);
        newest.closed.insert(window_id);
    }

    /// The frames are those of another server from here on, which counts its windows anew.
    pub(crate) fn forget_closed(&self) {
        self.newest().closed.clear();
    }

    pub(crate) fn clear(&self) {
        self.newest().frames.clear();
    }
}

/// Asks the server for the whole picture of a window again after a frame that could not be
/// decoded, like a video call asks for a keyframe. What is wrong with every frame does not
/// get better by asking, so a window only gets so many requests in a while.
#[derive(Default)]
struct ResendRequests {
    sent: HashMap<WindowId, Vec<Instant>>,
}

impl ResendRequests {
    const MOST: usize = 5;
    const WITHIN: Duration = Duration::from_secs(60);

    /// Whether to ask now. If not, the window is as good as it gets until later frames.
    fn allow(&mut self, window_id: WindowId, now: Instant) -> bool {
        self.sent.retain(|_, sent| {
            sent.retain(|at| now.saturating_duration_since(*at) < Self::WITHIN);
            !sent.is_empty()
        });
        let sent = self.sent.entry(window_id).or_default();
        let allowed = sent.len() < Self::MOST;
        if allowed {
            sent.push(now);
        }
        allowed
    }
}

/// Where the pictures of a connection go, and the answers to them.
#[derive(Clone)]
pub(crate) struct Viewer {
    ui_tx: UiSender,
    server_tx: mpsc::UnboundedSender<ControlMessage>,
    resend_requests: Arc<Mutex<ResendRequests>>,
}

impl Viewer {
    pub(crate) fn new(ui_tx: UiSender, server_tx: mpsc::UnboundedSender<ControlMessage>) -> Self {
        Self {
            ui_tx,
            server_tx,
            resend_requests: Arc::default(),
        }
    }

    /// Ask the server for a window or popup again, if that may still help.
    fn request_resend(&self, window_id: WindowId) -> bool {
        let allowed = self
            .resend_requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .allow(window_id, Instant::now());
        allowed
            && self
                .server_tx
                .send(ControlMessage::ResendWindow { window_id })
                .is_ok()
    }
}

/// Lightweight capture-timestamp pacer that smooths encode/decode jitter on active video
/// streams without adding latency to interactive frames or stalling `FrameAck`.
#[derive(Default)]
struct VideoFramePacer {
    start: Option<Instant>,
    /// How long after its timestamp, on an arbitrary scale, each recent frame of the stream was
    /// ready.
    delays_ns: VecDeque<i64>,
    last_pts_ns: Option<u64>,
}

impl VideoFramePacer {
    fn pace_delay(&mut self, pts_ns: u64, is_keyframe: bool, now: Instant) -> Duration {
        const MIN_STREAM_DT_NS: u64 = 8_000_000; // 8 ms (<= 125 fps)
        const MAX_STREAM_DT_NS: u64 = 55_000_000; // 55 ms (>= ~18 fps)
        let max_wait = Duration::from_millis(config::get().client.max_smoothing_ms.into());
        /// Frames that set the pace. The delay most of them keep is enough: following the
        /// slowest one would hold back all the others.
        const RECENT: usize = 30;

        // The server sends the full picture one nanosecond after its preview: show it at once, and
        // keep pacing the next frame against the preview.
        if !is_keyframe && self.last_pts_ns.is_some_and(|prev| pts_ns == prev + 1) {
            return Duration::ZERO;
        }
        let start = *self.start.get_or_insert(now);
        let delay_ns = now.saturating_duration_since(start).as_nanos() as i64 - pts_ns as i64;
        let streaming = self.last_pts_ns.replace(pts_ns).is_some_and(|prev| {
            (MIN_STREAM_DT_NS..=MAX_STREAM_DT_NS).contains(&pts_ns.saturating_sub(prev))
        });
        if is_keyframe || !streaming {
            self.delays_ns.clear();
        }
        if self.delays_ns.len() == RECENT {
            self.delays_ns.pop_front();
        }
        self.delays_ns.push_back(delay_ns);
        let mut sorted: Vec<i64> = self.delays_ns.iter().copied().collect();
        sorted.sort_unstable();
        let target_ns = sorted[sorted.len() * 3 / 4];
        Duration::from_nanos((target_ns - delay_ns).max(0) as u64).min(max_wait)
    }
}

/// A task that ends with its owner, also when that is itself aborted.
struct OwnedTask(JoinHandle<()>);

impl Drop for OwnedTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Hands the frames of one window to the UI, each at its time, from a task of its own: waiting
/// never delays receiving and decoding the next frame.
struct Presenter {
    window_id: WindowId,
    waiting: Arc<(Mutex<VecDeque<(Instant, Frame)>>, Notify)>,
    _task: OwnedTask,
}

impl Presenter {
    /// Keep at most 2 frames queued so total live refs (UI + queue) fit the decoder's
    /// 3-slot `display_bgra_ring` without triggering heap reallocation churn.
    const MAX_QUEUED: usize = 2;

    fn new(window_id: WindowId, ui_tx: UiSender) -> Self {
        let waiting = Arc::new((
            Mutex::new(VecDeque::<(Instant, Frame)>::new()),
            Notify::new(),
        ));
        let shared = Arc::clone(&waiting);
        let task = tokio::spawn(async move {
            let (queue, added) = &*shared;
            loop {
                let next_at = {
                    let mut queue = queue.lock().unwrap();
                    let next_at = queue.front().map(|(at, _)| *at);
                    if next_at.is_some_and(|at| at <= Instant::now()) {
                        let (_, frame) = queue.pop_front().unwrap();
                        drop(queue);
                        ui_tx.push_frame(window_id, frame);
                        continue;
                    }
                    next_at
                };
                match next_at {
                    Some(at) => {
                        let wait = at.saturating_duration_since(Instant::now());
                        tokio::select! {
                            () = tokio::time::sleep(wait) => {}
                            () = added.notified() => {}
                        }
                    }
                    None => added.notified().await,
                }
            }
        });
        Self {
            window_id,
            waiting,
            _task: OwnedTask(task),
        }
    }

    fn present_at(&self, at: Instant, mut frame: Frame) {
        let (queue, added) = &*self.waiting;
        {
            let mut queue = queue.lock().unwrap();
            if queue.len() >= Self::MAX_QUEUED {
                if let Some((_, overdue)) = queue.pop_front() {
                    stats::dropped(self.window_id);
                    let next = queue.front_mut().map_or(&mut frame, |(_, next)| next);
                    next.replace(&overdue);
                }
            }
            queue.push_back((at, frame));
        }
        added.notify_one();
    }
}

/// What the arrival times of frames are counted from.
static RECEIVE_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Frames the receiver holds for the decoder before it stops reading: more than a server has
/// on their way to a window at once (`performance.max_frames_in_flight`).
const READ_AHEAD: usize = 16;

/// Receive a window's frames in a task of its own, also while the decoder is behind, so that
/// arrival times are the network's own. WebRTC likewise takes them where packets come in, ahead
/// of its jitter buffer and decoder.
fn spawn_receiver(
    mut stream: quinn::RecvStream,
    window_id: WindowId,
    server_tx: mpsc::UnboundedSender<ControlMessage>,
) -> (mpsc::Receiver<(VideoFrameHeader, Vec<u8>)>, OwnedTask) {
    let (received_tx, received_rx) = mpsc::channel(READ_AHEAD);
    let epoch = *RECEIVE_EPOCH;
    let task = tokio::spawn(async move {
        // Whether handing over the frame before had to wait for the decoder.
        let mut late = false;
        loop {
            match read_video_frame_timed(&mut stream).await {
                Ok(Some((hdr, payload, first))) => {
                    let ns = |t: Instant| t.saturating_duration_since(epoch).as_nanos() as u64;
                    let _ = server_tx.send(ControlMessage::FrameArrived {
                        window_id,
                        pts_ns: hdr.pts_ns,
                        first_ns: ns(first),
                        last_ns: ns(Instant::now()),
                        late,
                    });
                    late = match received_tx.try_send((hdr, payload)) {
                        Ok(()) => false,
                        Err(TrySendError::Full(frame)) => {
                            if received_tx.send(frame).await.is_err() {
                                break;
                            }
                            true
                        }
                        Err(TrySendError::Closed(_)) => break,
                    };
                }
                Ok(None) => break,
                Err(err) => {
                    warn!(window_id, error = %err, "video stream read error");
                    break;
                }
            }
        }
    });
    (received_rx, OwnedTask(task))
}

/// Show a window's video from `stream` until it ends or has to start over on a new one.
pub(crate) async fn show_window_stream(
    stream: quinn::RecvStream,
    window_id: WindowId,
    codec: VideoCodec,
    conn: quinn::Connection,
    viewer: Viewer,
) {
    // Like the server's encoder, keep the buffers of a large change for a while only.
    const LARGE_CHANGE_TILES: usize = 256;
    const SPARE_FRAMES_TTL: Duration = Duration::from_secs(60);

    let presenter = Presenter::new(window_id, viewer.ui_tx.clone());
    let mut decoder = Some(WindowVideoDecoder::new(codec));
    let mut pacer = VideoFramePacer::default();
    let (mut received_rx, _receiver) = spawn_receiver(stream, window_id, viewer.server_tx.clone());
    let mut release_frames_at: Option<tokio::time::Instant> = None;
    loop {
        let received = match release_frames_at {
            Some(at) => tokio::time::timeout_at(at, received_rx.recv()).await,
            None => Ok(received_rx.recv().await),
        };
        let Ok(received) = received else {
            release_frames_at = None;
            if let Some(dec) = &mut decoder {
                dec.release_spare_frames();
            }
            tokio::task::spawn_blocking(oriel_proto::heap::trim);
            continue;
        };
        let Some((hdr, payload)) = received else {
            break;
        };
        if stats::visible() {
            let codec = match codec {
                VideoCodec::SmartTile => packet_codec(hdr.width, hdr.height, &payload),
                _ => "LZ4",
            };
            stats::received(window_id, &hdr, codec, conn.stats().path.rtt);
        }
        let mut dec = decoder.take().unwrap();
        let received = Instant::now();
        let payload_len = payload.len();
        let decode_res = tokio::task::spawn_blocking(move || {
            let res = dec.decode(hdr.width, hdr.height, hdr.is_keyframe, &payload);
            (dec, res)
        })
        .await;
        debug!(
            window_id,
            pts_ns = hdr.pts_ns,
            bytes = payload_len,
            decode_us = received.elapsed().as_micros() as u64,
            "decoded video frame"
        );
        let (dec, decoded) = match decode_res {
            Ok(pair) => pair,
            Err(err) => {
                warn!(window_id, error = %err, "video decoder task panicked");
                viewer.request_resend(window_id);
                break;
            }
        };
        decoder = Some(dec);
        match decoded {
            Ok(decoded) => {
                if decoded.damage.is_empty() || decoded.damage.len() >= LARGE_CHANGE_TILES {
                    release_frames_at = Some(tokio::time::Instant::now() + SPARE_FRAMES_TTL);
                }
                stats::decoded(window_id, hdr.stats.follow_up, received.elapsed());
                // Before the pacing, which must never stall the server's in-flight pipeline.
                let _ = viewer.server_tx.send(ControlMessage::FrameAck {
                    window_id,
                    pts_ns: hdr.pts_ns,
                });
                let now = Instant::now();
                let wait = pacer.pace_delay(hdr.pts_ns, hdr.is_keyframe, now);
                presenter.present_at(now + wait, Frame::new(decoded, FrameShape::from(&hdr)));
            }
            Err(err) => {
                // The later frames build on this one. The window starts over on a new
                // stream, and until then shows the last good frame.
                let asked = viewer.request_resend(window_id);
                warn!(window_id, error = %err, asked, "video decode error");
                if asked {
                    break;
                }
            }
        }
    }
}

/// The pictures of popups, which come over the control stream and are shown at once.
pub(crate) struct Popups {
    viewer: Viewer,
    codec: VideoCodec,
    decoders: HashMap<WindowId, WindowVideoDecoder>,
    /// Those that wait for a new keyframe after a frame that could not be decoded.
    lost: HashSet<WindowId>,
}

impl Popups {
    pub(crate) fn new(viewer: Viewer, codec: VideoCodec) -> Self {
        Self {
            viewer,
            codec,
            decoders: HashMap::new(),
            lost: HashSet::new(),
        }
    }

    pub(crate) fn show(
        &mut self,
        window_id: WindowId,
        (width, height): (u32, u32),
        shape: FrameShape,
        is_keyframe: bool,
        payload: &[u8],
    ) {
        if self.lost.contains(&window_id) {
            if !is_keyframe {
                return;
            }
            self.lost.remove(&window_id);
        }
        let codec = self.codec;
        let decoder = self
            .decoders
            .entry(window_id)
            .or_insert_with(|| WindowVideoDecoder::new(codec));
        match decoder.decode(width, height, is_keyframe, payload) {
            Ok(decoded) => {
                let frame = Frame::new(decoded, shape);
                self.viewer.ui_tx.push_frame(window_id, frame);
            }
            Err(err) => {
                let asked = self.viewer.request_resend(window_id);
                warn!(window_id, error = %err, asked, "popup decode error");
                if asked {
                    self.decoders.remove(&window_id);
                    self.lost.insert(window_id);
                }
            }
        }
    }

    pub(crate) fn closed(&mut self, window_id: WindowId) {
        self.decoders.remove(&window_id);
        self.lost.remove(&window_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(size: u32, first_byte: u8, damage: &[DamageRect]) -> Frame {
        Frame {
            width: size,
            height: size,
            shape: FrameShape {
                logical_width: size / 2,
                logical_height: size / 2,
                geometry: FrameRect::full(size / 2, size / 2),
                input_bounds: FrameRect::full(size / 2, size / 2),
                opaque: FrameRect::NONE,
            },
            bgra: Arc::new(vec![first_byte; (size * size * 4) as usize]),
            damage: damage.to_vec(),
        }
    }

    /// The damage of a frame changed in `newer` after one changed in `older` was not shown.
    fn replaced(older: &[DamageRect], newer: &[DamageRect]) -> Vec<DamageRect> {
        let mut newer = frame(100, 0, newer);
        newer.replace(&frame(100, 0, older));
        newer.damage
    }

    #[test]
    fn a_frame_not_shown_leaves_its_changes_to_the_next() {
        assert_eq!(
            replaced(&[(0, 0, 2, 2)], &[(4, 4, 2, 2)]),
            [(4, 4, 2, 2), (0, 0, 2, 2)]
        );
        // A change of anything stays one of anything.
        assert!(replaced(&[], &[(4, 4, 2, 2)]).is_empty());
        assert!(replaced(&[(0, 0, 2, 2)], &[]).is_empty());
        let mut larger = frame(8, 0, &[(0, 0, 8, 8)]);
        larger.replace(&frame(4, 0, &[(0, 0, 2, 2)]));
        assert!(larger.damage.is_empty(), "another size is another picture");
    }

    #[test]
    fn many_changes_become_the_rectangle_around_them() {
        let row = |y: i32, n: i32| -> Vec<DamageRect> { (0..n).map(|x| (x, y, 1, 1)).collect() };
        assert_eq!(replaced(&row(1, 16), &row(9, 16)).len(), MAX_DAMAGE_RECTS);
        assert_eq!(replaced(&row(1, 16), &row(9, 17)), [(0, 1, 17, 9)]);
        assert_eq!(bounding_box(&[(5, 6, 0, 0)]), (5, 6, 1, 1));
    }

    #[test]
    fn the_mailbox_keeps_the_newest_frame() {
        let mailbox = Mailbox::default();
        assert!(mailbox.put(7, frame(4, 1, &[(0, 0, 2, 2)])));
        assert!(!mailbox.put(7, frame(4, 2, &[(2, 2, 2, 2)])));
        assert!(!mailbox.put(7, frame(8, 3, &[(0, 0, 8, 8)])));
        let latest = mailbox.take(7).unwrap();
        assert_eq!((latest.width, latest.bgra[0]), (8, 3));
        assert!(latest.damage.is_empty());
        assert!(mailbox.take(7).is_none());
        // Taking it makes the next one news again.
        assert!(mailbox.put(7, frame(2, 9, &[(0, 0, 2, 2)])));
        assert_eq!(mailbox.take(7).unwrap().damage, [(0, 0, 2, 2)]);
    }

    #[test]
    fn the_mailbox_keeps_nothing_of_a_closed_window() {
        let mailbox = Mailbox::default();
        assert!(mailbox.put(7, frame(4, 1, &[])));
        mailbox.close(7);
        assert!(mailbox.take(7).is_none());
        assert!(!mailbox.put(7, frame(4, 2, &[])), "it came late");
        assert!(mailbox.take(7).is_none());
        assert!(mailbox.put(8, frame(4, 3, &[])));
        mailbox.forget_closed();
        assert!(mailbox.put(7, frame(4, 4, &[])));
    }

    #[test]
    fn a_window_is_asked_for_again_only_so_often() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut requests = ResendRequests::default();
        let allowed = (0..20).filter(|&s| requests.allow(1, at(s))).count();
        assert_eq!(allowed, ResendRequests::MOST);
        assert!(requests.allow(2, at(20)), "windows count on their own");
        assert!(!requests.allow(1, at(59)));
        assert!(requests.allow(1, at(60)), "the first request is long ago");
        assert!(!requests.allow(1, at(60)));
        assert!(requests.allow(2, at(500)));
        assert_eq!(requests.sent.len(), 1, "old windows are forgotten");
    }

    #[test]
    fn video_frame_pacer_smooths_jitter_and_resets_on_idle_or_late_frames() {
        let mut pacer = VideoFramePacer::default();
        let t0 = Instant::now();
        // First frame anchors immediately.
        assert_eq!(pacer.pace_delay(0, false, t0), Duration::ZERO);
        // Second 30fps frame arrives 10ms early -> waits ~23ms? Wait: 33ms - 10ms = 23ms.
        assert_eq!(
            pacer.pace_delay(33_000_000, false, t0 + Duration::from_millis(10)),
            Duration::from_millis(23)
        );
        // Third 30fps frame arrives 15ms late (>16ms after 66ms? no, at 85ms) -> 0ms and resets anchor.
        assert_eq!(
            pacer.pace_delay(66_000_000, false, t0 + Duration::from_millis(85)),
            Duration::ZERO
        );
        // Fourth frame after idle gap (>55ms) resets immediately with zero latency.
        assert_eq!(
            pacer.pace_delay(300_000_000, false, t0 + Duration::from_millis(320)),
            Duration::ZERO
        );
    }

    #[test]
    fn video_frame_pacer_does_not_wait_for_ever_after_one_slow_frame() {
        let mut pacer = VideoFramePacer::default();
        let t0 = Instant::now();
        // The first frame of a scroll takes 14 ms longer than the ones after it.
        let mut waits = Vec::new();
        for i in 0..20u64 {
            let ready = i * 16_667_000 + if i == 0 { 14_000_000 } else { 0 };
            let at = t0 + Duration::from_nanos(ready);
            waits.push(pacer.pace_delay(i * 16_667_000, false, at));
        }
        assert_eq!(waits[1], Duration::from_millis(14));
        assert!(waits[4..].iter().all(|w| w.is_zero()), "{waits:?}");
    }

    #[tokio::test]
    async fn a_presenter_ends_with_its_stream() {
        let (ui_tx, _ui_rx) = crate::window::create_ui_channel();
        let presenter = Presenter::new(7, ui_tx);
        let waiting = Arc::downgrade(&presenter.waiting);
        // Lets the task start and wait for a frame.
        tokio::task::yield_now().await;
        drop(presenter);
        tokio::time::timeout(Duration::from_secs(5), async {
            while waiting.upgrade().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the task still waits for frames");
    }
}
