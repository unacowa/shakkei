//! The way of a window's pictures to the client: newest frame → encode → as much as the network
//! and the client take → the window's QUIC stream.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use oriel_proto::config;
use oriel_proto::{
    write_stream_header, FrameRect, StreamHeader, VideoCodec, VideoFrameHeader, WindowId,
    MAX_VIDEO_FRAME_BYTES,
};
use tokio::sync::{watch, Notify};
use tracing::warn;

use crate::damage::FrameDamage;
use crate::media::WindowVideoEncoder;

pub(crate) mod link_rate;

use link_rate::LinkRate;

fn full_quality_after() -> Duration {
    Duration::from_millis(config::get().performance.full_quality_after_ms.into())
}

/// Maximum number of unacknowledged video frames allowed in flight per window.
/// Allows 60 FPS encode/send/decode overlap on heavy panning or rotating frames while keeping
/// latency bounded.
const MAX_IN_FLIGHT_FRAMES: usize = 3;

/// The same on a network with a long round trip.
fn max_frames_per_round_trip() -> usize {
    config::get().performance.max_frames_in_flight.into()
}

/// Safety timeout for waiting on a `FrameAck` so a stalled ack can never permanently deadlock a stream.
const FRAME_ACK_TIMEOUT: Duration = Duration::from_millis(400);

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
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
    link_rate: Arc<Mutex<LinkRate>>,
    active_audio_streams: Arc<AtomicUsize>,
) -> WindowVideoPipeline {
    let latest_frame = Arc::new(Mutex::new(None));
    let notify = Arc::new(Notify::new());
    let (ack_tx, ack_rx) = watch::channel(0u64);
    let resizing = Arc::new(AtomicBool::new(false));
    let task = tokio::spawn(run_window_video_pipeline(
        window_id,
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

fn prune_acked_pts(in_flight_pts: &mut VecDeque<u64>, acked_pts: u64) {
    while in_flight_pts.front().is_some_and(|&pts| pts <= acked_pts) {
        in_flight_pts.pop_front();
    }
}

/// Frames of this window that reached the client, which has not finished decoding them.
fn arrived_undecoded(in_flight_pts: &VecDeque<u64>, link: &LinkRate, window_id: WindowId) -> usize {
    in_flight_pts
        .iter()
        .filter(|&&pts| !link.on_its_way(window_id, pts))
        .count()
}

fn min_video_quality() -> u8 {
    config::get().performance.min_quality
}

fn initial_video_quality() -> u8 {
    config::get().performance.start_quality
}

const CONGESTION_COOLDOWN: Duration = Duration::from_millis(500);
const CEILING_PROBE_STREAK: u32 = 15;
const CEILING_PROBE_STREAK_AUDIO: u32 = 45;

#[derive(Debug, Clone, Copy)]
struct VideoQualityState {
    quality: u8,
    quality_ceiling: u8,
    clean_lossy_streak: u32,
    backpressure_streak: u8,
    /// Exponential probe backoff (`0..=2` -> 45/90/180 frames) while audio is active so
    /// video stays at a stable rate instead of repeatedly probing into packet loss.
    audio_probe_backoff: u8,
}

impl VideoQualityState {
    fn new(max_quality: u8) -> Self {
        let max_q = max_quality.clamp(min_video_quality(), 95);
        Self {
            quality: initial_video_quality().min(max_q),
            quality_ceiling: max_q,
            clean_lossy_streak: 0,
            backpressure_streak: 0,
            audio_probe_backoff: 0,
        }
    }

    fn apply_max_quality(&mut self, max_quality: u8) {
        let max_q = max_quality.clamp(min_video_quality(), 95);
        self.quality_ceiling = self.quality_ceiling.min(max_q);
        self.quality = self.quality.min(max_q);
    }
}

#[derive(Debug, Clone, Copy)]
struct VideoQualityInput {
    max_quality: u8,
    used_lossy: bool,
    ack_timed_out: bool,
    send_elapsed: Duration,
    net_queue_delay: Duration,
    delta_lost: u64,
    delta_ce: u64,
    congestion_cooled: bool,
    audio_active: bool,
    /// How many times the frame would have fitted the network's rate, once that is known.
    fits: Option<f64>,
}

/// Link-agnostic adaptive DCT quality controller driven by QUIC transport signals
/// (`net_queue_delay`, packet loss, ECN/congestion events, and send-stream backpressure)
/// rather than post-decode `FrameAck` latency, so decode-bound frames on loopback,
/// 1 Gbps Ethernet, or Wi-Fi 6 pace frame rate via `MAX_IN_FLIGHT_FRAMES` instead of
/// dropping resolution. Tightens queueing thresholds and slows ceiling probing while
/// audio playback is active so video bursts never starve 20ms Opus audio on weak Wi-Fi.
/// Returns `true` when a congestion cut occurred.
fn step_video_quality(state: &mut VideoQualityState, input: VideoQualityInput) -> bool {
    let max_q = input.max_quality.clamp(min_video_quality(), 95);
    state.apply_max_quality(max_q);
    if let Some(fits) = input.fits {
        // The rate says what the next frame can be. It needs no guessing from delays, which a
        // mobile link varies without being full.
        if input.ack_timed_out || input.delta_lost >= 3 {
            state.quality = state.quality.saturating_sub(14).max(min_video_quality());
            return true;
        }
        if input.used_lossy {
            /// Quality that doubles the size of a frame: six steps of the H.264 quantizer.
            const DOUBLE: f64 = 18.0;
            /// Grow slowly: the next frame may change more than this one.
            const MOST_UP: f64 = 4.0;
            let step = (fits.max(1e-3).log2() * DOUBLE).min(MOST_UP);
            let quality = (f64::from(state.quality) + step).round();
            state.quality = quality.clamp(min_video_quality().into(), max_q.into()) as u8;
        }
        return false;
    }
    let (mild_send, med_send, hard_send) = if input.audio_active {
        (
            Duration::from_millis(15),
            Duration::from_millis(25),
            Duration::from_millis(50),
        )
    } else {
        (
            Duration::from_millis(20),
            Duration::from_millis(30),
            Duration::from_millis(60),
        )
    };
    let (mild_q, med_q, hard_q, clean_q) = if input.audio_active {
        (
            Duration::from_millis(10),
            Duration::from_millis(20),
            Duration::from_millis(40),
            Duration::from_millis(8),
        )
    } else {
        (
            Duration::from_millis(15),
            Duration::from_millis(30),
            Duration::from_millis(65),
            Duration::from_millis(12),
        )
    };
    let send_stalled = input.send_elapsed > mild_send;
    if input.net_queue_delay > mild_q || send_stalled {
        state.backpressure_streak = state.backpressure_streak.saturating_add(1);
    } else {
        state.backpressure_streak = 0;
    }

    if input.ack_timed_out
        || input.send_elapsed > hard_send
        || input.net_queue_delay > hard_q
        || input.delta_lost >= 3
    {
        state.quality_ceiling = state.quality.saturating_sub(6).max(min_video_quality());
        state.quality = state.quality.saturating_sub(14).max(min_video_quality());
        state.clean_lossy_streak = 0;
        state.backpressure_streak = 0;
        if input.audio_active {
            state.audio_probe_backoff = state.audio_probe_backoff.saturating_add(1).min(2);
        }
        return true;
    }
    if input.send_elapsed > med_send
        || input.net_queue_delay > med_q
        || input.delta_lost > 0
        || input.delta_ce > 0
    {
        state.quality_ceiling = state.quality.saturating_sub(3).max(min_video_quality());
        state.quality = state.quality.saturating_sub(8).max(min_video_quality());
        state.clean_lossy_streak = 0;
        state.backpressure_streak = 0;
        if input.audio_active {
            state.audio_probe_backoff = state.audio_probe_backoff.saturating_add(1).min(2);
        }
        return true;
    }
    if input.used_lossy && state.backpressure_streak >= 3 {
        state.quality_ceiling = state.quality.saturating_sub(2).max(min_video_quality());
        state.quality = state.quality.saturating_sub(4).max(min_video_quality());
        state.clean_lossy_streak = 0;
        state.backpressure_streak = 0;
        return true;
    }
    let probe_streak = if input.audio_active {
        CEILING_PROBE_STREAK_AUDIO << state.audio_probe_backoff
    } else {
        CEILING_PROBE_STREAK
    };
    if input.used_lossy
        && input.delta_lost == 0
        && input.delta_ce == 0
        && !send_stalled
        && input.net_queue_delay <= clean_q
        && input.congestion_cooled
    {
        state.clean_lossy_streak = state.clean_lossy_streak.saturating_add(1);
        if state.quality < state.quality_ceiling {
            if state.clean_lossy_streak.is_multiple_of(2) {
                state.quality = (state.quality + 2).min(state.quality_ceiling);
            }
        } else if state.clean_lossy_streak >= probe_streak {
            // Probe above the last congestion point so video recovers out of Half-Res
            // cleanly when bandwidth headroom returns.
            state.clean_lossy_streak = 0;
            state.quality_ceiling = (state.quality_ceiling + 2).min(max_q);
            state.quality = (state.quality + 2).min(state.quality_ceiling);
            state.audio_probe_backoff = state.audio_probe_backoff.saturating_sub(1);
        }
    }
    false
}

/// An encoded frame on its way to the client.
struct OutgoingFrame {
    frame: crate::media::EncodedFrame,
    logical_width: u32,
    logical_height: u32,
    geometry: FrameRect,
    input_bounds: FrameRect,
    opaque: FrameRect,
    is_refresh: bool,
    is_detail: bool,
    /// Rectangles the frame's damage named; `None` for full damage or an idle refresh.
    damage_rects: Option<usize>,
    encode_start: Instant,
    encode_elapsed: Duration,
    /// Its picture could not be encoded.
    lost: bool,
    ack_wait_elapsed: Duration,
    ack_timed_out: bool,
    enc_stats: oriel_codec::smart_tile::EncodeFrameStats,
}

impl OutgoingFrame {
    /// Wait for the picture still being encoded, if any. Cancel-safe.
    async fn finish(&mut self) {
        let Some(picture) = &mut self.frame.picture else {
            return;
        };
        let done = picture.wait().await;
        self.frame.picture = None;
        match done {
            Some((data, at)) => {
                self.frame.data = data;
                self.encode_elapsed = at.saturating_duration_since(self.encode_start);
            }
            None => self.lost = true,
        }
    }
}

/// Recent round-trip times and losses, to tell a full queue from the uneven delays and stray losses
/// of a mobile link.
#[derive(Default)]
struct LinkHistory {
    rtts: VecDeque<(Instant, Duration)>,
    /// Packets sent and lost so far.
    packets: VecDeque<(Instant, u64, u64)>,
}

impl LinkHistory {
    fn record(&mut self, now: Instant, rtt: Duration, sent: u64, lost: u64) {
        const RTT_WINDOW: Duration = Duration::from_millis(200);
        const LOSS_WINDOW: Duration = Duration::from_secs(1);
        self.rtts.push_back((now, rtt));
        while self.rtts.len() > 1 && now.duration_since(self.rtts[0].0) > RTT_WINDOW {
            self.rtts.pop_front();
        }
        self.packets.push_back((now, sent, lost));
        while self.packets.len() > 2 && now.duration_since(self.packets[1].0) > LOSS_WINDOW {
            self.packets.pop_front();
        }
    }

    /// The delay a queue adds: how far even the shortest of the recent round trips stays above the
    /// shortest one the path has shown (as in Copa). Jitter alone comes back down in between.
    fn queue_delay(&self, latest: Duration, min_rtt: Duration) -> Duration {
        let standing = self.rtts.iter().map(|r| r.1).fold(latest, Duration::min);
        standing.saturating_sub(min_rtt)
    }

    /// Whether enough packets are lost to blame congestion (2 %, as in WebRTC).
    fn loses_packets(&self) -> bool {
        let (Some(first), Some(last)) = (self.packets.front(), self.packets.back()) else {
            return false;
        };
        (last.2.saturating_sub(first.2)) * 50 > last.1.saturating_sub(first.1)
    }
}

/// Frames that fill a round trip at 60 fps, `spare` more, and never fewer than `least`.
fn frames_per_round_trip(min_rtt: Duration, spare: usize, least: usize) -> usize {
    let frames = min_rtt.as_micros().div_ceil(16_667) as usize;
    (frames + spare).clamp(least, max_frames_per_round_trip())
}

/// The sending half of a window's video pipeline, and what it knows about the network.
struct VideoSender {
    window_id: WindowId,
    session_start: Instant,
    conn: quinn::Connection,
    stream: quinn::SendStream,
    ack_rx: watch::Receiver<u64>,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
    link_rate: Arc<Mutex<LinkRate>>,
    active_audio_streams: Arc<AtomicUsize>,
    in_flight_pts: VecDeque<u64>,
    qstate: VideoQualityState,
    last_congestion: Option<Instant>,
    prev_lost_packets: u64,
    prev_congestion_events: u64,
    net_min_rtt: Duration,
    min_rtt_sample_at: Instant,
    link: LinkHistory,
}

impl VideoSender {
    fn prune_acked(&mut self) {
        prune_acked_pts(&mut self.in_flight_pts, *self.ack_rx.borrow_and_update());
    }

    fn recently_congested(&self) -> bool {
        let hold = if self.active_audio_streams.load(Ordering::Relaxed) > 0 {
            Duration::from_secs(4)
        } else {
            Duration::from_secs(2)
        };
        self.last_congestion.is_some_and(|t| t.elapsed() < hold)
    }

    /// Whether the next frame must wait for earlier ones to arrive.
    fn must_wait(&self, resizing: bool, refinement: bool) -> bool {
        self.too_many_frames(resizing, 0)
            || !self
                .link_rate
                .lock()
                .unwrap()
                .has_room(self.net_min_rtt, refinement)
    }

    /// Whether as many frames are underway as may be, or will be with `more`.
    fn too_many_frames(&self, resizing: bool, more: usize) -> bool {
        if resizing || !self.sends_by_bytes() {
            return self.in_flight_pts.len() + more >= self.max_in_flight_frames(resizing);
        }
        // What is in the network is limited by its bytes (see `has_room`). Counting those frames
        // too would leave a link unused whose reports take longer than its shortest round trip,
        // as on mobile networks. The client must still keep up with decoding what arrived.
        let undecoded = {
            let link = self.link_rate.lock().unwrap();
            arrived_undecoded(&self.in_flight_pts, &link, self.window_id)
        };
        undecoded + more >= MAX_IN_FLIGHT_FRAMES
            || self.in_flight_pts.len() + more >= max_frames_per_round_trip()
    }

    /// Whether the network's rate is known and nothing asks for more caution than that.
    fn sends_by_bytes(&self) -> bool {
        let audio_active = self.active_audio_streams.load(Ordering::Relaxed) > 0;
        !audio_active
            && !self.recently_congested()
            && self.link_rate.lock().unwrap().bytes_per_second().is_some()
    }

    /// How many frames may be on their way before the next one is encoded.
    fn max_in_flight_frames(&self, resizing: bool) -> usize {
        let live_stats = self.conn.stats().path;
        let live_queue_delay = self.link.queue_delay(live_stats.rtt, self.net_min_rtt);
        let audio_active = self.active_audio_streams.load(Ordering::Relaxed) > 0;
        let recently_congested = self.recently_congested();
        // Once the network's rate is known, `has_room` keeps the queue short.
        let rate_known = self.link_rate.lock().unwrap().bytes_per_second().is_some();
        let queueing = !rate_known && live_queue_delay > Duration::from_millis(10);
        if resizing
            || (recently_congested && queueing)
            || (audio_active && live_queue_delay > Duration::from_millis(10))
        {
            1
        } else if recently_congested {
            // A few packets lost on Wi-Fi leave no queue behind. Waiting for every frame to be
            // shown before encoding the next would then only cost frame rate.
            frames_per_round_trip(self.net_min_rtt, 1, 2)
        } else {
            frames_per_round_trip(self.net_min_rtt, 2, MAX_IN_FLIGHT_FRAMES)
        }
    }

    /// Write a frame to the window's QUIC stream and adapt DCT quality dynamically. Returns `false`
    /// once the stream is gone.
    async fn send(&mut self, mut out: OutgoingFrame) -> bool {
        out.finish().await;
        let frame = &out.frame;
        if out.lost {
            // The encoder follows up with a keyframe.
            warn!(
                window_id = self.window_id,
                "dropping a frame whose picture failed"
            );
            return true;
        }
        let audio_active = self.active_audio_streams.load(Ordering::Relaxed) > 0;
        let recently_congested = self.recently_congested();
        let live_stats = self.conn.stats().path;
        let Ok(payload_len) = u32::try_from(frame.data.len()) else {
            warn!(
                window_id = self.window_id,
                bytes = frame.data.len(),
                "encoded video frame exceeds u32::MAX; dropping"
            );
            return true;
        };
        if frame.data.len() > MAX_VIDEO_FRAME_BYTES {
            warn!(
                window_id = self.window_id,
                bytes = frame.data.len(),
                max = MAX_VIDEO_FRAME_BYTES,
                "encoded video frame exceeds MAX_VIDEO_FRAME_BYTES; dropping"
            );
            return true;
        }
        let hdr = VideoFrameHeader {
            pts_ns: frame.pts_ns,
            width: frame.width,
            height: frame.height,
            logical_width: out.logical_width,
            logical_height: out.logical_height,
            geometry: out.geometry,
            input_bounds: out.input_bounds,
            opaque: out.opaque,
            is_keyframe: frame.is_keyframe,
            stats: oriel_proto::FrameStats {
                host_us: u32::try_from(
                    (self.session_start.elapsed().as_nanos() as u64).saturating_sub(frame.pts_ns)
                        / 1000,
                )
                .unwrap_or(u32::MAX),
                follow_up: out.is_refresh || out.is_detail,
                sent_packets: live_stats.sent_packets,
                lost_packets: live_stats.lost_packets,
            },
            payload_len,
        };
        // Tiny interactive updates (e.g. typed characters, blinking cursors) skip shared
        // bandwidth-cap debt so another window's large frame never adds up to 500ms of lag.
        const INTERACTIVE_FRAME_BYTES: usize = 8 * 1024;
        let limit_wait = if frame.data.len() > INTERACTIVE_FRAME_BYTES {
            self.streaming_limiter.acquire(frame.data.len()).await
        } else {
            Duration::ZERO
        };
        let send_start = Instant::now();
        let budget = {
            let mut link = self.link_rate.lock().unwrap();
            // The congestion window or the pacing for audio would stretch the frame, not the link.
            let burst = frame.data.len() as u64 * 2 <= live_stats.cwnd
                && !(audio_active && recently_congested);
            let at_ns = send_start.duration_since(self.session_start).as_nanos() as u64;
            link.sent(self.window_id, frame.pts_ns, frame.data.len(), at_ns, burst);
            link.frame_budget()
        };
        // When audio is playing over a recently congested link, spread medium/large frames
        // (> 24 KiB) into 16 KiB slices every 6ms so Quinn's audio datagrams interleave cleanly
        // instead of getting dropped in a single burst over weak Wi-Fi.
        let pace = (audio_active && recently_congested && frame.data.len() > 24 * 1024)
            .then_some((16 * 1024, Duration::from_millis(6)));
        if let Err(err) =
            oriel_proto::write_video_frame_paced(&mut self.stream, &hdr, &frame.data, pace).await
        {
            warn!(window_id = self.window_id, error = %err, "failed to write video frame");
            return false;
        }
        let send_elapsed = if pace.is_some() {
            limit_wait
        } else {
            limit_wait + send_start.elapsed()
        };
        let path_stats = self.conn.stats().path;
        let now = Instant::now();
        let sample_rtt = if !path_stats.min_rtt.is_zero() {
            path_stats.min_rtt
        } else {
            path_stats.rtt
        };
        if sample_rtt < self.net_min_rtt
            || self.min_rtt_sample_at.elapsed() >= Duration::from_secs(30)
        {
            self.net_min_rtt =
                sample_rtt.clamp(Duration::from_micros(100), Duration::from_millis(120));
            self.min_rtt_sample_at = now;
        }
        self.link.record(
            now,
            path_stats.rtt,
            path_stats.sent_packets,
            path_stats.lost_packets,
        );
        let net_queue_delay = self.link.queue_delay(path_stats.rtt, self.net_min_rtt);
        let delta_lost = path_stats
            .lost_packets
            .saturating_sub(self.prev_lost_packets);
        let delta_ce = path_stats
            .congestion_events
            .saturating_sub(self.prev_congestion_events);
        self.prev_lost_packets = path_stats.lost_packets;
        self.prev_congestion_events = path_stats.congestion_events;
        let enc_stats = out.enc_stats;
        tracing::debug!(
            window_id = self.window_id,
            pts_ns = frame.pts_ns,
            encode_us = out.encode_elapsed.as_micros() as u64,
            w = frame.width,
            h = frame.height,
            copy_rect = frame.had_copy_rect,
            dirty_tiles = frame.dirty_tiles,
            gpu_tiles = enc_stats.gpu_tiles,
            ext_tiles = enc_stats.extract_tiles,
            part_tiles = enc_stats.partial_border_tiles,
            settled_tiles = enc_stats.settled_tiles,
            damage_rects = ?out.damage_rects,
            refresh = out.is_refresh,
            // Named for scrolls once; the tools that read the log know it by this name.
            scroll_detail = out.is_detail,
            lossy = frame.used_lossy,
            quality = self.qstate.quality,
            bytes = frame.data.len(),
            net_rtt_ms = path_stats.rtt.as_millis() as u64,
            net_q_ms = net_queue_delay.as_millis() as u64,
            lost = delta_lost,
            ce = delta_ce,
            ack_wait_ms = out.ack_wait_elapsed.as_millis() as u64,
            encode_ms = out.encode_elapsed.as_millis() as u64,
            send_ms = send_elapsed.as_millis() as u64,
            start_ns = send_start.duration_since(self.session_start).as_nanos() as u64,
            bbr_bps = self.conn.congestion_state().metrics().pacing_rate,
            cwnd = path_stats.cwnd,
            budget = budget.unwrap_or(0.0) as u64,
            "sent video frame"
        );
        // A lost packet counts as a congestion event too, so stray losses are neither.
        let (delta_lost, delta_ce) = if delta_lost > 0 && !self.link.loses_packets() {
            (0, 0)
        } else {
            (delta_lost, delta_ce)
        };
        if !out.is_refresh {
            let congestion_cooled = self
                .last_congestion
                .is_none_or(|t| t.elapsed() >= CONGESTION_COOLDOWN);
            if step_video_quality(
                &mut self.qstate,
                VideoQualityInput {
                    max_quality: self.limits_rx.borrow().max_video_quality,
                    used_lossy: frame.used_lossy,
                    ack_timed_out: out.ack_timed_out,
                    send_elapsed,
                    net_queue_delay,
                    delta_lost,
                    delta_ce,
                    congestion_cooled,
                    audio_active,
                    fits: budget.map(|budget| budget / frame.data.len().max(1) as f64),
                },
            ) {
                self.last_congestion = Some(now);
            }
        }

        // Track the exact wire `hdr.pts_ns` that the client echoes in `FrameAck`.
        debug_assert!(self
            .in_flight_pts
            .back()
            .is_none_or(|&prev| hdr.pts_ns > prev));
        // Refinements come in many small packets. Once the network's rate is known, their bytes
        // are limited and not their number, which would leave a fast but distant link unused.
        let by_bytes = out.is_refresh && budget.is_some() && !audio_active && !recently_congested;
        if !by_bytes {
            self.in_flight_pts.push_back(hdr.pts_ns);
        }
        self.prune_acked();
        true
    }
}

async fn run_window_video_pipeline(
    window_id: WindowId,
    conn: quinn::Connection,
    selected_codec: VideoCodec,
    session_start: Instant,
    latest_frame: Arc<Mutex<Option<RawVideoFrame>>>,
    notify: Arc<Notify>,
    ack_rx: watch::Receiver<u64>,
    resizing: Arc<AtomicBool>,
    limits_rx: watch::Receiver<oriel_proto::StreamLimits>,
    streaming_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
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

    let mut encoder = Some(WindowVideoEncoder::new(selected_codec));
    // Pixels and size of a frame whose preview was sent and whose full picture comes next.
    let mut pending_detail: Option<(crate::gpu::FramePixels, u32, u32)> = None;
    let mut last_pts_ns: u64 = 0;
    let mut last_dims: Option<(u32, u32, u32, u32, FrameRect, FrameRect, FrameRect)> = None;
    let mut last_motion_frame_at = Instant::now();
    let initial_stats = conn.stats().path;
    let initial_rtt = if !initial_stats.min_rtt.is_zero() {
        initial_stats.min_rtt
    } else {
        initial_stats.rtt
    };
    let qstate = VideoQualityState::new(limits_rx.borrow().max_video_quality);
    let mut tx = VideoSender {
        window_id,
        session_start,
        in_flight_pts: VecDeque::new(),
        qstate,
        last_congestion: None,
        prev_lost_packets: initial_stats.lost_packets,
        prev_congestion_events: initial_stats.congestion_events,
        net_min_rtt: initial_rtt.clamp(Duration::from_micros(100), Duration::from_millis(120)),
        min_rtt_sample_at: Instant::now(),
        link: LinkHistory::default(),
        conn,
        stream,
        ack_rx,
        limits_rx,
        streaming_limiter,
        link_rate,
        active_audio_streams,
    };
    // A frame whose picture is still being encoded. Meanwhile the next frame is prepared.
    let mut pending: Option<OutgoingFrame> = None;
    let mut refining_stage: Option<oriel_codec::smart_tile::RefreshStage> = None;
    // After a failed encode, the next frame's damage no longer describes what the encoder has.
    let mut damage_valid = true;
    // Changes of more than a megapixel take buffers of several times the window's size, which are
    // kept for the next one. After a longer break, making new ones adds a few milliseconds to it.
    const LARGE_CHANGE_TILES: usize = 256;
    const LARGE_BUFFERS_TTL: Duration = Duration::from_secs(60);
    let mut release_buffers_at: Option<tokio::time::Instant> = None;
    const STAGE1_REFRESH_DELAY: Duration = Duration::from_millis(35);
    let idle_refresh_delay = full_quality_after();

    loop {
        // 1. Wait until a new frame is available in the 1-slot mailbox,
        //    or stream 2-stage progressive refinement (35ms Full-Res Q80 de-blur, 120ms lossless lock-in).
        let mut do_idle_refresh = false;
        let is_detail = pending_detail.is_some();
        loop {
            if is_detail {
                break;
            }
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if latest_frame.lock().unwrap().is_some() {
                refining_stage = None;
                break;
            }
            if let Some(out) = &mut pending {
                tokio::select! {
                    _ = notified => continue,
                    () = out.finish() => {}
                }
                if !tx.send(pending.take().unwrap()).await {
                    return;
                }
                continue;
            }
            let pending_stage = if !resizing.load(Ordering::Relaxed) && last_dims.is_some() {
                encoder.as_ref().and_then(|e| e.pending_refresh_stage())
            } else {
                None
            };
            if let Some(stage) = pending_stage {
                let target_delay = match stage {
                    oriel_codec::smart_tile::RefreshStage::FastDct => STAGE1_REFRESH_DELAY,
                    oriel_codec::smart_tile::RefreshStage::Lossless => idle_refresh_delay,
                };
                let wait = if refining_stage == Some(stage) {
                    Duration::ZERO
                } else {
                    target_delay.saturating_sub(last_motion_frame_at.elapsed())
                };
                if wait.is_zero() {
                    refining_stage = Some(stage);
                    do_idle_refresh = true;
                    break;
                }
                tokio::select! {
                    _ = notified => {}
                    res = tx.ack_rx.changed() => {
                        if res.is_err() {
                            let _ = tx.stream.finish();
                            return;
                        }
                        tx.prune_acked();
                    }
                    _ = tokio::time::sleep(wait) => {
                        if latest_frame.lock().unwrap().is_none() {
                            refining_stage = Some(stage);
                            do_idle_refresh = true;
                            break;
                        }
                    }
                }
            } else {
                tokio::select! {
                    _ = notified => {}
                    res = tx.ack_rx.changed() => {
                        if res.is_err() {
                            let _ = tx.stream.finish();
                            return;
                        }
                        tx.prune_acked();
                    }
                    () = async { tokio::time::sleep_until(release_buffers_at.unwrap()).await },
                        if release_buffers_at.is_some() =>
                    {
                        release_buffers_at = None;
                        let mut enc = encoder.take().unwrap();
                        let released = tokio::task::spawn_blocking(move || {
                            enc.release_change_buffers();
                            enc
                        });
                        let Ok(enc) = released.await else {
                            warn!(window_id, "releasing the video encoder's buffers panicked");
                            let _ = tx.stream.finish();
                            return;
                        };
                        encoder = Some(enc);
                        tokio::task::spawn_blocking(oriel_proto::heap::trim);
                    }
                }
            }
        }

        // 2. Enforce end-to-end in-flight frame cap before taking/encoding the newest frame.
        //    Any newer frames arriving while waiting overwrite `latest_frame` in place.
        tx.prune_acked();
        if tx.too_many_frames(resizing.load(Ordering::Relaxed), 1) {
            if let Some(out) = pending.take() {
                if !tx.send(out).await {
                    return;
                }
            }
        }
        let mut experienced_backpressure = false;
        let mut ack_timed_out = false;
        let ack_wait_start = Instant::now();
        let audio_active = tx.active_audio_streams.load(Ordering::Relaxed) > 0;
        while !is_detail && tx.must_wait(resizing.load(Ordering::Relaxed), do_idle_refresh) {
            experienced_backpressure = true;
            match tokio::time::timeout(FRAME_ACK_TIMEOUT, tx.ack_rx.changed()).await {
                Ok(Ok(())) => {
                    tx.prune_acked();
                }
                Ok(Err(_)) => {
                    let _ = tx.stream.finish();
                    return;
                }
                Err(_) => {
                    ack_timed_out = true;
                    tx.in_flight_pts.pop_front();
                    tx.link_rate.lock().unwrap().forget_all();
                }
            }
        }
        let ack_wait_elapsed = if experienced_backpressure {
            ack_wait_start.elapsed()
        } else {
            Duration::ZERO
        };

        let encode_start = Instant::now();
        // Rectangles the frame's damage named; `None` for full damage or an idle refresh.
        let mut damage_rects: Option<usize> = None;
        let prev_motion_frame_at = last_motion_frame_at;
        let mut dims_changed = false;
        let (logical_width, logical_height, geometry, input_bounds, opaque, frame) = if let (
            Some((pixels, width, height)),
            Some((_, _, log_w, log_h, geometry, input_bounds, opaque)),
        ) =
            (pending_detail.take(), last_dims)
        {
            // One nanosecond after the move tells the client's pacer they are the same frame.
            let pts_ns = last_pts_ns + 1;
            last_pts_ns = pts_ns;
            let mut enc = encoder.take().unwrap();
            let q = tx.qstate.quality;
            let encoded_res = tokio::task::spawn_blocking(move || {
                let res = enc.encode_detail(width, height, pts_ns, &pixels, q);
                (enc, res)
            })
            .await;
            let (enc, frame_res) = match encoded_res {
                Ok(pair) => pair,
                Err(err) => {
                    warn!(window_id, error = %err, "video scroll detail task panicked");
                    let _ = tx.stream.finish();
                    return;
                }
            };
            encoder = Some(enc);
            damage_valid = frame_res.is_ok();
            match frame_res {
                Ok(frame) => (log_w, log_h, geometry, input_bounds, opaque, frame),
                Err(err) => {
                    warn!(window_id, error = %format!("{err:#}"), "video scroll detail encode failed");
                    continue;
                }
            }
        } else if do_idle_refresh {
            // Re-check mailbox in case a new frame arrived while waiting for credit.
            if latest_frame.lock().unwrap().is_some() {
                refining_stage = None;
                continue;
            }
            let Some((lw_phys, lh_phys, log_w, log_h, geometry, input_bounds, opaque)) = last_dims
            else {
                refining_stage = None;
                continue;
            };
            let pts_ns =
                (session_start.elapsed().as_nanos() as u64).max(last_pts_ns.saturating_add(1));
            let mut enc = encoder.take().unwrap();
            let encoded_res = tokio::task::spawn_blocking(move || {
                let frame = enc.encode_lossless_refresh(lw_phys, lh_phys, pts_ns);
                (enc, frame)
            })
            .await;
            let (enc, frame_opt) = match encoded_res {
                Ok(pair) => pair,
                Err(err) => {
                    warn!(window_id, error = %err, "video lossless refresh task panicked");
                    let _ = tx.stream.finish();
                    return;
                }
            };
            let next_stage = enc.pending_refresh_stage();
            encoder = Some(enc);
            if next_stage.is_none() {
                refining_stage = None;
                let max_q = tx
                    .limits_rx
                    .borrow()
                    .max_video_quality
                    .clamp(min_video_quality(), 95);
                tx.qstate.quality_ceiling = tx.qstate.quality_ceiling.saturating_add(12).min(max_q);
                if !experienced_backpressure
                    && tx
                        .last_congestion
                        .is_none_or(|t| t.elapsed() >= CONGESTION_COOLDOWN)
                {
                    tx.qstate.quality = tx
                        .qstate
                        .quality
                        .saturating_add(20)
                        .min(tx.qstate.quality_ceiling);
                }
            } else if next_stage != refining_stage {
                // Stage 1 finished; wait until `idle_refresh_delay` before Stage 2 lossless lock-in.
                refining_stage = None;
            }
            let Some(frame) = frame_opt else {
                refining_stage = None;
                last_motion_frame_at = Instant::now();
                continue;
            };
            last_pts_ns = pts_ns;
            (log_w, log_h, geometry, input_bounds, opaque, frame)
        } else {
            // 3. Take the latest frame AFTER acquiring credit so stale intermediate frames are skipped.
            let Some(raw) = latest_frame.lock().unwrap().take() else {
                continue;
            };
            // If the window was idle for >= 1.5s without recent congestion, restore quality so a
            // past burst never leaves the window stuck in low-quality mode. While audio is active
            // on a link that has already seen congestion, wait longer and keep the proven ceiling
            // so scrolling bursts don't repeatedly re-flood the link.
            const IDLE_QUALITY_RESET: Duration = Duration::from_millis(1500);
            const IDLE_QUALITY_RESET_AUDIO_CONGESTED: Duration = Duration::from_secs(6);
            let idle_reset_delay = if audio_active && tx.last_congestion.is_some() {
                IDLE_QUALITY_RESET_AUDIO_CONGESTED
            } else {
                IDLE_QUALITY_RESET
            };
            if last_motion_frame_at.elapsed() >= idle_reset_delay
                && tx
                    .last_congestion
                    .is_none_or(|t| t.elapsed() >= idle_reset_delay)
            {
                let max_q = tx
                    .limits_rx
                    .borrow()
                    .max_video_quality
                    .clamp(min_video_quality(), 95);
                if !(audio_active && tx.last_congestion.is_some()) {
                    tx.qstate.quality_ceiling = max_q;
                }
                tx.qstate.quality = tx
                    .qstate
                    .quality
                    .max(initial_video_quality().min(tx.qstate.quality_ceiling))
                    .min(tx.qstate.quality_ceiling);
                tx.qstate.clean_lossy_streak = 0;
                tx.qstate.backpressure_streak = 0;
            }
            let max_q = tx
                .limits_rx
                .borrow()
                .max_video_quality
                .clamp(min_video_quality(), 95);
            tx.qstate.apply_max_quality(max_q);
            last_motion_frame_at = Instant::now();
            let pts_ns = raw.captured_pts_ns.max(last_pts_ns.saturating_add(1));
            last_pts_ns = pts_ns;
            let logical_width = raw.logical_width;
            let logical_height = raw.logical_height;
            let (geometry, input_bounds, opaque) = (raw.geometry, raw.input_bounds, raw.opaque);
            dims_changed = last_dims.is_none_or(|(_, _, lw, lh, g, ib, o)| {
                lw != logical_width
                    || lh != logical_height
                    || g != geometry
                    || ib != input_bounds
                    || o != opaque
            });
            last_dims = Some((
                raw.width,
                raw.height,
                logical_width,
                logical_height,
                geometry,
                input_bounds,
                opaque,
            ));

            // 4. Encode off the async runtime thread so control/input latency stays unaffected.
            let mut enc = encoder.take().unwrap();
            enc.set_resizing(resizing.load(Ordering::Relaxed));
            let q = tx.qstate.quality;
            let damage = if damage_valid {
                raw.damage
            } else {
                FrameDamage::Full
            };
            if let FrameDamage::Rects(rects) = &damage {
                damage_rects = Some(rects.len());
            }
            enc.set_slow_network(tx.link_rate.lock().unwrap().is_slow());
            let encoded_res = tokio::task::spawn_blocking(move || {
                let res = enc.encode_frame(raw.width, raw.height, pts_ns, &raw.pixels, &damage, q);
                let detail = (res.is_ok() && enc.detail_pending())
                    .then_some((raw.pixels, raw.width, raw.height));
                (enc, res, detail)
            });
            // Its picture is being encoded at the same time, and has to go out first.
            if let Some(out) = pending.take() {
                if !tx.send(out).await {
                    return;
                }
            }
            let encoded_res = encoded_res.await;
            let (enc, frame_res) = match encoded_res {
                Ok((enc, res, detail)) => {
                    pending_detail = detail;
                    (enc, res)
                }
                Err(err) => {
                    warn!(window_id, error = %err, "video encoder task panicked");
                    let _ = tx.stream.finish();
                    return;
                }
            };
            encoder = Some(enc);
            damage_valid = frame_res.is_ok();
            let frame = match frame_res {
                Ok(f) => f,
                Err(err) => {
                    warn!(window_id, error = %format!("{err:#}"), "video frame encode failed");
                    continue;
                }
            };
            (
                logical_width,
                logical_height,
                geometry,
                input_bounds,
                opaque,
                frame,
            )
        };
        let encode_elapsed = encode_start.elapsed();
        if frame.dirty_tiles >= LARGE_CHANGE_TILES {
            release_buffers_at = Some(tokio::time::Instant::now() + LARGE_BUFFERS_TTL);
        }

        // Skip empty no-op delta frames so they never consume an in-flight credit slot, wake the
        // client decoder, or reset the client frame pacer's interval anchor.
        if !do_idle_refresh
            && !frame.is_keyframe
            && frame.dirty_tiles == 0
            && !frame.had_copy_rect
            && !dims_changed
        {
            last_motion_frame_at = prev_motion_frame_at;
            continue;
        }

        let out = OutgoingFrame {
            frame,
            logical_width,
            logical_height,
            geometry,
            input_bounds,
            opaque,
            is_refresh: do_idle_refresh,
            is_detail,
            damage_rects,
            encode_start,
            encode_elapsed,
            lost: false,
            ack_wait_elapsed,
            ack_timed_out,
            enc_stats: encoder
                .as_ref()
                .map(|e| e.last_frame_stats())
                .unwrap_or_default(),
        };
        // 5. Send it, unless its picture is still being encoded.
        if out.frame.picture.is_some() {
            pending = Some(out);
        } else if !tx.send(out).await {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uneven_delays_and_stray_losses_are_not_congestion() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let mut link = LinkHistory::default();
        // Round trips between 32 and 60 ms on a path of 30 ms, and one packet in 200 lost.
        for i in 0..60u64 {
            let rtt = ms([60, 45, 32, 52][i as usize % 4]);
            link.record(start + ms(i * 20), rtt, i * 100, i / 2);
        }
        assert_eq!(link.queue_delay(ms(60), ms(30)), ms(2));
        assert!(!link.loses_packets());
        // A queue: no round trip is short any more, and one packet in 20 is lost.
        for i in 60..120u64 {
            let rtt = ms([95, 80, 85, 90][i as usize % 4]);
            link.record(start + ms(i * 20), rtt, i * 100, 30 + (i - 60) * 5);
        }
        assert_eq!(link.queue_delay(ms(95), ms(30)), ms(50));
        assert!(link.loses_packets());
        // Short round trips count at once when the queue is gone.
        assert_eq!(link.queue_delay(ms(31), ms(30)), ms(1));
    }

    #[test]
    fn long_round_trips_allow_more_frames_on_their_way() {
        let ms = Duration::from_millis;
        assert_eq!(frames_per_round_trip(ms(2), 2, MAX_IN_FLIGHT_FRAMES), 3);
        assert_eq!(frames_per_round_trip(ms(2), 1, 2), 2);
        assert_eq!(frames_per_round_trip(ms(45), 2, MAX_IN_FLIGHT_FRAMES), 5);
        assert_eq!(frames_per_round_trip(ms(120), 2, MAX_IN_FLIGHT_FRAMES), 8);
    }

    #[test]
    fn video_quality_fits_frames_to_a_known_link_rate() {
        let mut st = VideoQualityState::new(90);
        st.quality = 80;
        let input = |fits| VideoQualityInput {
            max_quality: 90,
            used_lossy: true,
            ack_timed_out: false,
            // Long delays alone do not matter then.
            send_elapsed: Duration::from_millis(80),
            net_queue_delay: Duration::from_millis(80),
            delta_lost: 0,
            delta_ce: 0,
            congestion_cooled: true,
            audio_active: false,
            fits: Some(fits),
        };
        // Twice too large: down at once by what halves the size.
        assert!(!step_video_quality(&mut st, input(0.5)));
        assert_eq!(st.quality, 62);
        // Room for more: up in small steps, to the limit.
        assert!(!step_video_quality(&mut st, input(10.0)));
        assert_eq!(st.quality, 66);
        for _ in 0..10 {
            step_video_quality(&mut st, input(10.0));
        }
        assert_eq!(st.quality, 90);
        step_video_quality(&mut st, input(0.0));
        assert_eq!(st.quality, min_video_quality());
        // A lossless frame says nothing about the lossy quality.
        st.quality = 80;
        let mut lossless = input(0.1);
        lossless.used_lossy = false;
        assert!(!step_video_quality(&mut st, lossless));
        assert_eq!(st.quality, 80);
    }

    #[test]
    fn video_quality_uses_transport_congestion_and_ignores_decode_only_latency() {
        let default_max = oriel_proto::StreamLimits::default().max_video_quality;
        let mut st = VideoQualityState::new(default_max);
        let uncongested = VideoQualityInput {
            max_quality: default_max,
            used_lossy: true,
            ack_timed_out: false,
            send_elapsed: Duration::from_millis(1),
            net_queue_delay: Duration::from_millis(1),
            delta_lost: 0,
            delta_ce: 0,
            congestion_cooled: true,
            audio_active: false,
            fits: None,
        };
        assert!(!step_video_quality(&mut st, uncongested));
        assert_eq!(st.quality, initial_video_quality());

        // Mild sustained network queueing cuts quality after 3 frames.
        let mild = VideoQualityInput {
            net_queue_delay: Duration::from_millis(18),
            ..uncongested
        };
        assert!(!step_video_quality(&mut st, mild));
        assert!(!step_video_quality(&mut st, mild));
        assert!(step_video_quality(&mut st, mild));
        let after_mild = st.quality;
        assert!(after_mild < initial_video_quality());

        // Packet loss cuts immediately.
        let loss = VideoQualityInput {
            delta_lost: 1,
            ..uncongested
        };
        assert!(step_video_quality(&mut st, loss));
        assert!(st.quality < after_mild);

        // Uncongested transport climbs back toward configured max quality without a byte cap.
        for _ in 0..160 {
            assert!(!step_video_quality(&mut st, uncongested));
        }
        assert_eq!(st.quality, default_max);
        assert_eq!(st.quality_ceiling, default_max);

        // Lowering max_quality clamps both quality and ceiling immediately.
        let capped = VideoQualityInput {
            max_quality: 72,
            ..uncongested
        };
        assert!(!step_video_quality(&mut st, capped));
        assert_eq!(st.quality, 72);
        assert_eq!(st.quality_ceiling, 72);

        // With active audio, 22ms queueing cuts immediately instead of waiting 3 frames.
        let audio_q = VideoQualityInput {
            net_queue_delay: Duration::from_millis(22),
            audio_active: true,
            ..capped
        };
        assert!(step_video_quality(&mut st, audio_q));
        assert!(st.quality < 72);
    }

    #[test]
    fn prune_acked_pts_pops_up_to_acked_timestamp() {
        let mut q = VecDeque::from([10, 20, 30, 40]);
        prune_acked_pts(&mut q, 5);
        assert_eq!(q, VecDeque::from([10, 20, 30, 40]));

        prune_acked_pts(&mut q, 20);
        assert_eq!(q, VecDeque::from([30, 40]));

        prune_acked_pts(&mut q, 100);
        assert!(q.is_empty());
    }

    #[test]
    fn frames_still_in_the_network_are_not_waiting_to_be_decoded() {
        let mut link = LinkRate::default();
        for pts in [10, 20, 30, 40] {
            link.sent(1, pts, 1000, pts, true);
        }
        link.sent(2, 50, 1000, 50, true);
        let mut q = VecDeque::from([10, 20, 30, 40]);
        assert_eq!(arrived_undecoded(&q, &link, 1), 0);
        link.arrived(1, 10, 60, 61);
        link.arrived(1, 20, 62, 63);
        assert_eq!(arrived_undecoded(&q, &link, 1), 2);
        prune_acked_pts(&mut q, 10);
        assert_eq!(arrived_undecoded(&q, &link, 1), 1);
    }
}
