//! How many frames of a window may be on their way, and what the sender remembers of the
//! network to decide that. Knows neither QUIC nor the clock: both are handed in.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use oriel_proto::WindowId;

use super::link_rate::LinkRate;
use super::quality::{VideoQualityInput, VideoQualityState};
use super::VideoSettings;

/// The most frames of a window that the client has received and not decoded yet. Allows
/// receiving and decoding to overlap at 60 fps, and keeps what waits for the decoder short.
const MAX_UNDECODED_FRAMES: usize = 3;

/// Frames of a window that may be on their way at once, however short the round trip: encoding,
/// sending and decoding overlap.
const LEAST_FRAMES_UNDERWAY: usize = 3;

pub(crate) fn prune_acked_pts(in_flight_pts: &mut VecDeque<u64>, acked_pts: u64) {
    while in_flight_pts.front().is_some_and(|&pts| pts <= acked_pts) {
        in_flight_pts.pop_front();
    }
}

/// Frames of this window that reached the client, which has not finished decoding them.
pub(crate) fn arrived_undecoded(
    in_flight_pts: &VecDeque<u64>,
    link: &LinkRate,
    window_id: WindowId,
) -> usize {
    in_flight_pts
        .iter()
        .filter(|&&pts| !link.on_its_way(window_id, pts))
        .count()
}

/// Recent round-trip times and losses, to tell a full queue from the uneven delays and stray losses
/// of a mobile link.
#[derive(Default)]
pub(crate) struct LinkHistory {
    rtts: VecDeque<(Instant, Duration)>,
    /// Packets sent and lost so far.
    packets: VecDeque<(Instant, u64, u64)>,
}

impl LinkHistory {
    pub(crate) fn record(&mut self, now: Instant, rtt: Duration, sent: u64, lost: u64) {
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
    pub(crate) fn queue_delay(&self, latest: Duration, min_rtt: Duration) -> Duration {
        let standing = self.rtts.iter().map(|r| r.1).fold(latest, Duration::min);
        standing.saturating_sub(min_rtt)
    }

    /// Whether enough packets are lost to blame congestion (2 %, as in WebRTC).
    pub(crate) fn loses_packets(&self) -> bool {
        let (Some(first), Some(last)) = (self.packets.front(), self.packets.back()) else {
            return false;
        };
        (last.2.saturating_sub(first.2)) * 50 > last.1.saturating_sub(first.1)
    }
}

/// Frames that fill a round trip at 60 fps, `spare` more, never fewer than `least` nor more
/// than `most`.
pub(crate) fn frames_per_round_trip(
    min_rtt: Duration,
    spare: usize,
    least: usize,
    most: usize,
) -> usize {
    let frames = usize::try_from(min_rtt.as_micros().div_ceil(16_667)).unwrap_or(usize::MAX);
    frames.saturating_add(spare).clamp(least, most)
}

/// What QUIC says of the path to the client.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PathStats {
    /// The latest, smoothed.
    pub(crate) rtt: Duration,
    pub(crate) sent_packets: u64,
    pub(crate) lost_packets: u64,
    pub(crate) congestion_events: u64,
}

/// The path's own delay, as the shortest of the round trips of the last `WINDOW` (as in BBR).
/// The shortest one QUIC has ever seen stays when the path changes under the connection: from
/// Wi-Fi to a phone's network, or to a relay of the VPN.
struct ShortestRtt {
    rtt: Duration,
    seen: Option<Instant>,
    /// Since when frames go one at a time, and the shortest round trip since: see `probing`.
    probe: Option<(Instant, Duration)>,
}

impl ShortestRtt {
    const WINDOW: Duration = Duration::from_secs(10);
    const PROBE: Duration = Duration::from_millis(200);

    fn new(rtt: Duration) -> Self {
        Self {
            rtt: Self::bounded(rtt),
            seen: None,
            probe: None,
        }
    }

    fn bounded(rtt: Duration) -> Duration {
        rtt.clamp(Duration::from_micros(100), Duration::from_millis(120))
    }

    /// Whether frames must go one at a time. No round trip was as short as the shortest for
    /// `WINDOW`: either the path got longer, or the frames wait in a queue of their own. Only
    /// without that queue does a round trip show which (BBR's ProbeRTT).
    fn probing(&self) -> bool {
        self.probe.is_some()
    }

    /// A frame was written, with nothing else underway if `alone`.
    fn record(&mut self, now: Instant, rtt: Duration, alone: bool) {
        let rtt = Self::bounded(rtt);
        let fresh = self
            .seen
            .is_some_and(|seen| now.saturating_duration_since(seen) <= Self::WINDOW);
        if rtt <= self.rtt || (!fresh && alone) {
            // After a rest there is no queue to drain.
            (self.rtt, self.seen, self.probe) = (rtt, Some(now), None);
        } else if !fresh {
            let (since, shortest) = self.probe.get_or_insert((now, rtt));
            *shortest = rtt.min(*shortest);
            if now.saturating_duration_since(*since) >= Self::PROBE.max(*shortest) {
                (self.rtt, self.seen, self.probe) = (*shortest, Some(now), None);
            }
        }
    }
}

/// When a decision is made, and what else the connection carries then.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moment {
    pub(crate) now: Instant,
    pub(crate) audio_active: bool,
}

/// A frame that was written to the network.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SentFrame {
    pub(crate) pts_ns: u64,
    pub(crate) bytes: usize,
    pub(crate) used_lossy: bool,
    pub(crate) is_refresh: bool,
    pub(crate) ack_timed_out: bool,
    /// What `Pacer::sending` returned for it.
    pub(crate) budget: Option<f64>,
    /// What `Pacer::recently_congested` said before it was written.
    pub(crate) congested: bool,
    pub(crate) max_quality: u8,
}

/// What the network looked like after a frame was written, for the log.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SentReport {
    pub(crate) net_queue_delay: Duration,
    pub(crate) delta_lost: u64,
    pub(crate) delta_ce: u64,
}

/// What the sender of one window knows about the network and the client, and what it may
/// send next.
pub(crate) struct Pacer {
    window_id: WindowId,
    session_start: Instant,
    max_frames_per_round_trip: usize,
    link_rate: Arc<Mutex<LinkRate>>,
    in_flight_pts: VecDeque<u64>,
    /// Refinements on their way while their bytes are limited and not their number: they
    /// count only towards what the client has not decoded yet.
    refinement_pts: VecDeque<u64>,
    quality: VideoQualityState,
    last_congestion: Option<Instant>,
    prev_lost_packets: u64,
    prev_congestion_events: u64,
    shortest_rtt: ShortestRtt,
    link: LinkHistory,
}

impl Pacer {
    pub(crate) fn new(
        window_id: WindowId,
        session_start: Instant,
        settings: &VideoSettings,
        max_quality: u8,
        link_rate: Arc<Mutex<LinkRate>>,
        path: &PathStats,
    ) -> Self {
        Self {
            window_id,
            session_start,
            max_frames_per_round_trip: settings.max_frames_in_flight,
            link_rate,
            in_flight_pts: VecDeque::new(),
            refinement_pts: VecDeque::new(),
            quality: VideoQualityState::new(settings, max_quality),
            last_congestion: None,
            prev_lost_packets: path.lost_packets,
            prev_congestion_events: path.congestion_events,
            shortest_rtt: ShortestRtt::new(path.rtt),
            link: LinkHistory::default(),
        }
    }

    fn link_rate(&self) -> MutexGuard<'_, LinkRate> {
        self.link_rate
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The quality for the next lossy frame.
    pub(crate) fn quality(&self) -> u8 {
        self.quality.quality
    }

    /// Whether smaller frames are worth a few more milliseconds of encoding.
    pub(crate) fn link_is_slow(&self) -> bool {
        self.link_rate().is_slow()
    }

    /// The client decoded the frames up to `pts_ns`.
    pub(crate) fn acked(&mut self, pts_ns: u64) {
        prune_acked_pts(&mut self.in_flight_pts, pts_ns);
        prune_acked_pts(&mut self.refinement_pts, pts_ns);
    }

    /// The client's answers are overdue: stop waiting for them.
    pub(crate) fn ack_overdue(&mut self) {
        self.in_flight_pts.pop_front();
        self.refinement_pts.clear();
        self.link_rate().forget_all();
    }

    pub(crate) fn recently_congested(&self, at: &Moment) -> bool {
        let hold = if at.audio_active {
            Duration::from_secs(4)
        } else {
            Duration::from_secs(2)
        };
        self.since_congestion(at.now).is_some_and(|t| t < hold)
    }

    fn since_congestion(&self, now: Instant) -> Option<Duration> {
        self.last_congestion
            .map(|t| now.saturating_duration_since(t))
    }

    /// Whether the next frame must wait for earlier ones to arrive. `live_rtt` is the latest
    /// round trip, asked for only when it matters.
    pub(crate) fn must_wait(
        &self,
        at: &Moment,
        resizing: bool,
        refinement: bool,
        live_rtt: impl Fn() -> Duration,
    ) -> bool {
        self.too_many_frames(at, resizing, 0, live_rtt)
            || !self.link_rate().has_room(self.shortest_rtt.rtt, refinement)
    }

    /// Whether as many frames are underway as may be, or will be with `more`.
    pub(crate) fn too_many_frames(
        &self,
        at: &Moment,
        resizing: bool,
        more: usize,
        live_rtt: impl Fn() -> Duration,
    ) -> bool {
        let underway = self.in_flight_pts.len().saturating_add(more);
        if resizing || !self.sends_by_bytes(at) {
            return underway >= self.max_in_flight_frames(at, resizing, live_rtt());
        }
        // What is in the network is limited by its bytes (see `has_room`). Counting those frames
        // too would leave a link unused whose reports take longer than its shortest round trip,
        // as on mobile networks. The client must still keep up with decoding what arrived.
        // That goes for refinements too: they come faster than a slow client decodes them, and
        // the next frame would wait behind them all.
        let undecoded = {
            let link = self.link_rate();
            arrived_undecoded(&self.in_flight_pts, &link, self.window_id).saturating_add(
                arrived_undecoded(&self.refinement_pts, &link, self.window_id),
            )
        };
        undecoded.saturating_add(more) >= MAX_UNDECODED_FRAMES
            || underway >= self.max_frames_per_round_trip
    }

    /// Whether the network's rate is known and nothing asks for more caution than that.
    fn sends_by_bytes(&self, at: &Moment) -> bool {
        !at.audio_active
            && !self.recently_congested(at)
            && !self.shortest_rtt.probing()
            && self.link_rate().bytes_per_second().is_some()
    }

    /// How many frames may be on their way before the next one is encoded.
    fn max_in_flight_frames(&self, at: &Moment, resizing: bool, live_rtt: Duration) -> usize {
        let live_queue_delay = self.link.queue_delay(live_rtt, self.shortest_rtt.rtt);
        let recently_congested = self.recently_congested(at);
        // Once the network's rate is known, `has_room` keeps the queue short. Before that, round
        // trips that got longer are the only sign that the frames are too large for the link:
        // then each waits for the one before, until enough of them arrived to tell the rate.
        let rate_known = self.link_rate().bytes_per_second().is_some();
        let queueing = !rate_known && live_queue_delay > Duration::from_millis(10);
        if resizing
            || queueing
            || self.shortest_rtt.probing()
            || (at.audio_active && live_queue_delay > Duration::from_millis(10))
        {
            1
        } else if recently_congested {
            // A few packets lost on Wi-Fi leave no queue behind. Waiting for every frame to be
            // shown before encoding the next would then only cost frame rate.
            frames_per_round_trip(self.shortest_rtt.rtt, 1, 2, self.max_frames_per_round_trip)
        } else {
            frames_per_round_trip(
                self.shortest_rtt.rtt,
                2,
                LEAST_FRAMES_UNDERWAY,
                self.max_frames_per_round_trip,
            )
        }
    }

    /// The window changes again after `idle_for` without a frame. While the link's rate is not
    /// known, a long pause without recent congestion restores the quality, so that a past burst
    /// never leaves the window coarse; with audio playing on a link that has seen congestion,
    /// only a longer one. Once the rate is known, it says what the next frame can be: raising
    /// the quality here would send one frame the link has to queue.
    pub(crate) fn rested(&mut self, at: &Moment, idle_for: Duration, max_quality: u8) {
        const IDLE_QUALITY_RESET: Duration = Duration::from_millis(1500);
        const IDLE_QUALITY_RESET_AUDIO_CONGESTED: Duration = Duration::from_secs(6);
        let idle_reset_delay = if at.audio_active && self.last_congestion.is_some() {
            IDLE_QUALITY_RESET_AUDIO_CONGESTED
        } else {
            IDLE_QUALITY_RESET
        };
        let rate_known = self.link_rate().frame_budget().is_some();
        if !rate_known
            && idle_for >= idle_reset_delay
            && self
                .since_congestion(at.now)
                .is_none_or(|t| t >= idle_reset_delay)
        {
            self.quality.rested(max_quality);
        }
        self.quality.apply_max_quality(max_quality);
    }

    /// A frame is about to be written, `paced` if in pieces with pauses between them. Returns
    /// how large a frame the link carries in a frame's time, once that is known.
    pub(crate) fn sending(
        &mut self,
        at: &Moment,
        paced: bool,
        pts_ns: u64,
        bytes: usize,
    ) -> Option<f64> {
        // Pauses stretch the frame, not the link. A frame that the congestion window holds
        // back is still sent as fast as the link takes it, as far as QUIC knows.
        let burst = !paced;
        let at_ns = at.now.saturating_duration_since(self.session_start);
        let at_ns = u64::try_from(at_ns.as_nanos()).unwrap_or(u64::MAX);
        let mut link = self.link_rate();
        link.sent(self.window_id, pts_ns, bytes, at_ns, burst);
        link.frame_budget()
    }

    /// A frame was written: learn from how that went, and adapt the quality of the next ones.
    pub(crate) fn sent(&mut self, at: &Moment, path: &PathStats, frame: SentFrame) -> SentReport {
        let now = at.now;
        let alone = self.in_flight_pts.is_empty() && self.refinement_pts.is_empty();
        self.shortest_rtt.record(now, path.rtt, alone);
        self.link
            .record(now, path.rtt, path.sent_packets, path.lost_packets);
        let net_queue_delay = self.link.queue_delay(path.rtt, self.shortest_rtt.rtt);
        let delta_lost = path.lost_packets.saturating_sub(self.prev_lost_packets);
        let delta_ce = path
            .congestion_events
            .saturating_sub(self.prev_congestion_events);
        self.prev_lost_packets = path.lost_packets;
        self.prev_congestion_events = path.congestion_events;
        let report = SentReport {
            net_queue_delay,
            delta_lost,
            delta_ce,
        };
        // Stray losses, as on Wi-Fi, are not congestion.
        let delta_lost = if self.link.loses_packets() {
            delta_lost
        } else {
            0
        };
        if !frame.is_refresh {
            let fits = frame
                .budget
                .map(|budget| budget / frame.bytes.max(1) as f64);
            if self.quality.step(VideoQualityInput {
                max_quality: frame.max_quality,
                used_lossy: frame.used_lossy,
                ack_timed_out: frame.ack_timed_out,
                delta_lost,
                fits,
            }) {
                self.last_congestion = Some(now);
            }
        }
        // Track the exact wire `pts_ns` that the client echoes in `FrameAck`.
        debug_assert!(self
            .in_flight_pts
            .back()
            .is_none_or(|&prev| frame.pts_ns > prev));
        // Refinements come in many small packets. Once the network's rate is known, their bytes
        // are limited and not their number, which would leave a fast but distant link unused.
        let by_bytes =
            frame.is_refresh && frame.budget.is_some() && !at.audio_active && !frame.congested;
        if by_bytes {
            self.refinement_pts.push_back(frame.pts_ns);
        } else {
            self.in_flight_pts.push_back(frame.pts_ns);
        }
        report
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "small numbers chosen by the tests"
)]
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
    fn the_shortest_round_trip_follows_the_path() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let mut shortest = ShortestRtt::new(ms(2));
        // Frames follow each other without a rest. A queue comes and goes.
        for i in 0..500u64 {
            shortest.record(start + ms(i * 20), ms(2 + i % 30), false);
        }
        assert_eq!(shortest.rtt, ms(2));
        assert!(!shortest.probing());
        // The path gets longer. For a while that could be a queue as well.
        let start = start + ms(10_000);
        for i in 0..400u64 {
            shortest.record(start + ms(i * 20), ms(60 + i % 30), false);
            assert_eq!(shortest.rtt, ms(2));
        }
        assert!(!shortest.probing());
        // Then frames go one at a time, until a round trip and 200 ms passed without it.
        let start = start + ms(10_000);
        for i in 0..4u64 {
            shortest.record(start + ms(1 + i * 60), ms(65 - i), false);
            assert_eq!((shortest.rtt, shortest.probing()), (ms(2), true));
        }
        shortest.record(start + ms(281), ms(63), false);
        assert_eq!((shortest.rtt, shortest.probing()), (ms(62), false));
        // A shorter path shows at once.
        shortest.record(start + ms(300), ms(3), false);
        assert_eq!(shortest.rtt, ms(3));
        // After a rest nothing queues: the first frame tells.
        shortest.record(start + ms(20_000), ms(40), true);
        assert_eq!((shortest.rtt, shortest.probing()), (ms(40), false));
    }

    #[test]
    fn only_frames_sent_with_pauses_are_left_out_of_the_rate() {
        const MS: u64 = 1_000_000;
        let start = Instant::now();
        let settings = VideoSettings::from(&oriel_proto::config::Config::DEFAULT.performance);
        let link_rate = Arc::new(Mutex::new(LinkRate::default()));
        let path = PathStats {
            rtt: Duration::from_millis(20),
            sent_packets: 0,
            lost_packets: 0,
            congestion_events: 0,
        };
        let mut pacer = Pacer::new(1, start, &settings, 90, Arc::clone(&link_rate), &path);
        // Audio plays. A frame too small to be spread out for it shows the link's rate.
        let at = Moment {
            now: start,
            audio_active: true,
        };
        assert!(pacer.sending(&at, false, 1, 60_000).is_none());
        pacer.link_rate().arrived(1, 1, 10 * MS, 18 * MS, false);
        let rate = pacer.link_rate().bytes_per_second();
        assert!(rate.is_some_and(|rate| (7e6..8e6).contains(&rate)));
        // One sent in pieces every 6 ms does not.
        assert!(pacer.sending(&at, true, 2, 60_000).is_some());
        pacer.link_rate().arrived(1, 2, 30 * MS, 54 * MS, false);
        assert_eq!(pacer.link_rate().bytes_per_second(), rate);
    }

    #[test]
    fn long_round_trips_allow_more_frames_on_their_way() {
        let ms = Duration::from_millis;
        assert_eq!(frames_per_round_trip(ms(2), 2, LEAST_FRAMES_UNDERWAY, 8), 3);
        assert_eq!(frames_per_round_trip(ms(2), 1, 2, 8), 2);
        assert_eq!(
            frames_per_round_trip(ms(45), 2, LEAST_FRAMES_UNDERWAY, 8),
            5
        );
        assert_eq!(
            frames_per_round_trip(ms(120), 2, LEAST_FRAMES_UNDERWAY, 8),
            8
        );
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
        link.arrived(1, 10, 60, 61, false);
        link.arrived(1, 20, 62, 63, false);
        assert_eq!(arrived_undecoded(&q, &link, 1), 2);
        prune_acked_pts(&mut q, 10);
        assert_eq!(arrived_undecoded(&q, &link, 1), 1);
    }
}
