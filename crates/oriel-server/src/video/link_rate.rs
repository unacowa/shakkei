//! What the network between server and client can carry, measured from the video frames.
//!
//! A frame leaves the server in one burst and is spread out by the slowest link on the way, so
//! the time from its first to its last byte at the client tells that link's rate. Uneven delays
//! make single frames unreliable; the frames of a short while together are not. Salsify (NSDI
//! 2018) and Pudica (NSDI 2024) use the receiving rate in the same way.
//!
//! A frame counts when it was sent as fast as QUIC took it, also if the congestion window held
//! part of it back: BBR and Linux count such samples too, and leave out only what the sender
//! or the receiver itself slowed down. Here that is a frame paced for the sake of audio, and one
//! the client came to late because its decoder was behind (`late`). Leaving those out keeps the
//! last estimate; it needs no probing to come back up, since every frame is a burst that shows
//! the link's rate and not the video's, as in SQP (2022).
//!
//! Small frames sent close together queue behind each other and arrive as one, and mobile base
//! stations hand out data in bursts, which hides how long a small frame took. So a frame that had
//! to queue is counted from the end of the one before it.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use oriel_proto::WindowId;
use std::{collections::VecDeque, time::Duration};

/// Frames are sent at most this often.
const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

struct Sent {
    window_id: WindowId,
    pts_ns: u64,
    bytes: usize,
    /// On the server's clock.
    at_ns: u64,
    /// It was sent as fast as QUIC took it, so its spread is the network's.
    burst: bool,
}

struct Arrival {
    last_ns: u64,
    bytes: usize,
    spread_ns: u64,
}

/// The rate of one client's connection, shared by all its windows.
#[derive(Default)]
pub(crate) struct LinkRate {
    outstanding: VecDeque<Sent>,
    arrivals: VecDeque<Arrival>,
    /// When recent frames were sent, and the difference to their first byte's arrival. The clocks
    /// differ, so only comparing these differences tells anything.
    transits: VecDeque<(u64, i64)>,
    /// When the last byte so far arrived.
    link_free_ns: u64,
    slow: bool,
}

impl LinkRate {
    /// A frame is about to be written to the network.
    pub(crate) fn sent(
        &mut self,
        window_id: WindowId,
        pts_ns: u64,
        bytes: usize,
        at_ns: u64,
        burst: bool,
    ) {
        self.outstanding.push_back(Sent {
            window_id,
            pts_ns,
            bytes,
            at_ns,
            burst,
        });
    }

    /// The client reported when the first and the last byte of a frame arrived, on its clock.
    pub(crate) fn arrived(
        &mut self,
        window_id: WindowId,
        pts_ns: u64,
        first_ns: u64,
        last_ns: u64,
        late: bool,
    ) {
        const KEEP_NS: u64 = 3_000_000_000;
        const TRANSITS_NS: u64 = 2_000_000_000;
        /// No frame takes this long: the connection would have been given up.
        const TOO_LONG_NS: u64 = 60_000_000_000;
        /// Uneven delays alone make frames follow each other this closely.
        const CLEARLY_QUEUED_NS: u64 = 5_000_000;
        let Some(at) = self
            .outstanding
            .iter()
            .position(|s| s.window_id == window_id && s.pts_ns == pts_ns)
        else {
            return;
        };
        let Some(sent) = self.outstanding.remove(at) else {
            return;
        };
        // The client was not reading when the frame came: the times are its own, not the link's.
        if late {
            return;
        }
        let spread_ns = last_ns.checked_sub(first_ns);
        let (Some(..=TOO_LONG_NS), Some(transit)) =
            (spread_ns, first_ns.checked_signed_diff(sent.at_ns))
        else {
            return;
        };
        // One of the clocks jumped, or the report before was nonsense: start over.
        if self
            .transits
            .back()
            .is_some_and(|t| t.1.abs_diff(transit) > TOO_LONG_NS)
        {
            self.transits.clear();
            self.arrivals.clear();
            self.link_free_ns = 0;
        }
        self.transits.push_back((sent.at_ns, transit));
        while self
            .transits
            .front()
            .is_some_and(|t| sent.at_ns.saturating_sub(t.0) > TRANSITS_NS)
        {
            self.transits.pop_front();
        }
        let fastest = self.transits.iter().map(|t| t.1).min().unwrap_or(transit);
        let due_ns = sent.at_ns.saturating_add_signed(fastest);
        let queued = due_ns.saturating_add(CLEARLY_QUEUED_NS) <= self.link_free_ns;
        let from_ns = if queued { self.link_free_ns } else { first_ns };
        self.link_free_ns = self.link_free_ns.max(last_ns);
        if sent.burst {
            self.arrivals.push_back(Arrival {
                last_ns,
                bytes: sent.bytes,
                spread_ns: last_ns.saturating_sub(from_ns),
            });
        }
        while self
            .arrivals
            .front()
            .is_some_and(|a| last_ns.saturating_sub(a.last_ns) > KEEP_NS)
        {
            self.arrivals.pop_front();
        }
    }

    /// Whether the client has not reported this frame yet.
    pub(crate) fn on_its_way(&self, window_id: WindowId, pts_ns: u64) -> bool {
        self.outstanding
            .iter()
            .any(|s| s.window_id == window_id && s.pts_ns == pts_ns)
    }

    /// Stop waiting for the frames of a window that was closed.
    pub(crate) fn forget(&mut self, window_id: WindowId) {
        self.outstanding.retain(|s| s.window_id != window_id);
    }

    /// Stop waiting for any frame: the reports are overdue, and whichever window they belong to
    /// must not hold back the others.
    pub(crate) fn forget_all(&mut self) {
        self.outstanding.clear();
    }

    /// Bytes per second, once enough has arrived to tell.
    pub(crate) fn bytes_per_second(&self) -> Option<f64> {
        self.rate_over(Duration::from_millis(500))
    }

    fn rate_over(&self, window: Duration) -> Option<f64> {
        const ENOUGH_BYTES: usize = 50_000;
        let window_ns = u64::try_from(window.as_nanos()).unwrap_or(u64::MAX);
        let newest = self.arrivals.back()?.last_ns;
        let (mut bytes, mut spread_ns) = (0usize, 0u64);
        for a in self.arrivals.iter().rev() {
            if bytes >= ENOUGH_BYTES && newest.saturating_sub(a.last_ns) > window_ns {
                break;
            }
            bytes = bytes.saturating_add(a.bytes);
            spread_ns = spread_ns.saturating_add(a.spread_ns);
        }
        (bytes >= ENOUGH_BYTES && spread_ns > 0).then(|| bytes as f64 * 1e9 / spread_ns as f64)
    }

    /// Whether sending takes so long that smaller frames are worth a few more milliseconds of
    /// encoding: half of a frame of 100 kB takes 4 ms at 100 Mbit/s.
    pub(crate) fn is_slow(&mut self) -> bool {
        const SLOW: f64 = 100e6 / 8.0;
        const FAST: f64 = 200e6 / 8.0;
        if let Some(rate) = self.bytes_per_second() {
            self.slow = rate < if self.slow { FAST } else { SLOW };
        }
        self.slow
    }

    /// The rate to send at. The first sign of a slower link already counts, as in MAE (NSDI 2026):
    /// being wrong costs a few coarser or later frames, being late costs a queue.
    fn cautious_rate(&self) -> Option<f64> {
        let lately = self.rate_over(Duration::from_millis(100))?;
        Some(self.bytes_per_second()?.min(lately))
    }

    /// How large a frame can be and still leave the link free before the next one.
    pub(crate) fn frame_budget(&self) -> Option<f64> {
        const UTILIZATION: f64 = 0.9;
        Some(self.cautious_rate()? * FRAME_INTERVAL.as_secs_f64() * UTILIZATION)
    }

    /// Whether another frame can be sent without waiting in a queue behind those on their way.
    /// Their reports take a round trip to come back; two frames more allow for uneven delays. A
    /// refinement leaves one of them free, so that new content does not wait behind it.
    pub(crate) fn has_room(&self, min_rtt: Duration, refinement: bool) -> bool {
        /// What may be on its way before anything is known of the link: ten packets, as TCP
        /// and QUIC start with (RFC 6928).
        const INITIAL_WINDOW: usize = 14_720;
        let outstanding: usize = self.outstanding.iter().map(|s| s.bytes).sum();
        let Some(rate) = self.cautious_rate() else {
            return outstanding <= INITIAL_WINDOW;
        };
        let spare = if refinement { 1 } else { 2 };
        let wait = min_rtt.saturating_add(FRAME_INTERVAL.saturating_mul(spare));
        outstanding as f64 / rate <= wait.as_secs_f64()
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "small numbers chosen by the tests"
)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// Frames of 100 kB every 20 ms over a link of 12.5 MB/s (8 ms each), whose first and last
    /// bytes are up to 6 ms late.
    fn steady(link: &mut LinkRate, from: u64, frames: u64) {
        for i in from..from + frames {
            let start = i * 20 * MS;
            link.sent(1, i, 100_000, start, true);
            let late = |n: u64| (n * 7 % 4) * 2 * MS;
            link.arrived(1, i, start + late(i), start + 8 * MS + late(i + 1), false);
        }
    }

    #[test]
    fn uneven_arrivals_average_out_to_the_link_rate() {
        let mut link = LinkRate::default();
        assert!(link.bytes_per_second().is_none());
        // Nothing is known yet: small frames go, a large one goes alone.
        assert!(link.has_room(Duration::ZERO, false));
        link.sent(9, 1, 3_000, 0, true);
        assert!(link.has_room(Duration::ZERO, false));
        link.sent(9, 2, 100_000, 0, true);
        assert!(!link.has_room(Duration::ZERO, false));
        link.forget(9);
        steady(&mut link, 0, 25);
        let rate = link.bytes_per_second().unwrap();
        assert!((11e6..14e6).contains(&rate), "{rate}");
        let budget = link.frame_budget().unwrap();
        assert!((160e3..215e3).contains(&budget), "{budget}");
    }

    #[test]
    fn a_slower_link_is_noticed_within_half_a_second() {
        let mut link = LinkRate::default();
        steady(&mut link, 0, 25);
        for i in 25..36u64 {
            link.sent(1, i, 50_000, i * 50 * MS, true);
            link.arrived(1, i, i * 50 * MS, i * 50 * MS + 40 * MS, false);
        }
        let rate = link.bytes_per_second().unwrap();
        assert!((1.2e6..1.3e6).contains(&rate), "{rate}");
    }

    #[test]
    fn frames_wait_while_the_link_is_full() {
        let mut link = LinkRate::default();
        steady(&mut link, 0, 25);
        let rtt = Duration::from_millis(40);
        // 73 ms hold about 800 kB, over all windows.
        for i in 0..4 {
            link.sent(1, 100 + i, 190_000, 510 * MS, true);
            assert!(link.has_room(rtt, false));
        }
        assert!(!link.has_room(rtt, true));
        link.sent(2, 7, 400_000, 510 * MS, true);
        assert!(!link.has_room(rtt, false));
        link.forget(2);
        assert!(link.has_room(rtt, false));
        // A window whose reports never come does not stop the others for good.
        link.sent(2, 8, 900_000, 510 * MS, true);
        assert!(!link.has_room(rtt, false));
        link.forget_all();
        assert!(link.has_room(rtt, false));
        // Reports of unknown frames change nothing.
        link.arrived(3, 1, 0, 1, false);
        assert!(link.has_room(rtt, false));
    }

    #[test]
    fn frames_held_back_by_the_sender_do_not_count() {
        let mut link = LinkRate::default();
        steady(&mut link, 0, 25);
        let before = link.bytes_per_second();
        link.sent(1, 500, 100_000, 510 * MS, false);
        link.arrived(1, 500, 510 * MS, 900 * MS, false);
        assert_eq!(link.bytes_per_second(), before);
    }

    #[test]
    fn frames_the_client_came_to_late_do_not_count() {
        let mut link = LinkRate::default();
        steady(&mut link, 0, 25);
        let before = link.bytes_per_second();
        // Its decoder was 30 ms behind: the frames seem to follow each other that slowly.
        for i in 25..50u64 {
            link.sent(1, i, 100_000, i * 20 * MS, true);
            link.arrived(1, i, i * 30 * MS, i * 30 * MS, true);
            assert!(!link.on_its_way(1, i));
        }
        assert_eq!(link.bytes_per_second(), before);
        assert!(link.has_room(Duration::ZERO, false));
    }

    #[test]
    fn small_frames_in_a_row_count_as_one() {
        // 50 kB every 3 ms over 12.5 MB/s (4 ms each), handed out every 5 ms: each frame seems to
        // take no time at all.
        let mut link = LinkRate::default();
        for i in 0..100u64 {
            link.sent(1, i, 50_000, i * 3 * MS, true);
            let end = ((i + 1) * 4).next_multiple_of(5) * MS + 20 * MS;
            link.arrived(1, i, end, end, false);
        }
        let rate = link.bytes_per_second().unwrap();
        assert!((11e6..14e6).contains(&rate), "{rate}");
    }

    #[test]
    fn a_link_stays_slow_until_it_is_clearly_faster() {
        let mut link = LinkRate::default();
        assert!(!link.is_slow());
        let run = |link: &mut LinkRate, from: u64, bytes: usize| {
            for i in from..from + 40 {
                link.sent(1, i, bytes, i * 20 * MS, true);
                link.arrived(1, i, i * 20 * MS, i * 20 * MS + 8 * MS, false);
            }
        };
        run(&mut link, 0, 150_000);
        assert!(!link.is_slow());
        run(&mut link, 40, 80_000);
        assert!(link.is_slow());
        run(&mut link, 80, 150_000);
        assert!(link.is_slow());
        run(&mut link, 120, 300_000);
        assert!(!link.is_slow());
    }

    #[test]
    fn frames_shrink_at_the_first_sign_of_a_slower_link() {
        let mut link = LinkRate::default();
        steady(&mut link, 0, 25);
        let (rate, budget) = (link.bytes_per_second(), link.frame_budget());
        link.sent(1, 25, 60_000, 600 * MS, true);
        link.arrived(1, 25, 600 * MS, 640 * MS, false);
        assert!(link.frame_budget().unwrap() < budget.unwrap() / 4.0);
        assert!(link.bytes_per_second().unwrap() > rate.unwrap() / 2.0);
    }

    #[test]
    fn impossible_reports_do_not_spoil_the_estimate() {
        const FAR: u64 = 1 << 63;
        for (first_ns, last_ns) in [
            (510 * MS, 509 * MS),
            (0, u64::MAX),
            (510 * MS, FAR),
            (FAR, FAR),
            (FAR - 1, FAR - 1),
            (FAR + 600 * MS, FAR + 600 * MS),
            (u64::MAX, u64::MAX),
            (u64::MAX, 0),
        ] {
            let mut link = LinkRate::default();
            steady(&mut link, 0, 25);
            link.sent(1, 500, 100_000, 510 * MS, true);
            link.arrived(1, 500, first_ns, last_ns, false);
            // The link got slower meanwhile.
            for i in 26..46u64 {
                link.sent(1, i, 50_000, i * 50 * MS, true);
                link.arrived(1, i, i * 50 * MS, i * 50 * MS + 40 * MS, false);
            }
            let rate = link.bytes_per_second().unwrap_or(0.0);
            assert!(
                (1.2e6..1.3e6).contains(&rate),
                "{rate} after {first_ns}..{last_ns}"
            );
        }
    }

    #[test]
    fn less_is_sent_at_the_first_sign_of_a_slower_link() {
        let mut link = LinkRate::default();
        steady(&mut link, 0, 25);
        let rtt = Duration::from_millis(40);
        link.sent(1, 25, 60_000, 600 * MS, true);
        link.sent(1, 26, 200_000, 601 * MS, true);
        assert!(link.has_room(rtt, false));
        link.arrived(1, 25, 600 * MS, 640 * MS, false);
        assert!(!link.has_room(rtt, false));
    }
}
