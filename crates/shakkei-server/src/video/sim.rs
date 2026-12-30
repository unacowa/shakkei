//! The decisions of a window's video against a made-up network and client, on a made-up clock:
//! no QUIC, no tokio, and the same result every time.
//!
//! The link is a queue that empties at a given rate, behind a delay with some jitter. What QUIC
//! knows of a round trip, it knows once the acknowledgement is back. The
//! client reads a frame, hands it to its decoder and reads the next one meanwhile, as far ahead
//! as `Client::reads_ahead` allows; the decoder takes `decode` seconds for each frame. A new
//! picture of the window is there every 60th of a second, and its size doubles every 16 steps
//! of quality.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::link_rate::LinkRate;
use super::pacing::{Moment, Pacer, PathStats, SentFrame};
use super::{VideoSettings, FRAME_ACK_TIMEOUT};

const FRAME: f64 = 1.0 / 60.0;
const ENCODE: f64 = 0.004;
const MAX_QUALITY: u8 = 90;
const MBIT: f64 = 1e6 / 8.0;

/// A value that changes at given times: `(from when in seconds, value)`.
type Schedule = Vec<(f64, f64)>;

fn at(schedule: &Schedule, t: f64) -> f64 {
    let mut value = schedule[0].1;
    for &(from, v) in schedule {
        if from <= t {
            value = v;
        }
    }
    value
}

struct Net {
    /// Bytes per second.
    rate: Schedule,
    /// Seconds there and back.
    round_trip: Schedule,
    /// When the last byte so far reached the client: a shorter path does not reorder them.
    delivered: f64,
    /// The round trips of frames, by when their acknowledgements are back.
    acks: VecDeque<(f64, f64)>,
    /// The round trip that the latest acknowledgements showed.
    rtt: f64,
    /// The most a byte is late, on top of the delay.
    jitter: f64,
    busy_until: f64,
    seed: u32,
}

impl Net {
    fn late(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        f64::from(self.seed >> 16 & 0xff) / 255.0 * self.jitter
    }

    /// When the first and the last byte of a frame sent at `t` reach the client.
    fn carry(&mut self, t: f64, bytes: usize) -> (f64, f64) {
        let start = t.max(self.busy_until);
        self.busy_until = start + bytes as f64 / at(&self.rate, start);
        let there = at(&self.round_trip, t) / 2.0;
        let first = (start + there + self.late()).max(self.delivered);
        let last = (self.busy_until + there + self.late()).max(first);
        self.delivered = last;
        // Half of a frame's packets wait behind the other half.
        let rtt = at(&self.round_trip, t) + (start + self.busy_until) / 2.0 - t + self.late();
        self.acks.push_back((t + rtt, rtt));
        (first, last)
    }

    /// How long the client's answers take.
    fn back(&self, t: f64) -> f64 {
        at(&self.round_trip, t) / 2.0
    }

    fn queue(&self, t: f64) -> f64 {
        (self.busy_until - t).max(0.0)
    }

    /// As a sender that knows the link's rate would set it (BBR: twice what a round trip holds).
    fn cwnd(&self, t: f64) -> u64 {
        ((2.0 * at(&self.rate, t) * at(&self.round_trip, t)) as u64).max(45_000)
    }

    fn path(&mut self, t: f64) -> PathStats {
        while let Some(&(_, rtt)) = self.acks.front().filter(|ack| ack.0 <= t) {
            self.acks.pop_front();
            self.rtt = rtt;
        }
        PathStats {
            rtt: Duration::from_secs_f64(self.rtt),
            sent_packets: 0,
            lost_packets: 0,
            congestion_events: 0,
        }
    }
}

struct Client {
    /// Seconds to decode a frame.
    decode: Schedule,
    /// Frames the receiver may hold for the decoder before it stops reading.
    reads_ahead: usize,
    reader_free: f64,
    reader_waited: bool,
    /// Frames it came to late without saying so.
    unnoticed: u32,
    /// When the decoder took each of the last frames from the receiver.
    taken: VecDeque<f64>,
    decoded: f64,
}

/// What the client tells the server about a frame, and when it does.
struct Answer {
    first: f64,
    last: f64,
    /// The receiver came to the frame late: it had to wait for the decoder with the one before.
    late: bool,
    decoded: f64,
}

impl Client {
    fn receive(&mut self, (arrived, last): (f64, f64)) -> Answer {
        let first = arrived.max(self.reader_free);
        let last = last.max(first);
        // The receiver hands the frame over once the decoder took the one `reads_ahead` before.
        let room = if self.taken.len() >= self.reads_ahead {
            self.taken[self.taken.len() - self.reads_ahead]
        } else {
            0.0
        };
        let late = std::mem::replace(&mut self.reader_waited, room > last);
        if arrived < self.reader_free - 1e-9 && !late {
            self.unnoticed += 1;
        }
        self.reader_free = last.max(room);
        let start = self.reader_free.max(self.decoded);
        self.taken.push_back(start);
        if self.taken.len() > 64 {
            self.taken.pop_front();
        }
        self.decoded = start + at(&self.decode, start);
        Answer {
            first,
            last,
            late,
            decoded: self.decoded,
        }
    }
}

enum Event {
    Arrived {
        pts_ns: u64,
        first: f64,
        last: f64,
        late: bool,
    },
    Decoded {
        pts_ns: u64,
    },
}

#[derive(Clone, Copy)]
struct Sent {
    /// The full picture of the frame before, which is not another frame to the user.
    detail: bool,
    /// What the link was thought to carry in a frame's time, in bytes.
    budget: f64,
    t: f64,
    quality: u8,
    queue: f64,
    /// Seconds from sending it until the client decoded it.
    shown_after: f64,
}

struct Sim {
    net: Net,
    client: Client,
    /// Bytes of a frame at `MAX_QUALITY`.
    frame_bytes: f64,
    /// Every frame is a preview, followed at once by its full picture, as in a fast scroll.
    previews: bool,
    /// The window changes for so many seconds, then rests for so many, and so on.
    scroll: Option<(f64, f64)>,
    /// Pieces of exact pixels that follow when the window rests.
    refinements: u32,
    /// The frames are not lossy: their size does not follow the quality.
    lossless: bool,
    /// Sound plays all the time.
    audio: bool,
    /// For each pause, the seconds from the last frame until the exact pixels were decoded.
    refined_after: Vec<f64>,
}

fn ns(t: f64) -> u64 {
    (t * 1e9) as u64
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Frame,
    /// The full picture of the frame before.
    Detail,
    /// Exact pixels for a window that stopped changing.
    Refresh,
}

/// A window gets its exact pixels this long after it stopped changing, in pieces of this size
/// that each take this long to make.
const REFINE_AFTER: f64 = 0.035;
const REFINEMENT_BYTES: f64 = 50e3;
const REFINEMENT_ENCODE: f64 = 0.003;

impl Sim {
    /// Whether the window changes at `t`.
    fn moves(&self, t: f64) -> bool {
        self.scroll
            .is_none_or(|(on, off)| t.rem_euclid(on + off) < on - 1e-9)
    }

    /// When it changes next, seen from a pause.
    fn moves_again(&self, t: f64) -> f64 {
        let Some((on, off)) = self.scroll else {
            return t;
        };
        ((t / (on + off)).floor() + 1.0) * (on + off)
    }

    fn new(rate: Schedule, round_trip_ms: f64) -> Self {
        Self {
            net: Net {
                rate,
                round_trip: vec![(0.0, round_trip_ms / 1e3)],
                delivered: 0.0,
                acks: VecDeque::new(),
                rtt: round_trip_ms / 1e3,
                jitter: 0.0,
                busy_until: 0.0,
                seed: 1,
            },
            client: Client {
                decode: vec![(0.0, 0.005)],
                reads_ahead: 16,
                reader_free: 0.0,
                reader_waited: false,
                unnoticed: 0,
                taken: VecDeque::new(),
                decoded: 0.0,
            },
            frame_bytes: 250e3,
            previews: false,
            scroll: None,
            refinements: 0,
            lossless: false,
            audio: false,
            refined_after: Vec::new(),
        }
    }

    /// Show a window that changes with every frame for `seconds`.
    fn run(&mut self, seconds: f64) -> Vec<Sent> {
        /// The client's clock differs from the server's.
        const CLIENT_CLOCK: f64 = 7.0;
        let epoch = Instant::now();
        let instant = |t: f64| epoch + Duration::from_secs_f64(t);
        let settings = VideoSettings::from(&shakkei_proto::config::Config::DEFAULT.performance);
        let link_rate = Arc::new(Mutex::new(LinkRate::default()));
        let mut pacer = Pacer::new(
            1,
            epoch,
            &settings,
            MAX_QUALITY,
            Arc::clone(&link_rate),
            &self.net.path(0.0),
        );
        let mut events: Vec<(f64, Event)> = Vec::new();
        let mut sent = Vec::new();
        let (mut t, mut last_frame, mut last_sent_at) = (0.0f64, -1i64, 0.0f64);
        let mut wait_from: Option<f64> = None;
        let mut ack_timed_out = false;
        let mut detail = false;
        let mut refinements_left = 0u32;
        // Far more steps than any run takes: a mistake here must fail, not hang.
        let mut steps_left = 200_000u32;
        while t < seconds {
            steps_left = steps_left
                .checked_sub(1)
                .expect("the simulation does not advance");
            // What the client said by now.
            events.sort_by(|a, b| a.0.total_cmp(&b.0));
            let due = events.partition_point(|e| e.0 <= t);
            for (_, event) in events.drain(..due) {
                match event {
                    Event::Arrived {
                        pts_ns,
                        first,
                        last,
                        late,
                    } => link_rate.lock().unwrap().arrived(
                        1,
                        pts_ns,
                        ns(first + CLIENT_CLOCK),
                        ns(last + CLIENT_CLOCK),
                        late,
                    ),
                    Event::Decoded { pts_ns } => pacer.acked(pts_ns),
                }
            }
            // What to send next, if anything.
            // Rounding must not put the start of a frame before itself.
            let newest = (t / FRAME + 1e-6).floor() as i64;
            let kind = if detail {
                Kind::Detail
            } else if self.moves(t) && newest > last_frame {
                Kind::Frame
            } else if !self.moves(t) && refinements_left > 0 {
                if t < last_sent_at + REFINE_AFTER {
                    t = last_sent_at + REFINE_AFTER;
                    continue;
                }
                Kind::Refresh
            } else {
                let next_frame = (last_frame.max(newest) + 1) as f64 * FRAME;
                // From the last frame of a scroll into the pause, then to the next scroll.
                t = if self.moves(t) {
                    next_frame
                } else {
                    self.moves_again(t)
                };
                continue;
            };
            let audio_active = self.audio;
            let moment = |t: f64| Moment {
                now: instant(t),
                audio_active,
            };
            let rtt = self.net.path(t).rtt;
            // The full picture of a preview does not wait.
            if kind != Kind::Detail
                && pacer.must_wait(&moment(t), false, kind == Kind::Refresh, || rtt)
            {
                let from = *wait_from.get_or_insert(t);
                let give_up = from + FRAME_ACK_TIMEOUT.as_secs_f64();
                match events.first() {
                    Some(next) if next.0 <= give_up => t = next.0,
                    _ => {
                        t = give_up;
                        wait_from = None;
                        ack_timed_out = true;
                        pacer.ack_overdue();
                    }
                }
                continue;
            }
            wait_from = None;
            if kind == Kind::Frame {
                let idle = Duration::from_secs_f64(t - last_sent_at);
                pacer.rested(&moment(t), idle, MAX_QUALITY);
            }
            let quality = pacer.quality();
            let steps = f64::from(MAX_QUALITY) - f64::from(quality);
            let bytes = if self.lossless {
                self.frame_bytes
            } else {
                self.frame_bytes / 2f64.powf(steps / 16.0)
            };
            let (bytes, encode) = match kind {
                Kind::Frame => {
                    last_frame = newest;
                    last_sent_at = t;
                    detail = self.previews;
                    refinements_left = self.refinements;
                    // A preview and its full picture share the bytes of a frame.
                    (bytes * if self.previews { 0.25 } else { 1.0 }, ENCODE)
                }
                Kind::Detail => {
                    detail = false;
                    (bytes * 0.75, ENCODE)
                }
                Kind::Refresh => {
                    refinements_left -= 1;
                    (REFINEMENT_BYTES, REFINEMENT_ENCODE)
                }
            };
            let bytes = bytes as usize;
            t += encode;
            let pts_ns = ns(t);
            let congested = pacer.recently_congested(&moment(t));
            let cwnd = self.net.cwnd(t);
            let budget = pacer.sending(&moment(t), false, pts_ns, bytes);
            let answer = self.client.receive(self.net.carry(t, bytes));
            if kind == Kind::Refresh && refinements_left == 0 {
                self.refined_after.push(answer.decoded - last_sent_at);
            }
            events.push((
                answer.last + self.net.back(answer.last),
                Event::Arrived {
                    pts_ns,
                    first: answer.first,
                    last: answer.last,
                    late: answer.late,
                },
            ));
            events.push((
                answer.decoded + self.net.back(answer.decoded),
                Event::Decoded { pts_ns },
            ));
            // What does not fit the congestion window is written as fast as the link takes it.
            let blocked = bytes.saturating_sub(cwnd as usize) as f64 / at(&self.net.rate, t);
            if kind != Kind::Refresh {
                sent.push(Sent {
                    detail: kind == Kind::Detail,
                    budget: budget.unwrap_or(0.0),
                    t,
                    quality,
                    queue: self.net.queue(t),
                    shown_after: answer.decoded - t,
                });
            }
            t += blocked;
            pacer.sent(
                &moment(t),
                &self.net.path(t),
                SentFrame {
                    pts_ns,
                    bytes,
                    used_lossy: kind != Kind::Refresh && !self.lossless,
                    is_refresh: kind == Kind::Refresh,
                    ack_timed_out,
                    budget,
                    congested,
                    max_quality: MAX_QUALITY,
                },
            );
            ack_timed_out = false;
        }
        sent
    }
}

/// The frames sent from `from` seconds on.
fn since(sent: &[Sent], from: f64) -> Vec<Sent> {
    sent.iter().copied().filter(|s| s.t >= from).collect()
}

fn lowest_quality(sent: &[Sent]) -> u8 {
    sent.iter().map(|s| s.quality).min().unwrap_or(0)
}

fn median_quality(sent: &[Sent]) -> u8 {
    let mut qualities: Vec<u8> = sent.iter().map(|s| s.quality).collect();
    qualities.sort_unstable();
    qualities.get(qualities.len() / 2).copied().unwrap_or(0)
}

fn longest_queue_ms(sent: &[Sent]) -> f64 {
    sent.iter().map(|s| s.queue).fold(0.0, f64::max) * 1e3
}

fn per_second(sent: &[Sent], seconds: f64) -> f64 {
    sent.iter().filter(|s| !s.detail).count() as f64 / seconds
}

fn slowest_shown_ms(sent: &[Sent]) -> f64 {
    sent.iter().map(|s| s.shown_after).fold(0.0, f64::max) * 1e3
}

/// For looking at a run: `cargo test -p shakkei-server sim -- --nocapture`. For each second:
/// quality, frames, longest queue in the network, slowest frame from sent to decoded, and
/// the lowest estimate of what the link carries in a frame's time.
fn show(name: &str, sent: &[Sent], seconds: f64) {
    let mut line = format!("{name}:");
    for second in 0..seconds as usize {
        let part: Vec<Sent> = sent
            .iter()
            .copied()
            .filter(|s| s.t as usize == second)
            .collect();
        if part.is_empty() {
            line += " [-]";
            continue;
        }
        line += &format!(
            " [q{} {}fps {:.0}ms {:.0}ms {:.0}kB]",
            median_quality(&part),
            per_second(&part, 1.0),
            longest_queue_ms(&part),
            slowest_shown_ms(&part),
            part.iter().map(|s| s.budget).fold(f64::MAX, f64::min) / 1e3
        );
    }
    println!("{line}");
}

#[test]
fn a_fast_link_gets_the_best_quality() {
    let mut sim = Sim::new(vec![(0.0, 1000.0 * MBIT)], 2.0);
    let sent = sim.run(5.0);
    show("fast", &sent, 5.0);
    let late = since(&sent, 2.0);
    assert_eq!(lowest_quality(&late), MAX_QUALITY);
    assert!(per_second(&late, 3.0) > 55.0);
}

#[test]
fn uneven_delays_on_a_fast_link_cost_no_quality() {
    let mut sim = Sim::new(vec![(0.0, 1000.0 * MBIT)], 20.0);
    sim.net.jitter = 0.004;
    let sent = sim.run(5.0);
    show("jitter", &sent, 5.0);
    let late = since(&sent, 2.0);
    assert!(median_quality(&late) >= MAX_QUALITY - 2);
    assert!(per_second(&late, 3.0) > 55.0);
}

#[test]
fn a_slow_link_gets_coarser_frames_and_no_queue() {
    let mut sim = Sim::new(vec![(0.0, 20.0 * MBIT)], 40.0);
    let sent = sim.run(8.0);
    show("slow", &sent, 8.0);
    let late = since(&sent, 3.0);
    assert!(median_quality(&late) < 70);
    assert!(longest_queue_ms(&late) < 50.0);
    assert!(slowest_shown_ms(&late) < 100.0);
    assert!(per_second(&late, 5.0) > 40.0);
}

#[test]
fn a_link_that_gets_slower_is_noticed() {
    let mut sim = Sim::new(vec![(0.0, 1000.0 * MBIT), (3.0, 20.0 * MBIT)], 40.0);
    let sent = sim.run(8.0);
    show("slower", &sent, 8.0);
    let late = since(&sent, 5.0);
    assert!(median_quality(&late) < 70);
    assert!(longest_queue_ms(&late) < 50.0);
}

#[test]
fn quality_returns_when_the_link_recovers() {
    let mut sim = Sim::new(vec![(0.0, 20.0 * MBIT), (4.0, 1000.0 * MBIT)], 40.0);
    let sent = sim.run(8.0);
    show("recovers", &sent, 8.0);
    assert!(median_quality(&since(&sent, 3.0)[..30]) < 70);
    assert_eq!(lowest_quality(&since(&sent, 6.0)), MAX_QUALITY);
}

/// A page scrolled for 1.8 s and left alone for 1.7 s, over a network in the same building.
fn scrolled_page() -> Sim {
    let mut sim = Sim::new(vec![(0.0, 1000.0 * MBIT)], 0.5);
    sim.scroll = Some((1.8, 1.7));
    sim.refinements = 40;
    sim
}

#[test]
fn a_page_scrolled_now_and_then_keeps_its_quality() {
    let mut sim = scrolled_page();
    let sent = sim.run(11.0);
    show("scrolled", &sent, 11.0);
    assert_eq!(lowest_quality(&since(&sent, 3.0)), MAX_QUALITY);
}

#[test]
fn a_client_that_decodes_slowly_for_a_while_gets_the_quality_back() {
    let mut sim = scrolled_page();
    sim.client.decode = vec![(0.0, 0.004), (1.0, 0.012), (5.5, 0.004)];
    let sent = sim.run(14.5);
    show("slow decoder for a while", &sent, 14.5);
    // The second scroll after the client is fast again.
    assert_eq!(lowest_quality(&since(&sent, 10.5)), MAX_QUALITY);
}

#[test]
fn a_client_that_decodes_slowly_keeps_the_quality_of_a_fast_link() {
    let mut sim = scrolled_page();
    sim.client.decode = vec![(0.0, 0.012)];
    let sent = sim.run(11.0);
    show("slow decoder", &sent, 11.0);
    let late = since(&sent, 3.0);
    assert!(median_quality(&late) >= MAX_QUALITY - 2);
    assert!(lowest_quality(&late) >= 84);
}

#[test]
fn a_client_that_stops_reading_is_not_a_slow_link() {
    // So far behind, or reading so little ahead, that frames wait for the receiver.
    for (decode, reads_ahead) in [(0.030, 16), (0.012, 1)] {
        let mut sim = scrolled_page();
        sim.client.decode = vec![(0.0, decode)];
        sim.client.reads_ahead = reads_ahead;
        let sent = sim.run(11.0);
        show("receiver waits", &sent, 11.0);
        let late = since(&sent, 3.0);
        assert!(median_quality(&late) >= MAX_QUALITY - 2);
        assert!(lowest_quality(&late) >= 84);
    }
}

#[test]
fn a_slow_link_keeps_its_quality_over_pauses() {
    let mut sim = Sim::new(vec![(0.0, 20.0 * MBIT)], 40.0);
    sim.scroll = Some((1.8, 1.7));
    sim.refinements = 40;
    let sent = sim.run(11.0);
    show("slow, scrolled", &sent, 11.0);
    let late = since(&sent, 3.0);
    // A frame as good as on a fast link after each pause would take 77 ms to get through.
    assert!(median_quality(&late) < 70);
    assert!(longest_queue_ms(&late) < 50.0);
    assert!(slowest_shown_ms(&late) < 100.0);
}

#[test]
fn a_window_that_moves_again_does_not_wait_behind_its_exact_pixels() {
    // A client that takes 12 ms for a frame, and a page that rests for a quarter of a second
    // only: its 40 pieces of exact pixels take half a second to decode.
    let mut sim = Sim::new(vec![(0.0, 1000.0 * MBIT)], 0.5);
    sim.scroll = Some((1.0, 0.25));
    sim.refinements = 40;
    sim.client.decode = vec![(0.0, 0.012)];
    let sent = sim.run(8.0);
    show("moves again", &sent, 8.0);
    let late = since(&sent, 2.0);
    assert_eq!(lowest_quality(&late), MAX_QUALITY);
    assert!(slowest_shown_ms(&late) < 60.0);
}

#[test]
fn a_long_round_trip_keeps_the_frame_rate() {
    let mut sim = Sim::new(vec![(0.0, 200.0 * MBIT)], 100.0);
    let sent = sim.run(6.0);
    show("far", &sent, 6.0);
    let late = since(&sent, 2.0);
    assert!(per_second(&late, 4.0) > 55.0);
    assert!(longest_queue_ms(&late) < 50.0);
}

#[test]
fn exact_pixels_of_a_resting_window_come_quickly() {
    // As fast as the client decodes them (40 pieces of 4 ms after 35 ms), near and far.
    for (round_trip_ms, at_most) in [(0.5, 0.21), (100.0, 0.26)] {
        let mut sim = Sim::new(vec![(0.0, 1000.0 * MBIT)], round_trip_ms);
        sim.scroll = Some((1.8, 1.7));
        sim.refinements = 40;
        sim.client.decode = vec![(0.0, 0.004)];
        sim.run(8.0);
        assert_eq!(sim.refined_after.len(), 2);
        assert!(sim.refined_after.iter().all(|&after| after < at_most));
    }
}

#[test]
fn a_receiver_that_falls_behind_says_so() {
    for (decode, reads_ahead) in [(0.030, 16), (0.012, 1), (0.012, 16)] {
        let mut sim = scrolled_page();
        sim.client.decode = vec![(0.0, decode)];
        sim.client.reads_ahead = reads_ahead;
        let sent = sim.run(11.0);
        assert_eq!(sim.client.unnoticed, 0);
        // What a link of 1 Gbit/s carries in a frame's time, and no more.
        assert!(sent.iter().all(|s| s.budget < 2e6));
    }
}

#[test]
fn frames_that_do_not_follow_the_quality_do_not_queue() {
    let mut sim = Sim::new(vec![(0.0, 20.0 * MBIT)], 40.0);
    sim.frame_bytes = 100e3;
    sim.lossless = true;
    let sent = sim.run(6.0);
    show("lossless", &sent, 6.0);
    let late = since(&sent, 2.0);
    assert!(longest_queue_ms(&late) < 50.0);
    assert!(per_second(&late, 4.0) > 20.0);
}

fn before(sent: &[Sent], until: f64) -> Vec<Sent> {
    sent.iter().copied().filter(|s| s.t < until).collect()
}

#[test]
fn little_queues_before_the_rate_of_a_slow_link_is_known() {
    // (Mbit/s, round trip in ms, bytes of a frame, lossless, the longest queue allowed in ms)
    // The first frame is as large as on a fast link: 193 kB take 771 ms at 2 Mbit/s. The next
    // waits until that one arrived, so nothing adds to it, and frames that the quality cannot
    // shrink do not pile up.
    for (mbit, round_trip_ms, bytes, lossless, at_most) in [
        (2.0, 100.0, 250e3, false, 775.0),
        (5.0, 60.0, 250e3, false, 310.0),
        (20.0, 40.0, 250e3, false, 80.0),
        (2.0, 100.0, 3e3, false, 15.0),
        (20.0, 40.0, 100e3, true, 70.0),
        (2.0, 100.0, 30e3, true, 240.0),
    ] {
        let mut sim = Sim::new(vec![(0.0, mbit * MBIT)], round_trip_ms);
        sim.frame_bytes = bytes;
        sim.lossless = lossless;
        let sent = sim.run(6.0);
        show("start", &sent, 6.0);
        assert!(longest_queue_ms(&before(&sent, 2.0)) < at_most);
        assert!(longest_queue_ms(&since(&sent, 2.0)) < at_most.min(140.0));
    }
}

#[test]
fn a_path_that_gets_longer_is_used_in_full() {
    // From Wi-Fi to a phone's network under a VPN: the connection stays, its delay does not.
    for (mbit, audio) in [(1000.0, false), (20.0, false), (1000.0, true), (20.0, true)] {
        for (from_ms, to_ms) in [(2.0, 60.0), (60.0, 2.0)] {
            let mut sim = Sim::new(vec![(0.0, mbit * MBIT)], from_ms);
            sim.net.round_trip = vec![(0.0, from_ms / 1e3), (4.0, to_ms / 1e3)];
            sim.audio = audio;
            let sent = sim.run(30.0);
            show("path changes", &sent, 30.0);
            let late = since(&sent, 16.0);
            assert!(per_second(&late, 14.0) > 58.0);
            assert!(longest_queue_ms(&late) < 50.0);
        }
    }
}

#[test]
fn a_queue_of_its_own_frames_is_not_taken_for_a_longer_path() {
    // Two minutes without a rest, on links that the frames fill.
    for (mbit, round_trip_ms, jitter, at_most) in [
        (2.0, 20.0, 0.0, 160.0),
        (2.0, 60.0, 0.004, 180.0),
        (5.0, 20.0, 0.0, 80.0),
        (5.0, 60.0, 0.004, 105.0),
        (20.0, 20.0, 0.004, 50.0),
        (20.0, 60.0, 0.0, 55.0),
    ] {
        let mut sim = Sim::new(vec![(0.0, mbit * MBIT)], round_trip_ms);
        sim.net.jitter = jitter;
        let sent = sim.run(120.0);
        let early = before(&since(&sent, 5.0), 35.0);
        let late = since(&sent, 90.0);
        println!(
            "{mbit} Mbit/s, {round_trip_ms} ms: {:.0} ms, then {:.0} ms",
            slowest_shown_ms(&early),
            slowest_shown_ms(&late)
        );
        assert!(slowest_shown_ms(&late) < slowest_shown_ms(&early) + 15.0);
        assert!(slowest_shown_ms(&late) < at_most);
    }
}

#[test]
fn waiting_for_the_first_frames_costs_little() {
    // Near and far, with frames as on a fast link and with small ones on a slow link: frames
    // in the first second.
    for (mbit, round_trip_ms, bytes, at_least) in [
        (1000.0, 2.0, 250e3, 60),
        (1000.0, 60.0, 250e3, 57),
        (200.0, 60.0, 250e3, 56),
        (2.0, 100.0, 3e3, 60),
    ] {
        let mut sim = Sim::new(vec![(0.0, mbit * MBIT)], round_trip_ms);
        sim.frame_bytes = bytes;
        let sent = sim.run(2.0);
        assert!(before(&sent, 1.0).len() >= at_least);
    }
}
