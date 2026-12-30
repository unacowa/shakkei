//! Writes a window's encoded frames to its QUIC stream, and tells the [`Pacer`] how that went.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use shakkei_proto::{flight, VideoFrameHeader, WindowId, MAX_VIDEO_FRAME_BYTES};
use tokio::sync::watch;
use tracing::warn;

use super::pacing::{Moment, Pacer, PathStats, SentFrame};
use super::{Ended, Layout};

/// An encoded frame on its way to the client.
pub(super) struct OutgoingFrame {
    pub(super) frame: crate::media::EncodedFrame,
    pub(super) layout: Layout,
    pub(super) is_refresh: bool,
    pub(super) is_detail: bool,
    /// Rectangles the frame's damage named; `None` for full damage or an idle refresh.
    pub(super) damage_rects: Option<usize>,
    pub(super) encode_start: Instant,
    pub(super) encode_elapsed: Duration,
    /// Its picture could not be encoded.
    pub(super) lost: bool,
    pub(super) ack_wait_elapsed: Duration,
    pub(super) ack_timed_out: bool,
    pub(super) enc_stats: shakkei_codec::smart_tile::EncodeFrameStats,
}

impl OutgoingFrame {
    /// Wait for the picture still being encoded, if any. Cancel-safe.
    pub(super) async fn finish(&mut self) {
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

fn path_stats(path: &quinn::PathStats) -> PathStats {
    PathStats {
        rtt: path.rtt,
        sent_packets: path.sent_packets,
        lost_packets: path.lost_packets,
        congestion_events: path.congestion_events,
    }
}

/// The sending half of a window's video pipeline.
pub(super) struct VideoSender {
    window_id: WindowId,
    session_start: Instant,
    conn: quinn::Connection,
    stream: quinn::SendStream,
    pub(super) ack_rx: watch::Receiver<u64>,
    limits_rx: watch::Receiver<shakkei_proto::StreamLimits>,
    streaming_limiter: Arc<shakkei_proto::rate_limit::RateLimiter>,
    active_audio_streams: Arc<AtomicUsize>,
    pub(super) pacer: Pacer,
}

impl VideoSender {
    pub(super) fn new(
        window_id: WindowId,
        session_start: Instant,
        settings: &super::VideoSettings,
        conn: quinn::Connection,
        stream: quinn::SendStream,
        ack_rx: watch::Receiver<u64>,
        limits_rx: watch::Receiver<shakkei_proto::StreamLimits>,
        streaming_limiter: Arc<shakkei_proto::rate_limit::RateLimiter>,
        link_rate: Arc<std::sync::Mutex<super::link_rate::LinkRate>>,
        active_audio_streams: Arc<AtomicUsize>,
    ) -> Self {
        let max_quality = limits_rx.borrow().max_video_quality;
        let pacer = Pacer::new(
            window_id,
            session_start,
            settings,
            max_quality,
            link_rate,
            &path_stats(&conn.stats().path),
        );
        Self {
            window_id,
            session_start,
            conn,
            stream,
            ack_rx,
            limits_rx,
            streaming_limiter,
            active_audio_streams,
            pacer,
        }
    }

    pub(super) fn moment(&self) -> Moment {
        Moment {
            now: Instant::now(),
            audio_active: self.active_audio_streams.load(Ordering::Relaxed) > 0,
        }
    }

    pub(super) fn max_quality(&self) -> u8 {
        self.limits_rx.borrow().max_video_quality
    }

    pub(super) fn prune_acked(&mut self) {
        let acked = *self.ack_rx.borrow_and_update();
        self.pacer.acked(acked);
    }

    /// Whether the next frame must wait for earlier ones to arrive.
    pub(super) fn must_wait(&self, resizing: bool, refinement: bool) -> bool {
        self.pacer
            .must_wait(&self.moment(), resizing, refinement, || {
                self.conn.stats().path.rtt
            })
    }

    /// Whether as many frames are underway as may be, or will be with `more`.
    pub(super) fn too_many_frames(&self, resizing: bool, more: usize) -> bool {
        self.pacer
            .too_many_frames(&self.moment(), resizing, more, || {
                self.conn.stats().path.rtt
            })
    }

    /// The flight record gets the frame's way through the server, from the times and numbers
    /// that the log line gets too.
    fn record(
        &self,
        out: &OutgoingFrame,
        send_start: Instant,
        limit_wait: Duration,
        paced: bool,
        quality: u8,
        budget: Option<f64>,
    ) {
        if !flight::recording() {
            return;
        }
        let frame = &out.frame;
        let lane = flight::Lane {
            name: "server window",
            id: self.window_id,
        };
        let id = super::frame_id(self.window_id, frame.pts_ns);
        let encoded = out.encode_start + out.encode_elapsed;
        // A frame of the window has the time it was captured at; what follows it has not.
        if !out.is_refresh && !out.is_detail {
            let captured = self.session_start + Duration::from_nanos(frame.pts_ns);
            // It waits while the frame before is encoded and sent: a row of its own.
            let waiting = flight::Lane {
                name: "server window, waiting",
                id: self.window_id,
            };
            flight::stage(
                waiting,
                c"wait",
                id,
                captured.min(out.encode_start),
                out.encode_start,
                &[
                    ("window", self.window_id),
                    ("pts_ns", frame.pts_ns),
                    ("for_client_us", out.ack_wait_elapsed.as_micros() as u64),
                    ("gave_up", u64::from(out.ack_timed_out)),
                ],
            );
        }
        flight::stage(
            lane,
            c"encode",
            id,
            out.encode_start,
            encoded,
            &[
                ("window", self.window_id),
                ("pts_ns", frame.pts_ns),
                ("width", u64::from(frame.width)),
                ("height", u64::from(frame.height)),
                ("dirty_tiles", frame.dirty_tiles as u64),
                ("refresh", u64::from(out.is_refresh)),
                ("detail", u64::from(out.is_detail)),
            ],
        );
        flight::stage(
            lane,
            c"send",
            id,
            send_start.checked_sub(limit_wait).unwrap_or(send_start),
            Instant::now(),
            &[
                ("window", self.window_id),
                ("pts_ns", frame.pts_ns),
                ("bytes", frame.data.len() as u64),
                ("lossy", u64::from(frame.used_lossy)),
                ("quality", u64::from(quality)),
                ("budget", budget.unwrap_or(0.0) as u64),
                ("in_pieces", u64::from(paced)),
                ("rate_limit_us", limit_wait.as_micros() as u64),
            ],
        );
    }

    /// Write a frame to the window's QUIC stream and adapt DCT quality dynamically.
    pub(super) async fn send(&mut self, mut out: OutgoingFrame) -> Result<(), Ended> {
        out.finish().await;
        let frame = &out.frame;
        if out.lost {
            // The encoder follows up with a keyframe.
            warn!(
                window_id = self.window_id,
                "dropping a frame whose picture failed"
            );
            return Ok(());
        }
        let before = self.moment();
        let audio_active = before.audio_active;
        let recently_congested = self.pacer.recently_congested(&before);
        let live_stats = self.conn.stats().path;
        let Ok(payload_len) = u32::try_from(frame.data.len()) else {
            warn!(
                window_id = self.window_id,
                bytes = frame.data.len(),
                "encoded video frame exceeds u32::MAX; dropping"
            );
            return Ok(());
        };
        if frame.data.len() > MAX_VIDEO_FRAME_BYTES {
            warn!(
                window_id = self.window_id,
                bytes = frame.data.len(),
                max = MAX_VIDEO_FRAME_BYTES,
                "encoded video frame exceeds MAX_VIDEO_FRAME_BYTES; dropping"
            );
            return Ok(());
        }
        let hdr = VideoFrameHeader {
            pts_ns: frame.pts_ns,
            width: frame.width,
            height: frame.height,
            logical_width: out.layout.logical_width,
            logical_height: out.layout.logical_height,
            geometry: out.layout.geometry,
            input_bounds: out.layout.input_bounds,
            opaque: out.layout.opaque,
            is_keyframe: frame.is_keyframe,
            stats: shakkei_proto::FrameStats {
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
        // When audio is playing over a recently congested link, spread medium/large frames
        // (> 24 KiB) into 16 KiB slices every 6ms so Quinn's audio datagrams interleave cleanly
        // instead of getting dropped in a single burst over weak Wi-Fi.
        let pace = (audio_active && recently_congested && frame.data.len() > 24 * 1024)
            .then_some((16 * 1024, Duration::from_millis(6)));
        let budget = self.pacer.sending(
            &Moment {
                now: send_start,
                audio_active,
            },
            pace.is_some(),
            frame.pts_ns,
            frame.data.len(),
        );
        if let Err(err) =
            shakkei_proto::write_video_frame_paced(&mut self.stream, &hdr, &frame.data, pace).await
        {
            warn!(window_id = self.window_id, error = %err, "failed to write video frame");
            return Err(Ended);
        }
        let send_elapsed = if pace.is_some() {
            limit_wait
        } else {
            limit_wait + send_start.elapsed()
        };
        let path = self.conn.stats().path;
        let quality = self.pacer.quality();
        let report = self.pacer.sent(
            &Moment {
                now: Instant::now(),
                audio_active,
            },
            &path_stats(&path),
            SentFrame {
                pts_ns: hdr.pts_ns,
                bytes: frame.data.len(),
                used_lossy: frame.used_lossy,
                is_refresh: out.is_refresh,
                ack_timed_out: out.ack_timed_out,
                budget,
                congested: recently_congested,
                max_quality: self.max_quality(),
            },
        );
        self.record(
            &out,
            send_start,
            limit_wait,
            pace.is_some(),
            quality,
            budget,
        );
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
            quality,
            bytes = frame.data.len(),
            net_rtt_ms = path.rtt.as_millis() as u64,
            net_q_ms = report.net_queue_delay.as_millis() as u64,
            lost = report.delta_lost,
            ce = report.delta_ce,
            ack_wait_ms = out.ack_wait_elapsed.as_millis() as u64,
            encode_ms = out.encode_elapsed.as_millis() as u64,
            send_ms = send_elapsed.as_millis() as u64,
            start_ns = send_start.duration_since(self.session_start).as_nanos() as u64,
            bbr_bps = self.conn.congestion_state().metrics().pacing_rate,
            cwnd = path.cwnd,
            budget = budget.unwrap_or(0.0) as u64,
            "sent video frame"
        );
        self.prune_acked();
        Ok(())
    }
}
