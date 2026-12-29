//! How good the pictures of a window may be: the quality of its lossy frames, from what the
//! network showed when the frames before were sent.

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

use std::time::Duration;

use super::VideoSettings;

const CEILING_PROBE_STREAK: u32 = 15;
const CEILING_PROBE_STREAK_AUDIO: u32 = 45;

#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoQualityState {
    pub(crate) quality: u8,
    pub(crate) quality_ceiling: u8,
    clean_lossy_streak: u32,
    backpressure_streak: u8,
    /// Exponential probe backoff (`0..=2` -> 45/90/180 frames) while audio is active so
    /// video stays at a stable rate instead of repeatedly probing into packet loss.
    audio_probe_backoff: u8,
    min_quality: u8,
    start_quality: u8,
}

impl VideoQualityState {
    pub(crate) fn new(settings: &VideoSettings, max_quality: u8) -> Self {
        let max_q = max_quality.clamp(settings.min_quality, 95);
        Self {
            quality: settings.start_quality.min(max_q),
            quality_ceiling: max_q,
            clean_lossy_streak: 0,
            backpressure_streak: 0,
            audio_probe_backoff: 0,
            min_quality: settings.min_quality,
            start_quality: settings.start_quality,
        }
    }

    fn limit(&self, max_quality: u8) -> u8 {
        max_quality.clamp(self.min_quality, 95)
    }

    pub(crate) fn apply_max_quality(&mut self, max_quality: u8) {
        let max_q = self.limit(max_quality);
        self.quality_ceiling = self.quality_ceiling.min(max_q);
        self.quality = self.quality.min(max_q);
    }

    /// The window changes again after a pause: a past burst must not leave it coarse.
    /// `keep_ceiling` holds on to what the link was seen to carry.
    pub(crate) fn rested(&mut self, max_quality: u8, keep_ceiling: bool) {
        if !keep_ceiling {
            self.quality_ceiling = self.limit(max_quality);
        }
        self.quality = self
            .quality
            .max(self.start_quality.min(self.quality_ceiling))
            .min(self.quality_ceiling);
        self.clean_lossy_streak = 0;
        self.backpressure_streak = 0;
    }

    /// The window got its exact pixels. `raise`: nothing stood in their way.
    pub(crate) fn refined(&mut self, max_quality: u8, raise: bool) {
        let max_q = self.limit(max_quality);
        self.quality_ceiling = self.quality_ceiling.saturating_add(12).min(max_q);
        if raise {
            self.quality = self.quality.saturating_add(20).min(self.quality_ceiling);
        }
    }

    /// Link-agnostic adaptive DCT quality controller driven by QUIC transport signals
    /// (`net_queue_delay`, packet loss, ECN/congestion events, and send-stream backpressure)
    /// rather than post-decode `FrameAck` latency, so decode-bound frames on loopback,
    /// 1 Gbps Ethernet, or Wi-Fi 6 pace frame rate via `MAX_IN_FLIGHT_FRAMES` instead of
    /// dropping resolution. Tightens queueing thresholds and slows ceiling probing while
    /// audio playback is active so video bursts never starve 20ms Opus audio on weak Wi-Fi.
    /// Returns `true` when a congestion cut occurred.
    pub(crate) fn step(&mut self, input: VideoQualityInput) -> bool {
        let max_q = self.limit(input.max_quality);
        self.apply_max_quality(max_q);
        if let Some(fits) = input.fits {
            // The rate says what the next frame can be. It needs no guessing from delays, which a
            // mobile link varies without being full.
            if input.ack_timed_out || input.delta_lost >= 3 {
                self.quality = self.quality.saturating_sub(14).max(self.min_quality);
                return true;
            }
            if input.used_lossy {
                /// Quality that doubles the size of a frame: six steps of the H.264 quantizer.
                const DOUBLE: f64 = 18.0;
                /// Grow slowly: the next frame may change more than this one.
                const MOST_UP: f64 = 4.0;
                let step = (fits.max(1e-3).log2() * DOUBLE).min(MOST_UP);
                let quality = (f64::from(self.quality) + step).round();
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to the range of the quality"
                )]
                let quality = quality.clamp(self.min_quality.into(), max_q.into()) as u8;
                self.quality = quality;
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
            self.backpressure_streak = self.backpressure_streak.saturating_add(1);
        } else {
            self.backpressure_streak = 0;
        }

        if input.ack_timed_out
            || input.send_elapsed > hard_send
            || input.net_queue_delay > hard_q
            || input.delta_lost >= 3
        {
            self.quality_ceiling = self.quality.saturating_sub(6).max(self.min_quality);
            self.quality = self.quality.saturating_sub(14).max(self.min_quality);
            self.clean_lossy_streak = 0;
            self.backpressure_streak = 0;
            if input.audio_active {
                self.audio_probe_backoff = self.audio_probe_backoff.saturating_add(1).min(2);
            }
            return true;
        }
        if input.send_elapsed > med_send
            || input.net_queue_delay > med_q
            || input.delta_lost > 0
            || input.delta_ce > 0
        {
            self.quality_ceiling = self.quality.saturating_sub(3).max(self.min_quality);
            self.quality = self.quality.saturating_sub(8).max(self.min_quality);
            self.clean_lossy_streak = 0;
            self.backpressure_streak = 0;
            if input.audio_active {
                self.audio_probe_backoff = self.audio_probe_backoff.saturating_add(1).min(2);
            }
            return true;
        }
        if input.used_lossy && self.backpressure_streak >= 3 {
            self.quality_ceiling = self.quality.saturating_sub(2).max(self.min_quality);
            self.quality = self.quality.saturating_sub(4).max(self.min_quality);
            self.clean_lossy_streak = 0;
            self.backpressure_streak = 0;
            return true;
        }
        let probe_streak = if input.audio_active {
            CEILING_PROBE_STREAK_AUDIO << self.audio_probe_backoff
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
            self.clean_lossy_streak = self.clean_lossy_streak.saturating_add(1);
            if self.quality < self.quality_ceiling {
                if self.clean_lossy_streak.is_multiple_of(2) {
                    self.quality = (self.quality + 2).min(self.quality_ceiling);
                }
            } else if self.clean_lossy_streak >= probe_streak {
                // Probe above the last congestion point so video recovers out of Half-Res
                // cleanly when bandwidth headroom returns.
                self.clean_lossy_streak = 0;
                self.quality_ceiling = (self.quality_ceiling + 2).min(max_q);
                self.quality = (self.quality + 2).min(self.quality_ceiling);
                self.audio_probe_backoff = self.audio_probe_backoff.saturating_sub(1);
            }
        }
        false
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoQualityInput {
    pub(crate) max_quality: u8,
    pub(crate) used_lossy: bool,
    pub(crate) ack_timed_out: bool,
    pub(crate) send_elapsed: Duration,
    pub(crate) net_queue_delay: Duration,
    pub(crate) delta_lost: u64,
    pub(crate) delta_ce: u64,
    pub(crate) congestion_cooled: bool,
    pub(crate) audio_active: bool,
    /// How many times the frame would have fitted the network's rate, once that is known.
    pub(crate) fits: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> VideoSettings {
        VideoSettings::from(&oriel_proto::config::Config::DEFAULT.performance)
    }

    #[test]
    fn video_quality_fits_frames_to_a_known_link_rate() {
        let mut st = VideoQualityState::new(&settings(), 90);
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
        assert!(!st.step(input(0.5)));
        assert_eq!(st.quality, 62);
        // Room for more: up in small steps, to the limit.
        assert!(!st.step(input(10.0)));
        assert_eq!(st.quality, 66);
        for _ in 0..10 {
            st.step(input(10.0));
        }
        assert_eq!(st.quality, 90);
        st.step(input(0.0));
        assert_eq!(st.quality, settings().min_quality);
        // A lossless frame says nothing about the lossy quality.
        st.quality = 80;
        let mut lossless = input(0.1);
        lossless.used_lossy = false;
        assert!(!st.step(lossless));
        assert_eq!(st.quality, 80);
    }

    #[test]
    fn video_quality_uses_transport_congestion_and_ignores_decode_only_latency() {
        let default_max = oriel_proto::StreamLimits::default().max_video_quality;
        let mut st = VideoQualityState::new(&settings(), default_max);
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
        assert!(!st.step(uncongested));
        assert_eq!(st.quality, settings().start_quality);

        // Mild sustained network queueing cuts quality after 3 frames.
        let mild = VideoQualityInput {
            net_queue_delay: Duration::from_millis(18),
            ..uncongested
        };
        assert!(!st.step(mild));
        assert!(!st.step(mild));
        assert!(st.step(mild));
        let after_mild = st.quality;
        assert!(after_mild < settings().start_quality);

        // Packet loss cuts immediately.
        let loss = VideoQualityInput {
            delta_lost: 1,
            ..uncongested
        };
        assert!(st.step(loss));
        assert!(st.quality < after_mild);

        // Uncongested transport climbs back toward configured max quality without a byte cap.
        for _ in 0..160 {
            assert!(!st.step(uncongested));
        }
        assert_eq!(st.quality, default_max);
        assert_eq!(st.quality_ceiling, default_max);

        // Lowering max_quality clamps both quality and ceiling immediately.
        let capped = VideoQualityInput {
            max_quality: 72,
            ..uncongested
        };
        assert!(!st.step(capped));
        assert_eq!(st.quality, 72);
        assert_eq!(st.quality_ceiling, 72);

        // With active audio, 22ms queueing cuts immediately instead of waiting 3 frames.
        let audio_q = VideoQualityInput {
            net_queue_delay: Duration::from_millis(22),
            audio_active: true,
            ..capped
        };
        assert!(st.step(audio_q));
        assert!(st.quality < 72);
    }
}
