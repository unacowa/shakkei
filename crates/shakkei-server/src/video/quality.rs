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

use super::VideoSettings;

/// The quality of a window's lossy frames. Until the link's rate is known it is the one the
/// settings start with: guessing from delays would take them for a full link on a mobile one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoQualityState {
    pub(crate) quality: u8,
    min_quality: u8,
    start_quality: u8,
}

impl VideoQualityState {
    pub(crate) fn new(settings: &VideoSettings, max_quality: u8) -> Self {
        let max_q = max_quality.clamp(settings.min_quality, 95);
        Self {
            quality: settings.start_quality.min(max_q),
            min_quality: settings.min_quality,
            start_quality: settings.start_quality,
        }
    }

    fn limit(&self, max_quality: u8) -> u8 {
        max_quality.clamp(self.min_quality, 95)
    }

    pub(crate) fn apply_max_quality(&mut self, max_quality: u8) {
        self.quality = self.quality.min(self.limit(max_quality));
    }

    /// The window changes again after a pause, and the link's rate is not known: what overdue
    /// answers took from the quality must not leave it coarse.
    pub(crate) fn rested(&mut self, max_quality: u8) {
        let max_q = self.limit(max_quality);
        self.quality = self.quality.max(self.start_quality).min(max_q);
    }

    /// A frame was sent. Returns `true` when the quality was cut because the network is not
    /// getting it through.
    pub(crate) fn step(&mut self, input: VideoQualityInput) -> bool {
        let max_q = self.limit(input.max_quality);
        self.apply_max_quality(max_q);
        if input.ack_timed_out || input.delta_lost >= 3 {
            self.quality = self.quality.saturating_sub(14).max(self.min_quality);
            return true;
        }
        // The rate says what the next frame can be. It needs no guessing from delays, which a
        // mobile link varies without being full.
        if let (Some(fits), true) = (input.fits, input.used_lossy) {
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
        false
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoQualityInput {
    pub(crate) max_quality: u8,
    pub(crate) used_lossy: bool,
    pub(crate) ack_timed_out: bool,
    /// Packets lost since the frame before, if that is more than the link loses anyway.
    pub(crate) delta_lost: u64,
    /// How many times the frame would have fitted the network's rate, once that is known.
    pub(crate) fits: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> VideoSettings {
        VideoSettings::from(&shakkei_proto::config::Config::DEFAULT.performance)
    }

    #[test]
    fn video_quality_fits_frames_to_a_known_link_rate() {
        let mut st = VideoQualityState::new(&settings(), 90);
        st.quality = 80;
        let input = |fits| VideoQualityInput {
            max_quality: 90,
            used_lossy: true,
            ack_timed_out: false,
            delta_lost: 0,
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
    fn video_quality_waits_for_the_link_rate() {
        let default_max = shakkei_proto::StreamLimits::default().max_video_quality;
        let start = settings().start_quality;
        let mut st = VideoQualityState::new(&settings(), default_max);
        let unknown = VideoQualityInput {
            max_quality: default_max,
            used_lossy: true,
            ack_timed_out: false,
            delta_lost: 0,
            fits: None,
        };
        for _ in 0..100 {
            assert!(!st.step(unknown));
        }
        assert_eq!(st.quality, start);
        // Answers that do not come and lost packets cut it, with or without a rate.
        assert!(st.step(VideoQualityInput {
            ack_timed_out: true,
            ..unknown
        }));
        assert!(st.step(VideoQualityInput {
            delta_lost: 3,
            fits: Some(2.0),
            ..unknown
        }));
        assert_eq!(st.quality, start - 28);
        st.rested(default_max);
        assert_eq!(st.quality, start);
        // Lowering max_quality clamps at once.
        assert!(!st.step(VideoQualityInput {
            max_quality: 72,
            ..unknown
        }));
        assert_eq!(st.quality, 72);
        st.rested(72);
        assert_eq!(st.quality, 72);
    }
}
