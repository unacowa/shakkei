//! The pictures of popups, which go over the control stream: small, and in order with the
//! messages that open and place them.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use oriel_codec::smart_tile::RefreshStage;
use oriel_proto::{ControlMessage, FrameRect, VideoCodec, WindowId};

use crate::media::{EncodedFrame, WindowVideoEncoder};

/// How long after its last change a popup gets its first refresh.
const FIRST_REFRESH_DELAY: Duration = Duration::from_millis(35);

/// The pause between the parts of a refresh.
const REFRESH_PACING: Duration = Duration::from_millis(4);

/// The size and layout of a popup's picture.
#[derive(Debug, Clone, Copy)]
pub(super) struct PopupShape {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) logical_width: u32,
    pub(super) logical_height: u32,
    pub(super) geometry: FrameRect,
    pub(super) input_bounds: FrameRect,
    pub(super) opaque: FrameRect,
}

struct Popup {
    encoder: WindowVideoEncoder,
    shape: PopupShape,
    last_update: Instant,
    last_refresh_sent: Option<Instant>,
}

/// The popups one client shows.
pub(super) struct PopupPictures {
    codec: VideoCodec,
    /// How long after its last change a popup gets its exact pixels.
    full_quality_after: Duration,
    started: Instant,
    popups: HashMap<WindowId, Popup>,
}

impl PopupPictures {
    pub(super) fn new(codec: VideoCodec, full_quality_after: Duration) -> Self {
        Self {
            codec,
            full_quality_after,
            started: Instant::now(),
            popups: HashMap::new(),
        }
    }

    /// The message that shows `bgra` as the new picture of popup `window_id`.
    pub(super) fn show(
        &mut self,
        window_id: WindowId,
        shape: PopupShape,
        bgra: &[u8],
    ) -> ControlMessage {
        let codec = self.codec;
        let popup = self.popups.entry(window_id).or_insert_with(|| Popup {
            encoder: WindowVideoEncoder::new(codec),
            shape,
            last_update: Instant::now(),
            last_refresh_sent: None,
        });
        popup.shape = shape;
        popup.last_update = Instant::now();
        popup.last_refresh_sent = None;
        let pts_ns = self.started.elapsed().as_nanos() as u64;
        let frame = popup
            .encoder
            .encode_bgra(shape.width, shape.height, pts_ns, bgra, 80);
        popup_frame(window_id, shape, frame)
    }

    /// The popup whose pending progressive refresh is due next, and how long until it is.
    pub(super) fn next_refresh(&self) -> Option<(WindowId, Duration)> {
        self.popups
            .iter()
            .filter_map(|(&window_id, popup)| {
                let delay = match popup.encoder.pending_refresh_stage()? {
                    RefreshStage::FastDct => FIRST_REFRESH_DELAY,
                    RefreshStage::Lossless => self.full_quality_after,
                };
                let stage_wait = delay.saturating_sub(popup.last_update.elapsed());
                let pace_wait = popup.last_refresh_sent.map_or(Duration::ZERO, |t| {
                    REFRESH_PACING.saturating_sub(t.elapsed())
                });
                Some((window_id, stage_wait.max(pace_wait)))
            })
            .min_by_key(|&(_, wait)| wait)
    }

    /// The next part of the refresh of popup `window_id`, if there is one.
    pub(super) fn refresh(&mut self, window_id: WindowId) -> Option<ControlMessage> {
        let pts_ns = self.started.elapsed().as_nanos() as u64;
        let popup = self.popups.get_mut(&window_id)?;
        let shape = popup.shape;
        let frame = popup
            .encoder
            .encode_lossless_refresh(shape.width, shape.height, pts_ns);
        popup.last_refresh_sent = Some(Instant::now());
        Some(popup_frame(window_id, shape, frame?))
    }

    /// Forget popup `window_id`: its next picture starts over.
    pub(super) fn forget(&mut self, window_id: WindowId) {
        self.popups.remove(&window_id);
    }
}

fn popup_frame(window_id: WindowId, shape: PopupShape, frame: EncodedFrame) -> ControlMessage {
    ControlMessage::PopupFrame {
        window_id,
        width: frame.width,
        height: frame.height,
        logical_width: shape.logical_width,
        logical_height: shape.logical_height,
        geometry: shape.geometry,
        input_bounds: shape.input_bounds,
        opaque: shape.opaque,
        is_keyframe: frame.is_keyframe,
        bgra: frame.data,
    }
}
