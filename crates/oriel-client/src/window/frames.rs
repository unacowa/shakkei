//! Showing the pictures: from the newest one of a window to its surface.

use std::time::{Duration, Instant};

use oriel_proto::WindowId;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::shm::Shm;
use wayland_client::protocol::{wl_shm, wl_surface};
use wayland_client::{Connection, QueueHandle};
use wayland_protocols::wp::{
    presentation_time::client::{
        wp_presentation::{self, WpPresentation},
        wp_presentation_feedback::{self, WpPresentationFeedback},
    },
    viewporter::client::wp_viewport::WpViewport,
};

use crate::gpu_buffers::GpuBuffers;
use crate::shm_buffers::SurfaceBuffers;
use crate::stats;
use crate::video::{bounding_box, DamageRect, Frame, MAX_DAMAGE_RECTS};

use super::ClientApp;

pub(super) fn draw_surface(
    shm: &Shm,
    gpu: Option<&mut GpuBuffers>,
    qh: &QueueHandle<ClientApp>,
    buffers: &mut SurfaceBuffers,
    surface: &wl_surface::WlSurface,
    viewport: Option<&WpViewport>,
    frame: &Frame,
) {
    let (width, height) = (frame.width, frame.height);
    if width == 0 || height == 0 {
        return;
    }
    let lw = frame.shape.logical_width.max(1);
    let lh = frame.shape.logical_height.max(1);
    if frame.bgra.len() < (width * height * 4) as usize {
        return;
    }
    let started = Instant::now();
    let size = (width, height);
    let format = wl_shm::Format::Argb8888;
    let damage: &[DamageRect] = if buffers.forget_tint() {
        &[]
    } else {
        &frame.damage
    };
    if buffers.attach(surface, shm, gpu, qh, size, format, &frame.bgra, damage) {
        tracing::debug!(
            width,
            height,
            damage = damage.len(),
            total_us = started.elapsed().as_micros() as u64,
            "copied frame to its buffer"
        );
        if let Some(vp) = viewport {
            surface.set_buffer_scale(1);
            vp.set_destination(lw as i32, lh as i32);
        } else if width.is_multiple_of(lw)
            && height.is_multiple_of(lh)
            && (width / lw) == (height / lh)
        {
            surface.set_buffer_scale((width / lw).max(1) as i32);
        } else {
            surface.set_buffer_scale(1);
        }
        if damage.is_empty() {
            surface.damage_buffer(0, 0, width as i32, height as i32);
        } else if damage.len() <= MAX_DAMAGE_RECTS {
            for &(dx, dy, dw, dh) in damage {
                surface.damage_buffer(dx, dy, dw, dh);
            }
        } else {
            let (dx, dy, dw, dh) = bounding_box(damage);
            surface.damage_buffer(dx, dy, dw, dh);
        }
        surface.commit();
    }
}

/// A frame whose way to the screen is measured.
pub(super) struct PresentedFrame {
    pub(super) window_id: WindowId,
    pub(super) drawn_ns: u64,
}

pub(super) fn monotonic_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec to write to.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

impl Dispatch2<WpPresentation, ClientApp> for () {
    fn event(
        &self,
        state: &mut ClientApp,
        _proxy: &WpPresentation,
        event: wp_presentation::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        // Times on another clock could not be compared with ours.
        if let wp_presentation::Event::ClockId { clk_id } = event {
            if clk_id != libc::CLOCK_MONOTONIC as u32 {
                state.wl.presentation = None;
            }
        }
    }
}

impl Dispatch2<WpPresentationFeedback, ClientApp> for PresentedFrame {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        match event {
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                ..
            } => {
                let secs = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
                let at = secs * 1_000_000_000 + u64::from(tv_nsec);
                let took = Duration::from_nanos(at.saturating_sub(self.drawn_ns));
                stats::presented(self.window_id, Some(took));
            }
            wp_presentation_feedback::Event::Discarded => stats::presented(self.window_id, None),
            _ => {}
        }
    }
}
