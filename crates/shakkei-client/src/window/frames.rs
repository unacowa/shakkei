//! Showing the pictures: from the newest one of a window to its surface.

use std::time::{Duration, Instant};

use shakkei_proto::WindowId;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::shell::WaylandSurface;
use tracing::debug;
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

use super::remote::{apply_frame_rects, RemotePopup, RemoteWindow};
use super::wayland::Wayland;
use super::ClientApp;

/// How long after a resize a picture in the old size is taken for one drawn before it.
const OLD_SIZE_WAIT: Duration = Duration::from_millis(250);

/// Draw `surface`, whose pixels are `size`, as large as `logical`.
pub(super) fn set_logical_size(
    surface: &wl_surface::WlSurface,
    viewport: Option<&WpViewport>,
    (width, height): (u32, u32),
    (logical_width, logical_height): (u32, u32),
) {
    let (lw, lh) = (logical_width.max(1), logical_height.max(1));
    if let Some(vp) = viewport {
        surface.set_buffer_scale(1);
        vp.set_destination(lw as i32, lh as i32);
    } else if width.is_multiple_of(lw) && height.is_multiple_of(lh) && width / lw == height / lh {
        surface.set_buffer_scale((width / lw).max(1) as i32);
    } else {
        surface.set_buffer_scale(1);
    }
}

fn draw_surface(
    wl: &Wayland,
    gpu: Option<&mut GpuBuffers>,
    buffers: &mut SurfaceBuffers,
    surface: &wl_surface::WlSurface,
    viewport: Option<&WpViewport>,
    frame: &Frame,
) {
    let size @ (width, height) = (frame.width, frame.height);
    if width == 0 || height == 0 || frame.bgra.len() < (width * height * 4) as usize {
        return;
    }
    let started = Instant::now();
    let format = wl_shm::Format::Argb8888;
    let (damage, moved): (&[DamageRect], _) = if buffers.forget_tint() {
        (&[], None)
    } else {
        (&frame.damage, frame.moved.as_ref())
    };
    if !buffers.attach(
        surface,
        &wl.shm,
        gpu,
        &wl.qh,
        size,
        format,
        &frame.bgra,
        damage,
        moved,
    ) {
        return;
    }
    debug!(
        width,
        height,
        damage = damage.len(),
        total_us = started.elapsed().as_micros() as u64,
        "copied frame to its buffer"
    );
    let logical = (frame.shape.logical_width, frame.shape.logical_height);
    set_logical_size(surface, viewport, size, logical);
    if damage.is_empty() {
        surface.damage_buffer(0, 0, width as i32, height as i32);
    } else if damage.len() <= MAX_DAMAGE_RECTS {
        for &(x, y, w, h) in damage {
            surface.damage_buffer(x, y, w, h);
        }
    } else {
        let (x, y, w, h) = bounding_box(damage);
        surface.damage_buffer(x, y, w, h);
    }
    surface.commit();
}

impl RemoteWindow {
    pub(super) fn show(&mut self, frame: &Frame, wl: &Wayland, gpu: Option<&mut GpuBuffers>) {
        self.apply_frame_rects(&wl.compositor_state, &frame.shape);
        draw_surface(
            wl,
            gpu,
            &mut self.shm_buffers,
            self.window.wl_surface(),
            self.viewport.as_ref(),
            frame,
        );
    }

    /// Show the window before its app has drawn anything.
    pub(super) fn show_blank(&mut self, wl: &Wayland, gpu: Option<&mut GpuBuffers>) {
        let blank = Frame::blank(self.width, self.height);
        draw_surface(
            wl,
            gpu,
            &mut self.shm_buffers,
            self.window.wl_surface(),
            self.viewport.as_ref(),
            &blank,
        );
    }

    /// Whether `frame` was drawn before the app heard of the window's new size.
    fn is_in_old_size(&mut self, frame: &Frame) -> bool {
        let Some((old_size, since)) = self.pending_resize_prev else {
            return false;
        };
        // The configured size is the window geometry, without the shadow.
        let size = (frame.shape.geometry.width, frame.shape.geometry.height);
        let old = size == old_size
            && size != (self.width, self.height)
            && since.elapsed() < OLD_SIZE_WAIT;
        if !old {
            self.pending_resize_prev = None;
        }
        old
    }
}

impl RemotePopup {
    pub(super) fn show(&mut self, frame: &Frame, wl: &Wayland, gpu: Option<&mut GpuBuffers>) {
        apply_frame_rects(
            self.popup.xdg_surface(),
            self.popup.wl_surface(),
            &wl.compositor_state,
            &frame.shape,
            &mut self.input_bounds,
            &mut self.opaque,
        );
        draw_surface(
            wl,
            gpu,
            &mut self.shm_buffers,
            self.popup.wl_surface(),
            self.viewport.as_ref(),
            frame,
        );
    }
}

impl ClientApp {
    /// Show the newest frame of a window or popup, or keep it until that is configured.
    /// One that overtook the message that opens its window waits for that.
    pub(super) fn frame_ready(&mut self, window_id: WindowId) {
        if !self.windows.contains_key(&window_id) && !self.popups.contains_key(&window_id) {
            return;
        }
        let Some(frame) = self.latest_frames.take(window_id) else {
            return;
        };
        let report = stats::drawing(window_id);
        if let Some(win) = self.windows.get_mut(&window_id) {
            if !win.configured {
                win.pending_frame = Some(frame);
                return;
            }
            if let Some(msg) = win.pace.frame_shown(Instant::now(), win.resizing) {
                let _ = self.ctrl_tx.send(msg);
            }
            if win.is_in_old_size(&frame) {
                win.shm_buffers.clear();
                return;
            }
            if let Some(presentation) = self.wl.presentation.as_ref().filter(|_| report) {
                let drawn = PresentedFrame {
                    window_id,
                    drawn_ns: monotonic_ns(),
                };
                presentation.feedback(win.window.wl_surface(), &self.wl.qh, drawn);
            }
            win.show(&frame, &self.wl, self.gpu_buffers.as_mut());
        } else if let Some(popup) = self.popups.get_mut(&window_id) {
            if popup.configured {
                popup.show(&frame, &self.wl, self.gpu_buffers.as_mut());
            } else {
                popup.pending_frame = Some(frame);
            }
        }
    }
}

/// A frame whose way to the screen is measured.
struct PresentedFrame {
    window_id: WindowId,
    drawn_ns: u64,
}

fn monotonic_ns() -> u64 {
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
                debug!(took_us = took.as_micros() as u64, "frame on screen");
                stats::presented(self.window_id, Some(took));
            }
            wp_presentation_feedback::Event::Discarded => stats::presented(self.window_id, None),
            _ => {}
        }
    }
}
