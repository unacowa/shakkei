//! The scale of the outputs and windows, which the remote apps draw in.

use std::time::Instant;

use oriel_proto::{ControlMessage, WindowId};
use smithay_client_toolkit::compositor::CompositorHandler;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::output::{OutputHandler, OutputInfo, OutputState};
use tracing::debug;
use wayland_client::protocol::{wl_output, wl_surface};
use wayland_client::{Connection, Proxy, QueueHandle};
use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::{
    self, WpFractionalScaleV1,
};

use crate::hosts::RenderScaleCap;

use super::ClientApp;

pub(super) struct Scale {
    pub(super) cap: RenderScaleCap,
    /// The scale the server was last told.
    pub(super) last_sent: f64,
}

impl Scale {
    pub(super) fn new(cap: RenderScaleCap) -> Self {
        Self {
            cap,
            last_sent: 0.0,
        }
    }
}

impl ClientApp {
    pub(super) fn current_max_output_scale(&self) -> f64 {
        self.wl
            .output_state
            .outputs()
            .filter_map(|o| self.wl.output_state.info(&o))
            .map(|info| output_scale(&info))
            .fold(1.0, f64::max)
    }

    pub(super) fn maybe_send_display_scale(&mut self) {
        let raw_max = self
            .windows
            .values()
            .map(|w| w.raw_scale)
            .fold(self.current_max_output_scale(), f64::max);
        let effective = self.scale.cap.apply(raw_max);
        if (effective - self.scale.last_sent).abs() > 0.005 {
            self.scale.last_sent = effective;
            debug!(scale_factor = effective, "sending DisplayScale to server");
            let _ = self.ctrl_tx.send(ControlMessage::DisplayScale {
                scale_factor: effective,
            });
        }
    }

    fn update_window_scale(&mut self, window_id: WindowId, raw_scale: f64, from_fractional: bool) {
        let Some(win) = self.windows.get_mut(&window_id) else {
            return;
        };
        if !from_fractional && win.has_fractional_scale {
            return;
        }
        if from_fractional {
            win.has_fractional_scale = true;
        }
        win.raw_scale = raw_scale.max(1.0);
        let new_effective = self.scale.cap.apply(win.raw_scale);
        if (new_effective - win.effective_scale).abs() > 0.005 {
            win.effective_scale = new_effective;
            if win.configured {
                debug!(
                    window_id,
                    raw_scale = win.raw_scale,
                    effective_scale = new_effective,
                    "window scale changed -> WindowConfigured"
                );
                win.deferred_configure = None;
                win.last_configure_sent = Some(Instant::now());
                let _ = self.ctrl_tx.send(win.configured_message(window_id));
            }
        }
        self.maybe_send_display_scale();
    }

    pub(super) fn reapply_scale_cap(&mut self) {
        let cap = self.scale.cap;
        for (&window_id, win) in &mut self.windows {
            let new_effective = cap.apply(win.raw_scale);
            if (new_effective - win.effective_scale).abs() > 0.005 {
                win.effective_scale = new_effective;
                if win.configured {
                    debug!(
                        window_id,
                        effective_scale = new_effective,
                        "scale cap changed -> WindowConfigured"
                    );
                    win.deferred_configure = None;
                    win.last_configure_sent = Some(Instant::now());
                    let _ = self.ctrl_tx.send(win.configured_message(window_id));
                }
            }
        }
        self.maybe_send_display_scale();
    }
}

/// An output's scale including fractional scaling: its current mode size over its xdg-output
/// logical size. `wl_output.scale` alone is only the integer ceiling (2 at 150%).
fn output_scale(info: &OutputInfo) -> f64 {
    let mode = info.modes.iter().find(|m| m.current).map(|m| m.dimensions);
    let rotated = matches!(
        info.transform,
        wl_output::Transform::_90
            | wl_output::Transform::_270
            | wl_output::Transform::Flipped90
            | wl_output::Transform::Flipped270
    );
    fractional_output_scale(info.scale_factor, info.logical_size, mode, rotated)
}

fn fractional_output_scale(
    integer_scale: i32,
    logical_size: Option<(i32, i32)>,
    mode_size: Option<(i32, i32)>,
    rotated: bool,
) -> f64 {
    let integer = integer_scale.max(1) as f64;
    let (Some((logical_w, _)), Some((mode_w, mode_h))) = (logical_size, mode_size) else {
        return integer;
    };
    let physical_w = if rotated { mode_h } else { mode_w };
    if logical_w <= 0 || physical_w <= 0 {
        return integer;
    }
    // Quantize to the fractional-scale protocol's 1/120 steps.
    let scale = (physical_w as f64 / logical_w as f64 * 120.0).round() / 120.0;
    // wl_output.scale is the ratio rounded up. If they disagree (e.g. Mutter's physical layout
    // mode reports xdg-output sizes in physical pixels), trust the integer scale.
    if scale > integer - 1.0 && scale <= integer {
        scale.max(1.0)
    } else {
        integer
    }
}

impl CompositorHandler for ClientApp {
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        new_factor: i32,
    ) {
        let surf_id = surface.id().protocol_id();
        if let Some(&window_id) = self.surface_to_remote.get(&surf_id) {
            self.update_window_scale(window_id, new_factor.max(1) as f64, false);
        }
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for ClientApp {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.wl.output_state
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {
        self.maybe_send_display_scale();
    }
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {
        self.maybe_send_display_scale();
    }
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {
        self.maybe_send_display_scale();
    }
}

impl Dispatch2<WpFractionalScaleV1, ClientApp> for WindowId {
    fn event(
        &self,
        state: &mut ClientApp,
        _proxy: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            let raw_scale = (scale as f64 / 120.0).max(1.0);
            state.update_window_scale(*self, raw_scale, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_output_scale_uses_logical_size() {
        // 2560x1440 at 150%: wl_output reports 2, xdg-output 1707x960 logical.
        assert_eq!(
            fractional_output_scale(2, Some((1707, 960)), Some((2560, 1440)), false),
            1.5
        );
        // Rotated outputs compare the mode height against the logical width.
        assert_eq!(
            fractional_output_scale(2, Some((960, 1707)), Some((2560, 1440)), true),
            1.5
        );
        assert_eq!(
            fractional_output_scale(2, Some((1920, 1080)), Some((3840, 2160)), false),
            2.0
        );
        // Without xdg-output, fall back to the integer scale; never go below 1.
        assert_eq!(
            fractional_output_scale(2, None, Some((2560, 1440)), false),
            2.0
        );
        assert_eq!(
            fractional_output_scale(1, Some((2560, 1440)), Some((1920, 1080)), false),
            1.0
        );
        // xdg-output in physical pixels (ratio 1) contradicts wl_output.scale 2: keep 2.
        assert_eq!(
            fractional_output_scale(2, Some((2560, 1440)), Some((2560, 1440)), false),
            2.0
        );
    }
}
