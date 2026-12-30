//! The virtual output, and the scale windows are drawn at.

use smithay::output::{Output, PhysicalProperties, Subpixel};
use smithay::reexports::wayland_server::DisplayHandle;
use std::process::{Command, Stdio};

use smithay::output::{Mode as OutputMode, Scale as OutputScale};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::Transform;
use smithay::wayland::compositor::{
    get_parent, send_surface_state, with_surface_tree_downward, TraversalAction,
};
use smithay::wayland::fractional_scale::{self, FractionalScaleHandler};
use smithay::wayland::output::OutputHandler;
use smithay::xwayland::XWaylandClientData;
use tracing::debug;

use super::AppState;

/// The virtual output that apps see, and the scale of the client's screen.
pub(super) struct Screen {
    pub(super) output: Output,
    pub(super) size: (i32, i32),
    output_scale: i32,
    pub(super) display_scale: f64,
}

impl Screen {
    pub(super) fn new(dh: &DisplayHandle) -> Self {
        let output = Output::new(
            "SHAKKEI-HEADLESS-1".into(),
            PhysicalProperties {
                size: (0, 0).into(),
                subpixel: Subpixel::Unknown,
                make: "Shakkei".into(),
                serial_number: String::new(),
                model: "Headless".into(),
            },
        );
        let size = (1920, 1080);
        let mode = OutputMode {
            size: size.into(),
            refresh: 60_000,
        };
        output.change_current_state(Some(mode), None, None, Some((0, 0).into()));
        output.set_preferred(mode);
        output.create_global::<AppState>(dh);
        Self {
            output,
            size,
            output_scale: 1,
            display_scale: 1.0,
        }
    }
}

impl AppState {
    /// Dynamically expand the headless virtual output if a window or X11 geometry
    /// exceeds its current bounds so X11 windows and menus are not clamped on 4K/ultrawide displays.
    pub(super) fn ensure_virtual_output_size(&mut self, min_w: i32, min_h: i32) {
        let new_w = self.screen.size.0.max(min_w);
        let new_h = self.screen.size.1.max(min_h);
        if (new_w, new_h) != self.screen.size {
            self.screen.size = (new_w, new_h);
            self.apply_virtual_output_mode();
            debug!(
                width = new_w,
                height = new_h,
                scale = self.screen.output_scale,
                "expanded headless virtual output"
            );
        }
    }

    fn apply_virtual_output_mode(&self) {
        let scale = self.screen.output_scale.max(1);
        let mode = OutputMode {
            size: (self.screen.size.0 * scale, self.screen.size.1 * scale).into(),
            refresh: 60_000,
        };
        self.screen.output.change_current_state(
            Some(mode),
            None,
            Some(OutputScale::Integer(scale)),
            Some((0, 0).into()),
        );
        self.screen.output.set_preferred(mode);
    }

    pub(super) fn apply_surface_tree_scale(root: &WlSurface, scale: f64) {
        let scale = sanitize_scale(scale);
        let int_scale = scale.ceil().max(1.0) as i32;
        with_surface_tree_downward(
            root,
            (),
            |surf, states, _| {
                fractional_scale::with_fractional_scale(states, |fs| {
                    fs.set_preferred_scale(scale);
                });
                send_surface_state(surf, states, int_scale, Transform::Normal);
                TraversalAction::DoChildren(())
            },
            |_, _, _| {},
            |_, _, _| true,
        );
    }

    pub(super) fn window_scale_for_surface(&self, surface: &WlSurface) -> f64 {
        let mut cur = surface.clone();
        loop {
            if let Some(&wid) = self.surface_to_window.get(&cur.id()) {
                if let Some(tw) = self.windows.get(&wid) {
                    return tw.scale_factor;
                }
                let parent = self.ledger.parent_of(wid);
                if let Some(parent) = parent.and_then(|id| self.windows.get(&id)) {
                    return parent.scale_factor;
                }
            }
            match get_parent(&cur) {
                Some(parent) => cur = parent,
                None => break,
            }
        }
        if let Some(tw) = self.windows.get(&self.focused_window_id) {
            return tw.scale_factor;
        }
        self.screen.display_scale
    }

    pub(super) fn set_display_scale(&mut self, scale_factor: f64) {
        let scale = sanitize_scale(scale_factor);
        if (self.screen.display_scale - scale).abs() > 0.005 {
            debug!(
                old = self.screen.display_scale,
                new = scale,
                "updating session display scale"
            );
            self.screen.display_scale = scale;
            self.update_output_and_xwayland_scale();
        }
    }

    pub(super) fn update_output_and_xwayland_scale(&mut self) {
        let max_scale = self
            .windows
            .values()
            .map(|w| w.scale_factor)
            .fold(self.screen.display_scale, f64::max);
        let max_scale = sanitize_scale(max_scale);
        let new_output_scale = max_scale.ceil().max(1.0) as i32;
        if new_output_scale != self.screen.output_scale {
            self.screen.output_scale = new_output_scale;
            self.apply_virtual_output_mode();
            debug!(
                output_scale = new_output_scale,
                "updated virtual output integer scale"
            );
        }

        // Global XWayland HiDPI scaling: keep Smithay XWayland client_scale and Xft.dpi in sync.
        let target_x11_scale = sanitize_scale(self.screen.display_scale);
        if (target_x11_scale - self.x11.scale).abs() > 0.005 {
            self.x11.scale = target_x11_scale;
            self.apply_xwayland_scale();
        }
    }

    pub(super) fn apply_xwayland_scale(&self) {
        let scale = sanitize_scale(self.x11.scale);
        if let Some(client) = &self.x11.client {
            if let Some(data) = client.get_data::<XWaylandClientData>() {
                data.compositor_state.set_client_scale(scale);
            }
        }
        let dpi = (96.0 * scale).round() as u32;
        debug!(
            scale,
            dpi, "applying global XWayland HiDPI scale and Xft.dpi"
        );
        std::thread::spawn(move || {
            apply_xft_dpi(dpi);
        });
    }
}

impl OutputHandler for AppState {}

impl FractionalScaleHandler for AppState {
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        let scale = self.window_scale_for_surface(&surface);
        Self::apply_surface_tree_scale(&surface, scale);
    }
}

pub(super) fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale >= 1.0 {
        scale.min(4.0)
    } else {
        1.0
    }
}

fn apply_xft_dpi(dpi: u32) {
    let mut cmd = Command::new("xrdb");
    if !crate::session::apply_x11_env(&mut cmd) {
        return;
    }
    cmd.arg("-merge")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Ok(mut child) = cmd.spawn() {
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            let _ = writeln!(stdin, "Xft.dpi: {dpi}");
        }
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_scale_clamps_invalid_and_out_of_range_values() {
        assert_eq!(sanitize_scale(1.5), 1.5);
        assert_eq!(sanitize_scale(0.5), 1.0);
        assert_eq!(sanitize_scale(-2.0), 1.0);
        assert_eq!(sanitize_scale(f64::NAN), 1.0);
        assert_eq!(sanitize_scale(f64::INFINITY), 1.0);
        assert_eq!(sanitize_scale(6.0), 4.0);
    }
}
