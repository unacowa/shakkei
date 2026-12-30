//! A remote window or popup as it is shown here.

use std::time::Instant;

use shakkei_proto::{ControlMessage, FrameRect, WindowId};
use smithay_client_toolkit::compositor::{CompositorState, Region};
use smithay_client_toolkit::seat::pointer::CursorIcon;
use smithay_client_toolkit::shell::{
    xdg::{
        popup::Popup,
        window::{DecorationMode, Window},
        XdgSurface,
    },
    WaylandSurface,
};
use tracing::warn;
use wayland_client::protocol::wl_surface;
use wayland_protocols::wp::{
    fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1,
    viewporter::client::wp_viewport::WpViewport,
};
use wayland_protocols::xdg::{
    dialog::v1::client::xdg_dialog_v1::XdgDialogV1,
    shell::client::{xdg_surface, xdg_toplevel::ResizeEdge},
};

use crate::shm_buffers::SurfaceBuffers;
use crate::video::{Frame, FrameShape};

use super::configure::ConfigurePace;
use super::icons::AppliedWindowIcon;
use super::stats_overlay::StatsOverlay;

pub(super) struct RemoteWindow {
    pub(super) window: Window,
    /// Who was asked to draw the title bar.
    pub(super) decoration: DecorationMode,
    pub(super) viewport: Option<WpViewport>,
    fractional_scale: Option<WpFractionalScaleV1>,
    pub(super) raw_scale: f64,
    pub(super) effective_scale: f64,
    pub(super) has_fractional_scale: bool,
    pub(super) title: String,
    pub(super) app_id: String,
    pub(super) applied_icon: Option<AppliedWindowIcon>,
    pub(super) has_pixel_icon: bool,
    pub(super) configured: bool,
    /// 0, like `height`, until the app has drawn in a size that was left to it.
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) maximized: bool,
    pub(super) fullscreen: bool,
    pub(super) activated: bool,
    pub(super) tiled: bool,
    pub(super) resizing: bool,
    pub(super) pace: ConfigurePace,
    pub(super) pending_frame: Option<Frame>,
    pub(super) pending_resize_prev: Option<((u32, u32), Instant)>,
    pub(super) shm_buffers: SurfaceBuffers,
    /// Logical size of the last frame shown, and the window and input rectangles inside
    /// it. Frames include the app's drop shadow around the window rectangle.
    frame_size: (u32, u32),
    pub(super) geometry: FrameRect,
    input_bounds: Option<FrameRect>,
    opaque: Option<FrameRect>,
    /// The remote window this one is a dialog of, kept while the link can't be made yet
    /// (see [`ClientApp::dialog_link_target`]) so it is made once it can.
    pub(super) dialog_parent: Option<WindowId>,
    /// The parent the host compositor has for this window: the one last set with
    /// `xdg_toplevel.set_parent`, moved up when that parent closes as xdg-shell does.
    pub(super) host_parent: Option<WindowId>,
    pub(super) modal: bool,
    /// The `xdg_dialog_v1` marking this window a dialog, while it has a parent.
    pub(super) xdg_dialog: Option<XdgDialogV1>,
    pub(super) stats_overlay: Option<StatsOverlay>,
}

impl RemoteWindow {
    pub(super) fn new(
        window: Window,
        viewport: Option<WpViewport>,
        fractional_scale: Option<WpFractionalScaleV1>,
        (raw_scale, effective_scale): (f64, f64),
        (title, app_id): (String, String),
        (width, height): (u32, u32),
        decoration: DecorationMode,
    ) -> Self {
        Self {
            window,
            decoration,
            viewport,
            fractional_scale,
            raw_scale,
            effective_scale,
            has_fractional_scale: false,
            title,
            app_id,
            applied_icon: None,
            has_pixel_icon: false,
            configured: false,
            width: width.max(64),
            height: height.max(64),
            maximized: false,
            fullscreen: false,
            activated: true,
            tiled: false,
            resizing: false,
            pace: ConfigurePace::default(),
            pending_frame: None,
            pending_resize_prev: None,
            shm_buffers: SurfaceBuffers::default(),
            frame_size: (0, 0),
            geometry: FrameRect::full(0, 0),
            input_bounds: None,
            opaque: None,
            dialog_parent: None,
            host_parent: None,
            modal: false,
            xdg_dialog: None,
            stats_overlay: None,
        }
    }

    /// Tells the server the size, scale and state the window has here.
    pub(super) fn configured_message(&self, window_id: WindowId) -> ControlMessage {
        ControlMessage::WindowConfigured {
            window_id,
            width: self.width,
            height: self.height,
            scale_factor: self.effective_scale,
            maximized: self.maximized,
            fullscreen: self.fullscreen,
            activated: self.activated,
            tiled: self.tiled,
            resizing: self.resizing,
        }
    }

    /// Whether the app takes pointer input outside its window rectangle: the resize margin
    /// apps that draw their own shadow (GTK, libadwaita, Firefox, Chromium) keep there, to
    /// start edge resizes themselves.
    fn app_has_resize_margin(&self) -> bool {
        let input = self
            .input_bounds
            .unwrap_or(FrameRect::full(self.frame_size.0, self.frame_size.1));
        input_reaches_past(input, self.geometry)
    }

    /// The edge to resize from when the pointer is at `(x, y)` (surface-local), for windows
    /// without a resize margin of their own: a band along the window rectangle's edges.
    pub(super) fn border_resize_edge(&self, x: f64, y: f64) -> Option<(ResizeEdge, CursorIcon)> {
        if self.maximized || self.fullscreen || self.tiled || self.app_has_resize_margin() {
            return None;
        }
        let g = self.geometry;
        if g.is_empty() {
            return border_resize_edge(x, y, self.width, self.height);
        }
        border_resize_edge(x - g.x as f64, y - g.y as f64, g.width, g.height)
    }

    /// See [`apply_frame_rects`]; also remembers the frame's size and window rectangle.
    pub(super) fn apply_frame_rects(&mut self, compositor: &CompositorState, shape: &FrameShape) {
        let shape = FrameShape {
            logical_width: shape.logical_width.max(1),
            logical_height: shape.logical_height.max(1),
            ..*shape
        };
        self.frame_size = (shape.logical_width, shape.logical_height);
        self.geometry = shape.geometry;
        if self.width == 0 || self.height == 0 {
            (self.width, self.height) = (shape.geometry.width, shape.geometry.height);
        }
        apply_frame_rects(
            self.window.xdg_surface(),
            self.window.wl_surface(),
            compositor,
            &FrameShape {
                geometry: self.host_geometry(),
                ..shape
            },
            &mut self.input_bounds,
            &mut self.opaque,
        );
    }

    fn host_geometry(&self) -> FrameRect {
        let dictated = (self.maximized || self.fullscreen).then_some((self.width, self.height));
        host_geometry(self.geometry, dictated)
    }

    /// The host compositor gave the window a new size or state, and may see a commit before
    /// the app has drawn for it.
    pub(super) fn obey_geometry(&self) {
        set_geometry(self.window.xdg_surface(), self.host_geometry());
    }
}

fn set_geometry(xdg_surface: &xdg_surface::XdgSurface, geometry: FrameRect) {
    xdg_surface.set_window_geometry(
        geometry.x,
        geometry.y,
        geometry.width.max(1) as i32,
        geometry.height.max(1) as i32,
    );
}

/// The window rectangle to tell the host compositor for a frame with `geometry`. A maximized
/// or fullscreen window has the size the host `dictated`, also while the app still draws its
/// old one: KWin takes any other size as the window's new one, and gives it back to us.
fn host_geometry(geometry: FrameRect, dictated: Option<(u32, u32)>) -> FrameRect {
    let (width, height) = dictated.unwrap_or((geometry.width, geometry.height));
    FrameRect {
        width,
        height,
        ..geometry
    }
}

impl Drop for RemoteWindow {
    fn drop(&mut self) {
        self.stats_overlay = None;
        if let Some(fs) = self.fractional_scale.take() {
            fs.destroy();
        }
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
        if let Some(dialog) = self.xdg_dialog.take() {
            dialog.destroy();
        }
    }
}

pub(super) struct RemotePopup {
    pub(super) popup: Popup,
    pub(super) viewport: Option<WpViewport>,
    pub(super) configured: bool,
    pub(super) pending_frame: Option<Frame>,
    pub(super) shm_buffers: SurfaceBuffers,
    pub(super) next_token: u32,
    /// Input region last set on the popup's surface (`None`: the whole surface).
    pub(super) input_bounds: Option<FrameRect>,
    pub(super) opaque: Option<FrameRect>,
}

impl RemotePopup {
    pub(super) fn new(popup: Popup, viewport: Option<WpViewport>) -> Self {
        Self {
            popup,
            viewport,
            configured: false,
            pending_frame: None,
            shm_buffers: SurfaceBuffers::default(),
            next_token: 1,
            input_bounds: None,
            opaque: None,
        }
    }
}

impl Drop for RemotePopup {
    fn drop(&mut self) {
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
    }
}

/// Point the host compositor at the window rectangle inside a frame of `shape`, and limit
/// pointer input to its input bounds so clicks on the app's outer shadow reach whatever is
/// below. `applied` tracks the input region last set on `surface`, and
/// `applied_opaque` its opaque region.
pub(super) fn apply_frame_rects(
    xdg_surface: &xdg_surface::XdgSurface,
    surface: &wl_surface::WlSurface,
    compositor: &CompositorState,
    shape: &FrameShape,
    applied: &mut Option<FrameRect>,
    applied_opaque: &mut Option<FrameRect>,
) {
    let &FrameShape {
        logical_width,
        logical_height,
        geometry,
        input_bounds,
        opaque,
    } = shape;
    set_geometry(xdg_surface, geometry);
    let full = FrameRect::full(logical_width, logical_height);
    let input_bounds = if input_bounds == full {
        None
    } else {
        Some(input_bounds)
    };
    if input_bounds != *applied {
        match input_bounds {
            Some(b) => match Region::new(compositor) {
                Ok(region) => {
                    // An empty region: the surface takes no input (click-through).
                    if !b.is_empty() {
                        region.add(b.x, b.y, b.width as i32, b.height as i32);
                    }
                    surface.set_input_region(Some(region.wl_region()));
                }
                Err(err) => warn!(error = %err, "failed to create input region"),
            },
            None => surface.set_input_region(None),
        }
        *applied = input_bounds;
    }
    let opaque = (!opaque.is_empty()).then_some(opaque);
    if opaque != *applied_opaque {
        match opaque.map(|o| (o, Region::new(compositor))) {
            Some((o, Ok(region))) => {
                region.add(o.x, o.y, o.width as i32, o.height as i32);
                surface.set_opaque_region(Some(region.wl_region()));
            }
            Some((_, Err(err))) => {
                warn!(error = %err, "failed to create opaque region");
                surface.set_opaque_region(None);
            }
            None => surface.set_opaque_region(None),
        }
        *applied_opaque = opaque;
    }
}

/// Whether the `input` rectangle extends past the window rectangle `geometry` on any side.
fn input_reaches_past(input: FrameRect, geometry: FrameRect) -> bool {
    let g = geometry;
    !input.is_empty()
        && !g.is_empty()
        && (input.x < g.x
            || input.y < g.y
            || input.x + input.width as i32 > g.x + g.width as i32
            || input.y + input.height as i32 > g.y + g.height as i32)
}

pub(super) fn border_resize_edge(
    x: f64,
    y: f64,
    width: u32,
    height: u32,
) -> Option<(ResizeEdge, CursorIcon)> {
    const BORDER: f64 = 5.0;
    let w = width as f64;
    let h = height as f64;
    let left = x < BORDER;
    let right = x >= (w - BORDER).max(0.0);
    let top = y < BORDER;
    let bottom = y >= (h - BORDER).max(0.0);

    match (left, right, top, bottom) {
        (true, _, true, _) => Some((ResizeEdge::TopLeft, CursorIcon::NwResize)),
        (_, true, true, _) => Some((ResizeEdge::TopRight, CursorIcon::NeResize)),
        (true, _, _, true) => Some((ResizeEdge::BottomLeft, CursorIcon::SwResize)),
        (_, true, _, true) => Some((ResizeEdge::BottomRight, CursorIcon::SeResize)),
        (true, _, _, _) => Some((ResizeEdge::Left, CursorIcon::WResize)),
        (_, true, _, _) => Some((ResizeEdge::Right, CursorIcon::EResize)),
        (_, _, true, _) => Some((ResizeEdge::Top, CursorIcon::NResize)),
        (_, _, _, true) => Some((ResizeEdge::Bottom, CursorIcon::SResize)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_maximized_window_has_the_size_it_was_given_before_the_app_draws_it() {
        let drawn = |width, height| FrameRect {
            x: 10,
            y: 20,
            width,
            height,
        };
        // The app's first picture, drawn before it heard that the host maximizes the window.
        let given = Some((1920, 1044));
        assert_eq!(host_geometry(drawn(700, 493), given), drawn(1920, 1044));
        assert_eq!(host_geometry(drawn(1920, 1044), given), drawn(1920, 1044));
        // Any other window is as large as the app draws it.
        assert_eq!(host_geometry(drawn(700, 493), None), drawn(700, 493));
    }

    #[test]
    fn resize_margin_means_input_past_the_window_rectangle() {
        let rect = |x, y, width, height| FrameRect {
            x,
            y,
            width,
            height,
        };
        let window = rect(25, 25, 700, 616);
        // GTK-style: input covers a resize margin inside the shadow.
        assert!(input_reaches_past(rect(13, 13, 724, 640), window));
        // Shadow drawn, but input limited to the window: no margin of its own.
        assert!(!input_reaches_past(window, window));
        // No shadow at all.
        let full = FrameRect::full(700, 616);
        assert!(!input_reaches_past(full, full));
        // Click-through.
        assert!(!input_reaches_past(FrameRect::NONE, window));
    }
}
