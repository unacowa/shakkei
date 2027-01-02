//! The cursors clients show over the windows: the pointer's, and those of tablet tools.

use shakkei_codec::downscale::BoxDownscaler;
use shakkei_proto::MAX_CURSOR_DIM;
use smithay::input::pointer::{CursorIcon, CursorImageStatus, CursorImageSurfaceData};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::wayland::compositor::with_states;

use crate::share::{PointerImage, MAX_POINTER};

use super::events::CompositorEvent;
use super::surface_tree::surface_logical_size;
use super::AppState;

/// The cursor of the pointer or of one tablet tool.
#[derive(Default)]
pub(super) struct Cursor {
    /// The app's surface it shows, if it is not one of the named shapes.
    pub(super) surface: Option<WlSurface>,
    /// What `surface` showed when clients were last told.
    pub(super) last_bitmap: Option<CursorBitmap>,
    /// The cursor as clients were last told, for those that connect later.
    pub(super) sent: Option<CompositorEvent>,
}

#[derive(Clone, PartialEq)]
pub(super) struct CursorBitmap {
    width: u32,
    height: u32,
    logical_width: u32,
    logical_height: u32,
    hotspot_x: i32,
    hotspot_y: i32,
    bgra: Vec<u8>,
}

/// Whose cursor.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CursorOf {
    Pointer,
    Tool(u32),
}

impl AppState {
    fn cursor_mut(&mut self, of: CursorOf) -> Option<&mut Cursor> {
        match of {
            CursorOf::Pointer => Some(&mut self.cursor),
            CursorOf::Tool(tool_id) => Some(&mut self.tablets.tools.get_mut(&tool_id)?.cursor),
        }
    }

    /// Show `image`, which an app set as the cursor of `of`.
    pub(super) fn set_cursor(&mut self, of: CursorOf, image: CursorImageStatus) {
        let (visible, shape_name) = match &image {
            CursorImageStatus::Hidden => (false, ""),
            CursorImageStatus::Named(icon) => (true, icon.name()),
            CursorImageStatus::Surface(surface) => {
                let window_id = match of {
                    CursorOf::Pointer => None,
                    CursorOf::Tool(tool_id) => self
                        .tablets
                        .tools
                        .get(&tool_id)
                        .and_then(|tool| tool.current_window_id),
                };
                let scale = self
                    .windows
                    .get(&window_id.unwrap_or(self.focused_window_id))
                    .map_or(self.screen.display_scale, |w| w.scale_factor);
                Self::apply_surface_tree_scale(surface, scale);
                if let Some(cursor) = self.cursor_mut(of) {
                    cursor.surface = Some(surface.clone());
                }
                if self.buffers.frames.contains_key(&surface.id()) {
                    self.emit_cursor_bitmap(of, surface);
                    return;
                }
                // Without a picture it shows nothing, which is how GTK hides the cursor.
                (false, "")
            }
        };
        if let Some(cursor) = self.cursor_mut(of) {
            if !matches!(image, CursorImageStatus::Surface(_)) {
                cursor.surface = None;
            }
            cursor.last_bitmap = None;
        }
        self.send_cursor_shape(of, visible, shape_name);
        if of == CursorOf::Pointer {
            self.emit_emulated_tablet_cursor_update(visible, shape_name);
        }
    }

    /// Tell clients what `surface`, the cursor of `of`, shows, if that changed.
    fn emit_cursor_bitmap(&mut self, of: CursorOf, surface: &WlSurface) {
        let Some(&(width, height, ref pixels)) = self.buffers.frames.get(&surface.id()) else {
            // The app took the picture away.
            let had_picture = self
                .cursor_mut(of)
                .is_some_and(|cursor| cursor.last_bitmap.take().is_some());
            if had_picture {
                self.send_cursor_shape(of, false, "");
                if of == CursorOf::Pointer {
                    self.emit_emulated_tablet_cursor_update(false, "");
                }
            }
            return;
        };
        if width == 0 || height == 0 || width > MAX_CURSOR_DIM || height > MAX_CURSOR_DIM {
            return;
        }
        let (logical_width, logical_height) = surface_logical_size(surface, width, height);
        let (hotspot_x, hotspot_y) = with_states(surface, |states| {
            states
                .data_map
                .get::<CursorImageSurfaceData>()
                .and_then(|d| d.lock().ok())
                .map(|attrs| (attrs.hotspot.x, attrs.hotspot.y))
                .unwrap_or((0, 0))
        });
        let bitmap = CursorBitmap {
            width,
            height,
            logical_width,
            logical_height,
            hotspot_x,
            hotspot_y,
            bgra: pixels.to_cpu_bgra().to_vec(),
        };
        let Some(cursor) = self.cursor_mut(of) else {
            return;
        };
        if cursor.last_bitmap.as_ref() == Some(&bitmap) {
            return;
        }
        cursor.last_bitmap = Some(bitmap.clone());
        self.send_cursor_bitmap(of, bitmap.clone());
        if of == CursorOf::Pointer {
            for tool_id in self.emulating_tools() {
                self.send_cursor_bitmap(CursorOf::Tool(tool_id), bitmap.clone());
            }
        }
    }

    /// The contents of `surface` changed: tell clients, wherever it is the cursor.
    pub(super) fn cursor_surface_updated(&mut self, surface: &WlSurface) {
        if self.cursor.surface.as_ref() == Some(surface) {
            self.emit_cursor_bitmap(CursorOf::Pointer, surface);
        }
        let tools = self.tablets.tools.iter();
        let shown_by: Vec<u32> = tools
            .filter(|(_, tool)| tool.cursor.surface.as_ref() == Some(surface))
            .map(|(&tool_id, _)| tool_id)
            .collect();
        for tool_id in shown_by {
            self.emit_cursor_bitmap(CursorOf::Tool(tool_id), surface);
        }
    }

    fn send_cursor_bitmap(&mut self, of: CursorOf, bitmap: CursorBitmap) {
        let CursorBitmap {
            width,
            height,
            logical_width,
            logical_height,
            hotspot_x,
            hotspot_y,
            bgra,
        } = bitmap;
        self.send_cursor(match of {
            CursorOf::Pointer => CompositorEvent::CursorBitmap {
                window_id: self.focused_window_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            },
            CursorOf::Tool(tool_id) => CompositorEvent::TabletToolCursorBitmap {
                tool_id,
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            },
        });
    }

    pub(super) fn send_cursor_shape(&mut self, of: CursorOf, visible: bool, shape_name: &str) {
        let shape_name = shape_name.to_owned();
        self.send_cursor(match of {
            CursorOf::Pointer => CompositorEvent::CursorUpdate {
                window_id: self.focused_window_id,
                visible,
                shape_name,
            },
            CursorOf::Tool(tool_id) => CompositorEvent::TabletToolCursorUpdate {
                tool_id,
                visible,
                shape_name,
            },
        });
    }

    /// Tell clients a cursor, and remember it for those that connect later.
    fn send_cursor(&mut self, event: CompositorEvent) {
        let of = match &event {
            CompositorEvent::TabletToolCursorUpdate { tool_id, .. }
            | CompositorEvent::TabletToolCursorBitmap { tool_id, .. } => CursorOf::Tool(*tool_id),
            _ => CursorOf::Pointer,
        };
        if let Some(cursor) = self.cursor_mut(of) {
            cursor.sent = Some(event.clone());
        }
        if matches!(of, CursorOf::Pointer) {
            self.shares.forget_pointer();
        }
        let _ = self.event_tx.send(event);
    }

    /// What the pointer looks like with `scale` pixels per logical one; `None` if it is hidden.
    pub(super) fn pointer_image(&self, scale: f64) -> Option<PointerImage> {
        match self.cursor.sent.as_ref()? {
            CompositorEvent::CursorBitmap {
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
                ..
            } => {
                let of = |logical: u32| f64::from(logical) * scale;
                let wanted = (of(*logical_width), of(*logical_height));
                let per_logical = f64::from(*width) / f64::from((*logical_width).max(1));
                let hotspot = [hotspot_x, hotspot_y].map(|h| f64::from(*h) * per_logical);
                fitted(bgra, (*width, *height), hotspot, wanted)
            }
            CompositorEvent::CursorUpdate {
                visible: true,
                shape_name,
                ..
            } => themed(shape_name, scale),
            // What apps see that set none.
            _ => None,
        }
    }
}

/// The image of a named cursor in this PC's theme. Clients show their own, which the server does not
/// know.
fn themed(name: &str, scale: f64) -> Option<PointerImage> {
    let set = |name| std::env::var(name).ok();
    let theme = set("XCURSOR_THEME").unwrap_or_else(|| "default".to_owned());
    let size = set("XCURSOR_SIZE").and_then(|size| size.parse().ok());
    let size = f64::from(size.filter(|size| *size > 0).unwrap_or(24u32)) * scale;

    let icon: CursorIcon = name.parse().unwrap_or_default();
    let names = std::iter::once(icon.name()).chain(icon.alt_names().iter().copied());
    let theme = xcursor::CursorTheme::load(&theme);
    let mut names = names.chain(["default", "left_ptr"]);
    let file = std::fs::read(names.find_map(|name| theme.load_icon(name))?).ok()?;
    let images = xcursor::parser::parse_xcursor(&file)?;
    // The first of those that are large enough, or else the largest; one that moves stands still.
    let large_enough = |of: u32| f64::from(of) >= size;
    let sizes = images.iter().map(|image| image.size);
    let nominal = sizes.clone().filter(|of| large_enough(*of)).min();
    let nominal = nominal.or(sizes.max())?;
    let image = images.iter().find(|image| image.size == nominal)?;
    let wanted = |side: u32| f64::from(side) * size / f64::from(nominal.max(1));
    fitted(
        // Named after the byte order of a whole pixel; in memory it is BGRA.
        &image.pixels_rgba,
        (image.width, image.height),
        [f64::from(image.xhot), f64::from(image.yhot)],
        (wanted(image.width), wanted(image.height)),
    )
}

/// An image made as small as `wanted`, with its `hotspot`. It is not made larger.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sides between 1 and `MAX_POINTER`, and a place among them"
)]
fn fitted(
    bgra: &[u8],
    size: (u32, u32),
    hotspot: [f64; 2],
    wanted: (f64, f64),
) -> Option<PointerImage> {
    if size.0 == 0 || size.1 == 0 || bgra.len() != (size.0 * size.1 * 4) as usize {
        return None;
    }
    let side = |has: u32, wanted: f64| (wanted.round() as u32).clamp(1, has.min(MAX_POINTER));
    let (width, height) = (side(size.0, wanted.0), side(size.1, wanted.1));
    let mut fitted = vec![0; (width * height * 4) as usize];
    BoxDownscaler::default().downscale(bgra, size, &mut fitted, (width, height));
    let by = |to: u32, from: u32| f64::from(to) / f64::from(from);
    Some(PointerImage {
        width,
        height,
        hotspot: (
            (hotspot[0] * by(width, size.0)).round() as i32,
            (hotspot[1] * by(height, size.1)).round() as i32,
        ),
        bgra: fitted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pointer_image_is_made_smaller_but_not_larger() {
        let bgra = vec![200; 48 * 32 * 4];
        let fitted = |wanted| {
            let image = fitted(&bgra, (48, 32), [24.0, 30.0], wanted).unwrap();
            assert_eq!(
                image.bgra,
                vec![200; (image.width * image.height * 4) as usize]
            );
            (image.width, image.height, image.hotspot)
        };
        assert_eq!(fitted((48.0, 32.0)), (48, 32, (24, 30)));
        assert_eq!(fitted((24.0, 16.0)), (24, 16, (12, 15)));
        assert_eq!(fitted((96.0, 64.0)), (48, 32, (24, 30)));
        assert_eq!(fitted((0.0, 0.0)), (1, 1, (1, 1)));
        assert!(super::fitted(&bgra, (48, 33), [0.0; 2], (1.0, 1.0)).is_none());
    }
}
