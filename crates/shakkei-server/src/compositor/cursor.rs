//! The cursors clients show over the windows: the pointer's, and those of tablet tools.

use shakkei_proto::MAX_CURSOR_DIM;
use smithay::input::pointer::{CursorImageStatus, CursorImageSurfaceData};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::wayland::compositor::with_states;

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
        let _ = self.event_tx.send(event);
    }
}
