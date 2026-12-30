//! The pointer's cursor, as the remote apps set it.

use anyhow::{Context, Result};
use shakkei_proto::{WindowId, MAX_CURSOR_DIM};
use smithay_client_toolkit::seat::pointer::{CursorIcon, ThemedPointer};
use smithay_client_toolkit::shm::{slot::SlotPool, Shm};
use wayland_client::protocol::{wl_shm, wl_surface};
use wayland_protocols::wp::{
    cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as CursorShape,
    viewporter::client::wp_viewport::WpViewport,
};

use super::frames::set_logical_size;
use super::wayland::Wayland;
use super::ClientApp;

/// A picture for a cursor, premultiplied BGRA.
#[derive(Debug, Clone)]
pub struct CursorImage {
    pub width: u32,
    pub height: u32,
    pub logical_width: u32,
    pub logical_height: u32,
    pub hotspot_x: i32,
    pub hotspot_y: i32,
    pub bgra: Vec<u8>,
}

impl CursorImage {
    /// Its bytes, if its size makes sense and it is all there.
    fn pixels(&self) -> Option<&[u8]> {
        let sizes = 1..=MAX_CURSOR_DIM;
        if !sizes.contains(&self.width) || !sizes.contains(&self.height) {
            return None;
        }
        let len = self.width.checked_mul(self.height)?.checked_mul(4)?;
        self.bgra.get(..len as usize)
    }
}

/// What a remote app wants a cursor to look like.
#[derive(Debug, Clone)]
pub enum ActiveCursor {
    Hidden,
    Named(CursorIcon),
    Bitmap(CursorImage),
}

impl ActiveCursor {
    pub(crate) fn named(visible: bool, shape_name: &str) -> Self {
        if visible {
            Self::Named(shape_name.parse().unwrap_or(CursorIcon::Default))
        } else {
            Self::Hidden
        }
    }
}

/// Shows the pictures of one cursor.
#[derive(Default)]
pub(super) struct CursorSurface {
    surface: Option<wl_surface::WlSurface>,
    viewport: Option<WpViewport>,
}

impl CursorSurface {
    /// Show `image`, with `set_cursor` making the surface the cursor. `false` if it is no
    /// valid picture.
    pub(super) fn show(
        &mut self,
        image: &CursorImage,
        pool: &mut SlotPool,
        wl: &Wayland,
        set_cursor: impl FnOnce(&wl_surface::WlSurface),
    ) -> bool {
        let Some(pixels) = image.pixels() else {
            return false;
        };
        let surface = self
            .surface
            .get_or_insert_with(|| wl.compositor_state.create_surface(&wl.qh));
        if self.viewport.is_none() {
            self.viewport = wl
                .viewporter
                .as_ref()
                .map(|vp| vp.get_viewport(surface, &wl.qh, ()));
        }
        let (width, height) = (image.width as i32, image.height as i32);
        let format = wl_shm::Format::Argb8888;
        if let Ok((buffer, canvas)) = pool.create_buffer(width, height, width * 4, format) {
            canvas[..pixels.len()].copy_from_slice(pixels);
            set_logical_size(
                surface,
                self.viewport.as_ref(),
                (image.width, image.height),
                (image.logical_width, image.logical_height),
            );
            if buffer.attach_to(surface).is_ok() {
                set_cursor(surface);
                surface.damage_buffer(0, 0, width, height);
                surface.commit();
            }
        }
        true
    }

    pub(super) fn destroy(&mut self) {
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
        if let Some(surf) = self.surface.take() {
            surf.destroy();
        }
    }
}

/// The pointer and what it looks like.
pub(super) struct Cursor {
    pub(super) themed_pointer: Option<ThemedPointer>,
    pub(super) surface: CursorSurface,
    /// What the remote app wants.
    pub(super) current: ActiveCursor,
    pub(super) enter_serial: u32,
    /// The pointer is at a window's edge, and shows that instead.
    pub(super) border_resize: bool,
    /// For the bitmaps, also those of tablet tools.
    pub(super) pool: SlotPool,
}

impl Cursor {
    pub(super) fn new(shm: &Shm) -> Result<Self> {
        Ok(Self {
            themed_pointer: None,
            surface: CursorSurface::default(),
            current: ActiveCursor::Named(CursorIcon::Default),
            enter_serial: 0,
            border_resize: false,
            pool: SlotPool::new(1920 * 1080 * 4, shm).context("failed to create SlotPool")?,
        })
    }
}

pub(super) fn cursor_icon_to_wp_shape(icon: CursorIcon, version: u32) -> CursorShape {
    match icon {
        CursorIcon::Default => CursorShape::Default,
        CursorIcon::ContextMenu => CursorShape::ContextMenu,
        CursorIcon::Help => CursorShape::Help,
        CursorIcon::Pointer => CursorShape::Pointer,
        CursorIcon::Progress => CursorShape::Progress,
        CursorIcon::Wait => CursorShape::Wait,
        CursorIcon::Cell => CursorShape::Cell,
        CursorIcon::Crosshair => CursorShape::Crosshair,
        CursorIcon::Text => CursorShape::Text,
        CursorIcon::VerticalText => CursorShape::VerticalText,
        CursorIcon::Alias => CursorShape::Alias,
        CursorIcon::Copy => CursorShape::Copy,
        CursorIcon::Move => CursorShape::Move,
        CursorIcon::NoDrop => CursorShape::NoDrop,
        CursorIcon::NotAllowed => CursorShape::NotAllowed,
        CursorIcon::Grab => CursorShape::Grab,
        CursorIcon::Grabbing => CursorShape::Grabbing,
        CursorIcon::EResize => CursorShape::EResize,
        CursorIcon::NResize => CursorShape::NResize,
        CursorIcon::NeResize => CursorShape::NeResize,
        CursorIcon::NwResize => CursorShape::NwResize,
        CursorIcon::SResize => CursorShape::SResize,
        CursorIcon::SeResize => CursorShape::SeResize,
        CursorIcon::SwResize => CursorShape::SwResize,
        CursorIcon::WResize => CursorShape::WResize,
        CursorIcon::EwResize => CursorShape::EwResize,
        CursorIcon::NsResize => CursorShape::NsResize,
        CursorIcon::NeswResize => CursorShape::NeswResize,
        CursorIcon::NwseResize => CursorShape::NwseResize,
        CursorIcon::ColResize => CursorShape::ColResize,
        CursorIcon::RowResize => CursorShape::RowResize,
        CursorIcon::AllScroll => CursorShape::AllScroll,
        CursorIcon::ZoomIn => CursorShape::ZoomIn,
        CursorIcon::ZoomOut => CursorShape::ZoomOut,
        CursorIcon::DndAsk if version >= 2 => CursorShape::DndAsk,
        CursorIcon::AllResize if version >= 2 => CursorShape::AllResize,
        _ => CursorShape::Default,
    }
}

impl ClientApp {
    /// The remote app of `window_id` wants another cursor.
    pub(super) fn cursor_changed(&mut self, window_id: WindowId, cursor: ActiveCursor) {
        if window_id == self.input.pointer_window_id || window_id == self.input.focused_window_id {
            self.cursor.current = cursor;
            if !self.cursor.border_resize {
                self.apply_active_cursor();
            }
        }
    }

    pub(super) fn apply_active_cursor(&mut self) {
        let cursor = &mut self.cursor;
        let Some(tp) = &cursor.themed_pointer else {
            return;
        };
        match &cursor.current {
            ActiveCursor::Hidden => {
                let _ = tp.hide_cursor();
            }
            ActiveCursor::Named(icon) => {
                let _ = tp.set_cursor(&self.wl.conn, *icon);
            }
            ActiveCursor::Bitmap(image) => {
                let (serial, x, y) = (cursor.enter_serial, image.hotspot_x, image.hotspot_y);
                let set = |surface: &_| tp.pointer().set_cursor(serial, Some(surface), x, y);
                if !cursor.surface.show(image, &mut cursor.pool, &self.wl, set) {
                    let _ = tp.set_cursor(&self.wl.conn, CursorIcon::Default);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_whole_picture_of_a_sane_size_is_shown() {
        let image = |width, height, len| CursorImage {
            width,
            height,
            logical_width: width,
            logical_height: height,
            hotspot_x: 0,
            hotspot_y: 0,
            bgra: vec![0; len],
        };
        assert_eq!(image(2, 3, 30).pixels().map(<[u8]>::len), Some(24));
        assert!(image(2, 3, 23).pixels().is_none());
        assert!(image(0, 3, 23).pixels().is_none());
        assert!(image(MAX_CURSOR_DIM + 1, 1, 1 << 20).pixels().is_none());
        assert!(image(u32::MAX, u32::MAX, 4).pixels().is_none());
    }
}
