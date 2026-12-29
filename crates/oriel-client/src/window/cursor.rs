//! The pointer's cursor, as the remote apps set it.

use ::wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as CursorShape;
use anyhow::{Context, Result};
use oriel_proto::MAX_CURSOR_DIM;
use smithay_client_toolkit::seat::pointer::{CursorIcon, ThemedPointer};
use smithay_client_toolkit::shm::{slot::SlotPool, Shm};
use wayland_client::protocol::{wl_shm, wl_surface};
use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;

use super::ClientApp;

#[derive(Clone)]
pub(super) enum ActiveCursor {
    Hidden,
    Named(CursorIcon),
    Bitmap {
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
        hotspot_x: i32,
        hotspot_y: i32,
        bgra: Vec<u8>,
    },
}

/// The pointer and what it looks like.
pub(super) struct Cursor {
    pub(super) themed_pointer: Option<ThemedPointer>,
    /// Shows [`ActiveCursor::Bitmap`].
    surface: Option<wl_surface::WlSurface>,
    viewport: Option<WpViewport>,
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
            surface: None,
            viewport: None,
            current: ActiveCursor::Named(CursorIcon::Default),
            enter_serial: 0,
            border_resize: false,
            pool: SlotPool::new(1920 * 1080 * 4, shm).context("failed to create SlotPool")?,
        })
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
    pub(super) fn apply_active_cursor(&mut self) {
        let Some(tp) = &self.cursor.themed_pointer else {
            return;
        };
        match &self.cursor.current {
            ActiveCursor::Hidden => {
                let _ = tp.hide_cursor();
            }
            ActiveCursor::Named(icon) => {
                let _ = tp.set_cursor(&self.wl.conn, *icon);
            }
            ActiveCursor::Bitmap {
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => {
                let w = *width;
                let h = *height;
                let lw = (*logical_width).max(1);
                let lh = (*logical_height).max(1);
                let byte_len = w
                    .checked_mul(h)
                    .and_then(|px| px.checked_mul(4))
                    .map(|n| n as usize);
                let Some(byte_len) = byte_len else {
                    let _ = tp.set_cursor(&self.wl.conn, CursorIcon::Default);
                    return;
                };
                if w == 0
                    || h == 0
                    || w > MAX_CURSOR_DIM
                    || h > MAX_CURSOR_DIM
                    || bgra.len() < byte_len
                {
                    let _ = tp.set_cursor(&self.wl.conn, CursorIcon::Default);
                    return;
                }
                let surf = self
                    .cursor
                    .surface
                    .get_or_insert_with(|| self.wl.compositor_state.create_surface(&self.wl.qh))
                    .clone();
                if self.cursor.viewport.is_none() {
                    if let Some(vp_mgr) = &self.wl.viewporter {
                        self.cursor.viewport = Some(vp_mgr.get_viewport(&surf, &self.wl.qh, ()));
                    }
                }
                let stride = (w * 4) as i32;
                if let Ok((buffer, canvas)) = self.cursor.pool.create_buffer(
                    w as i32,
                    h as i32,
                    stride,
                    wl_shm::Format::Argb8888,
                ) {
                    canvas[..byte_len].copy_from_slice(&bgra[..byte_len]);
                    if let Some(vp) = &self.cursor.viewport {
                        surf.set_buffer_scale(1);
                        vp.set_destination(lw as i32, lh as i32);
                    } else if w % lw == 0 && h % lh == 0 && (w / lw) == (h / lh) {
                        surf.set_buffer_scale((w / lw).max(1) as i32);
                    } else {
                        surf.set_buffer_scale(1);
                    }
                    tp.pointer().set_cursor(
                        self.cursor.enter_serial,
                        Some(&surf),
                        *hotspot_x,
                        *hotspot_y,
                    );
                    if buffer.attach_to(&surf).is_ok() {
                        surf.damage_buffer(0, 0, w as i32, h as i32);
                        surf.commit();
                    }
                }
            }
        }
    }
}
