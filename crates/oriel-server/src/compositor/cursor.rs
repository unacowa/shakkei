//! The cursor clients show over the windows.

use oriel_proto::MAX_CURSOR_DIM;
use smithay::input::pointer::CursorImageSurfaceData;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::wayland::compositor::with_states;

use super::events::CompositorEvent;
use super::surface_tree::surface_logical_size;
use super::AppState;

impl AppState {
    pub(super) fn emit_cursor_surface_bitmap(&mut self, surf: &WlSurface) {
        let Some((w, h, surf_pixels)) = self.surface_buffers.get(&surf.id()) else {
            return;
        };
        if *w == 0 || *h == 0 || *w > MAX_CURSOR_DIM || *h > MAX_CURSOR_DIM {
            return;
        }
        let bgra = surf_pixels.to_cpu_bgra();
        let (logical_w, logical_h) = surface_logical_size(surf, *w, *h);
        let (hotspot_x, hotspot_y) = with_states(surf, |states| {
            states
                .data_map
                .get::<CursorImageSurfaceData>()
                .and_then(|d| d.lock().ok())
                .map(|attrs| (attrs.hotspot.x, attrs.hotspot.y))
                .unwrap_or((0, 0))
        });
        if self.last_cursor_bitmap.as_ref().is_some_and(
            |(lw, lh, llogw, llogh, lhx, lhy, lbgra)| {
                *lw == *w
                    && *lh == *h
                    && *llogw == logical_w
                    && *llogh == logical_h
                    && *lhx == hotspot_x
                    && *lhy == hotspot_y
                    && lbgra == bgra.as_ref()
            },
        ) {
            return;
        }
        let (width, height) = (*w, *h);
        let bgra = (*bgra).clone();
        self.last_cursor_bitmap = Some((
            width,
            height,
            logical_w,
            logical_h,
            hotspot_x,
            hotspot_y,
            bgra.clone(),
        ));
        self.send_cursor(CompositorEvent::CursorBitmap {
            window_id: self.focused_window_id,
            width,
            height,
            logical_width: logical_w,
            logical_height: logical_h,
            hotspot_x,
            hotspot_y,
            bgra: bgra.clone(),
        });
        for tool_id in self.emulating_tools() {
            self.send_cursor(CompositorEvent::TabletToolCursorBitmap {
                tool_id,
                width,
                height,
                logical_width: logical_w,
                logical_height: logical_h,
                hotspot_x,
                hotspot_y,
                bgra: bgra.clone(),
            });
        }
    }

    /// Tell clients the cursor of the pointer or of a tablet tool, and remember it for
    /// those that connect later.
    pub(super) fn send_cursor(&mut self, event: CompositorEvent) {
        let sent = match &event {
            CompositorEvent::TabletToolCursorUpdate { tool_id, .. }
            | CompositorEvent::TabletToolCursorBitmap { tool_id, .. } => self
                .tablet_tools
                .get_mut(tool_id)
                .map(|tool| &mut tool.sent_cursor),
            _ => Some(&mut self.sent_cursor),
        };
        if let Some(sent) = sent {
            *sent = Some(event.clone());
        }
        let _ = self.event_tx.send(event);
    }
}
