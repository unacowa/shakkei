//! The icons of the remote apps on their windows here.

use std::collections::HashMap;

use anyhow::{Context, Result};
use shakkei_proto::{ControlMessage, WindowId};
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shm::{
    slot::{Buffer, SlotPool},
    Shm,
};
use wayland_client::globals::GlobalList;
use wayland_client::protocol::wl_shm;
use wayland_client::QueueHandle;
use wayland_protocols::xdg::toplevel_icon::v1::client::{
    xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1, xdg_toplevel_icon_v1::XdgToplevelIconV1,
};

use crate::icon::{add_remote_badge, decode_icon_argb8888, match_app_icon, AppIconEntry};

use super::ClientApp;

/// Holds an `xdg_toplevel_icon_v1` and its backing `wl_shm` buffers.
/// `Drop` destroys the icon object before releasing the backing buffers, as required
/// by the `xdg-toplevel-icon-v1` protocol (`no_buffer` error).
pub(super) struct AppliedWindowIcon {
    icon: XdgToplevelIconV1,
    _buffers: Vec<Buffer>,
}

impl Drop for AppliedWindowIcon {
    fn drop(&mut self) {
        self.icon.destroy();
    }
}

pub(super) struct Icons {
    manager: Option<XdgToplevelIconManagerV1>,
    pub(super) pool: SlotPool,
    apps: Vec<AppIconEntry>,
    requested: bool,
    /// `(size, scale, pixels)` of each icon, by app.
    decoded: HashMap<String, Vec<(u32, i32, Vec<u8>)>>,
}

impl Icons {
    pub(super) fn bind(
        globals: &GlobalList,
        qh: &QueueHandle<ClientApp>,
        shm: &Shm,
    ) -> Result<Self> {
        Ok(Self {
            manager: globals.bind(qh, 1..=1, ()).ok(),
            pool: SlotPool::new(128 * 128 * 4 * 4, shm)
                .context("failed to create icon SlotPool")?,
            apps: Vec::new(),
            requested: false,
            decoded: HashMap::new(),
        })
    }
}

impl ClientApp {
    /// The icons come with the server's list of apps, which is only asked for once.
    pub(super) fn request_app_icons(&mut self) {
        if self.icons.apps.is_empty() && !self.icons.requested {
            self.icons.requested = true;
            let _ = self.ctrl_tx.send(ControlMessage::ListApps);
        }
    }

    pub(super) fn app_icons_updated(&mut self, entries: Vec<AppIconEntry>) {
        self.icons.apps = entries;
        self.icons.decoded.clear();
        let pending: Vec<WindowId> = self
            .windows
            .iter()
            .filter(|(_, w)| !w.has_pixel_icon && !w.app_id.is_empty())
            .map(|(&id, _)| id)
            .collect();
        for window_id in pending {
            self.apply_window_icon(window_id, true);
        }
    }

    pub(super) fn apply_window_icon(&mut self, window_id: WindowId, commit: bool) {
        let Some(mgr) = self.icons.manager.clone() else {
            return;
        };
        let Some(win) = self.windows.get(&window_id) else {
            return;
        };
        if win.app_id.is_empty() {
            return;
        }
        let app_id = win.app_id.clone();
        let already_has_pixels = win.has_pixel_icon;
        let already_has_icon = win.applied_icon.is_some();

        // Try matching a remote `.desktop` icon from `AppList` and uploading ARGB8888 pixel
        // buffers at 1x (64px) and 2x (128px) so compositors show the exact remote app icon
        // even when the app is not installed locally.
        let mut buffers: Vec<Buffer> = Vec::new();
        let mut icon_obj: Option<XdgToplevelIconV1> = None;

        if let Some(entry_id) = match_app_icon(&app_id, &self.icons.apps).map(|e| e.id.clone()) {
            if !self.icons.decoded.contains_key(&entry_id) {
                if let Some(entry) = self.icons.apps.iter().find(|e| e.id == entry_id) {
                    let mut decoded: Vec<(u32, i32, Vec<u8>)> = Vec::new();
                    for (size, scale) in [(64u32, 1i32), (128u32, 2i32)] {
                        if let Some(mut argb) = decode_icon_argb8888(&entry.icon_data, size) {
                            if self.mark_windows {
                                add_remote_badge(&mut argb, size);
                            }
                            decoded.push((size, scale, argb));
                        }
                    }
                    self.icons.decoded.insert(entry_id.clone(), decoded);
                }
            }
            if let Some(decoded) = self.icons.decoded.get(&entry_id) {
                if !decoded.is_empty() {
                    let icon = mgr.create_icon(&self.wl.qh, ());
                    for (size, scale, argb) in decoded {
                        let stride = (*size * 4) as i32;
                        if let Ok((buffer, canvas)) = self.icons.pool.create_buffer(
                            *size as i32,
                            *size as i32,
                            stride,
                            wl_shm::Format::Argb8888,
                        ) {
                            canvas[..argb.len()].copy_from_slice(argb);
                            icon.add_buffer(buffer.wl_buffer(), *scale);
                            buffers.push(buffer);
                        }
                    }
                    if !buffers.is_empty() {
                        icon_obj = Some(icon);
                    } else {
                        icon.destroy();
                    }
                }
            }
        }

        let has_pixel_icon = !buffers.is_empty();
        if icon_obj.is_none() {
            if already_has_pixels || already_has_icon {
                return;
            }
            // Fall back to icon theme name lookup via `xdg_toplevel_icon_v1.set_name`.
            let icon = mgr.create_icon(&self.wl.qh, ());
            icon.set_name(app_id);
            icon_obj = Some(icon);
        }

        if let (Some(icon), Some(win)) = (icon_obj, self.windows.get_mut(&window_id)) {
            mgr.set_icon(win.window.xdg_toplevel(), Some(&icon));
            if commit {
                win.window.wl_surface().commit();
            }
            win.applied_icon = Some(AppliedWindowIcon {
                icon,
                _buffers: buffers,
            });
            win.has_pixel_icon = has_pixel_icon;
        }
    }
}
