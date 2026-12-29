//! `zwp_idle_inhibit_manager_v1`: which windows ask to keep the screen on.
//!
//! The session has no screen. The client holds an inhibitor on its own window for each of
//! these, and its desktop decides, as KWin does, that one counts while the window is shown.
//! With that the session's "user is away" follows too: it comes from the client's desktop,
//! which does not count the user as idle while it honours an inhibitor.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

use std::collections::HashSet;

use oriel_proto::WindowId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;

#[derive(Default)]
pub(crate) struct IdleInhibitors {
    /// Surfaces with an inhibitor. One may be a subsurface, or not belong to a window yet.
    surfaces: Vec<WlSurface>,
    /// The windows the client was told of.
    windows: HashSet<WindowId>,
}

impl IdleInhibitors {
    pub(crate) fn add(&mut self, surface: WlSurface) {
        if !self.surfaces.contains(&surface) {
            self.surfaces.push(surface);
        }
    }

    pub(crate) fn remove(&mut self, surface: &WlSurface) {
        self.surfaces.retain(|s| s != surface);
    }

    /// The surfaces that still exist: an app may destroy one and leave its inhibitor.
    pub(crate) fn surfaces(&mut self) -> &[WlSurface] {
        self.surfaces.retain(Resource::is_alive);
        &self.surfaces
    }

    /// Record which windows hold an inhibitor now, and return what changed for the client.
    pub(crate) fn set_windows(&mut self, windows: HashSet<WindowId>) -> Vec<(WindowId, bool)> {
        let mut changes: Vec<(WindowId, bool)> = self
            .windows
            .difference(&windows)
            .map(|&id| (id, false))
            .collect();
        changes.extend(windows.difference(&self.windows).map(|&id| (id, true)));
        self.windows = windows;
        changes
    }

    /// Whether the client was told that `window_id` holds an inhibitor.
    pub(crate) fn holds(&self, window_id: WindowId) -> bool {
        self.windows.contains(&window_id)
    }

    pub(crate) fn windows(&self) -> impl Iterator<Item = WindowId> + '_ {
        self.windows.iter().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_changes_are_reported() {
        let mut inhibitors = IdleInhibitors::default();
        assert_eq!(inhibitors.set_windows(HashSet::from([1, 2])).len(), 2);
        assert_eq!(inhibitors.set_windows(HashSet::from([2, 3])), {
            let mut changes = vec![(1, false), (3, true)];
            changes.sort_unstable();
            changes
        });
        assert!(inhibitors.set_windows(HashSet::from([2, 3])).is_empty());
        assert!(inhibitors.holds(3) && !inhibitors.holds(1));
    }
}
