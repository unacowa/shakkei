//! Remote windows that are dialogs of others: the same relationship on the host compositor.

use shakkei_proto::WindowId;
use tracing::debug;

use super::ClientApp;

impl ClientApp {
    pub(super) fn dialog_parent_changed(
        &mut self,
        window_id: WindowId,
        parent_id: Option<WindowId>,
        modal: bool,
    ) {
        let Some(win) = self.windows.get_mut(&window_id) else {
            return;
        };
        win.dialog_parent = parent_id;
        win.modal = modal;
        self.apply_dialog_parent(window_id);
        // A link changing can unblock others waiting on a loop it would have made.
        self.apply_waiting_dialog_parents();
    }

    /// The parent window `window_id` can be given on the host compositor now: its remote
    /// parent, once that is mapped (xdg-shell treats an unmapped parent as none) and if
    /// the link makes no loop (a protocol error that would end the connection).
    fn dialog_link_target(&self, window_id: WindowId) -> Option<WindowId> {
        dialog_link_target(
            window_id,
            self.windows.get(&window_id)?.dialog_parent,
            |id| self.windows.get(&id).map(|w| (w.configured, w.host_parent)),
        )
    }

    /// Make window `window_id` a dialog of its remote parent on the host compositor
    /// (`xdg_toplevel.set_parent`, plus `xdg_dialog_v1` for the modal hint), or an
    /// ordinary window while [`Self::dialog_link_target`] has no parent for it.
    /// `true` when its parent on the host changed.
    fn apply_dialog_parent(&mut self, window_id: WindowId) -> bool {
        let target = self.dialog_link_target(window_id);
        let Some(win) = self.windows.get(&window_id) else {
            return false;
        };
        let changed = win.host_parent != target;
        if changed {
            let parent = target.and_then(|p| self.windows.get(&p)).map(|p| &p.window);
            win.window.set_parent(parent);
        }
        let dialog_manager = self.wl.dialog_manager.clone();
        let Some(win) = self.windows.get_mut(&window_id) else {
            return false;
        };
        win.host_parent = target;
        if target.is_none() {
            if let Some(dialog) = win.xdg_dialog.take() {
                dialog.destroy();
            }
        } else if let Some(mgr) = dialog_manager {
            let dialog = win.xdg_dialog.get_or_insert_with(|| {
                mgr.get_xdg_dialog(win.window.xdg_toplevel(), &self.wl.qh, ())
            });
            if win.modal {
                dialog.set_modal();
            } else {
                dialog.unset_modal();
            }
        }
        debug!(
            window_id,
            parent = ?win.dialog_parent,
            host_parent = ?target,
            modal = win.modal,
            "applied remote dialog relationship"
        );
        changed
    }

    /// Make the dialog links that are waiting and can be made now: after a window mapped,
    /// closed, or changed its own link.
    pub(super) fn apply_waiting_dialog_parents(&mut self) {
        // Each pass that changes a link may unblock another; there are at most as many
        // links as windows.
        for _ in 0..=self.windows.len() {
            let waiting: Vec<WindowId> = self
                .windows
                .iter()
                .filter(|(_, w)| w.dialog_parent.is_some() && w.dialog_parent != w.host_parent)
                .map(|(&id, _)| id)
                .collect();
            let mut changed = false;
            for id in waiting {
                changed |= self.apply_dialog_parent(id);
            }
            if !changed {
                break;
            }
        }
    }
}

/// The parent `child` can be given on the host compositor now (see
/// [`ClientApp::dialog_link_target`]), from its remote parent `parent` and `window`, which
/// gives a shown window's `(mapped, parent on the host)`.
fn dialog_link_target(
    child: WindowId,
    parent: Option<WindowId>,
    window: impl Fn(WindowId) -> Option<(bool, Option<WindowId>)>,
) -> Option<WindowId> {
    let parent = parent?;
    if !window(parent).is_some_and(|(mapped, _)| mapped) {
        return None;
    }
    // Walk up from the parent through the host's links; reaching the child is a loop. Any
    // walk longer than this has looped already.
    let mut cur = Some(parent);
    for _ in 0..1024 {
        match cur {
            None => return Some(parent),
            Some(id) if id == child => return None,
            Some(id) => cur = window(id).and_then(|(_, host_parent)| host_parent),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `dialog_link_target` over windows given as `(id, mapped, parent on the host)`.
    fn link_target(
        windows: &[(WindowId, bool, Option<WindowId>)],
        child: WindowId,
        parent: Option<WindowId>,
    ) -> Option<WindowId> {
        dialog_link_target(child, parent, |id| {
            windows
                .iter()
                .find(|w| w.0 == id)
                .map(|&(_, mapped, host)| (mapped, host))
        })
    }

    #[test]
    fn dialog_links_to_a_mapped_parent() {
        let windows = [(1, true, None), (2, true, None)];
        assert_eq!(link_target(&windows, 2, Some(1)), Some(1));
        assert_eq!(link_target(&windows, 2, None), None);
    }

    #[test]
    fn dialog_waits_for_its_parent_to_map() {
        // Unmapped or not shown yet: xdg-shell would treat it as no parent.
        assert_eq!(
            link_target(&[(1, false, None), (2, true, None)], 2, Some(1)),
            None
        );
        assert_eq!(link_target(&[(2, true, None)], 2, Some(1)), None);
    }

    #[test]
    fn dialog_link_never_makes_a_loop() {
        // 1 is already a dialog of 2: 2 -> 1 would make a loop.
        let windows = [(1, true, Some(2)), (2, true, None)];
        assert_eq!(link_target(&windows, 2, Some(1)), None);
        // Nor through a grandchild: 3 -> 2 -> 1, then 1 -> 3.
        let windows = [(1, true, None), (2, true, Some(1)), (3, true, Some(2))];
        assert_eq!(link_target(&windows, 1, Some(3)), None);
        // A window can't be its own parent.
        assert_eq!(link_target(&[(1, true, None)], 1, Some(1)), None);
        // A sibling is fine: 3 -> 1 while 2 -> 1.
        let windows = [(1, true, None), (2, true, Some(1)), (3, true, None)];
        assert_eq!(link_target(&windows, 3, Some(1)), Some(1));
    }
}
