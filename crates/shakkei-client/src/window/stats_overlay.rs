//! The streaming statistics in the corner of each window, and the shortcut that toggles them.

use std::time::Instant;

use smithay_client_toolkit::compositor::{CompositorState, Region};
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::subcompositor::SubcompositorState;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::{wl_shm, wl_subsurface, wl_surface};
use wayland_client::QueueHandle;
use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;

use crate::stats;

use super::ClientApp;

/// The S key's evdev code, for the shortcut that toggles the statistics.
const KEY_S: u32 = 31;

/// The streaming statistics in the corner of a window. On a surface of its own, so that they
/// cost the frames nothing.
pub(super) struct StatsOverlay {
    subsurface: wl_subsurface::WlSubsurface,
    surface: wl_surface::WlSurface,
    viewport: Option<WpViewport>,
}

impl Drop for StatsOverlay {
    fn drop(&mut self) {
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
        self.subsurface.destroy();
        self.surface.destroy();
    }
}

/// Ctrl+Alt+Shift+S toggles the statistics instead of reaching the app.
#[derive(Default)]
pub(super) struct StatsShortcut {
    /// Ctrl, Alt and Shift are held.
    pub(super) modifiers: bool,
    /// The key of the shortcut is held; its release is not for the app either.
    held: Option<u32>,
}

impl StatsShortcut {
    /// Whether this press is the shortcut's.
    pub(super) fn press(&mut self, key: u32) -> bool {
        let ours = self.modifiers && key == KEY_S;
        if ours {
            self.held = Some(key);
        }
        ours
    }

    /// Whether this release ends the shortcut.
    pub(super) fn release(&mut self, key: u32) -> bool {
        let ours = self.held == Some(key);
        if ours {
            self.held = None;
        }
        ours
    }

    /// The keyboard went to another window, which gets the releases from here on.
    pub(super) fn leave(&mut self) {
        self.held = None;
    }
}

pub(super) struct Stats {
    subcompositor: Option<SubcompositorState>,
    /// When the statistics were last drawn.
    pub(super) drawn: Option<Instant>,
    pub(super) shortcut: StatsShortcut,
}

impl Stats {
    pub(super) fn bind(
        globals: &GlobalList,
        qh: &QueueHandle<ClientApp>,
        compositor: &CompositorState,
    ) -> Self {
        let compositor = compositor.wl_compositor().clone();
        Self {
            subcompositor: SubcompositorState::bind(compositor, globals, qh).ok(),
            drawn: None,
            shortcut: StatsShortcut::default(),
        }
    }
}

impl ClientApp {
    /// Show, refresh or remove the statistics of every window.
    pub(super) fn update_stats_overlays(&mut self) {
        if !stats::visible() {
            for win in self.windows.values_mut() {
                win.stats_overlay = None;
            }
            return;
        }
        if self
            .stats
            .drawn
            .is_some_and(|t| t.elapsed() < stats::INTERVAL)
        {
            return;
        }
        self.stats.drawn = Some(Instant::now());
        let Some(subcompositor) = &self.stats.subcompositor else {
            return;
        };
        for (&window_id, win) in &mut self.windows {
            if !win.configured {
                continue;
            }
            let scale = win.raw_scale.max(1.0);
            let Some((width, height, bgra)) = stats::draw(&stats::take_lines(window_id), scale)
            else {
                continue;
            };
            let new = win.stats_overlay.is_none();
            let overlay = win.stats_overlay.get_or_insert_with(|| {
                let parent = win.window.wl_surface();
                let (subsurface, surface) =
                    subcompositor.create_subsurface(parent.clone(), &self.wl.qh);
                subsurface.set_desync();
                // Clicks are for the app below.
                if let Ok(nothing) = Region::new(&self.wl.compositor_state) {
                    surface.set_input_region(Some(nothing.wl_region()));
                }
                let viewport = self
                    .wl
                    .viewporter
                    .as_ref()
                    .map(|vp| vp.get_viewport(&surface, &self.wl.qh, ()));
                StatsOverlay {
                    subsurface,
                    surface,
                    viewport,
                }
            });
            // Takes effect with the window's next commit.
            overlay
                .subsurface
                .set_position(win.geometry.x, win.geometry.y);
            let Ok((buffer, canvas)) = self.icons.pool.create_buffer(
                width as i32,
                height as i32,
                width as i32 * 4,
                wl_shm::Format::Argb8888,
            ) else {
                continue;
            };
            canvas[..bgra.len()].copy_from_slice(&bgra);
            if let Some(vp) = &overlay.viewport {
                let logical = |px: u32| (f64::from(px) / scale).round().max(1.0) as i32;
                vp.set_destination(logical(width), logical(height));
            }
            if buffer.attach_to(&overlay.surface).is_ok() {
                overlay
                    .surface
                    .damage_buffer(0, 0, width as i32, height as i32);
                overlay.surface.commit();
            }
            if new {
                // Shows it even when the app draws nothing.
                win.window.wl_surface().commit();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_app_gets_the_release_after_the_keyboard_left_during_the_shortcut() {
        let mut shortcut = StatsShortcut {
            modifiers: true,
            ..Default::default()
        };
        assert!(shortcut.press(KEY_S) && shortcut.release(KEY_S));
        assert!(shortcut.press(KEY_S));
        shortcut.leave();
        // Back in a window, without the modifiers.
        shortcut.modifiers = false;
        assert!(!shortcut.press(KEY_S));
        assert!(!shortcut.release(KEY_S), "the key would stay pressed");
    }
}
