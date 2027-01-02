//! Sets the compositor up and runs its event loop.

use std::ffi::OsString;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use calloop::channel::{self, Channel, Sender as CalloopSender};
use calloop::generic::Generic;
use calloop::{EventLoop, Interest, Mode, PostAction};
use smithay::desktop::utils::send_frames_surface_tree;
use smithay::output::Output;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Display, Resource};
use smithay::utils::IsAlive;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::presentation::{PresentationFeedbackCachedState, Refresh};
use smithay::wayland::socket::ListeningSocketSource;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use super::commands::CompositorCommand;
use super::events::CompositorEvent;
use super::handle::Options;
use super::AppState;

#[derive(Default)]
pub(super) struct ClientState {
    pub(super) compositor_state: CompositorClientState,
}

impl smithay::reexports::wayland_server::backend::ClientData for ClientState {
    fn initialized(&self, _client_id: smithay::reexports::wayland_server::backend::ClientId) {}
    fn disconnected(
        &self,
        _client_id: smithay::reexports::wayland_server::backend::ClientId,
        _reason: smithay::reexports::wayland_server::backend::DisconnectReason,
    ) {
    }
}

/// The rate at which apps are told to draw.
pub(super) const FRAME_INTERVAL: Duration = Duration::from_nanos(16_666_667);

/// How long the session's first command waits for XWayland and the session, if one of them
/// never reports ready. The portal's startup waits up to a few seconds for its D-Bus names.
const INITIAL_COMMAND_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) fn run_compositor_loop(
    options: Options,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
    cmd_rx: Channel<CompositorCommand>,
    cmd_tx: CalloopSender<CompositorCommand>,
    ready_tx: std::sync::mpsc::SyncSender<Result<OsString>>,
) -> Result<()> {
    let mut event_loop: EventLoop<AppState> =
        EventLoop::try_new().context("failed to create calloop EventLoop")?;
    let loop_handle = event_loop.handle();
    let display: Display<AppState> = Display::new().context("failed to create Wayland Display")?;
    let socket_source =
        ListeningSocketSource::new_auto().context("failed to bind Wayland listening socket")?;
    let socket_name = socket_source.socket_name().to_os_string();

    let mut state = AppState::new(
        &display.handle(),
        loop_handle.clone(),
        socket_name.clone(),
        &options,
        event_tx,
        cmd_tx,
    )?;
    info!(?socket_name, "headless Wayland compositor listening");
    // After the dmabuf global was made, so that glamor finds the render node.
    if options.xwayland {
        state.start_xwayland();
    }

    loop_handle
        .insert_source(socket_source, |client_stream, _, state| {
            if let Err(err) = state
                .display_handle
                .insert_client(client_stream, Arc::new(ClientState::default()))
            {
                warn!(error = %err, "failed to insert Wayland client");
            }
        })
        .context("failed to insert Wayland socket source")?;

    loop_handle
        .insert_source(
            Generic::new(display, Interest::READ, Mode::Level),
            |_, display, state| {
                // SAFETY: the display is only borrowed here, and stays in its source.
                if let Err(err) = unsafe { display.get_mut() }.dispatch_clients(state) {
                    warn!(error = %err, "Wayland dispatch_clients error");
                }
                state.text_field_changed();
                state.poll_pending_selections();
                Ok(PostAction::Continue)
            },
        )
        .context("failed to insert Wayland display source")?;

    loop_handle
        .insert_source(cmd_rx, |event, _, state| {
            if let channel::Event::Msg(cmd) = event {
                state.handle_command(cmd);
            }
        })
        .map_err(|e| anyhow::anyhow!("failed to insert compositor command channel: {e:?}"))?;

    let _ = ready_tx.send(Ok(socket_name));

    let started = Instant::now();
    let mut last_frame_tick = Instant::now() - FRAME_INTERVAL;
    let mut tick_count = 0u64;

    while !state.stopping {
        let timeout = FRAME_INTERVAL.saturating_sub(last_frame_tick.elapsed());
        event_loop.dispatch(timeout, &mut state)?;
        if started.elapsed() >= INITIAL_COMMAND_TIMEOUT {
            state.launch_initial_command_anyway();
        }
        let tick_elapsed = last_frame_tick.elapsed();
        if tick_elapsed >= FRAME_INTERVAL {
            debug!(
                late_us = (tick_elapsed - FRAME_INTERVAL).as_micros() as u64,
                "frame tick"
            );
            // Advance by fixed 60 Hz intervals to avoid cumulative drift/beat hitches,
            // resetting to `now` only if we fell more than one interval behind.
            last_frame_tick = if tick_elapsed >= FRAME_INTERVAL * 2 {
                Instant::now()
            } else {
                last_frame_tick + FRAME_INTERVAL
            };
            tick_count += 1;
            // Clients such as Chromium time their next frame by this feedback, not by the frame
            // callback; without it their clock drifts against the ticks.
            let presented_at = monotonic_now().saturating_sub(last_frame_tick.elapsed());
            state.frame_tick(presented_at, tick_count);
        }
        state.display_handle.flush_clients()?;
        state.popups.cleanup();
    }
    info!("headless Wayland compositor stopped");
    Ok(())
}

impl AppState {
    /// Tell apps that what they drew was shown at `presented_at`, and that they may draw again.
    fn frame_tick(&mut self, presented_at: Duration, tick_count: u64) {
        let output = &self.screen.output;
        let elapsed = self.start_time.elapsed();
        let send_frames = |surface: &WlSurface| {
            send_frames_surface_tree(surface, output, elapsed, Some(Duration::ZERO), |_, _| {
                Some(output.clone())
            });
        };
        let toplevels = self
            .windows
            .values()
            .filter_map(|w| w.window.toplevel().map(|t| t.wl_surface().clone()));
        let popups = self
            .popup_windows
            .values()
            .map(|p| p.surface.wl_surface().clone());
        let x11 = self
            .x11
            .windows
            .values()
            .filter_map(|x| x.surface.wl_surface());
        let x11_popups = self
            .x11
            .popups
            .values()
            .filter_map(|x| x.surface.wl_surface());
        for surface in toplevels.chain(popups).chain(x11).chain(x11_popups) {
            present_surface_tree(&surface, output, presented_at, FRAME_INTERVAL, tick_count);
        }
        for tracked in self.windows.values() {
            tracked
                .window
                .send_frame(output, elapsed, Some(Duration::ZERO), |_, _| {
                    Some(output.clone())
                });
        }
        for popup in self.popup_windows.values() {
            send_frames(popup.surface.wl_surface());
        }
        let x11 = self.x11.windows.values().map(|x| &x.surface);
        let x11_popups = self.x11.popups.values().map(|x| &x.surface);
        for surface in x11.chain(x11_popups).filter_map(|x| x.wl_surface()) {
            send_frames(&surface);
        }

        let tools = self.tablets.tools.values_mut().map(|tool| &mut tool.cursor);
        let mut gone = Vec::new();
        for cursor in std::iter::once(&mut self.cursor).chain(tools) {
            match &cursor.surface {
                Some(surface) if surface.alive() => send_frames(surface),
                Some(surface) => {
                    gone.push(surface.id());
                    cursor.surface = None;
                    cursor.last_bitmap = None;
                }
                None => {}
            }
        }
        for id in gone {
            self.forget_surface_buffer(&id);
        }
        // After what changed went to the client's encoder, which must not wait for this.
        self.show_shares();
    }
}

fn monotonic_now() -> Duration {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid place for the result.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

/// Tell the clients of `surface` and its subsurfaces that their last commits were shown.
fn present_surface_tree(
    surface: &WlSurface,
    output: &Output,
    time: Duration,
    interval: Duration,
    seq: u64,
) {
    smithay::wayland::compositor::with_surface_tree_downward(
        surface,
        (),
        |_, _, &()| smithay::wayland::compositor::TraversalAction::DoChildren(()),
        |_, states, &()| {
            let callbacks = std::mem::take(
                &mut states
                    .cached_state
                    .get::<PresentationFeedbackCachedState>()
                    .current()
                    .callbacks,
            );
            for callback in callbacks {
                let flags = wp_presentation_feedback::Kind::Vsync;
                callback.presented(output, time, Refresh::fixed(interval), seq, flags);
            }
        },
        |_, _, &()| true,
    );
}
