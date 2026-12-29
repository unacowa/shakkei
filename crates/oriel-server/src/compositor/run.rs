//! Sets the compositor up and runs its event loop.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use calloop::{EventLoop, Interest, Mode, PostAction};
use calloop::channel::{Channel, Sender as CalloopSender, self};
use calloop::generic::Generic;
use oriel_proto::config;
use smithay::desktop::{PopupManager, Space};
use smithay::desktop::utils::send_frames_surface_tree;
use smithay::input::SeatState;
use smithay::input::keyboard::XkbConfig;
use smithay::output::{Mode as OutputMode, Output, PhysicalProperties, Subpixel};
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDefaultDecorationMode;
use smithay::reexports::wayland_server::{Client, Display, DisplayHandle, Resource};
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::IsAlive;
use smithay::wayland::compositor::{CompositorClientState, CompositorState};
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::dmabuf::{DmabufFeedbackBuilder, DmabufGlobal, DmabufState};
use smithay::wayland::drm_syncobj::DrmSyncobjState;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::idle_inhibit::IdleInhibitManagerState;
use smithay::wayland::idle_notify::IdleNotifierState;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_constraints::PointerConstraintsState;
use smithay::wayland::presentation::{PresentationFeedbackCachedState, PresentationState, Refresh};
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::ext_data_control::DataControlState;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shell::xdg::dialog::XdgDialogState;
use smithay::wayland::shm::ShmState;
use smithay::wayland::socket::ListeningSocketSource;
use smithay::wayland::tablet_manager::TabletManagerState;
use smithay::wayland::viewporter::ViewporterState;
use smithay::wayland::xdg_activation::XdgActivationState;
use smithay::wayland::xwayland_shell::XWaylandShellState;
use smithay::xwayland::{X11Wm, XWaylandEvent};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::downscale::BoxDownscaler;
use crate::gpu::{GpuImporter, GpuMode};
use crate::text_input::{TextInputData, TextInputs};
use crate::windows::Ledger;

use super::commands::CompositorCommand;
use super::events::CompositorEvent;
use super::keyboard::KEY_REPEAT_DELAY_MS;
use super::launches::spawn_gui_command;
use super::scale::sanitize_scale;
use super::selection::SelectionOwner;
use super::x11::spawn_xwayland_with_auth;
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

/// Open the GPU selected by `mode` and advertise its dmabuf formats to clients.
fn init_gpu(
    dh: &DisplayHandle,
    dmabuf_state: &mut DmabufState,
    mode: &GpuMode,
) -> Result<Option<(GpuImporter, DmabufGlobal)>> {
    let Some(gpu) = GpuImporter::new(mode)? else {
        return Ok(None);
    };
    let feedback = DmabufFeedbackBuilder::new(gpu.node().dev_id(), gpu.formats())
        .build()
        .context("failed to build dmabuf feedback")?;
    let global = dmabuf_state.create_global_with_default_feedback::<AppState>(dh, &feedback);
    Ok(Some((gpu, global)))
}

pub(super) fn run_compositor_loop(
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
    cmd_rx: Channel<CompositorCommand>,
    cmd_tx: CalloopSender<CompositorCommand>,
    ready_tx: std::sync::mpsc::SyncSender<Result<OsString>>,
    command: Vec<String>,
    enable_xwayland: bool,
    gpu_mode: GpuMode,
) -> Result<()> {
    let mut event_loop: EventLoop<AppState> =
        EventLoop::try_new().context("failed to create calloop EventLoop")?;
    let loop_handle = event_loop.handle();
    let display: Display<AppState> = Display::new().context("failed to create Wayland Display")?;
    let dh = display.handle();

    let compositor_state = CompositorState::new::<AppState>(&dh);
    let shm_state = ShmState::new::<AppState>(&dh, vec![]);
    // Create the dmabuf global before Xwayland starts so glamor finds the render node.
    let mut dmabuf_state = DmabufState::new();
    let (gpu, dmabuf_global) = match init_gpu(&dh, &mut dmabuf_state, &gpu_mode) {
        Ok(Some((gpu, global))) => (Some(gpu), Some(global)),
        Ok(None) => {
            info!("GPU acceleration disabled; apps render in software");
            (None, None)
        }
        // The user asked for this GPU, so don't silently fall back to software.
        Err(err) if matches!(gpu_mode, GpuMode::Node(_)) => {
            return Err(err.context("the GPU given with --render-node is unusable"));
        }
        Err(err) => {
            warn!(
                error = %format!("{err:#}"),
                "GPU acceleration unavailable; apps render in software"
            );
            (None, None)
        }
    };
    let syncobj_state = gpu
        .as_ref()
        .and_then(GpuImporter::syncobj_device)
        .map(|device| DrmSyncobjState::new::<AppState>(&dh, device));
    let xdg_shell_state = XdgShellState::new::<AppState>(&dh);
    let xdg_decoration_state = XdgDecorationState::new::<AppState>(&dh);
    let xdg_dialog_state = XdgDialogState::new::<AppState>(&dh);
    let kde_decoration_state =
        KdeDecorationState::new::<AppState>(&dh, KdeDefaultDecorationMode::Server);
    let mut seat_state = SeatState::new();
    let data_device_state = DataDeviceState::new::<AppState>(&dh);
    let primary_selection_state = PrimarySelectionState::new::<AppState>(&dh);
    // For apps that share their clipboard without a focused window: clipboard managers, nested
    // compositors, `wl-paste --watch`.
    let data_control_state =
        DataControlState::new::<AppState, _>(&dh, Some(&primary_selection_state), |_| true);
    let cursor_shape_state = CursorShapeManagerState::new::<AppState>(&dh);
    let tablet_manager_state = TabletManagerState::new::<AppState>(&dh);
    let fractional_scale_manager_state = FractionalScaleManagerState::new::<AppState>(&dh);
    let viewporter_state = ViewporterState::new::<AppState>(&dh);
    let presentation_state = PresentationState::new::<AppState>(&dh, libc::CLOCK_MONOTONIC as u32);
    dh.create_global::<AppState, ZwpTextInputManagerV3, _>(1, TextInputData);
    let pointer_constraints_state = PointerConstraintsState::new::<AppState>(&dh);
    let tells_apps = config::get().presence.tells_apps();
    let idle_notifier_state = tells_apps.then(|| IdleNotifierState::new(&dh, loop_handle.clone()));
    IdleInhibitManagerState::new::<AppState>(&dh);
    let output_manager_state = OutputManagerState::new_with_xdg_output::<AppState>(&dh);
    let xwayland_shell_state = XWaylandShellState::new::<AppState>(&dh);
    let xdg_activation_state = XdgActivationState::new::<AppState>(&dh);

    let mut seat = seat_state.new_wl_seat(&dh, "oriel-seat");
    // A repeat rate of 0 tells apps (and Xwayland) not to repeat keys themselves: the
    // client repeats held keys at its local delay and rate and sends each repeat
    // (`CompositorCommand::KeyRepeat`), so a release delayed by the network cannot make
    // apps repeat a key that was only tapped.
    seat.add_keyboard(XkbConfig::default(), KEY_REPEAT_DELAY_MS, 0)
        .context("failed to add virtual keyboard to seat")?;
    seat.add_pointer();

    let output = Output::new(
        "ORIEL-HEADLESS-1".into(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: "Oriel".into(),
            serial_number: String::new(),
            model: "Headless".into(),
        },
    );
    let mode = OutputMode {
        size: (1920, 1080).into(),
        refresh: 60_000,
    };
    output.change_current_state(Some(mode), None, None, Some((0, 0).into()));
    output.set_preferred(mode);
    output.create_global::<AppState>(&dh);

    let mut space = Space::default();
    space.map_output(&output, (0, 0));

    let socket_source =
        ListeningSocketSource::new_auto().context("failed to bind Wayland listening socket")?;
    let socket_name = socket_source.socket_name().to_os_string();
    info!(?socket_name, "headless Wayland compositor listening");

    let mut xwayland_spawned = false;
    let mut xwayland_client: Option<Client> = None;
    if enable_xwayland {
        match spawn_xwayland_with_auth(&dh) {
            Ok(Some((xwayland, client, xauth_path))) => {
                xwayland_spawned = true;
                xwayland_client = Some(client.clone());
                let xwm_loop_handle = loop_handle.clone();
                let xwm_dh = dh.clone();
                if let Err(err) = loop_handle.insert_source(xwayland, move |event, _, state| {
                    match event {
                        XWaylandEvent::Ready {
                            x11_socket,
                            display_number,
                        } => {
                            let disp = format!(":{display_number}");
                            let sock_path =
                                PathBuf::from(format!("/tmp/.X11-unix/X{display_number}"));
                            let _ = crate::session::set_mode(&sock_path, 0o600);
                            crate::session::set_x11_env(disp.clone(), xauth_path.clone());
                            match X11Wm::start_wm(
                                xwm_loop_handle.clone(),
                                &xwm_dh,
                                x11_socket,
                                client.clone(),
                            ) {
                                Ok(wm) => {
                                    state.xwm = Some(wm);
                                    let x11_display = crate::x11_selection::X11Display::new(
                                        display_number,
                                        xauth_path.clone(),
                                    );
                                    x11_display.prepare_props();
                                    state.x11_display = Some(x11_display);
                                    state.xwayland_scale = sanitize_scale(state.display_scale);
                                    state.apply_xwayland_scale();
                                    info!(
                                        display = %disp,
                                        xauthority = ?xauth_path,
                                        scale = state.xwayland_scale,
                                        "embedded XWayland window manager ready"
                                    );
                                }
                                Err(err) => {
                                    warn!(
                                        error = ?err,
                                        display = %disp,
                                        "failed to attach X11 window manager to XWayland"
                                    );
                                }
                            }
                            state.initial_x11_settled = true;
                            state.maybe_launch_initial_command();
                        }
                        XWaylandEvent::Error => {
                            warn!("XWayland exited unexpectedly; clearing X11 state and continuing Wayland-only");
                            state.cleanup_xwayland_state();
                            state.initial_x11_settled = true;
                            state.maybe_launch_initial_command();
                        }
                    }
                }) {
                    warn!(error = ?err, "failed to insert XWayland event source; continuing Wayland-only");
                    xwayland_spawned = false;
                }
            }
            Ok(None) => {}
            Err(err) => {
                warn!(error = %err, "failed to start XWayland; continuing in Wayland-only mode");
            }
        }
    }

    let pending_initial_command = command;

    let mut state = AppState {
        display_handle: dh.clone(),
        loop_handle: loop_handle.clone(),
        socket_name: socket_name.clone(),
        cmd_tx,
        compositor_state,
        shm_state,
        dmabuf_state,
        dmabuf_global,
        gpu,
        gpu_trim_timer_armed: false,
        syncobj_state,
        readback_jobs: HashMap::new(),
        next_readback_job: 0,
        surface_readbacks: HashMap::new(),
        xdg_shell_state,
        xdg_decoration_state,
        _xdg_dialog_state: xdg_dialog_state,
        kde_decoration_state,
        seat_state,
        data_device_state,
        primary_selection_state,
        data_control_state,
        cursor_shape_state,
        _tablet_manager_state: tablet_manager_state,
        fractional_scale_manager_state,
        viewporter_state,
        _presentation_state: presentation_state,
        text_inputs: TextInputs::default(),
        sent_text_field: None,
        sent_cursor: None,
        sent_clipboard: None,
        sent_primary: None,
        primary_serial: 0,
        _pointer_constraints_state: pointer_constraints_state,
        idle_notifier_state,
        idle_inhibitors: Default::default(),
        output_manager_state,
        xwayland_shell_state,
        xdg_activation_state,
        pending_clicks: Vec::new(),
        focus_order: HashMap::new(),
        focus_counter: 0,
        xwm: None,
        host_drag: None,
        outgoing_drag: None,
        seen_drag_source: None,
        x11_drag_settling: None,
        last_pointer_motion: None,
        x11_display: None,
        xwayland_client,
        output,
        output_size: (1920, 1080),
        output_scale: 1,
        display_scale: 1.0,
        xwayland_scale: 1.0,
        downscale_hidpi: true,
        downscaler: BoxDownscaler::default(),
        downscale_pool: Vec::new(),
        seat,
        space,
        popups: PopupManager::default(),
        next_window_id: 1,
        focused_window_id: 1,
        last_focused_x11_window_id: None,
        pressed_buttons: HashSet::new(),
        next_x11_pos: (100, 100),
        cursor_surface: None,
        last_cursor_bitmap: None,
        tablets: HashMap::new(),
        tablet_tools: HashMap::new(),
        clipboard_owner: SelectionOwner::None,
        clipboard_data: None,
        owned_clipboard_offer: None,
        pending_clipboard: None,
        primary_owner: SelectionOwner::None,
        primary_data: None,
        pending_primary_mime: None,
        pending_initial_command,
        initial_x11_settled: !xwayland_spawned,
        initial_session_ready: false,
        start_time: Instant::now(),
        surface_to_window: HashMap::new(),
        surface_buffers: HashMap::new(),
        surface_buffer_gens: HashMap::new(),
        next_buffer_gen: 0,
        surface_damage: HashMap::new(),
        shm_frames: HashMap::new(),
        shm_uploads: HashMap::new(),
        pending_kde_decorations: HashMap::new(),
        windows: HashMap::new(),
        popup_windows: HashMap::new(),
        x11_windows: HashMap::new(),
        x11_popups: HashMap::new(),
        ledger: Ledger::default(),
        x11_id_by_win: HashMap::new(),
        launched_apps: BTreeMap::new(),
        next_server_launch_id: 1_000_000,
        event_tx,
    };

    event_loop
        .handle()
        .insert_source(socket_source, |client_stream, _, state| {
            if let Err(err) = state
                .display_handle
                .insert_client(client_stream, Arc::new(ClientState::default()))
            {
                warn!(error = %err, "failed to insert Wayland client");
            }
        })
        .context("failed to insert Wayland socket source")?;

    event_loop
        .handle()
        .insert_source(
            Generic::new(display, Interest::READ, Mode::Level),
            |_, display, state| {
                unsafe {
                    if let Err(err) = display.get_mut().dispatch_clients(state) {
                        warn!(error = %err, "Wayland dispatch_clients error");
                    }
                }
                state.poll_pending_selections();
                Ok(PostAction::Continue)
            },
        )
        .context("failed to insert Wayland display source")?;

    event_loop
        .handle()
        .insert_source(cmd_rx, |event, _, state| {
            if let channel::Event::Msg(cmd) = event {
                state.handle_command(cmd);
            }
        })
        .map_err(|e| anyhow::anyhow!("failed to insert compositor command channel: {e:?}"))?;

    let _ = ready_tx.send(Ok(socket_name.clone()));

    const FRAME_INTERVAL: Duration = Duration::from_nanos(16_666_667);
    // Fallback if XWayland or the session never reports ready (portal startup waits up to
    // a few seconds for its D-Bus names).
    let initial_cmd_deadline = Instant::now() + Duration::from_secs(5);
    let mut last_frame_tick = Instant::now() - FRAME_INTERVAL;
    let mut tick_count = 0u64;

    loop {
        let timeout = FRAME_INTERVAL.saturating_sub(last_frame_tick.elapsed());
        event_loop.dispatch(timeout, &mut state)?;
        if !state.pending_initial_command.is_empty() && Instant::now() >= initial_cmd_deadline {
            warn!(
                xwayland_ready = state.initial_x11_settled,
                session_ready = state.initial_session_ready,
                "timed out waiting for XWayland/session startup; launching initial command anyway"
            );
            let cmd = std::mem::take(&mut state.pending_initial_command);
            spawn_gui_command(&state.socket_name, &cmd);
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
            let elapsed = state.start_time.elapsed();
            tick_count += 1;
            // Clients such as Chromium time their next frame by this feedback, not by the frame
            // callback; without it their clock drifts against the ticks.
            let presented_at = monotonic_now().saturating_sub(last_frame_tick.elapsed());
            let toplevels = state
                .windows
                .values()
                .filter_map(|w| w.window.toplevel().map(|t| t.wl_surface().clone()));
            let popups = state
                .popup_windows
                .values()
                .map(|p| p.surface.wl_surface().clone());
            let x11 = state
                .x11_windows
                .values()
                .filter_map(|x| x.surface.wl_surface());
            let x11_popups = state
                .x11_popups
                .values()
                .filter_map(|x| x.surface.wl_surface());
            for surface in toplevels.chain(popups).chain(x11).chain(x11_popups) {
                present_surface_tree(
                    &surface,
                    &state.output,
                    presented_at,
                    FRAME_INTERVAL,
                    tick_count,
                );
            }
            for tracked in state.windows.values() {
                tracked
                    .window
                    .send_frame(&state.output, elapsed, Some(Duration::ZERO), |_, _| {
                        Some(state.output.clone())
                    });
            }
            for popup in state.popup_windows.values() {
                send_frames_surface_tree(
                    popup.surface.wl_surface(),
                    &state.output,
                    elapsed,
                    Some(Duration::ZERO),
                    |_, _| Some(state.output.clone()),
                );
            }
            for xwin in state.x11_windows.values() {
                if let Some(wl) = xwin.surface.wl_surface() {
                    send_frames_surface_tree(
                        &wl,
                        &state.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(state.output.clone()),
                    );
                }
            }
            for xpop in state.x11_popups.values() {
                if let Some(wl) = xpop.surface.wl_surface() {
                    send_frames_surface_tree(
                        &wl,
                        &state.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(state.output.clone()),
                    );
                }
            }
            if let Some(ref cs) = state.cursor_surface {
                if cs.alive() {
                    send_frames_surface_tree(
                        cs,
                        &state.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(state.output.clone()),
                    );
                } else {
                    let id = cs.id();
                    state.forget_surface_buffer(&id);
                    state.cursor_surface = None;
                    state.last_cursor_bitmap = None;
                }
            }
            let dead_tool_cursors: Vec<(u32, ObjectId)> = state
                .tablet_tools
                .iter()
                .filter_map(|(&tool_id, tool)| {
                    let cs = tool.cursor_surface.as_ref()?;
                    if cs.alive() {
                        send_frames_surface_tree(
                            cs,
                            &state.output,
                            elapsed,
                            Some(Duration::ZERO),
                            |_, _| Some(state.output.clone()),
                        );
                        None
                    } else {
                        Some((tool_id, cs.id()))
                    }
                })
                .collect();
            for (tool_id, id) in dead_tool_cursors {
                state.forget_surface_buffer(&id);
                if let Some(tool) = state.tablet_tools.get_mut(&tool_id) {
                    tool.cursor_surface = None;
                    tool.last_cursor_bitmap = None;
                }
            }
        }
        state.display_handle.flush_clients()?;
        state.popups.cleanup();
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
