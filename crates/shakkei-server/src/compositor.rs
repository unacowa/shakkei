//! Headless Smithay Wayland compositor for Shakkei.
//!
//! Runs on a dedicated `calloop` thread, accepts Wayland client connections on an
//! `WAYLAND_DISPLAY` socket, tracks `xdg_toplevel` and `xdg_popup`
//! windows, extracts committed SHM and GPU (dmabuf) frames, and forwards input/configure events.

mod activation;
mod blit;
mod buffers;
mod commands;
mod composite;
mod cursor;
mod drag;
mod events;
mod focus;
mod handle;
mod idle;
mod input;
mod keyboard;
mod launches;
mod pointer_constraint;
mod readback;
mod run;
mod scale;
mod selection;
mod share;
mod surface_tree;
mod tablet;
#[cfg(test)]
mod tests;
mod text_field;
mod windows;
mod x11;
mod xdg;

pub use activation::WindowInfo;
pub use commands::CompositorCommand;
pub(crate) use events::Replay;
pub use events::{CompositorEvent, SelectionFetcher};
pub use handle::{start_compositor, CommandSender, CompositorExited, CompositorHandle, Options};
pub(crate) use selection::{write_fd_idle, SELECTION_IO_TIMEOUT};

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::time::Instant;

use anyhow::{Context, Result};
use calloop::LoopHandle;
use shakkei_proto::WindowId;
use smithay::delegate_dispatch2;
use smithay::desktop::{PopupManager, Space, Window};
use smithay::input::keyboard::XkbConfig;
use smithay::input::{Seat, SeatState};
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDefaultDecorationMode;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_constraints::PointerConstraintsState;
use smithay::wayland::presentation::PresentationState;
use smithay::wayland::relative_pointer::RelativePointerManagerState;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::ext_data_control::DataControlState;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shell::xdg::dialog::XdgDialogState;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shm::ShmState;
use smithay::wayland::tablet_manager::TabletManagerState;
use smithay::wayland::viewporter::ViewporterState;
use smithay::wayland::xwayland_shell::XWaylandShellState;
use tokio::sync::mpsc;

use crate::gpu::FramePixels;
use crate::text_input::TextInputData;
use crate::windows::Ledger;

use activation::Activation;
use buffers::Buffers;
use composite::Downscale;
use cursor::Cursor;
use drag::Drags;
use idle::Presence;
use keyboard::KEY_REPEAT_DELAY_MS;
use launches::Launches;
use pointer_constraint::Constraint;
use readback::Gpu;
use scale::Screen;
use selection::Selections;
use share::Shares;
use tablet::Tablets;
use text_field::TextFields;
use x11::X11;
use xdg::{TrackedPopup, TrackedWindow};

/// The session as its apps see it. One thread owns it, and changes it on what apps, the client
/// and timers bring; the parts only this or that role needs are in structs of their own.
struct AppState {
    display_handle: DisplayHandle,
    loop_handle: LoopHandle<'static, Self>,
    socket_name: OsString,
    cmd_tx: CommandSender,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
    start_time: Instant,
    /// The loop ends (see [`CompositorCommand::Stop`]).
    stopping: bool,

    compositor_state: CompositorState,
    shm_state: ShmState,
    xdg_shell_state: XdgShellState,
    kde_decoration_state: KdeDecorationState,
    seat_state: SeatState<Self>,
    data_device_state: DataDeviceState,
    primary_selection_state: PrimarySelectionState,
    data_control_state: DataControlState,
    xwayland_shell_state: XWaylandShellState,

    /// What clients are told of each window and popup in the maps here and in `x11`.
    ledger: Ledger<FramePixels>,
    windows: HashMap<WindowId, TrackedWindow>,
    popup_windows: HashMap<WindowId, TrackedPopup>,
    /// The windows and popups by their `WlSurface::id()`, which is unique across clients.
    surface_to_window: HashMap<ObjectId, WindowId>,
    next_window_id: WindowId,
    focused_window_id: WindowId,
    popups: PopupManager,
    space: Space<Window>,
    /// KDE server-decoration modes set on a `WlSurface` before `xdg_surface.get_toplevel`.
    pending_kde_decorations: HashMap<ObjectId, bool>,

    seat: Seat<Self>,
    /// Pointer buttons a client has pressed and not yet released.
    pressed_buttons: HashSet<u32>,
    /// The client's last pointer move (window, surface-local position).
    last_pointer_motion: Option<(WindowId, f64, f64)>,
    cursor: Cursor,
    constraint: Constraint,

    screen: Screen,
    gpu: Gpu,
    buffers: Buffers,
    downscale: Downscale,
    tablets: Tablets,
    text_fields: TextFields,
    selections: Selections,
    drags: Drags,
    shares: Shares,
    activation: Activation,
    presence: Presence,
    launches: Launches,
    x11: X11,
}

impl AppState {
    /// The state of an empty session, with its globals on `dh`. Nothing runs yet: apps get in,
    /// and the client is heard, once their sources are in the loop (see [`run`]).
    fn new(
        dh: &DisplayHandle,
        loop_handle: LoopHandle<'static, Self>,
        socket_name: OsString,
        options: &Options,
        event_tx: mpsc::UnboundedSender<CompositorEvent>,
        cmd_tx: CommandSender,
    ) -> Result<Self> {
        let compositor_state = CompositorState::new::<Self>(dh);
        let shm_state = ShmState::new::<Self>(dh, vec![]);
        let gpu = Gpu::open(dh, &loop_handle, &options.gpu)?;
        let xdg_shell_state = XdgShellState::new::<Self>(dh);
        let kde_decoration_state =
            KdeDecorationState::new::<Self>(dh, KdeDefaultDecorationMode::Server);
        let primary_selection_state = PrimarySelectionState::new::<Self>(dh);
        // For apps that share their clipboard without a focused window: clipboard managers,
        // nested compositors, `wl-paste --watch`.
        let data_control_state =
            DataControlState::new::<Self, _>(dh, Some(&primary_selection_state), |_| true);

        // What these keep is of no use here; the globals stay.
        XdgDecorationState::new::<Self>(dh);
        XdgDialogState::new::<Self>(dh);
        CursorShapeManagerState::new::<Self>(dh);
        TabletManagerState::new::<Self>(dh);
        FractionalScaleManagerState::new::<Self>(dh);
        ViewporterState::new::<Self>(dh);
        PresentationState::new::<Self>(dh, libc::CLOCK_MONOTONIC as u32);
        PointerConstraintsState::new::<Self>(dh);
        RelativePointerManagerState::new::<Self>(dh);
        OutputManagerState::new_with_xdg_output::<Self>(dh);
        dh.create_global::<Self, ZwpTextInputManagerV3, _>(1, TextInputData);

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(dh, "shakkei-seat");
        // A repeat rate of 0 tells apps (and Xwayland) not to repeat keys themselves: the
        // client repeats held keys at its local delay and rate and sends each repeat
        // (`CompositorCommand::KeyRepeat`), so a release delayed by the network cannot make
        // apps repeat a key that was only tapped.
        seat.add_keyboard(XkbConfig::default(), KEY_REPEAT_DELAY_MS, 0)
            .context("failed to add virtual keyboard to seat")?;
        seat.add_pointer();

        let screen = Screen::new(dh);
        let mut space = Space::default();
        space.map_output(&screen.output, (0, 0));

        Ok(Self {
            display_handle: dh.clone(),
            loop_handle: loop_handle.clone(),
            socket_name,
            cmd_tx,
            event_tx,
            start_time: Instant::now(),
            stopping: false,
            compositor_state,
            shm_state,
            xdg_shell_state,
            kde_decoration_state,
            seat_state,
            data_device_state: DataDeviceState::new::<Self>(dh),
            primary_selection_state,
            data_control_state,
            xwayland_shell_state: XWaylandShellState::new::<Self>(dh),
            ledger: Ledger::default(),
            windows: HashMap::new(),
            popup_windows: HashMap::new(),
            surface_to_window: HashMap::new(),
            next_window_id: 1,
            focused_window_id: 1,
            popups: PopupManager::default(),
            space,
            pending_kde_decorations: HashMap::new(),
            seat,
            pressed_buttons: HashSet::new(),
            last_pointer_motion: None,
            cursor: Cursor::default(),
            constraint: Constraint::default(),
            screen,
            gpu,
            buffers: Buffers::default(),
            downscale: Downscale::default(),
            tablets: Tablets::default(),
            text_fields: TextFields::default(),
            selections: Selections::default(),
            drags: Drags::default(),
            shares: Shares::default(),
            activation: Activation::new(dh),
            presence: Presence::new(dh, loop_handle, options.presence),
            launches: Launches::new(options.command.clone()),
            x11: X11::default(),
        })
    }
}

delegate_dispatch2!(AppState);
