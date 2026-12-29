//! Headless Smithay Wayland compositor for Oriel.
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
mod readback;
mod run;
mod scale;
mod selection;
mod surface_tree;
mod tablet;
mod text_field;
mod windows;
mod x11;
mod xdg;

pub use activation::WindowInfo;
pub use commands::CompositorCommand;
pub(crate) use events::Replay;
pub use events::{CompositorEvent, SelectionFetcher};
pub use handle::{start_compositor, CommandSender, CompositorExited, CompositorHandle};
pub(crate) use selection::{write_fd_idle, SELECTION_IO_TIMEOUT};

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use calloop::channel::Sender as CalloopSender;
use calloop::LoopHandle;
use oriel_proto::text_input::TextField;
use oriel_proto::WindowId;
use smithay::delegate_dispatch2;
use smithay::desktop::{PopupManager, Space, Window};
use smithay::input::tablet::{Tablet, TabletDescriptor};
use smithay::input::{Seat, SeatState};
use smithay::output::Output;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Client, DisplayHandle};
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::dmabuf::{DmabufGlobal, DmabufState};
use smithay::wayland::drm_syncobj::DrmSyncobjState;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::idle_notify::IdleNotifierState;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_constraints::PointerConstraintsState;
use smithay::wayland::presentation::PresentationState;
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
use smithay::wayland::xdg_activation::XdgActivationState;
use smithay::wayland::xwayland_shell::XWaylandShellState;
use smithay::xwayland::xwm::X11Window;
use smithay::xwayland::X11Wm;
use tokio::sync::mpsc;

use crate::downscale::BoxDownscaler;
use crate::gpu::{FramePixels, GpuImporter};
use crate::shm_frames::ShmFrames;
use crate::text_input::TextInputs;
use crate::windows::Ledger;

use activation::PendingClick;
use buffers::{ShmUpload, SurfaceDamageState};
use drag::{HostDragState, OutgoingDrag};
use launches::LaunchedApp;
use readback::ReadbackJob;
use selection::{ClipboardRequest, HostClipboard, SelectionOwner};
use tablet::ServerTabletTool;
use x11::{TrackedX11Popup, TrackedX11Window};
use xdg::{TrackedPopup, TrackedWindow};

#[allow(dead_code)]
struct AppState {
    display_handle: DisplayHandle,
    loop_handle: LoopHandle<'static, Self>,
    socket_name: OsString,
    cmd_tx: CalloopSender<CompositorCommand>,
    compositor_state: CompositorState,
    shm_state: ShmState,
    dmabuf_state: DmabufState,
    /// `zwp_linux_dmabuf_v1` global, present only when a GPU is available.
    dmabuf_global: Option<DmabufGlobal>,
    /// Offscreen GPU renderer reading client dmabufs back into CPU frames.
    gpu: Option<GpuImporter>,
    /// Whether the on-demand idle GPU trim timer is currently armed.
    gpu_trim_timer_armed: bool,
    /// `wp_linux_drm_syncobj_v1` (explicit sync), when the GPU's kernel driver supports it.
    syncobj_state: Option<DrmSyncobjState>,
    /// Dmabuf readbacks for commits not yet applied, by job id.
    readback_jobs: HashMap<u64, ReadbackJob>,
    next_readback_job: u64,
    /// Readback job ids per surface, in commit order.
    surface_readbacks: HashMap<ObjectId, VecDeque<u64>>,
    xdg_shell_state: XdgShellState,
    xdg_decoration_state: XdgDecorationState,
    _xdg_dialog_state: XdgDialogState,
    kde_decoration_state: KdeDecorationState,
    seat_state: SeatState<Self>,
    data_device_state: DataDeviceState,
    primary_selection_state: PrimarySelectionState,
    data_control_state: DataControlState,
    cursor_shape_state: CursorShapeManagerState,
    _tablet_manager_state: TabletManagerState,
    fractional_scale_manager_state: FractionalScaleManagerState,
    viewporter_state: ViewporterState,
    _presentation_state: PresentationState,
    text_inputs: TextInputs,
    /// The text field the client was last told of, and its window.
    sent_text_field: Option<(WindowId, TextField)>,
    /// The pointer's cursor, the session's clipboard and its primary selection as clients
    /// were last told, for those that connect later.
    sent_cursor: Option<CompositorEvent>,
    sent_clipboard: Option<CompositorEvent>,
    sent_primary: Option<CompositorEvent>,
    /// Counts the primary selections there have been.
    primary_serial: u64,
    _pointer_constraints_state: PointerConstraintsState,
    /// Absent if apps are not to know when the user is away.
    idle_notifier_state: Option<IdleNotifierState<Self>>,
    idle_inhibitors: crate::idle_inhibit::IdleInhibitors,
    output_manager_state: OutputManagerState,
    xwayland_shell_state: XWaylandShellState,
    xdg_activation_state: XdgActivationState,
    /// See [`PendingClick`].
    pending_clicks: Vec<PendingClick>,
    /// When each window was last activated (a counter), for raising an app's most recent one.
    focus_order: HashMap<WindowId, u64>,
    focus_counter: u64,
    xwm: Option<X11Wm>,
    /// The client's drag in progress over the session's apps, see `start_host_drag`.
    host_drag: Option<Arc<HostDragState>>,
    /// A session app's drag continued on the client's desktop: our id for its data and the
    /// app's source, which the client reads from (see `CompositorCommand::ReadSelection`).
    outgoing_drag: Option<OutgoingDrag>,
    /// The source of the drag in the session that `note_drag_source` last looked at (its
    /// address), so each drag is looked at once.
    seen_drag_source: Option<usize>,
    /// An X11 app's drag whose file list is being read: set once read (see
    /// `settle_x11_drag`).
    x11_drag_settling: Option<Arc<AtomicBool>>,
    /// The client's last pointer move (window, surface-local position).
    last_pointer_motion: Option<(WindowId, f64, f64)>,
    /// The embedded XWayland, for reading X11 selections `xwm` cannot convert.
    x11_display: Option<crate::x11_selection::X11Display>,
    xwayland_client: Option<Client>,
    output: Output,
    output_size: (i32, i32),
    output_scale: i32,
    display_scale: f64,
    xwayland_scale: f64,
    /// See [`CompositorCommand::SetServerDownscale`].
    downscale_hidpi: bool,
    downscaler: BoxDownscaler,
    /// Recent downscaled frames, reused once nothing else holds them.
    downscale_pool: Vec<Arc<Vec<u8>>>,
    seat: Seat<Self>,
    space: Space<Window>,
    popups: PopupManager,
    next_window_id: WindowId,
    focused_window_id: WindowId,
    last_focused_x11_window_id: Option<WindowId>,
    /// Pointer buttons a client has pressed and not yet released.
    pressed_buttons: HashSet<u32>,
    next_x11_pos: (i32, i32),
    cursor_surface: Option<WlSurface>,
    last_cursor_bitmap: Option<(u32, u32, u32, u32, i32, i32, Vec<u8>)>,
    tablets: HashMap<u32, (TabletDescriptor, Tablet)>,
    tablet_tools: HashMap<u32, ServerTabletTool>,
    clipboard_owner: SelectionOwner,
    clipboard_data: Option<HostClipboard>,
    /// Our id for the session app's current clipboard selection, as offered to the client.
    owned_clipboard_offer: Option<u64>,
    pending_clipboard: Option<ClipboardRequest>,
    primary_owner: SelectionOwner,
    primary_data: Option<HostClipboard>,
    pending_primary_mime: Option<String>,
    /// The command to launch once [`Self::initial_x11_settled`] and
    /// [`Self::initial_session_ready`] (see [`AppState::maybe_launch_initial_command`]).
    pending_initial_command: Vec<String>,
    /// XWayland is ready, failed, or not used, so X11 apps find their `DISPLAY`.
    initial_x11_settled: bool,
    /// [`CompositorCommand::SessionReady`] arrived.
    initial_session_ready: bool,
    start_time: Instant,
    /// Map from `WlSurface::id()` (`ObjectId`, unique across clients) -> WindowId (for toplevels & popups).
    surface_to_window: HashMap<ObjectId, WindowId>,
    /// Cached CPU or VRAM-resident frame per `WlSurface::id()`.
    surface_buffers: HashMap<ObjectId, (u32, u32, FramePixels)>,
    /// Generation of each entry in `surface_buffers`, bumped whenever a new buffer is stored.
    surface_buffer_gens: HashMap<ObjectId, u64>,
    next_buffer_gen: u64,
    /// Damage reported per `WlSurface::id()` since its frame was last composited.
    surface_damage: HashMap<ObjectId, SurfaceDamageState>,
    /// Reusable frames of each surface that commits `wl_shm` buffers.
    shm_frames: HashMap<ObjectId, ShmFrames>,
    /// Surfaces with large `wl_shm` buffers, which may be taken into VRAM.
    shm_uploads: HashMap<ObjectId, ShmUpload>,
    /// KDE server-decoration modes set on a `WlSurface` before `xdg_surface.get_toplevel`.
    pending_kde_decorations: HashMap<ObjectId, bool>,
    windows: HashMap<WindowId, TrackedWindow>,
    popup_windows: HashMap<WindowId, TrackedPopup>,
    x11_windows: HashMap<WindowId, TrackedX11Window>,
    x11_popups: HashMap<WindowId, TrackedX11Popup>,
    /// What clients are told of each window and popup in the four maps above.
    ledger: Ledger<FramePixels>,
    x11_id_by_win: HashMap<X11Window, WindowId>,
    launched_apps: BTreeMap<u64, LaunchedApp>,
    next_server_launch_id: u64,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
}

delegate_dispatch2!(AppState);
