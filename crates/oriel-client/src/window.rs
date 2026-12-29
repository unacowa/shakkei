//! Native Wayland rootless multi-window & unbounded `xdg_popup` presenter
//! built on `smithay-client-toolkit` (`sctk`).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use oriel_proto::selection::ReceivedClipboard;
use oriel_proto::{ControlMessage, WindowId};
use smithay_client_toolkit::activation::ActivationState;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::data_device_manager::{
    data_device::DataDevice, data_source::CopyPasteSource, DataDeviceManagerState,
};
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::{
    device::PrimarySelectionDevice, selection::PrimarySelectionSource, PrimarySelectionManagerState,
};
use smithay_client_toolkit::reexports::calloop::LoopHandle;
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::seat::{
    pointer::{cursor_shape::CursorShapeManager, ThemedPointer},
    SeatState,
};
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shm::{slot::SlotPool, Shm, ShmHandler};
use smithay_client_toolkit::subcompositor::SubcompositorState;
use smithay_client_toolkit::{delegate_dispatch2, delegate_registry, registry_handlers};
use tokio::sync::mpsc;
use wayland_client::protocol::{wl_keyboard, wl_seat, wl_surface};
use wayland_client::{Connection, QueueHandle};
use wayland_protocols::ext::idle_notify::v1::client::{
    ext_idle_notification_v1::ExtIdleNotificationV1, ext_idle_notifier_v1::ExtIdleNotifierV1,
};
use wayland_protocols::wp::{
    fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    presentation_time::client::wp_presentation::WpPresentation,
    tablet::zv2::client::{
        zwp_tablet_manager_v2::ZwpTabletManagerV2, zwp_tablet_seat_v2::ZwpTabletSeatV2,
    },
    viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter},
};
use wayland_protocols::xdg::{
    dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1,
    toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1,
    toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1,
};

use crate::gpu_buffers::GpuBuffers;
use crate::hosts::RenderScaleCap;
use crate::icon::AppIconEntry;
use crate::text_input::TextInput;
use crate::video::Mailbox;

use self::cursor::ActiveCursor;
use self::drag::{IncomingDrag, IncomingDragEvent, OutgoingDrag};
use self::keep::Keep;
use self::remote::{RemotePopup, RemoteWindow};
use self::stats_overlay::StatsShortcut;
use self::tablet::{ClientTablet, ClientTabletTool};

mod clipboard;
mod configure;
mod cursor;
mod dialogs;
mod drag;
mod events;
mod frames;
mod icons;
mod input;
mod keep;
mod remote;
mod run;
mod scale;
mod stats_overlay;
mod tablet;
mod ui_channel;

pub use run::run_event_loop;
pub use ui_channel::{create_ui_channel, ClientUiEvent, LatestFrames, UiReceiver, UiSender};

pub(crate) struct ClientApp {
    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    compositor_state: CompositorState,
    xdg_shell: XdgShell,
    shm: Shm,
    data_device_manager_state: Option<DataDeviceManagerState>,
    primary_selection_manager_state: Option<PrimarySelectionManagerState>,
    /// `xdg_activation_v1`, for raising windows with tokens the local desktop issued.
    activation: Option<ActivationState>,
    toplevel_icon_manager: Option<XdgToplevelIconManagerV1>,
    toplevel_tag_manager: Option<XdgToplevelTagManagerV1>,
    /// See [`oriel_proto::config::Client::mark_windows`].
    mark_windows: bool,
    dialog_manager: Option<XdgWmDialogV1>,
    fractional_scale_manager: Option<WpFractionalScaleManagerV1>,
    viewporter: Option<WpViewporter>,
    subcompositor: Option<SubcompositorState>,
    presentation: Option<WpPresentation>,
    idle_notifier: Option<ExtIdleNotifierV1>,
    /// Tells when the user stops and resumes using this computer, in any app.
    idle_notification: Option<ExtIdleNotificationV1>,
    /// Absent when the compositor has no `linux-dmabuf`, or the user wants none (`gpu_buffers`).
    pub(crate) gpu_buffers: Option<GpuBuffers>,
    /// When the statistics were last drawn.
    stats_drawn: Option<Instant>,
    stats_shortcut: StatsShortcut,
    tablet_manager: Option<ZwpTabletManagerV2>,
    cursor_shape_manager: Option<CursorShapeManager>,
    tablet_seat: Option<ZwpTabletSeatV2>,
    next_tablet_id: u32,
    next_tool_id: u32,
    tablets: HashMap<u32, ClientTablet>,
    tablet_proxy_to_id: HashMap<u32, u32>,
    tablet_tools: HashMap<u32, ClientTabletTool>,
    tool_proxy_to_id: HashMap<u32, u32>,
    max_scale: RenderScaleCap,
    last_sent_display_scale: f64,
    pool: SlotPool,
    icon_pool: SlotPool,
    app_icons: Vec<AppIconEntry>,
    app_icons_requested: bool,
    decoded_icon_cache: HashMap<String, Vec<(u32, i32, Vec<u8>)>>,
    conn: Connection,
    qh: QueueHandle<Self>,

    seat: Option<wl_seat::WlSeat>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    /// Drives the local key repeat timer (see `ControlMessage::KeyRepeat`).
    loop_handle: LoopHandle<'static, ClientApp>,
    themed_pointer: Option<ThemedPointer>,
    custom_cursor_surface: Option<wl_surface::WlSurface>,
    custom_cursor_viewport: Option<WpViewport>,
    data_device: Option<DataDevice>,
    copy_paste_source: Option<CopyPasteSource>,
    primary_selection_device: Option<PrimarySelectionDevice>,
    primary_selection_source: Option<PrimarySelectionSource>,
    /// The local input method, for the remote apps' text fields.
    text_input: TextInput,
    focused_window_id: WindowId,
    pointer_window_id: WindowId,
    last_button_serial: u32,
    last_input_serial: u32,
    last_pointer_enter_serial: u32,
    pressed_buttons: HashSet<u32>,
    last_cursor: ActiveCursor,
    border_resize_active: bool,

    windows: HashMap<WindowId, RemoteWindow>,
    popups: HashMap<WindowId, RemotePopup>,
    surface_to_remote: HashMap<u32, WindowId>,
    latest_frames: Mailbox,

    ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
    keep: Keep,
    /// The server's clipboard our `copy_paste_source` offers.
    clipboard: Option<(ReceivedClipboard, crate::xfer::SelectionFetcher)>,
    /// The compositor echoed `copy_paste_source` back as the selection, so it took it. A
    /// compositor ignores a selection set while none of our windows has keyboard focus;
    /// an unconfirmed one is set again on the next keyboard enter.
    clipboard_confirmed: bool,
    /// A type only our own clipboard sources offer, to recognise their echo exactly.
    source_marker: String,
    /// A local drag over one of our windows.
    incoming_drag: Option<IncomingDrag>,
    /// Relays of local drags dropped on a remote window, by offer id, waiting for the
    /// remote app to finish reading them.
    finishing_drags: HashMap<u64, std::sync::mpsc::Sender<IncomingDragEvent>>,
    /// A remote app's drag of files, continued on the local desktop.
    outgoing_drag: Option<OutgoingDrag>,
    last_primary: String,
    exit: bool,
}

impl Drop for ClientApp {
    fn drop(&mut self) {
        self.popups.clear();
        self.windows.clear();
        self.surface_to_remote.clear();
        self.incoming_drag = None;
        self.finishing_drags.clear();
        self.outgoing_drag = None;
        self.copy_paste_source = None;
        self.primary_selection_source = None;
        if let Some(vp) = self.custom_cursor_viewport.take() {
            vp.destroy();
        }
        if let Some(surf) = self.custom_cursor_surface.take() {
            surf.destroy();
        }
        for (_, mut tool) in self.tablet_tools.drain() {
            if let Some(dev) = tool.cursor_shape_device.take() {
                dev.destroy();
            }
            if let Some(vp) = tool.cursor_viewport.take() {
                vp.destroy();
            }
            if let Some(surf) = tool.cursor_surface.take() {
                surf.destroy();
            }
            tool.proxy.destroy();
        }
        self.tool_proxy_to_id.clear();
        for (_, tablet) in self.tablets.drain() {
            tablet.proxy.destroy();
        }
        self.tablet_proxy_to_id.clear();
        if let Some(ts) = self.tablet_seat.take() {
            ts.destroy();
        }
        if let Some(mgr) = self.tablet_manager.take() {
            mgr.destroy();
        }
        let _ = self.conn.flush();
        crate::xfer::unregister_live_sources(&self.conn);
    }
}

impl ShmHandler for ClientApp {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl ProvidesRegistryState for ClientApp {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}

delegate_dispatch2!(ClientApp);
delegate_registry!(ClientApp);
