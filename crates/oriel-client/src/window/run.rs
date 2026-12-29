//! Binds the globals of the host compositor and runs the event loop.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use anyhow::{Context, Result};
use oriel_proto::ControlMessage;
use smithay_client_toolkit::activation::{ActivationHandler, ActivationState};
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::data_device_manager::DataDeviceManagerState;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::PrimarySelectionManagerState;
use smithay_client_toolkit::reexports::{
    calloop::{
        channel::{self},
        EventLoop,
    },
    calloop_wayland_source::WaylandSource,
};
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::seat::{
    pointer::{cursor_shape::CursorShapeManager, CursorIcon},
    SeatState,
};
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shm::{slot::SlotPool, Shm};
use smithay_client_toolkit::subcompositor::SubcompositorState;
use tokio::sync::mpsc;
use wayland_client::globals::registry_queue_init;
use wayland_client::{Connection, QueueHandle};
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::{
    self, ExtIdleNotifierV1,
};
use wayland_protocols::wp::{
    fractional_scale::v1::client::wp_fractional_scale_manager_v1::{
        self, WpFractionalScaleManagerV1,
    },
    presentation_time::client::wp_presentation::WpPresentation,
    tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2,
    viewporter::client::{
        wp_viewport::{self, WpViewport},
        wp_viewporter::{self, WpViewporter},
    },
};
use wayland_protocols::xdg::{
    dialog::v1::client::{
        xdg_dialog_v1::{self, XdgDialogV1},
        xdg_wm_dialog_v1::{self, XdgWmDialogV1},
    },
    toplevel_icon::v1::client::{
        xdg_toplevel_icon_manager_v1::{self, XdgToplevelIconManagerV1},
        xdg_toplevel_icon_v1::XdgToplevelIconV1,
    },
    toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::{self, XdgToplevelTagManagerV1},
};

use crate::gpu_buffers::{Formats, GpuBuffers};
use crate::hosts::RenderScaleCap;
use crate::text_input::TextInput;

use super::cursor::ActiveCursor;
use super::keep::Keep;
use super::stats_overlay::StatsShortcut;
use super::{ClientApp, UiReceiver};

/// Run the native `smithay-client-toolkit` Wayland event loop on the current thread.
pub fn run_event_loop(
    ui_rx: UiReceiver,
    ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
    max_scale: RenderScaleCap,
) -> Result<()> {
    let UiReceiver {
        rx: ui_rx,
        latest_frames,
    } = ui_rx;
    let conn =
        Connection::connect_to_env().context("failed to connect to local Wayland display")?;
    let (globals, event_queue) =
        registry_queue_init(&conn).context("failed to initialize Wayland registry queue")?;
    let qh = event_queue.handle();

    let mut event_loop: EventLoop<ClientApp> =
        EventLoop::try_new().context("failed to create calloop EventLoop")?;
    let loop_handle = event_loop.handle();

    WaylandSource::new(conn.clone(), event_queue)
        .insert(loop_handle.clone())
        .map_err(|e| anyhow::anyhow!("failed to insert WaylandSource: {e:?}"))?;

    loop_handle
        .insert_source(ui_rx, |event, _, app| match event {
            channel::Event::Msg(ui_ev) => app.handle_ui_event(ui_ev),
            channel::Event::Closed => app.exit = true,
        })
        .map_err(|e| anyhow::anyhow!("failed to insert UI event channel: {e:?}"))?;

    let compositor_state =
        CompositorState::bind(&globals, &qh).context("wl_compositor not available")?;
    let xdg_shell = XdgShell::bind(&globals, &qh).context("xdg_wm_base not available")?;
    let shm = Shm::bind(&globals, &qh).context("wl_shm not available")?;
    let data_device_manager_state = DataDeviceManagerState::bind(&globals, &qh).ok();
    let primary_selection_manager_state = PrimarySelectionManagerState::bind(&globals, &qh).ok();
    let activation = ActivationState::bind(&globals, &qh).ok();
    let toplevel_icon_manager: Option<XdgToplevelIconManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let toplevel_tag_manager: Option<XdgToplevelTagManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let dialog_manager: Option<XdgWmDialogV1> = globals.bind(&qh, 1..=1, ()).ok();
    let fractional_scale_manager: Option<WpFractionalScaleManagerV1> =
        globals.bind(&qh, 1..=1, ()).ok();
    let viewporter: Option<WpViewporter> = globals.bind(&qh, 1..=1, ()).ok();
    let subcompositor =
        SubcompositorState::bind(compositor_state.wl_compositor().clone(), &globals, &qh).ok();
    let presentation: Option<WpPresentation> = globals.bind(&qh, 1..=1, ()).ok();
    let settings = &oriel_proto::config::get().client;
    let idle_notifier: Option<ExtIdleNotifierV1> = settings
        .share_activity
        .then(|| globals.bind(&qh, 1..=1, ()).ok())
        .flatten();
    // Version 3 lists the formats as events; later ones need a feedback object for that.
    let gpu_buffers = settings
        .gpu_buffers
        .then(|| globals.bind(&qh, 3..=3, Formats).ok().map(GpuBuffers::new))
        .flatten();
    let tablet_manager: Option<ZwpTabletManagerV2> = globals.bind(&qh, 1..=1, ()).ok();
    let text_input = TextInput::bind(&globals, &qh);
    let cursor_shape_manager = CursorShapeManager::bind(&globals, &qh).ok();
    let pool = SlotPool::new(1920 * 1080 * 4, &shm).context("failed to create SlotPool")?;
    let icon_pool =
        SlotPool::new(128 * 128 * 4 * 4, &shm).context("failed to create icon SlotPool")?;

    let mut app = ClientApp {
        registry_state: RegistryState::new(&globals),
        seat_state: SeatState::new(&globals, &qh),
        output_state: OutputState::new(&globals, &qh),
        compositor_state,
        xdg_shell,
        shm,
        data_device_manager_state,
        primary_selection_manager_state,
        activation,
        toplevel_icon_manager,
        toplevel_tag_manager,
        mark_windows: settings.mark_windows,
        dialog_manager,
        fractional_scale_manager,
        viewporter,
        subcompositor,
        presentation,
        idle_notifier,
        idle_notification: None,
        gpu_buffers,
        stats_drawn: None,
        stats_shortcut: StatsShortcut::default(),
        tablet_manager,
        cursor_shape_manager,
        tablet_seat: None,
        next_tablet_id: 1,
        next_tool_id: 1,
        tablets: HashMap::new(),
        tablet_proxy_to_id: HashMap::new(),
        tablet_tools: HashMap::new(),
        tool_proxy_to_id: HashMap::new(),
        max_scale,
        last_sent_display_scale: 0.0,
        pool,
        icon_pool,
        app_icons: Vec::new(),
        app_icons_requested: false,
        decoded_icon_cache: HashMap::new(),
        conn,
        qh,
        seat: None,
        keyboard: None,
        loop_handle: loop_handle.clone(),
        themed_pointer: None,
        custom_cursor_surface: None,
        custom_cursor_viewport: None,
        data_device: None,
        copy_paste_source: None,
        primary_selection_device: None,
        primary_selection_source: None,
        text_input,
        focused_window_id: 1,
        pointer_window_id: 1,
        last_button_serial: 0,
        last_input_serial: 0,
        last_pointer_enter_serial: 0,
        pressed_buttons: HashSet::new(),
        last_cursor: ActiveCursor::Named(CursorIcon::Default),
        border_resize_active: false,
        windows: HashMap::new(),
        popups: HashMap::new(),
        surface_to_remote: HashMap::new(),
        latest_frames,
        ctrl_tx,
        keep: Keep::default(),
        clipboard: None,
        clipboard_confirmed: false,
        source_marker: format!(
            "{}{:016x}",
            oriel_proto::selection::SOURCE_MARKER_PREFIX,
            oriel_proto::xfer::random_u64()
        ),
        incoming_drag: None,
        finishing_drags: HashMap::new(),
        outgoing_drag: None,
        last_primary: String::new(),
        exit: false,
    };

    while !app.exit {
        event_loop.dispatch(Duration::from_millis(16), &mut app)?;
        app.flush_pending_resizes();
        app.update_stats_overlays();
    }

    Ok(())
}

/// Only `activate` is used: the client never asks for tokens of its own.
impl ActivationHandler for ClientApp {
    type RequestUdata = ();

    fn new_token(
        &mut self,
        _token: String,
        _data: &smithay_client_toolkit::activation::RequestData<()>,
    ) {
    }
}

impl Dispatch2<XdgToplevelIconManagerV1, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &XdgToplevelIconManagerV1,
        _event: xdg_toplevel_icon_manager_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<XdgToplevelTagManagerV1, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &XdgToplevelTagManagerV1,
        _event: xdg_toplevel_tag_manager_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<XdgWmDialogV1, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &XdgWmDialogV1,
        _event: xdg_wm_dialog_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<XdgDialogV1, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &XdgDialogV1,
        _event: xdg_dialog_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<XdgToplevelIconV1, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &XdgToplevelIconV1,
        _event: wayland_protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<WpFractionalScaleManagerV1, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &WpFractionalScaleManagerV1,
        _event: wp_fractional_scale_manager_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<ExtIdleNotifierV1, ClientApp> for () {
    fn event(
        &self,
        _app: &mut ClientApp,
        _proxy: &ExtIdleNotifierV1,
        _event: ext_idle_notifier_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<WpViewporter, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &WpViewporter,
        _event: wp_viewporter::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<WpViewport, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &WpViewport,
        _event: wp_viewport::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}
