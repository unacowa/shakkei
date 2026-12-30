//! Graphics tablets: their tools' input to the server, and the cursors of the tools.

use std::collections::{HashMap, HashSet};

use shakkei_proto::{
    ControlMessage, TabletToolFrame, TabletToolType, WindowId, TABLET_CAP_DISTANCE,
    TABLET_CAP_PRESSURE, TABLET_CAP_ROTATION, TABLET_CAP_SLIDER, TABLET_CAP_TILT, TABLET_CAP_WHEEL,
};
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::seat::pointer::{cursor_shape::CursorShapeManager, CursorIcon};
use smithay_client_toolkit::shm::slot::SlotPool;
use tokio::sync::mpsc;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::wl_seat;
use wayland_client::{event_created_child, Connection, Proxy, QueueHandle, WEnum};
use wayland_protocols::wp::{
    cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1,
    tablet::zv2::client::{
        zwp_tablet_manager_v2::{self, ZwpTabletManagerV2},
        zwp_tablet_pad_group_v2::{self, ZwpTabletPadGroupV2},
        zwp_tablet_pad_ring_v2::{self, ZwpTabletPadRingV2},
        zwp_tablet_pad_strip_v2::{self, ZwpTabletPadStripV2},
        zwp_tablet_pad_v2::{self, ZwpTabletPadV2},
        zwp_tablet_seat_v2::{self, ZwpTabletSeatV2},
        zwp_tablet_tool_v2::{self, ZwpTabletToolV2},
        zwp_tablet_v2::{self, ZwpTabletV2},
    },
};

use super::cursor::{cursor_icon_to_wp_shape, ActiveCursor, CursorSurface};
use super::wayland::Wayland;
use super::ClientApp;

struct ClientTablet {
    proxy: ZwpTabletV2,
    name: String,
    usb_id: Option<(u32, u32)>,
    path: Option<String>,
    announced: bool,
}

impl ClientTablet {
    fn added(&self, tablet_id: u32) -> ControlMessage {
        ControlMessage::TabletAdded {
            tablet_id,
            name: self.name.clone(),
            usb_id: self.usb_id,
            path: self.path.clone(),
        }
    }
}

struct ClientTabletTool {
    proxy: ZwpTabletToolV2,
    tool_type: TabletToolType,
    hardware_serial: u64,
    hardware_id_wacom: u64,
    capabilities: u32,
    announced: bool,
    current_window_id: Option<WindowId>,
    last_pos: Option<(f64, f64)>,
    last_proximity_in_serial: u32,
    tip_down: bool,
    pressed_buttons: HashSet<u32>,
    border_resize_active: bool,
    last_cursor: ActiveCursor,
    cursor_shape_device: Option<WpCursorShapeDeviceV1>,
    cursor_surface: CursorSurface,
    pending: TabletToolFrame,
}

impl ClientTabletTool {
    fn added(&self, tool_id: u32) -> ControlMessage {
        ControlMessage::TabletToolAdded {
            tool_id,
            tool_type: self.tool_type,
            hardware_serial: self.hardware_serial,
            hardware_id_wacom: self.hardware_id_wacom,
            capabilities: self.capabilities,
        }
    }

    fn destroy(&mut self) {
        if let Some(dev) = self.cursor_shape_device.take() {
            dev.destroy();
        }
        self.cursor_surface.destroy();
        self.proxy.destroy();
    }

    /// Everything since the last frame, which starts a new one.
    fn take_frame(&mut self, tool_id: u32) -> TabletToolFrame {
        let next = TabletToolFrame {
            tool_id,
            ..Default::default()
        };
        std::mem::replace(&mut self.pending, next)
    }

    /// It is no longer over a window.
    fn left_window(&mut self) {
        self.current_window_id = None;
        self.border_resize_active = false;
        self.tip_down = false;
        self.pressed_buttons.clear();
        self.last_pos = None;
    }

    /// The serial to set the cursor with, while it is over a window.
    fn cursor_serial(&self) -> Option<u32> {
        let serial = self.last_proximity_in_serial;
        (self.current_window_id.is_some() && serial != 0).then_some(serial)
    }

    /// Show the cursor the remote app wants.
    fn show_cursor(&mut self, pool: &mut SlotPool, wl: &Wayland) {
        let Some(serial) = self.cursor_serial() else {
            return;
        };
        match &self.last_cursor {
            ActiveCursor::Hidden => self.proxy.set_cursor(serial, None, 0, 0),
            ActiveCursor::Named(icon) => self.show_named_cursor(*icon),
            ActiveCursor::Bitmap(image) => {
                let (x, y) = (image.hotspot_x, image.hotspot_y);
                let set = |surface: &_| self.proxy.set_cursor(serial, Some(surface), x, y);
                self.cursor_surface.show(image, pool, wl, set);
            }
        }
    }

    /// Needs `wp_cursor_shape_manager_v1`.
    fn show_named_cursor(&self, icon: CursorIcon) {
        if let (Some(serial), Some(dev)) = (self.cursor_serial(), &self.cursor_shape_device) {
            dev.set_shape(serial, cursor_icon_to_wp_shape(icon, dev.version()));
        }
    }
}

pub(super) struct Tablets {
    manager: Option<ZwpTabletManagerV2>,
    cursor_shapes: Option<CursorShapeManager>,
    seat: Option<ZwpTabletSeatV2>,
    next_tablet_id: u32,
    next_tool_id: u32,
    tablets: HashMap<u32, ClientTablet>,
    /// By the id of the Wayland object.
    tablet_ids: HashMap<u32, u32>,
    tools: HashMap<u32, ClientTabletTool>,
    /// By the id of the Wayland object.
    tool_ids: HashMap<u32, u32>,
}

impl Tablets {
    pub(super) fn bind(globals: &GlobalList, qh: &QueueHandle<ClientApp>) -> Self {
        Self {
            manager: globals.bind(qh, 1..=1, ()).ok(),
            cursor_shapes: CursorShapeManager::bind(globals, qh).ok(),
            seat: None,
            next_tablet_id: 1,
            next_tool_id: 1,
            tablets: HashMap::new(),
            tablet_ids: HashMap::new(),
            tools: HashMap::new(),
            tool_ids: HashMap::new(),
        }
    }

    /// Tell a server that was not there when they were found.
    pub(super) fn announce(&self, ctrl_tx: &mpsc::UnboundedSender<ControlMessage>) {
        for (&tablet_id, tablet) in self.tablets.iter().filter(|(_, t)| t.announced) {
            let _ = ctrl_tx.send(tablet.added(tablet_id));
        }
        for (&tool_id, tool) in self.tools.iter().filter(|(_, t)| t.announced) {
            let _ = ctrl_tx.send(tool.added(tool_id));
        }
    }

    pub(super) fn window_closed(&mut self, window_id: WindowId) {
        for tool in self.tools.values_mut() {
            if tool.current_window_id == Some(window_id) {
                tool.left_window();
            }
        }
    }

    pub(super) fn destroy(&mut self) {
        for (_, mut tool) in self.tools.drain() {
            tool.destroy();
        }
        self.tool_ids.clear();
        for (_, tablet) in self.tablets.drain() {
            tablet.proxy.destroy();
        }
        self.tablet_ids.clear();
        if let Some(ts) = self.seat.take() {
            ts.destroy();
        }
        if let Some(mgr) = self.manager.take() {
            mgr.destroy();
        }
    }
}

impl ClientApp {
    /// The remote app under a tool wants another cursor for it.
    pub(super) fn tablet_tool_cursor_changed(&mut self, tool_id: u32, cursor: ActiveCursor) {
        if let Some(tool) = self.tablets.tools.get_mut(&tool_id) {
            tool.last_cursor = cursor;
            if !tool.border_resize_active {
                tool.show_cursor(&mut self.cursor.pool, &self.wl);
            }
        }
    }

    pub(super) fn ensure_tablet_seat(&mut self, qh: &QueueHandle<Self>, seat: &wl_seat::WlSeat) {
        if self.tablets.seat.is_none() {
            if let Some(mgr) = &self.tablets.manager {
                self.tablets.seat = Some(mgr.get_tablet_seat(seat, qh, ()));
            }
        }
    }
}

impl Dispatch2<ZwpTabletSeatV2, ClientApp> for () {
    fn event(
        &self,
        state: &mut ClientApp,
        _proxy: &ZwpTabletSeatV2,
        event: zwp_tablet_seat_v2::Event,
        _conn: &Connection,
        qh: &QueueHandle<ClientApp>,
    ) {
        match event {
            zwp_tablet_seat_v2::Event::TabletAdded { id } => {
                let tablet_id = state.tablets.next_tablet_id;
                state.tablets.next_tablet_id = state.tablets.next_tablet_id.wrapping_add(1).max(1);
                let proxy_id = id.id().protocol_id();
                state.tablets.tablet_ids.insert(proxy_id, tablet_id);
                state.tablets.tablets.insert(
                    tablet_id,
                    ClientTablet {
                        proxy: id,
                        name: String::new(),
                        usb_id: None,
                        path: None,
                        announced: false,
                    },
                );
            }
            zwp_tablet_seat_v2::Event::ToolAdded { id } => {
                let tool_id = state.tablets.next_tool_id;
                state.tablets.next_tool_id = state.tablets.next_tool_id.wrapping_add(1).max(1);
                let proxy_id = id.id().protocol_id();
                let cursor_shape_device = state.tablets.cursor_shapes.as_ref().map(|mgr| {
                    mgr.inner().get_tablet_tool_v2(
                        &id,
                        qh,
                        smithay_client_toolkit::globals::GlobalData,
                    )
                });
                state.tablets.tool_ids.insert(proxy_id, tool_id);
                state.tablets.tools.insert(
                    tool_id,
                    ClientTabletTool {
                        proxy: id,
                        tool_type: TabletToolType::Pen,
                        hardware_serial: 0,
                        hardware_id_wacom: 0,
                        capabilities: 0,
                        announced: false,
                        current_window_id: None,
                        last_pos: None,
                        last_proximity_in_serial: 0,
                        tip_down: false,
                        pressed_buttons: HashSet::new(),
                        border_resize_active: false,
                        last_cursor: ActiveCursor::Named(CursorIcon::Default),
                        cursor_shape_device,
                        cursor_surface: CursorSurface::default(),
                        pending: TabletToolFrame {
                            tool_id,
                            ..Default::default()
                        },
                    },
                );
            }
            zwp_tablet_seat_v2::Event::PadAdded { id } => {
                id.destroy();
            }
            _ => {}
        }
    }

    event_created_child!(ClientApp, ZwpTabletSeatV2, [
        zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (ZwpTabletV2, ()),
        zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (ZwpTabletToolV2, ()),
        zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (ZwpTabletPadV2, ()),
    ]);
}

impl Dispatch2<ZwpTabletPadV2, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &ZwpTabletPadV2,
        event: zwp_tablet_pad_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        if let zwp_tablet_pad_v2::Event::Group { pad_group } = event {
            pad_group.destroy();
        }
    }

    event_created_child!(ClientApp, ZwpTabletPadV2, [
        zwp_tablet_pad_v2::EVT_GROUP_OPCODE => (ZwpTabletPadGroupV2, ()),
    ]);
}

impl Dispatch2<ZwpTabletPadGroupV2, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &ZwpTabletPadGroupV2,
        event: zwp_tablet_pad_group_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        match event {
            zwp_tablet_pad_group_v2::Event::Ring { ring } => ring.destroy(),
            zwp_tablet_pad_group_v2::Event::Strip { strip } => strip.destroy(),
            _ => {}
        }
    }

    event_created_child!(ClientApp, ZwpTabletPadGroupV2, [
        zwp_tablet_pad_group_v2::EVT_RING_OPCODE => (ZwpTabletPadRingV2, ()),
        zwp_tablet_pad_group_v2::EVT_STRIP_OPCODE => (ZwpTabletPadStripV2, ()),
    ]);
}

impl Dispatch2<ZwpTabletPadRingV2, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &ZwpTabletPadRingV2,
        _event: zwp_tablet_pad_ring_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<ZwpTabletPadStripV2, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &ZwpTabletPadStripV2,
        _event: zwp_tablet_pad_strip_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<ZwpTabletManagerV2, ClientApp> for () {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &ZwpTabletManagerV2,
        _event: zwp_tablet_manager_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
    }
}

impl Dispatch2<ZwpTabletV2, ClientApp> for () {
    fn event(
        &self,
        state: &mut ClientApp,
        proxy: &ZwpTabletV2,
        event: zwp_tablet_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        let ClientApp {
            tablets, ctrl_tx, ..
        } = state;
        let proxy_id = proxy.id().protocol_id();
        let Some(&tablet_id) = tablets.tablet_ids.get(&proxy_id) else {
            return;
        };
        let Some(tablet) = tablets.tablets.get_mut(&tablet_id) else {
            return;
        };
        match event {
            zwp_tablet_v2::Event::Name { name } => tablet.name = name,
            zwp_tablet_v2::Event::Id { vid, pid } => tablet.usb_id = Some((vid, pid)),
            zwp_tablet_v2::Event::Path { path } => {
                tablet.path.get_or_insert(path);
            }
            zwp_tablet_v2::Event::Done => {
                tablet.announced = true;
                let _ = ctrl_tx.send(tablet.added(tablet_id));
            }
            zwp_tablet_v2::Event::Removed => {
                if tablet.announced {
                    let _ = ctrl_tx.send(ControlMessage::TabletRemoved { tablet_id });
                }
                tablet.proxy.destroy();
                tablets.tablet_ids.remove(&proxy_id);
                tablets.tablets.remove(&tablet_id);
            }
            _ => {}
        }
    }
}

impl Dispatch2<ZwpTabletToolV2, ClientApp> for () {
    fn event(
        &self,
        state: &mut ClientApp,
        proxy: &ZwpTabletToolV2,
        event: zwp_tablet_tool_v2::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        let ClientApp {
            wl,
            input,
            cursor,
            tablets,
            windows,
            surface_to_remote,
            ctrl_tx,
            ..
        } = state;
        let proxy_id = proxy.id().protocol_id();
        let Some(&tool_id) = tablets.tool_ids.get(&proxy_id) else {
            return;
        };
        let Some(tool) = tablets.tools.get_mut(&tool_id) else {
            return;
        };
        match event {
            zwp_tablet_tool_v2::Event::Type {
                tool_type: WEnum::Value(ty),
            } => {
                tool.tool_type = match ty {
                    zwp_tablet_tool_v2::Type::Eraser => TabletToolType::Eraser,
                    zwp_tablet_tool_v2::Type::Brush => TabletToolType::Brush,
                    zwp_tablet_tool_v2::Type::Pencil => TabletToolType::Pencil,
                    zwp_tablet_tool_v2::Type::Airbrush => TabletToolType::Airbrush,
                    zwp_tablet_tool_v2::Type::Finger => TabletToolType::Finger,
                    zwp_tablet_tool_v2::Type::Mouse => TabletToolType::Mouse,
                    zwp_tablet_tool_v2::Type::Lens => TabletToolType::Lens,
                    _ => TabletToolType::Pen,
                };
            }
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi: hi,
                hardware_serial_lo: lo,
            } => tool.hardware_serial = (u64::from(hi) << 32) | u64::from(lo),
            zwp_tablet_tool_v2::Event::HardwareIdWacom {
                hardware_id_hi: hi,
                hardware_id_lo: lo,
            } => tool.hardware_id_wacom = (u64::from(hi) << 32) | u64::from(lo),
            zwp_tablet_tool_v2::Event::Capability {
                capability: WEnum::Value(cap),
            } => {
                tool.capabilities |= match cap {
                    zwp_tablet_tool_v2::Capability::Tilt => TABLET_CAP_TILT,
                    zwp_tablet_tool_v2::Capability::Pressure => TABLET_CAP_PRESSURE,
                    zwp_tablet_tool_v2::Capability::Distance => TABLET_CAP_DISTANCE,
                    zwp_tablet_tool_v2::Capability::Rotation => TABLET_CAP_ROTATION,
                    zwp_tablet_tool_v2::Capability::Slider => TABLET_CAP_SLIDER,
                    zwp_tablet_tool_v2::Capability::Wheel => TABLET_CAP_WHEEL,
                    _ => 0,
                };
            }
            zwp_tablet_tool_v2::Event::Done => {
                tool.announced = true;
                let _ = ctrl_tx.send(tool.added(tool_id));
            }
            zwp_tablet_tool_v2::Event::Removed => {
                if tool.announced {
                    let _ = ctrl_tx.send(ControlMessage::TabletToolRemoved { tool_id });
                }
                tool.destroy();
                tablets.tool_ids.remove(&proxy_id);
                tablets.tools.remove(&tool_id);
            }
            zwp_tablet_tool_v2::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                input.last_input_serial = serial;
                let Some(&window_id) = surface_to_remote.get(&surface.id().protocol_id()) else {
                    return;
                };
                let Some(&tablet_id) = tablets.tablet_ids.get(&tablet.id().protocol_id()) else {
                    return;
                };
                // Leaving the last window is an event of its own.
                if tool.pending.proximity_out && tool.announced {
                    let left = tool.take_frame(tool_id);
                    if !left.is_empty() {
                        let _ = ctrl_tx.send(ControlMessage::TabletToolFrame(left));
                    }
                }
                tool.last_proximity_in_serial = serial;
                tool.current_window_id = Some(window_id);
                tool.last_cursor = ActiveCursor::Named(CursorIcon::Default);
                tool.border_resize_active = false;
                tool.pending.proximity_in = Some((tablet_id, window_id));
                tool.pending.window_id = Some(window_id);
                tool.show_cursor(&mut cursor.pool, wl);
            }
            zwp_tablet_tool_v2::Event::ProximityOut => {
                tool.pending.window_id = tool.pending.window_id.or(tool.current_window_id);
                tool.pending.proximity_out = true;
                tool.last_cursor = ActiveCursor::Named(CursorIcon::Default);
                tool.last_proximity_in_serial = 0;
                tool.left_window();
            }
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                tool.last_pos = Some((x, y));
                tool.pending.motion = Some((x, y));
                let Some(window_id) = tool.current_window_id else {
                    return;
                };
                let resize_edge = windows
                    .get(&window_id)
                    .filter(|_| !tool.tip_down && tool.pressed_buttons.is_empty())
                    .and_then(|win| win.border_resize_edge(x, y));
                if let Some((_, icon)) = resize_edge {
                    tool.border_resize_active = true;
                    tool.show_named_cursor(icon);
                } else if tool.border_resize_active {
                    tool.border_resize_active = false;
                    tool.show_cursor(&mut cursor.pool, wl);
                }
            }
            zwp_tablet_tool_v2::Event::Down { serial } => {
                input.last_button_serial = serial;
                input.last_input_serial = serial;
                if let Some(window_id) = tool.current_window_id {
                    input.focused_window_id = window_id;
                    if !tool.tip_down {
                        if let (Some(seat), Some(win), Some((x, y))) =
                            (&input.seat, windows.get(&window_id), tool.last_pos)
                        {
                            if let Some((edge, _)) = win.border_resize_edge(x, y) {
                                win.window.resize(seat, serial, edge);
                                return;
                            }
                        }
                    }
                }
                tool.tip_down = true;
                tool.pending.tip_events.push(true);
            }
            zwp_tablet_tool_v2::Event::Up => {
                if tool.tip_down {
                    tool.tip_down = false;
                    tool.pending.tip_events.push(false);
                }
            }
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                tool.pending.pressure = Some(pressure);
            }
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                tool.pending.distance = Some(distance);
            }
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                tool.pending.tilt = Some((tilt_x, tilt_y));
            }
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                tool.pending.rotation = Some(degrees);
            }
            zwp_tablet_tool_v2::Event::Slider { position } => {
                tool.pending.slider = Some(position);
            }
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                tool.pending.wheel = Some((degrees, clicks));
            }
            zwp_tablet_tool_v2::Event::Button {
                serial,
                button,
                state: WEnum::Value(state),
            } => {
                input.last_button_serial = serial;
                input.last_input_serial = serial;
                if let Some(window_id) = tool.current_window_id {
                    input.focused_window_id = window_id;
                }
                let pressed = state == zwp_tablet_tool_v2::ButtonState::Pressed;
                if pressed {
                    tool.pressed_buttons.insert(button);
                } else {
                    tool.pressed_buttons.remove(&button);
                }
                tool.pending.buttons.push((button, pressed));
            }
            zwp_tablet_tool_v2::Event::Frame { time } => {
                let mut frame = tool.take_frame(tool_id);
                frame.time_ms = time;
                frame.window_id = frame.window_id.or(tool.current_window_id);
                if tool.announced && !frame.is_empty() {
                    let _ = ctrl_tx.send(ControlMessage::TabletToolFrame(frame));
                }
            }
            _ => {}
        }
    }
}
