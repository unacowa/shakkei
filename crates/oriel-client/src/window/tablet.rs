//! Graphics tablets: their tools' input to the server, and the cursors of the tools.

use std::collections::{HashMap, HashSet};

use oriel_proto::{
    ControlMessage, TabletToolFrame, TabletToolType, WindowId, MAX_CURSOR_DIM, TABLET_CAP_DISTANCE,
    TABLET_CAP_PRESSURE, TABLET_CAP_ROTATION, TABLET_CAP_SLIDER, TABLET_CAP_TILT, TABLET_CAP_WHEEL,
};
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::seat::pointer::{cursor_shape::CursorShapeManager, CursorIcon};
use wayland_client::globals::GlobalList;
use wayland_client::protocol::{wl_seat, wl_shm, wl_surface};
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
    viewporter::client::wp_viewport::WpViewport,
};

use super::cursor::{cursor_icon_to_wp_shape, ActiveCursor};
use super::ClientApp;

pub(super) struct ClientTablet {
    pub(super) proxy: ZwpTabletV2,
    name: String,
    usb_id: Option<(u32, u32)>,
    path: Option<String>,
    pub(super) announced: bool,
}

impl ClientTablet {
    pub(super) fn added(&self, tablet_id: u32) -> ControlMessage {
        ControlMessage::TabletAdded {
            tablet_id,
            name: self.name.clone(),
            usb_id: self.usb_id,
            path: self.path.clone(),
        }
    }
}

pub(super) struct ClientTabletTool {
    pub(super) proxy: ZwpTabletToolV2,
    tool_type: TabletToolType,
    hardware_serial: u64,
    hardware_id_wacom: u64,
    capabilities: u32,
    pub(super) announced: bool,
    pub(super) current_window_id: Option<WindowId>,
    pub(super) last_pos: Option<(f64, f64)>,
    last_proximity_in_serial: u32,
    pub(super) tip_down: bool,
    pub(super) pressed_buttons: HashSet<u32>,
    pub(super) border_resize_active: bool,
    pub(super) last_cursor: ActiveCursor,
    pub(super) cursor_shape_device: Option<WpCursorShapeDeviceV1>,
    pub(super) cursor_surface: Option<wl_surface::WlSurface>,
    pub(super) cursor_viewport: Option<WpViewport>,
    pending: TabletToolFrame,
}

impl ClientTabletTool {
    pub(super) fn added(&self, tool_id: u32) -> ControlMessage {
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
        if let Some(vp) = self.cursor_viewport.take() {
            vp.destroy();
        }
        if let Some(surf) = self.cursor_surface.take() {
            surf.destroy();
        }
        self.proxy.destroy();
    }
}

pub(super) struct Tablets {
    manager: Option<ZwpTabletManagerV2>,
    cursor_shapes: Option<CursorShapeManager>,
    seat: Option<ZwpTabletSeatV2>,
    next_tablet_id: u32,
    next_tool_id: u32,
    pub(super) tablets: HashMap<u32, ClientTablet>,
    /// By the id of the Wayland object.
    tablet_ids: HashMap<u32, u32>,
    pub(super) tools: HashMap<u32, ClientTabletTool>,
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
    pub(super) fn apply_tablet_tool_cursor(&mut self, tool_id: u32) {
        let Self {
            wl,
            tablets,
            cursor,
            ..
        } = self;
        let Some(tool) = tablets.tools.get_mut(&tool_id) else {
            return;
        };
        if tool.current_window_id.is_none() || tool.last_proximity_in_serial == 0 {
            return;
        }
        let serial = tool.last_proximity_in_serial;
        let (w, h, lw, lh, hotspot_x, hotspot_y, bgra) = match &tool.last_cursor {
            ActiveCursor::Hidden => {
                tool.proxy.set_cursor(serial, None, 0, 0);
                return;
            }
            ActiveCursor::Named(icon) => {
                // Named tablet cursors require `wp_cursor_shape_manager_v1`.
                if let Some(dev) = &tool.cursor_shape_device {
                    dev.set_shape(serial, cursor_icon_to_wp_shape(*icon, dev.version()));
                }
                return;
            }
            ActiveCursor::Bitmap {
                width,
                height,
                logical_width,
                logical_height,
                hotspot_x,
                hotspot_y,
                bgra,
            } => (
                *width,
                *height,
                (*logical_width).max(1),
                (*logical_height).max(1),
                *hotspot_x,
                *hotspot_y,
                bgra.as_slice(),
            ),
        };
        let Some(byte_len) = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(4))
            .map(|n| n as usize)
        else {
            return;
        };
        if w == 0 || h == 0 || w > MAX_CURSOR_DIM || h > MAX_CURSOR_DIM || bgra.len() < byte_len {
            return;
        }
        let surf = tool
            .cursor_surface
            .get_or_insert_with(|| wl.compositor_state.create_surface(&wl.qh))
            .clone();
        if tool.cursor_viewport.is_none() {
            if let Some(vp_mgr) = &wl.viewporter {
                tool.cursor_viewport = Some(vp_mgr.get_viewport(&surf, &wl.qh, ()));
            }
        }
        let stride = (w * 4) as i32;
        if let Ok((buffer, canvas)) =
            cursor
                .pool
                .create_buffer(w as i32, h as i32, stride, wl_shm::Format::Argb8888)
        {
            canvas[..byte_len].copy_from_slice(&bgra[..byte_len]);
            if let Some(vp) = &tool.cursor_viewport {
                surf.set_buffer_scale(1);
                vp.set_destination(lw as i32, lh as i32);
            } else if w % lw == 0 && h % lh == 0 && (w / lw) == (h / lh) {
                surf.set_buffer_scale((w / lw).max(1) as i32);
            } else {
                surf.set_buffer_scale(1);
            }
            if buffer.attach_to(&surf).is_ok() {
                tool.proxy
                    .set_cursor(serial, Some(&surf), hotspot_x, hotspot_y);
                surf.damage_buffer(0, 0, w as i32, h as i32);
                surf.commit();
            }
        }
    }

    fn set_tablet_tool_named_cursor(&mut self, tool_id: u32, icon: CursorIcon) {
        let Some(tool) = self.tablets.tools.get(&tool_id) else {
            return;
        };
        if tool.current_window_id.is_none() || tool.last_proximity_in_serial == 0 {
            return;
        }
        if let Some(dev) = &tool.cursor_shape_device {
            dev.set_shape(
                tool.last_proximity_in_serial,
                cursor_icon_to_wp_shape(icon, dev.version()),
            );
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
                        cursor_surface: None,
                        cursor_viewport: None,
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
        let proxy_id = proxy.id().protocol_id();
        let Some(&tablet_id) = state.tablets.tablet_ids.get(&proxy_id) else {
            return;
        };
        match event {
            zwp_tablet_v2::Event::Name { name } => {
                if let Some(t) = state.tablets.tablets.get_mut(&tablet_id) {
                    t.name = name;
                }
            }
            zwp_tablet_v2::Event::Id { vid, pid } => {
                if let Some(t) = state.tablets.tablets.get_mut(&tablet_id) {
                    t.usb_id = Some((vid, pid));
                }
            }
            zwp_tablet_v2::Event::Path { path } => {
                if let Some(t) = state.tablets.tablets.get_mut(&tablet_id) {
                    if t.path.is_none() {
                        t.path = Some(path);
                    }
                }
            }
            zwp_tablet_v2::Event::Done => {
                if let Some(t) = state.tablets.tablets.get_mut(&tablet_id) {
                    t.announced = true;
                    let _ = state.ctrl_tx.send(t.added(tablet_id));
                }
            }
            zwp_tablet_v2::Event::Removed => {
                state.tablets.tablet_ids.remove(&proxy_id);
                if let Some(t) = state.tablets.tablets.remove(&tablet_id) {
                    if t.announced {
                        let _ = state
                            .ctrl_tx
                            .send(ControlMessage::TabletRemoved { tablet_id });
                    }
                    t.proxy.destroy();
                }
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
        let proxy_id = proxy.id().protocol_id();
        let Some(&tool_id) = state.tablets.tool_ids.get(&proxy_id) else {
            return;
        };
        match event {
            zwp_tablet_tool_v2::Event::Type {
                tool_type: WEnum::Value(ty),
            } => {
                let mapped = match ty {
                    zwp_tablet_tool_v2::Type::Pen => TabletToolType::Pen,
                    zwp_tablet_tool_v2::Type::Eraser => TabletToolType::Eraser,
                    zwp_tablet_tool_v2::Type::Brush => TabletToolType::Brush,
                    zwp_tablet_tool_v2::Type::Pencil => TabletToolType::Pencil,
                    zwp_tablet_tool_v2::Type::Airbrush => TabletToolType::Airbrush,
                    zwp_tablet_tool_v2::Type::Finger => TabletToolType::Finger,
                    zwp_tablet_tool_v2::Type::Mouse => TabletToolType::Mouse,
                    zwp_tablet_tool_v2::Type::Lens => TabletToolType::Lens,
                    _ => TabletToolType::Pen,
                };
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.tool_type = mapped;
                }
            }
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.hardware_serial =
                        ((hardware_serial_hi as u64) << 32) | (hardware_serial_lo as u64);
                }
            }
            zwp_tablet_tool_v2::Event::HardwareIdWacom {
                hardware_id_hi,
                hardware_id_lo,
            } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.hardware_id_wacom =
                        ((hardware_id_hi as u64) << 32) | (hardware_id_lo as u64);
                }
            }
            zwp_tablet_tool_v2::Event::Capability {
                capability: WEnum::Value(cap),
            } => {
                let bit = match cap {
                    zwp_tablet_tool_v2::Capability::Tilt => TABLET_CAP_TILT,
                    zwp_tablet_tool_v2::Capability::Pressure => TABLET_CAP_PRESSURE,
                    zwp_tablet_tool_v2::Capability::Distance => TABLET_CAP_DISTANCE,
                    zwp_tablet_tool_v2::Capability::Rotation => TABLET_CAP_ROTATION,
                    zwp_tablet_tool_v2::Capability::Slider => TABLET_CAP_SLIDER,
                    zwp_tablet_tool_v2::Capability::Wheel => TABLET_CAP_WHEEL,
                    _ => 0,
                };
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.capabilities |= bit;
                }
            }
            zwp_tablet_tool_v2::Event::Done => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.announced = true;
                    let _ = state.ctrl_tx.send(tool.added(tool_id));
                }
            }
            zwp_tablet_tool_v2::Event::Removed => {
                state.tablets.tool_ids.remove(&proxy_id);
                if let Some(mut tool) = state.tablets.tools.remove(&tool_id) {
                    if tool.announced {
                        let _ = state
                            .ctrl_tx
                            .send(ControlMessage::TabletToolRemoved { tool_id });
                    }
                    tool.destroy();
                }
            }
            zwp_tablet_tool_v2::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                state.input.last_input_serial = serial;
                let surf_id = surface.id().protocol_id();
                let Some(&window_id) = state.surface_to_remote.get(&surf_id) else {
                    return;
                };
                let tablet_proxy_id = tablet.id().protocol_id();
                let Some(&tablet_id) = state.tablets.tablet_ids.get(&tablet_proxy_id) else {
                    return;
                };
                let mut flush_out = None;
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    if tool.pending.proximity_out && tool.announced {
                        flush_out = Some(std::mem::replace(
                            &mut tool.pending,
                            TabletToolFrame {
                                tool_id,
                                ..Default::default()
                            },
                        ));
                    }
                    tool.last_proximity_in_serial = serial;
                    tool.current_window_id = Some(window_id);
                    tool.last_cursor = ActiveCursor::Named(CursorIcon::Default);
                    tool.border_resize_active = false;
                    tool.pending.proximity_in = Some((tablet_id, window_id));
                    tool.pending.window_id = Some(window_id);
                }
                if let Some(out_frame) = flush_out {
                    if !out_frame.is_empty() {
                        let _ = state
                            .ctrl_tx
                            .send(ControlMessage::TabletToolFrame(out_frame));
                    }
                }
                state.apply_tablet_tool_cursor(tool_id);
            }
            zwp_tablet_tool_v2::Event::ProximityOut => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.window_id = tool.pending.window_id.or(tool.current_window_id);
                    tool.border_resize_active = false;
                    tool.last_cursor = ActiveCursor::Named(CursorIcon::Default);
                    tool.last_proximity_in_serial = 0;
                    tool.tip_down = false;
                    tool.pressed_buttons.clear();
                    tool.current_window_id = None;
                    tool.last_pos = None;
                    tool.pending.proximity_out = true;
                }
            }
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                let mut cursor_action = None;
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.last_pos = Some((x, y));
                    tool.pending.motion = Some((x, y));
                    if let Some(window_id) = tool.current_window_id {
                        let resize_icon = state
                            .windows
                            .get(&window_id)
                            .filter(|_| !tool.tip_down && tool.pressed_buttons.is_empty())
                            .and_then(|win| win.border_resize_edge(x, y).map(|(_, icon)| icon));
                        if let Some(icon) = resize_icon {
                            tool.border_resize_active = true;
                            cursor_action = Some(Some(icon));
                        } else if tool.border_resize_active {
                            tool.border_resize_active = false;
                            cursor_action = Some(None);
                        }
                    }
                }
                match cursor_action {
                    Some(Some(icon)) => state.set_tablet_tool_named_cursor(tool_id, icon),
                    Some(None) => state.apply_tablet_tool_cursor(tool_id),
                    None => {}
                }
            }
            zwp_tablet_tool_v2::Event::Down { serial } => {
                state.input.last_button_serial = serial;
                state.input.last_input_serial = serial;
                let Some(tool) = state.tablets.tools.get_mut(&tool_id) else {
                    return;
                };
                if let Some(window_id) = tool.current_window_id {
                    state.input.focused_window_id = window_id;
                    if !tool.tip_down {
                        if let (Some(seat), Some(win), Some((x, y))) = (
                            &state.input.seat,
                            state.windows.get(&window_id),
                            tool.last_pos,
                        ) {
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
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    if tool.tip_down {
                        tool.tip_down = false;
                        tool.pending.tip_events.push(false);
                    }
                }
            }
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.pressure = Some(pressure);
                }
            }
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.distance = Some(distance);
                }
            }
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.tilt = Some((tilt_x, tilt_y));
                }
            }
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.rotation = Some(degrees);
                }
            }
            zwp_tablet_tool_v2::Event::Slider { position } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.slider = Some(position);
                }
            }
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    tool.pending.wheel = Some((degrees, clicks));
                }
            }
            zwp_tablet_tool_v2::Event::Button {
                serial,
                button,
                state: WEnum::Value(btn_state),
            } => {
                state.input.last_button_serial = serial;
                state.input.last_input_serial = serial;
                let pressed = btn_state == zwp_tablet_tool_v2::ButtonState::Pressed;
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    if let Some(window_id) = tool.current_window_id {
                        state.input.focused_window_id = window_id;
                    }
                    if pressed {
                        tool.pressed_buttons.insert(button);
                    } else {
                        tool.pressed_buttons.remove(&button);
                    }
                    tool.pending.buttons.push((button, pressed));
                }
            }
            zwp_tablet_tool_v2::Event::Frame { time } => {
                if let Some(tool) = state.tablets.tools.get_mut(&tool_id) {
                    let mut frame = std::mem::replace(
                        &mut tool.pending,
                        TabletToolFrame {
                            tool_id,
                            ..Default::default()
                        },
                    );
                    frame.time_ms = time;
                    frame.window_id = frame.window_id.or(tool.current_window_id);
                    if tool.announced && !frame.is_empty() {
                        let _ = state.ctrl_tx.send(ControlMessage::TabletToolFrame(frame));
                    }
                }
            }
            _ => {}
        }
    }
}
