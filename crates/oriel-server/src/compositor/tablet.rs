//! Graphics tablets: their tools, and pointer input in their place for apps that know none.

use std::collections::HashSet;
use std::path::PathBuf;

use oriel_proto::{
    TabletToolFrame, TabletToolType, WindowId, MAX_CURSOR_DIM, MAX_TABLETS, MAX_TABLET_TOOLS,
    TABLET_CAP_DISTANCE, TABLET_CAP_PRESSURE, TABLET_CAP_ROTATION, TABLET_CAP_SLIDER,
    TABLET_CAP_TILT, TABLET_CAP_WHEEL,
};
use smithay::backend::input::{
    Axis, AxisSource, ButtonState, InputTime, TabletToolCapabilities, TabletToolDescriptor,
    TabletToolType as SmithayTabletToolType,
};
use smithay::input::pointer::{AxisFrame, CursorImageStatus, CursorImageSurfaceData, MotionEvent};
use smithay::input::tablet::tool::{
    AxisFrame as TabletAxisFrame, ButtonEvent as TabletButtonEvent, DownEvent as TabletDownEvent,
    MotionEvent as TabletMotionEvent, ProximityInEvent, ProximityOutEvent, TabletToolHandle,
    UpEvent as TabletUpEvent,
};
use smithay::input::tablet::{TabletDescriptor, TabletSeatHandler, TabletSeatTrait};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::{Serial, SERIAL_COUNTER};
use smithay::wayland::compositor::with_states;
use smithay::wayland::seat::WaylandFocus;
use tracing::{debug, warn};

use super::events::CompositorEvent;
use super::focus::PointerFocusTarget;
use super::input::BTN_LEFT;
use super::surface_tree::surface_logical_size;
use super::AppState;

pub(super) struct ServerTabletTool {
    descriptor: TabletToolDescriptor,
    handle: TabletToolHandle<AppState>,
    in_proximity: bool,
    active_tablet_id: Option<u32>,
    pub(super) current_window_id: Option<WindowId>,
    last_pos: Option<(f64, f64)>,
    emulating_pointer: bool,
    emulated_tip_down: bool,
    emulated_buttons: HashSet<u32>,
    native_tip_down: bool,
    native_buttons: HashSet<u32>,
    pub(super) cursor_surface: Option<WlSurface>,
    pub(super) last_cursor_bitmap: Option<(u32, u32, u32, u32, i32, i32, Vec<u8>)>,
    /// Its cursor as clients were last told.
    pub(super) sent_cursor: Option<CompositorEvent>,
}

fn tablet_tool_type_to_smithay(tool_type: TabletToolType) -> SmithayTabletToolType {
    match tool_type {
        // Smithay's `From<TabletToolType> for zwp_tablet_tool_v2::Type` has no Finger variant.
        TabletToolType::Pen | TabletToolType::Finger => SmithayTabletToolType::Pen,
        TabletToolType::Eraser => SmithayTabletToolType::Eraser,
        TabletToolType::Brush => SmithayTabletToolType::Brush,
        TabletToolType::Pencil => SmithayTabletToolType::Pencil,
        TabletToolType::Airbrush => SmithayTabletToolType::Airbrush,
        TabletToolType::Mouse => SmithayTabletToolType::Mouse,
        TabletToolType::Lens => SmithayTabletToolType::Lens,
    }
}

fn tablet_caps_to_smithay(caps: u32) -> TabletToolCapabilities {
    let mut out = TabletToolCapabilities::empty();
    if caps & TABLET_CAP_TILT != 0 {
        out |= TabletToolCapabilities::TILT;
    }
    if caps & TABLET_CAP_PRESSURE != 0 {
        out |= TabletToolCapabilities::PRESSURE;
    }
    if caps & TABLET_CAP_DISTANCE != 0 {
        out |= TabletToolCapabilities::DISTANCE;
    }
    if caps & TABLET_CAP_ROTATION != 0 {
        out |= TabletToolCapabilities::ROTATION;
    }
    if caps & TABLET_CAP_SLIDER != 0 {
        out |= TabletToolCapabilities::SLIDER;
    }
    if caps & TABLET_CAP_WHEEL != 0 {
        out |= TabletToolCapabilities::WHEEL;
    }
    out
}

impl AppState {
    /// The tablet tools that act as the pointer in the focused window.
    pub(super) fn emulating_tools(&self) -> Vec<u32> {
        let focused = Some(self.focused_window_id);
        let emulating =
            |t: &ServerTabletTool| t.emulating_pointer && t.current_window_id == focused;
        let tools = self.tablet_tools.iter().filter(|(_, t)| emulating(t));
        tools.map(|(&tool_id, _)| tool_id).collect()
    }

    pub(super) fn emit_tablet_cursor_surface_bitmap(&mut self, tool_id: u32, surf: &WlSurface) {
        let Some((w, h, surf_pixels)) = self.surface_buffers.get(&surf.id()) else {
            return;
        };
        if *w == 0 || *h == 0 || *w > MAX_CURSOR_DIM || *h > MAX_CURSOR_DIM {
            return;
        }
        let bgra = surf_pixels.to_cpu_bgra();
        let (logical_w, logical_h) = surface_logical_size(surf, *w, *h);
        let (hotspot_x, hotspot_y) = with_states(surf, |states| {
            states
                .data_map
                .get::<CursorImageSurfaceData>()
                .and_then(|d| d.lock().ok())
                .map(|attrs| (attrs.hotspot.x, attrs.hotspot.y))
                .unwrap_or((0, 0))
        });
        let Some(tool) = self.tablet_tools.get_mut(&tool_id) else {
            return;
        };
        if tool.last_cursor_bitmap.as_ref().is_some_and(
            |(lw, lh, llogw, llogh, lhx, lhy, lbgra)| {
                *lw == *w
                    && *lh == *h
                    && *llogw == logical_w
                    && *llogh == logical_h
                    && *lhx == hotspot_x
                    && *lhy == hotspot_y
                    && lbgra == bgra.as_ref()
            },
        ) {
            return;
        }
        let (width, height) = (*w, *h);
        let bgra = (*bgra).clone();
        tool.last_cursor_bitmap = Some((
            width,
            height,
            logical_w,
            logical_h,
            hotspot_x,
            hotspot_y,
            bgra.clone(),
        ));
        self.send_cursor(CompositorEvent::TabletToolCursorBitmap {
            tool_id,
            width,
            height,
            logical_width: logical_w,
            logical_height: logical_h,
            hotspot_x,
            hotspot_y,
            bgra,
        });
    }

    pub(super) fn emit_emulated_tablet_cursor_update(&mut self, visible: bool, shape_name: &str) {
        for tool_id in self.emulating_tools() {
            self.send_cursor(CompositorEvent::TabletToolCursorUpdate {
                tool_id,
                visible,
                shape_name: shape_name.to_string(),
            });
        }
    }

    pub(super) fn any_emulated_tool_holds(&self, exclude_tool: Option<u32>, button: u32) -> bool {
        self.tablet_tools.iter().any(|(&tid, t)| {
            Some(tid) != exclude_tool
                && t.emulating_pointer
                && (t.emulated_buttons.contains(&button)
                    || (button == BTN_LEFT && t.emulated_tip_down))
        })
    }
}

impl TabletSeatHandler for AppState {
    type ToolFocus = PointerFocusTarget;

    fn tablet_tool_image(&mut self, tool: &TabletToolDescriptor, image: CursorImageStatus) {
        let Some((&tool_id, _)) = self
            .tablet_tools
            .iter()
            .find(|(_, t)| &t.descriptor == tool)
        else {
            return;
        };
        match image {
            CursorImageStatus::Hidden => {
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.cursor_surface = None;
                    t.last_cursor_bitmap = None;
                }
                self.send_cursor(CompositorEvent::TabletToolCursorUpdate {
                    tool_id,
                    visible: false,
                    shape_name: String::new(),
                });
            }
            CursorImageStatus::Named(icon) => {
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.cursor_surface = None;
                    t.last_cursor_bitmap = None;
                }
                self.send_cursor(CompositorEvent::TabletToolCursorUpdate {
                    tool_id,
                    visible: true,
                    shape_name: icon.name().to_string(),
                });
            }
            CursorImageStatus::Surface(surf) => {
                let win_id = self
                    .tablet_tools
                    .get(&tool_id)
                    .and_then(|t| t.current_window_id)
                    .unwrap_or(self.focused_window_id);
                let scale = self
                    .windows
                    .get(&win_id)
                    .map(|w| w.scale_factor)
                    .unwrap_or(self.display_scale);
                Self::apply_surface_tree_scale(&surf, scale);
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.cursor_surface = Some(surf.clone());
                }
                if self.surface_buffers.contains_key(&surf.id()) {
                    self.emit_tablet_cursor_surface_bitmap(tool_id, &surf);
                } else {
                    if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                        t.last_cursor_bitmap = None;
                    }
                    self.send_cursor(CompositorEvent::TabletToolCursorUpdate {
                        tool_id,
                        visible: true,
                        shape_name: "default".to_string(),
                    });
                }
            }
        }
    }
}

impl AppState {
    pub(super) fn handle_tablet_added(
        &mut self,
        tablet_id: u32,
        name: String,
        usb_id: Option<(u32, u32)>,
        path: Option<String>,
    ) {
        if !self.tablets.contains_key(&tablet_id) && self.tablets.len() >= MAX_TABLETS {
            warn!(tablet_id, "ignoring tablet: max tablet count reached");
            return;
        }
        if let Some((old_desc, _)) = self.tablets.remove(&tablet_id) {
            self.seat.tablet_seat().remove_tablet(&old_desc);
        }
        // NOTE: Smithay's `WpTabletHandle::new_instance` emits `wp_tablet.id(usb_id.0, usb_id.1)`
        // and the `zwp_tablet_v2::id` protocol event takes `(vid, pid)`, so keep `(vid, pid)` order
        // here despite Smithay's doc comment on `TabletDescriptor::usb_id`.
        let name = oriel_proto::sanitize_tablet_string(name);
        let path = path
            .map(oriel_proto::sanitize_tablet_string)
            .filter(|s| !s.is_empty());
        let mut desc = TabletDescriptor {
            name,
            usb_id,
            syspath: path.map(PathBuf::from),
        };
        if self.tablets.values().any(|(d, _)| d == &desc) {
            desc.syspath = Some(PathBuf::from(format!("/oriel/tablet/{tablet_id}")));
        }
        let tablet = self
            .seat
            .tablet_seat()
            .add_wp_tablet(&self.display_handle, &desc);
        debug!(tablet_id, name = %desc.name, ?desc.usb_id, "tablet added");
        self.tablets.insert(tablet_id, (desc, tablet));
    }

    pub(super) fn handle_tablet_removed(&mut self, tablet_id: u32) {
        if let Some((desc, _)) = self.tablets.remove(&tablet_id) {
            self.seat.tablet_seat().remove_tablet(&desc);
            debug!(tablet_id, "tablet removed");
        }
    }

    pub(super) fn handle_tablet_tool_added(
        &mut self,
        tool_id: u32,
        tool_type: TabletToolType,
        hardware_serial: u64,
        hardware_id_wacom: u64,
        capabilities: u32,
    ) {
        if !self.tablet_tools.contains_key(&tool_id) && self.tablet_tools.len() >= MAX_TABLET_TOOLS
        {
            warn!(tool_id, "ignoring tablet tool: max tool count reached");
            return;
        }
        if self.tablet_tools.contains_key(&tool_id) {
            let serial = SERIAL_COUNTER.next_serial();
            let time_ms = self.start_time.elapsed().as_millis() as u32;
            self.handle_tablet_tool_removed(tool_id, serial, time_ms);
        }
        let mut desc = TabletToolDescriptor {
            tool_type: tablet_tool_type_to_smithay(tool_type),
            hardware_serial,
            hardware_id_wacom,
            capabilities: tablet_caps_to_smithay(capabilities),
        };
        if self.tablet_tools.values().any(|t| t.descriptor == desc) {
            let mut candidate = hardware_serial ^ ((tool_id as u64) << 32) ^ 0x5442_4c54;
            while self
                .tablet_tools
                .values()
                .any(|t| t.descriptor.hardware_serial == candidate)
            {
                candidate = candidate.wrapping_add(1);
            }
            desc.hardware_serial = candidate;
        }
        let dh = self.display_handle.clone();
        let tablet_seat = self.seat.tablet_seat();
        let handle = tablet_seat.add_wp_tool(self, &dh, &desc);
        debug!(tool_id, ?desc.tool_type, desc.hardware_serial, "tablet tool added");
        self.tablet_tools.insert(
            tool_id,
            ServerTabletTool {
                descriptor: desc,
                handle,
                in_proximity: false,
                active_tablet_id: None,
                current_window_id: None,
                last_pos: None,
                emulating_pointer: false,
                emulated_tip_down: false,
                emulated_buttons: HashSet::new(),
                native_tip_down: false,
                native_buttons: HashSet::new(),
                cursor_surface: None,
                last_cursor_bitmap: None,
                sent_cursor: None,
            },
        );
    }

    fn release_tablet_emulation(&mut self, tool_id: u32, serial: Serial, time_ms: u32) {
        let Some(tool) = self.tablet_tools.get_mut(&tool_id) else {
            return;
        };
        if !tool.emulating_pointer {
            return;
        }
        let mut held: Vec<u32> = tool.emulated_buttons.drain().collect();
        let was_tip = std::mem::take(&mut tool.emulated_tip_down);
        if was_tip && !held.contains(&BTN_LEFT) {
            held.push(BTN_LEFT);
        }
        tool.emulating_pointer = false;
        for button in held {
            if !self.pressed_buttons.contains(&button)
                && !self.any_emulated_tool_holds(Some(tool_id), button)
            {
                self.emit_raw_pointer_button(serial, time_ms, button, false);
            }
        }
        if let Some(pointer) = self.seat.get_pointer() {
            let location = pointer.current_location();
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.frame(self);
        }
    }

    pub(super) fn handle_tablet_tool_removed(
        &mut self,
        tool_id: u32,
        serial: Serial,
        time_ms: u32,
    ) {
        let Some(tool) = self.tablet_tools.get(&tool_id) else {
            return;
        };
        let desc = tool.descriptor.clone();
        let handle = tool.handle.clone();
        let was_emulating = tool.emulating_pointer;
        let was_in_prox = tool.in_proximity;
        if was_emulating {
            self.release_tablet_emulation(tool_id, serial, time_ms);
        } else if was_in_prox {
            let time = InputTime::from_millis(time_ms);
            handle.proximity_out(self, &ProximityOutEvent { serial, time });
            handle.frame(self, time);
        }
        self.tablet_tools.remove(&tool_id);
        self.seat.tablet_seat().remove_tool(&desc);
        debug!(tool_id, "tablet tool removed");
    }

    pub(super) fn release_tools_for_window(&mut self, window_id: WindowId) {
        let matching: Vec<u32> = self
            .tablet_tools
            .iter()
            .filter_map(|(&tid, t)| (t.current_window_id == Some(window_id)).then_some(tid))
            .collect();
        if matching.is_empty() {
            return;
        }
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        let time = InputTime::from_millis(time_ms);
        for tool_id in matching {
            let Some((handle, was_emulating, was_in_prox)) = self
                .tablet_tools
                .get(&tool_id)
                .map(|t| (t.handle.clone(), t.emulating_pointer, t.in_proximity))
            else {
                continue;
            };
            if was_emulating {
                self.release_tablet_emulation(tool_id, serial, time_ms);
            } else if was_in_prox {
                handle.proximity_out(self, &ProximityOutEvent { serial, time });
                handle.frame(self, time);
            }
            if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                t.in_proximity = false;
                t.native_tip_down = false;
                t.native_buttons.clear();
                t.current_window_id = None;
                t.active_tablet_id = None;
                t.last_pos = None;
            }
        }
    }

    pub(super) fn release_all_tablets_and_tools(&mut self, serial: Serial, time_ms: u32) {
        let tool_ids: Vec<u32> = self.tablet_tools.keys().copied().collect();
        for tool_id in tool_ids {
            self.handle_tablet_tool_removed(tool_id, serial, time_ms);
        }
        let tablet_ids: Vec<u32> = self.tablets.keys().copied().collect();
        for tablet_id in tablet_ids {
            self.handle_tablet_removed(tablet_id);
        }
    }

    pub(super) fn handle_tablet_tool_frame(
        &mut self,
        frame: TabletToolFrame,
        serial: Serial,
        time_ms: u32,
    ) {
        let tool_id = frame.tool_id;
        let Some((
            handle,
            prev_tablet_id,
            prev_window_id,
            prev_pos,
            mut in_proximity,
            mut emulating_pointer,
        )) = self.tablet_tools.get(&tool_id).map(|t| {
            (
                t.handle.clone(),
                t.active_tablet_id,
                t.current_window_id,
                t.last_pos,
                t.in_proximity,
                t.emulating_pointer,
            )
        })
        else {
            return;
        };

        let time = InputTime::from_millis(time_ms);
        let valid_motion = frame.motion.filter(|(x, y)| x.is_finite() && y.is_finite());

        let tablet_id = frame.proximity_in.map(|(tid, _)| tid).or(prev_tablet_id);
        let window_id = frame
            .proximity_in
            .map(|(_, wid)| wid)
            .or(frame.window_id)
            .or(prev_window_id);
        let pos = valid_motion.or(prev_pos);

        if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
            if let Some(tid) = tablet_id {
                t.active_tablet_id = Some(tid);
            }
            if let Some(wid) = window_id {
                t.current_window_id = Some(wid);
            }
            if let Some(p) = pos {
                t.last_pos = Some(p);
            }
        }

        let (focus, location) = match (window_id, pos) {
            (Some(wid), Some((x, y))) => self.pointer_target(wid, x, y),
            _ => (None, (0.0, 0.0).into()),
        };

        if let Some((ref target, _)) = focus {
            let is_tablet_aware = target
                .wl_surface()
                .and_then(|s| self.display_handle.get_client(s.id()).ok())
                .is_some_and(|c| handle.client_tools(&c).next().is_some());
            if emulating_pointer && is_tablet_aware {
                self.release_tablet_emulation(tool_id, serial, time.millis());
                emulating_pointer = false;
            } else if !emulating_pointer && !is_tablet_aware {
                if in_proximity {
                    handle.proximity_out(self, &ProximityOutEvent { serial, time });
                    handle.frame(self, time);
                    in_proximity = false;
                    if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                        t.in_proximity = false;
                        t.native_tip_down = false;
                        t.native_buttons.clear();
                    }
                }
                emulating_pointer = true;
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.emulating_pointer = true;
                }
            }
        }

        if emulating_pointer {
            if let Some(wid) = window_id {
                self.focused_window_id = wid;
            }
            if frame.proximity_in.is_some() || valid_motion.is_some() {
                if let Some(p) = pos {
                    if let Some(wid) = window_id {
                        self.last_pointer_motion = Some((wid, p.0, p.1));
                    }
                }
                if let Some(pointer) = self.seat.get_pointer() {
                    pointer.motion(
                        self,
                        focus,
                        &MotionEvent {
                            location,
                            serial,
                            time,
                        },
                    );
                    pointer.frame(self);
                }
            }
            for &tip_down in frame
                .tip_events
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                if let Some(wid) = window_id {
                    let emit = self.tablet_tools.get_mut(&tool_id).and_then(|t| {
                        oriel_proto::apply_tablet_emulated_tip(
                            &mut t.emulated_tip_down,
                            &t.emulated_buttons,
                            tip_down,
                        )
                    });
                    if let Some(pressed) = emit {
                        if pressed {
                            self.focused_window_id = wid;
                            self.focus_window_on_press(wid, serial);
                        }
                        if !self.pressed_buttons.contains(&BTN_LEFT)
                            && !self.any_emulated_tool_holds(Some(tool_id), BTN_LEFT)
                        {
                            self.emit_raw_pointer_button(serial, time.millis(), BTN_LEFT, pressed);
                        }
                    }
                }
            }
            for &(button, pressed) in frame
                .buttons
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                if let (Some(wid), Some(ptr_btn)) =
                    (window_id, oriel_proto::map_stylus_button_to_pointer(button))
                {
                    let should_emit = self.tablet_tools.get_mut(&tool_id).is_some_and(|t| {
                        oriel_proto::apply_tablet_emulated_button(
                            t.emulated_tip_down,
                            &mut t.emulated_buttons,
                            ptr_btn,
                            pressed,
                        )
                    });
                    if should_emit {
                        if pressed {
                            self.focused_window_id = wid;
                            self.focus_window_on_press(wid, serial);
                        }
                        if !self.pressed_buttons.contains(&ptr_btn)
                            && !self.any_emulated_tool_holds(Some(tool_id), ptr_btn)
                        {
                            self.emit_raw_pointer_button(serial, time.millis(), ptr_btn, pressed);
                        }
                    }
                }
            }
            if let Some((degrees, clicks)) = frame.wheel {
                let has_deg = degrees.is_finite() && degrees != 0.0;
                if has_deg || clicks != 0 {
                    if let Some(pointer) = self.seat.get_pointer() {
                        let mut axis_frame = AxisFrame::new(time).source(AxisSource::Wheel);
                        if has_deg {
                            axis_frame = axis_frame.value(Axis::Vertical, degrees);
                        }
                        if clicks != 0 {
                            axis_frame =
                                axis_frame.v120(Axis::Vertical, clicks.saturating_mul(120));
                        }
                        pointer.axis(self, axis_frame);
                        pointer.frame(self);
                    }
                }
            }
            if frame.proximity_out {
                self.release_tablet_emulation(tool_id, serial, time.millis());
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.current_window_id = None;
                    t.active_tablet_id = None;
                    t.last_pos = None;
                }
            }
            return;
        }

        if let Some(wid) = window_id {
            self.focused_window_id = wid;
        }

        let mut axis = TabletAxisFrame::new();
        let mut has_axis = false;
        if let Some(p) = frame.pressure {
            axis = axis.pressure(oriel_proto::tablet_u16_to_unit_f64(p));
            has_axis = true;
        }
        if let Some(d) = frame.distance {
            axis = axis.distance(oriel_proto::tablet_u16_to_unit_f64(d));
            has_axis = true;
        }
        if let Some((tx, ty)) = frame.tilt {
            if tx.is_finite() && ty.is_finite() {
                axis = axis.tilt(tx, ty);
                has_axis = true;
            }
        }
        if let Some(rot) = frame.rotation {
            if rot.is_finite() {
                axis = axis.rotation(rot);
                has_axis = true;
            }
        }
        if let Some(s) = frame.slider {
            axis = axis.slider(oriel_proto::tablet_i16_to_signed_unit_f64(s));
            has_axis = true;
        }
        if let Some((deg, clicks)) = frame.wheel {
            if deg.is_finite() {
                axis = axis.wheel(deg, clicks);
                has_axis = true;
            }
        }
        let mut axis_frame = has_axis.then_some(axis);

        let mut did_proximity_in = false;
        if frame.proximity_in.is_some()
            || (!in_proximity && focus.is_some() && !frame.proximity_out)
        {
            if in_proximity && frame.proximity_in.is_some() && prev_window_id != window_id {
                handle.proximity_out(self, &ProximityOutEvent { serial, time });
                handle.frame(self, time);
                in_proximity = false;
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.in_proximity = false;
                    t.native_tip_down = false;
                    t.native_buttons.clear();
                }
            }
            let tablet = tablet_id
                .and_then(|tid| self.tablets.get(&tid))
                .map(|(_, t)| t.clone())
                .or_else(|| {
                    self.tablets
                        .iter()
                        .min_by_key(|(&id, _)| id)
                        .map(|(_, (_, t))| t.clone())
                });
            if let Some(tablet) = tablet {
                handle.proximity_in(
                    self,
                    focus.clone(),
                    tablet,
                    &ProximityInEvent {
                        location,
                        axis: axis_frame.take(),
                        serial,
                        time,
                    },
                );
                in_proximity = true;
                did_proximity_in = true;
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.in_proximity = true;
                }
            }
        }

        if in_proximity {
            if !did_proximity_in {
                if valid_motion.is_some() {
                    handle.motion(
                        self,
                        focus,
                        &TabletMotionEvent {
                            location,
                            serial,
                            time,
                        },
                    );
                }
                if let Some(ax) = axis_frame.take() {
                    handle.axis(self, ax);
                }
            }
            for &tip_down in frame
                .tip_events
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                let changed = self.tablet_tools.get_mut(&tool_id).is_some_and(|t| {
                    let diff = t.native_tip_down != tip_down;
                    t.native_tip_down = tip_down;
                    diff
                });
                if !changed {
                    continue;
                }
                if tip_down {
                    if let Some(wid) = window_id {
                        self.focus_window_on_press(wid, serial);
                    }
                    handle.down(self, &TabletDownEvent { serial, time });
                } else {
                    handle.up(self, &TabletUpEvent { serial, time });
                }
            }
            for &(button, pressed) in frame
                .buttons
                .iter()
                .take(oriel_proto::MAX_TABLET_EVENTS_PER_FRAME)
            {
                let changed = self.tablet_tools.get_mut(&tool_id).is_some_and(|t| {
                    if pressed {
                        if t.native_buttons.len() >= oriel_proto::MAX_TABLET_BUTTONS {
                            false
                        } else {
                            t.native_buttons.insert(button)
                        }
                    } else {
                        t.native_buttons.remove(&button)
                    }
                });
                if !changed {
                    continue;
                }
                if pressed {
                    if let Some(wid) = window_id {
                        self.focus_window_on_press(wid, serial);
                    }
                }
                let state = if pressed {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                };
                handle.button(
                    self,
                    &TabletButtonEvent {
                        serial,
                        button,
                        state,
                        time,
                    },
                );
            }
            if frame.proximity_out {
                handle.proximity_out(self, &ProximityOutEvent { serial, time });
                if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                    t.in_proximity = false;
                    t.native_tip_down = false;
                    t.native_buttons.clear();
                }
            }
            handle.frame(self, time);
        }
        if frame.proximity_out {
            if let Some(t) = self.tablet_tools.get_mut(&tool_id) {
                t.in_proximity = false;
                t.native_tip_down = false;
                t.native_buttons.clear();
                t.current_window_id = None;
                t.active_tablet_id = None;
                t.last_pos = None;
            }
        }
    }
}
