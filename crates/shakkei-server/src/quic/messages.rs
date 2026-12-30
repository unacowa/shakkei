//! What an event of the compositor is on the wire, and what a message of the client asks of
//! the compositor. Only what is the same on both sides: whatever depends on the client or needs
//! the connection is in [`forward`](super::forward) and [`inbox`](super::inbox).

use shakkei_proto::desktop::IdleInhibit;
use shakkei_proto::ControlMessage;
use tracing::info;

use crate::compositor::{CompositorCommand, CompositorEvent};

/// The message that tells `event`, if one message does.
pub(super) fn message_of(event: CompositorEvent) -> Option<ControlMessage> {
    use {CompositorEvent as E, ControlMessage as M};
    Some(match event {
        E::WindowCreated {
            window_id,
            title,
            app_id,
            width,
            height,
            maximized,
            fullscreen,
            server_side_decoration,
        } => M::WindowCreated {
            window_id,
            title,
            app_id,
            width,
            height,
            maximized,
            fullscreen,
            server_side_decoration,
        },
        E::WindowParent {
            window_id,
            parent_id,
            modal,
        } => M::WindowParent {
            window_id,
            parent_id,
            modal,
        },
        E::PopupCreated {
            window_id,
            parent_id,
            x,
            y,
            width,
            height,
        } => M::PopupCreated {
            window_id,
            parent_id,
            x,
            y,
            width,
            height,
        },
        E::PopupRepositioned {
            window_id,
            x,
            y,
            width,
            height,
        } => M::PopupRepositioned {
            window_id,
            x,
            y,
            width,
            height,
        },
        E::StartMove { window_id } => M::StartMove { window_id },
        E::StartResize { window_id, edge } => M::StartResize { window_id, edge },
        E::SetMaximized {
            window_id,
            maximized,
        } => M::SetMaximized {
            window_id,
            maximized,
        },
        E::SetMinimized { window_id } => M::SetMinimized { window_id },
        E::SetFullscreen {
            window_id,
            fullscreen,
        } => M::SetFullscreen {
            window_id,
            fullscreen,
        },
        E::ShowWindowMenu { window_id, x, y } => M::ShowWindowMenu { window_id, x, y },
        E::TextField { window_id, field } => M::TextField { window_id, field },
        E::WindowClosed { window_id } => M::WindowClosed { window_id },
        E::CursorUpdate {
            window_id,
            visible,
            shape_name,
        } => M::CursorUpdate {
            window_id,
            visible,
            shape_name,
        },
        E::CursorBitmap {
            window_id,
            width,
            height,
            logical_width,
            logical_height,
            hotspot_x,
            hotspot_y,
            bgra,
        } => M::CursorBitmap {
            window_id,
            width,
            height,
            logical_width,
            logical_height,
            hotspot_x,
            hotspot_y,
            bgra,
        },
        E::PointerConstraint { constraint, warp } => M::PointerConstraint { constraint, warp },
        E::TabletToolCursorUpdate {
            tool_id,
            visible,
            shape_name,
        } => M::TabletToolCursorUpdate {
            tool_id,
            visible,
            shape_name,
        },
        E::TabletToolCursorBitmap {
            tool_id,
            width,
            height,
            logical_width,
            logical_height,
            hotspot_x,
            hotspot_y,
            bgra,
        } => M::TabletToolCursorBitmap {
            tool_id,
            width,
            height,
            logical_width,
            logical_height,
            hotspot_x,
            hotspot_y,
            bgra,
        },
        E::ActivateWindow {
            window_id,
            activation_token,
        } => M::ActivateWindow {
            window_id,
            activation_token,
        },
        E::DragFinished { offer_id } => M::DragFinished { offer_id },
        E::PrimarySelectionText { serial: _, text } => M::PrimarySelectionText { text },
        E::IdleInhibit { window_id, active } => {
            M::IdleInhibit(IdleInhibit::Window { window_id, active })
        }
        // Pictures go through an encoder, offers may register files, and the marker is for us.
        E::FrameCommitted { .. }
        | E::ClipboardOffer { .. }
        | E::DragOffer { .. }
        | E::SnapshotTaken { .. } => return None,
    })
}

/// The command that does what `message` asks, if it is for the compositor.
pub(super) fn command_of(message: ControlMessage) -> Option<CompositorCommand> {
    use {CompositorCommand as C, ControlMessage as M};
    Some(match message {
        M::WindowConfigured {
            window_id,
            width,
            height,
            scale_factor,
            maximized,
            fullscreen,
            activated,
            tiled,
            resizing,
        } => C::ConfigureWindow {
            window_id,
            width,
            height,
            scale_factor,
            maximized,
            fullscreen,
            activated,
            tiled,
            resizing,
        },
        M::DisplayScale { scale_factor } => C::SetDisplayScale { scale_factor },
        M::UserIdle { idle } => C::SetUserIdle { idle },
        M::ServerDownscale { enabled } => C::SetServerDownscale { enabled },
        M::WindowClosed { window_id } => C::CloseWindow { window_id },
        M::DragMotion { window_id, x, y } => C::DragMotion { window_id, x, y },
        M::DragLeave => C::DragLeave,
        M::DragDrop => C::DragDrop,
        M::RemoteDragLeave => C::OutgoingDragLeave,
        M::RemoteDragEnd => C::OutgoingDragEnd,
        M::PointerMotion { window_id, x, y } => C::PointerMotion { window_id, x, y },
        M::PointerButton {
            window_id,
            button,
            pressed,
        } => C::PointerButton {
            window_id,
            button,
            pressed,
        },
        M::PointerLeave { window_id } => C::PointerLeave { window_id },
        M::PointerConstrained { id, active } => C::PointerConstrained { id, active },
        M::RelativeMotion(motion) => C::RelativeMotion(motion),
        M::PointerAxis {
            window_id,
            dx,
            dy,
            source,
            v120,
            stop,
        } => C::PointerAxis {
            window_id,
            dx,
            dy,
            source,
            v120,
            stop,
        },
        M::TabletAdded {
            tablet_id,
            name,
            usb_id,
            path,
        } => C::TabletAdded {
            tablet_id,
            name,
            usb_id,
            path,
        },
        M::TabletRemoved { tablet_id } => C::TabletRemoved { tablet_id },
        M::TabletToolAdded {
            tool_id,
            tool_type,
            hardware_serial,
            hardware_id_wacom,
            capabilities,
        } => C::TabletToolAdded {
            tool_id,
            tool_type,
            hardware_serial,
            hardware_id_wacom,
            capabilities,
        },
        M::TabletToolRemoved { tool_id } => C::TabletToolRemoved { tool_id },
        M::TabletToolFrame(frame) => C::TabletToolFrame(frame),
        M::KeyEvent {
            window_id,
            keycode,
            pressed,
        } => C::KeyEvent {
            window_id,
            keycode,
            pressed,
        },
        M::KeyRepeat { window_id, keycode } => C::KeyRepeat { window_id, keycode },
        M::KeyboardEnter {
            window_id,
            pressed_keys,
        } => C::KeyboardEnter {
            window_id,
            pressed_keys,
        },
        M::KeyboardLeave { window_id } => C::KeyboardLeave { window_id },
        M::TextInputEdit { field_id, edit } => C::TextInputEdit { field_id, edit },
        M::LaunchApp { exec } => C::LaunchApp { exec },
        other => {
            info!(?other, "received control message");
            return None;
        }
    })
}
