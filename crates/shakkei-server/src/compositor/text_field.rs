//! The text field that has the focus, for the input method on the client.

use shakkei_proto::text_input::{TextField, TextInputEdit};
use shakkei_proto::WindowId;
use smithay::reexports::wayland_server::Resource;

use crate::text_input::{TextInputHandler, TextInputs};

use super::events::CompositorEvent;
use super::AppState;

/// The text fields apps have, and what the client knows of them.
#[derive(Default)]
pub(super) struct TextFields {
    pub(super) inputs: TextInputs,
    /// The text field the client was last told of, and its window.
    pub(super) sent: Option<(WindowId, TextField)>,
}

impl AppState {
    pub(super) fn edit_text_field(&mut self, field_id: u32, edit: TextInputEdit) {
        self.text_fields.inputs.edit(field_id, edit);
    }

    /// The client came to a window: it forgot the field, or never knew it, and the focus may
    /// not have moved here.
    pub(super) fn tell_text_field_again(&mut self) {
        self.text_fields.sent = None;
        self.text_field_changed();
    }

    /// The text field may have changed. Only called once all of what apps sent is read: they
    /// leave a field just before they enter the next, and the input method would stop composing.
    pub(super) fn text_field_changed(&mut self) {
        let field = self
            .text_fields
            .inputs
            .field()
            .and_then(|(surface, field)| {
                let &window_id = self.surface_to_window.get(&surface.id())?;
                Some((window_id, field))
            });
        if field
            == self
                .text_fields
                .sent
                .as_ref()
                .map(|(id, field)| (*id, field))
        {
            return;
        }
        let field = field.map(|(window_id, field)| (window_id, field.clone()));
        let left = self.text_fields.sent.take();
        let (window_id, field) = match (&field, left) {
            (Some((window_id, field)), _) => (*window_id, Some(field.clone())),
            (None, Some((window_id, _))) => (window_id, None),
            (None, None) => return,
        };
        self.text_fields.sent = field.clone().map(|field| (window_id, field));
        let _ = self
            .event_tx
            .send(CompositorEvent::TextField { window_id, field });
    }
}

impl TextInputHandler for AppState {
    fn text_inputs(&mut self) -> &mut TextInputs {
        &mut self.text_fields.inputs
    }
}
