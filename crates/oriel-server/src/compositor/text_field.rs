//! The text field that has the focus, for the input method on the client.

use smithay::reexports::wayland_server::Resource;

use crate::text_input::{TextInputHandler, TextInputs};

use super::events::CompositorEvent;
use super::AppState;

impl TextInputHandler for AppState {
    fn text_inputs(&mut self) -> &mut TextInputs {
        &mut self.text_inputs
    }

    fn text_field_changed(&mut self) {
        let field = self.text_inputs.field().and_then(|(surface, field)| {
            let &window_id = self.surface_to_window.get(&surface.id())?;
            Some((window_id, field))
        });
        if field
            == self
                .sent_text_field
                .as_ref()
                .map(|(id, field)| (*id, field))
        {
            return;
        }
        let field = field.map(|(window_id, field)| (window_id, field.clone()));
        let left = self.sent_text_field.take();
        let (window_id, field) = match (&field, left) {
            (Some((window_id, field)), _) => (*window_id, Some(field.clone())),
            (None, Some((window_id, _))) => (window_id, None),
            (None, None) => return,
        };
        self.sent_text_field = field.clone().map(|field| (window_id, field));
        let _ = self
            .event_tx
            .send(CompositorEvent::TextField { window_id, field });
    }
}
