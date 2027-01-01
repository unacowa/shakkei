//! The local input method for the remote apps' text fields.
//!
//! The server says which text field the user is in ([`TextField`]). While the window it is in has
//! the keyboard focus here, a text input of ours (`zwp_text_input_v3`) stands in for it, so the
//! local input method composes for it and places its candidates at its cursor. What the input
//! method does goes back as [`TextInputEdit`]s, on the same way as the keys it leaves alone.
#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use shakkei_proto::text_input::{Preedit, TextField, TextInputEdit};
use shakkei_proto::WindowId;
use smithay_client_toolkit::dispatch2::Dispatch2;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::{wl_seat::WlSeat, wl_surface::WlSurface};
use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3::{self, ZwpTextInputManagerV3},
    zwp_text_input_v3::{self, ChangeCause, ContentHint, ContentPurpose, ZwpTextInputV3},
};

pub(crate) trait TextInputHandler {
    fn text_input(&mut self) -> &mut TextInput;

    /// The remote window shown on `surface`.
    fn window_of(&self, surface: &WlSurface) -> Option<WindowId>;

    /// The input method did `edit` in the text field with this [`TextField::id`].
    fn text_edited(&mut self, field_id: u32, edit: TextInputEdit);
}

pub(crate) struct TextInput {
    /// Absent if the local compositor has no text input protocol.
    manager: Option<ZwpTextInputManagerV3>,
    object: Option<ZwpTextInputV3>,
    relay: Relay,
}

impl TextInput {
    pub(crate) fn bind<D>(globals: &GlobalList, qh: &QueueHandle<D>) -> Self
    where
        D: Dispatch<ZwpTextInputManagerV3, TextInputData> + 'static,
    {
        Self {
            manager: globals.bind(qh, 1..=1, TextInputData).ok(),
            object: None,
            relay: Relay::default(),
        }
    }

    pub(crate) fn add_seat<D>(&mut self, seat: &WlSeat, qh: &QueueHandle<D>)
    where
        D: Dispatch<ZwpTextInputV3, TextInputData> + 'static,
    {
        if let (Some(manager), None) = (&self.manager, &self.object) {
            self.object = Some(manager.get_text_input(seat, qh, TextInputData));
        }
    }

    pub(crate) fn remove_seat(&mut self) {
        if let Some(object) = self.object.take() {
            object.destroy();
        }
        self.relay = Relay::default();
    }

    /// The server's text field is now `field`, in `window`.
    pub(crate) fn set_field(&mut self, window: WindowId, field: Option<TextField>) {
        self.relay.field = field.map(|field| (window, field.sanitized()));
        self.sync();
    }

    fn sync(&mut self) {
        let Some(object) = &self.object else {
            return;
        };
        for step in self.relay.steps() {
            match step {
                Step::Disable => object.disable(),
                Step::Enable(field) => {
                    object.enable();
                    describe(object, &field);
                }
                Step::Update(field) => describe(object, &field),
            }
            object.commit();
        }
    }
}

fn describe(object: &ZwpTextInputV3, field: &TextField) {
    if let Some(s) = &field.surrounding {
        object.set_surrounding_text(s.text.clone(), s.cursor, s.anchor);
        object.set_text_change_cause(if field.changed_by_input_method {
            ChangeCause::InputMethod
        } else {
            ChangeCause::Other
        });
    }
    object.set_content_type(
        ContentHint::from_bits_truncate(field.content_hint),
        ContentPurpose::try_from(field.content_purpose).unwrap_or(ContentPurpose::Normal),
    );
    if let Some([x, y, width, height]) = field.cursor {
        object.set_cursor_rectangle(x, y, width, height);
    }
}

/// What to tell the local compositor, ending in a commit each.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Disable,
    Enable(TextField),
    Update(TextField),
}

/// Keeps our text input like the remote text field.
#[derive(Debug, Default)]
struct Relay {
    /// The remote window with the text input focus here.
    entered: Option<WindowId>,
    /// The text field the server last told of, and its window.
    field: Option<(WindowId, TextField)>,
    /// The text field our text input is enabled for, as last described.
    enabled: Option<TextField>,
    /// What the input method did since its last `done`.
    edit: TextInputEdit,
    last_serial: u32,
    /// The serial of the edit that began the preedit the app shows, which an edit without one
    /// removes.
    composing: Option<u32>,
}

impl Relay {
    fn enter(&mut self, window: Option<WindowId>) {
        self.entered = window;
        // The compositor forgot what was enabled before.
        self.enabled = None;
    }

    fn leave(&mut self) {
        self.entered = None;
        // The server tells again once the keyboard is back in a window.
        self.field = None;
    }

    /// The steps to the current text field. They count as done.
    fn steps(&mut self) -> Vec<Step> {
        let wanted = self
            .field
            .as_ref()
            .filter(|(window, _)| Some(*window) == self.entered)
            .map(|(_, field)| field);
        if wanted == self.enabled.as_ref() {
            return Vec::new();
        }
        let same_field = wanted.map(|f| f.id) == self.enabled.as_ref().map(|f| f.id);
        let mut steps = Vec::new();
        let same_field = same_field
            // The input method is already composing for it, and would stop if it started over.
            || self.enabled.is_some()
                && wanted.zip(self.composing).is_some_and(|(f, begun)| f.takes_over(begun));
        if !same_field {
            self.edit = TextInputEdit::default();
            self.composing = None;
            if self.enabled.is_some() {
                steps.push(Step::Disable);
            }
        }
        steps.extend(wanted.cloned().map(if same_field {
            Step::Update
        } else {
            Step::Enable
        }));
        self.enabled = wanted.cloned();
        steps
    }

    /// The input method is done with an edit: what of it to send, for which field.
    fn done(&mut self) -> Option<(u32, TextInputEdit)> {
        let mut edit = std::mem::take(&mut self.edit);
        let id = self.enabled.as_ref()?.id;
        if edit == TextInputEdit::default() && self.composing.is_none() {
            return None;
        }
        self.last_serial = self.last_serial.wrapping_add(1);
        edit.serial = self.last_serial;
        edit.begun = self.composing.unwrap_or(edit.serial);
        self.composing = edit.preedit.is_some().then_some(edit.begun);
        Some((id, edit))
    }
}

/// The data of this module's objects.
pub(crate) struct TextInputData;

impl<D> Dispatch2<ZwpTextInputManagerV3, D> for TextInputData {
    fn event(
        &self,
        _: &mut D,
        _: &ZwpTextInputManagerV3,
        _: zwp_text_input_manager_v3::Event,
        _: &Connection,
        _: &QueueHandle<D>,
    ) {
    }
}

impl<D: TextInputHandler> Dispatch2<ZwpTextInputV3, D> for TextInputData {
    fn event(
        &self,
        state: &mut D,
        _: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        _: &Connection,
        _: &QueueHandle<D>,
    ) {
        use zwp_text_input_v3::Event;
        match event {
            Event::Enter { surface } => {
                let window = state.window_of(&surface);
                let input = state.text_input();
                input.relay.enter(window);
                input.sync();
            }
            Event::Leave { .. } => {
                let input = state.text_input();
                input.relay.leave();
                input.sync();
            }
            Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                state.text_input().relay.edit.preedit =
                    text.filter(|t| !t.is_empty()).map(|text| Preedit {
                        text,
                        begin: cursor_begin,
                        end: cursor_end,
                    });
            }
            Event::CommitString { text } => {
                state.text_input().relay.edit.commit = text.filter(|t| !t.is_empty());
            }
            Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => state.text_input().relay.edit.delete = (before_length, after_length),
            Event::Done { .. } => {
                if let Some((id, edit)) = state.text_input().relay.done() {
                    state.text_edited(id, edit);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(id: u32) -> TextField {
        TextField {
            id,
            ..TextField::default()
        }
    }

    fn preedit(text: &str) -> TextInputEdit {
        TextInputEdit {
            preedit: Some(Preedit {
                text: text.into(),
                ..Preedit::default()
            }),
            ..TextInputEdit::default()
        }
    }

    fn sent(edit: TextInputEdit, serial: u32, begun: u32) -> TextInputEdit {
        TextInputEdit {
            serial,
            begun,
            ..edit
        }
    }

    #[test]
    fn a_field_is_enabled_only_while_its_window_has_the_focus() {
        let mut relay = Relay {
            field: Some((1, field(7))),
            ..Relay::default()
        };
        assert_eq!(relay.steps(), []);
        relay.enter(Some(2));
        assert_eq!(relay.steps(), []);
        relay.leave();
        relay.enter(Some(1));
        relay.field = Some((1, field(7)));
        assert_eq!(relay.steps(), [Step::Enable(field(7))]);
        assert_eq!(relay.steps(), []);
        // The server may be late to hear of the focus moving on.
        relay.leave();
        assert_eq!(relay.steps(), [Step::Disable]);
        relay.enter(Some(2));
        relay.field = Some((1, field(7)));
        assert_eq!(relay.steps(), []);
    }

    #[test]
    fn a_field_is_updated_in_place_and_another_one_starts_over() {
        let mut relay = Relay::default();
        relay.enter(Some(1));
        relay.field = Some((1, field(7)));
        relay.steps();
        relay.edit = preedit("に");
        assert_eq!(relay.done(), Some((7, sent(preedit("に"), 1, 1))));

        let moved = TextField {
            cursor: Some([1, 2, 0, 9]),
            ..field(7)
        };
        relay.field = Some((1, moved.clone()));
        assert_eq!(relay.steps(), [Step::Update(moved)]);

        // Composing began before the app was in the other field.
        relay.edit = preedit("half an edit");
        relay.field = Some((
            1,
            TextField {
                after_edit: 1,
                ..field(8)
            },
        ));
        let next = relay.field.clone().unwrap().1;
        assert_eq!(relay.steps(), [Step::Disable, Step::Enable(next)]);
        assert_eq!(relay.done(), None);

        relay.field = None;
        assert_eq!(relay.steps(), [Step::Disable]);
        relay.edit = preedit("too late");
        assert_eq!(relay.done(), None);
    }

    #[test]
    fn composing_goes_on_in_a_field_the_app_was_in_before_it_began() {
        let passwords = [(0x80, 0), (0x40, 0), (0, 8), (0, 9)];
        for (content_hint, content_purpose) in [(0, 0)].into_iter().chain(passwords) {
            let mut relay = Relay::default();
            relay.enter(Some(1));
            relay.field = Some((1, field(7)));
            relay.steps();
            relay.edit = TextInputEdit {
                commit: Some("前".into()),
                ..TextInputEdit::default()
            };
            assert_eq!(relay.done().unwrap().1.serial, 1);

            // The server tells of the field the user went to only after the next key.
            relay.edit = preedit("k");
            assert_eq!(relay.done(), Some((7, sent(preedit("k"), 2, 2))));
            let next = TextField {
                after_edit: 1,
                content_hint,
                content_purpose,
                ..field(8)
            };
            relay.field = Some((1, next.clone()));
            if (content_hint, content_purpose) == (0, 0) {
                assert_eq!(relay.steps(), [Step::Update(next)]);
                relay.edit = preedit("か");
                assert_eq!(relay.done(), Some((8, sent(preedit("か"), 3, 2))));
            } else {
                assert_eq!(relay.steps(), [Step::Disable, Step::Enable(next)]);
            }
        }
    }

    #[test]
    fn an_empty_edit_is_sent_only_to_end_a_preedit() {
        let mut relay = Relay::default();
        relay.enter(Some(1));
        relay.field = Some((1, field(7)));
        relay.steps();
        assert_eq!(relay.done(), None);
        relay.edit = preedit("に");
        assert!(relay.done().is_some());
        assert_eq!(
            relay.done(),
            Some((7, sent(TextInputEdit::default(), 2, 1)))
        );
        assert_eq!(relay.done(), None);
    }
}
