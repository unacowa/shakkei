//! Text input (`zwp_text_input_v3`) for the session's apps, with the client's input method.
//!
//! The input method runs on the user's computer, as in ChromeOS's Linux container. An app says
//! which of its text fields is in use ([`TextField`]); the client enables a text input of its own
//! for it, so the local input method composes there, and sends back what it did
//! ([`TextInputEdit`]). Keys the input method uses never get here.
//!
//! Smithay's implementation only passes an app's state on to an input method in the same session,
//! hence this one.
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

use shakkei_proto::text_input::{SurroundingText, TextField, TextInputEdit};
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::{
    zwp_text_input_manager_v3::{self, ZwpTextInputManagerV3},
    zwp_text_input_v3::{self, ChangeCause, ZwpTextInputV3},
};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{
    backend::ClientId, Client, DataInit, DisplayHandle, New, Resource,
};
use smithay::wayland::{Dispatch2, GlobalDispatch2};

/// State that has the text inputs of its apps.
pub(crate) trait TextInputHandler {
    fn text_inputs(&mut self) -> &mut TextInputs;
}

/// The text inputs of all apps, and the text field the user is in.
#[derive(Debug, Default)]
pub(crate) struct TextInputs {
    instances: Vec<Instance>,
    /// The surface with the keyboard focus.
    focus: Option<WlSurface>,
    active: Option<Active>,
    last_field_id: u32,
    /// The serial of the last edit.
    last_edit: u32,
}

#[derive(Debug)]
struct Instance {
    object: ZwpTextInputV3,
    /// How often the app committed, which is the serial of `done`.
    commits: u32,
    pending: Pending,
}

/// What an app set since its last commit.
#[derive(Debug, Default)]
struct Pending {
    enable: Option<bool>,
    surrounding: Option<SurroundingText>,
    changed_by_input_method: Option<bool>,
    content: Option<(u32, u32)>,
    cursor: Option<[i32; 4]>,
}

#[derive(Debug)]
struct Active {
    object: ZwpTextInputV3,
    field: TextField,
}

impl Pending {
    /// Bring `field` up to date with a commit.
    fn apply(self, field: &mut TextField) {
        if self.surrounding.is_some() {
            field.surrounding = self.surrounding;
        }
        // Counts for this commit only.
        field.changed_by_input_method = self.changed_by_input_method.unwrap_or(false);
        if let Some((hint, purpose)) = self.content {
            field.content_hint = hint;
            field.content_purpose = purpose;
        }
        if self.cursor.is_some() {
            field.cursor = self.cursor;
        }
    }
}

impl TextInputs {
    /// The text field in use, and the surface it is in.
    pub(crate) fn field(&self) -> Option<(&WlSurface, &TextField)> {
        Some((self.focus.as_ref()?, &self.active.as_ref()?.field))
    }

    /// The keyboard went to another surface, or to none.
    pub(crate) fn set_focus(&mut self, focus: Option<&WlSurface>) {
        if self.focus.as_ref() == focus {
            return;
        }
        if let Some(old) = self.focus.take().filter(Resource::is_alive) {
            for instance in self
                .instances
                .iter()
                .filter(|i| same_client(&i.object, &old))
            {
                instance.object.leave(&old);
            }
        }
        // An app has to enable its text input again after each `enter`.
        self.active = None;
        for instance in &mut self.instances {
            instance.pending = Pending::default();
        }
        if let Some(new) = focus.filter(|s| s.is_alive()) {
            for instance in self
                .instances
                .iter()
                .filter(|i| same_client(&i.object, new))
            {
                instance.object.enter(new);
            }
            self.focus = Some(new.clone());
        }
    }

    /// Pass on what the client's input method did in the field `id`. If the user has left that
    /// field in the meantime, it goes to the one they are in, unless it was begun before.
    pub(crate) fn edit(&mut self, id: u32, mut edit: TextInputEdit) {
        self.last_edit = edit.serial;
        let Some(active) = &self.active else {
            return;
        };
        if active.field.id != id {
            if !active.field.takes_over(edit.begun) {
                return;
            }
            // Of the text in the other field.
            edit.delete = (0, 0);
        }
        let Some(instance) = self.instances.iter().find(|i| i.object == active.object) else {
            return;
        };
        let edit = edit.sanitized();
        if let Some(preedit) = edit.preedit {
            active
                .object
                .preedit_string(Some(preedit.text), preedit.begin, preedit.end);
        }
        if edit.commit.is_some() {
            active.object.commit_string(edit.commit);
        }
        if edit.delete != (0, 0) {
            active
                .object
                .delete_surrounding_text(edit.delete.0, edit.delete.1);
        }
        active.object.done(instance.commits);
    }

    fn add(&mut self, object: ZwpTextInputV3) {
        if let Some(focus) = self.focus.as_ref().filter(|s| s.is_alive()) {
            if same_client(&object, focus) {
                object.enter(focus);
            }
        }
        self.instances.push(Instance {
            object,
            commits: 0,
            pending: Pending::default(),
        });
    }

    fn remove(&mut self, object: &ZwpTextInputV3) {
        self.instances.retain(|i| i.object != *object);
        if self.active.as_ref().is_some_and(|a| a.object == *object) {
            self.active = None;
        }
    }

    fn pending(&mut self, object: &ZwpTextInputV3) -> Option<&mut Pending> {
        let instance = self.instances.iter_mut().find(|i| i.object == *object)?;
        Some(&mut instance.pending)
    }

    fn commit(&mut self, object: &ZwpTextInputV3) {
        let Some(instance) = self.instances.iter_mut().find(|i| i.object == *object) else {
            return;
        };
        instance.commits = instance.commits.wrapping_add(1);
        let pending = std::mem::take(&mut instance.pending);
        if !self.focus.as_ref().is_some_and(|f| same_client(object, f)) {
            return;
        }
        let is_active = self.active.as_ref().is_some_and(|a| a.object == *object);
        match pending.enable {
            Some(false) if is_active => self.active = None,
            Some(true) => {
                // Enabling an enabled text input starts over, for a field of its own.
                self.last_field_id = self.last_field_id.wrapping_add(1);
                let mut field = TextField {
                    id: self.last_field_id,
                    after_edit: self.last_edit,
                    ..TextField::default()
                };
                pending.apply(&mut field);
                self.active = Some(Active {
                    object: object.clone(),
                    field,
                });
            }
            None if is_active => {
                if let Some(active) = &mut self.active {
                    pending.apply(&mut active.field);
                }
            }
            _ => {}
        }
    }
}

fn same_client(object: &ZwpTextInputV3, surface: &WlSurface) -> bool {
    object.id().same_client_as(&surface.id())
}

/// The data of this module's global and objects.
#[derive(Debug)]
pub(crate) struct TextInputData;

impl<D> GlobalDispatch2<ZwpTextInputManagerV3, D> for TextInputData
where
    D: smithay::reexports::wayland_server::Dispatch<ZwpTextInputManagerV3, TextInputData> + 'static,
{
    fn bind(
        &self,
        _: &mut D,
        _: &DisplayHandle,
        _: &Client,
        resource: New<ZwpTextInputManagerV3>,
        data_init: &mut DataInit<'_, D>,
    ) {
        data_init.init(resource, TextInputData);
    }
}

impl<D> Dispatch2<ZwpTextInputManagerV3, D> for TextInputData
where
    D: smithay::reexports::wayland_server::Dispatch<ZwpTextInputV3, TextInputData>
        + TextInputHandler
        + 'static,
{
    fn request(
        &self,
        state: &mut D,
        _: &Client,
        _: &ZwpTextInputManagerV3,
        request: zwp_text_input_manager_v3::Request,
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        // The session has one seat, so the request's is that one.
        if let zwp_text_input_manager_v3::Request::GetTextInput { id, .. } = request {
            let object = data_init.init(id, TextInputData);
            state.text_inputs().add(object);
        }
    }
}

impl<D: TextInputHandler> Dispatch2<ZwpTextInputV3, D> for TextInputData {
    fn request(
        &self,
        state: &mut D,
        _: &Client,
        object: &ZwpTextInputV3,
        request: zwp_text_input_v3::Request,
        _: &DisplayHandle,
        _: &mut DataInit<'_, D>,
    ) {
        use zwp_text_input_v3::Request;
        if matches!(request, Request::Commit) {
            state.text_inputs().commit(object);
            return;
        }
        let Some(pending) = state.text_inputs().pending(object) else {
            return;
        };
        match request {
            Request::Enable => {
                *pending = Pending {
                    enable: Some(true),
                    ..Pending::default()
                }
            }
            Request::Disable => pending.enable = Some(false),
            Request::SetSurroundingText {
                text,
                cursor,
                anchor,
            } => {
                pending.surrounding = Some(SurroundingText {
                    text,
                    cursor,
                    anchor,
                })
            }
            Request::SetTextChangeCause { cause } => {
                pending.changed_by_input_method =
                    Some(matches!(cause.into_result(), Ok(ChangeCause::InputMethod)));
            }
            Request::SetContentType { hint, purpose } => {
                pending.content = Some((hint.into(), purpose.into()));
            }
            Request::SetCursorRectangle {
                x,
                y,
                width,
                height,
            } => pending.cursor = Some([x, y, width, height]),
            _ => {}
        }
    }

    fn destroyed(&self, state: &mut D, _: ClientId, object: &ZwpTextInputV3) {
        state.text_inputs().remove(object);
    }
}
