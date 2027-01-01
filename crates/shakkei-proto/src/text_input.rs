//! Text input between an app and the input method on the client's computer: the parts of
//! `zwp_text_input_v3` each side needs from the other. Offsets are in bytes of UTF-8 text.

use serde::{Deserialize, Serialize};

/// The longest text passed on, in bytes. A Wayland message holds at most 4096.
const MAX_TEXT: usize = 4000;

/// A text field in use, as its app describes it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextField {
    /// Another one each time the app starts over: in another field, or in the same one after
    /// dropping what was being composed there.
    pub id: u32,
    /// The [`TextInputEdit::serial`] of the last edit before the app was in this field. What the
    /// input method composes from later edits on is for this field, as the user went on typing.
    pub after_edit: u32,
    /// The text around the cursor, if the app tells.
    pub surrounding: Option<SurroundingText>,
    /// The text or the cursor last changed because of the input method.
    pub changed_by_input_method: bool,
    /// `zwp_text_input_v3.content_hint` and `content_purpose`.
    pub content_hint: u32,
    pub content_purpose: u32,
    /// The cursor in surface-local logical coordinates: `x`, `y`, width and height.
    pub cursor: Option<[i32; 4]>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurroundingText {
    pub text: String,
    pub cursor: i32,
    pub anchor: i32,
}

/// What the input method did, for the app to apply at once (up to `zwp_text_input_v3.done`).
/// Without a `preedit` the app removes the one it shows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextInputEdit {
    /// Counts the client's edits, from 1.
    pub serial: u32,
    /// The `serial` of the edit that began what this one goes on composing, or its own.
    pub begun: u32,
    pub preedit: Option<Preedit>,
    pub commit: Option<String>,
    /// Bytes to delete before and after the cursor.
    pub delete: (u32, u32),
}

/// Text being composed. The cursor spans `begin..end`; both are -1 if it is hidden.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preedit {
    pub text: String,
    pub begin: i32,
    pub end: i32,
}

impl TextField {
    /// Takes what the input method has been composing since the edit `begun`, in the field the user
    /// was in before. Never so for a password: the input method is not for it.
    pub fn takes_over(&self, begun: u32) -> bool {
        const HIDDEN_OR_SENSITIVE: u32 = 0x40 | 0x80;
        const PASSWORD: u32 = 8;
        const PIN: u32 = 9;
        begun > self.after_edit
            && self.content_hint & HIDDEN_OR_SENSITIVE == 0
            && !matches!(self.content_purpose, PASSWORD | PIN)
    }

    /// The field with only what a Wayland compositor accepts.
    pub fn sanitized(mut self) -> Self {
        self.surrounding = self.surrounding.filter(|s| {
            fits(&s.text) && is_offset(&s.text, s.cursor) && is_offset(&s.text, s.anchor)
        });
        self.cursor = self.cursor.filter(|[_, _, w, h]| *w >= 0 && *h >= 0);
        self
    }
}

impl TextInputEdit {
    /// The edit with only what a Wayland app accepts.
    pub fn sanitized(mut self) -> Self {
        self.preedit = self.preedit.filter(|p| fits(&p.text)).map(|mut p| {
            if !is_offset(&p.text, p.begin) || !is_offset(&p.text, p.end) {
                (p.begin, p.end) = (-1, -1);
            }
            p
        });
        self.commit = self.commit.filter(|text| fits(text));
        self
    }
}

fn fits(text: &str) -> bool {
    text.len() <= MAX_TEXT && !text.contains('\0')
}

fn is_offset(text: &str, offset: i32) -> bool {
    usize::try_from(offset).is_ok_and(|o| text.is_char_boundary(o))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_offsets_between_characters_are_passed_on() {
        let field = |cursor| {
            TextField {
                surrounding: Some(SurroundingText {
                    text: "日本".into(),
                    cursor,
                    anchor: 0,
                }),
                ..TextField::default()
            }
            .sanitized()
        };
        assert!(field(3).surrounding.is_some());
        assert!(field(6).surrounding.is_some());
        for bad in [-1, 1, 7] {
            assert_eq!(field(bad).surrounding, None, "{bad}");
        }
    }

    #[test]
    fn a_preedit_keeps_its_text_when_its_cursor_is_wrong() {
        let edit = |begin, end| {
            let preedit = Preedit {
                text: "に".into(),
                begin,
                end,
            };
            let edit = TextInputEdit {
                preedit: Some(preedit),
                ..TextInputEdit::default()
            };
            let p = edit.sanitized().preedit.unwrap();
            (p.text, p.begin, p.end)
        };
        assert_eq!(edit(0, 3), ("に".into(), 0, 3));
        assert_eq!(edit(-1, -1), ("に".into(), -1, -1));
        assert_eq!(edit(0, 2), ("に".into(), -1, -1));
    }

    #[test]
    fn text_a_wayland_message_cannot_hold_is_dropped() {
        for text in ["a\0b".to_owned(), "a".repeat(MAX_TEXT + 1)] {
            let edit = TextInputEdit {
                commit: Some(text),
                ..TextInputEdit::default()
            };
            assert_eq!(edit.sanitized().commit, None);
        }
    }
}
