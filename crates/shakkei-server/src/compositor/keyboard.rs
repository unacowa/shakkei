//! Keeps the session's keyboard in step with the client's.

use std::collections::HashSet;

use shakkei_proto::WindowId;
use smithay::backend::input::{InputTime, KeyState};
use smithay::input::keyboard::{FilterResult, KeyboardHandle, Keycode};
use smithay::input::SeatHandler;
use smithay::utils::{Serial, SERIAL_COUNTER};

use super::AppState;

impl AppState {
    pub(super) fn key_event(
        &mut self,
        window_id: WindowId,
        keycode: u32,
        pressed: bool,
        serial: Serial,
        time_ms: u32,
    ) {
        self.focused_window_id = window_id;
        let Some(keyboard) = self.seat.get_keyboard() else {
            return;
        };
        if let Some(target) = self.keyboard_focus_target_for_window(window_id) {
            if keyboard.current_focus().as_ref() != Some(&target) {
                keyboard.set_focus(self, Some(target), serial);
            }
        }
        let state = if pressed {
            KeyState::Pressed
        } else {
            KeyState::Released
        };
        let xkb_keycode = Keycode::from(keycode.saturating_add(8));
        // Guard against duplicate presses that would double-increment XKB modifier refcounts.
        if pressed && keyboard.pressed_keys().contains(&xkb_keycode) {
            return;
        }
        keyboard.input::<(), _>(
            self,
            xkb_keycode,
            state,
            serial,
            InputTime::from_millis(time_ms),
            |_, _, _| FilterResult::Forward,
        );
    }

    /// Only repeats into the window the key was pressed in; after a focus change the key is no
    /// longer held there.
    pub(super) fn key_repeat(&mut self, window_id: WindowId, keycode: u32, time_ms: u32) {
        let Some(keyboard) = self.seat.get_keyboard() else {
            return;
        };
        let target = self.keyboard_focus_target_for_window(window_id);
        if target.is_some() && keyboard.current_focus() == target {
            repeat_held_key(self, &keyboard, keycode, time_ms);
        }
    }

    pub(super) fn keyboard_enter(
        &mut self,
        window_id: WindowId,
        pressed_keys: &[u32],
        serial: Serial,
        time_ms: u32,
    ) {
        self.focused_window_id = window_id;
        if let Some(keyboard) = self.seat.get_keyboard() {
            let target = self.keyboard_focus_target_for_window(window_id);
            sync_keyboard_enter(self, &keyboard, target, pressed_keys, serial, time_ms);
        }
    }

    pub(super) fn keyboard_leave(&mut self, window_id: WindowId, serial: Serial, time_ms: u32) {
        let Some(keyboard) = self.seat.get_keyboard() else {
            return;
        };
        let target = self.keyboard_focus_target_for_window(window_id);
        let focus_matches = match (keyboard.current_focus(), target.as_ref()) {
            (Some(curr), Some(t)) => curr == *t,
            (_, None) => self.focused_window_id == window_id,
            (None, Some(_)) => true,
        };
        if focus_matches {
            clear_keyboard_focus_and_keys(self, &keyboard, serial, time_ms);
        }
    }
}

fn sync_keyboard_enter<D: SeatHandler + 'static>(
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    target: Option<D::KeyboardFocus>,
    evdev_pressed_keys: &[u32],
    serial: Serial,
    time_ms: u32,
) {
    let desired_keys: HashSet<Keycode> = evdev_pressed_keys
        .iter()
        .copied()
        .map(|kc| Keycode::from(kc.saturating_add(8)))
        .collect();
    let current_keys = keyboard.pressed_keys();

    if current_keys != desired_keys {
        // Temporarily unset focus while syncing held keys so Smithay updates its
        // internal pressed_keys, forwarded_pressed_keys, and XKB modifier state
        // without emitting spurious wl_keyboard::key press/release events to any client.
        if keyboard.current_focus().is_some() {
            keyboard.set_focus(state, None, serial);
        }
        for kc in current_keys.difference(&desired_keys) {
            keyboard.input::<(), _>(
                state,
                *kc,
                KeyState::Released,
                serial,
                InputTime::from_millis(time_ms),
                |_, _, _| FilterResult::Forward,
            );
        }
        for kc in desired_keys.difference(&current_keys) {
            keyboard.input::<(), _>(
                state,
                *kc,
                KeyState::Pressed,
                serial,
                InputTime::from_millis(time_ms),
                |_, _, _| FilterResult::Forward,
            );
        }
    }

    if let Some(target) = target {
        if keyboard.current_focus().as_ref() != Some(&target) {
            keyboard.set_focus(state, Some(target), serial);
        }
    }
}

/// The repeat delay advertised to apps alongside a repeat rate of 0 (repeat disabled).
pub(super) const KEY_REPEAT_DELAY_MS: i32 = 600;

/// evdev codes of keys that never auto-repeat (modifiers and locks); a repeat of one
/// would double-count it in the XKB modifier state.
const NON_REPEATING_KEYS: [u32; 11] = [29, 42, 54, 56, 58, 69, 70, 97, 100, 125, 126];

/// Deliver one client-side auto-repeat of evdev key `evdev_keycode` as another press with
/// no release in between. Apps and toolkits that repeat keys themselves on Wayland
/// synthesize presses the same way, so a key that is still held keeps looking held (no
/// spurious release) to programs that poll key state. Does nothing unless the key is held,
/// e.g. when its release already arrived. Returns whether the repeat was delivered.
fn repeat_held_key<D: SeatHandler + 'static>(
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    evdev_keycode: u32,
    time_ms: u32,
) -> bool {
    let kc = Keycode::from(evdev_keycode.saturating_add(8));
    if NON_REPEATING_KEYS.contains(&evdev_keycode) || !keyboard.pressed_keys().contains(&kc) {
        return false;
    }
    // `input` would absorb a press of a key that is already down; `input_forward` sends
    // the event to the focused client without touching the XKB state.
    keyboard.input_forward(
        state,
        kc,
        KeyState::Pressed,
        SERIAL_COUNTER.next_serial(),
        InputTime::from_millis(time_ms),
        false,
    );
    true
}

pub(super) fn clear_keyboard_focus_and_keys<D: SeatHandler + 'static>(
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    serial: Serial,
    time_ms: u32,
) {
    keyboard.set_focus(state, None, serial);
    let held: Vec<Keycode> = keyboard.pressed_keys().into_iter().collect();
    for kc in held {
        keyboard.input::<(), _>(
            state,
            kc,
            KeyState::Released,
            serial,
            InputTime::from_millis(time_ms),
            |_, _, _| FilterResult::Forward,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use smithay::input::keyboard::KeyboardTarget;
    use smithay::input::keyboard::KeysymHandle;
    use smithay::input::keyboard::ModifiersState;
    use smithay::input::keyboard::XkbConfig;
    use smithay::input::Seat;
    use smithay::input::SeatState;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
    use smithay::reexports::wayland_server::Client;
    use smithay::utils::IsAlive;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler;
    use smithay::wayland::compositor::CompositorState;
    use smithay::wayland::pointer_constraints::PointerConstraintsHandler;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MockKeyboardTarget(u32);

    impl IsAlive for MockKeyboardTarget {
        fn alive(&self) -> bool {
            true
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum RecordedKeyboardEvent {
        Enter(u32, Vec<u32>),
        Leave(u32),
        Key(u32, u32, KeyState),
        Modifiers(u32, bool, bool, bool, bool),
    }

    struct MockSeatState {
        seat_state: SeatState<Self>,
        events: Vec<RecordedKeyboardEvent>,
    }

    impl SeatHandler for MockSeatState {
        type KeyboardFocus = MockKeyboardTarget;
        type PointerFocus = WlSurface;
        type TouchFocus = WlSurface;

        fn seat_state(&mut self) -> &mut SeatState<Self> {
            &mut self.seat_state
        }
    }

    // Needed for `WlSurface` as the pointer focus; these tests never touch a surface.
    impl PointerConstraintsHandler for MockSeatState {}

    impl CompositorHandler for MockSeatState {
        fn compositor_state(&mut self) -> &mut CompositorState {
            unimplemented!()
        }
        fn client_compositor_state<'a>(&self, _client: &'a Client) -> &'a CompositorClientState {
            unimplemented!()
        }
        fn commit(&mut self, _surface: &WlSurface) {}
    }

    impl KeyboardTarget<MockSeatState> for MockKeyboardTarget {
        fn enter(
            &self,
            _seat: &Seat<MockSeatState>,
            data: &mut MockSeatState,
            keys: Vec<KeysymHandle<'_>>,
            _serial: Serial,
        ) {
            let mut raw: Vec<u32> = keys.into_iter().map(|k| k.raw_code().raw()).collect();
            raw.sort_unstable();
            data.events.push(RecordedKeyboardEvent::Enter(self.0, raw));
        }

        fn leave(&self, _seat: &Seat<MockSeatState>, data: &mut MockSeatState, _serial: Serial) {
            data.events.push(RecordedKeyboardEvent::Leave(self.0));
        }

        fn key(
            &self,
            _seat: &Seat<MockSeatState>,
            data: &mut MockSeatState,
            key: KeysymHandle<'_>,
            state: KeyState,
            _serial: Serial,
            _time: InputTime,
        ) {
            data.events.push(RecordedKeyboardEvent::Key(
                self.0,
                key.raw_code().raw(),
                state,
            ));
        }

        fn modifiers(
            &self,
            _seat: &Seat<MockSeatState>,
            data: &mut MockSeatState,
            modifiers: ModifiersState,
            _serial: Serial,
        ) {
            data.events.push(RecordedKeyboardEvent::Modifiers(
                self.0,
                modifiers.ctrl,
                modifiers.shift,
                modifiers.alt,
                modifiers.logo,
            ));
        }
    }

    #[test]
    fn keyboard_enter_syncs_held_modifiers_without_spurious_key_presses() {
        // evdev keycodes: KEY_LEFTCTRL = 29, KEY_LEFTSHIFT = 42, KEY_LEFTALT = 56
        const KEY_LEFTCTRL: u32 = 29;
        const KEY_LEFTSHIFT: u32 = 42;
        const KEY_LEFTALT: u32 = 56;

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_seat("seat0");
        let keyboard = seat.add_keyboard(XkbConfig::default(), 200, 25).unwrap();
        let mut state = MockSeatState {
            seat_state,
            events: Vec::new(),
        };

        // 1. Enter window 1 with Ctrl + Shift already held (including duplicate Ctrl to test dedup).
        sync_keyboard_enter(
            &mut state,
            &keyboard,
            Some(MockKeyboardTarget(1)),
            &[KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_LEFTCTRL],
            SERIAL_COUNTER.next_serial(),
            10,
        );

        let mods = keyboard.modifier_state();
        assert!(mods.ctrl && mods.shift && !mods.alt && !mods.logo);
        assert_eq!(
            state.events,
            vec![
                RecordedKeyboardEvent::Enter(1, vec![KEY_LEFTCTRL + 8, KEY_LEFTSHIFT + 8]),
                RecordedKeyboardEvent::Modifiers(1, true, true, false, false),
            ]
        );
        state.events.clear();

        // 2. Single release of Ctrl immediately clears ctrl (proving no XKB refcount drift).
        keyboard.input::<(), _>(
            &mut state,
            Keycode::from(KEY_LEFTCTRL + 8),
            KeyState::Released,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(20),
            |_, _, _| FilterResult::Forward,
        );
        let mods = keyboard.modifier_state();
        assert!(!mods.ctrl && mods.shift);
        state.events.clear();

        // 3. Leave window 1 while Shift is still held: no spurious key release forwarded,
        // and keyboard state is reset cleanly.
        clear_keyboard_focus_and_keys(&mut state, &keyboard, SERIAL_COUNTER.next_serial(), 30);
        assert_eq!(state.events, vec![RecordedKeyboardEvent::Leave(1)]);
        assert!(keyboard.pressed_keys().is_empty());
        assert!(!keyboard.modifier_state().shift);
        state.events.clear();

        // 4. Re-enter window 2 with Alt held (e.g., Alt+Tab): receives Enter + Modifiers(alt=true),
        // with zero spurious Key(Alt, Pressed) events.
        sync_keyboard_enter(
            &mut state,
            &keyboard,
            Some(MockKeyboardTarget(2)),
            &[KEY_LEFTALT],
            SERIAL_COUNTER.next_serial(),
            40,
        );
        assert!(keyboard.modifier_state().alt);
        assert_eq!(
            state.events,
            vec![
                RecordedKeyboardEvent::Enter(2, vec![KEY_LEFTALT + 8]),
                RecordedKeyboardEvent::Modifiers(2, false, false, true, false),
            ]
        );
    }

    #[test]
    fn client_key_repeat_is_delivered_as_press_without_release() {
        const KEY_A: u32 = 30;

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_seat("seat0");
        let keyboard = seat
            .add_keyboard(XkbConfig::default(), KEY_REPEAT_DELAY_MS, 0)
            .unwrap();
        let mut state = MockSeatState {
            seat_state,
            events: Vec::new(),
        };
        sync_keyboard_enter(
            &mut state,
            &keyboard,
            Some(MockKeyboardTarget(1)),
            &[],
            SERIAL_COUNTER.next_serial(),
            0,
        );

        // Not held: a repeat arriving after the release is dropped.
        state.events.clear();
        assert!(!repeat_held_key(&mut state, &keyboard, KEY_A, 5));
        assert!(state.events.is_empty());

        keyboard.input::<(), _>(
            &mut state,
            Keycode::from(KEY_A + 8),
            KeyState::Pressed,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(10),
            |_, _, _| FilterResult::Forward,
        );
        state.events.clear();

        assert!(repeat_held_key(&mut state, &keyboard, KEY_A, 20));
        assert_eq!(
            state.events,
            vec![RecordedKeyboardEvent::Key(1, KEY_A + 8, KeyState::Pressed),]
        );
        // Modifiers never repeat.
        keyboard.input::<(), _>(
            &mut state,
            Keycode::from(42u32 + 8),
            KeyState::Pressed,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(25),
            |_, _, _| FilterResult::Forward,
        );
        state.events.clear();
        assert!(!repeat_held_key(&mut state, &keyboard, 42, 30));
        assert!(state.events.is_empty());
        // Still held afterwards, so the final release from the client lifts it.
        assert!(keyboard.pressed_keys().contains(&Keycode::from(KEY_A + 8)));
    }
}
