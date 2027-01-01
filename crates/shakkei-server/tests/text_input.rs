//! `zwp_text_input_v3` as an app sees it, against the real headless compositor. In its own
//! process, for its own `XDG_RUNTIME_DIR`.

use std::os::fd::AsFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use shakkei_proto::config::PresenceMode;
use shakkei_proto::text_input::{Preedit, TextField, TextInputEdit};
use shakkei_server::compositor::{
    start_compositor, CompositorCommand, CompositorEvent, CompositorHandle, Options,
};
use shakkei_server::gpu::GpuMode;
use tokio::sync::mpsc::UnboundedReceiver;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_keyboard, wl_registry, wl_seat, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3, zwp_text_input_v3,
};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

const SIDE: i32 = 64;

/// What the app is told, in order.
#[derive(Debug, PartialEq)]
enum Seen {
    Enter,
    Leave,
    Preedit(Option<String>, i32, i32),
    Commit(Option<String>),
    Delete(u32, u32),
    Done(u32),
    Key(u32),
}

#[derive(Default)]
struct App {
    configured: bool,
    seen: Vec<Seen>,
}

delegate_noop!(App: ignore wl_compositor::WlCompositor);
delegate_noop!(App: ignore wl_surface::WlSurface);
delegate_noop!(App: ignore wl_shm::WlShm);
delegate_noop!(App: ignore wl_shm_pool::WlShmPool);
delegate_noop!(App: ignore wl_buffer::WlBuffer);
delegate_noop!(App: ignore wl_seat::WlSeat);
delegate_noop!(App: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(App: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(App: ignore zwp_text_input_manager_v3::ZwpTextInputManagerV3);

macro_rules! on_event {
    ($interface:ty, $data:ty, |$app:ident, $proxy:ident, $event:ident| $body:expr) => {
        impl Dispatch<$interface, $data> for App {
            fn event(
                $app: &mut Self,
                $proxy: &$interface,
                $event: <$interface as wayland_client::Proxy>::Event,
                _: &$data,
                _: &Connection,
                _: &QueueHandle<Self>,
            ) {
                $body
            }
        }
    };
}

on_event!(
    wl_registry::WlRegistry,
    GlobalListContents,
    |_app, _proxy, _event| {}
);
on_event!(xdg_surface::XdgSurface, (), |app, surface, event| {
    if let xdg_surface::Event::Configure { serial } = event {
        surface.ack_configure(serial);
        app.configured = true;
    }
});
on_event!(wl_keyboard::WlKeyboard, (), |app, _keyboard, event| {
    if let wl_keyboard::Event::Key { key, .. } = event {
        app.seen.push(Seen::Key(key));
    }
});
on_event!(
    zwp_text_input_v3::ZwpTextInputV3,
    (),
    |app, _input, event| {
        use zwp_text_input_v3::Event;
        app.seen.push(match event {
            Event::Enter { .. } => Seen::Enter,
            Event::Leave { .. } => Seen::Leave,
            Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => Seen::Preedit(text, cursor_begin, cursor_end),
            Event::CommitString { text } => Seen::Commit(text),
            Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => Seen::Delete(before_length, after_length),
            Event::Done { serial } => Seen::Done(serial),
            other => panic!("{other:?}"),
        });
    }
);

struct Session {
    compositor: CompositorHandle,
    events: UnboundedReceiver<CompositorEvent>,
    queue: EventQueue<App>,
    app: App,
}

impl Session {
    fn command(&self, command: CompositorCommand) {
        self.compositor.cmd_tx.send(command).unwrap();
    }

    /// What the app has seen since the last call, up to the event `last`.
    fn seen(&mut self, last: Seen) -> Vec<Seen> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.app.seen.contains(&last) {
            assert!(Instant::now() < deadline, "{:?}", self.app.seen);
            self.queue.roundtrip(&mut self.app).unwrap();
        }
        std::mem::take(&mut self.app.seen)
    }

    /// The next text field the client is told of.
    fn field(&mut self) -> Option<TextField> {
        self.queue.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            assert!(Instant::now() < deadline, "no text field");
            match self.events.try_recv() {
                Ok(CompositorEvent::TextField { field, .. }) => return field,
                Ok(_) => {}
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    fn edit(&self, field_id: u32, edit: TextInputEdit) {
        self.command(CompositorCommand::TextInputEdit { field_id, edit });
    }

    fn key(&self, window_id: u64, keycode: u32) {
        self.command(CompositorCommand::KeyEvent {
            window_id,
            keycode,
            pressed: true,
        });
    }
}

#[test]
fn an_app_gets_the_edits_for_the_field_it_is_in() {
    let dir = std::env::temp_dir().join(format!("shakkei-text-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::env::set_var("XDG_RUNTIME_DIR", &dir);
    let (compositor, events, _exited) = start_compositor(Options {
        command: Vec::new(),
        xwayland: false,
        gpu: GpuMode::Disabled,
        presence: PresenceMode::Client,
    })
    .unwrap();
    let stream = UnixStream::connect(dir.join(&compositor.socket_name)).unwrap();
    let conn = Connection::from_socket(stream).unwrap();
    let (globals, queue) = registry_queue_init::<App>(&conn).unwrap();
    let qh = queue.handle();
    let mut s = Session {
        compositor,
        events,
        queue,
        app: App::default(),
    };

    let seat: wl_seat::WlSeat = globals.bind(&qh, 1..=5, ()).unwrap();
    let _keyboard = seat.get_keyboard(&qh, ());
    let manager: zwp_text_input_manager_v3::ZwpTextInputManagerV3 =
        globals.bind(&qh, 1..=1, ()).unwrap();
    let input = manager.get_text_input(&seat, &qh, ());
    let wl_compositor: wl_compositor::WlCompositor = globals.bind(&qh, 1..=4, ()).unwrap();
    let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ()).unwrap();
    let wm_base: xdg_wm_base::XdgWmBase = globals.bind(&qh, 1..=1, ()).unwrap();
    let surface = wl_compositor.create_surface(&qh, ());
    let _toplevel = wm_base
        .get_xdg_surface(&surface, &qh, ())
        .get_toplevel(&qh, ());
    surface.commit();
    while !s.app.configured {
        s.queue.roundtrip(&mut s.app).unwrap();
    }
    let size = SIDE * SIDE * 4;
    let pixels = std::fs::File::create_new(dir.join("pixels")).unwrap();
    pixels.set_len(size.unsigned_abs().into()).unwrap();
    let buffer = shm
        .create_pool(pixels.as_fd(), size, &qh, ())
        .create_buffer(0, SIDE, SIDE, SIDE * 4, wl_shm::Format::Xrgb8888, &qh, ());
    surface.attach(Some(&buffer), 0, 0);
    surface.damage(0, 0, SIDE, SIDE);
    surface.commit();
    assert_eq!(s.seen(Seen::Enter), [Seen::Enter]);

    // A field, then the cursor moving in it.
    input.enable();
    input.set_surrounding_text("日本".into(), 6, 6);
    input.set_cursor_rectangle(10, 20, 0, 12);
    input.commit();
    let field = s.field().unwrap();
    assert_eq!(field.surrounding.as_ref().unwrap().text, "日本");
    assert_eq!(field.cursor, Some([10, 20, 0, 12]));
    input.set_cursor_rectangle(15, 20, 0, 12);
    input.commit();
    let moved = s.field().unwrap();
    assert_eq!(moved.id, field.id);
    assert_eq!(moved.cursor, Some([15, 20, 0, 12]));
    assert_eq!(moved.surrounding, field.surrounding);

    // Edits arrive whole, and in order with the keys around them.
    s.key(1, 30);
    let preedit = Preedit {
        text: "に".into(),
        begin: 0,
        end: 3,
    };
    s.edit(
        moved.id,
        TextInputEdit {
            preedit: Some(preedit),
            commit: Some("語".into()),
            delete: (3, 0),
            serial: 1,
            begun: 1,
        },
    );
    s.edit(
        moved.id,
        TextInputEdit {
            serial: 2,
            begun: 1,
            ..TextInputEdit::default()
        },
    );
    s.key(1, 48);
    assert_eq!(
        s.seen(Seen::Key(48)),
        [
            Seen::Key(30),
            Seen::Preedit(Some("に".into()), 0, 3),
            Seen::Commit(Some("語".into())),
            Seen::Delete(3, 0),
            Seen::Done(2),
            Seen::Done(2),
            Seen::Key(48),
        ]
    );

    // Starting over, here by leaving it first, makes it another field. What was begun for the old one is dropped.
    input.disable();
    input.commit();
    input.enable();
    input.commit();
    let next = s.field().unwrap();
    assert_ne!(next.id, field.id);
    assert_eq!(next.surrounding, None);
    assert_eq!(next.after_edit, 2);
    let commit = |text: &str, serial, begun| TextInputEdit {
        commit: Some(text.into()),
        serial,
        begun,
        ..TextInputEdit::default()
    };
    s.edit(field.id, commit("late", 3, 2));
    // The user went on typing before the client knew of the field. None of it is for the text in
    // the old one.
    s.edit(
        field.id,
        TextInputEdit {
            delete: (3, 0),
            ..commit("first", 4, 4)
        },
    );
    s.edit(next.id, commit("new", 5, 5));
    s.key(1, 31);
    assert_eq!(
        s.seen(Seen::Key(31)),
        [
            Seen::Commit(Some("first".into())),
            Seen::Done(4),
            Seen::Commit(Some("new".into())),
            Seen::Done(4),
            Seen::Key(31),
        ]
    );

    // A client that comes back to the window is told again.
    s.command(CompositorCommand::KeyboardEnter {
        window_id: 1,
        pressed_keys: vec![30, 48, 31],
    });
    assert_eq!(s.field().unwrap(), next);

    // Without the keyboard there is no field, until the app enables one again.
    s.command(CompositorCommand::KeyboardLeave { window_id: 1 });
    assert_eq!(s.field(), None);
    s.edit(next.id, commit("late", 6, 6));
    s.command(CompositorCommand::KeyboardEnter {
        window_id: 1,
        pressed_keys: Vec::new(),
    });
    assert_eq!(s.seen(Seen::Enter), [Seen::Leave, Seen::Enter]);
    input.enable();
    input.set_content_type(
        zwp_text_input_v3::ContentHint::None,
        zwp_text_input_v3::ContentPurpose::Password,
    );
    input.commit();
    assert!(s.field().is_some());
    // The input method is not for passwords.
    s.edit(next.id, commit("kana", 7, 7));
    s.key(1, 32);
    assert_eq!(s.seen(Seen::Key(32)), [Seen::Key(32)]);
    input.disable();
    input.commit();
    assert_eq!(s.field(), None);

    std::fs::remove_dir_all(&dir).unwrap();
}
