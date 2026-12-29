//! The session's state with real apps on it, in one thread and without its loop: the test
//! carries the messages between them.

use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;

use calloop::EventLoop;
use oriel_proto::config::PresenceMode;
use oriel_proto::selection::ReceivedClipboard;
use oriel_proto::WindowId;
use smithay::input::pointer::{CursorIcon, CursorImageStatus};
use smithay::reexports::wayland_server::Display;
use tokio::sync::mpsc;
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_registry, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1, zxdg_toplevel_decoration_v1,
};
use wayland_protocols::xdg::shell::client::{
    xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base,
};

use crate::gpu::GpuMode;

use super::cursor::CursorOf;
use super::run::ClientState;
use super::{AppState, CompositorCommand, CompositorEvent, Options, SelectionFetcher};

struct Session {
    // The state's timers are in it. It never runs.
    _event_loop: EventLoop<'static, AppState>,
    display: Display<AppState>,
    state: AppState,
    events: mpsc::UnboundedReceiver<CompositorEvent>,
}

impl Session {
    fn new() -> Self {
        let event_loop = EventLoop::try_new().unwrap();
        let display = Display::new().unwrap();
        let (event_tx, events) = mpsc::unbounded_channel();
        let (cmd_tx, _) = calloop::channel::channel();
        let options = Options {
            command: Vec::new(),
            xwayland: false,
            gpu: GpuMode::Disabled,
            presence: PresenceMode::Client,
        };
        let state = AppState::new(
            &display.handle(),
            event_loop.handle(),
            "test".into(),
            &options,
            event_tx,
            cmd_tx,
        )
        .unwrap();
        Self {
            _event_loop: event_loop,
            display,
            state,
            events,
        }
    }

    fn app(&mut self) -> App {
        let (ours, theirs) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(theirs, Arc::new(ClientState::default()))
            .unwrap();
        let conn = Connection::from_socket(ours).unwrap();
        let queue = conn.new_event_queue();
        conn.display().get_registry(&queue.handle(), ());
        let mut app = App {
            conn,
            queue,
            seen: Seen::default(),
        };
        self.exchange(&mut app);
        app
    }

    /// Let `app` and the session hear each other out.
    fn exchange(&mut self, app: &mut App) {
        for _ in 0..4 {
            app.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = app.queue.prepare_read() {
                // Nothing to read is an error too.
                let _ = guard.read();
            }
            app.queue.dispatch_pending(&mut app.seen).unwrap();
        }
    }

    fn command(&mut self, command: CompositorCommand) {
        self.state.handle_command(command);
    }

    /// What a client that connects now is told, besides that no text field has the focus.
    fn snapshot(&self) -> Vec<CompositorEvent> {
        let mut events = self.state.snapshot_events();
        events.retain(|event| !matches!(event, CompositorEvent::TextField { field: None, .. }));
        events
    }

    fn told(&mut self) -> Vec<CompositorEvent> {
        std::iter::from_fn(|| self.events.try_recv().ok()).collect()
    }

    /// Open a window of `app`, and return its id.
    fn window(&mut self, app: &mut App) -> (Window, WindowId) {
        let window = app.toplevel();
        self.exchange(app);
        app.draw(&window.surface, 64);
        self.exchange(app);
        let created = self.told().into_iter().find_map(|event| match event {
            CompositorEvent::WindowCreated { window_id, .. } => Some(window_id),
            _ => None,
        });
        (window, created.expect("the window is announced"))
    }

    fn keyboard_is_in(&mut self, window_id: WindowId) -> bool {
        let target = self.state.keyboard_focus_target_for_window(window_id);
        assert!(target.is_some());
        self.state.seat.get_keyboard().unwrap().current_focus() == target
    }
}

struct App {
    conn: Connection,
    queue: EventQueue<Seen>,
    seen: Seen,
}

#[derive(Default)]
struct Seen {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    wm_base: Option<xdg_wm_base::XdgWmBase>,
    decorations: Option<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
    /// The size and states each `xdg_toplevel.configure` gave, the last at the end.
    configures: Vec<((i32, i32), Vec<u8>)>,
}

struct Window {
    surface: wl_surface::WlSurface,
    xdg_surface: xdg_surface::XdgSurface,
    toplevel: xdg_toplevel::XdgToplevel,
}

impl Window {
    fn destroy(self) {
        self.toplevel.destroy();
        self.xdg_surface.destroy();
        self.surface.destroy();
    }
}

impl App {
    fn surface(&self) -> (wl_surface::WlSurface, xdg_surface::XdgSurface) {
        let qh = self.queue.handle();
        let compositor = self.seen.compositor.as_ref().unwrap();
        let surface = compositor.create_surface(&qh, ());
        let wm_base = self.seen.wm_base.as_ref().unwrap();
        let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
        (surface, xdg_surface)
    }

    fn toplevel(&self) -> Window {
        let (surface, xdg_surface) = self.surface();
        let toplevel = xdg_surface.get_toplevel(&self.queue.handle(), ());
        toplevel.set_title("title".into());
        surface.commit();
        Window {
            surface,
            xdg_surface,
            toplevel,
        }
    }

    fn popup(&self, parent: &Window) -> (wl_surface::WlSurface, xdg_popup::XdgPopup) {
        let qh = self.queue.handle();
        let positioner = self
            .seen
            .wm_base
            .as_ref()
            .unwrap()
            .create_positioner(&qh, ());
        positioner.set_size(16, 16);
        positioner.set_anchor_rect(0, 0, 1, 1);
        let (surface, xdg_surface) = self.surface();
        let popup = xdg_surface.get_popup(Some(&parent.xdg_surface), &positioner, &qh, ());
        surface.commit();
        (surface, popup)
    }

    fn draw(&self, surface: &wl_surface::WlSurface, side: i32) {
        let qh = self.queue.handle();
        let size = side * side * 4;
        let pixels = tempfile();
        pixels.set_len(size.unsigned_abs().into()).unwrap();
        let shm = self.seen.shm.as_ref().unwrap();
        let pool = shm.create_pool(pixels.as_fd(), size, &qh, ());
        let format = wl_shm::Format::Xrgb8888;
        let buffer = pool.create_buffer(0, side, side, side * 4, format, &qh, ());
        surface.attach(Some(&buffer), 0, 0);
        surface.damage(0, 0, side, side);
        surface.commit();
    }
}

fn tempfile() -> std::fs::File {
    // SAFETY: the name is a C string, and the new descriptor is ours alone.
    unsafe {
        let fd = libc::memfd_create(c"oriel-test".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0);
        std::os::fd::FromRawFd::from_raw_fd(fd)
    }
}

delegate_noop!(Seen: ignore wl_compositor::WlCompositor);
delegate_noop!(Seen: ignore wl_surface::WlSurface);
delegate_noop!(Seen: ignore wl_shm::WlShm);
delegate_noop!(Seen: ignore wl_shm_pool::WlShmPool);
delegate_noop!(Seen: ignore wl_buffer::WlBuffer);
delegate_noop!(Seen: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(Seen: ignore xdg_positioner::XdgPositioner);
delegate_noop!(Seen: ignore xdg_popup::XdgPopup);
delegate_noop!(Seen: ignore zxdg_decoration_manager_v1::ZxdgDecorationManagerV1);
delegate_noop!(Seen: ignore zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1);

impl Dispatch<wl_registry::WlRegistry, ()> for Seen {
    fn event(
        seen: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_registry::Event::Global {
            name, interface, ..
        } = event
        else {
            return;
        };
        if interface == wl_compositor::WlCompositor::interface().name {
            seen.compositor = Some(registry.bind(name, 4, qh, ()));
        } else if interface == wl_shm::WlShm::interface().name {
            seen.shm = Some(registry.bind(name, 1, qh, ()));
        } else if interface == xdg_wm_base::XdgWmBase::interface().name {
            seen.wm_base = Some(registry.bind(name, 1, qh, ()));
        } else if interface == zxdg_decoration_manager_v1::ZxdgDecorationManagerV1::interface().name
        {
            seen.decorations = Some(registry.bind(name, 1, qh, ()));
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for Seen {
    fn event(
        _: &mut Self,
        surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for Seen {
    fn event(
        seen: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_toplevel::Event::Configure {
            width,
            height,
            states,
        } = event
        {
            seen.configures.push(((width, height), states));
        }
    }
}

fn closed(events: &[CompositorEvent]) -> Vec<WindowId> {
    let closed = |event: &CompositorEvent| match event {
        CompositorEvent::WindowClosed { window_id } => Some(*window_id),
        _ => None,
    };
    events.iter().filter_map(closed).collect()
}

#[test]
fn a_window_is_told_with_its_first_picture_and_until_it_closes() {
    let mut session = Session::new();
    let mut app = session.app();
    let window = app.toplevel();
    session.exchange(&mut app);
    assert!(session.told().is_empty(), "nothing to show yet");

    app.draw(&window.surface, 64);
    session.exchange(&mut app);
    let told = session.told();
    let [CompositorEvent::WindowCreated {
        window_id,
        title,
        width: 64,
        height: 64,
        ..
    }, .., CompositorEvent::FrameCommitted { .. }] = &told[..]
    else {
        panic!("expected a window and its picture, got {told:?}");
    };
    assert_eq!(title, "title");

    let (popup_surface, _popup) = app.popup(&window);
    session.exchange(&mut app);
    app.draw(&popup_surface, 16);
    session.exchange(&mut app);
    let told = session.told();
    let [CompositorEvent::PopupCreated {
        window_id: popup_id,
        parent_id,
        ..
    }, CompositorEvent::FrameCommitted { .. }] = &told[..]
    else {
        panic!("expected a popup and its picture, got {told:?}");
    };
    assert_eq!(parent_id, window_id);

    // An app that ends takes its windows with it, and what is on them.
    drop(app);
    session
        .display
        .dispatch_clients(&mut session.state)
        .unwrap();
    let mut gone = closed(&session.told());
    gone.sort();
    assert_eq!(gone, [*window_id, *popup_id]);
    assert!(session.snapshot().is_empty());
}

#[test]
fn a_window_is_told_with_who_draws_its_title_bar() {
    use zxdg_toplevel_decoration_v1::Mode;
    let mut session = Session::new();
    let mut app = session.app();
    let told = |events: Vec<CompositorEvent>| -> Vec<bool> {
        let decoration = |event| match event {
            CompositorEvent::WindowCreated {
                server_side_decoration,
                ..
            } => Some(server_side_decoration),
            _ => None,
        };
        events.into_iter().filter_map(decoration).collect()
    };
    let window = app.toplevel();
    let manager = app.seen.decorations.as_ref().unwrap();
    let qh = app.queue.handle();
    let decoration = manager.get_toplevel_decoration(&window.toplevel, &qh, ());
    decoration.set_mode(Mode::ServerSide);
    session.exchange(&mut app);
    app.draw(&window.surface, 64);
    session.exchange(&mut app);
    assert_eq!(told(session.told()), [true]);

    // The app switches while it runs.
    decoration.set_mode(Mode::ClientSide);
    session.exchange(&mut app);
    assert_eq!(told(session.told()), [false]);
    assert_eq!(told(session.snapshot()), [false]);
    decoration.set_mode(Mode::ServerSide);
    session.exchange(&mut app);
    assert_eq!(told(session.told()), [true]);
}

#[test]
fn leaving_a_window_does_not_take_the_keyboard_from_the_next() {
    let mut session = Session::new();
    let mut app = session.app();
    let (_first_window, first) = session.window(&mut app);
    let (second_window, second) = session.window(&mut app);
    let enter = |window_id| CompositorCommand::KeyboardEnter {
        window_id,
        pressed_keys: Vec::new(),
    };
    session.command(enter(first));
    assert!(session.keyboard_is_in(first));
    // The client's desktop may tell the new focus before the end of the old.
    session.command(enter(second));
    session.command(CompositorCommand::KeyboardLeave { window_id: first });
    assert!(session.keyboard_is_in(second));

    let press = |window_id| CompositorCommand::KeyEvent {
        window_id,
        keycode: 30,
        pressed: true,
    };
    session.command(press(second));
    session.command(press(second));
    let keyboard = session.state.seat.get_keyboard().unwrap();
    assert_eq!(keyboard.pressed_keys().len(), 1);
    session.command(CompositorCommand::ReleaseInput);
    assert!(keyboard.pressed_keys().is_empty());

    second_window.destroy();
    session.exchange(&mut app);
    assert_eq!(closed(&session.told()), [second]);
}

#[test]
fn a_window_that_is_no_longer_maximized_gets_its_size_from_the_app() {
    let mut session = Session::new();
    let mut app = session.app();
    let (window, window_id) = session.window(&mut app);
    let configure = |(width, height), maximized| CompositorCommand::ConfigureWindow {
        window_id,
        width,
        height,
        scale_factor: 1.0,
        maximized,
        fullscreen: false,
        activated: false,
        tiled: false,
        resizing: false,
    };
    session.command(configure((1920, 1044), true));
    session.exchange(&mut app);
    let (size, states) = app.seen.configures.last().unwrap();
    assert_eq!(*size, (1920, 1044));
    assert!(!states.is_empty());

    // The app's own button: the answer is the desktop's, and not the size it has now.
    app.seen.configures.clear();
    window.toplevel.unset_maximized();
    session.exchange(&mut app);
    assert!(app.seen.configures.is_empty());
    session.command(configure((0, 0), false));
    session.exchange(&mut app);
    assert_eq!(app.seen.configures, [((0, 0), Vec::new())]);
}

#[test]
fn a_selection_replaced_while_it_was_read_is_not_told() {
    let mut session = Session::new();
    let offer = |offer_id| CompositorEvent::ClipboardOffer {
        offer_id,
        mimes: vec!["text/plain".into()],
        text: Some("text".into()),
        paths: None,
    };
    session.state.selections.owned_offer = Some(7);
    session.command(CompositorCommand::SelectionRead(offer(6)));
    assert!(session.told().is_empty());
    session.command(CompositorCommand::SelectionRead(offer(7)));
    assert_eq!(session.told().len(), 1);
    assert_eq!(session.snapshot().len(), 1);

    session.command(CompositorCommand::SetClipboard {
        clip: ReceivedClipboard {
            offer_id: 1,
            mimes: vec!["text/plain".into()],
            text: Some("the client's".into()),
            files: None,
        },
        fetch: SelectionFetcher(Arc::new(|_, _, _| {})),
    });
    session.command(CompositorCommand::SelectionRead(offer(7)));
    assert!(session.told().is_empty());
    assert!(session.snapshot().is_empty());
}

#[test]
fn a_client_that_connects_later_is_told_the_cursor() {
    let mut session = Session::new();
    let named = CursorImageStatus::Named(CursorIcon::Text);
    session.state.set_cursor(CursorOf::Pointer, named);
    session
        .state
        .set_cursor(CursorOf::Pointer, CursorImageStatus::Hidden);
    assert_eq!(session.told().len(), 2);
    let snapshot = session.snapshot();
    let [CompositorEvent::CursorUpdate { visible: false, .. }] = &snapshot[..] else {
        panic!("expected the last cursor alone, got {snapshot:?}");
    };
}
