//! The session's state with real apps on it, in one thread and without its loop: the test
//! carries the messages between them.

use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::time::Duration;

use calloop::EventLoop;
use shakkei_proto::config::PresenceMode;
use shakkei_proto::selection::ReceivedClipboard;
use shakkei_proto::WindowId;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::{Buffer as _, Format, Fourcc, Modifier};
use smithay::input::pointer::{CursorIcon, CursorImageStatus};
use smithay::reexports::drm::control::Device as _;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Display, Resource as _};
use smithay::wayland::compositor::give_role;
use smithay::wayland::seat::CURSOR_IMAGE_ROLE;
use tokio::sync::mpsc;
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_registry, wl_shm, wl_shm_pool, wl_subcompositor, wl_subsurface,
    wl_surface,
};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1, zwp_linux_dmabuf_v1,
};
use wayland_protocols::wp::linux_drm_syncobj::v1::client::{
    wp_linux_drm_syncobj_manager_v1, wp_linux_drm_syncobj_surface_v1,
    wp_linux_drm_syncobj_timeline_v1,
};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1, zxdg_toplevel_decoration_v1,
};
use wayland_protocols::xdg::shell::client::{
    xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base,
};

use crate::gbm::Gbm;
use crate::gpu::{FramePixels, GpuMode};

use super::cursor::CursorOf;
use super::run::ClientState;
use super::{AppState, CompositorCommand, CompositorEvent, Options, SelectionFetcher};

struct Session {
    /// The state's timers are in it. Only tests with a GPU run it.
    event_loop: EventLoop<'static, AppState>,
    display: Display<AppState>,
    state: AppState,
    events: mpsc::UnboundedReceiver<CompositorEvent>,
}

impl Session {
    fn new() -> Self {
        Self::on(GpuMode::Disabled)
    }

    fn on(gpu: GpuMode) -> Self {
        let event_loop = EventLoop::try_new().unwrap();
        let display = Display::new().unwrap();
        let (event_tx, events) = mpsc::unbounded_channel();
        let (cmd_tx, _) = calloop::channel::channel();
        let options = Options {
            command: Vec::new(),
            xwayland: false,
            gpu,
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
            event_loop,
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

    /// Show `buffer` on `window`, wait for the picture, and return it.
    fn show(
        &mut self,
        app: &mut App,
        window: &Window,
        buffer: &wl_buffer::WlBuffer,
    ) -> FramePixels {
        window.surface.attach(Some(buffer), 0, 0);
        window.surface.damage(0, 0, 64, 64);
        window.surface.commit();
        for _ in 0..200 {
            self.exchange(app);
            let picture = self.told().into_iter().find_map(|event| match event {
                CompositorEvent::FrameCommitted { pixels, .. } => Some(pixels),
                _ => None,
            });
            if let Some(picture) = picture {
                return picture;
            }
            self.run(Duration::from_millis(10));
        }
        panic!("the picture never came");
    }

    fn run(&mut self, timeout: Duration) {
        self.event_loop.dispatch(timeout, &mut self.state).unwrap();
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
    dmabuf: Option<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
    subcompositor: Option<wl_subcompositor::WlSubcompositor>,
    syncobj: Option<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1>,
    /// The size and states each `xdg_toplevel.configure` gave, the last at the end.
    configures: Vec<((i32, i32), Vec<u8>)>,
    /// The buffers given back.
    released: Vec<wl_buffer::WlBuffer>,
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

impl App {
    fn dmabuf(&self, dmabuf: &Dmabuf) -> wl_buffer::WlBuffer {
        let qh = self.queue.handle();
        let params = self.seen.dmabuf.as_ref().unwrap().create_params(&qh, ());
        let modifier = u64::from(dmabuf.format().modifier);
        let (high, low) = ((modifier >> 32) as u32, modifier as u32);
        let planes = dmabuf.handles().zip(dmabuf.offsets()).zip(dmabuf.strides());
        for (i, ((fd, offset), stride)) in (0..).zip(planes) {
            params.add(fd, i, offset, stride, high, low);
        }
        let (size, format) = (dmabuf.size(), dmabuf.format().code as u32);
        let flags = zwp_linux_buffer_params_v1::Flags::empty();
        params.create_immed(size.w, size.h, format, flags, &qh, ())
    }
}

fn tempfile() -> std::fs::File {
    // SAFETY: the name is a C string, and the new descriptor is ours alone.
    unsafe {
        let fd = libc::memfd_create(c"shakkei-test".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0);
        std::os::fd::FromRawFd::from_raw_fd(fd)
    }
}

delegate_noop!(Seen: ignore wl_compositor::WlCompositor);
delegate_noop!(Seen: ignore wl_surface::WlSurface);
delegate_noop!(Seen: ignore wl_shm::WlShm);
delegate_noop!(Seen: ignore wl_subcompositor::WlSubcompositor);
delegate_noop!(Seen: ignore wl_subsurface::WlSubsurface);
delegate_noop!(Seen: ignore wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1);
delegate_noop!(Seen: ignore wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1);
delegate_noop!(Seen: ignore wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1);
delegate_noop!(Seen: ignore wl_shm_pool::WlShmPool);
delegate_noop!(Seen: ignore zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1);
delegate_noop!(Seen: ignore zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1);

impl Dispatch<wl_buffer::WlBuffer, ()> for Seen {
    fn event(
        seen: &mut Self,
        buffer: &wl_buffer::WlBuffer,
        _: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        seen.released.push(buffer.clone());
    }
}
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
        } else if interface == zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1::interface().name {
            seen.dmabuf = Some(registry.bind(name, 3, qh, ()));
        } else if interface == wl_subcompositor::WlSubcompositor::interface().name {
            seen.subcompositor = Some(registry.bind(name, 1, qh, ()));
        } else if interface
            == wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1::interface().name
        {
            seen.syncobj = Some(registry.bind(name, 1, qh, ()));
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

/// GTK hides the cursor this way.
#[test]
fn a_cursor_without_a_picture_is_hidden() {
    let mut session = Session::new();
    let mut app = session.app();
    let qh = app.queue.handle();
    let (_window, window_id) = session.window(&mut app);
    let cursor = app.seen.compositor.as_ref().unwrap();
    let cursor = cursor.create_surface(&qh, ());
    session.exchange(&mut app);
    let window = &session.state.windows[&window_id].window;
    let client = window.toplevel().unwrap().wl_surface().client().unwrap();
    let ours: WlSurface = client
        .object_from_protocol_id(&session.display.handle(), cursor.id().protocol_id())
        .unwrap();
    give_role(&ours, CURSOR_IMAGE_ROLE).unwrap();
    session.told();

    let hidden = |told: &[CompositorEvent]| {
        matches!(told, [CompositorEvent::CursorUpdate { visible: false, .. }])
    };
    let shown = |told: &[CompositorEvent]| matches!(told, [CompositorEvent::CursorBitmap { .. }]);
    let image = CursorImageStatus::Surface(ours);
    session.state.set_cursor(CursorOf::Pointer, image.clone());
    assert!(hidden(&session.told()));
    app.draw(&cursor, 16);
    session.exchange(&mut app);
    assert!(shown(&session.told()));

    cursor.attach(None, 0, 0);
    cursor.commit();
    session.exchange(&mut app);
    assert!(hidden(&session.told()));
    session.state.set_cursor(CursorOf::Pointer, image);
    assert!(hidden(&session.told()));
}

/// Whoever still reads an app's buffer keeps it from the app, but never all it has.
#[test]
fn an_app_gets_a_buffer_back_once_nobody_reads_it() {
    let mut session = Session::on(GpuMode::Auto);
    let mut app = session.app();
    let gpu = session.state.gpu.importer.as_ref();
    let format = gpu.map(|gpu| (gpu.node(), gpu.formats()));
    let buffers = format.and_then(|(node, formats)| {
        let gbm = Gbm::open(node)?;
        let is_tiled = |format: &&Format| {
            format.code == Fourcc::Argb8888
                && !matches!(format.modifier, Modifier::Invalid | Modifier::Linear)
        };
        let format = *formats.iter().find(is_tiled)?;
        let buffer = |_| Some(app.dmabuf(&gbm.allocate((64, 64), format)?));
        (0..4).map(buffer).collect::<Option<Vec<_>>>()
    });
    let Some(buffers) = buffers else {
        eprintln!("Skipping buffer release test: no GPU buffers here");
        return;
    };
    let window = app.toplevel();
    session.exchange(&mut app);

    let first = session.show(&mut app, &window, &buffers[0]);
    let FramePixels::Gpu(handle) = &first else {
        panic!("expected a picture on the GPU");
    };
    if handle.app_frame().is_none() {
        eprintln!("Skipping buffer release test: buffers are copied here");
        return;
    }
    // Which of `buffers` were given back since the last time.
    let released = |session: &mut Session, app: &mut App| -> Vec<usize> {
        session.run(Duration::ZERO);
        session.exchange(app);
        let position = |released| buffers.iter().position(|buffer| *buffer == released);
        app.seen.released.drain(..).filter_map(position).collect()
    };
    drop(first);
    assert_eq!(
        released(&mut session, &mut app),
        [0; 0],
        "it is on the screen"
    );

    let second = session.show(&mut app, &window, &buffers[1]);
    assert_eq!(released(&mut session, &mut app), [0]);

    // An encoder has the second when the third comes.
    let FramePixels::Gpu(handle) = &second else {
        panic!("expected a picture on the GPU");
    };
    let read = handle.as_texture_frame();
    drop(second);
    let third = session.show(&mut app, &window, &buffers[2]);
    assert_eq!(released(&mut session, &mut app), [0; 0]);
    let FramePixels::Gpu(handle) = &third else {
        panic!("expected a picture on the GPU");
    };
    let read_too = handle.as_texture_frame();
    drop(third);

    // One more would leave the app without any, so this one is copied.
    let copied = session.show(&mut app, &window, &buffers[0]);
    assert!(matches!(&copied, FramePixels::Gpu(handle) if handle.app_frame().is_none()));
    assert_eq!(released(&mut session, &mut app), [0]);

    // Readers end on threads of their own.
    std::thread::spawn(move || drop(read)).join().unwrap();
    assert_eq!(released(&mut session, &mut app), [1]);
    drop(read_too);
    assert_eq!(released(&mut session, &mut app), [2]);

    // An encoder that takes long gets a copy even if there are others.
    drop(copied);
    for (encode_time, stays_in_place) in [(0, true), (30, false)] {
        let FramePixels::Gpu(handle) = session.show(&mut app, &window, &buffers[1]) else {
            panic!("expected a picture on the GPU");
        };
        let encode = handle.measure_encode();
        std::thread::sleep(Duration::from_millis(encode_time));
        drop(encode);
        let next = session.show(&mut app, &window, &buffers[2]);
        let FramePixels::Gpu(next) = &next else {
            panic!("expected a picture on the GPU");
        };
        assert_eq!(next.app_frame().is_some(), stays_in_place);
    }
    released(&mut session, &mut app);

    // A window that closes keeps nothing.
    drop(session.show(&mut app, &window, &buffers[3]));
    assert_eq!(released(&mut session, &mut app), [0; 0]);
    window.destroy();
    session.exchange(&mut app);
    drop(session.told());
    assert_eq!(released(&mut session, &mut app), [3]);
    for buffer in &buffers {
        buffer.destroy();
    }
    session.exchange(&mut app);
    session.run(Duration::ZERO);
    assert!(session.state.gpu.surface_buffers.is_empty());
}

/// A part of a window that is closed before it was drawn does not hold the window for ever.
#[test]
fn a_subsurface_destroyed_while_it_is_drawn_does_not_stop_its_window() {
    let mut session = Session::on(GpuMode::Auto);
    let mut app = session.app();
    let gpu = session.state.gpu.importer.as_ref();
    let gpu = gpu.and_then(|gpu| Some((gpu.node(), gpu.formats(), gpu.syncobj_device()?)));
    let gpu = gpu.and_then(|(node, formats, device)| {
        let gbm = Gbm::open(node)?;
        let argb = |format: &&Format| format.code == Fourcc::Argb8888;
        let format = *formats.iter().find(argb)?;
        let buffer = |_| Some(app.dmabuf(&gbm.allocate((64, 64), format)?));
        let buffers = (0..3).map(buffer).collect::<Option<Vec<_>>>()?;
        Some((buffers, device))
    });
    let (Some((buffers, device)), Some(syncobj)) = (gpu, app.seen.syncobj.clone()) else {
        eprintln!("Skipping subsurface test: no GPU buffers or explicit sync here");
        return;
    };
    let window = app.toplevel();
    session.exchange(&mut app);
    drop(session.show(&mut app, &window, &buffers[0]));

    // The app never finishes drawing the part.
    let qh = app.queue.handle();
    let part = app
        .seen
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&qh, ());
    let subcompositor = app.seen.subcompositor.as_ref().unwrap();
    let subsurface = subcompositor.get_subsurface(&part, &window.surface, &qh, ());
    let points = device.create_syncobj(false).unwrap();
    let points = device.syncobj_to_fd(points, false).unwrap();
    let timeline = syncobj.import_timeline(points.as_fd(), &qh, ());
    let sync = syncobj.get_surface(&part, &qh, ());
    sync.set_acquire_point(&timeline, 0, 1);
    sync.set_release_point(&timeline, 0, 2);
    part.attach(Some(&buffers[1]), 0, 0);
    part.damage(0, 0, 64, 64);
    part.commit();
    window.surface.commit();
    session.exchange(&mut app);
    assert_eq!(session.state.gpu.jobs.len(), 1, "the part is waited for");

    sync.destroy();
    subsurface.destroy();
    part.destroy();
    drop(session.show(&mut app, &window, &buffers[2]));
}
