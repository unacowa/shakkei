//! What an app and the compositor tell each other about a window outside of its frames, against
//! the real headless compositor. In its own process, for its own `XDG_RUNTIME_DIR`.

use std::os::fd::AsFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use shakkei_proto::config::PresenceMode;
use shakkei_server::compositor::{start_compositor, CompositorCommand, CompositorEvent, Options};
use shakkei_server::gpu::GpuMode;
use tokio::sync::mpsc::UnboundedReceiver;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_registry, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

const SIDE: i32 = 64;

#[derive(Default)]
struct App {
    configured: bool,
    asked_to_close: bool,
}

delegate_noop!(App: ignore wl_compositor::WlCompositor);
delegate_noop!(App: ignore wl_surface::WlSurface);
delegate_noop!(App: ignore wl_shm::WlShm);
delegate_noop!(App: ignore wl_shm_pool::WlShmPool);
delegate_noop!(App: ignore wl_buffer::WlBuffer);
delegate_noop!(App: ignore xdg_wm_base::XdgWmBase);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for App {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for App {
    fn event(
        app: &mut Self,
        surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
            app.configured = true;
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for App {
    fn event(
        app: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        app.asked_to_close |= matches!(event, xdg_toplevel::Event::Close);
    }
}

/// The events up to the first one `wanted` picks, or all of a short while.
fn events_until(
    events: &mut UnboundedReceiver<CompositorEvent>,
    wanted: impl Fn(&CompositorEvent) -> bool,
) -> Vec<CompositorEvent> {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut seen = Vec::new();
    while Instant::now() < deadline {
        match events.try_recv() {
            Ok(event) => {
                let done = wanted(&event);
                seen.push(event);
                if done {
                    break;
                }
            }
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    seen
}

fn dispatch_until(queue: &mut EventQueue<App>, app: &mut App, done: impl Fn(&App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(app) {
        assert!(Instant::now() < deadline, "the compositor did not answer");
        queue.roundtrip(app).unwrap();
    }
}

#[test]
fn names_and_close_requests_need_no_frame() {
    let dir = std::env::temp_dir().join(format!("shakkei-window-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::env::set_var("XDG_RUNTIME_DIR", &dir);
    let (compositor, mut events, exited) = start_compositor(Options {
        command: Vec::new(),
        xwayland: false,
        gpu: GpuMode::Disabled,
        presence: PresenceMode::Client,
    })
    .unwrap();

    let stream = UnixStream::connect(dir.join(&compositor.socket_name)).unwrap();
    let conn = Connection::from_socket(stream).unwrap();
    let (globals, mut queue) = registry_queue_init::<App>(&conn).unwrap();
    let qh = queue.handle();
    let wl_compositor: wl_compositor::WlCompositor = globals.bind(&qh, 1..=4, ()).unwrap();
    let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ()).unwrap();
    let wm_base: xdg_wm_base::XdgWmBase = globals.bind(&qh, 1..=1, ()).unwrap();

    let mut app = App::default();
    let surface = wl_compositor.create_surface(&qh, ());
    let toplevel = wm_base
        .get_xdg_surface(&surface, &qh, ())
        .get_toplevel(&qh, ());
    // Names set before the window is shown come with it, not on their own.
    toplevel.set_title("first".into());
    toplevel.set_app_id("app.first".into());
    surface.commit();
    dispatch_until(&mut queue, &mut app, |app| app.configured);
    let size = SIDE * SIDE * 4;
    let pixels = std::fs::File::create_new(dir.join("pixels")).unwrap();
    pixels.set_len(size.unsigned_abs().into()).unwrap();
    let buffer = shm
        .create_pool(pixels.as_fd(), size, &qh, ())
        .create_buffer(0, SIDE, SIDE, SIDE * 4, wl_shm::Format::Xrgb8888, &qh, ());
    surface.attach(Some(&buffer), 0, 0);
    surface.damage(0, 0, SIDE, SIDE);
    surface.commit();
    queue.roundtrip(&mut app).unwrap();
    let is_frame = |ev: &CompositorEvent| matches!(ev, CompositorEvent::FrameCommitted { .. });
    let names = |seen: &[CompositorEvent]| -> Vec<(u64, String, String)> {
        seen.iter()
            .filter_map(|ev| match ev {
                CompositorEvent::WindowCreated {
                    window_id,
                    title,
                    app_id,
                    ..
                } => Some((*window_id, title.clone(), app_id.clone())),
                _ => None,
            })
            .collect()
    };
    let shown = names(&events_until(&mut events, is_frame));
    let [(id, title, app_id)] = &shown[..] else {
        panic!("expected one window, got {shown:?}");
    };
    assert_eq!((title.as_str(), app_id.as_str()), ("first", "app.first"));

    // No commit follows any of these. Setting the same title again is not a change.
    toplevel.set_title("second".into());
    toplevel.set_title("second".into());
    toplevel.set_app_id("app.second".into());
    queue.roundtrip(&mut app).unwrap();
    let seen = events_until(
        &mut events,
        |ev| matches!(ev, CompositorEvent::WindowCreated { app_id, .. } if app_id == "app.second"),
    );
    assert!(!seen.iter().any(is_frame));
    let renamed = |title: &str, app_id: &str| (*id, title.to_owned(), app_id.to_owned());
    assert_eq!(
        names(&seen),
        [
            renamed("second", "app.first"),
            renamed("second", "app.second")
        ]
    );

    let close = CompositorCommand::CloseWindow { window_id: *id };
    compositor.cmd_tx.send(close).unwrap();
    dispatch_until(&mut queue, &mut app, |app| app.asked_to_close);

    // Stopping ends the thread and takes the display from the app, while the process goes on.
    compositor.cmd_tx.send(CompositorCommand::Stop).unwrap();
    assert!(
        exited.blocking_recv().is_err(),
        "it ends by dropping its end"
    );
    assert!(queue.roundtrip(&mut app).is_err(), "the app has no display");
    assert!(
        compositor.cmd_tx.send(CompositorCommand::Stop).is_err(),
        "nothing takes commands any more"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}
