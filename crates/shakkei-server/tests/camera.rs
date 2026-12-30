//! A camera's way through the real client and server: from a test pattern in a `PipeWire` of the
//! test's own to an app that takes the session's camera there. No real camera is touched.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use calloop::channel;
use pipewire as pw;
use pw::spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use pw::spa::param::video::VideoFormat;
use pw::spa::param::ParamType;
use pw::spa::pod::{object, property, Object, Pod, Property, Value};
use pw::spa::utils::{Direction, Fraction, Rectangle, SpaTypes};
use pw::stream::{StreamFlags, StreamRc, StreamState};
use pw::{properties::properties, properties::PropertiesBox};
use shakkei_client::window::create_ui_channel;
use shakkei_server::compositor::{CompositorCommand, CompositorEvent, CompositorHandle};
use shakkei_server::quic::{
    bind_endpoint, generate_ephemeral_credentials, run_server, ListenSpec, TokenGrant, TokenMap,
};
use tokio::sync::mpsc;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;

/// No hardware, D-Bus or saved state.
const WIREPLUMBER_CONF: &str = r#"wireplumber.profiles = {
  main = {
    inherits = [ base, mixin.systemwide-session, mixin.stateless ]
    metadata.sm-settings = required
    metadata.sm-objects = required
    policy.standard = required
    hardware.audio = disabled
    hardware.bluetooth = disabled
    hardware.video-capture = disabled
    support.dbus = disabled
    support.system-dbus = disabled
    script.client.access-flatpak = disabled
    script.client.access-snap = disabled
  }
}
"#;

/// A `PipeWire` of the test's own in `dir`, stopped on drop.
struct PrivatePipeWire(Vec<Child>);

impl PrivatePipeWire {
    fn start(dir: &Path) -> Self {
        let conf = dir.join("config/wireplumber/wireplumber.conf.d");
        std::fs::create_dir_all(&conf).unwrap();
        std::fs::write(conf.join("99-test.conf"), WIREPLUMBER_CONF).unwrap();
        let spawn = |bin: &str| {
            Command::new(bin)
                .env("XDG_RUNTIME_DIR", dir)
                .env("PIPEWIRE_RUNTIME_DIR", dir)
                .env("XDG_CONFIG_HOME", dir.join("config"))
                .env("XDG_STATE_HOME", dir.join("state"))
                .env_remove("WIREPLUMBER_CONFIG_DIR")
                .env_remove("WIREPLUMBER_DATA_DIR")
                .env_remove("DBUS_SESSION_BUS_ADDRESS")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        };
        let mut this = Self(vec![spawn("pipewire")]);
        wait("PipeWire", || dir.join("pipewire-0").exists());
        this.0.push(spawn("wireplumber"));
        this
    }
}

impl Drop for PrivatePipeWire {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn wait(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "no {what} within 20s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn serialize(object: Object) -> Vec<u8> {
    let written = pw::spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &Value::Object(object),
    );
    written.unwrap().0.into_inner()
}

/// A stream on a thread of its own, closed on drop.
struct TestStream {
    quit: pw::channel::Sender<()>,
    thread: Option<std::thread::JoinHandle<()>>,
    streaming: Arc<AtomicBool>,
}

impl TestStream {
    /// `process` gets the memory of each buffer and says how much of it is used. A source is
    /// driven at 30 pictures per second.
    fn start(
        direction: Direction,
        format: VideoFormat,
        properties: impl FnOnce() -> PropertiesBox + Send + 'static,
        mut process: impl FnMut(&mut [u8]) -> usize + Send + 'static,
    ) -> Self {
        let (quit, quit_rx) = pw::channel::channel();
        let streaming = Arc::new(AtomicBool::new(false));
        let is_streaming = Arc::clone(&streaming);
        let source = direction == Direction::Output;
        let thread = std::thread::spawn(move || {
            pw::init();
            let mainloop = pw::main_loop::MainLoopRc::new(None).unwrap();
            let quit = mainloop.clone();
            let _quit = quit_rx.attach(mainloop.loop_(), move |()| quit.quit());
            let context = pw::context::ContextRc::new(&mainloop, None).unwrap();
            let core = context.connect_rc(None).unwrap();
            let stream = StreamRc::new(core, "test", properties()).unwrap();
            let _listener = stream
                .add_local_listener::<()>()
                .state_changed(move |_, (), _, state| {
                    is_streaming.store(state == StreamState::Streaming, Ordering::Relaxed);
                })
                .param_changed(move |stream, (), id, param| {
                    if source && id == ParamType::Format.as_raw() && param.is_some() {
                        let size = (WIDTH * HEIGHT * 2) as i32;
                        let buffers = serialize(Object {
                            type_: SpaTypes::ObjectParamBuffers.as_raw(),
                            id: ParamType::Buffers.as_raw(),
                            properties: vec![Property::new(
                                pw::spa::sys::SPA_PARAM_BUFFERS_size,
                                Value::Int(size),
                            )],
                        });
                        let buffers = Pod::from_bytes(&buffers).unwrap();
                        stream.update_params(&mut [buffers]).unwrap();
                    }
                })
                .process(move |stream, ()| {
                    let Some(mut buffer) = stream.dequeue_buffer() else {
                        return;
                    };
                    let data = &mut buffer.datas_mut()[0];
                    let used = process(data.data().unwrap());
                    if source {
                        let chunk = data.chunk_mut();
                        *chunk.offset_mut() = 0;
                        *chunk.stride_mut() = WIDTH as i32 * 2;
                        *chunk.size_mut() = used as u32;
                    }
                })
                .register()
                .unwrap();
            let format = object!(
                SpaTypes::ObjectParamFormat,
                ParamType::EnumFormat,
                property!(FormatProperties::MediaType, Id, MediaType::Video),
                property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
                property!(FormatProperties::VideoFormat, Id, format),
                property!(
                    FormatProperties::VideoSize,
                    Rectangle,
                    Rectangle {
                        width: WIDTH,
                        height: HEIGHT
                    }
                ),
                property!(
                    FormatProperties::VideoFramerate,
                    Fraction,
                    Fraction { num: 30, denom: 1 }
                ),
            );
            let format = serialize(format);
            let flags = if source {
                StreamFlags::DRIVER
            } else {
                StreamFlags::AUTOCONNECT
            };
            let format = &mut [Pod::from_bytes(&format).unwrap()];
            stream
                .connect(direction, None, flags | StreamFlags::MAP_BUFFERS, format)
                .unwrap();
            let driven = stream.clone();
            let timer = mainloop.loop_().add_timer(move |_| {
                let _ = driven.trigger_process();
            });
            if source {
                let interval = Some(Duration::from_millis(33));
                timer
                    .update_timer(interval, interval)
                    .into_result()
                    .unwrap();
            }
            mainloop.run();
        });
        Self {
            quit,
            thread: Some(thread),
            streaming,
        }
    }

    fn is_streaming(&self) -> bool {
        self.streaming.load(Ordering::Relaxed)
    }
}

impl Drop for TestStream {
    fn drop(&mut self) {
        let _ = self.quit.send(());
        let _ = self.thread.take().map(std::thread::JoinHandle::join);
    }
}

/// A camera whose picture is bright on the left and dark on the right, each of a colour.
fn camera(name: &'static str, format: VideoFormat) -> TestStream {
    TestStream::start(
        Direction::Output,
        format,
        move || {
            properties! {
                *pw::keys::MEDIA_CLASS => "Video/Source",
                *pw::keys::MEDIA_ROLE => "Camera",
                *pw::keys::NODE_NAME => name,
                *pw::keys::NODE_DESCRIPTION => name,
            }
        },
        |memory| {
            let len = (WIDTH * HEIGHT * 2) as usize;
            for (i, px) in memory[..len].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *px = if i % (WIDTH as usize / 2) < WIDTH as usize / 4 {
                    [200, 90, 200, 160]
                } else {
                    [50, 170, 50, 100]
                };
            }
            len
        },
    )
}

/// An app that takes the session's first camera, and what it saw.
fn app() -> (TestStream, Arc<AtomicUsize>, Arc<Mutex<Vec<u8>>>) {
    let (count, last) = (Arc::new(AtomicUsize::new(0)), Arc::default());
    let (counted, seen) = (Arc::clone(&count), Arc::<Mutex<Vec<u8>>>::clone(&last));
    let stream = TestStream::start(
        Direction::Input,
        VideoFormat::I420,
        || {
            properties! {
                *pw::keys::MEDIA_TYPE => "Video",
                *pw::keys::MEDIA_CATEGORY => "Capture",
                *pw::keys::MEDIA_ROLE => "Camera",
                "target.object" => "shakkei-camera-0",
                "node.dont-fallback" => "true",
                "node.linger" => "true",
            }
        },
        move |memory| {
            *seen.lock().unwrap() = memory[..(WIDTH * HEIGHT * 3 / 2) as usize].to_vec();
            counted.fetch_add(1, Ordering::Relaxed);
            0
        },
    );
    (stream, count, last)
}

struct Server {
    addr: SocketAddr,
    fingerprint: String,
    tokens: TokenMap,
}

/// The real server, before a compositor without windows.
fn start_server() -> Server {
    let creds = generate_ephemeral_credentials("unused".into(), Duration::from_secs(1)).unwrap();
    let listen = ListenSpec {
        ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        ports: None,
    };
    let endpoint = bind_endpoint(creds.server_config.clone(), listen).unwrap();
    let server = Server {
        addr: endpoint.local_addr().unwrap(),
        fingerprint: creds.cert_sha256_hex.clone(),
        tokens: Arc::clone(&creds.valid_tokens),
    };
    let (cmd_tx, cmd_rx) = channel::channel();
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        while let Ok(command) = cmd_rx.recv() {
            if let CompositorCommand::Snapshot { sync_id, reply } = command {
                let _ = reply.send(Vec::new());
                let _ = event_tx.send(CompositorEvent::SnapshotTaken { sync_id });
            }
        }
    });
    let handle = CompositorHandle {
        socket_name: "wayland-test".into(),
        cmd_tx,
    };
    let desktop = shakkei_desktop::Desktop::default();
    tokio::spawn(run_server(endpoint, creds, handle, event_rx, None, desktop));
    server
}

impl Server {
    /// Connect the real client, without sound. It leaves when the sender is dropped.
    fn connect(&self, token: &str) -> mpsc::UnboundedSender<shakkei_proto::ControlMessage> {
        let grant = TokenGrant {
            expires: Instant::now() + Duration::from_secs(60),
            client_fp: None,
            reconnect: false,
        };
        self.tokens.lock().unwrap().insert(token.into(), grant);
        let (ui_tx, _) = create_ui_channel();
        let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
        tokio::spawn(shakkei_client::quic::run_client(
            self.addr,
            self.fingerprint.clone(),
            token.into(),
            false,
            1.0,
            ui_tx,
            ctrl_rx,
        ));
        ctrl_tx
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_app_of_the_session_sees_the_camera_of_the_client() {
    let dir = std::env::temp_dir().join(format!("shakkei-camera-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("config/shakkei")).unwrap();
    let settings = dir.join("config/shakkei/config.toml");
    std::fs::write(settings, "[client]\ncamera = true\n").unwrap();
    std::env::set_var("XDG_RUNTIME_DIR", &dir);
    std::env::set_var("PIPEWIRE_RUNTIME_DIR", &dir);
    std::env::set_var("XDG_CONFIG_HOME", dir.join("config"));
    std::env::remove_var("DBUS_SESSION_BUS_ADDRESS");
    shakkei_proto::config::load().install();
    let pipewire = PrivatePipeWire::start(&dir);

    // It must not be mistaken for a camera of the client that can be used.
    let grey = camera("a-grey-camera", VideoFormat::GRAY8);
    let source = camera("b-camera", VideoFormat::YUY2);
    let server = start_server();
    let client = server.connect("first");
    let (app, count, last) = app();
    wait("pictures", || count.load(Ordering::Relaxed) >= 10);
    assert!(source.is_streaming());
    assert!(!grey.is_streaming());
    {
        let picture = last.lock().unwrap();
        let (width, height) = (WIDTH as usize, HEIGHT as usize);
        let at = |x: usize, y: usize| {
            let chroma = y / 2 * width / 2 + x / 2;
            [
                picture[y * width + x],
                picture[width * height + chroma],
                picture[width * height * 5 / 4 + chroma],
            ]
        };
        for (x, expected) in [(20, [200, 90, 160]), (width - 20, [50, 170, 100])] {
            for y in [4, height / 2, height - 4] {
                let got = at(x, y);
                assert!(
                    got.iter().zip(expected).all(|(&a, b)| a.abs_diff(b) <= 4),
                    "{got:?} at {x},{y}, not {expected:?}"
                );
            }
        }
    }

    // The client goes, and its camera closes. When it is back, the app sees it again.
    drop(client);
    wait("closed camera", || !source.is_streaming());
    assert!(app.is_streaming());
    let before = count.load(Ordering::Relaxed);
    let client = server.connect("second");
    wait("pictures after coming back", || {
        count.load(Ordering::Relaxed) >= before + 10
    });

    // No app uses it any more.
    drop(app);
    wait("closed camera", || !source.is_streaming());

    drop(client);
    drop(source);
    drop(grey);
    drop(pipewire);
    let _ = std::fs::remove_dir_all(&dir);
}
