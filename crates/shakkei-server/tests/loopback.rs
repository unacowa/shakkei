//! End-to-end tests over loopback QUIC: the real server connection handling and display
//! session, driven by the real client, against a fake compositor that serves one window.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use calloop::channel::{self, Channel};
use shakkei_client::window::{create_ui_channel, ClientUiEvent};
use shakkei_proto::xfer::{FileOffer, OfferSlot};
use shakkei_proto::xfer_fuse::XferMount;
use shakkei_proto::{read_control_message, ClientRole, FrameRect, WindowId, PROTOCOL_MAGIC};
use shakkei_server::compositor::{CompositorCommand, CompositorEvent, CompositorHandle};
use shakkei_server::damage::FrameDamage;
use shakkei_server::gpu::FramePixels;
use shakkei_server::quic::{
    bind_endpoint, generate_ephemeral_credentials, run_server_with_limits, AuthLimits, ListenSpec,
};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

const WINDOW: WindowId = 7;
const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

/// A test pattern: horizontal and vertical gradients over a checkerboard.
fn pattern() -> Vec<u8> {
    let mut px = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let check = if (x / 8 + y / 8) % 2 == 0 { 255 } else { 0 };
            px.extend_from_slice(&[(x * 2) as u8, (y * 3) as u8, check, 255]);
        }
    }
    px
}

fn window_events() -> Vec<CompositorEvent> {
    let rect = FrameRect {
        x: 0,
        y: 0,
        width: WIDTH,
        height: HEIGHT,
    };
    vec![
        CompositorEvent::WindowCreated {
            window_id: WINDOW,
            title: "Loopback".into(),
            app_id: "test.loopback".into(),
            width: WIDTH,
            height: HEIGHT,
            maximized: false,
            fullscreen: false,
            server_side_decoration: false,
        },
        CompositorEvent::FrameCommitted {
            window_id: WINDOW,
            width: WIDTH,
            height: HEIGHT,
            logical_width: WIDTH,
            logical_height: HEIGHT,
            geometry: rect,
            input_bounds: rect,
            opaque: FrameRect::NONE,
            pixels: FramePixels::Cpu(Arc::new(pattern())),
            damage: FrameDamage::Full,
        },
    ]
}

/// Answer the compositor commands a display session sends: snapshots get one window with
/// one frame. Everything else is ignored.
fn run_fake_compositor(
    cmd_rx: Channel<CompositorCommand>,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
) {
    std::thread::spawn(move || {
        let mut event_loop = calloop::EventLoop::<bool>::try_new().unwrap();
        event_loop
            .handle()
            .insert_source(cmd_rx, move |event, _, closed| match event {
                channel::Event::Msg(CompositorCommand::Snapshot { sync_id, reply }) => {
                    let _ = reply.send(window_events());
                    let _ = event_tx.send(CompositorEvent::SnapshotTaken { sync_id });
                }
                channel::Event::Msg(CompositorCommand::Picture { window_id, reply }) => {
                    let picture = window_events().pop().filter(|_| window_id == WINDOW);
                    let _ = reply.send(picture);
                }
                channel::Event::Msg(_) => {}
                channel::Event::Closed => *closed = true,
            })
            .unwrap();
        let mut closed = false;
        while !closed {
            event_loop
                .dispatch(Some(Duration::from_millis(50)), &mut closed)
                .unwrap();
        }
    });
}

struct TestServer {
    addr: SocketAddr,
    fingerprint: String,
    tokens: shakkei_server::quic::TokenMap,
    events: mpsc::UnboundedSender<CompositorEvent>,
}

impl TestServer {
    /// A fresh single-use token, bound to `client_fp` if given.
    fn token(&self, client_fp: Option<&str>) -> String {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let token = format!(
            "test-{}",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        self.tokens.lock().unwrap().insert(
            token.clone(),
            shakkei_server::quic::TokenGrant {
                expires: Instant::now() + Duration::from_secs(60),
                client_fp: client_fp.map(str::to_string),
                reconnect: false,
            },
        );
        token
    }
}

async fn start_server(limits: AuthLimits) -> TestServer {
    start_server_with(limits, None).await
}

async fn start_server_with(limits: AuthLimits, xfer_mount: Option<Arc<XferMount>>) -> TestServer {
    let creds = generate_ephemeral_credentials("unused".into(), Duration::from_secs(1)).unwrap();
    let listen = ListenSpec {
        ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        ports: None,
    };
    let endpoint = bind_endpoint(creds.server_config.clone(), listen).unwrap();
    let addr = endpoint.local_addr().unwrap();
    let (cmd_tx, cmd_rx) = channel::channel();
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    run_fake_compositor(cmd_rx, event_tx.clone());
    let server = TestServer {
        addr,
        fingerprint: creds.cert_sha256_hex.clone(),
        tokens: Arc::clone(&creds.valid_tokens),
        events: event_tx,
    };
    let handle = CompositorHandle {
        socket_name: "wayland-test".into(),
        cmd_tx,
    };
    tokio::spawn(run_server_with_limits(
        endpoint,
        creds,
        handle,
        event_rx,
        xfer_mount,
        shakkei_desktop::Desktop::default(),
        limits,
    ));
    server
}

/// Connect as a client; the session lasts as long as the returned control stream.
async fn auth(
    server: &TestServer,
    token: String,
) -> anyhow::Result<shakkei_client::quic::Connected> {
    shakkei_client::quic::connect_and_auth(
        server.addr,
        server.fingerprint.clone(),
        token,
        false,
        1.0,
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn client_sees_the_window_and_its_frame() {
    let server = start_server(AuthLimits::default()).await;
    let (ui_tx, ui_rx) = create_ui_channel();
    let (events, frames) = ui_rx.into_headless();
    let (_ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
    let client = tokio::spawn(shakkei_client::quic::run_client(
        server.addr,
        server.fingerprint.clone(),
        server.token(None),
        false,
        1.0,
        ui_tx,
        ctrl_rx,
    ));

    let events = tokio::task::spawn_blocking(move || {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut created = false;
        while Instant::now() < deadline {
            match events.recv_timeout(Duration::from_millis(100)) {
                Ok(ClientUiEvent::WindowCreated {
                    window_id,
                    title,
                    width,
                    height,
                    ..
                }) if window_id == WINDOW => {
                    assert_eq!((title.as_str(), width, height), ("Loopback", WIDTH, HEIGHT));
                    created = true;
                }
                Ok(ClientUiEvent::FrameReady { window_id }) if window_id == WINDOW => {
                    assert!(created, "frame arrived before its window");
                    return Some(events);
                }
                _ => {}
            }
        }
        None
    })
    .await
    .unwrap();
    assert!(events.is_some(), "no window and frame within 20s");

    // Lossy first frames settle into a lossless refresh: wait for the exact pixels.
    let expected = pattern();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut last = None;
    while Instant::now() < deadline {
        if let Some((w, h, bgra)) = frames.take(WINDOW) {
            assert_eq!((w, h), (WIDTH, HEIGHT));
            if *bgra == expected {
                client.abort();
                return;
            }
            last = Some(bgra);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!(
        "decoded frame never matched the source pixels (got a frame: {})",
        last.is_some()
    );
}

/// A file on the client's clipboard is read by an app on the server, which the user holds back
/// and lets go on, at no more than the speed the user allows.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_from_the_client_can_be_paused_and_slowed_down() {
    use shakkei_proto::{ControlMessage, StreamLimits};
    const SIZE: usize = 6_000_000;
    const BYTES_PER_SECOND: u64 = 3_000_000;

    let dir = std::env::temp_dir().join(format!("shakkei-loopback-xfer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mountpoint = dir.join("mount");
    let mount = match XferMount::mount(&mountpoint, tokio::runtime::Handle::current()) {
        Ok(mount) => Arc::new(mount),
        Err(err) => {
            eprintln!("skipping: FUSE unavailable: {err:#}");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };
    let content: Vec<u8> = (0..SIZE).map(|i| ((i / 251) ^ i) as u8).collect();
    let local = dir.join("report.bin");
    std::fs::write(&local, &content).unwrap();

    let server = start_server_with(AuthLimits::default(), Some(Arc::clone(&mount))).await;
    let (ui_tx, _ui_rx) = create_ui_channel();
    let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
    let client = tokio::spawn(shakkei_client::quic::run_client(
        server.addr,
        server.fingerprint.clone(),
        server.token(None),
        false,
        1.0,
        ui_tx,
        ctrl_rx,
    ));

    let (offer_id, roots) = shakkei_client::xfer::OWNER
        .offer(OfferSlot::Clipboard, &[local])
        .unwrap();
    let pause = |paused| ControlMessage::PauseTransfer {
        offer_id,
        path: vec!["report.bin".into()],
        paused,
    };
    let limits = StreamLimits {
        transfer_bps: BYTES_PER_SECOND,
        ..StreamLimits::default()
    };
    ctrl_tx.send(ControlMessage::StreamLimits(limits)).unwrap();
    // Before the offer, so that it holds from the moment the file can be seen.
    ctrl_tx.send(pause(true)).unwrap();
    let offer = ControlMessage::ClipboardOffer {
        offer_id,
        mimes: vec!["text/uri-list".into()],
        text: None,
        files: Some(FileOffer { offer_id, roots }),
    };
    ctrl_tx.send(offer).unwrap();

    let remote = {
        let mountpoint = mountpoint.clone();
        tokio::task::spawn_blocking(move || {
            let deadline = Instant::now() + Duration::from_secs(20);
            while Instant::now() < deadline {
                let offers = std::fs::read_dir(&mountpoint).unwrap();
                let mut files = offers.map(|dir| dir.unwrap().path().join("report.bin"));
                if let Some(file) = files.find(|file| file.is_file()) {
                    return Some(file);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            None
        })
        .await
        .unwrap()
        .expect("the file never appeared on the server")
    };

    let reader = tokio::task::spawn_blocking(move || std::fs::read(remote));
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!reader.is_finished(), "a paused file must not be read");
    let resumed = Instant::now();
    ctrl_tx.send(pause(false)).unwrap();
    let read = tokio::time::timeout(Duration::from_secs(30), reader)
        .await
        .expect("a resumed file must be read")
        .unwrap()
        .unwrap();
    assert!(read == content, "the file arrived changed");
    // Two seconds' worth, of which a little may go at once.
    let took = resumed.elapsed();
    assert!(
        took > Duration::from_secs(1),
        "faster than allowed: {took:?}"
    );

    client.abort();
    tokio::task::spawn_blocking(move || mount.unmount())
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn tokens_are_single_use_and_wrong_ones_are_rejected() {
    let server = start_server(AuthLimits::default()).await;
    let token = server.token(None);
    auth(&server, token.clone()).await.expect("valid token");
    let err = auth(&server, token).await.expect_err("reused token");
    assert!(
        format!("{err:#}").contains("invalid or expired session token"),
        "{err:#}"
    );
    let err = auth(&server, "nonsense".into())
        .await
        .expect_err("unknown token");
    assert!(format!("{err:#}").contains("invalid or expired"), "{err:#}");
}

#[tokio::test(flavor = "multi_thread")]
async fn bound_tokens_need_the_clients_certificate() {
    let server = start_server(AuthLimits::default()).await;
    let other_fp = "ab".repeat(32);
    auth(&server, server.token(Some(&other_fp)))
        .await
        .expect_err("token bound to another certificate");
    let ours = &shakkei_client::quic::client_identity().unwrap().fingerprint;
    auth(&server, server.token(Some(ours)))
        .await
        .expect("token bound to this client's certificate");
}

#[tokio::test(flavor = "multi_thread")]
async fn wrong_server_certificate_is_refused() {
    let server = start_server(AuthLimits::default()).await;
    let res = shakkei_client::quic::connect_and_auth(
        server.addr,
        "00".repeat(32),
        server.token(None),
        false,
        1.0,
    )
    .await;
    assert!(
        res.is_err(),
        "connected to a server with another certificate"
    );
}

/// Open a connection that does the QUIC handshake, then stalls before authenticating.
async fn stalled_connection(
    server: &TestServer,
) -> (quinn::Connection, quinn::SendStream, quinn::RecvStream) {
    let conn = shakkei_client::quic::connect_raw(server.addr, server.fingerprint.clone())
        .await
        .unwrap();
    let (mut send, recv) = conn.open_bi().await.unwrap();
    send.write_all(&PROTOCOL_MAGIC).await.unwrap();
    send.write_u32(shakkei_proto::PROTOCOL_VERSION)
        .await
        .unwrap();
    // Announce a frame, then never send it.
    send.write_u32(1000).await.unwrap();
    send.flush().await.unwrap();
    (conn, send, recv)
}

#[tokio::test(flavor = "multi_thread")]
async fn unauthenticated_connections_time_out() {
    let server = start_server(AuthLimits {
        timeout: Duration::from_secs(2),
        max_pending: 32,
        ..AuthLimits::default()
    })
    .await;
    let (conn, _send, _recv) = stalled_connection(&server).await;
    tokio::time::timeout(Duration::from_secs(5), conn.closed())
        .await
        .expect("server kept an unauthenticated connection past its deadline");
}

#[tokio::test(flavor = "multi_thread")]
async fn oversized_auth_frames_are_refused() {
    let server = start_server(AuthLimits::default()).await;
    let conn = shakkei_client::quic::connect_raw(server.addr, server.fingerprint.clone())
        .await
        .unwrap();
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    send.write_all(&PROTOCOL_MAGIC).await.unwrap();
    send.write_u32(shakkei_proto::PROTOCOL_VERSION)
        .await
        .unwrap();
    send.write_u32(1024 * 1024).await.unwrap();
    send.flush().await.unwrap();
    // The server gives up on the stream instead of waiting for a megabyte.
    let res = tokio::time::timeout(Duration::from_secs(5), read_control_message(&mut recv))
        .await
        .expect("server waited for an oversized auth frame");
    assert!(!matches!(res, Ok(Some(_))), "server answered: {res:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_server_evicts_the_oldest_unauthenticated_peer() {
    let server = start_server(AuthLimits {
        timeout: Duration::from_secs(30),
        max_pending: 2,
        ..AuthLimits::default()
    })
    .await;
    // Authenticated sessions are never evicted.
    let session = auth(&server, server.token(None)).await.unwrap();
    let oldest = stalled_connection(&server).await;
    let newer = stalled_connection(&server).await;
    // The server is full; an honest client still gets in, and the oldest stalled peer
    // makes room for it.
    let _client = auth(&server, server.token(None))
        .await
        .expect("a full server refused an honest client");
    tokio::time::timeout(Duration::from_secs(5), oldest.0.closed())
        .await
        .expect("the oldest unauthenticated peer was not evicted");
    assert!(newer.0.close_reason().is_none(), "a newer peer was evicted");
    // The honest client took the session over, which is not an eviction.
    let superseded = shakkei_proto::CLOSE_CODE_SUPERSEDED.into();
    assert!(
        match session.0.close_reason() {
            None => true,
            Some(quinn::ConnectionError::ApplicationClosed(close)) =>
                close.error_code == superseded,
            Some(_) => false,
        },
        "an authenticated session was evicted: {:?}",
        session.0.close_reason()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn version_mismatch_is_explained() {
    let server = start_server(AuthLimits::default()).await;
    let conn = shakkei_client::quic::connect_raw(server.addr, server.fingerprint.clone())
        .await
        .unwrap();
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    send.write_all(&PROTOCOL_MAGIC).await.unwrap();
    send.write_u32(shakkei_proto::PROTOCOL_VERSION + 1)
        .await
        .unwrap();
    send.flush().await.unwrap();
    let _ = read_control_message(&mut recv).await;
    let reason = match conn.closed().await {
        quinn::ConnectionError::ApplicationClosed(close) => {
            String::from_utf8_lossy(&close.reason).into_owned()
        }
        other => panic!("unexpected close: {other}"),
    };
    assert!(reason.contains("unsupported protocol version"), "{reason}");
}

/// Accepts any server certificate: only for the hand-built client below.
#[derive(Debug)]
struct AnyServerCert;

impl rustls::client::danger::ServerCertVerifier for AnyServerCert {
    fn verify_server_cert(
        &self,
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &[rustls::pki_types::CertificateDer<'_>],
        _: &rustls::pki_types::ServerName<'_>,
        _: &[u8],
        _: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _: &[u8],
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// A connection that gives the server no flow-control credit on its streams, so nothing
/// the server sends can be written, while keep-alives hold the connection open.
async fn connect_without_receive_window(server: &TestServer) -> quinn::Connection {
    connect_from(server, Ipv4Addr::LOCALHOST, |transport| {
        transport.stream_receive_window(0u32.into());
    })
    .await
}

/// A connection from `source` (any 127/8 address works on Linux), with its transport
/// adjusted by `configure`.
async fn connect_from(
    server: &TestServer,
    source: Ipv4Addr,
    configure: impl FnOnce(&mut quinn::TransportConfig),
) -> quinn::Connection {
    let mut tls = rustls::ClientConfig::builder()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyServerCert))
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"shakkei/1".to_vec()];
    let crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls).unwrap();
    let mut config = quinn::ClientConfig::new(Arc::new(crypto));
    let mut transport = quinn::TransportConfig::default();
    transport.keep_alive_interval(Some(Duration::from_millis(200)));
    configure(&mut transport);
    config.transport_config(Arc::new(transport));
    let mut endpoint = quinn::Endpoint::client((source, 0).into()).unwrap();
    endpoint.set_default_client_config(config);
    endpoint
        .connect(server.addr, "shakkei.local")
        .unwrap()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn rejected_peers_that_never_read_the_rejection_time_out() {
    let server = start_server(AuthLimits {
        timeout: Duration::from_secs(2),
        max_pending: 1,
        ..AuthLimits::default()
    })
    .await;
    let conn = connect_without_receive_window(&server).await;
    let (mut send, _recv) = conn.open_bi().await.unwrap();
    send.write_all(&PROTOCOL_MAGIC).await.unwrap();
    send.write_u32(shakkei_proto::PROTOCOL_VERSION)
        .await
        .unwrap();
    shakkei_proto::write_control_message(
        &mut send,
        &shakkei_proto::ControlMessage::AuthRequest {
            token: "wrong".into(),
            role: ClientRole::Display,
            supported_codecs: Vec::new(),
            enable_audio_bridge: false,
            initial_scale: 1.0,
        },
    )
    .await
    .unwrap();
    send.flush().await.unwrap();
    // The server cannot deliver its rejection; it must still give up the peer's slot.
    tokio::time::timeout(Duration::from_secs(5), conn.closed())
        .await
        .expect("server held a rejected peer past its deadline");
    auth(&server, server.token(None))
        .await
        .expect("the server stopped serving clients after the stalled rejection");
}

#[tokio::test(flavor = "multi_thread")]
async fn one_source_cannot_take_every_unauthenticated_slot() {
    let server = start_server(AuthLimits {
        timeout: Duration::from_secs(30),
        max_pending: 32,
        max_pending_per_source: 2,
    })
    .await;
    let _a = stalled_connection(&server).await;
    let _b = stalled_connection(&server).await;
    let third = shakkei_client::quic::connect_raw(server.addr, server.fingerprint.clone()).await;
    assert!(
        third.is_err(),
        "a third connection from one source was accepted"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn connections_get_more_streams_only_once_authenticated() {
    let server = start_server(AuthLimits::default()).await;
    let (conn, _send, _recv) = stalled_connection(&server).await;
    // Before authenticating, the control stream is the only stream the server allows.
    let no_stream = Duration::from_millis(500);
    assert!(
        tokio::time::timeout(no_stream, conn.open_uni())
            .await
            .is_err(),
        "unauthenticated peer opened a unidirectional stream"
    );
    assert!(
        tokio::time::timeout(no_stream, conn.open_bi())
            .await
            .is_err(),
        "unauthenticated peer opened a second bidirectional stream"
    );

    let (conn, _send, _recv, _codec) = auth(&server, server.token(None)).await.unwrap();
    let streams = async {
        let mut bi = Vec::new();
        for _ in 0..4 {
            bi.push(conn.open_bi().await.unwrap());
        }
        let mut uni = conn.open_uni().await.unwrap();
        uni.write_all(&[0; 256 * 1024]).await.unwrap();
        bi
    };
    tokio::time::timeout(Duration::from_secs(5), streams)
        .await
        .expect("authenticated peer was kept to the pre-auth limits");
}

/// A connection from `source` that announces an auth frame and never sends it.
async fn stalled_connection_from(
    server: &TestServer,
    source: Ipv4Addr,
) -> (quinn::Connection, quinn::SendStream) {
    let conn = connect_from(server, source, |_| {}).await;
    let (mut send, _recv) = conn.open_bi().await.unwrap();
    send.write_all(&PROTOCOL_MAGIC).await.unwrap();
    send.write_u32(shakkei_proto::PROTOCOL_VERSION)
        .await
        .unwrap();
    send.write_u32(1000).await.unwrap();
    send.flush().await.unwrap();
    (conn, send)
}

#[tokio::test(flavor = "multi_thread")]
async fn eviction_takes_from_the_busiest_source() {
    let server = start_server(AuthLimits {
        timeout: Duration::from_secs(30),
        max_pending: 3,
        ..AuthLimits::default()
    })
    .await;
    let other = Ipv4Addr::new(127, 0, 0, 2);
    let quiet = stalled_connection_from(&server, other).await;
    let busy_oldest = stalled_connection_from(&server, Ipv4Addr::LOCALHOST).await;
    let busy_newer = stalled_connection_from(&server, Ipv4Addr::LOCALHOST).await;
    // Full: one more from the busy source pushes out that source's oldest, although the
    // quiet source's peer is older still.
    let _newest = stalled_connection_from(&server, Ipv4Addr::LOCALHOST).await;
    tokio::time::timeout(Duration::from_secs(5), busy_oldest.0.closed())
        .await
        .expect("the busy source's oldest peer was not evicted");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        quiet.0.close_reason().is_none(),
        "the quiet source's peer was evicted"
    );
    assert!(
        busy_newer.0.close_reason().is_none(),
        "a newer peer was evicted"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn sources_holding_equally_many_are_evicted_oldest_first() {
    let server = start_server(AuthLimits {
        timeout: Duration::from_secs(30),
        max_pending: 3,
        ..AuthLimits::default()
    })
    .await;
    let source = |n| Ipv4Addr::new(127, 0, 0, n);
    let oldest = stalled_connection_from(&server, source(1)).await;
    let mut others = Vec::new();
    for n in 2..=3 {
        others.push(stalled_connection_from(&server, source(n)).await);
    }
    let _newest = stalled_connection_from(&server, source(4)).await;
    tokio::time::timeout(Duration::from_secs(5), oldest.0.closed())
        .await
        .expect("the oldest peer was not evicted");
    tokio::time::sleep(Duration::from_millis(200)).await;
    for (conn, _) in &others {
        assert!(conn.close_reason().is_none(), "a newer peer was evicted");
    }
}

/// Read the frames of one video stream into `decoder` until they show `expected`.
async fn read_until_shown(
    video: &mut quinn::RecvStream,
    decoder: &mut shakkei_client::media::WindowVideoDecoder,
    expected: &[u8],
) -> bool {
    use shakkei_proto::read_video_frame_timed;
    let mut first = true;
    let wait = Duration::from_secs(10);
    while let Ok(Ok(Some((header, payload, _)))) =
        tokio::time::timeout(wait, read_video_frame_timed(video)).await
    {
        assert!(header.is_keyframe || !first, "a stream began in the middle");
        first = false;
        let frame = decoder
            .decode(header.width, header.height, header.is_keyframe, &payload)
            .unwrap();
        if *frame.bgra == expected {
            return true;
        }
    }
    false
}

/// The server's half of recovering from a frame that the client cannot decode: it starts the
/// window over on a new stream, although the app shows nothing new.
#[tokio::test(flavor = "multi_thread")]
async fn the_server_sends_a_window_again_on_request() {
    use shakkei_client::media::WindowVideoDecoder;
    use shakkei_proto::{read_stream_header, write_control_message, ControlMessage, StreamHeader};

    let server = start_server(AuthLimits::default()).await;
    let (conn, mut send, _recv, codec) = shakkei_client::quic::connect_and_auth(
        server.addr,
        server.fingerprint.clone(),
        server.token(None),
        false,
        1.0,
    )
    .await
    .unwrap();
    let expected = pattern();
    for round in 0..3 {
        let mut video = tokio::time::timeout(Duration::from_secs(10), conn.accept_uni())
            .await
            .unwrap_or_else(|_| panic!("no video stream in round {round}"))
            .unwrap();
        assert!(matches!(
            read_stream_header(&mut video).await.unwrap(),
            StreamHeader::Video { window_id, .. } if window_id == WINDOW
        ));
        let mut decoder = WindowVideoDecoder::new(codec);
        assert!(
            read_until_shown(&mut video, &mut decoder, &expected).await,
            "the window was not shown in round {round}"
        );
        // Unknown windows are ignored.
        for window_id in [WINDOW + 1, WINDOW] {
            write_control_message(&mut send, &ControlMessage::ResendWindow { window_id })
                .await
                .unwrap();
        }
    }
}

/// A popup's picture has a stream of its own, as a window's: what comes after the popup on the
/// control stream does not wait for it.
#[tokio::test(flavor = "multi_thread")]
async fn a_popup_is_shown_on_a_stream_of_its_own() {
    use shakkei_client::media::WindowVideoDecoder;
    use shakkei_proto::{read_stream_header, ControlMessage, StreamHeader};

    const POPUP: WindowId = 8;
    const ORPHAN: WindowId = 9;
    let server = start_server(AuthLimits::default()).await;
    let (conn, _send, mut recv, codec) = auth(&server, server.token(None)).await.unwrap();
    let wait = Duration::from_secs(10);
    let mut window = tokio::time::timeout(wait, conn.accept_uni())
        .await
        .unwrap()
        .unwrap();
    read_stream_header(&mut window).await.unwrap();

    // The first is on a window that nobody was told of.
    for (window_id, parent_id) in [(ORPHAN, 77), (POPUP, WINDOW)] {
        let created = CompositorEvent::PopupCreated {
            window_id,
            parent_id,
            x: 1,
            y: 2,
            width: WIDTH,
            height: HEIGHT,
        };
        server.events.send(created).unwrap();
        let mut picture = window_events().pop().unwrap();
        if let CompositorEvent::FrameCommitted { window_id: id, .. } = &mut picture {
            *id = window_id;
        }
        server.events.send(picture).unwrap();
    }
    let after = CompositorEvent::SetMinimized { window_id: WINDOW };
    server.events.send(after).unwrap();

    let told = async {
        let mut popups = Vec::new();
        loop {
            match read_control_message(&mut recv).await.unwrap().unwrap() {
                ControlMessage::PopupCreated { window_id, .. } => popups.push(window_id),
                ControlMessage::SetMinimized { .. } => break popups,
                _ => {}
            }
        }
    };
    let popups = tokio::time::timeout(wait, told).await.unwrap();
    assert_eq!(popups, [POPUP]);
    let mut video = tokio::time::timeout(wait, conn.accept_uni())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        read_stream_header(&mut video).await.unwrap(),
        StreamHeader::Video { window_id, .. } if window_id == POPUP
    ));
    let mut decoder = WindowVideoDecoder::new(codec);
    assert!(read_until_shown(&mut video, &mut decoder, &pattern()).await);
}

/// A server that speaks just enough of the protocol to show one window to one client.
struct FakeServer {
    addr: SocketAddr,
    fingerprint: String,
    endpoint: quinn::Endpoint,
}

impl FakeServer {
    fn new() -> Self {
        let creds =
            generate_ephemeral_credentials("unused".into(), Duration::from_secs(1)).unwrap();
        let listen = ListenSpec {
            ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            ports: None,
        };
        let endpoint = bind_endpoint(creds.server_config.clone(), listen).unwrap();
        Self {
            addr: endpoint.local_addr().unwrap(),
            fingerprint: creds.cert_sha256_hex.clone(),
            endpoint,
        }
    }

    async fn accept(&self) -> (quinn::Connection, quinn::SendStream, quinn::RecvStream) {
        use shakkei_proto::{read_protocol_preamble, write_control_message, ControlMessage};
        let conn = self.endpoint.accept().await.unwrap().await.unwrap();
        let (mut send, mut recv) = conn.accept_bi().await.unwrap();
        read_protocol_preamble(&mut recv).await.unwrap();
        read_control_message(&mut recv).await.unwrap().unwrap();
        let accepted = ControlMessage::AuthResponse {
            accepted: true,
            reason: None,
            selected_codec: shakkei_proto::VideoCodec::SmartTile,
        };
        write_control_message(&mut send, &accepted).await.unwrap();
        (conn, send, recv)
    }
}

fn resend_requested(message: &shakkei_proto::ControlMessage) -> bool {
    use shakkei_proto::ControlMessage;
    matches!(message, ControlMessage::ResendWindow { window_id } if *window_id == WINDOW)
}

/// Whether the client asks for the window again within `wait`.
async fn asks_again(recv: &mut quinn::RecvStream, wait: Duration) -> bool {
    tokio::time::timeout(wait, async {
        while let Ok(Some(message)) = read_control_message(recv).await {
            if resend_requested(&message) {
                return true;
            }
        }
        false
    })
    .await
    .unwrap_or(false)
}

fn popup_or_window_frame(payload: &[u8], is_keyframe: bool) -> shakkei_proto::VideoFrameHeader {
    let rect = FrameRect {
        x: 0,
        y: 0,
        width: WIDTH,
        height: HEIGHT,
    };
    shakkei_proto::VideoFrameHeader {
        pts_ns: 1,
        width: WIDTH,
        height: HEIGHT,
        logical_width: WIDTH,
        logical_height: HEIGHT,
        geometry: rect,
        input_bounds: rect,
        opaque: FrameRect::NONE,
        is_keyframe,
        stats: Default::default(),
        payload_len: payload.len() as u32,
    }
}

async fn open_video(conn: &quinn::Connection) -> quinn::SendStream {
    let mut video = conn.open_uni().await.unwrap();
    let header = shakkei_proto::StreamHeader::Video {
        window_id: WINDOW,
        codec: shakkei_proto::VideoCodec::SmartTile,
    };
    shakkei_proto::write_stream_header(&mut video, &header)
        .await
        .unwrap();
    video
}

/// The client's half: it asks for the window again after a frame it cannot decode, shows what
/// then comes, and gives up asking when that never helps.
#[tokio::test(flavor = "multi_thread")]
async fn the_client_asks_again_for_a_window_it_cannot_decode() {
    use shakkei_codec::smart_tile::SmartTileEncoder;
    use shakkei_proto::ControlMessage;
    use shakkei_proto::{write_control_message, write_video_frame};

    let server = FakeServer::new();
    let (ui_tx, ui_rx) = create_ui_channel();
    let (_events, frames) = ui_rx.into_headless();
    let (_ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
    let client = tokio::spawn(shakkei_client::quic::run_client(
        server.addr,
        server.fingerprint.clone(),
        "unused".into(),
        false,
        1.0,
        ui_tx,
        ctrl_rx,
    ));
    let (conn, mut send, mut recv) = server.accept().await;
    let created = ControlMessage::WindowCreated {
        window_id: WINDOW,
        title: "Loopback".into(),
        app_id: "test.loopback".into(),
        width: WIDTH,
        height: HEIGHT,
        maximized: false,
        fullscreen: false,
        server_side_decoration: false,
    };
    write_control_message(&mut send, &created).await.unwrap();

    let before = vec![90u8; (WIDTH * HEIGHT * 4) as usize];
    let after = pattern();
    let shows = |expected: Vec<u8>| {
        let frames = &frames;
        async move {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if frames.take(WINDOW).is_some_and(|f| *f.2 == expected) {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            false
        }
    };
    let garbage = [0x55u8; 40];

    let mut video = open_video(&conn).await;
    let keyframe = SmartTileEncoder::new().encode(WIDTH, HEIGHT, &before, 95);
    let header = popup_or_window_frame(&keyframe.payload, true);
    write_video_frame(&mut video, &header, keyframe.payload.clone(), None)
        .await
        .unwrap();
    assert!(shows(before).await, "the first frame was not shown");
    write_video_frame(
        &mut video,
        &popup_or_window_frame(&garbage, false),
        garbage.to_vec(),
        None,
    )
    .await
    .unwrap();
    assert!(
        asks_again(&mut recv, Duration::from_secs(5)).await,
        "the client did not ask for the window again"
    );
    let mut video = open_video(&conn).await;
    let keyframe = SmartTileEncoder::new().encode(WIDTH, HEIGHT, &after, 95);
    let header = popup_or_window_frame(&keyframe.payload, true);
    write_video_frame(&mut video, &header, keyframe.payload.clone(), None)
        .await
        .unwrap();
    assert!(shows(after.clone()).await, "the window did not recover");

    // From here on nothing can be decoded.
    let mut requests = 1;
    loop {
        // While the client still reads the stream; it stops when it asks.
        let bad = popup_or_window_frame(&garbage, true);
        let _ = write_video_frame(&mut video, &bad, garbage.to_vec(), None).await;
        if !asks_again(&mut recv, Duration::from_secs(1)).await {
            break;
        }
        requests += 1;
        assert!(requests < 20, "the client never stops asking");
        video = open_video(&conn).await;
    }
    assert_eq!(requests, 5);

    // A frame that can be decoded is shown nevertheless.
    write_video_frame(&mut video, &header, keyframe.payload.clone(), None)
        .await
        .unwrap();
    assert!(shows(after).await, "the client gave up on the window");
    client.abort();
}
