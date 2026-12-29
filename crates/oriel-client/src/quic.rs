//! QUIC client transport with SHA-256 certificate fingerprint pinning.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use anyhow::{bail, Context, Result};
use oriel_proto::{
    read_audio_packet, read_control_message, read_stream_header, write_audio_packet,
    write_control_message, write_protocol_preamble, write_stream_header, AudioPacketHeader,
    ClientRole, ControlMessage, StreamHeader, VideoCodec, WindowId, AUTH_REASON_TAKEN,
    CLOSE_CODE_PROTOCOL_MISMATCH, CLOSE_CODE_SUPERSEDED,
};
use quinn::{ClientConfig, ConnectionError, Endpoint, TransportConfig, VarInt};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, Error as RustlsError, SignatureScheme};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::audio::{start_mic_capture, AudioPlaybackSink};
use crate::link::{KEEP_ALIVE, LOST_AFTER};
use crate::video::{self, FrameShape, Viewer};
use crate::window::{ActiveCursor, ClientUiEvent, CursorImage, UiSender};

/// This client process's TLS identity: a self-signed certificate made at startup whose
/// private key never leaves memory. Its fingerprint goes to `oriel-server attach
/// --client-fp`, which binds the minted token to it, so a token that leaks (through a
/// process list, a log, a shoulder) is useless without this process's key.
pub struct ClientIdentity {
    cert: CertificateDer<'static>,
    key: PrivatePkcs8KeyDer<'static>,
    /// SHA-256 hex fingerprint of `cert`.
    pub fingerprint: String,
}

/// The process-wide client identity, generated on first use.
pub fn client_identity() -> Result<&'static ClientIdentity> {
    static IDENTITY: OnceLock<ClientIdentity> = OnceLock::new();
    if let Some(identity) = IDENTITY.get() {
        return Ok(identity);
    }
    let cert = rcgen::generate_simple_self_signed(vec!["oriel-client.local".to_string()])
        .context("failed to generate the client TLS certificate")?;
    let cert_der = CertificateDer::from(cert.cert);
    let fingerprint = Sha256::digest(cert_der.as_ref())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let identity = ClientIdentity {
        key: PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()),
        cert: cert_der,
        fingerprint,
    };
    // Another thread may have won the race; either identity is fine, but use the stored one.
    Ok(IDENTITY.get_or_init(|| identity))
}

#[derive(Debug)]
struct PinnedCertVerifier {
    expected_sha256_hex: String,
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl PinnedCertVerifier {
    fn new(expected_sha256_hex: String) -> Self {
        Self {
            expected_sha256_hex: expected_sha256_hex.to_ascii_lowercase(),
            supported: rustls::crypto::ring::default_provider().signature_verification_algorithms,
        }
    }
}

impl ServerCertVerifier for PinnedCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        let mut hasher = Sha256::new();
        hasher.update(end_entity.as_ref());
        let actual: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();

        if actual != self.expected_sha256_hex {
            return Err(RustlsError::General(format!(
                "server certificate fingerprint mismatch: expected {}, got {actual}",
                self.expected_sha256_hex
            )));
        }

        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.supported.supported_schemes()
    }
}

/// The server ended the session because another display client took it over. Reconnecting
/// automatically would take it back, so callers should stop instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionTakenOver;

impl std::fmt::Display for SessionTakenOver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("session opened by another client")
    }
}

impl std::error::Error for SessionTakenOver {}

/// The server speaks another protocol version, so there is no use in trying again.
#[derive(Debug, Clone, Copy)]
pub struct OtherVersion;

impl std::fmt::Display for OtherVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the server speaks another protocol version")
    }
}

/// Whether the server closed `conn` because another display client took over.
fn closed_as_superseded(conn: &quinn::Connection) -> bool {
    matches!(
        conn.close_reason(),
        Some(ConnectionError::ApplicationClosed(close))
            if close.error_code == VarInt::from_u32(CLOSE_CODE_SUPERSEDED)
    )
}

/// An authenticated connection, its control stream, and the codec the server chose.
pub type Connected = (
    quinn::Connection,
    quinn::SendStream,
    quinn::RecvStream,
    VideoCodec,
);

/// Establish a QUIC connection to `server_addr`, presenting this process's client
/// certificate and accepting only a server certificate with SHA-256 `fingerprint_sha256`.
/// Nothing is sent yet; [`connect_and_auth`] also authenticates.
pub async fn connect_raw(
    server_addr: SocketAddr,
    fingerprint_sha256: String,
) -> Result<quinn::Connection> {
    let verifier = Arc::new(PinnedCertVerifier::new(fingerprint_sha256));
    let identity = client_identity()?;
    let mut rustls_config = rustls::ClientConfig::builder()
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_client_auth_cert(
            vec![identity.cert.clone()],
            PrivateKeyDer::Pkcs8(identity.key.clone_key()),
        )
        .context("failed to set the client TLS certificate")?;
    rustls_config.alpn_protocols = vec![b"oriel/1".to_vec()];

    let quic_crypto = quinn::crypto::rustls::QuicClientConfig::try_from(rustls_config)
        .context("failed to create QUIC client crypto config")?;
    let mut client_config = ClientConfig::new(Arc::new(quic_crypto));
    let mut transport = TransportConfig::default();
    transport.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
    transport.receive_window(VarInt::from_u32(16 * 1024 * 1024));
    transport.stream_receive_window(VarInt::from_u32(8 * 1024 * 1024));
    transport.send_window(4 * 1024 * 1024);
    transport.datagram_receive_buffer_size(Some(256 * 1024));
    transport.datagram_send_buffer_size(64 * 1024);
    transport.keep_alive_interval(Some(KEEP_ALIVE));
    if let Ok(idle) = LOST_AFTER.try_into() {
        transport.max_idle_timeout(Some(idle));
    }
    client_config.transport_config(Arc::new(transport));

    let socket = oriel_proto::bind_quic_udp_socket("0.0.0.0:0".parse()?)?;
    let mut endpoint = Endpoint::new(
        quinn::EndpointConfig::default(),
        None,
        socket,
        Arc::new(quinn::TokioRuntime),
    )?;
    endpoint.set_default_client_config(client_config);

    let conn = endpoint
        .connect(server_addr, "oriel.local")?
        .await
        .with_context(|| format!("failed to connect to {server_addr}"))?;
    info!(%server_addr, "QUIC connection established");
    Ok(conn)
}

/// Establish a pinned QUIC connection and perform the `AuthRequest`/`AuthResponse` handshake.
/// It takes over the server's session from any other client.
pub async fn connect_and_auth(
    server_addr: SocketAddr,
    fingerprint_sha256: String,
    token: String,
    enable_audio_bridge: bool,
    initial_scale: f64,
    start_detached: bool,
) -> Result<Connected> {
    let conn = connect_raw(server_addr, fingerprint_sha256).await?;

    let (mut send, mut recv) = conn
        .open_bi()
        .await
        .context("failed to open control stream")?;
    let _ = send.set_priority(50);

    write_protocol_preamble(&mut send).await?;
    write_control_message(
        &mut send,
        &ControlMessage::AuthRequest {
            token,
            role: ClientRole::Display,
            supported_codecs: vec![VideoCodec::SmartTile, VideoCodec::Lz4Delta],
            enable_audio_bridge,
            initial_scale,
            start_detached,
        },
    )
    .await?;

    let response = match read_control_message(&mut recv).await {
        Ok(response) => response,
        Err(err) => return Err(auth_read_error(&conn, err)),
    };
    let selected_codec = match response {
        Some(ControlMessage::AuthResponse {
            accepted: true,
            selected_codec,
            ..
        }) => {
            info!(?selected_codec, "authenticated with server");
            selected_codec
        }
        Some(ControlMessage::AuthResponse {
            accepted: false,
            reason,
            ..
        }) if reason.as_deref() == Some(AUTH_REASON_TAKEN) => return Err(SessionTakenOver.into()),
        Some(ControlMessage::AuthResponse {
            accepted: false,
            reason,
            ..
        }) => {
            bail!(
                "server rejected authentication: {}",
                reason.unwrap_or_else(|| "unknown reason".into())
            );
        }
        other => bail!("unexpected auth response: {other:?}"),
    };

    Ok((conn, send, recv, selected_codec))
}

/// Explain why reading the server's `AuthResponse` failed, using the QUIC close reason
/// when the server closed the connection.
fn auth_read_error(conn: &quinn::Connection, err: anyhow::Error) -> anyhow::Error {
    match conn.close_reason() {
        Some(ConnectionError::ApplicationClosed(close))
            if close.error_code == VarInt::from_u32(CLOSE_CODE_PROTOCOL_MISMATCH) =>
        {
            anyhow::anyhow!(
                "server rejected the connection: {}. If the server is still running an \
                 older or newer install, run `oriel-server attach --replace` there to \
                 restart it with the installed version (this closes its apps)",
                String::from_utf8_lossy(&close.reason)
            )
            .context(OtherVersion)
        }
        // Servers older than protocol version 9 do not understand the preamble and drop
        // the connection without a reason.
        Some(ConnectionError::ApplicationClosed(close)) if close.reason.is_empty() => err.context(
            "server closed the connection during authentication; \
             it may be running an older, incompatible version",
        ),
        _ => err.context("failed to read authentication response"),
    }
}

/// Apply clipboard and drag offers from the server in order: a file offer takes a moment to
/// set up (the first one mounts the transfer filesystem), and text copied after it must not
/// be overtaken. Returns where to send the offers.
fn spawn_clipboard_applier(
    conn: quinn::Connection,
    ui_tx: UiSender,
) -> (
    mpsc::UnboundedSender<ControlMessage>,
    tokio::task::JoinHandle<()>,
) {
    let (clipboard_tx, mut clipboard_rx) = mpsc::unbounded_channel::<ControlMessage>();
    let task = tokio::spawn(async move {
        while let Some(msg) = clipboard_rx.recv().await {
            match msg {
                ControlMessage::ClipboardOffer {
                    offer_id,
                    mimes,
                    text,
                    files,
                } => {
                    let files =
                        receive_files(&conn, oriel_proto::xfer::OfferSlot::Clipboard, files).await;
                    if files.is_none() && text.is_none() && mimes.is_empty() {
                        continue;
                    }
                    let clip = oriel_proto::selection::ReceivedClipboard {
                        offer_id,
                        mimes,
                        text,
                        files,
                    };
                    let fetch = crate::xfer::SelectionFetcher {
                        conn: conn.clone(),
                        rt: tokio::runtime::Handle::current(),
                    };
                    let _ = ui_tx.send(ClientUiEvent::ClipboardOffer { clip, fetch });
                }
                ControlMessage::RemoteDragStart {
                    window_id,
                    offer_id,
                    mimes,
                    files,
                } => {
                    let files =
                        receive_files(&conn, oriel_proto::xfer::OfferSlot::Drag, files).await;
                    if files.is_none() && mimes.is_empty() {
                        continue;
                    }
                    let clip = oriel_proto::selection::ReceivedClipboard {
                        offer_id,
                        mimes,
                        text: None,
                        files,
                    };
                    let fetch = crate::xfer::SelectionFetcher {
                        conn: conn.clone(),
                        rt: tokio::runtime::Handle::current(),
                    };
                    let _ = ui_tx.send(ClientUiEvent::RemoteDragStart {
                        window_id,
                        clip,
                        fetch,
                    });
                }
                _ => {}
            }
        }
    });
    (clipboard_tx, task)
}

/// Present the files of a server offer through the transfer mount; `None` when there are
/// none or none could be presented.
async fn receive_files(
    conn: &quinn::Connection,
    slot: oriel_proto::xfer::OfferSlot,
    files: Option<oriel_proto::xfer::FileOffer>,
) -> Option<Vec<PathBuf>> {
    let f = files?;
    let conn = conn.clone();
    let paths = tokio::task::spawn_blocking(move || {
        crate::xfer::receive_offer(conn, slot, f.offer_id, f.roots)
    })
    .await
    .unwrap_or_default();
    (!paths.is_empty()).then_some(paths)
}

type AudioSinkMap = Arc<std::sync::Mutex<std::collections::HashMap<u32, Arc<AudioPlaybackSink>>>>;

/// Receive unreliable QUIC audio playback datagrams and dispatch each to its per-app sink
/// without head-of-line blocking behind retransmitted video packets.
fn spawn_audio_datagram_reader(
    conn: quinn::Connection,
    sinks: AudioSinkMap,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok(bytes) = conn.read_datagram().await {
            let Some(dgram) = oriel_proto::decode_audio_datagram(&bytes) else {
                continue;
            };
            let sink = sinks.lock().unwrap().get(&dgram.stream_id).cloned();
            if let Some(sink) = sink {
                if let Err(err) =
                    sink.push_audio_datagram(dgram.seq, dgram.cur, dgram.prev, dgram.prev2)
                {
                    warn!(stream_id = dgram.stream_id, error = %err, "audio datagram playback error");
                }
            }
        }
    })
}

/// Accept the server's unidirectional streams (window video, audio playback) and serve
/// each in a task of its own until the connection closes.
fn spawn_uni_stream_acceptor(
    conn: quinn::Connection,
    viewer: Viewer,
    audio_sinks: AudioSinkMap,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut streams = tokio::task::JoinSet::new();
        while let Ok(recv_uni) = conn.accept_uni().await {
            while streams.try_join_next().is_some() {}
            streams.spawn(serve_uni_stream(
                recv_uni,
                conn.clone(),
                viewer.clone(),
                Arc::clone(&audio_sinks),
            ));
        }
    })
}

/// Play an audio stream until it ends.
async fn play_stream(mut stream: quinn::RecvStream) {
    let sink = match AudioPlaybackSink::new() {
        Ok(sink) => sink,
        Err(err) => {
            warn!(error = %err, "client audio playback unavailable");
            return;
        }
    };
    while let Ok(Some((hdr, payload))) = read_audio_packet(&mut stream).await {
        if let Err(err) = sink.push_audio(hdr.pts_ns, &payload) {
            warn!(error = %err, "audio playback push error");
            break;
        }
    }
}

/// Play the audio stream of one app until it ends. Its datagrams find it in `audio_sinks`.
async fn play_app_stream(
    mut stream: quinn::RecvStream,
    stream_id: u32,
    [app_name, media_name, icon_name, media_role]: [&str; 4],
    audio_sinks: &AudioSinkMap,
) {
    let sink = match AudioPlaybackSink::new_for_app(app_name, media_name, icon_name, media_role) {
        Ok(sink) => Arc::new(sink),
        Err(err) => {
            warn!(stream_id, %app_name, error = %err, "client per-app audio playback unavailable");
            return;
        }
    };
    info!(stream_id, %app_name, %media_name, "opened per-app host audio stream");
    audio_sinks
        .lock()
        .unwrap()
        .insert(stream_id, Arc::clone(&sink));
    while let Ok(Some((hdr, payload))) = read_audio_packet(&mut stream).await {
        if let Err(err) = sink.push_audio(hdr.pts_ns, &payload) {
            warn!(stream_id, error = %err, "audio playback push error");
            break;
        }
    }
    audio_sinks.lock().unwrap().remove(&stream_id);
}

/// Serve one unidirectional stream from the server by its [`StreamHeader`]: decode and show a
/// window's video, or play an audio stream.
async fn serve_uni_stream(
    mut recv_uni: quinn::RecvStream,
    conn: quinn::Connection,
    viewer: Viewer,
    audio_sinks: AudioSinkMap,
) {
    match read_stream_header(&mut recv_uni).await {
        Ok(StreamHeader::Video { window_id, codec }) => {
            video::show_window_stream(recv_uni, window_id, codec, conn, viewer).await;
        }
        Ok(StreamHeader::AudioPlayback) => play_stream(recv_uni).await,
        Ok(StreamHeader::AudioPlaybackApp {
            stream_id,
            app_name,
            media_name,
            icon_name,
            media_role,
        }) => {
            let app = [&app_name, &media_name, &icon_name, &media_role].map(String::as_str);
            play_app_stream(recv_uni, stream_id, app, &audio_sinks).await;
        }
        Ok(other) => {
            info!(?other, "received unexpected uni stream");
        }
        Err(err) => warn!(error = %err, "failed to read StreamHeader"),
    }
}

/// Connect to the Oriel server, verify its TLS fingerprint, and run the session loops.
pub async fn run_client(
    server_addr: SocketAddr,
    fingerprint_sha256: String,
    token: String,
    enable_audio_bridge: bool,
    initial_scale: f64,
    start_detached: bool,
    ui_tx: UiSender,
    ctrl_rx: mpsc::UnboundedReceiver<ControlMessage>,
    detached_tx: Option<mpsc::UnboundedSender<(WindowId, bool)>>,
) -> Result<()> {
    let connected = connect_and_auth(
        server_addr,
        fingerprint_sha256,
        token,
        enable_audio_bridge,
        initial_scale,
        start_detached,
    )
    .await?;
    let end = run_session(
        connected,
        enable_audio_bridge,
        ui_tx.clone(),
        ctrl_rx,
        detached_tx,
    )
    .await;
    let _ = ui_tx.send(ClientUiEvent::Disconnected);
    end
}

/// Connect as the display client, with sound.
pub(crate) async fn connect_display(
    server_addr: SocketAddr,
    fingerprint_sha256: String,
    token: String,
) -> Result<Connected> {
    connect_and_auth(server_addr, fingerprint_sha256, token, true, 1.0, false).await
}

/// Run the session on a connection until it ends.
pub(crate) async fn run_session(
    (conn, mut send, mut recv, selected_codec): Connected,
    enable_audio_bridge: bool,
    ui_tx: UiSender,
    mut ctrl_rx: mpsc::UnboundedReceiver<ControlMessage>,
    detached_tx: Option<mpsc::UnboundedSender<(WindowId, bool)>>,
) -> Result<()> {
    // Forget the connection's cancelled and paused files however this returns.
    let _forget_transfers = oriel_proto::transfers::ConnectionGuard::new(conn.stable_id());

    // Per-stream tasks live in `JoinSet`s owned by their accept loops, so aborting an accept
    // loop on shutdown also aborts every stream it spawned (the runtime may be shared with
    // other connections and outlive this one).

    // Serves the server's reads of files this client put on the clipboard.
    let transfer_limiter = Arc::new(oriel_proto::rate_limit::RateLimiter::default());
    let xfer_task = crate::xfer::spawn_stream_acceptor(conn.clone(), Arc::clone(&transfer_limiter));

    // Clipboard updates from the server, applied in order: a file offer takes a moment to
    // set up (the first one mounts the transfer filesystem), and text copied after it must
    // not be overtaken.
    let (clipboard_tx, clipboard_task) = spawn_clipboard_applier(conn.clone(), ui_tx.clone());

    // Task: query and monitor local desktop settings (`color-scheme`, titlebar `button-layout`)
    // and forward changes to the server.
    let (theme_tx, mut theme_rx) = mpsc::unbounded_channel::<ControlMessage>();
    let color_scheme_task = tokio::spawn(crate::desktop_settings::watch(theme_tx));

    // Remote apps' desktop notifications, shown with the local notification service.
    let (notify_reply_tx, mut notify_reply_rx) = mpsc::unbounded_channel::<ControlMessage>();
    let notify_tx = crate::notify::spawn_notification_bridge(notify_reply_tx);

    // Per-window decoded video frame acknowledgments for end-to-end in-flight frame pacing.
    let (frame_ack_tx, mut frame_ack_rx) = mpsc::unbounded_channel::<ControlMessage>();

    // Task: forward local input/resize/close/theme/frame-ack messages to server control stream.
    let (ctrl_closed_tx, mut ctrl_closed_rx) = tokio::sync::oneshot::channel::<()>();
    let conn_id = conn.stable_id();
    let writer_task = {
        let transfer_limiter = Arc::clone(&transfer_limiter);
        tokio::spawn(async move {
            // Pause and resume requests for outgoing transfers (see `oriel_proto::transfers`),
            // sent in the order they were queued.
            let mut requests_queued = oriel_proto::transfers::peer_requests_queued();
            let mut requests: std::collections::VecDeque<_> =
                oriel_proto::transfers::take_peer_requests(conn_id).into();
            loop {
                if let Some(req) = requests.pop_front() {
                    let oriel_proto::transfers::PeerRequest {
                        offer_id,
                        path,
                        paused,
                    } = req;
                    let msg = ControlMessage::PauseTransfer {
                        offer_id,
                        path,
                        paused,
                    };
                    if let Err(err) = write_control_message(&mut send, &msg).await {
                        warn!(error = %err, "failed to send control message");
                        break;
                    }
                    continue;
                }
                let msg = tokio::select! {
                    m = ctrl_rx.recv() => match m {
                        Some(m) => m,
                        None => break,
                    },
                    Ok(()) = requests_queued.changed() => {
                        requests.extend(oriel_proto::transfers::take_peer_requests(conn_id));
                        continue;
                    }
                    Some(msg) = theme_rx.recv() => msg,
                    Some(msg) = notify_reply_rx.recv() => msg,
                    Some(msg) = frame_ack_rx.recv() => msg,
                };
                if let ControlMessage::StreamLimits(limits) = &msg {
                    transfer_limiter.set_rate_bps(limits.sanitized().transfer_bps);
                }
                if let Err(err) = write_control_message(&mut send, &msg).await {
                    warn!(error = %err, "failed to send control message");
                    break;
                }
            }
            let _ = ctrl_closed_tx.send(());
        })
    };

    // On-demand host microphone capture: only opened when a remote app requests input audio.
    let mut active_mic: Option<(crate::audio::MicCaptureHandle, tokio::task::JoinHandle<()>)> =
        None;

    // Task: accept per-window video and audio playback unidirectional streams,
    // plus unreliable QUIC audio datagrams (zero head-of-line blocking).
    let audio_sinks: AudioSinkMap =
        Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let audio_dgram_task = spawn_audio_datagram_reader(conn.clone(), Arc::clone(&audio_sinks));
    let viewer = Viewer::new(ui_tx.clone(), frame_ack_tx);
    let uni_task = spawn_uni_stream_acceptor(conn.clone(), viewer.clone(), audio_sinks);

    // Read server control events and dispatch to Wayland UI thread.
    let mut popups = video::Popups::new(viewer, selected_codec);
    let mut server_mic_wanted = false;
    let mut mic_cfg_rx = crate::audio::subscribe_mic_config();

    let sync_mic = |wanted: bool,
                    cfg: &crate::audio::MicConfig,
                    active_mic: &mut Option<(
        crate::audio::MicCaptureHandle,
        tokio::task::JoinHandle<()>,
    )>| {
        let should_run = enable_audio_bridge && wanted;
        if !should_run {
            if let Some((handle, task)) = active_mic.take() {
                task.abort();
                drop(handle);
                info!("host microphone capture deactivated");
            }
            return;
        }
        if active_mic.is_some() {
            return;
        }
        match start_mic_capture(cfg.target.as_deref()) {
            Ok((handle, mut rx)) => {
                let mic_conn = conn.clone();
                let task = tokio::spawn(async move {
                    match mic_conn.open_uni().await {
                        Ok(mut stream) => {
                            let _ = stream.set_priority(100);
                            if let Err(err) =
                                write_stream_header(&mut stream, &StreamHeader::AudioCapture).await
                            {
                                warn!(error = %err, "failed to write AudioCapture stream header");
                                return;
                            }
                            while let Some(pkt) = rx.recv().await {
                                let hdr = AudioPacketHeader {
                                    pts_ns: pkt.pts_ns,
                                    payload_len: pkt.data.len() as u32,
                                };
                                if let Err(err) =
                                    write_audio_packet(&mut stream, &hdr, &pkt.data).await
                                {
                                    warn!(error = %err, "AudioCapture stream write error");
                                    break;
                                }
                            }
                            let _ = stream.finish();
                        }
                        Err(err) => warn!(error = %err, "failed to open AudioCapture uni stream"),
                    }
                });
                *active_mic = Some((handle, task));
                info!(target = ?cfg.target, "host microphone capture activated");
            }
            Err(err) => warn!(error = %err, "client mic capture unavailable"),
        }
    };

    // Dedicated control-stream reader task: `read_control_message` performs multiple
    // `read_exact` calls and is NOT cancel-safe inside `tokio::select!`.
    let (ctrl_in_tx, mut ctrl_in_rx) = mpsc::channel::<Result<ControlMessage>>(256);
    let ctrl_reader_task = tokio::spawn(async move {
        loop {
            match read_control_message(&mut recv).await {
                Ok(Some(msg)) => {
                    if ctrl_in_tx.send(Ok(msg)).await.is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    let _ = ctrl_in_tx.send(Err(err)).await;
                    break;
                }
            }
        }
    });

    let loop_res: Result<()> = async {
        loop {
            let msg = tokio::select! {
                _ = &mut ctrl_closed_rx => break,
                res = ctrl_in_rx.recv() => match res {
                    Some(Ok(m)) => m,
                    Some(Err(err)) => return Err(err),
                    None => break,
                },
                res = mic_cfg_rx.changed() => {
                    if res.is_err() {
                        continue;
                    }
                    let cfg = mic_cfg_rx.borrow().clone();
                    if let Some((handle, task)) = active_mic.take() {
                        task.abort();
                        drop(handle);
                    }
                    sync_mic(server_mic_wanted, &cfg, &mut active_mic);
                    continue;
                }
            };
            match msg {
                ControlMessage::WindowCreated {
                    window_id,
                    title,
                    app_id,
                    width,
                    height,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::WindowCreated {
                        window_id,
                        title,
                        app_id,
                        width,
                        height,
                    });
                }
                ControlMessage::PopupCreated {
                    window_id,
                    parent_id,
                    x,
                    y,
                    width,
                    height,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::PopupCreated {
                        window_id,
                        parent_id,
                        x,
                        y,
                        width,
                        height,
                    });
                }
                ControlMessage::PopupRepositioned {
                    window_id,
                    x,
                    y,
                    width,
                    height,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::PopupRepositioned {
                        window_id,
                        x,
                        y,
                        width,
                        height,
                    });
                }
                ControlMessage::PopupFrame {
                    window_id,
                    width,
                    height,
                    logical_width,
                    logical_height,
                    geometry,
                    input_bounds,
                    opaque,
                    is_keyframe,
                    bgra,
                } => {
                    let shape = FrameShape {
                        logical_width,
                        logical_height,
                        geometry,
                        input_bounds,
                        opaque,
                    };
                    popups.show(window_id, (width, height), shape, is_keyframe, &bgra);
                }
                ControlMessage::StartMove { window_id } => {
                    let _ = ui_tx.send(ClientUiEvent::StartMove { window_id });
                }
                ControlMessage::StartResize { window_id, edge } => {
                    let _ = ui_tx.send(ClientUiEvent::StartResize { window_id, edge });
                }
                ControlMessage::SetMaximized {
                    window_id,
                    maximized,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::SetMaximized {
                        window_id,
                        maximized,
                    });
                }
                ControlMessage::SetMinimized { window_id } => {
                    let _ = ui_tx.send(ClientUiEvent::SetMinimized { window_id });
                }
                ControlMessage::SetFullscreen {
                    window_id,
                    fullscreen,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::SetFullscreen {
                        window_id,
                        fullscreen,
                    });
                }
                ControlMessage::ShowWindowMenu { window_id, x, y } => {
                    let _ = ui_tx.send(ClientUiEvent::ShowWindowMenu { window_id, x, y });
                }
                ControlMessage::WindowParent {
                    window_id,
                    parent_id,
                    modal,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::WindowParent {
                        window_id,
                        parent_id,
                        modal,
                    });
                }
                ControlMessage::TextField { window_id, field } => {
                    let _ = ui_tx.send(ClientUiEvent::TextField { window_id, field });
                }
                ControlMessage::SetDecorationMode {
                    window_id,
                    server_side,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::SetDecorationMode {
                        window_id,
                        server_side,
                    });
                }
                ControlMessage::WindowClosed { window_id } => {
                    popups.closed(window_id);
                    let _ = ui_tx.send(ClientUiEvent::WindowClosed { window_id });
                }
                ControlMessage::CursorUpdate {
                    window_id,
                    visible,
                    shape_name,
                } => {
                    let cursor = ActiveCursor::named(visible, &shape_name);
                    let _ = ui_tx.send(ClientUiEvent::CursorChanged { window_id, cursor });
                }
                ControlMessage::CursorBitmap {
                    window_id,
                    width,
                    height,
                    logical_width,
                    logical_height,
                    hotspot_x,
                    hotspot_y,
                    bgra,
                } => {
                    let cursor = ActiveCursor::Bitmap(CursorImage {
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    });
                    let _ = ui_tx.send(ClientUiEvent::CursorChanged { window_id, cursor });
                }
                ControlMessage::TabletToolCursorUpdate {
                    tool_id,
                    visible,
                    shape_name,
                } => {
                    let cursor = ActiveCursor::named(visible, &shape_name);
                    let _ = ui_tx.send(ClientUiEvent::TabletToolCursorChanged { tool_id, cursor });
                }
                ControlMessage::TabletToolCursorBitmap {
                    tool_id,
                    width,
                    height,
                    logical_width,
                    logical_height,
                    hotspot_x,
                    hotspot_y,
                    bgra,
                } => {
                    let cursor = ActiveCursor::Bitmap(CursorImage {
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    });
                    let _ = ui_tx.send(ClientUiEvent::TabletToolCursorChanged { tool_id, cursor });
                }
                msg @ (ControlMessage::ClipboardOffer { .. }
                | ControlMessage::RemoteDragStart { .. }) => {
                    let _ = clipboard_tx.send(msg);
                }
                msg @ (ControlMessage::Notification(_)
                | ControlMessage::CloseNotification { .. }) => {
                    let _ = notify_tx.send(msg);
                }
                ControlMessage::ActivateWindow {
                    window_id,
                    activation_token,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::ActivateWindow {
                        window_id,
                        activation_token,
                    });
                }
                ControlMessage::DragFinished { offer_id } => {
                    let _ = ui_tx.send(ClientUiEvent::DragFinished { offer_id });
                }
                ControlMessage::PrimarySelectionText { text } => {
                    let _ = ui_tx.send(ClientUiEvent::PrimarySelectionText { text });
                }
                ControlMessage::SetMicActive { active } => {
                    server_mic_wanted = active;
                    let cfg = mic_cfg_rx.borrow().clone();
                    sync_mic(server_mic_wanted, &cfg, &mut active_mic);
                }
                ControlMessage::AppList { apps } => {
                    let icon_entries: Vec<crate::icon::AppIconEntry> = apps
                        .into_iter()
                        .filter(|a| !a.icon_data.is_empty())
                        .map(|a| crate::icon::AppIconEntry {
                            id: a.id,
                            name: a.name,
                            exec: a.exec,
                            icon_data: a.icon_data,
                        })
                        .collect();
                    let _ = ui_tx.send(ClientUiEvent::AppIconsUpdated {
                        entries: icon_entries,
                    });
                }
                ControlMessage::WindowDetached {
                    window_id,
                    detached,
                } => {
                    if let Some(tx) = &detached_tx {
                        let _ = tx.send((window_id, detached));
                    }
                }
                // What a list of the server's apps would show.
                ControlMessage::AppState { .. }
                | ControlMessage::AppWindow { .. }
                | ControlMessage::SecretsStatus { .. }
                | ControlMessage::ResourceUsage(_)
                | ControlMessage::TraceStatus { .. } => {}
                other => {
                    info!(?other, "received control event from server");
                }
            }
        }
        Ok(())
    }
    .await;

    let taken_over = closed_as_superseded(&conn);
    conn.close(0u32.into(), b"client disconnect");
    color_scheme_task.abort();
    xfer_task.abort();
    clipboard_task.abort();
    ctrl_reader_task.abort();
    writer_task.abort();
    if let Some((handle, task)) = active_mic.take() {
        task.abort();
        drop(handle);
    }
    audio_dgram_task.abort();
    uni_task.abort();
    if taken_over {
        info!("server session was opened by another client");
        return Err(SessionTakenOver.into());
    }
    loop_res
}
