//! QUIC client transport with SHA-256 certificate fingerprint pinning.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use oriel_proto::{
    is_valid_accent_color, is_valid_button_layout, read_audio_packet, read_control_message,
    read_stream_header, write_audio_packet, write_control_message, write_protocol_preamble,
    write_stream_header, AudioPacketHeader, ClientRole, ControlMessage, StreamHeader, VideoCodec,
    WindowId, AUTH_REASON_TAKEN, CLOSE_CODE_PROTOCOL_MISMATCH, CLOSE_CODE_SUPERSEDED,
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
use crate::window::{ClientUiEvent, UiSender};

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
    let color_scheme_task = tokio::spawn(watch_local_desktop_settings(theme_tx));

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
                    let _ = ui_tx.send(ClientUiEvent::CursorUpdate {
                        window_id,
                        visible,
                        shape_name,
                    });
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
                    let _ = ui_tx.send(ClientUiEvent::CursorBitmap {
                        window_id,
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    });
                }
                ControlMessage::TabletToolCursorUpdate {
                    tool_id,
                    visible,
                    shape_name,
                } => {
                    let _ = ui_tx.send(ClientUiEvent::TabletToolCursorUpdate {
                        tool_id,
                        visible,
                        shape_name,
                    });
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
                    let _ = ui_tx.send(ClientUiEvent::TabletToolCursorBitmap {
                        tool_id,
                        width,
                        height,
                        logical_width,
                        logical_height,
                        hotspot_x,
                        hotspot_y,
                        bgra,
                    });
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

/// Parse an XDG `org.freedesktop.appearance` `color-scheme` (`uint32 0|1|2`) from
/// `gdbus call` or `gdbus monitor` output.
fn parse_gdbus_color_scheme(text: &str) -> Option<u32> {
    if let Some(idx) = text.find("uint32 ") {
        let rest = &text[idx + "uint32 ".len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        let val: u32 = digits.parse().ok()?;
        return (val <= 2).then_some(val);
    }
    if let Some(idx) = text.rfind('<') {
        let rest = &text[idx + 1..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            let val: u32 = digits.parse().ok()?;
            return (val <= 2).then_some(val);
        }
    }
    None
}

/// Parse an XDG `org.freedesktop.appearance` `contrast` (`uint32 0|1`) from `gdbus call`
/// output.
fn parse_gdbus_contrast(text: &str) -> Option<u32> {
    let idx = text.find("uint32 ")?;
    let digits: String = text[idx + "uint32 ".len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok().filter(|v| *v <= 1)
}

/// Parse an XDG `org.freedesktop.appearance` `accent-color` (`(ddd)`) from `gdbus call`
/// output such as `(<<(0.2, 0.4, 1.0)>>,)`. Returns `Some(None)` for a parsed but
/// out-of-range triple, which the spec defines as "no accent".
fn parse_gdbus_accent_color(text: &str) -> Option<Option<[f64; 3]>> {
    let start = text.match_indices('(').map(|(i, _)| i + 1).find(|&i| {
        text[i..]
            .trim_start()
            .starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '.')
    })?;
    let end = start + text[start..].find(')')?;
    let parts: Vec<f64> = text[start..end]
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .ok()?;
    let rgb: [f64; 3] = parts.try_into().ok()?;
    Some(is_valid_accent_color(&rgb).then_some(rgb))
}

fn find_on_path(binary: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    std::env::split_paths(&path_var)
        .map(|dir| dir.join(binary))
        .find(|candidate| candidate.is_file())
}

/// Parse a GNOME `button-layout` string from `gdbus call` (`(<<'a:b,c'>>,)`) or
/// `gsettings get` (`'a:b,c'`) output. Returns `None` unless it looks like a layout.
fn parse_button_layout(text: &str) -> Option<String> {
    let start = text.find('\'')? + 1;
    let len = text[start..].find('\'')?;
    let layout = &text[start..start + len];
    is_valid_button_layout(layout).then(|| layout.to_string())
}

/// GNOME's `org.gnome.desktop.wm.preferences` `button-layout` schema default.
const GNOME_DEFAULT_BUTTON_LAYOUT: &str = "appmenu:close";

/// Whether `XDG_CURRENT_DESKTOP` (a `:`-separated list) names GNOME.
fn is_gnome_desktop(current_desktop: Option<&str>) -> bool {
    current_desktop.is_some_and(|d| d.split(':').any(|e| e.eq_ignore_ascii_case("gnome")))
}

/// Decide whether a locally read layout reflects the user's desktop. Outside GNOME, the
/// portal and `gsettings` report GNOME's schema default when nothing set the key; that
/// value would hide minimize/maximize on the server, so treat it as "no preference" and
/// keep the server default.
fn effective_button_layout(layout: String, gnome: bool) -> Option<String> {
    (gnome || layout != GNOME_DEFAULT_BUTTON_LAYOUT).then_some(layout)
}

/// Run a short-lived command and return its stdout if it exits successfully within 5s.
async fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let fut = tokio::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(Duration::from_secs(5), fut)
        .await
        .ok()?
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

async fn read_portal_setting(namespace: &str, key: &str) -> Option<String> {
    command_stdout(
        "gdbus",
        &[
            "call",
            "--session",
            "--dest",
            "org.freedesktop.portal.Desktop",
            "--object-path",
            "/org/freedesktop/portal/desktop",
            "--method",
            "org.freedesktop.portal.Settings.Read",
            namespace,
            key,
        ],
    )
    .await
}

async fn query_local_color_scheme() -> Option<u32> {
    let stdout = read_portal_setting("org.freedesktop.appearance", "color-scheme").await?;
    parse_gdbus_color_scheme(&stdout)
}

/// Read the local accent color. Returns `None` if it could not be read (including a
/// portal with no accent at all), and `Some(None)` for an explicitly unset accent.
async fn query_local_accent_color() -> Option<Option<[f64; 3]>> {
    let stdout = read_portal_setting("org.freedesktop.appearance", "accent-color").await?;
    parse_gdbus_accent_color(&stdout)
}

async fn query_local_contrast() -> Option<u32> {
    let stdout = read_portal_setting("org.freedesktop.appearance", "contrast").await?;
    parse_gdbus_contrast(&stdout)
}

/// Read the local titlebar button layout from the settings portal, else straight from
/// GSettings. Returns `None` if neither could be read, and `Some(None)` when the desktop
/// has no real preference (see [`effective_button_layout`]).
async fn query_local_button_layout() -> Option<Option<String>> {
    const SCHEMA: &str = "org.gnome.desktop.wm.preferences";
    let layout = match read_portal_setting(SCHEMA, "button-layout")
        .await
        .as_deref()
        .and_then(parse_button_layout)
    {
        Some(layout) => layout,
        None => command_stdout("gsettings", &["get", SCHEMA, "button-layout"])
            .await
            .as_deref()
            .and_then(parse_button_layout)?,
    };
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").ok();
    Some(effective_button_layout(
        layout,
        is_gnome_desktop(desktop.as_deref()),
    ))
}

/// Which synced desktop settings to (re-)query.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SettingsMask {
    scheme: bool,
    button_layout: bool,
    accent_color: bool,
    contrast: bool,
}

impl SettingsMask {
    const ALL: Self = Self {
        scheme: true,
        button_layout: true,
        accent_color: true,
        contrast: true,
    };

    fn any(self) -> bool {
        self.scheme || self.button_layout || self.accent_color || self.contrast
    }

    fn union(self, other: Self) -> Self {
        Self {
            scheme: self.scheme || other.scheme,
            button_layout: self.button_layout || other.button_layout,
            accent_color: self.accent_color || other.accent_color,
            contrast: self.contrast || other.contrast,
        }
    }
}

/// Tracks the last desktop settings sent to the server and sends only changes.
#[derive(Default)]
struct DesktopSettingsSync {
    scheme: Option<u32>,
    /// Last layout sent: `None` until the first send, `Some(None)` for "no preference".
    button_layout: Option<Option<String>>,
    /// Last accent sent: `None` until the first send, `Some(None)` for "no accent".
    accent_color: Option<Option<[f64; 3]>>,
    contrast: Option<u32>,
}

impl DesktopSettingsSync {
    /// Send `scheme` if it changed. Returns `false` once the receiver is gone.
    fn send_scheme(&mut self, tx: &mpsc::UnboundedSender<ControlMessage>, scheme: u32) -> bool {
        if self.scheme == Some(scheme) {
            return true;
        }
        info!(scheme, "syncing local color-scheme to server");
        self.scheme = Some(scheme);
        tx.send(ControlMessage::ColorScheme { scheme }).is_ok()
    }

    /// Send `layout` (`None` = no preference) if it changed. Returns `false` once the
    /// receiver is gone.
    fn send_button_layout(
        &mut self,
        tx: &mpsc::UnboundedSender<ControlMessage>,
        layout: Option<String>,
    ) -> bool {
        if self.button_layout.as_ref() == Some(&layout) {
            return true;
        }
        match &layout {
            Some(layout) => info!(%layout, "syncing local titlebar button layout to server"),
            None => info!("no local titlebar button layout preference; using server default"),
        }
        self.button_layout = Some(layout.clone());
        tx.send(ControlMessage::ButtonLayout { layout }).is_ok()
    }

    /// Send `rgb` (`None` = no accent) if it changed. Returns `false` once the receiver
    /// is gone.
    fn send_accent_color(
        &mut self,
        tx: &mpsc::UnboundedSender<ControlMessage>,
        rgb: Option<[f64; 3]>,
    ) -> bool {
        if self.accent_color == Some(rgb) {
            return true;
        }
        info!(?rgb, "syncing local accent-color to server");
        self.accent_color = Some(rgb);
        tx.send(ControlMessage::AccentColor { rgb }).is_ok()
    }

    /// Send `contrast` if it changed. Returns `false` once the receiver is gone.
    fn send_contrast(&mut self, tx: &mpsc::UnboundedSender<ControlMessage>, contrast: u32) -> bool {
        if self.contrast == Some(contrast) {
            return true;
        }
        info!(contrast, "syncing local contrast to server");
        self.contrast = Some(contrast);
        tx.send(ControlMessage::Contrast { contrast }).is_ok()
    }

    /// Re-query the settings in `mask` (concurrently) and send those that changed.
    /// On the `initial` sync an unreadable button layout, accent or contrast counts as
    /// "no preference", so the server drops any value a previous client synced. Returns
    /// `false` once the receiver is gone.
    async fn sync(
        &mut self,
        tx: &mpsc::UnboundedSender<ControlMessage>,
        mask: SettingsMask,
        initial: bool,
    ) -> bool {
        let (new_scheme, new_layout, new_accent, new_contrast) = tokio::join!(
            async {
                if mask.scheme {
                    query_local_color_scheme().await
                } else {
                    None
                }
            },
            async {
                if mask.button_layout {
                    query_local_button_layout().await
                } else {
                    None
                }
            },
            async {
                if mask.accent_color {
                    query_local_accent_color().await
                } else {
                    None
                }
            },
            async {
                if mask.contrast {
                    query_local_contrast().await
                } else {
                    None
                }
            },
        );
        if let Some(scheme) = new_scheme {
            if !self.send_scheme(tx, scheme) {
                return false;
            }
        }
        let new_layout = if initial && mask.button_layout {
            Some(new_layout.flatten())
        } else {
            new_layout
        };
        if let Some(layout) = new_layout {
            if !self.send_button_layout(tx, layout) {
                return false;
            }
        }
        let new_accent = if initial && mask.accent_color {
            Some(new_accent.flatten())
        } else {
            new_accent
        };
        if let Some(rgb) = new_accent {
            if !self.send_accent_color(tx, rgb) {
                return false;
            }
        }
        let new_contrast = if initial && mask.contrast {
            Some(new_contrast.unwrap_or(0))
        } else {
            new_contrast
        };
        if let Some(contrast) = new_contrast {
            if !self.send_contrast(tx, contrast) {
                return false;
            }
        }
        true
    }
}

/// Which settings a line of `dbus-monitor` / `gdbus monitor` output says changed.
fn monitor_line_triggers(line: &str, using_dbus_monitor: bool) -> SettingsMask {
    let appearance = |key: &str| {
        if using_dbus_monitor {
            // dbus-monitor prints signal arguments on separate lines.
            line.contains(key)
        } else {
            line.contains("org.freedesktop.appearance") && line.contains(key)
        }
    };
    // A KDE palette change can switch both the color scheme and the accent.
    let kde_palette = using_dbus_monitor && line.contains("member=notifyChange");
    SettingsMask {
        scheme: kde_palette || appearance("color-scheme"),
        button_layout: line.contains("button-layout"),
        accent_color: kde_palette || appearance("accent-color"),
        contrast: appearance("'contrast'") || appearance("\"contrast\""),
    }
}

fn spawn_settings_monitor() -> Option<(tokio::process::Child, bool)> {
    use tokio::process::Command;

    // Watch for live setting changes on the local session D-Bus:
    // - `org.freedesktop.portal.Settings.SettingChanged` (GNOME / KDE / standard XDG portal)
    // - `org.kde.KGlobalSettings.notifyChange` (KDE Plasma palette/color-scheme switches)
    let dbus_monitor = find_on_path("dbus-monitor");
    let stdbuf = find_on_path("stdbuf");
    let using_dbus_monitor = dbus_monitor.is_some();

    let mut cmd = if let Some(ref mon_bin) = dbus_monitor {
        let args = [
            "--session",
            "type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged'",
            "type='signal',interface='org.kde.KGlobalSettings',member='notifyChange'",
        ];
        if let Some(ref sb) = stdbuf {
            let mut c = Command::new(sb);
            c.arg("-oL").arg(mon_bin).args(args);
            c
        } else {
            let mut c = Command::new(mon_bin);
            c.args(args);
            c
        }
    } else {
        let args = [
            "monitor",
            "--session",
            "--dest",
            "org.freedesktop.portal.Desktop",
            "--object-path",
            "/org/freedesktop/portal/desktop",
        ];
        if let Some(ref sb) = stdbuf {
            let mut c = Command::new(sb);
            c.args(["-oL", "gdbus"]).args(args);
            c
        } else {
            let mut c = Command::new("gdbus");
            c.args(args);
            c
        }
    };

    // `kill_on_drop` only helps when the `Child` is dropped. A client that is killed or
    // crashes drops nothing, and the monitor runs on forever: hundreds of them piled up
    // during testing.
    // Have the kernel kill it when the client goes. The death signal follows the spawning
    // thread, a tokio worker here, which lives until the process exits; it survives the
    // `stdbuf` exec.
    let parent = unsafe { libc::getpid() };
    // SAFETY: pre_exec runs in the forked child before exec; prctl and getppid are
    // async-signal-safe, and no error path allocates (another thread may have held the
    // malloc lock at fork time).
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            // The client may have died before the death signal was set.
            if libc::getppid() != parent {
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }

    match cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => Some((child, using_dbus_monitor)),
        Err(err) => {
            warn!(error = %err, "local desktop-settings watcher unavailable");
            None
        }
    }
}

async fn watch_local_desktop_settings(tx: mpsc::UnboundedSender<ControlMessage>) {
    use tokio::io::{AsyncBufReadExt, BufReader};

    // 1. Start the change monitor before the initial query so a change made while the
    //    query runs is still seen (its line is buffered in the pipe until we read it).
    let monitor = spawn_settings_monitor();

    // 2. Query and send the initial settings.
    let mut synced = DesktopSettingsSync::default();
    if !synced.sync(&tx, SettingsMask::ALL, true).await {
        return;
    }

    let Some((mut child, using_dbus_monitor)) = monitor else {
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        return;
    };
    let mut lines = BufReader::new(stdout).lines();

    // Trailing-edge debounce: wait 80ms after the last trigger line so KDE/portal
    // finishes updating its cached settings before we re-query.
    let mut pending = SettingsMask::default();
    let debounce = tokio::time::sleep(Duration::from_secs(3600));
    tokio::pin!(debounce);

    loop {
        tokio::select! {
            line_res = lines.next_line() => {
                match line_res {
                    Ok(Some(line)) => {
                        let triggered = monitor_line_triggers(&line, using_dbus_monitor);
                        if triggered.any() {
                            pending = pending.union(triggered);
                            debounce
                                .as_mut()
                                .reset(tokio::time::Instant::now() + Duration::from_millis(80));
                        }
                    }
                    Ok(None) => {
                        tracing::debug!("local desktop-settings watcher stream closed");
                        break;
                    }
                    Err(err) => {
                        warn!(error = %err, "local desktop-settings watcher read error");
                        break;
                    }
                }
            }
            () = &mut debounce, if pending.any() => {
                let mask = std::mem::take(&mut pending);
                if !synced.sync(&tx, mask, false).await {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_gdbus_color_scheme_extracts_valid_values() {
        assert_eq!(parse_gdbus_color_scheme("(<<uint32 1>>,)"), Some(1));
        assert_eq!(
            parse_gdbus_color_scheme(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 2>)"
            ),
            Some(2)
        );
        assert_eq!(parse_gdbus_color_scheme("(<<uint32 0>>,)"), Some(0));
        assert_eq!(parse_gdbus_color_scheme("(<1>,)"), Some(1));
        assert_eq!(parse_gdbus_color_scheme("(<<2>>,)"), Some(2));
        assert_eq!(parse_gdbus_color_scheme("(<<uint32 9>>,)"), None);
        assert_eq!(parse_gdbus_color_scheme("unrelated"), None);
    }

    #[test]
    fn parse_button_layout_accepts_portal_and_gsettings_output() {
        assert_eq!(
            parse_button_layout("(<<'appmenu:minimize,maximize,close'>>,)\n").as_deref(),
            Some("appmenu:minimize,maximize,close")
        );
        assert_eq!(
            parse_button_layout("'icon:minimize,maximize,close'\n").as_deref(),
            Some("icon:minimize,maximize,close")
        );
        assert_eq!(
            parse_button_layout("'close,minimize:'").as_deref(),
            Some("close,minimize:")
        );
        assert_eq!(parse_button_layout("(<<''>>,)"), None);
        assert_eq!(parse_button_layout("'evil\ninjection:close'"), None);
        assert_eq!(parse_button_layout("unrelated"), None);
    }

    #[test]
    fn effective_button_layout_drops_gnome_default_outside_gnome() {
        assert!(is_gnome_desktop(Some("GNOME")));
        assert!(is_gnome_desktop(Some("ubuntu:GNOME")));
        assert!(!is_gnome_desktop(Some("KDE")));
        assert!(!is_gnome_desktop(Some("sway")));
        assert!(!is_gnome_desktop(None));

        let default = || GNOME_DEFAULT_BUTTON_LAYOUT.to_string();
        assert_eq!(effective_button_layout(default(), true), Some(default()));
        assert_eq!(effective_button_layout(default(), false), None);
        assert_eq!(
            effective_button_layout("icon:minimize,maximize,close".into(), false).as_deref(),
            Some("icon:minimize,maximize,close")
        );
    }

    #[test]
    fn monitor_line_triggers_only_the_changed_setting() {
        let mask = |scheme, button_layout, accent_color, contrast| SettingsMask {
            scheme,
            button_layout,
            accent_color,
            contrast,
        };
        // dbus-monitor: arguments arrive on their own lines.
        assert_eq!(
            monitor_line_triggers("   string \"color-scheme\"", true),
            mask(true, false, false, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"button-layout\"", true),
            mask(false, true, false, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"accent-color\"", true),
            mask(false, false, true, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"contrast\"", true),
            mask(false, false, false, true)
        );
        assert_eq!(
            monitor_line_triggers(
                "signal time=1 sender=:1.5 -> destination=(null destination) path=/KGlobalSettings; interface=org.kde.KGlobalSettings; member=notifyChange",
                true
            ),
            mask(true, false, true, false)
        );
        assert_eq!(
            monitor_line_triggers("   string \"gtk-theme\"", true),
            SettingsMask::default()
        );
        // gdbus monitor: one line per signal.
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.gnome.desktop.wm.preferences', 'button-layout', <'close:'>)",
                false
            ),
            mask(false, true, false, false)
        );
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 1>)",
                false
            ),
            mask(true, false, false, false)
        );
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'accent-color', <(0.2, 0.4, 1.0)>)",
                false
            ),
            mask(false, false, true, false)
        );
        assert_eq!(
            monitor_line_triggers(
                "/org/freedesktop/portal/desktop: org.freedesktop.portal.Settings.SettingChanged ('org.freedesktop.appearance', 'contrast', <uint32 1>)",
                false
            ),
            mask(false, false, false, true)
        );
    }

    #[test]
    fn parses_gdbus_accent_color_and_contrast() {
        assert_eq!(
            parse_gdbus_accent_color("(<<(0.25, 0.5, 1.0)>>,)"),
            Some(Some([0.25, 0.5, 1.0]))
        );
        assert_eq!(
            parse_gdbus_accent_color("(<(0.2078431, 0.5176471, 0.8941177)>,)"),
            Some(Some([0.2078431, 0.5176471, 0.8941177]))
        );
        // Out-of-range components mean "no accent".
        assert_eq!(
            parse_gdbus_accent_color("(<<(-1.0, -1.0, -1.0)>>,)"),
            Some(None)
        );
        assert_eq!(parse_gdbus_accent_color("(<<uint32 1>>,)"), None);
        assert_eq!(parse_gdbus_accent_color("unrelated"), None);
        assert_eq!(parse_gdbus_contrast("(<<uint32 1>>,)"), Some(1));
        assert_eq!(parse_gdbus_contrast("(<<uint32 0>>,)"), Some(0));
        assert_eq!(parse_gdbus_contrast("(<<uint32 7>>,)"), None);
    }

    /// Run by `settings_monitor_dies_with_the_client` in a child process, which it then
    /// kills. `PATH` holds only a fake `dbus-monitor` that sleeps, so no D-Bus is needed.
    #[tokio::test]
    #[ignore = "helper for settings_monitor_dies_with_the_client"]
    async fn settings_monitor_pdeathsig_helper() {
        // Does nothing under `--include-ignored`; only the parent test sets this.
        let Some(dir) = std::env::var_os("ORIEL_PDEATHSIG_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let (child, using_dbus_monitor) = spawn_settings_monitor().unwrap();
        assert!(using_dbus_monitor);
        std::fs::write(dir.join("monitor.pid"), child.id().unwrap().to_string()).unwrap();
        tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        drop(child);
    }

    #[test]
    fn settings_monitor_dies_with_the_client() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::{Duration, Instant};

        let dir =
            std::env::temp_dir().join(format!("oriel-monitor-pdeathsig-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sleep = find_on_path("sleep").expect("sleep not on PATH");
        let fake = dir.join("dbus-monitor");
        std::fs::write(&fake, format!("#!/bin/sh\nexec {} 60\n", sleep.display())).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let pid_file = dir.join("monitor.pid");

        let mut helper = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "quic::tests::settings_monitor_pdeathsig_helper",
            ])
            .env("ORIEL_PDEATHSIG_DIR", &dir)
            .env("PATH", &dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let started = Instant::now();
        let pid = loop {
            if let Some(pid) = std::fs::read_to_string(&pid_file)
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
            {
                break pid;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "monitor never started"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let gone = |pid: i32| {
            std::fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |stat| {
                stat.rsplit(')')
                    .next()
                    .is_some_and(|s| s.trim_start().starts_with('Z'))
            })
        };
        // Otherwise the test would pass without the death signal doing anything.
        assert!(!gone(pid), "fake monitor {pid} was not running");

        // Like a crash or SIGKILL: no destructors run, so `kill_on_drop` can't help.
        helper.kill().unwrap();
        helper.wait().unwrap();

        let started = Instant::now();
        while !gone(pid) && started.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        let died = gone(pid);
        if !died {
            // Still ours: it never died, so its PID can't have been reused.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(died, "settings monitor {pid} outlived the client");
    }
}
