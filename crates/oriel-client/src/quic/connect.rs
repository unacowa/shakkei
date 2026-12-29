//! Connects to a server known by its certificate's SHA-256 fingerprint, and authenticates.

use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};

use anyhow::{bail, Context, Result};
use oriel_proto::{
    read_control_message, write_control_message, write_protocol_preamble, ClientRole,
    ControlMessage, VideoCodec, AUTH_REASON_TAKEN, CLOSE_CODE_PROTOCOL_MISMATCH,
    CLOSE_CODE_SUPERSEDED,
};
use quinn::{ClientConfig, ConnectionError, Endpoint, TransportConfig, VarInt};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, Error as RustlsError, SignatureScheme};
use sha2::{Digest, Sha256};
use tracing::info;

use crate::link::{KEEP_ALIVE, LOST_AFTER};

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
pub(super) fn closed_as_superseded(conn: &quinn::Connection) -> bool {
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

/// Connect as the display client, with sound.
pub(crate) async fn connect_display(
    server_addr: SocketAddr,
    fingerprint_sha256: String,
    token: String,
) -> Result<Connected> {
    connect_and_auth(server_addr, fingerprint_sha256, token, true, 1.0, false).await
}
