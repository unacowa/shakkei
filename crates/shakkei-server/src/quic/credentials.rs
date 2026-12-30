//! The server's certificate, and the tokens clients prove themselves with.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use quinn::{ServerConfig, TransportConfig};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

/// A single-use session token waiting to be used.
#[derive(Debug, Clone)]
pub struct TokenGrant {
    pub expires: Instant,
    /// SHA-256 hex fingerprint of the client certificate the token is bound to. A bound token
    /// is only accepted from a connection that presented that certificate, so it is useless
    /// to anyone who learns it without also holding the client's private key.
    pub client_fp: Option<String>,
    /// For a client making a lost connection again: refused if another client has the display
    /// by then, since nobody asked to take it back from there.
    pub reconnect: bool,
}

/// Single-use session tokens waiting to be used, by token.
pub type TokenMap = Arc<Mutex<HashMap<String, TokenGrant>>>;

/// Holds the ephemeral TLS certificate fingerprint and single-use expiring session tokens.
pub struct EphemeralCredentials {
    pub server_config: ServerConfig,
    pub cert_sha256_hex: String,
    pub valid_tokens: TokenMap,
}

impl EphemeralCredentials {
    /// Add a newly minted single-use session token with the given TTL, optionally bound to
    /// a client certificate fingerprint.
    pub fn add_token(
        &self,
        token: String,
        ttl: Duration,
        client_fp: Option<String>,
        reconnect: bool,
    ) {
        let now = Instant::now();
        if let Ok(mut map) = self.valid_tokens.lock() {
            map.retain(|_, grant| grant.expires > now);
            map.insert(
                token,
                TokenGrant {
                    expires: now + ttl,
                    client_fp: client_fp.map(|fp| fp.to_ascii_lowercase()),
                    reconnect,
                },
            );
        }
    }
}

/// Consume a single-use session token, returning it only if it existed, was not expired,
/// and, when bound to a client certificate, `presented_fp` is that certificate's fingerprint.
/// A token presented with the wrong certificate stays valid, so whoever tried it cannot keep
/// the client it was minted for from using it.
pub(super) fn consume_token(
    valid_tokens: &Mutex<HashMap<String, TokenGrant>>,
    token: &str,
    presented_fp: Option<&str>,
) -> Option<TokenGrant> {
    let now = Instant::now();
    let mut map = valid_tokens.lock().ok()?;
    map.retain(|_, grant| grant.expires > now);
    if let Some(bound) = &map.get(token)?.client_fp {
        if presented_fp != Some(bound.as_str()) {
            return None;
        }
    }
    map.remove(token)
}

/// Asks every client for a certificate without requiring one, and accepts any certificate
/// whose handshake signature checks out: it is the client's proof that it holds the key
/// whose fingerprint a token may be bound to. Which certificates are acceptable is decided
/// per token by [`consume_token`], not here.
#[derive(Debug)]
struct AnyClientCertVerifier {
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl rustls::server::danger::ClientCertVerifier for AnyClientCertVerifier {
    fn client_auth_mandatory(&self) -> bool {
        false
    }

    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::server::danger::ClientCertVerified, rustls::Error> {
        Ok(rustls::server::danger::ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.supported.supported_schemes()
    }
}

/// SHA-256 hex fingerprint of the certificate the peer of `conn` presented, if any.
pub(super) fn peer_cert_fingerprint(conn: &quinn::Connection) -> Option<String> {
    let identity = conn.peer_identity()?;
    let certs = identity.downcast::<Vec<CertificateDer<'static>>>().ok()?;
    certs
        .first()
        .map(|cert| hex_encode(&sha256_bytes(cert.as_ref())))
}

/// Generate a self-signed TLS 1.3 certificate and ephemeral session token.
pub fn generate_ephemeral_credentials(
    initial_token: String,
    initial_ttl: Duration,
) -> Result<EphemeralCredentials> {
    let cert = rcgen::generate_simple_self_signed(vec!["shakkei.local".to_string()])
        .context("failed to generate self-signed TLS certificate")?;
    let cert_der = CertificateDer::from(cert.cert);
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()));

    let digest = sha256_bytes(cert_der.as_ref());
    let cert_sha256_hex = hex_encode(&digest);

    let client_verifier = Arc::new(AnyClientCertVerifier {
        supported: rustls::crypto::ring::default_provider().signature_verification_algorithms,
    });
    let mut rustls_config = rustls::ServerConfig::builder()
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(vec![cert_der], key_der)
        .context("failed to build rustls ServerConfig")?;
    rustls_config.alpn_protocols = vec![b"shakkei/1".to_vec()];

    let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(rustls_config)
        .context("failed to create QUIC server crypto config")?;
    let mut server_config = ServerConfig::with_crypto(Arc::new(quic_crypto));
    let mut transport = TransportConfig::default();
    transport.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
    transport.keep_alive_interval(Some(Duration::from_secs(3)));
    if let Ok(idle) = Duration::from_secs(10).try_into() {
        transport.max_idle_timeout(Some(idle));
    }
    // Raised once the peer authenticates (see `handle_connection`).
    transport.receive_window(PRE_AUTH_RECEIVE_WINDOW.into());
    // Keep QUIC's connection-wide send_window generous (4 MiB) so video frames (bounded
    // by the limits in `video::pacing`) never block priority-100 Opus audio or priority-50 control
    // writes from entering Quinn's strict-priority packet scheduler.
    transport.send_window(4 * 1024 * 1024);
    transport.datagram_receive_buffer_size(Some(256 * 1024));
    transport.datagram_send_buffer_size(64 * 1024);
    transport.max_concurrent_bidi_streams(PRE_AUTH_BIDI_STREAMS.into());
    transport.max_concurrent_uni_streams(0u32.into());
    server_config.transport_config(Arc::new(transport));

    let mut tokens = HashMap::new();
    tokens.insert(
        initial_token,
        TokenGrant {
            expires: Instant::now() + initial_ttl,
            client_fp: None,
            reconnect: false,
        },
    );

    Ok(EphemeralCredentials {
        server_config,
        cert_sha256_hex,
        valid_tokens: Arc::new(Mutex::new(tokens)),
    })
}

/// Flow control for a connection until it authenticates: room for the control stream
/// and its `AuthRequest` only, so an unauthenticated peer cannot make the server buffer
/// data on streams it never reads.
const PRE_AUTH_RECEIVE_WINDOW: u32 = 64 * 1024;

const PRE_AUTH_BIDI_STREAMS: u32 = 1;

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant(expires: Instant, client_fp: Option<&str>) -> TokenGrant {
        TokenGrant {
            expires,
            client_fp: client_fp.map(str::to_string),
            reconnect: false,
        }
    }

    #[test]
    fn single_use_and_expiring_tokens() {
        let map = Mutex::new(HashMap::new());
        {
            let mut guard = map.lock().unwrap();
            let later = Instant::now() + Duration::from_secs(60);
            guard.insert("valid".to_string(), grant(later, None));
            guard.insert(
                "expired".to_string(),
                grant(Instant::now() - Duration::from_secs(1), None),
            );
        }

        // First use of valid token succeeds; second use fails (single-use). An unbound token
        // does not care whether a client certificate was presented.
        assert!(consume_token(&map, "valid", Some("ab")).is_some());
        assert!(consume_token(&map, "valid", None).is_none());

        // Expired token is rejected and pruned.
        assert!(consume_token(&map, "expired", None).is_none());
        assert!(consume_token(&map, "nonexistent", None).is_none());
        assert!(map.lock().unwrap().is_empty());
    }

    #[test]
    fn bound_tokens_need_the_bound_certificate() {
        let map = Mutex::new(HashMap::new());
        let later = Instant::now() + Duration::from_secs(60);
        map.lock()
            .unwrap()
            .insert("bound".to_string(), grant(later, Some("aa")));

        // Wrong or missing certificate: rejected, and the token stays usable.
        assert!(consume_token(&map, "bound", None).is_none());
        assert!(consume_token(&map, "bound", Some("bb")).is_none());
        assert!(consume_token(&map, "bound", Some("aa")).is_some());
        assert!(consume_token(&map, "bound", Some("aa")).is_none());
    }
}
