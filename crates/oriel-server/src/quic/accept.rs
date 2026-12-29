//! Accepts connections and lets in those that authenticate.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use oriel_proto::xfer::XferOwner;
use oriel_proto::xfer_fuse::XferMount;
use oriel_proto::{
    read_control_message_max, read_protocol_preamble, write_control_message, ClientRole,
    ControlMessage, PeerProtocol, VideoCodec, WindowId, AUTH_REASON_TAKEN,
    CLOSE_CODE_PROTOCOL_MISMATCH, MAX_AUTH_FRAME_BYTES, PROTOCOL_VERSION,
};
use quinn::{Endpoint, VarInt};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::compositor::{CompositorCommand, CompositorEvent, CompositorHandle};

use super::bus::EventBus;
use super::credentials::{consume_token, peer_cert_fingerprint, EphemeralCredentials, TokenMap};
use super::display::{taken_by_another, DisplaySlot};
use super::offers::spawn_bidi_stream_acceptor;
use super::pending::{Admission, AuthLimits, PendingAuth, PendingCounts};
use super::session::run_display_session;

/// What authenticated connections get: quinn's defaults.
const RECEIVE_WINDOW: VarInt = VarInt::MAX;

const MAX_STREAMS: u32 = 100;

/// State shared by every connection to this server.
pub(super) struct Shared {
    valid_tokens: TokenMap,
    /// Connections that have not authenticated yet (see [`PendingAuth`]).
    pending_auth: Arc<std::sync::Mutex<PendingCounts>>,
    auth_limits: AuthLimits,
    pub(super) cmd_tx: calloop::channel::Sender<CompositorCommand>,
    pub(super) events: Arc<EventBus>,
    pub(super) display: Arc<Mutex<DisplaySlot>>,
    /// Files this server offered on the clipboard, served to the display client.
    pub(super) xfer_owner: Arc<XferOwner>,
    /// Where files offered by the display client are presented; `None` without FUSE.
    pub(super) xfer_mount: Option<Arc<XferMount>>,
    /// Optional Oriel-hosted secrets daemon on the host user bus.
    pub(super) wallet: Arc<crate::wallet::WalletManager>,
    pub(super) desktop: oriel_desktop::Desktop,
    /// GUI windows currently detached from the display client; remembered across
    /// disconnects/reconnects until reattached or closed.
    pub(super) detached_windows: Arc<std::sync::Mutex<HashSet<WindowId>>>,
}

/// Handle incoming authenticated client sessions on an endpoint from [`bind_endpoint`].
pub async fn run_server(
    endpoint: Endpoint,
    creds: EphemeralCredentials,
    comp_handle: CompositorHandle,
    event_rx: mpsc::UnboundedReceiver<CompositorEvent>,
    xfer_mount: Option<Arc<XferMount>>,
    wallet: Arc<crate::wallet::WalletManager>,
    desktop: oriel_desktop::Desktop,
) -> Result<()> {
    run_server_with_limits(
        endpoint,
        creds,
        comp_handle,
        event_rx,
        xfer_mount,
        wallet,
        desktop,
        AuthLimits::default(),
    )
    .await
}

/// [`run_server`] with the given limits on unauthenticated peers.
pub async fn run_server_with_limits(
    endpoint: Endpoint,
    creds: EphemeralCredentials,
    comp_handle: CompositorHandle,
    mut event_rx: mpsc::UnboundedReceiver<CompositorEvent>,
    xfer_mount: Option<Arc<XferMount>>,
    wallet: Arc<crate::wallet::WalletManager>,
    desktop: oriel_desktop::Desktop,
    auth_limits: AuthLimits,
) -> Result<()> {
    let actual_addr = endpoint
        .local_addr()
        .context("failed to read the bound QUIC address")?;

    // The connect URI carries a session token, so it is never written to the
    // server's own output; `oriel-server attach` mints one on request.
    info!(%actual_addr, cert_sha256 = %creds.cert_sha256_hex, "Oriel server listening");

    let event_bus = EventBus::new(256);
    let bus_for_drain = Arc::clone(&event_bus);
    tokio::spawn(async move {
        while let Some(ev) = event_rx.recv().await {
            bus_for_drain.publish(ev);
        }
    });

    let shared = Arc::new(Shared {
        valid_tokens: Arc::clone(&creds.valid_tokens),
        pending_auth: Arc::default(),
        auth_limits,
        cmd_tx: comp_handle.cmd_tx.clone(),
        events: event_bus,
        display: Arc::new(Mutex::new(DisplaySlot::default())),
        xfer_owner: Arc::new(XferOwner::new()),
        xfer_mount,
        wallet,
        desktop,
        detached_windows: Arc::default(),
    });
    while let Some(incoming) = endpoint.accept().await {
        let pending = match PendingAuth::admit(&shared.pending_auth, &shared.auth_limits, &incoming)
        {
            Admission::Admit(pending) => pending,
            Admission::Retry => {
                // Validated means it answered a Retry already, so this always succeeds.
                let _ = incoming.retry();
                continue;
            }
            Admission::Refuse => {
                debug!(remote = %incoming.remote_address(), "too many unauthenticated connections from this source; refusing");
                incoming.refuse();
                continue;
            }
        };
        let shared = Arc::clone(&shared);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(incoming, pending, shared).await {
                warn!(error = %err, "client connection ended with error");
            }
        });
    }

    Ok(())
}

/// A connection that has authenticated, from [`authenticate`].
struct Authenticated {
    conn: quinn::Connection,
    send: quinn::SendStream,
    recv: quinn::RecvStream,
    /// Forgets the connection's cancelled and paused files when it goes.
    _forget_transfers: oriel_proto::transfers::ConnectionGuard,
    supported_codecs: Vec<VideoCodec>,
    enable_audio_bridge: bool,
    initial_scale: f64,
    start_detached: bool,
}

async fn handle_connection(
    incoming: quinn::Incoming,
    mut pending: PendingAuth,
    shared: Arc<Shared>,
) -> Result<()> {
    let remote = incoming.remote_address();
    let mut evicted = std::pin::pin!(pending.evicted());
    let authenticated = tokio::select! {
        // Once `authenticate` is done the token is spent: it wins any tie.
        biased;
        res = authenticate(incoming, &shared) => res?,
        () = &mut evicted => {
            debug!(%remote, "unauthenticated connection evicted for a newer one");
            return Ok(());
        }
    };
    let Some(Authenticated {
        conn,
        mut send,
        recv,
        _forget_transfers,
        supported_codecs,
        enable_audio_bridge,
        initial_scale,
        start_detached,
    }) = authenticated
    else {
        return Ok(());
    };
    // Authenticated: no longer counts against the limit for unauthenticated peers.
    drop(pending);
    conn.set_receive_window(RECEIVE_WINDOW);
    conn.set_max_concurrent_bi_streams(MAX_STREAMS.into());
    conn.set_max_concurrent_uni_streams(MAX_STREAMS.into());

    let selected_codec = if supported_codecs.contains(&VideoCodec::SmartTile) {
        VideoCodec::SmartTile
    } else {
        supported_codecs
            .first()
            .copied()
            .unwrap_or(VideoCodec::Lz4Delta)
    };

    write_control_message(
        &mut send,
        &ControlMessage::AuthResponse {
            accepted: true,
            reason: None,
            selected_codec,
        },
    )
    .await?;

    let transfer_limiter = Arc::new(oriel_proto::rate_limit::RateLimiter::default());
    let bidi_streams = spawn_bidi_stream_acceptor(
        conn.clone(),
        Arc::clone(&shared.xfer_owner),
        shared.cmd_tx.clone(),
        Arc::clone(&transfer_limiter),
    );
    let res = run_display_session(
        &conn,
        send,
        recv,
        &shared,
        selected_codec,
        enable_audio_bridge,
        initial_scale,
        start_detached,
        transfer_limiter,
    )
    .await;
    bidi_streams.abort();
    res
}

/// The unauthenticated part of a connection: handshake, preamble and `AuthRequest`, each
/// within the peer's auth deadline. `None` when the peer was turned away.
async fn authenticate(incoming: quinn::Incoming, shared: &Shared) -> Result<Option<Authenticated>> {
    let timeout = shared.auth_limits.timeout;
    let deadline = tokio::time::Instant::now() + timeout;
    let before_deadline =
        |what: &'static str| move |_| anyhow!("peer did not {what} within {timeout:?}");
    let conn = tokio::time::timeout_at(deadline, incoming)
        .await
        .map_err(before_deadline("finish the QUIC handshake"))?
        .context("QUIC handshake failed")?;
    // Forget the connection's cancelled and paused files however this returns.
    let forget_transfers = oriel_proto::transfers::ConnectionGuard::new(conn.stable_id());
    let remote = conn.remote_address();
    info!(%remote, "QUIC peer connected");
    let timed_out = |err: anyhow::Error| {
        conn.close(VarInt::from_u32(0), b"authentication timed out");
        err
    };

    let (mut send, mut recv) = tokio::time::timeout_at(deadline, conn.accept_bi())
        .await
        .map_err(before_deadline("open the control stream"))
        .map_err(timed_out)?
        .context("failed to accept control stream")?;
    // Match the client's control stream priority so interactive events and acks beat video bursts.
    let _ = send.set_priority(50);

    // The preamble's layout is independent of the message encoding, so a client of any
    // version can be told about a mismatch through the QUIC close reason.
    let preamble = tokio::time::timeout_at(deadline, read_protocol_preamble(&mut recv))
        .await
        .map_err(before_deadline("send the protocol preamble"))
        .map_err(timed_out)??;
    let mismatch = match preamble {
        PeerProtocol::Version(PROTOCOL_VERSION) => None,
        PeerProtocol::Version(v) => Some(format!(
            "unsupported protocol version {v} (server speaks {PROTOCOL_VERSION})"
        )),
        PeerProtocol::Legacy => Some(format!(
            "client uses a protocol older than version 9 (server speaks {PROTOCOL_VERSION}); \
             update the client"
        )),
    };
    if let Some(reason) = mismatch {
        warn!(%remote, %reason, "rejecting client");
        conn.close(
            VarInt::from_u32(CLOSE_CODE_PROTOCOL_MISMATCH),
            reason.as_bytes(),
        );
        return Ok(None);
    }

    let auth_msg = tokio::time::timeout_at(
        deadline,
        read_control_message_max(&mut recv, MAX_AUTH_FRAME_BYTES),
    )
    .await
    .map_err(before_deadline("authenticate"))
    .map_err(timed_out)??
    .context("control stream closed before AuthRequest")?;

    let (token, supported_codecs, enable_audio_bridge, initial_scale, start_detached) =
        match auth_msg {
            ControlMessage::AuthRequest {
                token,
                role: ClientRole::Display,
                supported_codecs,
                enable_audio_bridge,
                initial_scale,
                start_detached,
            } => (
                token,
                supported_codecs,
                enable_audio_bridge,
                initial_scale,
                start_detached,
            ),
            other => {
                warn!(?other, "unexpected initial control message");
                return Ok(None);
            }
        };

    let client_fp = peer_cert_fingerprint(&conn);
    let refusal = match consume_token(&shared.valid_tokens, &token, client_fp.as_deref()) {
        None => Some("invalid or expired session token"),
        Some(grant) if grant.reconnect && taken_by_another(&shared.display, &client_fp) => {
            Some(AUTH_REASON_TAKEN)
        }
        Some(_) => None,
    };
    if let Some(reason) = refusal {
        if let Err(err) = reject_auth(&mut send, reason.into()).await {
            let stalled = err.downcast_ref::<tokio::time::error::Elapsed>().is_some();
            return Err(if stalled { timed_out(err) } else { err });
        }
        return Ok(None);
    }
    // Nothing may be awaited from here on: the token is spent, so the caller must not be
    // able to cancel this future (see `handle_connection`) after this point.
    Ok(Some(Authenticated {
        conn,
        send,
        recv,
        _forget_transfers: forget_transfers,
        supported_codecs,
        enable_audio_bridge,
        initial_scale,
        start_detached,
    }))
}

/// How long to wait for the client to acknowledge an authentication rejection.
const REJECT_DELIVERY_TIMEOUT: Duration = Duration::from_secs(2);

/// Each step has its own budget rather than the auth deadline, so a late but honest client
/// still learns why; a peer that never grants flow-control credit for the rejection cannot
/// hold its slot past it either.
async fn reject_auth(send: &mut quinn::SendStream, reason: String) -> Result<()> {
    let rejection = ControlMessage::AuthResponse {
        accepted: false,
        reason: Some(reason),
        selected_codec: VideoCodec::Lz4Delta,
    };
    tokio::time::timeout(
        REJECT_DELIVERY_TIMEOUT,
        write_control_message(send, &rejection),
    )
    .await
    .map_err(|elapsed| {
        anyhow::Error::new(elapsed).context(format!(
            "peer did not take the rejection within {REJECT_DELIVERY_TIMEOUT:?}"
        ))
    })??;
    // The caller drops the connection next, which discards unacknowledged stream data;
    // wait until the client has the rejection so it can show the reason.
    let _ = send.finish();
    let _ = tokio::time::timeout(REJECT_DELIVERY_TIMEOUT, send.stopped()).await;
    Ok(())
}
