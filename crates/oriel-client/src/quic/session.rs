//! Runs a session on a connection: what the server sends goes to the UI thread, the notifications
//! and the sound, and theirs to the server.

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Result;
use oriel_proto::{
    read_control_message, read_stream_header, write_audio_packet, write_control_message,
    write_stream_header, AudioPacketHeader, ControlMessage, StreamHeader, WindowId,
};
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::audio::start_mic_capture;
use crate::video::{self, FrameShape, Viewer};
use crate::window::{ActiveCursor, ClientUiEvent, CursorImage, UiSender};

use super::connect::{closed_as_superseded, connect_and_auth, Connected, SessionTakenOver};
use super::offers::spawn_clipboard_applier;
use super::sound::{play_app_stream, play_stream, spawn_audio_datagram_reader, AudioSinkMap};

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
