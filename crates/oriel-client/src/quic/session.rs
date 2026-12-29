//! Runs a session on a connection: what the server sends goes to the UI thread, the notifications
//! and the sound, and theirs to the server.

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Result;
use oriel_proto::desktop::IdleInhibit;
use oriel_proto::rate_limit::RateLimiter;
use oriel_proto::{
    read_control_message, read_stream_header, write_control_message, ControlMessage, StreamHeader,
    WindowId,
};
use tokio::sync::{mpsc, oneshot};
use tracing::{info, warn};

use crate::video::{self, FrameShape, Viewer};
use crate::window::{ActiveCursor, ClientUiEvent, CursorImage, UiSender};

use super::connect::{closed_as_superseded, connect_and_auth, Connected, SessionTakenOver};
use super::offers::spawn_clipboard_applier;
use super::sound::{
    play_app_stream, play_stream, spawn_audio_datagram_reader, AudioSinkMap, Microphone,
};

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
    ctrl_rx: mpsc::UnboundedReceiver<ControlMessage>,
    detached_tx: Option<mpsc::UnboundedSender<(WindowId, bool)>>,
) -> Result<()> {
    // Forget the connection's cancelled and paused files however this returns.
    let _forget_transfers = oriel_proto::transfers::ConnectionGuard::new(conn.stable_id());

    // Per-stream tasks live in `JoinSet`s owned by their accept loops, so aborting an accept
    // loop on shutdown also aborts every stream it spawned (the runtime may be shared with
    // other connections and outlive this one).

    // Serves the server's reads of files this client put on the clipboard.
    let transfer_limiter = Arc::new(RateLimiter::default());
    let xfer_task = crate::xfer::spawn_stream_acceptor(conn.clone(), Arc::clone(&transfer_limiter));

    // Clipboard updates from the server, applied in order: a file offer takes a moment to
    // set up (the first one mounts the transfer filesystem), and text copied after it must
    // not be overtaken.
    let (clipboard_tx, clipboard_task) = spawn_clipboard_applier(conn.clone(), ui_tx.clone());

    // Task: query and monitor local desktop settings (`color-scheme`, titlebar `button-layout`)
    // and forward changes to the server.
    let (theme_tx, theme_rx) = mpsc::unbounded_channel::<ControlMessage>();
    let color_scheme_task = tokio::spawn(crate::desktop_settings::watch(theme_tx));

    // Remote apps' desktop notifications, shown with the local notification service.
    let (notify_reply_tx, notify_reply_rx) = mpsc::unbounded_channel::<ControlMessage>();
    // The tray items and media players of remote apps, shown on the local session bus, and
    // their requests to keep the screen on, made of the local desktop.
    let desktop_tx = oriel_desktop::local::spawn(
        notify_reply_tx.clone(),
        Arc::new(crate::icon::decode_icon_rgba),
    );
    let notify_tx = crate::notify::spawn_notification_bridge(notify_reply_tx);

    // Per-window decoded video frame acknowledgments for end-to-end in-flight frame pacing.
    let (frame_ack_tx, frame_ack_rx) = mpsc::unbounded_channel::<ControlMessage>();

    let (ctrl_closed_tx, mut ctrl_closed_rx) = oneshot::channel::<()>();
    let conn_id = conn.stable_id();
    let writer_task = {
        let transfer_limiter = Arc::clone(&transfer_limiter);
        let from = [ctrl_rx, theme_rx, notify_reply_rx, frame_ack_rx];
        tokio::spawn(async move {
            write_messages(&mut send, conn_id, from, &transfer_limiter).await;
            let _ = ctrl_closed_tx.send(());
        })
    };

    // Task: accept per-window video and audio playback unidirectional streams,
    // plus unreliable QUIC audio datagrams (zero head-of-line blocking).
    let audio_sinks: AudioSinkMap =
        Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let audio_dgram_task = spawn_audio_datagram_reader(conn.clone(), Arc::clone(&audio_sinks));
    let viewer = Viewer::new(ui_tx.clone(), frame_ack_tx);
    let uni_task = spawn_uni_stream_acceptor(conn.clone(), viewer.clone(), audio_sinks);

    // Read server control events and dispatch to Wayland UI thread.
    let mut popups = video::Popups::new(viewer, selected_codec);
    let mut microphone = Microphone::new(conn.clone(), enable_audio_bridge);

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
                () = microphone.config_changed() => {
                    microphone.restart();
                    continue;
                }
            };
            if let ControlMessage::WindowClosed { window_id } = &msg {
                popups.closed(*window_id);
            }
            match msg {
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
                msg @ (ControlMessage::ClipboardOffer { .. }
                | ControlMessage::RemoteDragStart { .. }) => {
                    let _ = clipboard_tx.send(msg);
                }
                msg @ (ControlMessage::Notification(_)
                | ControlMessage::CloseNotification { .. }) => {
                    let _ = notify_tx.send(msg);
                }
                ControlMessage::IdleInhibit(IdleInhibit::Window { window_id, active }) => {
                    let _ = ui_tx.send(ClientUiEvent::IdleInhibit { window_id, active });
                }
                msg @ (ControlMessage::Tray(_)
                | ControlMessage::Media(_)
                | ControlMessage::IdleInhibit(_)) => {
                    let _ = desktop_tx.send(msg);
                }
                ControlMessage::SetMicActive { active } => microphone.set_wanted(active),
                ControlMessage::WindowDetached {
                    window_id,
                    detached,
                } => {
                    if let Some(tx) = &detached_tx {
                        let _ = tx.send((window_id, detached));
                    }
                }
                msg => {
                    if let Some(event) = ui_event(msg) {
                        let _ = ui_tx.send(event);
                    }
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
    drop(microphone);
    audio_dgram_task.abort();
    uni_task.abort();
    if taken_over {
        info!("server session was opened by another client");
        return Err(SessionTakenOver.into());
    }
    loop_res
}

/// Send the messages of the UI thread, the desktop settings, the notifications and the video to
/// the server, until the UI's channel closes or a message cannot be sent.
async fn write_messages(
    send: &mut quinn::SendStream,
    conn_id: usize,
    [mut ui_rx, mut theme_rx, mut notify_reply_rx, mut frame_ack_rx]: [mpsc::UnboundedReceiver<ControlMessage>;
        4],
    transfer_limiter: &RateLimiter,
) {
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
            if let Err(err) = write_control_message(send, &msg).await {
                warn!(error = %err, "failed to send control message");
                break;
            }
            continue;
        }
        let msg = tokio::select! {
            m = ui_rx.recv() => match m {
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
        if let Err(err) = write_control_message(send, &msg).await {
            warn!(error = %err, "failed to send control message");
            break;
        }
    }
}

/// What the UI thread is to do for `msg`, if anything.
fn ui_event(msg: ControlMessage) -> Option<ClientUiEvent> {
    let event = match msg {
        ControlMessage::WindowCreated {
            window_id,
            title,
            app_id,
            width,
            height,
        } => ClientUiEvent::WindowCreated {
            window_id,
            title,
            app_id,
            width,
            height,
        },
        ControlMessage::PopupCreated {
            window_id,
            parent_id,
            x,
            y,
            width,
            height,
        } => ClientUiEvent::PopupCreated {
            window_id,
            parent_id,
            x,
            y,
            width,
            height,
        },
        ControlMessage::PopupRepositioned {
            window_id,
            x,
            y,
            width,
            height,
        } => ClientUiEvent::PopupRepositioned {
            window_id,
            x,
            y,
            width,
            height,
        },
        ControlMessage::StartMove { window_id } => ClientUiEvent::StartMove { window_id },
        ControlMessage::StartResize { window_id, edge } => {
            ClientUiEvent::StartResize { window_id, edge }
        }
        ControlMessage::SetMaximized {
            window_id,
            maximized,
        } => ClientUiEvent::SetMaximized {
            window_id,
            maximized,
        },
        ControlMessage::SetMinimized { window_id } => ClientUiEvent::SetMinimized { window_id },
        ControlMessage::SetFullscreen {
            window_id,
            fullscreen,
        } => ClientUiEvent::SetFullscreen {
            window_id,
            fullscreen,
        },
        ControlMessage::ShowWindowMenu { window_id, x, y } => {
            ClientUiEvent::ShowWindowMenu { window_id, x, y }
        }
        ControlMessage::WindowParent {
            window_id,
            parent_id,
            modal,
        } => ClientUiEvent::WindowParent {
            window_id,
            parent_id,
            modal,
        },
        ControlMessage::TextField { window_id, field } => {
            ClientUiEvent::TextField { window_id, field }
        }
        ControlMessage::SetDecorationMode {
            window_id,
            server_side,
        } => ClientUiEvent::SetDecorationMode {
            window_id,
            server_side,
        },
        ControlMessage::WindowClosed { window_id } => ClientUiEvent::WindowClosed { window_id },
        ControlMessage::CursorUpdate {
            window_id,
            visible,
            shape_name,
        } => {
            let cursor = ActiveCursor::named(visible, &shape_name);
            ClientUiEvent::CursorChanged { window_id, cursor }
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
            ClientUiEvent::CursorChanged { window_id, cursor }
        }
        ControlMessage::TabletToolCursorUpdate {
            tool_id,
            visible,
            shape_name,
        } => {
            let cursor = ActiveCursor::named(visible, &shape_name);
            ClientUiEvent::TabletToolCursorChanged { tool_id, cursor }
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
            ClientUiEvent::TabletToolCursorChanged { tool_id, cursor }
        }
        ControlMessage::ActivateWindow {
            window_id,
            activation_token,
        } => ClientUiEvent::ActivateWindow {
            window_id,
            activation_token,
        },
        ControlMessage::DragFinished { offer_id } => ClientUiEvent::DragFinished { offer_id },
        ControlMessage::PrimarySelectionText { text } => {
            ClientUiEvent::PrimarySelectionText { text }
        }
        ControlMessage::AppList { apps } => {
            let entries = apps
                .into_iter()
                .filter(|a| !a.icon_data.is_empty())
                .map(|a| crate::icon::AppIconEntry {
                    id: a.id,
                    name: a.name,
                    exec: a.exec,
                    icon_data: a.icon_data,
                })
                .collect();
            ClientUiEvent::AppIconsUpdated { entries }
        }
        // What a list of the server's apps would show.
        ControlMessage::AppState { .. }
        | ControlMessage::AppWindow { .. }
        | ControlMessage::SecretsStatus { .. }
        | ControlMessage::ResourceUsage(_)
        | ControlMessage::TraceStatus { .. } => return None,
        other => {
            info!(?other, "received control event from server");
            return None;
        }
    };
    Some(event)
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
