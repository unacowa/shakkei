//! A session with a display client, from its first snapshot to its end.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use quinn::VarInt;
use shakkei_proto::{
    read_control_message, read_stream_header, write_control_message, ControlMessage, StreamHeader,
    VideoCodec, CLOSE_CODE_SUPERSEDED,
};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tracing::{info, warn};

use crate::camera::VirtualCameras;
use crate::compositor::{CompositorCommand, CompositorEvent};
use crate::resync::{Resync, Step};
use crate::screen::Screens;

use super::accept::Shared;
use super::camera::receive_camera;
use super::credentials::peer_cert_fingerprint;
use super::display::take_over_display;
use super::forward::EventForwarder;
use super::inbox::{spawn_notification_reporter, Inbox};
use super::screen::receive_screen;
use super::sound::{receive_microphone, start_audio_bridge};

static NEXT_SYNC_ID: AtomicU64 = AtomicU64::new(1);

/// Ask the compositor for a snapshot. Its [`CompositorEvent::SnapshotTaken`] marker on the
/// event stream, which `resync` waits for, says when to read the answer.
fn request_snapshot(
    cmd_tx: &calloop::channel::Sender<CompositorCommand>,
    resync: &mut Resync,
) -> Result<oneshot::Receiver<Vec<CompositorEvent>>> {
    let sync_id = NEXT_SYNC_ID.fetch_add(1, Ordering::Relaxed);
    let (reply_tx, reply) = oneshot::channel();
    cmd_tx
        .send(CompositorCommand::Snapshot {
            sync_id,
            reply: reply_tx,
        })
        .map_err(|_| anyhow!("compositor is no longer running"))?;
    resync.await_snapshot(sync_id);
    Ok(reply)
}

pub(super) async fn run_display_session(
    conn: &quinn::Connection,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
    shared: &Shared,
    selected_codec: VideoCodec,
    enable_audio_bridge: bool,
    initial_scale: f64,
    transfer_limiter: Arc<shakkei_proto::rate_limit::RateLimiter>,
) -> Result<()> {
    let remote = conn.remote_address();
    let supersede_conn = conn.clone();
    let lease = take_over_display(
        &shared.display,
        remote,
        peer_cert_fingerprint(conn),
        Box::new(move || {
            supersede_conn.close(
                VarInt::from_u32(CLOSE_CODE_SUPERSEDED),
                b"session opened by another client",
            );
        }),
    )
    .await;
    if lease.superseded() || conn.close_reason().is_some() {
        // Superseded or gone while waiting for the previous client to tear down.
        return Ok(());
    }

    info!(
        %remote,
        ?selected_codec,
        enable_audio_bridge,
        initial_scale,
        "display client authenticated; starting compositor/media loop"
    );
    let cmd_tx = shared.cmd_tx.clone();
    // Subscribe only now: everything before this point is covered by the initial snapshot.
    let mut ev_rx = shared.events.subscribe();
    let _ = cmd_tx.send(CompositorCommand::SetDisplayScale {
        scale_factor: initial_scale,
    });
    let mut resync = Resync::default();
    let mut snapshot = Some(request_snapshot(&cmd_tx, &mut resync)?);

    // Start bidirectional PipeWire <-> Opus audio bridge if requested.
    let active_audio_streams = Arc::new(AtomicUsize::new(0));
    let (mut mic_active_rx, audio_bridge_guard) = if enable_audio_bridge {
        start_audio_bridge(conn, Arc::clone(&active_audio_streams))
    } else {
        (None, None)
    };

    // Dedicated control-stream reader task: `read_control_message` performs multiple
    // `read_exact` calls and is NOT cancel-safe inside `tokio::select!`. Running it in its
    // own task with a bounded channel prevents partial-frame drops and applies QUIC backpressure.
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

    // Replies produced off the event loop (e.g. the app list, whose discovery blocks), so
    // slow work never stalls event forwarding and makes the event receiver lag.
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<ControlMessage>();

    // Desktop notifications from remote apps, the ones queued while no client was connected
    // first. Dropped when the session ends, reporting what the client showed as closed.
    let notifications = shared.desktop.notifications.attach(out_tx.clone());
    // The tray of the session's apps. A click there gets the app a session token, as a click
    // on a notification does.
    let desktop_link = {
        let cmd_tx = cmd_tx.clone();
        let tokens = move |pid, local_token| {
            let (reply, token) = oneshot::channel();
            let _ = cmd_tx.send(CompositorCommand::NotificationClicked {
                pid,
                default_action: false,
                local_token,
                reply,
            });
            token
        };
        shared.desktop.attach(out_tx.clone(), Arc::new(tokens))
    };
    let camera_link = shared.cameras.attach(out_tx.clone());
    let screen_link = shared.screens.attach(out_tx.clone());
    let uni_streams = spawn_uni_stream_acceptor(
        conn.clone(),
        enable_audio_bridge,
        shared.cameras.clone(),
        shared.screens.clone(),
        out_tx.clone(),
    );
    let (notification_tx, notification_task) =
        spawn_notification_reporter(notifications.handle(), cmd_tx.clone());
    let (limits_tx, limits_rx) = watch::channel(shakkei_proto::StreamLimits::default());
    let streaming_limiter = Arc::new(shakkei_proto::rate_limit::RateLimiter::default());
    let mut fwd = EventForwarder::new(
        conn.clone(),
        selected_codec,
        shared.video_settings,
        Arc::clone(&shared.xfer_owner),
        out_tx.clone(),
        limits_rx,
        Arc::clone(&streaming_limiter),
        active_audio_streams,
    );
    let inbox = Inbox::new(
        conn.clone(),
        cmd_tx.clone(),
        out_tx,
        shared.xfer_mount.clone(),
        limits_tx,
        streaming_limiter,
        transfer_limiter,
        notification_tx,
        desktop_link,
        camera_link,
        screen_link,
    );

    // Bridge compositor events -> QUIC control/video streams and QUIC control messages -> compositor.
    let loop_res: Result<()> = async {
    loop {
        tokio::select! {
            Some(active) = async {
                match mic_active_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                write_control_message(&mut send, &ControlMessage::SetMicActive { active }).await?;
            }
            Some(msg) = out_rx.recv() => {
                write_control_message(&mut send, &msg).await?;
            }
            ev = ev_rx.recv() => {
                match ev.map(|ev| resync.take(ev)) {
                    Ok(Step::Forward(ev)) => fwd.forward(&mut send, ev).await?,
                    Ok(Step::Wait) => {}
                    Ok(Step::Snapshot) => {
                        let Some(reply) = snapshot.take() else {
                            continue;
                        };
                        let events = reply
                            .await
                            .context("compositor dropped a snapshot request")?;
                        let (events, requests) = resync.finish(events);
                        fwd.apply_snapshot(&mut send, events).await?;
                        for ev in requests {
                            fwd.forward(&mut send, ev).await?;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        // Dropped events may include windows or programs that opened or
                        // closed; prune orphaned frame slots and resync from a snapshot.
                        warn!(skipped, "compositor event receiver lagged; resyncing client");
                        shared.events.prune_orphaned_frames();
                        snapshot = Some(request_snapshot(&cmd_tx, &mut resync)?);
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            msg = ctrl_in_rx.recv() => match msg {
                Some(msg) => inbox.handle(msg?, &mut fwd, &mut send).await?,
                None => break,
            },
        }
    }
    Ok(())
    }
    .await;

    // Stop sending notifications here first: ones posted from now on wait for the next client.
    drop(inbox);
    notification_task.abort();
    drop(notifications);

    // Tear down before releasing the slot, so a client taking over never overlaps with
    // this one's input or audio bridge.
    drop(ev_rx);
    ctrl_reader_task.abort();
    uni_streams.abort();
    fwd.shutdown();
    let _ = cmd_tx.send(CompositorCommand::ReleaseInput);
    drop(audio_bridge_guard);
    let superseded = lease.superseded();
    if conn.close_reason().is_none() {
        conn.close(0u32.into(), b"session ended");
    }
    drop(lease);
    tokio::task::spawn_blocking(shakkei_proto::heap::trim);

    if superseded {
        info!(%remote, "display client disconnected: session taken over by another client");
        return Ok(());
    }
    loop_res
}

/// Accept the client's streams, its microphone, cameras and screens, and serve each in a task of
/// its own until the connection closes.
fn spawn_uni_stream_acceptor(
    conn: quinn::Connection,
    enable_audio_bridge: bool,
    cameras: VirtualCameras,
    screens: Screens,
    to_client: mpsc::UnboundedSender<ControlMessage>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok(mut stream) = conn.accept_uni().await {
            let (cameras, to_client) = (cameras.clone(), to_client.clone());
            let screens = screens.clone();
            tokio::spawn(async move {
                match read_stream_header(&mut stream).await {
                    Ok(StreamHeader::AudioCapture) if enable_audio_bridge => {
                        receive_microphone(stream).await;
                    }
                    Ok(StreamHeader::Camera { id, mode }) => {
                        receive_camera(stream, id, mode, cameras, to_client).await;
                    }
                    Ok(StreamHeader::Screen { id }) => receive_screen(stream, id, screens).await,
                    Ok(other) => warn!(?other, "unexpected uni stream from client"),
                    Err(err) => warn!(error = %err, "failed to read client uni stream header"),
                }
            });
        }
    })
}
