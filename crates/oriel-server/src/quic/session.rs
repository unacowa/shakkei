//! A session with a display client, from its first snapshot to its end.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use oriel_proto::selection::ReceivedClipboard;
use oriel_proto::xfer::OfferSlot;
use oriel_proto::{
    read_control_message, write_control_message, ControlMessage, VideoCodec, CLOSE_CODE_SUPERSEDED,
};
use quinn::VarInt;
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tracing::{debug, info, warn};

use crate::compositor::{CompositorCommand, CompositorEvent};
use crate::resync::{Resync, Step};

use super::accept::Shared;
use super::credentials::peer_cert_fingerprint;
use super::display::take_over_display;
use super::forward::EventForwarder;
use super::offers::selection_fetcher;
use super::sound::start_audio_bridge;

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

/// Report the client's notification closes and actions to the session's apps, in the order
/// the client sent them (see [`crate::notifications::ClientHandle`]). A click with a local
/// activation token first gets the compositor's session token for the app; the next
/// message waits for it, so the close that usually follows a click cannot overtake it.
fn spawn_notification_reporter(
    notifications: crate::notifications::ClientHandle,
    cmd_tx: calloop::channel::Sender<CompositorCommand>,
) -> (
    mpsc::UnboundedSender<ControlMessage>,
    tokio::task::JoinHandle<()>,
) {
    const TOKEN_TIMEOUT: Duration = Duration::from_secs(2);
    let (tx, mut rx) = mpsc::unbounded_channel::<ControlMessage>();
    let task = tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            match msg {
                ControlMessage::NotificationClosed { id, reason } => {
                    notifications.closed(id, reason);
                }
                ControlMessage::NotificationAction {
                    id,
                    action_key,
                    activation_token,
                } => {
                    let Some(pid) = notifications.owner(id, &action_key) else {
                        continue;
                    };
                    let session_token = match activation_token {
                        Some(local_token) => {
                            let (reply, token) = oneshot::channel();
                            let _ = cmd_tx.send(CompositorCommand::NotificationClicked {
                                pid,
                                default_action: action_key == "default",
                                local_token,
                                reply,
                            });
                            tokio::time::timeout(TOKEN_TIMEOUT, token)
                                .await
                                .ok()
                                .and_then(Result::ok)
                        }
                        None => None,
                    };
                    notifications.invoked(id, action_key, session_token.clone());
                    if let Some(session_token) = session_token {
                        // The app has been told now; give it time to activate a window.
                        let _ = cmd_tx
                            .send(CompositorCommand::NotificationActionDelivered { session_token });
                    }
                }
                _ => {}
            }
        }
    });
    (tx, task)
}

pub(super) async fn run_display_session(
    conn: &quinn::Connection,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
    shared: &Shared,
    selected_codec: VideoCodec,
    enable_audio_bridge: bool,
    initial_scale: f64,
    start_detached: bool,
    transfer_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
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

    // Serialize and coalesce each client-synced desktop setting onto its own worker so
    // bursts cannot spawn unbounded blocking tasks or apply out of order.
    let color_scheme_tx = spawn_latest_applier(crate::session::apply_color_scheme);
    let button_layout_tx = spawn_latest_applier(|layout: Option<String>| {
        crate::session::apply_button_layout(layout.as_deref())
    });
    let accent_color_tx = spawn_latest_applier(crate::session::apply_accent_color);
    let contrast_tx = spawn_latest_applier(crate::session::apply_contrast);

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
    let (notification_tx, notification_task) =
        spawn_notification_reporter(notifications.handle(), cmd_tx.clone());
    let wallet_status_task = {
        let mut wallet_rx = shared.wallet.subscribe();
        let out_tx = out_tx.clone();
        tokio::spawn(async move {
            loop {
                let snap = wallet_rx.borrow_and_update().clone();
                if out_tx
                    .send(ControlMessage::SecretsStatus {
                        state: snap.state,
                        error: snap.error,
                    })
                    .is_err()
                {
                    break;
                }
                if wallet_rx.changed().await.is_err() {
                    break;
                }
            }
        })
    };
    let (limits_tx, limits_rx) = watch::channel(oriel_proto::StreamLimits::default());
    let streaming_limiter = Arc::new(oriel_proto::rate_limit::RateLimiter::default());
    let mut fwd = EventForwarder::new(
        conn.clone(),
        selected_codec,
        Arc::clone(&shared.xfer_owner),
        out_tx.clone(),
        Arc::clone(&shared.detached_windows),
        start_detached,
        limits_rx,
        Arc::clone(&streaming_limiter),
        active_audio_streams,
    );

    // Bridge compositor events -> QUIC control/video streams and QUIC control messages -> compositor.
    let mut client_enabled_tracing = false;
    let loop_res: Result<()> = async {
    loop {
        let next_popup_refresh = fwd.next_popup_refresh();

        tokio::select! {
            Some(wid) = async {
                match next_popup_refresh {
                    Some((wid, wait)) => {
                        if !wait.is_zero() {
                            tokio::time::sleep(wait).await;
                        }
                        Some(wid)
                    }
                    None => std::future::pending().await,
                }
            } => {
                fwd.send_popup_lossless_refresh(&mut send, wid).await?;
            }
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
            msg = ctrl_in_rx.recv() => {
                let msg = match msg {
                    Some(Ok(m)) => Some(m),
                    Some(Err(err)) => return Err(err),
                    None => None,
                };
                match msg {
                    Some(ControlMessage::WindowConfigured {
                        window_id,
                        width,
                        height,
                        scale_factor,
                        maximized,
                        fullscreen,
                        activated,
                        tiled,
                        resizing,
                    }) => {
                        fwd.set_window_resizing(window_id, resizing);
                        let _ = cmd_tx.send(CompositorCommand::ConfigureWindow {
                            window_id,
                            width,
                            height,
                            scale_factor,
                            maximized,
                            fullscreen,
                            activated,
                            tiled,
                            resizing,
                        });
                    }
                    Some(ControlMessage::DisplayScale { scale_factor }) => {
                        let _ = cmd_tx.send(CompositorCommand::SetDisplayScale { scale_factor });
                    }
                    Some(ControlMessage::UserIdle { idle }) => {
                        let _ = cmd_tx.send(CompositorCommand::SetUserIdle { idle });
                    }
                    Some(ControlMessage::ServerDownscale { enabled }) => {
                        let _ = cmd_tx.send(CompositorCommand::SetServerDownscale { enabled });
                    }
                    Some(ControlMessage::StreamLimits(raw)) => {
                        let limits = raw.sanitized();
                        streaming_limiter.set_rate_bps(limits.streaming_bps);
                        transfer_limiter.set_rate_bps(limits.transfer_bps);
                        let _ = limits_tx.send(limits);
                    }
                    Some(ControlMessage::WindowClosed { window_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::CloseWindow { window_id });
                    }
                    Some(ControlMessage::ClipboardOffer { offer_id, mimes, text, files }) => {
                        let files = files.and_then(|f| match &shared.xfer_mount {
                            Some(mount) => {
                                let paths = mount.add_offer(conn.clone(), OfferSlot::Clipboard, f.offer_id, f.roots);
                                (!paths.is_empty()).then_some(paths)
                            }
                            None => {
                                debug!("ignoring clipboard files: no transfer mount");
                                None
                            }
                        });
                        debug!(?mimes, text = text.as_ref().map(String::len), files = files.as_ref().map(Vec::len), "client clipboard changed");
                        if files.is_some() || text.is_some() || !mimes.is_empty() {
                            let clip = ReceivedClipboard { offer_id, mimes, text, files };
                            let fetch = selection_fetcher(conn.clone());
                            let _ = cmd_tx.send(CompositorCommand::SetClipboard { clip, fetch });
                        }
                    }
                    Some(ControlMessage::PrimarySelectionOffer { offer_id, mime }) => {
                        let clip = ReceivedClipboard { offer_id, mimes: vec![mime], text: None, files: None };
                        let fetch = selection_fetcher(conn.clone());
                        let _ = cmd_tx.send(CompositorCommand::SetPrimarySelection { clip, fetch });
                    }
                    Some(ControlMessage::DragEnter { window_id, x, y, offer_id, mimes, files }) => {
                        let files = files.and_then(|f| {
                            let mount = shared.xfer_mount.as_ref()?;
                            let paths = mount.add_offer(conn.clone(), OfferSlot::Drag, f.offer_id, f.roots);
                            (!paths.is_empty()).then_some(paths)
                        });
                        if files.is_some() || !mimes.is_empty() {
                            let clip = ReceivedClipboard { offer_id, mimes, text: None, files };
                            let fetch = selection_fetcher(conn.clone());
                            let _ = cmd_tx.send(CompositorCommand::DragStart { window_id, x, y, clip, fetch });
                        }
                    }
                    Some(ControlMessage::DragMotion { window_id, x, y }) => {
                        let _ = cmd_tx.send(CompositorCommand::DragMotion { window_id, x, y });
                    }
                    Some(ControlMessage::DragLeave) => {
                        let _ = cmd_tx.send(CompositorCommand::DragLeave);
                    }
                    Some(ControlMessage::DragDrop) => {
                        let _ = cmd_tx.send(CompositorCommand::DragDrop);
                    }
                    Some(ControlMessage::RemoteDragLeave) => {
                        let _ = cmd_tx.send(CompositorCommand::OutgoingDragLeave);
                    }
                    Some(ControlMessage::RemoteDragEnd) => {
                        let _ = cmd_tx.send(CompositorCommand::OutgoingDragEnd);
                    }
                    Some(ControlMessage::PointerMotion { window_id, x, y }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerMotion { window_id, x, y });
                    }
                    Some(ControlMessage::PointerButton { window_id, button, pressed }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerButton { window_id, button, pressed });
                    }
                    Some(ControlMessage::PointerLeave { window_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerLeave { window_id });
                    }
                    Some(ControlMessage::PointerAxis { window_id, dx, dy, source, v120, stop }) => {
                        let _ = cmd_tx.send(CompositorCommand::PointerAxis {
                            window_id,
                            dx,
                            dy,
                            source,
                            v120,
                            stop,
                        });
                    }
                    Some(ControlMessage::TabletAdded {
                        tablet_id,
                        name,
                        usb_id,
                        path,
                    }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletAdded {
                            tablet_id,
                            name,
                            usb_id,
                            path,
                        });
                    }
                    Some(ControlMessage::TabletRemoved { tablet_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletRemoved { tablet_id });
                    }
                    Some(ControlMessage::TabletToolAdded {
                        tool_id,
                        tool_type,
                        hardware_serial,
                        hardware_id_wacom,
                        capabilities,
                    }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletToolAdded {
                            tool_id,
                            tool_type,
                            hardware_serial,
                            hardware_id_wacom,
                            capabilities,
                        });
                    }
                    Some(ControlMessage::TabletToolRemoved { tool_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletToolRemoved { tool_id });
                    }
                    Some(ControlMessage::TabletToolFrame(frame)) => {
                        let _ = cmd_tx.send(CompositorCommand::TabletToolFrame(frame));
                    }
                    Some(ControlMessage::KeyEvent { window_id, keycode, pressed }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyEvent { window_id, keycode, pressed });
                    }
                    Some(ControlMessage::KeyRepeat { window_id, keycode }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyRepeat { window_id, keycode });
                    }
                    Some(ControlMessage::KeyboardEnter { window_id, pressed_keys }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyboardEnter { window_id, pressed_keys });
                    }
                    Some(ControlMessage::KeyboardLeave { window_id }) => {
                        let _ = cmd_tx.send(CompositorCommand::KeyboardLeave { window_id });
                    }
                    Some(ControlMessage::TextInputEdit { field_id, edit }) => {
                        let _ = cmd_tx.send(CompositorCommand::TextInputEdit { field_id, edit });
                    }
                    Some(ControlMessage::ListApps) => {
                        let out_tx = out_tx.clone();
                        tokio::spawn(async move {
                            let apps = tokio::task::spawn_blocking(crate::apps::discover_apps)
                                .await
                                .unwrap_or_default();
                            let _ = out_tx.send(ControlMessage::AppList { apps });
                        });
                    }
                    Some(ControlMessage::LaunchApp { launch_id, name, exec }) => {
                        let _ = cmd_tx.send(CompositorCommand::LaunchApp { launch_id, name, exec });
                    }
                    Some(ControlMessage::PauseTransfer { offer_id, path, paused }) => {
                        // The client's file, read through this server's transfer mount.
                        let file = oriel_proto::transfers::TransferFile {
                            direction: oriel_proto::transfers::TransferDirection::Incoming,
                            offer_id,
                            path,
                        };
                        oriel_proto::transfers::set_paused_file(conn.stable_id(), &file, paused);
                    }
                    Some(ControlMessage::TerminateApp { launch_id, force }) => {
                        let _ = cmd_tx.send(CompositorCommand::TerminateApp { launch_id, force });
                    }
                    Some(ControlMessage::ColorScheme { scheme }) => {
                        let _ = color_scheme_tx.send(Some(scheme));
                    }
                    Some(ControlMessage::ButtonLayout { layout }) => {
                        let _ = button_layout_tx.send(Some(layout));
                    }
                    Some(ControlMessage::AccentColor { rgb }) => {
                        let _ = accent_color_tx.send(Some(rgb));
                    }
                    Some(
                        msg @ (ControlMessage::NotificationClosed { .. }
                        | ControlMessage::NotificationAction { .. }),
                    ) => {
                        let _ = notification_tx.send(msg);
                    }
                    Some(msg @ (ControlMessage::Tray(_) | ControlMessage::Media(_))) => {
                        desktop_link.client_sent(msg)
                    }
                    Some(ControlMessage::Contrast { contrast }) => {
                        let _ = contrast_tx.send(Some(contrast));
                    }
                    Some(ControlMessage::FrameAck { window_id, pts_ns }) => {
                        fwd.ack_frame(window_id, pts_ns);
                    }
                    Some(ControlMessage::FrameArrived {
                        window_id,
                        pts_ns,
                        first_ns,
                        last_ns,
                    }) => {
                        fwd.frame_arrived(window_id, pts_ns, first_ns, last_ns);
                    }
                    Some(ControlMessage::SetTracingAllowed { allowed }) => {
                        oriel_proto::live_trace::set_allowed(allowed);
                        client_enabled_tracing = allowed;
                        info!(allowed, "live tracing permission updated by client");
                    }
                    Some(ControlMessage::MarkIssue) => {
                        let seq = oriel_proto::live_trace::mark_issue();
                        info!(seq, "user marked issue");
                    }
                    Some(ControlMessage::StartSecretsService) => {
                        let wallet = Arc::clone(&shared.wallet);
                        tokio::spawn(async move {
                            wallet.start().await;
                        });
                    }
                    Some(ControlMessage::StopSecretsService) => {
                        let wallet = Arc::clone(&shared.wallet);
                        tokio::spawn(async move {
                            wallet.stop().await;
                        });
                    }
                    Some(ControlMessage::DetachWindow { window_id }) => {
                        fwd.detach_window(&mut send, window_id).await?;
                    }
                    Some(ControlMessage::AttachWindow { window_id }) => {
                        fwd.attach_window(&mut send, &cmd_tx, window_id).await?;
                    }
                    Some(ControlMessage::ResendWindow { window_id }) => {
                        fwd.resend_window(&mut send, &cmd_tx, window_id).await?;
                    }
                    Some(other) => {
                        info!(?other, "received control message");
                    }
                    None => break,
                }
            }
        }
    }
    Ok(())
    }
    .await;

    // Stop sending notifications here first: ones posted from now on wait for the next client.
    wallet_status_task.abort();
    if client_enabled_tracing {
        oriel_proto::live_trace::set_allowed(false);
    }
    drop(notification_tx);
    notification_task.abort();
    drop(notifications);
    drop(desktop_link);

    // Tear down before releasing the slot, so a client taking over never overlaps with
    // this one's input or audio bridge.
    drop(ev_rx);
    ctrl_reader_task.abort();
    fwd.shutdown();
    let _ = cmd_tx.send(CompositorCommand::ReleaseInput);
    drop(audio_bridge_guard);
    let superseded = lease.superseded();
    if conn.close_reason().is_none() {
        conn.close(0u32.into(), b"session ended");
    }
    drop(lease);
    tokio::task::spawn_blocking(oriel_proto::heap::trim);

    if superseded {
        info!(%remote, "display client disconnected: session taken over by another client");
        return Ok(());
    }
    loop_res
}

/// Run `apply` on a blocking worker for the latest value sent on the returned channel,
/// skipping values superseded while a previous one was being applied.
fn spawn_latest_applier<T>(apply: impl Fn(T) + Clone + Send + 'static) -> watch::Sender<Option<T>>
where
    T: Clone + Send + Sync + 'static,
{
    let (tx, mut rx) = watch::channel::<Option<T>>(None);
    tokio::spawn(async move {
        while rx.changed().await.is_ok() {
            let Some(value) = rx.borrow_and_update().clone() else {
                continue;
            };
            let apply = apply.clone();
            let _ = tokio::task::spawn_blocking(move || apply(value)).await;
        }
    });
    tx
}
