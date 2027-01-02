//! What the client's messages do in the session.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use shakkei_proto::rate_limit::RateLimiter;
use shakkei_proto::selection::ReceivedClipboard;
use shakkei_proto::transfers::{TransferDirection, TransferFile};
use shakkei_proto::xfer::{FileOffer, OfferSlot};
use shakkei_proto::xfer_fuse::XferMount;
use shakkei_proto::{ControlMessage, StreamLimits};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::debug;

use crate::camera::CameraLink;
use crate::compositor::{CommandSender, CompositorCommand};
use crate::screen::ScreenLink;

use super::forward::EventForwarder;
use super::messages::command_of;
use super::offers::selection_fetcher;

/// Acts on the messages of one client.
pub(super) struct Inbox {
    conn: quinn::Connection,
    cmd_tx: CommandSender,
    /// Messages for the client.
    out_tx: mpsc::UnboundedSender<ControlMessage>,
    xfer_mount: Option<Arc<XferMount>>,
    limits_tx: watch::Sender<StreamLimits>,
    streaming_limiter: Arc<RateLimiter>,
    transfer_limiter: Arc<RateLimiter>,
    settings: SettingsAppliers,
    /// See [`spawn_notification_reporter`].
    notification_tx: mpsc::UnboundedSender<ControlMessage>,
    desktop_link: shakkei_desktop::ClientLink,
    camera_link: CameraLink,
    screen_link: ScreenLink,
}

impl Inbox {
    #[expect(clippy::too_many_arguments, reason = "each is a part of the session")]
    pub(super) fn new(
        conn: quinn::Connection,
        cmd_tx: CommandSender,
        out_tx: mpsc::UnboundedSender<ControlMessage>,
        xfer_mount: Option<Arc<XferMount>>,
        limits_tx: watch::Sender<StreamLimits>,
        streaming_limiter: Arc<RateLimiter>,
        transfer_limiter: Arc<RateLimiter>,
        notification_tx: mpsc::UnboundedSender<ControlMessage>,
        desktop_link: shakkei_desktop::ClientLink,
        camera_link: CameraLink,
        screen_link: ScreenLink,
    ) -> Self {
        Self {
            conn,
            cmd_tx,
            out_tx,
            xfer_mount,
            limits_tx,
            streaming_limiter,
            transfer_limiter,
            settings: SettingsAppliers::spawn(),
            notification_tx,
            desktop_link,
            camera_link,
            screen_link,
        }
    }

    /// Act on `message`. What it says about the pictures the client got is for `fwd`, which
    /// may answer on `send`.
    pub(super) async fn handle(
        &self,
        message: ControlMessage,
        fwd: &mut EventForwarder,
        send: &mut quinn::SendStream,
    ) -> Result<()> {
        use ControlMessage as M;
        match message {
            M::FrameAck { window_id, pts_ns } => fwd.ack_frame(window_id, pts_ns),
            M::FrameArrived {
                window_id,
                pts_ns,
                first_ns,
                last_ns,
                late,
            } => fwd.frame_arrived(window_id, pts_ns, first_ns, last_ns, late),
            M::ResendWindow { window_id } => {
                fwd.resend_window(send, &self.cmd_tx, window_id).await?;
            }
            M::StreamLimits(raw) => {
                let limits = raw.sanitized();
                self.streaming_limiter.set_rate_bps(limits.streaming_bps);
                self.transfer_limiter.set_rate_bps(limits.transfer_bps);
                let _ = self.limits_tx.send(limits);
            }

            M::ClipboardOffer {
                offer_id,
                mimes,
                text,
                files,
            } => {
                let files = self.received_files(OfferSlot::Clipboard, files);
                debug!(
                    ?mimes,
                    text = text.as_ref().map(String::len),
                    files = files.as_ref().map(Vec::len),
                    "client clipboard changed"
                );
                if files.is_some() || text.is_some() || !mimes.is_empty() {
                    let clip = ReceivedClipboard {
                        offer_id,
                        mimes,
                        text,
                        files,
                    };
                    let fetch = selection_fetcher(self.conn.clone());
                    self.command(CompositorCommand::SetClipboard { clip, fetch });
                }
            }
            M::PrimarySelectionOffer { offer_id, mime } => {
                let clip = ReceivedClipboard {
                    offer_id,
                    mimes: vec![mime],
                    text: None,
                    files: None,
                };
                let fetch = selection_fetcher(self.conn.clone());
                self.command(CompositorCommand::SetPrimarySelection { clip, fetch });
            }
            M::DragEnter {
                window_id,
                x,
                y,
                offer_id,
                mimes,
                files,
            } => {
                let files = self.received_files(OfferSlot::Drag, files);
                if files.is_some() || !mimes.is_empty() {
                    let clip = ReceivedClipboard {
                        offer_id,
                        mimes,
                        text: None,
                        files,
                    };
                    let fetch = selection_fetcher(self.conn.clone());
                    self.command(CompositorCommand::DragStart {
                        window_id,
                        x,
                        y,
                        clip,
                        fetch,
                    });
                }
            }
            M::PauseTransfer {
                offer_id,
                path,
                paused,
            } => {
                // The client's file, read through this server's transfer mount.
                let file = TransferFile {
                    direction: TransferDirection::Incoming,
                    offer_id,
                    path,
                };
                shakkei_proto::transfers::set_paused_file(self.conn.stable_id(), &file, paused);
            }

            M::ColorScheme { scheme } => {
                let _ = self.settings.color_scheme.send(Some(scheme));
            }
            M::ButtonLayout { layout } => {
                let _ = self.settings.button_layout.send(Some(layout));
            }
            M::AccentColor { rgb } => {
                let _ = self.settings.accent_color.send(Some(rgb));
            }
            M::Contrast { contrast } => {
                let _ = self.settings.contrast.send(Some(contrast));
            }

            message @ (M::NotificationClosed { .. } | M::NotificationAction { .. }) => {
                let _ = self.notification_tx.send(message);
            }
            message @ (M::Tray(_) | M::Media(_)) => self.desktop_link.client_sent(message),
            M::Camera(message) => self.camera_link.client_sent(message),
            M::Screen(message) => self.screen_link.client_sent(&message),
            // Finding them blocks, so it is done off the session's loop.
            M::ListApps => {
                let out_tx = self.out_tx.clone();
                tokio::spawn(async move {
                    let apps = tokio::task::spawn_blocking(crate::apps::discover_apps)
                        .await
                        .unwrap_or_default();
                    let _ = out_tx.send(M::AppList { apps });
                });
            }

            message => {
                if let M::WindowConfigured {
                    window_id,
                    resizing,
                    ..
                } = message
                {
                    fwd.set_window_resizing(window_id, resizing);
                }
                if let Some(command) = command_of(message) {
                    self.command(command);
                }
            }
        }
        Ok(())
    }

    fn command(&self, command: CompositorCommand) {
        let _ = self.cmd_tx.send(command);
    }

    /// Where `files`, which the client offers, appear on this computer.
    fn received_files(
        &self,
        slot: OfferSlot,
        files: Option<FileOffer>,
    ) -> Option<Vec<std::path::PathBuf>> {
        let files = files?;
        let Some(mount) = &self.xfer_mount else {
            debug!("ignoring files: no transfer mount");
            return None;
        };
        let paths = mount.add_offer(self.conn.clone(), slot, files.offer_id, files.roots);
        (!paths.is_empty()).then_some(paths)
    }
}

/// Report the client's notification closes and actions to the session's apps, in the order
/// the client sent them (see [`crate::notifications::ClientHandle`]). A click with a local
/// activation token first gets the compositor's session token for the app; the next
/// message waits for it, so the close that usually follows a click cannot overtake it.
pub(super) fn spawn_notification_reporter(
    notifications: crate::notifications::ClientHandle,
    cmd_tx: CommandSender,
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

/// Applies the client's desktop settings in the session, each on a worker of its own, so that
/// bursts cannot spawn unbounded blocking tasks or apply out of order.
struct SettingsAppliers {
    color_scheme: watch::Sender<Option<u32>>,
    button_layout: watch::Sender<Option<Option<String>>>,
    accent_color: watch::Sender<Option<Option<[f64; 3]>>>,
    contrast: watch::Sender<Option<u32>>,
}

impl SettingsAppliers {
    fn spawn() -> Self {
        Self {
            color_scheme: spawn_latest_applier(crate::session::apply_color_scheme),
            button_layout: spawn_latest_applier(|layout: Option<String>| {
                crate::session::apply_button_layout(layout.as_deref());
            }),
            accent_color: spawn_latest_applier(crate::session::apply_accent_color),
            contrast: spawn_latest_applier(crate::session::apply_contrast),
        }
    }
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
