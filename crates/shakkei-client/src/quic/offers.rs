//! The server's clipboard and drags, on their way to the UI thread.

use std::path::PathBuf;

use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;

use crate::window::{ClientUiEvent, UiSender};

/// Apply clipboard and drag offers from the server in order: a file offer takes a moment to
/// set up (the first one mounts the transfer filesystem), and text copied after it must not
/// be overtaken. Returns where to send the offers.
pub(super) fn spawn_clipboard_applier(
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
                        receive_files(&conn, shakkei_proto::xfer::OfferSlot::Clipboard, files)
                            .await;
                    if files.is_none() && text.is_none() && mimes.is_empty() {
                        continue;
                    }
                    let clip = shakkei_proto::selection::ReceivedClipboard {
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
                        receive_files(&conn, shakkei_proto::xfer::OfferSlot::Drag, files).await;
                    if files.is_none() && mimes.is_empty() {
                        continue;
                    }
                    let clip = shakkei_proto::selection::ReceivedClipboard {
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
    slot: shakkei_proto::xfer::OfferSlot,
    files: Option<shakkei_proto::xfer::FileOffer>,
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
