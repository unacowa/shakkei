//! What is on the clipboard or dragged, and files, from one side to the other.

use std::os::fd::OwnedFd;
use std::sync::Arc;

use oriel_proto::xfer::{self, FileOffer, OfferSlot, XferOwner};
use oriel_proto::{read_bidi_stream_header, BidiStreamHeader, ControlMessage};
use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::compositor::{CompositorCommand, CompositorEvent, SelectionFetcher};

/// Accept secondary bidirectional QUIC streams on `conn`: reads of files this server offered on the clipboard.
pub(super) fn spawn_bidi_stream_acceptor(
    conn: quinn::Connection,
    xfer_owner: Arc<XferOwner>,
    cmd_tx: calloop::channel::Sender<CompositorCommand>,
    transfer_limiter: Arc<oriel_proto::rate_limit::RateLimiter>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok((mut send_bi, mut recv_bi)) = conn.accept_bi().await {
            let xfer_owner = Arc::clone(&xfer_owner);
            let transfer_limiter = Arc::clone(&transfer_limiter);
            let cmd_tx = cmd_tx.clone();
            let conn_id = conn.stable_id();
            tokio::spawn(async move {
                match read_bidi_stream_header(&mut recv_bi).await {
                    Ok(BidiStreamHeader::SelectionData { offer_id, mime }) => {
                        // The compositor hands the write end to the selection's owner, or
                        // reports that the offer is no longer current.
                        let mut source = None;
                        if let Ok((read, write)) = std::io::pipe() {
                            let (found_tx, found_rx) = tokio::sync::oneshot::channel();
                            let sent = cmd_tx.send(CompositorCommand::ReadSelection {
                                offer_id,
                                mime,
                                fd: write.into(),
                                found: found_tx,
                            });
                            if sent.is_ok() && matches!(found_rx.await, Ok(true)) {
                                source = Some(OwnedFd::from(read));
                            }
                        }
                        oriel_proto::selection::serve_selection_data(source, &mut send_bi).await;
                    }
                    Ok(
                        header @ (BidiStreamHeader::FileList { .. }
                        | BidiStreamHeader::FileRead { .. }),
                    ) => {
                        xfer::serve_request(
                            &xfer_owner,
                            conn_id,
                            &header,
                            &mut send_bi,
                            Some(transfer_limiter.as_ref()),
                        )
                        .await;
                    }
                    Ok(BidiStreamHeader::Reserved) => warn!("unknown kind of stream"),
                    Err(err) => warn!(error = %err, "failed to read BidiStreamHeader"),
                }
            });
        }
    })
}

/// Fetch types of the client's selections over `conn` (see `oriel_proto::selection`).
pub(super) fn selection_fetcher(conn: quinn::Connection) -> SelectionFetcher {
    let handle = tokio::runtime::Handle::current();
    SelectionFetcher(Arc::new(move |offer_id, mime, fd| {
        let conn = conn.clone();
        handle.spawn(async move {
            if let Err(err) =
                oriel_proto::selection::fetch_selection_data(&conn, offer_id, mime, fd).await
            {
                debug!(error = %format!("{err:#}"), "clipboard fetch from client failed");
            }
        });
    }))
}

/// Turn clipboard changes and file drags into control messages on `out_tx`, in order. Registering files
/// stats every path, which can block (a stalled network mount, or the transfer mount
/// itself), so it runs here and not in the session loop.
pub(super) fn spawn_clipboard_worker(
    xfer_owner: Arc<XferOwner>,
    out_tx: mpsc::UnboundedSender<ControlMessage>,
) -> mpsc::UnboundedSender<CompositorEvent> {
    let (tx, mut rx) = mpsc::unbounded_channel::<CompositorEvent>();
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            let msg = match ev {
                CompositorEvent::ClipboardOffer {
                    offer_id,
                    mimes,
                    text,
                    paths,
                } => {
                    let had_files = paths.is_some();
                    let files = match paths {
                        Some(paths) => {
                            let owner = Arc::clone(&xfer_owner);
                            tokio::task::spawn_blocking(move || {
                                owner.offer(OfferSlot::Clipboard, &paths)
                            })
                            .await
                            .ok()
                            .flatten()
                            .map(|(offer_id, roots)| FileOffer { offer_id, roots })
                        }
                        None => None,
                    };
                    // Files are offered as files only; their text form (paths on this
                    // machine) and file-list types mean nothing to the client.
                    let (mimes, text) = if files.is_some() {
                        (Vec::new(), None)
                    } else if had_files {
                        let mimes = mimes
                            .into_iter()
                            .filter(|m| {
                                !oriel_proto::xfer::FILE_SELECTION_MIMES.contains(&m.as_str())
                            })
                            .collect();
                        (mimes, text)
                    } else {
                        (mimes, text)
                    };
                    if files.is_none() && text.is_none() && mimes.is_empty() {
                        continue;
                    }
                    ControlMessage::ClipboardOffer {
                        offer_id,
                        mimes,
                        text,
                        files,
                    }
                }
                CompositorEvent::DragOffer {
                    window_id,
                    offer_id,
                    mimes,
                    paths,
                } => {
                    let files = match paths {
                        Some(paths) => {
                            let owner = Arc::clone(&xfer_owner);
                            tokio::task::spawn_blocking(move || {
                                owner.offer(OfferSlot::Drag, &paths)
                            })
                            .await
                            .ok()
                            .flatten()
                            .map(|(offer_id, roots)| FileOffer { offer_id, roots })
                        }
                        None => None,
                    };
                    // As for the clipboard: files are offered as files only.
                    let mimes = if files.is_some() { Vec::new() } else { mimes };
                    if files.is_none() && mimes.is_empty() {
                        continue;
                    }
                    ControlMessage::RemoteDragStart {
                        window_id,
                        offer_id,
                        mimes,
                        files,
                    }
                }
                _ => continue,
            };
            if out_tx.send(msg).is_err() {
                break;
            }
        }
    });
    tx
}
