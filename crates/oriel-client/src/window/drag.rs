//! Drag and drop, both ways. Its Wayland objects are also those of the clipboard.

use std::collections::HashMap;
use std::os::unix::io::OwnedFd;
use std::time::{Duration, Instant};

use oriel_proto::selection::{ReceivedClipboard, Serve};
use oriel_proto::xfer::{FileOffer, OfferSlot, URI_LIST_MIME};
use oriel_proto::{ControlMessage, WindowId, SUPPORTED_TEXT_MIMES};
use smithay_client_toolkit::data_device_manager::{
    data_device::DataDeviceHandler,
    data_offer::{DataOfferHandler, DragOffer},
    data_source::{DataSourceHandler, DragSource},
    WritePipe,
};
use smithay_client_toolkit::seat::pointer::BTN_LEFT;
use smithay_client_toolkit::shell::WaylandSurface;
use tokio::sync::mpsc;
use tracing::{debug, info};
use wayland_client::protocol::{
    wl_data_device::WlDataDevice, wl_data_device_manager::DndAction, wl_data_source::WlDataSource,
    wl_surface,
};
use wayland_client::{Connection, Proxy, QueueHandle};

use super::clipboard::{write_selection_fd_timeout, FileSource, SELECTION_IO_TIMEOUT};
use super::ClientApp;

/// What happens to a local drag over a remote window after it entered, relayed in order by
/// the thread that reads its files (see `DataDeviceHandler::enter`).
pub(super) enum IncomingDragEvent {
    Motion {
        x: f64,
        y: f64,
    },
    Leave,
    Drop,
    /// The remote app it was dropped on is done reading (see `ControlMessage::DragFinished`).
    Finished,
    /// Liveness probe; ignored.
    Ping,
}

/// How long a dropped local drag stays readable for the remote app it was dropped on,
/// when the server never says it finished.
const DROP_FINISH_TIMEOUT: Duration = Duration::from_secs(30);

/// A remote app's drag continued on the local desktop. Over our own windows the local drag
/// is relayed back as plain pointer input, so the session's drag follows it.
pub(super) struct OutgoingDrag {
    source: DragSource,
    clip: ReceivedClipboard,
    fetch: crate::xfer::SelectionFetcher,
    /// The remote window the drag is over, if any.
    over: Option<WindowId>,
    /// Dropped on a remote window: the session's drag ended with that drop.
    dropped_on_remote: bool,
}

/// A local drag over one of our remote windows.
pub(super) struct IncomingDrag {
    pub(super) offer_id: u64,
    pub(super) events: std::sync::mpsc::Sender<IncomingDragEvent>,
    dropped: bool,
}

#[derive(Default)]
pub(super) struct Drags {
    /// A local drag over one of our windows.
    pub(super) incoming: Option<IncomingDrag>,
    /// Relays of local drags dropped on a remote window, by offer id, waiting for the
    /// remote app to finish reading them.
    pub(super) finishing: HashMap<u64, std::sync::mpsc::Sender<IncomingDragEvent>>,
    /// A remote app's drag of files, continued on the local desktop.
    pub(super) outgoing: Option<OutgoingDrag>,
}

/// A local drag that entered remote window `window_id` at `x`/`y`.
struct DragEntered {
    offer: DragOffer,
    conn: Connection,
    /// Our id for the drag's data, readable by the server while the drag lasts.
    offer_id: u64,
    /// The drag's types the server can fetch (when it carries no files).
    mimes: Vec<String>,
    /// Where its files are read from, if it carries any.
    files: Option<FileSource>,
    window_id: WindowId,
    x: f64,
    y: f64,
    ctrl_tx: mpsc::UnboundedSender<ControlMessage>,
}

/// The format to accept a drag carrying files as, if `mimes` carries files.
fn file_offer_mime(mimes: &[String]) -> Option<&'static str> {
    mimes
        .iter()
        .any(|m| m == URI_LIST_MIME)
        .then_some(URI_LIST_MIME)
}

/// Read the files of a drag that entered a remote window, then announce the drag and
/// relay `events` to the server until it leaves or drops. After a drop the offer stays
/// readable until the remote app finished with it, then it is finished here.
fn relay_incoming_drag(drag: DragEntered, events: std::sync::mpsc::Receiver<IncomingDragEvent>) {
    let DragEntered {
        offer,
        conn,
        offer_id,
        mut mimes,
        files,
        window_id,
        x,
        y,
        ctrl_tx,
    } = drag;
    let files = match files {
        Some(source) => {
            let files = source.read(OfferSlot::Drag);
            if files.is_some() {
                mimes.clear();
            } else {
                // A file list that is unreadable here.
                mimes.retain(|m| !oriel_proto::xfer::FILE_SELECTION_MIMES.contains(&m.as_str()));
            }
            files.map(|(offer_id, roots)| FileOffer { offer_id, roots })
        }
        None => None,
    };
    let announced = files.is_some() || !mimes.is_empty();
    debug!(
        window_id,
        ?mimes,
        files = files.as_ref().map(|f| f.roots.len()),
        "local drag entered"
    );
    if announced {
        let _ = ctrl_tx.send(ControlMessage::DragEnter {
            window_id,
            x,
            y,
            offer_id,
            mimes,
            files,
        });
    }
    // The server can report the drag over before it is dropped (it refused the drag).
    let mut finished_early = false;
    while let Ok(event) = events.recv() {
        match event {
            IncomingDragEvent::Motion { x, y } => {
                if announced {
                    let _ = ctrl_tx.send(ControlMessage::DragMotion { window_id, x, y });
                }
            }
            IncomingDragEvent::Leave => {
                if announced {
                    let _ = ctrl_tx.send(ControlMessage::DragLeave);
                }
                return;
            }
            IncomingDragEvent::Drop => {
                if announced && !finished_early {
                    let _ = ctrl_tx.send(ControlMessage::DragDrop);
                    // The remote app reads the data after the drop; finishing the offer
                    // would let the source drop it.
                    let deadline = Instant::now() + DROP_FINISH_TIMEOUT;
                    loop {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        match events.recv_timeout(rem) {
                            Ok(IncomingDragEvent::Finished) | Err(_) => break,
                            Ok(_) => {}
                        }
                    }
                }
                offer.finish();
                let _ = conn.flush();
                return;
            }
            IncomingDragEvent::Finished => finished_early = true,
            IncomingDragEvent::Ping => {}
        }
    }
}

impl ClientApp {
    /// Continue a remote app's drag of files on the local desktop. Needs the button that
    /// started it still held: the local drag reuses that press's implicit grab.
    pub(super) fn start_outgoing_drag(
        &mut self,
        window_id: WindowId,
        clip: ReceivedClipboard,
        fetch: crate::xfer::SelectionFetcher,
    ) {
        if !self.input.pressed_buttons.contains(&BTN_LEFT) {
            // Dropped (inside the session) before the file list arrived.
            info!(
                window_id,
                "a remote drag's offer came after its button was released"
            );
            return;
        }
        let origin = match (self.windows.get(&window_id), self.popups.get(&window_id)) {
            (Some(win), _) => win.window.wl_surface().clone(),
            (None, Some(popup)) => popup.popup.wl_surface().clone(),
            (None, None) => return,
        };
        self.end_outgoing_drag();
        let (Some(mgr), Some(data_device)) = (&self.clipboard.manager, &self.clipboard.device)
        else {
            return;
        };
        // Copy only: a move would ask the session app to delete what it dragged.
        let source =
            mgr.create_drag_and_drop_source(&self.wl.qh, clip.mime_types(), DndAction::Copy);
        source.start_drag(data_device, &origin, None, self.input.last_button_serial);
        let _ = self.wl.conn.flush();
        debug!(
            window_id,
            mimes = ?clip.mimes,
            files = clip.files.as_ref().map(Vec::len),
            "continuing a remote drag locally"
        );
        self.drags.outgoing = Some(OutgoingDrag {
            source,
            clip,
            fetch,
            over: Some(window_id),
            dropped_on_remote: false,
        });
    }

    /// The local drag continuing a remote one is over: unless it was dropped on a remote
    /// window (the session's drag already ended there), end the session's drag without a
    /// drop. The held button is released by then.
    pub(super) fn end_outgoing_drag(&mut self) {
        let Some(drag) = self.drags.outgoing.take() else {
            return;
        };
        if !drag.dropped_on_remote {
            let _ = self.ctrl_tx.send(ControlMessage::RemoteDragEnd);
        }
        self.input.pressed_buttons.remove(&BTN_LEFT);
        // Dropping the source destroys it.
        drop(drag);
    }

    /// Tell the relay thread of the incoming drag, if any, that it ended with `event`. A
    /// dropped drag instead waits for `ControlMessage::DragFinished` in `finishing_drag`.
    pub(super) fn end_incoming_drag(&mut self, event: IncomingDragEvent) {
        if let Some(drag) = self.drags.incoming.take() {
            if drag.dropped {
                // Forget relays that already gave up (their receiver is gone).
                self.drags
                    .finishing
                    .retain(|_, tx| tx.send(IncomingDragEvent::Ping).is_ok());
                self.drags.finishing.insert(drag.offer_id, drag.events);
            } else {
                let _ = drag.events.send(event);
            }
        }
    }
}

impl DataDeviceHandler for ClientApp {
    fn enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        wl_data_device: &WlDataDevice,
        x: f64,
        y: f64,
        surface: &wl_surface::WlSurface,
    ) {
        // A drag that left another window without a leave event (not expected).
        self.end_incoming_drag(IncomingDragEvent::Leave);
        let Some(data_device) = &self.clipboard.device else {
            return;
        };
        if data_device.inner() != wl_data_device {
            return;
        }
        let Some(offer) = data_device.data().drag_offer() else {
            return;
        };
        let Some(&window_id) = self.surface_to_remote.get(&surface.id().protocol_id()) else {
            offer.accept_mime_type(offer.serial, None);
            return;
        };
        if let Some(drag) = &mut self.drags.outgoing {
            // Our own drag of a remote app's files is back over a remote window: hand the
            // pointer back to the session's drag.
            drag.over = Some(window_id);
            offer.accept_mime_type(offer.serial, drag.clip.mime_types().into_iter().next());
            offer.set_actions(DndAction::Copy, DndAction::Copy);
            let _ = self
                .ctrl_tx
                .send(ControlMessage::PointerMotion { window_id, x, y });
            return;
        }
        let all_mimes = offer.with_mime_types(|m| m.to_vec());
        let file_mime = file_offer_mime(&all_mimes);
        let mimes = oriel_proto::selection::proxyable_mimes(&all_mimes);
        let Some(accept) = file_mime
            .map(str::to_string)
            .or_else(|| mimes.first().cloned())
        else {
            debug!(window_id, mimes = ?all_mimes, "refusing a local drag with nothing to relay");
            offer.accept_mime_type(offer.serial, None);
            offer.set_actions(DndAction::empty(), DndAction::empty());
            return;
        };
        let files = FileSource::new(offer.inner(), &all_mimes);
        // Accepted before the remote app is known to want it: the round trip to ask would
        // lag every motion. Always a copy: a move would make the source delete the data.
        offer.accept_mime_type(offer.serial, Some(accept));
        offer.set_actions(DndAction::Copy, DndAction::Copy);
        let _ = self.wl.conn.flush();
        let offer_id = oriel_proto::xfer::random_u64();
        crate::xfer::register_live_source(
            OfferSlot::Drag,
            offer_id,
            crate::xfer::LocalOffer::Data(offer.inner().clone()),
            self.wl.conn.clone(),
        );
        let (events_tx, events_rx) = std::sync::mpsc::channel();
        self.drags.incoming = Some(IncomingDrag {
            offer_id,
            events: events_tx,
            dropped: false,
        });
        let conn = self.wl.conn.clone();
        let ctrl_tx = self.ctrl_tx.clone();
        let drag = DragEntered {
            offer,
            conn,
            offer_id,
            mimes,
            files,
            window_id,
            x,
            y,
            ctrl_tx,
        };
        std::thread::spawn(move || relay_incoming_drag(drag, events_rx));
    }

    fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {
        if let Some(drag) = &mut self.drags.outgoing {
            if drag.over.take().is_some() && !drag.dropped_on_remote {
                let _ = self.ctrl_tx.send(ControlMessage::RemoteDragLeave);
            }
            return;
        }
        // After a drop (always followed by a leave) this keeps the drag readable until the
        // remote app finished with it.
        self.end_incoming_drag(IncomingDragEvent::Leave);
    }

    fn motion(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice, x: f64, y: f64) {
        if let Some(drag) = &self.drags.outgoing {
            if let Some(window_id) = drag.over {
                let _ = self
                    .ctrl_tx
                    .send(ControlMessage::PointerMotion { window_id, x, y });
            }
            return;
        }
        if let Some(drag) = &self.drags.incoming {
            let _ = drag.events.send(IncomingDragEvent::Motion { x, y });
        }
    }

    fn selection(&mut self, _: &Connection, _: &QueueHandle<Self>, wl_data_device: &WlDataDevice) {
        let Some(data_device) = &self.clipboard.device else {
            return;
        };
        if data_device.inner() != wl_data_device {
            return;
        }
        let Some(offer) = data_device.data().selection_offer() else {
            return;
        };
        if offer.with_mime_types(|mimes| mimes.contains(&self.clipboard.marker)) {
            // The echo of our own source: the compositor took it.
            self.clipboard.confirmed = true;
            return;
        }
        if self.clipboard.held.is_some() && !self.clipboard.confirmed {
            // The compositor never took the server's clipboard (set while unfocused) and
            // holds another selection. Which is newer is unknown, so neither side
            // overwrites the other: stop offering the server's here, and keep this one
            // local. A copy made from now on is sent as usual.
            self.clipboard.source = None;
            self.clipboard.held = None;
            self.clipboard.confirmed = true;
            return;
        }
        // Another app took the clipboard after ours.
        self.clipboard.source = None;
        self.clipboard.held = None;
        let all_mimes = offer.with_mime_types(|mimes| mimes.to_vec());
        let text_mime = SUPPORTED_TEXT_MIMES
            .iter()
            .find(|&&want| all_mimes.iter().any(|m| m == want))
            .map(|&s| s.to_string());
        let file_source = FileSource::new(offer.inner(), &all_mimes);
        let had_files = file_source.is_some();
        let text_pipe = text_mime.and_then(|m| offer.receive(m).ok());
        let _ = self.wl.conn.flush();
        // Every other type is read only when a server pastes it.
        let offer_id = oriel_proto::xfer::random_u64();
        crate::xfer::register_live_source(
            OfferSlot::Clipboard,
            offer_id,
            crate::xfer::LocalOffer::Data(offer.inner().clone()),
            self.wl.conn.clone(),
        );
        let ctrl_tx = self.ctrl_tx.clone();
        std::thread::spawn(move || {
            let files = file_source.and_then(|source| source.read(OfferSlot::Clipboard));
            let msg = match files {
                // Files are offered as files only: their text form (paths here) and
                // file-list types mean nothing to the server.
                Some((file_offer_id, roots)) => ControlMessage::ClipboardOffer {
                    offer_id,
                    mimes: Vec::new(),
                    text: None,
                    files: Some(FileOffer {
                        offer_id: file_offer_id,
                        roots,
                    }),
                },
                None => {
                    let text = text_pipe.and_then(|pipe| {
                        let (buf, complete) = oriel_proto::read_selection_fd_max(
                            OwnedFd::from(pipe),
                            SELECTION_IO_TIMEOUT,
                            oriel_proto::selection::INLINE_TEXT_MAX,
                        );
                        complete.then(|| String::from_utf8(buf).ok()).flatten()
                    });
                    let mut mimes = oriel_proto::selection::proxyable_mimes(&all_mimes);
                    if had_files {
                        // A file list that is unreadable here.
                        mimes.retain(|m| {
                            !oriel_proto::xfer::FILE_SELECTION_MIMES.contains(&m.as_str())
                        });
                    }
                    if text.is_none() && mimes.is_empty() {
                        return;
                    }
                    ControlMessage::ClipboardOffer {
                        offer_id,
                        mimes,
                        text,
                        files: None,
                    }
                }
            };
            if let ControlMessage::ClipboardOffer {
                mimes, text, files, ..
            } = &msg
            {
                debug!(
                    ?mimes,
                    text = text.as_ref().map(String::len),
                    files = files.as_ref().map(|f| f.roots.len()),
                    "offering the local clipboard to the server"
                );
            }
            let _ = ctrl_tx.send(msg);
        });
    }

    fn drop_performed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {
        if let Some(drag) = &mut self.drags.outgoing {
            // Dropped on a remote window: release the button there, and the session's drag
            // drops on whatever is under it.
            if let Some(window_id) = drag.over {
                drag.dropped_on_remote = true;
                let _ = self.ctrl_tx.send(ControlMessage::PointerButton {
                    window_id,
                    button: BTN_LEFT,
                    pressed: false,
                });
                if let Some(offer) = self
                    .clipboard
                    .device
                    .as_ref()
                    .and_then(|d| d.data().drag_offer())
                {
                    offer.finish();
                }
            }
            return;
        }
        if let Some(drag) = &mut self.drags.incoming {
            if !drag.dropped {
                drag.dropped = true;
                let _ = drag.events.send(IncomingDragEvent::Drop);
            }
        }
    }
}

impl DataOfferHandler for ClientApp {
    fn source_actions(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &mut DragOffer,
        _: DndAction,
    ) {
    }

    fn selected_action(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &mut DragOffer,
        _: DndAction,
    ) {
    }
}

impl DataSourceHandler for ClientApp {
    fn accept_mime(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlDataSource,
        _: Option<String>,
    ) {
    }

    fn send_request(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: String,
        write_pipe: WritePipe,
    ) {
        if let Some(drag) = self
            .drags
            .outgoing
            .as_ref()
            .filter(|d| d.source.inner() == source)
        {
            match drag.clip.serve(&mime) {
                Serve::Bytes(body) => {
                    std::thread::spawn(move || {
                        write_selection_fd_timeout(OwnedFd::from(write_pipe), &body);
                    });
                }
                Serve::Fetch(owner_mime) => {
                    drag.fetch
                        .fetch(drag.clip.offer_id, owner_mime, OwnedFd::from(write_pipe));
                }
                Serve::PortalFiles(paths) => {
                    crate::xfer::write_portal_key(paths, OwnedFd::from(write_pipe));
                }
                Serve::Nothing => {}
            }
            return;
        }
        if !self
            .clipboard
            .source
            .as_ref()
            .is_some_and(|s| s.inner() == source)
        {
            return;
        }
        let Some((clip, fetch)) = &self.clipboard.held else {
            return;
        };
        match clip.serve(&mime) {
            Serve::Bytes(body) => {
                std::thread::spawn(move || {
                    write_selection_fd_timeout(OwnedFd::from(write_pipe), &body);
                });
            }
            Serve::Fetch(owner_mime) => {
                fetch.fetch(clip.offer_id, owner_mime, OwnedFd::from(write_pipe));
            }
            Serve::PortalFiles(paths) => {
                crate::xfer::write_portal_key(paths, OwnedFd::from(write_pipe));
            }
            Serve::Nothing => {}
        }
    }

    fn cancelled(&mut self, _: &Connection, _: &QueueHandle<Self>, source: &WlDataSource) {
        if self
            .drags
            .outgoing
            .as_ref()
            .is_some_and(|d| d.source.inner() == source)
        {
            self.end_outgoing_drag();
            return;
        }
        if self
            .clipboard
            .source
            .as_ref()
            .is_some_and(|s| s.inner() == source)
        {
            self.clipboard.source = None;
            // A source the compositor rejected (set while unfocused; some compositors
            // cancel it) is set again on the next keyboard enter.
            if self.clipboard.confirmed {
                self.clipboard.held = None;
            }
        } else {
            source.destroy();
        }
    }

    fn dnd_dropped(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}
    fn dnd_finished(&mut self, _: &Connection, _: &QueueHandle<Self>, source: &WlDataSource) {
        if self
            .drags
            .outgoing
            .as_ref()
            .is_some_and(|d| d.source.inner() == source)
        {
            self.end_outgoing_drag();
        }
    }
    fn action(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource, _: DndAction) {}
}
