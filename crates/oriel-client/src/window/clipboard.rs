//! The clipboard and the primary selection, both ways.

use std::os::unix::io::{AsRawFd, OwnedFd};
use std::time::{Duration, Instant};

use oriel_proto::selection::{ReceivedClipboard, Serve};
use oriel_proto::xfer::{parse_file_uri_list, OfferSlot, URI_LIST_MIME};
use oriel_proto::{ControlMessage, SUPPORTED_TEXT_MIMES};
use smithay_client_toolkit::data_device_manager::{
    data_device::DataDevice, data_source::CopyPasteSource, DataDeviceManagerState, WritePipe,
};
use smithay_client_toolkit::primary_selection::{
    device::{PrimarySelectionDevice, PrimarySelectionDeviceHandler},
    selection::{PrimarySelectionSource, PrimarySelectionSourceHandler},
    PrimarySelectionManagerState,
};
use tracing::debug;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::wl_data_offer::WlDataOffer;
use wayland_client::{Connection, QueueHandle};
use wayland_protocols::wp::primary_selection::zv1::client::{
    zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1,
    zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1,
};

use crate::xfer::SelectionFetcher;

use super::ClientApp;

pub(super) const SELECTION_IO_TIMEOUT: Duration = Duration::from_secs(3);

/// Read UTF-8 text from a selection pipe with a bounded `poll(2)` deadline, so a
/// misbehaving owner cannot leak threads or RAM. `None` unless it sent everything: a file
/// list cut mid-path could name a different file.
fn read_selection_fd_complete(fd: OwnedFd) -> Option<String> {
    let (buf, complete) = oriel_proto::read_selection_fd(fd, SELECTION_IO_TIMEOUT);
    complete
        .then(|| String::from_utf8(buf).ok())
        .flatten()
        .filter(|s| !s.is_empty())
}

/// Where to read the files of a local selection or drag from.
pub(super) struct FileSource {
    uri_list: OwnedFd,
}

impl FileSource {
    /// Start reading the files of `offer` with `mimes`; `None` when it carries none.
    pub(super) fn new(offer: &WlDataOffer, mimes: &[String]) -> Option<Self> {
        if !mimes.iter().any(|m| m == URI_LIST_MIME) {
            return None;
        }
        smithay_client_toolkit::data_device_manager::data_offer::receive(
            offer,
            URI_LIST_MIME.to_string(),
        )
        .ok()
        .map(|pipe| Self {
            uri_list: OwnedFd::from(pipe),
        })
    }

    /// Register the readable files for transfer in `slot` (blocking).
    pub(super) fn read(self, slot: OfferSlot) -> Option<(u64, Vec<oriel_proto::xfer::FileEntry>)> {
        let paths = read_selection_fd_complete(self.uri_list)
            .and_then(|body| parse_file_uri_list(&body))?;
        crate::xfer::OWNER.offer(slot, &paths)
    }
}

/// Write selection bytes to `fd` with a bounded `poll(2)` deadline so a stalled
/// reader cannot pin a worker thread indefinitely.
fn write_selection_fd_timeout(fd: OwnedFd, bytes: &[u8]) {
    let raw = fd.as_raw_fd();
    let deadline = Instant::now() + SELECTION_IO_TIMEOUT;
    let mut written = 0;
    while written < bytes.len() {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            break;
        }
        let mut pfd = libc::pollfd {
            fd: raw,
            events: libc::POLLOUT,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, rem.as_millis().min(i32::MAX as u128) as i32) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if rc == 0 || (pfd.revents & (libc::POLLERR | libc::POLLHUP)) != 0 {
            break;
        }
        let n = unsafe {
            libc::write(
                raw,
                bytes[written..].as_ptr().cast::<libc::c_void>(),
                bytes.len() - written,
            )
        };
        if n <= 0 {
            break;
        }
        written += n as usize;
    }
}

/// The local selections, and the remote ones offered here. The data device is also that of
/// drags.
pub(super) struct Clipboard {
    pub(super) manager: Option<DataDeviceManagerState>,
    pub(super) device: Option<DataDevice>,
    pub(super) source: Option<CopyPasteSource>,
    /// The server's clipboard our `source` offers.
    pub(super) held: Option<(ReceivedClipboard, SelectionFetcher)>,
    /// The compositor echoed `source` back as the selection, so it took it. A
    /// compositor ignores a selection set while none of our windows has keyboard focus;
    /// an unconfirmed one is set again on the next keyboard enter.
    pub(super) confirmed: bool,
    /// A type only our own clipboard sources offer, to recognise their echo exactly.
    pub(super) marker: String,
    pub(super) primary_manager: Option<PrimarySelectionManagerState>,
    pub(super) primary_device: Option<PrimarySelectionDevice>,
    pub(super) primary_source: Option<PrimarySelectionSource>,
    primary_text: String,
}

impl Clipboard {
    pub(super) fn bind(globals: &GlobalList, qh: &QueueHandle<ClientApp>) -> Self {
        Self {
            manager: DataDeviceManagerState::bind(globals, qh).ok(),
            device: None,
            source: None,
            held: None,
            confirmed: false,
            marker: format!(
                "{}{:016x}",
                oriel_proto::selection::SOURCE_MARKER_PREFIX,
                oriel_proto::xfer::random_u64()
            ),
            primary_manager: PrimarySelectionManagerState::bind(globals, qh).ok(),
            primary_device: None,
            primary_source: None,
            primary_text: String::new(),
        }
    }
}

/// Answer a local app that asks for `mime` of what a remote app offers.
pub(super) fn serve(
    clip: &ReceivedClipboard,
    fetch: &SelectionFetcher,
    mime: &str,
    write_pipe: WritePipe,
) {
    let fd = OwnedFd::from(write_pipe);
    match clip.serve(mime) {
        Serve::Bytes(body) => {
            std::thread::spawn(move || write_selection_fd_timeout(fd, &body));
        }
        Serve::Fetch(owner_mime) => fetch.fetch(clip.offer_id, owner_mime, fd),
        Serve::PortalFiles(paths) => crate::xfer::write_portal_key(paths, fd),
        Serve::Nothing => {}
    }
}

impl ClientApp {
    /// The server's clipboard changed.
    pub(super) fn clipboard_offered(&mut self, clip: ReceivedClipboard, fetch: SelectionFetcher) {
        debug!(
            mimes = ?clip.mimes,
            text = clip.text.as_ref().map(String::len),
            files = clip.files.as_ref().map(Vec::len),
            "server clipboard changed"
        );
        // `send_request` answers from `held`, so it changes only along with the source.
        if self.clipboard.manager.is_some() && self.clipboard.device.is_some() {
            self.clipboard.held = Some((clip, fetch));
            self.clipboard.confirmed = false;
            self.offer_held_clipboard(self.input.last_input_serial);
        }
    }

    /// Set the server's clipboard again if the compositor never took it (see
    /// [`Clipboard::confirmed`]), now that a window has focus (`serial` from its enter).
    pub(super) fn reassert_clipboard(&mut self, serial: u32) {
        if !self.clipboard.confirmed {
            self.offer_held_clipboard(serial);
        }
    }

    fn offer_held_clipboard(&mut self, serial: u32) {
        let clipboard = &mut self.clipboard;
        let (Some(mgr), Some(device), Some((clip, _))) =
            (&clipboard.manager, &clipboard.device, &clipboard.held)
        else {
            return;
        };
        let mut mimes = clip.mime_types();
        mimes.push(clipboard.marker.clone());
        let source = mgr.create_copy_paste_source(&self.wl.qh, mimes);
        source.set_selection(device, serial);
        clipboard.source = Some(source);
    }

    /// Text was selected in a remote app.
    pub(super) fn primary_offered(&mut self, text: String) {
        let clipboard = &mut self.clipboard;
        if text.is_empty() || (clipboard.primary_source.is_some() && text == clipboard.primary_text)
        {
            return;
        }
        clipboard.primary_text = text;
        if let (Some(mgr), Some(device)) = (&clipboard.primary_manager, &clipboard.primary_device) {
            let source = mgr.create_selection_source(&self.wl.qh, SUPPORTED_TEXT_MIMES.to_vec());
            source.set_selection(device, self.input.last_input_serial);
            clipboard.primary_source = Some(source);
        }
    }
}

impl PrimarySelectionDeviceHandler for ClientApp {
    fn selection(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        primary_selection_device: &ZwpPrimarySelectionDeviceV1,
    ) {
        // Ignore selection echo when our own PrimarySelectionSource is active.
        if self.clipboard.primary_source.is_some() {
            return;
        }
        let Some(dev) = &self.clipboard.primary_device else {
            return;
        };
        if dev.inner() != primary_selection_device {
            return;
        }
        let Some(offer) = dev.data().selection_offer() else {
            return;
        };
        let mime = offer.with_mime_types(|mimes| {
            SUPPORTED_TEXT_MIMES
                .iter()
                .find(|&&want| mimes.iter().any(|m| m == want))
                .map(|&s| s.to_string())
        });
        let Some(mime) = mime else {
            return;
        };
        // The compositor announces the selection before the click that focuses the window,
        // and that click may paste it: tell the server right away, without the text.
        let offer_id = oriel_proto::xfer::random_u64();
        crate::xfer::register_live_source(
            OfferSlot::Primary,
            offer_id,
            crate::xfer::LocalOffer::Primary(offer),
            self.wl.conn.clone(),
        );
        let _ = self
            .ctrl_tx
            .send(ControlMessage::PrimarySelectionOffer { offer_id, mime });
    }
}

impl PrimarySelectionSourceHandler for ClientApp {
    fn send_request(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
        mime: String,
        write_pipe: WritePipe,
    ) {
        if self
            .clipboard
            .primary_source
            .as_ref()
            .is_some_and(|s| s.inner() == source)
            && SUPPORTED_TEXT_MIMES.contains(&mime.as_str())
        {
            let text = self.clipboard.primary_text.clone();
            std::thread::spawn(move || {
                write_selection_fd_timeout(OwnedFd::from(write_pipe), text.as_bytes());
            });
        }
    }

    fn cancelled(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
    ) {
        if self
            .clipboard
            .primary_source
            .as_ref()
            .is_some_and(|s| s.inner() == source)
        {
            self.clipboard.primary_source = None;
        } else {
            source.destroy();
        }
    }
}
