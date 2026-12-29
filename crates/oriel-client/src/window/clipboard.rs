//! The clipboard and the primary selection, both ways.

use std::os::unix::io::{AsRawFd, OwnedFd};
use std::time::{Duration, Instant};

use oriel_proto::xfer::{parse_file_uri_list, OfferSlot, URI_LIST_MIME};
use oriel_proto::{ControlMessage, SUPPORTED_TEXT_MIMES};
use smithay_client_toolkit::data_device_manager::WritePipe;
use smithay_client_toolkit::primary_selection::{
    device::PrimarySelectionDeviceHandler, selection::PrimarySelectionSourceHandler,
};
use wayland_client::protocol::wl_data_offer::WlDataOffer;
use wayland_client::{Connection, QueueHandle};
use wayland_protocols::wp::primary_selection::zv1::client::{
    zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1,
    zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1,
};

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
pub(super) fn write_selection_fd_timeout(fd: OwnedFd, bytes: &[u8]) {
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

impl ClientApp {
    /// Set the server's clipboard again if the compositor never took it (see
    /// `clipboard_confirmed`), now that a window has focus (`serial` from its enter).
    pub(super) fn reassert_clipboard(&mut self, serial: u32) {
        if self.clipboard_confirmed {
            return;
        }
        let (Some(mgr), Some(data_device), Some((clip, _))) = (
            &self.data_device_manager_state,
            &self.data_device,
            &self.clipboard,
        ) else {
            return;
        };
        let mut mimes = clip.mime_types();
        mimes.push(self.source_marker.clone());
        let source = mgr.create_copy_paste_source(&self.qh, mimes);
        source.set_selection(data_device, serial);
        self.copy_paste_source = Some(source);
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
        if self.primary_selection_source.is_some() {
            return;
        }
        let Some(dev) = &self.primary_selection_device else {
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
            self.conn.clone(),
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
            .primary_selection_source
            .as_ref()
            .is_some_and(|s| s.inner() == source)
            && SUPPORTED_TEXT_MIMES.contains(&mime.as_str())
        {
            let text = self.last_primary.clone();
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
            .primary_selection_source
            .as_ref()
            .is_some_and(|s| s.inner() == source)
        {
            self.primary_selection_source = None;
        } else {
            source.destroy();
        }
    }
}
