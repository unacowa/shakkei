//! The clipboard and the primary selection, between Wayland apps, X11 apps and the client.

use std::os::unix::io::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use calloop::channel::Sender as CalloopSender;
use oriel_proto::selection::{ReceivedClipboard, Serve};
use oriel_proto::SUPPORTED_TEXT_MIMES;
use smithay::input::Seat;
use smithay::wayland::selection::data_device::{
    request_data_device_client_selection, set_data_device_selection, DataDeviceHandler,
    DataDeviceState,
};
use smithay::wayland::selection::ext_data_control::{DataControlHandler, DataControlState};
use smithay::wayland::selection::primary_selection::{
    request_primary_client_selection, set_primary_selection, PrimarySelectionHandler,
    PrimarySelectionState,
};
use smithay::wayland::selection::{SelectionHandler, SelectionSource, SelectionTarget};
use tracing::{debug, warn};

use super::commands::CompositorCommand;
use super::events::{CompositorEvent, SelectionFetcher};
use super::AppState;

/// The session's clipboard and primary selection.
#[derive(Default)]
pub(super) struct Selections {
    pub(super) clipboard_owner: SelectionOwner,
    pub(super) clipboard_data: Option<HostClipboard>,
    /// Our id for the session app's current clipboard selection, as offered to the client.
    pub(super) owned_offer: Option<u64>,
    pending_clipboard: Option<ClipboardRequest>,
    /// The clipboard and the primary selection as clients were last told, for those that
    /// connect later.
    pub(super) sent_clipboard: Option<CompositorEvent>,
    pub(super) sent_primary: Option<CompositorEvent>,
    pub(super) primary_owner: SelectionOwner,
    pub(super) primary_data: Option<HostClipboard>,
    /// Counts the primary selections there have been.
    pub(super) primary_serial: u64,
    pending_primary_mime: Option<String>,
}

/// Tracks which source currently owns a selection (Wayland client, X11 client, or remote host).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SelectionOwner {
    #[default]
    None,
    RemoteHost,
    WaylandClient,
    X11Client,
}

impl AppState {
    /// Whether `event` tells a selection that a session app still holds. Not one that was
    /// replaced since, least of all by the client's: that one is the newer.
    pub(super) fn is_current_selection(&self, event: &CompositorEvent) -> bool {
        match event {
            CompositorEvent::ClipboardOffer { offer_id, .. } => {
                self.selections.owned_offer == Some(*offer_id)
            }
            CompositorEvent::PrimarySelectionText { serial, .. } => {
                *serial == self.selections.primary_serial
            }
            _ => false,
        }
    }
}

pub(crate) const SELECTION_IO_TIMEOUT: Duration = Duration::from_secs(3);

/// The client's clipboard or primary selection, as the session's.
pub(super) struct HostClipboard {
    pub(super) clip: ReceivedClipboard,
    pub(super) fetch: SelectionFetcher,
}

impl AppState {
    /// Make the client's clipboard contents the session's clipboard selection.
    pub(super) fn set_host_clipboard(&mut self, data: HostClipboard) {
        let mimes = data.clip.mime_types();
        self.selections.clipboard_owner = SelectionOwner::RemoteHost;
        self.selections.clipboard_data = Some(data);
        self.selections.owned_offer = None;
        set_data_device_selection(&self.display_handle, &self.seat, mimes.clone(), ());
        if let Some(xwm) = self.x11.wm.as_mut() {
            let _ = xwm.new_selection(SelectionTarget::Clipboard, Some(mimes));
        }
    }

    /// Make the client's primary selection the session's.
    pub(super) fn set_host_primary(&mut self, data: HostClipboard) {
        let mimes = data.clip.mime_types();
        self.selections.primary_serial += 1;
        self.selections.primary_owner = SelectionOwner::RemoteHost;
        self.selections.primary_data = Some(data);
        set_primary_selection(&self.display_handle, &self.seat, mimes.clone(), ());
        if let Some(xwm) = self.x11.wm.as_mut() {
            let _ = xwm.new_selection(SelectionTarget::Primary, Some(mimes));
        }
    }

    /// Tell clients a selection that was read on another thread.
    pub(super) fn selection_read(&mut self, event: CompositorEvent) {
        if self.is_current_selection(&event) {
            let sent = match &event {
                CompositorEvent::ClipboardOffer { .. } => &mut self.selections.sent_clipboard,
                _ => &mut self.selections.sent_primary,
            };
            *sent = Some(event.clone());
            let _ = self.event_tx.send(event);
        }
    }

    /// Have the owner of the clipboard or drag offered as `offer_id` write its data to `fd`.
    /// Returns whether the offer is still current.
    pub(super) fn read_offer(&mut self, offer_id: u64, mime: String, fd: OwnedFd) -> bool {
        if self.selections.owned_offer == Some(offer_id) {
            self.request_owned_clipboard(mime, fd);
            true
        } else {
            self.read_outgoing_drag(offer_id, mime, fd)
        }
    }

    /// Answer a session app's paste of type `mime` from the client's selection `ty`: locally
    /// held data right away, anything else fetched from the client.
    pub(super) fn serve_host_selection(&self, ty: SelectionTarget, mime: &str, fd: OwnedFd) {
        let data = match ty {
            SelectionTarget::Clipboard => &self.selections.clipboard_data,
            SelectionTarget::Primary => &self.selections.primary_data,
        };
        let Some(data) = data else {
            return;
        };
        match data.clip.serve(mime) {
            Serve::Bytes(bytes) => {
                std::thread::spawn(move || write_selection_fd_timeout(fd, &bytes));
            }
            Serve::Fetch(owner_mime) => (data.fetch.0)(data.clip.offer_id, owner_mime, fd),
            Serve::PortalFiles(paths) => write_portal_key(paths, fd),
            Serve::Nothing => {}
        }
    }

    /// Have the session app owning the clipboard write type `mime` to `fd`.
    fn request_owned_clipboard(&mut self, mime: String, fd: OwnedFd) {
        match self.selections.clipboard_owner {
            SelectionOwner::WaylandClient => {
                let _ = request_data_device_client_selection(&self.seat, mime, fd);
                let _ = self.display_handle.flush_clients();
            }
            SelectionOwner::X11Client => self.request_x11_clipboard(mime, fd),
            SelectionOwner::RemoteHost | SelectionOwner::None => {}
        }
    }

    /// Have the X11 clipboard owner write type `mime` to `fd`, over our own X connection
    /// (see `x11_selection` for why not `X11Wm::send_selection`).
    fn request_x11_clipboard(&self, mime: String, fd: OwnedFd) {
        let Some(display) = self.x11.display.clone() else {
            return;
        };
        std::thread::spawn(move || display.read_clipboard_to(&mime, &fd, usize::MAX));
    }
}

/// What to read from an app's new clipboard selection before offering it to the client:
/// its file list when it offers one, and its text (sent along when small). Every other
/// type is read only when the client pastes it.
pub(super) struct ClipboardRequest {
    pub(super) offer_id: u64,
    mimes: Vec<String>,
    uri_list: bool,
    text_mime: Option<String>,
}

impl ClipboardRequest {
    pub(super) fn for_mimes(mime_types: &[String]) -> Option<Self> {
        let req = Self {
            offer_id: oriel_proto::xfer::random_u64(),
            mimes: oriel_proto::selection::proxyable_mimes(mime_types),
            uri_list: mime_types
                .iter()
                .any(|m| m == oriel_proto::xfer::URI_LIST_MIME),
            text_mime: pick_preferred_text_mime(mime_types),
        };
        (req.uri_list || req.text_mime.is_some() || !req.mimes.is_empty()).then_some(req)
    }

    /// Ask the owner for the file list and text through `request` (which hands it the
    /// write end of a pipe), then read them on a worker thread and emit the clipboard
    /// offer.
    pub(super) fn spawn_reader(
        self,
        read: CalloopSender<CompositorCommand>,
        mut request: impl FnMut(String, OwnedFd) -> bool,
    ) {
        let mut open = |mime: String| -> Option<OwnedFd> {
            let (read_pipe, write_pipe) = std::io::pipe().ok()?;
            request(mime, write_pipe.into()).then(|| read_pipe.into())
        };
        let uri_fd = if self.uri_list {
            open(oriel_proto::xfer::URI_LIST_MIME.to_string())
        } else {
            None
        };
        let text_fd = self.text_mime.clone().and_then(&mut open);
        let Self {
            offer_id, mimes, ..
        } = self;
        std::thread::spawn(move || {
            let body = uri_fd
                .and_then(|fd| oriel_proto::read_whole_selection_text(fd, SELECTION_IO_TIMEOUT));
            let paths = body.and_then(|body| oriel_proto::xfer::parse_file_uri_list(&body));
            let text = text_fd.and_then(|fd| {
                let (buf, complete) = oriel_proto::read_selection_fd_max(
                    fd,
                    SELECTION_IO_TIMEOUT,
                    oriel_proto::selection::INLINE_TEXT_MAX,
                );
                complete.then(|| String::from_utf8(buf).ok()).flatten()
            });
            let offer = CompositorEvent::ClipboardOffer {
                offer_id,
                mimes,
                text,
                paths,
            };
            let _ = read.send(CompositorCommand::SelectionRead(offer));
        });
    }
}

pub(super) fn pick_preferred_text_mime(mime_types: &[String]) -> Option<String> {
    SUPPORTED_TEXT_MIMES
        .iter()
        .find(|&&m| mime_types.iter().any(|t| t == m))
        .map(|&m| m.to_string())
}

/// Read up to `MAX_SELECTION_BYTES` of UTF-8 text from a selection pipe with a
/// bounded `poll(2)` deadline so a misbehaving peer cannot leak threads or RAM.
/// Text cut short by the limits is still returned.
pub(super) fn read_selection_fd_bounded(fd: OwnedFd) -> Option<String> {
    let (buf, _complete) = oriel_proto::read_selection_fd(fd, SELECTION_IO_TIMEOUT);
    String::from_utf8(buf).ok().filter(|s| !s.is_empty())
}

/// Connection to the session bus for FileTransfer portal transfers, kept for the server's
/// lifetime: the portal ends a transfer when the connection that started it closes.
fn session_portal_bus() -> Result<zbus::blocking::Connection> {
    static BUS: Mutex<Option<zbus::blocking::Connection>> = Mutex::new(None);
    let mut slot = BUS.lock().unwrap();
    if let Some(bus) = slot.as_ref() {
        return Ok(bus.clone());
    }
    let addr = crate::session::session_dbus_address().context("the session has no D-Bus")?;
    let bus = zbus::blocking::connection::Builder::address(addr.as_str())?.build()?;
    *slot = Some(bus.clone());
    Ok(bus)
}

/// Answer a sandboxed session app's request for the client's files: register them with
/// the session's FileTransfer portal and write the key to `fd`, on a worker thread.
pub(super) fn write_portal_key(paths: Vec<PathBuf>, fd: OwnedFd) {
    std::thread::spawn(move || {
        let key = session_portal_bus()
            .and_then(|bus| oriel_proto::selection::portal_transfer_key(&bus, &paths));
        match key {
            Ok(key) => write_selection_fd_timeout(fd, &key),
            Err(err) => {
                warn!(error = %format!("{err:#}"), "FileTransfer portal registration failed")
            }
        }
    });
}

/// Write selection bytes to `fd` with a bounded `poll(2)` deadline so a stalled
/// reader cannot pin a worker thread indefinitely.
pub(super) fn write_selection_fd_timeout(fd: OwnedFd, bytes: &[u8]) {
    write_fd_idle(fd.as_raw_fd(), bytes, SELECTION_IO_TIMEOUT);
}

/// Write all of `bytes` to `raw`, giving up when the reader takes no data for `idle` (so a
/// stalled reader cannot pin a thread, while a slow one still gets everything). `false`
/// when not everything was written.
pub(crate) fn write_fd_idle(raw: std::os::fd::RawFd, bytes: &[u8], idle: Duration) -> bool {
    // Non-blocking, so a write never waits past the poll for more room than there is.
    // SAFETY: fcntl on a valid fd.
    unsafe {
        let flags = libc::fcntl(raw, libc::F_GETFL);
        if flags >= 0 {
            libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
    let mut deadline = Instant::now() + idle;
    let mut written = 0;
    while written < bytes.len() {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return false;
        }
        let mut pfd = libc::pollfd {
            fd: raw,
            events: libc::POLLOUT,
            revents: 0,
        };
        let timeout_ms = rem.as_millis().max(1).min(i32::MAX as u128) as i32;
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        if rc == 0 || (pfd.revents & (libc::POLLERR | libc::POLLHUP)) != 0 {
            return false;
        }
        let n = unsafe {
            libc::write(
                raw,
                bytes[written..].as_ptr().cast::<libc::c_void>(),
                bytes.len() - written,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error().kind();
            if err == std::io::ErrorKind::WouldBlock || err == std::io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        if n == 0 {
            return false;
        }
        written += n as usize;
        deadline = Instant::now() + idle;
    }
    true
}

impl SelectionHandler for AppState {
    type SelectionUserData = ();

    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        let is_clipboard = ty == SelectionTarget::Clipboard;
        if is_clipboard {
            self.selections.clipboard_data = None;
            self.selections.owned_offer = None;
            self.selections.clipboard_owner = if source.is_some() {
                SelectionOwner::WaylandClient
            } else {
                SelectionOwner::None
            };
        } else {
            self.selections.primary_data = None;
            self.selections.primary_serial += 1;
            self.selections.primary_owner = if source.is_some() {
                SelectionOwner::WaylandClient
            } else {
                SelectionOwner::None
            };
        }

        if let Some(src) = source {
            let mime_types = src.mime_types();
            if let Some(xwm) = self.x11.wm.as_mut() {
                let _ = xwm.new_selection(ty, Some(mime_types.clone()));
            }
            // Note: Smithay invokes `SelectionHandler::new_selection` BEFORE storing the new
            // `OfferReplySource::Client(source)` into `SeatData`.
            // Defer requesting client selection until right after dispatch finishes.
            if is_clipboard {
                self.selections.pending_clipboard = ClipboardRequest::for_mimes(&mime_types);
                self.selections.owned_offer = self
                    .selections
                    .pending_clipboard
                    .as_ref()
                    .map(|r| r.offer_id);
            } else if let Some(mime) = pick_preferred_text_mime(&mime_types) {
                self.selections.pending_primary_mime = Some(mime);
            }
        } else if let Some(xwm) = self.x11.wm.as_mut() {
            let _ = xwm.new_selection(ty, None);
        }
    }

    fn send_selection(
        &mut self,
        ty: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
        _seat: Seat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
        let owner = match ty {
            SelectionTarget::Clipboard => self.selections.clipboard_owner,
            SelectionTarget::Primary => self.selections.primary_owner,
        };
        match owner {
            SelectionOwner::RemoteHost => self.serve_host_selection(ty, &mime_type, fd),
            SelectionOwner::X11Client if ty == SelectionTarget::Clipboard => {
                self.request_x11_clipboard(mime_type, fd);
            }
            SelectionOwner::X11Client => {
                if let Some(xwm) = self.x11.wm.as_mut() {
                    if let Err(err) = xwm.send_selection(ty, mime_type, fd) {
                        debug!(error = ?err, ?ty, "X11Wm::send_selection failed for Wayland client");
                    }
                }
            }
            SelectionOwner::WaylandClient | SelectionOwner::None => {}
        }
    }
}

impl AppState {
    pub(super) fn poll_pending_selections(&mut self) {
        if let Some(req) = self.selections.pending_clipboard.take() {
            let seat = self.seat.clone();
            req.spawn_reader(self.cmd_tx.clone(), |mime, fd| {
                request_data_device_client_selection(&seat, mime, fd).is_ok()
            });
            let _ = self.display_handle.flush_clients();
        }
        if let Some(mime) = self.selections.pending_primary_mime.take() {
            if let Ok((read_pipe, write_pipe)) = std::io::pipe() {
                let write_fd: OwnedFd = write_pipe.into();
                if request_primary_client_selection(&self.seat, mime, write_fd).is_ok() {
                    let _ = self.display_handle.flush_clients();
                    let (read, serial) = (self.cmd_tx.clone(), self.selections.primary_serial);
                    let read_fd: OwnedFd = read_pipe.into();
                    std::thread::spawn(move || {
                        if let Some(text) = read_selection_fd_bounded(read_fd) {
                            let text = CompositorEvent::PrimarySelectionText { serial, text };
                            let _ = read.send(CompositorCommand::SelectionRead(text));
                        }
                    });
                }
            }
        }
    }
}

impl DataControlHandler for AppState {
    fn data_control_state(&mut self) -> &mut DataControlState {
        &mut self.data_control_state
    }
}

impl PrimarySelectionHandler for AppState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

impl DataDeviceHandler for AppState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_preferred_text_mime_prefers_utf8_over_legacy() {
        let mimes = vec![
            "STRING".to_string(),
            "text/plain".to_string(),
            "text/plain;charset=utf-8".to_string(),
        ];
        assert_eq!(
            pick_preferred_text_mime(&mimes).as_deref(),
            Some("text/plain;charset=utf-8")
        );
        assert_eq!(pick_preferred_text_mime(&["image/png".to_string()]), None);
    }

    #[test]
    fn selection_fd_helpers_roundtrip_text() {
        let (read_pipe, write_pipe) = std::io::pipe().unwrap();
        let write_fd: OwnedFd = write_pipe.into();
        let read_fd: OwnedFd = read_pipe.into();
        write_selection_fd_timeout(write_fd, b"hello xwayland");
        assert_eq!(
            read_selection_fd_bounded(read_fd).as_deref(),
            Some("hello xwayland")
        );
    }
}
