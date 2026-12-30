//! Drag and drop: the client's over the session's apps, and an app's that leaves the session.

use std::cell::Cell;
use std::os::unix::io::OwnedFd;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use calloop::timer::{TimeoutAction, Timer};
use rustix::event::PollFlags;
use rustix::io::Errno;
use shakkei_proto::selection::{ReceivedClipboard, Serve};
use shakkei_proto::WindowId;
use smithay::backend::input::{ButtonState, InputTime};
use smithay::input::dnd::{
    DnDGrab, DndAction, DndGrabHandler, DndTarget, GrabType, Source, SourceMetadata,
};
use smithay::input::pointer::{
    ButtonEvent, Focus, GrabStartData as PointerGrabStartData, MotionEvent,
};
use smithay::input::Seat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::{IsAlive, Logical, Point, Serial, SERIAL_COUNTER};
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use super::events::{CompositorEvent, SelectionFetcher};
use super::input::BTN_LEFT;
use super::selection::{
    wait_for_fd, write_fd_idle, write_portal_key, write_selection_fd_timeout, SELECTION_IO_TIMEOUT,
};
use super::AppState;

/// The drags that cross between the session and the client.
#[derive(Default)]
pub(super) struct Drags {
    /// The client's drag in progress over the session's apps, see `start_host_drag`.
    host: Option<Arc<HostDragState>>,
    /// A session app's drag continued on the client's desktop: our id for its data and the
    /// app's source, which the client reads from (see `CompositorCommand::ReadSelection`).
    pub(super) outgoing: Option<OutgoingDrag>,
    /// The source of the drag in the session that `note_drag_source` last looked at (its
    /// address), so each drag is looked at once.
    seen_source: Option<usize>,
    /// An X11 app's drag whose file list is being read: set once read (see
    /// `settle_x11_drag`).
    pub(super) x11_settling: Option<Arc<AtomicBool>>,
}

impl Drags {
    /// An X11 app's drag is being read (see `settle_x11_drag`): the client's pointer moves
    /// are replayed by `resume_x11_drag`.
    pub(super) fn holds_pointer(&self) -> bool {
        self.x11_settling.is_some()
    }

    /// The client's pointer is over a remote window.
    pub(super) fn back_over_a_window(&mut self) {
        if let Some(drag) = &mut self.outgoing {
            drag.outside = false;
        }
    }
}

impl AppState {
    /// Drag the client's files over the session's apps: a compositor-side drag that the
    /// client moves and drops (`DragMotion`, `DragDrop`).
    pub(super) fn start_host_drag(
        &mut self,
        window_id: WindowId,
        x: f64,
        y: f64,
        source: HostDragSource,
        serial: Serial,
        time_ms: u32,
    ) {
        self.cancel_host_drag(serial, time_ms);
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        if pointer.is_grabbed() {
            // A drag or other grab inside the session is in progress. Dropping the source
            // tells the client the drag is over.
            return;
        }
        let (focus, location) = self.pointer_target(window_id, x, y);
        self.drags.host = Some(source.state.clone());
        let grab = DnDGrab::new_pointer(
            &self.display_handle,
            PointerGrabStartData {
                focus: None,
                button: BTN_LEFT,
                location,
            },
            source,
            self.seat.clone(),
        );
        pointer.set_grab(self, grab, serial, Focus::Keep);
        // Enter the surface under the pointer.
        pointer.motion(
            self,
            focus,
            &MotionEvent {
                location,
                serial,
                time: InputTime::from_millis(time_ms),
            },
        );
        pointer.frame(self);
        let _ = self.display_handle.flush_clients();
    }

    pub(super) fn move_host_drag(
        &mut self,
        window_id: WindowId,
        x: f64,
        y: f64,
        serial: Serial,
        time_ms: u32,
    ) {
        if self.host_drag_active() {
            self.move_pointer(window_id, x, y, serial, time_ms);
        }
    }

    pub(super) fn drop_host_drag(&mut self, serial: Serial, time_ms: u32) {
        if self.host_drag_active() {
            // The drag grab drops once no button is held.
            self.emit_raw_pointer_button(serial, time_ms, BTN_LEFT, false);
        }
    }

    /// Have the app whose drag is offered as `offer_id` write its data to `fd`. Returns
    /// whether that drag still goes on.
    pub(super) fn read_outgoing_drag(&mut self, offer_id: u64, mime: String, fd: OwnedFd) -> bool {
        let drag = self.drags.outgoing.as_ref();
        let Some(drag) = drag.filter(|d| d.offer_id == offer_id) else {
            return false;
        };
        match &drag.data {
            DragData::Source(source) => source.send(&mime, fd),
            DragData::X11(requests) => {
                let _ = requests.send((mime, fd));
            }
        }
        let _ = self.display_handle.flush_clients();
        true
    }

    /// Hold an X11 app's drag still while its file list is read (the first read of its data),
    /// and resume it after; returns the flag to set once read.
    ///
    /// Qt answers a read of its drag's data only when the read carries the time of the
    /// latest XdndPosition it sent. That changes on every pointer move, and once the drag
    /// is over Qt's own window its positions never leave the app, so no time we could use
    /// is known. Until the list is read, the drag does not enter X11 windows (which would
    /// unmap smithay's XDND proxy), so the proxy stays the app's target and smithay sees each
    /// position, and the client's pointer moves are held back, so the app sends no new one.
    fn settle_x11_drag(&mut self) -> Arc<AtomicBool> {
        let settled = Arc::new(AtomicBool::new(false));
        self.drags.x11_settling = Some(Arc::clone(&settled));
        let flag = Arc::clone(&settled);
        let deadline = Instant::now() + X11_DRAG_SETTLE_MAX;
        let inserted = self.loop_handle.insert_source(
            Timer::from_duration(X11_DRAG_SETTLE_POLL),
            move |_, _, state| {
                let current = state
                    .drags
                    .x11_settling
                    .as_ref()
                    .is_some_and(|f| Arc::ptr_eq(f, &flag));
                if !current {
                    return TimeoutAction::Drop;
                }
                if !flag.load(Ordering::Acquire) && Instant::now() < deadline {
                    return TimeoutAction::ToDuration(X11_DRAG_SETTLE_POLL);
                }
                state.drags.x11_settling = None;
                state.resume_x11_drag();
                TimeoutAction::Drop
            },
        );
        if let Err(err) = inserted {
            warn!(error = %err, "cannot hold an X11 drag while reading its files");
            self.drags.x11_settling = None;
        }
        settled
    }

    /// Let a drag held by `settle_x11_drag` go on: enter the window under the pointer
    /// again (now through smithay's X11 handling) at the client's latest position.
    fn resume_x11_drag(&mut self) {
        let Some((window_id, x, y)) = self.last_pointer_motion else {
            return;
        };
        if self
            .drags
            .outgoing
            .as_ref()
            .is_some_and(|d| d.outside || d.ending)
        {
            return;
        }
        let serial = SERIAL_COUNTER.next_serial();
        let time_ms = self.start_time.elapsed().as_millis() as u32;
        self.pointer_to_nowhere(serial, time_ms);
        self.pointer_motion(window_id, x, y, serial, time_ms);
        let _ = self.display_handle.flush_clients();
    }

    /// The client's continuation of a session app's drag left the remote windows: move the
    /// session's drag off every surface.
    ///
    /// An X11 app's drag (XDND) picks its target itself, on pointer moves: it still has the
    /// window the drag left as its target, which `end_outgoing_drag` would drop on. Leaving
    /// the app's surfaces maps smithay's XDND proxy over everything; once XWayland has
    /// mapped it, a small move makes the app pick the proxy, which refuses drops.
    pub(super) fn outgoing_drag_left(&mut self, serial: Serial, time_ms: u32) {
        let Some(drag) = self.drags.outgoing.as_mut() else {
            return;
        };
        drag.outside = true;
        let offer_id = drag.offer_id;
        let x11 = matches!(drag.data, DragData::X11(_));
        self.pointer_to_nowhere(serial, time_ms);
        if !x11 {
            return;
        }
        self.after_xdnd_retarget(offer_id, |state, serial, time_ms| {
            if state.drags.outgoing.as_ref().is_some_and(|d| d.outside) {
                state.pointer_to_nowhere_moved(serial, time_ms, (1.0, 0.0));
            }
        });
    }

    /// The client's continuation of a session app's drag ended outside the remote windows:
    /// release the button over no surface, which ends the session's drag without a drop.
    ///
    /// For an X11 app, first move the pointer again (see `outgoing_drag_left`) and release
    /// only after a delay: ending the grab unmaps smithay's XDND proxy over its own X11
    /// connection, which XWayland can handle before the move, and an app that never saw
    /// the proxy as its target drops on its own window.
    pub(super) fn end_outgoing_drag(&mut self, serial: Serial, time_ms: u32) {
        let Some(drag) = self.drags.outgoing.as_mut().filter(|d| !d.ending) else {
            return;
        };
        drag.ending = true;
        let offer_id = drag.offer_id;
        let x11 = matches!(drag.data, DragData::X11(_));
        let release = |state: &mut Self, serial: Serial, time_ms: u32| {
            state.pressed_buttons.remove(&BTN_LEFT);
            if let Some(pointer) = state.seat.get_pointer() {
                pointer.button(
                    state,
                    &ButtonEvent {
                        serial,
                        time: InputTime::from_millis(time_ms),
                        button: BTN_LEFT,
                        state: ButtonState::Released,
                    },
                );
                pointer.frame(state);
            }
        };
        if x11 {
            self.pointer_to_nowhere_moved(serial, time_ms, (-1.0, 0.0));
            self.after_xdnd_retarget(offer_id, release);
        } else {
            self.pointer_to_nowhere(serial, time_ms);
            release(self, serial, time_ms);
        }
    }

    /// Whether the client's pointer input must not reach the session's apps: a drag that
    /// ended outside the remote windows has yet to end in the session.
    pub(super) fn outgoing_drag_ending(&self) -> bool {
        self.drags.outgoing.as_ref().is_some_and(|d| d.ending)
    }

    /// Run `step` after [`XDND_RETARGET_DELAY`], if the outgoing drag `offer_id` is still
    /// in progress then.
    fn after_xdnd_retarget(
        &mut self,
        offer_id: u64,
        step: impl FnOnce(&mut Self, Serial, u32) + 'static,
    ) {
        let step = Rc::new(Cell::new(Some(step)));
        let timed_step = Rc::clone(&step);
        let inserted = self.loop_handle.insert_source(
            Timer::from_duration(XDND_RETARGET_DELAY),
            move |_, _, state| {
                let current = state
                    .drags
                    .outgoing
                    .as_ref()
                    .is_some_and(|d| d.offer_id == offer_id);
                if let Some(step) = timed_step.take().filter(|_| current) {
                    let time_ms = state.start_time.elapsed().as_millis() as u32;
                    step(state, SERIAL_COUNTER.next_serial(), time_ms);
                    let _ = state.display_handle.flush_clients();
                }
                TimeoutAction::Drop
            },
        );
        if let Err(err) = inserted {
            warn!(error = %err, "cannot delay ending a drag; ending it now");
            if let Some(step) = step.take() {
                let time_ms = self.start_time.elapsed().as_millis() as u32;
                step(self, SERIAL_COUNTER.next_serial(), time_ms);
            }
        }
    }

    /// Whether the client's drag over the session's apps is in progress (not yet dropped
    /// or cancelled).
    fn host_drag_active(&self) -> bool {
        self.drags
            .host
            .as_ref()
            .is_some_and(|d| d.active.load(Ordering::Acquire))
    }

    /// End an active host drag without dropping (it left the window).
    pub(super) fn cancel_host_drag(&mut self, serial: Serial, time_ms: u32) {
        if !self.host_drag_active() {
            self.drags.host = None;
            return;
        }
        if let Some(pointer) = self.seat.get_pointer() {
            // Leave the target first, so ending the grab does not drop on it.
            let location = pointer.current_location();
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location,
                    serial,
                    time: InputTime::from_millis(time_ms),
                },
            );
            pointer.unset_grab(self, serial, InputTime::from_millis(time_ms));
            pointer.frame(self);
        }
        self.drags.host = None;
    }

    /// A drag in the session met its first target (`DndFocus::enter`): if a session app
    /// started it with data other apps understand, offer it to the client, which continues
    /// it on its desktop when it leaves the remote windows. Drags of app-internal types stay
    /// in the session. Works for Wayland and X11 (XDND) sources alike.
    pub(super) fn note_drag_source<S: Source>(&mut self, source: &Arc<S>) {
        if std::any::TypeId::of::<S>() == std::any::TypeId::of::<HostDragSource>() {
            // The client's own drag.
            return;
        }
        let addr = Arc::as_ptr(source) as *const () as usize;
        if self.drags.seen_source == Some(addr) {
            return;
        }
        self.drags.seen_source = Some(addr);
        self.drags.outgoing = None;
        let mime_types = source
            .metadata()
            .map(|meta| meta.mime_types)
            .unwrap_or_default();
        if !shakkei_proto::selection::has_interchange_mime(&mime_types) {
            return;
        }
        let has_uri_list = mime_types
            .iter()
            .any(|m| m == shakkei_proto::xfer::URI_LIST_MIME);
        let x11 = self
            .x11
            .wm
            .as_ref()
            .is_some_and(|xwm| source.is_client_local(&xwm.id()));
        let source: Arc<dyn Source> = source.clone();
        let uri_pipe = std::io::pipe().ok().filter(|_| has_uri_list);
        let mut settled = None;
        let (data, uri_list) = if x11 {
            if has_uri_list {
                settled = Some(self.settle_x11_drag());
            }
            let (requests, queue) = std::sync::mpsc::channel();
            let x11_source = Arc::clone(&source);
            std::thread::spawn(move || serve_x11_drag(x11_source, queue));
            let uri_list = uri_pipe.map(|(read_pipe, write_pipe)| {
                let _ = requests.send((
                    shakkei_proto::xfer::URI_LIST_MIME.to_string(),
                    write_pipe.into(),
                ));
                read_pipe
            });
            (DragData::X11(requests), uri_list)
        } else {
            let uri_list = uri_pipe.map(|(read_pipe, write_pipe)| {
                source.send(shakkei_proto::xfer::URI_LIST_MIME, write_pipe.into());
                read_pipe
            });
            let _ = self.display_handle.flush_clients();
            (DragData::Source(source), uri_list)
        };
        let offer_id = shakkei_proto::xfer::random_u64();
        self.drags.outgoing = Some(OutgoingDrag {
            offer_id,
            data,
            outside: false,
            ending: false,
        });
        let window_id = self.focused_window_id;
        let mimes = shakkei_proto::selection::proxyable_mimes(&mime_types);
        let event_tx = self.event_tx.clone();
        debug!(window_id, ?mimes, "a session drag can leave the session");
        std::thread::spawn(move || {
            let started = Instant::now();
            let read_files = uri_list.is_some();
            let paths = uri_list
                .and_then(|pipe| {
                    shakkei_proto::read_whole_selection_text(pipe.into(), SELECTION_IO_TIMEOUT)
                })
                .and_then(|body| shakkei_proto::xfer::parse_file_uri_list(&body));
            let took = started.elapsed();
            if read_files && (paths.is_none() || took > Duration::from_millis(500)) {
                // The client continues the drag only while its button is held, and without
                // the files the drop gets none.
                info!(
                    x11 = settled.is_some(),
                    files = paths.as_ref().map(Vec::len),
                    took_ms = took.as_millis() as u64,
                    "reading a drag's file list failed or was slow"
                );
            }
            if let Some(settled) = settled {
                settled.store(true, Ordering::Release);
            }
            let _ = event_tx.send(CompositorEvent::DragOffer {
                window_id,
                offer_id,
                mimes,
                paths,
            });
        });
    }
}

/// A session app's drag continued on the client's desktop, see `AppState::note_drag_source`.
pub(super) struct OutgoingDrag {
    pub(super) offer_id: u64,
    pub(super) data: DragData,
    /// The client's drag is outside the remote windows (`OutgoingDragLeave`).
    pub(super) outside: bool,
    /// It ended there (`OutgoingDragEnd`): the session's drag ends without a drop once the
    /// held button is released, after a delay for an X11 app (see `end_outgoing_drag`).
    /// Until then the client's pointer input must not reach the session.
    ending: bool,
}

/// Where the data of an [`OutgoingDrag`] comes from.
pub(super) enum DragData {
    /// A Wayland app's drag: its source.
    Source(Arc<dyn Source>),
    /// An X11 app's drag (smithay's XDND source): reads queued for `serve_x11_drag`.
    X11(std::sync::mpsc::Sender<(String, OwnedFd)>),
}

/// How often a drag held by `AppState::settle_x11_drag` checks whether it can go on.
const X11_DRAG_SETTLE_POLL: Duration = Duration::from_millis(10);

/// The longest a drag is held by `AppState::settle_x11_drag`.
const X11_DRAG_SETTLE_MAX: Duration = Duration::from_secs(3);

/// How long an X11 app's drag is left alone before its first read, for smithay to see the
/// position the app sent for the last pointer move (see `AppState::settle_x11_drag`).
const X11_DRAG_QUIET: Duration = Duration::from_millis(50);

/// How long a read of an X11 app's drag may go without data before it is given up.
const X11_DRAG_READ_IDLE: Duration = Duration::from_secs(15);

/// Serve the reads of an X11 app's drag one at a time, until the drag is over (the queue
/// closes). Smithay's XDND source converts into one property of its proxy window, so a
/// second read in flight would take over the first one's. Smithay closes its end of the
/// pipe when the data is all written or the app refused, which starts the next read.
///
/// The reads go through smithay rather than our own X11 connection (`x11_selection`)
/// because Qt only answers a conversion stamped with the time of its latest XdndPosition,
/// which only the drag's target (smithay's proxy) sees.
fn serve_x11_drag(source: Arc<dyn Source>, queue: std::sync::mpsc::Receiver<(String, OwnedFd)>) {
    std::thread::sleep(X11_DRAG_QUIET);
    for (mime, fd) in queue {
        let Ok((read_pipe, write_pipe)) = std::io::pipe() else {
            continue;
        };
        source.send(&mime, write_pipe.into());
        relay_fd(read_pipe.into(), &fd, X11_DRAG_READ_IDLE);
    }
}

/// Copy `from` into `to` until `from` ends, or either side stalls for `idle`.
fn relay_fd(from: OwnedFd, to: &OwnedFd, idle: Duration) {
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        match wait_for_fd(&from, PollFlags::IN, idle) {
            Err(Errno::INTR) => continue,
            Ok(ready) if !ready.is_empty() => {}
            _ => return,
        }
        match rustix::io::read(&from, &mut buf[..]) {
            Err(Errno::INTR) => {}
            Ok(n) if n > 0 && write_fd_idle(to, &buf[..n], idle) => {}
            _ => return,
        }
    }
}

/// How long an X11 app gets to see a pointer move, and pick smithay's XDND proxy as its
/// drag's target, before the next step of ending the drag (see `end_outgoing_drag`).
const XDND_RETARGET_DELAY: Duration = Duration::from_millis(150);

/// What the client is dragging over the session's apps: the source of a compositor-side
/// drag (`AppState::start_host_drag`).
pub(super) struct HostDragSource {
    clip: ReceivedClipboard,
    fetch: SelectionFetcher,
    state: Arc<HostDragState>,
}

/// The progress of a [`HostDragSource`], shared with `AppState::host_drag`.
pub(super) struct HostDragState {
    offer_id: u64,
    /// Not yet dropped or cancelled. After a drop the target may still read the data.
    active: AtomicBool,
    /// The client was told the drag is over (`CompositorEvent::DragFinished`).
    finished: AtomicBool,
    event_tx: mpsc::UnboundedSender<CompositorEvent>,
}

impl HostDragState {
    /// Tell the client the drag is over (once), so it can end its local drag.
    fn finish(&self) {
        self.active.store(false, Ordering::Release);
        if !self.finished.swap(true, Ordering::AcqRel) {
            debug!(offer_id = self.offer_id, "the client's drag is over");
            let _ = self.event_tx.send(CompositorEvent::DragFinished {
                offer_id: self.offer_id,
            });
        }
    }
}

impl HostDragSource {
    pub(super) fn new(
        clip: ReceivedClipboard,
        fetch: SelectionFetcher,
        event_tx: mpsc::UnboundedSender<CompositorEvent>,
    ) -> Self {
        let state = Arc::new(HostDragState {
            offer_id: clip.offer_id,
            active: AtomicBool::new(true),
            finished: AtomicBool::new(false),
            event_tx,
        });
        Self { clip, fetch, state }
    }
}

impl Drop for HostDragSource {
    /// Smithay drops the source once no target can read from it any more (a target that
    /// never finishes, for one): the drag is over then too.
    fn drop(&mut self) {
        self.state.finish();
    }
}

impl IsAlive for HostDragSource {
    fn alive(&self) -> bool {
        !self.state.finished.load(Ordering::Acquire)
    }
}

impl Source for HostDragSource {
    fn metadata(&self) -> Option<SourceMetadata> {
        let mut meta = SourceMetadata {
            mime_types: self.clip.mime_types(),
            ..Default::default()
        };
        // Never a move: the client's source would delete what was dragged once dropped.
        meta.dnd_actions.push(DndAction::Copy);
        Some(meta)
    }

    fn choose_action(&self, _action: DndAction) {}

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        match self.clip.serve(mime_type) {
            Serve::Bytes(bytes) => {
                std::thread::spawn(move || write_selection_fd_timeout(fd, &bytes));
            }
            Serve::Fetch(mime) => (self.fetch.0)(self.clip.offer_id, mime, fd),
            Serve::PortalFiles(paths) => write_portal_key(paths, fd),
            Serve::Nothing => {}
        }
    }

    fn drop_performed(&self) {
        self.state.active.store(false, Ordering::Release);
    }

    fn cancel(&self) {
        self.state.finish();
    }

    fn finished(&self) {
        self.state.finish();
    }
}

impl WaylandDndGrabHandler for AppState {
    fn dnd_requested<S: Source>(
        &mut self,
        source: S,
        _icon: Option<WlSurface>,
        seat: Seat<Self>,
        serial: Serial,
        type_: GrabType,
    ) {
        match type_ {
            GrabType::Pointer => {
                let Some(pointer) = seat.get_pointer() else {
                    return source.cancel();
                };
                let Some(start_data) = pointer.grab_start_data() else {
                    return source.cancel();
                };
                let focus = start_data.focus.clone();
                let grab = DnDGrab::new_pointer(&self.display_handle, start_data, source, seat);
                pointer.set_grab(self, grab, serial, Focus::Keep);
                // Enter the drag's own surface now, rather than on the next move: a move off
                // the window right away would enter no surface, and `note_drag_source`
                // (which offers the drag to the client) runs on enter.
                let location = pointer.current_location();
                let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
                pointer.motion(
                    self,
                    focus,
                    &MotionEvent {
                        location,
                        serial,
                        time,
                    },
                );
                pointer.frame(self);
            }
            GrabType::Touch => {
                let Some(touch) = seat.get_touch() else {
                    return source.cancel();
                };
                let Some(start_data) = touch.grab_start_data() else {
                    return source.cancel();
                };
                let grab = DnDGrab::new_touch(&self.display_handle, start_data, source, seat);
                touch.set_grab(self, grab, serial);
            }
        }
    }
}

impl DndGrabHandler for AppState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        _validated: bool,
        _seat: Seat<Self>,
        _location: Point<f64, Logical>,
    ) {
        self.end_session_drag();
    }

    fn cancelled(&mut self, _seat: Seat<Self>, _location: Point<f64, Logical>) {
        self.end_session_drag();
    }
}

impl AppState {
    /// A drag grab in the session ended (dropped or cancelled).
    fn end_session_drag(&mut self) {
        self.drags.outgoing = None;
        self.drags.seen_source = None;
        self.drags.x11_settling = None;
        if !self.host_drag_active() {
            self.drags.host = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};

    use super::*;

    #[test]
    fn a_relay_serves_slow_readers_and_leaves_stalled_ones() {
        let relay = |idle| {
            let (from, mut source) = std::io::pipe().unwrap();
            let (reader, to) = std::io::pipe().unwrap();
            let sent: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
            let data = sent.clone();
            // Fails once the relay is over.
            std::thread::spawn(move || source.write_all(&data));
            let relay = std::thread::spawn(move || relay_fd(from.into(), &to.into(), idle));
            (reader, sent, relay)
        };

        let (mut reader, sent, relayed) = relay(Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(100));
        let mut got = Vec::new();
        reader.read_to_end(&mut got).unwrap();
        assert!(got == sent);
        relayed.join().unwrap();

        let (mut reader, sent, relayed) = relay(Duration::from_millis(100));
        relayed.join().unwrap();
        got.clear();
        reader.read_to_end(&mut got).unwrap();
        assert!(got.len() < sent.len() && sent.starts_with(&got));
    }
}
