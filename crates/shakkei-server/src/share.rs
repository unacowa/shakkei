//! Shared windows as `PipeWire` streams. They run in the event loop of whoever draws them.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::cell::Cell;
use std::os::fd::{AsFd, BorrowedFd};
use std::rc::Rc;
use std::time::Duration;

use anyhow::{Context, Result};
use pipewire as pw;
use pw::core::{CoreRc, Listener};
use pw::loop_::Timeout;
use pw::main_loop::MainLoopRc;
use pw::properties::properties;
use pw::spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use pw::spa::param::video::{VideoFormat, VideoInfoRaw};
use pw::spa::param::ParamType;
use pw::spa::pod::{object, property, Object, Pod};
use pw::spa::utils::{Direction, Fraction, Rectangle, SpaTypes};
use pw::stream::{StreamFlags, StreamListener, StreamRc, StreamState};
use shakkei_desktop::share::Node;
use tracing::{debug, info, warn};

use crate::video_node::{picture_buffers, serialize};

/// Names the node. Not after the window: every program can read it.
const NODE_NAME: &str = "shakkei-shared-window";
/// Apps draw at this rate at most.
const MAX_FPS: u32 = 60;
const BYTES_PER_PIXEL: u32 = 4;

/// A connection to `PipeWire`.
pub(crate) struct PipeWire {
    _listener: Listener,
    core: CoreRc,
    mainloop: MainLoopRc,
    lost: Rc<Cell<bool>>,
}

impl PipeWire {
    pub(crate) fn connect() -> Result<Self> {
        pw::init();
        let mainloop = MainLoopRc::new(None).context("PipeWire main loop")?;
        let context = pw::context::ContextRc::new(&mainloop, None).context("PipeWire context")?;
        let core = context.connect_rc(None).context("PipeWire connection")?;
        let lost = Rc::new(Cell::new(false));
        let is_lost = Rc::clone(&lost);
        let listener = core
            .add_listener_local()
            .error(move |id, _, res, message| {
                if id == pw::core::PW_ID_CORE {
                    warn!(res, message, "lost PipeWire, and the shared windows");
                    is_lost.set(true);
                }
            })
            .register();
        Ok(Self {
            _listener: listener,
            core,
            mainloop,
            lost,
        })
    }

    /// What is readable when [`Self::dispatch`] has something to do.
    pub(crate) fn event_fd(&self) -> EventFd {
        EventFd(self.mainloop.clone())
    }

    /// Do what is due. Returns whether the connection still stands.
    pub(crate) fn dispatch(&self) -> bool {
        self.mainloop
            .loop_()
            .iterate(Timeout::Finite(Duration::ZERO));
        !self.lost.get()
    }
}

pub(crate) struct EventFd(MainLoopRc);

impl AsFd for EventFd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.loop_().fd()
    }
}

/// What the callbacks of a stream find out.
#[derive(Default)]
struct Status {
    /// Apps can connect to the node.
    ready: Cell<bool>,
    /// An app is connected and takes pictures.
    streaming: Cell<bool>,
    failed: Cell<bool>,
    /// The size agreed on with that app.
    size: Cell<Option<(u32, u32)>>,
    /// It has not been sent the window as it is now.
    outdated: Cell<bool>,
}

/// The stream of one window.
pub(crate) struct WindowStream {
    _listener: StreamListener<()>,
    stream: StreamRc,
    status: Rc<Status>,
    /// The size last offered to the app.
    offered: (u32, u32),
    pictures: u64,
}

impl WindowStream {
    pub(crate) fn new(pipewire: &PipeWire, size: (u32, u32)) -> Result<Self> {
        let properties = properties! { *pw::keys::NODE_NAME => NODE_NAME };
        let stream = StreamRc::new(pipewire.core.clone(), NODE_NAME, properties)
            .context("PipeWire stream")?;
        let status = Rc::new(Status::default());
        let (on_state, on_param) = (Rc::clone(&status), Rc::clone(&status));
        let listener = stream
            .add_local_listener::<()>()
            .state_changed(move |_, (), _, state| {
                debug!(?state, "shared window");
                on_state.streaming.set(state == StreamState::Streaming);
                match state {
                    StreamState::Paused => on_state.ready.set(true),
                    StreamState::Streaming => on_state.outdated.set(true),
                    StreamState::Error(_) => on_state.failed.set(true),
                    _ => {}
                }
            })
            .param_changed(move |stream, (), id, param| {
                if id != ParamType::Format.as_raw() {
                    return;
                }
                let mut info = VideoInfoRaw::new();
                let agreed = param.filter(|param| info.parse(param).is_ok());
                let size = agreed.map(|_| (info.size().width, info.size().height));
                on_param.size.set(size);
                on_param.outdated.set(true);
                if let Some(Ok(buffers)) = size.and_then(window_buffers).map(serialize) {
                    let _ = Pod::from_bytes(&buffers).map(|pod| stream.update_params(&mut [pod]));
                }
            })
            .register()
            .context("PipeWire stream listener")?;
        let format = serialize(window_format(size))?;
        let format = Pod::from_bytes(&format).context("invalid format")?;
        stream
            .connect(
                Direction::Output,
                None,
                StreamFlags::DRIVER | StreamFlags::MAP_BUFFERS,
                &mut [format],
            )
            .context("PipeWire stream connection")?;
        Ok(Self {
            _listener: listener,
            stream,
            status,
            offered: size,
            pictures: 0,
        })
    }

    /// What apps connect to, once they can.
    pub(crate) fn node(&self) -> Option<Node> {
        let serial = self.stream.properties().get(*pw::keys::OBJECT_SERIAL);
        self.status.ready.get().then_some(Node {
            id: self.stream.node_id(),
            serial: serial.and_then(|serial| serial.parse().ok()),
            width: i32::try_from(self.offered.0).ok()?,
            height: i32::try_from(self.offered.1).ok()?,
        })
    }

    pub(crate) fn has_failed(&self) -> bool {
        self.status.failed.get()
    }

    /// The window looks different now.
    pub(crate) fn outdate(&self) {
        self.status.outdated.set(true);
    }

    /// Whether the app is to get a new picture.
    pub(crate) fn wants_picture(&self) -> bool {
        self.status.streaming.get() && self.status.outdated.get()
    }

    /// Send a picture of `size`, which `draw` puts into the memory it gets as rows of BGRx. If
    /// that cannot be now, the app goes on wanting one.
    pub(crate) fn show(&mut self, size: (u32, u32), draw: impl FnOnce(&mut [u8])) -> Result<()> {
        if self.offered != size {
            debug!(?size, "shared window changes its size");
            let format = serialize(window_format(size))?;
            let format = Pod::from_bytes(&format).context("invalid format")?;
            self.stream.update_params(&mut [format])?;
            self.offered = size;
        }
        if self.status.size.get() != Some(size) {
            return Ok(());
        }
        // The app still reads them all.
        let Some(mut buffer) = self.stream.dequeue_buffer() else {
            return Ok(());
        };
        let Some(data) = buffer.datas_mut().first_mut() else {
            return Ok(());
        };
        let stride = size.0 * BYTES_PER_PIXEL;
        let mut len = stride * size.1;
        // One of the size before may still be here.
        match data.data().and_then(|data| data.get_mut(..len as usize)) {
            Some(memory) => {
                draw(memory);
                self.status.outdated.set(false);
                self.pictures += 1;
            }
            None => len = 0,
        }
        let chunk = data.chunk_mut();
        *chunk.offset_mut() = 0;
        *chunk.stride_mut() = i32::try_from(stride)?;
        *chunk.size_mut() = len;
        Ok(())
    }
}

impl Drop for WindowStream {
    fn drop(&mut self) {
        info!(pictures = self.pictures, "no longer sharing a window");
    }
}

fn window_format((width, height): (u32, u32)) -> Object {
    let rate = |num| Fraction { num, denom: 1 };
    object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        property!(FormatProperties::MediaType, Id, MediaType::Video),
        property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
        property!(FormatProperties::VideoFormat, Id, VideoFormat::BGRx),
        property!(
            FormatProperties::VideoSize,
            Rectangle,
            Rectangle { width, height }
        ),
        // Pictures come when the window changes.
        property!(FormatProperties::VideoFramerate, Fraction, rate(0)),
        property!(
            FormatProperties::VideoMaxFramerate,
            Choice,
            Range,
            Fraction,
            rate(MAX_FPS),
            rate(1),
            rate(MAX_FPS)
        ),
    )
}

/// `None` if a picture of that size would be too large.
fn window_buffers((width, height): (u32, u32)) -> Option<Object> {
    let stride = i32::try_from(width.checked_mul(BYTES_PER_PIXEL)?).ok()?;
    let size = stride.checked_mul(i32::try_from(height).ok()?)?;
    Some(picture_buffers(size, stride))
}
