//! Shared windows and screens as `PipeWire` streams. They run in the event loop of whoever draws
//! them.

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

mod buffer;

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use pipewire as pw;
use pw::core::{CoreRc, Listener};
use pw::loop_::Timeout;
use pw::main_loop::MainLoopRc;
use pw::properties::properties;
use pw::spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use pw::spa::param::video::{VideoFormat, VideoInfoRaw};
use pw::spa::param::ParamType;
use pw::spa::pod::{object, property, ChoiceValue, Object, Pod, Property, PropertyFlags, Value};
use pw::spa::sys;
use pw::spa::utils::{
    Choice, ChoiceEnum, ChoiceFlags, Direction, Fraction, Id, Rectangle, SpaTypes,
};
use pw::stream::{Stream, StreamFlags, StreamListener, StreamRc, StreamState};
use shakkei_desktop::share::Node;
use smithay::backend::allocator::Modifier;
use tracing::{debug, info, warn};

use crate::gpu::FrameAllocator;
use crate::video_node::{picture_buffers, serialize};

use buffer::{Buffer, Memory, PointerMeta, BYTES_PER_PIXEL};
pub(crate) use buffer::{Pointer, PointerImage, SharedPicture, Target, MAX_POINTER};

/// As much as calls show. Browsers ask for 60 whatever the page wants, read every picture, and drop
/// half of them; with a 4K window other windows are slower meanwhile.
const MAX_FPS: u32 = 30;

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
                    warn!(res, message, "lost PipeWire, and what was shared");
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
        self.wait(Duration::ZERO)
    }

    /// As [`Self::dispatch`], but wait for something to do, at most for `timeout`.
    pub(crate) fn wait(&self, timeout: Duration) -> bool {
        self.mainloop.loop_().iterate(Timeout::Finite(timeout));
        !self.lost.get()
    }

    /// Have `take` called with what comes from other threads.
    pub(crate) fn attach<T>(
        &self,
        receiver: pw::channel::Receiver<T>,
        take: impl Fn(T) + 'static,
    ) -> pw::channel::AttachedReceiver<'_, T> {
        receiver.attach(self.mainloop.loop_(), take)
    }
}

pub(crate) struct EventFd(MainLoopRc);

impl AsFd for EventFd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.loop_().fd()
    }
}

/// What was agreed on with the app.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Agreed {
    size: (u32, u32),
    in_vram: bool,
    /// The least time between two pictures.
    interval: Duration,
}

/// What the callbacks of a stream find out.
struct Status {
    /// Apps can connect to the node.
    ready: Cell<bool>,
    /// An app is connected and takes pictures.
    streaming: Cell<bool>,
    failed: Cell<bool>,
    agreed: Cell<Option<Agreed>>,
    /// The app has not been sent the picture as it is now.
    outdated: Cell<bool>,
    allocator: Option<FrameAllocator>,
    /// The app wants to know where the pointer is, to draw it itself.
    with_pointer: bool,
    /// What the stream's buffers hold, each for a picture of some size.
    buffers: RefCell<HashMap<Buffer, ((u32, u32), Memory)>>,
    /// The buffers that are still drawn to, oldest first, by the numbers of their pictures.
    drawing: RefCell<VecDeque<(u64, Buffer)>>,
}

impl Status {
    fn format_changed(&self, stream: &Stream, param: Option<&Pod>) -> Result<()> {
        self.agreed.set(None);
        self.outdated.set(true);
        let Some(param) = param else {
            return Ok(());
        };
        let agreed = agreed_on(param).context("a format nobody offered")?;
        debug!(
            size = ?agreed.size,
            in_vram = agreed.in_vram,
            interval = ?agreed.interval,
            "an app takes what is shared"
        );
        self.agreed.set(Some(agreed));
        let buffers = serialize(stream_buffers(agreed).context("the picture is too large")?)?;
        let header = serialize(meta(
            sys::SPA_META_Header,
            size_of::<sys::spa_meta_header>().try_into()?,
        ))?;
        let pointer = serialize(meta(
            sys::SPA_META_Cursor,
            size_of::<PointerMeta>().try_into()?,
        ))?;
        let pointer = self.with_pointer.then_some(&pointer);
        let params = [&buffers, &header].into_iter().chain(pointer);
        let mut params: Vec<&Pod> = params.filter_map(|pod| Pod::from_bytes(pod)).collect();
        Ok(stream.update_params(&mut params)?)
    }

    fn add_buffer(&self, mut buffer: Buffer) -> Result<()> {
        let agreed = self.agreed.get().context("a buffer for no format")?;
        let allocator = self.allocator.as_ref().filter(|_| agreed.in_vram);
        let memory = Memory::new(agreed.size, allocator)?;
        buffer.set_memory(&memory)?;
        let holds = (agreed.size, memory);
        self.buffers.borrow_mut().insert(buffer, holds);
        Ok(())
    }

    fn remove_buffer(&self, buffer: Buffer) {
        self.drawing.borrow_mut().retain(|(_, b)| *b != buffer);
        self.buffers.borrow_mut().remove(&buffer);
    }

    fn check(&self, result: Result<()>) {
        if let Err(err) = result {
            warn!(error = %format!("{err:#}"), "cannot share with an app");
            self.failed.set(true);
        }
    }
}

/// The stream of one window or screen.
pub(crate) struct ShareStream {
    _listener: StreamListener<()>,
    stream: StreamRc,
    status: Rc<Status>,
    /// The size last offered to the app.
    offered: (u32, u32),
    /// The pointer as the app last got it.
    pointer: Option<Pointer>,
    /// When the app takes another picture.
    next: Option<Instant>,
    pictures: u64,
}

/// A picture that is still being drawn.
pub(crate) struct Drawing {
    /// Readable once it is done.
    pub(crate) done: OwnedFd,
    pub(crate) unsent: Unsent,
}

/// A picture to send once it is drawn.
pub(crate) struct Unsent {
    stream: pw::stream::StreamWeak,
    status: Weak<Status>,
    number: u64,
}

impl Unsent {
    /// Send the picture, which is done.
    pub(crate) fn send(self) {
        let (Some(stream), Some(status)) = (self.stream.upgrade(), self.status.upgrade()) else {
            return;
        };
        let mut drawing = status.drawing.borrow_mut();
        // They are drawn one after the other, so those before it are done too.
        while let Some((_, buffer)) = drawing.pop_front_if(|(number, _)| *number <= self.number) {
            queue(&stream, buffer);
        }
    }
}

impl ShareStream {
    /// With pictures in VRAM for the apps that take such, if there is an `allocator`. Every program
    /// can read the `name` of the node.
    pub(crate) fn new(
        pipewire: &PipeWire,
        name: &str,
        size: (u32, u32),
        allocator: Option<FrameAllocator>,
        with_pointer: bool,
    ) -> Result<Self> {
        let properties = properties! { *pw::keys::NODE_NAME => name };
        let stream =
            StreamRc::new(pipewire.core.clone(), name, properties).context("PipeWire stream")?;
        let status = Rc::new(Status {
            ready: Cell::default(),
            streaming: Cell::default(),
            failed: Cell::default(),
            agreed: Cell::default(),
            outdated: Cell::default(),
            // Whether it works is better known before it is offered.
            allocator: allocator.filter(|allocator| allocator.allocate(size.0, size.1).is_some()),
            with_pointer,
            buffers: RefCell::default(),
            drawing: RefCell::default(),
        });
        let (on_state, on_param) = (Rc::clone(&status), Rc::clone(&status));
        let (on_add, on_remove) = (Rc::clone(&status), Rc::clone(&status));
        let listener = stream
            .add_local_listener::<()>()
            .state_changed(move |_, (), _, state| {
                debug!(?state, "shared stream");
                on_state.streaming.set(state == StreamState::Streaming);
                match state {
                    StreamState::Paused => on_state.ready.set(true),
                    StreamState::Streaming => on_state.outdated.set(true),
                    StreamState::Error(_) => on_state.failed.set(true),
                    _ => {}
                }
            })
            .param_changed(move |stream, (), id, param| {
                if id == ParamType::Format.as_raw() {
                    on_param.check(on_param.format_changed(stream, param));
                }
            })
            .add_buffer(move |_, (), buffer| {
                // SAFETY: of this stream, and forgotten in `remove_buffer`.
                let buffer = unsafe { Buffer::new(buffer) }.context("an empty buffer");
                on_add.check(buffer.and_then(|buffer| on_add.add_buffer(buffer)));
            })
            .remove_buffer(move |_, (), buffer| {
                // SAFETY: still of this stream, and only compared.
                if let Some(buffer) = unsafe { Buffer::new(buffer) } {
                    on_remove.remove_buffer(buffer);
                }
            })
            .register()
            .context("PipeWire stream listener")?;
        let this = Self {
            _listener: listener,
            stream,
            status,
            offered: size,
            pointer: None,
            next: None,
            pictures: 0,
        };
        this.offer(|stream, formats| {
            let flags = StreamFlags::DRIVER | StreamFlags::ALLOC_BUFFERS;
            stream.connect(Direction::Output, None, flags, formats)
        })
        .context("PipeWire stream connection")?;
        Ok(this)
    }

    /// Give `to` the formats the app can choose from, the better one first.
    fn offer(
        &self,
        to: impl FnOnce(&Stream, &mut [&Pod]) -> std::result::Result<(), pw::Error>,
    ) -> Result<()> {
        let in_vram = self.status.allocator.is_some().then_some(true);
        let formats = in_vram.into_iter().chain([false]);
        let formats = formats.map(|in_vram| serialize(picture_format(self.offered, in_vram)));
        let formats = formats.collect::<Result<Vec<_>>>()?;
        let mut pods: Vec<&Pod> = formats.iter().filter_map(|f| Pod::from_bytes(f)).collect();
        Ok(to(&self.stream, &mut pods)?)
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

    /// What is shared looks different now.
    pub(crate) fn outdate(&self) {
        self.status.outdated.set(true);
    }

    pub(crate) fn with_pointer(&self) -> bool {
        self.status.with_pointer
    }

    /// Whether the app may get something new at `now`, which comes every `tick`.
    pub(crate) fn is_due(&self, now: Instant, tick: Duration) -> bool {
        // The GPU takes them one after the other, and a slower CPU gets no more than it can do.
        let in_vram = self.status.agreed.get().is_some_and(|now| now.in_vram);
        if !in_vram && !self.status.drawing.borrow().is_empty() {
            return false;
        }
        let is_due = self.next.is_none_or(|next| now + tick / 2 >= next);
        let may_differ = self.status.outdated.get() || self.status.with_pointer;
        self.status.streaming.get() && may_differ && is_due
    }

    /// If it looks different, send a picture of `size`, which `draw` puts where it is told,
    /// or starts to: then it returns what is readable once that is done. If only the `pointer` has
    /// changed, send that. What cannot be sent now is so later.
    pub(crate) fn show(
        &mut self,
        size: (u32, u32),
        now: Instant,
        pointer: Option<Pointer>,
        draw: impl FnOnce(Target<'_>) -> Result<Option<OwnedFd>>,
    ) -> Result<Option<Drawing>> {
        if self.offered != size {
            debug!(?size, "what is shared changes its size");
            self.offered = size;
            self.offer(|stream, formats| stream.update_params(formats))?;
        }
        let Some(agreed) = self.status.agreed.get().filter(|now| now.size == size) else {
            return Ok(None);
        };
        // Browsers go on showing a pointer that has left until the next picture.
        let has_left = self.pointer.is_some() && pointer.is_none();
        let outdated = self.status.outdated.get() || has_left;
        // Not before the pictures that are still being drawn.
        let moved = self.pointer != pointer && self.status.drawing.borrow().is_empty();
        if !outdated && !moved {
            return Ok(None);
        }
        // `None` while the app still reads them all.
        let Some(mut buffer) = dequeue(&self.stream) else {
            return Ok(None);
        };
        // With its image each time: of several buffers an app may look at the last one only.
        buffer.set_pointer(pointer.as_ref());
        self.pointer = pointer;
        self.next = Some(next_after(self.next, now, agreed.interval));
        if !outdated {
            buffer.set_picture(None);
            queue(&self.stream, buffer);
            return Ok(None);
        }
        let buffers = self.status.buffers.borrow();
        let drawn = match buffers.get(&buffer) {
            Some((of, memory)) if *of == size => draw(memory.target()),
            // One of the size before.
            _ => Err(anyhow::anyhow!("a buffer without room for the picture")),
        };
        let done = match drawn {
            Ok(done) => done,
            Err(err) => {
                // There is no way to give it back unsent before PipeWire 1.4.
                buffer.set_picture(None);
                queue(&self.stream, buffer);
                return Err(err);
            }
        };
        let stride = size.0 * BYTES_PER_PIXEL;
        let layout = (stride * size.1, i32::try_from(stride)?);
        buffer.set_picture(Some((!agreed.in_vram).then_some(layout)));
        self.pictures += 1;
        buffer.set_time(self.pictures);
        self.status.outdated.set(false);
        let took_us = now.elapsed().as_micros();
        debug!(took_us, ?size, "picture of what is shared");

        let Some(done) = done else {
            queue(&self.stream, buffer);
            return Ok(None);
        };
        let mut drawing = self.status.drawing.borrow_mut();
        drawing.push_back((self.pictures, buffer));
        let unsent = Unsent {
            stream: self.stream.downgrade(),
            status: Rc::downgrade(&self.status),
            number: self.pictures,
        };
        Ok(Some(Drawing { done, unsent }))
    }
}

impl Drop for ShareStream {
    fn drop(&mut self) {
        info!(pictures = self.pictures, "no longer sharing");
    }
}

/// When another picture is due after one at `now` that was due at `due`: in step with those
/// before, so that what is asked for is reached on the average, but not to make up for a pause.
fn next_after(due: Option<Instant>, now: Instant, interval: Duration) -> Instant {
    let in_step = due.map(|due| due + interval);
    in_step.filter(|next| *next > now).unwrap_or(now + interval)
}

fn dequeue(stream: &Stream) -> Option<Buffer> {
    // SAFETY: what comes is queued again, or the stream takes it back with `remove_buffer`.
    let buffer = unsafe { stream.dequeue_raw_buffer() };
    // SAFETY: as above, and `remove_buffer` forgets it.
    unsafe { Buffer::new(buffer) }
}

fn queue(stream: &Stream, buffer: Buffer) {
    // SAFETY: taken from this stream, which did not remove it, or it would be forgotten.
    unsafe { stream.queue_raw_buffer(buffer.as_ptr()) };
}

fn picture_format((width, height): (u32, u32), in_vram: bool) -> Object {
    let rate = |num| Fraction { num, denom: 1 };
    let mut format = object!(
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
        // Pictures come when something changes.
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
    );
    if in_vram {
        // An app that does not know of modifiers must not take this one.
        let linear = u64::from(Modifier::Linear).cast_signed();
        let only = ChoiceEnum::Enum {
            default: linear,
            alternatives: vec![linear],
        };
        format.properties.push(Property {
            key: FormatProperties::VideoModifier.as_raw(),
            flags: PropertyFlags::MANDATORY,
            value: Value::Choice(ChoiceValue::Long(Choice(ChoiceFlags::empty(), only))),
        });
    }
    format
}

/// What the app chose of the offered formats.
fn agreed_on(param: &Pod) -> Option<Agreed> {
    let mut info = VideoInfoRaw::new();
    info.parse(param).ok()?;
    let modifier = Id(FormatProperties::VideoModifier.as_raw());
    let rate = info.max_framerate();
    let fps = f64::from(rate.num) / f64::from(rate.denom.max(1));
    let fps = if fps >= 1.0 { fps } else { MAX_FPS.into() };
    Some(Agreed {
        size: (info.size().width, info.size().height),
        in_vram: param.as_object().ok()?.find_prop(modifier).is_some(),
        interval: Duration::from_secs_f64(1.0 / fps),
    })
}

/// `None` if a picture would be too large.
fn stream_buffers(agreed: Agreed) -> Option<Object> {
    let (width, height) = agreed.size;
    let stride = i32::try_from(width.checked_mul(BYTES_PER_PIXEL)?).ok()?;
    let size = stride.checked_mul(i32::try_from(height).ok()?)?;
    Some(if agreed.in_vram {
        picture_buffers(&[sys::SPA_DATA_DmaBuf], None)
    } else {
        picture_buffers(&[sys::SPA_DATA_MemFd], Some((size, stride)))
    })
}

/// Room for `size` bytes of `kind` with every picture.
fn meta(kind: u32, size: i32) -> Object {
    Object {
        type_: SpaTypes::ObjectParamMeta.as_raw(),
        id: ParamType::Meta.as_raw(),
        properties: vec![
            Property::new(sys::SPA_PARAM_META_type, Value::Id(Id(kind))),
            Property::new(sys::SPA_PARAM_META_size, Value::Int(size)),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_come_at_the_rate_the_app_asked_for() {
        let tick = Duration::from_micros(16_667);
        let start = Instant::now();
        let sent = |fps: u32, ticks: u32| {
            let interval = Duration::from_secs(1) / fps;
            let (mut next, mut sent) = (None::<Instant>, 0u32);
            for n in 0..ticks {
                // Ticks are never on time.
                let now = start + tick * n + Duration::from_micros(u64::from(n * 7 % 5) * 900);
                if next.is_none_or(|next| now + tick / 2 >= next) {
                    next = Some(next_after(next, now, interval));
                    sent += 1;
                }
            }
            sent
        };
        for fps in [5, 15, 24, 30, 60] {
            let (sent, wanted) = (sent(fps, 600), fps * 10);
            assert!(sent.abs_diff(wanted) <= 2, "{sent} instead of {wanted}");
        }
        // After a pause they do not come in a burst.
        let (pause, interval) = (Duration::from_secs(9), tick * 2);
        let next = next_after(Some(start), start + pause, interval);
        assert_eq!(next, start + pause + interval);
    }
}
