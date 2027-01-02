//! The pictures of a screen of this computer that the user agreed to share, in H.264.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use anyhow::{Context, Result};
use pipewire as pw;
use pw::spa;
use pw::spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use pw::spa::param::video::{VideoFormat, VideoInfoRaw};
use pw::spa::param::ParamType;
use pw::spa::pod::{object, property, Object, Pod};
use pw::spa::utils::{Fraction, SpaTypes};
use pw::stream::StreamState;
use shakkei_codec::screen::{Encoder, Shrinker};
use shakkei_desktop::local::screen::SharedScreen;
use shakkei_proto::screen::{ScreenPicture, MAX_SCREEN_FPS};
use tokio::sync::{mpsc, oneshot};

use crate::camera::{mapped_buffers, serialize};
use crate::newest::Newest;

/// A picture to encode.
struct Picture {
    i420: Vec<u8>,
    size: (u32, u32),
    pts_ns: u64,
}

/// Where encoded pictures go.
type Sink = Arc<Mutex<Option<mpsc::UnboundedSender<ScreenPicture>>>>;

enum Command {
    /// Whether the desktop is to give pictures.
    Active(bool),
    Quit,
}

/// A screen that is shared until this is dropped. It gives no pictures before [`Self::resume`].
pub(crate) struct ScreenCapture {
    shared: Arc<Newest<Picture>>,
    sink: Sink,
    commands: pw::channel::Sender<Command>,
}

impl Drop for ScreenCapture {
    fn drop(&mut self) {
        self.shared.change(|slot| slot.closed = true);
        let _ = self.commands.send(Command::Quit);
    }
}

impl ScreenCapture {
    /// Take pictures whose sides are at most `side` long. The receiver gets an error when there
    /// are no more.
    pub(crate) fn start(screen: SharedScreen, side: u32) -> Result<(Self, oneshot::Receiver<()>)> {
        let shared = Arc::new(Newest::default());
        shared.change(|slot| slot.paused = true);
        let sink = Sink::default();
        let (commands, taken) = pw::channel::channel();
        let (running, ended) = oneshot::channel::<()>();
        let (capturing, encoding) = (Arc::clone(&shared), Arc::clone(&shared));
        let into = Arc::clone(&sink);
        std::thread::Builder::new()
            .name("pw-screen".into())
            .spawn(move || {
                let _running = running;
                let encoder = std::thread::Builder::new()
                    .name("screen-encoder".into())
                    .spawn(move || {
                        if let Err(err) = encode(&encoding, &into) {
                            tracing::warn!(error = %err, "the screen is not encoded");
                        }
                    });
                if let Err(err) = run_capture(&capturing, screen, side, taken) {
                    tracing::warn!(error = %err, "no pictures of the screen");
                }
                capturing.change(|slot| slot.closed = true);
                if let Ok(encoder) = encoder {
                    let _ = encoder.join();
                }
            })
            .context("failed to spawn pw-screen thread")?;
        let this = Self {
            shared,
            sink,
            commands,
        };
        Ok((this, ended))
    }

    /// Send pictures to what this returns from now on, the first of which stands on its own. Few
    /// wait there, as the server has to say that they arrived.
    pub(crate) fn resume(&self) -> mpsc::UnboundedReceiver<ScreenPicture> {
        let (pictures, sent) = mpsc::unbounded_channel();
        *self.sink.lock().unwrap_or_else(PoisonError::into_inner) = Some(pictures);
        self.shared.change(|slot| {
            slot.in_flight.clear();
            slot.paused = false;
        });
        self.shared.refresh();
        let _ = self.commands.send(Command::Active(true));
        sent
    }

    /// Nobody is there to send to, until the next [`Self::resume`].
    pub(crate) fn pause(&self) {
        *self.sink.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.shared.change(|slot| slot.paused = true);
        let _ = self.commands.send(Command::Active(false));
    }

    /// The server got the picture of `pts_ns`, and those before it.
    pub(crate) fn arrived(&self, pts_ns: u64) {
        self.shared.arrived(pts_ns);
    }

    /// The server could not decode a picture.
    pub(crate) fn refresh(&self) {
        self.shared.refresh();
    }
}

fn encode(shared: &Newest<Picture>, sink: &Sink) -> Result<()> {
    let mut encoder = None::<((u32, u32), Encoder)>;
    while let Some((picture, refresh)) = shared.next() {
        let (size, pts_ns) = (picture.size, picture.pts_ns);
        let same = encoder.take().filter(|(of, _)| *of == size);
        let (_, encoder) = match same {
            Some(same) => encoder.insert(same),
            // Its first picture stands on its own.
            None => encoder.insert((size, Encoder::new(size.0, size.1, MAX_SCREEN_FPS)?)),
        };
        let encoded = ScreenPicture {
            width: size.0,
            height: size.1,
            pts_ns,
            data: encoder.encode(&picture.i420, refresh)?.to_vec(),
        };
        shared.sent(picture, pts_ns);
        let sink = sink.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(sink) = &*sink {
            let _ = sink.send(encoded);
        }
    }
    Ok(())
}

/// No size is named, as `KWin` gives a virtual screen the one that is preferred here. Nor is a
/// modifier, without which desktops do not offer VRAM but memory that can be mapped.
fn screen_format() -> Object {
    let rate = |num| Fraction { num, denom: 1 };
    object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        property!(FormatProperties::MediaType, Id, MediaType::Video),
        property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
        property!(
            FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            VideoFormat::BGRx,
            VideoFormat::BGRx,
            VideoFormat::BGRA
        ),
        property!(
            FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            rate(0),
            rate(0),
            rate(1000)
        ),
        property!(
            FormatProperties::VideoMaxFramerate,
            Choice,
            Range,
            Fraction,
            rate(MAX_SCREEN_FPS),
            rate(1),
            rate(MAX_SCREEN_FPS)
        ),
    )
}

fn run_capture(
    shared: &Arc<Newest<Picture>>,
    screen: SharedScreen,
    side: u32,
    commands: pw::channel::Receiver<Command>,
) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None).context("PipeWire main loop")?;
    let context = pw::context::ContextRc::new(&mainloop, None).context("PipeWire context")?;
    let core = context
        .connect_fd_rc(screen.pipewire, None)
        .context("PipeWire connection")?;
    let quit = mainloop.clone();
    let _core_listener = core
        .add_listener_local()
        .error(move |id, _, res, message| {
            if id == pw::core::PW_ID_CORE {
                tracing::warn!(res, message, "lost PipeWire, and the shared screen");
                quit.quit();
            }
        })
        .register();
    let stream = pw::stream::StreamRc::new(
        core,
        "Shakkei Screen",
        pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
            *pw::keys::APP_NAME => "Shakkei",
            "node.dont-reconnect" => "true",
        },
    )
    .context("PipeWire stream")?;
    let (quit, driven) = (mainloop.clone(), stream.clone());
    let _commands = commands.attach(mainloop.loop_(), move |command| match command {
        Command::Active(active) => {
            let _ = driven.set_active(active);
        }
        Command::Quit => quit.quit(),
    });

    let buffers = serialize(mapped_buffers(&[
        spa::sys::SPA_DATA_MemFd,
        spa::sys::SPA_DATA_MemPtr,
    ]))?;
    let quit = mainloop.clone();
    let start = Instant::now();
    let shared = Arc::clone(shared);
    let size = Rc::new(Cell::new((0, 0)));
    let agreed = Rc::clone(&size);
    let shrinker = RefCell::new(Shrinker::default());
    let was_connected = Cell::new(false);
    let _listener = stream
        .add_local_listener::<()>()
        .state_changed(move |_, (), _, state| {
            tracing::debug!(?state, "shared screen");
            match state {
                StreamState::Error(err) => {
                    tracing::warn!(err, "the shared screen failed");
                    quit.quit();
                }
                StreamState::Unconnected if was_connected.get() => quit.quit(),
                StreamState::Paused | StreamState::Streaming => was_connected.set(true),
                _ => {}
            }
        })
        .param_changed(move |stream, (), id, param| {
            let Some(param) = param.filter(|_| id == ParamType::Format.as_raw()) else {
                return;
            };
            let mut info = VideoInfoRaw::new();
            if info.parse(param).is_ok() {
                agreed.set((info.size().width, info.size().height));
                tracing::info!(size = ?agreed.get(), "the size of the shared screen");
            }
            let _ = Pod::from_bytes(&buffers).map(|pod| stream.update_params(&mut [pod]));
        })
        .process(move |stream, ()| {
            let mut newest = None;
            while let Some(mut buffer) = stream.dequeue_buffer() {
                let data = buffer.datas_mut().first_mut();
                // Some bring news of the pointer only.
                let corrupted = spa::buffer::ChunkFlags::CORRUPTED;
                let shows = data.is_some_and(|data| {
                    let chunk = data.chunk();
                    chunk.size() > 0 && !chunk.flags().contains(corrupted)
                });
                if shows {
                    newest = Some(buffer);
                }
            }
            let Some(mut buffer) = newest else {
                return;
            };
            let Some(data) = buffer.datas_mut().first_mut() else {
                return;
            };
            let chunk = data.chunk();
            let (offset, len) = (chunk.offset() as usize, chunk.size() as usize);
            let from = size.get();
            let stride = match usize::try_from(chunk.stride()) {
                Ok(stride) if stride > 0 => stride,
                _ => from.0 as usize * 4,
            };
            let Some(bgrx) = data.data().and_then(|data| {
                let end = offset.checked_add(len)?.min(data.len());
                data.get(offset..end)
            }) else {
                return;
            };
            let mut i420 = shared.spare().map(|picture| picture.i420);
            let i420 = i420.get_or_insert_default();
            let to = Shrinker::fit(from, side);
            let converted = shrinker.borrow_mut().convert(bgrx, stride, from, to, i420);
            if let Err(err) = converted {
                tracing::debug!(error = %err, "skipped a picture of the screen");
                return;
            }
            let picture = Picture {
                i420: std::mem::take(i420),
                size: to,
                pts_ns: u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX),
            };
            shared.change(|slot| slot.newest = Some(picture));
        })
        .register()
        .context("PipeWire stream listener")?;

    let format = serialize(screen_format())?;
    let format = Pod::from_bytes(&format).context("invalid screen format")?;
    stream
        .connect(
            spa::utils::Direction::Input,
            Some(screen.node_id),
            pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::DONT_RECONNECT,
            &mut [format],
        )
        .context("PipeWire stream connection")?;
    mainloop.run();
    Ok(())
}
