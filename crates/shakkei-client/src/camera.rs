//! The cameras of this computer: which there are, and the pictures of one, in H.264.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use pipewire as pw;
use pw::spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use pw::spa::param::video::VideoFormat;
use pw::spa::param::ParamType;
use pw::spa::pod::deserialize::PodDeserializer;
use pw::spa::pod::{self, object, property, ChoiceValue, Object, Pod, Property, Value};
use pw::spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Fraction, Rectangle, SpaTypes};
use pw::types::ObjectType;
use pw::{properties::properties, spa};
use shakkei_codec::camera::{yuy2_to_i420, Decoder, Encoder};
use shakkei_proto::camera::{
    Camera, CameraMode, MAX_CAMERAS, MAX_CAMERA_MODES, VIRTUAL_CAMERA_PREFIX,
};
use tokio::sync::mpsc;

/// How a camera gives its pictures. Cameras that offer neither, such as the grey ones that
/// recognise faces, are left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Yuy2,
    Jpeg,
}

/// A camera of this computer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalCamera {
    pub camera: Camera,
    /// Of each mode of `camera`.
    formats: Vec<Format>,
}

impl LocalCamera {
    fn new(id: u32, name: String, mut offers: Vec<(CameraMode, Format)>) -> Self {
        // Of the ways to get a size the fastest, and at the same speed the one that needs no
        // decoding.
        offers.sort_by_key(|(mode, format)| {
            let size = (mode.width, mode.height);
            (size, std::cmp::Reverse(mode.fps), *format == Format::Jpeg)
        });
        offers.dedup_by_key(|(mode, _)| (mode.width, mode.height));
        // An app that has no wish gets the first: the largest up to 720p that is not slow.
        offers.sort_by_key(|(mode, _)| {
            let pixels = mode.width * mode.height;
            let costly = pixels > 1280 * 720 || mode.fps < 20;
            (costly, std::cmp::Reverse(pixels))
        });
        offers.truncate(MAX_CAMERA_MODES);
        let (modes, formats) = offers.into_iter().unzip();
        Self {
            camera: Camera { id, name, modes },
            formats,
        }
    }
}

/// Every value of a property that may leave a choice. Of a range it is the default.
fn values<T: pod::CanonicalFixedSizedPod + Copy>(choice: &Choice<T>) -> Vec<T> {
    match &choice.1 {
        ChoiceEnum::None(value)
        | ChoiceEnum::Range { default: value, .. }
        | ChoiceEnum::Step { default: value, .. }
        | ChoiceEnum::Flags { default: value, .. } => vec![*value],
        ChoiceEnum::Enum {
            default,
            alternatives,
        } => std::iter::once(default)
            .chain(alternatives)
            .copied()
            .collect(),
    }
}

/// The pictures per second to take of those on offer: the most up to 30, else the fewest.
fn pick_fps(rates: &[Fraction]) -> Option<u32> {
    let rates = rates.iter().filter(|r| r.denom != 0);
    let rates: Vec<u32> = rates
        .map(|r| (f64::from(r.num) / f64::from(r.denom)).round() as u32)
        .collect();
    let usual = rates.iter().filter(|&&r| (1..=30).contains(&r)).max();
    usual
        .or_else(|| rates.iter().filter(|&&r| r > 30).min())
        .copied()
}

/// The modes in one entry of a camera's list of formats that can be used.
fn read_format(object: &Object) -> Vec<(CameraMode, Format)> {
    let find = |key: FormatProperties| {
        let property = object.properties.iter().find(|p| p.key == key.as_raw());
        property.map(|p| &p.value)
    };
    let is = |key, expected: u32| match find(key) {
        Some(Value::Id(id)) => id.0 == expected,
        Some(Value::Choice(ChoiceValue::Id(ids))) => values(ids).iter().any(|id| id.0 == expected),
        _ => false,
    };
    let format = if !is(FormatProperties::MediaType, MediaType::Video.as_raw()) {
        return Vec::new();
    } else if is(FormatProperties::MediaSubtype, MediaSubtype::Mjpg.as_raw()) {
        Format::Jpeg
    } else if is(FormatProperties::MediaSubtype, MediaSubtype::Raw.as_raw())
        && is(FormatProperties::VideoFormat, VideoFormat::YUY2.as_raw())
    {
        Format::Yuy2
    } else {
        return Vec::new();
    };
    let sizes = match find(FormatProperties::VideoSize) {
        Some(Value::Rectangle(size)) => vec![*size],
        Some(Value::Choice(ChoiceValue::Rectangle(sizes))) => values(sizes),
        _ => return Vec::new(),
    };
    let rates = match find(FormatProperties::VideoFramerate) {
        Some(Value::Fraction(rate)) => vec![*rate],
        Some(Value::Choice(ChoiceValue::Fraction(rates))) => values(rates),
        _ => return Vec::new(),
    };
    let Some(fps) = pick_fps(&rates) else {
        return Vec::new();
    };
    let modes = sizes.iter().map(|size| CameraMode {
        width: size.width,
        height: size.height,
        fps,
    });
    modes
        .filter(CameraMode::is_usable)
        .map(|mode| (mode, format))
        .collect()
}

fn serialize(object: Object) -> Result<Vec<u8>> {
    let written = pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &Value::Object(object),
    );
    let (cursor, _) = written.map_err(|e| anyhow!("failed to serialize a SPA pod: {e:?}"))?;
    Ok(cursor.into_inner())
}

/// Watches the cameras of this computer until it is dropped. None is opened for it.
pub struct CameraWatch {
    quit_tx: pw::channel::Sender<()>,
}

impl Drop for CameraWatch {
    fn drop(&mut self) {
        let _ = self.quit_tx.send(());
    }
}

impl CameraWatch {
    /// Call `on_change` with all cameras now and whenever one comes or goes.
    pub fn start(on_change: impl Fn(Vec<LocalCamera>) + Send + 'static) -> Result<Self> {
        let (quit_tx, quit_rx) = pw::channel::channel();
        std::thread::Builder::new()
            .name("pw-cameras".into())
            .spawn(move || {
                if let Err(err) = run_watch(on_change, quit_rx) {
                    tracing::warn!(error = %err, "cameras are not watched");
                }
            })
            .context("failed to spawn pw-cameras thread")?;
        Ok(Self { quit_tx })
    }
}

/// A camera as far as it is known.
struct Found {
    name: String,
    /// Names the camera for as long as PipeWire runs.
    serial: u32,
    offers: Vec<(CameraMode, Format)>,
    _node: pw::node::Node,
    _listener: pw::node::NodeListener,
}

fn run_watch(
    on_change: impl Fn(Vec<LocalCamera>) + 'static,
    quit_rx: pw::channel::Receiver<()>,
) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None).context("PipeWire main loop")?;
    let quit = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |()| quit.quit());
    let context = pw::context::ContextRc::new(&mainloop, None).context("PipeWire context")?;
    let core = context.connect_rc(None).context("PipeWire connection")?;
    let registry = Rc::new(core.get_registry_rc().context("PipeWire registry")?);
    let found: Rc<RefCell<HashMap<u32, Found>>> = Rc::default();

    // Cameras and their formats arrive one by one. They are complete once PipeWire has answered
    // the last request, which is sent after each. A list with some missing would take them from
    // the apps that use them.
    let last_request = Rc::new(Cell::new(None));
    let settle = {
        let (core, last_request) = (core.clone(), Rc::clone(&last_request));
        move || last_request.set(core.sync(0).ok().map(|seq| seq.seq()))
    };
    let quit = mainloop.clone();
    let _core_listener = {
        let found = Rc::clone(&found);
        let last = RefCell::new(None);
        core.add_listener_local()
            .done(move |id, seq| {
                if id != pw::core::PW_ID_CORE || last_request.get() != Some(seq.seq()) {
                    return;
                }
                let mut cameras: Vec<LocalCamera> = found
                    .borrow()
                    .values()
                    .filter(|f| !f.offers.is_empty())
                    .map(|f| LocalCamera::new(f.serial, f.name.clone(), f.offers.clone()))
                    .collect();
                cameras.sort_by_key(|c| c.camera.id);
                cameras.truncate(MAX_CAMERAS);
                if last.borrow().as_ref() != Some(&cameras) {
                    on_change(cameras.clone());
                    *last.borrow_mut() = Some(cameras);
                }
            })
            .error(move |id, _, res, message| {
                if id == pw::core::PW_ID_CORE {
                    tracing::warn!(res, message, "lost PipeWire; cameras are not watched");
                    quit.quit();
                }
            })
            .register()
    };

    let bind = Rc::clone(&registry);
    let (found_remove, settle_remove) = (Rc::clone(&found), settle.clone());
    settle();
    let _registry_listener = registry
        .add_listener_local()
        .global(move |global| {
            let Some(props) = global.props.filter(|_| global.type_ == ObjectType::Node) else {
                return;
            };
            let node_name = props.get(*pw::keys::NODE_NAME).unwrap_or("");
            // Screens shared by a portal are video sources, too, but not cameras.
            if props.get(*pw::keys::MEDIA_CLASS) != Some("Video/Source")
                || props.get(*pw::keys::MEDIA_ROLE) != Some("Camera")
                || node_name.starts_with(VIRTUAL_CAMERA_PREFIX)
            {
                return;
            }
            let Some(serial) = props.get("object.serial").and_then(|s| s.parse().ok()) else {
                return;
            };
            let Ok(node) = bind.bind::<pw::node::Node, _>(global) else {
                return;
            };
            let (offers, settle_param, id) = (Rc::clone(&found), settle.clone(), global.id);
            let listener = node
                .add_listener_local()
                .param(move |_, param, index, _, pod| {
                    if param != ParamType::EnumFormat {
                        return;
                    }
                    let mut found = offers.borrow_mut();
                    let Some(camera) = found.get_mut(&id) else {
                        return;
                    };
                    if index == 0 {
                        camera.offers.clear();
                    }
                    let value =
                        pod.map(|pod| PodDeserializer::deserialize_any_from(pod.as_bytes()));
                    if let Some(Ok((_, Value::Object(object)))) = value {
                        camera.offers.extend(read_format(&object));
                    }
                    settle_param();
                })
                .register();
            node.subscribe_params(&[ParamType::EnumFormat]);
            settle();
            let name = props.get(*pw::keys::NODE_DESCRIPTION).unwrap_or(node_name);
            found.borrow_mut().insert(
                global.id,
                Found {
                    name: name.to_owned(),
                    serial,
                    offers: Vec::new(),
                    _node: node,
                    _listener: listener,
                },
            );
        })
        .global_remove(move |id| {
            let gone = found_remove.borrow_mut().remove(&id);
            if gone.is_some() {
                settle_remove();
            }
        })
        .register();
    mainloop.run();
    Ok(())
}

/// Pictures sent that the server has not confirmed. More wait here, where a newer one can still
/// take their place, instead of in the network's buffers.
const MAX_IN_FLIGHT: usize = 4;

/// A picture as the camera gave it.
struct Raw {
    data: Vec<u8>,
    stride: usize,
    pts_ns: u64,
}

/// Between the camera's thread and the one that encodes.
#[derive(Default)]
struct Slot {
    newest: Option<Raw>,
    in_flight: VecDeque<u64>,
    refresh: bool,
    closed: bool,
}

#[derive(Default)]
struct Shared {
    slot: Mutex<Slot>,
    changed: Condvar,
}

impl Shared {
    fn change(&self, change: impl FnOnce(&mut Slot)) {
        change(&mut self.slot.lock().unwrap_or_else(PoisonError::into_inner));
        self.changed.notify_one();
    }

    /// The next picture to encode, and whether it must stand on its own. `None` once closed.
    fn next(&self) -> Option<(Raw, bool)> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if slot.closed {
                return None;
            }
            if slot.in_flight.len() < MAX_IN_FLIGHT {
                if let Some(raw) = slot.newest.take() {
                    return Some((raw, std::mem::take(&mut slot.refresh)));
                }
            }
            slot = self
                .changed
                .wait(slot)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// An encoded picture.
pub struct CameraPicture {
    pub pts_ns: u64,
    pub data: Vec<u8>,
}

/// A camera that is open until this is dropped.
pub struct CameraCapture {
    shared: Arc<Shared>,
    quit_tx: pw::channel::Sender<()>,
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        self.shared.change(|slot| slot.closed = true);
        let _ = self.quit_tx.send(());
    }
}

impl CameraCapture {
    /// Open `camera` in one of its modes, once the thread that had it open before is `done`.
    /// Returns that of this one, too.
    pub fn start(
        camera: &LocalCamera,
        mode: CameraMode,
        done: Option<JoinHandle<()>>,
    ) -> Result<(Self, mpsc::UnboundedReceiver<CameraPicture>, JoinHandle<()>)> {
        let modes = camera.camera.modes.iter();
        let (_, &format) = modes
            .zip(&camera.formats)
            .find(|(m, _)| **m == mode)
            .with_context(|| format!("the camera has no mode {mode:?}"))?;
        let serial = camera.camera.id;
        let shared = Arc::new(Shared::default());
        let (quit_tx, quit_rx) = pw::channel::channel();
        // Never holds more than `MAX_IN_FLIGHT`.
        let (pictures_tx, pictures) = mpsc::unbounded_channel();
        let encoding = Arc::clone(&shared);
        let encoder = move || {
            if let Err(err) = encode(&encoding, format, mode, &pictures_tx) {
                tracing::warn!(error = %err, "camera pictures are not encoded");
            }
        };
        let capturing = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("pw-camera".into())
            .spawn(move || {
                if let Some(done) = done {
                    let _ = done.join();
                }
                let encoder = std::thread::Builder::new()
                    .name("camera-encoder".into())
                    .spawn(encoder);
                if let Err(err) = run_capture(&capturing, serial, format, mode, quit_rx) {
                    tracing::warn!(error = %err, "camera could not be opened");
                }
                capturing.change(|slot| slot.closed = true);
                if let Ok(encoder) = encoder {
                    let _ = encoder.join();
                }
            })
            .context("failed to spawn pw-camera thread")?;
        Ok((Self { shared, quit_tx }, pictures, thread))
    }

    /// The server got the picture of `pts_ns`, and those before it.
    pub fn arrived(&self, pts_ns: u64) {
        self.shared
            .change(|slot| slot.in_flight.retain(|&sent| sent > pts_ns));
    }

    /// The server could not decode a picture: make the next one stand on its own.
    pub fn refresh(&self) {
        self.shared.change(|slot| slot.refresh = true);
    }
}

fn encode(
    shared: &Shared,
    format: Format,
    mode: CameraMode,
    pictures: &mpsc::UnboundedSender<CameraPicture>,
) -> Result<()> {
    let CameraMode { width, height, fps } = mode;
    let mut jpeg = match format {
        Format::Jpeg => Some(Decoder::jpeg()?),
        Format::Yuy2 => None,
    };
    let mut encoder = Encoder::new(width, height, fps)?;
    let mut i420 = Vec::new();
    let mut refresh = false;
    while let Some((raw, refresh_asked)) = shared.next() {
        refresh |= refresh_asked;
        let converted = match &mut jpeg {
            Some(decoder) => decoder.decode(&raw.data, width, height, &mut i420),
            None => yuy2_to_i420(&raw.data, raw.stride, width, height, &mut i420),
        };
        // Cameras give a broken picture now and then, most of all the first.
        if let Err(err) = converted {
            tracing::debug!(error = %err, "skipped a picture of the camera");
            continue;
        }
        let picture = CameraPicture {
            pts_ns: raw.pts_ns,
            data: encoder.encode(&i420, refresh)?.to_vec(),
        };
        refresh = false;
        shared.change(|slot| slot.in_flight.push_back(raw.pts_ns));
        if pictures.send(picture).is_err() {
            break;
        }
    }
    Ok(())
}

fn capture_format(format: Format, mode: CameraMode) -> Object {
    let subtype = match format {
        Format::Yuy2 => MediaSubtype::Raw,
        Format::Jpeg => MediaSubtype::Mjpg,
    };
    let rate = |num| Fraction { num, denom: 1 };
    let mut object = object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        property!(FormatProperties::MediaType, Id, MediaType::Video),
        property!(FormatProperties::MediaSubtype, Id, subtype),
        property!(
            FormatProperties::VideoSize,
            Rectangle,
            Rectangle {
                width: mode.width,
                height: mode.height
            }
        ),
        // Rates such as 30000/1001 were rounded.
        property!(
            FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            rate(mode.fps),
            rate(1),
            rate(mode.fps + 1)
        ),
    );
    if format == Format::Yuy2 {
        object.properties.push(property!(
            FormatProperties::VideoFormat,
            Id,
            VideoFormat::YUY2
        ));
    }
    object
}

/// Ask for buffers in memory that can be mapped. The kernel's cameras lend theirs as DMA-BUFs.
fn capture_buffers() -> Object {
    let types = (1 << spa::sys::SPA_DATA_MemFd)
        | (1 << spa::sys::SPA_DATA_DmaBuf)
        | (1 << spa::sys::SPA_DATA_MemPtr);
    let types = ChoiceValue::Int(Choice(
        ChoiceFlags::empty(),
        ChoiceEnum::Flags {
            default: types,
            flags: vec![],
        },
    ));
    Object {
        type_: SpaTypes::ObjectParamBuffers.as_raw(),
        id: ParamType::Buffers.as_raw(),
        properties: vec![Property::new(
            spa::sys::SPA_PARAM_BUFFERS_dataType,
            Value::Choice(types),
        )],
    }
}

fn run_capture(
    shared: &Arc<Shared>,
    serial: u32,
    format: Format,
    mode: CameraMode,
    quit_rx: pw::channel::Receiver<()>,
) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None).context("PipeWire main loop")?;
    let quit = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |()| quit.quit());
    let context = pw::context::ContextRc::new(&mainloop, None).context("PipeWire context")?;
    let core = context.connect_rc(None).context("PipeWire connection")?;
    let stream = pw::stream::StreamBox::new(
        &core,
        "Shakkei Camera",
        properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Camera",
            *pw::keys::APP_NAME => "Shakkei",
            "target.object" => serial.to_string(),
            // This camera or none: another one must not be opened when it is unplugged.
            "node.dont-reconnect" => "true",
            "node.dont-fallback" => "true",
        },
    )
    .context("PipeWire stream")?;

    let buffers = serialize(capture_buffers())?;
    let quit = mainloop.clone();
    let start = Instant::now();
    let shared = Arc::clone(shared);
    let _listener = stream
        .add_local_listener::<()>()
        .state_changed(move |_, (), _, state| {
            if let pw::stream::StreamState::Error(err) = state {
                tracing::warn!(err, "the camera failed");
                quit.quit();
            }
        })
        .param_changed(move |stream, (), id, param| {
            if id == ParamType::Format.as_raw() && param.is_some() {
                let _ = Pod::from_bytes(&buffers).map(|pod| stream.update_params(&mut [pod]));
            }
        })
        .process(move |stream, ()| {
            let mut newest = None;
            while let Some(buffer) = stream.dequeue_buffer() {
                newest = Some(buffer);
            }
            let Some(mut buffer) = newest else {
                return;
            };
            let Some(data) = buffer.datas_mut().first_mut() else {
                return;
            };
            let chunk = data.chunk();
            let (offset, size) = (chunk.offset() as usize, chunk.size() as usize);
            let stride = match usize::try_from(chunk.stride()) {
                Ok(stride) if stride > 0 => stride,
                _ => mode.width as usize * 2,
            };
            let picture = data.data().and_then(|data| {
                let end = offset.checked_add(size)?.min(data.len());
                data.get(offset..end).filter(|data| !data.is_empty())
            });
            let Some(picture) = picture else {
                return;
            };
            let raw = Raw {
                data: picture.to_vec(),
                stride,
                pts_ns: start.elapsed().as_nanos() as u64,
            };
            shared.change(|slot| slot.newest = Some(raw));
        })
        .register()
        .context("PipeWire stream listener")?;

    let format = serialize(capture_format(format, mode))?;
    let format = Pod::from_bytes(&format).context("invalid camera format")?;
    stream
        .connect(
            spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::DONT_RECONNECT,
            &mut [format],
        )
        .context("PipeWire stream connection")?;
    mainloop.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(width: u32, height: u32, fps: u32) -> CameraMode {
        CameraMode { width, height, fps }
    }

    fn offer(subtype: MediaSubtype, format: Option<VideoFormat>, size: (u32, u32)) -> Object {
        let rate = |num, denom| Fraction { num, denom };
        let mut object = object!(
            SpaTypes::ObjectParamFormat,
            ParamType::EnumFormat,
            property!(FormatProperties::MediaType, Id, MediaType::Video),
            property!(FormatProperties::MediaSubtype, Id, subtype),
            property!(
                FormatProperties::VideoSize,
                Rectangle,
                Rectangle {
                    width: size.0,
                    height: size.1
                }
            ),
            property!(
                FormatProperties::VideoFramerate,
                Choice,
                Enum,
                Fraction,
                rate(60, 1),
                rate(30000, 1001),
                rate(15, 1)
            ),
        );
        if let Some(format) = format {
            object
                .properties
                .push(property!(FormatProperties::VideoFormat, Id, format));
        }
        object
    }

    #[test]
    fn only_formats_in_colour_that_can_be_read_are_offered() {
        let read = |subtype, format, size| {
            let bytes = serialize(offer(subtype, format, size)).unwrap();
            let Ok((_, Value::Object(object))) = PodDeserializer::deserialize_any_from(&bytes)
            else {
                panic!("not an object");
            };
            read_format(&object)
        };
        let raw = MediaSubtype::Raw;
        assert_eq!(
            read(raw, Some(VideoFormat::YUY2), (640, 480)),
            [(mode(640, 480, 30), Format::Yuy2)]
        );
        assert_eq!(
            read(MediaSubtype::Mjpg, None, (1280, 720)),
            [(mode(1280, 720, 30), Format::Jpeg)]
        );
        assert_eq!(read(raw, Some(VideoFormat::GRAY8), (640, 360)), []);
        assert_eq!(read(MediaSubtype::Mjpg, None, (2592, 1944)), []);
    }

    #[test]
    fn rates_are_the_most_up_to_30() {
        let pick = |rates: &[(u32, u32)]| {
            let rates = rates.iter().map(|&(num, denom)| Fraction { num, denom });
            pick_fps(&rates.collect::<Vec<_>>())
        };
        assert_eq!(pick(&[(60, 1), (30, 1), (5, 1)]), Some(30));
        assert_eq!(pick(&[(10, 1), (5, 1)]), Some(10));
        assert_eq!(pick(&[(90, 1), (60, 1)]), Some(60));
        assert_eq!(pick(&[(1, 0), (0, 1)]), None);
    }

    #[test]
    fn sizes_are_offered_once_and_720p_first() {
        let camera = LocalCamera::new(
            1,
            "Camera".into(),
            vec![
                (mode(1920, 1080, 30), Format::Jpeg),
                (mode(640, 480, 30), Format::Jpeg),
                (mode(640, 480, 30), Format::Yuy2),
                (mode(1280, 720, 10), Format::Yuy2),
                (mode(1280, 720, 30), Format::Jpeg),
                (mode(960, 540, 15), Format::Yuy2),
            ],
        );
        assert_eq!(
            camera.camera.modes,
            [
                mode(1280, 720, 30),
                mode(640, 480, 30),
                mode(1920, 1080, 30),
                mode(960, 540, 15)
            ]
        );
        assert_eq!(
            camera.formats,
            [Format::Jpeg, Format::Yuy2, Format::Jpeg, Format::Yuy2]
        );
    }

    #[test]
    fn a_newer_picture_takes_the_place_of_one_that_waits() {
        let shared = Shared::default();
        let take = |pts_ns| {
            shared.change(|slot| {
                slot.newest = Some(Raw {
                    data: vec![],
                    stride: 0,
                    pts_ns,
                });
            });
        };
        for pts in 0..MAX_IN_FLIGHT as u64 {
            take(pts);
            assert_eq!(shared.next().unwrap().0.pts_ns, pts);
            shared.change(|slot| slot.in_flight.push_back(pts));
        }
        // The network is busy, and pictures go on coming.
        take(10);
        take(11);
        std::thread::scope(|scope| {
            let next = scope.spawn(|| shared.next().unwrap().0.pts_ns);
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!next.is_finished());
            shared.change(|slot| slot.in_flight.retain(|&sent| sent > 0));
            assert_eq!(next.join().unwrap(), 11);
        });
        shared.change(|slot| slot.closed = true);
        assert!(shared.next().is_none());
    }
}
