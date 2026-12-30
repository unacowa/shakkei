//! The client's cameras as cameras of the session: `PipeWire` nodes that apps find like any
//! other. They outlive the connection, so that an app keeps its camera while the client is away.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result};
use pipewire as pw;
use pw::spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use pw::spa::param::video::{VideoFormat, VideoInfoRaw};
use pw::spa::param::ParamType;
use pw::spa::pod::serialize::PodSerializer;
use pw::spa::pod::{object, property, ChoiceValue, Object, Pod, Property, Value};
use pw::spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Fraction, Id, Rectangle, SpaTypes};
use pw::stream::{StreamFlags, StreamListener, StreamRc, StreamState};
use pw::{properties::properties, spa};
use shakkei_codec::camera::i420_len;
use shakkei_proto::camera::{
    sanitize_cameras, Camera, CameraMessage, CameraMode, VIRTUAL_CAMERA_PREFIX,
};
use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;

/// How long a client that connects has to name its cameras before those of the last one go.
const LIST_TIMEOUT: Duration = Duration::from_secs(5);

/// The newest picture of a camera, until its node has shown it.
type PictureSlot = Arc<Mutex<Option<Vec<u8>>>>;

/// The cameras of the session.
#[derive(Clone, Default)]
pub struct VirtualCameras(Arc<Mutex<State>>);

#[derive(Default)]
struct State {
    /// Where messages for the connected client go.
    client: Option<mpsc::UnboundedSender<ControlMessage>>,
    /// Whether that client has named its cameras.
    listed: bool,
    cameras: Vec<VirtualCamera>,
    /// The thread that keeps the nodes.
    nodes: Option<pw::channel::Sender<Command>>,
}

struct VirtualCamera {
    /// Names the node. A camera that comes back gets the same one, as apps remember it.
    index: u32,
    /// The client's id for it, while that client is connected.
    id: Option<u32>,
    name: String,
    modes: Vec<CameraMode>,
    /// What an app takes from it now.
    wanted: Option<CameraMode>,
    picture: PictureSlot,
}

enum Command {
    Add {
        index: u32,
        name: String,
        modes: Vec<CameraMode>,
        picture: PictureSlot,
    },
    Remove(u32),
    /// There is a new picture.
    Show(u32),
}

impl State {
    fn command(&self, command: Command) {
        if let Some(nodes) = &self.nodes {
            let _ = nodes.send(command);
        }
    }

    fn tell_client(&self, message: CameraMessage) {
        if let Some(client) = &self.client {
            let _ = client.send(ControlMessage::Camera(message));
        }
    }

    /// Make the session's cameras those of `list`. The ones that stay keep their node. Returns
    /// the ones to add.
    fn replace(&mut self, list: Vec<Camera>) -> Vec<Command> {
        let mut before = std::mem::take(&mut self.cameras);
        let mut new = Vec::new();
        for camera in list {
            // By what it is, as its id may be of another connection.
            let same = |c: &VirtualCamera| c.name == camera.name && c.modes == camera.modes;
            let kept = before
                .iter()
                .position(|c| same(c) && c.id == Some(camera.id))
                .or_else(|| before.iter().position(same));
            match kept.map(|i| before.remove(i)) {
                Some(mut kept) => {
                    let id = kept.id.replace(camera.id);
                    if let Some(mode) = kept.wanted.filter(|_| id != kept.id) {
                        self.tell_client(CameraMessage::Start {
                            id: camera.id,
                            mode,
                        });
                    }
                    self.cameras.push(kept);
                }
                None => new.push(camera),
            }
        }
        for gone in before {
            self.command(Command::Remove(gone.index));
            if let (Some(id), Some(_)) = (gone.id, gone.wanted) {
                self.tell_client(CameraMessage::Stop { id });
            }
        }
        let mut commands = Vec::new();
        for Camera { id, name, modes } in new {
            let index = (0..)
                .find(|index| self.cameras.iter().all(|c| c.index != *index))
                .unwrap_or_default();
            let picture = PictureSlot::default();
            commands.push(Command::Add {
                index,
                name: name.clone(),
                modes: modes.clone(),
                picture: Arc::clone(&picture),
            });
            self.cameras.push(VirtualCamera {
                index,
                id: Some(id),
                name,
                modes,
                wanted: None,
                picture,
            });
        }
        commands
    }

    /// An app began or ceased to use a camera, or changed its mode.
    fn set_wanted(&mut self, index: u32, wanted: Option<CameraMode>) {
        let Some(camera) = self.cameras.iter_mut().find(|c| c.index == index) else {
            return;
        };
        if std::mem::replace(&mut camera.wanted, wanted) == wanted {
            return;
        }
        tracing::info!(name = camera.name, ?wanted, "use of a camera changed");
        if let Some(id) = camera.id {
            self.tell_client(match wanted {
                Some(mode) => CameraMessage::Start { id, mode },
                None => CameraMessage::Stop { id },
            });
        }
    }
}

impl VirtualCameras {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Serve a client that has connected. Cameras in use are asked of it once it names them.
    pub fn attach(&self, client: mpsc::UnboundedSender<ControlMessage>) -> CameraLink {
        {
            let mut state = self.state();
            state.client = Some(client);
            state.listed = false;
        }
        let cameras = self.clone();
        let timeout = tokio::spawn(async move {
            tokio::time::sleep(LIST_TIMEOUT).await;
            if !cameras.state().listed {
                cameras.set_list(Vec::new());
            }
        });
        CameraLink {
            cameras: self.clone(),
            timeout,
        }
    }

    fn set_list(&self, list: Vec<Camera>) {
        let mut state = self.state();
        state.listed = true;
        let new = state.replace(sanitize_cameras(list));
        if new.is_empty() {
            return;
        }
        if state.nodes.is_none() {
            state.nodes = self
                .start_nodes()
                .inspect_err(|err| tracing::warn!(error = %err, "no cameras in the session"))
                .ok();
        }
        for command in new {
            state.command(command);
        }
    }

    /// Start the thread that keeps the nodes, for the rest of the server's life.
    fn start_nodes(&self) -> Result<pw::channel::Sender<Command>> {
        let (commands_tx, commands) = pw::channel::channel();
        let cameras = self.clone();
        std::thread::Builder::new()
            .name("pw-cameras".into())
            .spawn(move || {
                if let Err(err) = run_nodes(cameras.clone(), commands) {
                    tracing::warn!(error = %err, "no cameras in the session");
                }
                // The next list starts over.
                let mut state = cameras.state();
                state.nodes = None;
                for camera in std::mem::take(&mut state.cameras) {
                    if let (Some(id), Some(_)) = (camera.id, camera.wanted) {
                        state.tell_client(CameraMessage::Stop { id });
                    }
                }
            })
            .context("failed to spawn pw-cameras thread")?;
        Ok(commands_tx)
    }
}

/// The cameras of the client that is connected, until this is dropped.
pub struct CameraLink {
    cameras: VirtualCameras,
    timeout: tokio::task::JoinHandle<()>,
}

impl Drop for CameraLink {
    fn drop(&mut self) {
        self.timeout.abort();
        let mut state = self.cameras.state();
        state.client = None;
        for camera in &mut state.cameras {
            camera.id = None;
        }
    }
}

impl CameraLink {
    pub fn client_sent(&self, message: CameraMessage) {
        if let CameraMessage::List(list) = message {
            self.cameras.set_list(list);
        }
    }
}

impl VirtualCameras {
    /// Show an I420 picture of the client's camera `id`. `false` when no app wants it in that
    /// mode (any more).
    pub fn show(&self, id: u32, mode: CameraMode, picture: &mut Vec<u8>) -> bool {
        let state = self.state();
        let camera = state.cameras.iter().find(|c| c.id == Some(id));
        let Some(camera) = camera.filter(|c| c.wanted == Some(mode)) else {
            return false;
        };
        if picture.len() == i420_len(mode.width, mode.height) {
            let mut slot = camera
                .picture
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // The one it replaces was not shown, and its memory serves the next.
            *picture = slot.replace(std::mem::take(picture)).unwrap_or_default();
            drop(slot);
            state.command(Command::Show(camera.index));
        }
        true
    }

    /// Whether an app wants the client's camera `id` in that mode.
    pub fn is_wanted(&self, id: u32, mode: CameraMode) -> bool {
        let state = self.state();
        let mut cameras = state.cameras.iter();
        cameras.any(|c| c.id == Some(id) && c.wanted == Some(mode))
    }
}

fn serialize(object: Object) -> Result<Vec<u8>> {
    let written =
        PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &Value::Object(object));
    let (cursor, _) =
        written.map_err(|e| anyhow::anyhow!("failed to serialize a SPA pod: {e:?}"))?;
    Ok(cursor.into_inner())
}

fn node_format(mode: CameraMode) -> Object {
    let mut object = object!(
        SpaTypes::ObjectParamFormat,
        ParamType::EnumFormat,
        property!(FormatProperties::MediaType, Id, MediaType::Video),
        property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
        property!(FormatProperties::VideoFormat, Id, VideoFormat::I420),
        property!(
            FormatProperties::VideoSize,
            Rectangle,
            Rectangle {
                width: mode.width,
                height: mode.height
            }
        ),
        property!(
            FormatProperties::VideoFramerate,
            Fraction,
            Fraction {
                num: mode.fps,
                denom: 1
            }
        ),
    );
    for (key, value) in [
        (
            FormatProperties::VideoColorRange,
            spa::sys::SPA_VIDEO_COLOR_RANGE_16_235,
        ),
        (
            FormatProperties::VideoColorMatrix,
            spa::sys::SPA_VIDEO_COLOR_MATRIX_BT601,
        ),
    ] {
        let value = Value::Id(Id(value));
        object.properties.push(Property::new(key.as_raw(), value));
    }
    object
}

/// One plane after the other in shared memory.
fn node_buffers(mode: CameraMode) -> Object {
    let int = |key, value| Property::new(key, Value::Int(value));
    let choice = |key, value| {
        let choice = Choice(ChoiceFlags::empty(), value);
        Property::new(key, Value::Choice(ChoiceValue::Int(choice)))
    };
    Object {
        type_: SpaTypes::ObjectParamBuffers.as_raw(),
        id: ParamType::Buffers.as_raw(),
        properties: vec![
            choice(
                spa::sys::SPA_PARAM_BUFFERS_buffers,
                ChoiceEnum::Range {
                    default: 4,
                    min: 2,
                    max: 16,
                },
            ),
            int(spa::sys::SPA_PARAM_BUFFERS_blocks, 1),
            int(
                spa::sys::SPA_PARAM_BUFFERS_size,
                i420_len(mode.width, mode.height) as i32,
            ),
            int(spa::sys::SPA_PARAM_BUFFERS_stride, mode.width as i32),
            choice(
                spa::sys::SPA_PARAM_BUFFERS_dataType,
                ChoiceEnum::Flags {
                    default: (1 << spa::sys::SPA_DATA_MemFd) | (1 << spa::sys::SPA_DATA_MemPtr),
                    flags: vec![],
                },
            ),
        ],
    }
}

/// What a node's callbacks keep.
struct Node {
    index: u32,
    cameras: VirtualCameras,
    picture: PictureSlot,
    mode: Option<CameraMode>,
    streaming: bool,
}

impl Node {
    /// A node streams while an app is linked to it and takes its pictures.
    fn update(&self) {
        let wanted = self.mode.filter(|_| self.streaming);
        self.cameras.state().set_wanted(self.index, wanted);
    }
}

fn add_node(
    core: &pw::core::CoreRc,
    cameras: &VirtualCameras,
    index: u32,
    name: &str,
    modes: &[CameraMode],
    picture: PictureSlot,
) -> Result<(StreamListener<Node>, StreamRc)> {
    let node_name = format!("{VIRTUAL_CAMERA_PREFIX}{index}");
    let stream = StreamRc::new(
        core.clone(),
        &node_name,
        properties! {
            *pw::keys::MEDIA_CLASS => "Video/Source",
            *pw::keys::MEDIA_ROLE => "Camera",
            *pw::keys::NODE_NAME => node_name.as_str(),
            *pw::keys::NODE_DESCRIPTION => name,
        },
    )
    .context("PipeWire stream")?;
    let node = Node {
        index,
        cameras: cameras.clone(),
        picture,
        mode: None,
        streaming: false,
    };
    let listener = stream
        .add_local_listener_with_user_data(node)
        .state_changed(|_, node, _, state| {
            node.streaming = state == StreamState::Streaming;
            node.update();
        })
        .param_changed(|stream, node, id, param| {
            if id != ParamType::Format.as_raw() {
                return;
            }
            let mut info = VideoInfoRaw::new();
            node.mode = param
                .filter(|param| info.parse(param).is_ok())
                .map(|_| CameraMode {
                    width: info.size().width,
                    height: info.size().height,
                    fps: info.framerate().num,
                });
            if let Some(Ok(buffers)) = node.mode.map(|mode| serialize(node_buffers(mode))) {
                let _ = Pod::from_bytes(&buffers).map(|pod| stream.update_params(&mut [pod]));
            }
            node.update();
        })
        .process(|stream, node| {
            let mut slot = node.picture.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(picture) = slot.as_ref() else {
                return;
            };
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let Some(data) = buffer.datas_mut().first_mut() else {
                return;
            };
            // One of the mode before may still be here.
            let expected = node.mode.map(|mode| i420_len(mode.width, mode.height));
            let room = data.data().and_then(|data| data.get_mut(..picture.len()));
            let size = match room.filter(|_| expected == Some(picture.len())) {
                Some(room) => {
                    room.copy_from_slice(picture);
                    picture.len()
                }
                None => 0,
            };
            let chunk = data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = node.mode.map_or(0, |mode| mode.width as i32);
            *chunk.size_mut() = size as u32;
            *slot = None;
        })
        .register()
        .context("PipeWire stream listener")?;

    let formats = modes.iter().map(|&mode| serialize(node_format(mode)));
    let formats = formats.collect::<Result<Vec<_>>>()?;
    let mut formats: Vec<&Pod> = formats.iter().filter_map(|f| Pod::from_bytes(f)).collect();
    stream
        .connect(
            spa::utils::Direction::Output,
            None,
            StreamFlags::DRIVER | StreamFlags::MAP_BUFFERS,
            &mut formats,
        )
        .context("PipeWire stream connection")?;
    Ok((listener, stream))
}

fn run_nodes(cameras: VirtualCameras, commands: pw::channel::Receiver<Command>) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None).context("PipeWire main loop")?;
    let context = pw::context::ContextRc::new(&mainloop, None).context("PipeWire context")?;
    let core = context.connect_rc(None).context("PipeWire connection")?;
    let quit = mainloop.clone();
    let _core_listener = core
        .add_listener_local()
        .error(move |id, _, res, message| {
            if id == pw::core::PW_ID_CORE {
                tracing::warn!(res, message, "lost PipeWire, and the session's cameras");
                quit.quit();
            }
        })
        .register();
    let nodes = std::cell::RefCell::new(HashMap::new());
    let _commands = commands.attach(mainloop.loop_(), move |command| match command {
        Command::Add {
            index,
            name,
            modes,
            picture,
        } => match add_node(&core, &cameras, index, &name, &modes, picture) {
            Ok(node) => {
                tracing::info!(name, "camera of the client added to the session");
                nodes.borrow_mut().insert(index, node);
            }
            Err(err) => tracing::warn!(error = %err, name, "camera not added to the session"),
        },
        Command::Remove(index) => {
            // Dropping it calls its listener back, which looks for a camera that is gone.
            let node = nodes.borrow_mut().remove(&index);
            drop(node);
        }
        Command::Show(index) => {
            if let Some((_, stream)) = nodes.borrow().get(&index) {
                let _ = stream.trigger_process();
            }
        }
    });
    mainloop.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD: CameraMode = CameraMode {
        width: 1280,
        height: 720,
        fps: 30,
    };
    const SD: CameraMode = CameraMode {
        width: 640,
        height: 480,
        fps: 30,
    };

    fn camera(id: u32, name: &str) -> Camera {
        Camera {
            id,
            name: name.into(),
            modes: vec![HD, SD],
        }
    }

    fn told(client: &mut mpsc::UnboundedReceiver<ControlMessage>) -> Vec<CameraMessage> {
        std::iter::from_fn(|| client.try_recv().ok())
            .map(|message| match message {
                ControlMessage::Camera(message) => message,
                other => panic!("{other:?}"),
            })
            .collect()
    }

    fn indices(state: &State) -> Vec<(u32, Option<u32>)> {
        state.cameras.iter().map(|c| (c.index, c.id)).collect()
    }

    #[test]
    fn the_client_opens_a_camera_only_while_an_app_uses_it() {
        let (client, mut messages) = mpsc::unbounded_channel();
        let mut state = State {
            client: Some(client),
            ..State::default()
        };
        assert_eq!(state.replace(vec![camera(7, "a"), camera(8, "b")]).len(), 2);
        assert_eq!(told(&mut messages), []);
        state.set_wanted(1, Some(HD));
        state.set_wanted(1, Some(HD));
        let start = |id, mode| CameraMessage::Start { id, mode };
        assert_eq!(told(&mut messages), [start(8, HD)]);
        state.set_wanted(1, Some(SD));
        state.set_wanted(1, None);
        let stop = CameraMessage::Stop { id: 8 };
        assert_eq!(told(&mut messages), [start(8, SD), stop]);
    }

    #[test]
    fn cameras_in_use_go_on_when_the_client_comes_back() {
        let (client, mut messages) = mpsc::unbounded_channel();
        let mut state = State {
            client: Some(client),
            ..State::default()
        };
        state.replace(vec![camera(7, "a"), camera(8, "b")]);
        state.set_wanted(1, Some(HD));
        told(&mut messages);
        // The same list again changes nothing.
        assert!(state
            .replace(vec![camera(7, "a"), camera(8, "b")])
            .is_empty());
        assert_eq!(told(&mut messages), []);

        // The client was started again, and has other ids.
        state.cameras.iter_mut().for_each(|c| c.id = None);
        assert!(state
            .replace(vec![camera(2, "b"), camera(3, "a")])
            .is_empty());
        assert_eq!(indices(&state), [(1, Some(2)), (0, Some(3))]);
        assert_eq!(
            told(&mut messages),
            [CameraMessage::Start { id: 2, mode: HD }]
        );

        // It is unplugged, and another takes its place.
        let new = state.replace(vec![camera(3, "a"), camera(4, "c")]);
        assert!(matches!(new[..], [Command::Add { index: 1, .. }]));
        assert_eq!(told(&mut messages), [CameraMessage::Stop { id: 2 }]);
    }

    #[test]
    fn pictures_that_no_app_asked_for_are_refused() {
        let cameras = VirtualCameras::default();
        cameras.state().replace(vec![camera(7, "a")]);
        let mut picture = vec![1; i420_len(HD.width, HD.height)];
        assert!(!cameras.show(7, HD, &mut picture));
        cameras.state().set_wanted(0, Some(HD));
        assert!(cameras.is_wanted(7, HD));
        assert!(!cameras.show(7, SD, &mut picture));
        assert!(!cameras.show(8, HD, &mut picture));
        assert!(cameras.show(7, HD, &mut picture));
        assert!(picture.is_empty());
        let shown = Arc::clone(&cameras.state().cameras[0].picture);
        assert_eq!(shown.lock().unwrap().as_ref().map(Vec::len), Some(1382400));
        // One of another size than announced is not shown.
        assert!(cameras.show(7, HD, &mut vec![0; 10]));
        assert_eq!(shown.lock().unwrap().as_ref().map(Vec::len), Some(1382400));
    }
}
