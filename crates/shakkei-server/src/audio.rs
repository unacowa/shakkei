//! Server-side PipeWire + Opus audio bridge.
//!
//! Puts a virtual `Audio/Sink` and `Audio/Source` into the user's own PipeWire, where they are
//! next to the hardware's (as gnome-remote-desktop's are), and streams what each remote
//! application plays as 48kHz Opus.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use pipewire as pw;
use pw::{properties::properties, spa, types::ObjectType};
use spa::pod::Pod;
use tokio::sync::mpsc;

/// Name of the virtual sink created for remote application speaker output.
pub const VIRTUAL_SINK_NAME: &str = "shakkei_sink";
/// Name of the virtual source created for remote application microphone input.
pub const VIRTUAL_MIC_NAME: &str = "shakkei_mic";

const SAMPLE_RATE: u32 = 48_000;
const FRAME_SAMPLES: usize = 960; // 20ms @ 48kHz
const SINK_CHANNELS: u32 = 2;
const MIC_CHANNELS: u32 = 2;
const MAX_OPUS_PACKET_BYTES: usize = 4000;
/// Cap server mic jitter buffer at ~200ms of 48kHz stereo S16LE (38,400 bytes).
const MAX_MIC_RINGBUF_BYTES: usize = (SAMPLE_RATE as usize) * 2 * 2 / 5;

static MIC_RINGBUF: OnceLock<Arc<Mutex<VecDeque<u8>>>> = OnceLock::new();

fn shared_mic_ringbuf() -> &'static Arc<Mutex<VecDeque<u8>>> {
    MIC_RINGBUF.get_or_init(|| Arc::new(Mutex::new(VecDeque::with_capacity(MAX_MIC_RINGBUF_BYTES))))
}

/// Removes the virtual devices when used; the error if they could not be made.
type VirtualDevices = std::result::Result<Mutex<Option<pw::channel::Sender<()>>>, String>;

static VIRTUAL_DEVICES: OnceLock<VirtualDevices> = OnceLock::new();

/// Ensures the virtual devices exist.
pub fn ensure_virtual_audio_devices() -> Result<()> {
    let devices =
        VIRTUAL_DEVICES.get_or_init(|| start_virtual_devices().map(|quit| Mutex::new(Some(quit))));
    match devices {
        Ok(_) => Ok(()),
        Err(err) => Err(anyhow::anyhow!("{err}")),
    }
}

/// Remove the virtual devices on shutdown.
pub fn remove_virtual_audio_devices() {
    if let Some(Ok(devices)) = VIRTUAL_DEVICES.get() {
        if let Some(quit_tx) = devices.lock().ok().and_then(|mut quit| quit.take()) {
            let _ = quit_tx.send(());
        }
    }
}

/// Register the virtual sink and source on a thread of their own, until the sender is used.
fn start_virtual_devices() -> std::result::Result<pw::channel::Sender<()>, String> {
    let (quit_tx, quit_rx) = pw::channel::channel();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<std::result::Result<(), String>>();
    std::thread::Builder::new()
        .name("pw-server-devices".to_string())
        .spawn(move || {
            if let Err(err) = run_virtual_devices_loop(quit_rx, &ready_tx) {
                tracing::warn!(error = %err, "server PipeWire virtual devices loop exited");
            }
        })
        .map_err(|err| format!("failed to spawn pw-server-devices thread: {err}"))?;
    ready_rx
        .recv()
        .map_err(|err| format!("pw-server-devices thread exited before initializing: {err}"))??;
    Ok(quit_tx)
}

fn run_virtual_devices_loop(
    quit_rx: pw::channel::Receiver<()>,
    ready_tx: &std::sync::mpsc::Sender<std::result::Result<(), String>>,
) -> Result<()> {
    pw::init();

    let mainloop = match pw::main_loop::MainLoopRc::new(None) {
        Ok(m) => m,
        Err(e) => {
            let msg = format!("PipeWire MainLoopRc::new (devices) failed: {e}");
            let _ = ready_tx.send(Err(msg.clone()));
            anyhow::bail!("{msg}");
        }
    };

    let ml_quit_chan = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |_| {
        ml_quit_chan.quit();
    });

    let context = match pw::context::ContextRc::new(&mainloop, None) {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("PipeWire ContextRc::new (devices) failed: {e}");
            let _ = ready_tx.send(Err(msg.clone()));
            anyhow::bail!("{msg}");
        }
    };
    let core = match context.connect_rc(None) {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("PipeWire context.connect_rc (devices) failed: {e}");
            let _ = ready_tx.send(Err(msg.clone()));
            anyhow::bail!("{msg}");
        }
    };

    // Keep a silent default Audio/Sink alive for the entire server session so WirePlumber
    // always has a sink clock driving all remote apps even while per-app capture streams
    // or clients attach/detach.
    let dummy_sink = pw::stream::StreamBox::new(
        &core,
        "shakkei-sink",
        properties! {
            *pw::keys::MEDIA_TYPE => "Audio",
            *pw::keys::MEDIA_CATEGORY => "Duplex",
            *pw::keys::MEDIA_CLASS => "Audio/Sink",
            *pw::keys::NODE_NAME => VIRTUAL_SINK_NAME,
            *pw::keys::NODE_DESCRIPTION => "Shakkei Speaker",
            *pw::keys::AUDIO_CHANNELS => "2",
            "audio.position" => "FL,FR",
            "priority.session" => "2000",
            "priority.driver" => "2000",
        },
    )
    .map_err(|e| anyhow::anyhow!("PipeWire Stream::new (sink) failed: {e}"))?;

    let _dummy_listener = dummy_sink
        .add_local_listener()
        .process(|stream, _: &mut ()| {
            let _ = stream.dequeue_buffer();
        })
        .register()
        .map_err(|e| anyhow::anyhow!("PipeWire stream register (sink) failed: {e}"))?;

    let pod_bytes = build_pcm_format_pod(SINK_CHANNELS)?;
    let mut params = [Pod::from_bytes(&pod_bytes)
        .ok_or_else(|| anyhow::anyhow!("invalid SPA Pod bytes for sink"))?];

    dummy_sink
        .connect(
            spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::MAP_BUFFERS | pw::stream::StreamFlags::RT_PROCESS,
            &mut params,
        )
        .map_err(|e| anyhow::anyhow!("PipeWire stream.connect (sink) failed: {e}"))?;

    // Keep the virtual Audio/Source (shakkei_mic) alive for the entire session so
    // apps like Audacity see a valid 48kHz source immediately at startup, even before the
    // client activates host mic capture on demand.
    let mic_source = pw::stream::StreamBox::new(
        &core,
        "shakkei-mic",
        properties! {
            *pw::keys::MEDIA_TYPE => "Audio",
            *pw::keys::MEDIA_CATEGORY => "Duplex",
            *pw::keys::MEDIA_CLASS => "Audio/Source",
            *pw::keys::NODE_NAME => VIRTUAL_MIC_NAME,
            *pw::keys::NODE_DESCRIPTION => "Shakkei Microphone",
            *pw::keys::AUDIO_CHANNELS => "2",
            "audio.position" => "FL,FR",
            "priority.session" => "2000",
            "priority.driver" => "2000",
        },
    )
    .map_err(|e| anyhow::anyhow!("PipeWire Stream::new (mic) failed: {e}"))?;

    let mic_rb = Arc::clone(shared_mic_ringbuf());
    let _mic_listener = mic_source
        .add_local_listener_with_user_data(mic_rb)
        .process(|stream, rb| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let stride = std::mem::size_of::<i16>() * MIC_CHANNELS as usize;
            let data = &mut datas[0];
            let written_bytes = if let Some(slice) = data.data() {
                let target_bytes = (FRAME_SAMPLES * stride).min(slice.len());
                let mut guard = rb.lock().ok();
                for byte in &mut slice[..target_bytes] {
                    *byte = guard.as_mut().and_then(|q| q.pop_front()).unwrap_or(0);
                }
                target_bytes
            } else {
                0
            };
            let chunk = data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = stride as i32;
            *chunk.size_mut() = written_bytes as u32;
        })
        .register()
        .map_err(|e| anyhow::anyhow!("PipeWire stream register (mic) failed: {e}"))?;

    let mic_pod_bytes = build_pcm_format_pod(MIC_CHANNELS)?;
    let mut mic_params = [Pod::from_bytes(&mic_pod_bytes)
        .ok_or_else(|| anyhow::anyhow!("invalid SPA Pod bytes for mic"))?];

    mic_source
        .connect(
            spa::utils::Direction::Output,
            None,
            pw::stream::StreamFlags::MAP_BUFFERS | pw::stream::StreamFlags::RT_PROCESS,
            &mut mic_params,
        )
        .map_err(|e| anyhow::anyhow!("PipeWire stream.connect (mic) failed: {e}"))?;

    let _ = ready_tx.send(Ok(()));
    mainloop.run();
    Ok(())
}

/// An Opus-encoded 48kHz stereo audio packet captured from the server's virtual speaker sink.
pub struct EncodedAudioPacket {
    pub pts_ns: u64,
    pub data: Vec<u8>,
}

fn build_pcm_format_pod(channels: u32) -> Result<Vec<u8>> {
    let mut audio_info = spa::param::audio::AudioInfoRaw::new();
    audio_info.set_format(spa::param::audio::AudioFormat::S16LE);
    audio_info.set_rate(SAMPLE_RATE);
    audio_info.set_channels(channels);
    let mut position = [0; spa::param::audio::MAX_CHANNELS];
    if channels == 2 {
        position[0] = spa::sys::SPA_AUDIO_CHANNEL_FL;
        position[1] = spa::sys::SPA_AUDIO_CHANNEL_FR;
    } else if channels == 1 {
        position[0] = spa::sys::SPA_AUDIO_CHANNEL_MONO;
    }
    audio_info.set_position(position);

    let obj = pw::spa::pod::Object {
        type_: pw::spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: pw::spa::param::ParamType::EnumFormat.as_raw(),
        properties: audio_info.into(),
    };

    let (cursor, _) = pw::spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &pw::spa::pod::Value::Object(obj),
    )
    .map_err(|e| anyhow::anyhow!("failed to serialize SPA audio format pod: {e:?}"))?;

    Ok(cursor.into_inner())
}

/// A newly appeared remote application audio stream with its per-app Opus packet receiver.
pub struct PlaybackStreamEvent {
    pub stream_id: u32,
    pub app_name: String,
    pub media_name: String,
    pub icon_name: String,
    pub media_role: String,
    pub packets: mpsc::UnboundedReceiver<EncodedAudioPacket>,
}

/// Guard that shuts down the server's PipeWire playback/registry loop when dropped.
pub struct PlaybackBridgeGuard {
    quit_tx: pw::channel::Sender<()>,
}

impl Drop for PlaybackBridgeGuard {
    fn drop(&mut self) {
        let _ = self.quit_tx.send(());
    }
}

/// Channels produced by the server's PipeWire audio registry monitor.
pub struct PlaybackBridgeChannels {
    pub streams: mpsc::UnboundedReceiver<PlaybackStreamEvent>,
    pub mic_active: mpsc::UnboundedReceiver<bool>,
    pub guard: PlaybackBridgeGuard,
}

/// Starts the default virtual speaker sink and watches the PipeWire registry
/// for per-application `Stream/Output/Audio` nodes (playback) and links from the virtual
/// microphone (microphone demand).
pub fn start_per_app_playback_capture() -> Result<PlaybackBridgeChannels> {
    ensure_virtual_audio_devices()?;

    let (tx, rx) = mpsc::unbounded_channel();
    let (mic_tx, mic_rx) = mpsc::unbounded_channel();
    let (quit_tx, quit_rx) = pw::channel::channel();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();

    std::thread::Builder::new()
        .name("pw-server-sink".to_string())
        .spawn(move || {
            if let Err(err) = run_per_app_playback_loop(tx, mic_tx, quit_rx, &ready_tx) {
                tracing::warn!(error = %err, "server PipeWire playback capture loop exited");
            }
        })
        .context("failed to spawn pw-server-sink thread")?;

    ready_rx
        .recv()
        .context("pw-server-sink thread exited before initializing")??;

    Ok(PlaybackBridgeChannels {
        streams: rx,
        mic_active: mic_rx,
        guard: PlaybackBridgeGuard { quit_tx },
    })
}

const SILENCE_HANGOVER_FRAMES: u8 = 15; // 300ms @ 20ms/frame

struct AppCaptureUserData {
    encoder: opus::Encoder,
    pcm_accum: Vec<i16>,
    opus_buf: Vec<u8>,
    start: Instant,
    silence_hangover: u8,
    tx: mpsc::UnboundedSender<EncodedAudioPacket>,
}

struct AppCaptureEntry {
    stream: pw::stream::StreamRc,
    _listener: pw::stream::StreamListener<AppCaptureUserData>,
    cap_node_id: Option<u32>,
    out_ports: Vec<(u32, String)>,
    cap_in_ports: Vec<(u32, String)>,
    linked_in_ports: HashSet<u32>,
    links: Vec<pw::link::Link>,
}

fn try_link_app(core: &pw::core::CoreRc, app_node_id: u32, entry: &mut AppCaptureEntry) {
    if entry.out_ports.is_empty() || entry.cap_in_ports.is_empty() {
        return;
    }
    let cap_node_id = entry.cap_node_id.unwrap_or_else(|| entry.stream.node_id());
    if cap_node_id == u32::MAX {
        return;
    }

    let has_mono = entry.out_ports.iter().any(|(_, ch)| ch == "MONO");
    for (idx, (cap_port_id, cap_ch)) in entry.cap_in_ports.iter().enumerate() {
        if entry.linked_in_ports.contains(cap_port_id) {
            continue;
        }

        // Prefer exact channel match (FL->FL, FR->FR), then MONO->both, and only
        // fall back to positional indexing once all output channels are present.
        let out_port_id = entry
            .out_ports
            .iter()
            .find(|(_, ch)| !cap_ch.is_empty() && ch == cap_ch)
            .or_else(|| {
                if has_mono {
                    entry.out_ports.iter().find(|(_, ch)| ch == "MONO")
                } else if entry.out_ports.len() >= 2 {
                    entry.out_ports.get(idx % entry.out_ports.len())
                } else {
                    None
                }
            })
            .map(|(id, _)| *id);

        let Some(out_port_id) = out_port_id else {
            continue;
        };

        match core.create_object::<pw::link::Link>(
            "link-factory",
            &properties! {
                "link.output.node" => app_node_id.to_string(),
                "link.output.port" => out_port_id.to_string(),
                "link.input.node" => cap_node_id.to_string(),
                "link.input.port" => cap_port_id.to_string(),
                "link.passive" => "true",
                "object.linger" => "false",
            },
        ) {
            Ok(link) => {
                entry.links.push(link);
                entry.linked_in_ports.insert(*cap_port_id);
            }
            Err(err) => {
                tracing::warn!(
                    app_node_id,
                    cap_node_id,
                    error = %err,
                    "failed to link remote app audio port to per-app capture"
                );
            }
        }
    }
}

/// Who listens to the virtual microphone. An app that records something else, such as what a
/// speaker plays, must not open the user's microphone.
#[derive(Default)]
struct MicUse {
    mic_node: Option<u32>,
    /// The node each link leads from.
    links: HashMap<u32, u32>,
    in_use: bool,
}

impl MicUse {
    /// Whether the microphone is used now, if that changed.
    fn update(&mut self, change: impl FnOnce(&mut Self)) -> Option<bool> {
        change(self);
        let in_use = self
            .mic_node
            .is_some_and(|mic| self.links.values().any(|&from| from == mic));
        (std::mem::replace(&mut self.in_use, in_use) != in_use).then_some(in_use)
    }
}

fn run_per_app_playback_loop(
    event_tx: mpsc::UnboundedSender<PlaybackStreamEvent>,
    mic_active_tx: mpsc::UnboundedSender<bool>,
    quit_rx: pw::channel::Receiver<()>,
    ready_tx: &std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    pw::init();

    let mainloop = match pw::main_loop::MainLoopRc::new(None) {
        Ok(m) => m,
        Err(e) => {
            let err = anyhow::anyhow!("PipeWire MainLoopRc::new failed: {e}");
            let _ = ready_tx.send(Err(anyhow::anyhow!("{err}")));
            return Err(err);
        }
    };

    let ml_quit_chan = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |_| {
        ml_quit_chan.quit();
    });

    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|e| anyhow::anyhow!("PipeWire ContextRc::new failed: {e}"))?;
    let core = context
        .connect_rc(None)
        .map_err(|e| anyhow::anyhow!("PipeWire context.connect_rc failed: {e}"))?;

    let registry = core
        .get_registry_rc()
        .map_err(|e| anyhow::anyhow!("PipeWire get_registry_rc failed: {e}"))?;

    let apps: Rc<RefCell<HashMap<u32, AppCaptureEntry>>> = Rc::new(RefCell::new(HashMap::new()));
    let apps_global = Rc::clone(&apps);
    let apps_remove = Rc::clone(&apps);
    let mic_use = Rc::new(RefCell::new(MicUse::default()));
    let update_mic = move |change: &dyn Fn(&mut MicUse)| {
        if let Some(active) = mic_use.borrow_mut().update(change) {
            tracing::info!(
                active,
                "a remote app started or stopped listening to the microphone"
            );
            let _ = mic_active_tx.send(active);
        }
    };
    let update_mic_removed = update_mic.clone();
    let core_global = core.clone();
    let ml_quit = mainloop.clone();

    let _registry_listener = registry
        .add_listener_local()
        .global(move |obj| {
            let Some(props) = obj.props else {
                return;
            };

            match obj.type_ {
                ObjectType::Node => {
                    let media_class = props.get("media.class").unwrap_or("");
                    let node_name = props.get("node.name").unwrap_or("");
                    if let Some(app_id_str) = node_name.strip_prefix("shakkei-cap-") {
                        if let Ok(app_node_id) = app_id_str.parse::<u32>() {
                            let mut map = apps_global.borrow_mut();
                            if let Some(entry) = map.get_mut(&app_node_id) {
                                entry.cap_node_id = Some(obj.id);
                                try_link_app(&core_global, app_node_id, entry);
                            }
                        }
                        return;
                    }
                    if node_name == VIRTUAL_MIC_NAME {
                        update_mic(&|mic| mic.mic_node = Some(obj.id));
                        return;
                    }
                    if media_class != "Stream/Output/Audio" {
                        return;
                    }

                    let app_name = props
                        .get("application.name")
                        .filter(|s| !s.is_empty())
                        .or_else(|| props.get("node.name").filter(|s| !s.is_empty()))
                        .unwrap_or("Remote App")
                        .to_string();
                    let media_name = props.get("media.name").unwrap_or("").to_string();
                    let icon_name = props
                        .get("application.icon-name")
                        .filter(|s| !s.is_empty())
                        .or_else(|| props.get("media.icon-name").filter(|s| !s.is_empty()))
                        .or_else(|| {
                            props
                                .get("application.process.binary")
                                .filter(|s| !s.is_empty())
                        })
                        .unwrap_or("")
                        .to_string();
                    let media_role = props
                        .get("media.role")
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Music")
                        .to_string();

                    let Ok(mut encoder) = opus::Encoder::new(
                        SAMPLE_RATE,
                        opus::Channels::Stereo,
                        opus::Application::Audio,
                    ) else {
                        return;
                    };
                    // Bound stereo Opus bitrate so VBR spikes stay compact when paired with
                    // 1-packet datagram redundancy over constrained Wi-Fi / Tailscale links.
                    let _ = encoder.set_bitrate(opus::Bitrate::Bits(96_000));
                    let _ = encoder.set_complexity(8);
                    let Ok(pod_bytes) = build_pcm_format_pod(SINK_CHANNELS) else {
                        return;
                    };
                    let Some(pod) = Pod::from_bytes(&pod_bytes) else {
                        return;
                    };

                    let cap_name = format!("shakkei-cap-{}", obj.id);
                    let Ok(cap_stream) = pw::stream::StreamRc::new(
                        core_global.clone(),
                        &cap_name,
                        properties! {
                            *pw::keys::MEDIA_TYPE => "Audio",
                            *pw::keys::MEDIA_CATEGORY => "Capture",
                            *pw::keys::MEDIA_ROLE => "Music",
                            *pw::keys::NODE_NAME => cap_name.as_str(),
                            *pw::keys::AUDIO_CHANNELS => "2",
                            "audio.position" => "FL,FR",
                            "node.autoconnect" => "false",
                            "node.passive" => "true",
                        },
                    ) else {
                        return;
                    };

                    let (pkt_tx, pkt_rx) = mpsc::unbounded_channel();
                    let user_data = AppCaptureUserData {
                        encoder,
                        pcm_accum: Vec::with_capacity(FRAME_SAMPLES * SINK_CHANNELS as usize * 2),
                        opus_buf: vec![0u8; MAX_OPUS_PACKET_BYTES],
                        start: Instant::now(),
                        silence_hangover: 0,
                        tx: pkt_tx,
                    };

                    let Ok(listener) = cap_stream
                        .add_local_listener_with_user_data(user_data)
                        .process(|stream, st| {
                            let Some(mut buffer) = stream.dequeue_buffer() else {
                                return;
                            };
                            let datas = buffer.datas_mut();
                            if datas.is_empty() {
                                return;
                            }
                            let data = &mut datas[0];
                            let valid_bytes = data.chunk().size() as usize;
                            let Some(bytes) = data.data() else {
                                return;
                            };
                            let slice = &bytes[..valid_bytes.min(bytes.len())];
                            for &chunk in slice.as_chunks::<2>().0 {
                                st.pcm_accum.push(i16::from_le_bytes(chunk));
                            }

                            let frame_total_samples = FRAME_SAMPLES * SINK_CHANNELS as usize;
                            while st.pcm_accum.len() >= frame_total_samples {
                                let mut send_failed = false;
                                {
                                    let frame = &st.pcm_accum[..frame_total_samples];
                                    let is_silent = frame.iter().all(|&s| s.abs() <= 16);
                                    let should_send = if !is_silent {
                                        st.silence_hangover = SILENCE_HANGOVER_FRAMES;
                                        true
                                    } else if st.silence_hangover > 0 {
                                        st.silence_hangover -= 1;
                                        true
                                    } else {
                                        false
                                    };
                                    if should_send {
                                        if let Ok(encoded_len) =
                                            st.encoder.encode(frame, &mut st.opus_buf)
                                        {
                                            let pkt = EncodedAudioPacket {
                                                pts_ns: st.start.elapsed().as_nanos() as u64,
                                                data: st.opus_buf[..encoded_len].to_vec(),
                                            };
                                            send_failed = st.tx.send(pkt).is_err();
                                        }
                                    }
                                }
                                st.pcm_accum.drain(..frame_total_samples);
                                if send_failed {
                                    break;
                                }
                            }
                        })
                        .register()
                    else {
                        return;
                    };

                    let mut cap_params = [pod];
                    if cap_stream
                        .connect(
                            spa::utils::Direction::Input,
                            None,
                            pw::stream::StreamFlags::MAP_BUFFERS
                                | pw::stream::StreamFlags::RT_PROCESS,
                            &mut cap_params,
                        )
                        .is_err()
                    {
                        return;
                    }

                    if event_tx
                        .send(PlaybackStreamEvent {
                            stream_id: obj.id,
                            app_name: app_name.clone(),
                            media_name: media_name.clone(),
                            icon_name: icon_name.clone(),
                            media_role: media_role.clone(),
                            packets: pkt_rx,
                        })
                        .is_err()
                    {
                        ml_quit.quit();
                        return;
                    }

                    tracing::info!(
                        stream_id = obj.id,
                        app_name,
                        media_name,
                        icon_name,
                        media_role,
                        "registered per-app PipeWire audio capture"
                    );

                    apps_global.borrow_mut().insert(
                        obj.id,
                        AppCaptureEntry {
                            stream: cap_stream,
                            _listener: listener,
                            cap_node_id: None,
                            out_ports: Vec::new(),
                            cap_in_ports: Vec::new(),
                            linked_in_ports: HashSet::new(),
                            links: Vec::new(),
                        },
                    );
                }
                ObjectType::Port => {
                    let Some(node_id) = props.get("node.id").and_then(|s| s.parse::<u32>().ok())
                    else {
                        return;
                    };
                    let dir = props.get("port.direction");
                    let channel = props.get("audio.channel").unwrap_or("").to_string();

                    let mut map = apps_global.borrow_mut();
                    if dir == Some("out") {
                        if let Some(entry) = map.get_mut(&node_id) {
                            entry.out_ports.push((obj.id, channel));
                            try_link_app(&core_global, node_id, entry);
                        }
                    } else if dir == Some("in") {
                        for (&app_node_id, entry) in map.iter_mut() {
                            if entry.cap_node_id == Some(node_id)
                                || entry.stream.node_id() == node_id
                            {
                                entry.cap_in_ports.push((obj.id, channel));
                                try_link_app(&core_global, app_node_id, entry);
                                break;
                            }
                        }
                    }
                }
                ObjectType::Link => {
                    let from = props.get("link.output.node").and_then(|s| s.parse().ok());
                    if let Some(from) = from {
                        update_mic(&|mic| {
                            mic.links.insert(obj.id, from);
                        });
                    }
                }
                _ => {}
            }
        })
        .global_remove(move |id| {
            if apps_remove.borrow_mut().remove(&id).is_some() {
                tracing::info!(stream_id = id, "removed per-app PipeWire audio capture");
            }
            update_mic_removed(&|mic| {
                mic.links.remove(&id);
                mic.mic_node = mic.mic_node.filter(|&node| node != id);
            });
        })
        .register();

    let _ = ready_tx.send(Ok(()));
    mainloop.run();
    Ok(())
}

/// Receives Opus-encoded microphone audio packets from the client and feeds them
/// into the PipeWire `Audio/Source` node (`shakkei_mic`).
pub struct AudioMicInjector {
    ringbuf: Arc<Mutex<VecDeque<u8>>>,
    decoder: Mutex<opus::Decoder>,
}

impl AudioMicInjector {
    pub fn new() -> Result<Self> {
        ensure_virtual_audio_devices()?;

        let decoder = opus::Decoder::new(SAMPLE_RATE, opus::Channels::Mono)
            .context("failed to create server Opus mono decoder")?;

        Ok(Self {
            ringbuf: Arc::clone(shared_mic_ringbuf()),
            decoder: Mutex::new(decoder),
        })
    }

    pub fn push_audio(&self, _pts_ns: u64, data: &[u8]) -> Result<()> {
        let mut pcm = [0i16; FRAME_SAMPLES * 2];
        let decoded_samples = {
            let mut dec = self
                .decoder
                .lock()
                .map_err(|_| anyhow::anyhow!("mic decoder lock poisoned"))?;
            dec.decode(data, &mut pcm, false)
                .context("Opus mic decode failed")?
        };

        let mut buf = self
            .ringbuf
            .lock()
            .map_err(|_| anyhow::anyhow!("mic ringbuf lock poisoned"))?;
        for &sample in &pcm[..decoded_samples] {
            let le = sample.to_le_bytes();
            // Duplicate mono mic sample to FL + FR for universal stereo/mono app compatibility.
            buf.push_back(le[0]);
            buf.push_back(le[1]);
            buf.push_back(le[0]);
            buf.push_back(le[1]);
        }
        while buf.len() > MAX_MIC_RINGBUF_BYTES {
            buf.pop_front();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::time::Duration;

    use super::*;

    /// Virtual-only WirePlumber 0.5 profile override: no hardware, D-Bus or saved state.
    const WIREPLUMBER_VIRTUAL_CONF: &str = r#"wireplumber.profiles = {
  main = {
    inherits = [ base, mixin.systemwide-session, mixin.stateless ]
    metadata.sm-settings = required
    metadata.sm-objects = required
    policy.standard = required
    hardware.audio = disabled
    hardware.bluetooth = disabled
    hardware.video-capture = disabled
    support.dbus = disabled
    support.system-dbus = disabled
    script.client.access-flatpak = disabled
    script.client.access-snap = disabled
  }
}
"#;

    /// A PipeWire of the test's own in `dir`, stopped on drop.
    struct PrivatePipeWire(Vec<Child>);

    impl PrivatePipeWire {
        /// Start one, make Shakkei's devices in it and then start its session manager, so they
        /// are the default ones.
        fn start(dir: &Path) -> Self {
            let wp_config = dir.join("wp-config");
            let wp_conf_d = wp_config.join("wireplumber/wireplumber.conf.d");
            crate::session::create_private_dir(&wp_conf_d).unwrap();
            std::fs::write(
                wp_conf_d.join("99-shakkei-virtual.conf"),
                WIREPLUMBER_VIRTUAL_CONF,
            )
            .unwrap();
            let spawn = |bin: &str| {
                Command::new(bin)
                    .env("XDG_RUNTIME_DIR", dir)
                    .env("PIPEWIRE_RUNTIME_DIR", dir)
                    .env("XDG_CONFIG_HOME", &wp_config)
                    .env("XDG_STATE_HOME", dir.join("wp-state"))
                    .env_remove("WIREPLUMBER_CONFIG_DIR")
                    .env_remove("WIREPLUMBER_DATA_DIR")
                    .env_remove("DBUS_SESSION_BUS_ADDRESS")
                    .env_remove("DISPLAY")
                    .env_remove("XAUTHORITY")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .unwrap()
            };
            std::env::set_var("PIPEWIRE_RUNTIME_DIR", dir);
            let mut this = Self(vec![spawn("pipewire")]);
            let deadline = Instant::now() + Duration::from_secs(3);
            while !dir.join("pipewire-0").exists() {
                assert!(Instant::now() < deadline, "pipewire did not start");
                std::thread::sleep(Duration::from_millis(25));
            }
            ensure_virtual_audio_devices().unwrap();
            this.0.push(spawn("wireplumber"));
            this
        }
    }

    impl Drop for PrivatePipeWire {
        fn drop(&mut self) {
            for child in &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    #[test]
    fn only_links_from_the_microphone_open_it() {
        let mut mic = MicUse::default();
        let link = |id, from| {
            move |mic: &mut MicUse| {
                mic.links.insert(id, from);
            }
        };
        let unlink = |id| {
            move |mic: &mut MicUse| {
                mic.links.remove(&id);
            }
        };
        assert_eq!(mic.update(|mic| mic.mic_node = Some(7)), None);
        // What a speaker plays is recorded.
        assert_eq!(mic.update(link(20, 5)), None);
        assert_eq!(mic.update(link(21, 7)), Some(true));
        assert_eq!(mic.update(link(22, 7)), None);
        assert_eq!(mic.update(unlink(21)), None);
        assert_eq!(mic.update(unlink(22)), Some(false));
        assert_eq!(mic.update(unlink(20)), None);
    }

    #[test]
    fn per_app_playback_is_captured() {
        let dir = std::env::temp_dir().join(format!("shakkei-audio-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::session::create_private_dir(&dir).unwrap();
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        let pipewire = PrivatePipeWire::start(&dir);

        let mut bridge = start_per_app_playback_capture().expect("start_per_app_playback_capture");

        // Spawn a test application playback stream
        // that outputs a 440 Hz stereo sine wave.
        let (app_quit_tx, app_quit_rx) = pw::channel::channel::<()>();
        let app_thread = std::thread::spawn(move || {
            pw::init();
            let mainloop = pw::main_loop::MainLoopRc::new(None).unwrap();
            let ml_q = mainloop.clone();
            let _q = app_quit_rx.attach(mainloop.loop_(), move |_| {
                ml_q.quit();
            });
            let context = pw::context::ContextRc::new(&mainloop, None).unwrap();
            let core = context.connect_rc(None).unwrap();
            let stream = pw::stream::StreamBox::new(
                &core,
                "test-tone-app",
                properties! {
                    *pw::keys::MEDIA_TYPE => "Audio",
                    *pw::keys::MEDIA_CATEGORY => "Playback",
                    *pw::keys::MEDIA_ROLE => "Music",
                    *pw::keys::APP_NAME => "TestSynth",
                    *pw::keys::MEDIA_NAME => "Sine440",
                    *pw::keys::AUDIO_CHANNELS => "2",
                    "audio.position" => "FL,FR",
                },
            )
            .unwrap();
            let mut phase: f32 = 0.0;
            let _listener = stream
                .add_local_listener()
                .process(move |stream, _: &mut ()| {
                    let Some(mut buffer) = stream.dequeue_buffer() else {
                        return;
                    };
                    let datas = buffer.datas_mut();
                    if datas.is_empty() {
                        return;
                    }
                    let stride = 4usize; // 2ch * i16
                    let data = &mut datas[0];
                    let written = if let Some(slice) = data.data() {
                        let frames = (FRAME_SAMPLES).min(slice.len() / stride);
                        for f in 0..frames {
                            let sample = ((phase * std::f32::consts::TAU).sin() * 12000.0) as i16;
                            phase = (phase + 440.0 / SAMPLE_RATE as f32).fract();
                            let le = sample.to_le_bytes();
                            let off = f * stride;
                            slice[off] = le[0];
                            slice[off + 1] = le[1];
                            slice[off + 2] = le[0];
                            slice[off + 3] = le[1];
                        }
                        frames * stride
                    } else {
                        0
                    };
                    let chunk = data.chunk_mut();
                    *chunk.offset_mut() = 0;
                    *chunk.stride_mut() = stride as i32;
                    *chunk.size_mut() = written as u32;
                })
                .register()
                .unwrap();
            let pod_bytes = build_pcm_format_pod(2).unwrap();
            let mut params = [Pod::from_bytes(&pod_bytes).unwrap()];
            stream
                .connect(
                    spa::utils::Direction::Output,
                    None,
                    pw::stream::StreamFlags::AUTOCONNECT
                        | pw::stream::StreamFlags::MAP_BUFFERS
                        | pw::stream::StreamFlags::RT_PROCESS,
                    &mut params,
                )
                .unwrap();
            mainloop.run();
        });

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut ev = tokio::time::timeout(Duration::from_secs(3), bridge.streams.recv())
                .await
                .expect("timed out waiting for PlaybackStreamEvent")
                .expect("streams channel closed");
            assert_eq!(ev.app_name, "TestSynth");

            let pkt = tokio::time::timeout(Duration::from_secs(3), ev.packets.recv())
                .await
                .expect("timed out waiting for EncodedAudioPacket from app stream")
                .expect("packets channel closed");
            assert!(!pkt.data.is_empty());
        });

        let _ = app_quit_tx.send(());
        let _ = app_thread.join();

        // Now test that an application started BEFORE `start_per_app_playback_capture()`
        // (or still running across a client disconnect/reconnect) is also captured.
        drop(bridge);

        let (app2_quit_tx, app2_quit_rx) = pw::channel::channel::<()>();
        let app2_thread = std::thread::spawn(move || {
            pw::init();
            let mainloop = pw::main_loop::MainLoopRc::new(None).unwrap();
            let ml_q = mainloop.clone();
            let _q = app2_quit_rx.attach(mainloop.loop_(), move |_| {
                ml_q.quit();
            });
            let context = pw::context::ContextRc::new(&mainloop, None).unwrap();
            let core = context.connect_rc(None).unwrap();
            let stream = pw::stream::StreamBox::new(
                &core,
                "preexisting-tone-app",
                properties! {
                    *pw::keys::MEDIA_TYPE => "Audio",
                    *pw::keys::MEDIA_CATEGORY => "Playback",
                    *pw::keys::MEDIA_ROLE => "Music",
                    *pw::keys::APP_NAME => "PreExistingSynth",
                    *pw::keys::MEDIA_NAME => "Sine880",
                    *pw::keys::AUDIO_CHANNELS => "2",
                    "audio.position" => "FL,FR",
                },
            )
            .unwrap();
            let mut phase: f32 = 0.0;
            let _listener = stream
                .add_local_listener()
                .process(move |stream, _: &mut ()| {
                    let Some(mut buffer) = stream.dequeue_buffer() else {
                        return;
                    };
                    let datas = buffer.datas_mut();
                    if datas.is_empty() {
                        return;
                    }
                    let stride = 4usize;
                    let data = &mut datas[0];
                    let written = if let Some(slice) = data.data() {
                        let frames = (FRAME_SAMPLES).min(slice.len() / stride);
                        for f in 0..frames {
                            let sample = ((phase * std::f32::consts::TAU).sin() * 12000.0) as i16;
                            phase = (phase + 880.0 / SAMPLE_RATE as f32).fract();
                            let le = sample.to_le_bytes();
                            let off = f * stride;
                            slice[off] = le[0];
                            slice[off + 1] = le[1];
                            slice[off + 2] = le[0];
                            slice[off + 3] = le[1];
                        }
                        frames * stride
                    } else {
                        0
                    };
                    let chunk = data.chunk_mut();
                    *chunk.offset_mut() = 0;
                    *chunk.stride_mut() = stride as i32;
                    *chunk.size_mut() = written as u32;
                })
                .register()
                .unwrap();
            let pod_bytes = build_pcm_format_pod(2).unwrap();
            let mut params = [Pod::from_bytes(&pod_bytes).unwrap()];
            stream
                .connect(
                    spa::utils::Direction::Output,
                    None,
                    pw::stream::StreamFlags::AUTOCONNECT
                        | pw::stream::StreamFlags::MAP_BUFFERS
                        | pw::stream::StreamFlags::RT_PROCESS,
                    &mut params,
                )
                .unwrap();
            mainloop.run();
        });

        std::thread::sleep(Duration::from_millis(150));

        let mut bridge2 =
            start_per_app_playback_capture().expect("reconnect start_per_app_playback_capture");
        rt.block_on(async {
            let mut ev = tokio::time::timeout(Duration::from_secs(3), bridge2.streams.recv())
                .await
                .expect("timed out waiting for PlaybackStreamEvent on reconnect")
                .expect("streams channel closed");
            assert_eq!(ev.app_name, "PreExistingSynth");

            let pkt = tokio::time::timeout(Duration::from_secs(3), ev.packets.recv())
                .await
                .expect("timed out waiting for EncodedAudioPacket from pre-existing app")
                .expect("packets channel closed");
            assert!(!pkt.data.is_empty());
        });

        let _ = app2_quit_tx.send(());
        let _ = app2_thread.join();
        drop(bridge2);
        remove_virtual_audio_devices();
        drop(pipewire);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
