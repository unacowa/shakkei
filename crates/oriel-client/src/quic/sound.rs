//! Sound between the connection and [`crate::audio`].

use std::sync::Arc;

use oriel_proto::{
    read_audio_packet, write_audio_packet, write_stream_header, AudioPacketHeader, StreamHeader,
};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::audio::{
    start_mic_capture, subscribe_mic_config, AudioPlaybackSink, EncodedMicPacket, MicCaptureHandle,
    MicConfig,
};

pub(super) type AudioSinkMap =
    Arc<std::sync::Mutex<std::collections::HashMap<u32, Arc<AudioPlaybackSink>>>>;

/// Receive unreliable QUIC audio playback datagrams and dispatch each to its per-app sink
/// without head-of-line blocking behind retransmitted video packets.
pub(super) fn spawn_audio_datagram_reader(
    conn: quinn::Connection,
    sinks: AudioSinkMap,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        while let Ok(bytes) = conn.read_datagram().await {
            let Some(dgram) = oriel_proto::decode_audio_datagram(&bytes) else {
                continue;
            };
            let sink = sinks.lock().unwrap().get(&dgram.stream_id).cloned();
            if let Some(sink) = sink {
                if let Err(err) =
                    sink.push_audio_datagram(dgram.seq, dgram.cur, dgram.prev, dgram.prev2)
                {
                    warn!(stream_id = dgram.stream_id, error = %err, "audio datagram playback error");
                }
            }
        }
    })
}

/// Play an audio stream until it ends.
pub(super) async fn play_stream(mut stream: quinn::RecvStream) {
    let sink = match AudioPlaybackSink::new() {
        Ok(sink) => sink,
        Err(err) => {
            warn!(error = %err, "client audio playback unavailable");
            return;
        }
    };
    while let Ok(Some((hdr, payload))) = read_audio_packet(&mut stream).await {
        if let Err(err) = sink.push_audio(hdr.pts_ns, &payload) {
            warn!(error = %err, "audio playback push error");
            break;
        }
    }
}

/// Play the audio stream of one app until it ends. Its datagrams find it in `audio_sinks`.
pub(super) async fn play_app_stream(
    mut stream: quinn::RecvStream,
    stream_id: u32,
    [app_name, media_name, icon_name, media_role]: [&str; 4],
    audio_sinks: &AudioSinkMap,
) {
    let sink = match AudioPlaybackSink::new_for_app(app_name, media_name, icon_name, media_role) {
        Ok(sink) => Arc::new(sink),
        Err(err) => {
            warn!(stream_id, %app_name, error = %err, "client per-app audio playback unavailable");
            return;
        }
    };
    info!(stream_id, %app_name, %media_name, "opened per-app host audio stream");
    audio_sinks
        .lock()
        .unwrap()
        .insert(stream_id, Arc::clone(&sink));
    while let Ok(Some((hdr, payload))) = read_audio_packet(&mut stream).await {
        if let Err(err) = sink.push_audio(hdr.pts_ns, &payload) {
            warn!(stream_id, error = %err, "audio playback push error");
            break;
        }
    }
    audio_sinks.lock().unwrap().remove(&stream_id);
}

/// The microphone, which is only captured while a remote app listens.
pub(super) struct Microphone {
    conn: quinn::Connection,
    enabled: bool,
    wanted: bool,
    config: watch::Receiver<MicConfig>,
    running: Option<(MicCaptureHandle, JoinHandle<()>)>,
}

impl Microphone {
    pub(super) fn new(conn: quinn::Connection, enabled: bool) -> Self {
        Self {
            conn,
            enabled,
            wanted: false,
            config: subscribe_mic_config(),
            running: None,
        }
    }

    /// Resolves when the user has chosen another microphone.
    pub(super) async fn config_changed(&mut self) {
        if self.config.changed().await.is_err() {
            std::future::pending().await
        }
    }

    /// Capture from the microphone chosen now.
    pub(super) fn restart(&mut self) {
        self.stop();
        self.set_wanted(self.wanted);
    }

    pub(super) fn set_wanted(&mut self, wanted: bool) {
        self.wanted = wanted;
        if !(self.enabled && wanted) {
            if self.stop() {
                info!("host microphone capture deactivated");
            }
            return;
        }
        if self.running.is_some() {
            return;
        }
        let target = self.config.borrow().target.clone();
        match start_mic_capture(target.as_deref()) {
            Ok((handle, packets)) => {
                let task = tokio::spawn(send_microphone(self.conn.clone(), packets));
                self.running = Some((handle, task));
                info!(?target, "host microphone capture activated");
            }
            Err(err) => warn!(error = %err, "client mic capture unavailable"),
        }
    }

    /// Whether it was running.
    fn stop(&mut self) -> bool {
        let running = self.running.take();
        if let Some((_, task)) = &running {
            task.abort();
        }
        running.is_some()
    }
}

impl Drop for Microphone {
    fn drop(&mut self) {
        self.stop();
    }
}

async fn send_microphone(
    conn: quinn::Connection,
    mut packets: mpsc::UnboundedReceiver<EncodedMicPacket>,
) {
    let mut stream = match conn.open_uni().await {
        Ok(stream) => stream,
        Err(err) => {
            warn!(error = %err, "failed to open AudioCapture uni stream");
            return;
        }
    };
    let _ = stream.set_priority(100);
    if let Err(err) = write_stream_header(&mut stream, &StreamHeader::AudioCapture).await {
        warn!(error = %err, "failed to write AudioCapture stream header");
        return;
    }
    while let Some(pkt) = packets.recv().await {
        let hdr = AudioPacketHeader {
            pts_ns: pkt.pts_ns,
            payload_len: pkt.data.len() as u32,
        };
        if let Err(err) = write_audio_packet(&mut stream, &hdr, &pkt.data).await {
            warn!(error = %err, "AudioCapture stream write error");
            break;
        }
    }
    let _ = stream.finish();
}
