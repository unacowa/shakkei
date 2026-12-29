//! Sound between the connection and [`crate::audio`].

use std::sync::Arc;

use oriel_proto::read_audio_packet;
use tracing::{info, warn};

use crate::audio::AudioPlaybackSink;

pub(super) type AudioSinkMap =
    Arc<std::sync::Mutex<std::collections::HashMap<u32, Arc<AudioPlaybackSink>>>>;

/// Receive unreliable QUIC audio playback datagrams and dispatch each to its per-app sink
/// without head-of-line blocking behind retransmitted video packets.
pub(super) fn spawn_audio_datagram_reader(
    conn: quinn::Connection,
    sinks: AudioSinkMap,
) -> tokio::task::JoinHandle<()> {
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
