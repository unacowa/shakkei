//! The session's sound to the client, and the client's microphone to the session.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use shakkei_proto::{
    read_audio_packet, read_stream_header, write_audio_packet, write_stream_header,
    AudioPacketHeader, StreamHeader,
};
use tokio::sync::mpsc;
use tracing::warn;

use crate::audio::{start_per_app_playback_capture, AudioMicInjector};

/// Start the display client's audio bridge: each app's playback goes to the client on a
/// stream of its own, and microphone streams from the client are injected into the
/// session's virtual source. Returns when the session wants the microphone, and the guard
/// that keeps playback capture running.
pub(super) fn start_audio_bridge(
    conn: &quinn::Connection,
    active_audio_streams: Arc<AtomicUsize>,
) -> (
    Option<mpsc::UnboundedReceiver<bool>>,
    Option<crate::audio::PlaybackBridgeGuard>,
) {
    struct ActiveAudioGuard(Arc<AtomicUsize>);
    impl ActiveAudioGuard {
        fn new(count: Arc<AtomicUsize>) -> Self {
            count.fetch_add(1, Ordering::Relaxed);
            Self(count)
        }
    }
    impl Drop for ActiveAudioGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    let (mic_rx, guard) = match start_per_app_playback_capture() {
        Ok(bridge) => {
            let mut streams = bridge.streams;
            let playback_conn = conn.clone();
            tokio::spawn(async move {
                while let Some(mut app_stream) = streams.recv().await {
                    let conn = playback_conn.clone();
                    let active_count = Arc::clone(&active_audio_streams);
                    tokio::spawn(async move {
                        let _active_guard = ActiveAudioGuard::new(active_count);
                        let Ok(mut stream) = conn.open_uni().await else {
                            warn!(
                                stream_id = app_stream.stream_id,
                                app_name = %app_stream.app_name,
                                "failed to open AudioPlaybackApp uni stream"
                            );
                            return;
                        };
                        // Give audio playback strict QUIC scheduling priority over video bursts
                        // so large video frames never starve 20ms Opus audio packets.
                        let _ = stream.set_priority(100);
                        let header = StreamHeader::AudioPlaybackApp {
                            stream_id: app_stream.stream_id,
                            app_name: app_stream.app_name.clone(),
                            media_name: app_stream.media_name.clone(),
                            icon_name: app_stream.icon_name.clone(),
                            media_role: app_stream.media_role.clone(),
                        };
                        if let Err(err) = write_stream_header(&mut stream, &header).await {
                            warn!(error = %err, "failed to write AudioPlaybackApp stream header");
                            return;
                        }
                        let mut seq = 0u32;
                        let mut prev_opus: Option<(u64, Vec<u8>)> = None;
                        let mut prev2_opus: Option<(u64, Vec<u8>)> = None;
                        let mut last_dgram_fallback_log: Option<Instant> = None;
                        while let Some(pkt) = app_stream.packets.recv().await {
                            // Prefer unreliable QUIC datagrams with 2-packet redundancy (`prev` =
                            // seq - 1, `prev2` = seq - 2): Quinn schedules DATAGRAM frames strictly
                            // ahead of STREAM data and drops never head-of-line block subsequent
                            // 20ms Opus frames. Omit `prev`/`prev2` across silence gaps (> 45ms)
                            // so we never replay pre-silence audio.
                            let prev_entry = prev_opus.as_ref().filter(|(prev_pts, _)| {
                                pkt.pts_ns.saturating_sub(*prev_pts) <= 45_000_000
                            });
                            let prev_bytes = prev_entry.map(|(_, data)| data.as_slice());
                            let prev2_bytes = prev_entry
                                .and_then(|(prev_pts, _)| {
                                    prev2_opus.as_ref().filter(|(prev2_pts, _)| {
                                        prev_pts.saturating_sub(*prev2_pts) <= 45_000_000
                                    })
                                })
                                .map(|(_, data)| data.as_slice());
                            let max_dgram = conn.max_datagram_size();
                            let sent_as_dgram = max_dgram
                                .and_then(|max_bytes| {
                                    shakkei_proto::encode_audio_datagram(
                                        app_stream.stream_id,
                                        seq,
                                        pkt.pts_ns,
                                        &pkt.data,
                                        prev_bytes,
                                        prev2_bytes,
                                        max_bytes,
                                    )
                                })
                                .is_some_and(|dgram| conn.send_datagram(dgram.into()).is_ok());
                            seq = seq.wrapping_add(1);
                            prev2_opus = prev_opus.replace((pkt.pts_ns, pkt.data.clone()));
                            if !sent_as_dgram {
                                if last_dgram_fallback_log
                                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                                {
                                    last_dgram_fallback_log = Some(Instant::now());
                                    tracing::debug!(
                                        stream_id = app_stream.stream_id,
                                        opus_bytes = pkt.data.len(),
                                        ?max_dgram,
                                        "audio datagram fell back to reliable stream"
                                    );
                                }
                                let hdr = AudioPacketHeader {
                                    pts_ns: pkt.pts_ns,
                                    payload_len: pkt.data.len() as u32,
                                };
                                if let Err(err) =
                                    write_audio_packet(&mut stream, &hdr, &pkt.data).await
                                {
                                    warn!(error = %err, "AudioPlaybackApp stream write error");
                                    break;
                                }
                            }
                        }
                        let _ = stream.finish();
                    });
                }
            });
            (Some(bridge.mic_active), Some(bridge.guard))
        }
        Err(err) => {
            warn!(error = %err, "server audio capture unavailable");
            (None, None)
        }
    };

    let mic_conn = conn.clone();
    tokio::spawn(async move {
        while let Ok(mut recv_uni) = mic_conn.accept_uni().await {
            tokio::spawn(async move {
                match read_stream_header(&mut recv_uni).await {
                    Ok(StreamHeader::AudioCapture) => match AudioMicInjector::new() {
                        Ok(injector) => {
                            while let Ok(Some((hdr, payload))) =
                                read_audio_packet(&mut recv_uni).await
                            {
                                if let Err(err) = injector.push_audio(hdr.pts_ns, &payload) {
                                    warn!(error = %err, "server mic push error");
                                    break;
                                }
                            }
                        }
                        Err(err) => warn!(error = %err, "server mic injector unavailable"),
                    },
                    Ok(other) => warn!(?other, "unexpected uni stream from client"),
                    Err(err) => warn!(error = %err, "failed to read client uni stream header"),
                }
            });
        }
    });
    (mic_rx, guard)
}
