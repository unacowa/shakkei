//! A flight recorder for the stages of video frames: the last minutes stay in memory, as a
//! Perfetto trace (<https://perfetto.dev>) that `trace --save` writes out to look at in
//! `ui.perfetto.dev` or to query with `trace_processor`.
//!
//! Only numbers go in: a window is its id. No titles, text, pixels or addresses.

use std::ffi::CStr;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use perfetto_sdk::heap_buffer::HeapBuffer;
use perfetto_sdk::pb_msg::{PbMsg, PbMsgWriter};
use perfetto_sdk::producer::{Backends, Producer, ProducerInitArgsBuilder};
use perfetto_sdk::protos::config::data_source_config::DataSourceConfig;
use perfetto_sdk::protos::config::trace_config::{
    BufferConfigFillPolicy, TraceConfig, TraceConfigBufferConfig, TraceConfigDataSource,
    TraceConfigIncrementalStateConfig,
};
use perfetto_sdk::protos::config::track_event::track_event_config::TrackEventConfig;
use perfetto_sdk::tracing_session::TracingSession;
use perfetto_sdk::track_event::{
    EventContext, TrackEvent, TrackEventDebugArg, TrackEventFlow, TrackEventTimestamp,
    TrackEventTrack, TrackEventType,
};
use perfetto_sdk::{track_event, track_event_categories};

track_event_categories! {
    pub mod categories {
        ( "frame", "Stages of a video frame", [ ] ),
    }
}
use categories as perfetto_te_ns;

struct Recorder(TracingSession);

// SAFETY: the session is a handle whose calls Perfetto hands to its own thread; it is only
// used under the lock of `RECORDER`.
unsafe impl Send for Recorder {}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);
/// A moment both as Rust and as the kernel's monotonic clock tell it, in nanoseconds.
static ANCHOR: OnceLock<(Instant, u64)> = OnceLock::new();

/// The ring that the server and the client each keep: some minutes of frames.
pub const MEGABYTES: u32 = 16;

/// What was sent before this long ago can be read without what came before it.
const RESTATE_EVERY_MS: u32 = 5000;

fn config(kilobytes: u32) -> Option<Vec<u8>> {
    let writer = PbMsgWriter::new();
    let buffer = HeapBuffer::new(writer.stream_writer());
    let mut msg = PbMsg::new(&writer).ok()?;
    {
        let mut cfg = TraceConfig { msg: &mut msg };
        cfg.set_buffers(|b: &mut TraceConfigBufferConfig| {
            b.set_size_kb(kilobytes);
            b.set_fill_policy(BufferConfigFillPolicy::RingBuffer);
        });
        cfg.set_incremental_state_config(|i: &mut TraceConfigIncrementalStateConfig| {
            i.set_clear_period_ms(RESTATE_EVERY_MS);
        });
        cfg.set_data_sources(|d: &mut TraceConfigDataSource| {
            d.set_config(|c: &mut DataSourceConfig| {
                c.set_name("track_event");
                c.set_track_event_config(|t: &mut TrackEventConfig| {
                    t.set_enabled_categories("frame");
                });
            });
        });
    }
    msg.finalize();
    let mut bytes = vec![0u8; writer.stream_writer().get_written_size()];
    buffer.copy_into(&mut bytes);
    Some(bytes)
}

/// Start recording into a ring of `megabytes`. Once for the process; later calls do nothing.
pub fn start(megabytes: u32) {
    let mut recorder = RECORDER.lock().unwrap_or_else(PoisonError::into_inner);
    if recorder.is_some() {
        return;
    }
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a valid place for the result.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut now) };
    let nanos = (now.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(now.tv_nsec as u64);
    let _ = ANCHOR.set((Instant::now(), nanos));
    Producer::init(
        ProducerInitArgsBuilder::new()
            .backends(Backends::IN_PROCESS)
            .build(),
    );
    TrackEvent::init();
    if perfetto_te_ns::register().is_err() {
        return;
    }
    let (Some(config), Ok(mut session)) = (
        config(megabytes.saturating_mul(1024)),
        TracingSession::in_process(),
    ) else {
        return;
    };
    session.setup(&config);
    session.start_blocking();
    *recorder = Some(Recorder(session));
}

/// Take what was recorded out of the ring, as a Perfetto trace. `None` if nothing records.
pub fn take() -> Option<Vec<u8>> {
    let mut recorder = RECORDER.lock().unwrap_or_else(PoisonError::into_inner);
    let session = &mut recorder.as_mut()?.0;
    session.flush_blocking(Duration::from_secs(2));
    let trace = std::sync::Arc::new(Mutex::new(Vec::new()));
    let into = std::sync::Arc::clone(&trace);
    session.read_trace_blocking(move |data, _end| {
        into.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(data);
    });
    let trace = std::mem::take(&mut *trace.lock().unwrap_or_else(PoisonError::into_inner));
    without_command_lines(&trace)
}

/// One field of a protobuf message: its number, all its bytes, and what it holds if that is
/// bytes (a string or a message).
struct Field<'a> {
    number: u64,
    whole: &'a [u8],
    held: Option<&'a [u8]>,
}

/// The fields of a protobuf message, or `None` if it is not one.
fn fields(mut message: &[u8]) -> Option<Vec<Field<'_>>> {
    fn varint(bytes: &mut &[u8]) -> Option<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = bytes.split_first()?;
            *bytes = rest;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(value);
            }
        }
        None
    }
    let mut found = Vec::new();
    while !message.is_empty() {
        let start = message;
        let tag = varint(&mut message)?;
        let mut held = None;
        match tag & 7 {
            0 => {
                varint(&mut message)?;
            }
            1 => message = message.get(8..)?,
            2 => {
                let len = usize::try_from(varint(&mut message)?).ok()?;
                held = Some(message.get(..len)?);
                message = message.get(len..)?;
            }
            5 => message = message.get(4..)?,
            _ => return None,
        }
        found.push(Field {
            number: tag >> 3,
            whole: &start[..start.len() - message.len()],
            held,
        });
    }
    Some(found)
}

/// What becomes of a field.
enum Kept {
    AsIs,
    Not,
    As(Vec<u8>),
}

/// `message` with what `keep` makes of each field, or `None` where it cannot tell.
fn rebuilt(message: &[u8], mut keep: impl FnMut(&Field<'_>) -> Option<Kept>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(message.len());
    for field in fields(message)? {
        match keep(&field)? {
            Kept::AsIs => out.extend_from_slice(field.whole),
            Kept::Not => {}
            Kept::As(bytes) => {
                for mut value in [field.number << 3 | 2, bytes.len() as u64] {
                    while value >= 0x80 {
                        out.push(value as u8 | 0x80);
                        value >>= 7;
                    }
                    out.push(value as u8);
                }
                out.extend_from_slice(&bytes);
            }
        }
    }
    Some(out)
}

/// `message` with its fields `number` remade by `inner`.
fn with_inner(
    message: &[u8],
    number: u64,
    inner: impl Fn(&[u8]) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    rebuilt(message, |field| match field.held {
        Some(held) if field.number == number => Some(Kept::As(inner(held)?)),
        _ => Some(Kept::AsIs),
    })
}

/// The trace without what Perfetto says of the process on its own: the command line, which
/// can hold an address or a token, and the program's path. `None` if the trace cannot be read,
/// so that nothing unseen gets out.
fn without_command_lines(trace: &[u8]) -> Option<Vec<u8>> {
    const PACKET: u64 = 1;
    const TRACK_DESCRIPTOR: u64 = 60;
    const PROCESS: u64 = 3;
    const CMDLINE: u64 = 2;
    const PROCESS_NAME: u64 = 6;
    with_inner(trace, PACKET, |packet| {
        with_inner(packet, TRACK_DESCRIPTOR, |descriptor| {
            with_inner(descriptor, PROCESS, |process| {
                rebuilt(process, |field| {
                    Some(match field.number {
                        CMDLINE | PROCESS_NAME => Kept::Not,
                        _ => Kept::AsIs,
                    })
                })
            })
        })
    })
}

/// Whether anything is recorded: for work that only the record needs.
#[inline]
pub fn recording() -> bool {
    const FRAME: usize = perfetto_te_ns::category_index("frame");
    perfetto_te_ns::is_category_enabled(FRAME)
}

/// `at` on the clock of the record.
fn timestamp(at: Instant) -> TrackEventTimestamp {
    let (anchor, nanos) = ANCHOR.get().copied().unwrap_or((at, 0));
    let nanos = if at >= anchor {
        nanos.saturating_add(at.duration_since(anchor).as_nanos() as u64)
    } else {
        nanos.saturating_sub(anchor.duration_since(at).as_nanos() as u64)
    };
    TrackEventTimestamp::Monotonic(Duration::from_nanos(nanos))
}

/// A row of the record: `name` and a number, as "server window" 3.
#[derive(Debug, Clone, Copy)]
pub struct Lane {
    pub name: &'static str,
    pub id: u64,
}

/// One stage of a frame, from `from` to `to`, with numbers that describe it. Stages of the
/// same `frame` are joined by arrows. Costs a nanosecond while nothing records.
#[inline]
pub fn stage(
    lane: Lane,
    name: &'static CStr,
    frame: u64,
    from: Instant,
    to: Instant,
    numbers: &[(&'static str, u64)],
) {
    if !recording() {
        return;
    }
    let parent = TrackEventTrack::process_track_uuid();
    let flow = TrackEventFlow::process_scoped_flow(frame);
    track_event!(
        "frame",
        TrackEventType::SliceBegin(name.as_ptr()),
        |ctx: &mut EventContext| {
            ctx.set_timestamp(timestamp(from));
            ctx.set_named_track(lane.name, lane.id, parent);
            ctx.set_flow(&flow);
            for &(name, number) in numbers {
                ctx.add_debug_arg(name, TrackEventDebugArg::Uint64(number));
            }
        }
    );
    track_event!(
        "frame",
        TrackEventType::SliceEnd,
        |ctx: &mut EventContext| {
            ctx.set_timestamp(timestamp(to.max(from)));
            ctx.set_named_track(lane.name, lane.id, parent);
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_command_line_is_not_in_the_record() {
        // A packet with a timestamp and a track descriptor, whose process has a pid, two
        // arguments and a name; then a packet of another kind.
        let process = [
            &[0x08, 31][..],
            b"\x12\x05--uri",
            b"\x12\x06secret",
            b"\x32\x03bin",
        ]
        .concat();
        let descriptor = [&[0x08, 7, 0x1a, process.len() as u8][..], &process].concat();
        let packet = [
            &[0x40, 99, 0xe2, 0x03, descriptor.len() as u8][..],
            &descriptor,
        ]
        .concat();
        let other = [0x40, 100, 0x5a, 0x02, 0x08, 0x01];
        let trace = [
            &[0x0a, packet.len() as u8][..],
            &packet,
            &[0x0a, other.len() as u8],
            &other,
        ]
        .concat();
        let cleaned = without_command_lines(&trace).unwrap();
        let expected = [
            &[
                0x0a, 11, 0x40, 99, 0xe2, 0x03, 6, 0x08, 7, 0x1a, 2, 0x08, 31,
            ][..],
            &[0x0a, other.len() as u8],
            &other,
        ]
        .concat();
        assert_eq!(cleaned, expected);
        // What cannot be read is not passed on.
        assert!(without_command_lines(&trace[..trace.len() - 1]).is_none());
    }
}
