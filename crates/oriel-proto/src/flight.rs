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
    Some(trace)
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
