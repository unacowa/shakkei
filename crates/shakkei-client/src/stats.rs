//! Streaming statistics of each window, with the lines Moonlight's overlay shows.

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

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use shakkei_proto::{VideoFrameHeader, WindowId};

/// How often the numbers change. Each covers the time since the last change.
pub const INTERVAL: Duration = Duration::from_secs(1);

static VISIBLE: AtomicBool = AtomicBool::new(false);
static WINDOWS: Mutex<Option<HashMap<WindowId, WindowStats>>> = Mutex::new(None);

/// Whether the overlay is on. Nothing is collected while it is not.
pub fn visible() -> bool {
    VISIBLE.load(Ordering::Relaxed)
}

pub fn set_visible(visible: bool) {
    *lock() = None;
    VISIBLE.store(visible, Ordering::Relaxed);
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Mean {
    sum: f64,
    count: u32,
}

impl Mean {
    fn add(&mut self, value: f64) {
        self.sum += value;
        self.count += 1;
    }

    fn get(self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / f64::from(self.count))
    }
}

/// A decoded frame that is not on its way to the compositor yet.
struct Waiting {
    since: Instant,
    follow_up: bool,
}

#[derive(Default)]
struct WindowStats {
    since: Option<Instant>,
    size: (u32, u32),
    received: u32,
    decoded: u32,
    presented: u32,
    dropped: u32,
    /// Frames by how they were coded.
    codecs: Vec<(&'static str, u32)>,
    /// Milliseconds.
    host: Vec<f64>,
    rtt: Vec<f64>,
    decode: Mean,
    queue: Mean,
    render: Mean,
    /// Packets the server sent and lost, since the connection started.
    packets: (u64, u64),
    packets_before: Option<(u64, u64)>,
    waiting: VecDeque<Waiting>,
    /// The lines of the last [`take_lines`].
    shown: Vec<String>,
}

fn lock() -> MutexGuard<'static, Option<HashMap<WindowId, WindowStats>>> {
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner())
}

fn with(window_id: WindowId, f: impl FnOnce(&mut WindowStats)) {
    if visible() {
        f(lock().get_or_insert_default().entry(window_id).or_default());
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// A frame arrived, coded as `codec`.
pub fn received(window_id: WindowId, hdr: &VideoFrameHeader, codec: &'static str, rtt: Duration) {
    with(window_id, |w| {
        w.size = (hdr.width, hdr.height);
        w.packets = (hdr.stats.sent_packets, hdr.stats.lost_packets);
        w.packets_before.get_or_insert(w.packets);
        w.rtt.push(ms(rtt));
        // Packets that only improve the last frame are not frames.
        if hdr.stats.follow_up {
            return;
        }
        w.received += 1;
        w.host.push(f64::from(hdr.stats.host_us) / 1e3);
        match w.codecs.iter_mut().find(|(name, _)| *name == codec) {
            Some((_, count)) => *count += 1,
            None => w.codecs.push((codec, 1)),
        }
    });
}

/// The frame received last was decoded.
pub fn decoded(window_id: WindowId, follow_up: bool, took: Duration) {
    with(window_id, |w| {
        if !follow_up {
            w.decoded += 1;
            w.decode.add(ms(took));
        }
        w.waiting.push_back(Waiting {
            since: Instant::now(),
            follow_up,
        });
    });
}

/// The oldest frame that waited was replaced by a newer one.
pub fn dropped(window_id: WindowId) {
    with(window_id, |w| {
        if w.waiting.pop_front().is_some_and(|f| !f.follow_up) {
            w.dropped += 1;
        }
    });
}

/// The oldest waiting frame is being handed to the compositor. Returns whether to report when
/// it is on the screen.
pub fn drawing(window_id: WindowId) -> bool {
    let mut report = false;
    with(window_id, |w| {
        if let Some(frame) = w.waiting.pop_front() {
            if !frame.follow_up {
                w.queue.add(ms(frame.since.elapsed()));
                report = true;
            }
        }
    });
    report
}

/// A frame reached the screen `took` after [`drawing`], or never did.
pub fn presented(window_id: WindowId, took: Option<Duration>) {
    with(window_id, |w| match took {
        Some(took) => {
            w.presented += 1;
            w.render.add(ms(took));
        }
        None => w.dropped += 1,
    });
}

pub fn closed(window_id: WindowId) {
    if let Some(windows) = lock().as_mut() {
        windows.remove(&window_id);
    }
}

/// The lines to show for `window_id`, covering the time since the last call.
pub fn take_lines(window_id: WindowId) -> Vec<String> {
    let mut lines = Vec::new();
    with(window_id, |w| {
        let now = Instant::now();
        let elapsed = w.since.replace(now).map_or(INTERVAL, |t| now - t);
        lines = w.lines(elapsed);
        // Without a new frame, an average stays as it was.
        for (line, before) in lines.iter_mut().zip(&w.shown) {
            if line.ends_with(": -") {
                line.clone_from(before);
            }
        }
        tracing::debug!(window_id, ?lines, "streaming statistics");
        *w = WindowStats {
            since: w.since,
            size: w.size,
            packets: w.packets,
            packets_before: w.packets_before.map(|_| w.packets),
            waiting: std::mem::take(&mut w.waiting),
            shown: lines.clone(),
            ..WindowStats::default()
        };
    });
    lines
}

impl WindowStats {
    fn lines(&self, elapsed: Duration) -> Vec<String> {
        let fps = |frames: u32| f64::from(frames) / elapsed.as_secs_f64();
        let mean = |values: &[f64]| {
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        };
        let ms = |value: Option<f64>| value.map_or("-".into(), |v| format!("{v:.2} ms"));
        let share = |part: f64, all: f64| 100.0 * part / all.max(1.0);
        let codecs = match self.codecs.as_slice() {
            [] => "-".to_string(),
            [(name, _)] => (*name).to_string(),
            several => {
                let list = several.iter().map(|&(name, count)| {
                    let percent = share(f64::from(count), f64::from(self.received));
                    format!("{name} {percent:.0}%")
                });
                list.collect::<Vec<_>>().join(", ")
            }
        };
        let host = mean(&self.host).map_or("-".into(), |average| {
            let min = self.host.iter().copied().fold(f64::INFINITY, f64::min);
            let max = self.host.iter().copied().fold(0.0, f64::max);
            format!("{min:.1}/{max:.1}/{average:.1} ms")
        });
        let rtt = mean(&self.rtt).map_or("-".into(), |average| {
            let off: Vec<f64> = self.rtt.iter().map(|r| (r - average).abs()).collect();
            let variance = mean(&off).unwrap_or(0.0);
            format!("{average:.0} ms (variance: {variance:.0} ms)")
        });
        let before = self.packets_before.unwrap_or(self.packets);
        let sent = self.packets.0.saturating_sub(before.0) as f64;
        let lost = self.packets.1.saturating_sub(before.1) as f64;
        vec![
            format!(
                "Video stream: {}x{} {:.2} FPS (Codec: {codecs})",
                self.size.0,
                self.size.1,
                fps(self.received)
            ),
            format!(
                "Incoming frame rate from network: {:.2} FPS",
                fps(self.received)
            ),
            format!("Decoding frame rate: {:.2} FPS", fps(self.decoded)),
            format!("Rendering frame rate: {:.2} FPS", fps(self.presented)),
            format!("Host processing latency min/max/average: {host}"),
            // Lost packets are sent again, so the network drops no whole frame.
            format!(
                "Packets lost by your network connection: {:.2}%",
                share(lost, sent)
            ),
            format!(
                "Frames dropped due to network jitter: {:.2}%",
                share(f64::from(self.dropped), f64::from(self.received))
            ),
            format!("Average network latency: {rtt}"),
            format!("Average decoding time: {}", ms(self.decode.get())),
            format!("Average frame queue delay: {}", ms(self.queue.get())),
            format!(
                "Average rendering time (including monitor V-sync latency): {}",
                ms(self.render.get())
            ),
        ]
    }
}

/// `lines` as premultiplied BGRA with its size, for a display of the given scale.
#[cfg(feature = "gtk4")]
pub fn draw(lines: &[String], scale: f64) -> Option<(u32, u32, Vec<u8>)> {
    use gtk4::cairo;
    let (font, line, pad) = (13.0 * scale, 18.0 * scale, 8.0 * scale);
    let set_font = |cr: &cairo::Context| {
        cr.select_font_face(
            "monospace",
            cairo::FontSlant::Normal,
            cairo::FontWeight::Bold,
        );
        cr.set_font_size(font);
    };
    let probe = cairo::ImageSurface::create(cairo::Format::ARgb32, 1, 1).ok()?;
    let cr = cairo::Context::new(&probe).ok()?;
    set_font(&cr);
    let widths = lines
        .iter()
        .map(|l| cr.text_extents(l).map(|e| e.x_advance()));
    let text_width = widths.collect::<Result<Vec<_>, _>>().ok()?;
    let text_width = text_width.into_iter().fold(0.0, f64::max);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "saturates, and cairo refuses such a size"
    )]
    let pixels = |length: f64| length.ceil() as i32;
    let width = pixels(text_width + 2.0 * pad);
    let height = pixels(line * lines.len() as f64 + 2.0 * pad);

    let mut image = cairo::ImageSurface::create(cairo::Format::ARgb32, width, height).ok()?;
    let cr = cairo::Context::new(&image).ok()?;
    set_font(&cr);
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.65);
    cr.paint().ok()?;
    cr.set_source_rgb(0.82, 0.82, 0.0);
    for (i, text) in lines.iter().enumerate() {
        cr.move_to(pad, pad + line * i as f64 + font);
        cr.show_text(text).ok()?;
    }
    drop(cr);
    let (width, height) = (u32::try_from(width).ok()?, u32::try_from(height).ok()?);
    let row = width as usize * 4;
    let stride = usize::try_from(image.stride()).ok()?;
    let data = image.data().ok()?;
    let pixels = data.chunks(stride).flat_map(|r| &r[..row]).copied();
    Some((width, height, pixels.collect()))
}

#[cfg(not(feature = "gtk4"))]
pub fn draw(_lines: &[String], _scale: f64) -> Option<(u32, u32, Vec<u8>)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_cover_the_frames_since_the_last_ones() {
        let w = WindowStats {
            size: (3840, 2160),
            received: 120,
            decoded: 118,
            presented: 116,
            dropped: 3,
            codecs: vec![("SmartTile", 90), ("H.264 half", 30)],
            host: vec![8.0, 20.0, 11.0],
            rtt: vec![4.0, 6.0],
            decode: Mean {
                sum: 590.0,
                count: 118,
            },
            packets: (3000, 13),
            packets_before: Some((1000, 3)),
            ..WindowStats::default()
        };
        let lines = w.lines(Duration::from_secs(2));
        assert_eq!(
            lines,
            [
                "Video stream: 3840x2160 60.00 FPS (Codec: SmartTile 75%, H.264 half 25%)",
                "Incoming frame rate from network: 60.00 FPS",
                "Decoding frame rate: 59.00 FPS",
                "Rendering frame rate: 58.00 FPS",
                "Host processing latency min/max/average: 8.0/20.0/13.0 ms",
                "Packets lost by your network connection: 0.50%",
                "Frames dropped due to network jitter: 2.50%",
                "Average network latency: 5 ms (variance: 1 ms)",
                "Average decoding time: 5.00 ms",
                "Average frame queue delay: -",
                "Average rendering time (including monitor V-sync latency): -",
            ]
        );
    }

    #[cfg(feature = "gtk4")]
    #[test]
    fn draws_text_on_a_dark_ground() {
        let lines = vec!["Decoding frame rate: 59.00 FPS".to_string(); 3];
        let (w, h, bgra) = draw(&lines, 1.75).unwrap();
        assert_eq!(bgra.len(), (w * h * 4) as usize);
        assert!(w > 200 && h > 90);
        let bright = bgra
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[1] > 150)
            .count();
        assert!(bright > 200, "no text");
        assert_eq!(bgra[..4], [0, 0, 0, 166]);
    }
}
