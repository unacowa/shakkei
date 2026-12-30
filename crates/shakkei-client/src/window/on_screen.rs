//! Compares what the host compositor shows with the decoded frames, and times the way there.
//! Needs KWin with `KWIN_SCREENSHOT_NO_PERMISSION_CHECKS=1`, so run by hand, in one of its own.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

use shakkei_codec::smart_tile::{Moved, SmartTileEncoder};
use shakkei_proto::{FrameRect, VideoCodec, WindowId};
use tokio::sync::mpsc;

use crate::link::{tinted, POOR};
use crate::media::WindowVideoDecoder;
use crate::stats;
use crate::video::{DamageRect, Frame, FrameShape};
use shakkei_proto::config::RenderScaleCap;

use super::{create_ui_channel, run_event_loop, ClientUiEvent, UiSender};

type Pixels = Arc<Vec<u8>>;

fn env<T: std::str::FromStr>(name: &str, default: T) -> T {
    let set = std::env::var(name).ok();
    set.and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Black and white squares that name a surface and a frame.
const SQUARE: usize = 16;
const BITS: usize = 24;
const MAGIC: usize = 0b1011_0010;

fn mark(px: &mut [u8], width: usize, id: usize) {
    let code = MAGIC << 16 | id;
    for y in 0..SQUARE {
        for x in 0..SQUARE * BITS {
            let on = code >> (BITS - 1 - x / SQUARE) & 1 == 1;
            let at = (y * width + x) * 4;
            px[at..at + 4].copy_from_slice(&[[0, 0, 0, 255], [255; 4]][usize::from(on)]);
        }
    }
}

fn read_mark(px: &[u8], width: usize, x: usize, y: usize) -> Option<usize> {
    let bit = |i| {
        px.get(((y + 8) * width + x + i * SQUARE + 8) * 4)
            .map(|&v| usize::from(v > 127))
    };
    let code = (0..BITS).try_fold(0, |code, i| Some(code << 1 | bit(i)?))?;
    (code >> 16 == MAGIC).then_some(code & 0xffff)
}

/// A page of text-like strokes, `top` lines down, beside a bar that stays.
fn page(width: usize, height: usize, top: usize) -> Vec<u8> {
    let mut px = vec![255u8; width * height * 4];
    for (y, row) in px.chunks_mut(width * 4).enumerate() {
        let y = if y < 64 { y } else { y + top };
        for (x, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let y = if x < 128 { y - top.min(y) } else { y };
            let n =
                (y / 20 * 40_503 + x / 2 * 9_176 + y % 20 / 2 * 30_011).wrapping_mul(2_654_435_761);
            if y % 20 > 5 && (n >> 20) % 7 < 2 {
                *p = [40, 50, (n >> 24) as u8 & 63, 255];
            }
        }
    }
    px
}

fn frame((width, height): (usize, usize), bgra: Pixels, damage: Vec<DamageRect>) -> Frame {
    let (width, height) = (width as u32, height as u32);
    Frame {
        bgra,
        damage,
        ..Frame::blank_shape(width, height)
    }
}

impl Frame {
    fn blank_shape(width: u32, height: u32) -> Self {
        let full = FrameRect::full(width, height);
        Self {
            width,
            height,
            shape: FrameShape {
                logical_width: width,
                logical_height: height,
                geometry: full,
                input_bounds: full,
                opaque: FrameRect::NONE,
            },
            bgra: Arc::default(),
            damage: Vec::new(),
            moved: None,
        }
    }
}

/// Encodes and decodes the pictures of one surface as they would be on the way here.
struct Stream {
    encoder: SmartTileEncoder,
    decoder: WindowVideoDecoder,
    sent: HashMap<usize, (usize, Pixels)>,
    surface: usize,
    count: usize,
    /// Frames of which something moved.
    moved: usize,
}

impl Stream {
    fn new(surface: usize) -> Self {
        Self {
            encoder: SmartTileEncoder::new(),
            decoder: WindowVideoDecoder::new(VideoCodec::SmartTile),
            sent: HashMap::new(),
            surface,
            count: 0,
            moved: 0,
        }
    }

    fn next(&mut self, size @ (w, h): (usize, usize), mut picture: Vec<u8>, quality: u8) -> Frame {
        self.count += 1;
        let id = self.surface << 12 | self.count & 0xfff;
        mark(&mut picture, w, id);
        let packet = self.encoder.encode(w as u32, h as u32, &picture, quality);
        let decoded = self
            .decoder
            .decode(w as u32, h as u32, packet.is_keyframe, &packet.payload)
            .unwrap();
        self.sent.insert(id, (w, Arc::clone(&decoded.bgra)));
        self.sent.retain(|&i, _| (id - i) & 0xfff < 40);
        self.moved += usize::from(decoded.moved.is_some());
        Frame {
            moved: decoded.moved,
            ..frame(size, decoded.bgra, decoded.damage)
        }
    }
}

struct Screen {
    bus: zbus::blocking::Connection,
}

impl Screen {
    fn new() -> Self {
        let address = std::env::var("DBUS_SESSION_BUS_ADDRESS").unwrap();
        assert!(
            !address.contains("/run/user/"),
            "not the user's own session"
        );
        let bus = zbus::blocking::Connection::session().unwrap();
        Self { bus }
    }

    /// The pixels and their width.
    fn shot(&self) -> (Vec<u8>, usize) {
        let (mut rx, tx) = std::io::pipe().unwrap();
        let reader = std::thread::spawn(move || {
            let mut px = Vec::new();
            rx.read_to_end(&mut px).map(|_| px)
        });
        // KWin leaves out the windows of who asks.
        let options = HashMap::from([("hide-caller-windows", zbus::zvariant::Value::from(false))]);
        let reply = self
            .bus
            .call_method(
                Some("org.kde.KWin"),
                "/org/kde/KWin/ScreenShot2",
                Some("org.kde.KWin.ScreenShot2"),
                "CaptureWorkspace",
                &(options, zbus::zvariant::Fd::from(&tx)),
            )
            .unwrap();
        drop(tx);
        let info: HashMap<String, zbus::zvariant::OwnedValue> = reply.body().deserialize().unwrap();
        let stride = u32::try_from(&info["stride"]).unwrap() as usize;
        let mut px = reader.join().unwrap().unwrap();
        // `QImage::Format_RGBX8888` and the two after it.
        if (16..=18).contains(&u32::try_from(&info["format"]).unwrap()) {
            px.as_chunks_mut::<4>()
                .0
                .iter_mut()
                .for_each(|p| p.swap(0, 2));
        }
        (px, stride / 4)
    }
}

/// How many pixels in `area` (x, y, width, height, from the corner of `expected`) differ.
fn differing(
    (shot, shot_width): (&[u8], usize),
    at: (usize, usize),
    (expected, width): (&[u8], usize),
    except: Option<(usize, usize, usize, usize)>,
) -> usize {
    let mut wrong = 0;
    for (y, row) in expected.chunks(width * 4).enumerate() {
        let from = ((at.1 + y) * shot_width + at.0) * 4;
        let Some(seen) = shot.get(from..from + row.len()) else {
            break;
        };
        if seen == row {
            continue;
        }
        for x in 0..width {
            let covered = except.is_some_and(|(l, t, w, h)| {
                (l..l + w).contains(&(at.0 + x)) && (t..t + h).contains(&(at.1 + y))
            });
            // KWin's colour conversion rounds.
            let off = |i: usize| seen[x * 4 + i].abs_diff(row[x * 4 + i]) > 1;
            let differs = !covered && (0..3).any(off);
            if differs && wrong % 50_000 == 0 {
                let (seen, row) = (&seen[x * 4..x * 4 + 4], &row[x * 4..x * 4 + 4]);
                println!("at {x},{y}: {seen:?} instead of {row:?}");
            }
            wrong += usize::from(differs);
        }
    }
    wrong
}

fn window(window_id: WindowId, (width, height): (usize, usize), fullscreen: bool) -> ClientUiEvent {
    ClientUiEvent::WindowCreated {
        window_id,
        title: format!("window {window_id}"),
        app_id: "test".into(),
        width: width as u32,
        height: height as u32,
        maximized: false,
        fullscreen,
        server_side_decoration: false,
    }
}

fn start_ui() -> (UiSender, impl Sized) {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .try_init();
    shakkei_proto::config::load().install();
    let (ui_tx, ui_rx) = create_ui_channel();
    let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel();
    std::thread::spawn(move || run_event_loop(ui_rx, ctrl_tx, RenderScaleCap::default()).unwrap());
    (ui_tx, ctrl_rx)
}

/// `SIZE=3840x2160`: the size of KWin's screen.
fn size() -> (usize, usize) {
    let size: String = env("SIZE", "1920x1080".into());
    let (w, h) = size.split_once('x').unwrap();
    (w.parse().unwrap(), h.parse().unwrap())
}

#[test]
#[ignore = "needs a KWin of its own"]
fn kwin_shows_the_decoded_frames() {
    let (ui, _ctrl) = start_ui();
    let screen = Screen::new();
    let (w, h) = size();
    let mut streams = [Stream::new(1), Stream::new(2)];
    let popup = (w / 2, h * 3 / 4);
    let popup_at = (w / 4, h / 8);
    ui.send(window(1, (w, h), env("FULL", true))).unwrap();
    let rounds: usize = env("ROUNDS", 60);
    let (mut top, mut seen, mut wrong, mut popups, mut unknown) = (0, 0, 0, 0, 0);
    let mut distinct = std::collections::HashSet::new();
    for round in 0..rounds {
        if round == rounds / 3 {
            ui.send(ClientUiEvent::PopupCreated {
                window_id: 2,
                parent_id: 1,
                x: popup_at.0 as i32,
                y: popup_at.1 as i32,
                width: popup.0 as u32,
                height: popup.1 as u32,
            })
            .unwrap();
        }
        let has_popup = round >= rounds / 3 && round < rounds * 2 / 3;
        if round == rounds * 2 / 3 {
            ui.send(ClientUiEvent::WindowClosed { window_id: 2 })
                .unwrap();
            std::thread::sleep(Duration::from_millis(300));
        }
        // A burst, seen while it goes on.
        for step in 0..4 {
            top += [3, 17, 64, 200][round % 4];
            let mut picture = page(w, h, top);
            if round % 7 == 3 {
                // Typing.
                picture = page(w, h, top - [3, 17, 64, 200][round % 4] * (step + 1));
                top -= [3, 17, 64, 200][round % 4];
                let at = (h / 2 * w + 200 + step * 40) * 4;
                picture[at..at + 80].fill(9);
            }
            ui.push_frame(1, streams[0].next((w, h), picture, env("QUALITY", 95)));
            if has_popup {
                let picture = page(popup.0, popup.1, top / 2);
                ui.push_frame(2, streams[1].next(popup, picture, 95));
            }
        }
        let (shot, shot_width) = screen.shot();
        let mut check = |stream: &Stream, at: (usize, usize), except| {
            let id = read_mark(&shot, shot_width, at.0, at.1);
            let Some((id, (width, expected))) = id.and_then(|i| Some((i, stream.sent.get(&i)?)))
            else {
                unknown += 1;
                println!("round {round}: no frame at {at:?}");
                if let Ok(path) = std::env::var("DUMP") {
                    std::fs::write(path, &shot).unwrap();
                }
                return;
            };
            distinct.insert(id);
            seen += 1;
            let n = differing((&shot, shot_width), at, (expected, *width), except);
            if n > 0 {
                wrong += 1;
                println!("round {round}: {n} pixels of frame {id:#x} differ");
            }
        };
        // Only once it is there: it takes a moment to open, and to close.
        let open = has_popup && round > rounds / 3 + 2;
        if has_popup && !open {
            continue;
        }
        let covered = open.then_some((popup_at.0, popup_at.1, popup.0, popup.1));
        check(&streams[0], (0, 0), covered);
        if open {
            check(&streams[1], popup_at, None);
            popups += 1;
        }
    }

    // The look of a poor connection, and back.
    let picture = page(w, h, 7);
    let last = streams[0].next((w, h), picture, 95);
    let expected = Arc::clone(&last.bgra);
    ui.push_frame(1, last);
    for (poor, expected) in [(true, tinted(&expected, POOR)), (false, expected.to_vec())] {
        std::thread::sleep(Duration::from_millis(400));
        ui.send(ClientUiEvent::LinkPoor(poor)).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        let (shot, shot_width) = screen.shot();
        let n = differing((&shot, shot_width), (0, 0), (&expected, w), None);
        println!("poor {poor}: {n} pixels differ");
        wrong += usize::from(n > 0);
    }
    println!(
        "seen {seen} (popups {popups}), distinct {}, wrong {wrong}, unknown {unknown}, moved {}",
        distinct.len(),
        streams[0].moved
    );
    assert!(wrong == 0 && unknown == 0 && distinct.len() > rounds / 2);
}

#[test]
#[ignore = "needs a KWin of its own"]
fn kwin_shows_a_window_that_changes_its_size() {
    let (ui, _ctrl) = start_ui();
    let screen = Screen::new();
    let (w, h) = size();
    let mut stream = Stream::new(3);
    let start = (w / 2, h * 3 / 4);
    ui.send(window(3, start, false)).unwrap();
    let (mut seen, mut wrong, mut unknown) = (0, 0, 0);
    for round in 0..env("ROUNDS", 60) {
        // Sizes that stay for a while, and ones that do not.
        let grown = if round % 20 < 10 {
            round / 20 * 20
        } else {
            round
        };
        let size = (start.0 - grown * 7 % 200, start.1 - grown * 13 % 150);
        for step in 0..4 {
            let mut picture = page(size.0, size.1, (round * 4 + step) * 9);
            // A corner that shows what is below: nothing, which is black.
            for y in size.1 - 64..size.1 {
                picture[(y * size.0 + size.0 - 64) * 4..(y + 1) * size.0 * 4].fill(0);
            }
            ui.push_frame(3, stream.next(size, picture, 95));
            std::thread::sleep(Duration::from_millis(12));
        }
        let (shot, shot_width) = screen.shot();
        // The compositor places it: look for the first rows of a frame.
        let rows = shot.len() / shot_width / 4;
        let mut found = None;
        for at in (0..rows).flat_map(|y| (0..shot_width).map(move |x| (x, y))) {
            let id = read_mark(&shot, shot_width, at.0, at.1);
            if let Some((width, expected)) = id.and_then(|id| stream.sent.get(&id)) {
                let first = (&expected[..width * 4 * SQUARE], *width);
                if differing((&shot, shot_width), at, first, None) == 0 {
                    found = Some((at, width, expected));
                    break;
                }
            }
        }
        let Some((at, width, expected)) = found else {
            unknown += 1;
            if let Ok(path) = std::env::var("DUMP") {
                std::fs::write(path, &shot).unwrap();
            }
            continue;
        };
        let n = differing((&shot, shot_width), at, (expected, *width), None);
        seen += 1;
        if n > 0 {
            wrong += 1;
            println!("round {round}: {n} pixels differ");
        }
    }
    println!("seen {seen}, wrong {wrong}, unknown {unknown}");
    assert!(wrong == 0 && unknown * 5 < seen);
}

fn cpu_ms(pid: &str) -> f64 {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    let fields: Vec<&str> = stat
        .rsplit(')')
        .next()
        .unwrap()
        .split_whitespace()
        .collect();
    fields[11..13]
        .iter()
        .map(|f| f.parse::<f64>().unwrap() * 10.0)
        .sum()
}

fn memory_mb() -> (f64, f64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let rss = status.lines().find_map(|l| l.strip_prefix("VmRSS:"));
    let rss = rss.and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok());
    let mut gpu = HashMap::new();
    for fd in std::fs::read_dir("/proc/self/fdinfo").unwrap().flatten() {
        let info = std::fs::read_to_string(fd.path()).unwrap_or_default();
        let value = |name| {
            let line = info.lines().find_map(|l: &str| l.strip_prefix(name))?;
            line.split_whitespace().next().map(str::to_owned)
        };
        let Some(client) = value("drm-client-id:") else {
            continue;
        };
        let kb = |name| {
            value(name)
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0)
        };
        gpu.insert(client, kb("drm-total-vram:") + kb("drm-total-gtt:"));
    }
    (
        rss.unwrap_or(0.0) / 1024.0,
        gpu.values().sum::<f64>() / 1024.0,
    )
}

/// `KIND` is `full` (a video), `scroll` or `small` (typing). Several `WINDOWS` take turns.
/// The times of the frames are in the debug log.
#[test]
#[ignore = "needs a KWin of its own"]
fn time_to_the_screen() {
    let (ui, _ctrl) = start_ui();
    let (w, h) = size();
    let windows: WindowId = env("WINDOWS", 1);
    let kind: String = env("KIND", "full".into());
    let kwin: String = env("KWIN_PID", "self".into());
    // Made before, so that making them costs nothing here.
    let step = 40;
    let pages: Vec<Pixels> = (0..8)
        .map(|i| Arc::new(page(w, h, if kind == "small" { 0 } else { i * step })))
        .collect();
    stats::set_visible(true);
    for id in 1..=windows {
        ui.send(window(id, (w, h), windows == 1)).unwrap();
    }
    std::thread::sleep(Duration::from_millis(500));
    let fps: f64 = env("FPS", 57.0);
    let seconds: f64 = env("SECS", 6.0);
    let mut started = Instant::now();
    let mut cpu = (0.0, 0.0);
    let all = (fps * seconds) as usize;
    let warm = all / 6;
    let begin = Instant::now();
    for i in 0..all {
        if i == warm {
            cpu = (cpu_ms("self"), cpu_ms(&kwin));
            started = Instant::now();
            tracing::debug!("measuring");
        }
        let n = i % pages.len();
        let damage = match kind.as_str() {
            "small" => vec![(640, 512, 64, 64)],
            _ if n == 0 || kind == "full" => vec![(0, 0, w as i32, h as i32)],
            _ => (0..h / 64 + 1)
                .map(|ty| (0, ty as i32 * 64, w as i32, 64))
                .collect(),
        };
        for id in 1..=windows {
            stats::decoded(id, false, Duration::ZERO);
            let mut frame = frame((w, h), Arc::clone(&pages[n]), damage.clone());
            // All but the first row, a bar that stays, and what comes in at the bottom.
            frame.moved = (kind == "scroll" && n > 0).then(|| Moved {
                by: (0, -(step as i32)),
                tiles: (0..h.div_ceil(64) * w.div_ceil(64))
                    .map(|i| {
                        i % w.div_ceil(64) > 1
                            && i / w.div_ceil(64) > 0
                            && (i / w.div_ceil(64) + 1) * 64 + step <= h
                    })
                    .collect(),
            });
            ui.push_frame(id, frame);
        }
        let next = begin + Duration::from_secs_f64((i + 1) as f64 / fps);
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    let frames = (all - warm) as f64;
    let (rss, gpu) = memory_mb();
    println!(
        "RESULT frames {frames} seconds {:.2} client_cpu {:.2} kwin_cpu {:.2} rss {rss:.0} gpu {gpu:.0}",
        started.elapsed().as_secs_f64(),
        (cpu_ms("self") - cpu.0) / frames,
        (cpu_ms(&kwin) - cpu.1) / frames,
    );
}
