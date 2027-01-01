//! Lines that scrolled out of sight and come back.

#[cfg(feature = "gpu-encoder")]
use std::sync::Arc;
#[cfg(feature = "gpu-encoder")]
use std::time::Duration;

use crate::smart_tile::compression::decompress_lz4_bounded;
use crate::smart_tile::decode::SmartTileDecoder;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::encode::SmartTileEncoder;
use crate::smart_tile::format::{
    FLAG_FRAME_MV, FLAG_HISTORY, FLAG_KEYFRAME, MODE_FLAG_ALPHA, MODE_FLAG_MV, MODE_LOSSLESS_RAW,
    MODE_MV_SKIP, MOVED_ABOVE, PACKET_VERSION,
};
use crate::smart_tile::history::{kept_runs, num_rows, ring_row, HistoryHeader};
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::tests::h264::uploaded;
#[cfg(feature = "gpu-encoder")]
use crate::smart_tile::{gpu, vram};

const KNOWN_ROWS: u8 = MODE_MV_SKIP | MODE_FLAG_MV;

#[test]
fn a_ring_of_rows_wraps_at_both_ends() {
    assert_eq!(ring_row(2, -5, 10), 7);
    assert_eq!(ring_row(8, 5, 10), 3);
    let runs = |row, from, dy| kept_runs(row, from, dy, 10).collect::<Vec<_>>();
    assert_eq!(runs(0, 2..6, 0), [(2, 2, 4)]);
    assert_eq!(runs(7, 2..6, 0), [(2, 9, 1), (3, 0, 3)]);
    assert_eq!(runs(0, 2..6, -5), [(2, 7, 3), (5, 0, 1)]);
    assert_eq!(runs(0, 6..6, -5), []);
    // Never more than there is room for.
    assert_eq!(num_rows(1920, 1080), 3240);
    assert_eq!(num_rows(16_384, 2048), 2048);
}

/// A window of 128x64 pixels whose rows all have another colour.
fn striped() -> (SmartTileDecoder, Vec<u8>) {
    let tile: Vec<u8> = (0..64).flat_map(|y| [y, 0, 0, 255].repeat(64)).collect();
    let mut first = vec![PACKET_VERSION, FLAG_KEYFRAME, 80, 0, 2, 0, 0, 0];
    for tx in 0..2 {
        first.extend([tx, 0, 0, 0, MODE_LOSSLESS_RAW]);
        first.extend(&tile);
    }
    let mut dec = SmartTileDecoder::new();
    let shown = dec
        .decode(128, 64, &lz4_flex::compress_prepend_size(&first))
        .unwrap();
    (dec, shown)
}

/// The frame moves by `mv`, and its second tile has the known `rows`.
fn known_rows_packet(mv: (i16, i16), history: Option<HistoryHeader>, rows: &[u8]) -> Vec<u8> {
    let flags = FLAG_FRAME_MV | history.map_or(0, |_| FLAG_HISTORY);
    let mut raw = vec![PACKET_VERSION, flags, 80, 0];
    raw.extend(mv.0.to_le_bytes());
    raw.extend(mv.1.to_le_bytes());
    raw.extend(history.map_or(Vec::new(), |h| h.to_bytes().to_vec()));
    raw.extend([1, 0, 0, 0, 1, 0, 0, 0, KNOWN_ROWS]);
    raw.extend(rows);
    lz4_flex::compress_prepend_size(&raw)
}

fn history(fresh: bool, row: u32, top: u16, bottom: u16) -> Option<HistoryHeader> {
    Some(HistoryHeader {
        fresh,
        row,
        top,
        bottom,
    })
}

#[test]
fn rows_that_left_come_back_between_those_that_stay_and_those_that_move() {
    let (mut dec, _) = striped();
    let blue =
        |shown: &[u8], x: usize| -> Vec<u8> { (0..64).map(|y| shown[(y * 128 + x) * 4]).collect() };
    // Rows 4 to 60 move up by 10, and nothing is known of what comes in: the ring holds zeros.
    let up = known_rows_packet((0, -10), history(true, 190, 4, 60), &[50 | MOVED_ABOVE, 60]);
    let shown = dec.decode(128, 64, &up).unwrap();
    let mut expected: Vec<u8> = (10..60).collect();
    expected.extend([0; 10]);
    expected.extend(60..64);
    assert_eq!(blue(&shown, 100), expected);
    assert_eq!(blue(&shown, 10), (0..64).collect::<Vec<_>>());
    // Back down by 10: the rows 4 to 14 are the ones that left.
    let down = known_rows_packet((0, 10), history(false, 180, 4, 60), &[4, 14]);
    let before = blue(&shown, 100);
    let shown = dec.decode(128, 64, &down).unwrap();
    let mut expected = before[..4].to_vec();
    expected.extend(4..14);
    expected.extend(&before[4..54]);
    assert_eq!(blue(&shown, 100), expected);
}

#[test]
fn packets_with_bad_known_rows_are_refused() {
    let decode = |packet: &[u8]| striped().0.decode(128, 64, packet);
    let good = history(true, 0, 0, 64);
    let all_kept = [0, 64];
    decode(&known_rows_packet((0, -10), good, &all_kept)).unwrap();
    // Without rows from the ring, none need to be kept.
    decode(&known_rows_packet((0, 0), None, &[10, 10])).unwrap();
    for (what, packet) in [
        ("nothing kept", known_rows_packet((0, -10), None, &all_kept)),
        (
            "nothing kept before",
            known_rows_packet((0, -10), history(false, 0, 0, 64), &all_kept),
        ),
        ("sideways", known_rows_packet((5, -10), good, &all_kept)),
        (
            "row outside of the ring",
            known_rows_packet((0, -10), history(true, 192, 0, 64), &all_kept),
        ),
        (
            "rows outside of the frame",
            known_rows_packet((0, -10), history(true, 0, 0, 65), &all_kept),
        ),
        (
            "rows the wrong way round",
            known_rows_packet((0, -10), history(true, 0, 9, 8), &all_kept),
        ),
        ("too low", known_rows_packet((0, -10), good, &[0, 65])),
        ("reversed", known_rows_packet((0, -10), good, &[9, 8])),
        (
            "moved from outside",
            known_rows_packet((0, -10), good, &[0, 8]),
        ),
        (
            "moved from outside above",
            known_rows_packet((0, 10), good, &[MOVED_ABOVE | 5, 64]),
        ),
        ("cut off", known_rows_packet((0, -10), good, &[0])),
    ] {
        assert!(decode(&packet).is_err(), "{what}");
    }
    // Flags that mean nothing here, and rows kept in a packet that moves nothing.
    let packet = known_rows_packet((0, -10), good, &all_kept);
    let raw = decompress_lz4_bounded(&packet, 1 << 20).unwrap();
    for (at, bits) in [
        (24, MODE_FLAG_ALPHA),
        (24, 1 << 4),
        (24, 1 << 5),
        (1, FLAG_FRAME_MV),
    ] {
        let mut raw = raw.clone();
        raw[at] ^= bits;
        assert!(decode(&lz4_flex::compress_prepend_size(&raw)).is_err());
    }
    // As much as a peer may ask for, at any step.
    for dy in [i16::MIN, -64, -1, 0, 1, 64, i16::MAX] {
        let _ = decode(&known_rows_packet(
            (0, dy),
            history(true, 191, 0, 64),
            &all_kept,
        ));
    }
}

/// A window that scrolls, on the GPU: every frame must look the same on both sides.
#[cfg(feature = "gpu-encoder")]
struct Scene {
    engine: Arc<gpu::SmartTileGpuEngine>,
    enc: SmartTileEncoder,
    dec: SmartTileDecoder,
    size: (u32, u32),
    quality: u8,
    /// The header and what is at the bottom stay where they are.
    header: u32,
    footer: u32,
    /// From this row on, the header is blank.
    blank_from: u32,
    /// The document shows faintly through the header, whose titles are blue.
    is_glass: bool,
    /// Text beyond this line of the document looks different.
    edited_from: u32,
    source: Vec<u8>,
    /// Draws over the document: its line and the column.
    painted: Option<Box<dyn Fn(u32, u32) -> Option<[u8; 4]>>>,
}

#[cfg(feature = "gpu-encoder")]
impl Scene {
    fn new(size: (u32, u32)) -> Option<Self> {
        let Some(engine) = gpu::SmartTileGpuEngine::try_new_any().map(Arc::new) else {
            eprintln!("Skipping: no wgpu adapter available");
            return None;
        };
        let mut enc = SmartTileEncoder::new();
        enc.enable_test_clock();
        Some(Self {
            engine,
            enc,
            dec: SmartTileDecoder::new(),
            size,
            quality: 90,
            header: 100,
            footer: 30,
            blank_from: u32::MAX,
            is_glass: false,
            edited_from: u32::MAX,
            source: Vec::new(),
            painted: None,
        })
    }

    fn paint(&self, offset: u32) -> Vec<u8> {
        let (w, h) = self.size;
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let title = (x / 8 + y / 3).wrapping_mul(2_654_435_761) >> 29;
                if self.is_glass
                    && y < self.header
                    && (40..60).contains(&y)
                    && x % 200 < 90
                    && x < 400
                    && x % 8 < 3
                    && title < 3
                {
                    buf.extend([220, 120, 70, 255]);
                    continue;
                }
                let stays = (y < self.header && !self.is_glass) || y >= h - self.footer;
                if (self.blank_from..self.header).contains(&y) {
                    buf.extend([250, 250, 250, 255]);
                    continue;
                }
                let edited = u32::from(!stays && (y + offset) / 20 >= self.edited_from);
                let line = if stays { y + 90_000 } else { y + offset };
                let cell =
                    (line / 20 + edited * 777).wrapping_mul(40_503) ^ (x / 10).wrapping_mul(9_176);
                let stroke = (cell + (x % 10 / 2) * 30_011 + (line % 20 / 3) * 7_919)
                    .wrapping_mul(2_654_435_761);
                let photo = !stays && (700..900).contains(&x);
                let noise = (x.wrapping_mul(2_654_435_761) ^ line.wrapping_mul(40_503)) >> 28;
                let painted = self.painted.as_ref().filter(|_| !stays);
                if let Some(px) = painted.and_then(|p| p(line, x)) {
                    buf.extend(px);
                    continue;
                }
                let ink = if self.is_glass && y < self.header {
                    235
                } else {
                    30
                };
                buf.extend(if photo {
                    [(line / 3 + noise) as u8, (x / 2 + noise) as u8, 120, 255]
                } else if (3..17).contains(&(line % 20)) && (stroke >> 20) % 7 < 3 {
                    [ink, ink, ink, 255]
                } else {
                    [250, 250, 250, 255]
                });
            }
        }
        buf
    }

    /// Show the document from line `offset` on. Returns the bytes sent, and how many tiles were
    /// made of rows that the client knew.
    fn show(&mut self, offset: u32) -> (usize, usize) {
        let (w, h) = self.size;
        self.source = self.paint(offset);
        self.enc.advance_test_clock(Duration::from_millis(16));
        let frame = uploaded(&self.engine, self.size, &self.source);
        let pkt = self.enc.encode_gpu_texture(&frame, self.quality).unwrap();
        let shown = self.dec.decode(w, h, &pkt.payload).unwrap();
        let reference = self.vram().download_ref_bgra().unwrap();
        assert!(reference == shown, "the client drifted at {offset}");
        (pkt.payload.len(), self.enc.last_stats.known_tiles)
    }

    fn vram(&mut self) -> &mut vram::VramWindowState {
        self.enc.vram_state.as_mut().unwrap()
    }

    /// Scroll from line `from` to line `to`, `step` lines at a time.
    fn scroll(&mut self, from: u32, to: u32, step: u32) -> (usize, usize) {
        let mut sum = (0, 0);
        let mut at = from;
        while at != to {
            at = if to > at { at + step } else { at - step };
            let (bytes, known) = self.show(at);
            sum = (sum.0 + bytes, sum.1 + known);
        }
        sum
    }

    /// Wait until everything is exact.
    fn settle(&mut self) {
        self.enc.advance_test_clock(Duration::from_millis(400));
        let mut shown = None;
        while let Some(pkt) = self.enc.encode_lossless_refresh(64, 1 << 20) {
            shown = Some(
                self.dec
                    .decode(self.size.0, self.size.1, &pkt.payload)
                    .unwrap(),
            );
        }
        assert!(shown.is_none_or(|s| s == self.source), "not exact at rest");
    }
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn scrolling_back_costs_a_fraction_of_scrolling_on() {
    // Steps within a tile, just above and far beyond it.
    for (step, w, h) in [(12, 1000, 800), (70, 1000, 800), (200, 1000, 830)] {
        let Some(mut scene) = Scene::new((w, h)) else {
            return;
        };
        scene.show(0);
        let far = step * 9;
        let (on, _) = scene.scroll(0, far, step);
        let (back, known) = scene.scroll(far, 0, step);
        let (on_again, _) = scene.scroll(0, far, step);
        eprintln!(
            "step {step}: on {on}, back {back} with {known} tiles known, on again {on_again}"
        );
        assert!(back * 3 < on, "step {step}: {on} bytes on, {back} back");
        // What came in rough at first may be sent again.
        assert!(on_again * 2 < on, "step {step}: {on} on, {on_again} again");
        scene.settle();
    }
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn what_changed_out_of_sight_is_sent_again() {
    let Some(mut scene) = Scene::new((1000, 800)) else {
        return;
    };
    scene.show(0);
    scene.scroll(0, 480, 16);
    // The first lines of the document, which are out of sight.
    let (back, _) = scene.scroll(480, 240, 16);
    scene.edited_from = 0;
    scene.show(240);
    let (changed, _) = scene.scroll(240, 0, 16);
    eprintln!("back {back}, after a change {changed}");
    assert!(changed > back * 2);
    scene.settle();
}

/// Faint marks that are gone when the lines come back must not show, right below the header too.
#[cfg(feature = "gpu-encoder")]
#[test]
fn nothing_faint_is_left_of_what_went_out_of_sight() {
    let Some(mut scene) = Scene::new((1000, 800)) else {
        return;
    };
    let paint = |marked: bool| {
        move |line: u32, x: u32| match line % 40 {
            10..20 if marked && x.is_multiple_of(3) => Some([225, 225, 225, 255]),
            _ if (300..700).contains(&x) && line % 200 < 100 => Some([255, 255, 255, 255]),
            _ => None,
        }
    };
    scene.quality = 60;
    scene.painted = Some(Box::new(paint(true)));
    scene.show(0);
    for step in [16, 80] {
        scene.painted = Some(Box::new(paint(true)));
        scene.show(1);
        scene.scroll(0, 480, step);
        scene.painted = Some(Box::new(paint(false)));
        scene.show(480);
        let mut at = 480;
        while at > 0 {
            at -= step;
            scene.show(at);
            let shown = scene.vram().download_ref_bgra().unwrap();
            for (i, (a, b)) in scene.source.iter().zip(&shown).enumerate() {
                let (x, y) = (i as u32 / 4 % 1000, i as u32 / 4000);
                let line = (y + at) % 200;
                let came_back = y >= scene.header && y + at < 480;
                if came_back && (320..680).contains(&x) && (10..90).contains(&line) {
                    assert!(a.abs_diff(*b) <= 4, "at {at}: {a} is {b} at ({x}, {y})");
                }
            }
        }
    }
    scene.settle();
}

/// The lower part of a header is often blank. Text that goes under it must not stay there, and
/// what the header hides is not what scrolled away.
#[cfg(feature = "gpu-encoder")]
#[test]
fn text_goes_under_a_header_with_a_blank_edge() {
    let Some(mut scene) = Scene::new((1000, 800)) else {
        return;
    };
    scene.header = 138;
    scene.blank_from = 126;
    // Thin strokes with gaps between the lines, and larger ones between the paragraphs.
    scene.painted = Some(Box::new(|line, x| {
        let (row, high) = (line / 27, line % 27);
        let word = (row * 31 + x / 16).wrapping_mul(2_654_435_761) >> 28;
        let slant = (row * 7 + x / 16 * 5 + high / 4 * (x / 16 % 3)) % 13;
        let is_stroke =
            (5..17).contains(&high) && x % 16 / 2 == slant / 2 && word < 9 && row % 9 < 5;
        let shade = if is_stroke { 20 } else { 250 };
        Some([shade, shade, shade, 255])
    }));
    scene.show(0);
    let mut stuck = vec![0u8; 1000 * 12];
    let mut costs = [0; 2];
    for (i, offsets) in [(1..60).collect::<Vec<u32>>(), (0..59).rev().collect()]
        .into_iter()
        .enumerate()
    {
        for step in offsets {
            costs[i] += scene.show(step * 28).0;
            let shown = scene.vram().download_ref_bgra().unwrap();
            let (rows, _) = shown[1000 * 4 * 126..].as_chunks::<4>();
            for (px, frames) in rows.iter().zip(&mut stuck) {
                *frames = if px[1] < 200 { *frames + 1 } else { 0 };
                assert!(
                    *frames < 2,
                    "text stays on the header at line {}",
                    step * 28
                );
            }
        }
    }
    let region = scene.vram().scroll_region();
    assert_eq!(region.map(|r| r.0), Some(138), "the header counts as moved");
    assert!(costs[1] * 3 < costs[0], "{costs:?} bytes there and back");
    scene.settle();
}

/// Lines leave below the titles of a translucent header, and are kept with them. They must not come
/// back with them, however rough the picture is.
#[cfg(feature = "gpu-encoder")]
#[test]
fn the_titles_of_a_translucent_header_do_not_come_back_with_the_lines() {
    for (quality, step) in [(22, 68), (22, 90), (35, 68), (60, 68)] {
        let Some(mut scene) = Scene::new((1000, 800)) else {
            return;
        };
        scene.is_glass = true;
        scene.quality = quality;
        // High enough for most of it to move with the page.
        scene.header = 148;
        // No photo, whose colours could pass for a title.
        scene.painted = Some(Box::new(|_, x| {
            (700..900).contains(&x).then_some([250, 250, 250, 255])
        }));
        scene.show(0);
        let (on, _) = scene.scroll(0, step * 12, step);
        let (mut back, mut known, mut titles) = (0, 0, 0);
        for at in (0..12).rev().map(|i| i * step) {
            let (bytes, tiles) = scene.show(at);
            (back, known) = (back + bytes, known + tiles);
            let shown = scene.vram().download_ref_bgra().unwrap();
            // Below the tiles that the header is in. A coarse quantiser tints what is beside a
            // title, but by less.
            let (body, _) = shown[1000 * 4 * 192..].as_chunks::<4>();
            let blue = body.iter().filter(|px| px[0] > px[2].saturating_add(100));
            titles = titles.max(blue.count());
        }
        eprintln!("quality {quality}, step {step}: on {on}, back {back}, {known} tiles known, {titles} pixels of titles");
        assert_eq!(
            titles, 0,
            "titles in the page, quality {quality}, step {step}"
        );
        assert!(back < on, "{on} bytes on, {back} back");
        scene.settle();
    }
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn a_jump_to_elsewhere_only_costs_bytes() {
    let Some(mut scene) = Scene::new((1000, 800)) else {
        return;
    };
    scene.show(0);
    scene.scroll(0, 480, 16);
    // Too far to be found as a move: the place of the rows kept is wrong from here on.
    scene.show(9_000);
    scene.scroll(9_000, 8_520, 16);
    scene.scroll(8_520, 9_000, 16);
    scene.settle();
}

#[cfg(feature = "gpu-encoder")]
#[test]
fn a_new_size_or_a_long_rest_forgets_the_rows() {
    let Some(mut scene) = Scene::new((1000, 800)) else {
        return;
    };
    scene.show(0);
    scene.scroll(0, 160, 16);
    assert!(scene.vram().holds_kept_rows());
    assert!(scene.dec.holds_kept_rows());
    // The client forgets them last, but the encoder must not need them after a rest.
    scene.settle();
    scene.enc.advance_test_clock(Duration::from_secs(40));
    scene.dec.release_spare_frames();
    scene.scroll(160, 0, 16);

    scene.enc.release_change_buffers();
    assert!(!scene.vram().holds_kept_rows());
    scene.scroll(0, 160, 16);

    scene.size = (900, 760);
    scene.show(160);
    assert!(!scene.vram().holds_kept_rows());
    assert!(!scene.dec.holds_kept_rows());
    scene.scroll(160, 0, 16);
    scene.settle();
}

/// On a slow line, what scrolls out is rough, and may come back as rough, but not stay so.
#[cfg(feature = "gpu-encoder")]
#[test]
fn rough_rows_that_come_back_get_sharp() {
    let Some(mut scene) = Scene::new((1000, 800)) else {
        return;
    };
    scene.quality = 50;
    scene.show(0);
    scene.scroll(0, 900, 90);
    let (_, known) = scene.scroll(900, 0, 90);
    eprintln!("{known} tiles known");
    assert!(known > 50);
    scene.settle();
    let pixels = scene.dec.decode(
        1000,
        800,
        &scene
            .enc
            .encode_gpu_texture(&uploaded(&scene.engine, scene.size, &scene.source), 50)
            .unwrap()
            .payload,
    );
    assert!(pixels.unwrap() == scene.source);
}
