//! Shared windows: what of a window an app in a call gets to see, and when.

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

use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::time::Instant;

use anyhow::{Context, Result};
use calloop::generic::Generic;
use calloop::{Interest, Mode, PostAction};
use shakkei_codec::downscale::BoxDownscaler;
use shakkei_desktop::share::{Node, Request, Window, WindowPicture};
use shakkei_proto::WindowId;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::{Physical, Point, Rectangle};
use tokio::sync::{oneshot, watch};
use tracing::warn;

use crate::gpu::{CroppedLayer, FramePixels, GpuImporter, Uploads};
use crate::share::{Drawing, PipeWire, Pointer, PointerImage, ShareStream, SharedPicture, Target};
use crate::windows::{Event, Frame, Ledger};

use super::run::FRAME_INTERVAL;
use super::AppState;

/// Names the nodes. Not after the windows: every program can read it.
const NODE_NAME: &str = "shakkei-shared-window";

/// The windows that are shared now.
#[derive(Default)]
pub(super) struct Shares {
    /// Connected with the first share, and again after it was lost.
    pipewire: Option<PipeWire>,
    active: Vec<Share>,
    /// What the pointer looks like at a scale.
    pointer: Option<(f64, Rc<PointerImage>)>,
}

struct Share {
    window_id: WindowId,
    stream: ShareStream,
    uploads: Uploads,
    /// Who waits for the stream to be there.
    started: Option<oneshot::Sender<Node>>,
    /// Becomes true when the window is gone. Nobody listens any more when the app is done.
    ended: watch::Sender<bool>,
}

impl Shares {
    /// Clients are told of `event`, so shared windows may look different.
    pub(super) fn note<P: Clone + PartialEq>(&mut self, event: &Event<P>, ledger: &Ledger<P>) {
        for share in &mut self.active {
            match event {
                Event::Closed { id } if *id == share.window_id => {
                    share.ended.send_replace(true);
                }
                // A popup that is gone has no parent any more.
                Event::Closed { id } => {
                    share.uploads.forget(*id);
                    share.stream.outdate();
                }
                Event::Frame { id, .. } | Event::PopupMoved { id, .. } => {
                    let mut up = std::iter::successors(Some(*id), |id| ledger.parent_of(*id));
                    if up.any(|id| id == share.window_id) {
                        share.stream.outdate();
                    }
                    if let Event::Frame { damage, .. } = event {
                        share.uploads.outdate(*id, damage);
                    }
                }
                _ => {}
            }
        }
    }

    /// The pointer looks different now.
    pub(super) fn forget_pointer(&mut self) {
        self.pointer = None;
    }

    /// Tell those who wait for a stream that it is there.
    fn announce(&mut self) {
        for share in &mut self.active {
            if let Some(node) = share.stream.node() {
                if let Some(started) = share.started.take() {
                    let _ = started.send(node);
                }
            }
        }
    }
}

impl AppState {
    pub(super) fn share_request(&mut self, request: Request) {
        match request {
            Request::Windows { reply } => {
                let window = |w: super::WindowInfo| Window {
                    id: w.id,
                    title: w.title,
                    app_id: w.app_id,
                };
                let mut windows: Vec<_> = self.list_windows().into_iter().map(window).collect();
                windows.sort_by_key(|window| window.id);
                let _ = reply.send(windows);
            }
            Request::Pictures { pictures } => {
                let windows = self.list_windows().into_iter();
                let look = |id| Some((id, self.shared_picture(id)?));
                let looks: Vec<_> = windows.filter_map(|window| look(window.id)).collect();
                // Each takes some milliseconds, which the compositor does not have.
                let make = move || {
                    for (id, picture) in looks {
                        let small = picture.small(id, WindowPicture::MAX);
                        if small.is_some_and(|small| pictures.send(small).is_err()) {
                            return;
                        }
                    }
                };
                let thread = std::thread::Builder::new().name("window-pictures".to_owned());
                if let Err(err) = thread.spawn(make) {
                    warn!(error = %err, "no pictures of the windows to pick from");
                }
            }
            Request::Start {
                window_id,
                with_pointer,
                started,
                ended,
            } => {
                if let Err(err) = self.start_share(window_id, with_pointer, started, ended) {
                    warn!(error = %format!("{err:#}"), "cannot share a window");
                }
            }
        }
    }

    fn start_share(
        &mut self,
        window_id: WindowId,
        with_pointer: bool,
        started: oneshot::Sender<Node>,
        ended: watch::Sender<bool>,
    ) -> Result<()> {
        let size = self.shared_picture(window_id).context("no such window")?;
        let size = size.size;
        let pipewire = match self.shares.pipewire.take() {
            Some(pipewire) => pipewire,
            None => self.connect_pipewire()?,
        };
        let importer = self.gpu.importer.as_ref();
        let allocator = importer.and_then(GpuImporter::frame_allocator);
        let stream = ShareStream::new(&pipewire, NODE_NAME, size, allocator, with_pointer);
        self.shares.pipewire = Some(pipewire);
        self.shares.active.push(Share {
            window_id,
            stream: stream?,
            uploads: Uploads::default(),
            started: Some(started),
            ended,
        });
        Ok(())
    }

    fn connect_pipewire(&self) -> Result<PipeWire> {
        let pipewire = PipeWire::connect()?;
        let source = Generic::new(pipewire.event_fd(), Interest::READ, Mode::Level);
        self.loop_handle
            .insert_source(source, |_, _, state| {
                let shares = &mut state.shares;
                if shares.pipewire.as_ref().is_some_and(PipeWire::dispatch) {
                    shares.announce();
                    return Ok(PostAction::Continue);
                }
                // Dropping a share tells its app.
                shares.active.clear();
                shares.pipewire = None;
                Ok(PostAction::Remove)
            })
            .map_err(|err| err.error)
            .context("PipeWire in the event loop")?;
        Ok(pipewire)
    }

    /// Send the shared windows that look different to the apps that take them. What changed
    /// more than once since the last time goes as one picture.
    pub(super) fn show_shares(&mut self) {
        let now = Instant::now();
        let mut shares = std::mem::take(&mut self.shares.active);
        shares.retain(|share| !share.ended.is_closed() && !share.stream.has_failed());
        for share in &mut shares {
            if !share.stream.is_due(now, FRAME_INTERVAL) {
                continue;
            }
            // A window that is gone keeps its last picture.
            let Some(picture) = self.shared_picture(share.window_id) else {
                continue;
            };
            let with_pointer = share.stream.with_pointer();
            let pointer = with_pointer.then(|| self.pointer_in(&picture)).flatten();
            let (gpu, uploads) = (self.gpu.importer.as_mut(), &mut share.uploads);
            let sent = share
                .stream
                .show(picture.size, now, pointer, |target| match target {
                    Target::Vram(frame) => {
                        let gpu = gpu.context("the GPU is gone")?;
                        gpu.draw_shared(frame, picture.size, &picture.layers, uploads)
                    }
                    Target::Shared(memory) => picture.clone().draw_aside(memory).map(Some),
                });
            match sent {
                Ok(Some(drawing)) => self.send_when_done(drawing, picture),
                Ok(None) => {}
                Err(err) => {
                    warn!(error = %format!("{err:#}"), "no picture of a shared window");
                }
            }
        }
        self.shares.active = shares;
    }

    /// Send a picture once it is drawn, and keep what the GPU draws until then.
    fn send_when_done(&self, drawing: Drawing, mut picture: Picture<FramePixels>) {
        // Uploaded already, and the next frame can be written over it.
        picture
            .layers
            .retain(|layer| matches!(layer.pixels, FramePixels::Gpu(_)));
        let Drawing { done, unsent } = drawing;
        let mut unsent = Some(unsent);
        let source = Generic::new(done, Interest::READ, Mode::OneShot);
        let inserted = self.loop_handle.insert_source(source, move |_, _, _| {
            let _kept = &picture;
            if let Some(unsent) = unsent.take() {
                unsent.send();
            }
            Ok(PostAction::Remove)
        });
        if let Err(err) = inserted {
            warn!(error = %err, "a picture of a shared window is lost");
        }
    }

    /// The pointer, if it is over what `picture` shows.
    fn pointer_in(&mut self, picture: &Picture<FramePixels>) -> Option<Pointer> {
        let (window_id, x, y) = self.last_pointer_motion?;
        // It can have left the windows since.
        self.seat.get_pointer()?.current_focus()?;
        let scale = scale_of(self.ledger.frame(window_id)?);
        let position = picture.place(window_id, (x * scale.0, y * scale.1))?;

        let scale = picture.scale;
        let known = self.shares.pointer.take().filter(|(of, _)| *of == scale);
        let (_, image) = match known {
            Some(known) => self.shares.pointer.insert(known),
            None => {
                let image = Rc::new(self.pointer_image(scale)?);
                self.shares.pointer.insert((scale, image))
            }
        };
        let image = Rc::clone(image);
        Some(Pointer { image, position })
    }

    fn shared_picture(&self, window_id: WindowId) -> Option<Picture<FramePixels>> {
        Picture::of(&self.ledger, window_id, |popup, parent| {
            self.is_really_on(popup, parent)
        })
    }

    /// Whether the app itself put `popup` on `parent`. A client has to show a popup somewhere,
    /// so one that names no parent was given some window, which may be another app's.
    fn is_really_on(&self, popup: WindowId, parent: WindowId) -> bool {
        if let Some(popup) = self.popup_windows.get(&popup) {
            let on = popup.surface.get_parent_surface();
            return on.is_some_and(|on| self.surface_to_window.get(&on.id()) == Some(&parent));
        }
        let Some(popup) = self.x11.popups.get(&popup) else {
            return false;
        };
        let transient_for = popup.surface.is_transient_for();
        if let Some(on) = transient_for.and_then(|on| self.x11.id_by_win.get(&on)) {
            return *on == parent;
        }
        let parent = self.x11.windows.get(&parent);
        let pid = popup.surface.pid();
        pid.is_some() && parent.is_some_and(|parent| parent.surface.pid() == pid)
    }
}

type Rect = Rectangle<i32, Physical>;

/// A window with its popups and nothing else, without their shadows.
#[derive(Clone)]
struct Picture<P> {
    size: (u32, u32),
    /// Pixels per logical one.
    scale: f64,
    /// Bottom to top.
    layers: Vec<CroppedLayer<P>>,
}

impl<P: Clone + PartialEq> Picture<P> {
    /// `None` before the window has been drawn. Popups that are not `really_on` their parent are
    /// left out.
    fn of(
        ledger: &Ledger<P>,
        window_id: WindowId,
        really_on: impl Fn(WindowId, WindowId) -> bool,
    ) -> Option<Self> {
        let window = ledger.frame(window_id)?;
        // As sharp as the window is.
        let scale = scale_of(window);
        let mut layers = Vec::new();
        // Each with its place relative to the window, a popup after what it is on.
        let mut found = vec![(window_id, (0, 0))];
        let mut next = 0;
        while let Some(&(id, (x, y))) = found.get(next) {
            next += 1;
            if let Some(frame) = ledger.frame(id) {
                let from = inside(frame);
                let size = &frame.geometry;
                let mut to = scaled((x, y), (size.width, size.height), scale);
                // Not resampled for a rounding error.
                if (to.size.w - from.size.w).abs() <= 1 && (to.size.h - from.size.h).abs() <= 1 {
                    to.size = from.size;
                }
                layers.push(CroppedLayer {
                    id,
                    pixels: frame.pixels.clone(),
                    size: (frame.width, frame.height),
                    from,
                    to,
                });
            }
            let on_it = ledger.popups_of(id).filter(|popup| really_on(*popup, id));
            found.extend(on_it.filter_map(|popup| {
                let (dx, dy) = ledger.popup_position(popup)?;
                Some((popup, (x.saturating_add(dx), y.saturating_add(dy))))
            }));
        }
        let all = layers.iter().map(|layer| layer.to).reduce(Rect::merge)?;
        for layer in &mut layers {
            layer.to.loc -= all.loc;
        }
        let size = |side: i32| u32::try_from(side).ok().filter(|side| *side > 0);
        Some(Self {
            size: (size(all.size.w)?, size(all.size.h)?),
            scale: scale.0,
            layers,
        })
    }

    /// Where pixel `x`, `y` of a window's or popup's frame is, if it is shown at all.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "inside the picture, or far below what an i32 holds"
    )]
    fn place(&self, id: WindowId, (x, y): (f64, f64)) -> Option<(i32, i32)> {
        let CroppedLayer { from, to, .. } = self.layers.iter().find(|layer| layer.id == id)?;
        let (x, y) = (x - f64::from(from.loc.x), y - f64::from(from.loc.y));
        let to_from = |to: i32, from: i32| f64::from(to) / f64::from(from.max(1));
        let (x, y) = (
            x * to_from(to.size.w, from.size.w),
            y * to_from(to.size.h, from.size.h),
        );
        let position = to.loc + Point::from((x.floor() as i32, y.floor() as i32));
        to.contains(position).then_some((position.x, position.y))
    }
}

impl Picture<FramePixels> {
    /// Draw it on another thread, as a large one takes longer than the compositor can wait. What
    /// this returns is readable once the thread is done.
    fn draw_aside(self, mut memory: SharedPicture) -> Result<OwnedFd> {
        let (done, drawing) = std::io::pipe()?;
        std::thread::Builder::new()
            .name("shared-window".to_owned())
            .spawn(move || {
                // Closing it is the sign.
                let _drawing = drawing;
                self.draw(memory.bytes());
                drop(memory);
            })?;
        Ok(done.into())
    }

    /// It for the user to pick window `id` by, no larger than `max`.
    fn small(&self, id: WindowId, max: (u32, u32)) -> Option<WindowPicture> {
        let (width, height) = self.size;
        let mut bgra = vec![0; usize::try_from(width.checked_mul(height)?.checked_mul(4)?).ok()?];
        self.draw(&mut bgra);
        let by = |side: u32, max: u32| f64::from(max) / f64::from(side);
        let by = by(width, max.0).min(by(height, max.1)).min(1.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "between 1 and the side itself"
        )]
        let side = |side: u32, max: u32| ((f64::from(side) * by).round() as u32).clamp(1, max);
        let to = (side(width, max.0), side(height, max.1));
        let mut small = vec![0; (to.0 * to.1 * 4) as usize];
        BoxDownscaler::default().downscale(&bgra, self.size, &mut small, to);
        Some(WindowPicture {
            id,
            width: to.0,
            height: to.1,
            bgra: small,
        })
    }

    /// Draw it into `memory`, rows of BGRx. What no layer covers is black.
    #[expect(clippy::cast_sign_loss, reason = "a size is not negative")]
    fn draw(&self, memory: &mut [u8]) {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let whole = |layer: &CroppedLayer<_>| {
            (layer.to.size.w as usize, layer.to.size.h as usize) == (width, height)
        };
        if !self.layers.first().is_some_and(whole) {
            memory.fill(0);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            draw_layer(layer, memory, width, i == 0);
        }
    }
}

/// Draw a layer into `memory` with rows of `width` pixels: over what is there, or in its place.
#[expect(
    clippy::cast_sign_loss,
    reason = "`from` is inside the frame and `to` inside the picture, whose corner is 0, 0"
)]
fn draw_layer(layer: &CroppedLayer<FramePixels>, memory: &mut [u8], width: usize, replace: bool) {
    let blend = |under: u8, over: u8, rest: u8| {
        let under = u16::from(under) * u16::from(rest) / 255;
        over.saturating_add(u8::try_from(under).unwrap_or(u8::MAX))
    };
    let (pixels, from, to) = (layer.pixels.to_cpu_bgra(), layer.from, layer.to);
    let frame_width = layer.size.0 as usize;
    let (from_w, to_w) = (from.size.w as usize, to.size.w as usize);
    for row in 0..to.size.h {
        let source = from.loc.y + row * from.size.h / to.size.h;
        let start = (source as usize * frame_width + from.loc.x as usize) * 4;
        let Some(source) = pixels.get(start..start + from_w * 4) else {
            return;
        };
        let start = ((to.loc.y + row) as usize * width + to.loc.x as usize) * 4;
        let Some(target) = memory.get_mut(start..start + to_w * 4) else {
            return;
        };
        if replace && from_w == to_w {
            target.copy_from_slice(source);
            continue;
        }
        let source = source.as_chunks::<4>().0;
        for (x, target) in target.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let over = source[x * from_w / to_w];
            // Colours have been multiplied by their alpha already.
            let rest = u8::MAX - over[3];
            *target = std::array::from_fn(|i| blend(target[i], over[i], rest));
        }
    }
}

fn scale_of<P>(frame: &Frame<P>) -> (f64, f64) {
    (
        f64::from(frame.width) / f64::from(frame.logical_width.max(1)),
        f64::from(frame.height) / f64::from(frame.logical_height.max(1)),
    )
}

/// The pixels of a logical rectangle.
#[expect(
    clippy::cast_possible_truncation,
    reason = "sizes come from `wl_shm` and dmabuf buffers, far below what an i32 holds"
)]
fn scaled((x, y): (i32, i32), (width, height): (u32, u32), scale: (f64, f64)) -> Rect {
    let side = |length: u32, scale: f64| (f64::from(length) * scale).round().max(1.0) as i32;
    let loc = (
        (f64::from(x) * scale.0).round() as i32,
        (f64::from(y) * scale.1).round() as i32,
    );
    Rect::new(
        loc.into(),
        (side(width, scale.0), side(height, scale.1)).into(),
    )
}

/// The window in `frame`, without its shadow.
#[expect(clippy::cast_possible_wrap, reason = "no buffer is 2^31 pixels wide")]
fn inside<P>(frame: &Frame<P>) -> Rect {
    let geometry = &frame.geometry;
    let size = (geometry.width, geometry.height);
    let rect = scaled((geometry.x, geometry.y), size, scale_of(frame));
    let whole = Rect::from_size((frame.width as i32, frame.height as i32).into());
    rect.intersection(whole).unwrap_or(whole)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use shakkei_proto::FrameRect;

    use super::*;
    use crate::damage::FrameDamage;

    const WINDOW: WindowId = 1;
    const OTHER: WindowId = 2;
    const MENU: WindowId = 3;
    const SUBMENU: WindowId = 4;

    const SHADOW: [u8; 4] = [9, 9, 9, 99];
    const BLUE: [u8; 4] = [200, 0, 0, 255];
    const RED: [u8; 4] = [0, 0, 200, 255];
    const GREEN: [u8; 4] = [0, 200, 0, 255];
    const BLACK: [u8; 4] = [0; 4];

    /// `width` x `height` of one colour in a shadow one wide, each `scale` pixels.
    fn frame(colour: [u8; 4], (width, height): (u32, u32), scale: u32) -> Frame<FramePixels> {
        let (logical_width, logical_height) = (width + 2, height + 2);
        let inside = |at: u32, side: u32| (1..=side).contains(&(at / scale));
        let mut pixels = Vec::new();
        for y in 0..logical_height * scale {
            for x in 0..logical_width * scale {
                let in_window = inside(x, width) && inside(y, height);
                pixels.extend(if in_window { colour } else { SHADOW });
            }
        }
        Frame {
            width: logical_width * scale,
            height: logical_height * scale,
            logical_width,
            logical_height,
            geometry: FrameRect {
                x: 1,
                y: 1,
                width,
                height,
            },
            input_bounds: FrameRect::NONE,
            opaque: FrameRect::NONE,
            pixels: FramePixels::Cpu(Arc::new(pixels)),
        }
    }

    /// A blue window of 4 x 3, and a red one that is not shared.
    fn ledger(scale: u32) -> Ledger<FramePixels> {
        let mut ledger = Ledger::default();
        for (id, colour) in [(WINDOW, BLUE), (OTHER, RED)] {
            ledger.add_toplevel(id, false);
            ledger.commit(id, frame(colour, (4, 3), scale), FrameDamage::Full, false);
        }
        ledger
    }

    /// The shared window's picture, a row of pixels after the other.
    fn drawn(
        ledger: &Ledger<FramePixels>,
        really_on: impl Fn(WindowId, WindowId) -> bool,
    ) -> Vec<Vec<[u8; 4]>> {
        let picture = Picture::of(ledger, WINDOW, really_on).unwrap();
        // What was in the memory before must not stay.
        let mut memory = vec![77; (picture.size.0 * picture.size.1 * 4) as usize];
        picture.draw(&mut memory);
        let pixels = memory.as_chunks::<4>().0;
        let rows = pixels.chunks(picture.size.0 as usize);
        rows.map(<[_]>::to_vec).collect()
    }

    #[test]
    fn a_window_is_shared_without_its_shadow() {
        assert_eq!(drawn(&ledger(1), |_, _| true), vec![vec![BLUE; 4]; 3]);
        assert_eq!(drawn(&ledger(2), |_, _| true), vec![vec![BLUE; 8]; 6]);
    }

    #[test]
    fn popups_make_the_picture_larger() {
        let mut ledger = ledger(1);
        ledger.add_popup(MENU, WINDOW, (3, 2));
        ledger.commit_popup(MENU, frame(GREEN, (2, 2), 1));
        let (b, g, n) = (BLUE, GREEN, BLACK);
        let with_menu = [
            vec![b, b, b, b, n],
            vec![b, b, b, b, n],
            vec![b, b, b, g, g],
            vec![n, n, n, g, g],
        ];
        assert_eq!(drawn(&ledger, |_, _| true), with_menu);

        // To the left and above, and half transparent.
        ledger.add_popup(SUBMENU, MENU, (-4, -3));
        ledger.commit_popup(SUBMENU, frame([0, 0, 100, 127], (2, 2), 1));
        let (o, u) = ([0, 0, 100, 127], [100, 0, 100, 255]);
        let with_both = [
            vec![o, o, n, n, n, n],
            vec![o, u, b, b, b, n],
            vec![n, b, b, b, b, n],
            vec![n, b, b, b, g, g],
            vec![n, n, n, n, g, g],
        ];
        assert_eq!(drawn(&ledger, |_, _| true), with_both);

        ledger.remove(SUBMENU);
        assert_eq!(drawn(&ledger, |_, _| true), with_menu);
        // One of another app, which a client only has to show somewhere.
        assert_eq!(drawn(&ledger, |_, _| false), vec![vec![BLUE; 4]; 3]);
    }

    #[test]
    fn a_popup_is_drawn_as_sharp_as_its_window() {
        let mut ledger = ledger(2);
        ledger.add_popup(MENU, WINDOW, (0, 0));
        ledger.commit_popup(MENU, frame(GREEN, (4, 3), 1));
        assert_eq!(drawn(&ledger, |_, _| true), vec![vec![GREEN; 8]; 6]);
    }

    #[test]
    fn a_small_picture_keeps_its_shape() {
        let picture = Picture::of(&ledger(2), WINDOW, |_, _| true).unwrap();
        for (max, size) in [
            ((8, 8), (8, 6)),
            ((4, 9), (4, 3)),
            ((99, 2), (3, 2)),
            ((1, 1), (1, 1)),
        ] {
            let small = picture.small(WINDOW, max).unwrap();
            assert_eq!((small.width, small.height), size);
            assert_eq!(small.bgra, BLUE.repeat((size.0 * size.1) as usize));
        }
    }

    #[test]
    fn the_pointer_is_where_the_picture_shows_what_it_points_at() {
        let mut ledger = ledger(2);
        ledger.add_popup(MENU, WINDOW, (-1, 2));
        ledger.commit_popup(MENU, frame(GREEN, (2, 2), 1));
        let picture = Picture::of(&ledger, WINDOW, |_, _| true).unwrap();
        // The shadow is two pixels wide, and the menu is two to the left and four down.
        assert_eq!(picture.place(WINDOW, (2.0, 2.0)), Some((2, 0)));
        assert_eq!(picture.place(WINDOW, (9.9, 7.9)), Some((9, 5)));
        assert_eq!(picture.place(WINDOW, (1.9, 5.0)), None);
        assert_eq!(picture.place(WINDOW, (10.0, 5.0)), None);
        // Its pixels are twice as large.
        assert_eq!(picture.place(MENU, (1.5, 1.0)), Some((1, 4)));
        assert_eq!(picture.place(OTHER, (3.0, 3.0)), None);
    }

    #[test]
    fn there_is_no_picture_before_the_first_one() {
        let mut ledger = Ledger::<FramePixels>::default();
        ledger.add_toplevel(WINDOW, false);
        assert!(Picture::of(&ledger, WINDOW, |_, _| true).is_none());
        assert!(Picture::of(&ledger, OTHER, |_, _| true).is_none());
    }
}
