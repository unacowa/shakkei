//! The client's whole screen, for apps of the session that ask to share one, as a `PipeWire`
//! stream like that of a shared window. The client takes the pictures; while it is away, the last
//! one stays.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use pipewire as pw;
use shakkei_codec::screen::Decoder;
use shakkei_desktop::share::{Node, ScreenRequest};
use shakkei_proto::screen::{ScreenMessage, ScreenPicture};
use shakkei_proto::ControlMessage;
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, info, warn};

use crate::share::{PipeWire, ShareStream, Target};

/// Names the node.
const NODE_NAME: &str = "shakkei-shared-screen";
/// How often to look whether an app takes another picture.
const TICK: Duration = Duration::from_micros(16_667);
/// A client that is away for this long is gone for good, and its screen with it: nobody could end
/// the share of it any more, or see that it is there.
const GONE_AFTER: Duration = Duration::from_secs(10 * 60);

/// The shared screens of the session.
#[derive(Clone, Default)]
pub(crate) struct Screens(Arc<Mutex<State>>);

#[derive(Default)]
struct State {
    /// Where messages for the connected client go.
    client: Option<mpsc::UnboundedSender<ControlMessage>>,
    /// The client has a screen to ask for.
    available: bool,
    /// How many clients have connected.
    connections: u64,
    last_id: u64,
    shares: HashMap<u64, Share>,
}

struct Share {
    /// Who waits for the stream to be there, until the client sends the first picture.
    started: Option<oneshot::Sender<Node>>,
    /// Becomes true when the user ended it. Nobody listens any more when the app is done.
    ended: Arc<watch::Sender<bool>>,
    /// To the thread that shows them, once there is one.
    pictures: Option<pw::channel::Sender<ScreenPicture>>,
}

impl State {
    fn tell_client(&self, message: ScreenMessage) {
        if let Some(client) = &self.client {
            let _ = client.send(ControlMessage::Screen(message));
        }
    }

    /// Ask the client for a screen. Returns the number of the share, and what tells its end.
    fn start(&mut self, request: ScreenRequest) -> Option<(u64, Arc<watch::Sender<bool>>)> {
        self.client.as_ref()?;
        self.last_id += 1;
        let id = self.last_id;
        let ended = Arc::new(request.ended);
        let share = Share {
            started: Some(request.started),
            ended: Arc::clone(&ended),
            pictures: None,
        };
        self.shares.insert(id, share);
        self.tell_client(ScreenMessage::Start {
            id,
            with_pointer: request.with_pointer,
        });
        Some((id, ended))
    }

    /// The app needs it no more, or there is no stream of it.
    fn stop(&mut self, id: u64) {
        if self.shares.remove(&id).is_some() {
            self.tell_client(ScreenMessage::Stop { id });
        }
    }

    /// The client has ended share `id`, or does not know it.
    fn ended(&mut self, id: u64) {
        // That drops `started`, which refuses a share that has not begun.
        if let Some(share) = self.shares.remove(&id) {
            share.ended.send_replace(true);
        }
    }

    fn attach(&mut self, client: mpsc::UnboundedSender<ControlMessage>) -> u64 {
        self.client = Some(client);
        self.connections += 1;
        let current = self.shares.keys().copied().collect();
        self.tell_client(ScreenMessage::Current(current));
        self.connections
    }

    fn detach(&mut self) {
        self.client = None;
        self.available = false;
        // The question went with the client.
        self.shares.retain(|_, share| share.pictures.is_some());
    }

    /// End everything if no client came after the one of `connection`.
    fn give_up(&mut self, connection: u64) {
        if self.client.is_none() && self.connections == connection && !self.shares.is_empty() {
            info!("the client is gone, and the screens it shared");
            let ids: Vec<u64> = self.shares.keys().copied().collect();
            ids.into_iter().for_each(|id| self.ended(id));
        }
    }
}

impl Screens {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn are_available(&self) -> bool {
        self.state().available
    }

    /// Ask the client to share a screen. Needs a Tokio runtime.
    pub(crate) fn start(&self, request: ScreenRequest) {
        let Some((id, ended)) = self.state().start(request) else {
            return;
        };
        let screens = self.clone();
        tokio::spawn(async move {
            ended.closed().await;
            screens.state().stop(id);
        });
    }

    /// Serve a client that has connected.
    pub(crate) fn attach(&self, client: mpsc::UnboundedSender<ControlMessage>) -> ScreenLink {
        ScreenLink {
            connection: self.state().attach(client),
            screens: self.clone(),
        }
    }

    /// Where the pictures of share `id` go, `None` if it is over. The first time this starts the
    /// thread that shows them.
    pub(crate) fn open(&self, id: u64) -> Option<pw::channel::Sender<ScreenPicture>> {
        let mut state = self.state();
        let share = state.shares.get_mut(&id)?;
        let Some(started) = share.started.take() else {
            return share.pictures.clone();
        };
        let (pictures, taken) = pw::channel::channel();
        let (screens, ended) = (self.clone(), Arc::clone(&share.ended));
        let show = move || {
            if let Err(err) = show_pictures(&screens, id, started, &ended, taken) {
                warn!(error = %format!("{err:#}"), "a shared screen cannot be shown");
                ended.send_replace(true);
                screens.state().stop(id);
            }
        };
        let thread = std::thread::Builder::new().name("shared-screen".to_owned());
        if let Err(err) = thread.spawn(show) {
            warn!(error = %err, "a shared screen cannot be shown");
            return None;
        }
        share.pictures = Some(pictures.clone());
        Some(pictures)
    }
}

/// The screens of the client that is connected, until this is dropped.
pub(crate) struct ScreenLink {
    screens: Screens,
    connection: u64,
}

impl ScreenLink {
    pub(crate) fn client_sent(&self, message: &ScreenMessage) {
        match message {
            ScreenMessage::Available(available) => self.screens.state().available = *available,
            ScreenMessage::Ended { id } => self.screens.state().ended(*id),
            _ => {}
        }
    }
}

impl Drop for ScreenLink {
    fn drop(&mut self) {
        self.screens.state().detach();
        let (screens, connection) = (self.screens.clone(), self.connection);
        // Without one the server ends.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                tokio::time::sleep(GONE_AFTER).await;
                screens.state().give_up(connection);
            });
        }
    }
}

/// One shared screen, on the thread that shows it.
struct Shown {
    decoder: Decoder,
    /// Of the picture the decoder has, if it has one.
    size: Option<(u32, u32)>,
    stream: Option<ShareStream>,
    refresh_asked: bool,
}

impl Shown {
    /// Decode `picture`, and say what the client has to know of it.
    fn take(&mut self, id: u64, picture: &ScreenPicture, tell: impl Fn(ScreenMessage)) {
        let ScreenPicture { width, height, .. } = *picture;
        let decoded = self.decoder.decode(&picture.data, width, height);
        self.size = decoded.is_ok().then_some((width, height));
        match decoded {
            Ok(()) => {
                self.refresh_asked = false;
                if let Some(stream) = &self.stream {
                    stream.outdate();
                }
            }
            Err(err) => {
                if !std::mem::replace(&mut self.refresh_asked, true) {
                    debug!(error = %err, "asking for a new start of a screen's pictures");
                    tell(ScreenMessage::Refresh { id });
                }
            }
        }
        // Not before that: what this cannot keep up with is better left out by the client.
        let pts_ns = picture.pts_ns;
        tell(ScreenMessage::Arrived { id, pts_ns });
    }

    /// Send the last picture, if the app does not have it and takes one now.
    fn show(&mut self, pipewire: &PipeWire) -> Result<()> {
        let Some(size) = self.size else {
            return Ok(());
        };
        let stream = match &mut self.stream {
            Some(stream) => stream,
            none => none.insert(ShareStream::new(pipewire, NODE_NAME, size, None, false)?),
        };
        if stream.has_failed() {
            bail!("the stream failed");
        }
        let now = Instant::now();
        if stream.is_due(now, TICK) {
            let decoder = &self.decoder;
            stream.show(size, now, None, |target| match target {
                Target::Shared(mut memory) => {
                    decoder.write_bgrx(size.0, memory.bytes())?;
                    Ok(None)
                }
                Target::Vram(_) => bail!("no such memory was offered"),
            })?;
        }
        Ok(())
    }
}

/// Show what comes from `pictures` until the app needs it no more.
fn show_pictures(
    screens: &Screens,
    id: u64,
    started: oneshot::Sender<Node>,
    ended: &watch::Sender<bool>,
    pictures: pw::channel::Receiver<ScreenPicture>,
) -> Result<()> {
    let pipewire = PipeWire::connect()?;
    let shown = Rc::new(RefCell::new(Shown {
        decoder: Decoder::new()?,
        size: None,
        stream: None,
        refresh_asked: false,
    }));
    let (takes, screens) = (Rc::clone(&shown), screens.clone());
    let _pictures = pipewire.attach(pictures, move |picture| {
        let tell = |message| screens.state().tell_client(message);
        takes.borrow_mut().take(id, &picture, tell);
    });
    let mut started = Some(started);
    while !ended.is_closed() {
        if !pipewire.wait(TICK) {
            bail!("lost PipeWire");
        }
        let mut shown = shown.borrow_mut();
        shown.show(&pipewire)?;
        let node = shown.stream.as_ref().and_then(ShareStream::node);
        if let Some((node, started)) = node.and_then(|node| Some((node, started.take()?))) {
            let _ = started.send(node);
        }
        if started.is_some() && *ended.borrow() {
            // Ended before it began.
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct App {
        started: oneshot::Receiver<Node>,
        ended: watch::Receiver<bool>,
    }

    fn ask() -> (ScreenRequest, App) {
        let (started, node) = oneshot::channel();
        let (ended, end) = watch::channel(false);
        let request = ScreenRequest {
            with_pointer: true,
            started,
            ended,
        };
        let app = App {
            started: node,
            ended: end,
        };
        (request, app)
    }

    fn attach(state: &mut State) -> (u64, mpsc::UnboundedReceiver<ControlMessage>) {
        let (client, sent) = mpsc::unbounded_channel();
        (state.attach(client), sent)
    }

    fn next(sent: &mut mpsc::UnboundedReceiver<ControlMessage>) -> Option<ScreenMessage> {
        match sent.try_recv().ok()? {
            ControlMessage::Screen(message) => Some(message),
            other => panic!("{other:?}"),
        }
    }

    /// As if the first picture had come.
    fn begin(state: &mut State, id: u64) {
        let share = state.shares.get_mut(&id).unwrap();
        share.started = None;
        share.pictures = Some(pw::channel::channel().0);
    }

    #[test]
    fn the_client_is_asked_and_told_when_the_app_is_done() {
        let mut state = State::default();
        let (request, mut app) = ask();
        assert!(state.start(request).is_none());
        assert!(app.started.try_recv().is_err(), "refused without a client");

        let (_, mut sent) = attach(&mut state);
        assert_eq!(next(&mut sent), Some(ScreenMessage::Current(Vec::new())));
        let (id, _) = state.start(ask().0).unwrap();
        let with_pointer = true;
        let start = ScreenMessage::Start { id, with_pointer };
        assert_eq!(next(&mut sent), Some(start));
        state.stop(id);
        assert_eq!(next(&mut sent), Some(ScreenMessage::Stop { id }));
        state.stop(id);
        assert_eq!(next(&mut sent), None);
    }

    #[test]
    fn the_client_refuses_and_ends() {
        let mut state = State::default();
        let _client = attach(&mut state);
        let (request, mut app) = ask();
        let (id, _) = state.start(request).unwrap();
        state.ended(id);
        assert_eq!(
            app.started.try_recv().err(),
            Some(oneshot::error::TryRecvError::Closed)
        );

        let (request, app) = ask();
        let (id, _) = state.start(request).unwrap();
        begin(&mut state, id);
        state.ended(id);
        assert!(*app.ended.borrow());
    }

    #[tokio::test]
    async fn a_screen_is_there_once_the_client_says_so_and_goes_with_it() {
        let screens = Screens::default();
        let link = screens.attach(mpsc::unbounded_channel().0);
        assert!(!screens.are_available());
        link.client_sent(&ScreenMessage::Available(true));
        assert!(screens.are_available());
        drop(link);
        assert!(!screens.are_available());
        let _link = screens.attach(mpsc::unbounded_channel().0);
        assert!(!screens.are_available());
    }

    #[test]
    fn a_share_outlives_the_connection_but_not_the_question() {
        let mut state = State::default();
        let (first, _sent) = attach(&mut state);
        let (shown, app) = ask();
        let (id, _) = state.start(shown).unwrap();
        begin(&mut state, id);
        let (question, mut asking) = ask();
        state.start(question).unwrap();
        state.detach();
        assert_eq!(
            asking.started.try_recv().err(),
            Some(oneshot::error::TryRecvError::Closed)
        );
        assert!(!*app.ended.borrow());

        let (second, mut sent) = attach(&mut state);
        assert_eq!(next(&mut sent), Some(ScreenMessage::Current(vec![id])));
        state.detach();
        // The time of the first connection is over, which another came after.
        state.give_up(first);
        assert!(!*app.ended.borrow());
        state.give_up(second);
        assert!(*app.ended.borrow());
    }
}
