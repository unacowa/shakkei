//! Shared screens between the connection, the desktop's portal and [`crate::screen`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::Result;
use futures_util::StreamExt;
use shakkei_desktop::local::screen::ScreenPortal;
use shakkei_proto::screen::{write_screen_picture, ScreenMessage, ScreenPicture};
use shakkei_proto::{config, write_stream_header, ControlMessage, StreamHeader};
use tokio::sync::{mpsc, oneshot};
use tracing::{info, warn};

use crate::screen::ScreenCapture;

/// The screens this program shares. They outlive a connection, so that the user need not agree to
/// each again after the next.
#[derive(Clone, Default)]
pub(crate) struct Screens(Arc<Mutex<State>>);

#[derive(Default)]
struct State {
    server: Option<Server>,
    shares: HashMap<u64, Share>,
}

#[derive(Clone)]
struct Server {
    conn: quinn::Connection,
    messages: mpsc::UnboundedSender<ControlMessage>,
}

impl Server {
    /// Say whether the user's desktop can share a screen. It may take a while to start.
    async fn tell_available(self) {
        let available = async {
            let portal = ScreenPortal::connect().await?;
            let available = portal.has_screens().await;
            portal.close().await;
            available
        };
        let available = tokio::select! {
            _ = self.conn.closed() => return,
            available = available => available,
        };
        let available = available.unwrap_or_else(|err| {
            info!(error = %format!("{err:#}"), "no screen can be shared");
            false
        });
        let message = ScreenMessage::Available(available);
        let _ = self.messages.send(ControlMessage::Screen(message));
    }

    fn tell_ended(&self, id: u64) {
        let message = ScreenMessage::Ended { id };
        let _ = self.messages.send(ControlMessage::Screen(message));
    }
}

/// Dropping it ends the share, or takes back the question.
struct Share {
    _stop: oneshot::Sender<()>,
    /// Once the user has agreed.
    capture: Option<ScreenCapture>,
}

impl State {
    /// Send the pictures of share `id` on the connection there is.
    fn resume(&self, id: u64) {
        let capture = self
            .shares
            .get(&id)
            .and_then(|share| share.capture.as_ref());
        if let (Some(server), Some(capture)) = (&self.server, capture) {
            let pictures = capture.resume();
            tokio::spawn(send_pictures(server.conn.clone(), id, pictures));
        }
    }

    fn capture(&self, id: u64) -> Option<&ScreenCapture> {
        self.shares.get(&id)?.capture.as_ref()
    }
}

impl Screens {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Serve the server at the other end of `conn`.
    pub(super) fn attach(
        &self,
        conn: quinn::Connection,
        messages: mpsc::UnboundedSender<ControlMessage>,
    ) -> ScreenLink {
        self.state().server = Some(Server { conn, messages });
        ScreenLink(self.clone())
    }

    fn start(&self, id: u64, with_pointer: bool) {
        let (stop, stopped) = oneshot::channel();
        let share = Share {
            _stop: stop,
            capture: None,
        };
        self.state().shares.insert(id, share);
        let screens = self.clone();
        tokio::spawn(async move {
            match screens.share(id, with_pointer, stopped).await {
                Ok(why) => info!(why, "the screen is not shared any more"),
                Err(err) => {
                    warn!(error = %format!("{err:#}"), "the screen cannot be shared");
                }
            }
            let mut state = screens.state();
            // Not if the server ended it.
            if let (Some(_), Some(server)) = (state.shares.remove(&id), &state.server) {
                server.tell_ended(id);
            }
        });
    }

    /// Ask the user, and share until someone ends it. Returns who did.
    async fn share(
        &self,
        id: u64,
        with_pointer: bool,
        mut stopped: oneshot::Receiver<()>,
    ) -> Result<&'static str> {
        let portal = ScreenPortal::connect().await?;
        let shared = async {
            let Some((screen, mut ended)) = portal.ask(with_pointer).await? else {
                return Ok("the user refused");
            };
            let side = config::get().client.max_screen_side;
            let (capture, no_more) = ScreenCapture::start(screen, side)?;
            {
                let mut state = self.state();
                if let Some(share) = state.shares.get_mut(&id) {
                    share.capture = Some(capture);
                }
                state.resume(id);
            }
            info!("sharing the screen");
            tokio::select! {
                _ = ended.next() => Ok("the user ended it"),
                _ = no_more => Ok("there are no more pictures of it"),
            }
        };
        let end = tokio::select! {
            _ = &mut stopped => Ok("the app is done"),
            end = shared => end,
        };
        // That takes back the question, or what shows that the screen is shared.
        portal.close().await;
        end
    }
}

/// The shared screens of a connection, which wait for the next one when this is dropped.
pub(super) struct ScreenLink(Screens);

impl ScreenLink {
    pub(super) fn handle(&self, message: ScreenMessage) {
        let mut state = self.0.state();
        match message {
            ScreenMessage::Current(ids) => {
                if let Some(server) = &state.server {
                    if config::get().client.share_screen {
                        tokio::spawn(server.clone().tell_available());
                    }
                }
                state.shares.retain(|id, _| ids.contains(id));
                for id in ids {
                    if state.shares.contains_key(&id) {
                        state.resume(id);
                    } else if let Some(server) = &state.server {
                        server.tell_ended(id);
                    }
                }
            }
            ScreenMessage::Start { id, with_pointer } => {
                if config::get().client.share_screen {
                    drop(state);
                    self.0.start(id, with_pointer);
                } else {
                    warn!("an app asked for the screen, which the settings do not allow");
                    if let Some(server) = &state.server {
                        server.tell_ended(id);
                    }
                }
            }
            ScreenMessage::Stop { id } => {
                state.shares.remove(&id);
            }
            ScreenMessage::Refresh { id } => {
                if let Some(capture) = state.capture(id) {
                    capture.refresh();
                }
            }
            ScreenMessage::Arrived { id, pts_ns } => {
                if let Some(capture) = state.capture(id) {
                    capture.arrived(pts_ns);
                }
            }
            ScreenMessage::Available(_) | ScreenMessage::Ended { .. } => {}
        }
    }
}

impl Drop for ScreenLink {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.server = None;
        // The server has taken back the questions the user has not answered.
        state.shares.retain(|_, share| share.capture.is_some());
        for capture in state.shares.values().filter_map(|s| s.capture.as_ref()) {
            capture.pause();
        }
    }
}

async fn send_pictures(
    conn: quinn::Connection,
    id: u64,
    mut pictures: mpsc::UnboundedReceiver<ScreenPicture>,
) {
    let sent = async {
        let mut stream = conn.open_uni().await?;
        // As a camera's: after the microphone and the control stream, but before copied files.
        let _ = stream.set_priority(10);
        write_stream_header(&mut stream, &StreamHeader::Screen { id }).await?;
        while let Some(picture) = pictures.recv().await {
            write_screen_picture(&mut stream, &picture).await?;
        }
        let _ = stream.finish();
        anyhow::Ok(())
    };
    if let Err(err) = sent.await {
        info!(error = %err, "the pictures of the screen are not sent any more");
    }
}
