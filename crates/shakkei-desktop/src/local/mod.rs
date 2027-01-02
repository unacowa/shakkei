//! The client's end of the desktop services: shows the session's tray items and media players on
//! the local session bus as if local apps had them, and holds the session's requests to keep the
//! screen on. Everything is gone from the local desktop when the connection ends. What needs the
//! connection only to start, [`screen`], is asked for by itself.

mod inhibit;
mod media;
pub mod screen;
mod tray;

use std::sync::Arc;

use shakkei_proto::desktop::IdleInhibit;
use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;

/// Decodes a PNG or SVG file into straight-alpha RGBA no larger than the given side, as
/// `(width, height, pixels)`.
pub type IconDecoder = Arc<dyn Fn(&[u8], u32) -> Option<(u32, u32, Vec<u8>)> + Send + Sync>;

/// Start showing the session's desktop services locally. Send it the server's
/// [`ControlMessage::Tray`], [`ControlMessage::Media`] and [`ControlMessage::IdleInhibit`]
/// messages; what the user does goes to `to_server`. Dropping the returned sender takes
/// everything back.
pub fn spawn(
    to_server: mpsc::UnboundedSender<ControlMessage>,
    decode_icon: IconDecoder,
) -> mpsc::UnboundedSender<ControlMessage> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(run(rx, to_server, decode_icon));
    tx
}

async fn run(
    mut rx: mpsc::UnboundedReceiver<ControlMessage>,
    to_server: mpsc::UnboundedSender<ControlMessage>,
    decode_icon: IconDecoder,
) {
    let mut tray = tray::LocalTray::new(to_server.clone(), decode_icon);
    let mut inhibit = inhibit::LocalInhibit::default();
    let mut media = media::LocalMedia::new(to_server);
    while let Some(msg) = rx.recv().await {
        match msg {
            ControlMessage::Tray(msg) => tray.handle(msg).await,
            ControlMessage::Media(msg) => media.handle(msg).await,
            ControlMessage::IdleInhibit(IdleInhibit::Session(wanted)) => inhibit.set(wanted).await,
            _ => {}
        }
    }
    tray.close().await;
    inhibit.close().await;
    media.close().await;
}
