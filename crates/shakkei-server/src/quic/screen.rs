//! The pictures of the client's screen, from the connection to [`crate::screen`].

use shakkei_proto::screen::read_screen_picture;
use tracing::debug;

use crate::screen::Screens;

/// Pass on the pictures of share `id` until its stream ends.
pub(super) async fn receive_screen(mut stream: quinn::RecvStream, id: u64, screens: Screens) {
    let Some(pictures) = screens.open(id) else {
        debug!(id, "ignoring a screen that no app wants");
        return;
    };
    loop {
        let picture = match read_screen_picture(&mut stream).await {
            Ok(Some(picture)) => picture,
            Ok(None) => return,
            Err(err) => {
                debug!(error = %err, "the pictures of a screen ended");
                return;
            }
        };
        // The client waits for the word that they arrived, so few are on their way.
        if pictures.send(picture).is_err() {
            return;
        }
    }
}
