//! The pictures of the client's cameras, from the connection to [`crate::camera`].

use shakkei_codec::camera::Decoder;
use shakkei_proto::camera::{read_camera_picture, CameraMessage, CameraMode};
use shakkei_proto::ControlMessage;
use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::camera::VirtualCameras;

/// Show the pictures of camera `id` until its stream ends or no app wants them any more.
pub(super) async fn receive_camera(
    mut stream: quinn::RecvStream,
    id: u32,
    mode: CameraMode,
    cameras: VirtualCameras,
    to_client: mpsc::UnboundedSender<ControlMessage>,
) {
    if !mode.is_usable() || !cameras.is_wanted(id, mode) {
        debug!(id, "ignoring a camera that no app uses");
        return;
    }
    // Decoding takes a few milliseconds of every picture's time.
    let runtime = tokio::runtime::Handle::current();
    let received = tokio::task::spawn_blocking(move || {
        let mut decoder = Decoder::h264()?;
        let mut picture = Vec::new();
        let mut refresh_asked = false;
        while let Some((pts_ns, data)) = runtime.block_on(read_camera_picture(&mut stream))? {
            let tell = |message| {
                let _ = to_client.send(ControlMessage::Camera(message));
            };
            tell(CameraMessage::Arrived { id, pts_ns });
            match decoder.decode(&data, mode.width, mode.height, &mut picture) {
                Ok(()) => refresh_asked = false,
                Err(err) => {
                    if !std::mem::replace(&mut refresh_asked, true) {
                        debug!(error = %err, "asking for a new start of the camera's pictures");
                        tell(CameraMessage::Refresh { id });
                    }
                    continue;
                }
            }
            if !cameras.show(id, mode, &mut picture) {
                break;
            }
        }
        anyhow::Ok(())
    });
    match received.await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => debug!(error = %err, "camera stream ended"),
        Err(err) => warn!(error = %err, "camera stream failed"),
    }
}
