//! Cameras between the connection and [`crate::camera`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use shakkei_proto::camera::{write_camera_picture, CameraMessage, CameraMode};
use shakkei_proto::{config, write_stream_header, ControlMessage, StreamHeader};
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::camera::{CameraCapture, CameraPicture, CameraWatch, LocalCamera};

/// The cameras of this computer, each open only while the server asks for its pictures. Without
/// the setting the server learns of none and gets none.
pub(super) struct Cameras {
    conn: quinn::Connection,
    known: Arc<Mutex<Vec<LocalCamera>>>,
    watch: Option<CameraWatch>,
    open: HashMap<u32, (CameraCapture, tokio::task::JoinHandle<()>)>,
    /// The last thread that had each camera open, which the next one waits for.
    threads: HashMap<u32, std::thread::JoinHandle<()>>,
}

impl Cameras {
    pub(super) fn new(
        conn: quinn::Connection,
        to_server: mpsc::UnboundedSender<ControlMessage>,
    ) -> Self {
        let known: Arc<Mutex<Vec<LocalCamera>>> = Arc::default();
        let listed = Arc::clone(&known);
        let watch = config::get().client.camera.then(|| {
            CameraWatch::start(move |cameras| {
                let list = cameras.iter().map(|c| c.camera.clone()).collect();
                *listed.lock().unwrap_or_else(PoisonError::into_inner) = cameras;
                let _ = to_server.send(ControlMessage::Camera(CameraMessage::List(list)));
            })
        });
        let watch = watch.and_then(|watch| {
            watch
                .inspect_err(|err| warn!(error = %err, "cameras are not forwarded"))
                .ok()
        });
        Self {
            conn,
            known,
            watch,
            open: HashMap::new(),
            threads: HashMap::new(),
        }
    }

    pub(super) fn handle(&mut self, message: CameraMessage) {
        match message {
            CameraMessage::Start { id, mode } => self.start(id, mode),
            CameraMessage::Stop { id } => self.stop(id),
            CameraMessage::Refresh { id } => {
                if let Some((capture, _)) = self.open.get(&id) {
                    capture.refresh();
                }
            }
            CameraMessage::Arrived { id, pts_ns } => {
                if let Some((capture, _)) = self.open.get(&id) {
                    capture.arrived(pts_ns);
                }
            }
            CameraMessage::List(_) => {}
        }
    }

    fn start(&mut self, id: u32, mode: CameraMode) {
        self.stop(id);
        if self.watch.is_none() {
            warn!("the server asked for a camera, which the settings do not allow");
            return;
        }
        let known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(camera) = known.iter().find(|c| c.camera.id == id) else {
            // It was just unplugged.
            return;
        };
        match CameraCapture::start(camera, mode, self.threads.remove(&id)) {
            Ok((capture, pictures, thread)) => {
                let task = tokio::spawn(send_pictures(self.conn.clone(), id, mode, pictures));
                self.open.insert(id, (capture, task));
                self.threads.insert(id, thread);
                info!(
                    name = camera.camera.name,
                    ?mode,
                    "camera opened for a remote app"
                );
            }
            Err(err) => warn!(error = %err, "camera could not be opened"),
        }
    }

    fn stop(&mut self, id: u32) {
        if let Some((_, task)) = self.open.remove(&id) {
            task.abort();
            info!("camera closed");
        }
    }
}

impl Drop for Cameras {
    fn drop(&mut self) {
        for (_, task) in self.open.values() {
            task.abort();
        }
    }
}

async fn send_pictures(
    conn: quinn::Connection,
    id: u32,
    mode: CameraMode,
    mut pictures: mpsc::UnboundedReceiver<CameraPicture>,
) {
    let sent = async {
        let mut stream = conn.open_uni().await?;
        // After the microphone and the control stream, but before copied files.
        let _ = stream.set_priority(10);
        write_stream_header(&mut stream, &StreamHeader::Camera { id, mode }).await?;
        while let Some(picture) = pictures.recv().await {
            write_camera_picture(&mut stream, picture.pts_ns, &picture.data).await?;
        }
        let _ = stream.finish();
        anyhow::Ok(())
    };
    if let Err(err) = sent.await {
        warn!(error = %err, "camera pictures are not sent");
    }
}
