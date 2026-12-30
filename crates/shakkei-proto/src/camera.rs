//! The client's cameras, as cameras of the session. The client says which it has; the server
//! asks for the pictures of one while an app of the session uses it.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used
)]

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Most cameras of a client.
pub const MAX_CAMERAS: usize = 8;
/// Most sizes of a camera.
pub const MAX_CAMERA_MODES: usize = 32;
/// Longest name of a camera, in bytes.
pub const MAX_CAMERA_NAME_BYTES: usize = 128;
/// Largest side of a camera's picture.
pub const MAX_CAMERA_SIDE: u32 = 1920;
pub const MAX_CAMERA_FPS: u32 = 60;
/// Largest encoded picture.
pub const MAX_CAMERA_PICTURE_BYTES: usize = 4 * 1024 * 1024;

/// How the names of the session's cameras begin, which are not to be forwarded in turn.
pub const VIRTUAL_CAMERA_PREFIX: &str = "shakkei-camera-";

/// A size a camera offers, with the pictures per second it takes at it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraMode {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl CameraMode {
    /// Whether both sides can handle it. Four pixels share a colour, and rows of colours that are
    /// a multiple of four long need no padding in any app.
    pub fn is_usable(&self) -> bool {
        let side = 16..=MAX_CAMERA_SIDE;
        side.contains(&self.width)
            && side.contains(&self.height)
            && self.width.is_multiple_of(8)
            && self.height.is_multiple_of(2)
            && (1..=MAX_CAMERA_FPS).contains(&self.fps)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Camera {
    /// Chosen by the client.
    pub id: u32,
    pub name: String,
    /// The preferred one first.
    pub modes: Vec<CameraMode>,
}

/// What the client and the server say about cameras.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraMessage {
    /// Client -> Server: every camera there is, sent again when one comes or goes.
    List(Vec<Camera>),
    /// Server -> Client: open the camera and send its pictures on a stream
    /// (see [`crate::StreamHeader::Camera`]), or change to another mode.
    Start { id: u32, mode: CameraMode },
    /// Server -> Client: close the camera.
    Stop { id: u32 },
    /// Server -> Client: a picture could not be decoded; make the next one stand on its own.
    Refresh { id: u32 },
    /// Server -> Client: a picture arrived.
    Arrived { id: u32, pts_ns: u64 },
}

/// The usable part of a peer's list: at most [`MAX_CAMERAS`] with a mode each, and no id twice.
pub fn sanitize_cameras(cameras: Vec<Camera>) -> Vec<Camera> {
    let mut usable: Vec<Camera> = Vec::new();
    for mut camera in cameras {
        camera.modes.retain(CameraMode::is_usable);
        camera.modes.truncate(MAX_CAMERA_MODES);
        camera.name.retain(|c| !c.is_control());
        let end = camera.name.floor_char_boundary(MAX_CAMERA_NAME_BYTES);
        camera.name.truncate(end);
        if usable.len() < MAX_CAMERAS
            && !camera.modes.is_empty()
            && usable.iter().all(|c| c.id != camera.id)
        {
            usable.push(camera);
        }
    }
    usable
}

/// Write an encoded picture and when it was taken.
pub async fn write_camera_picture<W: AsyncWrite + Unpin>(
    writer: &mut W,
    pts_ns: u64,
    picture: &[u8],
) -> Result<()> {
    if picture.len() > MAX_CAMERA_PICTURE_BYTES {
        bail!("camera picture too large: {}", picture.len());
    }
    let len = u32::try_from(picture.len()).context("camera picture length overflow")?;
    writer.write_u64(pts_ns).await?;
    writer.write_u32(len).await?;
    writer.write_all(picture).await?;
    Ok(())
}

/// Read what [`write_camera_picture`] wrote (`None` on clean EOF).
pub async fn read_camera_picture<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(u64, Vec<u8>)>> {
    let pts_ns = match reader.read_u64().await {
        Ok(pts_ns) => pts_ns,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let len = reader.read_u32().await? as usize;
    if len > MAX_CAMERA_PICTURE_BYTES {
        bail!("camera picture too large: {len}");
    }
    let mut picture = vec![0; len];
    reader.read_exact(&mut picture).await?;
    Ok(Some((pts_ns, picture)))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    const HD: CameraMode = CameraMode {
        width: 1280,
        height: 720,
        fps: 30,
    };

    fn camera(id: u32, modes: Vec<CameraMode>) -> Camera {
        Camera {
            id,
            name: "Camera".into(),
            modes,
        }
    }

    #[test]
    fn a_list_from_a_peer_is_cut_to_what_is_usable() {
        let odd = [
            (0, 720, 30),
            (1284, 720, 30),
            (1280, 721, 30),
            (4096, 2160, 30),
            (1280, 720, 0),
            (1280, 720, 1000),
        ];
        let odd = odd.map(|(width, height, fps)| CameraMode { width, height, fps });
        let mut modes = odd.to_vec();
        modes.extend([HD; 100]);
        let mut first = camera(1, modes);
        first.name = format!("a\0b\n{}", "カ".repeat(100));
        let mut list = vec![first, camera(1, vec![HD]), camera(2, odd.to_vec())];
        list.extend((3..100).map(|id| camera(id, vec![HD])));

        let list = sanitize_cameras(list);
        assert_eq!(list[0].modes, [HD; MAX_CAMERA_MODES]);
        assert!(list[0].name.starts_with("abカ"));
        assert!(list[0].name.len() <= MAX_CAMERA_NAME_BYTES);
        let ids: Vec<u32> = list.iter().map(|c| c.id).collect();
        assert_eq!(ids, [1, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[tokio::test]
    async fn pictures_round_trip_up_to_the_largest() {
        let mut wire = Vec::new();
        write_camera_picture(&mut wire, 7, b"one").await.unwrap();
        write_camera_picture(&mut wire, 8, b"").await.unwrap();
        let mut reader = wire.as_slice();
        let read = read_camera_picture(&mut reader).await.unwrap();
        assert_eq!(read, Some((7, b"one".to_vec())));
        let read = read_camera_picture(&mut reader).await.unwrap();
        assert_eq!(read, Some((8, Vec::new())));
        assert_eq!(read_camera_picture(&mut reader).await.unwrap(), None);

        let large = vec![0; MAX_CAMERA_PICTURE_BYTES + 1];
        assert!(write_camera_picture(&mut wire, 0, &large).await.is_err());
        let mut lying = [0; 12];
        lying[8..].fill(0xff);
        assert!(read_camera_picture(&mut lying.as_slice()).await.is_err());
    }

    #[tokio::test]
    async fn messages_and_the_stream_header_round_trip() {
        for message in [
            CameraMessage::List(vec![camera(3, vec![HD])]),
            CameraMessage::Start { id: 3, mode: HD },
            CameraMessage::Stop { id: 3 },
            CameraMessage::Refresh { id: 3 },
            CameraMessage::Arrived { id: 3, pts_ns: 9 },
        ] {
            let message = crate::ControlMessage::Camera(message);
            let mut wire = Vec::new();
            crate::write_control_message(&mut wire, &message)
                .await
                .unwrap();
            let read = crate::read_control_message(&mut wire.as_slice()).await;
            assert_eq!(read.unwrap(), Some(message));
        }
        let header = crate::StreamHeader::Camera { id: 3, mode: HD };
        let mut wire = Vec::new();
        crate::write_stream_header(&mut wire, &header)
            .await
            .unwrap();
        let read = crate::read_stream_header(&mut wire.as_slice()).await;
        assert_eq!(read.unwrap(), header);
    }
}
