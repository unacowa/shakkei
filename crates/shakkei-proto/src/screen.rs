//! The client's whole screen, for apps of the session that ask to share one. The client asks its
//! own desktop, which lets the user pick and stop it, and sends the pictures.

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

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::camera::{read_camera_picture, write_camera_picture};

/// Longest side of a picture.
pub const MAX_SCREEN_SIDE: u32 = 3840;
/// As many as calls show.
pub const MAX_SCREEN_FPS: u32 = 30;

/// What the client and the server say about shared screens. The server numbers them, and uses no
/// number twice as long as it runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScreenMessage {
    /// Server -> Client: the shares there are, before anything else on a connection. The client
    /// goes on with those it still has, ends its others, and answers [`Self::Ended`] for the rest.
    Current(Vec<u64>),
    /// Client -> Server: whether there is a screen to ask for. Until it says so, there is none.
    Available(bool),
    /// Server -> Client: ask the user for a screen and send its pictures on a stream (see
    /// [`crate::StreamHeader::Screen`]).
    Start {
        id: u64,
        /// The pictures show the pointer.
        with_pointer: bool,
    },
    /// Server -> Client: nobody looks any more.
    Stop { id: u64 },
    /// Server -> Client: a picture could not be decoded; send one that stands on its own.
    Refresh { id: u64 },
    /// Server -> Client: a picture was decoded, or given up.
    Arrived { id: u64, pts_ns: u64 },
    /// Client -> Server: the user refused or ended it, or there is no way to share a screen.
    Ended { id: u64 },
}

/// An encoded picture of a screen. Its size changes with the screen's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenPicture {
    pub width: u32,
    pub height: u32,
    /// When it was taken.
    pub pts_ns: u64,
    pub data: Vec<u8>,
}

/// Whether both sides can handle pictures of this size. Four pixels share a colour.
fn is_usable(width: u32, height: u32) -> bool {
    let usable = |side: u32| (16..=MAX_SCREEN_SIDE).contains(&side) && side.is_multiple_of(2);
    usable(width) && usable(height)
}

pub async fn write_screen_picture<W: AsyncWrite + Unpin>(
    writer: &mut W,
    picture: &ScreenPicture,
) -> Result<()> {
    let (width, height) = (picture.width, picture.height);
    if !is_usable(width, height) {
        bail!("cannot send pictures of {width}x{height}");
    }
    writer.write_u32(width).await?;
    writer.write_u32(height).await?;
    write_camera_picture(writer, picture.pts_ns, &picture.data).await
}

/// Read what [`write_screen_picture`] wrote (`None` on clean EOF).
pub async fn read_screen_picture<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<ScreenPicture>> {
    let width = match reader.read_u32().await {
        Ok(width) => width,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let height = reader.read_u32().await?;
    if !is_usable(width, height) {
        bail!("unusable size of a screen: {width}x{height}");
    }
    let picture = read_camera_picture(reader).await?;
    Ok(picture.map(|(pts_ns, data)| ScreenPicture {
        width,
        height,
        pts_ns,
        data,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn pictures_round_trip_in_usable_sizes() {
        let picture = |width, height| ScreenPicture {
            width,
            height,
            pts_ns: 7,
            data: b"data".to_vec(),
        };
        let mut wire = Vec::new();
        for sent in [picture(3840, 2160), picture(16, 3840)] {
            write_screen_picture(&mut wire, &sent).await.unwrap();
        }
        let mut reader = wire.as_slice();
        for sent in [picture(3840, 2160), picture(16, 3840)] {
            let read = read_screen_picture(&mut reader).await.unwrap();
            assert_eq!(read, Some(sent));
        }
        assert_eq!(read_screen_picture(&mut reader).await.unwrap(), None);

        for (width, height) in [(0, 100), (101, 100), (100, 3842), (u32::MAX, 100)] {
            let odd = picture(width, height);
            assert!(write_screen_picture(&mut Vec::new(), &odd).await.is_err());
            let mut wire = [width.to_be_bytes(), height.to_be_bytes()].concat();
            wire.extend([0; 12]);
            assert!(read_screen_picture(&mut wire.as_slice()).await.is_err());
        }
    }

    #[tokio::test]
    async fn messages_and_the_stream_header_round_trip() {
        for message in [
            ScreenMessage::Current(vec![1, u64::MAX]),
            ScreenMessage::Available(true),
            ScreenMessage::Start {
                id: 3,
                with_pointer: true,
            },
            ScreenMessage::Stop { id: 3 },
            ScreenMessage::Refresh { id: 3 },
            ScreenMessage::Arrived { id: 3, pts_ns: 9 },
            ScreenMessage::Ended { id: 3 },
        ] {
            let message = crate::ControlMessage::Screen(message);
            let mut wire = Vec::new();
            crate::write_control_message(&mut wire, &message)
                .await
                .unwrap();
            let read = crate::read_control_message(&mut wire.as_slice()).await;
            assert_eq!(read.unwrap(), Some(message));
        }
        let header = crate::StreamHeader::Screen { id: 3 };
        let mut wire = Vec::new();
        crate::write_stream_header(&mut wire, &header)
            .await
            .unwrap();
        let read = crate::read_stream_header(&mut wire.as_slice()).await;
        assert_eq!(read.unwrap(), header);
    }
}
