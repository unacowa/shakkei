//! Large changes sent as one H.264 picture, and bringing the reference up to date with it.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::h264;
use crate::smart_tile::encode::track::TileFidelity;
use crate::smart_tile::encode::vram_frame::fills_a_picture;
use crate::smart_tile::encode::{EncodeFrameStats, SmartTileEncoder, SmartTilePacket};
use crate::smart_tile::format::{h264_picture_size, H264_HALF_SIZE, H264_MAGIC, TILE_SIZE};
use crate::smart_tile::vram;

/// Windows with fewer pixels than this never need pictures of half the size.
const HALF_SIZE_MIN_PIXELS: u64 = 4_000_000;

/// What the pending H.264 pictures hold of a tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PictureTile {
    Absent,
    Opaque,
    /// Its colours only.
    KeepsAlpha,
}

/// What a finished picture gives back.
pub(super) struct H264Done {
    encoder: h264::Encoder,
    half_size: bool,
    yuv: vram::YuvCopy,
    result: Result<()>,
}

/// The payload of a packet whose picture is still being encoded.
pub struct PendingPicture(pub(crate) tokio::sync::oneshot::Receiver<(Vec<u8>, Instant)>);

impl PendingPicture {
    /// The payload and when it was ready, or `None` if encoding failed. The stream of packets then
    /// has a gap and can't go on. Cancel-safe.
    pub async fn wait(&mut self) -> Option<(Vec<u8>, Instant)> {
        (&mut self.0).await.ok()
    }
}

/// Changes of a large part of the window sent as H.264 pictures.
#[derive(Default)]
pub(in crate::smart_tile) struct Pictures {
    /// See [`SmartTileEncoder::set_h264`].
    pub(in crate::smart_tile) enabled: bool,
    pub(in crate::smart_tile) encoder: Option<h264::Encoder>,
    /// The encoder of the pictures of half the size, a stream of their own.
    pub(super) half_encoder: Option<h264::Encoder>,
    /// See [`SmartTileEncoder::set_slow_network`].
    slow_network: bool,
    /// The picture being encoded in the background.
    pub(super) job: Option<std::sync::mpsc::Receiver<H264Done>>,
    pending: Option<PendingPicture>,
    /// The client lacks a picture that failed in the background, or the reference lacks one that
    /// the client has. Either way they differ, and the next frame must be whole.
    pub(in crate::smart_tile) lost: bool,
    pub(super) background: bool,
    /// The last picture had half the size.
    last_half: bool,
    /// The quality of the last picture.
    quality: u8,
    /// A fast scroll is being sent in pictures of half the size.
    pub(in crate::smart_tile) in_fast_scroll: bool,
    pub(in crate::smart_tile) half_size_min_pixels: u64,
    /// See [`SmartTileEncoder::set_half_size`].
    pub(super) half_size_scroll: Option<f32>,
    /// See [`SmartTileEncoder::set_half_size`].
    pub(super) preview_after: Option<Duration>,
    /// How long the last VRAM scan took, for the log.
    pub(super) scan_took: Duration,
    /// When a picture was last sent.
    pub(super) last: Option<Instant>,
    /// The last frame went out in half the size only, and its full picture must follow.
    pub(super) detail_pending: bool,
    /// When the last VRAM frame was encoded.
    pub(super) last_vram_frame: Option<Instant>,
    /// Pixels moved and the time they took in 1/60 s, newest first.
    pub(super) recent_moves: VecDeque<(f32, f32)>,
    /// Tiles last sent in a picture whose pixels the VRAM reference lacks so far (empty for
    /// none). Every further picture repeats them, so its reconstruction has them all.
    pub(super) tiles: Vec<PictureTile>,
}

impl SmartTileEncoder {
    /// On a slow network it pays to spend a little more time on making H.264 pictures smaller.
    /// A change takes a picture without a reference, so it must not go back and forth.
    pub fn set_slow_network(&mut self, slow: bool) {
        self.pictures.slow_network = slow;
    }

    /// Send changes of a large part of a GPU window as H.264 pictures instead of tiles. They have
    /// the full size unless [`Self::set_half_size`] says otherwise.
    pub fn set_h264(&mut self, enabled: bool) {
        self.pictures.enabled = enabled;
        self.pictures.half_size_min_pixels = HALF_SIZE_MIN_PIXELS;
    }

    /// When H.264 pictures have half the size. Scrolls of `scroll` pixels in a 60th of a second,
    /// too fast to read, have it until they get slower than half of that. A large change that
    /// comes `preview_after` the last one, like another page, is first shown so; changes in a row
    /// would only be delayed by sending each twice. `None` turns either off.
    pub fn set_half_size(&mut self, scroll: Option<f32>, preview_after: Option<Duration>) {
        self.pictures.half_size_scroll = scroll;
        self.pictures.preview_after = preview_after;
    }

    /// Encode the current VRAM frame as an H.264 picture that replaces the `dirty` tiles, with
    /// half the width and height if `half_size`. In the `background`, the packet's payload is left
    /// to [`Self::take_pending_picture`].
    pub(super) fn encode_h264_picture(
        &mut self,
        dirty: impl Iterator<Item = (usize, PictureTile)>,
        quality: u8,
        half_size: bool,
        background: bool,
    ) -> Result<SmartTilePacket> {
        self.finish_h264_picture()?;
        let t_start = Instant::now();
        // Sharp text at the usual quality of 90, coarser when the network is congested.
        let qp = 22 + 90u8.saturating_sub(quality) / 3;
        // Nobody sees the colour of each pixel in something that moves (4:2:0). A picture of half
        // the size has no finer ones anyway.
        let half_chroma = !half_size;
        let size = h264_picture_size(self.width, self.height, half_size);
        let encoder = if half_size {
            &mut self.pictures.half_encoder
        } else {
            &mut self.pictures.encoder
        };
        let compact = self.pictures.slow_network;
        if encoder
            .as_ref()
            .is_none_or(|e| e.dimensions() != size || e.is_compact() != compact)
        {
            *encoder = None;
            *encoder = Some(h264::Encoder::new(size.0, size.1, compact, half_chroma)?);
        }
        self.pictures.last_half = half_size;
        self.pictures.quality = quality;
        let t_opened = Instant::now();
        self.pictures
            .tiles
            .resize(self.tiles.len(), PictureTile::Absent);
        for (tidx, kind) in dirty {
            self.pictures.tiles[tidx] = kind;
        }
        let mut payload = H264_MAGIC.to_le_bytes().to_vec();
        payload.resize(4 + self.tiles.len().div_ceil(8), 0);
        let mut dirty_tiles = 0;
        for tidx in (0..self.tiles.len()).filter(|&i| self.pictures.tiles[i] != PictureTile::Absent)
        {
            payload[4 + tidx / 8] |= 1 << (tidx % 8);
            dirty_tiles += 1;
            self.spectral_pending.remove(&tidx);
            self.tiles[tidx].last_mv_hpel = (0, 0);
            self.tiles[tidx].fidelity = if half_size {
                TileFidelity::HalfDct { scc: true }
            } else {
                TileFidelity::FullDct {
                    q: quality,
                    scc: true,
                }
            };
        }
        let len_at = payload.len();
        payload.resize(len_at + 4, 0);
        if half_size {
            payload.extend(self.pictures.tiles.chunks(8).map(|tiles| {
                let bit = |(i, &t)| u8::from(t == PictureTile::KeepsAlpha) << i;
                tiles.iter().enumerate().map(bit).sum::<u8>()
            }));
        }
        let yuv = self
            .vram_state
            .as_mut()
            .context("no VRAM frame to encode")?
            .read_cur_yuv(half_size)
            .context("failed to read the VRAM frame as YUV")?;
        let t_read = Instant::now();
        let slot = if half_size {
            &mut self.pictures.half_encoder
        } else {
            &mut self.pictures.encoder
        };
        let mut encoder = slot.take().context("no H.264 encoder")?;
        let scan_us = self.pictures.scan_took.as_micros() as u64;
        let encode = move || {
            let picture_at = payload.len();
            let encoded = yuv
                .read(|planes| encoder.encode(planes, yuv.stride, qp, &mut payload))
                .context("lost the YUV frame")
                .flatten();
            let mut picture_len = (payload.len() - picture_at) as u32;
            if half_size {
                picture_len |= H264_HALF_SIZE;
            }
            payload[len_at..len_at + 4].copy_from_slice(&picture_len.to_le_bytes());
            tracing::debug!(
                tiles = dirty_tiles,
                scan_us,
                open_us = t_opened.duration_since(t_start).as_micros() as u64,
                read_us = t_read.duration_since(t_opened).as_micros() as u64,
                x264_us = t_read.elapsed().as_micros() as u64,
                qp,
                compact,
                half_size,
                background,
                "encoded H.264 picture"
            );
            let done = H264Done {
                encoder,
                half_size,
                yuv,
                result: encoded,
            };
            (payload, done)
        };
        let payload = if background {
            let (packet_tx, packet_rx) = tokio::sync::oneshot::channel();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            std::thread::Builder::new()
                .name("h264-picture".into())
                .spawn(move || {
                    let (payload, done) = encode();
                    if done.result.is_ok() {
                        let _ = packet_tx.send((payload, Instant::now()));
                    }
                    let _ = done_tx.send(done);
                })
                .context("no thread for the picture")?;
            self.pictures.job = Some(done_rx);
            self.pictures.pending = Some(PendingPicture(packet_rx));
            Vec::new()
        } else {
            let (payload, done) = encode();
            self.take_h264_encoder(done)?;
            payload
        };
        self.last_stats = EncodeFrameStats::default();
        Ok(SmartTilePacket {
            is_keyframe: false,
            used_lossy: true,
            had_copy_rect: false,
            dirty_tiles,
            payload,
        })
    }

    /// Give back the memory that only changes of many tiles need, when there has been none for
    /// long. The next picture then goes without a reference, as the first one does.
    pub fn release_change_buffers(&mut self) {
        self.flush_h264_reference();
        self.pictures.encoder = None;
        self.pictures.half_encoder = None;
        self.scratch_packet = Vec::new();
        if let Some(vram_state) = &mut self.vram_state {
            vram_state.release_change_buffers();
        }
    }

    /// Let changes that go on for several frames be encoded in the background, so that the next
    /// frame can be scanned meanwhile. The caller must then ask for
    /// [`Self::take_pending_picture`] after each frame.
    pub fn set_background_pictures(&mut self, enabled: bool) {
        self.pictures.background = enabled;
    }

    /// The payload of the packet returned last, if it is still being encoded. It must be sent
    /// before any later packet.
    pub fn take_pending_picture(&mut self) -> Option<PendingPicture> {
        self.pictures.pending.take()
    }

    /// Wait for the picture being encoded in the background, if any, and take its encoder back.
    fn finish_h264_picture(&mut self) -> Result<()> {
        let Some(job) = self.pictures.job.take() else {
            return Ok(());
        };
        let done = job.recv().context("the picture's thread died");
        self.pictures.lost |= done.is_err();
        let done = done?;
        self.take_h264_encoder(done)
    }

    fn take_h264_encoder(&mut self, done: H264Done) -> Result<()> {
        if let Some(vram_state) = &mut self.vram_state {
            vram_state.recycle_yuv(done.yuv);
        }
        let slot = if done.half_size {
            &mut self.pictures.half_encoder
        } else {
            &mut self.pictures.encoder
        };
        *slot = Some(done.encoder);
        self.pictures.lost |= done.result.is_err();
        done.result
    }

    /// Bring the VRAM reference up to date with the H.264 pictures sent. Left until something
    /// needs the reference, so that it delays neither a picture nor the next one. If that fails,
    /// `lost` is set, and nothing may be predicted from the reference any more.
    pub(crate) fn flush_h264_reference(&mut self) {
        if let Err(e) = self.finish_h264_picture() {
            tracing::error!("H.264 picture lost: {e:#}");
        }
        let tiles = std::mem::take(&mut self.pictures.tiles);
        let half_size = self.pictures.last_half;
        let encoder = if half_size {
            &self.pictures.half_encoder
        } else {
            &self.pictures.encoder
        };
        let (Some(encoder), Some(vram_state)) = (encoder, &mut self.vram_state) else {
            return;
        };
        let (width, height) = (self.width, self.height);
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rects_of = |which: &dyn Fn(PictureTile) -> bool| -> Vec<_> {
            (0..tiles.len())
                .filter(|&i| which(tiles[i]))
                .map(|i| {
                    let x0 = (i % cols) as u32 * TILE_SIZE;
                    let y0 = (i / cols) as u32 * TILE_SIZE;
                    vram::TileRect {
                        x0,
                        y0,
                        tw: (width - x0).min(TILE_SIZE),
                        th: (height - y0).min(TILE_SIZE),
                    }
                })
                .collect()
        };
        let rects = rects_of(&|t| t != PictureTile::Absent);
        if rects.is_empty() {
            return;
        }
        let t_flush = Instant::now();
        let picture = match encoder.reconstruction() {
            Ok(picture) => picture,
            Err(e) => {
                tracing::error!("H.264 reference lost: {e:#}");
                self.pictures.lost = true;
                return;
            }
        };
        // The reference's pixels of the tiles that keep their alpha.
        let translucent = rects_of(&|t| t == PictureTile::KeepsAlpha);
        let old = if translucent.is_empty() {
            Vec::new()
        } else {
            vram_state
                .gather_refresh_tiles(&translucent, <[u8]>::to_vec)
                .unwrap_or_default()
        };
        let old_tile = |r: &vram::TileRect| {
            let at = translucent
                .iter()
                .position(|t| (t.x0, t.y0) == (r.x0, r.y0))?;
            old.get(at * 32768 + 16384..(at + 1) * 32768)
        };
        let updated = vram_state.scatter_tiles_with(&rects, |r, tile| {
            let old = old_tile(r);
            let mut upscaler =
                half_size.then(|| h264::Upscaler::new(picture, r.x0 as usize, r.tw as usize));
            for (py, row) in tile
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .take(r.th as usize)
                .enumerate()
            {
                let row = &mut row[..r.tw as usize * 4];
                if let Some(upscaler) = &mut upscaler {
                    upscaler.write_row(r.y0 as usize + py, row);
                    if let Some(old) = old {
                        h264::keep_alpha(row, &old[py * 256..]);
                    }
                    continue;
                }
                picture.write_bgra_row(r.x0 as usize, r.y0 as usize + py, row);
            }
        });
        if let Err(e) = updated {
            tracing::error!("H.264 reference lost: {e:#}");
            self.pictures.lost = true;
        }
        tracing::debug!(
            tiles = rects.len(),
            total_us = t_flush.elapsed().as_micros() as u64,
            "caught up with H.264 pictures"
        );
    }

    /// The full picture after a preview in half the size, from the same `frame`.
    pub fn encode_detail(
        &mut self,
        frame: &vram::GpuTextureFrame,
        quality: u8,
    ) -> Result<SmartTilePacket> {
        self.pictures.detail_pending = false;
        match self.encode_in_full_size(quality) {
            Ok(Some(packet)) => Ok(packet),
            Ok(None) => self.encode_gpu_texture(frame, quality),
            Err(e) => {
                self.disable_h264(&e);
                self.encode_gpu_texture(frame, quality)
            }
        }
    }

    /// Sharpen at once what a fast scroll left in half the size when it stopped. Returns `None` if
    /// it is little, or if that failed; then either `lost` is set, or it is left to be sharpened
    /// tile by tile.
    pub(super) fn sharpen_as_picture(&mut self) -> Option<SmartTilePacket> {
        let pictures = &self.pictures;
        let is_opaque = |t: &&PictureTile| **t == PictureTile::Opaque;
        let num_opaque = pictures.tiles.iter().filter(is_opaque).count();
        if !pictures.enabled
            || !pictures.last_half
            || !fills_a_picture(num_opaque, self.tiles.len())
        {
            return None;
        }
        match self.encode_in_full_size(self.pictures.quality) {
            Ok(packet) => packet,
            Err(e) => {
                self.disable_h264(&e);
                self.pictures.lost = true;
                None
            }
        }
    }

    /// The full picture of the frame that was just sent in half the size. It is still in VRAM.
    /// Returns `None` if a picture was lost.
    fn encode_in_full_size(&mut self, quality: u8) -> Result<Option<SmartTilePacket>> {
        let kinds = self.pictures.tiles.clone();
        if kinds.contains(&PictureTile::KeepsAlpha) {
            // A picture of the full size has no such tiles. The refresh sharpens them.
            self.flush_h264_reference();
            if self.pictures.lost {
                return Ok(None);
            }
        }
        let opaque = kinds
            .into_iter()
            .enumerate()
            .filter(|&(_, kind)| kind == PictureTile::Opaque);
        self.encode_h264_picture(opaque, quality, false, false)
            .map(Some)
    }

    /// Start over without H.264 after a failure: the old reconstruction may be gone.
    pub(super) fn disable_h264(&mut self, e: &anyhow::Error) {
        tracing::error!("H.264 disabled for this window: {e:#}");
        self.pictures.enabled = false;
        self.pictures.job = None;
        self.pictures.pending = None;
        self.pictures.encoder = None;
        self.pictures.half_encoder = None;
        self.pictures.tiles.clear();
        self.tiles.clear();
    }
}
