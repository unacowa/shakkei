//! Packets that hold an H.264 picture.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::smart_tile::decode::SmartTileDecoder;
use crate::smart_tile::format::{h264_picture_size, H264_HALF_SIZE, TILE_SIZE};
use crate::{h264, pool};

impl SmartTileDecoder {
    /// Decode an H.264 picture and take over the tiles listed in front of it.
    /// Returns the damage and what follows the picture in `payload`.
    pub(super) fn decode_h264_picture<'a>(
        &mut self,
        width: u32,
        height: u32,
        payload: &'a [u8],
    ) -> Result<(Vec<(i32, i32, i32, i32)>, &'a [u8])> {
        let t_start = Instant::now();
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let max_tiles = cols * height.div_ceil(TILE_SIZE) as usize;
        if (width, height) != (self.width, self.height) || self.bgra.is_empty() {
            bail!("H.264 picture of {width}x{height} without a keyframe of that size");
        }
        let (listed, data) = payload
            .split_at_checked(max_tiles.div_ceil(8))
            .context("H.264 picture without its tile list")?;
        let (len, data) = data
            .split_first_chunk()
            .context("H.264 picture without its length")?;
        let len = u32::from_le_bytes(*len);
        let half_size = len & H264_HALF_SIZE != 0;
        let (alpha_kept, data) = data
            .split_at_checked(if half_size { listed.len() } else { 0 })
            .context("H.264 picture without its second tile list")?;
        let (data, rest) = data
            .split_at_checked((len & !H264_HALF_SIZE) as usize)
            .context("H.264 picture is cut off")?;
        let is_listed = |tidx: usize| (listed[tidx / 8] >> (tidx % 8)) & 1 == 1;
        let keeps_alpha = |tidx: usize| (alpha_kept[tidx / 8] >> (tidx % 8)) & 1 == 1;
        let decoder = if half_size {
            &mut self.h264_half
        } else {
            &mut self.h264
        };
        if decoder.is_none() {
            *decoder = Some(h264::Decoder::new()?);
        }
        let (columns, rows) = h264_picture_size(width, height, half_size);
        let picture = decoder.as_mut().unwrap().decode(data, columns, rows)?;
        let t_decoded = Instant::now();

        self.old.unshare(&mut self.bgra, (width, height), |tidx| {
            is_listed(tidx) && !(half_size && keeps_alpha(tidx))
        });
        let bgra = Arc::make_mut(&mut self.bgra);
        let stride = width as usize * 4;
        let (is_listed, keeps_alpha) = (&is_listed, &keeps_alpha);
        let jobs = bgra
            .chunks_mut(stride * TILE_SIZE as usize)
            .enumerate()
            .map(|(ty, band)| {
                move || {
                    if half_size {
                        // Neighbouring tiles share their rows.
                        let mut tx = 0;
                        while tx < cols {
                            let first = tx;
                            while tx < cols && is_listed(ty * cols + tx) {
                                tx += 1;
                            }
                            if tx > first {
                                let x = first * TILE_SIZE as usize;
                                let end = (tx * TILE_SIZE as usize).min(width as usize);
                                let mut upscaler = h264::Upscaler::new(picture, x, end - x);
                                let kept: Vec<_> = (first..tx)
                                    .filter(|&tx| keeps_alpha(ty * cols + tx))
                                    .map(|tx| {
                                        let start = tx * TILE_SIZE as usize;
                                        let end = (start + TILE_SIZE as usize).min(end);
                                        start * 4..end * 4
                                    })
                                    .collect();
                                let mut old = Vec::new();
                                for (py, row) in band.chunks_exact_mut(stride).enumerate() {
                                    let y = ty * TILE_SIZE as usize + py;
                                    old.clear();
                                    for r in &kept {
                                        old.extend_from_slice(&row[r.clone()]);
                                    }
                                    upscaler.write_row(y, &mut row[x * 4..end * 4]);
                                    let mut old = &old[..];
                                    for r in &kept {
                                        h264::keep_alpha(&mut row[r.clone()], old);
                                        old = &old[r.len()..];
                                    }
                                }
                            }
                            tx += 1;
                        }
                        return;
                    }
                    for (py, row) in band.chunks_exact_mut(stride).enumerate() {
                        for (tx, px) in row.chunks_mut(TILE_SIZE as usize * 4).enumerate() {
                            if is_listed(ty * cols + tx) {
                                let (x, y) = (tx * TILE_SIZE as usize, ty * TILE_SIZE as usize);
                                picture.write_bgra_row(x, y + py, px);
                            }
                        }
                    }
                }
            })
            .collect();
        pool::par_run_scoped(jobs);

        let mut damage = Vec::new();
        for tidx in (0..max_tiles).filter(|&i| is_listed(i)) {
            self.old.tile_changed(tidx);
            self.spectral_cache.remove(&tidx);
            let old_scale = std::mem::take(&mut self.tile_video_scale[tidx]);
            let (x0, y0) = (
                (tidx % cols) as u32 * TILE_SIZE,
                (tidx / cols) as u32 * TILE_SIZE,
            );
            // Filtering across the edges of lossy tiles ends with them.
            let margin = if old_scale > 0 { 4 } else { 0 };
            let (l, t) = (x0.saturating_sub(margin), y0.saturating_sub(margin));
            let r = (x0 + TILE_SIZE + margin).min(width);
            let b = (y0 + TILE_SIZE + margin).min(height);
            damage.push((l as i32, t as i32, (r - l) as i32, (b - t) as i32));
        }
        tracing::debug!(
            tiles = damage.len(),
            decompress_us = t_decoded.duration_since(t_start).as_micros() as u64,
            tiles_us = t_decoded.elapsed().as_micros() as u64,
            "decoded SmartTile tiles"
        );
        Ok((damage, rest))
    }
}
