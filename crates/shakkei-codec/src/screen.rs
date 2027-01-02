//! The pictures of a whole screen: from BGRx to H.264 and back.
//!
//! Between the two they are I420, with the colours of the pictures of windows: BT.709 in the full
//! range. Four pixels share a colour, as in every call.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::multiple_unsafe_ops_per_block,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use anyhow::{bail, Context, Result};

use crate::h264;

#[cfg(feature = "h264-encoder")]
pub use sending::{Encoder, Shrinker};

/// Decodes the pictures of a screen, and keeps the last one.
pub struct Decoder(h264::Decoder);

impl Decoder {
    pub fn new() -> Result<Self> {
        Ok(Self(h264::Decoder::new()?))
    }

    /// Decode a picture of exactly this size. If that fails there is no last one.
    pub fn decode(&mut self, data: &[u8], width: u32, height: u32) -> Result<()> {
        self.0.decode(data, width, height).map(|_| ())
    }

    /// Put the last picture into `out`, rows of BGRx without gaps.
    pub fn write_bgrx(&self, width: u32, out: &mut [u8]) -> Result<()> {
        let picture = self.0.last()?;
        let row = (width as usize).checked_mul(4).context("no such picture")?;
        if picture.size() != (width as usize, out.len() / row.max(1)) {
            bail!("the last picture has another size");
        }
        for (y, row) in out.chunks_exact_mut(row).enumerate() {
            picture.write_bgra_row(0, y, row);
        }
        Ok(())
    }
}

#[cfg(feature = "h264-encoder")]
mod sending {
    use super::*;
    use crate::camera::{self, i420_len, split_i420};
    use crate::downscale::BoxDownscaler;

    /// Encodes I420 pictures of a screen to H.264.
    pub struct Encoder(camera::Encoder);

    impl Encoder {
        /// Both sides must be even.
        pub fn new(width: u32, height: u32, fps: u32) -> Result<Self> {
            camera::Encoder::of_screen(width, height, fps).map(Self)
        }

        /// Encode a picture, which decodes without the ones before it if `key`.
        pub fn encode(&mut self, i420: &[u8], key: bool) -> Result<&[u8]> {
            self.0.encode(i420, key)
        }
    }

    /// Makes what is encoded of the pictures a screen gives: I420, and no larger than wanted.
    #[derive(Default)]
    pub struct Shrinker {
        scaler: BoxDownscaler,
        /// The picture without what does not belong to it, and the smaller one.
        rows: Vec<u8>,
        small: Vec<u8>,
    }

    impl Shrinker {
        /// The size a picture of `size` is sent in, if neither side may be longer than `side`.
        pub fn fit((width, height): (u32, u32), side: u32) -> (u32, u32) {
            let longer = width.max(height);
            if longer <= side {
                return (width & !1, height & !1);
            }
            let fit = |len: u32| {
                let len = (u64::from(len) * u64::from(side)).div_ceil(u64::from(longer));
                u32::try_from(len).unwrap_or(side) & !1
            };
            (fit(width).max(2), fit(height).max(2))
        }

        /// Convert a picture of BGRx, whose rows are `stride` bytes apart, to one of the size
        /// `to` that [`Self::fit`] gave.
        pub fn convert(
            &mut self,
            bgrx: &[u8],
            stride: usize,
            (width, height): (u32, u32),
            to: (u32, u32),
            out: &mut Vec<u8>,
        ) -> Result<()> {
            // The last one of an odd number of rows or columns is left out.
            let from = (width & !1, height & !1);
            let (row, rows) = (from.0 as usize * 4, from.1 as usize);
            if rows == 0 || row == 0 || to.0 < 2 || to.1 < 2 || to.0 > from.0 || to.1 > from.1 {
                bail!("cannot make {to:?} of {width}x{height}");
            }
            if stride < row || bgrx.len() < stride * (rows - 1) + row {
                bail!("the picture of the screen is cut off");
            }
            if to == from {
                to_i420(bgrx, stride, to, out);
                return Ok(());
            }
            let bgrx = if stride == row {
                &bgrx[..row * rows]
            } else {
                self.rows.clear();
                let each = bgrx.chunks(stride).take(rows);
                each.for_each(|line| self.rows.extend_from_slice(&line[..row]));
                &self.rows
            };
            let stride = to.0 as usize * 4;
            self.small.resize(stride * to.1 as usize, 0);
            self.scaler.downscale(bgrx, from, &mut self.small, to);
            to_i420(&self.small, stride, to, out);
            Ok(())
        }
    }

    fn to_i420(bgrx: &[u8], stride: usize, size: (u32, u32), out: &mut Vec<u8>) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            unsafe { to_i420_avx2(bgrx, stride, size, out) };
            return;
        }
        to_i420_any(bgrx, stride, size, out);
    }

    /// [`to_i420_any`] compiled for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn to_i420_avx2(bgrx: &[u8], stride: usize, size: (u32, u32), out: &mut Vec<u8>) {
        to_i420_any(bgrx, stride, size, out);
    }

    /// Both sides of `size` are even.
    #[inline(always)]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the weights of each sum to one, so what they give of bytes is a byte"
    )]
    fn to_i420_any(bgrx: &[u8], stride: usize, (width, height): (u32, u32), out: &mut Vec<u8>) {
        out.resize(i420_len(width, height), 0);
        let (width, height) = (width as usize, height as usize);
        let [luma, cb, cr] = split_i420(out, width, height);
        let row = |y: usize| bgrx[y * stride..][..width * 4].as_chunks::<4>().0;
        // In 1/65536.
        for (y, out) in luma.chunks_exact_mut(width).enumerate() {
            for (o, px) in out.iter_mut().zip(row(y)) {
                let [b, g, r, _] = px.map(i32::from);
                *o = ((4_732 * b + 46_871 * g + 13_933 * r + 32_768) >> 16) as u8;
            }
        }
        let chroma = cb
            .chunks_exact_mut(width / 2)
            .zip(cr.chunks_exact_mut(width / 2));
        for (y, (cb, cr)) in chroma.enumerate() {
            let above = row(2 * y).as_chunks::<2>().0.iter();
            let pixels = above.zip(row(2 * y + 1).as_chunks::<2>().0);
            for ((cb, cr), ([p, q], [s, t])) in cb.iter_mut().zip(cr).zip(pixels) {
                let sum = |c: usize| {
                    i32::from(p[c]) + i32::from(q[c]) + i32::from(s[c]) + i32::from(t[c])
                };
                let (b, g, r) = (sum(0), sum(1), sum(2));
                // Of four pixels, and 128 in the middle; the largest would be 256.
                const HALF: i32 = (128 << 18) + (1 << 17);
                let blue = (32_768 * b - 25_259 * g - 7_509 * r + HALF) >> 18;
                let red = (32_768 * r - 29_763 * g - 3_005 * b + HALF) >> 18;
                (*cb, *cr) = (blue.min(255) as u8, red.min(255) as u8);
            }
        }
    }
}

#[cfg(test)]
#[cfg(feature = "h264-encoder")]
mod tests {
    use super::*;

    /// Large fields of pure and mixed colours, whose rows are `gap` bytes further apart than they
    /// are long.
    fn fields((width, height): (u32, u32), gap: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..height {
            for x in 0..width {
                out.extend_from_slice(&colour(x * 4 / width + y * 2 / height * 4));
            }
            out.extend(std::iter::repeat_n(99, gap));
        }
        out
    }

    fn colour(field: u32) -> [u8; 4] {
        let colours = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [0, 0, 0],
            [200, 100, 10],
            [30, 30, 200],
            [128, 128, 128],
        ];
        let [b, g, r] = colours[field as usize];
        [b, g, r, 255]
    }

    fn there_and_back(from: (u32, u32), gap: usize, side: u32) -> ((u32, u32), Vec<u8>) {
        let to = Shrinker::fit(from, side);
        let mut i420 = Vec::new();
        let stride = from.0 as usize * 4 + gap;
        Shrinker::default()
            .convert(&fields(from, gap), stride, from, to, &mut i420)
            .unwrap();
        let mut encoder = Encoder::new(to.0, to.1, 30).unwrap();
        let mut decoder = Decoder::new().unwrap();
        let mut out = vec![0; (to.0 * to.1 * 4) as usize];
        assert!(decoder.write_bgrx(to.0, &mut out).is_err(), "nothing yet");
        let data = encoder.encode(&i420, false).unwrap();
        decoder.decode(data, to.0, to.1).unwrap();
        decoder.write_bgrx(to.0, &mut out).unwrap();
        assert!(decoder.write_bgrx(to.0 * 2, &mut out).is_err());
        assert!(decoder.decode(data, to.0, to.1 + 2).is_err());
        (to, out)
    }

    #[test]
    fn colours_survive_the_trip_in_every_size() {
        for (from, gap, side) in [
            ((320, 200), 0, 320),
            ((321, 201), 12, 400),
            ((320, 200), 0, 200),
            ((321, 201), 8, 214),
            ((200, 320), 0, 180),
        ] {
            let (to, out) = there_and_back(from, gap, side);
            for field in 0..8 {
                // The middle of each.
                let x = (2 * (field % 4) + 1) * to.0 / 8;
                let y = (2 * (field / 4) + 1) * to.1 / 4;
                let got = &out[((y * to.0 + x) * 4) as usize..][..3];
                let expected = colour(field);
                assert!(
                    got.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 4),
                    "{got:?} instead of {expected:?} in {to:?}"
                );
            }
        }
    }

    #[test]
    fn pictures_keep_their_shape_within_the_limit() {
        let fit = Shrinker::fit;
        assert_eq!(fit((1920, 1200), 2560), (1920, 1200));
        assert_eq!(fit((3840, 2160), 2560), (2560, 1440));
        assert_eq!(fit((2160, 3840), 2560), (1440, 2560));
        assert_eq!(fit((1367, 769), 2560), (1366, 768));
        assert_eq!(fit((5000, 1), 2560), (2560, 2));
    }

    #[test]
    fn what_is_no_picture_is_refused() {
        let convert = |bytes: usize, stride, from, to| {
            let (mut shrinker, mut out) = (Shrinker::default(), Vec::new());
            shrinker.convert(&vec![0; bytes], stride, from, to, &mut out)
        };
        assert!(convert(64, 16, (4, 4), (4, 4)).is_ok());
        assert!(convert(63, 16, (4, 4), (4, 4)).is_err());
        assert!(convert(64, 8, (4, 4), (4, 4)).is_err());
        assert!(convert(64, 16, (4, 4), (8, 4)).is_err());
        assert!(convert(0, 0, (0, 0), (0, 0)).is_err());
    }
}
