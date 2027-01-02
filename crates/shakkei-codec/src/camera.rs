//! The pictures of cameras: from what a camera gives to H.264 and back.
//!
//! Between the two they are I420, planes without padding whose colours are BT.601 in the limited
//! range, as most cameras and the apps that use them take for granted.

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

use std::ffi::c_int;

use anyhow::{bail, Context, Result};

#[repr(C)]
struct RawPlanes {
    data: [*const u8; 3],
    stride: [c_int; 3],
    half_columns: c_int,
    half_rows: c_int,
    full_range: c_int,
}

#[repr(C)]
struct RawDecoder {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn shakkei_h264_dec_open(threads: c_int, jpeg: c_int) -> *mut RawDecoder;
    fn shakkei_h264_dec_close(dec: *mut RawDecoder);
    fn shakkei_camera_dec_decode(
        dec: *mut RawDecoder,
        data: *const u8,
        size: c_int,
        width: c_int,
        height: c_int,
        out: *mut RawPlanes,
    ) -> c_int;
}

/// Bytes of an I420 picture.
pub fn i420_len(width: u32, height: u32) -> usize {
    let luma = width as usize * height as usize;
    luma + luma / 2
}

fn int(n: usize) -> Result<c_int> {
    c_int::try_from(n).context("camera picture too large")
}

/// The planes of an I420 picture.
pub(crate) fn split_i420(picture: &mut [u8], width: usize, height: usize) -> [&mut [u8]; 3] {
    let (luma, chroma) = picture.split_at_mut(width * height);
    let (cb, cr) = chroma.split_at_mut(width * height / 4);
    [luma, cb, cr]
}

/// From the full to the limited range.
fn limit_luma(v: u8) -> u8 {
    (16 + ((u16::from(v) * 220) >> 8)).to_le_bytes()[0]
}

fn limit_chroma(v: u8) -> u8 {
    ((u16::from(v) * 225 + 4112) >> 8).to_le_bytes()[0]
}

fn average(a: u8, b: u8) -> u8 {
    a.midpoint(b)
}

/// Decodes H.264, or the JPEG pictures of cameras.
pub struct Decoder(*mut RawDecoder);

// SAFETY: the decoder is only used through `&mut self`, and libavcodec allows moving a context
// between threads.
unsafe impl Send for Decoder {}

impl Decoder {
    pub fn h264() -> Result<Self> {
        Self::open(false)
    }

    pub fn jpeg() -> Result<Self> {
        Self::open(true)
    }

    fn open(jpeg: bool) -> Result<Self> {
        // SAFETY: plain call; the result is checked.
        let dec = unsafe { shakkei_h264_dec_open(1, c_int::from(jpeg)) };
        if dec.is_null() {
            bail!("libavcodec has no usable decoder for cameras");
        }
        Ok(Self(dec))
    }

    /// Decode one picture of exactly this size, both sides even, into `out` as I420.
    pub fn decode(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let mut raw = RawPlanes {
            data: [std::ptr::null(); 3],
            stride: [0; 3],
            half_columns: 0,
            half_rows: 0,
            full_range: 0,
        };
        let (width, height) = (width as usize, height as usize);
        let (size, columns, rows) = (int(data.len())?, int(width)?, int(height)?);
        // SAFETY: `data` holds `size` bytes, and the shim checks the picture's dimensions.
        let ret = unsafe {
            shakkei_camera_dec_decode(self.0, data.as_ptr(), size, columns, rows, &mut raw)
        };
        if ret < 0 {
            bail!("camera picture could not be decoded ({ret})");
        }
        let chroma_width = width >> raw.half_columns;
        let chroma_height = height >> raw.half_rows;
        let sizes = [
            (width, height),
            (chroma_width, chroma_height),
            (chroma_width, chroma_height),
        ];
        // Negative strides, of pictures stored upside down, become 0 and are refused.
        let stride = raw.stride.map(|s| usize::try_from(s).unwrap_or(0));
        if (0..3).any(|i| raw.data[i].is_null() || sizes[i].1 == 0 || stride[i] < sizes[i].0) {
            bail!("camera picture has no pixels");
        }
        // SAFETY: each plane holds its rows, `stride` apart, until the next `decode`, which needs
        // `&mut self`.
        let planes: [&[u8]; 3] = std::array::from_fn(|i| unsafe {
            std::slice::from_raw_parts(raw.data[i], stride[i] * (sizes[i].1 - 1) + sizes[i].0)
        });
        let row = |i: usize, y: usize| &planes[i][y * stride[i]..][..sizes[i].0];

        out.resize(width * height * 3 / 2, 0);
        let [luma, cb, cr] = split_i420(out, width, height);
        let limit = raw.full_range != 0;
        for (y, out) in luma.chunks_exact_mut(width).enumerate() {
            let row = row(0, y);
            if limit {
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = limit_luma(v);
                }
            } else {
                out.copy_from_slice(row);
            }
        }
        for (i, plane) in [(1, cb), (2, cr)] {
            for (y, out) in plane.chunks_exact_mut(width / 2).enumerate() {
                if raw.half_rows != 0 {
                    out.copy_from_slice(&row(i, y)[..width / 2]);
                } else {
                    let (above, below) = (row(i, 2 * y), row(i, 2 * y + 1));
                    if raw.half_columns != 0 {
                        for ((o, &a), &b) in out.iter_mut().zip(above).zip(below) {
                            *o = average(a, b);
                        }
                    } else {
                        let pairs = above.as_chunks::<2>().0.iter();
                        for ((o, a), b) in out.iter_mut().zip(pairs).zip(below.as_chunks::<2>().0) {
                            *o = average(average(a[0], a[1]), average(b[0], b[1]));
                        }
                    }
                }
                if limit {
                    out.iter_mut().for_each(|v| *v = limit_chroma(*v));
                }
            }
        }
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: opened in `open`, closed once.
        unsafe { shakkei_h264_dec_close(self.0) }
    }
}

/// Convert a YUY2 picture, whose rows are `stride` bytes apart, to I420.
pub fn yuy2_to_i420(
    data: &[u8],
    stride: usize,
    width: u32,
    height: u32,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (width, height) = (width as usize, height as usize);
    if width == 0 || height == 0 || stride < width * 2 {
        bail!("YUY2 rows are shorter than the picture");
    }
    if data.len() < stride * (height - 1) + width * 2 {
        bail!("YUY2 picture is cut off");
    }
    out.resize(width * height * 3 / 2, 0);
    let [luma, cb, cr] = split_i420(out, width, height);
    let row = |y: usize| data[y * stride..][..width * 2].as_chunks::<4>().0;
    for (y, out) in luma.chunks_exact_mut(width).enumerate() {
        for (o, px) in out.as_chunks_mut::<2>().0.iter_mut().zip(row(y)) {
            *o = [px[0], px[2]];
        }
    }
    let chroma = cb
        .chunks_exact_mut(width / 2)
        .zip(cr.chunks_exact_mut(width / 2));
    for (y, (cb, cr)) in chroma.enumerate() {
        let rows = row(2 * y).iter().zip(row(2 * y + 1));
        for ((cb, cr), (a, b)) in cb.iter_mut().zip(cr).zip(rows) {
            *cb = average(a[1], b[1]);
            *cr = average(a[3], b[3]);
        }
    }
    Ok(())
}

#[cfg(feature = "h264-encoder")]
pub use encoder::Encoder;

#[cfg(feature = "h264-encoder")]
mod encoder {
    use super::*;

    #[repr(C)]
    struct RawEncoder {
        _opaque: [u8; 0],
    }

    unsafe extern "C" {
        fn shakkei_stream_enc_open(
            width: c_int,
            height: c_int,
            fps: c_int,
            kbps: c_int,
            screen: c_int,
        ) -> *mut RawEncoder;
        fn shakkei_h264_enc_close(enc: *mut RawEncoder);
        fn shakkei_stream_enc_encode(
            enc: *mut RawEncoder,
            yuv: *const u8,
            key: c_int,
            out: *mut *const u8,
        ) -> c_int;
    }

    /// Encodes the I420 pictures of a camera, or of a screen, to H.264.
    pub struct Encoder {
        raw: *mut RawEncoder,
        len: usize,
    }

    // SAFETY: the encoder is only used through `&mut self`, and x264 allows moving an encoder
    // between threads.
    unsafe impl Send for Encoder {}

    impl Encoder {
        /// Both sides must be even.
        pub fn new(width: u32, height: u32, fps: u32) -> Result<Self> {
            Self::open(width, height, fps, false)
        }

        /// For the pictures of [`crate::screen`].
        pub(crate) fn of_screen(width: u32, height: u32, fps: u32) -> Result<Self> {
            Self::open(width, height, fps, true)
        }

        fn open(width: u32, height: u32, fps: u32, screen: bool) -> Result<Self> {
            // At most 3.6 Mbit/s for 1280x720 at 30 pictures per second.
            let pixels = u64::from(width) * u64::from(height) * u64::from(fps);
            let kbps = c_int::try_from(pixels * 13 / 100_000).context("picture too large")?;
            let (columns, rows) = (int(width as usize)?, int(height as usize)?);
            let (fps, screen) = (int(fps as usize)?, c_int::from(screen));
            // SAFETY: plain call; the result is checked.
            let raw = unsafe { shakkei_stream_enc_open(columns, rows, fps, kbps.max(300), screen) };
            if raw.is_null() {
                bail!("x264 cannot encode {width}x{height}");
            }
            Ok(Self {
                raw,
                len: i420_len(width, height),
            })
        }

        /// Encode a picture, which decodes without the ones before it if `key`.
        pub fn encode(&mut self, i420: &[u8], key: bool) -> Result<&[u8]> {
            if i420.len() != self.len {
                bail!("picture to encode has the wrong size");
            }
            let mut data = std::ptr::null();
            // SAFETY: `i420` holds the three planes, which x264 only reads.
            let size = unsafe {
                shakkei_stream_enc_encode(self.raw, i420.as_ptr(), c_int::from(key), &mut data)
            };
            let len = usize::try_from(size).unwrap_or(0);
            if len == 0 || data.is_null() {
                bail!("x264 failed to encode a picture ({size})");
            }
            // SAFETY: x264 lays out the picture's NAL units back to back, `len` bytes in all, and
            // keeps them until the next `encode`, which needs `&mut self`.
            Ok(unsafe { std::slice::from_raw_parts(data, len) })
        }
    }

    impl Drop for Encoder {
        fn drop(&mut self) {
            // SAFETY: opened in `new`, closed once.
            unsafe { shakkei_h264_enc_close(self.raw) }
        }
    }
}

#[cfg(all(test, feature = "h264-encoder"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "small numbers chosen by the tests"
)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 48;

    fn near(a: u8, b: u8, by: u8) -> bool {
        a.abs_diff(b) <= by
    }

    /// A bright left half and a dark right one, of two colours.
    fn yuy2(stride: usize) -> Vec<u8> {
        let mut data = vec![0; stride * H];
        for row in data.chunks_exact_mut(stride) {
            for (x, px) in row[..W * 2].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *px = if x < W / 4 {
                    [200, 90, 201, 160]
                } else {
                    [50, 170, 51, 100]
                };
            }
        }
        data
    }

    #[test]
    fn yuy2_becomes_i420_whatever_its_stride() {
        let (mut tight, mut padded) = (Vec::new(), Vec::new());
        yuy2_to_i420(&yuy2(W * 2), W * 2, W as u32, H as u32, &mut tight).unwrap();
        yuy2_to_i420(&yuy2(150), 150, W as u32, H as u32, &mut padded).unwrap();
        assert_eq!(tight, padded);
        assert_eq!(tight.len(), i420_len(W as u32, H as u32));
        assert_eq!(tight[..2], [200, 201]);
        assert_eq!(tight[W - 2..W], [50, 51]);
        let (cb, cr) = (W * H, W * H * 5 / 4);
        assert_eq!([tight[cb], tight[cb + W / 2 - 1]], [90, 170]);
        assert_eq!([tight[cr], tight[cr + W / 2 - 1]], [160, 100]);

        // A picture that is cut off, or whose rows are.
        let data = yuy2(W * 2);
        assert!(yuy2_to_i420(&data[1..], W * 2, W as u32, H as u32, &mut tight).is_err());
        assert!(yuy2_to_i420(&data, W, W as u32, H as u32, &mut tight).is_err());
    }

    #[test]
    fn full_range_becomes_limited() {
        assert_eq!([0, 128, 255].map(limit_luma), [16, 126, 235]);
        assert_eq!([0, 128, 255].map(limit_chroma), [16, 128, 240]);
    }

    /// Red on the left, blue on the right, with half the columns of colours (4:2:2).
    #[test]
    fn jpeg_becomes_i420() {
        let jpeg = include_bytes!("camera_test.jpg");
        let mut out = Vec::new();
        let mut decoder = Decoder::jpeg().unwrap();
        decoder.decode(jpeg, W as u32, H as u32, &mut out).unwrap();
        let (cb, cr) = (W * H, W * H * 5 / 4);
        let at = |x: usize| {
            let row = H / 2;
            [
                out[row * W + x],
                out[cb + row / 2 * W / 2 + x / 2],
                out[cr + row / 2 * W / 2 + x / 2],
            ]
        };
        // BT.601 in the limited range.
        for (x, expected) in [(8, [81, 90, 240]), (W - 8, [41, 240, 110])] {
            let got = at(x);
            assert!(
                got.iter().zip(expected).all(|(&a, b)| near(a, b, 3)),
                "{got:?} at {x}, not {expected:?}"
            );
        }
        assert!(decoder.decode(jpeg, 32, 32, &mut out).is_err());
        assert!(decoder
            .decode(&jpeg[..99], W as u32, H as u32, &mut out)
            .is_err());
        // It goes on after pictures it could not decode.
        decoder.decode(jpeg, W as u32, H as u32, &mut out).unwrap();
    }

    #[test]
    fn a_picture_survives_the_trip_and_a_new_decoder_can_join() {
        let mut picture = Vec::new();
        yuy2_to_i420(&yuy2(W * 2), W * 2, W as u32, H as u32, &mut picture).unwrap();
        let mut encoder = Encoder::new(W as u32, H as u32, 30).unwrap();
        let mut decoder = Decoder::h264().unwrap();
        let mut out = Vec::new();
        for _ in 0..3 {
            let data = encoder.encode(&picture, false).unwrap();
            decoder.decode(data, W as u32, H as u32, &mut out).unwrap();
            assert_eq!(out.len(), picture.len());
            assert!(out.iter().zip(&picture).all(|(&a, &b)| near(a, b, 12)));
        }
        let mut late = Decoder::h264().unwrap();
        let data = encoder.encode(&picture, false).unwrap();
        assert!(late.decode(data, W as u32, H as u32, &mut out).is_err());
        let data = encoder.encode(&picture, true).unwrap();
        late.decode(data, W as u32, H as u32, &mut out).unwrap();
        assert!(late.decode(data, W as u32, 32, &mut out).is_err());
        assert!(encoder.encode(&picture[1..], false).is_err());
    }
}
