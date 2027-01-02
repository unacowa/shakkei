//! H.264 pictures inside `SmartTile` packets, for changes too large for tiles.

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
#[derive(Clone, Copy)]
struct RawPlanes {
    data: [*const u8; 3],
    stride: [c_int; 3],
    half_chroma: c_int,
    chroma_step: c_int,
}

impl RawPlanes {
    const EMPTY: Self = Self {
        data: [std::ptr::null(); 3],
        stride: [0; 3],
        half_chroma: 0,
        chroma_step: 0,
    };
}

/// A decoded picture, borrowed from the codec that made it.
#[derive(Clone, Copy)]
pub(crate) struct Picture<'a> {
    planes: [&'a [u8]; 3],
    stride: [usize; 3],
    width: usize,
    height: usize,
    /// Four pixels share a colour (4:2:0).
    half_chroma: bool,
    /// From one value of a chroma plane to the next.
    chroma_step: usize,
}

impl Picture<'_> {
    /// # Safety
    /// Each plane must hold `height` rows of `width` values, `stride` apart, for the lifetime, or
    /// half as many of half as many for `half_chroma`. Those of chroma are `chroma_step` apart.
    unsafe fn from_raw(raw: &RawPlanes, width: usize, height: usize) -> Result<Self> {
        // Negative strides, of pictures stored upside down, become 0 and are refused.
        let stride = raw.stride.map(|s| usize::try_from(s).unwrap_or(0));
        let half_chroma = raw.half_chroma != 0;
        let chroma_step = usize::try_from(raw.chroma_step).unwrap_or(0).max(1);
        // Rows, and bytes from the first value of a row to the end of the last.
        let size = |i: usize| match i {
            0 => (height, width),
            _ if half_chroma => (
                height.div_ceil(2),
                (width.div_ceil(2) - 1) * chroma_step + 1,
            ),
            _ => (height, (width - 1) * chroma_step + 1),
        };
        if (0..3).any(|i| raw.data[i].is_null() || size(i).0 == 0 || stride[i] < size(i).1) {
            bail!("H.264 picture has no pixels");
        }
        // SAFETY: guaranteed by the caller.
        let planes = std::array::from_fn(|i| unsafe {
            std::slice::from_raw_parts(raw.data[i], stride[i] * (size(i).0 - 1) + size(i).1)
        });
        Ok(Self {
            planes,
            stride,
            width,
            height,
            half_chroma,
            chroma_step,
        })
    }

    pub(crate) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Convert the pixels from `(x, y)` on to fill `out`, a row of opaque BGRA pixels. Client and
    /// server must agree on every bit: the result is the reference for later tiles.
    pub(crate) fn write_bgra_row(&self, x: usize, y: usize, out: &mut [u8]) {
        if self.half_chroma {
            for (i, out) in out.chunks_mut(256).enumerate() {
                self.write_bgra_row_of_half_chroma(x + i * 64, y, out);
            }
            return;
        }
        let px = out.len() / 4;
        let row = |i: usize| {
            let start = y * self.stride[i] + x;
            &self.planes[i][start..start + px]
        };
        Self::convert(row(0), row(1), row(2), out);
    }

    /// At most 64 pixels from an even `x` on.
    fn write_bgra_row_of_half_chroma(&self, x: usize, y: usize, out: &mut [u8]) {
        let px = out.len() / 4;
        let chroma = |i: usize| {
            let start = y / 2 * self.stride[i] + x / 2 * self.chroma_step;
            let values = &self.planes[i][start..];
            let mut twice = [0; 64];
            let pairs = twice.as_chunks_mut::<2>().0;
            if self.chroma_step == 1 {
                for (pair, &v) in pairs.iter_mut().zip(values) {
                    *pair = [v; 2];
                }
            } else {
                // The last value of a plane has none of the other chroma behind it.
                let (values, last) = values.as_chunks::<2>();
                if let (Some(pair), Some(&v)) = (pairs.get_mut(values.len()), last.first()) {
                    *pair = [v; 2];
                }
                for (pair, v) in pairs.iter_mut().zip(values) {
                    *pair = [v[0]; 2];
                }
            }
            twice
        };
        let start = y * self.stride[0] + x;
        let luma = &self.planes[0][start..start + px];
        Self::convert(luma, &chroma(1), &chroma(2), out);
    }

    fn convert(luma: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
        let out = out.as_chunks_mut::<4>().0;
        for (((o, &y), &cb), &cr) in out.iter_mut().zip(luma).zip(cb).zip(cr) {
            let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
            #[expect(clippy::cast_sign_loss, reason = "clamped to a byte first")]
            let clamp = |v: i32| v.clamp(0, 255) as u8;
            *o = [
                clamp(y + ((121_609 * cb + 32_768) >> 16)),
                clamp(y - ((12_276 * cb + 30_679 * cr + 32_768) >> 16)),
                clamp(y + ((103_206 * cr + 32_768) >> 16)),
                255,
            ];
        }
    }
}

/// Doubles a picture of half the size, row by row from the top. Like `write_bgra_row`, it must give
/// the same bits on both sides.
pub(crate) struct Upscaler<'a> {
    picture: Picture<'a>,
    /// First column of the picture in `rows`, whose first pixel repeats the one after it at the
    /// left edge.
    first: usize,
    /// The rows around the current one, and which they are.
    rows: [(usize, Vec<u8>); 2],
    mixed: Vec<u16>,
}

impl<'a> Upscaler<'a> {
    /// For columns `x..x + px` of the doubled picture; `x` must be even.
    pub(crate) fn new(picture: Picture<'a>, x: usize, px: usize) -> Self {
        let bytes = (px.div_ceil(2) + 2) * 4;
        Self {
            picture,
            first: x / 2,
            rows: std::array::from_fn(|_| (usize::MAX, vec![0; bytes])),
            mixed: vec![0; bytes],
        }
    }

    fn load(&mut self, slot: usize, y: usize) {
        let (at, row) = &mut self.rows[slot];
        *at = y;
        let px = row.len() / 4;
        let left = usize::from(self.first == 0);
        let start = self.first + left - 1;
        let n = (px - left).min(self.picture.width - start);
        self.picture
            .write_bgra_row(start, y, &mut row[left * 4..(left + n) * 4]);
        if left == 1 {
            row.copy_within(4..8, 0);
        }
        for i in left + n..px {
            row.copy_within((i - 1) * 4..i * 4, i * 4);
        }
    }

    /// Fill `out` with BGRA pixels of row `y`, blending each with its three nearest neighbours.
    pub(crate) fn write_row(&mut self, y: usize, out: &mut [u8]) {
        let near = y / 2;
        let far = if y.is_multiple_of(2) {
            near.saturating_sub(1)
        } else {
            (near + 1).min(self.picture.height - 1)
        };
        let slot = |rows: &[(usize, Vec<u8>); 2], y| rows.iter().position(|r| r.0 == y);
        let n = slot(&self.rows, near).unwrap_or_else(|| {
            let free = usize::from(self.rows[0].0 == far);
            self.load(free, near);
            free
        });
        let f = slot(&self.rows, far).unwrap_or_else(|| {
            self.load(1 - n, far);
            1 - n
        });
        let (near, far) = (&self.rows[n].1, &self.rows[f].1);
        for ((m, &n), &f) in self.mixed.iter_mut().zip(near).zip(far) {
            *m = 3 * n as u16 + f as u16;
        }
        let (left, mid, right) = (&self.mixed[..], &self.mixed[4..], &self.mixed[8..]);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "`mixed` is at most 4 * 255, so this is at most 255"
        )]
        let mix = |a: u16, b: u16| ((3 * a + b + 8) >> 4) as u8;
        let pairs = left.as_chunks::<4>().0.iter();
        let pairs = pairs
            .zip(mid.as_chunks::<4>().0)
            .zip(right.as_chunks::<4>().0);
        let (whole, rest) = out.as_chunks_mut::<8>();
        for (o, ((l, m), r)) in whole.iter_mut().zip(pairs) {
            for c in 0..4 {
                o[c] = mix(m[c], l[c]);
                o[4 + c] = mix(m[c], r[c]);
            }
        }
        let i = whole.len() * 4;
        for (c, o) in rest.iter_mut().enumerate() {
            *o = mix(mid[i + c], left[i + c]);
        }
    }
}

/// Give the BGRA pixels of `row` the alpha of `old`, and no colour above it, as they are
/// premultiplied.
pub(crate) fn keep_alpha(row: &mut [u8], old: &[u8]) {
    for (px, old) in row
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(old.as_chunks::<4>().0)
    {
        let a = old[3];
        *px = [px[0].min(a), px[1].min(a), px[2].min(a), a];
    }
}

fn threads() -> c_int {
    const MOST: c_int = 8;
    std::thread::available_parallelism().map_or(1, |n| {
        c_int::try_from(n.get()).map_or(MOST, |n| n.min(MOST))
    })
}

#[repr(C)]
struct RawDecoder {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn shakkei_h264_dec_open(threads: c_int, jpeg: c_int) -> *mut RawDecoder;
    fn shakkei_h264_dec_close(dec: *mut RawDecoder);
    fn shakkei_h264_dec_decode(
        dec: *mut RawDecoder,
        data: *const u8,
        size: c_int,
        width: c_int,
        height: c_int,
        out: *mut RawPlanes,
    ) -> c_int;
}

pub(crate) struct Decoder {
    raw: *mut RawDecoder,
    last: RawPlanes,
    size: (usize, usize),
}

// SAFETY: the decoder is only used through `&mut self`, and libavcodec allows moving a context
// between threads.
unsafe impl Send for Decoder {}

impl Decoder {
    pub(crate) fn new() -> Result<Self> {
        // SAFETY: plain call; the result is checked.
        let dec = unsafe { shakkei_h264_dec_open(threads(), 0) };
        if dec.is_null() {
            bail!("libavcodec has no usable H.264 decoder");
        }
        Ok(Self {
            raw: dec,
            last: RawPlanes::EMPTY,
            size: (0, 0),
        })
    }

    pub(crate) fn decode(&mut self, data: &[u8], width: u32, height: u32) -> Result<Picture<'_>> {
        self.last = RawPlanes::EMPTY;
        self.size = (width as usize, height as usize);
        let int = |n| c_int::try_from(n).context("H.264 picture too large");
        let size = int(data.len())?;
        let (columns, rows) = (int(self.size.0)?, int(self.size.1)?);
        let last = &mut self.last;
        // SAFETY: `data` holds `size` bytes, and the shim checks the picture's dimensions.
        let ret =
            unsafe { shakkei_h264_dec_decode(self.raw, data.as_ptr(), size, columns, rows, last) };
        if ret < 0 {
            self.last = RawPlanes::EMPTY;
            bail!("H.264 picture could not be decoded ({ret})");
        }
        self.last()
    }

    /// What the last call of `decode` returned.
    pub(crate) fn last(&self) -> Result<Picture<'_>> {
        // SAFETY: the planes live until the next `decode`, which needs `&mut self`.
        unsafe { Picture::from_raw(&self.last, self.size.0, self.size.1) }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: opened in `new`, closed once.
        unsafe { shakkei_h264_dec_close(self.raw) }
    }
}

#[cfg(feature = "gpu-encoder")]
pub(crate) use encoder::Encoder;

#[cfg(feature = "gpu-encoder")]
mod encoder {
    use super::*;

    #[repr(C)]
    struct RawEncoder {
        _opaque: [u8; 0],
    }

    unsafe extern "C" {
        fn shakkei_h264_enc_open(
            width: c_int,
            height: c_int,
            threads: c_int,
            compact: c_int,
            half_chroma: c_int,
        ) -> *mut RawEncoder;
        fn shakkei_h264_enc_close(enc: *mut RawEncoder);
        fn shakkei_h264_enc_encode(
            enc: *mut RawEncoder,
            yuv: *const u8,
            stride: c_int,
            qp: c_int,
            out: *mut *const u8,
            recon: *mut RawPlanes,
        ) -> c_int;
    }

    pub(crate) struct Encoder {
        raw: *mut RawEncoder,
        width: u32,
        height: u32,
        /// Entropy coding with CABAC instead of CAVLC.
        compact: bool,
        half_chroma: bool,
        recon: RawPlanes,
    }

    // SAFETY: the encoder is only used through `&mut self` (its pictures through `&self`), and
    // x264 allows moving an encoder between threads.
    unsafe impl Send for Encoder {}

    impl Encoder {
        /// `compact` pictures are smaller, but take longer on both sides the larger they are.
        /// With `half_chroma`, four pixels share a colour, and both sizes must be even.
        pub(crate) fn new(
            width: u32,
            height: u32,
            compact: bool,
            half_chroma: bool,
        ) -> Result<Self> {
            let int = |n| c_int::try_from(n).context("H.264 picture too large");
            let (columns, rows) = (int(width)?, int(height)?);
            // SAFETY: plain call; the result is checked.
            let raw = unsafe {
                shakkei_h264_enc_open(
                    columns,
                    rows,
                    threads(),
                    c_int::from(compact),
                    c_int::from(half_chroma),
                )
            };
            if raw.is_null() {
                bail!("x264 cannot encode {width}x{height}");
            }
            Ok(Self {
                raw,
                width,
                height,
                compact,
                half_chroma,
                recon: RawPlanes::EMPTY,
            })
        }

        pub(crate) fn is_compact(&self) -> bool {
            self.compact
        }

        pub(crate) fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        /// Append the picture `yuv` to `out`: a plane of `stride * height` bytes, then two more, or
        /// two of half the stride and height with `half_chroma`.
        pub(crate) fn encode(
            &mut self,
            yuv: &[u8],
            stride: usize,
            qp: u8,
            out: &mut Vec<u8>,
        ) -> Result<()> {
            if stride < self.width as usize || yuv.len() < self.min_len(stride) {
                bail!("YUV picture is smaller than {}x{}", self.width, self.height);
            }
            let row = c_int::try_from(stride).context("H.264 picture too large")?;
            self.recon = RawPlanes::EMPTY;
            let mut data = std::ptr::null();
            // SAFETY: `yuv` was checked to hold the three planes, which x264 only reads.
            let size = unsafe {
                shakkei_h264_enc_encode(
                    self.raw,
                    yuv.as_ptr(),
                    row,
                    c_int::from(qp),
                    &mut data,
                    &mut self.recon,
                )
            };
            let len = usize::try_from(size).unwrap_or(0);
            if len == 0 || data.is_null() {
                bail!("x264 failed to encode a picture ({size})");
            }
            // SAFETY: x264 lays out the picture's NAL units back to back, `len` bytes in all.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(data, len) });
            Ok(())
        }

        fn min_len(&self, stride: usize) -> usize {
            let luma = stride * self.height as usize;
            if self.half_chroma {
                luma + luma / 2
            } else {
                luma * 3
            }
        }

        /// The last picture as the decoder shows it.
        pub(crate) fn reconstruction(&self) -> Result<Picture<'_>> {
            // SAFETY: x264 keeps the planes until the next `encode`, which needs `&mut self`.
            unsafe { Picture::from_raw(&self.recon, self.width as usize, self.height as usize) }
        }
    }

    impl Drop for Encoder {
        fn drop(&mut self) {
            // SAFETY: opened in `new`, closed once.
            unsafe { shakkei_h264_enc_close(self.raw) }
        }
    }
}

#[cfg(all(test, feature = "gpu-encoder"))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "small numbers chosen by the tests"
)]
mod tests {
    use super::Encoder;

    #[test]
    fn pictures_shrink_with_their_quantizer() {
        const SIZE: usize = 256;
        // Detail that moves from picture to picture, so that each has something to encode.
        let picture = |n: usize| -> Vec<u8> {
            (0..SIZE * SIZE * 3)
                .map(|i| {
                    ((i + n * 7) as u32)
                        .wrapping_mul(2_654_435_761)
                        .to_be_bytes()[0]
                        / 2
                })
                .collect()
        };
        let mut encoder = Encoder::new(SIZE as u32, SIZE as u32, false, false).unwrap();
        let mut size = |n, qp| {
            let mut out = Vec::new();
            encoder.encode(&picture(n), SIZE, qp, &mut out).unwrap();
            out.len()
        };
        size(0, 22);
        let sizes: Vec<usize> = [22, 28, 34, 40, 44]
            .into_iter()
            .enumerate()
            .map(|(n, qp)| size(n + 1, qp))
            .collect();
        assert!(sizes.windows(2).all(|s| s[1] < s[0]), "{sizes:?}");
        // Going back takes effect at once, too.
        assert!(size(9, 22) > sizes[1]);
    }
}
