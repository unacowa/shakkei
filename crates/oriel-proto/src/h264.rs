//! H.264 4:4:4 pictures inside `SmartTile` packets, for changes too large for tiles.

use std::ffi::c_int;

use anyhow::{bail, Context, Result};

#[repr(C)]
#[derive(Clone, Copy)]
struct RawPlanes {
    data: [*const u8; 3],
    stride: [c_int; 3],
}

impl RawPlanes {
    const EMPTY: Self = Self {
        data: [std::ptr::null(); 3],
        stride: [0; 3],
    };
}

/// A decoded picture, borrowed from the codec that made it.
#[derive(Clone, Copy)]
pub(crate) struct Picture<'a> {
    planes: [&'a [u8]; 3],
    stride: [usize; 3],
    width: usize,
    height: usize,
}

impl Picture<'_> {
    /// # Safety
    /// Each plane must hold `height` rows of `width` bytes, `stride` apart, for the lifetime.
    unsafe fn from_raw(raw: &RawPlanes, width: usize, height: usize) -> Result<Self> {
        if raw.data.iter().any(|p| p.is_null()) || raw.stride.iter().any(|&s| (s as usize) < width)
        {
            bail!("H.264 picture has no pixels");
        }
        let stride = raw.stride.map(|s| s as usize);
        // SAFETY: guaranteed by the caller.
        let planes = std::array::from_fn(|i| unsafe {
            std::slice::from_raw_parts(raw.data[i], stride[i] * (height - 1) + width)
        });
        Ok(Self {
            planes,
            stride,
            width,
            height,
        })
    }

    /// Convert the pixels from `(x, y)` on to fill `out`, a row of opaque BGRA pixels. Client and
    /// server must agree on every bit: the result is the reference for later tiles.
    pub(crate) fn write_bgra_row(&self, x: usize, y: usize, out: &mut [u8]) {
        let px = out.len() / 4;
        let row = |i: usize| {
            let start = y * self.stride[i] + x;
            &self.planes[i][start..start + px]
        };
        let (luma, cb, cr) = (row(0), row(1), row(2));
        let out = out.as_chunks_mut::<4>().0;
        for (((o, &y), &cb), &cr) in out.iter_mut().zip(luma).zip(cb).zip(cr) {
            let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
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
        let far = if y % 2 == 0 {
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
    std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) as c_int
}

#[repr(C)]
struct RawDecoder {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn oriel_h264_dec_open(threads: c_int) -> *mut RawDecoder;
    fn oriel_h264_dec_close(dec: *mut RawDecoder);
    fn oriel_h264_dec_decode(
        dec: *mut RawDecoder,
        data: *const u8,
        size: c_int,
        width: c_int,
        height: c_int,
        out: *mut RawPlanes,
    ) -> c_int;
}

pub(crate) struct Decoder(*mut RawDecoder);

// SAFETY: the decoder is only used through `&mut self`, and libavcodec allows moving a context
// between threads.
unsafe impl Send for Decoder {}

impl Decoder {
    pub(crate) fn new() -> Result<Self> {
        // SAFETY: plain call; the result is checked.
        let dec = unsafe { oriel_h264_dec_open(threads()) };
        if dec.is_null() {
            bail!("libavcodec has no usable H.264 decoder");
        }
        Ok(Self(dec))
    }

    pub(crate) fn decode(&mut self, data: &[u8], width: u32, height: u32) -> Result<Picture<'_>> {
        let mut raw = RawPlanes::EMPTY;
        let size = c_int::try_from(data.len()).context("H.264 picture too large")?;
        // SAFETY: `data` holds `size` bytes, and the shim checks the picture's dimensions.
        let ret = unsafe {
            oriel_h264_dec_decode(
                self.0,
                data.as_ptr(),
                size,
                width as c_int,
                height as c_int,
                &mut raw,
            )
        };
        if ret < 0 {
            bail!("H.264 picture could not be decoded ({ret})");
        }
        // SAFETY: the planes live until the next `decode`, which needs `&mut self`.
        unsafe { Picture::from_raw(&raw, width as usize, height as usize) }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: opened in `new`, closed once.
        unsafe { oriel_h264_dec_close(self.0) }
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
        fn oriel_h264_enc_open(width: c_int, height: c_int, threads: c_int) -> *mut RawEncoder;
        fn oriel_h264_enc_close(enc: *mut RawEncoder);
        fn oriel_h264_enc_encode(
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
        recon: RawPlanes,
    }

    // SAFETY: the encoder is only used through `&mut self` (its pictures through `&self`), and
    // x264 allows moving an encoder between threads.
    unsafe impl Send for Encoder {}

    impl Encoder {
        pub(crate) fn new(width: u32, height: u32) -> Result<Self> {
            // SAFETY: plain call; the result is checked.
            let raw = unsafe { oriel_h264_enc_open(width as c_int, height as c_int, threads()) };
            if raw.is_null() {
                bail!("x264 cannot encode {width}x{height}");
            }
            Ok(Self {
                raw,
                width,
                height,
                recon: RawPlanes::EMPTY,
            })
        }

        pub(crate) fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        /// Append the picture `yuv` (three planes of `stride * height` bytes) to `out`.
        pub(crate) fn encode(
            &mut self,
            yuv: &[u8],
            stride: usize,
            qp: u8,
            out: &mut Vec<u8>,
        ) -> Result<()> {
            if stride < self.width as usize || yuv.len() < stride * self.height as usize * 3 {
                bail!("YUV picture is smaller than {}x{}", self.width, self.height);
            }
            self.recon = RawPlanes::EMPTY;
            let mut data = std::ptr::null();
            // SAFETY: `yuv` was checked to hold the three planes, which x264 only reads.
            let size = unsafe {
                oriel_h264_enc_encode(
                    self.raw,
                    yuv.as_ptr(),
                    stride as c_int,
                    qp as c_int,
                    &mut data,
                    &mut self.recon,
                )
            };
            if size <= 0 || data.is_null() {
                bail!("x264 failed to encode a picture ({size})");
            }
            // SAFETY: x264 lays out the picture's NAL units back to back, `size` bytes in all.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(data, size as usize) });
            Ok(())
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
            unsafe { oriel_h264_enc_close(self.raw) }
        }
    }
}
