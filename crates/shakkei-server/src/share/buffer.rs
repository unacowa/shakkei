//! The buffers a shared window's stream hands pictures over in, and what goes with a picture.

use std::os::fd::{AsRawFd, OwnedFd};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result};
use pipewire::spa::sys;
use pipewire::sys::pw_buffer;
use rustix::fs::{MemfdFlags, SealFlags};
use rustix::mm::{MapFlags, ProtFlags};
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::Buffer as _;

use crate::gpu::{FrameAllocator, SharedFrame};

pub(super) const BYTES_PER_PIXEL: u32 = 4;

/// The memory of a buffer, for one picture of BGRx.
pub(super) enum Memory {
    Vram(Box<SharedFrame>),
    Shared(Arc<SharedMemory>),
}

/// Where to draw a picture.
pub(crate) enum Target<'a> {
    Vram(&'a Dmabuf),
    Shared(SharedPicture),
}

/// Memory for a picture, in rows of BGRx without gaps. Another thread can draw it.
pub(crate) struct SharedPicture(Arc<SharedMemory>);

impl SharedPicture {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: that much is mapped as long as `self` lives, and the file cannot shrink. There is
        // one `SharedPicture` of it at a time, as its buffer is sent only when that is gone. An app
        // only reads it, and not while the buffer is ours; one that does all the same gets to see
        // half a picture.
        unsafe { std::slice::from_raw_parts_mut(self.0.start.as_ptr(), self.0.len) }
    }
}

impl Memory {
    /// In VRAM if there is an `allocator`.
    pub(super) fn new(
        (width, height): (u32, u32),
        allocator: Option<&FrameAllocator>,
    ) -> Result<Self> {
        if let Some(allocator) = allocator {
            let frame = allocator.allocate(width, height);
            let frame = frame.context("no VRAM for a shared window")?;
            return Ok(Self::Vram(Box::new(frame)));
        }
        let stride = u64::from(width) * u64::from(BYTES_PER_PIXEL);
        let len = usize::try_from(stride * u64::from(height))?;
        Ok(Self::Shared(Arc::new(SharedMemory::new(len)?)))
    }

    /// Only for a buffer that the app does not have, and that is not being drawn.
    pub(super) fn target(&self) -> Target<'_> {
        match self {
            Self::Vram(frame) => Target::Vram(frame.dmabuf()),
            Self::Shared(memory) => Target::Shared(SharedPicture(Arc::clone(memory))),
        }
    }
}

/// Memory of a file without a name, which apps map too.
pub(super) struct SharedMemory {
    fd: OwnedFd,
    start: NonNull<u8>,
    len: usize,
}

impl SharedMemory {
    fn new(len: usize) -> Result<Self> {
        let flags = MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING;
        let fd = rustix::fs::memfd_create("shakkei-shared-window", flags)?;
        rustix::fs::ftruncate(&fd, len.try_into()?)?;
        let seals = SealFlags::SEAL | SealFlags::SHRINK | SealFlags::GROW;
        rustix::fs::fcntl_add_seals(&fd, seals)?;
        let (access, flags) = (ProtFlags::READ | ProtFlags::WRITE, MapFlags::SHARED);
        // SAFETY: a new mapping wherever there is room.
        let start = unsafe { rustix::mm::mmap(std::ptr::null_mut(), len, access, flags, &fd, 0) }?;
        let start = NonNull::new(start.cast()).context("nothing mapped")?;
        Ok(Self { fd, start, len })
    }
}

// SAFETY: a mapping belongs to the whole program, and only `SharedPicture` looks into it.
unsafe impl Send for SharedMemory {}
// SAFETY: as above.
unsafe impl Sync for SharedMemory {}

impl Drop for SharedMemory {
    fn drop(&mut self) {
        // SAFETY: mapped in `new`, and nothing borrows it any more.
        let _ = unsafe { rustix::mm::munmap(self.start.as_ptr().cast(), self.len) };
    }
}

/// The side of the largest pointer image that a stream has room for.
pub(crate) const MAX_POINTER: u32 = 256;

/// What the pointer looks like.
pub(crate) struct PointerImage {
    /// At most [`MAX_POINTER`].
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The pixel that points.
    pub(crate) hotspot: (i32, i32),
    /// With premultiplied alpha.
    pub(crate) bgra: Vec<u8>,
}

/// The pointer in a picture.
#[derive(Clone)]
pub(crate) struct Pointer {
    pub(crate) image: Rc<PointerImage>,
    /// The pixel it points at.
    pub(crate) position: (i32, i32),
}

impl PartialEq for Pointer {
    fn eq(&self, other: &Self) -> bool {
        self.position == other.position && Rc::ptr_eq(&self.image, &other.image)
    }
}

/// `SPA_META_Cursor` with an image in it.
#[repr(C)]
pub(super) struct PointerMeta {
    cursor: sys::spa_meta_cursor,
    bitmap: sys::spa_meta_bitmap,
    pixels: [u8; (MAX_POINTER * MAX_POINTER * BYTES_PER_PIXEL) as usize],
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the offsets of two small structs"
)]
impl PointerMeta {
    const BITMAP: u32 = std::mem::offset_of!(Self, bitmap) as u32;
    /// From the bitmap on.
    const PIXELS: u32 = std::mem::offset_of!(Self, pixels) as u32 - Self::BITMAP;
}

/// A buffer of a stream.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Buffer(NonNull<pw_buffer>);

impl Buffer {
    /// `None` if it holds nothing.
    ///
    /// # Safety
    ///
    /// `buffer` is null or one that the stream gave, and nothing but `==` is done with the result
    /// after the stream took the buffer back with `remove_buffer`.
    pub(super) unsafe fn new(buffer: *mut pw_buffer) -> Option<Self> {
        let buffer = NonNull::new(buffer)?;
        // SAFETY: a buffer of the stream, which does not change these while it exists.
        let inner = unsafe { buffer.as_ref() }.buffer;
        // SAFETY: as above, or null.
        let inner = unsafe { inner.as_ref() }?;
        (inner.n_datas > 0 && !inner.datas.is_null()).then_some(Self(buffer))
    }

    pub(super) fn as_ptr(self) -> *mut pw_buffer {
        self.0.as_ptr()
    }

    fn inner(self) -> *mut sys::spa_buffer {
        // SAFETY: by the contract of `new`.
        unsafe { self.0.as_ref() }.buffer
    }

    fn data(&mut self) -> &mut sys::spa_data {
        // SAFETY: as above, and `new` found that there is one.
        let data = unsafe { (*self.inner()).datas };
        // SAFETY: as above; the stream itself looks at it only when it gets the buffer.
        unsafe { &mut *data }
    }

    fn chunk(&mut self) -> Option<&mut sys::spa_chunk> {
        // SAFETY: set by the stream for as long as the buffer exists, or null.
        unsafe { self.data().chunk.as_mut() }
    }

    /// Say that `memory` is what it holds.
    pub(super) fn set_memory(&mut self, memory: &Memory) -> Result<()> {
        let (kind, fd, len, stride, offset) = match memory {
            Memory::Vram(frame) => {
                let frame = frame.dmabuf();
                let plane = frame.handles().next().context("a frame without memory")?;
                let stride = frame.strides().next().context("a frame without rows")?;
                let len = stride.saturating_mul(frame.size().h.try_into()?);
                let offset = frame.offsets().next().unwrap_or_default();
                let fd = std::os::fd::AsFd::as_fd(&plane).as_raw_fd();
                (sys::SPA_DATA_DmaBuf, fd, len, stride, offset)
            }
            Memory::Shared(memory) => {
                let fd = memory.fd.as_raw_fd();
                (sys::SPA_DATA_MemFd, fd, memory.len.try_into()?, 0, 0)
            }
        };
        let data = self.data();
        data.type_ = kind;
        data.fd = fd.into();
        data.maxsize = len;
        data.mapoffset = 0;
        data.flags = sys::SPA_DATA_FLAG_READWRITE;
        if let Some(chunk) = self.chunk() {
            chunk.offset = offset;
            chunk.stride = stride.try_into()?;
        }
        Ok(())
    }

    /// Say that it has a picture of `len` bytes in rows of `stride`, both `None` if its memory
    /// says so itself; or that there is none to look at, if `picture` is `None`.
    pub(super) fn set_picture(&mut self, picture: Option<Option<(u32, i32)>>) {
        let Some(chunk) = self.chunk() else {
            return;
        };
        chunk.flags = 0;
        match picture {
            Some(Some((len, stride))) => (chunk.size, chunk.stride) = (len, stride),
            // It means nothing for a dmabuf, but some apps take 0 for an empty buffer.
            Some(None) => chunk.size = 1,
            None => {
                chunk.size = 0;
                chunk.flags = sys::SPA_CHUNK_FLAG_CORRUPTED.cast_signed();
            }
        }
    }

    fn meta<T>(&mut self, kind: u32) -> Option<&mut T> {
        let size = size_of::<T>();
        // SAFETY: only looks for it.
        let meta = unsafe { sys::spa_buffer_find_meta_data(self.inner(), kind, size) };
        // SAFETY: the struct the kind stands for, at least as large, in the buffer's own memory.
        unsafe { meta.cast::<T>().as_mut() }
    }

    /// Show `pointer`, or none.
    pub(super) fn set_pointer(&mut self, pointer: Option<&Pointer>) {
        let Some(meta) = self.meta::<PointerMeta>(sys::SPA_META_Cursor) else {
            return;
        };
        meta.cursor.id = pointer.is_some().into();
        let Some(Pointer { image, position }) = pointer else {
            return;
        };
        let point = |(x, y)| sys::spa_point { x, y };
        meta.cursor.position = point(*position);
        meta.cursor.hotspot = point(image.hotspot);
        meta.cursor.bitmap_offset = PointerMeta::BITMAP;
        meta.bitmap.format = sys::SPA_VIDEO_FORMAT_BGRA;
        meta.bitmap.size = sys::spa_rectangle {
            width: image.width,
            height: image.height,
        };
        meta.bitmap.stride = (image.width * BYTES_PER_PIXEL).cast_signed();
        meta.bitmap.offset = PointerMeta::PIXELS;
        for (to, from) in meta.pixels.iter_mut().zip(&image.bgra) {
            *to = *from;
        }
    }

    /// Say that it is the picture `number`, made now.
    pub(super) fn set_time(&mut self, number: u64) {
        let now = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
        if let Some(header) = self.meta::<sys::spa_meta_header>(sys::SPA_META_Header) {
            header.flags = 0;
            header.pts = now.tv_sec * 1_000_000_000 + now.tv_nsec;
            header.dts_offset = 0;
            header.seq = number;
        }
    }
}
