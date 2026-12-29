//! Frames in system memory that the host compositor's GPU reads in place, as DMA buffers made
//! with `/dev/udmabuf`. With `wl_shm` the compositor first copies each frame to a texture, which
//! at 4K takes long enough on an integrated GPU to put many frames on screen a refresh later.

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

use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::{self, WlBuffer};
use smithay_client_toolkit::reexports::client::{Connection, Proxy, QueueHandle};
use std::io;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use tracing::{debug, info};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1::{self, ZwpLinuxBufferParamsV1},
    zwp_linux_dmabuf_v1::{self, ZwpLinuxDmabufV1},
};

use crate::window::ClientApp;

/// `DRM_FORMAT_ARGB8888`, the same byte order as `wl_shm`'s.
const ARGB8888: u32 = 0x3432_5241;
/// GPUs read linear images only at a row pitch that is a multiple of this (AMD; Intel: 64).
const PITCH_ALIGN: usize = 256;
/// Smaller frames gain nothing worth three buffers of their own.
const MIN_PIXELS: u64 = 1_000_000;

/// What the host compositor offers for sharing memory with its GPU.
pub(crate) struct GpuBuffers {
    dmabuf: ZwpLinuxDmabufV1,
    /// The compositor takes linear ARGB images, and none was refused so far.
    usable: bool,
}

impl GpuBuffers {
    pub(crate) fn new(dmabuf: ZwpLinuxDmabufV1) -> Self {
        Self {
            dmabuf,
            usable: false,
        }
    }

    pub(crate) fn suits(&self, width: u32, height: u32) -> bool {
        self.usable && u64::from(width) * u64::from(height) >= MIN_PIXELS
    }

    /// Do without from now on.
    pub(crate) fn give_up(&mut self, why: &str) {
        info!(why, "the compositor's GPU can't read frames in place");
        self.usable = false;
    }

    /// Ask the compositor to import `memory`; the answer arrives in the returned [`Import`].
    pub(crate) fn import(&self, memory: &Memory, qh: &QueueHandle<ClientApp>) -> Arc<Import> {
        let import = Arc::new(Import::default());
        let params = self
            .dmabuf
            .create_params(qh, ImportAnswer(Arc::clone(&import)));
        params.add(memory.dmabuf.as_fd(), 0, 0, memory.pitch, 0, 0);
        params.create(
            memory.width,
            memory.height,
            ARGB8888,
            zwp_linux_buffer_params_v1::Flags::empty(),
        );
        import
    }
}

/// The memory of one frame.
pub(crate) struct Memory {
    width: i32,
    height: i32,
    pitch: u32,
    map: *mut u8,
    len: usize,
    dmabuf: OwnedFd,
}

// SAFETY: `map` is a mapping this value alone owns, reached only through `&mut self`.
unsafe impl Send for Memory {}

impl Memory {
    /// Slow for a large frame (the kernel clears and pins its pages): not for the UI thread.
    pub(crate) fn new(width: u32, height: u32) -> io::Result<Self> {
        let too_large = |_| io::Error::from(io::ErrorKind::InvalidInput);
        let pitch = (width as usize * 4).next_multiple_of(PITCH_ALIGN);
        let len = (pitch * height as usize).next_multiple_of(4096);
        let owned = |fd: i32| {
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: a system call just returned this descriptor, and nothing else has it.
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        };
        let done = |result: i32| {
            if result < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        };
        // SAFETY: the name is a C string.
        let memfd = owned(unsafe {
            libc::memfd_create(
                c"oriel-frame".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        })?;
        let fd = memfd.as_raw_fd();
        let size = libc::off_t::try_from(len).map_err(too_large)?;
        // SAFETY: plain system call.
        done(unsafe { libc::ftruncate(fd, size) })?;
        let seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW;
        // SAFETY: `F_ADD_SEALS` takes an int.
        done(unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) })?;
        // SAFETY: the path is a C string.
        let device =
            owned(unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) })?;
        let create = UdmabufCreate {
            memfd: u32::try_from(fd).map_err(too_large)?,
            flags: UDMABUF_FLAGS_CLOEXEC,
            offset: 0,
            size: len as u64,
        };
        // SAFETY: `UDMABUF_CREATE` reads a `UdmabufCreate`.
        let dmabuf = owned(unsafe { libc::ioctl(device.as_raw_fd(), UDMABUF_CREATE, &create) })?;
        let (width, height) = (
            i32::try_from(width).map_err(too_large)?,
            i32::try_from(height).map_err(too_large)?,
        );
        let pitch = u32::try_from(pitch).map_err(too_large)?;
        // SAFETY: a new mapping at an address of the kernel's choice.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                fd,
                0,
            )
        };
        if map == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            width,
            height,
            pitch,
            map: map.cast(),
            len,
            dmabuf,
        })
    }

    /// How many bytes the rows are apart.
    pub(crate) fn pitch(&self) -> usize {
        self.pitch as usize
    }

    /// Let `write` change the pixels, once the GPU has finished reading them. The compositor
    /// may release a buffer earlier than that.
    pub(crate) fn write(&mut self, write: impl FnOnce(&mut [u8])) {
        self.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        // SAFETY: the mapping is `len` bytes long and borrowed exclusively.
        write(unsafe { std::slice::from_raw_parts_mut(self.map, self.len) });
        self.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    }

    /// Let `read` look at the pixels, which the GPU only reads, too.
    pub(crate) fn read(&mut self, read: impl FnOnce(&[u8])) {
        self.sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        // SAFETY: the mapping is `len` bytes long and borrowed exclusively.
        read(unsafe { std::slice::from_raw_parts(self.map, self.len) });
        self.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    }

    fn sync(&self, flags: u64) {
        // SAFETY: the ioctl reads one u64.
        while unsafe { libc::ioctl(self.dmabuf.as_raw_fd(), DMA_BUF_IOCTL_SYNC, &flags) } != 0 {
            let err = io::Error::last_os_error();
            if !matches!(err.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) {
                debug!(error = %err, "failed to synchronise with the GPU");
                return;
            }
        }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: the mapping is owned and not used afterwards. The compositor's import keeps
        // the pages themselves.
        unsafe { libc::munmap(self.map.cast(), self.len) };
    }
}

/// `struct udmabuf_create` of `linux/udmabuf.h`.
#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

const UDMABUF_FLAGS_CLOEXEC: u32 = 1;
/// `_IOW('u', 0x42, struct udmabuf_create)`.
const UDMABUF_CREATE: libc::Ioctl = 0x4018_7542;
/// `_IOW('b', 0, struct dma_buf_sync)`.
const DMA_BUF_IOCTL_SYNC: libc::Ioctl = 0x4008_6200;
const DMA_BUF_SYNC_READ: u64 = 1;
const DMA_BUF_SYNC_WRITE: u64 = 2;
const DMA_BUF_SYNC_START: u64 = 0;
const DMA_BUF_SYNC_END: u64 = 4;

/// The compositor's answer to an import request.
#[derive(Default)]
pub(crate) struct Import(Mutex<ImportState>);

#[derive(Default)]
pub(crate) enum ImportState {
    #[default]
    Waiting,
    Done(WlBuffer),
    Refused,
}

impl Import {
    pub(crate) fn take(&self) -> ImportState {
        std::mem::take(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl Drop for Import {
    fn drop(&mut self) {
        // The window was resized or closed before the answer.
        if let ImportState::Done(buffer) = self.take() {
            buffer.destroy();
        }
    }
}

/// User data of the import request.
struct ImportAnswer(Arc<Import>);

/// User data of an imported buffer: whether the compositor holds it.
#[derive(Default)]
struct Held(AtomicBool);

/// Whether the compositor still holds `buffer`.
pub(crate) fn is_held(buffer: &WlBuffer) -> bool {
    buffer
        .data::<Held>()
        .is_none_or(|h| h.0.load(Ordering::Relaxed))
}

/// Note that `buffer` is being attached; its release clears this.
pub(crate) fn hold(buffer: &WlBuffer) {
    if let Some(held) = buffer.data::<Held>() {
        held.0.store(true, Ordering::Relaxed);
    }
}

/// User data of the `zwp_linux_dmabuf_v1` global.
pub(crate) struct Formats;

impl Dispatch2<ZwpLinuxDmabufV1, ClientApp> for Formats {
    fn event(
        &self,
        state: &mut ClientApp,
        _proxy: &ZwpLinuxDmabufV1,
        event: zwp_linux_dmabuf_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        if let zwp_linux_dmabuf_v1::Event::Modifier {
            format: ARGB8888,
            modifier_hi: 0,
            modifier_lo: 0,
        } = event
        {
            if let Some(gpu) = &mut state.gpu_buffers {
                gpu.usable = true;
            }
        }
    }
}

impl Dispatch2<ZwpLinuxBufferParamsV1, ClientApp> for ImportAnswer {
    fn event(
        &self,
        _state: &mut ClientApp,
        params: &ZwpLinuxBufferParamsV1,
        event: zwp_linux_buffer_params_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        let answer = match event {
            zwp_linux_buffer_params_v1::Event::Created { buffer } => ImportState::Done(buffer),
            _ => ImportState::Refused,
        };
        *self.0 .0.lock().unwrap_or_else(PoisonError::into_inner) = answer;
        params.destroy();
    }

    fn event_created_child(_opcode: u16, qh: &QueueHandle<ClientApp>) -> Arc<dyn ObjectData> {
        qh.make_data::<WlBuffer, _>(Held::default())
    }
}

impl Dispatch2<WlBuffer, ClientApp> for Held {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &WlBuffer,
        event: wl_buffer::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        if let wl_buffer::Event::Release = event {
            self.0.store(false, Ordering::Relaxed);
        }
    }
}
