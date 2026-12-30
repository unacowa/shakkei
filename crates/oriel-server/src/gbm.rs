//! Buffers as apps have them, for tests.

use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use smithay::backend::allocator::dmabuf::{Dmabuf, DmabufFlags};
use smithay::backend::allocator::Format;
use smithay::backend::drm::DrmNode;

/// libgbm, which apps' drivers allocate their buffers with.
pub(crate) struct Gbm {
    device: *mut libc::c_void,
    lib: *mut libc::c_void,
    _file: std::fs::File,
}

impl Gbm {
    pub(crate) fn open(node: DrmNode) -> Option<Self> {
        let path = node.dev_path()?;
        let file = OpenOptions::new().read(true).write(true).open(path).ok()?;
        // SAFETY: a valid C string, and a library without surprises.
        let lib = unsafe { libc::dlopen(c"libgbm.so.1".as_ptr(), libc::RTLD_NOW) };
        if lib.is_null() {
            return None;
        }
        // SAFETY: the declaration in gbm.h.
        let create: extern "C" fn(i32) -> *mut libc::c_void =
            unsafe { std::mem::transmute(libc::dlsym(lib, c"gbm_create_device".as_ptr())) };
        let device = create(file.as_raw_fd());
        (!device.is_null()).then_some(Self {
            device,
            lib,
            _file: file,
        })
    }

    /// A buffer to render to, as an app has it.
    pub(crate) fn allocate(&self, (w, h): (u32, u32), format: Format) -> Option<Dmabuf> {
        type Ptr = *mut libc::c_void;
        // SAFETY: only looks for names.
        let find = |name: &std::ffi::CStr| unsafe { libc::dlsym(self.lib, name.as_ptr()) };
        const RENDERING: u32 = 4;
        let modifier = u64::from(format.modifier);
        // SAFETY: the declarations in gbm.h, called on what they are for.
        unsafe {
            let create: extern "C" fn(Ptr, u32, u32, u32, *const u64, u32, u32) -> Ptr =
                std::mem::transmute(find(c"gbm_bo_create_with_modifiers2"));
            let count: extern "C" fn(Ptr) -> i32 =
                std::mem::transmute(find(c"gbm_bo_get_plane_count"));
            let fd: extern "C" fn(Ptr, i32) -> i32 =
                std::mem::transmute(find(c"gbm_bo_get_fd_for_plane"));
            let offset: extern "C" fn(Ptr, i32) -> u32 =
                std::mem::transmute(find(c"gbm_bo_get_offset"));
            let stride: extern "C" fn(Ptr, i32) -> u32 =
                std::mem::transmute(find(c"gbm_bo_get_stride_for_plane"));
            let destroy: extern "C" fn(Ptr) = std::mem::transmute(find(c"gbm_bo_destroy"));
            let bo = create(
                self.device,
                w,
                h,
                format.code as u32,
                &modifier,
                1,
                RENDERING,
            );
            if bo.is_null() {
                return None;
            }
            let (size, flags) = ((w as i32, h as i32), DmabufFlags::empty());
            let mut builder = Dmabuf::builder(size, format.code, format.modifier, flags);
            for plane in 0..count(bo) {
                let fd = OwnedFd::from_raw_fd(fd(bo, plane));
                builder.add_plane(fd, offset(bo, plane), stride(bo, plane));
            }
            destroy(bo);
            builder.build()
        }
    }
}
