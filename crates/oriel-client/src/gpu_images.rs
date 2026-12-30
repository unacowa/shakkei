//! Pictures in the GPU's memory which the host compositor shows without copying them. New
//! pixels go through a staging buffer, and Vulkan copies them from there. The compositor learns
//! when that is done from the fences of the shared memory, as with the windows of a Vulkan app
//! in Mesa's `wsi_common_drm.c`.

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

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{bail, Context, Result};
use ash::{ext, khr, vk};

/// The same byte order as `DRM_FORMAT_ARGB8888` and `wl_shm`'s.
const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;
const DMABUF: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
const SYNC_FD: vk::ExternalSemaphoreHandleTypeFlags = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;
/// A GPU that takes longer to copy a frame has hung.
const TIMEOUT_NS: u64 = 1_000_000_000;

const COLOR: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};
const COLOR_LAYER: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

/// What the host compositor can show.
#[derive(Clone)]
pub(crate) struct Offer {
    /// The `dev_t` of the GPU it draws with.
    pub(crate) gpu: u64,
    /// The arrangements of the pixels in memory that it reads (`DRM_FORMAT_MOD_*`).
    pub(crate) modifiers: Vec<u64>,
}

/// The host compositor's GPU.
pub(crate) struct Gpu {
    device: ash::Device,
    instance: ash::Instance,
    /// Keeps the library loaded.
    _entry: ash::Entry,
    physical: vk::PhysicalDevice,
    memory_fd: khr::external_memory_fd::Device,
    semaphore_fd: khr::external_semaphore_fd::Device,
    queue_family: u32,
    queue: Mutex<vk::Queue>,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// What it can draw to and the compositor can show.
    modifiers: Vec<u64>,
}

/// Destroys the instance if there is no device for it.
struct NewInstance(Option<ash::Instance>);

impl Drop for NewInstance {
    fn drop(&mut self) {
        if let Some(instance) = &self.0 {
            // SAFETY: nothing made from it is left.
            unsafe { instance.destroy_instance(None) };
        }
    }
}

impl Gpu {
    /// Slow: loads the driver.
    pub(crate) fn new(offer: &Offer) -> Result<Self> {
        // SAFETY: the system's Vulkan loader is trusted like any other library linked to.
        let entry = unsafe { ash::Entry::load() }.context("no Vulkan")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `info` is valid, and `entry` outlives the instance.
        let instance = unsafe { entry.create_instance(&info, None) }?;
        let mut new = NewInstance(Some(instance));
        let instance = new.0.as_ref().context("just made")?;
        let physical = find_gpu(instance, offer.gpu)?;
        let modifiers = drawable(instance, physical, &offer.modifiers);
        if modifiers.is_empty() {
            bail!("the compositor and the GPU have no image layout in common");
        }
        // SAFETY: `physical` is from this instance, here and below.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let family = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .context("the GPU has no graphics queue")?;
        let queue_family = u32::try_from(family)?;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&[1.0])];
        let extensions = [
            khr::external_memory_fd::NAME.as_ptr(),
            khr::external_semaphore_fd::NAME.as_ptr(),
            ext::external_memory_dma_buf::NAME.as_ptr(),
            ext::image_drm_format_modifier::NAME.as_ptr(),
            ext::queue_family_foreign::NAME.as_ptr(),
        ];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions);
        // SAFETY: `info` is valid. Without one of the extensions this is an error.
        let device = unsafe { instance.create_device(physical, &info, None) }?;
        // SAFETY: the device was made with this queue.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // SAFETY: plain query.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let instance = new.0.take().context("just made")?;
        Ok(Self {
            memory_fd: khr::external_memory_fd::Device::new(&instance, &device),
            semaphore_fd: khr::external_semaphore_fd::Device::new(&instance, &device),
            device,
            instance,
            _entry: entry,
            physical,
            queue_family,
            queue: Mutex::new(queue),
            memory,
            modifiers,
        })
    }

    /// The first type of memory among `bits` with all of `flags`.
    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0u32..)
            .zip(self.memory.memory_types_as_slice())
            .find(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(flags))
            .map(|(i, _)| i)
    }

    /// Whether images of `size` with `modifier` can be made and shared.
    fn can_share(&self, modifier: u64, size: (u32, u32)) -> bool {
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(DMABUF);
        let mut with_modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(FORMAT)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(USAGE)
            .push_next(&mut external)
            .push_next(&mut with_modifier);
        let mut shared = vk::ExternalImageFormatProperties::default();
        let mut found = vk::ImageFormatProperties2::default().push_next(&mut shared);
        // SAFETY: the structures are valid, and the device has the extensions they are from.
        let result = unsafe {
            self.instance.get_physical_device_image_format_properties2(
                self.physical,
                &info,
                &mut found,
            )
        };
        let most = found.image_format_properties.max_extent;
        let features = shared.external_memory_properties.external_memory_features;
        result.is_ok()
            && size.0 <= most.width
            && size.1 <= most.height
            && features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: everything made from the device holds a reference to `self`.
        unsafe { self.device.destroy_device(None) };
        // SAFETY: the device was the last thing made from it.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// The physical device with the DRM node `dev`.
fn find_gpu(instance: &ash::Instance, dev: u64) -> Result<vk::PhysicalDevice> {
    // SAFETY: plain query.
    let all = unsafe { instance.enumerate_physical_devices() }?;
    for physical in all {
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
        // SAFETY: `properties` is valid. A driver leaves structures alone that it does not know.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
        let new_enough = properties.properties.api_version >= vk::API_VERSION_1_2;
        let node = |exists: vk::Bool32, major: i64, minor: i64| {
            let number = |n| libc::c_uint::try_from(n).ok();
            let found = number(major)
                .zip(number(minor))
                .map(|(major, minor)| libc::makedev(major, minor));
            exists == vk::TRUE && found == Some(dev)
        };
        if new_enough
            && (node(drm.has_render, drm.render_major, drm.render_minor)
                || node(drm.has_primary, drm.primary_major, drm.primary_minor))
        {
            return Ok(physical);
        }
    }
    bail!("Vulkan does not have the compositor's GPU")
}

/// Those of `offered` that images copied to can have, with all pixels in one plane.
fn drawable(instance: &ash::Instance, physical: vk::PhysicalDevice, offered: &[u64]) -> Vec<u64> {
    let query = |list: &mut vk::DrmFormatModifierPropertiesListEXT| {
        let mut found = vk::FormatProperties2::default().push_next(list);
        // SAFETY: `found` is valid, with room for as many modifiers as it says.
        unsafe { instance.get_physical_device_format_properties2(physical, FORMAT, &mut found) };
    };
    let mut count = vk::DrmFormatModifierPropertiesListEXT::default();
    query(&mut count);
    let mut all = vec![
        vk::DrmFormatModifierPropertiesEXT::default();
        count.drm_format_modifier_count as usize
    ];
    query(
        &mut vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut all),
    );
    let copied = vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC;
    all.iter()
        .filter(|m| {
            m.drm_format_modifier_plane_count == 1
                && m.drm_format_modifier_tiling_features.contains(copied)
                && offered.contains(&m.drm_format_modifier)
        })
        .map(|m| m.drm_format_modifier)
        .collect()
}

const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::TRANSFER_DST.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
);

/// A picture that the host compositor can show.
pub(crate) struct Image {
    gpu: Arc<Gpu>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    /// Nothing was drawn to it yet.
    is_new: bool,
    pub(crate) dmabuf: OwnedFd,
    pub(crate) modifier: u64,
    pub(crate) offset: u32,
    pub(crate) pitch: u32,
}

/// What [`Image`] is made of, destroyed unless it becomes one.
struct NewImage<'a> {
    gpu: &'a Gpu,
    image: vk::Image,
    memory: vk::DeviceMemory,
}

impl Drop for NewImage<'_> {
    fn drop(&mut self) {
        // SAFETY: the GPU does not use it: nothing was submitted with it, or that is done.
        unsafe { self.gpu.device.destroy_image(self.image, None) };
        // SAFETY: as above. The compositor's import keeps the memory itself.
        unsafe { self.gpu.device.free_memory(self.memory, None) };
    }
}

impl Image {
    /// Slow for a large picture: the kernel clears its memory.
    pub(crate) fn new(gpu: &Arc<Gpu>, (width, height): (u32, u32)) -> Result<Self> {
        let modifiers: Vec<u64> = gpu
            .modifiers
            .iter()
            .copied()
            .filter(|&m| gpu.can_share(m, (width, height)))
            .collect();
        if modifiers.is_empty() {
            bail!("no images of {width}x{height} can be shared");
        }
        let mut list =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&modifiers);
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(DMABUF);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(USAGE)
            .push_next(&mut external)
            .push_next(&mut list);
        // SAFETY: `info` is valid for this device, which `can_share` asked.
        let image = unsafe { gpu.device.create_image(&info, None) }?;
        let mut new = NewImage {
            gpu,
            image,
            memory: vk::DeviceMemory::null(),
        };

        // SAFETY: the image is from this device, here and below.
        let needs = unsafe { gpu.device.get_image_memory_requirements(image) };
        let kind = gpu
            .memory_type(
                needs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| gpu.memory_type(needs.memory_type_bits, vk::MemoryPropertyFlags::empty()))
            .context("no memory for shared images")?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(DMABUF);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind)
            .push_next(&mut dedicated)
            .push_next(&mut export);
        // SAFETY: `info` is valid.
        new.memory = unsafe { gpu.device.allocate_memory(&info, None) }?;
        // SAFETY: the memory was made for this image.
        unsafe { gpu.device.bind_image_memory(image, new.memory, 0) }?;

        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(new.memory)
            .handle_type(DMABUF);
        // SAFETY: the memory was made to be exported so.
        let fd = unsafe { gpu.memory_fd.get_memory_fd(&info) }?;
        // SAFETY: the driver just returned this descriptor, and nothing else has it.
        let dmabuf = unsafe { OwnedFd::from_raw_fd(fd) };
        let mut chosen = vk::ImageDrmFormatModifierPropertiesEXT::default();
        let modifiers = ext::image_drm_format_modifier::Device::new(&gpu.instance, &gpu.device);
        // SAFETY: the image was made with a modifier.
        unsafe { modifiers.get_image_drm_format_modifier_properties(image, &mut chosen) }?;
        let plane = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
            mip_level: 0,
            array_layer: 0,
        };
        // SAFETY: every image with a modifier has this plane.
        let layout = unsafe { gpu.device.get_image_subresource_layout(image, plane) };
        let memory = std::mem::replace(&mut new.memory, vk::DeviceMemory::null());
        new.image = vk::Image::null();
        Ok(Self {
            gpu: Arc::clone(gpu),
            image,
            memory,
            is_new: true,
            dmabuf,
            modifier: chosen.drm_format_modifier,
            offset: u32::try_from(layout.offset)?,
            pitch: u32::try_from(layout.row_pitch)?,
        })
    }

    /// What has to be finished before the GPU may write here: the compositor may release a
    /// picture while its GPU still reads it.
    fn fences(&self) -> io::Result<OwnedFd> {
        let mut sync = SyncFile {
            flags: DMA_BUF_SYNC_WRITE,
            fd: -1,
        };
        self.sync_ioctl(DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &mut sync)?;
        // SAFETY: the kernel just returned this descriptor, and nothing else has it.
        Ok(unsafe { OwnedFd::from_raw_fd(sync.fd) })
    }

    /// Make whoever reads the picture wait for `fence`, by the kernel's usual means.
    fn set_fence(&self, fence: &OwnedFd) -> io::Result<()> {
        let mut sync = SyncFile {
            flags: DMA_BUF_SYNC_WRITE,
            fd: fence.as_raw_fd(),
        };
        self.sync_ioctl(DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &mut sync)
    }

    fn sync_ioctl(&self, request: libc::Ioctl, sync: &mut SyncFile) -> io::Result<()> {
        // SAFETY: both requests take a `SyncFile`.
        while unsafe { libc::ioctl(self.dmabuf.as_raw_fd(), request, &mut *sync) } != 0 {
            let err = io::Error::last_os_error();
            if !matches!(err.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) {
                return Err(err);
            }
        }
        Ok(())
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        drop(NewImage {
            gpu: &self.gpu,
            image: self.image,
            memory: self.memory,
        });
    }
}

/// `struct dma_buf_export_sync_file` and `dma_buf_import_sync_file` of `linux/dma-buf.h`.
#[repr(C)]
struct SyncFile {
    flags: u32,
    fd: i32,
}

const DMA_BUF_SYNC_WRITE: u32 = 2;
/// `_IOWR('b', 2, struct dma_buf_export_sync_file)`.
const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::Ioctl = 0xC008_6202;
/// `_IOW('b', 3, struct dma_buf_import_sync_file)`.
const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: libc::Ioctl = 0x4008_6203;

/// An area of a picture: x, y, width and height.
pub(crate) type Area = (u32, u32, u32, u32);

/// Areas of another picture to repeat elsewhere.
pub(crate) struct Moves<'a> {
    pub(crate) from: &'a Image,
    /// How far they go, right and down.
    pub(crate) by: (i32, i32),
    pub(crate) to: Vec<Area>,
}

/// Copies pixels between the CPU and the [`Image`]s of one window.
pub(crate) struct Uploader {
    gpu: Arc<Gpu>,
    size: (u32, u32),
    /// Memory both reach, with room for one picture, whose rows follow each other directly.
    staging: vk::Buffer,
    memory: vk::DeviceMemory,
    map: *mut u8,
    len: usize,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    /// Signalled unless the GPU is copying.
    idle: vk::Fence,
    /// The compositor is done with the picture.
    readable: vk::Semaphore,
    /// The picture is drawn.
    drawn: vk::Semaphore,
}

// SAFETY: `map` is a mapping this value alone owns, reached only through `&mut self`.
unsafe impl Send for Uploader {}

impl Uploader {
    pub(crate) fn new(gpu: &Arc<Gpu>, size: (u32, u32)) -> Result<Self> {
        let device = &gpu.device;
        let len = size.0 as usize * size.1 as usize * 4;
        let mut new = Self {
            gpu: Arc::clone(gpu),
            size,
            staging: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            map: std::ptr::null_mut(),
            len,
            pool: vk::CommandPool::null(),
            commands: vk::CommandBuffer::null(),
            idle: vk::Fence::null(),
            readable: vk::Semaphore::null(),
            drawn: vk::Semaphore::null(),
        };
        let info = vk::BufferCreateInfo::default()
            .size(len as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: `info` is valid, here and below. What was made is destroyed with `new`.
        new.staging = unsafe { device.create_buffer(&info, None) }?;
        // SAFETY: the buffer is from this device.
        let needs = unsafe { device.get_buffer_memory_requirements(new.staging) };
        // Cached, so that reading a picture back is not slow either.
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let kind = gpu
            .memory_type(needs.memory_type_bits, flags)
            .context("no memory that the CPU and the GPU both reach")?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind);
        // SAFETY: as above.
        new.memory = unsafe { device.allocate_memory(&info, None) }?;
        // SAFETY: the memory is large enough for the buffer.
        unsafe { device.bind_buffer_memory(new.staging, new.memory, 0) }?;
        let whole = vk::WHOLE_SIZE;
        // SAFETY: the CPU reaches this memory, which stays mapped until it is freed.
        new.map =
            unsafe { device.map_memory(new.memory, 0, whole, vk::MemoryMapFlags::empty()) }?.cast();
        // The kernel makes the pages at the first write: here, rather than for the first frame.
        // SAFETY: the mapping is `len` bytes long.
        unsafe { new.map.write_bytes(0, len) };

        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(gpu.queue_family);
        // SAFETY: as above.
        new.pool = unsafe { device.create_command_pool(&info, None) }?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(new.pool)
            .command_buffer_count(1);
        // SAFETY: as above. It goes with its pool.
        let commands = unsafe { device.allocate_command_buffers(&info) }?;
        new.commands = commands.first().copied().context("no command buffer")?;
        let info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        // SAFETY: as above.
        new.idle = unsafe { device.create_fence(&info, None) }?;
        // SAFETY: as above.
        new.readable = unsafe { device.create_semaphore(&Default::default(), None) }?;
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SYNC_FD);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
        // SAFETY: as above.
        new.drawn = unsafe { device.create_semaphore(&info, None) }?;
        Ok(new)
    }

    /// The staging memory, once the GPU has read what was drawn last. That takes it about a
    /// millisecond, so it has long done so unless it is very busy.
    pub(crate) fn staging(&mut self) -> Result<&mut [u8]> {
        self.wait()?;
        // SAFETY: the mapping is `len` bytes long and borrowed exclusively, also by the GPU.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.map, self.len) })
    }

    fn wait(&self) -> Result<()> {
        // SAFETY: the fence is from this device.
        unsafe { (self.gpu.device).wait_for_fences(&[self.idle], true, TIMEOUT_NS) }
            .context("the GPU does not finish")
    }

    /// Let the GPU draw `moves` and then copy `areas` of the staging memory to `image`, all of
    /// it the first time.
    pub(crate) fn draw(
        &mut self,
        image: &mut Image,
        moves: Option<Moves<'_>>,
        areas: &[Area],
    ) -> Result<()> {
        let regions = areas
            .iter()
            .map(|&a| self.region(a))
            .collect::<Result<Vec<_>>>()?;
        let mut copies = Vec::new();
        for &area in moves.iter().flat_map(|m| &m.to) {
            copies.push(self.moved_region(area, moves.as_ref().map_or((0, 0), |m| m.by))?);
        }
        let source = moves.map(|m| m.from).filter(|_| !copies.is_empty());
        self.submit(image, source, |device, commands, image| {
            let layout = vk::ImageLayout::GENERAL;
            if let Some(source) = source {
                let from = source.image;
                // SAFETY: `submit` prepared both images, and `moved_region` checked the areas.
                unsafe { device.cmd_copy_image(commands, from, layout, image, layout, &copies) };
            }
            if !regions.is_empty() {
                let from = self.staging;
                // SAFETY: as above, with `region`. The areas are others than those of `copies`.
                unsafe { device.cmd_copy_buffer_to_image(commands, from, image, layout, &regions) };
            }
        })?;
        image.is_new = false;
        Ok(())
    }

    /// The pixels of `image`. Waits for the GPU.
    pub(crate) fn read(&mut self, image: &mut Image) -> Result<&[u8]> {
        let whole = [self.region((0, 0, self.size.0, self.size.1))?];
        self.submit(image, None, |device, commands, image| {
            let (to, layout) = (self.staging, vk::ImageLayout::GENERAL);
            // SAFETY: as in `draw`.
            unsafe { device.cmd_copy_image_to_buffer(commands, image, layout, to, &whole) };
            let for_cpu = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            // SAFETY: the commands are being recorded.
            unsafe {
                device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &for_cpu,
                    &[],
                    &[],
                );
            };
        })?;
        Ok(self.staging()?)
    }

    fn region(&self, (x, y, width, height): Area) -> Result<vk::BufferImageCopy> {
        let fits = |at: u32, len: u32, all: u32| at.checked_add(len).is_some_and(|end| end <= all);
        if !fits(x, width, self.size.0) || !fits(y, height, self.size.1) {
            bail!("an area outside the picture");
        }
        let offset = (u64::from(y) * u64::from(self.size.0) + u64::from(x)) * 4;
        Ok(vk::BufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: self.size.0,
            buffer_image_height: 0,
            image_subresource: COLOR_LAYER,
            image_offset: vk::Offset3D {
                x: i32::try_from(x)?,
                y: i32::try_from(y)?,
                z: 0,
            },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        })
    }

    /// An area to copy from where it was before it moved `by` that much.
    fn moved_region(&self, area: Area, by: (i32, i32)) -> Result<vk::ImageCopy> {
        let to = self.region(area)?;
        let before = |at: i32, by: i32| at.checked_sub(by).and_then(|at| u32::try_from(at).ok());
        let from = before(to.image_offset.x, by.0)
            .zip(before(to.image_offset.y, by.1))
            .context("moved from outside the picture")?;
        Ok(vk::ImageCopy {
            src_subresource: COLOR_LAYER,
            src_offset: self.region((from.0, from.1, area.2, area.3))?.image_offset,
            dst_subresource: COLOR_LAYER,
            dst_offset: to.image_offset,
            extent: to.image_extent,
        })
    }

    /// Run the commands that `record` adds, with `image` and what is only read, `source`, taken
    /// over from the compositor and given back afterwards.
    fn submit(
        &self,
        image: &Image,
        source: Option<&Image>,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Image),
    ) -> Result<()> {
        let device = &self.gpu.device;
        self.wait()?;
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the commands of last time are done, as `wait` found.
        unsafe { device.begin_command_buffer(self.commands, &info) }?;
        for image in source.into_iter().chain([image]) {
            self.hand_over(image, true);
        }
        record(device, self.commands, image.image);
        for image in source.into_iter().chain([image]) {
            self.hand_over(image, false);
        }
        // SAFETY: they are being recorded.
        unsafe { device.end_command_buffer(self.commands) }?;

        let fences = image.fences().context("no fences of a shared image")?;
        let info = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(self.readable)
            .flags(vk::SemaphoreImportFlags::TEMPORARY)
            .handle_type(SYNC_FD)
            .fd(fences.as_raw_fd());
        // SAFETY: the semaphore is unused: whatever waited for it is done.
        unsafe { self.gpu.semaphore_fd.import_semaphore_fd(&info) }?;
        // The driver has it now.
        let _ = fences.into_raw_fd();
        let (commands, readable, drawn) = ([self.commands], [self.readable], [self.drawn]);
        let info = vk::SubmitInfo::default()
            .wait_semaphores(&readable)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
            .command_buffers(&commands)
            .signal_semaphores(&drawn);
        // SAFETY: the fence is not in use, as `wait` found.
        unsafe { device.reset_fences(&[self.idle]) }?;
        {
            let queue = self
                .gpu
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // SAFETY: all in `info` is from this device, and nobody else uses the queue now.
            unsafe { device.queue_submit(*queue, &[info], self.idle) }?;
        }
        let info = vk::SemaphoreGetFdInfoKHR::default()
            .semaphore(self.drawn)
            .handle_type(SYNC_FD);
        // SAFETY: the semaphore was made for this, and a submission signals it.
        let fence = unsafe { self.gpu.semaphore_fd.get_semaphore_fd(&info) }?;
        // The driver says so if it is done already.
        if fence >= 0 {
            // SAFETY: the driver just returned this descriptor, and nothing else has it.
            let fence = unsafe { OwnedFd::from_raw_fd(fence) };
            image
                .set_fence(&fence)
                .context("no fence for a shared image")?;
        }
        Ok(())
    }

    /// Take `image` over from the compositor, or give it back.
    fn hand_over(&self, image: &Image, take: bool) {
        let (ours, theirs) = (self.gpu.queue_family, vk::QUEUE_FAMILY_FOREIGN_EXT);
        let copies = vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image.image)
            .subresource_range(COLOR)
            .new_layout(vk::ImageLayout::GENERAL);
        let barrier = match (take, image.is_new) {
            (true, true) => barrier
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_access_mask(copies),
            (true, false) => barrier
                .old_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(theirs)
                .dst_queue_family_index(ours)
                .dst_access_mask(copies),
            (false, _) => barrier
                .old_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(ours)
                .dst_queue_family_index(theirs)
                .src_access_mask(copies),
        };
        // So that each follows on the one before.
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let none = vk::DependencyFlags::empty();
        let commands = self.commands;
        // SAFETY: the commands are being recorded, and the image is from this device.
        unsafe {
            (self.gpu.device).cmd_pipeline_barrier(commands, all, all, none, &[], &[], &[barrier]);
        };
    }
}

impl Drop for Uploader {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        if self.idle != vk::Fence::null() {
            // A lost GPU counts as done.
            let _ = self.wait();
        }
        // SAFETY: the GPU has finished with all of these. Destroying none of a kind is allowed.
        unsafe { device.destroy_semaphore(self.drawn, None) };
        // SAFETY: as above.
        unsafe { device.destroy_semaphore(self.readable, None) };
        // SAFETY: as above.
        unsafe { device.destroy_fence(self.idle, None) };
        // SAFETY: as above.
        unsafe { device.destroy_command_pool(self.pool, None) };
        // SAFETY: as above.
        unsafe { device.destroy_buffer(self.staging, None) };
        // SAFETY: as above. This also ends the mapping.
        unsafe { device.free_memory(self.memory, None) };
    }
}
