//! Pictures that another process drew, read where they are.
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

use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::os::fd::{IntoRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ash::vk;
use wgpu::hal::api::Vulkan;

use super::gpu::SmartTileGpuEngine;
use super::vram::{FrameMemory, GpuTextureFrame};

/// All there is to know about a picture in the memory of a GPU to read it from elsewhere.
#[derive(Debug)]
pub struct DmabufImage {
    /// The DRM device it was made for.
    pub gpu: u64,
    pub width: u32,
    pub height: u32,
    /// `DRM_FORMAT_*`.
    pub format: u32,
    /// `DRM_FORMAT_MOD_*`: how the pixels are arranged.
    pub modifier: u64,
    /// The pixels, and what the GPU needs besides to read them if they are compressed.
    pub planes: Vec<DmabufPlane>,
}

#[derive(Debug)]
pub struct DmabufPlane {
    pub fd: OwnedFd,
    pub offset: u32,
    pub stride: u32,
}

/// A [`DmabufImage`] the encoder can read. Its pixels change whenever the app draws.
pub struct ImportedImage {
    engine: Arc<SmartTileGpuEngine>,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    pixels: PixelFormat,
}

/// How to read the pixels of a `DRM_FORMAT_*`.
struct PixelFormat {
    texture: wgpu::TextureFormat,
    image: vk::Format,
    /// Red and blue are the other way round than in `texture`.
    rb_swizzle: bool,
    /// The alpha means nothing.
    is_opaque: bool,
}

impl PixelFormat {
    fn new(format: u32) -> Option<Self> {
        let bgra = (wgpu::TextureFormat::Bgra8Unorm, vk::Format::B8G8R8A8_UNORM);
        let rgba = (wgpu::TextureFormat::Rgba8Unorm, vk::Format::R8G8B8A8_UNORM);
        let rgb10 = (
            wgpu::TextureFormat::Rgb10a2Unorm,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        );
        let ((texture, image), rb_swizzle, is_opaque) = match &format.to_le_bytes() {
            b"AR24" => (bgra, false, false),
            b"XR24" => (bgra, false, true),
            b"AB24" => (rgba, false, false),
            b"XB24" => (rgba, false, true),
            b"AB30" => (rgb10, false, false),
            b"XB30" => (rgb10, false, true),
            // wgpu has 10 bits only in the other order.
            b"AR30" => (rgb10, true, false),
            b"XR30" => (rgb10, true, true),
            _ => return None,
        };
        Some(Self {
            texture,
            image,
            rb_swizzle,
            is_opaque,
        })
    }
}

const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
);

impl ImportedImage {
    pub fn new(engine: &Arc<SmartTileGpuEngine>, image: DmabufImage) -> Result<Self> {
        ensure!(engine.supports_dmabuf(), "the GPU cannot import dmabufs");
        ensure!(engine.drm_dev() == Some(image.gpu), "it is on another GPU");
        let pixels = PixelFormat::new(image.format).context("its format is no simple RGB")?;
        let format = pixels.texture;
        ensure!(image.width > 0 && image.height > 0, "it is empty");
        let (width, height) = (image.width, image.height);
        let (raw, memory) = import(engine, pixels.image, image)?;

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hal_desc = wgpu::hal::TextureDescriptor {
            label: Some("app_dmabuf"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        let desc = wgpu::TextureDescriptor {
            label: Some("app_dmabuf"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let memory = wgpu::hal::vulkan::TextureMemory::Dedicated(memory);
        // SAFETY: the engine is a Vulkan one, as `import` found.
        let hal_device =
            unsafe { engine.device().as_hal::<Vulkan>() }.context("the encoder has no Vulkan")?;
        // SAFETY: `import` made the image on this device as `hal_desc` says, and gives it and its
        // memory away.
        let hal_texture = unsafe { hal_device.texture_from_raw(raw, &hal_desc, None, memory) };
        drop(hal_device);
        // The picture is there already: a texture that wgpu takes for uninitialized would lose it.
        let state = wgpu::TextureUses::RESOURCE;
        // SAFETY: made from the same device, and both descriptors say the same. `submit_reading`
        // brings the image into `state` before each use.
        let texture = unsafe {
            engine
                .device()
                .create_texture_from_hal::<Vulkan>(hal_texture, &desc, state)
        };
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            engine: Arc::clone(engine),
            texture,
            view,
            pixels,
        })
    }

    /// The `width`x`height` pixels at `x`, `y`, which `hold` keeps the app from drawing over.
    pub fn frame(
        &self,
        (x, y): (u32, u32),
        (width, height): (u32, u32),
        hold: Arc<dyn std::any::Any + Send + Sync>,
    ) -> GpuTextureFrame {
        GpuTextureFrame {
            engine: Arc::clone(&self.engine),
            texture: self.texture.clone(),
            view: self.view.clone(),
            crop_x: x,
            crop_y: y,
            width,
            height,
            rb_swizzle: self.pixels.rb_swizzle,
            memory: FrameMemory::App {
                is_opaque: self.pixels.is_opaque,
            },
            hold: Some(hold),
        }
    }
}

/// The planes as Vulkan wants them, and the memory they are all in.
fn planes_in_one_buffer(planes: Vec<DmabufPlane>) -> Result<(Vec<vk::SubresourceLayout>, File)> {
    let mut layouts = Vec::with_capacity(planes.len());
    let mut buffer: Option<(u64, File)> = None;
    for plane in planes {
        layouts.push(vk::SubresourceLayout {
            offset: plane.offset.into(),
            row_pitch: plane.stride.into(),
            ..Default::default()
        });
        let file = File::from(plane.fd);
        let inode = file.metadata().context("cannot look at its memory")?.ino();
        match &buffer {
            None => buffer = Some((inode, file)),
            Some((first, _)) => ensure!(*first == inode, "its planes are in different buffers"),
        }
    }
    let (_, file) = buffer.context("it has no planes")?;
    Ok((layouts, file))
}

/// Check that the GPU can read such a picture.
fn check_modifier(
    instance: &ash::Instance,
    gpu: vk::PhysicalDevice,
    format: vk::Format,
    image: &DmabufImage,
) -> Result<()> {
    let count = {
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: `gpu` is of this instance; asks only for the number of entries.
        unsafe { instance.get_physical_device_format_properties2(gpu, format, &mut properties) };
        list.drm_format_modifier_count
    };
    let mut entries = vec![vk::DrmFormatModifierPropertiesEXT::default(); usize::try_from(count)?];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
        .drm_format_modifier_properties(&mut entries);
    let mut properties = vk::FormatProperties2::default().push_next(&mut list);
    // SAFETY: as above, with room for the entries.
    unsafe { instance.get_physical_device_format_properties2(gpu, format, &mut properties) };
    let entry = entries
        .iter()
        .find(|e| e.drm_format_modifier == image.modifier)
        .context("Vulkan does not know its modifier")?;
    ensure!(
        usize::try_from(entry.drm_format_modifier_plane_count)? == image.planes.len(),
        "it has {} planes instead of {}",
        image.planes.len(),
        entry.drm_format_modifier_plane_count
    );

    let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(image.modifier)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(USAGE)
        .push_next(&mut modifier)
        .push_next(&mut external);
    let mut can_do = vk::ExternalImageFormatProperties::default();
    let mut limits = vk::ImageFormatProperties2::default().push_next(&mut can_do);
    // SAFETY: `gpu` is of this instance, and has the extensions the structures belong to.
    unsafe { instance.get_physical_device_image_format_properties2(gpu, &info, &mut limits) }
        .context("the GPU cannot read pictures like it")?;
    let max = limits.image_format_properties.max_extent;
    ensure!(
        image.width <= max.width && image.height <= max.height,
        "it is too large"
    );
    let features = can_do.external_memory_properties.external_memory_features;
    ensure!(
        features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
        "the GPU cannot import pictures like it"
    );
    Ok(())
}

/// Make a Vulkan image of `image`. The caller has to free both results.
fn import(
    engine: &SmartTileGpuEngine,
    format: vk::Format,
    image: DmabufImage,
) -> Result<(vk::Image, vk::DeviceMemory)> {
    // SAFETY: the device is used, not destroyed.
    let hal_device =
        unsafe { engine.device().as_hal::<Vulkan>() }.context("the encoder has no Vulkan")?;
    let device = hal_device.raw_device();
    let instance = hal_device.shared_instance().raw_instance();
    let gpu = hal_device.raw_physical_device();
    check_modifier(instance, gpu, format, &image)?;

    let (width, height, modifier) = (image.width, image.height, image.modifier);
    let (layouts, mut buffer) = planes_in_one_buffer(image.planes)?;
    let buffer_size = buffer
        .seek(SeekFrom::End(0))
        .context("cannot tell the size of its memory")?;

    let mut layout = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(modifier)
        .plane_layouts(&layouts);
    let mut external = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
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
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external)
        .push_next(&mut layout);
    // SAFETY: `info` is complete, and `check_modifier` found that the GPU can do this.
    let raw = unsafe { device.create_image(&info, None) }.context("cannot describe it")?;
    let memory = (|| {
        // SAFETY: made above.
        let needs = unsafe { device.get_image_memory_requirements(raw) };
        // An app may say anything. What it says must not lead beyond its memory.
        ensure!(
            needs.size <= buffer_size,
            "it needs {} bytes but has {buffer_size}",
            needs.size
        );
        import_memory(instance, device, raw, needs, buffer)
    })();
    if memory.is_err() {
        // SAFETY: nothing uses the image yet.
        unsafe { device.destroy_image(raw, None) };
    }
    Ok((raw, memory?))
}

/// Give the image `raw` the memory of `buffer`.
fn import_memory(
    instance: &ash::Instance,
    device: &ash::Device,
    raw: vk::Image,
    needs: vk::MemoryRequirements,
    buffer: File,
) -> Result<vk::DeviceMemory> {
    const DMA_BUF: vk::ExternalMemoryHandleTypeFlags =
        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let fd = OwnedFd::from(buffer).into_raw_fd();
    // Until Vulkan takes it.
    let close = || {
        // SAFETY: the descriptor was given up just above, and nobody else has it.
        unsafe { libc::close(fd) };
    };
    let import = ash::khr::external_memory_fd::Device::new(instance, device);
    let mut possible = vk::MemoryFdPropertiesKHR::default();
    // SAFETY: `fd` is open.
    let asked = unsafe { import.get_memory_fd_properties(DMA_BUF, fd, &mut possible) };
    let types = needs.memory_type_bits & possible.memory_type_bits;
    if asked.is_err() || types == 0 {
        close();
        bail!("the GPU cannot use its memory");
    }
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(raw);
    let mut import = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(DMA_BUF)
        .fd(fd);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(types.trailing_zeros())
        .push_next(&mut import)
        .push_next(&mut dedicated);
    // SAFETY: `info` is complete. On success the memory owns `fd`.
    let memory = match unsafe { device.allocate_memory(&info, None) } {
        Ok(memory) => memory,
        Err(err) => {
            close();
            return Err(err).context("cannot import its memory");
        }
    };
    // SAFETY: both are new, and the memory was made for the image.
    if let Err(err) = unsafe { device.bind_image_memory(raw, memory, 0) } {
        // SAFETY: nothing uses it.
        unsafe { device.free_memory(memory, None) };
        return Err(err).context("cannot use its memory");
    }
    Ok(memory)
}

/// Record that the image of `texture` comes from the app that drew it (`acquire`), or goes back.
///
/// Vulkan has a name for the drivers of other devices, but wgpu does not turn on the extension
/// it is from. The one used stands for other users of the same driver.
pub(super) fn hand_over(
    device: &wgpu::Device,
    texture: &wgpu::Texture,
    acquire: bool,
) -> Option<wgpu::CommandBuffer> {
    // SAFETY: the device is used, not destroyed.
    let hal_device = unsafe { device.as_hal::<Vulkan>() }?;
    // SAFETY: as above.
    let hal_texture = unsafe { texture.as_hal::<Vulkan>() }?;
    // SAFETY: the image is not destroyed either.
    let image = unsafe { hal_texture.raw_handle() };
    let ours = hal_device.queue_family_index();
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let barrier = vk::ImageMemoryBarrier::default()
        .image(image)
        .subresource_range(range);
    let reads = vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
    let readers = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    let (barrier, from, to) = if acquire {
        let barrier = barrier
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(ours)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .dst_access_mask(reads);
        (barrier, vk::PipelineStageFlags::TOP_OF_PIPE, readers)
    } else {
        let barrier = barrier
            .src_queue_family_index(ours)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL);
        (barrier, readers, vk::PipelineStageFlags::BOTTOM_OF_PIPE)
    };
    let raw_device = hal_device.raw_device().clone();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("app_dmabuf_hand_over"),
    });
    let record = |encoder: Option<&mut wgpu::hal::vulkan::CommandEncoder>| {
        // SAFETY: the command buffer is only recorded to.
        let commands = unsafe { encoder?.raw_handle() };
        let none = vk::DependencyFlags::empty();
        // SAFETY: the command buffer is being recorded, and is of the same device as the image,
        // which wgpu takes to be in the layout that readers find it in.
        unsafe {
            raw_device.cmd_pipeline_barrier(commands, from, to, none, &[], &[], &[barrier]);
        }
        Some(())
    };
    // SAFETY: the encoder is used for nothing else.
    unsafe { encoder.as_hal_mut::<Vulkan, _, _>(record) }?;
    Some(encoder.finish())
}
