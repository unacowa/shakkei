//! Zero-Copy VRAM-Resident `SmartTile` Encoder & Vulkan `DMA-BUF` Interop.
//!
//! Keeps per-window `cur_bgra`, `ref_bgra`, and `prev_ref_bgra` permanently in GPU VRAM so
//! hardware-accelerated client `Dmabuf` windows are ingested, scanned, motion-estimated
//! (`1/2-pel` diamond search + scroll detection), DCT/Quant/IDCT/Deblock/SAO-encoded across
//! Full-Res, Half-Res, and Quarter-Res modes, and progressively refined on idle without
//! ever copying full window framebuffers to CPU memory.

use std::collections::HashMap;
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};

use super::dmabuf::hand_over;
use super::encode::scroll::most_voted;
use super::format::MOVED_ABOVE;
use super::gpu::SmartTileGpuEngine;
use super::history::{self, HistoryHeader};
use super::TILE_SIZE;
use crate::pool;

pub const SCAN_FLAG_DIRTY: u32 = 1 << 0;
pub const SCAN_FLAG_OPAQUE: u32 = 1 << 1;
pub const SCAN_FLAG_SOLID: u32 = 1 << 2;
/// Tile differs from the previous frame's ingested source (`cur_bgra` before this ingest).
/// Unlike `SCAN_FLAG_DIRTY` (vs. the possibly-lossy reference), this ignores DCT error.
pub const SCAN_FLAG_SRC_CHANGED: u32 = 1 << 3;
/// Tile exhibits screen-content bimodal flat runs + sharp edges (UI, text, code, icons).
pub const SCAN_FLAG_SCC: u32 = 1 << 4;
/// Tile has real motion (>= 16 pixels changed by >= 6 per channel vs previous source),
/// distinguishing active video from subtle +/-1..3 ambient glow or compositor dither.
pub const SCAN_FLAG_STRONG_MOTION: u32 = 1 << 5;

/// At least two in five pixels have the colour of the one before them, as in the densest text but
/// not in a photo: the tile stays small if it is sent exactly.
pub const SCAN_FLAG_RUNS: u32 = 1 << 6;

pub const FAST_UI_MAX_TILES: usize = 8;

#[inline]
pub const fn qblocks_words_per_tile(scale: u32) -> usize {
    match scale {
        4 => 193,
        2 => 769,
        _ => 3073,
    }
}

pub const CMD_FLAG_WANTS_LOSSY: u32 = 1 << 0;
pub const CMD_FLAG_OPAQUE: u32 = 1 << 1;
pub const CMD_FLAG_SOLID: u32 = 1 << 2;
pub const CMD_FLAG_INTRA_ONLY: u32 = 1 << 3;
pub const CMD_FLAG_SCC: u32 = 1 << 4;
pub const CMD_FLAG_FORCE_FULLRES: u32 = 1 << 5;
/// Prevent `prep_vram_tiles` from applying `MODE_MV_SKIP` to settled refinement tiles.
pub const CMD_FLAG_NO_MV_SKIP: u32 = 1 << 6;
/// Only copy the tile from the previous reference: added by `execute_encode_pass` itself.
const CMD_FLAG_CARRY: u32 = 1 << 7;
/// What the reference holds of the tile is blurred, and may stay so if the tile only moved.
pub const CMD_FLAG_JUST_MOVE: u32 = 1 << 8;
/// What the reference holds of the tile is blurred: moving it is not enough, even if the frame
/// itself only moved.
pub const CMD_FLAG_SHARPEN: u32 = 1 << 9;
/// Send exactly what the frame lacks of the tile once it has moved, and only that.
pub const CMD_FLAG_PARTLY_MOVED: u32 = 1 << 10;
/// Look whether each row of the tile moved, stayed, or is among those kept when they scrolled out
/// of sight.
pub const CMD_FLAG_KNOWN_ROWS: u32 = 1 << 11;
/// Bits of `VramPrepParams::mode`.
const PREP_MODE_LOCAL_MV: u32 = 1 << 0;
const PREP_MODE_SWAPPED: u32 = 1 << 1;
const PREP_MODE_PREV_SOURCE: u32 = 1 << 2;

pub const MV_RESULT_SKIP: u32 = 1 << 31;
pub const MV_RESULT_NEAR_SKIP: u32 = 1 << 30;

/// The client has all rows of the tile. The low bytes say which are where, as the packet does.
/// `MV_RESULT_NEAR_SKIP` is set if it does not have all of them exactly.
pub const MV_RESULT_KNOWN_ROWS: u32 = 1 << 29;

/// The rows of a tile `th` high that did not stay where they were, if the client has them all.
pub(super) fn known_rows(mv_result: u32, th: u32) -> Option<std::ops::Range<u32>> {
    if mv_result & MV_RESULT_KNOWN_ROWS == 0 {
        return None;
    }
    let (from, to) = (mv_result & 127, mv_result >> 8 & 127);
    let moved_above = mv_result & u32::from(MOVED_ABOVE) != 0;
    Some(if moved_above { 0..to } else { from..th })
}

/// The part of a `CMD_FLAG_PARTLY_MOVED` tile to send, from its result: x, y, width and height.
/// `MV_RESULT_NEAR_SKIP` is set if the client does not have the rest exactly.
pub fn new_part(mv_result: u32) -> [u32; 4] {
    let bits = |shift: u32| mv_result >> shift & 63;
    [bits(0), bits(6), bits(12) + 1, bits(18) + 1]
}

const SMART_TILE_VRAM_WGSL: &str = include_str!("shaders/vram.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IngestParamsUniform {
    fb_w: u32,
    fb_h: u32,
    cols: u32,
    rows: u32,
    crop_x: u32,
    crop_y: u32,
    pixel_flags: u32,
    is_keyframe: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScrollParamsUniform {
    fb_w: u32,
    fb_h: u32,
    dx: i32,
    dy: i32,
    predicted: u32,
    skip_ref: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VramPrepParamsUniform {
    pub fb_w: u32,
    pub fb_h: u32,
    pub num_cmds: u32,
    pub scale: u32,
    pub frame_dx: i32,
    pub frame_dy: i32,
    pub has_frame_mv: u32,
    pub mode: u32,
    pub prev_crop_x: u32,
    pub prev_crop_y: u32,
    pub prev_pixel_flags: u32,
    pub kept_rows: u32,
    pub kept_row: u32,
    pub kept_error: u32,
    pub kept_error_lossy: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VramTileCmd {
    pub x0: u32,
    pub y0: u32,
    pub tw: u32,
    pub th: u32,
    pub flags: u32,
    pub batch_idx: u32,
    pub extract_idx: u32,
    pub q_word_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VramTileDesc {
    pub x0: u32,
    pub y0: u32,
    pub tw: u32,
    pub th: u32,
    pub pred_x: u32,
    pub pred_y: u32,
    pub pred_from_prev: u32,
    pub use_inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VramBatchParamsUniform {
    fb_w: u32,
    fb_h: u32,
    num_tiles: u32,
    scale: u32,
    luma_q: [i32; 64],
    chroma_q: [i32; 64],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileSyncParamsUniform {
    fb_w: u32,
    fb_h: u32,
    num_rects: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TileRect {
    pub x0: u32,
    pub y0: u32,
    pub tw: u32,
    pub th: u32,
}

const YUV_WGSL: &str = include_str!("shaders/yuv.wgsl");

pub(crate) struct VramPipelines {
    yuv_bgl: wgpu::BindGroupLayout,
    yuv_pipeline: wgpu::ComputePipeline,
    ingest_bgl: wgpu::BindGroupLayout,
    ingest_pipeline: wgpu::ComputePipeline,
    scroll_bgl: wgpu::BindGroupLayout,
    scroll_pipeline: wgpu::ComputePipeline,
    verify_scroll_pipeline: wgpu::ComputePipeline,
    predict_scroll_pipeline: wgpu::ComputePipeline,
    prep_bgl: wgpu::BindGroupLayout,
    prep_pipeline: wgpu::ComputePipeline,
    batch_bgl: wgpu::BindGroupLayout,
    batch_pipeline: wgpu::ComputePipeline,
    sync_bgl: wgpu::BindGroupLayout,
    sync_pipeline: wgpu::ComputePipeline,
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl VramPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // SAFETY: the shader is part of this crate. It keeps to the bounds of its buffers, and its loops end.
        let shader = unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some("smart_tile_vram.wgsl"),
                    source: wgpu::ShaderSource::Wgsl(SMART_TILE_VRAM_WGSL.into()),
                },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        };

        let ingest_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vram_ingest_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_texture(1),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, true),
            ],
        });
        let ingest_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vram_ingest_pl"),
            bind_group_layouts: &[Some(&ingest_bgl)],
            immediate_size: 0,
        });
        let ingest_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ingest_and_scan_vram_pipeline"),
            layout: Some(&ingest_pl),
            module: &shader,
            entry_point: Some("ingest_and_scan_vram"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let scroll_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vram_scroll_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
            ],
        });
        let scroll_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vram_scroll_pl"),
            bind_group_layouts: &[Some(&scroll_bgl)],
            immediate_size: 0,
        });
        let scroll_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compute_scroll_summaries_pipeline"),
            layout: Some(&scroll_pl),
            module: &shader,
            entry_point: Some("compute_scroll_summaries"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let verify_scroll_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("verify_scroll_mv_pipeline"),
                layout: Some(&scroll_pl),
                module: &shader,
                entry_point: Some("verify_scroll_mv"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let predict_scroll_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("check_predicted_scroll_pipeline"),
                layout: Some(&scroll_pl),
                module: &shader,
                entry_point: Some("check_predicted_scroll"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vram_prep_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_texture(8),
                bgl_storage(9, true),
            ],
        });
        let prep_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vram_prep_pl"),
            bind_group_layouts: &[Some(&prep_bgl)],
            immediate_size: 0,
        });
        let prep_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("prepare_vram_tile_mvs_pipeline"),
            layout: Some(&prep_pl),
            module: &shader,
            entry_point: Some("prepare_vram_tile_mvs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let batch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vram_batch_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
            ],
        });
        let batch_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vram_batch_pl"),
            bind_group_layouts: &[Some(&batch_bgl)],
            immediate_size: 0,
        });
        let batch_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("encode_vram_tiles_batch_pipeline"),
            layout: Some(&batch_pl),
            module: &shader,
            entry_point: Some("encode_vram_tiles_batch"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let sync_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vram_sync_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });
        let sync_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vram_sync_pl"),
            bind_group_layouts: &[Some(&sync_bgl)],
            immediate_size: 0,
        });
        let sync_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sync_vram_tiles_pipeline"),
            layout: Some(&sync_pl),
            module: &shader,
            entry_point: Some("sync_vram_tiles"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let yuv_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bgra_to_yuv.wgsl"),
            source: wgpu::ShaderSource::Wgsl(YUV_WGSL.into()),
        });
        let yuv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vram_yuv_bgl"),
            entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
        });
        let yuv_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vram_yuv_pl"),
            bind_group_layouts: &[Some(&yuv_bgl)],
            immediate_size: 0,
        });
        let yuv_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bgra_to_yuv_pipeline"),
            layout: Some(&yuv_pl),
            module: &yuv_shader,
            entry_point: Some("bgra_to_yuv"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            yuv_bgl,
            yuv_pipeline,
            ingest_bgl,
            ingest_pipeline,
            scroll_bgl,
            scroll_pipeline,
            verify_scroll_pipeline,
            predict_scroll_pipeline,
            prep_bgl,
            prep_pipeline,
            batch_bgl,
            batch_pipeline,
            sync_bgl,
            sync_pipeline,
        }
    }
}

/// Who else has to do with the memory of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameMemory {
    /// Nobody.
    Private,
    /// We made it, and another API draws to it.
    Shared,
    /// It is an app's (see `dmabuf.rs`). If `is_opaque`, there is no meaning in its alpha.
    App { is_opaque: bool },
}

/// GPU texture frame descriptor passed to `SmartTileEncoder::encode_gpu_texture`.
#[derive(Clone)]
pub struct GpuTextureFrame {
    pub engine: Arc<SmartTileGpuEngine>,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub crop_x: u32,
    pub crop_y: u32,
    pub width: u32,
    pub height: u32,
    pub rb_swizzle: bool,
    pub memory: FrameMemory,
    /// Keeps the texture from being drawn to again. Without it, the frame is not used once the
    /// next one is there.
    pub hold: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl std::fmt::Debug for GpuTextureFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTextureFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("crop_x", &self.crop_x)
            .field("crop_y", &self.crop_y)
            .field("rb_swizzle", &self.rb_swizzle)
            .finish()
    }
}

/// Exported Vulkan linear `DMA-BUF` texture shared between compositor GLES rendering and `wgpu`.
pub struct ExportedDmabufTexture {
    pub engine: Arc<SmartTileGpuEngine>,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub offset: u32,
    pub bgra_format: bool,
}

/// A frame as YUV in memory the CPU can read, on any thread.
pub struct YuvCopy {
    buffer: wgpu::Buffer,
    bytes: u64,
    /// Bytes per row.
    pub stride: usize,
}

/// The size of a frame as YUV: 4:4:4 if it has half the size, else 4:2:0.
fn yuv_bytes(stride_words: u32, rows: u32, half_size: bool) -> u64 {
    let luma = u64::from(stride_words) * 4 * u64::from(rows);
    if half_size {
        luma * 3
    } else {
        luma / 2 * 3
    }
}

impl YuvCopy {
    /// Pass `consume` the three planes, one after the other.
    pub fn read<R>(&self, consume: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let mapped = self.buffer.slice(..self.bytes).get_mapped_range().ok()?;
        Some(consume(&mapped))
    }
}

impl ExportedDmabufTexture {
    /// Allocate a `DRM_FORMAT_MOD_LINEAR` Vulkan `VkImage` backed by exportable `DMA_BUF_EXT`
    /// memory, returning `(ExportedDmabufTexture, OwnedFd)` for import into EGL/GLES (`Dmabuf`).
    /// `cpu_writable` memory can be mapped to write frames into it; `None` if the GPU has none
    /// that both it and the CPU are fast with.
    #[cfg(unix)]
    pub fn try_allocate(
        engine: Arc<SmartTileGpuEngine>,
        width: u32,
        height: u32,
        bgra_format: bool,
        cpu_writable: bool,
    ) -> Option<(Self, OwnedFd)> {
        use ash::vk;

        if width == 0 || height == 0 || !engine.supports_dmabuf() {
            return None;
        }

        let wgpu_format = if bgra_format {
            wgpu::TextureFormat::Bgra8Unorm
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let vk_format = if bgra_format {
            vk::Format::B8G8R8A8_UNORM
        } else {
            vk::Format::R8G8B8A8_UNORM
        };

        // SAFETY: the image and its memory are made here from the device of `engine`, with the size and
        // format that `hal_desc` says. They are destroyed on failure, and given to the texture
        // otherwise. Nobody else owns the file descriptor.
        let (hal_tex, fd, stride, offset) = unsafe {
            let hal_dev = engine.device().as_hal::<wgpu::hal::api::Vulkan>()?;
            let raw_dev = hal_dev.raw_device();
            let raw_inst = hal_dev.shared_instance().raw_instance();
            let phys = hal_dev.raw_physical_device();

            let modifiers = [0u64]; // DRM_FORMAT_MOD_LINEAR
            let mut mod_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
                .drm_format_modifiers(&modifiers);
            let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);

            let img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk_format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .usage(
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut ext_mem_img)
                .push_next(&mut mod_list);

            let vk_img = raw_dev.create_image(&img_info, None).ok()?;
            let mem_reqs = raw_dev.get_image_memory_requirements(vk_img);
            let mem_props = raw_inst.get_physical_device_memory_properties(phys);

            let find_mem = |req_flags: vk::MemoryPropertyFlags| -> Option<u32> {
                for (i, mt) in mem_props.memory_types_as_slice().iter().enumerate() {
                    if (mem_reqs.memory_type_bits & (1 << i)) != 0
                        && mt.property_flags.contains(req_flags)
                    {
                        return Some(i as u32);
                    }
                }
                None
            };
            let mem_type = if cpu_writable {
                // An integrated GPU reads main memory as fast as its own. That is often small and
                // full, so more frames there would push out what the GPU works on.
                let integrated = raw_inst.get_physical_device_properties(phys).device_type
                    == vk::PhysicalDeviceType::INTEGRATED_GPU;
                let visible =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                integrated.then(|| find_mem(visible)).flatten()
            } else {
                find_mem(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .or_else(|| find_mem(vk::MemoryPropertyFlags::empty()))
            };
            let Some(mem_type_index) = mem_type else {
                raw_dev.destroy_image(vk_img, None);
                return None;
            };

            let mut export_info = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(vk_img);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(mem_reqs.size)
                .memory_type_index(mem_type_index)
                .push_next(&mut export_info)
                .push_next(&mut dedicated_info);

            let vk_mem = match raw_dev.allocate_memory(&alloc_info, None) {
                Ok(m) => m,
                Err(_) => {
                    raw_dev.destroy_image(vk_img, None);
                    return None;
                }
            };
            if raw_dev.bind_image_memory(vk_img, vk_mem, 0).is_err() {
                raw_dev.free_memory(vk_mem, None);
                raw_dev.destroy_image(vk_img, None);
                return None;
            }

            let subres = vk::ImageSubresource {
                aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                mip_level: 0,
                array_layer: 0,
            };
            let layout = raw_dev.get_image_subresource_layout(vk_img, subres);
            let stride_u32 = u32::try_from(layout.row_pitch).ok()?;
            let offset_u32 = u32::try_from(layout.offset).ok()?;

            let ext_fd_loader = ash::khr::external_memory_fd::Device::new(raw_inst, raw_dev);
            let get_fd_info = vk::MemoryGetFdInfoKHR::default()
                .memory(vk_mem)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let raw_fd = match ext_fd_loader.get_memory_fd(&get_fd_info) {
                Ok(fd) => fd,
                Err(_) => {
                    raw_dev.free_memory(vk_mem, None);
                    raw_dev.destroy_image(vk_img, None);
                    return None;
                }
            };
            let owned_fd = OwnedFd::from_raw_fd(raw_fd);

            let hal_desc = wgpu::hal::TextureDescriptor {
                label: Some("exported_dmabuf_tex"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu_format,
                usage: wgpu::TextureUses::RESOURCE
                    | wgpu::TextureUses::COPY_SRC
                    | wgpu::TextureUses::COPY_DST,
                memory_flags: wgpu::hal::MemoryFlags::empty(),
                view_formats: Vec::new(),
            };
            let hal_texture = hal_dev.texture_from_raw(
                vk_img,
                &hal_desc,
                None,
                wgpu::hal::vulkan::TextureMemory::Dedicated(vk_mem),
            );
            (hal_texture, owned_fd, stride_u32, offset_u32)
        };

        let wgpu_desc = wgpu::TextureDescriptor {
            label: Some("exported_dmabuf_wgpu_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        // SAFETY: `hal_tex` was made from the same device, and both descriptors say the same.
        let texture = unsafe {
            engine
                .device()
                .create_texture_from_hal::<wgpu::hal::api::Vulkan>(
                    hal_tex,
                    &wgpu_desc,
                    wgpu::TextureUses::UNINITIALIZED,
                )
        };
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        Some((
            Self {
                engine,
                texture,
                view,
                width,
                height,
                stride,
                offset,
                bgra_format,
            },
            fd,
        ))
    }
}

/// Ingest bind groups kept per window. Each keeps its frame's texture (and dmabuf) alive,
/// and every live dmabuf makes each GPU submission slightly more expensive.
const INGEST_BG_CACHE_LEN: usize = 4;

/// Fewer changed tiles than this are never searched for a scroll (as in `vram.wgsl`).
pub const SCROLL_MIN_TILES: usize = 12;

/// Words behind the line summaries in `scroll_buf` for the scroll checks' results.
const SCROLL_CHECK_WORDS: usize = 12;

/// Write `bytes` to `buffer` unless they are what was last written (`last`).
fn write_uniform_if_changed(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    last: &mut Vec<u8>,
    bytes: &[u8],
) {
    if last.as_slice() == bytes {
        return;
    }
    queue.write_buffer(buffer, 0, bytes);
    last.clear();
    last.extend_from_slice(bytes);
}

/// Build a Vulkan memory-visibility barrier command buffer (`MEMORY_WRITE -> SHADER_READ`)
/// so external GLES/EGL writes to a shared `DMA-BUF` invalidate Vulkan L0/L1/GL2 caches.
fn build_external_memory_barrier_cmd(device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
    #[cfg(unix)]
    // SAFETY: the barrier is recorded into a command buffer of the same device that is being
    // recorded, and it changes nothing that wgpu keeps track of.
    unsafe {
        use ash::vk;
        let hal_dev = device.as_hal::<wgpu::hal::api::Vulkan>()?;
        let raw_dev = hal_dev.raw_device().clone();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ext_dmabuf_barrier_enc"),
        });
        let recorded = enc.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal_enc| {
            let hal_enc = hal_enc?;
            let mem_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ);
            raw_dev.cmd_pipeline_barrier(
                hal_enc.raw_handle(),
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mem_barrier],
                &[],
                &[],
            );
            Some(())
        });
        recorded?;
        Some(enc.finish())
    }
    #[cfg(not(unix))]
    {
        let _ = device;
        None
    }
}

/// Submit `enc`, which reads `frame`.
fn submit_reading(
    engine: &SmartTileGpuEngine,
    enc: wgpu::CommandEncoder,
    frame: Option<&GpuTextureFrame>,
) {
    let dev = engine.device();
    let (before, after) = match frame.map(|f| (f.memory, &f.texture)) {
        None | Some((FrameMemory::Private, _)) => (None, None),
        Some((FrameMemory::Shared, _)) => (build_external_memory_barrier_cmd(dev), None),
        Some((FrameMemory::App { .. }, texture)) => (
            hand_over(dev, texture, true),
            hand_over(dev, texture, false),
        ),
    };
    let commands = [before, Some(enc.finish()), after];
    engine.queue().submit(commands.into_iter().flatten());
}

impl GpuTextureFrame {
    /// How the shaders have to read the pixels (`PIXELS_*` in `vram.wgsl`).
    fn pixel_flags(&self) -> u32 {
        let no_alpha = self.memory == FrameMemory::App { is_opaque: true };
        u32::from(self.rb_swizzle) | (u32::from(no_alpha) << 1)
    }

    /// Read the cropped `GpuTextureFrame` back into tightly-packed CPU `BGRA` bytes
    /// via a single `copy_texture_to_buffer` staging transfer (no temporary `VramWindowState`).
    /// Used only for startup zero-copy probing and rare cold fallbacks (`Snapshot`, `Lz4Delta`, etc.).
    pub fn read_to_cpu_bgra(&self) -> Option<Vec<u8>> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        if !self.texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            return None;
        }
        let tex_size = self.texture.size();
        if self.crop_x.checked_add(self.width)? > tex_size.width
            || self.crop_y.checked_add(self.height)? > tex_size.height
        {
            return None;
        }
        let dev = self.engine.device();
        let row_bytes = (self.width as usize).checked_mul(4)?;
        let total_bytes = row_bytes.checked_mul(self.height as usize)?;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded_row_bytes = row_bytes.checked_add(align - 1)? & !(align - 1);
        let staging_size = (padded_row_bytes as u64).checked_mul(self.height as u64)?;
        if staging_size == 0 || staging_size > dev.limits().max_buffer_size {
            return None;
        }

        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_readback_staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_frame_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: self.crop_x,
                    y: self.crop_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(u32::try_from(padded_row_bytes).ok()?),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        if matches!(self.memory, FrameMemory::App { .. }) {
            // Where the encoder expects it.
            let back = wgpu::wgt::TextureTransition {
                texture: &self.texture,
                selector: None,
                state: wgpu::TextureUses::RESOURCE,
            };
            enc.transition_resources(std::iter::empty(), std::iter::once(back));
        }
        submit_reading(&self.engine, enc, Some(self));

        let slice = staging.slice(0..staging_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let poll_ok = dev.poll(wgpu::PollType::wait_indefinitely()).is_ok();
        let map_res = if poll_ok {
            rx.recv().ok().and_then(|r| r.ok())
        } else {
            rx.try_recv().ok().and_then(|r| r.ok())
        };
        if map_res.is_none() {
            drop(staging);
            let _ = dev.poll(wgpu::PollType::Poll);
            return None;
        }
        let mut out = vec![0u8; total_bytes];
        let ok = match slice.get_mapped_range() {
            Ok(mapped) => {
                if padded_row_bytes == row_bytes {
                    out.copy_from_slice(&mapped[..total_bytes]);
                } else {
                    for y in 0..self.height as usize {
                        let src_off = y * padded_row_bytes;
                        let dst_off = y * row_bytes;
                        out[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&mapped[src_off..src_off + row_bytes]);
                    }
                }
                true
            }
            Err(_) => false,
        };
        staging.unmap();
        drop(staging);
        let _ = dev.poll(wgpu::PollType::Poll);
        if !ok {
            return None;
        }
        if self.texture.format() == wgpu::TextureFormat::Rgb10a2Unorm {
            for px in out.as_chunks_mut::<4>().0 {
                let bits = u32::from_le_bytes(*px);
                let color = |shift: u32| (((bits >> shift & 0x3FF) * 255 + 511) / 1023) as u8;
                *px = [color(20), color(10), color(0), (bits >> 30) as u8 * 85];
            }
        }
        // The copy has the bytes in the order of the format, not as a shader gets them.
        let is_rgba = self.texture.format() == wgpu::TextureFormat::Rgba8Unorm;
        if self.rb_swizzle != is_rgba {
            for px in out.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        if self.memory == (FrameMemory::App { is_opaque: true }) {
            for px in out.as_chunks_mut::<4>().0 {
                px[3] = 0xFF;
            }
        }
        Some(out)
    }
}

/// The rows that scrolled out of sight, as the client has them.
struct KeptRows {
    pixels: wgpu::Buffer,
    /// The row that belongs to the top of the frame.
    row: u32,
    /// The rows of the frame between which its contents move, as far as was seen.
    region: Option<(u32, u32)>,
    /// The client does not know of them yet.
    fresh: bool,
    used: Instant,
}

/// Of two edges of what moves, the one further out. But if they are in the same row of tiles, an edge
/// between tiles, or of the window, only says that the rest of them is blank.
fn outer_edge(a: u32, b: u32, height: u32, further_out: fn(u32, u32) -> u32) -> u32 {
    let is_vague = |edge: u32| edge.is_multiple_of(TILE_SIZE) || edge == height;
    if is_vague(a) != is_vague(b) && a.abs_diff(b) < TILE_SIZE {
        if is_vague(a) {
            b
        } else {
            a
        }
    } else {
        further_out(a, b)
    }
}

/// The client forgets the rows some time after the last scroll, and must never do so first.
const KEPT_ROWS_TTL: Duration = Duration::from_secs(30);

/// Per-window VRAM-resident state owned by `SmartTileEncoder`.
pub struct VramWindowState {
    engine: Arc<SmartTileGpuEngine>,
    width: u32,
    height: u32,
    frame_capacity: u64,
    cur_buf: Option<wgpu::Buffer>,
    ref_buf: Option<wgpu::Buffer>,
    prev_ref_buf: Option<wgpu::Buffer>,
    kept: Option<KeptRows>,

    ingest_uniform: wgpu::Buffer,
    /// Bytes last written to `ingest_uniform`/`scroll_uniform`, so unchanged parameters
    /// aren't re-uploaded every frame (each `write_buffer` costs a staging buffer and an
    /// extra command buffer at submit).
    last_ingest_uniform: Vec<u8>,
    last_scroll_uniform: Vec<u8>,
    /// Ingest bind groups by frame view and bound buffers (see `INGEST_BG_CACHE_LEN`).
    ingest_bg_cache: Vec<(wgpu::TextureView, [wgpu::Buffer; 4], wgpu::BindGroup)>,
    scroll_bg_cache: Option<([wgpu::Buffer; 4], wgpu::BindGroup)>,
    scroll_uniform: wgpu::Buffer,
    prep_uniform: wgpu::Buffer,
    batch_uniform: wgpu::Buffer,
    sync_uniform: wgpu::Buffer,
    dummy_buf: wgpu::Buffer,
    dummy_view: wgpu::TextureView,

    /// The frame ingested last, and the one before it. Held only while the window scrolls.
    last_frame: Option<GpuTextureFrame>,
    prev_frame: Option<GpuTextureFrame>,

    tiles_capacity: usize,
    /// The tiles to scan, and those last written to it.
    scan_list_buf: Option<wgpu::Buffer>,
    last_scan_list: Vec<u8>,
    scan_buf: Option<wgpu::Buffer>,
    scan_staging: Option<wgpu::Buffer>,
    /// `SCAN_FLAG_*` and colour of every tile of the last frame, or 0 if it was not scanned.
    scan_host: Vec<u32>,

    scroll_capacity_u32: usize,
    scroll_buf: Option<wgpu::Buffer>,
    scroll_staging: Option<wgpu::Buffer>,
    scroll_host: Vec<u32>,
    /// `scroll_host` describes the previous frame.
    scroll_host_is_last: bool,
    /// See `mark_reference_stale`.
    reference_stale: bool,
    /// Accept only moves that explain most of the change, as there is a cheap alternative.
    pub strict_scroll: bool,
    /// The previous frame's scroll, likely to be this frame's too.
    last_scroll_mv: Option<(i16, i16)>,
    #[cfg(test)]
    pub predicted_scrolls: usize,

    cmd_capacity: usize,
    cmds_buf: Option<wgpu::Buffer>,
    mv_res_buf: Option<wgpu::Buffer>,
    mv_res_staging: Option<wgpu::Buffer>,

    lossy_capacity: usize,
    qblocks_byte_capacity: u64,
    descs_buf: Option<wgpu::Buffer>,
    qblocks_buf: Option<wgpu::Buffer>,
    qblocks_staging: Option<wgpu::Buffer>,

    extract_capacity: usize,
    extract_buf: Option<wgpu::Buffer>,
    extract_staging: Option<wgpu::Buffer>,
    fast_extract_host: Vec<u8>,

    rects_capacity: usize,
    rects_buf: Option<wgpu::Buffer>,
    scatter_buf: Option<wgpu::Buffer>,
    upload_buf: Option<wgpu::Buffer>,
    /// Fail the next upload, to test what then happens.
    #[cfg(test)]
    pub fail_upload: bool,
    /// Output of the YUV conversion.
    yuv_buf: Option<wgpu::Buffer>,
    /// Buffers for host-readable copies of it that nobody reads.
    yuv_staging: Vec<wgpu::Buffer>,
    /// The next frame will likely be read as YUV, of half the size if `true`, so the scan should
    /// convert it along the way.
    pub expect_picture: Option<bool>,
    /// The current frame was converted that way to this copy, which was not read yet.
    yuv_ready: Option<(bool, wgpu::Buffer)>,
}

/// A buffer for shader output and the buffer the CPU reads it from. They are the same one if the
/// GPU shares its memory with the CPU, which saves the copy (see `copy_to_staging`).
fn create_output_buffers(
    engine: &SmartTileGpuEngine,
    label: &'static str,
    size: u64,
) -> (Option<wgpu::Buffer>, Option<wgpu::Buffer>) {
    let create = |usage| {
        engine.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    if engine.maps_storage_buffers() {
        let buf = create(output | wgpu::BufferUsages::MAP_READ);
        return (Some(buf.clone()), Some(buf));
    }
    let staging = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
    (Some(create(output)), Some(create(staging)))
}

fn copy_to_staging(
    enc: &mut wgpu::CommandEncoder,
    output: &wgpu::Buffer,
    staging: &wgpu::Buffer,
    bytes: u64,
) {
    if output != staging {
        enc.copy_buffer_to_buffer(output, 0, staging, 0, bytes);
    }
}

impl VramWindowState {
    pub fn new(engine: Arc<SmartTileGpuEngine>) -> Self {
        let dev = engine.device();
        let mk_uni = |label: &str, size: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let dummy_view = dev
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("vram_dummy_tex"),
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vram_dummy_buf"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            last_ingest_uniform: Vec::new(),
            last_scroll_uniform: Vec::new(),
            ingest_bg_cache: Vec::new(),
            scroll_bg_cache: None,
            ingest_uniform: mk_uni(
                "vram_ingest_uni",
                std::mem::size_of::<IngestParamsUniform>(),
            ),
            scroll_uniform: mk_uni(
                "vram_scroll_uni",
                std::mem::size_of::<ScrollParamsUniform>(),
            ),
            prep_uniform: mk_uni(
                "vram_prep_uni",
                std::mem::size_of::<VramPrepParamsUniform>(),
            ),
            batch_uniform: mk_uni(
                "vram_batch_uni",
                std::mem::size_of::<VramBatchParamsUniform>(),
            ),
            sync_uniform: mk_uni(
                "vram_sync_uni",
                std::mem::size_of::<TileSyncParamsUniform>(),
            ),
            dummy_buf,
            dummy_view,
            last_frame: None,
            prev_frame: None,
            engine,
            width: 0,
            height: 0,
            frame_capacity: 0,
            cur_buf: None,
            ref_buf: None,
            prev_ref_buf: None,
            kept: None,
            tiles_capacity: 0,
            scan_list_buf: None,
            last_scan_list: Vec::new(),
            scan_buf: None,
            scan_staging: None,
            scan_host: Vec::new(),
            scroll_capacity_u32: 0,
            scroll_buf: None,
            scroll_staging: None,
            scroll_host: Vec::new(),
            scroll_host_is_last: false,
            reference_stale: false,
            strict_scroll: false,
            last_scroll_mv: None,
            #[cfg(test)]
            predicted_scrolls: 0,
            cmd_capacity: 0,
            cmds_buf: None,
            mv_res_buf: None,
            mv_res_staging: None,
            lossy_capacity: 0,
            qblocks_byte_capacity: 0,
            descs_buf: None,
            qblocks_buf: None,
            qblocks_staging: None,
            extract_capacity: 0,
            extract_buf: None,
            extract_staging: None,
            fast_extract_host: Vec::new(),
            rects_capacity: 0,
            rects_buf: None,
            scatter_buf: None,
            upload_buf: None,
            #[cfg(test)]
            fail_upload: false,
            yuv_buf: None,
            yuv_staging: Vec::new(),
            expect_picture: None,
            yuv_ready: None,
        }
    }

    pub fn ensure_dimensions(&mut self, width: u32, height: u32) -> bool {
        let Some(frame_bytes) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
        else {
            return false;
        };
        if frame_bytes == 0 {
            return false;
        }
        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let total_tiles = cols * rows;
        if total_tiles == 0 || total_tiles > 65535 {
            return false;
        }

        if (width, height) != (self.width, self.height) {
            // Frames of the old size won't come back, and buffers may be reallocated below;
            // don't keep their textures and buffers alive in cached bind groups.
            self.ingest_bg_cache.clear();
            self.scroll_bg_cache = None;
            self.last_scroll_mv = None;
            self.kept = None;
        }

        let dev = self.engine.device();
        let frame_u64 = frame_bytes as u64;
        let shrink_frame = self.frame_capacity > 4 * 1024 * 1024
            && frame_u64.saturating_mul(4) <= self.frame_capacity;
        if self.frame_capacity < frame_u64 || shrink_frame {
            let cap = frame_u64.next_power_of_two().max(4 * 1024 * 1024);
            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST;
            self.cur_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_win_cur"),
                size: cap,
                usage,
                mapped_at_creation: false,
            }));
            self.ref_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_win_ref"),
                size: cap,
                usage,
                mapped_at_creation: false,
            }));
            self.prev_ref_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_win_prev_ref"),
                size: cap,
                usage,
                mapped_at_creation: false,
            }));
            self.frame_capacity = cap;
            if shrink_frame {
                // Drop oversized tile-batch buffers grown for the larger resolution.
                self.lossy_capacity = 0;
                self.qblocks_byte_capacity = 0;
                self.descs_buf = None;
                self.qblocks_buf = None;
                self.qblocks_staging = None;
                self.extract_capacity = 0;
                self.extract_buf = None;
                self.extract_staging = None;
                self.rects_capacity = 0;
                self.rects_buf = None;
                self.scatter_buf = None;
                self.upload_buf = None;
            }
        }

        let shrink_tiles =
            self.tiles_capacity > 256 && total_tiles.saturating_mul(4) <= self.tiles_capacity;
        if self.tiles_capacity < total_tiles || shrink_tiles {
            let cap = total_tiles.next_power_of_two().max(256);
            let bytes = ((2 + cap * 2) * 4) as u64;
            self.scan_list_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_scan_list_buf"),
                size: (cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.last_scan_list.clear();
            self.scan_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_scan_buf"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scan_staging = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_scan_staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.tiles_capacity = cap;
        }

        let scroll_u32 = (width as usize + height as usize) * 4 + SCROLL_CHECK_WORDS;
        let shrink_scroll = self.scroll_capacity_u32 > 4096
            && scroll_u32.saturating_mul(4) <= self.scroll_capacity_u32;
        if self.scroll_capacity_u32 < scroll_u32 || shrink_scroll {
            let cap = scroll_u32.next_power_of_two().max(4096);
            let bytes = (cap * 4) as u64;
            self.scroll_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_scroll_buf"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.scroll_staging = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_scroll_staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scroll_capacity_u32 = cap;
        }

        if self.cmd_capacity == 0 {
            let cap = 128usize;
            self.cmds_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_cmds_buf"),
                size: (cap * std::mem::size_of::<VramTileCmd>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.mv_res_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_mv_res_buf"),
                size: (cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.mv_res_staging = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_mv_res_staging"),
                size: (cap * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.cmd_capacity = cap;
        }

        if self.extract_capacity == 0 {
            let cap = 16usize;
            let ex_bytes = (cap * 8192 * 4) as u64;
            (self.extract_buf, self.extract_staging) =
                create_output_buffers(&self.engine, "vram_extract_buf", ex_bytes);
            self.extract_capacity = cap;
        }

        self.width = width;
        self.height = height;
        true
    }

    /// Resize VRAM `ref_buf` and `cur_buf` from `(self.width, self.height)` to `(new_w, new_h)`
    /// while preserving the 2D overlapping rectangle `(0..min_w, 0..min_h)` and zero-filling any
    /// newly exposed right/bottom strips. Returns `false` if there is no prior VRAM frame to preserve.
    pub fn resize_preserve_overlap(&mut self, new_w: u32, new_h: u32) -> bool {
        if self.width == 0 || self.height == 0 || new_w == 0 || new_h == 0 {
            return false;
        }
        if self.width == new_w && self.height == new_h {
            return self.ref_buf.is_some() && self.cur_buf.is_some();
        }
        let (Some(old_ref), Some(old_cur)) = (self.ref_buf.clone(), self.cur_buf.clone()) else {
            return false;
        };
        let old_w = self.width;
        let old_h = self.height;
        if !self.ensure_dimensions(new_w, new_h) {
            return false;
        }
        let (Some(new_ref), Some(new_cur), Some(scratch)) = (
            self.ref_buf.as_ref(),
            self.cur_buf.as_ref(),
            self.prev_ref_buf.as_ref(),
        ) else {
            return false;
        };

        let copy_row_bytes = (old_w.min(new_w) as u64) * 4;
        let copy_h = old_h.min(new_h) as u64;
        let old_stride = (old_w as u64) * 4;
        let new_stride = (new_w as u64) * 4;
        let old_bytes = old_stride * (old_h as u64);
        let new_bytes = new_stride * (new_h as u64);

        let dev = self.engine.device();
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_resize_overlap_enc"),
        });

        let copy_2d = |enc: &mut wgpu::CommandEncoder,
                       old_buf: &wgpu::Buffer,
                       new_buf: &wgpu::Buffer,
                       scratch: &wgpu::Buffer| {
            if old_buf == new_buf {
                enc.copy_buffer_to_buffer(old_buf, 0, scratch, 0, old_bytes);
                enc.clear_buffer(new_buf, 0, Some(new_bytes));
                for y in 0..copy_h {
                    enc.copy_buffer_to_buffer(
                        scratch,
                        y * old_stride,
                        new_buf,
                        y * new_stride,
                        copy_row_bytes,
                    );
                }
            } else {
                enc.clear_buffer(new_buf, 0, Some(new_bytes));
                for y in 0..copy_h {
                    enc.copy_buffer_to_buffer(
                        old_buf,
                        y * old_stride,
                        new_buf,
                        y * new_stride,
                        copy_row_bytes,
                    );
                }
            }
        };

        copy_2d(&mut enc, &old_ref, new_ref, scratch);
        copy_2d(&mut enc, &old_cur, new_cur, scratch);
        self.engine.queue().submit(Some(enc.finish()));
        drop(old_ref);
        drop(old_cur);
        let _ = self.engine.device().poll(wgpu::PollType::Poll);
        true
    }

    /// Upload CPU `ref_bgra` into VRAM `ref_buf` (used only if switching from `wl_shm` to `dmabuf`).
    pub fn upload_ref_bgra(&mut self, width: u32, height: u32, ref_bgra: &[u8]) -> bool {
        if !self.ensure_dimensions(width, height) {
            return false;
        }
        let Some(ref_buf) = self.ref_buf.as_ref() else {
            return false;
        };
        self.engine.queue().write_buffer(ref_buf, 0, ref_bgra);
        self.last_scroll_mv = None;
        self.kept = None;
        self.engine.queue().submit(std::iter::empty());
        let _ = self.engine.device().poll(wgpu::PollType::Poll);
        true
    }

    fn download_vram_buffer(&self, src: &wgpu::Buffer) -> Option<Vec<u8>> {
        let bytes = (self.width as u64)
            .checked_mul(self.height as u64)?
            .checked_mul(4)?;
        let dev = self.engine.device();
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vram_dl_staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_dl_enc"),
        });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
        self.engine.queue().submit(Some(enc.finish()));
        let slice = staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let out = slice.get_mapped_range().ok()?.to_vec();
        staging.unmap();
        Some(out)
    }

    pub fn download_cur_bgra(&self) -> Option<Vec<u8>> {
        self.download_vram_buffer(self.cur_buf.as_ref()?)
    }

    pub fn download_ref_bgra(&self) -> Option<Vec<u8>> {
        self.download_vram_buffer(self.ref_buf.as_ref()?)
    }

    /// Return the latest `SCAN_FLAG_*` word recorded for tile `tidx` by `ingest_and_scan`.
    #[inline]
    pub fn scan_flags(&self, tidx: usize) -> u32 {
        self.scan_host.get(tidx * 2).copied().unwrap_or(0)
    }

    /// The reference lacks the previous picture, so the next scan must not search it for a scroll.
    pub fn mark_reference_stale(&mut self) {
        self.reference_stale = true;
    }

    /// Hold on to the frame just ingested, to see what the next one moved of it.
    pub fn hold_frame(&mut self, frame: &GpuTextureFrame) {
        self.last_frame = frame.hold.is_some().then(|| frame.clone());
    }

    /// Whether the frame before the one just ingested was held.
    pub fn holds_previous_frame(&self) -> bool {
        self.prev_frame.is_some()
    }

    #[cfg(test)]
    pub(crate) fn holds_a_frame(&self) -> bool {
        self.last_frame.is_some() || self.prev_frame.is_some()
    }

    /// Give back the frame before the one just encoded.
    pub fn release_previous_frame(&mut self) {
        self.prev_frame = None;
    }

    /// Give back the frames held.
    pub fn release_frames(&mut self) {
        self.last_frame = None;
        self.prev_frame = None;
    }

    /// Pass 1: Ingest `GpuTextureFrame` into `cur_buf`, scan dirty/opaque/solid tiles,
    /// optimistically extract up to `FAST_UI_MAX_TILES` non-solid UI tiles, and optionally
    /// compute scroll hashes/profiles in the same GPU submit.
    ///
    /// Only the `tiles` are read. The others must have the pixels of the frame before, and be exact
    /// in the reference.
    pub fn ingest_and_scan(
        &mut self,
        frame: &GpuTextureFrame,
        tiles: &[u32],
        is_keyframe: bool,
        probe_scroll: bool,
        enable_fast_ui: bool,
    ) -> Option<(&[u32], Option<(i16, i16)>, &[u8])> {
        if !Arc::ptr_eq(&self.engine, &frame.engine) {
            *self = Self::new(Arc::clone(&frame.engine));
        }
        if !self.ensure_dimensions(frame.width, frame.height) {
            return None;
        }
        self.prev_frame = self
            .last_frame
            .take()
            .filter(|f| (f.width, f.height) == (frame.width, frame.height));
        let cols = frame.width.div_ceil(TILE_SIZE);
        let rows = frame.height.div_ceil(TILE_SIZE);
        let total_tiles = (cols * rows) as usize;
        if tiles.iter().any(|&t| t as usize >= total_tiles) {
            return None;
        }
        let do_scroll = probe_scroll
            && !is_keyframe
            && frame.width >= 192
            && frame.height >= 192
            && tiles.len() >= SCROLL_MIN_TILES;
        let do_fast_ui = enable_fast_ui && !is_keyframe;
        self.yuv_staging
            .extend(self.yuv_ready.take().map(|(_, copy)| copy));
        let expect_picture = self.expect_picture.take();
        let stale = std::mem::take(&mut self.reference_stale);
        let predicted_mv = self.last_scroll_mv.take().filter(|_| do_scroll && !stale);
        let had_summaries = std::mem::take(&mut self.scroll_host_is_last);

        let engine = Arc::clone(&self.engine);
        let dev = engine.device();
        let queue = engine.queue();
        let pipes = engine.vram_pipelines();

        let ingest_flags = u32::from(is_keyframe) | (u32::from(do_fast_ui) << 1);
        let ingest_uni = IngestParamsUniform {
            fb_w: frame.width,
            fb_h: frame.height,
            cols,
            rows,
            crop_x: frame.crop_x,
            crop_y: frame.crop_y,
            pixel_flags: frame.pixel_flags(),
            is_keyframe: ingest_flags,
        };
        write_uniform_if_changed(
            queue,
            &self.ingest_uniform,
            &mut self.last_ingest_uniform,
            bytemuck::bytes_of(&ingest_uni),
        );

        let scan_list_buf = self.scan_list_buf.as_ref()?;
        write_uniform_if_changed(
            queue,
            scan_list_buf,
            &mut self.last_scan_list,
            bytemuck::cast_slice(tiles),
        );

        let ref_buf = self.ref_buf.as_ref()?;
        let cur_buf = self.cur_buf.as_ref()?;
        let scan_buf = self.scan_buf.as_ref()?;
        let fast_ex_buf = if do_fast_ui {
            self.extract_buf.as_ref()?
        } else {
            &self.dummy_buf
        };

        let ingest_key = [
            ref_buf.clone(),
            cur_buf.clone(),
            scan_buf.clone(),
            fast_ex_buf.clone(),
        ];
        let cached_ingest = self
            .ingest_bg_cache
            .iter()
            .find(|(view, bufs, _)| *view == frame.view && *bufs == ingest_key)
            .map(|(_, _, bg)| bg.clone());
        let ingest_bg = if let Some(bg) = cached_ingest {
            bg
        } else {
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vram_ingest_bg"),
                layout: &pipes.ingest_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.ingest_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&frame.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ref_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scan_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: fast_ex_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: scan_list_buf.as_entire_binding(),
                    },
                ],
            });
            // Frames come from a small pool of slots, so their views repeat. Keep only a few:
            // a cached bind group keeps its slot's texture (and dmabuf) alive.
            if self.ingest_bg_cache.len() >= INGEST_BG_CACHE_LEN {
                self.ingest_bg_cache.remove(0);
            }
            self.ingest_bg_cache
                .push((frame.view.clone(), ingest_key, bg.clone()));
            bg
        };

        let summary_words = (frame.width as usize + frame.height as usize) * 4;
        let scroll_bytes = ((summary_words + SCROLL_CHECK_WORDS) * 4) as u64;
        let scroll_bg = if do_scroll {
            let s_uni = ScrollParamsUniform {
                fb_w: frame.width,
                fb_h: frame.height,
                dx: predicted_mv.map_or(0, |mv| mv.0.into()),
                dy: predicted_mv.map_or(0, |mv| mv.1.into()),
                predicted: predicted_mv.is_some().into(),
                skip_ref: (stale && had_summaries && self.scroll_host.len() == summary_words)
                    .into(),
                _pad: [0; 2],
            };
            write_uniform_if_changed(
                queue,
                &self.scroll_uniform,
                &mut self.last_scroll_uniform,
                bytemuck::bytes_of(&s_uni),
            );
            let scroll_buf = self.scroll_buf.as_ref()?;
            let scroll_key = [
                ref_buf.clone(),
                cur_buf.clone(),
                scroll_buf.clone(),
                scan_buf.clone(),
            ];
            match &self.scroll_bg_cache {
                Some((key, bg)) if *key == scroll_key => Some(bg.clone()),
                _ => {
                    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("vram_scroll_bg"),
                        layout: &pipes.scroll_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.scroll_uniform.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ref_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: cur_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: scroll_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: scan_buf.as_entire_binding(),
                            },
                        ],
                    });
                    self.scroll_bg_cache = Some((scroll_key, bg.clone()));
                    Some(bg)
                }
            }
        } else {
            None
        };

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_ingest_enc"),
        });
        enc.clear_buffer(scan_buf, 0, Some(8));
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vram_ingest_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.ingest_pipeline);
            cpass.set_bind_group(0, &ingest_bg, &[]);
            cpass.dispatch_workgroups(tiles.len() as u32, 1, 1);

            if let Some(ref sbg) = scroll_bg {
                cpass.set_bind_group(0, sbg, &[]);
                if predicted_mv.is_some() {
                    cpass.set_pipeline(&pipes.predict_scroll_pipeline);
                    cpass.dispatch_workgroups(1, 1, 1);
                }
                cpass.set_pipeline(&pipes.scroll_pipeline);
                let wg = frame.width.max(frame.height).div_ceil(64);
                cpass.dispatch_workgroups(wg, 1, 1);
            }
        }

        // Going to the GPU once for both saves waiting for it a second time.
        self.yuv_ready =
            expect_picture.and_then(|half| Some((half, self.record_yuv(&mut enc, half)?)));
        let scan_buf = self.scan_buf.as_ref()?;
        let scan_staging = self.scan_staging.as_ref()?;

        let scan_bytes = ((2 + total_tiles * 2) * 4) as u64;
        let fast_ex_bytes = (FAST_UI_MAX_TILES * 8192 * 4) as u64;
        enc.copy_buffer_to_buffer(scan_buf, 0, scan_staging, 0, scan_bytes);
        if do_scroll {
            enc.copy_buffer_to_buffer(
                self.scroll_buf.as_ref()?,
                0,
                self.scroll_staging.as_ref()?,
                0,
                scroll_bytes,
            );
        }
        if do_fast_ui {
            copy_to_staging(
                &mut enc,
                self.extract_buf.as_ref()?,
                self.extract_staging.as_ref()?,
                fast_ex_bytes,
            );
        }

        submit_reading(&engine, enc, Some(frame));

        let scan_slice = scan_staging.slice(0..scan_bytes);
        let (tx1, rx1) = std::sync::mpsc::channel();
        scan_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });

        let rx2 = if do_scroll {
            let scroll_slice = self.scroll_staging.as_ref()?.slice(0..scroll_bytes);
            let (tx2, rx2) = std::sync::mpsc::channel();
            scroll_slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx2.send(r);
            });
            Some(rx2)
        } else {
            None
        };

        let rx3 = if do_fast_ui {
            let ex_slice = self.extract_staging.as_ref()?.slice(0..fast_ex_bytes);
            let (tx3, rx3) = std::sync::mpsc::channel();
            ex_slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx3.send(r);
            });
            Some(rx3)
        } else {
            None
        };

        let _ = dev.poll(wgpu::PollType::wait_indefinitely());

        let unmap_pass1 =
            |s_scan: &wgpu::Buffer, s_scr: Option<&wgpu::Buffer>, s_ex: Option<&wgpu::Buffer>| {
                s_scan.unmap();
                if let Some(b) = s_scr {
                    b.unmap();
                }
                if let Some(b) = s_ex {
                    b.unmap();
                }
            };
        let scr_opt = if do_scroll {
            self.scroll_staging.as_ref()
        } else {
            None
        };
        let ex_opt = if do_fast_ui {
            self.extract_staging.as_ref()
        } else {
            None
        };

        if rx1.recv().ok().and_then(|r| r.ok()).is_none() {
            unmap_pass1(scan_staging, scr_opt, ex_opt);
            return None;
        }
        if let Some(rx2) = rx2 {
            if rx2.recv().ok().and_then(|r| r.ok()).is_none() {
                unmap_pass1(scan_staging, scr_opt, ex_opt);
                return None;
            }
        }
        if let Some(rx3) = rx3 {
            if rx3.recv().ok().and_then(|r| r.ok()).is_none() {
                unmap_pass1(scan_staging, scr_opt, ex_opt);
                return None;
            }
        }

        let (dirty_count, fast_count) = {
            let mapped = scan_slice.get_mapped_range().ok()?;
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            let dc = words[0] as usize;
            let fc = words[1] as usize;
            self.scan_host.clear();
            self.scan_host.resize(total_tiles * 2, 0);
            for t in tiles.iter().map(|&t| t as usize * 2) {
                self.scan_host[t..t + 2].copy_from_slice(&words[2 + t..4 + t]);
            }
            (dc, fc)
        };
        scan_staging.unmap();

        let detected_mv = if do_scroll {
            let scroll_staging = self.scroll_staging.as_ref()?;
            // A wrong move costs far more than an H.264 picture.
            let max_rest = if self.strict_scroll { 30 } else { 65 };
            let t_search = std::time::Instant::now();
            let candidate = if dirty_count >= SCROLL_MIN_TILES {
                let mapped = scroll_staging
                    .slice(0..scroll_bytes)
                    .get_mapped_range()
                    .ok()?;
                let words: &[u32] = bytemuck::cast_slice(&mapped);
                let before = std::mem::take(&mut self.scroll_host);
                self.scroll_host.extend_from_slice(&words[..summary_words]);
                self.scroll_host_is_last = true;
                match predicted_mv.filter(|_| words[summary_words] != 0) {
                    Some((dx, dy)) => {
                        #[cfg(test)]
                        {
                            self.predicted_scrolls += 1;
                        }
                        Some((dx, dy, 0.0))
                    }
                    None => {
                        let (w, h) = (frame.width as usize, frame.height as usize);
                        let before = before
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .filter(|_| had_summaries && before.len() == summary_words);
                        // Compare with the previous frame itself: the reference may be stale, and
                        // lossy tiles in it hide a fast scroll.
                        let own: Vec<u32> = before
                            .zip(self.scroll_host.as_chunks::<4>().0)
                            .flat_map(|(old, new)| [old[1], new[1], old[3], new[3]])
                            .collect();
                        if stale && !own.is_empty() {
                            detect_scroll_mv_from_summaries(&own, w, h)
                        } else {
                            // Only whole pixels, though: rounded moves would add up against a
                            // reference that is itself built from them.
                            detect_exact_scroll(&own, w, h).or_else(|| {
                                detect_scroll_mv_from_summaries(&self.scroll_host, w, h)
                            })
                        }
                    }
                }
            } else {
                None
            };
            scroll_staging.unmap();
            tracing::debug!(
                ?candidate,
                stale,
                search_us = t_search.elapsed().as_micros() as u64,
                "looked for a scroll"
            );
            match candidate {
                // Lines of two source frames that nearly match need no pixel check, which would
                // read the stale reference.
                Some((dx, dy, rest)) if rest == 0.0 || (stale && rest < 0.1) => Some((dx, dy)),
                Some(_) if stale => None,
                Some((dx, dy, _)) => {
                    let sbg = scroll_bg.as_ref()?;
                    let v_uni = ScrollParamsUniform {
                        fb_w: frame.width,
                        fb_h: frame.height,
                        dx: dx.into(),
                        dy: dy.into(),
                        predicted: 0,
                        skip_ref: 0,
                        _pad: [0; 2],
                    };
                    write_uniform_if_changed(
                        queue,
                        &self.scroll_uniform,
                        &mut self.last_scroll_uniform,
                        bytemuck::bytes_of(&v_uni),
                    );
                    let mut v_enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("vram_verify_scroll_enc"),
                    });
                    {
                        let mut cpass = v_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("vram_verify_scroll_cpass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&pipes.verify_scroll_pipeline);
                        cpass.set_bind_group(0, sbg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }
                    let verify_bytes = (SCROLL_CHECK_WORDS * 4) as u64;
                    v_enc.copy_buffer_to_buffer(
                        self.scroll_buf.as_ref()?,
                        (summary_words * 4) as u64,
                        scroll_staging,
                        0,
                        verify_bytes,
                    );
                    queue.submit(Some(v_enc.finish()));
                    let v_slice = scroll_staging.slice(0..verify_bytes);
                    let (vtx, vrx) = std::sync::mpsc::channel();
                    v_slice.map_async(wgpu::MapMode::Read, move |r| {
                        let _ = vtx.send(r);
                    });
                    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
                    let ok = if vrx.recv().ok().and_then(|r| r.ok()).is_some() {
                        let verified = match v_slice.get_mapped_range() {
                            Ok(mapped) => {
                                let stats: &[u32] = bytemuck::cast_slice(&mapped);
                                let mut total_zero = 0u64;
                                let mut total_shift = 0u64;
                                let mut any_band = false;
                                for b in stats.as_chunks::<3>().0 {
                                    let zero_sad = b[0] as u64;
                                    let shift_sad = b[1] as u64;
                                    let matched = b[2];
                                    total_zero += zero_sad;
                                    total_shift += shift_sad;
                                    if zero_sad >= 128
                                        && shift_sad * 100 <= zero_sad * 35
                                        && matched >= 8
                                    {
                                        any_band = true;
                                    }
                                }
                                any_band
                                    && total_zero > 0
                                    && total_shift * 100 <= total_zero * max_rest
                            }
                            Err(_) => false,
                        };
                        scroll_staging.unmap();
                        verified
                    } else {
                        scroll_staging.unmap();
                        false
                    };
                    if ok {
                        Some((dx, dy))
                    } else {
                        None
                    }
                }
                None => None,
            }
        } else {
            None
        };

        self.last_scroll_mv = detected_mv;
        self.fast_extract_host.clear();
        if do_fast_ui {
            let ex_staging = self.extract_staging.as_ref()?;
            if dirty_count > 0 && dirty_count <= FAST_UI_MAX_TILES && fast_count > 0 {
                let copy_slots = fast_count.min(FAST_UI_MAX_TILES);
                let copy_bytes = (copy_slots * 8192 * 4) as u64;
                let mapped = ex_staging.slice(0..copy_bytes).get_mapped_range().ok()?;
                self.fast_extract_host.extend_from_slice(&mapped);
            }
            ex_staging.unmap();
        }

        Some((&self.scan_host, detected_mv, &self.fast_extract_host))
    }

    /// Pass 2: Keep the old reference in `prev_ref_buf` (if needed), run GPU MV skip + 1/2-pel search,
    /// encode lossy opaque tiles (Full/Half/Quarter-Res) + update `ref_buf` in VRAM, and read back
    /// only compact quantized coefficients and any sparse non-solid lossless/alpha tiles.
    pub fn execute_encode_pass<R, F>(
        &mut self,
        cmds: &[VramTileCmd],
        num_lossy_opaque: usize,
        num_extract: usize,
        scale: u32,
        allow_spectral: bool,
        allow_aq: bool,
        frame_quality: u8,
        frame_mv: Option<(i16, i16)>,
        enable_local_mv: bool,
        luma_q: &[i32; 64],
        chroma_q: &[i32; 64],
        consume: F,
    ) -> Option<R>
    where
        F: FnOnce(&[u32], &[i32], &[u8]) -> R,
    {
        if cmds.is_empty() {
            return Some(consume(&[], &[], &[]));
        }
        let dev = self.engine.device();
        let queue = self.engine.queue();
        let pipes = self.engine.vram_pipelines();

        let needs_prev_ref = frame_mv.is_some() || enable_local_mv;
        // With most tiles changing, swapping the references and carrying over only the other
        // tiles saves copying the whole frame.
        let cols = self.width.div_ceil(TILE_SIZE);
        let total_tiles = (cols * self.height.div_ceil(TILE_SIZE)) as usize;
        let swap_refs = needs_prev_ref && cmds.len() * 2 >= total_tiles;
        let num_cmds = cmds.len();
        let mut with_carried = Vec::new();
        let cmds = if swap_refs {
            let mut listed = vec![false; total_tiles];
            for c in cmds {
                listed[(c.y0 / TILE_SIZE * cols + c.x0 / TILE_SIZE) as usize] = true;
            }
            with_carried.reserve(total_tiles);
            with_carried.extend_from_slice(cmds);
            for tidx in (0..total_tiles as u32).filter(|&t| !listed[t as usize]) {
                let (x0, y0) = (tidx % cols * TILE_SIZE, tidx / cols * TILE_SIZE);
                with_carried.push(VramTileCmd {
                    x0,
                    y0,
                    tw: (self.width - x0).min(TILE_SIZE),
                    th: (self.height - y0).min(TILE_SIZE),
                    flags: CMD_FLAG_CARRY,
                    batch_idx: u32::MAX,
                    extract_idx: u32::MAX,
                    q_word_offset: 0,
                });
            }
            &with_carried[..]
        } else {
            cmds
        };

        if self.cmd_capacity < cmds.len() {
            let cap = cmds.len().next_power_of_two().max(128);
            self.cmds_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_cmds_buf"),
                size: (cap * std::mem::size_of::<VramTileCmd>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.mv_res_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_mv_res_buf"),
                size: (cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.mv_res_staging = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_mv_res_staging"),
                size: (cap * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.cmd_capacity = cap;
        }

        let total_q_words: usize = cmds
            .iter()
            .filter(|c| c.batch_idx != u32::MAX)
            .map(|c| {
                let is_scc_full = (c.flags & CMD_FLAG_SCC) != 0 && scale <= 2;
                let force_full = (c.flags & CMD_FLAG_FORCE_FULLRES) != 0;
                qblocks_words_per_tile(if is_scc_full || force_full { 1 } else { scale })
            })
            .sum();
        let q_bytes = (total_q_words * 4) as u64;

        if num_lossy_opaque > 0 && self.lossy_capacity < num_lossy_opaque {
            let cap = num_lossy_opaque.next_power_of_two().max(128);
            self.descs_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_descs_buf"),
                size: (cap * std::mem::size_of::<VramTileDesc>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.lossy_capacity = cap;
        }
        if q_bytes > 0 && self.qblocks_byte_capacity < q_bytes {
            let qb_cap = q_bytes.next_power_of_two().max(128 * 769 * 4);
            (self.qblocks_buf, self.qblocks_staging) =
                create_output_buffers(&self.engine, "vram_qblocks_buf", qb_cap);
            self.qblocks_byte_capacity = qb_cap;
        }

        if num_extract > 0 && self.extract_capacity < num_extract {
            let cap = num_extract.next_power_of_two().max(16);
            let ex_bytes = (cap * 8192 * 4) as u64;
            (self.extract_buf, self.extract_staging) =
                create_output_buffers(&self.engine, "vram_extract_buf", ex_bytes);
            self.extract_capacity = cap;
        }

        let (frame_dx, frame_dy, has_frame_mv) = match frame_mv {
            Some((dx, dy)) => (dx as i32, dy as i32, 1u32),
            None => (0, 0, 0),
        };
        let prev_source = self.prev_frame.as_ref().filter(|_| frame_mv.is_some());
        let kept = self
            .kept
            .as_ref()
            .filter(|_| frame_mv.is_some_and(|(dx, _)| dx == 0));
        let prep_uni = VramPrepParamsUniform {
            fb_w: self.width,
            fb_h: self.height,
            num_cmds: cmds.len() as u32,
            scale,
            frame_dx,
            frame_dy,
            has_frame_mv,
            mode: if enable_local_mv {
                PREP_MODE_LOCAL_MV
            } else {
                0
            } | if swap_refs { PREP_MODE_SWAPPED } else { 0 }
                | if prev_source.is_some() {
                    PREP_MODE_PREV_SOURCE
                } else {
                    0
                },
            prev_crop_x: prev_source.map_or(0, |f| f.crop_x),
            prev_crop_y: prev_source.map_or(0, |f| f.crop_y),
            prev_pixel_flags: prev_source.map_or(0, GpuTextureFrame::pixel_flags),
            kept_rows: kept.map_or(0, |_| history::num_rows(self.width, self.height)),
            kept_row: kept.map_or(0, |k| k.row),
            // As far off as a text ramp may be.
            kept_error: 8,
            // About as much as the quantiser leaves of a sharp edge, so sending it again would
            // hardly be better.
            kept_error_lossy: luma_q[63].clamp(8, 255) as u32,
            _pad: 0,
        };
        queue.write_buffer(&self.prep_uniform, 0, bytemuck::bytes_of(&prep_uni));
        queue.write_buffer(self.cmds_buf.as_ref()?, 0, bytemuck::cast_slice(cmds));

        if num_lossy_opaque > 0 {
            let batch_uni = VramBatchParamsUniform {
                fb_w: self.width,
                fb_h: self.height,
                num_tiles: num_lossy_opaque as u32,
                scale: scale
                    | (u32::from(allow_spectral) << 8)
                    | (u32::from(allow_aq) << 9)
                    | (u32::from(frame_quality) << 16),
                luma_q: *luma_q,
                chroma_q: *chroma_q,
            };
            queue.write_buffer(&self.batch_uniform, 0, bytemuck::bytes_of(&batch_uni));
        }

        let cur_buf = self.cur_buf.as_ref()?;
        let (mut ref_buf, mut prev_ref_buf) = (self.ref_buf.as_ref()?, self.prev_ref_buf.as_ref()?);
        if swap_refs {
            std::mem::swap(&mut ref_buf, &mut prev_ref_buf);
        }
        let cmds_buf = self.cmds_buf.as_ref()?;
        let mv_res_buf = self.mv_res_buf.as_ref()?;
        let mv_res_staging = self.mv_res_staging.as_ref()?;
        let descs_binding_buf = if num_lossy_opaque > 0 {
            self.descs_buf.as_ref()?
        } else {
            &self.dummy_buf
        };
        let extract_binding_buf = if num_extract > 0 {
            self.extract_buf.as_ref()?
        } else {
            &self.dummy_buf
        };

        let prep_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vram_prep_bg"),
            layout: &pipes.prep_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.prep_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cmds_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: prev_ref_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ref_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: descs_binding_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mv_res_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: extract_binding_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(
                        prev_source.map_or(&self.dummy_view, |f| &f.view),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: kept.map_or(cur_buf, |k| &k.pixels).as_entire_binding(),
                },
            ],
        });

        let batch_bg = if num_lossy_opaque > 0 {
            Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vram_batch_bg"),
                layout: &pipes.batch_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.batch_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.descs_buf.as_ref()?.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: prev_ref_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.qblocks_buf.as_ref()?.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: ref_buf.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_encode_enc"),
        });

        if needs_prev_ref && !swap_refs {
            let frame_bytes = (self.width as u64) * (self.height as u64) * 4;
            enc.copy_buffer_to_buffer(ref_buf, 0, prev_ref_buf, 0, frame_bytes);
        }

        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vram_encode_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.prep_pipeline);
            cpass.set_bind_group(0, &prep_bg, &[]);
            cpass.dispatch_workgroups(cmds.len() as u32, 1, 1);

            if let Some(ref bbg) = batch_bg {
                cpass.set_pipeline(&pipes.batch_pipeline);
                cpass.set_bind_group(0, bbg, &[]);
                cpass.dispatch_workgroups(num_lossy_opaque as u32, 1, 1);
            }
        }

        let mv_bytes = (num_cmds * 4) as u64;
        let ex_bytes = (num_extract * 8192 * 4) as u64;

        enc.copy_buffer_to_buffer(mv_res_buf, 0, mv_res_staging, 0, mv_bytes);
        if q_bytes > 0 {
            copy_to_staging(
                &mut enc,
                self.qblocks_buf.as_ref()?,
                self.qblocks_staging.as_ref()?,
                q_bytes,
            );
        }
        if ex_bytes > 0 {
            copy_to_staging(
                &mut enc,
                self.extract_buf.as_ref()?,
                self.extract_staging.as_ref()?,
                ex_bytes,
            );
        }

        submit_reading(&self.engine, enc, prev_source);
        if swap_refs {
            std::mem::swap(&mut self.ref_buf, &mut self.prev_ref_buf);
        }

        let mv_slice = mv_res_staging.slice(0..mv_bytes);
        let (tx_mv, rx_mv) = std::sync::mpsc::channel();
        mv_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_mv.send(r);
        });

        let rx_q = if q_bytes > 0 {
            let qs = self.qblocks_staging.as_ref()?.slice(0..q_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            qs.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            Some(rx)
        } else {
            None
        };

        let rx_ex = if ex_bytes > 0 {
            let es = self.extract_staging.as_ref()?.slice(0..ex_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            es.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            Some(rx)
        } else {
            None
        };

        let _ = dev.poll(wgpu::PollType::wait_indefinitely());

        let unmap_all =
            |s_mv: &wgpu::Buffer, s_q: Option<&wgpu::Buffer>, s_ex: Option<&wgpu::Buffer>| {
                s_mv.unmap();
                if let Some(b) = s_q {
                    b.unmap();
                }
                if let Some(b) = s_ex {
                    b.unmap();
                }
            };

        let q_stg_opt = if q_bytes > 0 {
            self.qblocks_staging.as_ref()
        } else {
            None
        };
        let ex_stg_opt = if ex_bytes > 0 {
            self.extract_staging.as_ref()
        } else {
            None
        };

        if rx_mv.recv().ok().and_then(|r| r.ok()).is_none() {
            unmap_all(mv_res_staging, q_stg_opt, ex_stg_opt);
            return None;
        }
        if let Some(rx) = rx_q {
            if rx.recv().ok().and_then(|r| r.ok()).is_none() {
                unmap_all(mv_res_staging, q_stg_opt, ex_stg_opt);
                return None;
            }
        }
        if let Some(rx) = rx_ex {
            if rx.recv().ok().and_then(|r| r.ok()).is_none() {
                unmap_all(mv_res_staging, q_stg_opt, ex_stg_opt);
                return None;
            }
        }

        let out = {
            let mv_map = mv_slice.get_mapped_range().ok()?;
            let mv_u32: &[u32] = bytemuck::cast_slice(&mv_map);
            let q_map_opt = if q_bytes > 0 {
                Some(
                    self.qblocks_staging
                        .as_ref()?
                        .slice(0..q_bytes)
                        .get_mapped_range()
                        .ok()?,
                )
            } else {
                None
            };
            let ex_map_opt = if ex_bytes > 0 {
                Some(
                    self.extract_staging
                        .as_ref()?
                        .slice(0..ex_bytes)
                        .get_mapped_range()
                        .ok()?,
                )
            } else {
                None
            };
            let q_i32: &[i32] = match q_map_opt.as_ref() {
                Some(m) => bytemuck::cast_slice(m),
                None => &[],
            };
            let ex_u8: &[u8] = match ex_map_opt.as_ref() {
                Some(m) => m,
                None => &[],
            };
            consume(mv_u32, q_i32, ex_u8)
        };
        unmap_all(mv_res_staging, q_stg_opt, ex_stg_opt);
        Some(out)
    }

    /// Convert the current frame to YUV, for the CPU to read: 4:2:0 of an even width and height, or
    /// with `half_size` 4:4:4, each pixel the mean of four.
    pub fn read_cur_yuv(&mut self, half_size: bool) -> Option<YuvCopy> {
        let ready = self.yuv_ready.take();
        let buffer = match ready {
            Some((half, copy)) if half == half_size => copy,
            other => {
                self.yuv_staging.extend(other.map(|(_, copy)| copy));
                let mut enc =
                    self.engine
                        .device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("vram_yuv_enc"),
                        });
                let copy = self.record_yuv(&mut enc, half_size)?;
                self.engine.queue().submit(Some(enc.finish()));
                copy
            }
        };
        let (stride_words, rows) = self.yuv_layout(half_size);
        let bytes = yuv_bytes(stride_words, rows, half_size);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        let _ = self
            .engine
            .device()
            .poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        Some(YuvCopy {
            buffer,
            bytes,
            stride: stride_words as usize * 4,
        })
    }

    /// Take back a copy that was read, to use its memory again.
    pub fn recycle_yuv(&mut self, copy: YuvCopy) {
        copy.buffer.unmap();
        if self.yuv_staging.len() < 2 {
            self.yuv_staging.push(copy.buffer);
        }
    }

    /// Words per row and rows of the luma of the current frame as YUV.
    fn yuv_layout(&self, half_size: bool) -> (u32, u32) {
        if half_size {
            (self.width.div_ceil(8), self.height.div_ceil(2))
        } else {
            (self.width.div_ceil(8) * 2, self.height.next_multiple_of(2))
        }
    }

    /// Record the conversion for [`Self::read_cur_yuv`] and the copy of its result, which is
    /// returned.
    fn record_yuv(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        half_size: bool,
    ) -> Option<wgpu::Buffer> {
        let dev = self.engine.device();
        let queue = self.engine.queue();
        let pipes = self.engine.vram_pipelines();
        let (stride_words, rows) = self.yuv_layout(half_size);
        let bytes = yuv_bytes(stride_words, rows, half_size);
        let create = |label, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        // Memory the GPU shares with the CPU can take the result directly.
        let shared = self.engine.maps_storage_buffers();
        if !shared && self.yuv_buf.as_ref().is_none_or(|b| b.size() < bytes) {
            self.yuv_buf = Some(create(
                "vram_yuv_buf",
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ));
        }
        self.yuv_staging.retain(|b| b.size() >= bytes);
        let staging = self.yuv_staging.pop().unwrap_or_else(|| {
            let written_by = if shared {
                wgpu::BufferUsages::STORAGE
            } else {
                wgpu::BufferUsages::COPY_DST
            };
            create(
                "vram_yuv_staging",
                wgpu::BufferUsages::MAP_READ | written_by,
            )
        });
        let yuv_buf = if shared {
            &staging
        } else {
            self.yuv_buf.as_ref()?
        };
        let uni = TileSyncParamsUniform {
            fb_w: self.width,
            fb_h: self.height,
            num_rects: stride_words,
            mode: half_size.into(),
        };
        queue.write_buffer(&self.sync_uniform, 0, bytemuck::bytes_of(&uni));
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vram_yuv_bg"),
            layout: &pipes.yuv_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.sync_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.cur_buf.as_ref()?.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: yuv_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vram_yuv_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.yuv_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(stride_words.div_ceil(16), rows.div_ceil(4), 1);
        }
        copy_to_staging(enc, yuv_buf, &staging, bytes);
        Some(staging)
    }

    fn ensure_rects_buf(&mut self, count: usize) {
        if self.rects_capacity < count {
            let cap = count.next_power_of_two().max(64);
            self.rects_buf = Some(self.engine.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_rects_buf"),
                size: (cap * std::mem::size_of::<TileRect>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.rects_capacity = cap;
        }
    }

    /// Gather `(cur_tile, ref_tile)` pairs from VRAM for up to `rects.len()` lossy tiles during idle refresh.
    pub fn gather_refresh_tiles<R, F: FnOnce(&[u8]) -> R>(
        &mut self,
        rects: &[TileRect],
        consume: F,
    ) -> Option<R> {
        if rects.is_empty() {
            return None;
        }
        self.ensure_rects_buf(rects.len());
        let dev = self.engine.device();
        let queue = self.engine.queue();
        let pipes = self.engine.vram_pipelines();

        if self.extract_capacity < rects.len() {
            let cap = rects.len().next_power_of_two().max(64);
            let ex_bytes = (cap * 8192 * 4) as u64;
            (self.extract_buf, self.extract_staging) =
                create_output_buffers(&self.engine, "vram_extract_buf", ex_bytes);
            self.extract_capacity = cap;
        }

        let uni = TileSyncParamsUniform {
            fb_w: self.width,
            fb_h: self.height,
            num_rects: rects.len() as u32,
            mode: 0,
        };
        queue.write_buffer(&self.sync_uniform, 0, bytemuck::bytes_of(&uni));
        queue.write_buffer(self.rects_buf.as_ref()?, 0, bytemuck::cast_slice(rects));

        let extract_buf = self.extract_buf.as_ref()?;
        let extract_staging = self.extract_staging.as_ref()?;
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vram_gather_refresh_bg"),
            layout: &pipes.sync_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.sync_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.rects_buf.as_ref()?.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.cur_buf.as_ref()?.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.ref_buf.as_ref()?.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: extract_buf.as_entire_binding(),
                },
            ],
        });

        let bytes = (rects.len() * 8192 * 4) as u64;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_gather_refresh_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vram_gather_refresh_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.sync_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(rects.len() as u32, 1, 1);
        }
        copy_to_staging(&mut enc, extract_buf, extract_staging, bytes);
        queue.submit(Some(enc.finish()));

        let slice = extract_staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            extract_staging.unmap();
            return None;
        }
        let res = {
            let mapped = slice.get_mapped_range().ok()?;
            consume(&mapped)
        };
        extract_staging.unmap();
        Some(res)
    }

    /// Commit `cur_buf -> ref_buf` in VRAM for the `rects` tiles that were refined to lossless.
    pub fn commit_cur_to_ref_tiles(&mut self, rects: &[TileRect]) {
        if rects.is_empty() {
            return;
        }
        self.ensure_rects_buf(rects.len());
        let dev = self.engine.device();
        let queue = self.engine.queue();
        let pipes = self.engine.vram_pipelines();

        let uni = TileSyncParamsUniform {
            fb_w: self.width,
            fb_h: self.height,
            num_rects: rects.len() as u32,
            mode: 1,
        };
        queue.write_buffer(&self.sync_uniform, 0, bytemuck::bytes_of(&uni));
        let Some(rects_buf) = self.rects_buf.as_ref() else {
            return;
        };
        let (Some(cur_buf), Some(ref_buf)) = (self.cur_buf.as_ref(), self.ref_buf.as_ref()) else {
            return;
        };
        queue.write_buffer(rects_buf, 0, bytemuck::cast_slice(rects));

        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vram_commit_bg"),
            layout: &pipes.sync_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.sync_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rects_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ref_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.dummy_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_commit_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vram_commit_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.sync_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(rects.len() as u32, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let _ = dev.poll(wgpu::PollType::Poll);
    }

    /// Upload reconstructed pixels for rare semi-transparent alpha tiles back into `ref_buf` in VRAM.
    pub fn scatter_recon_tiles(&mut self, rects: &[TileRect], recon_tiles_bgra: &[u8]) {
        if rects.is_empty() {
            return;
        }
        let needed = (rects.len() * 16384) as u64;
        if self.scatter_buf.as_ref().is_none_or(|b| b.size() < needed) {
            self.scatter_buf = Some(self.engine.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_scatter_buf"),
                size: needed.next_power_of_two().max(65536),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let scatter_buf = self.scatter_buf.clone().unwrap();
        let queue = self.engine.queue();
        queue.write_buffer(&scatter_buf, 0, recon_tiles_bgra);
        self.scatter_from(rects, &scatter_buf, None);
    }

    /// `scatter_recon_tiles` for many tiles: `fill` writes the BGRA of each on the codec pool,
    /// and it goes straight to memory that the GPU reads.
    pub fn scatter_tiles_with(
        &mut self,
        rects: &[TileRect],
        fill: impl Fn(&TileRect, &mut [u8; 16384]) + Sync,
    ) -> Result<()> {
        let needed = (rects.len() * 16384) as u64;
        if needed == 0 {
            return Ok(());
        }
        let dev = self.engine.device();
        let shared = self.engine.maps_storage_buffers();
        if self.upload_buf.as_ref().is_none_or(|b| b.size() < needed) {
            let read = if shared {
                wgpu::BufferUsages::STORAGE
            } else {
                wgpu::BufferUsages::COPY_SRC
            };
            self.upload_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_upload_buf"),
                size: needed.next_multiple_of(1 << 20),
                usage: read | wgpu::BufferUsages::MAP_WRITE,
                mapped_at_creation: false,
            }));
        }
        let upload_buf = self.upload_buf.clone().unwrap();
        let slice = upload_buf.slice(0..needed);
        slice.map_async(wgpu::MapMode::Write, |_| {});
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        #[cfg(test)]
        if std::mem::take(&mut self.fail_upload) {
            upload_buf.unmap();
        }
        {
            let Ok(mut mapped) = slice.get_mapped_range_mut() else {
                self.upload_buf = None;
                bail!("cannot map the tile upload buffer");
            };
            let mut tiles: Vec<_> = rects
                .iter()
                .zip(mapped.slice(..).into_chunks::<16384>().0)
                .collect();
            let per_job = tiles.len().div_ceil(pool::codec_pool_threads());
            let mut jobs = Vec::new();
            while !tiles.is_empty() {
                let part = tiles.split_off(tiles.len().saturating_sub(per_job));
                let fill = &fill;
                jobs.push(move || {
                    let mut tile = [0u8; 16384];
                    for (r, out) in part {
                        fill(r, &mut tile);
                        out.write(tile);
                    }
                });
            }
            pool::par_run_scoped(jobs);
        }
        upload_buf.unmap();
        if shared {
            self.scatter_from(rects, &upload_buf, None);
            return Ok(());
        }
        let tiles = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vram_upload_tiles"),
            size: needed,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.scatter_from(rects, &tiles, Some(&upload_buf));
        Ok(())
    }

    /// Copy tiles from `scatter_buf`, itself first filled from `source` if given, to the reference.
    fn scatter_from(
        &mut self,
        rects: &[TileRect],
        scatter_buf: &wgpu::Buffer,
        source: Option<&wgpu::Buffer>,
    ) {
        self.ensure_rects_buf(rects.len());
        let dev = self.engine.device();
        let queue = self.engine.queue();
        let pipes = self.engine.vram_pipelines();
        let uni = TileSyncParamsUniform {
            fb_w: self.width,
            fb_h: self.height,
            num_rects: rects.len() as u32,
            mode: 2,
        };
        let (Some(rects_buf), Some(cur_buf), Some(ref_buf)) = (
            self.rects_buf.as_ref(),
            self.cur_buf.as_ref(),
            self.ref_buf.as_ref(),
        ) else {
            return;
        };
        queue.write_buffer(&self.sync_uniform, 0, bytemuck::bytes_of(&uni));
        queue.write_buffer(rects_buf, 0, bytemuck::cast_slice(rects));

        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vram_scatter_bg"),
            layout: &pipes.sync_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.sync_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rects_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ref_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scatter_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vram_scatter_enc"),
        });
        if let Some(source) = source {
            enc.copy_buffer_to_buffer(source, 0, scatter_buf, 0, scatter_buf.size());
        }
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vram_scatter_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.sync_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(rects.len() as u32, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let _ = dev.poll(wgpu::PollType::Poll);
    }
}

impl VramWindowState {
    /// Give back the buffers whose size follows the number of tiles changed at once; the next
    /// change makes new ones as large as it needs. Only the frames themselves stay.
    pub fn release_change_buffers(&mut self) {
        // The cached bind groups keep their buffers alive.
        self.ingest_bg_cache.clear();
        self.scroll_bg_cache = None;
        self.yuv_ready = None;
        self.yuv_buf = None;
        self.yuv_staging.clear();
        self.lossy_capacity = 0;
        self.descs_buf = None;
        self.qblocks_byte_capacity = 0;
        self.qblocks_buf = None;
        self.qblocks_staging = None;
        self.extract_capacity = 0;
        self.extract_buf = None;
        self.extract_staging = None;
        self.rects_capacity = 0;
        self.rects_buf = None;
        self.scatter_buf = None;
        self.upload_buf = None;
        self.kept = None;
        self.engine.poll_device();
    }

    /// The contents moved by `mv`, whether or not the packet will say so.
    pub(super) fn note_moved(&mut self, (_, dy): (i16, i16)) {
        let rows = history::num_rows(self.width, self.height);
        if let Some(kept) = &mut self.kept {
            kept.row = history::ring_row(kept.row, -i32::from(dy), rows);
        }
    }

    /// The window shows something else, which may scroll elsewhere.
    pub(super) fn forget_scroll_region(&mut self) {
        if let Some(kept) = &mut self.kept {
            kept.region = None;
        }
    }

    #[cfg(test)]
    pub(crate) fn holds_kept_rows(&self) -> bool {
        self.kept.is_some()
    }

    #[cfg(test)]
    pub(crate) fn scroll_region(&self) -> Option<(u32, u32)> {
        self.kept.as_ref()?.region
    }

    /// Forget the rows kept.
    pub(super) fn forget_kept_rows(&mut self) {
        self.kept = None;
    }

    /// Get ready to keep the rows that leave a frame that moves up or down.
    pub(super) fn open_kept_rows(&mut self, now: Instant) -> HistoryHeader {
        self.kept = self
            .kept
            .take()
            .filter(|k| now.saturating_duration_since(k.used) < KEPT_ROWS_TTL);
        let rows = history::num_rows(self.width, self.height);
        let kept = self.kept.get_or_insert_with(|| KeptRows {
            pixels: self.engine.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("vram_kept_rows"),
                size: u64::from(self.width) * u64::from(rows) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            row: 0,
            region: None,
            fresh: true,
            used: now,
        });
        kept.used = now;
        HistoryHeader {
            fresh: kept.fresh,
            row: kept.row,
            top: 0,
            bottom: 0,
        }
    }

    /// Keep the rows that left the frame just encoded, which moved by `dy`. Its contents move at
    /// least between the rows `seen`. Returns what to tell the client.
    pub(super) fn keep_rows(
        &mut self,
        mut header: HistoryHeader,
        dy: i16,
        seen: Option<(u32, u32)>,
    ) -> Option<HistoryHeader> {
        let kept = self.kept.as_mut()?;
        kept.fresh = false;
        // Rows without anything in them do not count as moved.
        kept.region = match (kept.region, seen) {
            (Some(a), Some(b)) => Some((
                outer_edge(a.0, b.0, self.height, u32::min),
                outer_edge(a.1, b.1, self.height, u32::max),
            )),
            (a, b) => a.or(b),
        };
        let (top, bottom) = kept.region.unwrap_or_default();
        (header.top, header.bottom) = (top as u16, bottom as u16);
        let prev = self.prev_ref_buf.as_ref()?;
        let mut enc =
            self.engine
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vram_keep_rows_enc"),
                });
        let stride = u64::from(self.width) * 4;
        let rows = history::num_rows(self.width, self.height);
        for (y, at, len) in history::kept_runs(header.row, header.leaving(dy), dy, rows) {
            enc.copy_buffer_to_buffer(
                prev,
                u64::from(y) * stride,
                &kept.pixels,
                u64::from(at) * stride,
                u64::from(len) * stride,
            );
        }
        self.engine.queue().submit(Some(enc.finish()));
        Some(header)
    }
}

impl Drop for VramWindowState {
    fn drop(&mut self) {
        // Release all buffers and cached texture views before polling so wgpu can reclaim
        // deferred destroys immediately instead of waiting for another window's next encode.
        self.cur_buf = None;
        self.ref_buf = None;
        self.prev_ref_buf = None;
        self.scan_buf = None;
        self.scan_staging = None;
        self.scroll_buf = None;
        self.scroll_staging = None;
        self.cmds_buf = None;
        self.mv_res_buf = None;
        self.mv_res_staging = None;
        self.release_change_buffers();
        self.engine
            .trim_idle_scratch(std::time::Duration::from_secs(30));
    }
}

/// Detect dominant vertical `(0, dy)` or horizontal `(dx, 0)` scroll MV from the GPU summary buffer.
/// Returns `(dx, dy, is_exact)` where `is_exact` is `true` for the exact row/column hash match path
/// and `false` for the fuzzy 4-band luma-profile path (which must pass 2D pixel verification).
/// The scroll `(dx, dy)` and what it leaves of the difference: 0 when the lines matched exactly.
fn detect_scroll_mv_from_summaries(words: &[u32], w: usize, h: usize) -> Option<(i16, i16, f64)> {
    if words.len() < (h + w) * 4 {
        return None;
    }
    if let Some((dy, rest)) = detect_1d_scroll_shift(&words[0..h * 4], h) {
        if let Ok(dy16) = i16::try_from(dy) {
            return Some((0, dy16, rest));
        }
    }
    if let Some((dx, rest)) = detect_1d_scroll_shift(&words[h * 4..(h + w) * 4], w) {
        if let Ok(dx16) = i16::try_from(dx) {
            return Some((dx16, 0, rest));
        }
    }
    None
}

/// As `detect_scroll_mv_from_summaries`, but only moves that leave many lines identical.
fn detect_exact_scroll(words: &[u32], w: usize, h: usize) -> Option<(i16, i16, f64)> {
    if words.len() < (h + w) * 4 {
        return None;
    }
    if let Some(dy) = detect_exact_1d_shift(&words[..h * 4], h) {
        return Some((0, i16::try_from(dy).ok()?, 0.0));
    }
    let dx = detect_exact_1d_shift(&words[h * 4..(h + w) * 4], w)?;
    Some((i16::try_from(dx).ok()?, 0, 0.0))
}

fn unpack_prof(p: u32) -> [i32; 4] {
    [
        (p & 0xFF) as i32,
        ((p >> 8) & 0xFF) as i32,
        ((p >> 16) & 0xFF) as i32,
        ((p >> 24) & 0xFF) as i32,
    ]
}

fn detect_exact_1d_shift(summaries: &[u32], len: usize) -> Option<isize> {
    let mut prev_map: HashMap<u32, usize> = HashMap::with_capacity(len);
    for i in 0..len {
        let ph = summaries[i * 4];
        if (ph & 1) != 0 {
            prev_map.entry(ph & !1).or_insert(i);
        }
    }
    // At this speed, a frame that comes one late has moved by more than half the picture.
    let max_d = (len * 3 / 4) as isize;
    let mut votes: HashMap<isize, usize> = HashMap::new();
    for i in 0..len {
        let ph = summaries[i * 4];
        let ch = summaries[i * 4 + 1];
        if (ch & 1) == 0 || (ch & !1) == (ph & !1) {
            continue;
        }
        if let Some(&pi) = prev_map.get(&(ch & !1)) {
            let d = i as isize - pi as isize;
            if d != 0 && d.abs() <= max_d {
                *votes.entry(d).or_insert(0) += 1;
            }
        }
    }
    if let Some((best_d, best_v)) = most_voted(votes) {
        if best_v >= 24 {
            // Confirm contiguous run >= 48 lines
            let mut max_run = 0usize;
            let mut run = 0usize;
            for i in 0..len {
                let pi = i as isize - best_d;
                if pi >= 0 && (pi as usize) < len {
                    let ph = summaries[(pi as usize) * 4] & !1;
                    let ch = summaries[i * 4 + 1] & !1;
                    if ph == ch {
                        run += 1;
                        max_run = max_run.max(run);
                    } else {
                        run = 0;
                    }
                } else {
                    run = 0;
                }
            }
            if max_run >= 48 {
                return Some(best_d);
            }
        }
    }
    None
}

/// How much the bytes of `a` differ from those of `b`, up to the end of the shorter one.
fn sum_of_differences(a: &[u8], b: &[u8]) -> u32 {
    #[inline(always)]
    fn any(a: &[u8], b: &[u8]) -> u32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .sum()
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn with_avx2(a: &[u8], b: &[u8]) -> u32 {
            any(a, b)
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            return unsafe { with_avx2(a, b) };
        }
    }
    any(a, b)
}

fn detect_1d_scroll_shift(summaries: &[u32], len: usize) -> Option<(isize, f64)> {
    // 1. Exact hash vote pass
    if let Some(d) = detect_exact_1d_shift(summaries, len) {
        return Some((d, 0.0));
    }

    // 2. Fuzzy 4-band luma profile SAD pass (smooth / fractional & split-pane scrolling).
    //    Evaluate each active band independently (plus the combined active set) so a stationary
    //    splitter or an animating/streaming neighbor pane can never poison scroll detection.
    let max_d = (len / 2) as isize;
    let max_fuzzy = max_d;
    // A longer move than this must stand out, as many lines of text look alike.
    let usual = (len / 3).min(240) as isize;
    let lo = (len / 8).max(16);
    let hi = len.saturating_sub(lo);
    if hi <= lo + 64 {
        return None;
    }

    let mut band_sad = [0i64; 4];
    let mut band_changed = [0usize; 4];
    for i in (lo..hi).step_by(2) {
        let pp = unpack_prof(summaries[i * 4 + 2]);
        let cp = unpack_prof(summaries[i * 4 + 3]);
        for s in 0..4 {
            let d = (cp[s] - pp[s]).abs();
            band_sad[s] += d as i64;
            if d > 1 {
                band_changed[s] += 1;
            }
        }
    }

    // Every band's difference at every shift, over all lines: contiguous bytes vectorise well.
    let profile = |word: usize, band: usize| -> Vec<u8> {
        (0..len)
            .map(|i| (summaries[i * 4 + word] >> (band * 8)) as u8)
            .collect()
    };
    let mut shift_sad = [const { Vec::<u32>::new() }; 4];
    let mut coarse_sad = [const { Vec::<u32>::new() }; 4];
    let profile = &profile;
    let mut jobs = Vec::new();
    for (s, (all, coarse)) in shift_sad.iter_mut().zip(&mut coarse_sad).enumerate() {
        if band_changed[s] < 10 || band_sad[s] < 40 {
            continue;
        }
        jobs.push(move || {
            let (prev, cur) = (profile(2, s), profile(3, s));
            *all = (-max_fuzzy..=max_fuzzy)
                .map(|d| {
                    let from = lo.max(d.max(0) as usize);
                    let to = hi.min((len as isize + d.min(0)) as usize);
                    if from >= to {
                        return 0;
                    }
                    let moved = &prev[(from as isize - d) as usize..(to as isize - d) as usize];
                    sum_of_differences(&cur[from..to], moved)
                })
                .collect();
            // Every fourth line, next to each other: of `prev` once for each line to start from.
            let every_4th = |bytes: &[u8]| bytes.iter().step_by(4).copied().collect::<Vec<_>>();
            let prev: [_; 4] = std::array::from_fn(|i| every_4th(&prev[i..]));
            let cur = every_4th(&cur[lo..hi]);
            *coarse = (-usual..=usual)
                .map(|d| {
                    let first = lo as isize - d;
                    // Lines that came from above the picture.
                    let skip = (-first).max(0).unsigned_abs().div_ceil(4);
                    let from = first.wrapping_add_unsigned(skip * 4).unsigned_abs();
                    let prev = &prev[from % 4];
                    sum_of_differences(&cur[skip..], &prev[(from / 4).min(prev.len())..])
                })
                .collect();
        });
    }
    pool::par_run_scoped(jobs);

    let mut combined_mask = 0u8;
    let mut candidate_masks = [0u8; 5];
    let mut num_cands = 0usize;
    for s in 0..4 {
        if band_changed[s] >= 10 && band_sad[s] >= 40 {
            let bit = 1u8 << s;
            combined_mask |= bit;
            candidate_masks[num_cands] = bit;
            num_cands += 1;
        }
    }
    if combined_mask == 0 {
        return None;
    }
    if combined_mask.count_ones() > 1 {
        candidate_masks[num_cands] = combined_mask;
        num_cands += 1;
    }

    let eval_mask = |active_mask: u8| -> Option<(isize, f64)> {
        let mut base_sad: i64 = 0;
        let mut max_band_changed = 0usize;
        for s in 0..4 {
            if (active_mask & (1u8 << s)) != 0 {
                base_sad += band_sad[s];
                max_band_changed = max_band_changed.max(band_changed[s]);
            }
        }
        let active_bands = active_mask.count_ones() as i32;
        let min_base_sad = if active_bands == 1 { 120 } else { 60 };
        if max_band_changed < 12 || base_sad < min_base_sad {
            return None;
        }
        let prof_sad_masked = |a: &[i32; 4], b: &[i32; 4]| -> i32 {
            let mut s = 0i32;
            for k in 0..4 {
                if (active_mask & (1u8 << k)) != 0 {
                    s += (a[k] - b[k]).abs();
                }
            }
            s
        };

        // `(difference, shift)` of the best of `shifts`, looking at every `step`th line.
        let best_of = |shifts: std::ops::RangeInclusive<isize>, step: usize| -> (i64, isize) {
            let (sums, first) = match step {
                1 => (&shift_sad, -max_fuzzy),
                _ => (&coarse_sad, -usual),
            };
            let mut best = (i64::MAX, 0);
            for d in shifts.filter(|&d| d != 0) {
                let from = lo.max(d.max(0) as usize);
                let to = hi.min((len as isize + d.min(0)) as usize);
                if to < from + (hi - lo) / 4 {
                    continue;
                }
                // Lines `lo + k * step` within `from..to`.
                let lines = (to - lo).div_ceil(step) - (from - lo).div_ceil(step);
                let sad: i64 = (0..4)
                    .filter(|s| (active_mask & (1u8 << s)) != 0)
                    .map(|s| i64::from(sums[s][(d - first) as usize]))
                    .sum();
                let norm = sad * ((hi - lo) as i64 / 2) / lines as i64;
                if norm < best.0 {
                    best = (norm, d);
                }
            }
            best
        };
        let (_, center) = best_of(-usual..=usual, 4);
        let near = best_of((center - 2).max(-usual)..=(center + 2).min(usual), 1);
        let far = best_of(-max_fuzzy..=-usual - 1, 1).min(best_of(usual + 1..=max_fuzzy, 1));
        let (best_sad, best_d) = if far.0.saturating_mul(3) < near.0 {
            far
        } else {
            near
        };

        let subpel_prof_sad = |i: usize, d: isize| -> i32 {
            let pi = i as isize - d;
            let cp = unpack_prof(summaries[i * 4 + 3]);
            let p0 = unpack_prof(summaries[(pi as usize) * 4 + 2]);
            let p_prev =
                unpack_prof(summaries[((pi - 1).clamp(0, (len - 1) as isize) as usize) * 4 + 2]);
            let p_next =
                unpack_prof(summaries[((pi + 1).clamp(0, (len - 1) as isize) as usize) * 4 + 2]);
            let mut s_prev = 0i32;
            let mut s_next = 0i32;
            for k in 0..4 {
                if (active_mask & (1u8 << k)) == 0 {
                    continue;
                }
                let c = cp[k];
                let lo0 = p0[k].min(p_prev[k]);
                let hi0 = p0[k].max(p_prev[k]);
                s_prev += if c < lo0 {
                    lo0 - c
                } else if c > hi0 {
                    c - hi0
                } else {
                    0
                };
                let lo1 = p0[k].min(p_next[k]);
                let hi1 = p0[k].max(p_next[k]);
                s_next += if c < lo1 {
                    lo1 - c
                } else if c > hi1 {
                    c - hi1
                } else {
                    0
                };
            }
            s_prev.min(s_next)
        };

        let mut subpel_sad: i64 = 0;
        let mut subpel_cnt: i64 = 0;
        for i in (lo..hi).step_by(2) {
            let pi = i as isize - best_d;
            if pi >= 0 && (pi as usize) < len {
                subpel_sad += subpel_prof_sad(i, best_d) as i64;
                subpel_cnt += 1;
            }
        }
        let eff_best_sad = if subpel_cnt > 0 {
            best_sad.min(subpel_sad * ((hi - lo) as i64 / 2) / subpel_cnt)
        } else {
            best_sad
        };

        let max_ratio_pct = if active_bands == 1 { 25 } else { 35 };
        if best_d == 0 || eff_best_sad * 100 > base_sad * max_ratio_pct {
            return None;
        }

        let row_ds_limit = active_bands * 5;
        let mut best_run = 0usize;
        let mut best_changed_matched = 0usize;
        let mut run = 0usize;
        let mut run_changed_matched = 0usize;
        let mut gap = 0usize;
        for i in 0..len {
            let pi = i as isize - best_d;
            let (ok, changed_ok) = if pi >= 0 && (pi as usize) < len {
                let pp_z = unpack_prof(summaries[i * 4 + 2]);
                let cp = unpack_prof(summaries[i * 4 + 3]);
                let ds = subpel_prof_sad(i, best_d);
                let dz = prof_sad_masked(&cp, &pp_z);
                (
                    ds <= row_ds_limit && (ds <= dz || dz <= 2),
                    dz >= 2 && ds * 2 < dz,
                )
            } else {
                (false, false)
            };
            if ok {
                run += 1;
                if changed_ok {
                    run_changed_matched += 1;
                }
                gap = 0;
                if run > best_run {
                    best_run = run;
                    best_changed_matched = run_changed_matched;
                }
            } else {
                gap += 1;
                if gap > 2 {
                    run = 0;
                    run_changed_matched = 0;
                    gap = 0;
                }
            }
        }
        if best_run >= 64 && best_changed_matched >= 16 {
            // Never 0, which stands for an exact match.
            Some((best_d, (eff_best_sad as f64 / base_sad as f64).max(1e-9)))
        } else {
            None
        }
    };

    let mut winner: Option<(isize, f64)> = None;
    for &mask in &candidate_masks[..num_cands] {
        if let Some((d, ratio)) = eval_mask(mask) {
            if winner.is_none_or(|(_, best_r)| ratio < best_r) {
                winner = Some((d, ratio));
            }
        }
    }
    winner
}
