//! Hardware GPU Compute Shader (`wgpu` / Vulkan) Acceleration for `SmartTile`.
//!
//! Offloads parallel `SmartTile` compute stages to a hardware Vulkan/GLES GPU via WGSL compute shaders:
//! 1. **Dirty-tile detection & opacity classification**: compares 64x64 tiles between `ref_bgra` and `cur_bgra`
//!    in parallel across workgroups, outputting a compact per-tile bitmask (`bit 0 = dirty`, `bit 1 = opaque`).
//! 2. **Batched 64x64 `BGRA` -> `YCbCr 4:2:0` + 2D 8x8 forward `DCT` + Quantization + Dequantization +
//!    2D 8x8 inverse `IDCT` + `YCbCr 4:2:0` -> `BGRA` reference reconstruction**:
//!    Executes the exact same 32-bit fixed-point integer arithmetic (`C1..C7`, `>> 11`, `>> 17`, BT.601 `>> 8`)
//!    as the CPU scalar and AVX2/NEON implementations so encoder and decoder reference buffers remain
//!    **100% bit-identical** with zero drift.
//! 3. **Batched 8x8 inverse `IDCT` + `YCbCr 4:2:0` -> `BGRA` tile decoding** on the client.
//!
//! Automatically selects a hardware discrete or integrated GPU (`DeviceType::DiscreteGpu` or
//! `DeviceType::IntegratedGpu`), and gracefully falls back to the AVX2/NEON SIMD path on headless
//! systems with only software `llvmpipe` or when tile counts are small.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};

/// Minimum number of dirty lossy tiles in a frame to dispatch the batched GPU DCT/IDCT pipeline
/// (amortizes PCIe/DMA transfer overhead over parallel shader execution).
pub const GPU_MIN_BATCH_TILES: usize = 32;

/// WGSL compute shader implementing bit-exact `SmartTile` integer pipelines.
const SMART_TILE_WGSL: &str = include_str!("shaders/tiles.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuTileDesc {
    pub x0: u32,
    pub y0: u32,
    pub tw: u32,
    pub th: u32,
    pub pred_x: u32,
    pub pred_y: u32,
    pub has_alpha: u32,
    pub use_inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileBatchParamsUniform {
    fb_w: u32,
    fb_h: u32,
    num_tiles: u32,
    _pad0: u32,
    luma_q: [i32; 64],
    chroma_q: [i32; 64],
}

/// Persistent GPU compute context and reusable staging/storage buffers.
pub struct SmartTileGpuEngine {
    pub adapter_name: String,
    pub device_type: wgpu::DeviceType,
    drm_dev_id: Option<u64>,
    supports_dmabuf: bool,
    maps_storage_buffers: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    tile_batch_bgl: wgpu::BindGroupLayout,
    tile_batch_pipeline: wgpu::ComputePipeline,
    vram_pipelines: OnceLock<super::vram::VramPipelines>,
    /// Last timing breakdown `(upload_time, gpu_dispatch_and_readback_time, cpu_rle_and_scatter_time)`.
    pub last_timing: Mutex<(
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
    )>,
    buffers: Mutex<GpuScratchBuffers>,
}

#[derive(Default)]
struct GpuScratchBuffers {
    last_used: Option<std::time::Instant>,
    frame_capacity_bytes: u64,
    ref_buf: Option<wgpu::Buffer>,
    cur_buf: Option<wgpu::Buffer>,

    tile_batch_capacity: usize,
    tb_uniform: Option<wgpu::Buffer>,
    tb_descs_buf: Option<wgpu::Buffer>,
    tb_qblocks_buf: Option<wgpu::Buffer>,
    tb_qblocks_staging: Option<wgpu::Buffer>,
    tb_recon_buf: Option<wgpu::Buffer>,
    tb_recon_staging: Option<wgpu::Buffer>,
}

static GLOBAL_GPU_ENGINE: OnceLock<Option<Arc<SmartTileGpuEngine>>> = OnceLock::new();
static DRM_GPU_ENGINES: OnceLock<Mutex<HashMap<u64, Option<Arc<SmartTileGpuEngine>>>>> =
    OnceLock::new();

/// Obtain a reference to the singleton hardware GPU compute engine if a hardware Vulkan/GLES
/// adapter (`DiscreteGpu` or `IntegratedGpu`) is available.
pub fn global_gpu_engine() -> Option<&'static SmartTileGpuEngine> {
    GLOBAL_GPU_ENGINE
        .get_or_init(|| SmartTileGpuEngine::try_new_hardware().map(Arc::new))
        .as_deref()
}

/// Obtain a cloneable `Arc` to the singleton hardware GPU compute engine.
pub fn global_gpu_engine_arc() -> Option<Arc<SmartTileGpuEngine>> {
    GLOBAL_GPU_ENGINE
        .get_or_init(|| SmartTileGpuEngine::try_new_hardware().map(Arc::new))
        .clone()
}

/// Obtain a hardware GPU compute engine matching the given Linux DRM device ID (`st_rdev` of
/// `/dev/dri/renderD*` or `/dev/dri/card*`), sharing the global engine when on the same GPU.
pub fn engine_for_drm_dev(drm_dev_id: u64) -> Option<Arc<SmartTileGpuEngine>> {
    if let Some(global) = global_gpu_engine_arc() {
        if global.drm_dev_id == Some(drm_dev_id) {
            return Some(global);
        }
    }
    let cache = DRM_GPU_ENGINES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().ok()?;
    if let Some(existing) = map.get(&drm_dev_id) {
        return existing.clone();
    }
    let created = SmartTileGpuEngine::try_new_for_drm_dev(Some(drm_dev_id), false).map(Arc::new);
    map.insert(drm_dev_id, created.clone());
    created
}

/// Return the preference tier (`0 = DiscreteGpu`, `1 = IntegratedGpu`, `2 = VirtualGpu`,
/// `3 = Other/Unknown`) for a Linux DRM device ID (`st_rdev` of `/dev/dri/renderD*` or `card*`),
/// so callers selecting a render node automatically prefer discrete GPUs over integrated ones.
pub fn drm_dev_priority(drm_dev_id: u64) -> u8 {
    static PRIORITIES: OnceLock<Vec<(u64, u8)>> = OnceLock::new();
    let table = PRIORITIES.get_or_init(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let mut entries = Vec::new();
        for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN)) {
            let prio = match adapter.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                _ => 3,
            };
            if let Some((prim, rend)) = vulkan_adapter_drm_devs(&adapter) {
                if prim != 0 {
                    entries.push((prim, prio));
                }
                if rend != 0 {
                    entries.push((rend, prio));
                }
            }
        }
        entries
    });
    table
        .iter()
        .filter(|(dev, _)| *dev == drm_dev_id)
        .map(|(_, prio)| *prio)
        .min()
        .unwrap_or(3)
}

fn vulkan_adapter_drm_devs(adapter: &wgpu::Adapter) -> Option<(u64, u64)> {
    #[cfg(unix)]
    // SAFETY: the raw handles are only asked for their properties, while `hal_adapter` lives.
    unsafe {
        let hal_adapter = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
        let raw_inst = hal_adapter.shared_instance().raw_instance();
        let phys = hal_adapter.raw_physical_device();
        let mut drm_props = ash::vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut props2 = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props);
        raw_inst.get_physical_device_properties2(phys, &mut props2);
        let primary = if drm_props.has_primary != 0 {
            libc::makedev(drm_props.primary_major as _, drm_props.primary_minor as _)
        } else {
            0
        };
        let render = if drm_props.has_render != 0 {
            libc::makedev(drm_props.render_major as _, drm_props.render_minor as _)
        } else {
            0
        };
        if primary != 0 || render != 0 {
            return Some((primary, render));
        }
    }
    #[cfg(not(unix))]
    let _ = adapter;
    None
}

impl SmartTileGpuEngine {
    /// Initialize the `wgpu` compute pipelines on a hardware GPU (skipping CPU software adapters like `llvmpipe`).
    pub fn try_new_hardware() -> Option<Self> {
        Self::try_new_for_drm_dev(None, false)
    }

    /// Initialize the `wgpu` compute pipelines, allowing fallback CPU adapters (used in tests if no physical GPU is exposed).
    pub fn try_new_any() -> Option<Self> {
        Self::try_new_for_drm_dev(None, true)
    }

    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Whether the CPU can map the buffers that shaders write to.
    pub fn maps_storage_buffers(&self) -> bool {
        self.maps_storage_buffers
    }

    #[inline]
    pub fn supports_dmabuf(&self) -> bool {
        self.supports_dmabuf
    }

    /// The render node of the GPU, or its primary one without that.
    pub(crate) fn drm_dev(&self) -> Option<u64> {
        self.drm_dev_id
    }

    /// Drive pending `wgpu` resource reclamation without blocking.
    #[inline]
    pub fn poll_device(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// Release shared CPU-path GPU scratch buffers if they have been idle for at least `max_idle`.
    pub fn trim_idle_scratch(&self, max_idle: std::time::Duration) {
        let Ok(mut sc) = self.buffers.try_lock() else {
            return;
        };
        let has_buffers = sc.frame_capacity_bytes > 0 || sc.tile_batch_capacity > 0;
        if has_buffers && sc.last_used.is_some_and(|t| t.elapsed() >= max_idle) {
            *sc = GpuScratchBuffers::default();
            drop(sc);
            self.poll_device();
        }
    }

    #[inline]
    pub(crate) fn vram_pipelines(&self) -> &super::vram::VramPipelines {
        self.vram_pipelines
            .get_or_init(|| super::vram::VramPipelines::new(&self.device))
    }

    pub fn try_new_for_drm_dev(
        target_drm_dev: Option<u64>,
        allow_cpu_adapter: bool,
    ) -> Option<Self> {
        let backends = if target_drm_dev.is_some() {
            wgpu::Backends::VULKAN
        } else {
            wgpu::Backends::VULKAN | wgpu::Backends::GL
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapters = pollster::block_on(instance.enumerate_adapters(backends));
        let adapter = adapters
            .into_iter()
            .filter(|a| {
                let info = a.get_info();
                let hw_ok = allow_cpu_adapter
                    || matches!(
                        info.device_type,
                        wgpu::DeviceType::DiscreteGpu
                            | wgpu::DeviceType::IntegratedGpu
                            | wgpu::DeviceType::VirtualGpu
                    );
                if !hw_ok {
                    return false;
                }
                if let Some(wanted) = target_drm_dev {
                    let Some((prim, rend)) = vulkan_adapter_drm_devs(a) else {
                        return false;
                    };
                    prim == wanted || rend == wanted
                } else {
                    true
                }
            })
            .min_by_key(|a| {
                let info = a.get_info();
                let backend_prio = if info.backend == wgpu::Backend::Vulkan {
                    0
                } else {
                    1
                };
                let dev_prio = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    wgpu::DeviceType::VirtualGpu => 2,
                    _ => 3,
                };
                (backend_prio, dev_prio)
            })?;

        let info = adapter.get_info();
        let drm_devs = vulkan_adapter_drm_devs(&adapter);
        let resolved_drm_dev = target_drm_dev.or_else(|| {
            drm_devs.and_then(|(prim, rend)| {
                if rend != 0 {
                    Some(rend)
                } else if prim != 0 {
                    Some(prim)
                } else {
                    None
                }
            })
        });

        let adapter_features = adapter.features();
        let mut required_features = wgpu::Features::empty();
        if adapter_features.contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF) {
            required_features |= wgpu::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF;
        }
        if adapter_features.contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_FD) {
            required_features |= wgpu::Features::VULKAN_EXTERNAL_MEMORY_FD;
        }
        // On an integrated GPU the CPU can read shader output in place.
        let maps_storage_buffers = adapter.get_info().device_type
            == wgpu::DeviceType::IntegratedGpu
            && adapter_features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        if maps_storage_buffers {
            required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        }
        let supports_dmabuf =
            required_features.contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF);

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .max(16384),
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..wgpu::Limits::default()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SmartTileGpuEngine"),
            required_features,
            required_limits,
            // Smaller slab blocks (8-64 MiB device, 4-32 MiB host) prevent wgpu from
            // pinning 128-256 MiB VRAM + 64-128 MiB host slabs per memory type for life.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .ok()?;

        // SAFETY: the shader is part of this crate. It keeps to the bounds of its buffers, and its loops end.
        let shader = unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some("smart_tile.wgsl"),
                    source: wgpu::ShaderSource::Wgsl(SMART_TILE_WGSL.into()),
                },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        };

        let tile_batch_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_batch_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let tile_batch_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile_batch_pl"),
            bind_group_layouts: &[Some(&tile_batch_bgl)],
            immediate_size: 0,
        });

        let tile_batch_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("encode_fullres_tiles_batch_pipeline"),
                layout: Some(&tile_batch_pl),
                module: &shader,
                entry_point: Some("encode_fullres_tiles_batch"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        tracing::info!(
            adapter = %info.name,
            device_type = ?info.device_type,
            backend = ?info.backend,
            supports_dmabuf,
            maps_storage_buffers,
            "Initialized SmartTile wgpu compute shader engine"
        );

        Some(Self {
            adapter_name: info.name,
            device_type: info.device_type,
            drm_dev_id: resolved_drm_dev,
            supports_dmabuf,
            maps_storage_buffers,
            device,
            queue,
            tile_batch_bgl,
            tile_batch_pipeline,
            vram_pipelines: OnceLock::new(),
            last_timing: Mutex::new((
                std::time::Duration::ZERO,
                std::time::Duration::ZERO,
                std::time::Duration::ZERO,
            )),
            buffers: Mutex::new(GpuScratchBuffers::default()),
        })
    }

    /// Encode and reconstruct a batch of full-resolution opaque 64x64 tiles on the GPU in a single
    /// unified compute dispatch (`BGRA -> YCbCr420 -> Inter/Intra decision -> 2D 8x8 DCT -> Quantize
    /// -> Dequantize -> 2D 8x8 IDCT -> YCbCr420 -> BGRA`), invoking `consume(qblocks_flat, recon_pixels_flat)`
    /// directly on the mapped staging buffers without intermediate heap allocations.
    pub fn encode_fullres_tiles_batch_with<R, S, F: FnOnce(&mut [u8], S, &[i32], &[u8]) -> R>(
        &self,
        cur_bgra: &[u8],
        ref_bgra: &mut [u8],
        prev_ref_full: Option<&[u8]>,
        width: u32,
        height: u32,
        descs: &mut [GpuTileDesc],
        luma_q: &[i32; 64],
        chroma_q: &[i32; 64],
        prepare_descs: impl FnOnce(&[u8], &mut [GpuTileDesc]) -> S,
        on_submitted: impl FnOnce(),
        consume: F,
    ) -> Option<R> {
        let num_tiles = descs.len();
        if num_tiles == 0 || num_tiles > 65535 {
            return None;
        }
        let frame_bytes = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        let pred_bgra = prev_ref_full.unwrap_or(&*ref_bgra);
        if cur_bgra.len() != frame_bytes || pred_bgra.len() != frame_bytes {
            return None;
        }

        let mut sc = self.buffers.lock().ok()?;
        sc.last_used = Some(std::time::Instant::now());
        let frame_u64 = frame_bytes as u64;
        if sc.frame_capacity_bytes < frame_u64 {
            let cap = frame_u64.next_power_of_two().max(4 * 1024 * 1024);
            sc.ref_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_pred_bgra_buf"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            sc.cur_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_cur_bgra_buf"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            sc.frame_capacity_bytes = cap;
        }

        if sc.tb_uniform.is_none() {
            sc.tb_uniform = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_uniform"),
                size: std::mem::size_of::<TileBatchParamsUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        // Layout in `tb_qblocks` per tile: `3073` i32s per tile (`1 + 96 * 32`):
        // - word 0 (`qout_tile_base + 0`): `is_inter` flag (`0` or `1`)
        // - words `1..3073` (`qout_tile_base + 1 + seq_blk * 32`): up to 96 quantized 8x8 blocks (64 i16s = 32 i32s per block)
        if sc.tile_batch_capacity < num_tiles {
            let cap_tiles = num_tiles.next_power_of_two().max(128);
            let descs_cap = (cap_tiles * std::mem::size_of::<GpuTileDesc>()) as u64;
            let qblocks_cap = (cap_tiles * 3073 * std::mem::size_of::<i32>()) as u64;
            let recon_cap = (cap_tiles * 4096 * 4) as u64;

            sc.tb_descs_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_descs_buf"),
                size: descs_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            sc.tb_qblocks_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_qblocks_buf"),
                size: qblocks_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            sc.tb_qblocks_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_qblocks_staging"),
                size: qblocks_cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            sc.tb_recon_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_recon_buf"),
                size: recon_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            sc.tb_recon_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tb_recon_staging"),
                size: recon_cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            sc.tile_batch_capacity = cap_tiles;
        }

        let uniform = TileBatchParamsUniform {
            fb_w: width,
            fb_h: height,
            num_tiles: num_tiles as u32,
            _pad0: 0,
            luma_q: *luma_q,
            chroma_q: *chroma_q,
        };

        let u_buf = sc.tb_uniform.as_ref()?;
        let descs_buf = sc.tb_descs_buf.as_ref()?;
        let cur_buf = sc.cur_buf.as_ref()?;
        let pred_buf = sc.ref_buf.as_ref()?;
        let q_buf = sc.tb_qblocks_buf.as_ref()?;
        let q_staging = sc.tb_qblocks_staging.as_ref()?;
        let recon_buf = sc.tb_recon_buf.as_ref()?;
        let recon_staging = sc.tb_recon_staging.as_ref()?;

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tb_bg"),
            layout: &self.tile_batch_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: descs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pred_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: recon_buf.as_entire_binding(),
                },
            ],
        });

        let q_bytes = (num_tiles * 3073 * std::mem::size_of::<i32>()) as u64;
        let recon_bytes = (num_tiles * 4096 * 4) as u64;

        let t_up0 = std::time::Instant::now();
        self.queue
            .write_buffer(u_buf, 0, bytemuck::bytes_of(&uniform));
        self.queue.write_buffer(cur_buf, 0, cur_bgra);
        let any_inter = descs.iter().any(|d| d.use_inter != 0);
        if any_inter {
            self.queue.write_buffer(pred_buf, 0, pred_bgra);
        }
        // Kick off PCIe DMA transfer of the 16.5 MB framebuffers while the CPU executes 2D motion estimation!
        self.queue.submit(std::iter::empty());
        let d_up = t_up0.elapsed();

        let prep_state = prepare_descs(&*ref_bgra, descs);
        self.queue
            .write_buffer(descs_buf, 0, bytemuck::cast_slice(descs));

        let t_sub0 = std::time::Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tb_encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tb_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.tile_batch_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(num_tiles as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(q_buf, 0, q_staging, 0, q_bytes);
        encoder.copy_buffer_to_buffer(recon_buf, 0, recon_staging, 0, recon_bytes);
        self.queue.submit(Some(encoder.finish()));

        let q_slice = q_staging.slice(0..q_bytes);
        let recon_slice = recon_staging.slice(0..recon_bytes);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        q_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx1.send(res);
        });
        recon_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        // Flush async work to the driver before overlapping CPU work!
        let _ = self.device.poll(wgpu::PollType::Poll);
        on_submitted();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if rx1.recv().ok().and_then(|r| r.ok()).is_none()
            || rx2.recv().ok().and_then(|r| r.ok()).is_none()
        {
            q_staging.unmap();
            recon_staging.unmap();
            return None;
        }
        let d_gpu = t_sub0.elapsed();

        let t_rle0 = std::time::Instant::now();
        let res = match (q_slice.get_mapped_range(), recon_slice.get_mapped_range()) {
            (Ok(q_mapped), Ok(recon_mapped)) => {
                let q_i32: &[i32] = bytemuck::cast_slice(&q_mapped);
                Some(consume(ref_bgra, prep_state, q_i32, &recon_mapped))
            }
            _ => None,
        };
        let d_rle = t_rle0.elapsed();
        if let Ok(mut lt) = self.last_timing.lock() {
            *lt = (d_up, d_gpu, d_rle);
        }
        q_staging.unmap();
        recon_staging.unmap();
        res
    }
}
