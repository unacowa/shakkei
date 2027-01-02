//! GPU buffer import and zero-copy VRAM frame handoff for hardware-accelerated Wayland clients.
//!
//! Opens an offscreen GLES context on a DRM render node so the compositor can advertise
//! `zwp_linux_dmabuf_v1` (and `wp_linux_drm_syncobj_v1` where the kernel supports it). Clients
//! (Mesa EGL/Vulkan, Xwayland glamor, NVIDIA's EGL) then render on the GPU and hand over dmabufs.
//!
//! When `SmartTileGpuEngine` supports Vulkan `DMA-BUF` sharing on the same render node, client
//! dmabufs (resolving vendor modifiers, DCC/CCS compression, external YUV, and `wp_viewporter`
//! crops) that the encoder cannot read where they are are rendered into pooled Vulkan-exported linear `Dmabuf` textures in VRAM
//! and handed straight to `SmartTileEncoder::encode_gpu_texture` with **zero CPU pixel copies**.
//! Otherwise, falls back to asynchronous GLES PBO readback into CPU `BGRA`.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use shakkei_codec::smart_tile::dmabuf::{DmabufImage, DmabufPlane, ImportedImage};
use shakkei_codec::smart_tile::gpu::{drm_dev_priority, engine_for_drm_dev, SmartTileGpuEngine};
use shakkei_codec::smart_tile::vram::{ExportedDmabufTexture, FrameMemory, GpuTextureFrame};
use shakkei_proto::WindowId;
use smithay::backend::allocator::dmabuf::{
    Dmabuf, DmabufFlags, DmabufMapping, DmabufMappingMode, DmabufSyncFlags, WeakDmabuf,
};
use smithay::backend::allocator::{Buffer as _, Format, Fourcc, Modifier};
use smithay::backend::drm::{DrmDeviceFd, DrmNode, NodeType};
use smithay::backend::egl::fence::EGLFence;
use smithay::backend::egl::{EGLContext, EGLDevice, EGLDisplay};
use smithay::backend::renderer::gles::{
    GlesFrame, GlesMapping, GlesRenderer, GlesTexProgram, GlesTexture, Uniform, UniformName,
    UniformType,
};
use smithay::backend::renderer::{
    Bind, Color32F, ExportMem, Frame, ImportDma, ImportMem, ImportMemWl, Offscreen, Renderer,
    Texture,
};
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::utils::{
    Buffer as BufferCoord, DeviceFd, Physical, Point, Rectangle, Size, Transform,
};
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::drm_syncobj::supports_syncobj_eventfd;
use tracing::{debug, info, warn};

use crate::app_frames::{AppFrame, EncodeTime};
use crate::damage::FrameDamage;
use crate::shm_frames::ShmSource;

/// Readback textures kept for reuse; one per buffer size, so windows and subsurfaces of
/// different sizes don't reallocate on every frame.
const MAX_CACHED_TARGETS: usize = 8;

/// CPU surface frames kept uploaded for compositing.
const MAX_CACHED_UPLOADS: usize = 16;

/// Area-average (box) downscaling: each output pixel averages the source texels its footprint
/// (`ratio` texels across) covers, weighted by coverage. Texels are sampled at their centres, so
/// the sampler's filter doesn't matter. Footprints up to [`MAX_BOX_RATIO`] texels are supported.
const BOX_DOWNSCALE_SHADER: &str = r#"#version 100

//_DEFINES_

#if defined(EXTERNAL)
#extension GL_OES_EGL_image_external : require
#endif

#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

#if defined(EXTERNAL)
uniform samplerExternalOES tex;
#else
uniform sampler2D tex;
#endif

uniform float alpha;
uniform vec2 tex_size;
uniform vec2 ratio;
varying vec2 v_coords;

#if defined(DEBUG_FLAGS)
uniform float tint;
#endif

void main() {
    vec2 center = v_coords * tex_size;
    vec2 lo = center - 0.5 * ratio;
    vec2 hi = center + 0.5 * ratio;
    vec2 base = floor(lo);
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int j = 0; j < 8; j++) {
        float ty = base.y + float(j);
        if (ty >= hi.y) break;
        float wy = min(ty + 1.0, hi.y) - max(ty, lo.y);
        for (int i = 0; i < 8; i++) {
            float tx = base.x + float(i);
            if (tx >= hi.x) break;
            float w = wy * (min(tx + 1.0, hi.x) - max(tx, lo.x));
            sum += texture2D(tex, (vec2(tx, ty) + 0.5) / tex_size) * w;
            total += w;
        }
    }
    vec4 color = sum / max(total, 1e-6);

#if defined(NO_ALPHA)
    color = vec4(color.rgb, 1.0) * alpha;
#else
    color = color * alpha;
#endif

#if defined(DEBUG_FLAGS)
    if (tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
"#;

/// The largest downscale ratio [`BOX_DOWNSCALE_SHADER`] handles: its loops take at most 8 taps.
pub const MAX_BOX_RATIO: f64 = 7.0;

/// Maximum idle pooled zero-copy Vulkan/GLES DMABUF slots retained across window sizes.
const MAX_IDLE_ZERO_COPY_SLOTS: usize = 6;

/// Maximum total VRAM retained by idle pooled zero-copy slots (6 x 1080p or 2 x 4K).
const MAX_IDLE_ZERO_COPY_BYTES: u64 = 64 * 1024 * 1024;

/// How long unused pooled zero-copy DMABUF slots, readback targets, and idle GPU scratch buffers
/// are retained before being released back to Vulkan/GLES.
pub const GPU_IDLE_TTL: Duration = Duration::from_secs(15);

/// How the compositor picks the GPU that clients render on.
#[derive(Debug, Clone, Default)]
pub enum GpuMode {
    /// Use the first hardware render node EGL reports that initializes.
    #[default]
    Auto,
    /// Use the given DRM node (`/dev/dri/renderD128`, or a primary `/dev/dri/cardN` node).
    Node(PathBuf),
    /// Offer clients only `wl_shm` (software rendering).
    Disabled,
}

/// A client frame as tightly packed, premultiplied BGRA rows: `(width, height, bytes)`.
pub type BgraFrame = (u32, u32, Vec<u8>);

/// A single Vulkan-allocated linear `Dmabuf` texture shared with GLES (`Bind<Dmabuf>`).
struct ZeroCopySlot {
    exported: ExportedDmabufTexture,
    dmabuf: Dmabuf,
    rb_swizzle: bool,
    last_used: Instant,
    /// Allocated in memory the CPU can write frames into.
    cpu_writable: bool,
    /// The slot's memory for the CPU to write, mapped on first use; `None` inside if it can't be.
    mapping: Option<Option<DmabufMapping>>,
}

impl ZeroCopySlot {
    fn byte_size(&self) -> u64 {
        u64::from(self.exported.stride).saturating_mul(u64::from(self.exported.height))
    }
}

#[derive(Default)]
struct ZeroCopyPoolInner {
    free_slots: Vec<ZeroCopySlot>,
}

impl ZeroCopyPoolInner {
    fn evict_expired(&mut self, now: Instant, max_idle: Duration) -> Vec<ZeroCopySlot> {
        let mut evicted = Vec::new();
        let mut i = 0;
        while i < self.free_slots.len() {
            if now.saturating_duration_since(self.free_slots[i].last_used) >= max_idle {
                evicted.push(self.free_slots.remove(i));
            } else {
                i += 1;
            }
        }
        evicted
    }
}

struct CheckedOutSlot {
    slot: Option<ZeroCopySlot>,
    pool: Arc<Mutex<ZeroCopyPoolInner>>,
}

impl Drop for CheckedOutSlot {
    fn drop(&mut self) {
        let Some(mut slot) = self.slot.take() else {
            return;
        };
        let now = Instant::now();
        slot.last_used = now;
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut evicted = guard.evict_expired(now, GPU_IDLE_TTL);
        let new_bytes = slot.byte_size();
        if new_bytes > MAX_IDLE_ZERO_COPY_BYTES {
            evicted.push(slot);
        } else {
            let mut pooled_bytes: u64 = guard.free_slots.iter().map(ZeroCopySlot::byte_size).sum();
            // Evict oldest (LRU) slots so stale resize dimensions cannot pin VRAM
            // or block newly active sizes from being pooled.
            while !guard.free_slots.is_empty()
                && (guard.free_slots.len() >= MAX_IDLE_ZERO_COPY_SLOTS
                    || pooled_bytes.saturating_add(new_bytes) > MAX_IDLE_ZERO_COPY_BYTES)
            {
                let old = guard.free_slots.remove(0);
                pooled_bytes = pooled_bytes.saturating_sub(old.byte_size());
                evicted.push(old);
            }
            guard.free_slots.push(slot);
        }
        drop(guard);
        if let Some(engine) = evicted.first().map(|s| Arc::clone(&s.exported.engine)) {
            drop(evicted);
            engine.poll_device();
            engine.trim_idle_scratch(GPU_IDLE_TTL);
        }
    }
}

/// Whose memory a frame is in.
#[derive(Clone)]
enum FrameHold {
    /// A copy of ours.
    Slot(Arc<CheckedOutSlot>),
    App(Arc<AppFrame>),
}

/// Reference-counted handle to a VRAM-resident window texture (recycled automatically on drop).
#[derive(Clone)]
pub struct GpuFrameHandle {
    inner: FrameHold,
    /// Set if it is what an app committed, not something made of it.
    encode_time: Option<EncodeTime>,
    pub crop_x: u32,
    pub crop_y: u32,
    pub width: u32,
    pub height: u32,
}

impl std::fmt::Debug for GpuFrameHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuFrameHandle")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("crop_x", &self.crop_x)
            .field("crop_y", &self.crop_y)
            .finish()
    }
}

impl PartialEq for GpuFrameHandle {
    fn eq(&self, other: &Self) -> bool {
        let same = match (&self.inner, &other.inner) {
            (FrameHold::Slot(a), FrameHold::Slot(b)) => Arc::ptr_eq(a, b),
            (FrameHold::App(a), FrameHold::App(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        same && self.crop_x == other.crop_x
            && self.crop_y == other.crop_y
            && self.width == other.width
            && self.height == other.height
    }
}
impl Eq for GpuFrameHandle {}

impl GpuFrameHandle {
    /// The app's buffer it is in, if it is not a copy.
    pub(crate) fn app_frame(&self) -> Option<&Arc<AppFrame>> {
        match &self.inner {
            FrameHold::App(frame) => Some(frame),
            FrameHold::Slot(_) => None,
        }
    }

    pub(crate) fn set_encode_time(&mut self, time: EncodeTime) {
        self.encode_time = Some(time);
    }

    /// To be kept while the frame is encoded.
    pub(crate) fn measure_encode(&self) -> Option<impl Drop> {
        self.encode_time.as_ref().map(EncodeTime::measure)
    }

    fn dmabuf(&self) -> &Dmabuf {
        match &self.inner {
            FrameHold::App(frame) => &frame.dmabuf,
            FrameHold::Slot(slot) => &slot.slot.as_ref().expect("CheckedOutSlot live").dmabuf,
        }
    }

    pub fn as_texture_frame(&self) -> GpuTextureFrame {
        let checked_out = match &self.inner {
            FrameHold::App(frame) => {
                let position = (self.crop_x, self.crop_y);
                let size = (self.width, self.height);
                return frame.image.frame(position, size, frame.take());
            }
            FrameHold::Slot(slot) => slot,
        };
        let slot = checked_out.slot.as_ref().expect("CheckedOutSlot live");
        GpuTextureFrame {
            engine: Arc::clone(&slot.exported.engine),
            texture: slot.exported.texture.clone(),
            view: slot.exported.view.clone(),
            crop_x: self.crop_x,
            crop_y: self.crop_y,
            width: self.width,
            height: self.height,
            rb_swizzle: slot.rb_swizzle,
            memory: FrameMemory::Shared,
            hold: Some(checked_out.clone()),
        }
    }

    pub fn read_to_cpu_bgra(&self) -> Option<Vec<u8>> {
        self.as_texture_frame().read_to_cpu_bgra()
    }
}

/// Window or surface pixels: either CPU-side `BGRA` (`wl_shm` / fallback) or VRAM-resident (`dmabuf`).
#[derive(Clone, Debug)]
pub enum FramePixels {
    Cpu(Arc<Vec<u8>>),
    Gpu(GpuFrameHandle),
}

impl PartialEq for FramePixels {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Cpu(a), Self::Cpu(b)) => Arc::ptr_eq(a, b) || a == b,
            (Self::Gpu(a), Self::Gpu(b)) => a == b,
            _ => false,
        }
    }
}
impl Eq for FramePixels {}

impl FramePixels {
    /// Whether frames of `width`x`height` on the CPU differ inside `damage`. Finds most new
    /// frames different at once, where `==` reads on until the first difference. `false` says
    /// nothing.
    pub(crate) fn differs_in(
        &self,
        other: &Self,
        (width, height): (u32, u32),
        damage: &FrameDamage,
    ) -> bool {
        let (Self::Cpu(a), Self::Cpu(b)) = (self, other) else {
            return false;
        };
        let stride = width as usize * 4;
        if a.len() != b.len() || a.len() != stride * height as usize {
            return false;
        }
        let rects = damage.clipped_rects(width, height).unwrap_or_default();
        rects.into_iter().any(|(x, y, w, h)| {
            (y..y + h).any(|row| {
                let at = row as usize * stride + x as usize * 4;
                let row = at..at + w as usize * 4;
                a[row.clone()] != b[row]
            })
        })
    }

    /// Materialize CPU `BGRA` bytes on demand (zero-cost clone for `Cpu`; GPU staging readback for
    /// cold paths like popups, cursors, `Lz4Delta`, or multi-subsurface trees).
    pub fn to_cpu_bgra(&self) -> Arc<Vec<u8>> {
        match self {
            Self::Cpu(b) => Arc::clone(b),
            Self::Gpu(g) => Arc::new(
                g.read_to_cpu_bgra()
                    .unwrap_or_else(|| vec![0u8; (g.width as usize) * (g.height as usize) * 4]),
            ),
        }
    }
}

/// A committed surface frame `(width, height, pixels)`.
pub type ImportedFrame = (u32, u32, FramePixels);

/// A surface frame `(pixels, width, height, destination)` for [`GpuImporter::composite`].
pub type CompositeLayer = (FramePixels, u32, u32, Rectangle<i32, Physical>);

/// A part of a window's or popup's frame, and where it goes.
#[derive(Debug, Clone)]
pub(crate) struct CroppedLayer<P> {
    pub(crate) id: WindowId,
    pub(crate) pixels: P,
    /// Width and height of the frame.
    pub(crate) size: (u32, u32),
    pub(crate) from: Rectangle<i32, Physical>,
    pub(crate) to: Rectangle<i32, Physical>,
}

/// Textures of the CPU frames of windows and popups, kept so that only what changed of them has
/// to be uploaded.
#[derive(Default)]
pub(crate) struct Uploads(HashMap<WindowId, Upload>);

struct Upload {
    texture: GlesTexture,
    size: (u32, u32),
    /// Where the texture is not as the latest frame.
    stale: FrameDamage,
}

impl Uploads {
    /// A new frame of `id` differs from the one before by `damage`.
    pub(crate) fn outdate(&mut self, id: WindowId, damage: &FrameDamage) {
        if let Some(upload) = self.0.get_mut(&id) {
            upload.stale.merge(damage.clone());
        }
    }

    pub(crate) fn forget(&mut self, id: WindowId) {
        self.0.remove(&id);
    }

    fn texture(
        &mut self,
        renderer: &mut GlesRenderer,
        id: WindowId,
        bytes: &[u8],
        size: (u32, u32),
    ) -> Result<GlesTexture> {
        let (width, height) = size;
        if bytes.len() != (width * height * 4) as usize {
            bail!("a frame of {} bytes for {size:?}", bytes.len());
        }
        let known = self.0.get_mut(&id).filter(|upload| upload.size == size);
        let changed = known.and_then(|u| Some((u.stale.clipped_rects(width, height)?, u)));
        if let Some((rects, upload)) = changed {
            for (x, y, w, h) in rects {
                let at = (x as i32, y as i32).into();
                let rect = Rectangle::new(at, (w as i32, h as i32).into());
                renderer
                    .update_memory(&upload.texture, bytes, rect)
                    .map_err(|e| anyhow!("failed to upload a part of a frame: {e:?}"))?;
            }
            upload.stale = FrameDamage::empty();
            return Ok(upload.texture.clone());
        }
        let whole = (width as i32, height as i32).into();
        let texture = renderer
            .import_memory(bytes, Fourcc::Argb8888, whole, false)
            .map_err(|e| anyhow!("failed to upload a frame: {e:?}"))?;
        let upload = Upload {
            texture: texture.clone(),
            size,
            stale: FrameDamage::empty(),
        };
        self.0.insert(id, upload);
        Ok(texture)
    }
}

/// Makes frames in VRAM that other programs can read, rows in order and nothing compressed.
#[derive(Clone)]
pub(crate) struct FrameAllocator {
    engine: Arc<SmartTileGpuEngine>,
    node: DrmNode,
}

impl FrameAllocator {
    pub(crate) fn allocate(&self, width: u32, height: u32) -> Option<SharedFrame> {
        let (fourcc, bgra, swizzle, cpu_writable) = (Fourcc::Argb8888, true, false, false);
        let (engine, node) = (&self.engine, self.node);
        allocate_zero_copy_slot(
            engine,
            node,
            width,
            height,
            fourcc,
            bgra,
            swizzle,
            cpu_writable,
        )
        .map(SharedFrame)
    }
}

/// A frame of BGRA that other programs read, for [`GpuImporter::draw_shared`].
pub(crate) struct SharedFrame(ZeroCopySlot);

impl SharedFrame {
    pub(crate) fn dmabuf(&self) -> &Dmabuf {
        &self.0.dmabuf
    }
}

/// A texture, the part of it to draw, and where.
type TextureLayer = (
    GlesTexture,
    Rectangle<f64, BufferCoord>,
    Rectangle<i32, Physical>,
);

/// A GPU copy or zero-copy VRAM blit that has been queued.
pub enum PendingReadback {
    ZeroCopy(GpuFrameHandle),
    Cpu {
        mapping: GlesMapping,
        /// The copy is RGBA and must be swizzled to BGRA.
        swizzle: bool,
    },
}

/// Result of starting a dmabuf import/blit.
pub enum Readback {
    /// The frame is ready synchronously.
    Ready(ImportedFrame),
    /// The GPU work is queued; call [`GpuImporter::finish_readback`] once `fence` is readable.
    Pending {
        readback: PendingReadback,
        fence: OwnedFd,
    },
    /// The GPU work is queued, but the driver can't export its fence as an fd.
    Polled {
        readback: PendingReadback,
        fence: EGLFence,
    },
}

/// How completion of queued GPU work can be observed.
enum QueuedFence {
    Native(OwnedFd),
    Polled(EGLFence),
}

struct ZeroCopyConfig {
    engine: Arc<SmartTileGpuEngine>,
    fourcc: Fourcc,
    bgra_format: bool,
    rb_swizzle: bool,
    render_transform: Transform,
    pool: Arc<Mutex<ZeroCopyPoolInner>>,
    /// The buffers of apps as the encoder sees them, or `None` for those it cannot read.
    imported: HashMap<WeakDmabuf, Option<Arc<ImportedImage>>>,
}

/// Offscreen GLES renderer that turns client dmabufs into VRAM `GpuFrameHandle`s (or CPU BGRA fallback).
pub struct GpuImporter {
    renderer: GlesRenderer,
    node: DrmNode,
    /// Device for importing explicit-sync timelines, when the kernel supports it.
    syncobj_device: Option<DrmDeviceFd>,
    /// Zero-copy Vulkan <-> GLES DMABUF pool when supported on this render node.
    zero_copy: Option<ZeroCopyConfig>,
    /// Reusable CPU-readback render targets keyed by size (fallback path).
    targets: HashMap<(i32, i32), (GlesTexture, Instant)>,
    /// Whether the driver reads back `GL_BGRA` directly; otherwise read RGBA and swizzle.
    bgra_readback: bool,
    /// Textures of CPU surface frames uploaded for [`GpuImporter::composite`], keyed by
    /// the (immutable) frame bytes they hold.
    uploads: Vec<(Weak<Vec<u8>>, GlesTexture)>,
    /// [`BOX_DOWNSCALE_SHADER`], compiled on first use; `Err` if it failed to compile.
    box_program: Option<std::result::Result<GlesTexProgram, ()>>,
}

impl GpuImporter {
    /// Open the render node selected by `mode`. Returns `Ok(None)` for [`GpuMode::Disabled`].
    pub fn new(mode: &GpuMode) -> Result<Option<Self>> {
        let wanted = match mode {
            GpuMode::Disabled => return Ok(None),
            GpuMode::Auto => None,
            GpuMode::Node(path) => Some(render_node_for(path)?),
        };

        // smithay panics rather than erroring if libEGL can't be loaded.
        if !libegl_available() {
            bail!("libEGL.so.1 is not installed");
        }

        let mut candidates: Vec<(EGLDevice, DrmNode)> = EGLDevice::enumerate()
            .context("EGL cannot enumerate GPU devices")?
            .filter(|dev| !dev.is_software())
            .filter_map(|dev| {
                let node = dev.try_get_render_node().ok().flatten()?;
                Some((dev, node))
            })
            .filter(|(_, node)| wanted.is_none_or(|w| w.dev_id() == node.dev_id()))
            .collect();

        // EGL enumerates PCI bus order (often placing a motherboard iGPU ahead of a discrete GPU);
        // prefer discrete GPUs in `Auto` mode while keeping integrated GPUs as fallback.
        if wanted.is_none() && candidates.len() > 1 {
            candidates.sort_by_key(|(_, node)| drm_dev_priority(node.dev_id()));
        }

        if candidates.is_empty() {
            return Err(match &wanted {
                Some(w) => anyhow!("EGL reports no GPU for {}", node_path(w)),
                None => anyhow!("no hardware EGL device with a DRM render node found"),
            });
        }

        let mut errors = Vec::new();
        for (device, node) in candidates {
            match Self::open(device, node) {
                Ok(gpu) => return Ok(Some(gpu)),
                Err(err) => {
                    warn!(node = %node_path(&node), error = %format!("{err:#}"), "GPU unusable");
                    errors.push(format!("{}: {err:#}", node_path(&node)));
                }
            }
        }
        bail!("no usable GPU ({})", errors.join("; "))
    }

    fn open(device: EGLDevice, node: DrmNode) -> Result<Self> {
        // SAFETY: the display, context, and renderer are only used from the compositor thread.
        let display = unsafe { EGLDisplay::new(device) }.context("failed to open EGL display")?;
        let context = EGLContext::new(&display).context("failed to create EGL context")?;
        let renderer =
            // SAFETY: as above.
            unsafe { GlesRenderer::new(context) }.context("failed to create GLES renderer")?;

        let mut renderer = renderer;
        if renderer.dmabuf_formats().iter().next().is_none() {
            bail!("driver supports no dmabuf formats");
        }
        // Clients will hand this GPU every frame, so make sure frames can actually be read back
        // before advertising it; otherwise windows would stay blank instead of using wl_shm.
        let bgra_readback = match probe_readback(&mut renderer, true) {
            Ok(()) => true,
            Err(bgra_err) => {
                debug!(error = %format!("{bgra_err:#}"), "GL_BGRA readback unavailable");
                probe_readback(&mut renderer, false).context("cannot read rendered frames back")?;
                false
            }
        };

        let zero_copy = probe_zero_copy(&mut renderer, node);

        let syncobj_device = open_syncobj_device(&node);
        info!(
            node = %node_path(&node),
            explicit_sync = syncobj_device.is_some(),
            zero_copy_vram = zero_copy.is_some(),
            "GPU acceleration available to clients"
        );
        Ok(Self {
            renderer,
            node,
            syncobj_device,
            zero_copy,
            targets: HashMap::new(),
            bgra_readback,
            uploads: Vec::new(),
            box_program: None,
        })
    }

    /// The render node clients should allocate buffers on.
    pub fn node(&self) -> DrmNode {
        self.node
    }

    /// The dmabuf formats and modifiers clients may submit.
    pub fn formats(&self) -> Vec<Format> {
        self.renderer.dmabuf_formats().into_iter().collect()
    }

    /// Device for `wp_linux_drm_syncobj_v1`, if the kernel supports syncobj eventfds.
    pub fn syncobj_device(&self) -> Option<DrmDeviceFd> {
        self.syncobj_device.clone()
    }

    /// Check that a client dmabuf can be imported; called on `zwp_linux_buffer_params_v1.create`.
    pub fn can_import(&mut self, dmabuf: &Dmabuf) -> bool {
        match self.renderer.import_dmabuf(dmabuf, None) {
            Ok(_) => true,
            Err(err) => {
                debug!(error = ?err, format = ?dmabuf.format(), "rejecting client dmabuf");
                false
            }
        }
    }

    /// The part `crop` of `dmabuf` as a frame without a copy, or why there has to be one. The app
    /// must not draw to the buffer as long as the frame exists.
    pub(crate) fn read_in_place(
        &mut self,
        dmabuf: &Dmabuf,
        crop: Option<Rectangle<f64, BufferCoord>>,
    ) -> std::result::Result<GpuFrameHandle, &'static str> {
        let Some(zc) = self.zero_copy.as_mut() else {
            return Err("the encoder shares no memory with the renderer");
        };
        if !dmabuf.flags().is_empty() {
            return Err("the rows are in another order");
        }
        let src = crop.unwrap_or_else(|| Rectangle::from_size(dmabuf.size().to_f64()));
        let whole = src.to_i32_round::<i32>();
        if whole.to_f64() != src || whole.is_empty() {
            return Err("the crop is not on whole pixels");
        }
        let image = zc.imported.entry(dmabuf.weak()).or_insert_with(|| {
            let started = Instant::now();
            let format = dmabuf.format();
            let result = import_app_buffer(&zc.engine, self.node, dmabuf);
            debug!(
                size = ?dmabuf.size(),
                format = ?format.code,
                modifier = ?format.modifier,
                planes = dmabuf.num_planes(),
                import_us = started.elapsed().as_micros() as u64,
                refused = result.as_ref().err().map(|err| format!("{err:#}")),
                "showed the encoder an app's buffer"
            );
            result.ok().map(Arc::new)
        });
        let image = image.as_ref().ok_or("the encoder cannot read the buffer")?;
        Ok(GpuFrameHandle {
            crop_x: whole.loc.x as u32,
            crop_y: whole.loc.y as u32,
            width: whole.size.w as u32,
            height: whole.size.h as u32,
            inner: FrameHold::App(Arc::new(AppFrame::new(dmabuf.clone(), Arc::clone(image)))),
            encode_time: None,
        })
    }

    /// Let go of the memory of buffers that apps destroyed.
    pub(crate) fn forget_destroyed(&mut self) {
        if let Some(zc) = self.zero_copy.as_mut() {
            zc.imported.retain(|dmabuf, _| !dmabuf.is_gone());
            zc.engine.poll_device();
        }
        let _ = self.renderer.cleanup_texture_cache();
    }

    /// Queue a VRAM-to-VRAM blit (zero CPU copy) or fallback CPU readback of `dmabuf` without blocking.
    ///
    /// The client buffer must stay unreleased until the fence signals (`finish_readback`).
    pub fn start_readback(
        &mut self,
        dmabuf: &Dmabuf,
        crop: Option<Rectangle<f64, BufferCoord>>,
    ) -> Result<Readback> {
        let buffer_size = dmabuf.size();
        if buffer_size.w <= 0 || buffer_size.h <= 0 {
            bail!("empty dmabuf");
        }
        let src = crop.unwrap_or_else(|| Rectangle::from_size(buffer_size.to_f64()));
        let size: Size<i32, BufferCoord> = (
            (src.size.w.round() as i32).max(1),
            (src.size.h.round() as i32).max(1),
        )
            .into();
        let texture = self
            .renderer
            .import_dmabuf(dmabuf, None)
            .map_err(|e| anyhow!("dmabuf import failed: {e:?}"))?;

        if let Some(zc_res) = self.try_start_zero_copy(&texture, src, size) {
            return Ok(zc_res);
        }

        let now = Instant::now();
        let key = (size.w, size.h);
        if !self.targets.contains_key(&key) && self.targets.len() >= MAX_CACHED_TARGETS {
            self.targets.clear();
        }
        let target = match self.targets.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => {
                let entry = e.into_mut();
                entry.1 = now;
                &mut entry.0
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let texture: GlesTexture = self
                    .renderer
                    .create_buffer(Fourcc::Abgr8888, size)
                    .map_err(|e| anyhow!("failed to allocate readback texture: {e:?}"))?;
                &mut e.insert((texture, now)).0
            }
        };

        let out_size: Size<i32, Physical> = (size.w, size.h).into();
        let full = Rectangle::from_size(out_size);
        let mut fb = self
            .renderer
            .bind(target)
            .map_err(|e| anyhow!("failed to bind readback texture: {e:?}"))?;
        {
            // Drawing (rather than reading the client texture directly) resolves tiled and
            // compressed modifiers, external-only (YUV) formats, and y-inverted buffers.
            let mut frame = self
                .renderer
                .render(&mut fb, out_size, Transform::Normal)
                .map_err(|e| anyhow!("failed to start readback frame: {e:?}"))?;
            frame
                .clear(Color32F::TRANSPARENT, &[full])
                .map_err(|e| anyhow!("{e:?}"))?;
            Frame::render_texture_from_to(
                &mut frame,
                &texture,
                src,
                full,
                &[full],
                &[],
                Transform::Normal,
                1.0,
            )
            .map_err(|e| anyhow!("failed to draw client dmabuf: {e:?}"))?;
            let _ = frame
                .finish()
                .map_err(|e| anyhow!("failed to finish readback frame: {e:?}"))?;
        }

        let region = Rectangle::from_size(size);
        let mut readback = None;
        if self.bgra_readback {
            match self
                .renderer
                .copy_framebuffer(&fb, region, Fourcc::Argb8888)
            {
                Ok(mapping) => {
                    readback = Some(PendingReadback::Cpu {
                        mapping,
                        swizzle: false,
                    })
                }
                Err(err) => debug!(error = ?err, "GL_BGRA readback failed; reading RGBA instead"),
            }
        }
        let readback = match readback {
            Some(r) => r,
            None => PendingReadback::Cpu {
                mapping: self
                    .renderer
                    .copy_framebuffer(&fb, region, Fourcc::Abgr8888)
                    .map_err(|e| anyhow!("failed to read back frame: {e:?}"))?,
                swizzle: true,
            },
        };
        drop(fb);

        match self.queue_fence() {
            Some(QueuedFence::Native(fence)) => Ok(Readback::Pending { readback, fence }),
            Some(QueuedFence::Polled(fence)) => Ok(Readback::Polled { readback, fence }),
            None => Ok(Readback::Ready(self.finish_readback(readback)?)),
        }
    }

    fn try_start_zero_copy(
        &mut self,
        client_tex: &GlesTexture,
        src: Rectangle<f64, BufferCoord>,
        size: Size<i32, BufferCoord>,
    ) -> Option<Readback> {
        let zc = self.zero_copy.as_ref()?;
        let w = size.w as u32;
        let h = size.h as u32;
        let mut slot = self.checkout_zero_copy_slot(w, h, false)?;

        let out_size: Size<i32, Physical> = (size.w, size.h).into();
        let full = Rectangle::from_size(out_size);
        let render_transform = zc.render_transform;
        let pool = Arc::clone(&zc.pool);

        let blit_ok = (|| -> Result<()> {
            let mut fb = self
                .renderer
                .bind(&mut slot.dmabuf)
                .map_err(|e| anyhow!("failed to bind zero-copy dmabuf: {e:?}"))?;
            let mut frame = self
                .renderer
                .render(&mut fb, out_size, render_transform)
                .map_err(|e| anyhow!("failed to start zero-copy frame: {e:?}"))?;
            frame
                .clear(Color32F::TRANSPARENT, &[full])
                .map_err(|e| anyhow!("{e:?}"))?;
            Frame::render_texture_from_to(
                &mut frame,
                client_tex,
                src,
                full,
                &[full],
                &[],
                Transform::Normal,
                1.0,
            )
            .map_err(|e| anyhow!("failed to draw client dmabuf into zero-copy slot: {e:?}"))?;
            let _ = frame
                .finish()
                .map_err(|e| anyhow!("failed to finish zero-copy frame: {e:?}"))?;
            Ok(())
        })();

        if let Err(err) = blit_ok {
            let engine = Arc::clone(&slot.exported.engine);
            drop(slot);
            engine.poll_device();
            debug!(error = %format!("{err:#}"), "zero-copy dmabuf blit failed; falling back to CPU readback");
            return None;
        }

        let handle = GpuFrameHandle {
            inner: FrameHold::Slot(Arc::new(CheckedOutSlot {
                slot: Some(slot),
                pool,
            })),
            encode_time: None,
            crop_x: 0,
            crop_y: 0,
            width: w,
            height: h,
        };
        let readback = PendingReadback::ZeroCopy(handle);

        match self.queue_fence() {
            Some(QueuedFence::Native(fence)) => Some(Readback::Pending { readback, fence }),
            Some(QueuedFence::Polled(fence)) => Some(Readback::Polled { readback, fence }),
            None => {
                // Ensure GL commands retired if the driver gave no fence at all.
                // SAFETY: takes no pointers, and the context is current here.
                let _ = self.renderer.with_context(|gl| unsafe { gl.Finish() });
                self.finish_readback(readback).ok().map(Readback::Ready)
            }
        }
    }

    /// A free pooled zero-copy slot of `width`x`height`, or a newly allocated one.
    fn checkout_zero_copy_slot(
        &self,
        width: u32,
        height: u32,
        cpu_writable: bool,
    ) -> Option<ZeroCopySlot> {
        let zc = self.zero_copy.as_ref()?;
        let pooled = zc.pool.lock().ok().and_then(|mut guard| {
            let pos = guard.free_slots.iter().rposition(|s| {
                (s.exported.width, s.exported.height, s.cpu_writable)
                    == (width, height, cpu_writable)
            })?;
            Some(guard.free_slots.remove(pos))
        });
        match pooled {
            Some(slot) => Some(slot),
            None => allocate_zero_copy_slot(
                &zc.engine,
                self.node,
                width,
                height,
                zc.fourcc,
                zc.bgra_format,
                zc.rb_swizzle,
                cpu_writable,
            ),
        }
    }

    /// Draw `layers` bottom to top, each scaled into its destination rectangle, onto a
    /// transparent `width`x`height` VRAM frame, so a window's surface tree is composited
    /// without reading any surface back to the CPU. CPU layers (`wl_shm`) are uploaded, once
    /// per buffer. Blocks until the GPU has finished.
    ///
    /// Returns `None` without zero-copy support or if any step fails; the caller then
    /// composites on the CPU instead.
    pub fn composite(
        &mut self,
        width: u32,
        height: u32,
        layers: &[CompositeLayer],
    ) -> Option<GpuFrameHandle> {
        self.draw_layers(width, height, layers, None)
    }

    /// Downscale `frame` to a `width`x`height` VRAM frame with an area-average (box) filter.
    /// Returns `None` if the GPU can't (no zero-copy support, a footprint wider than
    /// [`MAX_BOX_RATIO`], or a failed step).
    pub fn downscale(
        &mut self,
        frame: &GpuFrameHandle,
        width: u32,
        height: u32,
    ) -> Option<GpuFrameHandle> {
        let ratio_x = f64::from(frame.width) / f64::from(width);
        let ratio_y = f64::from(frame.height) / f64::from(height);
        if ratio_x > MAX_BOX_RATIO || ratio_y > MAX_BOX_RATIO {
            return None;
        }
        let program = self.box_program()?;
        let dst = Rectangle::from_size((width as i32, height as i32).into());
        let layer = (
            FramePixels::Gpu(frame.clone()),
            frame.width,
            frame.height,
            dst,
        );
        self.draw_layers(width, height, &[layer], Some(&program))
    }

    /// [`BOX_DOWNSCALE_SHADER`], compiled once.
    fn box_program(&mut self) -> Option<GlesTexProgram> {
        let program = self.box_program.get_or_insert_with(|| {
            let uniforms = [
                UniformName::new("tex_size", UniformType::_2f),
                UniformName::new("ratio", UniformType::_2f),
            ];
            self.renderer
                .compile_custom_texture_shader(BOX_DOWNSCALE_SHADER, &uniforms)
                .map_err(|err| warn!(error = ?err, "failed to compile the box downscale shader"))
        });
        program.as_ref().ok().cloned()
    }

    /// Draw `layers` onto a new `width`x`height` VRAM frame, with `program` (and its
    /// `tex_size`/`ratio` uniforms) instead of the default texture shader if given.
    fn draw_layers(
        &mut self,
        width: u32,
        height: u32,
        layers: &[CompositeLayer],
        program: Option<&GlesTexProgram>,
    ) -> Option<GpuFrameHandle> {
        self.zero_copy.as_ref()?;
        self.uploads.retain(|(bytes, _)| bytes.strong_count() > 0);

        let textures: Result<Vec<_>> = layers
            .iter()
            .map(|(pixels, w, h, dst)| {
                let (texture, src) = match pixels {
                    FramePixels::Gpu(handle) => self.texture(handle)?,
                    FramePixels::Cpu(bytes) => {
                        let size: Size<i32, BufferCoord> = (*w as i32, *h as i32).into();
                        (self.upload(bytes, size)?, Rectangle::from_size(size))
                    }
                };
                Ok((texture, src.to_f64(), *dst))
            })
            .collect();
        match textures {
            Ok(textures) => self.draw_textures(width, height, &textures, program),
            Err(err) => {
                debug!(error = %format!("{err:#}"), "GPU composite failed; compositing on the CPU");
                None
            }
        }
    }

    /// A texture with a frame's pixels, and where in it they are.
    fn texture(
        &mut self,
        handle: &GpuFrameHandle,
    ) -> Result<(GlesTexture, Rectangle<i32, BufferCoord>)> {
        let texture = self
            .renderer
            .import_dmabuf(handle.dmabuf(), None)
            .map_err(|e| anyhow!("failed to import surface frame: {e:?}"))?;
        let src = Rectangle::new(
            (handle.crop_x as i32, handle.crop_y as i32).into(),
            (handle.width as i32, handle.height as i32).into(),
        );
        Ok((texture, src))
    }

    /// What makes frames for [`Self::draw_shared`], if this GPU can draw to such.
    pub(crate) fn frame_allocator(&self) -> Option<FrameAllocator> {
        let zc = self.zero_copy.as_ref()?;
        (zc.fourcc == Fourcc::Argb8888 && !zc.rb_swizzle).then(|| FrameAllocator {
            engine: Arc::clone(&zc.engine),
            node: self.node,
        })
    }

    /// Draw `layers`, bottom to top, to a [`SharedFrame`] of `width`x`height`. Does not wait for
    /// the GPU: what this returns is readable once it is done, and until then the layers in VRAM
    /// must stay as they are. `None` if it is done already.
    pub(crate) fn draw_shared(
        &mut self,
        target: &Dmabuf,
        (width, height): (u32, u32),
        layers: &[CroppedLayer<FramePixels>],
        uploads: &mut Uploads,
    ) -> Result<Option<OwnedFd>> {
        let textures: Result<Vec<_>> = layers
            .iter()
            .map(|layer| {
                let (texture, loc) = match &layer.pixels {
                    FramePixels::Gpu(handle) => {
                        let (texture, whole) = self.texture(handle)?;
                        (texture, whole.loc)
                    }
                    FramePixels::Cpu(bytes) => {
                        let renderer = &mut self.renderer;
                        let texture = uploads.texture(renderer, layer.id, bytes, layer.size)?;
                        (texture, Point::default())
                    }
                };
                let (from, to) = (layer.from, layer.to);
                let loc = loc + Point::from((from.loc.x, from.loc.y));
                let src = Rectangle::new(loc, (from.size.w, from.size.h).into());
                Ok((texture, src.to_f64(), to))
            })
            .collect();
        self.render_textures(&mut target.clone(), width, height, &textures?, None)?;
        if let Some(QueuedFence::Native(fence)) = self.queue_fence() {
            return Ok(Some(fence));
        }
        // SAFETY: takes no pointers, and the context is current here.
        let _ = self.renderer.with_context(|gl| unsafe { gl.Finish() });
        Ok(None)
    }

    /// Take the pixels `src` into VRAM by writing them there with the CPU, which spares the GPU
    /// two copies. Returns `None` if a pooled frame can't be written that way.
    pub fn write_shm(&mut self, src: &ShmSource) -> Option<GpuFrameHandle> {
        let zc = self.zero_copy.as_ref()?;
        if zc.fourcc != Fourcc::Argb8888 || zc.rb_swizzle || !src.is_complete() {
            return None;
        }
        let pool = Arc::clone(&zc.pool);
        let (width, height) = (src.width as u32, src.height as u32);
        let mut slot = self.checkout_zero_copy_slot(width, height, true)?;
        let (offset, stride) = (slot.exported.offset, slot.exported.stride as usize);
        let dmabuf = &slot.dmabuf;
        let mapping = slot
            .mapping
            .get_or_insert_with(|| {
                dmabuf
                    .map_plane(0, DmabufMappingMode::READ | DmabufMappingMode::WRITE)
                    .map_err(|err| debug!(error = ?err, "cannot map pooled frames"))
                    .ok()
            })
            .as_ref();
        // Only planes at the start of their memory are supported.
        let written = mapping
            .filter(|map| offset == 0 && map.length() >= stride * src.height)
            .is_some_and(|map| {
                let sync = |flags| dmabuf.sync_plane(0, flags).is_ok();
                if !sync(DmabufSyncFlags::START | DmabufSyncFlags::WRITE) {
                    return false;
                }
                // SAFETY: the slot was taken out of the pool, so nothing else uses its memory,
                // and the length was checked.
                let out = unsafe {
                    std::slice::from_raw_parts_mut(map.ptr().cast::<u8>(), stride * src.height)
                };
                src.write_to(out, stride);
                sync(DmabufSyncFlags::END | DmabufSyncFlags::WRITE)
            });
        let handle = GpuFrameHandle {
            inner: FrameHold::Slot(Arc::new(CheckedOutSlot {
                slot: Some(slot),
                pool,
            })),
            encode_time: None,
            crop_x: 0,
            crop_y: 0,
            width,
            height,
        };
        written.then_some(handle)
    }

    /// Take a `wl_shm` buffer into VRAM, uploading only `damage` (all of it if empty) to the
    /// texture kept for the surface `data` belongs to. Blocks until the GPU has finished.
    pub fn import_shm(
        &mut self,
        buffer: &WlBuffer,
        data: &SurfaceData,
        damage: &[Rectangle<i32, BufferCoord>],
    ) -> Option<GpuFrameHandle> {
        self.zero_copy.as_ref()?;
        let texture = self
            .renderer
            .import_shm_buffer(buffer, Some(data), damage)
            .map_err(|err| debug!(error = ?err, "failed to upload shm buffer"))
            .ok()?;
        let size = texture.size();
        let layer = (
            texture,
            Rectangle::from_size(size).to_f64(),
            Rectangle::from_size((size.w, size.h).into()),
        );
        self.draw_textures(size.w as u32, size.h as u32, &[layer], None)
    }

    /// Draw each texture's source rectangle into its destination, bottom to top.
    fn draw_textures(
        &mut self,
        width: u32,
        height: u32,
        textures: &[TextureLayer],
        program: Option<&GlesTexProgram>,
    ) -> Option<GpuFrameHandle> {
        let pool = Arc::clone(&self.zero_copy.as_ref()?.pool);
        let mut slot = self.checkout_zero_copy_slot(width, height, false)?;
        let drawn = self.render_textures(&mut slot.dmabuf, width, height, textures, program);
        if let Err(err) = drawn {
            let engine = Arc::clone(&slot.exported.engine);
            drop(slot);
            engine.poll_device();
            debug!(error = %format!("{err:#}"), "GPU composite failed; compositing on the CPU");
            return None;
        }
        // The encoder reads the slot through Vulkan, which doesn't wait for GL work.
        // SAFETY: takes no pointers, and the context is current here.
        let _ = self.renderer.with_context(|gl| unsafe { gl.Finish() });

        Some(GpuFrameHandle {
            inner: FrameHold::Slot(Arc::new(CheckedOutSlot {
                slot: Some(slot),
                pool,
            })),
            encode_time: None,
            crop_x: 0,
            crop_y: 0,
            width,
            height,
        })
    }

    /// Queue the drawing of each texture's source rectangle into its destination in `target`,
    /// bottom to top, on nothing.
    fn render_textures(
        &mut self,
        target: &mut Dmabuf,
        width: u32,
        height: u32,
        textures: &[TextureLayer],
        program: Option<&GlesTexProgram>,
    ) -> Result<()> {
        let zero_copy = self.zero_copy.as_ref().context("no frames in VRAM")?;
        let render_transform = zero_copy.render_transform;
        let out_size: Size<i32, Physical> = (width as i32, height as i32).into();
        let full = Rectangle::from_size(out_size);
        let mut fb = self
            .renderer
            .bind(target)
            .map_err(|e| anyhow!("failed to bind composite target: {e:?}"))?;
        let mut frame = self
            .renderer
            .render(&mut fb, out_size, render_transform)
            .map_err(|e| anyhow!("failed to start composite frame: {e:?}"))?;
        frame
            .clear(Color32F::TRANSPARENT, &[full])
            .map_err(|e| anyhow!("{e:?}"))?;
        for (texture, src, dst) in textures {
            // Damage is relative to `dst`.
            let damage = [Rectangle::from_size(dst.size)];
            let tex_size = texture.size();
            let uniforms = [
                Uniform::new("tex_size", (tex_size.w as f32, tex_size.h as f32)),
                Uniform::new(
                    "ratio",
                    (
                        (src.size.w / f64::from(dst.size.w)) as f32,
                        (src.size.h / f64::from(dst.size.h)) as f32,
                    ),
                ),
            ];
            GlesFrame::render_texture_from_to(
                &mut frame,
                texture,
                *src,
                *dst,
                &damage,
                &[],
                Transform::Normal,
                1.0,
                program,
                if program.is_some() { &uniforms } else { &[] },
            )
            .map_err(|e| anyhow!("failed to draw surface frame: {e:?}"))?;
        }
        let _ = frame
            .finish()
            .map_err(|e| anyhow!("failed to finish composite frame: {e:?}"))?;
        Ok(())
    }

    /// A texture holding CPU `BGRA` bytes, reused while the same buffer stays current.
    fn upload(
        &mut self,
        bytes: &Arc<Vec<u8>>,
        size: Size<i32, BufferCoord>,
    ) -> Result<GlesTexture> {
        let weak = Arc::downgrade(bytes);
        if let Some((_, texture)) = self.uploads.iter().find(|(b, _)| b.ptr_eq(&weak)) {
            return Ok(texture.clone());
        }
        if bytes.len() != (size.w * size.h * 4) as usize {
            bail!("CPU layer has {} bytes for {size:?}", bytes.len());
        }
        let texture = self
            .renderer
            .import_memory(bytes, Fourcc::Argb8888, size, false)
            .map_err(|e| anyhow!("failed to upload surface frame: {e:?}"))?;
        if self.uploads.len() >= MAX_CACHED_UPLOADS {
            self.uploads.remove(0);
        }
        self.uploads.push((weak, texture.clone()));
        Ok(texture)
    }

    /// Returns whether this importer currently holds any cached idle GPU resources
    /// (fallback readback targets, uploaded CPU textures, or pooled zero-copy DMABUF slots).
    pub fn has_idle_caches(&self) -> bool {
        if !self.targets.is_empty() || !self.uploads.is_empty() {
            return true;
        }
        self.zero_copy.as_ref().is_some_and(|zc| {
            !zc.pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .free_slots
                .is_empty()
        })
    }

    /// Release idle pooled zero-copy DMABUF slots, fallback readback targets, dead upload
    /// references, and idle shared GPU scratch buffers older than `max_idle`.
    /// Returns the total number of evicted zero-copy slots and fallback cache entries.
    pub fn trim_idle(&mut self, max_idle: Duration) -> usize {
        let now = Instant::now();
        let targets_before = self.targets.len();
        self.targets
            .retain(|_, (_, last_used)| now.saturating_duration_since(*last_used) < max_idle);
        let uploads_before = self.uploads.len();
        self.uploads.retain(|(weak, _)| weak.strong_count() > 0);
        let fallback_evicted =
            (targets_before - self.targets.len()) + (uploads_before - self.uploads.len());
        let Some(zc) = self.zero_copy.as_ref() else {
            return fallback_evicted;
        };
        let evicted = zc
            .pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_expired(now, max_idle);
        let evicted_count = evicted.len();
        drop(evicted);
        if evicted_count > 0 {
            zc.engine.poll_device();
            // Its own cache would keep their memory until the next frame.
            let _ = self.renderer.cleanup_texture_cache();
        }
        zc.engine.trim_idle_scratch(max_idle);
        evicted_count + fallback_evicted
    }

    /// Complete a queued zero-copy VRAM blit or map a fallback CPU copy once its fence signals.
    pub fn finish_readback(&mut self, readback: PendingReadback) -> Result<ImportedFrame> {
        match readback {
            PendingReadback::ZeroCopy(handle) => {
                Ok((handle.width, handle.height, FramePixels::Gpu(handle)))
            }
            PendingReadback::Cpu { mapping, swizzle } => {
                let (w, h) = (mapping.width(), mapping.height());
                let mut bgra = self
                    .renderer
                    .map_texture(&mapping)
                    .map_err(|e| anyhow!("failed to map readback: {e:?}"))?
                    .to_vec();
                if swizzle {
                    for px in bgra.as_chunks_mut::<4>().0 {
                        px.swap(0, 2);
                    }
                }
                let expected = w as usize * h as usize * 4;
                if bgra.len() != expected {
                    bail!(
                        "readback returned {} bytes, expected {expected}",
                        bgra.len()
                    );
                }
                Ok((w, h, FramePixels::Cpu(Arc::new(bgra))))
            }
        }
    }

    /// Insert and flush a fence after the queued commands, exported as a sync file if the driver
    /// supports native fences.
    fn queue_fence(&mut self) -> Option<QueuedFence> {
        let display = self.renderer.egl_context().display().clone();
        let fence = self
            .renderer
            .with_context(|gl| {
                let fence = EGLFence::create(&display);
                // SAFETY: the context is current; flushing submits the fence for export.
                unsafe { gl.Flush() };
                fence
            })
            .ok()?
            .ok()?;
        if fence.is_native() {
            if let Ok(fd) = fence.export() {
                return Some(QueuedFence::Native(fd));
            }
        }
        Some(QueuedFence::Polled(fence))
    }
}

fn import_app_buffer(
    engine: &Arc<SmartTileGpuEngine>,
    node: DrmNode,
    dmabuf: &Dmabuf,
) -> Result<ImportedImage> {
    let format = dmabuf.format();
    let planes = dmabuf.handles().zip(dmabuf.offsets()).zip(dmabuf.strides());
    let planes = planes.map(|((fd, offset), stride)| {
        Ok(DmabufPlane {
            fd: fd.try_clone_to_owned()?,
            offset,
            stride,
        })
    });
    let image = DmabufImage {
        gpu: node.dev_id(),
        width: dmabuf.size().w.try_into()?,
        height: dmabuf.size().h.try_into()?,
        format: format.code as u32,
        modifier: format.modifier.into(),
        planes: planes.collect::<Result<_>>()?,
    };
    ImportedImage::new(engine, image)
}

fn allocate_zero_copy_slot(
    engine: &Arc<SmartTileGpuEngine>,
    node: DrmNode,
    width: u32,
    height: u32,
    fourcc: Fourcc,
    bgra_format: bool,
    rb_swizzle: bool,
    cpu_writable: bool,
) -> Option<ZeroCopySlot> {
    let (exported, fd) = ExportedDmabufTexture::try_allocate(
        Arc::clone(engine),
        width,
        height,
        bgra_format,
        cpu_writable,
    )?;
    let mut builder = Dmabuf::builder(
        (width as i32, height as i32),
        fourcc,
        Modifier::Linear,
        DmabufFlags::empty(),
    );
    if !builder.add_plane(fd, exported.offset, exported.stride) {
        return None;
    }
    builder.set_node(node);
    let dmabuf = builder.build()?;
    Some(ZeroCopySlot {
        exported,
        dmabuf,
        rb_swizzle,
        last_used: Instant::now(),
        cpu_writable,
        mapping: None,
    })
}

/// Verify end-to-end Vulkan DMABUF export -> GLES `Bind<Dmabuf>` render -> Vulkan `wgpu` compute
/// readback (including Y-orientation, channel order, and pooled second-frame cache invalidation).
fn probe_zero_copy(renderer: &mut GlesRenderer, node: DrmNode) -> Option<ZeroCopyConfig> {
    let dev_id = node.dev_id();
    let engine = engine_for_drm_dev(dev_id)?;
    if !engine.supports_dmabuf() {
        debug!("Vulkan adapter does not advertise DMA-BUF external memory; using CPU readback");
        return None;
    }

    let render_formats = renderer
        .egl_context()
        .display()
        .dmabuf_render_formats()
        .clone();
    let candidates = [(Fourcc::Argb8888, true), (Fourcc::Abgr8888, false)];

    for (fourcc, bgra_format) in candidates {
        let fmt = Format {
            code: fourcc,
            modifier: Modifier::Linear,
        };
        if !render_formats.contains(&fmt) {
            continue;
        }
        let Some(mut slot) =
            allocate_zero_copy_slot(&engine, node, 16, 16, fourcc, bgra_format, false, false)
        else {
            continue;
        };

        for render_transform in [Transform::Normal, Transform::Flipped180] {
            let draw_res = (|| -> Result<()> {
                let mut fb = renderer
                    .bind(&mut slot.dmabuf)
                    .map_err(|e| anyhow!("{e:?}"))?;
                let out_size: Size<i32, Physical> = (16, 16).into();
                let top_half = Rectangle::new((0, 0).into(), (16, 8).into());
                let bot_half = Rectangle::new((0, 8).into(), (16, 8).into());
                let mut frame = renderer
                    .render(&mut fb, out_size, render_transform)
                    .map_err(|e| anyhow!("{e:?}"))?;
                // Top half pure red (BGRA = [0, 0, 255, 255]), bottom half pure blue (BGRA = [255, 0, 0, 255])
                frame
                    .clear(Color32F::new(1.0, 0.0, 0.0, 1.0), &[top_half])
                    .map_err(|e| anyhow!("{e:?}"))?;
                frame
                    .clear(Color32F::new(0.0, 0.0, 1.0, 1.0), &[bot_half])
                    .map_err(|e| anyhow!("{e:?}"))?;
                let _ = frame.finish().map_err(|e| anyhow!("{e:?}"))?;
                Ok(())
            })();
            if draw_res.is_err() {
                continue;
            }
            // SAFETY: takes no pointers, and the context is current here.
            let _ = renderer.with_context(|gl| unsafe { gl.Finish() });

            let mut matched_swizzle = None;
            for rb_swizzle in [false, true] {
                let tf = GpuTextureFrame {
                    engine: Arc::clone(&engine),
                    texture: slot.exported.texture.clone(),
                    view: slot.exported.view.clone(),
                    crop_x: 0,
                    crop_y: 0,
                    width: 16,
                    height: 16,
                    rb_swizzle,
                    memory: FrameMemory::Shared,
                    hold: None,
                };
                let Some(bytes) = tf.read_to_cpu_bgra() else {
                    continue;
                };
                if bytes.len() == 16 * 16 * 4
                    && bytes[0..4] == [0, 0, 255, 255]
                    && bytes[(12 * 16) * 4..(12 * 16) * 4 + 4] == [255, 0, 0, 255]
                {
                    matched_swizzle = Some(rb_swizzle);
                    break;
                }
            }
            let Some(rb_swizzle) = matched_swizzle else {
                continue;
            };

            // Verify second-frame overwrite on the same pooled slot invalidates Vulkan caches cleanly.
            let second_ok = (|| -> Result<bool> {
                let mut fb = renderer
                    .bind(&mut slot.dmabuf)
                    .map_err(|e| anyhow!("{e:?}"))?;
                let out_size: Size<i32, Physical> = (16, 16).into();
                let full = Rectangle::from_size(out_size);
                let mut frame = renderer
                    .render(&mut fb, out_size, render_transform)
                    .map_err(|e| anyhow!("{e:?}"))?;
                frame
                    .clear(Color32F::new(0.0, 1.0, 0.0, 1.0), &[full])
                    .map_err(|e| anyhow!("{e:?}"))?;
                let _ = frame.finish().map_err(|e| anyhow!("{e:?}"))?;
                Ok(true)
            })()
            .unwrap_or(false);
            if !second_ok {
                continue;
            }
            // SAFETY: takes no pointers, and the context is current here.
            let _ = renderer.with_context(|gl| unsafe { gl.Finish() });

            let tf2 = GpuTextureFrame {
                engine: Arc::clone(&engine),
                texture: slot.exported.texture.clone(),
                view: slot.exported.view.clone(),
                crop_x: 0,
                crop_y: 0,
                width: 16,
                height: 16,
                rb_swizzle,
                memory: FrameMemory::Shared,
                hold: None,
            };
            if let Some(bytes2) = tf2.read_to_cpu_bgra() {
                if bytes2.len() == 16 * 16 * 4 && bytes2[0..4] == [0, 255, 0, 255] {
                    info!(
                        adapter = %engine.adapter_name,
                        ?fourcc,
                        rb_swizzle,
                        ?render_transform,
                        "verified zero-copy DMABUF -> Vulkan SmartTile encoder pipeline"
                    );
                    return Some(ZeroCopyConfig {
                        engine,
                        fourcc,
                        bgra_format,
                        rb_swizzle,
                        render_transform,
                        pool: Arc::new(Mutex::new(ZeroCopyPoolInner::default())),
                        imported: HashMap::new(),
                    });
                }
            }
        }
    }

    debug!("zero-copy DMABUF -> Vulkan probe did not find a compatible linear render format; using CPU readback");
    None
}

/// Render a known color into a 1x1 texture and read it back, checking the bytes, as `GL_BGRA`
/// (`bgra`) or `GL_RGBA`.
fn probe_readback(renderer: &mut GlesRenderer, bgra: bool) -> Result<()> {
    let size: Size<i32, BufferCoord> = (1, 1).into();
    let mut texture: GlesTexture = renderer
        .create_buffer(Fourcc::Abgr8888, size)
        .map_err(|e| anyhow!("failed to allocate probe texture: {e:?}"))?;
    let mut fb = renderer
        .bind(&mut texture)
        .map_err(|e| anyhow!("failed to bind probe texture: {e:?}"))?;
    let out_size: Size<i32, Physical> = (1, 1).into();
    {
        let mut frame = renderer
            .render(&mut fb, out_size, Transform::Normal)
            .map_err(|e| anyhow!("failed to render probe frame: {e:?}"))?;
        frame
            .clear(
                Color32F::new(1.0, 0.0, 0.0, 1.0),
                &[Rectangle::from_size(out_size)],
            )
            .map_err(|e| anyhow!("failed to clear probe frame: {e:?}"))?;
        let _ = frame
            .finish()
            .map_err(|e| anyhow!("failed to finish probe frame: {e:?}"))?;
    }
    let format = if bgra {
        Fourcc::Argb8888
    } else {
        Fourcc::Abgr8888
    };
    let mapping = renderer
        .copy_framebuffer(&fb, Rectangle::from_size(size), format)
        .map_err(|e| anyhow!("failed to copy probe frame: {e:?}"))?;
    let bytes = renderer
        .map_texture(&mapping)
        .map_err(|e| anyhow!("failed to map probe frame: {e:?}"))?;
    let expected: [u8; 4] = if bgra {
        [0, 0, 255, 255]
    } else {
        [255, 0, 0, 255]
    };
    if bytes != expected {
        bail!("probe frame read back as {bytes:?}, expected {expected:?}");
    }
    Ok(())
}

/// Resolve a user-supplied DRM node path to its render node.
fn render_node_for(path: &std::path::Path) -> Result<DrmNode> {
    let node = DrmNode::from_path(path)
        .with_context(|| format!("{} is not a DRM device node", path.display()))?;
    if node.ty() == NodeType::Render {
        return Ok(node);
    }
    node.node_with_type(NodeType::Render)
        .ok_or_else(|| anyhow!("{} has no render node", path.display()))?
        .with_context(|| format!("failed to find the render node for {}", path.display()))
}

fn node_path(node: &DrmNode) -> String {
    node.dev_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| format!("DRM device {}:{}", node.major(), node.minor()))
}

/// Whether the system EGL library can be loaded.
fn libegl_available() -> bool {
    // SAFETY: dlopen with a valid C string; the handle is intentionally kept open since smithay
    // loads the same library right after.
    let handle =
        unsafe { libc::dlopen(c"libEGL.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    !handle.is_null()
}

/// Open the render node for importing explicit-sync timelines, if syncobj eventfds work.
fn open_syncobj_device(node: &DrmNode) -> Option<DrmDeviceFd> {
    let path = node.dev_path()?;
    let file = OpenOptions::new().read(true).write(true).open(&path).ok()?;
    let device = DrmDeviceFd::new(DeviceFd::from(OwnedFd::from(file)));
    supports_syncobj_eventfd(&device).then_some(device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbm::Gbm;
    use crate::media::WindowVideoEncoder;
    use shakkei_codec::smart_tile::SmartTileDecoder;
    use shakkei_proto::VideoCodec;
    use smithay::backend::renderer::sync::Fence as _;
    use std::os::fd::AsRawFd;
    use std::time::Instant;

    #[test]
    fn frames_that_differ_in_the_damage_are_told_apart() {
        let size = (20, 10);
        let cpu = |changed: Option<(usize, usize)>| {
            let mut bytes = vec![7u8; 20 * 10 * 4];
            if let Some((x, y)) = changed {
                bytes[(y * 20 + x) * 4 + 3] = 8;
            }
            FramePixels::Cpu(Arc::new(bytes))
        };
        let damage = |x, y, w, h| {
            let rect = Rectangle::new((x, y).into(), (w, h).into());
            FrameDamage::Rects(vec![rect])
        };
        let (old, new) = (cpu(None), cpu(Some((19, 9))));
        assert!(new.differs_in(&old, size, &damage(15, 5, 50, 50)));
        // All of these leave the question to `==`.
        assert!(!new.differs_in(&old, size, &damage(0, 0, 19, 10)));
        assert!(!new.differs_in(&old, size, &FrameDamage::Full));
        assert!(!new.differs_in(&old, size, &FrameDamage::empty()));
        assert!(!new.differs_in(&old, (20, 11), &damage(0, 0, 20, 11)));
        assert!(!cpu(None).differs_in(&old, size, &damage(0, 0, 20, 10)));
    }

    fn wait_readback_ready(gpu: &mut GpuImporter, rb: Readback) -> Result<ImportedFrame> {
        match rb {
            Readback::Ready(f) => Ok(f),
            Readback::Pending { readback, fence } => {
                let mut pfd = libc::pollfd {
                    fd: fence.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: `pfd` is the one entry the call is told of.
                let _ = unsafe { libc::poll(&mut pfd, 1, 2000) };
                gpu.finish_readback(readback)
            }
            Readback::Polled { readback, fence } => {
                let start = Instant::now();
                while !fence.is_signaled() && start.elapsed().as_millis() < 2000 {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
                gpu.finish_readback(readback)
            }
        }
    }

    /// Frames written straight into VRAM arrive exactly, also when pooled frames are reused, and
    /// a frame still held never changes.
    #[test]
    fn shm_frames_are_written_to_vram_exactly() {
        let Ok(Some(mut gpu)) = GpuImporter::new(&GpuMode::Auto) else {
            eprintln!("Skipping shm write test: no hardware EGL GPU available");
            return;
        };
        let (w, h, offset) = (1000usize, 300usize, 24usize);
        let stride = w * 4 + 40;
        let mut held: Vec<(GpuFrameHandle, Vec<u8>)> = Vec::new();
        for step in 0..24usize {
            let opaque = step % 2 == 0;
            let mapping: Vec<u8> = (0..offset + stride * h)
                .map(|i| (i * 31 + i / 977 + step * 57) as u8)
                .collect();
            let src = ShmSource {
                bytes: &mapping,
                offset,
                stride,
                width: w,
                height: h,
                opaque,
            };
            let Some(handle) = gpu.write_shm(&src) else {
                eprintln!("Skipping shm write test: pooled frames are not CPU-writable");
                return;
            };
            let mut want = Vec::new();
            for row in mapping[offset..].chunks(stride).take(h) {
                want.extend_from_slice(&row[..w * 4]);
            }
            if opaque {
                want.iter_mut().skip(3).step_by(4).for_each(|a| *a = 0xFF);
            }
            held.push((handle, want));
            for (handle, want) in &held {
                assert!(&handle.read_to_cpu_bgra().unwrap() == want, "step {step}");
            }
            if held.len() > 3 {
                held.remove(0);
            }
        }
        let short = ShmSource {
            bytes: &[0; 64],
            offset: 0,
            stride: 40,
            width: 10,
            height: 10,
            opaque: false,
        };
        assert!(gpu.write_shm(&short).is_none());
    }

    #[test]
    fn composite_draws_scaled_layers_in_vram() {
        let Ok(Some(mut gpu)) = GpuImporter::new(&GpuMode::Auto) else {
            eprintln!("Skipping GPU composite test: no hardware EGL GPU available");
            return;
        };
        let Some(zc) = gpu.zero_copy.as_ref() else {
            eprintln!("Skipping GPU composite test: adapter does not support DMABUF sharing");
            return;
        };
        let (engine, fourcc, bgra) = (Arc::clone(&zc.engine), zc.fourcc, zc.bgra_format);
        let node = gpu.node();

        // A client surface filled with `fill`, with `corner` in its top-left quadrant.
        let mut client_frame = |w: u32, h: u32, fill: Color32F, corner: Color32F| {
            let mut slot = allocate_zero_copy_slot(&engine, node, w, h, fourcc, bgra, false, false)
                .expect("allocate client dmabuf");
            {
                let mut fb = gpu.renderer.bind(&mut slot.dmabuf).unwrap();
                let size: Size<i32, Physical> = (w as i32, h as i32).into();
                let mut frame = gpu
                    .renderer
                    .render(&mut fb, size, Transform::Normal)
                    .unwrap();
                frame.clear(fill, &[Rectangle::from_size(size)]).unwrap();
                let quadrant = Rectangle::from_size((w as i32 / 2, h as i32 / 2).into());
                frame.clear(corner, &[quadrant]).unwrap();
                let _ = frame.finish().unwrap();
                // SAFETY: takes no pointers, and the context is current here.
                let _ = gpu.renderer.with_context(|gl| unsafe { gl.Finish() });
            }
            let rb = gpu.start_readback(&slot.dmabuf, None).unwrap();
            match wait_readback_ready(&mut gpu, rb).unwrap().2 {
                FramePixels::Gpu(handle) => (slot, handle),
                FramePixels::Cpu(_) => panic!("expected a zero-copy frame"),
            }
        };
        let red = Color32F::new(1.0, 0.0, 0.0, 1.0);
        let blue = Color32F::new(0.0, 0.0, 1.0, 1.0);
        let green = Color32F::new(0.0, 1.0, 0.0, 1.0);
        let white = Color32F::new(1.0, 1.0, 1.0, 1.0);
        let (_root_slot, root) = client_frame(64, 48, blue, red);
        let (_sub_slot, sub) = client_frame(8, 8, green, white);

        let rect = |x, y, w, h| Rectangle::new((x, y).into(), (w, h).into());
        // The subsurface also as a CPU (`wl_shm`) frame.
        let sub_cpu = FramePixels::Cpu(Arc::new(sub.read_to_cpu_bgra().unwrap()));
        let layers = [
            (FramePixels::Gpu(root), 64, 48, rect(0, 0, 64, 48)),
            // Upscaled 2x.
            (FramePixels::Gpu(sub), 8, 8, rect(24, 16, 16, 16)),
            // Hanging off the bottom-right corner.
            (sub_cpu, 8, 8, rect(52, 36, 16, 16)),
        ];
        let out = gpu.composite(64, 48, &layers).expect("GPU composite");
        let px = out.read_to_cpu_bgra().expect("read composite");
        let at = |x: usize, y: usize| <[u8; 4]>::try_from(&px[(y * 64 + x) * 4..][..4]).unwrap();
        const RED: [u8; 4] = [0, 0, 255, 255];
        const BLUE: [u8; 4] = [255, 0, 0, 255];
        const GREEN: [u8; 4] = [0, 255, 0, 255];
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        assert_eq!(at(4, 4), RED, "root top-left quadrant");
        assert_eq!(at(60, 4), BLUE, "root outside its quadrant");
        assert_eq!(at(4, 44), BLUE, "root outside its quadrant");
        assert_eq!(at(26, 18), WHITE, "subsurface top-left quadrant, scaled");
        assert_eq!(at(37, 29), GREEN, "subsurface, scaled");
        assert_eq!(at(22, 30), BLUE, "left of the subsurface");
        assert_eq!(at(53, 37), WHITE, "clipped subsurface top-left quadrant");
        assert_eq!(at(63, 47), GREEN, "clipped subsurface");
    }

    /// A frame for other programs shows the parts of the layers it is told to, and the latest
    /// pixels of each although only what changed of them is uploaded.
    #[test]
    fn shared_frames_show_the_latest_pixels() {
        let Ok(Some(mut gpu)) = GpuImporter::new(&GpuMode::Auto) else {
            eprintln!("Skipping shared frame test: no hardware EGL GPU available");
            return;
        };
        let Some(target) = gpu.frame_allocator().and_then(|a| a.allocate(64, 48)) else {
            eprintln!("Skipping shared frame test: adapter does not support DMABUF sharing");
            return;
        };
        let rect = |x, y, w, h| Rectangle::new((x, y).into(), (w, h).into());
        let layer = |id, side: u32, colour: [u8; 4], from, to| CroppedLayer {
            id,
            pixels: FramePixels::Cpu(Arc::new(colour.repeat((side * side) as usize))),
            size: (side, side),
            from,
            to,
        };
        const RED: [u8; 4] = [0, 0, 255, 255];
        const BLUE: [u8; 4] = [255, 0, 0, 255];
        const GREEN: [u8; 4] = [0, 255, 0, 255];
        let mut uploads = Uploads::default();
        let mut draw = |layers: &[CroppedLayer<FramePixels>], uploads: &mut Uploads| {
            let done = gpu.draw_shared(target.dmabuf(), (64, 48), layers, uploads);
            if let Some(done) = done.unwrap() {
                let mut fds = [rustix::event::PollFd::new(
                    &done,
                    rustix::event::PollFlags::IN,
                )];
                rustix::event::poll(&mut fds, None).unwrap();
            }
            let frame = GpuTextureFrame {
                engine: Arc::clone(&target.0.exported.engine),
                texture: target.0.exported.texture.clone(),
                view: target.0.exported.view.clone(),
                crop_x: 0,
                crop_y: 0,
                width: 64,
                height: 48,
                rb_swizzle: false,
                memory: FrameMemory::Shared,
                hold: None,
            };
            let pixels = frame.read_to_cpu_bgra().unwrap();
            move |x: usize, y: usize| <[u8; 4]>::try_from(&pixels[(y * 64 + x) * 4..][..4]).unwrap()
        };

        let menu = layer(2, 16, GREEN, rect(4, 4, 8, 8), rect(40, 20, 8, 8));
        let mut window = layer(1, 48, BLUE, rect(8, 8, 32, 32), rect(0, 0, 32, 32));
        let at = draw(&[window.clone(), menu.clone()], &mut uploads);
        assert_eq!((at(0, 0), at(31, 31)), (BLUE, BLUE));
        assert_eq!((at(32, 0), at(0, 32), at(39, 20)), ([0; 4], [0; 4], [0; 4]));
        assert_eq!((at(40, 20), at(47, 27), at(48, 27)), (GREEN, GREEN, [0; 4]));

        // Two frames later, only a part of it differs. One of the two was never drawn.
        let FramePixels::Cpu(bytes) = &mut window.pixels else {
            unreachable!();
        };
        let bytes = Arc::make_mut(bytes);
        for (x, y) in [(10, 10), (30, 20)] {
            bytes[(y * 48 + x) * 4..][..4].copy_from_slice(&RED);
            let changed = rect(x as i32, y as i32, 1, 1);
            uploads.outdate(1, &FrameDamage::Rects(vec![changed]));
        }
        let at = draw(&[window.clone()], &mut uploads);
        assert_eq!((at(2, 2), at(22, 12)), (RED, RED));
        assert_eq!((at(3, 2), at(22, 13), at(40, 20)), (BLUE, BLUE, [0; 4]));

        // Another size is another frame altogether.
        let window = layer(1, 32, GREEN, rect(0, 0, 32, 32), rect(0, 0, 32, 32));
        let at = draw(&[window], &mut uploads);
        assert_eq!((at(2, 2), at(31, 31)), (GREEN, GREEN));
    }

    #[test]
    fn downscale_box_filters_in_vram_like_the_cpu() {
        let Ok(Some(mut gpu)) = GpuImporter::new(&GpuMode::Auto) else {
            eprintln!("Skipping GPU downscale test: no hardware EGL GPU available");
            return;
        };
        if gpu.zero_copy.is_none() {
            eprintln!("Skipping GPU downscale test: adapter does not support DMABUF sharing");
            return;
        }
        // A 1px checkerboard (which nearest or bilinear sampling would alias) over a
        // premultiplied alpha gradient.
        let (sw, sh, dw, dh) = (40u32, 30u32, 24u32, 18u32);
        let src: Vec<u8> = (0..sh)
            .flat_map(|y| {
                (0..sw).flat_map(move |x| {
                    let a = (255 * x / (sw - 1)) as u8;
                    let c = if (x + y) % 2 == 0 { a } else { a / 4 };
                    [c, c / 2, c, a]
                })
            })
            .collect();
        let full = Rectangle::from_size((sw as i32, sh as i32).into());
        let layer = (FramePixels::Cpu(Arc::new(src.clone())), sw, sh, full);
        let uploaded = gpu.composite(sw, sh, &[layer]).expect("upload to VRAM");
        let scaled = gpu.downscale(&uploaded, dw, dh).expect("GPU downscale");
        assert_eq!((scaled.width, scaled.height), (dw, dh));
        let got = scaled.read_to_cpu_bgra().expect("read downscaled frame");

        let mut want = vec![0u8; (dw * dh * 4) as usize];
        shakkei_codec::downscale::BoxDownscaler::default().downscale(
            &src,
            (sw, sh),
            &mut want,
            (dw, dh),
        );
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| g.abs_diff(*w))
            .max()
            .unwrap();
        assert!(
            worst <= 2,
            "GPU and CPU box filters differ by up to {worst}"
        );
    }

    #[test]
    fn zero_copy_dmabuf_to_vram_encoder_roundtrip_and_1080p_bench() {
        let Ok(Some(mut gpu)) = GpuImporter::new(&GpuMode::Auto) else {
            eprintln!("Skipping hardware DMABUF zero-copy test: no hardware EGL GPU available");
            return;
        };
        let Some(zc_engine) = gpu.zero_copy.as_ref().map(|z| Arc::clone(&z.engine)) else {
            eprintln!(
                "Skipping zero-copy DMABUF test: adapter does not support linear DMABUF sharing"
            );
            return;
        };
        let zc_fourcc = gpu.zero_copy.as_ref().unwrap().fourcc;
        let zc_bgra = gpu.zero_copy.as_ref().unwrap().bgra_format;

        let (w, h) = (1920u32, 1080u32);
        // Simulate a GPU-accelerated Wayland client rendering 1080p frames into its own Dmabuf!
        let mut client_slot = allocate_zero_copy_slot(
            &zc_engine,
            gpu.node(),
            w,
            h,
            zc_fourcc,
            zc_bgra,
            false,
            false,
        )
        .expect("allocate client dmabuf");

        let render_client_scene = |renderer: &mut GlesRenderer, dmabuf: &mut Dmabuf, step: u32| {
            let mut fb = renderer.bind(dmabuf).expect("bind client dmabuf");
            let out_size: Size<i32, Physical> = (w as i32, h as i32).into();
            let full = Rectangle::from_size(out_size);
            let mut frame = renderer
                .render(&mut fb, out_size, Transform::Normal)
                .expect("render client dmabuf");
            frame
                .clear(Color32F::new(0.12, 0.14, 0.18, 1.0), &[full])
                .unwrap();
            // Draw moving colorful rectangles simulating animated GPU window content
            for i in 0..16u32 {
                let rx = (((i * 137 + step * 7) % (w - 240)) as i32).max(0);
                let ry = (((i * 97 + step * 5) % (h - 160)) as i32).max(0);
                let rect = Rectangle::new((rx, ry).into(), (220, 140).into());
                let r = ((i * 53 + step * 3) % 255) as f32 / 255.0;
                let g = ((i * 89 + step * 7) % 255) as f32 / 255.0;
                let b = ((i * 173 + step * 11) % 255) as f32 / 255.0;
                frame.clear(Color32F::new(r, g, b, 1.0), &[rect]).unwrap();
            }
            let _ = frame.finish().unwrap();
            // SAFETY: takes no pointers, and the context is current here.
            let _ = renderer.with_context(|gl| unsafe { gl.Finish() });
        };

        let mut win_enc = WindowVideoEncoder::new(VideoCodec::SmartTile);
        // Pictures would come later than the packet they are for; this is about the tiles.
        if let WindowVideoEncoder::SmartTile(enc) = &mut win_enc {
            enc.set_h264(false);
        }
        let mut dec = SmartTileDecoder::new();

        // Frame 0: Keyframe
        render_client_scene(&mut gpu.renderer, &mut client_slot.dmabuf, 0);
        let rb0 = gpu.start_readback(&client_slot.dmabuf, None).unwrap();
        let (fw, fh, px0) = wait_readback_ready(&mut gpu, rb0).unwrap();
        assert_eq!((fw, fh), (w, h));
        assert!(
            matches!(px0, FramePixels::Gpu(_)),
            "Expected zero-copy FramePixels::Gpu from GpuImporter"
        );
        let expected_f0 = px0.to_cpu_bgra();
        let enc0 = win_enc
            .encode_frame(w, h, 1_000_000, &px0, &FrameDamage::Full, 75)
            .unwrap();
        assert!(enc0.is_keyframe);
        let dec0 = dec.decode(w, h, &enc0.data).unwrap();
        assert_eq!(
            dec0,
            expected_f0.as_slice(),
            "Zero-copy DMABUF keyframe mismatch"
        );
        drop(px0);

        // Benchmark 8 frames of 1080p full-window GPU DMABUF motion (zero CPU pixel copies!)
        let mut total_import_us = 0u128;
        let mut total_encode_us = 0u128;
        let mut last_expected = expected_f0;
        let mut latest_dec = dec0;
        let iters = 8u32;
        for step in 1..=iters {
            render_client_scene(&mut gpu.renderer, &mut client_slot.dmabuf, step);

            let t_imp = Instant::now();
            let rb = gpu.start_readback(&client_slot.dmabuf, None).unwrap();
            let (_, _, px) = wait_readback_ready(&mut gpu, rb).unwrap();
            total_import_us += t_imp.elapsed().as_micros();

            assert!(matches!(px, FramePixels::Gpu(_)));
            let t_enc = Instant::now();
            let encoded = win_enc
                .encode_frame(
                    w,
                    h,
                    (step as u64 + 1) * 16_666_667,
                    &px,
                    &FrameDamage::Full,
                    75,
                )
                .unwrap();
            total_encode_us += t_enc.elapsed().as_micros();

            latest_dec = dec.decode(w, h, &encoded.data).unwrap();
            if step == iters {
                last_expected = px.to_cpu_bgra();
            }
        }

        // Idle lossless refresh after motion -> converges 100% bit-identically in VRAM!
        while let Some(ref_frame) = win_enc.encode_lossless_refresh(w, h, 400_000_000) {
            latest_dec = dec.decode(w, h, &ref_frame.data).unwrap();
        }
        assert!(
            latest_dec.as_slice() == last_expected.as_slice(),
            "End-to-end DMABUF -> VRAM SmartTile -> Decoder lossless convergence after motion mismatch"
        );

        // Benchmark small UI updates (8x 1-tile cursor blinks on settled 1080p GPU terminal/browser window)
        let mut ui_imp_us = 0u128;
        let mut ui_enc_us = 0u128;
        let mut ui_bytes = 0usize;
        let mut px_ui_last = None;
        for b in 0..iters {
            {
                let mut fb = gpu.renderer.bind(&mut client_slot.dmabuf).unwrap();
                let out_size: Size<i32, Physical> = (w as i32, h as i32).into();
                let cursor_rect = Rectangle::new((24, 24).into(), (12, 24).into());
                let mut frame = gpu
                    .renderer
                    .render(&mut fb, out_size, Transform::Normal)
                    .unwrap();
                let c = if b % 2 == 0 {
                    Color32F::new(1.0, 1.0, 1.0, 1.0)
                } else {
                    Color32F::new(0.12, 0.14, 0.18, 1.0)
                };
                frame.clear(c, &[cursor_rect]).unwrap();
                let _ = frame.finish().unwrap();
                // SAFETY: takes no pointers, and the context is current here.
                let _ = gpu.renderer.with_context(|gl| unsafe { gl.Finish() });
            }
            let t_ui0 = Instant::now();
            let rb_ui = gpu.start_readback(&client_slot.dmabuf, None).unwrap();
            let (_, _, px_ui) = wait_readback_ready(&mut gpu, rb_ui).unwrap();
            ui_imp_us += t_ui0.elapsed().as_micros();
            let t_ui_enc0 = Instant::now();
            let enc_ui = win_enc
                .encode_frame(
                    w,
                    h,
                    500_000_000 + (b as u64) * 300_000_000,
                    &px_ui,
                    &FrameDamage::Full,
                    75,
                )
                .unwrap();
            ui_enc_us += t_ui_enc0.elapsed().as_micros();
            assert_eq!(enc_ui.dirty_tiles, 1);
            ui_bytes = enc_ui.data.len();
            latest_dec = dec.decode(w, h, &enc_ui.data).unwrap();
            px_ui_last = Some(px_ui);
        }
        last_expected = px_ui_last.unwrap().to_cpu_bgra();
        // Rapid <220ms blinks enter lossy mode; idle refresh refines that 1 tile back to lossless!
        while let Some(ref_frame) = win_enc.encode_lossless_refresh(w, h, 900_000_000) {
            latest_dec = dec.decode(w, h, &ref_frame.data).unwrap();
        }
        assert!(
            latest_dec.as_slice() == last_expected.as_slice(),
            "End-to-end DMABUF -> VRAM SmartTile 1-tile UI update lossless convergence mismatch"
        );

        eprintln!(
            "\n[Zero-Copy 1080p DMABUF -> VRAM SmartTile Benchmark ({})]\n  Motion (1080p): import/blit = {:.2} ms, VRAM encode = {:.2} ms, total = {:.2} ms\n  Cursor/UI (1 tile): import/blit = {:.2} ms, VRAM encode = {:.2} ms, total = {:.2} ms ({} B)",
            zc_engine.adapter_name,
            (total_import_us as f64 / iters as f64) / 1000.0,
            (total_encode_us as f64 / iters as f64) / 1000.0,
            ((total_import_us + total_encode_us) as f64 / iters as f64) / 1000.0,
            (ui_imp_us as f64 / iters as f64) / 1000.0,
            (ui_enc_us as f64 / iters as f64) / 1000.0,
            ((ui_imp_us + ui_enc_us) as f64 / iters as f64) / 1000.0,
            ui_bytes,
        );
    }

    /// Something new in every `step`, with gradients, so that no two colours can be mixed up.
    fn draw_like_an_app(gpu: &mut GpuImporter, dmabuf: &mut Dmabuf, step: i32) {
        let size: Size<i32, Physical> = (dmabuf.size().w, dmabuf.size().h).into();
        let mut fb = gpu.renderer.bind(dmabuf).unwrap();
        let mut frame = gpu
            .renderer
            .render(&mut fb, size, Transform::Normal)
            .unwrap();
        let full = Rectangle::from_size(size);
        frame
            .clear(Color32F::new(0.1, 0.3, 0.6, 1.0), &[full])
            .unwrap();
        for i in 0..60 {
            let alpha = if i % 3 == 0 { 0.6 } else { 1.0 };
            let level = |k: i32| ((i * k + step * 31) % 256) as f32 / 255.0 * alpha;
            let color = Color32F::new(level(37), level(91), level(151), alpha);
            let at = ((i * 53 + step * 7) % size.w, (i * 29 + step * 3) % size.h);
            let rect = Rectangle::new(at.into(), (70 + i, 40).into());
            frame.clear(color, &[rect]).unwrap();
        }
        let _ = frame.finish().unwrap();
        drop(fb);
        // SAFETY: takes no pointers, and the context is current here.
        let _ = gpu.renderer.with_context(|gl| unsafe { gl.Finish() });
    }

    /// Whichever way an app's buffer is taken in, the client sees the same, also when the app draws
    /// to it again.
    #[test]
    fn buffers_read_in_place_look_like_copies() {
        let Ok(Some(mut gpu)) = GpuImporter::new(&GpuMode::Auto) else {
            eprintln!("Skipping in-place test: no hardware EGL GPU available");
            return;
        };
        let Some(gbm) = Gbm::open(gpu.node()).filter(|_| gpu.zero_copy.is_some()) else {
            eprintln!("Skipping in-place test: no GBM, or no DMABUF sharing");
            return;
        };
        let (w, h) = (500u32, 300u32);
        let crop = Rectangle::new((8.0, 4.0).into(), (450.0, 280.0).into());
        let can_draw = gpu.renderer.egl_context().dmabuf_render_formats().clone();
        let mut read = Vec::new();
        for format in gpu.formats() {
            let is_explicit = format.modifier != Modifier::Invalid;
            if !is_explicit || !can_draw.contains(&format) {
                continue;
            }
            let Some(mut dmabuf) = gbm.allocate((w, h), format) else {
                continue;
            };
            let encoder = || {
                let mut encoder = WindowVideoEncoder::new(VideoCodec::SmartTile);
                if let WindowVideoEncoder::SmartTile(enc) = &mut encoder {
                    enc.set_h264(false);
                }
                (encoder, SmartTileDecoder::new())
            };
            let mut ways = [encoder(), encoder()];
            for step in 0..4 {
                draw_like_an_app(&mut gpu, &mut dmabuf, step);
                let crop = (step >= 2).then_some(crop);
                let Ok(frame) = gpu.read_in_place(&dmabuf, crop) else {
                    break;
                };
                let in_place = (frame.width, frame.height, FramePixels::Gpu(frame));
                let copy = gpu.start_readback(&dmabuf, crop).unwrap();
                let copy = wait_readback_ready(&mut gpu, copy).unwrap();
                let want = [in_place.2.to_cpu_bgra(), copy.2.to_cpu_bgra()];
                // The GPU does not always round to the nearest when it makes 8 bits of 10.
                let has_10_bits = (format.code as u32).to_le_bytes().ends_with(b"30");
                let worst = want[0].iter().zip(&*want[1]).map(|(a, b)| a.abs_diff(*b));
                let worst = worst.max().unwrap();
                assert!(
                    worst <= has_10_bits.into(),
                    "{format:?} step {step}: {worst}"
                );
                let mut shown = Vec::new();
                for ((encoder, decoder), (w, h, pixels)) in ways.iter_mut().zip([in_place, copy]) {
                    let pts = (step as u64 + 1) * 1_000_000_000;
                    let sent = encoder
                        .encode_frame(w, h, pts, &pixels, &FrameDamage::Full, 75)
                        .unwrap();
                    let mut last = decoder.decode(w, h, &sent.data).unwrap();
                    while let Some(more) = encoder.encode_lossless_refresh(w, h, pts) {
                        last = decoder.decode(w, h, &more.data).unwrap();
                    }
                    shown.push(last);
                }
                assert!(shown[0] == *want[0], "{format:?} step {step}: in place");
                assert!(shown[1] == *want[1], "{format:?} step {step}: from a copy");
                if step == 0 {
                    read.push(format);
                }
            }
        }
        eprintln!("read {} formats in place", read.len());
        assert!(read.iter().any(|f| f.code == Fourcc::Argb8888));
    }

    #[test]
    fn trim_idle_evicts_aged_zero_copy_slots() {
        let Some(mut gpu) = GpuImporter::new(&GpuMode::Auto).ok().flatten() else {
            return;
        };
        let Some(slot) = gpu.checkout_zero_copy_slot(64, 64, false) else {
            return;
        };
        let pool = Arc::clone(&gpu.zero_copy.as_ref().unwrap().pool);
        // Drop into the idle pool and confirm a long TTL keeps it.
        drop(CheckedOutSlot {
            slot: Some(slot),
            pool: Arc::clone(&pool),
        });
        assert_eq!(pool.lock().unwrap().free_slots.len(), 1);
        assert_eq!(gpu.trim_idle(Duration::from_secs(60)), 0);
        assert_eq!(pool.lock().unwrap().free_slots.len(), 1);

        // Backdate the slot past the TTL and verify trim_idle drops it.
        if let Some(aged) = Instant::now().checked_sub(GPU_IDLE_TTL + Duration::from_secs(1)) {
            pool.lock().unwrap().free_slots[0].last_used = aged;
            assert_eq!(gpu.trim_idle(GPU_IDLE_TTL), 1);
        } else {
            assert_eq!(gpu.trim_idle(Duration::ZERO), 1);
        }
        assert_eq!(pool.lock().unwrap().free_slots.len(), 0);
    }
}
