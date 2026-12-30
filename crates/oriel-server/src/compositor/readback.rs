//! Takes in buffers drawn on the GPU before the commit that brings them is applied: where they are,
//! or else as a copy.

use crate::gpu::{GpuImporter, GpuMode};
use anyhow::{Context, Result};
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
use std::cell::Cell;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::info;

use calloop::generic::Generic;
use calloop::timer::{TimeoutAction, Timer};
use calloop::{Interest, LoopHandle, Mode, PostAction};
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::Buffer as _;
use smithay::backend::egl::fence::EGLFence;
use smithay::backend::renderer::sync::Fence as _;
use smithay::reexports::wayland_server::protocol::{wl_buffer::WlBuffer, wl_surface::WlSurface};
use smithay::reexports::wayland_server::{Client, DisplayHandle, Resource};
use smithay::utils::Rectangle;
use smithay::wayland::compositor::{
    add_blocker, with_states, Blocker, BlockerState, Cacheable, CompositorHandler,
};
use smithay::wayland::dmabuf::{
    get_dmabuf, DmabufGlobal, DmabufHandler, DmabufState, ImportNotifier,
};
use smithay::wayland::drm_syncobj::{
    DrmSyncPoint, DrmSyncobjCachedState, DrmSyncobjHandler, DrmSyncobjState,
};
use smithay::wayland::viewporter::ViewportCachedState;
use tracing::{debug, warn};

use crate::app_frames::{BufferUse, EndedUse, SurfaceBuffers};
use crate::gpu::{FramePixels, ImportedFrame, PendingReadback, Readback};

use super::buffers::buffer_crop;
use super::AppState;

/// The GPU, and the copies it is asked for.
pub(super) struct Gpu {
    /// Offscreen renderer that takes client dmabufs in, if there is a GPU to use.
    pub(super) importer: Option<GpuImporter>,
    /// Whether the on-demand idle trim timer is currently armed.
    trim_timer_armed: bool,
    dmabuf: DmabufState,
    /// `wp_linux_drm_syncobj_v1` (explicit sync), when the GPU's kernel driver supports it.
    syncobj: Option<DrmSyncobjState>,
    /// Dmabuf readbacks for commits not yet applied, by job id.
    pub(super) jobs: HashMap<u64, ReadbackJob>,
    next_job: u64,
    /// Readback job ids per surface, in commit order.
    pub(super) jobs_of_surface: HashMap<ObjectId, VecDeque<u64>>,
    /// The dmabufs of each surface.
    pub(super) surface_buffers: HashMap<ObjectId, SurfaceBuffers>,
    /// How many commits each `wl_buffer` that is not given back is in use for.
    uses: HashMap<ObjectId, usize>,
    use_ended_tx: calloop::channel::Sender<EndedUse>,
    /// Some buffers were destroyed, and what was made of them will be too.
    has_destroyed: bool,
}

impl Gpu {
    /// Open the GPU selected by `mode` and advertise its dmabuf formats to clients.
    pub(super) fn open(
        dh: &DisplayHandle,
        loop_handle: &LoopHandle<'static, AppState>,
        mode: &GpuMode,
    ) -> Result<Self> {
        let mut dmabuf = DmabufState::new();
        let importer = match open_importer(dh, &mut dmabuf, mode) {
            Ok(Some(importer)) => Some(importer),
            Ok(None) => {
                info!("GPU acceleration disabled; apps render in software");
                None
            }
            // The user asked for this GPU, so don't silently fall back to software.
            Err(err) if matches!(mode, GpuMode::Node(_)) => {
                return Err(err.context("the GPU given with --render-node is unusable"));
            }
            Err(err) => {
                warn!(
                    error = %format!("{err:#}"),
                    "GPU acceleration unavailable; apps render in software"
                );
                None
            }
        };
        let syncobj = importer
            .as_ref()
            .and_then(GpuImporter::syncobj_device)
            .map(|device| DrmSyncobjState::new::<AppState>(dh, device));
        let (use_ended_tx, use_ended) = calloop::channel::channel();
        loop_handle
            .insert_source(use_ended, |event, _, state| {
                if let calloop::channel::Event::Msg(ended) = event {
                    state.end_buffer_use(ended);
                }
            })
            .map_err(|err| anyhow::anyhow!("cannot hear when buffers are free: {err}"))?;
        Ok(Self {
            importer,
            trim_timer_armed: false,
            dmabuf,
            syncobj,
            jobs: HashMap::new(),
            next_job: 0,
            jobs_of_surface: HashMap::new(),
            surface_buffers: HashMap::new(),
            uses: HashMap::new(),
            use_ended_tx,
            has_destroyed: false,
        })
    }

    /// Note that a commit shows `buffer`, until what this returns is dropped.
    pub(super) fn use_buffer(
        &mut self,
        buffer: WlBuffer,
        release_point: Option<DrmSyncPoint>,
    ) -> BufferUse {
        *self.uses.entry(buffer.id()).or_default() += 1;
        BufferUse {
            ended: Some(EndedUse {
                buffer,
                release_point,
            }),
            tell: self.use_ended_tx.clone(),
        }
    }
}

fn open_importer(
    dh: &DisplayHandle,
    dmabuf: &mut DmabufState,
    mode: &GpuMode,
) -> Result<Option<GpuImporter>> {
    let Some(importer) = GpuImporter::new(mode)? else {
        return Ok(None);
    };
    let feedback = DmabufFeedbackBuilder::new(importer.node().dev_id(), importer.formats())
        .build()
        .context("failed to build dmabuf feedback")?;
    dmabuf.create_global_with_default_feedback::<AppState>(dh, &feedback);
    Ok(Some(importer))
}

impl AppState {
    /// Give a buffer back to its app, unless another commit still uses it.
    fn end_buffer_use(&mut self, ended: EndedUse) {
        let EndedUse {
            buffer,
            release_point,
        } = ended;
        if let Some(Err(err)) = release_point.map(|point| point.signal()) {
            warn!(error = %err, "failed to signal explicit-sync release point");
        }
        if let Entry::Occupied(mut uses) = self.gpu.uses.entry(buffer.id()) {
            *uses.get_mut() -= 1;
            if *uses.get() == 0 {
                uses.remove();
                buffer.release();
            }
        }
        if !buffer.is_alive() {
            self.forget_destroyed_buffers();
        }
    }

    /// Let go of what was made of buffers that were just destroyed, once they are gone.
    pub(super) fn forget_destroyed_buffers(&mut self) {
        if std::mem::replace(&mut self.gpu.has_destroyed, true) {
            return;
        }
        self.loop_handle.insert_idle(|state| {
            state.gpu.has_destroyed = false;
            if let Some(gpu) = state.gpu.importer.as_mut() {
                gpu.forget_destroyed();
            }
        });
    }

    pub(super) fn ensure_gpu_trim_timer(&mut self) {
        if self.gpu.trim_timer_armed || self.gpu.importer.is_none() {
            return;
        }
        const GPU_IDLE_TRIM_INTERVAL: Duration = Duration::from_secs(10);
        if let Err(err) = self.loop_handle.insert_source(
            Timer::from_duration(GPU_IDLE_TRIM_INTERVAL),
            |_, _, state| {
                let Some(gpu) = state.gpu.importer.as_mut() else {
                    state.gpu.trim_timer_armed = false;
                    return TimeoutAction::Drop;
                };
                let evicted = gpu.trim_idle(crate::gpu::GPU_IDLE_TTL);
                if evicted > 0 {
                    debug!(evicted, "trimmed idle zero-copy GPU slots");
                }
                if gpu.has_idle_caches() {
                    TimeoutAction::ToDuration(GPU_IDLE_TRIM_INTERVAL)
                } else {
                    state.gpu.trim_timer_armed = false;
                    TimeoutAction::Drop
                }
            },
        ) {
            warn!(error = %err, "failed to register GPU idle trim timer");
        } else {
            self.gpu.trim_timer_armed = true;
        }
    }
}

/// The readback job for a commit's new dmabuf, double-buffered with the rest of the surface
/// state. smithay's commit and merge (for synchronized subsurfaces) then decide which job
/// belongs to the buffer that is finally applied.
#[derive(Debug, Default)]
pub(super) struct ReadbackJobState {
    pub(super) job: Option<u64>,
}

impl Cacheable for ReadbackJobState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        Self {
            job: self.job.take(),
        }
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        if self.job.is_some() {
            into.job = self.job;
        }
    }
}

/// A client dmabuf imported/blitted before the commit that attached it is applied.
pub(super) struct ReadbackJob {
    /// The frame, once the GPU blit or readback succeeded.
    frame: Option<ImportedFrame>,
    /// Active calloop source token for the fence/blocker wait, so destroyed or superseded
    /// surfaces cancel pending waits instead of leaking fds and VRAM slots indefinitely.
    pub(super) source_token: Option<calloop::RegistrationToken>,
    /// Lets the commit apply.
    released: Arc<AtomicBool>,
}

/// State carried through the stages of one readback.
struct ReadbackContext {
    id: u64,
    surface: ObjectId,
    dmabuf: Dmabuf,
    crop: Option<Rectangle<f64, smithay::utils::Buffer>>,
    client: Client,
    released: Arc<AtomicBool>,
}

/// Holds a surface commit until its buffer has been read back.
struct ReadbackBlocker(Arc<AtomicBool>);

impl Blocker for ReadbackBlocker {
    fn state(&self) -> BlockerState {
        if self.0.load(Ordering::Acquire) {
            BlockerState::Released
        } else {
            BlockerState::Pending
        }
    }
}

impl AppState {
    /// On `wl_surface.commit` with a new dmabuf: hold the commit, wait for the client's GPU work
    /// (explicit-sync acquire point, else the dmabuf's implicit fences), copy the buffer on the
    /// GPU, and release the commit once the copy lands. Each commit is then applied together with
    /// its own buffer contents, and the event loop never waits on the GPU.
    pub(super) fn queue_buffer_readback(&mut self, surface: &WlSurface) {
        if self.gpu.importer.is_none() {
            return;
        }
        let Some(client) = surface.client() else {
            return;
        };
        let pending = with_states(surface, |states| {
            let (buffer, scale, transform) = {
                let mut attrs = states
                    .cached_state
                    .get::<smithay::wayland::compositor::SurfaceAttributes>();
                let pending = attrs.pending();
                let Some(smithay::wayland::compositor::BufferAssignment::NewBuffer(buffer)) =
                    pending.buffer.as_ref()
                else {
                    return None;
                };
                (
                    buffer.clone(),
                    pending.buffer_scale,
                    pending.buffer_transform,
                )
            };
            let dmabuf = get_dmabuf(&buffer).ok()?.clone();
            let src = states
                .cached_state
                .get::<ViewportCachedState>()
                .pending()
                .src;
            let crop = buffer_crop(src, dmabuf.size(), scale, transform.into());
            let acquire_point = states
                .cached_state
                .get::<DrmSyncobjCachedState>()
                .pending()
                .acquire_point
                .clone();
            Some((dmabuf, crop, acquire_point))
        });
        let Some((dmabuf, crop, acquire_point)) = pending else {
            return;
        };

        self.gpu.next_job += 1;
        let id = self.gpu.next_job;
        debug!(
            id,
            explicit_sync = acquire_point.is_some(),
            "client committed dmabuf"
        );
        with_states(surface, |states| {
            states.cached_state.get::<ReadbackJobState>().pending().job = Some(id);
        });
        let released = Arc::new(AtomicBool::new(false));
        self.gpu.jobs.insert(
            id,
            ReadbackJob {
                frame: None,
                source_token: None,
                released: released.clone(),
            },
        );
        self.gpu
            .jobs_of_surface
            .entry(surface.id())
            .or_default()
            .push_back(id);
        add_blocker(surface, ReadbackBlocker(released.clone()));
        let ctx = ReadbackContext {
            id,
            surface: surface.id(),
            dmabuf: dmabuf.clone(),
            crop,
            client,
            released,
        };

        // Stage 1: wait until the client's rendering into the buffer has finished. Shared so it
        // can still run here if the wait can't be set up.
        let ctx = Rc::new(Cell::new(Some(ctx)));
        let waiting_ctx = Rc::clone(&ctx);
        let waiting = if let Some(acquire_point) = acquire_point {
            // GL doesn't wait on syncobj timelines, so reading before the acquire point signals
            // would copy a half-rendered frame. If it can't be watched, skip this frame.
            let fd = acquire_point
                .eventfd()
                .or_else(|_| acquire_point.export_sync_file().map(Arc::new));
            let inserted = match fd {
                Ok(fd) => self
                    .loop_handle
                    .insert_source(
                        Generic::new(fd, Interest::READ, Mode::OneShot),
                        move |_, _, state| {
                            if let Some(ctx) = waiting_ctx.take() {
                                if let Some(job) = state.gpu.jobs.get_mut(&ctx.id) {
                                    job.source_token = None;
                                }
                                state.run_readback(ctx);
                            }
                            Ok(PostAction::Remove)
                        },
                    )
                    .map_err(|err| anyhow::anyhow!("{err}")),
                Err(err) => Err(err.into()),
            };
            match inserted {
                Ok(token) => {
                    if let Some(job) = self.gpu.jobs.get_mut(&id) {
                        job.source_token = Some(token);
                    }
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "cannot wait for explicit-sync acquire point; skipping frame"
                    );
                    if let Some(ctx) = ctx.take() {
                        self.complete_readback(ctx, None);
                    }
                    return;
                }
            }
            true
        } else {
            match dmabuf.generate_blocker(Interest::READ) {
                Ok((_blocker, source)) => {
                    match self.loop_handle.insert_source(source, move |_, _, state| {
                        if let Some(ctx) = waiting_ctx.take() {
                            if let Some(job) = state.gpu.jobs.get_mut(&ctx.id) {
                                job.source_token = None;
                            }
                            state.run_readback(ctx);
                        }
                        Ok(())
                    }) {
                        Ok(token) => {
                            if let Some(job) = self.gpu.jobs.get_mut(&id) {
                                job.source_token = Some(token);
                            }
                            true
                        }
                        Err(_) => false,
                    }
                }
                // The client's rendering already finished.
                Err(_) => false,
            }
        };
        if !waiting {
            if let Some(ctx) = ctx.take() {
                self.run_readback(ctx);
            }
        }
    }

    /// Stage 2: use the buffer as it is, or else queue the GPU copy, then (stage 3) map it once its
    /// fence signals.
    fn run_readback(&mut self, ctx: ReadbackContext) {
        debug!(id = ctx.id, "client rendering finished");
        let readback_res = {
            let Some(gpu) = self.gpu.importer.as_mut() else {
                self.complete_readback(ctx, None);
                return;
            };
            let buffers = self
                .gpu
                .surface_buffers
                .entry(ctx.surface.clone())
                .or_default();
            let in_place = if buffers.can_lend(&ctx.dmabuf) {
                gpu.read_in_place(&ctx.dmabuf, ctx.crop)
            } else {
                Err("the app would wait for the buffer")
            };
            let (known, lent) = buffers.counts();
            match in_place {
                Ok(frame) => {
                    if let Some(frame) = frame.app_frame() {
                        buffers.lend(frame);
                    }
                    debug!(id = ctx.id, known, lent, "reading client buffer in place");
                    let frame = (frame.width, frame.height, FramePixels::Gpu(frame));
                    self.complete_readback(ctx, Some(frame));
                    return;
                }
                Err(reason) => debug!(id = ctx.id, known, lent, reason, "copying client buffer"),
            }
            gpu.start_readback(&ctx.dmabuf, ctx.crop)
        };
        self.ensure_gpu_trim_timer();
        let (readback, fence) = match readback_res {
            Ok(Readback::Ready(frame)) => {
                self.complete_readback(ctx, Some(frame));
                return;
            }
            Ok(Readback::Pending { readback, fence }) => (readback, fence),
            Ok(Readback::Polled { readback, fence }) => {
                self.poll_readback(ctx, readback, fence);
                return;
            }
            Err(err) => {
                warn!(error = %format!("{err:#}"), "failed to read client dmabuf");
                self.complete_readback(ctx, None);
                return;
            }
        };

        let job_id = ctx.id;
        let job = Rc::new(Cell::new(Some((ctx, readback))));
        let fenced_job = Rc::clone(&job);
        let inserted = self.loop_handle.insert_source(
            Generic::new(fence, Interest::READ, Mode::OneShot),
            move |_, _, state| {
                if let Some((ctx, readback)) = fenced_job.take() {
                    if let Some(entry) = state.gpu.jobs.get_mut(&ctx.id) {
                        entry.source_token = None;
                    }
                    state.finish_readback(ctx, readback);
                }
                Ok(PostAction::Remove)
            },
        );
        match inserted {
            Ok(token) => {
                if let Some(entry) = self.gpu.jobs.get_mut(&job_id) {
                    entry.source_token = Some(token);
                }
            }
            Err(err) => {
                warn!(error = %err, "failed to watch readback fence; mapping synchronously");
                if let Some((ctx, readback)) = job.take() {
                    self.finish_readback(ctx, readback);
                }
            }
        }
    }

    /// Without an exportable fence, check it on a short timer instead of blocking the loop.
    fn poll_readback(&mut self, ctx: ReadbackContext, readback: PendingReadback, fence: EGLFence) {
        const POLL_INTERVAL: Duration = Duration::from_millis(1);
        const MAX_POLL_DURATION: Duration = Duration::from_secs(5);
        let job_id = ctx.id;
        let deadline = Instant::now() + MAX_POLL_DURATION;
        let job = Rc::new(Cell::new(Some((ctx, readback))));
        let polled_job = Rc::clone(&job);
        let inserted = self.loop_handle.insert_source(
            Timer::from_duration(POLL_INTERVAL),
            move |_, _, state| {
                if !fence.is_signaled() {
                    if Instant::now() < deadline {
                        return TimeoutAction::ToDuration(POLL_INTERVAL);
                    }
                    warn!("timed out waiting for EGL readback fence; dropping frame");
                    if let Some((ctx, _readback)) = polled_job.take() {
                        if let Some(entry) = state.gpu.jobs.get_mut(&ctx.id) {
                            entry.source_token = None;
                        }
                        state.complete_readback(ctx, None);
                    }
                    return TimeoutAction::Drop;
                }
                if let Some((ctx, readback)) = polled_job.take() {
                    if let Some(entry) = state.gpu.jobs.get_mut(&ctx.id) {
                        entry.source_token = None;
                    }
                    state.finish_readback(ctx, readback);
                }
                TimeoutAction::Drop
            },
        );
        match inserted {
            Ok(token) => {
                if let Some(entry) = self.gpu.jobs.get_mut(&job_id) {
                    entry.source_token = Some(token);
                }
            }
            Err(err) => {
                warn!(error = %err, "failed to poll readback fence; mapping synchronously");
                if let Some((ctx, readback)) = job.take() {
                    self.finish_readback(ctx, readback);
                }
            }
        }
    }

    fn finish_readback(&mut self, ctx: ReadbackContext, readback: PendingReadback) {
        let frame = match self
            .gpu
            .importer
            .as_mut()
            .map(|gpu| gpu.finish_readback(readback))
        {
            Some(Ok(frame)) => Some(frame),
            Some(Err(err)) => {
                warn!(error = %format!("{err:#}"), "failed to read client dmabuf");
                None
            }
            None => None,
        };
        self.complete_readback(ctx, frame);
    }

    /// Record the frame and let the held commit apply.
    fn complete_readback(&mut self, ctx: ReadbackContext, mut frame: Option<ImportedFrame>) {
        debug!(id = ctx.id, "client buffer taken in");
        if let Some(job) = self.gpu.jobs.get_mut(&ctx.id) {
            let buffers = self.gpu.surface_buffers.get_mut(&ctx.surface);
            if let (Some((_, _, FramePixels::Gpu(frame))), Some(buffers)) = (&mut frame, buffers) {
                frame.set_encode_time(buffers.encode_time.clone());
            }
            job.frame = frame;
        }
        ctx.released.store(true, Ordering::Release);
        let dh = self.display_handle.clone();
        self.client_compositor_state(&ctx.client)
            .blocker_cleared(self, &dh);
    }

    /// Stop the readbacks of a destroyed surface. A commit they hold can be a parent's too, which
    /// lives on.
    pub(super) fn drop_readbacks(&mut self, surface: &WlSurface) {
        let Some(jobs) = self.gpu.jobs_of_surface.remove(&surface.id()) else {
            return;
        };
        for id in jobs {
            if let Some(mut job) = self.gpu.jobs.remove(&id) {
                if let Some(token) = job.source_token.take() {
                    self.loop_handle.remove(token);
                }
                job.released.store(true, Ordering::Release);
            }
        }
        let Some(client) = surface.client() else {
            return;
        };
        // Not before the surface is gone.
        self.loop_handle.insert_idle(move |state| {
            let dh = state.display_handle.clone();
            state
                .client_compositor_state(&client)
                .blocker_cleared(state, &dh);
        });
    }

    /// Take the readback for the commit being applied. Earlier jobs of the surface belong to
    /// commits that were applied or merged away, so they are dropped too.
    pub(super) fn take_readback(&mut self, surface: &WlSurface, id: u64) -> Option<ImportedFrame> {
        let mut empty = false;
        if let Some(queue) = self.gpu.jobs_of_surface.get_mut(&surface.id()) {
            while queue.front().is_some_and(|&queued| queued < id) {
                if let Some(stale) = queue.pop_front() {
                    if let Some(mut job) = self.gpu.jobs.remove(&stale) {
                        if let Some(token) = job.source_token.take() {
                            self.loop_handle.remove(token);
                        }
                    }
                }
            }
            if queue.front() == Some(&id) {
                queue.pop_front();
            }
            empty = queue.is_empty();
        }
        if empty {
            self.gpu.jobs_of_surface.remove(&surface.id());
        }
        let mut job = self.gpu.jobs.remove(&id)?;
        if let Some(token) = job.source_token.take() {
            self.loop_handle.remove(token);
        }
        job.frame
    }
}

impl DrmSyncobjHandler for AppState {
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState> {
        self.gpu.syncobj.as_mut()
    }
}

impl DmabufHandler for AppState {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.gpu.dmabuf
    }

    fn dmabuf_imported(
        &mut self,
        _global: &DmabufGlobal,
        dmabuf: Dmabuf,
        notifier: ImportNotifier,
    ) {
        if self
            .gpu
            .importer
            .as_mut()
            .is_some_and(|gpu| gpu.can_import(&dmabuf))
        {
            let _ = notifier.successful::<AppState>();
        } else {
            notifier.failed();
        }
    }
}
