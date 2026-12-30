//! Handing pictures to the host compositor in the memory of its GPU (`linux-dmabuf`): what it
//! takes, and which buffers it holds. With `wl_shm` it first copies each frame to a texture,
//! on its own main thread.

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

use anyhow::Result;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::globals::{BindError, GlobalList};
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::{self, WlBuffer};
use smithay_client_toolkit::reexports::client::{Connection, Proxy, QueueHandle};
use std::fs::File;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use tracing::info;
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1::{self, ZwpLinuxBufferParamsV1},
    zwp_linux_dmabuf_feedback_v1::{self, ZwpLinuxDmabufFeedbackV1},
    zwp_linux_dmabuf_v1::{self, ZwpLinuxDmabufV1},
};

use crate::gpu_images::{Gpu, Image, Offer};
use crate::window::ClientApp;

/// `DRM_FORMAT_ARGB8888`, the same byte order as `wl_shm`'s.
const ARGB8888: u32 = 0x3432_5241;
/// Smaller frames gain nothing worth buffers of their own.
const MIN_PIXELS: u64 = 1_000_000;

/// The way to the host compositor's GPU.
pub(crate) struct GpuBuffers {
    dmabuf: ZwpLinuxDmabufV1,
    /// Absent until the compositor told, and after something failed.
    offer: Option<Offer>,
    gpu: SharedGpu,
}

/// Loaded for the first window that is worth it.
#[derive(Clone, Default)]
pub(crate) struct SharedGpu(Arc<Mutex<Option<Arc<Gpu>>>>);

impl SharedGpu {
    /// Slow the first time.
    pub(crate) fn get(&self, offer: &Offer) -> Result<Arc<Gpu>> {
        let mut gpu = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(gpu) = &*gpu {
            return Ok(Arc::clone(gpu));
        }
        Ok(Arc::clone(gpu.insert(Arc::new(Gpu::new(offer)?))))
    }
}

impl GpuBuffers {
    /// Version 4 names the GPU.
    pub(crate) fn bind(
        globals: &GlobalList,
        qh: &QueueHandle<ClientApp>,
    ) -> Result<Self, BindError> {
        let dmabuf: ZwpLinuxDmabufV1 = globals.bind(qh, 4..=4, Global)?;
        dmabuf.get_default_feedback(qh, Feedback::default());
        Ok(Self {
            dmabuf,
            offer: None,
            gpu: SharedGpu::default(),
        })
    }

    /// The GPU, if frames of this size should go through it.
    pub(crate) fn for_size(&self, width: u32, height: u32) -> Option<(SharedGpu, Offer)> {
        let offer = self.offer.as_ref()?;
        (u64::from(width) * u64::from(height) >= MIN_PIXELS)
            .then(|| (self.gpu.clone(), offer.clone()))
    }

    /// Do without from now on.
    pub(crate) fn give_up(&mut self, why: &anyhow::Error) {
        info!("frames do not go through the GPU: {why:#}");
        self.offer = None;
        self.gpu = SharedGpu::default();
    }

    /// Ask the compositor to import `image`; the answer arrives in the returned [`Import`].
    pub(crate) fn import(
        &self,
        image: &Image,
        (width, height): (i32, i32),
        qh: &QueueHandle<ClientApp>,
    ) -> Arc<Import> {
        let import = Arc::new(Import::default());
        let params = self
            .dmabuf
            .create_params(qh, ImportAnswer(Arc::clone(&import)));
        let [m0, m1, m2, m3, m4, m5, m6, m7] = image.modifier.to_be_bytes();
        params.add(
            image.dmabuf.as_fd(),
            0,
            image.offset,
            image.pitch,
            u32::from_be_bytes([m0, m1, m2, m3]),
            u32::from_be_bytes([m4, m5, m6, m7]),
        );
        let flags = zwp_linux_buffer_params_v1::Flags::empty();
        params.create(width, height, ARGB8888, flags);
        import
    }
}

/// User data of the `zwp_linux_dmabuf_v1` global.
struct Global;

impl Dispatch2<ZwpLinuxDmabufV1, ClientApp> for Global {
    fn event(
        &self,
        _state: &mut ClientApp,
        _proxy: &ZwpLinuxDmabufV1,
        _event: zwp_linux_dmabuf_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        // Those of older versions.
    }
}

/// User data of the request for what the compositor takes.
#[derive(Default)]
struct Feedback(Mutex<Heard>);

#[derive(Default)]
struct Heard {
    /// 16 bytes for each format with a modifier.
    table: Vec<u8>,
    main_device: Option<u64>,
    /// The device and the places in the table of the group of formats being told.
    device: Option<u64>,
    indices: Vec<u8>,
    /// Those of the main device.
    modifiers: Vec<u64>,
}

impl Heard {
    /// The end of a group of formats.
    fn group_done(&mut self) {
        let indices = std::mem::take(&mut self.indices);
        if self.device.take() != self.main_device {
            return;
        }
        let (entries, _) = self.table.as_chunks::<16>();
        let (indices, _) = indices.as_chunks::<2>();
        for &index in indices {
            let entry = entries.get(usize::from(u16::from_ne_bytes(index)));
            let Some(&[f0, f1, f2, f3, _, _, _, _, ref modifier @ ..]) = entry else {
                continue;
            };
            if u32::from_ne_bytes([f0, f1, f2, f3]) == ARGB8888 {
                self.modifiers.push(u64::from_ne_bytes(*modifier));
            }
        }
    }
}

impl Dispatch2<ZwpLinuxDmabufFeedbackV1, ClientApp> for Feedback {
    fn event(
        &self,
        state: &mut ClientApp,
        proxy: &ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        _conn: &Connection,
        _qh: &QueueHandle<ClientApp>,
    ) {
        use zwp_linux_dmabuf_feedback_v1::Event;
        let device = |bytes: Vec<u8>| bytes.try_into().ok().map(u64::from_ne_bytes);
        let mut heard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match event {
            Event::FormatTable { fd, size } => {
                let mut table = vec![0; size as usize];
                if File::from(fd).read_exact_at(&mut table, 0).is_ok() {
                    heard.table = table;
                }
            }
            Event::MainDevice { device: bytes } => heard.main_device = device(bytes),
            Event::TrancheTargetDevice { device: bytes } => heard.device = device(bytes),
            Event::TrancheFormats { indices } => heard.indices = indices,
            Event::TrancheDone => heard.group_done(),
            Event::Done => {
                let modifiers = std::mem::take(&mut heard.modifiers);
                let gpu = heard.main_device.filter(|_| !modifiers.is_empty());
                if let Some(buffers) = &mut state.gpu_buffers {
                    buffers.offer = gpu.map(|gpu| Offer { gpu, modifiers });
                }
                proxy.destroy();
            }
            _ => {}
        }
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_the_main_gpu_takes_is_offered() {
        let entry = |format: u32, modifier: u64| {
            let mut entry = [0u8; 16];
            entry[..4].copy_from_slice(&format.to_ne_bytes());
            entry[8..].copy_from_slice(&modifier.to_ne_bytes());
            entry
        };
        let table = [
            entry(ARGB8888, 7),
            entry(1, 8),
            entry(ARGB8888, 9),
            entry(ARGB8888, 10),
        ];
        let mut heard = Heard {
            table: table.concat(),
            main_device: Some(1),
            ..Heard::default()
        };
        // The last one is not in the table.
        for (device, indices) in [(2, vec![3u16]), (1, vec![0, 1]), (1, vec![2, 4])] {
            heard.device = Some(device);
            heard.indices = indices.into_iter().flat_map(u16::to_ne_bytes).collect();
            heard.group_done();
        }
        assert_eq!(heard.modifiers, [7, 9]);
    }
}
