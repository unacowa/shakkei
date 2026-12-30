//! Frames that stay in the buffer the app drew them in.
//!
//! The app gets such a buffer back once nobody reads it any more. Until then it needs another one
//! to draw its next frame in, so a surface has only as many of its buffers lent to us as leave
//! it one.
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

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use calloop::channel::Sender;
use oriel_codec::smart_tile::dmabuf::ImportedImage;
use smithay::backend::allocator::dmabuf::{Dmabuf, WeakDmabuf};
use smithay::backend::allocator::Buffer as _;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::wayland::drm_syncobj::DrmSyncPoint;

/// Even an app that has shown fewer can be expected to have this many buffers: one that is shown,
/// one that comes next, and one to draw in.
const MIN_BUFFERS: usize = 3;

/// An app's buffer in the state of one commit.
pub(crate) struct AppFrame {
    pub(crate) dmabuf: Dmabuf,
    pub(crate) image: Arc<ImportedImage>,
    /// Somebody besides the compositor may be reading it.
    taken: AtomicBool,
    until_read: OnceLock<BufferUse>,
}

impl AppFrame {
    pub(crate) fn new(dmabuf: Dmabuf, image: Arc<ImportedImage>) -> Self {
        Self {
            dmabuf,
            image,
            taken: AtomicBool::new(false),
            until_read: OnceLock::new(),
        }
    }

    /// Keep the buffer from the app as long as the frame exists.
    pub(crate) fn keep(&self, buffer: BufferUse) {
        // Every commit has a frame of its own.
        let _ = self.until_read.set(buffer);
    }

    /// Note that the frame is read, and return what holds it.
    pub(crate) fn take(self: &Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self.taken.store(true, Ordering::Relaxed);
        Arc::clone(self) as _
    }
}

/// A commit's use of a buffer, which ends when this is dropped, on whichever thread.
pub(crate) struct BufferUse {
    pub(crate) ended: Option<EndedUse>,
    pub(crate) tell: Sender<EndedUse>,
}

/// What is to be given back to the app.
pub(crate) struct EndedUse {
    pub(crate) buffer: WlBuffer,
    pub(crate) release_point: Option<DrmSyncPoint>,
}

impl Drop for BufferUse {
    fn drop(&mut self) {
        if let Some(ended) = self.ended.take() {
            // Without a compositor there are no apps either.
            let _ = self.tell.send(ended);
        }
    }
}

/// The buffers of one surface.
#[derive(Default)]
pub(crate) struct SurfaceBuffers {
    /// Those of its current size that it has shown and not destroyed.
    known: Vec<WeakDmabuf>,
    /// Its frames that still exist, the newest last.
    lent: Vec<Weak<AppFrame>>,
}

impl SurfaceBuffers {
    /// Whether the app keeps a buffer to draw in if `dmabuf` is not given back at once.
    pub(crate) fn can_lend(&mut self, dmabuf: &Dmabuf) -> bool {
        let next = dmabuf.weak();
        let same_size = |known: Dmabuf| known.size() == dmabuf.size();
        self.known
            .retain(|known| known.upgrade().is_some_and(same_size));
        if !self.known.contains(&next) {
            self.known.push(next);
        }
        self.lent.retain(|frame| frame.strong_count() > 0);
        let lent: Vec<_> = self.lent.iter().filter_map(Weak::upgrade).collect();
        // The newest is only there to be shown, unless it is read: `dmabuf` replaces it.
        let freed = lent
            .last()
            .is_some_and(|frame| !frame.taken.load(Ordering::Relaxed));
        let num_lent = lent.len() - usize::from(freed) + 1;
        num_lent < self.known.len().max(MIN_BUFFERS)
    }

    pub(crate) fn lend(&mut self, frame: &Arc<AppFrame>) {
        self.lent.push(Arc::downgrade(frame));
    }

    /// How many buffers it has shown, and how many of its frames exist.
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.known.len(), self.lent.len())
    }
}
