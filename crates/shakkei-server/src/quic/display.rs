//! Which client has the display: one at a time, and a new one takes it over.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::oneshot;
use tracing::{info, warn};

/// How long a newly authenticated display client waits for the client it replaces to tear
/// down (release input, stop its audio bridge) before starting anyway.
const TAKEOVER_TEARDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// The display client currently being served. The server drives one display client at a
/// time: windows, input, display scale and audio are all session-wide, so two clients
/// would fight over them.
#[derive(Default)]
pub(super) struct DisplaySlot {
    next_id: u64,
    active: Option<ActiveDisplay>,
}

struct ActiveDisplay {
    id: u64,
    remote: SocketAddr,
    /// Fingerprint of the certificate the client presented, which it keeps while it runs.
    client_fp: Option<String>,
    /// Closes the client's connection with [`CLOSE_CODE_SUPERSEDED`].
    supersede: Box<dyn FnOnce() + Send>,
    /// Resolves once the client's session has fully torn down (its lease was dropped).
    finished: oneshot::Receiver<()>,
}

/// Held by the display session that owns the slot; dropping it frees the slot (unless a
/// newer client already took it) and wakes a client waiting to take over.
pub(super) struct DisplayLease {
    slot: Arc<Mutex<DisplaySlot>>,
    id: u64,
    _finished: oneshot::Sender<()>,
}

impl DisplayLease {
    /// Whether a newer display client has taken the session from this one.
    pub(super) fn superseded(&self) -> bool {
        self.slot
            .lock()
            .map(|s| s.active.as_ref().is_none_or(|a| a.id != self.id))
            .unwrap_or(true)
    }
}

impl Drop for DisplayLease {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.slot.lock() {
            if slot.active.as_ref().is_some_and(|a| a.id == self.id) {
                slot.active = None;
            }
        }
    }
}

/// Whether a client other than the one with certificate `client_fp` has the display.
pub(super) fn taken_by_another(slot: &Mutex<DisplaySlot>, client_fp: &Option<String>) -> bool {
    let slot = slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot.active
        .as_ref()
        .is_some_and(|active| active.client_fp != *client_fp)
}

/// Make the caller the active display client. The previous one, if any, is superseded and
/// this waits (bounded) until its session has torn down, so the two never drive input or
/// run audio bridges at the same time. Call only after the client has authenticated, so
/// unauthenticated peers cannot kick the active session.
pub(super) async fn take_over_display(
    slot: &Arc<Mutex<DisplaySlot>>,
    remote: SocketAddr,
    client_fp: Option<String>,
    supersede: Box<dyn FnOnce() + Send>,
) -> DisplayLease {
    let (finished_tx, finished_rx) = oneshot::channel();
    let (id, previous) = {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        s.next_id += 1;
        let id = s.next_id;
        let previous = s.active.replace(ActiveDisplay {
            id,
            remote,
            client_fp,
            supersede,
            finished: finished_rx,
        });
        (id, previous)
    };
    if let Some(previous) = previous {
        info!(
            previous = %previous.remote,
            new = %remote,
            "display session taken over by a newly connected client"
        );
        (previous.supersede)();
        if tokio::time::timeout(TAKEOVER_TEARDOWN_TIMEOUT, previous.finished)
            .await
            .is_err()
        {
            warn!(previous = %previous.remote, "previous display client did not tear down in time");
        }
    }
    DisplayLease {
        slot: Arc::clone(slot),
        id,
        _finished: finished_tx,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::Ordering;

    fn superseder(flag: &Arc<std::sync::atomic::AtomicBool>) -> Box<dyn FnOnce() + Send> {
        let flag = Arc::clone(flag);
        Box::new(move || flag.store(true, Ordering::SeqCst))
    }

    #[tokio::test]
    async fn only_another_client_keeps_a_lost_one_from_coming_back() {
        let slot = Arc::new(Mutex::new(DisplaySlot::default()));
        let addr = "127.0.0.1:1".parse().unwrap();
        let (one, other) = (Some("aa".to_string()), Some("bb".to_string()));
        assert!(!taken_by_another(&slot, &one));
        // The server may not have noticed yet that the client's old connection is gone.
        let lease = take_over_display(&slot, addr, one.clone(), Box::new(|| {})).await;
        assert!(!taken_by_another(&slot, &one));
        assert!(taken_by_another(&slot, &other));
        assert!(taken_by_another(&slot, &None));
        drop(lease);
        assert!(!taken_by_another(&slot, &other));
    }

    #[tokio::test]
    async fn new_display_client_supersedes_and_waits_for_the_previous_one() {
        let slot = Arc::new(Mutex::new(DisplaySlot::default()));
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let first_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let first = take_over_display(&slot, addr, None, superseder(&first_closed)).await;
        assert!(!first.superseded());

        let second_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let takeover = {
            let slot = Arc::clone(&slot);
            let closed = Arc::clone(&second_closed);
            tokio::spawn(
                async move { take_over_display(&slot, addr, None, superseder(&closed)).await },
            )
        };
        // The first client is told to go away, and the second waits for it to tear down.
        while !first_closed.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!takeover.is_finished());
        assert!(first.superseded());

        // Releasing the first lease lets the second through without freeing its slot.
        drop(first);
        let second = takeover.await.unwrap();
        assert!(!second.superseded());
        assert!(!second_closed.load(Ordering::SeqCst));

        drop(second);
        assert!(slot.lock().unwrap().active.is_none());
    }
}
