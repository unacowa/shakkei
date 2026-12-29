//! Brings the compositor's events to the client, and only the newest picture of each window.

use std::collections::HashMap;
use std::sync::Arc;

use oriel_proto::WindowId;
use tokio::sync::broadcast;

use crate::compositor::CompositorEvent;
use crate::damage::FrameDamage;

/// Event carried over the server's bounded broadcast ring buffer.
///
/// Frames are stored indirectly in a per-window slot so the 256-entry ring buffer
/// never pins superseded, consumed, closed, or disconnected GPU/CPU framebuffers.
#[derive(Clone, Debug)]
enum BusEvent {
    Event(CompositorEvent),
    Frame(Arc<std::sync::Mutex<Option<CompositorEvent>>>),
}

type FrameKey = (bool, WindowId);

type FrameSlot = Arc<std::sync::Mutex<Option<CompositorEvent>>>;

/// Broadcast hub that keeps control events ordered in a bounded ring buffer while
/// coalescing unread window/popup frames to at most one latest frame per window.
pub(super) struct EventBus {
    tx: broadcast::Sender<BusEvent>,
    pending_frames: std::sync::Mutex<HashMap<FrameKey, FrameSlot>>,
}

impl EventBus {
    pub(super) fn new(capacity: usize) -> Arc<Self> {
        let (tx, _) = broadcast::channel(capacity);
        Arc::new(Self {
            tx,
            pending_frames: std::sync::Mutex::new(HashMap::new()),
        })
    }

    pub(super) fn subscribe(self: &Arc<Self>) -> EventSubscription {
        EventSubscription {
            rx: Some(self.tx.subscribe()),
            bus: Arc::clone(self),
        }
    }

    fn clear_pending_if_idle(&self) {
        if self.tx.receiver_count() != 0 {
            return;
        }
        let slots: Vec<FrameSlot> = self
            .pending_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, slot)| slot)
            .collect();
        for slot in slots {
            let _ = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    pub(super) fn prune_orphaned_frames(&self) {
        let evicted: Vec<FrameSlot> = {
            let mut map = self
                .pending_frames
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut evicted = Vec::new();
            map.retain(|_, slot| {
                // `strong_count == 1` means neither the broadcast ring buffer nor a
                // subscriber holds this slot (it was evicted during `RecvError::Lagged`).
                if Arc::strong_count(slot) == 1 {
                    evicted.push(Arc::clone(slot));
                    false
                } else {
                    true
                }
            });
            evicted
        };
        for slot in evicted {
            let _ = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    pub(super) fn publish(&self, ev: CompositorEvent) {
        let frame_key = match &ev {
            CompositorEvent::FrameCommitted { window_id, .. } => Some((false, *window_id)),
            CompositorEvent::PopupFrame { window_id, .. } => Some((true, *window_id)),
            _ => None,
        };
        if let Some(key) = frame_key {
            if self.tx.receiver_count() == 0 {
                self.clear_pending_if_idle();
                return;
            }
            let (new_slot, evicted_orphan) = {
                let mut map = self
                    .pending_frames
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let mut replaced_old = None;
                if let Some(existing) = map.get(&key) {
                    // Only coalesce in place when the slot is still reachable by a subscriber.
                    if Arc::strong_count(existing) > 1 {
                        let mut guard = existing.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(old) = guard.take() {
                            // Subscriber hasn't read the previous frame yet: coalesce in place
                            // and drop the old VRAM/CPU buffer after releasing all locks.
                            *guard = Some(merge_superseded_frame(&old, ev));
                            replaced_old = Some(old);
                            drop(guard);
                            drop(map);
                            drop(replaced_old);
                            return;
                        }
                    }
                }
                let _ = replaced_old;
                let slot = Arc::new(std::sync::Mutex::new(Some(ev)));
                let evicted = map.insert(key, Arc::clone(&slot));
                (slot, evicted)
            };
            if let Some(old) = evicted_orphan {
                let _ = old.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
            if self.tx.send(BusEvent::Frame(new_slot)).is_err() {
                self.clear_pending_if_idle();
            }
            return;
        }

        if let CompositorEvent::WindowClosed { window_id } = &ev {
            let removed_slots: Vec<FrameSlot> = {
                let mut map = self
                    .pending_frames
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                [false, true]
                    .into_iter()
                    .filter_map(|is_popup| map.remove(&(is_popup, *window_id)))
                    .collect()
            };
            for slot in removed_slots {
                let _ = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
        }
        let _ = self.tx.send(BusEvent::Event(ev));
    }
}

pub(super) struct EventSubscription {
    rx: Option<broadcast::Receiver<BusEvent>>,
    bus: Arc<EventBus>,
}

impl EventSubscription {
    pub(super) async fn recv(
        &mut self,
    ) -> std::result::Result<CompositorEvent, broadcast::error::RecvError> {
        let Some(rx) = self.rx.as_mut() else {
            return Err(broadcast::error::RecvError::Closed);
        };
        loop {
            match rx.recv().await? {
                BusEvent::Event(ev) => return Ok(ev),
                BusEvent::Frame(slot) => {
                    if let Some(ev) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        return Ok(ev);
                    }
                }
            }
        }
    }
}

impl Drop for EventSubscription {
    fn drop(&mut self) {
        // Release the receiver before checking `receiver_count() == 0`.
        drop(self.rx.take());
        self.bus.clear_pending_if_idle();
    }
}

fn merge_superseded_frame(old: &CompositorEvent, mut new: CompositorEvent) -> CompositorEvent {
    if let (
        CompositorEvent::FrameCommitted {
            width: old_w,
            height: old_h,
            damage: old_damage,
            ..
        },
        CompositorEvent::FrameCommitted {
            width: new_w,
            height: new_h,
            damage: new_damage,
            ..
        },
    ) = (old, &mut new)
    {
        if (*old_w, *old_h) == (*new_w, *new_h) {
            let mut merged = old_damage.clone();
            merged.merge(std::mem::take(new_damage));
            *new_damage = merged;
        } else {
            *new_damage = FrameDamage::Full;
        }
    }
    new
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::resync::Resync;
    use crate::resync::Step;
    use oriel_proto::FrameRect;
    use oriel_proto::LaunchState;

    fn test_frame_event(window_id: WindowId, bytes: Arc<Vec<u8>>) -> CompositorEvent {
        let rect = FrameRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        CompositorEvent::FrameCommitted {
            window_id,
            width: 4,
            height: 4,
            logical_width: 4,
            logical_height: 4,
            geometry: rect,
            input_bounds: rect,
            opaque: FrameRect::NONE,
            pixels: crate::gpu::FramePixels::Cpu(bytes),
            damage: FrameDamage::Full,
        }
    }

    fn numbered_frame(window_id: WindowId, number: u32) -> CompositorEvent {
        test_frame_event(window_id, Arc::new(number.to_le_bytes().to_vec()))
    }

    /// What a client was sent: the number of each window's picture, and the requests.
    #[derive(Default)]
    struct Sent {
        pictures: HashMap<WindowId, u32>,
        requests: Vec<u32>,
    }

    impl Sent {
        fn forward(&mut self, ev: CompositorEvent) {
            match ev {
                CompositorEvent::FrameCommitted {
                    window_id,
                    pixels: crate::gpu::FramePixels::Cpu(bytes),
                    ..
                } => {
                    let number = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                    self.pictures.insert(window_id, number);
                }
                CompositorEvent::StartResize { edge, .. } => self.requests.push(edge),
                _ => {}
            }
        }
    }

    /// A client that connects to a busy session, reads at its own pace and at times falls
    /// behind is sent every request, in order, and ends with the newest picture of each
    /// window. The bus puts a new picture in the place of an unread one, also of one from
    /// before the snapshot: dropped there as "the snapshot has it", it was lost.
    #[tokio::test]
    async fn no_request_and_no_newest_picture_is_lost_around_a_snapshot() {
        use futures_util::FutureExt;
        let mut lagged_runs = 0;
        for seed in 0..60u64 {
            let mut state = seed;
            let mut below = |n: u64| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) % n
            };
            let bus = EventBus::new(if seed % 2 == 0 { 8 } else { 4096 });
            let mut sub = bus.subscribe();
            let mut resync = Resync::default();
            let mut sync_id = 0;
            // The compositor's side: the newest pictures, and the snapshot not yet read.
            let mut newest: HashMap<WindowId, u32> = HashMap::new();
            let mut snapshot: Vec<CompositorEvent> = Vec::new();
            let mut asked: Vec<u32> = Vec::new();
            let mut sent = Sent::default();
            let mut lagged = false;
            // The first snapshot, as at a connection.
            let mut take_snapshot = true;
            for step in 0u32.. {
                // The session is busy for 400 steps; then the client reads all there is.
                let busy = step < 400;
                if !busy && !take_snapshot && step > 400 {
                    break;
                }
                // A snapshot is taken some time after it was asked for: by then the client
                // has read on. Taken at once, its marker could push out what is unread.
                if take_snapshot {
                    take_snapshot = false;
                    sync_id += 1;
                    resync.await_snapshot(sync_id);
                    let pictures = newest.iter();
                    snapshot = pictures.map(|(&w, &n)| numbered_frame(w, n)).collect();
                    bus.publish(CompositorEvent::SnapshotTaken { sync_id });
                }
                match below(10) {
                    0..=4 if busy => {
                        let window_id = below(3);
                        newest.insert(window_id, step);
                        bus.publish(numbered_frame(window_id, step));
                    }
                    5 | 6 if busy => {
                        asked.push(step);
                        bus.publish(CompositorEvent::StartResize {
                            window_id: below(3),
                            edge: step,
                        });
                    }
                    _ => {}
                }
                let slow = seed % 2 == 0 && below(4) != 0;
                let reads = match busy {
                    false => u64::MAX,
                    true if slow => 0,
                    true => below(4),
                };
                for _ in 0..reads {
                    // Tokio lets a task that never waits read only so much.
                    tokio::task::yield_now().await;
                    match sub.recv().now_or_never() {
                        None => break,
                        Some(Err(_)) => {
                            lagged = true;
                            bus.prune_orphaned_frames();
                            take_snapshot = true;
                        }
                        Some(Ok(ev)) => match resync.take(ev) {
                            Step::Forward(ev) => sent.forward(ev),
                            Step::Wait => {}
                            Step::Snapshot => {
                                let (events, requests) =
                                    resync.finish(std::mem::take(&mut snapshot));
                                events.into_iter().for_each(|ev| sent.forward(ev));
                                requests.into_iter().for_each(|ev| sent.forward(ev));
                            }
                        },
                    }
                }
            }
            assert_eq!(sent.pictures, newest, "seed {seed}");
            if lagged {
                // What the ring dropped is gone: only state comes back, with the snapshot.
                lagged_runs += 1;
            } else {
                assert_eq!(sent.requests, asked, "seed {seed}");
            }
        }
        assert!(
            (5..55).contains(&lagged_runs),
            "{lagged_runs} runs fell behind"
        );
    }

    #[tokio::test]
    async fn event_bus_drops_superseded_closed_and_idle_frames() {
        let bus = EventBus::new(256);

        // No subscriber: frames are dropped immediately.
        let idle = Arc::new(vec![0u8; 64]);
        let idle_weak = Arc::downgrade(&idle);
        bus.publish(test_frame_event(1, idle));
        assert!(idle_weak.upgrade().is_none());

        // With a subscriber: unread frames coalesce in place and drop the older buffer.
        let mut sub = bus.subscribe();
        let f1 = Arc::new(vec![1u8; 64]);
        let f1_weak = Arc::downgrade(&f1);
        let f2 = Arc::new(vec![2u8; 64]);
        let f2_weak = Arc::downgrade(&f2);
        bus.publish(test_frame_event(1, f1));
        bus.publish(test_frame_event(1, f2));
        assert!(f1_weak.upgrade().is_none());
        assert!(f2_weak.upgrade().is_some());

        // Consuming clears the slot immediately rather than pinning it in the ring buffer.
        match sub.recv().await.unwrap() {
            CompositorEvent::FrameCommitted {
                pixels: crate::gpu::FramePixels::Cpu(got),
                ..
            } => assert_eq!(got[0], 2),
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(f2_weak.upgrade().is_none());

        // WindowClosed drops any unread frame for that window immediately.
        let f3 = Arc::new(vec![3u8; 64]);
        let f3_weak = Arc::downgrade(&f3);
        bus.publish(test_frame_event(1, f3));
        assert!(f3_weak.upgrade().is_some());
        bus.publish(CompositorEvent::WindowClosed { window_id: 1 });
        assert!(f3_weak.upgrade().is_none());
        assert!(matches!(
            sub.recv().await.unwrap(),
            CompositorEvent::WindowClosed { window_id: 1 }
        ));

        // Dropping the last subscriber releases any unread frames immediately.
        let f4 = Arc::new(vec![4u8; 64]);
        let f4_weak = Arc::downgrade(&f4);
        bus.publish(test_frame_event(2, f4));
        assert!(f4_weak.upgrade().is_some());
        drop(sub);
        assert!(f4_weak.upgrade().is_none());

        // Lagged eviction must not freeze a window or keep its evicted frame pinned.
        let bus = EventBus::new(4);
        let mut sub = bus.subscribe();
        let evicted = Arc::new(vec![10u8; 64]);
        let evicted_weak = Arc::downgrade(&evicted);
        bus.publish(test_frame_event(9, evicted));
        for i in 0..8 {
            bus.publish(CompositorEvent::AppState {
                launch_id: i,
                name: "x".into(),
                state: LaunchState::Running,
            });
        }
        assert!(matches!(
            sub.recv().await,
            Err(broadcast::error::RecvError::Lagged(_))
        ));
        bus.prune_orphaned_frames();
        assert!(evicted_weak.upgrade().is_none());
        // Drain the 4 remaining buffered AppState messages before testing recovery.
        for _ in 0..4 {
            assert!(matches!(
                sub.recv().await.unwrap(),
                CompositorEvent::AppState { .. }
            ));
        }
        let recovered = Arc::new(vec![11u8; 64]);
        bus.publish(test_frame_event(9, recovered));
        match sub.recv().await.unwrap() {
            CompositorEvent::FrameCommitted {
                window_id: 9,
                pixels: crate::gpu::FramePixels::Cpu(got),
                ..
            } => assert_eq!(got[0], 11),
            other => panic!("expected recovered frame, got: {other:?}"),
        }

        // PopupFrame coalescing also drops superseded buffers immediately.
        let rect = FrameRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        let popup_ev = |v: u8| CompositorEvent::PopupFrame {
            window_id: 42,
            width: 4,
            height: 4,
            logical_width: 4,
            logical_height: 4,
            geometry: rect,
            input_bounds: rect,
            opaque: FrameRect::NONE,
            bgra: vec![v; 64],
        };
        bus.publish(popup_ev(1));
        bus.publish(popup_ev(2));
        match sub.recv().await.unwrap() {
            CompositorEvent::PopupFrame {
                window_id: 42,
                bgra,
                ..
            } => assert_eq!(bgra[0], 2),
            other => panic!("expected coalesced popup frame, got: {other:?}"),
        }
    }
}
