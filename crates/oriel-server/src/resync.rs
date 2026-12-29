//! Bringing a client up to date from a snapshot, without losing what happens meanwhile.
//!
//! A client that connects, or that fell behind, is sent a snapshot of the session. Between
//! asking for the snapshot and the marker that says where in the stream of events it was
//! taken, the events still come by. What becomes of each is decided by its
//! [`Replay`](crate::compositor::Replay).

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

use std::collections::HashMap;

use oriel_proto::WindowId;

use crate::compositor::{CompositorEvent, Replay};
use crate::damage::FrameDamage;

/// What to do with an event that came by.
#[derive(Debug)]
pub(crate) enum Step {
    /// Send it on.
    Forward(CompositorEvent),
    /// Nothing yet.
    Wait,
    /// The awaited snapshot was taken here: hand it to [`Resync::finish`].
    Snapshot,
}

#[derive(Debug, Default)]
pub(crate) struct Resync {
    /// The snapshot that was asked for, until its marker comes by.
    awaited: Option<u64>,
    /// Requests that came by meanwhile, in order.
    requests: Vec<CompositorEvent>,
    /// The newest picture of each window (`false`) and popup (`true`) that came by meanwhile.
    pictures: HashMap<(bool, WindowId), CompositorEvent>,
}

impl Resync {
    /// Snapshot `sync_id` was asked for; one asked for earlier is given up.
    pub(crate) fn await_snapshot(&mut self, sync_id: u64) {
        self.awaited = Some(sync_id);
        // The new snapshot is taken after every picture seen so far.
        self.pictures.clear();
    }

    pub(crate) fn take(&mut self, event: CompositorEvent) -> Step {
        let Some(awaited) = self.awaited else {
            return Step::Forward(event);
        };
        match event.replay() {
            Replay::Marker(sync_id) if sync_id == awaited => {
                self.awaited = None;
                return Step::Snapshot;
            }
            Replay::Marker(_) | Replay::State => {}
            Replay::Picture { popup, window_id } => {
                self.pictures.insert((popup, window_id), event);
            }
            Replay::Request => self.requests.push(event),
        }
        Step::Wait
    }

    /// The events to send for `snapshot`, and after them the requests that waited for it.
    pub(crate) fn finish(
        &mut self,
        mut snapshot: Vec<CompositorEvent>,
    ) -> (Vec<CompositorEvent>, Vec<CompositorEvent>) {
        // A picture that came by is the snapshot's or a later one put in its place where
        // it waited to be read, and is then the only copy. One of a window the snapshot
        // does not name is of a window that is gone.
        for event in &mut snapshot {
            let Replay::Picture { popup, window_id } = event.replay() else {
                continue;
            };
            if let Some(mut newer) = self.pictures.remove(&(popup, window_id)) {
                if let CompositorEvent::FrameCommitted { damage, .. } = &mut newer {
                    *damage = FrameDamage::Full;
                }
                *event = newer;
            }
        }
        self.pictures.clear();
        (snapshot, std::mem::take(&mut self.requests))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(window_id: WindowId) -> CompositorEvent {
        CompositorEvent::StartMove { window_id }
    }

    fn state(window_id: WindowId) -> CompositorEvent {
        CompositorEvent::SetDecorationMode {
            window_id,
            server_side: true,
        }
    }

    fn marker(sync_id: u64) -> CompositorEvent {
        CompositorEvent::SnapshotTaken { sync_id }
    }

    /// What `resync` sends on for `events`, with `snapshot` once its marker comes by.
    fn run(
        resync: &mut Resync,
        events: Vec<CompositorEvent>,
        snapshot: &[CompositorEvent],
    ) -> Vec<String> {
        let mut sent = Vec::new();
        for event in events {
            match resync.take(event) {
                Step::Forward(event) => sent.push(format!("{event:?}")),
                Step::Wait => {}
                Step::Snapshot => {
                    let (snapshot, requests) = resync.finish(snapshot.to_vec());
                    sent.extend(snapshot.iter().chain(&requests).map(|e| format!("{e:?}")));
                }
            }
        }
        sent
    }

    fn shown(events: &[CompositorEvent]) -> Vec<String> {
        events.iter().map(|e| format!("{e:?}")).collect()
    }

    #[test]
    fn without_a_snapshot_awaited_everything_is_sent_on() {
        let mut resync = Resync::default();
        let events = vec![state(1), request(1), marker(3)];
        assert_eq!(run(&mut resync, events.clone(), &[]), shown(&events));
    }

    /// Requests of every kind, not only window activation, used to be dropped while a
    /// snapshot was awaited: at every connection, and whenever a client fell behind.
    #[test]
    fn requests_wait_for_the_snapshot_and_state_is_left_to_it() {
        let mut resync = Resync::default();
        resync.await_snapshot(7);
        let requests = [
            request(1),
            CompositorEvent::SetMinimized { window_id: 1 },
            CompositorEvent::ShowWindowMenu {
                window_id: 2,
                x: 1,
                y: 2,
            },
            CompositorEvent::DragFinished { offer_id: 9 },
            CompositorEvent::ActivateWindow {
                window_id: 2,
                activation_token: "token".into(),
            },
        ];
        let mut events = vec![state(1), marker(6)];
        events.extend(requests.iter().cloned());
        events.extend([state(2), marker(7), state(3), request(3)]);
        let snapshot = [state(1), state(2)];
        let mut expected = snapshot.to_vec();
        expected.extend(requests);
        expected.extend([state(3), request(3)]);
        assert_eq!(run(&mut resync, events, &snapshot), shown(&expected));
    }

    #[test]
    fn requests_are_kept_when_another_snapshot_is_asked_for() {
        let mut resync = Resync::default();
        resync.await_snapshot(1);
        assert!(matches!(resync.take(request(1)), Step::Wait));
        resync.await_snapshot(2);
        let sent = run(
            &mut resync,
            vec![marker(1), request(2), marker(2)],
            &[state(1)],
        );
        assert_eq!(sent, shown(&[state(1), request(1), request(2)]));
    }
}
