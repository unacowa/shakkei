//! The newest picture between the thread that takes them and the one that encodes them, for
//! cameras and screens. While the network is busy, pictures are left out instead of queued.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};

/// Pictures sent that the server has not confirmed. More wait here, where a newer one can still
/// take their place, instead of in the network's buffers.
const MAX_IN_FLIGHT: usize = 4;

pub(crate) struct Slot<T> {
    pub(crate) newest: Option<T>,
    pub(crate) in_flight: VecDeque<u64>,
    /// The last one that was sent, if it can be again.
    pub(crate) last: Option<T>,
    /// The next picture must stand on its own.
    pub(crate) refresh: bool,
    /// There is nobody to send to.
    pub(crate) paused: bool,
    pub(crate) closed: bool,
}

pub(crate) struct Newest<T> {
    slot: Mutex<Slot<T>>,
    changed: Condvar,
}

impl<T> Default for Newest<T> {
    fn default() -> Self {
        let slot = Slot {
            newest: None,
            in_flight: VecDeque::new(),
            last: None,
            refresh: false,
            paused: false,
            closed: false,
        };
        Self {
            slot: Mutex::new(slot),
            changed: Condvar::new(),
        }
    }
}

impl<T> Newest<T> {
    pub(crate) fn change<R>(&self, change: impl FnOnce(&mut Slot<T>) -> R) -> R {
        let changed = change(&mut self.slot.lock().unwrap_or_else(PoisonError::into_inner));
        self.changed.notify_one();
        changed
    }

    /// The server got the picture of `pts_ns`, and those before it.
    pub(crate) fn arrived(&self, pts_ns: u64) {
        self.change(|slot| slot.in_flight.retain(|&sent| sent > pts_ns));
    }

    /// The server could not decode a picture: make the next one stand on its own. That is the last
    /// one again if it is there, as a newer one may never come.
    pub(crate) fn refresh(&self) {
        self.change(|slot| {
            slot.refresh = true;
            slot.newest = slot.newest.take().or_else(|| slot.last.take());
        });
    }

    /// `picture` of `pts_ns` is on its way, and can be sent again.
    pub(crate) fn sent(&self, picture: T, pts_ns: u64) {
        self.change(|slot| {
            slot.in_flight.push_back(pts_ns);
            if slot.refresh && slot.newest.is_none() {
                slot.newest = Some(picture);
            } else {
                slot.last = Some(picture);
            }
        });
    }

    /// Whose memory serves a picture that will be the newest next.
    pub(crate) fn spare(&self) -> Option<T> {
        self.change(|slot| slot.last.take())
    }

    /// The next picture to encode, and whether it must stand on its own. `None` once closed.
    pub(crate) fn next(&self) -> Option<(T, bool)> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if slot.closed {
                return None;
            }
            if slot.in_flight.len() < MAX_IN_FLIGHT && !slot.paused {
                if let Some(newest) = slot.newest.take() {
                    return Some((newest, std::mem::take(&mut slot.refresh)));
                }
            }
            slot = self
                .changed
                .wait(slot)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_newer_picture_takes_the_place_of_one_that_waits() {
        let newest = Newest::default();
        let take = |pts: u64| newest.change(|slot| slot.newest = Some(pts));
        for pts in 0..MAX_IN_FLIGHT as u64 {
            take(pts);
            assert_eq!(newest.next().unwrap().0, pts);
            newest.change(|slot| slot.in_flight.push_back(pts));
        }
        let waits_until = |change: &dyn Fn()| {
            std::thread::scope(|scope| {
                let next = scope.spawn(|| newest.next().unwrap());
                std::thread::sleep(Duration::from_millis(50));
                assert!(!next.is_finished());
                change();
                next.join().unwrap()
            })
        };
        // The network is busy, and pictures go on coming.
        take(10);
        take(11);
        assert_eq!(waits_until(&|| newest.arrived(0)), (11, false));

        // The server went away, and is back.
        newest.change(|slot| slot.paused = true);
        take(12);
        let back = || {
            newest.change(|slot| {
                slot.in_flight.clear();
                (slot.paused, slot.refresh) = (false, true);
            });
        };
        assert_eq!(waits_until(&back), (12, true));
        newest.change(|slot| slot.closed = true);
        assert!(newest.next().is_none());
    }

    #[test]
    fn the_last_picture_is_sent_again_if_it_was_lost() {
        let newest = Newest::default();
        newest.change(|slot| slot.newest = Some('a'));
        assert_eq!(newest.next(), Some(('a', false)));
        newest.sent('a', 1);
        newest.refresh();
        assert_eq!(newest.next(), Some(('a', true)));
        // Lost while it was still being encoded.
        newest.refresh();
        newest.sent('a', 2);
        assert_eq!(newest.next(), Some(('a', true)));
        newest.sent('a', 3);
        // Unless there is a newer one.
        newest.change(|slot| slot.newest = Some('b'));
        newest.refresh();
        assert_eq!(newest.next(), Some(('b', true)));
    }
}
