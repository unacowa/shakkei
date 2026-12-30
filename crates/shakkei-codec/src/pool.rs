//! The worker threads of the codec. They know nothing of tiles: whoever has work cuts it into jobs.

/// Persistent worker pool shared by SmartTile parallel encode, decode, and post-filter stages.
/// Eliminates per-frame OS `clone()`/join overhead and keeps worker L1/L2 caches warm across
/// back-to-back stages within a frame. The calling thread participates in executing jobs.
pub(crate) fn par_run_scoped<'scope, F>(jobs: Vec<F>)
where
    F: FnOnce() + Send + 'scope,
{
    if jobs.is_empty() {
        return;
    }
    if jobs.len() == 1 {
        let mut iter = jobs.into_iter();
        if let Some(job) = iter.next() {
            job();
        }
        return;
    }
    codec_pool().run_scoped(jobs);
}

/// Return the number of total parallel threads (caller + persistent pool workers).
pub(crate) fn codec_pool_threads() -> usize {
    codec_pool().total_threads
}

/// Partition `0..total` into up to `max_parts` contiguous, maximally balanced `[start, end)` ranges.
/// For example, `split_balanced(19, 6)` yields 6 ranges of lengths `4, 3, 3, 3, 3, 3` instead of
/// `4, 4, 4, 4, 3` (which would leave one core idle).
pub(crate) fn split_balanced(total: usize, max_parts: usize) -> Vec<(usize, usize)> {
    let parts = max_parts.max(1).min(total);
    if parts == 0 {
        return Vec::new();
    }
    let base = total / parts;
    let rem = total % parts;
    let mut out = Vec::with_capacity(parts);
    let mut cur = 0usize;
    for i in 0..parts {
        let len = base + usize::from(i < rem);
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

type ErasedJob = Box<dyn FnOnce() + Send + 'static>;

struct PoolBatchState {
    remaining: std::sync::atomic::AtomicUsize,
    first_panic: std::sync::Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
}

struct PoolShared {
    queue: std::sync::Mutex<(
        std::collections::VecDeque<(ErasedJob, *const PoolBatchState)>,
        bool,
    )>,
    cv: std::sync::Condvar,
    /// Bumped on every job batch so workers can briefly spin before parking.
    epoch: std::sync::atomic::AtomicU64,
}

// SAFETY: the raw pointers in the queue are to a `PoolBatchState`, which any thread may use, on the
// stack of `run_scoped`. It waits there until all jobs of the batch are done.
unsafe impl Send for PoolShared {}
// SAFETY: as above.
unsafe impl Sync for PoolShared {}

struct CodecPool {
    shared: std::sync::Arc<PoolShared>,
    total_threads: usize,
}

fn codec_pool() -> &'static CodecPool {
    static POOL: std::sync::OnceLock<CodecPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let total_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(1);
        let shared = std::sync::Arc::new(PoolShared {
            queue: std::sync::Mutex::new((std::collections::VecDeque::new(), false)),
            cv: std::sync::Condvar::new(),
            epoch: std::sync::atomic::AtomicU64::new(0),
        });
        for i in 0..total_threads.saturating_sub(1) {
            let sh = std::sync::Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("shakkei-codec-{i}"))
                .spawn(move || worker_loop(sh));
        }
        CodecPool {
            shared,
            total_threads,
        }
    })
}

fn execute_erased_job(job: ErasedJob, batch_ptr: *const PoolBatchState) {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    // SAFETY: `batch_ptr` stays valid until the caller sees `remaining == 0`.
    let batch = unsafe { &*batch_ptr };
    if let Err(payload) = res {
        if let Ok(mut guard) = batch.first_panic.lock() {
            if guard.is_none() {
                *guard = Some(payload);
            }
        }
    }
    batch
        .remaining
        .fetch_sub(1, std::sync::atomic::Ordering::Release);
}

fn worker_loop(shared: std::sync::Arc<PoolShared>) {
    use std::sync::atomic::Ordering;
    loop {
        let task = {
            let mut guard = match shared.queue.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            if let Some(t) = guard.0.pop_front() {
                Some(t)
            } else {
                drop(guard);
                // Short spin avoids futex sleep/wake latency between back-to-back codec stages.
                let seen = shared.epoch.load(Ordering::Acquire);
                let mut woke = false;
                for _ in 0..400 {
                    std::hint::spin_loop();
                    if shared.epoch.load(Ordering::Acquire) != seen {
                        woke = true;
                        break;
                    }
                }
                let mut guard = match shared.queue.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if woke {
                    guard.0.pop_front()
                } else {
                    while guard.0.is_empty() && !guard.1 {
                        guard = match shared.cv.wait(guard) {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                    }
                    if guard.1 && guard.0.is_empty() {
                        return;
                    }
                    guard.0.pop_front()
                }
            }
        };
        if let Some((job, batch_ptr)) = task {
            execute_erased_job(job, batch_ptr);
        }
    }
}

impl CodecPool {
    fn run_scoped<'scope, F>(&self, jobs: Vec<F>)
    where
        F: FnOnce() + Send + 'scope,
    {
        use std::sync::atomic::Ordering;
        let total = jobs.len();
        if total == 0 {
            return;
        }
        if self.total_threads <= 1 || total == 1 {
            for job in jobs {
                job();
            }
            return;
        }

        let batch = PoolBatchState {
            remaining: std::sync::atomic::AtomicUsize::new(total),
            first_panic: std::sync::Mutex::new(None),
        };
        let batch_ptr: *const PoolBatchState = &batch;

        let mut iter = jobs.into_iter();
        // Caller takes the first job so it runs immediately while workers pick up the rest.
        let caller_job = iter.next().unwrap();

        {
            let mut guard = self.shared.queue.lock().unwrap();
            for job in iter {
                let boxed: Box<dyn FnOnce() + Send + 'scope> = Box::new(job);
                // SAFETY: `run_scoped` waits until `batch.remaining == 0` (every job finished)
                // before returning, so no reference inside `'scope` can outlive this call.
                let erased: ErasedJob = unsafe { std::mem::transmute(boxed) };
                guard.0.push_back((erased, batch_ptr));
            }
        }
        self.shared.epoch.fetch_add(1, Ordering::Release);
        self.shared.cv.notify_all();

        // Execute caller's job directly.
        execute_erased_job(
            // SAFETY: caller runs synchronously within `'scope`.
            unsafe {
                std::mem::transmute::<Box<dyn FnOnce() + Send + 'scope>, ErasedJob>(Box::new(
                    caller_job,
                ))
            },
            batch_ptr,
        );

        // Help drain any remaining queued jobs before spinning for in-flight workers.
        loop {
            let next = {
                let mut guard = self.shared.queue.lock().unwrap();
                guard.0.pop_front()
            };
            if let Some((job, ptr)) = next {
                execute_erased_job(job, ptr);
            } else {
                break;
            }
        }

        while batch.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if let Some(payload) = batch.first_panic.into_inner().unwrap_or(None) {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_balanced_distributes_remainder_evenly() {
        assert_eq!(
            split_balanced(19, 6),
            vec![(0, 4), (4, 7), (7, 10), (10, 13), (13, 16), (16, 19)]
        );
        assert_eq!(split_balanced(3, 6), vec![(0, 1), (1, 2), (2, 3)]);
        assert_eq!(split_balanced(0, 4), Vec::<(usize, usize)>::new());
    }
}
