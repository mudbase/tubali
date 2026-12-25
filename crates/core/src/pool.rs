//! A thread pool for short data-parallel loops.
//!
//! Decoding one token runs hundreds of small parallel loops (one per matrix), so the
//! cost of waking threads matters. Workers spin briefly after each loop, then sleep
//! on a condition variable, so an idle server does not burn CPU that a database
//! next to it could use. The number of threads taking part can be lowered at run
//! time when the machine is under CPU pressure.

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// Generation in the high 48 bits, number of participating workers in the low 16.
    state: AtomicU64,
    job: UnsafeCell<Option<Job>>,
    next: AtomicUsize,
    n_tasks: AtomicUsize,
    done: AtomicUsize,
    shutdown: AtomicBool,
    panicked: AtomicBool,
    sleep_lock: Mutex<()>,
    sleep_cv: Condvar,
    sleepers: AtomicUsize,
    spin_iters: u32,
}

// SAFETY: `job` is written only by the dispatching thread while no worker reads it
// (between generations), and read by workers only after an acquire load of `state`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// Options for [`ThreadPool::with_options`].
#[derive(Clone, Debug)]
pub struct PoolOptions {
    /// Total threads including the calling thread.
    pub threads: usize,
    /// How long a worker spins before sleeping, in loop iterations (about 10 ns each).
    pub spin_iters: u32,
    /// `nice` value for worker threads (0 leaves it unchanged).
    pub nice: i32,
    /// Run workers as SCHED_BATCH so interactive programs win the CPU.
    pub batch_sched: bool,
}

impl Default for PoolOptions {
    fn default() -> Self {
        PoolOptions { threads: default_threads(), spin_iters: 20_000, nice: 0, batch_sched: false }
    }
}

/// Physical cores visible to this process (falls back to logical CPUs).
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1)
}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    active: AtomicUsize,
    dispatch: Mutex<()>,
}

impl ThreadPool {
    pub fn new(threads: usize) -> ThreadPool {
        Self::with_options(PoolOptions { threads, ..Default::default() })
    }

    pub fn with_options(opts: PoolOptions) -> ThreadPool {
        let threads = opts.threads.clamp(1, 1024);
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            n_tasks: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            sleep_lock: Mutex::new(()),
            sleep_cv: Condvar::new(),
            sleepers: AtomicUsize::new(0),
            spin_iters: opts.spin_iters,
        });
        let mut workers = Vec::new();
        for id in 0..threads - 1 {
            let s = shared.clone();
            let nice = opts.nice;
            let batch = opts.batch_sched;
            workers.push(
                std::thread::Builder::new()
                    .name(format!("tubali-w{id}"))
                    .spawn(move || {
                        if nice != 0 {
                            let _ = crate::sys::set_thread_nice(nice);
                        }
                        if batch {
                            let _ = crate::sys::set_thread_sched_batch();
                        }
                        worker_loop(&s, id)
                    })
                    .expect("spawn worker"),
            );
        }
        ThreadPool { shared, workers, active: AtomicUsize::new(threads), dispatch: Mutex::new(()) }
    }

    /// Threads that can take part, including the caller.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Threads currently taking part (see [`ThreadPool::set_active`]).
    pub fn active(&self) -> usize {
        self.active.load(Ordering::Relaxed)
    }

    /// Use only `n` threads (including the caller) from the next loop on.
    pub fn set_active(&self, n: usize) {
        self.active.store(n.clamp(1, self.threads()), Ordering::Relaxed);
    }

    /// Run `f(i)` for every `i` in `0..n_tasks`, spread over the pool, and wait.
    pub fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_tasks == 0 {
            return;
        }
        let parts = (self.active().saturating_sub(1)).min(n_tasks - 1).min(self.workers.len());
        if parts == 0 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        let _guard = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        let s = &*self.shared;
        // SAFETY: no worker reads `job` until `state` changes below; erasing the
        // lifetime is sound because we wait for every participant before returning.
        unsafe {
            let job: Job = std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(f as *const _);
            *s.job.get() = Some(job);
        }
        s.n_tasks.store(n_tasks, Ordering::Relaxed);
        s.next.store(0, Ordering::Relaxed);
        s.done.store(0, Ordering::Relaxed);
        let gen = (s.state.load(Ordering::Relaxed) >> 16) + 1;
        s.state.store((gen << 16) | parts as u64, Ordering::SeqCst);
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = s.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            s.sleep_cv.notify_all();
        }
        // The caller works too.
        loop {
            let i = s.next.fetch_add(1, Ordering::Relaxed);
            if i >= n_tasks {
                break;
            }
            f(i);
        }
        let mut spins = 0u32;
        while s.done.load(Ordering::Acquire) < parts {
            if spins < 100_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        // SAFETY: every participant has finished.
        unsafe {
            *s.job.get() = None;
        }
        if s.panicked.swap(false, Ordering::SeqCst) {
            panic!("a task panicked in a worker thread");
        }
    }

    /// Split `0..n` into about `chunks` contiguous ranges and run `f(start, end)` on each.
    pub fn run_ranges(&self, n: usize, chunks: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        if n == 0 {
            return;
        }
        let chunks = chunks.clamp(1, n);
        let per = (n + chunks - 1) / chunks;
        let real = (n + per - 1) / per;
        self.run(real, &|c| {
            let a = c * per;
            let b = (a + per).min(n);
            f(a, b)
        });
    }
}

fn worker_loop(s: &Shared, id: usize) {
    let mut seen_gen = 0u64;
    loop {
        let mut spins = 0u32;
        let state = loop {
            let st = s.state.load(Ordering::Acquire);
            if st >> 16 != seen_gen {
                break st;
            }
            if s.shutdown.load(Ordering::Relaxed) {
                return;
            }
            if spins < s.spin_iters {
                std::hint::spin_loop();
                spins += 1;
                continue;
            }
            let g = s.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            s.sleepers.fetch_add(1, Ordering::SeqCst);
            let st2 = s.state.load(Ordering::SeqCst);
            if st2 >> 16 == seen_gen && !s.shutdown.load(Ordering::SeqCst) {
                let _g = s.sleep_cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            s.sleepers.fetch_sub(1, Ordering::SeqCst);
            spins = 0;
        };
        seen_gen = state >> 16;
        let parts = (state & 0xffff) as usize;
        if id >= parts {
            continue;
        }
        // SAFETY: published before `state` with release ordering, kept alive by the caller.
        let job = unsafe { (*s.job.get()).expect("job published") };
        let n = s.n_tasks.load(Ordering::Relaxed);
        let r = catch_unwind(AssertUnwindSafe(|| loop {
            let i = s.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            // SAFETY: see above.
            unsafe { (*job)(i) };
        }));
        if r.is_err() {
            s.panicked.store(true, Ordering::SeqCst);
        }
        s.done.fetch_add(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.sleep_cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// A raw pointer that may be shared between pool tasks writing disjoint ranges.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub fn new(p: *mut T) -> Self {
        SyncPtr(p)
    }
    /// # Safety
    /// The caller must make sure no other task touches the same element.
    #[inline(always)]
    pub unsafe fn add(self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn runs_every_task_once() {
        let pool = ThreadPool::new(4);
        for n in [0usize, 1, 2, 3, 7, 100, 1000] {
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn many_short_loops_and_sleep() {
        let pool = ThreadPool::with_options(PoolOptions { threads: 3, spin_iters: 10, ..Default::default() });
        let total = AtomicU64::new(0);
        for round in 0..2000 {
            pool.run(5, &|i| {
                total.fetch_add(i as u64 + 1, Ordering::Relaxed);
            });
            if round % 500 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        assert_eq!(total.load(Ordering::Relaxed), 2000 * 15);
    }

    #[test]
    fn active_threads_can_shrink() {
        let pool = ThreadPool::new(4);
        pool.set_active(1);
        let total = AtomicU64::new(0);
        pool.run(10, &|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 10);
        pool.set_active(4);
        pool.run(10, &|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 20);
    }

    #[test]
    fn ranges_cover_everything() {
        let pool = ThreadPool::new(3);
        let hits: Vec<AtomicU64> = (0..997).map(|_| AtomicU64::new(0)).collect();
        pool.run_ranges(997, 8, &|a, b| {
            for h in &hits[a..b] {
                h.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }
}
