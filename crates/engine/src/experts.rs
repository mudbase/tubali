//! The expert cache: routed experts of a mixture-of-experts model live on disk and
//! are read into a fixed number of memory slots as the router asks for them.
//!
//! * The cache never holds more than its slots, so its memory has a hard ceiling.
//! * Reads bypass the page cache (O_DIRECT), so streaming a model does not push
//!   other programs' files (a database, say) out of memory.
//! * Reads run on their own threads at low I/O priority, optionally rate limited,
//!   while compute keeps going on experts that are already in memory. An expert's
//!   three matrices are read in parallel, and a few threads take only reads that
//!   compute is waiting for.
//! * Prefetch reads experts a predictor expects coming layers to want. A queued
//!   prefetch that compute starts waiting for moves to the front of the queue.
//! * The number of usable slots can shrink and grow while running, which is how
//!   the engine gives memory back when the machine comes under pressure.

use crate::weights::ExpertLayout;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tubali_core::aligned::AnonMap;
use tubali_core::quant::QMat;
use tubali_core::sys::{DirectFile, IoPriority, DIRECT_ALIGN};

const NONE: u32 = u32::MAX;

/// How the cache picks an expert to evict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Policy {
    /// Least recently used.
    Lru,
    /// Least frequently used (all-time count).
    Lfu,
    /// Combined recency and frequency: a use count that decays with a half-life.
    Crf,
}

impl std::str::FromStr for Policy {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "lru" => Ok(Policy::Lru),
            "lfu" => Ok(Policy::Lfu),
            "crf" => Ok(Policy::Crf),
            _ => Err(format!("unknown cache policy '{s}' (lru, lfu, crf)")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CacheOptions {
    pub slots: usize,
    pub io_threads: usize,
    /// Reader threads that only take reads compute is waiting for.
    pub demand_threads: usize,
    pub direct_io: bool,
    pub policy: Policy,
    pub io_priority: IoPriority,
    /// Prefetch reads allowed in flight at once.
    pub prefetch_inflight: usize,
    /// Byte rate allowed for prefetch reads (0 = unlimited).
    pub prefetch_rate: u64,
    /// Byte rate allowed for all reads, demand included (0 = unlimited).
    pub io_rate: u64,
    /// Half-life of the CRF use count, in tokens.
    pub crf_half_life: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Empty,
    Loading,
    Ready,
    Failed,
}

#[derive(Clone, Copy)]
struct Slot {
    key: u32,
    status: Status,
    pins: u32,
    last_use: u64,
    uses: u64,
    crf: f32,
    crf_time: u64,
    prefetched: bool,
    enabled: bool,
    disable_pending: bool,
    /// Parts of the expert still being read.
    parts_left: u8,
    part_failed: bool,
    /// The read in flight was started by prefetch.
    prefetch_read: bool,
    /// How many layers ahead the prefetch that loaded this slot looked.
    prefetch_dist: u8,
}

/// Prefetch counts are kept per distance ahead, up to this.
pub const MAX_DIST: usize = 8;

const PARTS: u8 = 3;

struct State {
    map: Vec<u32>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    clock: u64,
    token: u64,
    token_start_clock: u64,
    enabled: usize,
    prefetch_inflight: usize,
    /// Slots filled by prefetch that no forward pass has used yet.
    prefetch_unused: usize,
}

#[derive(Clone, Copy)]
struct Job {
    slot: u32,
    key: u32,
    part: u8,
    demand: bool,
}

#[derive(Default)]
struct Queue {
    demand: VecDeque<Job>,
    prefetch: VecDeque<Job>,
    shutdown: bool,
}

/// Counters, all cumulative.
#[derive(Default)]
pub struct Counters {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub inflight_hits: AtomicU64,
    pub evictions: AtomicU64,
    pub prefetch_issued: AtomicU64,
    pub prefetch_used: AtomicU64,
    pub prefetch_dropped: AtomicU64,
    pub bytes_read: AtomicU64,
    pub reads: AtomicU64,
    pub part_reads: AtomicU64,
    pub promoted: AtomicU64,
    pub prefetch_issued_by_dist: [AtomicU64; MAX_DIST],
    pub prefetch_used_by_dist: [AtomicU64; MAX_DIST],
    pub read_ns: AtomicU64,
    pub wait_ns: AtomicU64,
    pub throttle_ns: AtomicU64,
    pub failures: AtomicU64,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CacheStats {
    pub slots_total: usize,
    pub slots_enabled: usize,
    pub slots_filled: usize,
    pub slot_bytes: usize,
    pub direct_io: bool,
    pub policy: String,
    pub hits: u64,
    pub misses: u64,
    pub inflight_hits: u64,
    pub hit_rate: f64,
    pub evictions: u64,
    pub prefetch_issued: u64,
    pub prefetch_used: u64,
    pub prefetch_dropped: u64,
    pub bytes_read: u64,
    pub reads: u64,
    pub part_reads: u64,
    /// Prefetches moved to the front of the queue because compute needed them.
    pub promoted: u64,
    /// Prefetches started and used, by how many layers ahead they looked (index 0 = 1 layer).
    pub prefetch_by_distance: Vec<(u64, u64)>,
    pub read_seconds: f64,
    pub compute_wait_seconds: f64,
    pub throttle_seconds: f64,
    pub read_failures: u64,
}

/// Token bucket shared by the reader threads.
struct Limiter {
    rate: AtomicU64,
    state: Mutex<(f64, Instant)>,
}

impl Limiter {
    fn new(rate: u64) -> Limiter {
        Limiter { rate: AtomicU64::new(rate), state: Mutex::new((0.0, Instant::now())) }
    }
    /// Wait until `bytes` may be read. Returns the time spent waiting.
    fn take(&self, bytes: u64) -> Duration {
        let rate = self.rate.load(Ordering::Relaxed);
        if rate == 0 {
            return Duration::ZERO;
        }
        let wait = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            let burst = rate as f64 * 0.25;
            let elapsed = now.duration_since(st.1).as_secs_f64();
            st.0 = (st.0 + elapsed * rate as f64).min(burst);
            st.1 = now;
            st.0 -= bytes as f64;
            if st.0 < 0.0 {
                Duration::from_secs_f64(-st.0 / rate as f64)
            } else {
                Duration::ZERO
            }
        };
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        wait
    }
}

struct Inner {
    layouts: Vec<Option<ExpertLayout>>,
    n_expert: usize,
    slot_bytes: usize,
    part_off: [usize; 3],
    region: AnonMap,
    files: Vec<DirectFile>,
    st: Mutex<State>,
    ready: Condvar,
    queue: Mutex<Queue>,
    queue_cv: Condvar,
    policy: Policy,
    crf_half_life: f32,
    prefetch_inflight_max: usize,
    prefetch_limiter: Limiter,
    io_limiter: Limiter,
    counters: Counters,
    direct: bool,
    stopped: AtomicBool,
}

/// Pointers to one expert's three matrices, valid while the slot is pinned.
#[derive(Clone, Copy)]
pub struct ExpertView<'a> {
    pub gate: QMat<'a>,
    pub up: QMat<'a>,
    pub down: QMat<'a>,
}

pub struct ExpertCache {
    inner: Arc<Inner>,
    threads: Vec<JoinHandle<()>>,
}

fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

impl ExpertCache {
    /// Bytes one slot takes for these layouts.
    pub fn slot_bytes_for(layouts: &[Option<ExpertLayout>]) -> (usize, [usize; 3]) {
        let mut part = [0usize; 3];
        for l in layouts.iter().flatten() {
            for (i, p) in l.parts().iter().enumerate() {
                part[i] = part[i].max(align_up(p.bytes, DIRECT_ALIGN) + DIRECT_ALIGN);
            }
        }
        let offs = [0, part[0], part[0] + part[1]];
        (part.iter().sum(), offs)
    }

    pub fn new(
        layouts: Vec<Option<ExpertLayout>>,
        n_expert: usize,
        paths: &[std::path::PathBuf],
        opts: &CacheOptions,
    ) -> Result<ExpertCache> {
        if opts.slots == 0 {
            return Err(Error::Budget("the expert cache needs at least one slot".into()));
        }
        let (slot_bytes, part_off) = Self::slot_bytes_for(&layouts);
        let region = AnonMap::new(slot_bytes * opts.slots)?;
        let files = paths.iter().map(|p| DirectFile::open(p, opts.direct_io)).collect::<std::io::Result<Vec<_>>>()?;
        let direct = files.iter().all(|f| f.direct);
        let n_layer = layouts.len();
        let slot0 = Slot {
            key: NONE,
            status: Status::Empty,
            pins: 0,
            last_use: 0,
            uses: 0,
            crf: 0.0,
            crf_time: 0,
            prefetched: false,
            enabled: true,
            disable_pending: false,
            parts_left: 0,
            part_failed: false,
            prefetch_read: false,
            prefetch_dist: 0,
        };
        let st = State {
            map: vec![NONE; n_layer * n_expert],
            slots: vec![slot0; opts.slots],
            free: (0..opts.slots as u32).rev().collect(),
            clock: 0,
            token: 0,
            token_start_clock: 0,
            enabled: opts.slots,
            prefetch_inflight: 0,
            prefetch_unused: 0,
        };
        let inner = Arc::new(Inner {
            layouts,
            n_expert,
            slot_bytes,
            part_off,
            region,
            files,
            st: Mutex::new(st),
            ready: Condvar::new(),
            queue: Mutex::new(Queue::default()),
            queue_cv: Condvar::new(),
            policy: opts.policy,
            crf_half_life: opts.crf_half_life.max(1.0),
            prefetch_inflight_max: opts.prefetch_inflight,
            prefetch_limiter: Limiter::new(opts.prefetch_rate),
            io_limiter: Limiter::new(opts.io_rate),
            counters: Counters::default(),
            direct,
            stopped: AtomicBool::new(false),
        });
        let mut threads = Vec::new();
        let n_threads = opts.io_threads.max(1);
        let demand_only = opts.demand_threads.min(n_threads - 1);
        for i in 0..n_threads {
            let inn = inner.clone();
            let prio = opts.io_priority;
            let only_demand = i < demand_only;
            threads.push(
                std::thread::Builder::new()
                    .name(format!("tubali-io{i}"))
                    .spawn(move || {
                        if prio != IoPriority::Normal {
                            let _ = tubali_core::sys::set_thread_io_priority(prio);
                        }
                        reader_loop(&inn, only_demand)
                    })
                    .map_err(Error::Io)?,
            );
        }
        Ok(ExpertCache { inner, threads })
    }

    pub fn slot_bytes(&self) -> usize {
        self.inner.slot_bytes
    }
    pub fn slots(&self) -> usize {
        self.lock().slots.len()
    }
    pub fn direct_io(&self) -> bool {
        self.inner.direct
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Call once per forward step with the number of tokens it processed.
    pub fn advance(&self, tokens: u64) {
        let mut st = self.lock();
        st.token += tokens.max(1);
        st.token_start_clock = st.clock;
    }

    fn touch(inner: &Inner, st: &mut State, s: usize) {
        st.clock += 1;
        let clock = st.clock;
        let token = st.token;
        let slot = &mut st.slots[s];
        slot.last_use = clock;
        slot.uses += 1;
        let age = token.saturating_sub(slot.crf_time) as f32;
        slot.crf = slot.crf * (-age / inner.crf_half_life * std::f32::consts::LN_2).exp() + 1.0;
        slot.crf_time = token;
    }

    fn score(inner: &Inner, st: &State, s: &Slot) -> f64 {
        match inner.policy {
            Policy::Lru => s.last_use as f64,
            Policy::Lfu => s.uses as f64 * 1e6 + s.last_use as f64 * 1e-9,
            Policy::Crf => {
                let age = st.token.saturating_sub(s.crf_time) as f32;
                (s.crf * (-age / inner.crf_half_life * std::f32::consts::LN_2).exp()) as f64 + s.last_use as f64 * 1e-12
            }
        }
    }

    /// Pick a slot to reuse. An unused prefetch from an earlier token goes first; a
    /// prefetch made during this token goes last (a coming layer probably wants it, and
    /// its use count is still zero, so the policy alone would pick it first). Demand loads
    /// may evict anything unpinned and loaded; prefetches never evict experts used during
    /// this token or other fresh prefetches.
    fn victim(inner: &Inner, st: &State, demand: bool) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (i, s) in st.slots.iter().enumerate() {
            if !s.enabled || s.disable_pending || s.pins > 0 || !matches!(s.status, Status::Ready | Status::Failed) {
                continue;
            }
            let this_token = s.last_use > st.token_start_clock;
            let stale_prefetch = s.prefetched && !this_token;
            let fresh_prefetch = s.prefetched && this_token;
            if !demand && this_token {
                continue;
            }
            let sc = if stale_prefetch {
                -1.0
            } else if fresh_prefetch {
                f64::MAX
            } else {
                Self::score(inner, st, s)
            };
            if best.map_or(true, |(_, b)| sc < b) {
                best = Some((i, sc));
            }
        }
        best.map(|(i, _)| i)
    }

    fn take_slot(inner: &Inner, st: &mut State, demand: bool) -> Option<usize> {
        while let Some(s) = st.free.pop() {
            let s = s as usize;
            if st.slots[s].enabled && st.slots[s].status == Status::Empty {
                return Some(s);
            }
        }
        let v = Self::victim(inner, st, demand)?;
        let old = st.slots[v].key;
        if old != NONE {
            st.map[old as usize] = NONE;
            inner.counters.evictions.fetch_add(1, Ordering::Relaxed);
            if st.slots[v].prefetched {
                inner.counters.prefetch_dropped.fetch_add(1, Ordering::Relaxed);
                st.prefetch_unused = st.prefetch_unused.saturating_sub(1);
            }
        }
        st.slots[v].key = NONE;
        st.slots[v].status = Status::Empty;
        st.slots[v].prefetched = false;
        Some(v)
    }

    /// Queue the reads of one expert's parts.
    fn submit(&self, slot: u32, key: u32, demand: bool) {
        let mut q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        for part in 0..PARTS {
            let job = Job { slot, key, part, demand };
            if demand {
                q.demand.push_back(job);
            } else {
                q.prefetch.push_back(job);
            }
        }
        drop(q);
        self.inner.queue_cv.notify_all();
    }

    /// Move queued prefetch reads of `slot` to the front: compute is waiting for them.
    fn promote(&self, slot: u32) {
        let mut q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut moved = Vec::new();
        q.prefetch.retain(|j| {
            if j.slot == slot {
                moved.push(*j);
                false
            } else {
                true
            }
        });
        if moved.is_empty() {
            return;
        }
        for mut j in moved.into_iter().rev() {
            j.demand = true;
            q.demand.push_front(j);
        }
        drop(q);
        self.inner.counters.promoted.fetch_add(1, Ordering::Relaxed);
        self.inner.queue_cv.notify_all();
    }

    fn start_read(slot: &mut Slot, prefetch: bool) {
        slot.status = Status::Loading;
        slot.parts_left = PARTS;
        slot.part_failed = false;
        slot.prefetch_read = prefetch;
    }

    /// Pin expert `e` of `layer`, starting a read if it is not in memory.
    /// Returns `None` when every slot is pinned (the caller must release some first).
    pub fn acquire(&self, layer: usize, e: usize) -> Option<u32> {
        let inner = &*self.inner;
        let key = (layer * inner.n_expert + e) as u32;
        let mut st = self.lock();
        let cur = st.map[key as usize];
        if cur != NONE {
            let s = cur as usize;
            Self::touch(inner, &mut st, s);
            if st.slots[s].prefetched {
                st.prefetch_unused = st.prefetch_unused.saturating_sub(1);
            }
            let slot = &mut st.slots[s];
            slot.pins += 1;
            if slot.prefetched {
                slot.prefetched = false;
                inner.counters.prefetch_used.fetch_add(1, Ordering::Relaxed);
                let d = (slot.prefetch_dist as usize).clamp(1, MAX_DIST) - 1;
                inner.counters.prefetch_used_by_dist[d].fetch_add(1, Ordering::Relaxed);
            }
            if slot.status == Status::Loading {
                inner.counters.inflight_hits.fetch_add(1, Ordering::Relaxed);
                if slot.prefetch_read {
                    drop(st);
                    self.promote(cur);
                }
            } else if slot.status == Status::Failed {
                // retry a failed read
                inner.counters.misses.fetch_add(1, Ordering::Relaxed);
                Self::start_read(slot, false);
                drop(st);
                self.submit(cur, key, true);
            } else {
                inner.counters.hits.fetch_add(1, Ordering::Relaxed);
            }
            return Some(cur);
        }
        let s = Self::take_slot(inner, &mut st, true)?;
        inner.counters.misses.fetch_add(1, Ordering::Relaxed);
        st.map[key as usize] = s as u32;
        {
            let slot = &mut st.slots[s];
            slot.key = key;
            Self::start_read(slot, false);
            slot.pins = 1;
            slot.prefetched = false;
            slot.uses = 0;
            slot.crf = 0.0;
        }
        Self::touch(inner, &mut st, s);
        drop(st);
        self.submit(s as u32, key, true);
        Some(s as u32)
    }

    /// Start reading experts of `layer` that are likely to be needed soon, if there is room.
    /// `dist`: how many layers ahead of the current one `layer` is (for statistics).
    /// Returns the experts it started reading.
    pub fn prefetch(&self, layer: usize, experts: &[usize], dist: usize) -> Vec<usize> {
        let inner = &*self.inner;
        if inner.prefetch_inflight_max == 0 || layer >= inner.layouts.len() || inner.layouts[layer].is_none() {
            return Vec::new();
        }
        let mut started = Vec::new();
        let mut jobs = Vec::new();
        {
            let mut st = self.lock();
            for &e in experts {
                // Leave at least half the cache for experts that are actually asked for.
                if st.prefetch_inflight >= inner.prefetch_inflight_max || st.prefetch_unused * 2 >= st.enabled {
                    break;
                }
                let key = (layer * inner.n_expert + e) as u32;
                if st.map[key as usize] != NONE {
                    continue;
                }
                let Some(s) = Self::take_slot(inner, &mut st, false) else { break };
                st.map[key as usize] = s as u32;
                st.prefetch_inflight += 1;
                st.prefetch_unused += 1;
                let clock = st.clock;
                let token = st.token;
                let slot = &mut st.slots[s];
                slot.key = key;
                Self::start_read(slot, true);
                slot.pins = 0;
                slot.prefetched = true;
                slot.prefetch_dist = dist.clamp(1, MAX_DIST) as u8;
                slot.uses = 0;
                slot.crf = 0.0;
                slot.crf_time = token;
                slot.last_use = clock;
                inner.counters.prefetch_issued.fetch_add(1, Ordering::Relaxed);
                inner.counters.prefetch_issued_by_dist[dist.clamp(1, MAX_DIST) - 1].fetch_add(1, Ordering::Relaxed);
                jobs.push((s as u32, key));
                started.push(e);
            }
        }
        for (slot, key) in jobs {
            self.submit(slot, key, false);
        }
        started
    }

    /// Wait (up to `timeout`) until some in-flight read finishes, so a slot may become free.
    pub fn wait_progress(&self, timeout: Duration) {
        let st = self.lock();
        let loading = st.slots.iter().any(|s| s.status == Status::Loading);
        if loading {
            let _ = self.inner.ready.wait_timeout(st, timeout);
        }
    }

    pub fn is_ready(&self, slot: u32) -> bool {
        matches!(self.lock().slots[slot as usize].status, Status::Ready | Status::Failed)
    }

    /// Block until at least one of `slots` has finished loading; returns the indices
    /// (into `slots`) of all that have.
    pub fn wait_any(&self, slots: &[u32]) -> Result<Vec<usize>> {
        let t0 = Instant::now();
        let mut st = self.lock();
        loop {
            let mut done = Vec::new();
            for (i, &s) in slots.iter().enumerate() {
                match st.slots[s as usize].status {
                    Status::Ready => done.push(i),
                    Status::Failed => {
                        let key = st.slots[s as usize].key;
                        return Err(Error::Io(std::io::Error::other(format!(
                            "could not read expert {} of layer {}",
                            key as usize % self.inner.n_expert,
                            key as usize / self.inner.n_expert
                        ))));
                    }
                    _ => {}
                }
            }
            if !done.is_empty() {
                self.inner.counters.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                return Ok(done);
            }
            st = self.inner.ready.wait_timeout(st, Duration::from_millis(500)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// The expert held in a pinned, ready slot.
    pub fn view(&self, slot: u32, layer: usize) -> ExpertView<'_> {
        let inner = &*self.inner;
        let key = {
            let st = self.lock();
            debug_assert!(st.slots[slot as usize].pins > 0 && st.slots[slot as usize].status == Status::Ready);
            st.slots[slot as usize].key as usize
        };
        let e = key % inner.n_expert;
        let lay = inner.layouts[layer].as_ref().expect("layer has experts");
        let base = slot as usize * inner.slot_bytes;
        let parts = lay.parts();
        let mk = |i: usize| {
            let p = parts[i];
            let inside = (p.offset_of(e) % DIRECT_ALIGN as u64) as usize;
            // SAFETY: the slot region holds this part (sized in slot_bytes_for) and is
            // not written while the slot is pinned and ready.
            let data = unsafe {
                std::slice::from_raw_parts(inner.region.as_ptr().add(base + inner.part_off[i] + inside), p.bytes)
            };
            QMat { ty: p.ty, rows: p.rows, cols: p.cols, data, packed: false }
        };
        ExpertView { gate: mk(0), up: mk(1), down: mk(2) }
    }

    pub fn release(&self, slot: u32) {
        let mut st = self.lock();
        let s = &mut st.slots[slot as usize];
        s.pins = s.pins.saturating_sub(1);
        if s.pins == 0 && s.disable_pending && s.status != Status::Loading {
            self.disable_now(&mut st, slot as usize);
        }
    }

    fn disable_now(&self, st: &mut State, s: usize) {
        if st.slots[s].prefetched {
            st.prefetch_unused = st.prefetch_unused.saturating_sub(1);
        }
        let key = st.slots[s].key;
        if key != NONE {
            st.map[key as usize] = NONE;
        }
        let slot = &mut st.slots[s];
        slot.key = NONE;
        slot.status = Status::Empty;
        slot.enabled = false;
        slot.disable_pending = false;
        slot.prefetched = false;
        self.inner.region.release(s * self.inner.slot_bytes, self.inner.slot_bytes);
    }

    /// Change how many slots may be used. Shrinking frees the memory of the slots
    /// given up (at once if idle, otherwise as soon as they are released).
    pub fn set_enabled(&self, n: usize) -> usize {
        let mut st = self.lock();
        let total = st.slots.len();
        let n = n.clamp(1, total);
        if n < st.enabled {
            for s in n..total {
                if !st.slots[s].enabled {
                    continue;
                }
                let idle = st.slots[s].pins == 0 && st.slots[s].status != Status::Loading;
                if idle {
                    self.disable_now(&mut st, s);
                } else {
                    st.slots[s].disable_pending = true;
                }
            }
            st.free.retain(|&s| (s as usize) < n);
        } else if n > st.enabled {
            for s in 0..n {
                let slot = &mut st.slots[s];
                slot.disable_pending = false;
                if !slot.enabled {
                    slot.enabled = true;
                    st.free.push(s as u32);
                }
            }
        }
        st.enabled = n;
        n
    }

    pub fn enabled(&self) -> usize {
        self.lock().enabled
    }

    /// Change the read rate limits at run time (0 = unlimited).
    pub fn set_rates(&self, prefetch_rate: u64, io_rate: u64) {
        self.inner.prefetch_limiter.rate.store(prefetch_rate, Ordering::Relaxed);
        self.inner.io_limiter.rate.store(io_rate, Ordering::Relaxed);
    }

    pub fn rates(&self) -> (u64, u64) {
        (self.inner.prefetch_limiter.rate.load(Ordering::Relaxed), self.inner.io_limiter.rate.load(Ordering::Relaxed))
    }

    /// Whether every usable slot holds an expert (or is being read into).
    pub fn is_full(&self) -> bool {
        let st = self.lock();
        !st.free.iter().any(|&s| st.slots[s as usize].enabled && st.slots[s as usize].status == Status::Empty)
    }

    /// For each expert of `layer`: whether it is in memory or being read.
    pub fn cached_mask(&self, layer: usize) -> Vec<bool> {
        let st = self.lock();
        let n = self.inner.n_expert;
        st.map[layer * n..(layer + 1) * n].iter().map(|&s| s != NONE).collect()
    }

    /// Experts of `layer` currently in memory (ready).
    pub fn resident(&self, layer: usize) -> Vec<usize> {
        let st = self.lock();
        let n = self.inner.n_expert;
        (0..n)
            .filter(|&e| {
                let s = st.map[layer * n + e];
                s != NONE && st.slots[s as usize].status == Status::Ready
            })
            .collect()
    }

    pub fn stats(&self) -> CacheStats {
        let c = &self.inner.counters;
        let st = self.lock();
        let hits = c.hits.load(Ordering::Relaxed);
        let misses = c.misses.load(Ordering::Relaxed);
        let inflight = c.inflight_hits.load(Ordering::Relaxed);
        CacheStats {
            slots_total: st.slots.len(),
            slots_enabled: st.enabled,
            slots_filled: st.slots.iter().filter(|s| s.status == Status::Ready).count(),
            slot_bytes: self.inner.slot_bytes,
            direct_io: self.inner.direct,
            policy: format!("{:?}", self.inner.policy).to_lowercase(),
            hits,
            misses,
            inflight_hits: inflight,
            hit_rate: if hits + misses + inflight > 0 {
                (hits + inflight) as f64 / (hits + misses + inflight) as f64
            } else {
                0.0
            },
            evictions: c.evictions.load(Ordering::Relaxed),
            prefetch_issued: c.prefetch_issued.load(Ordering::Relaxed),
            prefetch_used: c.prefetch_used.load(Ordering::Relaxed),
            prefetch_dropped: c.prefetch_dropped.load(Ordering::Relaxed),
            bytes_read: c.bytes_read.load(Ordering::Relaxed),
            reads: c.reads.load(Ordering::Relaxed),
            part_reads: c.part_reads.load(Ordering::Relaxed),
            promoted: c.promoted.load(Ordering::Relaxed),
            prefetch_by_distance: {
                let v: Vec<(u64, u64)> = (0..MAX_DIST)
                    .map(|d| {
                        (
                            c.prefetch_issued_by_dist[d].load(Ordering::Relaxed),
                            c.prefetch_used_by_dist[d].load(Ordering::Relaxed),
                        )
                    })
                    .collect();
                let n = v.iter().rposition(|x| x.0 > 0).map_or(0, |i| i + 1);
                v[..n].to_vec()
            },
            read_seconds: c.read_ns.load(Ordering::Relaxed) as f64 / 1e9,
            compute_wait_seconds: c.wait_ns.load(Ordering::Relaxed) as f64 / 1e9,
            throttle_seconds: c.throttle_ns.load(Ordering::Relaxed) as f64 / 1e9,
            read_failures: c.failures.load(Ordering::Relaxed),
        }
    }
}

fn read_part(inner: &Inner, job: Job) -> std::io::Result<u64> {
    let key = job.key as usize;
    let layer = key / inner.n_expert;
    let e = key % inner.n_expert;
    let lay = inner.layouts[layer].as_ref().expect("layer has experts");
    let i = job.part as usize;
    let p = lay.parts()[i];
    let base = job.slot as usize * inner.slot_bytes;
    let off = p.offset_of(e);
    let start = off / DIRECT_ALIGN as u64 * DIRECT_ALIGN as u64;
    let end = align_up((off + p.bytes as u64) as usize, DIRECT_ALIGN) as u64;
    let len = (end - start) as usize;
    // SAFETY: this slot is Loading, so only the reader of this part writes this range of it;
    // the region part holds `len` bytes (sized in slot_bytes_for).
    let dst = unsafe { std::slice::from_raw_parts_mut(inner.region.as_ptr().add(base + inner.part_off[i]), len) };
    let n = inner.files[p.file].read_at(dst, start)?;
    if (n as u64) < off + p.bytes as u64 - start {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "model file is shorter than expected"));
    }
    Ok(n as u64)
}

fn reader_loop(inner: &Inner, only_demand: bool) {
    loop {
        let job = {
            let mut q = inner.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(j) = q.demand.pop_front() {
                    break j;
                }
                if !only_demand {
                    if let Some(j) = q.prefetch.pop_front() {
                        break j;
                    }
                }
                q = inner.queue_cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let key = job.key as usize;
        let lay = inner.layouts[key / inner.n_expert].as_ref().expect("layer has experts");
        let bytes = lay.parts()[job.part as usize].bytes as u64;
        let mut throttle = inner.io_limiter.take(bytes);
        if !job.demand {
            throttle += inner.prefetch_limiter.take(bytes);
        }
        inner.counters.throttle_ns.fetch_add(throttle.as_nanos() as u64, Ordering::Relaxed);
        let t0 = Instant::now();
        let r = read_part(inner, job);
        inner.counters.read_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        inner.counters.part_reads.fetch_add(1, Ordering::Relaxed);
        let mut st = inner.st.lock().unwrap_or_else(|e| e.into_inner());
        let s = job.slot as usize;
        match r {
            Ok(n) => {
                inner.counters.bytes_read.fetch_add(n, Ordering::Relaxed);
            }
            Err(e) => {
                inner.counters.failures.fetch_add(1, Ordering::Relaxed);
                if !inner.stopped.load(Ordering::Relaxed) {
                    eprintln!("tubali: expert read failed: {e}");
                }
                st.slots[s].part_failed = true;
            }
        }
        st.slots[s].parts_left = st.slots[s].parts_left.saturating_sub(1);
        if st.slots[s].parts_left > 0 {
            continue;
        }
        // the whole expert is in
        let failed = st.slots[s].part_failed;
        st.slots[s].status = if failed { Status::Failed } else { Status::Ready };
        if !failed {
            inner.counters.reads.fetch_add(1, Ordering::Relaxed);
        }
        if st.slots[s].prefetch_read {
            st.slots[s].prefetch_read = false;
            st.prefetch_inflight = st.prefetch_inflight.saturating_sub(1);
        }
        if st.slots[s].disable_pending && st.slots[s].pins == 0 {
            if st.slots[s].prefetched {
                st.prefetch_unused = st.prefetch_unused.saturating_sub(1);
            }
            let k = st.slots[s].key;
            if k != NONE {
                st.map[k as usize] = NONE;
            }
            let slot = &mut st.slots[s];
            slot.key = NONE;
            slot.status = Status::Empty;
            slot.enabled = false;
            slot.disable_pending = false;
            slot.prefetched = false;
            inner.region.release(s * inner.slot_bytes, inner.slot_bytes);
        }
        drop(st);
        inner.ready.notify_all();
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        self.inner.stopped.store(true, Ordering::SeqCst);
        {
            let mut q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
        }
        self.inner.queue_cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
