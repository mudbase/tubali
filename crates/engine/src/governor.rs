//! The governor watches the machine and changes the expert cache while the engine runs:
//!
//! * when free memory drops below the reserve, or the kernel reports memory pressure
//!   (PSI), it gives cache slots back to the OS, so a database next to the model
//!   keeps its working set;
//! * when memory is plentiful again for a while, it grows the cache back to its budget;
//! * when the disk is under pressure, it slows prefetch reads down, and lets them
//!   speed up again when the pressure goes.

use crate::experts::ExpertCache;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;
use tubali_core::sys::{self, Resource};

#[derive(Clone, Debug)]
pub struct GovernorOptions {
    pub interval: Duration,
    /// Free memory to keep for other programs.
    pub reserve: u64,
    /// Memory pressure (PSI "some" avg10, percent) above which the cache shrinks.
    pub mem_pressure_high: f32,
    /// ... and below which it may grow again.
    pub mem_pressure_low: f32,
    /// I/O pressure above which prefetch is slowed.
    pub io_pressure_high: f32,
    pub io_pressure_low: f32,
    /// Never shrink below this many slots.
    pub min_slots: usize,
    /// Slowest prefetch rate the governor will set (bytes/s).
    pub min_prefetch_rate: u64,
}

impl Default for GovernorOptions {
    fn default() -> Self {
        GovernorOptions {
            interval: Duration::from_millis(500),
            reserve: 512 << 20,
            mem_pressure_high: 10.0,
            mem_pressure_low: 1.0,
            io_pressure_high: 30.0,
            io_pressure_low: 5.0,
            min_slots: 8,
            min_prefetch_rate: 16 << 20,
        }
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct GovernorStatus {
    pub available_bytes: u64,
    pub mem_pressure: f32,
    pub io_pressure: f32,
    pub slots_enabled: usize,
    pub prefetch_rate: u64,
    pub shrinks: u64,
    pub grows: u64,
    pub last_action: String,
}

pub struct Governor {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<GovernorStatus>>,
    handle: Option<JoinHandle<()>>,
}

impl Governor {
    pub fn start(cache: Arc<ExpertCache>, opts: GovernorOptions) -> Governor {
        let stop = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(GovernorStatus::default()));
        let (s2, st2) = (stop.clone(), status.clone());
        let handle =
            std::thread::Builder::new().name("tubali-governor".into()).spawn(move || run(cache, opts, s2, st2)).ok();
        Governor { stop, status, handle }
    }

    pub fn status(&self) -> GovernorStatus {
        self.status.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl Drop for Governor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn pressure(r: Resource) -> f32 {
    let machine = sys::psi(r).map(|p| p.some_avg10).unwrap_or(0.0);
    let cg = sys::cgroup_psi(r).map(|p| p.some_avg10).unwrap_or(0.0);
    machine.max(cg)
}

fn run(cache: Arc<ExpertCache>, o: GovernorOptions, stop: Arc<AtomicBool>, status: Arc<Mutex<GovernorStatus>>) {
    let total = cache.slots();
    let slot = cache.slot_bytes() as u64;
    let mut calm = 0u32;
    let mut io_calm = 0u32;
    let mut st = GovernorStatus::default();
    let (base_prefetch, io_rate) = cache.rates();
    let mut prefetch_rate = base_prefetch;
    while !stop.load(Ordering::SeqCst) {
        std::thread::sleep(o.interval);
        let avail = sys::available_memory();
        let mp = pressure(Resource::Memory);
        let ip = pressure(Resource::Io);
        let enabled = cache.enabled();
        st.available_bytes = avail;
        st.mem_pressure = mp;
        st.io_pressure = ip;
        if avail < o.reserve || mp > o.mem_pressure_high {
            calm = 0;
            let deficit = o.reserve.saturating_sub(avail);
            let by_deficit = ((deficit + slot - 1) / slot.max(1)) as usize;
            let cut = by_deficit.max(enabled / 8).max(1);
            let target = enabled.saturating_sub(cut).max(o.min_slots.min(total));
            if target < enabled {
                cache.set_enabled(target);
                st.shrinks += 1;
                st.last_action = format!(
                    "gave back {} slots ({} free, memory pressure {mp:.1}%)",
                    enabled - target,
                    crate::fmt_bytes(avail)
                );
            }
        } else if enabled < total && mp < o.mem_pressure_low && avail > o.reserve + 4 * slot {
            calm += 1;
            if calm >= 6 {
                let room = ((avail - o.reserve) / slot.max(1)) as usize / 2;
                let step = (total / 20).max(1).min(room.max(1));
                let target = (enabled + step).min(total);
                cache.set_enabled(target);
                st.grows += 1;
                st.last_action = format!("took back {} slots", target - enabled);
                calm = 3;
            }
        } else {
            calm = 0;
        }
        // Prefetch reads give way when the disk is busy.
        if ip > o.io_pressure_high {
            io_calm = 0;
            let measured = (cache.stats().bytes_read / 4).max(o.min_prefetch_rate);
            prefetch_rate = if prefetch_rate == 0 { measured } else { (prefetch_rate / 2).max(o.min_prefetch_rate) };
            cache.set_rates(prefetch_rate, io_rate);
            st.last_action =
                format!("slowed prefetch to {}/s (I/O pressure {ip:.1}%)", crate::fmt_bytes(prefetch_rate));
        } else if prefetch_rate != base_prefetch && ip < o.io_pressure_low {
            io_calm += 1;
            if io_calm >= 6 {
                prefetch_rate =
                    if base_prefetch == 0 && prefetch_rate >= 1 << 30 { 0 } else { prefetch_rate.saturating_mul(2) };
                if base_prefetch != 0 {
                    prefetch_rate = prefetch_rate.min(base_prefetch);
                }
                cache.set_rates(prefetch_rate, io_rate);
                io_calm = 3;
            }
        }
        st.slots_enabled = cache.enabled();
        st.prefetch_rate = prefetch_rate;
        *status.lock().unwrap_or_else(|e| e.into_inner()) = st.clone();
    }
}
