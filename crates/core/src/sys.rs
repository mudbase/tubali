//! System helpers: memory figures, pressure stall information (Linux PSI),
//! cgroup limits, resident set size, thread priorities and direct I/O.
//!
//! Everything here degrades gracefully: on a kernel or container without a
//! given file, the function returns `None` instead of failing.  Functions that
//! have no equivalent on the current platform are no-ops or return defaults.

use std::fs;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

pub fn page_size() -> usize {
    use std::sync::OnceLock;
    static P: OnceLock<usize> = OnceLock::new();
    *P.get_or_init(|| {
        #[cfg(unix)]
        // SAFETY: sysconf is always safe to call.
        return unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }.max(4096);
        // Windows and other platforms: 4096 is correct for all current targets.
        #[cfg(not(unix))]
        4096
    })
}

/// Figures from `/proc/meminfo`, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
    pub free: u64,
    pub cached: u64,
    pub swap_total: u64,
    pub swap_free: u64,
}

pub fn mem_info() -> Option<MemInfo> {
    #[cfg(target_os = "linux")]
    {
        let s = fs::read_to_string("/proc/meminfo").ok()?;
        let mut m = MemInfo::default();
        for line in s.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
            let v: u64 = v.parse().unwrap_or(0) * 1024;
            match k {
                "MemTotal:" => m.total = v,
                "MemAvailable:" => m.available = v,
                "MemFree:" => m.free = v,
                "Cached:" => m.cached = v,
                "SwapTotal:" => m.swap_total = v,
                "SwapFree:" => m.swap_free = v,
                _ => {}
            }
        }
        return Some(m);
    }
    // macOS and Windows: not implemented yet; callers degrade gracefully on None.
    #[cfg(not(target_os = "linux"))]
    None
}

/// One line pair of a PSI file: the share of time some (or all) tasks were stalled.
#[derive(Clone, Copy, Debug, Default)]
pub struct Psi {
    pub some_avg10: f32,
    pub some_avg60: f32,
    pub some_total_us: u64,
    pub full_avg10: f32,
    pub full_total_us: u64,
}

fn parse_psi(s: &str) -> Option<Psi> {
    let mut p = Psi::default();
    let mut seen = false;
    for line in s.lines() {
        let mut it = line.split_whitespace();
        let kind = it.next()?;
        for field in it {
            let (k, v) = field.split_once('=')?;
            match (kind, k) {
                ("some", "avg10") => p.some_avg10 = v.parse().ok()?,
                ("some", "avg60") => p.some_avg60 = v.parse().ok()?,
                ("some", "total") => p.some_total_us = v.parse().ok()?,
                ("full", "avg10") => p.full_avg10 = v.parse().ok()?,
                ("full", "total") => p.full_total_us = v.parse().ok()?,
                _ => {}
            }
        }
        seen = true;
    }
    seen.then_some(p)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resource {
    Memory,
    Io,
    Cpu,
}

impl Resource {
    fn name(self) -> &'static str {
        match self {
            Resource::Memory => "memory",
            Resource::Io => "io",
            Resource::Cpu => "cpu",
        }
    }
}

/// Machine-wide pressure for a resource.
pub fn psi(res: Resource) -> Option<Psi> {
    parse_psi(&fs::read_to_string(format!("/proc/pressure/{}", res.name())).ok()?)
}

/// Pressure inside this process's cgroup (cgroup v2 only).
pub fn cgroup_psi(res: Resource) -> Option<Psi> {
    let dir = cgroup_v2_dir()?;
    parse_psi(&fs::read_to_string(dir.join(format!("{}.pressure", res.name()))).ok()?)
}

fn cgroup_v2_dir() -> Option<PathBuf> {
    let s = fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            let p = Path::new("/sys/fs/cgroup").join(rest.trim_start_matches('/'));
            if p.join("memory.current").exists() || p.join("memory.max").exists() {
                return Some(p);
            }
        }
    }
    None
}

fn cgroup_v1_memory_dir() -> Option<PathBuf> {
    let s = fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in s.lines() {
        let mut parts = line.splitn(3, ':');
        let (_, ctrls, path) = (parts.next()?, parts.next()?, parts.next()?);
        if ctrls.split(',').any(|c| c == "memory") {
            let p = Path::new("/sys/fs/cgroup/memory").join(path.trim_start_matches('/'));
            if p.join("memory.limit_in_bytes").exists() {
                return Some(p);
            }
            let root = Path::new("/sys/fs/cgroup/memory");
            if root.join("memory.limit_in_bytes").exists() {
                return Some(root.to_path_buf());
            }
        }
    }
    None
}

/// The memory limit and current usage of this process's cgroup, if it has a limit.
#[derive(Clone, Copy, Debug)]
pub struct CgroupMemory {
    pub limit: u64,
    pub usage: u64,
}

/// A value from a cgroup `memory.stat` file.
fn memory_stat(dir: &Path, key: &str) -> Option<u64> {
    let s = fs::read_to_string(dir.join("memory.stat")).ok()?;
    s.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next()? == key).then(|| it.next()?.parse().ok()).flatten()
    })
}

/// `usage` leaves out file cache the kernel can drop at once (inactive file pages),
/// the way `docker stats` and Kubernetes count a container's working set.
pub fn cgroup_memory() -> Option<CgroupMemory> {
    let read = |p: PathBuf| fs::read_to_string(p).ok().map(|s| s.trim().to_string());
    if let Some(dir) = cgroup_v2_dir() {
        let max = read(dir.join("memory.max"))?;
        let current: u64 = read(dir.join("memory.current"))?.parse().ok()?;
        if max == "max" {
            return None;
        }
        let inactive = memory_stat(&dir, "inactive_file").unwrap_or(0);
        return Some(CgroupMemory { limit: max.parse().ok()?, usage: current.saturating_sub(inactive) });
    }
    let dir = cgroup_v1_memory_dir()?;
    let limit: u64 = read(dir.join("memory.limit_in_bytes"))?.parse().ok()?;
    let usage: u64 = read(dir.join("memory.usage_in_bytes"))?.parse().ok()?;
    if limit >= 1 << 60 {
        return None;
    }
    let inactive = memory_stat(&dir, "total_inactive_file").or_else(|| memory_stat(&dir, "inactive_file")).unwrap_or(0);
    Some(CgroupMemory { limit, usage: usage.saturating_sub(inactive) })
}

/// Memory this process can still take before the machine or its cgroup runs short.
pub fn available_memory() -> u64 {
    let machine = mem_info().map(|m| m.available).unwrap_or(u64::MAX);
    let cg = cgroup_memory().map(|c| c.limit.saturating_sub(c.usage)).unwrap_or(u64::MAX);
    machine.min(cg)
}

/// Resident memory of this process, from `/proc/self/status`, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rss {
    pub rss: u64,
    pub anon: u64,
    pub file: u64,
    pub peak: u64,
}

pub fn self_rss() -> Rss {
    let mut r = Rss::default();
    #[cfg(target_os = "linux")]
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
            let v: u64 = v.parse().unwrap_or(0) * 1024;
            match k {
                "VmRSS:" => r.rss = v,
                "RssAnon:" => r.anon = v,
                "RssFile:" => r.file = v,
                "VmHWM:" => r.peak = v,
                _ => {}
            }
        }
    }
    // macOS and Windows: RSS not read; callers treat zero as "unknown".
    r
}

/// Cumulative bytes this process has read from storage. Returns `None` on
/// platforms that do not expose this counter (macOS, Windows).
pub fn self_read_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let s = fs::read_to_string("/proc/self/io").ok()?;
        return s.lines().find_map(|l| l.strip_prefix("read_bytes:").and_then(|v| v.trim().parse().ok()));
    }
    #[cfg(not(target_os = "linux"))]
    None
}

pub fn gettid() -> i32 {
    #[cfg(target_os = "linux")]
    // SAFETY: gettid never fails.
    return unsafe { libc::syscall(libc::SYS_gettid) as i32 };
    #[cfg(target_os = "macos")]
    // SAFETY: pthread_self is always valid.
    return unsafe { libc::pthread_self() as i32 };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    0
}

/// I/O scheduling class for the calling thread. Only honoured by the BFQ scheduler
/// (and CFQ on old kernels); harmless elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoPriority {
    Normal,
    /// Best effort, lowest level.
    Low,
    /// Only served when the disk is otherwise idle.
    Idle,
}

pub fn set_thread_io_priority(p: IoPriority) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        const IOPRIO_WHO_PROCESS: libc::c_int = 1;
        const CLASS_SHIFT: u32 = 13;
        let value: libc::c_int = match p {
            IoPriority::Normal => (2 << CLASS_SHIFT) | 4,
            IoPriority::Low => (2 << CLASS_SHIFT) | 7,
            IoPriority::Idle => 3 << CLASS_SHIFT,
        };
        // SAFETY: ioprio_set on the calling thread.
        let r = unsafe { libc::syscall(libc::SYS_ioprio_set, IOPRIO_WHO_PROCESS, gettid(), value) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        return Ok(());
    }
    // macOS and Windows: no equivalent; ignore silently.
    let _ = p;
    Ok(())
}

/// Lower the CPU priority of the calling thread (nice applies per thread on Linux).
pub fn set_thread_nice(nice: i32) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: setpriority on our own thread id.
        let r = unsafe { libc::setpriority(libc::PRIO_PROCESS, gettid() as libc::id_t, nice) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        return Ok(());
    }
    // macOS applies nice to the whole process; Windows has SetThreadPriority.
    // Both are skipped for now; compute threads still work, just unscheduled.
    let _ = nice;
    Ok(())
}

/// Mark the calling thread as batch work: the scheduler favours interactive tasks over it.
pub fn set_thread_sched_batch() -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let param = libc::sched_param { sched_priority: 0 };
        // SAFETY: valid policy and parameter for the calling thread.
        let r = unsafe { libc::sched_setscheduler(0, libc::SCHED_BATCH, &param) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        return Ok(());
    }
    // macOS and Windows: no SCHED_BATCH; skip silently.
    Ok(())
}

/// A file opened for reads that bypass the page cache when the filesystem allows it.
pub struct DirectFile {
    file: fs::File,
    pub direct: bool,
    pub path: PathBuf,
}

/// Alignment that O_DIRECT reads use for offsets, lengths and buffers.
pub const DIRECT_ALIGN: usize = 4096;

impl DirectFile {
    /// Open for reads that bypass the page cache when the filesystem allows it.
    ///
    /// Linux uses `O_DIRECT`. macOS uses `fcntl(F_NOCACHE)`. Windows always
    /// uses buffered reads for now (`FILE_FLAG_NO_BUFFERING` requires
    /// sector-aligned buffers and is left as a future improvement).
    pub fn open(path: &Path, try_direct: bool) -> io::Result<DirectFile> {
        if try_direct {
            #[cfg(target_os = "linux")]
            if let Ok(file) = fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
                let df = DirectFile { file, direct: true, path: path.to_path_buf() };
                // Probe: some filesystems accept the flag but fail every read.
                let mut probe = crate::aligned::AlignedBuf::new(DIRECT_ALIGN, DIRECT_ALIGN);
                if df.pread_raw(probe.as_mut_slice(), 0).is_ok() {
                    return Ok(df);
                }
            }
            #[cfg(target_os = "macos")]
            if let Ok(file) = fs::File::open(path) {
                // F_NOCACHE tells the kernel not to cache data for this fd.
                // SAFETY: standard fnctl call on a valid fd.
                let r = unsafe { libc::fcntl(AsRawFd::as_raw_fd(&file), libc::F_NOCACHE, 1) };
                if r == 0 {
                    return Ok(DirectFile { file, direct: true, path: path.to_path_buf() });
                }
            }
        }
        let file = fs::File::open(path)?;
        Ok(DirectFile { file, direct: false, path: path.to_path_buf() })
    }

    fn pread_raw(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        #[cfg(unix)]
        {
            let mut done = 0usize;
            while done < buf.len() {
                // SAFETY: buffer and length are valid; the fd is open.
                let r = unsafe {
                    libc::pread(
                        self.file.as_raw_fd(),
                        buf.as_mut_ptr().add(done) as *mut libc::c_void,
                        buf.len() - done,
                        (offset + done as u64) as libc::off_t,
                    )
                };
                if r < 0 {
                    let e = io::Error::last_os_error();
                    if e.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(e);
                }
                if r == 0 {
                    break; // end of file
                }
                done += r as usize;
            }
            return Ok(done);
        }
        // Windows: use seek_read from std::os::windows::fs::FileExt.
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut done = 0usize;
            while done < buf.len() {
                match self.file.seek_read(&mut buf[done..], offset + done as u64) {
                    Ok(0) => break,
                    Ok(n) => done += n,
                    Err(e) => return Err(e),
                }
            }
            return Ok(done);
        }
        #[cfg(not(any(unix, windows)))]
        {
            use io::{Read, Seek, SeekFrom};
            // Fallback: not thread-safe, but allows compilation on unusual targets.
            let _ = offset;
            let _ = buf;
            Err(io::Error::new(io::ErrorKind::Unsupported, "positioned reads not supported on this platform"))
        }
    }

    /// Read `buf.len()` bytes at `offset`. For direct files the offset, the length and
    /// the buffer address must all be multiples of [`DIRECT_ALIGN`]; a short read at
    /// the end of the file is allowed and the rest of the buffer is left as is.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        if self.direct {
            debug_assert_eq!(offset as usize % DIRECT_ALIGN, 0);
            debug_assert_eq!(buf.len() % DIRECT_ALIGN, 0);
            debug_assert_eq!(buf.as_ptr() as usize % DIRECT_ALIGN, 0);
        }
        let n = self.pread_raw(buf, offset)?;
        if !self.direct {
            // Keep the page cache for other programs: drop what we just read.
            #[cfg(target_os = "linux")]
            // SAFETY: plain advisory call on our fd.
            unsafe {
                libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    offset as libc::off_t,
                    n as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            // macOS: F_NOCACHE already prevents caching; no fadvise needed.
            // Windows: buffered reads for now.
        }
        Ok(n)
    }

    pub fn len(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    #[cfg(unix)]
    pub fn raw_fd(&self) -> i32 {
        self.file.as_raw_fd()
    }
}

/// Read an exact byte range into a fresh buffer, honouring direct I/O alignment.
/// Returns the buffer and the offset of the wanted bytes inside it.
pub fn read_range(f: &DirectFile, offset: u64, len: usize) -> io::Result<(crate::aligned::AlignedBuf, usize)> {
    let a = DIRECT_ALIGN as u64;
    let start = offset / a * a;
    let end = (offset + len as u64 + a - 1) / a * a;
    let mut buf = crate::aligned::AlignedBuf::new((end - start) as usize, DIRECT_ALIGN);
    let n = f.read_at(buf.as_mut_slice(), start)?;
    if (n as u64) < offset + len as u64 - start {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "file is shorter than expected"));
    }
    Ok((buf, (offset - start) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psi_parse() {
        let s = "some avg10=1.50 avg60=0.20 avg300=0.00 total=12345\nfull avg10=0.40 avg60=0.00 avg300=0.00 total=99\n";
        let p = parse_psi(s).unwrap();
        assert_eq!(p.some_avg10, 1.5);
        assert_eq!(p.some_total_us, 12345);
        assert_eq!(p.full_avg10, 0.4);
        assert_eq!(p.full_total_us, 99);
    }

    #[test]
    fn meminfo_and_rss() {
        // mem_info and self_rss are only implemented on Linux; on other platforms they
        // return None / zero, which is the documented behaviour. Skip the assertions
        // when the platform does not expose these counters.
        if let Some(m) = mem_info() {
            assert!(m.total > 0 && m.available <= m.total);
        }
        let r = self_rss();
        #[cfg(target_os = "linux")]
        assert!(r.rss > 0);
    }

    #[test]
    fn direct_read_matches_buffered() {
        let dir = std::env::temp_dir().join(format!("tubali-sys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("data.bin");
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        for direct in [true, false] {
            let f = DirectFile::open(&p, direct).unwrap();
            let (buf, off) = read_range(&f, 12345, 50_000).unwrap();
            assert_eq!(&buf.as_slice()[off..off + 50_000], &data[12345..62345]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
