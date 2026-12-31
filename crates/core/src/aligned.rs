//! Aligned heap buffers and anonymous mappings whose pages can be handed back to the OS.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;

/// A zeroed, aligned, fixed-size heap buffer.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize, align: usize) -> AlignedBuf {
        let layout = Layout::from_size_align(len.max(1), align).expect("bad layout");
        // SAFETY: layout has non-zero size.
        let p = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(p).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        AlignedBuf { ptr, len, layout }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: allocated and zeroed for len bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: allocated for len bytes and uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
    /// View as f32 (the buffer must be 4-aligned, which every caller guarantees).
    pub fn as_f32(&self) -> &[f32] {
        assert_eq!(self.ptr.as_ptr() as usize % 4, 0);
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr() as *const f32, self.len / 4) }
    }
    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert_eq!(self.ptr.as_ptr() as usize % 4, 0);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr() as *mut f32, self.len / 4) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

/// A private anonymous mapping. Pages are only committed when touched, and
/// [`AnonMap::release`] returns a range's physical memory to the OS at once.
///
/// On non-unix platforms (Windows), this falls back to a plain heap allocation.
/// The `release` and `advise_huge` calls become no-ops in that case.
#[cfg(unix)]
pub struct AnonMap {
    ptr: NonNull<u8>,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for AnonMap {}
#[cfg(unix)]
unsafe impl Sync for AnonMap {}

#[cfg(unix)]
impl AnonMap {
    pub fn new(len: usize) -> std::io::Result<AnonMap> {
        let len = len.max(1);
        // SAFETY: plain anonymous private mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(AnonMap { ptr: NonNull::new(p as *mut u8).unwrap(), len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    /// Give the physical pages of `[off, off+len)` back to the OS. The range reads as zeros afterwards.
    pub fn release(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        assert!(off + len <= self.len);
        let page = crate::sys::page_size();
        let start = (off + page - 1) / page * page;
        let end = (off + len) / page * page;
        if end > start {
            // SAFETY: inside our own mapping.
            unsafe {
                libc::madvise(self.ptr.as_ptr().add(start) as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
            }
        }
    }
    /// Ask for transparent huge pages on the whole mapping (best effort, Linux only).
    pub fn advise_huge(&self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(self.ptr.as_ptr() as *mut libc::c_void, self.len, libc::MADV_HUGEPAGE);
        }
    }
}

#[cfg(unix)]
impl Drop for AnonMap {
    fn drop(&mut self) {
        // SAFETY: mapped in `new` with this length.
        unsafe {
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
        }
    }
}

/// Windows fallback: `AnonMap` backed by a heap allocation. `release` and `advise_huge` are no-ops.
#[cfg(not(unix))]
pub struct AnonMap {
    buf: AlignedBuf,
    len: usize,
}

#[cfg(not(unix))]
unsafe impl Send for AnonMap {}
#[cfg(not(unix))]
unsafe impl Sync for AnonMap {}

#[cfg(not(unix))]
impl AnonMap {
    pub fn new(len: usize) -> std::io::Result<AnonMap> {
        let len = len.max(1);
        let buf = AlignedBuf::new(len, crate::sys::page_size());
        Ok(AnonMap { buf, len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.buf.as_ptr() as *mut u8
    }
    /// No-op on Windows: heap memory cannot be returned to the OS page by page.
    pub fn release(&self, _off: usize, _len: usize) {}
    /// No-op on Windows: transparent huge pages are a Linux kernel feature.
    pub fn advise_huge(&self) {}
}

/// A zeroed f32 buffer aligned to 64 bytes (a cache line), used as a slice. Matrix products
/// write whole cache lines of it past the caches when it is large.
pub struct F32Buf {
    buf: AlignedBuf,
    len: usize,
}

impl F32Buf {
    pub fn zeroed(len: usize) -> F32Buf {
        F32Buf { buf: AlignedBuf::new(len * 4, 64), len }
    }
}

impl Default for F32Buf {
    fn default() -> Self {
        F32Buf::zeroed(0)
    }
}

impl std::ops::Deref for F32Buf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: allocated zeroed for len f32s, 64-aligned.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const f32, self.len) }
    }
}

impl std::ops::DerefMut for F32Buf {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above, uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut f32, self.len) }
    }
}
