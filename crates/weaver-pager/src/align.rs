use std::alloc::{alloc_zeroed, dealloc, Layout};

/// O_DIRECT requires the buffer, offset and length to agree with the device's
/// logical block size. 4096 is safe on every drive that reports 512e and costs
/// nothing (blobs are MiB-sized anyway).
pub const BLOCK_ALIGN: usize = 4096;

/// Heap buffer with a guaranteed alignment.
///
/// The pager's slots must be aligned because `O_DIRECT` refuses unaligned
/// buffers (EINVAL) and because a future `cudaHostRegister`/DMA path needs page
/// alignment. Owning the `Layout` keeps deallocation correct.
pub struct AlignedBuf {
    ptr: *mut u8,
    layout: Layout,
    /// From `mmap` (see [`AlignedBuf::lazy`]), so `Drop` unmaps it.
    mapped: bool,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn mmap(addr: *mut core::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
}

impl AlignedBuf {
    /// Allocate `len` zeroed bytes at `BLOCK_ALIGN`.
    pub fn new(len: usize) -> Self {
        Self::with_align(len, BLOCK_ALIGN)
    }

    pub fn with_align(len: usize, align: usize) -> Self {
        assert!(len > 0, "zero-length buffer");
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        let layout = Layout::from_size_align(len, align).expect("invalid layout");
        // SAFETY: layout is non-zero sized and valid.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned allocation of {len} bytes failed");
        Self { ptr, layout, mapped: false }
    }

    /// `len` zeroed bytes whose pages become resident only when first written.
    ///
    /// [`AlignedBuf::new`] goes through `alloc_zeroed`, which for a page-aligned
    /// layout is `posix_memalign` plus an explicit memset: every page is touched
    /// at once. For a multi-GiB arena that is the whole size taken from the
    /// machine before a single byte is used (a 7.25 GiB RAM tier did exactly that
    /// and starved a 100k-token prefill). An anonymous mapping is zero-filled by
    /// the kernel on first touch instead. Elsewhere this is `new`.
    pub fn lazy(len: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            assert!(len > 0, "zero-length buffer");
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            const MAP_PRIVATE: i32 = 2;
            const MAP_ANONYMOUS: i32 = 0x20;
            const MAP_NORESERVE: i32 = 0x4000;
            // SAFETY: a fresh anonymous private mapping; no address hint, no fd.
            let p = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if p as isize != -1 && !p.is_null() {
                let layout = Layout::from_size_align(len, BLOCK_ALIGN).expect("invalid layout");
                return Self { ptr: p as *mut u8, layout, mapped: true };
            }
        }
        Self::new(len)
    }

    /// Give the pages under `off..off + len` back to the OS; they read as zero
    /// afterwards and are committed again only when written. `off` and `len` are
    /// rounded inward to whole pages. Only a [`AlignedBuf::lazy`] mapping can
    /// release memory; for anything else this does nothing and returns `false`.
    pub fn discard(&self, off: usize, len: usize) -> bool {
        assert!(off.saturating_add(len) <= self.len(), "discard past the end");
        #[cfg(target_os = "linux")]
        if self.mapped {
            const PAGE: usize = 4096;
            const MADV_DONTNEED: i32 = 4;
            let start = (self.ptr as usize + off).next_multiple_of(PAGE);
            let end = (self.ptr as usize + off + len) / PAGE * PAGE;
            if end <= start {
                return true;
            }
            // SAFETY: a page-aligned range inside our own private anonymous mapping.
            return unsafe { madvise(start as *mut core::ffi::c_void, end - start, MADV_DONTNEED) } == 0;
        }
        false
    }

    /// Fault in `off..off + len` now (`MADV_POPULATE_WRITE`, Linux 5.14+), so a
    /// later write lands on memory that is already mapped. Pages already present
    /// are left as they are. Returns `false` if the kernel refused or this is not
    /// a lazy mapping; callers treat it as a hint.
    pub fn populate(&self, off: usize, len: usize) -> bool {
        populate_range(self.ptr as usize + off, len.min(self.len().saturating_sub(off)), self.mapped)
    }

    pub fn len(&self) -> usize {
        self.layout.size()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.size() == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn is_aligned(&self, align: usize) -> bool {
        (self.ptr as usize) % align == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for layout.size() bytes for the lifetime of &self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    /// View the first `n` f32 values of the buffer.
    ///
    /// Used by the expert pager: a blob is f32 weights written on this machine,
    /// so it is already in native order. Every f32 bit pattern is a valid f32
    /// (including NaN), and `BLOCK_ALIGN` is a multiple of 4, so the cast is
    /// sound; it is only the *interpretation* of the bytes that the caller
    /// promises is f32 data.
    pub fn as_f32_slice(&self, n: usize) -> &[f32] {
        assert!(n * 4 <= self.layout.size(), "f32 view exceeds buffer");
        assert!(self.is_aligned(4), "buffer not 4-byte aligned");
        // SAFETY: n*4 bytes are in bounds, alignment checked above.
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, n) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and &mut self guarantees exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

/// [`AlignedBuf::populate`] on a raw range, for a helper thread that holds only
/// the address. The caller keeps the mapping alive for the duration.
pub fn populate_range(addr: usize, len: usize, mapped: bool) -> bool {
    #[cfg(target_os = "linux")]
    if mapped && len > 0 {
        const MADV_POPULATE_WRITE: i32 = 23;
        let start = addr / 4096 * 4096;
        let end = (addr + len).next_multiple_of(4096);
        // SAFETY: a range inside a live private anonymous mapping; populating
        // faults pages in without changing the contents of present ones.
        return unsafe { madvise(start as *mut core::ffi::c_void, end - start, MADV_POPULATE_WRITE) } == 0;
    }
    let _ = (addr, len, mapped);
    false
}

impl AlignedBuf {
    /// Whether this buffer is a lazy mapping (see [`AlignedBuf::lazy`]).
    pub fn is_mapped(&self) -> bool {
        self.mapped
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mapped {
            // SAFETY: ptr/len are exactly the mapping `lazy` created.
            unsafe { munmap(self.ptr as *mut core::ffi::c_void, self.layout.size()) };
            return;
        }
        // SAFETY: ptr came from alloc_zeroed with exactly this layout.
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

// SAFETY: the buffer owns its memory outright and has no interior aliasing.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_page_aligned() {
        for len in [512, 4096, 1 << 20, (1 << 20) + 333] {
            let b = AlignedBuf::new(len);
            assert!(b.is_aligned(BLOCK_ALIGN), "len {len} not aligned");
            assert_eq!(b.len(), len);
            assert!(b.as_slice().iter().all(|&x| x == 0), "not zeroed");
        }
    }

    #[test]
    fn a_lazy_buffer_is_zeroed_aligned_and_not_resident_until_written() {
        let len = 256 << 20;
        let rss = || {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
                .unwrap_or(0)
                * 1024
        };
        let before = rss();
        let mut b = AlignedBuf::lazy(len);
        assert!(b.is_aligned(BLOCK_ALIGN));
        assert_eq!(b.len(), len);
        if cfg!(target_os = "linux") {
            assert!(rss() < before + (64 << 20), "lazy buffer was committed up front");
        }
        b.as_mut_slice()[len - 1] = 7;
        assert_eq!(b.as_slice()[0], 0);
        assert_eq!(b.as_slice()[len - 1], 7);
    }

    #[test]
    fn discard_returns_lazy_pages_to_the_os() {
        let len = 128 << 20;
        let mut b = AlignedBuf::lazy(len);
        b.as_mut_slice().iter_mut().step_by(4096).for_each(|x| *x = 1);
        if cfg!(target_os = "linux") {
            assert!(b.discard(0, len));
            assert!(b.as_slice().iter().step_by(4096).all(|&x| x == 0), "discarded pages must read as zero");
        }
        // Populate commits pages without changing their contents.
        b.as_mut_slice()[5] = 9;
        if cfg!(target_os = "linux") {
            assert!(b.populate(0, len));
            assert_eq!(b.as_slice()[5], 9);
        }
        // A heap buffer cannot release memory and says so.
        assert!(!AlignedBuf::new(8192).discard(0, 8192));
    }

    #[test]
    fn mutable_view_writes_through() {
        let mut b = AlignedBuf::new(4096);
        b.as_mut_slice()[10] = 0xAB;
        assert_eq!(b.as_slice()[10], 0xAB);
    }
}
