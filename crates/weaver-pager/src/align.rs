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
        Self { ptr, layout }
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

impl Drop for AlignedBuf {
    fn drop(&mut self) {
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
    fn mutable_view_writes_through() {
        let mut b = AlignedBuf::new(4096);
        b.as_mut_slice()[10] = 0xAB;
        assert_eq!(b.as_slice()[10], 0xAB);
    }
}
