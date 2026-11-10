use std::hint::black_box;

use crate::align::AlignedBuf;

/// The stage that consumes a filled slot.
///
/// In the real engine this is "issue `cudaMemcpyAsync` on a stream and wait on
/// the event", or directly "run the grouped GEMM on this expert". For v0.1 the
/// copy variant models the PCIe stage with a real memcpy, which on this box
/// runs at roughly H2D speed (10.5 GB/s measured), so its cost is real rather
/// than simulated.
pub trait Sink: Send {
    fn consume(&mut self, buf: &AlignedBuf, bytes: usize);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkKind {
    /// Reads the slot and drops it — measures the storage stage alone.
    Discard,
    /// Memcpy into a separate "device" buffer — models the PCIe stage.
    Copy,
}

impl SinkKind {
    pub fn make(&self, bytes: usize) -> Box<dyn Sink> {
        match self {
            SinkKind::Discard => Box::new(DiscardSink),
            SinkKind::Copy => Box::new(CopySink::new(bytes)),
        }
    }
}

/// Storage-only consumer.
pub struct DiscardSink;

impl Sink for DiscardSink {
    fn consume(&mut self, _buf: &AlignedBuf, _bytes: usize) {
        // Nothing to free: the slot is reused by the ring.
    }
}

/// Models the host→device stage with a memcpy into a second buffer.
///
/// A 2 MiB `copy_from_slice` is a genuine 2 MiB of memory traffic, so a serial
/// read→copy chain pays real copy time and exhibits the harmonic-mean loss that
/// `bench/pipeline.cu` measured on the GPU.
pub struct CopySink {
    dst: AlignedBuf,
    checksum: u8,
}

impl CopySink {
    pub fn new(bytes: usize) -> Self {
        Self {
            dst: AlignedBuf::new(bytes),
            checksum: 0,
        }
    }

    pub fn checksum(&self) -> u8 {
        self.checksum
    }
}

impl Sink for CopySink {
    fn consume(&mut self, buf: &AlignedBuf, bytes: usize) {
        let n = bytes.min(self.dst.len()).min(buf.len());
        if n == 0 {
            return;
        }
        self.dst.as_mut_slice()[..n].copy_from_slice(&buf.as_slice()[..n]);
        // Keep the destination live so the copy cannot be elided.
        let last = black_box(self.dst.as_slice()[n - 1]);
        self.checksum ^= last;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_sink_copies_bytes() {
        let mut src = AlignedBuf::new(4096);
        src.as_mut_slice()[4095] = 0x42;
        let mut sink = CopySink::new(4096);
        sink.consume(&src, 4096);
        assert_eq!(sink.dst.as_slice()[4095], 0x42);
        assert_eq!(sink.checksum(), 0x42);
    }

    #[test]
    fn discard_accepts_any_slot() {
        let src = AlignedBuf::new(4096);
        let mut sink = SinkKind::Discard.make(4096);
        sink.consume(&src, 4096);
    }
}
