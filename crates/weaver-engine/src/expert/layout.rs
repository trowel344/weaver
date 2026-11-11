//! The geometry of one expert's packed weights.
//!
//! Two numbers describe an expert on the wire, and they are not the same
//! number: the payload is the weights, the stride is where the container puts
//! them. `O_DIRECT` refuses I/O that is not block-aligned, so the stride is the
//! payload rounded up to 512 bytes. Real expert payloads are already
//! 512-aligned (34.6 MB for DeepSeek-V2-Lite), so the padding only ever shows
//! up in tiny test checkpoints — but padding is the correct container rule
//! either way, and a reader that confuses the two reads a blob whose payload
//! starts at the wrong offset and gets finite garbage.

/// Bytes of actual payload per expert.
pub fn packed_bytes(hidden: usize, inter: usize) -> usize {
    (3 * hidden * inter) * 4
}

/// Blob stride: the payload rounded up to the device block size.
///
/// `O_DIRECT` refuses non-block-aligned I/O. Real expert payloads are already
/// 512-aligned (34.6 MB for DeepSeek-V2-Lite), so this only pads tiny test
/// checkpoints — but padding is the correct container rule either way.
pub fn blob_bytes(hidden: usize, inter: usize) -> usize {
    (packed_bytes(hidden, inter) + 511) & !511
}
