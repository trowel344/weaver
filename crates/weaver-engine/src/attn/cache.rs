//! The per-layer cache, and the epoch that identifies what it holds.
//!
//! Every attention layer keeps its own flat arrays, and the layer index is
//! the only thing that keeps them apart. That is fine for keys and values, but
//! the device KV mirror appends by *length* — and a promoted record can be a
//! different conversation of exactly the same length, so the mirror would
//! happily serve another conversation's keys.
//!
//! Hence the epoch: a counter bumped whenever a layer's cache is created or
//! reset, and part of the mirror's key. Length alone cannot invalidate the
//! mirror; length plus epoch can.
//!
//! # The width
//!
//! The cache is the only thing in the engine that scales with the context: at
//! 32k it is 6.00 GiB for the 30B, which is half the box. So its width is a
//! property of the *cache* and not of the model — the same checkpoint runs
//! with a narrow cache at a long context and a wide one at a short one, and the
//! arbiter picks the widest that fits.
//!
//! [`KvWidth`] is that property: `f32` (four bytes an element), `f16` (two
//! bytes, ten mantissa bits) or `bf16` (two bytes, seven mantissa bits, the
//! exponent range of `f32`). A [`KvBuf`] holds one buffer at one width — a
//! `Vec<f32>`, or a `Vec<u16>` of bits — and its `len()` counts *elements*,
//! not bytes, so the code that indexes into the cache does not care which
//! width it is looking at.
//!
//! `conv` and `state` stay f32 whatever the width: they are the
//! GatedDeltaNet recurrence, whose size does not depend on the context at all.

use crate::math;

/// Length at which a decode row goes to the card instead of the host scan.
///
/// Below it the scan is a few hundred microseconds and a launch plus two copies
/// costs more than it saves; the host path is also the reference the device path
/// is checked against. A2's decode (64-token prompt, 128 steps) stays under this
/// and is therefore untouched by the device path.
pub const ATTN_GPU_MIN: usize = 512;

/// The width of a KV cache's per-position buffers.
///
/// The width is a property of the cache, not of the model: the same checkpoint
/// runs narrow at a long context and wide at a short one.
///
/// `f16` has ten mantissa bits against `bf16`'s seven, and both are two bytes.
/// `f16` is what every KV-cache implementation uses (llama.cpp, vLLM,
/// exllamav2); `bf16` is what the host weights already use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvWidth {
    /// Four bytes an element: what the cache was before it had a width.
    #[default]
    F32,
    /// Two bytes an element, IEEE binary16: ten mantissa bits.
    F16,
    /// Two bytes an element, bfloat16: seven mantissa bits.
    BF16,
}

impl KvWidth {
    /// Every width, widest first: the order a caller should try them in,
    /// because the widest one that fits is the most accurate one.
    pub const WIDEST_FIRST: [KvWidth; 3] = [KvWidth::F32, KvWidth::F16, KvWidth::BF16];

    /// Bytes one element occupies.
    pub fn bytes(self) -> usize {
        match self {
            KvWidth::F32 => 4,
            KvWidth::F16 | KvWidth::BF16 => 2,
        }
    }

    /// The name the width is written under in a config, a file or a message.
    pub fn name(self) -> &'static str {
        match self {
            KvWidth::F32 => "f32",
            KvWidth::F16 => "f16",
            KvWidth::BF16 => "bf16",
        }
    }

    /// The width a name stands for, if it stands for one.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(KvWidth::F32),
            "f16" => Some(KvWidth::F16),
            "bf16" => Some(KvWidth::BF16),
            _ => None,
        }
    }
}

/// One KV buffer, at one width.
///
/// The width rides with the data rather than beside it: a `Vec<f32>` for
/// [`KvWidth::F32`], a `Vec<u16>` of bits for the two half-width formats. A
/// separate width tag next to a `Vec<f32>` would be a lie the cache could tell
/// — the tag would say `f16` while the bytes were still four wide — and the
/// whole point of the width is that the bytes are what the tag says.
///
/// `len()` counts elements, not bytes: one `u16` is one element, as one `f32`
/// is. So the code that indexes into the cache — the scan, the tier, the
/// tests — reads the same at every width.
#[derive(Clone, Debug, PartialEq)]
pub enum KvBuf {
    /// Exact f32: what the cache held before it had a width.
    F32(Vec<f32>),
    /// Half width, IEEE binary16.
    F16(Vec<u16>),
    /// Half width, bfloat16.
    BF16(Vec<u16>),
}

impl Default for KvBuf {
    /// An empty `f32` buffer: the width a cache has before it is told
    /// otherwise.
    fn default() -> Self {
        KvBuf::F32(Vec::new())
    }
}

impl FromIterator<f32> for KvBuf {
    /// Collects into an `f32` buffer: the width a buffer has before it is told
    /// otherwise.
    fn from_iter<T: IntoIterator<Item = f32>>(iter: T) -> Self {
        KvBuf::F32(iter.into_iter().collect())
    }
}

impl std::ops::Index<std::ops::Range<usize>> for KvBuf {
    type Output = [f32];

    /// Indexing a narrow buffer is a mistake, and says so.
    ///
    /// A narrow buffer holds bits, not `f32`s, so there is nothing to hand
    /// back: the caller wants a row it should have asked the reader for. The
    /// panic names the way out rather than returning something wrong.
    fn index(&self, r: std::ops::Range<usize>) -> &[f32] {
        match self {
            KvBuf::F32(v) => &v[r],
            _ => panic!(
                "a {} cache cannot be indexed as f32; widen it with a reader",
                self.width().name()
            ),
        }
    }
}

impl KvBuf {
    /// An empty buffer at `width`.
    pub fn new(width: KvWidth) -> Self {
        match width {
            KvWidth::F32 => KvBuf::F32(Vec::new()),
            KvWidth::F16 => KvBuf::F16(Vec::new()),
            KvWidth::BF16 => KvBuf::BF16(Vec::new()),
        }
    }

    /// The width this buffer is stored at.
    pub fn width(&self) -> KvWidth {
        match self {
            KvBuf::F32(_) => KvWidth::F32,
            KvBuf::F16(_) => KvWidth::F16,
            KvBuf::BF16(_) => KvWidth::BF16,
        }
    }

    /// Elements in the buffer.
    pub fn len(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.len(),
            KvBuf::F16(v) | KvBuf::BF16(v) => v.len(),
        }
    }

    /// Whether the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes the buffer occupies.
    pub fn bytes(&self) -> usize {
        self.len() * self.width().bytes()
    }

    /// Drop every element, keeping the width.
    pub fn clear(&mut self) {
        match self {
            KvBuf::F32(v) => v.clear(),
            KvBuf::F16(v) | KvBuf::BF16(v) => v.clear(),
        }
    }

    /// Append one element, narrowed to the buffer's width.
    pub fn push_f32(&mut self, x: f32) {
        match self {
            KvBuf::F32(v) => v.push(x),
            KvBuf::F16(v) => v.push(math::f32_to_f16(x)),
            KvBuf::BF16(v) => v.push(math::f32_to_bf16(x)),
        }
    }

    /// Append elements, narrowed to the buffer's width.
    pub fn extend_f32(&mut self, xs: &[f32]) {
        match self {
            KvBuf::F32(v) => v.extend_from_slice(xs),
            KvBuf::F16(v) => v.extend(xs.iter().map(|&x| math::f32_to_f16(x))),
            KvBuf::BF16(v) => v.extend(xs.iter().map(|&x| math::f32_to_bf16(x))),
        }
    }

    /// The elements as f32, when the buffer is already f32.
    ///
    /// `None` for a narrow buffer: there are no f32 there to hand out, and
    /// pretending otherwise would be how a narrow cache quietly costs four bytes
    /// an element again.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            KvBuf::F32(v) => Some(v),
            _ => None,
        }
    }

    /// The stored bits, when the buffer is narrow.
    pub fn as_bits(&self) -> Option<&[u16]> {
        match self {
            KvBuf::F32(_) => None,
            KvBuf::F16(v) | KvBuf::BF16(v) => Some(v),
        }
    }

    /// A reader over this buffer, at whatever width it is stored at.
    pub fn reader(&self) -> KvReader<'_> {
        KvReader::of(self)
    }
}

/// The KV rows an attention scan reads.
///
/// A scan reads one row of keys (or of values) at a time and then dots it
/// against every query head that shares it. A wide cache hands the row over as
/// it is; a narrow one widens the row into a scratch buffer first, so the
/// conversion is paid once per row and is amortized over the query heads that
/// read it — eight of them on the 30B.
///
/// The trait is what lets one copy of the scan's arithmetic read either: the
/// scan is generic over it, so the f32 path compiles to exactly the arithmetic
/// it had before the width existed.
pub trait KvRows {
    /// The `n` elements at `off`, as f32.
    ///
    /// A narrow cache widens them into `scratch`, which must have room for
    /// `n` elements; a wide one returns a view of its own storage and ignores
    /// the scratch.
    fn row<'a>(&'a self, off: usize, n: usize, scratch: &'a mut [f32]) -> &'a [f32];
}

/// Reads f32 storage: the row is a view of the cache.
#[derive(Clone, Copy, Debug)]
pub struct F32Rows<'a> {
    pub data: &'a [f32],
}

impl<'a> F32Rows<'a> {
    pub fn new(data: &'a [f32]) -> Self {
        Self { data }
    }
}

impl KvRows for F32Rows<'_> {
    #[inline]
    fn row<'a>(&'a self, off: usize, n: usize, _scratch: &'a mut [f32]) -> &'a [f32] {
        &self.data[off..off + n]
    }
}

/// Reads narrow storage: the row is widened into the caller's scratch.
#[derive(Clone, Copy, Debug)]
pub struct NarrowRows<'a> {
    pub bits: &'a [u16],
    pub width: KvWidth,
}

impl<'a> NarrowRows<'a> {
    pub fn new(bits: &'a [u16], width: KvWidth) -> Self {
        Self { bits, width }
    }
}

impl KvRows for NarrowRows<'_> {
    #[inline]
    fn row<'a>(&'a self, off: usize, n: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        let src = &self.bits[off..off + n];
        assert!(
            scratch.len() >= n,
            "a narrow row needs a scratch of {n} elements, got {}",
            scratch.len()
        );
        let dst: &'a mut [f32] = &mut scratch[..n];
        match self.width {
            KvWidth::F16 => math::f16_row_to_f32(src, dst),
            KvWidth::BF16 => math::bf16_row_to_f32(src, dst),
            KvWidth::F32 => unreachable!("a narrow reader is never f32"),
        }
        dst
    }
}

/// The reader a scan uses, whichever width the cache is at.
///
/// One type for both, so the scan has one code path: the width is decided
/// once, when the reader is made, and the inner loop is the same arithmetic
/// either way.
#[derive(Clone, Copy, Debug)]
pub enum KvReader<'a> {
    /// `f32` storage: the row is a view of the cache.
    Wide(F32Rows<'a>),
    /// Half-width storage: the row is widened into the caller's scratch.
    Narrow(NarrowRows<'a>),
}

impl<'a> KvReader<'a> {
    /// A reader over `buf`, at whatever width it is stored at.
    pub fn of(buf: &'a KvBuf) -> Self {
        match buf {
            KvBuf::F32(v) => KvReader::Wide(F32Rows::new(v)),
            KvBuf::F16(v) => KvReader::Narrow(NarrowRows::new(v, KvWidth::F16)),
            KvBuf::BF16(v) => KvReader::Narrow(NarrowRows::new(v, KvWidth::BF16)),
        }
    }

    /// Whether this reader widens its rows on the way out.
    pub fn is_narrow(&self) -> bool {
        matches!(self, KvReader::Narrow(_))
    }
}

impl KvRows for KvReader<'_> {
    #[inline]
    fn row<'a>(&'a self, off: usize, n: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        match self {
            KvReader::Wide(r) => r.row(off, n, scratch),
            KvReader::Narrow(r) => r.row(off, n, scratch),
        }
    }
}

/// One layer's cache: the keys, the values, and the recurrence.
///
/// `k`, `v` and `pe` are at the cache's width; `conv` and `state` are always
/// f32, because the GatedDeltaNet recurrence does not grow with the context.
#[derive(Clone, Debug, Default)]
pub struct LayerCache {
    /// Keys, at the cache's width.
    pub k: KvBuf,
    /// Values, at the cache's width.
    pub v: KvBuf,
    /// MLA rope key, shared across heads, at the cache's width.
    pub pe: KvBuf,
    /// GDN conv history: the last `taps-1` pre-conv projections, `[conv_dim]` each.
    pub conv: Vec<f32>,
    /// GDN recurrent state, `[n_v_heads][k_dim][v_dim]` f32.
    pub state: Vec<f32>,
    /// Identifies the conversation this layer's cache holds. Bumped by
    /// [`KvCache::new`] and [`KvCache::reset`], so the device KV mirror — which
    /// appends by length — cannot serve another conversation's keys when a
    /// promoted record happens to have the same length. 0 means "never filled".
    pub epoch: u64,
    pub len: usize,
}

impl LayerCache {
    /// An empty layer cache at `width`.
    pub fn new(width: KvWidth) -> Self {
        Self {
            k: KvBuf::new(width),
            v: KvBuf::new(width),
            pe: KvBuf::new(width),
            ..Default::default()
        }
    }

    /// The width this layer's per-position buffers are stored at.
    pub fn width(&self) -> KvWidth {
        self.k.width()
    }
}

/// The whole model's cache: one [`LayerCache`] per layer.
///
/// The width is set when the cache is built and read back with
/// [`KvCache::width`]. It cannot be changed afterwards: the bytes are already
/// laid out, and the half-width ones are gone.
#[derive(Clone, Debug, Default)]
pub struct KvCache {
    pub layers: Vec<LayerCache>,
    pub max_seq: usize,
    /// The width every layer's per-position buffers are stored at.
    width: KvWidth,
}

/// Hand out the next conversation epoch.
///
/// One counter for the whole process: an epoch only has to be different from
/// the epochs of the caches a live mirror might still be holding, so a global
/// counter is both sufficient and cheap.
pub(crate) fn next_epoch() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::Relaxed)
}

impl KvCache {
    /// A cache of `n_layers` layers, at the default width.
    pub fn new(n_layers: usize, max_seq: usize) -> Self {
        Self::new_with_width(n_layers, max_seq, KvWidth::F32)
    }

    /// A cache of `n_layers` layers, at `width`.
    ///
    /// The width is chosen before anything is allocated: it is the difference
    /// between a 32k cache that fits and one that gets the process killed, and
    /// it cannot be decided afterwards because the bytes are already gone.
    pub fn new_with_width(n_layers: usize, max_seq: usize, width: KvWidth) -> Self {
        Self {
            layers: (0..n_layers)
                .map(|_| LayerCache {
                    epoch: next_epoch(),
                    ..LayerCache::new(width)
                })
                .collect(),
            max_seq,
            width,
        }
    }

    /// The width this cache's per-position buffers are stored at.
    pub fn width(&self) -> KvWidth {
        self.width
    }

    pub fn len(&self) -> usize {
        self.layers.first().map(|l| l.len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes the cache's per-position buffers occupy.
    ///
    /// The figure the budget arbiter compares against what the box has free:
    /// it is what the cache costs, and it is half as much at a half width.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.k.bytes() + l.v.bytes() + l.pe.bytes()).sum()
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.epoch = next_epoch();
            l.k.clear();
            l.v.clear();
            l.pe.clear();
            l.conv.clear();
            l.state.clear();
            l.len = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The width is set when the cache is built and read back afterwards: it
    /// is a property of the cache, and the arbiter picks it before anything
    /// is allocated.
    #[test]
    fn the_cache_remembers_its_width() {
        for w in [KvWidth::F32, KvWidth::F16, KvWidth::BF16] {
            let c = KvCache::new_with_width(3, 128, w);
            assert_eq!(c.width(), w);
            assert_eq!(c.layers.len(), 3);
            for l in &c.layers {
                assert_eq!(l.width(), w);
                assert_eq!(l.k.width(), w);
                assert_eq!(l.v.width(), w);
                assert_eq!(l.pe.width(), w);
            }
        }
        // And the default is the width the cache had before it had one.
        assert_eq!(KvCache::new(3, 128).width(), KvWidth::F32);
    }

    /// The same elements cost half as much at a half width. This is the whole
    /// point: at 32k the 30B's cache is 6.00 GiB of `f32` and 3.00 GiB of
    /// `f16`, and the difference between those two is the difference between
    /// fitting and being killed.
    #[test]
    fn a_narrow_cache_costs_half_the_bytes() {
        let mut wide = KvCache::new_with_width(4, 1024, KvWidth::F32);
        let mut narrow = KvCache::new_with_width(4, 1024, KvWidth::F16);
        let mut bf = KvCache::new_with_width(4, 1024, KvWidth::BF16);
        let xs: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        for c in [&mut wide, &mut narrow, &mut bf] {
            for l in &mut c.layers {
                l.k.extend_f32(&xs);
                l.v.extend_f32(&xs);
                l.len = 1024;
            }
        }
        assert_eq!(wide.bytes(), narrow.bytes() * 2);
        assert_eq!(wide.bytes(), bf.bytes() * 2);
        // The element count is the same: the width is the bytes, not the shape.
        assert_eq!(wide.layers[0].k.len(), narrow.layers[0].k.len());
        assert_eq!(wide.layers[0].k.len(), bf.layers[0].k.len());
    }

    /// A narrow buffer holds bits, and the bits are the value rounded to the
    /// width — not a different value.
    #[test]
    fn a_narrow_buffer_holds_the_rounded_value() {
        let mut b = KvBuf::new(KvWidth::F16);
        b.extend_f32(&[1.0, -2.5, 0.0]);
        assert_eq!(b.len(), 3, "the length counts elements, not bytes");
        assert_eq!(b.bytes(), 6);
        let bits = b.as_bits().expect("a narrow buffer has bits");
        assert_eq!(bits[0], 0x3c00);
        assert_eq!(bits[1], 0xc100);
        assert_eq!(bits[2], 0x0000);
        assert!(b.as_f32().is_none(), "a narrow buffer has no f32 to hand out");

        let mut c = KvBuf::new(KvWidth::BF16);
        c.extend_f32(&[1.0]);
        assert_eq!(c.as_bits().unwrap()[0], 0x3f80);
    }

    /// The recurrence is f32 whatever the width is: it is a fixed-size state,
    /// not something that grows with the context.
    #[test]
    fn the_recurrence_stays_f32_at_any_width() {
        let c = KvCache::new_with_width(2, 16, KvWidth::F16);
        for l in &c.layers {
            assert!(l.conv.is_empty() && l.state.is_empty());
            assert_eq!(l.k.width(), KvWidth::F16);
        }
    }
}
