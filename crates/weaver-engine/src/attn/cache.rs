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
//!
//! # The 8-bit width
//!
//! [`KvWidth::I8`] is what makes a 128k context fit in VRAM: an `i8` per
//! element plus one `bf16` scale per block of [`I8_BLOCK`] consecutive
//! elements, 1.0625 bytes an element. A block never straddles a head row,
//! because every row the cache stores is a multiple of the block, so a block is
//! 32 adjacent dims of one head at one position.
//!
//! The quantizer is symmetric and the scale is rounded *up* to bf16 before the
//! elements are divided by it, so `|q| <= 127` always holds and the only error
//! is the rounding of `x / scale` to an integer: at most half a step,
//! `max|x| / 254 * (1 + 2^-7)` per element. The same function runs on the host
//! ([`quantize_i8_block`]) and on the card (`wg_kv_store_i8`), with the same
//! IEEE division and the same round-half-away, so a row quantized on either
//! side has the same bits.

use crate::math;

/// Length at which a decode row goes to the card instead of the host scan.
///
/// Below it the scan is a few hundred microseconds and a launch plus two copies
/// costs more than it saves; the host path is also the reference the device path
/// is checked against. A2's decode (64-token prompt, 128 steps) stays under this
/// and is therefore untouched by the device path.
pub const ATTN_GPU_MIN: usize = 512;

/// Elements per scale in an [`KvWidth::I8`] buffer.
///
/// 32 is one warp's worth of lanes over one head row, which is what the device
/// kernel reads a scale for, and it divides every head width the engine has met
/// (64, 128, 256, and MLA's 64/128/512). A row that is not a multiple of it
/// cannot be stored at this width, and [`KvWidth::fits_rows`] says so before a
/// cache is built.
pub const I8_BLOCK: usize = 32;

/// The unnormalized 32-point Walsh-Hadamard transform, in place, in a fixed
/// butterfly order: stage `h = 1, 2, 4, 8, 16`, pairs `(j, j + h)` become
/// `(a + b, a - b)`. The device's `wg_kv_store_kernel` does the same stages
/// with lane shuffles (the lower lane adds, the upper subtracts), so the two
/// produce the same bits.
///
/// Why: an 8-bit GQA key is stored *rotated*, block by block. Keys carry a few
/// channels far larger than the rest (Qwen2.5's k bias puts some at tens), and
/// a 32-element block's single scale is set by its largest element, so the
/// other 31 lose almost all their resolution: 8-bit keys measured +2.3%
/// perplexity on the 0.5B fixture against f16's -0.01%. The rotation spreads
/// an outlier over the whole block. `H H = 32 I`, so with the query rotated the
/// same way and divided by 32 (a power of two: exact), every score `q . k` is
/// unchanged; the error lands in the rotated space, where it is ~sqrt(31)
/// times smaller for a block with one outlier. See [`rotate_q_i8`].
#[inline]
pub fn hadamard32(x: &mut [f32]) {
    debug_assert_eq!(x.len(), I8_BLOCK);
    let mut h = 1;
    while h < I8_BLOCK {
        let mut i = 0;
        while i < I8_BLOCK {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

/// Rotate every 32-element block of `xs` (keys, before an 8-bit append).
pub fn rotate_k_i8(xs: &mut [f32]) {
    for b in xs.chunks_exact_mut(I8_BLOCK) {
        hadamard32(b);
    }
}

/// Rotate the query side to match [`rotate_k_i8`]: the first `hd` dims of each
/// of `nh` heads (row stride `stride`, so a gate half after them is left
/// alone), each 32-block transformed and divided by 32, so that
/// `rot(q) . rot(k) == q . k`.
pub fn rotate_q_i8(q: &mut [f32], rows: usize, nh: usize, stride: usize, hd: usize) {
    let qw = nh * stride;
    for r in 0..rows {
        for h in 0..nh {
            let o = r * qw + h * stride;
            for b in q[o..o + hd].chunks_exact_mut(I8_BLOCK) {
                hadamard32(b);
                for x in b.iter_mut() {
                    *x *= 1.0 / 32.0;
                }
            }
        }
    }
}

/// Quantize one block of [`I8_BLOCK`] elements to 4 bits: the scale's bits,
/// and the nibbles (`code + 8`, low nibble first) written into `q`
/// (`I8_BLOCK / 2` bytes).
///
/// The same scheme as [`quantize_i8_block`] with 7 in place of 127: the scale
/// rounded *up* to bf16, `round(x / scale)` with ties away from zero, clamped to
/// +-7. Biased by 8 like the 4-bit weights, so a nibble is never ambiguous.
#[inline]
pub fn quantize_i4_block(xs: &[f32], q: &mut [u8]) -> u16 {
    let mut m = 0.0f32;
    for &x in xs {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    let sb = bf16_round_up(m / 7.0);
    let scale = math::bf16_to_f32(sb);
    let ok = scale != 0.0 && scale.is_finite();
    for (o, pair) in q.iter_mut().zip(xs.chunks_exact(2)) {
        let code = |x: f32| -> u8 {
            if ok {
                ((x / scale).round().clamp(-7.0, 7.0) as i32 + 8) as u8
            } else {
                8
            }
        };
        *o = code(pair[0]) | (code(pair[1]) << 4);
    }
    if ok {
        sb
    } else {
        0
    }
}

/// `f32` -> `bf16` bits, rounded toward +infinity for a non-negative input.
///
/// The scale of an 8-bit block is rounded *up*, so that `max|x| / scale <= 127`
/// still holds after the rounding and no element clips.
#[inline]
fn bf16_round_up(x: f32) -> u16 {
    let b = x.to_bits();
    let hi = (b >> 16) as u16;
    if b & 0xffff != 0 {
        hi.wrapping_add(1)
    } else {
        hi
    }
}

/// Quantize one block of [`I8_BLOCK`] elements: the scale's bits, and the
/// codes written into `q`.
///
/// `scale = bf16_up(max|x| / 127)`, `q = round(x / scale)` with ties away from
/// zero. The device kernel `wg_kv_store_i8` is the same arithmetic, operation
/// for operation, which is what makes the two agree to the bit.
#[inline]
pub fn quantize_i8_block(xs: &[f32], q: &mut [i8]) -> u16 {
    let mut m = 0.0f32;
    for &x in xs {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    let sb = bf16_round_up(m / 127.0);
    let scale = math::bf16_to_f32(sb);
    if scale == 0.0 || !scale.is_finite() {
        for o in q.iter_mut() {
            *o = 0;
        }
        return 0;
    }
    for (o, &x) in q.iter_mut().zip(xs) {
        let r = (x / scale).round();
        *o = r.clamp(-127.0, 127.0) as i8;
    }
    sb
}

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
    /// One byte an element plus a bf16 scale per [`I8_BLOCK`] elements:
    /// symmetric int8, 1.0625 bytes an element.
    I8,
    /// Half a byte an element plus a bf16 scale per [`I8_BLOCK`] elements:
    /// symmetric 4-bit (+-7), 0.5625 bytes an element. As a cache width: keys
    /// and values both at 4 bits, keys rotated like the 8-bit ones.
    I4,
    /// A cache width only: keys at [`KvWidth::I8`] (rotated), values at
    /// [`KvWidth::I4`]. Values measured nearly free at 8 bits, keys not, so the
    /// values are where the next bits come from.
    K8V4,
}

impl KvWidth {
    /// Every width, widest first: the order a caller should try them in,
    /// because the widest one that fits is the most accurate one.
    pub const WIDEST_FIRST: [KvWidth; 4] =
        [KvWidth::F32, KvWidth::F16, KvWidth::BF16, KvWidth::I8];

    /// Bytes one element occupies, not counting an 8-bit cache's scales: use
    /// [`KvWidth::bytes_for`] for what `n` elements actually cost.
    pub fn bytes(self) -> usize {
        match self {
            KvWidth::F32 => 4,
            KvWidth::F16 | KvWidth::BF16 => 2,
            KvWidth::I8 | KvWidth::K8V4 => 1,
            KvWidth::I4 => 1, // half a byte: use `bytes_for`/`code_bytes`
        }
    }

    /// The width the cache stores its keys at.
    pub fn k_buf(self) -> KvWidth {
        match self {
            KvWidth::K8V4 => KvWidth::I8,
            w => w,
        }
    }

    /// The width the cache stores its values at.
    pub fn v_buf(self) -> KvWidth {
        match self {
            KvWidth::K8V4 => KvWidth::I4,
            w => w,
        }
    }

    /// Whether keys at this (buffer) width are block-quantized, and therefore
    /// stored Hadamard-rotated (see [`hadamard32`]).
    pub fn rotates_keys(self) -> bool {
        matches!(self, KvWidth::I8 | KvWidth::I4 | KvWidth::K8V4)
    }

    /// Bytes of the codes alone for `n` elements of a buffer at this width.
    pub fn code_bytes(self, n: usize) -> usize {
        match self {
            KvWidth::I4 => n / 2,
            KvWidth::K8V4 => panic!("k8v4 is a cache width, not a buffer width"),
            w => n * w.bytes(),
        }
    }

    /// Bytes `n` elements occupy at this width, scales included.
    pub fn bytes_for(self, n: u64) -> u64 {
        match self {
            KvWidth::I8 => n + n.div_ceil(I8_BLOCK as u64) * 2,
            KvWidth::I4 => n.div_ceil(2) + n.div_ceil(I8_BLOCK as u64) * 2,
            // Half the elements are keys at 8 bits, half values at 4.
            KvWidth::K8V4 => KvWidth::I8.bytes_for(n / 2) + KvWidth::I4.bytes_for(n - n / 2),
            w => n * w.bytes() as u64,
        }
    }

    /// Whether rows of `row` elements can be stored at this width: an 8-bit
    /// cache needs every row to be a whole number of scale blocks.
    pub fn fits_rows(self, row: usize) -> bool {
        match self {
            KvWidth::I8 | KvWidth::I4 | KvWidth::K8V4 => row % I8_BLOCK == 0,
            _ => true,
        }
    }

    /// The name the width is written under in a config, a file or a message.
    pub fn name(self) -> &'static str {
        match self {
            KvWidth::F32 => "f32",
            KvWidth::F16 => "f16",
            KvWidth::BF16 => "bf16",
            KvWidth::I8 => "i8",
            KvWidth::I4 => "i4",
            KvWidth::K8V4 => "k8v4",
        }
    }

    /// The width a name stands for, if it stands for one.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(KvWidth::F32),
            "f16" => Some(KvWidth::F16),
            "bf16" => Some(KvWidth::BF16),
            "i8" | "int8" | "q8" => Some(KvWidth::I8),
            "i4" | "int4" | "q4" => Some(KvWidth::I4),
            "k8v4" => Some(KvWidth::K8V4),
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
    /// Symmetric int8 codes, and one bf16 scale per [`I8_BLOCK`] codes.
    I8 { q: Vec<i8>, s: Vec<u16> },
    /// 4-bit codes packed two a byte (`code + 8`, low nibble first), one bf16
    /// scale per [`I8_BLOCK`] codes.
    I4 { q: Vec<u8>, s: Vec<u16> },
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
            KvWidth::I8 | KvWidth::K8V4 => KvBuf::I8 { q: Vec::new(), s: Vec::new() },
            KvWidth::I4 => KvBuf::I4 { q: Vec::new(), s: Vec::new() },
        }
    }

    /// The width this buffer is stored at.
    pub fn width(&self) -> KvWidth {
        match self {
            KvBuf::F32(_) => KvWidth::F32,
            KvBuf::F16(_) => KvWidth::F16,
            KvBuf::BF16(_) => KvWidth::BF16,
            KvBuf::I8 { .. } => KvWidth::I8,
            KvBuf::I4 { .. } => KvWidth::I4,
        }
    }

    /// Elements in the buffer.
    pub fn len(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.len(),
            KvBuf::F16(v) | KvBuf::BF16(v) => v.len(),
            KvBuf::I8 { q, .. } => q.len(),
            KvBuf::I4 { q, .. } => q.len() * 2,
        }
    }

    /// Whether the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes the buffer occupies, scales included.
    pub fn bytes(&self) -> usize {
        match self {
            KvBuf::I8 { q, s } => q.len() + s.len() * 2,
            KvBuf::I4 { q, s } => q.len() + s.len() * 2,
            _ => self.len() * self.width().bytes(),
        }
    }

    /// Drop every element, keeping the width.
    pub fn clear(&mut self) {
        match self {
            KvBuf::F32(v) => v.clear(),
            KvBuf::F16(v) | KvBuf::BF16(v) => v.clear(),
            KvBuf::I8 { q, s } => {
                q.clear();
                s.clear();
            }
            KvBuf::I4 { q, s } => {
                q.clear();
                s.clear();
            }
        }
    }

    /// Keep the first `n` elements. For an 8-bit buffer `n` must be a whole
    /// number of blocks, which a cut at a position boundary always is.
    pub fn truncate(&mut self, n: usize) {
        match self {
            KvBuf::F32(v) => v.truncate(n),
            KvBuf::F16(v) | KvBuf::BF16(v) => v.truncate(n),
            KvBuf::I8 { q, s } => {
                assert!(n % I8_BLOCK == 0, "an 8-bit cache is cut at a block boundary, not {n}");
                q.truncate(n);
                s.truncate(n / I8_BLOCK);
            }
            KvBuf::I4 { q, s } => {
                assert!(n % I8_BLOCK == 0, "a 4-bit cache is cut at a block boundary, not {n}");
                q.truncate(n / 2);
                s.truncate(n / I8_BLOCK);
            }
        }
    }

    /// Append one element, narrowed to the buffer's width.
    pub fn push_f32(&mut self, x: f32) {
        match self {
            KvBuf::F32(v) => v.push(x),
            KvBuf::F16(v) => v.push(math::f32_to_f16(x)),
            KvBuf::BF16(v) => v.push(math::f32_to_bf16(x)),
            KvBuf::I8 { .. } | KvBuf::I4 { .. } => {
                panic!("a block-quantized cache is appended a block at a time; use extend_f32")
            }
        }
    }

    /// Append elements, narrowed to the buffer's width.
    pub fn extend_f32(&mut self, xs: &[f32]) {
        match self {
            KvBuf::F32(v) => v.extend_from_slice(xs),
            KvBuf::F16(v) => v.extend(xs.iter().map(|&x| math::f32_to_f16(x))),
            KvBuf::BF16(v) => v.extend(xs.iter().map(|&x| math::f32_to_bf16(x))),
            KvBuf::I8 { q, s } => {
                assert!(
                    xs.len() % I8_BLOCK == 0 && q.len() % I8_BLOCK == 0,
                    "an 8-bit cache stores whole {I8_BLOCK}-element blocks, got {} after {}",
                    xs.len(),
                    q.len()
                );
                let at = q.len();
                q.resize(at + xs.len(), 0);
                for (b, blk) in xs.chunks_exact(I8_BLOCK).enumerate() {
                    let o = at + b * I8_BLOCK;
                    s.push(quantize_i8_block(blk, &mut q[o..o + I8_BLOCK]));
                }
            }
            KvBuf::I4 { q, s } => {
                assert!(
                    xs.len() % I8_BLOCK == 0,
                    "a 4-bit cache stores whole {I8_BLOCK}-element blocks, got {}",
                    xs.len()
                );
                let at = q.len();
                q.resize(at + xs.len() / 2, 0);
                for (b, blk) in xs.chunks_exact(I8_BLOCK).enumerate() {
                    let o = at + b * I8_BLOCK / 2;
                    s.push(quantize_i4_block(blk, &mut q[o..o + I8_BLOCK / 2]));
                }
            }
        }
    }

    /// Append 4-bit codes and scales quantized elsewhere (the card).
    pub fn extend_i4(&mut self, codes: &[u8], scales: &[u16]) {
        match self {
            KvBuf::I4 { q, s } => {
                assert_eq!(codes.len() * 2, scales.len() * I8_BLOCK, "codes and scales disagree");
                q.extend_from_slice(codes);
                s.extend_from_slice(scales);
            }
            _ => panic!("extend_i4 on a {} buffer", self.width().name()),
        }
    }

    /// Append codes and scales that were quantized elsewhere (the card). Only
    /// an 8-bit buffer takes them.
    pub fn extend_i8(&mut self, codes: &[i8], scales: &[u16]) {
        match self {
            KvBuf::I8 { q, s } => {
                assert_eq!(codes.len(), scales.len() * I8_BLOCK, "codes and scales disagree");
                assert!(q.len() % I8_BLOCK == 0);
                q.extend_from_slice(codes);
                s.extend_from_slice(scales);
            }
            _ => panic!("extend_i8 on a {} buffer", self.width().name()),
        }
    }

    /// The codes and scales, when the buffer is 8-bit.
    pub fn as_i8(&self) -> Option<(&[i8], &[u16])> {
        match self {
            KvBuf::I8 { q, s } => Some((q, s)),
            _ => None,
        }
    }

    /// The raw bytes of the element storage, and of the scales (empty for
    /// every width but 8-bit): what the device mirror copies.
    pub fn raw(&self) -> (&[u8], &[u8]) {
        fn bytes<T>(v: &[T]) -> &[u8] {
            // f32, u16 and i8 have no padding, and every bit pattern is a valid
            // u8: a byte view of them is always sound.
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        match self {
            KvBuf::F32(v) => (bytes(v), &[]),
            KvBuf::F16(v) | KvBuf::BF16(v) => (bytes(v), &[]),
            KvBuf::I8 { q, s } => (bytes(q), bytes(s)),
            KvBuf::I4 { q, s } => (bytes(q), bytes(s)),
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
            KvBuf::F32(_) | KvBuf::I8 { .. } | KvBuf::I4 { .. } => None,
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
            _ => unreachable!("a half-width reader is f16 or bf16"),
        }
        dst
    }
}

/// Reads 8-bit storage: codes times their block's scale, into the scratch.
#[derive(Clone, Copy, Debug)]
pub struct I8Rows<'a> {
    pub q: &'a [i8],
    pub s: &'a [u16],
}

impl KvRows for I8Rows<'_> {
    #[inline]
    fn row<'a>(&'a self, off: usize, n: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        debug_assert!(off % I8_BLOCK == 0 && n % I8_BLOCK == 0);
        assert!(scratch.len() >= n, "an 8-bit row needs a scratch of {n} elements");
        let dst: &'a mut [f32] = &mut scratch[..n];
        for (b, (o, src)) in dst
            .chunks_exact_mut(I8_BLOCK)
            .zip(self.q[off..off + n].chunks_exact(I8_BLOCK))
            .enumerate()
        {
            let sc = math::bf16_to_f32(self.s[off / I8_BLOCK + b]);
            for (d, &c) in o.iter_mut().zip(src) {
                *d = c as f32 * sc;
            }
        }
        dst
    }
}

/// Reads 4-bit storage: nibbles minus 8, times their block's scale.
#[derive(Clone, Copy, Debug)]
pub struct I4Rows<'a> {
    pub q: &'a [u8],
    pub s: &'a [u16],
}

impl KvRows for I4Rows<'_> {
    #[inline]
    fn row<'a>(&'a self, off: usize, n: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        debug_assert!(off % I8_BLOCK == 0 && n % I8_BLOCK == 0);
        assert!(scratch.len() >= n, "a 4-bit row needs a scratch of {n} elements");
        let dst: &'a mut [f32] = &mut scratch[..n];
        for (b, o) in dst.chunks_exact_mut(I8_BLOCK).enumerate() {
            let blk = off / I8_BLOCK + b;
            let sc = math::bf16_to_f32(self.s[blk]);
            let src = &self.q[blk * I8_BLOCK / 2..(blk + 1) * I8_BLOCK / 2];
            for (pair, &byte) in o.chunks_exact_mut(2).zip(src) {
                pair[0] = ((byte & 15) as i32 - 8) as f32 * sc;
                pair[1] = ((byte >> 4) as i32 - 8) as f32 * sc;
            }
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
    /// 8-bit storage: the row is dequantized into the caller's scratch.
    Int8(I8Rows<'a>),
    /// 4-bit storage: the row is dequantized into the caller's scratch.
    Int4(I4Rows<'a>),
}

impl<'a> KvReader<'a> {
    /// A reader over `buf`, at whatever width it is stored at.
    pub fn of(buf: &'a KvBuf) -> Self {
        match buf {
            KvBuf::F32(v) => KvReader::Wide(F32Rows::new(v)),
            KvBuf::F16(v) => KvReader::Narrow(NarrowRows::new(v, KvWidth::F16)),
            KvBuf::BF16(v) => KvReader::Narrow(NarrowRows::new(v, KvWidth::BF16)),
            KvBuf::I8 { q, s } => KvReader::Int8(I8Rows { q, s }),
            KvBuf::I4 { q, s } => KvReader::Int4(I4Rows { q, s }),
        }
    }

    /// Whether this reader widens its rows on the way out.
    pub fn is_narrow(&self) -> bool {
        !matches!(self, KvReader::Wide(_))
    }
}

impl KvRows for KvReader<'_> {
    #[inline]
    fn row<'a>(&'a self, off: usize, n: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        match self {
            KvReader::Wide(r) => r.row(off, n, scratch),
            KvReader::Narrow(r) => r.row(off, n, scratch),
            KvReader::Int8(r) => r.row(off, n, scratch),
            KvReader::Int4(r) => r.row(off, n, scratch),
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
    /// The sparse-attention selector's pooled keys (`blocks::qsa`): sequence
    /// state like K/V, but not rebuildable from them.
    pub qsa: crate::blocks::qsa::QsaState,
    /// A relative-attention layer's K/V ring (`attn::ring`), which holds its
    /// own positions; `None` for every other mixer.
    pub ring: Option<super::ring::KvRing>,
    /// A depth-mixture layer's convolution histories: K, V, attention output,
    /// MoE output (`width - 1` rows each).
    pub hists: [Vec<f32>; 4],
    /// Identifies the conversation this layer's cache holds. Bumped by
    /// [`KvCache::new`] and [`KvCache::reset`], so the device KV mirror — which
    /// appends by length — cannot serve another conversation's keys when a
    /// promoted record happens to have the same length. 0 means "never filled".
    pub epoch: u64,
    pub len: usize,
    /// Leading positions whose stored bytes are unchanged since the device KV
    /// mirror last synced this layer. A truncation lowers it to the cut, so a
    /// rewind followed by different appends (spec-decode replacing its rejected
    /// drafts) re-uploads from the cut instead of trusting a same-length tail.
    /// 0 — the default — trusts nothing and is always safe.
    pub stable: usize,
}

impl LayerCache {
    /// An empty layer cache at `width`.
    pub fn new(width: KvWidth) -> Self {
        Self {
            k: KvBuf::new(width.k_buf()),
            v: KvBuf::new(width.v_buf()),
            pe: KvBuf::new(width.k_buf()),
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

    /// Positions held. The maximum over layers, not layer 0's: a GatedDeltaNet
    /// layer keeps a fixed-size state and never advances `len`, and on a hybrid
    /// whose first layer is one (the 35B) reading layer 0 reported an empty
    /// cache, which made `truncate_cache` a silent no-op.
    pub fn len(&self) -> usize {
        self.layers.iter().map(|l| l.len).max().unwrap_or(0)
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
            if let Some(r) = l.ring.as_mut() {
                r.clear();
            }
            for h in l.hists.iter_mut() {
                h.iter_mut().for_each(|v| *v = 0.0);
            }
            l.len = 0;
            l.stable = 0;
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

    /// An 8-bit block keeps every element within half a step of its value,
    /// never clips, and costs 1.0625 bytes an element.
    #[test]
    fn an_i8_block_is_within_half_a_step_and_never_clips() {
        let mut s = 7u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 2.1e9 - 1.0
        };
        let mut b = KvBuf::new(KvWidth::I8);
        // Mixed magnitudes, including one outlier per row and a zero block.
        let mut xs: Vec<f32> = (0..256).map(|i| rnd() * if i % 37 == 0 { 40.0 } else { 1.0 }).collect();
        for x in &mut xs[64..96] {
            *x = 0.0;
        }
        b.extend_f32(&xs);
        assert_eq!(b.len(), 256);
        assert_eq!(b.bytes(), 256 + 8 * 2);
        assert_eq!(KvWidth::I8.bytes_for(256), 272);
        let r = b.reader();
        let mut scratch = vec![0.0f32; 256];
        let got = r.row(0, 256, &mut scratch).to_vec();
        for (blk, (g, w)) in got.chunks(I8_BLOCK).zip(xs.chunks(I8_BLOCK)).enumerate() {
            let m = w.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
            for (gi, wi) in g.iter().zip(w) {
                assert!(
                    (gi - wi).abs() <= m / 254.0 * (1.0 + 1.0 / 128.0) + 1e-12,
                    "block {blk}: {gi} vs {wi} (max {m})"
                );
            }
        }
        assert!(got[64..96].iter().all(|&x| x == 0.0));
        let (q, sc) = b.as_i8().unwrap();
        assert!(q.iter().all(|&c| c >= -127));
        assert_eq!(sc.len(), 8);
        // Truncation at a block boundary keeps the scales in step.
        b.truncate(128);
        assert_eq!(b.as_i8().unwrap().1.len(), 4);
        assert!(KvWidth::I8.fits_rows(256) && !KvWidth::I8.fits_rows(80));
    }

    /// A 4-bit block keeps every element within half a step (max/14) of its
    /// value, packs two to a byte, and a `k8v4` layer stores keys at 8 bits
    /// and values at 4.
    #[test]
    fn an_i4_block_is_within_half_a_step_and_k8v4_splits_the_widths() {
        let mut s = 9u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 2.1e9 - 1.0
        };
        let xs: Vec<f32> = (0..128).map(|i| rnd() * if i % 29 == 0 { 9.0 } else { 1.0 }).collect();
        let mut b = KvBuf::new(KvWidth::I4);
        b.extend_f32(&xs);
        assert_eq!(b.len(), 128);
        assert_eq!(b.bytes(), 64 + 4 * 2);
        assert_eq!(KvWidth::I4.bytes_for(128), 72);
        let mut scratch = vec![0.0f32; 128];
        let got = b.reader().row(0, 128, &mut scratch).to_vec();
        for (g, w) in got.chunks(I8_BLOCK).zip(xs.chunks(I8_BLOCK)) {
            let m = w.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
            for (gi, wi) in g.iter().zip(w) {
                assert!((gi - wi).abs() <= m / 14.0 * (1.0 + 1.0 / 128.0) + 1e-12, "{gi} vs {wi} (max {m})");
            }
        }
        b.truncate(64);
        assert_eq!(b.len(), 64);
        let l = LayerCache::new(KvWidth::K8V4);
        assert_eq!(l.k.width(), KvWidth::I8);
        assert_eq!(l.v.width(), KvWidth::I4);
        assert!(KvWidth::K8V4.rotates_keys() && KvWidth::I4.rotates_keys());
        assert!(!KvWidth::F16.rotates_keys());
        // Half the elements at 8 bits, half at 4.
        assert_eq!(KvWidth::K8V4.bytes_for(256), KvWidth::I8.bytes_for(128) + KvWidth::I4.bytes_for(128));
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
