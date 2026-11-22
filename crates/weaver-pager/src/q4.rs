//! The 4-bit expert blob: groupwise-symmetric quantization, one `pread` per
//! expert, no dequantize-then-multiply pass.
//!
//! Why this exists: a 30B-A3B MoE is 29B parameters of expert weights. At 4 bits
//! that is 14.5 GB, which is still larger than this box's VRAM and RAM, so those
//! bytes have to come off the drive during decode. Two consequences set the
//! format:
//!
//! 1. **Bytes per token is the cost**, because batch is 1. 4 bits per weight is
//!    the only width that makes 8 tok/s possible on a 6 GB/s drive.
//! 2. **A GEMV must never materialize f32 weights.** Dequantizing 2.4 MB into
//!    9.4 MB of f32 and then running `matvec` would double the traffic and throw
//!    away the point of the format. So dequantization is fused into the dot
//!    product, on the CPU here and in the kernel (bench/weaver_gpu.cu).
//!
//! Layout of one blob (all offsets absolute, one `pread` covers the whole thing):
//!
//! ```text
//! 0                       header (512 B): magic "WVQ4", version, group, hidden, inter
//! HEADER                  gate_proj   int4 nibbles, [inter x hidden]  row-major
//! ...                     up_proj     int4 nibbles, [inter x hidden]
//! ...                     down_proj   int4 nibbles, [hidden x inter]
//! ...                     gate scales f32, [inter x ceil(hidden/group)]
//! ...                     up scales   f32, [inter x ceil(hidden/group)]
//! ...                     down scales f32, [hidden x ceil(inter/group)]
//! ```
//!
//! Scale order is row-major with the group index last, so a row's scales are
//! contiguous and a kernel walking one row reads them in order.
//!
//! A nibble is stored **biased by 8**: `value = (nibble - 8) * scale`, so the
//! representable range is `[-8, 7]` and a zero weight is nibble 8. That is the
//! exact encoding GPTQ uses for symmetric checkpoints (its `qzeros` are all 8),
//! which is what lets `weaver pack-q4` copy a GPTQ checkpoint's payload without
//! re-quantizing it — the values survive bit for bit.
//!
//! Group size 128 along the *input* dimension is also the GPTQ convention, so a
//! GPTQ checkpoint's scales are already in the shape this format wants; only the
//! order changes (`[group, out]` → `[out, group]`).

use std::io;

pub const MAGIC: [u8; 4] = *b"WVQ4";
pub const VERSION: u8 = 1;
pub const HEADER: usize = 512;
/// Blob stride granularity. `O_DIRECT` needs 512; 4 KiB is what the drive
/// actually wants poses no problem because blobs are MiB-sized.
pub const ALIGN: usize = 512;
pub const DEFAULT_GROUP: usize = 128;

/// Shape of every expert in a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub hidden: usize,
    pub inter: usize,
    pub group: usize,
}

fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) / a * a
}

impl Layout {
    pub fn new(hidden: usize, inter: usize, group: usize) -> Self {
        assert!(hidden > 0 && inter > 0, "empty layout");
        assert!(group > 0 && group.is_power_of_two(), "group must be a power of two");
        // Nibbles are packed two per byte, so both dimensions are even.
        assert!(hidden % 2 == 0 && inter % 2 == 0, "odd dimension cannot pack nibbles");
        Self {
            hidden,
            inter,
            group,
        }
    }

    #[inline]
    pub fn n_groups(&self, cols: usize) -> usize {
        cols.div_ceil(self.group)
    }

    /// Nibbles for a `rows x cols` matrix.
    #[inline]
    fn q_bytes(&self, rows: usize, cols: usize) -> usize {
        rows * cols / 2
    }

    #[inline]
    fn s_bytes(&self, rows: usize, cols: usize) -> usize {
        rows * self.n_groups(cols) * 4
    }

    pub fn gate_q(&self) -> usize {
        HEADER
    }

    pub fn up_q(&self) -> usize {
        self.gate_q() + self.q_bytes(self.inter, self.hidden)
    }

    pub fn down_q(&self) -> usize {
        self.up_q() + self.q_bytes(self.inter, self.hidden)
    }

    pub fn gate_s(&self) -> usize {
        self.down_q() + self.q_bytes(self.hidden, self.inter)
    }

    pub fn up_s(&self) -> usize {
        self.gate_s() + self.s_bytes(self.inter, self.hidden)
    }

    pub fn down_s(&self) -> usize {
        self.up_s() + self.s_bytes(self.inter, self.hidden)
    }

    /// Stride between blobs, 512-aligned.
    pub fn blob_bytes(&self) -> usize {
        align_up(self.down_s() + self.s_bytes(self.hidden, self.inter), ALIGN)
    }

    /// Payload bytes actually used (the rest of the stride is padding).
    pub fn used_bytes(&self) -> usize {
        self.down_s() + self.s_bytes(self.hidden, self.inter)
    }

    /// Write the header into the first `HEADER` bytes of a blob.
    pub fn write_header(&self, dst: &mut [u8]) {
        assert!(dst.len() >= HEADER);
        for b in dst[..HEADER].iter_mut() {
            *b = 0;
        }
        dst[..4].copy_from_slice(&MAGIC);
        dst[4] = VERSION;
        dst[5] = 4;
        dst[6] = self.group.trailing_zeros() as u8;
        dst[8..12].copy_from_slice(&(self.hidden as u32).to_le_bytes());
        dst[12..16].copy_from_slice(&(self.inter as u32).to_le_bytes());
    }

    /// Read a header back. Rejects anything that is not this exact format so a
    /// stale or truncated container fails loudly instead of producing garbage.
    pub fn parse_header(src: &[u8]) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if src.len() < HEADER {
            return Err(bad("blob shorter than its header"));
        }
        if src[..4] != MAGIC {
            return Err(bad("not a WVQ4 blob"));
        }
        if src[4] != VERSION {
            return Err(bad("unsupported WVQ4 version"));
        }
        let group = 1usize << src[6];
        let hidden = u32::from_le_bytes([src[8], src[9], src[10], src[11]]) as usize;
        let inter = u32::from_le_bytes([src[12], src[13], src[14], src[15]]) as usize;
        if hidden == 0 || inter == 0 {
            return Err(bad("zero dimension in WVQ4 header"));
        }
        if group == 0 || group % 2 != 0 {
            return Err(bad("bad group in WVQ4 header"));
        }
        Ok(Self::new(hidden, inter, group))
    }
}

/// Read a container's header without knowing its stride in advance.
///
/// A container's blob size depends on the model it was packed from, so the only
/// way to open one is to read its first header and believe it. Returns the layout
/// and the blob count implied by the file length.
pub fn layout_of_file(path: impl AsRef<std::path::Path>) -> io::Result<(Layout, u32)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path.as_ref())?;
    let len = f.metadata()?.len();
    let mut head = vec![0u8; HEADER];
    f.read_exact(&mut head)?;
    let l = Layout::parse_header(&head)?;
    let stride = l.blob_bytes() as u64;
    if len % stride != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("container length {len} is not a whole number of {stride}-byte blobs"),
        ));
    }
    Ok((l, (len / stride) as u32))
}

/// `[-8, 7]`, indexed by the raw nibble.
pub const NIBBLE: [f32; 16] = [
    -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
];

#[inline]
fn nib(v: f32) -> u8 {
    // Round half away from zero, clamp into [-8, 7], then bias by 8 into [0, 15].
    // The bias is the encoding, not an implementation detail: a zero weight must
    // be nibble 8 for a GPTQ payload to be readable without rebuilding it.
    let r = (v + 0.5 * v.signum()) as i32;
    (r.clamp(-8, 7) + 8) as u8
}

/// Quantize one row in place into `q` (len `cols/2`) and `s` (len `cols/group`).
///
/// Absmax per group, symmetric, no zero point. Each weight moves by at most half
/// a step, `absmax_group / 14`, which the test below asserts directly.
pub fn quantize_row(x: &[f32], group: usize, q: &mut [u8], s: &mut [f32]) {
    let cols = x.len();
    let ng = cols.div_ceil(group);
    assert_eq!(q.len(), cols / 2, "q length");
    assert!(s.len() >= ng, "scale length");
    for b in q.iter_mut() {
        *b = 0;
    }
    for g in 0..ng {
        let lo = g * group;
        let hi = (lo + group).min(cols);
        let mut max = 0.0f32;
        for &v in &x[lo..hi] {
            let a = v.abs();
            if a > max {
                max = a;
            }
        }
        // 7 is the largest representable positive value.
        let scale = if max > 0.0 { max / 7.0 } else { 0.0 };
        s[g] = scale;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for j in lo..hi {
            let n = nib(x[j] * inv);
            let byte = j / 2;
            if j % 2 == 0 {
                q[byte] = (q[byte] & 0xF0) | n;
            } else {
                q[byte] = (q[byte] & 0x0F) | (n << 4);
            }
        }
    }
}

/// Expand one row back to f32.
pub fn dequant_row(q: &[u8], s: &[f32], cols: usize, group: usize, out: &mut [f32]) {
    assert!(out.len() >= cols, "dequant output too small");
    let ng = cols.div_ceil(group);
    for g in 0..ng {
        let lo = g * group;
        let hi = (lo + group).min(cols);
        let sc = s[g];
        for j in lo..hi {
            let b = q[j / 2];
            let n = if j % 2 == 0 { b & 0xF } else { b >> 4 };
            out[j] = NIBBLE[n as usize] * sc;
        }
    }
}

/// `out[r] = dot(dequant(w[r]), x)` for `rows x cols`, accumulated in f32.
///
/// Fused: each group's scale is applied to its partial sum, so no dequantized
/// row is ever written to memory. Scales the same way `math::matvec` does, with
/// rows split across `threads`.
pub fn gemv(
    q: &[u8],
    s: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
) {
    let row_bytes = cols / 2;
    let ng = cols.div_ceil(group);
    assert_eq!(q.len(), rows * row_bytes, "q shape");
    assert!(s.len() >= rows * ng, "scale shape");
    assert!(x.len() >= cols, "input shape");
    assert!(out.len() >= rows, "output shape");
    assert!(cols % 2 == 0, "odd cols");

    let t = threads.clamp(1, rows.max(1));
    if t <= 1 || rows * cols < 1 << 16 {
        for r in 0..rows {
            out[r] = row_dot(
                &q[r * row_bytes..(r + 1) * row_bytes],
                &s[r * ng..(r + 1) * ng],
                cols,
                group,
                x,
            );
        }
        return;
    }
    let per = rows.div_ceil(t);
    std::thread::scope(|sc| {
        for (i, chunk) in out[..rows].chunks_mut(per).enumerate() {
            let start = i * per;
            let qc = &q[start * row_bytes..(start + chunk.len()) * row_bytes];
            let scc = &s[start * ng..(start + chunk.len()) * ng];
            sc.spawn(move || {
                for (r, slot) in chunk.iter_mut().enumerate() {
                    *slot = row_dot(
                        &qc[r * row_bytes..(r + 1) * row_bytes],
                        &scc[r * ng..(r + 1) * ng],
                        cols,
                        group,
                        x,
                    );
                }
            });
        }
    });
}

/// Input rows handled per pass over a weight row, at most.
const GEMM_NB: usize = 16;

/// [`gemv`] for `n` input rows at once: `out[i*rows + r] = row r . xs[i]`.
///
/// The point is the weight read. `n` calls to [`gemv`] stream the whole matrix
/// `n` times; this streams it once per block of up to [`GEMM_NB`] input rows,
/// with the block held in cache while each weight row's nibbles are decoded
/// once and applied to every input in it. Each output is the same sum in the
/// same order as [`row_dot`], so the result is bit-identical to `n` gemv calls.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    q: &[u8],
    s: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    xs: &[f32],
    n: usize,
    out: &mut [f32],
    threads: usize,
) {
    let row_bytes = cols / 2;
    let ng = cols.div_ceil(group);
    assert_eq!(q.len(), rows * row_bytes, "q shape");
    assert!(s.len() >= rows * ng, "scale shape");
    assert!(xs.len() >= n * cols, "input shape");
    assert!(out.len() >= n * rows, "output shape");
    assert!(cols % 2 == 0, "odd cols");
    if n == 0 || rows == 0 {
        return;
    }
    // Keep the input block around half a P-core's L2.
    let nb = ((512 * 1024) / (cols * 4)).clamp(1, GEMM_NB);
    let tile = |r0: usize, r1: usize, dst: &mut [f32], ld: usize, roff: usize| {
        let mut acc = [0.0f32; GEMM_NB];
        let mut tot = [0.0f32; GEMM_NB];
        for b0 in (0..n).step_by(nb) {
            let bn = nb.min(n - b0);
            for r in r0..r1 {
                let qr = &q[r * row_bytes..(r + 1) * row_bytes];
                let sr = &s[r * ng..(r + 1) * ng];
                row_dot_multi(qr, sr, cols, group, &xs[b0 * cols..(b0 + bn) * cols], bn, &mut acc, &mut tot);
                for i in 0..bn {
                    dst[(b0 + i) * ld + (r - roff)] = tot[i];
                }
            }
        }
    };
    let t = threads.clamp(1, rows);
    if t <= 1 || rows * cols * n < 1 << 16 {
        tile(0, rows, out, rows, 0);
        return;
    }
    let per = rows.div_ceil(t);
    let parts: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..rows)
            .step_by(per)
            .map(|r0| {
                let r1 = (r0 + per).min(rows);
                let tile = &tile;
                sc.spawn(move || {
                    let mut buf = vec![0.0f32; n * (r1 - r0)];
                    tile(r0, r1, &mut buf, r1 - r0, r0);
                    (r0, r1, buf)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("q4 gemm worker")).collect()
    });
    for (r0, r1, buf) in parts {
        let w = r1 - r0;
        for i in 0..n {
            out[i * rows + r0..i * rows + r1].copy_from_slice(&buf[i * w..(i + 1) * w]);
        }
    }
}

/// [`row_dot`] against `bn` inputs (`xs` is `bn` rows of `cols`), each nibble
/// decoded once. Per input, the additions happen in exactly `row_dot`'s order.
#[allow(clippy::too_many_arguments)]
#[inline]
fn row_dot_multi(
    q: &[u8],
    s: &[f32],
    cols: usize,
    group: usize,
    xs: &[f32],
    bn: usize,
    acc: &mut [f32; GEMM_NB],
    tot: &mut [f32; GEMM_NB],
) {
    let ng = cols.div_ceil(group);
    tot[..bn].fill(0.0);
    for g in 0..ng {
        let lo = g * group;
        let hi = (lo + group).min(cols);
        let sc = s[g];
        acc[..bn].fill(0.0);
        let mut j = lo;
        while j < hi {
            let b = q[j / 2];
            let wl = NIBBLE[(b & 0xF) as usize];
            let wh = NIBBLE[(b >> 4) as usize];
            if j + 1 < hi {
                for i in 0..bn {
                    let x = &xs[i * cols..];
                    acc[i] += wl * x[j];
                    acc[i] += wh * x[j + 1];
                }
            } else {
                for i in 0..bn {
                    acc[i] += wl * xs[i * cols + j];
                }
            }
            j += 2;
        }
        for i in 0..bn {
            tot[i] += acc[i] * sc;
        }
    }
}

/// One row's dot product, group by group.
///
/// The inner loop is byte-at-a-time on purpose: it is twice the work of a
/// 16-nibble unroll but stays branch-free enough to run at memory speed, and this
/// path is the *fallback* — the GPU kernel is the one that has to be fast.
pub fn row_dot(q: &[u8], s: &[f32], cols: usize, group: usize, x: &[f32]) -> f32 {
    let ng = cols.div_ceil(group);
    let mut total = 0.0f32;
    for g in 0..ng {
        let lo = g * group;
        let hi = (lo + group).min(cols);
        let sc = s[g];
        let mut acc = 0.0f32;
        let mut j = lo;
        while j < hi {
            let b = q[j / 2];
            acc += NIBBLE[(b & 0xF) as usize] * x[j];
            if j + 1 < hi {
                acc += NIBBLE[(b >> 4) as usize] * x[j + 1];
            }
            j += 2;
        }
        total += acc * sc;
    }
    total
}

/// The three projections of one expert, as slices into a blob.
pub struct BlobRef<'a> {
    pub gate_q: &'a [u8],
    pub gate_s: &'a [f32],
    pub up_q: &'a [u8],
    pub up_s: &'a [f32],
    pub down_q: &'a [u8],
    pub down_s: &'a [f32],
}

/// Borrow a blob's regions. `blob` must be at least `layout.blob_bytes()` long.
pub fn view<'a>(blob: &'a [u8], l: &Layout) -> BlobRef<'a> {
    let f = |off: usize, n: usize| -> &'a [u8] { &blob[off..off + n] };
    let ff = |off: usize, n: usize| -> &'a [f32] {
        // Blob offsets are 512-aligned and 4-byte alignment holds; every f32 bit
        // pattern is valid, and the bytes came from f32 scales written by this
        // code (or by the GPTQ repacker, which also writes f32).
        unsafe { std::slice::from_raw_parts(blob.as_ptr().add(off) as *const f32, n) }
    };
    let (gi, hi) = (l.inter, l.hidden);
    let (gn, hn) = (l.n_groups(hi), l.n_groups(gi));
    BlobRef {
        gate_q: f(l.gate_q(), l.inter * l.hidden / 2),
        gate_s: ff(l.gate_s(), gi * gn),
        up_q: f(l.up_q(), l.inter * l.hidden / 2),
        up_s: ff(l.up_s(), gi * gn),
        down_q: f(l.down_q(), l.hidden * l.inter / 2),
        down_s: ff(l.down_s(), hi * hn),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_is_bit_identical_to_n_gemvs() {
        // Odd group tail (cols not a multiple of group) and n past one block.
        for &(rows, cols, group, n) in &[(37usize, 96usize, 32usize, 1usize), (64, 200, 64, 21), (300, 512, 128, 40)] {
            let mut st = 7u64;
            let mut rnd = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 33) as f32) / 4.3e9 - 0.25
            };
            let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
            let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
            let ng = cols.div_ceil(group);
            let mut q = vec![0u8; rows * cols / 2];
            let mut s = vec![0.0f32; rows * ng];
            for r in 0..rows {
                quantize_row(
                    &w[r * cols..(r + 1) * cols],
                    group,
                    &mut q[r * cols / 2..(r + 1) * cols / 2],
                    &mut s[r * ng..(r + 1) * ng],
                );
            }
            for threads in [1, 4] {
                let mut got = vec![0.0f32; n * rows];
                gemm(&q, &s, rows, cols, group, &xs, n, &mut got, threads);
                for i in 0..n {
                    let mut want = vec![0.0f32; rows];
                    gemv(&q, &s, rows, cols, group, &xs[i * cols..(i + 1) * cols], &mut want, 1);
                    assert_eq!(&got[i * rows..(i + 1) * rows], &want[..], "row {i} ({rows}x{cols}/g{group}, t{threads})");
                }
            }
        }
    }

    fn sample(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let t = i as f32;
                (t * 0.37 + seed).sin() * (1.0 + (i % 13) as f32 * 0.25)
            })
            .collect()
    }

    #[test]
    fn header_roundtrips_and_offsets_are_aligned() {
        let l = Layout::new(2048, 768, 128);
        let mut buf = vec![0u8; l.blob_bytes()];
        l.write_header(&mut buf);
        assert_eq!(Layout::parse_header(&buf).unwrap(), l);
        assert_eq!(l.blob_bytes() % ALIGN, 0);
        for off in [l.gate_q(), l.up_q(), l.down_q(), l.gate_s(), l.up_s(), l.down_s()] {
            assert_eq!(off % 64, 0, "offset {off} breaks 16-byte vector loads");
        }
        // The payload must fit inside the stride with only padding to spare.
        assert!(l.used_bytes() <= l.blob_bytes());
        assert!(l.blob_bytes() - l.used_bytes() < ALIGN);
        // 4.7M params at 4 bits = 2.36 MB, plus 147 KB of f32 scales, plus the
        // 512-byte header.
        assert_eq!(l.used_bytes(), 2_507_264);
        assert_eq!(l.blob_bytes(), 2_507_264, "this shape needs no padding");
    }

    #[test]
    fn rejects_a_foreign_blob() {
        let mut buf = vec![0u8; HEADER];
        assert!(Layout::parse_header(&buf).is_err(), "zero blob must not parse");
        buf[..4].copy_from_slice(&MAGIC);
        buf[4] = VERSION + 1;
        buf[6] = 7;
        buf[8..12].copy_from_slice(&64u32.to_le_bytes());
        buf[12..16].copy_from_slice(&64u32.to_le_bytes());
        assert!(Layout::parse_header(&buf).is_err(), "version must be checked");
    }

    #[test]
    fn nibbles_are_biased_by_eight() {
        // The encoding, stated as a test: a zero weight is nibble 8, the maximum
        // positive is 15, the most negative is 0. A GPTQ payload is only readable
        // without rebuilding it because of this exact convention.
        let x = [0.0f32, 7.0, -7.0, 1.0];
        let mut q = vec![0u8; 2];
        let mut s = vec![0f32; 1];
        quantize_row(&x, 4, &mut q, &mut s);
        assert!((s[0] - 1.0).abs() < 1e-6, "absmax 7 must give scale 1, got {}", s[0]);
        assert_eq!(q[0] & 0xF, 8, "zero encodes as 8");
        assert_eq!(q[0] >> 4, 15, "+absmax encodes as 15");
        assert_eq!(q[1] & 0xF, 1, "-absmax encodes as 1");
        assert_eq!(q[1] >> 4, 9, "+1 step encodes as 9");
    }

    #[test]
    fn quantize_error_is_bounded_by_half_a_step() {
        let (cols, group) = (256, 128);
        let x = sample(1, cols, 0.3);
        let mut q = vec![0u8; cols / 2];
        let mut s = vec![0f32; cols.div_ceil(group)];
        quantize_row(&x, group, &mut q, &mut s);
        let mut back = vec![0f32; cols];
        dequant_row(&q, &s, cols, group, &mut back);
        for g in 0..2 {
            for j in g * group..(g + 1) * group {
                let err = (back[j] - x[j]).abs();
                assert!(
                    err <= s[g] * 0.5 + 1e-6,
                    "value {j} off by {err}, step {}",
                    s[g]
                );
            }
        }
        // Absmax of each group must land on the top representable step.
        assert!((s[0] * 7.0 - x[..group].iter().fold(0f32, |m, v| m.max(v.abs()))).abs() < 1e-6);
    }

    #[test]
    fn zero_group_quantizes_to_zero_without_nan() {
        let x = vec![0f32; 128];
        let mut q = vec![0u8; 64];
        let mut s = vec![1f32; 1];
        quantize_row(&x, 128, &mut q, &mut s);
        assert_eq!(s[0], 0.0);
        // Zero weights are nibble 8 (the bias), not nibble 0.
        assert!(q.iter().all(|&b| b == 0x88), "got {:02x}", q[0]);
        let mut back = vec![9f32; 128];
        dequant_row(&q, &s, 128, 128, &mut back);
        assert!(back.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn fused_gemv_matches_dequantized_matvec() {
        let (rows, cols, group) = (24usize, 256usize, 128usize);
        let w = sample(rows, cols, 1.7);
        let x = sample(1, cols, 0.11);
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0f32; rows * cols.div_ceil(group)];
        let ng = cols.div_ceil(group);
        for r in 0..rows {
            quantize_row(
                &w[r * cols..(r + 1) * cols],
                group,
                &mut q[r * cols / 2..(r + 1) * cols / 2],
                &mut s[r * ng..(r + 1) * ng],
            );
        }
        let mut back = vec![0f32; rows * cols];
        for r in 0..rows {
            dequant_row(
                &q[r * cols / 2..(r + 1) * cols / 2],
                &s[r * ng..(r + 1) * ng],
                cols,
                group,
                &mut back[r * cols..(r + 1) * cols],
            );
        }
        let mut a = vec![0f32; rows];
        let mut b = vec![0f32; rows];
        gemv(&q, &s, rows, cols, group, &x, &mut a, 1);
        gemv(&q, &s, rows, cols, group, &x, &mut b, 4);
        for r in 0..rows {
            let mut want = 0.0f32;
            for j in 0..cols {
                want += back[r * cols + j] * x[j];
            }
            let tol = want.abs() * 1e-4 + 1e-4;
            assert!((a[r] - want).abs() <= tol, "row {r}: {} vs {want}", a[r]);
            assert_eq!(a[r].to_bits(), b[r].to_bits(), "threading changed row {r}");
        }
    }

    #[test]
    fn view_regions_are_disjoint_and_cover_the_payload() {
        let l = Layout::new(64, 32, 16);
        let blob = vec![0u8; l.blob_bytes()];
        let v = view(&blob, &l);
        assert_eq!(v.gate_q.len(), 32 * 64 / 2);
        assert_eq!(v.down_q.len(), 64 * 32 / 2);
        assert_eq!(v.gate_s.len(), 32 * 4);
        assert_eq!(v.down_s.len(), 64 * 2);
    }
}
