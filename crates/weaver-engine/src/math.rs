//! f32 kernels. Small, obvious, and the reference the CUDA path must match.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads used by `matvec`. `0` means ask the OS once.
///
/// A decode step is one GEMV per projection, so its speed is set by how fast the
/// weights can be streamed: single-threaded it was 17.2 GB/s on both real
/// checkpoints tested, which is one core's memory bandwidth and not a compute
/// limit. Spreading rows over cores is the difference between that and the
/// machine's aggregate bandwidth.
static THREADS: AtomicUsize = AtomicUsize::new(0);

/// `0` restores auto-detection.
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

fn auto_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| *n > 0)
            // Measured on this box: 1/2/4/8/16 threads gave SmolLM2 36.5/34.7/
            // 33.2/35.0/29.8 tok/s and Qwen2.5-0.5B 10.2/10.6/12.0/12.1/11.5.
            // Past 4 the spawn cost per matvec cancels the gain.
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(4)
            })
    })
}

pub fn threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => auto_threads(),
        n => n,
    }
}

/// Below this many multiply-adds, spawning threads costs more than it saves.
const PAR_MIN: usize = 1 << 17;

/// `a * b + c`, fused when the target has FMA (`.cargo/config.toml` builds for
/// the host CPU), and the plain two-op form otherwise — never a libm call.
#[inline(always)]
pub fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

/// Lanes per step of [`dot`]: two 8-wide AVX registers, so two independent FMA
/// chains are in flight and the loop is not bound by one chain's latency.
const DOT_LANES: usize = 16;

/// Dot product, sixteen accumulators so the compiler can keep two AVX2 FMA
/// chains in flight. The summation order is fixed (lane-wise, then a pairwise
/// fold, then the tail), so results do not depend on threading.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = [0.0f32; DOT_LANES];
    let ca = a.chunks_exact(DOT_LANES);
    let cb = b.chunks_exact(DOT_LANES);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for j in 0..DOT_LANES {
            s[j] = fmadd(x[j], y[j], s[j]);
        }
    }
    let mut tail = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        tail = fmadd(*x, *y, tail);
    }
    let mut w = DOT_LANES / 2;
    while w > 0 {
        for j in 0..w {
            s[j] += s[j + w];
        }
        w /= 2;
    }
    s[0] + tail
}

/// `y += a * x`, fused where the target allows.
#[inline]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = fmadd(a, *xi, *yi);
    }
}

/// `out[r] = dot(w[r*cols..(r+1)*cols], x)`, plus optional bias.
/// Rows are independent, so they split cleanly across threads. Each row keeps
/// the same summation order as the sequential path, which is why results are
/// bit-identical either way.
pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    assert_eq!(w.len(), rows * cols, "matvec weight shape");
    assert_eq!(x.len(), cols, "matvec input shape");
    assert!(out.len() >= rows, "matvec output too small");
    // A weight mirrored into VRAM runs on the GPU; everything else stays here, so
    // both paths remain comparable and a failed upload just uses the CPU. Bias is
    // passed through rather than gated on: biased projections are 72 of the ~145
    // calls in a Qwen2.5 decode step, and skipping them quietly kept those on the
    // CPU (the bias add happens device-side in the same launch).
    // A tensor registered at 4 bits runs from VRAM at half the bytes, which on a
    // full card is what makes room for the expert cache. Bias-free only: the q4
    // kernel has no bias add, and biased projections are small enough that bf16 is
    // the better trade.
    if bias.is_none() && crate::gpu::q4_matvec(w, rows, cols, x, out) {
        return;
    }
    if crate::gpu::gemv(w, rows, cols, x, bias, out) {
        return;
    }
    let t = threads().min(rows);
    if t <= 1 || rows * cols < PAR_MIN {
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            out[r] = dot(row, x) + bias.map_or(0.0, |b| b[r]);
        }
        return;
    }
    let per = rows.div_ceil(t);
    std::thread::scope(|s| {
        for (i, chunk) in out[..rows].chunks_mut(per).enumerate() {
            let start = i * per;
            let wc = &w[start * cols..(start + chunk.len()) * cols];
            s.spawn(move || {
                for (r, slot) in chunk.iter_mut().enumerate() {
                    let row = &wc[r * cols..(r + 1) * cols];
                    *slot = dot(row, x) + bias.map_or(0.0, |b| b[start + r]);
                }
            });
        }
    });
}

/// In-place RMSNorm: `x * rsqrt(mean(x^2) + eps) * w`.
///
/// `eps` is inside the sqrt, matching HF's `x * torch.rsqrt(x.pow(2).mean(-1) + eps)`.
pub fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len(), "rmsnorm shape");
    let n = x.len() as f32;
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n + eps).sqrt();
    for (v, wi) in x.iter_mut().zip(w) {
        *v = *v * scale * wi;
    }
}

/// RMSNorm of one head, in place. Same math, applied to a slice.
pub fn rmsnorm_head(x: &mut [f32], w: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len());
    rmsnorm(x, w, eps);
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn softmax_inplace(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x > max {
            max = x;
        }
    }
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        let e = (*x - max).exp();
        *x = e;
        sum += e;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// RoPE (the rotary-half / "neox" convention every HF decoder uses).
///
/// Rotates the first `rotary_dim` of each head in place. `inv_freq[i] =
/// theta^(-2i/rotary_dim)`, angle `= pos * inv_freq[i]`, and the pair `(i, i +
/// rotary_dim/2)` is rotated together — that pairing is the whole convention, and
/// getting it wrong produces a model that runs and outputs garbage.
pub fn rope_inplace(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
) {
    rope_inplace_yarn(x, n_heads, head_dim, rotary_dim, pos, theta, None)
}

/// YaRN, as `transformers`' `_compute_yarn_parameters` computes it.
///
/// A checkpoint's `rope_theta` still sets the base frequencies; YaRN re-maps how
/// fast each one advances. Dimensions below `beta_fast`'s threshold keep
/// extrapolating (unchanged), dimensions past `beta_slow`'s interpolate (divided
/// by `factor`), and the few between are mixed linearly. Decoding a long-context
/// model with plain rope is not slightly wrong: every position past the window
/// the model was extended for gets the wrong angle, and the error grows with
/// position.
///
/// `attn_factor` is the score multiplier that goes with it
/// (`mscale` / `mscale_all_dim`); it is 1.0 for the published DeepSeek V2/V3
/// configs and is carried anyway so a config that sets it is not silently ignored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeScaling {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub orig_max: usize,
    pub attn_factor: f32,
}

impl RopeScaling {
    /// `transformers`' `_yarn_get_mscale`.
    pub fn mscale(scale: f32, mscale: f32) -> f32 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    /// The dimension past which a frequency is interpolated, and the one below
    /// which it is left alone.
    fn bounds(&self, rotary_dim: usize, theta: f32) -> (f32, f32) {
        let dim = rotary_dim as f32;
        let ln_theta = (2.0 * theta.ln()).max(1e-9);
        let corr = |rotations: f32| -> f32 {
            let inner = (self.orig_max as f32 / (rotations * 2.0 * std::f32::consts::PI)).max(1e-9);
            dim * inner.ln() / ln_theta
        };
        let low = corr(self.beta_fast).floor().max(0.0);
        let high = corr(self.beta_slow)
            .ceil()
            .min((rotary_dim.max(2) - 1) as f32)
            .max(low + 1e-3);
        (low, high)
    }

    pub fn inv_freq(&self, i: usize, rotary_dim: usize, theta: f32) -> f32 {
        let plain = theta.powf(-2.0 * i as f32 / rotary_dim as f32);
        let (low, high) = self.bounds(rotary_dim, theta);
        let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
        plain * (1.0 - ramp) + plain / self.factor * ramp
    }
}

pub fn rope_inplace_yarn(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
    yarn: Option<&RopeScaling>,
) {
    assert!(head_dim % 2 == 0, "odd head_dim");
    assert!(rotary_dim <= head_dim && rotary_dim % 2 == 0, "bad rotary_dim");
    let half = rotary_dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| match yarn {
            Some(y) => y.inv_freq(i, rotary_dim, theta),
            None => theta.powf(-2.0 * i as f32 / rotary_dim as f32),
        })
        .collect();
    let ang: Vec<f32> = inv.iter().map(|f| pos as f32 * f).collect();
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let (sin, cos) = ang[i].sin_cos();
            let a = x[base + i];
            let b = x[base + i + half];
            x[base + i] = a * cos - b * sin;
            x[base + i + half] = b * cos + a * sin;
        }
    }
}

/// A projection held at 4 bits: the pager's `q4` payload, and its device copy.
///
/// The payload is exactly what `weaver_pager::q4` stores for an expert: nibbles
/// biased by eight (`value = (nibble - 8) * scale`), two per byte, low nibble
/// first, and one f32 scale per group of `group` weights along the input
/// dimension, in row-major `[rows][groups]` order. That is the same encoding a
/// GPTQ checkpoint uses, which is why a GPTQ payload can be carried here without
/// a single weight being re-rounded.
///
/// Drop the resident pages of an allocation without unmapping it.
///
/// Interior pages only: the first and last can share a page with allocator
/// metadata, and zeroing that would corrupt the heap. The caller must never
/// read the bytes again. Returns the bytes dropped.
fn drop_pages(ptr: usize, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let page = 4096usize;
    let start = (ptr + page - 1) & !(page - 1);
    let end = (ptr + len) & !(page - 1);
    if end <= start {
        return 0;
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_DONTNEED: i32 = 4;
        // SAFETY: `start..end` is a page-aligned range inside the allocation.
        // The mapping stays; only the backing pages are dropped.
        let ok = unsafe { madvise(start as *mut core::ffi::c_void, end - start, MADV_DONTNEED) } == 0;
        if ok {
            return (end - start) as u64;
        }
    }
    0
}

/// Header of a token-table cache file: magic, word count, content hash, pad.
/// The pad puts the table's first whole page on a page boundary of the file
/// (the table's own allocation is not page-aligned), which `mmap` needs.
const EMBED_MAGIC: &[u8; 8] = b"WVEMB003";
const EMBED_HDR: usize = 4096;

/// A hash of every word of a bf16 table (FNV-style over 64-bit words). One pass
/// over 0.95 GiB is ~0.2 s; it is what lets a cache file be trusted without
/// reading it back, and no sampled fingerprint can say the same.
fn embed_hash(v: &[u16]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ v.len() as u64;
    let mut words = v.chunks_exact(4);
    for c in &mut words {
        let x = c[0] as u64 | (c[1] as u64) << 16 | (c[2] as u64) << 32 | (c[3] as u64) << 48;
        h = (h ^ x).wrapping_mul(0x100000001b3);
    }
    for &x in words.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    h
}

impl W {
    /// Make a host bf16 table file-backed instead of anonymous: write it once to
    /// `cache`, then map that file over the table's own pages. The bytes are the
    /// same, so nothing computed changes; the pages become clean page cache the
    /// kernel can drop under pressure (and fault back on the next read) instead
    /// of anonymous memory it can only keep. A token table is read one row per
    /// token, so almost none of it needs to stay resident. Returns the bytes no
    /// longer anonymous: 0 when the table is not bf16, is under 64 MiB, or the
    /// cache cannot be written (a read-only model dir, a full disk).
    pub fn map_bf16_from_cache(&self, cache: &std::path::Path) -> u64 {
        #[cfg(target_os = "linux")]
        {
            use std::io::{Read, Write};
            use std::os::fd::AsRawFd;
            extern "C" {
                fn mmap(addr: *mut core::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
                    -> *mut core::ffi::c_void;
            }
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            const MAP_PRIVATE: i32 = 2;
            const MAP_FIXED: i32 = 0x10;
            let page = 4096usize;

            let W::Bf16(v) = self else { return 0 };
            if v.len() * 2 < (64 << 20) {
                return 0;
            }
            let base = v.as_ptr() as usize;
            let start = (base + page - 1) & !(page - 1);
            let end = (base + v.len() * 2) & !(page - 1);
            if end <= start {
                return 0;
            }
            // Bytes from the table's start to its first whole page; the file's
            // data starts at HDR + pad, so that page lands on a page multiple.
            let d = start - base;
            let pad = (page - d % page) % page;
            let hash = embed_hash(v);
            let want_len = (EMBED_HDR + pad + v.len() * 2) as u64;
            let valid = |mut f: &std::fs::File| -> bool {
                let mut hdr = [0u8; 32];
                f.metadata().map(|m| m.len() == want_len).unwrap_or(false)
                    && f.read_exact(&mut hdr).is_ok()
                    && &hdr[..8] == EMBED_MAGIC
                    && u64::from_le_bytes(hdr[8..16].try_into().unwrap()) == v.len() as u64
                    && u64::from_le_bytes(hdr[16..24].try_into().unwrap()) == hash
                    && u64::from_le_bytes(hdr[24..32].try_into().unwrap()) == pad as u64
            };
            let file = match std::fs::File::open(cache) {
                Ok(f) if valid(&f) => f,
                _ => {
                    // Written under a temporary name and renamed, so a crash
                    // cannot leave a truncated file that passes for a cache.
                    let tmp = cache.with_extension("tmp");
                    let ok = (|| -> std::io::Result<()> {
                        let mut f = std::fs::File::create(&tmp)?;
                        let mut hdr = vec![0u8; EMBED_HDR + pad];
                        hdr[..8].copy_from_slice(EMBED_MAGIC);
                        hdr[8..16].copy_from_slice(&(v.len() as u64).to_le_bytes());
                        hdr[16..24].copy_from_slice(&hash.to_le_bytes());
                        hdr[24..32].copy_from_slice(&(pad as u64).to_le_bytes());
                        f.write_all(&hdr)?;
                        // SAFETY: the same allocation viewed as bytes; every
                        // target this builds for is little endian.
                        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
                        f.write_all(bytes)?;
                        f.sync_all()?;
                        std::fs::rename(&tmp, cache)
                    })();
                    if ok.is_err() {
                        let _ = std::fs::remove_file(&tmp);
                        return 0;
                    }
                    match std::fs::File::open(cache) {
                        Ok(f) => f,
                        Err(_) => return 0,
                    }
                }
            };
            let off = (EMBED_HDR + pad + d) as i64;
            // SAFETY: `start..end` is page-aligned and inside this table's
            // allocation, which lives as long as `v`. MAP_FIXED replaces exactly
            // those pages with the same bytes, read from the file; private, so
            // a write (there is none) would not reach the file. Freeing the
            // allocation later unmaps the lot.
            let p = unsafe {
                mmap(
                    start as *mut core::ffi::c_void,
                    end - start,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_FIXED,
                    file.as_raw_fd(),
                    off,
                )
            };
            if p as usize == start {
                return (end - start) as u64;
            }
        }
        let _ = cache;
        0
    }
}

/// The device copy is uploaded once and kept: `gpu::alloc` plus `gpu::copy_in`
/// are the same two calls the pager makes for an expert blob, and the same
/// `gpu::q4_gemv` kernel reads it. Nothing here re-quantizes anything — the
/// bytes that arrive on the card are the bytes the solver produced.
#[derive(Debug)]
pub struct Q4Weight {
    /// `rows * cols / 2` bytes: two nibbles per weight.
    pub q: Vec<u8>,
    /// `rows * ceil(cols / group)` scales.
    pub s: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    /// The order the columns are in, if the solver permuted them.
    ///
    /// Empty is the natural order. Otherwise the payload's columns are in
    /// GPTQ's act-order, and whoever multiplies it has to put the input in the
    /// same order -- the dot product is the same dot product with the columns
    /// relabelled.
    pub perm: Vec<u16>,
    /// `(nibbles, scales)` device addresses, once uploaded.
    dev: std::sync::Mutex<Option<(u64, u64)>>,
}

impl Clone for Q4Weight {
    fn clone(&self) -> Self {
        // A clone carries the payload and nothing else: the device copy belongs
        // to the allocation, and a second one would have to be uploaded again.
        Q4Weight {
            q: self.q.clone(),
            s: self.s.clone(),
            rows: self.rows,
            cols: self.cols,
            group: self.group,
            perm: self.perm.clone(),
            dev: std::sync::Mutex::new(None),
        }
    }
}

impl Drop for Q4Weight {
    fn drop(&mut self) {
        if let Ok(mut g) = self.dev.lock() {
            if let Some((dq, ds)) = g.take() {
                crate::gpu::free_ptr(dq);
                crate::gpu::free_ptr(ds);
            }
        }
    }
}

impl Q4Weight {
    pub fn new(q: Vec<u8>, s: Vec<f32>, rows: usize, cols: usize, group: usize) -> Self {
        Self::with_perm(q, s, rows, cols, group, Vec::new())
    }

    /// A payload whose columns are in a permuted order.
    pub fn with_perm(
        q: Vec<u8>,
        s: Vec<f32>,
        rows: usize,
        cols: usize,
        group: usize,
        perm: Vec<u16>,
    ) -> Self {
        assert_eq!(q.len(), rows * cols / 2, "q4 payload: nibble count");
        assert!(group > 0 && group.is_power_of_two(), "q4 group must be a power of two");
        assert!(perm.is_empty() || perm.len() == cols, "q4 permutation width");
        Q4Weight { q, s, rows, cols, group, perm, dev: std::sync::Mutex::new(None) }
    }

    /// The device copy of this payload, uploaded on first use.
    ///
    /// Returns `None` when there is no card, or when the card is out of memory —
    /// the caller then runs the host path, which computes the same numbers out
    /// of the same nibbles.
    pub fn device(&self) -> Option<(u64, u64)> {
        let mut g = self.dev.lock().ok()?;
        if let Some(v) = *g {
            return Some(v);
        }
        if !crate::gpu::init() || self.q.is_empty() {
            return None;
        }
        let dq = crate::gpu::alloc(self.q.len())?;
        let ds = crate::gpu::alloc(self.s.len() * 4)?;
        // SAFETY: `s` is a live f32 slice; this view is exactly its bytes.
        let sb = unsafe {
            std::slice::from_raw_parts(self.s.as_ptr() as *const u8, self.s.len() * 4)
        };
        if !crate::gpu::copy_in(dq, &self.q) || !crate::gpu::copy_in(ds, sb) {
            crate::gpu::free_ptr(dq);
            crate::gpu::free_ptr(ds);
            return None;
        }
        *g = Some((dq, ds));
        Some((dq, ds))
    }

    /// Bytes this payload holds on the card, once [`Self::device`] has run.
    ///
    /// The payload's device copy is owned here rather than by the global mirror
    /// map, so the mirror's byte counter cannot see it; callers that report
    /// VRAM use this to include it.
    pub fn device_bytes(&self) -> usize {
        let up = self.dev.lock().map(|g| g.is_some()).unwrap_or(false);
        if up {
            self.q.len() + self.s.len() * 4
        } else {
            0
        }
    }

    /// Drop the host nibbles and scales once the device copy exists. The
    /// device lookup checks its cached pointers before the host payload, so a
    /// released host copy still serves every GPU matvec.
    pub fn release_host_pages(&self) -> u64 {
        let uploaded = self.dev.lock().map(|g| g.is_some()).unwrap_or(false);
        if !uploaded {
            return 0;
        }
        let mut freed = drop_pages(self.q.as_ptr() as usize, self.q.len());
        freed += drop_pages(self.s.as_ptr() as usize, self.s.len() * 4);
        freed
    }

    /// Expand one row back to f32, in the natural column order.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let cols = self.cols;
        let ng = cols.div_ceil(self.group);
        let q = &self.q[r * cols / 2..(r + 1) * cols / 2];
        let s = &self.s[r * ng..(r + 1) * ng];
        if self.perm.is_empty() {
            weaver_pager::q4::dequant_row(q, s, cols, self.group, out);
            return;
        }
        let mut tmp = vec![0.0f32; cols];
        weaver_pager::q4::dequant_row(q, s, cols, self.group, &mut tmp);
        for (k, &c) in self.perm.iter().enumerate() {
            out[c as usize] = tmp[k];
        }
    }

    /// The input, in the order the payload's columns are in.
    pub fn permuted_input(&self, x: &[f32]) -> Option<Vec<f32>> {
        if self.perm.is_empty() {
            return None;
        }
        let mut out = vec![0.0f32; self.cols];
        for (k, &c) in self.perm.iter().enumerate() {
            out[k] = x[c as usize];
        }
        Some(out)
    }
}

/// A dense projection's host storage: exact f32, bf16, or 4 bits.
///
/// The 35B's dense half is 9.3 GB as f32 and this box leaves 8.9 GB free, so the
/// host copy can be half width while the arithmetic stays f32: a matvec widens
/// only the rows it touches. With a GPU mirror the widening never happens at all,
/// because the device copy is already bf16 — so narrowing buys RAM and nothing
/// else. Off by default (`WEAVER_HOST_BF16=1`), which keeps every model that
/// already worked bit-identical.
///
/// [`W::Q4`] is the third width: a projection that was quantized *before* it
/// reached the engine, either because the checkpoint shipped it that way (a
/// GPTQ checkpoint) or because a calibration pass quantized it (see
/// [`crate::gptq_solve`]). The payload is carried as-is; nothing is re-rounded
/// on the way to the card.
#[derive(Clone, Debug)]
pub enum W {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    Q4(Q4Weight),
}

pub fn host_bf16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_HOST_BF16").map(|v| v == "1").unwrap_or(false))
}

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// IEEE-754 binary16 → binary32.
///
/// Hand-rolled, because the crate has no dependencies and `f16` is not in
/// std. Subnormals are the only interesting case: normalize the mantissa and
/// adjust the exponent (a binary16 subnormal has value `mant * 2^-24`).
///
/// These are the bits `weaver_model::safetensors::f16_to_f32` produces, for
/// every one of the 65536 inputs — the test in this file says so rather than
/// leaving it to be believed.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let x = h as u32;
    let sign = (x & 0x8000) << 16;
    let exp = (x >> 10) & 0x1f;
    let mant = x & 0x3ff;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: `mant * 2^-24`, normalized into an f32.
        let k = 31 - mant.leading_zeros();
        let e = 127 - 24 + k;
        let f = (mant << (10 - k)) & 0x3ff;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 0x1f {
        // Infinity or NaN. The mantissa moves up unchanged.
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    // Normal: rebias the exponent (15 → 127), widen the mantissa (10 → 23).
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Widen a run of binary16 values into `dst`.
///
/// Straight-line code — a shift, an add and two masks — which the compiler
/// can vectorize. The special values (subnormals, infinities, NaNs) are rare
/// enough in a KV cache to be worth a second pass, and that pass only runs if
/// one of them is actually there.
pub fn f16_row_to_f32(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let mut special = 0u32;
    for (d, h) in dst.iter_mut().zip(src) {
        let x = *h as u32;
        let exp = (x >> 10) & 0x1f;
        // exp == 0 is zero or subnormal, exp == 31 is infinity or NaN.
        special |= (exp.wrapping_sub(1) >= 30) as u32;
        *d = f32::from_bits(((x & 0x8000) << 16) | ((exp + 112) << 23) | ((x & 0x3ff) << 13));
    }
    if special != 0 {
        // One of the values was special: redo the row exactly.
        for (d, h) in dst.iter_mut().zip(src) {
            *d = f16_to_f32(*h);
        }
    }
}

/// Widen a run of bfloat16 values into `dst`.
pub fn bf16_row_to_f32(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, h) in dst.iter_mut().zip(src) {
        *d = bf16_to_f32(*h);
    }
}

/// `v / 2^shift`, rounded to nearest with ties to even.
#[inline]
fn round_shift(v: u64, shift: u32) -> u64 {
    if shift == 0 {
        return v;
    }
    let q = v >> shift;
    let rem = v & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// IEEE-754 binary32 → binary16, rounded to nearest with ties to even.
///
/// The narrowing the KV cache does when it is not `f32`. Values too large
/// for binary16 become infinity; values too small become zero or the
/// smallest subnormal.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        // Infinity stays infinity; NaN stays NaN, and quiet.
        return if mant == 0 { sign | 0x7c00 } else { sign | 0x7e00 };
    }
    // The unbiased f32 exponent, and the 24-bit significand.
    let (e32, sig) = if exp == 0 {
        // An f32 subnormal: far below binary16's range.
        (-126, mant)
    } else {
        (exp - 127, mant | 0x0080_0000)
    };
    let e16 = e32 + 15;
    if e16 >= 0x1f {
        // Too large for binary16.
        return sign | 0x7c00;
    }
    if e16 <= 0 {
        // A binary16 subnormal: the quantum is 2^-24.
        let shift = 14 - e16;
        if shift >= 25 {
            // Below half a quantum: zero.
            return sign;
        }
        let m = round_shift(sig as u64, shift as u32);
        if m >= 0x400 {
            // Rounded up into the smallest normal.
            return sign | 0x0400;
        }
        return sign | m as u16;
    }
    // Normal: a 24-bit significand down to 11 bits (one implicit, ten stored).
    let m = round_shift(sig as u64, 13);
    if m >= 0x800 {
        // The significand carried into the exponent.
        let e = e16 + 1;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((e16 as u16) << 10) | ((m & 0x3ff) as u16)
}

/// IEEE-754 binary32 → bfloat16, rounded to nearest with ties to even.
///
/// The top sixteen bits of the f32, with the rounding IEEE asks for. NaN
/// stays NaN.
///
/// The engine's own conversion, not `crate::gpu::to_bf16`: the CUDA backend
/// rounds and the CPU-only stub truncates, and a KV cache must not depend on
/// which backend the box was built with.
pub fn f32_to_bf16(x: f32) -> u16 {
    weaver_model::safetensors::f32_to_bf16(x)
}

/// f32 → bf16 for a whole tensor, split across cores when it is large.
///
/// The embedding table is the one tensor that is always read at full width, and
/// on the 122B it is 763 M values: a serial conversion spent seconds here.
fn to_bf16_values(v: &[f32]) -> Vec<u16> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(v.len().max(1));
    let threads = if v.len() >= (1 << 20) { threads } else { 1 };
    let mut out = vec![0u16; v.len()];
    if threads > 1 {
        let chunk = v.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for (src, dst) in v.chunks(chunk).zip(out.chunks_mut(chunk)) {
                scope.spawn(move || {
                    for (o, &x) in dst.iter_mut().zip(src) {
                        *o = crate::gpu::to_bf16(x);
                    }
                });
            }
        });
    } else {
        for (o, &x) in out.iter_mut().zip(v) {
            *o = crate::gpu::to_bf16(x);
        }
    }
    out
}

impl W {
    /// Host storage for a freshly read matrix.
    pub fn load(v: Vec<f32>) -> W {
        if host_bf16() {
            W::Bf16(to_bf16_values(&v))
        } else {
            W::F32(v)
        }
    }

    pub fn len(&self) -> usize {
        match self {
            W::F32(v) => v.len(),
            W::Bf16(v) => v.len(),
            W::Q4(q) => q.rows * q.cols,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop the resident pages of a host copy whose 4-bit device mirror is
    /// already registered. The q4 map is keyed by this allocation's address,
    /// so the virtual range must stay; only the pages go. Interior pages only:
    /// the first and last can share a page with allocator metadata.
    ///
    /// Returns the bytes released. The host bytes must not be read again; the
    /// GPU path resolves the device payload from the address.
    pub fn release_host_pages(&self) -> u64 {
        match self {
            W::F32(v) => drop_pages(v.as_ptr() as usize, v.len() * 4),
            W::Bf16(v) => drop_pages(v.as_ptr() as usize, v.len() * 2),
            W::Q4(q) => q.release_host_pages(),
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            W::F32(v) => Some(v),
            _ => None,
        }
    }

    /// A copy of the weights as f32.
    ///
    /// The GPTQ solver works in f32 whatever the host width is; a bf16 host
    /// copy is widened here, one matrix at a time.
    pub fn f32_copy(&self) -> Vec<f32> {
        match self {
            W::F32(v) => v.clone(),
            W::Bf16(v) => v.iter().map(|&h| bf16_to_f32(h)).collect(),
            W::Q4(q) => {
                let mut out = vec![0.0f32; q.rows * q.cols];
                let mut row = vec![0.0f32; q.cols];
                for r in 0..q.rows {
                    q.dequant_row(r, &mut row);
                    out[r * q.cols..(r + 1) * q.cols].copy_from_slice(&row);
                }
                out
            }
        }
    }

    /// Row `r` widened into `out` (used by the token table lookup).
    pub fn row_into(&self, r: usize, cols: usize, out: &mut [f32]) {
        match self {
            W::F32(v) => out.copy_from_slice(&v[r * cols..(r + 1) * cols]),
            W::Bf16(v) => {
                for (o, h) in out.iter_mut().zip(&v[r * cols..(r + 1) * cols]) {
                    *o = bf16_to_f32(*h);
                }
            }
            // A quantized token table is read one row at a time, so the row is
            // expanded here and thrown away: the lookup is a row copy, not a
            // matvec, and the table is never touched twice.
            W::Q4(q) => q.dequant_row(r, out),
        }
    }
}

impl From<Vec<f32>> for W {
    fn from(v: Vec<f32>) -> Self {
        W::F32(v)
    }
}

/// Host bf16 `out = W x`, with the rows split across threads. The bf16 path
/// used to widen every row on one thread while the f32 path was parallel; that
/// made the default storage width the slowest one.
fn matvec_bf16(v: &[u16], rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    let run = |start: usize, chunk: &mut [f32], row: &mut [f32]| {
        for (r, slot) in chunk.iter_mut().enumerate() {
            let row_bf = &v[(start + r) * cols..(start + r + 1) * cols];
            for (o, h) in row.iter_mut().zip(row_bf) {
                *o = bf16_to_f32(*h);
            }
            *slot = dot(row, x) + bias.map_or(0.0, |b| b[start + r]);
        }
    };
    let t = threads().min(rows);
    if t <= 1 || rows * cols < PAR_MIN {
        let mut row = vec![0.0f32; cols];
        run(0, &mut out[..rows], &mut row);
        return;
    }
    let per = rows.div_ceil(t);
    std::thread::scope(|s| {
        for (i, chunk) in out[..rows].chunks_mut(per).enumerate() {
            let start = i * per;
            s.spawn(move || {
                let mut row = vec![0.0f32; cols];
                run(start, chunk, &mut row);
            });
        }
    });
}

/// `matvec` for a possibly-narrowed weight.
pub fn matvec_w(w: &W, rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    assert_eq!(w.len(), rows * cols, "matvec weight shape");
    match w {
        W::F32(v) => matvec(v, rows, cols, x, bias, out),
        W::Bf16(v) => {
            // 4 bits on the device beats the bf16 mirror: same values, half the
            // bytes. Bias-free only, because the q4 kernel has no bias add.
            if bias.is_none() && crate::gpu::q4_matvec_bf16(v, rows, cols, x, out) {
                return;
            }
            // A resident mirror means the widening never happens.
            if crate::gpu::gemv_bf16(v, rows, cols, x, bias, out) {
                return;
            }
            assert_eq!(x.len(), cols, "matvec input shape");
            assert!(out.len() >= rows, "matvec output too small");
            matvec_bf16(v, rows, cols, x, bias, out);
        }
        // A projection that arrived already quantized. The payload goes to the
        // card as it is — no re-rounding, no second scale — and the kernel
        // computes the same product the host path would.
        W::Q4(q) => {
            assert_eq!(x.len(), cols, "matvec input shape");
            assert!(out.len() >= rows, "matvec output too small");
            // A permuted payload wants the input in the same order: the dot
            // product is the same dot product with the columns relabelled.
            let permuted = q.permuted_input(x);
            let xv = permuted.as_deref().unwrap_or(x);
            if let Some((dq, ds)) = q.device() {
                if crate::gpu::q4_gemv(dq, ds, rows, cols, q.group, xv, out) {
                    add_bias(out, rows, bias);
                    return;
                }
            }
            // No card, or the card refused: the same nibbles, expanded inside the
            // dot product on the host.
            if !crate::cpu_experts::gemv(&q.q, &q.s, rows, cols, q.group, xv, out) {
                weaver_pager::q4::gemv(&q.q, &q.s, rows, cols, q.group, xv, out, threads());
            }
            add_bias(out, rows, bias);
        }
    }
}

/// Input rows handled per pass over a weight row, at most.
const MM_NB: usize = 16;

/// How many input rows to hold in cache per pass: about half a P-core's L2.
fn mm_block(cols: usize) -> usize {
    ((512 * 1024) / (cols.max(1) * 4)).clamp(1, MM_NB)
}

/// The host side of a batched projection, split over weight rows.
///
/// `tile(r0, r1, dst, ld)` fills `dst[i*ld + (r - r0)]` for `r0 <= r < r1` and
/// every input `i`. Each thread writes its own tile, scattered back afterwards
/// (`n * rows` copies against `n * rows * cols` multiply-adds).
fn mm_rows<F>(rows: usize, cols: usize, n: usize, out: &mut [f32], tile: F)
where
    F: Fn(usize, usize, &mut [f32], usize) + Sync,
{
    let t = threads().min(rows);
    if t <= 1 || rows * cols * n < PAR_MIN {
        tile(0, rows, out, rows);
        return;
    }
    let per = rows.div_ceil(t);
    let parts: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..rows)
            .step_by(per)
            .map(|r0| {
                let r1 = (r0 + per).min(rows);
                let tile = &tile;
                s.spawn(move || {
                    let mut buf = vec![0.0f32; n * (r1 - r0)];
                    tile(r0, r1, &mut buf, r1 - r0);
                    (r0, r1, buf)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("matmul worker")).collect()
    });
    for (r0, r1, buf) in parts {
        let w = r1 - r0;
        for i in 0..n {
            out[i * rows + r0..i * rows + r1].copy_from_slice(&buf[i * w..(i + 1) * w]);
        }
    }
}

/// The batched device paths: every input row in one tensor-core GEMM, when the
/// weight lives on the card in a form the GEMM reads (4-bit, or bf16) and the
/// batch is at least [`crate::gpu::gemm_min_rows`] long.
///
/// `false` means nothing ran, and the per-row dispatch below decides. The
/// results are not bit-identical to the per-row GEMV — the tensor cores take
/// fp16 inputs — and the bound they meet is in `gpu/cuda/kernels.rs`.
/// Rows per device GEMM call. The staging buffers (pinned host and device)
/// are sized by the call, so an 8k-token prefill chunk through an 8192-wide
/// projection would otherwise stage 256 MiB each way on a card whose expert
/// cache leaves a few hundred MiB free. `WEAVER_GEMM_ROWS` overrides.
///
/// 512, not 1024: measured on the 35B at a 4k-token chunk, 1024 rows of the
/// attention out-projection's staging did not fit beside the prefill buffers,
/// so the call fell back to one GEMV per row (3.36 s against 0.86 s over an
/// 8k prefill) and left an out-of-memory error behind for the next launch.
fn gpu_batch_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_GEMM_ROWS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(512)
    })
}

/// [`gpu_batch_one`] over sub-batches of [`gpu_batch_rows`]. All or nothing:
/// a refusal part-way leaves `out` to be overwritten by the caller's host path.
fn gpu_batch(w: &W, rows: usize, cols: usize, xs: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) -> bool {
    let sub = gpu_batch_rows();
    if n <= sub {
        return gpu_batch_one(w, rows, cols, xs, n, bias, out);
    }
    let mut r0 = 0;
    while r0 < n {
        let m = sub.min(n - r0);
        if !gpu_batch_one(w, rows, cols, &xs[r0 * cols..(r0 + m) * cols], m, bias, &mut out[r0 * rows..(r0 + m) * rows]) {
            return false;
        }
        r0 += m;
    }
    true
}

fn gpu_batch_one(w: &W, rows: usize, cols: usize, xs: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) -> bool {
    match w {
        W::F32(v) => crate::gpu::matmul(v, rows, cols, xs, n, bias, out),
        W::Bf16(v) => crate::gpu::matmul_bf16(v, rows, cols, xs, n, bias, out),
        W::Q4(q) => {
            if n < crate::gpu::gemm_min_rows() {
                return false;
            }
            let Some((dq, ds)) = q.device() else { return false };
            let permuted: Option<Vec<f32>> = (!q.perm.is_empty()).then(|| {
                let mut p = vec![0.0f32; n * cols];
                for i in 0..n {
                    let x = &xs[i * cols..(i + 1) * cols];
                    for (k, &c) in q.perm.iter().enumerate() {
                        p[i * cols + k] = x[c as usize];
                    }
                }
                p
            });
            let xv = permuted.as_deref().unwrap_or(&xs[..n * cols]);
            if !crate::gpu::q4_gemm(dq, ds, rows, cols, q.group, xv, n, None, out) {
                return false;
            }
            for i in 0..n {
                add_bias(&mut out[i * rows..(i + 1) * rows], rows, bias);
            }
            true
        }
    }
}

/// The device paths `matvec_w` would take for this weight, tried on one row.
///
/// `true` means the row was computed on the card, so the rest should go there
/// too; `false` means nothing ran and the host path owns the whole batch. The
/// order of the attempts is `matvec_w`'s own, so which processor computes a
/// projection does not depend on whether it was called batched.
fn gpu_row(w: &W, rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) -> bool {
    match w {
        W::F32(v) => {
            (bias.is_none() && crate::gpu::q4_matvec(v, rows, cols, x, out))
                || crate::gpu::gemv(v, rows, cols, x, bias, out)
        }
        W::Bf16(v) => {
            (bias.is_none() && crate::gpu::q4_matvec_bf16(v, rows, cols, x, out))
                || crate::gpu::gemv_bf16(v, rows, cols, x, bias, out)
        }
        W::Q4(q) => {
            let Some((dq, ds)) = q.device() else { return false };
            let permuted = q.permuted_input(x);
            let xv = permuted.as_deref().unwrap_or(x);
            if crate::gpu::q4_gemv(dq, ds, rows, cols, q.group, xv, out) {
                add_bias(out, rows, bias);
                true
            } else {
                false
            }
        }
    }
}

/// `matvec` over `n` input rows: `out[i*rows + r] = w[r] . xs[i] (+ bias[r])`.
///
/// Prefill used to call `matvec` once per token, which streams the whole weight
/// matrix from memory once per token. This reads each weight row once per block
/// of input rows held in cache. Every output is `dot(row, x)` exactly as
/// `matvec` computes it, so the results are bit-identical to `n` calls; only
/// the number of times the weights cross the memory bus changes.
pub fn matmul(
    w: &[f32],
    rows: usize,
    cols: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(w.len(), rows * cols, "matmul weight shape");
    assert!(xs.len() >= n * cols, "matmul input shape");
    assert!(out.len() >= n * rows, "matmul output too small");
    if n == 0 {
        return;
    }
    if n > 1 && crate::gpu::matmul(w, rows, cols, xs, n, bias, out) {
        return;
    }
    if n == 1 || (bias.is_none() && crate::gpu::q4_matvec(w, rows, cols, &xs[..cols], &mut out[..rows]))
        || crate::gpu::gemv(w, rows, cols, &xs[..cols], bias, &mut out[..rows])
    {
        // Decode, or a weight the card holds: the per-row path, unchanged.
        let start = if n == 1 { 0 } else { 1 };
        for i in start..n {
            matvec(w, rows, cols, &xs[i * cols..(i + 1) * cols], bias, &mut out[i * rows..(i + 1) * rows]);
        }
        return;
    }
    let nb = mm_block(cols);
    mm_rows(rows, cols, n, out, |r0, r1, dst, ld| {
        for b0 in (0..n).step_by(nb) {
            let bn = nb.min(n - b0);
            for r in r0..r1 {
                let row = &w[r * cols..(r + 1) * cols];
                let b = bias.map_or(0.0, |b| b[r]);
                for i in b0..b0 + bn {
                    dst[i * ld + (r - r0)] = dot(row, &xs[i * cols..(i + 1) * cols]) + b;
                }
            }
        }
    });
}

/// [`matmul`] for a possibly-narrowed weight: [`matvec_w`] over `n` rows.
///
/// A weight the card holds runs row by row on the card exactly as before. On
/// the host each weight row is read (and for bf16 widened, for q4 decoded)
/// once per block of inputs, and every output is the same sum in the same order
/// as `matvec_w`'s host path.
///
/// Which copy a bf16 weight uses when the card has both (its bf16 mirror and a
/// 4-bit shed copy) depends on the batch: a batch the tensor-core GEMM takes
/// reads the bf16 mirror; a batch it declines (too few rows) goes row by row
/// through [`matvec_w`], which prefers the 4-bit copy as decode does. So a
/// short prompt is computed like decode and a long one like prefill; both are
/// the model's measured configurations (the 4-bit dense half costs +1.55% PPL
/// on Inkling).
pub fn matmul_w(
    w: &W,
    rows: usize,
    cols: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(w.len(), rows * cols, "matmul weight shape");
    assert!(xs.len() >= n * cols, "matmul input shape");
    assert!(out.len() >= n * rows, "matmul output too small");
    if n == 0 {
        return;
    }
    if n > 1 && gpu_batch(w, rows, cols, xs, n, bias, out) {
        return;
    }
    if n == 1 || gpu_row(w, rows, cols, &xs[..cols], bias, &mut out[..rows]) {
        let start = if n == 1 { 0 } else { 1 };
        for i in start..n {
            matvec_w(w, rows, cols, &xs[i * cols..(i + 1) * cols], bias, &mut out[i * rows..(i + 1) * rows]);
        }
        return;
    }
    match w {
        W::F32(v) => matmul(v, rows, cols, xs, n, bias, out),
        W::Bf16(v) => {
            let nb = mm_block(cols);
            mm_rows(rows, cols, n, out, |r0, r1, dst, ld| {
                let mut row = vec![0.0f32; cols];
                for b0 in (0..n).step_by(nb) {
                    let bn = nb.min(n - b0);
                    for r in r0..r1 {
                        for (o, h) in row.iter_mut().zip(&v[r * cols..(r + 1) * cols]) {
                            *o = bf16_to_f32(*h);
                        }
                        let b = bias.map_or(0.0, |b| b[r]);
                        for i in b0..b0 + bn {
                            dst[i * ld + (r - r0)] = dot(&row, &xs[i * cols..(i + 1) * cols]) + b;
                        }
                    }
                }
            });
        }
        W::Q4(q) => q4_host_matmul(q, xs, n, bias, out),
    }
}

/// The host side of [`matmul_w`] for a 4-bit weight: the input put in the
/// payload's column order, then [`weaver_pager::q4::gemm`].
fn q4_host_matmul(q: &Q4Weight, xs: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    let (rows, cols) = (q.rows, q.cols);
    let permuted: Option<Vec<f32>> = (!q.perm.is_empty()).then(|| {
        let mut p = vec![0.0f32; n * cols];
        for i in 0..n {
            let x = &xs[i * cols..(i + 1) * cols];
            for (k, &c) in q.perm.iter().enumerate() {
                p[i * cols + k] = x[c as usize];
            }
        }
        p
    });
    let xv = permuted.as_deref().unwrap_or(&xs[..n * cols]);
    weaver_pager::q4::gemm(&q.q, &q.s, rows, cols, q.group, xv, n, out, threads());
    if bias.is_some() {
        for i in 0..n {
            add_bias(&mut out[i * rows..(i + 1) * rows], rows, bias);
        }
    }
}

/// The q4 kernel has no bias add, so a biased projection gets its bias here.
/// It is `rows` adds against a matvec that just did `rows * cols` multiplies.
#[inline]
fn add_bias(out: &mut [f32], rows: usize, bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (o, v) in out[..rows].iter_mut().zip(b) {
            *o += v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file-backed token table reads back the same words; a cache written for
    /// a different table of the same size is rewritten, not trusted; the same
    /// table again reuses the file; small tables are left alone.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_backed_token_table_is_the_same_table() {
        let n = 40 << 20; // 80 MiB of bf16, over the 64 MiB floor
        let make = |salt: u16| -> Vec<u16> { (0..n).map(|i| (i as u16).wrapping_mul(31).wrapping_add(salt)).collect() };
        let dir = std::env::temp_dir().join(format!("weaver-embed-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("embed_bf16.cache");
        let w = W::Bf16(make(1));
        assert!(w.map_bf16_from_cache(&cache) > 70 << 20);
        let W::Bf16(got) = &w else { unreachable!() };
        assert!(*got == make(1), "mapping changed the table");
        // Same size, one word different (a sampled fingerprint could miss it).
        let mut b = make(1);
        b[n / 3] ^= 1;
        let want_b = b.clone();
        let wb = W::Bf16(b);
        assert!(wb.map_bf16_from_cache(&cache) > 0);
        let W::Bf16(got_b) = &wb else { unreachable!() };
        assert!(*got_b == want_b, "a stale cache was used");
        let wc = W::Bf16(want_b.clone());
        let mtime = std::fs::metadata(&cache).unwrap().modified().unwrap();
        assert!(wc.map_bf16_from_cache(&cache) > 0);
        assert_eq!(std::fs::metadata(&cache).unwrap().modified().unwrap(), mtime, "a valid cache was rewritten");
        let W::Bf16(got_c) = &wc else { unreachable!() };
        assert!(*got_c == want_b);
        assert_eq!(W::Bf16(vec![1u16; 1000]).map_bf16_from_cache(&cache), 0);
        drop((w, wb, wc));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn matvec_matches_naive() {
        let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [0.5f32, -1.0, 2.0];
        let mut out = [0.0f32; 2];
        matvec(&w, 2, 3, &x, Some(&[0.25, -0.5]), &mut out);
        assert!((out[0] - (0.5 - 2.0 + 6.0 + 0.25)).abs() < 1e-6);
        assert!((out[1] - (2.0 - 5.0 + 12.0 - 0.5)).abs() < 1e-6);
    }

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        }
    }

    /// A q4 weight quantized from `w`, optionally with a column permutation.
    fn q4_of(w: &[f32], rows: usize, cols: usize, group: usize, permute: bool) -> Q4Weight {
        let perm: Vec<u16> = if permute { (0..cols as u16).rev().collect() } else { Vec::new() };
        let ng = cols.div_ceil(group);
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0.0f32; rows * ng];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for k in 0..cols {
                row[k] = w[r * cols + if permute { perm[k] as usize } else { k }];
            }
            weaver_pager::q4::quantize_row(&row, group, &mut q[r * cols / 2..(r + 1) * cols / 2], &mut s[r * ng..(r + 1) * ng]);
        }
        Q4Weight::with_perm(q, s, rows, cols, group, perm)
    }

    /// `matmul_w` against `n` calls of `matvec_w`, for every storage kind, with
    /// and without bias, at shapes that use one block, several blocks, and the
    /// threaded split. The host paths are the same sums in the same order, so
    /// the comparison is exact.
    #[test]
    fn matmul_w_matches_n_matvec_w_for_every_width() {
        // (rows, cols, n): tiny, past one input block, threaded, and a
        // wide-cols shape where the block shrinks to a few rows.
        let shapes = [(5usize, 8usize, 1usize), (24, 64, 37), (256, 512, 20), (40, 40000, 7)];
        for &(rows, cols, n) in &shapes {
            let mut rnd = lcg((rows * 131 + cols) as u64);
            let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
            let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
            let bias: Vec<f32> = (0..rows).map(|_| rnd()).collect();
            let mut kinds: Vec<(&str, W)> = vec![
                ("f32", W::F32(w.clone())),
                ("bf16", W::Bf16(w.iter().map(|x| crate::gpu::to_bf16(*x)).collect())),
            ];
            // With a card, a q4 weight uploads itself on first use and both
            // sides of this comparison become the same per-row kernel, and
            // that kernel's staging buffers are process-wide: running it here
            // races the other GPU tests. The host batch is pinned instead by
            // `q4_host_matmul_matches_the_host_gemv` and the pager's own test.
            if !cfg!(cuda) {
                kinds.push(("q4", W::Q4(q4_of(&w, rows, cols, 32.min(cols), false))));
                kinds.push(("q4-perm", W::Q4(q4_of(&w, rows, cols, 32.min(cols), true))));
            }
            // A biased call on a card build uploads the bias (`gpu::gemv` mirrors
            // it even for a weight that is not resident), which is a real CUDA
            // copy and races the other GPU tests; on a card build the biased
            // host path is pinned by `q4_host_matmul_matches_the_host_gemv`.
            let biases: &[Option<&[f32]>] =
                if cfg!(cuda) { &[None] } else { &[None, Some(&bias[..])] };
            for (name, wk) in &kinds {
                for &b in biases {
                    let mut got = vec![0.0f32; n * rows];
                    matmul_w(wk, rows, cols, &xs, n, b, &mut got);
                    for i in 0..n {
                        let mut want = vec![0.0f32; rows];
                        matvec_w(wk, rows, cols, &xs[i * cols..(i + 1) * cols], b, &mut want);
                        let got = &got[i * rows..(i + 1) * rows];
                        if name.starts_with("q4") {
                            // One row at 4 bits runs on the AVX2 kernel and the
                            // batch on the scalar one: the same products, summed
                            // in another order (as on a card, where the two are
                            // different kernels too). The rounding grows with
                            // the terms summed, not the result: scale by sqrt(cols).
                            let tol = 1e-5 * ((cols as f32) / 64.0).sqrt().max(1.0);
                            for (g, w) in got.iter().zip(&want) {
                                assert!(
                                    (g - w).abs() <= tol * (1.0 + w.abs()),
                                    "{name} {rows}x{cols} n={n} bias={} row {i}: {g} vs {w}",
                                    b.is_some()
                                );
                            }
                        } else {
                            assert_eq!(got, &want[..], "{name} {rows}x{cols} n={n} bias={} row {i}", b.is_some());
                        }
                    }
                }
            }
        }
    }

    /// The host 4-bit batch, called directly: on a build with a card,
    /// `matmul_w` hands a q4 weight to the device, so this is the test that
    /// the host batch is exercised at all there.
    #[test]
    fn q4_host_matmul_matches_the_host_gemv() {
        let (rows, cols, n, group) = (48usize, 256usize, 19usize, 64usize);
        let mut rnd = lcg(99);
        let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
        let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
        let bias: Vec<f32> = (0..rows).map(|_| rnd()).collect();
        for permute in [false, true] {
            let q = q4_of(&w, rows, cols, group, permute);
            let mut got = vec![0.0f32; n * rows];
            q4_host_matmul(&q, &xs, n, Some(&bias), &mut got);
            for i in 0..n {
                let x = &xs[i * cols..(i + 1) * cols];
                let px = q.permuted_input(x);
                let mut want = vec![0.0f32; rows];
                weaver_pager::q4::gemv(&q.q, &q.s, rows, cols, group, px.as_deref().unwrap_or(x), &mut want, 1);
                add_bias(&mut want, rows, Some(&bias));
                assert_eq!(&got[i * rows..(i + 1) * rows], &want[..], "perm={permute} row {i}");
            }
        }
    }

    #[test]
    fn matmul_with_no_rows_is_a_no_op() {
        let w = W::F32(vec![1.0; 6]);
        let mut out: Vec<f32> = Vec::new();
        matmul_w(&w, 2, 3, &[], 0, None, &mut out);
    }

    #[test]
    fn rmsnorm_is_scale_free() {
        let w = [1.0f32; 4];
        let mut a = [1.0f32, 2.0, 3.0, 4.0];
        let mut b = [10.0f32, 20.0, 30.0, 40.0];
        rmsnorm(&mut a, &w, 0.0);
        rmsnorm(&mut b, &w, 0.0);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-5, "RMSNorm must be scale invariant");
        }
        let ms: f32 = a.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rope_preserves_norm_and_rotates_by_position() {
        let mut v = [1.0f32, 0.0, 0.0, 0.0];
        rope_inplace(&mut v, 1, 4, 4, 0, 10000.0);
        assert!((v[0] - 1.0).abs() < 1e-6, "pos 0 is identity");
        let mut v = [1.0f32, 0.0, 0.0, 0.0];
        rope_inplace(&mut v, 1, 4, 4, 1, 10000.0);
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-6, "rotation preserves norm");
        // freq[0] = 1 for theta^0, so angle = 1 rad at pos 1: cos on dim 0.
        assert!((v[0] - 1f32.cos()).abs() < 1e-6, "got {}", v[0]);
        assert!((v[2] - 1f32.sin()).abs() < 1e-6, "got {}", v[2]);
    }

    /// Reference values computed independently, in float64, from
    /// transformers' formula (numpy; dim 64, theta 10000, factor 40, beta_fast
    /// 32, beta_slow 1, original_max 4096). Rust computes the same table in f32,
    /// so agreement here is agreement with the reference, not with our own maths.
    #[test]
    fn yarn_inv_freq_matches_the_reference_table() {
        let y = RopeScaling {
            factor: 40.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            orig_max: 4096,
            attn_factor: 1.0,
        };
        let cases = [
            (0usize, 1.000000000e+00f32),
            (1, 7.498942093e-01),
            (2, 5.623413252e-01),
            (3, 4.216965034e-01),
            (8, 1.000000000e-01),
            (10, 5.623413252e-02),
            (13, 1.837814622e-02),
            (22, 1.778279410e-04),
            (23, 3.333803580e-05),
            (24, 2.500000000e-05),
            (25, 1.874735523e-05),
            (31, 3.333803580e-06),
        ];
        for (i, want) in cases {
            let got = y.inv_freq(i, 64, 10_000.0);
            assert!(
                (got - want).abs() <= want.abs() * 1e-5,
                "inv_freq[{i}] = {got:e}, want {want:e}"
            );
        }
        // Below beta_fast's threshold nothing moves; well past beta_slow's, the
        // frequency is the plain one divided by the factor. The whole point of
        // the ramp is that both extremes are exact.
        let plain: Vec<f32> = (0..32)
            .map(|i| 10_000f32.powf(-2.0 * i as f32 / 64.0))
            .collect();
        assert_eq!(y.inv_freq(0, 64, 10_000.0), plain[0]);
        assert!((y.inv_freq(31, 64, 10_000.0) - plain[31] / 40.0).abs() < 1e-12);
        // pos 0 is still the identity under YaRN: the scaling changes how fast a
        // frequency advances, never its angle at the origin.
        let mut v = [1.0f32, 0.0, 0.0, 0.0];
        rope_inplace_yarn(&mut v, 1, 4, 4, 0, 10_000.0, Some(&y));
        assert!((v[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn threaded_matvec_is_bit_identical_to_sequential() {
        let (rows, cols) = (1536usize, 257usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 31) as f32 - 15.0) / 31.0).collect();
        let bias: Vec<f32> = (0..rows).map(|i| i as f32 * 1e-4).collect();
        let mut a = vec![0.0f32; rows];
        let mut b = vec![0.0f32; rows];
        set_threads(1);
        matvec(&w, rows, cols, &x, Some(&bias), &mut a);
        set_threads(8);
        matvec(&w, rows, cols, &x, Some(&bias), &mut b);
        set_threads(0);
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "row {i} differs when threaded");
        }
    }

    /// A permuted payload multiplies the same way.
    ///
    /// The payload's columns are in the solver's order, so the engine has to
    /// put the input in the same order. If it does not, the product is a
    /// different one -- and it is the kind of difference that produces finite,
    /// plausible-looking logits.
    #[test]
    fn a_permuted_payload_multiplies_the_same_way() {
        let (rows, cols, group) = (4usize, 64usize, 16usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.37).sin()).collect();
        let perm: Vec<u16> = (0..cols as u16).rev().collect();
        let ng = cols / group;
        // The payload, built the way the solver builds it: the columns in the
        // permuted order, the groups over that order.
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0.0f32; rows * ng];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for (k, &c) in perm.iter().enumerate() {
                row[k] = w[r * cols + c as usize];
            }
            weaver_pager::q4::quantize_row(
                &row,
                group,
                &mut q[r * cols / 2..(r + 1) * cols / 2],
                &mut s[r * ng..(r + 1) * ng],
            );
        }
        let qw = Q4Weight::with_perm(q, s, rows, cols, group, perm);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).cos()).collect();
        let mut got = vec![0.0f32; rows];
        matvec_w(&W::Q4(qw.clone()), rows, cols, &x, None, &mut got);
        // The same product, computed from the payload's values in the natural
        // order.
        let mut want = vec![0.0f32; rows];
        for r in 0..rows {
            let mut back = vec![0.0f32; cols];
            qw.dequant_row(r, &mut back);
            want[r] = dot(&back, &x);
        }
        for r in 0..rows {
            assert!(
                (got[r] - want[r]).abs() <= 1e-4 * want[r].abs().max(1.0),
                "row {r}: {} vs {}",
                got[r],
                want[r]
            );
        }
    }

    #[test]
    fn softmax_sums_to_one_and_handles_huge_values() {
        let mut v = [1000.0f32, 1001.0, 999.0];
        softmax_inplace(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "sum={s}");
        assert!(v[1] > v[0] && v[0] > v[2]);
    }

    // --- the narrow formats the KV cache is stored in ----------------------

    /// The engine's `f16` widening has to agree with the one the checkpoint
    /// reader uses, for every one of the 65536 binary16 values.
    ///
    /// Not a spot check: the two implementations are written differently — one
    /// branchy, one straight-line — and a KV cache that widened a subnormal
    /// the wrong way would be wrong in a way nobody would notice until a
    /// perplexity came out strange.
    #[test]
    fn f16_widening_matches_the_checkpoint_reader() {
        for h in 0u16..=0xffff {
            let mine = f16_to_f32(h);
            let theirs = weaver_model::safetensors::f16_to_f32(h);
            assert_eq!(
                mine.to_bits(),
                theirs.to_bits(),
                "f16 {h:#06x}: {mine} vs {theirs}"
            );
        }
    }

    /// The straight-line row conversion has to agree with the exact one, on
    /// every value — including the subnormals, the infinities and the NaNs
    /// that the fast path sends to the slow one.
    #[test]
    fn f16_rows_widen_the_same_way_as_single_values() {
        let all: Vec<u16> = (0..=0xffffu16).collect();
        let mut dst = vec![0.0f32; all.len()];
        f16_row_to_f32(&all, &mut dst);
        for (h, d) in all.iter().zip(&dst) {
            assert_eq!(d.to_bits(), f16_to_f32(*h).to_bits(), "f16 {h:#06x}");
        }
    }

    /// Narrowing to `f16` and widening back is the identity on every value
    /// that is representable — which is every value but the NaNs, whose
    /// payloads are not preserved by a narrowing that quiets them.
    #[test]
    fn f16_narrowing_round_trips() {
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "f16 {h:#06x} -> {f}");
        }
    }

    /// The known values, so a broken conversion says which way it broke.
    #[test]
    fn f16_narrowing_known_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65536.0), 0x7c00, "too large becomes infinity");
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // The smallest subnormal, 2^-24, and the largest, 1023 * 2^-24.
        assert_eq!(f32_to_f16(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(1023.0 * 2f32.powi(-24)), 0x03ff);
        // Half of the smallest subnormal rounds to zero.
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000);
        // And just above it rounds up.
        assert_eq!(f32_to_f16(2f32.powi(-25) + 2f32.powi(-26)), 0x0001);
    }

    /// `bf16` narrowing keeps the top sixteen bits and rounds the rest to
    /// nearest, ties to even.
    #[test]
    fn bf16_narrowing_rounds_to_nearest_even() {
        // Exactly representable: the low sixteen bits are zero.
        for bits in [0x3f80_0000u32, 0xbf80_0000, 0x0000_0001, 0x7f7f_0000] {
            let x = f32::from_bits(bits);
            let b = f32_to_bf16(x);
            assert_eq!(bf16_to_f32(b).to_bits(), bits & 0xffff_0000, "{x}");
        }
        // The largest finite `f32` is above the midpoint between the largest
        // finite `bf16` and infinity, so it rounds to infinity — which is what
        // IEEE asks for, and what a `f16` cache does at the same place.
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f7f_ffff)), 0x7f80);
        // A tie: 1 + 2^-8 is halfway between 1 and 1 + 2^-7, and 1 has the
        // even mantissa, so it stays.
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        // The same tie one step up, where the even one is the larger.
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-7) + 2f32.powi(-8)), 0x3f82);
        // A hair above the tie rounds up.
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-7) + 2f32.powi(-8) + 2f32.powi(-20)), 0x3f82);
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8) + 2f32.powi(-20)), 0x3f81);
        // Infinity and NaN survive.
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    /// The `bf16` row conversion is the single-value one, on every value.
    #[test]
    fn bf16_rows_widen_the_same_way_as_single_values() {
        let all: Vec<u16> = (0..=0xffffu16).collect();
        let mut dst = vec![0.0f32; all.len()];
        bf16_row_to_f32(&all, &mut dst);
        for (h, d) in all.iter().zip(&dst) {
            assert_eq!(d.to_bits(), bf16_to_f32(*h).to_bits(), "bf16 {h:#06x}");
        }
    }

    /// The tensor-core GEMM against the exact host product, per output, within
    /// the bound its numerics promise.
    ///
    /// The q4 weight enters the tensor core exactly (integer nibbles, f32 scale
    /// applied after), the bf16 weight enters exactly for any normal fp16 value,
    /// and each activation is rounded to fp16 once after an exact power-of-two
    /// scale: at most `2^-11` relative. So `|got - want| <= 2^-11 * sum|w x|`,
    /// plus f32 accumulation (`~cols * 2^-24` of the same sum, taken generously
    /// as `cols * 2^-23`). A wrong fragment layout, scale offset or tail guard
    /// misses this by orders of magnitude, not by a rounding.
    ///
    /// Shapes are ragged on purpose: 200 rows is not a multiple of the 64-row
    /// tile and n = 17, 70 and 130 are not multiples of the 64-token tile (and all
    /// sit above the default `gemm_min_rows`, so the GEMM is what runs).
    #[cfg(cuda)]
    #[test]
    fn gpu_gemm_matches_host_within_the_fp16_bound() {
        if !crate::gpu::init() {
            eprintln!("SKIP gpu_gemm_matches_host_within_the_fp16_bound: no CUDA device");
            return;
        }
        let (rows, cols, group) = (200usize, 256usize, 128usize);
        let mut rnd = lcg(77);
        let wf: Vec<f32> = (0..rows * cols).map(|_| rnd() * 0.2).collect();
        let bias: Vec<f32> = (0..rows).map(|_| rnd()).collect();
        let wb: Vec<u16> = wf.iter().map(|&v| f32_to_bf16(v)).collect();
        assert!(crate::gpu::upload_bf16_raw(&wb), "bf16 mirror: {}", crate::gpu::last_error());
        let tol = |abs_sum: f32| (2f32.powi(-11) + cols as f32 * 2f32.powi(-23)) * abs_sum + 1e-6;

        for permute in [false, true] {
            let q = q4_of(&wf, rows, cols, group, permute);
            assert!(q.device().is_some(), "q4 upload: {}", crate::gpu::last_error());
            let wq = W::Q4(q);
            for n in [17usize, 70, 130] {
                // Activations with a wide magnitude spread, as real ones have.
                let xs: Vec<f32> = (0..n * cols).map(|i| rnd() * if i % 17 == 0 { 300.0 } else { 1.0 }).collect();
                for b in [None, Some(&bias[..])] {
                    let mut got = vec![0.0f32; n * rows];
                    assert!(gpu_batch(&wq, rows, cols, &xs, n, b, &mut got), "q4 gemm refused: {}", crate::gpu::last_error());
                    let W::Q4(q) = &wq else { unreachable!() };
                    let mut row = vec![0.0f32; cols];
                    let mut worst = 0.0f32;
                    for r in 0..rows {
                        q.dequant_row(r, &mut row);
                        for t in 0..n {
                            let x = &xs[t * cols..(t + 1) * cols];
                            let want: f64 = row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()
                                + b.map_or(0.0, |b| b[r] as f64);
                            let abs: f32 = row.iter().zip(x).map(|(a, b)| (a * b).abs()).sum();
                            let err = (got[t * rows + r] as f64 - want).abs() as f32;
                            assert!(err <= tol(abs), "q4 perm={permute} n={n} r={r} t={t}: err {err} > {}", tol(abs));
                            worst = worst.max(err / abs.max(1e-30));
                        }
                    }
                    eprintln!("gemm q4 perm={permute} n={n} bias={}: worst err / sum|wx| = {worst:.2e}", b.is_some());
                }
            }
        }

        // Moved, not cloned: the mirror is keyed by the buffer's address, and a
        // Vec's buffer does not move with the Vec.
        let wbw = W::Bf16(wb);
        let W::Bf16(wb) = &wbw else { unreachable!() };
        for n in [17usize, 70, 130] {
            let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
            let mut got = vec![0.0f32; n * rows];
            assert!(gpu_batch(&wbw, rows, cols, &xs, n, Some(&bias), &mut got), "bf16 gemm refused: {}", crate::gpu::last_error());
            let mut worst = 0.0f32;
            for r in 0..rows {
                let row: Vec<f32> = wb[r * cols..(r + 1) * cols].iter().map(|&h| bf16_to_f32(h)).collect();
                for t in 0..n {
                    let x = &xs[t * cols..(t + 1) * cols];
                    let want: f64 = row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() + bias[r] as f64;
                    let abs: f32 = row.iter().zip(x).map(|(a, b)| (a * b).abs()).sum();
                    let err = (got[t * rows + r] as f64 - want).abs() as f32;
                    assert!(err <= tol(abs), "bf16 n={n} r={r} t={t}: err {err} > {}", tol(abs));
                    worst = worst.max(err / abs.max(1e-30));
                }
            }
            eprintln!("gemm bf16 n={n}: worst err / sum|wx| = {worst:.2e}");
        }
    }

    /// GEMM against `n` per-row GEMVs on the card, at the projection shapes the
    /// real models run. An instrument, not a gate: `WEAVER_GEMM_BENCH=1 cargo
    /// test --release gemm_vs_gemv_probe -- --nocapture --test-threads=1`.
    #[cfg(cuda)]
    #[test]
    fn gemm_vs_gemv_probe() {
        if std::env::var("WEAVER_GEMM_BENCH").ok().as_deref() != Some("1") || !crate::gpu::init() {
            return;
        }
        let mut rnd = lcg(5);
        for (rows, cols) in [(2048usize, 2048usize), (4864, 896), (896, 4864), (768, 2048)] {
            let wf: Vec<f32> = (0..rows * cols).map(|_| rnd() * 0.1).collect();
            let wb: Vec<u16> = wf.iter().map(|&v| f32_to_bf16(v)).collect();
            let q = q4_of(&wf, rows, cols, 128, false);
            let (dq, ds) = q.device().expect("q4 upload");
            assert!(crate::gpu::upload_bf16_raw(&wb));
            for n in [2usize, 4, 8, 16, 64, 128, 512] {
                let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
                let mut out = vec![0.0f32; n * rows];
                let time = |f: &mut dyn FnMut()| {
                    f();
                    let reps = 5;
                    let t0 = std::time::Instant::now();
                    for _ in 0..reps {
                        f();
                    }
                    t0.elapsed().as_secs_f64() * 1e3 / reps as f64
                };
                let q4_gemv = time(&mut || {
                    for i in 0..n {
                        assert!(crate::gpu::q4_gemv(dq, ds, rows, cols, 128, &xs[i * cols..(i + 1) * cols], &mut out[i * rows..(i + 1) * rows]));
                    }
                });
                let q4_gemm = time(&mut || assert!(crate::gpu::q4_gemm(dq, ds, rows, cols, 128, &xs, n, None, &mut out)));
                let bf_gemv = time(&mut || {
                    for i in 0..n {
                        assert!(crate::gpu::gemv_bf16(&wb, rows, cols, &xs[i * cols..(i + 1) * cols], None, &mut out[i * rows..(i + 1) * rows]));
                    }
                });
                let bf_gemm = time(&mut || assert!(crate::gpu::matmul_bf16(&wb, rows, cols, &xs, n, None, &mut out)));
                eprintln!(
                    "PROBE gemm {rows:>5}x{cols:<5} n={n:>3}: q4 gemv {q4_gemv:8.3} ms  gemm {q4_gemm:8.3} ms ({:5.1}x) | bf16 gemv {bf_gemv:8.3} ms  gemm {bf_gemm:8.3} ms ({:5.1}x)",
                    q4_gemv / q4_gemm,
                    bf_gemv / bf_gemm
                );
            }
        }
    }
}

/// `x / rms(x) * w`, with the reference's epsilon placement (a new vector).
pub(crate) fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// `f(row index, row out)` over `out`'s rows of `width`, split over cores
/// when there are enough rows to pay for the threads.
pub(crate) fn par_rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], width: usize, f: F) {
    let n = out.len() / width.max(1);
    let nt = std::thread::available_parallelism().map_or(4, |c| c.get()).min(n / 16).max(1);
    if nt == 1 {
        for (t, o) in out.chunks_mut(width).enumerate() {
            f(t, o);
        }
        return;
    }
    let per = n.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(per * width).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, o) in part.chunks_mut(width).enumerate() {
                    f(ci * per + k, o);
                }
            });
        }
    });
}

/// [`rms`] over the rows of `x`, each `d` wide.
pub(crate) fn rms_rows(x: &[f32], w: Option<&[f32]>, eps: f32, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    par_rows(&mut out, d, |t, o| o.copy_from_slice(&rms(&x[t * d..(t + 1) * d], w, eps)));
    out
}

