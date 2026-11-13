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

/// Dot product, four accumulators so the compiler can issue two FMAs at once.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = [0.0f32; 4];
    let ca = a.chunks_exact(4);
    let cb = b.chunks_exact(4);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        s[0] += x[0] * y[0];
        s[1] += x[1] * y[1];
        s[2] += x[2] * y[2];
        s[3] += x[3] * y[3];
    }
    let mut tail = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    s[0] + s[1] + s[2] + s[3] + tail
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

fn host_bf16() -> bool {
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
    let b = x.to_bits();
    if x.is_nan() {
        return (b >> 16) as u16 | 0x0040;
    }
    let rounded = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    (rounded >> 16) as u16
}

impl W {
    /// Host storage for a freshly read matrix.
    pub fn load(v: Vec<f32>) -> W {
        if host_bf16() {
            W::Bf16(v.iter().map(|x| crate::gpu::to_bf16(*x)).collect())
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
            let mut row = vec![0.0f32; cols];
            for r in 0..rows {
                for (i, h) in v[r * cols..(r + 1) * cols].iter().enumerate() {
                    row[i] = bf16_to_f32(*h);
                }
                out[r] = dot(&row, x) + bias.map_or(0.0, |b| b[r]);
            }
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
            weaver_pager::q4::gemv(&q.q, &q.s, rows, cols, q.group, xv, out, threads());
            add_bias(out, rows, bias);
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

    #[test]
    fn matvec_matches_naive() {
        let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [0.5f32, -1.0, 2.0];
        let mut out = [0.0f32; 2];
        matvec(&w, 2, 3, &x, Some(&[0.25, -0.5]), &mut out);
        assert!((out[0] - (0.5 - 2.0 + 6.0 + 0.25)).abs() < 1e-6);
        assert!((out[1] - (2.0 - 5.0 + 12.0 - 0.5)).abs() < 1e-6);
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
}
