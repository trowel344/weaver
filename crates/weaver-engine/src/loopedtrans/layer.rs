use super::*;

use crate::math::{bf16_to_f32, dot, threads};

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// A bf16 projection `[rows, cols]`, mirrored on the GPU when one is present.
pub struct Lin {
    pub w: Vec<u16>,
    pub rows: usize,
    pub cols: usize,
}

impl Lin {
    pub fn mv(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        let t = std::time::Instant::now();
        self.mv_inner(x, out);
        prof_add(6, t);
        PROF[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn mv_inner(&self, x: &[f32], out: &mut [f32]) {
        // A 4-bit copy on the card (see `LoopModel::shed_dense_to_q4`) first.
        if crate::gpu::q4_matvec_bf16(&self.w, self.rows, self.cols, x, out) {
            return;
        }
        if crate::gpu::gemv_bf16(&self.w, self.rows, self.cols, x, None, out) {
            return;
        }
        bf16_matvec(&self.w, self.rows, self.cols, x, &mut out[..self.rows]);
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.rows];
        self.mv(x, &mut out);
        out
    }

    /// `n` rows at once: `out[t * rows + r] = W[r] . x_t`. On the card this is
    /// the tensor-core GEMM (activations rounded to fp16 once, bounded at
    /// 2^-11 relative); on the host every weight row is widened once and
    /// dotted with all `n` inputs.
    pub fn mm(&self, xs: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * self.rows];
        if n == 1 {
            self.mv(xs, &mut out);
            return out;
        }
        // In sub-batches of GEMM_ROWS, so the card's GEMM staging stays bounded
        // whatever the prompt length (an 8k-row call grew it until attention
        // could not allocate).
        if gemm_on() {
            let mut ok = true;
            let mut r0 = 0;
            while ok && r0 < n {
                let m = GEMM_ROWS.min(n - r0);
                ok = crate::gpu::matmul_bf16(&self.w, self.rows, self.cols, &xs[r0 * self.cols..(r0 + m) * self.cols], m, None, &mut out[r0 * self.rows..(r0 + m) * self.rows]);
                r0 += m;
            }
            if ok {
                return out;
            }
        }
        if crate::gpu::resident() > 0 && !gemm_on() {
            // On the card without the GEMM: one f32 GEMV per row.
            let mut ok = true;
            for t in 0..n {
                ok &= crate::gpu::gemv_bf16(&self.w, self.rows, self.cols, &xs[t * self.cols..(t + 1) * self.cols], None, &mut out[t * self.rows..(t + 1) * self.rows]);
            }
            if ok {
                return out;
            }
        }
        bf16_matmul_host(&self.w, self.rows, self.cols, xs, n, &mut out);
        out
    }
}

impl Lin {
    /// Several projections of **the same input row** in one call: one staging
    /// copy and one readback for the group instead of one each. `None` when the
    /// inputs are not the same slice, `n != 1`, or a weight has no 4-bit copy on
    /// the card, so the caller keeps [`mm`](Self::mm) unchanged.
    pub fn fused(items: &[(&Lin, &[f32])], n: usize) -> Option<Vec<Vec<f32>>> {
        if n != 1 || items.len() < 2 {
            return None;
        }
        let x = items[0].1;
        if items.iter().any(|(l, xi)| l.cols != x.len() || xi.as_ptr() != x.as_ptr()) {
            return None;
        }
        let w: Vec<(&[u16], usize, usize)> = items.iter().map(|(l, _)| (l.w.as_slice(), l.rows, l.cols)).collect();
        let total: usize = w.iter().map(|t| t.1).sum();
        let mut flat = vec![0.0f32; total];
        let t = std::time::Instant::now();
        if !crate::gpu::q4_matvec_many_bf16(&w, x, &mut flat) {
            return None;
        }
        prof_add(6, t);
        // Counted per projection, so the profile's call count stays comparable
        // with the unfused path.
        PROF[7].fetch_add(items.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let mut out = Vec::with_capacity(items.len());
        let mut off = 0;
        for (_, rows, _) in w {
            out.push(flat[off..off + rows].to_vec());
            off += rows;
        }
        Some(out)
    }
}

/// `WEAVER_LOOP_GEMM=0`: batched projections as per-row f32 GEMVs instead of
/// the tensor-core GEMM (fp16 activations).
fn gemm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_LOOP_GEMM").map_or(true, |v| v != "0"))
}

pub(crate) fn bf16_matmul_host(w: &[u16], rows: usize, cols: usize, xs: &[f32], n: usize, out: &mut [f32]) {
    let nt = cores().min(rows).max(1);
    let per = rows.div_ceil(nt);
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..nt)
            .map(|ti| {
                s.spawn(move || {
                    let (r0, r1) = (ti * per, ((ti + 1) * per).min(rows));
                    let mut buf = vec![0.0f32; cols];
                    let mut part = vec![0.0f32; n * (r1.saturating_sub(r0))];
                    for r in r0..r1 {
                        for (b, h) in buf.iter_mut().zip(&w[r * cols..(r + 1) * cols]) {
                            *b = bf16_to_f32(*h);
                        }
                        for t in 0..n {
                            part[t * (r1 - r0) + (r - r0)] = dot(&buf, &xs[t * cols..(t + 1) * cols]);
                        }
                    }
                    part
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("matmul thread")).collect()
    });
    for (ti, part) in parts.iter().enumerate() {
        let (r0, r1) = (ti * per, ((ti + 1) * per).min(rows));
        if r1 <= r0 {
            continue;
        }
        for t in 0..n {
            out[t * rows + r0..t * rows + r1].copy_from_slice(&part[t * (r1 - r0)..(t + 1) * (r1 - r0)]);
        }
    }
}

/// Host bf16 matvec, split over rows. Narrow rows go one per dot; the widening
/// happens 1 KiB at a time on the stack.
fn bf16_matvec(w: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let row = |r: usize| -> f32 {
        let src = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        let mut buf = [0.0f32; 256];
        for (cs, xs) in src.chunks(256).zip(x.chunks(256)) {
            for (b, h) in buf.iter_mut().zip(cs) {
                *b = bf16_to_f32(*h);
            }
            acc += dot(&buf[..cs.len()], xs);
        }
        acc
    };
    let nt = threads().max(1);
    if rows * cols < (1 << 17) || nt == 1 {
        for (r, o) in out.iter_mut().enumerate() {
            *o = row(r);
        }
        return;
    }
    let chunk = rows.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(chunk).enumerate() {
            let row = &row;
            s.spawn(move || {
                for (k, o) in part.iter_mut().enumerate() {
                    *o = row(ci * chunk + k);
                }
            });
        }
    });
}

/// A width-W causal convolution.
pub enum Conv {
    /// `w[c * W + j]`, oldest tap first (conv1d order).
    Static { w: Vec<f32>, channels: usize },
    /// Lag-indexed taps: `static_w[lag * C + c] + proj(dyn)[head * W + lag]`.
    Dynamic { static_w: Vec<f32>, proj: Lin, channels: usize, heads: usize },
}

impl Conv {
    /// `n` rows in order, advancing the history row by row. Dynamic taps are
    /// generated for all rows in one GEMM of `dynamic` (`n x hidden`).
    pub(crate) fn step_rows(&self, x: &[f32], hist: &mut [f32], width: usize, dynamic: Option<&[f32]>, n: usize) -> Vec<f32> {
        let c = self.channels();
        let gen = match self {
            Conv::Dynamic { proj, .. } => Some(proj.mm(dynamic.expect("dynamic taps need their input"), n)),
            Conv::Static { .. } => None,
        };
        let gw = gen.as_ref().map_or(0, |g| g.len() / n);
        let h = width - 1;
        // Row t reads only inputs (its own and the h before it), never an
        // earlier output, so rows are independent given [history ++ x].
        let mut ext = Vec::with_capacity((h + n) * c);
        ext.extend_from_slice(&hist[..h * c]);
        ext.extend_from_slice(&x[..n * c]);
        let mut out = vec![0.0f32; n * c];
        par_rows(&mut out, c, |t, o| {
            let g = gen.as_ref().map(|g| &g[t * gw..(t + 1) * gw]);
            o.copy_from_slice(&self.compute(&ext[(h + t) * c..(h + t + 1) * c], &ext[t * c..(t + h) * c], width, g));
        });
        hist[..h * c].copy_from_slice(&ext[n * c..(n + h) * c]);
        out
    }

    fn channels(&self) -> usize {
        match self {
            Conv::Static { channels, .. } | Conv::Dynamic { channels, .. } => *channels,
        }
    }

    /// `hist` holds the previous `W - 1` inputs, oldest first, `C` each; it is
    /// advanced by one row. `dynamic` is the generating input for dynamic taps.
    #[allow(dead_code)] // the one-row reference the batched path is checked against
    fn step(&self, x: &[f32], hist: &mut [f32], width: usize, gen: Option<&[f32]>) -> Vec<f32> {
        let out = self.compute(x, hist, width, gen);
        let (c, h) = (self.channels(), width - 1);
        if h > 0 {
            hist.copy_within(c.., 0);
            hist[(h - 1) * c..].copy_from_slice(x);
        }
        out
    }

    /// One row's output from its input and the `W - 1` inputs before it.
    fn compute(&self, x: &[f32], hist: &[f32], width: usize, gen: Option<&[f32]>) -> Vec<f32> {
        let c = self.channels();
        let h = width - 1;
        // lagged(l) = x_{t-l}: lag 0 is the current input, lag l >= 1 is
        // hist[(h - l) * C ..].
        let lag = |l: usize, i: usize| -> f32 { if l == 0 { x[i] } else { hist[(h - l) * c + i] } };
        let mut out = vec![0.0f32; c];
        match self {
            Conv::Static { w, .. } => {
                let scale = ((width + 1) as f32).powf(-0.5);
                for i in 0..c {
                    let mut f = 0.0f32;
                    for j in 0..width {
                        // tap j multiplies x_{t - (W - 1) + j}
                        f += w[i * width + j] * lag(width - 1 - j, i);
                    }
                    out[i] = (x[i] + f) * scale;
                }
            }
            Conv::Dynamic { static_w, heads, .. } => {
                let gen = gen.expect("dynamic taps need their generated coefficients");
                let per = c / heads;
                let scale = ((2 * width + 1) as f32).powf(-0.5);
                for i in 0..c {
                    let hd = i / per;
                    let mut f = 0.0f32;
                    for l in 0..width {
                        f += lag(l, i) * (static_w[l * c + i] + gen[hd * width + l]);
                    }
                    out[i] = (x[i] + f) * scale;
                }
            }
        }
        out
    }
}

pub struct Controller {
    pub(crate) down: Lin,
    pub(crate) gain: Lin,
    pub(crate) forget: Lin,
}

impl Controller {
    pub(crate) fn apply_rows(&self, dest: &[f32], msg: &[f32], n: usize) -> Vec<f32> {
        if n == 1 {
            return self.apply(dest, msg);
        }
        let d = dest.len() / n;
        let mut ft = std::time::Instant::now();
        let mut cat = vec![0.0f32; 2 * n * d];
        par_rows(&mut cat, 2 * d, |t, o| {
            o[..d].copy_from_slice(&rms(&dest[t * d..(t + 1) * d], None, 1e-6));
            o[d..].copy_from_slice(&rms(&msg[t * d..(t + 1) * d], None, 1e-6));
        });
        fine_add(14, &mut ft);
        let h = self.down.mm(&cat, n);
        let g = self.gain.mm(&h, n);
        let f = self.forget.mm(&h, n);
        fine_add(15, &mut ft);
        let mut r = vec![0.0f32; n * d];
        par_rows(&mut r, d, |t, o| {
            for (j, v) in o.iter_mut().enumerate() {
                let i = t * d + j;
                *v = (1.0 - f[i].tanh()) * dest[i] + g[i].tanh() * msg[i];
            }
        });
        fine_add(14, &mut ft);
        r
    }

    fn apply(&self, dest: &[f32], msg: &[f32]) -> Vec<f32> {
        let mut cat = rms(dest, None, 1e-6);
        cat.extend(rms(msg, None, 1e-6));
        let h = self.down.apply(&cat);
        let g = self.gain.apply(&h);
        let f = self.forget.apply(&h);
        (0..dest.len()).map(|i| (1.0 - f[i].tanh()) * dest[i] + g[i].tanh() * msg[i]).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFmt {
    /// E2M1 nibbles (low first), E4M3 scale per 16, outer `amax / denominator`.
    Nvfp4,
    /// E4M3 values, UE8M0 scale per 32.
    Mxfp8,
    /// Offset-binary 3-bit codes (`q + 4`, `q` in -4..3), f16 scale per 32.
    /// Only on tap from a `loopedtrans_pack` container: 0.4375 bytes per weight.
    Int3,
    /// The GGUF's own quantized blocks (`NativeSpec` says which), run as stored.
    Native,
}

/// A native layer's blob: ggml types of the two matrices, where w2 starts, the
/// blob size and the slot pool of that size (the layers' sizes differ).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeSpec {
    pub ty13: u32,
    pub ty2: u32,
    pub off2: usize,
    pub size: usize,
    pub pool: usize,
}

/// One layer's routed experts, read from the checkpoint an expert at a time.
pub struct Experts {
    pub(crate) fmt: ExpertFmt,
    /// This layer's index, for the int3 container's slot addressing.
    pub(crate) layer: usize,
    pub(crate) w13: String,
    pub(crate) w2: String,
    /// NVFP4 outer scales, per expert, for w13 and w2.
    pub(crate) outer13: Vec<f32>,
    pub(crate) outer2: Vec<f32>,
    pub(crate) rows13: usize,
    pub(crate) cols13: usize,
    pub(crate) rows2: usize,
    pub(crate) cols2: usize,
    pub(crate) nat: Option<NativeSpec>,
}

impl Experts {
    fn block(&self) -> usize {
        match self.fmt {
            ExpertFmt::Nvfp4 => 16,
            ExpertFmt::Mxfp8 | ExpertFmt::Int3 | ExpertFmt::Native => 32,
        }
    }

    /// `(packed bytes, scale bytes)` of one expert's `rows x cols` matrix.
    pub(crate) fn sizes(&self, rows: usize, cols: usize) -> (usize, usize) {
        let packed = match self.fmt {
            ExpertFmt::Nvfp4 => rows * cols / 2,
            ExpertFmt::Mxfp8 => rows * cols,
            ExpertFmt::Int3 => rows * cols * 3 / 8,
            ExpertFmt::Native => 0,
        };
        let scale = match self.fmt {
            ExpertFmt::Int3 => rows * (cols / 32) * 2,
            _ => rows * cols / self.block(),
        };
        (packed, scale)
    }

    pub(crate) fn spec(&self) -> Experts {
        Experts {
            fmt: self.fmt,
            layer: self.layer,
            w13: self.w13.clone(),
            w2: self.w2.clone(),
            outer13: Vec::new(),
            outer2: Vec::new(),
            rows13: self.rows13,
            cols13: self.cols13,
            rows2: self.rows2,
            cols2: self.cols2,
            nat: self.nat,
        }
    }

    /// Whether the per-expert scalars `outer13` / `outer2` multiply the dot products.
    pub(crate) fn has_outer(&self) -> bool {
        matches!(self.fmt, ExpertFmt::Nvfp4 | ExpertFmt::Native)
    }

    /// Bytes of one expert (both matrices, values and scales).
    pub fn expert_bytes(&self) -> usize {
        if let Some(n) = self.nat {
            return n.size;
        }
        let (a, b) = self.sizes(self.rows13, self.cols13);
        let (c, d) = self.sizes(self.rows2, self.cols2);
        a + b + c + d
    }
}
