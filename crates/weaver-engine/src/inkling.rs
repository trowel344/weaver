//! The depth-mixed decoder family (Thinking Machines' Inkling 2 text model,
//! `inkling2` / `inkling2_loop`).
//!
//! It shares little with the rest of the engine's layer shape, so it is its own
//! model rather than a set of flags on [`crate::model::Model`]:
//!
//! * **Depth mixing instead of a residual sum.** Every `n_layers_per_attn_res_block`
//!   layers the running residual is sealed into a *block*; each attention and
//!   MoE input is a softmax mixture over the blocks so far, scored by a learned
//!   per-layer query (`residual_mix`). Full-attention layers mix three streams,
//!   one each for Q, K and V.
//! * **Short causal convolutions** (width 4) after attention, after the MoE, and
//!   on K and V; the full layers' K/V taps are generated per token.
//! * **Attention**: GQA with L2-clipped Q/K, RMS-normalised V, a learned
//!   relative-position bias over 1024 distances, a per-head *sink* logit with a
//!   zero value, a sigmoid output gate, and length scaling of Q on full layers.
//!   Local layers see a 1024-token window.
//! * **MoE**: sigmoid router with a selection-only correction bias, top-8 of 128,
//!   normalised and scaled by `route_scale`; capped SwiGLU
//!   (`cg·tanh(g/cg)·σ(g) · cu·tanh(u/cu)`). Experts are carried in the author's
//!   NVFP4 / MXFP8 encoding and expanded inside the dot product — nothing is
//!   re-rounded (the P2-1b principle).
//! * **A loop**: layers `core_start..core_end` run `num_passes` times with
//!   shared weights; each later pass restarts from the state that entered the
//!   core and reads the previous pass only through low-rank *message
//!   controllers*.
//!
//! Everything is read from `config.json`; the family is recognised by its
//! fields, not by a name. The semantics are transcribed from NVIDIA NeMo
//! Automodel's eager reference; `bench/ref_inkling2.py` is an independent f32
//! transcription the tests compare against.
//!
//! Decode is incremental: per (layer, pass) the engine keeps the attention KV
//! (a ring of `window` rows on local layers) and three rows of convolution
//! history for each of the four convolutions. The depth mixture is per token,
//! so it needs no cross-token state.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use weaver_model::json::Json;
use weaver_model::safetensors::{DType, SafeTensors};

use crate::math::{bf16_to_f32, dot, threads};

/// Wall time per stage, nanoseconds: attention, routed MoE, everything else
/// in a layer, then the details of loading (3-5), dense GEMVs (6, calls in 7)
/// and of attention (8: KV upload, 9: the device call). Read with [`prof`],
/// [`prof_load`], [`prof_gemv`] and [`prof_attn_dev`]; reset with
/// [`prof_reset`].
static PROF: [std::sync::atomic::AtomicU64; 10] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// `(dense GEMV calls, n)`: time in single-row projections and how many.
pub fn prof_gemv() -> (f64, u64) {
    (PROF[6].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9, PROF[7].load(std::sync::atomic::Ordering::Relaxed))
}

/// `(expert loading, of which reading from the checkpoint, of which copying to the card)` seconds.
pub fn prof_load() -> (f64, f64, f64) {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
    (g(3), g(4), g(5))
}

/// `(KV upload, device attention call)` seconds inside the attention stage:
/// the f16 ring write and everything `ink_attn` costs (staging, copies,
/// kernel, sync).
pub fn prof_attn_dev() -> (f64, f64) {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
    (g(8), g(9))
}

/// `(attention, moe, layer total)` seconds since the last reset.
pub fn prof() -> (f64, f64, f64) {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
    (g(0), g(1), g(2))
}

/// Same as [`prof_reset`]; kept so callers can say what they mean.
pub fn prof_load_reset() {
    prof_reset();
}

pub fn prof_reset() {
    for p in &PROF {
        p.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

fn prof_add(i: usize, t: std::time::Instant) {
    PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LoopCfg {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

#[derive(Clone, Debug)]
pub struct InkConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub unpadded_vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub local_heads: usize,
    pub local_kv_heads: usize,
    pub local_head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub window: usize,
    pub local: Vec<bool>,
    pub block: usize,
    pub normalize_values: bool,
    pub eps: f32,
    pub value_norm: bool,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub conv_width: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub route_scale: f32,
    pub gate_bias: bool,
    pub softcap: f32,
    pub max_ctx: usize,
    pub looped: Option<LoopCfg>,
    pub eos: Vec<u32>,
}

impl InkConfig {
    /// `Ok(None)` when `dir` is a checkpoint of some other family.
    pub fn from_dir(dir: &Path) -> io::Result<Option<InkConfig>> {
        let text = std::fs::read_to_string(dir.join("config.json"))?;
        let j = Json::parse(&text).map_err(bad)?;
        Self::from_json(&j).map_err(bad)
    }

    pub fn from_json(j: &Json) -> Result<Option<InkConfig>, String> {
        let t = j.get("text_config").unwrap_or(j);
        // The family is its fields: depth-mixing blocks and a learned
        // relative-position width. Nothing else in the engine has either.
        if t.get("n_layers_per_attn_res_block").is_none() || t.get("d_rel").is_none() {
            return Ok(None);
        }
        let u = |k: &str| -> Result<usize, String> {
            t.get(k).and_then(|v| v.as_usize()).ok_or_else(|| format!("config: missing {k}"))
        };
        let uo = |k: &str, d: usize| t.get(k).and_then(|v| v.as_usize()).unwrap_or(d);
        let f = |k: &str| -> Result<f32, String> {
            t.get(k).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| format!("config: missing {k}"))
        };
        let b = |k: &str, d: bool| match t.get(k) {
            Some(Json::Bool(v)) => *v,
            _ => d,
        };
        let n_layers = u("num_hidden_layers")?;
        let mut local = vec![false; n_layers];
        for v in t.get("local_layer_ids").and_then(|a| a.as_array()).unwrap_or(&[]) {
            let i = v.as_usize().ok_or("config: bad local_layer_ids")?;
            if i >= n_layers {
                return Err("config: local_layer_ids out of range".into());
            }
            local[i] = true;
        }
        let heads = u("num_attention_heads")?;
        let kv_heads = u("num_key_value_heads")?;
        let head_dim = u("head_dim")?;
        let mut looped = match t.get("loop_config") {
            Some(l @ Json::Obj(_)) => {
                let g = |k: &str| l.get(k).and_then(|v| v.as_usize()).ok_or_else(|| format!("loop_config: missing {k}"));
                let lc = LoopCfg { start: g("core_start")?, end: g("core_end")?, passes: g("num_passes")? };
                if !(lc.start < lc.end && lc.end <= n_layers && lc.passes >= 1) {
                    return Err("loop_config: bad core range".into());
                }
                Some(lc)
            }
            _ => None,
        };
        // Early exit for measurement: the model was trained with `num_passes`
        // passes, so a lower count changes the function it computes (it is not
        // a cheaper version of the same answer). `WEAVER_INK_LOOP_PASSES=2`
        // trades quality for speed; the default is the checkpoint's value.
        if let Some(l) = looped.as_mut() {
            if let Some(n) = std::env::var("WEAVER_INK_LOOP_PASSES").ok().and_then(|v| v.parse::<usize>().ok()) {
                if n >= 1 {
                    l.passes = n;
                }
            }
        }
        let mut eos = Vec::new();
        for src in [j.get("eos_token_id"), t.get("eos_token_id")] {
            match src {
                Some(Json::Num(n)) => eos.push(*n as u32),
                Some(Json::Arr(a)) => eos.extend(a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32)),
                _ => {}
            }
        }
        eos.dedup();
        let vocab = u("vocab_size")?;
        let cfg = InkConfig {
            hidden: u("hidden_size")?,
            n_layers,
            vocab,
            unpadded_vocab: uo("unpadded_vocab_size", vocab),
            heads,
            kv_heads,
            head_dim,
            local_heads: uo("swa_num_attention_heads", heads),
            local_kv_heads: uo("swa_num_key_value_heads", kv_heads),
            local_head_dim: uo("swa_head_dim", head_dim),
            d_rel: u("d_rel")?,
            rel_extent: u("rel_extent")?,
            window: u("sliding_window_size")?,
            local,
            block: u("n_layers_per_attn_res_block")?,
            normalize_values: b("attn_res_normalize_values", true),
            eps: f("rms_norm_eps")?,
            value_norm: b("use_value_norm_no_gamma", true),
            qk_clip: f("qk_l2_clip_threshold")?,
            rel_clip: f("rel_l2_clip_threshold")?,
            log_floor: f("log_scaling_n_floor")?,
            log_alpha: f("log_scaling_alpha")?,
            conv_width: u("sconv_kernel_size")?,
            n_experts: u("n_routed_experts")?,
            top_k: u("num_experts_per_tok")?,
            inter: u("intermediate_size")?,
            gate_cap: f("mlp_gate_softcap")?,
            up_cap: f("mlp_up_softcap")?,
            route_scale: f("route_scale")?,
            gate_bias: b("use_gate_bias", true),
            softcap: t.get("final_logit_softcapping").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            max_ctx: uo("model_max_length", uo("max_position_embeddings", 1 << 20)),
            looped,
            eos,
        };
        if cfg.block == 0 || cfg.conv_width == 0 || cfg.top_k == 0 || cfg.top_k > cfg.n_experts {
            return Err("config: degenerate depth block, conv width or top-k".into());
        }
        Ok(Some(cfg))
    }

    /// Layer applications in execution order: `(layer, pass)`.
    pub fn schedule(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        match &self.looped {
            None => out.extend((0..self.n_layers).map(|i| (i, 0))),
            Some(l) => {
                out.extend((0..l.start).map(|i| (i, 0)));
                for p in 0..l.passes {
                    out.extend((l.start..l.end).map(|i| (i, p)));
                }
                out.extend((l.end..self.n_layers).map(|i| (i, 0)));
            }
        }
        out
    }

    fn geom(&self, layer: usize) -> (usize, usize, usize) {
        if self.local[layer] {
            (self.local_heads, self.local_kv_heads, self.local_head_dim)
        } else {
            (self.heads, self.kv_heads, self.head_dim)
        }
    }
}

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
        // A 4-bit copy on the card (see `InkModel::shed_dense_to_q4`) first.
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

/// `WEAVER_INK_GEMM=0`: batched projections as per-row f32 GEMVs instead of
/// the tensor-core GEMM (fp16 activations).
fn gemm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_INK_GEMM").map_or(true, |v| v != "0"))
}

fn bf16_matmul_host(w: &[u16], rows: usize, cols: usize, xs: &[f32], n: usize, out: &mut [f32]) {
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
    fn step_rows(&self, x: &[f32], hist: &mut [f32], width: usize, dynamic: Option<&[f32]>, n: usize) -> Vec<f32> {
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
    down: Lin,
    gain: Lin,
    forget: Lin,
}

impl Controller {
    fn apply_rows(&self, dest: &[f32], msg: &[f32], n: usize) -> Vec<f32> {
        if n == 1 {
            return self.apply(dest, msg);
        }
        let d = dest.len() / n;
        let mut cat = Vec::with_capacity(2 * n * d);
        for t in 0..n {
            cat.extend(rms(&dest[t * d..(t + 1) * d], None, 1e-6));
            cat.extend(rms(&msg[t * d..(t + 1) * d], None, 1e-6));
        }
        let h = self.down.mm(&cat, n);
        let g = self.gain.mm(&h, n);
        let f = self.forget.mm(&h, n);
        (0..n * d).map(|i| (1.0 - f[i].tanh()) * dest[i] + g[i].tanh() * msg[i]).collect()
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
    /// Only on tap from a `ink_q3` container: 0.4375 bytes per weight.
    Int3,
}

/// One layer's routed experts, read from the checkpoint an expert at a time.
pub struct Experts {
    fmt: ExpertFmt,
    /// This layer's index, for the int3 container's slot addressing.
    layer: usize,
    w13: String,
    w2: String,
    /// NVFP4 outer scales, per expert, for w13 and w2.
    outer13: Vec<f32>,
    outer2: Vec<f32>,
    rows13: usize,
    cols13: usize,
    rows2: usize,
    cols2: usize,
}

impl Experts {
    fn block(&self) -> usize {
        match self.fmt {
            ExpertFmt::Nvfp4 => 16,
            ExpertFmt::Mxfp8 | ExpertFmt::Int3 => 32,
        }
    }

    /// `(packed bytes, scale bytes)` of one expert's `rows x cols` matrix.
    fn sizes(&self, rows: usize, cols: usize) -> (usize, usize) {
        let packed = match self.fmt {
            ExpertFmt::Nvfp4 => rows * cols / 2,
            ExpertFmt::Mxfp8 => rows * cols,
            ExpertFmt::Int3 => rows * cols * 3 / 8,
        };
        let scale = match self.fmt {
            ExpertFmt::Int3 => rows * (cols / 32) * 2,
            _ => rows * cols / self.block(),
        };
        (packed, scale)
    }

    fn spec(&self) -> Experts {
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
        }
    }

    /// Bytes of one expert (both matrices, values and scales).
    pub fn expert_bytes(&self) -> usize {
        let (a, b) = self.sizes(self.rows13, self.cols13);
        let (c, d) = self.sizes(self.rows2, self.cols2);
        a + b + c + d
    }
}

pub struct InkLayer {
    local: bool,
    boundary: bool,
    /// `[nq * D]`; `None` on layer 0, which reads the partial block directly.
    attn_q: Option<Vec<f32>>,
    mlp_q: Vec<f32>,
    /// One norm (local) or three (Q, K, V).
    norms: Vec<Vec<f32>>,
    mlp_norm: Vec<f32>,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wr: Lin,
    wg: Lin,
    ws: Lin,
    wo: Lin,
    /// `[d_rel * rel_extent]`
    table: Vec<f32>,
    /// The table on the card, when attention runs there.
    table_dev: u64,
    rel_extent: usize,
    qscale: Vec<f32>,
    rscale: Vec<f32>,
    kconv: Conv,
    vconv: Conv,
    attn_conv: Conv,
    mlp_conv: Conv,
    router: Lin,
    router_bias: Vec<f32>,
    pub experts: Experts,
    /// attn, k, v, mlp — loop-core layers only.
    ctrl: Option<[Controller; 4]>,
}

pub struct InkModel {
    pub cfg: InkConfig,
    pub dir: PathBuf,
    st: Arc<SafeTensors>,
    embed_name: String,
    embed_norm: Vec<f32>,
    pub layers: Vec<InkLayer>,
    msg_q: Vec<f32>,
    msg_kv_q: Vec<f32>,
    output_q: Vec<f32>,
    norm: Vec<f32>,
    unembed: Lin,
    on_gpu: bool,
    /// Round the host KV to f16 (see [`InkModel::set_host_kv_f16`]).
    host_kv_f16: bool,
    /// Routed experts cached in VRAM, in their stored encoding.
    gpu_experts: Option<std::sync::Mutex<GpuExperts>>,
    /// Decode read-ahead of the next layer's predicted experts.
    prefetch: Option<Prefetch>,
}

/// The checkpoint's tensors, across shards.
struct Ckpt {
    files: Vec<Arc<SafeTensors>>,
}

impl Ckpt {
    fn open(dir: &Path) -> io::Result<Ckpt> {
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .filter(|p| {
                // The MTP draft head ships beside the text weights; it is not ours.
                p.file_name().and_then(|n| n.to_str()).map_or(true, |n| !n.starts_with("mtp"))
            })
            .collect();
        names.sort();
        if names.is_empty() {
            return Err(bad(format!("no *.safetensors in {}", dir.display())));
        }
        let files = names.iter().map(|p| SafeTensors::open(p).map(Arc::new)).collect::<io::Result<_>>()?;
        Ok(Ckpt { files })
    }

    fn file(&self, name: &str) -> io::Result<&Arc<SafeTensors>> {
        self.files
            .iter()
            .find(|f| f.info(name).is_some())
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("checkpoint has no '{name}'")))
    }

    fn has(&self, name: &str) -> bool {
        self.files.iter().any(|f| f.info(name).is_some())
    }

    fn f32(&self, name: &str) -> io::Result<Vec<f32>> {
        self.file(name)?.read_f32(name)
    }

    fn lin(&self, name: &str) -> io::Result<Lin> {
        let f = self.file(name)?;
        let info = f.info(name).expect("present");
        if info.shape.len() != 2 {
            return Err(bad(format!("{name}: expected a matrix, shape {:?}", info.shape)));
        }
        let (rows, cols) = (info.shape[0], info.shape[1]);
        let w = match info.dtype {
            DType::Bf16 => f.read_bf16_raw(name)?,
            _ => f.read_f32(name)?.into_iter().map(crate::math::f32_to_bf16).collect(),
        };
        Ok(Lin { w, rows, cols })
    }
}

impl InkModel {
    pub fn load(dir: &Path) -> io::Result<InkModel> {
        let gpu_on = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
        Self::load_opts(dir, gpu_on)
    }

    /// `gpu: false` keeps every weight on the host (the exact f32 path).
    pub fn load_opts(dir: &Path, gpu: bool) -> io::Result<InkModel> {
        Self::load_with(dir, gpu, 4096)
    }

    /// Bytes of device KV a context of `ctx` tokens takes (f16 K and V per
    /// layer application; window layers hold `window + chunk` rows).
    pub fn device_kv_bytes(cfg: &InkConfig, ctx: usize) -> usize {
        cfg.schedule()
            .iter()
            .map(|&(i, _)| {
                let (_, kvh, hd) = cfg.geom(i);
                let cap = if cfg.local[i] { (cfg.window + ATTN_ROWS).min(ctx) } else { ctx };
                cap * kvh * hd * 2 * 2
            })
            .sum()
    }

    /// As [`load_opts`](Self::load_opts), with the card's expert pool sized
    /// to leave room for a `ctx`-token device KV.
    pub fn load_with(dir: &Path, gpu: bool, ctx: usize) -> io::Result<InkModel> {
        let cfg = InkConfig::from_dir(dir)?.ok_or_else(|| bad("not a depth-mixed (Inkling 2) checkpoint"))?;
        q3_autoload(dir);
        let ck = Ckpt::open(dir)?;
        let p = "model.llm.";
        let d = cfg.hidden;
        let embed_name = format!("{p}embed.weight");
        let st = ck.file(&embed_name)?.clone();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(Self::load_layer(&ck, &cfg, i)?);
        }
        let (msg_q, msg_kv_q) = if cfg.looped.is_some() {
            (ck.f32(&format!("{p}middle_cycle_cross_pass_queries"))?, ck.f32(&format!("{p}middle_cycle_cross_pass_kv_queries"))?)
        } else {
            (Vec::new(), Vec::new())
        };
        let unembed = ck.lin(&format!("{p}unembed.weight"))?;
        if unembed.cols != d || unembed.rows != cfg.vocab {
            return Err(bad("unembed shape does not match the config"));
        }
        let mut m = InkModel {
            embed_norm: ck.f32(&format!("{p}embed_norm.weight"))?,
            output_q: ck.f32(&format!("{p}attn_res.output_query"))?,
            norm: ck.f32(&format!("{p}norm.weight"))?,
            msg_q,
            msg_kv_q,
            unembed,
            layers,
            embed_name,
            st,
            dir: dir.to_path_buf(),
            cfg,
            on_gpu: false,
            host_kv_f16: false,
            gpu_experts: None,
            prefetch: None,
        };
        if gpu {
            m.on_gpu = m.upload_to_gpu();
            if let Some(p) = std::env::var("WEAVER_INK_ATTN_TILED").ok().and_then(|v| v.parse::<i32>().ok()) {
                crate::gpu::ink_set_attn_policy(p);
            }
            if m.on_gpu && std::env::var("WEAVER_INK_GPU_EXPERTS").map_or(true, |v| v != "0") {
                // The dense half at 4 bits by default: it nearly doubles the
                // expert slots (438 -> 770 with 1.8 GB of the card taken by
                // another program; hit rate 72.7% -> 82.3%, decode +35%) for
                // +1.55% PPL on 512 wikitext tokens (6.675 -> 6.778). Speed
                // first was the user's decision (2026-11-24);
                // WEAVER_INK_DENSE_Q4=0 keeps the bf16 dense half.
                if std::env::var("WEAVER_INK_DENSE_Q4").map_or(true, |v| v != "0") {
                    let head = std::env::var("WEAVER_HEAD_BITS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4) == 4;
                    m.shed_dense_to_q4(head);
                }
                let kv = if m.gpu_attention() { Self::device_kv_bytes(&m.cfg, ctx) } else { 0 };
                m.gpu_experts = GpuExperts::new(&m.cfg, &m.layers, kv).map(std::sync::Mutex::new);
                if m.gpu_experts.is_some() && std::env::var("WEAVER_INK_PREFETCH").map_or(true, |v| v != "0") {
                    m.prefetch = Some(Prefetch::new(m.st.clone(), m.layers.iter().map(|l| l.experts.spec()).collect()));
                }
            }
        }
        Ok(m)
    }

    fn load_layer(ck: &Ckpt, cfg: &InkConfig, i: usize) -> io::Result<InkLayer> {
        let p = format!("model.llm.layers.{i}.");
        let a = format!("{p}attn.");
        let local = cfg.local[i];
        let (h, kvh, hd) = cfg.geom(i);
        let d = cfg.hidden;
        let nq = if local { 1 } else { 3 };
        let attn_q = if i == 0 {
            None
        } else {
            let q = ck.f32(&format!("model.llm.attn_res.attn_queries.{}", i - 1))?;
            if q.len() != nq * d {
                return Err(bad(format!("layer {i}: attention query has {} values, want {}", q.len(), nq * d)));
            }
            Some(q)
        };
        let norms = if local {
            vec![ck.f32(&format!("{p}attn_norm.weight"))?]
        } else {
            vec![
                ck.f32(&format!("{p}q_input_norm.weight"))?,
                ck.f32(&format!("{p}k_input_norm.weight"))?,
                ck.f32(&format!("{p}v_input_norm.weight"))?,
            ]
        };
        let w = cfg.conv_width;
        let static_conv = |name: &str, channels: usize| -> io::Result<Conv> {
            let v = ck.f32(name)?;
            if v.len() != channels * w {
                return Err(bad(format!("{name}: {} taps, want {}", v.len(), channels * w)));
            }
            Ok(Conv::Static { w: v, channels })
        };
        let kv = kvh * hd;
        let (kconv, vconv) = if local {
            (static_conv(&format!("{a}k_sconv.weight"), kv)?, static_conv(&format!("{a}v_sconv.weight"), kv)?)
        } else {
            let dync = |which: &str| -> io::Result<Conv> {
                Ok(Conv::Dynamic {
                    static_w: ck.f32(&format!("{a}{which}_sconv.static_w"))?,
                    proj: ck.lin(&format!("{a}{which}_sconv.weight_proj"))?,
                    channels: kv,
                    heads: kvh,
                })
            };
            (dync("k")?, dync("v")?)
        };
        let ctrl = match &cfg.looped {
            Some(l) if (l.start..l.end).contains(&i) => {
                let c = |n: &str| -> io::Result<Controller> {
                    Ok(Controller {
                        down: ck.lin(&format!("{p}controllers.{n}.down_weight"))?,
                        gain: ck.lin(&format!("{p}controllers.{n}.gain_weight"))?,
                        forget: ck.lin(&format!("{p}controllers.{n}.forget_weight"))?,
                    })
                };
                Some([c("attn")?, c("k")?, c("v")?, c("mlp")?])
            }
            _ => None,
        };
        let rel_extent = if local { cfg.window } else { cfg.rel_extent };
        let table = ck.f32(&format!("{a}rel_logits_proj.proj"))?;
        if table.len() != cfg.d_rel * rel_extent {
            return Err(bad(format!("layer {i}: relative table has {} values", table.len())));
        }
        let e = format!("{p}mlp.experts.");
        let w13 = format!("{e}w13_weight");
        let w2 = format!("{e}w2_weight");
        let f13 = ck.file(&w13)?;
        let i13 = f13.info(&w13).expect("present").clone();
        let i2 = ck.file(&w2)?.info(&w2).expect("present").clone();
        let int3 = q3_store().is_some();
        let fmt = if int3 {
            ExpertFmt::Int3
        } else {
            match i13.dtype {
                DType::U8 => ExpertFmt::Nvfp4,
                DType::F8E4M3 => ExpertFmt::Mxfp8,
                other => return Err(bad(format!("{w13}: expert dtype {other:?} is not NVFP4 or MXFP8"))),
            }
        };
        let widen = |c: usize| if fmt == ExpertFmt::Nvfp4 { c * 2 } else { c };
        let (rows13, cols13) = if int3 { (2 * cfg.inter, d) } else { (i13.shape[1], widen(i13.shape[2])) };
        let (rows2, cols2) = if int3 { (d, cfg.inter) } else { (i2.shape[1], widen(i2.shape[2])) };
        if i13.shape[0] != cfg.n_experts || i2.shape[0] != cfg.n_experts {
            return Err(bad(format!("layer {i}: expert shapes {:?} / {:?} do not match the config", i13.shape, i2.shape)));
        }
        let (outer13, outer2) = if fmt == ExpertFmt::Nvfp4 {
            let o = |n: &str| -> io::Result<Vec<f32>> {
                let amax = ck.f32(&format!("{n}_amax"))?;
                let den = ck.f32(&format!("{n}_outer_scale_denominator"))?;
                let den = *den.first().ok_or_else(|| bad("empty outer-scale denominator"))?;
                if !(den > 0.0) {
                    return Err(bad("NVFP4 outer-scale denominator must be positive"));
                }
                Ok(amax.into_iter().map(|a| a / den).collect())
            };
            (o(&w13)?, o(&w2)?)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(InkLayer {
            local,
            boundary: i % cfg.block == 0,
            attn_q,
            mlp_q: ck.f32(&format!("model.llm.attn_res.mlp_queries.{i}"))?,
            norms,
            mlp_norm: ck.f32(&format!("{p}mlp_norm.weight"))?,
            wq: ck.lin(&format!("{a}wq_du.weight"))?,
            wk: ck.lin(&format!("{a}wk_dv.weight"))?,
            wv: ck.lin(&format!("{a}wv_dv.weight"))?,
            wr: ck.lin(&format!("{a}wr_du.weight"))?,
            wg: ck.lin(&format!("{a}gate_attn.weight"))?,
            ws: ck.lin(&format!("{a}attn_sink_proj.weight"))?,
            wo: ck.lin(&format!("{a}wo_ud.weight"))?,
            table,
            table_dev: 0,
            rel_extent,
            qscale: ck.f32(&format!("{a}q_l2_clip.scale"))?,
            rscale: ck.f32(&format!("{a}rel_l2_clip.scale"))?,
            kconv,
            vconv,
            attn_conv: static_conv(&format!("{p}attn_sconv.weight"), d)?,
            mlp_conv: static_conv(&format!("{p}mlp_sconv.weight"), d)?,
            router: ck.lin(&format!("{p}mlp.gate.weight"))?,
            router_bias: if ck.has(&format!("{p}mlp.gate.bias")) {
                ck.f32(&format!("{p}mlp.gate.bias"))?
            } else {
                vec![0.0; cfg.n_experts]
            },
            experts: Experts { fmt, layer: i, w13, w2, outer13, outer2, rows13, cols13, rows2, cols2 },
            ctrl,
        }
        .check(cfg, h, hd))
    }

    /// Mirror every dense projection on the card at bf16. The experts stay on
    /// the host: 14 GB of them do not fit an 8 GB card.
    fn upload_to_gpu(&mut self) -> bool {
        if !crate::gpu::init() {
            return false;
        }
        let mut ok = crate::gpu::upload_bf16_raw(&self.unembed.w);
        for l in &self.layers {
            for lin in l.lins() {
                ok &= crate::gpu::upload_bf16_raw(&lin.w);
            }
        }
        if ok {
            // The card reads the relative table distance-major (`[extent][d_rel]`)
            // so one key's 16 logits are one 64-byte load instead of 16 strided
            // ones; the host keeps the checkpoint's `[d_rel][extent]`.
            let dr = self.cfg.d_rel;
            for l in &mut self.layers {
                let ext = l.rel_extent;
                let mut bytes = Vec::with_capacity(l.table.len() * 4);
                for d in 0..ext {
                    for k in 0..dr {
                        bytes.extend_from_slice(&l.table[k * ext + d].to_le_bytes());
                    }
                }
                if let Some(a) = crate::gpu::alloc(bytes.len()) {
                    if crate::gpu::copy_in(a, &bytes) {
                        l.table_dev = a;
                    } else {
                        crate::gpu::free_ptr(a);
                    }
                }
            }
        }
        ok
    }

    pub fn on_gpu(&self) -> bool {
        self.on_gpu
    }

    /// Replace the card's bf16 copy of every dense projection with the engine's
    /// 4-bit one (`q4_register_bf16`: groups of 128 columns, verified against
    /// the host before the bf16 copy is freed), as the 35B's dense half does.
    /// `head`: the unembedding too (926 MB of the 1.9 GB). Returns
    /// `(projections converted, device bytes before, after)`.
    pub fn shed_dense_to_q4(&mut self, head: bool) -> (usize, usize, usize) {
        let before = crate::gpu::resident_bytes();
        let mut n = 0;
        if head && crate::gpu::q4_register_bf16(&self.unembed.w, self.unembed.rows, self.unembed.cols) {
            n += 1;
        }
        for l in &self.layers {
            for lin in l.lins() {
                if crate::gpu::q4_register_bf16(&lin.w, lin.rows, lin.cols) {
                    n += 1;
                }
            }
        }
        (n, before, crate::gpu::resident_bytes())
    }

    /// Store the host KV at f16 precision, as the card does, so a host model
    /// can check the card's arithmetic like for like. Applies to new states.
    pub fn set_host_kv_f16(&mut self, on: bool) {
        self.host_kv_f16 = on;
    }

    /// Attention runs on the card: the dense half is there, every relative
    /// table uploaded, and the geometry fits the kernel (head_dim 128,
    /// extent <= 1024). `WEAVER_INK_GPU_ATTN=0` keeps it on the host.
    pub fn gpu_attention(&self) -> bool {
        self.on_gpu
            && std::env::var("WEAVER_INK_GPU_ATTN").map_or(true, |v| v != "0")
            && self.layers.iter().enumerate().all(|(i, l)| {
                let (h, kvh, hd) = self.cfg.geom(i);
                l.table_dev != 0 && hd == 128 && l.rel_extent <= 1024 && h % kvh == 0
            })
    }

    /// Free about `bytes` of expert slots (least recently used first) so a
    /// scratch allocation can succeed. False when nothing could be freed.
    fn release_experts(&self, bytes: usize) -> bool {
        match &self.gpu_experts {
            Some(g) => g.lock().expect("expert cache").release(bytes) > 0,
            None => false,
        }
    }

    /// Predict the next application's experts by running its router on this
    /// layer's MoE input (the residual stream moves little between layers) and
    /// read the ones not resident ahead of time.
    fn predict_next(&self, pf: &Prefetch, j: usize, x: &[f32]) {
        let c = &self.cfg;
        let l = &self.layers[j];
        let scores = l.router.apply(x);
        let choice = |e: usize| {
            let s = crate::math::sigmoid(scores[e]);
            if c.gate_bias { s + l.router_bias[e] } else { s }
        };
        let mut order: Vec<usize> = (0..c.n_experts).collect();
        order.sort_by(|&a, &b| choice(b).partial_cmp(&choice(a)).unwrap_or(std::cmp::Ordering::Equal));
        let Some(g) = &self.gpu_experts else { return };
        let want: Vec<usize> = {
            let g = g.lock().expect("expert cache");
            order[..c.top_k].iter().copied().filter(|&e| !g.map.contains_key(&(j, e))).collect()
        };
        for e in want {
            pf.request(j, e);
        }
    }

    /// `(issued, used, dropped)` of the decode read-ahead.
    pub fn prefetch_stats(&self) -> Option<(u64, u64, u64)> {
        self.prefetch.as_ref().map(|p| p.stats())
    }

    /// `(bytes held, capacity, hits)` of the host-RAM expert tier.
    pub fn ram_tier_stats(&self) -> Option<(usize, usize, u64)> {
        self.gpu_experts.as_ref().map(|g| {
            let g = g.lock().expect("expert cache");
            (g.ram.bytes, g.ram.cap, g.ram.hits)
        })
    }

    /// `(slots, hits, misses, bytes uploaded)` of the VRAM expert cache.
    pub fn expert_cache_stats(&self) -> Option<(usize, u64, u64, u64)> {
        self.gpu_experts.as_ref().map(|g| {
            let g = g.lock().expect("expert cache");
            (g.pools.iter().map(|p| p.slots.len()).sum(), g.hits, g.misses, g.bytes)
        })
    }

    pub fn n_params(&self) -> u64 {
        let c = &self.cfg;
        let dense: u64 = self.layers.iter().map(|l| l.lins().map(|x| x.w.len() as u64).sum::<u64>()).sum();
        let experts = c.n_layers as u64 * c.n_experts as u64 * 3 * c.hidden as u64 * c.inter as u64;
        dense + experts + 2 * c.vocab as u64 * c.hidden as u64
    }

    pub fn new_state(&self, ctx: usize) -> InkState {
        let c = &self.cfg;
        let sched = c.schedule();
        let h = c.conv_width - 1;
        let apps = sched
            .iter()
            .map(|&(i, _)| {
                let (_, kvh, hd) = c.geom(i);
                let kv = kvh * hd;
                // Window layers keep a chunk of slack beyond the window: a
                // chunk's keys are appended before its rows attend.
                let cap = if c.local[i] { (c.window + ATTN_ROWS).min(ctx.max(1)) } else { ctx.max(1) };
                AppState {
                    cap,
                    pushed: 0,
                    dev_k: 0,
                    dev_v: 0,
                    dev_tried: false,
                    f16: self.host_kv_f16,
                    k: Vec::with_capacity(cap.min(4096) * kv),
                    v: Vec::with_capacity(cap.min(4096) * kv),
                    k_hist: vec![0.0; h * kv],
                    v_hist: vec![0.0; h * kv],
                    attn_hist: vec![0.0; h * c.hidden],
                    mlp_hist: vec![0.0; h * c.hidden],
                }
            })
            .collect();
        InkState { pos: 0, apps, ctx }
    }

    fn embed_row(&self, id: u32) -> io::Result<Vec<f32>> {
        let d = self.cfg.hidden;
        if id as usize >= self.cfg.vocab {
            return Err(bad(format!("token {id} is outside the vocabulary")));
        }
        let mut raw = vec![0u8; d * 2];
        self.st.read_raw_at(&self.embed_name, (id as u64) * (d as u64) * 2, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    }

    /// Run `ids` through the model from the state's next position, in chunks of
    /// [`prefill_chunk`] rows: every layer application sees a chunk's rows
    /// together (one GEMM per projection, the routed experts grouped). Returns
    /// the softcapped scores for the last row, or for every row with `all`.
    pub fn forward(&self, st: &mut InkState, ids: &[u32], all: bool) -> io::Result<Vec<Vec<f32>>> {
        self.forward_chunked(st, ids, all, prefill_chunk())
    }

    /// [`forward`](Self::forward) with an explicit chunk (at most
    /// [`prefill_chunk`], which sized the window rings).
    pub fn forward_chunked(&self, st: &mut InkState, ids: &[u32], all: bool, chunk: usize) -> io::Result<Vec<Vec<f32>>> {
        let chunk = chunk.max(1);
        let mut out = Vec::new();
        for (ci, part) in ids.chunks(chunk).enumerate() {
            let last_chunk = (ci + 1) * chunk >= ids.len();
            let mut got = self.forward_chunk(st, part, all, all || last_chunk)?;
            out.append(&mut got);
        }
        Ok(out)
    }

    /// Run one token through the model at the state's next position. Returns
    /// the softcapped scores when `want`.
    pub fn step(&self, st: &mut InkState, id: u32, want: bool) -> io::Result<Option<Vec<f32>>> {
        let mut v = self.forward_chunk(st, &[id], false, want)?;
        Ok(v.pop())
    }

    fn forward_chunk(&self, st: &mut InkState, ids: &[u32], all: bool, want: bool) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let n = ids.len();
        let d = c.hidden;
        if n == 0 {
            return Ok(Vec::new());
        }
        if st.pos + n > st.ctx {
            return Err(bad(format!("context full ({} tokens)", st.ctx)));
        }
        let p0 = st.pos;
        let mut x = Vec::with_capacity(n * d);
        for &id in ids {
            x.extend(rms(&self.embed_row(id)?, Some(&self.embed_norm), c.eps));
        }
        let mut state = Depth { blocks: Vec::new(), partial: x };
        let sched = c.schedule();
        let mut app = 0usize;
        let mut run = |state: &mut Depth, i: usize, bank: Option<&Depth>, mq: Option<[&[f32]; 4]>, app: &mut usize| -> io::Result<()> {
            let tl = std::time::Instant::now();
            let next = [sched.get(*app + 1).map(|&(j, _)| j), sched.get(*app + 2).map(|&(j, _)| j)];
            let r = self.layer(i, &mut st.apps[*app], state, bank, mq, p0, n, next);
            prof_add(2, tl);
            *app += 1;
            r
        };
        match &c.looped {
            None => {
                for i in 0..c.n_layers {
                    run(&mut state, i, None, None, &mut app)?;
                }
            }
            Some(l) => {
                for i in 0..l.start {
                    run(&mut state, i, None, None, &mut app)?;
                }
                let prelude = state.clone();
                for pass in 0..l.passes {
                    let bank = if pass > 0 {
                        let b = Depth { blocks: state.blocks[prelude.blocks.len() + 1..].to_vec(), partial: state.partial.clone() };
                        state = prelude.clone();
                        Some(b)
                    } else {
                        None
                    };
                    for (off, i) in (l.start..l.end).enumerate() {
                        let (a, b) = (2 * off, 2 * off + 1);
                        let mq = bank.as_ref().map(|_| {
                            [
                                &self.msg_q[a * d..(a + 1) * d],
                                &self.msg_kv_q[a * d..(a + 1) * d],
                                &self.msg_kv_q[b * d..(b + 1) * d],
                                &self.msg_q[b * d..(b + 1) * d],
                            ]
                        });
                        run(&mut state, i, bank.as_ref(), mq, &mut app)?;
                    }
                }
                for i in l.end..c.n_layers {
                    run(&mut state, i, None, None, &mut app)?;
                }
            }
        }
        st.pos += n;
        if !want {
            return Ok(Vec::new());
        }
        let rows: Vec<usize> = if all { (0..n).collect() } else { vec![n - 1] };
        let m = rows.len();
        let mut hs = Vec::with_capacity(m * d);
        for &r in &rows {
            let blocks: Vec<Vec<f32>> = state.blocks.iter().map(|b| b[r * d..(r + 1) * d].to_vec()).collect();
            let h = mix(&blocks, &state.partial[r * d..(r + 1) * d], &self.output_q, 1, c.normalize_values).remove(0);
            hs.extend(rms(&h, Some(&self.norm), c.eps));
        }
        let scores = self.unembed.mm(&hs, m);
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut l = scores[r * c.vocab..(r + 1) * c.vocab].to_vec();
            if c.softcap > 0.0 {
                for v in l.iter_mut() {
                    *v = c.softcap * (*v / c.softcap).tanh();
                }
            }
            for v in l[c.unpadded_vocab.min(c.vocab)..].iter_mut() {
                *v = f32::NEG_INFINITY;
            }
            out.push(l);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, i: usize, app: &mut AppState, state: &mut Depth, bank: Option<&Depth>, mq: Option<[&[f32]; 4]>, p0: usize, n: usize, next: [Option<usize>; 2]) -> io::Result<()> {
        let c = &self.cfg;
        let d = c.hidden;
        let l = &self.layers[i];
        let nq = if l.local { 1 } else { 3 };
        let mut streams: Vec<Vec<f32>> = match &l.attn_q {
            None => vec![state.partial.clone(); nq],
            Some(q) => mix_rows(&state.blocks, &state.partial, q, nq, c.normalize_values, n, d),
        };
        let mut norms: Vec<&Vec<f32>> = l.norms.iter().collect();
        let mut messages = None;
        if let (Some(bank), Some(mq)) = (bank, mq) {
            let ctrl = l.ctrl.as_ref().ok_or_else(|| bad(format!("layer {i} has no loop controllers")))?;
            let mut qs = Vec::with_capacity(4 * d);
            for q in mq {
                qs.extend_from_slice(q);
            }
            let msg = mix_rows(&bank.blocks, &bank.partial, &qs, 4, true, n, d);
            if l.local {
                streams = vec![streams[0].clone(), streams[0].clone(), streams[0].clone()];
                norms = vec![norms[0], norms[0], norms[0]];
            }
            streams = (0..3).map(|k| ctrl[k].apply_rows(&streams[k], &msg[k], n)).collect();
            messages = Some(msg);
        }
        let normed: Vec<Vec<f32>> = streams.iter().zip(&norms).map(|(s, w)| rms_rows(s, Some(w), c.eps, d)).collect();
        let (xq, xk, xv) = if normed.len() == 1 { (&normed[0], &normed[0], &normed[0]) } else { (&normed[0], &normed[1], &normed[2]) };
        let ta = std::time::Instant::now();
        let att = self.attention(i, app, xq, xk, xv, p0, n)?;
        prof_add(0, ta);
        let att = l.attn_conv.step_rows(&att, &mut app.attn_hist, c.conv_width, None, n);
        if l.boundary {
            let sealed = std::mem::replace(&mut state.partial, att);
            state.blocks.push(sealed);
        } else {
            for (p, a) in state.partial.iter_mut().zip(&att) {
                *p += a;
            }
        }
        let mut ms = mix_rows(&state.blocks, &state.partial, &l.mlp_q, 1, c.normalize_values, n, d).remove(0);
        if let (Some(msg), Some(ctrl)) = (&messages, &l.ctrl) {
            ms = ctrl[3].apply_rows(&ms, &msg[3], n);
        }
        let mi = rms_rows(&ms, Some(&l.mlp_norm), c.eps, d);
        let tm = std::time::Instant::now();
        let mo = self.moe(i, l, &mi, n, next)?;
        prof_add(1, tm);
        let mo = l.mlp_conv.step_rows(&mo, &mut app.mlp_hist, c.conv_width, None, n);
        for (p, m) in state.partial.iter_mut().zip(&mo) {
            *p += m;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, i: usize, app: &mut AppState, xq: &[f32], xk: &[f32], xv: &[f32], p0: usize, n: usize) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let l = &self.layers[i];
        let (h, kvh, hd) = c.geom(i);
        let kv = kvh * hd;
        let dr = c.d_rel;
        let mut q = l.wq.mm(xq, n);
        let k_raw = l.wk.mm(xk, n);
        let v_raw = l.wv.mm(xv, n);
        let mut r = l.wr.mm(xq, n);
        let gate = l.wg.mm(xq, n);
        let sink = l.ws.mm(xq, n);
        let mut k = l.kconv.step_rows(&k_raw, &mut app.k_hist, c.conv_width, Some(xk), n);
        let mut v = l.vconv.step_rows(&v_raw, &mut app.v_hist, c.conv_width, Some(xv), n);
        for t in 0..n {
            let pos = p0 + t;
            let tau = if l.local { 1.0 } else { 1.0 + c.log_alpha * (((pos as f32 + 1.0) / c.log_floor).max(1.0)).ln() };
            for hh in 0..h {
                let o = t * h * hd + hh * hd;
                l2clip(&mut q[o..o + hd], Some(&l.qscale[hh * hd..(hh + 1) * hd]), c.qk_clip, tau);
                let o = t * h * dr + hh * dr;
                l2clip(&mut r[o..o + dr], Some(&l.rscale[hh * dr..(hh + 1) * dr]), c.rel_clip, tau);
            }
            for kh in 0..kvh {
                let o = t * kv + kh * hd;
                l2clip(&mut k[o..o + hd], None, c.qk_clip, 1.0);
                if c.value_norm {
                    let nv = rms(&v[o..o + hd], None, c.eps);
                    v[o..o + hd].copy_from_slice(&nv);
                }
            }
        }
        // Sub-chunks of at most ATTN_ROWS: append their keys, then attend. The
        // window rings carry ATTN_ROWS of slack, so a prompt of any length goes
        // through a layer without the ring growing.
        let on_dev = self.gpu_attention() && app.device(kv);
        let mut ctx = vec![0.0f32; n * h * hd];
        let mut t0 = 0;
        while t0 < n {
            let m = ATTN_ROWS.min(n - t0);
            let (qs, rs, ss) = (&q[t0 * h * hd..(t0 + m) * h * hd], &r[t0 * h * dr..(t0 + m) * h * dr], &sink[t0 * h..(t0 + m) * h]);
            let out = &mut ctx[t0 * h * hd..(t0 + m) * h * hd];
            if on_dev {
                let tp = std::time::Instant::now();
                if !app.push_device(&k[t0 * kv..(t0 + m) * kv], &v[t0 * kv..(t0 + m) * kv], kv, m) {
                    return Err(bad("device KV write failed"));
                }
                prof_add(8, tp);
                let held = app.pushed.min(app.cap);
                let geom = [h, kvh, hd, dr, l.rel_extent, if l.local { c.window } else { 0 }, app.cap, p0 + t0, app.pushed - held];
                let tk = std::time::Instant::now();
                let mut done = crate::gpu::ink_attn(qs, rs, ss, app.dev_k, app.dev_v, l.table_dev, m, geom, (hd as f32).powf(-0.5), out);
                if !done && self.release_experts(512 << 20) {
                    // The card was full: experts give way to the attention scratch.
                    done = crate::gpu::ink_attn(qs, rs, ss, app.dev_k, app.dev_v, l.table_dev, m, geom, (hd as f32).powf(-0.5), out);
                }
                prof_add(9, tk);
                if !done {
                    return Err(bad(format!("device attention failed (rc {}): {}", crate::gpu::ink_attn_rc(), crate::gpu::last_error())));
                }
            } else {
                for t in t0..t0 + m {
                    app.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
                }
                out.copy_from_slice(&attend_host(l.local.then_some(c.window), &l.table, l.rel_extent, dr, app, qs, rs, ss, p0 + t0, m, (h, kvh, hd)));
            }
            t0 += m;
        }
        for (x, g) in ctx.iter_mut().zip(&gate) {
            *x *= crate::math::sigmoid(*g);
        }
        Ok(l.wo.mm(&ctx, n))
    }

    fn moe(&self, i: usize, l: &InkLayer, x: &[f32], n: usize, next: [Option<usize>; 2]) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.hidden;
        let scores = l.router.mm(x, n);
        let mut picked = Vec::with_capacity(n * c.top_k);
        let mut weights = Vec::with_capacity(n * c.top_k);
        for t in 0..n {
            let s: Vec<f32> = scores[t * c.n_experts..(t + 1) * c.n_experts].iter().map(|&v| crate::math::sigmoid(v)).collect();
            let choice = |e: usize| if c.gate_bias { s[e] + l.router_bias[e] } else { s[e] };
            let mut order: Vec<usize> = (0..c.n_experts).collect();
            order.sort_by(|&a, &b| choice(b).partial_cmp(&choice(a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let top = &order[..c.top_k];
            let total: f32 = top.iter().map(|&e| s[e]).sum::<f32>() + 1e-20;
            for &e in top {
                picked.push(e);
                weights.push(s[e] / total * c.route_scale);
            }
        }
        // Two applications ahead: the second gets a whole extra layer of
        // compute to hide its reads behind.
        if let (Some(pf), true) = (&self.prefetch, n == 1) {
            for j in next.into_iter().flatten() {
                self.predict_next(pf, j, x);
            }
        }
        if let Some(g) = &self.gpu_experts {
            let mut g = g.lock().expect("expert cache");
            let got = if n == 1 {
                g.run(&self.st, c, i, &l.experts, &picked, &weights, x, self.prefetch.as_ref())?
            } else {
                g.run_rows(&self.st, c, i, &l.experts, &picked, &weights, x, n)?
            };
            if let Some(y) = got {
                return Ok(y);
            }
        }
        let mut y = vec![0.0f32; n * d];
        for t in 0..n {
            let ks = t * c.top_k..(t + 1) * c.top_k;
            let outs = self.run_experts(l, &picked[ks.clone()], &weights[ks], &x[t * d..(t + 1) * d])?;
            for o in outs {
                for (a, b) in y[t * d..(t + 1) * d].iter_mut().zip(&o) {
                    *a += b;
                }
            }
        }
        Ok(y)
    }

    /// The selected experts' weighted outputs, one per expert, in `picked`
    /// order (summed by the caller in that fixed order, so the result does not
    /// depend on which thread finished first).
    fn run_experts(&self, l: &InkLayer, picked: &[usize], weights: &[f32], x: &[f32]) -> io::Result<Vec<Vec<f32>>> {
        let ex = &l.experts;
        let nt = threads().max(1).min(picked.len());
        let mut outs: Vec<io::Result<Vec<f32>>> = (0..picked.len()).map(|_| Ok(Vec::new())).collect();
        std::thread::scope(|s| {
            let per = picked.len().div_ceil(nt);
            for (ci, slot) in outs.chunks_mut(per).enumerate() {
                let st = &self.st;
                let c = &self.cfg;
                s.spawn(move || {
                    for (k, o) in slot.iter_mut().enumerate() {
                        let idx = ci * per + k;
                        *o = expert_forward(st, ex, picked[idx], weights[idx], x, c);
                    }
                });
            }
        });
        outs.into_iter().collect()
    }
}

/// Rows per prefill chunk (`WEAVER_INK_CHUNK`). The window layers' KV rings
/// carry this much slack beyond the window, so every row of a chunk still sees
/// its whole window after the chunk's keys are appended.
/// Rows per tensor-core GEMM call.
const GEMM_ROWS: usize = 512;

/// Rows attended per sub-chunk; also the window rings' slack beyond the window.
const ATTN_ROWS: usize = 1024;

/// Rows per grouped-expert launch (bounds the card's assignment scratch).
const MOE_ROWS: usize = 1024;

pub fn prefill_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("WEAVER_INK_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(8192))
}

fn cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Host attention for `n` rows at positions `p0..p0+n` over the app's cache
/// (which already holds them): GQA, relative bias over `rel_extent`, a sink
/// logit with a zero value, and the window on local layers. Split over
/// (row, head) pairs.
#[allow(clippy::too_many_arguments)]
fn attend_host(window: Option<usize>, table: &[f32], ext: usize, dr: usize, app: &AppState, q: &[f32], r: &[f32], sink: &[f32], p0: usize, n: usize, geom: (usize, usize, usize)) -> Vec<f32> {
    let (h, kvh, hd) = geom;
    let kv = kvh * hd;
    let g = h / kvh;
    let scale = (hd as f32).powf(-0.5);
    let held = app.len(kv);
    let first_kept = app.pushed - held;
    let mut ctx = vec![0.0f32; n * h * hd];
    let work = n * h;
    let nt = cores().min(work).max(1);
    let per = work.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, part) in ctx.chunks_mut(per * hd).enumerate() {
            s.spawn(move || {
                let mut scores = Vec::new();
                for (k, out) in part.chunks_mut(hd).enumerate() {
                    let job = ci * per + k;
                    let (t, hh) = (job / h, job % h);
                    let pos = p0 + t;
                    let lo = window.map_or(0, |w| (pos + 1).saturating_sub(w)).max(first_kept);
                    let kh = hh / g;
                    let qh = &q[t * h * hd + hh * hd..t * h * hd + (hh + 1) * hd];
                    let rh = &r[t * h * dr + hh * dr..t * h * dr + (hh + 1) * dr];
                    let sk = sink[t * h + hh];
                    scores.clear();
                    let mut best = sk;
                    for p in lo..=pos {
                        let row = app.row(p, kv);
                        let mut v_ = dot(qh, &app.k[row + kh * hd..row + (kh + 1) * hd]) * scale;
                        let dist = pos - p;
                        if dist < ext {
                            let mut b = 0.0f32;
                            for (ri, rv) in rh.iter().enumerate() {
                                b += rv * table[ri * ext + dist];
                            }
                            v_ += b;
                        }
                        best = best.max(v_);
                        scores.push(v_);
                    }
                    let mut sum = (sk - best).exp();
                    for sc in scores.iter_mut() {
                        *sc = (*sc - best).exp();
                        sum += *sc;
                    }
                    for (j, w) in scores.iter().enumerate() {
                        let row = app.row(lo + j, kv);
                        let vr = &app.v[row + kh * hd..row + (kh + 1) * hd];
                        let w = w / sum;
                        for (o, x) in out.iter_mut().zip(vr) {
                            *o += w * x;
                        }
                    }
                }
            });
        }
    });
    ctx
}

impl InkLayer {
    fn lins(&self) -> impl Iterator<Item = &Lin> {
        let mut v: Vec<&Lin> = vec![&self.wq, &self.wk, &self.wv, &self.wr, &self.wg, &self.ws, &self.wo, &self.router];
        for c in [&self.kconv, &self.vconv] {
            if let Conv::Dynamic { proj, .. } = c {
                v.push(proj);
            }
        }
        if let Some(ctrl) = &self.ctrl {
            for c in ctrl {
                v.extend([&c.down, &c.gain, &c.forget]);
            }
        }
        v.into_iter()
    }

    fn check(self, cfg: &InkConfig, h: usize, hd: usize) -> InkLayer {
        debug_assert_eq!(self.wq.rows, h * hd);
        debug_assert_eq!(self.wr.rows, h * cfg.d_rel);
        debug_assert_eq!(self.qscale.len(), h * hd);
        self
    }
}

impl Drop for InkModel {
    fn drop(&mut self) {
        for l in &self.layers {
            crate::gpu::free_ptr(l.table_dev);
        }
        if let Some(g) = self.gpu_experts.take() {
            for p in g.into_inner().map(|g| g.pools).unwrap_or_default() {
                for a in p.slots {
                    crate::gpu::free_ptr(a);
                }
            }
        }
        if !self.on_gpu {
            return;
        }
        let f = |w: &Vec<u16>| crate::gpu::forget(w.as_ptr() as usize, w.len());
        f(&self.unembed.w);
        for l in &self.layers {
            for lin in l.lins() {
                f(&lin.w);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Experts: the author's encodings, expanded inside the dot product
// ---------------------------------------------------------------------------

/// OCP E4M3 (bias 7, no infinities; 0x7F/0xFF are NaN).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0x0F) as i32;
    let m = (b & 0x07) as f32;
    if e == 0x0F && (b & 0x07) == 0x07 {
        return f32::NAN;
    }
    if e == 0 {
        sign * (m / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

fn e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (b, v) in t.iter_mut().enumerate() {
            *v = e4m3_to_f32(b as u8);
        }
        t
    })
}

const FP4: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// One packed byte as its two E2M1 values, low nibble first.
fn fp4_pairs() -> &'static [[f32; 2]; 256] {
    static T: std::sync::OnceLock<[[f32; 2]; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0.0f32; 2]; 256];
        for (b, v) in t.iter_mut().enumerate() {
            *v = [FP4[b & 15], FP4[b >> 4]];
        }
        t
    })
}

/// `out[r] = sum_c W[r, c] x[c]` for one expert matrix in its packed encoding.
fn packed_gemv(fmt: ExpertFmt, packed: &[u8], scales: &[u8], rows: usize, cols: usize, outer: f32, x: &[f32], out: &mut [f32]) {
    let e4 = e4m3_table();
    match fmt {
        ExpertFmt::Nvfp4 => {
            let pairs = fp4_pairs();
            let bpr = cols / 2;
            let spr = cols / 16;
            for r in 0..rows {
                let pr = &packed[r * bpr..(r + 1) * bpr];
                let sr = &scales[r * spr..(r + 1) * spr];
                let mut acc = 0.0f32;
                for (bi, s) in sr.iter().enumerate() {
                    let bytes = &pr[bi * 8..bi * 8 + 8];
                    let xs = &x[bi * 16..bi * 16 + 16];
                    let mut blk = 0.0f32;
                    for (j, b) in bytes.iter().enumerate() {
                        let [lo, hi] = pairs[*b as usize];
                        blk += lo * xs[2 * j] + hi * xs[2 * j + 1];
                    }
                    acc += e4[*s as usize] * blk;
                }
                out[r] = acc * outer;
            }
        }
        ExpertFmt::Int3 => {
            let spr = cols / 32;
            for r in 0..rows {
                let pr = &packed[r * spr * 12..(r + 1) * spr * 12];
                let sr = &scales[r * spr * 2..(r + 1) * spr * 2];
                let mut acc = 0.0f32;
                for b in 0..spr {
                    let w = &pr[b * 12..b * 12 + 12];
                    let word = |i: usize| u32::from_le_bytes([w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]]) as u64;
                    let (w0, w1, w2) = (word(0), word(1), word(2));
                    let xs = &x[b * 32..b * 32 + 32];
                    let mut blk = 0.0f32;
                    for (i, xv) in xs.iter().enumerate() {
                        let bit = 3 * i;
                        let code = match bit / 32 {
                            0 => (w0 | (w1 << 32)) >> (bit % 32),
                            1 => (w1 | (w2 << 32)) >> (bit % 32),
                            _ => w2 >> (bit % 32),
                        } & 7;
                        blk += (code as f32 - 4.0) * xv;
                    }
                    let s = u16::from_le_bytes([sr[b * 2], sr[b * 2 + 1]]);
                    acc += crate::math::f16_to_f32(s) * blk;
                }
                out[r] = acc * outer;
            }
        }
        ExpertFmt::Mxfp8 => {
            let spr = cols / 32;
            for r in 0..rows {
                let pr = &packed[r * cols..(r + 1) * cols];
                let sr = &scales[r * spr..(r + 1) * spr];
                let mut acc = 0.0f32;
                for (bi, s) in sr.iter().enumerate() {
                    let mut blk = 0.0f32;
                    for j in 0..32 {
                        blk += e4[pr[bi * 32 + j] as usize] * x[bi * 32 + j];
                    }
                    acc += 2f32.powi(*s as i32 - 127) * blk;
                }
                out[r] = acc;
            }
        }
    }
}

fn read_expert(st: &SafeTensors, ex: &Experts, name: &str, e: usize, rows: usize, cols: usize) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let (pb, sb) = ex.sizes(rows, cols);
    if q3_store().is_some() {
        let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
        let b = read_blob(st, ex, e)?;
        debug_assert_eq!(b.len(), total);
        let (po, so) = if name == ex.w13 { (0, o_s13) } else { (o_p2, o_s2) };
        return Ok((b[po..po + pb].to_vec(), b[so..so + sb].to_vec()));
    }
    let mut packed = vec![0u8; pb];
    let mut scales = vec![0u8; sb];
    st.read_raw_at(name, (e * pb) as u64, &mut packed)?;
    st.read_raw_at(&format!("{name}_scale"), (e * sb) as u64, &mut scales)?;
    Ok((packed, scales))
}

fn expert_forward(st: &SafeTensors, ex: &Experts, e: usize, weight: f32, x: &[f32], c: &InkConfig) -> io::Result<Vec<f32>> {
    let (p13, s13) = read_expert(st, ex, &ex.w13, e, ex.rows13, ex.cols13)?;
    let o13 = if ex.fmt == ExpertFmt::Nvfp4 { ex.outer13[e] } else { 1.0 };
    let mut gu = vec![0.0f32; ex.rows13];
    packed_gemv(ex.fmt, &p13, &s13, ex.rows13, ex.cols13, o13, x, &mut gu);
    let (gc, uc) = (c.gate_cap, c.up_cap);
    let act: Vec<f32> = (0..ex.rows13 / 2)
        .map(|j| {
            // Rows are interleaved: even = gate, odd = up.
            let (g, u) = (gu[2 * j], gu[2 * j + 1]);
            gc * (g / gc).tanh() * crate::math::sigmoid(g) * (uc * (u / uc).tanh()) * weight
        })
        .collect();
    let (p2, s2) = read_expert(st, ex, &ex.w2, e, ex.rows2, ex.cols2)?;
    let o2 = if ex.fmt == ExpertFmt::Nvfp4 { ex.outer2[e] } else { 1.0 };
    let mut y = vec![0.0f32; ex.rows2];
    packed_gemv(ex.fmt, &p2, &s2, ex.rows2, ex.cols2, o2, &act, &mut y);
    Ok(y)
}

// ---------------------------------------------------------------------------
// State and small kernels
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Depth {
    blocks: Vec<Vec<f32>>,
    partial: Vec<f32>,
}

/// One layer application's decode state.
pub struct AppState {
    cap: usize,
    pushed: usize,
    /// f16 K and V rings on the card (0 = none); decided once, at first use.
    dev_k: u64,
    dev_v: u64,
    dev_tried: bool,
    /// Host KV rounded to f16, as the card stores it (for like-for-like checks).
    f16: bool,
    k: Vec<f32>,
    v: Vec<f32>,
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
    attn_hist: Vec<f32>,
    mlp_hist: Vec<f32>,
}

impl AppState {
    /// Append the next position's K and V. Rows live at `position % cap`, so a
    /// local layer's cache is a ring of its window.
    fn push(&mut self, k: &[f32], v: &[f32], kv: usize) {
        if self.f16 {
            let r = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| crate::math::f16_to_f32(crate::math::f32_to_f16(v))).collect() };
            let (k, v) = (r(k), r(v));
            return self.push_exact(&k, &v, kv);
        }
        self.push_exact(k, v, kv)
    }

    fn push_exact(&mut self, k: &[f32], v: &[f32], kv: usize) {
        if self.k.len() / kv < self.cap {
            self.k.extend_from_slice(k);
            self.v.extend_from_slice(v);
        } else {
            let slot = self.pushed % self.cap;
            self.k[slot * kv..(slot + 1) * kv].copy_from_slice(k);
            self.v[slot * kv..(slot + 1) * kv].copy_from_slice(v);
        }
        self.pushed += 1;
    }

    /// Whether this application's KV lives on the card, allocating it on
    /// first use. Refused once means host for the life of the state.
    fn device(&mut self, kv: usize) -> bool {
        if !self.dev_tried {
            self.dev_tried = true;
            if self.pushed == 0 {
                let bytes = self.cap * kv * 2;
                let k = crate::gpu::alloc(bytes);
                let v = crate::gpu::alloc(bytes);
                match (k, v) {
                    (Some(k), Some(v)) => {
                        self.dev_k = k;
                        self.dev_v = v;
                    }
                    (k, v) => {
                        k.map(crate::gpu::free_ptr);
                        v.map(crate::gpu::free_ptr);
                    }
                }
            }
        }
        self.dev_k != 0
    }

    /// Append `n` rows to the device rings as f16, split at the wrap.
    fn push_device(&mut self, k: &[f32], v: &[f32], kv: usize, n: usize) -> bool {
        let kh: Vec<u16> = k.iter().map(|&x| crate::math::f32_to_f16(x)).collect();
        let vh: Vec<u16> = v.iter().map(|&x| crate::math::f32_to_f16(x)).collect();
        let mut t = 0;
        while t < n {
            let slot = (self.pushed + t) % self.cap;
            let run = (self.cap - slot).min(n - t);
            let off = (slot * kv * 2) as u64;
            if !crate::gpu::ink_kv_put(self.dev_k + off, &kh[t * kv..(t + run) * kv]) || !crate::gpu::ink_kv_put(self.dev_v + off, &vh[t * kv..(t + run) * kv]) {
                return false;
            }
            t += run;
        }
        self.pushed += n;
        true
    }

    /// Rows held.
    fn len(&self, kv: usize) -> usize {
        self.k.len() / kv
    }

    /// Start of absolute position `p`'s row.
    fn row(&self, p: usize, kv: usize) -> usize {
        (p % self.cap) * kv
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        crate::gpu::free_ptr(self.dev_k);
        crate::gpu::free_ptr(self.dev_v);
    }
}

pub struct InkState {
    pos: usize,
    apps: Vec<AppState>,
    ctx: usize,
}

impl InkState {
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Bytes of KV and convolution history held.
    pub fn bytes(&self) -> usize {
        self.apps
            .iter()
            .map(|a| {
                let dev = if a.dev_k != 0 { 2 * a.pushed.min(a.cap) * (a.k_hist.len() / 3) * 2 } else { 0 };
                dev + 4 * (a.k.len() + a.v.len() + a.k_hist.len() + a.v_hist.len() + a.attn_hist.len() + a.mlp_hist.len())
            })
            .sum()
    }
}

/// `x / rms(x) * w`, with the reference's epsilon placement.
fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// `f(row index, row out)` over `out`'s rows of `width`, split over cores
/// when there are enough rows to pay for the threads.
fn par_rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], width: usize, f: F) {
    let n = out.len() / width.max(1);
    let nt = cores().min(n / 16).max(1);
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

fn rms_rows(x: &[f32], w: Option<&[f32]>, eps: f32, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    par_rows(&mut out, d, |t, o| o.copy_from_slice(&rms(&x[t * d..(t + 1) * d], w, eps)));
    out
}

/// [`mix`] for `n` rows; each returned buffer is `n x d`.
fn mix_rows(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32], nq: usize, normalize_values: bool, n: usize, d: usize) -> Vec<Vec<f32>> {
    // Rows are independent: mix all nq queries per row into one interleaved
    // buffer in parallel, then split it per query.
    let mut joint = vec![0.0f32; n * nq * d];
    par_rows(&mut joint, nq * d, |t, o| {
        let srcs: Vec<&[f32]> = blocks.iter().map(|b| &b[t * d..(t + 1) * d]).chain(std::iter::once(&partial[t * d..(t + 1) * d])).collect();
        for (k, m) in mix_sources(&srcs, queries, nq, normalize_values).into_iter().enumerate() {
            o[k * d..(k + 1) * d].copy_from_slice(&m);
        }
    });
    let mut outs = vec![Vec::with_capacity(n * d); nq];
    for t in 0..n {
        for (k, out) in outs.iter_mut().enumerate() {
            out.extend_from_slice(&joint[(t * nq + k) * d..(t * nq + k + 1) * d]);
        }
    }
    outs
}

/// Clip a head vector to L2 norm `thr` (after an optional per-channel scale),
/// then multiply by `tau`.
fn l2clip(x: &mut [f32], scale: Option<&[f32]>, thr: f32, tau: f32) {
    if let Some(s) = scale {
        for (v, s) in x.iter_mut().zip(s) {
            *v *= s;
        }
    }
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (thr / (n + 1e-6)).min(1.0) * tau;
    for v in x.iter_mut() {
        *v *= f;
    }
}

/// The depth mixture: for each of `nq` queries, a softmax over the sources
/// (blocks, then the partial) of `normed · q / sqrt(D)`, applied to the
/// normalised (or raw) sources.
fn mix(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32], nq: usize, normalize_values: bool) -> Vec<Vec<f32>> {
    let sources: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).chain(std::iter::once(partial)).collect();
    mix_sources(&sources, queries, nq, normalize_values)
}

/// [`mix`] over borrowed sources (blocks, then the partial), no copies.
fn mix_sources(sources: &[&[f32]], queries: &[f32], nq: usize, normalize_values: bool) -> Vec<Vec<f32>> {
    let d = sources[sources.len() - 1].len();
    let normed: Vec<Vec<f32>> = sources.iter().map(|s| rms(s, None, 1e-6)).collect();
    let inv = (d as f32).powf(-0.5);
    (0..nq)
        .map(|qi| {
            let q = &queries[qi * d..(qi + 1) * d];
            let mut w: Vec<f32> = normed.iter().map(|n| dot(n, q) * inv).collect();
            crate::math::softmax_inplace(&mut w);
            let mut out = vec![0.0f32; d];
            for (k, wk) in w.iter().enumerate() {
                let src: &[f32] = if normalize_values { &normed[k] } else { sources[k] };
                for (o, s) in out.iter_mut().zip(src) {
                    *o += wk * s;
                }
            }
            out
        })
        .collect()
}

// ---------------------------------------------------------------------------
// VRAM expert cache
// ---------------------------------------------------------------------------

/// Slots for one encoding's experts (all such layers share a shape).
#[derive(Default)]
struct Pool {
    slot_bytes: usize,
    slots: Vec<u64>,
    owner: Vec<Option<(usize, usize)>>,
    last_use: Vec<u64>,
}

/// Experts resident on the card in their stored encoding, LRU over
/// `(layer, expert)`. A miss reads the expert's four tensors from the
/// checkpoint and copies them into a slot; nothing is re-encoded.
pub struct GpuExperts {
    pools: Vec<Pool>,
    map: std::collections::HashMap<(usize, usize), (usize, usize)>,
    clock: u64,
    hits: u64,
    misses: u64,
    bytes: u64,
    staging: Vec<u8>,
    /// Host-RAM tier: expert blobs kept after they were copied to the card.
    ram: RamTier,
}

/// An LRU of expert blobs in ordinary (pageable) host memory. A VRAM miss that
/// finds its expert here is a copy, not a read from the checkpoint. Sized at
/// load from MemAvailable (see [`RamTier::from_env`]).
#[derive(Default)]
struct RamTier {
    map: std::collections::HashMap<(usize, usize), Vec<u8>>,
    order: std::collections::VecDeque<(usize, usize)>,
    bytes: usize,
    cap: usize,
    hits: u64,
}

impl RamTier {
    /// Off unless `WEAVER_INK_RAM_TIER_MIB` asks for it (`auto`:
    /// `min(4 GiB, MemAvailable - 4 GiB)`).
    ///
    /// Measured 2026-11-24, interleaved, 3 GiB tier: decode 4.07 tok/s against
    /// 4.42 / 5.13 off, and in 3 of 4 runs MemAvailable fell below 2 GiB (the
    /// watchdog killed them). The tier duplicates what the page cache already
    /// holds for the same reads, and its anonymous memory pushes that cache
    /// out: checkpoint reads went *up* (103 -> 115 ms per token). Kept for a
    /// box with RAM to spare.
    fn from_env() -> RamTier {
        let cap = match std::env::var("WEAVER_INK_RAM_TIER_MIB").ok().as_deref() {
            Some("auto") => mem_available().map_or(0, |a| a.saturating_sub(4 << 30).min(4 << 30)),
            Some(v) => v.parse::<usize>().map_or(0, |mib| mib << 20),
            None => 0,
        };
        RamTier { cap, ..Default::default() }
    }

    fn take(&mut self, key: (usize, usize)) -> Option<Vec<u8>> {
        let b = self.map.remove(&key)?;
        self.bytes -= b.len();
        self.order.retain(|k| *k != key);
        self.hits += 1;
        Some(b)
    }

    fn put(&mut self, key: (usize, usize), b: Vec<u8>) {
        if self.cap == 0 || b.len() > self.cap {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.bytes -= old.len();
            self.order.retain(|k| *k != key);
        }
        while self.bytes + b.len() > self.cap {
            let Some(old) = self.order.pop_front() else { break };
            if let Some(ob) = self.map.remove(&old) {
                self.bytes -= ob.len();
            }
        }
        self.bytes += b.len();
        self.order.push_back(key);
        self.map.insert(key, b);
    }
}

/// `MemAvailable` from /proc/meminfo, in bytes.
fn mem_available() -> Option<usize> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = t.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<usize>().ok().map(|kb| kb << 10)
}

/// Byte offsets of `(scale13, packed2, scale2)` in a slot, 256-aligned.
fn slot_layout(ex: &Experts) -> (usize, usize, usize, usize) {
    let al = |v: usize| v.div_ceil(256) * 256;
    let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
    let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
    let o_s13 = al(p13);
    let o_p2 = o_s13 + al(s13);
    let o_s2 = o_p2 + al(p2);
    (o_s13, o_p2, o_s2, o_s2 + al(s2))
}

fn fmt_index(f: ExpertFmt) -> usize {
    match f {
        ExpertFmt::Nvfp4 => 0,
        ExpertFmt::Mxfp8 => 1,
        ExpertFmt::Int3 => 2,
    }
}

/// The int3 expert container: one fixed-size slot per (layer, expert), written
/// by `ink_q3`. Its prefix (`.bin` and `.json`) is `WEAVER_INK_Q3` if set, and
/// otherwise `<checkpoint dir>-q3` / `<checkpoint dir>.q3`, so a model that was
/// quantised beside itself needs no environment at all.
pub struct Q3Store {
    file: std::fs::File,
    slot: usize,
    experts: usize,
}

fn json_field(text: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\":");
    let at = text.find(&pat)? + pat.len();
    text[at..].trim_start().chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

impl Q3Store {
    fn open(prefix: &str) -> io::Result<Q3Store> {
        let meta = std::fs::read_to_string(format!("{prefix}.json"))?;
        let need = |k: &str| {
            json_field(&meta, k).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("int3 container: no {k}")))
        };
        Ok(Q3Store { file: std::fs::File::open(format!("{prefix}.bin"))?, slot: need("slot")?, experts: need("experts")? })
    }

    fn read_at(&self, layer: usize, e: usize, out: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(out, ((layer * self.experts + e) * self.slot) as u64)
    }
}

/// Prefix of the int3 container, if any. Set once: an explicit
/// `WEAVER_INK_Q3`, else the names `ink_q3` containers are built under beside
/// the checkpoint.
static Q3_PREFIX: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// Look for an int3 container beside a checkpoint being loaded.
pub fn q3_autoload(dir: &std::path::Path) {
    Q3_PREFIX.get_or_init(|| {
        // An empty `WEAVER_INK_Q3` turns the int3 tier off, for A/B runs.
        if let Ok(p) = std::env::var("WEAVER_INK_Q3") {
            return (!p.is_empty()).then_some(p);
        }
        let base = dir.to_string_lossy();
        [format!("{base}-q3"), format!("{base}.q3")].into_iter().find(|p| {
            std::path::Path::new(&format!("{p}.bin")).exists() && std::path::Path::new(&format!("{p}.json")).exists()
        })
    });
}

fn q3_prefix() -> Option<&'static str> {
    Q3_PREFIX.get().and_then(|p| p.as_deref())
}

fn q3_store() -> Option<&'static Q3Store> {
    static S: std::sync::OnceLock<Option<Q3Store>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let p = q3_prefix()?.to_string();
        match Q3Store::open(&p) {
            Ok(s) => {
                eprintln!("inkling: int3 experts from {p}.bin");
                Some(s)
            }
            Err(e) => {
                eprintln!("inkling: int3 container {p}: {e}");
                None
            }
        }
    })
    .as_ref()
}

impl GpuExperts {
    /// Size the pools from free VRAM (less a reserve for staging and the
    /// driver), split by each encoding's share of the expert bytes.
    /// `WEAVER_INK_EXPERT_MIB` sets the budget explicitly.
    fn new(cfg: &InkConfig, layers: &[InkLayer], kv_reserve: usize) -> Option<GpuExperts> {
        let mut bytes_by = [0usize; 3];
        let mut slot_by = [0usize; 3];
        let mut count_by = [0usize; 3];
        for l in layers {
            let k = fmt_index(l.experts.fmt);
            let sz = slot_layout(&l.experts).3;
            slot_by[k] = slot_by[k].max(sz);
            bytes_by[k] += sz * cfg.n_experts;
            count_by[k] += cfg.n_experts;
        }
        let budget = match std::env::var("WEAVER_INK_EXPERT_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(mib) => mib << 20,
            None => {
                let (free, _) = crate::gpu::mem_info()?;
                // Beyond the KV: prefill scratch — the unembedding GEMM's
                // output alone is `chunk x vocab` floats — plus staging.
                let scratch = 8 * cfg.vocab * 4 + MOE_ROWS * cfg.top_k * (4 * cfg.inter + cfg.hidden) * 4 + ATTN_ROWS * cfg.heads * cfg.head_dim * 4 * 3;
                // 1.2 GiB of headroom, not 640 MiB: with the smaller reserve the
                // attention scratch could not allocate at prefill (rc -3) and the
                // run fell back to host attention or refused outright — 512
                // tokens of prefill panicked at the default budget and worked at
                // WEAVER_INK_EXPERT_MIB=5200 (measured 2026-11-25).
                (free.max(0) as usize).saturating_sub((1228 << 20) + kv_reserve + scratch)
            }
        };
        let total: usize = bytes_by.iter().sum();
        if total == 0 || budget < 64 << 20 {
            return None;
        }
        let mut pools = Vec::new();
        for k in 0..3 {
            let mut p = Pool { slot_bytes: slot_by[k], ..Default::default() };
            if slot_by[k] > 0 {
                let share = (budget as f64 * bytes_by[k] as f64 / total as f64) as usize;
                let want = (share / slot_by[k]).min(count_by[k]);
                for _ in 0..want {
                    match crate::gpu::alloc(slot_by[k]) {
                        Some(a) => p.slots.push(a),
                        None => break,
                    }
                }
                p.owner = vec![None; p.slots.len()];
                p.last_use = vec![0; p.slots.len()];
            }
            pools.push(p);
        }
        if pools.iter().all(|p| p.slots.is_empty()) {
            return None;
        }
        Some(GpuExperts { pools, map: Default::default(), clock: 0, hits: 0, misses: 0, bytes: 0, staging: Vec::new(), ram: RamTier::from_env() })
    }

    /// Free least-recently-used slots, from the pool with the most, until about
    /// `bytes` are released. Slots of the call in progress are kept.
    fn release(&mut self, bytes: usize) -> usize {
        let mut freed = 0usize;
        while freed < bytes {
            let Some(k) = (0..self.pools.len()).filter(|&k| !self.pools[k].slots.is_empty()).max_by_key(|&k| self.pools[k].slots.len()) else { break };
            let pool = &mut self.pools[k];
            let Some(s) = (0..pool.slots.len()).filter(|&s| pool.last_use[s] < self.clock).min_by_key(|&s| pool.last_use[s]) else { break };
            if let Some(old) = pool.owner[s].take() {
                self.map.remove(&old);
            }
            crate::gpu::free_ptr(pool.slots.swap_remove(s));
            pool.owner.swap_remove(s);
            pool.last_use.swap_remove(s);
            // swap_remove moved the last slot into `s`: repoint its map entry.
            if s < pool.slots.len() {
                if let Some(o) = pool.owner[s] {
                    self.map.insert(o, (k, s));
                }
            }
            freed += pool.slot_bytes;
        }
        freed
    }

    /// Load every expert of `es` that is not resident, reading them from the
    /// checkpoint in parallel (one reader per expert, up to eight at once)
    /// before copying each into its slot. Each miss takes a distinct
    /// least-recently-used slot outside the call in progress; when the pool
    /// runs out, the rest are left to [`fetch`](Self::fetch).
    fn load_many(&mut self, st: &SafeTensors, layer: usize, ex: &Experts, es: &[usize], pf: Option<&Prefetch>) -> io::Result<()> {
        let k = fmt_index(ex.fmt);
        let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
        if total > self.pools[k].slot_bytes {
            return Ok(());
        }
        let mut seen = std::collections::HashSet::new();
        let mut jobs: Vec<(usize, usize)> = Vec::new(); // (expert, slot)
        for &e in es {
            if !seen.insert(e) {
                continue;
            }
            if let Some(&(pk, slot)) = self.map.get(&(layer, e)) {
                self.pools[pk].last_use[slot] = self.clock;
                continue;
            }
            let pool = &mut self.pools[k];
            let Some(slot) = (0..pool.slots.len()).filter(|&s| pool.last_use[s] < self.clock).min_by_key(|&s| pool.last_use[s]) else { break };
            pool.last_use[slot] = self.clock; // reserved for this call
            if let Some(old) = pool.owner[slot].take() {
                self.map.remove(&old);
            }
            jobs.push((e, slot));
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let _ = (o_s13, o_p2, o_s2);
        // A prefetched copy (read ahead while the previous layer computed)
        // replaces the read.
        let read = |e: usize| -> io::Result<Vec<u8>> {
            match pf.and_then(|p| p.take(layer, e)) {
                Some(b) => Ok(b),
                None => read_blob(st, ex, e),
            }
        };
        for batch in jobs.chunks(8) {
            let tr = std::time::Instant::now();
            // RAM-tier hits need no read; the rest are read in parallel.
            let held: Vec<Option<Vec<u8>>> = batch.iter().map(|&(e, _)| self.ram.take((layer, e))).collect();
            let bufs: Vec<io::Result<Vec<u8>>> = std::thread::scope(|s| {
                let hs: Vec<_> = batch.iter().zip(held).map(|(&(e, _), h)| s.spawn(move || match h { Some(b) => Ok(b), None => read(e) })).collect();
                hs.into_iter().map(|h| h.join().expect("expert reader")).collect()
            });
            prof_add(4, tr);
            let tc = std::time::Instant::now();
            // One DMA queue for the batch: the copies are queued back to back
            // and waited on once, instead of a pageable copy and a stream sync
            // per blob.
            let mut queued = Vec::with_capacity(batch.len());
            for (&(e, slot), buf) in batch.iter().zip(bufs) {
                let buf = buf?;
                let addr = self.pools[k].slots[slot];
                if crate::gpu::copy_in_async(addr, &buf) {
                    queued.push((e, slot));
                } else {
                    self.pools[k].last_use[slot] = 0;
                }
                self.ram.put((layer, e), buf);
            }
            if !queued.is_empty() && !crate::gpu::copy_wait() {
                for (_, slot) in queued.drain(..) {
                    self.pools[k].last_use[slot] = 0;
                }
            }
            for (e, slot) in queued {
                let pool = &mut self.pools[k];
                pool.owner[slot] = Some((layer, e));
                self.map.insert((layer, e), (k, slot));
                self.misses += 1;
                self.bytes += total as u64;
            }
            prof_add(5, tc);
        }
        Ok(())
    }

    /// The device address of `(layer, e)`, loading it on a miss. Slots used in
    /// the current call (`last_use == clock`) are never evicted.
    fn fetch(&mut self, st: &SafeTensors, layer: usize, ex: &Experts, e: usize) -> io::Result<Option<u64>> {
        let k = fmt_index(ex.fmt);
        if let Some(&(pk, slot)) = self.map.get(&(layer, e)) {
            self.pools[pk].last_use[slot] = self.clock;
            self.hits += 1;
            return Ok(Some(self.pools[pk].slots[slot]));
        }
        let pool = &mut self.pools[k];
        let Some(slot) = (0..pool.slots.len()).filter(|&s| pool.last_use[s] < self.clock).min_by_key(|&s| pool.last_use[s]) else {
            return Ok(None);
        };
        let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
        if total > pool.slot_bytes {
            return Ok(None);
        }
        let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
        let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
        self.staging.clear();
        self.staging.resize(total, 0);
        if let Some(q) = q3_store() {
            q.read_at(ex.layer, e, &mut self.staging)?;
        } else {
            st.read_raw_at(&ex.w13, (e * p13) as u64, &mut self.staging[..p13])?;
            st.read_raw_at(&format!("{}_scale", ex.w13), (e * s13) as u64, &mut self.staging[o_s13..o_s13 + s13])?;
            st.read_raw_at(&ex.w2, (e * p2) as u64, &mut self.staging[o_p2..o_p2 + p2])?;
            st.read_raw_at(&format!("{}_scale", ex.w2), (e * s2) as u64, &mut self.staging[o_s2..o_s2 + s2])?;
        }
        let addr = pool.slots[slot];
        if !crate::gpu::copy_in(addr, &self.staging) {
            return Ok(None);
        }
        if let Some(old) = pool.owner[slot].take() {
            self.map.remove(&old);
        }
        pool.owner[slot] = Some((layer, e));
        pool.last_use[slot] = self.clock;
        self.map.insert((layer, e), (k, slot));
        self.misses += 1;
        self.bytes += total as u64;
        Ok(Some(addr))
    }

    /// `n` rows' MoE on the card: the assignments sorted by expert, one group
    /// per expert, launched in batches of resident experts. When the pool
    /// cannot hold every expert the chunk needs at once, a batch is flushed
    /// (the launch synchronises) and the call's slots become evictable again.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(&mut self, st: &SafeTensors, c: &InkConfig, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], n: usize) -> io::Result<Option<Vec<f32>>> {
        let (d, k) = (c.hidden, c.top_k);
        // A layer's experts are loaded once for all the rows, then the rows go
        // through in tiles that bound the card's assignment scratch.
        self.clock += 1;
        let mut all: Vec<usize> = picked.to_vec();
        all.sort_unstable();
        all.dedup();
        let t = std::time::Instant::now();
        self.load_many(st, layer, ex, &all, None)?;
        prof_add(3, t);
        if n > MOE_ROWS {
            let mut y = Vec::with_capacity(n * d);
            for r0 in (0..n).step_by(MOE_ROWS) {
                let m = MOE_ROWS.min(n - r0);
                match self.run_rows_tile(st, c, layer, ex, &picked[r0 * k..(r0 + m) * k], &weights[r0 * k..(r0 + m) * k], &x[r0 * d..(r0 + m) * d], m)? {
                    Some(o) => y.extend(o),
                    None => return Ok(None),
                }
            }
            return Ok(Some(y));
        }
        self.run_rows_tile(st, c, layer, ex, picked, weights, x, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rows_tile(&mut self, st: &SafeTensors, c: &InkConfig, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], n: usize) -> io::Result<Option<Vec<f32>>> {
        let (d, k) = (c.hidden, c.top_k);
        let total = n * k;
        // Assignment order: by expert, then by row.
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by_key(|&a| (picked[a], a));
        let mut x_index = vec![0i32; total];
        let mut wts = vec![0f32; total];
        let mut asg = vec![0i32; total];
        for (pos, &a) in order.iter().enumerate() {
            x_index[pos] = (a / k) as i32;
            wts[pos] = weights[a];
            asg[a] = pos as i32;
        }
        if !crate::gpu::ink_rows_begin(x, n, d, c.inter, k, &x_index, &wts, &asg) && (self.release(256 << 20) == 0 || !crate::gpu::ink_rows_begin(x, n, d, c.inter, k, &x_index, &wts, &asg)) {
            return Ok(None);
        }
        let fmt = fmt_index(ex.fmt) as i32;
        let (o_s13, o_p2, o_s2, _) = slot_layout(ex);
        let nv = ex.fmt == ExpertFmt::Nvfp4;
        let mut batch: Vec<crate::gpu::InkGroupDev> = Vec::new();
        let mut a0 = 0usize;
        while a0 < total {
            let e = picked[order[a0]];
            let mut a1 = a0;
            while a1 < total && picked[order[a1]] == e {
                a1 += 1;
            }
            let addr = match self.fetch(st, layer, ex, e)? {
                Some(a) => a,
                None => {
                    // Pool full of this call's experts: run what is staged,
                    // then let the call's slots be reused.
                    if !crate::gpu::ink_rows_groups(fmt, &batch, d, c.inter, c.gate_cap, c.up_cap) {
                        return Ok(None);
                    }
                    batch.clear();
                    self.clock += 1;
                    match self.fetch(st, layer, ex, e)? {
                        Some(a) => a,
                        None => return Ok(None),
                    }
                }
            };
            batch.push(crate::gpu::InkGroupDev {
                p13: addr,
                s13: addr + o_s13 as u64,
                p2: addr + o_p2 as u64,
                s2: addr + o_s2 as u64,
                o13: if nv { ex.outer13[e] } else { 1.0 },
                o2: if nv { ex.outer2[e] } else { 1.0 },
                a0: a0 as i32,
                cnt: (a1 - a0) as i32,
            });
            a0 = a1;
        }
        if !crate::gpu::ink_rows_groups(fmt, &batch, d, c.inter, c.gate_cap, c.up_cap) {
            return Ok(None);
        }
        let mut out = vec![0.0f32; n * d];
        if !crate::gpu::ink_rows_end(n, k, d, &mut out) {
            return Ok(None);
        }
        Ok(Some(out))
    }

    /// One MoE application on the card; `Ok(None)` sends it to the host path.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, st: &SafeTensors, c: &InkConfig, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], pf: Option<&Prefetch>) -> io::Result<Option<Vec<f32>>> {
        self.clock += 1;
        let tl = std::time::Instant::now();
        self.load_many(st, layer, ex, picked, pf)?;
        prof_add(3, tl);
        let (o_s13, o_p2, o_s2, _) = slot_layout(ex);
        let mut tab = Vec::with_capacity(picked.len());
        for (&e, &w) in picked.iter().zip(weights) {
            let Some(a) = self.fetch(st, layer, ex, e)? else { return Ok(None) };
            let nv = ex.fmt == ExpertFmt::Nvfp4;
            tab.push(crate::gpu::InkExpertDev {
                p13: a,
                s13: a + o_s13 as u64,
                p2: a + o_p2 as u64,
                s2: a + o_s2 as u64,
                o13: if nv { ex.outer13[e] } else { 1.0 },
                o2: if nv { ex.outer2[e] } else { 1.0 },
                w,
            });
        }
        let mut out = vec![0.0f32; c.hidden];
        let fmt = fmt_index(ex.fmt) as i32;
        if !crate::gpu::ink_moe(fmt, &tab, c.hidden, c.inter, c.gate_cap, c.up_cap, x, &mut out) {
            return Ok(None);
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// Every projection shape this family uses, many rows at once, on the card
    /// (tensor-core GEMM) against the host. Needs a GPU (under the lock).
    #[test]
    fn device_projections_match_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_projections_match_host: no GPU");
            return;
        }
        let mut seed = 11u64;
        let n = 100;
        for &(rows, cols) in &[(3072usize, 2304usize), (1024, 2304), (384, 2304), (24, 2304), (32, 2304), (128, 2304), (2304, 3072), (64, 4608), (2304, 64), (70000, 256), (201024, 64)] {
            let w: Vec<u16> = (0..rows * cols).map(|_| crate::math::f32_to_bf16(rnd(&mut seed) * 0.05)).collect();
            let lin = Lin { w, rows, cols };
            let xs: Vec<f32> = (0..n * cols).map(|_| rnd(&mut seed)).collect();
            let mut want = vec![0.0f32; n * rows];
            bf16_matmul_host(&lin.w, rows, cols, &xs, n, &mut want);
            assert!(crate::gpu::upload_bf16_raw(&lin.w));
            let got = lin.mm(&xs, n);
            crate::gpu::forget(lin.w.as_ptr() as usize, lin.w.len());
            let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("mm {rows}x{cols}: worst |delta| {worst:.3e} of {scale:.3e}");
            assert!(worst <= 2e-3 * scale, "mm {rows}x{cols} on the card differs by {worst} (scale {scale})");
        }
    }

    /// The grouped expert kernels (scalar and tensor-core) against the host's
    /// packed GEMV, both encodings, on random experts and an uneven routing.
    /// Needs a GPU (under the lock).
    #[test]
    fn device_grouped_experts_match_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_grouped_experts_match_host: no GPU");
            return;
        }
        let (d, inter, ne, n, k) = (256usize, 128usize, 3usize, 37usize, 2usize);
        let mut seed = 5u64;
        let mut byte = |lo: u8, hi: u8| -> u8 { lo + ((rnd(&mut seed) * 0.5 + 0.5) * (hi - lo) as f32) as u8 };
        for fmt in [ExpertFmt::Nvfp4, ExpertFmt::Mxfp8, ExpertFmt::Int3] {
            let ex = Experts { fmt, layer: 0, w13: String::new(), w2: String::new(), outer13: vec![0.7; ne], outer2: vec![1.3; ne], rows13: 2 * inter, cols13: d, rows2: d, cols2: inter };
            let (o_s13, o_p2, o_s2, total) = slot_layout(&ex);
            let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
            let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
            let mut blobs = Vec::new();
            for _ in 0..ne {
                let mut b = vec![0u8; total];
                let val = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0, 255),
                        ExpertFmt::Mxfp8 => byte(0, 0x5f) | (byte(0, 1) << 7),
                        ExpertFmt::Int3 => byte(0, 255),
                    }
                };
                let sc = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0x28, 0x40),
                        ExpertFmt::Mxfp8 => byte(118, 128),
                        ExpertFmt::Int3 => byte(0, 1),
                    }
                };
                for x in &mut b[..p13] { *x = val(&mut byte); }
                for x in &mut b[o_s13..o_s13 + s13] { *x = sc(&mut byte); }
                for x in &mut b[o_p2..o_p2 + p2] { *x = val(&mut byte); }
                for x in &mut b[o_s2..o_s2 + s2] { *x = sc(&mut byte); }
                if fmt == ExpertFmt::Int3 {
                    // f16 scales in 0.02..0.08, the range `ink_q3` produces.
                    let mut fs = 0x9e37u64 ^ (blobs.len() as u64);
                    for r in [o_s13..o_s13 + s13, o_s2..o_s2 + s2] {
                        for ch in b[r].chunks_mut(2) {
                            let v = 0.05 + 0.03 * rnd(&mut fs);
                            ch.copy_from_slice(&crate::math::f32_to_f16(v).to_le_bytes());
                        }
                    }
                }
                blobs.push(b);
            }
            let mut seed2 = 99u64 + fmt_index(fmt) as u64;
            let xs: Vec<f32> = (0..n * d).map(|_| rnd(&mut seed2)).collect();
            // Routing: row t picks experts (t % ne, (t + 1 + t / 5) % ne) — uneven groups.
            let mut picked = Vec::new();
            let mut weights = Vec::new();
            for t in 0..n {
                let (a, b) = (t % ne, (t + 1 + t / 5) % ne);
                let b = if b == a { (a + 1) % ne } else { b };
                picked.extend([a, b]);
                weights.extend([0.6 + 0.1 * (t % 3) as f32, 0.4]);
            }
            // Host.
            let mut want = vec![0.0f32; n * d];
            for t in 0..n {
                for j in 0..k {
                    let (e, w) = (picked[t * k + j], weights[t * k + j]);
                    let bl = &blobs[e];
                    let mut gu = vec![0.0f32; 2 * inter];
                    let o13 = if fmt == ExpertFmt::Nvfp4 { ex.outer13[e] } else { 1.0 };
                    packed_gemv(fmt, &bl[..p13], &bl[o_s13..o_s13 + s13], 2 * inter, d, o13, &xs[t * d..(t + 1) * d], &mut gu);
                    let act: Vec<f32> = (0..inter).map(|q| { let (g, u) = (gu[2 * q], gu[2 * q + 1]); 4.0 * (g / 4.0).tanh() * crate::math::sigmoid(g) * (25.0 * (u / 25.0).tanh()) * w }).collect();
                    let mut y = vec![0.0f32; d];
                    let o2 = if fmt == ExpertFmt::Nvfp4 { ex.outer2[e] } else { 1.0 };
                    packed_gemv(fmt, &bl[o_p2..o_p2 + p2], &bl[o_s2..o_s2 + s2], d, inter, o2, &act, &mut y);
                    for (o, v) in want[t * d..(t + 1) * d].iter_mut().zip(&y) { *o += v; }
                }
            }
            // Card: the same staging run_rows does.
            let slots: Vec<u64> = blobs.iter().map(|b| { let a = crate::gpu::alloc(total).unwrap(); assert!(crate::gpu::copy_in(a, b)); a }).collect();
            let total_a = n * k;
            let mut order: Vec<usize> = (0..total_a).collect();
            order.sort_by_key(|&a| (picked[a], a));
            let (mut xi, mut wt, mut asg) = (vec![0i32; total_a], vec![0f32; total_a], vec![0i32; total_a]);
            for (pos, &a) in order.iter().enumerate() { xi[pos] = (a / k) as i32; wt[pos] = weights[a]; asg[a] = pos as i32; }
            let mut groups = Vec::new();
            let mut a0 = 0;
            while a0 < total_a {
                let e = picked[order[a0]];
                let mut a1 = a0;
                while a1 < total_a && picked[order[a1]] == e { a1 += 1; }
                let s = slots[e];
                let nv = fmt == ExpertFmt::Nvfp4;
                groups.push(crate::gpu::InkGroupDev { p13: s, s13: s + o_s13 as u64, p2: s + o_p2 as u64, s2: s + o_s2 as u64, o13: if nv { ex.outer13[e] } else { 1.0 }, o2: if nv { ex.outer2[e] } else { 1.0 }, a0: a0 as i32, cnt: (a1 - a0) as i32 });
                a0 = a1;
            }
            for tc in [false, true] {
                crate::gpu::ink_set_tc(tc);
                assert!(crate::gpu::ink_rows_begin(&xs, n, d, inter, k, &xi, &wt, &asg));
                assert!(crate::gpu::ink_rows_groups(fmt_index(fmt) as i32, &groups, d, inter, 4.0, 25.0));
                let mut got = vec![0.0f32; n * d];
                assert!(crate::gpu::ink_rows_end(n, k, d, &mut got));
                let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
                eprintln!("grouped experts {fmt:?} tc={tc}: worst |delta| {worst:.3e} of {scale:.3e}");
                let tol = if tc { 4e-3 } else { 1e-5 };
                assert!(worst <= tol * scale, "{fmt:?} tc={tc}: {worst} vs scale {scale}");
            }
            crate::gpu::ink_set_tc(true);
            for a in slots { crate::gpu::free_ptr(a); }
        }
    }

    /// The decode expert kernel (one token: gate/up, capped SwiGLU, down, sum,
    /// in one call) against the host's packed GEMV, both encodings. Needs a GPU.
    #[test]
    fn device_decode_experts_match_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_decode_experts_match_host: no GPU");
            return;
        }
        let (d, inter, ne) = (256usize, 128usize, 3usize);
        let mut seed = 17u64;
        let mut byte = |lo: u8, hi: u8| -> u8 { lo + ((rnd(&mut seed) * 0.5 + 0.5) * (hi - lo) as f32) as u8 };
        for fmt in [ExpertFmt::Nvfp4, ExpertFmt::Mxfp8, ExpertFmt::Int3] {
            let ex = Experts { fmt, layer: 0, w13: String::new(), w2: String::new(), outer13: vec![0.7; ne], outer2: vec![1.3; ne], rows13: 2 * inter, cols13: d, rows2: d, cols2: inter };
            let (o_s13, o_p2, o_s2, total) = slot_layout(&ex);
            let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
            let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
            let mut blobs = Vec::new();
            for _ in 0..ne {
                let mut b = vec![0u8; total];
                let val = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0, 255),
                        ExpertFmt::Mxfp8 => byte(0, 0x5f) | (byte(0, 1) << 7),
                        ExpertFmt::Int3 => byte(0, 255),
                    }
                };
                let sc = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0x28, 0x40),
                        ExpertFmt::Mxfp8 => byte(118, 128),
                        ExpertFmt::Int3 => byte(0, 1),
                    }
                };
                for x in &mut b[..p13] { *x = val(&mut byte); }
                for x in &mut b[o_s13..o_s13 + s13] { *x = sc(&mut byte); }
                for x in &mut b[o_p2..o_p2 + p2] { *x = val(&mut byte); }
                for x in &mut b[o_s2..o_s2 + s2] { *x = sc(&mut byte); }
                if fmt == ExpertFmt::Int3 {
                    // f16 scales in 0.02..0.08, the range `ink_q3` produces.
                    let mut fs = 0x9e37u64 ^ (blobs.len() as u64);
                    for r in [o_s13..o_s13 + s13, o_s2..o_s2 + s2] {
                        for ch in b[r].chunks_mut(2) {
                            let v = 0.05 + 0.03 * rnd(&mut fs);
                            ch.copy_from_slice(&crate::math::f32_to_f16(v).to_le_bytes());
                        }
                    }
                }
                blobs.push(b);
            }
            let mut seed2 = 71u64 + fmt_index(fmt) as u64;
            let xs: Vec<f32> = (0..d).map(|_| rnd(&mut seed2)).collect();
            let wts: Vec<f32> = (0..ne).map(|e| 0.5 + 0.2 * e as f32).collect();
            let mut want = vec![0.0f32; d];
            for (e, bl) in blobs.iter().enumerate() {
                let (o13, o2) = if fmt == ExpertFmt::Nvfp4 { (ex.outer13[e], ex.outer2[e]) } else { (1.0, 1.0) };
                let mut gu = vec![0.0f32; 2 * inter];
                packed_gemv(fmt, &bl[..p13], &bl[o_s13..o_s13 + s13], 2 * inter, d, o13, &xs, &mut gu);
                let act: Vec<f32> = (0..inter)
                    .map(|q| {
                        let (g, u) = (gu[2 * q], gu[2 * q + 1]);
                        4.0 * (g / 4.0).tanh() * crate::math::sigmoid(g) * (25.0 * (u / 25.0).tanh()) * wts[e]
                    })
                    .collect();
                let mut y = vec![0.0f32; d];
                packed_gemv(fmt, &bl[o_p2..o_p2 + p2], &bl[o_s2..o_s2 + s2], d, inter, o2, &act, &mut y);
                for (o, v) in want.iter_mut().zip(&y) { *o += v; }
            }
            let slots: Vec<u64> = blobs.iter().map(|b| { let a = crate::gpu::alloc(total).unwrap(); assert!(crate::gpu::copy_in(a, b)); a }).collect();
            let tab: Vec<crate::gpu::InkExpertDev> = (0..ne)
                .map(|e| {
                    let s = slots[e];
                    let (o13, o2) = if fmt == ExpertFmt::Nvfp4 { (ex.outer13[e], ex.outer2[e]) } else { (1.0, 1.0) };
                    crate::gpu::InkExpertDev { p13: s, s13: s + o_s13 as u64, p2: s + o_p2 as u64, s2: s + o_s2 as u64, o13, o2, w: wts[e] }
                })
                .collect();
            let mut got = vec![0.0f32; d];
            assert!(
                crate::gpu::ink_moe(fmt_index(fmt) as i32, &tab, d, inter, 4.0, 25.0, &xs, &mut got),
                "ink_moe refused {fmt:?}: {}",
                crate::gpu::last_error()
            );
            let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("decode experts {fmt:?}: worst |delta| {worst:.3e} of {scale:.3e}");
            assert!(worst <= 1e-5 * scale, "{fmt:?}: {worst} vs scale {scale}");
            for a in slots { crate::gpu::free_ptr(a); }
        }
    }

    /// The key-split decode path against the host, at a span long enough to
    /// split (5000 keys = 3 blocks per KV head).
    #[test]
    fn device_attention_split_matches_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_attention_split_matches_host: no GPU");
            return;
        }
        let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        let kv = kvh * hd;
        let mut seed = 11u64;
        let total = 5000usize;
        for &window in &[None, Some(1024usize)] {
            let cap = total;
            let mut app = AppState {
                cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true,
                k: Vec::new(), v: Vec::new(), k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let mut dev = AppState {
                cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true,
                k: Vec::new(), v: Vec::new(), k_hist: vec![0.0; 3 * kv], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            assert!(dev.device(kv));
            let k: Vec<f32> = (0..total * kv).map(|_| rnd(&mut seed) * 3.0).collect();
            let v: Vec<f32> = (0..total * kv).map(|_| rnd(&mut seed)).collect();
            for t in 0..total {
                app.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
            }
            assert!(dev.push_device(&k, &v, kv, total));
            let q: Vec<f32> = (0..h * hd).map(|_| rnd(&mut seed)).collect();
            let r: Vec<f32> = (0..h * dr).map(|_| rnd(&mut seed)).collect();
            let sink: Vec<f32> = (0..h).map(|_| rnd(&mut seed) * 4.0).collect();
            let table: Vec<f32> = (0..dr * ext).map(|_| rnd(&mut seed)).collect();
            let mut dev_table = Vec::with_capacity(dr * ext);
            for d in 0..ext {
                for kk in 0..dr {
                    dev_table.push(table[kk * ext + d]);
                }
            }
            let tdev = crate::gpu::alloc(table.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(tdev, &dev_table.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
            let want = attend_host(window, &table, ext, dr, &app, &q, &r, &sink, total - 1, 1, (h, kvh, hd));
            let geom = [h, kvh, hd, dr, ext, window.unwrap_or(0), cap, total - 1, 0];
            let mut got = vec![0.0f32; h * hd];
            // Both the unsplit kernel and the split one, against the host and
            // against each other: a split bug moves the second number.
            std::env::set_var("WEAVER_INK_ATTN_KSPLIT", "1");
            let mut one = vec![0.0f32; h * hd];
            assert!(crate::gpu::ink_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, 1, geom, (hd as f32).powf(-0.5), &mut one));
            std::env::remove_var("WEAVER_INK_ATTN_KSPLIT");
            assert!(crate::gpu::ink_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, 1, geom, (hd as f32).powf(-0.5), &mut got));
            let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let (wh, wu) = (worst(&got, &want), worst(&one, &want));
            eprintln!(
                "split attention window={window:?} span {total}: split vs host {wh:.3e}, unsplit vs host {wu:.3e}, split vs unsplit {:.3e}",
                worst(&got, &one)
            );
            assert!(worst(&got, &one) < 1e-5, "key-split attention ({window:?}) differs from the unsplit kernel by {}", worst(&got, &one));
            assert!(wh < 1e-3, "key-split attention ({window:?}) differs from host by {wh}");
            crate::gpu::free_ptr(tdev);
        }
    }

    /// The card's attention against the host's on identical f16-exact K/V:
    /// windowed and full, with the ring wrapped. Needs a GPU (under the lock).
    #[test]
    fn device_attention_matches_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_attention_matches_host: no GPU");
            return;
        }
        let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 24usize);
        let kv = kvh * hd;
        let mut seed = 7u64;
        // Both kernels; uneven row counts so a block's last query tile is partial.
        for &(tiled, window, cap, total, n) in &[(false, Some(16usize), 24usize, 40usize, 5usize), (false, None, 64, 50, 7), (true, Some(16), 24 + 19, 60, 19), (true, None, 200, 150, 37), (true, Some(40), 40 + 33, 120, 33)] {
            crate::gpu::ink_set_attn_tiled(tiled);
            let mut app = AppState {
                cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true,
                k: Vec::new(), v: Vec::new(), k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let mut dev = AppState {
                cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true,
                k: Vec::new(), v: Vec::new(), k_hist: vec![0.0; 3 * kv], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            assert!(dev.device(kv));
            let table: Vec<f32> = (0..dr * ext).map(|_| rnd(&mut seed)).collect();
            let mut dev_table = Vec::with_capacity(dr * ext);
            for d in 0..ext {
                for k in 0..dr {
                    dev_table.push(table[k * ext + d]);
                }
            }
            let tdev = crate::gpu::alloc(table.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(tdev, &dev_table.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
            let mut worst = 0.0f32;
            let mut p0 = 0;
            while p0 < total {
                let n = n.min(total - p0);
                let k: Vec<f32> = (0..n * kv).map(|_| rnd(&mut seed) * 3.0).collect();
                let v: Vec<f32> = (0..n * kv).map(|_| rnd(&mut seed)).collect();
                let q: Vec<f32> = (0..n * h * hd).map(|_| rnd(&mut seed)).collect();
                let r: Vec<f32> = (0..n * h * dr).map(|_| rnd(&mut seed)).collect();
                let sink: Vec<f32> = (0..n * h).map(|_| rnd(&mut seed) * 4.0).collect();
                for t in 0..n {
                    app.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
                }
                let want = attend_host(window, &table, ext, dr, &app, &q, &r, &sink, p0, n, (h, kvh, hd));
                assert!(dev.push_device(&k, &v, kv, n));
                let held = dev.pushed.min(dev.cap);
                let geom = [h, kvh, hd, dr, ext, window.unwrap_or(0), cap, p0, dev.pushed - held];
                let mut got = vec![0.0f32; n * h * hd];
                assert!(crate::gpu::ink_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, n, geom, (hd as f32).powf(-0.5), &mut got));
                for (g, w) in got.iter().zip(&want) {
                    worst = worst.max((g - w).abs());
                }
                p0 += n;
            }
            crate::gpu::free_ptr(tdev);
            crate::gpu::ink_set_attn_tiled(true);
            eprintln!("device attention tiled={tiled} {:?}: worst |delta| {worst:.3e}", window);
            assert!(worst < 1e-4, "device attention ({window:?}) differs from host by {worst}");
        }
    }
}

/// One expert's four tensors, read from the checkpoint into a slot-shaped blob.
fn read_blob(st: &SafeTensors, ex: &Experts, e: usize) -> io::Result<Vec<u8>> {
    let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
    if let Some(q) = q3_store() {
        let mut b = vec![0u8; total];
        q.read_at(ex.layer, e, &mut b)?;
        return Ok(b);
    }
    let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
    let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
    let mut b = vec![0u8; total];
    st.read_raw_at(&ex.w13, (e * p13) as u64, &mut b[..p13])?;
    st.read_raw_at(&format!("{}_scale", ex.w13), (e * s13) as u64, &mut b[o_s13..o_s13 + s13])?;
    st.read_raw_at(&ex.w2, (e * p2) as u64, &mut b[o_p2..o_p2 + p2])?;
    st.read_raw_at(&format!("{}_scale", ex.w2), (e * s2) as u64, &mut b[o_s2..o_s2 + s2])?;
    Ok(b)
}

/// Decode read-ahead: reader threads fetch predicted experts from the
/// checkpoint into a small bounded set of blobs, which a later miss takes
/// instead of reading. Only the disk / page-cache read is hidden; the copy to
/// the card still happens at the miss.
pub struct Prefetch {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<(usize, usize)>>>,
    shared: Arc<PfShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct PfShared {
    /// Signalled when a read lands.
    landed: std::sync::Condvar,
    ready: std::sync::Mutex<(std::collections::HashMap<(usize, usize), Vec<u8>>, std::collections::VecDeque<(usize, usize)>)>,
    pending: std::sync::Mutex<std::collections::HashSet<(usize, usize)>>,
    issued: std::sync::atomic::AtomicU64,
    used: std::sync::atomic::AtomicU64,
    dropped: std::sync::atomic::AtomicU64,
}

/// Blobs held at most (about 5-8 MB each).
const PREFETCH_CAP: usize = 48;

impl Prefetch {
    fn new(st: Arc<SafeTensors>, specs: Vec<Experts>) -> Prefetch {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let rx = Arc::new(std::sync::Mutex::new(rx));
        let shared = Arc::new(PfShared::default());
        let specs = Arc::new(specs);
        let workers = (0..4)
            .map(|_| {
                let (rx, shared, st, specs) = (rx.clone(), shared.clone(), st.clone(), specs.clone());
                std::thread::spawn(move || loop {
                    let job = { rx.lock().expect("prefetch queue").recv() };
                    let Ok((layer, e)) = job else { return };
                    let blob = read_blob(&st, &specs[layer], e);
                    if let Ok(b) = blob {
                        let mut r = shared.ready.lock().expect("prefetch");
                        if r.0.len() >= PREFETCH_CAP {
                            if let Some(old) = r.1.pop_front() {
                                if r.0.remove(&old).is_some() {
                                    shared.dropped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        r.0.insert((layer, e), b);
                        r.1.push_back((layer, e));
                    }
                    // Pending ends after the blob is in `ready`, so a waiter
                    // never sees neither.
                    shared.pending.lock().expect("prefetch").remove(&(layer, e));
                    shared.landed.notify_all();
                })
            })
            .collect();
        Prefetch { tx: std::sync::Mutex::new(Some(tx)), shared, workers }
    }

    fn request(&self, layer: usize, e: usize) {
        if self.shared.ready.lock().expect("prefetch").0.contains_key(&(layer, e)) {
            return;
        }
        if !self.shared.pending.lock().expect("prefetch").insert((layer, e)) {
            return;
        }
        if let Some(tx) = self.tx.lock().expect("prefetch").as_ref() {
            if tx.send((layer, e)).is_ok() {
                self.shared.issued.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    fn take(&self, layer: usize, e: usize) -> Option<Vec<u8>> {
        // A read still in flight is nearer done than a fresh one: wait for it
        // (bounded) rather than read the same bytes twice.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
        loop {
            let pending = self.shared.pending.lock().expect("prefetch");
            if !pending.contains(&(layer, e)) {
                break;
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                break;
            }
            let _ = self.shared.landed.wait_timeout(pending, left).expect("prefetch");
        }
        let mut r = self.shared.ready.lock().expect("prefetch");
        let b = r.0.remove(&(layer, e))?;
        r.1.retain(|k| *k != (layer, e));
        self.shared.used.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(b)
    }

    fn stats(&self) -> (u64, u64, u64) {
        let g = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
        (g(&self.shared.issued), g(&self.shared.used), g(&self.shared.dropped))
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx.lock().expect("prefetch").take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
