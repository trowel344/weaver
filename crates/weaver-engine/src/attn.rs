//! Attention: GQA (most families) and MLA (DeepSeek).
//!
//! The KV cache is flat f32 per layer. Layouts differ by kind — GQA stores
//! `[pos][kv_head][head_dim]`, MLA stores expanded `[pos][head][qk_nope]`,
//! `[pos][head][v_head]` plus the shared `[pos][qk_rope]` key — and each
//! implementation indexes its own. That is deliberate: one cache type, two
//! indexings, no trait dispatch in the inner loop.

use crate::cfg::ArchConfig;
use crate::math::{self, W};

pub struct Gqa {
    /// `[q_dim x hidden]` row-major, the HF `nn.Linear` layout.
    pub q: W,
    pub q_b: Option<Vec<f32>>,
    pub k: W,
    pub k_b: Option<Vec<f32>>,
    pub v: W,
    pub v_b: Option<Vec<f32>>,
    pub o: W,
    /// Optional QK-norm (Qwen3, OLMoE). Either per-head (`head_dim`) or over the
    /// whole projection — the size tells us which, so no config flag is needed.
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

pub struct Mla {
    /// `[q_lora x hidden]`
    pub q_a: W,
    pub q_a_norm: Vec<f32>,
    /// `[n_heads*(qk_nope+qk_rope) x q_lora]`
    pub q_b: W,
    /// `[kv_lora+qk_rope x hidden]`
    pub kv_a: W,
    pub kv_a_norm: Vec<f32>,
    /// `[n_heads*(qk_nope+v_head) x kv_lora]`
    pub kv_b: W,
    pub o: W,
}

/// GatedDeltaNet: the linear-attention mixer of Qwen3.5 / Qwen3-Next.
///
/// No KV cache and no mask. Each layer folds every token into a recurrent state
/// of `[n_v_heads][k_dim][v_dim]` f32, so a 262k-token context costs the same per
/// token as a one-token one. This is the plain recurrent form of the delta rule,
/// not the chunked matmul form: at batch 1 the chunk form saves nothing and its
/// triangular solve would be one more thing to get wrong.
///
/// The state is the cache. It is allocated on first use and lives in `LayerCache`
/// next to the KV arrays of the full-attention layers, so `reset()` clears both.
pub struct Gdn {
    /// `[2*key_dim + value_dim x hidden]`
    pub in_qkv: W,
    /// `[value_dim x hidden]`
    pub in_z: W,
    /// `[n_v_heads x hidden]` each
    pub in_b: W,
    pub in_a: W,
    /// Depthwise taps, `[conv_dim][taps]` (HF stores `[conv_dim, 1, taps]`).
    pub conv: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    /// Gated RMSNorm weight over one value head.
    pub norm: Vec<f32>,
    /// `[hidden x value_dim]`
    pub out_proj: W,
}

pub enum Attn {
    Gqa(Gqa),
    Mla(Mla),
    Gdn(Gdn),
}

#[derive(Clone, Debug, Default)]
pub struct LayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// MLA rope key, shared across heads.
    pub pe: Vec<f32>,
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

/// Length at which a decode row goes to the card instead of the host scan.
///
/// Below it the scan is a few hundred microseconds and a launch plus two copies
/// costs more than it saves; the host path is also the reference the device path
/// is checked against. A2's decode (64-token prompt, 128 steps) stays under this
/// and is therefore untouched by the device path.
pub const ATTN_GPU_MIN: usize = 512;

#[derive(Clone, Debug, Default)]
pub struct KvCache {
    pub layers: Vec<LayerCache>,
    pub max_seq: usize,
}

pub(crate) fn next_epoch() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::Relaxed)
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize) -> Self {
        Self {
            layers: (0..n_layers)
                .map(|_| LayerCache {
                    epoch: next_epoch(),
                    ..Default::default()
                })
                .collect(),
            max_seq,
        }
    }

    pub fn len(&self) -> usize {
        self.layers.first().map(|l| l.len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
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

fn apply_head_norm(x: &mut [f32], w: &[f32], n_heads: usize, hd: usize, eps: f32) {
    if w.len() == hd {
        for h in 0..n_heads {
            math::rmsnorm_head(&mut x[h * hd..(h + 1) * hd], w, eps);
        }
    } else {
        // Sized to the full projection: OLMoE's q_norm is [n_heads*head_dim].
        math::rmsnorm(x, w, eps);
    }
}

impl Attn {
    pub fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        match self {
            Attn::Gqa(g) => g.forward(cfg, cache, x, n),
            Attn::Mla(m) => m.forward(cfg, cache, x, n),
            Attn::Gdn(d) => d.forward(cfg, cache, x, n),
        }
    }

    pub fn n_params(&self) -> u64 {
        let sum = |v: &W| v.len() as u64;
        let vsum = |v: &Vec<f32>| v.len() as u64;
        let opt = |v: &Option<Vec<f32>>| v.as_ref().map_or(0, |v| v.len() as u64);
        match self {
            Attn::Gqa(g) => {
                sum(&g.q) + opt(&g.q_b) + sum(&g.k) + opt(&g.k_b) + sum(&g.v) + opt(&g.v_b)
                    + sum(&g.o) + opt(&g.q_norm) + opt(&g.k_norm)
            }
            Attn::Mla(m) => {
                sum(&m.q_a) + vsum(&m.q_a_norm) + sum(&m.q_b)
                    + sum(&m.kv_a) + vsum(&m.kv_a_norm) + sum(&m.kv_b) + sum(&m.o)
            }
            Attn::Gdn(d) => {
                sum(&d.in_qkv) + sum(&d.in_z) + sum(&d.in_b) + sum(&d.in_a)
                    + vsum(&d.conv) + vsum(&d.dt_bias) + vsum(&d.a_log) + vsum(&d.norm)
                    + sum(&d.out_proj)
            }
        }
    }
}

/// One query row of the GQA scan: for every KV head, score this row's group of
/// queries against the `len` cached keys, softmax, and accumulate the values.
///
/// `scores` is stride-`len` scratch owned by the caller, so a thread can reuse one
/// buffer across all of its rows and two threads never touch the same memory. The
/// summation order is fixed by this function, which is what keeps a threaded scan
/// bit-identical to a sequential one.
#[allow(clippy::too_many_arguments)]
fn scan_row(
    q_row: &[f32],
    out_row: &mut [f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    inv: f32,
    scores: &mut [f32],
    acc: &mut [f32],
) {
    for kvh in 0..nkv {
        let h0 = kvh * group;
        for t in 0..len {
            let off = (t * nkv + kvh) * hd;
            let kt = &k[off..off + hd];
            for i in 0..group {
                let h = h0 + i;
                let qh = &q_row[h * stride..h * stride + hd];
                scores[i * len + t] = math::dot(qh, kt) * inv;
            }
        }
        for i in 0..group {
            math::softmax_inplace(&mut scores[i * len..i * len + len]);
        }
        acc[..group * hd].fill(0.0);
        for t in 0..len {
            let off = (t * nkv + kvh) * hd;
            let vt = &v[off..off + hd];
            for i in 0..group {
                let w = scores[i * len + t];
                let a = &mut acc[i * hd..(i + 1) * hd];
                for d in 0..hd {
                    a[d] += w * vt[d];
                }
            }
        }
        for i in 0..group {
            let h = h0 + i;
            let dst = &mut out_row[h * hd..(h + 1) * hd];
            dst.copy_from_slice(&acc[i * hd..(i + 1) * hd]);
            if gated {
                let gt = &q_row[h * stride + hd..h * stride + 2 * hd];
                for d in 0..hd {
                    dst[d] *= math::sigmoid(gt[d]);
                }
            }
        }
    }
}

impl Gqa {
    fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        let hidden = cfg.hidden;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let qd = nh * hd;
        let kd = nkv * hd;

        // Qwen3.5's full-attention layers write `[q (head_dim), gate (head_dim)]`
        // per head in one projection, so the row is twice as wide and the halves
        // are interleaved by head rather than split down the middle.
        let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
        let qw = nh * stride;
        let rd = cfg.rotary_dim.min(hd);

        let mut q = vec![0.0f32; n * qw];
        let mut k = vec![0.0f32; n * kd];
        let mut v = vec![0.0f32; n * kd];
        for r in 0..n {
            let xr = &x[r * hidden..(r + 1) * hidden];
            math::matvec_w(&self.q, qw, hidden, xr, self.q_b.as_deref(), &mut q[r * qw..(r + 1) * qw]);
            math::matvec_w(&self.k, kd, hidden, xr, self.k_b.as_deref(), &mut k[r * kd..(r + 1) * kd]);
            math::matvec_w(&self.v, kd, hidden, xr, self.v_b.as_deref(), &mut v[r * kd..(r + 1) * kd]);
        }

        let base = cache.len;
        for r in 0..n {
            let pos = base + r;
            let qr = &mut q[r * qw..(r + 1) * qw];
            if let Some(w) = &self.q_norm {
                if w.len() == hd {
                    for h in 0..nh {
                        math::rmsnorm_head(&mut qr[h * stride..h * stride + hd], w, cfg.rms_eps);
                    }
                } else {
                    // OLMoE sizes q_norm to the whole projection, not per head.
                    math::rmsnorm(&mut qr[..qd], w, cfg.rms_eps);
                }
            }
            for h in 0..nh {
                math::rope_inplace_yarn(
                    &mut qr[h * stride..h * stride + hd], 1, hd, rd, pos,
                    cfg.rope_theta, cfg.rope_scaling.as_ref(),
                );
            }

            let kr = &mut k[r * kd..(r + 1) * kd];
            if let Some(w) = &self.k_norm {
                apply_head_norm(kr, w, nkv, hd, cfg.rms_eps);
            }
            math::rope_inplace_yarn(
                kr, nkv, hd, rd, pos, cfg.rope_theta, cfg.rope_scaling.as_ref(),
            );

            cache.k.extend_from_slice(kr);
            cache.v.extend_from_slice(&v[r * kd..(r + 1) * kd]);
        }
        cache.len = base + n;

        let inv = cfg.rope_attn_factor() / (hd as f32).sqrt();
        let group = nh / nkv;
        let gated = cfg.attn_output_gate;
        let mut out = vec![0.0f32; n * qd];
        // Scores for one KV head's whole query group, `[group][pos+1]`.
        //
        // The loop is over KV heads, not query heads, so each position's K and V
        // are loaded once per group instead of once per query head. On this model
        // that is 16 query heads over 2 KV heads: the per-head version read the
        // same 512-float key 8 times, which at a 2048-token context is 640 MiB of
        // redundant cache traffic per token (10 full-attention layers) — a real
        // share of the 62 ms attention stage, though the dots are the majority.
        // Reordering touches no arithmetic: every head still dots the same key in
        // the same order and accumulates over `t` in the same order, so results
        // are bit-identical to the per-head version.
        //
        // Rows are independent — row `r` reads `t <= base + r` and writes only its
        // own `out` slice — so the scan splits across threads by row, the way
        // `math::matvec` does. Cost is linear in the row's position, so the rows
        // go out as contiguous ranges balanced on total positions rather than as
        // equal counts: equal counts leave the first thread idle and the last one
        // with twice the work. `scan_row` is the only copy of the arithmetic, so
        // both paths run the same code and stay bit-identical.
        // One row at long context is the case the host scan cannot do: O(context)
        // on one thread is ~290 ms/token at 16k. Past `ATTN_GPU_MIN` the row goes
        // to the card, where the KV already lives and the work is bandwidth-bound;
        // `gpu::attn_decode` appends to its per-layer mirror and returns false if
        // anything does not line up, so this falls back to the scan rather than
        // failing.
        let on_device = n == 1
            && cache.len >= ATTN_GPU_MIN
            && crate::gpu::attn_decode(
                self as *const Gqa as usize,
                cache.epoch,
                &q[..qw],
                &cache.k,
                &cache.v,
                cache.len,
                nkv,
                group,
                hd,
                stride,
                gated,
                inv,
                &mut out,
            );
        let max_len = cache.len;
        let pairs: u64 = (0..n as u64).map(|r| base as u64 + r + 1).sum();
        let threads = crate::par::threads().min(n);
        let ranges = if threads > 1 && pairs >= crate::par::SCAN_MIN {
            crate::par::split_by_cost(n, threads, |r| base as u64 + r as u64 + 1)
        } else {
            vec![(0, n)]
        };
        if !on_device {
            let mut rows: Vec<&mut [f32]> = out.chunks_mut(qd).collect();
            let (k, v, qs): (&[f32], &[f32], &[f32]) = (&cache.k, &cache.v, &q);
            if ranges.len() <= 1 {
                let mut scores = vec![0.0f32; group * max_len];
                let mut acc = vec![0.0f32; group * hd];
                for (r, row) in rows.iter_mut().enumerate() {
                    scan_row(
                        &qs[r * qw..(r + 1) * qw], row, k, v, base + r + 1, nkv, group, hd,
                        stride, gated, inv, &mut scores, &mut acc,
                    );
                }
            } else {
                std::thread::scope(|s| {
                    let mut tail: &mut [&mut [f32]] = &mut rows[..];
                    for (start, end) in ranges {
                        let (mine, rest) = tail.split_at_mut(end - start);
                        tail = rest;
                        s.spawn(move || {
                            let mut scores = vec![0.0f32; group * max_len];
                            let mut acc = vec![0.0f32; group * hd];
                            for (i, row) in mine.iter_mut().enumerate() {
                                let r = start + i;
                                scan_row(
                                    &qs[r * qw..(r + 1) * qw], row, k, v, base + r + 1, nkv,
                                    group, hd, stride, gated, inv, &mut scores, &mut acc,
                                );
                            }
                        });
                    }
                });
            }
        }

        let mut res = vec![0.0f32; n * hidden];
        for r in 0..n {
            math::matvec_w(&self.o, hidden, qd, &out[r * qd..(r + 1) * qd], None, &mut res[r * hidden..(r + 1) * hidden]);
        }
        res
    }
}

impl Mla {
    fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        let hidden = cfg.hidden;
        let nh = cfg.n_heads;
        let ql = cfg.q_lora;
        let kvl = cfg.kv_lora;
        let nope = cfg.qk_nope;
        let rope = cfg.qk_rope;
        let vd = cfg.v_head;
        let qd = nh * (nope + rope);
        let kvd = nh * (nope + vd);
        let vdim = nh * vd;

        let base = cache.len;
        let mut ao = vec![0.0f32; n * vdim];
        let mut scores = vec![0.0f32; base + n];

        for r in 0..n {
            let xr = &x[r * hidden..(r + 1) * hidden];

            let mut qa = vec![0.0f32; ql];
            math::matvec_w(&self.q_a, ql, hidden, xr, None, &mut qa);
            math::rmsnorm(&mut qa, &self.q_a_norm, cfg.rms_eps);
            let mut q = vec![0.0f32; qd];
            math::matvec_w(&self.q_b, qd, ql, &qa, None, &mut q);

            let mut kva = vec![0.0f32; kvl + rope];
            math::matvec_w(&self.kv_a, kvl + rope, hidden, xr, None, &mut kva);
            let mut ckv = kva[..kvl].to_vec();
            math::rmsnorm(&mut ckv, &self.kv_a_norm, cfg.rms_eps);
            let mut kpe = kva[kvl..].to_vec();
            let mut kvb = vec![0.0f32; kvd];
            math::matvec_w(&self.kv_b, kvd, kvl, &ckv, None, &mut kvb);

            let pos = base + r;
            for h in 0..nh {
                let qpe = &mut q[h * (nope + rope) + nope..(h + 1) * (nope + rope)];
                math::rope_inplace_yarn(
                    qpe, 1, rope, rope, pos, cfg.rope_theta, cfg.rope_scaling.as_ref(),
                );
            }
            math::rope_inplace_yarn(
                &mut kpe, 1, rope, rope, pos, cfg.rope_theta, cfg.rope_scaling.as_ref(),
            );

            for h in 0..nh {
                let b = h * (nope + vd);
                cache.k.extend_from_slice(&kvb[b..b + nope]);
                cache.v.extend_from_slice(&kvb[b + nope..b + nope + vd]);
            }
            cache.pe.extend_from_slice(&kpe);

            let inv = cfg.rope_attn_factor() / ((nope + rope) as f32).sqrt();
            for h in 0..nh {
                let qn = &q[h * (nope + rope)..h * (nope + rope) + nope];
                let qp = &q[h * (nope + rope) + nope..(h + 1) * (nope + rope)];
                for t in 0..=pos {
                    let off = (t * nh + h) * nope;
                    let kn = &cache.k[off..off + nope];
                    let pe = &cache.pe[t * rope..(t + 1) * rope];
                    scores[t] = (math::dot(qn, kn) + math::dot(qp, pe)) * inv;
                }
                math::softmax_inplace(&mut scores[..=pos]);
                let acc = &mut ao[r * vdim + h * vd..r * vdim + (h + 1) * vd];
                for t in 0..=pos {
                    let off = (t * nh + h) * vd;
                    let vt = &cache.v[off..off + vd];
                    let w = scores[t];
                    for i in 0..vd {
                        acc[i] += w * vt[i];
                    }
                }
            }
        }
        cache.len = base + n;

        let mut res = vec![0.0f32; n * hidden];
        for r in 0..n {
            math::matvec_w(&self.o, hidden, vdim, &ao[r * vdim..(r + 1) * vdim], None, &mut res[r * hidden..(r + 1) * hidden]);
        }
        res
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    // log(1 + e^x) without overflowing for large x.
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn l2norm(v: &mut [f32]) {
    let ss: f32 = v.iter().map(|x| x * x).sum();
    let inv = 1.0 / (ss + 1e-6).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

impl Gdn {
    fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        let hidden = cfg.hidden;
        let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
        let kd = nkh * dk;
        let vd = nvh * dv;
        let conv_dim = 2 * kd + vd;
        let taps = cfg.lin_conv.max(1);
        let hist = taps - 1;

        if cache.conv.len() != hist * conv_dim {
            cache.conv = vec![0.0f32; hist * conv_dim];
        }
        if cache.state.len() != nvh * dk * dv {
            cache.state = vec![0.0f32; nvh * dk * dv];
        }

        let mut frames = vec![0.0f32; taps * conv_dim];
        let mut mixed = vec![0.0f32; conv_dim];
        let mut z = vec![0.0f32; vd];
        let mut b = vec![0.0f32; nvh];
        let mut a = vec![0.0f32; nvh];
        let mut o = vec![0.0f32; vd];
        let mut head = vec![0.0f32; dv];
        let mut qh = vec![0.0f32; dk];
        let mut kh = vec![0.0f32; dk];
        let mut res = vec![0.0f32; n * hidden];

        for r in 0..n {
            let xr = &x[r * hidden..(r + 1) * hidden];
            math::matvec_w(&self.in_qkv, conv_dim, hidden, xr, None, &mut mixed);
            math::matvec_w(&self.in_z, vd, hidden, xr, None, &mut z);
            math::matvec_w(&self.in_b, nvh, hidden, xr, None, &mut b);
            math::matvec_w(&self.in_a, nvh, hidden, xr, None, &mut a);

            // Causal depthwise conv. `frames` holds the last `taps-1` pre-conv
            // projections plus the current one, so this is HF's left-padded
            // conv1d with the padding truncated away.
            if hist > 0 {
                frames[..hist * conv_dim].copy_from_slice(&cache.conv);
            }
            frames[hist * conv_dim..].copy_from_slice(&mixed);
            for i in 0..conv_dim {
                let mut s = 0.0f32;
                for j in 0..taps {
                    s += self.conv[i * taps + j] * frames[j * conv_dim + i];
                }
                mixed[i] = math::silu(s);
            }
            if hist > 0 {
                cache.conv.copy_from_slice(&frames[conv_dim..]);
            }

            let (q_src, rest) = mixed.split_at(kd);
            let (k_src, v_src) = rest.split_at(kd);

            for h in 0..nvh {
                // repeat_interleave: value head h reads key head h / (nvh/nkh).
                let hi = h * nkh / nvh.max(1);
                qh.copy_from_slice(&q_src[hi * dk..(hi + 1) * dk]);
                kh.copy_from_slice(&k_src[hi * dk..(hi + 1) * dk]);
                l2norm(&mut qh);
                l2norm(&mut kh);
                let qscale = 1.0 / (dk as f32).sqrt();
                for v in qh.iter_mut() {
                    *v *= qscale;
                }

                let beta = math::sigmoid(b[h]);
                let decay = (-self.a_log[h].exp() * softplus(a[h] + self.dt_bias[h])).exp();
                let st = &mut cache.state[h * dk * dv..(h + 1) * dk * dv];
                for v in st.iter_mut() {
                    *v *= decay;
                }

                // kv_mem = S^T k; the delta rule then writes only the part of v
                // the state could not already predict.
                for v in head.iter_mut() {
                    *v = 0.0;
                }
                for kk in 0..dk {
                    let kv = kh[kk];
                    let row = &st[kk * dv..(kk + 1) * dv];
                    for v in 0..dv {
                        head[v] += row[v] * kv;
                    }
                }
                for v in 0..dv {
                    head[v] = (v_src[h * dv + v] - head[v]) * beta;
                }
                for kk in 0..dk {
                    let kv = kh[kk];
                    let row = &mut st[kk * dv..(kk + 1) * dv];
                    for v in 0..dv {
                        row[v] += kv * head[v];
                    }
                }

                // out = S^T q, then RMSNorm * silu(z) per value head.
                for v in head.iter_mut() {
                    *v = 0.0;
                }
                for kk in 0..dk {
                    let qv = qh[kk];
                    let row = &st[kk * dv..(kk + 1) * dv];
                    for v in 0..dv {
                        head[v] += row[v] * qv;
                    }
                }
                math::rmsnorm(&mut head, &self.norm, cfg.rms_eps);
                for v in 0..dv {
                    head[v] *= math::silu(z[h * dv + v]);
                }
                o[h * dv..(h + 1) * dv].copy_from_slice(&head);
            }

            math::matvec_w(
                &self.out_proj, hidden, vd, &o, None, &mut res[r * hidden..(r + 1) * hidden],
            );
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::AttnKind;

    fn cfg() -> ArchConfig {
        ArchConfig {
            hidden: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            vocab: 10,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_scaling: None,
            intermediate: 16,
            kind: AttnKind::Gqa,
            n_experts: 0,
            top_k: 1,
            moe_intermediate: 0,
            n_shared: 0,
            shared_intermediate: 0,
            scoring: crate::cfg::Scoring::Softmax,
            norm_topk_prob: false,
            routed_scaling: 1.0,
            n_group: 0,
            topk_group: 0,
            first_dense: 0,
            moe_freq: 1,
            q_lora: 0,
            kv_lora: 0,
            qk_nope: 0,
            qk_rope: 0,
            v_head: 0,
            linear_layers: Vec::new(),
            lin_k_heads: 0,
            lin_k_dim: 0,
            lin_v_heads: 0,
            lin_v_dim: 0,
            lin_conv: 0,
            attn_output_gate: false,
            rotary_dim: 4,
            zero_centered_norm: false,
        }
    }

    /// A tiny GDN-shaped config: 2 key heads x 4, 2 value heads x 4, so the
    /// key/value head grouping (2:1) is actually exercised.
    fn gdn_cfg() -> ArchConfig {
        let mut c = cfg();
        c.linear_layers = vec![true];
        c.lin_k_heads = 2;
        c.lin_k_dim = 4;
        c.lin_v_heads = 2;
        c.lin_v_dim = 4;
        c.lin_conv = 2;
        c.rotary_dim = 4;
        c
    }

    fn gdn() -> Gdn {
        // hidden 8, key_dim 8, value_dim 8 -> conv_dim 24, 2 taps.
        Gdn {
            in_qkv: wb(24 * 8, 3),
            in_z: wb(8 * 8, 5),
            in_b: wb(2 * 8, 7),
            in_a: wb(2 * 8, 11),
            conv: basis(24 * 2, 13),
            dt_bias: basis(2, 17),
            a_log: basis(2, 19),
            norm: basis(4, 23),
            out_proj: wb(8 * 8, 29),
        }
    }

    /// One token from a zero state has a closed form: the state after the update
    /// is `beta * v k^T`, so `S^T q = (k.q) * beta * v`. Checking that pins the
    /// update rule, the L2 norm, the head grouping, the conv and the gated norm
    /// against something other than the code under test.
    #[test]
    fn gdn_single_token_matches_the_delta_rule_closed_form() {
        let c = gdn_cfg();
        let g = gdn();
        let (hidden, kd, vd, dk, dv, taps) = (8usize, 8usize, 8usize, 4usize, 4usize, 2usize);
        let x = basis(hidden, 31);

        let mut cache = LayerCache::default();
        let got = g.forward(&c, &mut cache, &x, 1);

        let mut mixed = vec![0.0f32; 24];
        math::matvec_w(&g.in_qkv, 24, hidden, &x, None, &mut mixed);
        let mut z = vec![0.0f32; vd];
        math::matvec_w(&g.in_z, vd, hidden, &x, None, &mut z);
        let mut b = vec![0.0f32; 2];
        let mut a = vec![0.0f32; 2];
        math::matvec_w(&g.in_b, 2, hidden, &x, None, &mut b);
        math::matvec_w(&g.in_a, 2, hidden, &x, None, &mut a);

        // Zero history, so tap 0 sees nothing and tap 1 sees the current frame.
        let mut conv = vec![0.0f32; 24];
        for i in 0..24 {
            conv[i] = math::silu(g.conv[i * taps + 1] * mixed[i]);
        }

        let mut want = vec![0.0f32; vd];
        for h in 0..2 {
            let hi = h * c.lin_k_heads / c.lin_v_heads;
            let mut q = conv[hi * dk..(hi + 1) * dk].to_vec();
            let mut k = conv[kd + hi * dk..kd + (hi + 1) * dk].to_vec();
            l2norm(&mut q);
            l2norm(&mut k);
            for v in q.iter_mut() {
                *v /= (dk as f32).sqrt();
            }
            let dot: f32 = q.iter().zip(&k).map(|(p, r)| p * r).sum();
            let beta = math::sigmoid(b[h]);
            for v in 0..dv {
                want[h * dv + v] = dot * beta * conv[2 * kd + h * dv + v];
            }
            math::rmsnorm(&mut want[h * dv..(h + 1) * dv], &g.norm, c.rms_eps);
            for v in 0..dv {
                want[h * dv + v] *= math::silu(z[h * dv + v]);
            }
        }
        let mut want_h = vec![0.0f32; hidden];
        math::matvec_w(&g.out_proj, hidden, vd, &want, None, &mut want_h);

        for (i, (g, w)) in got.iter().zip(&want_h).enumerate() {
            assert!((g - w).abs() < 1e-5, "token 0 dim {i}: {g} vs closed form {w}");
        }
    }

    /// `forward(&[t0,t1,t2])` must equal three single-token calls. That is the
    /// assertion that catches conv-history and state-offset bugs, the GDN
    /// equivalents of a mis-indexed KV cache.
    #[test]
    fn gdn_prefill_matches_stepwise_decode() {
        let c = gdn_cfg();
        let g = gdn();
        let x: Vec<f32> = (0..3).flat_map(|t| basis(8, 41 + t as u64)).collect();

        let mut a = LayerCache::default();
        let prefill = g.forward(&c, &mut a, &x, 3);

        let mut b = LayerCache::default();
        let mut step = vec![0.0f32; 3 * 8];
        for t in 0..3 {
            let one = g.forward(&c, &mut b, &x[t * 8..(t + 1) * 8], 1);
            step[t * 8..(t + 1) * 8].copy_from_slice(&one);
        }
        for (i, (p, s)) in prefill.iter().zip(&step).enumerate() {
            assert!((p - s).abs() < 1e-5, "element {i}: prefill {p} vs decode {s}");
        }
    }

    fn wb(len: usize, seed: u64) -> W {
        W::from(basis(len, seed))
    }

    fn basis(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 1000) as f32 / 1000.0) - 0.5
            })
            .collect()
    }

    #[test]
    fn gqa_causal_mask_keeps_earlier_logits_identical() {
        let c = cfg();
        // hidden 8, 2 heads x head_dim 4 => q/o are [8 x 8], k/v are [4 x 8].
        let g = Attn::Gqa(Gqa {
            q: wb(64, 1),
            q_b: None,
            k: wb(32, 2),
            k_b: None,
            v: wb(32, 3),
            v_b: None,
            o: wb(64, 4),
            q_norm: None,
            k_norm: None,
        });
        let x = basis(8 * 3, 5);
        let mut cache = LayerCache::default();
        let a = g.forward(&c, &mut cache, &x, 3);
        // Recompute only the first two positions in a fresh cache: the rows must
        // be byte-identical, because position i cannot see position i+1.
        let mut cache2 = LayerCache::default();
        let b = g.forward(&c, &mut cache2, &x[..16], 2);
        for i in 0..16 {
            assert!((a[i] - b[i]).abs() < 1e-6, "row 0/1 dim {i}: {} vs {}", a[i], b[i]);
        }
    }

    /// The grouped KV sweep is a reorder of the per-head loop, so it has to give
    /// the old numbers. This recomputes attention one query head at a time,
    /// straight from the cache the forward pass filled, and compares: a slip in
    /// the `[group][len]` score block shows up here even though both paths are
    /// causal and self-consistent.
    #[test]
    fn grouped_kv_sweep_matches_per_head_attention() {
        let mut c = cfg();
        c.n_heads = 4;
        c.n_kv_heads = 2; // group of 2: two query heads must share one K read
        let g = Attn::Gqa(Gqa {
            q: wb(4 * 4 * 8, 1),
            q_b: None,
            k: wb(2 * 4 * 8, 2),
            k_b: None,
            v: wb(2 * 4 * 8, 3),
            v_b: None,
            o: wb(8 * 16, 4),
            q_norm: None,
            k_norm: None,
        });
        let gqa = match &g {
            Attn::Gqa(x) => x,
            _ => unreachable!(),
        };
        let x = basis(8 * 3, 5);
        let mut cache = LayerCache::default();
        let got = g.forward(&c, &mut cache, &x, 3);

        let inv = c.rope_attn_factor() / (c.head_dim as f32).sqrt();
        let mut want_out = vec![0.0f32; 3 * 16];
        for r in 0..3 {
            let mut q = vec![0.0f32; 16];
            math::matvec_w(&gqa.q, 16, 8, &x[r * 8..(r + 1) * 8], None, &mut q);
            for h in 0..4 {
                math::rope_inplace_yarn(
                    &mut q[h * 4..(h + 1) * 4], 1, 4, 4, r, c.rope_theta, None,
                );
            }
            for h in 0..4 {
                let kvh = h / 2;
                let mut s = vec![0.0f32; r + 1];
                for t in 0..=r {
                    let off = (t * 2 + kvh) * 4;
                    s[t] = math::dot(&q[h * 4..(h + 1) * 4], &cache.k[off..off + 4]) * inv;
                }
                math::softmax_inplace(&mut s);
                for t in 0..=r {
                    let off = (t * 2 + kvh) * 4;
                    let vt = &cache.v[off..off + 4];
                    for d in 0..4 {
                        want_out[r * 16 + h * 4 + d] += s[t] * vt[d];
                    }
                }
            }
        }
        let mut want = vec![0.0f32; 3 * 8];
        for r in 0..3 {
            math::matvec_w(
                &gqa.o,
                8,
                16,
                &want_out[r * 16..(r + 1) * 16],
                None,
                &mut want[r * 8..(r + 1) * 8],
            );
        }
        for i in 0..24 {
            assert!(
                (got[i] - want[i]).abs() < 1e-6,
                "dim {i}: grouped {} vs per-head {}",
                got[i],
                want[i]
            );
        }
    }

    /// The scan is split by row, so the thread count must not change a single
    /// bit: same keys, same order over `t`, one output value per row. This is the
    /// assertion that catches shared scratch, an off-by-one range boundary or a
    /// row that reads another thread's `out` slice.
    #[test]
    fn threaded_scan_is_bit_identical_to_sequential() {
        let mut c = cfg();
        c.n_heads = 4;
        c.n_kv_heads = 2;
        let g = Attn::Gqa(Gqa {
            q: wb(4 * 4 * 8, 1),
            q_b: None,
            k: wb(2 * 4 * 8, 2),
            k_b: None,
            v: wb(2 * 4 * 8, 3),
            v_b: None,
            o: wb(8 * 16, 4),
            q_norm: None,
            k_norm: None,
        });
        // 2048 rows at 2048 of context is 2M query-key pairs: past the point where
        // the scan decides to thread, so the parallel path is what runs here.
        let rows = 2048usize;
        let x = basis(8 * rows, 5);

        let mut a = LayerCache::default();
        crate::par::set_threads(1);
        let serial = g.forward(&c, &mut a, &x, rows);
        let mut b = LayerCache::default();
        crate::par::set_threads(4);
        let threaded = g.forward(&c, &mut b, &x, rows);
        crate::par::set_threads(0);

        assert_eq!(a.len, b.len);
        assert_eq!(a.k, b.k, "the cache itself must not depend on threading");
        for (i, (p, q)) in serial.iter().zip(&threaded).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "element {i} differs when threaded");
        }
    }

    #[test]
    fn mla_causal_mask_and_cache_growth() {
        let mut c = cfg();
        c.kind = AttnKind::Mla;
        c.n_heads = 2;
        c.q_lora = 6;
        c.kv_lora = 4;
        c.qk_nope = 3;
        c.qk_rope = 2;
        c.v_head = 3;
        let m = Attn::Mla(Mla {
            q_a: wb(6 * 8, 11),
            q_a_norm: vec![1.0; 6],
            q_b: wb(2 * 5 * 6, 12),
            kv_a: wb(6 * 8, 13),
            kv_a_norm: vec![1.0; 4],
            kv_b: wb(2 * 6 * 4, 14),
            o: wb(8 * 6, 15),
        });
        let x = basis(8 * 4, 16);
        let mut cache = LayerCache::default();
        let full = m.forward(&c, &mut cache, &x, 4);
        assert_eq!(cache.len, 4);
        assert_eq!(cache.k.len(), 4 * 2 * 3);
        assert_eq!(cache.v.len(), 4 * 2 * 3);
        assert_eq!(cache.pe.len(), 4 * 2);
        for v in &full {
            assert!(v.is_finite());
        }
        let mut cache2 = LayerCache::default();
        let prefix = m.forward(&c, &mut cache2, &x[..16], 2);
        for i in 0..16 {
            assert!((full[i] - prefix[i]).abs() < 1e-6, "dim {i}");
        }
    }

    /// The device decode must agree with the host scan. It cannot be
    /// bit-identical — the kernel runs an online softmax over 1024 positions
    /// while `scan_row` does a full one — so this is a tolerance test, at a
    /// length past the threshold, on data with nothing special about it.
    #[test]
    fn device_decode_matches_host_scan() {
        if !crate::gpu::init() {
            return;
        }
        let (nkv, hd, group) = (2usize, 64usize, 4usize);
        let nh = nkv * group;
        let len = 1024usize;
        // Values in [-0.25, 0.25]: a dot over 64 dims then lands in the units the
        // softmax actually works in. Wider data makes the softmax an argmax, where
        // a 1e-6 difference legitimately flips a whole head and the comparison
        // stops measuring anything but the sensitivity.
        let mut s = 12345u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        let mut got = vec![0.0f32; nh * hd];
        let ran = crate::gpu::attn_decode(
            0xdead_beef, 1, &q, &k, &v, len, nkv, group, hd, hd, false, scale, &mut got,
        );
        assert!(ran, "device attention refused a valid call: {}", crate::gpu::last_error());

        let mut want = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; group * len];
        let mut acc = vec![0.0f32; group * hd];
        scan_row(
            &q, &mut want, &k, &v, len, nkv, group, hd, hd, false, scale, &mut scores, &mut acc,
        );
        let mut worst = 0.0f32;
        for i in 0..want.len() {
            worst = worst.max((got[i] - want[i]).abs());
        }
        assert!(worst < 2e-5, "device vs host attention max |delta| {worst:.2e}");
    }

    #[test]
    fn device_decode_real_shape() {
        if !crate::gpu::init() {
            return;
        }
        // Qwen3.5's full-attention layers: 16 heads over 2 KV heads, head_dim 256,
        // and the output gate stored in the second half of each q row.
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let nh = nkv * group;
        let stride = 2 * hd;
        let len = 1024usize;
        let mut s = 999u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * stride).map(|_| rnd()).collect();
        let mut got = vec![0.0f32; nh * hd];
        let scale = 1.0 / (hd as f32).sqrt();
        let ran = crate::gpu::attn_decode(
            0xbeef, 1, &q, &k, &v, len, nkv, group, hd, stride, true, scale, &mut got,
        );
        assert!(
            ran,
            "real-shape device attention refused: {}",
            crate::gpu::last_error()
        );
    }

    /// Timing probe, not an assertion: `WEAVER_ATTN_BENCH=1` prints the kernel's
    /// own cost at the real 18k length, plus a parity check against the host scan
    /// at that length (the tolerance test above only covers 1024).
    #[test]
    fn device_decode_probe_18k() {
        if std::env::var("WEAVER_ATTN_BENCH").is_err() || !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let nh = nkv * group;
        let stride = 2 * hd;
        let len = 18442usize;
        let mut s = 424242u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * stride).map(|_| rnd()).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut got = vec![0.0f32; nh * hd];
        for i in 0..5 {
            let t = std::time::Instant::now();
            let ok = crate::gpu::attn_decode(
                0xcafe, 1, &q, &k, &v, len, nkv, group, hd, stride, true, scale, &mut got,
            );
            let ms = t.elapsed().as_secs_f64() * 1e3;
            eprintln!("PROBE call {i}: {ms:.2} ms ok={ok} attn_vram={:.0} MiB", crate::gpu::attn_bytes() as f64 / 1048576.0);
        }
        let mut want = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; group * len];
        let mut acc = vec![0.0f32; group * hd];
        let t = std::time::Instant::now();
        scan_row(&q, &mut want, &k, &v, len, nkv, group, hd, stride, true, scale, &mut scores, &mut acc);
        eprintln!("PROBE host scan: {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
        let mut worst = 0.0f32;
        for i in 0..want.len() {
            worst = worst.max((got[i] - want[i]).abs());
        }
        eprintln!("PROBE parity at {len}: max |delta| {worst:.2e}");
        assert!(worst < 2e-5, "device vs host attention at 18k differs by {worst:.2e}");
    }
}
