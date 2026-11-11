//! The decoder stack: prefill and decode are the same code path.
//!
//! `forward(&[t])` is a decode step and `forward(&[t0..tn])` is a prefill; the
//! only difference is how many rows go through at once. That is deliberate —
//! it makes "incremental decode matches batched prefill" a real numerical
//! assertion rather than a tautology, and it is the test that catches RoPE
//! position, cache layout and mask bugs.

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::attn::{Attn, KvCache};
use crate::cfg::ArchConfig;
use crate::expert::{ExpertSource, ResidentExperts};
use crate::math::{self, W};
use crate::moe::{self, Mlp};
use crate::weights::{self, Shards};

/// Wall time per stage of a decode step, in nanoseconds.
///
/// Device kernels are timed inside `gpu`, which leaves a large "host" residual in
/// the profiler. This splits that residual by the code that ran it, so attention
/// on the host is a number rather than an assumption. `Instant::now` is ~20 ns and
/// there are ten calls per layer, so the cost of always measuring is a few µs per
/// token.
pub const STAGE_NAMES: [&str; 5] = ["embed", "norm", "attn", "mlp", "head"];
static STAGE_NS: [AtomicU64; 5] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// `(nanoseconds)` per stage since the process started.
pub fn stage_prof() -> [u64; 5] {
    let mut out = [0u64; 5];
    for (o, s) in out.iter_mut().zip(STAGE_NS.iter()) {
        *o = s.load(Ordering::Relaxed);
    }
    out
}

#[inline]
fn stage_add(i: usize, t: std::time::Instant) {
    STAGE_NS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

pub struct Layer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub attn: Attn,
    pub mlp: Mlp,
}

impl Layer {
    pub fn n_params(&self) -> u64 {
        (self.input_norm.len() + self.post_norm.len()) as u64 + self.attn.n_params() + self.mlp.n_params()
    }
}

pub struct Model {
    pub cfg: ArchConfig,
    /// `[vocab x hidden]`
    pub embed: W,
    pub layers: Vec<Layer>,
    pub norm: Vec<f32>,
    /// `[vocab x hidden]`; **empty when tied**, because then the head *is* `embed`.
    pub lm_head: W,
    /// The checkpoint has no `lm_head.weight`, so `lm_head` is a copy of
    /// `embed`. It is one tensor of parameters, not two.
    pub tied: bool,
    pub cache: KvCache,
}

pub struct Loaded {
    pub model: Model,
    pub experts: Option<ResidentExperts>,
    /// Checkpoint tensors nobody asked for. Non-empty is a red flag: it means
    /// the architecture was detected differently from how the file was written.
    pub unused: Vec<String>,
    pub params: u64,
}

impl Model {
    pub fn load(dir: impl AsRef<Path>) -> io::Result<Loaded> {
        Self::load_with(dir, true)
    }

    /// Load only the weights that are not routed experts.
    ///
    /// A 30B-A3B checkpoint is 29B parameters of expert weights; no machine here
    /// can hold them as f32, and a pager cannot stream them if they were already
    /// materialized. So the dense half (attention, router, norms, embedding) loads
    /// normally and experts come from an [`ExpertSource`] instead.
    pub fn load_dense(dir: impl AsRef<Path>) -> io::Result<Loaded> {
        Self::load_with(dir, false)
    }

    fn load_with(dir: impl AsRef<Path>, load_experts: bool) -> io::Result<Loaded> {
        let dir = dir.as_ref();
        let mut cfg = ArchConfig::from_dir(dir)?;
        cfg.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let sh = Shards::open_dir(dir)?;

        let prefix = sh.prefix().to_string();
        let embed = sh.require(
            &[
                format!("{prefix}embed_tokens.weight"),
                "model.embed_tokens.weight".to_string(),
                "transformer.wte.weight".to_string(),
            ],
            "token embeddings",
        )?;
        let embed = W::load(embed);
        let vocab = embed.len() / cfg.hidden;
        if vocab == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "embedding smaller than hidden size"));
        }
        cfg.vocab = vocab;
        let tied = !sh.has("lm_head.weight");
        let lm_head = if !tied {
            let w = sh.get("lm_head.weight")?;
            if w.len() != vocab * cfg.hidden {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("lm_head {} elements vs vocab*hidden {}", w.len(), vocab * cfg.hidden),
                ));
            }
            W::load(w)
        } else {
            // A tied checkpoint's head *is* the embedding table. Cloning it cost
            // 1.24 GB of RAM on Qwen3-30B — exactly the memory an expert cache in
            // RAM wants — to duplicate bytes that are already in `embed`.
            W::F32(Vec::new())
        };
        let mut norm = sh.require(
            &[format!("{prefix}norm.weight"), "model.norm.weight".to_string()],
            "final norm",
        )?;
        if cfg.zero_centered_norm {
            for v in norm.iter_mut() {
                *v += 1.0;
            }
        }
        if norm.len() != cfg.hidden {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("final norm is {} elements, expected hidden={}", norm.len(), cfg.hidden),
            ));
        }

        let any_moe = load_experts && (0..cfg.n_layers).any(|i| cfg.is_moe_layer(i));
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut expert_layers: Vec<Vec<f32>> = Vec::new();
        for i in 0..cfg.n_layers {
            layers.push(weights::load_layer(&sh, &cfg, i)?);
            if any_moe {
                if cfg.is_moe_layer(i) {
                    expert_layers.push(weights::load_experts(&sh, &cfg, i)?);
                } else {
                    // Dense layers occupy a slot so the container's
                    // `layer * n_experts + expert` indexing stays contiguous.
                    expert_layers.push(vec![0.0; cfg.n_experts * 3 * cfg.moe_intermediate * cfg.hidden]);
                }
            }
        }

        let experts = if any_moe {
            Some(ResidentExperts::new(cfg.hidden, cfg.moe_intermediate, cfg.n_experts, expert_layers))
        } else {
            None
        };

        let params = embed.len() as u64
            // A tied head is the embedding table again; counting both inflated
            // Qwen2.5-0.5B from 494M to 630M params.
            + if tied { 0 } else { lm_head.len() as u64 }
            + norm.len() as u64
            + layers.iter().map(|l| l.n_params()).sum::<u64>()
            + experts.as_ref().map_or(0, |e| (e.n_layers() * e.n_experts() * 3 * cfg.moe_intermediate * cfg.hidden) as u64);
        let unused = sh.unused();

        Ok(Loaded {
            model: Model {
                cache: KvCache::new(cfg.n_layers, 0),
                cfg,
                embed,
                layers,
                norm,
                lm_head,
                tied,
            },
            experts,
            unused,
            params,
        })
    }

    /// Copy every projection into VRAM and return how many tensors landed.
    ///
    /// Experts are deliberately excluded: they are the paging path, and a decode
    /// step streams dense/attention weights, not all experts.
    pub fn upload_to_gpu(&self) -> usize {
        let n = std::cell::Cell::new(0usize);
        // bf16 by default: at batch 1 the cost is the bytes streamed per token,
        // and halving the width is worth more than any kernel tuning left. Set
        // WEAVER_GPU_F32=1 to mirror exact f32, which is what the parity check
        // against the CPU path needs.
        let f32_exact = std::env::var("WEAVER_GPU_F32").map_or(false, |v| v == "1");
        let up = |w: &W| {
            let ok = match w {
                W::F32(v) => {
                    if f32_exact {
                        crate::gpu::upload(v)
                    } else {
                        crate::gpu::upload_bf16(v)
                    }
                }
                // Already bf16 in RAM: straight copy, no second conversion.
                W::Bf16(v) => crate::gpu::upload_bf16_raw(v),
            };
            if ok {
                n.set(n.get() + 1);
            }
        };
        // Norms, biases and the router stay f32: they are a few MB, they are read
        // on the host, and the router's dot products would otherwise widen 21M
        // bf16 values per token for nothing.
        let upv = |w: &Vec<f32>| {
            let ok = if f32_exact {
                crate::gpu::upload(w)
            } else {
                crate::gpu::upload_bf16(w)
            };
            if ok {
                n.set(n.get() + 1);
            }
        };
        // Untied: `embed` is a row lookup (`embed.row_into`), so at batch 1 it
        // costs one 4 KB copy per token and never a matvec — keeping it on the
        // host turns 1.02 GB of VRAM into expert cache, which at this model's
        // hit rate is worth more than any kernel. A tied table *is* the logits
        // projection and has to be on the device.
        let host_embed = !self.tied
            && std::env::var("WEAVER_EMBED_HOST").map(|v| v != "0").unwrap_or(true);
        if !host_embed {
            up(&self.embed);
        }
        if !self.tied {
            up(&self.lm_head);
        }
        // Tied head: no second tensor and no alias to register. `forward` hands
        // `embed` to the projection, so the pointer-keyed device map already finds
        // the uploaded table.
        upv(&self.norm);
        for l in &self.layers {
            // Norm vectors are applied host-side, so they never need to be on the
            // device; uploading them only cost VRAM and load time.
            match &l.attn {
                Attn::Gqa(g) => {
                    up(&g.q);
                    up(&g.k);
                    up(&g.v);
                    up(&g.o);
                    for opt in [&g.q_b, &g.k_b, &g.v_b, &g.q_norm, &g.k_norm] {
                        if let Some(w) = opt {
                            upv(w);
                        }
                    }
                }
                Attn::Mla(m) => {
                    up(&m.q_a);
                    upv(&m.q_a_norm);
                    up(&m.q_b);
                    up(&m.kv_a);
                    upv(&m.kv_a_norm);
                    up(&m.kv_b);
                    up(&m.o);
                }
                Attn::Gdn(d) => {
                    up(&d.in_qkv);
                    up(&d.in_z);
                    up(&d.in_b);
                    up(&d.in_a);
                    up(&d.out_proj);
                    // conv taps, A_log, dt_bias and the gated norm are read
                    // host-side per token; they stay where they are.
                }
            }
            match &l.mlp {
                Mlp::Dense(d) => {
                    up(&d.gate);
                    up(&d.up);
                    up(&d.down);
                }
                Mlp::Moe(p) => {
                    upv(&p.gate);
                    if let Some(s) = &p.shared {
                        up(&s.gate);
                        up(&s.up);
                        up(&s.down);
                    }
                }
            }
        }
        n.get()
    }

    /// Move the dense half to 4 bits in VRAM, freeing its bf16 copies.
    ///
    /// The host f32 stays: it is the key the device mirror is found by, and the
    /// embedding lookup reads it. So this buys VRAM, not RAM — which is what the
    /// expert cache is short of. A projection whose shape does not divide into
    /// 128-wide groups is left at its current width rather than guessed at.
    /// Returns `(tensors converted, device bytes before)`.
    pub fn shed_dense_to_q4(&mut self) -> (usize, usize) {
        let before = crate::gpu::resident_bytes();
        let hidden = self.cfg.hidden;
        let n = std::cell::Cell::new(0usize);
        // The tied token table is the logits head *and* the embedding, and it is
        // the largest tensor in a small model by a wide margin (136 M of 494 M
        // parameters here). Quantizing it is what makes the dense half cheap,
        // but it is also the single worst thing to do to the quality: it is the
        // one projection every token goes through twice, and the table is
        // *tied*, so one rounding error corrupts the embedding and the output
        // projection at once.
        //
        // `WEAVER_HEAD_BITS` chooses what it costs:
        //   4 (default) -- quantize it with everything else.
        //   0           -- leave it at full width on the device.
        //
        // Measured on Qwen2.5-0.5B, wikitext-2 (see `bench/QUALITY.md`):
        // leaving the head alone is worth several points of perplexity, and
        // it costs VRAM proportional to the table.
        let head_bits = std::env::var("WEAVER_HEAD_BITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        let put = |w: &W, rows: usize, cols: usize| {
            if rows == 0 || cols == 0 || w.len() != rows * cols {
                return;
            }
            let ok = match w {
                W::F32(v) => crate::gpu::q4_register(v, rows, cols),
                // Host bf16 is the normal case for a checkpoint this size on this
                // box, and it quantizes row by row, so no f32 copy is materialized.
                W::Bf16(v) => crate::gpu::q4_register_bf16(v, rows, cols),
            };
            if ok {
                n.set(n.get() + 1);
            }
        };
        // A host-resident embedding is a row lookup, never a projection, so there
        // is nothing to gain from registering it — and it would cost VRAM. A tied
        // table is the logits head and does get converted.
        if head_bits == 4 {
            if self.tied {
                put(&self.embed, self.cfg.vocab, hidden);
            }
            if !self.tied {
                put(&self.lm_head, self.cfg.vocab, hidden);
            }
        }
        for l in &self.layers {
            match &l.attn {
                Attn::Gdn(d) => {
                    let vd = d.out_proj.len() / hidden;
                    put(&d.in_qkv, d.in_qkv.len() / hidden, hidden);
                    put(&d.in_z, vd, hidden);
                    put(&d.out_proj, hidden, vd);
                }
                // MLA's low-rank pair is not a plain row-major 2-D projection
                // the q4 registration understands; it stays at full width.
                Attn::Mla(_) => {}
                Attn::Gqa(g) => {
                let (qd, kd) = (g.q.len() / hidden, g.k.len() / hidden);
                put(&g.q, qd, hidden);
                put(&g.k, kd, hidden);
                put(&g.v, kd, hidden);
                put(&g.o, hidden, qd);
                }
            }
            match &l.mlp {
                Mlp::Dense(d) => {
                    let inter = d.gate.len() / hidden;
                    put(&d.gate, inter, hidden);
                    put(&d.up, inter, hidden);
                    put(&d.down, hidden, inter);
                }
                Mlp::Moe(p) => {
                    if crate::gpu::q4_register(&p.gate, self.cfg.n_experts, hidden) {
                        n.set(n.get() + 1);
                    }
                    if let Some(s) = &p.shared {
                        let inter = s.gate.len() / hidden;
                        put(&s.gate, inter, hidden);
                        put(&s.up, inter, hidden);
                        put(&s.down, hidden, inter);
                    }
                }
            }
        }
        (n.get(), before)
    }

    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// Run `tokens` through the stack and return the logits of the **last**
    /// token. The KV cache holds every token passed so far, so successive calls
    /// are a prefill followed by decode steps.
    pub fn forward(&mut self, tokens: &[u32], experts: &mut dyn ExpertSource) -> Vec<f32> {
        self.forward_impl(tokens, experts, None)
    }

    /// Diagnostic: identical to `forward`, but also returns the hidden state
    /// after the embedding lookup and after each layer. `tests/trace.rs` uses it
    /// to locate a divergence against a reference implementation layer by layer.
    pub fn forward_trace(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut trace = Vec::new();
        let logits = self.forward_impl(tokens, experts, Some(&mut trace));
        (logits, trace)
    }

    fn forward_impl(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let n = tokens.len();
        assert!(n > 0, "need at least one token");
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_eps;

        let mut x = vec![0.0f32; n * hidden];
        let s0 = std::time::Instant::now();
        for (r, &t) in tokens.iter().enumerate() {
            let t = t as usize;
            assert!(t < self.cfg.vocab, "token {t} outside vocab {}", self.cfg.vocab);
            self.embed.row_into(t, hidden, &mut x[r * hidden..(r + 1) * hidden]);
        }
        stage_add(0, s0);

        if let Some(t) = trace.as_deref_mut() {
            t.push(x.clone());
        }

        let mut normed = vec![0.0f32; n * hidden];
        for i in 0..self.layers.len() {
            let cfg = &self.cfg;
            let layer = &self.layers[i];
            let cache = &mut self.cache.layers[i];

            let s0 = std::time::Instant::now();
            for r in 0..n {
                let (s, d) = (r * hidden, &mut normed[r * hidden..(r + 1) * hidden]);
                d.copy_from_slice(&x[s..s + hidden]);
                math::rmsnorm(d, &layer.input_norm, eps);
            }
            stage_add(1, s0);
            let s0 = std::time::Instant::now();
            let a = layer.attn.forward(cfg, cache, &normed, n);
            stage_add(2, s0);
            for (xv, av) in x.iter_mut().zip(&a) {
                *xv += av;
            }

            let s0 = std::time::Instant::now();
            for r in 0..n {
                let (s, d) = (r * hidden, &mut normed[r * hidden..(r + 1) * hidden]);
                d.copy_from_slice(&x[s..s + hidden]);
                math::rmsnorm(d, &layer.post_norm, eps);
            }
            stage_add(1, s0);
            let s0 = std::time::Instant::now();
            let m = match &layer.mlp {
                Mlp::Dense(d) => {
                    let mut out = vec![0.0f32; n * hidden];
                    let inter = d.down.len() / hidden;
                    for r in 0..n {
                        let y = moe::expert_mlp(
                            &normed[r * hidden..(r + 1) * hidden],
                            &d.gate,
                            &d.up,
                            &d.down,
                            hidden,
                            inter,
                        );
                        out[r * hidden..(r + 1) * hidden].copy_from_slice(&y);
                    }
                    out
                }
                Mlp::Moe(p) => moe::moe_block(p, &normed, n, hidden, i, experts),
            };
            stage_add(3, s0);
            for (xv, mv) in x.iter_mut().zip(&m) {
                *xv += mv;
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push(x.clone());
            }
        }

        let s0 = std::time::Instant::now();
        let mut last = x[(n - 1) * hidden..].to_vec();
        math::rmsnorm(&mut last, &self.norm, eps);
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let head = if self.tied { &self.embed } else { &self.lm_head };
        math::matvec_w(head, self.cfg.vocab, hidden, &last, None, &mut logits);
        stage_add(4, s0);
        logits
    }

    /// Total parameters actually resident in this `Model`.
    pub fn n_params(&self) -> u64 {
        self.embed.len() as u64
            + if self.tied { 0 } else { self.lm_head.len() as u64 }
            + self.norm.len() as u64
            + self.layers.iter().map(|l| l.n_params()).sum::<u64>()
    }
}
