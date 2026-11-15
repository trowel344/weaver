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
use crate::calib::{self, Role};
use crate::cfg::ArchConfig;
use crate::expert::{ExpertSource, ResidentExperts};
use crate::gptq_solve;
use crate::math::{self, W, Q4Weight};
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

/// This process's resident size, in bytes.
///
/// The budget arbiter needs it: `/proc/meminfo`'s `MemAvailable` is the
/// kernel's estimate of what a *new* allocation can get, and it does not know
/// that the weights are already resident. Without this the arbiter would plan
/// a 6 GiB cache on a box that has 6 GiB free and the dense half already
/// taken -- and then be OOM-killed, which is the outcome this whole feature
/// exists to prevent.
fn resident_bytes() -> u64 {
    let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let Some(pages) = statm.split_whitespace().nth(1) else {
        return 0;
    };
    pages.parse::<u64>().unwrap_or(0) * 4096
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
    /// The tensor-name prefix of the checkpoint (`model.` and friends).
    pub prefix: String,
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

    /// The context length the cache is being sized for.
    ///
    /// The KV cache is the only thing in the engine that grows with context,
    /// so the width it is stored at has to be chosen against a *number of
    /// tokens* rather than against a guess. `WEAVER_CTX` is that number;
    /// without it the engine assumes a context it can afford, which is the
    /// conservative choice.
    fn ctx_hint() -> usize {
        std::env::var("WEAVER_CTX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(4096)
    }
    fn load_with(dir: impl AsRef<Path>, load_experts: bool) -> io::Result<Loaded> {
        let ctx_hint = Self::ctx_hint();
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
        let mut lm_head = if !tied {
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
        // A checkpoint that ships the head at 4 bits: use its payload. The
        // rounding it carries was paid for by whoever made the checkpoint, and
        // re-quantizing it would throw that away for a worse one.
        let mut embed = embed;
        if tied {
            if let Some(w) = load_payload(&sh, &format!("{prefix}embed_tokens"), vocab, cfg.hidden) {
                embed = w;
            }
        } else if let Some(w) = load_payload(&sh, "lm_head", vocab, cfg.hidden) {
            lm_head = w;
        }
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
            let mut layer = weights::load_layer(&sh, &cfg, i)?;
            // A checkpoint that ships the dense half at 4 bits keeps its own
            // rounding; use it rather than quantizing again.
            apply_payloads(&sh, &cfg, i, &mut layer);
            layers.push(layer);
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

        // A packed directory may carry the dense half's payload: the
        // checkpoint's own 4-bit rounding, copied bit for bit. It replaces the
        // dequantized weights as soon as it is read.
        let payload_file = dir.join("dense_payload.wvq4");
        if payload_file.exists() {
            let records = crate::q4file::read(&payload_file)?;
            let mut n = 0;
            for r in records {
                let w = W::Q4(Q4Weight::with_perm(
                    r.nibbles,
                    r.scales,
                    r.rows,
                    r.cols,
                    r.group,
                    r.perm,
                ));
                if set_projection(&mut layers, &prefix, &r.name, &w) {
                    n += 1;
                }
            }
            eprintln!("dense: {} payloads from {}", n, payload_file.display());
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

        // The KV cache's width, chosen before a single token is cached.
        //
        // The cache is the only thing in the engine that grows with context,
        // and at 32k on the 30B it is 6 GiB of f32 -- more than this box has
        // free once the dense half is resident. The OOM killer takes the
        // *process*, so a run that cannot fit dies mid-prefill rather than
        // failing cleanly.
        //
        // So the width is decided here, from the model's geometry and the
        // memory actually available, and the widest one that fits is the one
        // used: f32 is the most accurate, and there is no reason to give up
        // accuracy for a context the box cannot hold anyway.
        //
        // `MemAvailable` is already net of this process's resident pages, so
        // the weights that were just loaded are not in it and must not be
        // subtracted from it. What is not yet allocated is the expert
        // cache's staging, and that is small.
        let resident = resident_bytes();
        let mem = crate::budget::Memory::from_host().unwrap_or(crate::budget::Memory {
            available_bytes: 0,
            pending_bytes: 0,
            safety_bytes: 0,
        });
        let width = match crate::budget::width_from_env() {
            Some(w) => {
                eprintln!(
                    "kv: {} context, {} wide (WEAVER_KV_WIDTH)",
                    ctx_hint,
                    w.name()
                );
                w
            }
            None => match crate::budget::choose_width_with(&cfg, ctx_hint, &mem) {
                Ok(w) => {
                    eprintln!(
                        "kv: {} context, {} wide ({}, {} resident, {} free)",
                        ctx_hint,
                        w.name(),
                        crate::budget::human_bytes(
                            crate::budget::KvGeometry::of(&cfg).kv_bytes(ctx_hint, w)
                        ),
                        crate::budget::human_bytes(resident),
                        crate::budget::human_bytes(mem.available_bytes),
                    );
                    w
                }
                Err(e) => return Err(io::Error::new(io::ErrorKind::Other, e.to_string())),
            },
        };

        Ok(Loaded {
            model: Model {
                cache: KvCache::new_with_width(cfg.n_layers, 0, width),
                cfg,
                prefix: prefix.clone(),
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
                // Already 4 bits: the payload goes to the card when it is first
                // used, and there is nothing wider to mirror.
                W::Q4(_) => true,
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
        // A tied table that has been quantized on its own is only the lookup
        // now: the payload is the logits projection, and mirroring the table
        // would cost VRAM for nothing.
        let head_separate = !self.lm_head.is_empty();
        if !host_embed && !(self.tied && head_separate) {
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
                // Already 4 bits, and already the *right* 4 bits: the payload
                // was solved (or shipped) before it got here, so re-quantizing
                // it would throw away a rounding that was paid for. The
                // payload goes to the card now, so the VRAM is claimed before
                // the KV cache grows into it.
                W::Q4(q) => q.device().is_some(),
            };
            if ok {
                n.set(n.get() + 1);
            }
        };
        // A host-resident embedding is a row lookup, never a projection, so there
        // is nothing to gain from registering it — and it would cost VRAM. A tied
        // table is the logits head and does get converted.
        //
        // When the head has been quantized separately (`lm_head` holds a
        // payload), the table is *only* the lookup: it stays at full width, and
        // the payload is what the logits projection uses.
        let head_separate = !self.lm_head.is_empty();
        if head_bits == 4 {
            if self.tied && !head_separate {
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

    /// Whether the dense half already carries a 4-bit payload.
    ///
    /// A GPTQ checkpoint (or a directory packed from one) ships its own
    /// rounding, and there is nothing to solve: re-solving it would throw away
    /// the rounding the checkpoint's author paid for.
    pub fn dense_is_quantized(&self) -> bool {
        if !self.lm_head.is_empty() {
            return true;
        }
        self.layers.iter().any(|l| match &l.attn {
            Attn::Gqa(g) => {
                matches!(g.q, W::Q4(_))
                    || matches!(g.k, W::Q4(_))
                    || matches!(g.v, W::Q4(_))
                    || matches!(g.o, W::Q4(_))
            }
            Attn::Gdn(d) => {
                matches!(d.in_qkv, W::Q4(_)) || matches!(d.out_proj, W::Q4(_))
            }
            Attn::Mla(_) => false,
        })
    }

    /// Every dense projection, with the name it is stored under.
    ///
    /// The names are the ones a GPTQ checkpoint uses, so a payload written
    /// here and a payload read from a checkpoint are the same thing.
    pub fn dense_projections(&self) -> Vec<(String, &W, usize, usize)> {
        let mut out = Vec::new();
        let hidden = self.cfg.hidden;
        for (i, layer) in self.layers.iter().enumerate() {
            let pre = format!("{}layers.{i}.", self.prefix);
            match &layer.attn {
                Attn::Gqa(g) => {
                    out.push((format!("{pre}self_attn.q_proj"), &g.q, g.q.len() / hidden, hidden));
                    out.push((format!("{pre}self_attn.k_proj"), &g.k, g.k.len() / hidden, hidden));
                    out.push((format!("{pre}self_attn.v_proj"), &g.v, g.v.len() / hidden, hidden));
                    out.push((format!("{pre}self_attn.o_proj"), &g.o, hidden, g.o.len() / hidden));
                }
                Attn::Gdn(d) => {
                    out.push((
                        format!("{pre}linear_attn.in_proj_qkv"),
                        &d.in_qkv,
                        d.in_qkv.len() / hidden,
                        hidden,
                    ));
                    out.push((
                        format!("{pre}linear_attn.out_proj"),
                        &d.out_proj,
                        hidden,
                        d.out_proj.len() / hidden,
                    ));
                }
                Attn::Mla(_) => {}
            }
            match &layer.mlp {
                Mlp::Dense(d) => {
                    let inter = d.gate.len() / hidden;
                    out.push((format!("{pre}mlp.gate_proj"), &d.gate, inter, hidden));
                    out.push((format!("{pre}mlp.up_proj"), &d.up, inter, hidden));
                    out.push((format!("{pre}mlp.down_proj"), &d.down, hidden, inter));
                }
                Mlp::Moe(p) => {
                    if let Some(s) = &p.shared {
                        let inter = s.gate.len() / hidden;
                        out.push((format!("{pre}mlp.shared_expert.gate_proj"), &s.gate, inter, hidden));
                        out.push((format!("{pre}mlp.shared_expert.up_proj"), &s.up, inter, hidden));
                        out.push((format!("{pre}mlp.shared_expert.down_proj"), &s.down, hidden, inter));
                    }
                }
            }
        }
        // The logits projection. A tied checkpoint's head is the embedding
        // table until it is quantized on its own.
        let head = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
        out.push(("lm_head".to_string(), head, self.cfg.vocab, hidden));
        out
    }

    /// Write the solved payloads next to the model.
    ///
    /// The calibration pass is expensive and its result does not change from
    /// one run to the next, so it is cached: the next run reads the payload
    /// back instead of solving it again.
    pub fn save_dense_payloads(&self, path: impl AsRef<Path>) -> io::Result<usize> {
        let mut records = Vec::new();
        for (name, w, rows, cols) in self.dense_projections() {
            let W::Q4(q) = w else { continue };
            records.push(crate::q4file::Record {
                name,
                rows,
                cols,
                group: q.group,
                perm: q.perm.clone(),
                scales: q.s.clone(),
                nibbles: q.q.clone(),
            });
        }
        crate::q4file::write(path, &records)?;
        Ok(records.len())
    }

    /// Read the solved payloads back.
    ///
    /// Returns how many projections were replaced.
    pub fn load_dense_payloads(&mut self, path: impl AsRef<Path>) -> io::Result<usize> {
        let records = crate::q4file::read(path)?;
        if std::env::var("WEAVER_DEBUG_LOAD").is_ok() {
            eprintln!("  payload file: {} records", records.len());
            for r in records.iter().take(3) {
                eprintln!("    {} {}x{} group {} perm {}", r.name, r.rows, r.cols, r.group, r.perm.len());
            }
        }
        let head_bits = std::env::var("WEAVER_HEAD_BITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        let mut n = 0;
        for r in records {
            if r.name == "lm_head" && head_bits == 0 {
                continue;
            }
            let w = W::Q4(Q4Weight::with_perm(
                r.nibbles,
                r.scales,
                r.rows,
                r.cols,
                r.group,
                r.perm,
            ));
            if set_projection(&mut self.layers, &self.prefix, &r.name, &w) {
                n += 1;
            } else if r.name == "lm_head" {
                self.lm_head = w;
                n += 1;
            }
        }
        Ok(n)
    }


    /// The weights of the logits projection.
    ///
    /// A tied checkpoint's head *is* the embedding table — unless the head has
    /// been quantized on its own, in which case `lm_head` holds the payload and
    /// the table stays what it always was: the lookup.
    pub fn head(&self) -> &W {
        if self.lm_head.is_empty() {
            &self.embed
        } else {
            &self.lm_head
        }
    }

    /// Replace the dense projections with 4-bit payloads solved against the
    /// calibration statistics.
    ///
    /// The payload is GPTQ's: the rounding of each weight is chosen to
    /// minimize the *output* error of the projection, given the statistics of
    /// its input. Nothing is rounded twice — the bytes that come out of the
    /// solver are the bytes that go to the card.
    ///
    /// Returns the number of projections that were replaced. A projection
    /// without usable statistics (an attention kind this path does not
    /// capture, say) is left alone, and keeps whatever width it had.
    pub fn quantize_dense_gptq(&mut self, calib: &calib::Collector) -> usize {
        let group = self.dense_group();
        let mut n = 0;
        for i in 0..self.layers.len() {
            n += self.quantize_layer_gptq(i, calib, group);
        }
        n += self.quantize_head_gptq(calib, group);
        n
    }

    /// The group size the dense half's own solve uses.
    ///
    /// The experts keep the checkpoint's group size, but the dense weights are
    /// solved here, and a smaller group means a finer scale per weight (and
    /// more scales: one f32 per group, so a group of 32 costs a bit per weight
    /// instead of a bit per four).
    pub fn dense_group(&self) -> usize {
        std::env::var("WEAVER_DENSE_GROUP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|g| *g > 0 && g.is_power_of_two())
            .unwrap_or(weaver_pager::q4::DEFAULT_GROUP)
    }

    /// Solve ONE layer's projections against the calibration statistics.
    ///
    /// Split out from [`Model::quantize_dense_gptq`] so the sequential path
    /// can solve a layer and then re-run the forward with that layer
    /// quantized, which is what makes the *next* layer's statistics the ones
    /// it will actually see at run time. See `crates/weaver-engine/src/calib_seq.rs`.
    ///
    /// The statistics for layer `i` are taken from the collector; a
    /// projection without usable statistics is left alone.
    pub fn quantize_layer_gptq(
        &mut self,
        i: usize,
        calib: &calib::Collector,
        group: usize,
    ) -> usize {
        let hidden = self.cfg.hidden;
        let mut n = 0;
        let layer = &mut self.layers[i];
        match &mut layer.attn {
                Attn::Gqa(g) => {
                    let h = calib.take(Role::AttnIn, i);
                    let qd = g.q.len() / hidden;
                    let kd = g.k.len() / hidden;
                    n += solve("q_proj", &mut g.q, qd, hidden, group, h.as_ref());
                    n += solve("k_proj", &mut g.k, kd, hidden, group, h.as_ref());
                    n += solve("v_proj", &mut g.v, kd, hidden, group, h.as_ref());
                    let ho = calib.take(Role::AttnOut, i);
                    let od = g.o.len() / hidden;
                    n += solve("o_proj", &mut g.o, hidden, od, group, ho.as_ref());
                }
                Attn::Gdn(d) => {
                    let h = calib.take(Role::AttnIn, i);
                    let qd = d.in_qkv.len() / hidden;
                    let zd = d.in_z.len() / hidden;
                    n += solve("in_proj_qkv", &mut d.in_qkv, qd, hidden, group, h.as_ref());
                    n += solve("in_proj_z", &mut d.in_z, zd, hidden, group, h.as_ref());
                    let ho = calib.take(Role::AttnOut, i);
                    let od = d.out_proj.len() / hidden;
                    n += solve("out_proj", &mut d.out_proj, hidden, od, group, ho.as_ref());
                }
                // MLA's low-rank pair is not a plain row-major projection.
                Attn::Mla(_) => {}
            }
            match &mut layer.mlp {
                Mlp::Dense(d) => {
                    let h = calib.take(Role::MlpIn, i);
                    let inter = d.gate.len() / hidden;
                    n += solve("gate_proj", &mut d.gate, inter, hidden, group, h.as_ref());
                    n += solve("up_proj", &mut d.up, inter, hidden, group, h.as_ref());
                    let hd = calib.take(Role::MlpDown, i);
                    n += solve("down_proj", &mut d.down, hidden, inter, group, hd.as_ref());
                }
                Mlp::Moe(p) => {
                    if let Some(s) = &mut p.shared {
                        let h = calib.take(Role::MlpIn, i);
                        let inter = s.gate.len() / hidden;
                        n += solve("shared.gate_proj", &mut s.gate, inter, hidden, group, h.as_ref());
                        n += solve("shared.up_proj", &mut s.up, inter, hidden, group, h.as_ref());
                        let hd = calib.take(Role::MlpDown, i);
                        n += solve("shared.down_proj", &mut s.down, hidden, inter, group, hd.as_ref());
                    }
                }
            }
        n
    }

    /// Solve the head against the calibration statistics.
    ///
    /// A tied table is the lookup *and* the projection, so the payload goes to
    /// `lm_head` and the table stays at full width for the lookup: the two are
    /// different jobs and only one of them is a projection.
    ///
    /// `WEAVER_HEAD_BITS=0` leaves the head at full width, which is what the
    /// quality gate compares against: the head is the largest tensor in a
    /// small model, and the anchor (GPTQ) left it in f32.
    pub fn quantize_head_gptq(&mut self, calib: &calib::Collector, group: usize) -> usize {
        let hidden = self.cfg.hidden;
        let mut n = 0;
        let head_bits = std::env::var("WEAVER_HEAD_BITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        if head_bits == 0 {
            return n;
        }
        let hh = calib.take(Role::Head, 0);
        let rows = self.cfg.vocab;
        if self.tied {
            if let Some(w) = solve_payload("lm_head", &self.embed, rows, hidden, group, hh.as_ref()) {
                self.lm_head = w;
                n += 1;
            }
        } else {
            n += solve("lm_head", &mut self.lm_head, rows, hidden, group, hh.as_ref());
        }
        n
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
            // The input of `q_proj`, `k_proj` and `v_proj`: the calibration
            // statistics of the attention's input.
            calib::capture(|s| {
                s.layer(i);
                s.attn_in(&normed, n);
            });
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
            // The input of `gate_proj` and `up_proj`.
            calib::capture(|s| s.mlp_in(&normed, n));
            let s0 = std::time::Instant::now();
            let m = match &layer.mlp {
                Mlp::Dense(d) => {
                    let mut out = vec![0.0f32; n * hidden];
                    let inter = d.down.len() / hidden;
                    // The intermediate is the input of `down_proj`, and the
                    // capture needs it. Without a capture the MLP is the
                    // library's, unchanged.
                    let capturing = calib::capture(|_| true).is_some();
                    if capturing {
                        // The whole batch at once: the statistics are
                        // accumulated per batch, and a capture per row would
                        // mean a thread spawn per row per layer.
                        let mut inter_buf = vec![0.0f32; n * inter];
                        for r in 0..n {
                            let x = &normed[r * hidden..(r + 1) * hidden];
                            let mut g = vec![0.0f32; inter];
                            let mut u = vec![0.0f32; inter];
                            math::matvec_w(&d.gate, inter, hidden, x, None, &mut g);
                            math::matvec_w(&d.up, inter, hidden, x, None, &mut u);
                            for j in 0..inter {
                                inter_buf[r * inter + j] = math::silu(g[j]) * u[j];
                            }
                        }
                        calib::capture(|s| s.mlp_down(&inter_buf, n));
                        for r in 0..n {
                            let mut y = vec![0.0f32; hidden];
                            math::matvec_w(
                                &d.down,
                                hidden,
                                inter,
                                &inter_buf[r * inter..(r + 1) * inter],
                                None,
                                &mut y,
                            );
                            out[r * hidden..(r + 1) * hidden].copy_from_slice(&y);
                        }
                    } else {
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
        // The input of the logits projection.
        calib::capture(|s| s.head_in(&last, 1));
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let head = self.head();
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

/// Whether the solve uses GPTQ's act-order.
///
/// On by default: it is the reference implementation's own setting, and the
/// anchor in `bench/QUALITY.md` was measured with it.
fn act_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_ACT_ORDER").map(|v| v != "0").unwrap_or(true))
}

/// Put a payload into the projection its name names.
///
/// The names are the ones a checkpoint uses: `model.layers.3.self_attn.q_proj`.
fn set_projection(layers: &mut [Layer], prefix: &str, name: &str, w: &W) -> bool {
    let Some(rest) = name.strip_prefix(&format!("{prefix}layers.")) else {
        return false;
    };
    let Some((l, rest)) = rest.split_once('.') else { return false };
    let Ok(layer) = l.parse::<usize>() else { return false };
    if layer >= layers.len() {
        return false;
    }
    let layer = &mut layers[layer];
    let attn_hit = match &mut layer.attn {
        Attn::Gqa(g) => match rest {
            "self_attn.q_proj" => {
                g.q = w.clone();
                true
            }
            "self_attn.k_proj" => {
                g.k = w.clone();
                true
            }
            "self_attn.v_proj" => {
                g.v = w.clone();
                true
            }
            "self_attn.o_proj" => {
                g.o = w.clone();
                true
            }
            _ => false,
        },
        Attn::Gdn(d) => match rest {
            "linear_attn.in_proj_qkv" => {
                d.in_qkv = w.clone();
                true
            }
            "linear_attn.out_proj" => {
                d.out_proj = w.clone();
                true
            }
            _ => false,
        },
        Attn::Mla(_) => false,
    };
    if attn_hit {
        return true;
    }
    match &mut layer.mlp {
        Mlp::Dense(d) => match rest {
            "mlp.gate_proj" => d.gate = w.clone(),
            "mlp.up_proj" => d.up = w.clone(),
            "mlp.down_proj" => d.down = w.clone(),
            _ => return false,
        },
        Mlp::Moe(p) => {
            let Some(s) = &mut p.shared else { return false };
            match rest {
                "mlp.shared_expert.gate_proj" => s.gate = w.clone(),
                "mlp.shared_expert.up_proj" => s.up = w.clone(),
                "mlp.shared_expert.down_proj" => s.down = w.clone(),
                _ => return false,
            }
        }
    }
    true
}

/// Solve one projection against its Hessian and replace it with the payload.
///
/// Returns 1 when the projection was replaced, 0 when it was left alone —
/// which happens when there are no statistics for it, when they describe a
/// different width, or when the factorisation failed.
fn solve(
    name: &str,
    w: &mut W,
    rows: usize,
    cols: usize,
    group: usize,
    h: Option<&gptq_solve::Hessian>,
) -> usize {
    match solve_payload(name, w, rows, cols, group, h) {
        Some(nw) => {
            *w = nw;
            1
        }
        None => 0,
    }
}

/// The payload for one projection, if it can be solved.
fn solve_payload(
    name: &str,
    w: &W,
    rows: usize,
    cols: usize,
    group: usize,
    h: Option<&gptq_solve::Hessian>,
) -> Option<W> {
    let h = h?;
    if h.n != cols || h.samples == 0 {
        return None;
    }
    if matches!(w, W::Q4(_)) {
        // Already quantized: the payload it carries is the one to keep.
        return None;
    }
    if w.len() != rows * cols || rows == 0 || cols == 0 {
        return None;
    }
    if cols % 2 != 0 || group == 0 || cols % group != 0 {
        return None;
    }
    let wf = w.f32_copy();
    // Act-order: the columns are quantized in the order of how much the layer's
    // output depends on them, so the important ones are quantized first and
    // their errors are pushed into the unimportant ones. The groups are formed
    // over that order too, which collects the outlier columns together instead
    // of spreading one outlier over every group.
    //
    // The payload's columns are in that order, so the engine puts the input in
    // the same order when it multiplies it: the dot product is the same dot
    // product with the columns relabelled.
    let perm = if act_order() { gptq_solve::act_order(h) } else { Vec::new() };
    let permuted = if perm.is_empty() {
        None
    } else {
        Some(gptq_solve::permute_hessian(h, &perm))
    };
    let href = permuted.as_ref().unwrap_or(h);
    // The damping is what makes the factorisation possible at all: a
    // projection whose input the calibration barely moved has a singular
    // Hessian. If the first attempt still fails, the damping is raised: a
    // weaker compensation is better than no compensation.
    let mut m = None;
    for k in 0..4 {
        let damp = gptq_solve::damp() * 10f64.powi(k);
        match href.inverse_hessian(damp) {
            Some(m_) => {
                m = Some(m_);
                break;
            }
            None => continue,
        }
    }
    let m = match m {
        Some(m) => m,
        None => {
            // Loud, because a silent failure here means the dense half quietly
            // falls back to round-to-nearest.
            eprintln!("  {name}: the factorisation failed; left at its current width");
            return None;
        }
    };
    let p = gptq_solve::quantize(&wf, rows, cols, group, &m, &perm);
    // What the solver is worth, measured the way a perplexity sees it: the
    // error of the layer's *output* against the calibration data, against the
    // same number for round-to-nearest over the same groups.
    if std::env::var("WEAVER_QUIET").is_err() {
        let rtn = gptq_solve::rtn_payload(&wf, rows, cols, group, &perm);
        let a = gptq_solve::output_error(&wf, &p, h, 32);
        let b = gptq_solve::output_error(&wf, &rtn, h, 32);
        if b > 0.0 {
            gptq_solve::record_ratio(a / b);
            if std::env::var("WEAVER_CALIB_DEBUG").is_ok() {
                eprintln!("    {name}: output error {a:.6e} vs rtn {b:.6e}  ratio {:.3}", a / b);
            }
        }
    }
    gptq_solve::count_solved();
    Some(W::Q4(Q4Weight::with_perm(p.q, p.s, rows, cols, group, p.perm)))
}

/// Load the 4-bit payload of a projection, if the checkpoint ships one.
///
/// A GPTQ checkpoint stores `qweight` and `scales` where a plain checkpoint
/// stores `weight`. The payload is carried across unchanged: the nibbles are
/// the ones the checkpoint's author chose, and they are read in the pager's
/// layout — the same encoding, transposed.
fn load_payload(sh: &Shards, stem: &str, rows: usize, cols: usize) -> Option<W> {
    let qw = format!("{stem}.qweight");
    if !sh.has(&qw) {
        return None;
    }
    let q = sh.get_i32(&qw).ok()?;
    let s = sh.get(&format!("{stem}.scales")).ok()?;
    if rows == 0 || cols == 0 || cols % 8 != 0 {
        return None;
    }
    if q.len() != (cols / 8) * rows {
        return None;
    }
    let ng = s.len() / rows;
    if ng == 0 || ng * rows != s.len() {
        return None;
    }
    let group = cols / ng;
    if group * ng != cols || !group.is_power_of_two() {
        return None;
    }
    let mut nib = vec![0u8; rows * cols / 2];
    let mut sc = vec![0.0f32; rows * ng];
    crate::gptq::repack(&q, &s, rows, cols, &mut nib, &mut sc);
    Some(W::Q4(Q4Weight::new(nib, sc, rows, cols, group)))
}

/// Replace a layer's projections with the payloads the checkpoint ships.
fn apply_payloads(sh: &Shards, cfg: &ArchConfig, i: usize, layer: &mut Layer) {
    let pre = format!("{}layers.{i}.", sh.prefix());
    let hidden = cfg.hidden;
    match &mut layer.attn {
        Attn::Gqa(g) => {
            let qd = g.q.len() / hidden;
            let kd = g.k.len() / hidden;
            let od = g.o.len() / hidden;
            if let Some(w) = load_payload(sh, &format!("{pre}self_attn.q_proj"), qd, hidden) {
                g.q = w;
            }
            if let Some(w) = load_payload(sh, &format!("{pre}self_attn.k_proj"), kd, hidden) {
                g.k = w;
            }
            if let Some(w) = load_payload(sh, &format!("{pre}self_attn.v_proj"), kd, hidden) {
                g.v = w;
            }
            if let Some(w) = load_payload(sh, &format!("{pre}self_attn.o_proj"), hidden, od) {
                g.o = w;
            }
        }
        Attn::Gdn(d) => {
            let qd = d.in_qkv.len() / hidden;
            let od = d.out_proj.len() / hidden;
            if let Some(w) = load_payload(sh, &format!("{pre}linear_attn.in_proj_qkv"), qd, hidden) {
                d.in_qkv = w;
            }
            if let Some(w) = load_payload(sh, &format!("{pre}linear_attn.out_proj"), hidden, od) {
                d.out_proj = w;
            }
        }
        Attn::Mla(_) => {}
    }
    match &mut layer.mlp {
        Mlp::Dense(d) => {
            let inter = d.gate.len() / hidden;
            if let Some(w) = load_payload(sh, &format!("{pre}mlp.gate_proj"), inter, hidden) {
                d.gate = w;
            }
            if let Some(w) = load_payload(sh, &format!("{pre}mlp.up_proj"), inter, hidden) {
                d.up = w;
            }
            if let Some(w) = load_payload(sh, &format!("{pre}mlp.down_proj"), hidden, inter) {
                d.down = w;
            }
        }
        Mlp::Moe(p) => {
            if let Some(s) = &mut p.shared {
                let inter = s.gate.len() / hidden;
                if let Some(w) = load_payload(sh, &format!("{pre}mlp.shared_expert.gate_proj"), inter, hidden) {
                    s.gate = w;
                }
                if let Some(w) = load_payload(sh, &format!("{pre}mlp.shared_expert.up_proj"), inter, hidden) {
                    s.up = w;
                }
                if let Some(w) = load_payload(sh, &format!("{pre}mlp.shared_expert.down_proj"), hidden, inter) {
                    s.down = w;
                }
            }
        }
    }
}
