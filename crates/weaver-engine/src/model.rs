//! The decoder stack: prefill and decode are the same code path.
//!
//! `forward(&[t])` is a decode step and `forward(&[t0..tn])` is a prefill; the
//! only difference is how many rows go through at once. That is deliberate —
//! it makes "incremental decode matches batched prefill" a real numerical
//! assertion rather than a tautology, and it is the test that catches RoPE
//! position, cache layout and mask bugs.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::attn::{Attn, KvBuf, KvCache};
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
    /// Empty when the model carries its residual as hyper-connection streams.
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub attn: Attn,
    pub mlp: Mlp,
    /// The streams' connections into this layer's attention and MLP.
    pub hyper: Option<Box<LayerHyper>>,
    /// Hashed n-gram embeddings added to the streams before this layer.
    pub ple: Option<Box<crate::blocks::ple::Ple>>,
    /// A depth-mixture model's mixture queries, norms, output convolutions and
    /// loop controllers for this layer.
    pub depth: Option<Box<crate::depth::LayerDepth>>,
}

/// What a hyper-connection model carries beyond its layers: the reduce of the
/// streams before the head, and the hashed n-gram block's table and state.
pub struct Streams {
    pub out: crate::blocks::hyper::Hyper,
    /// The GGUF holding `per_layer_token_embd.weight` (the n-gram table).
    pub table: Option<weaver_model::gguf::Gguf>,
    pub ple_state: crate::blocks::ple::PleState,
    /// The two previous token ids, for the n-gram hash.
    pub prev: [u32; 2],
    /// The id n-gram windows reset on.
    pub ple_eos: u32,
}

impl Streams {
    fn load(dir: &Path, sh: &Shards, cfg: &ArchConfig, layers: &mut [Layer]) -> io::Result<Streams> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        let out = weights::load_hyper(sh, cfg, &format!("{}hyper_connection_mixer", sh.prefix()), false)?;
        let (mut table, mut ple_eos) = (None, 0);
        if let Some(l) = cfg.ple_layer {
            // The n-gram geometry (hash multipliers, per-head primes, offsets)
            // is metadata of the GGUF that carries the table.
            let dir = &crate::qwen4::source_dir(dir).unwrap_or_else(|| dir.to_path_buf());
            let q = crate::qwen4::Config::from_dir(dir)
                .map_err(bad)?
                .ok_or_else(|| bad(format!("{}: n-gram embeddings need the qwen4exp GGUF metadata", dir.display())))?;
            let spec = q.ngram_spec();
            ple_eos = spec.ple_eos;
            let ple = weights::load_ple(sh, cfg, l, spec)?;
            layers.get_mut(l).ok_or_else(|| bad(format!("ple layer {l} is past the stack")))?.ple = Some(Box::new(ple));
            let main = crate::qwen4::gguf_path(dir).ok_or_else(|| bad(format!("{}: no GGUF for the n-gram table", dir.display())))?;
            let g = weaver_model::gguf::Gguf::open(&main)?;
            table = Some(if g.tensor("per_layer_token_embd.weight").is_some() {
                g
            } else {
                let p = crate::qwen4::ngram_file(dir, &main, &g)
                    .map_err(bad)?
                    .ok_or_else(|| bad(crate::qwen4::ngram_missing(dir, &main, &g)))?;
                weaver_model::gguf::Gguf::open(&p)?
            });
        }
        Ok(Streams { out, table, ple_state: crate::blocks::ple::PleState::new(), prev: [ple_eos; 2], ple_eos })
    }

    fn reset(&mut self) {
        self.ple_state = crate::blocks::ple::PleState::new();
        self.prev = [self.ple_eos; 2];
    }
}

/// A layer's hyper-connections (`docs/design/unified-engine.md`, residual
/// topology): one before the attention, one before the MLP.
pub struct LayerHyper {
    pub attn: crate::blocks::hyper::Hyper,
    pub mlp: crate::blocks::hyper::Hyper,
}

impl Layer {
    pub fn n_params(&self) -> u64 {
        (self.input_norm.len() + self.post_norm.len()) as u64 + self.attn.n_params() + self.mlp.n_params() + self.depth.as_ref().map_or(0, |d| d.n_params())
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
    /// Private because the device-resident decode can hold the only current
    /// copy of the recurrent state: every way in goes through [`Model::cache`],
    /// [`Model::cache_mut`], [`Model::take_cache`] or [`Model::set_cache`],
    /// which bring it home first.
    pub(crate) cache: KvCache,
    pub(crate) dev: crate::devdec::DevDecode,
    /// The last [`Model::verify_rows`] ran on the device, so its rollback is
    /// the device's (no recurrent state crosses the bus).
    vdev: bool,
    /// The layer projections were registered on the card as they loaded and
    /// their host pages released (`WEAVER_SHED_ON_LOAD`), so the whole-model
    /// shed must not read them again.
    shed_on_load: bool,
    /// How many layer projections that pass already registered.
    shed_layers: usize,
    /// Hyper-connection models: the reduce before the head, the n-gram table
    /// and the per-sequence state of the n-gram block. `None` for a plain
    /// residual.
    pub streams: Option<Box<Streams>>,
    /// Depth-mixture models (Inkling): the residual as sealed blocks, the loop,
    /// the head's mixture. `None` for every other residual.
    pub depth: Option<Box<crate::depth::DepthNet>>,
}

/// Move one layer's dense projections to 4 bits on the card and drop their host
/// pages, so a dense half larger than available RAM never exists in full.
///
/// `WEAVER_SHED_ON_LOAD=1` calls this from the loader. The 122B's dense half is
/// 10.6 GB at bf16 and this box has 15 GB, so materializing all 48 layers and
/// then shedding them was OOM-killed. Registration is the same
/// `q4_register[_bf16]` the whole-model shed uses, so the device layout and the
/// arithmetic are identical; only the timing changes.
fn shed_layer_to_q4(layer: &Layer, cfg: &ArchConfig) -> usize {
    let hidden = cfg.hidden;
    let n = std::cell::Cell::new(0usize);
    let put = |w: &W, rows: usize, cols: usize| {
        if rows == 0 || cols == 0 || w.len() != rows * cols {
            return;
        }
        let ok = match w {
            W::F32(v) => crate::gpu::q4_register(v, rows, cols),
            W::Bf16(v) => crate::gpu::q4_register_bf16(v, rows, cols),
            W::Q4(q) => q.device().is_some(),
        };
        if ok {
            // The GPU resolves this projection from the q4 map by address, so
            // the virtual range must stay; only the pages go.
            w.release_host_pages();
            n.set(n.get() + 1);
        }
    };
    match &layer.attn {
        Attn::Gqa(g) => {
            let (qd, kd) = (g.q.len() / hidden, g.k.len() / hidden);
            put(&g.q, qd, hidden);
            put(&g.k, kd, hidden);
            put(&g.v, kd, hidden);
            put(&g.o, hidden, g.o.len() / hidden);
        }
        Attn::Gdn(d) => {
            let vd = d.out_proj.len() / hidden;
            put(&d.in_qkv, d.in_qkv.len() / hidden, hidden);
            put(&d.in_z, vd, hidden);
            put(&d.out_proj, hidden, vd);
        }
        Attn::Mla(_) | Attn::Rel(_) => {}
    }
    match &layer.mlp {
        Mlp::Dense(d) => {
            let inter = d.gate.len() / hidden;
            put(&d.gate, inter, hidden);
            put(&d.up, inter, hidden);
            put(&d.down, hidden, inter);
        }
        Mlp::Moe(p) => {
            if crate::gpu::q4_register(&p.gate, cfg.n_experts, hidden) {
                // The router is a few MB; leaving its host copy is cheaper than
                // giving every layer a second release path.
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
    n.get()
}

/// Bytes of the safetensors files directly in `dir`.
pub fn checkpoint_weight_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .filter_map(|e| std::fs::metadata(e.path()).ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0)
}

/// Whether a checkpoint must be registered layer by layer: bf16 weights double
/// when materialized as f32, and that copy does not fit with 1 GiB to spare. A
/// model that fits is loaded whole; shedding it only costs its rounding, and an
/// exported `WEAVER_SHED_ON_LOAD=1` must not make a 0.5B unloadable.
pub fn needs_layer_shed(weights: u64, available: u64) -> bool {
    weights.saturating_mul(2) > available.saturating_sub(1 << 30)
}

/// Whether `dir` is an un-packed quantized (GPTQ) checkpoint. Its experts are
/// `qweight`/`qzeros` tensors this loader does not read; `pack_q4` turns them
/// into the container format. Listing one as a plain checkpoint meant reading
/// tens of gigabytes that could never finish loading.
pub fn is_quantized_source(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let text = text.to_ascii_lowercase();
    text.contains("\"quant_method\"") && text.contains("\"gptq\"")
}

pub struct Loaded {
    pub model: Model,
    pub experts: Option<ResidentExperts>,
    /// Checkpoint tensors nobody asked for. Non-empty is a red flag: it means
    /// the architecture was detected differently from how the file was written.
    pub unused: Vec<String>,
    pub params: u64,
}

/// What a forward pass should produce besides the last position's logits.
///
/// The defaults are the ordinary decode: one row of logits, every layer run.
pub struct ForwardOpts {
    /// Compute the head for every position, not just the last. The speculative
    /// verifier needs one distribution per drafted position, and one pass over
    /// the block is what it gets them for.
    pub all_logits: bool,
    /// Also apply the head to the residual stream at this depth, for the last
    /// position. The shallow exit.
    pub exit_head: Option<usize>,
    /// Stop after this many layers. The layers below run; the rest do not, and
    /// their caches do not move.
    pub stop_layers: Option<usize>,
    /// Also return the residual stream after the last layer that ran, for
    /// every row (before the final norm). A multi-token-prediction head reads
    /// the target's hidden state, so the verifier hands it over.
    pub want_hidden: bool,
    /// Skip the head entirely: `last` and `rows` come back empty. For a stack
    /// whose head lives elsewhere (the MTP module shares the target's).
    pub no_head: bool,
}

impl Default for ForwardOpts {
    fn default() -> Self {
        Self { all_logits: false, exit_head: None, stop_layers: None, want_hidden: false, no_head: false }
    }
}

/// What a forward pass produced.
pub struct ForwardOut {
    /// The logits of the last position.
    pub last: Vec<f32>,
    /// The logits of every position, when they were asked for.
    pub rows: Vec<Vec<f32>>,
    /// The logits from a head applied at an intermediate depth.
    pub exit: Option<Vec<f32>>,
    /// `[n x hidden]`, the residual stream after the last layer, when
    /// [`ForwardOpts::want_hidden`] asked for it; empty otherwise.
    pub hidden: Vec<f32>,
}

/// Whether the device KV mirror for `ctx` tokens at `width` fits under its
/// VRAM ceiling: only then is it worth reserving at that size.
fn width_fits_plan(cfg: &ArchConfig, ctx: usize, width: crate::attn::KvWidth) -> bool {
    crate::budget::mirror_bytes(cfg, ctx, width) <= crate::budget::mirror_cap_bytes()
}

/// Cut a KV buffer to `n` elements, keeping its width.
fn trim(buf: &mut KvBuf, n: usize) {
    buf.truncate(n);
}

/// Default group size for the dense half's own solve.
///
/// Deliberately not `q4::DEFAULT_GROUP` (128): that one is the *expert*
/// container's width, where the scales are part of the bytes streamed per
/// token and a 4-bit blob must stay cheap. The dense half is solved once and
/// lives in RAM/VRAM, so it can afford a finer scale: g32 costs one extra f32
/// per 32 weights (4.5 bits a weight against g128's 4.25). Measured on
/// Qwen2.5-0.5B: 10.0323 PPL at g32 with 64 windows, 10.3891 at g64 with 32
/// windows, 10.6406 for the 0.2.0 g128/32-window recipe; the bar is 10.1535.
/// See `bench/QUALITY.md`.
pub const DENSE_GROUP: usize = 32;

/// How many calibration windows the dense solve uses.
///
/// `WEAVER_CALIB_SAMPLES` overrides. One function for the solve, the payload's
/// cache key and the CLI, so a payload is always filed under the name its
/// reader looks for — the two used to default differently (16 in the solve, 32
/// in the key), which made a default run solve from 16 windows and file the
/// payload under a name that said 32.
pub fn dense_calib_samples() -> usize {
    std::env::var("WEAVER_CALIB_SAMPLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64)
}

/// Where the dense half's solved payload is cached for `model_dir`.
///
/// The recipe is in the name — samples, window, group, act order, damping,
/// scale search, one-shot/sequential, head width — because a different solve is
/// a different payload and the cache must not be reused across one. `bench_ppl`
/// writes this file; `weaver chat`, `serve` and `generate` read it, all through
/// this function so the writer and the readers cannot drift apart.
pub fn dense_payload_cache_path(model_dir: &Path) -> PathBuf {
    let samples = dense_calib_samples();
    let seqlen: usize = std::env::var("WEAVER_CALIB_SEQLEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let group: usize = std::env::var("WEAVER_DENSE_GROUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DENSE_GROUP);
    let act = if std::env::var("WEAVER_ACT_ORDER").map(|v| v == "0").unwrap_or(false) {
        "noact"
    } else {
        "act"
    };
    let damp = std::env::var("WEAVER_DAMP")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(crate::gptq_solve::DAMP);
    let seq = if crate::calib_seq::sequential_requested() {
        "seq"
    } else {
        "oneshot"
    };
    let head = match std::env::var("WEAVER_HEAD_BITS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(0) => "h0",
        _ => "h4",
    };
    let search = if std::env::var("WEAVER_SCALE_SEARCH")
        .map(|v| v != "0")
        .unwrap_or(true)
    {
        "s"
    } else {
        "n"
    };
    model_dir.join(format!(
        "dense_q4-{samples}x{seqlen}g{group}{act}d{damp:.4}{search}{seq}{head}.wvq4"
    ))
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
        let dbg_load = std::env::var_os("WEAVER_DEBUG_LOAD").is_some();
        let phase = std::time::Instant::now();
        let sh = Shards::open_dir(dir)?;
        // A packed dense half carries the 4-bit rounding it would otherwise be
        // given at load time. Use it, and the F32 layer files are never read:
        // 3.4 GB instead of 23 GB on the 122B. `WEAVER_DENSE_Q4=0` still asks
        // for the full-width tensors.
        let mut payload_armed = false;
        if std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false) {
            let payload = dir.join("dense_payload.wvq4");
            if payload.is_file() {
                let n = sh.use_payload(&payload)?;
                payload_armed = true;
                if dbg_load {
                    eprintln!("  dense payload: {n} projections from {}", payload.display());
                }
            }
        }
        if dbg_load {
            eprintln!("  load: shards {:.2}s", phase.elapsed().as_secs_f64());
        }
        let phase = std::time::Instant::now();

        let prefix = sh.prefix().to_string();
        let embed = sh.require_proj(
            &[
                format!("{prefix}embed_tokens.weight"),
                "model.embed_tokens.weight".to_string(),
                "transformer.wte.weight".to_string(),
            ],
            "token embeddings",
        )?;
        let vocab = embed.len() / cfg.hidden;
        if vocab == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "embedding smaller than hidden size"));
        }
        cfg.vocab = vocab;
        let tied = !sh.has("lm_head.weight");
        let mut lm_head = if !tied {
            let w = sh.get_proj("lm_head.weight")?;
            if w.len() != vocab * cfg.hidden {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("lm_head {} elements vs vocab*hidden {}", w.len(), vocab * cfg.hidden),
                ));
            }
            w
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
        if dbg_load {
            eprintln!("  load: embed {:.2}s", phase.elapsed().as_secs_f64());
        }
        let phase = std::time::Instant::now();
        // A hyper-connection model reduces its streams before the head and has
        // no final norm.
        let mut norm = if cfg.hc > 1 {
            Vec::new()
        } else {
            sh.require(&[format!("{prefix}norm.weight"), "model.norm.weight".to_string()], "final norm")?
        };
        if cfg.zero_centered_norm {
            for v in norm.iter_mut() {
                *v += 1.0;
            }
        }
        if cfg.hc <= 1 && norm.len() != cfg.hidden {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("final norm is {} elements, expected hidden={}", norm.len(), cfg.hidden),
            ));
        }

        let any_moe = load_experts && (0..cfg.n_layers).any(|i| cfg.is_moe_layer(i));
        // A dense half too big to materialize (the 122B's is 10.6 GB at bf16 on
        // a 15 GB box) is registered on the card and released as each layer
        // loads. The later whole-model shed skips what this already did.
        // Only with a live card: without one no projection is registered, and
        // claiming the layers were shed would make the later whole-model shed
        // skip weights that never left bf16.
        let shed_on_load = std::env::var("WEAVER_SHED_ON_LOAD")
            .map(|v| v == "1")
            .unwrap_or(false)
            && crate::gpu::init()
            // The switch may be exported globally, and the shed pass releases
            // host pages before the device decoder has been proven. A model
            // whose f32 copy fits is loaded whole, as it always was.
            && needs_layer_shed(
                checkpoint_weight_bytes(dir),
                crate::budget::mem_available_bytes().unwrap_or(0),
            );
        let mut shed_layers = 0;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut expert_layers: Vec<Vec<f32>> = Vec::new();
        for i in 0..cfg.n_layers {
            let mut layer = weights::load_layer(&sh, &cfg, i)?;
            // A checkpoint that ships the dense half at 4 bits keeps its own
            // rounding; use it rather than quantizing again.
            apply_payloads(&sh, &cfg, i, &mut layer);
            if shed_on_load {
                shed_layers += shed_layer_to_q4(&layer, &cfg);
            }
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
        // Only when the loader did not already arm it. Arming replaces each
        // projection from the file as it loads, so reading the file again here
        // was a second 2.7 GB read and a slower load for nothing.
        let payload_file = dir.join("dense_payload.wvq4");
        if !payload_armed && payload_file.exists() {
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
            if std::env::var_os("WEAVER_TUI").is_none() {
                eprintln!("dense: {} payloads from {}", n, payload_file.display());
            }
        }

        if dbg_load {
            eprintln!(
                "  load: layers {:.2}s ({} MiB from shards)",
                phase.elapsed().as_secs_f64(),
                sh.read_bytes() >> 20
            );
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
                if std::env::var_os("WEAVER_TUI").is_none() {
                    eprintln!(
                        "kv: {} context, {} wide (WEAVER_KV_WIDTH)",
                        ctx_hint,
                        w.name()
                    );
                }
                w
            }
            None => match crate::budget::choose_width_dual(
                &cfg,
                ctx_hint,
                &mem,
                // With a card, the width must also leave the device mirror
                // under its VRAM ceiling, or a long context decodes on the host.
                (std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true)
                    && crate::gpu::init())
                .then(crate::budget::mirror_cap_bytes),
            ) {
                Ok(d) => {
                    let w = d.width;
                    if std::env::var_os("WEAVER_TUI").is_none() {
                        eprintln!(
                            "kv: {} context, {} wide ({} host, {} resident, {} free; mirror {}{})",
                            ctx_hint,
                            w.name(),
                            crate::budget::human_bytes(
                                crate::budget::KvGeometry::of(&cfg).kv_bytes(ctx_hint, w)
                            ),
                            crate::budget::human_bytes(resident),
                            crate::budget::human_bytes(mem.available_bytes),
                            crate::budget::human_bytes(d.mirror_bytes),
                            if d.mirror_fits { "" } else { ", over the VRAM ceiling: host scan" },
                        );
                    }
                    w
                }
                Err(e) => return Err(io::Error::new(io::ErrorKind::Other, e.to_string())),
            },
        };

        // The device KV mirror is sized for the planned context on first use,
        // and the expert cache is sized after this with the mirror subtracted
        // (`budget::expert_vram_bytes`), so neither starves the other.
        if width_fits_plan(&cfg, ctx_hint, width) {
            crate::gpu::kv_plan(ctx_hint);
        }

        let streams = if cfg.hc > 1 {
            Some(Box::new(Streams::load(dir, &sh, &cfg, &mut layers)?))
        } else {
            None
        };
        Ok(Loaded {
            model: Model {
                cache: KvCache::new_with_width(cfg.n_layers, 0, width),
                dev: Default::default(),
                vdev: false,
                shed_on_load,
                shed_layers,
                cfg,
                prefix: prefix.clone(),
                embed,
                layers,
                norm,
                lm_head,
                tied,
                streams,
                depth: None,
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
        // A projection that `WEAVER_DENSE_Q4` is about to register at 4 bits is
        // not mirrored at bf16 first. The mirror would hold the whole dense half
        // on the card and then be freed, so on a dense half larger than the card
        // (a 100B-class model) the upload fills VRAM and the 4-bit copy has
        // nowhere to go. Skipping it costs nothing: the host weights are what
        // the registration reads.
        let q4_direct = std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false)
            && std::env::var("WEAVER_DENSE_UPLOAD").map_or(true, |v| v == "0");
        let head_bits = std::env::var("WEAVER_HEAD_BITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        // Only the projections `shed_dense_to_q4` registers are skipped. The
        // ones it leaves at full width (MLA's low-rank pair, GDN's `in_b`/`in_a`,
        // a head kept at `WEAVER_HEAD_BITS=0`) still need their bf16 mirror, or
        // the device engine refuses the model.
        let proj = |w: &W| {
            if !q4_direct {
                up(w);
            }
        };
        let head = |w: &W| {
            if !q4_direct || head_bits != 4 {
                up(w);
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
            head(&self.embed);
        }
        if !self.tied {
            head(&self.lm_head);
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
                    proj(&g.q);
                    proj(&g.k);
                    proj(&g.v);
                    proj(&g.o);
                    if let Some(ix) = &g.indexer {
                        proj(&ix.q_proj);
                        proj(&ix.k_proj);
                    }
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
                    proj(&d.in_qkv);
                    proj(&d.in_z);
                    up(&d.in_b);
                    up(&d.in_a);
                    proj(&d.out_proj);
                    // conv taps, A_log, dt_bias and the gated norm are read
                    // host-side per token; they stay where they are.
                }
                Attn::Rel(r) => {
                    for w in [&r.wq, &r.wk, &r.wv, &r.wr, &r.wg, &r.ws, &r.wo] {
                        proj(w);
                    }
                    for c in [&r.kconv, &r.vconv] {
                        if let Some((p, _)) = &c.dynamic {
                            proj(p);
                        }
                    }
                }
            }
            match &l.mlp {
                Mlp::Dense(d) => {
                    proj(&d.gate);
                    proj(&d.up);
                    proj(&d.down);
                }
                Mlp::Moe(p) => {
                    upv(&p.gate);
                    if let Some(s) = &p.shared {
                        proj(&s.gate);
                        proj(&s.up);
                        proj(&s.down);
                    }
                }
            }
            if let Some(hy) = &l.hyper {
                for c in [&hy.attn, &hy.mlp] {
                    proj(&c.down);
                    proj(&c.up);
                }
            }
            if let Some(p) = &l.ple {
                proj(&p.key);
                proj(&p.value);
            }
        }
        if let Some(s) = &self.streams {
            proj(&s.out.down);
            proj(&s.out.up);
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
/// Reserve every GQA layer's device KV mirror at the planned context
    /// (`gpu::kv_plan`), now: call it after the dense half is on the card and
    /// before the expert cache is sized, so the mirror is never the allocation
    /// that finds the card full. Returns the bytes reserved (0 with no plan, no
    /// card, or a mirror over its VRAM ceiling).
    pub fn reserve_kv_mirrors(&self) -> usize {
        let plan = crate::gpu::kv_plan_tokens();
        if plan == 0 {
            return 0;
        }
        let width = self.cache.width();
        let (nkv, hd) = (self.cfg.n_kv_heads, self.cfg.head_dim);
        let mut bytes = 0;
        for l in &self.layers {
            if let Attn::Gqa(g) = &l.attn {
                let key = g as *const crate::attn::Gqa as usize;
                if crate::gpu::kv_reserve(key, nkv, hd, width, plan) {
                    bytes += crate::gpu::mirror_bytes(width, plan, nkv, hd);
                }
            }
        }
        bytes
    }

    pub fn shed_dense_to_q4(&mut self) -> (usize, usize) {
        let before = crate::gpu::resident_bytes();
        let hidden = self.cfg.hidden;
        // Layers registered while loading are already done; count them so the
        // caller's report is the whole dense half, not just the head.
        let n = std::cell::Cell::new(self.shed_layers);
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
        // the payload is what the logits projection uses — and it goes to the
        // card below, so tied checkpoints do not run their logits on the host.
        let head_separate = !self.lm_head.is_empty();
        if head_bits == 4 {
            if head_separate || !self.tied {
                // A payload head goes to the card like any other projection, so
                // tied checkpoints run their logits there too. The embedding
                // table stays at full width either way: it is only the lookup.
                put(&self.lm_head, self.cfg.vocab, hidden);
            } else {
                put(&self.embed, self.cfg.vocab, hidden);
            }
        }
        if !self.shed_on_load {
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
                Attn::Mla(_) | Attn::Rel(_) => {}
                Attn::Gqa(g) => {
                let (qd, kd) = (g.q.len() / hidden, g.k.len() / hidden);
                put(&g.q, qd, hidden);
                put(&g.k, kd, hidden);
                put(&g.v, kd, hidden);
                // o_proj's own width, not q's: a gated layer's q rows carry the
                // gate too (`[q | gate]` per head), so q is twice as wide as
                // o's input, and sizing o from q made `put` see a length
                // mismatch and quietly leave o_proj at full width.
                put(&g.o, hidden, g.o.len() / hidden);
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
        }
        // Hyper-connection and n-gram projections. Measured on Qwen4 (400 decode
        // tokens, teacher-forced): the mix-in/inject matrix takes 4 bits for free
        // (NLL 1.608 vs 1.634 all-bf16), the `up` matrix does not (2.30 with it at
        // 4 bits: its output is a per-element sigmoid gate on every block's
        // input). So `up` stays at full width by default. `WEAVER_HC_BITS`:
        // `4` both at 4 bits, `16` both full, `d16` only `down` full.
        let hc_bits = std::env::var("WEAVER_HC_BITS").unwrap_or_default();
        let (down_q4, up_q4) = match hc_bits.as_str() {
            "16" => (false, false),
            "d16" => (false, true),
            "4" => (true, true),
            _ => (true, false),
        };
        let width = self.cfg.hc * hidden;
        let wide = |w: &W| match w {
            W::F32(v) => crate::gpu::upload_bf16(v),
            W::Bf16(v) => crate::gpu::upload_bf16_raw(v),
            W::Q4(q) => q.device().is_some(),
        };
        let conn = |c: &crate::blocks::hyper::Hyper| {
            if down_q4 {
                put(&c.down, c.low + c.inject, width);
            } else if wide(&c.down) {
                n.set(n.get() + 1);
            }
            if up_q4 {
                put(&c.up, width, c.low);
            } else if wide(&c.up) {
                n.set(n.get() + 1);
            }
        };
        for l in &self.layers {
            // The selector's projections stay at full width: a rounding that
            // reorders block scores changes which tokens attention reads.
            if let Attn::Gqa(g) = &l.attn {
                if let Some(ix) = &g.indexer {
                    if wide(&ix.q_proj) && wide(&ix.k_proj) {
                        n.set(n.get() + 2);
                    }
                }
            }
            if let Some(hy) = &l.hyper {
                conn(&hy.attn);
                conn(&hy.mlp);
            }
            if let Some(p) = &l.ple {
                put(&p.key, width, hidden);
                put(&p.value, hidden, hidden);
            }
        }
        if let Some(st) = &self.streams {
            conn(&st.out);
        }
        (n.get(), before)
    }

    /// Drop host pages of the dense projections once their 4-bit device copies
    /// are registered. The GPU path resolves those copies from the allocation's
    /// address, so the virtual range must stay, but the bytes are dead. The
    /// embedding and logits head stay: the token lookup reads them on the host.
    ///
    /// This is how the RAM the dense half occupied becomes expert-cache slots.
    /// Returns the bytes released.
    pub fn release_host_pages(&self) -> u64 {
        let mut freed = 0u64;
        let mut rel = |w: &W| freed += w.release_host_pages();
        for l in &self.layers {
            match &l.attn {
                Attn::Gqa(g) => {
                    rel(&g.q);
                    rel(&g.k);
                    rel(&g.v);
                    rel(&g.o);
                }
                Attn::Gdn(d) => {
                    rel(&d.in_qkv);
                    rel(&d.in_z);
                    rel(&d.out_proj);
                }
                Attn::Rel(_) => {}
                Attn::Mla(m) => {
                    rel(&m.q_a);
                    rel(&m.q_b);
                    rel(&m.kv_a);
                    rel(&m.kv_b);
                    rel(&m.o);
                }
            }
            match &l.mlp {
                Mlp::Dense(d) => {
                    rel(&d.gate);
                    rel(&d.up);
                    rel(&d.down);
                }
                Mlp::Moe(p) => {
                    if let Some(s) = &p.shared {
                        rel(&s.gate);
                        rel(&s.up);
                        rel(&s.down);
                    }
                }
            }
        }
        // An untied head is a projection like any other: its device copy is
        // registered and the host never reads it (only the token lookup reads
        // `embed`). 258 MiB on the 35B at 4 bits. Only a 4-bit head: that
        // release checks its device copy exists; a wide one's does not.
        if !self.tied && matches!(self.lm_head, W::Q4(_)) {
            rel(&self.lm_head);
        }
        freed
    }

    /// Make the host token table file-backed (see [`W::map_bf16_from_cache`]):
    /// the 35B's untied table is 0.95 GiB of anonymous memory read one row per
    /// token, and as page cache the kernel can take it back. The cache file is
    /// `embed_bf16.cache` in `dir` (the dense dir). `WEAVER_EMBED_MAP=0` turns it
    /// off. Returns the bytes that are no longer anonymous.
    pub fn map_embed_from_cache(&self, dir: &std::path::Path) -> u64 {
        if self.tied || std::env::var("WEAVER_EMBED_MAP").map(|v| v == "0").unwrap_or(false) {
            return 0;
        }
        self.embed.map_bf16_from_cache(&dir.join("embed_bf16.cache"))
    }

    /// Whether the dense half already carries a 4-bit payload.
    ///
    /// A GPTQ checkpoint (or a directory packed from one) ships its own
    /// rounding, and there is nothing to solve: re-solving it would throw away
    /// the rounding the checkpoint's author paid for.
    pub fn dense_is_quantized(&self) -> bool {
        // A *payload* head, not any untied head: an untied checkpoint's
        // `lm_head` is a normal f32 tensor, and treating it as a payload made
        // every untied model look already-solved (so `bench_ppl` refused to
        // solve it and the CLI never looked for a cached payload).
        let q4 = |w: &W| matches!(w, W::Q4(_));
        if q4(&self.embed) || q4(&self.lm_head) {
            return true;
        }
        self.layers.iter().any(|l| {
            let attn = match &l.attn {
                Attn::Gqa(g) => q4(&g.q) || q4(&g.k) || q4(&g.v) || q4(&g.o),
                Attn::Gdn(d) => q4(&d.in_qkv) || q4(&d.in_z) || q4(&d.out_proj),
                Attn::Rel(r) => q4(&r.wq),
                Attn::Mla(m) => q4(&m.q_a) || q4(&m.q_b) || q4(&m.kv_a) || q4(&m.kv_b) || q4(&m.o),
            };
            let mlp = match &l.mlp {
                Mlp::Dense(d) => q4(&d.gate) || q4(&d.up) || q4(&d.down),
                Mlp::Moe(p) => p
                    .shared
                    .as_ref()
                    .is_some_and(|s| q4(&s.gate) || q4(&s.up) || q4(&s.down)),
            };
            attn || mlp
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
                Attn::Mla(_) | Attn::Rel(_) => {}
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

    /// Device bytes held by 4-bit dense payloads.
    ///
    /// These allocations are owned by their [`Q4Weight`], not by the global
    /// mirror map, so `gpu::resident_bytes()` does not count them. A caller
    /// reporting VRAM adds this to that number.
    pub fn dense_payload_device_bytes(&self) -> usize {
        let mut n = 0;
        // `dense_projections` includes the logits projection, so this counts
        // every payload once.
        for (_, w, _, _) in self.dense_projections() {
            if let W::Q4(q) = w {
                n += q.device_bytes();
            }
        }
        n
    }

    /// Load the dense half's solved payload for a plain checkpoint, if there is
    /// one.
    ///
    /// `explicit` (or `WEAVER_DENSE_PAYLOAD`) names a payload directly — the
    /// only way to use a recipe other than the current default. Otherwise the
    /// default recipe's cache file, the one `bench_ppl` writes, is used. A
    /// checkpoint that already carries its own payload is left alone: its
    /// author's rounding is better than anything solved here.
    pub fn load_solved_dense_payload(
        &mut self,
        model_dir: &Path,
        explicit: Option<&Path>,
    ) -> io::Result<Option<(PathBuf, usize)>> {
        if self.dense_is_quantized() {
            return Ok(None);
        }
        let env_path = std::env::var_os("WEAVER_DENSE_PAYLOAD")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from);
        let (path, named) = match (explicit, env_path) {
            (Some(p), _) => (p.to_path_buf(), true),
            (None, Some(p)) => (p, true),
            (None, None) => (dense_payload_cache_path(model_dir), false),
        };
        if !path.is_file() {
            if named {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("no dense payload at {}", path.display()),
                ));
            }
            return Ok(None);
        }
        let n = self.load_dense_payloads(&path)?;
        Ok(Some((path, n)))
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
            .unwrap_or(crate::model::DENSE_GROUP)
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
                Attn::Mla(_) | Attn::Rel(_) => {}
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

    /// Whether this model's whole conversation state is its KV cache, so it
    /// can be parked (`kvtier`) and restored. A stream model also carries its
    /// n-gram history and the selector's pooled keys, which the record format
    /// does not hold.
    pub fn can_park(&self) -> bool {
        self.streams.is_none()
    }

    pub fn reset(&mut self) {
        // Nothing of the old conversation survives, so nothing comes home.
        self.dev.discard();
        self.cache.reset();
        if let Some(s) = self.streams.as_mut() {
            s.reset();
        }
    }

    /// Build the device-resident decode's engine now (see
    /// [`crate::devdec::DevDecode::prepare`]). Call after the weights are on the
    /// card and before sizing the expert cache. False when it cannot run here.
    pub fn prepare_device_decode(&mut self) -> bool {
        let head = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
        let parts = crate::devdec::Parts {
            cfg: &self.cfg,
            layers: &self.layers,
            embed: &self.embed,
            head,
            norm: &self.norm,
            cache: &mut self.cache,
            streams: self.streams.as_deref_mut(),
            depth: self.depth.as_deref(),
        };
        self.dev.prepare(parts)
    }

    /// Allow (the default) or forbid the device-resident decode for this model.
    /// Forbidding it brings the recurrent state home first.
    pub fn set_device_decode(&mut self, on: bool) {
        if !on {
            self.dev.sync_host(&mut self.cache);
            self.dev.invalidate();
        }
        self.dev.set_enabled(on);
    }

    /// The KV cache, with the recurrent state brought home from the device if
    /// decode left it there.
    pub fn cache(&mut self) -> &KvCache {
        self.dev.sync_host(&mut self.cache);
        &self.cache
    }

    /// The KV cache, for a caller that may change it. The device's copy of the
    /// recurrent state is dropped: the next decode re-reads the host's.
    pub fn cache_mut(&mut self) -> &mut KvCache {
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        &mut self.cache
    }

    /// Take the cache out (parking a conversation), leaving an empty one at the
    /// same width.
    pub fn take_cache(&mut self) -> KvCache {
        let n = self.cache.layers.len();
        let w = self.cache.width();
        std::mem::replace(self.cache_mut(), KvCache::new_with_width(n, 0, w))
    }

    /// Install a cache (resuming a conversation).
    pub fn set_cache(&mut self, cache: KvCache) {
        self.dev.discard();
        self.cache = cache;
    }

    /// Positions in the cache, without bringing anything home: the length is
    /// the host's even while decode holds the recurrent state.
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// The width the cache is stored at.
    pub fn cache_width(&self) -> crate::attn::KvWidth {
        self.cache.width()
    }

    /// Run `tokens` through the stack and return the logits of the **last**
    /// token. The KV cache holds every token passed so far, so successive calls
    /// are a prefill followed by decode steps.
    ///
    /// A long prompt runs in chunks of [`prefill_chunk`] tokens. The result is
    /// the same (attention is causal, and every chunk sees the cache the
    /// previous ones wrote), but the activations a chunk holds are bounded by
    /// the chunk rather than by the prompt, which at 120k tokens is the
    /// difference between ~1 GiB and ~15 GiB of host memory. Within a chunk each
    /// expert a layer needs is read once and runs over all of its rows.
    pub fn forward(&mut self, tokens: &[u32], experts: &mut dyn ExpertSource) -> Vec<f32> {
        // A depth-mixture model groups its own prompt (layer-major on the card).
        let chunk = if self.depth.is_some() { usize::MAX } else { prefill_chunk() };
        let last = if tokens.len() <= chunk {
            self.forward_impl(tokens, experts, None).last
        } else {
            let mut last = Vec::new();
            // `WEAVER_PREFILL_PROGRESS=1`: a line per chunk, for prompts long
            // enough that the only other sign of life is the fan.
            let progress = std::env::var_os("WEAVER_PREFILL_PROGRESS").is_some();
            let t0 = std::time::Instant::now();
            let mut done = 0usize;
            for c in tokens.chunks(chunk) {
                last = self.forward_impl(c, experts, None).last;
                done += c.len();
                if progress {
                    let secs = t0.elapsed().as_secs_f64();
                    eprintln!(
                        "  prefill: {done}/{} tokens, {secs:.0} s, {:.0} tok/s",
                        tokens.len(),
                        done as f64 / secs.max(1e-9)
                    );
                }
            }
            last
        };
        // A prefill borrowed staging VRAM; decode wants it back for the KV
        // mirror. Decode steps themselves never take it. An agent's appended
        // turn is a prefill too: it can be short (a new user message) and still
        // routes to nearly every expert of every layer, so it evicts the decode
        // hot set. Re-warm from its tail here rather than leaving the next
        // decode to start cold. One-row decode steps stay below the threshold.
        if tokens.len() >= PREFILL_END_MIN {
            experts.prefill_end();
            crate::gpu::prefill_release();
            crate::pftrace::dump();
            // With WEAVER_PROF=1, the device categories prefill used: a dense
            // MLP that fell back to the host shows up as an empty q4_dense and
            // a wall time that nothing else accounts for.
            if std::env::var("WEAVER_PROF").map(|v| v == "1").unwrap_or(false) {
                let t = crate::gpu::prof_totals();
                let names = crate::gpu::prof_names();
                let mut line = String::from("PROF prefill");
                for (i, name) in names.iter().enumerate().take(t.len()) {
                    line += &format!(" {name}={}ms/{}calls", t[i].0 / 1_000_000, t[i].1);
                }
                eprintln!("{line}");
            }
        }
        last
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
        let out = self.forward_impl(tokens, experts, Some(&mut trace));
        (out.last, trace)
    }

    /// The logits of **every** position, not just the last.
    ///
    /// The speculative verifier needs each drafted position's distribution: it
    /// compares the draft's token with the target's own choice at that
    /// position, so one distribution per position is the whole job. One forward
    /// pass over the block gives all of them, which is what makes the block
    /// worth having.
    pub fn forward_all(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
    ) -> Vec<Vec<f32>> {
        let opts = ForwardOpts { all_logits: true, ..Default::default() };
        self.forward_inner(tokens, experts, None, opts).rows
    }

    /// The model's own head applied to the stack `layers` layers deep.
    ///
    /// This is the shallow exit: the same weights, a prefix of the layers, and
    /// the logit lens on top. The layers below `layers` are the only ones that
    /// run, so the rest of the stack's cache does not move and the experts the
    /// deeper layers would have wanted are never asked for.
    pub fn forward_exit(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
        layers: usize,
    ) -> Vec<f32> {
        let opts = ForwardOpts { stop_layers: Some(layers), ..Default::default() };
        self.forward_inner(tokens, experts, None, opts).last
    }

    /// The full stack's logits and the shallow exit's logits, in one pass.
    ///
    /// The exit's logits are what the model predicts with its own first
    /// `layers` layers; the full stack's are what the answer has to agree
    /// with. Getting both from one pass is what keeps the shallow exit's
    /// overhead to a second head projection.
    pub fn forward_with_exit(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
        layers: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let opts = ForwardOpts { exit_head: Some(layers), ..Default::default() };
        let out = self.forward_inner(tokens, experts, None, opts);
        (out.last, out.exit.unwrap_or_default())
    }

    fn forward_impl(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
        trace: Option<&mut Vec<Vec<f32>>>,
    ) -> ForwardOut {
        self.forward_inner(tokens, experts, trace, ForwardOpts::default())
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
        trace: Option<&mut Vec<Vec<f32>>>,
        opts: ForwardOpts,
    ) -> ForwardOut {
        let n = tokens.len();
        assert!(n > 0, "need at least one token");
        let hidden = self.cfg.hidden;
        if self.depth.is_some() {
            return self.forward_depth(tokens, experts, opts);
        }
        if self.streams.is_some() {
            return self.forward_streams(tokens, experts, opts);
        }

        // Decode on the device when everything it needs is there. Anything that
        // wants to look inside the step (a trace, a calibration pass, the probe,
        // a shallow exit) keeps the host path.
        let plain = trace.is_none()
            && opts.exit_head.is_none()
            && opts.stop_layers.is_none()
            && calib::capture(|_| ()).is_none()
            && !crate::lookahead::enabled();
        // Expert deferral (`defer.rs`, opt-in): one-row forwards only, and the
        // last layer this forward runs never defers. Re-armed below for the host
        // path, which drops anything an abandoned device step left queued.
        let defer_layers = opts.stop_layers.unwrap_or(self.layers.len()).min(self.layers.len());
        crate::defer::begin_forward(n, defer_layers);
        if n == 1 && plain && crate::devdec::enabled() {
            let head = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
            let parts = crate::devdec::Parts {
                cfg: &self.cfg,
                layers: &self.layers,
                embed: &self.embed,
                head,
                norm: &self.norm,
                cache: &mut self.cache,
                streams: self.streams.as_deref_mut(),
                depth: self.depth.as_deref(),
            };
            if let Some(last) = self.dev.step(parts, tokens[0], experts) {
                return ForwardOut { rows: vec![last.clone()], last, exit: None, hidden: Vec::new() };
            }
        }
        // The host path reads and advances the recurrent state.
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        crate::defer::begin_forward(n, defer_layers);

        let mut x = vec![0.0f32; n * hidden];
        let s0 = std::time::Instant::now();
        for (r, &t) in tokens.iter().enumerate() {
            let t = t as usize;
            assert!(t < self.cfg.vocab, "token {t} outside vocab {}", self.cfg.vocab);
            self.embed.row_into(t, hidden, &mut x[r * hidden..(r + 1) * hidden]);
        }
        stage_add(0, s0);
        self.run_rows(x, n, experts, trace, opts)
    }

    /// Run the stack over `n` rows that are already vectors, not tokens.
    ///
    /// The multi-token-prediction head's input is a projection of the target's
    /// hidden state and the next token's embedding, so it enters its own
    /// one-layer stack here rather than through the embedding table. Always the
    /// host path.
    pub fn forward_rows(
        &mut self,
        x: Vec<f32>,
        n: usize,
        experts: &mut dyn ExpertSource,
        opts: ForwardOpts,
    ) -> ForwardOut {
        assert!(n > 0 && x.len() == n * self.cfg.hidden, "forward_rows shape");
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        self.run_rows(x, n, experts, None, opts)
    }

    /// Every layer of a prefill chunk with its residual stream on the card.
    ///
    /// The chunk's rows go up once; each layer reads the stream's normed rows
    /// and adds its output into the stream there (attention, GatedDeltaNet and
    /// the MoE all have device-resident forms), and the stream comes home once
    /// at the end, into `x`. A piece of a layer that has no device form, or
    /// whose device form declines, runs on the host from a copy of the normed
    /// rows and its output is added back. `false`, with `x` untouched, only if
    /// the stream could not be put on the card at all.
    fn rows_on_card(&mut self, x: &mut [f32], n: usize, experts: &mut dyn ExpertSource) -> bool {
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_eps;
        if !crate::gpu::rs_begin(x, n, hidden) {
            return false;
        }
        let (r_dev, n_dev) = crate::gpu::rs_ptrs();
        let mut host_rows: Vec<f32> = Vec::new();
        let fetch = |buf: &mut Vec<f32>| {
            buf.resize(n * hidden, 0.0);
            assert!(crate::gpu::rs_normed_host(buf), "normed rows copy failed: {}", crate::gpu::last_error());
        };
        for i in 0..self.layers.len() {
            let cfg = &self.cfg;
            let layer = &self.layers[i];
            let cache = &mut self.cache.layers[i];

            let s0 = std::time::Instant::now();
            assert!(crate::gpu::rs_norm(&layer.input_norm, eps), "device norm failed: {}", crate::gpu::last_error());
            stage_add(1, s0);
            let s0 = std::time::Instant::now();
            if !layer.attn.forward_rs(cfg, cache, n, n_dev, r_dev) {
                fetch(&mut host_rows);
                let a = layer.attn.forward(cfg, cache, &host_rows, n);
                assert!(crate::gpu::rs_add_host(&a), "residual add failed: {}", crate::gpu::last_error());
            }
            stage_add(2, s0);

            let s0 = std::time::Instant::now();
            assert!(crate::gpu::rs_norm(&layer.post_norm, eps), "device norm failed: {}", crate::gpu::last_error());
            stage_add(1, s0);
            let s0 = std::time::Instant::now();
            let done = match &layer.mlp {
                Mlp::Moe(p) => moe::moe_block_rs(p, n, hidden, i, experts, n_dev, r_dev),
                Mlp::Dense(d) => moe::dense_mlp_rs(d, n, hidden, n_dev, r_dev),
            };
            if !done {
                fetch(&mut host_rows);
                let m = match &layer.mlp {
                    Mlp::Dense(d) => {
                        let inter = d.down.len() / hidden;
                        moe::expert_mlp_rows(&host_rows, n, &d.gate, &d.up, &d.down, hidden, inter)
                    }
                    Mlp::Moe(p) => moe::moe_block(p, &host_rows, n, hidden, i, experts),
                };
                assert!(crate::gpu::rs_add_host(&m), "residual add failed: {}", crate::gpu::last_error());
            }
            stage_add(3, s0);
        }
        assert!(crate::gpu::rs_download(x), "residual stream copy failed: {}", crate::gpu::last_error());
        crate::gpu::rs_end();
        RS_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    fn run_rows(
        &mut self,
        mut x: Vec<f32>,
        n: usize,
        experts: &mut dyn ExpertSource,
        mut trace: Option<&mut Vec<Vec<f32>>>,
        opts: ForwardOpts,
    ) -> ForwardOut {
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_eps;
        if let Some(t) = trace.as_deref_mut() {
            t.push(x.clone());
        }

        let mut normed = vec![0.0f32; n * hidden];
        // The residual stream at an intermediate depth, for the shallow exit.
        let mut exit_snap: Option<Vec<f32>> = None;
        // A prefill chunk with nothing that needs to look between the layers:
        // its residual stream stays on the card for the whole stack.
        let on_card = n >= crate::gpu::prefill_min_rows()
            && trace.is_none()
            && opts.exit_head.is_none()
            && opts.stop_layers.is_none()
            && calib::capture(|_| ()).is_none()
            && !crate::lookahead::enabled()
            // A model with no routed layers has no pager to be on the card.
            && (experts.device_tier() || self.layers.iter().all(|l| matches!(l.mlp, Mlp::Dense(_))))
            && self.rows_on_card(&mut x, n, experts);
        for i in 0..self.layers.len() {
            if on_card {
                break;
            }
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
            if n == 1 {
                crate::lookahead::after_attn(i, &x, eps, &self.layers, &mut *experts);
            }

            let s0 = std::time::Instant::now();
            for r in 0..n {
                let (s, d) = (r * hidden, &mut normed[r * hidden..(r + 1) * hidden]);
                d.copy_from_slice(&x[s..s + hidden]);
                math::rmsnorm(d, &layer.post_norm, eps);
            }
            stage_add(1, s0);
            if n == 1 {
                crate::lookahead::before_moe(i, &layer.mlp, &normed, &*experts);
            }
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
                        let mut u = vec![0.0f32; n * inter];
                        math::matmul_w(&d.gate, inter, hidden, &normed, n, None, &mut inter_buf);
                        math::matmul_w(&d.up, inter, hidden, &normed, n, None, &mut u);
                        for (gv, uv) in inter_buf.iter_mut().zip(&u) {
                            *gv = math::silu(*gv) * uv;
                        }
                        calib::capture(|s| s.mlp_down(&inter_buf, n));
                        math::matmul_w(&d.down, hidden, inter, &inter_buf, n, None, &mut out);
                    } else {
                        out = moe::expert_mlp_rows(&normed, n, &d.gate, &d.up, &d.down, hidden, inter);
                    }
                    out
                }
                Mlp::Moe(p) => moe::moe_block(p, &normed, n, hidden, i, experts),
            };
            stage_add(3, s0);
            for (xv, mv) in x.iter_mut().zip(&m) {
                *xv += mv;
            }
            if n == 1 {
                crate::lookahead::after_moe(i, &x, eps, &self.layers, &*experts);
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push(x.clone());
            }
            // The shallow exit reads the residual stream here: the model's own
            // head, applied to the stack's output at this depth.
            if opts.exit_head == Some(i + 1) {
                exit_snap = Some(x.clone());
            }
            if opts.stop_layers == Some(i + 1) {
                break;
            }
        }

        if n == 1 && crate::lookahead::enabled() {
            crate::lookahead::token();
        }
        if opts.no_head {
            let hidden_out = if opts.want_hidden { x } else { Vec::new() };
            return ForwardOut { last: Vec::new(), rows: Vec::new(), exit: None, hidden: hidden_out };
        }
        let s0 = std::time::Instant::now();
        let head = self.head();
        // One projection per row the caller asked for: the last one normally,
        // every one when the verifier needs each position's distribution.
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(if opts.all_logits { n } else { 1 });
        let want: Box<dyn Iterator<Item = usize>> = if opts.all_logits {
            Box::new(0..n)
        } else {
            Box::new(n - 1..n)
        };
        for r in want {
            let mut h = x[r * hidden..(r + 1) * hidden].to_vec();
            math::rmsnorm(&mut h, &self.norm, eps);
            if r == n - 1 {
                // The input of the logits projection.
                calib::capture(|s| s.head_in(&h, 1));
            }
            let mut logits = vec![0.0f32; self.cfg.vocab];
            math::matvec_w(head, self.cfg.vocab, hidden, &h, None, &mut logits);
            rows.push(logits);
        }
        // The shallow exit: the same head, applied to the residual stream at an
        // intermediate depth. It is the logit lens, and it is what lets a model
        // propose tokens for itself without a second set of weights.
        let exit = opts.exit_head.and_then(|_| {
            let snap = exit_snap.as_ref()?;
            let mut h = snap[(n - 1) * hidden..].to_vec();
            math::rmsnorm(&mut h, &self.norm, eps);
            let mut logits = vec![0.0f32; self.cfg.vocab];
            math::matvec_w(head, self.cfg.vocab, hidden, &h, None, &mut logits);
            Some(logits)
        });
        stage_add(4, s0);
        let last = rows.last().cloned().unwrap_or_default();
        let hidden_out = if opts.want_hidden { x } else { Vec::new() };
        ForwardOut { last, rows, exit, hidden: hidden_out }
    }

    /// The forward pass of a hyper-connection model, on the host.
    ///
    /// The residual is `hc` streams of `hidden` per row. Each block reads the
    /// streams through its connection (`prepare`: norm, low-rank mix, mean) and
    /// writes back through it (`inject`); the n-gram block, where there is one,
    /// adds into the streams before its layer; the head reads the streams'
    /// reduce. The attention, GatedDeltaNet and MoE are the plain model's own.
    /// Prefill rows run one layer at a time like `run_rows`; the n-gram block is
    /// sequential over rows (its convolution and hash carry state).
    fn forward_streams(&mut self, tokens: &[u32], experts: &mut dyn ExpertSource, opts: ForwardOpts) -> ForwardOut {
        let n = tokens.len();
        let (h, eps) = (self.cfg.hidden, self.cfg.rms_eps);
        let hc = self.cfg.hc;
        let width = hc * h;
        // A token, or a prompt too short for the on-card prefill: the
        // device-resident step, a token at a time, with the streams on the card.
        // Whatever it declines (from the first token it cannot take) runs on
        // the host below.
        let mut tokens = tokens;
        if n < crate::gpu::prefill_min_rows() && !opts.all_logits && !opts.want_hidden && crate::devdec::enabled() {
            let mut last = None;
            let mut done = 0;
            for &t in tokens {
                let head = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
                let parts = crate::devdec::Parts {
                    cfg: &self.cfg,
                    layers: &self.layers,
                    embed: &self.embed,
                    head,
                    norm: &self.norm,
                    cache: &mut self.cache,
                    streams: self.streams.as_deref_mut(),
                    depth: self.depth.as_deref(),
                };
                match self.dev.step(parts, t, experts) {
                    Some(l) => {
                        if let Some(st) = self.streams.as_mut() {
                            st.prev = [st.prev[1], t];
                        }
                        last = Some(l);
                        done += 1;
                    }
                    None => break,
                }
            }
            if done == n {
                let last = last.unwrap_or_default();
                return ForwardOut { rows: vec![last.clone()], last, exit: None, hidden: Vec::new() };
            }
            tokens = &tokens[done..];
        }
        let n = tokens.len();
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        let mut x = vec![0.0f32; n * width];
        let mut row = vec![0.0f32; h];
        for (r, &t) in tokens.iter().enumerate() {
            assert!((t as usize) < self.cfg.vocab, "token {t} outside vocab {}", self.cfg.vocab);
            self.embed.row_into(t as usize, h, &mut row);
            for st in 0..hc {
                x[r * width + st * h..r * width + (st + 1) * h].copy_from_slice(&row);
            }
        }
        let streams = self.streams.as_mut().expect("forward_streams without streams");
        let prev0 = streams.prev;
        // A prefill chunk runs each block on the card (the `rows_on_card`
        // machinery): the block's input goes up as the normed rows, the
        // residual is a cleared accumulator, and its sum comes home to inject.
        let on_card = n >= crate::gpu::prefill_min_rows()
            && experts.device_tier()
            && crate::calib::capture(|_| ()).is_none()
            && crate::gpu::rs_begin(&vec![0.0f32; n * h], n, h);
        let zeros = vec![0.0f32; if on_card { n * h } else { 0 }];
        for i in 0..self.layers.len() {
            let layer = &self.layers[i];
            let hy = layer.hyper.as_ref().expect("a hyper-connection model's layer without connections");
            if let (Some(ple), Some(table)) = (layer.ple.as_ref(), streams.table.as_ref()) {
                let mut prev = streams.prev;
                for (r, &t) in tokens.iter().enumerate() {
                    let xr = &mut x[r * width..(r + 1) * width];
                    let add = ple
                        .forward(table, xr, prev, t, &mut streams.ple_state)
                        .unwrap_or_else(|e| panic!("n-gram block: {e}"));
                    for (a, b) in xr.iter_mut().zip(&add) {
                        *a += b;
                    }
                    prev = [prev[1], t];
                }
            }
            for (conn, is_attn) in [(&hy.attn, true), (&hy.mlp, false)] {
                let (branch, coefs) = conn.prepare_rows(&x, n, eps);
                let mut out_dev = None;
                if on_card && crate::gpu::rs_upload_normed(&branch) && crate::gpu::rs_upload(&zeros) {
                    let (r_dev, n_dev) = crate::gpu::rs_ptrs();
                    let done = if is_attn {
                        layer.attn.forward_rs(&self.cfg, &mut self.cache.layers[i], n, n_dev, r_dev)
                    } else {
                        match &layer.mlp {
                            Mlp::Moe(p) => moe::moe_block_rs(p, n, h, i, experts, n_dev, r_dev),
                            Mlp::Dense(d) => moe::dense_mlp_rs(d, n, h, n_dev, r_dev),
                        }
                    };
                    if done {
                        let mut o = vec![0.0f32; n * h];
                        if crate::gpu::rs_download(&mut o) {
                            out_dev = Some(o);
                        }
                    }
                }
                let out = if let Some(o) = out_dev {
                    o
                } else if is_attn {
                    layer.attn.forward(&self.cfg, &mut self.cache.layers[i], &branch, n)
                } else {
                    match &layer.mlp {
                        Mlp::Moe(p) => moe::moe_block(p, &branch, n, h, i, experts),
                        Mlp::Dense(d) => {
                            let inter = d.down.len() / h;
                            moe::expert_mlp_rows(&branch, n, &d.gate, &d.up, &d.down, h, inter)
                        }
                    }
                };
                for r in 0..n {
                    conn.inject(&coefs[r * hc..(r + 1) * hc], &out[r * h..(r + 1) * h], &mut x[r * width..(r + 1) * width]);
                }
            }
        }
        if on_card {
            crate::gpu::rs_end();
        }
        // The n-gram window advances by the rows this forward consumed.
        let mut prev = prev0;
        for &t in tokens {
            prev = [prev[1], t];
        }
        streams.prev = prev;

        let head = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
        let want: Vec<usize> = if opts.all_logits { (0..n).collect() } else { vec![n - 1] };
        let mut rows = Vec::with_capacity(want.len());
        for r in want {
            let hidden = streams.out.reduce(&x[r * width..(r + 1) * width], eps);
            let mut logits = vec![0.0f32; self.cfg.vocab];
            math::matvec_w(head, self.cfg.vocab, h, &hidden, None, &mut logits);
            rows.push(logits);
        }
        let last = rows.last().cloned().unwrap_or_default();
        ForwardOut { last, rows, exit: None, hidden: Vec::new() }
    }

    /// A forward pass with explicit [`ForwardOpts`].
    pub fn forward_opts(&mut self, tokens: &[u32], experts: &mut dyn ExpertSource, opts: ForwardOpts) -> ForwardOut {
        self.forward_inner(tokens, experts, None, opts)
    }

    /// Every row's logits and the residual stream after the last layer
    /// (`[n x hidden]`, before the final norm), in one pass.
    pub fn forward_all_hidden(
        &mut self,
        tokens: &[u32],
        experts: &mut dyn ExpertSource,
    ) -> ForwardOut {
        let opts = ForwardOpts { all_logits: true, want_hidden: true, ..Default::default() };
        self.forward_inner(tokens, experts, None, opts)
    }

    /// A stack with no embedding table and no head of its own: the
    /// multi-token-prediction module, whose input is a projection and whose
    /// head is the target's. Its cache is plain GQA, so it truncates.
    pub fn from_layers(cfg: ArchConfig, layers: Vec<Layer>, norm: Vec<f32>, width: crate::attn::KvWidth) -> Model {
        let n = layers.len();
        Model {
            cache: KvCache::new_with_width(n, 0, width),
            dev: Default::default(),
            vdev: false,
            prefix: String::new(),
            embed: W::F32(Vec::new()),
            layers,
            norm,
            lm_head: W::F32(Vec::new()),
            tied: false,
            cfg,
            shed_on_load: false,
            shed_layers: 0,
            streams: None,
            depth: None,
        }
    }

    /// Cut the KV cache back to `len` positions.
    ///
    /// Speculative decoding needs this: a block of `k` drafted tokens is
    /// verified in one forward pass, and only the accepted prefix may stay in
    /// the context. Cutting the cache is not the same as never having written
    /// the rejected tokens — the layers' own attention has to see exactly the
    /// accepted context, or the next token is conditioned on words the answer
    /// never used.
    ///
    /// A GatedDeltaNet layer cannot be rolled back: its recurrent state has
    /// already advanced over the rejected tokens, and there is no closed form
    /// for undoing that. A model with one refuses, and the caller is expected
    /// to fall back to one token at a time.
    pub fn truncate_cache(&mut self, upto: usize, len: usize) -> bool {
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        if self.cache.len() <= len {
            return true;
        }
        // Refuse before touching anything: a half-truncated cache is worse
        // than a full one.
        for layer in self.layers.iter().take(upto) {
            if matches!(layer.attn, Attn::Gdn(_)) {
                return false;
            }
        }
        for (i, layer) in self.layers.iter().enumerate().take(upto) {
            let c = &mut self.cache.layers[i];
            match &layer.attn {
                Attn::Gqa(_) => {
                    let per = self.cfg.n_kv_heads * self.cfg.head_dim;
                    trim(&mut c.k, len * per);
                    trim(&mut c.v, len * per);
                    trim(&mut c.pe, 0);
                }
                Attn::Rel(_) => return false,
                Attn::Mla(_) => {
                    let kper = self.cfg.n_heads * self.cfg.qk_nope;
                    let vper = self.cfg.n_heads * self.cfg.v_head;
                    trim(&mut c.k, len * kper);
                    trim(&mut c.v, len * vper);
                    trim(&mut c.pe, len * self.cfg.qk_rope);
                }
                Attn::Gdn(_) => return false,
            }
            c.len = len;
            c.stable = c.stable.min(len);
        }
        true
    }

    /// The recurrent layers' state as it is now: `(conv, state)` per layer,
    /// empty for attention layers. With [`Model::rewind_to`] this lets a server
    /// resume a parked conversation from the end of its *prompt* when the text a
    /// harness re-sends for the model's own reply does not match what was
    /// generated token for token, instead of re-reading the whole prompt.
    pub fn recurrent_snapshot(&mut self) -> Vec<(Vec<f32>, Vec<f32>)> {
        self.dev.sync_host(&mut self.cache);
        self.layers
            .iter()
            .zip(&self.cache.layers)
            .map(|(layer, c)| match &layer.attn {
                Attn::Gdn(_) => (c.conv.clone(), c.state.clone()),
                _ => (Vec::new(), Vec::new()),
            })
            .collect()
    }

    /// Cut the cache back to `len` positions: attention layers by length, the
    /// recurrent layers to `snap`, which must have been taken at exactly `len`.
    /// Returns `false`, changing nothing, if `snap` does not fit this model.
    pub fn rewind_to(&mut self, len: usize, snap: &[(Vec<f32>, Vec<f32>)]) -> bool {
        // A stream model's n-gram history and selector keys are state the
        // snapshot does not carry: re-read the prompt instead.
        if self.streams.is_some() {
            return false;
        }
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        if snap.len() != self.layers.len() || self.cache.layers.len() != self.layers.len() {
            return false;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if matches!(layer.attn, Attn::Gdn(_))
                && (snap[i].1.len() != self.cache.layers[i].state.len()
                    || snap[i].0.len() != self.cache.layers[i].conv.len())
            {
                return false;
            }
            if !matches!(layer.attn, Attn::Gdn(_)) && self.cache.layers[i].len < len {
                return false;
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let c = &mut self.cache.layers[i];
            match &layer.attn {
                Attn::Gqa(_) => {
                    let per = self.cfg.n_kv_heads * self.cfg.head_dim;
                    trim(&mut c.k, len * per);
                    trim(&mut c.v, len * per);
                    trim(&mut c.pe, 0);
                    c.len = len;
                    c.stable = c.stable.min(len);
                }
                Attn::Rel(_) => return false,
                Attn::Mla(_) => {
                    let kper = self.cfg.n_heads * self.cfg.qk_nope;
                    let vper = self.cfg.n_heads * self.cfg.v_head;
                    trim(&mut c.k, len * kper);
                    trim(&mut c.v, len * vper);
                    trim(&mut c.pe, len * self.cfg.qk_rope);
                    c.len = len;
                    c.stable = c.stable.min(len);
                }
                Attn::Gdn(_) => {
                    c.conv.copy_from_slice(&snap[i].0);
                    c.state.copy_from_slice(&snap[i].1);
                    c.len = len;
                }
            }
        }
        true
    }

    /// [`Self::rollback_rows`] again on the same device verification, to a
    /// shorter prefix (a block cut short after it was rolled back once).
    pub fn rollback_rows_again(&mut self, rows: usize, keep: usize) -> bool {
        self.vdev = true;
        self.rollback_rows(rows, keep)
    }

    /// Undo the tail of a checkpointed verification pass, hybrid models included.
    ///
    /// The last host forward ran `rows` rows with GDN checkpoints on
    /// ([`crate::attn::gdn_checkpoints`]); keep rows `0..=keep` and drop the
    /// rest. Attention layers are cut by length, GatedDeltaNet layers get the
    /// recurrent state they had after row `keep`. Returns `false` (and changes
    /// nothing) when a GDN layer has no checkpoint for that row.
    pub fn rollback_rows(&mut self, rows: usize, keep: usize) -> bool {
        assert!(keep < rows, "keep {keep} of {rows} rows");
        let on_dev = std::mem::take(&mut self.vdev);
        let ok = self.rollback_inner(rows, keep, on_dev);
        if !on_dev {
            crate::attn::gdn_checkpoints(false);
        }
        ok
    }

    fn rollback_inner(&mut self, rows: usize, keep: usize, on_dev: bool) -> bool {
        if !on_dev {
            self.dev.sync_host(&mut self.cache);
            self.dev.invalidate();
        }
        // `KvCache::len` reads layer 0, and a GatedDeltaNet layer does not
        // count positions: the attention layers are the ones that do.
        let end = self.cache.layers.iter().map(|c| c.len).max().unwrap_or(0);
        assert!(end >= rows, "cache shorter than the verified block");
        let len = end - rows + keep + 1;
        if keep + 1 == rows {
            return true;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let c = &mut self.cache.layers[i];
            match &layer.attn {
                Attn::Gqa(_) => {
                    let per = self.cfg.n_kv_heads * self.cfg.head_dim;
                    trim(&mut c.k, len * per);
                    trim(&mut c.v, len * per);
                    trim(&mut c.pe, 0);
                    c.len = len;
                    c.stable = c.stable.min(len);
                }
                Attn::Rel(_) => return false,
                Attn::Mla(_) => {
                    let kper = self.cfg.n_heads * self.cfg.qk_nope;
                    let vper = self.cfg.n_heads * self.cfg.v_head;
                    trim(&mut c.k, len * kper);
                    trim(&mut c.v, len * vper);
                    trim(&mut c.pe, len * self.cfg.qk_rope);
                    c.len = len;
                    c.stable = c.stable.min(len);
                }
                Attn::Gdn(_) => {
                    if !on_dev && !crate::attn::gdn_restore(c, keep) {
                        return false;
                    }
                }
            }
        }
        // The device verifier keeps its own per-row snapshots.
        if on_dev && !self.dev.rollback(keep) {
            return false;
        }
        true
    }

    /// Verify a speculative block: every row's logits and residual stream
    /// (`hidden`, before the final norm) in one pass, on the device when it can
    /// run there (`1..=VERIFY_MAX` rows), on the host with GatedDeltaNet
    /// checkpoints otherwise. Follow with [`Model::rollback_rows`].
    pub fn verify_rows(&mut self, tokens: &[u32], experts: &mut dyn ExpertSource) -> ForwardOut {
        self.vdev = false;
        let plain = calib::capture(|_| ()).is_none() && !crate::lookahead::enabled();
        if plain && crate::devdec::enabled() && tokens.len() <= crate::devdec::VERIFY_MAX {
            let head = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
            let parts = crate::devdec::Parts {
                cfg: &self.cfg,
                layers: &self.layers,
                embed: &self.embed,
                head,
                norm: &self.norm,
                cache: &mut self.cache,
                streams: self.streams.as_deref_mut(),
                depth: self.depth.as_deref(),
            };
            if let Some((rows, hidden)) =
                self.dev.verify_rows(parts, crate::devdec::VerifyInput::Tokens(tokens), true, experts)
            {
                self.vdev = true;
                let last = rows.last().cloned().unwrap_or_default();
                return ForwardOut { last, rows, exit: None, hidden };
            }
        }
        crate::attn::gdn_checkpoints(true);
        let opts = ForwardOpts { all_logits: true, want_hidden: true, ..Default::default() };
        self.forward_inner(tokens, experts, None, opts)
    }

    /// Run `n` vector rows through this stack on the device, with `head` as
    /// its head (the MTP stack shares the target's). `(per-row logits when
    /// asked for, per-row residual before the final norm)`; `None` when the
    /// device cannot run it.
    pub fn forward_vecs_dev(
        &mut self,
        x: &[f32],
        head: &W,
        want_logits: bool,
        experts: &mut dyn ExpertSource,
    ) -> Option<(Vec<Vec<f32>>, Vec<f32>)> {
        if !crate::devdec::enabled() || x.len() / self.cfg.hidden > crate::devdec::VERIFY_MAX {
            return None;
        }
        let parts = crate::devdec::Parts {
            cfg: &self.cfg,
            layers: &self.layers,
            embed: &self.embed,
            head,
            norm: &self.norm,
            cache: &mut self.cache,
            streams: self.streams.as_deref_mut(),
            depth: self.depth.as_deref(),
        };
        self.dev.verify_rows(parts, crate::devdec::VerifyInput::Vecs(x), want_logits, experts)
    }

    /// [`Self::forward_vecs_dev`] for the MTP head: `cat` is `[n x 2*hidden]`
    /// rows of `[normed embedding ; normed hidden state]`, and `fc` (host f32,
    /// mirrored on the card) projects them on the card.
    pub fn forward_cat_dev(
        &mut self,
        cat: &[f32],
        fc: &W,
        head: &W,
        want_logits: bool,
        experts: &mut dyn ExpertSource,
    ) -> Option<(Vec<Vec<f32>>, Vec<f32>)> {
        if !crate::devdec::enabled() || cat.len() / (2 * self.cfg.hidden) > crate::devdec::VERIFY_MAX {
            return None;
        }
        let parts = crate::devdec::Parts {
            cfg: &self.cfg,
            layers: &self.layers,
            embed: &self.embed,
            head,
            norm: &self.norm,
            cache: &mut self.cache,
            streams: self.streams.as_deref_mut(),
            depth: self.depth.as_deref(),
        };
        self.dev.verify_rows(parts, crate::devdec::VerifyInput::Cat { cat, fc }, want_logits, experts)
    }

    /// Build the device engine and the verifier's buffers now, with `head` (or
    /// this model's own head), before the expert cache is sized.
    pub fn prepare_device_verify(&mut self, head: Option<&W>) -> bool {
        let own = if self.lm_head.is_empty() { &self.embed } else { &self.lm_head };
        let parts = crate::devdec::Parts {
            cfg: &self.cfg,
            layers: &self.layers,
            embed: &self.embed,
            head: head.unwrap_or(own),
            norm: &self.norm,
            cache: &mut self.cache,
            streams: self.streams.as_deref_mut(),
            depth: self.depth.as_deref(),
        };
        self.dev.prepare_with_verify(parts)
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
static RS_CHUNKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Prefill chunks whose residual stream stayed on the card. For tests.
pub fn device_resident_chunks() -> u64 {
    RS_CHUNKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Rows from which a forward is treated as a prefill for the expert cache's
/// post-prefill re-warm. One row is a decode step; an agent's appended turn is
/// usually tens to thousands and should re-warm before decoding continues.
const PREFILL_END_MIN: usize = 8;

/// Tokens per prefill chunk: `WEAVER_PREFILL_CHUNK`, default 4096.
///
/// Larger chunks read each expert fewer times per prompt (a chunk touches
/// nearly every expert of every layer, so the disk cost of a prefill is about
/// one model's worth of misses per chunk); smaller ones hold less host memory.
pub fn prefill_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(4096)
    })
}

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
        Attn::Mla(_) | Attn::Rel(_) => false,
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
        Attn::Mla(_) | Attn::Rel(_) => {}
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

/// A dropped model takes its device mirror entries with it.
///
/// The mirror is keyed by host address; an entry left behind would serve the
/// dead tensor's weights to whatever the allocator puts at that address next
/// (found as a nondeterministic logit mismatch when a test dropped one model and
/// loaded another: the new model's bf16 `in_b` matched the old model's 4-bit
/// registration and was multiplied by it).
impl Drop for Model {
    fn drop(&mut self) {
        // A model whose dense half was shed has no mirror entries left: its
        // tensors live in the q4 map. Checking only `resident()` skipped the
        // walk for exactly those models, leaving q4 entries (and their device
        // allocations) keyed by host addresses the next model can be given.
        if crate::gpu::resident() == 0 && crate::gpu::q4_resident() == 0 {
            return;
        }
        fn w(t: &W, f: &mut impl FnMut(usize, usize)) {
            match t {
                W::F32(v) => f(v.as_ptr() as usize, v.len()),
                W::Bf16(v) => f(v.as_ptr() as usize, v.len()),
                // A 4-bit payload owns its device copy; it is not in the maps.
                W::Q4(_) => {}
            }
        }
        fn v(t: &[f32], f: &mut impl FnMut(usize, usize)) {
            f(t.as_ptr() as usize, t.len())
        }
        fn o(t: &Option<Vec<f32>>, f: &mut impl FnMut(usize, usize)) {
            if let Some(t) = t {
                v(t, f)
            }
        }
        let mut f = |p: usize, n: usize| crate::gpu::forget(p, n);
        for d in self.layers.iter().filter_map(|l| l.depth.as_deref()) {
            f(d.router.as_ptr() as usize, d.router.len());
            for c in d.ctrl.iter().flat_map(|cs| cs.iter()) {
                for t in [&c.down, &c.gain, &c.forget] {
                    w(t, &mut f);
                }
            }
        }
        w(&self.embed, &mut f);
        w(&self.lm_head, &mut f);
        v(&self.norm, &mut f);
        for l in &self.layers {
            v(&l.input_norm, &mut f);
            v(&l.post_norm, &mut f);
            match &l.attn {
                Attn::Gqa(g) => {
                    for t in [&g.q, &g.k, &g.v, &g.o] {
                        w(t, &mut f);
                    }
                    for t in [&g.q_b, &g.k_b, &g.v_b, &g.q_norm, &g.k_norm] {
                        o(t, &mut f);
                    }
                }
                Attn::Rel(r) => {
                    for t in [&r.wq, &r.wk, &r.wv, &r.wr, &r.wg, &r.ws, &r.wo] {
                        w(t, &mut f);
                    }
                    for c in [&r.kconv, &r.vconv] {
                        if let Some((p, _)) = &c.dynamic {
                            w(p, &mut f);
                        }
                    }
                }
                Attn::Mla(m) => {
                    for t in [&m.q_a, &m.q_b, &m.kv_a, &m.kv_b, &m.o] {
                        w(t, &mut f);
                    }
                    v(&m.q_a_norm, &mut f);
                    v(&m.kv_a_norm, &mut f);
                }
                Attn::Gdn(d) => {
                    for t in [&d.in_qkv, &d.in_z, &d.in_b, &d.in_a, &d.out_proj] {
                        w(t, &mut f);
                    }
                    for t in [&d.conv, &d.dt_bias, &d.a_log, &d.norm] {
                        v(t, &mut f);
                    }
                }
            }
            match &l.mlp {
                Mlp::Dense(d) => {
                    for t in [&d.gate, &d.up, &d.down] {
                        w(t, &mut f);
                    }
                }
                Mlp::Moe(p) => {
                    v(&p.gate, &mut f);
                    o(&p.gate_bias, &mut f);
                    o(&p.select_bias, &mut f);
                    o(&p.shared_gate, &mut f);
                    if let Some(s) = &p.shared {
                        for t in [&s.gate, &s.up, &s.down] {
                            w(t, &mut f);
                        }
                    }
                }
            }
        }
    }
}
