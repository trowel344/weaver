//! Model descriptions: what a checkpoint is made of, as blocks.
//!
//! Step 1 of `docs/design/unified-engine.md`. A [`ModelDesc`] is built from a
//! checkpoint's own metadata — the general engine's [`ArchConfig`] plus which
//! optional tensors exist, the looped engine's [`LoopConfig`], or Qwen4's GGUF
//! header — and says, block by block, what the model computes. Nothing executes
//! from it yet: it exists so that every model Weaver runs has one description in
//! one vocabulary, `weaver inspect` can print it, and the places where an engine
//! still decides something from a model's *name* are listed instead of hidden.
//!
//! The vocabulary is the block library of the design: a layer is a token mixer
//! (attention, MLA, GatedDeltaNet) and a feed-forward (dense or MoE), carried by
//! a residual topology (plain, depth mixture, hyper-connections), optionally
//! repeated by a loop.

use std::fmt;
use std::path::Path;

use crate::cfg::{ArchConfig, AttnKind, Scoring};
use crate::loopedtrans::LoopConfig;

/// How the residual stream is carried between blocks.
#[derive(Clone, Debug, PartialEq)]
pub enum Residual {
    /// `x = x + block(norm(x))`.
    Plain,
    /// Inkling's attention-residual: each block reads a learned mixture of the
    /// previous blocks' outputs, grouped `block` layers at a time.
    DepthMix { block: usize, normalize: bool },
    /// `streams` parallel copies of the hidden state, mixed down to the block's
    /// input through a `lowrank` bottleneck and injected back with per-stream gates.
    Hyper { streams: usize, lowrank: usize },
}

/// Picks which past tokens a full-attention layer reads (Qwen4's QSA indexer).
#[derive(Clone, Debug, PartialEq)]
pub struct Selector {
    pub heads: usize,
    pub dim: usize,
    /// Keys are pooled over this many tokens before scoring.
    pub compress: usize,
    /// At most this many tokens are attended.
    pub budget: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rotated width per head (`head_dim` = full RoPE, 0 = none).
    pub rotary_dim: usize,
    pub qk_norm: bool,
    pub qkv_bias: bool,
    /// The query projection also writes a sigmoid gate on the output.
    pub output_gate: bool,
    pub yarn: bool,
    /// Sliding window in tokens.
    pub window: Option<usize>,
    /// Relative-position bias: (bias dims, extent in tokens).
    pub rel_bias: Option<(usize, usize)>,
    /// Inkling's extras: attention sinks, log-length scaling, L2 clips, value norm.
    pub sinks: bool,
    pub log_scale: bool,
    pub clip: bool,
    pub value_norm: bool,
    /// Short causal convolutions on K and V (kernel width).
    pub kv_conv: Option<usize>,
    pub select: Option<Selector>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mixer {
    Attention(Attention),
    /// DeepSeek multi-head latent attention.
    Mla { heads: usize, q_lora: usize, kv_lora: usize, qk_nope: usize, qk_rope: usize, v_head: usize },
    /// GatedDeltaNet linear attention.
    Gdn { k_heads: usize, v_heads: usize, k_dim: usize, v_dim: usize, conv: usize },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub scoring: &'static str,
    pub renormalize: bool,
    pub scale: f32,
    /// Grouped routing (groups, groups kept), DeepSeek V3.
    pub groups: Option<(usize, usize)>,
    pub router_bias: bool,
    /// Shared expert(s): (count, intermediate, has a sigmoid gate).
    pub shared: Option<(usize, usize, bool)>,
    /// Activation caps on gate / up (Inkling).
    pub caps: Option<(f32, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ffn {
    Dense { inter: usize },
    Moe(Moe),
}

/// Something a layer adds besides its mixer and feed-forward.
#[derive(Clone, Debug, PartialEq)]
pub enum Extra {
    /// Hashed n-gram embedding injected at this layer (Qwen4's PLE).
    NgramEmbedding { order: usize, heads: usize, dim: usize, conv: usize },
    /// A short convolution after the mixer / after the feed-forward (Inkling).
    PostConv { width: usize },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub mixer: Mixer,
    pub ffn: Ffn,
    pub extras: Vec<Extra>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

/// Which engine runs the model today. Goes away when there is one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    General,
    Looped,
    Qwen4Host,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelDesc {
    pub engine: Engine,
    pub hidden: usize,
    pub vocab: usize,
    pub residual: Residual,
    pub zero_centered_norm: bool,
    pub layers: Vec<Layer>,
    pub looped: Option<Loop>,
    pub tied_head: bool,
    pub softcap: Option<f32>,
    /// Decisions an engine takes from the model's *name*, not its properties.
    pub by_name: Vec<&'static str>,
}

impl ModelDesc {
    /// Describe the checkpoint at `dir`, the way the engine that would load it
    /// sees it. Tries Qwen4's GGUF, then the looped family, then the general one.
    pub fn of_dir(dir: &Path) -> Result<ModelDesc, String> {
        if let Some(c) = crate::qwen4::Config::from_dir(dir)? {
            return Ok(Self::from_qwen4(&c));
        }
        if let Some(c) = LoopConfig::from_dir(dir).map_err(|e| e.to_string())? {
            return Ok(Self::from_loop(&c));
        }
        let cfg = ArchConfig::from_dir(dir).map_err(|e| e.to_string())?;
        // Optional tensors decide a few properties (q/k norms, biases, a shared
        // expert's gate, a tied head). Opening the shards reads headers only.
        let sh = crate::weights::Shards::open_dir(dir).ok();
        let has = |layer: usize, suffixes: &[&str]| -> bool {
            sh.as_ref().is_some_and(|sh| sh.find(&crate::weights::names(sh, layer, suffixes)).is_some())
        };
        let tied = sh.as_ref().map_or(false, |sh| !sh.has("lm_head.weight"));
        Ok(Self::from_arch(&cfg, &has, tied))
    }

    /// The general engine's models, from [`ArchConfig`] and the tensors present.
    pub fn from_arch(cfg: &ArchConfig, has: &dyn Fn(usize, &[&str]) -> bool, tied: bool) -> ModelDesc {
        let layers = (0..cfg.n_layers)
            .map(|i| {
                let mixer = if cfg.linear_layers.get(i).copied().unwrap_or(false) {
                    Mixer::Gdn {
                        k_heads: cfg.lin_k_heads,
                        v_heads: cfg.lin_v_heads,
                        k_dim: cfg.lin_k_dim,
                        v_dim: cfg.lin_v_dim,
                        conv: cfg.lin_conv,
                    }
                } else if cfg.kind == AttnKind::Mla {
                    Mixer::Mla {
                        heads: cfg.n_heads,
                        q_lora: cfg.q_lora,
                        kv_lora: cfg.kv_lora,
                        qk_nope: cfg.qk_nope,
                        qk_rope: cfg.qk_rope,
                        v_head: cfg.v_head,
                    }
                } else {
                    Mixer::Attention(Attention {
                        heads: cfg.n_heads,
                        kv_heads: cfg.n_kv_heads,
                        head_dim: cfg.head_dim,
                        rotary_dim: cfg.rotary_dim,
                        qk_norm: has(i, &["self_attn.q_norm.weight"]),
                        qkv_bias: has(i, &["self_attn.q_proj.bias"]),
                        output_gate: cfg.attn_output_gate,
                        yarn: cfg.rope_scaling.is_some(),
                        window: None,
                        rel_bias: None,
                        sinks: false,
                        log_scale: false,
                        clip: false,
                        value_norm: false,
                        kv_conv: None,
                        select: cfg.indexer.map(|x| Selector { heads: x.heads, dim: x.dim, compress: x.ratio, budget: x.budget }),
                    })
                };
                let ffn = if cfg.is_moe_layer(i) {
                    let shared = (cfg.n_shared > 0 || has(i, &["mlp.shared_expert.gate_proj.weight"])).then(|| {
                        (cfg.n_shared.max(1), cfg.shared_intermediate, has(i, &["mlp.shared_expert_gate.weight"]))
                    });
                    Ffn::Moe(Moe {
                        experts: cfg.n_experts,
                        top_k: cfg.top_k,
                        inter: cfg.moe_intermediate,
                        scoring: match cfg.scoring {
                            Scoring::Softmax => "softmax",
                            Scoring::Sigmoid => "sigmoid",
                        },
                        renormalize: cfg.norm_topk_prob,
                        scale: cfg.routed_scaling,
                        groups: (cfg.n_group > 1).then_some((cfg.n_group, cfg.topk_group)),
                        router_bias: has(i, &["mlp.gate.bias", "mlp.e_score_correction_bias"]),
                        shared,
                        caps: None,
                    })
                } else {
                    Ffn::Dense { inter: cfg.intermediate }
                };
                let mut extras = Vec::new();
                if cfg.ple_layer == Some(i) {
                    // The n-gram geometry lives in the table's metadata; the
                    // description names the block and where it acts.
                    extras.push(Extra::NgramEmbedding { order: 0, heads: 0, dim: 0, conv: 0 });
                }
                Layer { mixer, ffn, extras }
            })
            .collect();
        ModelDesc {
            engine: Engine::General,
            hidden: cfg.hidden,
            vocab: cfg.vocab,
            residual: if cfg.hc > 1 {
                Residual::Hyper { streams: cfg.hc, lowrank: cfg.hc_low }
            } else {
                Residual::Plain
            },
            zero_centered_norm: cfg.zero_centered_norm,
            layers,
            looped: None,
            tied_head: tied,
            softcap: None,
            by_name: cfg.by_name.clone(),
        }
    }

    /// The looped engine's models (Inkling).
    pub fn from_loop(c: &LoopConfig) -> ModelDesc {
        let layers = (0..c.n_layers)
            .map(|i| {
                let local = c.local.get(i).copied().unwrap_or(false);
                let (heads, kv_heads, head_dim) = if local {
                    (c.local_heads, c.local_kv_heads, c.local_head_dim)
                } else {
                    (c.heads, c.kv_heads, c.head_dim)
                };
                let mixer = Mixer::Attention(Attention {
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim: 0,
                    qk_norm: false,
                    qkv_bias: false,
                    output_gate: true,
                    yarn: false,
                    window: local.then_some(c.window),
                    rel_bias: Some((c.d_rel, c.rel_extent)),
                    sinks: true,
                    log_scale: c.log_alpha != 0.0,
                    clip: c.qk_clip > 0.0,
                    value_norm: c.value_norm,
                    kv_conv: Some(c.conv_width),
                    select: None,
                });
                let ffn = Ffn::Moe(Moe {
                    experts: c.n_experts,
                    top_k: c.top_k,
                    inter: c.inter,
                    scoring: "sigmoid",
                    renormalize: true,
                    scale: c.route_scale,
                    groups: None,
                    router_bias: c.gate_bias,
                    shared: None,
                    caps: Some((c.gate_cap, c.up_cap)),
                });
                Layer { mixer, ffn, extras: vec![Extra::PostConv { width: c.conv_width }] }
            })
            .collect();
        ModelDesc {
            engine: Engine::Looped,
            hidden: c.hidden,
            vocab: c.vocab,
            residual: Residual::DepthMix { block: c.block, normalize: c.normalize_values },
            zero_centered_norm: false,
            layers,
            looped: c.looped.as_ref().map(|l| Loop { start: l.start, end: l.end, passes: l.passes }),
            tied_head: false,
            softcap: (c.softcap > 0.0).then_some(c.softcap),
            by_name: Vec::new(),
        }
    }

    /// Qwen4 (`qwen4exp` GGUF), read by the host-first decoder in `qwen4.rs`.
    pub fn from_qwen4(c: &crate::qwen4::Config) -> ModelDesc {
        let layers = (0..c.n_layers)
            .map(|i| {
                let mixer = if c.linear.get(i).copied().unwrap_or(false) {
                    Mixer::Gdn { k_heads: c.lin_k_heads, v_heads: c.lin_v_heads, k_dim: c.lin_k_dim, v_dim: c.lin_v_dim, conv: c.lin_conv }
                } else {
                    Mixer::Attention(Attention {
                        heads: c.n_heads,
                        kv_heads: c.n_kv,
                        head_dim: c.head_dim,
                        rotary_dim: c.rope_dim,
                        qk_norm: true,
                        qkv_bias: false,
                        output_gate: true,
                        yarn: false,
                        window: None,
                        rel_bias: None,
                        sinks: false,
                        log_scale: false,
                        clip: false,
                        value_norm: false,
                        kv_conv: None,
                        select: (c.indexer_budget > 0).then_some(Selector {
                            heads: c.indexer_heads,
                            dim: c.indexer_dim,
                            compress: c.indexer_ratio,
                            budget: c.indexer_budget,
                        }),
                    })
                };
                let ffn = Ffn::Moe(Moe {
                    experts: c.n_experts,
                    top_k: c.top_k,
                    inter: c.moe_inter,
                    scoring: "softmax",
                    renormalize: true,
                    scale: 1.0,
                    groups: None,
                    router_bias: false,
                    shared: (c.shared_inter > 0).then_some((1, c.shared_inter, true)),
                    caps: None,
                });
                let mut extras = Vec::new();
                if i == c.ple_layer {
                    extras.push(Extra::NgramEmbedding {
                        order: c.ngram,
                        heads: c.heads_per_ngram,
                        dim: c.ple_dim,
                        conv: c.ple_conv,
                    });
                }
                Layer { mixer, ffn, extras }
            })
            .collect();
        ModelDesc {
            engine: Engine::Qwen4Host,
            hidden: c.hidden,
            vocab: c.vocab,
            residual: Residual::Hyper { streams: c.hc, lowrank: c.hc_low },
            zero_centered_norm: false,
            layers,
            looped: None,
            tied_head: false,
            softcap: None,
            by_name: Vec::new(),
        }
    }
}

impl fmt::Display for Mixer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Mixer::Gdn { k_heads, v_heads, k_dim, v_dim, conv } => {
                write!(f, "gdn(k {k_heads}x{k_dim}, v {v_heads}x{v_dim}, conv {conv})")
            }
            Mixer::Mla { heads, q_lora, kv_lora, qk_nope, qk_rope, v_head } => write!(
                f,
                "mla({heads} heads, q_lora {q_lora}, kv_lora {kv_lora}, qk {qk_nope}+{qk_rope}, v {v_head})"
            ),
            Mixer::Attention(a) => {
                write!(f, "attention({}q/{}kv x {}", a.heads, a.kv_heads, a.head_dim)?;
                let mut opt = |s: String| write!(f, ", {s}");
                if a.rotary_dim > 0 && a.rotary_dim != a.head_dim {
                    opt(format!("rope {}", a.rotary_dim))?;
                } else if a.rotary_dim == 0 {
                    opt("no rope".into())?;
                }
                if a.yarn {
                    opt("yarn".into())?;
                }
                if a.qk_norm {
                    opt("qk-norm".into())?;
                }
                if a.qkv_bias {
                    opt("qkv-bias".into())?;
                }
                if a.output_gate {
                    opt("out-gate".into())?;
                }
                if let Some(w) = a.window {
                    opt(format!("window {w}"))?;
                }
                if let Some((d, e)) = a.rel_bias {
                    opt(format!("rel-bias {d}x{e}"))?;
                }
                if a.sinks {
                    opt("sinks".into())?;
                }
                if a.log_scale {
                    opt("log-scale".into())?;
                }
                if a.clip {
                    opt("clip".into())?;
                }
                if a.value_norm {
                    opt("v-norm".into())?;
                }
                if let Some(k) = a.kv_conv {
                    opt(format!("kv-conv {k}"))?;
                }
                if let Some(s) = &a.select {
                    opt(format!("select top {} of /{} ({}x{})", s.budget, s.compress, s.heads, s.dim))?;
                }
                write!(f, ")")
            }
        }
    }
}

impl fmt::Display for Ffn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ffn::Dense { inter } => write!(f, "mlp({inter})"),
            Ffn::Moe(m) => {
                write!(f, "moe({} x {}, top {}, {}", m.experts, m.inter, m.top_k, m.scoring)?;
                if m.renormalize {
                    write!(f, ", renorm")?;
                }
                if m.scale != 1.0 {
                    write!(f, ", scale {}", m.scale)?;
                }
                if let Some((g, k)) = m.groups {
                    write!(f, ", groups {g}/{k}")?;
                }
                if m.router_bias {
                    write!(f, ", router-bias")?;
                }
                if let Some((n, inter, gated)) = m.shared {
                    write!(f, ", shared {n}x{inter}{}", if gated { " gated" } else { "" })?;
                }
                if let Some((g, u)) = m.caps {
                    write!(f, ", caps {g}/{u}")?;
                }
                write!(f, ")")
            }
        }
    }
}

impl fmt::Display for Extra {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Extra::NgramEmbedding { order: 0, .. } => write!(f, "ngram-embed"),
            Extra::NgramEmbedding { order, heads, dim, conv } => {
                write!(f, "ngram-embed(order {order}, {heads} heads, {dim}, conv {conv})")
            }
            Extra::PostConv { width } => write!(f, "post-conv {width}"),
        }
    }
}

impl fmt::Display for Layer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + {}", self.mixer, self.ffn)?;
        for e in &self.extras {
            write!(f, " + {e}")?;
        }
        Ok(())
    }
}

impl fmt::Display for ModelDesc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let engine = match self.engine {
            Engine::General => "general",
            Engine::Looped => "looped",
            Engine::Qwen4Host => "qwen4 (host-first)",
        };
        writeln!(f, "engine:   {engine}")?;
        let residual = match &self.residual {
            Residual::Plain => "plain".to_string(),
            Residual::DepthMix { block, normalize } => {
                format!("depth-mix (blocks of {block}{})", if *normalize { ", normalized" } else { "" })
            }
            Residual::Hyper { streams, lowrank } => format!("hyper ({streams} streams, rank {lowrank})"),
        };
        writeln!(f, "residual: {residual}")?;
        writeln!(
            f,
            "embed:    {} x {}{}",
            self.vocab,
            self.hidden,
            if self.zero_centered_norm { "  (norms zero-centered)" } else { "" }
        )?;
        // Layers, with repeating patterns folded: "[a, a, a, b] x10". Extras that
        // every layer has stay in the signature; one-off extras (Qwen4's n-gram
        // embedding at a single layer) are listed after, so they do not break
        // the pattern.
        let everywhere = |e: &Extra| self.layers.iter().all(|l| l.extras.contains(e));
        let sigs: Vec<String> = self
            .layers
            .iter()
            .map(|l| {
                let mut s = format!("{} + {}", l.mixer, l.ffn);
                for e in l.extras.iter().filter(|e| everywhere(e)) {
                    s += &format!(" + {e}");
                }
                s
            })
            .collect();
        let mut i = 0;
        while i < sigs.len() {
            let mut best = (1, 1); // (period, repeats)
            for p in 1..=8.min(sigs.len() - i) {
                let mut k = 1;
                while i + (k + 1) * p <= sigs.len() && sigs[i + k * p..i + (k + 1) * p] == sigs[i..i + p] {
                    k += 1;
                }
                if k > 1 && k * p > best.0 * best.1 {
                    best = (p, k);
                }
            }
            let (p, k) = best;
            let span = p * k;
            let range = if span == 1 { format!("{i}") } else { format!("{}-{}", i, i + span - 1) };
            if k > 1 && p > 1 {
                writeln!(f, "layers {range}: {k} x [")?;
                for s in &sigs[i..i + p] {
                    writeln!(f, "    {s}")?;
                }
                writeln!(f, "  ]")?;
            } else if k > 1 {
                writeln!(f, "layers {range}: {}", sigs[i])?;
            } else {
                writeln!(f, "layer  {range}: {}", sigs[i])?;
            }
            i += span;
        }
        for (i, l) in self.layers.iter().enumerate() {
            for e in l.extras.iter().filter(|e| !everywhere(e)) {
                writeln!(f, "+ layer {i}: {e}")?;
            }
        }
        if let Some(l) = &self.looped {
            writeln!(f, "loop:     layers {}-{} run {} times", l.start, l.end.saturating_sub(1), l.passes)?;
        }
        write!(f, "head:     {}", if self.tied_head { "tied to the embedding" } else { "separate" })?;
        if let Some(c) = self.softcap {
            write!(f, ", softcap {c}")?;
        }
        writeln!(f)?;
        for n in &self.by_name {
            writeln!(f, "by name:  {n}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(name: &str) -> Option<PathBuf> {
        let root = std::env::var_os("WEAVER_HF_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/hf")));
        let d = root.join(name);
        d.join("config.json").is_file().then_some(d)
    }

    #[test]
    fn a_dense_qwen2_is_plain_attention_and_mlp() {
        let Some(d) = fixture("Qwen2.5-0.5B") else { return };
        let m = ModelDesc::of_dir(&d).unwrap();
        assert_eq!(m.engine, Engine::General);
        assert_eq!(m.residual, Residual::Plain);
        assert!(m.layers.iter().all(|l| matches!(l.ffn, Ffn::Dense { .. })));
        let Mixer::Attention(a) = &m.layers[0].mixer else { panic!("{m}") };
        assert!(a.qkv_bias, "Qwen2 has q/k/v biases\n{m}");
        assert!(!a.qk_norm);
        // 24 identical layers fold into one line.
        assert!(m.to_string().contains("layers 0-23:"), "{m}");
    }

    #[test]
    fn a_moe_fixture_has_moe_layers() {
        let Some(d) = fixture("Qwen3MoeForCausalLM") else { return };
        let m = ModelDesc::of_dir(&d).unwrap();
        assert!(m.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe(_))), "{m}");
        let Mixer::Attention(a) = &m.layers[0].mixer else { panic!("{m}") };
        assert!(a.qk_norm, "Qwen3 has q/k norms\n{m}");
    }

    #[test]
    fn a_looped_fixture_shows_its_loop_and_depth_mixture() {
        let Some(d) = fixture("tiny-inkling2-loop") else { return };
        let m = ModelDesc::of_dir(&d).unwrap();
        assert_eq!(m.engine, Engine::Looped);
        assert!(matches!(m.residual, Residual::DepthMix { .. }), "{m}");
        assert!(m.looped.is_some(), "{m}");
        assert!(m.to_string().contains("loop:"), "{m}");
    }

    #[test]
    fn hybrid_patterns_fold_into_a_repeat() {
        // Qwen3.5's 3 x GatedDeltaNet + 1 x attention, from a config alone.
        let j = weaver_model::json::Json::parse(
            r#"{"model_type":"qwen3_5_moe","hidden_size":64,"num_hidden_layers":8,"num_attention_heads":4,
            "num_key_value_heads":2,"head_dim":16,"vocab_size":100,"intermediate_size":128,
            "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":32,
            "shared_expert_intermediate_size":32,"linear_num_key_heads":2,"linear_key_head_dim":16,
            "linear_num_value_heads":4,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,
            "layer_types":["linear_attention","linear_attention","linear_attention","full_attention",
                           "linear_attention","linear_attention","linear_attention","full_attention"]}"#,
        )
        .unwrap();
        let cfg = ArchConfig::from_json(&j).unwrap();
        let m = ModelDesc::from_arch(&cfg, &|_, _| false, true);
        let s = m.to_string();
        assert!(s.contains("layers 0-7: 2 x ["), "{s}");
        assert!(s.contains("gdn("), "{s}");
        // Both name-based decisions of the qwen3_5 family are reported.
        assert_eq!(m.by_name.len(), 2, "{s}");
        assert!(s.contains("by name:"), "{s}");
    }
}
