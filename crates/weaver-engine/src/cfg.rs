//! One config shape for every family.
//!
//! A "family" is not a type here, it is a set of flags: which scoring function
//! the router uses, whether top-k weights are renormalized, whether attention is
//! GQA or MLA. The flags are read from `config.json` by key aliasing, so a new
//! family that reuses existing conventions needs no code.
//!
//! Defaults are chosen to match what the real checkpoints do, and an absent key
//! is not the same as `false`: Mixtral's config ships without `norm_topk_prob`
//! yet its reference implementation renormalizes the top-k weights (measured
//! against transformers: renormalizing matches to 2e-9, leaving them raw is 49%
//! off the block output), while OLMoE and Qwen2-MoE really do leave them raw.
//! Getting this wrong shrinks the block output — a silent-wrong-answer bug.

use std::io;
use std::path::Path;

use weaver_model::json::Json;

use crate::math::RopeScaling;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scoring {
    /// `softmax(all logits)` then top-k — Mixtral, OLMoE, Qwen2/3-MoE.
    Softmax,
    /// `sigmoid(logit)` then top-k — DeepSeek V2/V3.
    Sigmoid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Separate q/k/v projections, heads share KV heads.
    Gqa,
    /// DeepSeek multi-head latent attention: low-rank q and compressed KV.
    Mla,
}

/// Token mixer for one layer. Qwen3.5 interleaves softmax attention with
/// GatedDeltaNet in the same stack (3 linear : 1 full), so `AttnKind` — one value
/// for the whole model — is no longer enough to describe a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention with a growing KV cache.
    Full,
    /// GatedDeltaNet: fixed-size recurrent state, no cache growth.
    Linear,
}

fn us(j: &Json, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|k| j.get(k).and_then(|v| v.as_usize()))
}

fn fs(j: &Json, keys: &[&str]) -> Option<f32> {
    keys.iter().find_map(|k| j.get(k).and_then(|v| v.as_f64()).map(|v| v as f32))
}

fn b(j: &Json, keys: &[&str]) -> Option<bool> {
    keys.iter()
        .find_map(|k| j.get(k).and_then(|v| if let Json::Bool(x) = v { Some(*x) } else { None }))
}

/// `rope_scaling` for the one extension this engine implements.
///
/// Only `yarn` is recognised. An unknown type returns `None` rather than an
/// error: a model that asks for something unimplemented then decodes with plain
/// rope, which is what it did before this key was read at all — the difference is
/// that `ArchConfig::rope_scaling` now says so instead of the parser hiding it.
fn parse_rope_scaling(r: &Json) -> Option<RopeScaling> {
    // `type` is the old spelling, `rope_type` the one inside `rope_parameters`.
    let ty = r.get("type").or_else(|| r.get("rope_type"));
    if ty.and_then(|v| v.as_str()) != Some("yarn") {
        return None;
    }
    let factor = fs(r, &["factor"])?;
    if factor <= 1.0 {
        return None;
    }
    let mscale = fs(r, &["mscale"]).unwrap_or(1.0);
    let mscale_all = fs(r, &["mscale_all_dim"]).unwrap_or(1.0);
    Some(RopeScaling {
        factor,
        beta_fast: fs(r, &["beta_fast"]).unwrap_or(32.0),
        beta_slow: fs(r, &["beta_slow"]).unwrap_or(1.0),
        orig_max: us(r, &["original_max_position_embeddings"]).unwrap_or(4096),
        attn_factor: RopeScaling::mscale(factor, mscale_all) / RopeScaling::mscale(factor, mscale),
    })
}

/// Model types that renormalize top-k weights by default, i.e. when the config
/// omits `norm_topk_prob`. Only Mixtral does this.
fn renormalizes_by_default(j: &Json) -> bool {
    // Mixtral and Qwen3.5-MoE both renormalize the top-k weights. Qwen3-MoE says
    // so in `norm_topk_prob`, which is why it is not in this list.
    match j.get("model_type").and_then(|v| v.as_str()) {
        Some("mixtral") => true,
        Some(t) => t.starts_with("qwen3_5"),
        None => false,
    }
}

/// Qwen4's QSA indexer: `heads` query heads of `dim` score pooled keys
/// (`ratio` tokens per block); attention reads at most `budget` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexer {
    pub heads: usize,
    pub dim: usize,
    pub ratio: usize,
    pub budget: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArchConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// `rope_scaling: {"type":"yarn", ...}`, or `None` for plain rope.
    pub rope_scaling: Option<RopeScaling>,
    pub intermediate: usize,
    pub kind: AttnKind,

    /// 0 for a dense model.
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub n_shared: usize,
    pub shared_intermediate: usize,
    pub scoring: Scoring,
    pub norm_topk_prob: bool,
    pub routed_scaling: f32,
    pub n_group: usize,
    pub topk_group: usize,
    /// Layers `< first_dense` are dense; then every `moe_freq`-th layer is MoE.
    pub first_dense: usize,
    pub moe_freq: usize,
    /// Qwen2/3-MoE's schedule: layer `i` is sparse when `(i + 1) % sparse_step
    /// == 0` and `i` is not in `mlp_only` (`decoder_sparse_step`,
    /// `mlp_only_layers`). Released checkpoints use 1 and `[]`.
    pub sparse_step: usize,
    pub mlp_only: Vec<usize>,

    /// MLA dimensions (unused for GQA).
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,

    /// One entry per layer: `true` = GatedDeltaNet. Empty = every layer is full
    /// attention, which is every family older than Qwen3.5.
    pub linear_layers: Vec<bool>,
    /// GatedDeltaNet geometry, all zero when the checkpoint has no such layer.
    pub lin_k_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_heads: usize,
    pub lin_v_dim: usize,
    pub lin_conv: usize,
    /// The full-attention `q_proj` writes `[q, gate]` per head (Qwen3.5).
    pub attn_output_gate: bool,
    /// Rotated width per head; `head_dim` unless `partial_rotary_factor` < 1.
    pub rotary_dim: usize,
    /// Norms are stored around zero and applied as `x * (1 + w)` (Qwen3.5).
    pub zero_centered_norm: bool,
    /// Values taken from the model's *name* (`model_type`) rather than from a
    /// property the config states. Each one is a place where a new release could
    /// silently get the wrong behaviour; `weaver inspect` lists them.
    pub by_name: Vec<&'static str>,
    /// Hyper-connection streams (`hc_count`); 0 is the plain residual.
    pub hc: usize,
    /// The streams' low-rank mixing width (`hc_lowrank`).
    pub hc_low: usize,
    /// The layer (0-based) that adds hashed n-gram embeddings (`ple_layer_ids`,
    /// which the reference config counts from 1).
    pub ple_layer: Option<usize>,
    /// The sparse-attention selector on full-attention layers.
    pub indexer: Option<Indexer>,
    /// The GatedDeltaNet output gate (`output_gate_type`, else `hidden_act`):
    /// `norm(o) * act(z)`. Qwen3.5 uses silu, Qwen4 sigmoid.
    pub lin_gate_sigmoid: bool,
}

impl ArchConfig {
    pub fn from_dir(dir: impl AsRef<Path>) -> io::Result<Self> {
        let p = dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&p)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", p.display())))?;
        let j = Json::parse(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut c = Self::from_json(&j)?;
        // A qwen4exp GGUF import wrote its config.json before the engine read
        // these keys; its GGUF header has them.
        if c.hc == 0 {
            let src = crate::qwen4::source_dir(dir.as_ref());
            if let Some(Ok(Some(q))) = src.as_deref().map(crate::qwen4::Config::from_dir) {
                c.hc = q.hc;
                c.hc_low = q.hc_low;
                // Its config.json predates `output_gate_type`, and the GGUF
                // header has no key for it: the architecture fixes it.
                if !c.lin_gate_sigmoid {
                    c.lin_gate_sigmoid = true;
                    c.by_name.push("GatedDeltaNet sigmoid output gate (qwen4exp GGUF)");
                }
                c.ple_layer = Some(q.ple_layer);
                c.indexer = (q.indexer_budget > 0).then_some(Indexer {
                    heads: q.indexer_heads,
                    dim: q.indexer_dim,
                    ratio: q.indexer_ratio,
                    budget: q.indexer_budget,
                });
            }
        }
        Ok(c)
    }

    pub fn from_json(j: &Json) -> io::Result<Self> {
        let err = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        // A multimodal checkpoint nests the text stack under `text_config`. Every
        // parameter the decoder cares about lives in there, so descend once here
        // rather than teach each lookup about it.
        let j = j.get("text_config").unwrap_or(j);
        let hidden = us(j, &["hidden_size", "d_model"]).ok_or_else(|| err("no hidden_size"))?;
        let n_layers = us(j, &["num_hidden_layers", "n_layers"]).ok_or_else(|| err("no num_hidden_layers"))?;
        let n_heads = us(j, &["num_attention_heads"]).ok_or_else(|| err("no num_attention_heads"))?;
        let n_kv_heads = us(j, &["num_key_value_heads"]).unwrap_or(n_heads);
        let head_dim = us(j, &["head_dim"]).filter(|d| *d > 0).unwrap_or(hidden / n_heads);
        if head_dim * n_heads != hidden && us(j, &["head_dim"]).is_none() {
            return Err(err("hidden_size is not n_heads * head_dim"));
        }
        let intermediate = us(j, &["intermediate_size", "ffn_dim"])
            .or_else(|| us(j, &["moe_intermediate_size"]))
            .ok_or_else(|| err("no intermediate_size"))?;

        // MLA is detected by the presence of the compressed-KV rank, which no
        // GQA family has. That keeps detection a property of the config rather
        // than a list of model_type strings to maintain.
        let kv_lora = us(j, &["kv_lora_rank"]).unwrap_or(0);
        let kind = if kv_lora > 0 { AttnKind::Mla } else { AttnKind::Gqa };

        let n_experts = us(j, &["num_local_experts", "n_routed_experts", "num_experts"]).unwrap_or(0);
        let n_shared = us(j, &["n_shared_experts"]).unwrap_or(0);
        let moe_intermediate = us(j, &["moe_intermediate_size"])
            .or_else(|| us(j, &["expert_intermediate_size"]))
            .unwrap_or(intermediate);
        let shared_intermediate = us(j, &["shared_expert_intermediate_size"])
            .filter(|x| *x > 0)
            .unwrap_or(moe_intermediate * n_shared.max(1));

        let scoring = if j.get("scoring_func").and_then(|v| v.as_str()) == Some("sigmoid") {
            Scoring::Sigmoid
        } else {
            Scoring::Softmax
        };

        // Qwen3.5 keeps its rope settings in `rope_parameters` (new name, same
        // contents) and rotates only `partial_rotary_factor` of each head.
        let rope_params = j.get("rope_parameters");
        let theta = fs(j, &["rope_theta"])
            .or_else(|| rope_params.and_then(|r| fs(r, &["rope_theta"])))
            .unwrap_or(10_000.0);
        let scaling = j
            .get("rope_scaling")
            .and_then(parse_rope_scaling)
            .or_else(|| rope_params.and_then(parse_rope_scaling));
        let partial = rope_params
            .and_then(|r| fs(r, &["partial_rotary_factor"]))
            .or_else(|| fs(j, &["partial_rotary_factor"]))
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let rotary_dim = (((head_dim as f32) * partial) as usize).max(2) & !1;

        let linear_layers: Vec<bool> = j
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|t| t.as_str() == Some("linear_attention")).collect())
            .unwrap_or_default();

        // Qwen3.5's RMSNorm is zero-centered: it stores `w` around 0 and applies
        // `x * (1 + w)`. Folded in at load, so the runtime stays `x * w`.
        let zero_centered_norm = j
            .get("model_type")
            .and_then(|v| v.as_str())
            .map_or(false, |t| t.starts_with("qwen3_5"));
        let mut by_name = Vec::new();
        if zero_centered_norm {
            by_name.push("zero-centered norms (model_type qwen3_5*)");
        }
        if n_experts > 0 && b(j, &["norm_topk_prob"]).is_none() && renormalizes_by_default(j) {
            by_name.push("top-k renormalization (model_type mixtral / qwen3_5*)");
        }

        Ok(Self {
            hidden,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab: us(j, &["vocab_size"]).unwrap_or(0),
            rms_eps: fs(j, &["rms_norm_eps", "layer_norm_eps"]).unwrap_or(1e-6),
            rope_theta: theta,
            rope_scaling: scaling,
            intermediate,
            kind,
            n_experts,
            top_k: us(j, &["num_experts_per_tok", "moe_top_k"]).unwrap_or(1).max(1),
            moe_intermediate,
            n_shared,
            shared_intermediate,
            scoring,
            norm_topk_prob: b(j, &["norm_topk_prob"]).unwrap_or_else(|| renormalizes_by_default(j)),
            routed_scaling: fs(j, &["routed_scaling_factor"]).unwrap_or(1.0),
            n_group: us(j, &["n_group"]).unwrap_or(0),
            topk_group: us(j, &["topk_group"]).unwrap_or(0),
            first_dense: us(j, &["first_k_dense_replace"]).unwrap_or(0),
            moe_freq: us(j, &["moe_layer_freq"]).unwrap_or(1).max(1),
            sparse_step: us(j, &["decoder_sparse_step"]).unwrap_or(1).max(1),
            mlp_only: j
                .get("mlp_only_layers")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_usize()).collect())
                .unwrap_or_default(),
            q_lora: us(j, &["q_lora_rank"]).unwrap_or(0),
            kv_lora,
            qk_nope: us(j, &["qk_nope_head_dim"]).unwrap_or(0),
            qk_rope: us(j, &["qk_rope_head_dim"]).unwrap_or(0),
            v_head: us(j, &["v_head_dim"]).unwrap_or(0),
            linear_layers,
            lin_k_heads: us(j, &["linear_num_key_heads"]).unwrap_or(0),
            lin_k_dim: us(j, &["linear_key_head_dim"]).unwrap_or(0),
            lin_v_heads: us(j, &["linear_num_value_heads"]).unwrap_or(0),
            lin_v_dim: us(j, &["linear_value_head_dim"]).unwrap_or(0),
            lin_conv: us(j, &["linear_conv_kernel_dim"]).unwrap_or(0),
            attn_output_gate: b(j, &["attn_output_gate"]).unwrap_or(false),
            rotary_dim,
            zero_centered_norm,
            by_name,
            lin_gate_sigmoid: j
                .get("output_gate_type")
                .and_then(|v| v.as_str())
                .or_else(|| j.get("hidden_act").and_then(|v| v.as_str()))
                == Some("sigmoid"),
            hc: us(j, &["hc_count"]).filter(|&n| n > 1).unwrap_or(0),
            hc_low: us(j, &["hc_lowrank"]).unwrap_or(0),
            ple_layer: j
                .get("ple_layer_ids")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_usize())
                .and_then(|l| l.checked_sub(1)),
            indexer: match (us(j, &["indexer_n_heads"]), us(j, &["indexer_head_dim"]), us(j, &["compress_ratio"]), us(j, &["indexer_budget"])) {
                (Some(heads), Some(dim), Some(ratio), Some(budget)) if budget > 0 => Some(Indexer { heads, dim, ratio, budget }),
                _ => None,
            },
        })
    }

    /// Token mixer for layer `i`.
    pub fn layer_kind(&self, i: usize) -> LayerKind {
        if self.linear_layers.get(i).copied().unwrap_or(false) {
            LayerKind::Linear
        } else {
            LayerKind::Full
        }
    }

    /// The sparse-attention selector's geometry, when the model has one.
    pub fn qsa_spec(&self) -> Option<crate::blocks::qsa::QsaSpec> {
        self.indexer.map(|x| crate::blocks::qsa::QsaSpec {
            hidden: self.hidden,
            eps: self.rms_eps,
            rope_dim: self.rotary_dim.min(self.head_dim),
            theta: self.rope_theta,
            heads: x.heads,
            dim: x.dim,
            ratio: x.ratio,
            budget: x.budget,
        })
    }

    pub fn has_linear_attention(&self) -> bool {
        self.linear_layers.iter().any(|l| *l)
    }

    /// Is layer `i` sparse? DeepSeek-style models put dense layers first, so
    /// this is a schedule, not a boolean.
    pub fn is_moe_layer(&self, i: usize) -> bool {
        if self.n_experts == 0 || i < self.first_dense || self.mlp_only.contains(&i) {
            return false;
        }
        (i + 1) % self.sparse_step == 0 && (i - self.first_dense) % self.moe_freq == 0
    }

    /// Score multiplier that travels with `rope_scaling` (1.0 without it).
    pub fn rope_attn_factor(&self) -> f32 {
        self.rope_scaling.map_or(1.0, |r| r.attn_factor)
    }

    /// Query width for GQA heads.
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.n_layers == 0 || self.n_heads == 0 {
            return Err("zero hidden/layers/heads".into());
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err(format!("{} heads not divisible by {} kv heads", self.n_heads, self.n_kv_heads));
        }
        if self.top_k > self.n_experts && self.n_experts > 0 {
            return Err(format!("top_k {} > n_experts {}", self.top_k, self.n_experts));
        }
        if self.kind == AttnKind::Mla && (self.qk_nope == 0 || self.qk_rope == 0 || self.v_head == 0) {
            return Err("MLA config missing qk_nope_head_dim/qk_rope_head_dim/v_head_dim".into());
        }
        if self.has_linear_attention()
            && (self.lin_k_heads == 0
                || self.lin_k_dim == 0
                || self.lin_v_heads == 0
                || self.lin_v_dim == 0
                || self.lin_conv == 0)
        {
            return Err("linear_attention layers but no linear_* geometry in config".into());
        }
        if self.has_linear_attention() && self.linear_layers.len() != self.n_layers {
            return Err(format!(
                "layer_types has {} entries, num_hidden_layers is {}",
                self.linear_layers.len(),
                self.n_layers
            ));
        }
        if self.rotary_dim > self.head_dim || self.rotary_dim % 2 != 0 || self.rotary_dim < 2 {
            return Err(format!("rotary_dim {} is not an even 2..={}", self.rotary_dim, self.head_dim));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> ArchConfig {
        ArchConfig::from_json(&Json::parse(s).unwrap()).unwrap()
    }

    #[test]
    fn qwen3_5_hybrid_reads_text_config_and_per_layer_types() {
        let c = p(r#"{"model_type":"qwen3_5_moe","text_config":{
            "hidden_size":64,"num_hidden_layers":4,"num_attention_heads":4,
            "num_key_value_heads":2,"head_dim":16,"vocab_size":100,
            "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":32,
            "shared_expert_intermediate_size":32,"attn_output_gate":true,
            "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
            "linear_num_key_heads":2,"linear_key_head_dim":8,
            "linear_num_value_heads":4,"linear_value_head_dim":8,
            "linear_conv_kernel_dim":4,
            "rope_parameters":{"rope_theta":10000000.0,"partial_rotary_factor":0.25,"rope_type":"default"}
        }}"#);
        assert_eq!(c.n_layers, 4, "text_config is descended into");
        assert_eq!(c.layer_kind(0), LayerKind::Linear);
        assert_eq!(c.layer_kind(3), LayerKind::Full);
        assert_eq!((c.lin_k_heads, c.lin_k_dim, c.lin_v_heads, c.lin_v_dim, c.lin_conv), (2, 8, 4, 8, 4));
        assert!(c.attn_output_gate);
        assert_eq!(c.rotary_dim, 4, "0.25 of head_dim 16");
        assert_eq!(c.rope_theta, 10_000_000.0, "theta now lives in rope_parameters");
    }

    #[test]
    fn mixtral_and_olmoe_differ_only_in_flags() {
        let mixtral = p(r#"{"model_type":"mixtral","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":2,"num_local_experts":4,"num_experts_per_tok":2,
            "num_attention_heads":4,"num_key_value_heads":2,"vocab_size":32000}"#);
        assert_eq!(mixtral.n_experts, 4);
        assert_eq!(mixtral.moe_intermediate, 128, "Mixtral has no moe_intermediate_size");
        assert_eq!(mixtral.head_dim, 16);
        // Measured against transformers: renormalized matches to 2e-9.
        assert!(mixtral.norm_topk_prob, "Mixtral renormalizes top-k weights");
        let olmoe = p(r#"{"model_type":"olmoe","hidden_size":64,"intermediate_size":128,
            "num_hidden_layers":2,"num_local_experts":4,"num_experts_per_tok":2,
            "num_attention_heads":4,"num_key_value_heads":2,"vocab_size":32000}"#);
        assert!(!olmoe.norm_topk_prob, "OLMoE leaves the top-k weights raw");
        assert_eq!(mixtral.scoring, Scoring::Softmax);
        assert!(mixtral.is_moe_layer(0));
    }

    #[test]
    fn deepseek_detects_mla_and_dense_first_layers() {
        let ds = p(r#"{"hidden_size":8,"intermediate_size":128,"moe_intermediate_size":2048,
            "num_hidden_layers":2,"n_routed_experts":4,"n_shared_experts":1,
            "num_experts_per_tok":2,"num_attention_heads":2,"num_key_value_heads":2,
            "q_lora_rank":1536,"kv_lora_rank":512,"qk_nope_head_dim":128,
            "qk_rope_head_dim":64,"v_head_dim":128,"first_k_dense_replace":3,
            "scoring_func":"sigmoid","norm_topk_prob":true,"routed_scaling_factor":2.5,
            "n_group":2,"topk_group":4,"vocab_size":129280}"#);
        assert_eq!(ds.kind, AttnKind::Mla);
        assert_eq!(ds.scoring, Scoring::Sigmoid);
        assert_eq!(ds.norm_topk_prob, true);
        assert_eq!(ds.routed_scaling, 2.5);
        // first_k_dense_replace=3 on a 2-layer model means no MoE layers at all.
        assert!(!ds.is_moe_layer(0) && !ds.is_moe_layer(1));
        assert_eq!(ds.shared_intermediate, 2048, "1 shared expert x moe width");
    }

    #[test]
    fn yarn_rope_scaling_is_read_and_plain_rope_is_not() {
        // The published DeepSeek shape: `factor` is an integer in the file, which
        // must still parse, and both mscales are 1.0 so the score multiplier is a
        // no-op. A config that sets it would be carried, not ignored.
        let ds = p(r#"{"hidden_size":8,"intermediate_size":128,"num_hidden_layers":2,
            "num_attention_heads":2,"q_lora_rank":16,"kv_lora_rank":8,
            "qk_nope_head_dim":8,"qk_rope_head_dim":64,"v_head_dim":8,
            "rope_scaling":{"type":"yarn","factor":40,"beta_fast":32,"beta_slow":1,
            "original_max_position_embeddings":4096,"mscale":1.0,"mscale_all_dim":1.0}}"#);
        let y = ds.rope_scaling.expect("yarn must parse");
        assert_eq!(y.factor, 40.0);
        assert_eq!(y.beta_fast, 32.0);
        assert_eq!(y.beta_slow, 1.0);
        assert_eq!(y.orig_max, 4096);
        assert_eq!(ds.rope_attn_factor(), 1.0);
        // And it reaches the frequencies: the slowest dimension is scaled by the
        // factor, the fastest is untouched.
        let plain = 10_000f32.powf(-2.0 * 31.0 / 64.0);
        assert!((y.inv_freq(31, 64, 10_000.0) - plain / 40.0).abs() < 1e-12);
        assert_eq!(y.inv_freq(0, 64, 10_000.0), 1.0);

        let llama = p(r#"{"hidden_size":16,"intermediate_size":64,"num_hidden_layers":2,
            "num_attention_heads":4,"num_key_value_heads":4,"vocab_size":100}"#);
        assert!(llama.rope_scaling.is_none());
        // An extension this engine does not implement is reported as absent rather
        // than silently treated as yarn with a guessed factor.
        let linear = p(r#"{"hidden_size":16,"intermediate_size":64,"num_hidden_layers":2,
            "num_attention_heads":4,"vocab_size":100,
            "rope_scaling":{"type":"linear","factor":2}}"#);
        assert!(linear.rope_scaling.is_none());
    }

    #[test]
    fn layer_schedule_interleaves() {
        let mut c = p(r#"{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":6,
            "num_experts":4,"num_experts_per_tok":2,"num_attention_heads":4}"#);
        c.first_dense = 2;
        c.moe_freq = 2;
        let sched: Vec<bool> = (0..6).map(|i| c.is_moe_layer(i)).collect();
        assert_eq!(sched, vec![false, false, true, false, true, false]);
    }

    #[test]
    fn qwen_sparse_step_and_mlp_only_layers() {
        let c = p(r#"{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":6,
            "num_experts":4,"num_experts_per_tok":2,"num_attention_heads":4,
            "decoder_sparse_step":2,"mlp_only_layers":[3]}"#);
        let sched: Vec<bool> = (0..6).map(|i| c.is_moe_layer(i)).collect();
        assert_eq!(sched, vec![false, true, false, false, false, true]);
    }

    #[test]
    fn dense_model_has_no_experts() {
        let llama = p(r#"{"hidden_size":16,"intermediate_size":64,"num_hidden_layers":2,
            "num_attention_heads":4,"num_key_value_heads":4,"vocab_size":32000}"#);
        assert_eq!(llama.n_experts, 0);
        assert!(!llama.is_moe_layer(0));
        assert_eq!(llama.head_dim, 4);
    }
}
