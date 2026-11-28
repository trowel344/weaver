use super::*;
use std::io;
use std::path::Path;

use weaver_model::json::Json;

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
pub struct LoopConfig {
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

impl LoopConfig {
    /// `Ok(None)` when `dir` is a checkpoint of some other family.
    pub fn from_dir(dir: &Path) -> io::Result<Option<LoopConfig>> {
        let text = std::fs::read_to_string(dir.join("config.json"))?;
        let j = Json::parse(&text).map_err(bad)?;
        Self::from_json(&j).map_err(bad)
    }

    pub fn from_json(j: &Json) -> Result<Option<LoopConfig>, String> {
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
        // a cheaper version of the same answer). `WEAVER_LOOP_LOOP_PASSES=2`
        // trades quality for speed; the default is the checkpoint's value.
        if let Some(l) = looped.as_mut() {
            if let Some(n) = std::env::var("WEAVER_LOOP_LOOP_PASSES").ok().and_then(|v| v.parse::<usize>().ok()) {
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
        let cfg = LoopConfig {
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

    pub(crate) fn geom(&self, layer: usize) -> (usize, usize, usize) {
        if self.local[layer] {
            (self.local_heads, self.local_kv_heads, self.local_head_dim)
        } else {
            (self.heads, self.kv_heads, self.head_dim)
        }
    }
}
