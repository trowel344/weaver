//! MoE config parsing.
//!
//! Different families name the same fields differently (Mixtral uses
//! `num_local_experts`, Qwen/DeepSeek use `num_experts` or `n_routed_experts`).
//! The design decision from the interview was "architecture-agnostic from day
//! one", so this normalizes names once and the rest of the engine only sees
//! `MoeConfig`.

use crate::json::Json;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeConfig {
    pub hidden: usize,
    /// Dense FFN width for non-MoE layers (0 when every layer is MoE).
    pub intermediate: usize,
    pub moe_intermediate: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_shared: usize,
    pub vocab: usize,
    pub n_heads: usize,
}

fn first_usize(j: &Json, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|k| j.get(k).and_then(|v| v.as_usize()))
}

impl MoeConfig {
    pub fn from_json(j: &Json) -> Result<Self, String> {
        let hidden = first_usize(j, &["hidden_size", "d_model", "n_embd"])
            .ok_or("config: missing hidden_size")?;
        let moe_intermediate = first_usize(
            j,
            &["moe_intermediate_size", "expert_intermediate_size", "intermediate_size"],
        )
        .ok_or("config: missing moe_intermediate_size")?;
        let n_layers = first_usize(j, &["num_hidden_layers", "n_layer", "num_layers"])
            .ok_or("config: missing num_hidden_layers")?;
        let n_experts = first_usize(
            j,
            &["num_local_experts", "n_routed_experts", "num_experts"],
        )
        .ok_or("config: missing expert count")?;
        let top_k = first_usize(j, &["num_experts_per_tok", "moe_top_k", "top_k"])
            .ok_or("config: missing top-k")?;

        let cfg = Self {
            hidden,
            intermediate: first_usize(j, &["intermediate_size", "ffn_dim"]).unwrap_or(0),
            moe_intermediate,
            n_layers,
            n_experts,
            top_k,
            n_shared: first_usize(j, &["n_shared_experts", "num_shared_experts"]).unwrap_or(0),
            vocab: first_usize(j, &["vocab_size"]).unwrap_or(0),
            n_heads: first_usize(j, &["num_attention_heads", "n_head"]).unwrap_or(1),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.moe_intermediate == 0 {
            return Err("config: zero hidden or intermediate size".into());
        }
        if self.n_layers == 0 {
            return Err("config: zero layers".into());
        }
        if self.n_experts == 0 {
            return Err("config: zero experts".into());
        }
        if self.top_k == 0 || self.top_k > self.n_experts {
            return Err(format!(
                "config: top_k {} outside 1..={}",
                self.top_k, self.n_experts
            ));
        }
        if self.hidden % self.n_heads != 0 {
            return Err(format!(
                "config: hidden {} not divisible by heads {}",
                self.hidden, self.n_heads
            ));
        }
        Ok(())
    }

    /// Parameters in one expert's MLP (gate, up, down), assuming a gated FFN.
    pub fn params_per_expert(&self) -> u64 {
        3 * self.hidden as u64 * self.moe_intermediate as u64
    }

    /// Bytes for all routed experts in **one layer** at a given bit width.
    ///
    /// Computed in f64 on purpose: `(4.0 / 8.0) as u64` is 0, and an earlier
    /// version of this function reported that every model needed zero bytes.
    pub fn routed_expert_bytes(&self, bits_per_weight: f32) -> u64 {
        let params = self.n_experts as f64 * self.params_per_expert() as f64;
        (params * bits_per_weight as f64 / 8.0) as u64
    }

    /// Bytes for all routed experts across every layer. This is the number that
    /// decides whether the model fits in VRAM + RAM (DESIGN.md §2).
    pub fn total_expert_bytes(&self, bits_per_weight: f32) -> u64 {
        self.routed_expert_bytes(bits_per_weight) * self.n_layers as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixtral_style_keys() {
        let j = Json::parse(
            r#"{"hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,
                "num_local_experts":8,"num_experts_per_tok":2,"vocab_size":32000,
                "num_attention_heads":32}"#,
        )
        .unwrap();
        let c = MoeConfig::from_json(&j).unwrap();
        assert_eq!(c.n_experts, 8);
        assert_eq!(c.top_k, 2);
        assert_eq!(c.moe_intermediate, 14336);
        assert_eq!(c.params_per_expert(), 3 * 4096 * 14336);
    }

    #[test]
    fn qwen_deepseek_style_keys() {
        let j = Json::parse(
            r#"{"hidden_size":2048,"moe_intermediate_size":1408,"num_hidden_layers":27,
                "n_routed_experts":64,"num_experts_per_tok":6,"n_shared_experts":2,
                "vocab_size":102400,"num_attention_heads":16}"#,
        )
        .unwrap();
        let c = MoeConfig::from_json(&j).unwrap();
        assert_eq!(c.n_experts, 64);
        assert_eq!(c.top_k, 6);
        assert_eq!(c.n_shared, 2);
        assert_eq!(c.moe_intermediate, 1408);
        // 276.8 MB of routed experts per layer, ~7.47 GB across 27 layers.
        assert_eq!(c.routed_expert_bytes(4.0), 276_824_064);
        assert!((c.total_expert_bytes(4.0) as f64 / 1e9 - 7.47).abs() < 0.05);
    }

    #[test]
    fn rejects_bad_top_k() {
        let j = Json::parse(
            r#"{"hidden_size":16,"moe_intermediate_size":8,"num_hidden_layers":1,
                "num_experts":4,"num_experts_per_tok":8,"num_attention_heads":2}"#,
        )
        .unwrap();
        assert!(MoeConfig::from_json(&j).is_err());
    }
}
