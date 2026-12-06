//! Test fixtures for the attention module.
//!
//! A tiny config and a tiny model, shared by the mixer tests. The values come
//! from a fixed pseudo-random sequence rather than a real checkpoint, so a
//! failure is reproducible and the expected numbers can be written down by
//! hand — which is what the closed-form GDN test does.

use crate::cfg::{ArchConfig, AttnKind};
use crate::math::W;

use super::gdn::Gdn;

/// A minimal GQA-shaped config: 8 hidden, 2 heads of 4.
pub(super) fn cfg() -> ArchConfig {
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
        sparse_step: 1,
        mlp_only: Vec::new(),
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
        by_name: Vec::new(),
        hc: 0,
        hc_low: 0,
        ple_layer: None,
        indexer: None,
        lin_gate_sigmoid: false,
    }
}

/// A tiny GDN-shaped config: 2 key heads x 4, 2 value heads x 4, so the
/// key/value head grouping (2:1) is actually exercised.
pub(super) fn gdn_cfg() -> ArchConfig {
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

/// A GDN layer with weights of the right shapes and nothing else special.
pub(super) fn gdn() -> Gdn {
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

/// A weight matrix of the given length.
pub(super) fn wb(len: usize, seed: u64) -> W {
    W::from(basis(len, seed))
}

/// A deterministic pseudo-random vector in `[-0.5, 0.5)`.
pub(super) fn basis(len: usize, seed: u64) -> Vec<f32> {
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
