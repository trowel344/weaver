//! End-to-end test for a Qwen3.5-style hybrid checkpoint, built here instead of
//! downloaded.
//!
//! The real Ornith-1.5 checkpoint is 72 GB; this test is about the things that
//! break silently at small scale — the `model.language_model.` name prefix,
//! per-layer `layer_types`, fused expert tensors, the shared-expert sigmoid gate,
//! the gated `q_proj`, partial rotary and the GatedDeltaNet state. It is the same
//! tensor names and the same 3-linear : 1-full shape, with tiny dimensions.

use std::path::PathBuf;

use weaver_engine::cfg::{AttnKind, LayerKind};
use weaver_engine::expert::NoExperts;
use weaver_engine::model::{Loaded, Model};
use weaver_model::safetensors::SafeTensors;

const H: usize = 16;
const V: usize = 32;
const E: usize = 4;
const I: usize = 8;
const NKH: usize = 2;
const DKD: usize = 4;
const NVH: usize = 2;
const DVD: usize = 4;
const CONV: usize = 3;
const KD: usize = NKH * DKD;
const VD: usize = NVH * DVD;
const CD: usize = 2 * KD + VD;
const NH: usize = 2;
const HD: usize = 8;
const NKV: usize = 1;
const NL: [usize; 2] = [0, 1];

const CONFIG: &str = r#"{
  "architectures": ["Qwen3_5MoeForConditionalGeneration"],
  "model_type": "qwen3_5_moe",
  "text_config": {
    "model_type": "qwen3_5_moe_text",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "vocab_size": 32,
    "rms_norm_eps": 1e-06,
    "intermediate_size": 8,
    "moe_intermediate_size": 8,
    "shared_expert_intermediate_size": 8,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "attn_output_gate": true,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 4,
    "linear_num_value_heads": 2,
    "linear_value_head_dim": 4,
    "linear_conv_kernel_dim": 3,
    "mamba_ssm_dtype": "float32",
    "rope_parameters": {
      "rope_theta": 10000000.0,
      "partial_rotary_factor": 0.5,
      "rope_type": "default"
    }
  }
}"#;

fn vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s % 2000) as f32 / 1000.0) - 1.0) * scale
        })
        .collect()
}

fn ones(n: usize, v: f32) -> Vec<f32> {
    vec![v; n]
}

fn t(name: &str, shape: Vec<usize>, data: Vec<f32>) -> (String, Vec<usize>, Vec<f32>) {
    (name.to_string(), shape, data)
}

fn fixture() -> PathBuf {
    let p = "model.language_model.";
    let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    ts.push(t(&format!("{p}embed_tokens.weight"), vec![V, H], vals(V * H, 1, 0.2)));
    // Zero-centered norms live around 0; the gated GDN norm is a plain weight at 1.
    ts.push(t(&format!("{p}norm.weight"), vec![H], vals(H, 2, 0.02)));
    ts.push(t("lm_head.weight", vec![V, H], vals(V * H, 3, 0.2)));

    for &l in NL.iter() {
        let pre = format!("{p}layers.{l}.");
        ts.push(t(&format!("{pre}input_layernorm.weight"), vec![H], vals(H, 10 + l as u64, 0.02)));
        ts.push(t(&format!("{pre}post_attention_layernorm.weight"), vec![H], vals(H, 20 + l as u64, 0.02)));
        ts.push(t(&format!("{pre}mlp.gate.weight"), vec![E, H], vals(E * H, 30 + l as u64, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.gate_proj.weight"), vec![I, H], vals(I * H, 40 + l as u64, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.up_proj.weight"), vec![I, H], vals(I * H, 50 + l as u64, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.down_proj.weight"), vec![H, I], vals(H * I, 60 + l as u64, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert_gate.weight"), vec![1, H], vals(H, 70 + l as u64, 0.15)));
        ts.push(t(&format!("{pre}mlp.experts.gate_up_proj"), vec![E, 2 * I, H], vals(E * 2 * I * H, 80 + l as u64, 0.1)));
        ts.push(t(&format!("{pre}mlp.experts.down_proj"), vec![E, H, I], vals(E * H * I, 90 + l as u64, 0.1)));
    }

    // Layer 0: GatedDeltaNet.
    let pre = format!("{p}layers.0.");
    ts.push(t(&format!("{pre}linear_attn.in_proj_qkv.weight"), vec![CD, H], vals(CD * H, 100, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_z.weight"), vec![VD, H], vals(VD * H, 101, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_b.weight"), vec![NVH, H], vals(NVH * H, 102, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_a.weight"), vec![NVH, H], vals(NVH * H, 103, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.conv1d.weight"), vec![CD, 1, CONV], vals(CD * CONV, 104, 0.3)));
    ts.push(t(&format!("{pre}linear_attn.dt_bias"), vec![NVH], ones(NVH, 1.0)));
    ts.push(t(&format!("{pre}linear_attn.A_log"), vec![NVH], ones(NVH, -1.0)));
    ts.push(t(&format!("{pre}linear_attn.norm.weight"), vec![DVD], ones(DVD, 1.0)));
    ts.push(t(&format!("{pre}linear_attn.out_proj.weight"), vec![H, VD], vals(H * VD, 105, 0.2)));

    // Layer 1: full attention with the interleaved [q, gate] output.
    let pre = format!("{p}layers.1.");
    let qw = NH * HD * 2;
    ts.push(t(&format!("{pre}self_attn.q_proj.weight"), vec![qw, H], vals(qw * H, 110, 0.2)));
    ts.push(t(&format!("{pre}self_attn.k_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, 111, 0.2)));
    ts.push(t(&format!("{pre}self_attn.v_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, 112, 0.2)));
    ts.push(t(&format!("{pre}self_attn.o_proj.weight"), vec![H, NH * HD], vals(H * NH * HD, 113, 0.2)));
    ts.push(t(&format!("{pre}self_attn.q_norm.weight"), vec![HD], vals(HD, 114, 0.02)));
    ts.push(t(&format!("{pre}self_attn.k_norm.weight"), vec![HD], vals(HD, 115, 0.02)));

    // One directory per call: the tests run in parallel and each writes its
    // own fixture.
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("weaver-qwen35-{}-{k}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    SafeTensors::write_f32(dir.join("model.safetensors"), &ts).unwrap();
    dir
}

fn load(dir: &PathBuf) -> Loaded {
    Model::load(dir).unwrap_or_else(|e| panic!("load: {e}"))
}

fn forward(l: &mut Loaded, tok: &[u32]) -> Vec<f32> {
    let mut ex = l.experts.take();
    let out = match ex.as_mut() {
        Some(r) => l.model.forward(tok, r),
        None => l.model.forward(tok, &mut NoExperts),
    };
    l.experts = ex;
    out
}

#[test]
fn qwen3_5_hybrid_checkpoint_loads_and_decodes() {
    let dir = fixture();
    let mut l = load(&dir);

    // Name resolution: nothing unconsumed means the `model.language_model.`
    // prefix, the fused experts and the linear-attn tensors all lined up.
    assert!(l.unused.is_empty(), "unconsumed tensors: {:?}", l.unused);
    // The 16 vision-tower tensors are absent here; the text stack is complete.

    let c = l.model.cfg.clone();
    assert_eq!(c.kind, AttnKind::Gqa);
    assert_eq!(c.layer_kind(0), LayerKind::Linear);
    assert_eq!(c.layer_kind(1), LayerKind::Full);
    assert!(c.zero_centered_norm, "qwen3_5 stores norms around zero");
    assert!(c.norm_topk_prob, "qwen3_5 renormalizes the top-k weights");
    assert!(c.attn_output_gate, "full attention has the interleaved gate");
    assert_eq!(c.rotary_dim, 4, "partial_rotary_factor 0.5 of head_dim 8");

    let tok = [3u32, 7, 11, 5];
    let logits = forward(&mut l, &tok);
    assert_eq!(logits.len(), V);
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");

    // It must respond to its input rather than return a constant.
    let mut l2 = load(&dir);
    let other: Vec<u32> = tok.iter().rev().copied().collect();
    let logits2 = forward(&mut l2, &other);
    let d: f32 = logits.iter().zip(&logits2).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(d > 1e-6, "logits identical for a different prompt");

    // Incremental decode must reproduce batched prefill: the GDN conv history and
    // recurrent state have to land where the batched pass leaves them.
    let mut l3 = load(&dir);
    let (head, tail) = tok.split_at(tok.len() - 1);
    forward(&mut l3, head);
    let step = forward(&mut l3, tail);
    let d: f32 = logits.iter().zip(&step).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(d < 1e-5, "decode vs prefill differ by {d}");

    // The linear layer carries state and no KV cache; the full layer the reverse.
    let cache = l3.model.cache();
    let linear = &cache.layers[0];
    assert_eq!(linear.state.len(), NVH * DKD * DVD, "GDN state not allocated");
    assert!(linear.k.is_empty(), "linear layer must not grow a KV cache");
    let full = &cache.layers[1];
    assert_eq!(full.k.len(), tok.len() * NKV * HD, "full layer KV cache size");
    assert!(full.state.is_empty());

    // Layer 0 is the linear one, and it never advances `len`. The context
    // length must still be the number of positions held, and a rewind must be
    // refused (GDN state cannot be undone) rather than "succeed" as a no-op.
    assert_eq!(l3.model.cache_len(), tok.len(), "hybrid cache_len read the GDN layer");
    assert!(
        !l3.model.truncate_cache(c.n_layers, 2),
        "truncating a hybrid must be refused, not silently skipped"
    );
    assert_eq!(l3.model.cache_len(), tok.len(), "a refused truncate must not touch the cache");

    std::fs::remove_dir_all(&dir).ok();
}

/// `weaver serve` resumes a parked conversation from the end of its prompt when
/// the harness re-sends the model's reply as different tokens. On a hybrid
/// model that needs the recurrent state as it was at the prompt's end: a
/// rewind must give exactly what a fresh read of the new sequence gives.
#[test]
fn rewind_to_a_prompt_snapshot_matches_a_fresh_prefill() {
    let dir = fixture();
    let prompt = [3u32, 7, 11, 5, 2, 9];
    let reply = [4u32, 8];
    let next = [6u32, 1, 10];

    let mut a = load(&dir);
    let _ = forward(&mut a, &prompt);
    let snap = a.model.recurrent_snapshot();
    for &t in &reply {
        let _ = forward(&mut a, &[t]);
    }
    assert!(a.model.rewind_to(prompt.len(), &snap), "rewind refused");
    let got = forward(&mut a, &next);

    let mut b = load(&dir);
    let full: Vec<u32> = prompt.iter().chain(next.iter()).copied().collect();
    let want = forward(&mut b, &full);

    let worst = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "rewound logits differ from a fresh prefill by {worst}");

    // Control: cutting only the attention layers (keeping the recurrent state
    // that has seen the reply) does not reproduce it, so the test can fail.
    let mut c = load(&dir);
    let _ = forward(&mut c, &prompt);
    for &t in &reply {
        let _ = forward(&mut c, &[t]);
    }
    let stale = c.model.recurrent_snapshot();
    assert!(c.model.rewind_to(prompt.len(), &stale));
    let wrong = forward(&mut c, &next);
    let off = wrong.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(off > 1e-3, "control should differ, got {off}");
}
