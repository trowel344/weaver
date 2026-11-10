//! Integration tests across the model core: config -> checkpoint -> routing ->
//! dispatch -> trace. Unit tests live beside each module; this file checks that
//! the pieces agree with each other.

use weaver_model::config::MoeConfig;
use weaver_model::dispatch::{forward_grouped, forward_naive, permutation, ExpertParams};
use weaver_model::json::Json;
use weaver_model::router::{gate_logits, route, route_batch};
use weaver_model::safetensors::SafeTensors;
use weaver_model::trace::{Policy, RouteTrace};

#[test]
fn config_from_real_shaped_json() {
    let j = Json::parse(
        r#"{"architectures":["DeepseekV2ForCausalLM"],"hidden_size":2048,
            "moe_intermediate_size":1408,"num_hidden_layers":27,"n_routed_experts":64,
            "num_experts_per_tok":6,"n_shared_experts":2,"vocab_size":102400,
            "num_attention_heads":16,"q_lora_rank":null}"#,
    )
    .unwrap();
    let c = MoeConfig::from_json(&j).unwrap();
    assert_eq!(c.hidden, 2048);
    assert_eq!(c.n_experts, 64);
    assert_eq!(c.top_k, 6);
    assert_eq!(c.n_shared, 2);
    // ~7.47 GB of routed experts at 4-bit across 27 layers; with attention and
    // shared experts that is the ~9.2 GB model that does not fit in 8 GiB VRAM.
    let total = c.total_expert_bytes(4.0);
    assert!(
        (total as f64 / 1e9 - 7.47).abs() < 0.05,
        "unexpected expert bytes: {total}"
    );
    assert_eq!(c.routed_expert_bytes(4.0) * c.n_layers as u64, total);
}

#[test]
fn checkpoint_roundtrip_supports_gate_and_expert_weights() {
    let mut p = std::env::temp_dir();
    p.push(format!("weaver-model-it-{}.safetensors", std::process::id()));

    let hidden = 8;
    let inter = 4;
    let n_experts = 3;
    let mut gate = vec![0.0f32; n_experts * hidden];
    for e in 0..n_experts {
        for i in 0..hidden {
            gate[e * hidden + i] = (e as f32 + 1.0) * (i as f32 + 1.0) * 0.01;
        }
    }
    let exps: Vec<ExpertParams> = (0..n_experts)
        .map(|e| ExpertParams {
            gate: vec![0.01 * (e as f32 + 1.0); inter * hidden],
            up: vec![0.02 * (e as f32 + 1.0); inter * hidden],
            down: vec![0.03 * (e as f32 + 1.0); hidden * inter],
        })
        .collect();

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> =
        vec![("gate".into(), vec![n_experts, hidden], gate.clone())];
    for (e, x) in exps.iter().enumerate() {
        tensors.push((format!("e{e}.up"), vec![inter, hidden], x.up.clone()));
        tensors.push((format!("e{e}.down"), vec![hidden, inter], x.down.clone()));
    }
    SafeTensors::write_f32(&p, &tensors).unwrap();

    let st = SafeTensors::open(&p).unwrap();
    assert_eq!(st.info("gate").unwrap().shape, vec![n_experts, hidden]);
    gate = st.read_f32("gate").unwrap();
    assert_eq!(st.read_f32("e2.up").unwrap(), exps[2].up);
    std::fs::remove_file(&p).ok();

    // The gate we just read back can route.
    let x = vec![1.0f32; hidden];
    let logits = gate_logits(&x, &gate, n_experts);
    assert_eq!(logits.len(), n_experts);
    let r = route(&logits, 2);
    assert_eq!(r.experts.len(), 2);
    assert!(r.experts.iter().all(|&e| (e as usize) < n_experts));
}

#[test]
fn grouped_and_naive_agree_through_the_router() {
    let hidden = 6;
    let inter = 5;
    let n_experts = 4;
    let n_tokens = 9;
    let mut seed = 0xABCD_EF01_2345_6789u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed % 1000) as f32 / 500.0) - 1.0
    };

    let gate: Vec<f32> = (0..n_experts * hidden).map(|_| rnd()).collect();
    let exps: Vec<ExpertParams> = (0..n_experts)
        .map(|_| ExpertParams {
            gate: (0..inter * hidden).map(|_| rnd()).collect(),
            up: (0..inter * hidden).map(|_| rnd()).collect(),
            down: (0..hidden * inter).map(|_| rnd()).collect(),
        })
        .collect();

    let tokens: Vec<Vec<f32>> = (0..n_tokens)
        .map(|_| (0..hidden).map(|_| rnd()).collect())
        .collect();

    // Route through the real gate matmul, batched.
    let mut logits = Vec::with_capacity(n_tokens * n_experts);
    for t in &tokens {
        logits.extend(gate_logits(t, &gate, n_experts));
    }
    let routes = route_batch(&logits, n_tokens, n_experts, 2);

    let naive = forward_naive(&tokens, &routes, &exps, inter);
    let (grouped, perm) = forward_grouped(&tokens, &routes, &exps, inter, n_experts);

    for (t, (a, b)) in naive.iter().zip(&grouped).enumerate() {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 1e-5, "token {t} dim {i}: {x} vs {y}");
        }
    }
    assert_eq!(perm.n_slots(), n_tokens * 2);
    assert_eq!(permutation(&routes, n_experts).offsets, perm.offsets);
}

#[test]
fn trace_simulator_reports_a_usable_curve() {
    let mut trace = RouteTrace::new(2, 8);
    // A sticky pattern: two hot experts dominate layer 0.
    for t in 0..50u32 {
        trace.push(0, t, if t % 5 == 0 { &[1, 2] } else { &[0, 1] });
        trace.push(1, t, &[3, 4]);
    }
    let tiny = trace.simulate(2, Policy::Lru);
    let full = trace.simulate(8, Policy::Lru);
    // Only 5 distinct (layer, expert) pairs are touched, so a capacity-8 cache
    // must miss exactly 5 times and hit on everything after its first touch.
    assert_eq!(full.misses, 5, "first touch of each expert, once");
    assert!(full.hit_rate() > 0.97, "got {}", full.hit_rate());
    assert!(tiny.hit_rate() < full.hit_rate());
    assert!(tiny.hit_rate() > 0.0, "sticky routing should still hit");
}
