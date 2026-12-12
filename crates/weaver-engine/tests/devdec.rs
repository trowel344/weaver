//! The device-resident decode must give the host path's logits.
//!
//! Both sides run the same weights from the same device mirrors, so every
//! projection is the same kernel on the same shape; what differs is the glue
//! (norms, rope, the GatedDeltaNet step, the activations, the residual adds),
//! which the device computes in a different summation order. The bar is
//! therefore a tolerance relative to the logits' scale, not bit equality.
//!
//! Also pinned here: the recurrent state survives a hand-over in both
//! directions (device decode, then a host prefill, then device decode again),
//! and a parked-and-resumed cache decodes the same as one that never left.
//!
//! Skips (and says so) without a GPU.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use weaver_engine::expert::{write_q4_container, ExpertSource, NoExperts, Q4Paged};
use weaver_engine::attn::KvRows;
use weaver_engine::model::Model;
use weaver_model::safetensors::SafeTensors;
use weaver_pager::q4::Layout;

/// The step counter is process-global; the cases run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn gpu() -> bool {
    // These are parity tests: the device must give the host path's logits. The
    // pager's default hand-out is arrival-ordered, so a paged expert sum can
    // differ from the host's router order in the last bits and diverge a few
    // tokens later. Pin request order before any pager exists; the shipped
    // default schedule is covered by `paged_gpu_runs_are_bit_reproducible` and
    // the paged benchmarks, not by these comparisons.
    std::env::set_var("WEAVER_DETERMINISTIC", "1");
    if !weaver_engine::gpu::init() {
        eprintln!("SKIP devdec: no GPU");
        return false;
    }
    // Create the CUDA streams on this thread before any reader pool exists.
    if let Some(p) = weaver_engine::gpu::alloc(4096) {
        assert!(weaver_engine::gpu::copy_in(p, &[0u8; 4096]), "warm-up copy");
        weaver_engine::gpu::free_ptr(p);
    }
    true
}

fn steps() -> u64 {
    weaver_engine::devdec::prof().0
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = b.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(
        worst <= 2e-4 * scale,
        "{what}: device vs host differ by {worst:e} (scale {scale})"
    );
}

fn toks(n: usize, vocab: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7919 + 13 + salt * 31) % vocab) as u32).collect()
}

// --- the Qwen3.5-style hybrid, built here (same shapes as tests/qwen35.rs) ------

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

fn hybrid() -> PathBuf {
    hybrid_with(8)
}

/// The hybrid fixture with full-attention heads `hd` wide (8 by default; 64
/// for a cache that can be stored at 8 bits, whose rows must be whole
/// 32-element blocks).
#[allow(non_snake_case)]
fn hybrid_with(hd: usize) -> PathBuf {
    const H: usize = 16;
    const V: usize = 32;
    const E: usize = 4;
    const I: usize = 8;
    const NVH: usize = 2;
    const DVD: usize = 4;
    const CONV: usize = 3;
    const KD: usize = 8;
    const VD: usize = 8;
    const CD: usize = 2 * KD + VD;
    const NH: usize = 2;
    let HD: usize = hd;
    const NKV: usize = 1;
    let t = |n: &str, s: Vec<usize>, d: Vec<f32>| (n.to_string(), s, d);
    let p = "model.language_model.";
    let mut ts = vec![
        t(&format!("{p}embed_tokens.weight"), vec![V, H], vals(V * H, 1, 0.2)),
        t(&format!("{p}norm.weight"), vec![H], vals(H, 2, 0.02)),
        t("lm_head.weight", vec![V, H], vals(V * H, 3, 0.2)),
    ];
    for l in 0..2u64 {
        let pre = format!("{p}layers.{l}.");
        ts.push(t(&format!("{pre}input_layernorm.weight"), vec![H], vals(H, 10 + l, 0.02)));
        ts.push(t(&format!("{pre}post_attention_layernorm.weight"), vec![H], vals(H, 20 + l, 0.02)));
        ts.push(t(&format!("{pre}mlp.gate.weight"), vec![E, H], vals(E * H, 30 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.gate_proj.weight"), vec![I, H], vals(I * H, 40 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.up_proj.weight"), vec![I, H], vals(I * H, 50 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.down_proj.weight"), vec![H, I], vals(H * I, 60 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert_gate.weight"), vec![1, H], vals(H, 70 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.experts.gate_up_proj"), vec![E, 2 * I, H], vals(E * 2 * I * H, 80 + l, 0.1)));
        ts.push(t(&format!("{pre}mlp.experts.down_proj"), vec![E, H, I], vals(E * H * I, 90 + l, 0.1)));
    }
    let pre = format!("{p}layers.0.");
    ts.push(t(&format!("{pre}linear_attn.in_proj_qkv.weight"), vec![CD, H], vals(CD * H, 100, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_z.weight"), vec![VD, H], vals(VD * H, 101, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_b.weight"), vec![NVH, H], vals(NVH * H, 102, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_a.weight"), vec![NVH, H], vals(NVH * H, 103, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.conv1d.weight"), vec![CD, 1, CONV], vals(CD * CONV, 104, 0.3)));
    ts.push(t(&format!("{pre}linear_attn.dt_bias"), vec![NVH], vec![1.0; NVH]));
    ts.push(t(&format!("{pre}linear_attn.A_log"), vec![NVH], vec![-1.0; NVH]));
    ts.push(t(&format!("{pre}linear_attn.norm.weight"), vec![DVD], vec![1.0; DVD]));
    ts.push(t(&format!("{pre}linear_attn.out_proj.weight"), vec![H, VD], vals(H * VD, 105, 0.2)));
    let pre = format!("{p}layers.1.");
    let qw = NH * HD * 2;
    ts.push(t(&format!("{pre}self_attn.q_proj.weight"), vec![qw, H], vals(qw * H, 110, 0.2)));
    ts.push(t(&format!("{pre}self_attn.k_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, 111, 0.2)));
    ts.push(t(&format!("{pre}self_attn.v_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, 112, 0.2)));
    ts.push(t(&format!("{pre}self_attn.o_proj.weight"), vec![H, NH * HD], vals(H * NH * HD, 113, 0.2)));
    ts.push(t(&format!("{pre}self_attn.q_norm.weight"), vec![HD], vals(HD, 114, 0.02)));
    ts.push(t(&format!("{pre}self_attn.k_norm.weight"), vec![HD], vals(HD, 115, 0.02)));
    let dir = std::env::temp_dir().join(format!("weaver-devdec-hybrid-{}-{hd}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG.replace("\"head_dim\": 8,", &format!("\"head_dim\": {hd},")))
        .unwrap();
    SafeTensors::write_f32(dir.join("model.safetensors"), &ts).unwrap();
    dir
}

/// A model with its dense half on the card, and the device decode on or off.
fn loaded(dir: &Path, device: bool) -> (Model, Option<weaver_engine::expert::ResidentExperts>) {
    let l = Model::load(dir).unwrap_or_else(|e| panic!("load {}: {e}", dir.display()));
    let mut m = l.model;
    assert!(m.upload_to_gpu() > 0, "nothing reached the card");
    m.set_device_decode(device);
    (m, l.experts)
}

fn fwd(m: &mut Model, ex: &mut Option<weaver_engine::expert::ResidentExperts>, t: &[u32]) -> Vec<f32> {
    match ex.as_mut() {
        Some(r) => m.forward(t, r),
        None => m.forward(t, &mut NoExperts),
    }
}

#[test]
fn hybrid_device_decode_matches_host_and_hands_state_over() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let dir = hybrid();
    let (mut d, mut dx) = loaded(&dir, true);
    let (mut h, mut hx) = loaded(&dir, false);
    let t = toks(40, 32, 0);
    close(&fwd(&mut d, &mut dx, &t[..3]), &fwd(&mut h, &mut hx, &t[..3]), "prefill");
    let s0 = steps();
    let mut i = 3;
    // Device decode, a host prefill in the middle (the state must come home
    // and go back), more decode, a park-and-resume, more decode.
    for (phase, n) in [(0, 10), (1, 0), (2, 10), (3, 0), (4, 12)] {
        match phase {
            1 => {
                let a = fwd(&mut d, &mut dx, &t[i..i + 3]);
                let b = fwd(&mut h, &mut hx, &t[i..i + 3]);
                close(&a, &b, "host prefill after device decode");
                i += 3;
            }
            3 => {
                let c = d.take_cache();
                d.set_cache(c);
            }
            _ => {
                for _ in 0..n {
                    let a = fwd(&mut d, &mut dx, &t[i..i + 1]);
                    let b = fwd(&mut h, &mut hx, &t[i..i + 1]);
                    close(&a, &b, &format!("decode position {i}"));
                    i += 1;
                }
            }
        }
    }
    assert!(steps() - s0 >= 32, "the device path did not run ({} steps)", steps() - s0);
    // The state that comes home is the host's own state.
    let a = d.cache().layers[0].state.clone();
    let b = h.cache().layers[0].state.clone();
    close(&a, &b, "recurrent state after hand-back");
    std::fs::remove_dir_all(&dir).ok();
}

/// The device decode at a narrow cache width reads the same mirror format
/// the host writes: f16, and 8-bit (codes, scales, and keys rotated per 32
/// dims, with the query rotated on the card). Same phases as the f32 test:
/// device decode, a host prefill in the middle, a park-and-resume, more decode,
/// past `ATTN_GPU_MIN` so the host's own decode also runs on the mirror.
#[test]
fn hybrid_device_decode_matches_host_at_narrow_widths() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    for w in ["f16", "i8"] {
        std::env::set_var("WEAVER_KV_WIDTH", w);
        let dir = hybrid_with(64);
        let (mut d, mut dx) = loaded(&dir, true);
        let (mut h, mut hx) = loaded(&dir, false);
        std::env::remove_var("WEAVER_KV_WIDTH");
        assert_eq!(d.cache_width().name(), w, "the cache was not built at {w}");
        let t = toks(700, 32, 1);
        // A prefill long enough that the decode after it is past ATTN_GPU_MIN
        // on the host side too.
        close(&fwd(&mut d, &mut dx, &t[..600]), &fwd(&mut h, &mut hx, &t[..600]), &format!("{w} prefill"));
        let s0 = steps();
        let mut i = 600;
        for (phase, n) in [(0, 20), (1, 0), (2, 20), (3, 0), (4, 20)] {
            match phase {
                1 => {
                    let a = fwd(&mut d, &mut dx, &t[i..i + 5]);
                    let b = fwd(&mut h, &mut hx, &t[i..i + 5]);
                    close(&a, &b, &format!("{w} host prefill after device decode"));
                    i += 5;
                }
                3 => {
                    let c = d.take_cache();
                    d.set_cache(c);
                }
                _ => {
                    for _ in 0..n {
                        let a = fwd(&mut d, &mut dx, &t[i..i + 1]);
                        let b = fwd(&mut h, &mut hx, &t[i..i + 1]);
                        close(&a, &b, &format!("{w} decode position {i}"));
                        i += 1;
                    }
                }
            }
        }
        assert!(steps() - s0 >= 60, "{w}: the device path did not run ({} steps)", steps() - s0);
        // The host record the device decode left behind agrees with the host
        // model's record. Not to the bit: under device decode K and V come
        // from the card's own GEMV/norm/RoPE, which round differently, so a
        // value near a rounding boundary can land one step (an f16 ulp, one
        // 8-bit code) away. The store itself is bit-identical for the same
        // input (`device_append_is_bit_identical_to_the_host_append`).
        let (dc, hc) = (d.cache().clone(), h.cache().clone());
        for (name, a, b) in [("k", &dc.layers[1].k, &hc.layers[1].k), ("v", &dc.layers[1].v, &hc.layers[1].v)] {
            assert_eq!(a.len(), b.len(), "{w}: {name} lengths");
            let (ra, rb) = (a.reader(), b.reader());
            let n = a.len();
            let (mut sa, mut sb) = (vec![0.0f32; n], vec![0.0f32; n]);
            let xa = ra.row(0, n, &mut sa).to_vec();
            let xb = rb.row(0, n, &mut sb).to_vec();
            let scale = xb.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            let worst = xa.iter().zip(&xb).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
            assert!(worst <= 1.6e-2 * scale, "{w}: {name} record differs by {worst:e} (scale {scale})");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The device prefill (GatedDeltaNet scan and batched router on the card) and
/// the device decode hand the recurrent state and the KV to each other in both
/// directions: GPU prefill on a fresh cache, device decode, a second GPU
/// prefill on top of the decoded state, device decode again. The reference is
/// the host fed one token at a time, which takes neither device path.
#[test]
fn hybrid_gpu_prefill_and_device_decode_hand_state_both_ways() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let long = 80usize;
    if weaver_engine::gpu::prefill_min_rows() > long {
        eprintln!("SKIP devdec gpu prefill: WEAVER_PREFILL_GPU_MIN above {long}");
        return;
    }
    let dir = hybrid();
    let (mut d, mut dx) = loaded(&dir, true);
    let (mut h, mut hx) = loaded(&dir, false);
    let t = toks(2 * long + 20, 32, 2);
    let mut i = 0;
    let s0 = steps();
    for (phase, n) in [("gpu prefill", long), ("decode", 10), ("gpu prefill after decode", long), ("decode", 10)] {
        if phase == "decode" {
            for _ in 0..n {
                let a = fwd(&mut d, &mut dx, &t[i..i + 1]);
                let b = fwd(&mut h, &mut hx, &t[i..i + 1]);
                close(&a, &b, &format!("decode position {i}"));
                i += 1;
            }
        } else {
            let a = fwd(&mut d, &mut dx, &t[i..i + n]);
            let mut b = Vec::new();
            for k in i..i + n {
                b = fwd(&mut h, &mut hx, &t[k..k + 1]);
            }
            close(&a, &b, phase);
            i += n;
        }
    }
    assert!(steps() - s0 >= 20, "the device decode did not run ({} steps)", steps() - s0);
    assert_eq!(d.cache_len(), h.cache_len(), "cache lengths");
    let a = d.cache().layers[0].state.clone();
    let b = h.cache().layers[0].state.clone();
    close(&a, &b, "recurrent state after GPU prefill and device decode");
    // The full-attention layer's cache: the keys and values every later token
    // attends to, written by the GPU prefill and by the device decode.
    let kv = |m: &mut Model| {
        let l = &m.cache().layers[1];
        (l.k.as_f32().expect("f32 cache").to_vec(), l.v.as_f32().expect("f32 cache").to_vec())
    };
    let ((dk, dv), (hk, hv)) = (kv(&mut d), kv(&mut h));
    close(&dk, &hk, "keys");
    close(&dv, &hv, "values");
    std::fs::remove_dir_all(&dir).ok();
}

fn fixture(name: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf").join(name);
    if dir.join("config.json").exists() {
        Some(dir)
    } else {
        eprintln!("SKIP devdec {name}: no fixture");
        None
    }
}

/// Decode `n` teacher-forced tokens on both paths. `paged`: experts at 4 bits
/// on the device tier (the 35B's configuration), with `slots` cache slots and
/// optionally the router prefetch; otherwise the resident f32 experts, which the
/// device decode computes on the host.
fn family(name: &str, paged: bool, slots: usize, router: bool, n: usize) {
    let Some(dir) = fixture(name) else { return };
    let mut sides = Vec::new();
    for device in [true, false] {
        let (m, ex) = loaded(&dir, device);
        sides.push((m, ex));
    }
    let c = sides[0].0.cfg.clone();
    let mut sources: Vec<Box<dyn ExpertSource>> = Vec::new();
    let mut files = Vec::new();
    for (k, (_, ex)) in sides.iter_mut().enumerate() {
        match ex.take() {
            Some(res) if paged => {
                let mut path = std::env::temp_dir();
                path.push(format!("weaver-devdec-{name}-{}-{k}.bin", std::process::id()));
                let cont = write_q4_container(&path, &res, 32).expect("container");
                let layout = Layout::new(c.hidden, c.moe_intermediate, 32);
                let mut q = Q4Paged::new(cont, layout, c.n_experts, slots, true);
                if router {
                    q = q.with_router_prefetch(2);
                }
                files.push(path);
                sources.push(Box::new(q));
            }
            Some(res) => sources.push(Box::new(res)),
            None => sources.push(Box::new(NoExperts)),
        }
    }
    let t = toks(4 + n, c.vocab, 1);
    let s0 = steps();
    let mut outs: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
    for k in 0..2 {
        let (m, _) = &mut sides[k];
        outs[k].push(m.forward(&t[..4], sources[k].as_mut()));
        for &tok in &t[4..] {
            outs[k].push(m.forward(&[tok], sources[k].as_mut()));
        }
    }
    let ran = steps() - s0;
    for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
        close(a, b, &format!("{name} step {i}"));
    }
    let mla = c.kv_lora > 0;
    if mla {
        assert_eq!(ran, 0, "{name}: MLA has no device decode and must fall back");
    } else {
        assert!(ran >= n as u64, "{name}: device path ran {ran} of {n} steps");
    }
    eprintln!("{name}: paged={paged} router={router} device steps {ran}");
    drop(sources);
    for f in files {
        std::fs::remove_file(f).ok();
    }
}

#[test]
fn every_family_decodes_the_same_on_the_device() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    for name in [
        "LlamaForCausalLM",
        "SmolLM2-135M",
        "Qwen3MoeForCausalLM",
        "Qwen2MoEForCausalLM",
        "OLMoEForCausalLM",
        "MixtralForCausalLM",
        "DeepseekV3ForCausalLM",
    ] {
        family(name, false, 0, false, 16);
    }
}

/// A prefill long enough for the device paths (batched router, grouped
/// 4-bit experts straight out of the pager's VRAM slots) against the host fed
/// one token at a time, through paged experts on both sides. 5 slots force the
/// pager to recycle slots between groups; 64 hold a whole layer.
#[test]
fn paged_gpu_prefill_matches_stepwise_host() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let n = 96usize;
    if weaver_engine::gpu::prefill_min_rows() > n {
        eprintln!("SKIP devdec paged prefill: WEAVER_PREFILL_GPU_MIN above {n}");
        return;
    }
    // Qwen2-MoE has a gated shared expert; with the dense half shed to 4 bits
    // it runs on the card over the staged rows, and the counter says it did.
    for (name, q4) in [
        ("Qwen3MoeForCausalLM", false),
        ("OLMoEForCausalLM", false),
        ("MixtralForCausalLM", false),
        ("Qwen2MoEForCausalLM", true),
    ] {
        let Some(dir) = fixture(name) else { continue };
        for slots in [64usize, 5] {
            let mut outs = Vec::new();
            let mut files = Vec::new();
            for k in 0..2 {
                let (mut m, ex) = loaded(&dir, false);
                if q4 {
                    m.shed_dense_to_q4();
                }
                let c = m.cfg.clone();
                let res = ex.expect("fixture has experts");
                let mut path = std::env::temp_dir();
                path.push(format!("weaver-devdec-pf-{name}-{}-{k}.bin", std::process::id()));
                let cont = write_q4_container(&path, &res, 32).expect("container");
                let layout = Layout::new(c.hidden, c.moe_intermediate, 32);
                let mut q = Q4Paged::new(cont, layout, c.n_experts, slots, true);
                let t = toks(n + 4, c.vocab, 3);
                let g0 = weaver_engine::gpu::grouped_launches();
                let s0 = weaver_engine::moe::shared_device_runs();
                let c0 = weaver_engine::model::device_resident_chunks();
                let mut last = if k == 0 {
                    let l = m.forward(&t[..n], &mut q);
                    assert!(
                        weaver_engine::model::device_resident_chunks() > c0,
                        "{name}: the prefill's residual stream never went to the card"
                    );
                    assert!(
                        weaver_engine::gpu::grouped_launches() > g0,
                        "{name}: the prefill took no grouped expert launch"
                    );
                    if q4 {
                        assert!(
                            weaver_engine::moe::shared_device_runs() > s0,
                            "{name}: the shared expert stayed on the host"
                        );
                    }
                    l
                } else {
                    let mut l = Vec::new();
                    for i in 0..n {
                        l = m.forward(&t[i..i + 1], &mut q);
                    }
                    l
                };
                let mut seq = vec![last.clone()];
                for i in n..n + 4 {
                    last = m.forward(&t[i..i + 1], &mut q);
                    seq.push(last.clone());
                }
                outs.push(seq);
                files.push(path);
            }
            for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
                close_rel(a, b, 5e-3, &format!("{name} slots {slots} step {i}"));
            }
            for f in files {
                std::fs::remove_file(f).ok();
            }
        }
    }
}

/// With the pager in request order (`WEAVER_DETERMINISTIC=1`) the same prompt
/// gives the same bits on every run: a device-resident prefill
/// (grouped expert launches) and device decode steps, run twice from scratch
/// against a pager small enough that most experts are read from disk, must
/// agree exactly. Expert sums used to follow the order blobs landed in and the
/// order of float atomics, so two runs differed in the last bits and, a few
/// tokens later, in the tokens.
#[test]
fn paged_gpu_runs_are_bit_reproducible() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let n = 96usize;
    if weaver_engine::gpu::prefill_min_rows() > n {
        eprintln!("SKIP devdec reproducible: WEAVER_PREFILL_GPU_MIN above {n}");
        return;
    }
    for (name, q4) in [("Qwen3MoeForCausalLM", false), ("Qwen2MoEForCausalLM", true)] {
        let Some(dir) = fixture(name) else { continue };
        for slots in [64usize, 5] {
            let mut outs: Vec<Vec<Vec<u32>>> = Vec::new();
            for k in 0..3 {
                let (mut m, ex) = loaded(&dir, false);
                if q4 {
                    m.shed_dense_to_q4();
                }
                let c = m.cfg.clone();
                let res = ex.expect("fixture has experts");
                let mut path = std::env::temp_dir();
                path.push(format!("weaver-devdec-rep-{name}-{}-{k}.bin", std::process::id()));
                let cont = write_q4_container(&path, &res, 32).expect("container");
                let layout = Layout::new(c.hidden, c.moe_intermediate, 32);
                let mut q = Q4Paged::new(cont, layout, c.n_experts, slots, true);
                // What `WEAVER_DETERMINISTIC=1` turns on.
                q.set_request_order(true);
                let t = toks(n + 6, c.vocab, 7);
                let g0 = weaver_engine::gpu::grouped_launches();
                let mut seq = vec![m.forward(&t[..n], &mut q)];
                assert!(
                    weaver_engine::gpu::grouped_launches() > g0,
                    "{name}: the prefill took no grouped expert launch"
                );
                for i in n..n + 6 {
                    seq.push(m.forward(&t[i..i + 1], &mut q));
                }
                outs.push(seq.iter().map(|l| l.iter().map(|v| v.to_bits()).collect()).collect());
                std::fs::remove_file(path).ok();
            }
            for run in &outs[1..] {
                for (i, (a, b)) in outs[0].iter().zip(run).enumerate() {
                    let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
                    assert_eq!(diff, 0, "{name} slots {slots} step {i}: {diff} logits differ between runs");
                }
            }
        }
    }
}

/// A grouped expert launch refused in the middle of a device-resident prefill
/// (what VRAM pressure does) is recovered, never a kill: that layer's MoE
/// reruns on the host and the logits still match the host fed token by token.
/// The refusal is forced at different launches, so it lands at different
/// layers and, on Qwen2-MoE, on the shared expert's launch too.
#[test]
fn a_refused_grouped_launch_mid_prefill_is_recovered() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let n = 96usize;
    if weaver_engine::gpu::prefill_min_rows() > n {
        eprintln!("SKIP devdec refused launch: WEAVER_PREFILL_GPU_MIN above {n}");
        return;
    }
    for (name, q4) in [("Qwen3MoeForCausalLM", false), ("Qwen2MoEForCausalLM", true)] {
        let Some(dir) = fixture(name) else { continue };
        for at in [1u64, 2, 5] {
            let mut outs = Vec::new();
            let mut files = Vec::new();
            for k in 0..2 {
                let (mut m, ex) = loaded(&dir, false);
                if q4 {
                    m.shed_dense_to_q4();
                }
                let c = m.cfg.clone();
                let res = ex.expect("fixture has experts");
                let mut path = std::env::temp_dir();
                path.push(format!("weaver-devdec-refuse-{name}-{at}-{}-{k}.bin", std::process::id()));
                let cont = write_q4_container(&path, &res, 32).expect("container");
                let layout = Layout::new(c.hidden, c.moe_intermediate, 32);
                let mut q = Q4Paged::new(cont, layout, c.n_experts, 64, true);
                let t = toks(n + 2, c.vocab, 7);
                let seq = if k == 0 {
                    let c0 = weaver_engine::model::device_resident_chunks();
                    let g0 = weaver_engine::gpu::grouped_launches();
                    weaver_engine::gpu::test_refuse_grouped(at);
                    let l = m.forward(&t[..n], &mut q);
                    let fired = !weaver_engine::gpu::test_refusal_pending();
                    weaver_engine::gpu::test_refuse_grouped(0);
                    // Every fixture has at least two grouped launches per prefill.
                    assert!(fired || at > 2, "{name}: the refusal at launch {at} never fired");
                    eprintln!("{name}: refusal at launch {at} fired: {fired}");
                    assert!(
                        weaver_engine::model::device_resident_chunks() > c0,
                        "{name} refusal at {at}: the residual stream never went to the card"
                    );
                    assert!(weaver_engine::gpu::grouped_launches() > g0, "{name}: no grouped launch ran at all");
                    vec![l, m.forward(&t[n..n + 1], &mut q)]
                } else {
                    let mut l = Vec::new();
                    for i in 0..n {
                        l = m.forward(&t[i..i + 1], &mut q);
                    }
                    vec![l, m.forward(&t[n..n + 1], &mut q)]
                };
                outs.push(seq);
                files.push(path);
            }
            for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
                close_rel(a, b, 5e-3, &format!("{name} refusal at launch {at}, step {i}"));
            }
            for f in files {
                std::fs::remove_file(f).ok();
            }
        }
    }
}

/// Like [`close`] with a looser bar: a prefill's experts round their inputs to
/// fp16 on the tensor cores (2^-11 relative), the stepwise host does not.
fn close_rel(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = b.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(worst <= tol * scale, "{what}: prefill vs stepwise differ by {worst:e} (scale {scale})");
}

#[test]
fn paged_device_experts_match_including_under_router_prefetch() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    for name in ["Qwen3MoeForCausalLM", "Qwen2MoEForCausalLM", "OLMoEForCausalLM", "MixtralForCausalLM"] {
        // 5 slots: demand paging misses all the time, so slots are recycled
        // while the device step's kernels still queue behind them.
        family(name, true, 64, false, 32);
        family(name, true, 5, false, 32);
        family(name, true, 5, true, 32);
    }
}


// --- the 35B's shapes in miniature: what the round-2 kernels need ----------------
//
// The small hybrid above is too narrow for the fast paths (dk = 4, 16-wide rows):
// the split GatedDeltaNet step wants dk in 8 slices, the grouped launches want
// 32-multiple rows, and in_qkv/in_z fuse only when both are 4-bit with
// conv_dim % vd == 0. This one has all of that, a dense half shed to 4 bits on
// the card, and paged 4-bit experts with the shared expert in their group.

#[allow(non_snake_case)]
fn hybrid_wide() -> PathBuf {
    const H: usize = 64;
    const V: usize = 64;
    const E: usize = 8;
    const I: usize = 32;
    const NKH: usize = 2;
    const DK: usize = 32;
    const NVH: usize = 4;
    const DVD: usize = 32;
    const CONV: usize = 4;
    const KD: usize = NKH * DK;
    const VD: usize = NVH * DVD;
    const CD: usize = 2 * KD + VD;
    const NH: usize = 4;
    const HD: usize = 32;
    const NKV: usize = 2;
    let config = format!(
        r#"{{
  "architectures": ["Qwen3_5MoeForConditionalGeneration"],
  "model_type": "qwen3_5_moe",
  "text_config": {{
    "model_type": "qwen3_5_moe_text",
    "hidden_size": {H}, "num_hidden_layers": 4, "num_attention_heads": {NH},
    "num_key_value_heads": {NKV}, "head_dim": {HD}, "vocab_size": {V}, "rms_norm_eps": 1e-06,
    "intermediate_size": {I}, "moe_intermediate_size": {I}, "shared_expert_intermediate_size": {I},
    "num_experts": {E}, "num_experts_per_tok": 2, "attn_output_gate": true,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_num_key_heads": {NKH}, "linear_key_head_dim": {DK},
    "linear_num_value_heads": {NVH}, "linear_value_head_dim": {DVD},
    "linear_conv_kernel_dim": {CONV}, "mamba_ssm_dtype": "float32",
    "rope_parameters": {{ "rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "rope_type": "default" }}
  }}
}}"#
    );
    let t = |n: &str, s: Vec<usize>, d: Vec<f32>| (n.to_string(), s, d);
    let p = "model.language_model.";
    let mut ts = vec![
        t(&format!("{p}embed_tokens.weight"), vec![V, H], vals(V * H, 1, 0.2)),
        t(&format!("{p}norm.weight"), vec![H], vals(H, 2, 0.02)),
        t("lm_head.weight", vec![V, H], vals(V * H, 3, 0.2)),
    ];
    for l in 0..4u64 {
        let pre = format!("{p}layers.{l}.");
        ts.push(t(&format!("{pre}input_layernorm.weight"), vec![H], vals(H, 10 + l, 0.02)));
        ts.push(t(&format!("{pre}post_attention_layernorm.weight"), vec![H], vals(H, 20 + l, 0.02)));
        ts.push(t(&format!("{pre}mlp.gate.weight"), vec![E, H], vals(E * H, 30 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.gate_proj.weight"), vec![I, H], vals(I * H, 40 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.up_proj.weight"), vec![I, H], vals(I * H, 50 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert.down_proj.weight"), vec![H, I], vals(H * I, 60 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.shared_expert_gate.weight"), vec![1, H], vals(H, 70 + l, 0.15)));
        ts.push(t(&format!("{pre}mlp.experts.gate_up_proj"), vec![E, 2 * I, H], vals(E * 2 * I * H, 80 + l, 0.1)));
        ts.push(t(&format!("{pre}mlp.experts.down_proj"), vec![E, H, I], vals(E * H * I, 90 + l, 0.1)));
        if l < 3 {
            let s = 100 + 10 * l;
            ts.push(t(&format!("{pre}linear_attn.in_proj_qkv.weight"), vec![CD, H], vals(CD * H, s, 0.2)));
            ts.push(t(&format!("{pre}linear_attn.in_proj_z.weight"), vec![VD, H], vals(VD * H, s + 1, 0.2)));
            ts.push(t(&format!("{pre}linear_attn.in_proj_b.weight"), vec![NVH, H], vals(NVH * H, s + 2, 0.2)));
            ts.push(t(&format!("{pre}linear_attn.in_proj_a.weight"), vec![NVH, H], vals(NVH * H, s + 3, 0.2)));
            ts.push(t(&format!("{pre}linear_attn.conv1d.weight"), vec![CD, 1, CONV], vals(CD * CONV, s + 4, 0.3)));
            ts.push(t(&format!("{pre}linear_attn.dt_bias"), vec![NVH], vals(NVH, s + 5, 0.5)));
            ts.push(t(&format!("{pre}linear_attn.A_log"), vec![NVH], vals(NVH, s + 6, 0.5)));
            ts.push(t(&format!("{pre}linear_attn.norm.weight"), vec![DVD], vec![1.0; DVD]));
            ts.push(t(&format!("{pre}linear_attn.out_proj.weight"), vec![H, VD], vals(H * VD, s + 7, 0.2)));
        } else {
            let qw = NH * HD * 2;
            ts.push(t(&format!("{pre}self_attn.q_proj.weight"), vec![qw, H], vals(qw * H, 200, 0.2)));
            ts.push(t(&format!("{pre}self_attn.k_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, 201, 0.2)));
            ts.push(t(&format!("{pre}self_attn.v_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, 202, 0.2)));
            ts.push(t(&format!("{pre}self_attn.o_proj.weight"), vec![H, NH * HD], vals(H * NH * HD, 203, 0.2)));
            ts.push(t(&format!("{pre}self_attn.q_norm.weight"), vec![HD], vals(HD, 204, 0.02)));
            ts.push(t(&format!("{pre}self_attn.k_norm.weight"), vec![HD], vals(HD, 205, 0.02)));
        }
    }
    let dir = std::env::temp_dir().join(format!("weaver-devdec-wide-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    SafeTensors::write_f32(dir.join("model.safetensors"), &ts).unwrap();
    dir
}

#[test]
fn wide_hybrid_fast_paths_match_host() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let dir = hybrid_wide();
    // 9 slots for 4 layers x 8 experts: a prefill row set can need all 8 of a
    // layer at once, and decode still misses constantly.
    for slots in [64usize, 9] {
        let mut sides = Vec::new();
        let mut files = Vec::new();
        for (k, device) in [true, false].into_iter().enumerate() {
            let l = Model::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
            let mut m = l.model;
            assert!(m.upload_to_gpu() > 0);
            let (shed, _) = m.shed_dense_to_q4();
            assert!(shed > 0, "nothing went to 4 bits");
            m.set_device_decode(device);
            let c = m.cfg.clone();
            let res = l.experts.expect("experts");
            let mut path = std::env::temp_dir();
            path.push(format!("weaver-devdec-wide-{}-{slots}-{k}.bin", std::process::id()));
            let cont = write_q4_container(&path, &res, 32).expect("container");
            let q = Q4Paged::new(cont, Layout::new(c.hidden, c.moe_intermediate, 32), c.n_experts, slots, true);
            files.push(path);
            sides.push((m, q));
        }
        let t = toks(40, 64, 3);
        let s0 = steps();
        let f0 = weaver_engine::devdec::fast_counts();
        let mut outs: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
        for k in 0..2 {
            let (m, q) = &mut sides[k];
            outs[k].push(m.forward(&t[..5], q));
            for i in 5..20 {
                outs[k].push(m.forward(&t[i..i + 1], q));
            }
            // A host prefill in the middle, then decode again.
            outs[k].push(m.forward(&t[20..23], q));
            for i in 23..40 {
                outs[k].push(m.forward(&t[i..i + 1], q));
            }
        }
        let ran = steps() - s0;
        for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
            close(a, b, &format!("wide hybrid, {slots} slots, step {i}"));
        }
        assert!(ran >= 32, "device path ran {ran} steps");
        let f1 = weaver_engine::devdec::fast_counts();
        assert!(f1.0 > f0.0, "{slots} slots: the grouped MoE launch never ran");
        assert!(f1.1 > f0.1, "the fused in-projections never ran");
        assert!(f1.2 > f0.2, "the split GatedDeltaNet step never ran");
        drop(sides);
        for f in files {
            std::fs::remove_file(f).ok();
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `WEAVER_CPU_EXPERTS`: experts the host-RAM tier holds are computed on the CPU
/// beside the card's grouped launch instead of being promoted. Same logits as the
/// host path to the device tolerance, the same as the promote path, and the same
/// bits on a second run (the CPU sum has a fixed order at any thread count).
#[test]
fn ram_tier_experts_computed_on_the_cpu_match_and_reproduce() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let dir = hybrid_wide();
    // (device, vram slots, ram slots, cpu experts, WEAVER_CPU_PROMOTE): the host
    // reference, the promote path, the CPU path twice (promoting in the
    // background), and the CPU path that never promotes. 9 VRAM slots for 4
    // layers x 8 experts at top-2 (9, not fewer: the 5-row device prefill
    // announces a whole layer at once): most decode requests miss the card and
    // hit the RAM tier, and background promotions compete for the slots.
    //
    // Policy "1" runs the tier inclusive: in exclusive mode (the default) a
    // promotion is a swap that would overwrite the RAM slot the CPU is reading,
    // so there the CPU-served experts are never promoted; the last case checks
    // that mode.
    let cases = [
        (false, 64usize, 0usize, false, "1"),
        (true, 9, 32, false, "1"),
        (true, 9, 32, true, "1"),
        (true, 9, 32, true, "1"),
        (true, 9, 32, true, "0"),
        (true, 9, 32, true, "x"),
    ];
    let t = toks(40, 64, 9);
    let mut outs: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut files = Vec::new();
    let mut cpu_ran = Vec::new();
    for (k, &(device, slots, ram, cpu, policy)) in cases.iter().enumerate() {
        let exclusive = policy == "x";
        std::env::set_var("WEAVER_CPU_PROMOTE", if exclusive { "1" } else { policy });
        std::env::set_var("WEAVER_RAM_MODE", if exclusive { "exclusive" } else { "inclusive" });
        let l = Model::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let mut m = l.model;
        assert!(m.upload_to_gpu() > 0);
        m.shed_dense_to_q4();
        m.set_device_decode(device);
        let c = m.cfg.clone();
        let res = l.experts.expect("experts");
        let mut path = std::env::temp_dir();
        path.push(format!("weaver-devdec-cpuex-{}-{k}.bin", std::process::id()));
        let cont = write_q4_container(&path, &res, 32).expect("container");
        let mut q = Q4Paged::new(cont, Layout::new(c.hidden, c.moe_intermediate, 32), c.n_experts, slots, true)
            .with_ram(ram);
        files.push(path);
        weaver_engine::cpu_experts::set_enabled(Some(cpu));
        let n0 = weaver_engine::cpu_experts::counts().0;
        let mut o = vec![m.forward(&t[..5], &mut q)];
        for i in 5..t.len() {
            o.push(m.forward(&t[i..i + 1], &mut q));
        }
        weaver_engine::cpu_experts::set_enabled(None);
        std::env::remove_var("WEAVER_CPU_PROMOTE");
        std::env::remove_var("WEAVER_RAM_MODE");
        if cpu && policy == "1" {
            assert!(q.bg_promotes > 0, "no background promotion was issued");
        }
        if exclusive {
            assert_eq!(q.bg_promotes, 0, "exclusive mode promoted a blob the CPU was reading");
        }
        cpu_ran.push(weaver_engine::cpu_experts::counts().0 - n0);
        outs.push(o);
    }
    for k in 1..outs.len() {
        let errs: Vec<String> = outs[0]
            .iter()
            .zip(&outs[k])
            .map(|(a, b)| format!("{:.1e}", a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)))
            .collect();
        eprintln!("case {k} {:?}: per-step max |d| vs host {}", cases[k], errs.join(" "));
    }
    assert_eq!(cpu_ran[1], 0, "the promote path computed experts on the CPU");
    assert!(cpu_ran[2..].iter().all(|&n| n > 0), "no expert ran on the CPU: {cpu_ran:?}");
    for (i, a) in outs[0].iter().enumerate() {
        close(&outs[1][i], a, &format!("promote vs host, step {i}"));
        close(&outs[2][i], a, &format!("cpu experts vs host, step {i}"));
        close(&outs[4][i], a, &format!("cpu experts (never promoted) vs host, step {i}"));
        close(&outs[5][i], a, &format!("cpu experts, exclusive tier, vs host, step {i}"));
    }
    for (i, (a, b)) in outs[2].iter().zip(&outs[3]).enumerate() {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "cpu experts: two runs differ at step {i}"
        );
    }
    for f in files {
        std::fs::remove_file(f).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A cache smaller than one layer's expert set: the device step consumes the
/// layer a chunk at a time instead of asking the pager for more slots than it
/// has (which panics). Paging is transparent, so the logits are those of a cache
/// with room to spare.
#[test]
fn a_layer_larger_than_the_cache_is_consumed_in_chunks() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let dir = hybrid_wide();
    let mut sides = Vec::new();
    let mut files = Vec::new();
    // Device side: 1 slot for top_k = 2. Host side: room for everything.
    for (k, (device, slots)) in [(true, 1usize), (false, 64)].into_iter().enumerate() {
        let l = Model::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let mut m = l.model;
        assert!(m.upload_to_gpu() > 0);
        m.shed_dense_to_q4();
        m.set_device_decode(device);
        let c = m.cfg.clone();
        let res = l.experts.expect("experts");
        let mut path = std::env::temp_dir();
        path.push(format!("weaver-devdec-chunk-{}-{k}.bin", std::process::id()));
        let cont = write_q4_container(&path, &res, 32).expect("container");
        let q = Q4Paged::new(cont, Layout::new(c.hidden, c.moe_intermediate, 32), c.n_experts, slots, true);
        files.push(path);
        sides.push((m, q));
    }
    let t = toks(24, 64, 5);
    let s0 = steps();
    let mut outs: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
    for k in 0..2 {
        let (m, q) = &mut sides[k];
        for &tok in &t {
            outs[k].push(m.forward(&[tok], q));
        }
    }
    assert!(steps() - s0 >= 24, "the device path did not run");
    for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
        close(a, b, &format!("1-slot cache, step {i}"));
    }
    drop(sides);
    for f in files {
        std::fs::remove_file(f).ok();
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The second form of the 4-bit GEMM (128 x 64 tiles, pipelined k loop) is the
/// first form's arithmetic on a different schedule, so on the same weights and
/// tokens every output must have the same bits — on the 9B's projection shapes
/// and on ragged edges (rows and tokens that do not fill a tile). Prints each
/// shape's time per launch for both forms.
#[test]
fn second_form_q4_gemm_matches_the_first_bit_for_bit() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    for &(rows, cols, n, group) in &[
        (12288usize, 4096usize, 4096usize, 128usize),
        (4096, 12288, 4096, 128),
        (8192, 4096, 4096, 128),
        (1024, 4096, 4096, 128),
        (1000, 4096, 100, 128),
        (300, 192, 70, 64),
        (130, 128, 1, 32),
    ] {
        let iters = if rows * cols * n > 1 << 30 { 5 } else { 20 };
        let (a, b, m) = weaver_engine::gpu::q4_gemm_selftest(rows, cols, n, group, iters).expect("selftest ran");
        let tflops = |ms: f32| 2.0 * (rows * cols * n) as f64 / (ms as f64 * 1e-3) / 1e12;
        eprintln!(
            "q4 gemm {rows}x{cols} n={n} g={group}: first {a:.3} ms ({:.1} TFLOP/s), second {b:.3} ms ({:.1} TFLOP/s), x{:.2}",
            tflops(a),
            tflops(b),
            a / b
        );
        assert_eq!(m, 0, "{rows}x{cols} n={n}: {m} outputs differ between the two forms");
    }
}

/// The opt-in faster 4-bit GEMMs (`WEAVER_GEMM_MODE=f16acc|w4a8`) against the
/// exact second form: throughput on the 9B's and the 4B's projection shapes,
/// and error against an f64 reference, with and without activation outliers.
/// Prints the table; asserts only that each stays within a loose error bound.
#[test]
fn faster_q4_gemms_throughput_and_error() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    // 9B: hidden 4096, mlp 12288, q/kv projections 8192 / 1024; 4B: hidden 2560, mlp 9216.
    for &(rows, cols, n, group) in &[
        (12288usize, 4096usize, 4096usize, 32usize),
        (4096, 12288, 4096, 32),
        (8192, 4096, 4096, 32),
        (1024, 4096, 4096, 32),
        (9216, 2560, 4096, 32),
        (2560, 9216, 4096, 32),
        (12288, 4096, 4096, 128),
        (1000, 4096, 100, 32),
        (300, 192, 70, 64),
    ] {
        for &outliers in &[false, true] {
            for mode in [1, 2] {
                // w4a8 runs on int8 `mma` at k32: sm_80 and newer only.
                if mode == 2 && !weaver_engine::gpu::has_sm80() {
                    continue;
                }
                let iters = if rows * cols * n > 1 << 30 { 8 } else { 20 };
                let (a, b, e) = weaver_engine::gpu::q4_gemm_selftest_mode(rows, cols, n, group, iters, mode, outliers)
                    .expect("selftest ran");
                let tf = |ms: f32| 2.0 * (rows * cols * n) as f64 / (ms as f64 * 1e-3) / 1e12;
                eprintln!(
                    "q4 gemm {rows}x{cols} n={n} g={group} outl={} {}: exact {a:.3} ms ({:.1} TF/s), new {b:.3} ms ({:.1} TF/s) x{:.2} | err/rms exact max {:.2e} mean {:.2e}, new max {:.2e} mean {:.2e}, new-vs-exact max {:.2e} mean {:.2e}",
                    outliers as u8,
                    if mode == 1 { "f16acc" } else { "w4a8" },
                    tf(a),
                    tf(b),
                    a / b,
                    e[0],
                    e[1],
                    e[3],
                    e[4],
                    e[5],
                    e[6]
                );
                assert!(e[3] < 0.2, "mode {mode} {rows}x{cols}: max error {} of rms", e[3]);
            }
        }
    }
}

/// A second card as an expert tier (`Q4Paged::with_peer`), here the same card
/// under its own stream and arena so the path runs on one GPU: experts card 0
/// evicts move there and are computed there, and every step's logits match the
/// host reference as closely as card 0 alone does.
#[test]
fn peer_experts_computed_on_a_second_card_match_the_host() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let dir = hybrid_wide();
    let t = toks(40, 64, 9);
    let mut outs: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut files = Vec::new();
    // (device decode, card-0 slots, second card, filled at load): host
    // reference, card 0 alone, the second card fed only by card 0's
    // evictions, and the second card filled at load. 9 slots for 4 layers x 8
    // experts: most requests miss card 0.
    let cases = [(false, 64usize, false, false), (true, 9, false, false), (true, 9, true, false), (true, 9, true, true)];
    for (k, &(device, slots, peer, fill)) in cases.iter().enumerate() {
        let l = Model::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
        let mut m = l.model;
        assert!(m.upload_to_gpu() > 0);
        m.shed_dense_to_q4();
        m.set_device_decode(device);
        let c = m.cfg.clone();
        let res = l.experts.expect("experts");
        let mut path = std::env::temp_dir();
        path.push(format!("weaver-devdec-peer-{}-{k}.bin", std::process::id()));
        let cont = write_q4_container(&path, &res, 32).expect("container");
        files.push(path);
        let mut q = Q4Paged::new(cont, Layout::new(c.hidden, c.moe_intermediate, 32), c.n_experts, slots, true);
        if peer {
            std::env::set_var("WEAVER_PEER_GIB", "0.01");
            std::env::set_var("WEAVER_PEER_FILL", if fill { "1" } else { "0" });
            q = q.with_peer(weaver_engine::gpu::chosen_card());
            std::env::remove_var("WEAVER_PEER_GIB");
            std::env::remove_var("WEAVER_PEER_FILL");
            assert!(q.peer_slots() > 0, "the second tier did not open");
            if fill {
                // Let the loader land everything, so decode meets a full card.
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        }
        let mut o = vec![m.forward(&t[..5], &mut q)];
        for i in 5..t.len() {
            o.push(m.forward(&t[i..i + 1], &mut q));
        }
        if peer {
            assert!(q.peer_hits > 0, "case {k}: no expert was computed on the second card");
            if !fill {
                assert!(q.peer_moves > 0, "nothing card 0 evicted moved to the second card");
            }
        }
        outs.push(o);
    }
    for k in 1..outs.len() {
        for (i, a) in outs[0].iter().enumerate() {
            close(&outs[k][i], a, &format!("case {k} vs host, step {i}"));
        }
    }
    for f in files {
        std::fs::remove_file(f).ok();
    }
}
