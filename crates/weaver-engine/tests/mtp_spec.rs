//! Speculative decode on a hybrid (GatedDeltaNet + attention) model, with the
//! multi-token-prediction head as the draft.
//!
//! Three things are pinned here, on a synthetic Qwen3.5-shaped checkpoint:
//!
//! * a verification pass rolled back to row `j` leaves exactly the cache a
//!   plain forward of the kept rows would have left — recurrent state included;
//! * the `mtp.*` loader reads a Qwen3.5 MTP head and runs it;
//! * greedy speculative decoding emits the target's own greedy sequence, with
//!   the real MTP draft and with a draft that is right only some of the time.

use std::path::PathBuf;

use weaver_engine::model::Model;
use weaver_engine::mtp::Mtp;
use weaver_engine::spec::{spec_generate_hidden, HiddenDraft};
use weaver_engine::expert::ResidentExperts;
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

const CONFIG: &str = r#"{
  "architectures": ["Qwen3_5MoeForConditionalGeneration"],
  "model_type": "qwen3_5_moe",
  "text_config": {
    "model_type": "qwen3_5_moe_text",
    "hidden_size": 16, "num_hidden_layers": 4, "num_attention_heads": 2,
    "num_key_value_heads": 1, "head_dim": 8, "vocab_size": 32, "rms_norm_eps": 1e-06,
    "intermediate_size": 8, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
    "num_experts": 4, "num_experts_per_tok": 2, "attn_output_gate": true,
    "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
    "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 2,
    "linear_value_head_dim": 4, "linear_conv_kernel_dim": 3, "mamba_ssm_dtype": "float32",
    "mtp_num_hidden_layers": 1,
    "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"}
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

type T = (String, Vec<usize>, Vec<f32>);

fn t(name: &str, shape: Vec<usize>, data: Vec<f32>) -> T {
    (name.to_string(), shape, data)
}

/// Attention + MoE tensors of one full-attention layer under `pre`.
fn attn_moe(ts: &mut Vec<T>, pre: &str, seed: u64, per_expert: bool) {
    ts.push(t(&format!("{pre}input_layernorm.weight"), vec![H], vals(H, seed, 0.02)));
    ts.push(t(&format!("{pre}post_attention_layernorm.weight"), vec![H], vals(H, seed + 1, 0.02)));
    let qw = NH * HD * 2;
    ts.push(t(&format!("{pre}self_attn.q_proj.weight"), vec![qw, H], vals(qw * H, seed + 2, 0.2)));
    ts.push(t(&format!("{pre}self_attn.k_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, seed + 3, 0.2)));
    ts.push(t(&format!("{pre}self_attn.v_proj.weight"), vec![NKV * HD, H], vals(NKV * HD * H, seed + 4, 0.2)));
    ts.push(t(&format!("{pre}self_attn.o_proj.weight"), vec![H, NH * HD], vals(H * NH * HD, seed + 5, 0.2)));
    ts.push(t(&format!("{pre}self_attn.q_norm.weight"), vec![HD], vals(HD, seed + 6, 0.02)));
    ts.push(t(&format!("{pre}self_attn.k_norm.weight"), vec![HD], vals(HD, seed + 7, 0.02)));
    moe(ts, pre, seed + 10, per_expert);
}

fn moe(ts: &mut Vec<T>, pre: &str, seed: u64, per_expert: bool) {
    ts.push(t(&format!("{pre}mlp.gate.weight"), vec![E, H], vals(E * H, seed, 0.15)));
    ts.push(t(&format!("{pre}mlp.shared_expert.gate_proj.weight"), vec![I, H], vals(I * H, seed + 1, 0.15)));
    ts.push(t(&format!("{pre}mlp.shared_expert.up_proj.weight"), vec![I, H], vals(I * H, seed + 2, 0.15)));
    ts.push(t(&format!("{pre}mlp.shared_expert.down_proj.weight"), vec![H, I], vals(H * I, seed + 3, 0.15)));
    ts.push(t(&format!("{pre}mlp.shared_expert_gate.weight"), vec![1, H], vals(H, seed + 4, 0.15)));
    if per_expert {
        for e in 0..E {
            let s = seed + 20 + 3 * e as u64;
            ts.push(t(&format!("{pre}mlp.experts.{e}.gate_proj.weight"), vec![I, H], vals(I * H, s, 0.1)));
            ts.push(t(&format!("{pre}mlp.experts.{e}.up_proj.weight"), vec![I, H], vals(I * H, s + 1, 0.1)));
            ts.push(t(&format!("{pre}mlp.experts.{e}.down_proj.weight"), vec![H, I], vals(H * I, s + 2, 0.1)));
        }
    } else {
        ts.push(t(&format!("{pre}mlp.experts.gate_up_proj"), vec![E, 2 * I, H], vals(E * 2 * I * H, seed + 5, 0.1)));
        ts.push(t(&format!("{pre}mlp.experts.down_proj"), vec![E, H, I], vals(E * H * I, seed + 6, 0.1)));
    }
}

fn gdn(ts: &mut Vec<T>, pre: &str, seed: u64) {
    ts.push(t(&format!("{pre}input_layernorm.weight"), vec![H], vals(H, seed, 0.02)));
    ts.push(t(&format!("{pre}post_attention_layernorm.weight"), vec![H], vals(H, seed + 1, 0.02)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_qkv.weight"), vec![CD, H], vals(CD * H, seed + 2, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_z.weight"), vec![VD, H], vals(VD * H, seed + 3, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_b.weight"), vec![NVH, H], vals(NVH * H, seed + 4, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.in_proj_a.weight"), vec![NVH, H], vals(NVH * H, seed + 5, 0.2)));
    ts.push(t(&format!("{pre}linear_attn.conv1d.weight"), vec![CD, 1, CONV], vals(CD * CONV, seed + 6, 0.3)));
    ts.push(t(&format!("{pre}linear_attn.dt_bias"), vec![NVH], vec![1.0; NVH]));
    ts.push(t(&format!("{pre}linear_attn.A_log"), vec![NVH], vec![-1.0; NVH]));
    ts.push(t(&format!("{pre}linear_attn.norm.weight"), vec![DVD], vec![1.0; DVD]));
    ts.push(t(&format!("{pre}linear_attn.out_proj.weight"), vec![H, VD], vals(H * VD, seed + 7, 0.2)));
    moe(ts, pre, seed + 10, false);
}

/// The target checkpoint in `dir`, and the MTP head in `dir/mtp`.
fn fixture() -> PathBuf {
    let p = "model.language_model.";
    let mut ts: Vec<T> = Vec::new();
    ts.push(t(&format!("{p}embed_tokens.weight"), vec![V, H], vals(V * H, 1, 0.6)));
    ts.push(t(&format!("{p}norm.weight"), vec![H], vals(H, 2, 0.02)));
    ts.push(t("lm_head.weight", vec![V, H], vals(V * H, 3, 0.6)));
    gdn(&mut ts, &format!("{p}layers.0."), 100);
    attn_moe(&mut ts, &format!("{p}layers.1."), 200, false);
    gdn(&mut ts, &format!("{p}layers.2."), 300);
    attn_moe(&mut ts, &format!("{p}layers.3."), 400, false);

    let mut mt: Vec<T> = Vec::new();
    mt.push(t("mtp.fc.weight", vec![H, 2 * H], vals(H * 2 * H, 500, 0.2)));
    mt.push(t("mtp.pre_fc_norm_embedding.weight", vec![H], vals(H, 501, 0.02)));
    mt.push(t("mtp.pre_fc_norm_hidden.weight", vec![H], vals(H, 502, 0.02)));
    mt.push(t("mtp.norm.weight", vec![H], vals(H, 503, 0.02)));
    attn_moe(&mut mt, "mtp.layers.0.", 600, true);

    let dir = std::env::temp_dir().join(format!("weaver-mtp-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("mtp")).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    SafeTensors::write_f32(dir.join("model.safetensors"), &ts).unwrap();
    SafeTensors::write_f32(dir.join("mtp").join("mtp.safetensors"), &mt).unwrap();
    dir
}

fn argmax(v: &[f32]) -> u32 {
    weaver_engine::gen::argmax(v)
}

fn greedy(model: &mut Model, ex: &mut ResidentExperts, prompt: &[u32], n: usize) -> Vec<u32> {
    model.reset();
    let mut l = model.forward(prompt, ex);
    let mut out = Vec::new();
    for _ in 0..n {
        let x = argmax(&l);
        out.push(x);
        l = model.forward(&[x], ex);
    }
    out
}

/// A draft that knows the right answer and gets every `miss`-th position wrong.
struct Oracle {
    seq: Vec<u32>,
    pos: usize,
    miss: usize,
}

impl HiddenDraft for Oracle {
    fn absorb(&mut self, _m: &Model, next: &[u32], _hs: &[f32]) {
        self.pos += next.len();
    }
    fn propose(&mut self, _m: &Model, _x: u32, _h: &[f32], k: usize) -> Vec<u32> {
        // `pos` counts absorbed positions; the pending x sits at `pos + 1` of
        // the full sequence (prompt included), and the drafts follow it.
        (0..k)
            .map(|j| {
                let i = self.pos + 2 + j;
                let right = self.seq.get(i).copied().unwrap_or(0);
                if (i % self.miss) == 0 { (right + 1) % V as u32 } else { right }
            })
            .collect()
    }
}

/// The CUDA layer's staging is process-global; the cases run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu() -> bool {
    if !weaver_engine::gpu::init() {
        eprintln!("SKIP mtp_spec device: no GPU");
        return false;
    }
    // Create the CUDA streams on this thread before any reader pool exists.
    if let Some(p) = weaver_engine::gpu::alloc(4096) {
        assert!(weaver_engine::gpu::copy_in(p, &[0u8; 4096]), "warm-up copy");
        weaver_engine::gpu::free_ptr(p);
    }
    true
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = b.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(worst <= 2e-4 * scale, "{what}: differ by {worst:e} (scale {scale})");
}

/// The device verifier: each verified row equals a device decode step of that
/// row, a rollback to any kept row leaves the state a plain decode of the kept
/// rows would have, and speculation emits the device decode's own greedy
/// sequence — with the MTP head (its stack also verified on the device) and
/// with a draft that is wrong part of the time.
#[test]
fn device_verify_rows_rollback_and_speculation_match_device_decode() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let dir = fixture();
    let l = Model::load(&dir).unwrap();
    let mut m = l.model;
    let mut ex = l.experts.unwrap();
    assert!(m.upload_to_gpu() > 0, "nothing reached the card");
    let prompt = [3u32, 9, 14, 1, 27, 8];
    let block = [5u32, 11, 2, 30];

    // Rows of one verification against single device steps.
    m.reset();
    m.forward(&prompt, &mut ex);
    let v0 = weaver_engine::devdec::verify_runs();
    let v = m.verify_rows(&block, &mut ex);
    assert_eq!(weaver_engine::devdec::verify_runs(), v0 + 1, "the device verifier did not run");
    m.reset();
    m.forward(&prompt, &mut ex);
    for (j, &t) in block.iter().enumerate() {
        let s = m.forward(&[t], &mut ex);
        close(&v.rows[j], &s, &format!("verified row {j} vs a decode step"));
    }

    // Rollback to every kept row.
    for keep in 0..block.len() {
        m.reset();
        m.forward(&prompt, &mut ex);
        let v0 = weaver_engine::devdec::verify_runs();
        m.verify_rows(&block, &mut ex);
        assert_eq!(weaver_engine::devdec::verify_runs(), v0 + 1);
        assert!(m.rollback_rows(block.len(), keep));
        let a1 = m.forward(&[7], &mut ex);
        let a2 = m.forward(&[19], &mut ex);

        m.reset();
        m.forward(&prompt, &mut ex);
        for &t in &block[..=keep] {
            m.forward(&[t], &mut ex);
        }
        let b1 = m.forward(&[7], &mut ex);
        let b2 = m.forward(&[19], &mut ex);
        close(&a1, &b1, &format!("keep {keep}: first step after the rollback"));
        close(&a2, &b2, &format!("keep {keep}: second step after the rollback"));
    }

    let n = 24;
    let want = greedy(&mut m, &mut ex, &prompt, n);

    // The MTP head's stack on the card too (its experts stay on the host: the
    // fixture is narrower than the 4-bit kernels' 32-wide groups).
    let mut mtp = Mtp::load(dir.join("mtp"), &m.cfg, 8, m.cache_width()).expect("load mtp");
    assert!(mtp.stack.upload_to_gpu() > 0);
    for k in 1..=3 {
        m.reset();
        mtp.reset();
        let v0 = weaver_engine::devdec::verify_runs();
        let got = spec_generate_hidden(&mut m, &mut ex, &mut mtp, &prompt, k, n);
        assert_eq!(got.tokens, want, "MTP draft on the device, k = {k}");
        assert!(weaver_engine::devdec::verify_runs() > v0 + got.blocks, "k {k}: verifications ran on the host");
    }
    let mut full = prompt.to_vec();
    full.extend_from_slice(&want);
    for (k, miss) in [(1, 3), (2, 4), (3, 5)] {
        m.reset();
        let mut o = Oracle { seq: full.clone(), pos: 0, miss };
        let v0 = weaver_engine::devdec::verify_runs();
        let got = spec_generate_hidden(&mut m, &mut ex, &mut o, &prompt, k, n);
        assert_eq!(got.tokens, want, "oracle draft on the device, k = {k}, miss every {miss}");
        assert!(got.accepted > 0 && got.accepted < got.drafted, "k {k}: accepted {} of {}", got.accepted, got.drafted);
        assert_eq!(weaver_engine::devdec::verify_runs(), v0 + got.blocks, "k {k}: a verification left the device");
    }
}

#[test]
fn rollback_matches_a_plain_forward_of_the_kept_rows() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = fixture();
    let l = Model::load(&dir).unwrap();
    let mut m = l.model;
    let mut ex = l.experts.unwrap();
    let prompt = [3u32, 9, 14, 1, 27];
    let block = [5u32, 11, 2, 30];
    for keep in 0..block.len() {
        m.reset();
        m.forward(&prompt, &mut ex);
        weaver_engine::attn::gdn_checkpoints(true);
        m.forward_all(&block, &mut ex);
        assert!(m.rollback_rows(block.len(), keep));
        weaver_engine::attn::gdn_checkpoints(false);
        let got = m.forward(&[7, 19], &mut ex);

        m.reset();
        let mut all = prompt.to_vec();
        all.extend_from_slice(&block[..=keep]);
        all.extend_from_slice(&[7, 19]);
        let want = m.forward(&all, &mut ex);
        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d < 1e-4, "keep {keep}: logits differ by {d}");
    }
}

#[test]
fn mtp_head_loads_and_speculation_is_the_greedy_sequence() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = fixture();
    let l = Model::load(&dir).unwrap();
    let mut m = l.model;
    let mut ex = l.experts.unwrap();
    let prompt = [3u32, 9, 14, 1, 27, 8];
    let n = 24;
    let want = greedy(&mut m, &mut ex, &prompt, n);

    let mut mtp = Mtp::load(dir.join("mtp"), &m.cfg, 8, m.cache_width()).expect("load mtp");
    for k in 1..=3 {
        m.reset();
        mtp.reset();
        let got = spec_generate_hidden(&mut m, &mut ex, &mut mtp, &prompt, k, n);
        assert_eq!(got.tokens, want, "MTP draft, k = {k}");
    }

    // A draft that is right most of the time exercises every acceptance length.
    let mut full = prompt.to_vec();
    full.extend_from_slice(&want);
    for (k, miss) in [(1, 3), (2, 4), (3, 5), (4, 7)] {
        m.reset();
        let mut o = Oracle { seq: full.clone(), pos: 0, miss };
        let got = spec_generate_hidden(&mut m, &mut ex, &mut o, &prompt, k, n);
        assert_eq!(got.tokens, want, "oracle draft, k = {k}, miss every {miss}");
        assert!(got.accepted > 0 && got.accepted < got.drafted, "k {k}: accepted {} of {}", got.accepted, got.drafted);
    }
}
