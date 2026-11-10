//! Layer-by-layer comparison against HuggingFace intermediates.
//!
//! `reference.rs` says *that* the stack disagrees with `transformers`; this says
//! *where*. `bench/ref_trace.py` dumps `hidden_states` for the same prompt:
//! index 0 is the embedding output and index `i+1` is the output of layer `i`.
//!
//! The embedding comparison is a hard assertion — it is the check that weights
//! and their `[out, in]` layout were read correctly, and it holds for every
//! family. The per-layer tables are printed for diagnosis.

use std::path::{Path, PathBuf};

use weaver_engine::expert::{ExpertSource, NoExperts};
use weaver_engine::math;
use weaver_engine::model::{Loaded, Model};

const N: usize = 8;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf")
}

fn read_f32(p: &Path) -> Option<Vec<f32>> {
    std::fs::read(p)
        .ok()
        .map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn check(family: &str) {
    let dir = root().join(family);
    let Some(_) = read_f32(&dir.join("ref_trace_h0.bin")) else {
        eprintln!("SKIP {family}: no trace dump (run `python3 bench/ref_trace.py`)");
        return;
    };
    let Loaded { mut model, mut experts, .. } = Model::load(&dir).unwrap();
    let hidden = model.cfg.hidden;
    let vocab = model.cfg.vocab;
    let tok: Vec<u32> = (0..N).map(|i| ((i * 37 + 11) % vocab) as u32).collect();

    let mut noexp = NoExperts;
    let (_, trace) = {
        let ex: &mut dyn ExpertSource = match experts.as_mut() {
            Some(r) => r,
            None => &mut noexp,
        };
        model.forward_trace(&tok, ex)
    };

    if let Some(emb) = read_f32(&dir.join("ref_trace_embed.bin")) {
        let mine: Vec<f32> = tok
            .iter()
            .flat_map(|&t| {
                let mut r = vec![0.0f32; hidden];
                model.embed.row_into(t as usize, hidden, &mut r);
                r
            })
            .collect();
        let d = max_diff(&mine, &emb);
        assert!(d < 1e-6, "{family}: embeddings differ by {d} — wrong tensor or layout");
        eprintln!("  {family}: embed OK (max|diff| {d:.1e})");
    }

    for (i, got) in trace.iter().enumerate() {
        let Some(want) = read_f32(&dir.join(format!("ref_trace_h{i}.bin"))) else {
            break;
        };
        if got.len() != want.len() {
            eprintln!("  {family}: h{i} size mismatch {} vs {}", got.len(), want.len());
            break;
        }
        let mut abs_pos = Vec::with_capacity(N);
        let mut rel_pos = Vec::with_capacity(N);
        for p in 0..N {
            let g = &got[p * hidden..(p + 1) * hidden];
            let w = &want[p * hidden..(p + 1) * hidden];
            let d = max_diff(g, w);
            let mag = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            abs_pos.push(format!("{d:.1e}"));
            rel_pos.push(format!("{:.1e}", if mag > 0.0 { d / mag } else { 0.0 }));
        }
        let per_pos = abs_pos;
        let label = if i == 0 { "embed_out".to_string() } else { format!("layer{}", i - 1) };
        // Some versions append the post-final-norm state as the last entry, so
        // report both for the final layer rather than assuming which it is.
        let extra = if i + 1 == trace.len() {
            let mut normed = got.clone();
            for r in 0..(normed.len() / hidden) {
                math::rmsnorm(&mut normed[r * hidden..(r + 1) * hidden], &model.norm, model.cfg.rms_eps);
            }
            format!("  normed-vs-this {:.1e}", max_diff(&normed, &want))
        } else {
            String::new()
        };
        eprintln!(
            "  {family}: {label:10} max|diff| {:.2e}{extra}\n       abs [{}]\n       rel [{}]",
            max_diff(got, &want),
            per_pos.join(" "),
            rel_pos.join(" ")
        );
    }
}

macro_rules! trace_test {
    ($name:ident, $dir:literal) => {
        #[test]
        fn $name() {
            check($dir);
        }
    };
}

trace_test!(llama_dense, "LlamaForCausalLM");
trace_test!(mixtral_moe, "MixtralForCausalLM");
trace_test!(olmoe_sparse, "OLMoEForCausalLM");
trace_test!(qwen2_moe_shared, "Qwen2MoEForCausalLM");
trace_test!(qwen3_moe_qk_norm, "Qwen3MoeForCausalLM");
trace_test!(deepseek_v3_mla, "DeepseekV3ForCausalLM");
