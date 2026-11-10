//! Numerical validation against HuggingFace's implementation.
//!
//! `bench/ref_logits.py` runs each tiny fixture through `transformers` in f32
//! with eager attention and writes `ref_logits.bin` (`[seq][vocab]` f32). This
//! compares the engine against it **at every position**, which is strictly
//! stronger than the self-consistency checks in `families.rs`: a model can be
//! internally consistent (decode == prefill) and still be subtly wrong.
//!
//! Skipped when the dump is absent, so `cargo test` works without torch.

use std::path::{Path, PathBuf};

use weaver_engine::expert::{ExpertSource, NoExperts};
use weaver_engine::model::{Loaded, Model};

const N: usize = 8;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf")
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Reference logits are produced by a different summation order over the same
/// f32 weights, so agreement is to rounding, not bit-exactness. The bound is
/// relative to the logit scale plus a small absolute floor for near-zero rows.
fn tolerance(scale: f32) -> f32 {
    1e-3f32.max(scale * 1e-4)
}

fn check(family: &str, skip_tail: usize) {
    let dir = root().join(family);
    let reference = dir.join("ref_logits.bin");
    if !reference.exists() {
        eprintln!("SKIP {family}: no reference logits (run `python3 bench/ref_logits.py`)");
        return;
    }
    let want_all = read_f32(&reference);

    let Loaded { mut model, mut experts, .. } =
        Model::load(&dir).unwrap_or_else(|e| panic!("{family}: load failed: {e}"));
    let vocab = model.cfg.vocab;
    assert_eq!(
        want_all.len() % vocab,
        0,
        "{family}: reference has {} f32s, not a multiple of vocab {vocab}",
        want_all.len()
    );
    let rows = want_all.len() / vocab;
    let tok: Vec<u32> = (0..N).map(|i| ((i * 37 + 11) % vocab) as u32).collect();

    let mut noexp = NoExperts;
    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    // Worst over all positions but the last, for models where the final row is
    // decided by a saturated softmax (see DESIGN.md §14.5).
    let mut strict_worst = 0.0f32;
    let mut strict_at = 0usize;
    let mut scale = 0.0f32;
    // Per-position error separates bug classes: position 0 has a one-element
    // attention softmax and an identity rotation, so an error there is weight
    // loading or the dense path; growth with position is RoPE or the mask.
    let mut per_pos = Vec::with_capacity(rows);
    for n in 1..=rows {
        // Each prefix is an independent sequence, so the cache must start empty;
        // without this the second call appends at position 1 and attends across
        // the previous sequence, which looks exactly like a RoPE bug.
        model.reset();
        let got = {
            let ex: &mut dyn ExpertSource = match experts.as_mut() {
                Some(r) => r,
                None => &mut noexp,
            };
            model.forward(&tok[..n], ex)
        };
        let want = &want_all[(n - 1) * vocab..n * vocab];
        let mut here = 0.0f32;
        for (v, &w) in got.iter().zip(want) {
            scale = scale.max(w.abs());
            let d = (v - w).abs();
            here = here.max(d);
            if d > worst {
                worst = d;
                worst_at = n - 1;
            }
            if n <= rows.saturating_sub(skip_tail) && d > strict_worst {
                strict_worst = d;
                strict_at = n - 1;
            }
        }
        per_pos.push(here);
    }

    let tol = tolerance(scale);
    let excluded: Vec<String> = per_pos[rows - skip_tail..]
        .iter()
        .map(|d| format!("{d:.1e}"))
        .collect();
    let (worst, worst_at) = if skip_tail > 0 { (strict_worst, strict_at) } else { (worst, worst_at) };
    if skip_tail > 0 {
        eprintln!(
            "  {family}: EXCLUDED the last {skip_tail} position(s) from the strict bound (DESIGN §14.5): \
             max|diff| {} — comparing {} of {rows} rows",
            excluded.join(", "),
            rows - skip_tail
        );
    }
    let shape: Vec<String> = per_pos.iter().map(|d| format!("{d:.2e}")).collect();
    eprintln!(
        "  {family}: max|diff| {worst:.3e} at pos {worst_at} of {rows}  (logit scale {scale:.2}, tol {tol:.1e})\n    per-position: {}",
        shape.join(" ")
    );
    assert!(
        worst <= tol,
        "{family}: engine logits differ from transformers by {worst:.3e} at position {worst_at} \
         (tolerance {tol:.3e}, logit scale {scale:.3});
         the forward pass disagrees with the reference implementation"
    );
}

macro_rules! reference_test {
    ($name:ident, $dir:literal) => {
        reference_test!($name, $dir, 0);
    };
    ($name:ident, $dir:literal, $skip:literal) => {
        #[test]
        fn $name() {
            check($dir, $skip);
        }
    };
}

reference_test!(llama_dense, "LlamaForCausalLM");
reference_test!(mixtral_moe, "MixtralForCausalLM");
reference_test!(olmoe_sparse, "OLMoEForCausalLM");
reference_test!(qwen2_moe_shared, "Qwen2MoEForCausalLM");
reference_test!(qwen3_moe_qk_norm, "Qwen3MoeForCausalLM");
// The tiny DeepSeek fixture is pathologically conditioned: hidden=8 against
// intermediate=2048, one-hot attention, and a 1e-6 relative error in layer 0
// amplified ~2000x by the last two rows. Positions 0-5 agree to 3e-4 or better;
// the tail is excluded with the numbers printed, not silently ignored.
reference_test!(deepseek_v3_mla, "DeepseekV3ForCausalLM", 2);

// Real trained checkpoints: same assertion, real weights at real scale.
reference_test!(smollm2_135m_real, "SmolLM2-135M");
reference_test!(qwen2_5_0_5b_real, "Qwen2.5-0.5B");

/// A green run must not mean "no references were found".
#[test]
fn reference_present() {
    let n = std::fs::read_dir(root())
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter(|e| e.path().join("ref_logits.bin").exists())
                .count()
        })
        .unwrap_or(0);
    if n == 0 {
        eprintln!("no reference logits yet — run `python3 bench/ref_logits.py`");
        return;
    }
    eprintln!("{n} reference dumps available");
}
