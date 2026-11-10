//! Multi-family engine tests against real HuggingFace checkpoints.
//!
//! The fixtures are `hf-internal-testing/tiny-random-*` checkpoints fetched into
//! `target/hf/` (see `DESIGN.md` §14). They are real files with each family's
//! authentic tensor names and layouts, just with tiny dimensions — which is what
//! makes them useful: they are the *only* thing that validates name resolution
//! without a 16 GB download.
//!
//! Each family is asserted on four things:
//! 1. it loads with zero unconsumed tensors (the architecture was detected right)
//! 2. prefill produces finite logits and depends on the prompt
//! 3. incremental decode reproduces batched prefill (RoPE/cache/mask oracle)
//! 4. expert paging reproduces resident weights (pager oracle)
//!
//! Fixtures are skipped if absent so `cargo test` still runs after `cargo clean`;
//! `families_present` records how many actually ran.

use std::path::{Path, PathBuf};

use weaver_engine::expert::{self, ExpertSource, NoExperts, PagedExperts};
use weaver_engine::model::{Loaded, Model};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn prompt(vocab: usize) -> Vec<u32> {
    (0..8).map(|i| ((i * 37 + 11) % vocab) as u32).collect()
}

fn check(family: &str) -> bool {
    let dir = root().join(family);
    if !dir.join("config.json").exists() {
        eprintln!("SKIP {family}: no fixture at {}", dir.display());
        return false;
    }
    let l: Loaded = Model::load(&dir).unwrap_or_else(|e| panic!("{family}: load failed: {e}"));
    let vocab = l.model.cfg.vocab;
    let tok = prompt(vocab);

    assert!(
        l.unused.is_empty(),
        "{family}: {} tensors never consumed (architecture mis-detected): {:?}",
        l.unused.len(),
        &l.unused[..l.unused.len().min(8)]
    );

    // 1. prefill
    let mut l1 = Model::load(&dir).unwrap();
    let mut noexp = NoExperts;
    let logits = match l1.experts.as_mut() {
        Some(r) => l1.model.forward(&tok, r),
        None => l1.model.forward(&tok, &mut noexp),
    };
    assert_eq!(logits.len(), vocab, "{family}: logits shape");
    assert!(logits.iter().all(|v| v.is_finite()), "{family}: non-finite logits");

    // 2. the model must actually respond to its input
    let mut l2 = Model::load(&dir).unwrap();
    let other: Vec<u32> = tok.iter().rev().copied().collect();
    let logits2 = match l2.experts.as_mut() {
        Some(r) => l2.model.forward(&other, r),
        None => l2.model.forward(&other, &mut noexp),
    };
    assert!(
        max_abs_diff(&logits, &logits2) > 1e-6,
        "{family}: logits identical for a different prompt — the model is ignoring its input"
    );

    // 3. incremental decode == batched prefill
    let mut l3 = Model::load(&dir).unwrap();
    let (head, tail) = tok.split_at(tok.len() - 1);
    let step = match l3.experts.as_mut() {
        Some(r) => {
            l3.model.forward(head, r);
            l3.model.forward(tail, r)
        }
        None => {
            l3.model.forward(head, &mut noexp);
            l3.model.forward(tail, &mut noexp)
        }
    };
    let d = max_abs_diff(&logits, &step);
    assert!(d < 1e-5, "{family}: decode vs prefill logits differ by {d}");

    // 4. paging == resident
    if let Some(res) = l1.experts.as_ref() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-fam-{}-{}.bin", family, std::process::id()));
        let container = expert::write_container(&tmp, res).expect("pack container");
        let mut l4 = Model::load(&dir).unwrap();
        let c = l4.model.cfg.clone();

        // (a) Two slots for 4+ experts: every read evicts, and the logits must
        // still equal the resident run exactly. A forward pass touches each
        // (layer, expert) once, so hits here would be a bug, not good news.
        let mut paged = PagedExperts::new(container, c.hidden, c.moe_intermediate, c.n_experts, 2);
        let got = l4.model.forward(&tok, &mut paged);
        let d = max_abs_diff(&logits, &got);
        assert!(d < 1e-6, "{family}: paged vs resident differ by {d}");
        let s = paged.stats();
        assert!(s.misses > 0, "{family}: paging never missed, test proves nothing");
        assert_eq!(s.hits, 0, "{family}: 2 slots cannot hit within a single pass");

        // (b) With every layer's experts resident, the next decode call must
        // re-read nothing. That is the hot-set claim from DESIGN.md §8, and it
        // is what makes the steady state cheap: streaming cost is paid once per
        // distinct expert, not once per token.
        let mut tmp2 = std::env::temp_dir();
        tmp2.push(format!("weaver-fam2-{}-{}.bin", family, std::process::id()));
        let container2 = expert::write_container(&tmp2, res).expect("pack container");
        let cap = c.n_experts * c.n_layers;
        let mut paged2 = PagedExperts::new(container2, c.hidden, c.moe_intermediate, c.n_experts, cap);
        l4.model.reset();
        l4.model.forward(&tok, &mut paged2);
        let after_prefill = paged2.stats();
        l4.model.forward(&[tok[tok.len() - 1]], &mut paged2);
        let s2 = paged2.stats();
        let new_misses = s2.misses.saturating_sub(after_prefill.misses);
        assert_eq!(new_misses, 0, "{family}: decode re-read {new_misses} experts");
        assert!(s2.hits > after_prefill.hits, "{family}: decode hit nothing");

        eprintln!(
            "  {family}: OK  logits[{vocab}]  evicting pass {} misses; resident decode {} hits / 0 misses, {:.1} KB read",
            s.misses,
            s2.hits - after_prefill.hits,
            s2.bytes_read as f64 / 1e3
        );
        std::fs::remove_file(&tmp).ok();
        std::fs::remove_file(&tmp2).ok();
    } else {
        eprintln!("  {family}: OK  logits[{vocab}]  dense (no experts to page)");
    }
    true
}

macro_rules! family_test {
    ($name:ident, $dir:literal) => {
        #[test]
        fn $name() {
            check($dir);
        }
    };
}

family_test!(llama_dense, "LlamaForCausalLM");
family_test!(mixtral_moe, "MixtralForCausalLM");
family_test!(olmoe_sparse, "OLMoEForCausalLM");
family_test!(qwen2_moe_shared, "Qwen2MoEForCausalLM");
family_test!(qwen3_moe_qk_norm, "Qwen3MoeForCausalLM");
family_test!(deepseek_v3_mla, "DeepseekV3ForCausalLM");

/// Fails if the fixtures were never downloaded, so a green run cannot silently
/// mean "zero families were tested".
#[test]
fn families_present() {
    let n = std::fs::read_dir(root())
        .map(|d| d.filter_map(|e| e.ok()).filter(|e| e.path().join("config.json").exists()).count())
        .unwrap_or(0);
    if n == 0 {
        panic!("no fixtures under {} — run the download step from DESIGN.md §14", root().display());
    }
    eprintln!("{n} families available under {}", root().display());
}
