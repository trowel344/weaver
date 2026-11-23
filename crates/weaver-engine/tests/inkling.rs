//! Inkling 2 (depth-mixed family): incremental decode against the independent
//! f32 reference in `bench/ref_inkling2.py`.
//!
//! Fixtures: `target/hf/tiny-inkling2` (tiny-random/inkling-2: every layer
//! kind, NVFP4 and MXFP8 experts) and `target/hf/tiny-inkling2-loop` (the same
//! weights with a 3-pass loop and seeded controllers, from
//! `bench/make_inkling_loop_fixture.py`). The reference runs the whole sequence
//! at once; the engine runs it one token at a time from its KV, ring and
//! convolution state, so agreement at every position checks both the
//! arithmetic and the decode state.

use std::path::Path;

use weaver_engine::inkling::{InkConfig, InkModel};

fn read_ref(path: &Path) -> Option<(usize, usize, Vec<f32>)> {
    let b = std::fs::read(path).ok()?;
    let t = u32::from_le_bytes(b[0..4].try_into().ok()?) as usize;
    let v = u32::from_le_bytes(b[4..8].try_into().ok()?) as usize;
    let data: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    (data.len() == t * v).then_some((t, v, data))
}

fn ids() -> Vec<u32> {
    include_str!("inkling_ids.txt").trim().split(',').map(|s| s.parse().unwrap()).collect()
}

fn check(family: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf").join(family);
    if !dir.join("config.json").is_file() {
        eprintln!("SKIP {family}: no fixture at {}", dir.display());
        return;
    }
    let Some((t, v, want)) = read_ref(&dir.join("ref_inkling.f32")) else {
        eprintln!("SKIP {family}: no reference logits (run `bench/ref_inkling2.py --ids $(cat tests/inkling_ids.txt)`)");
        return;
    };
    let ids = ids();
    assert_eq!(t, ids.len(), "{family}: reference covers a different sequence");
    let m = InkModel::load(&dir).expect("load");
    assert_eq!(v, m.cfg.vocab);
    let mut st = m.new_state(256);
    let mut worst = 0.0f32;
    for (p, &id) in ids.iter().enumerate() {
        let got = m.step(&mut st, id, true).expect("step").expect("logits");
        let row = &want[p * v..(p + 1) * v];
        let unpadded = m.cfg.unpadded_vocab;
        let scale = row[..unpadded].iter().fold(0.0f32, |a, x| a.max(x.abs())).max(1e-3);
        let diff = got[..unpadded].iter().zip(&row[..unpadded]).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
        worst = worst.max(diff / scale);
        assert!(got[unpadded..].iter().all(|x| *x == f32::NEG_INFINITY), "{family}: padded vocabulary not masked");
        assert!(
            diff <= 2e-3 * scale,
            "{family}, position {p}: engine vs reference differ by {diff:.3e} (logit scale {scale:.3e})"
        );
        let am = |r: &[f32]| r[..unpadded].iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0;
        // A near-tie can flip on f32 rounding; only insist where the margin is real.
        let (ga, wa) = (am(&got), am(row));
        if ga != wa {
            let margin = (row[wa] - row[ga]).abs();
            assert!(margin < 1e-3 * scale, "{family}, position {p}: argmax {ga} vs reference {wa} (margin {margin:.3e})");
        }
    }
    eprintln!(
        "{family}: {} positions, worst relative logit error {worst:.2e}; dense on GPU {}, VRAM experts {:?}",
        ids.len(),
        m.on_gpu(),
        m.expert_cache_stats()
    );
    if let Some((slots, hits, misses, _)) = m.expert_cache_stats() {
        // When the card holds experts, the routed MoE must actually have run there.
        assert!(slots > 0 && hits + misses > 0, "{family}: VRAM expert cache never used");
    }
}

#[test]
fn depth_mixed_decode_matches_reference() {
    check("tiny-inkling2");
}

#[test]
fn looped_depth_mixed_decode_matches_reference() {
    check("tiny-inkling2-loop");
}

#[test]
fn config_recognises_the_family_by_its_fields() {
    let j = weaver_model::json::Json::parse(r#"{"text_config":{"hidden_size":8}}"#).unwrap();
    assert!(InkConfig::from_json(&j).unwrap().is_none(), "a config without depth blocks is another family");
}
