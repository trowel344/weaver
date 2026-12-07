//! Inkling 2 (depth-mixed family) against the independent f32 reference in
//! `bench/ref_inkling2.py`.
//!
//! Fixtures: `target/hf/tiny-inkling2` (tiny-random/inkling-2: every layer
//! kind, NVFP4 and MXFP8 experts) and `target/hf/tiny-inkling2-loop` (the same
//! weights with a 3-pass loop, seeded controllers, and short windows so 46
//! tokens wrap the window ring and pass the relative-bias extent; built by
//! `bench/make_inkling_loop_fixture.py`). The reference runs the whole
//! sequence at once. The engine runs it three ways — one token at a time,
//! batched prefill in uneven chunks (rows of a chunk together, crossing chunk
//! boundaries), and on the card — and every position must agree.

use std::path::{Path, PathBuf};

use weaver_engine::expert::native::NativeExperts;
use weaver_engine::loopedtrans::LoopConfig;
use weaver_engine::model::{ForwardOpts, Model};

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

fn fixture(family: &str) -> Option<(PathBuf, usize, usize, Vec<f32>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf").join(family);
    if !dir.join("config.json").is_file() {
        eprintln!("SKIP {family}: no fixture at {}", dir.display());
        return None;
    }
    let Some((t, v, want)) = read_ref(&dir.join("ref_inkling.f32")) else {
        eprintln!("SKIP {family}: no reference logits (run `bench/ref_inkling2.py --ids $(cat tests/inkling_ids.txt)`)");
        return None;
    };
    Some((dir, t, v, want))
}

/// Compare every position; `tol` is relative to the row's largest logit.
/// Returns the worst relative error and the number of argmax disagreements
/// that are not near-ties.
fn compare(family: &str, how: &str, m: &Model, got: &[Vec<f32>], want: &[f32], v: usize, tol: f32) -> f32 {
    let u = m.depth.as_ref().expect("depth model").unpadded_vocab;
    let mut worst = 0.0f32;
    for (p, g) in got.iter().enumerate() {
        let row = &want[p * v..(p + 1) * v];
        let scale = row[..u].iter().fold(0.0f32, |a, x| a.max(x.abs())).max(1e-3);
        let diff = g[..u].iter().zip(&row[..u]).fold(0.0f32, |a, (x, w)| a.max((x - w).abs()));
        worst = worst.max(diff / scale);
        assert!(g[u..].iter().all(|x| *x == f32::NEG_INFINITY), "{family} {how}: padded vocabulary not masked");
        assert!(diff <= tol * scale, "{family} {how}, position {p}: engine vs reference differ by {diff:.3e} (scale {scale:.3e})");
        let am = |r: &[f32]| r[..u].iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0;
        let (ga, wa) = (am(g), am(row));
        if ga != wa {
            let margin = (row[wa] - row[ga]).abs();
            assert!(margin <= 2.0 * tol * scale, "{family} {how}, position {p}: argmax {ga} vs reference {wa} (margin {margin:.3e})");
        }
    }
    eprintln!("{family} {how}: {} positions, worst relative logit error {worst:.2e}", got.len());
    worst
}

fn load(dir: &Path, gpu: bool) -> (Model, NativeExperts) {
    weaver_engine::depth::load(dir, gpu, 256).expect("load")
}

fn decode(m: &mut Model, ex: &mut NativeExperts, ids: &[u32]) -> Vec<Vec<f32>> {
    m.reset();
    ids.iter().map(|&id| m.forward(&[id], ex)).collect()
}

fn rows(m: &mut Model, ex: &mut NativeExperts, ids: &[u32]) -> Vec<Vec<f32>> {
    m.forward_opts(ids, ex, ForwardOpts { all_logits: true, ..Default::default() }).rows
}

fn prefill(m: &mut Model, ex: &mut NativeExperts, ids: &[u32], chunk: usize) -> Vec<Vec<f32>> {
    m.reset();
    ids.chunks(chunk).flat_map(|c| rows(m, ex, c)).collect()
}

fn check(family: &str) {
    let Some((dir, t, v, want)) = fixture(family) else { return };
    let ids = ids();
    assert_eq!(t, ids.len(), "{family}: reference covers a different sequence");
    // The host path is f32 throughout: tight.
    let (mut host, mut ex) = load(&dir, false);
    let got = decode(&mut host, &mut ex, &ids);
    compare(family, "host decode", &host, &got, &want, v, 2e-3);
    let got = prefill(&mut host, &mut ex, &ids, 13);
    compare(family, "host prefill, chunks of 13", &host, &got, &want, v, 2e-3);
    // Decode after a prefill: the prefill's state must be the decode's state.
    host.reset();
    let mut got: Vec<Vec<f32>> = ids[..30].chunks(7).flat_map(|c| rows(&mut host, &mut ex, c)).collect();
    for &id in &ids[30..] {
        got.push(host.forward(&[id], &mut ex));
    }
    compare(family, "host prefill 30 then decode", &host, &got, &want, v, 2e-3);
    drop((host, ex));
    // The card stores K and V at f16 and runs batched projections as the
    // tensor-core GEMM (fp16 activations). Each kernel is checked for exactness
    // directly against the host on synthetic data (`loopedtrans::tests`); here
    // the whole model on the card is checked against the f32 reference with a
    // bound for that storage (on this random-weight fixture f16 KV alone moves
    // the scores ~2%, and summation-order differences amplify to ~1%).
    if std::env::var_os("WEAVER_LOOP_EXPERT_MIB").is_none() {
        std::env::set_var("WEAVER_LOOP_EXPERT_MIB", "96");
    }
    // Exactness checks: the bf16 dense half, not the default 4-bit one.
    std::env::set_var("WEAVER_LOOP_DENSE_Q4", "0");
    let (mut gpu, mut ex) = load(&dir, true);
    if ex.slots() == 0 {
        eprintln!("{family}: no GPU; card checks skipped");
        return;
    }
    let got = decode(&mut gpu, &mut ex, &ids);
    compare(family, "gpu decode", &gpu, &got, &want, v, 5e-2);
    let got = prefill(&mut gpu, &mut ex, &ids, 13);
    compare(family, "gpu prefill, chunks of 13", &gpu, &got, &want, v, 5e-2);
    let got = prefill(&mut gpu, &mut ex, &ids, 64);
    compare(family, "gpu prefill, one chunk", &gpu, &got, &want, v, 5e-2);
    let (hits, misses) = ex.hits();
    assert!(hits + misses > 0, "{family}: VRAM expert cache never used");
    eprintln!("{family}: VRAM experts {} slots, {hits} hits, {misses} misses", ex.slots());
}

#[test]
fn depth_mixed_matches_reference() {
    check("tiny-inkling2");
}

#[test]
fn looped_depth_mixed_matches_reference() {
    check("tiny-inkling2-loop");
}

#[test]
fn config_recognises_the_family_by_its_fields() {
    let j = weaver_model::json::Json::parse(r#"{"text_config":{"hidden_size":8}}"#).unwrap();
    assert!(LoopConfig::from_json(&j).unwrap().is_none(), "a config without depth blocks is another family");
}
