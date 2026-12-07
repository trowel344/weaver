//! GGUF round trips against the HF checkpoints they were converted from.
//!
//! Fixtures are made by llama.cpp's own converter from the tiny real checkpoints
//! under `target/hf`:
//!
//! ```text
//! python3 ~/llama.cpp/convert_hf_to_gguf.py target/hf/Qwen2.5-0.5B --outtype f32 \
//!     --outfile target/gguf_fixtures/qwen25-f32.gguf
//! ```
//!
//! `WEAVER_HF_DIR` and `WEAVER_GGUF_DIR` override where they are looked for. A
//! test whose fixture is missing says so and passes, so a clean checkout stays
//! green; the build that matters runs with the fixtures present.

use std::collections::HashSet;
use std::path::PathBuf;

use crate::cfg::ArchConfig;
use crate::expert::NoExperts;
use crate::gen::{generate, GenConfig};
use crate::gguf_import::import;
use crate::model::Model;
use crate::tokenizer::Tokenizer;
use crate::weights::Shards;

mod ornith;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target")
}

/// `WEAVER_HF_DIR` (or `target/hf`), then `target/hf_extra`, which holds the
/// fixtures `bench/make_gguf_fixtures.sh` generates (a tiny random Qwen3.5-MoE).
fn hf_dir(name: &str) -> PathBuf {
    let first = std::env::var_os("WEAVER_HF_DIR").map_or_else(|| root().join("hf"), PathBuf::from);
    [first, root().join("hf_extra")]
        .into_iter()
        .map(|r| r.join(name))
        .find(|p| p.join("config.json").is_file())
        .unwrap_or_else(|| root().join("hf").join(name))
}

fn gguf_file(name: &str) -> PathBuf {
    std::env::var_os("WEAVER_GGUF_DIR")
        .map_or_else(|| root().join("gguf_fixtures"), PathBuf::from)
        .join(format!("{name}.gguf"))
}

/// Import `gguf` into a fresh directory under the target dir.
fn imported(gguf: &str) -> Option<PathBuf> {
    let f = gguf_file(gguf);
    if !f.is_file() {
        eprintln!("skipped: no fixture {}", f.display());
        return None;
    }
    // One directory per call: tests run in parallel, and two importing the same
    // fixture into one directory removed each other's files mid-load.
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = std::env::temp_dir().join(format!("weaver-gguf-test-{}-{k}-{gguf}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let rep = import(&f, &out).expect("import");
    assert!(!rep.up_to_date);
    Some(out)
}

fn have_hf(name: &str) -> bool {
    let ok = hf_dir(name).join("config.json").is_file();
    if !ok {
        eprintln!("skipped: no HF fixture {name}");
    }
    ok
}

/// What the engine would read under `name` from the HF checkpoint, in the
/// spellings the GGUF side exposes: a router is `mlp.gate`, and a fused
/// `gate_up_proj` / `down_proj` stack is sliced per expert.
fn hf_view(hf: &Shards, name: &str) -> Option<Vec<f32>> {
    // A multimodal checkpoint nests the text stack under `model.language_model.`.
    let renamed;
    let name = match name.strip_prefix("model.") {
        Some(rest) if hf.prefix() != "model." => {
            renamed = format!("{}{rest}", hf.prefix());
            renamed.as_str()
        }
        _ => name,
    };
    if hf.has(name) {
        return hf.get(name).ok();
    }
    if name.ends_with("mlp.gate.weight") {
        return hf.get(&name.replace("mlp.gate.weight", "mlp.router.weight")).ok();
    }
    let (layer, rest) = name.split_once(".mlp.experts.")?;
    let (e, proj) = rest.split_once('.')?;
    let e: usize = e.parse().ok()?;
    let down = hf.get(&format!("{layer}.mlp.experts.down_proj")).ok()?;
    let gu = hf.get(&format!("{layer}.mlp.experts.gate_up_proj")).ok()?;
    let n_exp = hf.shape(&format!("{layer}.mlp.experts.down_proj"))?[0];
    let (per_d, per_gu) = (down.len() / n_exp, gu.len() / n_exp);
    let half = per_gu / 2;
    Some(match proj {
        "gate_proj.weight" => gu[e * per_gu..e * per_gu + half].to_vec(),
        "up_proj.weight" => gu[e * per_gu + half..(e + 1) * per_gu].to_vec(),
        "down_proj.weight" => down[e * per_d..(e + 1) * per_d].to_vec(),
        _ => return None,
    })
}

/// Every tensor the GGUF serves equals the HF one (exactly for `tol == 0`, else
/// to `tol` of the tensor's largest value), no GGUF tensor goes unread, and no
/// HF tensor the engine reads is missing from the GGUF.
fn round_trip(hf_name: &str, gguf: &str, tol: f32) {
    if !have_hf(hf_name) {
        return;
    }
    let Some(dir) = imported(gguf) else { return };
    let hf = Shards::open_dir(hf_dir(hf_name)).unwrap();
    let gg = Shards::open_dir(&dir).unwrap();
    let store = gg.gguf().expect("gguf backend");
    assert!(store.unmapped().is_empty(), "{gguf}: unmapped GGUF tensors {:?}", store.unmapped());

    let mut checked = 0;
    for name in gg.all_names() {
        let want = hf_view(&hf, &name).unwrap_or_else(|| panic!("{gguf}: {name} has no HF counterpart"));
        let got = gg.get(&name).unwrap();
        assert_eq!(got.len(), want.len(), "{name}: length");
        if let Some(shape) = gg.shape(&name) {
            assert_eq!(shape.iter().product::<usize>(), got.len(), "{name}: shape {shape:?}");
        }
        let scale = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err <= tol * scale, "{gguf}: {name}: max error {err} vs scale {scale}");
        checked += 1;
    }
    // The other direction: every HF tensor the engine uses is served.
    let served: HashSet<String> = gg.all_names().into_iter().collect();
    for name in hf.all_names() {
        // The vision tower is not part of the text model the GGUF carries.
        let name = name.replacen(hf.prefix(), "model.", 1);
        if name.starts_with("model.visual.") {
            continue;
        }
        let covered = served.contains(&name)
            || name.replace("mlp.router.weight", "mlp.gate.weight") != name && served.contains(&name.replace("mlp.router.weight", "mlp.gate.weight"))
            || (name.contains(".mlp.experts.") && name.split_once(".mlp.experts.").is_some_and(|(l, _)| served.contains(&format!("{l}.mlp.experts.0.gate_proj.weight"))));
        assert!(covered, "{gguf}: HF tensor {name} is not served");
    }
    eprintln!("{gguf}: {checked} tensors match {hf_name}");
}

#[test]
fn qwen2_f32_tensors_round_trip_exactly() {
    round_trip("Qwen2.5-0.5B", "qwen25-f32", 0.0);
}

#[test]
fn qwen2_q8_tensors_round_trip_closely() {
    round_trip("Qwen2.5-0.5B", "qwen25-q8", 0.01);
}

#[test]
fn llama_gqa_tensors_round_trip_through_the_unpermute() {
    // 9 heads, 3 KV heads: the permute differs for q and k, so a wrong head
    // count would show here.
    round_trip("SmolLM2-135M", "smollm2-f32", 0.0);
}

#[test]
fn qwen3_moe_experts_round_trip() {
    round_trip("Qwen3MoeForCausalLM", "q3moe-f32", 0.0);
}

#[test]
fn qwen2_moe_shared_expert_round_trips() {
    round_trip("Qwen2MoEForCausalLM", "q2moe-f32", 0.0);
}

/// The synthesized config parses to the same `ArchConfig` as the HF one.
fn config_matches(hf_name: &str, gguf: &str) {
    if !have_hf(hf_name) {
        return;
    }
    let Some(dir) = imported(gguf) else { return };
    let mut want = ArchConfig::from_dir(hf_dir(hf_name)).unwrap();
    let mut got = ArchConfig::from_dir(&dir).unwrap();
    // `layer_types: [full_attention, ...]` and no key both mean no linear layer.
    for c in [&mut want, &mut got] {
        if !c.has_linear_attention() {
            c.linear_layers.clear();
        }
    }
    got.validate().unwrap();
    assert_eq!(got, want, "{gguf}");
}

#[test]
fn synthesized_configs_equal_the_hf_ones() {
    config_matches("Qwen2.5-0.5B", "qwen25-f32");
    config_matches("SmolLM2-135M", "smollm2-f32");
    config_matches("Qwen3MoeForCausalLM", "q3moe-f32");
    config_matches("Qwen2MoEForCausalLM", "q2moe-f32");
}

fn corpus() -> Vec<String> {
    let mut v: Vec<String> = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "  leading and trailing  ",
        "tabs\tand\nnewlines\r\n\r\nand   runs of spaces",
        "don't won't I'm they've we'll she'd IT'S",
        "1234567890 3.14159 1,000,000 0x1F 2024-12-02",
        "fn main() { println!(\"{}\", 1 + 2); }",
        "def f(x):\n    return [i**2 for i in range(x)]  # squares\n",
        "#include <stdio.h>\nint main(void){return 0;}",
        "{\"key\": [1, 2, {\"nested\": null}], \"s\": \"a\\nb\"}",
        "https://example.com/path?q=a+b&r=%20#frag",
        "naïve café Zürich Ångström über straße",
        "日本語のテキスト、中文文本，한국어 텍스트",
        "Привет, мир! Καλημέρα κόσμε. مرحبا بالعالم שלום עולם",
        "emoji: 😀 🚀 👨‍👩‍👧‍👦 ❤️ 🇯🇵 ✅",
        "combining: e\u{301} a\u{308} n\u{303}",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        "<|endoftext|>",
        "text<|endoftext|>more<|im_end|>",
        "<think>\nreasoning\n</think>\nanswer",
        "<tool_call>{\"name\": \"f\"}</tool_call>",
        "",
        " ",
        "\n",
        "a",
        "   ",
        "!!!???...",
        "$100 + €50 = £75 ≈ ¥9000",
        "x = y*z - (a/b) % c ^ d | e & f",
        "CamelCaseWord snake_case_word kebab-case-word SCREAMING_CASE",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    // A few hundred more, generated deterministically from a word list and
    // punctuation so the pre-tokenizer sees many boundaries.
    let words = [
        "the", "model", "Weaver", "GGUF", "tensor", "42", "7", "über", "日本", "😀", "'s", "n't", "\n", "  ", "\t", "(", ")", ".", ",", "/",
        "<|im_end|>", "<|endoftext|>", "x1", "A", "ZZ", "é", "—", "\u{301}",
    ];
    let mut s = 0x2545F4914F6CDD1Du64;
    for _ in 0..300 {
        let mut line = String::new();
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let n = 3 + (s % 12) as usize;
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            line.push_str(words[(s % words.len() as u64) as usize]);
            if s % 3 != 0 {
                line.push(' ');
            }
        }
        v.push(line);
    }
    v
}

fn tokenizer_matches(hf_name: &str, gguf: &str) {
    if !have_hf(hf_name) {
        return;
    }
    let Some(dir) = imported(gguf) else { return };
    let want = Tokenizer::open(hf_dir(hf_name)).unwrap();
    let got = Tokenizer::open(&dir).unwrap();
    let mut n = 0;
    for s in corpus() {
        assert_eq!(got.encode(&s), want.encode(&s), "{gguf}: {s:?}");
        let ids = want.encode(&s);
        assert_eq!(got.decode(&ids), want.decode(&ids), "{gguf}: decode of {s:?}");
        n += 1;
    }
    assert_eq!(got.vocab_len(), want.vocab_len(), "{gguf}: vocabulary size");
    assert_eq!(got.supports_thinking(), want.supports_thinking());
    let (mut a, mut b) = (got.eos.clone(), want.eos.clone());
    a.sort();
    b.sort();
    assert_eq!(a, b, "{gguf}: stop tokens");
    eprintln!("{gguf}: {n} strings tokenize identically to {hf_name}");
}

#[test]
fn tokenizers_encode_identically_to_the_hf_ones() {
    tokenizer_matches("Qwen2.5-0.5B", "qwen25-f32");
    tokenizer_matches("SmolLM2-135M", "smollm2-f32");
}

/// Greedy decode from the HF directory and from the GGUF agree token for token.
fn greedy_matches(hf_name: &str, gguf: &str, max_new: usize) {
    if !have_hf(hf_name) {
        return;
    }
    let Some(dir) = imported(gguf) else { return };
    let prompt: Vec<u32> = vec![785, 6722, 315, 9625, 374];
    let cfg = GenConfig { max_new, temperature: 0.0, ..Default::default() };
    let run = |d: &std::path::Path| {
        let l = Model::load(d).unwrap();
        // (The vision tower of a multimodal HF checkpoint is never a text-model input.)
        let unused: Vec<_> = l.unused.iter().filter(|n| !n.starts_with("model.visual.")).collect();
        assert!(unused.is_empty(), "{d:?}: unconsumed tensors {unused:?}");
        let mut m = l.model;
        match l.experts {
            Some(mut e) => generate(&mut m, &mut e, &prompt, &cfg).tokens,
            None => generate(&mut m, &mut NoExperts, &prompt, &cfg).tokens,
        }
    };
    let want = run(&hf_dir(hf_name));
    let got = run(&dir);
    assert_eq!(got, want, "{gguf}: greedy tokens");
    eprintln!("{gguf}: {max_new} greedy tokens equal: {got:?}");
}

#[test]
fn greedy_decode_matches_for_qwen2_f32() {
    greedy_matches("Qwen2.5-0.5B", "qwen25-f32", 12);
}

#[test]
fn greedy_decode_matches_for_qwen2_q8() {
    greedy_matches("Qwen2.5-0.5B", "qwen25-q8", 12);
}

#[test]
fn greedy_decode_matches_for_llama_gqa() {
    greedy_matches("SmolLM2-135M", "smollm2-f32", 12);
}

#[test]
fn greedy_decode_matches_for_moe_with_shared_expert() {
    greedy_matches("Qwen3MoeForCausalLM", "q3moe-f32", 8);
    greedy_matches("Qwen2MoEForCausalLM", "q2moe-f32", 8);
}

#[test]
fn qwen35_hybrid_moe_round_trips_through_every_inverse_transform() {
    // Gated DeltaNet with 2 key heads and 4 value heads (V-head regroup), a
    // zero-centered norm (+1), `A_log` stored as `-exp`, a shared expert and its
    // gate, and an output-gated full-attention layer.
    // `w + 1 - 1` and `ln(-(-exp(a)))` are exact only to a few f32 ulps.
    round_trip("tiny-qwen35moe", "tiny-qwen35moe-f32", 1e-6);
}

#[test]
fn qwen35_config_equals_the_hf_one() {
    config_matches("tiny-qwen35moe", "tiny-qwen35moe-f32");
}

#[test]
fn greedy_decode_matches_for_qwen35_hybrid() {
    greedy_matches("tiny-qwen35moe", "tiny-qwen35moe-f32", 8);
}
