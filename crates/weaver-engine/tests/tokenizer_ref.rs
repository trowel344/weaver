//! Weaver's tokenizer against HuggingFace `tokenizers`, per fixture, on the
//! battery in `bench/ref_tok.py`. A file whose pre-tokenizer is the o200k shape
//! (Inkling 2) exercises the second splitter and `ignore_merges`.

use std::path::Path;

use weaver_engine::tokenizer::Tokenizer;
use weaver_model::json::Json;

fn check(family: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf").join(family);
    if !dir.join("tokenizer.json").is_file() {
        eprintln!("SKIP {family}: no fixture at {}", dir.display());
        return;
    }
    let Ok(text) = std::fs::read_to_string(dir.join("tok_ref.json")) else {
        eprintln!("SKIP {family}: no reference logits (tokenizer: run `bench/ref_tok.py`)");
        return;
    };
    let tk = Tokenizer::open(&dir).expect("tokenizer");
    let rows = Json::parse(&text).expect("json");
    // An NFC normalizer composes `A` + U+0301 into `Á` before BPE; Weaver has
    // no Unicode composition tables, so text with combining marks is out of
    // scope for such files (a known gap, recorded in GOALS.md).
    let nfc = std::fs::read_to_string(dir.join("tokenizer.json")).map_or(false, |t| t.contains("\"NFC\""));
    let mut bad = Vec::new();
    for r in rows.as_array().expect("list") {
        let t = r.get("text").and_then(|v| v.as_str()).unwrap();
        if nfc && t.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c)) {
            continue;
        }
        let want: Vec<u32> = r.get("ids").and_then(|v| v.as_array()).unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tk.encode(t);
        if got != want {
            bad.push(format!("{t:?}\n   weaver {got:?}\n   hf     {want:?}"));
        }
        assert_eq!(tk.decode(&got), t, "{family}: decode does not round-trip {t:?}");
    }
    assert!(bad.is_empty(), "{family}: {} encodings differ:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn o200k_tokenizer_matches_hf() {
    check("tiny-inkling2");
}

#[test]
fn qwen_tokenizer_matches_hf() {
    check("Qwen2.5-0.5B");
}
