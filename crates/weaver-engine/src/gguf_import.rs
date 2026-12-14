//! Turn a GGUF file into a Weaver checkpoint directory, without copying weights.
//!
//! [`import`] writes the small files a checkpoint directory is read from, all
//! synthesized from the GGUF's metadata:
//!
//! * `config.json` in HuggingFace's spelling, so [`crate::cfg::ArchConfig`]
//!   parses it unchanged;
//! * `tokenizer.json` (byte-level BPE) from `tokenizer.ggml.*`, in exactly the
//!   shape [`crate::tokenizer`] reads: vocabulary, merges, added tokens, and a
//!   pre-tokenizer `Split` regex that selects its split rule;
//! * `tokenizer_config.json` with the chat template and special tokens;
//! * `generation_config.json`;
//! * `model.gguf`, a symlink to the source file.
//!
//! The weights stay in the GGUF: [`crate::weights::Shards`] sees the `*.gguf`
//! and serves HF tensor names from it ([`crate::gguf_map`]).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use weaver_model::gguf::{Gguf, GgufValue};

/// Bumped when the files written here change, so a cached import is redone.
const STAMP_VERSION: u32 = 2;

#[derive(Debug, Default)]
pub struct ImportReport {
    pub arch: String,
    pub out_dir: PathBuf,
    /// Files written (empty when the directory was already up to date).
    pub written: Vec<String>,
    /// Nothing was done: the directory was imported from this file before.
    pub up_to_date: bool,
    /// Things that will not behave like the original checkpoint.
    pub warnings: Vec<String>,
}

/// Qwen2 / GPT-2 family split: contractions, letter runs, one digit at a time.
const RE_QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// GPT-4o (`o200k`) split.
const RE_O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn import(gguf: &Path, out_dir: &Path) -> Result<ImportReport, String> {
    let src = fs::canonicalize(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
    let md = fs::metadata(&src).map_err(|e| format!("{}: {e}", src.display()))?;
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let g = Gguf::open(&src).map_err(|e| format!("{}: {e}", src.display()))?;
    let arch = g
        .meta("general.architecture")
        .and_then(|v| v.as_str())
        .ok_or("gguf: no general.architecture")?
        .to_string();

    // A split GGUF is one model. Part 1 carries the metadata and most tensors;
    // Qwen4's part 2 is the 20.5B n-gram table. Importing a lone shard writes a
    // checkpoint that can never load, so refuse it and name the missing file.
    let (split_no, split_count) = crate::qwen4::split_counts(&src).unwrap_or((0, 1));
    if split_count > 1 && split_no > 0 {
        return Err(format!(
            "{} is split part {} of {}; import part 1 instead",
            src.display(),
            split_no + 1,
            split_count
        ));
    }
    if split_count > 1 && arch != "qwen4exp" {
        return Err(format!(
            "{} is a {}-part split GGUF; only qwen4exp split files are supported",
            src.display(),
            split_count
        ));
    }
    let needs_ngram = arch == "qwen4exp" && g.tensor("per_layer_token_embd.weight").is_none();
    let companion = if needs_ngram {
        // Keep the caller's directory and filename here. `src` is canonicalized
        // above, and a cache symlink points at a hash-named blob whose directory
        // does not contain Qwen4's adjacent split n-gram GGUF.
        let dir = gguf.parent().unwrap_or_else(|| Path::new("."));
        match crate::qwen4::ngram_file(dir, gguf, &g)? {
            Some(p) => Some(fs::canonicalize(&p).unwrap_or(p)),
            None => return Err(crate::qwen4::ngram_missing(dir, &src, &g)),
        }
    } else {
        None
    };
    let comp_md = companion.as_ref().and_then(|p| fs::metadata(p).ok());
    let comp_mtime = comp_md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let stamp = format!(
        "v{STAMP_VERSION}\n{}\n{}\n{mtime}\n{}\n{}\n{comp_mtime}\n",
        src.display(),
        md.len(),
        companion.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        comp_md.as_ref().map(|m| m.len()).unwrap_or(0),
    );
    let stamp_path = out_dir.join(".gguf-import");
    let mut rep = ImportReport { out_dir: out_dir.to_path_buf(), ..Default::default() };
    let comp_link = companion.as_ref().map(|_| {
        out_dir.join(format!("model-00002-of-{:05}.gguf", split_count.max(2)))
    });

    if fs::read_to_string(&stamp_path).ok().as_deref() == Some(stamp.as_str())
        && out_dir.join("config.json").is_file()
        && out_dir.join("model.gguf").is_file()
        && comp_link.as_ref().is_none_or(|p| p.is_file())
    {
        rep.up_to_date = true;
        return Ok(rep);
    }
    rep.arch = arch.clone();
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let w = |name: &str, text: &str, rep: &mut ImportReport| -> Result<(), String> {
        fs::write(out_dir.join(name), text).map_err(|e| format!("{name}: {e}"))?;
        rep.written.push(name.to_string());
        Ok(())
    };

    w("config.json", &config_json(&g, &arch)?, &mut rep)?;
    match tokenizer_json(&g, &mut rep.warnings) {
        Ok(Some(t)) => {
            w("tokenizer.json", &t, &mut rep)?;
            w("tokenizer_config.json", &tokenizer_config_json(&g), &mut rep)?;
        }
        Ok(None) => {}
        Err(e) => rep.warnings.push(format!("no tokenizer written: {e}")),
    }
    w("generation_config.json", &generation_config_json(&g), &mut rep)?;

    link_gguf(&out_dir.join("model.gguf"), &src, &mut rep)?;
    if let (Some(companion), Some(link)) = (&companion, &comp_link) {
        link_gguf(link, companion, &mut rep)?;
    }
    fs::write(&stamp_path, stamp).map_err(|e| format!(".gguf-import: {e}"))?;
    Ok(rep)
}

fn link_gguf(link: &Path, src: &Path, rep: &mut ImportReport) -> Result<(), String> {
    if fs::read_link(link).ok().as_deref() == Some(src) {
        return Ok(());
    }
    let _ = fs::remove_file(link);
    std::os::unix::fs::symlink(src, link).map_err(|e| format!("{}: {e}", link.display()))?;
    rep.written.push(
        link.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model.gguf".into()),
    );
    Ok(())
}

/// One safe directory name for a model (`llama3.2:3b` -> `llama3.2-3b`,
/// `hf.co/org/repo:Q4_K_M` -> `hf.co-org-repo-Q4_K_M`). The model keeps its
/// real name in the list; only the directory is flattened.
pub fn dir_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    let out = out.trim_matches('-');
    if out.is_empty() || out == "." || out == ".." {
        "ollama-model".into()
    } else {
        out.to_string()
    }
}

// ---- JSON helpers -----------------------------------------------------------

fn jstr(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn js(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    jstr(&mut o, s);
    o
}

/// `f32` printed so it parses back to the same `f32`.
fn jf(x: f64) -> String {
    let v = x as f32;
    if v.is_finite() { format!("{v}") } else { "0".into() }
}

/// An ordered JSON object under construction.
#[derive(Default)]
struct Obj(Vec<(String, String)>);

impl Obj {
    fn raw(&mut self, k: &str, v: impl Into<String>) -> &mut Self {
        self.0.push((k.to_string(), v.into()));
        self
    }
    fn s(&mut self, k: &str, v: &str) -> &mut Self {
        self.raw(k, js(v))
    }
    fn n(&mut self, k: &str, v: usize) -> &mut Self {
        self.raw(k, v.to_string())
    }
    fn b(&mut self, k: &str, v: bool) -> &mut Self {
        self.raw(k, if v { "true" } else { "false" })
    }
    fn f(&mut self, k: &str, v: f64) -> &mut Self {
        self.raw(k, jf(v))
    }
    fn render(&self) -> String {
        let mut o = String::from("{\n");
        for (i, (k, v)) in self.0.iter().enumerate() {
            let _ = write!(o, "  {}: {}{}\n", js(k), v.replace('\n', "\n  "), if i + 1 < self.0.len() { "," } else { "" });
        }
        o.push('}');
        o
    }
}

fn mu(g: &Gguf, key: &str) -> Option<usize> {
    g.meta(key).and_then(|v| v.as_u64()).map(|v| v as usize)
}
fn mf(g: &Gguf, key: &str) -> Option<f64> {
    g.meta(key).and_then(|v| v.as_f64())
}
fn ms<'a>(g: &'a Gguf, key: &str) -> Option<&'a str> {
    g.meta(key).and_then(|v| v.as_str())
}

// ---- config.json ------------------------------------------------------------

fn config_json(g: &Gguf, arch: &str) -> Result<String, String> {
    let k = |s: &str| format!("{arch}.{s}");
    let need = |s: &str| mu(g, &k(s)).ok_or_else(|| format!("gguf: missing {}", k(s)));
    let hidden = need("embedding_length")?;
    let n_block = need("block_count")?;
    let nextn = mu(g, &k("nextn_predict_layers")).unwrap_or(0);
    let n_layers = n_block - nextn;
    let n_heads = need("attention.head_count")?;
    let n_kv = mu(g, &k("attention.head_count_kv")).unwrap_or(n_heads);
    let key_len = mu(g, &k("attention.key_length"));
    let vocab = g
        .tensor("token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .map(|d| d as usize)
        .or_else(|| g.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()))
        .ok_or("gguf: cannot tell the vocabulary size")?;
    let tied = g.tensor("output.weight").is_none();
    let n_experts = mu(g, &k("expert_count")).unwrap_or(0);
    let hybrid = g.tensor("blk.0.ssm_a").is_some() || (0..n_layers).any(|i| g.tensor(&format!("blk.{i}.ssm_a")).is_some());

    let (model_type, arch_name, nested) = match arch {
        "llama" => ("llama", "LlamaForCausalLM", false),
        "qwen2" => ("qwen2", "Qwen2ForCausalLM", false),
        "qwen3" => ("qwen3", "Qwen3ForCausalLM", false),
        "qwen2moe" => ("qwen2_moe", "Qwen2MoeForCausalLM", false),
        "qwen3moe" => ("qwen3_moe", "Qwen3MoeForCausalLM", false),
        "qwen35" => ("qwen3_5", "Qwen3_5ForConditionalGeneration", true),
        "qwen35moe" => ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration", true),
        "qwen4exp" => ("qwen4_exp", "Qwen4ExpForConditionalGeneration", false),
        a => {
            return Err(format!(
                "this GGUF holds a `{a}` model, which weaver cannot run yet. It runs the Llama, Qwen 2, \
                 Qwen 3, Qwen 3.5 and Qwen 4 families, dense and mixture-of-experts."
            ))
        }
    };

    let mut t = Obj::default();
    let text_type = if nested { format!("{model_type}_text") } else { model_type.to_string() };
    t.s("model_type", &text_type);
    t.n("hidden_size", hidden);
    t.n("num_hidden_layers", n_layers);
    t.n("num_attention_heads", n_heads);
    t.n("num_key_value_heads", n_kv);
    let head_dim = key_len.unwrap_or(hidden / n_heads);
    if let Some(d) = key_len {
        t.n("head_dim", d);
    }
    if let Some(ff) = mu(g, &k("feed_forward_length")) {
        t.n("intermediate_size", ff);
    }
    t.n("vocab_size", vocab);
    t.f("rms_norm_eps", mf(g, &k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6));
    if let Some(c) = mu(g, &k("context_length")) {
        t.n("max_position_embeddings", c);
    }
    t.b("tie_word_embeddings", tied);

    // Rope. The partial factor is the rotated width over the head width.
    let theta = mf(g, &k("rope.freq_base")).unwrap_or(10_000.0);
    let rot = mu(g, &k("rope.dimension_count"));
    let partial = rot.map(|r| r as f64 / head_dim as f64).filter(|p| *p < 1.0);
    let mut scaling = None;
    if ms(g, &k("rope.scaling.type")) == Some("yarn") {
        if let Some(factor) = mf(g, &k("rope.scaling.factor")) {
            let mut o = Obj::default();
            o.s("type", "yarn").f("factor", factor);
            if let Some(n) = mu(g, &k("rope.scaling.original_context_length")) {
                o.n("original_max_position_embeddings", n);
            }
            if let Some(v) = mf(g, &k("rope.scaling.yarn_beta_fast")) {
                o.f("beta_fast", v);
            }
            if let Some(v) = mf(g, &k("rope.scaling.yarn_beta_slow")) {
                o.f("beta_slow", v);
            }
            scaling = Some(o.render());
        }
    }
    if nested {
        let mut r = Obj::default();
        r.f("rope_theta", theta).s("rope_type", "default");
        if let Some(p) = partial {
            r.f("partial_rotary_factor", p);
        }
        t.raw("rope_parameters", r.render());
        if let Some(p) = partial {
            t.f("partial_rotary_factor", p);
        }
    } else {
        t.f("rope_theta", theta);
        if let Some(p) = partial {
            t.f("partial_rotary_factor", p);
        }
    }
    if let Some(s) = scaling {
        t.raw("rope_scaling", s);
    }

    if arch == "qwen4exp" {
        for (k, v) in crate::qwen4::hf_config_extras(g)? {
            t.raw(k, v);
        }
    }

    // The full-attention `q_proj` doubles in width when it carries an output gate.
    let q_out = (0..n_block).find_map(|i| g.tensor(&format!("blk.{i}.attn_q.weight"))).and_then(|t| t.dims.get(1).copied());
    if q_out.is_some_and(|q| q as usize == 2 * n_heads * head_dim) {
        t.b("attn_output_gate", true);
    }

    if n_experts > 0 {
        t.n("num_experts", n_experts);
        t.n("num_experts_per_tok", need("expert_used_count")?);
        if let Some(m) = mu(g, &k("expert_feed_forward_length")) {
            t.n("moe_intermediate_size", m);
        }
        if let Some(m) = mu(g, &k("expert_shared_feed_forward_length")).filter(|m| *m > 0) {
            t.n("shared_expert_intermediate_size", m);
        }
        // llama.cpp hardcodes this per architecture; HF carries it in the config.
        let norm = match arch {
            "qwen2moe" => false,
            _ => true,
        };
        t.b("norm_topk_prob", g.meta(&k("expert_weights_norm")).map_or(norm, |v| v.as_u64() == Some(1) || matches!(v, GgufValue::Bool(true))));
        t.n("decoder_sparse_step", 1);
        let dense: Vec<String> = (0..n_layers)
            .filter(|i| g.tensor(&format!("blk.{i}.ffn_gate_inp.weight")).is_none())
            .map(|i| i.to_string())
            .collect();
        t.raw("mlp_only_layers", format!("[{}]", dense.join(", ")));
    }

    if hybrid {
        let lt: Vec<String> = (0..n_layers)
            .map(|i| if g.tensor(&format!("blk.{i}.ssm_a")).is_some() { "\"linear_attention\"" } else { "\"full_attention\"" }.to_string())
            .collect();
        t.raw("layer_types", format!("[\n    {}\n  ]", lt.join(",\n    ")));
        if let Some(i) = mu(g, &k("full_attention_interval")) {
            t.n("full_attention_interval", i);
        }
        let nv = need("ssm.time_step_rank")?;
        t.n("linear_conv_kernel_dim", need("ssm.conv_kernel")?);
        t.n("linear_key_head_dim", need("ssm.state_size")?);
        t.n("linear_num_key_heads", need("ssm.group_count")?);
        t.n("linear_num_value_heads", nv);
        t.n("linear_value_head_dim", need("ssm.inner_size")? / nv);
    }
    if nextn > 0 {
        t.n("mtp_num_hidden_layers", nextn);
    }
    let tok_id = |key: &str| mu(g, key);
    if let Some(b) = tok_id("tokenizer.ggml.bos_token_id") {
        t.n("bos_token_id", b);
    }
    if let Some(e) = tok_id("tokenizer.ggml.eos_token_id") {
        t.n("eos_token_id", e);
    }

    let mut top = Obj::default();
    top.raw("architectures", format!("[{}]", js(arch_name)));
    top.s("model_type", model_type);
    if nested {
        top.n("hidden_size", hidden);
        top.b("tie_word_embeddings", tied);
        top.raw("text_config", t.render());
    } else {
        // Flat: the text parameters are the top level.
        top.0.extend(t.0.into_iter().filter(|(k, _)| k != "model_type"));
    }
    Ok(top.render() + "\n")
}

// ---- tokenizer --------------------------------------------------------------

fn tokenizer_json(g: &Gguf, warnings: &mut Vec<String>) -> Result<Option<String>, String> {
    let model = ms(g, "tokenizer.ggml.model");
    let Some(model) = model else { return Ok(None) };
    if model != "gpt2" {
        warnings.push(format!(
            "tokenizer model `{model}` is not byte-level BPE, which is all the engine's tokenizer reads: no tokenizer.json written; pass --ids"
        ));
        return Ok(None);
    }
    let tokens = g.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array()).ok_or("no tokenizer.ggml.tokens")?;
    let types = g.meta("tokenizer.ggml.token_type").and_then(|v| v.as_array());
    let merges = g.meta("tokenizer.ggml.merges").and_then(|v| v.as_array()).unwrap_or(&[]);
    let pre = ms(g, "tokenizer.ggml.pre").unwrap_or("default");
    let regex = match pre {
        "gpt-4o" => RE_O200K,
        "default" | "gpt-2" | "qwen2" | "qwen35" | "qwen4" | "smollm" | "olmo" | "starcoder" | "refact" | "falcon" | "mpt" | "bloom" => RE_QWEN,
        other => {
            warnings.push(format!(
                "pre-tokenizer `{other}` is approximated by the Qwen split: text with digits or contractions may tokenize differently from llama.cpp"
            ));
            RE_QWEN
        }
    };
    let ignore_merges = matches!(pre, "llama-bpe" | "llama3");

    let ty = |i: usize| -> i64 { types.and_then(|t| t.get(i)).and_then(|v| v.as_f64()).map_or(1, |x| x as i64) };
    let mut vocab = String::with_capacity(tokens.len() * 16);
    let mut added = String::new();
    vocab.push('{');
    let (mut nv, mut na) = (0usize, 0usize);
    for (i, t) in tokens.iter().enumerate() {
        let s = t.as_str().ok_or("non-string token")?;
        match ty(i) {
            // CONTROL and USER_DEFINED are the tokenizer's added tokens.
            3 | 4 => {
                if na > 0 {
                    added.push(',');
                }
                na += 1;
                let _ = write!(added, "\n    {{\"id\": {i}, \"content\": ");
                jstr(&mut added, s);
                let _ = write!(
                    added,
                    ", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": {}}}",
                    ty(i) == 3
                );
            }
            // UNUSED padding slots are not tokens.
            5 => {}
            _ => {
                if nv > 0 {
                    vocab.push(',');
                }
                nv += 1;
                jstr(&mut vocab, s);
                let _ = write!(vocab, ":{i}");
            }
        }
    }
    vocab.push('}');

    let mut mg = String::with_capacity(merges.len() * 12);
    mg.push('[');
    for (i, m) in merges.iter().enumerate() {
        if i > 0 {
            mg.push(',');
        }
        jstr(&mut mg, m.as_str().ok_or("non-string merge")?);
    }
    mg.push(']');

    let mut o = String::with_capacity(vocab.len() + mg.len() + added.len() + 2048);
    o.push_str("{\n  \"version\": \"1.0\",\n  \"truncation\": null,\n  \"padding\": null,\n  \"added_tokens\": [");
    o.push_str(&added);
    o.push_str("\n  ],\n  \"normalizer\": null,\n  \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\", \"pattern\": {\"Regex\": ");
    jstr(&mut o, regex);
    o.push_str("}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": false}]},\n");
    o.push_str("  \"post_processor\": null,\n  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": true, \"trim_offsets\": true, \"use_regex\": true},\n");
    let _ = write!(
        o,
        "  \"model\": {{\"type\": \"BPE\", \"dropout\": null, \"unk_token\": null, \"continuing_subword_prefix\": \"\", \"end_of_word_suffix\": \"\", \"fuse_unk\": false, \"byte_fallback\": false, \"ignore_merges\": {ignore_merges},\n    \"vocab\": "
    );
    o.push_str(&vocab);
    o.push_str(",\n    \"merges\": ");
    o.push_str(&mg);
    o.push_str("}\n}\n");
    Ok(Some(o))
}

fn token_text(g: &Gguf, id: Option<usize>) -> Option<String> {
    let t = g.meta("tokenizer.ggml.tokens")?.as_array()?;
    t.get(id?)?.as_str().map(|s| s.to_string())
}

fn tokenizer_config_json(g: &Gguf) -> String {
    let mut o = Obj::default();
    o.s("tokenizer_class", "PreTrainedTokenizerFast");
    for (key, field) in [("bos", "bos_token"), ("eos", "eos_token"), ("padding", "pad_token"), ("unknown", "unk_token")] {
        if let Some(t) = token_text(g, mu(g, &format!("tokenizer.ggml.{key}_token_id"))) {
            o.s(field, &t);
        }
    }
    for k in ["add_bos_token", "add_eos_token"] {
        if let Some(GgufValue::Bool(b)) = g.meta(&format!("tokenizer.ggml.{k}")) {
            o.b(k, *b);
        }
    }
    if let Some(t) = ms(g, "tokenizer.chat_template") {
        o.s("chat_template", t);
    }
    o.render() + "\n"
}

fn generation_config_json(g: &Gguf) -> String {
    let mut o = Obj::default();
    for (key, field) in [("bos", "bos_token_id"), ("eos", "eos_token_id"), ("padding", "pad_token_id")] {
        if let Some(i) = mu(g, &format!("tokenizer.ggml.{key}_token_id")) {
            o.n(field, i);
        }
    }
    if let Some(v) = mf(g, "general.sampling.temp") {
        o.b("do_sample", true).f("temperature", v);
    }
    if let Some(v) = mu(g, "general.sampling.top_k") {
        o.n("top_k", v);
    }
    if let Some(v) = mf(g, "general.sampling.top_p") {
        o.f("top_p", v);
    }
    o.render() + "\n"
}

/// Make a GGUF runnable and put it in `library` (the folder `weaver pull`
/// uses, which the picker scans), in one step:
///
/// - a dense model is imported in place: config and tokenizer are written and
///   the weights are read from the `.gguf` when the model loads (seconds);
/// - a mixture of experts is imported to `<dest>/.source`, then `pack_q4`
///   repacks its experts for the pager, as `weaver pull` does (minutes);
/// - `inkling2_loop` / `inkling2` (Inkling-2-Mini) goes through `loopedtrans_pack --gguf`.
///
/// Returns the directory to run.
pub fn install(gguf: &Path, library: &Path) -> Result<PathBuf, String> {
    install_with(gguf, library, false)
}

/// [`install`], with the packers' stdout sent to stderr when `quiet`: the TUI
/// owns stdout, and its stderr is a log file it shows progress from.
pub fn install_with(gguf: &Path, library: &Path, quiet: bool) -> Result<PathBuf, String> {
    let name = gguf.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    install_as(gguf, library, name, quiet)
}

/// [`install`] under a chosen model name rather than the file's stem. An
/// Ollama blob is named `sha256-<hash>` on disk, while the model is
/// `llama3.2:3b`; [`dir_name`] turns the latter into the directory to write.
pub fn install_as(gguf: &Path, library: &Path, name: &str, quiet: bool) -> Result<PathBuf, String> {
    QUIET.store(quiet, std::sync::atomic::Ordering::Relaxed);
    let g = weaver_model::gguf::Gguf::open(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
    let arch = g.meta("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let stem = dir_name(name);
    let dest = library.join(&stem);
    fs::create_dir_all(library).map_err(|e| format!("{}: {e}", library.display()))?;
    let experts = g.meta(&format!("{arch}.expert_count")).and_then(|v| v.as_u64()).unwrap_or(0);
    drop(g);

    // qwen4exp packs like any other mixture of experts: the shared engine's
    // pager reads `experts.q4` (17 GB for the 35B), and the GGUF stays where it
    // is as `.source/model.gguf`, which also holds the n-gram table the n-gram
    // block reads in place.
    if arch == "inkling2_loop" || arch == "inkling2" {
        let packer = sibling_tool("loopedtrans_pack")?;
        eprintln!("weaver: packing {stem} (Inkling, the GGUF's own expert blocks, or 3 bits if a type has no kernel; this takes a few minutes)");
        run(Command::new(&packer).arg("--gguf").arg(gguf).arg("--out").arg(&dest).arg("--native"))?;
        return Ok(dest);
    }
    if experts == 0 {
        let rep = import(gguf, &dest)?;
        for w in &rep.warnings {
            eprintln!("weaver: {w}");
        }
        return Ok(dest);
    }

    // A mixture of experts: import beside the result, then pack.
    let src = dest.join(".source");
    let rep = import(gguf, &src)?;
    for w in &rep.warnings {
        eprintln!("weaver: {w}");
    }
    if (dest.join("experts.q4").is_file() || dest.join("experts-nat.json").is_file()) && dest.join("dense").is_dir() && rep.up_to_date {
        return Ok(dest);
    }
    let packer = sibling_tool("pack_q4")?;
    // The pager reads whichever form of the experts is smaller (bytes limit
    // decode): the GGUF's own blocks when they are low-bit (IQ2/IQ3/Q2/Q3, and
    // then exact too), Weaver's int4 otherwise. `WEAVER_EXPERTS=native|int4`.
    if let Ok(cfg) = crate::cfg::ArchConfig::from_dir(&src) {
        let int4 = (weaver_pager::q4::Layout::new(cfg.hidden, cfg.moe_intermediate, weaver_pager::q4::DEFAULT_GROUP).blob_bytes()
            * cfg.n_layers
            * cfg.n_experts) as u64;
        let native = crate::expert::native::native_bytes(gguf, cfg.n_layers, cfg.n_experts, cfg.hidden, cfg.moe_intermediate);
        let want = match std::env::var("WEAVER_EXPERTS").as_deref() {
            Ok("native") => native.is_some(),
            Ok("int4") => false,
            _ => native.is_some_and(|n| n < int4),
        };
        if want {
            eprintln!(
                "weaver: packing {stem}: the GGUF's own expert blocks ({:.1} GB; int4 would be {:.1} GB)",
                native.unwrap_or(0) as f64 / 1e9,
                int4 as f64 / 1e9
            );
            run(Command::new(&packer).arg("--src").arg(&src).arg("--dense").arg(dest.join("dense")).arg("--dense-only"))?;
            run(Command::new(&packer).arg("--src").arg(&src).arg("--native").arg(dest.join("experts-nat")))?;
            for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"] {
                if src.join(f).is_file() {
                    fs::copy(src.join(f), dest.join(f)).map_err(|e| format!("copy {f}: {e}"))?;
                }
            }
            return Ok(dest);
        }
    }
    eprintln!("weaver: packing {stem}'s {experts} experts per layer for the pager (one pass over the weights; this takes a while)");
    run(Command::new(&packer)
        .arg("--src")
        .arg(&src)
        .arg("--dense")
        .arg(dest.join("dense"))
        .arg("--container")
        .arg(dest.join("experts.q4")))?;
    // The tokenizer and configs sit beside dense/, where the loader looks.
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"] {
        if src.join(f).is_file() {
            fs::copy(src.join(f), dest.join(f)).map_err(|e| format!("copy {f}: {e}"))?;
        }
    }
    Ok(dest)
}

/// Pack a directory whose GGUF is still in place (an import from before
/// qwen4exp was packed): `dense/` and `experts.q4` are written beside it, and
/// the GGUF stays where it is (the n-gram block reads its table from it).
pub fn pack_in_place(dir: &Path) -> Result<(), String> {
    let packer = sibling_tool("pack_q4")?;
    run(Command::new(&packer)
        .arg("--src")
        .arg(dir)
        .arg("--dense")
        .arg(dir.join("dense"))
        .arg("--container")
        .arg(dir.join("experts.q4")))
}

/// A helper binary shipped beside `weaver` (or on PATH).
fn sibling_tool(name: &str) -> Result<PathBuf, String> {
    let here = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(name)));
    if let Some(p) = here.filter(|p| p.is_file()) {
        return Ok(p);
    }
    std::env::var_os("PATH")
        .and_then(|paths| std::env::split_paths(&paths).map(|d| d.join(name)).find(|p| p.is_file()))
        .ok_or_else(|| format!("{name} was not found next to weaver or on PATH; reinstall Weaver"))
}

static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn run(cmd: &mut Command) -> Result<(), String> {
    if QUIET.load(std::sync::atomic::Ordering::Relaxed) {
        use std::os::fd::AsFd;
        if let Ok(fd) = std::io::stderr().as_fd().try_clone_to_owned() {
            cmd.stdout(std::process::Stdio::from(fd));
        }
    }
    let status = cmd.status().map_err(|e| format!("run {:?}: {e}", cmd.get_program()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{:?} failed (exit {})", cmd.get_program(), status.code().unwrap_or(-1)))
    }
}

#[cfg(test)]
mod tests {
    use super::dir_name;

    #[test]
    fn a_model_name_becomes_one_safe_directory_component() {
        assert_eq!(dir_name("llama3.2:3b"), "llama3.2-3b");
        assert_eq!(dir_name("hf.co/org/repo:Q4_K_M"), "hf.co-org-repo-Q4_K_M");
        assert_eq!(dir_name(".."), "ollama-model");
        let traversal = dir_name("../../etc/passwd");
        assert!(!traversal.contains('/') && traversal != ".." && !traversal.is_empty());
    }
}

/// The folder `weaver pull` downloads into: `$WEAVER_PULL_DIR`, else
/// `~/.local/share/weaver/models`.
pub fn library_dir() -> PathBuf {
    std::env::var_os("WEAVER_PULL_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share/weaver/models")))
        .unwrap_or_else(|| PathBuf::from("models"))
}
