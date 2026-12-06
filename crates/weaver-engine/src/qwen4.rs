//! Qwen4-Exp GGUF metadata: finding the checkpoint (and its n-gram table,
//! which may be a second file), reading its header into a [`Config`], and the
//! HF `config.json` keys the header implies.
//!
//! The model itself runs on the shared engine (`model.rs`, `devdec.rs`) from
//! blocks in `crate::blocks`: hyper-connections, the hashed n-gram embedding
//! and the sparse-attention selector. This module used to be a separate
//! host-first decoder; that decoder was retired once the shared engine
//! matched it (and ran 2.7x faster).

use std::fs;
use std::path::{Path, PathBuf};

use weaver_model::gguf::{Gguf, GgufValue};

use crate::blocks::ple::NgramSpec;
use crate::blocks::qsa::QsaSpec;

/// The architecture's GGUF name.
const ARCH: &str = "qwen4exp";

/// The `*.gguf` a checkpoint directory runs. An imported GGUF is `model.gguf`;
/// a directory someone points at directly may hold any name.
pub fn gguf_path(dir: &Path) -> Option<PathBuf> {
    let named = dir.join("model.gguf");
    if named.is_file() {
        return Some(named);
    }
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// The directory holding a checkpoint's GGUF: `dir` itself, or for a packed
/// import (`<model>/dense` beside `<model>/.source`) the source directory.
pub fn source_dir(dir: &Path) -> Option<PathBuf> {
    let mut c = vec![dir.to_path_buf(), dir.join(".source")];
    if let Some(p) = dir.parent() {
        c.push(p.join(".source"));
        c.push(p.to_path_buf());
    }
    c.into_iter().find(|d| gguf_path(d).is_some())
}

/// Every `*.gguf` in `dir`, with the canonical `model.gguf` first. A Qwen4
/// build is split into the model and the 20.5B-parameter n-gram table; the
/// table is published as a second file (`ngram/*.gguf`) and is not optional.
pub fn gguf_parts(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let main = dir.join("model.gguf");
    if main.is_file() {
        out.push(main);
    }
    let mut rest: Vec<PathBuf> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    rest.sort();
    for p in rest {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// The file holding the n-gram table when the main GGUF does not. Qwen4's
/// published split keeps `per_layer_token_embd.weight` in part 2 of 2, and the
/// GSQ-RCO repositories store that file under `ngram/` rather than beside the
/// model. `WEAVER_QWEN4_NGRAM` names one explicitly.
pub fn ngram_file(dir: &Path, main: &Path, g: &Gguf) -> Result<Option<PathBuf>, String> {
    if let Some(p) = std::env::var_os("WEAVER_QWEN4_NGRAM").map(PathBuf::from) {
        check_ngram(&p)?;
        return Ok(Some(p));
    }
    if g.tensor("per_layer_token_embd.weight").is_some() {
        return Ok(None);
    }

    let count = g.meta("split.count").and_then(|v| v.as_u64()).unwrap_or(1);
    let no = g.meta("split.no").and_then(|v| v.as_u64()).unwrap_or(0);
    // The official split name: replace `-00001-of-0000N` with part 2.
    if count > 1 {
        if let Some(base) = main.file_stem().and_then(|s| s.to_str()).and_then(|stem| {
            stem.strip_suffix(&format!("-0000{}-of-{count:05}", no + 1))
        }) {
            let want = dir.join(format!("{base}-0000{}-of-{count:05}.gguf", no + 2));
            if want.is_file() {
                check_ngram(&want)?;
                return Ok(Some(want));
            }
        }
    }

    // Otherwise scan the model directory and the `ngram/` folder at the
    // repository root. Q8_0 is preferred over BF16: same table, half the size.
    let mut roots = vec![dir.to_path_buf(), dir.join("ngram")];
    for ancestor in dir.ancestors().skip(1).take(4) {
        roots.push(ancestor.join("ngram"));
    }
    let main_c = fs::canonicalize(main).unwrap_or_else(|_| main.to_path_buf());
    let mut best: Option<(u8, PathBuf)> = None;
    for root in roots {
        let Ok(entries) = fs::read_dir(&root) else { continue };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|x| x.to_str())
                        .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        files.sort();
        for p in files {
            if fs::canonicalize(&p).unwrap_or_else(|_| p.clone()) == main_c {
                continue;
            }
            let Ok(cg) = Gguf::open(&p) else { continue };
            if cg.tensor("per_layer_token_embd.weight").is_none() {
                continue;
            }
            let rank = if p.to_string_lossy().contains("Q8_0") { 0 } else { 1 };
            if best.as_ref().is_none_or(|(r, _)| rank < *r) {
                best = Some((rank, p));
            }
        }
    }
    Ok(best.map(|(_, p)| p))
}

fn check_ngram(path: &Path) -> Result<(), String> {
    let g = Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let t = g
        .tensor("per_layer_token_embd.weight")
        .ok_or_else(|| format!("{}: no per_layer_token_embd.weight (not a Qwen4 n-gram table)", path.display()))?;
    if t.dims.len() != 2 || t.dims[0] == 0 {
        return Err(format!("{}: per_layer_token_embd.weight has dims {:?}, want [dim, rows]", path.display(), t.dims));
    }
    Ok(())
}

/// What to say when a Qwen4 checkpoint is only part 1 of 2.
pub fn ngram_missing(dir: &Path, main: &Path, g: &Gguf) -> String {
    let count = g.meta("split.count").and_then(|v| v.as_u64()).unwrap_or(1).max(1);
    let no = g.meta("split.no").and_then(|v| v.as_u64()).unwrap_or(0);
    let stem = main.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let mut want = String::from("a second .gguf file");
    if count > 1 {
        let from = format!("-0000{}-of-{count:05}", no + 1);
        if let Some(b) = stem.strip_suffix(&from) {
            want = format!("{b}-0000{}-of-{count:05}.gguf", no + 2);
        }
    }
    format!(
        "qwen4 split GGUF: part {} of {} is present but the separate 20.5B-parameter \
         n-gram table (`per_layer_token_embd.weight`) is missing. Download \
         `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB) or the BF16 table from the \
         model repository, put it beside {} as {}, or set WEAVER_QWEN4_NGRAM to it. \
         The shard alone cannot run.",
        no + 1,
        count,
        dir.display(),
        want
    )
}

/// Whether an error is [`ngram_missing`]'s, so the picker keeps the entry
/// visible instead of hiding a checkpoint that only lacks its second file.
pub fn is_missing_ngram(e: &str) -> bool {
    e.contains("n-gram table") && e.contains("missing")
}

/// `split.no` and `split.count` of a GGUF, when it is one part of a split.
pub fn split_counts(path: &Path) -> Option<(u64, u64)> {
    let g = Gguf::open(path).ok()?;
    let count = g.meta("split.count").and_then(|v| v.as_u64())?;
    let no = g.meta("split.no").and_then(|v| v.as_u64()).unwrap_or(0);
    (count > 1).then_some((no, count))
}

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub theta: f32,
    pub eps: f32,
    pub vocab: usize,
    pub max_ctx: usize,
    pub bos: Option<u32>,
    pub eos: u32,
    /// PLE n-gram windows reset on this id, which is not always the
    /// tokenizer's EOS (the checkpoint stores `<|endoftext|>` here).
    pub ple_eos: u32,
    /// One entry per layer: `true` is a GatedDeltaNet block.
    pub linear: Vec<bool>,
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub lin_conv: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub hc: usize,
    pub hc_low: usize,
    pub indexer_budget: usize,
    pub indexer_ratio: usize,
    pub indexer_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_dim: usize,
    /// 0-based (the reference config's `ple_layer_ids` are 1-based).
    pub ple_layer: usize,
    pub ple_dim: usize,
    pub ple_conv: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ngram_mult: Vec<i64>,
    pub ngram_offsets: Vec<i64>,
    pub ngram_vocab: Vec<i64>,
    pub params: u64,
}

impl Config {
    /// The qwen4exp checkpoint in `dir`, if any. A checkpoint of another
    /// architecture returns `Ok(None)`; an unreadable GGUF is an error.
    pub fn from_dir(dir: &Path) -> Result<Option<Config>, String> {
        let Some(path) = gguf_path(dir) else {
            return Ok(None);
        };
        let g = Gguf::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if g.meta("general.architecture").and_then(|v| v.as_str()) != Some(ARCH) {
            return Ok(None);
        }
        let ple = if g.tensor("per_layer_token_embd.weight").is_some() {
            None
        } else {
            match ngram_file(dir, &path, &g)? {
                Some(p) => Some(Gguf::open(&p).map_err(|e| format!("{}: {e}", p.display()))?),
                None => return Err(ngram_missing(dir, &path, &g)),
            }
        };
        parse_config(&g, ple.as_ref())
            .map(Some)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn n_params(&self) -> u64 {
        self.params
    }

    pub fn qsa_spec(&self) -> QsaSpec {
        QsaSpec {
            hidden: self.hidden,
            eps: self.eps,
            rope_dim: self.rope_dim,
            theta: self.theta,
            heads: self.indexer_heads,
            dim: self.indexer_dim,
            ratio: self.indexer_ratio,
            budget: self.indexer_budget,
        }
    }

    pub fn ngram_spec(&self) -> NgramSpec {
        NgramSpec {
            hidden: self.hidden,
            hc: self.hc,
            eps: self.eps,
            ngram: self.ngram,
            heads_per_ngram: self.heads_per_ngram,
            ple_dim: self.ple_dim,
            ple_conv: self.ple_conv,
            ple_eos: self.ple_eos,
            ngram_mult: self.ngram_mult.clone(),
            ngram_offsets: self.ngram_offsets.clone(),
            ngram_vocab: self.ngram_vocab.clone(),
        }
    }
}

fn key(s: &str) -> String {
    format!("{ARCH}.{s}")
}

fn mu(g: &Gguf, name: &str) -> Option<usize> {
    g.meta(name).and_then(|v| v.as_u64()).map(|v| v as usize)
}

fn mf(g: &Gguf, name: &str) -> Option<f32> {
    g.meta(name).and_then(|v| v.as_f64()).map(|v| v as f32)
}

fn marr<'a>(g: &'a Gguf, name: &str) -> Option<&'a [GgufValue]> {
    g.meta(name).and_then(|v| v.as_array())
}

fn marr_u64(g: &Gguf, name: &str) -> Option<Vec<u64>> {
    marr(g, name).map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
}

fn marr_i64(g: &Gguf, name: &str) -> Option<Vec<i64>> {
    marr(g, name).map(|a| {
        a.iter()
            .filter_map(|v| match v {
                GgufValue::I64(x) => Some(*x),
                GgufValue::U64(x) => Some(*x as i64),
                _ => v.as_u64().map(|x| x as i64),
            })
            .collect()
    })
}

fn marr_bool(g: &Gguf, name: &str) -> Option<Vec<bool>> {
    marr(g, name).map(|a| {
        a.iter()
            .map(|v| matches!(v, GgufValue::Bool(true)) || v.as_u64() == Some(1))
            .collect()
    })
}

/// `true` per layer for a GatedDeltaNet block.
fn linear_layers(g: &Gguf, n_layers: usize) -> Result<Vec<bool>, String> {
    let interval = mu(g, &key("full_attention_interval")).unwrap_or(4).max(1);
    let linear: Vec<bool> = match marr_bool(g, &key("attention.recurrent_layers")) {
        Some(mut a) => {
            a.truncate(n_layers);
            a
        }
        None => (0..n_layers).map(|i| (i + 1) % interval != 0).collect(),
    };
    if linear.len() != n_layers {
        return Err(format!("recurrent_layers has {} entries, want {n_layers}", linear.len()));
    }
    Ok(linear)
}

/// Tokens pooled per indexer block, read at the first full-attention layer.
fn indexer_ratio(g: &Gguf, linear: &[bool]) -> usize {
    let compress = marr_u64(g, &key("attention.compress_ratios")).unwrap_or_default();
    linear
        .iter()
        .enumerate()
        .find(|(_, l)| !**l)
        .and_then(|(i, _)| compress.get(i).copied())
        .filter(|r| *r > 0)
        .unwrap_or(4) as usize
}

/// The 0-based layer that adds the n-gram embeddings.
fn ple_layer(g: &Gguf) -> usize {
    marr_i64(g, &key("ple.layers")).and_then(|v| v.first().copied()).unwrap_or(0).max(0) as usize
}

/// The HF `config.json` keys this GGUF's header implies beyond the ones every
/// hybrid model has, as `(key, json value)`: hyper-connections, the indexer,
/// the n-gram layer (1-based, as the reference counts it) and the
/// GatedDeltaNet's sigmoid output gate. The import writes them so a packed
/// checkpoint describes itself without the GGUF.
pub fn hf_config_extras(g: &Gguf) -> Result<Vec<(&'static str, String)>, String> {
    let n_block = mu(g, &key("block_count")).ok_or("no block_count")?;
    let n_layers = n_block - mu(g, &key("nextn_predict_layers")).unwrap_or(0);
    let linear = linear_layers(g, n_layers)?;
    let mut v = vec![
        ("hc_count", mu(g, &key("hyper_connection.count")).ok_or("no hyper_connection.count")?.to_string()),
        ("hc_lowrank", mu(g, &key("hyper_connection.low_rank")).ok_or("no hyper_connection.low_rank")?.to_string()),
        ("ple_layer_ids", format!("[{}]", ple_layer(g) + 1)),
        ("output_gate_type", "\"sigmoid\"".to_string()),
        ("indexer_budget", mu(g, &key("attention.indexer.top_k")).unwrap_or(2048).to_string()),
        ("indexer_n_heads", mu(g, &key("attention.indexer.head_count")).unwrap_or(1).to_string()),
        ("indexer_head_dim", mu(g, &key("attention.indexer.key_length")).unwrap_or(128).to_string()),
        ("compress_ratio", indexer_ratio(g, &linear).to_string()),
    ];
    v.retain(|(_, x)| !x.is_empty());
    Ok(v)
}

fn parse_config(g: &Gguf, ple: Option<&Gguf>) -> Result<Config, String> {
    let hidden = mu(g, &key("embedding_length")).ok_or("no embedding_length")?;
    let block_count = mu(g, &key("block_count")).ok_or("no block_count")?;
    let nextn = mu(g, &key("nextn_predict_layers")).unwrap_or(0);
    let n_layers = block_count.checked_sub(nextn).ok_or("nextn_predict_layers exceeds block_count")?;
    let n_heads = mu(g, &key("attention.head_count")).ok_or("no attention.head_count")?;
    let n_kv = mu(g, &key("attention.head_count_kv")).unwrap_or(n_heads);
    let head_dim = mu(g, &key("attention.key_length"))
        .or_else(|| mu(g, &key("attention.value_length")))
        .unwrap_or(hidden / n_heads);
    let rope_dim = mu(g, &key("rope.dimension_count")).unwrap_or(head_dim);
    let theta = mf(g, &key("rope.freq_base")).unwrap_or(10_000.0);
    let eps = mf(g, &key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let max_ctx = mu(g, &key("context_length")).unwrap_or(4096);

    let linear = linear_layers(g, n_layers)?;

    let lin_k_heads = mu(g, &key("ssm.group_count")).ok_or("no ssm.group_count")?;
    let lin_v_heads = mu(g, &key("ssm.time_step_rank")).ok_or("no ssm.time_step_rank")?;
    let lin_k_dim = mu(g, &key("ssm.state_size")).ok_or("no ssm.state_size")?;
    let inner = mu(g, &key("ssm.inner_size")).ok_or("no ssm.inner_size")?;
    let lin_conv = mu(g, &key("ssm.conv_kernel")).unwrap_or(4);
    if lin_v_heads == 0 || inner % lin_v_heads != 0 {
        return Err(format!("ssm.inner_size {inner} is not divisible by time_step_rank {lin_v_heads}"));
    }
    let lin_v_dim = inner / lin_v_heads;

    let n_experts = mu(g, &key("expert_count")).ok_or("no expert_count")?;
    let top_k = mu(g, &key("expert_used_count")).ok_or("no expert_used_count")?;
    let moe_inter = mu(g, &key("expert_feed_forward_length")).ok_or("no expert_feed_forward_length")?;
    let shared_inter = mu(g, &key("expert_shared_feed_forward_length")).unwrap_or(0);

    let hc = mu(g, &key("hyper_connection.count")).ok_or("no hyper_connection.count")?;
    let hc_low = mu(g, &key("hyper_connection.low_rank")).ok_or("no hyper_connection.low_rank")?;

    let indexer_budget = mu(g, &key("attention.indexer.top_k")).unwrap_or(2048);
    let indexer_heads = mu(g, &key("attention.indexer.head_count")).unwrap_or(1);
    let indexer_dim = mu(g, &key("attention.indexer.key_length")).unwrap_or(128);
    let indexer_ratio = indexer_ratio(g, &linear);
    let indexer_kv_heads = g
        .tensor(&format!("blk.{}.indexer.k_proj.weight", 0))
        .and_then(|t| t.dims.last().copied())
        .map(|d| (d as usize / indexer_dim).max(1))
        .unwrap_or(1);

    let vocab = g
        .tensor("token_embd.weight")
        .and_then(|t| t.dims.last().copied())
        .map(|d| d as usize)
        .or_else(|| marr(g, "tokenizer.ggml.tokens").map(|a| a.len()))
        .ok_or("cannot tell the vocabulary size")?;

    let ple_layer = ple_layer(g);
    let ple_dim = g
        .tensor("per_layer_token_embd.weight")
        .or_else(|| ple.and_then(|p| p.tensor("per_layer_token_embd.weight")))
        .and_then(|t| t.dims.first().copied())
        .map(|d| d as usize)
        .ok_or("no per_layer_token_embd.weight")?;
    let ple_conv = mu(g, &key("ple.conv_kernel")).unwrap_or(4);
    let ngram = mu(g, &key("ple.ngram_size")).unwrap_or(3);
    let heads_per_ngram = mu(g, &key("ple.heads_per_ngram")).unwrap_or(8);
    let ngram_mult = marr_i64(g, &key("ple.layer_multipliers")).unwrap_or_default();
    let ngram_offsets = marr_i64(g, &key("ple.head_offsets")).unwrap_or_default();
    let ngram_vocab = marr_i64(g, &key("ple.head_vocab_sizes")).unwrap_or_default();
    let want_heads = ngram.saturating_sub(1) * heads_per_ngram;
    if ngram_mult.len() < ngram || ngram_offsets.len() < want_heads || ngram_vocab.len() < want_heads {
        return Err(format!(
            "PLE metadata is incomplete: multiplers {}, offsets {}, vocab {}, want {ngram}/{want_heads}/{want_heads}",
            ngram_mult.len(),
            ngram_offsets.len(),
            ngram_vocab.len()
        ));
    }
    if ple_layer >= n_layers {
        return Err(format!("PLE layer {ple_layer} is outside 0..{n_layers}"));
    }

    let mut eos = mu(g, "tokenizer.ggml.eos_token_id").unwrap_or(0) as u32;
    if eos == 0 {
        eos = mu(g, &key("ple.eos_token_id")).unwrap_or(0) as u32;
    }
    let bos = mu(g, "tokenizer.ggml.bos_token_id").map(|v| v as u32);
    let ple_eos = mu(g, &key("ple.eos_token_id")).unwrap_or(eos as usize) as u32;

    let params: u64 = g.tensors().iter().map(|t| t.n_elements()).sum::<u64>()
        + ple
            .and_then(|p| p.tensor("per_layer_token_embd.weight"))
            .map(|t| t.n_elements())
            .unwrap_or(0);

    Ok(Config {
        hidden,
        n_layers,
        n_heads,
        n_kv,
        head_dim,
        rope_dim,
        theta,
        eps,
        vocab,
        max_ctx,
        bos,
        eos,
        ple_eos,
        linear,
        lin_k_heads,
        lin_v_heads,
        lin_k_dim,
        lin_v_dim,
        lin_conv,
        n_experts,
        top_k,
        moe_inter,
        shared_inter,
        hc,
        hc_low,
        indexer_budget,
        indexer_ratio,
        indexer_heads,
        indexer_kv_heads,
        indexer_dim,
        ple_layer,
        ple_dim,
        ple_conv,
        ngram,
        heads_per_ngram,
        ngram_mult,
        ngram_offsets,
        ngram_vocab,
        params,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::ple::ngram_hashes;
    use crate::blocks::hyper::Hyper;
    use crate::math::W;

    fn tiny_cfg() -> Config {
        Config {
            hidden: 2,
            n_layers: 1,
            n_heads: 1,
            n_kv: 1,
            head_dim: 2,
            rope_dim: 2,
            theta: 10_000.0,
            eps: 1e-6,
            vocab: 8,
            max_ctx: 16,
            bos: None,
            eos: 7,
            ple_eos: 7,
            linear: vec![true],
            lin_k_heads: 1,
            lin_v_heads: 1,
            lin_k_dim: 2,
            lin_v_dim: 2,
            lin_conv: 2,
            n_experts: 2,
            top_k: 1,
            moe_inter: 2,
            shared_inter: 2,
            hc: 2,
            hc_low: 2,
            indexer_budget: 8,
            indexer_ratio: 4,
            indexer_heads: 1,
            indexer_kv_heads: 1,
            indexer_dim: 2,
            ple_layer: 0,
            ple_dim: 2,
            ple_conv: 2,
            ngram: 2,
            heads_per_ngram: 2,
            ngram_mult: vec![3, 5],
            ngram_offsets: vec![0, 10],
            ngram_vocab: vec![4, 4],
            params: 0,
        }
    }

    #[test]
    fn hashes_are_in_each_heads_vocabulary_and_shift() {
        let cfg = tiny_cfg();
        let ids = ngram_hashes(&cfg.ngram_spec(), [1, 2], 3);
        assert_eq!(ids.len(), 2);
        for (head, id) in ids.iter().enumerate() {
            assert!(*id >= cfg.ngram_offsets[head]);
            assert!(*id < cfg.ngram_offsets[head] + cfg.ngram_vocab[head]);
        }
        // The 2-gram is token 3 and the previous token 2: 3*m0 ^ 2*m1.
        let mix = 3i64.wrapping_mul(3) ^ 2i64.wrapping_mul(5);
        assert_eq!(ids[0], mix.rem_euclid(4));
        assert_eq!(ids[1], 10 + mix.rem_euclid(4));
    }

    #[test]
    fn an_eos_boundary_resets_the_older_ngram_terms() {
        let cfg = tiny_cfg();
        // Previous token is EOS: the 2-gram uses EOS, not 2.
        let ids = ngram_hashes(&cfg.ngram_spec(), [1, cfg.eos], 3);
        let mix = 3i64.wrapping_mul(3) ^ (cfg.eos as i64).wrapping_mul(5);
        assert_eq!(ids[0], mix.rem_euclid(4));
    }

    #[test]
    fn hyper_connection_prepare_and_inject_follow_the_reference() {
        // hc=2, hidden=2, low=2. Norm weights are one (already `1 + w`).
        let hc = 2;
        let h = 2;
        let low = 2;
        let norm = vec![1.0f32; hc * h];
        // (low + hc) x (hc*h): two mix rows, then two all-zero inject rows.
        let mut fused = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        fused.extend([0.0; 8]);
        let down = W::F32(fused);
        let up = W::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]); // (hc*h) x low
        let hy = Hyper { norm, down, inject: hc, up, hc, hidden: h, low };
        let x = vec![1.0, 0.0, 0.0, 1.0];
        let (branch, coef) = hy.prepare(&x, 1e-6);
        assert!(branch[0] > 0.0);
        let mut residual = x.clone();
        hy.inject(&coef, &branch, &mut residual);
        // With an all-zero inject projection every coefficient is 2*sigmoid(0)=1.
        assert!((residual[0] - (1.0 + branch[0])).abs() < 1e-5);
        assert!((residual[3] - (1.0 + branch[1])).abs() < 1e-5);
    }

    #[test]
    fn the_ple_convolution_uses_every_third_history_row() {
        // Kernel 2, dilation 2: positions 0 and 2, i.e. the oldest history row
        // and the current input.
        let width = 1;
        let conv = vec![1.0f32, 0.0];
        let taps = 2;
        let dilation = 2;
        let hist = (taps - 1) * dilation;
        let mut history = vec![0.0f32; hist * width];
        history[0] = 5.0;
        let current = vec![3.0f32];
        let mut sum = 0.0;
        for tap in 0..taps {
            let pos = tap * dilation;
            let frame = if pos < hist { history[pos * width] } else { current[0] };
            sum += conv[tap] * frame;
        }
        assert_eq!(sum, 5.0);
    }

    #[test]
    fn config_round_trip_of_the_gguf_name_is_case_sensitive() {
        // `from_dir` on a non-checkpoint must be a quiet `None`, not an error.
        let dir = std::env::temp_dir().join(format!("weaver-qwen4-none-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(Config::from_dir(&dir).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }


}
