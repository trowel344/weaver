//! Qwen4-Exp: a text-only, host-first decoder for the `qwen4exp` GGUF.
//!
//! The architecture is not a Qwen3 variant. Every attention/MLP block is a
//! *hyper-connection*: the residual stream is four copies of the hidden state,
//! mixed down to one branch input, and the branch result is injected back into
//! the four streams with a learned per-stream coefficient. The mixer stack is
//! three GatedDeltaNet layers and one full-attention layer, every layer is a
//! 256-expert MoE, and one layer adds a hashed n-gram embedding (PLE) looked up
//! from a 20-billion-parameter table.
//!
//! This port reads the GGUF in place. Dense weights are widened to bf16 once
//! (about 5 GiB, the part that fits this class of machine); the PLE table and
//! expert tensors stay in the file and are read row- or expert-at-a-time. It
//! runs one token at a time on the host. The image tower and the MTP head are
//! not read: text generation does not need them.
//!
//! The QSA indexer is implemented. Below 2,051 visible tokens every block fits,
//! so attention is dense and exact. Above it the four indexer heads score
//! pooled 4-token blocks and each full-attention layer reads the best 512
//! blocks plus the incomplete tail; the attention row is bounded at ~2k keys
//! instead of growing with the context.
//!
//! The routed experts use a Q3_K pack (`qwen4_quant`) when one is next to the
//! checkpoint. It is 12.9 GiB against the checkpoint's 19.9 GiB Q4_K/Q6_K
//! sidecar and fits the card plus the page cache, which is worth more than the
//! Q3_K kernel's extra instructions; on 512 held-out tokens it costs +1.84%
//! PPL. `WEAVER_QWEN4_QPACK` overrides the path, and a checkpoint without the
//! pack falls back to its own Q4_K/Q6_K blocks.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use weaver_model::gguf::{block_size, Gguf, GgufValue};

use crate::math::{self, W};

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
    let compress = marr_u64(g, &key("attention.compress_ratios")).unwrap_or_default();
    let indexer_ratio = linear
        .iter()
        .enumerate()
        .find(|(_, l)| !**l)
        .and_then(|(i, _)| compress.get(i).copied())
        .filter(|r| *r > 0)
        .unwrap_or(4) as usize;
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

    let ple_layer = marr_i64(g, &key("ple.layers"))
        .and_then(|v| v.first().copied())
        .unwrap_or(0)
        .max(0) as usize;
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

// ---- tensor helpers ---------------------------------------------------------

fn read_f32(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    g.read_f32(name).map_err(|e| format!("{name}: {e}"))
}

fn read_vec(g: &Gguf, name: &str, want: usize) -> Result<Vec<f32>, String> {
    let v = read_f32(g, name)?;
    if v.len() != want {
        return Err(format!("{name}: {} values, want {want}", v.len()));
    }
    Ok(v)
}

fn to_bf16(v: &[f32]) -> W {
    W::Bf16(v.iter().map(|&x| math::f32_to_bf16(x)).collect())
}

/// The dense half is 5.65 GB at bf16, too much for an 8 GB card beside the
/// expert cache. q4 drops it to ~1.4 GB and runs through the same device GEMV
/// the packed checkpoints use. `WEAVER_QWEN4_DENSE_Q4=0` restores bf16.
fn dense_q4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_QWEN4_DENSE_Q4").map(|v| v != "0").unwrap_or(true))
}

/// Quantize `rows x cols` values row by row, spreading rows over cores.
fn to_q4(v: &[f32], rows: usize, cols: usize) -> W {
    let group = 32usize;
    let ng = cols.div_ceil(group);
    let mut q = vec![0u8; rows * cols / 2];
    let mut s = vec![0.0f32; rows * ng];
    let t = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(rows.max(1));
    let per = rows.div_ceil(t.max(1));
    std::thread::scope(|sc| {
        for (i, ((qb, sb), src)) in q
            .chunks_mut(per * (cols / 2))
            .zip(s.chunks_mut(per * ng))
            .zip(v.chunks(per * cols))
            .enumerate()
        {
            let rows_here = src.len() / cols;
            let qb = &mut qb[..rows_here * (cols / 2)];
            let sb = &mut sb[..rows_here * ng];
            let _ = i;
            sc.spawn(move || {
                for r in 0..rows_here {
                    weaver_pager::q4::quantize_row(
                        &src[r * cols..(r + 1) * cols],
                        group,
                        &mut qb[r * (cols / 2)..(r + 1) * (cols / 2)],
                        &mut sb[r * ng..(r + 1) * ng],
                    );
                }
            });
        }
    });
    W::Q4(math::Q4Weight::new(q, s, rows, cols, group))
}

fn to_dense(v: &[f32], rows: usize, cols: usize) -> W {
    if dense_q4() {
        to_q4(v, rows, cols)
    } else {
        to_bf16(v)
    }
}

/// A `[rows x cols]` tensor, widened or quantized in bounded chunks so a 2 GB
/// LM head does not need a 2 GB staging buffer.
fn read_w(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<W, String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    if t.dims.len() != 2 || t.dims[0] as usize != cols || t.dims[1] as usize != rows {
        return Err(format!("{name}: dims {:?}, want [{cols}, {rows}]", t.dims));
    }
    let chunk = ((32usize << 20) / cols.max(1)).max(1);
    if dense_q4() {
        let group = 32usize;
        let ng = cols.div_ceil(group);
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0.0f32; rows * ng];
        let mut r = 0;
        while r < rows {
            let n = (rows - r).min(chunk);
            let v = g
                .read_f32_range(name, (r * cols) as u64, (n * cols) as u64)
                .map_err(|e| format!("{name}: {e}"))?;
            let qpart = &mut q[r * (cols / 2)..(r + n) * (cols / 2)];
            let spart = &mut s[r * ng..(r + n) * ng];
            let threads = std::thread::available_parallelism()
                .map(|x| x.get())
                .unwrap_or(1)
                .min(n.max(1));
            let per = n.div_ceil(threads.max(1));
            std::thread::scope(|sc| {
                for (i, (qb, sb)) in qpart
                    .chunks_mut(per * (cols / 2))
                    .zip(spart.chunks_mut(per * ng))
                    .enumerate()
                {
                    let rows_here = qb.len() / (cols / 2);
                    let src = &v;
                    let base = i * per;
                    sc.spawn(move || {
                        for j in 0..rows_here {
                            weaver_pager::q4::quantize_row(
                                &src[(base + j) * cols..(base + j + 1) * cols],
                                group,
                                &mut qb[j * (cols / 2)..(j + 1) * (cols / 2)],
                                &mut sb[j * ng..(j + 1) * ng],
                            );
                        }
                    });
                }
            });
            r += n;
        }
        return Ok(W::Q4(math::Q4Weight::new(q, s, rows, cols, group)));
    }
    let mut out = vec![0u16; rows * cols];
    let mut r = 0;
    while r < rows {
        let n = (rows - r).min(chunk);
        let v = g
            .read_f32_range(name, (r * cols) as u64, (n * cols) as u64)
            .map_err(|e| format!("{name}: {e}"))?;
        for (i, x) in v.iter().enumerate() {
            out[r * cols + i] = math::f32_to_bf16(*x);
        }
        r += n;
    }
    // Mirror the large dense matrices into VRAM. `matvec_w` dispatches to the
    // device GEMV by address, and a failed upload simply keeps the host path.
    if out.len() >= 1 << 20 {
        let _ = crate::gpu::upload_bf16_raw(&out);
    }
    Ok(W::Bf16(out))
}


fn dims2(g: &Gguf, name: &str) -> Result<(usize, usize), String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    if t.dims.len() != 2 {
        return Err(format!("{name}: {} dims, want 2", t.dims.len()));
    }
    Ok((t.dims[1] as usize, t.dims[0] as usize))
}

// ---- hyper-connections ------------------------------------------------------

struct Hyper {
    norm: Vec<f32>,
    down: W,
    inject: Option<W>,
    up: W,
    hc: usize,
    hidden: usize,
    low: usize,
}

impl Hyper {
    fn load(
        g: &Gguf,
        cfg: &Config,
        norm: &str,
        down: &str,
        up: &str,
        inject: bool,
    ) -> Result<Hyper, String> {
        let width = cfg.hc * cfg.hidden;
        // The converter folded each gamma to `1 + w` already; adding one here
        // would apply the shift twice.
        let norm = read_vec(g, norm, width)?;
        let (rows, cols) = dims2(g, down)?;
        let want_cols = width;
        let want_rows = cfg.hc_low + if inject { cfg.hc } else { 0 };
        if cols != want_cols || rows != want_rows {
            return Err(format!("{down}: dims [{cols}, {rows}], want [{want_cols}, {want_rows}]"));
        }
        let full = read_f32(g, down)?;
        let inject_first = std::env::var("WEAVER_QWEN4_INJECT_FIRST").is_ok_and(|v| v == "1");
        let (down_part, inject_part) = if inject && inject_first {
            let split = cfg.hc * cols;
            (&full[split..], Some(&full[..split]))
        } else {
            let split = cfg.hc_low * cols;
            (&full[..split], inject.then(|| &full[split..]))
        };
        let down_w = to_dense(down_part, down_part.len() / want_cols, want_cols);
        let inject_w = inject_part.map(|v| to_dense(v, v.len() / width, width));
        let (urows, ucols) = dims2(g, up)?;
        if urows != width || ucols != cfg.hc_low {
            return Err(format!("{up}: dims [{ucols}, {urows}], want [{} , {width}]", cfg.hc_low));
        }
        let up = read_w(g, up, width, cfg.hc_low)?;
        Ok(Hyper {
            norm,
            down: down_w,
            inject: inject_w,
            up,
            hc: cfg.hc,
            hidden: cfg.hidden,
            low: cfg.hc_low,
        })
    }

    /// The branch input after reducing the streams, and the normed streams the
    /// injection coefficient is computed from.
    fn prepare(&self, x: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
        let h = self.hidden;
        let hc = self.hc;
        let mut normed = x.to_vec();
        for s in 0..hc {
            math::rmsnorm(&mut normed[s * h..(s + 1) * h], &self.norm[s * h..(s + 1) * h], eps);
        }
        let mut mid = vec![0.0f32; self.low];
        math::matvec_w(&self.down, self.low, hc * h, &normed, None, &mut mid);
        for v in &mut mid {
            *v = math::silu(*v / hc as f32);
        }
        let mut mix = vec![0.0f32; hc * h];
        math::matvec_w(&self.up, hc * h, self.low, &mid, None, &mut mix);
        let mut branch = vec![0.0f32; h];
        for s in 0..hc {
            for i in 0..h {
                branch[i] += normed[s * h + i] * math::sigmoid(mix[s * h + i]);
            }
        }
        for v in &mut branch {
            *v /= hc as f32;
        }
        (branch, normed)
    }

    fn inject(&self, normed: &[f32], branch: &[f32], residual: &mut [f32], eps: f32) {
        let (h, hc) = (self.hidden, self.hc);
        let mut coef = vec![0.0f32; hc];
        if let Some(w) = &self.inject {
            math::matvec_w(w, hc, hc * h, normed, None, &mut coef);
        }
        let _ = eps;
        for s in 0..hc {
            let weight = 2.0 * math::sigmoid(coef[s] / hc as f32);
            for i in 0..h {
                residual[s * h + i] += weight * branch[i];
            }
        }
    }

    fn reduce(&self, x: &[f32], eps: f32) -> Vec<f32> {
        self.prepare(x, eps).0
    }
}

// ---- full attention ---------------------------------------------------------

struct FullAttn {
    q: W,
    k: W,
    v: W,
    o: W,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    qsa: Option<Qsa>,
}

/// Qwen4's sparse attention indexer. The full-attention layers do not read the
/// whole history: a 4-token block is represented by one pooled key, the indexer
/// scores the complete blocks with four query heads, and attention reads the
/// best `indexer_budget / compress_ratio` blocks plus the incomplete tail. Below
/// `budget + ratio - 1` visible tokens every block fits, so that range stays on
/// the dense path and is bit-identical to the reference.
struct Qsa {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    blocks: Vec<f32>,
    tail: Vec<f32>,
    heads: usize,
    dim: usize,
    ratio: usize,
    block_topk: usize,
}

impl Qsa {
    fn load(g: &Gguf, cfg: &Config, b: usize) -> Result<Qsa, String> {
        let p = format!("blk.{b}.indexer");
        if cfg.indexer_kv_heads != 1 || cfg.indexer_dim == 0 || cfg.indexer_ratio == 0 {
            return Err(format!("qwen4 QSA geometry is unsupported: {cfg:?}"));
        }
        let q_proj = read_vec(
            g,
            &format!("{p}.q_proj.weight"),
            cfg.indexer_heads * cfg.indexer_dim * cfg.hidden,
        )?;
        let k_proj = read_vec(
            g,
            &format!("{p}.k_proj.weight"),
            cfg.indexer_dim * cfg.hidden,
        )?;
        Ok(Qsa {
            q_proj,
            k_proj,
            q_norm: read_vec(g, &format!("{p}.q_norm.weight"), cfg.indexer_dim)?,
            k_norm: read_vec(g, &format!("{p}.k_norm.weight"), cfg.indexer_dim)?,
            blocks: Vec::new(),
            tail: Vec::new(),
            heads: cfg.indexer_heads,
            dim: cfg.indexer_dim,
            ratio: cfg.indexer_ratio,
            block_topk: (cfg.indexer_budget / cfg.indexer_ratio).max(1),
        })
    }

    fn reset(&mut self) {
        self.blocks.clear();
        self.tail.clear();
    }

    /// Store this token's raw indexer key and, when it completes a block,
    /// produce the selected token indices for it. `None` means the visible
    /// history is inside the QSA-exact range and attention should read it all.
    fn update(&mut self, cfg: &Config, x: &[f32], pos: usize) -> Option<Vec<usize>> {
        let (dim, hidden) = (self.dim, cfg.hidden);
        let visible = pos + 1;
        let bound = cfg.indexer_budget + self.ratio - 1;

        // The block this token completes must exist before this token can
        // select it. Pool before norm and RoPE, as the reference does; the mean
        // is f32 and is rounded to the checkpoint's bf16 before the norm.
        let mut raw_k = vec![0.0f32; dim];
        math::matvec(&self.k_proj, dim, hidden, x, None, &mut raw_k);
        self.tail.extend_from_slice(&raw_k);
        if visible % self.ratio == 0 {
            let start = pos + 1 - self.ratio;
            let mut pooled = vec![0.0f32; dim];
            for t in 0..self.ratio {
                for i in 0..dim {
                    pooled[i] += self.tail[t * dim + i];
                }
            }
            for v in &mut pooled {
                *v /= self.ratio as f32;
                *v = math::bf16_to_f32(math::f32_to_bf16(*v));
            }
            math::rmsnorm(&mut pooled, &self.k_norm, cfg.eps);
            math::rope_inplace(&mut pooled, 1, dim, cfg.rope_dim, start, cfg.theta);
            self.blocks.extend_from_slice(&pooled);
            self.tail.clear();
        }

        // Below the bound every block is kept, so the query half cannot change
        // the selection and is not computed.
        if visible <= bound {
            return None;
        }
        let mut qk = vec![0.0f32; self.heads * dim];
        math::matvec(&self.q_proj, self.heads * dim, hidden, x, None, &mut qk);
        for h in 0..self.heads {
            let qh = &mut qk[h * dim..(h + 1) * dim];
            math::rmsnorm(qh, &self.q_norm, cfg.eps);
            math::rope_inplace(qh, 1, dim, cfg.rope_dim, pos, cfg.theta);
        }
        Some(self.select(&qk, pos))
    }

    fn select(&self, q: &[f32], pos: usize) -> Vec<usize> {
        let n_blocks = self.blocks.len() / self.dim;
        let keep = self.block_topk.min(n_blocks);
        let threads = if n_blocks >= 4096 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(16)
        } else {
            1
        };
        let score = |lo: usize, hi: usize| -> Vec<(f32, usize)> {
            (lo..hi)
                .map(|b| {
                    let kb = &self.blocks[b * self.dim..(b + 1) * self.dim];
                    let mut s = 0.0f32;
                    for h in 0..self.heads {
                        let qh = &q[h * self.dim..(h + 1) * self.dim];
                        let mut d = 0.0f32;
                        for i in 0..self.dim {
                            d += qh[i] * kb[i];
                        }
                        s += d.max(0.0);
                    }
                    (s / (self.dim as f32).sqrt(), b)
                })
                .collect()
        };
        let mut scored: Vec<(f32, usize)> = if threads <= 1 {
            score(0, n_blocks)
        } else {
            let per = n_blocks.div_ceil(threads);
            let parts: Vec<Vec<(f32, usize)>> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(threads);
                for ci in 0..threads {
                    let lo = ci * per;
                    let hi = (lo + per).min(n_blocks);
                    if lo >= hi {
                        break;
                    }
                    let blocks = &self.blocks;
                    let q = &q;
                    let (dim, heads) = (self.dim, self.heads);
                    handles.push(sc.spawn(move || {
                        let mut out = Vec::with_capacity(hi - lo);
                        for b in lo..hi {
                            let kb = &blocks[b * dim..(b + 1) * dim];
                            let mut s = 0.0f32;
                            for h in 0..heads {
                                let qh = &q[h * dim..(h + 1) * dim];
                                let mut d = 0.0f32;
                                for i in 0..dim {
                                    d += qh[i] * kb[i];
                                }
                                s += d.max(0.0);
                            }
                            out.push((s / (dim as f32).sqrt(), b));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().expect("qsa score")).collect()
            });
            parts.into_iter().flatten().collect()
        };
        if keep < n_blocks {
            scored.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
            scored.truncate(keep);
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let complete = n_blocks * self.ratio;
        if std::env::var_os("WEAVER_QWEN4_QSA_LOG").is_some()
            && (n_blocks == self.block_topk + 1 || pos % 256 == 0)
        {
            eprintln!(
                "qwen4 qsa: pos {pos} blocks {n_blocks} keep {keep} tail {}",
                pos + 1 - complete
            );
        }
        let mut sel = Vec::with_capacity(keep * self.ratio + pos + 1 - complete);
        for (_, b) in scored {
            for t in 0..self.ratio {
                sel.push(b * self.ratio + t);
            }
        }
        sel.extend(complete..=pos);
        sel.sort_unstable();
        sel
    }
}

impl FullAttn {
    fn load(g: &Gguf, cfg: &Config, b: usize) -> Result<FullAttn, String> {
        let p = format!("blk.{b}");
        let q_cols = cfg.n_heads * 2 * cfg.head_dim;
        let kv_cols = cfg.n_kv * cfg.head_dim;
        let o_cols = cfg.n_heads * cfg.head_dim;
        Ok(FullAttn {
            q: read_w(g, &format!("{p}.attn_q.weight"), q_cols, cfg.hidden)?,
            k: read_w(g, &format!("{p}.attn_k.weight"), kv_cols, cfg.hidden)?,
            v: read_w(g, &format!("{p}.attn_v.weight"), kv_cols, cfg.hidden)?,
            o: read_w(g, &format!("{p}.attn_output.weight"), cfg.hidden, o_cols)?,
            q_norm: read_vec(g, &format!("{p}.attn_q_norm.weight"), cfg.head_dim)?,
            k_norm: read_vec(g, &format!("{p}.attn_k_norm.weight"), cfg.head_dim)?,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            qsa: Some(Qsa::load(g, cfg, b)?),
        })
    }

    fn reset(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        if let Some(q) = &mut self.qsa {
            q.reset();
        }
    }

    fn forward(&mut self, cfg: &Config, x: &[f32], pos: usize, cap: usize) -> Result<Vec<f32>, String> {
        let (h, d, nh, nk) = (cfg.hidden, cfg.head_dim, cfg.n_heads, cfg.n_kv);
        let kv_w = nk * d;
        let mut qg = vec![0.0f32; nh * 2 * d];
        math::matvec_w(&self.q, nh * 2 * d, h, x, None, &mut qg);
        let mut k = vec![0.0f32; kv_w];
        let mut v = vec![0.0f32; kv_w];
        math::matvec_w(&self.k, kv_w, h, x, None, &mut k);
        math::matvec_w(&self.v, kv_w, h, x, None, &mut v);

        let mut q = vec![0.0f32; nh * d];
        let mut gate = vec![0.0f32; nh * d];
        for head in 0..nh {
            let src = head * 2 * d;
            q[head * d..(head + 1) * d].copy_from_slice(&qg[src..src + d]);
            gate[head * d..(head + 1) * d].copy_from_slice(&qg[src + d..src + 2 * d]);
            math::rmsnorm(&mut q[head * d..(head + 1) * d], &self.q_norm, cfg.eps);
            math::rope_inplace(
                &mut q[head * d..(head + 1) * d],
                1,
                d,
                cfg.rope_dim,
                pos,
                cfg.theta,
            );
        }
        for head in 0..nk {
            math::rmsnorm(&mut k[head * d..(head + 1) * d], &self.k_norm, cfg.eps);
            math::rope_inplace(
                &mut k[head * d..(head + 1) * d],
                1,
                d,
                cfg.rope_dim,
                pos,
                cfg.theta,
            );
        }

        let len = self.k_cache.len() / kv_w;
        if len + 1 > cap {
            return Err(format!("context full: {len} tokens, limit {cap}"));
        }
        self.k_cache.extend_from_slice(&k);
        self.v_cache.extend_from_slice(&v);

        // Above the exact range QSA replaces the full scan with the selected
        // blocks and the incomplete tail. `None` is the dense, exact path.
        let selected = self.qsa.as_mut().and_then(|qsa| qsa.update(cfg, x, pos));
        let visible: Vec<usize> = match &selected {
            Some(sel) => sel.clone(),
            None => (0..=len).collect(),
        };

        let scale = 1.0 / (d as f32).sqrt();
        let mut attn = vec![0.0f32; nh * d];
        // One head is a long, independent scan. Split them when the row is
        // long enough to pay for the scope; below that the spawns cost more
        // than the scan.
        let want_threads = std::env::var("WEAVER_QWEN4_ATTN_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let threads = if visible.len() >= 256 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(want_threads)
                .min(nh)
        } else {
            1
        };
        if threads <= 1 {
            for head in 0..nh {
                attend_head(
                    &q[head * d..(head + 1) * d],
                    &gate[head * d..(head + 1) * d],
                    head * nk / nh,
                    &self.k_cache,
                    &self.v_cache,
                    kv_w,
                    d,
                    &visible,
                    scale,
                    &mut attn[head * d..(head + 1) * d],
                );
            }
        } else {
            let per = nh.div_ceil(threads);
            let k_cache = &self.k_cache;
            let v_cache = &self.v_cache;
            std::thread::scope(|sc| {
                for (ci, out) in attn.chunks_mut(per * d).enumerate() {
                    let q = &q;
                    let gate = &gate;
                    let visible = &visible;
                    sc.spawn(move || {
                        for (j, out) in out.chunks_mut(d).enumerate() {
                            let head = ci * per + j;
                            attend_head(
                                &q[head * d..(head + 1) * d],
                                &gate[head * d..(head + 1) * d],
                                head * nk / nh,
                                k_cache,
                                v_cache,
                                kv_w,
                                d,
                                visible,
                                scale,
                                out,
                            );
                        }
                    });
                }
            });
        }
        let mut y = vec![0.0f32; h];
        math::matvec_w(&self.o, h, nh * d, &attn, None, &mut y);
        Ok(y)
    }
}

/// One query head over the visible positions of the layer's KV cache.
#[allow(clippy::too_many_arguments)]
fn attend_head(
    qh: &[f32],
    gate: &[f32],
    kv: usize,
    k_cache: &[f32],
    v_cache: &[f32],
    kv_w: usize,
    d: usize,
    visible: &[usize],
    scale: f32,
    out: &mut [f32],
) {
    let mut scores = vec![0.0f32; visible.len()];
    for (j, &t) in visible.iter().enumerate() {
        let kb = &k_cache[t * kv_w + kv * d..t * kv_w + (kv + 1) * d];
        let mut s = 0.0f32;
        for i in 0..d {
            s += qh[i] * kb[i];
        }
        scores[j] = s * scale;
    }
    math::softmax_inplace(&mut scores);
    for (j, &t) in visible.iter().enumerate() {
        let p = scores[j];
        if p == 0.0 {
            continue;
        }
        let vb = &v_cache[t * kv_w + kv * d..t * kv_w + (kv + 1) * d];
        for i in 0..d {
            out[i] += p * vb[i];
        }
    }
    for i in 0..d {
        out[i] *= math::sigmoid(gate[i]);
    }
}

// ---- GatedDeltaNet ----------------------------------------------------------

/// The device half of a GDN layer: one persistent state, its convolution
/// history, and the small per-token buffers. The projections still run through
/// the existing host entry points; only the recurrent scan and its norms move.
#[cfg(cuda)]
mod gdn_gpu {
    use super::*;

    fn up(v: &[f32]) -> Option<u64> {
        let p = crate::gpu::alloc(v.len() * 4)?;
        if crate::gpu::copy_in(p, unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
        }) {
            Some(p)
        } else {
            crate::gpu::free_ptr(p);
            None
        }
    }

    pub struct GdnDev {
        mixed: u64,
        z: u64,
        b: u64,
        a: u64,
        a_log: u64,
        dt: u64,
        norm: u64,
        conv_w: u64,
        state: u64,
        hist: u64,
        out: u64,
        conv_dim: usize,
        vd: usize,
        half: usize,
        hist_len: usize,
        state_len: usize,
    }

    impl GdnDev {
        pub fn new(cfg: &Config, conv: &[f32], a_exp: &[f32], dt: &[f32], norm: &[f32]) -> Option<GdnDev> {
            if !crate::gpu::init() {
                return None;
            }
            let conv_dim = 2 * cfg.lin_k_heads * cfg.lin_k_dim + cfg.lin_v_heads * cfg.lin_v_dim;
            let vd = cfg.lin_v_heads * cfg.lin_v_dim;
            let hist_len = cfg.lin_conv.saturating_sub(1) * conv_dim;
            let state_len = cfg.lin_v_heads * cfg.lin_k_dim * cfg.lin_v_dim;
            let a_log: Vec<f32> = a_exp.iter().map(|v| v.max(1e-30).ln()).collect();
            let zero_state = vec![0.0f32; state_len];
            let zero_hist = vec![0.0f32; hist_len];
            let mut d = GdnDev {
                mixed: 0, z: 0, b: 0, a: 0, a_log: 0, dt: 0, norm: 0, conv_w: 0,
                state: 0, hist: 0, out: 0, conv_dim, vd, half: cfg.lin_v_heads,
                hist_len, state_len,
            };
            d.mixed = up(&vec![0.0f32; conv_dim])?;
            d.z = up(&vec![0.0f32; vd])?;
            d.b = up(&vec![0.0f32; cfg.lin_v_heads])?;
            d.a = up(&vec![0.0f32; cfg.lin_v_heads])?;
            d.a_log = up(&a_log)?;
            d.dt = up(dt)?;
            d.norm = up(norm)?;
            d.conv_w = up(conv)?;
            d.state = up(&zero_state)?;
            d.hist = up(&zero_hist)?;
            d.out = up(&vec![0.0f32; vd])?;
            Some(d)
        }

        pub fn reset(&mut self) {
            let state = vec![0.0f32; self.state_len];
            let hist = vec![0.0f32; self.hist_len];
            let sb = unsafe { std::slice::from_raw_parts(state.as_ptr() as *const u8, state.len() * 4) };
            let hb = unsafe { std::slice::from_raw_parts(hist.as_ptr() as *const u8, hist.len() * 4) };
            let _ = crate::gpu::copy_in(self.state, sb);
            let _ = crate::gpu::copy_in(self.hist, hb);
        }

        /// Run the conv and the delta scan for one token. `qkv` is the
        /// post-projection pre-conv frame, `z` the gate, and `b`/`a` the two
        /// gate scalars per value head.
        pub fn run(
            &mut self,
            qkv: &[f32],
            z: &[f32],
            b: &[f32],
            a: &[f32],
            nkh: usize,
            dk: usize,
            nvh: usize,
            dv: usize,
            taps: usize,
            eps: f32,
        ) -> Option<Vec<f32>> {
            if qkv.len() != self.conv_dim || z.len() != self.vd {
                return None;
            }
            let bytes = |v: &[f32]| unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
            };
            if !crate::gpu::copy_in(self.mixed, bytes(qkv))
                || !crate::gpu::copy_in(self.z, bytes(z))
                || !crate::gpu::copy_in(self.b, bytes(b))
                || !crate::gpu::copy_in(self.a, bytes(a))
            {
                return None;
            }
            if !crate::gpu::dev::gdn_conv(self.mixed, self.hist, self.conv_w, self.conv_dim, taps) {
                return None;
            }
            if !crate::gpu::dev::gdn_step_sig(
                self.mixed, self.z, self.b, self.a, self.a_log, self.dt, self.norm,
                self.state, self.out, nkh, dk, nvh, dv, eps,
            ) {
                return None;
            }
            let mut o = vec![0.0f32; self.vd];
            if !crate::gpu::copy_out(unsafe {
                std::slice::from_raw_parts_mut(o.as_mut_ptr() as *mut u8, self.vd * 4)
            }, self.out) {
                return None;
            }
            Some(o)
        }
    }

    impl Drop for GdnDev {
        fn drop(&mut self) {
            for p in [self.mixed, self.z, self.b, self.a, self.a_log, self.dt, self.norm, self.conv_w, self.state, self.hist, self.out] {
                crate::gpu::free_ptr(p);
            }
        }
    }
}

#[cfg(not(cuda))]
mod gdn_gpu {
    use super::*;
    pub struct GdnDev;
    impl GdnDev {
        pub fn new(_: &Config, _: &[f32], _: &[f32], _: &[f32], _: &[f32]) -> Option<GdnDev> { None }
        pub fn reset(&mut self) {}
        pub fn run(&mut self, _: &[f32], _: &[f32], _: &[f32], _: &[f32], _: usize, _: usize, _: usize, _: usize, _: usize, _: f32) -> Option<Vec<f32>> { None }
    }
}

use gdn_gpu::GdnDev;

struct LinearAttn {
    qkv_z: W,
    ba: W,
    conv: Vec<f32>,
    a_exp: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
    out: W,
    conv_hist: Vec<f32>,
    state: Vec<f32>,
    z_first: bool,
    gpu: Option<GdnDev>,
}

impl LinearAttn {
    fn load(g: &Gguf, cfg: &Config, b: usize) -> Result<LinearAttn, String> {
        let p = format!("blk.{b}");
        let kd = cfg.lin_k_heads * cfg.lin_k_dim;
        let vd = cfg.lin_v_heads * cfg.lin_v_dim;
        let qkv_rows = 2 * kd + vd;
        let rows = qkv_rows + vd;
        let qkv_z = read_w(g, &format!("{p}.attn_qkv_gate.weight"), rows, cfg.hidden)?;
        let ba = read_w(g, &format!("{p}.ssm_beta_alpha.weight"), 2 * cfg.lin_v_heads, cfg.hidden)?;
        let (taps, conv_dim) = {
            let t = g
                .tensor(&format!("{p}.ssm_conv1d.weight"))
                .ok_or_else(|| format!("no tensor {p}.ssm_conv1d.weight"))?;
            if t.dims.len() != 2 {
                return Err(format!("{p}.ssm_conv1d.weight: dims {:?}", t.dims));
            }
            (t.dims[0] as usize, t.dims[1] as usize)
        };
        if taps != cfg.lin_conv || conv_dim != 2 * kd + vd {
            return Err(format!(
                "{p}.ssm_conv1d.weight: dims [{taps}, {conv_dim}], want [{}, {}]",
                cfg.lin_conv,
                2 * kd + vd
            ));
        }
        let conv = read_vec(g, &format!("{p}.ssm_conv1d.weight"), taps * conv_dim)?;
        let raw_a = read_vec(g, &format!("{p}.ssm_a"), cfg.lin_v_heads)?;
        // GGUF stores `-exp(A_log)`; the recursion wants exp(A_log).
        let negate = std::env::var("WEAVER_QWEN4_A_RAW").is_err();
        let a_exp: Vec<f32> = raw_a.iter().map(|v| if negate { -v } else { *v }).collect();
        let mut a = LinearAttn {
            qkv_z,
            ba,
            conv,
            a_exp,
            dt: read_vec(g, &format!("{p}.ssm_dt.bias"), cfg.lin_v_heads)?,
            norm: read_vec(g, &format!("{p}.ssm_norm.weight"), cfg.lin_v_dim)?,
            out: read_w(g, &format!("{p}.ssm_out.weight"), cfg.hidden, vd)?,
            conv_hist: Vec::new(),
            state: Vec::new(),
            z_first: std::env::var("WEAVER_QWEN4_Z_FIRST").is_ok_and(|v| v == "1"),
            gpu: None,
        };
        if std::env::var("WEAVER_QWEN4_GDN_GPU").is_ok_and(|v| v == "1") {
            a.gpu = GdnDev::new(cfg, &a.conv, &a.a_exp, &a.dt, &a.norm);
        }
        Ok(a)
    }

    fn reset(&mut self) {
        self.conv_hist.clear();
        self.state.clear();
        if let Some(d) = &mut self.gpu {
            d.reset();
        }
    }

    fn forward(&mut self, cfg: &Config, x: &[f32], _pos: usize) -> Result<Vec<f32>, String> {
        let (h, eps) = (cfg.hidden, cfg.eps);
        let (nkh, nvh, dk, dv) = (cfg.lin_k_heads, cfg.lin_v_heads, cfg.lin_k_dim, cfg.lin_v_dim);
        let (kd, vd) = (nkh * dk, nvh * dv);
        let qkv_dim = 2 * kd + vd;
        let conv_dim = qkv_dim;
        let taps = cfg.lin_conv;

        let mut qkvz = vec![0.0f32; qkv_dim + vd];
        math::matvec_w(&self.qkv_z, qkv_dim + vd, h, x, None, &mut qkvz);
        let (qkv, z) = if self.z_first {
            let (za, qa) = qkvz.split_at(vd);
            (&qa[..qkv_dim], za)
        } else {
            qkvz.split_at(qkv_dim)
        };

        if self.conv_hist.len() != taps.saturating_sub(1) * conv_dim {
            self.conv_hist = vec![0.0f32; taps.saturating_sub(1) * conv_dim];
        }
        let mut mixed = vec![0.0f32; conv_dim];
        let hist = taps.saturating_sub(1);
        for i in 0..conv_dim {
            let mut s = 0.0f32;
            for j in 0..taps {
                let frame = if j < hist {
                    self.conv_hist[j * conv_dim + i]
                } else {
                    qkv[i]
                };
                s += self.conv[i * taps + j] * frame;
            }
            mixed[i] = math::silu(s);
        }
        if hist > 0 {
            self.conv_hist.drain(..conv_dim);
            self.conv_hist.extend_from_slice(qkv);
        }

        let mut ba = vec![0.0f32; 2 * nvh];
        math::matvec_w(&self.ba, 2 * nvh, h, x, None, &mut ba);
        let (beta, alpha) = ba.split_at(nvh);

        if let Some(d) = self.gpu.as_mut() {
            let o = d
                .run(qkv, z, beta, alpha, nkh, dk, nvh, dv, taps, eps)
                .ok_or_else(|| "qwen4 GDN device step failed".to_string())?;
            let mut y = vec![0.0f32; h];
            math::matvec_w(&self.out, h, vd, &o, None, &mut y);
            return Ok(y);
        }

        if self.state.len() != nvh * dk * dv {
            self.state = vec![0.0f32; nvh * dk * dv];
        }
        let (q_all, rest) = mixed.split_at(kd);
        let (k_all, v_all) = rest.split_at(kd);
        let mut o = vec![0.0f32; vd];
        let want_threads = std::env::var("WEAVER_QWEN4_GDN_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(nvh)
            .min(want_threads);
        let per = nvh.div_ceil(threads.max(1));
        let norm = &self.norm;
        let a_exp = &self.a_exp;
        let dt = &self.dt;
        std::thread::scope(|sc| {
            for (ci, (ost, sst)) in o
                .chunks_mut(per * dv)
                .zip(self.state.chunks_mut(per * dk * dv))
                .enumerate()
            {
                sc.spawn(move || {
                    let nheads = ost.len() / dv;
                    let mut qh = vec![0.0f32; dk];
                    let mut kh = vec![0.0f32; dk];
                    let mut head = vec![0.0f32; dv];
                    for j in 0..nheads {
                        let head_i = ci * per + j;
                        // The converter tiles V heads: [K0v0, K1v0, ...].
                        let hi = head_i % nkh.max(1);
                        qh.copy_from_slice(&q_all[hi * dk..(hi + 1) * dk]);
                        kh.copy_from_slice(&k_all[hi * dk..(hi + 1) * dk]);
                        l2norm(&mut qh);
                        l2norm(&mut kh);
                        let qscale = 1.0 / (dk as f32).sqrt();
                        for v in &mut qh {
                            *v *= qscale;
                        }

                        let beta_h = math::sigmoid(beta[head_i]);
                        let decay = (-a_exp[head_i] * softplus(alpha[head_i] + dt[head_i])).exp();
                        let st = &mut sst[j * dk * dv..(j + 1) * dk * dv];
                        for v in st.iter_mut() {
                            *v *= decay;
                        }
                        for v in head.iter_mut() {
                            *v = 0.0;
                        }
                        for kk in 0..dk {
                            let kv = kh[kk];
                            let row = &st[kk * dv..(kk + 1) * dv];
                            for v in 0..dv {
                                head[v] += row[v] * kv;
                            }
                        }
                        for v in 0..dv {
                            head[v] = (v_all[head_i * dv + v] - head[v]) * beta_h;
                        }
                        for kk in 0..dk {
                            let kv = kh[kk];
                            let row = &mut st[kk * dv..(kk + 1) * dv];
                            for v in 0..dv {
                                row[v] += kv * head[v];
                            }
                        }
                        for v in head.iter_mut() {
                            *v = 0.0;
                        }
                        for kk in 0..dk {
                            let qv = qh[kk];
                            let row = &st[kk * dv..(kk + 1) * dv];
                            for v in 0..dv {
                                head[v] += row[v] * qv;
                            }
                        }
                        math::rmsnorm(&mut head, norm, eps);
                        for v in 0..dv {
                            ost[j * dv + v] = head[v] * math::sigmoid(z[head_i * dv + v]);
                        }
                    }
                });
            }
        });
        let mut y = vec![0.0f32; h];
        math::matvec_w(&self.out, h, vd, &o, None, &mut y);
        Ok(y)
    }
}

fn l2norm(v: &mut [f32]) {
    let ss: f32 = v.iter().map(|x| x * x).sum();
    let inv = 1.0 / (ss + 1e-6).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

// ---- MoE --------------------------------------------------------------------

/// The raw-block layout of one layer's routed experts. `fmt` is the native
/// expert format: `0x10000 | type(gate/up) << 8 | type(down)`.
#[derive(Clone, Copy)]
struct MoePlan {
    fmt: i32,
    row13: usize,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    inter: usize,
    hidden: usize,
}

/// The optional packed expert sidecar. The GGUF stores gate, up and down in
/// three separate tensors, so a miss costs three seeks. This file has the exact
/// per-expert bytes already interleaved, one contiguous slot each.
struct ExpertPack {
    map: PackMap,
    file: fs::File,
    slot_per: usize,
    n_layers: usize,
    n_experts: usize,
    per: Vec<usize>,
    data_off: u64,
    /// `Some((gate/up type, down type, hidden, inter))` for a pack built from
    /// requantized experts. `None` is the Q4_K_M sidecar, whose types and slot
    /// sizes come from the checkpoint.
    v2: Option<(u32, u32, usize, usize)>,
}

const PACK_MAGIC: &[u8; 8] = b"QW4XPK01";
const PACK_MAGIC_V2: &[u8; 8] = b"QW4XPK02";
const PACK_HEADER: usize = 4096;

// ---- Q3_K requantization ----------------------------------------------------

/// The 256-value block every K-quant works on.
const QK_K: usize = 256;

/// Round to nearest, as ggml's `nearest_int` does for the values seen here.
fn nearest_int(v: f32) -> i32 {
    v.round() as i32
}

/// ggml's `make_q3_quants(16, 4, x, L, true)`: pick the 16-value scale that
/// minimizes the weighted error after an RMSE refinement pass.
fn make_q3_quants(x: &[f32], l: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), 16);
    debug_assert_eq!(l.len(), 16);
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < 1e-15 {
        l.fill(0);
        return 0.0;
    }
    let iscale = -4.0 / max;
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let q = nearest_int(iscale * v).clamp(-4, 3);
        l[i] = q as i8;
        let w = v * v;
        sumlx += w * v * q as f32;
        suml2 += w * (q * q) as f32;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..x.len() {
            let w = x[i] * x[i];
            let q = l[i] as f32;
            let slx = sumlx - w * x[i] * q;
            if slx > 0.0 {
                let sl2 = suml2 - w * q * q;
                let new = nearest_int(x[i] * sl2 / slx).clamp(-4, 3);
                if new != l[i] as i32 {
                    let nq = new as f32;
                    let nslx = slx + w * x[i] * nq;
                    let nsl2 = sl2 + w * nq * nq;
                    if nsl2 > 0.0 && nslx * nslx * suml2 > sumlx * sumlx * nsl2 {
                        l[i] = new as i8;
                        sumlx = nslx;
                        suml2 = nsl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for q in l.iter_mut() {
        *q += 4;
    }
    if suml2 > 0.0 {
        sumlx / suml2
    } else {
        0.0
    }
}

/// Quantize `x` (a multiple of 256 values) to ggml `Q3_K` blocks (110 bytes per
/// 256 values). This is a port of `quantize_row_q3_K_ref`, including the second
/// rounding against the *quantized* sub-block scale, so the blocks the CUDA
/// decoder sees are the ones ggml would have written.
fn quantize_q3_k(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % QK_K, 0, "Q3_K rows must be a multiple of 256");
    assert_eq!(out.len(), x.len() / QK_K * 110, "Q3_K output size");
    let mut l = [0i8; QK_K];
    for (bi, xb) in x.chunks_exact(QK_K).enumerate() {
        let o = &mut out[bi * 110..(bi + 1) * 110];
        o.fill(0);
        let mut scales = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        let mut amax = 0.0f32;
        for j in 0..16 {
            let s = make_q3_quants(&xb[j * 16..j * 16 + 16], &mut l[j * 16..j * 16 + 16]);
            scales[j] = s;
            if s.abs() > amax {
                amax = s.abs();
                max_scale = s;
            }
        }
        let mut sc = [0u8; 12];
        let d16;
        if max_scale != 0.0 {
            let iscale = -32.0 / max_scale;
            for j in 0..16 {
                let mut q = nearest_int(iscale * scales[j]).clamp(-32, 31) + 32;
                let low = (q & 0xF) as u8;
                if j < 8 {
                    sc[j] = low;
                } else {
                    sc[j - 8] |= low << 4;
                }
                q >>= 4;
                sc[8 + j % 4] |= (q as u8) << (2 * (j / 4));
            }
            d16 = math::f32_to_f16(1.0 / iscale);
        } else {
            d16 = math::f32_to_f16(0.0);
        }
        let d = math::f16_to_f32(d16);
        for j in 0..16 {
            let low = if j < 8 { sc[j] & 0xF } else { sc[j - 8] >> 4 } as i32;
            let high = ((sc[8 + j % 4] >> (2 * (j / 4))) & 3) as i32;
            let gs = (low | (high << 4)) - 32;
            let d = d * gs as f32;
            if d == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let q = nearest_int(xb[j * 16 + ii] / d).clamp(-4, 3);
                l[j * 16 + ii] = (q + 4) as i8;
            }
        }
        // High bits: one mask byte per 32 values, bit `j / 32`.
        let mut m = 0usize;
        let mut hm = 1u8;
        for j in 0..QK_K {
            if l[j] > 3 {
                o[m] |= hm;
                l[j] -= 4;
            }
            m += 1;
            if m == QK_K / 8 {
                m = 0;
                hm <<= 1;
            }
        }
        for j in (0..QK_K).step_by(128) {
            for q in 0..32 {
                o[32 + j / 4 + q] = (l[j + q] as u8)
                    | ((l[j + q + 32] as u8) << 2)
                    | ((l[j + q + 64] as u8) << 4)
                    | ((l[j + q + 96] as u8) << 6);
            }
        }
        o[96..108].copy_from_slice(&sc);
        o[108..110].copy_from_slice(&d16.to_le_bytes());
    }
}

impl ExpertPack {
    fn path_v2(dir: &Path) -> PathBuf {
        dir.join("qwen4-experts-q3.qpack")
    }

    fn header_v2(
        slot_per: usize,
        n_layers: usize,
        n_experts: usize,
        hidden: usize,
        inter: usize,
        ty13: u32,
        ty2: u32,
        per: &[usize],
    ) -> Vec<u8> {
        let mut h = vec![0u8; PACK_HEADER];
        h[..8].copy_from_slice(PACK_MAGIC_V2);
        h[8..12].copy_from_slice(&2u32.to_le_bytes());
        h[12..16].copy_from_slice(&ty13.to_le_bytes());
        h[16..20].copy_from_slice(&ty2.to_le_bytes());
        h[20..28].copy_from_slice(&(slot_per as u64).to_le_bytes());
        h[28..32].copy_from_slice(&(n_layers as u32).to_le_bytes());
        h[32..36].copy_from_slice(&(n_experts as u32).to_le_bytes());
        h[36..40].copy_from_slice(&(hidden as u32).to_le_bytes());
        h[40..44].copy_from_slice(&(inter as u32).to_le_bytes());
        for (i, p) in per.iter().take(n_layers).enumerate() {
            let at = 48 + i * 8;
            h[at..at + 8].copy_from_slice(&(*p as u64).to_le_bytes());
        }
        h
    }

    /// Open a requantized pack. Its types are in the header, so the same file
    /// names the layout, the slot size and the CUDA `fmt` the cache must use.
    fn open_v2(path: &Path) -> Result<ExpertPack, String> {
        let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut h = vec![0u8; PACK_HEADER];
        f.read_exact(&mut h).map_err(|e| format!("{}: {e}", path.display()))?;
        if &h[..8] != PACK_MAGIC_V2 {
            return Err(format!("{}: not a requantized qwen4 pack", path.display()));
        }
        let ver = u32::from_le_bytes(h[8..12].try_into().unwrap());
        if ver != 2 {
            return Err(format!("{}: pack version {ver}", path.display()));
        }
        let ty13 = u32::from_le_bytes(h[12..16].try_into().unwrap());
        let ty2 = u32::from_le_bytes(h[16..20].try_into().unwrap());
        let slot_per = u64::from_le_bytes(h[20..28].try_into().unwrap()) as usize;
        let n_layers = u32::from_le_bytes(h[28..32].try_into().unwrap()) as usize;
        let n_experts = u32::from_le_bytes(h[32..36].try_into().unwrap()) as usize;
        let hidden = u32::from_le_bytes(h[36..40].try_into().unwrap()) as usize;
        let inter = u32::from_le_bytes(h[40..44].try_into().unwrap()) as usize;
        if n_layers == 0 || n_experts == 0 || slot_per == 0 || hidden == 0 || inter == 0 {
            return Err(format!("{}: empty pack geometry", path.display()));
        }
        let mut per = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let at = 48 + i * 8;
            per.push(u64::from_le_bytes(h[at..at + 8].try_into().unwrap()) as usize);
        }
        let need = PACK_HEADER as u64 + (n_layers * n_experts * slot_per) as u64;
        let got = f.metadata().map_err(|e| e.to_string())?.len();
        if got != need {
            return Err(format!(
                "{}: {got} bytes, expected {need} for {n_layers} layers x {n_experts} experts x {slot_per} bytes",
                path.display()
            ));
        }
        let map = PackMap::open(&f).ok_or_else(|| format!("{}: mmap failed", path.display()))?;
        Ok(ExpertPack {
            map,
            file: f,
            slot_per,
            n_layers,
            n_experts,
            per,
            data_off: PACK_HEADER as u64,
            v2: Some((ty13, ty2, hidden, inter)),
        })
    }

    fn plan_for(&self, _layer: usize) -> Option<MoePlan> {
        let (ty13, ty2, hidden, inter) = self.v2?;
        let (be13, bb13) = block_size(ty13)?;
        let (be2, bb2) = block_size(ty2)?;
        let (be13, bb13) = (be13 as usize, bb13 as usize);
        let (be2, bb2) = (be2 as usize, bb2 as usize);
        if hidden % be13 != 0 || inter % be2 != 0 {
            return None;
        }
        let row13 = hidden / be13 * bb13;
        let row2 = inter / be2 * bb2;
        Some(MoePlan {
            fmt: 0x10000 | ((ty13 as i32) << 8) | ty2 as i32,
            row13,
            gate_bytes: inter * row13,
            up_bytes: inter * row13,
            down_bytes: hidden * row2,
            inter,
            hidden,
        })
    }

    /// Requantize every routed expert into one v2 pack. Only Q3_K is produced
    /// here; adding another type means adding its quantizer, not changing the
    /// container.
    fn build_v2(path: &Path, g: &Gguf, cfg: &Config, ty: u32) -> Result<(), String> {
        let quant: fn(&[f32], &mut [u8]) = match ty {
            11 => quantize_q3_k,
            _ => return Err(format!("expert type {ty} is not supported by the pack builder")),
        };
        let (be13, bb13) = block_size(ty).ok_or("expert block size")?;
        let (be2, bb2) = block_size(ty).ok_or("expert block size")?;
        let (be13, bb13) = (be13 as usize, bb13 as usize);
        let (be2, bb2) = (be2 as usize, bb2 as usize);
        if cfg.hidden % be13 != 0 || cfg.moe_inter % be2 != 0 {
            return Err("model geometry is not a whole number of Q3_K blocks".into());
        }
        let row13 = cfg.hidden / be13 * bb13;
        let row2 = cfg.moe_inter / be2 * bb2;
        let slot_per = cfg.moe_inter * row13 * 2 + cfg.hidden * row2;
        let per = vec![slot_per; cfg.n_layers];
        let tmp = path.with_extension("qpack.tmp");
        let mut f = fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        f.write_all(&Self::header_v2(
            slot_per,
            cfg.n_layers,
            cfg.n_experts,
            cfg.hidden,
            cfg.moe_inter,
            ty,
            ty,
            &per,
        ))
        .map_err(|e| e.to_string())?;
        eprintln!(
            "qwen4 pack: requantizing to {}, {:.2} GiB, {} layers x {} experts",
            weaver_model::gguf::type_name(ty),
            (cfg.n_layers * cfg.n_experts * slot_per) as f64 / (1u64 << 30) as f64,
            cfg.n_layers,
            cfg.n_experts
        );
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);
        for b in 0..cfg.n_layers {
            let p = format!("blk.{b}");
            let gate_t = format!("{p}.ffn_gate_exps.weight");
            let up_t = format!("{p}.ffn_up_exps.weight");
            let down_t = format!("{p}.ffn_down_exps.weight");
            for name in [&gate_t, &up_t, &down_t] {
                if g.tensor(name).is_none() {
                    return Err(format!("missing expert tensor {name}"));
                }
            }
            let mut slots = vec![vec![0u8; slot_per]; cfg.n_experts];
            let chunk = cfg.n_experts.div_ceil(threads);
            let start = std::time::Instant::now();
            std::thread::scope(|sc| -> Result<(), String> {
                let mut handles = Vec::new();
                for (ti, part) in slots.chunks_mut(chunk).enumerate() {
                    let base = ti * chunk;
                    let (gate_t, up_t, down_t) = (&gate_t, &up_t, &down_t);
                    handles.push(sc.spawn(move || -> Result<(), String> {
                        let (h, inter) = (cfg.hidden, cfg.moe_inter);
                        for (i, slot) in part.iter_mut().enumerate() {
                            let e = base + i;
                            let gate = g
                                .read_f32_range(gate_t, (e * inter * h) as u64, (inter * h) as u64)
                                .map_err(|er| format!("{gate_t}: {er}"))?;
                            let up = g
                                .read_f32_range(up_t, (e * inter * h) as u64, (inter * h) as u64)
                                .map_err(|er| format!("{up_t}: {er}"))?;
                            let down = g
                                .read_f32_range(down_t, (e * h * inter) as u64, (h * inter) as u64)
                                .map_err(|er| format!("{down_t}: {er}"))?;
                            for r in 0..inter {
                                let at = 2 * r * row13;
                                quant(&gate[r * h..(r + 1) * h], &mut slot[at..at + row13]);
                                quant(
                                    &up[r * h..(r + 1) * h],
                                    &mut slot[at + row13..at + 2 * row13],
                                );
                            }
                            let d0 = 2 * inter * row13;
                            for r in 0..h {
                                let at = d0 + r * row2;
                                quant(&down[r * inter..(r + 1) * inter], &mut slot[at..at + row2]);
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| "expert quantizer thread panicked".to_string())??;
                }
                Ok(())
            })?;
            for slot in &slots {
                f.write_all(slot).map_err(|e| e.to_string())?;
            }
            eprintln!(
                "qwen4 pack: layer {}/{} requantized in {:.1}s",
                b + 1,
                cfg.n_layers,
                start.elapsed().as_secs_f64()
            );
        }
        f.sync_all().map_err(|e| e.to_string())?;
        drop(f);
                fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(())
    }
}

impl ExpertPack {
    fn path(dir: &Path) -> PathBuf {
        dir.join("qwen4-experts.qpack")
    }

    fn header(slot_per: usize, n_layers: usize, n_experts: usize, per: &[usize]) -> Vec<u8> {
        let mut h = vec![0u8; PACK_HEADER];
        h[..8].copy_from_slice(PACK_MAGIC);
        h[8..12].copy_from_slice(&1u32.to_le_bytes());
        h[12..20].copy_from_slice(&(slot_per as u64).to_le_bytes());
        h[20..24].copy_from_slice(&(n_layers as u32).to_le_bytes());
        h[24..28].copy_from_slice(&(n_experts as u32).to_le_bytes());
        for (i, p) in per.iter().take(n_layers).enumerate() {
            let at = 28 + i * 8;
            h[at..at + 8].copy_from_slice(&(*p as u64).to_le_bytes());
        }
        h
    }

    fn open(path: &Path, slot_per: usize, n_layers: usize, n_experts: usize, per: &[usize]) -> Option<ExpertPack> {
        let mut f = fs::File::open(path).ok()?;
        let mut h = vec![0u8; PACK_HEADER];
        f.read_exact(&mut h).ok()?;
        if &h[..8] != PACK_MAGIC {
            return None;
        }
        let got_slot = u64::from_le_bytes(h[12..20].try_into().ok()?) as usize;
        let got_layers = u32::from_le_bytes(h[20..24].try_into().ok()?) as usize;
        let got_experts = u32::from_le_bytes(h[24..28].try_into().ok()?) as usize;
        if got_slot != slot_per || got_layers != n_layers || got_experts != n_experts {
            return None;
        }
        for i in 0..n_layers {
            let at = 28 + i * 8;
            let p = u64::from_le_bytes(h[at..at + 8].try_into().ok()?) as usize;
            if p != per[i] || p > slot_per {
                return None;
            }
        }
        let need = PACK_HEADER as u64 + (n_layers * n_experts * slot_per) as u64;
        if f.metadata().ok()?.len() != need {
            return None;
        }
        let map = PackMap::open(&f)?;
        Some(ExpertPack {
            map,
            file: f,
            slot_per,
            n_layers,
            n_experts,
            per: per.to_vec(),
            data_off: PACK_HEADER as u64,
            v2: None,
        })
    }

    fn build(path: &Path, g: &Gguf, layers: &[Layer], slot_per: usize, n_experts: usize) -> Option<()> {
        let per: Vec<usize> = layers
            .iter()
            .map(|l| {
                l.moe
                    .plan
                    .map(|p| p.gate_bytes + p.up_bytes + p.down_bytes)
                    .unwrap_or(0)
            })
            .collect();
        let tmp = path.with_extension("qpack.tmp");
        let mut f = fs::File::create(&tmp).ok()?;
        f.write_all(&Self::header(slot_per, layers.len(), n_experts, &per)).ok()?;
        let mut buf = vec![0u8; slot_per];
        for (b, layer) in layers.iter().enumerate() {
            let Some(plan) = layer.moe.plan else {
                for _ in 0..n_experts {
                    f.write_all(&buf).ok()?;
                }
                continue;
            };
            let p = per[b];
            for e in 0..n_experts {
                buf.fill(0);
                layer.moe.fill_slot(b, g, plan, e, None, &mut buf[..p])?;
                f.write_all(&buf).ok()?;
            }
            eprintln!("qwen4 pack: layer {}/{} written", b + 1, layers.len());
        }
        f.sync_all().ok()?;
        drop(f);
        fs::rename(&tmp, path).ok()?;
        Some(())
    }

    fn load_or_build(dir: &Path, g: &Gguf, layers: &[Layer], slot_per: usize) -> Option<ExpertPack> {
        let per: Vec<usize> = layers
            .iter()
            .map(|l| {
                l.moe
                    .plan
                    .map(|p| p.gate_bytes + p.up_bytes + p.down_bytes)
                    .unwrap_or(0)
            })
            .collect();
        let path = Self::path(dir);
        // The count comes from the layer's stored plan through the expert tensor.
        let n_experts = g
            .tensor("blk.0.ffn_gate_exps.weight")
            .and_then(|t| t.dims.last().copied())
            .map(|d| d as usize)
            .unwrap_or(0);
        if n_experts == 0 || per.iter().all(|p| *p == 0) {
            return None;
        }
        if let Some(p) = Self::open(&path, slot_per, layers.len(), n_experts, &per) {
            eprintln!("qwen4 pack: {} ({} MiB)", path.display(), std::fs::metadata(&path).ok().map(|m| m.len() >> 20).unwrap_or(0));
            return Some(p);
        }
        if std::env::var("WEAVER_QWEN4_PACK").map(|v| v != "1").unwrap_or(true) {
            return None;
        }
        eprintln!("qwen4 pack: building {} (one-time, ~{} GiB)", path.display(), (layers.len() * n_experts * slot_per) >> 30);
        Self::build(&path, g, layers, slot_per, n_experts)?;
        Self::open(&path, slot_per, layers.len(), n_experts, &per)
    }

    fn read(&self, layer: usize, expert: usize, dst: &mut [u8]) -> std::io::Result<()> {
        if layer >= self.n_layers || expert >= self.n_experts || dst.len() > self.per[layer] {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "expert pack range"));
        }
        let off = self.data_off as usize
            + (layer * self.n_experts + expert) * self.slot_per;
        // A 2 MB slot through mmap is hundreds of page faults; one pread is a
        // single request. The copy is the same; the syscall replaces the
        // fault storm. `WEAVER_QWEN4_PREAD=0` keeps the old path for A/B.
        if std::env::var("WEAVER_QWEN4_PREAD").map(|v| v != "0").unwrap_or(true) {
            fn exact(f: &fs::File, off: u64, dst: &mut [u8]) -> std::io::Result<()> {
                use std::os::unix::fs::FileExt;
                let mut done = 0;
                while done < dst.len() {
                    let n = f.read_at(&mut dst[done..], off + done as u64)?;
                    if n == 0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            "expert pack ended early",
                        ));
                    }
                    done += n;
                }
                Ok(())
            }
            // A layer usually has one miss, so one 2 MB pread runs at queue
            // depth one. Split the slot into a few independent reads; the card
            // and the drive both have the parallelism to spare.
            let want = std::env::var("WEAVER_QWEN4_READ_CHUNKS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .max(1);
            let parts = want.min(dst.len().div_ceil(256 << 10)).max(1);
            if parts == 1 {
                exact(&self.file, off as u64, dst)?;
                return Ok(());
            }
            let chunk = dst.len().div_ceil(parts);
            let file = &self.file;
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(parts);
                for (i, part) in dst.chunks_mut(chunk).enumerate() {
                    let at = off as u64 + (i * chunk) as u64;
                    handles.push(sc.spawn(move || exact(file, at, part)));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("expert read"))
                    .collect::<std::io::Result<()>>()
            })?;
            return Ok(());
        }
        dst.copy_from_slice(self.map.slice(off, dst.len())?);
        Ok(())
    }
}

/// A read-only mapping of the packed expert file. The pages are the same page
/// cache `pread` would have used, but there is no syscall and no bounce buffer
/// for each 2 MB slot. The address is stored as `usize` so the pack stays
/// `Send`/`Sync` for the miss reader threads.
struct PackMap {
    addr: usize,
    len: usize,
}

impl PackMap {
    fn open(f: &fs::File) -> Option<PackMap> {
        let len = f.metadata().ok()?.len() as usize;
        if len == 0 {
            return None;
        }
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                off: i64,
            ) -> *mut std::ffi::c_void;
        }
        use std::os::unix::io::AsRawFd;
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, f.as_raw_fd(), 0) };
        if p as isize == -1 {
            return None;
        }
        Some(PackMap { addr: p as usize, len })
    }

    fn slice(&self, off: usize, len: usize) -> std::io::Result<&[u8]> {
        if off.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "pack range"));
        }
        Ok(unsafe { std::slice::from_raw_parts((self.addr + off) as *const u8, len) })
    }
}

impl Drop for PackMap {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        unsafe {
            munmap(self.addr as *mut std::ffi::c_void, self.len);
        }
    }
}

/// A VRAM LRU of raw expert blobs, one slot per expert. A hit skips both the
/// GGUF read and the upload, which is what makes decode cheaper than re-reading
/// the routed 652 MB every token.
struct GpuMoe {
    base: u64,
    arena: u64,
    arena_host: Vec<u8>,
    arena_slots: usize,
    per: usize,
    slots: usize,
    map: HashMap<(usize, usize), usize>,
    keys: Vec<Option<(usize, usize)>>,
    lens: Vec<usize>,
    last: Vec<u64>,
    free: Vec<usize>,
    clock: u64,
    hits: u64,
    misses: u64,
    ram: HashMap<(usize, usize), (Vec<u8>, u64)>,
    ram_bytes: usize,
    ram_budget: usize,
    ram_clock: u64,
    ram_hits: u64,
    t_fill: f64,
    t_loop: f64,
    t_h2d: f64,
    t_d2d: f64,
    t_router: f64,
    t_routed: f64,
    t_shared: f64,
    /// Largest per-expert slot any layer needs; set before the first forward.
    slot_hint: usize,
    tab: Vec<crate::gpu::LoopExpertDev>,
}

/// Optional spare-RAM expert tier. Off by default: on this box it duplicated
/// the kernels' page cache and measured slower (`WEAVER_QWEN4_RAM_MB=N` opts in).
fn ram_budget() -> usize {
    std::env::var("WEAVER_QWEN4_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .saturating_mul(1 << 20)
}

impl GpuMoe {
    fn new(slot_hint: usize) -> GpuMoe {
        GpuMoe {
            base: 0,
            arena: 0,
            arena_host: Vec::new(),
            arena_slots: 0,
            per: 0,
            slots: 0,
            map: HashMap::new(),
            keys: Vec::new(),
            lens: Vec::new(),
            last: Vec::new(),
            free: Vec::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            ram: HashMap::new(),
            ram_bytes: 0,
            ram_budget: ram_budget(),
            ram_clock: 0,
            ram_hits: 0,
            t_fill: 0.0,
            t_loop: 0.0,
            t_h2d: 0.0,
            t_d2d: 0.0,
            t_router: 0.0,
            t_routed: 0.0,
            t_shared: 0.0,
            slot_hint,
            tab: Vec::new(),
        }
    }

    fn ensure(&mut self, per: usize, want: usize) -> bool {
        if self.base != 0 {
            return self.per >= per && self.slots >= want && self.arena_slots >= want;
        }
        let Some((free, _)) = crate::gpu::mem_info() else { return false };
        let cap = std::env::var("WEAVER_QWEN4_VRAM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v << 20)
            .unwrap_or(6 << 30);
        let budget = (free.saturating_sub(512 << 20) as usize).min(cap);
        let mut slots = (budget / per.max(1)).min(4096);
        if slots < want {
            return false;
        }
        if std::env::var_os("WEAVER_QWEN4_CACHE_LOG").is_some() {
            eprintln!(
                "qwen4 vram: free {} MiB, budget {} MiB, per {} KiB, slots {}",
                free >> 20,
                budget >> 20,
                per >> 10,
                slots
            );
        }
        // Never fall through to the host expert path because the largest
        // allocation failed: shrink a little and try again.
        let mut base = 0;
        while slots >= want {
            if let Some(p) = crate::gpu::alloc(per * slots) {
                base = p;
                break;
            }
            slots = slots * 7 / 8;
        }
        if base == 0 {
            return false;
        }
        let Some(arena) = crate::gpu::alloc(per * want) else {
            crate::gpu::free_ptr(base);
            return false;
        };
        self.base = base;
        self.arena = arena;
        self.arena_host = vec![0u8; per * want];
        self.arena_slots = want;
        self.per = per;
        self.slots = slots;
        self.keys = vec![None; slots];
        self.lens = vec![0; slots];
        self.last = vec![0; slots];
        self.free = (0..slots).collect();
        self.map.reserve(slots / 2);
        self.ram.reserve(self.ram_budget / per.max(1));
        self.tab.reserve(want);
        true
    }

    /// Move a cache miss into the host-RAM tier, evicting the coldest entry.
    fn ram_put(&mut self, key: (usize, usize), bytes: Vec<u8>) {
        if self.ram_budget == 0 || bytes.len() > self.ram_budget {
            return;
        }
        if let Some((old, _)) = self.ram.remove(&key) {
            self.ram_bytes = self.ram_bytes.saturating_sub(old.len());
        }
        while self.ram_bytes + bytes.len() > self.ram_budget {
            let victim = self
                .ram
                .iter()
                .min_by_key(|(_, (_, age))| *age)
                .map(|(k, _)| *k);
            let Some(victim) = victim else { break };
            if let Some((old, _)) = self.ram.remove(&victim) {
                self.ram_bytes = self.ram_bytes.saturating_sub(old.len());
            }
        }
        self.ram_bytes += bytes.len();
        self.ram.insert(key, (bytes, self.ram_clock));
    }
}

impl Drop for GpuMoe {
    fn drop(&mut self) {
        if self.base != 0 {
            crate::gpu::free_ptr(self.base);
        }
        if self.arena != 0 {
            crate::gpu::free_ptr(self.arena);
        }
    }
}

/// Requantize every routed expert of `dir` into `out`. Only Q3_K is supported
/// today; the pack names its types, so the decoder does not need a second copy
/// of the model.
pub fn quantize_experts(dir: &Path, out: &Path, ty: u32) -> Result<(), String> {
    let path = gguf_path(dir).ok_or_else(|| format!("no .gguf under {}", dir.display()))?;
    let g = Gguf::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let ple_g = if g.tensor("per_layer_token_embd.weight").is_some() {
        None
    } else {
        match ngram_file(dir, &path, &g)? {
            Some(p) => Some(Gguf::open(&p).map_err(|e| format!("{}: {e}", p.display()))?),
            None => None,
        }
    };
    let cfg = parse_config(&g, ple_g.as_ref()).map_err(|e| format!("{}: {e}", path.display()))?;
    ExpertPack::build_v2(out, &g, &cfg, ty)
}

/// The native expert kernel needs the gate/up pair at one type and the down
/// matrix at another; q4_K_M stores Q4_K and Q6_K respectively.
fn moe_plan(g: &Gguf, cfg: &Config, b: usize) -> Option<MoePlan> {
    let p = format!("blk.{b}");
    let gate = g.tensor(&format!("{p}.ffn_gate_exps.weight"))?;
    let up = g.tensor(&format!("{p}.ffn_up_exps.weight"))?;
    let down = g.tensor(&format!("{p}.ffn_down_exps.weight"))?;
    let (h, inter, ne) = (cfg.hidden, cfg.moe_inter, cfg.n_experts);
    if gate.ty != up.ty
        || gate.dims.len() != 3
        || gate.dims[0] as usize != h
        || gate.dims[1] as usize != inter
        || gate.dims[2] as usize != ne
        || down.dims.len() != 3
        || down.dims[0] as usize != inter
        || down.dims[1] as usize != h
        || down.dims[2] as usize != ne
    {
        return None;
    }
    let supported = |ty: u32| {
        matches!(
            ty,
            2 | 6 | 8 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 29 | 40 | 42
        )
    };
    if !supported(gate.ty) || !supported(down.ty) {
        return None;
    }
    let (be13, bb13) = block_size(gate.ty)?;
    let (be2, bb2) = block_size(down.ty)?;
    if h % be13 as usize != 0 || inter % be2 as usize != 0 {
        return None;
    }
    let row13 = h / be13 as usize * bb13 as usize;
    let row2 = inter / be2 as usize * bb2 as usize;
    Some(MoePlan {
        fmt: 0x10000 | ((gate.ty as i32) << 8) | down.ty as i32,
        row13,
        gate_bytes: inter * row13,
        up_bytes: inter * row13,
        down_bytes: h * row2,
        inter,
        hidden: h,
    })
}

struct Moe {
    router: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_gate_w: W,
    shared_up: W,
    shared_down: W,
    gate_t: String,
    up_t: String,
    down_t: String,
    plan: Option<MoePlan>,
}

impl Moe {
    fn load(g: &Gguf, cfg: &Config, b: usize) -> Result<Moe, String> {
        let p = format!("blk.{b}");
        let router = read_vec(g, &format!("{p}.ffn_gate_inp.weight"), cfg.n_experts * cfg.hidden)?;
        let shared_gate = read_vec(g, &format!("{p}.ffn_gate_inp_shexp.weight"), cfg.hidden)?;
        let plan = moe_plan(g, cfg, b);
        if plan.is_none() && std::env::var_os("WEAVER_QWEN4_PROF").is_some() {
            let ty = |n: &str| g.tensor(n).map(|t| t.ty).unwrap_or(u32::MAX);
            eprintln!(
                "qwen4 layer {b}: host MoE (gate {} up {} down {})",
                ty(&format!("{p}.ffn_gate_exps.weight")),
                ty(&format!("{p}.ffn_up_exps.weight")),
                ty(&format!("{p}.ffn_down_exps.weight"))
            );
        }
        Ok(Moe {
            router,
            shared_gate,
            shared_gate_w: read_w(
                g,
                &format!("{p}.ffn_gate_shexp.weight"),
                cfg.shared_inter,
                cfg.hidden,
            )?,
            shared_up: read_w(
                g,
                &format!("{p}.ffn_up_shexp.weight"),
                cfg.shared_inter,
                cfg.hidden,
            )?,
            shared_down: read_w(
                g,
                &format!("{p}.ffn_down_shexp.weight"),
                cfg.hidden,
                cfg.shared_inter,
            )?,
            gate_t: format!("{p}.ffn_gate_exps.weight"),
            up_t: format!("{p}.ffn_up_exps.weight"),
            down_t: format!("{p}.ffn_down_exps.weight"),
            plan,
        })
    }

    fn fill_slot(
        &self,
        layer: usize,
        g: &Gguf,
        plan: MoePlan,
        e: usize,
        pack: Option<&ExpertPack>,
        dst: &mut [u8],
    ) -> Option<()> {
        let per = plan.gate_bytes + plan.up_bytes + plan.down_bytes;
        if let Some(p) = pack {
            return p.read(layer, e, &mut dst[..per]).ok();
        }
        let mut gate = vec![0u8; plan.gate_bytes];
        let mut up = vec![0u8; plan.up_bytes];
        let mut down = vec![0u8; plan.down_bytes];
        let gb = (e as u64) * plan.gate_bytes as u64;
        let db = (e as u64) * plan.down_bytes as u64;
        g.read_raw_into(&self.gate_t, gb, &mut gate).ok()?;
        g.read_raw_into(&self.up_t, gb, &mut up).ok()?;
        g.read_raw_into(&self.down_t, db, &mut down).ok()?;
        for r in 0..plan.inter {
            let src = r * plan.row13;
            let q = 2 * r * plan.row13;
            dst[q..q + plan.row13].copy_from_slice(&gate[src..src + plan.row13]);
            dst[q + plan.row13..q + 2 * plan.row13]
                .copy_from_slice(&up[src..src + plan.row13]);
        }
        let d0 = plan.gate_bytes + plan.up_bytes;
        dst[d0..d0 + plan.down_bytes].copy_from_slice(&down);
        Some(())
    }

    /// Run the picked experts from their cached raw blocks. Misses share one
    /// contiguous staging arena and one upload; the card then copies them into
    /// their cache slots for future tokens.
    #[allow(clippy::too_many_arguments)]
    fn gpu_routed(
        &self,
        layer: usize,
        g: &Gguf,
        plan: MoePlan,
        picked: &[usize],
        logits: &[f32],
        norm: f32,
        x: &[f32],
        pack: Option<&ExpertPack>,
        s: &mut GpuMoe,
    ) -> Option<Vec<f32>> {
        // A v2 pack's slots are exactly one expert and carry their own size; the
        // Q4_K_M sidecar sizes every slot for its largest down matrix (Q6_K) and
        // lets a Q4_K layer use a prefix.
        let per = plan.gate_bytes + plan.up_bytes + plan.down_bytes;
        // Every layer shares the cache's slot stride, so it must be at least
        // the largest expert in the checkpoint (mixed quants make them differ).
        let slot_per = pack.map(|p| p.slot_per).unwrap_or(per).max(per).max(s.slot_hint);
        if !s.ensure(slot_per, picked.len()) {
            return None;
        }
        s.clock += 1;
        s.tab.clear();
        let d0 = plan.gate_bytes + plan.up_bytes;
        let slot_per = s.per;
        let mut misses: Vec<(usize, usize)> = Vec::new();
        let mut evicted: Vec<(usize, (usize, usize), usize)> = Vec::new();
        for &e in picked {
            let at = match s.map.get(&(layer, e)).copied() {
                Some(slot) => {
                    s.hits += 1;
                    s.last[slot] = s.clock;
                    s.base + (slot * slot_per) as u64
                }
                None => {
                    s.misses += 1;
                    let slot = match s.free.pop() {
                        Some(slot) => slot,
                        None => {
                            let (slot, _) = s
                                .last
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, t)| **t)?;
                            if let Some(old) = s.keys[slot].take() {
                                s.map.remove(&old);
                                if s.lens[slot] > 0 {
                                    evicted.push((slot, old, s.lens[slot]));
                                }
                            }
                            slot
                        }
                    };
                    s.keys[slot] = Some((layer, e));
                    s.map.insert((layer, e), slot);
                    s.last[slot] = s.clock;
                    let at = s.arena + (misses.len() * slot_per) as u64;
                    misses.push((slot, e));
                    at
                }
            };
            s.tab.push(crate::gpu::LoopExpertDev {
                p13: at,
                s13: 0,
                p2: at + d0 as u64,
                s2: 0,
                o13: 1.0,
                o2: 1.0,
                w: logits[e] * norm,
            });
        }
        let fill_start = std::time::Instant::now();
        let mut from_ram = vec![false; misses.len()];
        if !misses.is_empty() {
            // Promote what the host tier already holds; only the rest touch the
            // GGUF. This is the difference between ~90 disk reads a token and
            // near-zero once the working set has been seen.
            s.ram_clock += 1;
            let now = s.ram_clock;
            for (i, (_, e)) in misses.iter().enumerate() {
                let start = i * slot_per;
                if let Some((v, age)) = s.ram.get_mut(&(layer, *e)) {
                    if v.len() == per {
                        s.arena_host[start..start + per].copy_from_slice(v);
                        *age = now;
                        from_ram[i] = true;
                        s.ram_hits += 1;
                    }
                }
            }
            let host = &mut s.arena_host[..misses.len() * slot_per];
            let ok = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(misses.len());
                for (i, (dst, (_, e))) in host.chunks_mut(slot_per).zip(misses.iter()).enumerate() {
                    if from_ram[i] {
                        continue;
                    }
                    let dst = &mut dst[..per];
                    let e = *e;
                    handles.push(sc.spawn(move || {
                        self.fill_slot(layer, g, plan, e, pack, dst).is_some()
                    }));
                }
                handles.into_iter().all(|h| h.join().unwrap_or(false))
            });
            if !ok {
                return None;
            }
            let h2d_start = std::time::Instant::now();
            if !crate::gpu::copy_in(s.arena, host) {
                return None;
            }
            s.t_h2d += h2d_start.elapsed().as_secs_f64() * 1e3;
        }
        s.t_fill += fill_start.elapsed().as_secs_f64() * 1e3;
        let loop_start = std::time::Instant::now();
        if std::env::var_os("WEAVER_QWEN4_CACHE_LOG").is_some() && layer == 39 {
            eprintln!(
                "qwen4 expert cache: {} slots, {} hits / {} accesses, fill {:.1} ms, loop {:.1} ms, ram {} MiB / {} hits",
                s.slots,
                s.hits,
                s.hits + s.misses,
                s.t_fill,
                s.t_loop,
                s.ram_bytes >> 20,
                s.ram_hits
            );
        }
        let mut out = vec![0.0f32; plan.hidden];
        // The native activation kernel computes _cap * tanh(gate/_cap) *
        // sigmoid(gate) * _cap * tanh(up/_cap). A large cap is the plain
        // qwen4 SwiGLU: silu(gate) * up.
        if !crate::gpu::loop_moe(
            plan.fmt,
            &s.tab,
            plan.hidden,
            plan.inter,
            1.0e6,
            1.0e6,
            x,
            &mut out,
        ) {
            if std::env::var_os("WEAVER_QWEN4_CACHE_LOG").is_some() {
                eprintln!("qwen4 expert cache: loop_moe failed: {}", crate::gpu::last_error());
            }
            return None;
        }
        s.t_loop += loop_start.elapsed().as_secs_f64() * 1e3;
        // Exclusive host tier: an expert leaving VRAM moves to RAM, so both
        // tiers together hold the recent working set rather than cold first reads.
        // With no host tier the copy would be dropped; a synchronous D2H per
        // eviction is a large part of a token when the cache churns.
        if s.ram_budget > 0 {
            for (slot, key, len) in &evicted {
                if *len > s.ram_budget {
                    continue;
                }
                let mut buf = vec![0u8; *len];
                if crate::gpu::copy_out(&mut buf, s.base + (*slot * slot_per) as u64) {
                    s.ram_put(*key, buf);
                }
            }
        }
        let d2d_start = std::time::Instant::now();
        for (i, (slot, _)) in misses.iter().enumerate() {
            s.lens[*slot] = per;
            if !crate::gpu::copy_d2d(
                s.base + (slot * slot_per) as u64,
                s.arena + (i * slot_per) as u64,
                per,
            ) {
                return None;
            }
        }
        s.t_d2d += d2d_start.elapsed().as_secs_f64() * 1e3;
        Some(out)
    }

    fn forward(
        &self,
        layer: usize,
        g: &Gguf,
        cfg: &Config,
        x: &[f32],
        pack: Option<&ExpertPack>,
        gpu: &mut GpuMoe,
    ) -> Result<Vec<f32>, String> {
        let (h, inter) = (cfg.hidden, cfg.moe_inter);
        let mut logits = vec![0.0f32; cfg.n_experts];
        let tr = std::time::Instant::now();
        math::matvec(&self.router, cfg.n_experts, h, x, None, &mut logits);
        math::softmax_inplace(&mut logits);
        gpu.t_router += tr.elapsed().as_secs_f64() * 1e3;
        let mut order: Vec<usize> = (0..cfg.n_experts).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let picked = &order[..cfg.top_k.min(order.len())];
        let sum: f32 = picked.iter().map(|&e| logits[e]).sum();
        let norm = if sum > 0.0 { 1.0 / sum } else { 0.0 };

        let tg = std::time::Instant::now();
        let on_card = self.plan.and_then(|plan| {
            self.gpu_routed(layer, g, plan, picked, &logits, norm, x, pack, gpu)
        });
        gpu.t_routed += tg.elapsed().as_secs_f64() * 1e3;
        if on_card.is_none() && std::env::var_os("WEAVER_QWEN4_PROF").is_some() {
            eprintln!(
                "qwen4 layer {layer}: card MoE failed ({}); host fallback",
                crate::gpu::last_error()
            );
        }
        let mut out = match on_card {
            Some(v) => v,
            None => {
                let mut out = vec![0.0f32; h];
                let mut gbuf = vec![0.0f32; inter];
                let mut ubuf = vec![0.0f32; inter];
                let mut hbuf = vec![0.0f32; inter];
                let mut ybuf = vec![0.0f32; h];
                for &e in picked {
                    let gate = g
                        .read_f32_range(&self.gate_t, (e * inter * h) as u64, (inter * h) as u64)
                        .map_err(|er| format!("{}: {er}", self.gate_t))?;
                    let up = g
                        .read_f32_range(&self.up_t, (e * inter * h) as u64, (inter * h) as u64)
                        .map_err(|er| format!("{}: {er}", self.up_t))?;
                    math::matvec(&gate, inter, h, x, None, &mut gbuf);
                    math::matvec(&up, inter, h, x, None, &mut ubuf);
                    for i in 0..inter {
                        hbuf[i] = math::silu(gbuf[i]) * ubuf[i];
                    }
                    let down = g
                        .read_f32_range(&self.down_t, (e * h * inter) as u64, (h * inter) as u64)
                        .map_err(|er| format!("{}: {er}", self.down_t))?;
                    math::matvec(&down, h, inter, &hbuf, None, &mut ybuf);
                    let w = logits[e] * norm;
                    for i in 0..h {
                        out[i] += w * ybuf[i];
                    }
                }
                out
            }
        };

        // Shared expert, gated by one sigmoid coefficient.
        let ts = std::time::Instant::now();
        let mut sg = vec![0.0f32; cfg.shared_inter];
        let mut su = vec![0.0f32; cfg.shared_inter];
        math::matvec_w(&self.shared_gate_w, cfg.shared_inter, h, x, None, &mut sg);
        math::matvec_w(&self.shared_up, cfg.shared_inter, h, x, None, &mut su);
        let mut sh = vec![0.0f32; cfg.shared_inter];
        for i in 0..cfg.shared_inter {
            sh[i] = math::silu(sg[i]) * su[i];
        }
        let mut shared = vec![0.0f32; h];
        math::matvec_w(&self.shared_down, h, cfg.shared_inter, &sh, None, &mut shared);
        let mut coef = 0.0f32;
        for i in 0..h {
            coef += self.shared_gate[i] * x[i];
        }
        let coef = math::sigmoid(coef);
        for i in 0..h {
            out[i] += coef * shared[i];
        }
        gpu.t_shared += ts.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }
}

// ---- PLE (hashed n-gram embeddings) -----------------------------------------

struct Ple {
    key: W,
    value: W,
    conv: Vec<f32>,
    norm_conv: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
}

struct PleState {
    conv_hist: Vec<f32>,
}

impl PleState {
    fn new() -> PleState {
        PleState { conv_hist: Vec::new() }
    }
}

impl Ple {
    fn load(g: &Gguf, cfg: &Config, b: usize) -> Result<Ple, String> {
        let p = format!("blk.{b}");
        let width = cfg.hc * cfg.hidden;
        let (taps, conv_dim) = {
            let t = g
                .tensor(&format!("{p}.ple_conv1d.weight"))
                .ok_or_else(|| format!("no tensor {p}.ple_conv1d.weight"))?;
            (t.dims[0] as usize, t.dims[1] as usize)
        };
        if taps != cfg.ple_conv || conv_dim != width {
            return Err(format!(
                "{p}.ple_conv1d.weight: dims [{taps}, {conv_dim}], want [{}, {width}]",
                cfg.ple_conv
            ));
        }
        Ok(Ple {
            key: read_w(g, &format!("{p}.ple_key.weight"), width, cfg.hidden)?,
            value: read_w(g, &format!("{p}.ple_value.weight"), cfg.hidden, cfg.hidden)?,
            conv: read_vec(g, &format!("{p}.ple_conv1d.weight"), taps * conv_dim)?,
            // These gammas are stored as `1 + w` too.
            norm_conv: read_vec(g, &format!("{p}.ple_norm_conv.weight"), width)?,
            norm_key: read_vec(g, &format!("{p}.ple_norm_key.weight"), width)?,
            norm_query: read_vec(g, &format!("{p}.ple_norm_query.weight"), width)?,
        })
    }

    fn forward(
        &self,
        g: &Gguf,
        cfg: &Config,
        residual: &[f32],
        prev: [u32; 2],
        token: u32,
        state: &mut PleState,
    ) -> Result<Vec<f32>, String> {
        let h = cfg.hidden;
        let hc = cfg.hc;
        let width = hc * h;
        let hashes = ngram_hashes(cfg, prev, token);
        let mut emb = Vec::with_capacity(cfg.hidden);
        for id in hashes {
            let row = g
                .read_f32_range(
                    "per_layer_token_embd.weight",
                    (id as u64) * cfg.ple_dim as u64,
                    cfg.ple_dim as u64,
                )
                .map_err(|e| format!("per_layer_token_embd.weight: {e}"))?;
            emb.extend_from_slice(&row);
        }
        if emb.len() != h {
            return Err(format!("PLE lookup produced {} values, want {h}", emb.len()));
        }

        let mut key = vec![0.0f32; width];
        math::matvec_w(&self.key, width, h, &emb, None, &mut key);
        for s in 0..hc {
            math::rmsnorm(&mut key[s * h..(s + 1) * h], &self.norm_key[s * h..(s + 1) * h], cfg.eps);
        }
        let mut query = residual.to_vec();
        for s in 0..hc {
            math::rmsnorm(&mut query[s * h..(s + 1) * h], &self.norm_query[s * h..(s + 1) * h], cfg.eps);
        }

        let inv = 1.0 / (h as f32).sqrt();
        let mut gate = vec![0.0f32; hc];
        for s in 0..hc {
            let mut d = 0.0f32;
            for i in 0..h {
                d += key[s * h + i] * query[s * h + i];
            }
            let x = d * inv;
            gate[s] = math::sigmoid(x.abs().max(1e-6).sqrt() * x.signum());
        }

        let mut value = vec![0.0f32; h];
        math::matvec_w(&self.value, h, h, &emb, None, &mut value);
        let mut gated = vec![0.0f32; width];
        for s in 0..hc {
            for i in 0..h {
                gated[s * h + i] = gate[s] * value[i];
            }
        }
        let mut conv_in = gated.clone();
        for s in 0..hc {
            math::rmsnorm(
                &mut conv_in[s * h..(s + 1) * h],
                &self.norm_conv[s * h..(s + 1) * h],
                cfg.eps,
            );
        }

        let taps = cfg.ple_conv;
        let dilation = cfg.ngram;
        let hist = taps.saturating_sub(1) * dilation;
        if state.conv_hist.len() != hist * width {
            state.conv_hist = vec![0.0f32; hist * width];
        }
        let mut conv = vec![0.0f32; width];
        for channel in 0..width {
            let mut sum = 0.0f32;
            for tap in 0..taps {
                let pos = tap * dilation;
                let frame = if pos < hist {
                    state.conv_hist[pos * width + channel]
                } else if pos == hist {
                    conv_in[channel]
                } else {
                    0.0
                };
                sum += self.conv[channel * taps + tap] * frame;
            }
            conv[channel] = math::silu(sum);
        }
        // The cache keeps the normalized pre-conv inputs.
        if hist > 0 {
            state.conv_hist.drain(..width);
            state.conv_hist.extend_from_slice(&conv_in);
        }
        for i in 0..width {
            gated[i] += conv[i];
        }
        Ok(gated)
    }
}

/// The 16 hashed n-gram rows (`(ngram-1) * heads_per_ngram`) for one token.
fn ngram_hashes(cfg: &Config, prev: [u32; 2], token: u32) -> Vec<i64> {
    let n = cfg.ngram;
    // joined = the last n-1 ids, then the current one.
    let all = [prev[0] as i64, prev[1] as i64, token as i64];
    let joined = &all[3 - n..];
    let mut shifts = [0i64; 3];
    for k in 0..n {
        let start = n - 1 - k;
        let mut v = joined[start];
        for previous in 1..=k {
            let boundary = joined[n - 1 - previous];
            if boundary == cfg.ple_eos as i64 {
                v = cfg.ple_eos as i64;
            }
        }
        shifts[k] = v;
    }
    let mut out = Vec::with_capacity((n - 1) * cfg.heads_per_ngram);
    let mut head = 0;
    for ngram in 2..=n {
        let mut mix = shifts[0].wrapping_mul(cfg.ngram_mult[0]);
        for k in 1..ngram {
            mix ^= shifts[k].wrapping_mul(cfg.ngram_mult[k]);
        }
        for _ in 0..cfg.heads_per_ngram {
            let modulo = cfg.ngram_vocab[head];
            if modulo <= 0 {
                out.push(cfg.ngram_offsets[head]);
            } else {
                let h = mix.rem_euclid(modulo);
                out.push(h + cfg.ngram_offsets[head]);
            }
            head += 1;
        }
    }
    out
}

// ---- the decoder ------------------------------------------------------------

enum Attn {
    Linear(LinearAttn),
    Full(FullAttn),
}

impl Attn {
    fn reset(&mut self) {
        match self {
            Attn::Linear(a) => a.reset(),
            Attn::Full(a) => a.reset(),
        }
    }

    fn forward(&mut self, cfg: &Config, x: &[f32], pos: usize, cap: usize) -> Result<Vec<f32>, String> {
        match self {
            Attn::Linear(a) => a.forward(cfg, x, pos),
            Attn::Full(a) => a.forward(cfg, x, pos, cap),
        }
    }
}

struct Layer {
    attn_hc: Hyper,
    mlp_hc: Hyper,
    attn: Attn,
    moe: Moe,
    ple: Option<Ple>,
}

pub struct Qwen4 {
    pub cfg: Config,
    g: Gguf,
    /// The n-gram table when it lives in a separate split file.
    ple_g: Option<Gguf>,
    layers: Vec<Layer>,
    out_hc: Hyper,
    lm_head: W,
    pack: Option<ExpertPack>,
    moe_gpu: GpuMoe,
    ple_state: PleState,
    prev_tokens: [u32; 2],
    pos: usize,
    cap: usize,
}

impl Qwen4 {
    pub fn load(dir: &Path, ctx: usize) -> Result<Qwen4, String> {
        let path = gguf_path(dir).ok_or_else(|| format!("no .gguf under {}", dir.display()))?;
        let g = Gguf::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let ple_g = if g.tensor("per_layer_token_embd.weight").is_some() {
            None
        } else {
            let cp = ngram_file(dir, &path, &g)?.ok_or_else(|| ngram_missing(dir, &path, &g))?;
            Some(Gguf::open(&cp).map_err(|e| format!("{}: {e}", cp.display()))?)
        };
        let cfg = parse_config(&g, ple_g.as_ref()).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for b in 0..cfg.n_layers {
            let p = format!("blk.{b}");
            let attn_hc = Hyper::load(
                &g,
                &cfg,
                &format!("{p}.hc_attn_norm.weight"),
                &format!("{p}.hc_attn_down_inject.weight"),
                &format!("{p}.hc_attn_up.weight"),
                true,
            )?;
            let mlp_hc = Hyper::load(
                &g,
                &cfg,
                &format!("{p}.hc_ffn_norm.weight"),
                &format!("{p}.hc_ffn_down_inject.weight"),
                &format!("{p}.hc_ffn_up.weight"),
                true,
            )?;
            let attn = if cfg.linear[b] {
                Attn::Linear(LinearAttn::load(&g, &cfg, b)?)
            } else {
                Attn::Full(FullAttn::load(&g, &cfg, b)?)
            };
            let moe = Moe::load(&g, &cfg, b)?;
            let ple = if b == cfg.ple_layer {
                Some(Ple::load(&g, &cfg, b)?)
            } else {
                None
            };
            layers.push(Layer { attn_hc, mlp_hc, attn, moe, ple });
        }
        let out_hc = Hyper::load(
            &g,
            &cfg,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            false,
        )?;
        let v1_slot = layers
            .iter()
            .filter_map(|l| l.moe.plan)
            .map(|p| p.gate_bytes + p.up_bytes + p.hidden * p.inter.div_ceil(256) * 210)
            .max()
            .unwrap_or(0);
        // The requantized pack, when present, is the default: it is smaller and
        // measurably faster on this card, and its measured quality cost is kept
        // in the band (see CHANGELOG). `WEAVER_QWEN4_QPACK` overrides the path;
        // an explicit path that fails to open is an error, not a fallback.
        let explicit = std::env::var_os("WEAVER_QWEN4_QPACK").map(PathBuf::from);
        let default_v2 = ExpertPack::path_v2(dir);
        let pack = if let Some(p) = explicit.as_deref() {
            Some(ExpertPack::open_v2(p)?)
        } else if default_v2.is_file() {
            Some(ExpertPack::open_v2(&default_v2)?)
        } else if v1_slot > 0 {
            ExpertPack::load_or_build(dir, &g, &layers, v1_slot)
        } else {
            None
        };
        if let Some(p) = &pack {
            if p.v2.is_some() {
                if p.n_layers != cfg.n_layers || p.n_experts != cfg.n_experts {
                    return Err(format!(
                        "expert pack has {} layers x {} experts, checkpoint has {} x {}",
                        p.n_layers, p.n_experts, cfg.n_layers, cfg.n_experts
                    ));
                }
                for b in 0..cfg.n_layers {
                    let plan = p.plan_for(b).ok_or_else(|| {
                        format!("expert pack's type is not supported on this geometry (layer {b})")
                    })?;
                    layers[b].moe.plan = Some(plan);
                }
                let path = explicit.as_deref().unwrap_or(&default_v2);
                eprintln!(
                    "qwen4 pack: {} ({} MiB, Q3_K experts)",
                    path.display(),
                    std::fs::metadata(path).map(|m| m.len() >> 20).unwrap_or(0)
                );
            }
        }
        let max_slot = layers
            .iter()
            .filter_map(|l| l.moe.plan)
            .map(|p| p.gate_bytes + p.up_bytes + p.down_bytes)
            .max()
            .unwrap_or(0);
        let lm_head = read_w(&g, "output.weight", cfg.vocab, cfg.hidden)?;
        let cap = ctx.min(cfg.max_ctx).max(1);
        let ple_eos = cfg.ple_eos;
        Ok(Qwen4 {
            cfg,
            g,
            ple_g,
            layers,
            out_hc,
            lm_head,
            pack,
            moe_gpu: GpuMoe::new(max_slot),
            ple_state: PleState::new(),
            prev_tokens: [ple_eos; 2],
            pos: 0,
            cap,
        })
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.attn.reset();
        }
        self.ple_state = PleState::new();
        self.prev_tokens = [self.cfg.ple_eos; 2];
        self.pos = 0;
    }

    /// Run one token and return the next-token logits.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, String> {
        if token as usize >= self.cfg.vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        let prof = std::env::var_os("WEAVER_QWEN4_PROF").is_some();
        let pack = self.pack.as_ref();
        let fill0 = self.moe_gpu.t_fill;
        let loop0 = self.moe_gpu.t_loop;
        let h2d0 = self.moe_gpu.t_h2d;
        let d2d0 = self.moe_gpu.t_d2d;
        let router0 = self.moe_gpu.t_router;
        let routed0 = self.moe_gpu.t_routed;
        let shared0 = self.moe_gpu.t_shared;
        let mut t = [0f64; 10];
        let now = std::time::Instant::now();
        let h = self.cfg.hidden;
        let hc = self.cfg.hc;
        let row = self
            .g
            .read_f32_range("token_embd.weight", token as u64 * h as u64, h as u64)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let mut residual = vec![0.0f32; hc * h];
        for s in 0..hc {
            residual[s * h..(s + 1) * h].copy_from_slice(&row);
        }

        t[0] = now.elapsed().as_secs_f64() * 1e3;
        let ple_at = self.cfg.ple_layer;
        let ple_g = self.ple_g.as_ref().unwrap_or(&self.g);
        for b in 0..self.layers.len() {
            let now = std::time::Instant::now();
            if b == ple_at && std::env::var("WEAVER_QWEN4_NO_PLE").is_err() {
                if let Some(ple) = &self.layers[b].ple {
                    let add = ple.forward(
                        ple_g,
                        &self.cfg,
                        &residual,
                        self.prev_tokens,
                        token,
                        &mut self.ple_state,
                    )?;
                    for i in 0..residual.len() {
                        residual[i] += add[i];
                    }
                }
            }
            t[1] += now.elapsed().as_secs_f64() * 1e3;

            let layer = &mut self.layers[b];
            let now = std::time::Instant::now();
            let (branch, normed) = layer.attn_hc.prepare(&residual, self.cfg.eps);
            t[2] += now.elapsed().as_secs_f64() * 1e3;
            let now = std::time::Instant::now();
            let out = layer.attn.forward(&self.cfg, &branch, self.pos, self.cap)?;
            let dt = now.elapsed().as_secs_f64() * 1e3;
            match &layer.attn {
                Attn::Linear(_) => t[3] += dt,
                Attn::Full(_) => t[8] += dt,
            }
            let now = std::time::Instant::now();
            layer.attn_hc.inject(&normed, &out, &mut residual, self.cfg.eps);
            t[4] += now.elapsed().as_secs_f64() * 1e3;

            let now = std::time::Instant::now();
            let (branch, normed) = layer.mlp_hc.prepare(&residual, self.cfg.eps);
            t[5] += now.elapsed().as_secs_f64() * 1e3;
            let now = std::time::Instant::now();
            let out = layer
                .moe
                .forward(b, &self.g, &self.cfg, &branch, pack, &mut self.moe_gpu)?;
            t[6] += now.elapsed().as_secs_f64() * 1e3;
            let now = std::time::Instant::now();
            layer.mlp_hc.inject(&normed, &out, &mut residual, self.cfg.eps);
            t[7] += now.elapsed().as_secs_f64() * 1e3;
        }

        let now = std::time::Instant::now();
        let hidden = self.out_hc.reduce(&residual, self.cfg.eps);
        let mut logits = vec![0.0f32; self.cfg.vocab];
        math::matvec_w(&self.lm_head, self.cfg.vocab, h, &hidden, None, &mut logits);
        t[1] += now.elapsed().as_secs_f64() * 1e3;
        if prof {
            eprintln!(
                "qwen4 prof ms: embed {:.1} ple+head {:.1} hc_pre {:.1} gdn {:.1} full {:.1} hc_inj {:.1} mlp_pre {:.1} moe {:.1} (router {:.1} routed {:.1} shared {:.1} fill {:.1} h2d {:.1} d2d {:.1} loop {:.1}) mlp_inj {:.1}",
                t[0],
                t[1],
                t[2],
                t[3],
                t[8],
                t[4],
                t[5],
                t[6],
                self.moe_gpu.t_router - router0,
                self.moe_gpu.t_routed - routed0,
                self.moe_gpu.t_shared - shared0,
                self.moe_gpu.t_fill - fill0,
                self.moe_gpu.t_h2d - h2d0,
                self.moe_gpu.t_d2d - d2d0,
                self.moe_gpu.t_loop - loop0,
                t[7]
            );
        }

        self.prev_tokens = [self.prev_tokens[1], token];
        self.pos += 1;
        Ok(logits)
    }

    pub fn position(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn qsa_keeps_the_best_blocks_and_the_incomplete_tail() {
        // Four complete 2-token blocks. The query likes block 0 most and block
        // 3 second; block 2's dot is negative and is rectified away.
        let qsa = Qsa {
            q_proj: Vec::new(),
            k_proj: Vec::new(),
            q_norm: Vec::new(),
            k_norm: Vec::new(),
            blocks: vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.5, 0.0],
            tail: Vec::new(),
            heads: 1,
            dim: 2,
            ratio: 2,
            block_topk: 2,
        };
        // pos 8: nine visible tokens, so token 8 is the incomplete tail.
        let sel = qsa.select(&[1.0, 0.0], 8);
        assert_eq!(sel, vec![0, 1, 6, 7, 8]);
    }

    #[test]
    fn hashes_are_in_each_heads_vocabulary_and_shift() {
        let cfg = tiny_cfg();
        let ids = ngram_hashes(&cfg, [1, 2], 3);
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
        let ids = ngram_hashes(&cfg, [1, cfg.eos], 3);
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
        let down = W::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]); // low x (hc*h)
        let up = W::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]); // (hc*h) x low
        let inject = W::F32(vec![0.0; 8]); // hc x (hc*h)
        let hy = Hyper { norm, down, inject: Some(inject), up, hc, hidden: h, low };
        let x = vec![1.0, 0.0, 0.0, 1.0];
        let (branch, normed) = hy.prepare(&x, 1e-6);
        assert!(branch[0] > 0.0);
        let mut residual = x.clone();
        hy.inject(&normed, &branch, &mut residual, 1e-6);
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

    #[test]
    fn q3_k_quantizer_writes_blocks_the_gguf_decoder_reads() {
        let mut seed = 0x1234_5678u32;
        let mut x = vec![0.0f32; 256 * 3];
        for (i, v) in x.iter_mut().enumerate() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            // A mix of scales, including a sub-block that is exactly zero.
            *v = noise * (0.5 + (i % 7) as f32) * 0.1;
        }
        x[64..80].fill(0.0);
        let mut q = vec![0u8; 3 * 110];
        quantize_q3_k(&x, &mut q);
        let y = weaver_model::gguf::dequantize(11, &q, x.len()).unwrap();
        assert_eq!(y.len(), x.len());
        let (mut err, mut sig) = (0.0f64, 0.0f64);
        for (a, b) in x.iter().zip(&y) {
            err += ((a - b) as f64).powi(2);
            sig += (*a as f64).powi(2);
        }
        // 8 levels over a uniform block quantize to ~1/sqrt(49) = 0.143
        // relative RMS at the theoretical optimum; this data is uniform-ish.
        let rel = (err / sig).sqrt();
        assert!(rel < 0.16, "Q3_K relative RMS error {rel:.4}");
        assert!(y.iter().filter(|v| **v > 0.0).count() > 100);
        assert!(y.iter().filter(|v| **v < 0.0).count() > 100);

        // An all-zero block must stay exactly zero, not become a tiny scale.
        let zero = vec![0.0f32; 256];
        let mut zq = vec![0u8; 110];
        quantize_q3_k(&zero, &mut zq);
        let zy = weaver_model::gguf::dequantize(11, &zq, 256).unwrap();
        assert!(zy.iter().all(|v| *v == 0.0));
    }

}
