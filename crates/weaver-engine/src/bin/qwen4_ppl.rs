//! Perplexity of a qwen4exp checkpoint on a fixed text, through this decoder.
//!
//! This is the quality half of an expert-requantization A/B: the same text and
//! the same tokenizer, run once against the checkpoint's Q4_K/Q6_K experts and
//! once against a requantized pack. The corpus is a plain text file; the first
//! `--tokens` ids (plus the one needed to score the last prediction) are used,
//! so both arms score exactly the same tokens.
//!
//! `--save-argmax` / `--ref-argmax` additionally compare next-token choices:
//! perplexity can hide a model that is confidently wrong in a different way,
//! and top-1 agreement is the blunt check for that.

use std::io::Write;
use std::path::PathBuf;

use weaver_engine::qwen4::Qwen4;
use weaver_engine::tokenizer::Tokenizer;

fn logprob(logits: &[f32], target: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| ((v - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    logits[target as usize] as f64 - lse
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!(
            "usage: qwen4_ppl <model dir> <corpus.txt> [--tokens N] [--save-argmax FILE] [--ref-argmax FILE]"
        );
        std::process::exit(2);
    }
    let dir = PathBuf::from(args.remove(0));
    let corpus = PathBuf::from(args.remove(0));
    let mut tokens = 512usize;
    let mut save: Option<PathBuf> = None;
    let mut reference: Option<PathBuf> = None;
    // `--engine general`: run the checkpoint on the general engine (blocks from
    // its description, experts read from the GGUF) instead of qwen4.rs.
    let mut general = false;
    // `--skip N`: score only predictions from position N on (bench_a2 scores
    // its decode tokens after an N-token prompt).
    let mut skip = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" => {
                i += 1;
                tokens = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(512);
            }
            "--save-argmax" => {
                i += 1;
                save = args.get(i).map(PathBuf::from);
            }
            "--ref-argmax" => {
                i += 1;
                reference = args.get(i).map(PathBuf::from);
            }
            "--skip" => {
                i += 1;
                skip = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            "--engine" => {
                i += 1;
                general = args.get(i).map(|v| v == "general").unwrap_or(false);
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let n = tokens.max(2);
    let text = std::fs::read_to_string(&corpus).unwrap_or_else(|e| {
        eprintln!("{}: {e}", corpus.display());
        std::process::exit(1);
    });
    let tk = Tokenizer::open(&dir).unwrap_or_else(|e| {
        eprintln!("tokenizer: {e}");
        std::process::exit(1);
    });
    let ids = tk.encode(&text);
    if ids.len() < n + 1 {
        eprintln!(
            "{}: {} tokens, need {} (the text is too short; add --tokens or a longer corpus)",
            corpus.display(),
            ids.len(),
            n + 1
        );
        std::process::exit(1);
    }
    let ids = &ids[..n + 1];
    let mut model: Box<dyn FnMut(u32) -> Result<Vec<f32>, String>> = if general {
        let loaded = weaver_engine::model::Model::load_dense(&dir).unwrap_or_else(|e| {
            eprintln!("load {}: {e}", dir.display());
            std::process::exit(1);
        });
        let mut m = loaded.model;
        let (h, inter) = (m.cfg.hidden, m.cfg.moe_intermediate);
        let mut ex = weaver_engine::expert::ShardExperts::open(&dir, h, inter, 64).unwrap_or_else(|e| {
            eprintln!("experts {}: {e}", dir.display());
            std::process::exit(1);
        });
        Box::new(move |t: u32| Ok(m.forward(&[t], &mut ex)))
    } else {
        let mut q = Qwen4::load(&dir, n + 1).unwrap_or_else(|e| {
            eprintln!("load {}: {e}", dir.display());
            std::process::exit(1);
        });
        Box::new(move |t: u32| q.forward(t))
    };
    let mut sum = 0.0f64;
    let mut picks = Vec::with_capacity(n);
    let started = std::time::Instant::now();
    for (at, pair) in ids.windows(2).enumerate() {
        let logits = model(pair[0]).unwrap_or_else(|e| {
            eprintln!("forward at {at}: {e}");
            std::process::exit(1);
        });
        let target = pair[1];
        let lp = logprob(&logits, target);
        if !lp.is_finite() {
            eprintln!("non-finite logprob at {at} (target {target})");
            std::process::exit(1);
        }
        if at >= skip {
            sum += -lp;
        }
        picks.push(argmax(&logits));
        if (at + 1) % 128 == 0 {
            eprintln!("  {}/{} tokens", at + 1, n);
        }
    }
    let n = n - skip.min(n.saturating_sub(1));
    let ppl = (sum / n as f64).exp();
    let secs = started.elapsed().as_secs_f64();
    println!(
        "ppl {ppl:.6}  mean_nll {:.8}  tokens {n}  {:.1} tok/s",
        sum / n as f64,
        n as f64 / secs
    );
    if let Some(path) = save {
        let mut out = Vec::with_capacity(picks.len() * 4);
        for p in &picks {
            out.extend_from_slice(&p.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&path, &out) {
            eprintln!("{}: {e}", path.display());
            std::process::exit(1);
        }
        eprintln!("argmax: {} picks -> {}", picks.len(), path.display());
    }
    if let Some(path) = reference {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            eprintln!("{}: {e}", path.display());
            std::process::exit(1);
        });
        let refs: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if refs.len() != picks.len() {
            eprintln!(
                "reference has {} picks, this run has {}; use the same --tokens",
                refs.len(),
                picks.len()
            );
            std::process::exit(1);
        }
        let same = refs.iter().zip(&picks).filter(|(a, b)| a == b).count();
        println!(
            "top1_agree {same}/{} ({:.2}%)",
            picks.len(),
            100.0 * same as f64 / picks.len() as f64
        );
        let mut f = std::fs::File::create(path.with_extension("txt"));
        if let Ok(f) = f.as_mut() {
            let _ = writeln!(
                f,
                "top1_agree {same}/{} ({:.2}%)",
                picks.len(),
                100.0 * same as f64 / picks.len() as f64
            );
        }
    }
}
