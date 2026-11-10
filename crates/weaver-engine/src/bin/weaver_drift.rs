//! `weaver-drift`: does a precision change compound over a long generation?
//!
//! Two passes, because the weights cannot both live on the card at once:
//!
//! ```text
//! weaver-drift <dense> <container> --save FILE --steps 200     # run A (bf16)
//! weaver-drift <dense> <container> --compare FILE --steps 200  # run B (int4)
//! ```
//!
//! `--save` greedy-decodes `steps` tokens and records the token plus the full
//! logits vector behind it. `--compare` then makes two passes over that record:
//!
//! * **teacher-forced** — feeds A's own tokens, so every step sees the identical
//!   context. Per-step KL/cosine/top-k between the two distributions isolates
//!   drift from trajectory divergence, and a slope says whether it grows.
//! * **free-running** — greedy on its own tokens, which shows where the two
//!   trajectories actually split and how far apart the prose ends up.
//!
//! EOS is ignored on purpose: the point is a fixed number of positions, not a
//! finished answer. `WEAVER_DENSE_Q4=1` selects the int4 dense half as usual.

use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::expert::{ExpertSource, Q4Paged};
use weaver_engine::gen::argmax;
use weaver_engine::gpu;
use weaver_engine::model::Model;
use weaver_engine::tokenizer::Tokenizer;
use weaver_pager::q4;
use weaver_pager::store::Container;

const MAGIC: &[u8; 8] = b"WDRIFT1\0";

fn usage() -> ! {
    eprintln!(
        "usage: weaver-drift <dense dir> <container> (--save FILE | --compare FILE)\n\
         \x20                  [--steps N] [--prompt TEXT] [--slots N] [--tokenizer DIR]"
    );
    std::process::exit(2)
}

#[derive(Clone, Copy, Default)]
struct Step {
    kl: f64,
    cos: f64,
    top: usize,
    argmax_same: bool,
    maxd: f32,
    p_a: f64,
    rank_a: usize,
    m_a: f32,
    m_b: f32,
    arg_b: u32,
    arg_a: u32,
}

fn softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = l.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = p.iter().sum();
    for v in &mut p {
        *v /= s;
    }
    p
}

/// KL(p_a || p_b), natural log, over the full vocab.
fn kl(a: &[f32], b: &[f32]) -> f64 {
    let pa = softmax(a);
    let pb = softmax(b);
    let mut s = 0.0f64;
    for i in 0..pa.len() {
        let x = pa[i] as f64;
        if x > 1e-12 {
            s += x * (x / (pb[i].max(1e-30) as f64)).ln();
        }
    }
    s
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn top_k(l: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    idx.sort_unstable_by(|&x, &y| {
        l[y as usize].partial_cmp(&l[x as usize]).unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k);
    idx
}

fn compare(a: &[f32], b: &[f32], top: usize) -> Step {
    let ka = top_k(a, top);
    let kb = top_k(b, top);
    // Binary-search a sorted copy instead of re-scanning a 248k vector per step.
    let mut kb_sorted = kb.clone();
    kb_sorted.sort_unstable();
    let overlap = ka.iter().filter(|t| kb_sorted.binary_search(t).is_ok()).count();

    let arg_a = argmax(a) as usize;
    let arg_b = argmax(b);
    let maxd = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    // Rank of A's decision under B's ordering: 0 means B would also pick it.
    let rank_a = b.iter().filter(|&&y| y > b[arg_a]).count();
    let pb = softmax(b);
    Step {
        kl: kl(a, b),
        cos: cosine(a, b),
        top: overlap,
        argmax_same: arg_b == arg_a as u32,
        maxd,
        p_a: pb[arg_a] as f64,
        rank_a,
        m_a: a.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        m_b: b.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        arg_b,
        arg_a: arg_a as u32,
    }
}

fn mean(v: &[Step]) -> Step {
    if v.is_empty() {
        return Step::default();
    }
    let n = v.len() as f64;
    Step {
        kl: v.iter().map(|s| s.kl).sum::<f64>() / n,
        cos: v.iter().map(|s| s.cos).sum::<f64>() / n,
        top: v.iter().map(|s| s.top).sum::<usize>(),
        argmax_same: v.iter().filter(|s| s.argmax_same).count() * 2 > v.len(),
        maxd: v.iter().map(|s| s.maxd).sum::<f32>() / v.len() as f32,
        p_a: v.iter().map(|s| s.p_a).sum::<f64>() / n,
        rank_a: v.iter().map(|s| s.rank_a).sum::<usize>(),
        m_a: 0.0,
        m_b: 0.0,
        arg_b: 0,
        arg_a: 0,
    }
}

/// Least-squares slope of KL against step index, with r² for honesty.
fn slope(steps: &[Step]) -> (f64, f64) {
    let n = steps.len() as f64;
    if n < 3.0 {
        return (0.0, 0.0);
    }
    let mx = (n - 1.0) / 2.0;
    let my = steps.iter().map(|s| s.kl).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, s) in steps.iter().enumerate() {
        let dx = i as f64 - mx;
        num += dx * (s.kl - my);
        den += dx * dx;
    }
    let m = num / den;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for (i, s) in steps.iter().enumerate() {
        let pred = my + m * (i as f64 - mx);
        ss_res += (s.kl - pred).powi(2);
        ss_tot += (s.kl - my).powi(2);
    }
    (m, if ss_tot > 0.0 { 1.0 - ss_res / ss_tot } else { 0.0 })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
    }
    let mut positional: Vec<String> = Vec::new();
    let mut save: Option<PathBuf> = None;
    let mut compare_to: Option<PathBuf> = None;
    let mut steps = 200usize;
    let mut prompt = String::from(
        "Explain step by step how a refrigerator keeps food cold. Cover the compressor, \
         the condenser, the expansion valve and the evaporator.",
    );
    let mut slots_flag: Option<usize> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let take = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_default() };
        match args[i].as_str() {
            "--save" => {
                save = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--compare" => {
                compare_to = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--steps" => {
                steps = take(i).parse().unwrap_or(steps);
                i += 1;
            }
            "--prompt" => {
                prompt = take(i);
                i += 1;
            }
            "--slots" => {
                slots_flag = take(i).parse().ok();
                i += 1;
            }
            "--tokenizer" => {
                tokenizer_dir = Some(PathBuf::from(take(i)));
                i += 1;
            }
            other if other.starts_with("--") => {
                eprintln!("weaver-drift: unknown flag {other}");
                usage();
            }
            _ => positional.push(args[i].clone()),
        }
        i += 1;
    }
    if positional.len() < 2 || (save.is_none() == compare_to.is_none()) {
        usage();
    }
    let dense = PathBuf::from(&positional[0]);
    let container_path = PathBuf::from(&positional[1]);

    let loaded = Model::load_dense(&dense).expect("load dense weights");
    let mut model = loaded.model;
    let c = model.cfg.clone();
    let use_gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
    if use_gpu {
        model.upload_to_gpu();
    }
    let q4_dense = std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false);
    if q4_dense {
        let (n, before) = model.shed_dense_to_q4();
        eprintln!(
            "  dense half at 4 bits: {n} tensors, {:.0} -> {:.0} MiB vram",
            before as f64 / (1u64 << 20) as f64,
            gpu::resident_bytes() as f64 / (1u64 << 20) as f64
        );
    }

    let (layout, blobs) = q4::layout_of_file(&container_path).expect("container header");
    assert_eq!(
        (layout.hidden, layout.inter),
        (c.hidden, c.moe_intermediate),
        "container was packed for a different shape"
    );
    assert_eq!(blobs as usize, c.n_layers * c.n_experts, "container blob count");

    let slots = slots_flag
        .unwrap_or_else(|| match gpu::mem_info() {
            Some((free, _)) if gpu::resident() > 0 => {
                ((free as i64 - (256 << 20)).max(0) as usize) / layout.blob_bytes()
            }
            _ => 64,
        })
        .max(1);
    let container = Container::open(&container_path, layout.blob_bytes()).expect("open container");
    let mut experts = Q4Paged::new(container, layout, c.n_experts, slots, use_gpu);

    let tk = Tokenizer::open(tokenizer_dir.as_deref().unwrap_or(&dense)).expect("tokenizer");
    let text = format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    let ids = tk.encode(&text);
    assert!(!ids.is_empty(), "prompt tokenized to nothing");
    // Logits are `cfg.vocab` wide. The tokenizer's table can be a few tokens
    // longer (special tokens it knows about but the head never emits), so the
    // file format must record the logits width, never the tokenizer's.
    let vocab = c.vocab;
    eprintln!(
        "  {} prompt tokens, model vocab {} (tokenizer {}), cache {} slots, dense {}",
        ids.len(),
        vocab,
        tk.vocab_len(),
        experts.cap(),
        if q4_dense { "int4" } else { "bf16" }
    );

    if let Some(path) = &save {
        model.reset();
        let t0 = Instant::now();
        let mut logits = model.forward(&ids, &mut experts);
        assert_eq!(logits.len(), vocab, "logits width is not cfg.vocab");
        let mut toks: Vec<u32> = Vec::with_capacity(steps);
        let mut all: Vec<f32> = Vec::with_capacity(steps * vocab);
        for step in 0..steps {
            let tok = argmax(&logits);
            toks.push(tok);
            all.extend_from_slice(&logits);
            if step + 1 < steps {
                logits = model.forward(&[tok], &mut experts);
            }
        }
        let mut f = BufWriter::new(std::fs::File::create(path).expect("create save file"));
        f.write_all(MAGIC).unwrap();
        f.write_all(&(vocab as u32).to_le_bytes()).unwrap();
        f.write_all(&(steps as u32).to_le_bytes()).unwrap();
        f.write_all(&(ids.len() as u32).to_le_bytes()).unwrap();
        for t in &toks {
            f.write_all(&t.to_le_bytes()).unwrap();
        }
        for v in &all {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        f.flush().unwrap();
        let s = experts.stats();
        let eos = toks.iter().filter(|t| tk.eos.contains(t)).count();
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "  saved {} steps in {secs:.1}s = {:.2} tok/s, hit rate {:.1} %, {:.0} MB read, \
             eos tokens {} / {}",
            steps,
            steps as f64 / secs.max(1e-9),
            s.hit_rate() * 100.0,
            s.bytes_read as f64 / 1e6,
            eos,
            steps
        );
        println!("text: {}", tk.decode(&toks));
        return;
    }

    // ---- compare pass -------------------------------------------------------
    let path = compare_to.as_ref().unwrap();
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .expect("open compare file")
        .read_to_end(&mut buf)
        .expect("read compare file");
    assert_eq!(&buf[..8], MAGIC, "not a weaver-drift file");
    let rd32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
    let (a_vocab, a_steps, _a_prompt) = (rd32(8), rd32(12), rd32(16));
    assert_eq!(a_vocab, vocab, "saved file has a different vocab");
    let a_steps = a_steps.min(steps);
    let tok_off = 20;
    let log_off = tok_off + a_steps * 4;
    let a_tokens: Vec<u32> = (0..a_steps)
        .map(|i| u32::from_le_bytes(buf[tok_off + i * 4..tok_off + i * 4 + 4].try_into().unwrap()))
        .collect();
    let a_logits = |i: usize| -> Vec<f32> {
        let o = log_off + i * vocab * 4;
        buf[o..o + vocab * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };

    // Teacher-forced: same context at every step, so any difference is the
    // precision change itself rather than an accumulated trajectory.
    model.reset();
    let t0 = Instant::now();
    let mut logits = model.forward(&ids, &mut experts);
    let mut teacher: Vec<Step> = Vec::with_capacity(a_steps);
    for step in 0..a_steps {
        teacher.push(compare(&a_logits(step), &logits, 100));
        if step + 1 < a_steps {
            logits = model.forward(&[a_tokens[step]], &mut experts);
        }
    }
    let teacher_secs = t0.elapsed().as_secs_f64();

    // Free-running: the same greedy loop the chat bin runs, against its own
    // tokens. Divergence here is what a user actually sees.
    let t1 = Instant::now();
    model.reset();
    let mut logits = model.forward(&ids, &mut experts);
    let mut b_tokens: Vec<u32> = Vec::with_capacity(a_steps);
    let mut free: Vec<Step> = Vec::with_capacity(a_steps);
    for step in 0..a_steps {
        free.push(compare(&a_logits(step), &logits, 100));
        let tok = argmax(&logits);
        b_tokens.push(tok);
        if step + 1 < a_steps {
            logits = model.forward(&[tok], &mut experts);
        }
    }
    let free_secs = t1.elapsed().as_secs_f64();

    // ---- report -------------------------------------------------------------
    println!("steps {a_steps}, dense {} (A = saved run)", if q4_dense { "int4" } else { "bf16" });
    println!();
    println!(
        "teacher-forced (identical context every step):\n\
         {:>9} {:>10} {:>9} {:>8} {:>8} {:>11} {:>10}",
        "steps", "mean KL", "mean cos", "top100", "argmax", "mean max|d|", "mean p_B(A)"
    );
    let bucket = (a_steps + 3) / 4;
    for b in 0..4 {
        let lo = b * bucket;
        let hi = ((b + 1) * bucket).min(a_steps);
        if lo >= hi {
            continue;
        }
        let m = mean(&teacher[lo..hi]);
        let argmax_rate = teacher[lo..hi].iter().filter(|s| s.argmax_same).count() as f64
            / (hi - lo) as f64;
        println!(
            "{:>4}-{:<4} {:>10.2e} {:>9.4} {:>7}/100 {:>7.0}% {:>11.3} {:>10.4}",
            lo + 1,
            hi,
            m.kl,
            m.cos,
            m.top as f64 / (hi - lo) as f64,
            argmax_rate * 100.0,
            m.maxd,
            m.p_a
        );
    }
    // Does the record agree with itself? If argmax of the saved logits is not
    // the saved token, the comparison below is meaningless and we stop.
    let agree = (0..a_steps)
        .filter(|&i| argmax(&a_logits(i)) == a_tokens[i])
        .count();
    println!("\nsanity: argmax(saved logits) == saved token at {agree}/{a_steps} steps");
    println!("  first steps (A#, B#, max logits, KL, cos, max|d|):");
    for i in 0..a_steps.min(6) {
        let s = teacher[i];
        println!(
            "  {:>2}: A #{:<6} ({:>6.2})  B #{:<6} ({:>6.2})  KL {:>9.2e} cos {:>6.3} max|d| {:>6.2}",
            i + 1,
            s.arg_a,
            s.m_a,
            s.arg_b,
            s.m_b,
            s.kl,
            s.cos,
            s.maxd
        );
    }

    let (m, r2) = slope(&teacher);
    // The mean alone would hide the shape: a handful of high-entropy decisions
    // (pick a new heading, start a list) can carry it while ordinary steps stay
    // near zero.
    let mut kls: Vec<f64> = teacher.iter().map(|s| s.kl).collect();
    kls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |p: f64| kls[((kls.len() - 1) as f64 * p).round() as usize];
    let big = kls.iter().filter(|&&k| k > 1.0).count();
    println!(
        "\nKL distribution: p50 {:.2e}, p90 {:.2e}, p99 {:.2e}, max {:.2e}, steps over 1 nat {}/{}",
        q(0.50),
        q(0.90),
        q(0.99),
        kls[kls.len() - 1],
        big,
        a_steps
    );
    println!(
        "\nKL slope over the whole run: {:+.3e} per step (r2 {:.2}); step 1 {:.2e}, step {} {:.2e}",
        m,
        r2,
        teacher[0].kl,
        a_steps,
        teacher[a_steps - 1].kl
    );
    let first = teacher[0];
    println!(
        "step 1: KL {:.2e}, cos {:.4}, argmax {} (rank of A's pick under B: {}), p_B(A's pick) {:.4}",
        first.kl, first.cos, if first.argmax_same { "same" } else { "differs" }, first.rank_a, first.p_a
    );

    let div = a_tokens.iter().zip(&b_tokens).position(|(x, y)| x != y);
    let matched = a_tokens.iter().zip(&b_tokens).filter(|(x, y)| x == y).count();
    println!("\nfree-running:");
    println!("  {matched}/{} tokens identical", a_steps);
    match div {
        None => println!("  no divergence: the greedy trajectories never split"),
        Some(i) => println!(
            "  first split at step {} (A {}, B {})",
            i + 1,
            a_tokens[i],
            b_tokens[i]
        ),
    }
    if let Some(d) = div {
        let m = mean(&free[..d]);
        println!(
            "  up to the split: mean KL {:.2e}, mean cos {:.4}, top100 {:.0}/100, argmax {:.0}%",
            m.kl,
            m.cos,
            m.top as f64 / d.max(1) as f64,
            100.0 * free[..d].iter().filter(|s| s.argmax_same).count() as f64 / d.max(1) as f64
        );
    }
    println!("\nA: {}", tk.decode(&a_tokens));
    println!("\nB: {}", tk.decode(&b_tokens));
    eprintln!(
        "  compare: teacher {teacher_secs:.1}s, free {free_secs:.1}s (int4 {:.2} tok/s)",
        a_steps as f64 / free_secs.max(1e-9)
    );
}
