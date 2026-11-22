//! `kv-drift`: what a narrow KV cache costs, measured over a long context.
//!
//! Two modes, because the KV cache's width is decided when the model is
//! loaded and a 30 B checkpoint cannot be loaded twice at once on this box:
//!
//! ```text
//! # one run per width: prefill N tokens, keep the logits at sampled positions
//! kv-drift --dense DIR [--container FILE] --tokens 32768 --width f16 --save f16.bin
//!
//! # then compare two of those runs, with no model in memory at all
//! kv-drift --compare f32.bin f16.bin
//! ```
//!
//! **Why the logits and not a perplexity.** A perplexity over a slice says how
//! likely the text was; it does not say *where* the two widths disagree, and it
//! hides a disagreement that grows with the context behind a single number. The
//! question a narrow cache has to answer is "does it still agree with the wide
//! one when the context is long", and that is a question about two
//! distributions at the same position. So the save mode keeps the full logits
//! at sampled positions, and the compare mode reports, per position:
//!
//! * **KL** — `KL(p_f32 || p_narrow)`, in nats, over the whole vocabulary;
//! * **cosine** — of the two logit vectors;
//! * **top-k agreement** — how many of the wide run's top 100 tokens are also
//!   in the narrow run's top 100;
//! * **argmax agreement** — whether the two runs pick the same next token.
//!
//! The save mode also reports the perplexity of the whole slice, scored at
//! every position, so the narrow cache's likelihood can be compared against
//! the wide one's on exactly the same tokens.
//!
//! The width is set before the model is loaded, because that is when the cache
//! is built: `WEAVER_KV_WIDTH` is the engine's own knob and `--width` sets it.
//! The width actually in effect is printed and checked against the one asked
//! for, because a measurement at the wrong width is worse than no measurement.

use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use weaver_engine::expert::{ExpertSource, NoExperts, Q4Paged};
use weaver_engine::model::Model;
use weaver_engine::tokenizer::Tokenizer;
use weaver_pager::q4;
use weaver_pager::store::Container;

const MAGIC: &[u8; 8] = b"WKVDR1\0\0";

fn usage() -> ! {
    eprintln!(
        "usage: kv-drift --dense DIR [--container FILE] [--corpus FILE] [--tokens N]\n\
         \x20                [--every K] [--width f32|f16|bf16] [--ctx N] [--slots N]\n\
         \x20                --save FILE\n\
         \x20       kv-drift --compare FILE_A FILE_B [--top K]"
    );
    std::process::exit(2);
}

struct Args {
    dense: Option<PathBuf>,
    container: Option<PathBuf>,
    corpus: Option<PathBuf>,
    tokens: usize,
    every: usize,
    width: Option<String>,
    ctx: Option<usize>,
    slots: Option<usize>,
    save: Option<PathBuf>,
    compare: Vec<PathBuf>,
    top: usize,
}

fn parse_args() -> Args {
    let mut a = Args {
        dense: None,
        container: None,
        corpus: None,
        tokens: 8192,
        every: 256,
        width: None,
        ctx: None,
        slots: None,
        save: None,
        compare: Vec::new(),
        top: 100,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let take = |i: usize| -> String {
            argv.get(i + 1).cloned().unwrap_or_else(|| {
                eprintln!("kv-drift: {} wants a value", argv[i]);
                usage()
            })
        };
        match argv[i].as_str() {
            "--dense" => {
                a.dense = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--container" => {
                a.container = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--corpus" => {
                a.corpus = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--tokens" => {
                a.tokens = take(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--every" => {
                a.every = take(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--width" => {
                a.width = Some(take(i));
                i += 1;
            }
            "--ctx" => {
                a.ctx = Some(take(i).parse().unwrap_or_else(|_| usage()));
                i += 1;
            }
            "--slots" => {
                a.slots = Some(take(i).parse().unwrap_or_else(|_| usage()));
                i += 1;
            }
            "--top" => {
                a.top = take(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--save" => {
                a.save = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--compare" => {
                // Two files: the reference and the run to compare against it.
                a.compare.push(PathBuf::from(take(i)));
                a.compare.push(PathBuf::from(take(i + 1)));
                i += 2;
            }
            other => {
                eprintln!("kv-drift: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    a
}

/// `log p(target)` from the logits, in f64, the way `torch.log_softmax` does it.
fn logprob(logits: &[f32], target: u32) -> f64 {
    let mut max = f64::NEG_INFINITY;
    for &v in logits {
        let v = v as f64;
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        sum += ((v as f64) - max).exp();
    }
    ((logits[target as usize] as f64) - max) - sum.ln()
}

fn softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = l.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = p.iter().sum();
    for v in &mut p {
        *v /= s;
    }
    p
}

/// KL(p || q) over the whole vocabulary, in nats.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..p.len() {
        let x = p[i] as f64;
        if x > 1e-12 {
            s += x * (x / (q[i].max(1e-30) as f64)).ln();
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

/// The `k` largest indices, descending.
fn top_k(l: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    idx.sort_unstable_by(|&x, &y| {
        l[y as usize]
            .partial_cmp(&l[x as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k);
    idx
}

fn argmax(l: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..l.len() {
        if l[i] > l[best] {
            best = i;
        }
    }
    best
}

/// A saved run: the positions and the logits at each of them.
struct Record {
    width: String,
    vocab: usize,
    positions: Vec<u32>,
    logits: Vec<f32>,
}

fn read_record(path: &Path) -> Record {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .unwrap_or_else(|e| {
            eprintln!("kv-drift: open {}: {e}", path.display());
            std::process::exit(2);
        })
        .read_to_end(&mut buf)
        .expect("read");
    assert_eq!(&buf[..8], MAGIC, "{} is not a kv-drift file", path.display());
    let rd32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
    let vocab = rd32(8);
    let n_pos = rd32(12);
    let name_len = rd32(16);
    let width = String::from_utf8_lossy(&buf[20..20 + name_len]).to_string();
    let pos_off = 20 + name_len;
    let positions: Vec<u32> = (0..n_pos)
        .map(|i| {
            u32::from_le_bytes(buf[pos_off + i * 4..pos_off + i * 4 + 4].try_into().unwrap())
        })
        .collect();
    let log_off = pos_off + n_pos * 4;
    let need = log_off + n_pos * vocab * 4;
    assert_eq!(buf.len(), need, "{} is truncated", path.display());
    let logits: Vec<f32> = buf[log_off..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Record {
        width,
        vocab,
        positions,
        logits,
    }
}

fn main() {
    let args = parse_args();
    if args.compare.len() == 2 {
        compare(&args.compare[0], &args.compare[1], args.top);
        return;
    }
    if args.compare.len() != 0 {
        usage();
    }
    let dense = match &args.dense {
        Some(d) => d.clone(),
        None => usage(),
    };
    let save = match &args.save {
        Some(s) => s.clone(),
        None => usage(),
    };

    // The width is decided when the model is loaded, so it has to be in the
    // environment *before* the load. This is the engine's own knob; the binary
    // only sets it.
    if let Some(w) = &args.width {
        let name = w.trim().to_ascii_lowercase();
        if !matches!(name.as_str(), "f32" | "f16" | "bf16" | "i8" | "i4" | "k8v4") {
            eprintln!("kv-drift: --width wants f32, f16, bf16 or i8 (got {w})");
            std::process::exit(2);
        }
        std::env::set_var("WEAVER_KV_WIDTH", &name);
    }
    if let Some(c) = args.ctx {
        std::env::set_var("WEAVER_CTX", c.to_string());
    }

    // ---- corpus ----------------------------------------------------------
    let corpus_path = args.corpus.clone().unwrap_or_else(|| {
        let mut p = dense.join("ppl_corpus.txt");
        if !p.exists() {
            if let Some(parent) = dense.parent() {
                p = parent.join("ppl_corpus.txt");
            }
        }
        p
    });
    let text = match std::fs::read_to_string(&corpus_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("kv-drift: corpus {}: {e}", corpus_path.display());
            std::process::exit(2);
        }
    };
    let tk = Tokenizer::open(&dense).unwrap_or_else(|e| {
        eprintln!("kv-drift: tokenizer under {}: {e}", dense.display());
        std::process::exit(2);
    });
    let ids = tk.encode(&text);
    if ids.len() < args.tokens + 1 {
        eprintln!(
            "kv-drift: the corpus is {} tokens, not {}",
            ids.len(),
            args.tokens + 1
        );
        std::process::exit(2);
    }
    let ids = &ids[..args.tokens + 1];

    // ---- model -----------------------------------------------------------
    let loaded = Model::load_dense(&dense).unwrap_or_else(|e| {
        eprintln!("kv-drift: load {}: {e}", dense.display());
        std::process::exit(2);
    });
    let mut model = loaded.model;
    let cfg = model.cfg.clone();
    let width = model.cache_width();
    println!(
        "kv width in effect: {}   (dense {} layers, vocab {}, {} experts, top {})",
        width.name(),
        cfg.n_layers,
        cfg.vocab,
        cfg.n_experts,
        cfg.top_k
    );
    if let Some(w) = &args.width {
        let want = w.trim().to_ascii_lowercase();
        if want != width.name() {
            eprintln!(
                "kv-drift: REFUSING to measure: asked for a {want} cache, the model has a {} one.\n\
                 \x20           The width is chosen at load; a measurement at the wrong width is\n\
                 \x20           worse than no measurement.",
                width.name()
            );
            std::process::exit(3);
        }
    }

    let use_gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
    if use_gpu {
        let n = model.upload_to_gpu();
        eprintln!("  dense on device: {n} tensors");
    }
    let mut noexp = NoExperts;
    let mut paged;
    let src: &mut dyn ExpertSource = match &args.container {
        Some(cpath) => {
            let (layout, blobs) = q4::layout_of_file(cpath).unwrap_or_else(|e| {
                eprintln!("kv-drift: container header {}: {e}", cpath.display());
                std::process::exit(2);
            });
            assert_eq!(
                (layout.hidden, layout.inter),
                (cfg.hidden, cfg.moe_intermediate),
                "the container was packed for a different shape"
            );
            assert_eq!(blobs as usize, cfg.n_layers * cfg.n_experts, "blob count");
            let slots = args.slots.unwrap_or_else(|| match weaver_engine::gpu::mem_info() {
                Some((free, _)) if weaver_engine::gpu::resident() > 0 => {
                    ((free as i64 - (256 << 20)).max(0) as usize) / layout.blob_bytes()
                }
                _ => 64,
            });
            let container = Container::open(cpath, layout.blob_bytes()).expect("open container");
            eprintln!(
                "  experts: {} slots x {} B",
                slots.max(1),
                layout.blob_bytes()
            );
            paged = Q4Paged::new(container, layout, cfg.n_experts, slots.max(1), use_gpu);
            &mut paged
        }
        None => &mut noexp,
    };

    // ---- prefill ---------------------------------------------------------
    let n = ids.len() - 1;
    let t0 = Instant::now();
    let (_last, trace) = model.forward_trace(ids, src);
    let prefill = t0.elapsed().as_secs_f64();
    let states = trace.last().expect("forward_trace returned no hidden states").clone();
    eprintln!(
        "  prefill of {n} tokens in {prefill:.1} s ({:.2} tok/s)",
        n as f64 / prefill.max(1e-9)
    );

    // ---- score the slice, keep the logits at the sampled positions ---------
    //
    // Every position is scored (so the perplexity is the slice's, not a
    // sample's), but the logits are only *kept* every `--every` positions:
    // the drift comparison needs the whole vocabulary at each sampled
    // position, and the vocabulary is 248k wide on the big checkpoints.
    let hidden = cfg.hidden;
    let eps = cfg.rms_eps;
    let head = if model.tied { &model.embed } else { &model.lm_head };
    let mut positions: Vec<u32> = Vec::new();
    let mut all: Vec<f32> = Vec::new();
    let mut nll_sum = 0.0f64;
    let mut scored = 0usize;
    let mut logits = vec![0.0f32; cfg.vocab];
    let t1 = Instant::now();
    let mut bucket_nll = vec![0.0f64; 8];
    let mut bucket_n = vec![0usize; 8];
    for p in 0..n {
        let mut h = states[p * hidden..(p + 1) * hidden].to_vec();
        weaver_engine::math::rmsnorm(&mut h, &model.norm, eps);
        weaver_engine::math::matvec_w(head, cfg.vocab, hidden, &h, None, &mut logits);
        let nl = -logprob(&logits, ids[p + 1]);
        nll_sum += nl;
        scored += 1;
        let b = (p * 8 / n).min(7);
        bucket_nll[b] += nl;
        bucket_n[b] += 1;
        if p % args.every == 0 {
            positions.push(p as u32);
            all.extend_from_slice(&logits);
        }
    }
    let proj = t1.elapsed().as_secs_f64();
    let ppl = (nll_sum / scored as f64).exp();
    println!(
        "scored {scored} positions, mean nll {:.6}, ppl {:.4}   (projection {proj:.1} s)",
        nll_sum / scored as f64,
        ppl
    );
    print!("  mean nll by position:");
    for b in 0..8 {
        if bucket_n[b] > 0 {
            print!(" {:.3}", bucket_nll[b] / bucket_n[b] as f64);
        }
    }
    println!();
    println!(
        "  kept the logits of {} positions (every {})",
        positions.len(),
        args.every
    );

    // ---- save ------------------------------------------------------------
    let mut f = BufWriter::new(std::fs::File::create(&save).expect("create save file"));
    f.write_all(MAGIC).unwrap();
    f.write_all(&(cfg.vocab as u32).to_le_bytes()).unwrap();
    f.write_all(&(positions.len() as u32).to_le_bytes()).unwrap();
    f.write_all(&(width.name().len() as u32).to_le_bytes()).unwrap();
    f.write_all(width.name().as_bytes()).unwrap();
    for p in &positions {
        f.write_all(&p.to_le_bytes()).unwrap();
    }
    for v in &all {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
    println!("wrote {}", save.display());

    // A machine-readable line, so a sweep can be read back without a parser.
    println!(
        "RESULT width={} tokens={} every={} positions={} ppl={:.6} nll_mean={:.9}",
        width.name(),
        n,
        args.every,
        positions.len(),
        ppl,
        nll_sum / scored as f64
    );}

/// Compare two saved runs, position by position.
///
/// The first file is the reference (the wide cache); the second is the narrow
/// one. The report is bucketed by position, because the question is whether the
/// agreement *degrades* as the context grows, and a single mean cannot answer
/// that.
fn compare(a_path: &Path, b_path: &Path, top: usize) {
    let a = read_record(a_path);
    let b = read_record(b_path);
    assert_eq!(a.vocab, b.vocab, "the two runs have different vocabularies");
    assert_eq!(
        a.positions, b.positions,
        "the two runs scored different positions"
    );
    let n_pos = a.positions.len();
    println!(
        "reference {} ({}) vs {} ({}): {n_pos} positions, vocab {}",
        a_path.display(),
        a.width,
        b_path.display(),
        b.width,
        a.vocab
    );
    let mut rows: Vec<(u32, f64, f64, usize, bool, f32)> = Vec::with_capacity(n_pos);
    for i in 0..n_pos {
        let la = &a.logits[i * a.vocab..(i + 1) * a.vocab];
        let lb = &b.logits[i * b.vocab..(i + 1) * b.vocab];
        let pa = softmax(la);
        let pb = softmax(lb);
        let k = kl(&pa, &pb);
        let c = cosine(la, lb);
        let ka = top_k(la, top);
        let kb = top_k(lb, top);
        let mut kb_sorted = kb.clone();
        kb_sorted.sort_unstable();
        let overlap = ka.iter().filter(|t| kb_sorted.binary_search(t).is_ok()).count();
        let same = argmax(la) == argmax(lb);
        let maxd = la
            .iter()
            .zip(lb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        rows.push((a.positions[i], k, c, overlap, same, maxd));
    }

    let mean = |f: fn(&(u32, f64, f64, usize, bool, f32)) -> f64| -> f64 {
        rows.iter().map(f).sum::<f64>() / rows.len() as f64
    };
    let argmax_rate = rows.iter().filter(|r| r.4).count() as f64 / rows.len() as f64;
    let top_rate = rows.iter().map(|r| r.3 as f64).sum::<f64>() / rows.len() as f64;
    println!();
    println!(
        "  mean KL {:.3e}   mean cosine {:.6}   top-{top} agreement {:.2}   argmax agreement {:.2}%",
        mean(|r| r.1),
        mean(|r| r.2),
        top_rate,
        argmax_rate * 100.0
    );
    let mut kls: Vec<f64> = rows.iter().map(|r| r.1).collect();
    kls.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let q = |p: f64| kls[((kls.len() - 1) as f64 * p).round() as usize];
    println!(
        "  KL: p50 {:.2e}  p90 {:.2e}  p99 {:.2e}  max {:.2e}",
        q(0.50),
        q(0.90),
        q(0.99),
        kls[kls.len() - 1]
    );

    // Buckets by position: does the agreement degrade as the context grows?
    let buckets = 8usize;
    let per = (n_pos + buckets - 1) / buckets;
    println!();
    println!(
        "  {:>12} {:>10} {:>9} {:>10} {:>9} {:>10}",
        "positions", "mean KL", "mean cos", "top-k", "argmax", "mean max|d|"
    );
    for b in 0..buckets {
        let lo = b * per;
        let hi = ((b + 1) * per).min(n_pos);
        if lo >= hi {
            continue;
        }
        let seg = &rows[lo..hi];
        let mk = seg.iter().map(|r| r.1).sum::<f64>() / seg.len() as f64;
        let mc = seg.iter().map(|r| r.2).sum::<f64>() / seg.len() as f64;
        let mt = seg.iter().map(|r| r.3 as f64).sum::<f64>() / seg.len() as f64;
        let ma = seg.iter().filter(|r| r.4).count() as f64 / seg.len() as f64;
        let md = seg.iter().map(|r| r.5 as f64).sum::<f64>() / seg.len() as f64;
        println!(
            "  {:>5}-{:<6} {:>10.2e} {:>9.5} {:>6.1}/{top} {:>8.1}% {:>10.4}",
            rows[lo].0,
            rows[hi - 1].0,
            mk,
            mc,
            mt,
            ma * 100.0,
            md
        );
    }

    // The slope of KL against position: the number that says whether the
    // disagreement grows with the context.
    if rows.len() >= 3 {
        let xs: Vec<f64> = rows.iter().map(|r| r.0 as f64).collect();
        let ys: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let num: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
        let slope = num / den;
        let mut ss_res = 0.0;
        let mut ss_tot = 0.0;
        for (x, y) in xs.iter().zip(&ys) {
            let pred = my + slope * (x - mx);
            ss_res += (y - pred) * (y - pred);
            ss_tot += (y - my) * (y - my);
        }
        let r2 = if ss_tot > 0.0 {
            1.0 - ss_res / ss_tot
        } else {
            0.0
        };
        println!();
        println!(
            "  KL against position: {:+.3e} nats per token (r2 {:.2}); first {:.2e}, last {:.2e}",
            slope,
            r2,
            ys[0],
            ys[ys.len() - 1]
        );
    }
}
