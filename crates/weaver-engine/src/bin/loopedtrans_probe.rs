//! Run a depth-mixed (Inkling 2) checkpoint on a prompt, on the general engine.
//!
//! ```text
//! loopedtrans_probe <dir> (--text T | --ids 1,2,3 | --file F --tokens N)
//!           [--ref logits.f32] [--nll] [--gen N] [--ctx N] [--chunk N] [--host] [--dump-gen F]
//! ```
//!
//! The prompt goes in at once (the engine groups it layer-major on the card),
//! or in `--chunk` slices. `--nll` scores the prompt and `--ref` compares every
//! position with a `bench/ref_inkling2.py` dump (both need every row's logits).
//! Then a greedy continuation of `--gen` tokens. Prints speeds, RSS and the
//! expert pager's counters.

use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::model::ForwardOpts;
use weaver_engine::tokenizer::Tokenizer;

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned())
}

fn flag(args: &[String], k: &str) -> bool {
    args.iter().any(|a| a == k)
}

fn log_softmax_at(l: &[f32], i: usize) -> f32 {
    let m = l.iter().fold(f32::MIN, |a, &x| a.max(x));
    let s: f32 = l.iter().map(|&x| (x - m).exp()).sum();
    l[i] - m - s.ln()
}

fn argmax(l: &[f32]) -> usize {
    l.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).map(|l| l.split_whitespace().nth(1).unwrap_or("0").parse::<f64>().unwrap_or(0.0)))
        .unwrap_or(0.0)
        / 1024.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).expect("usage: loopedtrans_probe <dir> (--text T | --ids ... | --file F --tokens N) [...]"));
    let tk = Tokenizer::open(&dir).ok();
    let mut ids: Vec<u32> = if let Some(s) = arg(&args, "--ids") {
        s.split(',').map(|x| x.trim().parse().unwrap()).collect()
    } else if let Some(f) = arg(&args, "--file") {
        let text = std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{f}: {e}"));
        tk.as_ref().expect("tokenizer").encode(&text)
    } else {
        tk.as_ref().expect("tokenizer").encode(&arg(&args, "--text").expect("--text, --ids or --file"))
    };
    if let Some(n) = arg(&args, "--tokens").map(|v| v.parse::<usize>().unwrap()) {
        assert!(ids.len() >= n, "the file has only {} tokens", ids.len());
        ids.truncate(n);
    }
    let gen: usize = arg(&args, "--gen").map_or(0, |v| v.parse().unwrap());
    // The expert pool is sized at load from the room the KV will need, so the
    // context is known before loading.
    let ctx: usize = arg(&args, "--ctx").map_or(ids.len() + gen + 8, |v| v.parse().unwrap());
    let eos = weaver_engine::loopedtrans::LoopConfig::from_dir(&dir).ok().flatten().map(|c| c.eos).unwrap_or_default();
    let t0 = Instant::now();
    let (mut g, mut ex) = weaver_engine::depth::load(&dir, !flag(&args, "--host"), ctx).unwrap_or_else(|e| panic!("load {}: {e}", dir.display()));
    let u = g.depth.as_ref().map_or(g.cfg.vocab, |d| d.unpadded_vocab.min(g.cfg.vocab));
    eprintln!(
        "loaded {} in {:.1}s: {:.1}B params, ctx {ctx}, {} card expert slots, rss {:.0} MiB",
        dir.display(),
        t0.elapsed().as_secs_f64(),
        g.n_params() as f64 / 1e9,
        ex.slots(),
        rss_mib()
    );
    let reference = arg(&args, "--ref").map(|p| {
        let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let t = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let v = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let d: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        (t, v, d)
    });
    let all = flag(&args, "--nll") || reference.is_some();
    let chunk: usize = arg(&args, "--chunk").map_or(usize::MAX, |v| v.parse().unwrap());

    let t = Instant::now();
    let mut last = Vec::new();
    let (mut nll, mut scored, mut worst, mut agree) = (0.0f64, 0usize, 0.0f32, 0usize);
    let mut prev: Option<Vec<f32>> = None;
    let mut pos = 0usize;
    for part in ids.chunks(chunk.max(1)) {
        let rows = if all {
            g.forward_opts(part, &mut ex, ForwardOpts { all_logits: true, ..Default::default() }).rows
        } else {
            vec![g.forward(part, &mut ex)]
        };
        if all {
            for (j, l) in rows.iter().enumerate() {
                let p = pos + j;
                if let Some((t, v, d)) = &reference {
                    if p < *t {
                        let row = &d[p * v..(p + 1) * v];
                        let scale = row[..u].iter().fold(0.0f32, |a, x| a.max(x.abs()));
                        let diff = l[..u].iter().zip(&row[..u]).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
                        worst = worst.max(diff / scale.max(1e-6));
                        agree += (argmax(&l[..u]) == argmax(&row[..u])) as usize;
                    }
                }
                if let Some(pl) = prev.take() {
                    nll -= log_softmax_at(&pl, ids[p] as usize) as f64;
                    scored += 1;
                }
                prev = Some(l.clone());
            }
        }
        pos += part.len();
        last = rows.into_iter().last().unwrap_or_default();
    }
    let pt = t.elapsed().as_secs_f64();
    println!("prefill {} tokens in {pt:.2}s ({:.1} tok/s); rss {:.0} MiB", ids.len(), ids.len() as f64 / pt, rss_mib());
    if scored > 0 {
        println!("nll {:.4} ppl {:.4} over {scored} tokens", nll / scored as f64, (nll / scored as f64).exp());
    }
    if let Some((t, _, _)) = &reference {
        println!("vs reference: worst relative logit error {worst:.3e}, argmax agreement {agree}/{}", t.min(&ids.len()));
    }
    if gen == 0 || last.is_empty() {
        return;
    }
    let (h0, m0) = ex.hits();
    let t = Instant::now();
    let mut out = Vec::new();
    let mut next = argmax(&last[..u]) as u32;
    for _ in 0..gen {
        out.push(next);
        if eos.contains(&next) {
            break;
        }
        let l = g.forward(&[next], &mut ex);
        next = argmax(&l[..u]) as u32;
    }
    let dt = t.elapsed().as_secs_f64();
    println!("decode {} tokens in {dt:.2}s ({:.2} tok/s) at ctx {}", out.len(), out.len() as f64 / dt, ids.len());
    let (h1, m1) = ex.hits();
    let (held, rh, saves) = ex.ram_stats();
    let (cap, filled, min_avail) = ex.ram_detail();
    println!(
        "decode cache: {:.1} misses/token (hit {:.3}); ram tier {:.0} of {:.0} MiB, {rh} hits, {saves} saved, {filled} filled in the background; min MemAvailable {:.2} GiB",
        (m1 - m0) as f64 / out.len().max(1) as f64,
        (h1 - h0) as f64 / (h1 - h0 + m1 - m0).max(1) as f64,
        held as f64 / 1048576.0,
        cap as f64 / 1048576.0,
        min_avail as f64 / 1073741824.0
    );
    if let Some(f) = arg(&args, "--dump-gen") {
        std::fs::write(&f, out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")).expect("dump-gen");
    }
    if let Some(tk) = &tk {
        let text = tk.decode(&out);
        println!("gen text {:?}", if text.len() > 400 { &text[..text.char_indices().nth(400).map_or(text.len(), |c| c.0)] } else { &text });
    }
    println!("gen ids {}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
}
