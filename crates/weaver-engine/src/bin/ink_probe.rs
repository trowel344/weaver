//! Run a depth-mixed (Inkling 2) checkpoint on a prompt, one token at a time.
//!
//! ```text
//! ink_probe <dir> (--text T | --ids 1,2,3) [--ref logits.f32] [--gen N] [--ctx N]
//! ```
//!
//! Prints the sequence NLL/PPL, the worst logit difference against a
//! `bench/ref_inkling2.py` dump when `--ref` is given, prefill and decode speed,
//! and a greedy continuation of `--gen` tokens.

use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::inkling::InkModel;
use weaver_engine::tokenizer::Tokenizer;

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned())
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
    let dir = PathBuf::from(args.get(1).expect("usage: ink_probe <dir> (--text T | --ids ...) [--ref F] [--gen N]"));
    let t0 = Instant::now();
    let m = InkModel::load(&dir).unwrap_or_else(|e| panic!("load {}: {e}", dir.display()));
    let tk = Tokenizer::open(&dir).ok();
    eprintln!(
        "loaded {} in {:.1}s: {:.1}B params, gpu={}, rss {:.0} MiB",
        dir.display(),
        t0.elapsed().as_secs_f64(),
        m.n_params() as f64 / 1e9,
        m.on_gpu(),
        rss_mib()
    );
    let ids: Vec<u32> = if let Some(s) = arg(&args, "--ids") {
        s.split(',').map(|x| x.trim().parse().unwrap()).collect()
    } else {
        let text = arg(&args, "--text").expect("--text or --ids");
        tk.as_ref().expect("tokenizer").encode(&text)
    };
    let gen: usize = arg(&args, "--gen").map_or(0, |v| v.parse().unwrap());
    let ctx: usize = arg(&args, "--ctx").map_or(ids.len() + gen + 8, |v| v.parse().unwrap());
    let reference = arg(&args, "--ref").map(|p| {
        let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let t = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let v = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let d: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        (t, v, d)
    });
    println!("ids {}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    let mut st = m.new_state(ctx);
    let mut nll = 0.0f64;
    let mut worst = 0.0f32;
    let mut agree = 0usize;
    let mut last = Vec::new();
    let tp = Instant::now();
    for (p, &id) in ids.iter().enumerate() {
        let need = reference.is_some() || p + 1 < ids.len() || p + 1 == ids.len();
        let l = m.step(&mut st, id, need).expect("step").unwrap_or_default();
        if let Some((t, v, d)) = &reference {
            if p < *t {
                let row = &d[p * v..(p + 1) * v];
                let u = m.cfg.unpadded_vocab;
                let scale = row[..u].iter().fold(0.0f32, |a, x| a.max(x.abs()));
                let diff = l[..u].iter().zip(&row[..u]).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
                worst = worst.max(diff / scale.max(1e-6));
                agree += (argmax(&l[..u]) == argmax(&row[..u])) as usize;
            }
        }
        if p + 1 < ids.len() {
            nll -= log_softmax_at(&l, ids[p + 1] as usize) as f64;
        }
        last = l;
    }
    let pf = tp.elapsed().as_secs_f64();
    if ids.len() > 1 {
        let mean = nll / (ids.len() - 1) as f64;
        println!("nll {mean:.6} ppl {:.4} over {} tokens", mean.exp(), ids.len() - 1);
    }
    if let Some((t, _, _)) = &reference {
        println!("vs reference: worst relative logit error {worst:.3e}, argmax agreement {agree}/{}", t.min(&ids.len()));
    }
    println!("prefill {} tokens in {pf:.2}s ({:.2} tok/s), rss {:.0} MiB, state {:.1} MiB", ids.len(), ids.len() as f64 / pf, rss_mib(), st.bytes() as f64 / 1048576.0);
    if gen > 0 {
        let mut out = Vec::new();
        let td = Instant::now();
        let mut next = argmax(&last[..m.cfg.unpadded_vocab]) as u32;
        for _ in 0..gen {
            out.push(next);
            if m.cfg.eos.contains(&next) {
                break;
            }
            let l = m.step(&mut st, next, true).expect("step").expect("logits");
            next = argmax(&l[..m.cfg.unpadded_vocab]) as u32;
        }
        let dt = td.elapsed().as_secs_f64();
        println!("decode {} tokens in {dt:.2}s ({:.2} tok/s)", out.len(), out.len() as f64 / dt);
        println!("gen ids {}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
        if let Some(tk) = &tk {
            println!("gen text {:?}", tk.decode(&out));
        }
    }
    if let Some((slots, hits, misses, bytes)) = m.expert_cache_stats() {
        let rate = hits as f64 / (hits + misses).max(1) as f64;
        println!("vram experts: {slots} slots, hit rate {:.3} ({hits} hits, {misses} misses), {:.0} MB uploaded", rate, bytes as f64 / 1e6);
    }
    if let Some((free, total)) = weaver_engine::gpu::mem_info() {
        println!("vram used {:.0} MiB of {:.0}", (total - free) as f64 / 1048576.0, total as f64 / 1048576.0);
    }
}
