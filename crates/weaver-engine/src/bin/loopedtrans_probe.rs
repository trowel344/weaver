//! Run a depth-mixed (Inkling 2) checkpoint on a prompt.
//!
//! ```text
//! loopedtrans_probe <dir> (--text T | --ids 1,2,3 | --file F --tokens N)
//!           [--ref logits.f32] [--nll] [--decode] [--gen N] [--ctx N] [--chunk N] [--host]
//! ```
//!
//! Prefill runs in chunks (`--chunk`, default the engine's), or one token at a
//! time with `--decode`. `--nll` scores the prompt chunk by chunk (never holding
//! more than a chunk of vocabulary rows); `--ref` compares every position with a
//! `bench/ref_inkling2.py` dump. Then a greedy continuation of `--gen` tokens.
//! Prints speeds, the stage profile, RSS, VRAM and the expert cache.

use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::loopedtrans::{self, LoopModel};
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
    let ctx: usize = arg(&args, "--ctx").map_or(ids.len() + gen + 8, |v| v.parse().unwrap());
    // The expert pool is sized at load from the room the KV will need, so the
    // prompt has to be read first: loading at a 4096-token reserve and then
    // running 100k oversubscribed the card and quietly fell back to host
    // attention on the layers that could not allocate a ring.
    let t0 = Instant::now();
    let m = LoopModel::load_with(&dir, !flag(&args, "--host"), ctx).unwrap_or_else(|e| panic!("load {}: {e}", dir.display()));
    eprintln!(
        "loaded {} in {:.1}s: {:.1}B params, gpu={}, ctx {ctx}, rss {:.0} MiB",
        dir.display(),
        t0.elapsed().as_secs_f64(),
        m.n_params() as f64 / 1e9,
        m.on_gpu(),
        rss_mib()
    );
    // `--unified`: the same checkpoint on the general engine (`crate::depth`):
    // prefill in chunks, then a greedy continuation, to compare with the looped
    // engine's text.
    if flag(&args, "--unified") {
        let (eos, u) = (m.cfg.eos.clone(), m.cfg.unpadded_vocab.min(m.cfg.vocab));
        // `--looped-prefill`: the looped engine prefills (on the card) and the
        // general engine continues from its state; the general engine's own
        // prefill is still the host path.
        let t = Instant::now();
        let (mut g, mut ex, mut last) = if flag(&args, "--looped-prefill") {
            let mut st = m.new_state(ctx);
            let last = m.forward(&mut st, &ids, false).expect("prefill").pop().expect("scores");
            let (g, ex) = m.into_general_from(ctx, st).expect("into the general engine");
            (g, ex, last)
        } else {
            let (mut g, mut ex) = m.into_general(ctx).expect("into the general engine");
            let chunk: usize = arg(&args, "--chunk").map_or(usize::MAX, |v| v.parse().unwrap());
            let mut last = Vec::new();
            for part in ids.chunks(chunk) {
                last = g.forward(part, &mut ex);
            }
            (g, ex, last)
        };
        let pt = t.elapsed().as_secs_f64();
        println!("unified prefill {} tokens in {pt:.2}s ({:.1} tok/s)", ids.len(), ids.len() as f64 / pt);
        let _ = &mut last;
        let hwm = std::fs::read_to_string("/proc/self/status").ok().and_then(|t| t.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.to_string())).unwrap_or_default();
        println!("after prefill: {hwm}, rss now {:.0} MiB", rss_mib());
        let (cap, filled, min_avail) = ex.ram_detail();
        println!("after prefill: ram tier cap {:.0} MiB, {filled} filled in the background, min MemAvailable {:.2} GiB", cap as f64 / 1048576.0, min_avail as f64 / 1073741824.0);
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
        println!("unified decode {} tokens in {dt:.2}s ({:.2} tok/s)", out.len(), out.len() as f64 / dt);
        let (h1, m1) = ex.hits();
        let (held, rh, saves) = ex.ram_stats();
        println!("unified decode cache: {:.1} misses/token (hit {:.3}); {} card slots; ram tier {:.0} MiB, {rh} hits, {saves} saved", (m1 - m0) as f64 / out.len().max(1) as f64, (h1 - h0) as f64 / (h1 - h0 + m1 - m0).max(1) as f64, ex.slots(), held as f64 / 1048576.0);
        if let Some(tk) = &tk {
            let text = tk.decode(&out);
            println!("gen text {:?}", if text.len() > 400 { &text[..text.char_indices().nth(400).map_or(text.len(), |c| c.0)] } else { &text });
        }
        println!("gen ids {}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
        return;
    }
    let chunk: usize = arg(&args, "--chunk").map_or(loopedtrans::prefill_chunk(), |v| v.parse().unwrap());
    let want_nll = flag(&args, "--nll");
    let reference = arg(&args, "--ref").map(|p| {
        let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let t = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let v = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let d: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        (t, v, d)
    });
    if ids.len() <= 64 {
        println!("ids {}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    }
    if let Some(n) = arg(&args, "--selfcheck").map(|v| v.parse::<usize>().unwrap()) {
        // Prefill (one chunk) against decode, every position.
        let ids = &ids[..n.min(ids.len())];
        let mut a = m.new_state(ctx);
        let dec: Vec<Vec<f32>> = ids.iter().map(|&id| m.step(&mut a, id, true).unwrap().unwrap()).collect();
        let mut b = m.new_state(ctx);
        let pre = m.forward_chunked(&mut b, ids, true, chunk).unwrap();
        let u = m.cfg.unpadded_vocab;
        let (mut worst, mut agree, mut nd, mut np) = (0.0f32, 0usize, 0.0f64, 0.0f64);
        for p in 0..ids.len() {
            let scale = dec[p][..u].iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let diff = pre[p][..u].iter().zip(&dec[p][..u]).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
            worst = worst.max(diff / scale.max(1e-6));
            agree += (argmax(&pre[p][..u]) == argmax(&dec[p][..u])) as usize;
            if p + 1 < ids.len() {
                nd -= log_softmax_at(&dec[p], ids[p + 1] as usize) as f64;
                np -= log_softmax_at(&pre[p], ids[p + 1] as usize) as f64;
            }
            if p < 4 || p % 16 == 0 {
                println!("  pos {p}: rel {:.3e}", diff / scale.max(1e-6));
            }
        }
        let k = (ids.len() - 1) as f64;
        println!("selfcheck {} tokens chunk {chunk}: prefill vs decode worst rel {worst:.3e}, argmax {agree}/{}, ppl decode {:.4} prefill {:.4}", ids.len(), ids.len(), (nd / k).exp(), (np / k).exp());
        return;
    }
    let mut st = m.new_state(ctx);
    let all = want_nll || reference.is_some();
    let u = m.cfg.unpadded_vocab;
    let (mut nll, mut scored, mut worst, mut agree) = (0.0f64, 0usize, 0.0f32, 0usize);
    let mut last = Vec::new();
    let mut prev: Option<Vec<f32>> = None;
    loopedtrans::prof_reset();
    let tp = Instant::now();
    let mut pos = 0usize;
    let step_chunk = if flag(&args, "--decode") { 1 } else { chunk };
    // Without per-row scores the whole prompt goes in at once: the model groups it layer-major.
    let feed = arg(&args, "--feed").map_or(if all || step_chunk == 1 { step_chunk } else { ids.len().max(1) }, |v| v.parse().unwrap());
    for part in ids.chunks(feed) {
        let rows = m.forward_chunked(&mut st, part, all, step_chunk).expect("forward");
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
        if let Some(l) = rows.into_iter().last() {
            last = l;
        }
        pos += part.len();
    }
    let pf = tp.elapsed().as_secs_f64();
    let (pa, pm, pl) = loopedtrans::prof();
    let (ld, rd, cp) = loopedtrans::prof_load();
    if loopedtrans::fine_on() {
        for (n, v) in loopedtrans::fine() {
            println!("  fine {n}: {v:.2}s");
        }
    }
    println!("expert loading {ld:.1}s (reading {rd:.1}s, copying {cp:.1}s)");
    if scored > 0 {
        let mean = nll / scored as f64;
        println!("nll {mean:.6} ppl {:.4} over {scored} tokens", mean.exp());
    }
    if let Some((t, _, _)) = &reference {
        println!("vs reference: worst relative logit error {worst:.3e}, argmax agreement {agree}/{}", t.min(&ids.len()));
    }
    println!(
        "prefill {} tokens in {pf:.2}s ({:.1} tok/s, chunk {step_chunk}): attention {pa:.1}s, moe {pm:.1}s, rest {:.1}s; rss {:.0} MiB, state {:.1} MiB",
        ids.len(),
        ids.len() as f64 / pf,
        pl - pa - pm,
        rss_mib(),
        st.bytes() as f64 / 1048576.0
    );
    if let Some(f) = arg(&args, "--teacher") {
        // Teacher-forced: feed a recorded continuation in batches of `--tb` rows
        // and count where this build's argmax agrees with the next recorded token.
        let g: Vec<u32> = std::fs::read_to_string(&f).expect("teacher").trim().split(',').map(|x| x.parse().unwrap()).collect();
        let tb: usize = arg(&args, "--tb").map_or(1, |v| v.parse().unwrap());
        let mut agree = (argmax(&last[..u]) as u32 == g[0]) as usize;
        let mut cnt = 1usize;
        let td = Instant::now();
        let mut i = 0;
        while i + 1 < g.len() {
            let part = &g[i..(i + tb).min(g.len() - 1)];
            let rows = m.forward_chunked(&mut st, part, true, tb).expect("forward");
            for (j, l) in rows.iter().enumerate() {
                cnt += 1;
                agree += (argmax(&l[..u]) as u32 == g[i + j + 1]) as usize;
            }
            i += part.len();
        }
        let dt = td.elapsed().as_secs_f64();
        println!("teacher: argmax agrees {agree}/{cnt} ({:.3}); {} tokens in {dt:.2}s ({:.1} tok/s, batches of {tb})", agree as f64 / cnt as f64, g.len() - 1, (g.len() - 1) as f64 / dt);
        return;
    }
    if gen > 0 {
        loopedtrans::prof_reset();
        loopedtrans::prof_load_reset();
        let cache0 = m.expert_cache_stats();
        let mut out = Vec::new();
        let td = Instant::now();
        let spec = arg(&args, "--spec").map(|v| {
            let mut it = v.split(',').map(|x| x.parse::<usize>().unwrap());
            (it.next().unwrap(), it.next().unwrap_or(1))
        }).or_else(loopedtrans::spec_env);
        let mut sd = spec.map(|(k, p)| loopedtrans::SpecDecoder::new(&m, &last, k, p));
        if let Some(sd) = sd.as_mut() {
            for _ in 0..gen {
                let t = sd.pull(&m, &mut st).expect("spec");
                out.push(t);
                if m.cfg.eos.contains(&t) {
                    break;
                }
            }
        } else {
            let mut next = argmax(&last[..u]) as u32;
            // `--ab N`: blocks of N tokens alternate the streaming decode attention (on, off, ...) in this
            // one process and report each side's tokens per second.
            let ab: usize = arg(&args, "--ab").map_or(0, |v| v.parse().unwrap());
            let mut side = [(0usize, 0.0f64); 2];
            for i in 0..gen {
                out.push(next);
                if m.cfg.eos.contains(&next) {
                    break;
                }
                let s = if ab > 0 { (i / ab) % 2 } else { 0 };
                if ab > 0 {
                    weaver_engine::gpu::loop_set_attn_dec(s == 0);
                }
                let t = Instant::now();
                let l = m.step(&mut st, next, true).expect("step").expect("scores");
                side[s].0 += 1;
                side[s].1 += t.elapsed().as_secs_f64();
                next = argmax(&l[..u]) as u32;
            }
            if ab > 0 {
                for (name, (n, t)) in ["streaming", "tiled/split"].iter().zip(side) {
                    println!("ab {name}: {n} tokens, {:.2} tok/s ({:.1} ms/token)", n as f64 / t, t / n.max(1) as f64 * 1e3);
                }
            }
        }
        if let Some(sd) = &sd {
            let s = &sd.stats;
            println!("spec: {} rounds, accept {:.3} ({}/{} drafted), {:.2} tokens/round, {} replays; draft {:.2}s verify {:.2}s state {:.2}s", s.rounds, s.accept_rate(), s.accepted, s.drafted, s.per_round(), s.replays, s.t_draft, s.t_verify, s.t_state);
        }
        let dt = td.elapsed().as_secs_f64();
        let (da, dm, dl) = loopedtrans::prof();
        let (ld, rd, cp) = loopedtrans::prof_load();
        let (gv, gn) = loopedtrans::prof_gemv();
        let (kvp, kat) = loopedtrans::prof_attn_dev();
        let k = out.len().max(1) as f64 * 1e-3;
        println!(
            "decode per token (ms): total {:.1}; attention {:.1} (device call {:.1}, of which KV upload {:.1}); moe {:.1} (loading {:.1}: reading {:.1}, copying {:.1}); dense GEMVs {:.1} over {} calls; layer other {:.1}; outside layers {:.1}",
            dt / k, da / k, kat / k, kvp / k, dm / k, ld / k, rd / k, cp / k, gv / k, gn / out.len().max(1) as u64, (dl - da - dm) / k, (dt - dl) / k
        );
        println!(
            "decode {} tokens in {dt:.2}s ({:.2} tok/s) at ctx {}: attention {da:.1}s, moe {dm:.1}s, rest {:.1}s",
            out.len(),
            out.len() as f64 / dt,
            ids.len(),
            dl - da - dm
        );
        if let (Some((_, h0, m0, b0)), Some((_, h1, m1, b1))) = (cache0, m.expert_cache_stats()) {
            let n = out.len().max(1) as f64;
            let req = (h1 - h0 + m1 - m0).max(1) as f64;
            println!(
                "decode cache: {:.1} misses/token (hit {:.3}), {:.1} MB/token uploaded",
                (m1 - m0) as f64 / n,
                (h1 - h0) as f64 / req,
                (b1 - b0) as f64 / n / 1e6
            );
        }
        if let Some(f) = arg(&args, "--dump-gen") {
            std::fs::write(&f, out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")).expect("dump-gen");
        }
        if let Some(tk) = &tk {
            let text = tk.decode(&out);
            println!("gen text {:?}", if text.len() > 400 { &text[..text.char_indices().nth(400).map_or(text.len(), |c| c.0)] } else { &text });
        }
    }
    if let Some((slots, hits, misses, bytes)) = m.expert_cache_stats() {
        let rate = hits as f64 / (hits + misses).max(1) as f64;
        println!("vram experts: {slots} slots, hit rate {rate:.3} ({hits} hits, {misses} misses), {:.0} MB uploaded", bytes as f64 / 1e6);
    }
    if let Some((held, cap, hits, saves, min_avail)) = m.ram_tier_stats() {
        println!("ram tier: {hits} hits (served from pinned RAM), {saves} saved from the card, {:.0} of {:.0} MiB held, min MemAvailable seen {:.2} GiB", held as f64 / 1048576.0, cap as f64 / 1048576.0, min_avail as f64 / 1073741824.0);
    }
    if let Some((filled, vi, vu, vw, gs)) = m.ram_fill_stats() {
        println!("ram fill: {filled} blobs read in the background; card copy-ahead {vi} issued, {vu} used; host waited {vw:.3} s on the copy queue; {gs} card slots added after prefill");
    }
    if let Some((issued, used, dropped)) = m.prefetch_stats() {
        println!("read-ahead: {issued} issued, {used} used by a miss, {dropped} dropped unused");
    }
    // Only when the model is on the card: a host run must not touch CUDA.
    if let Some((free, total)) = m.on_gpu().then(weaver_engine::gpu::mem_info).flatten() {
        println!("vram used {:.0} MiB of {:.0}", (total - free) as f64 / 1048576.0, total as f64 / 1048576.0);
    }
}
