//! MTP draft acceptance on real text.
//!
//! ```text
//! bench_mtp <dense dir> <container> <mtp dir> <tokenizer dir> <corpus.txt> [own|corpus] [N] [K]
//! ```
//!
//! `own` (default): greedy-generate `N` tokens with the target after a 64-token
//! prompt, then score the MTP head on that sequence — the sequence a greedy
//! speculative loop would actually see. `corpus`: score on `N` corpus tokens.
//!
//! The target runs teacher-forced over the sequence (host path, chunks of 128
//! rows) for its argmax and normed hidden state at every position. The head
//! then drafts at every position, chained to depth `K`. A depth-`j` draft is
//! accepted when it and every shallower draft equal the target's own argmax.

use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::budget;
use weaver_engine::expert::Q4Paged;
use weaver_engine::gen::argmax;
use weaver_engine::gpu;
use weaver_engine::math;
use weaver_engine::mtp::Mtp;
use weaver_engine::tokenizer::Tokenizer;
use weaver_engine::Model;
use weaver_pager::q4;
use weaver_pager::store::Container;

const MIB: f64 = (1u64 << 20) as f64;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 5 {
        eprintln!("usage: bench_mtp <dense> <container> <mtp dir> <tokenizer dir> <corpus.txt> [own|corpus] [N] [K]");
        std::process::exit(2);
    }
    let (dense, cont, mtp_dir, tok_dir, corpus) =
        (PathBuf::from(&a[0]), PathBuf::from(&a[1]), PathBuf::from(&a[2]), PathBuf::from(&a[3]), PathBuf::from(&a[4]));
    let mode = a.get(5).cloned().unwrap_or_else(|| "own".into());
    let n_tok: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(256);
    let k_max: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(3);

    let (layout, _) = q4::layout_of_file(&cont).expect("container header");
    let mut model = Model::load_dense(&dense).expect("load dense").model;
    let c = model.cfg.clone();
    let use_gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
    if use_gpu {
        model.upload_to_gpu();
    }
    if std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false) {
        model.shed_dense_to_q4();
    }
    model.reserve_kv_mirrors();
    let t0 = Instant::now();
    let mut mtp = Mtp::load(&mtp_dir, &c, layout.group, model.cache_width()).expect("load mtp");
    if use_gpu && std::env::var("WEAVER_MTP_GPU").map(|v| v != "0").unwrap_or(true) {
        let n = mtp.upload_to_gpu();
        eprintln!("mtp: {n} tensors on the card");
    }
    eprintln!("mtp loaded in {:.1} s", t0.elapsed().as_secs_f64());
    // Everything the device verifier and the head need is allocated before the
    // expert cache is sized, so the cache is what is left.
    if use_gpu {
        mtp.stack.reserve_kv_mirrors();
        let t = model.prepare_device_verify(None);
        let m = mtp.prepare_device(model.head());
        eprintln!(
            "device verify: target {t}, mtp {m}; {:.0} MiB free",
            gpu::mem_info().map_or(0, |(f, _)| f) as f64 / MIB
        );
    }
    let slots = match gpu::mem_info() {
        Some((free, _)) if gpu::resident() > 0 => {
            budget::expert_vram_bytes(free as i64, &c, gpu::kv_plan_tokens(), model.cache_width(), gpu::attn_bytes() as u64)
                / layout.blob_bytes()
        }
        _ => 64,
    };
    let container = Container::open(&cont, layout.blob_bytes()).expect("open container");
    let mut experts = Q4Paged::new(container, layout, c.n_experts, slots.max(1), true);
    eprintln!("target ready: {} slots", experts.cap());

    let tok = Tokenizer::open(&tok_dir).expect("tokenizer");
    let text = std::fs::read_to_string(&corpus).expect("corpus");
    let ids = tok.encode(&text);
    assert!(ids.len() > n_tok + 64, "corpus too short");

    if mode == "spec" {
        spec_bench(&mut model, &mut experts, &mut mtp, &ids[..64], n_tok, k_max);
        return;
    }

    // The sequence to score.
    let seq: Vec<u32> = if mode == "corpus" {
        ids[..n_tok].to_vec()
    } else {
        let prompt = &ids[..64];
        let mut s = prompt.to_vec();
        let mut logits = model.forward(prompt, &mut experts);
        let t = Instant::now();
        for _ in 0..n_tok {
            let nx = argmax(&logits);
            s.push(nx);
            logits = model.forward(&[nx], &mut experts);
        }
        eprintln!(
            "generated {} tokens greedily in {:.1} s ({:.2} tok/s)",
            n_tok,
            t.elapsed().as_secs_f64(),
            n_tok as f64 / t.elapsed().as_secs_f64()
        );
        model.reset();
        s
    };
    let n = seq.len();
    let hd = c.hidden;

    // Teacher-forced target pass: argmax and normed hidden per position.
    let t = Instant::now();
    let mut am = Vec::with_capacity(n);
    let mut hs = vec![0.0f32; n * hd];
    let mut pos = 0;
    while pos < n {
        let end = (pos + 128).min(n);
        let out = model.forward_all_hidden(&seq[pos..end], &mut experts);
        for (r, row) in out.rows.iter().enumerate() {
            am.push(argmax(row));
            let h = &mut hs[(pos + r) * hd..(pos + r + 1) * hd];
            h.copy_from_slice(&out.hidden[r * hd..(r + 1) * hd]);
            // WEAVER_MTP_PRENORM=1: hand the head the residual before the
            // target's final norm instead (the other reading of the reference).
            if std::env::var_os("WEAVER_MTP_PRENORM").is_none() {
                math::rmsnorm(h, &model.norm, c.rms_eps);
            }
        }
        pos = end;
    }
    eprintln!("teacher-forced pass over {} tokens in {:.1} s", n, t.elapsed().as_secs_f64());
    // How often the sequence is the target's own greedy choice (1.0 for `own`,
    // up to numerics between the device decode and the host pass).
    let own = (0..n - 1).filter(|&i| am[i] == seq[i + 1]).count();
    println!("MTPSEQ mode={mode} n={n} target_argmax_matches_next={:.4}", own as f64 / (n - 1) as f64);

    // Drafts. The head's cache holds position t once position t has been run
    // with the real next token; chained drafts are cut back afterwards.
    let head = model.head();
    let start = if mode == "corpus" { 0 } else { 63 };
    let mut ok = vec![0usize; k_max + 1]; // ok[j]: blocks whose first j drafts all matched
    let mut blocks = 0usize;
    let mut step_ns = 0u128;
    let mut steps = 0usize;
    let mut logits = vec![0.0f32; c.vocab];
    for t in 0..n - 1 {
        let ts = Instant::now();
        let mut y = mtp.step(&model.embed, head, &[seq[t + 1]], &hs[t * hd..(t + 1) * hd], false).0;
        step_ns += ts.elapsed().as_nanos();
        steps += 1;
        if t < start || t + 1 + k_max >= n {
            continue;
        }
        let keep = mtp.len();
        blocks += 1;
        let mut chain = true;
        for j in 1..=k_max {
            math::matvec_w(head, c.vocab, hd, &y, None, &mut logits);
            let d = argmax(&logits);
            // Depth j predicts the token at t + 1 + j; the target's choice for
            // it is its argmax at t + j.
            chain = chain && d == am[t + j];
            if chain {
                ok[j] += 1;
            }
            if j < k_max {
                let ts = Instant::now();
                y = mtp.step(&model.embed, head, &[d], &y, false).0;
                step_ns += ts.elapsed().as_nanos();
                steps += 1;
            }
        }
        mtp.truncate(keep);
    }
    for j in 1..=k_max {
        println!("MTPACC depth={j} accept_prefix={:.4} ({} of {})", ok[j] as f64 / blocks as f64, ok[j], blocks);
    }
    for k in 1..=k_max {
        let e: f64 = 1.0 + (1..=k).map(|j| ok[j] as f64 / blocks as f64).sum::<f64>();
        println!("MTPBLOCK k={k} expected_tokens_per_verify={e:.3}");
    }
    println!(
        "MTPSTEP host_ms_per_step={:.2} steps={} rss_mib={:.0}",
        step_ns as f64 / steps as f64 / 1e6,
        steps,
        std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
            .map(|p| p * 4096.0 / MIB)
            .unwrap_or(0.0)
    );
}

/// `WEAVER_A2_FAKE_CTX=N`: fill every full-attention layer of `model` with N
/// synthetic positions before the prompt (bench_a2's mechanism), so a decode
/// runs at an N-token context. The keys are noise, so the text is not a real
/// document's; the costs (mirror, attention, the smaller expert cache) are real.
fn fake_fill(model: &mut Model, n: usize) {
    if n == 0 {
        return;
    }
    let c = model.cfg.clone();
    let per = c.n_kv_heads * c.head_dim;
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = move |amp: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 33) as f32) / 2.147e9 - 1.0) * amp
    };
    const CHUNK: usize = 2048;
    let mut buf = vec![0.0f32; CHUNK * per];
    for (i, l) in model.cache_mut().layers.iter_mut().enumerate() {
        if c.layer_kind(i) != weaver_engine::cfg::LayerKind::Full {
            continue;
        }
        let mut done = 0;
        while done < n {
            let m = CHUNK.min(n - done);
            for x in buf[..m * per].iter_mut() {
                *x = rnd(1.5);
            }
            if l.k.width() == weaver_engine::attn::KvWidth::I8 {
                for r in buf[..m * per].chunks_mut(per) {
                    weaver_engine::attn::rotate_k_i8(r);
                }
            }
            l.k.extend_f32(&buf[..m * per]);
            for x in buf[..m * per].iter_mut() {
                *x = rnd(0.5);
            }
            l.v.extend_f32(&buf[..m * per]);
            done += m;
        }
        l.len += n;
    }
}

/// Plain device decode against MTP speculation at k = 1..=k_max on the device
/// verifier, same prompt and token count, interleaved over two rounds.
fn spec_bench(
    model: &mut Model,
    experts: &mut Q4Paged,
    mtp: &mut Mtp,
    prompt: &[u32],
    n: usize,
    k_max: usize,
) {
    use weaver_engine::expert::{ExpertSource, PagingStats};
    use weaver_engine::spec::spec_generate_hidden;
    let fake: usize = std::env::var("WEAVER_A2_FAKE_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let report = |name: &str, toks: &[u32], ms: f64, s0: PagingStats, s1: PagingStats, reference: &[u32], extra: &str| {
        let nt = toks.len() as f64;
        let same = toks.iter().zip(reference).take_while(|(a, b)| a == b).count();
        let extra = format!("{extra} tokens={}", toks.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
        println!(
            "MTPSPEED {name} ctx={fake} tok_s={:.2} ms_tok={:.1} mb_tok={:.1} wait_ms_tok={:.1} hit={:.4} agree_prefix={same}/{} {extra}",
            nt * 1000.0 / ms,
            ms / nt,
            (s1.bytes_read - s0.bytes_read) as f64 / MIB / nt,
            (s1.wait_ns - s0.wait_ns) as f64 / 1e6 / nt,
            (s1.hits - s0.hits) as f64 / ((s1.hits + s1.misses) - (s0.hits + s0.misses)).max(1) as f64,
            reference.len()
        );
    };
    let reset = |model: &mut Model, mtp: &mut Mtp| {
        model.reset();
        mtp.reset();
        fake_fill(model, fake);
        fake_fill(&mut mtp.stack, fake);
    };
    // Plain decode: the prefill is not timed; the first token is its argmax.
    let plain = |model: &mut Model, mtp: &mut Mtp, experts: &mut Q4Paged| -> (Vec<u32>, f64, PagingStats, PagingStats) {
        reset(model, mtp);
        let mut l = model.forward(prompt, experts);
        let s0 = experts.stats();
        let t = Instant::now();
        let mut out = Vec::with_capacity(n);
        loop {
            let x = argmax(&l);
            out.push(x);
            if out.len() == n {
                break;
            }
            l = model.forward(&[x], experts);
        }
        (out, t.elapsed().as_secs_f64() * 1000.0, s0, experts.stats())
    };
    // Warm the cache once so every configuration starts warm. Its tokens are
    // printed too: two plain device decodes need not agree past a near tie,
    // because misses are added in arrival order.
    let (warm, ms, s0, s1) = plain(model, mtp, experts);
    report("r0_plain_devdec", &warm, ms, s0, s1, &warm, "");
    let rounds: usize = std::env::var("WEAVER_MTP_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    for round in 1..=rounds {
        let (dev, ms, s0, s1) = plain(model, mtp, experts);
        report(&format!("r{round}_plain_devdec"), &dev, ms, s0, s1, &dev, "");
        for k in 1..=k_max {
            reset(model, mtp);
            let g = spec_generate_hidden(model, experts, mtp, prompt, k, n);
            let extra = format!(
                "k={k} accept={:.3} tokens_per_block={:.2} blocks={}",
                g.acceptance_rate(),
                g.tokens_per_block(),
                g.blocks
            );
            // Decode only: the first token comes from the prefill.
            let toks = &g.tokens[..];
            report(&format!("r{round}_spec_k{k}"), toks, g.decode_ms, g.paging_after_prefill, g.paging, &dev, &extra);
        }
    }
    let (steps, _, _, _) = weaver_engine::devdec::prof();
    eprintln!("devdec single steps run: {steps}");
}
