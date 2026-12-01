//! MTP self-speculation on a dense checkpoint held on the card: plain greedy
//! decode against MTP blocks at k = 1..=3, back to back, same prompt, with a
//! token-for-token comparison.
//!
//!     bench_mtp_dense <model dir> <corpus.txt> <ctx tokens> <new tokens> [ks, default 1,2,3] [rounds]
//!
//! Prints `MTPDENSE name ctx=.. tok_s=.. ms_tok=.. agree=a/b tokens_per_block=.. accept=..`.

use std::path::Path;
use std::time::Instant;

use weaver_engine::expert::NoExperts;
use weaver_engine::gen::argmax;
use weaver_engine::model::Model;
use weaver_engine::mtp::Mtp;
use weaver_engine::mtpdec::MtpDecoder;
use weaver_engine::tokenizer::Tokenizer;

fn default_on(name: &str) {
    if std::env::var_os(name).is_none() {
        std::env::set_var(name, "1");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 {
        eprintln!("usage: bench_mtp_dense <model dir> <corpus.txt> <ctx> <new> [ks] [rounds]");
        std::process::exit(2);
    }
    let dir = weaver_engine::locate::resolve(&a[0]).expect("resolve model").dir;
    let ctx: usize = a[2].parse().unwrap();
    let new: usize = a[3].parse().unwrap();
    let ks: Vec<usize> =
        a.get(4).map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or(vec![1, 2, 3]);
    let rounds: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(2);

    default_on("WEAVER_GPU");
    default_on("WEAVER_HOST_BF16");
    default_on("WEAVER_DENSE_Q4");
    default_on("WEAVER_SHED_ON_LOAD");
    if std::env::var_os("WEAVER_KV_WIDTH").is_none() {
        std::env::set_var("WEAVER_KV_WIDTH", "i8");
    }
    if std::env::var_os("WEAVER_CTX").is_none() {
        std::env::set_var("WEAVER_CTX", (ctx + new + 64).to_string());
    }
    assert!(weaver_engine::gpu::init(), "no GPU");
    let tok = Tokenizer::open(&dir).expect("tokenizer");
    let text = std::fs::read_to_string(&a[1]).expect("corpus");
    let ids = tok.encode(&text);
    assert!(ids.len() >= ctx, "corpus holds {} tokens, need {ctx}", ids.len());
    let prompt = &ids[..ctx];

    let t0 = Instant::now();
    let mut model = Model::load(Path::new(&dir)).expect("load").model;
    model.upload_to_gpu();
    if let Some((p, k)) = model.load_solved_dense_payload(&dir, None).expect("payload") {
        eprintln!("dense payload: {k} projections from {}", p.display());
    }
    model.shed_dense_to_q4();
    let t = model.prepare_device_verify(None);
    let kv = model.reserve_kv_mirrors();
    let mib = (1u64 << 20) as f64;
    let vram0 = weaver_engine::gpu::resident_bytes();
    eprintln!("target loaded in {:.1}s, verify {t}, kv mirror {:.0} MiB", t0.elapsed().as_secs_f64(), kv as f64 / mib);

    let mut mtp = Mtp::load(&dir, &model.cfg, 128, model.cache_width()).expect("load mtp");
    mtp.upload_to_gpu();
    let q = mtp.shed_to_q4();
    let freed = mtp.stack.release_host_pages();
    mtp.stack.reserve_kv_mirrors();
    let m = mtp.prepare_device(model.head());
    let free = weaver_engine::gpu::mem_info().map_or(0, |(f, _)| f) as f64 / mib;
    eprintln!(
        "mtp: {q} tensors at 4 bits, mtp device {m}, +{:.0} MiB vram, host released {:.0} MiB, {free:.0} MiB free",
        (weaver_engine::gpu::resident_bytes().saturating_sub(vram0)) as f64 / mib,
        freed as f64 / mib
    );
    let mut dec = MtpDecoder::new(mtp, 1);
    let mut ex = NoExperts;

    // Plain: the same prefill decomposition as the decoder's (all but the last
    // token through the prefill, the last through a device step), then steps.
    let plain = |model: &mut Model, dec: &mut MtpDecoder, ex: &mut NoExperts| -> (Vec<u32>, f64) {
        model.reset();
        dec.reset();
        model.forward(&prompt[..ctx - 1], ex);
        let mut l = model.forward(&prompt[ctx - 1..], ex);
        let t = Instant::now();
        let mut out = Vec::with_capacity(new);
        loop {
            let x = argmax(&l);
            out.push(x);
            if out.len() == new {
                break;
            }
            l = model.forward(&[x], ex);
        }
        (out, t.elapsed().as_secs_f64() * 1e3)
    };
    let report = |name: &str, toks: &[u32], ms: f64, reference: &[u32], extra: &str| {
        let same = toks.iter().zip(reference).take_while(|(a, b)| a == b).count();
        println!(
            "MTPDENSE {name} ctx={ctx} tok_s={:.2} ms_tok={:.2} agree={same}/{} {extra}",
            toks.len() as f64 * 1e3 / ms,
            ms / toks.len() as f64,
            reference.len()
        );
    };
    let t = Instant::now();
    // WEAVER_BENCH_NOWARM=1: no separate warm run (a long prompt's prefill is
    // minutes); the first plain run is its own reference.
    let warm = if std::env::var_os("WEAVER_BENCH_NOWARM").is_some() {
        Vec::new()
    } else {
        plain(&mut model, &mut dec, &mut ex).0
    };
    eprintln!("prefill+warm run {:.1}s", t.elapsed().as_secs_f64());
    for round in 1..=rounds {
        let (p, ms) = plain(&mut model, &mut dec, &mut ex);
        report(&format!("r{round}_plain"), &p, ms, if warm.is_empty() { &p } else { &warm }, "");
        for &k in &ks {
            model.reset();
            dec.reset();
            dec.k = k;
            dec.stats = Default::default();
            let l = dec.prefill(&mut model, &mut ex, prompt);
            let t = Instant::now();
            let mut out = vec![argmax(&l)];
            while out.len() < new {
                let x = *out.last().unwrap();
                let blk = dec.block(&mut model, &mut ex, x);
                out.extend_from_slice(&blk);
            }
            out.truncate(new);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let s = dec.stats;
            {
                use std::sync::atomic::Ordering::Relaxed;
                let n = (s.blocks * (k as u64 + 1)).max(1) as f64;
                eprintln!(
                    "STEPPROF k={k} per head step: project={:.2}ms stack={:.2}ms",
                    weaver_engine::mtp::STEP_NS[0].swap(0, Relaxed) as f64 / 1e6 / n,
                    weaver_engine::mtp::STEP_NS[1].swap(0, Relaxed) as f64 / 1e6 / n
                );
            }
            if std::env::var_os("WEAVER_VPROF").is_some() {
                let p = weaver_engine::devdec::vprof();
                eprintln!("VPROF k={k} (ms total) proj={} gqa={} gdn={} mlp={} head={}", p[0] / 1_000_000, p[1] / 1_000_000, p[2] / 1_000_000, p[3] / 1_000_000, p[4] / 1_000_000);
            }
            report(
                &format!("r{round}_k{k}"),
                &out,
                ms,
                &p,
                &format!(
                    "tokens_per_block={:.2} accept={:.3} blocks={} cold={} ms_per_block propose={:.2} verify={:.2} rollback={:.2} absorb={:.2}",
                    s.emitted as f64 / s.blocks.max(1) as f64,
                    s.accepted as f64 / s.drafted.max(1) as f64,
                    s.blocks,
                    s.cold,
                    s.ns[0] as f64 / 1e6 / s.blocks.max(1) as f64,
                    s.ns[1] as f64 / 1e6 / s.blocks.max(1) as f64,
                    s.ns[2] as f64 / 1e6 / s.blocks.max(1) as f64,
                    s.ns[3] as f64 / 1e6 / s.blocks.max(1) as f64
                ),
            );
        }
    }
}
