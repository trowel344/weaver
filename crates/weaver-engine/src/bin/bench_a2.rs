//! Gate A2: a 30B-class MoE decoded from disk, on this box.
//!
//! ```text
//! weaver-bench-a2 <dense dir> <container> [cache_gib|auto] [prompt] [decode]
//! ```
//!
//! What it measures, and why each column exists:
//!
//! * **TTFT** — the first forward pass, always the worst case: every expert is a
//!   miss and the page cache is cold.
//! * **decode tok/s** — the gate. Set by expert bytes per token, which is
//!   `top_k x layers x blob_bytes x miss_rate`, so hit rate and speed are the same
//!   number seen from two sides.
//! * **hit rate** — fraction of expert requests served from the VRAM cache.
//! * **MB/token read** — the drive's actual workload; `tok/s = disk_GBs * 1024 /
//!   MB_per_tok`, so if this and the drive speed are known the decode rate is not
//!   a mystery.
//!
//! Cold start on purpose: no warmup pass, no preloading. A pager that only looks
//! good once the cache is full is not a pager.

use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::expert::{ExpertSource, PagingStats, Q4Paged, ResidentExperts};
use weaver_engine::gen::argmax;
use weaver_engine::model::Model;
use weaver_engine::gpu;
use weaver_pager::q4;
use weaver_pager::store::Container;

const MIB: f64 = (1 << 20) as f64;

/// The default corpus: wikitext-2 test text kept beside the quality fixture.
const DEFAULT_CORPUS: &str = "target/hf/Qwen2.5-0.5B/ppl_corpus.txt";

/// The tokens a run feeds, and what they are (printed as `A2INPUT` and in
/// `A2RESULT input=`).
///
/// Real text is the default. The synthetic stream `(i*37+11) % vocab` routes
/// far more locally than language does: on the 35B at 131k it hit the expert
/// cache 92% of the time against 81% on wikitext, and reported 19.3 tok/s for
/// what real text decodes at 10.4 (2026-11-30). Numbers from it are not
/// comparable with what a user sees, so it is opt-in (`WEAVER_A2_SYNTHETIC=1`).
///
/// - `WEAVER_A2_TOKENS=<file>`: whitespace-separated token ids.
/// - `WEAVER_A2_CORPUS=<file>`: text, tokenized with the model's tokenizer.
/// - otherwise [`DEFAULT_CORPUS`], tokenized the same way.
fn tokens_for(vocab: usize, n: usize, dense: &std::path::Path) -> (Vec<u32>, String) {
    if let Ok(path) = std::env::var("WEAVER_A2_TOKENS") {
        let text = std::fs::read_to_string(&path).expect("read WEAVER_A2_TOKENS");
        let ids: Vec<u32> = text.split_whitespace().map(|t| t.parse().expect("token id")).collect();
        assert!(ids.len() >= n, "WEAVER_A2_TOKENS holds {} tokens, need {n}", ids.len());
        assert!(ids.iter().all(|&t| (t as usize) < vocab), "token outside vocab");
        return (ids[..n].to_vec(), format!("ids:{path}"));
    }
    let synthetic = || -> Vec<u32> { (0..n).map(|i| ((i * 37 + 11) % vocab) as u32).collect() };
    if std::env::var("WEAVER_A2_SYNTHETIC").map(|v| v == "1").unwrap_or(false) {
        return (synthetic(), "synthetic".into());
    }
    let corpus = std::env::var("WEAVER_A2_CORPUS").unwrap_or_else(|_| DEFAULT_CORPUS.to_string());
    let tk = weaver_engine::tokenizer::Tokenizer::open(dense);
    match (std::fs::read_to_string(&corpus), tk) {
        (Ok(text), Ok(tk)) => {
            let mut ids: Vec<u32> = tk.encode(&text).into_iter().filter(|&t| (t as usize) < vocab).collect();
            assert!(!ids.is_empty(), "{corpus} tokenized to nothing");
            // A corpus shorter than the run repeats; say so rather than fail.
            let base = ids.len();
            while ids.len() < n {
                let k = (n - ids.len()).min(base);
                ids.extend_from_within(..k);
            }
            let note = if base < n { format!(" (repeated, {base} distinct)") } else { String::new() };
            (ids[..n].to_vec(), format!("real:{corpus}{note}"))
        }
        (text, tk) => {
            eprintln!(
                "  WARNING: no real text ({}); falling back to the synthetic stream, whose numbers are not representative",
                if text.is_err() { format!("cannot read {corpus}") } else { format!("no tokenizer for {}", dense.display()) }
            );
            let _ = tk;
            (synthetic(), "synthetic(fallback)".into())
        }
    }
}

/// Other work on the box that would distort a timing: compute processes on the
/// GPU besides this one, and the 1-minute load average. Agents' probes, a
/// game, and a parallel build each invalidated runs that looked clean.
fn box_state() -> (Vec<String>, f64) {
    let me = std::process::id().to_string();
    let apps = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    let others: Vec<String> = apps
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && l.split(',').next().map(|p| p.trim()) != Some(me.as_str()))
        .collect();
    let load = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()))
        .unwrap_or(0.0);
    (others, load)
}

/// A 1-minute load above half the cores means something else is computing. A
/// fixed 3.0 flagged clean runs: the average still carries the previous
/// benchmark's own reader threads for a minute after it exits.
fn busy_load() -> f64 {
    std::thread::available_parallelism().map(|n| n.get() as f64 * 0.5).unwrap_or(4.0)
}

/// Resident set size, MiB. The A2 path is bounded by RAM as well as VRAM, so the
/// budget has to be measured, not assumed: a 30B dense half as f32 is 5.8 GB and
/// this box has 15 GB total.
/// What `/proc/meminfo` says is free, in MiB. The RAM tier has to be sized from
/// this rather than from total RAM: the dense f32 half is 5.8 GB of the 15 GB.
/// What the app sees: the host's MemAvailable, or less under a cgroup limit
/// (a container, a systemd `MemoryMax`), so runs in a capped scope are sized
/// the way `weaver` would size them.
fn mem_available_mib() -> Option<f64> {
    weaver_engine::budget::mem_available_bytes().map(|b| b as f64 / MIB)
}

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
        .map(|pages| pages * 4096.0 / MIB)
        .unwrap_or(0.0)
}

/// `WEAVER_A2_SMAPS=1`: where the resident set is. Anonymous pages cannot be
/// reclaimed (no swap to speak of on this box), file-backed ones can.
fn rss_report(tag: &str) {
    if std::env::var_os("WEAVER_A2_SMAPS").is_none() {
        return;
    }
    let st = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| {
        st.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
            .unwrap_or(0.0)
            / 1024.0
    };
    eprintln!(
        "A2SMAPS {tag}: rss {:.0} MiB = anon {:.0} + file {:.0} + shmem {:.0}; MemAvailable {:.0} MiB",
        get("VmRSS:"),
        get("RssAnon:"),
        get("RssFile:"),
        get("RssShmem:"),
        mem_available_mib().unwrap_or(0.0)
    );
}

/// The native-expert run: same prompt, same teacher-forced decode and the same
/// result lines as the int4 pager's, without its pager-specific statistics.
fn native_bench(dense: &std::path::Path, prompt: usize, decode: usize) {
    let mut model = Model::load_dense(dense).expect("load dense weights").model;
    let c = model.cfg.clone();
    model.upload_to_gpu();
    if std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false) {
        model.shed_dense_to_q4();
        // The 4-bit copies are on the card: their host pages are RAM the
        // expert tier can use.
        let freed = model.release_host_pages();
        eprintln!("  host pages released: {:.0} MiB", freed as f64 / MIB);
    }
    model.prepare_device_decode();
    let kv = model.reserve_kv_mirrors();
    let mut experts = weaver_engine::expert::native::NativeExperts::for_model(&c, dense, kv as usize).expect("native experts");
    let (stream, input) = tokens_for(c.vocab, prompt + decode, dense);
    eprintln!("A2INPUT {input}");
    let t = Instant::now();
    let mut prev = model.forward(&stream[..prompt], &mut experts);
    let ttft = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut nll = 0.0f64;
    let mut half_t = None;
    let mut half_hits = (0, 0);
    for i in 0..decode {
        if i == decode / 2 {
            half_t = Some(Instant::now());
            half_hits = experts.hits();
        }
        let tok = stream[prompt + i];
        let m = prev.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = m + prev.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        nll += lse - prev[tok as usize] as f64;
        prev = model.forward(&[tok], &mut experts);
    }
    let secs = t.elapsed().as_secs_f64();
    let n = decode.max(1) as f64;
    let (hits, misses) = experts.hits();
    if let Some(h) = half_t {
        let (dh, dm) = (hits - half_hits.0, misses - half_hits.1);
        println!(
            "A2HALF second_half_tok_s={:.2} hit_rate={:.4}",
            (decode - decode / 2) as f64 / h.elapsed().as_secs_f64(),
            dh as f64 / (dh + dm).max(1) as f64
        );
    }
    println!("A2NLL mean_nll={:.6} ppl={:.4} tokens={decode}", nll / n, (nll / n).exp());
    println!("A2TTFT ms={ttft:.0} prompt={prompt}");
    let (rb, rh, rs) = experts.ram_stats();
    println!("A2RAM bytes_mib={:.0} hits={rh} saved={rs}", rb as f64 / MIB);
    let (cap, filled, min_avail) = experts.ram_detail();
    let st = experts.stats();
    println!(
        "A2IO misses={} mb={:.1} mb_per_tok={:.1} wait_ms_per_tok={:.1} ram_hit_rate={:.4} cache_hit_rate={:.4} ram_cap_mib={:.0} filled={} min_avail_mib={:.0}",
        st.misses,
        st.bytes_read as f64 / MIB,
        st.bytes_read as f64 / MIB / n,
        st.wait_ns as f64 / 1e6 / n,
        if st.accesses() > 0 { st.ram_hits as f64 / st.accesses() as f64 } else { 0.0 },
        st.cache_hit_rate(),
        cap as f64 / MIB,
        filled,
        min_avail as f64 / MIB
    );
    println!(
        "A2RESULT decode_tok_s={:.2} decode_ms={:.0} steps={decode} native_hit_rate={:.4} vram_used_mib={:.0}",
        decode as f64 / secs,
        secs * 1e3,
        hits as f64 / (hits + misses).max(1) as f64,
        gpu::resident_bytes() as f64 / MIB
    );
}

fn main() {
    weaver_engine::memguard::start();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dense = PathBuf::from(args.first().cloned().unwrap_or_else(|| {
        eprintln!("usage: bench_a2 <dense dir> <container> [cache_gib|auto] [prompt] [decode]");
        std::process::exit(2);
    }));
    let container_path = PathBuf::from(args.get(1).cloned().unwrap_or_default());
    let cache_arg = args.get(2).cloned().unwrap_or_else(|| "auto".into());
    let prompt: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let decode: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);

    // A native container (`.../experts-nat`): the shared native pager.
    if container_path.with_extension("json").is_file() && container_path.to_string_lossy().ends_with("-nat") {
        native_bench(&dense, prompt, decode);
        return;
    }
    let (layout, blobs) = q4::layout_of_file(&container_path).expect("container header");
    let loaded = Model::load_dense(&dense).expect("load dense weights");
    let mut model = loaded.model;
    eprintln!("  dense loaded: rss {:.0} MiB", rss_mib());
    let c = model.cfg.clone();
    assert_eq!(
        (layout.hidden, layout.inter),
        (c.hidden, c.moe_intermediate),
        "container was packed for a different shape"
    );
    assert_eq!(blobs, (c.n_layers * c.n_experts) as u32, "container blob count");

    // Dense weights first: whatever VRAM is left is the expert cache, and it is
    // the user's `llama-server` (1.1 GiB) that decides how much that is.
    let use_gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
    let tensors = if use_gpu { model.upload_to_gpu() } else { 0 };
    let dense_bytes = gpu::resident_bytes();
    eprintln!(
        "  dense on device: {:.0} MiB vram, rss {:.0} MiB",
        dense_bytes as f64 / MIB,
        rss_mib()
    );

    // Optional 4-bit dense half: ~2.4 GiB of bf16 attention + token table becomes
    // ~0.7 GiB, and the freed VRAM becomes expert cache. It has to happen before
    // the cache is sized — otherwise the space is freed after the decision that
    // could have used it.
    if std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false) {
        let (n, before) = model.shed_dense_to_q4();
        eprintln!(
            "  dense half at 4 bits: {} tensors, {:.0} -> {:.0} MiB vram",
            n,
            before as f64 / MIB,
            gpu::resident_bytes() as f64 / MIB
        );
    }

    // The device decode's own buffers, before the expert cache takes the card:
    // built lazily on the first step, they could find it full.
    let dev_ready = gpu::resident() > 0 && model.prepare_device_decode();
    if dev_ready {
        eprintln!("  device decode: engine ready ({:.0} MiB vram resident)", gpu::resident_bytes() as f64 / MIB);
    }

    // The device KV mirror for the planned context is reserved before the
    // expert cache takes the card (see `Model::reserve_kv_mirrors`).
    let reserved = model.reserve_kv_mirrors();
    if reserved > 0 {
        eprintln!(
            "  kv mirror reserved: {:.0} MiB for {} tokens at {}",
            reserved as f64 / MIB,
            gpu::kv_plan_tokens(),
            model.cache_width().name()
        );
    }

    // As in `chat`: once the card runs the whole token, the dense projections'
    // host pages are dead (the device map is keyed by the address, so only the
    // pages go) and the token table can be file-backed. RAM the expert tier can
    // have. `WEAVER_RELEASE_HOST=0` keeps both.
    rss_report("before release");
    if dev_ready && reserved > 0 && std::env::var("WEAVER_RELEASE_HOST").map(|v| v != "0").unwrap_or(true) {
        let freed = model.release_host_pages();
        let t = Instant::now();
        let mapped = model.map_embed_from_cache(&dense);
        eprintln!(
            "  host dense pages released: {:.0} MiB; token table file-backed: {:.0} MiB ({:.1} s); rss {:.0} MiB",
            freed as f64 / MIB,
            mapped as f64 / MIB,
            t.elapsed().as_secs_f64(),
            rss_mib()
        );
        rss_report("after release");
    }

    // `auto` spends whatever VRAM the dense half did not take, minus slack for
    // the driver and for the user's other process (llama-server holds 1.1 GiB on
    // this box). Sizing right up to `free` makes the last `cudaMalloc`s fail.
    let slots = if cache_arg == "auto" {
        match gpu::mem_info() {
            Some((free, _)) if gpu::resident() > 0 => {
                // 256 MiB, not 512: with the dense half at 4 bits the cache is the
                // thing worth spending VRAM on, and every MiB is half a slot — the
                // difference between 5.09 and 5.40 GiB was 0.8 points of hit rate.
                // Minus the device KV mirror the planned context will need.
                weaver_engine::budget::expert_vram_bytes(
                    free as i64,
                    &c,
                    gpu::kv_plan_tokens(),
                    model.cache_width(),
                    gpu::attn_bytes() as u64,
                ) / layout.blob_bytes()
            }
            // No GPU: a host cache is a correctness path, not a speed one, and
            // 2.4 MB slots add up fast in RAM.
            _ => 64,
        }
    } else {
        let gib: f64 = cache_arg.parse().unwrap_or(4.0);
        (gib * (1u64 << 30) as f64 / layout.blob_bytes() as f64) as usize
    };
    if slots == 0 {
        // Carrying on waits forever for a slot that never frees.
        eprintln!("bench_a2: no cache slots at all; this run cannot page");
        std::process::exit(2);
    }
    let container = Container::open(&container_path, layout.blob_bytes()).expect("open container");
    // Optional: what the kernels cost on their own, with the drive and the cache
    // out of the picture (one blob, read once, computed 384 times both ways).
    if std::env::var("WEAVER_A2_KERNEL_BENCH").is_ok() {
        kernel_bench(&layout, &container, c.n_layers, c.top_k);
    }
    let experts = Q4Paged::new(container, layout, c.n_experts, slots.max(1), true);
    eprintln!(
        "  expert cache: {} slots x {} B (rss {:.0} MiB)",
        experts.cap(),
        layout.blob_bytes(),
        rss_mib()
    );

    // Host-RAM second tier. `WEAVER_RAM_GIB=0` disables it, anything else sets it
    // explicitly; `auto` spends what the kernel says is available minus headroom
    // (the page cache also needs room, and taking all of it caused OOM kills on
    // this box before). Capped at the number of experts that exist.
    let total_blobs = c.n_layers * c.n_experts;
    let ram_cap = match std::env::var("WEAVER_RAM_GIB") {
        Ok(v) => {
            let avail = mem_available_mib().map(|m| (m * MIB) as u64).unwrap_or(0);
            // The host KV for this run is allocated by the prefill, after the
            // tier is sized: it comes off first (see `pending_host_bytes`).
            let pending = weaver_engine::budget::pending_host_bytes(
                &c,
                prompt + decode,
                model.cache_width(),
                model.cache().bytes() as u64,
            );
            let (bytes, asked) = weaver_engine::budget::ram_tier_bytes_after(&v, avail, pending);
            eprintln!(
                "A2RAM sizing: {:.2} GiB available, {:.2} GiB of KV to come, {:.2} GiB granted of {:.2} asked",
                avail as f64 / (1u64 << 30) as f64,
                pending as f64 / (1u64 << 30) as f64,
                bytes as f64 / (1u64 << 30) as f64,
                asked as f64 / (1u64 << 30) as f64
            );
            ((bytes as usize) / layout.blob_bytes()).min(total_blobs)
        }
        // Off unless asked for. Measured on this box: a tier that fits in the ~2.9 GB
        // spare held 587 slots, converted 10 of 12,288 requests, and ran *slower*
        // (5.99 vs 6.27 tok/s) because every miss paid a 2.4 MB arena copy. The
        // tier earns its keep on a box with RAM; here it is opt-in.
        Err(_) => 0,
    };
    // V2-B: speculative next-layer prefetch (`WEAVER_PREFETCH=m`, 0 = off). The
    // staging window comes out of the cache, so this trades `m` demand slots for
    // reads issued one layer early.
    //
    // `WEAVER_PREFETCH=router[:m]` uses the router lookahead instead: layer L+1's
    // router on the residual after layer L's attention. Its window defaults to two
    // layers' worth of reads (2 x top_k), since a layer's staged blobs are held
    // until that layer runs.
    let pf = std::env::var("WEAVER_PREFETCH").unwrap_or_default();
    let router_m: Option<usize> = pf.strip_prefix("router").map(|rest| {
        rest.strip_prefix(':').and_then(|v| v.parse().ok()).unwrap_or(2 * c.top_k)
    });
    let prefetch_m: usize = if router_m.is_some() { 0 } else { pf.parse().unwrap_or(0) };
    let mut experts = experts.with_ram(ram_cap).with_prefetch(prefetch_m);
    if let Some(dev) = gpu::peer_card() {
        experts = experts.with_peer(dev);
        eprintln!("  peer: {} slots on GPU {dev}", experts.peer_slots());
    }
    if let Some(m) = router_m {
        experts = experts.with_router_prefetch(m);
    }
    if experts.prefetch_slots() > 0 {
        eprintln!(
            "  prefetch: {} staging slots, predictor: {}",
            experts.prefetch_slots(),
            if router_m.is_some() { "router lookahead" } else { "transition matrix" }
        );
    }
    eprintln!(
        "  cache: {} vram slots ({:.2} GiB) + {} ram slots ({:.2} GiB), available {:.0} MiB",
        experts.cap(),
        experts.cache_bytes() as f64 / (1u64 << 30) as f64,
        experts.ram_cap(),
        experts.ram_bytes() as f64 / (1u64 << 30) as f64,
        mem_available_mib().unwrap_or(0.0)
    );

    let expert_params = (c.n_layers * c.n_experts * 3 * c.hidden * c.moe_intermediate) as u64;
    println!(
        "A2 model={} params={} experts={} layers={} top_k={} blob_bytes={} cache_slots={} cache_gib={:.2} ram_slots={} ram_gib={:.2} dense_vram_mib={:.0} tensors={}",
        dense.display(),
        loaded.params + expert_params,
        c.n_experts * c.n_layers,
        c.n_layers,
        c.top_k,
        layout.blob_bytes(),
        experts.cap(),
        experts.cache_bytes() as f64 / (1u64 << 30) as f64,
        experts.ram_cap(),
        experts.ram_bytes() as f64 / (1u64 << 30) as f64,
        gpu::resident_bytes() as f64 / MIB,
        tensors,
    );
    if !experts.on_gpu() {
        eprintln!("  WARNING: host-tier cache — decode will be compute-bound, not disk-bound");
    }

    if experts.on_gpu() {
        match experts.kernel_parity() {
            Some((d, scale)) => {
                println!(
                    "A2CHECK int4_gemv_max_abs_diff={d:.3e} max_abs_value={scale:.3e} rel={:.2e}",
                    d / scale.max(1e-9)
                );
                if std::env::var("WEAVER_A2_PARITY_VERBOSE").is_ok() {
                    println!("  parity detail: {d:.4e} of {scale:.4e} (max abs / max abs value)");
                }
                // Same sum in a different order over f32: ~1e-6 of the magnitude.
                assert!(
                    d <= 1e-4 * scale.max(1.0),
                    "int4 kernel disagrees with the CPU path: abs {d:.3e} of {scale:.3e}"
                );
            }
            None => eprintln!("  WARNING: could not run the int4 kernel parity check"),
        }
        // The grouped kernels must produce the same numbers as the per-expert
        // ones on real blobs, or batching changed the model.
        match experts.batch_parity() {
            Some((d, scale)) => {
                println!(
                    "A2CHECK int4_gemv_batch_max_abs_diff={d:.3e} rel={:.2e}",
                    d / scale.max(1e-9)
                );
                assert!(
                    d <= 1e-4 * scale.max(1.0),
                    "grouped int4 kernel disagrees with the single-expert kernel: abs {d:.3e} of {scale:.3e}"
                );
            }
            None => eprintln!("  WARNING: could not run the grouped-kernel parity check"),
        }
    }

    // Cold prefill. `prompt` tokens through all layers: every expert is a miss.
    // With `WEAVER_KV_TIER` set, a stored conversation that this prompt extends
    // is promoted first and only the new tokens are prefilled.
    let (toks, _) = tokens_for(c.vocab, prompt, &dense);
    let mut kv_tier = match std::env::var("WEAVER_KV_TIER") {
        Ok(dir) => Some(
            weaver_engine::kvtier::KvTier::open(
                dir,
                weaver_engine::kvtier::KvShape::of(&c),
                weaver_engine::kvtier::budget_from_env("WEAVER_KV_RAM_MIB", 3072),
                weaver_engine::kvtier::budget_from_env("WEAVER_KV_VRAM_MIB", 0),
                8,
            )
            .expect("open kv tier"),
        ),
        Err(_) => None,
    };
    let conv = std::env::var("WEAVER_CONV_ID").unwrap_or_else(|_| "bench".to_string());
    let mut promoted = String::from("none");
    let resume = match kv_tier.as_mut() {
        Some(t) => match t.take(&conv).expect("kv promote") {
            Some((cache, ctx, tier)) => {
                eprintln!("  KV: promoted {} tokens from {:?}", ctx.len(), tier);
                promoted = format!("{tier:?}");
                Some((cache, ctx))
            }
            None => None,
        },
        None => None,
    };
    let t = Instant::now();
    let start = weaver_engine::gen::resume_prefix(&mut model, &toks, resume);
    // One row per forward. A batched prefill and an 8-row resumed prefill pick
    // different expert kernel shapes, and int4 accumulation order differs between
    // them, so this switch is what makes "resumed == full" a numerical question
    // about the KV rather than about the batching.
    let stepwise = std::env::var("WEAVER_A2_STEPWISE").map(|v| v == "1").unwrap_or(false);
    let logits = if stepwise {
        eprintln!("  stepwise prefill (1 row per forward)");
        let mut l = Vec::new();
        for t in &toks[start..] {
            l = model.forward(&[*t], &mut experts);
        }
        l
    } else {
        model.forward(&toks[start..], &mut experts)
    };
    let ttft = t.elapsed().as_secs_f64() * 1e3;
    // Stage timers are cumulative from process start and no decode has run yet, so
    // this is exactly the prefill's split. Printed under WEAVER_PROF below.
    let stage_prefill = weaver_engine::model::stage_prof();
    let after_prefill = experts.stats();
    let (read0, copy0) = weaver_engine::expert::reader_io_ns();
    // `WEAVER_A2_TRACE=<path>`: record every demand (layer, expert) access from
    // here on — i.e. decode only — for offline cache-policy simulation.
    if let Ok(path) = std::env::var("WEAVER_A2_TRACE") {
        experts.trace_to(&path);
        eprintln!("  expert trace: {path} (decode accesses only)");
    }
    rss_report("after prefill");
    let rss_probe = std::env::var("WEAVER_A2_RSS").is_ok();
    if rss_probe {
        eprintln!("  rss after prefill: {:.0} MiB", rss_mib());
    }
    // `WEAVER_A2_FAKE_CTX=N`: after the real prompt, append N synthetic positions
    // to every full-attention layer's cache, at the cache's width, so the decode
    // below runs at an N-token context: the host copy, the device mirror (sized
    // by `WEAVER_CTX`'s plan), attention over N positions, and the expert cache
    // shrunk by the mirror are all real. What is not real is the text: the
    // keys are noise, so the attention pattern (and through it the routing) is
    // not a real 128k document's. A real 128k prefill is the GPU prefill's job.
    let fake_ctx: usize = std::env::var("WEAVER_A2_FAKE_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if fake_ctx > 0 {
        let t = Instant::now();
        let per = c.n_kv_heads * c.head_dim;
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = move |amp: f32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 33) as f32) / 2.147e9 - 1.0) * amp
        };
        const CHUNK: usize = 2048;
        let mut buf = vec![0.0f32; CHUNK * per];
        for (i, l) in model.cache_mut().layers.iter_mut().enumerate() {
            if c.layer_kind(i) == weaver_engine::cfg::LayerKind::Full {
                let mut done = 0;
                while done < fake_ctx {
                    let n = CHUNK.min(fake_ctx - done);
                    for x in buf[..n * per].iter_mut() {
                        *x = rnd(1.5);
                    }
                    l.k.extend_f32(&buf[..n * per]);
                    for x in buf[..n * per].iter_mut() {
                        *x = rnd(0.5);
                    }
                    l.v.extend_f32(&buf[..n * per]);
                    done += n;
                }
            }
            l.len += fake_ctx;
        }
        eprintln!(
            "  fake context: +{fake_ctx} positions ({} wide, {:.0} MiB host KV) in {:.1} s, rss {:.0} MiB",
            model.cache_width().name(),
            model.cache().bytes() as f64 / MIB,
            t.elapsed().as_secs_f64(),
            rss_mib()
        );
    }

    // Raw last-position logits, for comparing a resumed prefill against a full
    // one byte for byte instead of by eye.
    if let Ok(path) = std::env::var("WEAVER_A2_LOGITS") {
        let mut b = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &b).expect("write logits");
        eprintln!("  logits: {} values -> {path}", logits.len());
    }

    // Decode.
    //
    // Fixed token stream by default, *not* argmax. Sampling greedily from a
    // synthetic prompt collapses into a repetitive attractor (the same token, the
    // same routing, ~97% hits) or wanders — measured both on this checkpoint — so
    // the hit rate would describe the attractor rather than the cache. Teacher
    // forcing keeps routing as varied as a real stream. `WEAVER_A2_ARGMAX=1`
    // reproduces the greedy behaviour for comparison.
    let greedy = std::env::var("WEAVER_A2_ARGMAX").map(|v| v == "1").unwrap_or(false);
    let (stream, input) = tokens_for(c.vocab, prompt + decode, &dense);
    eprintln!("A2INPUT {input}");
    let (others0, load0) = box_state();
    if !others0.is_empty() || load0 > busy_load() {
        eprintln!("A2QUIET start: NOT quiet (load {load0:.1}; other GPU processes: {others0:?})");
        if std::env::var("WEAVER_A2_REQUIRE_QUIET").map(|v| v == "1").unwrap_or(false) {
            eprintln!("  WEAVER_A2_REQUIRE_QUIET=1: refusing to time a busy box");
            std::process::exit(3);
        }
    }
    let mut next = argmax(&logits);
    let prof0 = gpu::prof_totals();
    let route0 = weaver_engine::moe::route_prof();
    let stage0 = weaver_engine::model::stage_prof();
    let t = Instant::now();
    let hint0 = weaver_engine::lookahead::hint_ns();
    let mut fed: Vec<u32> = Vec::with_capacity(decode);
    // Teacher-forced likelihood of the fed stream: the logits of step i-1 (the
    // prefill's for i = 0) score the token fed at step i. Meaningful with
    // `WEAVER_A2_TOKENS` (real text). `WEAVER_A2_ARGMAX_OUT=<path>` writes each
    // step's top-1 (greedy: the generated ids) and `<path>.nll` the per-step NLL,
    // so two runs can be compared token by token.
    let defer0 = weaver_engine::defer::stats();
    let mut nll = 0.0f64;
    let mut prev = logits.clone();
    let mut tops: Vec<u32> = Vec::with_capacity(decode);
    let mut step_nlls: Vec<f64> = Vec::with_capacity(decode);
    // `WEAVER_A2_WINDOW=N`: a line per N decode steps with that window's hit
    // rate, read volume and speed, to see how many tokens the cache takes to
    // warm after a long prefill rather than one average over the whole run.
    let window: usize = std::env::var("WEAVER_A2_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut w_stats = experts.stats();
    let mut w_t = Instant::now();
    // Every decode step's wall time, for the inter-token latency distribution
    // (V2-5: p99 <= 2 x median), not just the mean the tok/s line gives.
    let mut step_ms: Vec<f64> = Vec::with_capacity(decode);
    // `WEAVER_A2_STEPLOG=<file>`: one line per decode step with its latency next
    // to what the pager did in it (misses, bytes, wait), so the slow steps can
    // be matched to their cause rather than averaged.
    let mut steplog = std::env::var("WEAVER_A2_STEPLOG").ok().map(|p| {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&p).expect("create WEAVER_A2_STEPLOG"));
        use std::io::Write;
        writeln!(f, "step ms misses mb wait_ms hits unix_ms").ok();
        f
    });
    let mut logits_all = std::env::var("WEAVER_A2_LOGITS_ALL")
        .ok()
        .map(|p| std::io::BufWriter::new(std::fs::File::create(&p).expect("create WEAVER_A2_LOGITS_ALL")));
    for i in 0..decode {
        let ts = Instant::now();
        let ps = experts.stats();
        let tok = if greedy { next } else { stream[prompt + i] };
        fed.push(tok);
        let m = prev.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = m + prev.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        let step_nll = lse - prev[tok as usize] as f64;
        nll += step_nll;
        step_nlls.push(step_nll);
        let l = model.forward(&[tok], &mut experts);
        step_ms.push(ts.elapsed().as_secs_f64() * 1e3);
        if let Some(f) = steplog.as_mut() {
            use std::io::Write;
            let s = experts.stats();
            writeln!(
                f,
                "{i} {:.3} {} {:.2} {:.3} {} {}",
                step_ms[i],
                s.misses - ps.misses,
                (s.bytes_read - ps.bytes_read) as f64 / (1u64 << 20) as f64,
                (s.wait_ns - ps.wait_ns) as f64 / 1e6,
                s.hits - ps.hits,
                // Wall clock at the step's end, to line a slow step up with
                // whatever else the box was doing (clocks, load) at the time.
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0)
            )
            .ok();
        }
        // `WEAVER_A2_LOGITS_ALL=<path>`: every decode step's full logits (f32 LE),
        // appended, for comparing two expert paths value for value.
        if let Some(f) = logits_all.as_mut() {
            use std::io::Write;
            let mut b = Vec::with_capacity(l.len() * 4);
            for v in &l {
                b.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&b).expect("write WEAVER_A2_LOGITS_ALL");
        }
        next = argmax(&l);
        tops.push(next);
        prev = l;
        if window > 0 && (i + 1) % window == 0 {
            let s = experts.stats();
            let (hits, misses) = (s.hits - w_stats.hits, s.misses - w_stats.misses);
            let total = (hits + misses).max(1) as f64;
            let secs = w_t.elapsed().as_secs_f64();
            println!(
                "A2WINDOW steps={}..{} hit_rate={:.4} mb_per_tok={:.1} tok_s={:.2}",
                i + 1 - window,
                i + 1,
                hits as f64 / total,
                (s.bytes_read - w_stats.bytes_read) as f64 / (1u64 << 20) as f64 / window as f64,
                window as f64 / secs
            );
            w_stats = s;
            w_t = Instant::now();
        }
    }
    let dt = t.elapsed().as_secs_f64();
    if !step_ms.is_empty() {
        let mut s = step_ms.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // Nearest-rank percentiles over the decode steps.
        let pct = |p: f64| s[(((p / 100.0) * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1];
        let (p50, p90, p99) = (pct(50.0), pct(90.0), pct(99.0));
        println!(
            "A2LATENCY steps={} p50_ms={p50:.2} p90_ms={p90:.2} p99_ms={p99:.2} max_ms={:.2} p99_over_p50={:.2}",
            s.len(),
            s[s.len() - 1],
            p99 / p50.max(1e-9)
        );
    }
    {
        let n = decode.max(1) as f64;
        println!("A2NLL mean_nll={:.6} ppl={:.4} tokens={decode}", nll / n, (nll / n).exp());
        let d = weaver_engine::defer::stats();
        if let Some(r) = weaver_engine::defer::rank_cut() {
            println!(
                "A2DEFER rank_cut={r} deferred_per_tok={:.3} dropped={} late_wait_ms_per_tok={:.3}",
                (d.deferred - defer0.deferred) as f64 / n,
                d.dropped - defer0.dropped,
                (d.late_ns - defer0.late_ns) as f64 / 1e6 / n
            );
        }
        if let Ok(path) = std::env::var("WEAVER_A2_ARGMAX_OUT") {
            let ids = if greedy { &fed } else { &tops };
            let s: Vec<String> = ids.iter().map(|t| t.to_string()).collect();
            std::fs::write(&path, s.join(" ")).expect("write argmax");
            let s: Vec<String> = step_nlls.iter().map(|v| format!("{v:.6}")).collect();
            std::fs::write(format!("{path}.nll"), s.join(" ")).expect("write nll");
        }
    }
    if experts.ram_cap() > 0 {
        eprintln!(
            "A2RAMUSE grown={} of {} slots ({:.2} of {:.2} GiB), available now {:.0} MiB",
            experts.ram_grown(),
            experts.ram_cap(),
            (experts.ram_grown() * layout.blob_bytes()) as f64 / (1u64 << 30) as f64,
            experts.ram_bytes() as f64 / (1u64 << 30) as f64,
            mem_available_mib().unwrap_or(0.0)
        );
    }
    let s = experts.stats();
    {
        let (n, total, sync, pager) = weaver_engine::devdec::prof();
        if n > 0 {
            let per = |ns: u64| ns as f64 / 1e6 / n as f64;
            eprintln!(
                "DEVDEC steps={n} ms_per_tok={:.2} blocked_on_device={:.2} pager={:.2} host_rest={:.2}",
                per(total),
                per(sync),
                per(pager),
                per(total.saturating_sub(sync + pager))
            );
            let g = weaver_engine::devdec::gpu_prof();
            if g.iter().any(|&v| v > 0) {
                let parts: Vec<String> = weaver_engine::devdec::GPU_STAGES
                    .iter()
                    .zip(g)
                    .map(|(name, ns)| format!("{name}={:.2}", per(ns)))
                    .collect();
                eprintln!(
                    "DEVDEC_GPU ms_per_tok total={:.2} {}",
                    per(g[..weaver_engine::devdec::GPU_TOP].iter().sum()),
                    parts.join(" ")
                );
            }
        }
    }
    rss_report("end");
    println!(
        "A2LONG ctx={} kv_width={} kv_host_mib={:.0} kv_mirror_mib={:.0} plan_tokens={} rss_mib={:.0} vram_used_mib={:.0}",
        model.cache_len(),
        model.cache_width().name(),
        model.cache().bytes() as f64 / MIB,
        gpu::attn_bytes() as f64 / MIB,
        gpu::kv_plan_tokens(),
        rss_mib(),
        gpu::mem_info().map(|(f, t)| (t - f) as f64 / MIB).unwrap_or(0.0),
    );
    if router_m.is_some() {
        let ns = weaver_engine::lookahead::hint_ns() - hint0;
        eprintln!("  router hint: {:.2} ms/token on the decode thread", ns as f64 / 1e6 / decode.max(1) as f64);
    }
    if weaver_engine::lookahead::enabled() {
        let blob_mb = layout.blob_bytes() as f64 / MIB;
        eprintln!("  blob {blob_mb:.3} MiB");
        eprint!("{}", weaver_engine::lookahead::report(c.top_k, blob_mb));
    }

    // Park this conversation's KV: `toks` plus everything the loop read is
    // exactly what the cache now holds.
    if let Some(t) = kv_tier.as_mut().filter(|_| model.can_park()) {
        let mut ctx = toks.clone();
        ctx.extend_from_slice(&fed);
        let rss_before = rss_mib();
        if rss_probe {
            eprintln!("  rss before park: {rss_before:.0} MiB, ctx {} tokens", ctx.len());
        }
        match t.put(&conv, model.take_cache(), ctx.clone()) {
            Ok(tier) => {
                let st = t.stats();
                println!(
                    "A2KV tier={:?} promoted_from={} ctx_tokens={} ram_mib={:.0} vram_mib={:.0} ssd_mib={:.0} demoted_vram={} demoted_ssd={} promote_ms={:.0}",
                    tier,
                    promoted,
                    ctx.len(),
                    st.ram_bytes as f64 / MIB,
                    st.vram_bytes as f64 / MIB,
                    st.ssd_bytes as f64 / MIB,
                    st.demoted_vram,
                    st.demoted_ssd,
                    st.promote_ms
                );
                if rss_probe {
                    let after = rss_mib();
                    eprintln!(
                        "  rss after park: {after:.0} MiB, freed {:.0} MiB",
                        rss_before - after
                    );
                }
            }
            Err(e) => eprintln!("  KV: not stored: {e}"),
        }
    }
    if std::env::var("WEAVER_PROF").map(|v| v == "1").unwrap_or(false) {
        // Where the prefill went. The scan threads only under `attn`; `mlp` is the
        // pager plus the device, so this is what says whether a turn is host-bound.
        let rows = (toks.len() - start).max(1);
        for (i, name) in weaver_engine::model::STAGE_NAMES.iter().enumerate() {
            let ms = stage_prefill[i] as f64 / 1e6;
            println!(
                "PROF prefill {:<8} ms={:>9.0} share={:>5.1}% ms_per_row={:>7.1}",
                name,
                ms,
                100.0 * ms / ttft.max(1.0),
                ms / rows as f64
            );
        }
        prof_report(prof0, route0, dt, decode);
        // The host residual above, split by the code that ran it. These are wall
        // times, so a stage that blocks on a device kernel includes that kernel.
        let st = weaver_engine::model::stage_prof();
        for (i, name) in weaver_engine::model::STAGE_NAMES.iter().enumerate() {
            println!(
                "PROF stage {:<8} ms_per_tok={:>7.2}",
                name,
                st[i].saturating_sub(stage0[i]) as f64 / 1e6 / decode as f64
            );
        }
    }

    let d = delta(after_prefill, s);
    let tps = decode as f64 / dt;
    let mb_per_tok = d.bytes_read as f64 / MIB / decode as f64;
    let disk_gbs = d.bytes_read as f64 / dt / 1e9;
    let vram = gpu::mem_info().map(|(f, t)| (t - f) as f64 / MIB).unwrap_or(0.0);

    if experts.peer_slots() > 0 {
        println!(
            "A2PEER slots={} computed_there={} moved_there={} per_token={:.1}",
            experts.peer_slots(),
            experts.peer_hits,
            experts.peer_moves,
            experts.peer_hits as f64 / decode.max(1) as f64
        );
    }
    if weaver_engine::cpu_experts::enabled() {
        let (n, calls, ns) = weaver_engine::cpu_experts::counts();
        println!(
            "A2CPU experts={} bg_promotes={} map_hits={} layer_calls={} ms_total={:.0} ms_per_call={:.3} ms_per_expert={:.3} (whole run, prefill included)",
            n,
            experts.bg_promotes,
            experts.map_hits,
            calls,
            ns as f64 / 1e6,
            ns as f64 / 1e6 / calls.max(1) as f64,
            ns as f64 / 1e6 / n.max(1) as f64
        );
    }
    println!(
        "A2TTFT ms={:.0} prompt={} experts_read={}",
        ttft,
        prompt,
        after_prefill.accesses()
    );
    let wait_ms = d.wait_ns as f64 / 1e6 / decode as f64;
    // Quiet at both ends, or the numbers carry `quiet=0`.
    let (others1, load1) = box_state();
    let quiet = others0.is_empty() && others1.is_empty() && load0 <= busy_load() && load1 <= busy_load();
    if !quiet {
        eprintln!("A2QUIET end: NOT quiet (load {load0:.1} -> {load1:.1}; other GPU processes: {others1:?})");
    }
    println!(
        "A2RESULT decode_tok_s={:.2} decode_ms={:.0} steps={} hit_rate={:.4} no_disk_rate={:.4} hits={} ram_hits={} disk_misses={} mb_per_tok={:.1} disk_gbs={:.2} wait_ms_per_tok={:.0} compute_ms_per_tok={:.0} batched_layers={} vram_used_mib={:.0} prefetch_issued={} prefetch_used={} prefetch_wasted_mb_tok={:.2} input={} quiet={}",
        tps,
        dt * 1e3,
        decode,
        d.hit_rate(),
        d.cache_hit_rate(),
        d.hits,
        d.ram_hits,
        d.misses,
        mb_per_tok,
        disk_gbs,
        wait_ms,
        dt * 1e3 / decode as f64 - wait_ms,
        experts.batch_calls(),
        vram,
        d.prefetch_issued,
        d.prefetch_used,
        d.prefetch_wasted_bytes as f64 / MIB / decode as f64,
        input.split_whitespace().next().unwrap_or("?"),
        quiet as u8
    );

    // Reader-thread I/O split over the decode window: mean `pread` vs mean
    // host->device copy per disk miss. Tells a slow drive from a slow copy.
    {
        let (r0, c0) = (read0, copy0);
        let (r1, c1) = weaver_engine::expert::reader_io_ns();
        let m = d.misses.max(1) as f64;
        eprintln!(
            "A2IO read_ms_per_miss={:.3} copy_ms_per_miss={:.3}",
            (r1 - r0) as f64 / 1e6 / m,
            (c1 - c0) as f64 / 1e6 / m
        );
    }
    // Per-layer view: the cache is shared across 48 layers, so a per-layer hit
    // rate is what tells you whether the hot set is stable or just thrashing.
    println!(
        "A2CACHE distinct_experts={} cache_bytes={:.0} MiB resident_of_total={:.1}%",
        c.n_experts * c.n_layers,
        experts.cache_bytes() as f64 / MIB,
        100.0 * experts.cap() as f64 / (c.n_experts * c.n_layers) as f64
    );
}

/// Where a decode token's time goes, by the thing that issued the work.
///
/// Every FFI call is timed in `gpu`, so this is a closed accounting: the sum of the
/// categories is device time, and the remainder is host work (attention, routing,
/// SiLU, argmax). `copy_in` runs on the reader threads and overlaps compute, so it
/// is printed but not counted as the host residual's opposite.
fn prof_report(
    before: [(u64, u64, u64, usize); 7],
    route_before: (u64, u64),
    dt: f64,
    steps: usize,
) {
    let after = gpu::prof_totals();
    let names = gpu::prof_names();
    let total = dt * 1e3 / steps as f64;
    let mut gpu_ms = 0.0f64;
    println!(
        "PROF per_token_ms={total:.2} steps={steps} (copy_in is on the reader threads and overlaps compute)"
    );
    for i in 0..after.len() {
        let calls = after[i].1.saturating_sub(before[i].1);
        let ns = after[i].0.saturating_sub(before[i].0);
        let per_tok = ns as f64 / 1e6 / steps as f64;
        let us_call = if calls > 0 {
            ns as f64 / 1e3 / calls as f64
        } else {
            0.0
        };
        // `copy_in` overlaps; everything else is on the decode thread.
        if i != 6 {
            gpu_ms += per_tok;
        }
        println!(
            "PROF {:<12} calls_per_tok={:<6.1} ms_per_tok={:>7.2} us_per_call={:>7.1} worst_call_ms={:>7.2} (rows {})",
            names[i],
            calls as f64 / steps as f64,
            per_tok,
            us_call,
            after[i].2 as f64 / 1e6,
            after[i].3
        );
    }
    let host = total - gpu_ms;
    // The router is host work but not device work, so it is the only piece of the
    // residual worth naming; the rest is attention, SiLU, norms and argmax.
    let r_after = weaver_engine::moe::route_prof();
    let r_ns = r_after.0.saturating_sub(route_before.0);
    let r_calls = r_after.1.saturating_sub(route_before.1);
    let r_ms = r_ns as f64 / 1e6 / steps as f64;
    println!(
        "PROF {:<12} calls_per_tok={:<6.1} ms_per_tok={:>7.2} us_per_call={:>7.1}",
        "router",
        r_calls as f64 / steps as f64,
        r_ms,
        if r_calls > 0 {
            r_ns as f64 / 1e3 / r_calls as f64
        } else {
            0.0
        }
    );
    println!(
        "PROF host_ms_per_tok={:.2} (= {:.2} total - {:.2} device), of which router {:.2}, rest {:.2}",
        host,
        total,
        gpu_ms,
        r_ms,
        host - r_ms
    );
}

/// Launch overhead, isolated from the drive and the cache: the same expert blob
/// computed one expert at a time (two GEMVs each, one stream sync apiece) against
/// a whole layer's worth in one grouped pair of launches.
///
/// This is the number that decides whether batching a layer's experts can move
/// decode at all. If the grouped pair costs a fraction of the per-expert loop and
/// decode does not speed up, then compute was never the wall.
fn kernel_bench(layout: &q4::Layout, container: &Container, layers: usize, topk: usize) {
    let l = *layout;
    let mut blob = weaver_pager::align::AlignedBuf::new(l.blob_bytes());
    if container.read_blob(0, &mut blob).is_err() {
        eprintln!("  kernel bench: could not read blob 0");
        return;
    }
    let Some(dev) = gpu::alloc(l.blob_bytes()) else {
        eprintln!("  kernel bench: no VRAM for one blob");
        return;
    };
    if !gpu::copy_in(dev, blob.as_slice()) {
        gpu::free_ptr(dev);
        eprintln!("  kernel bench: copy failed");
        return;
    }
    let xh: Vec<f32> = (0..l.hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
    let xd: Vec<f32> = (0..topk * l.inter).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
    let gate: Vec<(u64, u64)> = (0..topk)
        .map(|_| (dev + l.gate_q() as u64, dev + l.gate_s() as u64))
        .collect();
    let down: Vec<(u64, u64)> = (0..topk)
        .map(|_| (dev + l.down_q() as u64, dev + l.down_s() as u64))
        .collect();
    let mut gu = vec![0.0f32; topk * 2 * l.inter];
    let mut yd = vec![0.0f32; topk * l.hidden];

    // Warm both paths once, so buffer allocation is not in the timed loop.
    let _ = gpu::q4_gemv(gate[0].0, gate[0].1, 2 * l.inter, l.hidden, l.group, &xh, &mut gu);
    let _ = gpu::q4_gemv_batch(&gate, 2 * l.inter, l.hidden, l.group, &xh, &mut gu);
    let _ = gpu::q4_gemv_batch_x(&down, l.hidden, l.inter, l.group, &xd, &mut yd);

    let t = Instant::now();
    for _ in 0..layers {
        for _ in 0..topk {
            let _ = gpu::q4_gemv(
                gate[0].0,
                gate[0].1,
                2 * l.inter,
                l.hidden,
                l.group,
                &xh,
                &mut gu[..2 * l.inter],
            );
            let _ = gpu::q4_gemv(
                down[0].0,
                down[0].1,
                l.hidden,
                l.inter,
                l.group,
                &xd[..l.inter],
                &mut yd[..l.hidden],
            );
        }
    }
    let single = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    for _ in 0..layers {
        let _ = gpu::q4_gemv_batch(&gate, 2 * l.inter, l.hidden, l.group, &xh, &mut gu);
        let _ = gpu::q4_gemv_batch_x(&down, l.hidden, l.inter, l.group, &xd, &mut yd);
    }
    let batch = t.elapsed().as_secs_f64() * 1e3;

    println!(
        "A2KERNEL single_ms={single:.1} batched_ms={batch:.1} calls_single={} calls_batched={} speedup={:.2}x",
        layers * topk * 2,
        layers * 2,
        single / batch.max(1e-9)
    );
    gpu::free_ptr(dev);
}

fn delta(a: PagingStats, b: PagingStats) -> PagingStats {
    PagingStats {
        hits: b.hits - a.hits,
        ram_hits: b.ram_hits - a.ram_hits,
        misses: b.misses - a.misses,
        bytes_read: b.bytes_read - a.bytes_read,
        wait_ns: b.wait_ns - a.wait_ns,
        prefetch_issued: b.prefetch_issued - a.prefetch_issued,
        prefetch_used: b.prefetch_used - a.prefetch_used,
        prefetch_wasted_bytes: b.prefetch_wasted_bytes - a.prefetch_wasted_bytes,
    }
}

/// Kept so `ResidentExperts` stays referenced from this binary's docs build.
#[allow(dead_code)]
fn _assert_resident_is_public(_: &ResidentExperts) {}
