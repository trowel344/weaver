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

fn tokens_for(vocab: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % vocab) as u32).collect()
}

/// Resident set size, MiB. The A2 path is bounded by RAM as well as VRAM, so the
/// budget has to be measured, not assumed: a 30B dense half as f32 is 5.8 GB and
/// this box has 15 GB total.
/// What `/proc/meminfo` says is free, in MiB. The RAM tier has to be sized from
/// this rather than from total RAM: the dense f32 half is 5.8 GB of the 15 GB.
fn mem_available_mib() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
        .map(|pages| pages * 4096.0 / MIB)
        .unwrap_or(0.0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dense = PathBuf::from(args.first().cloned().unwrap_or_else(|| {
        eprintln!("usage: bench_a2 <dense dir> <container> [cache_gib|auto] [prompt] [decode]");
        std::process::exit(2);
    }));
    let container_path = PathBuf::from(args.get(1).cloned().unwrap_or_default());
    let cache_arg = args.get(2).cloned().unwrap_or_else(|| "auto".into());
    let prompt: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let decode: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);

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

    // `auto` spends whatever VRAM the dense half did not take, minus slack for
    // the driver and for the user's other process (llama-server holds 1.1 GiB on
    // this box). Sizing right up to `free` makes the last `cudaMalloc`s fail.
    let slots = if cache_arg == "auto" {
        match gpu::mem_info() {
            Some((free, _)) if gpu::resident() > 0 => {
                // 256 MiB, not 512: with the dense half at 4 bits the cache is the
                // thing worth spending VRAM on, and every MiB is half a slot — the
                // difference between 5.09 and 5.40 GiB was 0.8 points of hit rate.
                ((free as i64 - (256 << 20)).max(0) as usize) / layout.blob_bytes()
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
        eprintln!("bench_a2: no cache slots at all; this run cannot page");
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
        Ok(v) if v == "auto" || v.is_empty() => match mem_available_mib() {
            Some(mib) => {
                let usable = (mib - 1500.0).max(0.0);
                ((usable * MIB) as usize / layout.blob_bytes()).min(total_blobs)
            }
            None => 0,
        },
        Ok(v) => {
            let gib: f64 = v.parse().unwrap_or(0.0);
            (((gib * (1u64 << 30) as f64) as usize) / layout.blob_bytes()).min(total_blobs)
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
    let prefetch_m: usize = std::env::var("WEAVER_PREFETCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut experts = experts.with_ram(ram_cap).with_prefetch(prefetch_m);
    if experts.prefetch_slots() > 0 {
        eprintln!(
            "  prefetch: {} staging slots, next-layer transition matrix trained online",
            experts.prefetch_slots()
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
    let toks = tokens_for(c.vocab, prompt);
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
    let rss_probe = std::env::var("WEAVER_A2_RSS").is_ok();
    if rss_probe {
        eprintln!("  rss after prefill: {:.0} MiB", rss_mib());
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
    let stream = tokens_for(c.vocab, prompt + decode);
    let mut next = argmax(&logits);
    let prof0 = gpu::prof_totals();
    let route0 = weaver_engine::moe::route_prof();
    let stage0 = weaver_engine::model::stage_prof();
    let t = Instant::now();
    let mut fed: Vec<u32> = Vec::with_capacity(decode);
    for i in 0..decode {
        let tok = if greedy { next } else { stream[prompt + i] };
        fed.push(tok);
        let l = model.forward(&[tok], &mut experts);
        next = argmax(&l);
    }
    let dt = t.elapsed().as_secs_f64();
    let s = experts.stats();

    // Park this conversation's KV: `toks` plus everything the loop read is
    // exactly what the cache now holds.
    if let Some(t) = kv_tier.as_mut() {
        let mut ctx = toks.clone();
        ctx.extend_from_slice(&fed);
        let rss_before = rss_mib();
        if rss_probe {
            eprintln!("  rss before park: {rss_before:.0} MiB, ctx {} tokens", ctx.len());
        }
        match t.put(&conv, std::mem::take(&mut model.cache), ctx.clone()) {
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

    println!(
        "A2TTFT ms={:.0} prompt={} experts_read={}",
        ttft,
        prompt,
        after_prefill.accesses()
    );
    let wait_ms = d.wait_ns as f64 / 1e6 / decode as f64;
    println!(
        "A2RESULT decode_tok_s={:.2} decode_ms={:.0} steps={} hit_rate={:.4} no_disk_rate={:.4} hits={} ram_hits={} disk_misses={} mb_per_tok={:.1} disk_gbs={:.2} wait_ms_per_tok={:.0} compute_ms_per_tok={:.0} batched_layers={} vram_used_mib={:.0} prefetch_issued={} prefetch_used={} prefetch_wasted_mb_tok={:.2}",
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
        d.prefetch_wasted_bytes as f64 / MIB / decode as f64
    );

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
