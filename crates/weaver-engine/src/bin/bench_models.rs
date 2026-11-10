//! Wall-clock bench for the CPU engine against the real tiny fixtures.
//!
//! Prints TTFT (prefill of the whole prompt) and decode throughput measured
//! separately, because they scale with different things: prefill with prompt
//! length, decode with context length and cache misses.
//!
//! Everything here is single-threaded f32 on the CPU. The fixtures are 1M-20M
//! parameter `hf-internal-testing` checkpoints with real tensor layouts, so the
//! *numbers* describe this engine on this box, not a 16B MoE.
//!
//!     cargo run --release --offline -p weaver-engine --bin bench_models

use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::cfg::{ArchConfig, AttnKind, LayerKind};
use weaver_engine::expert::{self, ExpertSource, NoExperts, PagedExperts};
use weaver_engine::gen::argmax;
use weaver_engine::model::{Loaded, Model};

const FAMILIES: [&str; 8] = [
    "LlamaForCausalLM",
    "MixtralForCausalLM",
    "OLMoEForCausalLM",
    "Qwen2MoEForCausalLM",
    "Qwen3MoeForCausalLM",
    "DeepseekV3ForCausalLM",
    // Real trained checkpoints, not tiny fixtures.
    "SmolLM2-135M",
    "Qwen2.5-0.5B",
];

const PROMPTS: [usize; 4] = [8, 64, 256, 512];
const DECODE: usize = 32;

fn tokens_for(vocab: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % vocab) as u32).collect()
}

/// KV bytes for one token, from the cache layout each attention kind uses.
/// Linear-attention layers hold a fixed recurrent state and no per-token cache.
fn kv_bytes_per_token(c: &ArchConfig) -> usize {
    let per_layer: usize = (0..c.n_layers)
        .map(|i| match (c.layer_kind(i), c.kind) {
            (LayerKind::Linear, _) => 0,
            (_, AttnKind::Gqa) => 2 * c.n_kv_heads * c.head_dim,
            (_, AttnKind::Mla) => c.n_heads * (c.qk_nope + c.v_head) + c.qk_rope,
        })
        .sum();
    per_layer * 4
}

fn max_positions(dir: &std::path::Path) -> Option<usize> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let j = weaver_model::json::Json::parse(&text).ok()?;
    j.get("max_position_embeddings").and_then(|v| v.as_usize())
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/hf");
    println!(
        "{:<22} {:>9} {:>7} {:>7} {:>9} {:>13} {:>10}",
        "family", "params", "maxpos", "prompt", "TTFT ms", "decode tok/s", "kv B/tok"
    );

    for family in FAMILIES {
        let dir = root.join(family);
        if !dir.join("config.json").exists() {
            println!("{family:<22} (no fixture)");
            continue;
        }
        let Loaded { mut model, mut experts, params, .. } = Model::load(&dir).unwrap();
        let c = model.cfg.clone();
        let maxpos = max_positions(&dir).unwrap_or(0);
        let kv = kv_bytes_per_token(&c);
        let mut noexp = NoExperts;

        // WEAVER_GPU=1 mirrors the weights into VRAM and checks the result
        // against the CPU path before timing anything.
        if std::env::var("WEAVER_GPU").is_ok() && experts.is_none() {
            let tensors = model.upload_to_gpu();
            let bytes = weaver_engine::gpu::resident_bytes();
            let mi = 1024.0 * 1024.0;
            eprintln!(
                "  GPU {family}: {tensors} tensors, {:.0} MiB resident",
                bytes as f64 / mi
            );
            let toks = tokens_for(c.vocab, 8);
            let t = Instant::now();
            let vram = {
                let ex: &mut dyn ExpertSource = match experts.as_mut() {
                    Some(r) => r,
                    None => &mut noexp,
                };
                model.forward(&toks, ex)
            };
            let vram_ms = t.elapsed().as_secs_f64() * 1e3;
            model.reset();
            let mut cpu_model = Model::load(&dir).unwrap().model;
            let t = Instant::now();
            let cpu = cpu_model.forward(&toks, &mut noexp);
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
            let d = vram
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "      parity cpu-vs-vram max|diff| {d:.3e}   prefill8 vram {vram_ms:.1} ms vs cpu {cpu_ms:.1} ms ({:.1}x)",
                cpu_ms / vram_ms
            );
        }

        // One warmup pass so the first timed row isn't paying for lazy setup.
        {
            let ex: &mut dyn ExpertSource = match experts.as_mut() {
                Some(r) => r,
                None => &mut noexp,
            };
            model.forward(&tokens_for(c.vocab, 8), ex);
            model.reset();
        }

        // Real checkpoints are 100-600M params, where a 512-token f32 prefill on
        // one CPU thread takes minutes. Give them shorter sequences.
        let big = params > 100_000_000;
        let prompts: &[usize] = if big { &PROMPTS[..2] } else { &PROMPTS };
        let steps = if big { 8 } else { DECODE };
        for &p in prompts.iter() {
            model.reset();
            let toks = tokens_for(c.vocab, p);

            let t = Instant::now();
            let logits = {
                let ex: &mut dyn ExpertSource = match experts.as_mut() {
                    Some(r) => r,
                    None => &mut noexp,
                };
                model.forward(&toks, ex)
            };
            let ttft = t.elapsed().as_secs_f64() * 1e3;

            let mut next = argmax(&logits);
            let td = Instant::now();
            for _ in 0..steps {
                let l = {
                    let ex: &mut dyn ExpertSource = match experts.as_mut() {
                        Some(r) => r,
                        None => &mut noexp,
                    };
                    model.forward(&[next], ex)
                };
                next = argmax(&l);
            }
            let tps = steps as f64 / td.elapsed().as_secs_f64();

            println!(
                "{family:<22} {:>9} {:>7} {:>7} {:>9.2} {:>13.1} {:>10}",
                params, maxpos, p, ttft, tps, kv
            );
        }
    }

    // Paging: same prompt, two cache sizes. 2 slots forces an eviction per
    // expert read; full residency should be hit-only after the first pass.
    println!(
        "\n{:<22} {:>6} {:>9} {:>13} {:>8} {:>7} {:>9}",
        "paged", "slots", "TTFT ms", "decode tok/s", "hits", "misses", "MB read"
    );
    for family in FAMILIES {
        let dir = root.join(family);
        if !dir.join("config.json").exists() {
            continue;
        }
        let probe = Model::load(&dir).unwrap();
        let (c, Some(res)) = (probe.model.cfg.clone(), probe.experts.as_ref()) else {
            println!("{family:<22} {:>6}  dense model, no experts to page", "-");
            continue;
        };
        for slots in [2usize, c.n_experts * c.n_layers] {
            // `Container` owns its file handle and is not `Clone`, so each slot
            // count gets a freshly packed file.
            let mut tmp = std::env::temp_dir();
            tmp.push(format!("weaver-bench-{}-{}-{}.bin", family, slots, std::process::id()));
            let container = expert::write_container(&tmp, res).expect("pack container");
            let Loaded { mut model, .. } = Model::load(&dir).unwrap();
            let mut paged =
                PagedExperts::new(container, c.hidden, c.moe_intermediate, c.n_experts, slots);
            let toks = tokens_for(c.vocab, 64);

            let t = Instant::now();
            let logits = model.forward(&toks, &mut paged);
            let ttft = t.elapsed().as_secs_f64() * 1e3;
            let before = paged.stats();

            let mut next = argmax(&logits);
            let td = Instant::now();
            for _ in 0..DECODE {
                let l = model.forward(&[next], &mut paged);
                next = argmax(&l);
            }
            let tps = DECODE as f64 / td.elapsed().as_secs_f64();
            let s = paged.stats();
            println!(
                "{family:<22} {:>6} {:>9.2} {:>13.1} {:>8} {:>7} {:>9.1}",
                slots,
                ttft,
                tps,
                s.hits - before.hits,
                s.misses - before.misses,
                (s.bytes_read - before.bytes_read) as f64 / 1e6
            );
            std::fs::remove_file(&tmp).ok();
        }
    }
}
