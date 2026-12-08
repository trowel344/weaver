//! `weaver-chat`: text in, text out of a packed MoE checkpoint.
//!
//! ```text
//! weaver-chat <dense dir> <container> [--prompt TEXT] [--max N] [--temp F]
//!              [--top-p F] [--seed N] [--slots N] [--tokenizer DIR] [--raw]
//! ```
//!
//! The dense directory holds the non-expert weights (and, in the packed layout,
//! sits next to `tokenizer.json`); the container holds every expert at 4 bits.
//! `--raw` skips the ChatML wrapper, which is what an instruct checkpoint needs
//! to answer instead of continuing the prompt. Text is streamed as it is decoded,
//! holding back the bytes of a multi-byte character until they are complete.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::expert::{ExpertSource, Q4Paged};
use weaver_engine::gen::{sample, GenConfig, Rng};
use weaver_engine::gpu;
use weaver_engine::model::Model;
use weaver_engine::tokenizer::Tokenizer;
use weaver_pager::q4;
use weaver_pager::store::Container;

fn usage() -> ! {
    eprintln!(
        "usage: weaver-chat <dense dir> <container> [--prompt TEXT] [--max N] [--temp F]\n\
         \x20                  [--top-p F] [--seed N] [--slots N] [--tokenizer DIR] [--raw]\n\
         \x20                  [--kv-tier DIR] [--conversation ID]"
    );
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
    }
    let mut positional: Vec<String> = Vec::new();
    let mut prompt = String::from("In two sentences, why is the sky blue?");
    let mut max_new = 96usize;
    let mut temperature = 0.7f32;
    let mut top_p = 0.9f32;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut chat = true;
    let mut slots_flag: Option<usize> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut ids_mode = false;
    let mut think = true;
    let mut logits_path: Option<PathBuf> = None;
    let mut kv_dir: Option<PathBuf> = None;
    let mut conv_id = String::from("chat");

    let mut i = 0;
    while i < args.len() {
        let take = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_default() };
        match args[i].as_str() {
            "--prompt" => {
                prompt = take(i);
                i += 1;
            }
            "--max" => {
                max_new = take(i).parse().unwrap_or(max_new);
                i += 1;
            }
            "--temp" => {
                temperature = take(i).parse().unwrap_or(temperature);
                i += 1;
            }
            "--top-p" => {
                top_p = take(i).parse().unwrap_or(top_p);
                i += 1;
            }
            "--seed" => {
                seed = take(i).parse().unwrap_or(seed);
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
            "--raw" => chat = false,
            "--ids" => ids_mode = true,
            "--no-think" => think = false,
            "--logits" => {
                logits_path = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--kv-tier" => {
                kv_dir = Some(PathBuf::from(take(i)));
                i += 1;
            }
            "--conversation" => {
                conv_id = take(i);
                i += 1;
            }
            other if other.starts_with("--") => {
                eprintln!("weaver-chat: unknown flag {other}");
                usage();
            }
            _ => positional.push(args[i].clone()),
        }
        i += 1;
    }
    if positional.len() < 2 {
        usage();
    }
    let dense = PathBuf::from(&positional[0]);
    let container_path = PathBuf::from(&positional[1]);

    if ids_mode {
        let tk = Tokenizer::open(tokenizer_dir.as_deref().unwrap_or(&dense)).expect("tokenizer");
        let text = if chat {
            format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{}",
                if think { "" } else { " thinking\n\n</think>\n\n" }
            )
        } else {
            prompt.clone()
        };
        let ids = tk.encode(&text);
        println!("{ids:?}");
        eprintln!("round trip: {:?}", tk.decode(&ids));
        return;
    }

    let loaded = Model::load_dense(&dense).expect("load dense weights");
    let mut model = loaded.model;
    let c = model.cfg.clone();
    let use_gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
    if use_gpu {
        model.upload_to_gpu();
    }
    // Dense half at 4 bits on the device, if asked: this has to happen before the
    // cache is sized, because the point is the VRAM it frees.
    if std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false) {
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

    // The device decode's buffers and the planned context's KV mirror go on the
    // card before the expert cache is sized, as in `weaver` and the A2 bench.
    // Sizing the cache first left 4 MiB free on the 35B: the engine could not
    // start and every token decoded on the host (3.5 vs 15 tok/s).
    if gpu::resident() > 0 {
        if model.prepare_device_decode() {
            eprintln!("  device decode: engine ready");
        }
        let r = model.reserve_kv_mirrors();
        if r > 0 {
            eprintln!("  kv mirror reserved: {:.0} MiB", r as f64 / (1u64 << 20) as f64);
        }
    }
    // The cache is whatever VRAM is left, minus the driver slack and what the
    // engine still needs (`budget::expert_vram_bytes`).
    let slots = slots_flag
        .unwrap_or_else(|| match gpu::mem_info() {
            Some((free, _)) if gpu::resident() > 0 => {
                weaver_engine::budget::expert_vram_bytes(
                    free as i64,
                    &c,
                    gpu::kv_plan_tokens(),
                    model.cache_width(),
                    gpu::attn_bytes() as u64,
                ) / layout.blob_bytes()
            }
            _ => 64,
        })
        .max(1);
    let container = Container::open(&container_path, layout.blob_bytes()).expect("open container");
    let mut experts = Q4Paged::new(container, layout, c.n_experts, slots, use_gpu);

    let tk = Tokenizer::open(tokenizer_dir.as_deref().unwrap_or(&dense)).expect("tokenizer");

    // ChatML is what the checkpoint's chat template renders; the special tokens
    // are in the vocabulary, so this is a plain string, not a template engine.
    // `--no-think` closes the empty reasoning block up front, which is what the
    // checkpoint's own template does for `enable_thinking=false`; otherwise a
    // 96-token budget is spent entirely inside ` thinking` and the answer never
    // starts.
    let text = if chat {
        format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{}",
            if think { "" } else { " thinking\n\n</think>\n\n" }
        )
    } else {
        prompt.clone()
    };
    let ids = tk.encode(&text);
    assert!(!ids.is_empty(), "prompt tokenized to nothing");
    eprintln!(
        "  {} prompt tokens, vocab {}, cache {} slots ({:.2} GiB)",
        ids.len(),
        tk.vocab_len(),
        experts.cap(),
        experts.cache_bytes() as f64 / (1u64 << 30) as f64
    );

    // The conversation tier: promote this id, prefill what is new, and park it
    // again at the end. Only a strict prefix can be resumed (see `resume_prefix`).
    let mut kv_tier = match &kv_dir {
        Some(dir) => Some(
            weaver_engine::kvtier::KvTier::open(
                dir,
                weaver_engine::kvtier::KvShape::of(&c),
                weaver_engine::kvtier::budget_from_env("WEAVER_KV_RAM_MIB", 3072),
                weaver_engine::kvtier::budget_from_env("WEAVER_KV_VRAM_MIB", 0),
                8,
            )
            .expect("open kv tier"),
        ),
        None => None,
    };
    let resume = match kv_tier.as_mut() {
        Some(t) => {
            let got = t.take(&conv_id).expect("kv promote");
            if let Some((_, ctx, tier)) = &got {
                eprintln!(
                    "  KV: promoted {} tokens from {:?}, {} new to prefill",
                    ctx.len(),
                    tier,
                    ids.len() as i64 - ctx.len() as i64
                );
            }
            got.map(|(cache, ctx, _)| (cache, ctx))
        }
        None => None,
    };
    let start = weaver_engine::gen::resume_prefix(&mut model, &ids, resume);
    let rest = &ids[start..];
    if let Some(path) = &logits_path {
        // Raw f32 logits for the last prompt position: the same weights through a
        // different precision can be compared exactly instead of by eye.
        let logits = model.forward(rest, &mut experts);
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, &bytes).expect("write logits");
        eprintln!("  logits: {} values -> {}", logits.len(), path.display());
        return;
    }
    let t0 = Instant::now();
    let mut logits = model.forward(&ids, &mut experts);
    let ttft = t0.elapsed().as_secs_f64();

    let cfg = GenConfig { max_new, temperature, top_p, seed };
    let mut rng = Rng::new(seed);
    let mut out: Vec<u8> = Vec::new();
    let mut shown = 0usize;
    let t1 = Instant::now();
    let mut n = 0usize;
    let mut fed: Vec<u32> = Vec::with_capacity(max_new);
    print!("assistant> ");
    let _ = std::io::stdout().flush();
    for _ in 0..max_new {
        let tok = sample(&logits, &cfg, &mut rng);
        if tk.eos.contains(&tok) {
            break;
        }
        out.extend_from_slice(&tk.decode_bytes(&[tok]));
        // A multi-byte character can straddle two tokens; print only whole ones.
        loop {
            match std::str::from_utf8(&out[shown..]) {
                Ok(s) => {
                    if !s.is_empty() {
                        print!("{s}");
                        let _ = std::io::stdout().flush();
                    }
                    shown = out.len();
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    if good == 0 {
                        break;
                    }
                    print!("{}", std::str::from_utf8(&out[shown..shown + good]).unwrap());
                    let _ = std::io::stdout().flush();
                    shown += good;
                }
            }
        }
        n += 1;
        if n == max_new {
            break;
        }
        fed.push(tok);
        logits = model.forward(&[tok], &mut experts);
    }
    let dt = t1.elapsed().as_secs_f64();
    println!();

    let s = experts.stats();
    if let Some(t) = kv_tier.as_mut().filter(|_| model.can_park()) {
        let mut ctx = ids.clone();
        ctx.extend_from_slice(&fed);
        match t.put(&conv_id, model.take_cache(), ctx) {
            Ok(tier) => {
                let st = t.stats();
                eprintln!(
                    "  KV: {} kept at {:?}; ram {:.0} MiB, vram {:.0} MiB, ssd {:.0} MiB, {:.0} ms promoting",
                    conv_id,
                    tier,
                    st.ram_bytes as f64 / (1u64 << 20) as f64,
                    st.vram_bytes as f64 / (1u64 << 20) as f64,
                    st.ssd_bytes as f64 / (1u64 << 20) as f64,
                    st.promote_ms
                );
            }
            Err(e) => eprintln!("  KV: not stored: {e}"),
        }
    }
    eprintln!(
        "  {n} tokens in {dt:.2}s = {:.2} tok/s, ttft {ttft:.2}s, hit rate {:.1}%, {:.0} MB read, eos {}",
        n as f64 / dt.max(1e-9),
        s.hit_rate() * 100.0,
        s.bytes_read as f64 / 1e6,
        if n < max_new { "hit" } else { "not reached" }
    );
}
