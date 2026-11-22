//! `weaver` CLI.
//!
//! ```text
//! weaver [--model DIR]                  # boot, setup, then interactive chat
//! weaver --prompt TEXT [--max 128]
//! weaver serve [--model DIR] [--port 8080]   # OpenAI-compatible endpoint
//! weaver inspect <checkpoint-dir>
//! weaver generate <checkpoint-dir> [--ids 1,2,3] [--max 16] [--temp 0.8] [--paged SLOTS]
//! ```
//!
//! With no subcommand `weaver` starts the terminal chat loop
//! (`weaver_engine::chat`), which also auto-detects a resident checkpoint.
//!
//! `--paged N` packs the checkpoint's experts into an `O_DIRECT` container and
//! runs the forward pass with only `N` experts resident at a time.

use std::io;
use std::path::{Path, PathBuf};

use weaver_engine::cfg::AttnKind;
use weaver_engine::expert::{self, ExpertSource, NoExperts, PagedExperts, write_container};
use weaver_engine::gen::{generate, GenConfig};
use weaver_engine::model::{Loaded, Model};
use weaver_engine::moe::Mlp;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "-h" || a == "--help") {
        help();
    }
    let res = match args.first().map(|s| s.as_str()) {
        // Bare `weaver` is the chat loop; its options can follow directly.
        None => weaver_engine::chat::run(Vec::new()),
        Some("chat") => weaver_engine::chat::run(args[1..].to_vec()),
        Some("serve") => weaver_engine::chat::serve(args[1..].to_vec()),
        Some(a) if a.starts_with('-') => weaver_engine::chat::run(args.clone()),
        Some("inspect") => args
            .get(1)
            .map(|d| inspect(Path::new(d)).map_err(|e| e.to_string()))
            .unwrap_or_else(usage),
        Some("generate") => args
            .get(1)
            .map(|d| generate_cmd(Path::new(d), &args[2..]).map_err(|e| e.to_string()))
            .unwrap_or_else(usage),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("weaver: {e}");
        std::process::exit(1);
    }
}

fn print_usage() {
    eprintln!(
        "usage:\n  \
         weaver [chat] [OPTIONS]             setup screens, then interactive chat\n  \
         weaver --prompt TEXT [OPTIONS]      one answer, then exit\n  \
         weaver serve [OPTIONS]              OpenAI-compatible HTTP endpoint\n  \
         weaver inspect <dir>\n  \
         weaver generate <dir> [--ids 1,2,3] [--max N] [--temp F] [--paged SLOTS]\n\n\
         chat options: weaver chat --help\n  \
         serve options: --host ADDR --port N"
    );
}

fn help() -> ! {
    print_usage();
    std::process::exit(0)
}

fn usage() -> Result<(), String> {
    print_usage();
    std::process::exit(2)
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn inspect(dir: &Path) -> io::Result<()> {
    let l = Model::load(dir)?;
    let c = &l.model.cfg;
    println!("checkpoint   {}", dir.display());
    println!("attention    {:?}", c.kind);
    println!("layers       {}  (hidden {}, heads {}, kv heads {}, head_dim {})", c.n_layers, c.hidden, c.n_heads, c.n_kv_heads, c.head_dim);
    if c.kind == AttnKind::Mla {
        println!("mla          q_lora {}, kv_lora {}, qk_nope {}, qk_rope {}, v_head {}", c.q_lora, c.kv_lora, c.qk_nope, c.qk_rope, c.v_head);
    }
    println!("vocab        {}", c.vocab);
    match c.n_experts {
        0 => println!("ffn          dense, intermediate {}", c.intermediate),
        n => {
            let sched: String = (0..c.n_layers).map(|i| if c.is_moe_layer(i) { 'M' } else { 'd' }).collect();
            // Report the shared expert from the loaded weights, not from
            // `n_shared_experts`: Qwen2-MoE has a shared expert without that key.
            let shared = l.model.layers.iter().find_map(|ly| match &ly.mlp {
                Mlp::Moe(p) => p.shared.as_ref().map(|s| s.gate.len() / c.hidden),
                _ => None,
            });
            let shared_desc = match shared {
                Some(w) => format!("shared expert {w} wide"),
                None => "no shared expert".to_string(),
            };
            println!(
                "ffn          {n} experts, top-{}, inter {}, {shared_desc}, scoring {:?}, norm_topk {}, scale {}",
                c.top_k, c.moe_intermediate, c.scoring, c.norm_topk_prob, c.routed_scaling
            );
            println!("schedule     {sched}  (M = MoE, d = dense)");
            if c.n_group > 1 {
                println!("grouping     {} groups, top-{}", c.n_group, c.topk_group);
            }
        }
    }
    println!("params       {:.2} M", l.params as f64 / 1e6);
    if let Some(e) = &l.experts {
        let bytes = e.n_layers() as f64 * e.n_experts() as f64 * expert::packed_bytes(c.hidden, c.moe_intermediate) as f64;
        println!(
            "experts      {} layers x {} experts, {:.2} MB packed ({:.2} MB per blob)",
            e.n_layers(),
            e.n_experts(),
            bytes / 1e6,
            expert::packed_bytes(c.hidden, c.moe_intermediate) as f64 / 1e6
        );
    }
    if l.unused.is_empty() {
        println!("tensors      all consumed");
    } else {
        println!("tensors      {} UNUSED:", l.unused.len());
        for n in l.unused.iter().take(12) {
            println!("               {n}");
        }
    }
    Ok(())
}

fn generate_cmd(dir: &Path, args: &[String]) -> io::Result<()> {
    let l = Model::load(dir)?;
    let Loaded { mut model, experts, .. } = l;
    let prompt: Vec<u32> = flag(args, "--ids")
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 3, 4]);
    let cfg = GenConfig {
        max_new: flag(args, "--max").and_then(|s| s.parse().ok()).unwrap_or(8),
        temperature: flag(args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        ..Default::default()
    };
    let slots = flag(args, "--paged").and_then(|s| s.parse::<usize>().ok());

    let mut noexp = NoExperts;
    match (experts, slots) {
        (Some(res), Some(n)) => {
            let tmp = tmp_path();
            let container = write_container(&tmp, &res)?;
            let c = &model.cfg;
            let mut paged = PagedExperts::new(container, c.hidden, c.moe_intermediate, c.n_experts, n);
            run(&mut model, &mut paged, &prompt, &cfg);
            std::fs::remove_file(&tmp).ok();
        }
        (Some(mut res), None) => run(&mut model, &mut res, &prompt, &cfg),
        (None, _) => run(&mut model, &mut noexp, &prompt, &cfg),
    }
    Ok(())
}

fn run(model: &mut Model, experts: &mut dyn ExpertSource, prompt: &[u32], cfg: &GenConfig) {
    let g = generate(model, experts, prompt, cfg);
    println!("prompt    {prompt:?}");
    println!("generated {:?}", g.tokens);
    println!("time      {:.2} ms/token (incl. prefill over {})", g.ms_per_token, g.prompt_len);
    let s = g.paging;
    if s.accesses() > 0 {
        println!(
            "paging    {} hits / {} misses ({:.1}% hit), {:.2} MB read",
            s.hits,
            s.misses,
            s.hit_rate() * 100.0,
            s.bytes_read as f64 / 1e6
        );
    }
}

fn tmp_path() -> PathBuf {
    std::env::temp_dir().join(format!(
        "weaver-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ))
}

// Keeps `expert` imported for the module path used above.
#[allow(dead_code)]
fn _unused() {
    let _ = expert::packed_bytes;
}
