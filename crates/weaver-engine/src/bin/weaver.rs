//! `weaver` CLI.
//!
//! ```text
//! weaver [--model DIR]                  # boot, setup, then interactive chat
//! weaver --prompt TEXT [--max 128]
//! weaver serve [--model DIR] [--port 8080]   # OpenAI-compatible endpoint
//! weaver pull <org/name>                # download from Hugging Face, pack if MoE
//! weaver import FILE.gguf|OLLAMA_MODEL  # GGUF (or an Ollama model) -> checkpoint directory
//! weaver inspect <checkpoint-dir>
//! weaver doctor                        # GPU, driver, memory, disks: which path will run
//! weaver generate <checkpoint-dir> [--ids 1,2,3] [--max 16] [--temp 0.8] [--paged SLOTS]
//!   `WEAVER_GPU=1` and `WEAVER_DENSE_Q4=1` give it the same 4-bit dense path as
//!   `weaver chat`/`serve`; `--dense-payload FILE` names a solved payload and
//!   implies 4-bit.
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
use weaver_engine::locate;
use weaver_engine::model::{Loaded, Model};
use weaver_engine::moe::Mlp;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Commands that print and exit end quietly when their reader goes away
    // (`weaver models | head`), as other command-line tools do. Rust ignores
    // SIGPIPE, so the next print panicked instead. `serve` and the chat keep
    // it ignored: a client hanging up must not take the server down.
    if matches!(
        args.first().map(String::as_str),
        Some("models" | "list" | "ls" | "doctor" | "inspect" | "help" | "-h" | "--help" | "-V" | "--version")
    ) {
        default_sigpipe();
    }
    if args.first().is_some_and(|a| a == "-h" || a == "--help") {
        help();
    }
    if args.first().is_some_and(|a| a == "-V" || a == "--version") {
        println!("weaver {} (build {})", env!("CARGO_PKG_VERSION"), env!("WEAVER_BUILD"));
        return;
    }
    // Everything below may load a model. The guard stops weaver with a message
    // before it runs the machine out of memory, instead of the kernel freezing
    // the desktop and then killing it (`weaver_engine::memguard`).
    if !matches!(
        args.first().map(String::as_str),
        Some("models" | "list" | "ls" | "doctor" | "help" | "update" | "upgrade")
    ) {
        weaver_engine::memguard::start();
    }
    let res = match args.first().map(|s| s.as_str()) {
        // Bare `weaver` is the chat loop; its options can follow directly.
        None => weaver_engine::chat::run(Vec::new()),
        Some("chat") => weaver_engine::chat::run(args[1..].to_vec()),
        Some("serve") => weaver_engine::chat::serve(args[1..].to_vec()),
        Some("pull") => weaver_engine::pull::run(&args[1..]),
        Some("doctor") => weaver_engine::doctor::run(),
        Some(a) if a.starts_with('-') => weaver_engine::chat::run(args.clone()),
        Some("import") => import_cmd(&args[1..]),
        Some("inspect") => args
            .get(1)
            .map(|d| inspect(Path::new(d)).map_err(|e| e.to_string()))
            .unwrap_or_else(usage),
        Some("generate") => args
            .get(1)
            .map(|d| generate_cmd(Path::new(d), &args[2..]).map_err(|e| e.to_string()))
            .unwrap_or_else(usage),
        Some("update") | Some("upgrade") => weaver_engine::update::run(&args[1..]),
        Some("models") | Some("list") | Some("ls") => weaver_engine::chat::models(args[1..].to_vec()),
        Some("help") => help(),
        // Anything else is a model's name: `weaver ornith`, `weaver qwen 4b`.
        Some(_) => {
            let words = args.iter().take_while(|a| !a.starts_with('-')).count();
            let query = args[..words].join(" ");
            weaver_engine::chat::run_named(&query, args[words..].to_vec())
        }
    };
    if let Err(e) = res {
        eprintln!("weaver: {e}");
        std::process::exit(1);
    }
}

/// Let SIGPIPE end the process, as it does for C programs.
fn default_sigpipe() {
    #[cfg(unix)]
    {
        extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        const SIGPIPE: i32 = 13;
        const SIG_DFL: usize = 0;
        // SAFETY: restores the default disposition before any thread starts.
        unsafe {
            signal(SIGPIPE, SIG_DFL);
        }
    }
}

fn print_usage() {
    eprintln!(
        "weaver {} — run large models on one consumer GPU

  weaver                    pick a model, then chat
  weaver <name>             chat with the model whose name matches, e.g. weaver ornith 35b
  weaver models             the models you have, by name
  weaver pull <org/name>    download a model from Hugging Face, e.g. weaver pull Qwen/Qwen3.5-4B
  weaver update             update weaver (--check only looks)
  weaver doctor             what this machine gives weaver; paste it into bug reports

more:
  weaver serve [OPTIONS]    OpenAI-compatible endpoint (--host, --port) for agents and apps
  weaver import FILE.gguf   make a GGUF, or an Ollama model by name, runnable
  weaver --prompt TEXT      one answer, then exit
  weaver chat --help        every chat option (context, sampling, system prompt, device)
  weaver inspect <name>     a checkpoint's shape
  weaver generate <name> [--ids 1,2,3] [--max N] [--temp F] [--paged SLOTS] [--dense-payload FILE]",
        env!("CARGO_PKG_VERSION")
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

/// `weaver import FILE.gguf [OUT_DIR]`: write a checkpoint directory (config,
/// tokenizer, a symlink to the GGUF) that every other command accepts.
fn import_cmd(args: &[String]) -> Result<(), String> {
    let Some(file) = args.first().filter(|a| !a.starts_with('-')) else {
        return Err("usage: weaver import FILE.gguf|OLLAMA_MODEL [--dir LIBRARY]\n  makes a GGUF runnable and adds it to the model list".into());
    };
    let library = flag(args, "--dir").map(PathBuf::from).unwrap_or_else(weaver_engine::gguf_import::library_dir);
    // A path names a GGUF on disk; anything else is tried as an Ollama model
    // (`qwen4:35b-a3b-q4_K_M`), whose weights are a hash-named blob.
    let dest = if Path::new(file).is_file() {
        weaver_engine::gguf_import::install(Path::new(file), &library)?
    } else if let Some(model) = weaver_engine::ollama::find(file) {
        weaver_engine::gguf_import::install_as(&model.blob, &library, &model.name, false)?
    } else {
        return Err(format!(
            "{file}: no such file, and no Ollama model by that name (list them with `ollama list`)"
        ));
    };
    println!("ready: {}\n  weaver --model {}", dest.display(), dest.display());
    Ok(())
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn inspect(dir: &Path) -> io::Result<()> {
    let cp = locate::resolve(&dir.to_string_lossy())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    // The block-level description first: read from metadata alone, for every
    // engine (docs/design/unified-engine.md, step 1).
    match weaver_engine::describe::ModelDesc::of_dir(&cp.dir) {
        Ok(d) => {
            println!("checkpoint   {}", cp.dir.display());
            print!("{d}");
            if d.engine != weaver_engine::describe::Engine::General {
                return Ok(());
            }
            println!();
        }
        Err(e) => eprintln!("weaver: no description for {}: {e}", cp.dir.display()),
    }
    // Inspect reads the weights only to count and name them, so it does not
    // need f32. The 4B checkpoint was OOM-killed at that width on a 15 GB box;
    // bf16 is lossless for a bf16 checkpoint, and no tensor value is printed.
    if std::env::var_os("WEAVER_HOST_BF16").is_none() {
        std::env::set_var("WEAVER_HOST_BF16", "1");
    }
    let packed = cp.experts.is_some();
    if !packed && weaver_engine::model::is_quantized_source(&cp.dir) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is a raw GPTQ checkpoint; its experts must be packed first with pack_q4",
                cp.dir.display()
            ),
        ));
    }
    // A packed dense half can be larger than this box's RAM (the 122B's is
    // 10.6 GB at bf16). Inspect prints counts, not values, so shedding each
    // layer to the card as it loads is free here and keeps the tool usable on
    // exactly the checkpoints whose geometry is worth looking at.
    if packed && std::env::var_os("WEAVER_SHED_ON_LOAD").is_none() {
        std::env::set_var("WEAVER_SHED_ON_LOAD", "1");
    }
    let l = if packed {
        Model::load_dense(&cp.dir)?
    } else {
        Model::load(&cp.dir)?
    };
    let c = &l.model.cfg;
    println!("checkpoint   {}", cp.dir.display());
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
    println!("params       {:.2} M", params_of(&l, packed) as f64 / 1e6);
    if let Some(container) = &cp.experts {
        let moe = (0..c.n_layers).filter(|&i| c.is_moe_layer(i)).count();
        // The container stores 4-bit blobs, not the f32 expert bytes
        // `packed_bytes` describes: printing that number read 37.75 MB for a
        // blob the packer wrote at 4.78 MiB.
        let blob = weaver_pager::q4::Layout::new(c.hidden, c.moe_intermediate, 128).blob_bytes();
        println!(
            "experts      packed container {} ({} layers x {} experts, {:.2} MiB per blob, {:.1} GB total)",
            container.display(),
            moe,
            c.n_experts,
            blob as f64 / (1u64 << 20) as f64,
            (blob as u64 * moe as u64 * c.n_experts as u64) as f64 / 1e9
        );
    } else if let Some(e) = &l.experts {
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

/// The parameter count to report. A packed checkpoint's routed experts are in
/// the container, not in the loaded dense half, so count them from the geometry.
fn params_of(l: &Loaded, packed: bool) -> u64 {
    let c = &l.model.cfg;
    if !packed {
        return l.params;
    }
    let moe = (0..c.n_layers).filter(|&i| c.is_moe_layer(i)).count() as u64;
    l.params + moe * c.n_experts as u64 * 3 * c.hidden as u64 * c.moe_intermediate as u64
}

fn generate_cmd(dir: &Path, args: &[String]) -> io::Result<()> {
    let cp = locate::resolve(&dir.to_string_lossy())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    if let Some(container) = &cp.experts {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is a packed checkpoint; run it with `weaver --dense {} --experts {}`",
                dir.display(),
                cp.dir.display(),
                container.display()
            ),
        ));
    }
    let dir = &cp.dir;
    // The same 4-bit dense path `chat` and `serve` take. It is opt-in here
    // because `generate` is a debug view: `WEAVER_GPU=1` puts the weights on the
    // card, `WEAVER_DENSE_Q4=1` sheds the dense half, and `--dense-payload
    // FILE` names a solved payload (which implies 4 bits). Without a payload the
    // cached recipe next to the checkpoint is used, exactly as chat does.
    let payload = flag(args, "--dense-payload").map(PathBuf::from);
    if payload.is_some() {
        std::env::set_var("WEAVER_DENSE_Q4", "1");
    }
    let q4 = std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false);
    let gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(false);
    let l = Model::load(dir)?;
    let Loaded { mut model, experts, .. } = l;
    if gpu && weaver_engine::gpu::init() {
        let n = model.upload_to_gpu();
        eprintln!("gpu: {n} tensors mirrored");
    }
    if q4 {
        if let Some((path, n)) = model.load_solved_dense_payload(dir, payload.as_deref())? {
            eprintln!("dense: {n} payloads from {}", path.display());
        }
        let (n, before) = model.shed_dense_to_q4();
        eprintln!(
            "dense half at 4 bits: {n} tensors, {:.0} -> {:.0} MiB vram",
            before as f64 / (1u64 << 20) as f64,
            weaver_engine::gpu::resident_bytes() as f64 / (1u64 << 20) as f64
        );
        let payload = model.dense_payload_device_bytes();
        if payload > 0 {
            eprintln!(
                "dense payload on card: {:.0} MiB",
                payload as f64 / (1u64 << 20) as f64
            );
        }
    }
    if gpu && weaver_engine::gpu::init() {
        if model.prepare_device_decode() {
            eprintln!("  device decode: engine ready");
        }
        let r = model.reserve_kv_mirrors();
        if r > 0 {
            eprintln!("  kv mirror reserved: {:.0} MiB", r as f64 / (1u64 << 20) as f64);
        }
    }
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
