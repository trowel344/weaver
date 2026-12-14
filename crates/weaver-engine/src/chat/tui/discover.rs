#![allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(crate) struct ModelInfo {
    pub(crate) arch: String,
    pub(crate) attention: String,
    pub(crate) layers: usize,
    pub(crate) vocab: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) max_ctx: Option<usize>,
    pub(crate) bytes: u64,
    /// Total parameters, in billions, from the shape in `config.json`. Experts
    /// count here even though a token only reads the routed ones.
    pub(crate) params: f64,
    /// Experts a token is routed to (0 for a dense model).
    pub(crate) active: usize,
    pub(crate) instruct: bool,
}

#[derive(Clone)]
pub(crate) struct ModelEntry {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) packed: Option<(PathBuf, PathBuf)>,
    pub(crate) info: Result<ModelInfo, String>,
    pub(crate) custom: bool,
    /// A GGUF file not imported yet: listed so it does not silently vanish; the
    /// profile gives the `weaver import` command that makes it runnable.
    pub(crate) gguf: bool,
    /// The name to import under when `path` is a blob named by hash (Ollama's
    /// store), rather than a file whose stem is the model name.
    pub(crate) import_name: Option<String>,
    /// A checkpoint that is only missing a separately published part (Qwen4's
    /// n-gram table). It stays in the list so the reason is visible.
    pub(crate) partial: bool,
}


pub(crate) fn discover(opts: &Opts) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    if let (Some(dense), Some(experts)) = (&opts.dense, &opts.experts) {
        push_packed(&mut out, &mut seen, dense.clone(), experts.clone());
    }
    if let Some(model) = &opts.model {
        push_dense(&mut out, &mut seen, model.clone());
    }
    if let Some(model) = detect_model() {
        push_dense(&mut out, &mut seen, model);
    }
    // `WEAVER_MODEL` is the user's explicit choice, so it belongs in the list
    // even when it lives outside every scanned root.
    if let Ok(model) = std::env::var("WEAVER_MODEL") {
        let path = PathBuf::from(model);
        if path.join("config.json").is_file() {
            push_dense(&mut out, &mut seen, path);
        }
    }

    for (root, depth) in discovery_roots() {
        scan_root(&root, depth, &mut out, &mut seen);
    }

    // Packed checkpoints keep their dense half at `<dir>/dense` beside the
    // expert container. The generic scan above catches these wherever they
    // live; this keeps the historical `target/*/dense` layout working even
    // when `target` is not itself a discovery root.
    // The packed models live in the source tree's `target/`, which is only
    // "target" when weaver is started from the repository root. An installed
    // binary (cargo install) remembers where it was built, so its own tree's
    // packed models are offered from any directory.
    let built_target = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
    let built_target = fs::canonicalize(&built_target).unwrap_or(built_target);
    let mut targets = vec![PathBuf::from("target")];
    if built_target.is_dir() {
        targets.push(built_target);
    }
    for target in targets {
        // An unpacked checkpoint can sit straight in `target/<name>` rather
        // than under `target/hf`, and `scan_root(".", 1)` stops at `target/`
        // itself. Without this, the depth-mixed family (`target/inkling2mini`)
        // was never offered, while its random-weight test fixture under
        // `target/hf` was.
        scan_root(&target, 1, &mut out, &mut seen);
        if let Ok(entries) = fs::read_dir(&target) {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path().join("dense"))
            .filter(|p| p.join("config.json").is_file())
            .collect();
        dirs.sort();
        for dense in dirs {
            let experts = dense
                .parent()
                .map(|p| p.join("experts.q4"))
                .filter(|p| p.is_file());
            if let Some(experts) = experts {
                push_packed(&mut out, &mut seen, dense, experts);
            }
        }
    }
    }

    // A checkpoint unpacked into the working directory, or one directory
    // below it, is what most people mean by "it is right here".
    scan_root(Path::new("."), 1, &mut out, &mut seen);
    push_ollama(&mut out, &mut seen);

    out.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    // Entries that cannot load (test fixtures without a tokenizer, GGUF
    // downloads) made most of the list read "Error" and hid the models that
    // work. They are left out unless WEAVER_SHOW_ALL=1, and the custom entry
    // says how many were.
    let before = out.len();
    if !std::env::var("WEAVER_SHOW_ALL").map(|v| v == "1").unwrap_or(false) {
        out.retain(|e| (e.info.is_ok() || e.gguf || e.partial) && !is_test_fixture(&e.path));
    }
    let hidden = before - out.len();
    let hint = if hidden == 0 {
        "enter a checkpoint path".to_string()
    } else {
        format!(
            "enter a checkpoint path ({hidden} unusable checkpoint{} hidden: test fixtures, GGUF; WEAVER_SHOW_ALL=1 lists them)",
            if hidden == 1 { "" } else { "s" }
        )
    };
    out.push(ModelEntry {
        name: "Custom checkpoint…".into(),
        path: PathBuf::new(),
        packed: None,
        info: Err(hint),
        custom: true,
        gguf: false,
        import_name: None,
        partial: false,
    });
    out
}

/// A random-weight checkpoint kept for the tests (`target/hf/tiny-*`). It
/// carries a real tokenizer and loads like any other model, so `runnable`
/// cannot tell it apart; offered in the picker it answers with token soup.
pub(crate) fn is_test_fixture(path: &Path) -> bool {
    // The GGUF tests' fixtures (`target/gguf_fixtures`, `target/gguf_ref`).
    if path.ancestors().any(|a| {
        matches!(a.file_name().and_then(|s| s.to_str()), Some("gguf_fixtures" | "gguf_ref"))
            && a.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()) == Some("target")
    }) {
        return true;
    }
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    name.starts_with("tiny-")
        && path.ancestors().skip(1).any(|a| {
            a.file_name().and_then(|s| s.to_str()) == Some("hf")
                && a.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()) == Some("target")
        })
}

/// Search `root` for directories holding a `config.json`. A directory that
/// looks like a checkpoint is consumed whole: its subdirectories are not
/// searched again, so a snapshot is never listed once per nested folder.
pub(crate) fn scan_root(
    root: &Path,
    depth: usize,
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
) {
    if !root.is_dir() {
        return;
    }
    if push_checkpoint(root, out, seen) || push_gguf(root, out, seen) || depth == 0 {
        return;
    }

    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        // `blobs` is the HuggingFace content store: every file in it is named
        // by hash and none of them is a config.json. Hidden directories are
        // caches, VCS metadata, or the like.
        if name.starts_with('.') || name == "blobs" || name == "node_modules" {
            continue;
        }
        scan_root(&dir, depth - 1, out, seen);
    }
}

/// Add `dir` if it is a checkpoint, and report whether it was. A packed
/// checkpoint is a `dense` directory with an `experts.q4` beside it.
pub(crate) fn push_checkpoint(
    dir: &Path,
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    if !hf_snapshot_is_current(dir) {
        return true;
    }
    // An imported mixture of experts keeps its source config at the top and its
    // packed form in `dense/` beside `experts.q4`. Load the packed form, as
    // `--model` does (`locate::resolve`): listed as a plain checkpoint, the
    // picker and `weaver serve` read the whole GGUF into RAM, and Qwen4-35B-A3B
    // grew past 11 GB of anonymous memory and was OOM-killed.
    let inner = dir.join("dense");
    let beside = dir.join("experts.q4");
    if inner.join("config.json").is_file() && beside.is_file() {
        push_packed(out, seen, inner, beside);
        return true;
    }
    let packed = dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|name| *name == "dense")
        .and_then(|_| dir.parent())
        .map(|p| p.join("experts.q4"))
        .filter(|p| p.is_file());
    match packed {
        Some(experts) => push_packed(out, seen, dir.to_path_buf(), experts),
        None => push_dense(out, seen, dir.to_path_buf()),
    }
    true
}

pub(crate) fn push_dense(out: &mut Vec<ModelEntry>, seen: &mut HashSet<PathBuf>, path: PathBuf) {
    let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    if !seen.insert(key) {
        return;
    }
    let info = runnable(&path, false).and_then(|()| inspect_dir(&path, 0));
    let partial = info
        .as_ref()
        .err()
        .is_some_and(|e| crate::qwen4::is_missing_ngram(e));
    out.push(ModelEntry {
        name: model_name(&path),
        info,
        path,
        packed: None,
        custom: false,
        gguf: false,
        import_name: None,
        partial,
    });
}

pub(crate) fn push_packed(
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
    dense: PathBuf,
    experts: PathBuf,
) {
    let key = fs::canonicalize(&dense).unwrap_or_else(|_| dense.clone());
    if !seen.insert(key) {
        return;
    }
    let extra = fs::metadata(&experts).map(|m| m.len()).unwrap_or(0);
    // `<packed dir>/name.txt`, when present, is the model's real name: the
    // directory is named for scripts (`target/ornith35b`), and next to a GGUF
    // download called `ornith-1.5-35b` that short name read as a different,
    // lesser entry than the broken one.
    let label = dense
        .parent()
        .and_then(|p| fs::read_to_string(p.join("name.txt")).ok())
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty() && t.len() <= 80);
    let name = label.unwrap_or_else(|| {
        dense
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("packed model")
            .to_string()
    });
    out.push(ModelEntry {
        name,
        info: runnable(&dense, true).and_then(|()| inspect_dir(&dense, extra)),
        path: dense.clone(),
        packed: Some((dense, experts)),
        custom: false,
        gguf: false,
        import_name: None,
        partial: false,
    });
}

/// Whether a listed checkpoint can actually be loaded, checked when the list is
/// built rather than after the user picks it. A `config.json` alone is not a
/// checkpoint: the test fixtures under `target/hf` have no tokenizer, a GGUF
/// download has a config beside weights this engine does not read, and a
/// packed model needs its tokenizer next to `dense/`.
pub(crate) fn runnable(dir: &Path, packed: bool) -> Result<(), String> {
    if !packed && crate::model::is_quantized_source(dir) {
        return Err(format!(
            "raw GPTQ checkpoint: run pack_q4 first ({})",
            dir.display()
        ));
    }
    let files: Vec<String> = fs::read_dir(dir)
        .map(|it| it.flatten().filter_map(|e| e.file_name().into_string().ok()).collect())
        .unwrap_or_default();
    // The weights first: a GGUF download usually has no tokenizer.json either,
    // and "no tokenizer" sent people looking for the wrong problem.
    if !files.iter().any(|f| f.ends_with(".safetensors")) {
        match crate::qwen4::Config::from_dir(dir) {
            // A qwen4exp GGUF is read in place; it has no safetensors.
            Ok(Some(_)) => {}
            Ok(None) => {
                if files.iter().any(|f| f.ends_with(".gguf")) {
                    return Err("GGUF weights: Weaver reads qwen4exp GGUFs in place; other architectures need safetensors (or a packed checkpoint)".into());
                }
                return Err(format!("no *.safetensors in {}", dir.display()));
            }
            // Keep the real reason: usually Qwen4's second split file.
            Err(e) => return Err(e),
        }
    }
    let tok_dir = if packed { dir.parent().unwrap_or(dir) } else { dir };
    if !dir.join("tokenizer.json").is_file() && !tok_dir.join("tokenizer.json").is_file() {
        return Err(format!(
            "no tokenizer.json in {} (a test fixture, or the tokenizer was not copied next to the weights)",
            tok_dir.display()
        ));
    }
    Ok(())
}

pub(crate) fn inspect_dir(dir: &Path, extra_bytes: u64) -> Result<ModelInfo, String> {
    // qwen4exp is a GGUF-only hybrid MoE; its config lives in the GGUF header.
    if let Ok(Some(c)) = crate::qwen4::Config::from_dir(dir) {
        let attention = if c.linear.iter().any(|l| *l) {
            "GQA + GatedDeltaNet"
        } else {
            "GQA"
        };
        return Ok(ModelInfo {
            arch: format!("MoE · {} experts · hybrid SSM", c.n_experts),
            attention: attention.into(),
            layers: c.n_layers,
            vocab: c.vocab,
            kv_heads: c.n_kv,
            head_dim: c.head_dim,
            max_ctx: Some(c.max_ctx),
            bytes: dir_bytes(dir).saturating_add(extra_bytes),
            params: c.params as f64 / 1e9,
            active: c.top_k,
            instruct: true,
        });
    }
    // The depth-mixed family (Inkling 2) has its own config shape and decoder;
    // `ArchConfig` does not parse it, and should not have to.
    if let Ok(Some(c)) = crate::loopedtrans::LoopConfig::from_dir(dir) {
        // Attention is GQA; the MLP is experts only, so the dense backbone is
        // the projections plus the embedding table.
        let h = c.hidden as f64;
        let attn = 2.0 * h * h + 2.0 * (c.kv_heads * c.head_dim) as f64 * h;
        let expert = 3.0 * h * c.inter as f64;
        let base = c.n_layers as f64 * attn + 2.0 * c.vocab as f64 * h;
        let params = base + c.n_layers as f64 * c.n_experts as f64 * expert;
        return Ok(ModelInfo {
            arch: format!("MoE · {} experts · depth-mixed", c.n_experts),
            attention: "GQA + sliding window".into(),
            layers: c.n_layers,
            vocab: c.vocab,
            // Only the full-attention layers keep a long KV; the window layers
            // hold at most `window` rows, so the context-cost estimate counts
            // the full layers' applications (loop passes included).
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            max_ctx: Some(c.max_ctx),
            // The experts live in `<dir>-nat.bin` beside the checkpoint.
            bytes: dir_bytes(dir).saturating_add(extra_bytes).saturating_add(beside(dir, "-nat.bin")),
            params: params / 1e9,
            active: c.top_k,
            instruct: true,
        });
    }
    let cfg = ArchConfig::from_dir(dir).map_err(|e| e.to_string())?;
    cfg.validate()?;

    let text = fs::read_to_string(dir.join("config.json")).unwrap_or_default();
    let json = Json::parse(&text).ok();
    let source = json
        .as_ref()
        .and_then(|j| j.get("_name_or_path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let max_ctx = json
        .as_ref()
        .and_then(|j| j.get("max_position_embeddings"))
        .and_then(|v| v.as_usize())
        .or_else(|| {
            json.as_ref()
                .and_then(|j| j.get("text_config"))
                .and_then(|j| j.get("max_position_embeddings"))
                .and_then(|v| v.as_usize())
        });

    let name = format!("{} {source}", dir.display()).to_ascii_lowercase();
    let instruct = ["instruct", "chat", "assistant"]
        .iter()
        .any(|needle| name.contains(needle))
        || reasoning_template(dir);
    let attention = match cfg.kind {
        // Linear-attention layers between the full ones (3 : 1 on Ornith).
        AttnKind::Gqa if cfg.linear_layers.iter().any(|l| *l) => "GQA + GatedDeltaNet",
        AttnKind::Gqa => "GQA",
        AttnKind::Mla => "MLA",
    };
    let arch = if cfg.n_experts == 0 {
        "Dense".to_string()
    } else {
        format!("MoE · {} experts", cfg.n_experts)
    };

    let h = cfg.hidden as f64;
    let l = cfg.n_layers as f64;
    let v = cfg.vocab as f64;
    // A dense layer holds four attention projections and a gated MLP; a MoE
    // layer swaps that MLP for its experts. Counting every expert keeps a
    // 128-expert checkpoint from looking like a 2B dense one.
    let params = if cfg.n_experts == 0 {
        12.0 * l * h * h + 2.0 * v * h
    } else {
        let expert = 3.0 * h * cfg.moe_intermediate as f64;
        let dense_layers = (cfg.first_dense as f64).min(l);
        let moe_layers = l - dense_layers;
        let always =
            dense_layers * 12.0 * h * h + moe_layers * (4.0 * h * h + cfg.n_shared as f64 * expert);
        always + moe_layers * cfg.n_experts as f64 * expert
    };

    Ok(ModelInfo {
        arch,
        attention: attention.into(),
        layers: cfg.n_layers,
        vocab: cfg.vocab,
        kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        max_ctx,
        bytes: dir_bytes(dir).saturating_add(extra_bytes),
        params: params / 1e9,
        active: if cfg.n_experts == 0 { 0 } else { cfg.top_k },
        instruct,
    })
}

/// The size of `<dir><suffix>`, a file kept next to a checkpoint directory.
fn beside(dir: &Path, suffix: &str) -> u64 {
    let Some(name) = dir.file_name().and_then(|n| n.to_str()) else { return 0 };
    fs::metadata(dir.with_file_name(format!("{name}{suffix}"))).map(|m| m.len()).unwrap_or(0)
}

/// A chat template that handles reasoning (`<think>`): a model trained to
/// chat. Base checkpoints often ship a plain template too (Qwen2.5-0.5B does),
/// so a template alone does not say it. A packed model keeps its tokenizer
/// files in the directory above `dense/`.
pub(crate) fn reasoning_template(dir: &Path) -> bool {
    let has = |d: &Path| {
        let jinja = fs::read_to_string(d.join("chat_template.jinja")).unwrap_or_default();
        let cfg = fs::read_to_string(d.join("tokenizer_config.json")).unwrap_or_default();
        jinja.contains("think") || (cfg.contains("chat_template") && cfg.contains("think"))
    };
    has(dir) || dir.parent().is_some_and(has)
}

pub(crate) fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        // Follow symlinks: a Hugging Face cache snapshot is a folder of links
        // into its blob store, and their own size is a few bytes each.
        .filter_map(|e| fs::metadata(e.path()).ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

pub(crate) fn model_name(dir: &Path) -> String {
    // HuggingFace cache: models--org--name/snapshots/<rev> is the checkpoint,
    // so the friendly name lives two directories up.
    if dir.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()) == Some("snapshots") {
        if let Some(repo) = dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
        {
            if let Some(name) = repo.strip_prefix("models--") {
                return name.replace("--", "/");
            }
        }
    }
    // `weaver pull` keeps the hub's folder name: `models--org--name`.
    let base = dir.file_name().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("checkpoint");
    match base.strip_prefix("models--") {
        Some(rest) => rest.replace("--", "/"),
        None => base.to_string(),
    }
}

pub(crate) fn selected_model(opts: &Opts, models: &[ModelEntry]) -> usize {
    if let (Some(dense), Some(experts)) = (&opts.dense, &opts.experts) {
        if let Some(i) = models.iter().position(|m| {
            m.packed
                .as_ref()
                .is_some_and(|(d, e)| d == dense && e == experts)
        }) {
            return i;
        }
    }
    if let Some(model) = &opts.model {
        if let Some(i) = models.iter().position(|m| &m.path == model) {
            return i;
        }
    }
    if let Some(default) = detect_model() {
        if let Some(i) = models.iter().position(|m| m.path == default) {
            return i;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Chat screen
// ---------------------------------------------------------------------------

/// GGUF files in `dir` (a Hugging Face snapshot of a `*-GGUF` repository, or
/// any folder holding them), listed as entries that explain themselves. Weaver
/// reads safetensors; without this, a GGUF download was skipped without a
/// word and looked like a discovery bug. Each file is listed once, however
/// many snapshots hold it.
pub(crate) fn push_gguf(dir: &Path, out: &mut Vec<ModelEntry>, seen: &mut HashSet<PathBuf>) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .collect();
    if files.is_empty() {
        return false;
    }
    files.sort();
    // The repository's name, from the HF cache layout `models--org--name`.
    let repo = dir
        .ancestors()
        .find_map(|a| a.file_name()?.to_str()?.strip_prefix("models--").map(str::to_string))
        .map(|r| r.replacen("--", "/", 1));
    let base = repo
        .as_deref()
        .and_then(|r| r.rsplit('/').next())
        .map(|n| n.trim_end_matches("-GGUF").trim_end_matches("-gguf").to_string());
    for file in files {
        let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        let key = PathBuf::from(format!("gguf:{}:{stem}", repo.as_deref().unwrap_or("")));
        if !seen.insert(key) {
            continue;
        }
        // Already imported (`gguf_import::install` names the result after the
        // file): the runnable copy is listed, the raw file is not. A qwen4
        // import that failed for a missing second part does not count, so the
        // raw part 1 stays visible and can explain itself.
        let library = crate::gguf_import::library_dir();
        let imported = library.join(&stem);
        if imported.join("config.json").is_file()
            && !matches!(crate::qwen4::Config::from_dir(&imported), Err(_))
        {
            continue;
        }
        let (name, quant) = match &base {
            Some(b) if stem.starts_with(b.as_str()) => {
                (b.clone(), stem[b.len()..].trim_start_matches(['-', '.', '_']).to_string())
            }
            _ => (stem.clone(), String::new()),
        };
        let name = if quant.is_empty() { name } else { format!("{name} · {quant}") };
        let info = match crate::qwen4::split_counts(&file) {
            Some((no, count)) => Err(format!(
                "Split GGUF, part {} of {}. {}",
                no + 1,
                count,
                if no + 1 < count {
                    "Qwen4 keeps its 20.5B n-gram table in a separate file under `ngram/`; download the Q8_0 (21.8 GB) or BF16 table, then import part 1. Pressing Enter now will say exactly what is missing."
                } else {
                    "This is the companion n-gram table; import part 1 instead."
                }
            )),
            None => Err(format!(
                "Not imported yet. Press Enter to import it: Weaver reads the GGUF's own config and tokenizer, and packs a mixture of experts for the pager (a few minutes). From a shell: weaver import {}",
                file.display()
            )),
        };
        out.push(ModelEntry {
            name,
            path: file.clone(),
            packed: None,
            info,
            custom: false,
            gguf: true,
            import_name: None,
            partial: false,
        });
    }
    true
}

/// Ollama models that are not imported yet. Its weights are blobs named by
/// hash with no extension, so neither the checkpoint scan nor `push_gguf` sees
/// them; [`crate::ollama`] reads the manifests instead. Selecting one imports
/// it exactly like a GGUF file in the list.
pub(crate) fn push_ollama(out: &mut Vec<ModelEntry>, seen: &mut HashSet<PathBuf>) {
    let library = crate::gguf_import::library_dir();
    push_ollama_models(crate::ollama::models(), &library, out, seen);
}

pub(crate) fn push_ollama_models(
    models: Vec<crate::ollama::OllamaModel>,
    library: &Path,
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
) {
    for model in models {
        // Already imported: the scan above lists the runnable copy, under the
        // model's own name.
        if library
            .join(crate::gguf_import::dir_name(&model.name))
            .join("config.json")
            .is_file()
        {
            continue;
        }
        let key = PathBuf::from(format!("ollama:{}", model.name));
        if !seen.insert(key) {
            continue;
        }
        out.push(ModelEntry {
            name: format!("{} (Ollama)", model.name),
            path: model.blob,
            packed: None,
            info: Err(format!(
                "Ollama model, {:.1} GiB. Press Enter to make it runnable: Weaver reads the GGUF's own config and tokenizer, and packs a mixture of experts for the pager on first use (a few minutes). From a shell: weaver import {}",
                model.size as f64 / (1u64 << 30) as f64,
                model.name
            )),
            custom: false,
            gguf: true,
            import_name: Some(model.name),
            partial: false,
        });
    }
}
