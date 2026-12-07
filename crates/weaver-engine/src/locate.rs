//! Finding checkpoints that are already on this machine.
//!
//! Loading a model never downloads anything (`weaver pull`, in [`crate::pull`],
//! is the one command that does, and only when run). This module looks in the places a
//! downloaded checkpoint actually lands — a project's `target/hf`, a `models`
//! directory, the HuggingFace hub cache, LM Studio's library — and let the user
//! name one the way they know it (`Qwen/Qwen2.5-0.5B`) instead of typing the
//! snapshot path the cache stores it under.
//!
//! This module owns the roots and the matching; the setup screen's picker in
//! [`crate::chat::tui`] still owns what a listed entry reports. Ollama models
//! are named blobs rather than directories, so they are resolved through
//! [`crate::ollama`] and are not part of the directory scan.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// A checkpoint on disk, and its expert container when it is packed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    /// Directory holding this checkpoint's `config.json`.
    pub dir: PathBuf,
    /// `<packed dir>/experts.q4`, when the dense half was packed with one.
    pub experts: Option<PathBuf>,
}

/// Resolve `spec` to a checkpoint that exists locally.
///
/// An existing directory is used as-is. Anything else is treated as a name and
/// matched, case-insensitively, against the directory's own name, its HuggingFace
/// repository id (`org/name`, including the cache's `models--org--name`
/// spelling), and the name of a packed checkpoint's parent directory. The first
/// match in root order wins, and the roots are ordered so a project's own
/// checkpoints come before a shared cache.
pub fn resolve(spec: &str) -> Result<Checkpoint, String> {
    // An Ollama model is a named blob in the daemon's store, not a path; its
    // `name:tag` spelling cannot collide with a checkpoint directory. Importing
    // it writes the small files and leaves the weights where they are.
    if !Path::new(spec.trim()).exists() {
        if let Some(model) = crate::ollama::find(spec) {
            return ollama_checkpoint(&model);
        }
    }
    resolve_in(&search_roots(), spec)
}

/// Make an Ollama model runnable (`gguf_import::install_as`) and return the
/// checkpoint that names the same blob. A dense model takes seconds; a
/// mixture of experts is packed for the pager here, as any other GGUF is.
fn ollama_checkpoint(model: &crate::ollama::OllamaModel) -> Result<Checkpoint, String> {
    let library = crate::gguf_import::library_dir();
    let dir = library.join(crate::gguf_import::dir_name(&model.name));
    if let Some(cp) = checkpoint_at(&dir) {
        return Ok(cp);
    }
    eprintln!(
        "weaver: importing the Ollama model {} (the weights stay in Ollama's store)",
        model.name
    );
    let ready = crate::gguf_import::install_as(&model.blob, &library, &model.name, false)?;
    checkpoint_at(&ready).ok_or_else(|| {
        format!(
            "{} was imported to {}, but that is not a checkpoint",
            model.name,
            ready.display()
        )
    })
}

fn resolve_in(roots: &[(PathBuf, usize)], spec: &str) -> Result<Checkpoint, String> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err("empty checkpoint name; pass a directory or a model name".into());
    }
    let path = Path::new(spec);
    if path.is_file() && path.extension().is_some_and(|x| x == "gguf") {
        return import_gguf(path);
    }
    if path.is_dir() {
        if let Some(cp) = pack_stream_gguf(path)? {
            return Ok(cp);
        }
        return checkpoint_at(path).ok_or_else(|| {
            format!("{} is not a checkpoint: no config.json in it", path.display())
        });
    }

    for (root, depth) in roots {
        let mut found = Vec::new();
        scan(root, *depth, &mut found);
        if let Some(cp) = found.into_iter().find(|cp| matches(&cp.dir, spec)) {
            return Ok(cp);
        }
    }

    let looked: Vec<String> = roots
        .iter()
        .filter(|(p, _)| p.is_dir())
        .map(|(p, _)| p.display().to_string())
        .collect();
    Err(format!(
        "no local checkpoint matches {spec:?} (looked in: {}). Download it with \
         `weaver pull org/name`, pass the checkpoint directory, or point WEAVER_MODELS at the library it is in.",
        if looked.is_empty() { "no model directories found".to_string() } else { looked.join(", ") }
    ))
}

/// A `.gguf` file as a checkpoint: import it (no weights are copied) into a
/// directory under the cache, named after the file and a hash of its path.
fn import_gguf(path: &Path) -> Result<Checkpoint, String> {
    let src = fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = cache_root();
    let hash = path_hash(&src);
    let stem = src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    let dir = base.join("gguf").join(format!("{stem}-{:08x}", hash as u32));
    let rep = crate::gguf_import::import(&src, &dir)?;
    for w in &rep.warnings {
        eprintln!("gguf: {w}");
    }
    Ok(Checkpoint { dir, experts: None })
}

/// Roots searched for `--model NAME` and friends. The setup screen's picker
/// scans the same list, so a checkpoint that can be named can also be picked.
pub fn roots() -> Vec<(PathBuf, usize)> {
    let mut roots: Vec<(PathBuf, usize)> = vec![
        (PathBuf::from("models"), 3),
        (PathBuf::from("target/hf"), 2),
    ];

    // A colon-separated list of extra roots, for a library on another disk.
    if let Some(paths) = std::env::var_os("WEAVER_MODELS") {
        for path in std::env::split_paths(&paths) {
            if !path.as_os_str().is_empty() {
                roots.push((path, 4));
            }
        }
    }

    // Where `weaver pull` puts models when told to use another library.
    if let Some(path) = std::env::var_os("WEAVER_PULL_DIR") {
        roots.push((PathBuf::from(path), 4));
    }

    if let Some(home) = home_dir() {
        for path in [
            home.join("models"),
            home.join(".local/share/weaver/models"),
            home.join(".cache/lm-studio/models"),
            home.join(".local/share/lm-studio/models"),
            home.join(".lmstudio/models"),
            home.join("Library/Application Support/lm-studio/models"),
        ] {
            roots.push((path, 4));
        }
    }
    if let Some(ollama) = std::env::var_os("OLLAMA_MODELS") {
        roots.push((PathBuf::from(ollama), 4));
    } else if let Some(home) = home_dir() {
        roots.push((home.join(".ollama/models"), 4));
    }

    // `HF_HUB_CACHE` is the variable the `huggingface_hub` library reads today;
    // the older spellings are still honoured because existing setups use them.
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HUGGINGFACE_HUB_CACHE").map(PathBuf::from))
        .or_else(|| std::env::var_os("TRANSFORMERS_CACHE").map(PathBuf::from))
        .or_else(|| std::env::var_os("HF_HOME").map(|p| PathBuf::from(p).join("hub")))
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(|p| PathBuf::from(p).join("huggingface/hub"))
        })
        .or_else(|| home_dir().map(|p| p.join(".cache/huggingface/hub")));
    if let Some(hub) = hub {
        roots.push((hub, 4));
    }

    // Keep the first occurrence of a root that several variables point at, and
    // drop roots that do not exist so a scan never pays for a failed stat.
    let mut unique = HashSet::new();
    roots.retain(|(path, _)| {
        path.is_dir()
            && unique.insert(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()))
    });
    roots
}

/// The picker also scans the working directory and `target/`, so naming a
/// checkpoint in either has to work too. Project checkpoints come before the
/// shared caches: a local copy is the one the user is looking at.
fn search_roots() -> Vec<(PathBuf, usize)> {
    let mut out = Vec::new();
    let mut unique = HashSet::new();
    for (path, depth) in [
        (PathBuf::from("models"), 3),
        (PathBuf::from("target/hf"), 2),
        (PathBuf::from("target"), 1),
        (PathBuf::from("."), 1),
    ] {
        push_unique(&mut out, &mut unique, path, depth);
    }
    for (path, depth) in roots() {
        push_unique(&mut out, &mut unique, path, depth);
    }
    out
}

fn push_unique(
    out: &mut Vec<(PathBuf, usize)>,
    unique: &mut HashSet<PathBuf>,
    path: PathBuf,
    depth: usize,
) {
    if path.is_dir() && unique.insert(fs::canonicalize(&path).unwrap_or_else(|_| path.clone())) {
        out.push((path, depth));
    }
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// Where `weaver` keeps derived files: `$WEAVER_CACHE`, else
/// `~/.cache/weaver` (the GGUF import tree, the Inkling system-prefix state).
pub fn cache_root() -> PathBuf {
    std::env::var_os("WEAVER_CACHE")
        .map(PathBuf::from)
        .or_else(|| home_dir().map(|h| h.join(".cache").join("weaver")))
        .unwrap_or_else(|| PathBuf::from(".weaver-cache"))
}

/// FNV-1a of a path, for cache file names that stay stable across runs.
pub fn path_hash(p: &Path) -> u64 {
    p.to_string_lossy()
        .bytes()
        .fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// A checkpoint at `dir`: a plain one, or a packed layout whose dense half is
/// in `dir/dense` beside `experts.q4`.
/// A qwen4exp GGUF left in place by an older import: packed here, on first
/// use, into the layout the shared engine reads.
fn pack_stream_gguf(dir: &Path) -> Result<Option<Checkpoint>, String> {
    if dir.join("dense").join("config.json").is_file() || !matches!(crate::qwen4::Config::from_dir(dir), Ok(Some(_))) {
        return Ok(None);
    }
    eprintln!(
        "weaver: packing {} for the shared engine (one pass over the experts, ~17 GB on disk; a few minutes)",
        dir.display()
    );
    crate::gguf_import::pack_in_place(dir)?;
    Ok(checkpoint_at(dir))
}

pub fn checkpoint_at(dir: &Path) -> Option<Checkpoint> {
    let dense = dir.join("dense");
    let container = dir.join("experts.q4");
    if dense.join("config.json").is_file() {
        // The int4 container, or a checkpoint packed with only its own
        // blocks (`experts-nat.json` / `.bin`).
        let native = dir.join("experts-nat");
        let experts = if container.is_file() {
            Some(container)
        } else {
            native.with_extension("json").is_file().then_some(native)
        };
        return Some(Checkpoint { dir: dense, experts });
    }
    if !dir.join("config.json").is_file() || !hf_snapshot_is_current(dir) {
        return None;
    }
    let experts = dir
        .file_name()
        .filter(|n| *n == "dense")
        .and_then(|_| dir.parent())
        .map(|p| p.join("experts.q4"))
        .filter(|p| p.is_file());
    Some(Checkpoint {
        dir: dir.to_path_buf(),
        experts,
    })
}

/// Search `root` for checkpoints, stopping at each one so a snapshot is not
/// walked once per nested directory.
fn scan(root: &Path, depth: usize, out: &mut Vec<Checkpoint>) {
    if !root.is_dir() {
        return;
    }
    if let Some(cp) = checkpoint_at(root) {
        out.push(cp);
        return;
    }
    if depth == 0 {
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
        scan(&dir, depth - 1, out);
    }
}

/// The names `dir` can be addressed by.
fn labels(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(name) = dir.file_name().and_then(|s| s.to_str()) {
        out.push(name.to_ascii_lowercase());
    }
    // A packed checkpoint is named after its directory, not `dense`.
    if dir.file_name().and_then(|s| s.to_str()) == Some("dense") {
        if let Some(parent) = dir.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()) {
            out.push(parent.to_ascii_lowercase());
        }
    }
    if let Some(repo) = hf_repo(dir) {
        let repo = repo.to_ascii_lowercase();
        if let Some(bare) = repo.rsplit('/').next() {
            out.push(bare.to_string());
        }
        out.push(repo);
    }
    out
}

fn matches(dir: &Path, spec: &str) -> bool {
    let want = spec.trim().trim_end_matches(['/', '\\']).to_ascii_lowercase();
    let want = match want.strip_prefix("models--") {
        Some(rest) => rest.replace("--", "/"),
        None => want,
    };
    // A repo id also matches a copy whose directory is just the model name
    // (`target/hf/Qwen2.5-0.5B` for `Qwen/Qwen2.5-0.5B`); a local download is
    // not laid out like a hub cache entry.
    let bare = want.rsplit('/').next().unwrap_or(&want).to_string();
    labels(dir).iter().any(|label| *label == want || *label == bare)
}

/// The repository id a hub-cache snapshot belongs to, from
/// `models--org--name/snapshots/<rev>`.
fn hf_repo(dir: &Path) -> Option<String> {
    for ancestor in dir.ancestors().take(5) {
        if let Some(name) = ancestor.file_name().and_then(|s| s.to_str()) {
            if let Some(repo) = name.strip_prefix("models--") {
                return Some(repo.replace("--", "/"));
            }
        }
    }
    None
}

/// A HuggingFace hub checkout keeps every revision under
/// `models--org--name/snapshots/<rev>`. Only the revision named by `refs/main`
/// is the current one; naming a stale revision would load different weights
/// than the cache says are installed.
pub fn hf_snapshot_is_current(dir: &Path) -> bool {
    let Some(snapshots) = dir.parent() else {
        return true;
    };
    if snapshots.file_name().and_then(|s| s.to_str()) != Some("snapshots") {
        return true;
    }
    let Some(repo) = snapshots.parent() else {
        return true;
    };
    let Ok(main) = fs::read_to_string(repo.join("refs/main")) else {
        return true;
    };
    let rev = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    main.trim() == rev
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "weaver-locate-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn checkpoint(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("config.json"), "{}").unwrap();
        fs::write(dir.join("model.safetensors"), b"").unwrap();
    }

    #[test]
    fn a_repo_id_resolves_to_the_current_hub_snapshot() {
        let root = scratch("repo");
        let repo = root.join("models--Qwen--Qwen2.5-0.5B-Instruct");
        checkpoint(&repo.join("snapshots/aaa"));
        checkpoint(&repo.join("snapshots/bbb"));
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::write(repo.join("refs/main"), "bbb\n").unwrap();

        let cp = resolve_in(&[(root.clone(), 4)], "Qwen/Qwen2.5-0.5B-Instruct").unwrap();
        assert!(cp.dir.ends_with("snapshots/bbb"), "{}", cp.dir.display());
        assert!(cp.experts.is_none());
        // The cache's own spelling works too.
        let cp = resolve_in(&[(root.clone(), 4)], "models--Qwen--Qwen2.5-0.5B-Instruct").unwrap();
        assert!(cp.dir.ends_with("snapshots/bbb"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_bare_name_matches_its_directory_and_ignores_case() {
        let root = scratch("bare");
        checkpoint(&root.join("lib/SmolLM2-135M"));
        let cp = resolve_in(&[(root.clone(), 4)], "smollm2-135m").unwrap();
        assert!(cp.dir.ends_with("lib/SmolLM2-135M"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_packed_directory_resolves_with_its_expert_container() {
        let root = scratch("packed");
        checkpoint(&root.join("lib/qwen30b/dense"));
        fs::write(root.join("lib/qwen30b/experts.q4"), b"").unwrap();

        // By the packed directory's name.
        let cp = resolve_in(&[(root.clone(), 4)], "qwen30b").unwrap();
        assert!(cp.dir.ends_with("lib/qwen30b/dense"));
        assert!(cp.experts.as_ref().is_some_and(|p| p.ends_with("experts.q4")));
        // And by the dense half itself.
        let cp = resolve_in(&[(root.clone(), 4)], "lib/qwen30b/dense").unwrap();
        assert!(cp.experts.is_some());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_existing_path_is_used_without_scanning() {
        let root = scratch("path");
        checkpoint(&root.join("here"));
        let cp = resolve_in(&[], root.join("here").to_str().unwrap()).unwrap();
        assert!(cp.dir.ends_with("here"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unknown_name_reports_where_it_looked() {
        let root = scratch("miss");
        let err = resolve_in(&[(root.clone(), 2)], "not-a-model").unwrap_err();
        assert!(err.contains("weaver pull"), "{err}");
        assert!(err.contains(&root.display().to_string()), "{err}");
        let _ = fs::remove_dir_all(&root);
    }
}
