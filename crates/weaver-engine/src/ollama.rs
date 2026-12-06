//! Ollama's model store: manifests that name content-addressed GGUF blobs.
//!
//! Ollama never keeps a model under a `.gguf` name. A pulled model is a
//! manifest (`manifests/<host>/<namespace>/<model>/<tag>`) that points at a
//! blob (`blobs/sha256-<hex>`), and the blob is the raw GGUF. Neither the
//! directory scan in [`crate::locate`] nor the `.gguf` scan in the picker can
//! see one — `blobs` has no extension and no `config.json` — so this module
//! reads the manifests and hands the blob to [`crate::gguf_import`].
//!
//! No daemon is contacted: the files on disk are the whole source of truth.

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use weaver_model::json::Json;

/// The layer media type of the weights. A manifest also carries the image
/// config, licence, template and parameters as layers; only this one is GGUF.
const MODEL_LAYER: &str = "application/vnd.ollama.image.model";

/// One model in a local Ollama store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OllamaModel {
    /// `qwen4:35b-a3b-q4_K_M` (or `hf.co/org/name:Q4_K_M` for a registry
    /// other than Ollama's): the name `ollama run` and `ollama list` use.
    pub name: String,
    /// The extension-less GGUF blob.
    pub blob: PathBuf,
    pub size: u64,
}

/// Every place a local Ollama install keeps models.
///
/// `$OLLAMA_MODELS` comes first because a daemon started with it ignores the
/// rest. The system-wide path is where the install script puts the store when
/// the service runs as the `ollama` user: a model pulled from the CLI then
/// lands outside the person's `$HOME`, which is why scanning `~/.ollama`
/// alone found nothing on machines where Ollama is actually running.
pub fn roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(p) = std::env::var_os("OLLAMA_MODELS").filter(|p| !p.is_empty()) {
        roots.push(PathBuf::from(p));
    }
    if let Some(home) = crate::locate::home_dir() {
        roots.push(home.join(".ollama/models"));
    }
    roots.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
    roots.push(PathBuf::from("/var/lib/ollama/.ollama/models"));
    roots
}

/// The models of every local Ollama store, by name.
pub fn models() -> Vec<OllamaModel> {
    models_in(&roots())
}

/// [`models`] over an explicit set of roots, for tests and callers that know
/// where the store is.
pub fn models_in(roots: &[PathBuf]) -> Vec<OllamaModel> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for root in roots {
        scan(root, &mut out, &mut seen);
    }
    out.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.blob.cmp(&b.blob))
    });
    out
}

/// The model whose name matches `spec`, accepting the bare name where Ollama
/// would assume `:latest` (`llama3.2` for `llama3.2:latest`).
pub fn find(spec: &str) -> Option<OllamaModel> {
    find_in(&models(), spec)
}

fn find_in(models: &[OllamaModel], spec: &str) -> Option<OllamaModel> {
    let want = spec.trim().to_ascii_lowercase();
    if want.is_empty() {
        return None;
    }
    models
        .iter()
        .find(|m| {
            let name = m.name.to_ascii_lowercase();
            name == want
                || name.strip_suffix(":latest") == Some(want.as_str())
                || want.strip_suffix(":latest") == Some(name.as_str())
        })
        .cloned()
}

fn scan(root: &Path, out: &mut Vec<OllamaModel>, seen: &mut HashSet<String>) {
    let manifests = root.join("manifests");
    let mut stack = vec![manifests.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if !path.is_file() {
                continue;
            }
            let Ok(rel) = path.strip_prefix(&manifests) else {
                continue;
            };
            let Some(name) = label(rel) else {
                continue;
            };
            if seen.contains(&name) {
                continue;
            }
            // A stale manifest can share a name with a good one in a later
            // root; only a name that actually resolves claims the slot.
            if let Some((blob, size)) = model_blob(root, &path) {
                seen.insert(name.clone());
                out.push(OllamaModel { name, blob, size });
            }
        }
    }
}

/// `registry.ollama.ai/library/llama3.2/3b` -> `llama3.2:3b`; any other
/// registry keeps its host and namespace (`hf.co/org/repo:Q4_K_M`).
fn label(rel: &Path) -> Option<String> {
    let parts: Vec<&str> = rel.iter().filter_map(|c| c.to_str()).collect();
    if parts.len() < 2 {
        return None;
    }
    let tag = parts[parts.len() - 1];
    let name = if parts.len() >= 4 && parts[0] == "registry.ollama.ai" && parts[1] == "library" {
        parts[2..parts.len() - 1].join("/")
    } else {
        parts[..parts.len() - 1].join("/")
    };
    Some(format!("{name}:{tag}"))
}

/// The weights blob a manifest names, if it is one file of GGUF. A cloud model
/// has no model layer, and a split GGUF has several; the reader opens one file,
/// so neither is offered.
fn model_blob(root: &Path, manifest: &Path) -> Option<(PathBuf, u64)> {
    let text = fs::read_to_string(manifest).ok()?;
    let json = Json::parse(&text).ok()?;
    let layers = json.get("layers")?.as_array()?;
    let mut weights = layers.iter().filter(|l| {
        l.get("mediaType").and_then(|m| m.as_str()) == Some(MODEL_LAYER)
    });
    let layer = weights.next()?;
    if weights.next().is_some() {
        return None;
    }
    let digest = layer.get("digest")?.as_str()?;
    let hex = digest.strip_prefix("sha256:")?;
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let blob = root.join("blobs").join(format!("sha256-{hex}"));
    let size = fs::metadata(&blob).ok()?.len();
    let mut magic = [0u8; 4];
    let mut file = fs::File::open(&blob).ok()?;
    file.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    Some((blob, size))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("weaver-ollama-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn blob(root: &Path, hex: &str, bytes: &[u8]) -> PathBuf {
        let dir = root.join("blobs");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("sha256-{hex}"));
        fs::write(&path, bytes).unwrap();
        path
    }

    fn layer(media: &str, hex: &str, size: u64) -> String {
        format!(r#"{{"mediaType":"{media}","digest":"sha256:{hex}","size":{size}}}"#)
    }

    fn manifest(root: &Path, rel: &str, layers: &[String]) {
        let path = root.join("manifests").join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, format!(r#"{{"layers":[{}]}}"#, layers.join(","))).unwrap();
    }

    #[test]
    fn manifests_name_the_gguf_the_way_ollama_does() {
        let root = scratch("names");
        let hex = "a".repeat(64);
        let blob = blob(&root, &hex, b"GGUF and weights!");
        manifest(
            &root,
            "registry.ollama.ai/library/llama3.2/3b",
            &[layer(MODEL_LAYER, &hex, 17)],
        );

        let models = models_in(&[root.clone()]);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "llama3.2:3b");
        assert_eq!(models[0].blob, blob);
        assert_eq!(models[0].size, 17);
        // `llama3.2` means `llama3.2:latest`, not this tag.
        assert!(find_in(&models, "llama3.2").is_none());
        assert_eq!(find_in(&models, "LLAMA3.2:3B").unwrap().name, "llama3.2:3b");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn latest_is_assumed_when_the_tag_is_left_out() {
        let root = scratch("latest");
        let hex = "b".repeat(64);
        blob(&root, &hex, b"GGUF");
        manifest(
            &root,
            "registry.ollama.ai/library/ornith/latest",
            &[layer(MODEL_LAYER, &hex, 4)],
        );
        let models = models_in(&[root.clone()]);
        assert_eq!(find_in(&models, "ornith").unwrap().name, "ornith:latest");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn other_registries_keep_their_host_in_the_name() {
        let root = scratch("hf");
        let hex = "c".repeat(64);
        blob(&root, &hex, b"GGUF");
        manifest(
            &root,
            "hf.co/org/repo/Q4_K_M",
            &[layer(MODEL_LAYER, &hex, 4)],
        );
        let models = models_in(&[root.clone()]);
        assert_eq!(models[0].name, "hf.co/org/repo:Q4_K_M");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cloud_and_non_gguf_and_split_models_are_skipped() {
        let root = scratch("skip");
        let gguf = "d".repeat(64);
        blob(&root, &gguf, b"GGUF");
        // A cloud model: no layers at all.
        manifest(&root, "registry.ollama.ai/library/cloud/1b", &[]);
        // A model layer that is not GGUF (the pre-GGUF Ollama format).
        let old = "e".repeat(64);
        blob(&root, &old, b"\x00\x01\x02\x03");
        manifest(
            &root,
            "registry.ollama.ai/library/old/1b",
            &[layer(MODEL_LAYER, &old, 4)],
        );
        // A split GGUF: two model layers, one file each.
        let part = "f".repeat(64);
        blob(&root, &part, b"GGUF");
        manifest(
            &root,
            "registry.ollama.ai/library/split/1b",
            &[layer(MODEL_LAYER, &gguf, 4), layer(MODEL_LAYER, &part, 4)],
        );
        // A digest that is not a blob name.
        manifest(
            &root,
            "registry.ollama.ai/library/bad/1b",
            &[layer(MODEL_LAYER, "../../etc/passwd", 4)],
        );
        assert!(models_in(&[root.clone()]).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_missing_blob_is_not_a_model() {
        let root = scratch("missing");
        manifest(
            &root,
            "registry.ollama.ai/library/gone/1b",
            &[layer(MODEL_LAYER, &"0".repeat(64), 4)],
        );
        assert!(models_in(&[root.clone()]).is_empty());
        let _ = fs::remove_dir_all(&root);
    }
}
