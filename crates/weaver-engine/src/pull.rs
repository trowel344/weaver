//! `weaver pull <org/name>` — fetch a checkpoint from Hugging Face and make it
//! ready to run.
//!
//! This is the only part of Weaver that touches the network, and only when asked.
//! It shells out to `curl` (and `sha256sum`) rather than adding an HTTP crate, so
//! the workspace keeps zero dependencies.
//!
//! A dense model lands as a plain checkpoint directory. A mixture-of-experts
//! model is downloaded to a hidden `.source` directory, packed with `pack_q4`
//! (the installed sibling binary) into `dense/` + `experts.q4`, and the source is
//! deleted unless `--keep-source` is given. Either way the result goes under
//! `~/.local/share/weaver/models/models--org--name`, a root [`crate::locate`]
//! already scans, so `weaver --model org/name` finds it.
//!
//! Re-running the same pull resumes: finished files are skipped and partial ones
//! continue where they stopped.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use weaver_model::json::Json;

use crate::cfg::ArchConfig;
use crate::locate::home_dir;

const HUB: &str = "https://huggingface.co";

const USAGE: &str = "usage: weaver pull <org/name>[:QUANT] [--revision REV] [--dir DIR] [--keep-source]

Downloads a checkpoint from Hugging Face: safetensors, or one GGUF file from a
GGUF repository (`weaver pull unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS`; without
:QUANT it lists the files). Mixture-of-experts models are packed for the
expert pager afterwards. Gated or private repos need HF_TOKEN
(or a token saved by `hf auth login`).

  --revision REV   branch, tag or commit (default: main)
  --dir DIR        library to download into (default: $WEAVER_PULL_DIR or
                   ~/.local/share/weaver/models)
  --keep-source    keep the original files of a packed model";

/// One file of the repository that the engine needs.
#[derive(Clone, Debug, PartialEq)]
struct RepoFile {
    name: String,
    size: u64,
    sha256: Option<String>,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut repo = None;
    let mut revision = "main".to_string();
    let mut root = None;
    let mut keep_source = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--revision" => {
                revision = args.get(i + 1).cloned().ok_or("--revision needs a value")?;
                i += 1;
            }
            "--dir" => {
                root = Some(PathBuf::from(args.get(i + 1).ok_or("--dir needs a value")?));
                i += 1;
            }
            "--keep-source" => keep_source = true,
            a if a.starts_with('-') => return Err(format!("unknown option {a}\n\n{USAGE}")),
            a => {
                if repo.replace(a.to_string()).is_some() {
                    return Err(format!("one repository at a time\n\n{USAGE}"));
                }
            }
        }
        i += 1;
    }
    let repo = repo.ok_or_else(|| USAGE.to_string())?;
    // `org/name-GGUF:QUANT` picks one file of a GGUF repository.
    let (repo, quant) = match repo.rsplit_once(':') {
        Some((r, q)) if !r.ends_with("https") && !r.ends_with("http") => (r.to_string(), Some(q.to_string())),
        _ => (repo, None),
    };
    let repo = parse_repo(&repo)?;
    if !valid_part(&revision) {
        return Err(format!("{revision:?} is not a valid revision"));
    }
    let root = root
        .or_else(|| std::env::var_os("WEAVER_PULL_DIR").map(PathBuf::from))
        .or_else(|| home_dir().map(|h| h.join(".local/share/weaver/models")))
        .ok_or("no home directory; pass --dir")?;
    let token = hf_token();

    if Command::new("curl").arg("--version").stdout(Stdio::null()).status().is_err() {
        return Err("weaver pull needs curl on PATH".into());
    }

    // 1. What is in the repository, at which commit.
    eprintln!("weaver: looking up {repo} ({revision})");
    let url = format!("{HUB}/api/models/{repo}/revision/{revision}?blobs=true");
    let (code, body) = fetch(&url, token.as_deref())?;
    match code {
        200 => {}
        401 | 403 => return Err(gated_message(&repo, token.is_some())),
        404 => return Err(format!("{repo} (revision {revision}) was not found on Hugging Face")),
        c => return Err(format!("Hugging Face answered HTTP {c} for {repo}")),
    }
    let meta = Json::parse(&body).map_err(|e| format!("unexpected answer from Hugging Face: {e}"))?;
    let sha = meta
        .get("sha")
        .and_then(|s| s.as_str())
        .filter(|s| s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("Hugging Face gave no commit for that revision")?
        .to_string();
    let ggufs = gguf_files(&meta);
    let has_safetensors = meta
        .get("siblings")
        .and_then(|s| s.as_array())
        .is_some_and(|s| s.iter().any(|f| f.get("rfilename").and_then(|n| n.as_str()).is_some_and(|n| n.ends_with(".safetensors"))));
    if quant.is_some() || (!has_safetensors && !ggufs.is_empty()) {
        return pull_gguf(&repo, &sha, &ggufs, quant.as_deref(), &root, token.as_deref());
    }
    let files = select_files(&meta)?;
    let total: u64 = files.iter().map(|f| f.size).sum();

    let dest = root.join(format!("models--{}", repo.replace('/', "--")));
    fs::create_dir_all(&dest).map_err(|e| format!("create {}: {e}", dest.display()))?;

    // 2. Mixture-of-experts or dense decides where the files go. config.json is
    // small and always selected; fetch it first so the decision is known before
    // the large shards.
    let staging = dest.join(".source");
    fs::create_dir_all(&staging).map_err(|e| format!("create {}: {e}", staging.display()))?;
    let config = files.iter().find(|f| f.name == "config.json").ok_or("the repository has no config.json")?;
    download(&repo, &sha, config, &staging, token.as_deref())?;
    let config_text = fs::read_to_string(staging.join("config.json")).map_err(|e| e.to_string())?;
    let cfg_json = Json::parse(&config_text).map_err(|e| format!("config.json: {e}"))?;
    let arch = ArchConfig::from_json(&cfg_json).map_err(|e| {
        format!("{repo} is not an architecture Weaver can read ({e}); nothing large was downloaded")
    })?;
    let moe = arch.n_experts > 0;
    let gptq = config_text.contains("\"quant_method\"") && config_text.contains("\"gptq\"");
    let dl_dir = if moe { staging.clone() } else { dest.clone() };
    if !moe {
        fs::rename(staging.join("config.json"), dest.join("config.json")).map_err(|e| e.to_string())?;
        let _ = fs::remove_dir(&staging);
    }

    // 3. Room on the drive. A packed model needs the source and its packed copy
    // side by side until the source is removed.
    let have: u64 = files
        .iter()
        .filter(|f| dl_dir.join(&f.name).metadata().map(|m| m.len() == f.size).unwrap_or(false))
        .map(|f| f.size)
        .sum();
    let need = (total - have) + if moe { total + total / 20 } else { 0 };
    if let Some(free) = free_bytes(&dest) {
        if free < need + (1 << 30) {
            return Err(format!(
                "not enough disk space in {}: need about {}, {} free",
                dest.display(),
                gib(need),
                gib(free)
            ));
        }
    }
    eprintln!(
        "weaver: {repo} @ {} — {} files, {}{}",
        &sha[..12.min(sha.len())],
        files.len(),
        gib(total),
        if moe { format!(", {} experts per layer: will pack for the pager", arch.n_experts) } else { String::new() }
    );

    // 4. Download.
    for (k, f) in files.iter().enumerate() {
        eprintln!("[{}/{}] {} ({})", k + 1, files.len(), f.name, gib(f.size));
        download(&repo, &sha, f, &dl_dir, token.as_deref())?;
    }
    let _ = fs::write(dest.join(".weaver-pull"), format!("{repo}\n{sha}\n"));

    // 5. Pack a mixture-of-experts model.
    if moe {
        pack(&staging, &dest, &files, gptq)?;
        if keep_source {
            eprintln!("weaver: source kept in {}", staging.display());
        } else {
            fs::remove_dir_all(&staging).map_err(|e| format!("remove {}: {e}", staging.display()))?;
        }
    }

    eprintln!("\nweaver: ready. Start it with:\n\n  weaver {}\n", short_name(&repo));
    Ok(())
}

/// Top-level `.gguf` files of a repository listing (split files left out).
fn gguf_files(meta: &Json) -> Vec<RepoFile> {
    let Some(siblings) = meta.get("siblings").and_then(|s| s.as_array()) else { return Vec::new() };
    let mut out: Vec<RepoFile> = siblings
        .iter()
        .filter_map(|s| {
            let name = s.get("rfilename")?.as_str()?;
            if !valid_part(name) || !name.ends_with(".gguf") || name.contains("-of-0") || name.starts_with("mmproj") {
                return None;
            }
            let size = s.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            let sha256 = s
                .get_path(&["lfs", "sha256"])
                .and_then(|v| v.as_str())
                .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
                .map(str::to_string);
            Some(RepoFile { name: name.to_string(), size, sha256 })
        })
        .collect();
    out.sort_by(|a, b| a.size.cmp(&b.size));
    out
}

/// The GGUF to take: the one whose name contains `quant` (case-insensitive),
/// or the only one. Otherwise an error listing what there is.
fn choose_gguf<'a>(repo: &str, files: &'a [RepoFile], quant: Option<&str>) -> Result<&'a RepoFile, String> {
    let listing = || {
        files
            .iter()
            .map(|f| {
                let q = f.name.trim_end_matches(".gguf").rsplit(['-', '.']).next().unwrap_or(&f.name);
                format!("  weaver pull {repo}:{q:<12} {}", gib(f.size))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    if files.is_empty() {
        return Err(format!("{repo} has no .gguf files"));
    }
    let hits: Vec<&RepoFile> = match quant {
        Some(q) => {
            let q = q.to_ascii_lowercase();
            let exact: Vec<&RepoFile> = files
                .iter()
                .filter(|f| f.name.to_ascii_lowercase().trim_end_matches(".gguf").ends_with(&q))
                .collect();
            if exact.is_empty() {
                files.iter().filter(|f| f.name.to_ascii_lowercase().contains(&q)).collect()
            } else {
                exact
            }
        }
        None if files.len() == 1 => files.iter().collect(),
        None => return Err(format!("{repo} has {} GGUF files; pick one:\n{}", files.len(), listing())),
    };
    match hits.as_slice() {
        [one] => Ok(one),
        [] => Err(format!("no GGUF in {repo} matches {:?}; there is:\n{}", quant.unwrap_or(""), listing())),
        _ => Err(format!("{:?} matches several GGUF files in {repo}; be more specific:\n{}", quant.unwrap_or(""), listing())),
    }
}

/// Download one GGUF and make it runnable (`gguf_import::install`).
fn pull_gguf(repo: &str, sha: &str, files: &[RepoFile], quant: Option<&str>, root: &Path, token: Option<&str>) -> Result<(), String> {
    let file = choose_gguf(repo, files, quant)?;
    let dest = root.join(format!("models--{}", repo.replace('/', "--")));
    fs::create_dir_all(&dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
    if let Some(free) = free_bytes(&dest) {
        // A mixture of experts is repacked beside the file.
        if free < file.size * 2 + (1 << 30) {
            return Err(format!("not enough disk space in {}: need about {}, {} free", dest.display(), gib(file.size * 2), gib(free)));
        }
    }
    eprintln!("weaver: {repo} @ {} — {} ({})", &sha[..12.min(sha.len())], file.name, gib(file.size));
    download(repo, sha, file, &dest, token)?;
    crate::gguf_import::install(&dest.join(&file.name), root)?;
    eprintln!("\nweaver: ready. Start it with:\n\n  weaver {}\n", short_name(repo));
    Ok(())
}

/// The words `weaver <name>` takes for a repository: its family and size,
/// `Qwen/Qwen2.5-0.5B-Instruct` -> `qwen 0.5b`, or the name when it has no size.
pub(crate) fn short_name(repo: &str) -> String {
    let name = repo.rsplit('/').next().unwrap_or(repo).trim_end_matches("-GGUF");
    let parts: Vec<&str> = name.split('-').collect();
    let family: String = parts[0].chars().take_while(|c| c.is_alphabetic()).collect::<String>().to_lowercase();
    let size = parts.iter().skip(1).find(|p| {
        let t = p.trim_end_matches(['B', 'b', 'M', 'm']);
        t.len() < p.len() && !t.is_empty() && t.chars().all(|c| c.is_ascii_digit() || c == '.')
    });
    match size {
        Some(sz) if !family.is_empty() => format!("{family} {}", sz.to_lowercase()),
        _ => name.to_lowercase(),
    }
}

/// `org/name`, also accepting a pasted `https://huggingface.co/org/name` link.
fn parse_repo(s: &str) -> Result<String, String> {
    let s = s.trim().trim_end_matches('/');
    let s = s
        .strip_prefix("https://huggingface.co/")
        .or_else(|| s.strip_prefix("http://huggingface.co/"))
        .or_else(|| s.strip_prefix("hf.co/"))
        .unwrap_or(s);
    let mut parts = s.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(org), Some(name), None) if valid_part(org) && valid_part(name) => Ok(format!("{org}/{name}")),
        _ => Err(format!("{s:?} is not a Hugging Face repository id (expected org/name)")),
    }
}

/// A repo, revision or file name component: no separators, no `..`, nothing a
/// shell or a URL would read differently.
fn valid_part(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && !s.contains("..")
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// The files of a repository listing that the engine reads: safetensors weights,
/// configs and tokenizer files at the top level. Sub-directories (`original/`,
/// `onnx/`) and other weight formats are left out.
fn select_files(meta: &Json) -> Result<Vec<RepoFile>, String> {
    let siblings = meta.get("siblings").and_then(|s| s.as_array()).ok_or("the repository listing has no files")?;
    let mut out = Vec::new();
    for s in siblings {
        let Some(name) = s.get("rfilename").and_then(|n| n.as_str()) else { continue };
        if !valid_part(name) {
            continue;
        }
        let keep = name.ends_with(".safetensors")
            || name.ends_with(".json")
            || name.ends_with(".jinja")
            || name.ends_with(".tiktoken")
            || name == "tokenizer.model"
            || name == "merges.txt"
            || name == "vocab.txt";
        if !keep {
            continue;
        }
        let size = s.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        let sha256 = s
            .get_path(&["lfs", "sha256"])
            .and_then(|v| v.as_str())
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_string);
        out.push(RepoFile { name: name.to_string(), size, sha256 });
    }
    // Mistral-style repos ship the same weights twice; keep the HF layout.
    if out.iter().any(|f| f.name.starts_with("model") && f.name.ends_with(".safetensors")) {
        out.retain(|f| !(f.name.starts_with("consolidated") && f.name.ends_with(".safetensors")));
    }
    if !out.iter().any(|f| f.name.ends_with(".safetensors")) {
        return Err("the repository has no .safetensors weights (GGUF and PyTorch .bin checkpoints are not supported)".into());
    }
    // Small files first, so a bad tokenizer or config shows up before 20 GB.
    out.sort_by(|a, b| a.size.cmp(&b.size).then(a.name.cmp(&b.name)));
    Ok(out)
}

/// The token `huggingface_hub` would use: `HF_TOKEN`, then the file `hf auth
/// login` writes.
fn hf_token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(var) {
            if !t.trim().is_empty() {
                return Some(t.trim().to_string());
            }
        }
    }
    let file = std::env::var_os("HF_TOKEN_PATH")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("token")))
        .or_else(|| home_dir().map(|h| h.join(".cache/huggingface/token")))?;
    let t = fs::read_to_string(file).ok()?;
    let t = t.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// A curl process. The token goes in through a config on stdin, never on the
/// command line, so it does not show in `ps`.
fn curl(args: &[&str], token: Option<&str>, capture: bool) -> io::Result<std::process::Child> {
    let mut cmd = Command::new("curl");
    cmd.args(["--location", "--retry", "5", "--retry-delay", "2", "--config", "-"]);
    cmd.args(args).stdin(Stdio::piped());
    if capture {
        cmd.stdout(Stdio::piped());
    }
    let mut child = cmd.spawn()?;
    let mut stdin = child.stdin.take().expect("piped stdin");
    if let Some(t) = token {
        // curl's config syntax: a quoted string with backslash escapes.
        let t = t.replace('\\', "\\\\").replace('"', "\\\"");
        writeln!(stdin, "header = \"Authorization: Bearer {t}\"")?;
    }
    drop(stdin);
    Ok(child)
}

/// GET a small document: `(HTTP status, body)`.
fn fetch(url: &str, token: Option<&str>) -> Result<(u32, String), String> {
    let child = curl(&["--silent", "--show-error", "--write-out", "\n%{http_code}", url], token, true)
        .map_err(|e| format!("run curl: {e}"))?;
    let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        return Err(format!("could not reach Hugging Face{}", curl_hint(out.status.code())));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let (body, code) = text.rsplit_once('\n').unwrap_or(("", text.as_str()));
    Ok((code.trim().parse().unwrap_or(0), body.to_string()))
}

/// Download one file into `dir`, resuming a `.part` left by an earlier run and
/// checking the SHA-256 the hub lists for large files.
fn download(repo: &str, sha: &str, f: &RepoFile, dir: &Path, token: Option<&str>) -> Result<(), String> {
    let final_path = dir.join(&f.name);
    if final_path.metadata().map(|m| m.len() == f.size).unwrap_or(false) {
        return Ok(());
    }
    let part = dir.join(format!("{}.part", f.name));
    let url = format!("{HUB}/{repo}/resolve/{sha}/{}", f.name);
    let part_s = part.to_string_lossy().into_owned();
    let mut args = vec!["--fail", "--continue-at", "-", "--output", part_s.as_str()];
    if f.size > (8 << 20) {
        args.push("--progress-bar");
    } else {
        args.extend(["--silent", "--show-error"]);
    }
    args.push(url.as_str());
    let status = curl(&args, token, false)
        .and_then(|c| c.wait_with_output())
        .map_err(|e| format!("run curl: {e}"))?
        .status;
    if !status.success() {
        return Err(format!("download of {} failed{}", f.name, curl_hint(status.code())));
    }
    let got = part.metadata().map(|m| m.len()).unwrap_or(0);
    if f.size > 0 && got != f.size {
        return Err(format!("{}: got {got} bytes, expected {}; run the command again to resume", f.name, f.size));
    }
    if let Some(want) = &f.sha256 {
        let out = Command::new("sha256sum").arg(&part).output();
        if let Ok(out) = out {
            let line = String::from_utf8_lossy(&out.stdout);
            let have = line.split_whitespace().next().unwrap_or("");
            if out.status.success() && !have.eq_ignore_ascii_case(want) {
                let _ = fs::remove_file(&part);
                return Err(format!("{}: checksum mismatch, the partial file was removed; run the command again", f.name));
            }
        }
    }
    fs::rename(&part, &final_path).map_err(|e| format!("rename {}: {e}", part.display()))
}

/// Pack a downloaded mixture-of-experts checkpoint into `dest/dense` +
/// `dest/experts.q4`. It is built in a hidden directory and moved into place at
/// the end, so an interrupted pack never looks like a finished model.
fn pack(src: &Path, dest: &Path, files: &[RepoFile], gptq: bool) -> Result<(), String> {
    let packer = packer_path().ok_or(
        "pack_q4 was not found next to weaver or on PATH; reinstall Weaver, or build it with \
         `cargo build --release --bin pack_q4`",
    )?;
    let work = dest.join(".pack");
    if work.exists() {
        fs::remove_dir_all(&work).map_err(|e| format!("remove {}: {e}", work.display()))?;
    }
    fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    eprintln!("weaver: packing experts for the pager (one pass over the weights; this takes a while)");
    let mut cmd = Command::new(&packer);
    cmd.arg("--src").arg(src).arg("--dense").arg(work.join("dense")).arg("--container").arg(work.join("experts.q4"));
    if gptq {
        cmd.arg("--recover");
    }
    let status = cmd.status().map_err(|e| format!("run {}: {e}", packer.display()))?;
    if !status.success() {
        return Err(format!("pack_q4 failed (exit {}); the download is kept, run the command again", status.code().unwrap_or(-1)));
    }
    // The tokenizer and configs sit beside dense/, where the loader looks for them.
    for f in files.iter().filter(|f| !f.name.ends_with(".safetensors") && !f.name.ends_with(".index.json")) {
        fs::copy(src.join(&f.name), work.join(&f.name)).map_err(|e| format!("copy {}: {e}", f.name))?;
    }
    for name in ["dense", "experts.q4"] {
        let to = dest.join(name);
        if to.is_dir() {
            fs::remove_dir_all(&to).map_err(|e| e.to_string())?;
        } else if to.exists() {
            fs::remove_file(&to).map_err(|e| e.to_string())?;
        }
    }
    for entry in fs::read_dir(&work).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        fs::rename(entry.path(), dest.join(entry.file_name())).map_err(|e| e.to_string())?;
    }
    let _ = fs::remove_dir(&work);
    Ok(())
}

fn packer_path() -> Option<PathBuf> {
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        let p = dir.join("pack_q4");
        if p.is_file() {
            return Some(p);
        }
    }
    std::env::var_os("PATH")
        .and_then(|paths| std::env::split_paths(&paths).map(|d| d.join("pack_q4")).find(|p| p.is_file()))
}

/// Free bytes on the filesystem holding `dir`, from `df`.
fn free_bytes(dir: &Path) -> Option<u64> {
    let out = Command::new("df").args(["-Pk"]).arg(dir).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    line.split_whitespace().nth(3)?.parse::<u64>().ok().map(|k| k * 1024)
}

fn gated_message(repo: &str, have_token: bool) -> String {
    if have_token {
        format!("{repo} is gated or private and the saved token cannot read it; accept its license at {HUB}/{repo} with that account")
    } else {
        format!("{repo} is gated or private: accept its license at {HUB}/{repo}, then set HF_TOKEN (or run `hf auth login`)")
    }
}

fn gib(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
    } else if b >= 1 << 20 {
        format!("{:.0} MiB", b as f64 / (1u64 << 20) as f64)
    } else {
        format!("{:.0} KiB", (b as f64 / 1024.0).max(1.0))
    }
}

/// What a curl failure means, in words, with what to try. curl's exit codes
/// are numbers only a manual explains.
fn curl_hint(code: Option<i32>) -> String {
    let words = match code {
        Some(6) => "the server's name could not be looked up: is this computer online?",
        Some(7) => "the connection was refused: check the internet connection or a proxy",
        Some(28) => "the connection timed out: a slow or dropped network; run the same command again to resume",
        Some(56) | Some(18) => "the connection dropped part-way; run the same command again to resume",
        Some(35) | Some(60) => "a secure connection could not be made: check the computer's clock, or a proxy that inspects traffic",
        Some(22) => "the server refused it: a gated model needs its licence accepted on huggingface.co and HF_TOKEN set",
        Some(23) => "the file could not be written: is the disk full?",
        Some(c) => return format!(" (curl exit {c})"),
        None => return String::new(),
    };
    format!(": {words} (curl exit {})", code.unwrap_or(-1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_ids_and_links_parse_and_traversal_does_not() {
        assert_eq!(parse_repo("Qwen/Qwen2.5-0.5B").unwrap(), "Qwen/Qwen2.5-0.5B");
        assert_eq!(parse_repo("https://huggingface.co/Qwen/Qwen2.5-0.5B/").unwrap(), "Qwen/Qwen2.5-0.5B");
        for bad in ["Qwen", "a/b/c", "../etc", "a/..", "a/b c", "a/$(x)", "/b", "a/"] {
            assert!(parse_repo(bad).is_err(), "{bad} should be rejected");
        }
        assert!(!valid_part("main/../x"));
        assert!(valid_part("v1.0"));
    }

    #[test]
    fn the_listing_keeps_what_the_engine_reads() {
        let j = Json::parse(
            r#"{"sha":"abc","siblings":[
                {"rfilename":".gitattributes","size":10},
                {"rfilename":"README.md","size":10},
                {"rfilename":"config.json","size":700},
                {"rfilename":"tokenizer.json","size":9000},
                {"rfilename":"merges.txt","size":400},
                {"rfilename":"model-00001-of-00002.safetensors","size":5000,"lfs":{"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
                {"rfilename":"consolidated.safetensors","size":9999},
                {"rfilename":"original/model.safetensors","size":5000},
                {"rfilename":"pytorch_model.bin","size":5000},
                {"rfilename":"../evil.json","size":1}
            ]}"#,
        )
        .unwrap();
        let files = select_files(&j).unwrap();
        let names: Vec<&str> = files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["merges.txt", "config.json", "model-00001-of-00002.safetensors", "tokenizer.json"]);
        assert!(files.iter().any(|f| f.sha256.is_some()));
    }

    #[test]
    fn a_repo_without_safetensors_is_refused() {
        let j = Json::parse(r#"{"siblings":[{"rfilename":"config.json","size":1},{"rfilename":"model.gguf","size":9}]}"#).unwrap();
        assert!(select_files(&j).is_err());
    }
}

#[cfg(test)]
mod short_name_tests {
    #[test]
    fn a_pulled_repo_gets_short_words() {
        assert_eq!(super::short_name("Qwen/Qwen2.5-0.5B-Instruct"), "qwen 0.5b");
        assert_eq!(super::short_name("Qwen/Qwen3.5-4B"), "qwen 4b");
        assert_eq!(super::short_name("unsloth/Qwen3-30B-A3B-GGUF"), "qwen 30b");
        assert_eq!(super::short_name("org/SmolLM2"), "smollm2");
    }
}
