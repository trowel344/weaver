//! `weaver update`: bring this install up to the newest release.
//!
//! Two kinds of install update differently:
//!
//! - A release binary (from `install.sh`) asks GitHub for the newest release
//!   and, when it is newer, runs that release's `install.sh` into the folder
//!   this binary lives in. The installer checks the download's SHA-256 and
//!   renames the new files into place, so the running `weaver` is never
//!   written over.
//! - A build from a source checkout pulls the checkout (fast-forward only, and
//!   only with no uncommitted changes) and rebuilds with `cargo install`.
//!
//! `weaver update --check` only says whether there is something newer;
//! `--force` reinstalls the newest release even when it is this one (a repair).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Where releases come from; `WEAVER_REPO` points elsewhere (a fork).
fn repo() -> String {
    std::env::var("WEAVER_REPO").unwrap_or_else(|_| "trowel344/weaver".into())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let check = args.iter().any(|a| a == "--check" || a == "-n");
    let force = args.iter().any(|a| a == "--force");
    if let Some(a) = args.iter().find(|a| !matches!(a.as_str(), "--check" | "-n" | "--force")) {
        return Err(format!("update: unknown option {a}\nusage: weaver update [--check | --force]"));
    }
    // `WEAVER_UPDATE_MODE=release` treats a source build as a release install.
    let release = std::env::var("WEAVER_UPDATE_MODE").is_ok_and(|m| m == "release");
    match source_checkout().filter(|_| !release) {
        Some(dir) => update_source(&dir, check),
        None => update_release(check, force),
    }
}

// ---------------------------------------------------------------------------
// Release installs
// ---------------------------------------------------------------------------

fn update_release(check: bool, force: bool) -> Result<(), String> {
    let current = env!("CARGO_PKG_VERSION");
    let tag = latest_tag()?;
    let latest = tag.trim_start_matches('v');
    if !newer(latest, current) && !force {
        println!("weaver {current} is the newest release.");
        return Ok(());
    }
    if newer(latest, current) {
        println!("weaver {latest} is out; this is {current}.");
    } else {
        println!("Reinstalling weaver {latest}.");
    }
    if check {
        println!("Install it with: weaver update");
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| format!("where is this weaver: {e}"))?;
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    let bin_dir = exe.parent().ok_or("this weaver has no folder")?.to_path_buf();

    let tmp = std::env::temp_dir().join(format!("weaver-update-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let script = tmp.join("install.sh");
    let fetched = fetch_installer(&tag, &script);
    let status = fetched.and_then(|()| {
        Command::new("sh")
            .arg(&script)
            .env("WEAVER_VERSION", &tag)
            .env("WEAVER_BIN_DIR", &bin_dir)
            .env("WEAVER_REPO", repo())
            .env("WEAVER_UPDATING", "1")
            .status()
            .map_err(|e| format!("run the installer: {e}"))
    });
    let _ = std::fs::remove_dir_all(&tmp);
    if !status?.success() {
        return Err("the installer stopped; this weaver is unchanged".into());
    }
    println!("\nUpdated to {latest}. `weaver --version` shows the build.");
    Ok(())
}

/// The newest release's tag, from GitHub's API; through `gh` when curl cannot
/// see it (a private repository, with `gh` signed in).
fn latest_tag() -> Result<String, String> {
    let api = format!("https://api.github.com/repos/{}/releases/latest", repo());
    let body = output("curl", &["-fsSL", "--max-time", "20", "-H", "Accept: application/vnd.github+json", &api])
        .or_else(|| output("gh", &["api", &format!("repos/{}/releases/latest", repo())]));
    body.as_deref()
        .and_then(tag_name)
        .ok_or_else(|| {
            format!(
                "could not reach the releases of {} (offline, or the repository is not public); nothing changed",
                repo()
            )
        })
}

/// `"tag_name": "v0.6.0"` out of the release JSON.
pub(crate) fn tag_name(json: &str) -> Option<String> {
    let at = json.find("\"tag_name\"")?;
    let rest = &json[at + 10..];
    let rest = rest[rest.find(':')? + 1..].trim_start();
    let rest = rest.strip_prefix('"')?;
    Some(rest[..rest.find('"')?].to_string()).filter(|t| !t.is_empty())
}

/// `install.sh` as of `tag`, so the installer matches the release it installs.
fn fetch_installer(tag: &str, to: &Path) -> Result<(), String> {
    if let Some(local) = std::env::var_os("WEAVER_INSTALL_SCRIPT") {
        // For testing a release before it is published.
        return std::fs::copy(&local, to).map(|_| ()).map_err(|e| format!("installer: {e}"));
    }
    let url = format!("https://raw.githubusercontent.com/{}/{tag}/install.sh", repo());
    let body = output("curl", &["-fsSL", "--max-time", "60", &url]).or_else(|| {
        output(
            "gh",
            &["api", "-H", "Accept: application/vnd.github.raw", &format!("repos/{}/contents/install.sh?ref={tag}", repo())],
        )
    });
    match body.filter(|b| b.starts_with("#!")) {
        Some(b) => std::fs::write(to, b).map_err(|e| format!("{}: {e}", to.display())),
        None => Err(format!("could not download the installer for {tag}; nothing changed")),
    }
}

/// `a` is a later version than `b` (`0.10.0` > `0.9.3`; a pre-release suffix
/// is ignored).
pub(crate) fn newer(a: &str, b: &str) -> bool {
    let nums = |v: &str| -> Vec<u64> {
        v.split(['-', '+']).next().unwrap_or("").split('.').map(|n| n.parse().unwrap_or(0)).collect()
    };
    nums(a) > nums(b)
}

// ---------------------------------------------------------------------------
// Source builds
// ---------------------------------------------------------------------------

/// The git checkout this binary was built from, when it is still on this
/// machine. A release binary was built on a CI runner whose path is not here.
fn source_checkout() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("WEAVER_SOURCE_DIR"));
    (dir.join(".git").exists() && dir.join("crates/weaver-engine/Cargo.toml").is_file()).then_some(dir)
}

fn update_source(dir: &Path, check: bool) -> Result<(), String> {
    let d = dir.to_string_lossy().to_string();
    let git = |args: &[&str]| -> Option<String> {
        let mut all = vec!["-C", d.as_str()];
        all.extend_from_slice(args);
        output("git", &all)
    };
    println!("This weaver was built from {d}.");
    if git(&["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"]).is_none() {
        return Err("that checkout has no upstream branch to update from; nothing changed".into());
    }
    println!("Fetching…");
    if git(&["fetch", "--quiet"]).is_none() {
        return Err("git fetch failed (offline?); nothing changed".into());
    }
    let behind: usize = git(&["rev-list", "--count", "HEAD..@{u}"]).and_then(|n| n.trim().parse().ok()).unwrap_or(0);
    if behind == 0 {
        println!("The checkout is up to date.");
        if !check {
            println!("To rebuild it anyway: cargo install --force --path {d}/crates/weaver-engine --bin weaver --bin pack_q4 --bin loopedtrans_pack");
        }
        return Ok(());
    }
    println!("{behind} new commit{} upstream.", if behind == 1 { "" } else { "s" });
    if check {
        println!("Install them with: weaver update");
        return Ok(());
    }
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.trim().is_empty());
    if dirty {
        return Err(format!("{d} has uncommitted changes; commit or stash them, then run weaver update again"));
    }
    let pulled = Command::new("git").args(["-C", &d, "pull", "--ff-only", "--quiet"]).status();
    if !pulled.is_ok_and(|s| s.success()) {
        return Err("git pull could not fast-forward (the checkout has its own commits); nothing was rebuilt".into());
    }
    println!("Building (a few minutes)…");
    let built = Command::new("cargo")
        // --force: replace what is there, whichever package installed it.
        .args(["install", "--force", "--quiet", "--path"])
        .arg(dir.join("crates/weaver-engine"))
        .args(["--bin", "weaver", "--bin", "pack_q4", "--bin", "loopedtrans_pack"])
        .status()
        .map_err(|e| format!("run cargo: {e}"))?;
    if !built.success() {
        return Err("the build failed; the weaver you had is still installed".into());
    }
    println!("\nUpdated. `weaver --version` shows the build.");
    Ok(())
}

/// A command's stdout when it ran and succeeded.
fn output(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_by_number() {
        assert!(newer("0.10.0", "0.9.3"));
        assert!(newer("0.6.1", "0.6.0"));
        assert!(!newer("0.6.0", "0.6.0"));
        assert!(!newer("0.5.9", "0.6.0"));
        assert!(!newer("0.6.0-rc1", "0.6.0"));
    }

    #[test]
    fn release_tag_is_read_from_the_api_reply() {
        assert_eq!(tag_name(r#"{"url":"x","tag_name": "v0.6.0","name":"v0.6.0"}"#).as_deref(), Some("v0.6.0"));
        assert_eq!(tag_name(r#"{"message":"Not Found"}"#), None);
    }
}
