//! Compile `bench/weaver_gpu.cu` and link it, without adding a crate.
//!
//! If nvcc is missing the build simply does not define `cfg(cuda)`, and every
//! GPU call site compiles away — the engine stays CPU-only rather than failing.

use std::path::PathBuf;
use std::process::Command;

/// `WEAVER_BUILD` for `weaver --version`: the commit, `+dirty` when the tree
/// had uncommitted changes, and when it was built. Two builds of the same
/// version are then told apart, so it is always clear which one is running.
fn build_stamp() {
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/index");
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let hash = git(&["rev-parse", "--short=9", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    let when = Command::new("date")
        .args(["-u", "+%Y-%m-%d %H:%M UTC"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let stamp = format!("{hash}{} {when}", if dirty { "+dirty" } else { "" });
    println!("cargo:rustc-env=WEAVER_BUILD={}", stamp.trim());
    // The checkout this was built from: `weaver update` rebuilds from it when
    // it is still there (a release binary's CI path is not on users' machines).
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default()).join("../..");
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    println!("cargo:rustc-env=WEAVER_SOURCE_DIR={}", root.display());
}

fn main() {
    build_stamp();
    println!("cargo:rerun-if-changed=../../bench/weaver_gpu.cu");
    println!("cargo:rerun-if-changed=../../bench/weaver_gpu_nat_tables.cuh");
    println!("cargo:rustc-check-cfg=cfg(cuda)");
    println!("cargo:rerun-if-env-changed=WEAVER_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=WEAVER_CUDART");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let cu = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/weaver_gpu.cu");
    if !cu.exists() {
        return;
    }

    // sm_89 is Ada (RTX 4060), the only card the numbers were measured on. The
    // kernels need sm_80 or later (`cp.async`, int8 mma). `WEAVER_CUDA_ARCHS`
    // takes a comma list (`80,86,89,90`) for a binary that runs on more cards;
    // the last one also embeds PTX, so a newer GPU can JIT it.
    let archs: Vec<String> = std::env::var("WEAVER_CUDA_ARCHS")
        .unwrap_or_else(|_| "89".into())
        .split(',')
        .map(|a| a.trim().trim_start_matches("sm_").to_string())
        .filter(|a| !a.is_empty())
        .collect();
    let mut gencode = Vec::new();
    for (i, a) in archs.iter().enumerate() {
        let code = if i + 1 == archs.len() {
            format!("[sm_{a},compute_{a}]")
        } else {
            format!("sm_{a}")
        };
        gencode.push(format!("-gencode=arch=compute_{a},code={code}"));
    }
    let obj = out.join("weaver_gpu.o");
    let lib = out.join("libweaver_gpu.a");
    let ok = Command::new("nvcc")
        .args(["-O3", "--threads", "0", "--compiler-options", "-fPIC", "-c"])
        .args(&gencode)
        .arg(&cu)
        .arg("-o")
        .arg(&obj)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        println!("cargo:warning=nvcc unavailable or failed; building without CUDA");
        return;
    }
    let ok = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        println!("cargo:warning=ar failed; building without CUDA");
        return;
    }

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=weaver_gpu");
    // The toolkit's lib64 beside the nvcc that ran, `$CUDA_PATH`/`$CUDA_HOME`,
    // then the usual system places.
    let mut dirs: Vec<PathBuf> = Vec::new();
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(p) = std::env::var_os(var) {
            dirs.push(PathBuf::from(p).join("lib64"));
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        if let Some(bin) = std::env::split_paths(&paths).find(|d| d.join("nvcc").is_file()) {
            if let Some(root) = bin.parent() {
                dirs.push(root.join("lib64"));
                dirs.push(root.join("targets/x86_64-linux/lib"));
            }
        }
    }
    dirs.push("/usr/local/cuda/lib64".into());
    dirs.push("/usr/lib/x86_64-linux-gnu".into());
    dirs.retain(|d| d.is_dir());
    dirs.dedup();
    for dir in &dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    // The CUDA runtime is linked statically when the toolkit ships the archive,
    // so a binary needs only the NVIDIA driver on the machine that runs it.
    // `WEAVER_CUDART=dynamic` links libcudart.so instead.
    let has_static = dirs.iter().any(|d| d.join("libcudart_static.a").is_file());
    if has_static && std::env::var("WEAVER_CUDART").as_deref() != Ok("dynamic") {
        println!("cargo:rustc-link-lib=static=cudart_static");
        for l in ["rt", "dl", "pthread"] {
            println!("cargo:rustc-link-lib=dylib={l}");
        }
    } else {
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=cuda");
}
