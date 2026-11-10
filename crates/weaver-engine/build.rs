//! Compile `bench/weaver_gpu.cu` and link it, without adding a crate.
//!
//! If nvcc is missing the build simply does not define `cfg(cuda)`, and every
//! GPU call site compiles away — the engine stays CPU-only rather than failing.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../bench/weaver_gpu.cu");
    println!("cargo:rustc-check-cfg=cfg(cuda)");

    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let cu = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/weaver_gpu.cu");
    if !cu.exists() {
        return;
    }

    // sm_89 is Ada (RTX 4060). The kernels use no arch-specific features, so a
    // mismatch only costs optimization, not correctness.
    let obj = out.join("weaver_gpu.o");
    let lib = out.join("libweaver_gpu.a");
    let ok = Command::new("nvcc")
        .args(["-O3", "-arch=sm_89", "--compiler-options", "-fPIC", "-c"])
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
    for dir in ["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"] {
        if PathBuf::from(dir).exists() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=cuda");
}
