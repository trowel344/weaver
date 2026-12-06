//! Build a requantized qwen4 expert pack.
//!
//!   cargo run --release --offline -p weaver-engine --bin qwen4_quant -- \
//!       <model dir> <out.qpack> [q3_k]
//!
//! The checkpoint's dense weights, PLE table and tokenizer are untouched; this
//! only rewrites the routed experts, and the pack records the type so the
//! decoder selects the matching native kernel.

use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: qwen4_quant <model dir> <out.qpack> [q3_k]");
        std::process::exit(2);
    }
    let dir = PathBuf::from(&args[0]);
    let out = PathBuf::from(&args[1]);
    let ty = match args.get(2).map(|s| s.as_str()).unwrap_or("q3_k") {
        "q3_k" | "Q3_K" | "q3" => 11,
        other => {
            eprintln!("unsupported expert type {other}; this build writes q3_k");
            std::process::exit(2);
        }
    };
    if let Err(e) = weaver_engine::qwen4::quantize_experts(&dir, &out, ty) {
        eprintln!("qwen4_quant: {e}");
        std::process::exit(1);
    }
    let mb = std::fs::metadata(&out).map(|m| m.len() >> 20).unwrap_or(0);
    println!("wrote {} ({mb} MiB)", out.display());
}
