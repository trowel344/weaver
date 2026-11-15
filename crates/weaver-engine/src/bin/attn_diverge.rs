//! Diagnostic: does quantizing the dense half change what the *later* layers see?
//!
//! The GPTQ solve calibrates each projection against the Hessian of its layer's
//! **input**. Our calibration is one-shot: the Hessians come from a single
//! forward pass of the *original* model, and every layer is solved against
//! those. The reference implementation is `true_sequential`: it quantizes a
//! layer, then calibrates the next layer against the activations the
//! *quantized* model actually produces.
//!
//! The hypothesis is that this is worth something because the quantization
//! error of layer N becomes part of the input statistics of layer N+1. If the
//! hidden states do not move when the model is quantized, the hypothesis is
//! worth nothing and the effort belongs elsewhere.
//!
//! So this measures whether they move: the relative divergence of the hidden
//! state after each layer, original against quantized, on the same tokens.
//!
//!     cargo run --release --offline -p weaver-engine --bin attn_diverge -- \
//!         --model target/hf/Qwen2.5-0.5B --tokens 512

use std::path::PathBuf;

use weaver_engine::expert::NoExperts;
use weaver_engine::model::Model;
use weaver_engine::tokenizer::Tokenizer;

fn relative(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| ((*x as f64) - (*y as f64)).powi(2))
        .sum();
    let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

fn main() {
    let mut model_dir = PathBuf::from("target/hf/Qwen2.5-0.5B");
    let mut tokens = 512usize;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_dir = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default());
                i += 2;
            }
            "--tokens" => {
                tokens = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(tokens);
                i += 2;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }

    let tk = Tokenizer::open(&model_dir).expect("tokenizer");
    let text = std::fs::read_to_string(model_dir.join("ppl_corpus.txt")).expect("corpus");
    let ids = tk.encode(&text);
    let ids = &ids[..tokens.min(ids.len())];

    // The original model.
    let mut m = Model::load(&model_dir).expect("load").model;
    let mut ex = NoExperts;
    let (_, want) = m.forward_trace(ids, &mut ex);
    let n_layers = want.len();
    println!("{n_layers} layers, {tokens} tokens");

    // Now quantize the dense half and trace again. The solve needs a
    // calibration pass, which `bench_ppl` does; here we reuse the payload it
    // cached, so run bench_ppl first for the width being measured.
    let payload = model_dir.join("dense_q4-32x512g128actd0.0100s.wvq4");
    if !payload.exists() {
        eprintln!(
            "no cached payload at {}; run bench_ppl with WEAVER_DENSE_Q4=1 first",
            payload.display()
        );
        std::process::exit(2);
    }
    let mut m = Model::load(&model_dir).expect("load").model;
    let n = m.load_dense_payloads(&payload).expect("payload");
    eprintln!("loaded {n} dense payloads");
    let mut ex = NoExperts;
    let (_, got) = m.forward_trace(ids, &mut ex);

    println!("layer   relative divergence of the hidden state");
    for (i, (w, g)) in want.iter().zip(got.iter()).enumerate() {
        // The trace's first entry is the embedding, not a layer's output.
        println!("{:>5}   {:.6e}", i, relative(w, g));
    }
    let last = want.len().saturating_sub(1);
    println!(
        "\nfinal layer divergence: {:.6e}",
        relative(&want[last], &got[last])
    );
}
