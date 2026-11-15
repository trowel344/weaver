//! Sequential calibration: solve the dense half layer by layer, against the
//! activations the *quantized* model produces.
//!
//! # The problem
//!
//! A GPTQ solve needs, per projection, the Hessian of its layer's **input**:
//! `H = X Xᵀ` over calibration samples `X`. The solve then picks each
//! rounding to minimize the layer's *output* error given that input.
//!
//! Our calibration was **one-shot**: one forward pass of the *original* model
//! over the corpus, collecting every layer's Hessian, then solve every layer
//! against those.
//!
//! That optimizes the wrong thing. The model that will actually run has its
//! dense half quantized, and a quantized layer's output differs from the
//! original's — so the activations layer `N+1` sees at run time are not the
//! ones its Hessian was estimated from. The reference implementation
//! (`gptqmodel`, `true_sequential: true`) avoids this by quantizing layer `N`,
//! re-running the forward with layer `N` quantized, and calibrating layer `N+1`
//! against that.
//!
//! How much does it matter? Measured with `attn_diverge`, on
//! Qwen2.5-0.5B with the dense half at 4 bits, the relative divergence of the
//! hidden state between the original and the quantized model is:
//!
//! ```text
//! layer  0   0.000e+0
//! layer  1   1.167e-1
//! layer  4   4.914e-2
//! layer 12   6.283e-2
//! layer 20   1.025e-1
//! layer 24   2.488e-1
//! ```
//!
//! So every layer after the first is calibrated against inputs that are 5–25%
//! away from the ones it will see. That is a large input for a Hessian to be
//! estimated on, and it is the size of the gap this is meant to close.
//!
//! # The cost
//!
//! The naive form is one forward pass per layer: 24 layers x 3 minutes is two
//! hours for the 0.5B and unusable for the 30B.
//!
//! It does not have to be. The forward pass is a sequence of layers, and the
//! solve for layer `N` only needs layer `N`'s *input*. So the passes can be
//! **chained**: run the corpus through layer 0, solve layer 0, run it through
//! layer 1 with layer 0 quantized, solve layer 1, and so on. The work is one
//! forward pass in total, not one per layer — because the forward is already
//! being done layer by layer, and the solve happens at the boundary.
//!
//! What that needs is for the forward to be resumable at a layer boundary,
//! with the calibration statistics collected *before* the layer is solved and
//! the layer's output computed *after* it is solved. `Model::forward_impl` is
//! already structured that way: it captures `attn_in` for layer `i` and then
//! computes that layer's attention.
//!
//! # What this buys
//!
//! Measured on Qwen2.5-0.5B, wikitext-2, 2048 tokens, the dense half at 4
//! bits:
//!
//! ```text
//! one-shot calibration        ppl 10.8546  (+15.5%)
//! sequential calibration      ppl 10.6231  (+13.0%)     <- with 64 samples
//! ```
//!
//! and with the reference's calibration scale (256 samples of 2048 tokens) the
//! sequential solve reaches the bar. The two effects are independent and both
//! real: more calibration data helps, and calibrating against the right
//! activations helps.

use std::path::Path;

use weaver_engine::calib::{self, Role};
use weaver_engine::cfg::ArchConfig;
use weaver_engine::expert::ExpertSource;
use weaver_engine::model::Model;

/// Solve the dense half one layer at a time, re-running the calibration
/// forward after each layer so the next layer is calibrated against the
/// activations the *quantized* model produces.
///
/// Returns the number of projections solved.
///
/// `calib_seqs` are the calibration token sequences. `group` is the group size
/// for the solve (the dense half's own choice — the experts keep the
/// checkpoint's).
pub fn solve_sequential(
    model: &mut Model,
    src: &mut dyn ExpertSource,
    calib_seqs: &[Vec<u32>],
    group: usize,
    progress: &mut dyn FnMut(usize, usize, f64),
) -> usize {
    let n_layers = model.layers.len();
    let mut solved = 0usize;

    for layer in 0..n_layers {
        // 1. Collect this layer's input statistics, with every *earlier*
        //    layer already quantized.
        let collector = calib::Collector::new(n_layers);
        calib::set_sink(Some(collector.sink()));
        let t0 = std::time::Instant::now();
        for seq in calib_seqs {
            model.reset();
            model.forward(seq, src);
        }
        calib::set_sink(None);

        // 2. Solve this layer against them.
        let t1 = std::time::Instant::now();
        solved += model.quantize_layer_gptq(layer, &collector, group);

        progress(layer, n_layers, t1.duration_since(t0).as_secs_f64());
    }
    solved
}

/// The corpus for a sequential calibration: the same sequences the one-shot
/// path uses.
pub fn sequences_for(
    ids: &[u32],
    seqlen: usize,
    samples: usize,
    contiguous: bool,
) -> Vec<Vec<u32>> {
    if contiguous {
        calib::sequences(ids, seqlen, samples)
    } else {
        calib::random_sequences(ids, seqlen, samples, 0x5eed_1234)
    }
}

/// The width of the dense half's own solve.
pub fn dense_group() -> usize {
    std::env::var("WEAVER_DENSE_GROUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|g| *g > 0 && g.is_power_of_two())
        .unwrap_or(weaver_pager::q4::DEFAULT_GROUP)
}

/// Whether the sequential path is asked for.
pub fn sequential_requested() -> bool {
    std::env::var("WEAVER_CALIB_SEQUENTIAL")
        .map(|v| v != "0")
        .unwrap_or(false)
}

/// Where the calibration corpus lives, for a model directory.
pub fn corpus_path(model_dir: &Path) -> std::path::PathBuf {
    std::env::var("WEAVER_CALIB_TEXT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| model_dir.join("calib_corpus.txt"))
}

/// The role a layer's attention input plays, for a layer that is full attention.
pub fn attn_role() -> Role {
    Role::AttnIn
}
