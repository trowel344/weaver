//! The depth-mixed decoder family (Thinking Machines' Inkling 2 text model,
//! `inkling2` / `inkling2_loop`).
//!
//! It shares little with the rest of the engine's layer shape, so it is its own
//! model rather than a set of flags on [`crate::model::Model`]:
//!
//! * **Depth mixing instead of a residual sum.** Every `n_layers_per_attn_res_block`
//!   layers the running residual is sealed into a *block*; each attention and
//!   MoE input is a softmax mixture over the blocks so far, scored by a learned
//!   per-layer query (`residual_mix`). Full-attention layers mix three streams,
//!   one each for Q, K and V.
//! * **Short causal convolutions** (width 4) after attention, after the MoE, and
//!   on K and V; the full layers' K/V taps are generated per token.
//! * **Attention**: GQA with L2-clipped Q/K, RMS-normalised V, a learned
//!   relative-position bias over 1024 distances, a per-head *sink* logit with a
//!   zero value, a sigmoid output gate, and length scaling of Q on full layers.
//!   Local layers see a 1024-token window.
//! * **MoE**: sigmoid router with a selection-only correction bias, top-8 of 128,
//!   normalised and scaled by `route_scale`; capped SwiGLU
//!   (`cg·tanh(g/cg)·σ(g) · cu·tanh(u/cu)`). Experts are carried in the author's
//!   NVFP4 / MXFP8 encoding and expanded inside the dot product — nothing is
//!   re-rounded (the P2-1b principle).
//! * **A loop**: layers `core_start..core_end` run `num_passes` times with
//!   shared weights; each later pass restarts from the state that entered the
//!   core and reads the previous pass only through low-rank *message
//!   controllers*.
//!
//! Everything is read from `config.json`; the family is recognised by its
//! fields, not by a name. The semantics are transcribed from NVIDIA NeMo
//! Automodel's eager reference; `bench/ref_inkling2.py` is an independent f32
//! transcription the tests compare against.
//!
//! Decode is incremental: per (layer, pass) the engine keeps the attention KV
//! (a ring of `window` rows on local layers) and three rows of convolution
//! history for each of the four convolutions. The depth mixture is per token,
//! so it needs no cross-token state.
//!
//! Decode is incremental: per (layer, pass) the engine keeps the attention KV
//! (a ring of `window` rows on local layers) and three rows of convolution
//! history for each of the four convolutions. The depth mixture is per token,
use std::io;

pub(crate) mod cache;
mod config;
mod experts;
pub mod gguf;
mod kv;
mod layer;
mod model;
mod spec;
#[cfg(test)]
mod native_tests;

pub use config::{LoopCfg, LoopConfig};
pub use experts::e4m3_to_f32;
pub use kv::{AppState, LoopState};
pub(crate) use kv::{AppSnapshot, LoopSnapshot};
pub use layer::{Conv, Controller, ExpertFmt, Experts, Lin, NativeSpec};
pub use spec::{spec_env, SpecDecoder, SpecStats};

/// A cheap rewind point in a depth-mixed state: the position and the tail each
/// layer application must undo. KV rows are not copied; rows past the point are
/// ignored and overwritten as the state grows again.
pub(crate) struct LoopMark(spec::Snap);

pub(crate) fn mark(st: &mut LoopState) -> LoopMark {
    LoopMark(spec::snapshot(st))
}

pub(crate) fn rewind(st: &mut LoopState, mark: &LoopMark) {
    spec::restore(st, &mark.0)
}
pub use model::{prefill_chunk, LoopLayer, LoopModel};

pub(crate) use cache::{nat_store, q3_autoload, q3_store, read_blob, slot_layout, GpuExperts, Prefetch};
pub(crate) use experts::{expert_forward, expert_forward_caps};
pub(crate) use kv::{
    KvRing, DevHist, kv_row_bytes, l2clip, mix, mix_rows, par_rows, rms, rms_rows, Depth,
};
pub(crate) use model::{cores, ATTN_ROWS, GEMM_ROWS, MOE_ROWS};

// Only the module's own tests reach across files for these.
#[cfg(test)]
pub(crate) use experts::packed_gemv;
#[cfg(test)]
pub(crate) use kv::{kv_q4_pack, kv_q8_pack};
#[cfg(test)]
pub(crate) use kv::{kv_q4_row_bytes, kv_q4_unpack, kv_q8_unpack};
#[cfg(test)]
pub(crate) use layer::bf16_matmul_host;
pub(crate) use crate::blocks::relattn::attend_host;

/// Wall time per stage, nanoseconds: attention, routed MoE, everything else
/// in a layer, then the details of loading (3-5), dense GEMVs (6, calls in 7)
/// and of attention (8: KV upload, 9: the device call). Read with [`prof`],
/// [`prof_load`], [`prof_gemv`] and [`prof_attn_dev`]; reset with
/// [`prof_reset`].
pub(crate) static PROF: [std::sync::atomic::AtomicU64; 10] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// `(dense GEMV calls, n)`: time in single-row projections and how many.
pub fn prof_gemv() -> (f64, u64) {
    (PROF[6].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9, PROF[7].load(std::sync::atomic::Ordering::Relaxed))
}

/// `(expert loading, of which reading from the checkpoint, of which copying to the card)` seconds.
pub fn prof_load() -> (f64, f64, f64) {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
    (g(3), g(4), g(5))
}

/// `(KV upload, device attention call)` seconds inside the attention stage:
/// the f16 ring write and everything `loop_attn` costs (staging, copies,
/// kernel, sync).
pub fn prof_attn_dev() -> (f64, f64) {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
    (g(8), g(9))
}

/// `(attention, moe, layer total)` seconds since the last reset.
pub fn prof() -> (f64, f64, f64) {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
    (g(0), g(1), g(2))
}

/// Same as [`prof_reset`]; kept so callers can say what they mean.
pub fn prof_load_reset() {
    prof_reset();
}

pub fn prof_reset() {
    for p in &PROF {
        p.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn prof_add(i: usize, t: std::time::Instant) {
    PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}


pub(crate) fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Fine prefill timers (nanoseconds), see [`FINE_NAMES`]. Only filled when
/// `WEAVER_LOOP_FINE=1` (it adds nothing otherwise but an atomic load).
pub(crate) static FINE: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];
pub const FINE_NAMES: [&str; 18] = ["mix_attn", "msg+ctrl", "norm", "proj", "kvconv", "clip", "attn_core", "wo+gate", "attn_conv", "mix_mlp", "router+topk", "moe_run", "mlp_conv", "residual", "ctrl_host", "ctrl_gemm", "moe_kernels", "moe_prep"];
pub fn fine_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_LOOP_FINE").is_ok_and(|v| v == "1"))
}
pub fn fine() -> Vec<(&'static str, f64)> {
    FINE_NAMES.iter().zip(&FINE).map(|(n, a)| (*n, a.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)).collect()
}
pub(crate) fn fine_add(i: usize, t: &mut std::time::Instant) {
    if fine_on() {
        crate::gpu::pf_sync();
        FINE[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    *t = std::time::Instant::now();
}
