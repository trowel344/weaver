//! Weaver inference engine.
//!
//! Layers, top to bottom:
//!
//! * [`math`] — f32 kernels (matvec, RMSNorm, RoPE, softmax).
//! * [`mod@cfg`] — normalizes every family's `config.json` into one shape.
//! * [`weights`] — resolves each family's tensor names into layer structs.
//! * [`attn`] — GQA, MLA and GatedDeltaNet attention with a KV cache.
//! * [`moe`] — MoE block: route, group, dispatch through an [`expert::ExpertSource`].
//! * [`model`] — the decoder stack, prefill and decode.
//! * [`gen`] — sampling and the generation loop.
//! * [`spec`] — speculative decode as expert amortization (`DESIGN.md` §5, M7).
//!
//! And the pieces they lean on:
//!
//! * [`budget`] — what the KV cache will cost, and a refusal that says so.
//! * [`expert`] — where an expert's weights come from: resident, paged, or 4-bit.
//! * [`gpu`] — VRAM-resident weights and the device GEMV, when there is a card.
//! * [`kvtier`] — the KV cache's own tiering between host memory and the device.
//! * [`tokenizer`] — the byte-pair tokenizer.
//! * [`gptq`] — reading GPTQ-quantized checkpoints.
//! * [`par`] — the thread pool and the cost-balanced split.
//! * [`predict`] — the next-layer transition oracle the pager reads ahead with.
//! * [`chat`] — the terminal setup screens and chat loop behind `weaver`.
//!
//! Nothing here is per-family: a family is a set of *flags* in [`mod@cfg`], and the
//! tensor names are resolved by trying every known spelling.

pub mod attn;
pub mod blocks;
pub mod budget;
pub mod calib;
pub mod calib_seq;
pub mod cfg;
#[cfg_attr(not(cuda), allow(dead_code))] // its device rows exist only with CUDA
pub mod defer;
pub mod depth;
mod depth_dev;
pub mod describe;
pub mod doctor;
pub mod expert;
pub mod gen;
pub mod gguf_import;
pub mod gguf_map;
#[cfg(test)]
mod gguf_tests;
pub mod gptq;
pub mod gptq_solve;
pub mod loopedtrans;
pub mod memguard;
pub mod qwen4;
pub mod kvtier;
// The device decode's helpers are reached only through CUDA paths; a CPU
// build compiles them for the shared types and never calls them.
#[cfg_attr(not(cuda), allow(dead_code))]
pub mod devdec;
pub mod lookahead;
// Compiles to a no-op unless build.rs found nvcc (`cfg(cuda)`).
pub mod gpu;
pub mod locate;
pub mod math;
pub mod model;
pub mod moe;
pub mod ollama;
pub mod mtp;
pub mod mtpdec;
pub mod par;
pub mod predict;
pub mod pull;
pub mod q4file;
pub mod chat;
pub mod cpu_experts;
pub mod spec;
pub mod tokenizer;
pub mod update;
pub mod weights;

pub use cfg::ArchConfig;
pub use gen::{GenConfig, Generation};
pub use model::Model;
pub mod pftrace;
