//! Weaver inference engine.
//!
//! Layers, top to bottom:
//!
//! * [`math`] — f32 kernels (matvec, RMSNorm, RoPE, softmax).
//! * [`cfg`] — normalizes every family's `config.json` into one shape.
//! * [`weights`] — resolves each family's tensor names into layer structs.
//! * [`attn`] — GQA and MLA attention with a KV cache.
//! * [`moe`] — MoE block: route, group, dispatch through an [`expert::ExpertSource`].
//! * [`model`] — the decoder stack, prefill and decode.
//! * [`gen`] — sampling and the generation loop.
//!
//! Nothing here is per-family: a family is a set of *flags* in [`cfg`], and the
//! tensor names are resolved by trying every known spelling.

pub mod attn;
pub mod cfg;
pub mod expert;
pub mod gen;
pub mod gptq;
pub mod kvtier;
// Compiles to a no-op unless build.rs found nvcc (`cfg(cuda)`).
pub mod gpu;
pub mod math;
pub mod model;
pub mod moe;
pub mod par;
pub mod predict;
pub mod tokenizer;
pub mod weights;

pub use cfg::ArchConfig;
pub use gen::{GenConfig, Generation};
pub use model::Model;
