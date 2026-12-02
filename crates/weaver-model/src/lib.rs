//! Weaver model core.
//!
//! The model-agnostic pieces that sit above the pager: read a checkpoint's shape
//! and weights, route tokens to experts, and dispatch them. Deliberately split
//! into a *reference* implementation (correct, slow, CPU) and the structure the
//! CUDA kernels will mirror — the reference is the oracle the kernels get
//! checked against, not a fallback nobody runs.

pub mod config;
pub mod dispatch;
pub mod gguf;
pub mod json;
pub mod router;
pub mod safetensors;
pub mod trace;
