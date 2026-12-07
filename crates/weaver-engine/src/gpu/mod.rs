//! VRAM-resident weights and a device GEMV, called through a raw FFI shim.
//!
//! The mirror is keyed by `(address, len)` of the host tensor, so `math::matvec`
//! can dispatch to the GPU with no changes at the call sites and no handle
//! plumbing through attention and MoE. A weight that was never uploaded simply
//! runs on the CPU, which keeps the two paths directly comparable.
//!
//! # The backends
//!
//! There are two implementations, chosen at compile time:
//!
//! * `cuda` — the real one, behind the `extern "C"` shim. Present only when
//!   `build.rs` found nvcc.
//! * `stub` — the CPU-only build, where every entry point reports "no GPU" and
//!   the caller falls back to the host path.
//!
//! They are kept apart on purpose: the CUDA side has real allocation, real
//! copies and real kernels, and a single implementation with the bodies
//! switched would have to carry both. What the two *must* agree on is the
//! surface below, because that is what `math`, `attn` and `expert` program
//! against — and a CPU build has to answer every one of those questions, or
//! the engine will not compile without a card.
//!
//! The public surface of this module is exactly the union of the two
//! backends', and it is re-exported from whichever one is compiled in.
//!
//! # One caller at a time
//!
//! The CUDA side keeps its scratch buffers, staging and stream as process
//! globals and grows them in place, so it must be driven from one thread at a
//! time (the engine does: one model, one request). Two threads calling in at
//! once can free each other's buffers. Tests therefore run serially by default
//! (`RUST_TEST_THREADS=1` in `.cargo/config.toml`).

#[cfg(cuda)]
mod cuda;
#[cfg(not(cuda))]
mod stub;

#[cfg(cuda)]
pub use cuda::*;
#[cfg(not(cuda))]
pub use stub::*;
