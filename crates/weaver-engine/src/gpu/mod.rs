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

/// What the CUDA runtime reports about the machine, for `weaver doctor`.
#[derive(Clone, Debug)]
pub struct Probe {
    /// Whether this binary has the CUDA backend at all.
    pub built_with_cuda: bool,
    /// Devices the runtime can see (0 on any error).
    pub devices: i32,
    /// Why no device is usable: the runtime's error text, "no CUDA device",
    /// or "built without CUDA".
    pub error: Option<String>,
    /// Device 0's name.
    pub name: Option<String>,
    /// Device 0's compute capability, `(major, minor)`.
    pub sm: (i32, i32),
    /// Versions as CUDA encodes them: 12040 is 12.4; 0 when unknown.
    pub driver: i32,
    pub runtime: i32,
    /// Device 0's memory.
    pub total_bytes: u64,
}
