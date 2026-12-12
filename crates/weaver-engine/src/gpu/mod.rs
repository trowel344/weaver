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

/// One card, as the CUDA runtime numbers them.
#[derive(Clone, Debug)]
pub struct Card {
    pub index: i32,
    pub name: String,
    /// Compute capability, `(major, minor)`.
    pub sm: (i32, i32),
    pub total_bytes: u64,
    /// Free memory, when it could be measured.
    pub free_bytes: Option<u64>,
}

impl Card {
    /// Whether the GPU path runs on it (sm_75: RTX 20-series, GTX 16, T4).
    pub fn usable(&self) -> bool {
        self.sm.0 * 10 + self.sm.1 >= 75
    }
}

/// The card to use among `cards`: `WEAVER_GPU_DEVICE` (or `--device`) when set,
/// else the usable card with the most free memory, else the first. With a
/// gaming card and a spare, the spare is often the emptier one: the desktop
/// lives on the other.
pub fn choose_card(cards: &[Card], wanted: Option<i32>) -> i32 {
    if let Some(w) = wanted {
        return w;
    }
    cards
        .iter()
        .filter(|c| c.usable())
        .max_by_key(|c| (c.free_bytes.unwrap_or(0), std::cmp::Reverse(c.index)))
        .map_or(0, |c| c.index)
}

/// The card to use as a second expert tier, if any: `WEAVER_PEER_DEVICE=N`
/// (it may be the main card itself, which tests the path on one GPU), `off`
/// for none; by default the emptiest other usable card.
pub fn peer_card() -> Option<i32> {
    match std::env::var("WEAVER_PEER_DEVICE").ok().as_deref().map(str::trim) {
        Some("off") | Some("none") => return None,
        Some(v) => return v.parse().ok(),
        None => {}
    }
    if device_count() < 2 {
        return None;
    }
    let main = chosen_card();
    cards()
        .into_iter()
        .filter(|c| c.index != main && c.usable())
        .max_by_key(|c| c.free_bytes.unwrap_or(0))
        .map(|c| c.index)
}

/// Bytes of the second card to give its expert slots: `WEAVER_PEER_GIB`, or
/// what it has free less a margin for its own buffers and context.
pub fn peer_budget(free: u64) -> u64 {
    match std::env::var("WEAVER_PEER_GIB").ok().and_then(|v| v.parse::<f64>().ok()) {
        Some(g) => ((g * (1u64 << 30) as f64) as u64).min(free),
        None => free.saturating_sub(768 << 20),
    }
}

/// `WEAVER_GPU_DEVICE`, when it names a card number.
pub fn wanted_card() -> Option<i32> {
    std::env::var("WEAVER_GPU_DEVICE").ok().and_then(|v| v.trim().parse().ok())
}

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

#[cfg(test)]
mod card_tests {
    use super::*;

    fn card(index: i32, sm: (i32, i32), free_gib: Option<u64>) -> Card {
        Card { index, name: format!("card {index}"), sm, total_bytes: 16 << 30, free_bytes: free_gib.map(|g| g << 30) }
    }

    #[test]
    fn the_emptiest_usable_card_is_chosen() {
        // The desktop's card (0) has less free; an old card (2) is skipped.
        let cards = [card(0, (8, 9), Some(6)), card(1, (7, 5), Some(14)), card(2, (6, 1), Some(15))];
        assert_eq!(choose_card(&cards, None), 1);
        // Asked for, a card is used as asked.
        assert_eq!(choose_card(&cards, Some(0)), 0);
        // Equal free memory: the lower number.
        let tie = [card(0, (8, 6), Some(10)), card(1, (8, 6), Some(10))];
        assert_eq!(choose_card(&tie, None), 0);
        // Nothing usable: card 0, and the init refuses it with a message.
        assert_eq!(choose_card(&[card(0, (6, 1), Some(8))], None), 0);
        assert_eq!(choose_card(&[], None), 0);
    }
}
