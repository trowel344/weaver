//! Expert miss deferral: do not wait on a low-ranked expert that missed.
//!
//! Adapted from KTransformers' *Expert Deferral* (Chen et al., SOSP '25, §4.2).
//! There, with `I_k` the MoE input of layer `k`, `S_k` the shared experts,
//! `R^imm_k` the immediate routed experts and `R^def_k` the deferred ones:
//!
//! ```text
//! O_k = I_k + S_k(I_k) + R^imm_k(I_k)                          k = 1
//! O_k = I_k + S_k(I_k) + R^def_{k-1}(I_{k-1}) + R^imm_k(I_k)   1 < k < L
//! O_L = I_L + S_L(I_L) + R^def_{L-1}(I_{L-1}) + R^all_L(I_L)
//! ```
//!
//! A deferred expert is computed on *its own* layer's input, with the gate
//! weight the router gave it (no renormalization of the immediate set), and its
//! output joins the residual one layer late: layer `k+1`'s MoE output, so layer
//! `k+2` is the first to read it. The last layer defers nothing. Decode only.
//!
//! The paper defers a fixed number of the lowest-ranked experts so CPU work can
//! overlap GPU work. Here the point is the drive: only an expert that **missed**
//! the VRAM cache and sits at rank `>= r` is deferred (`WEAVER_DEFER=r`, so the
//! top `r` are always immediate). Its read is issued as usual by `begin_layer`;
//! the layer computes without it; the next MoE layer waits for it (usually it
//! has landed by then) and adds `w * expert(I_k)`. A hit is never deferred, so
//! this is a strict subset of the paper's deferral at the same rank cut.
//!
//! **Off by default.** Measured on the 35B (window B, 896 teacher-forced
//! tokens, host MoE path): r=4 cuts read wait ~42 -> 23 ms/token and costs
//! +4.5% perplexity (89% top-1 agreement, against a 95% run-to-run floor).
//!
//! # The hook
//!
//! Three calls, for a one-row forward, in `moe::moe_block` (host) and in
//! `devdec`'s MoE layer (device):
//!
//! 1. [`take`] at the top of layer `k`'s MoE: the queue from layer `k-1`.
//! 2. [`choose`] after routing, before `begin_layer`: which selected experts to
//!    defer (`rank >= r`, not resident, `k` not the last layer). Announce *all*
//!    selected experts to `begin_layer` so the deferred reads are issued now;
//!    compute only the immediate ones.
//! 3. After the immediate (and shared) experts: compute the taken queue's
//!    experts on its saved input (`next_ready(k-1, ..)`, then `expert(k-1, e)`),
//!    add `w * y` into this layer's output; then [`push`] this layer's deferred
//!    set with a copy of this layer's MoE input row. The device path keeps that
//!    copy on the card too ([`dev_row`]): one buffer is enough, because the
//!    late experts that read it are queued on the same stream before the next
//!    copy overwrites it.
//!
//! [`begin_forward`] (once per `Model::forward`, and again before the host path
//! runs) arms the queue only for a one-row forward and drops anything an
//! abandoned step left behind.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// The rank cut: experts at index `>= r` in the router's (descending) order may
/// be deferred. `None` when `WEAVER_DEFER` is unset, `0`, or unparseable.
pub fn rank_cut() -> Option<usize> {
    static R: OnceLock<Option<usize>> = OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("WEAVER_DEFER")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&r| r > 0)
    })
}

/// One layer's deferred experts and the input they must be computed on.
pub(crate) struct Pending {
    pub layer: usize,
    pub ids: Vec<u32>,
    pub w: Vec<f32>,
    /// The layer's normalized MoE input, on the host.
    pub x: Vec<f32>,
    /// The same row on the device ([`dev_row`]), or 0 on the host path.
    pub dev_x: u64,
}

#[derive(Default)]
struct State {
    /// Armed for this forward: one row, deferral configured.
    active: bool,
    /// Layers this forward runs; the last never defers.
    n_layers: usize,
    pending: Option<Pending>,
    /// Device buffer for one deferred input row: (pointer, floats).
    dev: Option<(u64, usize)>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

static DEFERRED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static LATE_NS: AtomicU64 = AtomicU64::new(0);
static FORWARDS: AtomicU64 = AtomicU64::new(0);

/// Totals since process start: experts deferred, experts dropped (left in the
/// queue by a forward that stopped early), wall time spent waiting for a
/// deferred expert when it was consumed, and armed forwards.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeferStats {
    pub deferred: u64,
    pub dropped: u64,
    pub late_ns: u64,
    pub forwards: u64,
}

pub fn stats() -> DeferStats {
    DeferStats {
        deferred: DEFERRED.load(Ordering::Relaxed),
        dropped: DROPPED.load(Ordering::Relaxed),
        late_ns: LATE_NS.load(Ordering::Relaxed),
        forwards: FORWARDS.load(Ordering::Relaxed),
    }
}

/// Arm (or disarm) deferral for one `Model::forward` of `n` rows.
pub fn begin_forward(n: usize, n_layers: usize) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(p) = s.pending.take() {
            DROPPED.fetch_add(p.ids.len() as u64, Ordering::Relaxed);
        }
        s.active = n == 1 && rank_cut().is_some();
        s.n_layers = n_layers;
        if s.active {
            FORWARDS.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// Which of `sel` (router order, best first) to defer at `layer`.
/// `resident(e)` answers "is expert `e` of this layer already in the fast tier".
pub(crate) fn choose(layer: usize, sel: &[u32], resident: impl Fn(u32) -> Option<bool>) -> Vec<bool> {
    let mut mask = vec![false; sel.len()];
    let (active, n_layers) = STATE.with(|s| {
        let s = s.borrow();
        (s.active, s.n_layers)
    });
    let Some(r) = rank_cut() else { return mask };
    if !active || layer + 1 >= n_layers {
        return mask;
    }
    for (i, &e) in sel.iter().enumerate().skip(r) {
        if resident(e) == Some(false) {
            mask[i] = true;
        }
    }
    mask
}

/// The queue left by an earlier layer, if any.
pub(crate) fn take(layer: usize) -> Option<Pending> {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        match &s.pending {
            Some(p) if p.layer < layer => s.pending.take(),
            _ => None,
        }
    })
}

pub(crate) fn push(p: Pending) {
    DEFERRED.fetch_add(p.ids.len() as u64, Ordering::Relaxed);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(old) = s.pending.replace(p) {
            DROPPED.fetch_add(old.ids.len() as u64, Ordering::Relaxed);
        }
    });
}

/// A device buffer of `n` floats for the deferred input row, allocated once
/// per thread and kept (a few KiB). `None` without a device.
pub(crate) fn dev_row(n: usize) -> Option<u64> {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        match s.dev {
            Some((p, cap)) if cap >= n => Some(p),
            other => {
                if let Some((p, _)) = other {
                    crate::gpu::free_ptr(p);
                }
                let p = crate::gpu::alloc(n * 4)?;
                s.dev = Some((p, n));
                Some(p)
            }
        }
    })
}

pub(crate) fn add_late_ns(ns: u64) {
    LATE_NS.fetch_add(ns, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_defers_only_low_ranked_misses_and_never_the_last_layer() {
        // `rank_cut` reads the environment once; with it unset (the default)
        // nothing is ever deferred. The armed rule is pinned by `tests/defer.rs`,
        // which sets the variable for its own process.
        if rank_cut().is_none() {
            begin_forward(1, 4);
            assert!(choose(0, &[1, 2, 3, 4], |_| Some(false)).iter().all(|d| !d));
            return;
        }
        let r = rank_cut().unwrap();
        begin_forward(1, 4);
        let m = choose(0, &[1, 2, 3, 4, 5, 6, 7, 8], |e| Some(e % 2 == 0));
        for (i, d) in m.iter().enumerate() {
            let e = i as u32 + 1;
            assert_eq!(*d, i >= r && e % 2 == 1);
        }
        assert!(choose(3, &[1, 2, 3, 4, 5, 6, 7, 8], |_| Some(false)).iter().all(|d| !d));
        begin_forward(2, 4);
        assert!(choose(0, &[1, 2, 3, 4, 5, 6, 7, 8], |_| Some(false)).iter().all(|d| !d));
    }
}
