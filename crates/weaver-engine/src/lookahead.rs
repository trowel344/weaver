//! The lookahead probe: does layer `j`'s router, applied to a hidden state that
//! exists *before* layer `j`, name the experts layer `j` will actually pick?
//!
//! This is `DESIGN.md` §M3's v2 predictor, measured rather than built. The
//! transition matrix (§16.3) failed because it knows only "which expert follows
//! this one", which is the popular answer the cache already holds. The router
//! lookahead sees the token itself, through the residual stream, which changes
//! slowly from layer to layer.
//!
//! Off unless `WEAVER_LOOKAHEAD_PROBE=1`, and decode-only (`n == 1`): it is a
//! passive instrument. It issues nothing, so the cache it observes is the cache
//! the demand-paged engine would have had anyway.
//!
//! Four predictors, by where the hidden state is taken and how far ahead it looks:
//!
//! * `pre L -> L+1`: the residual after layer `L`'s attention, before its MoE.
//!   Lead time: layer `L`'s MoE (its blob wait) plus `L+1`'s attention.
//! * `post L -> L+1`: the residual after layer `L`'s MoE. Lead: `L+1`'s attention.
//! * `pre L -> L+2` and `post L -> L+2`: the same, two MoE layers ahead.
//!
//! Each predictor normalises with the *target* layer's `post_norm` and ranks by
//! the target router's raw score. For a target layer, at use time, the probe
//! records the actual top-k and which of them were not resident (the misses).
//!
//! Scored, for `m` in `{k, 2k, 4k}`:
//! * recall: actual experts inside the predicted top-`m`;
//! * miss recall: the same, restricted to the experts that were misses;
//! * issued: predicted top-`m` not resident when the prediction was made, i.e.
//!   what a prefetcher would have read; `useful` is the part the layer then used.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::expert::ExpertSource;
use crate::math;
use crate::model::Layer;
use crate::moe::{self, Mlp, MoEParams};

pub const SOURCES: [&str; 4] = ["pre L->L+1", "post L->L+1", "pre L->L+2", "post L->L+2"];
pub const MULTS: [usize; 3] = [1, 2, 4];

static HINT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host time spent computing router hints since the process started, ns. This
/// is on the decode thread's critical path, so it is a cost the prefetch pays.
pub fn hint_ns() -> u64 {
    HINT_NS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Count hint time computed elsewhere (the device-resident decode ranks the
/// lookahead on the host from logits the card produced).
pub fn add_hint_ns(ns: u64) {
    HINT_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_LOOKAHEAD_PROBE").map(|v| v == "1").unwrap_or(false))
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Cell {
    /// Target layers scored.
    pub events: u64,
    /// Actual experts in those layers, and those inside the prediction.
    pub actual: u64,
    pub hit: u64,
    /// Actual experts that were misses, and those inside the prediction.
    pub misses: u64,
    pub miss_hit: u64,
    /// Predicted top-`m` that were not resident at prediction time.
    pub issued: u64,
    /// Of those, the ones the target layer then used.
    pub useful: u64,
    /// Predicted slots in total (`events * m`), for precision.
    pub predicted: u64,
}

#[derive(Default)]
struct Probe {
    /// `(target layer, source index)` -> (ranking, residency of the top 4k at
    /// prediction time).
    pending: HashMap<(usize, usize), (Vec<u32>, Vec<bool>)>,
    cells: [[Cell; 3]; 4],
    /// Every miss in every MoE layer, including layers no predictor covers.
    all_misses: u64,
    all_actual: u64,
    tokens: u64,
}

fn probe() -> &'static Mutex<Probe> {
    static P: OnceLock<Mutex<Probe>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(Probe::default()))
}

/// The router input layer `target` would see if its residual were `x`.
fn rank_for(p: &MoEParams, post_norm: &[f32], eps: f32, x: &[f32]) -> Vec<u32> {
    let mut d = x.to_vec();
    math::rmsnorm(&mut d, post_norm, eps);
    moe::rank_experts(p, &d)
}

/// The next `count` MoE layers after `l`: `(index, router, post_norm)`.
fn moe_after(layers: &[Layer], l: usize, count: usize) -> Vec<(usize, &MoEParams, &[f32])> {
    layers[l + 1..]
        .iter()
        .enumerate()
        .filter_map(|(j, ly)| match &ly.mlp {
            Mlp::Moe(p) => Some((l + 1 + j, p, ly.post_norm.as_slice())),
            _ => None,
        })
        .take(count)
        .collect()
}

/// Hook: the residual after layer `l`'s attention (decode only). Feeds the
/// probe's "pre" predictors and, if the source wants it, hands the pager the
/// router lookahead's guess for layer `l + 1` — the earliest point at which it
/// can be computed.
pub fn after_attn(l: usize, x: &[f32], eps: f32, layers: &[Layer], experts: &mut dyn ExpertSource) {
    let probing = enabled() && matches!(layers[l].mlp, Mlp::Moe(_));
    let hinting = experts.wants_hints();
    if !probing && !hinting {
        return;
    }
    let t0 = std::time::Instant::now();
    let targets = moe_after(layers, l, if probing { 2 } else { 1 });
    let ranks: Vec<Vec<u32>> = targets.iter().map(|&(_, p, norm)| rank_for(p, norm, eps, x)).collect();
    if hinting {
        if let (Some(&(t, p, _)), Some(r)) = (targets.first(), ranks.first()) {
            if t == l + 1 {
                experts.hint_layer(t, &r[..p.top_k.min(r.len())]);
            }
        }
        HINT_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    if probing {
        record(l, 0, &targets, ranks, &*experts);
    }
}

/// Hook: the residual after layer `l`'s MoE (decode only). Probe only.
pub fn after_moe(l: usize, x: &[f32], eps: f32, layers: &[Layer], experts: &dyn ExpertSource) {
    if !enabled() || !matches!(layers[l].mlp, Mlp::Moe(_)) {
        return;
    }
    let targets = moe_after(layers, l, 2);
    let ranks = targets.iter().map(|&(_, p, norm)| rank_for(p, norm, eps, x)).collect();
    record(l, 1, &targets, ranks, experts);
}

/// Hook: layer `l`'s real router input, before `begin_layer` (decode only).
pub fn before_moe(l: usize, mlp: &Mlp, normed: &[f32], experts: &dyn ExpertSource) {
    if let (true, Mlp::Moe(p)) = (enabled(), mlp) {
        score(l, p, normed, experts);
    }
}

/// Store predictions made at `stage` (0 = before layer `l`'s MoE, 1 = after).
fn record(
    l: usize,
    stage: usize,
    targets: &[(usize, &MoEParams, &[f32])],
    ranks: Vec<Vec<u32>>,
    experts: &dyn ExpertSource,
) {
    let mut g = probe().lock().unwrap();
    for (dist, (&(target, p, _), rank)) in targets.iter().zip(ranks).enumerate() {
        debug_assert!(target > l);
        let m = (4 * p.top_k).min(rank.len());
        let res: Vec<bool> = rank[..m]
            .iter()
            .map(|&e| experts.is_resident(target, e as usize).unwrap_or(true))
            .collect();
        g.pending.insert((target, dist * 2 + stage), (rank, res));
    }
}

/// Score every prediction made for layer `l`, against the routing it is about
/// to do on `normed` (its real router input). Call before `begin_layer`, so the
/// residency it sees is the residency the demand pager will see.
fn score(l: usize, p: &MoEParams, normed: &[f32], experts: &dyn ExpertSource) {
    let (sel, _) = moe::route_row_quiet(p, normed);
    let miss: Vec<bool> = sel
        .iter()
        .map(|&e| !experts.is_resident(l, e as usize).unwrap_or(true))
        .collect();
    let mut g = probe().lock().unwrap();
    g.all_actual += sel.len() as u64;
    g.all_misses += miss.iter().filter(|&&m| m).count() as u64;
    for src in 0..SOURCES.len() {
        let Some((rank, res)) = g.pending.remove(&(l, src)) else { continue };
        for (mi, &mult) in MULTS.iter().enumerate() {
            let m = (mult * p.top_k).min(rank.len());
            let top = &rank[..m];
            let c = &mut g.cells[src][mi];
            c.events += 1;
            c.predicted += m as u64;
            for (i, &e) in sel.iter().enumerate() {
                c.actual += 1;
                let inside = top.contains(&e);
                c.hit += inside as u64;
                if miss[i] {
                    c.misses += 1;
                    c.miss_hit += inside as u64;
                }
            }
            for (j, &e) in top.iter().enumerate() {
                if !res[j] {
                    c.issued += 1;
                    c.useful += sel.contains(&e) as u64;
                }
            }
        }
    }
}

/// One decode token finished.
pub fn token() {
    let mut g = probe().lock().unwrap();
    g.tokens += 1;
    g.pending.clear();
}

/// The table, as text. `blob_mb` converts issued-but-unused blobs to MB/token.
pub fn report(top_k: usize, blob_mb: f64) -> String {
    let g = probe().lock().unwrap();
    let t = g.tokens.max(1) as f64;
    let mut s = format!(
        "LOOKAHEAD tokens={} top_k={} actual={} misses={} ({:.2}/token, miss rate {:.2}%)\n",
        g.tokens,
        top_k,
        g.all_actual,
        g.all_misses,
        g.all_misses as f64 / t,
        100.0 * g.all_misses as f64 / g.all_actual.max(1) as f64
    );
    s += "source        m   recall  precision  miss_recall  misses_covered  issued/tok  useful/tok  issued_prec  wasted_MB/tok\n";
    for (si, name) in SOURCES.iter().enumerate() {
        for (mi, &mult) in MULTS.iter().enumerate() {
            let c = g.cells[si][mi];
            let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
            s += &format!(
                "{:<12} {:>3}  {:>6.1}%  {:>8.1}%  {:>10.1}%  {:>7}/{:<7} {:>9.2}  {:>10.2}  {:>10.1}%  {:>12.1}\n",
                name,
                mult * top_k,
                pct(c.hit, c.actual),
                pct(c.hit, c.predicted),
                pct(c.miss_hit, c.misses),
                c.miss_hit,
                c.misses,
                c.issued as f64 / t,
                c.useful as f64 / t,
                pct(c.useful, c.issued),
                (c.issued - c.useful) as f64 * blob_mb / t
            );
        }
    }
    s
}
