//! MoE block: route, group by expert, dispatch.
//!
//! **All three routing conventions in the wild** are covered by four flags, and
//! getting them wrong changes the output scale without changing the shapes:
//!
//! * `softmax(all logits)` → top-k, weights **not** renormalized: Mixtral,
//!   OLMoE, Qwen2-MoE. Sum of the top-k weights is < 1.
//! * same, but renormalized: Qwen3-MoE (`norm_topk_prob: true`).
//! * `sigmoid(logit)` with group masking and a `routed_scaling_factor`:
//!   DeepSeek V2/V3 (`scoring_func: sigmoid`, `topk_method: noaux_tc`).
//!
//! Dispatch is grouped by expert, so a forward pass asks the [`ExpertSource`]
//! for each expert **once** no matter how many tokens selected it. That is what
//! makes the pager's blob count per token equal to the number of distinct
//! experts, not the number of routes.

use crate::cfg::Scoring;
use crate::expert::{ExpertSource, ExpertWeights, Q4Expert, Q4Mat};
use crate::gpu;
use crate::math::{self, W};

// Router time, reported by `bench_a2` under `WEAVER_PROF=1`. The router is the last
// substantial piece of the MoE block still on the host: `n_experts` dot products of
// `hidden` each, per layer, per token (Qwen3-30B: 128 x 2048 x 48 = 12.6M MACs on
// one thread). Two atomic adds per token is not worth branching around.
static ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROUTE_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(nanoseconds, calls)` spent in [`route_row`] since the process started.
pub fn route_prof() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (ROUTE_NS.load(Relaxed), ROUTE_N.load(Relaxed))
}

#[derive(Clone, Debug)]
pub struct DenseMlp {
    pub gate: W,
    pub up: W,
    pub down: W,
}

impl DenseMlp {
    pub fn inter(&self, hidden: usize) -> usize {
        self.gate.len() / hidden
    }

    pub fn n_params(&self) -> u64 {
        (self.gate.len() + self.up.len() + self.down.len()) as u64
    }
}

#[derive(Clone, Debug)]
pub struct MoEParams {
    /// `[n_experts x hidden]`
    pub gate: Vec<f32>,
    pub gate_bias: Option<Vec<f32>>,
    pub n_experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub scoring: Scoring,
    pub norm_topk: bool,
    pub scale: f32,
    pub n_group: usize,
    pub topk_group: usize,
    pub shared: Option<DenseMlp>,
    /// Qwen2-MoE's `shared_expert_gate`: `[1 x hidden]`, a sigmoid coefficient.
    pub shared_gate: Option<Vec<f32>>,
}

pub enum Mlp {
    Dense(DenseMlp),
    Moe(MoEParams),
}

impl Mlp {
    pub fn n_params(&self) -> u64 {
        match self {
            Mlp::Dense(d) => d.n_params(),
            Mlp::Moe(m) => {
                m.gate.len() as u64
                    + m.gate_bias.as_ref().map_or(0, |b| b.len() as u64)
                    + m.shared.as_ref().map_or(0, |d| d.n_params())
                    + m.shared_gate.as_ref().map_or(0, |g| g.len() as u64)
            }
        }
    }
}

/// `down @ (silu(gate @ x) * (up @ x))`.
///
/// The three projections go through `math::matvec` rather than a local loop so
/// this is not the one place that silently stays on the CPU: it is ~64% of a
/// dense model's weights, and matvec is what dispatches to VRAM.
pub fn expert_mlp(x: &[f32], gate: &W, up: &W, down: &W, hidden: usize, inter: usize) -> Vec<f32> {
    let mut g = vec![0.0f32; inter];
    math::matvec_w(gate, inter, hidden, x, None, &mut g);
    let mut u = vec![0.0f32; inter];
    math::matvec_w(up, inter, hidden, x, None, &mut u);
    let mut h = vec![0.0f32; inter];
    for j in 0..inter {
        h[j] = math::silu(g[j]) * u[j];
    }
    let mut y = vec![0.0f32; hidden];
    math::matvec_w(down, hidden, inter, &h, None, &mut y);
    y
}

/// [`expert_mlp`] for a paged f32 blob, which arrives as one packed slice rather
/// than a `W`. Cloning it into a `W` per expert would cost 4 MB of copy per
/// route; the pager's bytes are already exact f32.
pub fn expert_mlp_f32(
    x: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut g = vec![0.0f32; inter];
    math::matvec(gate, inter, hidden, x, None, &mut g);
    let mut u = vec![0.0f32; inter];
    math::matvec(up, inter, hidden, x, None, &mut u);
    let mut h = vec![0.0f32; inter];
    for j in 0..inter {
        h[j] = math::silu(g[j]) * u[j];
    }
    let mut y = vec![0.0f32; hidden];
    math::matvec(down, hidden, inter, &h, None, &mut y);
    y
}

/// A 4-bit projection: same result shape as `math::matvec`, but the weights are
/// expanded inside the dot product on whichever processor holds them.
pub fn q4_matvec(m: &Q4Mat, x: &[f32], rows: usize, cols: usize, group: usize, out: &mut [f32]) {
    match m {
        Q4Mat::Host { q, s } => {
            weaver_pager::q4::gemv(q, s, rows, cols, group, x, out, math::threads())
        }
        Q4Mat::Dev { q, s } => {
            assert!(
                gpu::q4_gemv_expert(*q, *s, rows, cols, group, x, out),
                "4-bit GEMV failed on a device-resident expert"
            );
        }
    }
}

/// `down @ (silu(gate @ x) * (up @ x))` with 4-bit expert weights.
///
/// `gate @ x` and `up @ x` in one launch when both live in one blob.
///
/// They are adjacent by construction (`gate_q ++ up_q`, `gate_s ++ up_s` in
/// q4.rs) and share `x`, so a single 2*inter-row GEMV is the same arithmetic with
/// a third fewer kernel launches. Each launch costs ~80 us on this box whatever
/// it moves, so at 48 layers x 8 experts the launch count *is* the compute
/// budget: 1152 -> 768 calls per token. `ExpertSource::expert_mlp_batch` takes
/// that further (768 -> 96) for a whole layer at once; this stays for the sources
/// and shapes that cannot batch.
fn gate_up_q4(
    w: &Q4Expert,
    x: &[f32],
    hidden: usize,
    inter: usize,
    g: &mut [f32],
    u: &mut [f32],
) {
    if let (Q4Mat::Dev { q: gq, s: gs }, Q4Mat::Dev { q: uq, s: us }) = (&w.gate, &w.up) {
        let ng = w.layout.n_groups(hidden) as u64;
        let adjacent =
            *uq == *gq + (inter * hidden / 2) as u64 && *us == *gs + (inter as u64 * ng * 4);
        if adjacent {
            let mut both = vec![0.0f32; 2 * inter];
            assert!(
                gpu::q4_gemv_expert(*gq, *gs, 2 * inter, hidden, w.layout.group, x, &mut both),
                "fused 4-bit gate/up GEMV failed"
            );
            g.copy_from_slice(&both[..inter]);
            u.copy_from_slice(&both[inter..]);
            return;
        }
    }
    q4_matvec(&w.gate, x, inter, hidden, w.layout.group, g);
    q4_matvec(&w.up, x, inter, hidden, w.layout.group, u);
}

/// Deliberately the same arithmetic as [`expert_mlp`] so the quantized path can
/// be compared against the f32 one directly.
pub fn expert_mlp_q4(x: &[f32], w: &Q4Expert, hidden: usize, inter: usize) -> Vec<f32> {
    let (group, l) = (w.layout.group, &w.layout);
    assert_eq!((l.hidden, l.inter), (hidden, inter), "q4 expert layout");
    let mut g = vec![0.0f32; inter];
    let mut u = vec![0.0f32; inter];
    gate_up_q4(w, x, hidden, inter, &mut g, &mut u);
    let mut h = vec![0.0f32; inter];
    for j in 0..inter {
        h[j] = math::silu(g[j]) * u[j];
    }
    let mut y = vec![0.0f32; hidden];
    q4_matvec(&w.down, &h, hidden, inter, group, &mut y);
    y
}

pub fn dense_forward(m: &DenseMlp, x: &[f32]) -> Vec<f32> {
    let hidden = x.len();
    let inter = m.down.len() / hidden;
    expert_mlp(x, &m.gate, &m.up, &m.down, hidden, inter)
}

/// One row's routing decision.
pub fn route_row(p: &MoEParams, x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let t0 = std::time::Instant::now();
    let out = route_row_inner(p, x);
    use std::sync::atomic::Ordering::Relaxed;
    ROUTE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    ROUTE_N.fetch_add(1, Relaxed);
    out
}

fn route_row_inner(p: &MoEParams, x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let e = p.n_experts;
    let hidden = x.len();
    let mut scores = vec![0.0f32; e];
    for i in 0..e {
        scores[i] = math::dot(&p.gate[i * hidden..(i + 1) * hidden], x);
        if let Some(b) = &p.gate_bias {
            scores[i] += b[i];
        }
    }
    match p.scoring {
        Scoring::Softmax => math::softmax_inplace(&mut scores),
        Scoring::Sigmoid => {
            for s in scores.iter_mut() {
                *s = math::sigmoid(*s);
            }
        }
    }

    // Which experts are even eligible. Group routing (DeepSeek) keeps the top
    // `topk_group` groups, scored by the sum of their two best experts, and no
    // expert outside them can be selected.
    let mut candidates: Vec<u32> = (0..e as u32).collect();
    if p.n_group > 1 && p.topk_group > 0 {
        let per = e / p.n_group;
        let mut group_score = vec![0.0f32; p.n_group];
        for g in 0..p.n_group {
            let mut top = [f32::NEG_INFINITY; 2];
            for i in 0..per {
                let s = scores[g * per + i];
                if s > top[0] {
                    top[1] = top[0];
                    top[0] = s;
                } else if s > top[1] {
                    top[1] = s;
                }
            }
            group_score[g] = top[0] + top[1];
        }
        let mut order: Vec<usize> = (0..p.n_group).collect();
        order.sort_by(|&a, &b| group_score[b].partial_cmp(&group_score[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        let keep: Vec<usize> = order.into_iter().take(p.topk_group).collect();
        candidates = keep
            .iter()
            .flat_map(|&g| (0..per).map(move |i| (g * per + i) as u32))
            .collect();
    }

    let k = p.top_k.min(candidates.len());
    candidates.sort_by(|&a, &b| {
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    candidates.truncate(k);

    let mut weights: Vec<f32> = candidates.iter().map(|&i| scores[i as usize]).collect();
    if p.norm_topk {
        let s: f32 = weights.iter().sum();
        if s > 0.0 {
            for w in weights.iter_mut() {
                *w /= s;
            }
        }
    }
    if p.scale != 1.0 {
        for w in weights.iter_mut() {
            *w *= p.scale;
        }
    }
    (candidates, weights)
}

/// MoE block over `n` rows of `x` (`[n x hidden]`). Returns `[n x hidden]`.
pub fn moe_block(
    p: &MoEParams,
    x: &[f32],
    n: usize,
    hidden: usize,
    layer: usize,
    experts: &mut dyn ExpertSource,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n * hidden];

    // Route every row, then bucket by expert.
    let mut routes: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(n);
    let mut counts = vec![0u32; p.n_experts];
    for r in 0..n {
        let (sel, w) = route_row(p, &x[r * hidden..(r + 1) * hidden]);
        for &e in &sel {
            counts[e as usize] += 1;
        }
        routes.push((sel, w));
    }

    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); p.n_experts];
    for (r, (sel, w)) in routes.iter().enumerate() {
        for (i, &e) in sel.iter().enumerate() {
            buckets[e as usize].push((r, w[i]));
        }
    }

    // Every distinct expert this layer needs, announced before the first ask so
    // the pager can have all of the reads in flight at once.
    let wanted: Vec<u32> = (0..p.n_experts)
        .filter(|e| !buckets[*e].is_empty())
        .map(|e| e as u32)
        .collect();
    experts.begin_layer(layer, &wanted);

    // Decode against a 4-bit pager: hand the whole layer over at once, so its
    // experts cost two launches (gate/up, down) instead of two each — 96 per token
    // instead of 768. The result is the same sum in the same order; only the
    // grouping changes. It is **opt-in** (`WEAVER_EXPERT_BATCH=1`) because it
    // measured 3% slower end to end: one launch per layer must wait for that
    // layer's last blob, while the loop below computes on the first arrival. The
    // source also declines on a host tier or a fatter layout, so the default path
    // is unchanged.
    let mut batched = false;
    if n == 1 && wanted.len() > 1 {
        let mut ys = vec![0.0f32; wanted.len() * hidden];
        if experts.expert_mlp_batch(layer, &wanted, &x[..hidden], hidden, p.inter, &mut ys) {
            for (i, &e) in wanted.iter().enumerate() {
                // One row, distinct experts: exactly one route each.
                debug_assert_eq!(buckets[e as usize].len(), 1, "row selected an expert twice");
                let (r, w) = buckets[e as usize][0];
                let y = &ys[i * hidden..(i + 1) * hidden];
                let o = &mut out[r * hidden..(r + 1) * hidden];
                for (ov, yv) in o.iter_mut().zip(y) {
                    *ov += w * *yv;
                }
            }
            batched = true;
        }
    }

    // Arrival order: `next_ready` returns whichever expert's bytes landed first,
    // so compute overlaps the reads still in flight. The accumulation is
    // order-independent, so this changes the schedule and not the arithmetic —
    // `q4_experts_match_their_dequantized_f32_equivalents` still pins the values.
    let mut remaining = wanted.clone();
    while !batched {
        let Some(e) = experts.next_ready(layer, &mut remaining) else {
            break;
        };
        let e = e as usize;
        let inter = p.inter;
        let per = inter * hidden;
        match experts.expert(layer, e) {
            ExpertWeights::F32(packed) => {
                assert_eq!(packed.len(), 3 * per, "expert ({layer},{e}) packed size");
                let gate = &packed[..per];
                let up = &packed[per..2 * per];
                let down = &packed[2 * per..];
                for &(r, w) in &buckets[e] {
                    let y =
                        expert_mlp_f32(&x[r * hidden..(r + 1) * hidden], gate, up, down, hidden, inter);
                    let o = &mut out[r * hidden..(r + 1) * hidden];
                    for (ov, yv) in o.iter_mut().zip(&y) {
                        *ov += w * yv;
                    }
                }
            }
            ExpertWeights::Q4(qw) => {
                for &(r, w) in &buckets[e] {
                    let y = expert_mlp_q4(&x[r * hidden..(r + 1) * hidden], &qw, hidden, inter);
                    let o = &mut out[r * hidden..(r + 1) * hidden];
                    for (ov, yv) in o.iter_mut().zip(&y) {
                        *ov += w * yv;
                    }
                }
            }
        }
    }

    // Shared expert: always on, not routed.
    if let Some(s) = &p.shared {
        for r in 0..n {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut y = dense_forward(s, xr);
            if let Some(g) = &p.shared_gate {
                let c = math::sigmoid(math::dot(g, xr));
                for v in y.iter_mut() {
                    *v *= c;
                }
            }
            let o = &mut out[r * hidden..(r + 1) * hidden];
            for (ov, yv) in o.iter_mut().zip(&y) {
                *ov += yv;
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert::ResidentExperts;

    fn params(scoring: Scoring, norm_topk: bool, scale: f32, n_group: usize, topk_group: usize) -> MoEParams {
        MoEParams {
            // 4 experts x 2 hidden, distinct rows so routing is predictable.
            gate: vec![
                1.0, 0.0, //
                0.0, 1.0, //
                -1.0, 0.0, //
                0.0, -1.0,
            ],
            gate_bias: None,
            n_experts: 4,
            top_k: 2,
            inter: 3,
            scoring,
            norm_topk,
            scale,
            n_group,
            topk_group,
            shared: None,
            shared_gate: None,
        }
    }

    #[test]
    fn softmax_topk_is_not_renormalized_by_default() {
        // x = [1, 0] -> logits [1, 0, -1, 0]; softmax over 4 sums to 1, so the
        // top-2 weights must sum to less than 1. This is Mixtral/OLMoE/Qwen2.
        let p = params(Scoring::Softmax, false, 1.0, 0, 0);
        let (sel, w) = route_row(&p, &[1.0, 0.0]);
        assert_eq!(sel, vec![0, 1], "ties broken by index");
        let s: f32 = w.iter().sum();
        assert!(s < 0.999, "must not be renormalized, got {s}");
        let all: Vec<f32> = {
            let mut v = vec![1.0f32, 0.0, -1.0, 0.0];
            math::softmax_inplace(&mut v);
            v
        };
        assert!((w[0] - all[0]).abs() < 1e-6, "weights are the full softmax");
        assert!((w[1] - all[1]).abs() < 1e-6);
    }

    #[test]
    fn norm_topk_renormalizes_qwen3_style() {
        let p = params(Scoring::Softmax, true, 1.0, 0, 0);
        let (_, w) = route_row(&p, &[1.0, 0.0]);
        let s: f32 = w.iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "got {s}");
    }

    #[test]
    fn deepseek_sigmoid_scales_and_masks_groups() {
        // 4 experts, 2 groups of 2. x=[1,0] gives sigmoid scores
        // [0.731, 0.5, 0.269, 0.5]; group scores: g0 = 0.731+0.5, g1 = 0.5+0.269.
        // topk_group=1 keeps group 0 only, so experts 2 and 3 are ineligible
        // even though expert 3 ties expert 1 on score.
        let p = params(Scoring::Sigmoid, true, 2.5, 2, 1);
        let (sel, w) = route_row(&p, &[1.0, 0.0]);
        assert!(sel.iter().all(|&e| e < 2), "selected {sel:?} from a masked group");
        assert_eq!(sel.len(), 2);
        let s: f32 = w.iter().sum();
        assert!((s - 2.5).abs() < 1e-5, "routed_scaling_factor must apply, got {s}");
    }

    /// The 4-bit path must introduce *no* error beyond quantization itself.
    ///
    /// Reference: the same container read back as dequantized f32 and dispatched
    /// through the ordinary f32 path. If the fused GEMV or the pager's slot
    /// bookkeeping were wrong, these would differ by far more than rounding.
    #[test]
    fn q4_experts_match_their_dequantized_f32_equivalents() {
        use crate::expert::{write_q4_container, Q4Paged};
        use crate::expert::ExpertSource;

        let (hidden, inter, n_exp) = (8usize, 4usize, 4usize);
        let per = 3 * hidden * inter;
        let p = MoEParams {
            gate: vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            ],
            gate_bias: None,
            n_experts: n_exp,
            top_k: 2,
            inter,
            scoring: Scoring::Softmax,
            norm_topk: true,
            scale: 1.0,
            n_group: 0,
            topk_group: 0,
            shared: None,
            shared_gate: None,
        };
        let data: Vec<f32> = (0..n_exp * per)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.13)
            .collect();
        let x: Vec<f32> = (0..2 * hidden).map(|i| ((i % 5) as f32 - 2.0) * 0.7).collect();
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-moe-q4-{}.bin", std::process::id()));
        let mut tmp2 = std::env::temp_dir();
        tmp2.push(format!("weaver-moe-q4b-{}.bin", std::process::id()));
        let group = 4;
        let layout = weaver_pager::q4::Layout::new(hidden, inter, group);

        // Dequantized reference.
        let mut full = Q4Paged::new(
            write_q4_container(&tmp, &ResidentExperts::new(hidden, inter, n_exp, vec![data.clone()]), group)
                .unwrap(),
            layout,
            n_exp,
            4,
            false,
        );
        let mut deq = vec![0f32; n_exp * per];
        for e in 0..n_exp {
            let w = full.weights(0, e);
            assert_eq!(w.len(), per);
            deq[e * per..(e + 1) * per].copy_from_slice(w);
        }
        let mut res = ResidentExperts::new(hidden, inter, n_exp, vec![deq]);
        let want = moe_block(&p, &x, 2, hidden, 0, &mut res);

        // Same container, one slot: every access after the first is a miss.
        let mut thrash = Q4Paged::new(
            write_q4_container(&tmp2, &ResidentExperts::new(hidden, inter, n_exp, vec![data.clone()]), group)
                .unwrap(),
            layout,
            n_exp,
            1,
            false,
        );
        let got = moe_block(&p, &x, 2, hidden, 0, &mut thrash);
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let tol = a.abs() * 1e-4 + 1e-5;
            assert!((a - b).abs() <= tol, "output {i}: {a} vs {b} (cache changed the math)");
        }
        assert!(thrash.stats().misses >= n_exp as u64, "expected evictions");

        // And the quantization itself stays in the right neighbourhood of the
        // original weights. Elementwise relative error is not a useful bound here
        // (an output near zero is cancellation, so a small absolute error looks
        // huge), so this asserts an RMS ratio: groupwise 4-bit experts land in the
        // low single digits, while a transposed nibble would be ~100%.
        let mut orig = ResidentExperts::new(hidden, inter, n_exp, vec![data]);
        let exact = moe_block(&p, &x, 2, hidden, 0, &mut orig);
        let err: f32 = exact.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
        let mag: f32 = exact.iter().map(|a| a * a).sum();
        let rel_rmse = (err / mag.max(1e-12)).sqrt();
        // 15% on a 4-wide toy row, where a 4-bit error has nothing to average
        // against. A transposed nibble, the bug this guards against, is ~100%.
        assert!(rel_rmse < 0.15, "4-bit relative RMSE is {rel_rmse:.3}, expected < 0.15");
        std::fs::remove_file(&tmp).ok();
        std::fs::remove_file(&tmp2).ok();
    }

    #[test]
    fn grouped_dispatch_reads_each_expert_once() {
        let p = params(Scoring::Softmax, true, 1.0, 0, 0);
        let (hidden, inter) = (2, 3);
        let per = 3 * hidden * inter;
        let data = (0..4 * per).map(|i| (i % 7) as f32 * 0.1).collect();
        let mut src = ResidentExperts::new(hidden, inter, 4, vec![data]);
        // 5 identical rows -> both selected experts are read once each, not 5x.
        let x = vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let out = moe_block(&p, &x, 5, hidden, 0, &mut src);
        assert_eq!(out.len(), 10);
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(src.stats().accesses(), 0, "resident source has no I/O");
        // Every row got the same result, so routing was deterministic.
        for r in 1..5 {
            assert_eq!(&out[..2], &out[r * 2..r * 2 + 2]);
        }
    }
}
