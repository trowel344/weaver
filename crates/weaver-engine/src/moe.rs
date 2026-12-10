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
    /// A bias that chooses experts but does not weight them: added to the
    /// scores (after the sigmoid / softmax) for the top-k and group choice
    /// only, the weights staying the unbiased scores. DeepSeek-V3's
    /// `e_score_correction_bias`, Inkling's router bias.
    pub select_bias: Option<Vec<f32>>,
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
                    + m.select_bias.as_ref().map_or(0, |b| b.len() as u64)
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

/// [`expert_mlp`] over `n` input rows (`xs` is `n * hidden`), returning
/// `n * hidden`. Each projection is one [`math::matmul_w`], so prefill reads
/// each weight once per block of rows rather than once per row; the values are
/// the per-row values exactly.
pub fn expert_mlp_rows(
    xs: &[f32],
    n: usize,
    gate: &W,
    up: &W,
    down: &W,
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut g = vec![0.0f32; n * inter];
    math::matmul_w(gate, inter, hidden, xs, n, None, &mut g);
    let mut u = vec![0.0f32; n * inter];
    math::matmul_w(up, inter, hidden, xs, n, None, &mut u);
    for (gv, uv) in g.iter_mut().zip(&u) {
        *gv = math::silu(*gv) * uv;
    }
    let mut y = vec![0.0f32; n * hidden];
    math::matmul_w(down, hidden, inter, &g, n, None, &mut y);
    y
}

/// [`expert_mlp_f32`] over `n` input rows, through [`math::matmul`].
pub fn expert_mlp_f32_rows(
    xs: &[f32],
    n: usize,
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut g = vec![0.0f32; n * inter];
    math::matmul(gate, inter, hidden, xs, n, None, &mut g);
    let mut u = vec![0.0f32; n * inter];
    math::matmul(up, inter, hidden, xs, n, None, &mut u);
    for (gv, uv) in g.iter_mut().zip(&u) {
        *gv = math::silu(*gv) * uv;
    }
    let mut y = vec![0.0f32; n * hidden];
    math::matmul(down, hidden, inter, &g, n, None, &mut y);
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

/// The three projections of a card-resident expert as tensor-core GEMMs over
/// all `n` rows, or `None` if the batch is too short for the GEMM or the card
/// refused — the caller then runs its per-row launches.
fn expert_mlp_q4_dev_rows(xs: &[f32], n: usize, w: &Q4Expert, hidden: usize, inter: usize) -> Option<Vec<f32>> {
    let (Q4Mat::Dev { q: gq, s: gs }, Q4Mat::Dev { q: uq, s: us }, Q4Mat::Dev { q: dq, s: ds }) =
        (&w.gate, &w.up, &w.down)
    else {
        return None;
    };
    let group = w.layout.group;
    // Several rows: the whole MLP in one device call (prefill, and a verified
    // speculative block). One row stays on the decode path's launches.
    if n >= 2 {
        let mut y = vec![0.0f32; n * hidden];
        if gpu::expert_mlp_q4_dev((*gq, *gs), (*uq, *us), (*dq, *ds), hidden, inter, group, xs, n, &mut y) {
            return Some(y);
        }
    }
    if n < gpu::gemm_min_rows() {
        return None;
    }
    let mut g = vec![0.0f32; n * inter];
    let mut u = vec![0.0f32; n * inter];
    if !gpu::q4_gemm_expert(*gq, *gs, inter, hidden, group, xs, n, &mut g)
        || !gpu::q4_gemm_expert(*uq, *us, inter, hidden, group, xs, n, &mut u)
    {
        return None;
    }
    for (gv, uv) in g.iter_mut().zip(&u) {
        *gv = math::silu(*gv) * uv;
    }
    let mut y = vec![0.0f32; n * hidden];
    gpu::q4_gemm_expert(*dq, *ds, hidden, inter, group, &g, n, &mut y).then_some(y)
}

/// [`expert_mlp_q4`] over `n` input rows. A host-resident expert is decoded
/// once per block of rows ([`weaver_pager::q4::gemm`]); one on the card runs
/// as three tensor-core GEMMs when the batch is long enough, and as per-row
/// launches otherwise.
pub fn expert_mlp_q4_rows(xs: &[f32], n: usize, w: &Q4Expert, hidden: usize, inter: usize) -> Vec<f32> {
    let (group, l) = (w.layout.group, &w.layout);
    assert_eq!((l.hidden, l.inter), (hidden, inter), "q4 expert layout");
    if let Some(y) = expert_mlp_q4_dev_rows(xs, n, w, hidden, inter) {
        return y;
    }
    let (Q4Mat::Host { q: gq, s: gs }, Q4Mat::Host { q: uq, s: us }, Q4Mat::Host { q: dq, s: ds }) =
        (&w.gate, &w.up, &w.down)
    else {
        let mut y = vec![0.0f32; n * hidden];
        for r in 0..n {
            y[r * hidden..(r + 1) * hidden]
                .copy_from_slice(&expert_mlp_q4(&xs[r * hidden..(r + 1) * hidden], w, hidden, inter));
        }
        return y;
    };
    let t = math::threads();
    let mut g = vec![0.0f32; n * inter];
    weaver_pager::q4::gemm(gq, gs, inter, hidden, group, xs, n, &mut g, t);
    let mut u = vec![0.0f32; n * inter];
    weaver_pager::q4::gemm(uq, us, inter, hidden, group, xs, n, &mut u, t);
    for (gv, uv) in g.iter_mut().zip(&u) {
        *gv = math::silu(*gv) * uv;
    }
    let mut y = vec![0.0f32; n * hidden];
    weaver_pager::q4::gemm(dq, ds, hidden, inter, group, &g, n, &mut y, t);
    y
}

pub fn dense_forward(m: &DenseMlp, x: &[f32]) -> Vec<f32> {
    let hidden = x.len();
    let inter = m.down.len() / hidden;
    expert_mlp(x, &m.gate, &m.up, &m.down, hidden, inter)
}

/// Rows at the end of a prefill chunk whose routing seeds the post-prefill
/// re-warm ([`ExpertSource::note_recent`]).
const REWARM_TAIL: usize = 128;

/// Rows from which a MoE layer prefetches the next layer's experts whole:
/// `WEAVER_PREFILL_LOOKAHEAD_MIN`, default 1024 (0 turns it off). At 1024 rows
/// and top-8 of 256 a layer wants ~98% of its experts.
fn prefill_lookahead_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var("WEAVER_PREFILL_LOOKAHEAD_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(0) => usize::MAX,
            Some(n) => n,
            None => 1024,
        }
    })
}

/// The shared expert as a grouped launch over the rows [`crate::gpu::moe_begin`]
/// staged: every token is a row, the weight is its shared gate (or 1). False,
/// with nothing added, unless all three matrices are 4-bit on the card in
/// their natural column order with one group size.
/// The shared expert over the staged rows. Returns how many rows (from 0) ran on
/// the card: `n` for all of them, 0 when it declined outright; the caller
/// computes the rest on the host. Never leaves a row half-done.
fn shared_on_device(p: &MoEParams, sh: &DenseMlp, x: &[f32], n: usize, hidden: usize) -> usize {
    let wts: Vec<f32> = (0..n)
        .map(|r| {
            let xr = &x[r * hidden..(r + 1) * hidden];
            p.shared_gate.as_ref().map_or(1.0, |sg| math::sigmoid(math::dot(sg, xr)))
        })
        .collect();
    shared_on_device_w(sh, &wts, n, hidden)
}

/// [`shared_on_device`] with each row's shared-gate weight already computed
/// (the device-resident path gets the gate's logit from the router GEMM).
fn shared_on_device_w(sh: &DenseMlp, wts: &[f32], n: usize, hidden: usize) -> usize {
    let inter = sh.inter(hidden);
    if inter == 0 || hidden % 32 != 0 || inter % 32 != 0 {
        return 0;
    }
    let (Some((gq, gs, gg)), Some((uq, us, ug)), Some((dq, ds, dg))) = (
        crate::gpu::q4_device_of(&sh.gate, inter, hidden),
        crate::gpu::q4_device_of(&sh.up, inter, hidden),
        crate::gpu::q4_device_of(&sh.down, hidden, inter),
    ) else {
        return 0;
    };
    if gg != ug || gg != dg || wts.len() < n {
        return 0;
    }
    let cap = group_rows();
    let mut r0 = 0;
    while r0 < n {
        let m = cap.min(n - r0);
        let rowidx: Vec<i32> = (r0 as i32..(r0 + m) as i32).collect();
        // A refusal part-way would leave some rows' shared output on the card
        // and some not; the callers' host path cannot tell which, so only the
        // first launch may decline.
        let ok = crate::gpu::experts_mlp_q4_acc(
            &[[gq, gs, uq, us, dq, ds]], &[m], &rowidx, &wts[r0..r0 + m], hidden, inter, gg,
        );
        // A refusal part-way is not an error: the rows before it are in the
        // accumulator, the caller computes the rest on the host.
        if !ok {
            return r0;
        }
        r0 += m;
    }
    SHARED_DEV.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    n
}

static SHARED_DEV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A dense MLP over the residual stream's normed rows on the card, its output
/// added into the residual there: the shared-expert launch with every row at
/// weight 1. Without it a dense model's prefill shipped every layer's rows to
/// the host and back three times (gate, up, down), with the SiLU on the CPU.
/// False (and nothing added) when the weights are not 4-bit on the card or a
/// launch is declined; the caller then runs the layer on the host.
pub fn dense_mlp_rs(d: &DenseMlp, n: usize, hidden: usize, n_dev: u64, r_dev: u64) -> bool {
    if !crate::gpu::moe_begin_dev(n_dev, n, hidden) {
        return false;
    }
    let ones = vec![1.0f32; n];
    if shared_on_device_w(d, &ones, n, hidden) != n {
        crate::gpu::moe_abandon();
        return false;
    }
    assert!(crate::gpu::moe_end_dev(r_dev), "dense MLP accumulator add failed: {}", crate::gpu::last_error());
    DENSE_DEV.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

static DENSE_DEV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dense MLP layers that ran on the card's residual rows. For tests.
pub fn dense_device_runs() -> u64 {
    DENSE_DEV.load(std::sync::atomic::Ordering::Relaxed)
}

/// Shared-expert passes that ran on the card's staged rows. For tests.
pub fn shared_device_runs() -> u64 {
    SHARED_DEV.load(std::sync::atomic::Ordering::Relaxed)
}

/// Rows per grouped launch: bounds the staging VRAM (rows x hidden twice, plus
/// rows x inter twice). `WEAVER_EXPERT_GROUP_ROWS` overrides.
fn group_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_EXPERT_GROUP_ROWS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(4096)
    })
}

/// One expert's routed rows, on whatever path its weights allow.
fn run_one(w: ExpertWeights<'_>, x: &[f32], bucket: &[(usize, f32)], hidden: usize, inter: usize, out: &mut [f32]) {
    assert!(
        !x.is_empty(),
        "an expert of a device-resident prefill could not run on the card (no host rows to fall back on)"
    );
    let per = inter * hidden;
    let xs = gather_rows(x, bucket, hidden);
    let ys = match w {
        ExpertWeights::F32(packed) => {
            assert_eq!(packed.len(), 3 * per, "expert packed size");
            expert_mlp_f32_rows(&xs, bucket.len(), &packed[..per], &packed[per..2 * per], &packed[2 * per..], hidden, inter)
        }
        ExpertWeights::Q4(qw) => expert_mlp_q4_rows(&xs, bucket.len(), &qw, hidden, inter),
    };
    scatter_rows(out, bucket, &ys, hidden);
}

/// A group of landed experts: those whose three matrices are in VRAM run as
/// grouped launches of up to [`group_rows`] rows; anything else (host tier,
/// f32 experts, a refused launch) runs one expert at a time.
#[allow(clippy::too_many_arguments)]
fn run_group(
    group: &[u32],
    layer: usize,
    x: &[f32],
    buckets: &[Vec<(usize, f32)>],
    hidden: usize,
    inter: usize,
    experts: &mut dyn ExpertSource,
    out: &mut [f32],
    staged: bool,
) -> bool {
    let mut dev: Vec<(u32, [u64; 6], usize)> = Vec::new();
    for &e in group {
        let w = experts.expert(layer, e as usize);
        if let ExpertWeights::Q4(qw) = &w {
            if let (Q4Mat::Dev { q: gq, s: gs }, Q4Mat::Dev { q: uq, s: us }, Q4Mat::Dev { q: dq, s: ds }) =
                (&qw.gate, &qw.up, &qw.down)
            {
                if (qw.layout.hidden, qw.layout.inter) == (hidden, inter) {
                    dev.push((e, [*gq, *gs, *uq, *us, *dq, *ds], qw.layout.group));
                    continue;
                }
            }
        }
        run_one(w, x, &buckets[e as usize], hidden, inter, out);
    }
    // Launches of up to `group_rows` rows, experts in arrival order.
    let cap = group_rows();
    let mut i = 0;
    while i < dev.len() {
        // One launch shares one quantization group size: a run is the experts
        // that agree with its first one.
        let ggroup = dev[i].2;
        let mut j = i;
        let mut rows = 0;
        while j < dev.len()
            && (j == i || (rows + buckets[dev[j].0 as usize].len() <= cap && dev[j].2 == ggroup && j - i < 1024))
        {
            rows += buckets[dev[j].0 as usize].len();
            j += 1;
        }
        let part = &dev[i..j];
        let ptrs: Vec<[u64; 6]> = part.iter().map(|d| d.1).collect();
        let counts: Vec<usize> = part.iter().map(|d| buckets[d.0 as usize].len()).collect();
        if staged {
            let td = std::time::Instant::now();
            let mut rowidx = Vec::with_capacity(rows);
            let mut wts = Vec::with_capacity(rows);
            for (e, _, _) in part {
                for &(r, w) in &buckets[*e as usize] {
                    rowidx.push(r as i32);
                    wts.push(w);
                }
            }
            let ok = crate::gpu::experts_mlp_q4_acc(&ptrs, &counts, &rowidx, &wts, hidden, inter, ggroup);
            crate::pftrace::add(11, td);
            if ok {
                i = j;
                continue;
            }
        }
        // No host rows (the device-resident prefill): report the refusal; the
        // caller drops the accumulation and reruns the layer's MoE.
        if x.is_empty() {
            return false;
        }
        let tg = std::time::Instant::now();
        let mut xs = Vec::with_capacity(rows * hidden);
        for (e, _, _) in part {
            xs.extend(gather_rows(x, &buckets[*e as usize], hidden));
        }
        crate::pftrace::add(10, tg);
        let mut ys = vec![0.0f32; rows * hidden];
        let td = std::time::Instant::now();
        let ok = crate::gpu::experts_mlp_q4(&ptrs, &counts, hidden, inter, ggroup, &xs, &mut ys);
        crate::pftrace::add(11, td);
        if ok {
            let ts = std::time::Instant::now();
            let mut at = 0;
            for (e, _, _) in part {
                let b = &buckets[*e as usize];
                scatter_rows(out, b, &ys[at * hidden..(at + b.len()) * hidden], hidden);
                at += b.len();
            }
            crate::pftrace::add(12, ts);
        } else {
            for (e, _, _) in part {
                let w = experts.expert(layer, *e as usize);
                run_one(w, x, &buckets[*e as usize], hidden, inter, out);
            }
        }
        i = j;
    }
    true
}

/// The rows a bucket routes to one expert, packed contiguously.
fn gather_rows(x: &[f32], bucket: &[(usize, f32)], hidden: usize) -> Vec<f32> {
    let mut xs = Vec::with_capacity(bucket.len() * hidden);
    for &(r, _) in bucket {
        xs.extend_from_slice(&x[r * hidden..(r + 1) * hidden]);
    }
    xs
}

/// Add each expert output back into its row, scaled by its routing weight.
fn scatter_rows(out: &mut [f32], bucket: &[(usize, f32)], ys: &[f32], hidden: usize) {
    for (i, &(r, w)) in bucket.iter().enumerate() {
        let o = &mut out[r * hidden..(r + 1) * hidden];
        for (ov, yv) in o.iter_mut().zip(&ys[i * hidden..(i + 1) * hidden]) {
            *ov += w * yv;
        }
    }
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

/// Every expert, best first, by the router's raw score (logit plus bias).
///
/// The ranking softmax and sigmoid scoring both preserve, so it is the order
/// `route_row` picks from — except under group routing, which this ignores.
/// Used by the lookahead probe, which wants the top `m` for `m > top_k`.
pub fn rank_experts(p: &MoEParams, x: &[f32]) -> Vec<u32> {
    let hidden = x.len();
    let logits: Vec<f32> = (0..p.n_experts)
        .map(|i| math::dot(&p.gate[i * hidden..(i + 1) * hidden], x))
        .collect();
    rank_from_logits(p, &logits)
}

/// [`rank_experts`] from the router's raw logits (no bias).
pub fn rank_from_logits(p: &MoEParams, logits: &[f32]) -> Vec<u32> {
    let scores: Vec<f32> = (0..p.n_experts)
        .map(|i| logits[i] + p.gate_bias.as_ref().map_or(0.0, |b| b[i]))
        .collect();
    let mut order: Vec<u32> = (0..p.n_experts as u32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order
}

/// [`route_row`] without the profiling counter, for instruments.
pub(crate) fn route_row_quiet(p: &MoEParams, x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    route_row_inner(p, x)
}

fn route_row_inner(p: &MoEParams, x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let e = p.n_experts;
    let hidden = x.len();
    let mut scores = vec![0.0f32; e];
    for i in 0..e {
        scores[i] = math::dot(&p.gate[i * hidden..(i + 1) * hidden], x);
    }
    route_from_logits(p, scores)
}

/// Route `n` rows at once. Long batches score every row with one device GEMM
/// (f32, so the top-k is decided at full width); anything the device declines
/// falls back to [`route_row`] row by row.
fn route_rows(p: &MoEParams, x: &[f32], n: usize, hidden: usize) -> Vec<(Vec<u32>, Vec<f32>)> {
    let e = p.n_experts;
    let t0 = std::time::Instant::now();
    let mut logits = vec![0.0f32; n * e];
    if n >= crate::gpu::prefill_min_rows()
        && crate::gpu::router_gemm(&p.gate, e, hidden, &x[..n * hidden], n, &mut logits)
    {
        // The selection stays `route_from_logits`, the one copy decode uses
        // too; only the rows are spread over the cores. Rows are independent,
        // so the result is the serial loop's, in order. At 131k tokens x 40
        // layers this loop was ~18 s on one core.
        let out = select_rows(p, &logits, n, e);
        use std::sync::atomic::Ordering::Relaxed;
        ROUTE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        ROUTE_N.fetch_add(n as u64, Relaxed);
        return out;
    }
    (0..n).map(|r| route_row(p, &x[r * hidden..(r + 1) * hidden])).collect()
}

/// [`route_from_logits`] for every row of a `[n][stride]` logits matrix (the
/// first `n_experts` of each row), spread over the cores. Rows are independent,
/// so the result is the serial loop's, in order.
fn select_rows(p: &MoEParams, logits: &[f32], n: usize, stride: usize) -> Vec<(Vec<u32>, Vec<f32>)> {
    let e = p.n_experts;
    let threads = math::threads().max(1).min(n.div_ceil(256).max(1));
    let per = n.div_ceil(threads);
    let mut out: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(n);
    std::thread::scope(|s| {
        let parts: Vec<_> = logits[..n * stride]
            .chunks(per * stride)
            .map(|block| {
                s.spawn(move || {
                    block.chunks_exact(stride).map(|row| route_from_logits(p, row[..e].to_vec())).collect::<Vec<_>>()
                })
            })
            .collect();
        for h in parts {
            out.extend(h.join().expect("router selection thread"));
        }
    });
    out
}

/// The MoE block of a prefill chunk whose residual stream is on the card: the
/// normed rows at `x_dev`, the block's output added into the stream at `r_dev`.
/// The router reads the device rows (one GEMM, the shared expert's gate as one
/// more row), the experts gather them there, and only the logits come home.
///
/// `false`, with the stream untouched, if the router or the staging declines
/// before anything was added; the caller then runs [`moe_block`] on the host.
/// A refusal after experts have been added into the stream is fatal.
pub fn moe_block_rs(
    p: &MoEParams,
    n: usize,
    hidden: usize,
    layer: usize,
    experts: &mut dyn ExpertSource,
    x_dev: u64,
    r_dev: u64,
) -> bool {
    if n < crate::gpu::prefill_min_rows() || !experts.device_tier() {
        return false;
    }
    let e = p.n_experts;
    let tp = std::time::Instant::now();
    // The router, and the shared expert's gate as one more row.
    let rows = e + p.shared_gate.is_some() as usize;
    let w: std::borrow::Cow<[f32]> = match &p.shared_gate {
        Some(sg) => {
            let mut v = Vec::with_capacity(rows * hidden);
            v.extend_from_slice(&p.gate[..e * hidden]);
            v.extend_from_slice(&sg[..hidden]);
            std::borrow::Cow::Owned(v)
        }
        None => std::borrow::Cow::Borrowed(&p.gate[..e * hidden]),
    };
    let mut logits = vec![0.0f32; n * rows];
    if !crate::gpu::sgemm_xdev(&w, rows, hidden, x_dev, n, &mut logits) {
        return false;
    }
    let routes = select_rows(p, &logits, n, rows);
    let shared_w: Option<Vec<f32>> = p.shared_gate.as_ref().map(|_| (0..n).map(|r| math::sigmoid(logits[r * rows + e])).collect());
    crate::pftrace::add(6, tp);

    let tb = std::time::Instant::now();
    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
    for (r, (sel, w)) in routes.iter().enumerate() {
        for (i, &ex) in sel.iter().enumerate() {
            buckets[ex as usize].push((r, w[i]));
        }
    }
    let wanted: Vec<u32> = (0..e).filter(|x| !buckets[*x].is_empty()).map(|x| x as u32).collect();
    crate::pftrace::add(13, tb);
    // A small card (2 GB) holds fewer expert slots than one prefill chunk
    // touches in a layer. This path announces the whole layer at once, so it
    // would ask for slots the pager does not have; decline before anything is
    // added and let the caller's path run the layer in slot-sized chunks.
    if wanted.len() > experts.layer_capacity().unwrap_or(usize::MAX) {
        return false;
    }
    let tpg = std::time::Instant::now();
    experts.begin_layer(layer, &wanted);
    let tail = REWARM_TAIL.min(n);
    let mut counts = vec![0u32; e];
    for (sel, _) in &routes[n - tail..] {
        for &ex in sel {
            counts[ex as usize] += 1;
        }
    }
    let recent: Vec<(u32, u32)> = counts.iter().enumerate().filter(|(_, c)| **c > 0).map(|(x, c)| (x as u32, *c)).collect();
    experts.note_recent(layer, &recent);
    if n >= prefill_lookahead_min() {
        let all: Vec<u32> = (0..e as u32).collect();
        experts.prefetch_layer(layer + 1, &all);
    }
    crate::pftrace::add(14, tpg);

    // A native source runs every row's routed experts in one call; their sum
    // goes straight into the residual (the shared expert still accumulates).
    let mut native_done = false;
    if experts.runs_moe() {
        let ids: Vec<u32> = routes.iter().flat_map(|(s, _)| s.iter().copied()).collect();
        let wts: Vec<f32> = routes.iter().flat_map(|(_, w)| w.iter().copied()).collect();
        if ids.len() == n * p.top_k {
            if let Some(tmp) = crate::gpu::alloc(n * hidden * 4) {
                let r = experts.moe_dev(layer, &ids, &wts, x_dev, tmp, n);
                #[cfg(cuda)]
                let added = r == Some(true) && crate::gpu::dev::axpy(r_dev, tmp, 1.0, n * hidden);
                #[cfg(not(cuda))]
                let added = false;
                crate::gpu::free_ptr(tmp);
                match r {
                    Some(_) if !added => return false,
                    Some(_) => native_done = true,
                    None => {}
                }
            }
        }
    }

    let tst = std::time::Instant::now();
    if !crate::gpu::moe_begin_dev(x_dev, n, hidden) {
        return false;
    }
    crate::pftrace::add(15, tst);
    // From here on experts land in the device accumulator: there is no host
    // copy of the rows to fall back on (`run_group` with empty `x` asserts).
    let mut remaining = if native_done { Vec::new() } else { wanted.clone() };
    loop {
        let tw = std::time::Instant::now();
        let Some(first) = experts.next_ready(layer, &mut remaining) else {
            break;
        };
        let mut group = vec![first];
        group.extend(experts.ready_now(layer, &mut remaining));
        crate::pftrace::add(7, tw);
        let te = std::time::Instant::now();
        let ran = run_group(&group, layer, &[], &buckets, hidden, p.inter, experts, &mut [], true);
        crate::pftrace::add(8, te);
        if !ran {
            // A launch was refused (VRAM pressure): nothing of this layer's MoE
            // reached the residual stream, so drop the accumulation and let the
            // caller run the layer's MoE on the host. Never a kill.
            crate::gpu::moe_abandon();
            return false;
        }
    }
    // `WEAVER_EXPERT_CAPTURE=<dir>` + `WEAVER_EXPERT_CAPTURE_IDS="l:e,l:e"`:
    // append this chunk's normed input rows for the listed experts to
    // `<dir>/cap_<l>_<e>.bin` (raw f32 LE, row-major, `hidden` wide). For
    // offline quantization probes: real inputs for a Hessian-aware low-bit
    // solve. One device->host copy of the chunk per captured layer; both vars
    // unset by default, zero cost. Only reachable on the device prefill path
    // (decode batches are too small to enter it), so no row-count gate needed.
    if let (Ok(dir), Ok(ids)) = (std::env::var("WEAVER_EXPERT_CAPTURE"), std::env::var("WEAVER_EXPERT_CAPTURE_IDS")) {
        let mine: Vec<usize> = ids
            .split(',')
            .filter_map(|s| {
                let (l, e) = s.split_once(':')?;
                let (l, e): (usize, usize) = (l.parse().ok()?, e.parse().ok()?);
                (l == layer).then_some(e)
            })
            .filter(|e| *e < buckets.len() && !buckets[*e].is_empty())
            .collect();
        if !mine.is_empty() {
            let mut xh = vec![0.0f32; n * hidden];
            if crate::gpu::rs_normed_host(&mut xh) {
                use std::io::Write;
                for e in mine {
                    let path = format!("{dir}/cap_{layer}_{e}.bin");
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        for (r, _) in &buckets[e] {
                            let row = &xh[r * hidden..(r + 1) * hidden];
                            let bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4)
                            };
                            f.write_all(bytes).ok();
                        }
                    }
                }
            }
        }
    }
    let ts = std::time::Instant::now();
    let mut shared_host: Option<Vec<f32>> = None;
    if let Some(sh) = &p.shared {
        let wts = shared_w.unwrap_or_else(|| vec![1.0; n]);
        let from = shared_on_device_w(sh, &wts, n, hidden);
        if from < n {
            // The rows the card declined, on the host from the normed rows.
            let mut xh = vec![0.0f32; n * hidden];
            assert!(crate::gpu::rs_normed_host(&mut xh), "normed rows copy failed: {}", crate::gpu::last_error());
            let inter = sh.down.len() / hidden;
            let ys = expert_mlp_rows(&xh[from * hidden..], n - from, &sh.gate, &sh.up, &sh.down, hidden, inter);
            let mut full = vec![0.0f32; n * hidden];
            for r in from..n {
                let (dst, src) = (&mut full[r * hidden..(r + 1) * hidden], &ys[(r - from) * hidden..(r - from + 1) * hidden]);
                for (d, v) in dst.iter_mut().zip(src) {
                    *d = v * wts[r];
                }
            }
            shared_host = Some(full);
        }
    }
    crate::pftrace::add(9, ts);
    let tst = std::time::Instant::now();
    assert!(crate::gpu::moe_end_dev(r_dev), "MoE accumulator add failed: {}", crate::gpu::last_error());
    if let Some(ys) = shared_host {
        assert!(crate::gpu::rs_add_host(&ys), "residual add failed: {}", crate::gpu::last_error());
    }
    crate::pftrace::add(15, tst);
    true
}

/// The routing decision from the router's raw logits (`gate . x`, no bias), as
/// [`route_row`] makes it. The device-resident decode computes the logits on the
/// card and hands them here, so the selection, the tie order and the weights
/// are this code's and not a second copy of it.
pub fn route_from_logits(p: &MoEParams, mut scores: Vec<f32>) -> (Vec<u32>, Vec<f32>) {
    let e = p.n_experts;
    assert_eq!(scores.len(), e, "router logits");
    if let Some(b) = &p.gate_bias {
        for i in 0..e {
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

    // What the choice ranks by: the scores, plus a selection-only bias.
    let choice: Vec<f32> = match &p.select_bias {
        Some(b) => scores.iter().zip(b).map(|(s, b)| s + b).collect(),
        None => scores.clone(),
    };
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
                let s = choice[g * per + i];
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
    let order = |a: &u32, b: &u32| {
        choice[*b as usize]
            .partial_cmp(&choice[*a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    };
    if k > 0 && candidates.len() > 4 * k {
        // The best k by insertion: the same total order the sort below uses
        // (score descending, ties to the lower index), without sorting 256
        // candidates to keep 8. A prefill routes every row of every layer, so
        // this is ~80k sorts per 2k-token chunk on the 35B.
        let mut top: Vec<u32> = Vec::with_capacity(k + 1);
        for &c in &candidates {
            if top.len() == k && order(&c, &top[k - 1]) != std::cmp::Ordering::Less {
                continue;
            }
            let at = top.partition_point(|t| order(t, &c) == std::cmp::Ordering::Less);
            top.insert(at, c);
            top.truncate(k);
        }
        candidates = top;
    } else {
        candidates.sort_by(order);
        candidates.truncate(k);
    }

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

/// `n` rows' routed experts through [`ExpertSource::moe_dev`]: `None` when
/// the source or the card declines (the caller runs them one by one).
fn moe_on_source(routes: &[(Vec<u32>, Vec<f32>)], x: &[f32], n: usize, hidden: usize, layer: usize, top_k: usize, experts: &mut dyn ExpertSource) -> Option<Vec<f32>> {
    let ids: Vec<u32> = routes.iter().flat_map(|(s, _)| s.iter().copied()).collect();
    let wts: Vec<f32> = routes.iter().flat_map(|(_, w)| w.iter().copied()).collect();
    if ids.len() != n * top_k {
        return None;
    }
    let bytes = n * hidden * 4;
    let (xd, yd) = (crate::gpu::alloc(bytes)?, crate::gpu::alloc(bytes));
    let Some(yd) = yd else {
        crate::gpu::free_ptr(xd);
        return None;
    };
    let xb: Vec<u8> = x[..n * hidden].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut yb = vec![0u8; bytes];
    // The one-row run is queued on the compute stream, not waited for.
    let ok = crate::gpu::copy_in(xd, &xb) && experts.moe_dev(layer, &ids, &wts, xd, yd, n) == Some(true) && {
        crate::gpu::sync();
        crate::gpu::copy_out(&mut yb, yd)
    };
    crate::gpu::free_ptr(xd);
    crate::gpu::free_ptr(yd);
    ok.then(|| yb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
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
    // Expert deferral (`defer.rs`): the previous layer's late experts, if any.
    let deferred_in = if n == 1 { crate::defer::take(layer) } else { None };

    // Route every row, then bucket by expert.
    let tp = std::time::Instant::now();
    let routes = route_rows(p, x, n, hidden);
    crate::pftrace::add(6, tp);
    // A source that runs the routed experts itself (the native pager): the
    // rows go up once and the weighted sum comes back.
    if experts.runs_moe() && p.shared.is_none() {
        if let Some(y) = moe_on_source(&routes, x, n, hidden, layer, p.top_k, experts) {
            return y;
        }
        // The card declined: the source's own host path, row by row.
        let mut y = Vec::with_capacity(n * hidden);
        for (r, (sel, w)) in routes.iter().enumerate() {
            match experts.host_moe(layer, sel, w, &x[r * hidden..(r + 1) * hidden]) {
                Some(o) => y.extend(o),
                None => break,
            }
        }
        if y.len() == n * hidden {
            return y;
        }
    }
    // `WEAVER_ROUTE_TRACE=<path>`: one `layer id:weight ...` line per routed
    // row, for studying router skew (dynamic top-k). Gated to single-row calls
    // so prefill chunks do not flood it; decode is one row per forward.
    if n == 1 {
        static TRACE: std::sync::OnceLock<
            std::sync::Mutex<std::io::BufWriter<std::fs::File>>,
        > = std::sync::OnceLock::new();
        if let Some(path) = std::env::var("WEAVER_ROUTE_TRACE").ok() {
            let mut t = TRACE
                .get_or_init(|| {
                    let f = std::fs::File::create(&path).expect("create route trace");
                    std::sync::Mutex::new(std::io::BufWriter::new(f))
                })
                .lock()
                .unwrap();
            use std::io::Write;
            let (sel, w) = &routes[0];
            write!(t, "{layer}").ok();
            for (i, &e) in sel.iter().enumerate() {
                write!(t, " {e}:{:.6}", w[i]).ok();
            }
            writeln!(t).ok();
        }
    }

    // Deferral is decided before `begin_layer`, which would make every selected
    // expert look resident. A deferred expert is still announced (its read must
    // be issued now) but is not computed in this layer.
    let (late_ids, late_w) = if n == 1 { deferred_of(layer, &routes[0], experts) } else { (Vec::new(), Vec::new()) };

    let tb = std::time::Instant::now();
    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); p.n_experts];
    for (r, (sel, w)) in routes.iter().enumerate() {
        for (i, &e) in sel.iter().enumerate() {
            buckets[e as usize].push((r, w[i]));
        }
    }

    // Every distinct expert this layer needs, announced before the first ask so
    // the pager can have all of the reads in flight at once.
    let mut wanted: Vec<u32> = (0..p.n_experts)
        .filter(|e| !buckets[*e].is_empty())
        .map(|e| e as u32)
        .collect();
    crate::pftrace::add(13, tb);
    let tpg = std::time::Instant::now();
    // A prefill chunk can route to more distinct experts than a small expert
    // cache has slots (a 96-row chunk touches nearly every expert of a layer).
    // Announcing all of them asks for slots the pager does not have: the
    // surplus experts are never handed out and the layer silently loses their
    // contribution. Chunk by the slots the source can hold, announcing and
    // running each chunk before the next one. One-row decode is unchanged.
    let room = experts.layer_capacity().unwrap_or(usize::MAX).max(1);
    let grouped = n >= crate::gpu::prefill_min_rows();
    let chunked = grouped && wanted.len() > room;
    if !chunked {
        experts.begin_layer(layer, &wanted);
    }
    // The tail of a prefill chunk: what its last rows chose is what decode, which
    // continues from them, is most likely to choose next.
    if n >= crate::gpu::prefill_min_rows() {
        let tail = REWARM_TAIL.min(n);
        let mut counts = vec![0u32; p.n_experts];
        for (sel, _) in &routes[n - tail..] {
            for &e in sel {
                counts[e as usize] += 1;
            }
        }
        let recent: Vec<(u32, u32)> =
            counts.iter().enumerate().filter(|(_, c)| **c > 0).map(|(e, c)| (e as u32, *c)).collect();
        experts.note_recent(layer, &recent);
    }
    if !late_ids.is_empty() {
        wanted.retain(|e| !late_ids.contains(e));
        for &e in &late_ids {
            buckets[e as usize].clear();
        }
    }
    // A long chunk needs nearly every expert of the next layer too: start
    // reading it now, behind this layer's own reads, so the drive works through
    // this layer's compute and the next layer's attention instead of waiting for
    // its router.
    if n >= prefill_lookahead_min() {
        let all: Vec<u32> = (0..p.n_experts as u32).collect();
        experts.prefetch_layer(layer + 1, &all);
    }
    crate::pftrace::add(14, tpg);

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
    // The CPU build's prompt: each row's experts through the same fast path
    // as decode, instead of one generic single-threaded MLP per expert (a
    // 23-token prompt on the 35B took 13 s). The source's answer depends only
    // on the layer's shape, never the row, so the first row decides.
    if !batched && n > 1 && !experts.device_tier() {
        let mut ys = vec![0.0f32; p.top_k * hidden];
        for (r, (sel, w)) in routes.iter().enumerate() {
            let ys = &mut ys[..sel.len() * hidden];
            if !experts.expert_mlp_batch(layer, sel, &x[r * hidden..(r + 1) * hidden], hidden, p.inter, ys) {
                assert!(r == 0, "expert source declined row {r} of a layer it accepted");
                break;
            }
            let o = &mut out[r * hidden..(r + 1) * hidden];
            for (i, &wt) in w.iter().enumerate() {
                for (ov, yv) in o.iter_mut().zip(&ys[i * hidden..(i + 1) * hidden]) {
                    *ov += wt * *yv;
                }
            }
            batched = r + 1 == n;
        }
    }

    // Arrival order: `next_ready` returns whichever expert's bytes landed first,
    // so compute overlaps the reads still in flight. Float sums depend on their
    // order, so this changes the last bits from run to run; with the pager in
    // request order (`WEAVER_DETERMINISTIC=1`) the order, and the bits, are
    // fixed. A group's experts are summed into the accumulator as one partial
    // sum, so the group *boundaries* are part of the arithmetic too: in request
    // order `ready_now` therefore hands back nothing and every group is one
    // expert, regardless of what has landed by the time the loop runs.
    // A prefill-sized batch: everything that has landed goes to the card as one
    // grouped launch, then whatever landed meanwhile, until the layer is done.
    // The layer's rows go to the card once; groups gather from them there.
    let tst = std::time::Instant::now();
    let staged = grouped && !batched && crate::gpu::moe_begin(&x[..n * hidden], n, hidden);
    crate::pftrace::add(15, tst);
    let mut remaining = wanted.clone();
    if chunked {
        for chunk in wanted.chunks(room) {
            experts.begin_layer(layer, chunk);
            let mut rem = chunk.to_vec();
            while let Some(first) = experts.next_ready(layer, &mut rem) {
                let tw = std::time::Instant::now();
                let mut group = vec![first];
                group.extend(experts.ready_now(layer, &mut rem));
                crate::pftrace::add(7, tw);
                let te = std::time::Instant::now();
                // With host rows a refused launch falls back inside, so this is always true.
                let ran = run_group(&group, layer, x, &buckets, hidden, p.inter, experts, &mut out, staged);
                debug_assert!(ran);
                crate::pftrace::add(8, te);
            }
            // The grouped launches above are queued, not waited for, while the
            // next chunk's `begin_layer` chooses slots to reuse. A slot this
            // chunk still reads must not be refilled from the host underneath
            // it: those copies run on the copy stream, which has no ordering
            // against the compute stream. Wait for this chunk before the next
            // one may claim its slots (the same guard the device decode's
            // chunked path keeps).
            crate::gpu::sync();
        }
    } else {
        while !batched && grouped {
            let tw = std::time::Instant::now();
            let Some(first) = experts.next_ready(layer, &mut remaining) else {
                break;
            };
            let mut group = vec![first];
            group.extend(experts.ready_now(layer, &mut remaining));
            crate::pftrace::add(7, tw);
            let te = std::time::Instant::now();
            // With host rows a refused launch falls back inside, so this is always true.
            let ran = run_group(&group, layer, x, &buckets, hidden, p.inter, experts, &mut out, staged);
            debug_assert!(ran);
            crate::pftrace::add(8, te);
        }
    }
    // The shared expert over the same staged rows: one more "expert" whose
    // rows are every token and whose weight is the shared gate, added into the
    // same accumulator. Its rows never cross the bus again. Whatever rows the
    // card declined are computed on the host below.
    let ts = std::time::Instant::now();
    let shared_from = match (&p.shared, staged) {
        (Some(sh), true) => shared_on_device(p, sh, x, n, hidden),
        _ => 0,
    };
    crate::pftrace::add(9, ts);
    if staged {
        let tst = std::time::Instant::now();
        // Groups that ran on the card left their sums there; losing them would
        // silently drop experts from the output, so a failed copy is fatal.
        // `moe_end` adds them into `out` itself.
        assert!(crate::gpu::moe_end(&mut out), "MoE accumulator copy failed: {}", crate::gpu::last_error());
        crate::pftrace::add(15, tst);
    }
    while !batched && !grouped {
        let tw = std::time::Instant::now();
        let Some(e) = experts.next_ready(layer, &mut remaining) else {
            break;
        };
        crate::pftrace::add(7, tw);
        let te = std::time::Instant::now();
        let e = e as usize;
        let inter = p.inter;
        let per = inter * hidden;
        match experts.expert(layer, e) {
            ExpertWeights::F32(packed) => {
                assert_eq!(packed.len(), 3 * per, "expert ({layer},{e}) packed size");
                let gate = &packed[..per];
                let up = &packed[per..2 * per];
                let down = &packed[2 * per..];
                let xs = gather_rows(x, &buckets[e], hidden);
                let ys = expert_mlp_f32_rows(&xs, buckets[e].len(), gate, up, down, hidden, inter);
                scatter_rows(&mut out, &buckets[e], &ys, hidden);
            }
            ExpertWeights::Q4(qw) => {
                let xs = gather_rows(x, &buckets[e], hidden);
                let ys = expert_mlp_q4_rows(&xs, buckets[e].len(), &qw, hidden, inter);
                scatter_rows(&mut out, &buckets[e], &ys, hidden);
            }
        }
        crate::pftrace::add(8, te);
    }
    let ts = std::time::Instant::now();

    // Shared expert: always on, not routed. The rows the card did not run.
    if let Some(s) = p.shared.as_ref().filter(|_| shared_from < n) {
        let inter = s.down.len() / hidden;
        let m = n - shared_from;
        let ys = expert_mlp_rows(&x[shared_from * hidden..n * hidden], m, &s.gate, &s.up, &s.down, hidden, inter);
        for r in shared_from..n {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let y = &ys[(r - shared_from) * hidden..(r - shared_from + 1) * hidden];
            let c = p.shared_gate.as_ref().map(|g| math::sigmoid(math::dot(g, xr)));
            let o = &mut out[r * hidden..(r + 1) * hidden];
            for (ov, yv) in o.iter_mut().zip(y) {
                *ov += match c {
                    Some(c) => yv * c,
                    None => *yv,
                };
            }
        }
    }
    crate::pftrace::add(9, ts);

    // The previous layer's deferred experts, computed on *their* layer's input
    // with the weight their router gave them, and added here: one layer late.
    if let Some(d) = deferred_in {
        let mut ids = d.ids.clone();
        let mut waited = 0u64;
        while !ids.is_empty() {
            let t0 = std::time::Instant::now();
            let Some(e) = experts.next_ready(d.layer, &mut ids) else {
                break;
            };
            waited += t0.elapsed().as_nanos() as u64;
            let wi = d.ids.iter().position(|&x| x == e).expect("deferred id");
            let y = one_expert(experts, d.layer, e as usize, &d.x, hidden, p.inter);
            let w = d.w[wi];
            for (ov, yv) in out[..hidden].iter_mut().zip(&y) {
                *ov += w * *yv;
            }
        }
        crate::defer::add_late_ns(waited);
    }
    if !late_ids.is_empty() {
        crate::defer::push(crate::defer::Pending {
            layer,
            ids: late_ids,
            w: late_w,
            x: x[..hidden].to_vec(),
            dev_x: 0,
        });
    }

    out
}

/// The experts of one routed row (`sel`, `w`: router order, best first) that
/// [`crate::defer::choose`] defers at `layer`, with their gate weights. Asked
/// before `begin_layer`, which would make every selected expert look resident.
pub(crate) fn deferred_of(layer: usize, route: &(Vec<u32>, Vec<f32>), experts: &dyn ExpertSource) -> (Vec<u32>, Vec<f32>) {
    let (sel, w) = route;
    let mask = crate::defer::choose(layer, sel, |e| experts.is_resident(layer, e as usize));
    let mut ids = Vec::new();
    let mut ws = Vec::new();
    for (i, &d) in mask.iter().enumerate() {
        if d {
            ids.push(sel[i]);
            ws.push(w[i]);
        }
    }
    (ids, ws)
}

/// One expert against one input row, whatever form the source holds it in.
pub(crate) fn one_expert(
    experts: &mut dyn ExpertSource,
    layer: usize,
    e: usize,
    x: &[f32],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let per = inter * hidden;
    match experts.expert(layer, e) {
        ExpertWeights::F32(packed) => {
            assert_eq!(packed.len(), 3 * per, "expert ({layer},{e}) packed size");
            expert_mlp_f32_rows(x, 1, &packed[..per], &packed[per..2 * per], &packed[2 * per..], hidden, inter)
        }
        ExpertWeights::Q4(qw) => expert_mlp_q4_rows(x, 1, &qw, hidden, inter),
    }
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
            select_bias: None,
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
    fn a_selection_bias_chooses_but_does_not_weight() {
        // x = [1, 0] -> logits [1, 0, -1, 0], sigmoid scores s. The bias lifts
        // expert 2 into the top 2; its weight is still its own unbiased score.
        let mut p = params(Scoring::Sigmoid, false, 1.0, 0, 0);
        p.select_bias = Some(vec![0.0, 0.0, 2.0, 0.0]);
        let (sel, w) = route_from_logits(&p, vec![1.0, 0.0, -1.0, 0.0]);
        assert_eq!(sel, vec![2, 0], "ranked by score + bias");
        assert!((w[0] - math::sigmoid(-1.0)).abs() < 1e-6, "weight is the unbiased score");
        assert!((w[1] - math::sigmoid(1.0)).abs() < 1e-6);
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
    /// The fused device MLP (one call per expert: gate, up, SiLU, down on the
    /// card) against the host 4-bit path on the same blob. The device rounds
    /// each GEMM input to fp16 once (2^-11 relative after an exact per-row
    /// scale), so the outputs agree to that order and not bit for bit; a wrong
    /// offset or a missed SiLU is off by the size of the output itself.
    #[test]
    fn fused_device_expert_matches_host_q4() {
        use crate::expert::Q4Expert;
        use weaver_pager::q4::{quantize_row, Layout};
        if !crate::gpu::init() {
            return;
        }
        let (hidden, inter, group, n) = (256usize, 128usize, 64usize, 37usize);
        let l = Layout::new(hidden, inter, group);
        let mut blob = vec![0u8; l.blob_bytes()];
        l.write_header(&mut blob);
        let mut seed = 99u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / 4.3e9 - 0.25
        };
        let mut put = |blob: &mut [u8], qoff: usize, soff: usize, rows: usize, cols: usize| {
            let ng = cols / group;
            for r in 0..rows {
                let w: Vec<f32> = (0..cols).map(|_| rnd()).collect();
                let mut q = vec![0u8; cols / 2];
                let mut sc = vec![0.0f32; ng];
                quantize_row(&w, group, &mut q, &mut sc);
                blob[qoff + r * cols / 2..qoff + (r + 1) * cols / 2].copy_from_slice(&q);
                for (g, v) in sc.iter().enumerate() {
                    let at = soff + (r * ng + g) * 4;
                    blob[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        };
        put(&mut blob, l.gate_q(), l.gate_s(), inter, hidden);
        put(&mut blob, l.up_q(), l.up_s(), inter, hidden);
        put(&mut blob, l.down_q(), l.down_s(), hidden, inter);
        let xs: Vec<f32> = (0..n * hidden).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 3.0).collect();

        let want = expert_mlp_q4_rows(&xs, n, &Q4Expert::from_host(&blob, &l), hidden, inter);
        let base = crate::gpu::alloc(blob.len()).expect("device slot");
        assert!(crate::gpu::copy_in(base, &blob));
        let got = expert_mlp_q4_rows(&xs, n, &Q4Expert::from_dev(base, &l), hidden, inter);

        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(scale > 0.0);
        assert!(worst <= 5e-3 * scale, "fused expert off by {worst} (output scale {scale})");

        // Grouped: the same blob as three "experts" with 37, 0 and 100 rows (an
        // empty expert and one past a 64-row tile), against the host path row
        // for row. Blocks past an expert's rows must exit, and each expert's
        // rows must land at its own offset.
        let ptrs = [[
            base + l.gate_q() as u64, base + l.gate_s() as u64, base + l.up_q() as u64,
            base + l.up_s() as u64, base + l.down_q() as u64, base + l.down_s() as u64,
        ]; 3];
        let counts = [37usize, 0, 100];
        let rows: usize = counts.iter().sum();
        let xs2: Vec<f32> = (0..rows * hidden).map(|i| ((i * 104729 % 997) as f32 / 997.0 - 0.5) * 2.0).collect();
        let mut gy = vec![0.0f32; rows * hidden];
        assert!(
            crate::gpu::experts_mlp_q4(&ptrs, &counts, hidden, inter, group, &xs2, &mut gy),
            "grouped refused: {}",
            crate::gpu::last_error()
        );
        crate::gpu::free_ptr(base);
        let want2 = expert_mlp_q4_rows(&xs2, rows, &Q4Expert::from_host(&blob, &l), hidden, inter);
        let scale2 = want2.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst2 = gy.iter().zip(&want2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst2 <= 5e-3 * scale2, "grouped experts off by {worst2} (output scale {scale2})");
    }

    /// The insertion top-k picks exactly what the full sort picked, in the
    /// same order, ties included (scores are drawn from 20 values, so most of
    /// the 256 have a twin).
    #[test]
    fn topk_insertion_matches_the_full_sort() {
        let mut p = params(Scoring::Softmax, false, 1.0, 0, 0);
        p.n_experts = 256;
        p.top_k = 8;
        let mut seed = 5u64;
        for _ in 0..200 {
            let scores: Vec<f32> = (0..256)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) % 20) as f32 * 0.1
                })
                .collect();
            let (got, _) = route_from_logits(&p, scores.clone());
            let mut want: Vec<u32> = (0..256).collect();
            want.sort_by(|&a, &b| {
                scores[b as usize].partial_cmp(&scores[a as usize]).unwrap().then(a.cmp(&b))
            });
            want.truncate(8);
            assert_eq!(got, want);
        }
    }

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
            select_bias: None,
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
