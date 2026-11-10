//! Expert dispatch: the reference implementation the CUDA kernels must match.
//!
//! Two paths compute the same thing:
//!
//! * `forward_naive` — for each token, for each selected expert, run the MLP and
//!   accumulate. This is what the math says.
//! * `forward_grouped` — sort (token, expert) pairs by expert, run one pass per
//!   non-empty expert over a contiguous slice, scatter-add back. This is what
//!   the grouped GEMM does on the GPU, and it is the reason the permutation
//!   exists.
//!
//! They must agree. That equivalence is the engine's correctness oracle long
//! before a real checkpoint is available.

use crate::router::Route;

/// One expert's MLP. `gate`/`up` are `[inter x hidden]`, `down` is
/// `[hidden x inter]`, all row-major.
#[derive(Clone, Debug)]
pub struct ExpertParams {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

impl ExpertParams {
    pub fn zeros(hidden: usize, inter: usize) -> Self {
        Self {
            gate: vec![0.0; inter * hidden],
            up: vec![0.0; inter * hidden],
            down: vec![0.0; hidden * inter],
        }
    }
}

/// Token order sorted by expert: the input to the grouped GEMM.
#[derive(Clone, Debug, PartialEq)]
pub struct Permutation {
    /// Token index for each slot, grouped by expert.
    pub order: Vec<usize>,
    /// Route weight for each slot, parallel to `order`.
    pub weights: Vec<f32>,
    /// Number of slots per expert.
    pub counts: Vec<u32>,
    /// Prefix sums of `counts`, length n_experts + 1.
    pub offsets: Vec<u32>,
}

impl Permutation {
    pub fn n_slots(&self) -> usize {
        self.order.len()
    }
}

pub fn permutation(routes: &[Route], n_experts: usize) -> Permutation {
    let mut order = Vec::new();
    let mut weights = Vec::new();
    let mut counts = vec![0u32; n_experts];
    for r in routes {
        for &e in &r.experts {
            counts[e as usize] += 1;
        }
    }
    let mut offsets = vec![0u32; n_experts + 1];
    for e in 0..n_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    // Stable bucket fill: preserve token order within each expert so results are
    // reproducible and so a future kernel can stream groups in token order.
    let mut cursor = offsets.clone();
    order.resize(offsets[n_experts] as usize, 0);
    weights.resize(offsets[n_experts] as usize, 0.0);
    for (token, r) in routes.iter().enumerate() {
        for (i, &e) in r.experts.iter().enumerate() {
            let slot = cursor[e as usize] as usize;
            order[slot] = token;
            weights[slot] = r.weights[i];
            cursor[e as usize] += 1;
        }
    }
    Permutation {
        order,
        weights,
        counts,
        offsets,
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Gated MLP for one expert: `down @ (silu(gate @ x) * (up @ x))`.
pub fn mlp(x: &[f32], e: &ExpertParams, inter: usize) -> Vec<f32> {
    let hidden = x.len();
    assert_eq!(e.gate.len(), inter * hidden, "gate shape");
    assert_eq!(e.up.len(), inter * hidden, "up shape");
    assert_eq!(e.down.len(), hidden * inter, "down shape");

    let mut h = vec![0f32; inter];
    for j in 0..inter {
        let g = dot(&e.gate[j * hidden..(j + 1) * hidden], x);
        let u = dot(&e.up[j * hidden..(j + 1) * hidden], x);
        h[j] = silu(g) * u;
    }
    let mut y = vec![0f32; hidden];
    for i in 0..hidden {
        y[i] = dot(&e.down[i * inter..(i + 1) * inter], &h);
    }
    y
}

pub fn forward_naive(
    tokens: &[Vec<f32>],
    routes: &[Route],
    experts: &[ExpertParams],
    inter: usize,
) -> Vec<Vec<f32>> {
    let hidden = tokens[0].len();
    let mut out = vec![vec![0f32; hidden]; tokens.len()];
    for (t, x) in tokens.iter().enumerate() {
        let r = &routes[t];
        for (i, &e) in r.experts.iter().enumerate() {
            let y = mlp(x, &experts[e as usize], inter);
            let w = r.weights[i];
            for (o, v) in out[t].iter_mut().zip(&y) {
                *o += w * v;
            }
        }
    }
    out
}

/// Grouped path. Returns the output and the permutation it used, so callers
/// (and tests) can verify the token ordering rather than trusting it.
pub fn forward_grouped(
    tokens: &[Vec<f32>],
    routes: &[Route],
    experts: &[ExpertParams],
    inter: usize,
    n_experts: usize,
) -> (Vec<Vec<f32>>, Permutation) {
    let hidden = tokens[0].len();
    let mut out = vec![vec![0f32; hidden]; tokens.len()];
    let perm = permutation(routes, n_experts);
    for e in 0..n_experts {
        let start = perm.offsets[e] as usize;
        let end = perm.offsets[e + 1] as usize;
        if start == end {
            continue; // empty expert: skipped entirely, as the GEMM does
        }
        for slot in start..end {
            let t = perm.order[slot];
            let w = perm.weights[slot];
            let y = mlp(&tokens[t], &experts[e], inter);
            for (o, v) in out[t].iter_mut().zip(&y) {
                *o += w * v;
            }
        }
    }
    (out, perm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::route;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed % 2000) as f32 / 1000.0) - 1.0
    }

    fn fixture() -> (Vec<Vec<f32>>, Vec<Route>, Vec<ExpertParams>, usize, usize) {
        let hidden = 4;
        let inter = 3;
        let n_experts = 5;
        let n_tokens = 7;
        let mut seed = 0x1234_5678_9ABC_DEF0u64;

        let tokens: Vec<Vec<f32>> = (0..n_tokens)
            .map(|_| (0..hidden).map(|_| rng(&mut seed)).collect())
            .collect();
        let experts: Vec<ExpertParams> = (0..n_experts)
            .map(|_| ExpertParams {
                gate: (0..inter * hidden).map(|_| rng(&mut seed)).collect(),
                up: (0..inter * hidden).map(|_| rng(&mut seed)).collect(),
                down: (0..hidden * inter).map(|_| rng(&mut seed)).collect(),
            })
            .collect();
        let routes: Vec<Route> = tokens
            .iter()
            .map(|_| {
                let logits: Vec<f32> = (0..n_experts).map(|_| rng(&mut seed)).collect();
                route(&logits, 2)
            })
            .collect();
        (tokens, routes, experts, inter, n_experts)
    }

    #[test]
    fn grouped_equals_naive() {
        let (tokens, routes, experts, inter, n_experts) = fixture();
        let naive = forward_naive(&tokens, &routes, &experts, inter);
        let (grouped, _) = forward_grouped(&tokens, &routes, &experts, inter, n_experts);
        for (t, (a, b)) in naive.iter().zip(&grouped).enumerate() {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(
                    (x - y).abs() < 1e-5,
                    "token {t} dim {i}: naive {x} vs grouped {y}"
                );
            }
        }
    }

    #[test]
    fn permutation_is_a_bijection_over_slots() {
        let (_, routes, _, _, n_experts) = fixture();
        let p = permutation(&routes, n_experts);
        let expected: usize = routes.iter().map(|r| r.len()).sum();
        assert_eq!(p.n_slots(), expected);
        assert_eq!(*p.offsets.last().unwrap() as usize, expected);

        // each route slot appears exactly once
        let mut seen = vec![0usize; routes.len()];
        for &t in &p.order {
            seen[t] += 1;
        }
        for (t, r) in routes.iter().enumerate() {
            assert_eq!(seen[t], r.len(), "token {t}");
        }

        // slots are grouped by expert
        for e in 0..n_experts {
            let start = p.offsets[e] as usize;
            let end = p.offsets[e + 1] as usize;
            assert_eq!(end - start, p.counts[e] as usize);
            for slot in start..end {
                let t = p.order[slot];
                assert!(
                    routes[t].experts.contains(&(e as u32)),
                    "slot {slot} assigned to expert {e} but token {t} does not route there"
                );
                let w = routes[t].weight_of(e as u32).unwrap();
                assert!((w - p.weights[slot]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn empty_experts_cost_nothing_and_do_not_corrupt() {
        let (tokens, _, experts, inter, n_experts) = fixture();
        // Route everything to expert 0 only.
        let logits = vec![10.0f32, 0.0, 0.0, 0.0, 0.0];
        let routes: Vec<Route> = (0..tokens.len()).map(|_| route(&logits, 1)).collect();
        let (out, p) = forward_grouped(&tokens, &routes, &experts, inter, n_experts);
        assert_eq!(p.counts[0] as usize, tokens.len());
        assert!(p.counts[1..].iter().all(|&c| c == 0));
        let naive = forward_naive(&tokens, &routes, &experts, inter);
        for (a, b) in naive.iter().zip(&out) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }
}
