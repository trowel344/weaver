//! Router: gate logits → top-k experts → weights.
//!
//! Two details matter for reproducibility and for the cache:
//! * top-k must be **stable** (ties broken by expert index), otherwise the same
//!   prompt routes differently between runs and every cache statistic moves.
//! * weights are a softmax over the *selected* logits, which is equivalent to
//!   softmax-over-all-then-renormalize and avoids a second full pass.

use std::cmp::Ordering;

#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
}

impl Route {
    pub fn len(&self) -> usize {
        self.experts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    pub fn weight_of(&self, expert: u32) -> Option<f32> {
        self.experts
            .iter()
            .position(|&e| e == expert)
            .map(|i| self.weights[i])
    }
}

/// `gate` is row-major `[n_experts x hidden]`.
pub fn gate_logits(hidden: &[f32], gate: &[f32], n_experts: usize) -> Vec<f32> {
    let dim = hidden.len();
    assert_eq!(
        gate.len(),
        n_experts * dim,
        "gate must be [n_experts x {dim}]"
    );
    (0..n_experts)
        .map(|e| {
            let row = &gate[e * dim..(e + 1) * dim];
            row.iter().zip(hidden).map(|(w, x)| w * x).sum()
        })
        .collect()
}

/// Top-k by logit, descending, ties broken by ascending expert index.
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    assert!(k > 0 && k <= logits.len(), "k must be in 1..=n_experts");
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| {
        let la = logits[a as usize];
        let lb = logits[b as usize];
        lb.partial_cmp(&la)
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx.into_iter()
        .map(|i| (i, logits[i as usize]))
        .collect()
}

/// Route one token: top-k selection plus softmax over the selected logits.
pub fn route(logits: &[f32], k: usize) -> Route {
    let selected = top_k(logits, k);
    let max = selected
        .iter()
        .map(|(_, l)| *l)
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = selected.iter().map(|(_, l)| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    Route {
        experts: selected.iter().map(|(e, _)| *e).collect(),
        weights: exps.iter().map(|e| e / sum).collect(),
    }
}

/// Route a batch of logits laid out `[n_tokens x n_experts]`.
pub fn route_batch(logits: &[f32], n_tokens: usize, n_experts: usize, k: usize) -> Vec<Route> {
    assert_eq!(logits.len(), n_tokens * n_experts);
    (0..n_tokens)
        .map(|t| route(&logits[t * n_experts..(t + 1) * n_experts], k))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_matches_bruteforce_sort() {
        let logits = [0.1f32, 3.0, -1.0, 3.0, 2.0, 0.0];
        let got = top_k(&logits, 3);
        // descending, ties by lower index: 3.0@1, 3.0@3, 2.0@4
        assert_eq!(got.iter().map(|(e, _)| *e).collect::<Vec<_>>(), vec![1, 3, 4]);
        for (e, l) in &got {
            assert_eq!(*l, logits[*e as usize]);
        }
    }

    #[test]
    fn weights_sum_to_one_and_k1_is_one() {
        let logits = [0.5f32, -2.0, 1.25, 0.0];
        let r = route(&logits, 2);
        let s: f32 = r.weights.iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "sum={s}");
        let r1 = route(&logits, 1);
        assert_eq!(r1.experts.len(), 1);
        assert!((r1.weights[0] - 1.0).abs() < 1e-6);
        assert_eq!(r1.experts[0], 2);
    }

    #[test]
    fn routing_is_order_independent_across_tokens() {
        // Batching must not change any token's route.
        let logits = [0.2f32, 1.0, -1.0, 0.7, 2.0, 0.1];
        let solo: Vec<Route> = (0..3)
            .map(|t| route(&logits[t * 2..t * 2 + 2], 1))
            .collect();
        let batched = route_batch(&logits, 3, 2, 1);
        assert_eq!(solo, batched);
    }

    #[test]
    fn gate_logits_is_a_matmul() {
        let hidden = [1.0f32, 2.0];
        let gate = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]; // 3 experts x 2
        assert_eq!(gate_logits(&hidden, &gate, 3), vec![1.0, 2.0, 3.0]);
    }
}
