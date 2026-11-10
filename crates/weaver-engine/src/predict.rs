//! The transition-matrix expert oracle (DESIGN.md §M3, `GOALS.md` V2-B).
//!
//! At batch 1 the router for layer `L+1` cannot be evaluated before layer `L` has
//! run — the router's input is layer `L`'s output. So any prefetch of the next
//! layer has to be a guess, and the cheapest guess that is about the *model*
//! rather than about the prompt is a first-order Markov model over depth: how
//! often expert `j` is selected at `L+1` given that expert `i` was selected at
//! `L`. That is the transition matrix, and it needs no router lookahead.
//!
//! Counts are learned **online**, from the routing the engine already performs:
//! `Q4Paged::begin_layer` is handed every layer's expert set, so consecutive
//! layers supply `(prev, next)` pairs for free. There is no offline artifact to
//! generate, ship or invalidate, and no second copy of the checkpoint's routing
//! to drift out of date. A checkpoint's depth structure is a property of its
//! training, so one global matrix is enough: at 128 experts it is 64 KiB, while a
//! per-layer matrix would be 3 MiB of counts to overfit against 8 experts a
//! layer.
//!
//! The diagonal is seeded with a prior of 1, because "the same expert is still
//! selected next layer" is the strongest one-bit predictor there is; accumulated
//! evidence outvotes it within a few layers. That also means the oracle prefetches
//! from the very first token instead of waiting to be trained.

/// `counts[i * n_experts + j]` = times expert `j` followed expert `i`.
pub struct Transition {
    n_experts: usize,
    counts: Vec<u32>,
    observations: u64,
}

impl Transition {
    pub fn new(n_experts: usize) -> Self {
        assert!(n_experts > 0, "transition matrix needs at least one expert");
        let mut counts = vec![0u32; n_experts * n_experts];
        for i in 0..n_experts {
            counts[i * n_experts + i] = 1;
        }
        Self {
            n_experts,
            counts,
            observations: 0,
        }
    }

    /// How many `(prev, next)` pairs have been folded in.
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Record that every expert in `next` followed every expert in `prev`.
    ///
    /// Saturating rather than wrapping: a long run must not wrap a count to zero
    /// and silently unlearn what it knew.
    pub fn observe(&mut self, prev: &[u32], next: &[u32]) {
        let n = self.n_experts;
        for &i in prev {
            let i = i as usize;
            if i >= n {
                continue;
            }
            for &j in next {
                let j = j as usize;
                if j >= n {
                    continue;
                }
                let c = &mut self.counts[i * n + j];
                *c = c.saturating_add(1);
            }
        }
        self.observations += 1;
    }

    /// The `m` experts most likely to follow `prev`, best first.
    ///
    /// Scored as `sum_i P(j | i)` over the selected experts, i.e. conditionally,
    /// not by raw counts. With raw counts a globally popular expert would win the
    /// prefetch budget no matter what this layer actually selected, which is the
    /// wrong question: it is already likely to be resident.
    pub fn predict(&self, prev: &[u32], m: usize) -> Vec<u32> {
        if m == 0 || prev.is_empty() {
            return Vec::new();
        }
        let n = self.n_experts;
        let mut score = vec![0.0f32; n];
        for &i in prev {
            let i = i as usize;
            if i >= n {
                continue;
            }
            let row = &self.counts[i * n..(i + 1) * n];
            // u64: a saturated row sums past u32::MAX, and wrapping to zero would
            // read as "no evidence" and silently stop predicting.
            let total: u64 = row.iter().map(|&c| c as u64).sum();
            if total == 0 {
                continue;
            }
            let inv = 1.0 / total as f32;
            for (j, &c) in row.iter().enumerate() {
                if c > 0 {
                    score[j] += c as f32 * inv;
                }
            }
        }
        let mut order: Vec<u32> = (0..n as u32).filter(|&j| score[j as usize] > 0.0).collect();
        // Ties by index so a given observation history always predicts the same
        // set: a prefetcher whose guesses depend on HashMap order is untestable.
        order.sort_by(|&a, &b| {
            score[b as usize]
                .partial_cmp(&score[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(m);
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_untrained_matrix_prefetches_the_identity_prior() {
        let t = Transition::new(8);
        assert_eq!(t.predict(&[3], 1), vec![3], "the prior is 'same expert again'");
        assert_eq!(t.observations(), 0);
    }

    #[test]
    fn learned_transitions_outvote_the_prior() {
        let mut t = Transition::new(8);
        for _ in 0..3 {
            t.observe(&[0], &[5]);
        }
        assert_eq!(t.predict(&[0], 1), vec![5]);
        assert_eq!(t.observations(), 3);
    }

    #[test]
    fn scores_are_conditional_not_marginal() {
        // Expert 1 is selected constantly across the trace, but never after
        // expert 0. Expert 2 only appears after 0. A marginal scorer prefetches 1.
        let mut t = Transition::new(4);
        for _ in 0..50 {
            t.observe(&[3], &[1]);
        }
        for _ in 0..5 {
            t.observe(&[0], &[2]);
        }
        assert_eq!(t.predict(&[0], 1), vec![2], "prefetched the popular expert");
    }

    #[test]
    fn predictions_are_distinct_and_capped() {
        let mut t = Transition::new(16);
        t.observe(&[4], &[7, 8]);
        let p = t.predict(&[4], 3);
        assert!(p.len() <= 3);
        let mut seen = p.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), p.len(), "duplicate prefetch ids: {p:?}");
        assert!(p.contains(&7) && p.contains(&8), "{p:?}");
        assert!(p.len() <= 16);
        assert!(t.predict(&[4], 0).is_empty());
        assert!(t.predict(&[], 4).is_empty());
    }

    #[test]
    fn out_of_range_ids_are_ignored_and_counts_saturate() {
        let mut t = Transition::new(2);
        t.observe(&[0, 99], &[1, 98]);
        assert!(t.predict(&[0], 2).contains(&1));
        // No wrap-around to zero: saturate and keep predicting.
        t.counts[0 * 2 + 1] = u32::MAX;
        t.observe(&[0], &[1]);
        assert_eq!(t.counts[1], u32::MAX);
        assert_eq!(t.predict(&[0], 1), vec![1]);
    }
}
