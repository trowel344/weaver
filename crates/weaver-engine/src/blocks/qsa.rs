//! The sparse-attention selector (Qwen4's QSA indexer).
//!
//! A full-attention layer does not read its whole history. Every `ratio`
//! tokens, their raw indexer keys (`k_proj · x`, before norm and RoPE) are
//! averaged into one block key, rounded to bf16, normed and rotated at the
//! block's first position. A token's `heads` query heads score every complete
//! block (`sum_h relu(q_h · k_b) / sqrt(dim)`), and attention reads the best
//! `budget / ratio` blocks plus the incomplete tail. Up to `budget + ratio - 1`
//! visible tokens every block fits, so that range is dense and exact.
//!
//! The pooled blocks are per-sequence state, like the KV cache: they come from
//! each token's attention input and cannot be rebuilt from K/V.

use crate::math::{self, W};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaSpec {
    pub hidden: usize,
    pub eps: f32,
    pub rope_dim: usize,
    pub theta: f32,
    pub heads: usize,
    pub dim: usize,
    pub ratio: usize,
    pub budget: usize,
}

impl QsaSpec {
    /// Blocks attended above the exact range.
    pub fn keep(&self) -> usize {
        (self.budget / self.ratio).max(1)
    }

    /// The last visible count at which attention is still dense.
    pub fn bound(&self) -> usize {
        self.budget + self.ratio - 1
    }
}

pub struct QsaWeights {
    /// `[heads * dim, hidden]`.
    pub q_proj: W,
    /// `[dim, hidden]`.
    pub k_proj: W,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// One layer's indexer state: the pooled block keys (`[n][dim]`, normed and
/// rotated) and the raw keys of the incomplete block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QsaState {
    pub blocks: Vec<f32>,
    pub tail: Vec<f32>,
}

impl QsaState {
    pub fn n_blocks(&self, dim: usize) -> usize {
        self.blocks.len() / dim.max(1)
    }
}

/// Add token `pos`'s raw key; when it completes a block, pool it. Returns the
/// new block's index when one was completed.
pub fn push_key(spec: &QsaSpec, k_norm: &[f32], state: &mut QsaState, raw_k: &[f32], pos: usize) -> Option<usize> {
    let dim = spec.dim;
    state.tail.extend_from_slice(&raw_k[..dim]);
    if (pos + 1) % spec.ratio != 0 {
        return None;
    }
    // Pool before norm and RoPE, as the reference does; the mean is f32 and is
    // rounded to the checkpoint's bf16 before the norm.
    let start = pos + 1 - spec.ratio;
    let mut pooled = vec![0.0f32; dim];
    for t in 0..spec.ratio {
        for i in 0..dim {
            pooled[i] += state.tail[t * dim + i];
        }
    }
    for v in &mut pooled {
        *v /= spec.ratio as f32;
        *v = math::bf16_to_f32(math::f32_to_bf16(*v));
    }
    math::rmsnorm(&mut pooled, k_norm, spec.eps);
    math::rope_inplace(&mut pooled, 1, dim, spec.rope_dim, start, spec.theta);
    state.blocks.extend_from_slice(&pooled);
    state.tail.clear();
    Some(state.n_blocks(dim) - 1)
}

/// Norm and rotate the `heads` query heads in place.
pub fn prep_query(spec: &QsaSpec, q_norm: &[f32], q: &mut [f32], pos: usize) {
    let dim = spec.dim;
    for h in 0..spec.heads {
        let qh = &mut q[h * dim..(h + 1) * dim];
        math::rmsnorm(qh, q_norm, spec.eps);
        math::rope_inplace(qh, 1, dim, spec.rope_dim, pos, spec.theta);
    }
}

/// Every complete block's score against the prepared query.
pub fn scores(spec: &QsaSpec, q: &[f32], blocks: &[f32]) -> Vec<f32> {
    let (dim, heads) = (spec.dim, spec.heads);
    let n_blocks = blocks.len() / dim;
    let score = |b: usize| {
        let kb = &blocks[b * dim..(b + 1) * dim];
        let mut s = 0.0f32;
        for h in 0..heads {
            let qh = &q[h * dim..(h + 1) * dim];
            let mut d = 0.0f32;
            for i in 0..dim {
                d += qh[i] * kb[i];
            }
            s += d.max(0.0);
        }
        s / (dim as f32).sqrt()
    };
    let threads = if n_blocks >= 4096 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16)
    } else {
        1
    };
    if threads <= 1 {
        return (0..n_blocks).map(score).collect();
    }
    let per = n_blocks.div_ceil(threads);
    let mut out = vec![0.0f32; n_blocks];
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per).enumerate() {
            let score = &score;
            sc.spawn(move || {
                for (j, v) in chunk.iter_mut().enumerate() {
                    *v = score(ci * per + j);
                }
            });
        }
    });
    out
}

/// The token positions attention reads at `pos`: the best-scoring blocks'
/// tokens and the incomplete tail (through `pos`), ascending.
pub fn pick(spec: &QsaSpec, scores: &[f32], pos: usize) -> Vec<usize> {
    let n_blocks = scores.len();
    let keep = spec.keep().min(n_blocks);
    let mut scored: Vec<(f32, usize)> = scores.iter().copied().zip(0..).collect();
    if keep < n_blocks {
        scored.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
        scored.truncate(keep);
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let complete = n_blocks * spec.ratio;
    let mut sel = Vec::with_capacity(keep * spec.ratio + pos + 1 - complete.min(pos + 1));
    for (_, b) in scored {
        for t in 0..spec.ratio {
            sel.push(b * spec.ratio + t);
        }
    }
    sel.extend(complete..=pos);
    sel.sort_unstable();
    sel
}

/// The whole selector on the host for token `pos` with attention input `x`:
/// `None` while every block fits (dense, exact).
pub fn update(spec: &QsaSpec, w: &QsaWeights, state: &mut QsaState, x: &[f32], pos: usize) -> Option<Vec<usize>> {
    let (dim, hidden) = (spec.dim, spec.hidden);
    let mut raw_k = vec![0.0f32; dim];
    math::matvec_w(&w.k_proj, dim, hidden, x, None, &mut raw_k);
    push_key(spec, &w.k_norm, state, &raw_k, pos);
    // Below the bound every block is kept, so the query half cannot change the
    // selection and is not computed.
    if pos + 1 <= spec.bound() {
        return None;
    }
    let mut q = vec![0.0f32; spec.heads * dim];
    math::matvec_w(&w.q_proj, spec.heads * dim, hidden, x, None, &mut q);
    prep_query(spec, &w.q_norm, &mut q, pos);
    let s = scores(spec, &q, &state.blocks);
    Some(pick(spec, &s, pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_keeps_the_best_blocks_and_the_incomplete_tail() {
        // Four complete 2-token blocks; the query likes block 0 most and block
        // 3 second; block 2's dot is negative and is rectified away.
        let spec = QsaSpec { hidden: 2, eps: 1e-6, rope_dim: 2, theta: 1e4, heads: 1, dim: 2, ratio: 2, budget: 4 };
        let blocks = vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.5, 0.0];
        let s = scores(&spec, &[1.0, 0.0], &blocks);
        // pos 8: nine visible tokens, so token 8 is the incomplete tail.
        assert_eq!(pick(&spec, &s, 8), vec![0, 1, 6, 7, 8]);
    }
}
