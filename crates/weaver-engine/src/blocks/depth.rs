//! The depth mixture (Inkling's attention-residual): instead of a residual sum,
//! each block reads a learned softmax mixture of the earlier blocks' outputs.
//!
//! The state is a list of sealed blocks plus the running partial sum of the
//! current block. A block's input is, per query vector `q`, the softmax over the
//! sources of `rms(source) . q / sqrt(d)`, applied to the normalised (or raw)
//! sources. A new block is sealed every `n_layers_per_attn_res_block` layers.
//! This is the host reference; the card runs `ink_mix` (decode) and `pf_mix`
//! (prefill) over the same arithmetic.

use crate::math::{dot, par_rows, rms};

/// The depth mixture's running state: one row per sealed block.
#[derive(Clone)]
pub(crate) struct Depth {
    pub(crate) blocks: Vec<Vec<f32>>,
    pub(crate) partial: Vec<f32>,
}

/// The depth mixture: for each of `nq` queries, a softmax over the sources
/// (blocks, then the partial) of `normed · q / sqrt(D)`, applied to the
/// normalised (or raw) sources.
pub(crate) fn mix(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32], nq: usize, normalize_values: bool) -> Vec<Vec<f32>> {
    let sources: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).chain(std::iter::once(partial)).collect();
    mix_sources(&sources, queries, nq, normalize_values)
}

/// [`mix`] over borrowed sources (blocks, then the partial), no copies.
fn mix_sources(sources: &[&[f32]], queries: &[f32], nq: usize, normalize_values: bool) -> Vec<Vec<f32>> {
    let d = sources[sources.len() - 1].len();
    let normed: Vec<Vec<f32>> = sources.iter().map(|s| rms(s, None, 1e-6)).collect();
    let inv = (d as f32).powf(-0.5);
    (0..nq)
        .map(|qi| {
            let q = &queries[qi * d..(qi + 1) * d];
            let mut w: Vec<f32> = normed.iter().map(|n| dot(n, q) * inv).collect();
            crate::math::softmax_inplace(&mut w);
            let mut out = vec![0.0f32; d];
            for (k, wk) in w.iter().enumerate() {
                let src: &[f32] = if normalize_values { &normed[k] } else { sources[k] };
                for (o, s) in out.iter_mut().zip(src) {
                    *o += wk * s;
                }
            }
            out
        })
        .collect()
}

/// [`mix`] for `n` rows; each returned buffer is `n x d`.
pub(crate) fn mix_rows(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32], nq: usize, normalize_values: bool, n: usize, d: usize) -> Vec<Vec<f32>> {
    // Rows are independent: mix all nq queries per row into one interleaved
    // buffer in parallel, then split it per query.
    let mut joint = vec![0.0f32; n * nq * d];
    par_rows(&mut joint, nq * d, |t, o| {
        let srcs: Vec<&[f32]> = blocks.iter().map(|b| &b[t * d..(t + 1) * d]).chain(std::iter::once(&partial[t * d..(t + 1) * d])).collect();
        for (k, m) in mix_sources(&srcs, queries, nq, normalize_values).into_iter().enumerate() {
            o[k * d..(k + 1) * d].copy_from_slice(&m);
        }
    });
    let mut outs = vec![Vec::with_capacity(n * d); nq];
    for t in 0..n {
        for (k, out) in outs.iter_mut().enumerate() {
            out.extend_from_slice(&joint[(t * nq + k) * d..(t * nq + k + 1) * d]);
        }
    }
    outs
}

