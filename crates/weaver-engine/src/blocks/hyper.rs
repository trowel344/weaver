//! Hyper-connections: the residual stream as `hc` parallel copies.
//!
//! Before a block, the streams are normed (one gamma per stream), mixed down to
//! the block's single input through a `low`-rank bottleneck with a per-element
//! sigmoid gate, and averaged. After it, the block's output is added into every
//! stream with a coefficient `2·sigmoid(c/hc)`, where `c` is read from the same
//! normed streams. Qwen4 carries 4 streams of 2048; a model without
//! hyper-connections is the `hc = 1` plain residual in spirit, but runs the
//! plain path, not this one.
//!
//! `down` holds the mix-in rows; `inject` the `hc` coefficient rows (absent for
//! the final reduce before the head).

use crate::math::{self, W};

pub struct Hyper {
    /// `hc * hidden`, one gamma per stream, already in multiplier form.
    pub norm: Vec<f32>,
    /// `[low + inject, hc * hidden]`: the mix-in rows, then (for a block's
    /// connection) the `hc` inject rows. One matrix because both read the same
    /// normed streams, so one pass serves both (the file stores them fused).
    pub down: W,
    /// `hc` for a block's connection, 0 for the reduce before the head.
    pub inject: usize,
    /// `[hc * hidden, low]`.
    pub up: W,
    pub hc: usize,
    pub hidden: usize,
    pub low: usize,
}

impl Hyper {
    /// The block's input (the streams reduced to one row) and the `inject`
    /// coefficients for writing its output back.
    pub fn prepare(&self, x: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
        let h = self.hidden;
        let hc = self.hc;
        let mut normed = x.to_vec();
        for s in 0..hc {
            math::rmsnorm(&mut normed[s * h..(s + 1) * h], &self.norm[s * h..(s + 1) * h], eps);
        }
        let mut mid = vec![0.0f32; self.low + self.inject];
        math::matvec_w(&self.down, self.low + self.inject, hc * h, &normed, None, &mut mid);
        let coef = mid.split_off(self.low);
        for v in &mut mid {
            *v = math::silu(*v / hc as f32);
        }
        let mut mix = vec![0.0f32; hc * h];
        math::matvec_w(&self.up, hc * h, self.low, &mid, None, &mut mix);
        let mut branch = vec![0.0f32; h];
        for s in 0..hc {
            for i in 0..h {
                branch[i] += normed[s * h + i] * math::sigmoid(mix[s * h + i]);
            }
        }
        for v in &mut branch {
            *v /= hc as f32;
        }
        (branch, coef)
    }

    /// Add the block's output `branch` into every stream, weighted
    /// `2 sigmoid(coef[s] / hc)`.
    pub fn inject(&self, coef: &[f32], branch: &[f32], residual: &mut [f32]) {
        let (h, hc) = (self.hidden, self.hc);
        for s in 0..hc {
            let c = coef.get(s).copied().unwrap_or(0.0);
            let weight = 2.0 * math::sigmoid(c / hc as f32);
            for i in 0..h {
                residual[s * h + i] += weight * branch[i];
            }
        }
    }

    /// [`Self::prepare`] for `n` rows at once (`x` is `[n][hc * hidden]`): the
    /// two projections as batched products, so they run on the card when
    /// their weights are there. Returns `([n][hidden], [n][inject])`.
    pub fn prepare_rows(&self, x: &[f32], n: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
        let (h, hc) = (self.hidden, self.hc);
        let width = hc * h;
        let rows = self.low + self.inject;
        let mut normed = x[..n * width].to_vec();
        for r in 0..n {
            for s in 0..hc {
                let at = r * width + s * h;
                math::rmsnorm(&mut normed[at..at + h], &self.norm[s * h..(s + 1) * h], eps);
            }
        }
        let mut both = vec![0.0f32; n * rows];
        math::matmul_w(&self.down, rows, width, &normed, n, None, &mut both);
        let mut mid = vec![0.0f32; n * self.low];
        let mut coef = vec![0.0f32; n * self.inject];
        for r in 0..n {
            for i in 0..self.low {
                mid[r * self.low + i] = math::silu(both[r * rows + i] / hc as f32);
            }
            coef[r * self.inject..(r + 1) * self.inject].copy_from_slice(&both[r * rows + self.low..(r + 1) * rows]);
        }
        let mut mix = vec![0.0f32; n * width];
        math::matmul_w(&self.up, width, self.low, &mid, n, None, &mut mix);
        let mut branch = vec![0.0f32; n * h];
        for r in 0..n {
            for s in 0..hc {
                let at = r * width + s * h;
                for i in 0..h {
                    branch[r * h + i] += normed[at + i] * math::sigmoid(mix[at + i]);
                }
            }
            for v in &mut branch[r * h..(r + 1) * h] {
                *v /= hc as f32;
            }
        }
        (branch, coef)
    }

    pub fn reduce(&self, x: &[f32], eps: f32) -> Vec<f32> {
        self.prepare(x, eps).0
    }
}
