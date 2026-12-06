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
    /// `[low, hc * hidden]`.
    pub down: W,
    /// `[hc, hc * hidden]`.
    pub inject: Option<W>,
    /// `[hc * hidden, low]`.
    pub up: W,
    pub hc: usize,
    pub hidden: usize,
    pub low: usize,
}

impl Hyper {
    /// The branch input after reducing the streams, and the normed streams the
    /// injection coefficient is computed from.
    pub fn prepare(&self, x: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
        let h = self.hidden;
        let hc = self.hc;
        let mut normed = x.to_vec();
        for s in 0..hc {
            math::rmsnorm(&mut normed[s * h..(s + 1) * h], &self.norm[s * h..(s + 1) * h], eps);
        }
        let mut mid = vec![0.0f32; self.low];
        math::matvec_w(&self.down, self.low, hc * h, &normed, None, &mut mid);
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
        (branch, normed)
    }

    pub fn inject(&self, normed: &[f32], branch: &[f32], residual: &mut [f32], eps: f32) {
        let (h, hc) = (self.hidden, self.hc);
        let mut coef = vec![0.0f32; hc];
        if let Some(w) = &self.inject {
            math::matvec_w(w, hc, hc * h, normed, None, &mut coef);
        }
        let _ = eps;
        for s in 0..hc {
            let weight = 2.0 * math::sigmoid(coef[s] / hc as f32);
            for i in 0..h {
                residual[s * h + i] += weight * branch[i];
            }
        }
    }

    pub fn reduce(&self, x: &[f32], eps: f32) -> Vec<f32> {
        self.prepare(x, eps).0
    }
}

