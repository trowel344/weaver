//! GatedDeltaNet: the linear-attention mixer of Qwen3.5 / Qwen3-Next.
//!
//! No KV cache and no mask. Each layer folds every token into a recurrent state
//! of `[n_v_heads][k_dim][v_dim]` f32, so a 262k-token context costs the same per
//! token as a one-token one. This is the plain recurrent form of the delta rule,
//! not the chunked matmul form: at batch 1 the chunk form saves nothing and its
//! triangular solve would be one more thing to get wrong.
//!
//! The state is the cache. It is allocated on first use and lives in `LayerCache`
//! next to the KV arrays of the full-attention layers, so `reset()` clears both.

use crate::cfg::ArchConfig;
use crate::math::{self, W};

use super::cache::LayerCache;

pub struct Gdn {
    /// `[2*key_dim + value_dim x hidden]`
    pub in_qkv: W,
    /// `[value_dim x hidden]`
    pub in_z: W,
    /// `[n_v_heads x hidden]` each
    pub in_b: W,
    pub in_a: W,
    /// Depthwise taps, `[conv_dim][taps]` (HF stores `[conv_dim, 1, taps]`).
    pub conv: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    /// Gated RMSNorm weight over one value head.
    pub norm: Vec<f32>,
    /// `[hidden x value_dim]`
    pub out_proj: W,
}

#[inline]
fn softplus(x: f32) -> f32 {
    // log(1 + e^x) without overflowing for large x.
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn l2norm(v: &mut [f32]) {
    let ss: f32 = v.iter().map(|x| x * x).sum();
    let inv = 1.0 / (ss + 1e-6).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

impl Gdn {
    pub(super) fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        let hidden = cfg.hidden;
        let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
        let kd = nkh * dk;
        let vd = nvh * dv;
        let conv_dim = 2 * kd + vd;
        let taps = cfg.lin_conv.max(1);
        let hist = taps - 1;

        if cache.conv.len() != hist * conv_dim {
            cache.conv = vec![0.0f32; hist * conv_dim];
        }
        if cache.state.len() != nvh * dk * dv {
            cache.state = vec![0.0f32; nvh * dk * dv];
        }

        let mut frames = vec![0.0f32; taps * conv_dim];
        let mut mixed = vec![0.0f32; conv_dim];
        let mut z = vec![0.0f32; vd];
        let mut b = vec![0.0f32; nvh];
        let mut a = vec![0.0f32; nvh];
        let mut o = vec![0.0f32; vd];
        let mut head = vec![0.0f32; dv];
        let mut qh = vec![0.0f32; dk];
        let mut kh = vec![0.0f32; dk];
        let mut res = vec![0.0f32; n * hidden];
        // The gated delta net's own output: the input of `out_proj`, and one
        // of the things a calibration pass collects. The scan is per token, so
        // the rows are gathered here and handed over in one go.
        let mut collected = vec![0.0f32; n * vd];

        for r in 0..n {
            let xr = &x[r * hidden..(r + 1) * hidden];
            math::matvec_w(&self.in_qkv, conv_dim, hidden, xr, None, &mut mixed);
            math::matvec_w(&self.in_z, vd, hidden, xr, None, &mut z);
            math::matvec_w(&self.in_b, nvh, hidden, xr, None, &mut b);
            math::matvec_w(&self.in_a, nvh, hidden, xr, None, &mut a);

            // Causal depthwise conv. `frames` holds the last `taps-1` pre-conv
            // projections plus the current one, so this is HF's left-padded
            // conv1d with the padding truncated away.
            if hist > 0 {
                frames[..hist * conv_dim].copy_from_slice(&cache.conv);
            }
            frames[hist * conv_dim..].copy_from_slice(&mixed);
            for i in 0..conv_dim {
                let mut s = 0.0f32;
                for j in 0..taps {
                    s += self.conv[i * taps + j] * frames[j * conv_dim + i];
                }
                mixed[i] = math::silu(s);
            }
            if hist > 0 {
                cache.conv.copy_from_slice(&frames[conv_dim..]);
            }

            let (q_src, rest) = mixed.split_at(kd);
            let (k_src, v_src) = rest.split_at(kd);

            for h in 0..nvh {
                // repeat_interleave: value head h reads key head h / (nvh/nkh).
                let hi = h * nkh / nvh.max(1);
                qh.copy_from_slice(&q_src[hi * dk..(hi + 1) * dk]);
                kh.copy_from_slice(&k_src[hi * dk..(hi + 1) * dk]);
                l2norm(&mut qh);
                l2norm(&mut kh);
                let qscale = 1.0 / (dk as f32).sqrt();
                for v in qh.iter_mut() {
                    *v *= qscale;
                }

                let beta = math::sigmoid(b[h]);
                let decay = (-self.a_log[h].exp() * softplus(a[h] + self.dt_bias[h])).exp();
                let st = &mut cache.state[h * dk * dv..(h + 1) * dk * dv];
                for v in st.iter_mut() {
                    *v *= decay;
                }

                // kv_mem = S^T k; the delta rule then writes only the part of v
                // the state could not already predict.
                for v in head.iter_mut() {
                    *v = 0.0;
                }
                for kk in 0..dk {
                    let kv = kh[kk];
                    let row = &st[kk * dv..(kk + 1) * dv];
                    for v in 0..dv {
                        head[v] += row[v] * kv;
                    }
                }
                for v in 0..dv {
                    head[v] = (v_src[h * dv + v] - head[v]) * beta;
                }
                for kk in 0..dk {
                    let kv = kh[kk];
                    let row = &mut st[kk * dv..(kk + 1) * dv];
                    for v in 0..dv {
                        row[v] += kv * head[v];
                    }
                }

                // out = S^T q, then RMSNorm * silu(z) per value head.
                for v in head.iter_mut() {
                    *v = 0.0;
                }
                for kk in 0..dk {
                    let qv = qh[kk];
                    let row = &st[kk * dv..(kk + 1) * dv];
                    for v in 0..dv {
                        head[v] += row[v] * qv;
                    }
                }
                math::rmsnorm(&mut head, &self.norm, cfg.rms_eps);
                for v in 0..dv {
                    head[v] *= math::silu(z[h * dv + v]);
                }
                o[h * dv..(h + 1) * dv].copy_from_slice(&head);
            }

            collected[r * vd..(r + 1) * vd].copy_from_slice(&o);
            math::matvec_w(
                &self.out_proj, hidden, vd, &o, None, &mut res[r * hidden..(r + 1) * hidden],
            );
        }
        crate::calib::capture(|s| s.attn_out(&collected, n));
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::fixtures::{basis, gdn, gdn_cfg};
    use crate::attn::LayerCache;

    /// One token from a zero state has a closed form: the state after the update
    /// is `beta * v k^T`, so `S^T q = (k.q) * beta * v`. Checking that pins the
    /// update rule, the L2 norm, the head grouping, the conv and the gated norm
    /// against something other than the code under test.
    #[test]
    fn gdn_single_token_matches_the_delta_rule_closed_form() {
        let c = gdn_cfg();
        let g = gdn();
        let (hidden, kd, vd, dk, dv, taps) = (8usize, 8usize, 8usize, 4usize, 4usize, 2usize);
        let x = basis(hidden, 31);

        let mut cache = LayerCache::default();
        let got = g.forward(&c, &mut cache, &x, 1);

        let mut mixed = vec![0.0f32; 24];
        math::matvec_w(&g.in_qkv, 24, hidden, &x, None, &mut mixed);
        let mut z = vec![0.0f32; vd];
        math::matvec_w(&g.in_z, vd, hidden, &x, None, &mut z);
        let mut b = vec![0.0f32; 2];
        math::matvec_w(&g.in_b, 2, hidden, &x, None, &mut b);
        let mut a = vec![0.0f32; 2];
        math::matvec_w(&g.in_a, 2, hidden, &x, None, &mut a);

        // Zero history, so tap 0 sees nothing and tap 1 sees the current frame.
        let mut conv = vec![0.0f32; 24];
        for i in 0..24 {
            conv[i] = math::silu(g.conv[i * taps + 1] * mixed[i]);
        }

        let mut want = vec![0.0f32; vd];
        for h in 0..2 {
            let hi = h * c.lin_k_heads / c.lin_v_heads;
            let mut q = conv[hi * dk..(hi + 1) * dk].to_vec();
            let mut k = conv[kd + hi * dk..kd + (hi + 1) * dk].to_vec();
            l2norm(&mut q);
            l2norm(&mut k);
            for v in q.iter_mut() {
                *v /= (dk as f32).sqrt();
            }
            let dot: f32 = q.iter().zip(&k).map(|(p, r)| p * r).sum();
            let beta = math::sigmoid(b[h]);
            for v in 0..dv {
                want[h * dv + v] = dot * beta * conv[2 * kd + h * dv + v];
            }
            math::rmsnorm(&mut want[h * dv..(h + 1) * dv], &g.norm, c.rms_eps);
            for v in 0..dv {
                want[h * dv + v] *= math::silu(z[h * dv + v]);
            }
        }
        let mut want_h = vec![0.0f32; hidden];
        math::matvec_w(&g.out_proj, hidden, vd, &want, None, &mut want_h);

        for (i, (g, w)) in got.iter().zip(&want_h).enumerate() {
            assert!((g - w).abs() < 1e-5, "token 0 dim {i}: {g} vs closed form {w}");
        }
    }

    /// `forward(&[t0,t1,t2])` must equal three single-token calls. That is the
    /// assertion that catches conv-history and state-offset bugs, the GDN
    /// equivalents of a mis-indexed KV cache.
    #[test]
    fn gdn_prefill_matches_stepwise_decode() {
        let c = gdn_cfg();
        let g = gdn();
        let x: Vec<f32> = (0..3).flat_map(|t| basis(8, 41 + t as u64)).collect();

        let mut a = LayerCache::default();
        let prefill = g.forward(&c, &mut a, &x, 3);

        let mut b = LayerCache::default();
        let mut step = vec![0.0f32; 3 * 8];
        for t in 0..3 {
            let one = g.forward(&c, &mut b, &x[t * 8..(t + 1) * 8], 1);
            step[t * 8..(t + 1) * 8].copy_from_slice(&one);
        }
        for (i, (p, s)) in prefill.iter().zip(&step).enumerate() {
            assert!((p - s).abs() < 1e-5, "element {i}: prefill {p} vs decode {s}");
        }
    }
}
