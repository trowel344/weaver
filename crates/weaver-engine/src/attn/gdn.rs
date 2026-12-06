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

// Per-row recurrent-state checkpoints for speculative verification.
//
// A GatedDeltaNet layer cannot be rolled back: its state has already absorbed
// every row it saw. A verifier that runs `k + 1` rows and may keep fewer needs
// the state after each kept prefix, so while checkpointing is on, every row but
// the last leaves a copy of `(conv, state)` here, keyed by the layer cache's
// address. Off by default: an ordinary prefill copies nothing.
thread_local! {
    static CHECKPOINTS: std::cell::RefCell<Option<std::collections::HashMap<usize, Vec<(Vec<f32>, Vec<f32>)>>>> =
        const { std::cell::RefCell::new(None) };
}

fn checkpoint(cache: &LayerCache) {
    CHECKPOINTS.with(|c| {
        if let Some(m) = c.borrow_mut().as_mut() {
            let key = cache as *const LayerCache as usize;
            m.entry(key).or_default().push((cache.conv.clone(), cache.state.clone()));
        }
    });
}

/// Whether per-row checkpoints are being recorded (the device paths, which see
/// a batch as a whole, step aside then).
fn checkpointing() -> bool {
    CHECKPOINTS.with(|c| c.borrow().is_some())
}

/// A weight as host f32 rows, for a projection small enough to upload per call.
fn f32_rows(w: &W) -> Option<Vec<f32>> {
    match w {
        W::F32(v) => Some(v.clone()),
        W::Bf16(v) => Some(v.iter().map(|&h| math::bf16_to_f32(h)).collect()),
        W::Q4(_) => None,
    }
}

impl Gdn {
    /// The device-resident form: the rows are the residual stream's normed rows
    /// at `x_dev`, and the layer's output is added into the stream at `r_dev`,
    /// all on the card (the gate projections too). `false`, with nothing
    /// touched, when it does not apply or the card declines; the caller then
    /// runs [`Gdn::forward`] on the host.
    pub(super) fn forward_rs(&self, cfg: &ArchConfig, cache: &mut LayerCache, n: usize, x_dev: u64, r_dev: u64) -> bool {
        // The device kernels gate with silu.
        if n < crate::gpu::prefill_min_rows() || crate::calib::capture(|_| true).is_some() || checkpointing() || cfg.lin_gate_sigmoid {
            return false;
        }
        let hidden = cfg.hidden;
        let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
        let (kd, vd) = (nkh * dk, nvh * dv);
        let conv_dim = 2 * kd + vd;
        let taps = cfg.lin_conv.max(1);
        let hist = taps - 1;
        let (Some(q), Some(zw), Some(o)) = (
            crate::gpu::q4_device_of(&self.in_qkv, conv_dim, hidden),
            crate::gpu::q4_device_of(&self.in_z, vd, hidden),
            crate::gpu::q4_device_of(&self.out_proj, hidden, vd),
        ) else {
            return false;
        };
        let (Some(wb), Some(wa)) = (f32_rows(&self.in_b), f32_rows(&self.in_a)) else {
            return false;
        };
        if cache.conv.len() != hist * conv_dim {
            cache.conv = vec![0.0f32; hist * conv_dim];
        }
        if cache.state.len() != nvh * dk * dv {
            cache.state = vec![0.0f32; nvh * dk * dv];
        }
        let io = crate::gpu::RsIo { x: x_dev, r: r_dev, gates: Some((wb, wa)) };
        let tp = std::time::Instant::now();
        let mut hist_buf = cache.conv.clone();
        let ok = crate::gpu::gdn_layer_prefill(
            &[], n, hidden, q, zw, o, &mut hist_buf, &self.conv, &[], &[], &self.a_log, &self.dt_bias,
            &self.norm, &mut cache.state, conv_dim, taps, nkh, nvh, dk, dv, cfg.rms_eps, &mut [], Some(&io),
        );
        if ok {
            cache.conv = hist_buf;
            crate::pftrace::add(1, tp);
        }
        ok
    }
}

/// Start (`true`) or stop (`false`) recording per-row GDN checkpoints on this
/// thread. Starting clears whatever was recorded before.
pub fn checkpoints(on: bool) {
    CHECKPOINTS.with(|c| *c.borrow_mut() = if on { Some(Default::default()) } else { None });
}

/// Restore `cache` to the state it had after row `row` of the last recorded
/// forward. `false` when there is no such checkpoint (e.g. `row` was the last
/// row, whose state is the current one).
pub fn restore(cache: &mut LayerCache, row: usize) -> bool {
    CHECKPOINTS.with(|c| {
        let b = c.borrow();
        let Some(m) = b.as_ref() else { return false };
        let key = cache as *const LayerCache as usize;
        let Some(v) = m.get(&key) else { return false };
        let Some((conv, state)) = v.get(row) else { return false };
        cache.conv.clone_from(conv);
        cache.state.clone_from(state);
        true
    })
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

        // The in-projections read only `x`, not the recurrent state, so they
        // run for the whole batch up front: each weight is read once per block
        // of rows instead of once per row. Only the scan below is sequential.
        let mut mixed_all = vec![0.0f32; n * conv_dim];
        let mut z_all = vec![0.0f32; n * vd];
        let mut b_all = vec![0.0f32; n * nvh];
        let mut a_all = vec![0.0f32; n * nvh];
        // A long batch, outside calibration (which needs the intermediates on
        // the host), with the three big projections at 4 bits on the card: the
        // whole layer runs there and only the result comes home.
        if n >= crate::gpu::prefill_min_rows() && crate::calib::capture(|_| true).is_none() && !checkpointing() && !cfg.lin_gate_sigmoid {
            let dev = (
                crate::gpu::q4_device_of(&self.in_qkv, conv_dim, hidden),
                crate::gpu::q4_device_of(&self.in_z, vd, hidden),
                crate::gpu::q4_device_of(&self.out_proj, hidden, vd),
            );
            if let (Some(q), Some(zw), Some(o)) = dev {
                let tp = std::time::Instant::now();
                math::matmul_w(&self.in_b, nvh, hidden, x, n, None, &mut b_all);
                math::matmul_w(&self.in_a, nvh, hidden, x, n, None, &mut a_all);
                let mut hist_buf = cache.conv.clone();
                if crate::gpu::gdn_layer_prefill(
                    x, n, hidden, q, zw, o, &mut hist_buf, &self.conv, &b_all, &a_all, &self.a_log,
                    &self.dt_bias, &self.norm, &mut cache.state, conv_dim, taps, nkh, nvh, dk, dv,
                    cfg.rms_eps, &mut res, None,
                ) {
                    cache.conv = hist_buf;
                    crate::pftrace::add(1, tp);
                    return res;
                }
            }
        }
        let tp = std::time::Instant::now();
        math::matmul_w(&self.in_qkv, conv_dim, hidden, x, n, None, &mut mixed_all);
        math::matmul_w(&self.in_z, vd, hidden, x, n, None, &mut z_all);
        math::matmul_w(&self.in_b, nvh, hidden, x, n, None, &mut b_all);
        math::matmul_w(&self.in_a, nvh, hidden, x, n, None, &mut a_all);
        crate::pftrace::add(0, tp);
        let tp = std::time::Instant::now();

        // A long batch runs the whole scan on the card: the conv, the delta rule
        // and the gated norm, one block per value head. `z_all` comes back as the
        // gated output, the state is advanced in place, and the conv history is
        // rolled forward here exactly as the host loop would.
        if n >= crate::gpu::prefill_min_rows()
            && !cfg.lin_gate_sigmoid
            && crate::gpu::gdn_prefill(
                &mixed_all, &cache.conv, &self.conv, &mut z_all, &b_all, &a_all, &self.a_log,
                &self.dt_bias, &self.norm, &mut cache.state, n, conv_dim, taps, nkh, nvh, dk, dv,
                cfg.rms_eps,
            )
        {
            crate::pftrace::add(1, tp);
            let tp = std::time::Instant::now();
            if hist > 0 {
                // The last `hist` pre-conv frames, as the host loop leaves them.
                let tail = &mixed_all[(n - n.min(hist)) * conv_dim..n * conv_dim];
                let keep = hist - tail.len() / conv_dim;
                let mut frames = cache.conv[(hist - keep) * conv_dim..].to_vec();
                frames.extend_from_slice(tail);
                cache.conv = frames;
            }
            math::matmul_w(&self.out_proj, hidden, vd, &z_all, n, None, &mut res);
            crate::pftrace::add(2, tp);
            crate::calib::capture(|s| s.attn_out(&z_all, n));
            return res;
        }

        for r in 0..n {
            mixed.copy_from_slice(&mixed_all[r * conv_dim..(r + 1) * conv_dim]);
            z.copy_from_slice(&z_all[r * vd..(r + 1) * vd]);
            b.copy_from_slice(&b_all[r * nvh..(r + 1) * nvh]);
            a.copy_from_slice(&a_all[r * nvh..(r + 1) * nvh]);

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
                if cfg.lin_gate_sigmoid {
                    for v in 0..dv {
                        head[v] *= math::sigmoid(z[h * dv + v]);
                    }
                } else {
                    for v in 0..dv {
                        head[v] *= math::silu(z[h * dv + v]);
                    }
                }
                o[h * dv..(h + 1) * dv].copy_from_slice(&head);
            }

            collected[r * vd..(r + 1) * vd].copy_from_slice(&o);
            // Speculative verification: keep the state after every row but the
            // last, so a rejected tail can be undone (see [`checkpoints`]).
            if r + 1 < n {
                checkpoint(cache);
            }
        }
        math::matmul_w(&self.out_proj, hidden, vd, &collected, n, None, &mut res);
        crate::calib::capture(|s| s.attn_out(&collected, n));
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::fixtures::{basis, gdn, gdn_cfg, wb};
    use crate::cfg::ArchConfig;
    use crate::math::W;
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

    /// A GDN layer of the given shape, pseudo-random weights.
    fn gdn_of(hidden: usize, nkh: usize, dk: usize, nvh: usize, dv: usize, taps: usize) -> (ArchConfig, Gdn) {
        let mut c = gdn_cfg();
        c.hidden = hidden;
        c.lin_k_heads = nkh;
        c.lin_k_dim = dk;
        c.lin_v_heads = nvh;
        c.lin_v_dim = dv;
        c.lin_conv = taps;
        let (kd, vd) = (nkh * dk, nvh * dv);
        let cd = 2 * kd + vd;
        let g = Gdn {
            in_qkv: wb(cd * hidden, 3),
            in_z: wb(vd * hidden, 5),
            in_b: wb(nvh * hidden, 7),
            in_a: wb(nvh * hidden, 11),
            conv: basis(cd * taps, 13),
            dt_bias: basis(nvh, 17),
            a_log: basis(nvh, 19),
            norm: basis(dv, 23),
            out_proj: wb(hidden * vd, 29),
        };
        (c, g)
    }

    /// A long batch takes the device scan; one token at a time stays on the
    /// host. The two must agree on every output and on the state they leave,
    /// across two batches (so the state and conv history the device hands
    /// back are what the second batch starts from), at the 35B's head shape
    /// (128 x 128, 2:1 grouping, 4 taps) and at the tiny fixture's.
    #[test]
    fn device_gdn_prefill_matches_stepwise_host() {
        if !crate::gpu::init() || crate::gpu::prefill_min_rows() > 100 {
            return;
        }
        for &(hidden, nkh, dk, nvh, dv, taps) in
            &[(64usize, 2usize, 128usize, 4usize, 128usize, 4usize), (8, 2, 4, 2, 4, 2)]
        {
            let (c, g) = gdn_of(hidden, nkh, dk, nvh, dv, taps);
            let lens = [130usize, 100];
            let total: usize = lens.iter().sum();
            let x: Vec<f32> = (0..total).flat_map(|t| basis(hidden, 1000 + t as u64)).collect();

            let mut dev = LayerCache::default();
            let mut got = Vec::new();
            let mut at = 0;
            for &n in &lens {
                got.extend(g.forward(&c, &mut dev, &x[at * hidden..(at + n) * hidden], n));
                at += n;
            }

            let mut host = LayerCache::default();
            let mut want = Vec::new();
            for t in 0..total {
                want.extend(g.forward(&c, &mut host, &x[t * hidden..(t + 1) * hidden], 1));
            }
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(worst <= 1e-4 * scale, "dk {dk}: outputs differ by {worst} (scale {scale})");
            let sworst =
                dev.state.iter().zip(&host.state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(sworst < 1e-4, "dk {dk}: states differ by {sworst}");
            assert_eq!(dev.conv, host.conv, "dk {dk}: conv history");
        }
    }

    /// Timing probe: the device scan at the 35B's shape. Prints, asserts
    /// nothing. `WEAVER_GDN_BENCH=1 cargo test --release gdn_device_probe -- --nocapture`
    #[test]
    fn gdn_device_probe() {
        if std::env::var_os("WEAVER_GDN_BENCH").is_none() || !crate::gpu::init() {
            return;
        }
        let (nkh, dk, nvh, dv, taps) = (16usize, 128usize, 32usize, 128usize, 4usize);
        let cd = 2 * nkh * dk + nvh * dv;
        let n = 2048;
        let mixed = basis(n * cd, 41);
        let hist = basis((taps - 1) * cd, 43);
        let conv = basis(cd * taps, 47);
        let z = basis(n * nvh * dv, 53);
        let (b, a) = (basis(n * nvh, 59), basis(n * nvh, 61));
        let (a_log, dt_bias, norm) = (basis(nvh, 67), basis(nvh, 71), basis(dv, 73));
        for &sub in &[256usize, 1024, 2048] {
            for _ in 0..2 {
                let mut zo = z.clone();
                let mut state = vec![0.0f32; nvh * dk * dv];
                let t = std::time::Instant::now();
                assert!(crate::gpu::gdn_prefill_with(
                    &mixed, &hist, &conv, &mut zo, &b, &a, &a_log, &dt_bias, &norm, &mut state, n,
                    cd, taps, nkh, nvh, dk, dv, 1e-6, sub,
                ));
                eprintln!("GDNPROBE n {n} sub {sub}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        }
    }

    /// The whole layer on the card (projections at 4 bits, conv, scan, gated
    /// norm, out-projection) against the host fed one token at a time over the
    /// same 4-bit device copies, at the 35B's head shape, across two batches so
    /// the state and conv history it hands back are what the next starts from.
    /// The device GEMMs round their inputs to fp16 (2^-11 relative) where the
    /// one-row path does not, hence a relative bar rather than f32 rounding.
    #[test]
    fn device_gdn_layer_matches_stepwise_host() {
        if !crate::gpu::init() || crate::gpu::prefill_min_rows() > 100 {
            return;
        }
        let (hidden, nkh, dk, nvh, dv, taps) = (64usize, 2usize, 128usize, 4usize, 128usize, 4usize);
        let (c, g) = gdn_of(hidden, nkh, dk, nvh, dv, taps);
        // The 4-bit registry is keyed by host address: freeing these weights
        // (even by a failed assertion unwinding) would let a later test's
        // tensor reuse an address and inherit their device copy. The engine
        // never frees a registered weight; neither may this test.
        let g: &'static Gdn = Box::leak(Box::new(g));
        let (kd, vd) = (nkh * dk, nvh * dv);
        let cd = 2 * kd + vd;
        for (w, rows, cols) in [(&g.in_qkv, cd, hidden), (&g.in_z, vd, hidden), (&g.out_proj, hidden, vd)] {
            let W::F32(v) = w else { panic!("fixture weights are f32") };
            assert!(crate::gpu::q4_register(v, rows, cols), "4-bit copy refused");
        }
        let lens = [130usize, 100];
        let total: usize = lens.iter().sum();
        let x: Vec<f32> = (0..total).flat_map(|t| basis(hidden, 3000 + t as u64)).collect();
        let r0 = crate::gpu::gdn_layer_runs();
        let mut dev = LayerCache::default();
        let mut got = Vec::new();
        let mut at = 0;
        for &n in &lens {
            got.extend(g.forward(&c, &mut dev, &x[at * hidden..(at + n) * hidden], n));
            at += n;
        }
        assert_eq!(crate::gpu::gdn_layer_runs() - r0, lens.len() as u64, "the device layer did not run");
        let mut host = LayerCache::default();
        let mut want = Vec::new();
        for t in 0..total {
            want.extend(g.forward(&c, &mut host, &x[t * hidden..(t + 1) * hidden], 1));
        }
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst <= 5e-3 * scale, "outputs differ by {worst} (scale {scale})");
        let sscale = host.state.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
        let sworst = dev.state.iter().zip(&host.state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(sworst <= 5e-3 * sscale, "states differ by {sworst} (scale {sscale})");
        // The conv history is the last pre-conv projection rows, which the
        // device computes from fp16 inputs and the one-row path does not.
        let cscale = host.conv.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
        let cworst = dev.conv.iter().zip(&host.conv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(dev.conv.len(), host.conv.len(), "conv history length");
        assert!(cworst <= 5e-3 * cscale, "conv history differs by {cworst} (scale {cscale})");
    }

    /// Sub-batches only move the state through the host between launches, an
    /// exact copy, so cutting a batch into pieces must change nothing at all.
    #[test]
    fn device_gdn_sub_batches_are_exact() {
        if !crate::gpu::init() {
            return;
        }
        let (nkh, dk, nvh, dv, taps) = (2usize, 128usize, 4usize, 128usize, 4usize);
        let cd = 2 * nkh * dk + nvh * dv;
        let n = 150;
        let mixed = basis(n * cd, 41);
        let hist = basis((taps - 1) * cd, 43);
        let conv = basis(cd * taps, 47);
        let z = basis(n * nvh * dv, 53);
        let (b, a) = (basis(n * nvh, 59), basis(n * nvh, 61));
        let (a_log, dt_bias, norm) = (basis(nvh, 67), basis(nvh, 71), basis(dv, 73));
        let run = |sub: usize| {
            let mut zo = z.clone();
            let mut state = basis(nvh * dk * dv, 79);
            let ok = crate::gpu::gdn_prefill_with(
                &mixed, &hist, &conv, &mut zo, &b, &a, &a_log, &dt_bias, &norm, &mut state, n, cd,
                taps, nkh, nvh, dk, dv, 1e-6, sub,
            );
            assert!(ok, "device gdn refused: {}", crate::gpu::last_error());
            (zo, state)
        };
        // The recurrent kernel carries nothing across a cut but the state,
        // so cutting is exact; the chunked kernel's chunks start at the cut,
        // so it agrees to float rounding of a different summation order.
        std::env::set_var("WEAVER_GDN_CHUNK", "0");
        let whole = run(1000);
        let cut = run(37);
        assert_eq!(whole.0, cut.0, "outputs");
        assert_eq!(whole.1, cut.1, "state");
        std::env::remove_var("WEAVER_GDN_CHUNK");
        let (cw, cc) = (run(1000), run(37));
        let rel = |x: &[f32], y: &[f32]| {
            let sc = y.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / sc
        };
        assert!(rel(&cw.0, &cc.0) < 1e-5, "chunked outputs across a cut: {}", rel(&cw.0, &cc.0));
        assert!(rel(&cw.1, &cc.1) < 1e-5, "chunked state across a cut: {}", rel(&cw.1, &cc.1));
    }

    /// The chunkwise-parallel scan against the token-sequential kernel on the
    /// same inputs at the 35B/9B head shape, a length that is not a multiple of
    /// the chunk and crosses a workspace segment, and a nonzero starting state.
    /// Prints the worst relative error of the outputs and of the state.
    #[test]
    fn gdn_chunked_scan_matches_the_recurrent_kernel() {
        if !crate::gpu::init() {
            return;
        }
        let (nkh, dk, nvh, dv, taps) = (4usize, 128usize, 8usize, 128usize, 4usize);
        let cd = 2 * nkh * dk + nvh * dv;
        let n = 2500;
        let mixed = basis(n * cd, 141);
        let hist = basis((taps - 1) * cd, 143);
        let conv = basis(cd * taps, 147);
        let z = basis(n * nvh * dv, 153);
        let (b, a) = (basis(n * nvh, 159), basis(n * nvh, 161));
        let (a_log, dt_bias, norm) = (basis(nvh, 167), basis(nvh, 171), basis(dv, 173));
        let run = |chunk: bool| {
            if chunk {
                std::env::remove_var("WEAVER_GDN_CHUNK");
            } else {
                std::env::set_var("WEAVER_GDN_CHUNK", "0");
            }
            let mut zo = z.clone();
            let mut state = basis(nvh * dk * dv, 179);
            let ok = crate::gpu::gdn_prefill_with(
                &mixed, &hist, &conv, &mut zo, &b, &a, &a_log, &dt_bias, &norm, &mut state, n, cd,
                taps, nkh, nvh, dk, dv, 1e-6, 2500,
            );
            std::env::remove_var("WEAVER_GDN_CHUNK");
            assert!(ok, "device gdn refused: {}", crate::gpu::last_error());
            (zo, state)
        };
        let (rec, chk) = (run(false), run(true));
        let rel = |x: &[f32], y: &[f32]| {
            let sc = y.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / sc
        };
        let (eo, es) = (rel(&chk.0, &rec.0), rel(&chk.1, &rec.1));
        eprintln!("GDNCHUNK n {n}: max rel err outputs {eo:.3e} state {es:.3e}");
        assert!(eo < 1e-4 && es < 1e-4, "chunked scan drifted: outputs {eo}, state {es}");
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
