//! Attention with a learned relative-position bias and sinks (Inkling's).
//!
//! Per head: `softmax(q.k / sqrt(hd) + r . table[:, dist])` over the visible
//! keys plus one sink logit whose value is zero; `dist < extent` only. Queries
//! and the relative vectors are L2-clipped after a per-channel scale and then
//! multiplied by `tau` (log-length scaling on full layers, 1 on window
//! layers); keys are clipped too. The keys and values live in a
//! [`KvRing`](crate::attn::ring::KvRing).
//!
//! This is the host reference; the card runs `loop_attn` / `ink_attn` (the
//! streaming decode kernel on packed rings) over the same arithmetic.

use crate::attn::ring::KvRing;
use crate::math::dot;

/// The log-length query scale of a full layer at position `pos`:
/// `1 + alpha * ln(max(1, (pos + 1) / floor))`.
pub(crate) fn log_tau(pos: usize, alpha: f32, floor: f32) -> f32 {
    1.0 + alpha * (((pos as f32 + 1.0) / floor).max(1.0)).ln()
}

/// Clip a head vector to L2 norm `thr` (after an optional per-channel scale),
/// then multiply by `tau`.
pub(crate) fn l2clip(x: &mut [f32], scale: Option<&[f32]>, thr: f32, tau: f32) {
    if let Some(s) = scale {
        for (v, s) in x.iter_mut().zip(s) {
            *v *= s;
        }
    }
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (thr / (n + 1e-6)).min(1.0) * tau;
    for v in x.iter_mut() {
        *v *= f;
    }
}


/// Host attention for `n` rows at positions `p0..p0+n` over the ring
/// (which already holds them): GQA, relative bias over `rel_extent`, a sink
/// logit with a zero value, and the window on local layers. Split over
/// (row, head) pairs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_host(window: Option<usize>, table: &[f32], ext: usize, dr: usize, app: &KvRing, q: &[f32], r: &[f32], sink: &[f32], p0: usize, n: usize, geom: (usize, usize, usize)) -> Vec<f32> {
    let (h, kvh, hd) = geom;
    let kv = kvh * hd;
    let g = h / kvh;
    let scale = (hd as f32).powf(-0.5);
    let held = app.len(kv);
    let first_kept = app.pushed - held;
    let mut ctx = vec![0.0f32; n * h * hd];
    let work = n * h;
    let nt = std::thread::available_parallelism().map_or(4, |c| c.get()).min(work).max(1);
    let per = work.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, part) in ctx.chunks_mut(per * hd).enumerate() {
            s.spawn(move || {
                let mut scores = Vec::new();
                for (k, out) in part.chunks_mut(hd).enumerate() {
                    let job = ci * per + k;
                    let (t, hh) = (job / h, job % h);
                    let pos = p0 + t;
                    let lo = window.map_or(0, |w| (pos + 1).saturating_sub(w)).max(first_kept);
                    let kh = hh / g;
                    let qh = &q[t * h * hd + hh * hd..t * h * hd + (hh + 1) * hd];
                    let rh = &r[t * h * dr + hh * dr..t * h * dr + (hh + 1) * dr];
                    let sk = sink[t * h + hh];
                    scores.clear();
                    let mut best = sk;
                    for p in lo..=pos {
                        let row = app.row(p, kv);
                        let mut v_ = dot(qh, &app.k[row + kh * hd..row + (kh + 1) * hd]) * scale;
                        let dist = pos - p;
                        if dist < ext {
                            let mut b = 0.0f32;
                            for (ri, rv) in rh.iter().enumerate() {
                                b += rv * table[ri * ext + dist];
                            }
                            v_ += b;
                        }
                        best = best.max(v_);
                        scores.push(v_);
                    }
                    let mut sum = (sk - best).exp();
                    for sc in scores.iter_mut() {
                        *sc = (*sc - best).exp();
                        sum += *sc;
                    }
                    for (j, w) in scores.iter().enumerate() {
                        let row = app.row(lo + j, kv);
                        let vr = &app.v[row + kh * hd..row + (kh + 1) * hd];
                        let w = w / sum;
                        for (o, x) in out.iter_mut().zip(vr) {
                            *o += w * x;
                        }
                    }
                }
            });
        }
    });
    ctx
}
