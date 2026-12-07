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

/// `n` rows of `x` (`n x cols`) through `w` (`rows x cols`): `n x rows`.
pub(crate) fn mm(w: &crate::math::W, rows: usize, cols: usize, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * rows];
    crate::math::matmul_w(w, rows, cols, x, n, None, &mut out);
    out
}

/// A short convolution's weights: the static taps, and for dynamic taps the
/// projection that generates each row's per-head coefficients.
pub struct ConvW {
    /// Static: `[C x W]` (conv1d order). Dynamic: the static part `[W x C]`.
    pub taps: Vec<f32>,
    /// Dynamic taps: `(proj [heads*W x hidden], heads)`.
    pub dynamic: Option<(crate::math::W, usize)>,
    pub channels: usize,
}

impl ConvW {
    pub(crate) fn as_taps(&self) -> super::conv::Taps<'_> {
        match &self.dynamic {
            None => super::conv::Taps::Static(&self.taps),
            Some((_, heads)) => super::conv::Taps::Dynamic { static_w: &self.taps, heads: *heads },
        }
    }

    /// `n` rows through the convolution, advancing `hist`; `gen_in` (`n x
    /// hidden`) generates the dynamic taps.
    pub(crate) fn step_rows(&self, x: &[f32], hist: &mut [f32], width: usize, gen_in: Option<&[f32]>, hidden: usize, n: usize) -> Vec<f32> {
        let gen = self.dynamic.as_ref().map(|(p, heads)| mm(p, heads * width, hidden, gen_in.expect("dynamic taps need their input"), n));
        super::conv::step_rows(self.as_taps(), self.channels, x, hist, width, gen.as_deref(), n)
    }
}

/// Inkling's attention block: projections for queries, keys, values, the
/// relative vectors, the output gate and the sink logits; K/V convolutions;
/// clips and scales; attention over a [`KvRing`]; sigmoid gate; output.
pub struct RelAttn {
    pub wq: crate::math::W,
    pub wk: crate::math::W,
    pub wv: crate::math::W,
    pub wr: crate::math::W,
    pub wg: crate::math::W,
    pub ws: crate::math::W,
    pub wo: crate::math::W,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub hidden: usize,
    /// `[d_rel x extent]`
    pub table: Vec<f32>,
    pub extent: usize,
    /// The sliding window of a local layer; `None` attends to everything held.
    pub window: Option<usize>,
    pub qscale: Vec<f32>,
    pub rscale: Vec<f32>,
    pub kconv: ConvW,
    pub vconv: ConvW,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub value_norm: bool,
    pub eps: f32,
    /// The table on the card (0 until uploaded).
    pub table_dev: std::sync::atomic::AtomicU64,
}

impl RelAttn {
    pub fn n_params(&self) -> u64 {
        let w = |w: &crate::math::W| w.len() as u64;
        let c = |c: &ConvW| c.taps.len() as u64 + c.dynamic.as_ref().map_or(0, |(p, _)| p.len() as u64);
        w(&self.wq) + w(&self.wk) + w(&self.wv) + w(&self.wr) + w(&self.wg) + w(&self.ws) + w(&self.wo)
            + (self.table.len() + self.qscale.len() + self.rscale.len()) as u64
            + c(&self.kconv)
            + c(&self.vconv)
    }

    fn table_on_card(&self) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        let t = self.table_dev.load(Relaxed);
        if t != 0 {
            return t;
        }
        let bytes: Vec<u8> = self.table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let Some(p) = crate::gpu::alloc(bytes.len()) else { return 0 };
        if !crate::gpu::copy_in(p, &bytes) {
            crate::gpu::free_ptr(p);
            return 0;
        }
        self.table_dev.store(p, Relaxed);
        p
    }

    /// `n` rows at positions `p0..`: queries from `xq`, keys from `xk`, values
    /// from `xv` (the same rows on a local layer). Appends the rows' keys and
    /// values to `ring` (on the card when `card` and the card holds it) and
    /// advances the K/V convolution histories.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, ring: &mut KvRing, k_hist: &mut [f32], v_hist: &mut [f32], xq: &[f32], xk: &[f32], xv: &[f32], p0: usize, n: usize, width: usize, card: bool) -> Vec<f32> {
        let (h, kvh, hd, dr, d) = (self.heads, self.kv_heads, self.head_dim, self.d_rel, self.hidden);
        let kv = kvh * hd;
        let mut q = mm(&self.wq, h * hd, d, xq, n);
        let k_raw = mm(&self.wk, kv, d, xk, n);
        let v_raw = mm(&self.wv, kv, d, xv, n);
        let mut r = mm(&self.wr, h * dr, d, xq, n);
        let gate = mm(&self.wg, h * hd, d, xq, n);
        let sink = mm(&self.ws, h, d, xq, n);
        let mut k = self.kconv.step_rows(&k_raw, k_hist, width, Some(xk), d, n);
        let mut v = self.vconv.step_rows(&v_raw, v_hist, width, Some(xv), d, n);
        for t in 0..n {
            let tau = if self.window.is_some() { 1.0 } else { log_tau(p0 + t, self.log_alpha, self.log_floor) };
            for hh in 0..h {
                let o = t * h * hd + hh * hd;
                l2clip(&mut q[o..o + hd], Some(&self.qscale[hh * hd..(hh + 1) * hd]), self.qk_clip, tau);
                let o = t * h * dr + hh * dr;
                l2clip(&mut r[o..o + dr], Some(&self.rscale[hh * dr..(hh + 1) * dr]), self.rel_clip, tau);
            }
            for kh in 0..kvh {
                let o = t * kv + kh * hd;
                l2clip(&mut k[o..o + hd], None, self.qk_clip, 1.0);
                if self.value_norm {
                    let nv = crate::math::rms(&v[o..o + hd], None, self.eps);
                    v[o..o + hd].copy_from_slice(&nv);
                }
            }
        }
        let on_dev = card && ring.device(kv);
        let mut ctx = vec![0.0f32; n * h * hd];
        // Sub-chunks of at most `ATTN_ROWS`: append their keys, then attend. A
        // window ring carries that much slack beyond the window.
        let rows = crate::loopedtrans::ATTN_ROWS;
        let mut t0 = 0;
        while t0 < n {
            let m = rows.min(n - t0);
            let (qs, rs, ss) = (&q[t0 * h * hd..(t0 + m) * h * hd], &r[t0 * h * dr..(t0 + m) * h * dr], &sink[t0 * h..(t0 + m) * h]);
            let out = &mut ctx[t0 * h * hd..(t0 + m) * h * hd];
            let mut done = false;
            if on_dev && ring.push_device(&k[t0 * kv..(t0 + m) * kv], &v[t0 * kv..(t0 + m) * kv], kv, m) {
                let table = self.table_on_card();
                let geom = [h, kvh, hd, dr, self.extent, self.window.unwrap_or(0), ring.cap, p0 + t0, ring.first_kept(), ring.kvq as usize];
                done = table != 0 && crate::gpu::loop_attn(qs, rs, ss, ring.dev_k, ring.dev_v, table, m, geom, (hd as f32).powf(-0.5), out);
                assert!(done, "device attention failed (rc {}): {}", crate::gpu::loop_attn_rc(), crate::gpu::last_error());
            }
            if !done {
                for t in t0..t0 + m {
                    ring.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
                }
                out.copy_from_slice(&attend_host(self.window, &self.table, self.extent, dr, ring, qs, rs, ss, p0 + t0, m, (h, kvh, hd)));
            }
            t0 += m;
        }
        for (x, g) in ctx.iter_mut().zip(&gate) {
            *x *= crate::math::sigmoid(*g);
        }
        mm(&self.wo, d, h * hd, &ctx, n)
    }
}

impl Drop for RelAttn {
    fn drop(&mut self) {
        crate::gpu::free_ptr(self.table_dev.load(std::sync::atomic::Ordering::Relaxed));
    }
}
