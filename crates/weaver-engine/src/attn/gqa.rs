//! Grouped-query attention: the common case.
//!
//! Most families project their queries into more heads than their keys and
//! values, and the queries of one group share a single KV head. The scan is
//! therefore organised *by KV head*: each key and value is read once per group
//! instead of once per query head, which on a 16-head-over-2-KV-head model cut
//! the redundant cache traffic from 640 MiB per token to a tenth of that.
//!
//! Reordering touches no arithmetic — every head still dots the same key in the
//! same order and accumulates over positions in the same order — so the grouped
//! sweep is bit-identical to the per-head one, and the test that says so is
//! the one that keeps it that way.
//!
//! The same structure is what makes a *narrow* cache cheap to read. A narrow
//! cache is widened one row at a time into a scratch buffer, and a row is
//! shared by the `group` query heads of its KV head, so the conversion is paid
//! once per row and amortized over the group — eight times over on the 30B.
//!
//! The scan has two implementations: the host loop below, and the device kernel
//! in [`crate::gpu`]. The host loop is the reference; the device path is
//! checked against it. The device path copies K and V to the card as `f32`, so
//! it is only available to a wide cache.

use crate::cfg::ArchConfig;
use crate::math::{self, W};

#[cfg(test)]
use super::cache::F32Rows;
use super::cache::{KvRows, LayerCache};

pub struct Gqa {
    /// `[q_dim x hidden]` row-major, the HF `nn.Linear` layout.
    pub q: W,
    pub q_b: Option<Vec<f32>>,
    pub k: W,
    pub k_b: Option<Vec<f32>>,
    pub v: W,
    pub v_b: Option<Vec<f32>>,
    pub o: W,
    /// Optional QK-norm (Qwen3, OLMoE). Either per-head (`head_dim`) or over the
    /// whole projection — the size tells us which, so no config flag is needed.
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// The sparse-attention selector (Qwen4): past its exact range, a row
    /// attends only to the positions it selects.
    pub indexer: Option<Box<crate::blocks::qsa::QsaWeights>>,
}

/// Apply a QK-norm weight that may be sized per head or over the whole
/// projection. The size tells us which, so no config flag is needed.
fn apply_head_norm(x: &mut [f32], w: &[f32], n_heads: usize, hd: usize, eps: f32) {
    if w.len() == hd {
        for h in 0..n_heads {
            math::rmsnorm_head(&mut x[h * hd..(h + 1) * hd], w, eps);
        }
    } else {
        // Sized to the full projection: OLMoE's q_norm is [n_heads*head_dim].
        math::rmsnorm(x, w, eps);
    }
}

/// One query row of the GQA scan: for every KV head, score this row's group of
/// queries against the `len` cached keys, softmax, and accumulate the values.
///
/// `scores` is stride-`len` scratch owned by the caller, so a thread can reuse one
/// buffer across all of its rows and two threads never touch the same memory. The
/// summation order is fixed by this function, which is what keeps a threaded scan
/// bit-identical to a sequential one.
///
/// The keys and the values come in through [`KvRows`], so the same arithmetic
/// reads a wide cache and a narrow one. A narrow cache is widened one *row* at
/// a time into `k_scratch` / `v_scratch`, and a row is shared by the `group`
/// query heads of its KV head: the conversion is paid once per row and
/// amortized over the group. At `f32` the reader hands the row over as it is
/// and the arithmetic is untouched — the same dots, in the same order, over the
/// same values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_rows<KR: KvRows, VR: KvRows>(
    q_row: &[f32],
    out_row: &mut [f32],
    k: &KR,
    v: &VR,
    len: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    inv: f32,
    scores: &mut [f32],
    acc: &mut [f32],
    k_scratch: &mut [f32],
    v_scratch: &mut [f32],
) {
    for kvh in 0..nkv {
        let h0 = kvh * group;
        for t in 0..len {
            let off = (t * nkv + kvh) * hd;
            let kt = k.row(off, hd, k_scratch);
            for i in 0..group {
                let h = h0 + i;
                let qh = &q_row[h * stride..h * stride + hd];
                scores[i * len + t] = math::dot(qh, kt) * inv;
            }
        }
        for i in 0..group {
            math::softmax_inplace(&mut scores[i * len..i * len + len]);
        }
        acc[..group * hd].fill(0.0);
        for t in 0..len {
            let off = (t * nkv + kvh) * hd;
            let vt = v.row(off, hd, v_scratch);
            for i in 0..group {
                let w = scores[i * len + t];
                math::axpy(w, &vt[..hd], &mut acc[i * hd..(i + 1) * hd]);
            }
        }
        for i in 0..group {
            let h = h0 + i;
            let dst = &mut out_row[h * hd..(h + 1) * hd];
            dst.copy_from_slice(&acc[i * hd..(i + 1) * hd]);
            if gated {
                let gt = &q_row[h * stride + hd..h * stride + 2 * hd];
                for d in 0..hd {
                    dst[d] *= math::sigmoid(gt[d]);
                }
            }
        }
    }
}

/// The `f32` scan, for the device-parity test and for the paths that hand the
/// scan plain slices.
///
/// It is [`scan_rows`] with two wide readers and no scratch: the same dots, in
/// the same order, over the same values.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn scan_row(
    q_row: &[f32],
    out_row: &mut [f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    inv: f32,
    scores: &mut [f32],
    acc: &mut [f32],
) {
    let kr = F32Rows::new(k);
    let vr = F32Rows::new(v);
    let mut ks: [f32; 0] = [];
    let mut vs: [f32; 0] = [];
    scan_rows(
        q_row, out_row, &kr, &vr, len, nkv, group, hd, stride, gated, inv, scores, acc,
        &mut ks, &mut vs,
    );
}

impl Gqa {
    /// The device-resident form of [`Gqa::forward`] for a prefill batch, or
    /// `None` (nothing touched) when it does not apply or the card declines.
    fn forward_device(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Option<Vec<f32>> {
        self.forward_device_io(cfg, cache, x, n, None)
    }

    /// The device-resident form over the residual stream: rows from `x_dev`,
    /// the output added into `r_dev`. `false`, nothing touched, if it declines.
    pub(super) fn forward_rs(&self, cfg: &ArchConfig, cache: &mut LayerCache, n: usize, x_dev: u64, r_dev: u64) -> bool {
        // The selector needs each row's input on the host (its keys are state).
        if self.indexer.is_some() {
            return false;
        }
        let io = crate::gpu::RsIo { x: x_dev, r: r_dev, gates: None };
        self.forward_device_io(cfg, cache, &[], n, Some(&io)).is_some()
    }

    fn forward_device_io(
        &self,
        cfg: &ArchConfig,
        cache: &mut LayerCache,
        x: &[f32],
        n: usize,
        io: Option<&crate::gpu::RsIo>,
    ) -> Option<Vec<f32>> {
        if n < crate::gpu::prefill_min_rows() || crate::calib::capture(|_| true).is_some() {
            return None;
        }
        if self.q_b.is_some() || self.k_b.is_some() || self.v_b.is_some() {
            return None;
        }
        let (hidden, nh, nkv, hd) = (cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
        let (qw, kd, qd) = (nh * stride, nkv * hd, nh * hd);
        let per_head = |w: &Option<Vec<f32>>| w.as_ref().is_none_or(|v| v.len() == hd);
        if !per_head(&self.q_norm) || !per_head(&self.k_norm) {
            return None;
        }
        let w = [
            crate::gpu::q4_device_of(&self.q, qw, hidden)?,
            crate::gpu::q4_device_of(&self.k, kd, hidden)?,
            crate::gpu::q4_device_of(&self.v, kd, hidden)?,
            crate::gpu::q4_device_of(&self.o, hidden, qd)?,
        ];
        // The rotation angles, row by row, exactly as `rope_inplace_yarn`
        // computes them.
        let rd = cfg.rotary_dim.min(hd);
        let half = rd / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| match cfg.rope_scaling.as_ref() {
                Some(y) => y.inv_freq(i, rd, cfg.rope_theta),
                None => cfg.rope_theta.powf(-2.0 * i as f32 / rd as f32),
            })
            .collect();
        let base = cache.len;
        let mut cs = vec![0.0f32; n * 2 * half];
        for r in 0..n {
            let pos = (base + r) as f32;
            let row = &mut cs[r * 2 * half..(r + 1) * 2 * half];
            for i in 0..half {
                let (sn, c) = (pos * inv[i]).sin_cos();
                row[i] = c;
                row[half + i] = sn;
            }
        }
        let inv_scale = cfg.rope_attn_factor() / (hd as f32).sqrt();
        // With device I/O the result goes into the residual stream instead.
        let mut res = if io.is_some() { Vec::new() } else { vec![0.0f32; n * hidden] };
        let mut stable = cache.stable;
        let tp = std::time::Instant::now();
        let ok = crate::gpu::gqa_layer_prefill(
            x,
            n,
            hidden,
            w,
            self.q_norm.as_deref(),
            self.k_norm.as_deref(),
            nh,
            nkv,
            hd,
            stride,
            &cs,
            half,
            cfg.rms_eps,
            self as *const Gqa as usize,
            cache.epoch,
            &mut cache.k,
            &mut cache.v,
            base,
            &mut stable,
            inv_scale,
            cfg.attn_output_gate,
            &mut res,
            io,
        );
        if !ok {
            return None;
        }
        crate::pftrace::add(4, tp);
        cache.len = base + n;
        cache.stable = stable;
        Some(res)
    }

    pub(super) fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        let hidden = cfg.hidden;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let qd = nh * hd;
        let kd = nkv * hd;

        // Qwen3.5's full-attention layers write `[q (head_dim), gate (head_dim)]`
        // per head in one projection, so the row is twice as wide and the halves
        // are interleaved by head rather than split down the middle.
        let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
        let qw = nh * stride;
        let rd = cfg.rotary_dim.min(hd);

        // The selector sees every row (its pooled keys are sequence state);
        // rows past its exact range get the positions they may read.
        let base0 = cache.len;
        let sels: Vec<Option<Vec<usize>>> = match (&self.indexer, cfg.qsa_spec()) {
            (Some(w), Some(spec)) => (0..n)
                .map(|r| crate::blocks::qsa::update(&spec, w, &mut cache.qsa, &x[r * hidden..(r + 1) * hidden], base0 + r))
                .collect(),
            _ => Vec::new(),
        };
        let sparse = sels.iter().any(|s| s.is_some());

        // A prefill-sized batch, outside calibration, with all four projections
        // at 4 bits on the card and no biases: the whole layer runs there.
        if !sparse {
            if let Some(res) = self.forward_device(cfg, cache, x, n) {
                return res;
            }
        }

        let mut q = vec![0.0f32; n * qw];
        let mut k = vec![0.0f32; n * kd];
        let mut v = vec![0.0f32; n * kd];
        let tp = std::time::Instant::now();
        math::matmul_w(&self.q, qw, hidden, x, n, self.q_b.as_deref(), &mut q);
        math::matmul_w(&self.k, kd, hidden, x, n, self.k_b.as_deref(), &mut k);
        math::matmul_w(&self.v, kd, hidden, x, n, self.v_b.as_deref(), &mut v);

        let base = cache.len;
        // A prefill-sized batch appends its K/V through the device mirror below,
        // in one go, instead of row by row here.
        let dev_pf = n >= crate::gpu::prefill_min_rows();
        for r in 0..n {
            let pos = base + r;
            let qr = &mut q[r * qw..(r + 1) * qw];
            if let Some(w) = &self.q_norm {
                if w.len() == hd {
                    for h in 0..nh {
                        math::rmsnorm_head(&mut qr[h * stride..h * stride + hd], w, cfg.rms_eps);
                    }
                } else {
                    // OLMoE sizes q_norm to the whole projection, not per head.
                    math::rmsnorm(&mut qr[..qd], w, cfg.rms_eps);
                }
            }
            for h in 0..nh {
                math::rope_inplace_yarn(
                    &mut qr[h * stride..h * stride + hd], 1, hd, rd, pos,
                    cfg.rope_theta, cfg.rope_scaling.as_ref(),
                );
            }

            let kr = &mut k[r * kd..(r + 1) * kd];
            if let Some(w) = &self.k_norm {
                apply_head_norm(kr, w, nkv, hd, cfg.rms_eps);
            }
            math::rope_inplace_yarn(
                kr, nkv, hd, rd, pos, cfg.rope_theta, cfg.rope_scaling.as_ref(),
            );

            if dev_pf {
                continue;
            }
            if cache.k.width().rotates_keys() {
                // 8-bit keys are stored Hadamard-rotated per 32-dim block (see
                // `cache::hadamard32`); the query is rotated to match below.
                let mut kq = kr.to_vec();
                super::cache::rotate_k_i8(&mut kq);
                cache.k.extend_f32(&kq);
            } else {
                cache.k.extend_f32(kr);
            }
            cache.v.extend_f32(&v[r * kd..(r + 1) * kd]);
        }
        let key = self as *const Gqa as usize;
        // The device append writes the mirror and the host buffers with the same
        // bits `extend_f32` would; if the card declines, append here instead.
        let appended = dev_pf
            && crate::gpu::kv_append_rows(
                key, cache.epoch, &k, &v, n, nkv, hd, &mut cache.k, &mut cache.v, base, cache.stable,
            );
        if dev_pf && !appended {
            for r in 0..n {
                let kr = &k[r * kd..(r + 1) * kd];
                if cache.k.width().rotates_keys() {
                    let mut kq = kr.to_vec();
                    super::cache::rotate_k_i8(&mut kq);
                    cache.k.extend_f32(&kq);
                } else {
                    cache.k.extend_f32(kr);
                }
                cache.v.extend_f32(&v[r * kd..(r + 1) * kd]);
            }
        }
        cache.len = base + n;
        if appended {
            cache.stable = base + n;
        }
        if cache.k.width().rotates_keys() {
            super::cache::rotate_q_i8(&mut q, n, nh, stride, hd);
        }

        let inv = cfg.rope_attn_factor() / (hd as f32).sqrt();
        let group = nh / nkv;
        let gated = cfg.attn_output_gate;
        let mut out = vec![0.0f32; n * qd];
        // Scores for one KV head's whole query group, `[group][pos+1]`.
        //
        // The loop is over KV heads, not query heads, so each position's K and V
        // are loaded once per group instead of once per query head. On this model
        // that is 16 query heads over 2 KV heads: the per-head version read the
        // same 512-float key 8 times, which at a 2048-token context is 640 MiB of
        // redundant cache traffic per token (10 full-attention layers) — a real
        // share of the 62 ms attention stage, though the dots are the majority.
        // Reordering touches no arithmetic: every head still dots the same key in
        // the same order and accumulates over `t` in the same order, so results
        // are bit-identical to the per-head version.
        //
        // Rows are independent — row `r` reads `t <= base + r` and writes only its
        // own `out` slice — so the scan splits across threads by row, the way
        // `math::matvec` does. Cost is linear in the row's position, so the rows
        // go out as contiguous ranges balanced on total positions rather than as
        // equal counts: equal counts leave the first thread idle and the last one
        // with twice the work. `scan_row` is the only copy of the arithmetic, so
        // both paths run the same code and stay bit-identical.
        // One row at long context is the case the host scan cannot do: O(context)
        // on one thread is ~290 ms/token at 16k. Past `ATTN_GPU_MIN` the row goes
        // to the card, where the KV already lives and the work is bandwidth-bound;
        // `gpu::attn_decode` appends to its per-layer mirror and returns false if
        // anything does not line up, so this falls back to the scan rather than
        // failing.
        //
        // The device mirror holds the cache at its own width (f32, f16, bf16
        // or 8-bit codes plus scales), so every width decodes on the card: a
        // 128k context is 5.0 GiB of f32 KV on the 35B and 1.33 GiB at 8 bits.
        let on_device = n == 1
            && cache.len >= super::cache::ATTN_GPU_MIN
            && crate::gpu::attn_decode(
                self as *const Gqa as usize,
                cache.epoch,
                &q[..qw],
                &cache.k,
                &cache.v,
                cache.len,
                cache.stable,
                nkv,
                group,
                hd,
                stride,
                gated,
                inv,
                &mut out,
            );
        if n == 1 && cache.len >= super::cache::ATTN_GPU_MIN {
            // The mirror was brought in step with every position (or dropped
            // its tail and will re-copy): nothing below `len` is stale now.
            cache.stable = cache.len;
        }
        // A prefill reads the mirror it just appended to, in place, at the
        // cache's width; without one it streams the host cache through the
        // card (not at 8 bits); without that, the host scan below.
        let on_device = on_device
            || (appended
                && crate::gpu::kv_view(key, cache.epoch, cache.len).is_some_and(|view| {
                    crate::gpu::attn_prefill_mirror(
                        &q, n, base, &view, nh, nkv, hd, stride, gated, inv, &mut out,
                    )
                }))
            || (dev_pf
                && crate::gpu::attn_prefill(
                    &q, n, base, &cache.k, &cache.v, nh, nkv, hd, stride, gated, inv, &mut out,
                ));
        let max_len = cache.len;
        let pairs: u64 = (0..n as u64).map(|r| base as u64 + r + 1).sum();
        let threads = crate::par::threads().min(n);
        let ranges = if threads > 1 && pairs >= crate::par::SCAN_MIN {
            crate::par::split_by_cost(n, threads, |r| base as u64 + r as u64 + 1)
        } else {
            vec![(0, n)]
        };
        if !on_device {
            let mut rows: Vec<&mut [f32]> = out.chunks_mut(qd).collect();
            let k = cache.k.reader();
            let v = cache.v.reader();
            let qs: &[f32] = &q;
            // A wide cache hands its rows over as they are and needs no scratch;
            // a narrow one widens a row at a time, and the scratch is that row.
            let scratch_len = if k.is_narrow() { hd } else { 0 };
            if ranges.len() <= 1 {
                let mut scores = vec![0.0f32; group * max_len];
                let mut acc = vec![0.0f32; group * hd];
                let mut ks = vec![0.0f32; scratch_len];
                let mut vs = vec![0.0f32; scratch_len];
                for (r, row) in rows.iter_mut().enumerate() {
                    scan_rows(
                        &qs[r * qw..(r + 1) * qw], row, &k, &v, base + r + 1, nkv, group, hd,
                        stride, gated, inv, &mut scores, &mut acc, &mut ks, &mut vs,
                    );
                }
            } else {
                std::thread::scope(|s| {
                    let mut tail: &mut [&mut [f32]] = &mut rows[..];
                    for (start, end) in ranges {
                        let (mine, rest) = tail.split_at_mut(end - start);
                        tail = rest;
                        s.spawn(move || {
                            let mut scores = vec![0.0f32; group * max_len];
                            let mut acc = vec![0.0f32; group * hd];
                            let mut ks = vec![0.0f32; scratch_len];
                            let mut vs = vec![0.0f32; scratch_len];
                            for (i, row) in mine.iter_mut().enumerate() {
                                let r = start + i;
                                scan_rows(
                                    &qs[r * qw..(r + 1) * qw], row, &k, &v, base + r + 1, nkv,
                                    group, hd, stride, gated, inv, &mut scores, &mut acc,
                                    &mut ks, &mut vs,
                                );
                            }
                        });
                    }
                });
            }
        }

        // Rows past the selector's exact range: attention over the selected
        // positions only, gathered (widened to f32) from the cache.
        if sparse {
            let k = cache.k.reader();
            let v = cache.v.reader();
            let (mut ksc, mut vsc) = (vec![0.0f32; kd], vec![0.0f32; kd]);
            for (r, sel) in sels.iter().enumerate() {
                let Some(sel) = sel else { continue };
                let mut kg = Vec::with_capacity(sel.len() * kd);
                let mut vg = Vec::with_capacity(sel.len() * kd);
                for &t in sel {
                    kg.extend_from_slice(k.row(t * kd, kd, &mut ksc));
                    vg.extend_from_slice(v.row(t * kd, kd, &mut vsc));
                }
                let (kr, vr) = (super::cache::F32Rows { data: &kg }, super::cache::F32Rows { data: &vg });
                let mut scores = vec![0.0f32; group * sel.len()];
                let mut acc = vec![0.0f32; group * hd];
                let (mut ks, mut vs) = (Vec::new(), Vec::new());
                scan_rows(
                    &q[r * qw..(r + 1) * qw], &mut out[r * qd..(r + 1) * qd], &kr, &vr, sel.len(), nkv, group, hd,
                    stride, gated, inv, &mut scores, &mut acc, &mut ks, &mut vs,
                );
            }
        }

        // The attention's own output: the input of `o_proj`, and one of the
        // five things a calibration pass collects.
        crate::pftrace::add(4, tp);
        let tp = std::time::Instant::now();
        crate::calib::capture(|s| s.attn_out(&out, n));

        let mut res = vec![0.0f32; n * hidden];
        math::matmul_w(&self.o, hidden, qd, &out, n, None, &mut res);
        crate::pftrace::add(5, tp);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::cache::KvReader;
    use crate::attn::fixtures::{basis, cfg, wb};
    use crate::math::W;
    use crate::attn::{Attn, KvBuf, KvWidth, LayerCache};

    #[test]
    fn gqa_causal_mask_keeps_earlier_logits_identical() {
        let c = cfg();
        // hidden 8, 2 heads x head_dim 4 => q/o are [8 x 8], k/v are [4 x 8].
        let g = Attn::Gqa(Gqa {
            q: wb(64, 1),
            q_b: None,
            k: wb(32, 2),
            k_b: None,
            v: wb(32, 3),
            v_b: None,
            o: wb(64, 4),
            q_norm: None,
            k_norm: None,
            indexer: None,
        });
        let x = basis(8 * 3, 5);
        let mut cache = LayerCache::default();
        let a = g.forward(&c, &mut cache, &x, 3);
        // Recompute only the first two positions in a fresh cache: the rows must
        // be byte-identical, because position i cannot see position i+1.
        let mut cache2 = LayerCache::default();
        let b = g.forward(&c, &mut cache2, &x[..16], 2);
        for i in 0..16 {
            assert!((a[i] - b[i]).abs() < 1e-6, "row 0/1 dim {i}: {} vs {}", a[i], b[i]);
        }
    }

    /// The grouped KV sweep is a reorder of the per-head loop, so it has to give
    /// the old numbers. This recomputes attention one query head at a time,
    /// straight from the cache the forward pass filled, and compares: a slip in
    /// the `[group][len]` score block shows up here even though both paths are
    /// causal and self-consistent.
    #[test]
    fn grouped_kv_sweep_matches_per_head_attention() {
        let mut c = cfg();
        c.n_heads = 4;
        c.n_kv_heads = 2; // group of 2: two query heads must share one K read
        let g = Attn::Gqa(Gqa {
            q: wb(4 * 4 * 8, 1),
            q_b: None,
            k: wb(2 * 4 * 8, 2),
            k_b: None,
            v: wb(2 * 4 * 8, 3),
            v_b: None,
            o: wb(8 * 16, 4),
            q_norm: None,
            k_norm: None,
            indexer: None,
        });
        let gqa = match &g {
            Attn::Gqa(x) => x,
            _ => unreachable!(),
        };
        let x = basis(8 * 3, 5);
        let mut cache = LayerCache::default();
        let got = g.forward(&c, &mut cache, &x, 3);

        let inv = c.rope_attn_factor() / (c.head_dim as f32).sqrt();
        let mut want_out = vec![0.0f32; 3 * 16];
        for r in 0..3 {
            let mut q = vec![0.0f32; 16];
            math::matvec_w(&gqa.q, 16, 8, &x[r * 8..(r + 1) * 8], None, &mut q);
            for h in 0..4 {
                math::rope_inplace_yarn(
                    &mut q[h * 4..(h + 1) * 4], 1, 4, 4, r, c.rope_theta, None,
                );
            }
            for h in 0..4 {
                let kvh = h / 2;
                let mut s = vec![0.0f32; r + 1];
                for t in 0..=r {
                    let off = (t * 2 + kvh) * 4;
                    s[t] = math::dot(&q[h * 4..(h + 1) * 4], &cache.k[off..off + 4]) * inv;
                }
                math::softmax_inplace(&mut s);
                for t in 0..=r {
                    let off = (t * 2 + kvh) * 4;
                    let vt = &cache.v[off..off + 4];
                    for d in 0..4 {
                        want_out[r * 16 + h * 4 + d] += s[t] * vt[d];
                    }
                }
            }
        }
        let mut want = vec![0.0f32; 3 * 8];
        for r in 0..3 {
            math::matvec_w(
                &gqa.o,
                8,
                16,
                &want_out[r * 16..(r + 1) * 16],
                None,
                &mut want[r * 8..(r + 1) * 8],
            );
        }
        for i in 0..24 {
            assert!(
                (got[i] - want[i]).abs() < 1e-6,
                "dim {i}: grouped {} vs per-head {}",
                got[i],
                want[i]
            );
        }
    }

    /// The scan is split by row, so the thread count must not change a single
    /// bit: same keys, same order over `t`, one output value per row. This is the
    /// assertion that catches shared scratch, an off-by-one range boundary or a
    /// row that reads another thread's `out` slice.
    #[test]
    fn threaded_scan_is_bit_identical_to_sequential() {
        let mut c = cfg();
        c.n_heads = 4;
        c.n_kv_heads = 2;
        let g = Attn::Gqa(Gqa {
            q: wb(4 * 4 * 8, 1),
            q_b: None,
            k: wb(2 * 4 * 8, 2),
            k_b: None,
            v: wb(2 * 4 * 8, 3),
            v_b: None,
            o: wb(8 * 16, 4),
            q_norm: None,
            k_norm: None,
            indexer: None,
        });
        // 2048 rows at 2048 of context is 2M query-key pairs: past the point where
        // the scan decides to thread, so the parallel path is what runs here.
        let rows = 2048usize;
        let x = basis(8 * rows, 5);

        let mut a = LayerCache::default();
        crate::par::set_threads(1);
        let serial = g.forward(&c, &mut a, &x, rows);
        let mut b = LayerCache::default();
        crate::par::set_threads(4);
        let threaded = g.forward(&c, &mut b, &x, rows);
        crate::par::set_threads(0);

        assert_eq!(a.len, b.len);
        assert_eq!(a.k, b.k, "the cache itself must not depend on threading");
        for (i, (p, q)) in serial.iter().zip(&threaded).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "element {i} differs when threaded");
        }
    }

    /// A narrow cache has to give the same answer as a wide one, to within
    /// the precision it kept.
    ///
    /// The keys and the values are rounded when they are stored, so the answer
    /// moves; what it must not do is move *much*. `f16` keeps ten mantissa
    /// bits and `bf16` seven, so the two errors are an order of magnitude
    /// apart, and the test says so rather than accepting one loose bound for
    /// both.
    #[test]
    fn a_narrow_cache_agrees_with_a_wide_one() {
        let mut c = cfg();
        c.n_heads = 4;
        c.n_kv_heads = 2; // a group of 2: two query heads share one K read
        let g = Attn::Gqa(Gqa {
            q: wb(4 * 4 * 8, 1),
            q_b: None,
            k: wb(2 * 4 * 8, 2),
            k_b: None,
            v: wb(2 * 4 * 8, 3),
            v_b: None,
            o: wb(8 * 16, 4),
            q_norm: None,
            k_norm: None,
            indexer: None,
        });
        let x = basis(8 * 6, 5);
        let mut wide = LayerCache::new(KvWidth::F32);
        let want = g.forward(&c, &mut wide, &x, 6);

        let mut f16 = LayerCache::new(KvWidth::F16);
        let got16 = g.forward(&c, &mut f16, &x, 6);
        let mut bf16 = LayerCache::new(KvWidth::BF16);
        let gotbf = g.forward(&c, &mut bf16, &x, 6);

        assert_eq!(f16.k.width(), KvWidth::F16);
        assert_eq!(bf16.k.width(), KvWidth::BF16);
        let worst = |got: &[f32]| {
            got.iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let w16 = worst(&got16);
        let wbf = worst(&gotbf);
        assert!(w16 < 2e-2, "f16 vs f32: max |delta| {w16:.3e}");
        assert!(wbf < 2e-1, "bf16 vs f32: max |delta| {wbf:.3e}");
        // Seven mantissa bits against ten: the bf16 error is the bigger one.
        assert!(wbf > w16, "bf16 {wbf:.3e} should be worse than f16 {w16:.3e}");
    }

    /// The narrow scan is the same arithmetic on the same rows: the only
    /// difference is where the row came from. A narrow cache's row is widened
    /// into a scratch first, and the row is shared by the whole query group,
    /// so the conversion is paid once per row and not once per query head.
    #[test]
    fn a_narrow_scan_reads_the_same_rows_as_a_wide_one() {
        let (nkv, group, hd, len) = (2usize, 4usize, 8usize, 64usize);
        let nh = nkv * group;
        let mut s = 7u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
        let inv = 1.0 / (hd as f32).sqrt();

        let mut wide = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; group * len];
        let mut acc = vec![0.0f32; group * hd];
        let kr = F32Rows::new(&k);
        let vr = F32Rows::new(&v);
        scan_rows(
            &q, &mut wide, &kr, &vr, len, nkv, group, hd, hd, false, inv, &mut scores, &mut acc,
            &mut [], &mut [],
        );

        // The same rows, narrowed on the way in and widened on the way out.
        let kb = KvBuf::F16(k.iter().map(|&x| math::f32_to_f16(x)).collect());
        let vb = KvBuf::F16(v.iter().map(|&x| math::f32_to_f16(x)).collect());
        let kr = kb.reader();
        let vr = vb.reader();
        let mut narrow = vec![0.0f32; nh * hd];
        let mut ks = vec![0.0f32; hd];
        let mut vs = vec![0.0f32; hd];
        scan_rows(
            &q, &mut narrow, &kr, &vr, len, nkv, group, hd, hd, false, inv, &mut scores, &mut acc,
            &mut ks, &mut vs,
        );

        // The narrowed cache gives the widened values, so the answer is the
        // answer the wide cache would have given had it held those values.
        let mut want = vec![0.0f32; nh * hd];
        let mut ks2 = vec![0.0f32; hd];
        let mut vs2 = vec![0.0f32; hd];
        scan_rows(
            &q, &mut want, &kr, &vr, len, nkv, group, hd, hd, false, inv, &mut scores, &mut acc,
            &mut ks2, &mut vs2,
        );
        for i in 0..narrow.len() {
            assert_eq!(narrow[i].to_bits(), want[i].to_bits(), "element {i}");
        }
        // And it is close to the wide answer: the difference is the rounding.
        let worst = narrow
            .iter()
            .zip(&wide)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "narrow vs wide: max |delta| {worst:.3e}");
    }

    /// Timing probe, not an assertion: the scan at the 30B's shape — four KV
    /// heads of 128, a group of eight — at each width, over several context
    /// lengths.
    ///
    /// This is the number the design asks for: what a narrow cache costs in
    /// speed, measured rather than assumed. One row of the scan, one thread:
    /// the scan is split across threads by row, so a row's cost is a row's
    /// cost whichever width it is read at.
    #[test]
    fn narrow_scan_probe() {
        if std::env::var("WEAVER_ATTN_BENCH").is_err() {
            return;
        }
        let (nkv, group, hd) = (4usize, 8usize, 128usize);
        let nh = nkv * group;
        let mut s = 424242u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let inv = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();

        for len in [512usize, 2048, 8192, 18442, 32768] {
            let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
            let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
            let mut scores = vec![0.0f32; group * len];
            let mut acc = vec![0.0f32; group * hd];
            let mut out = vec![0.0f32; nh * hd];

            let mut run = |kr: KvReader, vr: KvReader, narrow: bool| {
                let mut ks = vec![0.0f32; if narrow { hd } else { 0 }];
                let mut vs = vec![0.0f32; if narrow { hd } else { 0 }];
                let t = std::time::Instant::now();
                scan_rows(
                    &q, &mut out, &kr, &vr, len, nkv, group, hd, hd, false, inv, &mut scores,
                    &mut acc, &mut ks, &mut vs,
                );
                t.elapsed().as_secs_f64() * 1e3
            };

            let kb = KvBuf::F32(k.clone());
            let vb = KvBuf::F32(v.clone());
            let mut best_f32 = f64::MAX;
            for _ in 0..5 {
                best_f32 = best_f32.min(run(kb.reader(), vb.reader(), false));
            }

            let k16 = KvBuf::F16(k.iter().map(|&x| math::f32_to_f16(x)).collect());
            let v16 = KvBuf::F16(v.iter().map(|&x| math::f32_to_f16(x)).collect());
            let mut best_f16 = f64::MAX;
            for _ in 0..5 {
                best_f16 = best_f16.min(run(k16.reader(), v16.reader(), true));
            }

            let kbf = KvBuf::BF16(k.iter().map(|&x| math::f32_to_bf16(x)).collect());
            let vbf = KvBuf::BF16(v.iter().map(|&x| math::f32_to_bf16(x)).collect());
            let mut best_bf = f64::MAX;
            for _ in 0..5 {
                best_bf = best_bf.min(run(kbf.reader(), vbf.reader(), true));
            }

            eprintln!(
                "PROBE len {len:>6}: f32 {best_f32:7.2} ms | f16 {best_f16:7.2} ms ({:.2}x) | bf16 {best_bf:7.2} ms ({:.2}x)",
                best_f16 / best_f32,
                best_bf / best_f32
            );
        }
    }

    /// The device decode must agree with the host scan. It cannot be
    /// bit-identical — the kernel runs an online softmax over 1024 positions
    /// while `scan_row` does a full one — so this is a tolerance test, at a
    /// length past the threshold, on data with nothing special about it.
    /// Causal flash attention for prefill against the host scan, row by row.
    ///
    /// Every case crosses a query sub-batch boundary and a cache segment
    /// boundary (`qsub` 48, `seg` 96 against 300 cached + 130 new positions),
    /// so the softmax state carried between launches is what is checked, not
    /// only one launch. The device rounds q, k, v and p to fp16 (2^-11
    /// relative); on data in [-0.25, 0.25] that measured <= 1e-5, under the
    /// 2e-4 the test allows, and a wrong fragment layout or mask misses it by
    /// orders of magnitude.
    #[test]
    fn device_prefill_matches_host_scan() {
        if !crate::gpu::init() {
            return;
        }
        let mut s = 777u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        for &(nkv, group, hd, gated, width) in &[
            (2usize, 8usize, 256usize, true, KvWidth::F32),
            (4, 8, 128, false, KvWidth::F32),
            (2, 8, 256, true, KvWidth::F16),
            (4, 8, 128, false, KvWidth::BF16),
            (1, 4, 64, false, KvWidth::F32),
        ] {
            let nh = nkv * group;
            let stride = if gated { 2 * hd } else { hd };
            let (base, n) = (300usize, 130usize);
            let len = base + n;
            let kf: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
            let vf: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
            let q: Vec<f32> = (0..n * nh * stride).map(|_| rnd() * 4.0).collect();
            let mut kb = KvBuf::new(width);
            let mut vb = KvBuf::new(width);
            kb.extend_f32(&kf);
            vb.extend_f32(&vf);
            let scale = 1.0 / (hd as f32).sqrt();

            let mut got = vec![0.0f32; n * nh * hd];
            let ran = crate::gpu::attn_prefill_with(
                &q, n, base, &kb, &vb, nh, nkv, hd, stride, gated, scale, &mut got, 48, 96,
            );
            // Head size 256 needs ~66 KB of shared memory a block; sm_75 (T4,
            // RTX 20) allows 64, so there the card declines and the host scans.
            if !ran && hd == 256 && !crate::gpu::has_sm80() {
                continue;
            }
            assert!(ran, "device prefill refused: {}", crate::gpu::last_error());

            let (kr, vr) = (kb.reader(), vb.reader());
            let mut want = vec![0.0f32; n * nh * hd];
            let mut scores = vec![0.0f32; group * len];
            let mut acc = vec![0.0f32; group * hd];
            let mut ks = vec![0.0f32; hd];
            let mut vs = vec![0.0f32; hd];
            for r in 0..n {
                scan_rows(
                    &q[r * nh * stride..(r + 1) * nh * stride],
                    &mut want[r * nh * hd..(r + 1) * nh * hd],
                    &kr, &vr, base + r + 1, nkv, group, hd, stride, gated, scale, &mut scores,
                    &mut acc, &mut ks, &mut vs,
                );
            }
            let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
            assert!(
                worst < 2e-4,
                "nkv {nkv} group {group} hd {hd} gated {gated} {width:?}: max |diff| {worst}"
            );
        }
    }

    /// The prefill path end to end at every cache width: K/V rows appended to
    /// the mirror (and, bit for bit, to the host buffers) through the device,
    /// in two chunks, then causal flash attention reading the mirror in place
    /// (8-bit: rotated keys, rotated query, codes times bf16 scales), against
    /// the host scan over the host buffers the same append produced.
    #[test]
    fn mirror_prefill_matches_host_scan_at_every_width() {
        if !crate::gpu::init() {
            return;
        }
        let mut s = 4242u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let (nkv, group, hd, gated) = (2usize, 8usize, 256usize, true);
        let nh = nkv * group;
        let stride = 2 * hd;
        let (prior, n) = (300usize, 130usize);
        let len = prior + n;
        let scale = 1.0 / (hd as f32).sqrt();
        for (wi, width) in [KvWidth::F32, KvWidth::F16, KvWidth::BF16, KvWidth::I8].into_iter().enumerate() {
            let key = 0x5EED_0000usize + wi;
            let epoch = crate::attn::next_epoch();
            let kf: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
            let vf: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
            let mut kb = KvBuf::new(width);
            let mut vb = KvBuf::new(width);
            let ept = nkv * hd;
            assert!(crate::gpu::kv_append_rows(
                key, epoch, &kf[..prior * ept], &vf[..prior * ept], prior, nkv, hd, &mut kb, &mut vb, 0, 0,
            ), "{width:?}: first append refused: {}", crate::gpu::last_error());
            assert!(crate::gpu::kv_append_rows(
                key, epoch, &kf[prior * ept..], &vf[prior * ept..], n, nkv, hd, &mut kb, &mut vb, prior, prior,
            ), "{width:?}: second append refused");
            assert_eq!(kb.len(), len * ept, "{width:?}: host keys");

            let mut q: Vec<f32> = (0..n * nh * stride).map(|_| rnd() * 4.0).collect();
            if width == KvWidth::I8 {
                crate::attn::rotate_q_i8(&mut q, n, nh, stride, hd);
            }
            let view = crate::gpu::kv_view(key, epoch, len).expect("mirror view");
            let mut got = vec![0.0f32; n * nh * hd];
            let ran = crate::gpu::attn_prefill_mirror(&q, n, prior, &view, nh, nkv, hd, stride, gated, scale, &mut got);
            // Head size 256 does not fit sm_75's 64 KB of shared memory (see above).
            if !ran && !crate::gpu::has_sm80() {
                continue;
            }
            assert!(ran, "{width:?}: mirror attention refused: {}", crate::gpu::last_error());

            let (kr, vr) = (kb.reader(), vb.reader());
            let mut want = vec![0.0f32; n * nh * hd];
            let mut scores = vec![0.0f32; group * len];
            let mut acc = vec![0.0f32; group * hd];
            let mut ks = vec![0.0f32; hd];
            let mut vs = vec![0.0f32; hd];
            for r in 0..n {
                scan_rows(
                    &q[r * nh * stride..(r + 1) * nh * stride],
                    &mut want[r * nh * hd..(r + 1) * nh * hd],
                    &kr, &vr, prior + r + 1, nkv, group, hd, stride, gated, scale, &mut scores,
                    &mut acc, &mut ks, &mut vs,
                );
            }
            let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
            assert!(worst < 2e-4, "{width:?}: max |diff| {worst}");
        }
    }

    /// Timing probe for the prefill attention at the 35B's shape (2 KV heads of
    /// 256, 8 query heads each, gated): one 4096-row chunk against a 65536-
    /// position prefix, at 8 bits and at f16. Prints TFLOP/s; asserts nothing.
    /// `WEAVER_FA_BENCH=1 cargo test --release fa_prefill_probe -- --nocapture`
    #[test]
    fn fa_prefill_probe() {
        if std::env::var_os("WEAVER_FA_BENCH").is_none() || !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let nh = nkv * group;
        let stride = 2 * hd;
        let prior: usize = std::env::var("WEAVER_FA_PRIOR").ok().and_then(|v| v.parse().ok()).unwrap_or(65536);
        let n = 4096usize;
        let len = prior + n;
        let ept = nkv * hd;
        let mut s = 99u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let kf: Vec<f32> = (0..len * ept).map(|_| rnd()).collect();
        let vf: Vec<f32> = (0..len * ept).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..n * nh * stride).map(|_| rnd() * 4.0).collect();
        let flop = 4.0 * n as f64 * nh as f64 * hd as f64 * (prior as f64 + n as f64 / 2.0);
        for (wi, width) in [KvWidth::I8, KvWidth::F16].into_iter().enumerate() {
            let key = 0xFA00_0000usize + wi;
            let epoch = crate::attn::next_epoch();
            let (mut kb, mut vb) = (KvBuf::new(width), KvBuf::new(width));
            let mut at = 0;
            while at < len {
                let m = (len - at).min(8192);
                assert!(crate::gpu::kv_append_rows(
                    key, epoch, &kf[at * ept..(at + m) * ept], &vf[at * ept..(at + m) * ept], m, nkv, hd,
                    &mut kb, &mut vb, at, at,
                ));
                at += m;
            }
            let view = crate::gpu::kv_view(key, epoch, len).expect("view");
            let mut out = vec![0.0f32; n * nh * hd];
            for rep in 0..2 {
                let t = std::time::Instant::now();
                assert!(crate::gpu::attn_prefill_mirror(&q, n, prior, &view, nh, nkv, hd, stride, true, 0.0625, &mut out));
                let secs = t.elapsed().as_secs_f64();
                eprintln!(
                    "FAPROBE {width:?} prior {prior} n {n} rep {rep}: {:.1} ms, {:.2} TFLOP/s",
                    secs * 1e3,
                    flop / secs / 1e12
                );
            }
        }
    }

    /// A mirror reserved up front (as `Model::reserve_kv_mirrors` does before
    /// the expert cache is sized) must take the prefill's appends: chunk after
    /// chunk, into the reserved capacity, at every width.
    #[test]
    fn reserved_mirror_takes_chunked_appends() {
        if !crate::gpu::init() {
            return;
        }
        let (nkv, hd, chunk, plan) = (2usize, 256usize, 4096usize, 8320usize);
        let ept = nkv * hd;
        let kf: Vec<f32> = (0..2 * chunk * ept).map(|i| ((i * 7919 % 1000) as f32) / 1000.0 - 0.5).collect();
        for (wi, width) in [KvWidth::F32, KvWidth::I8].into_iter().enumerate() {
            let key = 0x7E5E_0000usize + wi;
            assert!(crate::gpu::kv_reserve(key, nkv, hd, width, plan), "{width:?}: reserve refused");
            let epoch = crate::attn::next_epoch();
            let (mut kb, mut vb) = (KvBuf::new(width), KvBuf::new(width));
            for c in 0..2 {
                let (a, b) = (c * chunk * ept, (c + 1) * chunk * ept);
                let ok = crate::gpu::kv_append_rows(
                    key, epoch, &kf[a..b], &kf[a..b], chunk, nkv, hd, &mut kb, &mut vb, c * chunk, c * chunk,
                );
                assert!(ok, "{width:?}: append of chunk {c} refused: {}", crate::gpu::last_error());
            }
            assert!(crate::gpu::kv_view(key, epoch, 2 * chunk).is_some(), "{width:?}: no view");
        }
    }

    /// The whole attention layer on the card (4-bit projections, per-head
    /// norms, partial RoPE, the KV append, the attention over the mirror and
    /// o_proj) against the host fed one token at a time over the same 4-bit
    /// copies, for a gated layer, across two batches: the second attends over
    /// keys the first appended through the device. The device GEMMs round their
    /// inputs to fp16 where the one-row path does not, hence a relative bar.
    #[test]
    fn device_attention_layer_matches_stepwise_host() {
        if !crate::gpu::init() || crate::gpu::prefill_min_rows() > 100 {
            return;
        }
        let mut c = cfg();
        c.hidden = 64;
        c.n_heads = 8;
        c.n_kv_heads = 2;
        c.head_dim = 64;
        c.attn_output_gate = true;
        c.rotary_dim = 32;
        c.rope_theta = 1_000_000.0;
        let (hidden, nh, nkv, hd) = (64usize, 8usize, 2usize, 64usize);
        let (qw, kd, qd) = (nh * 2 * hd, nkv * hd, nh * hd);
        let g = Gqa {
            q: wb(qw * hidden, 11),
            q_b: None,
            k: wb(kd * hidden, 12),
            k_b: None,
            v: wb(kd * hidden, 13),
            v_b: None,
            o: wb(hidden * qd, 14),
            q_norm: Some(basis(hd, 15).iter().map(|v| 1.0 + v).collect()),
            k_norm: Some(basis(hd, 16).iter().map(|v| 1.0 + v).collect()),
            indexer: None,
        };
        // The 4-bit registry is keyed by host address; this layer must outlive
        // every later test, even if an assertion below unwinds.
        let g: &'static Gqa = Box::leak(Box::new(g));
        for (w, rows, cols) in [(&g.q, qw, hidden), (&g.k, kd, hidden), (&g.v, kd, hidden), (&g.o, hidden, qd)] {
            let W::F32(v) = w else { panic!("fixture weights are f32") };
            assert!(crate::gpu::q4_register(v, rows, cols), "4-bit copy refused");
        }
        let lens = [130usize, 100];
        let total: usize = lens.iter().sum();
        let x: Vec<f32> = (0..total).flat_map(|t| basis(hidden, 5000 + t as u64)).collect();
        let rel = |a: &[f32], b: &[f32]| {
            let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
            a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max) / scale
        };
        // f32, and 8 bits: rotated keys in the mirror, a rotated query.
        for width in [KvWidth::F32, KvWidth::I8] {
            let r0 = crate::gpu::gqa_layer_runs();
            let mut dev = LayerCache::new(width);
            dev.epoch = crate::attn::next_epoch();
            let mut got = Vec::new();
            let mut at = 0;
            for &n in &lens {
                got.extend(g.forward(&c, &mut dev, &x[at * hidden..(at + n) * hidden], n));
                at += n;
            }
            assert_eq!(crate::gpu::gqa_layer_runs() - r0, lens.len() as u64, "{width:?}: the device layer did not run");
            let mut host = LayerCache::new(width);
            let mut want = Vec::new();
            for t in 0..total {
                want.extend(g.forward(&c, &mut host, &x[t * hidden..(t + 1) * hidden], 1));
            }
            assert_eq!(dev.len, total, "{width:?}: cache length");
            assert_eq!(dev.k.len(), host.k.len(), "{width:?}: host key record length");
            let worst = rel(&got, &want);
            // 8-bit codes can land a step apart between the fp16-input GEMM and
            // the f32 GEMV, and the attention reads those codes.
            let bar = if width == KvWidth::I8 { 2e-2 } else { 5e-3 };
            assert!(worst <= bar, "{width:?}: outputs differ by {worst} of their scale");
            if width == KvWidth::F32 {
                let (dk, hk) = (dev.k.as_f32().unwrap(), host.k.as_f32().unwrap());
                assert!(rel(dk, hk) <= 5e-3, "keys differ by {} of their scale", rel(dk, hk));
                let (dv, hv) = (dev.v.as_f32().unwrap(), host.v.as_f32().unwrap());
                assert!(rel(dv, hv) <= 5e-3, "values differ by {} of their scale", rel(dv, hv));
            }
        }
    }

    #[test]
    fn device_decode_matches_host_scan() {
        if !crate::gpu::init() {
            return;
        }
        let (nkv, hd, group) = (2usize, 64usize, 4usize);
        let nh = nkv * group;
        let len = 1024usize;
        // Values in [-0.25, 0.25]: a dot over 64 dims then lands in the units the
        // softmax actually works in. Wider data makes the softmax an argmax, where
        // a 1e-6 difference legitimately flips a whole head and the comparison
        // stops measuring anything but the sensitivity.
        let mut s = 12345u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        let mut got = vec![0.0f32; nh * hd];
        let (kb, vb) = (KvBuf::F32(k.clone()), KvBuf::F32(v.clone()));
        let ran = crate::gpu::attn_decode(
            0xdead_beef, 1, &q, &kb, &vb, len, 0, nkv, group, hd, hd, false, scale, &mut got,
        );
        assert!(ran, "device attention refused a valid call: {}", crate::gpu::last_error());

        let mut want = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; group * len];
        let mut acc = vec![0.0f32; group * hd];
        scan_row(
            &q, &mut want, &k, &v, len, nkv, group, hd, hd, false, scale, &mut scores, &mut acc,
        );
        let mut worst = 0.0f32;
        for i in 0..want.len() {
            worst = worst.max((got[i] - want[i]).abs());
        }
        assert!(worst < 2e-5, "device vs host attention max |delta| {worst:.2e}");
    }

    #[test]
    fn device_decode_real_shape() {
        if !crate::gpu::init() {
            return;
        }
        // Qwen3.5's full-attention layers: 16 heads over 2 KV heads, head_dim 256,
        // and the output gate stored in the second half of each q row.
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let nh = nkv * group;
        let stride = 2 * hd;
        let len = 1024usize;
        let mut s = 999u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * stride).map(|_| rnd()).collect();
        let mut got = vec![0.0f32; nh * hd];
        let scale = 1.0 / (hd as f32).sqrt();
        let (kb, vb) = (KvBuf::F32(k.clone()), KvBuf::F32(v.clone()));
        let ran = crate::gpu::attn_decode(
            0xbeef, 1, &q, &kb, &vb, len, 0, nkv, group, hd, stride, true, scale, &mut got,
        );
        assert!(
            ran,
            "real-shape device attention refused: {}",
            crate::gpu::last_error()
        );
    }

    /// Timing probe, not an assertion: `WEAVER_ATTN_BENCH=1` prints the kernel's
    /// own cost at the real 18k length, plus a parity check against the host scan
    /// at that length (the tolerance test above only covers 1024).
    #[test]
    fn device_decode_probe_18k() {
        if std::env::var("WEAVER_ATTN_BENCH").is_err() || !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let nh = nkv * group;
        let stride = 2 * hd;
        let len = 18442usize;
        let mut s = 424242u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / 4.3e9 - 0.25
        };
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..nh * stride).map(|_| rnd()).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut got = vec![0.0f32; nh * hd];
        let (kb, vb) = (KvBuf::F32(k.clone()), KvBuf::F32(v.clone()));
        for i in 0..5 {
            let t = std::time::Instant::now();
            // `stable = len`: the KV is the same buffer every call, so after call 0
            // the mirror is reused. Passing 0 claimed every position could have
            // been rewritten and re-uploaded ~75 MB per call, so the probe timed
            // PCIe, not the kernel (7 ms/call instead of the kernel's <1 ms).
            let ok = crate::gpu::attn_decode(
                0xcafe, 1, &q, &kb, &vb, len, len, nkv, group, hd, stride, true, scale, &mut got,
            );
            let ms = t.elapsed().as_secs_f64() * 1e3;
            eprintln!("PROBE call {i}: {ms:.2} ms ok={ok} attn_vram={:.0} MiB", crate::gpu::attn_bytes() as f64 / 1048576.0);
        }
        let mut want = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; group * len];
        let mut acc = vec![0.0f32; group * hd];
        let t = std::time::Instant::now();
        scan_row(&q, &mut want, &k, &v, len, nkv, group, hd, stride, true, scale, &mut scores, &mut acc);
        eprintln!("PROBE host scan: {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
        let mut worst = 0.0f32;
        for i in 0..want.len() {
            worst = worst.max((got[i] - want[i]).abs());
        }
        eprintln!("PROBE parity at {len}: max |delta| {worst:.2e}");
        assert!(worst < 2e-5, "device vs host attention at 18k differs by {worst:.2e}");
    }

    /// The host scan over a buffer at any width: the reference the device
    /// mirror at that width is checked against.
    #[allow(clippy::too_many_arguments)]
    fn host_scan_buf(
        q: &[f32],
        k: &KvBuf,
        v: &KvBuf,
        len: usize,
        nkv: usize,
        group: usize,
        hd: usize,
        stride: usize,
        gated: bool,
        scale: f32,
    ) -> Vec<f32> {
        let nh = nkv * group;
        let mut out = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; group * len];
        let mut acc = vec![0.0f32; group * hd];
        let mut ks = vec![0.0f32; hd];
        let mut vs = vec![0.0f32; hd];
        let (kr, vr) = (k.reader(), v.reader());
        scan_rows(
            q, &mut out, &kr, &vr, len, nkv, group, hd, stride, gated, scale, &mut scores,
            &mut acc, &mut ks, &mut vs,
        );
        out
    }

    fn synth(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                // A few large channels, the way real keys have them after RoPE.
                let o = if i % 61 == 0 { 6.0 } else { 1.0 };
                (((s >> 33) as f32) / 4.3e9 - 0.25) * o
            })
            .collect()
    }

    /// Every width decodes on the card, and agrees with the host scan over the
    /// *same stored bits* to f32 summation noise: the device dequantizes an
    /// 8-bit row exactly as `I8Rows` does, so the only difference left is the
    /// online softmax's order.
    #[test]
    fn device_decode_matches_host_at_every_width() {
        if !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let nh = nkv * group;
        let stride = 2 * hd;
        let len = 1500usize;
        let kf = synth(11, len * nkv * hd);
        let vf = synth(12, len * nkv * hd);
        let q = synth(13, nh * stride);
        let scale = 1.0 / (hd as f32).sqrt();
        for (i, w) in KvWidth::WIDEST_FIRST.iter().enumerate() {
            let mut kb = KvBuf::new(*w);
            let mut vb = KvBuf::new(*w);
            kb.extend_f32(&kf);
            vb.extend_f32(&vf);
            let want = host_scan_buf(&q, &kb, &vb, len, nkv, group, hd, stride, true, scale);
            for mode in [4, 3, 2, 1, 0] {
                crate::gpu::set_attn_kernel(mode);
                let mut got = vec![0.0f32; nh * hd];
                let ran = crate::gpu::attn_decode(
                    0x7000 + i, 1, &q, &kb, &vb, len, 0, nkv, group, hd, stride, true, scale,
                    &mut got,
                );
                assert!(ran, "{} device attention refused: {}", w.name(), crate::gpu::last_error());
                let worst = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(worst < 2e-5, "{} kernel {mode}: device vs host max |delta| {worst:.2e}", w.name());
            }
            crate::gpu::set_attn_kernel(2);
        }
        // A group of 7 over head_dim 64 (Qwen2.5-0.5B's shape): the group
        // kernel's guard for a partial register tile.
        let (nkv, group, hd) = (2usize, 7usize, 64usize);
        let nh = nkv * group;
        let len = 2100usize;
        let kf = synth(14, len * nkv * hd);
        let vf = synth(15, len * nkv * hd);
        let q = synth(16, nh * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        for w in KvWidth::WIDEST_FIRST {
            let mut kb = KvBuf::new(w);
            let mut vb = KvBuf::new(w);
            kb.extend_f32(&kf);
            vb.extend_f32(&vf);
            let want = host_scan_buf(&q, &kb, &vb, len, nkv, group, hd, hd, false, scale);
            let mut got = vec![0.0f32; nh * hd];
            assert!(crate::gpu::attn_decode(0x7050, 1, &q, &kb, &vb, len, 0, nkv, group, hd, hd, false, scale, &mut got));
            let worst = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst < 2e-5, "{} group 7: device vs host max |delta| {worst:.2e}", w.name());
        }
    }

    /// A rewind inside one epoch (spec-decode dropping its drafts) keeps the
    /// mirror's prefix and decodes the shorter cache correctly.
    #[test]
    fn device_decode_survives_a_same_epoch_rewind() {
        if !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 4usize, 64usize);
        let nh = nkv * group;
        let ept = nkv * hd;
        let len = 900usize;
        let kf = synth(21, len * ept);
        let vf = synth(22, len * ept);
        let q = synth(23, nh * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut kb = KvBuf::new(KvWidth::I8);
        let mut vb = KvBuf::new(KvWidth::I8);
        kb.extend_f32(&kf);
        vb.extend_f32(&vf);
        let mut got = vec![0.0f32; nh * hd];
        assert!(crate::gpu::attn_decode(0x7100, 5, &q, &kb, &vb, len, 0, nkv, group, hd, hd, false, scale, &mut got));
        // Cut 7 positions, append 3 different ones, decode again.
        kb.truncate((len - 7) * ept);
        vb.truncate((len - 7) * ept);
        kb.extend_f32(&synth(31, 3 * ept));
        vb.extend_f32(&synth(32, 3 * ept));
        let len2 = len - 4;
        let want = host_scan_buf(&q, &kb, &vb, len2, nkv, group, hd, hd, false, scale);
        assert!(crate::gpu::attn_decode(0x7100, 5, &q, &kb, &vb, len2, len - 7, nkv, group, hd, hd, false, scale, &mut got));
        let worst = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 2e-5, "after a rewind: max |delta| {worst:.2e}");
    }

    /// The device append (a prefill that computed K/V on the card) leaves the
    /// host buffers with exactly the bits `extend_f32` would have written, at
    /// every width, and the decode that follows reads the mirror it built.
    #[test]
    fn device_append_is_bit_identical_to_the_host_append() {
        if !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let ept = nkv * hd;
        let nh = nkv * group;
        let (prior, rows) = (600usize, 333usize);
        let kf = synth(41, (prior + rows) * ept);
        let vf = synth(42, (prior + rows) * ept);
        let q = synth(43, nh * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        for (i, w) in KvWidth::WIDEST_FIRST.iter().enumerate() {
            // The reference: everything appended on the host.
            let mut kh = KvBuf::new(*w);
            let mut vh = KvBuf::new(*w);
            kh.extend_f32(&kf);
            vh.extend_f32(&vf);
            // At 8 bits the host rotates keys before appending them (as the
            // forward does); the device append rotates them itself.
            if *w == KvWidth::I8 {
                let mut kr = kf.clone();
                crate::attn::rotate_k_i8(&mut kr);
                kh = KvBuf::new(*w);
                kh.extend_f32(&kr);
            }
            // The device path: `prior` on the host, `rows` from the card.
            let mut kd = KvBuf::new(*w);
            let mut vd = KvBuf::new(*w);
            if *w == KvWidth::I8 {
                let mut kr = kf[..prior * ept].to_vec();
                crate::attn::rotate_k_i8(&mut kr);
                kd.extend_f32(&kr);
            } else {
                kd.extend_f32(&kf[..prior * ept]);
            }
            vd.extend_f32(&vf[..prior * ept]);
            let n = rows * ept;
            let ks = crate::gpu::alloc(n * 4).expect("alloc");
            let vs = crate::gpu::alloc(n * 4).expect("alloc");
            let bytes = |x: &[f32]| x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
            assert!(crate::gpu::copy_in(ks, &bytes(&kf[prior * ept..])));
            assert!(crate::gpu::copy_in(vs, &bytes(&vf[prior * ept..])));
            let key = 0x7200 + i;
            let ok = crate::gpu::kv_append_device(key, 9, ks, vs, rows, nkv, hd, &mut kd, &mut vd, prior, 0);
            crate::gpu::free_ptr(ks);
            crate::gpu::free_ptr(vs);
            assert!(ok, "{}: device append refused: {}", w.name(), crate::gpu::last_error());
            assert!(kd == kh, "{}: K appended on the card differs from the host's bits", w.name());
            assert!(vd == vh, "{}: V appended on the card differs from the host's bits", w.name());
            let len = prior + rows;
            let want = host_scan_buf(&q, &kh, &vh, len, nkv, group, hd, hd, false, scale);
            let mut got = vec![0.0f32; nh * hd];
            assert!(crate::gpu::attn_decode(key, 9, &q, &kd, &vd, len, len, nkv, group, hd, hd, false, scale, &mut got));
            let worst = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst < 2e-5, "{}: decode after a device append: {worst:.2e}", w.name());
        }
    }

    /// Timing probe, not an assertion: `WEAVER_ATTN_BENCH=1` prints the decode
    /// kernel's own cost on the 35B's shape (2 KV heads of 256, 16 query heads)
    /// at 32k / 64k / 128k for every width that fits, and the per-token cost of
    /// its ten full-attention layers.
    #[test]
    fn device_decode_probe_long() {
        if std::env::var("WEAVER_ATTN_BENCH").is_err() || !crate::gpu::init() {
            return;
        }
        let (nkv, group, hd) = (2usize, 8usize, 256usize);
        let lens: Vec<usize> = std::env::var("WEAVER_ATTN_LENS")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![32768, 65536, 131072]);
        for len in lens {
            for (mode, w) in KvWidth::WIDEST_FIRST
                .iter()
                .flat_map(|w| [(1, *w), (3, *w), (4, *w)])
            {
                crate::gpu::set_attn_kernel(mode);
                let mib = crate::gpu::mirror_bytes(w, len, nkv, hd) as f64 / 1048576.0;
                match crate::gpu::attn_kernel_ms(w, len, nkv, group, hd, 20) {
                    Some(ms) => eprintln!(
                        "PROBE attn {len:>6} {:>4} {}: {ms:6.3} ms/layer  {:6.2} ms/token (10 layers)  {:6.1} GB/s  mirror {mib:7.0} MiB/layer",
                        w.name(),
                        ["old  ", "fast ", "auto ", "group", "tc   "][mode as usize],
                        ms * 10.0,
                        mib * 1048576.0 / 1e9 / (ms as f64 / 1e3)
                    ),
                    None => eprintln!("PROBE attn {len:>6} {:>4}: no room ({mib:.0} MiB/layer)", w.name()),
                }
            }
        }
        crate::gpu::set_attn_kernel(2);
    }

    /// The 8-bit key rotation does not change a score: `rot(q) . rot(k)` is
    /// `q . k` to f32 rounding, for a gated row (the gate half untouched).
    #[test]
    fn the_key_rotation_preserves_every_score() {
        let (nh, hd, stride) = (4usize, 128usize, 256usize);
        let q = synth(51, nh * stride);
        let k = synth(52, hd);
        let mut qr = q.clone();
        crate::attn::rotate_q_i8(&mut qr, 1, nh, stride, hd);
        let mut kr = k.clone();
        crate::attn::rotate_k_i8(&mut kr);
        for h in 0..nh {
            let a = math::dot(&q[h * stride..h * stride + hd], &k);
            let b = math::dot(&qr[h * stride..h * stride + hd], &kr);
            assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "head {h}: {a} vs {b}");
            // The gate half is left alone.
            assert_eq!(&q[h * stride + hd..(h + 1) * stride], &qr[h * stride + hd..(h + 1) * stride]);
        }
    }

    /// A key block with one huge channel: rotated, its 8-bit error is far
    /// smaller than unrotated, measured on the scores it produces.
    #[test]
    fn rotation_tames_an_outlier_channel() {
        let hd = 64usize;
        let mut k = synth(61, hd);
        k[5] = 40.0;
        let q = synth(62, hd);
        let exact = math::dot(&q, &k);
        let mut plain = KvBuf::new(KvWidth::I8);
        plain.extend_f32(&k);
        let mut scratch = vec![0.0f32; hd];
        let kp = plain.reader().row(0, hd, &mut scratch).to_vec();
        let e_plain = (math::dot(&q, &kp) - exact).abs();
        let mut kr = k.clone();
        crate::attn::rotate_k_i8(&mut kr);
        let mut rot = KvBuf::new(KvWidth::I8);
        rot.extend_f32(&kr);
        let krr = rot.reader().row(0, hd, &mut scratch).to_vec();
        let mut qr = q.clone();
        crate::attn::rotate_q_i8(&mut qr, 1, 1, hd, hd);
        let e_rot = (math::dot(&qr, &krr) - exact).abs();
        assert!(e_rot * 2.0 < e_plain, "rotated error {e_rot:.2e} vs plain {e_plain:.2e}");
    }
}
