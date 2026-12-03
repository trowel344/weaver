use super::*;

use crate::math::dot;

// ---------------------------------------------------------------------------
// State and small kernels
// ---------------------------------------------------------------------------

/// The depth mixture's running state: one row per sealed block.
#[derive(Clone)]
pub(crate) struct Depth {
    pub(crate) blocks: Vec<Vec<f32>>,
    pub(crate) partial: Vec<f32>,
}

/// Bytes of a packed 4-bit KV row (`kv` values): 18 a 32-value block.
pub(crate) fn kv_q4_row_bytes(kv: usize) -> usize {
    debug_assert!(kv % 32 == 0);
    (kv / 32) * 18
}

/// Bytes of an 8-bit KV row (`kv` values, whole heads of 128): per head 128 int8 values then the
/// 4 f16 scales of its 32-value blocks, 136 bytes.
#[allow(dead_code)]
pub(crate) fn kv_q8_row_bytes(kv: usize) -> usize {
    debug_assert!(kv % 128 == 0);
    (kv / 128) * 136
}

/// Bytes of one device KV row of `kv` values in ring mode `mode` (0 f16, 1 4-bit, 2 8-bit).
pub(crate) fn kv_row_bytes(mode: u8, kv: usize) -> usize {
    match mode {
        1 => kv_q4_row_bytes(kv),
        2 => kv_q8_row_bytes(kv),
        _ => kv * 2,
    }
}

/// Where block `b` of an 8-bit row keeps its 32 int8 values and its f16 scale.
pub(crate) fn kv_q8_at(b: usize) -> (usize, usize) {
    ((b / 4) * 136 + (b % 4) * 32, (b / 4) * 136 + 128 + (b % 4) * 2)
}

/// Pack one KV row into 8-bit blocks: `value = q * d`, `d = max|v| / 127`, `q` in -127..=127, the
/// f16 scale stored per [`kv_q8_at`]. Same numbers on the card.
pub(crate) fn kv_q8_pack(src: &[f32], dst: &mut [u8]) {
    debug_assert!(src.len() % 128 == 0);
    for (b, x) in src.chunks_exact(32).enumerate() {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let (o, so) = kv_q8_at(b);
        for j in 0..32 {
            dst[o + j] = (((x[j] * inv).round() as i32).clamp(-127, 127) as i8) as u8;
        }
        dst[so..so + 2].copy_from_slice(&crate::math::f32_to_f16(d).to_le_bytes());
    }
}

/// [`kv_q8_pack`]'s inverse (tests).
#[cfg(test)]
pub(crate) fn kv_q8_unpack(src: &[u8], dst: &mut [f32]) {
    for (b, x) in dst.chunks_exact_mut(32).enumerate() {
        let (o, so) = kv_q8_at(b);
        let d = crate::math::f16_to_f32(u16::from_le_bytes([src[so], src[so + 1]]));
        for j in 0..32 {
            x[j] = (src[o + j] as i8) as f32 * d;
        }
    }
}

/// Where block `b` of a packed row keeps its 16 nibble bytes and its f16 scale: a
/// head's four blocks form a 72-byte segment of 4 x 16 nibble bytes and then the
/// 4 scales, so the card reads a lane's bytes with aligned 64-bit loads.
pub(crate) fn kv_q4_at(b: usize) -> (usize, usize) {
    ((b / 4) * 72 + (b % 4) * 16, (b / 4) * 72 + 64 + (b % 4) * 2)
}

/// Pack one KV row (a multiple of 128 values) into 4-bit blocks: 16 nibble
/// bytes plus the block's f16 scale, `value = (q - 8) * d`, `d = max|v| / 7`,
/// laid out per [`kv_q4_at`]. Same numbers on the card.
pub(crate) fn kv_q4_pack(src: &[f32], dst: &mut [u8]) {
    debug_assert!(src.len() % 128 == 0);
    for (b, x) in src.chunks_exact(32).enumerate() {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 7.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let q = |v: f32| ((v * inv).round() as i32).clamp(-8, 7) + 8;
        let (o, so) = kv_q4_at(b);
        for j in 0..16 {
            dst[o + j] = (q(x[2 * j]) | (q(x[2 * j + 1]) << 4)) as u8;
        }
        dst[so..so + 2].copy_from_slice(&crate::math::f32_to_f16(d).to_le_bytes());
    }
}

/// [`kv_q4_pack`]'s inverse (tests).
#[cfg(test)]
pub(crate) fn kv_q4_unpack(src: &[u8], dst: &mut [f32]) {
    for (b, x) in dst.chunks_exact_mut(32).enumerate() {
        let (o, so) = kv_q4_at(b);
        let d = crate::math::f16_to_f32(u16::from_le_bytes([src[so], src[so + 1]]));
        for j in 0..16 {
            x[2 * j] = ((src[o + j] & 15) as f32 - 8.0) * d;
            x[2 * j + 1] = ((src[o + j] >> 4) as f32 - 8.0) * d;
        }
    }
}

pub struct AppState {
    pub(crate) cap: usize,
    pub(crate) pushed: usize,
    /// K and V rings on the card (0 = none); decided once, at first use.
    pub(crate) dev_k: u64,
    pub(crate) dev_v: u64,
    pub(crate) dev_tried: bool,
    /// Host KV rounded to f16, as the card stores it (for like-for-like checks).
    pub(crate) f16: bool,
    /// The card's ring format: 0 f16, 1 4-bit packed, 2 8-bit packed.
    pub(crate) kvq: u8,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) k_hist: Vec<f32>,
    pub(crate) v_hist: Vec<f32>,
    pub(crate) attn_hist: Vec<f32>,
    pub(crate) mlp_hist: Vec<f32>,
}

impl AppState {
    /// Append the next position's K and V. Rows live at `position % cap`, so a
    /// local layer's cache is a ring of its window.
    pub(crate) fn push(&mut self, k: &[f32], v: &[f32], kv: usize) {
        if self.f16 {
            let r = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| crate::math::f16_to_f32(crate::math::f32_to_f16(v))).collect() };
            let (k, v) = (r(k), r(v));
            return self.push_exact(&k, &v, kv);
        }
        self.push_exact(k, v, kv)
    }

    fn push_exact(&mut self, k: &[f32], v: &[f32], kv: usize) {
        if self.k.len() / kv < self.cap {
            self.k.extend_from_slice(k);
            self.v.extend_from_slice(v);
        } else {
            let slot = self.pushed % self.cap;
            self.k[slot * kv..(slot + 1) * kv].copy_from_slice(k);
            self.v[slot * kv..(slot + 1) * kv].copy_from_slice(v);
        }
        self.pushed += 1;
    }

    /// Whether this application's KV lives on the card, allocating it on
    /// first use. Refused once means host for the life of the state.
    pub(crate) fn device(&mut self, kv: usize) -> bool {
        if !self.dev_tried {
            self.dev_tried = true;
            if self.pushed == 0 {
                let bytes = self.cap * kv_row_bytes(self.kvq, kv);
                let k = crate::gpu::alloc(bytes);
                let v = crate::gpu::alloc(bytes);
                match (k, v) {
                    (Some(k), Some(v)) => {
                        self.dev_k = k;
                        self.dev_v = v;
                    }
                    (k, v) => {
                        k.map(crate::gpu::free_ptr);
                        v.map(crate::gpu::free_ptr);
                    }
                }
            }
        }
        self.dev_k != 0
    }

    /// Append `n` rows to the device rings, split at the wrap.
    pub(crate) fn push_device(&mut self, k: &[f32], v: &[f32], kv: usize, n: usize) -> bool {
        let (kb, vb, row) = if self.kvq != 0 {
            let row = kv_row_bytes(self.kvq, kv);
            let pack = if self.kvq == 2 { kv_q8_pack } else { kv_q4_pack };
            let (mut kb, mut vb) = (vec![0u8; n * row], vec![0u8; n * row]);
            for i in 0..n {
                pack(&k[i * kv..(i + 1) * kv], &mut kb[i * row..(i + 1) * row]);
                pack(&v[i * kv..(i + 1) * kv], &mut vb[i * row..(i + 1) * row]);
            }
            (kb, vb, row)
        } else {
            let enc = |x: &[f32]| x.iter().flat_map(|&v| crate::math::f32_to_f16(v).to_le_bytes()).collect::<Vec<u8>>();
            (enc(k), enc(v), kv * 2)
        };
        let mut t = 0;
        while t < n {
            let slot = (self.pushed + t) % self.cap;
            let run = (self.cap - slot).min(n - t);
            let off = (slot * row) as u64;
            if !crate::gpu::loop_kv_put(self.dev_k + off, &kb[t * row..(t + run) * row]) || !crate::gpu::loop_kv_put(self.dev_v + off, &vb[t * row..(t + run) * row]) {
                return false;
            }
            t += run;
        }
        self.pushed += n;
        true
    }

    /// Rows held.
    pub(crate) fn len(&self, kv: usize) -> usize {
        self.k.len() / kv
    }

    /// Start of absolute position `p`'s row.
    pub(crate) fn row(&self, p: usize, kv: usize) -> usize {
        (p % self.cap) * kv
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        crate::gpu::free_ptr(self.dev_k);
        crate::gpu::free_ptr(self.dev_v);
    }
}

pub struct LoopState {
    pub(crate) pos: usize,
    pub(crate) apps: Vec<AppState>,
    pub(crate) ctx: usize,
    /// The convolution histories on the card, per application, for the
    /// device-resident decode step (see `devstep`). Empty until it first runs.
    pub(crate) dev: Vec<DevHist>,
}

/// One application's four convolution histories on the card (attention, MoE,
/// K, V; the host's `*_hist` vectors back to back). When `on_dev` the card's
/// copy is current and the host vectors are stale.
#[derive(Clone, Copy, Default)]
pub(crate) struct DevHist {
    pub(crate) ptr: u64,
    pub(crate) on_dev: bool,
}

impl Drop for LoopState {
    fn drop(&mut self) {
        for h in &self.dev {
            crate::gpu::free_ptr(h.ptr);
        }
    }
}

impl LoopState {
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Bytes of KV and convolution history held.
    pub fn bytes(&self) -> usize {
        self.apps
            .iter()
            .map(|a| {
                let kv = a.k_hist.len() / 3;
                let row = kv_row_bytes(a.kvq, kv);
                let dev = if a.dev_k != 0 { 2 * a.pushed.min(a.cap) * row } else { 0 };
                dev + 4 * (a.k.len() + a.v.len() + a.k_hist.len() + a.v_hist.len() + a.attn_hist.len() + a.mlp_hist.len())
            })
            .sum()
    }
}

/// `x / rms(x) * w`, with the reference's epsilon placement.
pub(crate) fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// `f(row index, row out)` over `out`'s rows of `width`, split over cores
/// when there are enough rows to pay for the threads.
pub(crate) fn par_rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], width: usize, f: F) {
    let n = out.len() / width.max(1);
    let nt = cores().min(n / 16).max(1);
    if nt == 1 {
        for (t, o) in out.chunks_mut(width).enumerate() {
            f(t, o);
        }
        return;
    }
    let per = n.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(per * width).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, o) in part.chunks_mut(width).enumerate() {
                    f(ci * per + k, o);
                }
            });
        }
    });
}

pub(crate) fn rms_rows(x: &[f32], w: Option<&[f32]>, eps: f32, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    par_rows(&mut out, d, |t, o| o.copy_from_slice(&rms(&x[t * d..(t + 1) * d], w, eps)));
    out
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
