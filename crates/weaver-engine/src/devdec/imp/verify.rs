//! Device-resident verification: `n` rows (2..=[`NMAX`]) through every layer in
//! one step, for speculative decoding.
//!
//! A decode step is bound by the expert reads, and a layer's reads for one row
//! are about one miss: issued alone, each waits out a whole read latency. Here
//! a layer routes **all** rows first and announces the union of their experts
//! to the pager in one `begin_layer`, so the misses of `n` tokens overlap — the
//! drive is latency-bound at batch 1 and has the bandwidth for it.
//!
//! Everything else is the single-row step, row by row, with the same kernels
//! (so a verified row computes what a decode step of that row would):
//!
//! * attention appends and attends **per row** in order — row `r` sees the
//!   rows before it and itself, exactly as `r` single steps would;
//! * a GatedDeltaNet layer steps per row and, after every row but the last,
//!   copies its recurrent state and conv history into a device snapshot, so a
//!   rejected tail is undone with one device copy per layer ([`rollback`]);
//! * the MoE runs each row's resident experts as one grouped launch (the
//!   step's own shape) and computes each miss, as it lands, for every row that
//!   selected it.
//!
//! The input is either tokens (the target) or vectors (the MTP head's stack,
//! whose input is a projection), and the head is optional (the MTP absorb pass
//! needs only the residual stream).
//!
//! Not here, by design: deferral, router hints, and the chunked path for a layer
//! that wants more experts than the pager can hold at once. Any of those, or any
//! kernel refusing, returns `None` and the caller verifies on the host.

use super::{dev, expert_one, AttnDev, Bufs, DenseDev, Engine, MlpDev, Parts};
use crate::expert::{ExpertSource, ExpertWeights, Q4Mat};
use crate::gpu::dev::{DevW, Pinned};
use crate::moe::{self, Mlp};

/// Most rows one verification carries (`k + 1` for `k <= 3`).
pub const NMAX: usize = 4;

/// What a verification reads at each row.
pub enum Input<'a> {
    Tokens(&'a [u32]),
    /// `[n x hidden]`.
    Vecs(&'a [f32]),
    /// `[n x 2*hidden]` rows `[embedding ; hidden state]`, already normed: the
    /// MTP head's `fc` projection (`hidden x 2*hidden`, `fc` its host f32
    /// weight, mirrored on the card) runs on the card into the stack's input.
    Cat { cat: &'a [f32], fc: &'a crate::math::W },
}

/// What a verification produced: per-row logits (when asked for) and the
/// per-row residual stream after the last layer, before the final norm.
pub struct Rows {
    pub logits: Vec<Vec<f32>>,
    pub hidden: Vec<f32>,
}

/// The verifier's own buffers, built for one engine.
pub struct Verify {
    key: (usize, (usize, usize)),
    arena: u64,
    snaps: Vec<u64>,
    xs: u64,
    ns: u64,
    cs: u64,
    rl: u64,
    logits: u64,
    pin_in: Pinned,
    pin_out: Pinned,
    pin_ptr: Pinned,
    // Layout.
    in_cs: usize,
    in_fall: usize,
    out_rl: usize,
    out_norm: usize,
    out_kv: usize,
    out_logits: usize,
    out_res: usize,
    rot: usize,
    n_e: usize,
    kv_row: usize,
    ptr_row: usize,
    /// Per layer: `(hist snapshots, state snapshots)`, `NMAX - 1` of each.
    snap_of: Vec<Option<(u64, u64)>>,
    /// Rows of the last verification, for [`rollback`].
    last_rows: usize,
    /// Row-batched buffers, when every layer's MLP is dense: the verification
    /// then reads each weight once for all its rows ([`dense_layers`]).
    dense: Option<DenseBufs>,
    /// Staging for [`Input::Cat`]: device rows, and their offset in `pin_in`.
    cat_dev: u64,
    in_cat: usize,
}

/// `NMAX` rows of one buffer, `stride` floats apart.
#[derive(Clone, Copy)]
struct RowBuf {
    base: u64,
    stride: usize,
}

impl RowBuf {
    fn at(&self, r: usize) -> u64 {
        self.base + (r * self.stride * 4) as u64
    }
}

/// The activation buffers of a row-batched verification (one set per row).
#[derive(Clone, Copy)]
struct DenseBufs {
    arena: u64,
    q: RowBuf,
    k: RowBuf,
    v: RowBuf,
    att: RowBuf,
    y: RowBuf,
    mixed: RowBuf,
    z: RowBuf,
    gdn: RowBuf,
    gu: RowBuf,
    h: RowBuf,
    b: RowBuf,
    a: RowBuf,
    /// `NMAX * max(cols)` floats, for permuted inputs.
    scratch: u64,
}

impl Drop for Verify {
    fn drop(&mut self) {
        dev::sync();
        crate::gpu::free_ptr(self.arena);
        if let Some(d) = self.dense {
            crate::gpu::free_ptr(d.arena);
        }
        if self.cat_dev != 0 {
            crate::gpu::free_ptr(self.cat_dev);
        }
        for p in self.snaps.drain(..) {
            crate::gpu::free_ptr(p);
        }
    }
}

impl DenseBufs {
    /// Buffers for a stack whose every MLP is dense; `None` otherwise (or when
    /// the card has no room, in which case the row-by-row path runs).
    fn new(eng: &Engine, cfg: &crate::cfg::ArchConfig) -> Option<DenseBufs> {
        if std::env::var("WEAVER_VERIFY_BATCH").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let mut inter = 0usize;
        for l in &eng.layers {
            match &l.mlp {
                MlpDev::Dense(d) => inter = inter.max(d.inter),
                _ => return None,
            }
        }
        let hidden = eng.hidden;
        let stride = if cfg.attn_output_gate { 2 * cfg.head_dim } else { cfg.head_dim };
        let (qw, kd, qd) = (cfg.n_heads * stride, cfg.n_kv_heads * cfg.head_dim, cfg.n_heads * cfg.head_dim);
        let vd = cfg.lin_v_heads * cfg.lin_v_dim;
        let nvh = cfg.lin_v_heads;
        let al = |n: usize| n.max(1).div_ceil(64) * 64;
        let sizes = [
            al(qw),
            al(kd),
            al(kd),
            al(qd),
            hidden,
            al(eng.conv_dim),
            al(vd),
            al(vd),
            al(2 * inter),
            al(inter),
            al(nvh),
            al(nvh),
        ];
        let scratch_n = NMAX * [hidden, qd, vd, inter].into_iter().max().unwrap_or(hidden);
        let total: usize = sizes.iter().map(|&n| n * NMAX).sum::<usize>() + scratch_n;
        let arena = crate::gpu::alloc(total * 4)?;
        let mut at = 0usize;
        let mut mk = |stride: usize| {
            let r = RowBuf { base: arena + (at * 4) as u64, stride };
            at += stride * NMAX;
            r
        };
        let q = mk(sizes[0]);
        let k = mk(sizes[1]);
        let v = mk(sizes[2]);
        let att = mk(sizes[3]);
        let y = mk(sizes[4]);
        let mixed = mk(sizes[5]);
        let z = mk(sizes[6]);
        let gdn = mk(sizes[7]);
        let gu = mk(sizes[8]);
        let h = mk(sizes[9]);
        let b = mk(sizes[10]);
        let a = mk(sizes[11]);
        let scratch = arena + (at * 4) as u64;
        Some(DenseBufs { arena, q, k, v, att, y, mixed, z, gdn, gu, h, b, a, scratch })
    }
}

/// `WEAVER_VERIFY_MQA=0` runs each verified row's attention on its own pass over
/// the KV instead of sharing one (`dev::attn_mq`).
fn mqa_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_VERIFY_MQA").map(|v| v != "0").unwrap_or(true))
}

/// `WEAVER_VPROF=1`: ns per stage of the batched verify (a sync after each, so
/// the sum exceeds an unprofiled run). 0 proj, 1 gqa rows, 2 gdn rows, 3 mlp small, 4 head.
pub static VPROF: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn vprof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WEAVER_VPROF").is_some())
}

/// Every layer for `n` rows, with each projection reading its weights once for
/// all rows. Per row, in order: the position-dependent parts (rope, the
/// attention's own append and read, the recurrent step); across rows: the
/// projections. Each projection's output for a row is bit-identical to the
/// single-row step's ([`dev::gemv_n`]), and so is everything else, so a
/// verified row computes exactly what a decode step of that row would.
fn dense_layers(
    eng: &Engine,
    v: &Verify,
    d: DenseBufs,
    cfg: &crate::cfg::ArchConfig,
    cache: &mut crate::attn::KvCache,
    n: usize,
) -> Option<()> {
    let hidden = eng.hidden;
    let (half, conv_dim, taps) = (eng.rope_half, eng.conv_dim, eng.taps);
    let eps = cfg.rms_eps;
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
    let (qw, kd, qd) = (nh * stride, nkv * hd, nh * hd);
    let group = if nkv > 0 { nh / nkv } else { 1 };
    let inv = cfg.rope_attn_factor() / (hd.max(1) as f32).sqrt();
    let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
    let vd = nvh * dv;
    let sc = d.scratch;
    let row = |base: u64, r: usize| base + (r * hidden * 4) as u64;
    let cs_of = |r: usize| v.cs + (r * v.rot * 4) as u64;
    let gm = |w: DevW, rows: usize, cols: usize, x: RowBuf, out: RowBuf| {
        dev::gemv_n(w, rows, cols, x.base, x.stride, out.base, out.stride, n, sc)
    };
    let nrm = RowBuf { base: v.ns, stride: hidden };
    let prof = vprof();
    let mut t = std::time::Instant::now();
    let mut lap = |k: usize| {
        if prof {
            dev::sync();
            VPROF[k].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t = std::time::Instant::now();
        }
    };
    for (i, ld) in eng.layers.iter().enumerate() {
        if !dev::rmsnorm(v.xs, v.ns, ld.input_norm, hidden, n, hidden, eps) {
            return None;
        }
        match &ld.attn {
            AttnDev::Gqa(g) => {
                let c = &cache.layers[i];
                let base = c.len;
                let mut ok = gm(g.q, qw, hidden, nrm, d.q) && gm(g.k, kd, hidden, nrm, d.k) && gm(g.v, kd, hidden, nrm, d.v);
                lap(0);
                for r in 0..n {
                    let (q, k, vv) = (d.q.at(r), d.k.at(r), d.v.at(r));
                    ok = ok
                        && g.q_b.map_or(true, |bb| dev::bias(q, bb, qw))
                        && g.k_b.map_or(true, |bb| dev::bias(k, bb, kd))
                        && g.v_b.map_or(true, |bb| dev::bias(vv, bb, kd))
                        && match g.q_norm {
                            Some((w, true)) => dev::rmsnorm(q, q, w, hd, nh, stride, eps),
                            Some((w, false)) => dev::rmsnorm(q, q, w, qd, 1, qd, eps),
                            None => true,
                        }
                        && match g.k_norm {
                            Some((w, true)) => dev::rmsnorm(k, k, w, hd, nkv, hd, eps),
                            Some((w, false)) => dev::rmsnorm(k, k, w, kd, 1, kd, eps),
                            None => true,
                        };
                    if half > 0 {
                        ok = ok && dev::rope(q, nh, stride, cs_of(r), half) && dev::rope(k, nkv, hd, cs_of(r), half);
                    }
                }
                if !ok {
                    return None;
                }
                // The shared pass reads the KV once for a pair of rows: every row is
                // appended first, then each pair attends together (row r to the first
                // base + r + 1 positions, the block's own causal mask).
                let mqa = mqa_on();
                let mut last_kv = None;
                for r in 0..n {
                    let (q, k, vv) = (d.q.at(r), d.k.at(r), d.v.at(r));
                    let kv = if r == 0 {
                        crate::gpu::kv_decode_append(g.key, c.epoch, nkv, hd, base, k, vv, &c.k, &c.v, c.stable)?
                    } else {
                        crate::gpu::kv_decode_append_next(g.key, c.epoch, nkv, hd, base + r, k, vv)?
                    };
                    if kv.width == crate::attn::KvWidth::I8 && !dev::rotq(q, nh, stride, hd) {
                        return None;
                    }
                    let at = v.out_kv + r * v.kv_row + g.kv_at;
                    if !(dev::d2h(&v.pin_out, at, k, kd) && dev::d2h(&v.pin_out, at + kd, vv, kd)) {
                        return None;
                    }
                    if !mqa {
                        if !dev::attn(q, &kv, nkv, group, hd, stride, inv, cfg.attn_output_gate, d.att.at(r)) {
                            return None;
                        }
                    }
                    last_kv = Some(kv);
                }
                if mqa {
                    let kv = last_kv.as_ref()?;
                    let per = (8 / group.max(1)).max(1);
                    let mut r0 = 0;
                    while r0 < n {
                        let m = per.min(n - r0);
                        let shared = m >= 2
                            && dev::attn_mq(
                                d.q.at(r0),
                                d.q.stride,
                                kv,
                                base + r0 + 1,
                                m,
                                nkv,
                                group,
                                hd,
                                stride,
                                inv,
                                cfg.attn_output_gate,
                                d.att.at(r0),
                                d.att.stride,
                            )? ;
                        if !shared {
                            for r in r0..r0 + m {
                                // A row's own length: the mirror holds the whole block.
                                let kvr = crate::gpu::DevKvView { len: base + r + 1, ..*kv };
                                if !dev::attn(d.q.at(r), &kvr, nkv, group, hd, stride, inv, cfg.attn_output_gate, d.att.at(r)) {
                                    return None;
                                }
                            }
                        }
                        r0 += m;
                    }
                }
                lap(1);
                if !(gm(g.o, hidden, qd, d.att, d.y) && dev::axpy(v.xs, d.y.base, 1.0, n * hidden)) {
                    return None;
                }
                lap(0);
            }
            AttnDev::Gdn(g) => {
                let split = super::super::r2() && dk % 8 == 0 && dk / 8 <= 32 && dk <= 256;
                if !(gm(g.in_qkv, conv_dim, hidden, nrm, d.mixed) && gm(g.in_z, vd, hidden, nrm, d.z)) {
                    return None;
                }
                lap(0);
                for r in 0..n {
                    let mixed = d.mixed.at(r);
                    let ba = match (g.in_b, g.in_a) {
                        (DevW::Bf16(wb), DevW::Bf16(wa)) if split => dev::GdnBa::Weights { wb, wa, xn: row(v.ns, r) },
                        _ => {
                            if !(dev::gemv(g.in_b, nvh, hidden, row(v.ns, r), d.b.at(r), sc)
                                && dev::gemv(g.in_a, nvh, hidden, row(v.ns, r), d.a.at(r), sc))
                            {
                                return None;
                            }
                            dev::GdnBa::Vectors { b: d.b.at(r), a: d.a.at(r) }
                        }
                    };
                    let mut ok = dev::gdn_conv(mixed, g.hist, g.conv_w, conv_dim, taps);
                    ok = ok
                        && if split {
                            dev::gdn_step2(mixed, ba, hidden, g.a_log, g.dt_bias, g.state, d.gdn.at(r), nkh, dk, nvh, dv)
                                && dev::gated_norm(d.gdn.at(r), d.z.at(r), g.norm, nvh, dv, eps)
                        } else {
                            dev::gdn_step(
                                mixed, d.z.at(r), d.b.at(r), d.a.at(r), g.a_log, g.dt_bias, g.norm, g.state,
                                d.gdn.at(r), nkh, dk, nvh, dv, eps,
                            )
                        };
                    if ok && r + 1 < n {
                        let Some((hs, ss)) = v.snap_of[i] else { return None };
                        let hn = eng.hist_len;
                        ok = (hn == 0 || dev::copy(hs + (r * hn * 4) as u64, g.hist, hn))
                            && dev::copy(ss + (r * eng.state_len * 4) as u64, g.state, eng.state_len);
                    }
                    if !ok {
                        return None;
                    }
                }
                lap(2);
                if !(gm(g.out, hidden, vd, d.gdn, d.y) && dev::axpy(v.xs, d.y.base, 1.0, n * hidden)) {
                    return None;
                }
                lap(0);
            }
        }
        // The MLP, every row at once.
        let MlpDev::Dense(m) = &ld.mlp else { return None };
        let inter = m.inter;
        if !dev::rmsnorm(v.xs, v.ns, ld.post_norm, hidden, n, hidden, eps) {
            return None;
        }
        let up = RowBuf { base: d.gu.base + (inter * 4) as u64, stride: d.gu.stride };
        let mut ok = gm(m.gate, inter, hidden, nrm, d.gu) && gm(m.up, inter, hidden, nrm, up);
        for r in 0..n {
            ok = ok && dev::silu_mul(d.gu.at(r), up.at(r), d.h.at(r), inter);
        }
        if !(ok && gm(m.down, hidden, inter, d.h, d.y) && dev::axpy(v.xs, d.y.base, 1.0, n * hidden)) {
            return None;
        }
        lap(3);
    }
    Some(())
}

impl Verify {
    pub fn new(eng: &Engine, cfg: &crate::cfg::ArchConfig) -> Option<Verify> {
        let hidden = eng.hidden;
        let rot = cfg.rotary_dim.max(2);
        let n_e = cfg.n_experts.max(1);
        let vocab = eng.vocab;
        let al = |n: usize| n.div_ceil(64) * 64;
        let sizes = [NMAX * hidden, NMAX * hidden, NMAX * rot, NMAX * n_e, NMAX * vocab];
        let total: usize = sizes.iter().map(|&n| al(n)).sum();
        let arena = crate::gpu::alloc(total * 4)?;
        let mut off = [0u64; 5];
        let mut at = 0usize;
        for (i, &n) in sizes.iter().enumerate() {
            off[i] = arena + (at * 4) as u64;
            at += al(n);
        }
        let mut snaps = Vec::new();
        let mut snap_of = Vec::with_capacity(eng.layers.len());
        let mut fail = false;
        for l in &eng.layers {
            if let AttnDev::Gdn(_) = l.attn {
                let h = dev::zeros(eng.hist_len.max(1) * (NMAX - 1));
                let s = dev::zeros(eng.state_len * (NMAX - 1));
                match (h, s) {
                    (Some(h), Some(s)) => {
                        snaps.push(h);
                        snaps.push(s);
                        snap_of.push(Some((h, s)));
                    }
                    (h, s) => {
                        for p in h.into_iter().chain(s) {
                            crate::gpu::free_ptr(p);
                        }
                        fail = true;
                        break;
                    }
                }
            } else {
                snap_of.push(None);
            }
        }
        let kv_row: usize = eng
            .layers
            .iter()
            .map(|l| match &l.attn {
                AttnDev::Gqa(_) => 2 * cfg.n_kv_heads * cfg.head_dim,
                _ => 0,
            })
            .sum();
        let top_k = eng.max_m.saturating_sub(1).max(1);
        let in_cs = al(NMAX * hidden);
        let in_fall = in_cs + al(NMAX * rot);
        let in_cat = in_fall + NMAX * top_k * hidden;
        let pin_in = Pinned::new(in_cat + NMAX * 2 * hidden);
        let cat_dev = crate::gpu::alloc(NMAX * 2 * hidden * 4).unwrap_or(0);
        let out_rl = 0;
        let out_norm = al(NMAX * n_e);
        let out_kv = out_norm + al(NMAX * hidden);
        let out_logits = out_kv + al(NMAX * kv_row.max(1));
        let out_res = out_logits + al(NMAX * vocab);
        let pin_out = Pinned::new(out_res + NMAX * hidden);
        // Even, so each row's region starts on a u64 slot (`put_u64`).
        let ptr_row = (12 * eng.max_m + eng.max_m.max(64)).div_ceil(2) * 2;
        let pin_ptr = Pinned::new(NMAX * ptr_row);
        let (Some(pin_in), Some(pin_out), Some(pin_ptr), false) = (pin_in, pin_out, pin_ptr, fail) else {
            crate::gpu::free_ptr(arena);
            for p in snaps {
                crate::gpu::free_ptr(p);
            }
            return None;
        };
        let dense = DenseBufs::new(eng, cfg);
        Some(Verify {
            key: (eng.layers_at, eng.sig),
            arena,
            snaps,
            xs: off[0],
            ns: off[1],
            cs: off[2],
            rl: off[3],
            logits: off[4],
            pin_in,
            pin_out,
            pin_ptr,
            in_cs,
            in_fall,
            out_rl,
            out_norm,
            out_kv,
            out_logits,
            out_res,
            rot,
            n_e,
            kv_row,
            ptr_row,
            snap_of,
            last_rows: 0,
            dense,
            cat_dev,
            in_cat,
        })
    }

    /// Whether these buffers were built for `eng`.
    pub fn fits(&self, eng: &Engine) -> bool {
        self.key == (eng.layers_at, eng.sig)
    }
}

/// Undo the tail of the last verification: every GatedDeltaNet layer gets the
/// state it had after row `keep`. Attention needs nothing here — its mirror is
/// cut by length when the host cache is (`LayerCache::stable`).
pub fn rollback(eng: &Engine, v: &mut Verify, keep: usize) -> bool {
    let rows = v.last_rows;
    if rows == 0 || keep >= rows {
        return false;
    }
    if keep + 1 == rows {
        return true;
    }
    for (l, snap) in eng.layers.iter().zip(&v.snap_of) {
        let (AttnDev::Gdn(g), Some((hs, ss))) = (&l.attn, snap) else { continue };
        let hist_n = eng.hist_len;
        let ok = (hist_n == 0 || dev::copy(g.hist, hs + (keep * hist_n * 4) as u64, hist_n))
            && dev::copy(g.state, ss + (keep * eng.state_len * 4) as u64, eng.state_len);
        if !ok {
            return false;
        }
    }
    v.last_rows = keep + 1;
    true
}

/// Verify `n` rows on the device. See the module doc for what it does; `None`
/// leaves the device state possibly advanced, and the caller must treat it as
/// invalid (the host's copy is the last good one).
pub fn run(
    eng: &mut Engine,
    v: &mut Verify,
    parts: Parts<'_>,
    input: Input<'_>,
    want_logits: bool,
    experts: &mut dyn ExpertSource,
) -> Option<Rows> {
    if crate::defer::rank_cut().is_some() {
        return None;
    }
    let Parts { cfg, layers: mlayers, embed, head: _, norm: _, cache, streams: _, depth: _ } = parts;
    // Multi-row verify has no stream residual and gates the GDN with silu.
    if mlayers.iter().any(|l| l.hyper.is_some()) || cfg.lin_gate_sigmoid {
        return None;
    }
    let hidden = eng.hidden;
    let n = match input {
        Input::Tokens(t) => t.len(),
        Input::Vecs(x) => x.len() / hidden,
        Input::Cat { cat, .. } => cat.len() / (2 * hidden),
    };
    if n == 0 || n > NMAX {
        return None;
    }
    let b = eng.b;
    let (vocab, half, conv_dim, taps, max_m) = (eng.vocab, eng.rope_half, eng.conv_dim, eng.taps, eng.max_m);
    let eps = cfg.rms_eps;
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
    let (qw, kd, qd) = (nh * stride, nkv * hd, nh * hd);
    let group = if nkv > 0 { nh / nkv } else { 1 };
    let inv = cfg.rope_attn_factor() / (hd.max(1) as f32).sqrt();
    let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
    let vd = nvh * dv;
    let scratch = b.scratch;
    let row = |base: u64, r: usize, w: usize| base + (r * w * 4) as u64;
    let rb = |r: usize| Bufs { x: row(v.xs, r, hidden), normed: row(v.ns, r, hidden), cs: row(v.cs, r, v.rot), ..b };

    // Every full-attention layer at the same position.
    let mut pos: Option<usize> = None;
    for (i, l) in eng.layers.iter().enumerate() {
        if let AttnDev::Gqa(_) = l.attn {
            let c = &cache.layers[i];
            if c.k.len() != c.len * kd || c.v.len() != c.len * kd {
                return None;
            }
            match pos {
                None => pos = Some(c.len),
                Some(p) if p != c.len => return None,
                _ => {}
            }
        }
    }

    // Inputs and one rope table per row.
    let mut ok = true;
    for r in 0..n {
        let dst = &mut v.pin_in.as_mut_slice()[r * hidden..(r + 1) * hidden];
        match input {
            Input::Tokens(t) => {
                if t[r] as usize >= cfg.vocab {
                    return None;
                }
                embed.row_into(t[r] as usize, hidden, dst);
            }
            Input::Vecs(x) => dst.copy_from_slice(&x[r * hidden..(r + 1) * hidden]),
            Input::Cat { .. } => {}
        }
        ok &= dev::h2d(rb(r).x, &v.pin_in, r * hidden, hidden);
        if let (Some(p), true) = (pos, half > 0) {
            let rd = 2 * half;
            let at = v.in_cs + r * v.rot;
            let tab = &mut v.pin_in.as_mut_slice()[at..at + rd];
            for i in 0..half {
                let f = match cfg.rope_scaling.as_ref() {
                    Some(y) => y.inv_freq(i, rd, cfg.rope_theta),
                    None => cfg.rope_theta.powf(-2.0 * i as f32 / rd as f32),
                };
                let (sin, cos) = ((p + r) as f32 * f).sin_cos();
                tab[i] = cos;
                tab[half + i] = sin;
            }
            ok &= dev::h2d(rb(r).cs, &v.pin_in, at, rd);
        }
    }
    if !ok {
        return None;
    }
    if let Input::Cat { cat, fc } = input {
        let fcw = match fc {
            crate::math::W::F32(w) => dev::weight_f32(w, hidden, 2 * hidden)?,
            crate::math::W::Bf16(w) => dev::weight_bf16(w, hidden, 2 * hidden)?,
            _ => return None,
        };
        if v.cat_dev == 0 {
            return None;
        }
        let at = v.in_cat;
        v.pin_in.as_mut_slice()[at..at + cat.len()].copy_from_slice(cat);
        if !(dev::h2d(v.cat_dev, &v.pin_in, at, cat.len())
            && dev::gemv_n(fcw, hidden, 2 * hidden, v.cat_dev, 2 * hidden, v.xs, hidden, n, 0))
        {
            return None;
        }
    }

    let dense = |d: &DenseDev, bb: Bufs, out: u64| -> bool {
        let inter = d.inter;
        let u = bb.gu + (inter * 4) as u64;
        dev::gemv(d.gate, inter, hidden, bb.normed, bb.gu, scratch)
            && dev::gemv(d.up, inter, hidden, bb.normed, u, scratch)
            && dev::silu_mul(bb.gu, u, bb.h, inter)
            && dev::gemv(d.down, hidden, inter, bb.h, out, scratch)
    };

    let mut mk = super::Marks::new(false);
    let nl = eng.layers.len();
    let mut gqa_seen = 0usize;
    let batched = v.dense;
    if let Some(d) = batched {
        dense_layers(eng, v, d, cfg, cache, n)?;
    }
    for i in 0..nl {
        if batched.is_some() {
            break;
        }
        let ld = &eng.layers[i];
        // ---- the mixer, row by row ----
        for r in 0..n {
            let br = rb(r);
            let mut ok = dev::rmsnorm(br.x, br.normed, ld.input_norm, hidden, 1, hidden, eps);
            match &ld.attn {
                AttnDev::Gqa(g) => {
                    let c = &cache.layers[i];
                    let base = c.len;
                    ok = ok
                        && dev::gemv(g.q, qw, hidden, br.normed, b.q, scratch)
                        && g.q_b.map_or(true, |bb| dev::bias(b.q, bb, qw))
                        && dev::gemv(g.k, kd, hidden, br.normed, b.k, scratch)
                        && g.k_b.map_or(true, |bb| dev::bias(b.k, bb, kd))
                        && dev::gemv(g.v, kd, hidden, br.normed, b.v, scratch)
                        && g.v_b.map_or(true, |bb| dev::bias(b.v, bb, kd));
                    ok = ok
                        && match g.q_norm {
                            Some((w, true)) => dev::rmsnorm(b.q, b.q, w, hd, nh, stride, eps),
                            Some((w, false)) => dev::rmsnorm(b.q, b.q, w, qd, 1, qd, eps),
                            None => true,
                        }
                        && match g.k_norm {
                            Some((w, true)) => dev::rmsnorm(b.k, b.k, w, hd, nkv, hd, eps),
                            Some((w, false)) => dev::rmsnorm(b.k, b.k, w, kd, 1, kd, eps),
                            None => true,
                        };
                    if half > 0 {
                        ok = ok && dev::rope(b.q, nh, stride, br.cs, half) && dev::rope(b.k, nkv, hd, br.cs, half);
                    }
                    if !ok {
                        return None;
                    }
                    let kv = if r == 0 {
                        crate::gpu::kv_decode_append(g.key, c.epoch, nkv, hd, base, b.k, b.v, &c.k, &c.v, c.stable)?
                    } else {
                        crate::gpu::kv_decode_append_next(g.key, c.epoch, nkv, hd, base + r, b.k, b.v)?
                    };
                    if kv.width == crate::attn::KvWidth::I8 && !dev::rotq(b.q, nh, stride, hd) {
                        return None;
                    }
                    let at = v.out_kv + r * v.kv_row + g.kv_at;
                    ok = dev::attn(b.q, &kv, nkv, group, hd, stride, inv, cfg.attn_output_gate, b.att)
                        && dev::d2h(&v.pin_out, at, b.k, kd)
                        && dev::d2h(&v.pin_out, at + kd, b.v, kd)
                        && dev::gemv(g.o, hidden, qd, b.att, b.y, scratch)
                        && dev::axpy(br.x, b.y, 1.0, hidden);
                }
                AttnDev::Gdn(g) => {
                    let split = super::super::r2() && dk % 8 == 0 && dk / 8 <= 32 && dk <= 256;
                    ok = ok
                        && match g.qz.filter(|_| super::super::r2() && b.z == b.mixed + (conv_dim * 4) as u64) {
                            Some((qa, sa, nq, grp)) => dev::q4_grouped(qa, sa, nq, vd, hidden, grp, br.normed, b.mixed),
                            None => {
                                dev::gemv(g.in_qkv, conv_dim, hidden, br.normed, b.mixed, scratch)
                                    && dev::gemv(g.in_z, vd, hidden, br.normed, b.z, scratch)
                            }
                        };
                    let ba = match (g.in_b, g.in_a) {
                        (DevW::Bf16(wb), DevW::Bf16(wa)) if split => dev::GdnBa::Weights { wb, wa, xn: br.normed },
                        _ => {
                            ok = ok
                                && dev::gemv(g.in_b, nvh, hidden, br.normed, b.b, scratch)
                                && dev::gemv(g.in_a, nvh, hidden, br.normed, b.a, scratch);
                            dev::GdnBa::Vectors { b: b.b, a: b.a }
                        }
                    };
                    ok = ok && dev::gdn_conv(b.mixed, g.hist, g.conv_w, conv_dim, taps);
                    ok = ok
                        && if split {
                            dev::gdn_step2(b.mixed, ba, hidden, g.a_log, g.dt_bias, g.state, b.gdn, nkh, dk, nvh, dv)
                                && dev::gated_norm(b.gdn, b.z, g.norm, nvh, dv, eps)
                        } else {
                            dev::gdn_step(
                                b.mixed, b.z, b.b, b.a, g.a_log, g.dt_bias, g.norm, g.state, b.gdn, nkh, dk, nvh,
                                dv, eps,
                            )
                        };
                    // The state after this row, for a rollback to it.
                    if ok && r + 1 < n {
                        let Some((hs, ss)) = v.snap_of[i] else { return None };
                        let hn = eng.hist_len;
                        ok = (hn == 0 || dev::copy(hs + (r * hn * 4) as u64, g.hist, hn))
                            && dev::copy(ss + (r * eng.state_len * 4) as u64, g.state, eng.state_len);
                    }
                    ok = ok && dev::gemv(g.out, hidden, vd, b.gdn, b.y, scratch) && dev::axpy(br.x, b.y, 1.0, hidden);
                }
            }
            if !ok {
                return None;
            }
        }
        if matches!(ld.attn, AttnDev::Gqa(_)) {
            gqa_seen += 1;
        }

        // ---- the MLP: route every row, read the union once ----
        for r in 0..n {
            let br = rb(r);
            if !dev::rmsnorm(br.x, br.normed, ld.post_norm, hidden, 1, hidden, eps) {
                return None;
            }
        }
        match (&ld.mlp, &mlayers[i].mlp) {
            (MlpDev::Dense(d), _) => {
                for r in 0..n {
                    let br = rb(r);
                    if !(dense(d, br, b.y) && dev::axpy(br.x, b.y, 1.0, hidden)) {
                        return None;
                    }
                }
            }
            (MlpDev::Moe { router, shared, shared_gate }, Mlp::Moe(p)) => {
                let e = p.n_experts;
                if e > v.n_e {
                    return None;
                }
                let mut ok = true;
                for r in 0..n {
                    let br = rb(r);
                    let rl = row(v.rl, r, v.n_e);
                    ok = ok
                        && dev::gemv(DevW::F32(*router), e, hidden, br.normed, rl, scratch)
                        && dev::d2h(&v.pin_out, v.out_rl + r * v.n_e, rl, e)
                        && dev::d2h(&v.pin_out, v.out_norm + r * hidden, br.normed, hidden);
                }
                let t0 = std::time::Instant::now();
                if !ok || !dev::sync() {
                    return None;
                }
                super::SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                let mut sels: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(n);
                for r in 0..n {
                    let lg = v.pin_out.as_slice()[v.out_rl + r * v.n_e..v.out_rl + r * v.n_e + e].to_vec();
                    sels.push(moe::route_from_logits(p, lg));
                }
                let mut union: Vec<u32> = sels.iter().flat_map(|(s, _)| s.iter().copied()).collect();
                union.sort_unstable();
                union.dedup();
                if union.len() > experts.layer_capacity().unwrap_or(usize::MAX) {
                    return None;
                }
                let resident: Vec<bool> =
                    union.iter().map(|&x| experts.is_resident(i, x as usize) == Some(true)).collect();
                experts.begin_layer(i, &union);
                let inter = p.inter;
                let groupable = super::super::r2() && hidden % 32 == 0 && inter % 32 == 0;
                let mut nfall = 0usize;
                let in_y = v.in_fall;
                let mut shared_done = vec![false; n];
                // Each row's resident experts, in the step's own order (its sorted
                // selection), as one grouped launch with the shared expert.
                for r in 0..n {
                    let br = rb(r);
                    let (sel, w) = &sels[r];
                    let wt_of = |ex: u32| -> f32 { sel.iter().zip(w).filter(|(s, _)| **s == ex).map(|(_, w)| *w).sum() };
                    let mut wanted = sel.clone();
                    wanted.sort_unstable();
                    wanted.dedup();
                    let xn = v.pin_out.as_slice()[v.out_norm + r * hidden..v.out_norm + (r + 1) * hidden].to_vec();
                    let mut ents: Vec<[u64; 6]> = Vec::with_capacity(max_m);
                    let mut ent_w: Vec<f32> = Vec::with_capacity(max_m);
                    let mut grp = 0usize;
                    for &ex in &wanted {
                        let j = union.binary_search(&ex).ok()?;
                        if !resident[j] {
                            continue;
                        }
                        let ew = experts.expert(i, ex as usize);
                        if let ExpertWeights::Q4(qw) = &ew {
                            if let (Q4Mat::Dev { q: gq, s: gs }, Q4Mat::Dev { q: uq, s: us }, Q4Mat::Dev { q: dq, s: ds }) =
                                (&qw.gate, &qw.up, &qw.down)
                            {
                                let g0 = qw.layout.group;
                                if groupable
                                    && (qw.layout.hidden, qw.layout.inter) == (hidden, inter)
                                    && g0 % 32 == 0
                                    && (grp == 0 || grp == g0)
                                    && ents.len() + 1 < max_m
                                {
                                    grp = g0;
                                    ents.push([*gq, *gs, *uq, *us, *dq, *ds]);
                                    ent_w.push(wt_of(ex));
                                    continue;
                                }
                            }
                        }
                        let (pin_in, mkr) = (&mut v.pin_in, &mut mk);
                        if !expert_one(ew, wt_of(ex), inter, hidden, br, pin_in, in_y, &mut nfall, &xn, mkr) {
                            return None;
                        }
                    }
                    let shared_in = match shared {
                        Some(DenseDev {
                            gate: DevW::Q4 { q: gq, s: gs, group: sg, perm: 0 },
                            up: DevW::Q4 { q: uq, s: us, group: ug, perm: 0 },
                            down: DevW::Q4 { q: dq, s: ds, group: dg, perm: 0 },
                            inter: si,
                        }) if !ents.is_empty() && *si == inter && *sg == grp && *ug == grp && *dg == grp => {
                            ents.push([*gq, *gs, *uq, *us, *dq, *ds]);
                            ent_w.push(1.0);
                            true
                        }
                        _ => false,
                    };
                    if !ents.is_empty() {
                        let m = ents.len();
                        let base = r * v.ptr_row;
                        for (k, en) in ents.iter().enumerate() {
                            let pp = &mut v.pin_ptr;
                            // `put_u64` indexes u64 slots; the row's region starts
                            // at f32 offset `base`, i.e. u64 slot `base / 2`.
                            let s0 = base / 2;
                            pp.put_u64(s0 + 2 * k, en[0]);
                            pp.put_u64(s0 + 2 * k + 1, en[2]);
                            pp.put_u64(s0 + 2 * m + 2 * k, en[1]);
                            pp.put_u64(s0 + 2 * m + 2 * k + 1, en[3]);
                            pp.put_u64(s0 + 4 * m + k, en[4]);
                            pp.put_u64(s0 + 5 * m + k, en[5]);
                        }
                        let wofs = base + 12 * max_m;
                        v.pin_ptr.as_mut_slice()[wofs..wofs + m].copy_from_slice(&ent_w);
                        let c_last = match (shared_in, shared_gate) {
                            (true, Some(gv)) => {
                                ok = ok && dev::gemv(DevW::F32(*gv), 1, hidden, br.normed, b.c, scratch);
                                Some(b.c)
                            }
                            _ => None,
                        };
                        ok = ok
                            && dev::h2d_raw(b.ptrs, &v.pin_ptr, base, 12 * m)
                            && dev::h2d(b.wts, &v.pin_ptr, wofs, m)
                            && dev::q4_grouped(b.ptrs, b.ptrs + (16 * m) as u64, 2 * m, inter, hidden, grp, br.normed, b.gu)
                            && dev::silu_mul_pairs(b.gu, b.h, m, inter)
                            && dev::q4_grouped_x(b.ptrs + (32 * m) as u64, b.ptrs + (40 * m) as u64, m, hidden, inter, grp, b.h, b.ys)
                            && dev::wsum(br.x, b.ys, b.wts, m, hidden, c_last);
                        if !ok {
                            return None;
                        }
                    }
                    shared_done[r] = shared_in;
                }
                // The misses, for every row that selected them, as they land.
                let mut remaining: Vec<u32> =
                    union.iter().zip(&resident).filter(|(_, &res)| !res).map(|(&x, _)| x).collect();
                while let Some(ex) = experts.next_ready(i, &mut remaining) {
                    for r in 0..n {
                        let (sel, w) = &sels[r];
                        let wt: f32 = sel.iter().zip(w).filter(|(s, _)| **s == ex).map(|(_, w)| *w).sum();
                        if !sel.contains(&ex) {
                            continue;
                        }
                        let xn = v.pin_out.as_slice()[v.out_norm + r * hidden..v.out_norm + (r + 1) * hidden].to_vec();
                        let ew = experts.expert(i, ex as usize);
                        if !expert_one(ew, wt, inter, hidden, rb(r), &mut v.pin_in, in_y, &mut nfall, &xn, &mut mk) {
                            return None;
                        }
                    }
                }
                super::PAGER_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                for r in 0..n {
                    if let (false, Some(s)) = (shared_done[r], shared) {
                        let br = rb(r);
                        ok = ok
                            && dense(s, br, b.y)
                            && match shared_gate {
                                Some(gv) => {
                                    dev::gemv(DevW::F32(*gv), 1, hidden, br.normed, b.c, scratch)
                                        && dev::sig_axpy(br.x, b.y, b.c, hidden)
                                }
                                None => dev::axpy(br.x, b.y, 1.0, hidden),
                            };
                    }
                }
                if !ok {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let _ = gqa_seen;

    // ---- the head, and the residual stream for the draft ----
    let mut ok = true;
    if batched.is_some() && want_logits {
        let th = std::time::Instant::now();
        let d = batched.unwrap();
        ok = dev::rmsnorm(v.xs, v.ns, eng.final_norm, hidden, n, hidden, eps)
            && dev::gemv_n(eng.head, vocab, hidden, v.ns, hidden, v.logits, vocab, n, d.scratch);
        for r in 0..n {
            ok = ok
                && dev::d2h(&v.pin_out, v.out_res + r * hidden, rb(r).x, hidden)
                && dev::d2h(&v.pin_out, v.out_logits + r * vocab, row(v.logits, r, vocab), vocab);
        }
        if vprof() {
            dev::sync();
            VPROF[4].fetch_add(th.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    for r in 0..n {
        if batched.is_some() && want_logits {
            break;
        }
        let br = rb(r);
        ok = ok && dev::d2h(&v.pin_out, v.out_res + r * hidden, br.x, hidden);
        if want_logits {
            let lg = row(v.logits, r, vocab);
            ok = ok
                && dev::rmsnorm(br.x, br.normed, eng.final_norm, hidden, 1, hidden, eps)
                && dev::gemv(eng.head, vocab, hidden, br.normed, lg, scratch)
                && dev::d2h(&v.pin_out, v.out_logits + r * vocab, lg, vocab);
        }
    }
    let t0 = std::time::Instant::now();
    if !ok || !dev::sync() {
        return None;
    }
    super::SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

    // The new K/V rows go home, in order: the host cache is the record.
    let out = v.pin_out.as_slice();
    for (i, l) in eng.layers.iter().enumerate() {
        if let AttnDev::Gqa(g) = &l.attn {
            let c = &mut cache.layers[i];
            for r in 0..n {
                let at = v.out_kv + r * v.kv_row + g.kv_at;
                let krow = &out[at..at + kd];
                if c.k.width() == crate::attn::KvWidth::I8 {
                    let mut kr = krow.to_vec();
                    crate::attn::rotate_k_i8(&mut kr);
                    c.k.extend_f32(&kr);
                } else {
                    c.k.extend_f32(krow);
                }
                c.v.extend_f32(&out[at + kd..at + 2 * kd]);
                c.len += 1;
            }
            c.stable = c.len;
        }
    }
    v.last_rows = n;
    let logits = if want_logits {
        (0..n).map(|r| out[v.out_logits + r * vocab..v.out_logits + (r + 1) * vocab].to_vec()).collect()
    } else {
        Vec::new()
    };
    Some(Rows { logits, hidden: out[v.out_res..v.out_res + n * hidden].to_vec() })
}
