//! The device-resident decode step of a depth-mixture model (Inkling).
//!
//! One token, every layer application, on the card: the depth mixture's
//! blocks and partial live in one device buffer, each application's K/V ring
//! is its cache's [`KvRing`](crate::attn::ring::KvRing), its four convolution
//! histories have a device copy (authoritative while decode runs, brought home
//! by [`DepthStep::download`]). The host waits once per layer application, for
//! the router's picks (computed on the card, with the next two applications'
//! picks as the pager's hints); the experts run through the shared source.
//!
//! Op for op this is the looped engine's `devstep` (same kernels, same weight
//! buffers, same routing), so the two produce the same tokens.

use crate::attn::{Attn, KvCache};
use crate::blocks::relattn::RelAttn;
use crate::depth::{DepthNet, LayerDepth};
use crate::expert::ExpertSource;
use crate::gpu::dev::{self, DevW, InkQkv, Pinned};
use crate::math::W;
use crate::model::Layer;
use crate::moe::{MoEParams, Mlp};

/// Most sources a mixture may have (sealed blocks plus the partial).
const MAX_SRC: usize = 16;

/// Several 4-bit matrices of one shape launched as one grid; outputs back to back.
#[derive(Clone, Copy)]
struct Grp {
    qb: u64,
    sb: u64,
    n: usize,
    rows: usize,
    cols: usize,
    group: usize,
}

impl Grp {
    /// `None` unless every matrix is a 4-bit, un-permuted weight of one shape.
    fn of(ws: &[(DevW, usize, usize)], owned: &mut Vec<u64>) -> Option<Grp> {
        let (mut q, mut sc) = (Vec::new(), Vec::new());
        let (mut rows, mut cols, mut group) = (0, 0, 0);
        for (i, &(w, r, c)) in ws.iter().enumerate() {
            let DevW::Q4 { q: qp, s: sp, group: g, perm: 0 } = w else { return None };
            if i == 0 {
                (rows, cols, group) = (r, c, g);
            } else if (r, c, g) != (rows, cols, group) {
                return None;
            }
            q.extend_from_slice(&qp.to_le_bytes());
            sc.extend_from_slice(&sp.to_le_bytes());
        }
        if ws.len() < 2 || cols % 32 != 0 || group % 32 != 0 {
            return None;
        }
        let qb = dev::upload_bytes(&q)?;
        owned.push(qb);
        let sb = dev::upload_bytes(&sc)?;
        owned.push(sb);
        Some(Grp { qb, sb, n: ws.len(), rows, cols, group })
    }

    fn run(&self, x: u64, per_x: bool, out: u64) -> bool {
        dev::q4_group(self.qb, self.sb, self.n, self.rows, self.cols, self.group, x, per_x, out)
    }
}

struct DevCtrl {
    down: DevW,
    gain: DevW,
    forget: DevW,
    rank: usize,
    fg: Option<Grp>,
}

struct DevLayer {
    wq: DevW,
    wk: DevW,
    wv: DevW,
    wr: DevW,
    wg: DevW,
    ws: DevW,
    wo: DevW,
    router: DevW,
    proj_k: Option<DevW>,
    proj_v: Option<DevW>,
    ctrl: Option<[DevCtrl; 4]>,
    qg: Option<Grp>,
    kvg: Option<Grp>,
    pg: Option<Grp>,
    attn_q: u64,
    mlp_q: u64,
    norms: u64,
    norms3: u64,
    mlp_norm: u64,
    qscale: u64,
    rscale: u64,
    kw: u64,
    vw: u64,
    attn_w: u64,
    mlp_w: u64,
    bias: u64,
    table: u64,
}

struct Bufs {
    dep: u64,
    pre: u64,
    bank: u64,
    xs: u64,
    xn: u64,
    msg: u64,
    cat: u64,
    hid: u64,
    g: u64,
    q: u64,
    r: u64,
    sink: u64,
    kraw: u64,
    genk: u64,
    ctx: u64,
    att: u64,
    mi: u64,
    tmp: u64,
    mo: u64,
    scores: u64,
    route: u64,
    hfin: u64,
    logits: u64,
}

struct Pins {
    embed: Pinned,
    route: Pinned,
    logits: Pinned,
    mid: Pinned,
}

/// Each application's four histories on the card, back to back in the order
/// attention output, MoE output, K, V (the looped engine's layout).
#[derive(Clone, Copy, Default)]
struct DevHist {
    ptr: u64,
}

pub(crate) struct DepthStep {
    layers: Vec<DevLayer>,
    /// `[core layer][4][d]` message queries.
    msgq: u64,
    output_q: u64,
    norm: u64,
    unembed: DevW,
    b: Bufs,
    pins: Pins,
    /// The routers of `(layer, next, next + 1)` in one grid, built on first use.
    routers: std::collections::HashMap<(usize, usize, usize), Option<Grp>>,
    hist: Vec<DevHist>,
    owned: Vec<u64>,
}

impl Drop for DepthStep {
    fn drop(&mut self) {
        dev::sync();
        for h in &self.hist {
            crate::gpu::free_ptr(h.ptr);
        }
        for &p in &self.owned {
            crate::gpu::free_ptr(p);
        }
    }
}

fn at(p: u64, floats: usize) -> u64 {
    p + (floats as u64) * 4
}

fn parts_of(l: &Layer) -> Option<(&RelAttn, &LayerDepth, &MoEParams)> {
    let Attn::Rel(ra) = &l.attn else { return None };
    let Mlp::Moe(p) = &l.mlp else { return None };
    Some((ra, l.depth.as_deref()?, p))
}

fn bf16(w: &W, rows: usize, cols: usize) -> Option<DevW> {
    match w {
        W::Bf16(v) => dev::weight_bf16(v, rows, cols),
        _ => None,
    }
}

impl DepthStep {
    /// `None` when something the step needs is not on the card.
    pub(crate) fn build(net: &DepthNet, layers: &[Layer], head: &W, norm: &[f32], vocab: usize, hidden: usize, cache: &KvCache) -> Option<DepthStep> {
        let d = hidden;
        let w = net.conv_width;
        let sched = net.schedule(layers.len());
        if d % 4 != 0 || w > 8 || sched.len() > 4 * MAX_SRC || cache.layers.len() != sched.len() {
            return None;
        }
        let (_, _, p0) = parts_of(layers.first()?)?;
        if p0.top_k > 8 || p0.n_experts > 4096 {
            return None;
        }
        let mut owned: Vec<u64> = Vec::new();
        let built = (|| -> Option<(Vec<DevLayer>, u64, u64, u64, DevW, Bufs)> {
            let up = |v: &[f32], owned: &mut Vec<u64>| -> Option<u64> {
                let p = dev::upload_f32(v)?;
                owned.push(p);
                Some(p)
            };
            let mut dls = Vec::new();
            let mut hmax = 0;
            let mut hdmax = 0;
            let mut kvmax = 0;
            let mut rank = 1;
            for l in layers {
                let (ra, ld, p) = parts_of(l)?;
                let (h, kvh, hd, dr) = (ra.heads, ra.kv_heads, ra.head_dim, ra.d_rel);
                let kv = kvh * hd;
                (hmax, hdmax, kvmax) = (hmax.max(h), hdmax.max(hd), kvmax.max(kv));
                let ctrl = match &ld.ctrl {
                    Some(cs) => {
                        let mut v = Vec::new();
                        for cc in cs.iter() {
                            rank = rank.max(cc.rank);
                            let (gain, forget) = (bf16(&cc.gain, d, cc.rank)?, bf16(&cc.forget, d, cc.rank)?);
                            let fg = Grp::of(&[(gain, d, cc.rank), (forget, d, cc.rank)], &mut owned);
                            v.push(DevCtrl { down: bf16(&cc.down, cc.rank, 2 * d)?, gain, forget, rank: cc.rank, fg });
                        }
                        Some(<[DevCtrl; 4]>::try_from(v).ok()?)
                    }
                    None => None,
                };
                let local = ra.window.is_some();
                let norms: Vec<f32> = ld.norms.iter().flatten().copied().collect();
                let norms3 = if local && ld.ctrl.is_some() { up(&[ld.norms[0].as_slice(), &ld.norms[0], &ld.norms[0]].concat(), &mut owned)? } else { 0 };
                let (wq, wg, wk, wv) = (bf16(&ra.wq, h * hd, d)?, bf16(&ra.wg, h * hd, d)?, bf16(&ra.wk, kv, d)?, bf16(&ra.wv, kv, d)?);
                let proj = |c: &crate::blocks::relattn::ConvW| -> Option<Option<DevW>> {
                    match &c.dynamic {
                        Some((pw, heads)) => bf16(pw, heads * w, d).map(Some),
                        None => Some(None),
                    }
                };
                let (pk, pv) = (proj(&ra.kconv)?, proj(&ra.vconv)?);
                let qg = Grp::of(&[(wq, h * hd, d), (wg, h * hd, d)], &mut owned);
                let kvg = Grp::of(&[(wk, kv, d), (wv, kv, d)], &mut owned);
                let pg = match (pk, pv) {
                    (Some(a), Some(b)) => Grp::of(&[(a, kvh * w, d), (b, kvh * w, d)], &mut owned),
                    _ => None,
                };
                let table = ra.table_dev.load(std::sync::atomic::Ordering::Relaxed);
                let table = if table != 0 { table } else { up(&ra.table, &mut owned)? };
                let bias = match &p.select_bias {
                    Some(b) => up(b, &mut owned)?,
                    None => up(&vec![0.0; p.n_experts], &mut owned)?,
                };
                dls.push(DevLayer {
                    qg,
                    kvg,
                    pg,
                    wq,
                    wk,
                    wv,
                    wr: bf16(&ra.wr, h * dr, d)?,
                    wg,
                    ws: bf16(&ra.ws, h, d)?,
                    wo: bf16(&ra.wo, d, h * hd)?,
                    router: dev::weight_bf16(&ld.router, p.n_experts, d)?,
                    proj_k: pk,
                    proj_v: pv,
                    ctrl,
                    attn_q: match &ld.attn_q {
                        Some(q) => up(q, &mut owned)?,
                        None => 0,
                    },
                    mlp_q: up(&ld.mlp_q, &mut owned)?,
                    norms: up(&norms, &mut owned)?,
                    norms3,
                    mlp_norm: up(&ld.mlp_norm, &mut owned)?,
                    qscale: up(&ra.qscale, &mut owned)?,
                    rscale: up(&ra.rscale, &mut owned)?,
                    kw: up(&ra.kconv.taps, &mut owned)?,
                    vw: up(&ra.vconv.taps, &mut owned)?,
                    attn_w: up(&ld.attn_conv, &mut owned)?,
                    mlp_w: up(&ld.mlp_conv, &mut owned)?,
                    bias,
                    table,
                });
            }
            let mut mq = Vec::new();
            if let Some(lp) = &net.looped {
                for off in 0..(lp.end - lp.start) {
                    let (a, b) = (2 * off, 2 * off + 1);
                    mq.extend_from_slice(&net.msg_q[a * d..(a + 1) * d]);
                    mq.extend_from_slice(&net.msg_kv_q[a * d..(a + 1) * d]);
                    mq.extend_from_slice(&net.msg_kv_q[b * d..(b + 1) * d]);
                    mq.extend_from_slice(&net.msg_q[b * d..(b + 1) * d]);
                }
            }
            let msgq = if mq.is_empty() { 0 } else { up(&mq, &mut owned)? };
            let output_q = up(&net.output_q, &mut owned)?;
            let normp = up(norm, &mut owned)?;
            let unembed = bf16(head, vocab, d)?;
            let dr = parts_of(&layers[0])?.0.d_rel;
            let (ne, k) = (p0.n_experts, p0.top_k);
            let mut z = |n: usize| -> Option<u64> {
                let p = dev::zeros(n)?;
                owned.push(p);
                Some(p)
            };
            let b = Bufs {
                dep: z((MAX_SRC + 1) * d)?,
                pre: z(d)?,
                bank: z(MAX_SRC * d)?,
                xs: z(3 * d)?,
                xn: z(3 * d)?,
                msg: z(4 * d)?,
                cat: z(2 * d)?,
                hid: z(rank)?,
                g: z(2 * d)?,
                q: z(2 * hmax * hdmax)?,
                r: z(hmax * dr)?,
                sink: z(hmax)?,
                kraw: z(2 * kvmax)?,
                genk: z(2 * 64 * w)?,
                ctx: z(hmax * hdmax)?,
                att: z(d)?,
                mi: z(d)?,
                tmp: z(d)?,
                mo: z(d)?,
                scores: z(3 * ne)?,
                route: z(3 * 2 * k)?,
                hfin: z(d)?,
                logits: z(vocab)?,
            };
            Some((dls, msgq, output_q, normp, unembed, b))
        })();
        let Some((layers_d, msgq, output_q, normp, unembed, b)) = built else {
            for p in owned {
                crate::gpu::free_ptr(p);
            }
            return None;
        };
        let k = p0.top_k;
        let pins = (|| Some(Pins { embed: Pinned::new(d)?, route: Pinned::new(3 * 2 * k)?, logits: Pinned::new(vocab)?, mid: Pinned::new(d)? }))();
        let Some(pins) = pins else {
            for p in owned {
                crate::gpu::free_ptr(p);
            }
            return None;
        };
        Some(DepthStep { layers: layers_d, msgq, output_q, norm: normp, unembed, b, pins, routers: Default::default(), hist: Vec::new(), owned })
    }

    /// Every application's ring on the card and its histories uploaded (from
    /// the host cache, which is current).
    pub(crate) fn upload(&mut self, cache: &mut KvCache) -> bool {
        if self.hist.len() != cache.layers.len() {
            self.hist = vec![DevHist::default(); cache.layers.len()];
        }
        for (lc, h) in cache.layers.iter_mut().zip(self.hist.iter_mut()) {
            let Some(ring) = lc.ring.as_mut() else { return false };
            if !ring.device(ring.width) {
                return false;
            }
            let [k, v, a, m] = &lc.hists;
            let n = a.len() + m.len() + k.len() + v.len();
            if h.ptr == 0 {
                match crate::gpu::alloc(n.max(1) * 4) {
                    Some(p) => h.ptr = p,
                    None => return false,
                }
            }
            let mut bytes = Vec::with_capacity(n * 4);
            for x in [a, m, k, v] {
                for f in x.iter() {
                    bytes.extend_from_slice(&f.to_le_bytes());
                }
            }
            if n > 0 && !crate::gpu::copy_in(h.ptr, &bytes) {
                return false;
            }
        }
        true
    }

    /// The histories home (the rings are shared with the host path already).
    pub(crate) fn download(&self, cache: &mut KvCache) -> bool {
        dev::sync();
        for (lc, h) in cache.layers.iter_mut().zip(&self.hist) {
            let [k, v, a, m] = &mut lc.hists;
            let lens = [a.len(), m.len(), k.len(), v.len()];
            let n: usize = lens.iter().sum();
            if n == 0 || h.ptr == 0 {
                continue;
            }
            let mut bytes = vec![0u8; n * 4];
            if !crate::gpu::copy_out(&mut bytes, h.ptr) {
                return false;
            }
            let f: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut o = 0;
            for (x, len) in [a, m, k, v].into_iter().zip(lens) {
                x.copy_from_slice(&f[o..o + len]);
                o += len;
            }
        }
        true
    }

    fn gemv(&self, w: DevW, rows: usize, cols: usize, x: u64, out: u64) -> bool {
        dev::gemv(w, rows, cols, x, out, self.b.tmp)
    }

    /// `out = controller(dest, msg)` followed by the norm weights `nw`.
    fn ctrl(&self, c: &DevCtrl, d: usize, eps: f32, dest: u64, msg: u64, nw: u64, out: u64) -> bool {
        let b = &self.b;
        let f = at(b.g, d);
        dev::ink_cat(dest, msg, d, b.cat)
            && self.gemv(c.down, c.rank, 2 * d, b.cat, b.hid)
            && match &c.fg {
                Some(g) => g.run(b.hid, false, b.g),
                None => self.gemv(c.gain, d, c.rank, b.hid, b.g) && self.gemv(c.forget, d, c.rank, b.hid, f),
            }
            && dev::ink_ctrl_comb(dest, msg, b.g, f, d, nw, eps, out)
    }

    /// One token. `None`: declined before anything changed. A failure once the
    /// first application has written its ring cannot be handed to the host
    /// path (it would write the rows again), so it panics with the card's error.
    pub(crate) fn step(&mut self, net: &DepthNet, layers: &[Layer], cache: &mut KvCache, vocab: usize, d: usize, id: u32, experts: &mut dyn ExpertSource) -> Option<Vec<f32>> {
        let pos = cache.layers.iter().filter_map(|l| l.ring.as_ref()).map(|r| r.pushed).max().unwrap_or(0);
        if cache.max_seq > 0 && pos + 1 > cache.max_seq {
            return None;
        }
        let x = crate::math::rms(&(net.embed)(id).ok()?, Some(&net.embed_norm), net.eps);
        self.pins.embed.as_mut_slice().copy_from_slice(&x);
        if !dev::h2d(self.b.dep, &self.pins.embed, 0, d) {
            return None;
        }
        let sched = net.schedule(layers.len());
        let mut nb = 0usize;
        let mut app = 0usize;
        let mut run = |me: &mut DepthStep, nb: &mut usize, i: usize, bank: Option<usize>, mq: Option<u64>, app: &mut usize| -> bool {
            let next = [sched.get(*app + 1).copied(), sched.get(*app + 2).copied()];
            let ok = me.layer(net, layers, i, cache, *app, nb, bank, mq, pos, next, experts);
            assert!(ok, "device step failed at layer {i} (application {}): {}", *app, crate::gpu::last_error());
            *app += 1;
            ok
        };
        let b_dep = self.b.dep;
        match net.looped.clone() {
            None => {
                for i in 0..layers.len() {
                    if !run(self, &mut nb, i, None, None, &mut app) {
                        return None;
                    }
                }
            }
            Some(l) => {
                for i in 0..l.start {
                    if !run(self, &mut nb, i, None, None, &mut app) {
                        return None;
                    }
                }
                let pre_nb = nb;
                assert!(dev::copy(self.b.pre, at(b_dep, nb * d), d), "prelude copy: {}", crate::gpu::last_error());
                for pass in 0..l.passes {
                    let mut bank = None;
                    if pass > 0 {
                        // The previous pass's blocks and partial are the message
                        // bank; the state restarts from the prelude.
                        let n = nb - pre_nb;
                        assert!(dev::copy(self.b.bank, at(b_dep, (pre_nb + 1) * d), n * d) && dev::copy(at(b_dep, pre_nb * d), self.b.pre, d), "bank copy: {}", crate::gpu::last_error());
                        nb = pre_nb;
                        bank = Some(n);
                    }
                    for (off, i) in (l.start..l.end).enumerate() {
                        let mq = bank.map(|_| at(self.msgq, off * 4 * d));
                        if !run(self, &mut nb, i, bank, mq, &mut app) {
                            return None;
                        }
                    }
                }
                for i in l.end..layers.len() {
                    if !run(self, &mut nb, i, None, None, &mut app) {
                        return None;
                    }
                }
            }
        }
        for c in cache.layers.iter_mut() {
            c.len = pos + 1;
        }
        let b = &self.b;
        let ok = dev::ink_mix(b.dep, nb + 1, d, self.output_q, 1, net.normalize_values, self.norm, net.eps, b.hfin)
            && dev::gemv(self.unembed, vocab, d, b.hfin, b.logits, b.tmp)
            && dev::ink_softcap(b.logits, vocab, net.unpadded_vocab.min(vocab), net.softcap)
            && dev::d2h(&self.pins.logits, 0, b.logits, vocab)
            && dev::sync();
        assert!(ok, "device step failed at the head: {}", crate::gpu::last_error());
        Some(self.pins.logits.as_slice().to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&mut self, net: &DepthNet, layers: &[Layer], i: usize, cache: &mut KvCache, app: usize, nb: &mut usize, bank: Option<usize>, mq: Option<u64>, pos: usize, next: [Option<usize>; 2], experts: &mut dyn ExpertSource) -> bool {
        let (ra, _ld, p) = match parts_of(&layers[i]) {
            Some(x) => x,
            None => return false,
        };
        let dl = &self.layers[i];
        let b = &self.b;
        let d = ra.hidden;
        let (h, kvh, hd, dr, w) = (ra.heads, ra.kv_heads, ra.head_dim, ra.d_rel, net.conv_width);
        let kv = kvh * hd;
        let local = ra.window.is_some();
        let nq = if local { 1 } else { 3 };
        let ctrl_on = bank.is_some();
        let eps = net.eps;
        let lc = &mut cache.layers[app];
        let hist = self.hist[app].ptr;
        let [hk, hv, ha, _hm] = &lc.hists;
        let (o_attn, o_mlp, o_k, o_v) = (0usize, ha.len(), ha.len() + lc.hists[3].len(), ha.len() + lc.hists[3].len() + hk.len());
        let _ = hv;
        let Some(ring) = lc.ring.as_mut() else { return false };

        // 1. Attention inputs: the mixture, the loop's controllers, the norms.
        let mut ok = if dl.attn_q != 0 {
            let (nw, out) = if ctrl_on { (0, b.xs) } else { (dl.norms, b.xn) };
            dev::ink_mix(b.dep, *nb + 1, d, dl.attn_q, nq, net.normalize_values, nw, eps, out)
        } else {
            dev::ink_rmsw(at(b.dep, *nb * d), dl.norms, d, nq, eps, b.xn)
        };
        if let (Some(nbank), Some(mqo), Some(ctrl)) = (bank, mq, &dl.ctrl) {
            ok = ok && dev::ink_mix(b.bank, nbank, d, mqo, 4, true, 0, eps, b.msg);
            for k in 0..3 {
                let dest = at(b.xs, if local { 0 } else { k * d });
                let nw = if local { at(dl.norms3, k * d) } else { at(dl.norms, k * d) };
                ok = ok && self.ctrl(&ctrl[k], d, eps, dest, at(b.msg, k * d), nw, at(b.xn, k * d));
            }
        }
        let (xq, xk, xv) = if local && !ctrl_on { (b.xn, b.xn, b.xn) } else { (b.xn, at(b.xn, d), at(b.xn, 2 * d)) };

        // 2. Projections, and the dynamic taps of the K/V convolutions.
        let (gate, vraw, genv) = (at(b.q, h * hd), at(b.kraw, kv), at(b.genk, kvh * w));
        ok = ok
            && match &dl.qg {
                Some(g) => g.run(xq, false, b.q),
                None => self.gemv(dl.wq, h * hd, d, xq, b.q) && self.gemv(dl.wg, h * hd, d, xq, gate),
            }
            && self.gemv(dl.wr, h * dr, d, xq, b.r)
            && self.gemv(dl.ws, h, d, xq, b.sink);
        let same_kv = local && !ctrl_on;
        ok = ok
            && match &dl.kvg {
                Some(g) => g.run(xk, !same_kv, b.kraw),
                None => self.gemv(dl.wk, kv, d, xk, b.kraw) && self.gemv(dl.wv, kv, d, xv, vraw),
            };
        if let (Some(pk), Some(pv)) = (dl.proj_k, dl.proj_v) {
            ok = ok
                && match &dl.pg {
                    Some(g) => g.run(xk, true, b.genk),
                    None => self.gemv(pk, kvh * w, d, xk, b.genk) && self.gemv(pv, kvh * w, d, xv, genv),
                };
        }
        if !ok {
            return false;
        }

        // 3. Convolve K and V, clip and norm, write the ring.
        let tau = if local { 1.0 } else { crate::blocks::relattn::log_tau(pos, ra.log_alpha, ra.log_floor) };
        let slot = ring.pushed % ring.cap;
        let prep = InkQkv {
            h,
            kvh,
            hd,
            dr,
            width: w,
            dynamic: dl.proj_k.is_some(),
            q4: ring.kvq,
            value_norm: ra.value_norm,
            qk_clip: ra.qk_clip,
            rel_clip: ra.rel_clip,
            tau,
            eps,
            slot,
            cap: ring.cap,
        };
        if !dev::ink_qkv(&prep, b.q, dl.qscale, b.r, dl.rscale, b.kraw, vraw, b.genk, genv, dl.kw, dl.vw, at(hist, o_k), at(hist, o_v), ring.dev_k, ring.dev_v) {
            return false;
        }
        ring.pushed += 1;

        // 4. Attention over the ring, the sigmoid gate, the output projection.
        let geom = [h, kvh, hd, dr, ra.extent, ra.window.unwrap_or(0), ring.cap, pos, ring.first_kept(), ring.kvq as usize];
        let scale = (hd as f32).powf(-0.5);
        if !(dev::ink_attn(b.q, b.r, b.sink, ring.dev_k, ring.dev_v, dl.table, geom, scale, b.ctx) && dev::ink_gate(b.ctx, gate, h * hd) && self.gemv(dl.wo, d, h * hd, b.ctx, b.att)) {
            return false;
        }

        // 5. Attention convolution; seal a block or add to the partial.
        let ld = layers[i].depth.as_deref().expect("depth layer");
        let ok = if ld.boundary {
            let r = dev::ink_conv_static(b.att, at(hist, o_attn), dl.attn_w, d, w, 0, at(b.dep, (*nb + 1) * d));
            *nb += 1;
            r
        } else {
            dev::ink_conv_static(b.att, at(hist, o_attn), dl.attn_w, d, w, 1, at(b.dep, *nb * d))
        };
        if !ok {
            return false;
        }

        // 6. MoE input: the mixture (and the controller), normed.
        let ok = match (bank, &dl.ctrl) {
            (Some(_), Some(ctrl)) => dev::ink_mix(b.dep, *nb + 1, d, dl.mlp_q, 1, net.normalize_values, 0, eps, b.tmp) && self.ctrl(&ctrl[3], d, eps, b.tmp, at(b.msg, 3 * d), dl.mlp_norm, b.mi),
            _ => dev::ink_mix(b.dep, *nb + 1, d, dl.mlp_q, 1, net.normalize_values, dl.mlp_norm, eps, b.mi),
        };
        if !ok {
            return false;
        }

        // 7. Routing on the card, with the next applications' (the hints);
        // the picks come home.
        let (ne, k) = (p.n_experts, p.top_k);
        let ahead: Vec<usize> = if experts.wants_hints() { next.into_iter().flatten().collect() } else { Vec::new() };
        let key = (i, ahead.first().copied().unwrap_or(usize::MAX), ahead.get(1).copied().unwrap_or(usize::MAX));
        let grp = match self.routers.get(&key) {
            Some(g) => *g,
            None => {
                let ws: Vec<(DevW, usize, usize)> = std::iter::once(i).chain(ahead.iter().copied()).map(|j| (self.layers[j].router, ne, d)).collect();
                let g = Grp::of(&ws, &mut self.owned);
                self.routers.insert(key, g);
                g
            }
        };
        let (b, dl) = (&self.b, &self.layers[i]);
        let biases: Vec<u64> = std::iter::once(i).chain(ahead.iter().copied()).map(|j| self.layers[j].bias).collect();
        let ok = match grp {
            Some(g) => g.run(b.mi, false, b.scores),
            None => std::iter::once(&i).chain(ahead.iter()).enumerate().all(|(v, &j)| self.gemv(self.layers[j].router, ne, d, b.mi, at(b.scores, v * ne))),
        };
        let words = (1 + ahead.len()) * 2 * k;
        if !(ok && dev::ink_route(b.scores, &biases, ne, k, p.scale, p.select_bias.is_some(), b.route) && dev::d2h(&self.pins.route, 0, b.route, words) && dev::sync()) {
            return false;
        }
        let rw: Vec<u32> = self.pins.route.as_slice()[..words].iter().map(|v| v.to_bits()).collect();
        let picked: Vec<u32> = rw[..k].to_vec();
        let weights: Vec<f32> = rw[k..2 * k].iter().map(|&v| f32::from_bits(v)).collect();
        for (s, &j) in ahead.iter().enumerate() {
            let base = (s + 1) * 2 * k;
            experts.hint_layer(j, &rw[base..base + k]);
        }

        // 8. The experts (queued, not waited for), then the MoE convolution into the partial.
        let (mi, mo) = (b.mi, b.mo);
        let ran = experts.moe_dev(i, &picked, &weights, mi, mo, 1) == Some(true);
        if !ran {
            // The pool could not serve this application: finish it on the host.
            if !(dev::d2h(&self.pins.mid, 0, mi, d) && dev::sync()) {
                return false;
            }
            let x = self.pins.mid.as_slice().to_vec();
            let Some(y) = experts.host_moe(i, &picked, &weights, &x) else { return false };
            self.pins.mid.as_mut_slice().copy_from_slice(&y);
            if !dev::h2d(mo, &self.pins.mid, 0, d) {
                return false;
            }
        }
        let _ = dl;
        dev::ink_conv_static(mo, at(hist, o_mlp), self.layers[i].mlp_w, d, w, 1, at(self.b.dep, *nb * d))
    }
}
