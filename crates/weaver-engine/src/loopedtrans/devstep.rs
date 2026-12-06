//! The device-resident decode step (one token).
//!
//! The host path ([`LoopModel::layer`]) round-trips every projection and does
//! the depth mixture, controllers, norms, convolutions, routing and softcap on
//! the CPU: ~800 stream syncs and ~50 ms of glue a token. Here the residual
//! stream (the depth mixture's blocks), the four convolution histories, the
//! loop's message bank and every intermediate of a layer stay on the card; a
//! layer is queued without waiting, and the one readback is the router's
//! choice (a few words) which the expert pager needs. The host path stays the
//! reference (`WEAVER_LOOP_DEVSTEP=0` selects it) and the tests compare the two
//! layer by layer and end to end.
//!
//! Residual-stream layout on the card: `dep` holds slot `s` at `s * d`; slots
//! `0..nb` are the sealed blocks and slot `nb` is the running partial, so the
//! mixture's sources are contiguous and sealing a block is `nb += 1` with the
//! next partial written to the next slot (no copy). At each loop pass the
//! previous pass's blocks are copied once to `bank`, and the prelude's partial is
//! restored from `pre`.
use super::*;
use crate::gpu::dev::{self, DevW, InkQkv, Pinned};

use std::io;
use std::sync::Mutex;

/// Most sources a mixture may have (sealed blocks plus the partial).
const MAX_SRC: usize = 16;

/// Several 4-bit matrices of one shape launched as one grid (`wg_d_q4_grouped`);
/// the outputs land back to back.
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
        let mut q = Vec::new();
        let mut sc = Vec::new();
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
    /// gain and forget in one grid (they read the same hidden row).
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
    /// wq and wg (one input, one shape); wk and wv; the dynamic taps' projections.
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
    f: u64,
    q: u64,
    r: u64,
    gate: u64,
    sink: u64,
    kraw: u64,
    vraw: u64,
    genk: u64,
    genv: u64,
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

/// `WEAVER_DEVSTEP_PROF=1`: GPU time per stage (events on the compute stream),
/// summed over tokens and printed when the model drops.
#[derive(Default)]
struct StageProf {
    marks: Vec<&'static str>,
    total: std::collections::BTreeMap<&'static str, (f64, u64)>,
    tokens: u64,
}

/// How many layers ahead the card copy-ahead reaches (`WEAVER_LOOP_VRAM_PF_AHEAD`, default 2).
fn vpf_ahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("WEAVER_LOOP_VRAM_PF_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WEAVER_DEVSTEP_PROF").is_some())
}

pub(crate) struct DevDecode {
    sprof: Mutex<StageProf>,
    layers: Vec<DevLayer>,
    /// `[core layer][4][d]` message queries, in the order `forward_chunk` builds them.
    msgq: u64,
    output_q: u64,
    norm: u64,
    unembed: DevW,
    b: Bufs,
    pins: Mutex<Pins>,
    /// The routers of `(layer, next, next + 1)` in one grid, built on first use.
    routers: Mutex<std::collections::HashMap<(usize, usize, usize), Option<Grp>>>,
    owned: Mutex<Vec<u64>>,
}

impl Drop for DevDecode {
    fn drop(&mut self) {
        let sp = self.sprof.lock().expect("stage prof");
        if sp.tokens > 0 {
            eprintln!("device step, GPU time per token by stage ({} tokens; includes any idle gap before a stage):", sp.tokens);
            let mut rows: Vec<_> = sp.total.iter().collect();
            rows.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            for (n, (ms, k)) in rows {
                eprintln!("  {n:<22} {:7.3} ms  ({:.1} launches' worth of intervals)", ms / sp.tokens as f64, *k as f64 / sp.tokens as f64);
            }
        }
        drop(sp);
        for &p in self.owned.lock().expect("owned").iter() {
            crate::gpu::free_ptr(p);
        }
    }
}

/// `WEAVER_LOOP_DEVSTEP=0` keeps decode on the host-glue path.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_LOOP_DEVSTEP").map_or(true, |v| v != "0"))
}

/// Bytes of card memory the step's scratch and a state's histories take, so the
/// expert pool can leave room for them.
pub(crate) fn reserve_bytes(cfg: &LoopConfig) -> usize {
    let d = cfg.hidden;
    let kv = cfg.kv_heads * cfg.head_dim;
    let per_state = cfg.schedule().len() * (6 * d + 6 * kv) * 4;
    (cfg.vocab + 4 * MAX_SRC * d + 64 * d + 64 * cfg.heads * cfg.head_dim) * 4 + per_state + (2 << 20)
}

fn at(p: u64, floats: usize) -> u64 {
    p + (floats as u64) * 4
}

fn ck(ok: bool, what: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(bad(format!("device step: {what} failed: {}", crate::gpu::last_error())))
    }
}

/// Bring every state's convolution histories back to the host (before a path
/// that reads the host copies).
pub(crate) fn hists_to_host(st: &mut LoopState) {
    if !st.dev.iter().any(|h| h.on_dev) {
        return;
    }
    let _ = dev::sync();
    for (a, h) in st.apps.iter_mut().zip(st.dev.iter_mut()) {
        if !h.on_dev {
            continue;
        }
        let lens = [a.attn_hist.len(), a.mlp_hist.len(), a.k_hist.len(), a.v_hist.len()];
        let mut bytes = vec![0u8; lens.iter().sum::<usize>() * 4];
        if crate::gpu::copy_out(&mut bytes, h.ptr) {
            let f: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut o = 0;
            for (v, n) in [&mut a.attn_hist, &mut a.mlp_hist, &mut a.k_hist, &mut a.v_hist].into_iter().zip(lens) {
                v.copy_from_slice(&f[o..o + n]);
                o += n;
            }
            h.on_dev = false;
        }
    }
}

impl DevDecode {
    /// `None` when something the step needs is not on the card (a projection
    /// without a device copy, the KV rings, the expert pool); decode then keeps
    /// the host-glue path.
    pub(crate) fn build(m: &LoopModel) -> Option<DevDecode> {
        if !enabled() || !m.on_gpu || !m.gpu_attention() || m.gpu_experts.is_none() || !crate::gpu::init() {
            return None;
        }
        let c = &m.cfg;
        let d = c.hidden;
        if c.hidden % 4 != 0 || c.conv_width > 8 || c.top_k > 8 || c.n_experts > 4096 || c.schedule().len() > 4 * MAX_SRC {
            return None;
        }
        let owned: std::cell::RefCell<Vec<u64>> = std::cell::RefCell::new(Vec::new());
        let ok = (|| -> Option<(Vec<DevLayer>, u64, u64, u64, DevW, Bufs)> {
            let up = |v: &[f32]| -> Option<u64> {
                let p = dev::upload_f32(v)?;
                owned.borrow_mut().push(p);
                Some(p)
            };
            let w = |l: &Lin| dev::weight_bf16(&l.w, l.rows, l.cols);
            let mut layers = Vec::new();
            for l in &m.layers {
                let conv_w = |cv: &Conv| match cv {
                    Conv::Static { w, .. } => w.clone(),
                    Conv::Dynamic { static_w, .. } => static_w.clone(),
                };
                let proj = |cv: &Conv| -> Option<Option<DevW>> {
                    match cv {
                        Conv::Dynamic { proj, .. } => w(proj).map(Some),
                        Conv::Static { .. } => Some(None),
                    }
                };
                let ctrl = match &l.ctrl {
                    Some(cs) => {
                        let mut v = Vec::new();
                        for cc in cs {
                            let (gain, forget) = (w(&cc.gain)?, w(&cc.forget)?);
                            let fg = Grp::of(&[(gain, cc.gain.rows, cc.gain.cols), (forget, cc.forget.rows, cc.forget.cols)], &mut owned.borrow_mut());
                            v.push(DevCtrl { down: w(&cc.down)?, gain, forget, rank: cc.down.rows, fg });
                        }
                        Some(<[DevCtrl; 4]>::try_from(v).ok()?)
                    }
                    None => None,
                };
                let norms: Vec<f32> = l.norms.iter().flatten().copied().collect();
                let norms3 = if l.local && l.ctrl.is_some() { up(&[l.norms[0].as_slice(), &l.norms[0], &l.norms[0]].concat())? } else { 0 };
                let (wq, wg, wk, wv) = (w(&l.wq)?, w(&l.wg)?, w(&l.wk)?, w(&l.wv)?);
                let (pk, pv) = (proj(&l.kconv)?, proj(&l.vconv)?);
                let dims = |l: &Lin| (l.rows, l.cols);
                let qg = Grp::of(&[(wq, dims(&l.wq).0, dims(&l.wq).1), (wg, dims(&l.wg).0, dims(&l.wg).1)], &mut owned.borrow_mut());
                let kvg = Grp::of(&[(wk, dims(&l.wk).0, dims(&l.wk).1), (wv, dims(&l.wv).0, dims(&l.wv).1)], &mut owned.borrow_mut());
                let pg = match (pk, pv, &l.kconv, &l.vconv) {
                    (Some(a), Some(b2), Conv::Dynamic { proj: p1, .. }, Conv::Dynamic { proj: p2, .. }) => Grp::of(&[(a, p1.rows, p1.cols), (b2, p2.rows, p2.cols)], &mut owned.borrow_mut()),
                    _ => None,
                };
                layers.push(DevLayer {
                    qg,
                    kvg,
                    pg,
                    wq,
                    wk,
                    wv,
                    wr: w(&l.wr)?,
                    wg,
                    ws: w(&l.ws)?,
                    wo: w(&l.wo)?,
                    router: w(&l.router)?,
                    proj_k: pk,
                    proj_v: pv,
                    ctrl,
                    attn_q: match &l.attn_q {
                        Some(q) => up(q)?,
                        None => 0,
                    },
                    mlp_q: up(&l.mlp_q)?,
                    norms: up(&norms)?,
                    norms3,
                    mlp_norm: up(&l.mlp_norm)?,
                    qscale: up(&l.qscale)?,
                    rscale: up(&l.rscale)?,
                    kw: up(&conv_w(&l.kconv))?,
                    vw: up(&conv_w(&l.vconv))?,
                    attn_w: up(&conv_w(&l.attn_conv))?,
                    mlp_w: up(&conv_w(&l.mlp_conv))?,
                    bias: up(&l.router_bias)?,
                });
            }
            // Message queries per core layer, ordered as `forward_chunk` builds them.
            let mut mq = Vec::new();
            if let Some(lp) = &c.looped {
                for off in 0..(lp.end - lp.start) {
                    let (a, b) = (2 * off, 2 * off + 1);
                    mq.extend_from_slice(&m.msg_q[a * d..(a + 1) * d]);
                    mq.extend_from_slice(&m.msg_kv_q[a * d..(a + 1) * d]);
                    mq.extend_from_slice(&m.msg_kv_q[b * d..(b + 1) * d]);
                    mq.extend_from_slice(&m.msg_q[b * d..(b + 1) * d]);
                }
            }
            let msgq = if mq.is_empty() { 0 } else { up(&mq)? };
            let output_q = up(&m.output_q)?;
            let norm = up(&m.norm)?;
            let unembed = w(&m.unembed)?;
            let hmax = c.heads.max(c.local_heads);
            let hdmax = c.head_dim.max(c.local_head_dim);
            let kvmax = (c.kv_heads * c.head_dim).max(c.local_kv_heads * c.local_head_dim);
            let rank = m.layers.iter().filter_map(|l| l.ctrl.as_ref()).map(|cs| cs[0].down.rows).max().unwrap_or(1);
            let z = |n: usize| -> Option<u64> {
                let p = dev::zeros(n)?;
                owned.borrow_mut().push(p);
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
                f: 0,
                q: z(2 * hmax * hdmax)?,
                r: z(hmax * c.d_rel)?,
                gate: 0,
                sink: z(hmax)?,
                kraw: z(2 * kvmax)?,
                vraw: 0,
                genk: z(2 * 64 * c.conv_width)?,
                genv: 0,
                ctx: z(hmax * hdmax)?,
                att: z(d)?,
                mi: z(d)?,
                tmp: z(d)?,
                mo: z(d)?,
                scores: z(3 * c.n_experts)?,
                route: z(3 * 2 * c.top_k)?,
                hfin: z(d)?,
                logits: z(c.vocab)?,
            };
            Some((layers, msgq, output_q, norm, unembed, b))
        })();
        let owned = owned.into_inner();
        let Some((layers, msgq, output_q, norm, unembed, b)) = ok else {
            for p in owned {
                crate::gpu::free_ptr(p);
            }
            return None;
        };
        let pins = (|| Some(Pins { embed: Pinned::new(d)?, route: Pinned::new(3 * 2 * c.top_k)?, logits: Pinned::new(c.vocab)?, mid: Pinned::new(d)? }))();
        let Some(pins) = pins else {
            for p in owned {
                crate::gpu::free_ptr(p);
            }
            return None;
        };
        Some(DevDecode { sprof: Mutex::new(StageProf::default()), layers, msgq, output_q, norm, unembed, b, pins: Mutex::new(pins), routers: Mutex::new(Default::default()), owned: Mutex::new(owned) })
    }

    /// Make sure every application's history is on the card and current.
    fn prepare(&self, m: &LoopModel, st: &mut LoopState) -> bool {
        // The KV rings: decided once per application, at first use.
        for (a, &(i, _)) in st.apps.iter_mut().zip(m.cfg.schedule().iter()) {
            let (_, kvh, hd) = m.cfg.geom(i);
            if !a.device(kvh * hd) {
                return false;
            }
        }
        if st.dev.len() != st.apps.len() {
            st.dev = vec![DevHist::default(); st.apps.len()];
        }
        for (a, h) in st.apps.iter().zip(st.dev.iter_mut()) {
            let n = a.attn_hist.len() + a.mlp_hist.len() + a.k_hist.len() + a.v_hist.len();
            if h.ptr == 0 {
                match crate::gpu::alloc(n * 4) {
                    Some(p) => h.ptr = p,
                    None => return false,
                }
            }
            if !h.on_dev {
                let mut bytes = Vec::with_capacity(n * 4);
                for v in [&a.attn_hist, &a.mlp_hist, &a.k_hist, &a.v_hist] {
                    for x in v.iter() {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                }
                if !crate::gpu::copy_in(h.ptr, &bytes) {
                    return false;
                }
                h.on_dev = true;
            }
        }
        true
    }

    fn mark(&self, name: &'static str) {
        if prof_on() {
            let mut sp = self.sprof.lock().expect("stage prof");
            if dev::prof_mark(sp.marks.len()) {
                sp.marks.push(name);
            }
        }
    }

    fn flush_marks(&self) {
        let mut sp = self.sprof.lock().expect("stage prof");
        if sp.marks.len() > 1 {
            for i in 1..sp.marks.len() {
                let ms = dev::prof_between(i - 1, i) as f64;
                let n = sp.marks[i];
                let e = sp.total.entry(n).or_insert((0.0, 0));
                e.0 += ms;
                e.1 += 1;
            }
            sp.tokens += 1;
        }
        sp.marks.clear();
    }

    fn gemv(&self, w: DevW, rows: usize, cols: usize, x: u64, out: u64) -> io::Result<()> {
        ck(dev::gemv(w, rows, cols, x, out, self.b.tmp), "projection")
    }

    /// `out = controller(dest, msg)` followed by the norm weights `nw`.
    fn ctrl(&self, m: &LoopModel, c: &DevCtrl, dest: u64, msg: u64, nw: u64, out: u64) -> io::Result<()> {
        let d = m.cfg.hidden;
        let b = &self.b;
        ck(dev::ink_cat(dest, msg, d, b.cat), "controller cat")?;
        self.gemv(c.down, c.rank, 2 * d, b.cat, b.hid)?;
        let f = at(b.g, d);
        match &c.fg {
            Some(g) => ck(g.run(b.hid, false, b.g), "controller gain/forget")?,
            None => {
                self.gemv(c.gain, d, c.rank, b.hid, b.g)?;
                self.gemv(c.forget, d, c.rank, b.hid, f)?;
            }
        }
        ck(dev::ink_ctrl_comb(dest, msg, b.g, f, d, nw, m.cfg.eps, out), "controller combine")
    }

    /// Run one token. `Ok(None)`: not handled, nothing touched; use the host path.
    pub(crate) fn step(&self, m: &LoopModel, st: &mut LoopState, id: u32, want: bool, passes: usize) -> io::Result<Option<Option<Vec<f32>>>> {
        let c = &m.cfg;
        let d = c.hidden;
        if st.pos + 1 > st.ctx {
            return Err(bad(format!("context full ({} tokens)", st.ctx)));
        }
        if !self.prepare(m, st) {
            return Ok(None);
        }
        let mut pins = self.pins.lock().expect("device step pins");
        let b = &self.b;
        let pos = st.pos;
        // Embedding: host-side row read, RMS, then onto the card as slot 0.
        {
            let x = rms(&m.embed_row(id)?, Some(&m.embed_norm), c.eps);
            pins.embed.as_mut_slice().copy_from_slice(&x);
            ck(dev::h2d(b.dep, &pins.embed, 0, d), "embedding upload")?;
        }
        let mut nb = 0usize;
        let sched = c.schedule();
        let mut app = 0usize;
        let mut pre_nb = 0usize;
        let mut run = |nb: &mut usize, i: usize, bank: Option<usize>, mq: Option<u64>, app: &mut usize, pins: &mut Pins| -> io::Result<()> {
            let tl = std::time::Instant::now();
            let next = [sched.get(*app + 1).map(|&(j, _)| j), sched.get(*app + 2).map(|&(j, _)| j)];
            let (a, h) = (&mut st.apps[*app], st.dev[*app].ptr);
            let r = self.layer(m, i, a, h, nb, bank, mq, pos, next, pins);
            prof_add(2, tl);
            *app += 1;
            r
        };
        match &c.looped {
            None => {
                for i in 0..c.n_layers {
                    run(&mut nb, i, None, None, &mut app, &mut pins)?;
                }
            }
            Some(l) => {
                for i in 0..l.start {
                    run(&mut nb, i, None, None, &mut app, &mut pins)?;
                }
                pre_nb = nb;
                ck(dev::copy(b.pre, at(b.dep, nb * d), d), "prelude copy")?;
                for pass in 0..l.passes.min(passes) {
                    let mut bank = None;
                    if pass > 0 {
                        // The previous pass's blocks and partial are the message
                        // bank; the state restarts from the prelude.
                        let n = nb - pre_nb;
                        ck(dev::copy(b.bank, at(b.dep, (pre_nb + 1) * d), n * d), "bank copy")?;
                        nb = pre_nb;
                        ck(dev::copy(at(b.dep, nb * d), b.pre, d), "prelude restore")?;
                        bank = Some(n);
                    }
                    for (off, i) in (l.start..l.end).enumerate() {
                        let mq = bank.map(|_| at(self.msgq, off * 4 * d));
                        run(&mut nb, i, bank, mq, &mut app, &mut pins)?;
                    }
                }
                app = l.start + l.passes * (l.end - l.start);
                for i in l.end..c.n_layers {
                    run(&mut nb, i, None, None, &mut app, &mut pins)?;
                }
            }
        }
        let _ = pre_nb;
        st.pos += 1;
        if !want {
            ck(dev::sync(), "sync")?;
            self.flush_marks();
            return Ok(Some(None));
        }
        ck(dev::ink_mix(b.dep, nb + 1, d, self.output_q, 1, c.normalize_values, self.norm, c.eps, b.hfin), "final mix")?;
        ck(dev::gemv(self.unembed, c.vocab, d, b.hfin, b.logits, b.tmp), "unembedding")?;
        ck(dev::ink_softcap(b.logits, c.vocab, c.unpadded_vocab.min(c.vocab), c.softcap), "softcap")?;
        ck(dev::d2h(&pins.logits, 0, b.logits, c.vocab), "logits readback")?;
        self.mark("9 final+unembed");
        ck(dev::sync(), "sync")?;
        self.flush_marks();
        Ok(Some(Some(pins.logits.as_slice().to_vec())))
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, m: &LoopModel, i: usize, app: &mut AppState, hist: u64, nb: &mut usize, bank: Option<usize>, mq: Option<u64>, pos: usize, next: [Option<usize>; 2], pins: &mut Pins) -> io::Result<()> {
        let c = &m.cfg;
        let d = c.hidden;
        let l = &m.layers[i];
        let dl = &self.layers[i];
        let b = &self.b;
        let (h, kvh, hd) = c.geom(i);
        let (kv, dr, w) = (kvh * hd, c.d_rel, c.conv_width);
        let nq = if l.local { 1 } else { 3 };
        let ctrl_on = bank.is_some();
        // History offsets, matching `hists_to_host` / `prepare`.
        let (o_attn, o_mlp, o_k, o_v) = (0usize, app.attn_hist.len(), app.attn_hist.len() + app.mlp_hist.len(), app.attn_hist.len() + app.mlp_hist.len() + app.k_hist.len());
        let ta = std::time::Instant::now();
        self.mark("0 gap after sync");

        // 1. Attention inputs: the mixture, the loop's controllers, the norms.
        if dl.attn_q != 0 {
            let (nw, out) = if ctrl_on { (0, b.xs) } else { (dl.norms, b.xn) };
            ck(dev::ink_mix(b.dep, *nb + 1, d, dl.attn_q, nq, c.normalize_values, nw, c.eps, out), "attention mix")?;
        } else {
            ck(dev::ink_rmsw(at(b.dep, *nb * d), dl.norms, d, nq, c.eps, b.xn), "attention norm")?;
        }
        if let (Some(nbank), Some(mqo), Some(ctrl)) = (bank, mq, &dl.ctrl) {
            ck(dev::ink_mix(b.bank, nbank, d, mqo, 4, true, 0, c.eps, b.msg), "message mix")?;
            for k in 0..3 {
                let dest = at(b.xs, if l.local { 0 } else { k * d });
                let nw = if l.local { at(dl.norms3, k * d) } else { at(dl.norms, k * d) };
                self.ctrl(m, &ctrl[k], dest, at(b.msg, k * d), nw, at(b.xn, k * d))?;
            }
        }
        let (xq, xk, xv) = if l.local && !ctrl_on { (b.xn, b.xn, b.xn) } else { (b.xn, at(b.xn, d), at(b.xn, 2 * d)) };
        self.mark("1 mix+ctrl");

        // 2. Projections, and the dynamic taps of the full layers' K/V convolutions.
        let (gate, vraw, genv) = (at(b.q, h * hd), at(b.kraw, kv), at(b.genk, kvh * w));
        match &dl.qg {
            Some(g) => ck(g.run(xq, false, b.q), "q/gate projections")?,
            None => {
                self.gemv(dl.wq, h * hd, d, xq, b.q)?;
                self.gemv(dl.wg, h * hd, d, xq, gate)?;
            }
        }
        self.gemv(dl.wr, h * dr, d, xq, b.r)?;
        self.gemv(dl.ws, h, d, xq, b.sink)?;
        // K and V: one grid when both are 4-bit; their inputs are `d` apart on
        // the layers that norm them separately, one row on the rest.
        let same_kv = l.local && !ctrl_on;
        match &dl.kvg {
            Some(g) => ck(g.run(xk, !same_kv, b.kraw), "k/v projections")?,
            None => {
                self.gemv(dl.wk, kv, d, xk, b.kraw)?;
                self.gemv(dl.wv, kv, d, xv, vraw)?;
            }
        }
        if let (Some(pk), Some(pv)) = (dl.proj_k, dl.proj_v) {
            match &dl.pg {
                Some(g) => ck(g.run(xk, true, b.genk), "tap projections")?,
                None => {
                    self.gemv(pk, kvh * w, d, xk, b.genk)?;
                    self.gemv(pv, kvh * w, d, xv, genv)?;
                }
            }
        }
        self.mark("2 projections");

        // 3. Convolve K and V, clip and norm, write the rings.
        let tau = if l.local { 1.0 } else { 1.0 + c.log_alpha * (((pos as f32 + 1.0) / c.log_floor).max(1.0)).ln() };
        let slot = app.pushed % app.cap;
        let prep = InkQkv {
            h,
            kvh,
            hd,
            dr,
            width: w,
            dynamic: dl.proj_k.is_some(),
            q4: app.kvq,
            value_norm: c.value_norm,
            qk_clip: c.qk_clip,
            rel_clip: c.rel_clip,
            tau,
            eps: c.eps,
            slot,
            cap: app.cap,
        };
        ck(
            dev::ink_qkv(&prep, b.q, dl.qscale, b.r, dl.rscale, b.kraw, vraw, b.genk, genv, dl.kw, dl.vw, at(hist, o_k), at(hist, o_v), app.dev_k, app.dev_v),
            "qkv prep",
        )?;
        app.pushed += 1;
        self.mark("3 qkv prep");

        // 4. Attention over the ring, the sigmoid gate, the output projection.
        let held = app.pushed.min(app.cap);
        let geom = [h, kvh, hd, dr, l.rel_extent, if l.local { c.window } else { 0 }, app.cap, pos, app.pushed - held, app.kvq as usize];
        let scale = (hd as f32).powf(-0.5);
        let mut done = dev::ink_attn(b.q, b.r, b.sink, app.dev_k, app.dev_v, l.table_dev, geom, scale, b.ctx);
        if !done {
            let _ = dev::sync();
            if m.release_experts(512 << 20) {
                done = dev::ink_attn(b.q, b.r, b.sink, app.dev_k, app.dev_v, l.table_dev, geom, scale, b.ctx);
            }
        }
        ck(done, "attention")?;
        self.mark("4 attention");
        ck(dev::ink_gate(b.ctx, gate, h * hd), "attention gate")?;
        self.gemv(dl.wo, d, h * hd, b.ctx, b.att)?;
        self.mark("5 gate+wo");

        // 5. Attention convolution; seal a block or add to the partial.
        if l.boundary {
            ck(dev::ink_conv_static(b.att, at(hist, o_attn), dl.attn_w, d, w, 0, at(b.dep, (*nb + 1) * d)), "attention conv")?;
            *nb += 1;
        } else {
            ck(dev::ink_conv_static(b.att, at(hist, o_attn), dl.attn_w, d, w, 1, at(b.dep, *nb * d)), "attention conv")?;
        }

        // 6. MoE input: the mixture (and the controller), normed.
        self.mark("5b attn conv");
        if let (Some(nbank), Some(ctrl)) = (bank, &dl.ctrl) {
            let _ = nbank;
            ck(dev::ink_mix(b.dep, *nb + 1, d, dl.mlp_q, 1, c.normalize_values, 0, c.eps, b.tmp), "moe mix")?;
            self.ctrl(m, &ctrl[3], b.tmp, at(b.msg, 3 * d), dl.mlp_norm, b.mi)?;
        } else {
            ck(dev::ink_mix(b.dep, *nb + 1, d, dl.mlp_q, 1, c.normalize_values, dl.mlp_norm, c.eps, b.mi), "moe mix")?;
        }

        self.mark("6 moe mix");
        // 7. Routing, on the card; the choice (and the read-ahead's) comes home.
        let ne = c.n_experts;
        let k = c.top_k;
        let pf = m.prefetch.as_ref();
        let mut ahead: Vec<usize> = Vec::new();
        if pf.is_some() {
            for j in next.into_iter().flatten() {
                ahead.push(j);
            }
        }
        // The routers of this layer and the read-ahead's share one input and one
        // shape: one grid for the scores, one launch for every top-k.
        let grp = {
            let key = (i, ahead.first().copied().unwrap_or(usize::MAX), ahead.get(1).copied().unwrap_or(usize::MAX));
            let mut cache = self.routers.lock().expect("routers");
            *cache.entry(key).or_insert_with(|| {
                let ws: Vec<(DevW, usize, usize)> = std::iter::once(i).chain(ahead.iter().copied()).map(|j| (self.layers[j].router, m.layers[j].router.rows, m.layers[j].router.cols)).collect();
                Grp::of(&ws, &mut self.owned.lock().expect("owned"))
            })
        };
        let biases: Vec<u64> = std::iter::once(i).chain(ahead.iter().copied()).map(|j| self.layers[j].bias).collect();
        match grp {
            Some(g) => ck(g.run(b.mi, false, b.scores), "routers")?,
            None => {
                for (v, &j) in std::iter::once(&i).chain(ahead.iter()).enumerate() {
                    self.gemv(self.layers[j].router, ne, d, b.mi, at(b.scores, v * ne))?;
                }
            }
        }
        ck(dev::ink_route(b.scores, &biases, ne, k, c.route_scale, c.gate_bias, b.route), "routing")?;
        self.mark("7 routing");
        let words = (1 + ahead.len()) * 2 * k;
        ck(dev::d2h(&pins.route, 0, b.route, words), "route readback")?;
        // 8: host time queueing the layer's dense half; 9: waiting for the card.
        prof_add(8, ta);
        let tw = std::time::Instant::now();
        ck(dev::sync(), "sync")?;
        prof_add(9, tw);
        prof_add(0, ta);

        let tm = std::time::Instant::now();
        let rw: Vec<u32> = pins.route.as_slice()[..words].iter().map(|v| v.to_bits()).collect();
        let picked: Vec<usize> = rw[..k].iter().map(|&v| v as usize).collect();
        let weights: Vec<f32> = rw[k..2 * k].iter().map(|&v| f32::from_bits(v)).collect();
        #[cfg(test)]
        ROUTES.with(|r| {
            let mut p = picked.clone();
            p.sort_unstable();
            r.borrow_mut().push(p);
        });
        if let (Some(pf), Some(g)) = (pf, &m.gpu_experts) {
            let g = g.lock().expect("expert cache");
            for (s, &j) in ahead.iter().enumerate() {
                let base = (s + 1) * 2 * k;
                for &e in &rw[base..base + k] {
                    let e = e as usize;
                    if !g.map.contains_key(&(j, e)) && !g.ram.holds((j, e)) {
                        pf.request(j, e);
                    }
                }
            }
        }

        // 8. The experts (queued, not waited for), then the MoE convolution into the partial.
        let ran = {
            let mut g = m.gpu_experts.as_ref().expect("expert cache").lock().expect("expert cache");
            g.run_dev(&m.st, &c.expert_geom(), i, &l.experts, &picked, &weights, b.mi, b.mo, m.prefetch.as_ref())?
        };
        if ran {
            // Copy the next layers' predicted experts up from the RAM tier while this one computes.
            if let Some(g) = &m.gpu_experts {
                let ahead_n = vpf_ahead().min(ahead.len());
                let es: Vec<Vec<usize>> = (0..ahead_n).map(|s| rw[(s + 1) * 2 * k..(s + 1) * 2 * k + k].iter().map(|&v| v as usize).collect()).collect();
                let plan: Vec<(usize, &Experts, &[usize])> = (0..ahead_n).map(|s| (ahead[s], &m.layers[ahead[s]].experts, es[s].as_slice())).collect();
                g.lock().expect("expert cache").prefetch_vram(&plan);
            }
        }
        if !ran {
            // The pool could not serve this application: finish it on the host.
            ck(dev::d2h(&pins.mid, 0, b.mi, d), "fallback readback")?;
            ck(dev::sync(), "sync")?;
            let x = pins.mid.as_slice().to_vec();
            let mut y = vec![0.0f32; d];
            for o in m.run_experts(l, &picked, &weights, &x)? {
                for (a, v) in y.iter_mut().zip(&o) {
                    *a += v;
                }
            }
            pins.mid.as_mut_slice().copy_from_slice(&y);
            ck(dev::h2d(b.mo, &pins.mid, 0, d), "fallback upload")?;
        }
        prof_add(1, tm);
        ck(dev::ink_conv_static(b.mo, at(hist, o_mlp), dl.mlp_w, d, w, 1, at(b.dep, *nb * d)), "moe conv")?;
        self.mark("8 moe experts+conv");
        #[cfg(test)]
        trace_layer(self, *nb, d);
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    /// Per-layer partials captured when a test sets it (see `trace_layer`).
    pub(crate) static TRACE: std::cell::RefCell<Option<Vec<Vec<f32>>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Each application's chosen experts (sorted), host and device alike.
    pub(crate) static ROUTES: std::cell::RefCell<Vec<Vec<usize>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn trace_layer(dd: &DevDecode, nb: usize, d: usize) {
    TRACE.with(|t| {
        if let Some(t) = t.borrow_mut().as_mut() {
            let _ = dev::sync();
            let mut bytes = vec![0u8; d * 4];
            assert!(crate::gpu::copy_out(&mut bytes, at(dd.b.dep, nb * d)));
            t.push(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Option<std::path::PathBuf> {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        // The repo's own `target/hf`, or the main checkout's when run from a worktree.
        [here.join("../../target/hf"), here.join("../../../../../target/hf"), here.join("../../../../target/hf")]
            .into_iter()
            .map(|d| d.join(name))
            .find(|d| d.join("config.json").is_file())
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        let scale = b.iter().fold(0.0f32, |m, x| if x.is_finite() { m.max(x.abs()) } else { m }).max(1e-3);
        a.iter().zip(b).fold(0.0f32, |w, (x, y)| if x.is_finite() || y.is_finite() { w.max((x - y).abs() / scale) } else { w })
    }

    /// The device step against the host-glue path on the same card, token by
    /// token: every layer's residual row and the logits.
    fn parity(family: &str, dense_q4: bool) {
        let Some(dir) = fixture(family) else {
            eprintln!("SKIP {family}: no fixture");
            return;
        };
        std::env::set_var("WEAVER_LOOP_EXPERT_MIB", "96");
        std::env::set_var("WEAVER_LOOP_DENSE_Q4", if dense_q4 { "1" } else { "0" });
        let m = LoopModel::load_opts(&dir, true).expect("load");
        if !m.has_devstep() {
            eprintln!("{family}: no device step (no GPU or no expert pool); skipped");
            return;
        }
        let ids: Vec<u32> = include_str!("../../tests/inkling_ids.txt").trim().split(',').map(|s| s.parse().unwrap()).collect();
        let (mut sa, mut sb) = (m.new_state(256), m.new_state(256));
        let (mut wl, mut ww) = (0.0f32, 0.0f32);
        let mut compared = 0;
        for (t, &id) in ids.iter().enumerate() {
            m.set_devstep(false);
            ROUTES.with(|r| r.borrow_mut().clear());
            TRACE.with(|x| *x.borrow_mut() = Some(Vec::new()));
            let a = m.step(&mut sa, id, true).unwrap().unwrap();
            let ta = TRACE.with(|x| x.borrow_mut().take().unwrap());
            let ra = ROUTES.with(|r| r.take());
            m.set_devstep(true);
            TRACE.with(|x| *x.borrow_mut() = Some(Vec::new()));
            let b = m.step(&mut sb, id, true).unwrap().unwrap();
            let tb = TRACE.with(|x| x.borrow_mut().take().unwrap());
            let rb = ROUTES.with(|r| r.take());
            assert_eq!(ta.len(), tb.len(), "{family}: layer count");
            // A router near-tie can pick another expert once the paths differ by
            // fp32 noise (this fixture's random router has them: two experts 3e-5
            // apart at the cut). That is the routing, not the glue; stop at the
            // first such token, having compared everything before it.
            let first_flip = ra.iter().zip(&rb).position(|(x, y)| x != y);
            let upto = first_flip.unwrap_or(ta.len());
            for (k, (x, y)) in ta.iter().zip(&tb).enumerate().take(upto) {
                let w = worst(y, &x[..y.len()]);
                wl = wl.max(w);
                // Fp32 reordering is amplified about 20x over the first layers of
                // these random tiny weights (1e-7 at layer 1, 1e-4 by the
                // seventh), so the bound loosens with depth.
                let bound = if k < 4 { 1e-4 } else { 2e-3 };
                assert!(w <= bound, "{family} q4={dense_q4} token {t} layer application {k}: device vs host differ by {w:.2e}");
            }
            if first_flip.is_some() {
                eprintln!("{family}: routing near-tie flipped at token {t}, application {}; compared {compared} tokens fully", first_flip.unwrap());
                assert!(compared >= 8, "{family}: diverged too early");
                break;
            }
            let w = worst(&b, &a);
            ww = ww.max(w);
            assert!(w <= 1e-3, "{family} q4={dense_q4} token {t}: logits differ by {w:.2e}");
            compared += 1;
        }
        eprintln!("{family} q4={dense_q4}: {compared} of {} tokens compared, worst layer {wl:.2e}, worst logits {ww:.2e} (relative)", ids.len());
        // The paths hand over to each other: a host step after device steps reads the histories back.
        m.set_devstep(false);
        let a = m.step(&mut sb, ids[0], true).unwrap().unwrap();
        m.set_devstep(true);
        let b = m.step(&mut sa, ids[0], true).unwrap().unwrap();
        assert!(worst(&a, &b) <= 5e-2, "{family}: mixed host/device continuation diverged");
    }

    /// The decode-step KV store against the f16 ring it replaces: the same raw K and V through
    /// `ink_qkv` into an f16, a 4-bit and an 8-bit ring must hold the same values to within the
    /// format's step.
    #[test]
    fn ink_qkv_store_matches_f16() {
        if !crate::gpu::init() {
            eprintln!("SKIP ink_qkv_store_matches_f16: no GPU");
            return;
        }
        let (h, kvh, hd, dr) = (24usize, 8usize, 128usize, 16usize);
        let kv = kvh * hd;
        let mut seed = 77u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let up = |v: &[f32]| {
            let p = crate::gpu::alloc(v.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(p, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
            p
        };
        let ones = |n: usize| up(&vec![1.0f32; n]);
        let q = up(&(0..h * hd).map(|_| rnd()).collect::<Vec<_>>());
        let r = up(&(0..h * dr).map(|_| rnd()).collect::<Vec<_>>());
        let kraw = up(&(0..kv).map(|_| rnd() * 3.0).collect::<Vec<_>>());
        let vraw = up(&(0..kv).map(|_| rnd()).collect::<Vec<_>>());
        let (qs, rs) = (ones(h * hd), ones(h * dr));
        let (kw, vw) = (up(&vec![0.5f32; kv]), up(&vec![0.5f32; kv]));
        let (genk, genv) = (up(&vec![0.0f32; kvh * 2]), up(&vec![0.0f32; kvh * 2]));
        let dummy = up(&vec![0.0f32; 4 * kv]);
        let rows: Vec<(u8, usize)> = vec![(0, kv * 2), (1, kv_row_bytes(1, kv)), (2, kv_row_bytes(2, kv))];
        let mut out: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for &(mode, row) in &rows {
            let (kr, vr) = (crate::gpu::alloc(3 * row).unwrap(), crate::gpu::alloc(3 * row).unwrap());
            let prep = InkQkv { h, kvh, hd, dr, width: 1, dynamic: false, q4: mode, value_norm: true, qk_clip: 6.0, rel_clip: 6.0, tau: 1.0, eps: 1e-6, slot: 1, cap: 3 };
            assert!(dev::ink_qkv(&prep, q, qs, r, rs, kraw, vraw, genk, genv, kw, vw, dummy, dummy, kr, vr));
            assert!(dev::sync());
            let (mut kb, mut vb) = (vec![0u8; 3 * row], vec![0u8; 3 * row]);
            assert!(crate::gpu::copy_out(&mut kb, kr) && crate::gpu::copy_out(&mut vb, vr));
            out.push((kb[row..2 * row].to_vec(), vb[row..2 * row].to_vec()));
        }
        let f16s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|c| crate::math::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect() };
        let (k0, v0) = (f16s(&out[0].0), f16s(&out[0].1));
        let mut bad_modes = 0;
        for (mi, step) in [(1usize, 1.0 / 14.0f32), (2, 1.0 / 250.0)] {
            let (mut kd, mut vd) = (vec![0.0f32; kv], vec![0.0f32; kv]);
            if mi == 1 {
                kv_q4_unpack(&out[1].0, &mut kd);
                kv_q4_unpack(&out[1].1, &mut vd);
            } else {
                kv_q8_unpack(&out[2].0, &mut kd);
                kv_q8_unpack(&out[2].1, &mut vd);
            }
            for (name, a, b) in [("K", &kd, &k0), ("V", &vd, &v0)] {
                let mut worst = 0.0f32;
                for blk in 0..kv / 32 {
                    let amax = b[blk * 32..(blk + 1) * 32].iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    for i in blk * 32..(blk + 1) * 32 {
                        worst = worst.max((a[i] - b[i]).abs() / amax.max(1e-6));
                    }
                }
                eprintln!("ink_qkv mode {mi} {name}: worst error {worst:.4} of the block max (step bound {step:.4})");
                bad_modes += (worst > step * 1.2) as usize;
            }
        }
        assert_eq!(bad_modes, 0, "a packed ring differs from the f16 ring by more than its step");
    }

    #[test]
    fn device_step_matches_host_looped() {
        parity("tiny-inkling2-loop", false);
        parity("tiny-inkling2-loop", true);
    }

    #[test]
    fn device_step_matches_host_flat() {
        parity("tiny-inkling2", false);
    }
}
