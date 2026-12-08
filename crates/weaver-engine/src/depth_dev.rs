//! Prefill of a depth-mixture model with its activations on the card.
//!
//! Layer-major over a group of rows: each layer application runs over every
//! sub-chunk of the group before the next application starts, so its experts
//! are read once per group, not once per chunk. A sub-chunk's depth state waits
//! in pinned host RAM between applications; the K/V rings and convolution
//! histories are per application already. Every op is a kernel on device
//! buffers (`gpu::pf_*`); only the router's scores (to pick experts) and the
//! last row(s) come back. Op for op the looped engine's device prefill.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;

use crate::attn::Attn;
use crate::blocks::depth::Depth;
use crate::blocks::relattn::{ConvW, RelAttn};
use crate::depth::{Ctrl, DepthNet, LayerDepth};
use crate::expert::ExpertSource;
use crate::math::{rms, W};
use crate::model::{Layer, Model};
use crate::moe::{MoEParams, Mlp};

static POOL: Mutex<Option<HashMap<usize, Vec<u64>>>> = Mutex::new(None);

/// `WEAVER_DEPTH_PROF=1`: seconds per prefill phase (synced), printed at the end.
static PROF: Mutex<[f64; 6]> = Mutex::new([0.0; 6]);
const PROF_NAMES: [&str; 6] = ["mix+ctrl+norm", "attention", "router+route", "experts", "convs+adds", "prefetch"];

fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WEAVER_DEPTH_PROF").is_some())
}

fn mark(t: &mut std::time::Instant, k: usize) {
    if prof_on() {
        crate::gpu::pf_sync();
        PROF.lock().expect("prof")[k] += t.elapsed().as_secs_f64();
        *t = std::time::Instant::now();
    }
}

fn prof_dump() {
    if prof_on() {
        let mut p = PROF.lock().expect("prof");
        let line: Vec<String> = PROF_NAMES.iter().zip(p.iter()).map(|(n, v)| format!("{n} {v:.2}s")).collect();
        eprintln!("depth prefill: {}", line.join(", "));
        *p = [0.0; 6];
    }
}

/// A device buffer of `n` floats, returned to the pool when dropped.
struct Buf {
    ptr: u64,
    n: usize,
}

impl Drop for Buf {
    fn drop(&mut self) {
        POOL.lock().expect("pool").get_or_insert_with(HashMap::new).entry(self.n).or_default().push(self.ptr);
    }
}

type B = Rc<Buf>;

fn off(b: &B, floats: usize) -> u64 {
    b.ptr + (floats * 4) as u64
}

fn pool_flush() {
    if let Some(m) = POOL.lock().expect("pool").as_mut() {
        for (_, v) in m.drain() {
            for p in v {
                crate::gpu::free_ptr(p);
            }
        }
    }
}

fn ok(b: bool, what: &str) {
    assert!(b, "device prefill: {what} failed: {}", crate::gpu::last_error());
}

#[derive(Clone)]
struct DDepth {
    blocks: Vec<B>,
    partial: B,
}

/// Pinned host memory for a sub-chunk's depth state between applications.
#[cfg(cuda)]
type HMem = crate::gpu::dev::Pinned;
#[cfg(not(cuda))]
type HMem = Vec<f32>;

/// Recycled by size (pinning is slow, and a fresh allocation per sub-chunk
/// per application churned host memory under the RAM tier); [`hpool_flush`]
/// gives it back at the end of a prefill.
static HPOOL: Mutex<Option<HashMap<usize, Vec<HMem>>>> = Mutex::new(None);

struct HBuf {
    m: Option<HMem>,
    n: usize,
}

impl HBuf {
    fn new(n: usize) -> HBuf {
        if let Some(m) = HPOOL.lock().expect("hpool").get_or_insert_with(HashMap::new).get_mut(&n).and_then(|v| v.pop()) {
            return HBuf { m: Some(m), n };
        }
        #[cfg(cuda)]
        let m = HMem::new(n).expect("device prefill: no pinned host memory for the depth state");
        #[cfg(not(cuda))]
        let m = vec![0.0f32; n];
        HBuf { m: Some(m), n }
    }

    fn as_slice(&self) -> &[f32] {
        #[cfg(cuda)]
        return self.m.as_ref().expect("hbuf").as_slice();
        #[cfg(not(cuda))]
        return self.m.as_ref().expect("hbuf");
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        #[cfg(cuda)]
        return self.m.as_mut().expect("hbuf").as_mut_slice();
        #[cfg(not(cuda))]
        return self.m.as_mut().expect("hbuf");
    }
}

impl Drop for HBuf {
    fn drop(&mut self) {
        if let Some(m) = self.m.take() {
            HPOOL.lock().expect("hpool").get_or_insert_with(HashMap::new).entry(self.n).or_default().push(m);
        }
    }
}

fn hpool_flush() {
    if let Some(m) = HPOOL.lock().expect("hpool").as_mut() {
        m.clear();
    }
}

#[derive(Clone)]
struct HState {
    blocks: Vec<Rc<HBuf>>,
    partial: Rc<HBuf>,
}

/// One sub-chunk's context: its rows, the width, the model's constants.
struct Cx<'a> {
    n: usize,
    d: usize,
    net: &'a DepthNet,
}

impl Cx<'_> {
    fn buf(&self, floats: usize) -> B {
        let hit = POOL.lock().expect("pool").get_or_insert_with(HashMap::new).get_mut(&floats).and_then(|v| v.pop());
        if let Some(ptr) = hit {
            return Rc::new(Buf { ptr, n: floats });
        }
        if let Some(ptr) = crate::gpu::alloc(floats * 4) {
            return Rc::new(Buf { ptr, n: floats });
        }
        pool_flush();
        let ptr = crate::gpu::alloc(floats * 4).unwrap_or_else(|| panic!("device prefill: no room for a {} MiB buffer (lower WEAVER_LOOP_DEV_CHUNK)", floats * 4 >> 20));
        Rc::new(Buf { ptr, n: floats })
    }

    fn up(&self, v: &[f32]) -> B {
        let b = self.buf(v.len());
        ok(crate::gpu::pf_h2d(b.ptr, v), "upload");
        b
    }

    /// A constant (norm weights, queries, scales, static taps) on the card, once.
    fn dw(&self, v: &[f32]) -> u64 {
        if v.is_empty() {
            return 0;
        }
        let key = (v.as_ptr() as usize, v.len());
        let mut m = self.net.consts.lock().expect("consts");
        if let Some(&p) = m.get(&key) {
            return p;
        }
        let p = crate::gpu::alloc(v.len() * 4).expect("device prefill: no room for constants");
        ok(crate::gpu::pf_h2d(p, v) && crate::gpu::pf_sync(), "constant upload");
        m.insert(key, p);
        p
    }

    /// fp16 copy of `x` (`n x cols`) for the GEMMs that follow.
    fn prep(&self, x: &B, cols: usize) {
        ok(crate::gpu::pf_xprep(x.ptr, self.n, cols), "activation prep");
    }

    fn mm(&self, w: &W, rows: usize, cols: usize) -> B {
        let W::Bf16(v) = w else { panic!("device prefill wants bf16 weights") };
        let out = self.buf(self.n * rows);
        ok(crate::gpu::pf_gemm(v, rows, cols, self.n, out.ptr), "gemm");
        out
    }

    fn rms(&self, x: &B, w: u64, eps: f32) -> B {
        let out = self.buf(self.n * self.d);
        ok(crate::gpu::pf_rms(x.ptr, self.d, out.ptr, self.d, w, self.n, self.d, eps), "rms");
        out
    }

    fn mix(&self, dp: &DDepth, q: u64, normalize: bool) -> B {
        let mut srcs: Vec<u64> = dp.blocks.iter().map(|b| b.ptr).collect();
        srcs.push(dp.partial.ptr);
        let out = self.buf(self.n * self.d);
        ok(crate::gpu::pf_mix(&srcs, q, 1, normalize, self.n, self.d, out.ptr), "mix");
        out
    }

    fn add(&self, a: &B, b: &B) -> B {
        let out = self.buf(a.n);
        ok(crate::gpu::pf_add(a.ptr, b.ptr, out.ptr, a.n), "add");
        out
    }

    fn ctrl(&self, c: &Ctrl, dest: &B, msg: &B) -> B {
        let (n, d) = (self.n, self.d);
        let cat = self.buf(n * 2 * d);
        ok(crate::gpu::pf_rms(dest.ptr, d, cat.ptr, 2 * d, 0, n, d, 1e-6), "ctrl rms");
        ok(crate::gpu::pf_rms(msg.ptr, d, off(&cat, d), 2 * d, 0, n, d, 1e-6), "ctrl rms");
        self.prep(&cat, 2 * d);
        let h = self.mm(&c.down, c.rank, 2 * d);
        self.prep(&h, c.rank);
        let g = self.mm(&c.gain, d, c.rank);
        let f = self.mm(&c.forget, d, c.rank);
        let out = self.buf(n * d);
        ok(crate::gpu::pf_ctrl_tail(dest.ptr, msg.ptr, g.ptr, f.ptr, out.ptr, n * d), "ctrl tail");
        out
    }

    /// The convolution over this sub-chunk's rows; `hist` is replaced by the
    /// advanced history.
    fn conv(&self, taps: &[f32], channels: usize, heads: usize, x: &B, hist: &mut B, gen: Option<&B>) -> B {
        let width = self.net.conv_width;
        let out = self.buf(self.n * channels);
        let nh = self.buf((width - 1) * channels);
        ok(crate::gpu::pf_conv(x.ptr, hist.ptr, self.dw(taps), gen.map_or(0, |g| g.ptr), channels, width, heads, self.n, out.ptr, nh.ptr), "conv");
        *hist = nh;
        out
    }
}

fn parts(l: &Layer) -> (&RelAttn, &LayerDepth, &MoEParams) {
    let (Attn::Rel(ra), Mlp::Moe(p), Some(ld)) = (&l.attn, &l.mlp, l.depth.as_deref()) else { panic!("not a depth-mixture layer") };
    (ra, ld, p)
}

/// Whether this model's prefill can run on the card: every projection has a
/// device copy the prefill GEMM can use, and the shapes the kernels assume.
pub(crate) fn usable(m: &Model, experts: &dyn ExpertSource) -> bool {
    if !crate::gpu::init() || !experts.runs_moe() || std::env::var("WEAVER_LOOP_DEV").is_ok_and(|v| v == "0") {
        return false;
    }
    let d = m.cfg.hidden;
    let has = |w: &W, rows: usize, cols: usize| matches!(w, W::Bf16(v) if cols % 32 == 0 && crate::gpu::pf_has(v, rows, cols));
    d % 32 == 0
        && m.depth.as_deref().is_some_and(|n| n.conv_width >= 2)
        && m.layers.iter().all(|l| {
            let (Attn::Rel(ra), Some(ld)) = (&l.attn, l.depth.as_deref()) else { return false };
            let (h, kvh, hd, dr) = (ra.heads, ra.kv_heads, ra.head_dim, ra.d_rel);
            let w = m.depth.as_deref().map_or(0, |n| n.conv_width);
            let conv = |c: &ConvW| c.dynamic.as_ref().map_or(true, |(p, heads)| has(p, heads * w, d));
            let ctrl = ld.ctrl.as_ref().map_or(true, |cs| cs.iter().all(|c| has(&c.down, c.rank, 2 * d) && has(&c.gain, d, c.rank) && has(&c.forget, d, c.rank)));
            has(&ra.wq, h * hd, d) && has(&ra.wk, kvh * hd, d) && has(&ra.wv, kvh * hd, d) && has(&ra.wr, h * dr, d) && has(&ra.wg, h * hd, d) && has(&ra.ws, h, d) && has(&ra.wo, d, h * hd)
                && conv(&ra.kconv)
                && conv(&ra.vconv)
                && ctrl
                && crate::gpu::pf_has(&ld.router, ld.router.len() / d, d)
        })
}

/// Rows per layer-major group (`WEAVER_LOOP_DEV_GROUP`, 16384).
fn group_rows() -> usize {
    std::env::var("WEAVER_LOOP_DEV_GROUP").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(16384)
}

/// Rows per sub-chunk (`WEAVER_LOOP_DEV_CHUNK`, 4096).
fn sub_rows() -> usize {
    std::env::var("WEAVER_LOOP_DEV_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(4096)
}

impl Model {
    /// `tokens` through the stack on the card, layer-major; the softcapped
    /// logits of the last row (every row with `all`).
    pub(crate) fn prefill_depth_dev(&mut self, tokens: &[u32], experts: &mut dyn ExpertSource, all: bool) -> Vec<Vec<f32>> {
        // The buffers below are allocated as the prefill goes and cannot ask
        // the expert cache for room, so take back what decode grew into first.
        experts.shrink_for_prefill();
        // Groups of at most `WEAVER_LOOP_DEV_GROUP` rows: a group's depth state
        // waits in pinned host RAM (about 108 KB a token), and a 98k prompt as
        // one group left the RAM tier so little room that it stopped keeping
        // experts (decode then missed 5.0 a token against 3.1).
        let group = group_rows().max(sub_rows().min(crate::loopedtrans::prefill_chunk()));
        if tokens.len() > group {
            let mut out = Vec::new();
            let parts: Vec<&[u32]> = tokens.chunks(group).collect();
            for (gi, part) in parts.iter().enumerate() {
                let rows = self.prefill_depth_dev(part, experts, all);
                if all || gi + 1 == parts.len() {
                    out.extend(rows);
                }
            }
            return out;
        }
        let n = tokens.len();
        let d = self.cfg.hidden;
        let sub = sub_rows().min(crate::loopedtrans::prefill_chunk());
        let p_base = self.cache.layers.iter().filter_map(|l| l.ring.as_ref()).map(|r| r.pushed).max().unwrap_or(0);
        let Model { layers, cache, depth, .. } = self;
        let net = depth.as_deref().expect("depth");
        for lc in cache.layers.iter_mut() {
            let ring = lc.ring.as_mut().expect("ring");
            assert!(ring.device(ring.width), "device prefill: no room for the device KV");
        }
        if n <= sub {
            return prefill_one(net, layers, cache, tokens, experts, all, p_base, d, |st, rows| {
                let r: Vec<usize> = (0..rows).collect();
                (st, r)
            })
            .map(|(host, rows)| self.depth_head(&host, &rows))
            .expect("device prefill");
        }
        let chunks: Vec<(usize, usize)> = (0..n).step_by(sub).map(|s| (s, (s + sub).min(n))).collect();
        let nch = chunks.len();
        let mut hs: Vec<HState> = Vec::with_capacity(nch);
        for &(s, e) in &chunks {
            let mut x = HBuf::new((e - s) * d);
            for (r, &id) in tokens[s..e].iter().enumerate() {
                x.as_mut_slice()[r * d..(r + 1) * d].copy_from_slice(&rms(&(net.embed)(id).expect("embedding row"), Some(&net.embed_norm), net.eps));
            }
            hs.push(HState { blocks: Vec::new(), partial: Rc::new(x) });
        }
        let sched = net.schedule(layers.len());
        let mut prelude: Vec<HState> = Vec::new();
        let mut bank: Vec<Option<HState>> = (0..nch).map(|_| None).collect();
        let cx0 = Cx { n: 1, d, net };
        let (mq_a, mq_kv) = if net.looped.is_some() { (cx0.dw(&net.msg_q), cx0.dw(&net.msg_kv_q)) } else { (0, 0) };
        let mut pass_of = vec![0usize; sched.len()];
        if let Some(l) = &net.looped {
            let core = l.end - l.start;
            for (a, p) in pass_of.iter_mut().enumerate() {
                if a >= l.start && a < l.start + l.passes * core {
                    *p = (a - l.start) / core;
                }
            }
        }
        for (a, &i) in sched.iter().enumerate() {
            let pass = pass_of[a];
            let mut mq = None;
            if let Some(l) = &net.looped {
                if i == l.start && pass == 0 {
                    prelude = hs.clone();
                }
                if i == l.start && pass > 0 {
                    for j in 0..nch {
                        let skip = prelude[j].blocks.len() + 1;
                        bank[j] = Some(HState { blocks: hs[j].blocks[skip..].to_vec(), partial: hs[j].partial.clone() });
                        hs[j] = prelude[j].clone();
                    }
                }
                if pass > 0 && (l.start..l.end).contains(&i) {
                    let offs = i - l.start;
                    let (x, y) = (2 * offs, 2 * offs + 1);
                    let w = |base: u64, k: usize| base + (k * d * 4) as u64;
                    mq = Some([w(mq_a, x), w(mq_kv, x), w(mq_kv, y), w(mq_a, y)]);
                }
            }
            let l = &layers[i];
            let boundary = parts(l).1.boundary;
            let lc = &mut cache.layers[a];
            let mut hist: Option<[B; 4]> = None;
            for (j, &(s, e)) in chunks.iter().enumerate() {
                let cx = Cx { n: e - s, d, net };
                // Read the next application's experts while this one computes,
                // from the middle sub-chunk on: earlier, those reads would queue
                // ahead of this application's own (measured at 98k: 5.0 against
                // 3.1 decode misses a token after the prefill).
                if j == nch / 2 && e - s >= 128 {
                    if let Some(&nx) = sched.get(a + 1) {
                        let all_e: Vec<u32> = (0..parts(&layers[nx]).2.n_experts as u32).collect();
                        experts.prefetch_layer(nx, &all_e);
                    }
                }
                let mut dst = DDepth { blocks: hs[j].blocks.iter().map(|b| cx.up(b.as_slice())).collect(), partial: cx.up(hs[j].partial.as_slice()) };
                let dbank = match &bank[j] {
                    Some(b) if mq.is_some() => Some(DDepth { blocks: b.blocks.iter().map(|x| cx.up(x.as_slice())).collect(), partial: cx.up(b.partial.as_slice()) }),
                    _ => None,
                };
                if hist.is_none() {
                    let [k, v, at, ml] = &lc.hists;
                    hist = Some([cx.up(k), cx.up(v), cx.up(at), cx.up(ml)]);
                }
                layer_dev(&cx, l, i, lc.ring.as_mut().expect("ring"), hist.as_mut().expect("hist"), &mut dst, dbank.as_ref(), mq, p_base + s, experts);
                let mut v = HBuf::new((e - s) * d);
                ok(crate::gpu::pf_d2h(v.as_mut_slice(), dst.partial.ptr), "state download");
                if boundary {
                    let sealed = hs[j].partial.clone();
                    hs[j].blocks.push(sealed);
                }
                hs[j].partial = Rc::new(v);
            }
            if let Some(h) = hist {
                for (v, b) in lc.hists.iter_mut().zip(&h) {
                    ok(crate::gpu::pf_d2h(v, b.ptr), "history download");
                }
            }
            pool_flush();
            if prof_on() {
                let rss = std::fs::read_to_string("/proc/self/statm").ok().and_then(|t| t.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok())).unwrap_or(0) * 4096;
                let pooled: usize = HPOOL.lock().expect("hpool").as_ref().map_or(0, |m| m.iter().map(|(n, v)| n * 4 * v.len()).sum());
                eprintln!("  app {a}: rss {} MiB, pinned pool {} MiB, blocks {}", rss >> 20, pooled >> 20, hs[0].blocks.len());
            }
        }
        for c in cache.layers.iter_mut() {
            c.len = p_base + n;
        }
        drop((prelude, bank));
        let mut out = Vec::new();
        for (j, &(s, e)) in chunks.iter().enumerate() {
            if !all && j + 1 < nch {
                continue;
            }
            let m = e - s;
            let first = if all { 0 } else { m - 1 };
            let rows = if all { m } else { 1 };
            let cut = |b: &HBuf| b.as_slice()[first * d..(first + rows) * d].to_vec();
            let host = Depth { blocks: hs[j].blocks.iter().map(|b| cut(b)).collect(), partial: cut(&hs[j].partial) };
            out.extend(self.depth_head(&host, &(0..rows).collect::<Vec<_>>()));
        }
        drop(hs);
        hpool_flush();
        out
    }
}

/// One chunk with its depth state on the card for the whole stack (no host
/// round trip between applications); returns the head's input rows.
#[allow(clippy::too_many_arguments)]
fn prefill_one(
    net: &DepthNet,
    layers: &[Layer],
    cache: &mut crate::attn::KvCache,
    tokens: &[u32],
    experts: &mut dyn ExpertSource,
    all: bool,
    p0: usize,
    d: usize,
    finish: impl FnOnce(Depth, usize) -> (Depth, Vec<usize>),
) -> Option<(Depth, Vec<usize>)> {
    let n = tokens.len();
    let cx = Cx { n, d, net };
    let mut x = Vec::with_capacity(n * d);
    for &id in tokens {
        x.extend(rms(&(net.embed)(id).ok()?, Some(&net.embed_norm), net.eps));
    }
    let mut state = DDepth { blocks: Vec::new(), partial: cx.up(&x) };
    drop(x);
    let sched = net.schedule(layers.len());
    let (mq_a, mq_kv) = if net.looped.is_some() { (cx.dw(&net.msg_q), cx.dw(&net.msg_kv_q)) } else { (0, 0) };
    let mut hists: Vec<Option<[B; 4]>> = (0..sched.len()).map(|_| None).collect();
    let mut app = 0usize;
    let mut run = |state: &mut DDepth, i: usize, bank: Option<&DDepth>, mq: Option<[u64; 4]>, app: &mut usize| {
        let mut t = std::time::Instant::now();
        if n >= 128 {
            if let Some(&j) = sched.get(*app + 1) {
                let all_e: Vec<u32> = (0..parts(&layers[j]).2.n_experts as u32).collect();
                experts.prefetch_layer(j, &all_e);
            }
        }
        mark(&mut t, 5);
        let lc = &mut cache.layers[*app];
        if hists[*app].is_none() {
            let [k, v, at, ml] = &lc.hists;
            hists[*app] = Some([cx.up(k), cx.up(v), cx.up(at), cx.up(ml)]);
        }
        layer_dev(&cx, &layers[i], i, lc.ring.as_mut().expect("ring"), hists[*app].as_mut().expect("hist"), state, bank, mq, p0, experts);
        *app += 1;
    };
    match net.looped.clone() {
        None => {
            for i in 0..layers.len() {
                run(&mut state, i, None, None, &mut app);
            }
        }
        Some(l) => {
            for i in 0..l.start {
                run(&mut state, i, None, None, &mut app);
            }
            let prelude = state.clone();
            for pass in 0..l.passes {
                let bank = if pass > 0 {
                    let b = DDepth { blocks: state.blocks[prelude.blocks.len() + 1..].to_vec(), partial: state.partial.clone() };
                    state = prelude.clone();
                    Some(b)
                } else {
                    None
                };
                for (offs, i) in (l.start..l.end).enumerate() {
                    let (a, b) = (2 * offs, 2 * offs + 1);
                    let w = |base: u64, k: usize| base + (k * d * 4) as u64;
                    let mq = bank.as_ref().map(|_| [w(mq_a, a), w(mq_kv, a), w(mq_kv, b), w(mq_a, b)]);
                    run(&mut state, i, bank.as_ref(), mq, &mut app);
                }
            }
            for i in l.end..layers.len() {
                run(&mut state, i, None, None, &mut app);
            }
        }
    }
    // Convolution histories home (decode continues from them).
    for (lc, h) in cache.layers.iter_mut().zip(&hists) {
        if let Some(h) = h {
            for (v, b) in lc.hists.iter_mut().zip(h) {
                ok(crate::gpu::pf_d2h(v, b.ptr), "history download");
            }
        }
        lc.len = p0 + n;
    }
    drop(hists);
    let rows = if all { n } else { 1 };
    let first = n - rows;
    let dl = |b: &B| -> Vec<f32> {
        let mut v = vec![0.0f32; rows * d];
        ok(crate::gpu::pf_d2h(&mut v, off(b, first * d)), "download");
        v
    };
    let host = Depth { blocks: state.blocks.iter().map(dl).collect(), partial: dl(&state.partial) };
    drop(state);
    pool_flush();
    prof_dump();
    Some(finish(host, rows))
}

#[allow(clippy::too_many_arguments)]
fn layer_dev(cx: &Cx, l: &Layer, i: usize, ring: &mut crate::attn::ring::KvRing, hist: &mut [B; 4], state: &mut DDepth, bank: Option<&DDepth>, mq: Option<[u64; 4]>, p0: usize, experts: &mut dyn ExpertSource) {
    let (ra, ld, p) = parts(l);
    let net = cx.net;
    let (n, d) = (cx.n, cx.d);
    let mut t = std::time::Instant::now();
    let local = ra.window.is_some();
    let nq = if local { 1 } else { 3 };
    let mut streams: Vec<B> = match &ld.attn_q {
        None => vec![state.partial.clone(); nq],
        Some(q) => {
            let qd = cx.dw(q);
            (0..nq).map(|k| cx.mix(state, qd + (k * d * 4) as u64, net.normalize_values)).collect()
        }
    };
    let mut norms: Vec<&Vec<f32>> = ld.norms.iter().collect();
    let mut messages: Option<Vec<B>> = None;
    if let (Some(bank), Some(mq)) = (bank, mq) {
        let ctrl = ld.ctrl.as_ref().unwrap_or_else(|| panic!("layer {i} has no loop controllers"));
        let msg: Vec<B> = mq.iter().map(|&q| cx.mix(bank, q, true)).collect();
        if local {
            streams = vec![streams[0].clone(), streams[0].clone(), streams[0].clone()];
            norms = vec![norms[0], norms[0], norms[0]];
        }
        streams = (0..3).map(|k| cx.ctrl(&ctrl[k], &streams[k], &msg[k])).collect();
        messages = Some(msg);
    }
    let normed: Vec<B> = streams.iter().zip(&norms).map(|(s, w)| cx.rms(s, cx.dw(w), net.eps)).collect();
    drop(streams);
    let (xq, xk, xv) = if normed.len() == 1 { (&normed[0], &normed[0], &normed[0]) } else { (&normed[0], &normed[1], &normed[2]) };
    mark(&mut t, 0);
    let att = attention_dev(cx, ra, ring, hist, xq, xk, xv, p0);
    drop(normed);
    mark(&mut t, 1);
    let att = cx.conv(&ld.attn_conv, d, 0, &att, &mut hist[2], None);
    if ld.boundary {
        let sealed = std::mem::replace(&mut state.partial, att);
        state.blocks.push(sealed);
    } else {
        state.partial = cx.add(&state.partial, &att);
    }
    let mut ms = cx.mix(state, cx.dw(&ld.mlp_q), net.normalize_values);
    if let (Some(msg), Some(ctrl)) = (&messages, &ld.ctrl) {
        ms = cx.ctrl(&ctrl[3], &ms, &msg[3]);
    }
    let mi = cx.rms(&ms, cx.dw(&ld.mlp_norm), net.eps);
    drop(ms);
    mark(&mut t, 4);
    // Router scores come home to pick experts; everything else stays.
    cx.prep(&mi, d);
    let ne = p.n_experts;
    let sc = cx.buf(n * ne);
    ok(crate::gpu::pf_gemm(&ld.router, ne, d, n, sc.ptr), "router gemm");
    let mut scores = vec![0.0f32; n * ne];
    ok(crate::gpu::pf_d2h(&mut scores, sc.ptr), "router download");
    drop(sc);
    // Rows route independently: split them over the cores (the picks are the
    // same as one row at a time; on one thread this was ~4% of a 4k prefill).
    let k = p.top_k;
    let mut ids = vec![0u32; n * k];
    let mut wts = vec![0.0f32; n * k];
    let nt = std::thread::available_parallelism().map_or(4, |c| c.get()).min(n / 64).max(1);
    let per = n.div_ceil(nt);
    std::thread::scope(|sc| {
        for (ci, (is, ws)) in ids.chunks_mut(per * k).zip(wts.chunks_mut(per * k)).enumerate() {
            let scores = &scores;
            sc.spawn(move || {
                for (r, (i, w)) in is.chunks_mut(k).zip(ws.chunks_mut(k)).enumerate() {
                    let t = ci * per + r;
                    let (sel, wt) = crate::moe::route_from_logits(p, scores[t * ne..(t + 1) * ne].to_vec());
                    i.copy_from_slice(&sel);
                    w.copy_from_slice(&wt);
                }
            });
        }
    });
    mark(&mut t, 2);
    let mo = cx.buf(n * d);
    assert_eq!(experts.moe_dev(i, &ids, &wts, mi.ptr, mo.ptr, n), Some(true), "device prefill: the grouped experts were refused ({})", crate::gpu::last_error());
    drop(mi);
    mark(&mut t, 3);
    let mo = cx.conv(&ld.mlp_conv, d, 0, &mo, &mut hist[3], None);
    state.partial = cx.add(&state.partial, &mo);
    mark(&mut t, 4);
}

#[allow(clippy::too_many_arguments)]
fn attention_dev(cx: &Cx, ra: &RelAttn, ring: &mut crate::attn::ring::KvRing, hist: &mut [B; 4], xq: &B, xk: &B, xv: &B, p0: usize) -> B {
    let net = cx.net;
    let (n, d) = (cx.n, cx.d);
    let (h, kvh, hd, dr, w) = (ra.heads, ra.kv_heads, ra.head_dim, ra.d_rel, net.conv_width);
    let kv = kvh * hd;
    let gen = |c: &ConvW| c.dynamic.as_ref().map(|(pw, heads)| cx.mm(pw, heads * w, d));
    let (q, r, gate, sink, k_raw, v_raw, gen_k, gen_v);
    if Rc::ptr_eq(xq, xk) && Rc::ptr_eq(xq, xv) {
        cx.prep(xq, d);
        q = cx.mm(&ra.wq, h * hd, d);
        r = cx.mm(&ra.wr, h * dr, d);
        gate = cx.mm(&ra.wg, h * hd, d);
        sink = cx.mm(&ra.ws, h, d);
        k_raw = cx.mm(&ra.wk, kv, d);
        v_raw = cx.mm(&ra.wv, kv, d);
        gen_k = gen(&ra.kconv);
        gen_v = gen(&ra.vconv);
    } else {
        cx.prep(xq, d);
        q = cx.mm(&ra.wq, h * hd, d);
        r = cx.mm(&ra.wr, h * dr, d);
        gate = cx.mm(&ra.wg, h * hd, d);
        sink = cx.mm(&ra.ws, h, d);
        cx.prep(xk, d);
        k_raw = cx.mm(&ra.wk, kv, d);
        gen_k = gen(&ra.kconv);
        cx.prep(xv, d);
        v_raw = cx.mm(&ra.wv, kv, d);
        gen_v = gen(&ra.vconv);
    }
    let heads = |c: &ConvW| c.dynamic.as_ref().map_or(0, |(_, hh)| *hh);
    let k = cx.conv(&ra.kconv.taps, ra.kconv.channels, heads(&ra.kconv), &k_raw, &mut hist[0], gen_k.as_ref());
    let v = cx.conv(&ra.vconv.taps, ra.vconv.channels, heads(&ra.vconv), &v_raw, &mut hist[1], gen_v.as_ref());
    drop((k_raw, v_raw, gen_k, gen_v));
    let tau = !local_of(ra);
    ok(crate::gpu::pf_vec(q.ptr, n, h, hd, cx.dw(&ra.qscale), ra.qk_clip, 0, tau, p0, ra.log_alpha, ra.log_floor, ra.eps), "q clip");
    ok(crate::gpu::pf_vec(r.ptr, n, h, dr, cx.dw(&ra.rscale), ra.rel_clip, 0, tau, p0, ra.log_alpha, ra.log_floor, ra.eps), "r clip");
    ok(crate::gpu::pf_vec(k.ptr, n, kvh, hd, 0, ra.qk_clip, 0, false, p0, ra.log_alpha, ra.log_floor, ra.eps), "k clip");
    if ra.value_norm {
        ok(crate::gpu::pf_vec(v.ptr, n, kvh, hd, 0, 0.0, 1, false, p0, ra.log_alpha, ra.log_floor, ra.eps), "v norm");
    }
    let table = {
        let t = ra.table_dev.load(std::sync::atomic::Ordering::Relaxed);
        if t != 0 { t } else { cx.dw(&ra.table) }
    };
    let ctx = cx.buf(n * h * hd);
    assert_eq!(gate.n, ctx.n, "device prefill: gate projection shape");
    let rows = crate::loopedtrans::ATTN_ROWS;
    let mut t0 = 0;
    while t0 < n {
        let m = rows.min(n - t0);
        ok(crate::gpu::pf_kv_put(off(&k, t0 * kv), off(&v, t0 * kv), ring.dev_k, ring.dev_v, m, kv, ring.pushed % ring.cap, ring.cap, ring.kvq), "kv write");
        ring.pushed += m;
        let geom = [h, kvh, hd, dr, ra.extent, ra.window.unwrap_or(0), ring.cap, p0 + t0, ring.first_kept(), ring.kvq as usize];
        ok(crate::gpu::pf_attn(off(&q, t0 * h * hd), off(&r, t0 * h * dr), off(&sink, t0 * h), ring.dev_k, ring.dev_v, table, m, geom, (hd as f32).powf(-0.5), off(&ctx, t0 * h * hd)), "attention");
        t0 += m;
    }
    drop((q, r, sink, k, v));
    ok(crate::gpu::pf_gate(ctx.ptr, gate.ptr, ctx.n), "gate");
    drop(gate);
    cx.prep(&ctx, h * hd);
    cx.mm(&ra.wo, d, h * hd)
}

fn local_of(ra: &RelAttn) -> bool {
    ra.window.is_some()
}
