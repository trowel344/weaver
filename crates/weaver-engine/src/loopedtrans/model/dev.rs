//! Prefill with the activations on the card.
//!
//! The host path moves every op's n x 2304 floats across the bus and runs the
//! depth mixture, the controllers, the convolutions and the clips on the CPU;
//! at 4k rows those were over half of the prefill. Here a chunk's embedding is
//! uploaded once and every op is a kernel on device buffers (`gpu::pf_*`); only
//! the router's scores (to pick experts) and the last row(s) come back. The
//! arithmetic mirrors the host path op for op (the GEMMs are the same
//! tensor-core ones, fp16 activations).

use super::*;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;

static POOL: Mutex<Option<HashMap<usize, Vec<u64>>>> = Mutex::new(None);

/// A device buffer of `n` floats, returned to the pool when dropped.
pub(super) struct Buf {
    ptr: u64,
    n: usize,
}

impl Drop for Buf {
    fn drop(&mut self) {
        POOL.lock().expect("pool").get_or_insert_with(HashMap::new).entry(self.n).or_default().push(self.ptr);
    }
}

type B = Rc<Buf>;

fn ptr(b: &B) -> u64 {
    b.ptr
}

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

fn ok(b: bool, what: &str) -> io::Result<()> {
    if b {
        Ok(())
    } else {
        Err(bad(format!("device prefill: {what} failed: {}", crate::gpu::last_error())))
    }
}

#[derive(Clone)]
struct DDepth {
    blocks: Vec<B>,
    partial: B,
}

struct Cx<'a> {
    m: &'a LoopModel,
    n: usize,
    d: usize,
}

impl Cx<'_> {
    fn buf(&self, floats: usize) -> io::Result<B> {
        for attempt in 0..6 {
            let hit = POOL.lock().expect("pool").get_or_insert_with(HashMap::new).get_mut(&floats).and_then(|v| v.pop());
            if let Some(ptr) = hit {
                return Ok(Rc::new(Buf { ptr, n: floats }));
            }
            if let Some(ptr) = crate::gpu::alloc(floats * 4) {
                return Ok(Rc::new(Buf { ptr, n: floats }));
            }
            // The card is full: idle pooled buffers first, then expert slots.
            if attempt == 0 {
                pool_flush();
            } else if !self.m.release_experts(256 << 20) {
                break;
            }
        }
        Err(bad(format!("device prefill: no room for a {} MiB buffer (lower WEAVER_LOOP_DEV_CHUNK)", floats * 4 >> 20)))
    }

    fn up(&self, v: &[f32]) -> io::Result<B> {
        let b = self.buf(v.len())?;
        ok(crate::gpu::pf_h2d(b.ptr, v), "upload")?;
        Ok(b)
    }

    /// fp16 copy of `x` (`n x cols`) for the GEMMs that follow.
    fn prep(&self, x: &B, cols: usize) -> io::Result<()> {
        ok(crate::gpu::pf_xprep(x.ptr, self.n, cols), "activation prep")
    }

    fn mm(&self, lin: &Lin) -> io::Result<B> {
        let out = self.buf(self.n * lin.rows)?;
        ok(crate::gpu::pf_gemm(&lin.w, lin.rows, lin.cols, self.n, out.ptr), "gemm")?;
        Ok(out)
    }

    fn rms(&self, x: &B, w: u64, eps: f32) -> io::Result<B> {
        let out = self.buf(self.n * self.d)?;
        ok(crate::gpu::pf_rms(x.ptr, self.d, out.ptr, self.d, w, self.n, self.d, eps), "rms")?;
        Ok(out)
    }

    fn mix(&self, dp: &DDepth, q: u64, normalize: bool) -> io::Result<B> {
        let mut srcs: Vec<u64> = dp.blocks.iter().map(ptr).collect();
        srcs.push(ptr(&dp.partial));
        let out = self.buf(self.n * self.d)?;
        ok(crate::gpu::pf_mix(&srcs, q, 1, normalize, self.n, self.d, out.ptr), "mix")?;
        Ok(out)
    }

    fn add(&self, a: &B, b: &B) -> io::Result<B> {
        let out = self.buf(a.n)?;
        ok(crate::gpu::pf_add(a.ptr, b.ptr, out.ptr, a.n), "add")?;
        Ok(out)
    }
}

impl LoopModel {
    /// Constants (norm weights, queries, scales, static taps) on the card, once.
    fn dw(&self, v: &[f32]) -> io::Result<u64> {
        if v.is_empty() {
            return Ok(0);
        }
        let key = (v.as_ptr() as usize, v.len());
        let mut m = self.devw.lock().expect("devw");
        if let Some(&p) = m.get(&key) {
            return Ok(p);
        }
        let p = crate::gpu::alloc(v.len() * 4).ok_or_else(|| bad("device prefill: no room for constants"))?;
        ok(crate::gpu::pf_h2d(p, v), "constant upload")?;
        ok(crate::gpu::pf_sync(), "constant upload")?;
        m.insert(key, p);
        Ok(p)
    }

    pub(super) fn free_devw(&self) {
        for (_, p) in self.devw.lock().expect("devw").drain() {
            crate::gpu::free_ptr(p);
        }
    }

    /// Whether prefill chunks can run with the activations on the card.
    pub(super) fn dev_ok(&self) -> bool {
        if !self.on_gpu || self.gpu_experts.is_none() || !self.gpu_attention() {
            return false;
        }
        if std::env::var("WEAVER_LOOP_DEV").is_ok_and(|v| v == "0") {
            return false;
        }
        let mut cached = self.dev_lins.lock().expect("dev_lins");
        if let Some(v) = *cached {
            return v;
        }
        // The tensor-core GEMMs take activations 32 columns at a time
        // (`wg_pf_xprep`); a model with a narrower input anywhere (the tiny
        // fixtures) stays on the host path rather than failing mid-chunk.
        let v = self.cfg.hidden % 32 == 0
            && self.layers.iter().all(|l| l.lins().all(|x| x.cols % 32 == 0 && crate::gpu::pf_has(&x.w, x.rows, x.cols)) && l.local_dims_ok(&self.cfg));
        *cached = Some(v);
        v
    }

    pub(super) fn dev_chunk() -> usize {
        std::env::var("WEAVER_LOOP_DEV_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(4096)
    }

    #[allow(clippy::too_many_arguments)]
    fn ctrl_dev(&self, cx: &Cx, c: &Controller, dest: &B, msg: &B) -> io::Result<B> {
        let (n, d) = (cx.n, cx.d);
        let cat = cx.buf(n * 2 * d)?;
        ok(crate::gpu::pf_rms(dest.ptr, d, cat.ptr, 2 * d, 0, n, d, 1e-6), "ctrl rms")?;
        ok(crate::gpu::pf_rms(msg.ptr, d, off(&cat, d), 2 * d, 0, n, d, 1e-6), "ctrl rms")?;
        cx.prep(&cat, 2 * d)?;
        let h = cx.mm(&c.down)?;
        cx.prep(&h, c.down.rows)?;
        let g = cx.mm(&c.gain)?;
        let f = cx.mm(&c.forget)?;
        let out = cx.buf(n * d)?;
        ok(crate::gpu::pf_ctrl_tail(dest.ptr, msg.ptr, g.ptr, f.ptr, out.ptr, n * d), "ctrl tail")?;
        Ok(out)
    }

    fn conv_dev(&self, cx: &Cx, conv: &Conv, x: &B, hist: &mut B, gen: Option<&B>) -> io::Result<B> {
        let (w, c, heads) = match conv {
            Conv::Static { w, channels } => (self.dw(w)?, *channels, 0),
            Conv::Dynamic { static_w, channels, heads, .. } => (self.dw(static_w)?, *channels, *heads),
        };
        let width = self.cfg.conv_width;
        let out = cx.buf(cx.n * c)?;
        let nh = cx.buf((width - 1) * c)?;
        ok(crate::gpu::pf_conv(x.ptr, hist.ptr, w, gen.map_or(0, |g| g.ptr), c, width, heads, cx.n, out.ptr, nh.ptr), "conv")?;
        *hist = nh;
        Ok(out)
    }

    pub(super) fn forward_chunk_dev(&self, st: &mut LoopState, ids: &[u32], all: bool, want: bool) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let n = ids.len();
        let d = c.hidden;
        if st.pos + n > st.ctx {
            return Err(bad(format!("context full ({} tokens)", st.ctx)));
        }
        let cx = Cx { m: self, n, d };
        // KV rings first, while the card still has room: the expert cache gives
        // way when it does not.
        for (a, &(i, _)) in st.apps.iter_mut().zip(&c.schedule()) {
            let (_, kvh, hd) = c.geom(i);
            let mut tries = 0;
            while !a.device(kvh * hd) {
                if tries >= 8 || !self.release_experts(512 << 20) {
                    return Err(bad("device prefill: no room for the device KV"));
                }
                a.dev_tried = false;
                tries += 1;
            }
        }
        let mut hists: Vec<Option<[B; 4]>> = (0..st.apps.len()).map(|_| None).collect();
        let r = self.run_chunk_dev(&cx, st, ids, all, want, &mut hists);
        // Convolution history back to the host (decode continues from it).
        if r.is_ok() {
            for (app, h) in st.apps.iter_mut().zip(&hists) {
                if let Some(h) = h {
                    let dst: [&mut Vec<f32>; 4] = [&mut app.k_hist, &mut app.v_hist, &mut app.attn_hist, &mut app.mlp_hist];
                    for (v, b) in dst.into_iter().zip(h) {
                        ok(crate::gpu::pf_d2h(v, b.ptr), "history download")?;
                    }
                }
            }
        }
        drop(hists);
        pool_flush();
        r
    }

    fn run_chunk_dev(&self, cx: &Cx, st: &mut LoopState, ids: &[u32], all: bool, want: bool, hists: &mut [Option<[B; 4]>]) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (n, d) = (cx.n, cx.d);
        let p0 = st.pos;
        let mut x = Vec::with_capacity(n * d);
        for &id in ids {
            x.extend(rms(&self.embed_row(id)?, Some(&self.embed_norm), c.eps));
        }
        let mut state = DDepth { blocks: Vec::new(), partial: cx.up(&x)? };
        drop(x);
        let sched = c.schedule();
        let mut app = 0usize;
        let mut run = |state: &mut DDepth, i: usize, bank: Option<&DDepth>, mq: Option<[u64; 4]>, app: &mut usize| -> io::Result<()> {
            let tl = std::time::Instant::now();
            let next = [sched.get(*app + 1).map(|&(j, _)| j), sched.get(*app + 2).map(|&(j, _)| j)];
            let a = &mut st.apps[*app];
            if hists[*app].is_none() {
                hists[*app] = Some([cx.up(&a.k_hist)?, cx.up(&a.v_hist)?, cx.up(&a.attn_hist)?, cx.up(&a.mlp_hist)?]);
            }
            let r = self.layer_dev(cx, i, a, hists[*app].as_mut().expect("hist"), state, bank, mq, p0, next);
            prof_add(2, tl);
            *app += 1;
            r
        };
        match &c.looped {
            None => {
                for i in 0..c.n_layers {
                    run(&mut state, i, None, None, &mut app)?;
                }
            }
            Some(l) => {
                for i in 0..l.start {
                    run(&mut state, i, None, None, &mut app)?;
                }
                let prelude = state.clone();
                let (mq_a, mq_kv) = (self.dw(&self.msg_q)?, self.dw(&self.msg_kv_q)?);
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
                        run(&mut state, i, bank.as_ref(), mq, &mut app)?;
                    }
                }
                for i in l.end..c.n_layers {
                    run(&mut state, i, None, None, &mut app)?;
                }
            }
        }
        st.pos += n;
        if !want {
            ok(crate::gpu::pf_sync(), "sync")?;
            return Ok(Vec::new());
        }
        let rows: Vec<usize> = if all { (0..n).collect() } else { vec![n - 1] };
        let m = rows.len();
        let first = if all { 0 } else { n - 1 };
        let dl = |b: &B| -> io::Result<Vec<f32>> {
            let mut v = vec![0.0f32; m * d];
            ok(crate::gpu::pf_d2h(&mut v, off(b, first * d)), "download")?;
            Ok(v)
        };
        let host = Depth { blocks: state.blocks.iter().map(dl).collect::<io::Result<_>>()?, partial: dl(&state.partial)? };
        self.tail(&host, &(0..m).collect::<Vec<_>>())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_dev(&self, cx: &Cx, i: usize, app: &mut AppState, hist: &mut [B; 4], state: &mut DDepth, bank: Option<&DDepth>, mq: Option<[u64; 4]>, p0: usize, next: [Option<usize>; 2]) -> io::Result<()> {
        // Read the next application's experts while this one computes: a chunk
        // this size routes to nearly all of them.
        if let (Some(pf), Some(g)) = (&self.prefetch, &self.gpu_experts) {
            let ahead = std::env::var("WEAVER_LOOP_PF_AHEAD").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).min(1); // 2 measured slower: its reads queue behind the first
            super::super::cache::prefetch_cap((self.cfg.n_experts + 32) * ahead.max(1));
            for j in next.into_iter().flatten().take(ahead) {
                let want: Vec<usize> = {
                    let g = g.lock().expect("expert cache");
                    (0..self.cfg.n_experts).filter(|&e| !g.map.contains_key(&(j, e))).collect()
                };
                for e in want {
                    pf.request(j, e);
                }
            }
        }
        let c = &self.cfg;
        let (n, d) = (cx.n, cx.d);
        let l = &self.layers[i];
        let nq = if l.local { 1 } else { 3 };
        let mut ft = std::time::Instant::now();
        let mut streams: Vec<B> = match &l.attn_q {
            None => vec![state.partial.clone(); nq],
            Some(q) => {
                let qd = self.dw(q)?;
                (0..nq).map(|k| cx.mix(state, qd + (k * d * 4) as u64, c.normalize_values)).collect::<io::Result<_>>()?
            }
        };
        fine_add(0, &mut ft);
        let mut norms: Vec<&Vec<f32>> = l.norms.iter().collect();
        let mut messages: Option<Vec<B>> = None;
        if let (Some(bank), Some(mq)) = (bank, mq) {
            let ctrl = l.ctrl.as_ref().ok_or_else(|| bad(format!("layer {i} has no loop controllers")))?;
            let msg: Vec<B> = mq.iter().map(|&q| cx.mix(bank, q, true)).collect::<io::Result<_>>()?;
            if l.local {
                streams = vec![streams[0].clone(), streams[0].clone(), streams[0].clone()];
                norms = vec![norms[0], norms[0], norms[0]];
            }
            streams = (0..3).map(|k| self.ctrl_dev(cx, &ctrl[k], &streams[k], &msg[k])).collect::<io::Result<_>>()?;
            messages = Some(msg);
        }
        fine_add(1, &mut ft);
        let normed: Vec<B> = streams.iter().zip(&norms).map(|(s, w)| Ok(cx.rms(s, self.dw(w)?, c.eps)?)).collect::<io::Result<_>>()?;
        drop(streams);
        fine_add(2, &mut ft);
        let (xq, xk, xv) = if normed.len() == 1 { (&normed[0], &normed[0], &normed[0]) } else { (&normed[0], &normed[1], &normed[2]) };
        let att = self.attention_dev(cx, i, app, hist, xq, xk, xv, p0, &mut ft)?;
        drop(normed);
        let att = self.conv_dev(cx, &l.attn_conv, &att, &mut hist[2], None)?;
        fine_add(8, &mut ft);
        if l.boundary {
            let sealed = std::mem::replace(&mut state.partial, att);
            state.blocks.push(sealed);
        } else {
            state.partial = cx.add(&state.partial, &att)?;
        }
        fine_add(13, &mut ft);
        let mut ms = cx.mix(state, self.dw(&l.mlp_q)?, c.normalize_values)?;
        fine_add(9, &mut ft);
        if let (Some(msg), Some(ctrl)) = (&messages, &l.ctrl) {
            ms = self.ctrl_dev(cx, &ctrl[3], &ms, &msg[3])?;
        }
        fine_add(1, &mut ft);
        let mi = cx.rms(&ms, self.dw(&l.mlp_norm)?, c.eps)?;
        drop(ms);
        fine_add(2, &mut ft);
        // Router scores come home to pick experts; everything else stays.
        cx.prep(&mi, d)?;
        let sc = cx.mm(&l.router)?;
        let mut scores = vec![0.0f32; n * c.n_experts];
        ok(crate::gpu::pf_d2h(&mut scores, sc.ptr), "router download")?;
        drop(sc);
        let (picked, weights) = self.route(l, &scores, n);
        fine_add(10, &mut ft);
        let mo = cx.buf(n * d)?;
        {
            let g = self.gpu_experts.as_ref().ok_or_else(|| bad("device prefill needs the expert cache"))?;
            let mut g = g.lock().expect("expert cache");
            if !g.run_rows_dev(&self.st, c, i, &l.experts, &picked, &weights, mi.ptr, mo.ptr, n, self.prefetch.as_ref())? {
                return Err(bad(format!("device prefill: the grouped experts were refused ({})", crate::gpu::last_error())));
            }
        }
        drop(mi);
        fine_add(11, &mut ft);
        let mo = self.conv_dev(cx, &l.mlp_conv, &mo, &mut hist[3], None)?;
        fine_add(12, &mut ft);
        state.partial = cx.add(&state.partial, &mo)?;
        fine_add(13, &mut ft);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_dev(&self, cx: &Cx, i: usize, app: &mut AppState, hist: &mut [B; 4], xq: &B, xk: &B, xv: &B, p0: usize, ft: &mut std::time::Instant) -> io::Result<B> {
        let c = &self.cfg;
        let (n, d) = (cx.n, cx.d);
        let l = &self.layers[i];
        let (h, kvh, hd) = c.geom(i);
        let kv = kvh * hd;
        let dr = c.d_rel;
        let (q, r, gate, sink, k_raw, v_raw, gen_k, gen_v);
        if Rc::ptr_eq(xq, xk) && Rc::ptr_eq(xq, xv) {
            cx.prep(xq, d)?;
            q = cx.mm(&l.wq)?;
            r = cx.mm(&l.wr)?;
            gate = cx.mm(&l.wg)?;
            sink = cx.mm(&l.ws)?;
            k_raw = cx.mm(&l.wk)?;
            v_raw = cx.mm(&l.wv)?;
            gen_k = taps(&l.kconv).map(|p| cx.mm(p)).transpose()?;
            gen_v = taps(&l.vconv).map(|p| cx.mm(p)).transpose()?;
        } else {
            cx.prep(xq, d)?;
            q = cx.mm(&l.wq)?;
            r = cx.mm(&l.wr)?;
            gate = cx.mm(&l.wg)?;
            sink = cx.mm(&l.ws)?;
            cx.prep(xk, d)?;
            k_raw = cx.mm(&l.wk)?;
            gen_k = taps(&l.kconv).map(|p| cx.mm(p)).transpose()?;
            cx.prep(xv, d)?;
            v_raw = cx.mm(&l.wv)?;
            gen_v = taps(&l.vconv).map(|p| cx.mm(p)).transpose()?;
        }
        fine_add(3, ft);
        let k = self.conv_dev(cx, &l.kconv, &k_raw, &mut hist[0], gen_k.as_ref())?;
        let v = self.conv_dev(cx, &l.vconv, &v_raw, &mut hist[1], gen_v.as_ref())?;
        drop((k_raw, v_raw, gen_k, gen_v));
        fine_add(4, ft);
        let tau = !l.local;
        ok(crate::gpu::pf_vec(q.ptr, n, h, hd, self.dw(&l.qscale)?, c.qk_clip, 0, tau, p0, c.log_alpha, c.log_floor, c.eps), "q clip")?;
        ok(crate::gpu::pf_vec(r.ptr, n, h, dr, self.dw(&l.rscale)?, c.rel_clip, 0, tau, p0, c.log_alpha, c.log_floor, c.eps), "r clip")?;
        ok(crate::gpu::pf_vec(k.ptr, n, kvh, hd, 0, c.qk_clip, 0, false, p0, c.log_alpha, c.log_floor, c.eps), "k clip")?;
        if c.value_norm {
            ok(crate::gpu::pf_vec(v.ptr, n, kvh, hd, 0, 0.0, 1, false, p0, c.log_alpha, c.log_floor, c.eps), "v norm")?;
        }
        fine_add(5, ft);
        if !app.device(kv) {
            return Err(bad("device prefill: no device KV for this layer"));
        }
        let ctx = cx.buf(n * h * hd)?;
        if gate.n != ctx.n {
            return Err(bad("device prefill: gate projection shape"));
        }
        let mut t0 = 0;
        while t0 < n {
            let m = ATTN_ROWS.min(n - t0);
            ok(crate::gpu::pf_kv_put(off(&k, t0 * kv), off(&v, t0 * kv), app.dev_k, app.dev_v, m, kv, app.pushed % app.cap, app.cap, app.q4), "kv write")?;
            app.pushed += m;
            let held = app.pushed.min(app.cap);
            let geom = [h, kvh, hd, dr, l.rel_extent, if l.local { c.window } else { 0 }, app.cap, p0 + t0, app.pushed - held, app.q4 as usize];
            ok(
                crate::gpu::pf_attn(off(&q, t0 * h * hd), off(&r, t0 * h * dr), off(&sink, t0 * h), app.dev_k, app.dev_v, l.table_dev, m, geom, (hd as f32).powf(-0.5), off(&ctx, t0 * h * hd)),
                "attention",
            )?;
            t0 += m;
        }
        fine_add(6, ft);
        drop((q, r, sink, k, v));
        ok(crate::gpu::pf_gate(ctx.ptr, gate.ptr, ctx.n), "gate")?;
        drop(gate);
        cx.prep(&ctx, h * hd)?;
        let o = cx.mm(&l.wo)?;
        fine_add(7, ft);
        Ok(o)
    }
}

fn taps(conv: &Conv) -> Option<&Lin> {
    match conv {
        Conv::Dynamic { proj, .. } => Some(proj),
        Conv::Static { .. } => None,
    }
}

impl LoopLayer {
    /// The shapes the device ops assume.
    fn local_dims_ok(&self, c: &LoopConfig) -> bool {
        let d = c.hidden;
        self.router.cols == d && self.wq.cols == d && self.wo.rows == d && c.conv_width >= 2
    }
}
