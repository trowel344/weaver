//! Depth-mixture models on the general engine (Inkling).
//!
//! A depth-mixture model carries its residual as a list of sealed blocks plus a
//! running partial (`blocks::depth`): each layer's attention and MoE read a
//! learned mixture of them, and a layer either adds its attention output to the
//! partial or seals the partial and starts a new one. Its layers may repeat: a
//! loop runs a core range of layers several passes, every pass after the first
//! reading a message bank (the previous pass's blocks) through four controllers
//! per layer. The cache is then per layer **application**, not per layer.
//!
//! The mixer is [`RelAttn`](crate::blocks::relattn::RelAttn) (`Attn::Rel`); the
//! MoE is the general one (`Mlp::Moe`, a selection-only router bias, the
//! expert source the model was opened with); the output convolutions and the
//! mixture's queries live in [`LayerDepth`].

use crate::blocks::depth::{mix, mix_rows, Depth};
use crate::blocks::relattn::mm;
use crate::math::{rms, rms_rows, W};
use crate::attn::ring::RingRows;
use crate::model::{ForwardOpts, ForwardOut, Model};

/// The loop: layers `start..end` run `passes` times.
#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

/// What a depth-mixture model carries beyond its layers.
pub struct DepthNet {
    /// The head's mixture query `[d]`.
    pub output_q: Vec<f32>,
    /// The embedding row is RMS-normed with this before the first layer.
    pub embed_norm: Vec<f32>,
    /// Token embeddings, read by row (the table is not held in RAM).
    pub embed: Box<dyn Fn(u32) -> std::io::Result<Vec<f32>> + Send + Sync>,
    pub normalize_values: bool,
    pub eps: f32,
    pub conv_width: usize,
    /// `softcap * tanh(logit / softcap)` (0 = off).
    pub softcap: f32,
    /// Logits from here on are padding, set to -inf.
    pub unpadded_vocab: usize,
    pub looped: Option<Loop>,
    /// Message queries per core layer: `[2 * core x d]` each, as the loop's
    /// controllers read them (attn and MoE from `msg_q`, K and V from `msg_kv_q`).
    pub msg_q: Vec<f32>,
    pub msg_kv_q: Vec<f32>,
    /// Loaded for the card: attention rings, the device step and the device
    /// prefill may run there. False keeps everything on the host.
    pub on_card: bool,
    /// The device prefill's constants (norms, queries, scales, taps) on the
    /// card, by host address.
    pub(crate) consts: std::sync::Mutex<std::collections::HashMap<(usize, usize), u64>>,
}

impl Drop for DepthNet {
    fn drop(&mut self) {
        for (_, p) in self.consts.lock().expect("consts").drain() {
            crate::gpu::free_ptr(p);
        }
    }
}

impl DepthNet {
    /// The layer each application runs, in order.
    pub fn schedule(&self, n_layers: usize) -> Vec<usize> {
        match &self.looped {
            None => (0..n_layers).collect(),
            Some(l) => (0..l.start).chain((0..l.passes).flat_map(|_| l.start..l.end)).chain(l.end..n_layers).collect(),
        }
    }
}

/// A loop controller: `(1 - tanh f) * dest + tanh g * msg`, with `g` and `f`
/// projected from the normed `[dest, msg]` through a `rank` bottleneck.
pub struct Ctrl {
    pub down: W,
    pub gain: W,
    pub forget: W,
    pub rank: usize,
}

impl Ctrl {
    pub(crate) fn apply_rows(&self, dest: &[f32], msg: &[f32], d: usize, n: usize) -> Vec<f32> {
        let mut cat = vec![0.0f32; 2 * n * d];
        crate::math::par_rows(&mut cat, 2 * d, |t, o| {
            o[..d].copy_from_slice(&rms(&dest[t * d..(t + 1) * d], None, 1e-6));
            o[d..].copy_from_slice(&rms(&msg[t * d..(t + 1) * d], None, 1e-6));
        });
        let h = mm(&self.down, self.rank, 2 * d, &cat, n);
        let g = mm(&self.gain, d, self.rank, &h, n);
        let f = mm(&self.forget, d, self.rank, &h, n);
        let mut r = vec![0.0f32; n * d];
        crate::math::par_rows(&mut r, d, |t, o| {
            for (j, v) in o.iter_mut().enumerate() {
                let i = t * d + j;
                *v = (1.0 - f[i].tanh()) * dest[i] + g[i].tanh() * msg[i];
            }
        });
        r
    }
}

/// A layer's part in the depth mixture.
pub struct LayerDepth {
    /// This layer's attention output seals the partial into a block.
    pub boundary: bool,
    /// `[nq * d]` attention mixture queries (1 local, 3 full: Q, K, V); `None`
    /// reads the partial directly.
    pub attn_q: Option<Vec<f32>>,
    pub mlp_q: Vec<f32>,
    /// One norm (local) or three (Q, K, V).
    pub norms: Vec<Vec<f32>>,
    pub mlp_norm: Vec<f32>,
    /// Static output convolutions, `[d x W]`.
    pub attn_conv: Vec<f32>,
    pub mlp_conv: Vec<f32>,
    /// attn Q, K, V and MoE controllers: loop-core layers only.
    pub ctrl: Option<Box<[Ctrl; 4]>>,
    /// The router as stored (bf16 `[n_experts x d]`), for the card's step; the
    /// MoE block's `gate` is the same values widened.
    pub router: Vec<u16>,
}

impl LayerDepth {
    pub fn n_params(&self) -> u64 {
        let c = |c: &Ctrl| (c.down.len() + c.gain.len() + c.forget.len()) as u64;
        (self.attn_q.as_ref().map_or(0, |q| q.len()) + self.mlp_q.len() + self.norms.iter().map(|n| n.len()).sum::<usize>() + self.mlp_norm.len() + self.attn_conv.len() + self.mlp_conv.len()) as u64
            + self.ctrl.as_ref().map_or(0, |cs| cs.iter().map(c).sum::<u64>())
    }
}

/// Load a depth-mixture checkpoint (Inkling 2, safetensors or GGUF) onto the
/// general engine with a context of `ctx`: the model and its expert source.
/// `gpu` false keeps everything on the host.
pub fn load(dir: &std::path::Path, gpu: bool, ctx: usize) -> std::io::Result<(Model, crate::expert::native::NativeExperts)> {
    crate::loopedtrans::LoopModel::load_with(dir, gpu, ctx)?.into_general(ctx)
}

impl Model {
    /// The forward pass of a depth-mixture model, on the host (attention on the
    /// card when it holds the rings).
    pub(crate) fn forward_depth(&mut self, tokens: &[u32], experts: &mut dyn crate::expert::ExpertSource, opts: ForwardOpts) -> ForwardOut {
        let n = tokens.len();
        // Decode on the card when it can hold the step.
        let on_card = self.depth.as_ref().is_some_and(|d| d.on_card);
        if on_card && n == 1 && !opts.no_head && !opts.all_logits && crate::devdec::enabled() {
            let parts = crate::devdec::Parts {
                cfg: &self.cfg,
                layers: &self.layers,
                embed: &self.embed,
                head: &self.lm_head,
                norm: &self.norm,
                cache: &mut self.cache,
                streams: None,
                depth: self.depth.as_deref(),
            };
            if let Some(last) = self.dev.step(parts, tokens[0], experts) {
                return ForwardOut { rows: vec![last.clone()], last, exit: None, hidden: Vec::new() };
            }
        }
        // The host path reads the convolution histories.
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        // A prompt on the card, layer-major.
        if on_card && n > 1 && !opts.no_head && crate::depth_dev::usable(self, experts) {
            let rows = self.prefill_depth_dev(tokens, experts, opts.all_logits);
            let last = rows.last().cloned().unwrap_or_default();
            return ForwardOut { last, rows, exit: None, hidden: Vec::new() };
        }
        let net = self.depth.as_deref().expect("a depth-mixture model");
        let d = self.cfg.hidden;
        let w = net.conv_width;
        let p0 = self.cache.layers.iter().map(|l| l.ring.as_ref().map_or(0, |r| r.pushed)).max().unwrap_or(0);
        let mut x = Vec::with_capacity(n * d);
        for &id in tokens {
            let row = (net.embed)(id).expect("embedding row");
            x.extend(rms(&row, Some(&net.embed_norm), net.eps));
        }
        let mut state = Depth { blocks: Vec::new(), partial: x };
        let card = net.on_card && crate::gpu::init();
        // One application: the layer `i`, its cache `app`, and on a pass after
        // the first the message bank and the core offset of the layer.
        let mut run = |model: &mut Model, state: &mut Depth, i: usize, app: usize, bank: Option<(&Depth, usize)>| {
            let net = model.depth.as_deref().expect("depth");
            let layer = &model.layers[i];
            let ld = layer.depth.as_deref().expect("a depth layer");
            let crate::attn::Attn::Rel(ra) = &layer.attn else { panic!("layer {i} of a depth model is not relative attention") };
            let local = ra.window.is_some();
            let nq = if local { 1 } else { 3 };
            let mut streams: Vec<Vec<f32>> = match &ld.attn_q {
                None => vec![state.partial.clone(); nq],
                Some(q) => mix_rows(&state.blocks, &state.partial, q, nq, net.normalize_values, n, d),
            };
            let mut norms: Vec<&Vec<f32>> = ld.norms.iter().collect();
            let mut messages = None;
            if let Some((bank, off)) = bank {
                let ctrl = ld.ctrl.as_ref().unwrap_or_else(|| panic!("layer {i} has no loop controllers"));
                let (a, b) = (2 * off, 2 * off + 1);
                let mut qs = Vec::with_capacity(4 * d);
                qs.extend_from_slice(&net.msg_q[a * d..(a + 1) * d]);
                qs.extend_from_slice(&net.msg_kv_q[a * d..(a + 1) * d]);
                qs.extend_from_slice(&net.msg_kv_q[b * d..(b + 1) * d]);
                qs.extend_from_slice(&net.msg_q[b * d..(b + 1) * d]);
                let msg = mix_rows(&bank.blocks, &bank.partial, &qs, 4, true, n, d);
                if local {
                    streams = vec![streams[0].clone(), streams[0].clone(), streams[0].clone()];
                    norms = vec![norms[0], norms[0], norms[0]];
                }
                streams = (0..3).map(|k| ctrl[k].apply_rows(&streams[k], &msg[k], d, n)).collect();
                messages = Some(msg);
            }
            let normed: Vec<Vec<f32>> = streams.iter().zip(&norms).map(|(s, wn)| rms_rows(s, Some(wn), net.eps, d)).collect();
            let (xq, xk, xv) = if normed.len() == 1 { (&normed[0], &normed[0], &normed[0]) } else { (&normed[0], &normed[1], &normed[2]) };
            let c = &mut model.cache.layers[app];
            let ring = c.ring.as_mut().expect("a ring per application");
            let [kh, vh, ah, mh] = &mut c.hists;
            let att = ra.forward(ring, kh, vh, xq, xk, xv, p0, n, w, card);
            let att = crate::blocks::conv::step_rows(crate::blocks::conv::Taps::Static(&ld.attn_conv), d, &att, ah, w, None, n);
            if ld.boundary {
                let sealed = std::mem::replace(&mut state.partial, att);
                state.blocks.push(sealed);
            } else {
                for (p, a) in state.partial.iter_mut().zip(&att) {
                    *p += a;
                }
            }
            let mut ms = mix_rows(&state.blocks, &state.partial, &ld.mlp_q, 1, net.normalize_values, n, d).remove(0);
            if let (Some(msg), Some(ctrl)) = (&messages, &ld.ctrl) {
                ms = ctrl[3].apply_rows(&ms, &msg[3], d, n);
            }
            let mi = rms_rows(&ms, Some(&ld.mlp_norm), net.eps, d);
            let mo = match &layer.mlp {
                crate::moe::Mlp::Moe(p) => crate::moe::moe_block(p, &mi, n, d, i, experts),
                crate::moe::Mlp::Dense(m) => crate::moe::expert_mlp_rows(&mi, n, &m.gate, &m.up, &m.down, d, m.down.len() / d),
            };
            let mo = crate::blocks::conv::step_rows(crate::blocks::conv::Taps::Static(&ld.mlp_conv), d, &mo, mh, w, None, n);
            for (p, m) in state.partial.iter_mut().zip(&mo) {
                *p += m;
            }
        };
        let nl = self.layers.len();
        let looped = net.looped.clone();
        let mut app = 0usize;
        match looped {
            None => {
                for i in 0..nl {
                    run(self, &mut state, i, app, None);
                    app += 1;
                }
            }
            Some(l) => {
                for i in 0..l.start {
                    run(self, &mut state, i, app, None);
                    app += 1;
                }
                let prelude = state.clone();
                for pass in 0..l.passes {
                    let bank = if pass > 0 {
                        let b = Depth { blocks: state.blocks[prelude.blocks.len() + 1..].to_vec(), partial: state.partial.clone() };
                        state = prelude.clone();
                        Some(b)
                    } else {
                        None
                    };
                    for (off, i) in (l.start..l.end).enumerate() {
                        run(self, &mut state, i, app, bank.as_ref().map(|b| (b, off)));
                        app += 1;
                    }
                }
                for i in l.end..nl {
                    run(self, &mut state, i, app, None);
                    app += 1;
                }
            }
        }
        for c in &mut self.cache.layers {
            c.len = p0 + n;
        }
        if opts.no_head {
            return ForwardOut { last: Vec::new(), rows: Vec::new(), exit: None, hidden: Vec::new() };
        }
        let rows: Vec<usize> = if opts.all_logits { (0..n).collect() } else { vec![n - 1] };
        let out = self.depth_head(&state, &rows);
        let last = out.last().cloned().unwrap_or_default();
        ForwardOut { last, rows: out, exit: None, hidden: Vec::new() }
    }

    /// The softcapped logits of `rows` of a finished state.
    pub(crate) fn depth_head(&self, state: &Depth, rows: &[usize]) -> Vec<Vec<f32>> {
        let net = self.depth.as_deref().expect("depth");
        let (d, vocab) = (self.cfg.hidden, self.cfg.vocab);
        let m = rows.len();
        let mut hs = Vec::with_capacity(m * d);
        for &r in rows {
            let blocks: Vec<Vec<f32>> = state.blocks.iter().map(|b| b[r * d..(r + 1) * d].to_vec()).collect();
            let h = mix(&blocks, &state.partial[r * d..(r + 1) * d], &net.output_q, 1, net.normalize_values).remove(0);
            hs.extend(rms(&h, Some(&self.norm), net.eps));
        }
        let scores = mm(&self.lm_head, vocab, d, &hs, m);
        (0..m)
            .map(|r| {
                let mut l = scores[r * vocab..(r + 1) * vocab].to_vec();
                if net.softcap > 0.0 {
                    for v in l.iter_mut() {
                        *v = net.softcap * (*v / net.softcap).tanh();
                    }
                }
                for v in l[net.unpadded_vocab.min(vocab)..].iter_mut() {
                    *v = f32::NEG_INFINITY;
                }
                l
            })
            .collect()
    }
}

/// A full copy of a depth model's state at one position (KV rows included),
/// for reusing a decoded system prefix across conversations and restarts.
pub(crate) struct DepthSnapshot {
    pub(crate) pos: usize,
    pub(crate) apps: Vec<AppSnap>,
}

pub(crate) struct AppSnap {
    pub(crate) ring: RingRows,
    /// K, V, attention output, MoE output.
    pub(crate) hists: [Vec<f32>; 4],
}

impl DepthSnapshot {
    /// Write this snapshot for reuse after a restart, tagged with `sig` (the
    /// checkpoint it belongs to) and the exact `ids` it covers. Written to a
    /// sibling `.tmp` and renamed, so an interrupted write cannot corrupt the
    /// previous snapshot.
    pub(crate) fn save(&self, path: &std::path::Path, sig: u64, ids: &[u32]) -> std::io::Result<()> {
        use std::io::Write;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("tmp");
        let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        w.write_all(b"WSYS")?;
        w.write_all(&1u32.to_le_bytes())?;
        w.write_all(&sig.to_le_bytes())?;
        w.write_all(&(ids.len() as u32).to_le_bytes())?;
        for id in ids {
            w.write_all(&id.to_le_bytes())?;
        }
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.apps.len() as u32).to_le_bytes())?;
        for a in &self.apps {
            let r = &a.ring;
            w.write_all(&(r.pushed as u64).to_le_bytes())?;
            w.write_all(&[r.kvq, r.f16 as u8, r.host.is_some() as u8])?;
            w.write_all(&(r.k.len() as u64).to_le_bytes())?;
            w.write_all(&r.k)?;
            w.write_all(&(r.v.len() as u64).to_le_bytes())?;
            w.write_all(&r.v)?;
            for h in &a.hists {
                w.write_all(&(h.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, h)?;
            }
            if let Some((k, v)) = &a.ring.host {
                w.write_all(&(k.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, k)?;
                w.write_all(&(v.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, v)?;
            }
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)
    }

    /// [`save`](Self::save)'s inverse. `Ok(None)` when the file is absent or
    /// belongs to another checkpoint or another prompt; a corrupt file is an
    /// error the caller can ignore and re-prefill past.
    pub(crate) fn load(path: &std::path::Path, sig: u64, ids: &[u32]) -> std::io::Result<Option<DepthSnapshot>> {
        use std::io::Read;
        let f = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut r = std::io::BufReader::with_capacity(1 << 20, f);
        let dbg = std::env::var_os("WEAVER_SERVE_STATS").is_some();
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"WSYS" {
            if dbg {
                eprintln!("  ink: cache magic {magic:?}");
            }
            return Ok(None);
        }
        let ver = rd_u32(&mut r)?;
        if ver != 1 {
            if dbg {
                eprintln!("  ink: cache version {ver}");
            }
            return Ok(None);
        }
        let stored = rd_u64(&mut r)?;
        if stored != sig {
            if dbg {
                eprintln!("  ink: cache sig {stored:016x} != {sig:016x}");
            }
            return Ok(None);
        }
        let n = rd_u32(&mut r)? as usize;
        if n != ids.len() || n > (1 << 20) {
            if std::env::var_os("WEAVER_SERVE_STATS").is_some() {
                eprintln!("  ink: cached prefix has {n} tokens, this prompt's is {}", ids.len());
            }
            return Ok(None);
        }
        for (i, &want) in ids.iter().enumerate() {
            let got = rd_u32(&mut r)?;
            if got != want {
                if std::env::var_os("WEAVER_SERVE_STATS").is_some() {
                    eprintln!("  ink: cached prefix differs at token {i}: stored {got}, prompt has {want}");
                }
                return Ok(None);
            }
        }
        let pos = rd_u64(&mut r)? as usize;
        let na = rd_u32(&mut r)? as usize;
        if na == 0 || na > 1024 {
            return Ok(None);
        }
        let mut apps = Vec::with_capacity(na);
        for _ in 0..na {
            let pushed = rd_u64(&mut r)? as usize;
            let mut h = [0u8; 3];
            r.read_exact(&mut h)?;
            let (kvq, f16, host) = (h[0], h[1] != 0, h[2] != 0);
            let klen = rd_u64(&mut r)? as usize;
            if klen > (4 << 30) {
                return Ok(None);
            }
            let mut k = vec![0u8; klen];
            r.read_exact(&mut k)?;
            let vlen = rd_u64(&mut r)? as usize;
            if vlen > (4 << 30) {
                return Ok(None);
            }
            let mut v = vec![0u8; vlen];
            r.read_exact(&mut v)?;
            let mut hists = Vec::with_capacity(4);
            for _ in 0..4 {
                let n = rd_u32(&mut r)? as usize;
                hists.push(read_f32s(&mut r, n)?);
            }
            let host = if host {
                let kn = rd_u32(&mut r)? as usize;
                let k = read_f32s(&mut r, kn)?;
                let vn = rd_u32(&mut r)? as usize;
                let v = read_f32s(&mut r, vn)?;
                Some((k, v))
            } else {
                None
            };
            apps.push(AppSnap { ring: RingRows { pushed, kvq, f16, k, v, host }, hists: hists.try_into().expect("four histories") });
        }
        Ok(Some(DepthSnapshot { pos, apps }))
    }
}

fn rd_u32(r: &mut impl std::io::Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64(r: &mut impl std::io::Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// The engine's state arrays are native little-endian f32 (x86-64, aarch64).
fn write_f32s(w: &mut impl std::io::Write, v: &[f32]) -> std::io::Result<()> {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    w.write_all(b)
}

fn read_f32s(r: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut v = vec![0.0f32; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(b)?;
    Ok(v)
}


/// A cheap rewind point: each application's ring position and histories. KV
/// rows are not copied; rows past the point are ignored and overwritten as
/// the state grows again (a window ring keeps `ATTN_ROWS` of slack for this).
pub struct DepthMark {
    apps: Vec<(usize, usize, [Vec<f32>; 4])>,
}

impl Model {
    /// Where the state is now, to come back to with [`Model::depth_rewind`].
    pub fn depth_mark(&mut self) -> DepthMark {
        self.dev.sync_host(&mut self.cache);
        DepthMark {
            apps: self
                .cache
                .layers
                .iter()
                .map(|l| {
                    let r = l.ring.as_ref().expect("ring");
                    (r.pushed, r.k.len(), l.hists.clone())
                })
                .collect(),
        }
    }

    pub fn depth_rewind(&mut self, m: &DepthMark) {
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        for (l, (pushed, klen, hists)) in self.cache.layers.iter_mut().zip(&m.apps) {
            let r = l.ring.as_mut().expect("ring");
            r.pushed = *pushed;
            r.k.truncate(*klen);
            r.v.truncate(*klen);
            l.hists.clone_from(hists);
            l.len = *pushed;
        }
    }

    /// Allocate every application's ring on the card now (a server's warm-up),
    /// so the first request does not pay for it. False if the card refused one.
    pub fn depth_prepare(&mut self) -> bool {
        self.cache.layers.iter_mut().filter_map(|l| l.ring.as_mut()).all(|r| r.device(r.width))
    }

    /// Positions the state covers.
    pub fn depth_pos(&self) -> usize {
        self.cache.layers.iter().filter_map(|l| l.ring.as_ref()).map(|r| r.pushed).max().unwrap_or(0)
    }

    /// A full copy of the state (KV rows included), in the looped engine's
    /// snapshot format so a system prefix cached on disk stays valid.
    pub(crate) fn depth_snapshot(&mut self) -> Result<DepthSnapshot, String> {
        self.dev.sync_host(&mut self.cache);
        let pos = self.depth_pos();
        let mut apps = Vec::with_capacity(self.cache.layers.len());
        for l in &self.cache.layers {
            let r = l.ring.as_ref().ok_or("no ring")?;
            apps.push(AppSnap { ring: r.save(r.width)?, hists: l.hists.clone() });
        }
        Ok(DepthSnapshot { pos, apps })
    }

    /// Put a [`Model::depth_snapshot`] back; false (state unusable, reset it)
    /// when it does not fit this model.
    pub(crate) fn depth_restore(&mut self, s: &DepthSnapshot) -> bool {
        self.dev.sync_host(&mut self.cache);
        self.dev.invalidate();
        if s.apps.len() != self.cache.layers.len() {
            return false;
        }
        for (l, p) in self.cache.layers.iter_mut().zip(&s.apps) {
            if p.hists.iter().zip(&l.hists).any(|(a, b)| a.len() != b.len()) {
                return false;
            }
            let Some(r) = l.ring.as_mut() else { return false };
            let w = r.width;
            if !r.load(&p.ring, w) {
                return false;
            }
            l.hists.clone_from(&p.hists);
            l.len = s.pos;
        }
        true
    }
}
