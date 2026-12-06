use super::*;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use weaver_model::safetensors::{DType, SafeTensors};

use crate::math::{bf16_to_f32, dot, threads};

#[cfg(cuda)]
#[path = "devstep.rs"]
pub(crate) mod devstep;
mod dev;

pub struct LoopLayer {
    local: bool,
    boundary: bool,
    /// `[nq * D]`; `None` on layer 0, which reads the partial block directly.
    attn_q: Option<Vec<f32>>,
    mlp_q: Vec<f32>,
    /// One norm (local) or three (Q, K, V).
    norms: Vec<Vec<f32>>,
    mlp_norm: Vec<f32>,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wr: Lin,
    wg: Lin,
    ws: Lin,
    wo: Lin,
    /// `[d_rel * rel_extent]`
    table: Vec<f32>,
    /// The table on the card, when attention runs there.
    table_dev: u64,
    rel_extent: usize,
    qscale: Vec<f32>,
    rscale: Vec<f32>,
    kconv: Conv,
    vconv: Conv,
    attn_conv: Conv,
    mlp_conv: Conv,
    router: Lin,
    router_bias: Vec<f32>,
    pub experts: Experts,
    /// attn, k, v, mlp — loop-core layers only.
    ctrl: Option<[Controller; 4]>,
}

pub struct LoopModel {
    pub cfg: LoopConfig,
    pub dir: PathBuf,
    st: Arc<SafeTensors>,
    embed_name: String,
    embed_norm: Vec<f32>,
    pub layers: Vec<LoopLayer>,
    msg_q: Vec<f32>,
    msg_kv_q: Vec<f32>,
    output_q: Vec<f32>,
    norm: Vec<f32>,
    unembed: Lin,
    on_gpu: bool,
    /// Round the host KV to f16 (see [`LoopModel::set_host_kv_f16`]).
    host_kv_f16: bool,
    /// The card's KV ring format: 0 f16, 1 4-bit ([`kv_q4_pack`]), 2 8-bit ([`kv_q8_pack`]).
    kv_mode: u8,
    /// Routed experts cached in VRAM, in their stored encoding.
    gpu_experts: Option<Arc<std::sync::Mutex<GpuExperts>>>,
    filler: Option<cache::Filler>,
    /// Decode read-ahead of the next layer's predicted experts.
    prefetch: Option<Prefetch>,
    /// The device-resident decode step, when the card holds everything it needs.
    #[cfg(cuda)]
    devstep: Option<devstep::DevDecode>,
    /// Cleared by tests (and `set_devstep`) to run the host-glue path for A/B.
    devstep_on: std::sync::atomic::AtomicBool,
    /// Small constants uploaded for the device prefill, by host address.
    devw: std::sync::Mutex<std::collections::HashMap<(usize, usize), u64>>,
    /// Whether every dense weight has a device copy the prefill ops can use.
    dev_lins: std::sync::Mutex<Option<bool>>,
}

/// The checkpoint's tensors, across shards.
pub(crate) struct Ckpt {
    files: Vec<Arc<SafeTensors>>,
}

impl Ckpt {
    fn open(dir: &Path) -> io::Result<Ckpt> {
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .filter(|p| {
                // The MTP draft head ships beside the text weights; it is not ours.
                p.file_name().and_then(|n| n.to_str()).map_or(true, |n| !n.starts_with("mtp"))
            })
            .collect();
        names.sort();
        if names.is_empty() {
            return Err(bad(format!("no *.safetensors in {}", dir.display())));
        }
        let files = names.iter().map(|p| SafeTensors::open(p).map(Arc::new)).collect::<io::Result<_>>()?;
        Ok(Ckpt { files })
    }

    fn file(&self, name: &str) -> io::Result<&Arc<SafeTensors>> {
        self.files
            .iter()
            .find(|f| f.info(name).is_some())
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("checkpoint has no '{name}'")))
    }

    fn has(&self, name: &str) -> bool {
        self.files.iter().any(|f| f.info(name).is_some())
    }

    fn f32(&self, name: &str) -> io::Result<Vec<f32>> {
        self.file(name)?.read_f32(name)
    }

    fn lin(&self, name: &str) -> io::Result<Lin> {
        let f = self.file(name)?;
        let info = f.info(name).expect("present");
        if info.shape.len() != 2 {
            return Err(bad(format!("{name}: expected a matrix, shape {:?}", info.shape)));
        }
        let (rows, cols) = (info.shape[0], info.shape[1]);
        let w = match info.dtype {
            DType::Bf16 => f.read_bf16_raw(name)?,
            _ => f.read_f32(name)?.into_iter().map(crate::math::f32_to_bf16).collect(),
        };
        Ok(Lin { w, rows, cols })
    }
}

/// Contexts longer than this use a narrow KV ring unless told otherwise.
pub(crate) const KV_Q4_AUTO_ABOVE: usize = 16384;
/// Past this the 8-bit ring no longer leaves the experts room on an 8 GB card,
/// and the automatic choice falls back to 4-bit.
pub(crate) const KV_Q8_AUTO_UNTIL: usize = 131072;

/// The device KV ring format for a context of `ctx` tokens: `WEAVER_LOOP_KV=f16|q8|q4`, else the
/// older `WEAVER_LOOP_KV_Q4=1/0` (q4 / f16). Otherwise f16 up to [`KV_Q4_AUTO_ABOVE`], 8-bit above
/// it, and 4-bit only past [`KV_Q8_AUTO_UNTIL`] (user's decision, 2026-12-03): 8-bit is
/// within 0.04% of f16 NLL in decode and still 37 tok/s at 32k and 29 at 98k on the 8 GB
/// card, where 4-bit costs +0.65-1.0% NLL for 41-44 and 35-37.
pub(crate) fn kv_mode_from_env(ctx: usize) -> u8 {
    if let Ok(v) = std::env::var("WEAVER_LOOP_KV") {
        match v.trim().to_ascii_lowercase().as_str() {
            "f16" | "16" | "0" => return 0,
            "q4" | "4" => return 1,
            "q8" | "8" => return 2,
            "" | "auto" => {}
            other => eprintln!("WEAVER_LOOP_KV={other}: expected f16, q8 or q4; using the default"),
        }
    }
    match std::env::var("WEAVER_LOOP_KV_Q4") {
        Ok(v) => (v != "0") as u8,
        Err(_) if ctx <= KV_Q4_AUTO_ABOVE => 0,
        Err(_) if ctx <= KV_Q8_AUTO_UNTIL => 2,
        Err(_) => 1,
    }
}

impl LoopModel {
    pub fn load(dir: &Path) -> io::Result<LoopModel> {
        let gpu_on = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(true);
        Self::load_opts(dir, gpu_on)
    }

    /// `gpu: false` keeps every weight on the host (the exact f32 path).
    pub fn load_opts(dir: &Path, gpu: bool) -> io::Result<LoopModel> {
        Self::load_with(dir, gpu, 4096)
    }

    /// Bytes of device KV a context of `ctx` tokens takes (K and V per layer
    /// application; window layers hold `window + chunk` rows).
    pub fn device_kv_bytes(cfg: &LoopConfig, ctx: usize, kv_mode: u8) -> usize {
        cfg.schedule()
            .iter()
            .map(|&(i, _)| {
                let (_, kvh, hd) = cfg.geom(i);
                let row = kv_row_bytes(kv_mode, kvh * hd);
                let cap = if cfg.local[i] { (cfg.window + ATTN_ROWS).min(ctx) } else { ctx };
                cap * row * 2
            })
            .sum()
    }

    /// As [`load_opts`](Self::load_opts), with the card's expert pool sized
    /// to leave room for a `ctx`-token device KV.
    pub fn load_with(dir: &Path, gpu: bool, ctx: usize) -> io::Result<LoopModel> {
        let cfg = LoopConfig::from_dir(dir)?.ok_or_else(|| bad("not a depth-mixed (Inkling 2) checkpoint"))?;
        q3_autoload(dir);
        let ck = Ckpt::open(dir)?;
        let p = "model.llm.";
        let d = cfg.hidden;
        let embed_name = format!("{p}embed.weight");
        let st = ck.file(&embed_name)?.clone();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(Self::load_layer(&ck, &cfg, i)?);
        }
        let (msg_q, msg_kv_q) = if cfg.looped.is_some() {
            (ck.f32(&format!("{p}middle_cycle_cross_pass_queries"))?, ck.f32(&format!("{p}middle_cycle_cross_pass_kv_queries"))?)
        } else {
            (Vec::new(), Vec::new())
        };
        let unembed = ck.lin(&format!("{p}unembed.weight"))?;
        if unembed.cols != d || unembed.rows != cfg.vocab {
            return Err(bad("unembed shape does not match the config"));
        }
        let mut m = LoopModel {
            embed_norm: ck.f32(&format!("{p}embed_norm.weight"))?,
            output_q: ck.f32(&format!("{p}attn_res.output_query"))?,
            norm: ck.f32(&format!("{p}norm.weight"))?,
            msg_q,
            msg_kv_q,
            unembed,
            layers,
            embed_name,
            st,
            dir: dir.to_path_buf(),
            cfg,
            on_gpu: false,
            host_kv_f16: false,
            kv_mode: 0,
            gpu_experts: None,
            filler: None,
            prefetch: None,
            #[cfg(cuda)]
            devstep: None,
            devstep_on: std::sync::atomic::AtomicBool::new(true),
            devw: Default::default(),
            dev_lins: Default::default(),
        };
        if gpu {
            // 4-bit KV above 16k of context (user's decision, 2026-12-02): it is
            // what fits 64k-128k beside the experts on an 8 GB card and is +30%
            // decode at 16k, for +0.46% NLL at 8k (+0.62% at 511 tokens). Short
            // contexts keep the f16 KV. WEAVER_LOOP_KV_Q4=1/0 forces either way.
            m.kv_mode = kv_mode_from_env(ctx);
            m.on_gpu = m.upload_to_gpu();
            if let Some(p) = std::env::var("WEAVER_LOOP_ATTN_TILED").ok().and_then(|v| v.parse::<i32>().ok()) {
                crate::gpu::loop_set_attn_policy(p);
            }
            if m.on_gpu && std::env::var("WEAVER_LOOP_GPU_EXPERTS").map_or(true, |v| v != "0") {
                // The dense half at 4 bits by default: it nearly doubles the
                // expert slots (438 -> 770 with 1.8 GB of the card taken by
                // another program; hit rate 72.7% -> 82.3%, decode +35%) for
                // +1.55% PPL on 512 wikitext tokens (6.675 -> 6.778). Speed
                // first was the user's decision (2026-11-24);
                // WEAVER_LOOP_DENSE_Q4=0 keeps the bf16 dense half.
                if std::env::var("WEAVER_LOOP_DENSE_Q4").map_or(true, |v| v != "0") {
                    let head = std::env::var("WEAVER_HEAD_BITS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4) == 4;
                    m.shed_dense_to_q4(head);
                }
                let kv = if m.gpu_attention() { Self::device_kv_bytes(&m.cfg, ctx, m.kv_mode) } else { 0 };
                // The device-resident step's scratch and histories come out of the pool.
                #[cfg(cuda)]
                let kv = kv + if devstep::enabled() { devstep::reserve_bytes(&m.cfg) } else { 0 };
                m.gpu_experts = GpuExperts::new(&m.cfg.expert_geom(), &m.layers.iter().map(|l| &l.experts).collect::<Vec<_>>(), kv).map(|g| Arc::new(std::sync::Mutex::new(g)));
                if m.gpu_experts.is_some() && std::env::var("WEAVER_LOOP_PREFETCH").map_or(true, |v| v != "0") {
                    m.prefetch = Some(Prefetch::new(m.st.clone(), m.layers.iter().map(|l| l.experts.spec()).collect()));
                }
                if std::env::var("WEAVER_LOOP_RAM_FILL").map_or(true, |v| v != "0") && std::env::var("WEAVER_LOOP_RAM_TIER_MIB").map_or(true, |v| v != "0") {
                    if let Some(g) = &m.gpu_experts {
                        m.filler = Some(cache::Filler::start(g.clone(), m.st.clone(), m.layers.iter().map(|l| l.experts.spec()).collect(), m.cfg.n_experts));
                    }
                }
                #[cfg(cuda)]
                {
                    m.devstep = devstep::DevDecode::build(&m);
                }
            }
        }
        Ok(m)
    }

    fn load_layer(ck: &Ckpt, cfg: &LoopConfig, i: usize) -> io::Result<LoopLayer> {
        let p = format!("model.llm.layers.{i}.");
        let a = format!("{p}attn.");
        let local = cfg.local[i];
        let (h, kvh, hd) = cfg.geom(i);
        let d = cfg.hidden;
        let nq = if local { 1 } else { 3 };
        let attn_q = if i == 0 {
            None
        } else {
            let q = ck.f32(&format!("model.llm.attn_res.attn_queries.{}", i - 1))?;
            if q.len() != nq * d {
                return Err(bad(format!("layer {i}: attention query has {} values, want {}", q.len(), nq * d)));
            }
            Some(q)
        };
        let norms = if local {
            vec![ck.f32(&format!("{p}attn_norm.weight"))?]
        } else {
            vec![
                ck.f32(&format!("{p}q_input_norm.weight"))?,
                ck.f32(&format!("{p}k_input_norm.weight"))?,
                ck.f32(&format!("{p}v_input_norm.weight"))?,
            ]
        };
        let w = cfg.conv_width;
        let static_conv = |name: &str, channels: usize| -> io::Result<Conv> {
            let v = ck.f32(name)?;
            if v.len() != channels * w {
                return Err(bad(format!("{name}: {} taps, want {}", v.len(), channels * w)));
            }
            Ok(Conv::Static { w: v, channels })
        };
        let kv = kvh * hd;
        let (kconv, vconv) = if local {
            (static_conv(&format!("{a}k_sconv.weight"), kv)?, static_conv(&format!("{a}v_sconv.weight"), kv)?)
        } else {
            let dync = |which: &str| -> io::Result<Conv> {
                Ok(Conv::Dynamic {
                    static_w: ck.f32(&format!("{a}{which}_sconv.static_w"))?,
                    proj: ck.lin(&format!("{a}{which}_sconv.weight_proj"))?,
                    channels: kv,
                    heads: kvh,
                })
            };
            (dync("k")?, dync("v")?)
        };
        let ctrl = match &cfg.looped {
            Some(l) if (l.start..l.end).contains(&i) => {
                let c = |n: &str| -> io::Result<Controller> {
                    Ok(Controller {
                        down: ck.lin(&format!("{p}controllers.{n}.down_weight"))?,
                        gain: ck.lin(&format!("{p}controllers.{n}.gain_weight"))?,
                        forget: ck.lin(&format!("{p}controllers.{n}.forget_weight"))?,
                    })
                };
                Some([c("attn")?, c("k")?, c("v")?, c("mlp")?])
            }
            _ => None,
        };
        let rel_extent = if local { cfg.window } else { cfg.rel_extent };
        let table = ck.f32(&format!("{a}rel_logits_proj.proj"))?;
        if table.len() != cfg.d_rel * rel_extent {
            return Err(bad(format!("layer {i}: relative table has {} values", table.len())));
        }
        let e = format!("{p}mlp.experts.");
        let w13 = format!("{e}w13_weight");
        let w2 = format!("{e}w2_weight");
        let f13 = ck.file(&w13)?;
        let i13 = f13.info(&w13).expect("present").clone();
        let i2 = ck.file(&w2)?.info(&w2).expect("present").clone();
        let nat = nat_store().filter(|n| i < n.size.len());
        let int3 = nat.is_some() || q3_store().is_some();
        let fmt = if nat.is_some() {
            ExpertFmt::Native
        } else if int3 {
            ExpertFmt::Int3
        } else {
            match i13.dtype {
                DType::U8 => ExpertFmt::Nvfp4,
                DType::F8E4M3 => ExpertFmt::Mxfp8,
                other => return Err(bad(format!("{w13}: expert dtype {other:?} is not NVFP4 or MXFP8"))),
            }
        };
        let widen = |c: usize| if fmt == ExpertFmt::Nvfp4 { c * 2 } else { c };
        let (rows13, cols13) = if int3 { (2 * cfg.inter, d) } else { (i13.shape[1], widen(i13.shape[2])) };
        let (rows2, cols2) = if int3 { (d, cfg.inter) } else { (i2.shape[1], widen(i2.shape[2])) };
        if i13.shape[0] != cfg.n_experts || i2.shape[0] != cfg.n_experts {
            return Err(bad(format!("layer {i}: expert shapes {:?} / {:?} do not match the config", i13.shape, i2.shape)));
        }
        let (outer13, outer2) = if let Some(n) = nat {
            let r = i * cfg.n_experts..(i + 1) * cfg.n_experts;
            (n.o13[r.clone()].to_vec(), n.o2[r].to_vec())
        } else if fmt == ExpertFmt::Nvfp4 {
            let o = |n: &str| -> io::Result<Vec<f32>> {
                let amax = ck.f32(&format!("{n}_amax"))?;
                let den = ck.f32(&format!("{n}_outer_scale_denominator"))?;
                let den = *den.first().ok_or_else(|| bad("empty outer-scale denominator"))?;
                if !(den > 0.0) {
                    return Err(bad("NVFP4 outer-scale denominator must be positive"));
                }
                Ok(amax.into_iter().map(|a| a / den).collect())
            };
            (o(&w13)?, o(&w2)?)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(LoopLayer {
            local,
            boundary: i % cfg.block == 0,
            attn_q,
            mlp_q: ck.f32(&format!("model.llm.attn_res.mlp_queries.{i}"))?,
            norms,
            mlp_norm: ck.f32(&format!("{p}mlp_norm.weight"))?,
            wq: ck.lin(&format!("{a}wq_du.weight"))?,
            wk: ck.lin(&format!("{a}wk_dv.weight"))?,
            wv: ck.lin(&format!("{a}wv_dv.weight"))?,
            wr: ck.lin(&format!("{a}wr_du.weight"))?,
            wg: ck.lin(&format!("{a}gate_attn.weight"))?,
            ws: ck.lin(&format!("{a}attn_sink_proj.weight"))?,
            wo: ck.lin(&format!("{a}wo_ud.weight"))?,
            table,
            table_dev: 0,
            rel_extent,
            qscale: ck.f32(&format!("{a}q_l2_clip.scale"))?,
            rscale: ck.f32(&format!("{a}rel_l2_clip.scale"))?,
            kconv,
            vconv,
            attn_conv: static_conv(&format!("{p}attn_sconv.weight"), d)?,
            mlp_conv: static_conv(&format!("{p}mlp_sconv.weight"), d)?,
            router: ck.lin(&format!("{p}mlp.gate.weight"))?,
            router_bias: if ck.has(&format!("{p}mlp.gate.bias")) {
                ck.f32(&format!("{p}mlp.gate.bias"))?
            } else {
                vec![0.0; cfg.n_experts]
            },
            experts: Experts {
                fmt,
                layer: i,
                w13,
                w2,
                outer13,
                outer2,
                rows13,
                cols13,
                rows2,
                cols2,
                nat: nat.map(|n| NativeSpec { ty13: n.ty13[i], ty2: n.ty2[i], off2: n.off2[i], size: n.size[i], pool: n.pool(i) }),
            },
            ctrl,
        }
        .check(cfg, h, hd))
    }

    /// Mirror every dense projection on the card at bf16. The experts stay on
    /// the host: 14 GB of them do not fit an 8 GB card.
    fn upload_to_gpu(&mut self) -> bool {
        if !crate::gpu::init() {
            return false;
        }
        let mut ok = crate::gpu::upload_bf16_raw(&self.unembed.w);
        for l in &self.layers {
            for lin in l.lins() {
                ok &= crate::gpu::upload_bf16_raw(&lin.w);
            }
        }
        if ok {
            // The card reads the relative table distance-major (`[extent][d_rel]`)
            // so one key's 16 logits are one 64-byte load instead of 16 strided
            // ones; the host keeps the checkpoint's `[d_rel][extent]`.
            let dr = self.cfg.d_rel;
            for l in &mut self.layers {
                let ext = l.rel_extent;
                let mut bytes = Vec::with_capacity(l.table.len() * 4);
                for d in 0..ext {
                    for k in 0..dr {
                        bytes.extend_from_slice(&l.table[k * ext + d].to_le_bytes());
                    }
                }
                if let Some(a) = crate::gpu::alloc(bytes.len()) {
                    if crate::gpu::copy_in(a, &bytes) {
                        l.table_dev = a;
                    } else {
                        crate::gpu::free_ptr(a);
                    }
                }
            }
        }
        ok
    }

    pub fn on_gpu(&self) -> bool {
        self.on_gpu
    }

    /// Whether single-token decode runs as the device-resident step.
    pub fn has_devstep(&self) -> bool {
        #[cfg(cuda)]
        {
            return self.devstep.is_some() && self.devstep_on.load(std::sync::atomic::Ordering::Relaxed);
        }
        #[allow(unreachable_code)]
        false
    }

    /// Turn the device-resident decode step on or off at run time (A/B, tests).
    pub fn set_devstep(&self, on: bool) {
        self.devstep_on.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Replace the card's bf16 copy of every dense projection with the engine's
    /// 4-bit one (`q4_register_bf16`: groups of 128 columns, verified against
    /// the host before the bf16 copy is freed), as the 35B's dense half does.
    /// `head`: the unembedding too (926 MB of the 1.9 GB). Returns
    /// `(projections converted, device bytes before, after)`.
    pub fn shed_dense_to_q4(&mut self, head: bool) -> (usize, usize, usize) {
        let before = crate::gpu::resident_bytes();
        let mut n = 0;
        if head && crate::gpu::q4_register_bf16(&self.unembed.w, self.unembed.rows, self.unembed.cols) {
            n += 1;
        }
        for l in &self.layers {
            for lin in l.lins() {
                if crate::gpu::q4_register_bf16(&lin.w, lin.rows, lin.cols) {
                    n += 1;
                }
            }
        }
        (n, before, crate::gpu::resident_bytes())
    }

    /// Store the host KV at f16 precision, as the card does, so a host model
    /// can check the card's arithmetic like for like. Applies to new states.
    pub fn set_host_kv_f16(&mut self, on: bool) {
        self.host_kv_f16 = on;
    }

    /// Attention runs on the card: the dense half is there, every relative
    /// table uploaded, and the geometry fits the kernel (head_dim 128,
    /// extent <= 1024). `WEAVER_LOOP_GPU_ATTN=0` keeps it on the host.
    pub fn gpu_attention(&self) -> bool {
        self.on_gpu
            && std::env::var("WEAVER_LOOP_GPU_ATTN").map_or(true, |v| v != "0")
            && self.layers.iter().enumerate().all(|(i, l)| {
                let (h, kvh, hd) = self.cfg.geom(i);
                l.table_dev != 0 && hd == 128 && l.rel_extent <= 1024 && h % kvh == 0
            })
    }

    /// Free about `bytes` of expert slots (least recently used first) so a
    /// scratch allocation can succeed. False when nothing could be freed.
    fn release_experts(&self, bytes: usize) -> bool {
        match &self.gpu_experts {
            Some(g) => g.lock().expect("expert cache").release(bytes) > 0,
            None => false,
        }
    }

    /// Predict the next application's experts by running its router on this
    /// layer's MoE input (the residual stream moves little between layers) and
    /// read the ones not resident ahead of time.
    fn predict_next(&self, pf: &Prefetch, j: usize, x: &[f32]) {
        let c = &self.cfg;
        let l = &self.layers[j];
        let scores = l.router.apply(x);
        let choice = |e: usize| {
            let s = crate::math::sigmoid(scores[e]);
            if c.gate_bias { s + l.router_bias[e] } else { s }
        };
        let mut order: Vec<usize> = (0..c.n_experts).collect();
        order.sort_by(|&a, &b| choice(b).partial_cmp(&choice(a)).unwrap_or(std::cmp::Ordering::Equal));
        let Some(g) = &self.gpu_experts else { return };
        let want: Vec<usize> = {
            let g = g.lock().expect("expert cache");
            order[..c.top_k].iter().copied().filter(|&e| !g.map.contains_key(&(j, e)) && !g.ram.holds((j, e))).collect()
        };
        for e in want {
            pf.request(j, e);
        }
    }

    /// `(issued, used, dropped)` of the decode read-ahead.
    pub fn prefetch_stats(&self) -> Option<(u64, u64, u64)> {
        self.prefetch.as_ref().map(|p| p.stats())
    }

    /// `(bytes held, capacity, hits, blobs saved from the card, lowest MemAvailable seen)` of the pinned host-RAM expert tier.
    pub fn ram_tier_stats(&self) -> Option<(usize, usize, u64, u64, u64)> {
        self.gpu_experts.as_ref().map(|g| {
            let g = g.lock().expect("expert cache");
            (g.ram.bytes(), g.ram.cap(), g.ram.hits(), g.ram.saves(), g.ram.min_avail())
        })
    }

    /// `(blobs the background fill added, card copy-ahead issued, used by their layer, host wait seconds on the copy queue)`.
    pub fn ram_fill_stats(&self) -> Option<(u64, u64, u64, f64, usize)> {
        self.gpu_experts.as_ref().map(|g| {
            let g = g.lock().expect("expert cache");
            (g.ram.filled(), g.vpf.issued, g.vpf.used, g.vpf.wait_ns as f64 * 1e-9, g.grown_slots)
        })
    }

    /// `(slots, hits, misses, bytes uploaded)` of the VRAM expert cache.
    pub fn expert_cache_stats(&self) -> Option<(usize, u64, u64, u64)> {
        self.gpu_experts.as_ref().map(|g| {
            let g = g.lock().expect("expert cache");
            (g.pools.iter().map(|p| p.slots.len()).sum(), g.hits, g.misses, g.bytes)
        })
    }

    pub fn n_params(&self) -> u64 {
        let c = &self.cfg;
        let dense: u64 = self.layers.iter().map(|l| l.lins().map(|x| x.w.len() as u64).sum::<u64>()).sum();
        let experts = c.n_layers as u64 * c.n_experts as u64 * 3 * c.hidden as u64 * c.inter as u64;
        dense + experts + 2 * c.vocab as u64 * c.hidden as u64
    }

    /// The short-convolution width, which recovers a KV row width from an
    /// application's history (used by `LoopState::snapshot`).
    pub fn conv_width(&self) -> usize {
        self.cfg.conv_width
    }

    pub fn new_state(&self, ctx: usize) -> LoopState {
        let c = &self.cfg;
        let sched = c.schedule();
        let h = c.conv_width - 1;
        let apps = sched
            .iter()
            .map(|&(i, _)| {
                let (_, kvh, hd) = c.geom(i);
                let kv = kvh * hd;
                // Window layers keep a chunk of slack beyond the window: a
                // chunk's keys are appended before its rows attend.
                let cap = if c.local[i] { (c.window + ATTN_ROWS).min(ctx.max(1)) } else { ctx.max(1) };
                AppState {
                    cap,
                    pushed: 0,
                    dev_k: 0,
                    dev_v: 0,
                    dev_tried: false,
                    f16: self.host_kv_f16,
                    kvq: self.kv_mode,
                    k: Vec::with_capacity(cap.min(4096) * kv),
                    v: Vec::with_capacity(cap.min(4096) * kv),
                    k_hist: vec![0.0; h * kv],
                    v_hist: vec![0.0; h * kv],
                    attn_hist: vec![0.0; h * c.hidden],
                    mlp_hist: vec![0.0; h * c.hidden],
                }
            })
            .collect();
        LoopState { pos: 0, apps, ctx, dev: Vec::new() }
    }

    fn embed_row(&self, id: u32) -> io::Result<Vec<f32>> {
        let d = self.cfg.hidden;
        if id as usize >= self.cfg.vocab {
            return Err(bad(format!("token {id} is outside the vocabulary")));
        }
        let mut raw = vec![0u8; d * 2];
        self.st.read_raw_at(&self.embed_name, (id as u64) * (d as u64) * 2, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    }

    /// Run `ids` through the model from the state's next position, in chunks of
    /// [`prefill_chunk`] rows: every layer application sees a chunk's rows
    /// together (one GEMM per projection, the routed experts grouped). Returns
    /// the softcapped scores for the last row, or for every row with `all`.
    pub fn forward(&self, st: &mut LoopState, ids: &[u32], all: bool) -> io::Result<Vec<Vec<f32>>> {
        self.forward_chunked(st, ids, all, prefill_chunk())
    }

    /// [`forward`](Self::forward) with an explicit chunk (at most
    /// [`prefill_chunk`], which sized the window rings).
    pub fn forward_chunked(&self, st: &mut LoopState, ids: &[u32], all: bool, chunk: usize) -> io::Result<Vec<Vec<f32>>> {
        let mut chunk = chunk.max(1);
        if self.dev_ok() {
            chunk = chunk.min(Self::dev_chunk());
        }
        let mut out = Vec::new();
        if self.dev_ok() && ids.len() > 1 {
            // Layer-major within a group of rows (see `forward_group_dev`).
            let group = Self::dev_group().max(chunk);
            let groups = ids.len().div_ceil(group);
            for (gi, part) in ids.chunks(group).enumerate() {
                let want = all || gi + 1 == groups;
                let mut got = if part.len() > chunk { self.forward_group_dev(st, part, all, want, chunk)? } else { self.forward_chunk(st, part, all, want)? };
                out.append(&mut got);
            }
            return Ok(out);
        }
        for (ci, part) in ids.chunks(chunk).enumerate() {
            let last_chunk = (ci + 1) * chunk >= ids.len();
            let mut got = self.forward_chunk(st, part, all, all || last_chunk)?;
            out.append(&mut got);
        }
        Ok(out)
    }

    /// Run one token through the model at the state's next position. Returns
    /// the softcapped scores when `want`.
    pub fn step(&self, st: &mut LoopState, id: u32, want: bool) -> io::Result<Option<Vec<f32>>> {
        let mut v = self.forward_chunk(st, &[id], false, want)?;
        Ok(v.pop())
    }

    fn forward_chunk(&self, st: &mut LoopState, ids: &[u32], all: bool, want: bool) -> io::Result<Vec<Vec<f32>>> {
        self.forward_chunk_p(st, ids, all, want, usize::MAX)
    }

    /// [`forward_chunk`](Self::forward_chunk) with at most `passes` loop passes: the
    /// early-exit draft of self-speculation (`spec.rs`). The skipped passes' applications
    /// are left untouched, the tail layers run on the shallower state.
    pub(super) fn forward_chunk_p(&self, st: &mut LoopState, ids: &[u32], all: bool, want: bool, passes: usize) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let n = ids.len();
        let d = c.hidden;
        if n == 0 {
            return Ok(Vec::new());
        }
        if st.pos + n > st.ctx {
            return Err(bad(format!("context full ({} tokens)", st.ctx)));
        }
        #[cfg(cuda)]
        {
            if n == 1 && self.has_devstep() {
                if let Some(dd) = &self.devstep {
                    if let Some(r) = dd.step(self, st, ids[0], want, passes)? {
                        return Ok(r.into_iter().collect());
                    }
                }
            }
            devstep::hists_to_host(st);
        }
        if n > 1 && passes == usize::MAX && self.dev_ok() {
            return self.forward_chunk_dev(st, ids, all, want);
        }
        let p0 = st.pos;
        let mut x = Vec::with_capacity(n * d);
        for &id in ids {
            x.extend(rms(&self.embed_row(id)?, Some(&self.embed_norm), c.eps));
        }
        let mut state = Depth { blocks: Vec::new(), partial: x };
        let sched = c.schedule();
        let mut app = 0usize;
        let mut run = |state: &mut Depth, i: usize, bank: Option<&Depth>, mq: Option<[&[f32]; 4]>, app: &mut usize| -> io::Result<()> {
            let tl = std::time::Instant::now();
            let next = [sched.get(*app + 1).map(|&(j, _)| j), sched.get(*app + 2).map(|&(j, _)| j)];
            let r = self.layer(i, &mut st.apps[*app], state, bank, mq, p0, n, next);
            #[cfg(all(test, cuda))]
            devstep::TRACE.with(|t| {
                if let Some(t) = t.borrow_mut().as_mut() {
                    t.push(state.partial.clone());
                }
            });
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
                for pass in 0..l.passes.min(passes) {
                    let bank = if pass > 0 {
                        let b = Depth { blocks: state.blocks[prelude.blocks.len() + 1..].to_vec(), partial: state.partial.clone() };
                        state = prelude.clone();
                        Some(b)
                    } else {
                        None
                    };
                    for (off, i) in (l.start..l.end).enumerate() {
                        let (a, b) = (2 * off, 2 * off + 1);
                        let mq = bank.as_ref().map(|_| {
                            [
                                &self.msg_q[a * d..(a + 1) * d],
                                &self.msg_kv_q[a * d..(a + 1) * d],
                                &self.msg_kv_q[b * d..(b + 1) * d],
                                &self.msg_q[b * d..(b + 1) * d],
                            ]
                        });
                        run(&mut state, i, bank.as_ref(), mq, &mut app)?;
                    }
                }
                app = l.start + l.passes * (l.end - l.start);
                for i in l.end..c.n_layers {
                    run(&mut state, i, None, None, &mut app)?;
                }
            }
        }
        st.pos += n;
        if !want {
            return Ok(Vec::new());
        }
        let rows: Vec<usize> = if all { (0..n).collect() } else { vec![n - 1] };
        self.tail(&state, &rows)
    }

    /// The softcapped scores for `rows` of a finished chunk's state.
    pub(super) fn tail(&self, state: &Depth, rows: &[usize]) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let d = c.hidden;
        let m = rows.len();
        let mut hs = Vec::with_capacity(m * d);
        for &r in rows {
            let blocks: Vec<Vec<f32>> = state.blocks.iter().map(|b| b[r * d..(r + 1) * d].to_vec()).collect();
            let h = mix(&blocks, &state.partial[r * d..(r + 1) * d], &self.output_q, 1, c.normalize_values).remove(0);
            hs.extend(rms(&h, Some(&self.norm), c.eps));
        }
        let scores = self.unembed.mm(&hs, m);
        let mut out = Vec::with_capacity(m);
        for r in 0..m {
            let mut l = scores[r * c.vocab..(r + 1) * c.vocab].to_vec();
            if c.softcap > 0.0 {
                for v in l.iter_mut() {
                    *v = c.softcap * (*v / c.softcap).tanh();
                }
            }
            for v in l[c.unpadded_vocab.min(c.vocab)..].iter_mut() {
                *v = f32::NEG_INFINITY;
            }
            out.push(l);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, i: usize, app: &mut AppState, state: &mut Depth, bank: Option<&Depth>, mq: Option<[&[f32]; 4]>, p0: usize, n: usize, next: [Option<usize>; 2]) -> io::Result<()> {
        let c = &self.cfg;
        let d = c.hidden;
        let l = &self.layers[i];
        let nq = if l.local { 1 } else { 3 };
        let mut ft = std::time::Instant::now();
        let mut streams: Vec<Vec<f32>> = match &l.attn_q {
            None => vec![state.partial.clone(); nq],
            Some(q) => mix_rows(&state.blocks, &state.partial, q, nq, c.normalize_values, n, d),
        };
        fine_add(0, &mut ft);
        let mut norms: Vec<&Vec<f32>> = l.norms.iter().collect();
        let mut messages = None;
        if let (Some(bank), Some(mq)) = (bank, mq) {
            let ctrl = l.ctrl.as_ref().ok_or_else(|| bad(format!("layer {i} has no loop controllers")))?;
            let mut qs = Vec::with_capacity(4 * d);
            for q in mq {
                qs.extend_from_slice(q);
            }
            let msg = mix_rows(&bank.blocks, &bank.partial, &qs, 4, true, n, d);
            if l.local {
                streams = vec![streams[0].clone(), streams[0].clone(), streams[0].clone()];
                norms = vec![norms[0], norms[0], norms[0]];
            }
            streams = (0..3).map(|k| ctrl[k].apply_rows(&streams[k], &msg[k], n)).collect();
            messages = Some(msg);
        }
        fine_add(1, &mut ft);
        let normed: Vec<Vec<f32>> = streams.iter().zip(&norms).map(|(s, w)| rms_rows(s, Some(w), c.eps, d)).collect();
        let (xq, xk, xv) = if normed.len() == 1 { (&normed[0], &normed[0], &normed[0]) } else { (&normed[0], &normed[1], &normed[2]) };
        fine_add(2, &mut ft);
        let ta = std::time::Instant::now();
        let att = self.attention(i, app, xq, xk, xv, p0, n)?;
        prof_add(0, ta);
        ft = std::time::Instant::now();
        let att = l.attn_conv.step_rows(&att, &mut app.attn_hist, c.conv_width, None, n);
        fine_add(8, &mut ft);
        if l.boundary {
            let sealed = std::mem::replace(&mut state.partial, att);
            state.blocks.push(sealed);
        } else {
            for (p, a) in state.partial.iter_mut().zip(&att) {
                *p += a;
            }
        }
        fine_add(13, &mut ft);
        let mut ms = mix_rows(&state.blocks, &state.partial, &l.mlp_q, 1, c.normalize_values, n, d).remove(0);
        fine_add(9, &mut ft);
        if let (Some(msg), Some(ctrl)) = (&messages, &l.ctrl) {
            ms = ctrl[3].apply_rows(&ms, &msg[3], n);
        }
        fine_add(1, &mut ft);
        let mi = rms_rows(&ms, Some(&l.mlp_norm), c.eps, d);
        fine_add(2, &mut ft);
        let tm = std::time::Instant::now();
        let mo = self.moe(i, l, &mi, n, next)?;
        prof_add(1, tm);
        ft = std::time::Instant::now();
        let mo = l.mlp_conv.step_rows(&mo, &mut app.mlp_hist, c.conv_width, None, n);
        fine_add(12, &mut ft);
        for (p, m) in state.partial.iter_mut().zip(&mo) {
            *p += m;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, i: usize, app: &mut AppState, xq: &[f32], xk: &[f32], xv: &[f32], p0: usize, n: usize) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let l = &self.layers[i];
        let (h, kvh, hd) = c.geom(i);
        let kv = kvh * hd;
        let dr = c.d_rel;
        // The query-side projections share their input, so decode runs them as
        // one call: one staging copy and one readback for the group instead of
        // one each. A local layer feeds all six from the same row; a full one
        // still fuses the four query-side projections.
        let mut ft = std::time::Instant::now();
        let same = std::ptr::eq(xq.as_ptr(), xk.as_ptr()) && std::ptr::eq(xq.as_ptr(), xv.as_ptr());
        let (mut q, k_raw, v_raw, mut r, gate, sink) = if same {
            let items = [(&l.wq, xq), (&l.wk, xk), (&l.wv, xv), (&l.wr, xq), (&l.wg, xq), (&l.ws, xq)];
            let v = Lin::fused(&items, n).unwrap_or_else(|| items.iter().map(|(w, x)| w.mm(x, n)).collect());
            let [q, k, v, r, g, s]: [Vec<f32>; 6] = v.try_into().ok().expect("six projections");
            (q, k, v, r, g, s)
        } else {
            let items = [(&l.wq, xq), (&l.wr, xq), (&l.wg, xq), (&l.ws, xq)];
            let v = Lin::fused(&items, n).unwrap_or_else(|| items.iter().map(|(w, x)| w.mm(x, n)).collect());
            let [q, r, g, s]: [Vec<f32>; 4] = v.try_into().ok().expect("four projections");
            (q, l.wk.mm(xk, n), l.wv.mm(xv, n), r, g, s)
        };
        fine_add(3, &mut ft);
        let mut k = l.kconv.step_rows(&k_raw, &mut app.k_hist, c.conv_width, Some(xk), n);
        let mut v = l.vconv.step_rows(&v_raw, &mut app.v_hist, c.conv_width, Some(xv), n);
        fine_add(4, &mut ft);
        for t in 0..n {
            let pos = p0 + t;
            let tau = if l.local { 1.0 } else { 1.0 + c.log_alpha * (((pos as f32 + 1.0) / c.log_floor).max(1.0)).ln() };
            for hh in 0..h {
                let o = t * h * hd + hh * hd;
                l2clip(&mut q[o..o + hd], Some(&l.qscale[hh * hd..(hh + 1) * hd]), c.qk_clip, tau);
                let o = t * h * dr + hh * dr;
                l2clip(&mut r[o..o + dr], Some(&l.rscale[hh * dr..(hh + 1) * dr]), c.rel_clip, tau);
            }
            for kh in 0..kvh {
                let o = t * kv + kh * hd;
                l2clip(&mut k[o..o + hd], None, c.qk_clip, 1.0);
                if c.value_norm {
                    let nv = rms(&v[o..o + hd], None, c.eps);
                    v[o..o + hd].copy_from_slice(&nv);
                }
            }
        }
        // Sub-chunks of at most ATTN_ROWS: append their keys, then attend. The
        // window rings carry ATTN_ROWS of slack, so a prompt of any length goes
        // through a layer without the ring growing.
        fine_add(5, &mut ft);
        let on_dev = self.gpu_attention() && app.device(kv);
        let mut ctx = vec![0.0f32; n * h * hd];
        let mut t0 = 0;
        while t0 < n {
            let m = ATTN_ROWS.min(n - t0);
            let (qs, rs, ss) = (&q[t0 * h * hd..(t0 + m) * h * hd], &r[t0 * h * dr..(t0 + m) * h * dr], &sink[t0 * h..(t0 + m) * h]);
            let out = &mut ctx[t0 * h * hd..(t0 + m) * h * hd];
            if on_dev {
                let tp = std::time::Instant::now();
                if !app.push_device(&k[t0 * kv..(t0 + m) * kv], &v[t0 * kv..(t0 + m) * kv], kv, m) {
                    return Err(bad("device KV write failed"));
                }
                prof_add(8, tp);
                let held = app.pushed.min(app.cap);
                let geom = [h, kvh, hd, dr, l.rel_extent, if l.local { c.window } else { 0 }, app.cap, p0 + t0, app.pushed - held, app.kvq as usize];
                let tk = std::time::Instant::now();
                let mut done = crate::gpu::loop_attn(qs, rs, ss, app.dev_k, app.dev_v, l.table_dev, m, geom, (hd as f32).powf(-0.5), out);
                if !done && self.release_experts(512 << 20) {
                    // The card was full: experts give way to the attention scratch.
                    done = crate::gpu::loop_attn(qs, rs, ss, app.dev_k, app.dev_v, l.table_dev, m, geom, (hd as f32).powf(-0.5), out);
                }
                prof_add(9, tk);
                if !done {
                    return Err(bad(format!("device attention failed (rc {}): {}", crate::gpu::loop_attn_rc(), crate::gpu::last_error())));
                }
            } else {
                for t in t0..t0 + m {
                    app.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
                }
                out.copy_from_slice(&attend_host(l.local.then_some(c.window), &l.table, l.rel_extent, dr, app, qs, rs, ss, p0 + t0, m, (h, kvh, hd)));
            }
            t0 += m;
        }
        fine_add(6, &mut ft);
        for (x, g) in ctx.iter_mut().zip(&gate) {
            *x *= crate::math::sigmoid(*g);
        }
        let o = l.wo.mm(&ctx, n);
        fine_add(7, &mut ft);
        Ok(o)
    }

    fn moe(&self, i: usize, l: &LoopLayer, x: &[f32], n: usize, next: [Option<usize>; 2]) -> io::Result<Vec<f32>> {
        let ft = std::time::Instant::now();
        let scores = l.router.mm(x, n);
        let (picked, weights) = self.route(l, &scores, n);
        #[cfg(all(test, cuda))]
        if n == 1 {
            devstep::ROUTES.with(|r| {
                let mut p = picked.clone();
                p.sort_unstable();
                r.borrow_mut().push(p);
            });
        }
        let mut ft = ft;
        fine_add(10, &mut ft);
        self.moe_run(i, l, x, n, next, picked, weights, ft)
    }

    /// Top-k experts and normalised weights per row from the router's scores.
    pub(super) fn route(&self, l: &LoopLayer, scores: &[f32], n: usize) -> (Vec<usize>, Vec<f32>) {
        let c = &self.cfg;
        let k = c.top_k;
        let mut picked = vec![0usize; n * k];
        let mut weights = vec![0.0f32; n * k];
        let one = |t: usize, pk: &mut [usize], wt: &mut [f32]| {
            let s: Vec<f32> = scores[t * c.n_experts..(t + 1) * c.n_experts].iter().map(|&v| crate::math::sigmoid(v)).collect();
            let choice = |e: usize| if c.gate_bias { s[e] + l.router_bias[e] } else { s[e] };
            let mut order: Vec<usize> = (0..c.n_experts).collect();
            order.sort_by(|&a, &b| choice(b).partial_cmp(&choice(a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let top = &order[..k];
            let total: f32 = top.iter().map(|&e| s[e]).sum::<f32>() + 1e-20;
            for (j, &e) in top.iter().enumerate() {
                pk[j] = e;
                wt[j] = s[e] / total * c.route_scale;
            }
        };
        let nt = cores().min(n / 64).max(1);
        let per = n.div_ceil(nt);
        std::thread::scope(|sc| {
            for (ci, (pk, wt)) in picked.chunks_mut(per * k).zip(weights.chunks_mut(per * k)).enumerate() {
                let one = &one;
                sc.spawn(move || {
                    for (r, (p, w)) in pk.chunks_mut(k).zip(wt.chunks_mut(k)).enumerate() {
                        one(ci * per + r, p, w);
                    }
                });
            }
        });
        (picked, weights)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_run(&self, i: usize, l: &LoopLayer, x: &[f32], n: usize, next: [Option<usize>; 2], picked: Vec<usize>, weights: Vec<f32>, mut ft: std::time::Instant) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.hidden;
        // Two applications ahead: the second gets a whole extra layer of
        // compute to hide its reads behind.
        if let (Some(pf), true) = (&self.prefetch, n == 1) {
            for j in next.into_iter().flatten() {
                self.predict_next(pf, j, x);
            }
        }
        if let Some(g) = &self.gpu_experts {
            let mut g = g.lock().expect("expert cache");
            let got = if n == 1 {
                g.run(&self.st, &c.expert_geom(), i, &l.experts, &picked, &weights, x, self.prefetch.as_ref())?
            } else {
                g.run_rows(&self.st, &c.expert_geom(), i, &l.experts, &picked, &weights, x, n)?
            };
            if let Some(y) = got {
                fine_add(11, &mut ft);
                return Ok(y);
            }
        }
        let mut y = vec![0.0f32; n * d];
        for t in 0..n {
            let ks = t * c.top_k..(t + 1) * c.top_k;
            let outs = self.run_experts(l, &picked[ks.clone()], &weights[ks], &x[t * d..(t + 1) * d])?;
            for o in outs {
                for (a, b) in y[t * d..(t + 1) * d].iter_mut().zip(&o) {
                    *a += b;
                }
            }
        }
        Ok(y)
    }

    /// The selected experts' weighted outputs, one per expert, in `picked`
    /// order (summed by the caller in that fixed order, so the result does not
    /// depend on which thread finished first).
    fn run_experts(&self, l: &LoopLayer, picked: &[usize], weights: &[f32], x: &[f32]) -> io::Result<Vec<Vec<f32>>> {
        let ex = &l.experts;
        let nt = threads().max(1).min(picked.len());
        let mut outs: Vec<io::Result<Vec<f32>>> = (0..picked.len()).map(|_| Ok(Vec::new())).collect();
        std::thread::scope(|s| {
            let per = picked.len().div_ceil(nt);
            for (ci, slot) in outs.chunks_mut(per).enumerate() {
                let st = &self.st;
                let c = &self.cfg;
                s.spawn(move || {
                    for (k, o) in slot.iter_mut().enumerate() {
                        let idx = ci * per + k;
                        *o = expert_forward(st, ex, picked[idx], weights[idx], x, c);
                    }
                });
            }
        });
        outs.into_iter().collect()
    }
}

/// Rows per prefill chunk (`WEAVER_LOOP_CHUNK`). The window layers' KV rings
/// carry this much slack beyond the window, so every row of a chunk still sees
/// its whole window after the chunk's keys are appended.
/// Rows per tensor-core GEMM call.
pub(crate) const GEMM_ROWS: usize = 512;

/// Rows attended per sub-chunk; also the window rings' slack beyond the window.
pub(crate) const ATTN_ROWS: usize = 1024;

/// Rows per grouped-expert launch (bounds the card's assignment scratch).
pub(crate) const MOE_ROWS: usize = 1024;

pub fn prefill_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("WEAVER_LOOP_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(8192))
}

pub(crate) fn cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Host attention for `n` rows at positions `p0..p0+n` over the app's cache
/// (which already holds them): GQA, relative bias over `rel_extent`, a sink
/// logit with a zero value, and the window on local layers. Split over
/// (row, head) pairs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_host(window: Option<usize>, table: &[f32], ext: usize, dr: usize, app: &AppState, q: &[f32], r: &[f32], sink: &[f32], p0: usize, n: usize, geom: (usize, usize, usize)) -> Vec<f32> {
    let (h, kvh, hd) = geom;
    let kv = kvh * hd;
    let g = h / kvh;
    let scale = (hd as f32).powf(-0.5);
    let held = app.len(kv);
    let first_kept = app.pushed - held;
    let mut ctx = vec![0.0f32; n * h * hd];
    let work = n * h;
    let nt = cores().min(work).max(1);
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

impl Drop for LoopModel {
    fn drop(&mut self) {
        for l in &self.layers {
            crate::gpu::free_ptr(l.table_dev);
        }
        self.filler = None;
        if let Some(g) = self.gpu_experts.take() {
            for mut p in Arc::try_unwrap(g).ok().and_then(|g| g.into_inner().ok()).map(|g| g.pools).unwrap_or_default() {
                p.free_all();
            }
        }
        self.free_devw();
        if !self.on_gpu {
            return;
        }
        let f = |w: &Vec<u16>| crate::gpu::forget(w.as_ptr() as usize, w.len());
        f(&self.unembed.w);
        for l in &self.layers {
            for lin in l.lins() {
                f(&lin.w);
            }
        }
    }
}

impl LoopLayer {
    fn lins(&self) -> impl Iterator<Item = &Lin> {
        let mut v: Vec<&Lin> = vec![&self.wq, &self.wk, &self.wv, &self.wr, &self.wg, &self.ws, &self.wo, &self.router];
        for c in [&self.kconv, &self.vconv] {
            if let Conv::Dynamic { proj, .. } = c {
                v.push(proj);
            }
        }
        if let Some(ctrl) = &self.ctrl {
            for c in ctrl {
                v.extend([&c.down, &c.gain, &c.forget]);
            }
        }
        v.into_iter()
    }

    fn check(self, cfg: &LoopConfig, h: usize, hd: usize) -> LoopLayer {
        debug_assert_eq!(self.wq.rows, h * hd);
        debug_assert_eq!(self.wr.rows, h * cfg.d_rel);
        debug_assert_eq!(self.qscale.len(), h * hd);
        self
    }
}
