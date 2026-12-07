use super::*;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use weaver_model::safetensors::{DType, SafeTensors};


#[path = "general.rs"]
mod general;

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
    /// Round the host KV to f16 (like-for-like checks against the card).
    host_kv_f16: bool,
    /// The card's KV ring format: 0 f16, 1 4-bit ([`kv_q4_pack`]), 2 8-bit ([`kv_q8_pack`]).
    kv_mode: u8,
    /// Routed experts cached in VRAM, in their stored encoding.
    gpu_experts: Option<Arc<std::sync::Mutex<GpuExperts>>>,
    filler: Option<cache::Filler>,
    /// Decode read-ahead of the next layer's predicted experts.
    prefetch: Option<Prefetch>,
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
                let kv = kv + if crate::devdec::enabled() { step_reserve_bytes(&m.cfg) } else { 0 };
                m.gpu_experts = GpuExperts::new(&m.cfg.expert_geom(), &m.layers.iter().map(|l| &l.experts).collect::<Vec<_>>(), kv).map(|g| Arc::new(std::sync::Mutex::new(g)));
                if m.gpu_experts.is_some() && std::env::var("WEAVER_LOOP_PREFETCH").map_or(true, |v| v != "0") {
                    m.prefetch = Some(Prefetch::new(m.st.clone(), m.layers.iter().map(|l| l.experts.spec()).collect()));
                }
                if std::env::var("WEAVER_LOOP_RAM_FILL").map_or(true, |v| v != "0") && std::env::var("WEAVER_LOOP_RAM_TIER_MIB").map_or(true, |v| v != "0") {
                    if let Some(g) = &m.gpu_experts {
                        m.filler = Some(cache::Filler::start(g.clone(), m.st.clone(), m.layers.iter().map(|l| l.experts.spec()).collect(), m.cfg.n_experts));
                    }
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







    pub fn n_params(&self) -> u64 {
        let c = &self.cfg;
        let dense: u64 = self.layers.iter().map(|l| l.lins().map(|x| x.w.len() as u64).sum::<u64>()).sum();
        let experts = c.n_layers as u64 * c.n_experts as u64 * 3 * c.hidden as u64 * c.inter as u64;
        dense + experts + 2 * c.vocab as u64 * c.hidden as u64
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

/// Bytes of card memory the general engine's depth step (`devdec/imp/depth.rs`)
/// takes for its scratch and one state's histories, so the expert pool can
/// leave room for them.
fn step_reserve_bytes(cfg: &LoopConfig) -> usize {
    const MAX_SRC: usize = 16;
    let d = cfg.hidden;
    let kv = cfg.kv_heads * cfg.head_dim;
    let per_state = cfg.schedule().len() * (6 * d + 6 * kv) * 4;
    (cfg.vocab + 4 * MAX_SRC * d + 64 * d + 64 * cfg.heads * cfg.head_dim) * 4 + per_state + (2 << 20)
}

pub fn prefill_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("WEAVER_LOOP_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(8192))
}

pub(crate) fn cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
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
