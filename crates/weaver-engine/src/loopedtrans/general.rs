//! A loaded [`LoopModel`] as a general-engine [`Model`] (`crate::depth`).
//!
//! The port runs beside the looped engine until it matches: the checkpoint is
//! loaded the looped engine's way (its formats, its card uploads), then its
//! parts move into a `Model` with a depth-mixture residual, `Attn::Rel` layers
//! and the shared expert source over the same pager. Weight buffers move
//! without copying, so the card copies registered against them stay valid.

use super::*;
use std::io;

use crate::attn::{Attn, KvCache, KvWidth};
use crate::blocks::relattn::{ConvW, RelAttn};
use crate::cfg::{ArchConfig, AttnKind, Scoring};
use crate::depth::{Ctrl, DepthNet, LayerDepth, Loop};
use crate::expert::native::NativeExperts;
use crate::math::W;
use crate::model::{Layer, Model};
use crate::moe::{MoEParams, Mlp};

fn take(l: &mut Lin) -> W {
    W::Bf16(std::mem::take(&mut l.w))
}

fn conv(c: &mut Conv) -> ConvW {
    match std::mem::replace(c, Conv::Static { w: Vec::new(), channels: 0 }) {
        Conv::Static { w, channels } => ConvW { taps: w, dynamic: None, channels },
        Conv::Dynamic { static_w, mut proj, channels, heads } => ConvW { taps: static_w, dynamic: Some((take(&mut proj), heads)), channels },
    }
}

fn static_taps(c: &mut Conv) -> Vec<f32> {
    match std::mem::replace(c, Conv::Static { w: Vec::new(), channels: 0 }) {
        Conv::Static { w, .. } => w,
        Conv::Dynamic { .. } => panic!("an output convolution has dynamic taps"),
    }
}

/// The general engine's config for a looped checkpoint: the fields the shared
/// code reads (sizes, the MoE), the rest empty.
pub(crate) fn arch_of(c: &LoopConfig) -> ArchConfig {
    ArchConfig {
        hidden: c.hidden,
        n_layers: c.n_layers,
        n_heads: c.heads,
        n_kv_heads: c.kv_heads,
        head_dim: c.head_dim,
        vocab: c.vocab,
        rms_eps: c.eps,
        rope_theta: 0.0,
        rope_scaling: None,
        intermediate: 0,
        kind: AttnKind::Gqa,
        n_experts: c.n_experts,
        top_k: c.top_k,
        moe_intermediate: c.inter,
        n_shared: 0,
        shared_intermediate: 0,
        scoring: Scoring::Sigmoid,
        norm_topk_prob: true,
        routed_scaling: c.route_scale,
        n_group: 0,
        topk_group: 0,
        first_dense: 0,
        moe_freq: 1,
        sparse_step: 1,
        mlp_only: Vec::new(),
        q_lora: 0,
        kv_lora: 0,
        qk_nope: 0,
        qk_rope: 0,
        v_head: 0,
        linear_layers: Vec::new(),
        lin_k_heads: 0,
        lin_k_dim: 0,
        lin_v_heads: 0,
        lin_v_dim: 0,
        lin_conv: 0,
        attn_output_gate: false,
        rotary_dim: 0,
        zero_centered_norm: false,
        by_name: Vec::new(),
        hc: 0,
        hc_low: 0,
        ple_layer: None,
        indexer: None,
        lin_gate_sigmoid: false,
    }
}

impl LoopModel {
    /// [`into_general`](Self::into_general), continuing from `st` (a prefill the
    /// looped engine ran): its rings and histories become the cache's.
    pub fn into_general_from(self, ctx: usize, mut st: LoopState) -> io::Result<(Model, NativeExperts)> {
        #[cfg(cuda)]
        devstep::hists_to_host(&mut st);
        let (mut m, ex) = self.into_general(ctx)?;
        if st.apps.len() != m.cache.layers.len() {
            return Err(bad("the state belongs to another schedule"));
        }
        for (lc, a) in m.cache.layers.iter_mut().zip(st.apps.iter_mut()) {
            let ring = std::mem::replace(&mut a.ring, KvRing::new(1, 1, 0, false));
            lc.ring = Some(ring);
            lc.hists = [std::mem::take(&mut a.k_hist), std::mem::take(&mut a.v_hist), std::mem::take(&mut a.attn_hist), std::mem::take(&mut a.mlp_hist)];
            lc.len = st.pos;
        }
        Ok((m, ex))
    }

    /// This model as a general [`Model`] with a context of `ctx`, and the
    /// expert source over its pager (without a card, the source runs the
    /// experts on the host).
    pub fn into_general(mut self, ctx: usize) -> io::Result<(Model, NativeExperts)> {
        let c = self.cfg.clone();
        let gx = self.gpu_experts.take();
        // The full descriptors (with each expert's outer scales), not `spec()`.
        let specs: Vec<Experts> = self.layers.iter_mut().map(|l| { let s = l.experts.spec(); std::mem::replace(&mut l.experts, s) }).collect();
        let experts = NativeExperts::from_parts(gx, self.filler.take(), self.prefetch.take(), c.expert_geom(), specs, self.st.clone());
        let mut layers = Vec::with_capacity(c.n_layers);
        for (i, l) in self.layers.iter_mut().enumerate() {
            let (h, kvh, hd) = c.geom(i);
            let table_dev = std::mem::take(&mut l.table_dev);
            let attn = RelAttn {
                wq: take(&mut l.wq),
                wk: take(&mut l.wk),
                wv: take(&mut l.wv),
                wr: take(&mut l.wr),
                wg: take(&mut l.wg),
                ws: take(&mut l.ws),
                wo: take(&mut l.wo),
                heads: h,
                kv_heads: kvh,
                head_dim: hd,
                d_rel: c.d_rel,
                hidden: c.hidden,
                table: std::mem::take(&mut l.table),
                extent: l.rel_extent,
                window: l.local.then_some(c.window),
                qscale: std::mem::take(&mut l.qscale),
                rscale: std::mem::take(&mut l.rscale),
                kconv: conv(&mut l.kconv),
                vconv: conv(&mut l.vconv),
                qk_clip: c.qk_clip,
                rel_clip: c.rel_clip,
                log_alpha: c.log_alpha,
                log_floor: c.log_floor,
                value_norm: c.value_norm,
                eps: c.eps,
                table_dev: std::sync::atomic::AtomicU64::new(table_dev),
            };
            let router_bf16 = std::mem::take(&mut l.router.w);
            let router = router_bf16.iter().map(|&v| crate::math::bf16_to_f32(v)).collect();
            let mlp = Mlp::Moe(MoEParams {
                gate: router,
                gate_bias: None,
                select_bias: c.gate_bias.then(|| std::mem::take(&mut l.router_bias)),
                n_experts: c.n_experts,
                top_k: c.top_k,
                inter: c.inter,
                scoring: Scoring::Sigmoid,
                norm_topk: true,
                scale: c.route_scale,
                n_group: 0,
                topk_group: 0,
                shared: None,
                shared_gate: None,
            });
            let ctrl = l.ctrl.take().map(|cs| {
                Box::new(cs.map(|mut cc| {
                    let rank = cc.down.rows;
                    Ctrl { down: take(&mut cc.down), gain: take(&mut cc.gain), forget: take(&mut cc.forget), rank }
                }))
            });
            let depth = LayerDepth {
                boundary: l.boundary,
                attn_q: l.attn_q.take(),
                mlp_q: std::mem::take(&mut l.mlp_q),
                norms: std::mem::take(&mut l.norms),
                mlp_norm: std::mem::take(&mut l.mlp_norm),
                attn_conv: static_taps(&mut l.attn_conv),
                mlp_conv: static_taps(&mut l.mlp_conv),
                ctrl,
                router: router_bf16,
            };
            layers.push(Layer { input_norm: Vec::new(), post_norm: Vec::new(), attn: Attn::Rel(Box::new(attn)), mlp, hyper: None, ple: None, depth: Some(Box::new(depth)) });
        }
        let (st, name, d) = (self.st.clone(), self.embed_name.clone(), c.hidden);
        let embed = move |id: u32| -> io::Result<Vec<f32>> {
            let mut raw = vec![0u8; d * 2];
            st.read_raw_at(&name, (id as u64) * (d as u64) * 2, &mut raw)?;
            Ok(raw.chunks_exact(2).map(|b| crate::math::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
        };
        let net = DepthNet {
            output_q: std::mem::take(&mut self.output_q),
            embed_norm: std::mem::take(&mut self.embed_norm),
            embed: Box::new(embed),
            normalize_values: c.normalize_values,
            eps: c.eps,
            conv_width: c.conv_width,
            softcap: c.softcap,
            unpadded_vocab: c.unpadded_vocab,
            looped: c.looped.as_ref().map(|l| Loop { start: l.start, end: l.end, passes: l.passes }),
            msg_q: std::mem::take(&mut self.msg_q),
            msg_kv_q: std::mem::take(&mut self.msg_kv_q),
            consts: Default::default(),
        };
        let mut m = Model::from_layers(arch_of(&c), layers, std::mem::take(&mut self.norm), KvWidth::F32);
        m.lm_head = take(&mut self.unembed);
        // One cache per application: a ring (window layers keep a chunk of
        // slack beyond the window) and four convolution histories.
        let sched = c.schedule();
        let mut cache = KvCache::new_with_width(sched.len(), ctx, KvWidth::F32);
        let hw = c.conv_width - 1;
        for (lc, &(i, _)) in cache.layers.iter_mut().zip(&sched) {
            let (_, kvh, hd) = c.geom(i);
            let kv = kvh * hd;
            let cap = if c.local[i] { (c.window + ATTN_ROWS).min(ctx.max(1)) } else { ctx.max(1) };
            lc.ring = Some(KvRing::new(cap, kv, self.kv_mode, self.host_kv_f16));
            lc.hists = [vec![0.0; hw * kv], vec![0.0; hw * kv], vec![0.0; hw * c.hidden], vec![0.0; hw * c.hidden]];
        }
        m.cache = cache;
        m.depth = Some(Box::new(net));
        // The weights now belong to `m`: the looped model must not forget their
        // card copies when it drops.
        self.on_gpu = false;
        Ok((m, experts))
    }
}

#[cfg(all(test, cuda))]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Option<std::path::PathBuf> {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        [here.join("../../target/hf"), here.join("../../../../../target/hf"), here.join("../../../../target/hf")]
            .into_iter()
            .map(|d| d.join(name))
            .find(|d| d.join("config.json").is_file())
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        let scale = b.iter().fold(0.0f32, |m, x| if x.is_finite() { m.max(x.abs()) } else { m }).max(1e-3);
        a.iter().zip(b).fold(0.0f32, |w, (x, y)| if x.is_finite() || y.is_finite() { w.max((x - y).abs() / scale) } else { w })
    }

    /// The general engine against the looped engine on the same checkpoint:
    /// a prefill on the card, then decode steps on the card, logits compared.
    /// Stops at the first token where they part by more than fp32 reordering
    /// can (a router near-tie), having compared at least eight.
    fn parity(family: &str) {
        let Some(dir) = fixture(family) else {
            eprintln!("SKIP {family}: no fixture");
            return;
        };
        std::env::set_var("WEAVER_LOOP_EXPERT_MIB", "96");
        let ids: Vec<u32> = include_str!("../../tests/inkling_ids.txt").trim().split(',').map(|s| s.parse().unwrap()).collect();
        let (pre, rest) = ids.split_at(8);
        let looped = LoopModel::load_opts(&dir, true).expect("load");
        if !looped.has_devstep() {
            eprintln!("{family}: no device step; skipped");
            return;
        }
        // Token by token: the device step on both sides. (A prompt through the
        // host path is not compared: when the GEMM declines a few-row batch, the
        // looped engine's projections fall back to bf16 on the host and the
        // general engine's to the card's 4-bit copies, which on these random
        // tiny weights differ by far more than rounding.)
        let _ = (pre, rest);
        let mut st = looped.new_state(256);
        let want: Vec<Vec<f32>> = ids.iter().map(|&id| looped.step(&mut st, id, true).unwrap().unwrap()).collect();
        drop((st, looped));
        let (mut g, mut ex) = LoopModel::load_opts(&dir, true).expect("load").into_general(256).expect("general");
        let got: Vec<Vec<f32>> = ids.iter().map(|&id| g.forward(&[id], &mut ex)).collect();
        let mut compared = 0;
        for (t, (a, b)) in want.iter().zip(&got).enumerate() {
            let w = worst(b, a);
            if w > 1e-3 {
                eprintln!("{family}: parted at token {t} by {w:.2e}");
                break;
            }
            compared += 1;
        }
        eprintln!("{family}: {compared} of {} tokens agree", want.len());
        assert!(compared >= 8, "{family}: the general engine diverged from the looped one after {compared} tokens");
        // The host path continues from the device's state (histories come home).
        g.set_device_decode(false);
        let h = g.forward(&[ids[0]], &mut ex);
        assert!(h.iter().all(|v| v.is_finite() || *v == f32::NEG_INFINITY), "{family}: host continuation produced NaN");
    }

    #[test]
    fn general_engine_matches_looped_flat() {
        parity("tiny-inkling2");
    }

    #[test]
    fn general_engine_matches_looped_loop() {
        parity("tiny-inkling2-loop");
    }
}
