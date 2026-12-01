//! The multi-token-prediction head (Qwen3-Next / Qwen3.5 `mtp.*`), as a draft.
//!
//! A Qwen3.5 checkpoint ships one extra decoder layer trained to predict the
//! token *after* the next one. Its input at position `t` is the target's hidden
//! state at `t` and the embedding of the token at `t + 1`:
//!
//! ```text
//! z_t   = fc( [ rmsnorm_e(embed(x_{t+1})) ; rmsnorm_h(h_t) ] )      2H -> H
//! z'_t  = decoder_layer(z_t)            full attention + MoE, its own KV cache
//! p_t   = head( rmsnorm(z'_t) )         the target's own lm_head
//! ```
//!
//! `h_t` is the target's last hidden state *after* its final norm (that is what
//! the reference implementations hand over), and a chained second draft feeds
//! the head's own normed output back in as `h`. Everything is config-driven: the
//! layer is loaded by the ordinary layer loader under the `mtp.` prefix, as a
//! full-attention layer of the target's own geometry: an MoE layer when the
//! target has experts, a dense layer when it has none (Qwen3.5-4B/9B).
//!
//! The head's routed experts are 4-bit blobs in host RAM (~0.4 GB for 256
//! experts), quantized at load; its dense part is f32 on the host.

use std::io;
use std::path::Path;

use weaver_pager::q4::{self, Layout};

use crate::cfg::ArchConfig;
use crate::expert::{ExpertSource, ExpertWeights, Q4Expert};
use crate::math::{self, W};
use crate::model::{ForwardOpts, Model};
use crate::weights::{self, Shards};

/// ns in the head's step: `[projection, device stack]` (diagnostic).
pub static STEP_NS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The MTP head's routed experts, one layer, 4-bit, in host RAM.
pub struct MtpExperts {
    layout: Layout,
    n_experts: usize,
    blobs: Vec<u8>,
    scratch: Vec<f32>,
    /// Device copy of every blob (`n_experts * blob_bytes`), 0 when on the host.
    dev: u64,
}

impl Drop for MtpExperts {
    fn drop(&mut self) {
        if self.dev != 0 {
            crate::gpu::free_ptr(self.dev);
        }
    }
}

impl MtpExperts {
    /// Every expert to the card in one allocation (~0.4 GB on the 35B), so the
    /// head's MoE runs on the same grouped kernels as the target's.
    fn upload(&mut self) -> bool {
        if self.dev != 0 {
            return true;
        }
        let Some(p) = crate::gpu::alloc(self.blobs.len()) else { return false };
        if !crate::gpu::copy_in(p, &self.blobs) {
            crate::gpu::free_ptr(p);
            return false;
        }
        self.dev = p;
        true
    }

    fn blob(&self, e: usize) -> &[u8] {
        let b = self.layout.blob_bytes();
        &self.blobs[e * b..(e + 1) * b]
    }
}

impl ExpertSource for MtpExperts {
    fn hidden(&self) -> usize {
        self.layout.hidden
    }
    fn inter(&self) -> usize {
        self.layout.inter
    }
    fn weights(&mut self, _layer: usize, expert: usize) -> &[f32] {
        // f32 view, for paths that want one: dequantize gate ++ up ++ down.
        let (h, i, g) = (self.layout.hidden, self.layout.inter, self.layout.group);
        let b = self.layout.blob_bytes();
        let blob = &self.blobs[expert * b..(expert + 1) * b];
        let v = q4::view(blob, &self.layout);
        self.scratch.resize(3 * h * i, 0.0);
        let (gp, rest) = self.scratch.split_at_mut(h * i);
        let (up, dn) = rest.split_at_mut(h * i);
        for r in 0..i {
            let (qn, sn) = (h / 2, self.layout.n_groups(h));
            q4::dequant_row(&v.gate_q[r * qn..(r + 1) * qn], &v.gate_s[r * sn..(r + 1) * sn], h, g, &mut gp[r * h..(r + 1) * h]);
            q4::dequant_row(&v.up_q[r * qn..(r + 1) * qn], &v.up_s[r * sn..(r + 1) * sn], h, g, &mut up[r * h..(r + 1) * h]);
        }
        for r in 0..h {
            let (qn, sn) = (i / 2, self.layout.n_groups(i));
            q4::dequant_row(&v.down_q[r * qn..(r + 1) * qn], &v.down_s[r * sn..(r + 1) * sn], i, g, &mut dn[r * i..(r + 1) * i]);
        }
        let _ = self.n_experts;
        &self.scratch
    }
    fn expert(&mut self, _layer: usize, expert: usize) -> ExpertWeights<'_> {
        let layout = self.layout;
        if self.dev != 0 {
            let at = self.dev + (expert * layout.blob_bytes()) as u64;
            return ExpertWeights::Q4(Q4Expert::from_dev(at, &layout));
        }
        ExpertWeights::Q4(Q4Expert::from_host(self.blob(expert), &layout))
    }
    fn is_resident(&self, _layer: usize, _expert: usize) -> Option<bool> {
        (self.dev != 0).then_some(true)
    }
}

/// The MTP head: its projection, its one-layer stack, and its experts.
pub struct Mtp {
    pub stack: Model,
    pub experts: MtpExperts,
    pre_e: Vec<f32>,
    pre_h: Vec<f32>,
    fc: W,
    norm: Vec<f32>,
    hidden: usize,
    eps: f32,
}

fn fold(cfg: &ArchConfig, mut w: Vec<f32>) -> Vec<f32> {
    if cfg.zero_centered_norm {
        for v in w.iter_mut() {
            *v += 1.0;
        }
    }
    w
}

impl Mtp {
    /// Load `dir/*.safetensors` (the `mtp.*` tensors) against the target's
    /// config. `group` is the 4-bit group of the target's expert container, so
    /// the head's experts run on the same kernels.
    pub fn load(dir: impl AsRef<Path>, target: &ArchConfig, group: usize, width: crate::attn::KvWidth) -> io::Result<Mtp> {
        let sh = Shards::open_dir_with_prefix(dir, "mtp.")?;
        if !sh.has("mtp.fc.weight") {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no mtp.fc.weight: not an MTP checkpoint"));
        }
        // One full-attention layer of the target's geometry: MoE when the target
        // has experts, dense when it has none (`is_moe_layer` follows the config).
        let mut cfg = target.clone();
        cfg.n_layers = 1;
        cfg.linear_layers = vec![false];
        cfg.first_dense = 0;
        cfg.moe_freq = 1;
        let layer = weights::load_layer(&sh, &cfg, 0)?;
        let (h, i) = (cfg.hidden, cfg.moe_intermediate);
        let dense = cfg.n_experts == 0;

        let fc = W::load(sh.get("mtp.fc.weight")?);
        if fc.len() != h * 2 * h {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "mtp.fc shape"));
        }
        let pre_e = fold(&cfg, sh.get("mtp.pre_fc_norm_embedding.weight")?);
        let pre_h = fold(&cfg, sh.get("mtp.pre_fc_norm_hidden.weight")?);
        let norm = fold(&cfg, sh.get("mtp.norm.weight")?);

        // Experts: bf16 in the file, 4-bit blobs here.
        // A dense head has no experts: the layout is a placeholder.
        let layout = if dense { Layout::new(h, 2, group.max(32).next_power_of_two()) } else { Layout::new(h, i, group) };
        let b = layout.blob_bytes();
        let mut blobs = vec![0u8; cfg.n_experts * b];
        for e in 0..cfg.n_experts {
            let dst = &mut blobs[e * b..(e + 1) * b];
            layout.write_header(dst);
            let p = format!("mtp.layers.0.mlp.experts.{e}");
            let gate = sh.get(&format!("{p}.gate_proj.weight"))?;
            let up = sh.get(&format!("{p}.up_proj.weight"))?;
            let down = sh.get(&format!("{p}.down_proj.weight"))?;
            quantize_into(dst, &layout, &gate, &up, &down);
        }
        let stack = Model::from_layers(cfg.clone(), vec![layer], norm.clone(), width);
        Ok(Mtp {
            stack,
            experts: MtpExperts { layout, n_experts: cfg.n_experts, blobs, scratch: Vec::new(), dev: 0 },
            pre_e,
            pre_h,
            fc,
            norm,
            hidden: h,
            eps: cfg.rms_eps,
        })
    }

    /// Mirror the head's dense projections (attention, shared expert, `fc`) to
    /// the card at bf16, ~80 MB for the 35B's head, and its routed experts at
    /// 4 bits (~0.4 GB; `WEAVER_MTP_EXPERTS_GPU=0` keeps them on the host).
    /// Call before the target's expert cache is sized.
    pub fn upload_to_gpu(&mut self) -> usize {
        let mut n = self.stack.upload_to_gpu();
        match &self.fc {
            W::F32(v) => {
                if crate::gpu::upload_bf16(v) {
                    n += 1;
                }
            }
            W::Bf16(v) => {
                if crate::gpu::upload_bf16_raw(v) {
                    n += 1;
                }
            }
            _ => {}
        }
        if self.experts.n_experts > 0
            && std::env::var("WEAVER_MTP_EXPERTS_GPU").map(|v| v != "0").unwrap_or(true)
            && self.experts.upload()
        {
            n += self.experts.n_experts;
        }
        n
    }

    /// Whether the head's layer is dense (the target has no experts).
    pub fn is_dense(&self) -> bool {
        self.experts.n_experts == 0
    }

    /// Move a dense head's projections to 4 bits on the card (`WEAVER_MTP_Q4=0`
    /// keeps bf16). The draft only has to be right often, not exact, and its
    /// layer is read once per drafted token: at 4 bits that is ~0.12 GB against
    /// ~0.44 GB for the 9B's head. Call after [`Self::upload_to_gpu`]. Returns
    /// the number of tensors registered.
    pub fn shed_to_q4(&mut self) -> usize {
        if std::env::var("WEAVER_MTP_Q4").map(|v| v == "0").unwrap_or(false) {
            return 0;
        }
        let (n, _) = self.stack.shed_dense_to_q4();
        n
    }

    /// Build the head's device engine and verifier buffers now, with the
    /// target's `head`, before the target's expert cache is sized.
    pub fn prepare_device(&mut self, head: &W) -> bool {
        self.stack.prepare_device_verify(Some(head))
    }

    /// Positions the head's own cache holds.
    pub fn len(&self) -> usize {
        self.stack.cache_len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn reset(&mut self) {
        self.stack.reset();
    }

    /// Cut the head's cache back to `len` positions (always succeeds: GQA only).
    pub fn truncate(&mut self, len: usize) {
        let ok = self.stack.truncate_cache(1, len);
        debug_assert!(ok);
    }

    /// Run the head over `n` positions. `h` is `[n x hidden]` of the target's
    /// **normed** hidden states, `next` the token at each following position.
    /// Returns `[n x hidden]` of the head's normed outputs (the input of the
    /// shared lm_head, and the `h` of a chained draft), and, with
    /// `want_logits`, each row's logits through `head` (the target's).
    ///
    /// On the device when the head's stack can run there (its experts on the
    /// card or not), on the host otherwise.
    pub fn step(&mut self, embed: &W, head: &W, next: &[u32], h: &[f32], want_logits: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
        let n = next.len();
        let hd = self.hidden;
        {
            let fc = &self.fc;
            if n <= crate::devdec::VERIFY_MAX && std::env::var_os("WEAVER_MTP_HOSTFC").is_none() {
                let mut cat = vec![0.0f32; n * 2 * hd];
                for r in 0..n {
                    let row = &mut cat[r * 2 * hd..(r + 1) * 2 * hd];
                    let (e, hh) = row.split_at_mut(hd);
                    embed.row_into(next[r] as usize, hd, e);
                    math::rmsnorm(e, &self.pre_e, self.eps);
                    hh.copy_from_slice(&h[r * hd..(r + 1) * hd]);
                    math::rmsnorm(hh, &self.pre_h, self.eps);
                }
                let t0 = std::time::Instant::now();
                if let Some((logits, mut y)) = self.stack.forward_cat_dev(&cat, fc, head, want_logits, &mut self.experts) {
                    STEP_NS[1].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    for r in 0..n {
                        math::rmsnorm(&mut y[r * hd..(r + 1) * hd], &self.norm, self.eps);
                    }
                    return (y, logits);
                }
            }
        }
        let t0 = std::time::Instant::now();
        let z = self.project(embed, next, h);
        STEP_NS[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        if let Some((logits, mut y)) = self.stack.forward_vecs_dev(&z, head, want_logits, &mut self.experts) {
            STEP_NS[1].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            for r in 0..n {
                math::rmsnorm(&mut y[r * hd..(r + 1) * hd], &self.norm, self.eps);
            }
            return (y, logits);
        }
        let y = self.step_host(z, n);
        let logits = if want_logits {
            let vocab = head.len() / hd;
            (0..n)
                .map(|r| {
                    let mut l = vec![0.0f32; vocab];
                    math::matvec_w(head, vocab, hd, &y[r * hd..(r + 1) * hd], None, &mut l);
                    l
                })
                .collect()
        } else {
            Vec::new()
        };
        (y, logits)
    }

    /// `fc([rmsnorm_e(embed(next)); rmsnorm_h(h)])` per row.
    fn project(&self, embed: &W, next: &[u32], h: &[f32]) -> Vec<f32> {
        let n = next.len();
        let hd = self.hidden;
        assert_eq!(h.len(), n * hd);
        let mut z = vec![0.0f32; n * hd];
        if n > 1 {
            // A prefill chunk: one matmul instead of a matvec per row.
            let mut cat = vec![0.0f32; n * 2 * hd];
            for r in 0..n {
                let row = &mut cat[r * 2 * hd..(r + 1) * 2 * hd];
                let (e, hh) = row.split_at_mut(hd);
                embed.row_into(next[r] as usize, hd, e);
                math::rmsnorm(e, &self.pre_e, self.eps);
                hh.copy_from_slice(&h[r * hd..(r + 1) * hd]);
                math::rmsnorm(hh, &self.pre_h, self.eps);
            }
            math::matmul_w(&self.fc, hd, 2 * hd, &cat, n, None, &mut z);
            return z;
        }
        let mut cat = vec![0.0f32; 2 * hd];
        for r in 0..n {
            let (e, hh) = cat.split_at_mut(hd);
            embed.row_into(next[r] as usize, hd, e);
            math::rmsnorm(e, &self.pre_e, self.eps);
            hh.copy_from_slice(&h[r * hd..(r + 1) * hd]);
            math::rmsnorm(hh, &self.pre_h, self.eps);
            math::matvec_w(&self.fc, hd, 2 * hd, &cat, None, &mut z[r * hd..(r + 1) * hd]);
        }
        z
    }

    fn step_host(&mut self, z: Vec<f32>, n: usize) -> Vec<f32> {
        let hd = self.hidden;
        let opts = ForwardOpts { want_hidden: true, no_head: true, ..Default::default() };
        let out = self.stack.forward_rows(z, n, &mut self.experts, opts);
        let mut y = out.hidden;
        for r in 0..n {
            math::rmsnorm(&mut y[r * hd..(r + 1) * hd], &self.norm, self.eps);
        }
        y
    }
}

/// Write one expert's gate/up/down into a blob at `layout`.
fn quantize_into(dst: &mut [u8], l: &Layout, gate: &[f32], up: &[f32], down: &[f32]) {
    let (h, i, g) = (l.hidden, l.inter, l.group);
    let mut put = |q_off: usize, s_off: usize, w: &[f32], rows: usize, cols: usize| {
        let (qn, sn) = (cols / 2, l.n_groups(cols));
        let mut s = vec![0.0f32; sn];
        for r in 0..rows {
            let qd = &mut dst[q_off + r * qn..q_off + (r + 1) * qn];
            q4::quantize_row(&w[r * cols..(r + 1) * cols], g, qd, &mut s);
            let sb = &mut dst[s_off + r * sn * 4..s_off + (r + 1) * sn * 4];
            for (j, v) in s.iter().enumerate() {
                sb[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    };
    put(l.gate_q(), l.gate_s(), gate, i, h);
    put(l.up_q(), l.up_s(), up, i, h);
    put(l.down_q(), l.down_s(), down, h, i);
}
