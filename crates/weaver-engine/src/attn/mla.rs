//! Multi-head latent attention: the DeepSeek layout.
//!
//! MLA does not keep a full key and value per head. It keeps one low-rank
//! latent per position, and the per-head keys and values are reconstructed from
//! it on the fly by a shared up-projection. The cache therefore holds
//! `[pos][head][qk_nope]` and `[pos][head][v_head]` expanded from the latent,
//! plus the rope key shared across heads.
//!
//! That expansion is why this mixer keeps its own indexing of the flat cache
//! even though it shares the cache type with GQA: one cache type, two
//! indexings, no trait dispatch in the inner loop.
//!
//! The cache is read through the same reader as GQA's, so a narrow cache
//! works here too: the key row, the rope key and the value row are widened one
//! at a time. MLA has no group to amortize the conversion over — every head
//! has its own row — so the widening is paid per row, and a narrow MLA cache
//! is a little more expensive to read than a narrow GQA cache.

use crate::cfg::ArchConfig;
use crate::math::{self, W};

use super::cache::{KvRows, LayerCache};

pub struct Mla {
    /// `[q_lora x hidden]`
    pub q_a: W,
    pub q_a_norm: Vec<f32>,
    /// `[n_heads*(qk_nope+qk_rope) x q_lora]`
    pub q_b: W,
    /// `[kv_lora+qk_rope x hidden]`
    pub kv_a: W,
    pub kv_a_norm: Vec<f32>,
    /// `[n_heads*(qk_nope+v_head) x kv_lora]`
    pub kv_b: W,
    pub o: W,
}

impl Mla {
    pub(super) fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        let hidden = cfg.hidden;
        let nh = cfg.n_heads;
        let ql = cfg.q_lora;
        let kvl = cfg.kv_lora;
        let nope = cfg.qk_nope;
        let rope = cfg.qk_rope;
        let vd = cfg.v_head;
        let qd = nh * (nope + rope);
        let kvd = nh * (nope + vd);
        let vdim = nh * vd;

        let base = cache.len;
        let mut ao = vec![0.0f32; n * vdim];
        let mut scores = vec![0.0f32; base + n];

        // Every projection reads only `x` (through a per-row norm), never the
        // cache, so they run for the whole batch up front: each weight is read
        // once per block of rows instead of once per row.
        let kva_w = kvl + rope;
        let mut qa_all = vec![0.0f32; n * ql];
        math::matmul_w(&self.q_a, ql, hidden, x, n, None, &mut qa_all);
        for qa in qa_all.chunks_exact_mut(ql) {
            math::rmsnorm(qa, &self.q_a_norm, cfg.rms_eps);
        }
        let mut q_all = vec![0.0f32; n * qd];
        math::matmul_w(&self.q_b, qd, ql, &qa_all, n, None, &mut q_all);
        let mut kva_all = vec![0.0f32; n * kva_w];
        math::matmul_w(&self.kv_a, kva_w, hidden, x, n, None, &mut kva_all);
        let mut ckv_all = vec![0.0f32; n * kvl];
        for r in 0..n {
            let ckv = &mut ckv_all[r * kvl..(r + 1) * kvl];
            ckv.copy_from_slice(&kva_all[r * kva_w..r * kva_w + kvl]);
            math::rmsnorm(ckv, &self.kv_a_norm, cfg.rms_eps);
        }
        let mut kvb_all = vec![0.0f32; n * kvd];
        math::matmul_w(&self.kv_b, kvd, kvl, &ckv_all, n, None, &mut kvb_all);

        for r in 0..n {
            let q = &mut q_all[r * qd..(r + 1) * qd];
            let mut kpe = kva_all[r * kva_w + kvl..(r + 1) * kva_w].to_vec();
            let kvb = &kvb_all[r * kvd..(r + 1) * kvd];

            let pos = base + r;
            for h in 0..nh {
                let qpe = &mut q[h * (nope + rope) + nope..(h + 1) * (nope + rope)];
                math::rope_inplace_yarn(
                    qpe, 1, rope, rope, pos, cfg.rope_theta, cfg.rope_scaling.as_ref(),
                );
            }
            math::rope_inplace_yarn(
                &mut kpe, 1, rope, rope, pos, cfg.rope_theta, cfg.rope_scaling.as_ref(),
            );

            for h in 0..nh {
                let b = h * (nope + vd);
                cache.k.extend_f32(&kvb[b..b + nope]);
                cache.v.extend_f32(&kvb[b + nope..b + nope + vd]);
            }
            cache.pe.extend_f32(&kpe);

            // The cache is read back through a reader, so a narrow cache is
            // widened a row at a time: the key row of a position, the rope key
            // it shares with every other head, and the value row.
            let kr = cache.k.reader();
            let pr = cache.pe.reader();
            let vr = cache.v.reader();
            let mut ks = vec![0.0f32; if kr.is_narrow() { nope } else { 0 }];
            let mut ps = vec![0.0f32; if pr.is_narrow() { rope } else { 0 }];
            let mut vs = vec![0.0f32; if vr.is_narrow() { vd } else { 0 }];

            let inv = cfg.rope_attn_factor() / ((nope + rope) as f32).sqrt();
            for h in 0..nh {
                let qn = &q[h * (nope + rope)..h * (nope + rope) + nope];
                let qp = &q[h * (nope + rope) + nope..(h + 1) * (nope + rope)];
                for t in 0..=pos {
                    let off = (t * nh + h) * nope;
                    let kn = kr.row(off, nope, &mut ks);
                    let pe = pr.row(t * rope, rope, &mut ps);
                    scores[t] = (math::dot(qn, kn) + math::dot(qp, pe)) * inv;
                }
                math::softmax_inplace(&mut scores[..=pos]);
                let acc = &mut ao[r * vdim + h * vd..r * vdim + (h + 1) * vd];
                for t in 0..=pos {
                    let off = (t * nh + h) * vd;
                    let vt = vr.row(off, vd, &mut vs);
                    let w = scores[t];
                    for i in 0..vd {
                        acc[i] += w * vt[i];
                    }
                }
            }
        }
        cache.len = base + n;

        let mut res = vec![0.0f32; n * hidden];
        math::matmul_w(&self.o, hidden, vdim, &ao, n, None, &mut res);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::fixtures::{basis, cfg, wb};
    use crate::attn::{Attn, KvWidth, LayerCache};
    use crate::cfg::AttnKind;

    #[test]
    fn mla_causal_mask_and_cache_growth() {
        let mut c = cfg();
        c.kind = AttnKind::Mla;
        c.n_heads = 2;
        c.q_lora = 6;
        c.kv_lora = 4;
        c.qk_nope = 3;
        c.qk_rope = 2;
        c.v_head = 3;
        let m = Attn::Mla(Mla {
            q_a: wb(6 * 8, 11),
            q_a_norm: vec![1.0; 6],
            q_b: wb(2 * 5 * 6, 12),
            kv_a: wb(6 * 8, 13),
            kv_a_norm: vec![1.0; 4],
            kv_b: wb(2 * 6 * 4, 14),
            o: wb(8 * 6, 15),
        });
        let x = basis(8 * 4, 16);
        let mut cache = LayerCache::default();
        let full = m.forward(&c, &mut cache, &x, 4);
        assert_eq!(cache.len, 4);
        assert_eq!(cache.k.len(), 4 * 2 * 3);
        assert_eq!(cache.v.len(), 4 * 2 * 3);
        assert_eq!(cache.pe.len(), 4 * 2);
        for v in &full {
            assert!(v.is_finite());
        }
        let mut cache2 = LayerCache::default();
        let prefix = m.forward(&c, &mut cache2, &x[..16], 2);
        for i in 0..16 {
            assert!((full[i] - prefix[i]).abs() < 1e-6, "dim {i}");
        }
    }

    /// MLA reads the cache the same way GQA does — a row at a time, widened on
    /// the way out — so a narrow cache has to give the same answer, to within
    /// the precision it kept.
    #[test]
    fn a_narrow_cache_agrees_with_a_wide_one() {
        let mut c = cfg();
        c.kind = AttnKind::Mla;
        c.n_heads = 2;
        c.q_lora = 6;
        c.kv_lora = 4;
        c.qk_nope = 3;
        c.qk_rope = 2;
        c.v_head = 3;
        let m = Attn::Mla(Mla {
            q_a: wb(6 * 8, 11),
            q_a_norm: vec![1.0; 6],
            q_b: wb(2 * 5 * 6, 12),
            kv_a: wb(6 * 8, 13),
            kv_a_norm: vec![1.0; 4],
            kv_b: wb(2 * 6 * 4, 14),
            o: wb(8 * 6, 15),
        });
        let x = basis(8 * 4, 16);
        let mut wide = LayerCache::new(KvWidth::F32);
        let want = m.forward(&c, &mut wide, &x, 4);
        let mut f16 = LayerCache::new(KvWidth::F16);
        let got = m.forward(&c, &mut f16, &x, 4);
        assert_eq!(f16.k.width(), KvWidth::F16);
        assert_eq!(f16.pe.width(), KvWidth::F16);
        assert_eq!(f16.v.width(), KvWidth::F16);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-2, "f16 vs f32: max |delta| {worst:.3e}");
    }
}
