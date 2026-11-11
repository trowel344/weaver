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

use crate::cfg::ArchConfig;
use crate::math::{self, W};

use super::cache::LayerCache;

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

        for r in 0..n {
            let xr = &x[r * hidden..(r + 1) * hidden];

            let mut qa = vec![0.0f32; ql];
            math::matvec_w(&self.q_a, ql, hidden, xr, None, &mut qa);
            math::rmsnorm(&mut qa, &self.q_a_norm, cfg.rms_eps);
            let mut q = vec![0.0f32; qd];
            math::matvec_w(&self.q_b, qd, ql, &qa, None, &mut q);

            let mut kva = vec![0.0f32; kvl + rope];
            math::matvec_w(&self.kv_a, kvl + rope, hidden, xr, None, &mut kva);
            let mut ckv = kva[..kvl].to_vec();
            math::rmsnorm(&mut ckv, &self.kv_a_norm, cfg.rms_eps);
            let mut kpe = kva[kvl..].to_vec();
            let mut kvb = vec![0.0f32; kvd];
            math::matvec_w(&self.kv_b, kvd, kvl, &ckv, None, &mut kvb);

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
                cache.k.extend_from_slice(&kvb[b..b + nope]);
                cache.v.extend_from_slice(&kvb[b + nope..b + nope + vd]);
            }
            cache.pe.extend_from_slice(&kpe);

            let inv = cfg.rope_attn_factor() / ((nope + rope) as f32).sqrt();
            for h in 0..nh {
                let qn = &q[h * (nope + rope)..h * (nope + rope) + nope];
                let qp = &q[h * (nope + rope) + nope..(h + 1) * (nope + rope)];
                for t in 0..=pos {
                    let off = (t * nh + h) * nope;
                    let kn = &cache.k[off..off + nope];
                    let pe = &cache.pe[t * rope..(t + 1) * rope];
                    scores[t] = (math::dot(qn, kn) + math::dot(qp, pe)) * inv;
                }
                math::softmax_inplace(&mut scores[..=pos]);
                let acc = &mut ao[r * vdim + h * vd..r * vdim + (h + 1) * vd];
                for t in 0..=pos {
                    let off = (t * nh + h) * vd;
                    let vt = &cache.v[off..off + vd];
                    let w = scores[t];
                    for i in 0..vd {
                        acc[i] += w * vt[i];
                    }
                }
            }
        }
        cache.len = base + n;

        let mut res = vec![0.0f32; n * hidden];
        for r in 0..n {
            math::matvec_w(&self.o, hidden, vdim, &ao[r * vdim..(r + 1) * vdim], None, &mut res[r * hidden..(r + 1) * hidden]);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::fixtures::{basis, cfg, wb};
    use crate::attn::{Attn, LayerCache};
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
}
