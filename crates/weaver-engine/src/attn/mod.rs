//! Attention: GQA (most families), MLA (DeepSeek) and GatedDeltaNet.
//!
//! The KV cache is flat per layer, at a width the cache chooses: `f32`, `f16`
//! or `bf16`. Layouts differ by kind — GQA stores `[pos][kv_head][head_dim]`,
//! MLA stores expanded `[pos][head][qk_nope]`, `[pos][head][v_head]` plus the
//! shared `[pos][qk_rope]` key — and each implementation indexes its own. That
//! is deliberate: one cache type, two indexings, no trait dispatch in the inner
//! loop.
//!
//! # The submodules
//!
//! * `cache` — the per-layer cache, the width it is stored at, and the
//!   conversation epoch that keeps the device mirror from serving one
//!   conversation's keys to another.
//! * `gqa` — grouped-query attention: the common case, and the one with the
//!   host scan that the device kernel is checked against.
//! * `mla` — multi-head latent attention: the DeepSeek layout, where the KV
//!   cache holds a low-rank latent and the rope key beside it.
//! * `ring` — the segmented, optionally 4- or 8-bit KV ring and its device
//!   rows, for layers whose state lives on the card (Inkling today).
//! * `gdn` — GatedDeltaNet: linear attention with a recurrent state instead of
//!   a KV cache.
//!
//! [`Attn`] is the façade the decoder stack talks to; it picks the mixer and
//! forwards to it.

mod cache;
#[cfg(test)]
mod fixtures;
mod gdn;
mod gqa;
mod mla;
pub(crate) mod ring;
#[cfg(test)]
mod scanprobe;

pub use cache::{hadamard32, quantize_i8_block, rotate_k_i8, rotate_q_i8, KvBuf, KvCache, KvReader, KvRows, KvWidth, LayerCache, ATTN_GPU_MIN, I8_BLOCK};
pub use gdn::Gdn;
pub use gdn::{checkpoints as gdn_checkpoints, restore as gdn_restore};
pub use gqa::Gqa;
pub use mla::Mla;
pub(crate) use cache::next_epoch;

use crate::cfg::ArchConfig;
use crate::math::W;

/// The three attention mixers, one per family of checkpoints.
pub enum Attn {
    Gqa(Gqa),
    Mla(Mla),
    Gdn(Gdn),
    /// Relative-bias attention with sinks (Inkling): it reads three inputs
    /// (Q, K, V mixtures) and keeps a ring, so a depth-mixture model calls it
    /// directly (`depth.rs`), never through [`Attn::forward`].
    Rel(Box<crate::blocks::relattn::RelAttn>),
}

impl Attn {
    pub fn forward(&self, cfg: &ArchConfig, cache: &mut LayerCache, x: &[f32], n: usize) -> Vec<f32> {
        match self {
            Attn::Gqa(g) => g.forward(cfg, cache, x, n),
            Attn::Mla(m) => m.forward(cfg, cache, x, n),
            Attn::Gdn(d) => d.forward(cfg, cache, x, n),
            Attn::Rel(_) => panic!("relative attention runs inside its depth-mixture model"),
        }
    }

    /// The device-resident form of [`Attn::forward`] for a prefill chunk whose
    /// residual stream is on the card: normed rows at `x_dev`, output added into
    /// `r_dev`. `false`, nothing touched, when this mixer has no such path or the
    /// card declines; the caller runs [`Attn::forward`] on the host.
    pub fn forward_rs(&self, cfg: &ArchConfig, cache: &mut LayerCache, n: usize, x_dev: u64, r_dev: u64) -> bool {
        match self {
            Attn::Gqa(g) => g.forward_rs(cfg, cache, n, x_dev, r_dev),
            Attn::Gdn(d) => d.forward_rs(cfg, cache, n, x_dev, r_dev),
            Attn::Mla(_) | Attn::Rel(_) => false,
        }
    }

    pub fn n_params(&self) -> u64 {
        let sum = |v: &W| v.len() as u64;
        let vsum = |v: &Vec<f32>| v.len() as u64;
        let opt = |v: &Option<Vec<f32>>| v.as_ref().map_or(0, |v| v.len() as u64);
        match self {
            Attn::Gqa(g) => {
                sum(&g.q) + opt(&g.q_b) + sum(&g.k) + opt(&g.k_b) + sum(&g.v) + opt(&g.v_b)
                    + sum(&g.o) + opt(&g.q_norm) + opt(&g.k_norm)
            }
            Attn::Mla(m) => {
                sum(&m.q_a) + vsum(&m.q_a_norm) + sum(&m.q_b)
                    + sum(&m.kv_a) + vsum(&m.kv_a_norm) + sum(&m.kv_b) + sum(&m.o)
            }
            Attn::Gdn(d) => {
                sum(&d.in_qkv) + sum(&d.in_z) + sum(&d.in_b) + sum(&d.in_a)
                    + vsum(&d.conv) + vsum(&d.dt_bias) + vsum(&d.a_log) + vsum(&d.norm)
                    + sum(&d.out_proj)
            }
            Attn::Rel(r) => r.n_params(),
        }
    }
}
