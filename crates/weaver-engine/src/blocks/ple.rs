//! Hashed n-gram embeddings injected into the residual streams (Qwen4's PLE).
//!
//! For each token, the last `ngram` ids are hashed per head (XOR of id x
//! multiplier, modulo a prime per head) into a table of `ple_dim`-wide rows
//! that stays on disk; 16 rows make one `hidden`-wide embedding. It is projected
//! to a key per stream and one value, gated against the normed streams
//! (`sigmoid(signed sqrt(k·q / sqrt(h)))`), added to every stream, and a
//! dilated causal convolution over the normed gated values (dilation `ngram`)
//! adds a second term.

use weaver_model::gguf::Gguf;

use crate::math::{self, W};

/// Everything the n-gram hash and the PLE arithmetic need, independent of the
/// engine that loaded the weights.
#[derive(Clone, Debug, PartialEq)]
pub struct NgramSpec {
    pub hidden: usize,
    pub hc: usize,
    pub eps: f32,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ple_dim: usize,
    /// Convolution taps.
    pub ple_conv: usize,
    /// Windows reset on this id.
    pub ple_eos: u32,
    pub ngram_mult: Vec<i64>,
    pub ngram_offsets: Vec<i64>,
    pub ngram_vocab: Vec<i64>,
}

pub struct Ple {
    pub spec: NgramSpec,
    pub key: W,
    pub value: W,
    pub conv: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
}

pub struct PleState {
    conv_hist: Vec<f32>,
}

impl PleState {
    pub fn new() -> PleState {
        PleState { conv_hist: Vec::new() }
    }
}

impl Ple {
    /// The token's n-gram embedding: `hidden` values from the table's rows.
    pub fn embed(&self, g: &Gguf, prev: [u32; 2], token: u32) -> Result<Vec<f32>, String> {
        let cfg = &self.spec;
        let h = cfg.hidden;
        let hashes = ngram_hashes(cfg, prev, token);
        let mut emb = Vec::with_capacity(h);
        for id in hashes {
            let row = g
                .read_f32_range(
                    "per_layer_token_embd.weight",
                    (id as u64) * cfg.ple_dim as u64,
                    cfg.ple_dim as u64,
                )
                .map_err(|e| format!("per_layer_token_embd.weight: {e}"))?;
            emb.extend_from_slice(&row);
        }
        if emb.len() != h {
            return Err(format!("PLE lookup produced {} values, want {h}", emb.len()));
        }
        Ok(emb)
    }

    /// The two projections of the embedding: a key per stream (`hc * hidden`)
    /// and one value (`hidden`).
    pub fn project(&self, emb: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (h, width) = (self.spec.hidden, self.spec.hc * self.spec.hidden);
        let mut key = vec![0.0f32; width];
        math::matvec_w(&self.key, width, h, emb, None, &mut key);
        let mut value = vec![0.0f32; h];
        math::matvec_w(&self.value, h, h, emb, None, &mut value);
        (key, value)
    }

    /// What the block adds to the streams, from the projections and the
    /// streams themselves; advances the convolution's history.
    pub fn mix(&self, key: &[f32], value: &[f32], residual: &[f32], state: &mut PleState) -> Vec<f32> {
        let cfg = &self.spec;
        let h = cfg.hidden;
        let hc = cfg.hc;
        let width = hc * h;
        let mut key = key.to_vec();
        for s in 0..hc {
            math::rmsnorm(&mut key[s * h..(s + 1) * h], &self.norm_key[s * h..(s + 1) * h], cfg.eps);
        }
        let mut query = residual.to_vec();
        for s in 0..hc {
            math::rmsnorm(&mut query[s * h..(s + 1) * h], &self.norm_query[s * h..(s + 1) * h], cfg.eps);
        }

        let inv = 1.0 / (h as f32).sqrt();
        let mut gate = vec![0.0f32; hc];
        for s in 0..hc {
            let mut d = 0.0f32;
            for i in 0..h {
                d += key[s * h + i] * query[s * h + i];
            }
            let x = d * inv;
            gate[s] = math::sigmoid(x.abs().max(1e-6).sqrt() * x.signum());
        }

        let mut gated = vec![0.0f32; width];
        for s in 0..hc {
            for i in 0..h {
                gated[s * h + i] = gate[s] * value[i];
            }
        }
        let mut conv_in = gated.clone();
        for s in 0..hc {
            math::rmsnorm(
                &mut conv_in[s * h..(s + 1) * h],
                &self.norm_conv[s * h..(s + 1) * h],
                cfg.eps,
            );
        }

        let taps = cfg.ple_conv;
        let dilation = cfg.ngram;
        let hist = taps.saturating_sub(1) * dilation;
        if state.conv_hist.len() != hist * width {
            state.conv_hist = vec![0.0f32; hist * width];
        }
        let mut conv = vec![0.0f32; width];
        for channel in 0..width {
            let mut sum = 0.0f32;
            for tap in 0..taps {
                let pos = tap * dilation;
                let frame = if pos < hist {
                    state.conv_hist[pos * width + channel]
                } else if pos == hist {
                    conv_in[channel]
                } else {
                    0.0
                };
                sum += self.conv[channel * taps + tap] * frame;
            }
            conv[channel] = math::silu(sum);
        }
        // The cache keeps the normalized pre-conv inputs.
        if hist > 0 {
            state.conv_hist.drain(..width);
            state.conv_hist.extend_from_slice(&conv_in);
        }
        for i in 0..width {
            gated[i] += conv[i];
        }
        gated
    }

    /// The whole block on the host.
    pub fn forward(
        &self,
        g: &Gguf,
        residual: &[f32],
        prev: [u32; 2],
        token: u32,
        state: &mut PleState,
    ) -> Result<Vec<f32>, String> {
        let emb = self.embed(g, prev, token)?;
        let (key, value) = self.project(&emb);
        Ok(self.mix(&key, &value, residual, state))
    }
}

/// The 16 hashed n-gram rows (`(ngram-1) * heads_per_ngram`) for one token.
pub fn ngram_hashes(cfg: &NgramSpec, prev: [u32; 2], token: u32) -> Vec<i64> {
    let n = cfg.ngram;
    // joined = the last n-1 ids, then the current one.
    let all = [prev[0] as i64, prev[1] as i64, token as i64];
    let joined = &all[3 - n..];
    let mut shifts = [0i64; 3];
    for k in 0..n {
        let start = n - 1 - k;
        let mut v = joined[start];
        for previous in 1..=k {
            let boundary = joined[n - 1 - previous];
            if boundary == cfg.ple_eos as i64 {
                v = cfg.ple_eos as i64;
            }
        }
        shifts[k] = v;
    }
    let mut out = Vec::with_capacity((n - 1) * cfg.heads_per_ngram);
    let mut head = 0;
    for ngram in 2..=n {
        let mut mix = shifts[0].wrapping_mul(cfg.ngram_mult[0]);
        for k in 1..ngram {
            mix ^= shifts[k].wrapping_mul(cfg.ngram_mult[k]);
        }
        for _ in 0..cfg.heads_per_ngram {
            let modulo = cfg.ngram_vocab[head];
            if modulo <= 0 {
                out.push(cfg.ngram_offsets[head]);
            } else {
                let h = mix.rem_euclid(modulo);
                out.push(h + cfg.ngram_offsets[head]);
            }
            head += 1;
        }
    }
    out
}

