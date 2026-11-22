//! Sampling and the generation loop.

use std::time::Instant;

use crate::attn::KvCache;
use crate::expert::{ExpertSource, PagingStats};
use crate::math;
use crate::model::Model;

#[derive(Clone, Copy, Debug)]
pub struct GenConfig {
    pub max_new: usize,
    /// `<= 0` means greedy.
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            max_new: 16,
            temperature: 0.0,
            top_p: 0.9,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub paging: PagingStats,
    /// Wall time divided by generated tokens, *including* prefill.
    pub ms_per_token: f64,
    pub prompt_len: usize,
    /// Exactly what the cache holds: the prompt plus every generated token the
    /// model actually read. The last sampled token is not in it, because the
    /// loop breaks before forwarding it — storing it as context would make the
    /// next resume start one position ahead of the cache.
    pub context: Vec<u32>,
    /// The conversation's KV, so a tier can park it without reaching into `Model`.
    pub cache: KvCache,
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        // xorshift needs a non-zero state. Forcing odd (`seed | 1`) would make
        // seeds 42 and 43 identical, which is reproducible in the wrong way.
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// The distribution the sampler draws from: temperature, then top-p, then
/// normalized.
///
/// [`sample`] picks a token out of this distribution; the speculative verifier
/// needs the distribution itself, because the rejection rule compares two of
/// them pointwise. The two are the same distribution — `sample`'s ordering
/// decides which token a given draw maps to, not how likely each token is.
pub fn distribution(logits: &[f32], cfg: &GenConfig) -> Vec<f32> {
    if cfg.temperature <= 0.0 {
        // Greedy is a point mass on the maximum. Writing it out as a vector
        // keeps the verifier's arithmetic the same in both modes.
        let mut p = vec![0.0f32; logits.len()];
        p[argmax(logits) as usize] = 1.0;
        return p;
    }
    let mut p: Vec<f32> = logits.iter().map(|&l| l / cfg.temperature).collect();
    math::softmax_inplace(&mut p);

    // Top-p: keep the smallest set whose mass reaches `top_p`.
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_unstable_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (rank, &i) in idx.iter().enumerate() {
        cum += p[i];
        keep = rank + 1;
        if cum >= cfg.top_p {
            break;
        }
    }
    let total: f32 = idx[..keep].iter().map(|&i| p[i]).sum();
    let mut out = vec![0.0f32; p.len()];
    if total > 0.0 {
        for &i in &idx[..keep] {
            out[i] = p[i] / total;
        }
    }
    out
}

pub fn sample(logits: &[f32], cfg: &GenConfig, rng: &mut Rng) -> u32 {
    if cfg.temperature <= 0.0 {
        return argmax(logits);
    }
    let mut p: Vec<f32> = logits.iter().map(|&l| l / cfg.temperature).collect();
    math::softmax_inplace(&mut p);

    // Top-p: keep the smallest set whose mass reaches `top_p`.
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_unstable_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (rank, &i) in idx.iter().enumerate() {
        cum += p[i];
        keep = rank + 1;
        if cum >= cfg.top_p {
            break;
        }
    }
    let allowed: Vec<usize> = idx[..keep].to_vec();
    let total: f32 = allowed.iter().map(|&i| p[i]).sum();
    let mut r = rng.unit() * total;
    for &i in &allowed {
        r -= p[i];
        if r <= 0.0 {
            return i as u32;
        }
    }
    *allowed.last().unwrap() as u32
}

pub fn generate(
    model: &mut Model,
    experts: &mut dyn ExpertSource,
    prompt: &[u32],
    cfg: &GenConfig,
) -> Generation {
    generate_with(model, experts, prompt, cfg, None)
}

/// Install a stored conversation and say how many prompt tokens it covers.
///
/// The record must be a **strict prefix** of the prompt. That is a correctness
/// rule, not a preference: the GatedDeltaNet layers carry a rolling recurrent
/// state with no history, so the only position a stored KV can be resumed from is
/// exactly the one it was written at. A prompt that *equals* the record has no
/// new tokens to forward and no stored logits, so it takes the full prefill
/// instead of quietly starting from the cache with a duplicated last position.
///
/// Anything that does not match resets the cache, so a stale record can never be
/// spliced under a different prompt — that would not error, it would just answer
/// confidently from the wrong context.
pub fn resume_prefix(
    model: &mut Model,
    prompt: &[u32],
    resume: Option<(KvCache, Vec<u32>)>,
) -> usize {
    match resume {
        Some((cache, ctx))
            if !ctx.is_empty() && ctx.len() < prompt.len() && prompt[..ctx.len()] == ctx[..] =>
        {
            model.set_cache(cache);
            ctx.len()
        }
        _ => {
            model.reset();
            0
        }
    }
}

pub fn generate_with(
    model: &mut Model,
    experts: &mut dyn ExpertSource,
    prompt: &[u32],
    cfg: &GenConfig,
    resume: Option<(KvCache, Vec<u32>)>,
) -> Generation {
    assert!(!prompt.is_empty(), "empty prompt");
    let t0 = Instant::now();
    let start = resume_prefix(model, prompt, resume);
    let mut logits = model.forward(&prompt[start..], experts);
    let mut rng = Rng::new(cfg.seed);
    let mut tokens = Vec::with_capacity(cfg.max_new);
    for step in 0..cfg.max_new {
        let tok = sample(&logits, cfg, &mut rng);
        tokens.push(tok);
        if step + 1 == cfg.max_new {
            break;
        }
        logits = model.forward(&[tok], experts);
    }
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    let mut context = prompt.to_vec();
    context.extend_from_slice(&tokens[..tokens.len().saturating_sub(1)]);
    // The cache must cover exactly `context`; if this drifts, the next resume
    // would prefill from the wrong position and still look plausible.
    debug_assert_eq!(model.cache_len(), context.len(), "kv cache and stored context disagree");
    Generation {
        paging: experts.stats(),
        ms_per_token: elapsed / cfg.max_new.max(1) as f64,
        prompt_len: prompt.len(),
        tokens,
        context,
        // Replace rather than take: a `Model` with no cache layers cannot run a
        // step at all, and the caller may well decode again after parking this.
        cache: model.take_cache(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_max_and_ties_take_the_first() {
        assert_eq!(argmax(&[0.0, 2.0, -1.0]), 1);
        assert_eq!(argmax(&[1.0, 1.0, 0.5]), 0, "ties must be deterministic");
        let cfg = GenConfig { temperature: 0.0, ..Default::default() };
        let mut rng = Rng::new(1);
        assert_eq!(sample(&[0.0, 5.0, 0.0], &cfg, &mut rng), 1);
    }

    #[test]
    fn top_p_never_emits_a_masked_token() {
        // Give token 3 overwhelming mass; with top_p 0.5 it is the only survivor.
        let logits = [0.0f32, 0.0, 0.0, 20.0];
        let cfg = GenConfig { temperature: 1.0, top_p: 0.5, ..Default::default() };
        let mut rng = Rng::new(7);
        for _ in 0..50 {
            assert_eq!(sample(&logits, &cfg, &mut rng), 3);
        }
    }

    #[test]
    fn sampling_is_reproducible_from_the_seed() {
        let logits = [0.5f32, 0.1, -0.2, 0.3];
        let cfg = GenConfig { temperature: 1.0, top_p: 1.0, seed: 42, ..Default::default() };
        let draw = |seed| {
            let mut r = Rng::new(seed);
            (0..16).map(|_| sample(&logits, &cfg, &mut r)).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        assert_ne!(draw(42), draw(43));
    }
}
