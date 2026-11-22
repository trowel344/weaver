//! Speculative decode as expert amortization (`DESIGN.md` §5, M7).
//!
//! Usually framed as a latency trick. Here it is a *memory* trick, and the
//! reason is in the shape of the workload: a decode step loads each expert it
//! touches **once for one token**. Verifying `k` drafted tokens in a single
//! forward pass loads each expert **once for `k` tokens**, because the MoE
//! block buckets its rows by expert and asks the pager for each expert once.
//! The bytes per token fall toward `1/k` while the arithmetic per token stays
//! where it was.
//!
//! # The algorithm
//!
//! One *block* is one verification pass:
//!
//! 1. the draft proposes `k` tokens;
//! 2. the target scores all `k` of them in **one** forward pass, which yields
//!    one distribution per position;
//! 3. the longest prefix the target agrees with is accepted;
//! 4. the target's own next token is taken as a bonus, so a block that
//!    accepted `n` drafts contributes `n + 1` tokens;
//! 5. the rejected drafts are cut out of the KV cache, because a context that
//!    kept them would condition the next token on words the answer never used.
//!
//! # Why the output does not change
//!
//! The acceptance rule is the rejection-sampling rule of Leviathan et al.
//! (2023): a drafted token `d` is accepted with probability
//! `min(1, q(d) / p(d))`, where `q` is the target's distribution and `p` the
//! draft's. When the draft is rejected, the target samples from the residual
//! `max(0, q - p)`, which is exactly the distribution that makes the whole
//! block equal to the target sampling one token at a time. In greedy mode
//! (`temperature <= 0`) the rule degenerates to "the drafted token is the
//! target's own choice", and the block then emits **the same tokens** the
//! one-at-a-time loop would have emitted.
//!
//! The one thing the block does change is *which* forward pass computes the
//! target's distribution: a block of `k` rows is not bit-identical to `k`
//! single-row passes (the attention kernel and the expert accumulation order
//! differ), so the distributions agree to the engine's own tolerance rather
//! than exactly. `bench_spec` measures that gap rather than assuming it.
//!
//! # The two drafts
//!
//! * [`Draft::ShallowExit`] — the target's own first `L` layers propose, with
//!   the model's own head applied at that depth (the logit lens). No second
//!   model, no second tokenizer, no second set of weights in VRAM. The bytes
//!   the draft reads are bytes the verification is going to read anyway: the
//!   draft and the verifier run the *same* layers over the *same* tokens, so
//!   the expert routing of the shallow layers is identical and the draft's
//!   reads are cache hits.
//! * [`Draft::Separate`] — a second, smaller model proposes. It needs the same
//!   tokenizer (the token ids have to mean the same thing to both models) and
//!   enough memory to stay resident.

use std::time::Instant;

use crate::expert::{ExpertSource, PagingStats};
use crate::gen::{argmax, distribution, GenConfig, Rng};
use crate::model::Model;

/// Where the draft comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draft {
    /// The target's own first `layers` layers propose, with the model's own
    /// head applied at that depth.
    ShallowExit { layers: usize },
    /// A separate, smaller model proposes.
    Separate,
}

/// How the speculative loop runs.
#[derive(Clone, Copy, Debug)]
pub struct SpecConfig {
    pub gen: GenConfig,
    pub draft: Draft,
    /// Tokens proposed per block.
    pub k: usize,
}

impl SpecConfig {
    /// A shallow-exit block of `k` tokens, greedy.
    pub fn shallow(layers: usize, k: usize, max_new: usize) -> Self {
        Self {
            gen: GenConfig { max_new, ..GenConfig::default() },
            draft: Draft::ShallowExit { layers },
            k,
        }
    }
}

/// What one speculative run produced.
#[derive(Clone, Debug, Default)]
pub struct SpecGeneration {
    pub tokens: Vec<u32>,
    /// Tokens the draft proposed.
    pub drafted: u64,
    /// Drafted tokens the target accepted.
    pub accepted: u64,
    /// Verification blocks run.
    pub blocks: u64,
    /// Tokens the target chose by itself (a block that accepted nothing).
    pub solo: u64,
    /// Wall time per emitted token, prefill included.
    pub ms_per_token: f64,
    /// The pager's counters, over the whole run.
    pub paging: PagingStats,
    /// Wall time of the decode alone (after the prefill), and the pager's
    /// counters when the prefill had finished. Filled by
    /// [`spec_generate_hidden`]; zero elsewhere.
    pub decode_ms: f64,
    pub paging_after_prefill: PagingStats,
}

impl SpecGeneration {
    /// The share of drafted tokens the target accepted.
    ///
    /// This is the number that decides whether the mechanism can pay for
    /// itself: a block that accepts nothing has cost a full block of expert
    /// traffic and produced one token.
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// Tokens per verification block, the target's own token included.
    pub fn tokens_per_block(&self) -> f64 {
        if self.blocks == 0 {
            0.0
        } else {
            self.tokens.len() as f64 / self.blocks as f64
        }
    }
}

/// The rejection rule.
///
/// Greedy: the drafted token is accepted when it is the target's own choice.
/// That is the point-mass case of the general rule below, written out because
/// the point mass makes the ratio `0/0` for every token the draft did not
/// pick.
///
/// Sampling: `d` is accepted with probability `min(1, q(d) / p(d))`. `q` is
/// the target's distribution at that position and `p` the draft's.
fn accepts(q: &[f32], p: &[f32], d: u32, cfg: &GenConfig, rng: &mut Rng) -> bool {
    if cfg.temperature <= 0.0 {
        return argmax(q) == d;
    }
    let i = d as usize;
    if i >= q.len() || i >= p.len() {
        return false;
    }
    let pd = p[i];
    if pd <= 0.0 {
        // The draft never proposes a token it has no mass for, so this is a
        // guard, not a case.
        return false;
    }
    let ratio = q[i] / pd;
    if ratio >= 1.0 {
        return true;
    }
    rng.unit() < ratio
}

/// `max(0, q - p)`, normalized.
///
/// What the target samples from when the draft is wrong. It is the reason the
/// block leaves the output distribution untouched.
fn residual(q: &[f32], p: &[f32]) -> Vec<f32> {
    let mut r: Vec<f32> = q.iter().zip(p).map(|(&a, &b)| (a - b).max(0.0)).collect();
    let s: f32 = r.iter().sum();
    if s > 0.0 {
        for v in r.iter_mut() {
            *v /= s;
        }
    } else {
        // Nothing left: the draft covered the target's whole distribution.
        // The target's own draw is the only thing left to say.
        return q.to_vec();
    }
    r
}

/// Draw a token from a normalized distribution.
fn sample_from(p: &[f32], rng: &mut Rng) -> u32 {
    let total: f32 = p.iter().sum();
    if total <= 0.0 || p.is_empty() {
        return 0;
    }
    let mut r = rng.unit() * total;
    for (i, &v) in p.iter().enumerate() {
        r -= v;
        if r <= 0.0 {
            return i as u32;
        }
    }
    (p.len() - 1) as u32
}

/// What one verification block decided.
struct Verdict {
    /// How many drafted tokens were accepted.
    accepted: usize,
    /// The target's own next token.
    bonus: u32,
}

/// Score a block and decide how much of it to keep.
///
/// `q_prev` is the target's distribution at the position before the block and
/// `rows[i]` the target's distribution after the block's `i`-th token, so the
/// distribution at the `i`-th drafted token's position is `q_prev` for `i = 0`
/// and `rows[i - 1]` after that.
fn verify(
    q_prev: &[f32],
    rows: &[Vec<f32>],
    drafts: &[u32],
    pdists: &[Vec<f32>],
    cfg: &GenConfig,
    rng: &mut Rng,
) -> Verdict {
    let mut n = 0usize;
    for i in 0..drafts.len() {
        let q: &[f32] = if i == 0 { q_prev } else { &rows[i - 1] };
        if accepts(q, &pdists[i], drafts[i], cfg, rng) {
            n = i + 1;
        } else {
            break;
        }
    }
    // The target's own next token. After a rejection it comes from the
    // residual `max(0, q - p)`, which is the distribution that keeps the block
    // exact; with the whole block accepted it is the target's own draw.
    let bonus = if cfg.temperature <= 0.0 {
        let q: &[f32] = if n == 0 { q_prev } else { &rows[n - 1] };
        argmax(q)
    } else if n < drafts.len() {
        let q: &[f32] = if n == 0 { q_prev } else { &rows[n - 1] };
        sample_from(&residual(q, &pdists[n]), rng)
    } else {
        sample_from(&rows[n - 1], rng)
    };
    Verdict { accepted: n, bonus }
}

/// Speculative decode with the target's own shallow exit as the draft.
///
/// The exit is the model's first `layers` layers with the model's own head on
/// top. The draft's rows and the verifier's rows are the same rows through
/// the same layers, so the shallow layers' expert routing is identical and the
/// draft's reads are hits the verifier would have made anyway.
pub fn spec_generate_shallow(
    model: &mut Model,
    experts: &mut dyn ExpertSource,
    prompt: &[u32],
    cfg: &SpecConfig,
) -> SpecGeneration {
    let Draft::ShallowExit { layers } = cfg.draft else {
        panic!("spec_generate_shallow needs a shallow exit");
    };
    assert!(!prompt.is_empty(), "empty prompt");
    assert!(
        layers > 0 && layers < model.cfg.n_layers,
        "the exit must be inside the stack: {layers} of {}",
        model.cfg.n_layers
    );
    let mut rng = Rng::new(cfg.gen.seed);
    let mut out = SpecGeneration::default();
    let t0 = Instant::now();

    // The prefill: the target's next-token distribution and the exit's.
    let (target, exit) = model.forward_with_exit(prompt, experts, layers);
    let mut ctx = prompt.len();
    let mut q_prev = target;
    let mut p_prev = exit;

    while out.tokens.len() < cfg.gen.max_new {
        // ---- the draft proposes ----
        let mut drafts = Vec::with_capacity(cfg.k);
        let mut pdists: Vec<Vec<f32>> = Vec::with_capacity(cfg.k);
        let mut logits = p_prev.clone();
        for i in 0..cfg.k {
            let d = distribution(&logits, &cfg.gen);
            let tok = sample_from(&d, &mut rng);
            drafts.push(tok);
            pdists.push(d);
            if i + 1 < cfg.k {
                // The exit's prediction for the next position: one row through
                // the first `layers` layers.
                logits = model.forward_exit(&[tok], experts, layers);
            }
        }
        // The draft wrote the shallow layers' cache for its own rows. The
        // verifier is about to write the same positions, so they are cut back
        // to where the context ends.
        if !model.truncate_cache(layers, ctx) {
            panic!("the cache could not be truncated");
        }

        // ---- the target verifies the whole block in one pass ----
        let rows = model.forward_all(&drafts, experts);
        let v = verify(&q_prev, &rows, &drafts, &pdists, &cfg.gen, &mut rng);

        // ---- keep what was accepted ----
        out.drafted += cfg.k as u64;
        out.accepted += v.accepted as u64;
        out.blocks += 1;
        if v.accepted == 0 {
            out.solo += 1;
        }
        out.tokens.extend_from_slice(&drafts[..v.accepted]);
        out.tokens.push(v.bonus);
        // The cache holds the block's positions; only the accepted prefix may
        // stay in the context.
        let keep = ctx + v.accepted;
        if !model.truncate_cache(model.cfg.n_layers, keep) {
            panic!("the cache could not be truncated");
        }
        // The bonus is the next context token: one more forward pass, and the
        // exit's prediction for the position after it comes out of it.
        let (t, e) = model.forward_with_exit(&[v.bonus], experts, layers);
        q_prev = t;
        p_prev = e;
        ctx = keep + 1;
    }

    finish(out, model, experts, prompt, t0)
}

/// Speculative decode with a second model as the draft.
///
/// The draft needs the same tokenizer as the target: the token ids have to
/// mean the same thing to both models, and nothing else can make that true.
pub fn spec_generate_separate(
    model: &mut Model,
    draft: &mut Model,
    experts: &mut dyn ExpertSource,
    draft_experts: &mut dyn ExpertSource,
    prompt: &[u32],
    cfg: &SpecConfig,
) -> SpecGeneration {
    assert!(!prompt.is_empty(), "empty prompt");
    assert!(
        draft.cfg.vocab == model.cfg.vocab,
        "the draft and the target disagree about the vocabulary ({} vs {}): their \
         token ids would not mean the same thing",
        draft.cfg.vocab,
        model.cfg.vocab
    );
    let mut rng = Rng::new(cfg.gen.seed);
    let mut out = SpecGeneration::default();
    let t0 = Instant::now();

    // The draft prefills the same prompt, so its context is the target's.
    let draft_logits = draft.forward(prompt, draft_experts);
    let target = model.forward(prompt, experts);
    let mut ctx = prompt.len();
    let mut q_prev = target;
    let mut d_prev = draft_logits;

    while out.tokens.len() < cfg.gen.max_new {
        // ---- the draft proposes ----
        let mut drafts = Vec::with_capacity(cfg.k);
        let mut pdists: Vec<Vec<f32>> = Vec::with_capacity(cfg.k);
        let mut logits = d_prev.clone();
        for i in 0..cfg.k {
            let d = distribution(&logits, &cfg.gen);
            let tok = sample_from(&d, &mut rng);
            drafts.push(tok);
            pdists.push(d);
            // Every proposed token is forwarded, including the last one: the
            // draft's cache has to hold the same context the target's does, or
            // the next proposal would be conditioned on the wrong prefix.
            logits = draft.forward(&[tok], draft_experts);
        }

        // ---- the target verifies the whole block in one pass ----
        let rows = model.forward_all(&drafts, experts);
        let v = verify(&q_prev, &rows, &drafts, &pdists, &cfg.gen, &mut rng);

        // ---- keep what was accepted ----
        out.drafted += cfg.k as u64;
        out.accepted += v.accepted as u64;
        out.blocks += 1;
        if v.accepted == 0 {
            out.solo += 1;
        }
        out.tokens.extend_from_slice(&drafts[..v.accepted]);
        out.tokens.push(v.bonus);
        let keep = ctx + v.accepted;
        if !model.truncate_cache(model.cfg.n_layers, keep) {
            panic!("the target's cache could not be truncated");
        }
        // The draft's context follows the target's: the accepted prefix, then
        // the bonus.
        if !draft.truncate_cache(draft.cfg.n_layers, keep) {
            panic!("the draft's cache could not be truncated");
        }
        let t = model.forward(&[v.bonus], experts);
        q_prev = t;
        d_prev = draft.forward(&[v.bonus], draft_experts);
        ctx = keep + 1;
    }

    finish(out, model, experts, prompt, t0)
}

/// A draft that reads the target's hidden state: the multi-token-prediction
/// head ([`crate::mtp::Mtp`]), or a test double.
///
/// The draft keeps its own context of *real* positions: position `t` is the
/// target's normed hidden state at `t` together with the token at `t + 1`.
pub trait HiddenDraft {
    /// Append real positions: `hs` is `[next.len() x hidden]` of the target's
    /// normed hidden states, `next[i]` the token that followed each.
    fn absorb(&mut self, model: &Model, next: &[u32], hs: &[f32]);
    /// Propose `k` tokens to follow `x`, where `h` is the target's normed
    /// hidden state at the position before `x`. Leaves the draft's own context
    /// exactly as it found it.
    fn propose(&mut self, model: &Model, x: u32, h: &[f32], k: usize) -> Vec<u32>;
}

impl HiddenDraft for crate::mtp::Mtp {
    fn absorb(&mut self, model: &Model, next: &[u32], hs: &[f32]) {
        // At most `VERIFY_MAX` rows per pass, so the device can take them.
        let hd = model.cfg.hidden;
        let per = crate::devdec::VERIFY_MAX;
        for (c, chunk) in next.chunks(per).enumerate() {
            let hs = &hs[c * per * hd..(c * per + chunk.len()) * hd];
            self.step(&model.embed, model.head(), chunk, hs, false);
        }
    }

    fn propose(&mut self, model: &Model, x: u32, h: &[f32], k: usize) -> Vec<u32> {
        let keep = self.len();
        let head = model.head();
        let mut out = Vec::with_capacity(k);
        let (mut y, mut logits) = self.step(&model.embed, head, &[x], h, true);
        for j in 0..k {
            let d = argmax(&logits[0]);
            out.push(d);
            if j + 1 < k {
                (y, logits) = self.step(&model.embed, head, &[d], &y, true);
            }
        }
        self.truncate(keep);
        out
    }
}

/// Greedy speculative decode with a draft that reads the target's hidden
/// state, on a hybrid model.
///
/// One block: the draft proposes `k` tokens after the pending token `x`; the
/// target runs `[x, d1..dk]` in one pass with GatedDeltaNet checkpoints on;
/// the longest prefix it agrees with is kept, plus its own next token; the
/// rest is rolled back ([`Model::rollback_rows`]), recurrent state included.
/// The output is the target's own greedy sequence, to the tolerance between a
/// `k + 1`-row pass and single-row passes.
pub fn spec_generate_hidden(
    model: &mut Model,
    experts: &mut dyn ExpertSource,
    draft: &mut dyn HiddenDraft,
    prompt: &[u32],
    k: usize,
    max_new: usize,
) -> SpecGeneration {
    assert!(!prompt.is_empty() && k > 0, "empty prompt or k = 0");
    let t0 = Instant::now();
    let mut out = SpecGeneration::default();
    let (hd, eps) = (model.cfg.hidden, model.cfg.rms_eps);
    let normed = |model: &Model, raw: &[f32]| {
        let mut h = raw.to_vec();
        for r in 0..raw.len() / hd {
            crate::math::rmsnorm(&mut h[r * hd..(r + 1) * hd], &model.norm, eps);
        }
        h
    };

    // Prefill: every prompt position's hidden state feeds the draft.
    let p = model.forward_all_hidden(prompt, experts);
    let hs = normed(model, &p.hidden);
    let n = prompt.len();
    draft.absorb(model, &prompt[1..], &hs[..(n - 1) * hd]);
    let mut x = argmax(&p.last);
    let mut h = hs[(n - 1) * hd..].to_vec();
    out.tokens.push(x);
    out.paging_after_prefill = experts.stats();
    let t_dec = Instant::now();

    let prof = std::env::var_os("WEAVER_SPEC_PROF").is_some();
    let mut ns = [0u128; 4];
    while out.tokens.len() < max_new {
        let tp = Instant::now();
        let drafts = draft.propose(model, x, &h, k);
        ns[0] += tp.elapsed().as_nanos();
        let mut block = Vec::with_capacity(k + 1);
        block.push(x);
        block.extend_from_slice(&drafts);

        let tp = Instant::now();
        let v = model.verify_rows(&block, experts);
        let mut m = 0;
        while m < k && argmax(&v.rows[m]) == drafts[m] {
            m += 1;
        }
        let bonus = argmax(&v.rows[m]);
        ns[1] += tp.elapsed().as_nanos();
        let tp = Instant::now();
        let ok = model.rollback_rows(k + 1, m);
        assert!(ok, "rollback failed: a GDN layer had no checkpoint");
        ns[2] += tp.elapsed().as_nanos();
        let tp = Instant::now();

        out.drafted += k as u64;
        out.accepted += m as u64;
        out.blocks += 1;
        if m == 0 {
            out.solo += 1;
        }
        out.tokens.extend_from_slice(&drafts[..m]);
        out.tokens.push(bonus);

        // The draft's real positions: x after h, then each accepted draft after
        // the hidden state of the row before it.
        let vh = normed(model, &v.hidden[..(m + 1) * hd]);
        let mut next = Vec::with_capacity(m + 1);
        next.push(x);
        next.extend_from_slice(&drafts[..m]);
        let mut hs = Vec::with_capacity((m + 1) * hd);
        hs.extend_from_slice(&h);
        hs.extend_from_slice(&vh[..m * hd]);
        draft.absorb(model, &next, &hs);
        ns[3] += tp.elapsed().as_nanos();
        x = bonus;
        h = vh[m * hd..].to_vec();
    }
    out.tokens.truncate(max_new);
    if prof {
        let b = out.blocks.max(1) as f64;
        eprintln!(
            "SPECPROF k={k} ms_per_block propose={:.1} verify={:.1} rollback={:.1} absorb={:.1}",
            ns[0] as f64 / 1e6 / b,
            ns[1] as f64 / 1e6 / b,
            ns[2] as f64 / 1e6 / b,
            ns[3] as f64 / 1e6 / b
        );
    }
    out.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    out.ms_per_token = elapsed / out.tokens.len().max(1) as f64;
    out.paging = experts.stats();
    out
}

/// The bookkeeping every run ends with.
fn finish(
    mut out: SpecGeneration,
    model: &mut Model,
    experts: &mut dyn ExpertSource,
    prompt: &[u32],
    t0: Instant,
) -> SpecGeneration {
    // The last token was forwarded (it is the bonus), so the cache holds
    // everything that was emitted — unlike the one-at-a-time loop, where the
    // last sampled token is never read.
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    out.ms_per_token = elapsed / out.tokens.len().max(1) as f64;
    out.paging = experts.stats();
    debug_assert_eq!(model.cache_len(), prompt.len() + out.tokens.len());
    out
}
