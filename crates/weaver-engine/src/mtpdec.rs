//! Greedy self-speculative decoding for a dense target on the card, drafted by
//! its own MTP head (`WEAVER_MTP=k`).
//!
//! A dense model that is fully resident decodes from VRAM bandwidth, so a
//! `k + 1`-row verification (which reads every weight once, see
//! `devdec/imp/verify.rs`) costs little more than one step. The head proposes
//! `k` tokens, the target verifies `[x, d1..dk]`, and the longest agreeing
//! prefix plus the target's own next token is kept: the output is the target's
//! greedy sequence. Invariant between calls: the target's cache holds `L`
//! positions, the head's holds `L - 1` (pairs of hidden state and next token),
//! `x` is the pending token (not yet in the cache), `h` the target's normed
//! hidden state at position `L - 1`. A cache the decoder did not see change
//! (`expect != cache_len`) makes the head cold: still exact, only less often right.

use crate::expert::ExpertSource;
use crate::gen::argmax;
use crate::math;
use crate::model::{ForwardOpts, Model};
use crate::mtp::Mtp;
use crate::spec::HiddenDraft;

#[derive(Default, Clone, Copy, Debug)]
pub struct MtpStats {
    pub blocks: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub cold: u64,
    /// ns spent in propose, verify (incl. argmax), rollback, absorb.
    pub ns: [u64; 4],
}

struct Block {
    m: usize,
    vh: Vec<f32>,
    head_before: usize,
    target_before: usize,
}

pub struct MtpDecoder {
    pub mtp: Mtp,
    pub k: usize,
    h: Option<Vec<f32>>,
    expect: usize,
    /// Positions the head lacks beside `expect - 1` (a cut in the cache loses
    /// the pair at the cut; the head runs one position behind from there).
    skew: usize,
    last: Option<Block>,
    pub stats: MtpStats,
}

fn normed(model: &Model, raw: &[f32]) -> Vec<f32> {
    let hd = model.cfg.hidden;
    let mut h = raw.to_vec();
    for r in 0..raw.len() / hd {
        math::rmsnorm(&mut h[r * hd..(r + 1) * hd], &model.norm, model.cfg.rms_eps);
    }
    h
}

/// The decode loop's view of the decoder: tokens come out of a queue that a
/// block refills, and a stop partway through a block unwinds the rest.
#[derive(Default)]
pub struct SpecFeed {
    queue: std::collections::VecDeque<u32>,
    blk_len: usize,
}

impl SpecFeed {
    /// The next token, if the current block still holds one.
    pub fn pop(&mut self) -> Option<u32> {
        self.queue.pop_front()
    }

    /// `emitted` was just emitted: refill the queue when it ran dry.
    pub fn refill(&mut self, dec: &mut MtpDecoder, model: &mut Model, ex: &mut dyn ExpertSource, emitted: u32) {
        if self.queue.is_empty() {
            let blk = dec.block(model, ex, emitted);
            self.blk_len = blk.len();
            self.queue.extend(blk);
        }
    }

    /// The reply ended: give back what the block carried past the last token.
    pub fn finish(&mut self, dec: &mut MtpDecoder, model: &mut Model) {
        if !self.queue.is_empty() {
            dec.unwind(model, self.blk_len - self.queue.len());
        }
        self.queue.clear();
        self.blk_len = 0;
    }
}

/// Load and prepare the MTP head of a dense, device-resident `model` from its
/// checkpoint `dir` (`WEAVER_MTP=k`). `Err` says why it was left out; the model
/// keeps decoding without it.
pub fn attach(model: &mut Model, dir: &std::path::Path, k: usize) -> Result<MtpDecoder, String> {
    if model.cfg.n_experts != 0 {
        return Err("the model has experts: MTP self-speculation here is for dense models".into());
    }
    if !model.prepare_device_verify(None) {
        return Err("the device verifier did not start".into());
    }
    let mut mtp = Mtp::load(dir, &model.cfg, 128, model.cache_width()).map_err(|e| format!("mtp head: {e}"))?;
    mtp.upload_to_gpu();
    mtp.shed_to_q4();
    mtp.stack.release_host_pages();
    mtp.stack.reserve_kv_mirrors();
    if !mtp.prepare_device(model.head()) {
        return Err("the head's device engine did not start".into());
    }
    Ok(MtpDecoder::new(mtp, k))
}

impl MtpDecoder {
    pub fn new(mtp: Mtp, k: usize) -> Self {
        Self { mtp, k: k.clamp(1, crate::devdec::VERIFY_MAX - 1), h: None, expect: 0, skew: 0, last: None, stats: MtpStats::default() }
    }

    /// `WEAVER_MTP=k` (1..=3), if set.
    pub fn env_k() -> Option<usize> {
        std::env::var("WEAVER_MTP").ok().and_then(|v| v.parse::<usize>().ok()).filter(|k| (1..=3).contains(k))
    }

    /// Forget the conversation (the target was reset).
    pub fn reset(&mut self) {
        self.mtp.reset();
        self.h = None;
        self.expect = 0;
        self.skew = 0;
        self.last = None;
    }

    /// Bring the decoder's idea of the target's cache in line with the cache.
    /// A cache cut back (a parked branch, a reply that tokenized differently) keeps
    /// the head's positions up to the cut; anything else starts the head cold.
    /// Either way the output is the target's: only the drafts get worse.
    fn sync(&mut self, model: &Model) {
        let len = model.cache_len();
        if self.expect == len && (self.h.is_some() || self.mtp.is_empty()) {
            return;
        }
        if len >= 1 && len < self.expect {
            let keep = (len - 1).saturating_sub(self.skew).min(self.mtp.len());
            self.mtp.truncate(keep);
            self.skew = len - 1 - keep;
            self.h = None;
            self.expect = len;
            self.last = None;
            return;
        }
        self.reset();
    }

    /// Append `tokens` to the target's cache, feeding the head every position's
    /// hidden state, and return the last position's logits. The last token goes
    /// through the device step, the rest through the ordinary prefill.
    pub fn prefill(&mut self, model: &mut Model, experts: &mut dyn ExpertSource, tokens: &[u32]) -> Vec<f32> {
        assert!(!tokens.is_empty());
        self.sync(model);
        self.last = None;
        let n = tokens.len();
        let chunk = crate::model::prefill_chunk();
        let mut done = 0usize;
        while done < n - 1 {
            let end = (done + chunk).min(n - 1);
            let c = &tokens[done..end];
            let hs = self.run(model, experts, c).0;
            self.absorb(model, c, &hs);
            done = end;
        }
        let (hs, logits) = self.run(model, experts, &tokens[n - 1..]);
        self.absorb(model, &tokens[n - 1..], &hs);
        self.expect = model.cache_len();
        logits
    }

    /// Run `c` through the target: its normed hidden rows and the last logits.
    fn run(&mut self, model: &mut Model, experts: &mut dyn ExpertSource, c: &[u32]) -> (Vec<f32>, Vec<f32>) {
        if c.len() <= crate::devdec::VERIFY_MAX {
            let out = model.verify_rows(c, experts);
            return (normed(model, &out.hidden), out.last);
        }
        let opts = ForwardOpts { no_head: true, want_hidden: true, ..Default::default() };
        let out = model.forward_opts(c, experts, opts);
        (normed(model, &out.hidden), Vec::new())
    }

    /// Feed the head the positions of `c` (tokens just appended, normed hidden
    /// rows `hs`): pairs `(h_prev, c0), (H0, c1) ...`.
    fn absorb(&mut self, model: &Model, c: &[u32], hs: &[f32]) {
        // (`skew` grows when the first pair is missing and the head is not empty.)
        let hd = model.cfg.hidden;
        let n = c.len();
        let mut next: Vec<u32> = Vec::with_capacity(n);
        let mut hh: Vec<f32> = Vec::with_capacity(n * hd);
        if let Some(p) = &self.h {
            next.push(c[0]);
            hh.extend_from_slice(p);
        } else if !self.mtp.is_empty() {
            self.skew += 1;
        }
        next.extend_from_slice(&c[1..]);
        hh.extend_from_slice(&hs[..(n - 1) * hd]);
        if !next.is_empty() {
            self.mtp.absorb(model, &next, &hh);
        }
        self.h = Some(hs[(n - 1) * hd..].to_vec());
    }

    /// One block after the pending token `x`: the tokens that follow it (accepted
    /// drafts, then the target's own next token, which is the new pending one).
    pub fn block(&mut self, model: &mut Model, experts: &mut dyn ExpertSource, x: u32) -> Vec<u32> {
        self.sync(model);
        let hd = model.cfg.hidden;
        let Some(h) = self.h.clone() else {
            // Cold: one plain step for `x` brings the hidden state back.
            self.stats.cold += 1;
            let v = model.verify_rows(&[x], experts);
            self.h = Some(normed(model, &v.hidden));
            self.expect = model.cache_len();
            self.last = None;
            self.stats.emitted += 1;
            return vec![argmax(&v.rows[0])];
        };
        let k = self.k;
        let (head_before, target_before) = (self.mtp.len(), model.cache_len());
        let t = std::time::Instant::now();
        let drafts = self.mtp.propose(model, x, &h, k);
        self.stats.ns[0] += t.elapsed().as_nanos() as u64;
        let t = std::time::Instant::now();
        let mut blk = Vec::with_capacity(k + 1);
        blk.push(x);
        blk.extend_from_slice(&drafts);
        let v = model.verify_rows(&blk, experts);
        let mut m = 0;
        while m < k && argmax(&v.rows[m]) == drafts[m] {
            m += 1;
        }
        let bonus = argmax(&v.rows[m]);
        self.stats.ns[1] += t.elapsed().as_nanos() as u64;
        let t = std::time::Instant::now();
        assert!(model.rollback_rows(k + 1, m), "MTP rollback failed");
        self.stats.ns[2] += t.elapsed().as_nanos() as u64;
        let t = std::time::Instant::now();
        let vh = normed(model, &v.hidden[..(m + 1) * hd]);
        let mut next = vec![x];
        next.extend_from_slice(&drafts[..m]);
        let mut hs = h;
        hs.extend_from_slice(&vh[..m * hd]);
        self.mtp.absorb(model, &next, &hs);
        self.stats.ns[3] += t.elapsed().as_nanos() as u64;
        self.h = Some(vh[m * hd..].to_vec());
        self.expect = model.cache_len();
        self.stats.blocks += 1;
        self.stats.drafted += k as u64;
        self.stats.accepted += m as u64;
        self.stats.emitted += m as u64 + 1;
        self.last = Some(Block { m, vh, head_before, target_before });
        let mut out = drafts[..m].to_vec();
        out.push(bonus);
        out
    }

    /// The last block's tokens were only emitted up to `keep` of them (a stop
    /// token, the length cap): cut the target and the head back so the cache
    /// holds everything emitted except the last token, which is pending.
    pub fn unwind(&mut self, model: &mut Model, keep: usize) {
        let Some(b) = &self.last else { return };
        if keep == 0 || keep > b.m {
            return;
        }
        let j = keep - 1;
        let hd = model.cfg.hidden;
        assert!(model.rollback_rows_again(b.m + 1, j), "MTP unwind failed");
        self.mtp.truncate(b.head_before + j + 1);
        self.h = Some(b.vh[j * hd..(j + 1) * hd].to_vec());
        self.expect = b.target_before + j + 1;
        debug_assert_eq!(self.expect, model.cache_len());
        self.last = None;
    }
}
