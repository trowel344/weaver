//! Loop self-speculation: the looped model drafts for itself.
//!
//! A looped transformer runs layers `core_start..core_end` `num_passes` times, so
//! the same weights give a cheaper, shallower answer: run the token with fewer
//! passes (`draft_passes`) and the tail layers on that earlier state. That is the
//! draft (the "early exit" of LoopSpec / LoopFill). A round drafts `k` tokens one
//! at a time that way, then verifies `x, d0..d(k-1)` (`x` is the token the full
//! model already chose) in ONE full-depth batched forward and keeps the longest
//! prefix where the full model's greedy choice equals the draft, plus the full
//! model's own next token. The emitted stream is the full model's greedy stream.
//!
//! State. The draft's shallow passes write the same K/V rows the full model's
//! first passes would, but the tail layers' rows and every convolution history are
//! the draft's, not the full model's. So a round snapshots the state first (per
//! application: how many rows were pushed, and the four convolution histories),
//! drafts, restores, verifies (which rewrites every row it touches at full depth)
//! and, when only a prefix was accepted, restores again and replays that prefix.
//! Rows a draft or a rejected verify wrote past the snapshot are overwritten in
//! place (full layers: the same slot; window layers: the ring slot, whose old
//! content is beyond the window plus the ring's slack).
//!
//! Greedy only: the accepted stream is exactly the full model's argmax stream
//! given the verifier's numerics (the batched forward and the one-row device step
//! round differently, so on the card a near-tie can resolve differently than plain
//! decode would; on the host path the two are the same code and the stream is
//! token-identical).

use super::*;

use std::collections::VecDeque;

struct AppSnap {
    pushed: usize,
    klen: usize,
    hists: [Vec<f32>; 4],
}

/// What a round needs to undo: the position and each application's tail.
pub(crate) struct Snap {
    pos: usize,
    apps: Vec<AppSnap>,
}

pub(crate) fn snapshot(st: &mut LoopState) -> Snap {
    #[cfg(cuda)]
    super::model::devstep::hists_to_host(st);
    Snap {
        pos: st.pos,
        apps: st
            .apps
            .iter()
            .map(|a| AppSnap { pushed: a.pushed, klen: a.k.len(), hists: [a.k_hist.clone(), a.v_hist.clone(), a.attn_hist.clone(), a.mlp_hist.clone()] })
            .collect(),
    }
}

pub(crate) fn restore(st: &mut LoopState, s: &Snap) {
    st.pos = s.pos;
    for (a, p) in st.apps.iter_mut().zip(&s.apps) {
        a.pushed = p.pushed;
        a.k.truncate(p.klen);
        a.v.truncate(p.klen);
        a.k_hist.copy_from_slice(&p.hists[0]);
        a.v_hist.copy_from_slice(&p.hists[1]);
        a.attn_hist.copy_from_slice(&p.hists[2]);
        a.mlp_hist.copy_from_slice(&p.hists[3]);
    }
    // The card's copies are stale now; the next device step re-uploads.
    for h in st.dev.iter_mut() {
        h.on_dev = false;
    }
}

fn argmax(l: &[f32], u: usize) -> u32 {
    l[..u].iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

/// Round counters.
#[derive(Clone, Copy, Default, Debug)]
pub struct SpecStats {
    pub rounds: u64,
    /// Draft tokens proposed / accepted.
    pub drafted: u64,
    pub accepted: u64,
    /// Rounds that needed a replay after a partial accept.
    pub replays: u64,
    /// Seconds in drafting, verifying, snapshot/restore/replay.
    pub t_draft: f64,
    pub t_verify: f64,
    pub t_state: f64,
}

impl SpecStats {
    pub fn accept_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }
    /// Tokens produced per round (accepted + the one the verify always gives).
    pub fn per_round(&self) -> f64 {
        (self.accepted + self.rounds) as f64 / self.rounds.max(1) as f64
    }
}

/// `WEAVER_LOOP_SPEC=k[,passes]`: draft length and draft depth (default 1 pass).
pub fn spec_env() -> Option<(usize, usize)> {
    let v = std::env::var("WEAVER_LOOP_SPEC").ok()?;
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().ok());
    let k = it.next()??;
    let p = it.next().flatten().unwrap_or(1);
    (k >= 1).then_some((k, p.max(1)))
}

/// Greedy self-speculative decoding from a state whose last forward produced
/// `scores`. [`pull`](Self::pull) returns the full model's greedy tokens in order;
/// the state holds every token returned so far except the last, and possibly a few
/// accepted ones after it.
pub struct SpecDecoder {
    k: usize,
    passes: usize,
    /// Decided by the full model, not yet fed.
    next: u32,
    out: VecDeque<u32>,
    pub stats: SpecStats,
}

impl SpecDecoder {
    pub fn new(m: &LoopModel, scores: &[f32], k: usize, passes: usize) -> SpecDecoder {
        let full = m.cfg.looped.as_ref().map_or(1, |l| l.passes);
        SpecDecoder { k: k.clamp(1, ATTN_ROWS.min(8) - 1), passes: passes.clamp(1, full.saturating_sub(1).max(1)), next: argmax(scores, m.cfg.unpadded_vocab), out: VecDeque::new(), stats: SpecStats::default() }
    }

    pub fn pull(&mut self, m: &LoopModel, st: &mut LoopState) -> io::Result<u32> {
        if self.out.is_empty() {
            self.round(m, st)?;
        }
        Ok(self.out.pop_front().expect("a round yields a token"))
    }

    fn round(&mut self, m: &LoopModel, st: &mut LoopState) -> io::Result<()> {
        let u = m.cfg.unpadded_vocab;
        let x = self.next;
        let room = st.ctx - st.pos; // >= 1 or forward errors out
        let k = self.k.min(room.saturating_sub(1));
        if k == 0 {
            let l = m.forward_chunk_p(st, &[x], false, true, usize::MAX)?.pop().ok_or_else(|| bad("no scores"))?;
            self.out.push_back(x);
            self.next = argmax(&l, u);
            return Ok(());
        }
        let t = std::time::Instant::now();
        let snap = snapshot(st);
        self.stats.t_state += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut d = Vec::with_capacity(k);
        let mut cur = x;
        for _ in 0..k {
            let l = m.forward_chunk_p(st, &[cur], false, true, self.passes)?.pop().ok_or_else(|| bad("no scores"))?;
            cur = argmax(&l, u);
            d.push(cur);
        }
        self.stats.t_draft += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        restore(st, &snap);
        self.stats.t_state += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut ids = Vec::with_capacity(k + 1);
        ids.push(x);
        ids.extend_from_slice(&d[..k - 1]);
        // The last draft is only a proposal: verify rows for x, d0..d(k-2) judge
        // d0..d(k-1) and the last row's own argmax is the bonus.
        ids.push(d[k - 1]);
        let rows = m.forward_chunk_p(st, &ids, true, true, usize::MAX)?;
        self.stats.t_verify += t.elapsed().as_secs_f64();
        let a: Vec<u32> = rows.iter().map(|r| argmax(r, u)).collect();
        let mut acc = 0;
        while acc < k && a[acc] == d[acc] {
            acc += 1;
        }
        if acc < k {
            let t = std::time::Instant::now();
            restore(st, &snap);
            let keep = &ids[..acc + 1];
            m.forward_chunk_p(st, keep, false, false, usize::MAX)?;
            self.stats.replays += 1;
            self.stats.t_state += t.elapsed().as_secs_f64();
        }
        self.stats.rounds += 1;
        self.stats.drafted += k as u64;
        self.stats.accepted += acc as u64;
        self.out.push_back(x);
        self.out.extend(d[..acc].iter().copied());
        self.next = a[acc];
        Ok(())
    }
}
