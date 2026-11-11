//! What the pager counts, and why each counter is there.
//!
//! A pager that reports one number cannot be argued with. "40% hit rate" can
//! mean a quarter of the reads never touched the drive, or it can mean a third
//! of them did — and at batch 1 the bytes off the drive *are* the token rate,
//! so the split between "served from VRAM", "served from host RAM" and "read
//! from the drive" is the whole measurement. The wait time is there for the
//! same reason: without it, "slow" has no meaning, because a token can be slow
//! because it waited for bytes or because it spent the time computing.
//!
//! The prefetch counters are the oracle's own scorecard. `prefetch_used` is
//! what the model actually wanted out of what was read ahead, and
//! `prefetch_wasted_bytes` is what was guessed and thrown away; a read-ahead
//! scheme that reports only the first one is a scheme nobody measured.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagingStats {
    /// Served from the VRAM cache.
    pub hits: u64,
    /// Served from the host-RAM tier: a device copy, not a drive read.
    pub ram_hits: u64,
    /// **Drive reads.** Not "VRAM misses" — a blob found in RAM is a `ram_hit`.
    pub misses: u64,
    pub bytes_read: u64,
    /// Time the engine spent blocked on a read, in nanoseconds. The rest of a
    /// token is compute; without this split, "slow" has no meaning.
    pub wait_ns: u64,
    /// Blobs read speculatively for the layer after the one that asked for them.
    pub prefetch_issued: u64,
    /// Speculative blobs the model then actually wanted: the oracle's own hit
    /// rate, which is the number that decides whether the guess is worth bytes.
    pub prefetch_used: u64,
    /// Speculative bytes overwritten without ever being used. This is the cost
    /// side of the trade and `GOALS.md` V2-B requires it reported per token.
    pub prefetch_wasted_bytes: u64,
}

impl PagingStats {
    pub fn accesses(&self) -> u64 {
        self.hits + self.ram_hits + self.misses
    }

    /// Share served without touching the drive. This is the number the gate
    /// means: at batch 1, bytes off the drive *are* the token rate.
    pub fn cache_hit_rate(&self) -> f64 {
        if self.accesses() == 0 {
            0.0
        } else {
            (self.hits + self.ram_hits) as f64 / self.accesses() as f64
        }
    }

    /// Share served from VRAM alone (the single-tier number).
    pub fn hit_rate(&self) -> f64 {
        if self.accesses() == 0 {
            0.0
        } else {
            self.hits as f64 / self.accesses() as f64
        }
    }
}
