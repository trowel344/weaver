//! Host-side parallelism for the attention scan.
//!
//! `math::matvec` already spreads its rows over threads; the scan did not, and at
//! 16k of context the scan is most of a prefill turn. The rule is the same one
//! matvec uses: split the independent rows and leave each row's summation order
//! alone, so a threaded run is bit-identical to a sequential one at any thread
//! count. No crate, no pool — `std::thread::scope` and one spawn per range, which
//! at 16k is a few hundred spawns against a five-minute turn.
//!
//! `WEAVER_THREADS` sets both kernels. Left unset, `matvec` keeps its measured
//! default of four (spawn cost dominates its short rows) while the scan takes
//! every core: a scan row at 16k is milliseconds of work, so a spawn is noise.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Below this much work — query-key pairs, summed over the rows being scanned —
/// a thread costs more than it saves. A decode row at 16k context is 16k pairs;
/// a 1024-row prefill turn at 16k is 21M.
pub const SCAN_MIN: u64 = 1 << 19;

/// `0` means ask the OS once.
static THREADS: AtomicUsize = AtomicUsize::new(0);

/// `0` restores auto-detection.
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

fn auto_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
            })
    })
}

pub fn threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => auto_threads(),
        n => n,
    }
}

/// Contiguous ranges covering `0..n`, balanced on `cost` rather than on count.
///
/// Attention row `r` reads `r+1` keys, so equal row counts would leave the first
/// thread idle and the last one with twice the work. Every range is non-empty, so
/// `want` is capped at `n`, and the ranges are contiguous so a caller can hand
/// out disjoint slices of one output buffer.
pub fn split_by_cost(n: usize, want: usize, cost: impl Fn(usize) -> u64) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let want = want.min(n);
    if want <= 1 {
        return vec![(0, n)];
    }
    let total: u64 = (0..n).map(&cost).sum();
    let mut out = Vec::with_capacity(want);
    let (mut start, mut acc) = (0usize, 0u64);
    for i in 0..n {
        acc += cost(i);
        let done = out.len() + 1;
        let left = n - (i + 1);
        // Close the range at its share of the total, but never so late that a
        // later thread is left with no row to take.
        if done < want && acc * want as u64 >= total * done as u64 && left >= want - done {
            out.push((start, i + 1));
            start = i + 1;
        }
    }
    out.push((start, n));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_covers_every_row_once_and_balances_the_work() {
        // The scan's real shape: row cost grows with position.
        let (n, base, want) = (1000usize, 5000u64, 8usize);
        let cost = |r: usize| base + r as u64;
        let ranges = split_by_cost(n, want, cost);

        assert_eq!(ranges.len(), want);
        assert_eq!(ranges.first().unwrap().0, 0);
        assert_eq!(ranges.last().unwrap().1, n);
        assert_eq!(ranges.iter().map(|(a, b)| b - a).sum::<usize>(), n);
        for w in ranges.windows(2) {
            assert_eq!(w[0].1, w[1].0, "ranges must be contiguous");
        }
        assert!(ranges.iter().all(|(a, b)| b > a), "no empty range");

        let work: Vec<u64> = ranges
            .iter()
            .map(|(a, b)| (*a..*b).map(cost).sum())
            .collect();
        let (lo, hi) = (work.iter().min().unwrap(), work.iter().max().unwrap());
        assert!(
            *hi as f64 <= *lo as f64 * 1.5,
            "work per thread unbalanced: {work:?}"
        );
    }

    /// The contract the scan relies on, over every shape that could break it:
    /// the ranges partition `0..n` into non-empty contiguous pieces, and never
    /// ask for more threads than there is work. It may return fewer ranges than
    /// asked when row costs are lopsided — that is a slower scan, not a wrong one.
    #[test]
    fn split_partitions_without_empty_or_overlapping_ranges() {
        for n in 1..40usize {
            for want in 1..20usize {
                let ranges = split_by_cost(n, want, |r| (r % 3 + 1) as u64);
                assert_eq!(ranges.first().map(|r| r.0), Some(0), "n={n} want={want}");
                assert_eq!(ranges.last().map(|r| r.1), Some(n), "n={n} want={want}");
                assert_eq!(ranges.iter().map(|(a, b)| b - a).sum::<usize>(), n);
                for w in ranges.windows(2) {
                    assert_eq!(w[0].1, w[1].0, "n={n} want={want}: not contiguous");
                }
                assert!(ranges.iter().all(|(a, b)| b > a), "n={n} want={want}: empty");
                assert!(ranges.len() <= want.min(n));
            }
        }
        assert!(split_by_cost(0, 8, |_| 1).is_empty());
    }
}
