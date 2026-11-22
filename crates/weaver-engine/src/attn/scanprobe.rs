//! Timing probes for the host attention scan.
//!
//! The scan is the `O(context^2)` heart of a prefill: it is what P2-4 is about.
//! This file isolates it — one query row of the scan, at the shapes the real
//! models use, with the three phases timed separately so the time goes where
//! the measurement says it goes rather than where the guess says.
//!
//! `WEAVER_ATTN_BENCH=1 cargo test --release host_scan_probe -- --nocapture`
//! prints the numbers. Nothing here asserts anything: it is an instrument.

use super::cache::F32Rows;
use super::gqa::scan_rows;

/// The two shapes the scan actually runs at.
///
/// * the 30B: four KV heads of 128 dims, eight query heads over each;
/// * the 35B: two KV heads of 256 dims, eight query heads over each.
pub const SHAPES: [(&str, usize, usize, usize); 2] =
    [("30B", 4, 8, 128), ("35B", 2, 8, 256)];

pub const LENS: [usize; 3] = [2048, 8192, 32768];

/// A deterministic generator, so every run sees the same data.
fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f32) / 4.3e9 - 0.25
    }
}

/// The scan, timed, with its phases timed on their own.
///
/// The three phases are the ones `scan_rows` runs: the scores (a dot per query
/// head against the same key), the softmax over each score row, and the
/// weighted sum of the values. Timed separately, on the same data and the same
/// shapes, so the split is the scan's own split and not an estimate.
fn measure(nkv: usize, group: usize, hd: usize, len: usize) -> (f64, f64, f64, f64) {
    let mut rnd = rng(424242);
    let nh = nkv * group;
    let inv = 1.0 / (hd as f32).sqrt();
    let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
    let k: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
    let v: Vec<f32> = (0..len * nkv * hd).map(|_| rnd()).collect();
    let mut out = vec![0.0f32; nh * hd];
    let mut scores = vec![0.0f32; group * len];
    let mut acc = vec![0.0f32; group * hd];

    // The whole scan, as the engine runs it.
    let kr = F32Rows::new(&k);
    let vr = F32Rows::new(&v);
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        scan_rows(
            &q, &mut out, &kr, &vr, len, nkv, group, hd, hd, false, inv, &mut scores, &mut acc,
            &mut [], &mut [],
        );
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }

    // The scores alone: the same dots, without the softmax or the values.
    let mut best_dot = f64::MAX;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        for _kvh in 0..nkv {
            for t in 0..len {
                let off = (t * nkv + _kvh) * hd;
                let kt = &k[off..off + hd];
                for i in 0..group {
                    let qh = &q[i * hd..(i + 1) * hd];
                    scores[i * len + t] = crate::math::dot(qh, kt) * inv;
                }
            }
        }
        best_dot = best_dot.min(t.elapsed().as_secs_f64() * 1e3);
    }

    // The softmax alone, over the same score rows.
    let mut best_sm = f64::MAX;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        for i in 0..group {
            crate::math::softmax_inplace(&mut scores[i * len..i * len + len]);
        }
        best_sm = best_sm.min(t.elapsed().as_secs_f64() * 1e3);
    }

    // The weighted sum alone, over the same values.
    let mut best_ws = f64::MAX;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        acc[..group * hd].fill(0.0);
        for t in 0..len {
            let off = (t * nkv + 0) * hd;
            let vt = &v[off..off + hd];
            for i in 0..group {
                let w = scores[i * len + t];
                let a = &mut acc[i * hd..(i + 1) * hd];
                for d in 0..hd {
                    a[d] += w * vt[d];
                }
            }
        }
        best_ws = best_ws.min(t.elapsed().as_secs_f64() * 1e3);
    }

    (best, best_dot, best_sm, best_ws)
}

/// The probe. Prints one line per shape and length.
#[test]
fn host_scan_probe() {
    if std::env::var("WEAVER_ATTN_BENCH").is_err() {
        return;
    }
    for (name, nkv, group, hd) in SHAPES {
        for len in LENS {
            let (total, dot, sm, ws) = measure(nkv, group, hd, len);
            // The scan's arithmetic: one dot per (query head, position) per KV
            // head, one multiply-add per (query head, position, dim) in the
            // weighted sum, and one exponential per score.
            let flops = 2.0 * nkv as f64 * len as f64 * group as f64 * hd as f64 * 2.0;
            eprintln!(
                "PROBE scan {name} len {len:>6}: {total:8.2} ms | dot {dot:7.2} | softmax {sm:7.2} | wsum {ws:7.2} | {:.2} GFLOP/s",
                flops / (total * 1e6)
            );
        }
    }
}
