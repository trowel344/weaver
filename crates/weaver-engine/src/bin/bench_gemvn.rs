//! The batched 4-bit GEMV against the single-row one: time per call for 1..4
//! vectors, and a bit-for-bit check of every output vector.
//!
//!     bench_gemvn [rows] [cols]

#[cfg(cuda)]
use std::time::Instant;

#[cfg(cuda)]
use weaver_engine::gpu::{self, dev};

// A kernel benchmark has nothing to measure without the card, but the CPU-only
// build must still compile (GOALS.md hard limit 3).
#[cfg(not(cuda))]
fn main() {
    eprintln!("bench_gemvn needs a CUDA build (nvcc was not found at build time)");
    std::process::exit(1);
}

#[cfg(cuda)]
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let rows: usize = a.first().and_then(|s| s.parse().ok()).unwrap_or(9216);
    let cols: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(2560);
    assert!(gpu::init(), "no GPU");
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s % 2000) as f32 / 1000.0) - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    assert!(gpu::q4_register(&w, rows, cols), "register");
    let d = dev::weight_f32(&w, rows, cols).expect("device weight");
    let xs = 4096usize.max(cols).div_ceil(64) * 64;
    let xh: Vec<f32> = (0..4 * xs).map(|_| rnd()).collect();
    let (x, out, out1, scratch) = (
        dev::upload_f32(&xh).unwrap(),
        dev::zeros(4 * rows).unwrap(),
        dev::zeros(4 * rows).unwrap(),
        dev::zeros(4 * cols).unwrap(),
    );
    let bytes = (rows * cols / 2) as f64;
    let read = |p: u64, n: usize| -> Vec<f32> {
        let mut v = vec![0u8; n * 4];
        assert!(gpu::copy_out(&mut v, p));
        v.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    };
    for n in 1..=4usize {
        let reps = 40;
        let t = Instant::now();
        for _ in 0..reps {
            assert!(dev::gemv_n(d, rows, cols, x, xs, out, rows, n, scratch));
        }
        dev::sync();
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        // Reference: one vector at a time.
        for r in 0..n {
            assert!(dev::gemv(d, rows, cols, x + (r * xs * 4) as u64, out1 + (r * rows * 4) as u64, scratch));
        }
        dev::sync();
        let (a, b) = (read(out, n * rows), read(out1, n * rows));
        let diff = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        println!(
            "GEMVN rows={rows} cols={cols} n={n} ms={ms:.3} weight_GB_s={:.0} per_vec_us={:.0} bit_diffs={diff}",
            bytes / ms / 1e6,
            ms * 1e3 / n as f64
        );
    }
}
