//! What one expert costs on the CPU: `cpu_expert_bench <experts.q4> [n_blobs]`.
//!
//! Reads `n_blobs` (default 64) blobs spread over the container into RAM (cold
//! in cache: each iteration uses a different blob, cycling, so the weights come
//! from DRAM as they would from the RAM tier), then times `cpu_experts::mlp_sum`
//! for 1/2/4/8 experts at several pool sizes, and the scalar host path.

use std::time::Instant;

use weaver_engine::cpu_experts::{mlp_sum, Pool};
use weaver_pager::q4;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let n: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(64);
    let (l, count) = q4::layout_of_file(path).expect("header");
    let stride = l.blob_bytes();
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).unwrap();
    let mut blobs = Vec::new();
    for i in 0..n {
        let idx = (i as u64 * 7919) % count as u64;
        let mut b = vec![0u8; stride];
        f.seek(SeekFrom::Start(idx * stride as u64)).unwrap();
        f.read_exact(&mut b).unwrap();
        blobs.push(b);
    }
    let x: Vec<f32> = (0..l.hidden).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
    let mut y = vec![0.0f32; l.hidden];
    eprintln!("layout {:?}, blob {} B, {} blobs in RAM ({:.0} MiB)", l, stride, n, (n * stride) as f64 / 1048576.0);

    // Scalar reference path (what devdec's fallback runs today), 1 thread.
    {
        let e = weaver_engine::expert::Q4Expert::from_host(&blobs[0], &l);
        weaver_engine::math::set_threads(1);
        let t0 = Instant::now();
        let reps = 8;
        for r in 0..reps {
            let e2 = weaver_engine::expert::Q4Expert::from_host(&blobs[r % n], &l);
            let _ = weaver_engine::moe::expert_mlp_q4_rows(&x, 1, &e2, l.hidden, l.inter);
        }
        let _ = e;
        eprintln!("scalar host path, 1 thread: {:.3} ms/expert", t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
        weaver_engine::math::set_threads(0);
    }

    // Accuracy on real blobs: the AVX2 kernel against the scalar host path.
    {
        let pool = Pool::new(3);
        let mut worst = 0.0f32;
        let mut scale = 0.0f32;
        for j in 0..n.min(16) {
            let e = weaver_engine::expert::Q4Expert::from_host(&blobs[j], &l);
            let want = weaver_engine::moe::expert_mlp_q4_rows(&x, 1, &e, l.hidden, l.inter);
            mlp_sum(&pool, &[(blobs[j].as_slice(), 1.0)], &l, &x, &mut y);
            for (a, b) in y.iter().zip(&want) {
                worst = worst.max((a - b).abs());
                scale = scale.max(b.abs());
            }
        }
        println!("accuracy: max |cpu - scalar| = {worst:.3e} over 16 real experts (max |y| {scale:.3e}, rel {:.2e})", worst / scale.max(1e-30));
    }

    for workers in [0usize, 1, 3, 5, 7, 9, 11] {
        let pool = Pool::new(workers);
        for k in [1usize, 2, 4, 8] {
            let reps = 400 / k;
            // warm the pool
            let pairs: Vec<(&[u8], f32)> = (0..k).map(|j| (blobs[j].as_slice(), 0.1)).collect();
            mlp_sum(&pool, &pairs, &l, &x, &mut y);
            let mut ts = Vec::with_capacity(reps);
            for r in 0..reps {
                let pairs: Vec<(&[u8], f32)> =
                    (0..k).map(|j| (blobs[(r * k + j + 1) % n].as_slice(), 0.1)).collect();
                let t0 = Instant::now();
                mlp_sum(&pool, &pairs, &l, &x, &mut y);
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ts[ts.len() / 2];
            let p90 = ts[ts.len() * 9 / 10];
            println!(
                "threads={:2} experts={} median {:.3} ms ({:.3} ms/expert) p90 {:.3} ms",
                workers + 1,
                k,
                med,
                med / k as f64,
                p90
            );
        }
    }
    std::hint::black_box(&y);
}
