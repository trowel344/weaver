//! Time the Inkling attention kernel on synthetic KV, without a checkpoint.
//!
//!     cargo run --release -p weaver-engine --bin loopedtrans_attn -- [--span 8192] [--reps 20]
//!
//! Geometry is Inkling-2-Mini's: 24 heads, 8 KV heads, head_dim 128, d_rel 16,
//! relative extent 1024. `--window 1024` measures a local layer. `--gap MS`
//! idles the card between calls, the way a token does while it waits on the
//! drive, and shows what the idle clock costs the kernel.

use std::time::Instant;

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = arg(&args, "--reps").map_or(20, |v| v.parse().unwrap());
    let window: usize = arg(&args, "--window").map_or(0, |v| v.parse().unwrap());
    let gap: u64 = arg(&args, "--gap").map_or(0, |v| v.parse().unwrap());
    let q4 = args.iter().any(|a| a == "--q4");
    let spans: Vec<usize> = match arg(&args, "--span") {
        Some(s) => vec![s.parse().unwrap()],
        None => vec![512, 1024, 2048, 4096, 8192, 16384, 32768],
    };
    assert!(weaver_engine::gpu::init(), "no GPU");
    let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 1024usize);
    let kv = kvh * hd;

    // Relative table, dr x ext, as the model's.
    let mut table = vec![0.0f32; dr * ext];
    for (i, v) in table.iter_mut().enumerate() {
        *v = ((i * 2654435761) % 1000) as f32 * 1e-3 - 0.5;
    }
    let tdev = weaver_engine::gpu::alloc(table.len() * 4).expect("table");
    assert!(weaver_engine::gpu::copy_in(tdev, bytemuck_f32(&table)));

    for &span in &spans {
        let cap = if window > 0 { (window + 1024).min(span) } else { span };
        let rows = cap.min(span);
        let half = |k: usize, v: usize| -> Vec<u8> {
            (0..rows * kv).flat_map(|i| weaver_engine::math::f32_to_f16(((i * k + v) % 2001) as f32 * 1e-3 - 1.0).to_le_bytes()).collect()
        };
        let (mut kh, mut vh) = (half(7919, 0), half(6151, 7));
        if q4 {
            kh = pack_q4(&kh);
            vh = pack_q4(&vh);
        }
        let bytes = if q4 { rows * kv / 32 * 18 } else { rows * kv * 2 };
        let kd = weaver_engine::gpu::alloc(bytes).expect("k");
        let vd = weaver_engine::gpu::alloc(bytes).expect("v");
        assert!(weaver_engine::gpu::loop_kv_put(kd, &kh));
        assert!(weaver_engine::gpu::loop_kv_put(vd, &vh));

        let q: Vec<f32> = (0..h * hd).map(|i| ((i * 131) % 97) as f32 * 0.01).collect();
        let r: Vec<f32> = (0..h * dr).map(|i| ((i * 71) % 41) as f32 * 0.01).collect();
        let mut sink = vec![0.0f32; h];
        for (i, s) in sink.iter_mut().enumerate() {
            *s = -((i % 5) as f32);
        }
        let mut ctx = vec![0.0f32; h * hd];
        let geom = [h, kvh, hd, dr, ext, window, cap, rows - 1, 0, q4 as usize];
        let mut best = f64::INFINITY;
        let mut tot = 0.0;
        for _ in 0..reps {
            let t = Instant::now();
            let ok = weaver_engine::gpu::loop_attn(&q, &r, &sink, kd, vd, tdev, 1, geom, (hd as f32).powf(-0.5), &mut ctx);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert!(ok, "rc {}", weaver_engine::gpu::loop_attn_rc());
            best = best.min(ms);
            tot += ms;
            if gap > 0 {
                std::thread::sleep(std::time::Duration::from_millis(gap));
            }
        }
        let mb = (if window > 0 { window.min(rows) } else { rows }) as f64 * (if q4 { 576.0 } else { 2048.0 }) * 2.0 / 1e6;
        println!("span {span:6} cap {cap:6} window {window:4}: best {best:7.3} ms, mean {:7.3} ms, {:.0} GB/s at best, ctx[0..3] {:?}", tot / reps as f64, mb / best, &ctx[..3]);
        weaver_engine::gpu::free_ptr(kd);
        weaver_engine::gpu::free_ptr(vd);
    }
    weaver_engine::gpu::free_ptr(tdev);
}

fn bytemuck_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// f16 rows (little-endian bytes) to the engine's 4-bit blocks (a head's 4 blocks of 32 values are 4 x 16 nibble bytes, then the 4 f16 scales).
fn pack_q4(b: &[u8]) -> Vec<u8> {
    let x: Vec<f32> = b.chunks_exact(2).map(|c| weaver_engine::math::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    let mut scales: Vec<u8> = Vec::new();
    for blk in x.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 7.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let q = |v: f32| ((v * inv).round() as i32).clamp(-8, 7) + 8;
        for j in 0..16 {
            out.push((q(blk[2 * j]) | (q(blk[2 * j + 1]) << 4)) as u8);
        }
        scales.extend_from_slice(&weaver_engine::math::f32_to_f16(d).to_le_bytes());
        if scales.len() == 8 {
            out.append(&mut scales);
        }
    }
    out
}
