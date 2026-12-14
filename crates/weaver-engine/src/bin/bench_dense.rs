//! Prefill bench for a dense checkpoint held on the card at 4 bits: the load
//! `weaver --model` does for a model too big for RAM (shed on load, 8-bit KV),
//! then one timed prefill of real token ids.
//!
//!     WEAVER_PROF=1 WEAVER_PF_TRACE=1 bench_dense <model dir> <ids file> <n> [logits out]
//!
//! Prints `DENSEPF n=.. ms=.. tok_s=..` and, with `WEAVER_PROF=1`, the device
//! categories the prefill used. The optional fourth argument writes the last
//! position's logits (raw little-endian f32) so two kernels can be compared.

use std::path::Path;
use std::time::Instant;

use weaver_engine::expert::NoExperts;
use weaver_engine::model::Model;

fn default_on(name: &str) {
    if std::env::var_os(name).is_none() {
        std::env::set_var(name, "1");
    }
}

fn main() {
    weaver_engine::memguard::start();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: bench_dense <model dir> <ids file> <n> [logits out]");
        std::process::exit(2);
    }
    let dir = weaver_engine::locate::resolve(&args[0]).expect("resolve model").dir;
    let text = std::fs::read_to_string(&args[1]).expect("read ids");
    let ids: Vec<u32> = text.split_whitespace().map(|t| t.parse().expect("token id")).collect();
    let n: usize = args[2].parse().expect("n");
    assert!(ids.len() >= n, "{} holds {} ids, need {n}", args[1], ids.len());

    default_on("WEAVER_GPU");
    default_on("WEAVER_SHED_ON_LOAD");
    default_on("WEAVER_HOST_BF16");
    default_on("WEAVER_DENSE_Q4");
    if std::env::var_os("WEAVER_KV_WIDTH").is_none() {
        std::env::set_var("WEAVER_KV_WIDTH", "i8");
    }
    if std::env::var_os("WEAVER_CTX").is_none() {
        std::env::set_var("WEAVER_CTX", (n + 64).to_string());
    }
    assert!(weaver_engine::gpu::init(), "no GPU");

    let t0 = Instant::now();
    let loaded = Model::load(Path::new(&dir)).expect("load");
    let mut model = loaded.model;
    let up = model.upload_to_gpu();
    if let Some((path, k)) = model.load_solved_dense_payload(&dir, None).expect("dense payload") {
        eprintln!("dense payload: {k} projections from {}", path.display());
    }
    let (shed, _) = model.shed_dense_to_q4();
    assert!(model.prepare_device_decode(), "device decode did not start");
    let kv = model.reserve_kv_mirrors();
    eprintln!(
        "loaded in {:.1}s: {up} uploaded, {shed} at 4 bits, kv mirror {:.0} MiB, vram {:.0} MiB",
        t0.elapsed().as_secs_f64(),
        kv as f64 / (1u64 << 20) as f64,
        weaver_engine::gpu::resident_bytes() as f64 / (1u64 << 20) as f64
    );

    let mut ex = NoExperts;
    if std::env::var_os("WEAVER_NLL").is_some() {
        // Score the ids themselves: row i's logits predict ids[i + 1]. Every
        // row's logits are kept, so keep n small (1024 rows is ~1 GB).
        let rows = model.forward_all(&ids[..n], &mut ex);
        let (mut nll, mut cnt) = (0.0f64, 0usize);
        for i in 0..n - 1 {
            let l = &rows[i];
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum();
            nll += m + z.ln() - l[ids[i + 1] as usize] as f64;
            cnt += 1;
        }
        println!("NLL n={n} mean_nll={:.6} ppl={:.4}", nll / cnt as f64, (nll / cnt as f64).exp());
        return;
    }
    let t = Instant::now();
    let logits = model.forward(&ids[..n], &mut ex);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("DENSEPF n={n} ms={ms:.0} tok_s={:.1}", n as f64 / (ms / 1e3));
    if let Some(path) = args.get(3) {
        let mut b = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, &b).expect("write logits");
    }
}
