//! read-lat: random 1.6 MiB reads on a real container, O_DIRECT vs buffered.
//! usage: read_lat <container> <blob_bytes> [n=200]
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = PathBuf::from(args.get(1).expect("usage: read_lat <container> <blob_bytes> [n]"));
    let blob: usize = args.get(2).expect("blob_bytes").parse().unwrap();
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    for odirect in [true, false] {
        if odirect {
            std::env::set_var("WEAVER_ODIRECT", "1");
        } else {
            std::env::set_var("WEAVER_ODIRECT", "0");
        }
        let c = weaver_pager::store::Container::open(&path, blob).expect("open");
        let mut buf = weaver_pager::align::AlignedBuf::new(blob);
        let mut seed = 0x12345678u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040883567);
            (seed >> 33) as u32
        };
        let nb = c.blob_count();
        // warmup
        for _ in 0..10 {
            c.read_blob(rnd() % nb, &mut buf).unwrap();
        }
        let t = Instant::now();
        for _ in 0..n {
            c.read_blob(rnd() % nb, &mut buf).unwrap();
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        println!(
            "{}: {:.3} ms/read = {:.2} GB/s",
            if odirect { "o_direct" } else { "buffered" },
            ms,
            blob as f64 / ms / 1e6
        );
    }
}
