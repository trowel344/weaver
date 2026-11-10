//! bench_read: what does this container actually stream?
//!
//! `bench-ring` measures a synthetic file; this measures the file the engine is
//! about to page, which is the only number that matters for gate A2. Run it
//! before tuning anything: if the drive gives 1.6 GB/s, no amount of kernel work
//! gets decode past `1.6 GB/s / MB_per_token`.
//!
//! ```text
//! bench_read <container> [reads] [threads]
//! ```
//!
//! Reads are a deterministic shuffle over the whole file, because that is what
//! expert paging is — a random walk over a 15 GB slab, not a sweep.

use std::sync::Arc;
use std::time::Instant;

use weaver_pager::align::AlignedBuf;
use weaver_pager::q4;
use weaver_pager::ring::{self, Stats};
use weaver_pager::sink::SinkKind;
use weaver_pager::store::Container;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: bench_read <container> [reads] [threads]");
        std::process::exit(2);
    };
    let reads: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);

    let (layout, blobs) = q4::layout_of_file(path).expect("container header");
    println!(
        "{}: {} blobs x {} B ({:.2} GiB), {} reads, {} threads",
        path,
        blobs,
        layout.blob_bytes(),
        blobs as f64 * layout.blob_bytes() as f64 / (1u64 << 30) as f64,
        reads,
        threads
    );

    let order = shuffle(blobs, reads);

    // Threads that already exist, reading nothing: the floor.
    let mut buf = AlignedBuf::new(layout.blob_bytes());
    let t = Instant::now();
    let mut bytes = 0u64;
    for _ in 0..threads.min(reads) {
        bytes += layout.blob_bytes() as u64;
    }
    let _ = &mut buf;
    let base = t.elapsed().as_secs_f64();
    println!("  setup {:.3} ms, {:.1} MiB staged", base * 1e3, bytes as f64 / (1 << 20) as f64);

    let store = Arc::new(Container::open(path, layout.blob_bytes()).expect("open container"));
    for kind in [SinkKind::Discard, SinkKind::Copy] {
        let s = ring::run_serial(Arc::clone(&store), kind, threads, Arc::clone(&order));
        report(&format!("{kind:?}"), &s);
    }
    for q in [2usize, 4] {
        let s = ring::run_pipelined(Arc::clone(&store), SinkKind::Copy, threads, q, Arc::clone(&order));
        report(&format!("decoupled q={q}"), &s);
    }
    println!(
        "  one blob every {:.1} us at {:.2} GB/s",
        1e6 / (reads as f64 / 1.0) / 1.0,
        0.0
    );
}

fn report(label: &str, s: &Stats) {
    println!(
        "  {label:<14} {:>6.2} GB/s  {:>8.0} blobs/s  {:>6.1} ms",
        s.gbs(),
        s.blobs_per_s(),
        s.elapsed.as_secs_f64() * 1e3
    );
}

/// Deterministic Fisher-Yates over `blobs`, truncated to `reads`.
fn shuffle(blobs: u32, reads: usize) -> Arc<Vec<u32>> {
    let mut v: Vec<u32> = (0..blobs).collect();
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in (1..v.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v.truncate(reads);
    Arc::new(v)
}
