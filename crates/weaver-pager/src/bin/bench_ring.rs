//! bench-ring: serial vs stage-decoupled, on a real container on this drive.
//!
//! Usage:
//! ```text
//! bench-ring [dir] [size_gib] [blob_kib] [threads] [queue] [seq|shuffle]
//! ```
//!
//! Defaults: target/bench, 4 GiB, 2048 KiB blobs, 8 threads, 2 slots, shuffle.
//!
//! `shuffle` is the honest default: real expert paging is a random walk, and a
//! round-robin sweep over the container measures the sequential best case that
//! no MoE ever exhibits.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use weaver_pager::ring::{self, Stats};
use weaver_pager::sink::SinkKind;
use weaver_pager::store::Container;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().cloned().unwrap_or_else(|| "target/bench".into()));
    let size_gib: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let blob_kib: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let queue: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
    let do_shuffle = args.get(5).map(|s| s != "seq").unwrap_or(true);

    std::fs::create_dir_all(&dir).expect("create bench dir");
    let blob_bytes = blob_kib * 1024;
    let path = dir.join(format!("container-{size_gib}g-{blob_kib}k.bin"));

    let store = Arc::new(load_or_make(&path, size_gib, blob_bytes));
    let total_gib = store.blob_count() as f64 * blob_bytes as f64 / 1.073_741_824e9;
    println!(
        "container: {} blobs x {} KiB = {:.2} GiB  ({} order={})",
        store.blob_count(),
        blob_kib,
        total_gib,
        path.display(),
        if do_shuffle { "shuffle" } else { "seq" }
    );
    println!(
        "drive reference: 3.2 GB/s sustained random (6.2 only on freshly written data --\n\
         benchmark an AGED container, see DESIGN.md 10.1)\n"
    );

    let order = build_order(store.blob_count(), do_shuffle);

    println!(
        "{:<38} {:>8} {:>11} {:>10}",
        "mode", "GB/s", "blobs/s", "vs serial"
    );
    println!("{}", "-".repeat(70));

    let serial = ring::run_serial(
        Arc::clone(&store),
        SinkKind::Copy,
        threads,
        Arc::clone(&order),
    );
    print_row("serial  (read->copy inline)", &serial, serial.gbs());

    let pipelined = ring::run_pipelined(
        Arc::clone(&store),
        SinkKind::Copy,
        threads,
        queue,
        Arc::clone(&order),
    );
    print_row(
        &format!("decoupled ({} slots/thread)", queue),
        &pipelined,
        serial.gbs(),
    );

    println!();
    let serial_d = ring::run_serial(
        Arc::clone(&store),
        SinkKind::Discard,
        threads,
        Arc::clone(&order),
    );
    print_row("serial  (storage only)", &serial_d, serial_d.gbs());
    let pipe_d = ring::run_pipelined(
        Arc::clone(&store),
        SinkKind::Discard,
        threads,
        queue,
        Arc::clone(&order),
    );
    print_row("decoupled (storage only)", &pipe_d, serial_d.gbs());

    println!(
        "\nstaging ring: {} MiB of host memory for {} slots",
        ring::ring_bytes(&store, threads, queue) / (1 << 20),
        threads * queue
    );
}

/// Deterministic Fisher-Yates so runs are comparable.
fn build_order(n: u32, shuffle: bool) -> Arc<Vec<u32>> {
    let mut v: Vec<u32> = (0..n).collect();
    if shuffle {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in (1..v.len()).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let j = (s % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
    Arc::new(v)
}

fn load_or_make(path: &Path, size_gib: u64, blob_bytes: usize) -> Container {
    let want = size_gib << 30;
    let reuse = std::fs::metadata(path)
        .map(|m| m.len() >= want)
        .unwrap_or(false);
    if reuse {
        println!("reusing existing container");
        Container::open(path, blob_bytes).expect("open container")
    } else {
        println!("writing {} GiB test container (O_DIRECT)...", size_gib);
        Container::create_synthetic(path, want, blob_bytes).expect("create container")
    }
}

fn print_row(label: &str, s: &Stats, base_gbs: f64) {
    println!(
        "{:<38} {:>8.2} {:>11.0} {:>9.2}x",
        label,
        s.gbs(),
        s.blobs_per_s(),
        s.gbs() / base_gbs
    );
}
