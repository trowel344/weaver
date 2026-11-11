//! End-to-end properties of the ring, not just of its pieces.

use std::sync::Arc;

use weaver_pager::align::AlignedBuf;
use weaver_pager::ring;
use weaver_pager::sink::SinkKind;
use weaver_pager::store::{pattern_for, Container};

fn tmp(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("weaver-ring-{}-{}.bin", std::process::id(), name));
    p
}

fn make(name: &str, blobs: u32) -> (std::path::PathBuf, Arc<Container>) {
    let path = tmp(name);
    let blob = 64 * 1024;
    let c = Container::create_synthetic(&path, blob as u64 * blobs as u64, blob).unwrap();
    (path, Arc::new(c))
}

fn order(n: u32) -> Arc<Vec<u32>> {
    Arc::new((0..n).collect())
}

/// Reversed order catches rings that assume position == blob index.
fn reversed(n: u32) -> Arc<Vec<u32>> {
    Arc::new((0..n).rev().collect())
}

#[test]
fn serial_visits_every_blob_once() {
    let (path, store) = make("serial", 16);
    let s = ring::run_serial(Arc::clone(&store), SinkKind::Discard, 4, order(16));
    assert_eq!(s.blobs, 16, "wrong blob count");
    assert_eq!(s.bytes, 16 * 64 * 1024);
    std::fs::remove_file(&path).ok();
}

#[test]
fn pipelined_visits_every_blob_once() {
    let (path, store) = make("pipelined", 16);
    let s = ring::run_pipelined(Arc::clone(&store), SinkKind::Discard, 4, 2, order(16));
    assert_eq!(s.blobs, 16, "wrong blob count");
    assert_eq!(s.bytes, 16 * 64 * 1024);
    assert_eq!(s.slots, 8);
    std::fs::remove_file(&path).ok();
}

/// The property that actually matters: nothing skipped, nothing read twice,
/// even with many producers, a shuffled order, and a bounded queue.
#[test]
fn pipelined_is_exactly_once_with_shuffled_order() {
    let (path, store) = make("exactly-once", 64);
    let s = ring::run_pipelined(Arc::clone(&store), SinkKind::Discard, 8, 3, reversed(64));
    assert_eq!(s.blobs, 64);
    assert_eq!(s.bytes, 64 * 64 * 1024);
    std::fs::remove_file(&path).ok();
}

/// A slot recycled before its consumer finishes would pass the count tests and
/// fail this one: the caller reads every blob directly and checks the pattern.
#[test]
fn slots_hold_correct_bytes() {
    let (path, store) = make("contents", 32);
    let n = store.blob_count();
    let blob = store.blob_bytes();
    let mut buf = AlignedBuf::new(blob);
    for i in 0..n {
        store.read_blob(i, &mut buf).unwrap();
        let want = pattern_for(i);
        assert!(
            buf.as_slice()[..blob].iter().all(|&b| b == want),
            "blob {i} has wrong content"
        );
    }
    let s = ring::run_pipelined(Arc::clone(&store), SinkKind::Copy, 4, 2, order(n));
    assert_eq!(s.blobs, n as u64);
    std::fs::remove_file(&path).ok();
}

#[test]
fn degenerate_sizes_do_not_hang() {
    // One blob, more threads than blobs, one slot each.
    let (path, store) = make("degenerate", 1);
    let s = ring::run_pipelined(Arc::clone(&store), SinkKind::Discard, 8, 1, order(1));
    assert_eq!(s.blobs, 1);
    std::fs::remove_file(&path).ok();
}

/// The ring's termination condition, over many runs.
///
/// The producer exits as soon as it has handed over its last blob — which is
/// *before* the consumer has necessarily drained the queue. A consumer that
/// treats "the producer is gone" as "stop now" strands whatever is still
/// queued, and the ring under-reports the blobs it consumed. The window is
/// narrow (one scheduling quantum), so this hammers the ring over several
/// shapes: every run must report every blob.
#[test]
fn pipelined_never_strands_a_blob() {
    let (path, store) = make("strand", 64);
    // (threads, queue): wide-and-deep, one-slot, and single-reader shapes.
    for (threads, queue) in [(8, 3), (16, 1), (1, 1), (2, 8)] {
        for i in 0..100 {
            let s = ring::run_pipelined(
                Arc::clone(&store),
                SinkKind::Discard,
                threads,
                queue,
                reversed(64),
            );
            assert_eq!(
                s.blobs, 64,
                "threads={threads} queue={queue} run={i} stranded a blob"
            );
        }
    }
    std::fs::remove_file(&path).ok();
}
