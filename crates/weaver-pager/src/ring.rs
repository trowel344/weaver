//! The slot ring, and the baseline it is compared against.
//!
//! The bench here corrected an earlier assumption (DESIGN.md §10.2): the
//! harmonic-mean loss of a serialized `read → copy` chain only shows up when the
//! *number of in-flight requests* is the binding constraint. With enough
//! independent threads, the copy already overlaps across threads and the ring
//! buys ~1%. Its real value is structural: the decode loop never blocks on
//! storage, and a fixed reader pool can saturate the drive without one OS thread
//! per expert miss.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::align::AlignedBuf;
use crate::sink::{Sink, SinkKind};
use crate::store::Container;

/// A slot in flight: the buffer plus which blob it currently holds.
pub struct Job {
    pub buf: AlignedBuf,
    pub idx: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub blobs: u64,
    pub bytes: u64,
    pub elapsed: Duration,
    pub slots: usize,
    pub threads: usize,
}

impl Stats {
    pub fn gbs(&self) -> f64 {
        self.bytes as f64 / self.elapsed.as_secs_f64() / 1e9
    }

    pub fn blobs_per_s(&self) -> f64 {
        self.blobs as f64 / self.elapsed.as_secs_f64()
    }
}

/// Naive baseline: each thread reads a blob and consumes it inline.
///
/// This is what an engine does when the pager is a blocking function call inside
/// the decode loop. Same thread count as the pipelined variant, so the
/// comparison isolates structure rather than parallelism.
///
/// `order` is the access sequence (blob indices). Pass a shuffle for realistic
/// expert paging; pass `0..n` to see the sequential best case.
pub fn run_serial(
    store: Arc<Container>,
    kind: SinkKind,
    threads: usize,
    order: Arc<Vec<u32>>,
) -> Stats {
    assert!(threads > 0, "need at least one thread");
    let blob_bytes = store.blob_bytes();
    let done = Arc::new(AtomicU64::new(0));
    let start = Instant::now();

    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let store = Arc::clone(&store);
        let done = Arc::clone(&done);
        let order = Arc::clone(&order);
        handles.push(thread::spawn(move || {
            let mut sink = kind.make(blob_bytes);
            let mut buf = AlignedBuf::new(blob_bytes);
            let mut p = t;
            while p < order.len() {
                let idx = order[p];
                if store.read_blob(idx, &mut buf).is_err() {
                    return;
                }
                sink.consume(&buf, blob_bytes);
                done.fetch_add(1, Ordering::Relaxed);
                p += threads;
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }

    let blobs = done.load(Ordering::Relaxed);
    Stats {
        blobs,
        bytes: blobs * blob_bytes as u64,
        elapsed: start.elapsed(),
        slots: threads,
        threads,
    }
}

/// Stage-decoupled ring.
///
/// Per thread pair: a reader takes a free slot, fills it with a `pread`, and
/// pushes it to a bounded "full" queue; an independent consumer pops from that
/// queue, consumes (copy / DMA / GEMM), and returns the slot. `queue` slots per
/// pair is the in-flight depth of that pair, so total depth is `threads * queue`.
///
/// Use this when the consumer is slow or bursty (a GPU kernel), or when you
/// cannot afford N blocked reader threads. Do not expect it to beat a plain
/// thread pool at saturating the drive — measured §10.2.
pub fn run_pipelined(
    store: Arc<Container>,
    kind: SinkKind,
    threads: usize,
    queue: usize,
    order: Arc<Vec<u32>>,
) -> Stats {
    assert!(threads > 0, "need at least one reader");
    assert!(queue > 0, "need at least one slot per reader");

    let blob_bytes = store.blob_bytes();
    let done = Arc::new(AtomicU64::new(0));
    let start = Instant::now();

    let mut handles = Vec::with_capacity(threads * 2);
    for t in 0..threads {
        let (full_tx, full_rx) = sync_channel::<Job>(queue);
        let (free_tx, free_rx) = sync_channel::<Job>(queue);

        // Prefill the free pool: the staging ring is sized in slots, not bytes.
        for _ in 0..queue {
            let job = Job {
                buf: AlignedBuf::new(blob_bytes),
                idx: 0,
            };
            if free_tx.send(job).is_err() {
                break;
            }
        }

        // Reader stage: blocks on disk, never on the consumer while a slot is free.
        let store_r = Arc::clone(&store);
        let order_r = Arc::clone(&order);
        handles.push(thread::spawn(move || {
            let mut p = t;
            while p < order_r.len() {
                let idx = order_r[p];
                let mut job = match free_rx.recv() {
                    Ok(j) => j,
                    Err(_) => return, // consumer gone
                };
                job.idx = idx;
                if store_r.read_blob(idx, &mut job.buf).is_err() {
                    return; // drops full_tx -> consumer exits
                }
                if full_tx.send(job).is_err() {
                    return;
                }
                p += threads;
            }
        }));

        // Consumer stage: owns its sink, returns slots.
        let done_c = Arc::clone(&done);
        handles.push(thread::spawn(move || {
            let mut sink = kind.make(blob_bytes);
            drain_full(full_rx, free_tx, sink.as_mut(), blob_bytes, &done_c);
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let blobs = done.load(Ordering::Relaxed);
    Stats {
        blobs,
        bytes: blobs * blob_bytes as u64,
        elapsed: start.elapsed(),
        slots: threads * queue,
        threads,
    }
}

/// Consumer stage: drain the "full" queue into the sink, handing slots back
/// to the "free" pool.
///
/// The hand-back (`free_tx.send`) fails as soon as the producer is gone, and
/// the producer is gone exactly once it has handed over its last job — which
/// is *before* the consumer has necessarily drained the queue. So a failed
/// hand-back must not stop the consumer: stopping there strands whatever is
/// still buffered in the full queue, and those blobs are never consumed. The
/// ring would then silently under-report the work it did, and the caller would
/// treat the missing experts as a short read.
///
/// The loop therefore ends only when the producer's sender is dropped *and*
/// the queue is empty, i.e. when every blob the producer handed over has been
/// consumed. The slots that cannot be handed back are dropped with the queue,
/// which is harmless: they are simply not recycled.
///
/// This cannot block indefinitely. The pool, the queue and the producer's hand
/// hold a fixed number of slots, so the consumer can only block on a full pool
/// while the producer is alive to drain it, and the producer can only block on
/// a full queue while the consumer is alive to drain it.
fn drain_full(
    full_rx: Receiver<Job>,
    free_tx: SyncSender<Job>,
    sink: &mut dyn Sink,
    blob_bytes: usize,
    done: &AtomicU64,
) {
    while let Ok(job) = full_rx.recv() {
        sink.consume(&job.buf, blob_bytes);
        done.fetch_add(1, Ordering::Relaxed);
        // A failed hand-back means the producer is gone. Keep draining.
        let _ = free_tx.send(job);
    }
}

/// Host memory the ring holds, which is RAM the expert cache cannot use.
pub fn ring_bytes(store: &Container, threads: usize, queue: usize) -> usize {
    store.blob_bytes() * threads * queue
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::SinkKind;

    /// The consumer must not abandon the queue when the producer is gone.
    ///
    /// This is the termination condition of the ring, exercised without any
    /// timing: the producer hands over three jobs, then dies (it drops both the
    /// full queue's sender and the free pool's receiver). The consumer's
    /// hand-back therefore fails on the very first job it tries to return.
    ///
    /// A consumer that stops there consumes 1 of 3 jobs and silently drops the
    /// other two; the ring then reports fewer blobs than it was asked for.
    /// The correct behaviour is to drain the queue to the end — 3 of 3.
    #[test]
    fn consumer_drains_the_queue_after_the_producer_exits() {
        const N: u32 = 3;
        let (full_tx, full_rx) = sync_channel::<Job>(N as usize);
        let (free_tx, free_rx) = sync_channel::<Job>(N as usize);

        // The pool starts with one slot per queue entry, as in `run_pipelined`.
        for idx in 0..N {
            free_tx
                .send(Job {
                    buf: AlignedBuf::new(4096),
                    idx,
                })
                .unwrap();
        }

        // The producer takes every slot, fills it and pushes it, then exits.
        for idx in 0..N {
            let mut job = free_rx.recv().unwrap();
            job.idx = idx;
            full_tx.send(job).unwrap();
        }
        drop(full_tx);
        drop(free_rx);

        let done = AtomicU64::new(0);
        let mut sink = SinkKind::Discard.make(4096);
        drain_full(full_rx, free_tx, sink.as_mut(), 4096, &done);

        assert_eq!(
            done.load(Ordering::Relaxed),
            N as u64,
            "jobs still queued when the producer exited were stranded"
        );
    }
}
