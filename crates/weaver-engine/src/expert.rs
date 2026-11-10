//! Where an expert's weights come from.
//!
//! The engine never touches a file for expert weights directly; it asks an
//! [`ExpertSource`]. That is what lets the same forward pass run against
//! resident weights (correctness) or an `O_DIRECT` container with a slot cache
//! (the actual product), and what makes the parity test in `tests/parity.rs`
//! meaningful.
//!
//! Packed layout per expert: `gate[inter*hidden] ++ up[inter*hidden] ++
//! down[hidden*inter]`, row-major, f32. One blob per expert, so a miss is one
//! `pread` of a known size (DESIGN.md M1).

use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::thread;

use weaver_pager::align::AlignedBuf;
use weaver_pager::q4::{self, Layout};
use weaver_pager::store::Container;

use crate::gpu;
use crate::predict::Transition;

/// Bytes of actual payload per expert.
pub fn packed_bytes(hidden: usize, inter: usize) -> usize {
    (3 * hidden * inter) * 4
}

/// Blob stride: the payload rounded up to the device block size.
///
/// `O_DIRECT` refuses non-block-aligned I/O. Real expert payloads are already
/// 512-aligned (34.6 MB for DeepSeek-V2-Lite), so this only pads tiny test
/// checkpoints — but padding is the correct container rule either way.
pub fn blob_bytes(hidden: usize, inter: usize) -> usize {
    (packed_bytes(hidden, inter) + 511) & !511
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagingStats {
    /// Served from the VRAM cache.
    pub hits: u64,
    /// Served from the host-RAM tier: a device copy, not a drive read.
    pub ram_hits: u64,
    /// **Drive reads.** Not "VRAM misses" — a blob found in RAM is a `ram_hit`.
    pub misses: u64,
    pub bytes_read: u64,
    /// Time the engine spent blocked on a read, in nanoseconds. The rest of a
    /// token is compute; without this split, "slow" has no meaning.
    pub wait_ns: u64,
    /// Blobs read speculatively for the layer after the one that asked for them.
    pub prefetch_issued: u64,
    /// Speculative blobs the model then actually wanted: the oracle's own hit
    /// rate, which is the number that decides whether the guess is worth bytes.
    pub prefetch_used: u64,
    /// Speculative bytes overwritten without ever being used. This is the cost
    /// side of the trade and `GOALS.md` V2-B requires it reported per token.
    pub prefetch_wasted_bytes: u64,
}

impl PagingStats {
    pub fn accesses(&self) -> u64 {
        self.hits + self.ram_hits + self.misses
    }

    /// Share served without touching the drive. This is the number the gate
    /// means: at batch 1, bytes off the drive *are* the token rate.
    pub fn cache_hit_rate(&self) -> f64 {
        if self.accesses() == 0 {
            0.0
        } else {
            (self.hits + self.ram_hits) as f64 / self.accesses() as f64
        }
    }

    /// Share served from VRAM alone (the single-tier number).
    pub fn hit_rate(&self) -> f64 {
        if self.accesses() == 0 {
            0.0
        } else {
            self.hits as f64 / self.accesses() as f64
        }
    }
}

/// One expert's weights, in whichever form its source holds them.
///
/// f32 is the reference (resident source, tests, the CPU path); 4-bit is the
/// product. The MoE dispatcher branches once per expert, not per weight.
pub enum ExpertWeights<'a> {
    F32(&'a [f32]),
    Q4(Q4Expert<'a>),
}

impl<'a> ExpertWeights<'a> {
    pub fn is_q4(&self) -> bool {
        matches!(self, Self::Q4(_))
    }
}

/// One projection of one expert at 4 bits.
///
/// `Dev` carries device addresses inside a pager slot, so a resident expert is
/// never copied back to the host to be used — that round trip is exactly what the
/// pager exists to avoid.
pub enum Q4Mat<'a> {
    Host { q: &'a [u8], s: &'a [f32] },
    Dev { q: u64, s: u64 },
}

pub struct Q4Expert<'a> {
    pub layout: Layout,
    pub gate: Q4Mat<'a>,
    pub up: Q4Mat<'a>,
    pub down: Q4Mat<'a>,
}

impl<'a> Q4Expert<'a> {
    /// View a blob held in host memory (`layout.blob_bytes()` long).
    pub fn from_host(blob: &'a [u8], layout: &Layout) -> Self {
        let v = q4::view(blob, layout);
        Self {
            layout: *layout,
            gate: Q4Mat::Host {
                q: v.gate_q,
                s: v.gate_s,
            },
            up: Q4Mat::Host {
                q: v.up_q,
                s: v.up_s,
            },
            down: Q4Mat::Host {
                q: v.down_q,
                s: v.down_s,
            },
        }
    }

    /// View a blob that lives in a device slot starting at `base`.
    pub fn from_dev(base: u64, layout: &Layout) -> Self {
        let at = |off: usize| base + off as u64;
        Self {
            layout: *layout,
            gate: Q4Mat::Dev {
                q: at(layout.gate_q()),
                s: at(layout.gate_s()),
            },
            up: Q4Mat::Dev {
                q: at(layout.up_q()),
                s: at(layout.up_s()),
            },
            down: Q4Mat::Dev {
                q: at(layout.down_q()),
                s: at(layout.down_s()),
            },
        }
    }
}

pub trait ExpertSource {
    fn hidden(&self) -> usize;
    fn inter(&self) -> usize;

    /// Packed weights for `(layer, expert)`. The slice is valid until the next
    /// call, which is enough because the dispatcher consumes it immediately.
    fn weights(&mut self, layer: usize, expert: usize) -> &[f32];

    /// Same expert, in whatever form the source stores it. Defaults to f32, so
    /// only the 4-bit pager overrides this.
    fn expert(&mut self, layer: usize, expert: usize) -> ExpertWeights<'_> {
        ExpertWeights::F32(self.weights(layer, expert))
    }

    /// Announce every expert the coming layer will ask for, before the first ask.
    ///
    /// A miss costs a 2.4 MB read; issuing all of a layer's misses at once is
    /// what turns N sequential stalls into one overlapped batch. Default: no-op.
    fn begin_layer(&mut self, _layer: usize, _experts: &[u32]) {}

    /// Hand back the next expert whose weights are ready, blocking only when none
    /// are.
    ///
    /// The expert accumulation is order-independent (`out += w_e * expert_e(x)`),
    /// so a source that pages can return them in *arrival* order and let compute
    /// overlap the remaining reads instead of waiting for expert 0, then 1, then 2
    /// in index order. Sources that hold everything return any order.
    fn next_ready(&mut self, _layer: usize, pending: &mut Vec<u32>) -> Option<u32> {
        pending.pop()
    }

    fn stats(&self) -> PagingStats {
        PagingStats::default()
    }

    /// Compute a whole layer's experts against one input row, in as few launches
    /// as the source can manage. `ys[e * hidden .. (e + 1) * hidden]` receives
    /// expert `ids[e]`'s output.
    ///
    /// Decode has one row and `top_k` experts, and every expert costs a launch and
    /// a stream sync; batching the *experts* turns 2 x top_k of those into 2. The
    /// default is `false` (call `expert()` per id), so a source holding f32
    /// weights, and every CPU build, is unaffected.
    fn expert_mlp_batch(
        &mut self,
        _layer: usize,
        _ids: &[u32],
        _x: &[f32],
        _hidden: usize,
        _inter: usize,
        _ys: &mut [f32],
    ) -> bool {
        false
    }
}

/// Placeholder for dense models, which have no expert weights at all.
pub struct NoExperts;

impl ExpertSource for NoExperts {
    fn hidden(&self) -> usize {
        0
    }

    fn inter(&self) -> usize {
        0
    }

    fn weights(&mut self, _layer: usize, _expert: usize) -> &[f32] {
        &[]
    }
}

/// All experts in RAM. The oracle.
pub struct ResidentExperts {
    hidden: usize,
    inter: usize,
    n_experts: usize,
    layers: Vec<Vec<f32>>,
}

impl ResidentExperts {
    pub fn new(hidden: usize, inter: usize, n_experts: usize, layers: Vec<Vec<f32>>) -> Self {
        let need = n_experts * packed_bytes(hidden, inter) / 4;
        for (l, d) in layers.iter().enumerate() {
            assert_eq!(d.len(), need, "layer {l} expert data size");
        }
        Self {
            hidden,
            inter,
            n_experts,
            layers,
        }
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layer_data(&self, layer: usize) -> &[f32] {
        &self.layers[layer]
    }
}

impl ExpertSource for ResidentExperts {
    fn hidden(&self) -> usize {
        self.hidden
    }

    fn inter(&self) -> usize {
        self.inter
    }

    fn weights(&mut self, layer: usize, expert: usize) -> &[f32] {
        let n = 3 * self.hidden * self.inter;
        let base = expert * n;
        &self.layers[layer][base..base + n]
    }
}

/// Experts on disk, `cap` of them in RAM at a time, LRU-evicted.
///
/// This is the pager as the engine uses it: every distinct `(layer, expert)`
/// touched by a forward pass costs at most one blob read, no matter how many
/// tokens route to it — the grouped dispatch asks once and reuses the slice for
/// every slot.
pub struct PagedExperts {
    container: Container,
    hidden: usize,
    inter: usize,
    n_experts: usize,
    cap: usize,
    slots: Vec<AlignedBuf>,
    /// `(layer, expert, last_used)` per slot; `None` while empty.
    resident: Vec<Option<(usize, usize, u64)>>,
    tick: u64,
    stats: PagingStats,
}

impl PagedExperts {
    pub fn new(container: Container, hidden: usize, inter: usize, n_experts: usize, cap: usize) -> Self {
        assert!(cap > 0, "need at least one slot");
        let blob = blob_bytes(hidden, inter);
        assert_eq!(
            container.blob_bytes(),
            blob,
            "container blob stride {} != packed expert size {blob}",
            container.blob_bytes()
        );
        let slots = (0..cap).map(|_| AlignedBuf::new(blob)).collect();
        Self {
            container,
            hidden,
            inter,
            n_experts,
            cap,
            slots,
            resident: vec![None; cap],
            tick: 0,
            stats: PagingStats::default(),
        }
    }

    pub fn blob_index(&self, layer: usize, expert: usize) -> u32 {
        (layer * self.n_experts + expert) as u32
    }

    pub fn cap(&self) -> usize {
        self.cap
    }
}

impl ExpertSource for PagedExperts {
    fn hidden(&self) -> usize {
        self.hidden
    }

    fn inter(&self) -> usize {
        self.inter
    }

    fn weights(&mut self, layer: usize, expert: usize) -> &[f32] {
        self.tick += 1;
        let tick = self.tick;
        if let Some(slot) = self
            .resident
            .iter()
            .position(|r| matches!(r, Some((l, e, _)) if *l == layer && *e == expert))
        {
            self.resident[slot] = Some((layer, expert, tick));
            self.stats.hits += 1;
            let n = 3 * self.hidden * self.inter;
            return self.slots[slot].as_f32_slice(n);
        }

        // Miss: evict the least recently used slot, or take an empty one.
        let slot = self
            .resident
            .iter()
            .position(|r| r.is_none())
            .unwrap_or_else(|| {
                self.resident
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, r)| r.map(|(_, _, t)| t).unwrap_or(0))
                    .map(|(i, _)| i)
                    .expect("at least one slot")
            });
        let idx = self.blob_index(layer, expert);
        let n = 3 * self.hidden * self.inter;
        let bytes = self.container.read_blob(idx, &mut self.slots[slot]).unwrap_or_else(|e| {
            panic!("read expert blob {idx} (layer {layer} expert {expert}): {e}")
        });
        self.resident[slot] = Some((layer, expert, tick));
        self.stats.misses += 1;
        self.stats.bytes_read += bytes as u64;
        self.slots[slot].as_f32_slice(n)
    }

    fn stats(&self) -> PagingStats {
        self.stats
    }
}

/// Serialize resident experts into an `O_DIRECT` container, one blob per
/// `(layer, expert)`, in the order `PagedExperts::blob_index` expects.
pub fn write_container(
    path: impl AsRef<Path>,
    src: &ResidentExperts,
) -> io::Result<Container> {
    let blob = blob_bytes(src.hidden, src.inter);
    let n_layers = src.n_layers();
    let n_experts = src.n_experts();
    let f32_per_blob = packed_bytes(src.hidden, src.inter) / 4;
    // `write_packed` zeroes the slot first, so the padding stays zero.
    Container::write_packed(path.as_ref(), blob, (n_layers * n_experts) as u32, |idx, dst| {
        let (layer, expert) = (idx as usize / n_experts, idx as usize % n_experts);
        let base = expert * f32_per_blob;
        let vals = &src.layer_data(layer)[base..base + f32_per_blob];
        for (i, v) in vals.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    })
}

// --- 4-bit paging -----------------------------------------------------------

/// One expert read in flight: where it will land, and whether it has landed.
pub struct Pending {
    slot: usize,
    ready: bool,
    /// RAM slot to release when the bytes arrive: the slot being filled, or the
    /// one being copied out of. Released before the expert is consumed, because
    /// after the copy lands the RAM copy is redundant.
    ram: Option<usize>,
}

/// Work for a reader thread.
///
/// A promotion and a read both end in the same place — `blob` bytes of VRAM — so
/// the difference belongs here rather than in two paths through the cache.
enum Job {
    /// Read `idx` off the drive, keep a copy in RAM at `ram` when non-zero, and
    /// copy into VRAM at `dst`.
    Disk { idx: u32, ram: u64, dst: u64 },
    /// Copy an already-resident RAM blob at `src` into VRAM at `dst`.
    Promote { idx: u32, src: u64, dst: u64 },
}

/// Host-RAM tier between the drive and the VRAM cache.
///
/// The reason it exists: the 90% working set is ~11 GB at 4 bits, no 8 GiB GPU
/// holds it, and this box has RAM spare. A blob that lands here survives eviction
/// from VRAM, so a re-request promotes at a tenth of the latency instead of going
/// back to the drive.
struct RamTier {
    /// One allocation; slot `i` starts at `i * blob`.
    arena: AlignedBuf,
    blob: usize,
    /// `(layer, expert, last_tick)`; `None` while empty.
    resident: Vec<Option<(usize, usize, u64)>>,
    /// Bytes in flight: being filled by a reader, or being copied to VRAM. Must
    /// never be chosen as a victim, or a blob would be overwritten mid-copy.
    busy: Vec<bool>,
}

impl RamTier {
    fn new(blob: usize, capacity: usize) -> Self {
        Self {
            arena: AlignedBuf::new(blob * capacity),
            blob,
            resident: vec![None; capacity],
            busy: vec![false; capacity],
        }
    }

    fn cap(&self) -> usize {
        self.resident.len()
    }

    fn bytes(&self) -> usize {
        self.arena.len()
    }

    fn addr(&self, slot: usize) -> u64 {
        self.arena.as_ptr() as u64 + (slot * self.blob) as u64
    }

    fn find(&self, layer: usize, expert: usize) -> Option<usize> {
        self.resident
            .iter()
            .position(|r| matches!(r, Some((l, e, _)) if *l == layer && *e == expert))
    }

    fn touch(&mut self, slot: usize, tick: u64) {
        if let Some(r) = self.resident[slot].as_mut() {
            r.2 = tick;
        }
    }

    /// Claim a slot for `(layer, expert)`: an empty one, else the least recently
    /// used. `None` when every slot is in flight — refusing beats corrupting.
    fn claim(&mut self, layer: usize, expert: usize, tick: u64) -> Option<usize> {
        let slot = (0..self.resident.len())
            .find(|&i| self.resident[i].is_none() && !self.busy[i])
            .or_else(|| {
                self.resident
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !self.busy[*i])
                    .min_by_key(|(_, r)| r.map(|(_, _, t)| t).unwrap_or(0))
                    .map(|(i, _)| i)
            })?;
        self.resident[slot] = Some((layer, expert, tick));
        self.busy[slot] = true;
        Some(slot)
    }

    fn release(&mut self, slot: usize) {
        self.busy[slot] = false;
    }
}

/// A fixed set of reader threads, each owning a staging buffer and a job queue.
///
/// Two things this fixes, both measured on the 30B-A3B run:
///
/// 1. **One thread per miss is too many.** 48 layers x 8 experts is ~270 misses
///    per token; spawning a thread for each is ~270 `clone()`s per token, and it
///    throws the drive's queue depth away at every layer boundary.
/// 2. **The host→device copy belongs on the reader.** A 2.4 MB `cudaMemcpy` is
///    ~240 us; doing 270 of them on the decode thread serializes 65 ms of the
///    ~120 ms token budget. Here every copy overlaps some other expert's read.
struct Pool {
    jobs: Vec<std::sync::mpsc::Sender<Job>>,
    done: Receiver<(u32, bool)>,
    next: usize,
}

impl Pool {
    /// Hand a job to the next reader, round-robin.
    fn submit(&mut self, job: Job) {
        let n = self.jobs.len();
        let _ = self.jobs[self.next % n].send(job);
        self.next = (self.next + 1) % n;
    }
}

/// Where a container's bytes live between disk and the GEMM.
///
/// With a GPU, the cache is device slots and host memory only ever holds one
/// staging buffer per reader. Without one, the cache is host slots — slower, but
/// the CPU path must always work (GOALS.md hard limit 3).
enum Tier {
    Host,
    Device {
        /// Start of one contiguous device allocation holding every slot; slot `i`
        /// starts at `base + i * blob_bytes`.
        base: u64,
        pool: Pool,
    },
}

/// 4-bit experts in an `O_DIRECT` container, `cap` of them cached at a time.
///
/// Eviction is aging-LFU by default: MoE routing is skewed, so hit *counts*
/// beat recency. `WEAVER_EVICT=lru` switches to plain LRU for comparison.
pub struct Q4Paged {
    container: Arc<Container>,
    layout: Layout,
    n_experts: usize,
    cap: usize,
    /// `(layer, expert, hits, last_tick)` per slot.
    resident: Vec<Option<(usize, usize, u32, u64)>>,
    /// Slots handed to a reader but not yet consumed. They must not be evicted:
    /// their expert is about to be used, and its bytes are landing there.
    reserved: Vec<bool>,
    tick: u64,
    tier: Tier,
    host_slots: Vec<AlignedBuf>,
    /// Optional host-RAM tier between the drive and VRAM (`with_ram`).
    ram: Option<RamTier>,
    lru: bool,
    pending: HashMap<u32, Pending>,
    scratch: Vec<f32>,
    stats: PagingStats,
    /// Layers dispatched through `expert_mlp_batch`. Reported by `bench_a2`, because
    /// "batching is on" and "batching engaged" are different claims.
    batch_calls: u64,
    /// The previous `(layer, experts)` pair, so `begin_layer` can learn the
    /// transition between consecutive layers.
    last: Option<(usize, Vec<u32>)>,
    /// Next-layer oracle (`with_prefetch`).
    prefetch: Option<Transition>,
    /// Staging window: slots `[stage_start, cap)`. `victim` never returns one, so
    /// "a prefetch never evicts a resident slot" is a property of the layout and
    /// not a check somebody can forget on a new path.
    stage_start: usize,
    stage_m: usize,
    stage_used: Vec<bool>,
    n_layers: usize,
}

impl Q4Paged {
    /// `cap` cached experts; `use_gpu` is a request, not a requirement.
    pub fn new(container: Container, layout: Layout, n_experts: usize, cap: usize, use_gpu: bool) -> Self {
        assert!(cap > 0, "need at least one slot");
        assert_eq!(
            container.blob_bytes(),
            layout.blob_bytes(),
            "container stride does not match this layout"
        );
        let n_layers = container.blob_count() as usize / n_experts.max(1);
        // One allocation for the whole cache, shrunk geometrically until it fits.
        //
        // Per-slot `cudaMalloc` was measurably worse: with ~1600 requests the last
        // few hundred failed against a fragmented heap and the cache ended up at
        // 886 slots (14%) instead of what free VRAM said was available. A single
        // block also makes eviction a pointer offset rather than a bookkeeping
        // table. Falling back to a *host* cache sized for VRAM is how this box got
        // OOM-killed earlier: the caller asked for 3.8 GB of VRAM, not of RAM.
        let mut base = 0u64;
        let mut n = 0usize;
        if use_gpu && gpu::init() {
            let mut want = cap;
            while want > 0 {
                if let Some(p) = gpu::alloc(want * layout.blob_bytes()) {
                    base = p;
                    n = want;
                    break;
                }
                // 1/16, not a 25% cut: slots are 2.4 MB, so a coarse step throws
                // away hundreds of them. Measured: asking 5.8 GiB when 5.5 fit
                // landed at 4.34 GiB and cost ~3 points of hit rate.
                want -= want / 16;
            }
        }
        let use_dev = n > 0;
        let cap = if use_dev { n } else { cap };
        let container = Arc::new(container);
        let (tier, host_slots) = if use_dev {
            let blob = layout.blob_bytes();
            let (done_tx, done) = channel::<(u32, bool)>();
            // One reader per expert a layer can ask for, so a whole layer's misses
            // go out in one round instead of queueing behind each other.
            // 8 by default: one per expert a layer asks for. `WEAVER_READERS`
            // raises it when the drive is queue-depth-limited rather than
            // bandwidth-limited, which is a measurable question on any one box.
            let want_readers: usize = std::env::var("WEAVER_READERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);
            let readers = cap.min(want_readers.max(1)).max(1);
            let mut jobs = Vec::with_capacity(readers);
            for _ in 0..readers {
                let (tx, rx) = channel::<Job>();
                jobs.push(tx);
                let c = Arc::clone(&container);
                let out = done_tx.clone();
                thread::spawn(move || {
                    let mut buf = AlignedBuf::new(blob);
                    while let Ok(job) = rx.recv() {
                        let (idx, ok) = match job {
                            Job::Disk { idx, ram, dst } => {
                                let read = c.read_blob(idx, &mut buf).is_ok();
                                if read && ram != 0 {
                                    // SAFETY: `ram` is a slot in the pager's RAM
                                    // arena claimed for this blob and marked busy,
                                    // so no other reader or eviction touches it.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            buf.as_ptr(),
                                            ram as *mut u8,
                                            blob,
                                        )
                                    };
                                }
                                (idx, read && gpu::copy_in(dst, buf.as_slice()))
                            }
                            Job::Promote { idx, src, dst } => {
                                // SAFETY: as above; a promoted slot is busy until
                                // this reader reports, so its bytes are stable.
                                let from = unsafe {
                                    std::slice::from_raw_parts(src as *const u8, blob)
                                };
                                (idx, gpu::copy_in(dst, from))
                            }
                        };
                        if out.send((idx, ok)).is_err() {
                            return;
                        }
                    }
                });
            }
            (
                Tier::Device {
                    base,
                    pool: Pool {
                        jobs,
                        done,
                        next: 0,
                    },
                },
                Vec::new(),
            )
        } else {
            (
                Tier::Host,
                (0..cap).map(|_| AlignedBuf::new(layout.blob_bytes())).collect(),
            )
        };
        Self {
            container,
            layout,
            n_experts,
            cap,
            resident: vec![None; cap],
            reserved: vec![false; cap],
            tick: 0,
            tier,
            host_slots,
            ram: None,
            // LRU by default, measured: at 1280 slots the same 16-step decode ran
            // 68.9% hits with LRU and 36.9% with aging-LFU. Frequency pinning keeps
            // the prefill's experts resident and thrashes on the next layer, and
            // routing skew here is short-window, not global. `WEAVER_EVICT=lfu`
            // keeps the other policy available for comparison.
            lru: std::env::var("WEAVER_EVICT").map(|v| v != "lfu").unwrap_or(true),
            pending: HashMap::new(),
            scratch: vec![0.0; 3 * layout.hidden * layout.inter],
            stats: PagingStats::default(),
            batch_calls: 0,
            last: None,
            prefetch: None,
            stage_start: cap,
            stage_m: 0,
            stage_used: Vec::new(),
            n_layers,
        }
    }

    /// Prefetch `m` predicted next-layer experts into a staging window.
    ///
    /// The window is **carved out of** the cache, not added to it: the top `m`
    /// slots become staging and [`Self::victim`] stops handing them out, because
    /// the guardrail is that speculation must never evict a resident expert. The
    /// price is `m` slots of demand capacity — at this box's 2,288 slots, 8 is
    /// 0.3%. Zero (and a cache too small to spare anything) leaves prefetch
    /// entirely off, which is the default.
    pub fn with_prefetch(mut self, m: usize) -> Self {
        if m == 0 || self.cap < 4 {
            return self;
        }
        let m = m.min((self.cap / 8).max(1)).min(self.cap - 1);
        self.stage_start = self.cap - m;
        self.stage_m = m;
        self.stage_used = vec![false; m];
        self.prefetch = Some(Transition::new(self.n_experts));
        self
    }

    /// Staging slots reserved for prefetch (0 when off).
    pub fn prefetch_slots(&self) -> usize {
        self.stage_m
    }

    /// How many layers went through the grouped expert kernels.
    pub fn batch_calls(&self) -> u64 {
        self.batch_calls
    }

    pub fn on_gpu(&self) -> bool {
        matches!(self.tier, Tier::Device { .. })
    }

    /// Run one real blob through the device kernel and the CPU GEMV, and return
    /// the largest relative difference.
    ///
    /// The kernel reads nibbles and per-group scales through two pointers inside a
    /// blob; getting either offset or the 32-weight chunking wrong produces finite,
    /// plausibly-scaled logits. Nothing else in the suite compares the two
    /// implementations, so this does, on the checkpoint being benchmarked.
    /// Returns `(max abs difference, max abs CPU value)`.
    ///
    /// An absolute difference normalised by the largest computed value, not a
    /// per-element ratio: a row of a random-weight matrix dot a random vector can
    /// land near zero by cancellation, and a ratio there says nothing.
    /// The grouped kernels against the single-expert ones, on two real blobs.
    ///
    /// Same weights, same activations, different launch grouping: the numbers must
    /// agree to f32 rounding. This is the check that a transposed expert index in
    /// `blockIdx.y` or a wrong `down` activation offset would fail, and it costs two
    /// blob reads and ~5 MB of VRAM at startup. Uses its own allocations, not
    /// cache slots, so it cannot perturb the hit rate it is guarding.
    pub fn batch_parity(&mut self) -> Option<(f32, f32)> {
        if !self.on_gpu() {
            return None;
        }
        let l = self.layout;
        let n = 2usize;
        let mut devs = Vec::with_capacity(n);
        for e in 0..n {
            let idx = self.blob_index(0, e);
            let mut blob = AlignedBuf::new(l.blob_bytes());
            if self.container.read_blob(idx, &mut blob).is_err() {
                for d in devs {
                    gpu::free_ptr(d);
                }
                return None;
            }
            let dev = gpu::alloc(l.blob_bytes())?;
            if !gpu::copy_in(dev, blob.as_slice()) {
                gpu::free_ptr(dev);
                for d in devs {
                    gpu::free_ptr(d);
                }
                return None;
            }
            devs.push(dev);
        }
        let gate: Vec<(u64, u64)> = devs
            .iter()
            .map(|&b| (b + l.gate_q() as u64, b + l.gate_s() as u64))
            .collect();
        let down: Vec<(u64, u64)> = devs
            .iter()
            .map(|&b| (b + l.down_q() as u64, b + l.down_s() as u64))
            .collect();
        let xh: Vec<f32> = (0..l.hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let xd: Vec<f32> = (0..n * l.inter).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();

        let mut gu = vec![0.0f32; n * 2 * l.inter];
        let mut yd = vec![0.0f32; n * l.hidden];
        let ok = gpu::q4_gemv_batch(&gate, 2 * l.inter, l.hidden, l.group, &xh, &mut gu)
            && gpu::q4_gemv_batch_x(&down, l.hidden, l.inter, l.group, &xd, &mut yd);
        let mut out = None;
        if ok {
            let (mut worst, mut scale) = (0.0f32, 0.0f32);
            for e in 0..n {
                let mut one_gu = vec![0.0f32; 2 * l.inter];
                let mut one_d = vec![0.0f32; l.hidden];
                let a = gpu::q4_gemv(gate[e].0, gate[e].1, 2 * l.inter, l.hidden, l.group, &xh, &mut one_gu);
                let b = gpu::q4_gemv(
                    down[e].0,
                    down[e].1,
                    l.hidden,
                    l.inter,
                    l.group,
                    &xd[e * l.inter..(e + 1) * l.inter],
                    &mut one_d,
                );
                if !(a && b) {
                    out = None;
                    break;
                }
                for r in 0..2 * l.inter {
                    worst = worst.max((one_gu[r] - gu[e * 2 * l.inter + r]).abs());
                    scale = scale.max(one_gu[r].abs());
                }
                for r in 0..l.hidden {
                    worst = worst.max((one_d[r] - yd[e * l.hidden + r]).abs());
                    scale = scale.max(one_d[r].abs());
                }
                out = Some((worst, scale));
            }
        }
        for d in devs {
            gpu::free_ptr(d);
        }
        out
    }

    pub fn kernel_parity(&mut self) -> Option<(f32, f32)> {
        let l = self.layout;
        let idx = self.blob_index(0, 0);
        let mut blob = AlignedBuf::new(l.blob_bytes());
        self.container.read_blob(idx, &mut blob).ok()?;
        let v = q4::view(blob.as_slice(), &l);
        let dev = gpu::alloc(l.blob_bytes())?;
        if !gpu::copy_in(dev, blob.as_slice()) {
            gpu::free_ptr(dev);
            return None;
        }
        let xh: Vec<f32> = (0..l.hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let xi: Vec<f32> = (0..l.inter).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let cases: [(&[f32], usize, usize, &[u8], &[f32], usize, usize); 3] = [
            (&xh, l.inter, l.hidden, v.gate_q, v.gate_s, l.gate_q(), l.gate_s()),
            (&xh, l.inter, l.hidden, v.up_q, v.up_s, l.up_q(), l.up_s()),
            (&xi, l.hidden, l.inter, v.down_q, v.down_s, l.down_q(), l.down_s()),
        ];
        let mut worst = 0.0f32;
        let mut scale = 0.0f32;
        let verbose = std::env::var("WEAVER_A2_PARITY_VERBOSE").is_ok();
        for (ci, (x, rows, cols, q, s, qoff, soff)) in cases.into_iter().enumerate() {
            let mut cpu = vec![0.0f32; rows];
            q4::gemv(q, s, rows, cols, l.group, x, &mut cpu, 4);
            let mut got = vec![0.0f32; rows];
            if !gpu::q4_gemv(
                dev + qoff as u64,
                dev + soff as u64,
                rows,
                cols,
                l.group,
                x,
                &mut got,
            ) {
                gpu::free_ptr(dev);
                return None;
            }
            if verbose && ci == 0 {
                // Row 0 recomputed straight from the blob, independent of both
                // implementations. Whichever of cpu/gpu matches it is the correct
                // one; the other is the bug.
                let direct: f32 = (0..cols)
                    .map(|j| {
                        let b = q[j / 2];
                        let n = if j % 2 == 0 { b & 0xF } else { b >> 4 };
                        (n as f32 - 8.0) * s[j / l.group] * x[j]
                    })
                    .sum();
                println!(
                    "  row0 direct={direct:+.6e} cpu[0]={:+.6e} gpu[0]={:+.6e} cpu[1]={:+.6e} gpu[1]={:+.6e}",
                    cpu[0], got[0], cpu[1], got[1]
                );
            }
            for (a, b) in cpu.iter().zip(&got) {
                worst = worst.max((a - b).abs());
                scale = scale.max(a.abs());
            }
        }
        gpu::free_ptr(dev);
        Some((worst, scale))
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Bytes of cache this instance holds (VRAM or RAM).
    pub fn cache_bytes(&self) -> usize {
        self.cap * self.layout.blob_bytes()
    }

    /// Add a host-RAM second tier: `cap` blobs that survive VRAM eviction.
    ///
    /// The caller sizes it (bench_a2 takes what `/proc/meminfo` says is available
    /// and keeps headroom); zero is a no-op, so one-tier behaviour stays the
    /// default. Ignored on the host tier, whose cache already is RAM.
    pub fn with_ram(mut self, cap: usize) -> Self {
        if cap > 0 && matches!(self.tier, Tier::Device { .. }) {
            self.ram = Some(RamTier::new(self.layout.blob_bytes(), cap));
        }
        self
    }

    pub fn ram_cap(&self) -> usize {
        self.ram.as_ref().map(|r| r.cap()).unwrap_or(0)
    }

    pub fn ram_bytes(&self) -> usize {
        self.ram.as_ref().map(|r| r.bytes()).unwrap_or(0)
    }

    pub fn blob_index(&self, layer: usize, expert: usize) -> u32 {
        (layer * self.n_experts + expert) as u32
    }

    fn find(&self, layer: usize, expert: usize) -> Option<usize> {
        self.resident
            .iter()
            .position(|r| matches!(r, Some((l, e, _, _)) if *l == layer && *e == expert))
    }

    fn touch(&mut self, slot: usize) {
        let t = self.tick;
        if let Some(r) = self.resident[slot].as_mut() {
            r.2 = r.2.saturating_add(1);
            r.3 = t;
        }
    }

    /// Pick a slot to reuse: an empty one, else the coldest.
    ///
    /// Aging keeps a once-hot expert from pinning a slot forever: every 8192
    /// accesses all hit counts halve, so the window is bounded without tracking
    /// history per expert.
    fn victim(&mut self) -> usize {
        if self.tick % 8192 == 0 {
            for r in self.resident.iter_mut().flatten() {
                r.2 >>= 1;
            }
        }
        for i in 0..self.stage_start {
            if self.resident[i].is_none() && !self.reserved[i] {
                return i;
            }
        }
        // Not `min_by_key` over every slot: a slot reserved earlier in this same
        // layer holds an expert that has not been used yet, and stealing it turns
        // one miss into two.
        let lru = self.lru;
        let key = |r: &Option<(usize, usize, u32, u64)>| {
            r.map(|(_, _, h, t)| if lru { (0u32, t) } else { (u32::MAX - h, t) })
                .unwrap_or((u32::MAX, u64::MAX))
        };
        self.resident
            .iter()
            .enumerate()
            .filter(|(i, _)| *i < self.stage_start && !self.reserved[*i])
            .min_by_key(|(_, r)| key(r))
            .map(|(i, _)| i)
            .expect("every slot is reserved by this layer")
    }

    /// Synchronous miss, on this thread: used when nobody announced the layer.
    fn load_now(&mut self, layer: usize, expert: usize) -> usize {
        self.tick += 1;
        let tick = self.tick;
        let blob = self.layout.blob_bytes();
        let slot = self.victim();
        let idx = self.blob_index(layer, expert);

        if matches!(self.tier, Tier::Host) {
            let bytes = self
                .container
                .read_blob(idx, &mut self.host_slots[slot])
                .unwrap_or_else(|e| {
                    panic!("read expert blob {idx} (layer {layer} expert {expert}): {e}")
                });
            self.stats.bytes_read += bytes as u64;
            self.stats.misses += 1;
            self.reserved[slot] = false;
            self.resident[slot] = Some((layer, expert, 0, tick));
            return slot;
        }

        // RAM tier first: same bytes, a tenth of the latency.
        let promote = match self.ram.as_mut() {
            Some(r) => r.find(layer, expert).map(|rs| {
                r.touch(rs, tick);
                r.addr(rs)
            }),
            None => None,
        };
        if let Some(src) = promote {
            // SAFETY: the slot holds this blob and is only read here.
            let from = unsafe { std::slice::from_raw_parts(src as *const u8, blob) };
            assert!(gpu::copy_in(self.dev_base(slot), from), "expert h2d failed");
            self.stats.ram_hits += 1;
            self.reserved[slot] = false;
            self.resident[slot] = Some((layer, expert, 0, tick));
            return slot;
        }

        let mut stage = AlignedBuf::new(blob);
        let bytes = self
            .container
            .read_blob(idx, &mut stage)
            .unwrap_or_else(|e| {
                panic!("read expert blob {idx} (layer {layer} expert {expert}): {e}")
            });
        assert!(gpu::copy_in(self.dev_base(slot), stage.as_slice()), "expert h2d failed");
        self.stats.bytes_read += bytes as u64;
        self.stats.misses += 1;

        // Keep a copy, so the next request for this blob is a promotion.
        let claim = match self.ram.as_mut() {
            Some(r) => r.claim(layer, expert, tick).map(|rs| (rs, r.addr(rs))),
            None => None,
        };
        if let Some((rs, dst)) = claim {
            // SAFETY: the slot was just claimed (busy) and is written in full.
            unsafe { std::ptr::copy_nonoverlapping(stage.as_ptr(), dst as *mut u8, blob) };
            if let Some(r) = self.ram.as_mut() {
                r.release(rs);
            }
        }

        self.reserved[slot] = false;
        self.resident[slot] = Some((layer, expert, 0, tick));
        slot
    }

    /// A blob arrived: mark it ready and free its RAM slot for reuse.
    fn arrived(&mut self, idx: u32) {
        let ram = match self.pending.get_mut(&idx) {
            Some(p) => {
                p.ready = true;
                p.ram
            }
            None => None,
        };
        // A staging slot is released the moment its bytes land: it is a cache
        // entry, not a promise to this layer, so the next speculative read may
        // reuse it. Demand slots keep `reserved` until consumption — stealing one
        // early would turn one miss into two.
        if self.stage_m > 0 {
            if let Some(p) = self.pending.get(&idx) {
                if p.ready && p.slot >= self.stage_start {
                    self.reserved[p.slot] = false;
                }
            }
        }
        if let Some(rs) = ram {
            if let Some(r) = self.ram.as_mut() {
                r.release(rs);
            }
        }
    }

    /// Block until blob `idx` has landed, absorbing reports for its siblings.
    fn wait_ready(&mut self, idx: u32) {
        let t0 = std::time::Instant::now();
        self.wait_loop(idx);
        self.stats.wait_ns += t0.elapsed().as_nanos() as u64;
    }

    fn wait_loop(&mut self, idx: u32) {
        loop {
            if self.pending.get(&idx).map(|p| p.ready).unwrap_or(true) {
                return;
            }
            let msg = match &self.tier {
                Tier::Device { pool, .. } => pool.done.recv(),
                Tier::Host => return,
            };
            match msg {
                Ok((i, ok)) => {
                    assert!(ok, "reader failed for expert blob {i}");
                    self.arrived(i);
                }
                Err(_) => panic!("every reader exited while waiting for blob {idx}"),
            }
        }
    }
}

impl ExpertSource for Q4Paged {
    fn hidden(&self) -> usize {
        self.layout.hidden
    }

    fn inter(&self) -> usize {
        self.layout.inter
    }

    /// Materialize an f32 copy. Only for the host tier: on the device tier the
    /// weights are supposed to stay in VRAM, and silently pulling them back would
    /// make a benchmark measure the wrong thing.
    fn weights(&mut self, layer: usize, expert: usize) -> &[f32] {
        assert!(
            !self.on_gpu(),
            "Q4Paged::weights() on the VRAM tier; use expert() (the cache would be defeated)"
        );
        let slot = match self.find(layer, expert) {
            Some(s) => {
                self.tick += 1;
                self.touch(s);
                self.note_hit(s);
                s
            }
            None => {
                self.tick += 1;
                self.load_now(layer, expert)
            }
        };
        let l = self.layout;
        let n = 3 * l.hidden * l.inter;
        let blob = self.host_slots[slot].as_slice();
        let v = q4::view(blob, &l);
        let (gi, hi) = (l.inter * l.hidden, l.hidden * l.inter);
        q4::dequant_row(v.gate_q, v.gate_s, gi, l.group, &mut self.scratch[..gi]);
        q4::dequant_row(v.up_q, v.up_s, gi, l.group, &mut self.scratch[gi..2 * gi]);
        q4::dequant_row(v.down_q, v.down_s, hi, l.group, &mut self.scratch[2 * gi..2 * gi + hi]);
        assert_eq!(2 * gi + hi, n);
        &self.scratch[..n]
    }

    fn expert(&mut self, layer: usize, expert: usize) -> ExpertWeights<'_> {
        let layout = self.layout;
        if self.on_gpu() {
            let base = self.resolve_dev(layer, expert);
            return ExpertWeights::Q4(Q4Expert::from_dev(base, &layout));
        }
        self.tick += 1;
        let slot = match self.find(layer, expert) {
            Some(s) => {
                self.touch(s);
                self.note_hit(s);
                s
            }
            None => self.load_now(layer, expert),
        };
        ExpertWeights::Q4(Q4Expert::from_host(
            self.host_slots[slot].as_slice(),
            &layout,
        ))
    }

    /// Compute the layer's experts in two launches instead of `2 x top_k`.
    ///
    /// **Off by default, because it measured slower.** It does what it says — the
    /// grouped kernels are exact (`batch_parity`, 0.0 difference) and a hot blob
    /// goes 21.8 ms (768 single calls) to 13.1 ms (96 grouped) — but in a real layer
    /// the single launch has to wait for the layer's *last* blob before it can start,
    /// where the per-expert path computes on the first arrival. Measured decode:
    /// 11.37 tok/s without (46 ms waiting, 42 ms compute) against 11.02 with (56 ms
    /// waiting, 35 ms compute). Batching buys back the launches and pays more in
    /// exposed read latency, which says the wall is read latency, not compute.
    /// `WEAVER_EXPERT_BATCH=1` re-enables it for A/B runs.
    ///
    /// Only the device tier and only a single input row: the kernel batches over
    /// experts and hands each its own weights, so prefill (many rows) keeps the
    /// per-row path. Every precondition is checked *before* the pager moves, so a
    /// `false` return leaves the caller free to use `expert()` with no stats
    /// double-counted.
    fn expert_mlp_batch(
        &mut self,
        layer: usize,
        ids: &[u32],
        x: &[f32],
        hidden: usize,
        inter: usize,
        ys: &mut [f32],
    ) -> bool {
        let l = self.layout;
        if ids.len() < 2
            || !self.on_gpu()
            || (l.hidden, l.inter) != (hidden, inter)
            || x.len() < hidden
            || ys.len() < ids.len() * hidden
            || !std::env::var("WEAVER_EXPERT_BATCH").map(|v| v == "1").unwrap_or(false)
        {
            return false;
        }
        // Every blob of the layer has to be resident at once for the pointers to
        // stay valid across the batch; `begin_layer` already reserved the slots.
        if ids.len() > self.cap() {
            return false;
        }
        // `gate` and `up` are contiguous in the blob by construction; if some
        // container ever said otherwise, one 2*inter-row GEMV would read the wrong
        // rows instead of failing.
        if l.up_q() != l.gate_q() + inter * hidden / 2
            || l.up_s() != l.gate_s() + inter * l.n_groups(hidden) * 4
        {
            return false;
        }

        let mut gate = Vec::with_capacity(ids.len());
        let mut down = Vec::with_capacity(ids.len());
        for &e in ids {
            let base = self.resolve_dev(layer, e as usize);
            gate.push((base + l.gate_q() as u64, base + l.gate_s() as u64));
            down.push((base + l.down_q() as u64, base + l.down_s() as u64));
        }

        let n = ids.len();
        let mut gu = vec![0.0f32; n * 2 * inter];
        assert!(
            gpu::q4_gemv_batch(&gate, 2 * inter, hidden, l.group, x, &mut gu),
            "grouped 4-bit gate/up GEMV failed"
        );
        let mut h = vec![0.0f32; n * inter];
        for e in 0..n {
            for j in 0..inter {
                h[e * inter + j] = crate::math::silu(gu[e * 2 * inter + j])
                    * gu[e * 2 * inter + inter + j];
            }
        }
        assert!(
            gpu::q4_gemv_batch_x(&down, hidden, inter, l.group, &h, &mut ys[..n * hidden]),
            "grouped 4-bit down GEMV failed"
        );
        self.batch_calls += 1;
        true
    }

    /// Reserve slots and fire every miss for this layer at once.
    ///
    /// This is the whole trick: a layer's experts are known before the first one
    /// is needed, so all of its misses go to the reader pool together and the
    /// decode thread only ever waits for the *next* expert, not the whole layer.
    fn begin_layer(&mut self, layer: usize, experts: &[u32]) {
        self.tick += 1;
        if experts.is_empty() {
            return;
        }
        self.learn(layer, experts);
        if matches!(self.tier, Tier::Device { .. }) {
            self.demand_layer(layer, experts);
        }
        self.prefetch_next(layer, experts);
    }

    /// Arrival order on the VRAM tier: compute each expert as its blob lands.
    fn next_ready(&mut self, layer: usize, pending: &mut Vec<u32>) -> Option<u32> {
        if !matches!(self.tier, Tier::Device { .. }) {
            return pending.pop();
        }
        loop {
            let ready = pending.iter().position(|&e| {
                let idx = self.blob_index(layer, e as usize);
                self.pending.get(&idx).map(|p| p.ready).unwrap_or(true)
            });
            if let Some(pos) = ready {
                return Some(pending.remove(pos));
            }
            if pending.is_empty() {
                return None;
            }
            let t0 = std::time::Instant::now();
            let msg = match &self.tier {
                Tier::Device { pool, .. } => pool.done.recv(),
                Tier::Host => return pending.pop(),
            };
            self.stats.wait_ns += t0.elapsed().as_nanos() as u64;
            match msg {
                Ok((i, ok)) => {
                    assert!(ok, "reader failed for expert blob {i}");
                    self.arrived(i);
                }
                Err(_) => panic!("every reader exited while a layer was in flight"),
            }
        }
    }

    fn stats(&self) -> PagingStats {
        self.stats
    }
}

impl Q4Paged {
    /// Queue every miss this layer is about to need, all of it at once.
    ///
    /// Split from `begin_layer` so the speculative reads are issued strictly
    /// after the demand ones: a guess must never take a reader slot ahead of a
    /// blob this layer is about to block on.
    fn demand_layer(&mut self, layer: usize, experts: &[u32]) {
        let blob = self.layout.blob_bytes() as u64;
        let tick = self.tick;
        for &e in experts {
            let e = e as usize;
            if let Some(s) = self.find(layer, e) {
                // Touch only: `expert()` counts the hit when the weights are
                // actually used. Counting here too made every hit count twice and
                // reported a 57% hit rate for a 40% one.
                self.touch(s);
                continue;
            }
            let idx = self.blob_index(layer, e);
            if self.pending.contains_key(&idx) {
                continue;
            }
            let slot = self.victim();
            self.reserved[slot] = true;
            self.resident[slot] = Some((layer, e, 0, tick));
            let dst = self.dev_base(slot);

            // Host RAM has it: a device copy, not a drive read.
            let promote = match self.ram.as_mut() {
                Some(r) => r.find(layer, e).map(|rs| {
                    r.touch(rs, tick);
                    r.busy[rs] = true;
                    (rs, r.addr(rs))
                }),
                None => None,
            };
            if let Some((rs, src)) = promote {
                self.stats.ram_hits += 1;
                self.pending.insert(
                    idx,
                    Pending {
                        slot,
                        ready: false,
                        ram: Some(rs),
                    },
                );
                if let Tier::Device { pool, .. } = &mut self.tier {
                    pool.submit(Job::Promote { idx, src, dst });
                }
                continue;
            }

            self.stats.misses += 1;
            // Counted here, not when the bytes arrive: a read that was issued is a
            // read the drive is doing, and the gate's MB/token must include it.
            self.stats.bytes_read += blob;
            let claim = match self.ram.as_mut() {
                Some(r) => r.claim(layer, e, tick).map(|rs| (rs, r.addr(rs))),
                None => None,
            };
            let ram_slot = claim.map(|(rs, _)| rs);
            let ram_addr = claim.map(|(_, a)| a).unwrap_or(0);
            self.pending.insert(
                idx,
                Pending {
                    slot,
                    ready: false,
                    ram: ram_slot,
                },
            );
            if let Tier::Device { pool, .. } = &mut self.tier {
                pool.submit(Job::Disk {
                    idx,
                    ram: ram_addr,
                    dst,
                });
            }
        }
    }

}

impl Q4Paged {
    /// Land one expert in a slot and return its device base, with the accounting
    /// `expert()` has always kept: a hit only when the weights were already there,
    /// a miss counted when the read was issued.
    ///
    /// `wait_ready` times itself into `stats.wait_ns`, so nothing is timed here:
    /// adding a second timer around it doubled every wait and made the batched
    /// path report more waiting than the wall clock it was measured over.
    fn resolve_dev(&mut self, layer: usize, expert: usize) -> u64 {
        self.tick += 1;
        let idx = self.blob_index(layer, expert);
        if self.pending.contains_key(&idx) {
            // Reserved by begin_layer: finish its read and hand back the slot. The
            // miss was already counted when the slot was reserved.
            self.wait_ready(idx);
            let slot = self.pending.remove(&idx).expect("just checked").slot;
            self.reserved[slot] = false;
            // A slot in the staging window was read ahead of this request, so
            // this access is a cache hit with no demand read behind it. A slot
            // below it was a demand miss that was already counted when the layer
            // began, and counting a hit here too would inflate the access total.
            if self.stage_m > 0 && slot >= self.stage_start {
                self.note_hit(slot);
            }
            return self.dev_base(slot);
        }
        let slot = match self.find(layer, expert) {
            Some(s) => {
                self.touch(s);
                self.note_hit(s);
                s
            }
            None => self.load_now(layer, expert),
        };
        self.dev_base(slot)
    }

    fn dev_base(&self, slot: usize) -> u64 {
        match &self.tier {
            Tier::Device { base, .. } => base + (slot * self.layout.blob_bytes()) as u64,
            Tier::Host => 0,
        }
    }

    /// Count a hit, and if it landed in the staging window, count the oracle as
    /// having been right. Once per staged blob: after its first use the slot holds
    /// ordinary resident weights, and its next hit is just a cache hit.
    fn note_hit(&mut self, slot: usize) {
        self.stats.hits += 1;
        if self.stage_m > 0 && slot >= self.stage_start {
            let i = slot - self.stage_start;
            if !self.stage_used[i] {
                self.stage_used[i] = true;
                self.stats.prefetch_used += 1;
            }
        }
    }

    /// Fold the layer boundary this call represents into the oracle.
    ///
    /// `begin_layer` is handed a whole layer's expert set, so consecutive calls
    /// are `(prev, next)` pairs for free — the transition matrix is trained by the
    /// routing the engine already did, with no calibration corpus and no offline
    /// artifact to keep in sync with the container.
    fn learn(&mut self, layer: usize, experts: &[u32]) {
        if self.prefetch.is_none() {
            return;
        }
        let prev = self.last.replace((layer, experts.to_vec()));
        if let Some((prev_layer, prev)) = prev {
            if prev_layer + 1 == layer {
                if let Some(t) = self.prefetch.as_mut() {
                    t.observe(&prev, experts);
                }
            }
        }
    }

    /// A staging slot that is not already in flight, least recently touched first
    /// so a stale guess is the next thing to go.
    fn free_stage(&self) -> Option<usize> {
        if self.stage_m == 0 {
            return None;
        }
        (self.stage_start..self.cap)
            .filter(|&s| !self.reserved[s])
            .min_by_key(|&s| self.resident[s].map(|(_, _, _, t)| t).unwrap_or(0))
    }

    /// Read ahead the experts the oracle expects at `layer + 1`.
    ///
    /// Skips anything already resident or in flight, and stops when the staging
    /// window has no free slot, so the speculative traffic is bounded by
    /// `stage_m` reads per layer. Every byte issued here is counted in
    /// `bytes_read`, and a guess that is overwritten unused is counted in
    /// `prefetch_wasted_bytes` — an oracle that looks free is an oracle nobody
    /// measured.
    fn prefetch_next(&mut self, layer: usize, experts: &[u32]) {
        if self.stage_m == 0 || layer + 1 >= self.n_layers {
            return;
        }
        let next = layer + 1;
        // Rank well past the window. At a 90% hit rate the experts most likely to
        // follow the current ones are themselves already resident, so a top-`m`
        // list prefetches nothing at all — measured: 0 of 8 issued on every layer
        // of a Qwen3-30B decode. The window exists to go and get the *cold* part
        // of the next layer, so walk the ranking until `m` of it is not resident.
        let want = self.stage_m;
        let ids = match self.prefetch.as_ref() {
            Some(t) => t.predict(experts, (want * 4).min(self.n_experts)),
            None => return,
        };
        let blob = self.layout.blob_bytes() as u64;
        let tick = self.tick;
        let mut issued = 0;
        for e in ids {
            if issued == want {
                break;
            }
            let e = e as usize;
            if self.find(next, e).is_some() {
                continue;
            }
            let idx = self.blob_index(next, e);
            if self.pending.contains_key(&idx) {
                continue;
            }
            let Some(slot) = self.free_stage() else { return };
            // Whatever was staged here is about to be overwritten. If the model
            // never asked for it, those bytes were a mispredict.
            if let Some((ol, oe, _, _)) = self.resident[slot] {
                if !self.stage_used[slot - self.stage_start] {
                    self.stats.prefetch_wasted_bytes += blob;
                }
                let old = self.blob_index(ol, oe);
                if self.pending.get(&old).map(|p| p.ready).unwrap_or(false) {
                    self.pending.remove(&old);
                }
            }
            self.stage_used[slot - self.stage_start] = false;
            self.resident[slot] = Some((next, e, 0, tick));
            self.reserved[slot] = true;
            issued += 1;
            self.stats.prefetch_issued += 1;
            let dst = self.dev_base(slot);
            match &mut self.tier {
                Tier::Device { pool, .. } => {
                    self.stats.bytes_read += blob;
                    self.pending.insert(
                        idx,
                        Pending {
                            slot,
                            ready: false,
                            ram: None,
                        },
                    );
                    // `ram: 0` on purpose: a guess must not evict a resident of
                    // the RAM tier either, and a promotion it does not need is a
                    // second copy of the blob to pay for.
                    pool.submit(Job::Disk { idx, ram: 0, dst });
                }
                Tier::Host => {
                    // The host tier is the correctness path and has no reader
                    // threads; read ahead synchronously so the logic stays one
                    // code path and a CPU build can test it.
                    let n = self
                        .container
                        .read_blob(idx, &mut self.host_slots[slot])
                        .unwrap_or_else(|err| panic!("prefetch read blob {idx}: {err}"));
                    self.stats.bytes_read += n as u64;
                    self.reserved[slot] = false;
                }
            }
        }
    }
}

impl Drop for Q4Paged {
    fn drop(&mut self) {
        if let Tier::Device { base, .. } = &self.tier {
            gpu::free_ptr(*base);
        }
    }
}

/// Pack resident f32 experts into a 4-bit container.
///
/// This is how a model that did not arrive quantized gets one: quantize to the
/// same groupwise format the GPTQ repacker writes, so every downstream path (CPU
/// GEMV, GPU kernel, pager) has exactly one layout to understand.
pub fn write_q4_container(
    path: impl AsRef<Path>,
    src: &ResidentExperts,
    group: usize,
) -> io::Result<Container> {
    let l = Layout::new(src.hidden, src.inter, group);
    let n_layers = src.n_layers();
    let n_experts = src.n_experts();
    let per = 3 * src.hidden * src.inter;
    let mut blob = vec![0u8; l.blob_bytes()];
    l.write_header(&mut blob);
    let (hn, gn) = (l.n_groups(l.hidden), l.n_groups(l.inter));
    Container::write_packed(path.as_ref(), l.blob_bytes(), (n_layers * n_experts) as u32, |idx, dst| {
        let (layer, expert) = (idx as usize / n_experts, idx as usize % n_experts);
        let data = &src.layer_data(layer)[expert * per..(expert + 1) * per];
        dst.copy_from_slice(&blob);
        // One base pointer for the scale regions: taking `&mut dst[..]` for the
        // nibbles and a borrowed view for the scales at the same time is the kind
        // of split the borrow checker refuses even though the regions are disjoint.
        let base_ptr = dst.as_mut_ptr();
        for (mat, off_q, off_s, rows, cols, ngroups) in [
            (0usize, l.gate_q(), l.gate_s(), l.inter, l.hidden, hn),
            (1, l.up_q(), l.up_s(), l.inter, l.hidden, hn),
            (2, l.down_q(), l.down_s(), l.hidden, l.inter, gn),
        ] {
            let base = mat * l.inter * l.hidden;
            for r in 0..rows {
                let row = &data[base + r * cols..base + (r + 1) * cols];
                let s = unsafe {
                    std::slice::from_raw_parts_mut(
                        base_ptr.add(off_s + r * ngroups * 4) as *mut f32,
                        ngroups,
                    )
                };
                q4::quantize_row(
                    row,
                    group,
                    &mut dst[off_q + r * (cols / 2)..off_q + (r + 1) * (cols / 2)],
                    s,
                );
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(hidden: usize, inter: usize, n_experts: usize, n_layers: usize) -> ResidentExperts {
        let per = 3 * hidden * inter;
        let layers = (0..n_layers)
            .map(|l| {
                (0..n_experts * per)
                    .map(|i| (l * 1000 + i) as f32 * 0.001)
                    .collect()
            })
            .collect();
        ResidentExperts::new(hidden, inter, n_experts, layers)
    }

    #[test]
    fn resident_slices_are_distinct_per_expert() {
        let mut r = fixture(4, 3, 5, 2);
        let a = r.weights(0, 1)[0];
        let b = r.weights(0, 2)[0];
        assert_ne!(a, b);
        assert_eq!(r.weights(0, 1).len(), 3 * 4 * 3);
    }

    #[test]
    fn paged_matches_resident_under_eviction() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-pack-{}.bin", std::process::id()));
        let mut resident = fixture(8, 6, 4, 3);
        let container = write_container(&tmp, &fixture(8, 6, 4, 3)).unwrap();
        // 1 slot in a 12-expert workload: every access after the first misses.
        let mut paged = PagedExperts::new(container, 8, 6, 4, 1);
        for l in 0..3 {
            for e in 0..4 {
                assert_eq!(
                    paged.weights(l, e),
                    resident.weights(l, e),
                    "layer {l} expert {e}"
                );
            }
        }
        let s = paged.stats();
        assert_eq!(s.misses, 12);
        assert_eq!(s.hits, 0);
        assert_eq!(s.bytes_read, (12 * blob_bytes(8, 6)) as u64);
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn ram_tier_claims_lru_and_refuses_busy_slots() {
        let mut r = RamTier::new(8, 2);
        let a = r.claim(0, 1, 10).unwrap();
        r.release(a);
        let b = r.claim(0, 2, 20).unwrap();
        r.release(b);
        assert_ne!(a, b);
        // Both slots hold something: the older entry is the victim.
        let c = r.claim(1, 3, 30).unwrap();
        assert_eq!(c, a, "least recently used slot must be reused");
        assert_eq!(r.find(0, 1), None);
        assert_eq!(r.find(0, 2), Some(b));
        // `c` is still in flight, so the only reusable slot is `b`.
        let d = r.claim(2, 4, 40).unwrap();
        assert_eq!(d, b);
        // Everything busy: refuse rather than overwrite a blob mid-copy.
        assert_eq!(r.claim(3, 5, 50), None);
    }

    /// V2-B guardrail: the staging window sits outside the eviction pool, so a
    /// prefetch cannot take a slot a resident expert is using — and demand
    /// traffic cannot take the staging slots back.
    #[test]
    fn prefetch_and_eviction_never_trade_slots() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-prefetch-{}.bin", std::process::id()));
        let layout = Layout::new(8, 6, 4);
        write_q4_container(&tmp, &fixture(8, 6, 32, 4), 4).unwrap();
        // 16 slots, 2 of them staging, 32 experts: demand traffic must evict.
        let container = Container::open(&tmp, layout.blob_bytes()).unwrap();
        let mut paged = Q4Paged::new(container, layout, 32, 16, false).with_prefetch(2);
        assert_eq!(paged.prefetch_slots(), 2, "staging window must be reserved");
        paged.begin_layer(0, &[0]);
        paged.begin_layer(1, &[3]);
        assert!(paged.find(2, 3).is_some(), "the oracle did not read ahead");
        for i in 0..80u32 {
            let _ = paged.weights(3, (i % 32) as usize);
        }
        assert!(
            paged.find(2, 3).is_some(),
            "a demand miss evicted the staging window"
        );
        std::fs::remove_file(&tmp).ok();
    }

    /// A predicted expert is served from the staging window with no demand read,
    /// and the bytes staged are the right blob — not just some blob.
    #[test]
    fn a_predicted_expert_arrives_before_it_is_asked_for() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-ahead-{}.bin", std::process::id()));
        let layout = Layout::new(8, 6, 4);
        write_q4_container(&tmp, &fixture(8, 6, 4, 4), 4).unwrap();
        // The same container twice: one pager never speculates, so it is the
        // reference for what the staged bytes must be.
        let mut reference = Q4Paged::new(
            Container::open(&tmp, layout.blob_bytes()).unwrap(),
            layout,
            4,
            16,
            false,
        );
        let mut paged = Q4Paged::new(
            Container::open(&tmp, layout.blob_bytes()).unwrap(),
            layout,
            4,
            16,
            false,
        )
        .with_prefetch(2);
        assert_eq!(paged.prefetch_slots(), 2);
        // Layer 0 picks expert 0; layer 1 picks 3 — enough for the oracle to
        // expect 3 again at layer 2.
        paged.begin_layer(0, &[0]);
        paged.begin_layer(1, &[3]);
        assert!(paged.find(2, 3).is_some(), "no read-ahead for layer 2 expert 3");
        let before = paged.stats();
        let got = paged.weights(2, 3).to_vec();
        let after = paged.stats();
        assert_eq!(
            after.misses, before.misses,
            "the demanded expert still cost a drive read"
        );
        assert_eq!(after.prefetch_used, 1, "the guess was never credited");
        assert!(after.bytes_read >= before.bytes_read);
        assert_eq!(got, reference.weights(2, 3), "staged the wrong blob");
        std::fs::remove_file(&tmp).ok();
    }

    /// V2-B correctness row: read-ahead changes *when* bytes arrive, never which
    /// bytes they are, so a layer's output must be identical with speculation on.
    #[test]
    fn prefetch_does_not_change_the_layer_output() {
        use crate::cfg::Scoring;
        use crate::moe::{moe_block, MoEParams};

        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-sameout-{}.bin", std::process::id()));
        let layout = Layout::new(8, 6, 4);
        write_q4_container(&tmp, &fixture(8, 6, 4, 4), 4).unwrap();
        let mut plain = Q4Paged::new(
            Container::open(&tmp, layout.blob_bytes()).unwrap(),
            layout,
            4,
            8,
            false,
        );
        let mut ahead = Q4Paged::new(
            Container::open(&tmp, layout.blob_bytes()).unwrap(),
            layout,
            4,
            8,
            false,
        )
        .with_prefetch(2);

        let mut gate = vec![0.0f32; 4 * 8];
        for e in 0..4 {
            gate[e * 8 + e] = 1.0;
            gate[e * 8 + e + 4] = 0.5;
        }
        let p = MoEParams {
            gate,
            gate_bias: None,
            n_experts: 4,
            top_k: 2,
            inter: 6,
            scoring: Scoring::Softmax,
            norm_topk: true,
            scale: 1.0,
            n_group: 0,
            topk_group: 0,
            shared: None,
            shared_gate: None,
        };
        let x: Vec<f32> = (0..16).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let a = moe_block(&p, &x, 2, 8, 0, &mut plain);
        let b = moe_block(&p, &x, 2, 8, 0, &mut ahead);
        assert_eq!(a, b, "read-ahead changed the numbers");
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn prefetch_window_is_capped_to_a_share_of_the_cache() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-window-{}.bin", std::process::id()));
        let container = write_container(&tmp, &fixture(8, 6, 4, 2)).unwrap();
        let paged = Q4Paged::new(container, Layout::new(8, 6, 4), 4, 8, false).with_prefetch(1000);
        assert_eq!(paged.prefetch_slots(), 1, "a window must stay a slice, not the cache");
        assert_eq!(paged.stage_start, 7);
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn paged_counts_hits_when_the_slot_survives() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-hits-{}.bin", std::process::id()));
        let r = fixture(4, 4, 4, 2);
        let container = write_container(&tmp, &r).unwrap();
        let mut paged = PagedExperts::new(container, 4, 4, 4, 8);
        for _ in 0..3 {
            paged.weights(0, 2);
        }
        let s = paged.stats();
        assert_eq!((s.hits, s.misses), (2, 1));
        assert!((s.hit_rate() - 2.0 / 3.0).abs() < 1e-12);
        std::fs::remove_file(&tmp).ok();
    }
}
