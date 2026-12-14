//! The 4-bit pager: the product's expert path.
//!
//! This is the part of the engine that exists to make the *right* number fast.
//! At batch 1 a token's cost is dominated by the bytes that have to come off
//! the drive, so an expert that is not resident is a 2.4 MB read, and the whole
//! design is about overlapping those reads with the compute that does not need
//! them yet.
//!
//! Four pieces, and the order they matter in:
//!
//! 1. **The slot cache** ([`Q4Paged`]) — a fixed number of expert blobs, held
//!    in VRAM when there is a card and in host RAM when there is not. Eviction
//!    is LRU by default, because MoE routing skew here is short-window rather
//!    than global (measured: 68.9% hits with LRU against 36.9% with aging-LFU
//!    at 1280 slots).
//! 2. **The reader pool** ([`Pool`]) — a fixed set of threads, each with its
//!    own staging buffer, so a layer's misses go out together instead of
//!    queueing behind each other.
//! 3. **The host-RAM tier** ([`RamTier`]) — the 90% working set is ~11 GB at 4
//!    bits and no 8 GiB GPU holds it. A blob that lands here survives eviction
//!    from VRAM, so a re-request promotes at a tenth of the latency instead of
//!    going back to the drive.
//! 4. **The next-layer oracle** ([`Q4Paged::with_prefetch`]) — the routing the
//!    engine already did trains a transition matrix, and the experts it expects
//!    next are read ahead into a staging window that is carved out of the cache
//!    rather than added to it.
//!
//! The CPU path has to work too (GOALS.md hard limit 3), so the same cache is
//! expressed twice: [`Tier::Host`] holds the slots in RAM and reads them
//! synchronously, [`Tier::Device`] holds them in VRAM and reads them through
//! the pool.

use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::thread;

use weaver_pager::align::AlignedBuf;
use weaver_pager::q4::{self, Layout};
use weaver_pager::store::Container;

use crate::gpu;
use crate::predict::Transition;

use super::q4::Q4Expert;
use super::source::{ExpertSource, ExpertWeights};
use super::stats::PagingStats;

/// One expert read in flight: where it will land, and whether it has landed.
pub struct Pending {
    slot: usize,
    ready: bool,
    /// RAM slot to release when the bytes arrive: the slot being filled, or the
    /// one being copied out of. Released before the expert is consumed, because
    /// after the copy lands the RAM copy is redundant.
    ram: Option<usize>,
    /// Exclusive mode, a promotion with no victim to swap in: the RAM slot is
    /// emptied (not just released) when the copy lands, so the blob lives in
    /// VRAM only.
    ram_free: bool,
    /// Exclusive mode: the VRAM victim whose bytes this job moves into RAM
    /// (`ram`) before overwriting its slot. Checked on arrival so a blob that
    /// was re-requested in the meantime is not left in both tiers.
    demoted: Option<(usize, usize)>,
}

/// Work for a reader thread.
///
/// A promotion and a read both end in the same place — `blob` bytes of VRAM — so
/// the difference belongs here rather than in two paths through the cache.
enum Job {
    /// Read `idx` off the drive, keep a copy in RAM at `ram` when non-zero, and
    /// copy into VRAM at `dst`.
    ///
    /// `demote` (exclusive mode) is a RAM address: the victim currently in VRAM
    /// at `dst` is copied out there *before* the new blob overwrites it. Same
    /// thread, in order, so the victim's bytes cannot be lost to the overwrite.
    Disk { idx: u32, ram: u64, dst: u64, demote: u64 },
    /// Copy an already-resident RAM blob at `src` into VRAM at `dst`.
    ///
    /// `swap` (exclusive mode): the victim in VRAM at `dst` takes the RAM slot
    /// the promoted blob leaves — out to the staging buffer, promoted blob in,
    /// victim written to `src` — so a promotion costs no second RAM slot.
    Promote { idx: u32, src: u64, dst: u64, swap: bool },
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
    /// Users in flight: a reader filling it, a copy to VRAM, a CPU expert
    /// reading it (`WEAVER_CPU_EXPERTS`). A count, because a CPU read and a
    /// background promotion of the same blob overlap. A slot with users must
    /// never be chosen as a victim, or a blob would be overwritten mid-read.
    busy: Vec<u8>,
    /// CPU-served hits since the blob landed (`WEAVER_CPU_PROMOTE=2` promotes
    /// on the second).
    host_hits: Vec<u8>,
    /// Slots `0..grown` have been handed out at least once. The arena is a lazy
    /// mapping, so only these are real memory; the rest is address space.
    grown: usize,
    /// The tier keeps `budget::RAM_TIER_HEADROOM` free for the rest of the
    /// machine for as long as it lives, not just when it was sized: memory taken
    /// later (a long prefill's buffers, the user's desktop) is what pushed a 32k
    /// run to 2.1 GiB free with the tier full. Every `CHECK_EVERY` claims it reads
    /// `MemAvailable`; under the headroom it stops growing and hands its top
    /// slots back to the OS until the deficit is covered, and it grows again
    /// only once there is `REGROW_MARGIN` beyond the headroom.
    room: bool,
    since_check: usize,
    /// Reads `MemAvailable`. `None` turns the guard off (unit tests).
    probe: Option<fn() -> Option<u64>>,
    /// Slots `0..populated` have been handed to the helper to fault in ahead of
    /// use. A lazy arena faults ~400 pages the first time a 1.6 MB slot is
    /// written, and on the decode path that cost 8% on the 35B (24.2 -> 22.3
    /// tok/s, interleaved A/B); faulting `AHEAD` slots in advance on a helper
    /// thread takes it off that path. The helper stops while `room` is false.
    populated: usize,
    ahead: Option<(std::sync::mpsc::Sender<(usize, usize)>, thread::JoinHandle<()>)>,
    room_flag: Arc<std::sync::atomic::AtomicBool>,
}

const AHEAD: usize = 64;

impl Drop for RamTier {
    fn drop(&mut self) {
        // The helper holds raw addresses into the arena: it must be gone first.
        if let Some((tx, join)) = self.ahead.take() {
            drop(tx);
            let _ = join.join();
        }
    }
}

const CHECK_EVERY: usize = 32;
const REGROW_MARGIN: u64 = 512 << 20;
/// Freed beyond the deficit, so one check frees enough for a while.
const SHRINK_SLACK: u64 = 256 << 20;

impl RamTier {
    fn new(blob: usize, capacity: usize) -> Self {
        Self {
            arena: AlignedBuf::lazy(blob * capacity),
            blob,
            resident: vec![None; capacity],
            busy: vec![0; capacity],
            host_hits: vec![0; capacity],
            grown: 0,
            room: true,
            since_check: usize::MAX,
            probe: if cfg!(test) { None } else { Some(crate::budget::mem_available_bytes) },
            populated: 0,
            ahead: None,
            room_flag: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        }
    }

    /// Keep `AHEAD` slots beyond `grown` faulted in, on a helper thread.
    fn prefault(&mut self) {
        if self.probe.is_none() || !self.room || !self.arena.is_mapped() {
            return;
        }
        if self.populated >= self.grown + AHEAD / 2 || self.populated >= self.cap() {
            return;
        }
        if self.ahead.is_none() {
            let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
            let room = self.room_flag.clone();
            let join = thread::Builder::new()
                .name("weaver-ram-prefault".into())
                .spawn(move || {
                    for (addr, len) in rx {
                        if room.load(std::sync::atomic::Ordering::Relaxed) {
                            weaver_pager::align::populate_range(addr, len, true);
                        }
                    }
                })
                .ok();
            match join {
                Some(j) => self.ahead = Some((tx, j)),
                None => return,
            }
        }
        let from = self.populated.max(self.grown);
        let to = (from + AHEAD).min(self.cap());
        if let Some((tx, _)) = &self.ahead {
            let _ = tx.send((self.addr(from) as usize, (to - from) * self.blob));
        }
        self.populated = to;
    }

    /// Slots that hold memory (handed out at least once).
    fn grown(&self) -> usize {
        self.grown
    }

    /// The next never-used slot, if the machine can spare its memory.
    fn grow(&mut self) -> Option<usize> {
        if !self.room || self.grown >= self.resident.len() {
            return None;
        }
        self.grown += 1;
        self.prefault();
        Some(self.grown - 1)
    }

    /// Every `CHECK_EVERY` calls, compare `MemAvailable` to the headroom and
    /// shrink or allow growth. Cheap: one small `/proc` read per 32 claims.
    fn watch(&mut self) {
        let Some(probe) = self.probe else { return };
        if self.since_check < CHECK_EVERY {
            self.since_check += 1;
            return;
        }
        self.since_check = 0;
        let Some(avail) = probe() else { return };
        let head = crate::budget::ram_tier_headroom();
        if avail < head {
            self.room = false;
            self.room_flag.store(false, std::sync::atomic::Ordering::Relaxed);
            self.shrink((head - avail + SHRINK_SLACK) as usize);
        } else if avail >= head + REGROW_MARGIN {
            self.room = true;
            self.room_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Return up to `bytes` to the OS by dropping the top slots. Stops at a slot
    /// in flight (its bytes are being written or read); the next check retries.
    /// Returns the slots dropped.
    fn shrink(&mut self, bytes: usize) -> usize {
        let want = bytes.div_ceil(self.blob);
        let mut dropped = 0;
        while dropped < want && self.grown > 0 {
            let s = self.grown - 1;
            if self.busy[s] != 0 {
                break;
            }
            self.resident[s] = None;
            self.arena.discard(s * self.blob, self.blob);
            self.grown -= 1;
            dropped += 1;
        }
        // Faulted-in slots beyond the top are memory too. The whole tail, not just
        // `grown..populated`: a prefault already running when `room` went false
        // can land after this, and the next shrink must catch it.
        if self.grown < self.cap() {
            self.arena.discard(self.grown * self.blob, (self.cap() - self.grown) * self.blob);
        }
        self.populated = self.grown;
        dropped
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

    /// A settled copy of `(layer, expert)`. A slot in flight is not offered: it
    /// is being filled or rewritten, so its bytes are not the blob yet.
    fn find(&self, layer: usize, expert: usize) -> Option<usize> {
        self.resident
            .iter()
            .enumerate()
            .position(|(i, r)| {
                self.busy[i] == 0 && matches!(r, Some((l, e, _)) if *l == layer && *e == expert)
            })
    }

    /// Exclusive mode: claim a slot to receive the VRAM victim `old`
    /// (`(layer, expert, hits, tick)`), keeping its recency so the tier's LRU
    /// order is the real one. `None` when there is nothing to keep or every slot
    /// is in flight (the victim is then simply dropped).
    fn demote_claim(&mut self, old: Option<(usize, usize, u32, u64)>) -> Option<(usize, u64, (usize, usize))> {
        let (l, e, _, t) = old?;
        // One copy only: a stale duplicate is replaced, not kept beside it.
        if let Some(s) = self.find(l, e) {
            self.clear(s);
        }
        let rs = self.claim(l, e, t)?;
        Some((rs, self.addr(rs), (l, e)))
    }

    /// Empty a slot (exclusive mode: the blob moved up to VRAM).
    fn clear(&mut self, slot: usize) {
        self.resident[slot] = None;
        self.busy[slot] = 0;
        self.host_hits[slot] = 0;
    }

    /// Slots occupied by settled blobs.
    #[cfg(test)]
    fn used(&self) -> usize {
        self.resident.iter().filter(|r| r.is_some()).count()
    }

    fn touch(&mut self, slot: usize, tick: u64) {
        if let Some(r) = self.resident[slot].as_mut() {
            r.2 = tick;
        }
    }

    /// Claim a slot for `(layer, expert)`: an empty one, else the least recently
    /// used. `None` when every slot is in flight — refusing beats corrupting.
    fn claim(&mut self, layer: usize, expert: usize, tick: u64) -> Option<usize> {
        self.watch();
        let g = self.grown;
        let slot = (0..g)
            .find(|&i| self.resident[i].is_none() && self.busy[i] == 0)
            .or_else(|| self.grow())
            .or_else(|| {
                self.resident[..g]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.busy[*i] == 0)
                    .min_by_key(|(_, r)| r.map(|(_, _, t)| t).unwrap_or(0))
                    .map(|(i, _)| i)
            })?;
        self.resident[slot] = Some((layer, expert, tick));
        self.busy[slot] = 1;
        self.host_hits[slot] = 0;
        Some(slot)
    }

    fn acquire(&mut self, slot: usize) {
        self.busy[slot] += 1;
    }

    fn release(&mut self, slot: usize) {
        self.busy[slot] = self.busy[slot].saturating_sub(1);
    }
}

/// `WEAVER_CPU_MMAP=1` (with `WEAVER_CPU_EXPERTS`): the page cache is the host
/// tier. Misses are read buffered (so they stay in the page cache), and an
/// expert the card does not hold but whose pages are all cached is computed on
/// the CPU straight from a shared read-only mapping of the container: no
/// arena, no copy, nothing anonymous for the OOM killer to count. The kernel
/// sizes and evicts it; a page dropped mid-compute faults back in (slow, still
/// correct).
pub(crate) struct MapTier {
    base: usize,
    len: usize,
    page: usize,
}

mod mapsys {
    use core::ffi::c_void;
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        pub fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
        pub fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
        pub fn sysconf(name: i32) -> i64;
    }
}

fn cpu_mmap_requested() -> bool {
    std::env::var("WEAVER_CPU_MMAP").map(|v| v == "1").unwrap_or(false)
}

impl MapTier {
    fn open(path: &std::path::Path) -> Option<(Self, std::fs::File)> {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(path).ok()?;
        let len = f.metadata().ok()?.len() as usize;
        // SAFETY: a fresh read-only shared mapping of a file we keep open; the
        // container is never written while the engine runs.
        let p = unsafe { mapsys::mmap(std::ptr::null_mut(), len, 1 /* PROT_READ */, 1 /* MAP_SHARED */, f.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return None;
        }
        // SAFETY: the range was just mapped. MADV_RANDOM: no fault readahead.
        unsafe {
            mapsys::madvise(p, len, 1);
            mapsys::posix_fadvise(f.as_raw_fd(), 0, 0, 1 /* POSIX_FADV_RANDOM */);
        }
        let page = unsafe { mapsys::sysconf(30 /* _SC_PAGESIZE */) }.max(4096) as usize;
        Some((MapTier { base: p as usize, len, page }, f))
    }

    /// Every page of `[off, off + n)` is in the page cache.
    fn cached(&self, off: usize, n: usize) -> bool {
        if off + n > self.len || off % self.page != 0 {
            return false;
        }
        let pages = n.div_ceil(self.page);
        let mut v = vec![0u8; pages];
        // SAFETY: the range lies inside the mapping (checked above) and is page aligned.
        let r = unsafe { mapsys::mincore((self.base + off) as *mut core::ffi::c_void, n, v.as_mut_ptr()) };
        r == 0 && v.iter().all(|b| b & 1 == 1)
    }
}

impl Drop for MapTier {
    fn drop(&mut self) {
        // SAFETY: unmapping what `open` mapped; no slice into it outlives the pager.
        unsafe { mapsys::munmap(self.base as *mut core::ffi::c_void, self.len) };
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
    /// Joined in `Drop` before the slot allocation is freed: a reader can still
    /// have a queued job (a prefetch, or a demand read whose layer was abandoned)
    /// and its `copy_in` would then land in memory the allocator has already
    /// handed to somebody else.
    joins: Vec<thread::JoinHandle<()>>,
}

/// Reader-thread I/O split: nanoseconds in `pread` vs host->device copy,
/// summed over all readers. Two relaxed atomic adds per miss — invisible next
/// to a millisecond read — and the only way to tell a slow drive from a copy.
static READ_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static COPY_NS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `(pread_ns, copy_ns)` across all reader threads since process start.
pub fn reader_io_ns() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (READ_NS.load(Relaxed), COPY_NS.load(Relaxed))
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
/// Expert slots on a second card, computed where they sit (`gpu::peer_moe`).
/// With card 0 it forms one cache with no copies twice: what card 0 evicts
/// moves here, and a decode miss that finds its expert here costs a few KB of
/// activations each way instead of a 1.6 MB read.
struct PeerTier {
    base: u64,
    blob: usize,
    /// `(layer, expert, last_tick)`. A slot the loader is still filling holds
    /// its expert with tick `u64::MAX` (never the eviction choice) and is not
    /// in `index` until its bytes have landed.
    resident: Vec<Option<(usize, usize, u64)>>,
    index: HashMap<(usize, usize), usize>,
    /// The loader's reports: `(slot, layer, expert)` once a blob has landed.
    landed: Option<Receiver<(usize, usize, usize)>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    loader: Option<thread::JoinHandle<()>>,
}

impl Drop for PeerTier {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = self.loader.take() {
            let _ = h.join();
        }
    }
}

impl PeerTier {
    /// Take what the loader has finished into the index.
    fn drain(&mut self) {
        let Some(rx) = self.landed.as_ref() else { return };
        let mut done = false;
        loop {
            match rx.try_recv() {
                Ok((slot, layer, expert)) => {
                    if self.index.contains_key(&(layer, expert)) {
                        // A demotion got there first: the slot is spare.
                        self.resident[slot] = None;
                    } else {
                        self.resident[slot] = Some((layer, expert, 0));
                        self.index.insert((layer, expert), slot);
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            }
        }
        if done {
            // Slots the loader never reached (it stopped early) are free again.
            for r in self.resident.iter_mut() {
                if matches!(r, Some((_, _, u64::MAX))) {
                    *r = None;
                }
            }
            self.landed = None;
        }
    }

    fn find(&self, layer: usize, expert: usize) -> Option<usize> {
        self.index.get(&(layer, expert)).copied()
    }

    fn addr(&self, slot: usize) -> u64 {
        self.base + (slot * self.blob) as u64
    }

    fn touch(&mut self, slot: usize, tick: u64) {
        if let Some(r) = self.resident[slot].as_mut() {
            r.2 = tick;
        }
    }

    /// An empty slot, else the least recently used, now holding `(layer, expert)`.
    fn claim(&mut self, layer: usize, expert: usize, tick: u64) -> usize {
        let slot = self.resident.iter().position(|r| r.is_none()).unwrap_or_else(|| {
            // The loader's pending slots carry tick u64::MAX: never chosen while
            // a filled one exists.
            self.resident
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| r.map_or(0, |x| x.2))
                .map_or(0, |(i, _)| i)
        });
        if matches!(self.resident[slot], Some((_, _, u64::MAX))) {
            // Every slot is still being filled: nothing to give up yet.
            return usize::MAX;
        }
        if let Some((l, e, _)) = self.resident[slot] {
            self.index.remove(&(l, e));
        }
        self.resident[slot] = Some((layer, expert, tick));
        self.index.insert((layer, expert), slot);
        slot
    }
}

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
    /// Optional second card (`with_peer`).
    peer: Option<PeerTier>,
    /// Experts computed on the second card, and those moved there.
    pub peer_hits: u64,
    pub peer_moves: u64,
    /// Exclusive RAM tier (the default; `WEAVER_RAM_MODE=inclusive` restores the old
    /// copy-on-read tier): a blob lives in VRAM or
    /// in RAM, not both. VRAM evictions are demoted into RAM, promotions empty
    /// the RAM slot, and drive reads no longer also write RAM, so the distinct
    /// capacity is VRAM slots + RAM slots rather than whichever is larger.
    exclusive: bool,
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
    /// Per slot: a staged blob that has been used at least once (its bytes paid
    /// for themselves, so overwriting it is not waste).
    stage_used: Vec<bool>,
    /// Per slot: whether it is in the staging window. Starts as `[stage_start,
    /// cap)`; the router path swaps a used staged slot with the coldest cache
    /// slot (`promote`), so the window is a set rather than a range.
    is_stage: Vec<bool>,
    n_layers: usize,
    /// Router-lookahead prefetch (`with_router_prefetch`): the staging window is
    /// filled from [`ExpertSource::hint_layer`] instead of the transition matrix.
    router: bool,
    /// The latest hint, `(layer, experts)`, held until the current layer's own
    /// demand reads have been queued, so a guess never queues ahead of a blob
    /// this layer is about to block on.
    ///
    /// Up to two: the next layer's and, when the caller looks two layers ahead,
    /// the one after. Both are queued at `begin_layer`, nearest first.
    hint: Vec<(usize, Vec<u32>)>,
    /// The layer `begin_layer` last ran for. A staged blob for a later layer is
    /// still on its way to being used and must not be overwritten.
    last_begun: usize,
    /// Blobs `prefetch_layer` reserved whose layer has not begun yet.
    spec: std::collections::HashSet<u32>,
    /// Speculative blobs their layer did not want: still being read, released
    /// to the cache (unreserved, resident) the moment they land.
    orphans: std::collections::HashSet<u32>,
    /// Per layer, what the last chunk's tail routed to: `(expert, rows)`.
    recent: std::collections::HashMap<usize, Vec<(u32, u32)>>,
    /// Hand experts out in request order rather than as they land: what the
    /// caller sums is then in a fixed order and a prompt gives the same bits on
    /// every run. Off by default (it gives up overlapping an early expert's
    /// compute with a late one's read, ~20% of decode at 32k); on with
    /// `WEAVER_DETERMINISTIC=1` or `set_request_order`.
    request_order: bool,
    /// Decode-phase access trace (`trace_to`): one `layer expert` line per
    /// demand access, for offline policy simulation. `None` (the default) costs
    /// one branch per access; a set file gets a buffered line each.
    trace: Option<std::io::BufWriter<std::fs::File>>,
    /// Set only inside `begin_layer_host`: a RAM-tier hit is served from host
    /// RAM (computed on the CPU by the caller) instead of being promoted.
    host_mode: bool,
    /// The current layer's host-served experts: `(layer, expert, ram slot)`.
    /// Their RAM slots stay busy (not evictable) until the next `begin_layer*`.
    /// `(layer, expert, ram slot or None for the mapping, host address)`.
    host_now: Vec<(usize, u32, Option<usize>, u64)>,
    /// `WEAVER_CPU_MMAP`: the container mapped, the page cache as the host tier.
    map: Option<MapTier>,
    /// CPU-served experts that came from the mapping (stats).
    pub map_hits: u64,
    /// Background promotions of CPU-served experts (`WEAVER_CPU_PROMOTE`):
    /// blob indices whose VRAM slot stays reserved until the copy has landed
    /// (swept at each `begin_layer`) or a demand request consumed it.
    bg_promote: Vec<u32>,
    /// 0: a CPU-served expert stays in RAM only; 1: it is also promoted to the
    /// card in the background; 2: promoted on its second CPU-served hit.
    cpu_promote: u8,
    /// Background promotions issued (stats).
    pub bg_promotes: u64,
}

/// `WEAVER_CPU_PROMOTE=0|1|2` (default 1): see `Q4Paged::cpu_promote`.
fn cpu_promote_policy() -> u8 {
    std::env::var("WEAVER_CPU_PROMOTE").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// `WEAVER_DETERMINISTIC=1`: bit-reproducible runs, at the cost of overlap.
fn deterministic_requested() -> bool {
    std::env::var("WEAVER_DETERMINISTIC").map(|v| v == "1").unwrap_or(false)
}

impl Q4Paged {
    /// `cap` cached experts; `use_gpu` is a request, not a requirement.
    /// Hand experts out in request order (bit-reproducible) or as they land.
    pub fn set_request_order(&mut self, on: bool) {
        self.request_order = on;
    }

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
        let (map, map_file) = if use_dev && cpu_mmap_requested() {
            match MapTier::open(container.path()) {
                Some((m, f)) => (Some(m), Some(Arc::new(f))),
                None => (None, None),
            }
        } else {
            (None, None)
        };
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
            let mut joins = Vec::with_capacity(readers);
            for _ in 0..readers {
                let (tx, rx) = channel::<Job>();
                jobs.push(tx);
                let c = Arc::clone(&container);
                let bf = map_file.clone();
                let out = done_tx.clone();
                joins.push(thread::spawn(move || {
                    // On the chosen card, before the pin and the copy stream.
                    gpu::bind_thread();
                    let mut buf = AlignedBuf::new(blob);
                    // SAFETY: declared after `buf`, so it is dropped first and
                    // the pages are unlocked before the buffer is freed, on
                    // every way out of this thread.
                    let _pin = unsafe { gpu::HostPin::new(buf.as_mut_ptr(), blob) };
                    let buf_pinned = _pin.pinned();
                    // Each reader on its own copy stream: on the shared one,
                    // every reader's sync also waited for the other readers'
                    // copies. `WEAVER_READER_COPY=old` keeps the shared stream.
                    let own = std::env::var("WEAVER_READER_COPY").map(|v| v != "old").unwrap_or(true);
                    let put = |dst: u64, src: &[u8], pinned: bool| {
                        if own {
                            gpu::copy_in_reader(dst, src, pinned)
                        } else {
                            gpu::copy_in(dst, src)
                        }
                    };
                    while let Ok(job) = rx.recv() {
                        let (idx, ok) = match job {
                            Job::Disk { idx, ram, dst, demote } => {
                                let t0 = std::time::Instant::now();
                                // With the mapping as the host tier, misses go
                                // through the page cache so they stay there.
                                let read = match &bf {
                                    Some(f) => {
                                        use std::os::unix::fs::FileExt;
                                        let off = c.meta(idx).offset;
                                        f.read_exact_at(&mut buf.as_mut_slice()[..blob], off).is_ok()
                                    }
                                    None => c.read_blob(idx, &mut buf).is_ok(),
                                };
                                READ_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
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
                                let t1 = std::time::Instant::now();
                                let mut ok = read;
                                if ok && demote != 0 {
                                    // SAFETY: `demote` is a RAM slot claimed for
                                    // this victim and marked busy.
                                    let out = unsafe {
                                        std::slice::from_raw_parts_mut(demote as *mut u8, blob)
                                    };
                                    ok = gpu::copy_out(out, dst);
                                }
                                let ok = ok && put(dst, buf.as_slice(), buf_pinned);
                                COPY_NS.fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                                (idx, ok)
                            }
                            Job::Promote { idx, src, dst, swap } => {
                                // SAFETY: as above; a promoted slot is busy until
                                // this reader reports, so its bytes are stable.
                                let from = unsafe {
                                    std::slice::from_raw_parts_mut(src as *mut u8, blob)
                                };
                                if swap {
                                    // Victim out first, promoted blob in, then
                                    // the victim takes the RAM slot.
                                    let ok = gpu::copy_out(buf.as_mut_slice(), dst)
                                        && put(dst, from, false);
                                    if ok {
                                        from.copy_from_slice(buf.as_slice());
                                    }
                                    (idx, ok)
                                } else {
                                    (idx, put(dst, from, false))
                                }
                            }
                        };
                        if out.send((idx, ok)).is_err() {
                            return;
                        }
                    }
                }));
            }
            (
                Tier::Device {
                    base,
                    pool: Pool {
                        jobs,
                        done,
                        next: 0,
                        joins,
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
            request_order: deterministic_requested(),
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
            peer: None,
            peer_hits: 0,
            peer_moves: 0,
            exclusive: false,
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
            router: false,
            hint: Vec::new(),
            last_begun: usize::MAX,
            spec: std::collections::HashSet::new(),
            orphans: std::collections::HashSet::new(),
            recent: std::collections::HashMap::new(),
            stage_start: cap,
            stage_m: 0,
            stage_used: Vec::new(),
            is_stage: Vec::new(),
            n_layers,
            trace: None,
            host_mode: false,
            host_now: Vec::new(),
            map,
            map_hits: 0,
            bg_promote: Vec::new(),
            cpu_promote: cpu_promote_policy(),
            bg_promotes: 0,
        }
    }

    /// Record every demand access to `path` from now on (started after prefill
    /// by instruments that want a decode-only trace). One line per access:
    /// `layer expert`. The buffered writer flushes on drop; a killed run loses
    /// only the tail still in the buffer.
    pub fn trace_to(&mut self, path: impl AsRef<std::path::Path>) {
        let f = std::fs::File::create(path.as_ref()).expect("create expert trace");
        self.trace = Some(std::io::BufWriter::new(f));
    }

    /// Prefetch `m` predicted next-layer experts into a staging window.
    ///
    /// The window is **carved out of** the cache, not added to it: the top `m`
    /// slots become staging and `victim` stops handing them out, because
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
        self.stage_used = vec![false; self.cap];
        self.is_stage = (0..self.cap).map(|s| s >= self.stage_start).collect();
        self.prefetch = Some(Transition::new(self.n_experts));
        self
    }

    /// Prefetch from the router lookahead: the model hands the pager its
    /// prediction of the next layer's experts (layer `L+1`'s router applied to
    /// the residual after layer `L`'s attention), and the predicted experts that
    /// are not resident are read into a staging window of `m` slots.
    ///
    /// Same window, guardrail and waste accounting as [`Self::with_prefetch`];
    /// only the predictor differs. `m` should cover two layers' worth of reads,
    /// because a layer's staged blobs are protected until that layer has run.
    pub fn with_router_prefetch(mut self, m: usize) -> Self {
        if m == 0 || self.cap < 4 {
            return self;
        }
        let m = m.min((self.cap / 8).max(1)).min(self.cap - 1);
        self.stage_start = self.cap - m;
        self.stage_m = m;
        self.stage_used = vec![false; self.cap];
        self.is_stage = (0..self.cap).map(|s| s >= self.stage_start).collect();
        self.router = true;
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
        // The CPU build: its slots are a small working set (64) and every miss
        // was a drive read, 535 MB a token on the 35B. The tier sits behind
        // them, inclusive: a drive read also lands a copy here, and a miss
        // that finds one copies 1.6 MB from RAM instead of reading the SSD.
        if cap > 0 && matches!(self.tier, Tier::Host) {
            self.ram = Some(RamTier::new(self.layout.blob_bytes(), cap));
            self.exclusive = false;
            return self;
        }
        if cap > 0 && matches!(self.tier, Tier::Device { .. }) {
            self.ram = Some(RamTier::new(self.layout.blob_bytes(), cap));
            // Exclusive by default: 35B at 99.6k real text, 6 GiB, 19.5 tok/s against
            // 14.3 inclusive and 12.5 with no tier (GOALS.md, 2026-12-01).
            self.exclusive = std::env::var("WEAVER_RAM_MODE").map(|v| v != "inclusive").unwrap_or(true);
        }
        self
    }

    /// A second card as an expert tier: its memory (`gpu::peer_budget`) for
    /// slots, computed there. Card `dev` may be the main card itself (a separate
    /// arena, for testing the path on one GPU). A no-op off the GPU path or when
    /// the card cannot be opened.
    pub fn with_peer(mut self, dev: i32) -> Self {
        if !self.on_gpu() || !gpu::peer_init(dev) {
            return self;
        }
        let blob = self.layout.blob_bytes();
        let bytes = gpu::peer_budget(gpu::peer_free_bytes().unwrap_or(0));
        let n = ((bytes / blob as u64) as usize).min(self.n_layers * self.n_experts);
        if n == 0 {
            return self;
        }
        let Some(base) = gpu::peer_alloc(n * blob) else { return self };
        let mut tier = PeerTier {
            base,
            blob,
            resident: vec![None; n],
            index: HashMap::new(),
            landed: None,
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            loader: None,
        };
        // Fill it now, in the background, instead of only with what card 0
        // evicts (which, at a 99% hit rate, is almost nothing: measured 0.3
        // experts a token on the 35B). Two cards that hold the whole model
        // then read nothing from the drive once this is done. Layers are
        // filled back to front: card 0 meets the front layers first, so it
        // takes those on demand while the loader works from the other end.
        // `WEAVER_PEER_FILL=0` keeps the eviction-only behaviour.
        if std::env::var("WEAVER_PEER_FILL").map(|v| v != "0").unwrap_or(true) {
            let total = self.n_layers * self.n_experts;
            let plan: Vec<(usize, u32)> = (0..total.min(n))
                .map(|k| (k, (total - 1 - k) as u32))
                .collect();
            for &(slot, idx) in &plan {
                let (l, e) = (idx as usize / self.n_experts, idx as usize % self.n_experts);
                tier.resident[slot] = Some((l, e, u64::MAX));
            }
            let (tx, rx) = channel();
            let (container, stop, ne) = (Arc::clone(&self.container), Arc::clone(&tier.stop), self.n_experts);
            let loader = thread::Builder::new().name("weaver-peer-fill".into()).spawn(move || {
                let mut buf = AlignedBuf::new(blob);
                for (slot, idx) in plan {
                    if stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    if container.read_blob(idx, &mut buf).is_err()
                        || !gpu::peer_copy_in(base + (slot * blob) as u64, &buf.as_slice()[..blob])
                    {
                        return;
                    }
                    if tx.send((slot, idx as usize / ne, idx as usize % ne)).is_err() {
                        return;
                    }
                }
            });
            if let Ok(h) = loader {
                tier.landed = Some(rx);
                tier.loader = Some(h);
            } else {
                tier.resident.iter_mut().for_each(|r| *r = None);
            }
        }
        self.peer = Some(tier);
        self
    }

    pub fn peer_slots(&self) -> usize {
        self.peer.as_ref().map_or(0, |p| p.resident.len())
    }

    /// Card 0 is about to refill `slot`, which holds `(layer, expert)`: move the
    /// expert to the second card instead of dropping it.
    fn demote_to_peer(&mut self, slot: usize, layer: usize, expert: usize) {
        let src = self.dev_base(slot);
        let tick = self.tick;
        let Some(p) = self.peer.as_mut() else { return };
        p.drain();
        if p.find(layer, expert).is_some() {
            return;
        }
        let ps = p.claim(layer, expert, tick);
        if ps == usize::MAX {
            return;
        }
        if gpu::peer_from_main(p.addr(ps), src, p.blob) {
            self.peer_moves += 1;
        } else {
            // The copy failed: the slot must not claim an expert it lacks.
            p.resident[ps] = None;
            p.index.remove(&(layer, expert));
        }
    }

    /// Switch the RAM tier between inclusive (false) and exclusive (true).
    /// Only before the first access.
    pub fn set_ram_exclusive(&mut self, on: bool) {
        self.exclusive = on && self.ram.is_some();
    }

    pub fn ram_exclusive(&self) -> bool {
        self.exclusive
    }

    pub fn ram_cap(&self) -> usize {
        self.ram.as_ref().map(|r| r.cap()).unwrap_or(0)
    }

    pub fn ram_bytes(&self) -> usize {
        self.ram.as_ref().map(|r| r.bytes()).unwrap_or(0)
    }

    /// RAM-tier slots actually holding memory. The tier grows into its cap only
    /// while the machine keeps `budget::RAM_TIER_HEADROOM` free.
    pub fn ram_grown(&self) -> usize {
        self.ram.as_ref().map(|r| r.grown()).unwrap_or(0)
    }

    /// Settled blobs held in the RAM tier.
    pub fn ram_resident(&self) -> usize {
        self.ram.as_ref().map(|r| r.resident.iter().flatten().count()).unwrap_or(0)
    }

    /// Fill host slot `slot` with `(layer, expert)`: from the RAM tier when it
    /// holds a copy, else from the drive, keeping a copy in the tier.
    fn host_fill(&mut self, slot: usize, layer: usize, expert: usize, tick: u64) {
        if !self.ram_fill(slot, layer, expert, tick) {
            self.disk_fill(layer, &[(slot, expert)], tick);
        }
    }

    /// Copy `(layer, expert)` into host slot `slot` from the RAM tier. False
    /// when the tier does not hold it.
    fn ram_fill(&mut self, slot: usize, layer: usize, expert: usize, tick: u64) -> bool {
        let blob = self.layout.blob_bytes();
        let hit = self.ram.as_mut().and_then(|r| {
            r.find(layer, expert).map(|rs| {
                r.touch(rs, tick);
                r.addr(rs)
            })
        });
        let Some(src) = hit else { return false };
        // SAFETY: the RAM slot holds this blob and nothing writes it here.
        let from = unsafe { std::slice::from_raw_parts(src as *const u8, blob) };
        self.host_slots[slot].as_mut_slice()[..blob].copy_from_slice(from);
        self.stats.ram_hits += 1;
        true
    }

    /// Read `(slot, expert)` pairs of `layer` from the drive, all at once (an
    /// NVMe drive serves a handful of reads in about the time of one), and keep
    /// a copy of each in the RAM tier.
    fn disk_fill(&mut self, layer: usize, todo: &[(usize, usize)], tick: u64) {
        let n_experts = self.n_experts;
        let container = &self.container;
        let mut want: Vec<Option<u32>> = vec![None; self.host_slots.len()];
        for &(s, e) in todo {
            want[s] = Some((layer * n_experts + e) as u32);
        }
        let jobs: Vec<(u32, &mut AlignedBuf)> = self
            .host_slots
            .iter_mut()
            .zip(want)
            .filter_map(|(buf, idx)| idx.map(|i| (i, buf)))
            .collect();
        let read = |idx: u32, buf: &mut AlignedBuf| {
            container
                .read_blob(idx, buf)
                .unwrap_or_else(|e| panic!("read expert blob {idx} (layer {layer}): {e}"))
        };
        let bytes: usize = if jobs.len() == 1 {
            jobs.into_iter().map(|(i, b)| read(i, b)).sum()
        } else {
            std::thread::scope(|sc| {
                let hs: Vec<_> = jobs.into_iter().map(|(i, b)| sc.spawn(move || read(i, b))).collect();
                hs.into_iter().map(|h| h.join().expect("expert read thread")).sum()
            })
        };
        self.stats.bytes_read += bytes as u64;
        self.stats.misses += todo.len() as u64;
        let blob = self.layout.blob_bytes();
        for &(s, e) in todo {
            if let Some(r) = self.ram.as_mut() {
                if let Some(rs) = r.claim(layer, e, tick) {
                    // SAFETY: a claimed slot is ours until released.
                    let to = unsafe { std::slice::from_raw_parts_mut(r.addr(rs) as *mut u8, blob) };
                    to.copy_from_slice(&self.host_slots[s].as_slice()[..blob]);
                    r.release(rs);
                }
            }
        }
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
        for i in 0..self.cap {
            if !self.in_stage(i) && self.resident[i].is_none() && !self.reserved[i] {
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
            .filter(|(i, _)| !self.in_stage(*i) && !self.reserved[*i])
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
        let old = self.resident[slot];
        let idx = self.blob_index(layer, expert);

        if matches!(self.tier, Tier::Host) {
            self.host_fill(slot, layer, expert, tick);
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
            // SAFETY: the slot holds this blob; nothing else touches it here.
            let from = unsafe { std::slice::from_raw_parts_mut(src as *mut u8, blob) };
            let dev = self.dev_base(slot);
            if self.exclusive {
                // Swap: the victim goes out to the staging copy, the promoted
                // blob in, and the victim takes the RAM slot (or it is emptied
                // when there was no victim).
                let rs = self.ram.as_ref().and_then(|r| r.find(layer, expert)).expect("promoted slot");
                let mut tmp = AlignedBuf::new(blob);
                if old.is_some() {
                    assert!(gpu::copy_out(tmp.as_mut_slice(), dev), "expert d2h failed");
                }
                assert!(gpu::copy_in(dev, from), "expert h2d failed");
                if let Some((ol, oe, _, ot)) = old {
                    from.copy_from_slice(tmp.as_slice());
                    if let Some(r) = self.ram.as_mut() {
                        r.resident[rs] = Some((ol, oe, ot));
                    }
                } else if let Some(r) = self.ram.as_mut() {
                    r.clear(rs);
                }
            } else {
                assert!(gpu::copy_in(dev, from), "expert h2d failed");
            }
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
        if self.exclusive {
            // The victim moves down to RAM before its slot is overwritten.
            if let Some((rs, addr, _)) = self.ram.as_mut().and_then(|r| r.demote_claim(old)) {
                // SAFETY: claimed (busy) slot, written in full.
                let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, blob) };
                assert!(gpu::copy_out(out, self.dev_base(slot)), "expert d2h failed");
                if let Some(r) = self.ram.as_mut() {
                    r.release(rs);
                }
            }
        }
        assert!(gpu::copy_in(self.dev_base(slot), stage.as_slice()), "expert h2d failed");
        self.stats.bytes_read += bytes as u64;
        self.stats.misses += 1;

        // Keep a copy, so the next request for this blob is a promotion.
        // (Exclusive mode keeps none: the victim was demoted instead.)
        let claim = match self.ram.as_mut() {
            Some(r) if !self.exclusive => r.claim(layer, expert, tick).map(|rs| (rs, r.addr(rs))),
            _ => None,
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

    /// `layer` is beginning with `wanted`: its speculative reads that it wants
    /// become ordinary demand reads; the rest are released to the cache, now if
    /// they have landed and on arrival if not.
    fn settle_spec(&mut self, layer: usize, wanted: &[u32]) {
        if self.spec.is_empty() {
            return;
        }
        let mine: Vec<u32> = self
            .spec
            .iter()
            .copied()
            .filter(|&idx| idx as usize / self.n_experts == layer)
            .collect();
        for idx in mine {
            self.spec.remove(&idx);
            let e = (idx as usize % self.n_experts) as u32;
            if wanted.contains(&e) {
                continue;
            }
            match self.pending.get(&idx).map(|p| (p.ready, p.slot)) {
                Some((true, slot)) => {
                    self.pending.remove(&idx);
                    self.reserved[slot] = false;
                }
                Some((false, _)) => {
                    self.orphans.insert(idx);
                }
                None => {}
            }
        }
    }

    /// A blob arrived: mark it ready and free its RAM slot for reuse.
    fn arrived(&mut self, idx: u32) {
        if self.orphans.remove(&idx) {
            if let Some(p) = self.pending.remove(&idx) {
                self.reserved[p.slot] = false;
                self.ram_landed(idx, p.ram, p.ram_free, p.demoted);
            }
            return;
        }
        let (ram, ram_free, demoted) = match self.pending.get_mut(&idx) {
            Some(p) => {
                p.ready = true;
                (p.ram, p.ram_free, p.demoted)
            }
            None => (None, false, None),
        };
        // A staging slot is released the moment its bytes land: it is a cache
        // entry, not a promise to this layer, so the next speculative read may
        // reuse it. Demand slots keep `reserved` until consumption — stealing one
        // early would turn one miss into two.
        if self.stage_m > 0 {
            if let Some(p) = self.pending.get(&idx) {
                if p.ready && self.in_stage(p.slot) {
                    self.reserved[p.slot] = false;
                }
            }
        }
        self.ram_landed(idx, ram, ram_free, demoted);
    }

    /// The RAM side of a landed job: release (or, exclusive, empty) its RAM slot,
    /// and enforce one-copy-only when the two tiers raced.
    fn ram_landed(&mut self, idx: u32, ram: Option<usize>, free: bool, demoted: Option<(usize, usize)>) {
        if !self.exclusive || self.ram.is_none() {
            if let (Some(rs), Some(r)) = (ram, self.ram.as_mut()) {
                r.release(rs);
            }
            return;
        }
        if let (Some(rs), Some(r)) = (ram, self.ram.as_mut()) {
            if free {
                r.clear(rs);
            } else {
                r.release(rs);
            }
        }
        // A demoted blob that was asked for again while its copy was in flight
        // was read from the drive into VRAM; the RAM copy is now the second one.
        if let Some((l, e)) = demoted {
            if self.find(l, e).is_some() || self.pending.contains_key(&self.blob_index(l, e)) {
                if let Some(r) = self.ram.as_mut() {
                    if let Some(s) = r.find(l, e) {
                        r.clear(s);
                    }
                }
            }
        }
        // Landed in VRAM from the drive: no RAM copy may remain.
        if ram.is_none() {
            let (l, e) = (idx as usize / self.n_experts, idx as usize % self.n_experts);
            if let Some(r) = self.ram.as_mut() {
                if let Some(s) = r.find(l, e) {
                    r.clear(s);
                }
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

    /// Queue every miss this layer is about to need, all of it at once.
    ///
    /// Split from `begin_layer` so the speculative reads are issued strictly
    /// after the demand ones: a guess must never take a reader slot ahead of a
    /// blob this layer is about to block on.
    fn demand_layer(&mut self, layer: usize, experts: &[u32]) {
        let blob = self.layout.blob_bytes() as u64;
        let tick = self.tick;
        if self.host_mode {
            // A background promotion below takes a victim slot: touch this
            // layer's resident experts first so it cannot be one of them.
            for &e in experts {
                if let Some(s) = self.find(layer, e as usize) {
                    self.touch(s);
                }
            }
        }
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
            if self.host_mode {
                // Host RAM has it and the caller computes on the CPU: no VRAM
                // slot, no PCIe copy. Busy until the next layer begins.
                let policy = self.cpu_promote;
                let hit = match self.ram.as_mut() {
                    Some(r) => r.find(layer, e).map(|rs| {
                        r.touch(rs, tick);
                        r.acquire(rs);
                        r.host_hits[rs] = r.host_hits[rs].saturating_add(1);
                        let promote = match policy {
                            1 => true,
                            2 => r.host_hits[rs] >= 2,
                            _ => false,
                        };
                        (rs, promote, r.addr(rs))
                    }),
                    None => None,
                };
                if let Some((rs, promote, src)) = hit {
                    self.stats.ram_hits += 1;
                    if let Some(t) = self.trace.as_mut() {
                        use std::io::Write;
                        writeln!(t, "{layer} {e}").ok();
                    }
                    let addr = self.ram.as_ref().map(|r| r.addr(rs)).unwrap_or(0);
                    self.host_now.push((layer, e as u32, Some(rs), addr));
                    // Also copy it to the card, off the critical path, so a hot
                    // expert does not stay on the CPU (the VRAM cache keeps its
                    // LRU dynamics). Only with room to spare: this layer's own
                    // misses must still find unreserved slots.
                    // Not in exclusive mode: there a promotion is a swap that
                    // writes the VRAM victim into this RAM slot, which the CPU
                    // is reading for this very layer.
                    let free = self.reserved.iter().filter(|r| !**r).count();
                    if promote && !self.exclusive && free > experts.len() + 1 {
                        let slot = self.victim();
                        self.reserved[slot] = true;
                        self.resident[slot] = Some((layer, e, 0, tick));
                        if let Some(r) = self.ram.as_mut() {
                            r.acquire(rs);
                            r.host_hits[rs] = 0;
                        }
                        self.pending.insert(idx, Pending { slot, ready: false, ram: Some(rs), ram_free: false, demoted: None });
                        let dst = self.dev_base(slot);
                        if let Tier::Device { pool, .. } = &mut self.tier {
                            pool.submit(Job::Promote { idx, src, dst, swap: false });
                        }
                        self.bg_promote.push(idx);
                        self.bg_promotes += 1;
                    }
                    continue;
                }
                let mapped = self.map.as_ref().and_then(|m| {
                    let off = idx as usize * blob as usize;
                    m.cached(off, blob as usize).then_some((m.base + off) as u64)
                });
                if let Some(src) = mapped {
                    self.stats.ram_hits += 1;
                    self.map_hits += 1;
                    if let Some(t) = self.trace.as_mut() {
                        use std::io::Write;
                        writeln!(t, "{layer} {e}").ok();
                    }
                    self.host_now.push((layer, e as u32, None, src));
                    let free = self.reserved.iter().filter(|r| !**r).count();
                    if self.cpu_promote == 1 && free > experts.len() + 1 {
                        let slot = self.victim();
                        self.reserved[slot] = true;
                        self.resident[slot] = Some((layer, e, 0, tick));
                        self.pending.insert(idx, Pending { slot, ready: false, ram: None, ram_free: false, demoted: None });
                        let dst = self.dev_base(slot);
                        if let Tier::Device { pool, .. } = &mut self.tier {
                            pool.submit(Job::Promote { idx, src, dst, swap: false });
                        }
                        self.bg_promote.push(idx);
                        self.bg_promotes += 1;
                    }
                    continue;
                }
            }
            let slot = self.victim();
            let old = self.resident[slot];
            if let Some((ol, oe, _, _)) = old {
                self.demote_to_peer(slot, ol, oe);
            }
            self.reserved[slot] = true;
            self.resident[slot] = Some((layer, e, 0, tick));
            let dst = self.dev_base(slot);

            // Host RAM has it: a device copy, not a drive read.
            let promote = match self.ram.as_mut() {
                Some(r) => r.find(layer, e).map(|rs| {
                    r.touch(rs, tick);
                    r.acquire(rs);
                    (rs, r.addr(rs))
                }),
                None => None,
            };
            if let Some((rs, src)) = promote {
                self.stats.ram_hits += 1;
                // Exclusive: the victim takes the slot the promoted blob leaves
                // (a swap); with no victim the slot is emptied on arrival.
                let (swap, demoted) = match (self.exclusive, old) {
                    (true, Some((ol, oe, _, ot))) => {
                        if let Some(r) = self.ram.as_mut() {
                            r.resident[rs] = Some((ol, oe, ot));
                        }
                        (true, Some((ol, oe)))
                    }
                    _ => (false, None),
                };
                self.pending.insert(
                    idx,
                    Pending {
                        slot,
                        ready: false,
                        ram: Some(rs),
                        ram_free: self.exclusive && !swap,
                        demoted,
                    },
                );
                if let Tier::Device { pool, .. } = &mut self.tier {
                    pool.submit(Job::Promote { idx, src, dst, swap });
                }
                continue;
            }

            self.stats.misses += 1;
            // Counted here, not when the bytes arrive: a read that was issued is a
            // read the drive is doing, and the gate's MB/token must include it.
            self.stats.bytes_read += blob;
            // Inclusive: keep a RAM copy of what the drive returns. Exclusive: the
            // drive read goes to VRAM only, and the VRAM victim goes to RAM.
            let (ram_slot, ram_addr, demote_addr, demoted) = if self.exclusive {
                match self.ram.as_mut().and_then(|r| r.demote_claim(old)) {
                    Some((rs, a, k)) => (Some(rs), 0, a, Some(k)),
                    None => (None, 0, 0, None),
                }
            } else {
                let claim = match self.ram.as_mut() {
                    Some(r) => r.claim(layer, e, tick).map(|rs| (rs, r.addr(rs))),
                    None => None,
                };
                (claim.map(|(rs, _)| rs), claim.map(|(_, a)| a).unwrap_or(0), 0, None)
            };
            self.pending.insert(
                idx,
                Pending {
                    slot,
                    ready: false,
                    ram: ram_slot,
                    ram_free: false,
                    demoted,
                },
            );
            if let Tier::Device { pool, .. } = &mut self.tier {
                pool.submit(Job::Disk {
                    idx,
                    ram: ram_addr,
                    dst,
                    demote: demote_addr,
                });
            }
        }
    }

    /// Land one expert in a slot and return its device base, with the accounting
    /// `expert()` has always kept: a hit only when the weights were already there,
    /// a miss counted when the read was issued.
    ///
    /// `wait_ready` times itself into `stats.wait_ns`, so nothing is timed here:
    /// adding a second timer around it doubled every wait and made the batched
    /// path report more waiting than the wall clock it was measured over.
    fn resolve_dev(&mut self, layer: usize, expert: usize) -> u64 {
        self.tick += 1;
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            writeln!(t, "{layer} {expert}").ok();
        }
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
            if self.in_stage(slot) {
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
        if self.in_stage(slot) {
            if !self.stage_used[slot] {
                self.stage_used[slot] = true;
                self.stats.prefetch_used += 1;
            }
            self.promote(slot);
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
        (0..self.cap)
            .filter(|&s| self.in_stage(s) && !self.reserved[s] && !self.stage_protected(s))
            .min_by_key(|&s| self.resident[s].map(|(_, _, _, t)| t).unwrap_or(0))
    }

    fn in_stage(&self, slot: usize) -> bool {
        self.stage_m > 0 && self.is_stage[slot]
    }

    /// A staged blob was just used: on the router path, move it into the cache
    /// proper by swapping roles with the coldest cache slot, so a correct guess
    /// stays resident like any demand read would. No bytes move: the victim's
    /// expert stays findable in its slot until the next guess overwrites it,
    /// which is when demand paging would have evicted it anyway.
    ///
    /// Without this a staged expert lives only in the small window and is read
    /// again on its next use: measured on the 30B, 17.6 reads/token issued for
    /// 9.8 predicted, MB/token 20.5 -> 48.5, and decode slower than no prefetch.
    fn promote(&mut self, slot: usize) {
        if !self.router || !self.in_stage(slot) || self.reserved[slot] {
            return;
        }
        let v = self.victim();
        self.is_stage[v] = true;
        self.stage_used[v] = true;
        self.is_stage[slot] = false;
        self.stage_used[slot] = false;
    }

    /// A landed, unused staged blob for a layer that has not run yet: overwriting
    /// it would throw away a read the next layer is about to use. Only the router
    /// path stages ahead of `begin_layer`, so only it needs this.
    fn stage_protected(&self, slot: usize) -> bool {
        if !self.router || self.stage_used[slot] {
            return false;
        }
        match self.resident[slot] {
            Some((l, _, _, _)) => self.last_begun == usize::MAX || l > self.last_begun,
            None => false,
        }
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
        self.stage_ids(next, &ids, want);
    }

    /// Read up to `want` of `ids` (layer `next`) into the staging window, skipping
    /// anything resident or in flight. Stops when no staging slot is free.
    fn stage_ids(&mut self, next: usize, ids: &[u32], want: usize) {
        let blob = self.layout.blob_bytes() as u64;
        let tick = self.tick;
        let mut issued = 0;
        for &e in ids {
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
            // Exclusive mode keeps a *used* staged blob (a real resident) by
            // demoting it; an unused guess is dropped.
            let old = self.resident[slot].filter(|_| self.stage_used[slot]);
            if let Some((ol, oe, _, _)) = self.resident[slot] {
                if !self.stage_used[slot] {
                    self.stats.prefetch_wasted_bytes += blob;
                }
                let old = self.blob_index(ol, oe);
                if self.pending.get(&old).map(|p| p.ready).unwrap_or(false) {
                    self.pending.remove(&old);
                }
            }
            self.stage_used[slot] = false;
            self.resident[slot] = Some((next, e, 0, tick));
            self.reserved[slot] = true;
            issued += 1;
            self.stats.prefetch_issued += 1;
            let dst = self.dev_base(slot);
            match &mut self.tier {
                Tier::Device { pool, .. } => {
                    // The RAM tier already holds it: a device copy lands the
                    // guess for a fraction of a drive read. Reading from disk
                    // here instead would re-read exactly the blobs the RAM tier
                    // is keeping, and cost more than the demand miss it hides.
                    let promote = match self.ram.as_mut() {
                        Some(r) => r.find(next, e).map(|rs| {
                            r.touch(rs, tick);
                            r.acquire(rs);
                            (rs, r.addr(rs))
                        }),
                        None => None,
                    };
                    // Exclusive: a used staged blob is a real resident and is
                    // demoted like any victim; an unused guess is dropped.
                    if let Some((rs, src)) = promote {
                        let (swap, demoted) = match (self.exclusive, old) {
                            (true, Some((ol, oe, _, ot))) => {
                                if let Some(r) = self.ram.as_mut() {
                                    r.resident[rs] = Some((ol, oe, ot));
                                }
                                (true, Some((ol, oe)))
                            }
                            _ => (false, None),
                        };
                        self.pending.insert(
                            idx,
                            Pending {
                                slot,
                                ready: false,
                                ram: Some(rs),
                                ram_free: self.exclusive && !swap,
                                demoted,
                            },
                        );
                        pool.submit(Job::Promote { idx, src, dst, swap });
                    } else {
                        self.stats.bytes_read += blob;
                        // `ram: 0` on purpose: a guess must not evict a resident
                        // of the RAM tier, and a promotion it does not need is a
                        // second copy of the blob to pay for. (Exclusive mode
                        // does demote the staged blob it overwrites, if used.)
                        let (ram_slot, demote_addr, demoted) = if self.exclusive {
                            match self.ram.as_mut().and_then(|r| r.demote_claim(old)) {
                                Some((rs, a, k)) => (Some(rs), a, Some(k)),
                                None => (None, 0, None),
                            }
                        } else {
                            (None, 0, None)
                        };
                        self.pending.insert(
                            idx,
                            Pending {
                                slot,
                                ready: false,
                                ram: ram_slot,
                                ram_free: false,
                                demoted,
                            },
                        );
                        pool.submit(Job::Disk { idx, ram: 0, dst, demote: demote_addr });
                    }
                }
                Tier::Host => {
                    // The host tier has no reader threads; read ahead
                    // synchronously so the logic stays one code path.
                    let (l, e) = (idx as usize / self.n_experts, idx as usize % self.n_experts);
                    self.host_fill(slot, l, e, self.tick);
                    self.reserved[slot] = false;
                }
            }
        }
    }
}

impl ExpertSource for Q4Paged {
    fn peer_take(&mut self, layer: usize, experts: &[u32]) -> Vec<(u32, [u64; 6], usize)> {
        match self.peer.as_mut() {
            Some(p) => p.drain(),
            None => return Vec::new(),
        }
        let l = self.layout;
        let mut out = Vec::new();
        for &e in experts {
            if self.find(layer, e as usize).is_some() {
                continue; // on the main card already
            }
            self.tick += 1;
            let tick = self.tick;
            let Some(p) = self.peer.as_mut() else { break };
            if let Some(slot) = p.find(layer, e as usize) {
                p.touch(slot, tick);
                let b = p.addr(slot);
                out.push((
                    e,
                    [
                        b + l.gate_q() as u64,
                        b + l.gate_s() as u64,
                        b + l.up_q() as u64,
                        b + l.up_s() as u64,
                        b + l.down_q() as u64,
                        b + l.down_s() as u64,
                    ],
                    l.group,
                ));
            }
        }
        self.peer_hits += out.len() as u64;
        out
    }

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
        // The CPU build: the layer's experts through the AVX2, threaded
        // `cpu_experts::mlp_sum` (what the GPU build uses for RAM-served
        // experts), instead of one single-threaded generic MLP per expert. On by
        // default: here there is no launch to batch, only faster arithmetic.
        if matches!(self.tier, Tier::Host) {
            if ids.is_empty()
                || (l.hidden, l.inter) != (hidden, inter)
                || x.len() < hidden
                || ys.len() < ids.len() * hidden
                || ids.len() > self.cap
                || !crate::cpu_experts::enabled()
            {
                return false;
            }
            // Every blob first, pinned so loading the next cannot evict one this
            // layer still needs: a working slot (hit, or read from the drive),
            // or a RAM-tier slot computed in place (no 1.6 MB copy; 87% of a
            // token's experts on the 35B), held busy until the sum is done.
            enum At {
                Slot(usize),
                Ram(usize, u64),
            }
            let mut at = Vec::with_capacity(ids.len());
            let mut disk = Vec::new();
            for &e in ids {
                self.tick += 1;
                let (tick, e) = (self.tick, e as usize);
                if let Some(s) = self.find(layer, e) {
                    self.touch(s);
                    self.note_hit(s);
                    self.reserved[s] = true;
                    at.push(At::Slot(s));
                    continue;
                }
                let ram = self.ram.as_mut().and_then(|r| {
                    r.find(layer, e).map(|rs| {
                        r.touch(rs, tick);
                        r.acquire(rs);
                        (rs, r.addr(rs))
                    })
                });
                if let Some((rs, addr)) = ram {
                    self.stats.ram_hits += 1;
                    at.push(At::Ram(rs, addr));
                    continue;
                }
                let s = self.victim();
                self.resident[s] = Some((layer, e, 0, tick));
                self.reserved[s] = true;
                disk.push((s, e));
                at.push(At::Slot(s));
            }
            if !disk.is_empty() {
                let tick = self.tick;
                self.disk_fill(layer, &disk, tick);
            }
            let pool = crate::cpu_experts::pool();
            let bb = l.blob_bytes();
            let t = std::time::Instant::now();
            for (i, a) in at.iter().enumerate() {
                let blob: &[u8] = match *a {
                    At::Slot(s) => &self.host_slots[s].as_slice()[..bb],
                    // SAFETY: the RAM slot holds this blob and is busy (not
                    // evictable, not written) until released below.
                    At::Ram(_, addr) => unsafe { std::slice::from_raw_parts(addr as *const u8, bb) },
                };
                crate::cpu_experts::mlp_sum(pool, &[(blob, 1.0)], &l, x, &mut ys[i * hidden..(i + 1) * hidden]);
            }
            crate::cpu_experts::note(ids.len(), t.elapsed().as_nanos() as u64);
            for a in at {
                match a {
                    At::Slot(s) => self.reserved[s] = false,
                    At::Ram(rs, _) => {
                        if let Some(r) = self.ram.as_mut() {
                            r.release(rs);
                        }
                    }
                }
            }
            return true;
        }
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

    fn begin_layer_host(&mut self, layer: usize, experts: &[u32]) -> Vec<u32> {
        if self.ram.is_none() && self.map.is_none() {
            self.begin_layer(layer, experts);
            return Vec::new();
        }
        self.host_mode = true;
        self.begin_layer(layer, experts);
        self.host_mode = false;
        self.host_now.iter().filter(|h| h.0 == layer).map(|h| h.1).collect()
    }

    fn host_blob(&self, layer: usize, expert: u32) -> Option<(&[u8], Layout)> {
        let addr = self.host_now.iter().find(|h| h.0 == layer && h.1 == expert)?.3;
        // SAFETY: a RAM slot holding this blob stays busy (not evictable, not
        // being written) until the next `begin_layer*`, which needs `&mut self`;
        // a mapped blob is read-only file memory that lives as long as `self`.
        let b = unsafe { std::slice::from_raw_parts(addr as *const u8, self.layout.blob_bytes()) };
        Some((b, self.layout))
    }

    /// Reserve slots and fire every miss for this layer at once.
    ///
    /// This is the whole trick: a layer's experts are known before the first one
    /// is needed, so all of its misses go to the reader pool together and the
    /// decode thread only ever waits for the *next* expert, not the whole layer.
    fn begin_layer(&mut self, layer: usize, experts: &[u32]) {
        // The previous layer's host-served blobs have been computed.
        for (_, _, rs, _) in std::mem::take(&mut self.host_now) {
            if let (Some(rs), Some(r)) = (rs, self.ram.as_mut()) {
                r.release(rs);
            }
        }
        // Background promotions that have landed become ordinary residents.
        if !self.bg_promote.is_empty() {
            let mut bg = std::mem::take(&mut self.bg_promote);
            bg.retain(|idx| match self.pending.get(idx).map(|p| (p.ready, p.slot)) {
                Some((true, slot)) => {
                    self.pending.remove(idx);
                    self.reserved[slot] = false;
                    false
                }
                Some((false, _)) => true,
                None => false,
            });
            // Still in flight: wait for the oldest while this layer would be
            // short of unreserved slots (a small cache, or a prefill chunk sized
            // to `layer_capacity`).
            // With `request_order` (WEAVER_DETERMINISTIC) every one is waited
            // for: which slots are reserved decides victims, and so which
            // experts run on the CPU, so it must not depend on read timing.
            while !bg.is_empty()
                && (self.request_order
                    || self.reserved.iter().filter(|r| !**r).count() < experts.len() + self.stage_m + 1)
            {
                let idx = bg.remove(0);
                self.wait_ready(idx);
                if let Some(p) = self.pending.remove(&idx) {
                    self.reserved[p.slot] = false;
                }
            }
            self.bg_promote = bg;
        }
        self.tick += 1;
        self.settle_spec(layer, experts);
        if experts.is_empty() {
            return;
        }
        self.learn(layer, experts);
        if matches!(self.tier, Tier::Device { .. }) {
            self.demand_layer(layer, experts);
        }
        self.last_begun = layer;
        self.prefetch_next(layer, experts);
        // The router's guess for the next layer, queued behind this layer's
        // demand reads. A hint for any other layer is stale and dropped.
        let mut hints = std::mem::take(&mut self.hint);
        hints.sort_by_key(|(l, _)| *l);
        for (l, ids) in hints {
            if l == layer + 1 || l == layer + 2 {
                let n = ids.len();
                self.stage_ids(l, &ids, n);
            }
        }
    }

    fn prefetch_layer(&mut self, layer: usize, experts: &[u32]) {
        if !matches!(self.tier, Tier::Device { .. }) || layer >= self.n_layers {
            return;
        }
        // Only what is neither resident nor already on its way, and never more
        // than half the cache: a speculative read must not push out the slots
        // the current layer is still computing from. Nor more than what is
        // left once a whole layer (every expert of it, plus the staging
        // window) has its room: on a small card (2 GB: ~80 slots) half the
        // cache reserved for the next layer left the current one's chunks
        // without a free slot.
        let layer_need = self.n_experts + self.stage_m;
        let budget = (self.cap / 2).min(self.cap.saturating_sub(layer_need));
        let mut todo = Vec::new();
        for &e in experts {
            if todo.len() >= budget {
                break;
            }
            let (le, idx) = (e as usize, self.blob_index(layer, e as usize));
            if (e as usize) < self.n_experts && self.find(layer, le).is_none() && !self.pending.contains_key(&idx) {
                todo.push(e);
            }
        }
        if todo.is_empty() {
            return;
        }
        self.demand_layer(layer, &todo);
        for &e in &todo {
            self.spec.insert(self.blob_index(layer, e as usize));
        }
    }

    fn device_tier(&self) -> bool {
        self.on_gpu()
    }

    fn note_recent(&mut self, layer: usize, experts: &[(u32, u32)]) {
        if matches!(self.tier, Tier::Device { .. }) && layer < self.n_layers {
            self.recent.insert(layer, experts.to_vec());
        }
    }

    /// Re-warm the cache for decode: every expert the prompt's last rows
    /// routed to is ranked above everything the sweep left behind, and the
    /// ones that are not resident are read now, while the drive still has a
    /// deep queue (a decode miss is one blob at a time, ~1 ms of latency each).
    /// Bounded to three quarters of the cache, most-chosen first.
    fn prefill_end(&mut self) {
        let recent = std::mem::take(&mut self.recent);
        if recent.is_empty()
            || !matches!(self.tier, Tier::Device { .. })
            || std::env::var("WEAVER_PREFILL_REWARM").map(|v| v == "0").unwrap_or(false)
        {
            return;
        }
        let mut want: Vec<(usize, u32, u32)> = recent
            .into_iter()
            .flat_map(|(l, es)| es.into_iter().map(move |(e, c)| (l, e, c)))
            .collect();
        want.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        want.truncate(self.cap * 3 / 4);
        let top = self.resident.iter().flatten().map(|r| r.2).max().unwrap_or(0);
        self.tick += 1;
        for &(l, e, c) in &want {
            let rank = top.saturating_add(c).saturating_add(1);
            if let Some(slot) = self.find(l, e as usize) {
                if let Some(r) = self.resident[slot].as_mut() {
                    r.2 = rank;
                }
                self.touch(slot);
                continue;
            }
            let idx = self.blob_index(l, e as usize);
            if self.pending.contains_key(&idx) {
                continue;
            }
            self.demand_layer(l, &[e]);
            if let Some(slot) = self.pending.get(&idx).map(|p| p.slot) {
                if let Some(r) = self.resident[slot].as_mut() {
                    r.2 = rank;
                }
                self.orphans.insert(idx);
            }
        }
        // Wait for them: decode's own misses would otherwise queue behind.
        while !self.orphans.is_empty() {
            let msg = match &self.tier {
                Tier::Device { pool, .. } => pool.done.recv(),
                Tier::Host => break,
            };
            match msg {
                Ok((i, ok)) => {
                    assert!(ok, "reader failed for expert blob {i}");
                    self.arrived(i);
                }
                Err(_) => break,
            }
        }
    }

    fn wants_hints(&self) -> bool {
        self.router && self.stage_m > 0
    }

    fn layer_capacity(&self) -> Option<usize> {
        // The staging window is never a demand victim.
        Some(self.cap.saturating_sub(self.stage_m))
    }

    fn hint_layer(&mut self, layer: usize, experts: &[u32]) {
        if self.wants_hints() && layer < self.n_layers {
            // A fresher guess for a layer replaces the older one; two layers at most.
            self.hint.retain(|(l, _)| *l != layer);
            self.hint.push((layer, experts.to_vec()));
            if self.hint.len() > 2 {
                self.hint.remove(0);
            }
        }
    }

    /// Everything that has landed, without blocking: drain the readers' finished
    /// reads, then hand over every pending expert whose blob is in its slot.
    fn ready_now(&mut self, layer: usize, pending: &mut Vec<u32>) -> Vec<u32> {
        if !matches!(self.tier, Tier::Device { .. }) {
            return std::mem::take(pending);
        }
        loop {
            let msg = match &self.tier {
                Tier::Device { pool, .. } => pool.done.try_recv(),
                Tier::Host => break,
            };
            match msg {
                Ok((i, ok)) => {
                    assert!(ok, "reader failed for expert blob {i}");
                    self.arrived(i);
                }
                Err(_) => break,
            }
        }
        if self.request_order {
            // No batching in request order. How many blobs have landed by now is
            // a property of the schedule, and the grouped prefill adds a group's
            // experts to the accumulator as one partial sum: a group of 3 then 1
            // associates differently from 1 then 3, so the *bits* would still
            // depend on the drive. One expert per group makes the sum order the
            // request order exactly, which is what `WEAVER_DETERMINISTIC=1`
            // promises (`next_ready` waits for the head of the list).
            return Vec::new();
        }
        let mut out = Vec::new();
        pending.retain(|&e| {
            let idx = self.blob_index(layer, e as usize);
            let ready = self.pending.get(&idx).map(|p| p.ready).unwrap_or(true);
            if ready {
                out.push(e);
            }
            !ready
        });
        out
    }

    /// The next expert whose blob has landed: whichever lands first, or with
    /// `request_order` the next one in the list.
    fn next_ready(&mut self, layer: usize, pending: &mut Vec<u32>) -> Option<u32> {
        if !matches!(self.tier, Tier::Device { .. }) {
            return pending.pop();
        }
        // Arrival order by default: compute each expert as its blob lands, so
        // it overlaps the reads still in flight. The caller sums what this
        // returns and float sums depend on their order, so two runs of one
        // input then differ in the last bits. With `request_order` the next
        // expert in the list is waited for instead: reproducible, and the
        // overlap with the reads behind it is given up.
        let window = if self.request_order { 1 } else { pending.len() };
        loop {
            let ready = pending.iter().take(window).position(|&e| {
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

    fn is_resident(&self, layer: usize, expert: usize) -> Option<bool> {
        Some(self.find(layer, expert).is_some())
    }
}

impl Drop for Q4Paged {
    fn drop(&mut self) {
        if let Tier::Device { base, pool } = &mut self.tier {
            // Stop the readers first. Dropping the senders lets each thread
            // finish the jobs already queued (a `copy_in` in flight is real GPU
            // work) and exit; joining makes that completion observable. Only
            // then can the base pointer be released without a stale copy
            // landing in whatever the allocator hands out next.
            pool.jobs.clear();
            for h in pool.joins.drain(..) {
                let _ = h.join();
            }
            gpu::free_ptr(*base);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert::container::{write_container, write_q4_container};
    use crate::expert::fixtures::fixture;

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

    /// Under memory pressure the tier stops growing and gives its top slots
    /// back; with room again it grows. A slot in flight is never dropped.
    #[test]
    fn ram_tier_yields_memory_under_pressure() {
        use std::cell::Cell;
        thread_local!(static AVAIL: Cell<u64> = Cell::new(u64::MAX));
        let blob = 1 << 20;
        let mut r = RamTier::new(blob, 400);
        r.probe = Some(|| Some(AVAIL.with(|a| a.get())));
        let claim = |r: &mut RamTier, k: usize| {
            // Force a check on this claim.
            r.since_check = usize::MAX;
            r.claim(0, k, k as u64)
        };
        for k in 0..300 {
            let s = claim(&mut r, k).unwrap();
            r.release(s);
        }
        assert_eq!(r.grown(), 300);
        // Keep the top slot in flight: it must survive the shrink.
        let top = r.grown() - 1;
        r.busy[top] = 1;
        AVAIL.with(|a| a.set(crate::budget::RAM_TIER_HEADROOM - (4 << 20)));
        let s = claim(&mut r, 100);
        assert_eq!(r.grown(), 300, "a busy top slot blocks the shrink");
        assert!(s.is_some() && s.unwrap() < 300, "with no room the tier reuses, never grows");
        r.release(s.unwrap());
        r.busy[top] = 0;
        claim(&mut r, 101).map(|s| r.release(s));
        let freed = 4 + (SHRINK_SLACK >> 20) as usize;
        assert_eq!(r.grown(), 300 - freed);
        assert!(r.resident[r.grown()..].iter().all(|x| x.is_none()), "dropped slots must be empty");
        // Just over the headroom is not enough to grow again (hysteresis) ...
        AVAIL.with(|a| a.set(crate::budget::RAM_TIER_HEADROOM + 1));
        let g = r.grown();
        claim(&mut r, 102).map(|s| r.release(s));
        assert_eq!(r.grown(), g);
        // ... clear room is.
        AVAIL.with(|a| a.set(crate::budget::RAM_TIER_HEADROOM + REGROW_MARGIN));
        claim(&mut r, 103).map(|s| r.release(s));
        assert_eq!(r.grown(), g + 1);
    }

    /// Exclusive-mode bookkeeping on the bare tier: a slot in flight is neither
    /// findable nor claimable, a demotion keeps the victim's recency, and a
    /// duplicate is replaced rather than kept beside the new copy.
    #[test]
    fn ram_tier_demote_claim_and_clear() {
        let mut r = RamTier::new(8, 2);
        let a = r.demote_claim(Some((0, 1, 5, 100))).unwrap();
        assert_eq!(a.2, (0, 1));
        assert_eq!(r.find(0, 1), None, "a slot being filled must not be offered for promotion");
        r.release(a.0);
        assert_eq!(r.find(0, 1), Some(a.0));
        assert_eq!(r.resident[a.0], Some((0, 1, 100)), "demotion keeps the VRAM recency");
        // A second demotion of the same key replaces, never duplicates.
        let a2 = r.demote_claim(Some((0, 1, 5, 200))).unwrap();
        assert_eq!(a2.0, a.0);
        r.release(a2.0);
        assert_eq!(r.used(), 1);
        // Fill up; the oldest is the victim, a busy one is never taken.
        let b = r.demote_claim(Some((0, 2, 1, 300))).unwrap();
        assert_ne!(b.0, a.0, "the settled slot is not reused while an empty one exists");
        r.release(b.0);
        // Full: the oldest settled blob (tick 200) is the victim.
        let c = r.demote_claim(Some((0, 3, 1, 400))).unwrap();
        assert_eq!(c.0, a.0);
        assert_eq!(r.find(0, 1), None);
        // Everything in flight or just claimed: refuse rather than overwrite.
        r.release(b.0);
        let d = r.demote_claim(Some((0, 4, 1, 500))).unwrap();
        assert_eq!(d.0, b.0, "the busy slot must not be the victim");
        assert_eq!(r.demote_claim(Some((0, 5, 1, 600))), None, "both slots in flight");
        r.release(c.0);
        r.release(d.0);
        r.clear(c.0);
        assert_eq!(r.used(), 1);
        assert_eq!(r.demote_claim(None), None);
    }

    /// Exclusive RAM tier on the device: after a stream of requests far larger
    /// than VRAM + RAM, no blob is in both tiers, every blob in either tier holds
    /// exactly its own bytes (demotion D2H, swap-promotion and the overwrite
    /// ordering are all checked by content), RAM serves promotions, and nothing
    /// is left in flight or busy.
    #[test]
    fn exclusive_ram_tier_demotes_promotes_and_never_duplicates() {
        if !gpu::init() {
            return;
        }
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-exclusive-{}.bin", std::process::id()));
        let (hidden, inter, ne, nl) = (32usize, 32usize, 8usize, 6usize);
        let layout = Layout::new(hidden, inter, 32);
        write_q4_container(&tmp, &fixture(hidden, inter, ne, nl), 32).unwrap();
        let blob = layout.blob_bytes();
        let mut paged = Q4Paged::new(Container::open(&tmp, blob).unwrap(), layout, ne, 10, true).with_ram(14);
        assert!(paged.on_gpu(), "device tier expected");
        paged.set_ram_exclusive(true);
        assert!(paged.ram_exclusive());
        let reference = Container::open(&tmp, blob).unwrap();
        let mut want = AlignedBuf::new(blob);
        let mut got = vec![0u8; blob];
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let check = |paged: &Q4Paged, want: &mut AlignedBuf, got: &mut Vec<u8>| {
            let ram = paged.ram.as_ref().unwrap();
            for (rs, r) in ram.resident.iter().enumerate() {
                let Some((l, e, _)) = *r else { continue };
                assert!(ram.busy[rs] == 0, "a RAM slot is still in flight");
                assert!(paged.find(l, e).is_none(), "({l},{e}) is in both VRAM and RAM");
                reference.read_blob(paged.blob_index(l, e), want).unwrap();
                let have = unsafe { std::slice::from_raw_parts(ram.addr(rs) as *const u8, blob) };
                assert_eq!(have, want.as_slice(), "RAM slot {rs} ({l},{e}) holds the wrong bytes");
            }
            for (s, r) in paged.resident.iter().enumerate() {
                let Some((l, e, _, _)) = *r else { continue };
                reference.read_blob(paged.blob_index(l, e), want).unwrap();
                assert!(gpu::copy_out(got, paged.dev_base(s)));
                assert_eq!(got.as_slice(), want.as_slice(), "VRAM slot {s} ({l},{e}) holds the wrong bytes");
            }
        };
        for step in 0..60 {
            let l = step % nl;
            let mut es: Vec<u32> = Vec::new();
            while es.len() < 3 {
                let e = rnd(ne) as u32;
                if !es.contains(&e) {
                    es.push(e);
                }
            }
            paged.begin_layer(l, &es);
            let mut rem = es.clone();
            while let Some(e) = paged.next_ready(l, &mut rem) {
                let _ = paged.expert(l, e as usize);
            }
            assert!(paged.pending.is_empty() && paged.reserved.iter().all(|r| !r));
            check(&paged, &mut want, &mut got);
        }
        let st = paged.stats();
        assert!(st.ram_hits > 0, "no promotion ever came from the RAM tier");
        assert!(paged.ram_resident() > 0, "nothing was demoted into the RAM tier");
        // Distinct capacity: VRAM + RAM together hold more than VRAM alone could.
        let distinct = paged.resident.iter().flatten().count() + paged.ram_resident();
        assert!(distinct > paged.cap(), "exclusive tiers should add up ({distinct})");
        drop(paged);
        std::fs::remove_file(&tmp).ok();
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
    /// The post-prefill re-warm: what the prompt's last rows routed to is made
    /// resident (read now if it had been evicted), ranked above everything the
    /// sweep left behind, and nothing stays reserved or in flight afterwards.
    #[test]
    fn a_prefill_rewarms_what_its_last_rows_chose() {
        if !gpu::init() {
            return;
        }
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-rewarm-{}.bin", std::process::id()));
        let (hidden, inter, ne, nl) = (32usize, 32usize, 8usize, 4usize);
        let layout = Layout::new(hidden, inter, 32);
        write_q4_container(&tmp, &fixture(hidden, inter, ne, nl), 32).unwrap();
        let cap = 12;
        let mut paged = Q4Paged::new(Container::open(&tmp, layout.blob_bytes()).unwrap(), layout, ne, cap, true);
        assert!(paged.on_gpu(), "device tier expected");
        // A sweep through every layer: more blobs than slots, so the early
        // layers are evicted by the late ones.
        for l in 0..nl {
            let all: Vec<u32> = (0..ne as u32).collect();
            paged.begin_layer(l, &all);
            let mut rem = all.clone();
            while let Some(e) = paged.next_ready(l, &mut rem) {
                let _ = paged.expert(l, e as usize);
            }
        }
        let recent = [(0usize, vec![(1u32, 5u32), (2, 1)]), (1, vec![(3, 4)]), (3, vec![(7, 2)])];
        let gone = recent.iter().filter(|(l, es)| es.iter().any(|(e, _)| paged.find(*l, *e as usize).is_none())).count();
        assert!(gone > 0, "the sweep should have evicted some of the recent set");
        for (l, es) in &recent {
            paged.note_recent(*l, es);
        }
        paged.prefill_end();
        let ranks: Vec<u32> = recent
            .iter()
            .flat_map(|(l, es)| es.iter().map(move |(e, _)| (*l, *e as usize)))
            .map(|(l, e)| {
                let slot = paged.find(l, e).unwrap_or_else(|| panic!("({l},{e}) not re-warmed"));
                paged.resident[slot].unwrap().2
            })
            .collect();
        let others = paged
            .resident
            .iter()
            .flatten()
            .filter(|r| !recent.iter().any(|(l, es)| *l == r.0 && es.iter().any(|(e, _)| *e as usize == r.1)))
            .map(|r| r.2)
            .max()
            .unwrap_or(0);
        assert!(ranks.iter().all(|&h| h > others), "re-warmed {ranks:?} not ranked above the rest ({others})");
        assert!(paged.orphans.is_empty() && paged.pending.is_empty(), "reads left in flight");
        assert!(paged.reserved.iter().all(|r| !r), "a slot is still reserved");
        assert!(paged.recent.is_empty(), "the recent set should be consumed");
        drop(paged);
        std::fs::remove_file(&tmp).ok();
    }

    /// A whole next layer read ahead (the prefill lookahead): the experts the
    /// layer then wants are consumed as ordinary demand reads with no second
    /// read, and the ones it did not want end up cached and unreserved rather
    /// than pinned forever, whether they had landed by then or not.
    #[test]
    fn a_prefetched_layer_keeps_what_it_wanted_and_releases_the_rest() {
        if !gpu::init() {
            return;
        }
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-lookahead-{}.bin", std::process::id()));
        let (hidden, inter, ne, nl) = (32usize, 32usize, 6usize, 3usize);
        let layout = Layout::new(hidden, inter, 32);
        write_q4_container(&tmp, &fixture(hidden, inter, ne, nl), 32).unwrap();
        let mut paged = Q4Paged::new(Container::open(&tmp, layout.blob_bytes()).unwrap(), layout, ne, 32, true);
        assert!(paged.on_gpu(), "device tier expected");
        paged.begin_layer(0, &[0, 1]);
        let all: Vec<u32> = (0..ne as u32).collect();
        paged.prefetch_layer(1, &all);
        let after_prefetch = paged.stats();
        assert_eq!(paged.spec.len(), ne, "every layer-1 expert should be in flight");
        let mut rem = vec![0u32, 1];
        while paged.next_ready(0, &mut rem).is_some() {}
        let _ = paged.expert(0, 0);
        let _ = paged.expert(0, 1);

        paged.begin_layer(1, &[2, 4]);
        assert!(paged.spec.is_empty(), "layer 1 began; nothing may stay speculative");
        let mut rem = vec![2u32, 4];
        while let Some(e) = paged.next_ready(1, &mut rem) {
            let _ = paged.expert(1, e as usize);
        }
        assert_eq!(paged.stats().misses, after_prefetch.misses, "a prefetched expert was read twice");
        // Drain the orphans' arrivals.
        let t0 = std::time::Instant::now();
        while !paged.orphans.is_empty() && t0.elapsed().as_secs() < 10 {
            let _ = paged.ready_now(1, &mut Vec::new());
        }
        assert!(paged.orphans.is_empty(), "orphaned reads never settled");
        for e in 0..ne {
            assert!(paged.find(1, e).is_some(), "layer-1 expert {e} is not cached");
            assert!(!paged.pending.contains_key(&paged.blob_index(1, e)), "expert {e} still pending");
        }
        assert!(paged.reserved.iter().all(|r| !r), "a slot is still reserved");
        drop(paged);
        std::fs::remove_file(&tmp).ok();
    }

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
            select_bias: None,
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

    /// One expert's MLP on `x` through the generic (pre-fast-path) routine.
    fn generic_mlp(p: &mut Q4Paged, layer: usize, e: usize, x: &[f32], hidden: usize, inter: usize) -> Vec<f32> {
        match p.expert(layer, e) {
            ExpertWeights::Q4(q) => crate::moe::expert_mlp_q4_rows(x, 1, &q, hidden, inter),
            _ => panic!("a 4-bit pager handed back a non-4-bit expert"),
        }
    }

    #[test]
    fn cpu_tier_serves_an_evicted_expert_from_ram() {
        // The CPU build keeps 64 working slots; an expert pushed out of them
        // must come back from the RAM tier, not from the drive, unchanged.
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-cpu-ram-{}.bin", std::process::id()));
        let (hidden, inter, ne, nl) = (32usize, 32usize, 6usize, 2usize);
        let layout = Layout::new(hidden, inter, 32);
        write_q4_container(&tmp, &fixture(hidden, inter, ne, nl), 32).unwrap();
        let open = |cap| Q4Paged::new(Container::open(&tmp, layout.blob_bytes()).unwrap(), layout, ne, cap, false);
        let mut paged = open(2).with_ram(16);
        let mut plain = open(8);
        let x: Vec<f32> = (0..hidden).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
        for e in 0..3 {
            generic_mlp(&mut paged, 0, e, &x, hidden, inter);
        }
        let misses = paged.stats().misses;
        assert_eq!(misses, 3);
        let again = generic_mlp(&mut paged, 0, 0, &x, hidden, inter);
        assert_eq!(paged.stats().misses, misses, "an evicted expert was read from the drive again");
        assert_eq!(paged.stats().ram_hits, 1);
        assert_eq!(again, generic_mlp(&mut plain, 0, 0, &x, hidden, inter));
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn cpu_fast_path_matches_the_generic_expert_mlp() {
        if !crate::cpu_experts::enabled() {
            return;
        }
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-cpu-fast-{}.bin", std::process::id()));
        let (hidden, inter, ne, nl) = (32usize, 32usize, 6usize, 2usize);
        let layout = Layout::new(hidden, inter, 32);
        write_q4_container(&tmp, &fixture(hidden, inter, ne, nl), 32).unwrap();
        let open = |cap| Q4Paged::new(Container::open(&tmp, layout.blob_bytes()).unwrap(), layout, ne, cap, false);
        // Four working slots. The first pass reads [1, 3, 4] from the drive,
        // [0, 2, 5] then pushes them out, and the last pass computes them
        // straight from the RAM tier.
        let mut paged = open(4).with_ram(16);
        let mut plain = open(8);
        let x: Vec<f32> = (0..hidden).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        for ids in [[1u32, 3, 4], [0, 2, 5], [1, 3, 4]] {
            let mut ys = vec![0.0f32; ids.len() * hidden];
            assert!(paged.expert_mlp_batch(1, &ids, &x, hidden, inter, &mut ys));
            for (i, &e) in ids.iter().enumerate() {
                let want = generic_mlp(&mut plain, 1, e as usize, &x, hidden, inter);
                for (a, b) in ys[i * hidden..(i + 1) * hidden].iter().zip(&want) {
                    assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "expert {e}: {a} vs {b}");
                }
            }
        }
        assert!(paged.stats().ram_hits > 0, "the second pass should hit the RAM tier");
        assert!(paged.reserved.iter().all(|r| !r), "a working slot stayed pinned");
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn a_small_cache_keeps_room_for_a_whole_layer_after_a_lookahead() {
        // A 2 GB card: fewer slots than two layers' experts. The look-ahead for
        // the next layer used to reserve half the cache, and the current layer,
        // announced in full, then found no free slot ("every slot is reserved").
        if !gpu::init() {
            return;
        }
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("weaver-engine-small-cache-{}.bin", std::process::id()));
        let (hidden, inter, ne, nl) = (32usize, 32usize, 6usize, 3usize);
        let layout = Layout::new(hidden, inter, 32);
        write_q4_container(&tmp, &fixture(hidden, inter, ne, nl), 32).unwrap();
        let mut paged = Q4Paged::new(Container::open(&tmp, layout.blob_bytes()).unwrap(), layout, ne, 8, true);
        assert!(paged.on_gpu(), "device tier expected");
        let all: Vec<u32> = (0..ne as u32).collect();
        paged.prefetch_layer(1, &all);
        assert!(paged.spec.len() <= 8 - ne, "the look-ahead took {} of 8 slots", paged.spec.len());
        // Every expert of the current layer still gets a slot.
        paged.begin_layer(0, &all);
        let mut rem = all.clone();
        while let Some(e) = paged.next_ready(0, &mut rem) {
            let _ = paged.expert(0, e as usize);
        }
        assert!(rem.is_empty());
        drop(paged);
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
}
