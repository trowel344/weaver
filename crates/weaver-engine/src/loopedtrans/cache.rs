use super::*;
use std::io;
use std::sync::Arc;

use weaver_model::safetensors::SafeTensors;

// ---------------------------------------------------------------------------
// VRAM expert cache
// ---------------------------------------------------------------------------

/// Slots for one encoding's experts (all such layers share a shape).
#[derive(Default)]
pub(crate) struct Pool {
    pub(crate) slot_bytes: usize,
    /// Experts of this encoding in the model.
    count: usize,
    pub(crate) slots: Vec<u64>,
    owner: Vec<Option<(usize, usize)>>,
    last_use: Vec<u64>,
    /// Which allocation each slot sits in. `cudaMalloc` hands out 2 MiB
    /// granules (a 2.1 MiB request takes 4), so slots that are not near a
    /// multiple of that are carved from larger allocations; the others are one
    /// allocation each.
    slot_arena: Vec<usize>,
    /// `(device base, live slots)`; a freed allocation keeps its place with base 0.
    pub(crate) arenas: Vec<(u64, usize)>,
}

impl Pool {
    /// Add up to `want` slots, `per` to an allocation (1: a slot is an allocation).
    fn grow(&mut self, want: usize, per: usize) {
        let mut left = want;
        while left > 0 {
            let n = left.min(per);
            let Some(base) = crate::gpu::alloc(n * self.slot_bytes) else { break };
            let a = self.arenas.len();
            self.arenas.push((base, n));
            for i in 0..n {
                self.slots.push(base + (i * self.slot_bytes) as u64);
                self.slot_arena.push(a);
            }
            left -= n;
        }
        self.owner.resize(self.slots.len(), None);
        self.last_use.resize(self.slots.len(), 0);
    }

    pub(crate) fn free_all(&mut self) {
        for a in self.arenas.drain(..) {
            if a.0 != 0 {
                crate::gpu::free_ptr(a.0);
            }
        }
        self.slots.clear();
    }
}

/// Experts resident on the card in their stored encoding, LRU over
/// `(layer, expert)`. A miss reads the expert's four tensors from the
/// checkpoint and copies them into a slot; nothing is re-encoded.
/// What the expert pager needs to know about a model, from any engine: the
/// expert matrix sizes, how many are routed, the activation caps (Inkling's
/// soft caps; `1e6` is plain SwiGLU), sizes for its scratch reserve, and the
/// looped layer range (for the optional loop-aware eviction).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertGeom {
    pub hidden: usize,
    pub inter: usize,
    pub top_k: usize,
    pub n_experts: usize,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub vocab: usize,
    /// `heads * head_dim` of the widest attention, for the scratch reserve.
    pub attn_width: usize,
    pub core: (usize, usize),
    /// VRAM left free beyond the KV and the scratch estimate.
    pub headroom: usize,
}

impl LoopConfig {
    pub fn expert_geom(&self) -> ExpertGeom {
        ExpertGeom {
            hidden: self.hidden,
            inter: self.inter,
            top_k: self.top_k,
            n_experts: self.n_experts,
            gate_cap: self.gate_cap,
            up_cap: self.up_cap,
            vocab: self.vocab,
            attn_width: self.heads * self.head_dim,
            core: self.looped.as_ref().map_or((0, 0), |l| (l.start, l.end)),
            // 1.2 GiB, not 640 MiB: with the smaller reserve Inkling's attention
            // scratch could not allocate at prefill (measured 2026-11-25).
            headroom: 1228 << 20,
        }
    }
}

pub struct GpuExperts {
    pub(crate) pools: Vec<Pool>,
    pub(crate) map: std::collections::HashMap<(usize, usize), (usize, usize)>,
    clock: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) bytes: u64,
    staging: Vec<u8>,
    /// Pinned host-RAM tier: the experts the card does not hold.
    pub(crate) ram: RamTiers,
    /// Demand misses per `(layer, expert)`: the background fill takes the hot ones first.
    heat: std::collections::HashMap<(usize, usize), u32>,
    /// Copies queued by [`prefetch_vram`](Self::prefetch_vram), not yet retired.
    inflight: Inflight,
    /// Keys prefetched to the card and not used yet.
    pfmark: std::collections::HashSet<(usize, usize)>,
    pub(crate) vpf: VramPrefetch,
    evict: Evict,
    /// Whether the pools were topped up from the card's free memory since the
    /// last prefill (prefill's scratch is gone by decode).
    grown: bool,
    /// Slots the post-prefill top-up added.
    pub(crate) grown_slots: usize,
}

/// Which slot a miss takes. `WEAVER_LOOP_EVICT=lru` (recency) or `loop`: the age
/// of a slot holding a core-loop layer's expert is divided by
/// `WEAVER_LOOP_EVICT_W` (core layers run `passes` times a token, so an expert
/// there is asked for more often than its last-use tick says).
#[derive(Clone, Copy)]
struct Evict {
    core: (usize, usize),
    w: f64,
}

impl Evict {
    fn from_env(cfg: &ExpertGeom) -> Evict {
        let looped = std::env::var("WEAVER_LOOP_EVICT").map_or(false, |v| v == "loop");
        let w = std::env::var("WEAVER_LOOP_EVICT_W").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(2.0);
        let core = cfg.core;
        Evict { core, w: if looped { w.max(1.0) } else { 1.0 } }
    }
}

/// A free slot, else the one with the largest (weighted) age among those the
/// call in progress does not use (`last_use < clock`).
fn pick_victim(pool: &Pool, clock: u64, ev: &Evict) -> Option<usize> {
    let ok = (0..pool.slots.len()).filter(|&s| pool.last_use[s] < clock);
    if ev.w <= 1.0 {
        return ok.min_by_key(|&s| pool.last_use[s]);
    }
    let score = |s: usize| -> f64 {
        match pool.owner[s] {
            None => f64::MAX,
            Some((l, _)) => (clock - pool.last_use[s]) as f64 / if l >= ev.core.0 && l < ev.core.1 { ev.w } else { 1.0 },
        }
    };
    ok.max_by(|&a, &b| score(a).total_cmp(&score(b)))
}

#[derive(Default)]
struct Inflight {
    /// Tier slots (pool, slot) being read by a copy up to the card.
    held: Vec<(usize, usize)>,
    /// Victims copied down into tier slots: `(pool, key, slot)`.
    saved: Vec<(usize, (usize, usize), usize)>,
    /// Card slots filled by a queued copy: `(key, (pool, slot))`.
    queued: Vec<((usize, usize), (usize, usize))>,
}

/// Counters of the copy-ahead into card slots (see [`GpuExperts::prefetch_vram`]).
#[derive(Default, Clone, Copy)]
pub struct VramPrefetch {
    pub on: bool,
    /// Experts copied ahead.
    pub issued: u64,
    /// Of those, found by the layer that needed them.
    pub used: u64,
    /// Time the host waited for the copy queue before a layer's MoE.
    pub wait_ns: u64,
}

/// The host-RAM tier: page-locked memory holding the experts that are *not* in
/// the VRAM cache. Exclusive: a blob evicted from the card is copied down into a
/// slot here (device to host DMA), and a miss that finds its expert here is
/// copied straight up from the pinned slot with no disk read and no staging
/// memcpy. Tiers together hold up to the whole expert set.
///
/// Slots are `blob` bytes (the size of the encoding in use, so a smaller GGUF
/// blob just gives more slots). Memory is taken in chunks of about 128 MiB, each
/// one `AlignedBuf` registered with the driver, only as the tier fills and only
/// while `MemAvailable` stays `RAM_TIER_HEADROOM` plus the chunk above zero; under
/// pressure the top chunks are unregistered and returned. The earlier pageable,
/// LRU, inclusive tier lost on this box (duplicate of the page cache, 2026-11-24).
#[derive(Default)]
pub(crate) struct RamTier {
    chunks: Vec<weaver_pager::align::AlignedBuf>,
    blob: usize,
    per_chunk: usize,
    /// Most slots the tier may ever hold (0: off).
    max_slots: usize,
    owner: Vec<Option<(usize, usize)>>,
    last: Vec<u64>,
    busy: Vec<bool>,
    free: Vec<usize>,
    map: std::collections::HashMap<(usize, usize), usize>,
    tick: u64,
    /// Capacity in bytes for the tier's report: slots it may hold.
    pub(crate) cap: usize,
    pub(crate) bytes: usize,
    /// Misses served from here instead of the drive.
    pub(crate) hits: u64,
    pub(crate) saves: u64,
    /// Blobs the background fill put here from the container.
    pub(crate) filled: u64,
    /// Lowest MemAvailable seen by the tier's own checks.
    pub(crate) min_avail: u64,
    /// Set when [`RamTier::set_up`] ran for the blob size in use.
    ready: bool,
    wanted: usize,
}

/// One [`RamTier`] per slot pool (the native container has up to 7 blob sizes):
/// each tier's slots are its pool's blob size.
pub(crate) struct RamTiers {
    pub(crate) t: Vec<RamTier>,
    pub(crate) ready: bool,
}

impl RamTiers {
    fn new(n: usize) -> RamTiers {
        RamTiers { t: (0..n).map(|_| RamTier::from_env()).collect(), ready: false }
    }

    /// Split what `MemAvailable` leaves above the headroom (and the env ceiling)
    /// over the pools, in proportion to the bytes each has off the card.
    fn set_up(&mut self, pools: &[Pool]) {
        self.ready = true;
        let wanted = self.t.first().map_or(0, |r| r.wanted);
        if wanted == 0 || !crate::gpu::init() {
            return;
        }
        let avail = mem_available().unwrap_or(0) as u64;
        let room = (avail.saturating_sub(crate::budget::RAM_TIER_HEADROOM) as usize).min(wanted);
        let off: Vec<usize> = pools.iter().map(|p| p.count.saturating_sub(p.slots.len())).collect();
        let total: f64 = pools.iter().zip(&off).map(|(p, &n)| (p.slot_bytes * n) as f64).sum();
        if total == 0.0 {
            return;
        }
        let scale = (room as f64 / total).min(1.0);
        for ((t, p), &n) in self.t.iter_mut().zip(pools).zip(&off) {
            t.set_up(p.slot_bytes, (n as f64 * scale) as usize);
        }
    }

    pub(crate) fn holds(&self, key: (usize, usize)) -> bool {
        self.t.iter().any(|r| r.holds(key))
    }

    pub(crate) fn bytes(&self) -> usize {
        self.t.iter().map(|r| r.bytes).sum()
    }
    pub(crate) fn cap(&self) -> usize {
        self.t.iter().map(|r| r.cap).sum()
    }
    pub(crate) fn hits(&self) -> u64 {
        self.t.iter().map(|r| r.hits).sum()
    }
    pub(crate) fn saves(&self) -> u64 {
        self.t.iter().map(|r| r.saves).sum()
    }
    pub(crate) fn filled(&self) -> u64 {
        self.t.iter().map(|r| r.filled).sum()
    }
    pub(crate) fn min_avail(&self) -> u64 {
        self.t.iter().map(|r| r.min_avail).min().unwrap_or(u64::MAX)
    }
    /// Give memory back on every tier if the machine is short.
    fn watch(&mut self) {
        for r in &mut self.t {
            r.watch();
        }
    }
}

const CHUNK_BYTES: usize = 128 << 20;
const REGROW_MARGIN: u64 = 512 << 20;

impl RamTier {
    /// `WEAVER_LOOP_RAM_TIER_MIB`: `auto` (the default) takes up to
    /// `MemAvailable - RAM_TIER_HEADROOM`; a number is a ceiling in MiB (same
    /// guard applies); `0` turns the tier off.
    fn from_env() -> RamTier {
        let mut t = RamTier::default();
        t.min_avail = u64::MAX;
        t.wanted = match std::env::var("WEAVER_LOOP_RAM_TIER_MIB").ok().as_deref() {
            None | Some("auto") | Some("") => usize::MAX,
            Some(v) => v.parse::<usize>().map_or(0, |mib| mib << 20),
        };
        t
    }

    /// Size the tier for `blob`-byte slots, at most `want_slots` of them (the
    /// experts the card cannot hold). Nothing is allocated until a slot is used.
    fn set_up(&mut self, blob: usize, max_slots: usize) {
        self.ready = true;
        if blob == 0 || max_slots == 0 {
            return;
        }
        self.blob = blob;
        self.per_chunk = (CHUNK_BYTES / blob).max(1);
        self.max_slots = max_slots;
        self.cap = self.max_slots * blob;
    }

    /// Whether `key` is held here (a miss on it needs no read).
    pub(crate) fn holds(&self, key: (usize, usize)) -> bool {
        self.map.contains_key(&key)
    }

    fn on(&self) -> bool {
        self.max_slots > 0
    }

    fn ptr(&mut self, s: usize) -> *mut u8 {
        let (c, i) = (s / self.per_chunk, s % self.per_chunk);
        // SAFETY: slot `s` lies inside chunk `c`, which was allocated for it.
        unsafe { self.chunks[c].as_mut_ptr().add(i * self.blob) }
    }

    /// Slots the next chunk would add (0: the tier is at its ceiling).
    fn next_chunk(&self) -> usize {
        let have = self.chunks.len() * self.per_chunk;
        if have >= self.max_slots {
            return 0;
        }
        self.per_chunk.min(self.max_slots - have)
    }

    /// A registered buffer of `bytes`, if the machine can spare it. Touches no
    /// tier state, so the background fill can build one off the cache's lock.
    fn make_chunk(bytes: usize) -> Option<(weaver_pager::align::AlignedBuf, u64)> {
        let avail = mem_available()? as u64;
        if avail < crate::budget::RAM_TIER_HEADROOM + bytes as u64 + REGROW_MARGIN {
            return None;
        }
        let mut buf = weaver_pager::align::AlignedBuf::lazy(bytes);
        if !crate::gpu::host_register(buf.as_mut_ptr(), bytes) {
            return None;
        }
        Some((buf, avail))
    }

    /// Take a chunk built by [`make_chunk`](Self::make_chunk) for `n` slots.
    fn adopt(&mut self, buf: weaver_pager::align::AlignedBuf, n: usize, avail: u64) {
        let have = self.chunks.len() * self.per_chunk;
        self.min_avail = self.min_avail.min(avail);
        self.chunks.push(buf);
        self.owner.resize(have + n, None);
        self.last.resize(have + n, 0);
        self.busy.resize(have + n, false);
        self.free.extend((have..have + n).rev());
    }

    /// Add a registered chunk of slots, if the machine can spare it.
    fn grow(&mut self) -> bool {
        let n = self.next_chunk();
        if n == 0 {
            return false;
        }
        let Some(avail) = mem_available() else { return false };
        self.min_avail = self.min_avail.min(avail as u64);
        match Self::make_chunk(n * self.blob) {
            Some((buf, avail)) => {
                self.adopt(buf, n, avail);
                true
            }
            None => false,
        }
    }

    /// Under pressure give the top chunks back (their blobs are dropped).
    fn watch(&mut self) {
        if let Some(avail) = mem_available() {
            let avail = avail as u64;
            self.min_avail = self.min_avail.min(avail);
            if avail < crate::budget::RAM_TIER_HEADROOM {
                let mut deficit = (crate::budget::RAM_TIER_HEADROOM - avail) as usize + (128 << 20);
                while deficit > 0 && !self.chunks.is_empty() {
                    let c = self.chunks.len() - 1;
                    let first = c * self.per_chunk;
                    if (first..self.owner.len()).any(|s| self.busy[s]) {
                        break;
                    }
                    let mut buf = self.chunks.pop().expect("chunk");
                    crate::gpu::host_unregister(buf.as_mut_ptr());
                    for s in first..self.owner.len() {
                        if let Some(k) = self.owner[s].take() {
                            self.map.remove(&k);
                            self.bytes -= self.blob;
                        }
                    }
                    self.free.retain(|&s| s < first);
                    self.owner.truncate(first);
                    self.last.truncate(first);
                    self.busy.truncate(first);
                    deficit = deficit.saturating_sub(buf.len());
                }
            }
        }
    }

    /// A free slot for a blob coming down from the card: a free one, a new
    /// chunk's, or the least recently used resident (dropped).
    fn claim(&mut self) -> Option<usize> {
        if self.free.is_empty() {
            self.grow();
        }
        let s = match self.free.pop() {
            Some(s) => s,
            None => {
                let s = (0..self.owner.len()).filter(|&s| !self.busy[s] && self.owner[s].is_some()).min_by_key(|&s| self.last[s])?;
                let k = self.owner[s].take().expect("owner");
                self.map.remove(&k);
                self.bytes -= self.blob;
                s
            }
        };
        self.busy[s] = true;
        Some(s)
    }

    /// Take `key` for a copy up to the card: its slot is busy until
    /// [`RamTier::release`].
    fn take(&mut self, key: (usize, usize)) -> Option<usize> {
        let s = self.map.remove(&key)?;
        self.owner[s] = None;
        self.bytes -= self.blob;
        self.busy[s] = true;
        self.hits += 1;
        Some(s)
    }

    /// A slot whose copy finished with nothing to keep.
    fn release(&mut self, s: usize) {
        self.busy[s] = false;
        self.free.push(s);
    }

    /// A slot whose blob arrived: it now holds `key`.
    fn keep(&mut self, s: usize, key: (usize, usize)) {
        self.busy[s] = false;
        if let Some(old) = self.map.insert(key, s) {
            // The same expert was already here (a fetch put it on the card
            // without taking it): one copy is enough.
            self.owner[old] = None;
            self.bytes -= self.blob;
            self.free.push(old);
        }
        self.tick += 1;
        self.last[s] = self.tick;
        self.owner[s] = Some(key);
        self.bytes += self.blob;
        self.saves += 1;
    }
}

impl Drop for RamTier {
    fn drop(&mut self) {
        for c in &mut self.chunks {
            crate::gpu::host_unregister(c.as_mut_ptr());
        }
    }
}

/// `MemAvailable` from /proc/meminfo, in bytes.
fn mem_available() -> Option<usize> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = t.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<usize>().ok().map(|kb| kb << 10)
}

/// Byte offsets of `(scale13, packed2, scale2)` in a slot, 256-aligned.
pub(crate) fn slot_layout(ex: &Experts) -> (usize, usize, usize, usize) {
    if let Some(n) = ex.nat {
        // Native blob: header, w13 data at NAT_HDR, w2 data at `off2`; the
        // block scales live inside the blocks.
        return (0, n.off2, 0, n.size);
    }
    let al = |v: usize| v.div_ceil(256) * 256;
    let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
    let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
    let o_s13 = al(p13);
    let o_p2 = o_s13 + al(s13);
    let o_s2 = o_p2 + al(p2);
    (o_s13, o_p2, o_s2, o_s2 + al(s2))
}

/// The slot pool of a layer's experts: one per encoding, and for native blobs
/// one per distinct blob size (the layers' quantization types differ).
fn fmt_index(ex: &Experts) -> usize {
    match ex.fmt {
        ExpertFmt::Native => ex.nat.map_or(3, |n| n.pool),
        f => fmt_kind(f),
    }
}

fn fmt_kind(f: ExpertFmt) -> usize {
    match f {
        ExpertFmt::Nvfp4 => 0,
        ExpertFmt::Mxfp8 => 1,
        ExpertFmt::Int3 => 2,
        ExpertFmt::Native => 3,
    }
}

/// The `fmt` argument of the card's expert kernels: 0 NVFP4, 1 MXFP8, 2 int3,
/// or `0x10000 | ggml type of w13 << 8 | ggml type of w2` for native blobs.
pub(crate) fn gpu_fmt(ex: &Experts) -> i32 {
    match (ex.fmt, ex.nat) {
        (ExpertFmt::Native, Some(n)) => 0x10000 | (n.ty13 as i32) << 8 | n.ty2 as i32,
        _ => fmt_index(ex) as i32,
    }
}

/// Byte offset of w13's data inside a slot (past the native header).
pub(crate) fn p13_offset(ex: &Experts) -> u64 {
    if ex.nat.is_some() {
        crate::loopedtrans::gguf::NAT_HDR as u64
    } else {
        0
    }
}

/// The native expert container written by `loopedtrans_pack --native`: the
/// file's own quantized blocks, one blob per (layer, expert), a layer's blobs
/// the same size, layers back to back. `<prefix>.json` has the layouts.
pub struct NatStore {
    file: std::fs::File,
    /// The same file opened `O_DIRECT`, for the RAM tier's background fill (no
    /// page-cache copy of what the tier is about to hold).
    direct: Option<std::fs::File>,
    pub(crate) slot: usize,
    pub(crate) ty13: Vec<u32>,
    pub(crate) ty2: Vec<u32>,
    pub(crate) size: Vec<usize>,
    pub(crate) off2: Vec<usize>,
    off: Vec<u64>,
    pub(crate) o13: Vec<f32>,
    pub(crate) o2: Vec<f32>,
    /// Distinct blob sizes, ascending: slot pool `3 + i` holds size `i`.
    pub(crate) sizes: Vec<usize>,
}

impl NatStore {
    fn open(prefix: &str) -> io::Result<NatStore> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("native container: {m}"));
        let meta = weaver_model::json::Json::parse(&std::fs::read_to_string(format!("{prefix}.json"))?).map_err(|e| bad(e))?;
        let get = |k: &str| meta.get(k).ok_or_else(|| bad(format!("no {k}")));
        let us = |k: &str| get(k).and_then(|v| v.as_usize().ok_or_else(|| bad(format!("{k} not a number"))));
        let arr = |k: &str| -> io::Result<Vec<f64>> {
            get(k)?.as_array().ok_or_else(|| bad(format!("{k} not an array")))?.iter().map(|v| v.as_f64().ok_or_else(|| bad(format!("{k} entry")))).collect()
        };
        let (layers, experts) = (us("layers")?, us("experts")?);
        let u = |k: &str| -> io::Result<Vec<usize>> { Ok(arr(k)?.into_iter().map(|v| v as usize).collect()) };
        let st = NatStore {
            file: std::fs::File::open(format!("{prefix}.bin"))?,
            direct: {
                use std::os::unix::fs::OpenOptionsExt;
                let flag = if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o40000 };
                std::fs::OpenOptions::new().read(true).custom_flags(flag).open(format!("{prefix}.bin")).ok()
            },
            slot: us("slot")?,
            ty13: u("ty13")?.into_iter().map(|v| v as u32).collect(),
            ty2: u("ty2")?.into_iter().map(|v| v as u32).collect(),
            size: u("size")?,
            off2: u("off2")?,
            off: arr("off")?.into_iter().map(|v| v as u64).collect(),
            o13: arr("o13")?.into_iter().map(|v| v as f32).collect(),
            o2: arr("o2")?.into_iter().map(|v| v as f32).collect(),
            sizes: Vec::new(),
        };
        if [st.ty13.len(), st.ty2.len(), st.size.len(), st.off2.len(), st.off.len()].iter().any(|&n| n != layers) || st.o13.len() != layers * experts || st.o2.len() != layers * experts {
            return Err(bad("array lengths do not match layers x experts".into()));
        }
        let mut sizes = st.size.clone();
        sizes.sort_unstable();
        sizes.dedup();
        Ok(NatStore { sizes, ..st })
    }

    /// The slot pool of `layer`'s blobs.
    pub(crate) fn pool(&self, layer: usize) -> usize {
        3 + self.sizes.iter().position(|&s| s == self.size[layer]).unwrap_or(0)
    }

    pub(crate) fn read_at(&self, layer: usize, e: usize, out: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let n = self.size[layer];
        self.file.read_exact_at(&mut out[..n], self.off[layer] + (e * n) as u64)
    }
}

impl NatStore {
    /// [`read_at`](Self::read_at) through `O_DIRECT` (a 512-aligned covering
    /// range into a reusable aligned buffer), falling back to the buffered read.
    pub(crate) fn read_direct(&self, layer: usize, e: usize, out: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let Some(d) = self.direct.as_ref() else { return self.read_at(layer, e, out) };
        let n = self.size[layer];
        let off = self.off[layer] + (e * n) as u64;
        let a = off & !511;
        let len = (((off + n as u64 + 511) & !511) - a) as usize;
        thread_local! {
            static BUF: std::cell::RefCell<Option<weaver_pager::align::AlignedBuf>> = const { std::cell::RefCell::new(None) };
        }
        BUF.with(|b| {
            let mut b = b.borrow_mut();
            if b.as_ref().map_or(true, |x| x.len() < len) {
                *b = Some(weaver_pager::align::AlignedBuf::new(len));
            }
            let buf = b.as_mut().expect("buffer").as_mut_slice();
            let need = (off - a) as usize + n;
            let mut got = 0usize;
            while got < need {
                match d.read_at(&mut buf[got..len], a + got as u64) {
                    Ok(0) => break,
                    Ok(r) => got += r,
                    Err(er) if er.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            if got < need {
                return self.read_at(layer, e, out);
            }
            out[..n].copy_from_slice(&buf[(off - a) as usize..(off - a) as usize + n]);
            Ok(())
        })
    }
}

static NAT_PREFIX: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// The native container beside a checkpoint: `<dir>-nat`, or `WEAVER_LOOP_NATIVE`
/// (a prefix; empty or `0` turns the native tier off, for A/B runs).
fn nat_autoload(dir: &std::path::Path) {
    NAT_PREFIX.get_or_init(|| {
        if let Ok(p) = std::env::var("WEAVER_LOOP_NATIVE") {
            if p.is_empty() || p == "0" {
                return None;
            }
            if p != "1" {
                return Some(p);
            }
        }
        let p = format!("{}-nat", dir.to_string_lossy());
        (std::path::Path::new(&format!("{p}.bin")).exists() && std::path::Path::new(&format!("{p}.json")).exists()).then_some(p)
    });
}

/// Use the native container at `prefix` (`.json` / `.bin`) for this process,
/// when none has been chosen yet: the general engine's packed checkpoints keep
/// theirs beside `dense/`, not at Inkling's `<dir>-nat`.
pub(crate) fn nat_use(prefix: &str) {
    NAT_PREFIX.get_or_init(|| Some(prefix.to_string()));
}

pub(crate) fn nat_store() -> Option<&'static NatStore> {
    static S: std::sync::OnceLock<Option<NatStore>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let p = NAT_PREFIX.get()?.as_deref()?.to_string();
        match NatStore::open(&p) {
            Ok(s) => {
                eprintln!("inkling: native experts from {p}.bin ({} blob sizes, largest {:.2} MiB)", s.sizes.len(), s.slot as f64 / 1048576.0);
                Some(s)
            }
            Err(e) => {
                eprintln!("inkling: native container {p}: {e}");
                None
            }
        }
    })
    .as_ref()
}

/// The int3 expert container: one fixed-size slot per (layer, expert), written
/// by `loopedtrans_pack`. Its prefix (`.bin` and `.json`) is `WEAVER_LOOP_Q3` if set, and
/// otherwise `<checkpoint dir>-q3` / `<checkpoint dir>.q3`, so a model that was
/// quantised beside itself needs no environment at all.
pub struct Q3Store {
    file: std::fs::File,
    /// The same file opened `O_DIRECT`. Buffered reads of a 10 GB container go
    /// through the page cache at 0.9-1.4 GB/s on this drive; direct reads at
    /// queue depth 2+ run at 3.2 GB/s (measured 2026-12-02). `None` when the
    /// open is refused or `WEAVER_LOOP_Q3_DIRECT=0`.
    direct: Option<std::fs::File>,
    slot: usize,
    experts: usize,
}

fn json_field(text: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\":");
    let at = text.find(&pat)? + pat.len();
    text[at..].trim_start().chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

impl Q3Store {
    fn open(prefix: &str) -> io::Result<Q3Store> {
        let meta = std::fs::read_to_string(format!("{prefix}.json"))?;
        let need = |k: &str| {
            json_field(&meta, k).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("int3 container: no {k}")))
        };
        let path = format!("{prefix}.bin");
        let direct = if std::env::var("WEAVER_LOOP_Q3_DIRECT").map(|v| v == "0").unwrap_or(false) {
            None
        } else {
            use std::os::unix::fs::OpenOptionsExt;
            // O_DIRECT is 0o40000 on x86 and 0o200000 on arm64.
            let flag = if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o40000 };
            std::fs::OpenOptions::new().read(true).custom_flags(flag).open(&path).ok()
        };
        Ok(Q3Store { file: std::fs::File::open(&path)?, direct, slot: need("slot")?, experts: need("experts")? })
    }

    fn read_at(&self, layer: usize, e: usize, out: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let off = ((layer * self.experts + e) * self.slot) as u64;
        // O_DIRECT wants 512-byte offset and length (the buffer needs only 4).
        if let Some(d) = self.direct.as_ref().filter(|_| off % 512 == 0 && out.len() % 512 == 0) {
            if d.read_exact_at(out, off).is_ok() {
                return Ok(());
            }
        }
        self.file.read_exact_at(out, off)
    }
}

/// Prefix of the int3 container, if any. Set once: an explicit
/// `WEAVER_LOOP_Q3`, else the names `loopedtrans_pack` containers are built under beside
/// the checkpoint.
static Q3_PREFIX: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// Look for an int3 container beside a checkpoint being loaded.
pub fn q3_autoload(dir: &std::path::Path) {
    nat_autoload(dir);
    Q3_PREFIX.get_or_init(|| {
        // An empty `WEAVER_LOOP_Q3` turns the int3 tier off, for A/B runs.
        if let Ok(p) = std::env::var("WEAVER_LOOP_Q3") {
            return (!p.is_empty()).then_some(p);
        }
        let base = dir.to_string_lossy();
        [format!("{base}-q3"), format!("{base}.q3")].into_iter().find(|p| {
            std::path::Path::new(&format!("{p}.bin")).exists() && std::path::Path::new(&format!("{p}.json")).exists()
        })
    });
}

fn q3_prefix() -> Option<&'static str> {
    Q3_PREFIX.get().and_then(|p| p.as_deref())
}

pub(crate) fn q3_store() -> Option<&'static Q3Store> {
    static S: std::sync::OnceLock<Option<Q3Store>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let p = q3_prefix()?.to_string();
        match Q3Store::open(&p) {
            Ok(s) => {
                eprintln!("inkling: int3 experts from {p}.bin");
                Some(s)
            }
            Err(e) => {
                eprintln!("inkling: int3 container {p}: {e}");
                None
            }
        }
    })
    .as_ref()
}

impl GpuExperts {
    /// Size the pools from free VRAM (less a reserve for staging and the
    /// driver), split by each encoding's share of the expert bytes.
    /// `WEAVER_LOOP_EXPERT_MIB` sets the budget explicitly.
    pub(crate) fn new(cfg: &ExpertGeom, layers: &[&Experts], kv_reserve: usize) -> Option<GpuExperts> {
        let npools = layers.iter().map(|l| fmt_index(l) + 1).max().unwrap_or(3).max(3);
        let mut bytes_by = vec![0usize; npools];
        let mut slot_by = vec![0usize; npools];
        let mut count_by = vec![0usize; npools];
        for l in layers {
            let k = fmt_index(l);
            let sz = slot_layout(l).3;
            slot_by[k] = slot_by[k].max(sz);
            bytes_by[k] += sz * cfg.n_experts;
            count_by[k] += cfg.n_experts;
        }
        let budget = match std::env::var("WEAVER_LOOP_EXPERT_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(mib) => mib << 20,
            None => {
                let (free, _) = crate::gpu::mem_info()?;
                // Beyond the KV: prefill scratch — the unembedding GEMM's
                // output alone is `chunk x vocab` floats — plus staging.
                let scratch = 8 * cfg.vocab * 4 + MOE_ROWS * cfg.top_k * (4 * cfg.inter + cfg.hidden) * 4 + ATTN_ROWS * cfg.attn_width * 4 * 3;
                // 1.2 GiB of headroom, not 640 MiB: with the smaller reserve the
                // attention scratch could not allocate at prefill (rc -3) and the
                // run fell back to host attention or refused outright — 512
                // tokens of prefill panicked at the default budget and worked at
                // WEAVER_LOOP_EXPERT_MIB=5200 (measured 2026-11-25).
                (free.max(0) as usize).saturating_sub(cfg.headroom + kv_reserve + scratch)
            }
        };
        let total: usize = bytes_by.iter().sum();
        if total == 0 || budget < 64 << 20 {
            return None;
        }
        let mut pools = Vec::new();
        for k in 0..npools {
            let mut p = Pool { slot_bytes: slot_by[k], count: count_by[k], ..Default::default() };
            if slot_by[k] > 0 {
                let share = (budget as f64 * bytes_by[k] as f64 / total as f64) as usize;
                let want = (share / slot_by[k]).min(count_by[k]);
                // Slots are carved 16 to an allocation: cudaMalloc rounds each
                // request up to 2 MiB granules, so a 3.5 MB int3 slot alone took
                // 4 MiB and a 2.1 MiB native one took 4.
                p.grow(want, 16);
            }
            pools.push(p);
        }
        if pools.iter().all(|p| p.slots.is_empty()) {
            return None;
        }
        Some(GpuExperts { pools, map: Default::default(), clock: 0, hits: 0, misses: 0, bytes: 0, staging: Vec::new(), ram: RamTiers::new(npools), heat: Default::default(), inflight: Inflight::default(), pfmark: Default::default(), evict: Evict::from_env(cfg), grown: false, grown_slots: 0, vpf: VramPrefetch { on: std::env::var("WEAVER_LOOP_VRAM_PF").map_or(true, |v| v != "0"), ..Default::default() } })
    }

    /// Free least-recently-used slots, from the pool with the most, until about
    /// `bytes` are released. Slots of the call in progress are kept.
    pub(crate) fn release(&mut self, bytes: usize) -> usize {
        self.settle();
        let mut freed = 0usize;
        while freed < bytes {
            let Some(k) = (0..self.pools.len()).filter(|&k| !self.pools[k].slots.is_empty()).max_by_key(|&k| self.pools[k].slots.len()) else { break };
            let pool = &mut self.pools[k];
            // The allocation, none of whose slots serve the call in progress,
            // that was used least recently.
            let mut score = vec![0u64; pool.arenas.len()];
            let mut busy = vec![false; pool.arenas.len()];
            for s in 0..pool.slots.len() {
                let a = pool.slot_arena[s];
                busy[a] |= pool.last_use[s] >= self.clock;
                score[a] = score[a].max(pool.last_use[s]);
            }
            let Some(a) = (0..pool.arenas.len()).filter(|&a| !busy[a] && pool.arenas[a].0 != 0).min_by_key(|&a| score[a]) else { break };
            let mut members: Vec<usize> = (0..pool.slots.len()).filter(|&s| pool.slot_arena[s] == a).collect();
            members.sort_unstable_by(|x, y| y.cmp(x));
            for s in members {
                if let Some(old) = pool.owner[s].take() {
                    self.map.remove(&old);
                }
                pool.slots.swap_remove(s);
                pool.owner.swap_remove(s);
                pool.last_use.swap_remove(s);
                pool.slot_arena.swap_remove(s);
                // swap_remove moved the last slot into `s`: repoint its map entry.
                if s < pool.slots.len() {
                    if let Some(o) = pool.owner[s] {
                        self.map.insert(o, (k, s));
                    }
                }
                freed += pool.slot_bytes;
            }
            crate::gpu::free_ptr(pool.arenas[a].0);
            pool.arenas[a] = (0, 0);
        }
        freed
    }

    /// Decode no longer needs prefill's scratch: put the card's free memory
    /// (less `WEAVER_LOOP_DECODE_RESERVE_MIB`, default 256) into more expert
    /// slots, split like the first sizing. Prefill gives slots back through
    /// [`release`](Self::release) when its scratch cannot allocate.
    fn grow_free(&mut self) {
        self.grown = true;
        let reserve = std::env::var("WEAVER_LOOP_DECODE_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20;
        if std::env::var("WEAVER_LOOP_DECODE_GROW").map_or(false, |v| v == "0") {
            return;
        }
        let Some((free, _)) = crate::gpu::mem_info() else { return };
        let spare = (free.max(0) as usize).saturating_sub(reserve);
        if std::env::var_os("WEAVER_LOOP_DEBUG_GROW").is_some() {
            eprintln!("grow_free: {} MiB free, spare {} MiB", free >> 20, spare >> 20);
        }
        let off: Vec<usize> = self.pools.iter().map(|p| p.count.saturating_sub(p.slots.len())).collect();
        let total: usize = self.pools.iter().zip(&off).map(|(p, &n)| p.slot_bytes * n).sum();
        if total == 0 || spare < 32 << 20 {
            return;
        }
        for (p, &n) in self.pools.iter_mut().zip(&off) {
            if p.slot_bytes == 0 || n == 0 {
                continue;
            }
            let share = (spare as f64 * (p.slot_bytes * n) as f64 / total as f64) as usize;
            let want = (share / p.slot_bytes).min(n);
            let before = p.slots.len();
            p.grow(want, 16);
            self.grown_slots += p.slots.len() - before;
        }
    }

    /// Retire the copies [`prefetch_vram`](Self::prefetch_vram) queued: wait for
    /// the copy stream, free the tier slots they read and keep the victims they
    /// saved. Called before anything looks at the slots.
    fn settle(&mut self) {
        let f = &mut self.inflight;
        if f.queued.is_empty() && f.held.is_empty() && f.saved.is_empty() {
            return;
        }
        let t = std::time::Instant::now();
        let ok = crate::gpu::copy_wait();
        self.vpf.wait_ns += t.elapsed().as_nanos() as u64;
        for (k, s) in std::mem::take(&mut self.inflight.held) {
            self.ram.t[k].release(s);
        }
        for (k, old, d) in std::mem::take(&mut self.inflight.saved) {
            if ok {
                self.ram.t[k].keep(d, old);
            } else {
                self.ram.t[k].release(d);
            }
        }
        let queued = std::mem::take(&mut self.inflight.queued);
        if !ok {
            for (key, (k, slot)) in queued {
                self.map.remove(&key);
                self.pfmark.remove(&key);
                self.pools[k].owner[slot] = None;
                self.pools[k].last_use[slot] = 0;
            }
        }
    }

    /// Queue copies of the experts the next layers are predicted to use, from
    /// the RAM tier into card slots, on the copy stream: they run while this
    /// layer's MoE computes and the next layer's dense half queues, and nothing
    /// waits for them until the layer that needs them starts
    /// ([`settle`](Self::settle)). Slots the call in progress uses
    /// (`last_use == clock`) and the predicted experts already resident are
    /// never victims. Only tier-held experts are copied (no disk read here).
    pub(crate) fn prefetch_vram(&mut self, plan: &[(usize, &Experts, &[usize])]) {
        if !self.vpf.on || !self.ram.ready {
            return;
        }
        for &(layer, _, es) in plan {
            for &e in es {
                if let Some(&(pk, slot)) = self.map.get(&(layer, e)) {
                    self.pools[pk].last_use[slot] = self.clock;
                }
            }
        }
        for &(layer, ex, es) in plan {
            let k = fmt_index(ex);
            let total = slot_layout(ex).3;
            if !self.ram.t[k].on() || self.ram.t[k].blob != total || total > self.pools[k].slot_bytes {
                continue;
            }
            for &e in es {
                let key = (layer, e);
                if self.map.contains_key(&key) || !self.ram.t[k].holds(key) {
                    continue;
                }
                let pool = &mut self.pools[k];
                let Some(slot) = pick_victim(pool, self.clock, &self.evict) else { break };
                let addr = pool.slots[slot];
                let Some(h) = self.ram.t[k].take(key) else { continue };
                if let Some(old) = pool.owner[slot].take() {
                    self.map.remove(&old);
                    self.pfmark.remove(&old);
                    if let Some(d) = self.ram.t[k].claim() {
                        let p = self.ram.t[k].ptr(d);
                        if unsafe { crate::gpu::copy_out_pinned(p, addr, total) } {
                            self.inflight.saved.push((k, old, d));
                        } else {
                            self.ram.t[k].release(d);
                        }
                    }
                }
                let p = self.ram.t[k].ptr(h);
                self.inflight.held.push((k, h));
                if unsafe { crate::gpu::copy_in_pinned(addr, p, total) } {
                    let pool = &mut self.pools[k];
                    pool.owner[slot] = Some(key);
                    pool.last_use[slot] = self.clock;
                    self.map.insert(key, (k, slot));
                    self.pfmark.insert(key);
                    self.inflight.queued.push((key, (k, slot)));
                    self.vpf.issued += 1;
                } else {
                    self.pools[k].last_use[slot] = 0;
                }
            }
        }
    }

    /// Load every expert of `es` that is not resident, reading them from the
    /// checkpoint in parallel (one reader per expert, up to eight at once)
    /// before copying each into its slot. Each miss takes a distinct
    /// least-recently-used slot outside the call in progress; when the pool
    /// runs out, the rest are left to [`fetch`](Self::fetch).
    fn load_many(&mut self, st: &SafeTensors, layer: usize, ex: &Experts, es: &[usize], pf: Option<&Prefetch>) -> io::Result<()> {
        self.settle();
        let k = fmt_index(ex);
        let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
        if total > self.pools[k].slot_bytes {
            return Ok(());
        }
        let mut seen = std::collections::HashSet::new();
        let mut jobs: Vec<(usize, usize, Option<(usize, usize)>)> = Vec::new(); // (expert, slot, victim)
        for &e in es {
            if !seen.insert(e) {
                continue;
            }
            if let Some(&(pk, slot)) = self.map.get(&(layer, e)) {
                self.pools[pk].last_use[slot] = self.clock;
                if self.pfmark.remove(&(layer, e)) {
                    self.vpf.used += 1;
                }
                continue;
            }
            *self.heat.entry((layer, e)).or_insert(0) += 1;
            let pool = &mut self.pools[k];
            let Some(slot) = pick_victim(pool, self.clock, &self.evict) else { break };
            pool.last_use[slot] = self.clock; // reserved for this call
            let old = pool.owner[slot].take();
            if let Some(old) = old {
                self.map.remove(&old);
                self.pfmark.remove(&old);
            }
            jobs.push((e, slot, old));
        }
        if jobs.is_empty() {
            return Ok(());
        }
        if !self.ram.ready {
            self.ram.set_up(&self.pools);
        }
        let tier = self.ram.t[k].on() && self.ram.t[k].blob == total;
        let _ = (o_s13, o_p2, o_s2);
        // A prefetched copy (read ahead while the previous layer computed)
        // replaces the read.
        let read = |e: usize| -> io::Result<Vec<u8>> {
            match pf.and_then(|p| p.take(layer, e)) {
                Some(b) => Ok(b),
                None => read_blob(st, ex, e),
            }
        };
        for batch in jobs.chunks(readers()) {
            let tr = std::time::Instant::now();
            if tier {
                self.ram.watch();
            }
            // Tier hits need no read; the rest are read in parallel.
            let held: Vec<Option<usize>> = batch.iter().map(|&(e, _, _)| if tier { self.ram.t[k].take((layer, e)) } else { None }).collect();
            let bufs: Vec<Option<io::Result<Vec<u8>>>> = std::thread::scope(|s| {
                let hs: Vec<_> = batch.iter().zip(&held).map(|(&(e, _, _), h)| {
                    let need = h.is_none();
                    let read = &read;
                    s.spawn(move || need.then(|| read(e)))
                }).collect();
                hs.into_iter().map(|h| h.join().expect("expert reader")).collect()
            });
            prof_add(4, tr);
            let tc = std::time::Instant::now();
            // One DMA queue for the batch, waited on once. Each victim is saved
            // to a tier slot (device to host) before its card slot is refilled:
            // the copies share a stream, so the order is the queue's.
            let mut queued = Vec::with_capacity(batch.len());
            let mut saved: Vec<((usize, usize), usize)> = Vec::new();
            let mut err = None;
            for ((&(e, slot, victim), buf), h) in batch.iter().zip(bufs).zip(&held) {
                let addr = self.pools[k].slots[slot];
                if let (true, Some(old)) = (tier, victim) {
                    if let Some(d) = self.ram.t[k].claim() {
                        let p = self.ram.t[k].ptr(d);
                        if unsafe { crate::gpu::copy_out_pinned(p, addr, total) } {
                            saved.push((old, d));
                        } else {
                            self.ram.t[k].release(d);
                        }
                    }
                }
                let ok = match (h, buf) {
                    (Some(s), _) => {
                        let p = self.ram.t[k].ptr(*s);
                        unsafe { crate::gpu::copy_in_pinned(addr, p, total) }
                    }
                    (None, Some(Ok(b))) => crate::gpu::copy_in_async(addr, &b),
                    (None, Some(Err(er))) => {
                        err.get_or_insert(er);
                        false
                    }
                    (None, None) => false,
                };
                if ok {
                    queued.push((e, slot));
                } else {
                    self.pools[k].last_use[slot] = 0;
                }
            }
            let waited = crate::gpu::copy_wait();
            for s in held.iter().flatten() {
                self.ram.t[k].release(*s);
            }
            for (old, d) in saved {
                if waited {
                    self.ram.t[k].keep(d, old);
                } else {
                    self.ram.t[k].release(d);
                }
            }
            if !waited {
                for (_, slot) in queued.drain(..) {
                    self.pools[k].last_use[slot] = 0;
                }
            }
            for (e, slot) in queued {
                let pool = &mut self.pools[k];
                pool.owner[slot] = Some((layer, e));
                self.map.insert((layer, e), (k, slot));
                self.misses += 1;
                self.bytes += total as u64;
            }
            prof_add(5, tc);
            if let Some(er) = err {
                return Err(er);
            }
        }
        Ok(())
    }

    /// The device address of `(layer, e)`, loading it on a miss. Slots used in
    /// the current call (`last_use == clock`) are never evicted.
    fn fetch(&mut self, st: &SafeTensors, layer: usize, ex: &Experts, e: usize) -> io::Result<Option<u64>> {
        self.settle();
        let k = fmt_index(ex);
        if let Some(&(pk, slot)) = self.map.get(&(layer, e)) {
            self.pools[pk].last_use[slot] = self.clock;
            self.hits += 1;
            return Ok(Some(self.pools[pk].slots[slot]));
        }
        let pool = &mut self.pools[k];
        let Some(slot) = pick_victim(pool, self.clock, &self.evict) else {
            return Ok(None);
        };
        let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
        if total > pool.slot_bytes {
            return Ok(None);
        }
        let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
        let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
        self.staging.clear();
        self.staging.resize(total, 0);
        if let Some(q) = nat_store().filter(|_| ex.nat.is_some()) {
            q.read_at(ex.layer, e, &mut self.staging)?;
        } else if let Some(q) = q3_store() {
            q.read_at(ex.layer, e, &mut self.staging)?;
        } else {
            st.read_raw_at(&ex.w13, (e * p13) as u64, &mut self.staging[..p13])?;
            st.read_raw_at(&format!("{}_scale", ex.w13), (e * s13) as u64, &mut self.staging[o_s13..o_s13 + s13])?;
            st.read_raw_at(&ex.w2, (e * p2) as u64, &mut self.staging[o_p2..o_p2 + p2])?;
            st.read_raw_at(&format!("{}_scale", ex.w2), (e * s2) as u64, &mut self.staging[o_s2..o_s2 + s2])?;
        }
        let addr = pool.slots[slot];
        if !crate::gpu::copy_in(addr, &self.staging) {
            return Ok(None);
        }
        if let Some(old) = pool.owner[slot].take() {
            self.map.remove(&old);
        }
        pool.owner[slot] = Some((layer, e));
        pool.last_use[slot] = self.clock;
        self.map.insert((layer, e), (k, slot));
        self.misses += 1;
        self.bytes += total as u64;
        Ok(Some(addr))
    }

    /// `n` rows' MoE on the card: the assignments sorted by expert, one group
    /// per expert, launched in batches of resident experts. When the pool
    /// cannot hold every expert the chunk needs at once, a batch is flushed
    /// (the launch synchronises) and the call's slots become evictable again.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rows(&mut self, st: &SafeTensors, c: &ExpertGeom, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], n: usize) -> io::Result<Option<Vec<f32>>> {
        self.run_rows_io(st, c, layer, ex, picked, weights, x, n, None, None)
    }

    /// [`run_rows`](Self::run_rows) with the rows and the result on the card
    /// (`dev` = input and output buffers, `n x d` floats each): `Some(empty)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_rows_dev(&mut self, st: &SafeTensors, c: &ExpertGeom, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x_dev: u64, out_dev: u64, n: usize, pf: Option<&Prefetch>) -> io::Result<bool> {
        Ok(self.run_rows_io(st, c, layer, ex, picked, weights, &[], n, Some((x_dev, out_dev)), pf)?.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rows_io(&mut self, st: &SafeTensors, c: &ExpertGeom, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], n: usize, dev: Option<(u64, u64)>, pf: Option<&Prefetch>) -> io::Result<Option<Vec<f32>>> {
        let (d, k) = (c.hidden, c.top_k);
        // A layer's experts are loaded once for all the rows, then the rows go
        // through in tiles that bound the card's assignment scratch.
        self.clock += 1;
        self.grown = false;
        let mut all: Vec<usize> = picked.to_vec();
        all.sort_unstable();
        all.dedup();
        let t = std::time::Instant::now();
        self.load_many(st, layer, ex, &all, pf)?;
        prof_add(3, t);
        if n > MOE_ROWS {
            let mut y = Vec::with_capacity(n * d);
            for r0 in (0..n).step_by(MOE_ROWS) {
                let m = MOE_ROWS.min(n - r0);
                let (xs, dv) = match dev {
                    Some((xd, od)) => (&x[..0], Some((xd + (r0 * d * 4) as u64, od + (r0 * d * 4) as u64))),
                    None => (&x[r0 * d..(r0 + m) * d], None),
                };
                match self.run_rows_tile(st, c, layer, ex, &picked[r0 * k..(r0 + m) * k], &weights[r0 * k..(r0 + m) * k], xs, m, dv)? {
                    Some(o) => y.extend(o),
                    None => return Ok(None),
                }
            }
            return Ok(Some(y));
        }
        self.run_rows_tile(st, c, layer, ex, picked, weights, x, n, dev)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rows_tile(&mut self, st: &SafeTensors, c: &ExpertGeom, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], n: usize, dev: Option<(u64, u64)>) -> io::Result<Option<Vec<f32>>> {
        let (d, k) = (c.hidden, c.top_k);
        let total = n * k;
        // Assignment order: by expert, then by row.
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by_key(|&a| (picked[a], a));
        let mut x_index = vec![0i32; total];
        let mut wts = vec![0f32; total];
        let mut asg = vec![0i32; total];
        for (pos, &a) in order.iter().enumerate() {
            x_index[pos] = (a / k) as i32;
            wts[pos] = weights[a];
            asg[a] = pos as i32;
        }
        let begin = |x: &[f32]| match dev {
            Some((xd, _)) => crate::gpu::pf_moe_begin(xd, n, d, c.inter, k, &x_index, &wts, &asg),
            None => crate::gpu::loop_rows_begin(x, n, d, c.inter, k, &x_index, &wts, &asg),
        };
        if !begin(x) && (self.release(256 << 20) == 0 || !begin(x)) {
            return Ok(None);
        }
        let fmt = gpu_fmt(ex);
        let (o_s13, o_p2, o_s2, _) = slot_layout(ex);
        let nv = ex.has_outer();
        let mut batch: Vec<crate::gpu::LoopGroupDev> = Vec::new();
        let mut a0 = 0usize;
        while a0 < total {
            let e = picked[order[a0]];
            let mut a1 = a0;
            while a1 < total && picked[order[a1]] == e {
                a1 += 1;
            }
            let addr = match self.fetch(st, layer, ex, e)? {
                Some(a) => a,
                None => {
                    // Pool full of this call's experts: run what is staged,
                    // then let the call's slots be reused.
                    if !crate::gpu::loop_rows_groups(fmt, &batch, d, c.inter, c.gate_cap, c.up_cap) {
                        return Ok(None);
                    }
                    batch.clear();
                    self.clock += 1;
                    match self.fetch(st, layer, ex, e)? {
                        Some(a) => a,
                        None => return Ok(None),
                    }
                }
            };
            batch.push(crate::gpu::LoopGroupDev {
                p13: addr + p13_offset(ex),
                s13: addr + o_s13 as u64,
                p2: addr + o_p2 as u64,
                s2: addr + o_s2 as u64,
                o13: if nv { ex.outer13[e] } else { 1.0 },
                o2: if nv { ex.outer2[e] } else { 1.0 },
                a0: a0 as i32,
                cnt: (a1 - a0) as i32,
            });
            a0 = a1;
        }
        let tk = std::time::Instant::now();
        if !crate::gpu::loop_rows_groups(fmt, &batch, d, c.inter, c.gate_cap, c.up_cap) {
            // The grouped launch can be refused when the card has no room for
            // its assignment scratch: give expert slots back and try once.
            if self.release(256 << 20) == 0
                || !crate::gpu::loop_rows_groups(fmt, &batch, d, c.inter, c.gate_cap, c.up_cap)
            {
                return Ok(None);
            }
        }
        if fine_on() {
            FINE[16].fetch_add(tk.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some((_, od)) = dev {
            return Ok(crate::gpu::pf_moe_end(n, k, d, od).then(Vec::new));
        }
        let mut out = vec![0.0f32; n * d];
        if !crate::gpu::loop_rows_end(n, k, d, &mut out) {
            return Ok(None);
        }
        Ok(Some(out))
    }

    /// One MoE application on the card; `Ok(None)` sends it to the host path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(&mut self, st: &SafeTensors, c: &ExpertGeom, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x: &[f32], pf: Option<&Prefetch>) -> io::Result<Option<Vec<f32>>> {
        self.clock += 1;
        if !self.grown {
            self.grow_free();
        }
        let tl = std::time::Instant::now();
        self.load_many(st, layer, ex, picked, pf)?;
        prof_add(3, tl);
        let (o_s13, o_p2, o_s2, _) = slot_layout(ex);
        let mut tab = Vec::with_capacity(picked.len());
        for (&e, &w) in picked.iter().zip(weights) {
            let Some(a) = self.fetch(st, layer, ex, e)? else { return Ok(None) };
            let nv = ex.has_outer();
            tab.push(crate::gpu::LoopExpertDev {
                p13: a + p13_offset(ex),
                s13: a + o_s13 as u64,
                p2: a + o_p2 as u64,
                s2: a + o_s2 as u64,
                o13: if nv { ex.outer13[e] } else { 1.0 },
                o2: if nv { ex.outer2[e] } else { 1.0 },
                w,
            });
        }
        let mut out = vec![0.0f32; c.hidden];
        let fmt = gpu_fmt(ex);
        if !crate::gpu::loop_moe(fmt, &tab, c.hidden, c.inter, c.gate_cap, c.up_cap, x, &mut out) {
            return Ok(None);
        }
        Ok(Some(out))
    }
}

impl GpuExperts {
    /// `WEAVER_LOOP_TRACE=path`: one line per decode application, `layer pool
    /// e e e ...` with `!` after an expert that is not on the card and `p` after
    /// one that is there only because the copy-ahead put it (header `H` lines
    /// give each pool's slot count at the first record).
    fn trace_access(&self, layer: usize, ex: &Experts, picked: &[usize]) {
        use std::io::Write;
        static T: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
        let Some(t) = T.get_or_init(|| std::env::var("WEAVER_LOOP_TRACE").ok().and_then(|p| std::fs::File::create(p).ok()).map(|f| std::sync::Mutex::new(std::io::BufWriter::new(f)))) else { return };
        let mut w = t.lock().expect("trace");
        static HDR: std::sync::Once = std::sync::Once::new();
        HDR.call_once(|| {
            for (k, p) in self.pools.iter().enumerate() {
                let _ = writeln!(w, "H {k} {} {}", p.slots.len(), p.count);
            }
        });
        let _ = write!(w, "{layer} {}", fmt_index(ex));
        for &e in picked {
            let mark = match self.map.get(&(layer, e)) {
                None => "!",
                Some(_) if self.pfmark.contains(&(layer, e)) => "p",
                _ => "",
            };
            let _ = write!(w, " {e}{mark}");
        }
        let _ = writeln!(w);
        let _ = w.flush();
    }

    /// [`run`](Self::run) with the input and the output on the card (the
    /// device-resident decode step): loads the picked experts, queues the MoE on
    /// the compute stream and returns without waiting. `Ok(false)` sends the
    /// application to the host path.
    #[cfg(cuda)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_dev(&mut self, st: &SafeTensors, c: &ExpertGeom, layer: usize, ex: &Experts, picked: &[usize], weights: &[f32], x_dev: u64, out_dev: u64, pf: Option<&Prefetch>) -> io::Result<bool> {
        self.clock += 1;
        if !self.grown {
            self.grow_free();
        }
        self.trace_access(layer, ex, picked);
        let tl = std::time::Instant::now();
        self.load_many(st, layer, ex, picked, pf)?;
        prof_add(3, tl);
        let (o_s13, o_p2, o_s2, _) = slot_layout(ex);
        let mut tab = Vec::with_capacity(picked.len());
        for (&e, &w) in picked.iter().zip(weights) {
            let Some(a) = self.fetch(st, layer, ex, e)? else { return Ok(false) };
            // Same table as the host-glue path (`run`): native blobs carry a
            // header before w13 and per-expert scales, like NVFP4.
            let nv = ex.has_outer();
            tab.push(crate::gpu::LoopExpertDev {
                p13: a + p13_offset(ex),
                s13: a + o_s13 as u64,
                p2: a + o_p2 as u64,
                s2: a + o_s2 as u64,
                o13: if nv { ex.outer13[e] } else { 1.0 },
                o2: if nv { ex.outer2[e] } else { 1.0 },
                w,
            });
        }
        Ok(crate::gpu::dev::ink_moe(gpu_fmt(ex), &tab, c.hidden, c.inter, c.gate_cap, c.up_cap, x_dev, out_dev))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// Every projection shape this family uses, many rows at once, on the card
    /// (tensor-core GEMM) against the host. Needs a GPU (under the lock).
    #[test]
    fn device_projections_match_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_projections_match_host: no GPU");
            return;
        }
        let mut seed = 11u64;
        let n = 100;
        for &(rows, cols) in &[(3072usize, 2304usize), (1024, 2304), (384, 2304), (24, 2304), (32, 2304), (128, 2304), (2304, 3072), (64, 4608), (2304, 64), (70000, 256), (201024, 64)] {
            let w: Vec<u16> = (0..rows * cols).map(|_| crate::math::f32_to_bf16(rnd(&mut seed) * 0.05)).collect();
            let lin = Lin { w, rows, cols };
            let xs: Vec<f32> = (0..n * cols).map(|_| rnd(&mut seed)).collect();
            let mut want = vec![0.0f32; n * rows];
            bf16_matmul_host(&lin.w, rows, cols, &xs, n, &mut want);
            assert!(crate::gpu::upload_bf16_raw(&lin.w));
            let got = lin.mm(&xs, n);
            crate::gpu::forget(lin.w.as_ptr() as usize, lin.w.len());
            let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("mm {rows}x{cols}: worst |delta| {worst:.3e} of {scale:.3e}");
            assert!(worst <= 2e-3 * scale, "mm {rows}x{cols} on the card differs by {worst} (scale {scale})");
        }
    }

    /// The grouped expert kernels (scalar and tensor-core) against the host's
    /// packed GEMV, both encodings, on random experts and an uneven routing.
    /// Needs a GPU (under the lock).
    #[test]
    fn device_grouped_experts_match_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_grouped_experts_match_host: no GPU");
            return;
        }
        let (d, inter, ne, n, k) = (256usize, 128usize, 3usize, 37usize, 2usize);
        let mut seed = 5u64;
        let mut byte = |lo: u8, hi: u8| -> u8 { lo + ((rnd(&mut seed) * 0.5 + 0.5) * (hi - lo) as f32) as u8 };
        for fmt in [ExpertFmt::Nvfp4, ExpertFmt::Mxfp8, ExpertFmt::Int3] {
            let ex = Experts { fmt, layer: 0, w13: String::new(), w2: String::new(), outer13: vec![0.7; ne], outer2: vec![1.3; ne], rows13: 2 * inter, cols13: d, rows2: d, cols2: inter, nat: None };
            let (o_s13, o_p2, o_s2, total) = slot_layout(&ex);
            let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
            let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
            let mut blobs = Vec::new();
            for _ in 0..ne {
                let mut b = vec![0u8; total];
                let val = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0, 255),
                        ExpertFmt::Mxfp8 => byte(0, 0x5f) | (byte(0, 1) << 7),
                        ExpertFmt::Int3 => byte(0, 255),
                        ExpertFmt::Native => 0,
                    }
                };
                let sc = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0x28, 0x40),
                        ExpertFmt::Mxfp8 => byte(118, 128),
                        ExpertFmt::Int3 => byte(0, 1),
                        ExpertFmt::Native => 0,
                    }
                };
                for x in &mut b[..p13] { *x = val(&mut byte); }
                for x in &mut b[o_s13..o_s13 + s13] { *x = sc(&mut byte); }
                for x in &mut b[o_p2..o_p2 + p2] { *x = val(&mut byte); }
                for x in &mut b[o_s2..o_s2 + s2] { *x = sc(&mut byte); }
                if fmt == ExpertFmt::Int3 {
                    // f16 scales in 0.02..0.08, the range `loopedtrans_pack` produces.
                    let mut fs = 0x9e37u64 ^ (blobs.len() as u64);
                    for r in [o_s13..o_s13 + s13, o_s2..o_s2 + s2] {
                        for ch in b[r].chunks_mut(2) {
                            let v = 0.05 + 0.03 * rnd(&mut fs);
                            ch.copy_from_slice(&crate::math::f32_to_f16(v).to_le_bytes());
                        }
                    }
                }
                blobs.push(b);
            }
            let mut seed2 = 99u64 + fmt_kind(fmt) as u64;
            let xs: Vec<f32> = (0..n * d).map(|_| rnd(&mut seed2)).collect();
            // Routing: row t picks experts (t % ne, (t + 1 + t / 5) % ne) — uneven groups.
            let mut picked = Vec::new();
            let mut weights = Vec::new();
            for t in 0..n {
                let (a, b) = (t % ne, (t + 1 + t / 5) % ne);
                let b = if b == a { (a + 1) % ne } else { b };
                picked.extend([a, b]);
                weights.extend([0.6 + 0.1 * (t % 3) as f32, 0.4]);
            }
            // Host.
            let mut want = vec![0.0f32; n * d];
            for t in 0..n {
                for j in 0..k {
                    let (e, w) = (picked[t * k + j], weights[t * k + j]);
                    let bl = &blobs[e];
                    let mut gu = vec![0.0f32; 2 * inter];
                    let o13 = if fmt == ExpertFmt::Nvfp4 { ex.outer13[e] } else { 1.0 };
                    packed_gemv(fmt, &bl[..p13], &bl[o_s13..o_s13 + s13], 2 * inter, d, o13, &xs[t * d..(t + 1) * d], &mut gu);
                    let act: Vec<f32> = (0..inter).map(|q| { let (g, u) = (gu[2 * q], gu[2 * q + 1]); 4.0 * (g / 4.0).tanh() * crate::math::sigmoid(g) * (25.0 * (u / 25.0).tanh()) * w }).collect();
                    let mut y = vec![0.0f32; d];
                    let o2 = if fmt == ExpertFmt::Nvfp4 { ex.outer2[e] } else { 1.0 };
                    packed_gemv(fmt, &bl[o_p2..o_p2 + p2], &bl[o_s2..o_s2 + s2], d, inter, o2, &act, &mut y);
                    for (o, v) in want[t * d..(t + 1) * d].iter_mut().zip(&y) { *o += v; }
                }
            }
            // Card: the same staging run_rows does.
            let slots: Vec<u64> = blobs.iter().map(|b| { let a = crate::gpu::alloc(total).unwrap(); assert!(crate::gpu::copy_in(a, b)); a }).collect();
            let total_a = n * k;
            let mut order: Vec<usize> = (0..total_a).collect();
            order.sort_by_key(|&a| (picked[a], a));
            let (mut xi, mut wt, mut asg) = (vec![0i32; total_a], vec![0f32; total_a], vec![0i32; total_a]);
            for (pos, &a) in order.iter().enumerate() { xi[pos] = (a / k) as i32; wt[pos] = weights[a]; asg[a] = pos as i32; }
            let mut groups = Vec::new();
            let mut a0 = 0;
            while a0 < total_a {
                let e = picked[order[a0]];
                let mut a1 = a0;
                while a1 < total_a && picked[order[a1]] == e { a1 += 1; }
                let s = slots[e];
                let nv = fmt == ExpertFmt::Nvfp4;
                groups.push(crate::gpu::LoopGroupDev { p13: s, s13: s + o_s13 as u64, p2: s + o_p2 as u64, s2: s + o_s2 as u64, o13: if nv { ex.outer13[e] } else { 1.0 }, o2: if nv { ex.outer2[e] } else { 1.0 }, a0: a0 as i32, cnt: (a1 - a0) as i32 });
                a0 = a1;
            }
            for tc in [false, true] {
                crate::gpu::loop_set_tc(tc);
                assert!(crate::gpu::loop_rows_begin(&xs, n, d, inter, k, &xi, &wt, &asg));
                assert!(crate::gpu::loop_rows_groups(fmt_kind(fmt) as i32, &groups, d, inter, 4.0, 25.0));
                let mut got = vec![0.0f32; n * d];
                assert!(crate::gpu::loop_rows_end(n, k, d, &mut got));
                let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
                eprintln!("grouped experts {fmt:?} tc={tc}: worst |delta| {worst:.3e} of {scale:.3e}");
                let tol = if tc { 4e-3 } else { 1e-5 };
                assert!(worst <= tol * scale, "{fmt:?} tc={tc}: {worst} vs scale {scale}");
            }
            crate::gpu::loop_set_tc(true);
            for a in slots { crate::gpu::free_ptr(a); }
        }
    }

    /// The decode expert kernel (one token: gate/up, capped SwiGLU, down, sum,
    /// in one call) against the host's packed GEMV, both encodings. Needs a GPU.
    #[test]
    fn device_decode_experts_match_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_decode_experts_match_host: no GPU");
            return;
        }
        let (d, inter, ne) = (256usize, 128usize, 3usize);
        let mut seed = 17u64;
        let mut byte = |lo: u8, hi: u8| -> u8 { lo + ((rnd(&mut seed) * 0.5 + 0.5) * (hi - lo) as f32) as u8 };
        for fmt in [ExpertFmt::Nvfp4, ExpertFmt::Mxfp8, ExpertFmt::Int3] {
            let ex = Experts { fmt, layer: 0, w13: String::new(), w2: String::new(), outer13: vec![0.7; ne], outer2: vec![1.3; ne], rows13: 2 * inter, cols13: d, rows2: d, cols2: inter, nat: None };
            let (o_s13, o_p2, o_s2, total) = slot_layout(&ex);
            let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
            let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
            let mut blobs = Vec::new();
            for _ in 0..ne {
                let mut b = vec![0u8; total];
                let val = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0, 255),
                        ExpertFmt::Mxfp8 => byte(0, 0x5f) | (byte(0, 1) << 7),
                        ExpertFmt::Int3 => byte(0, 255),
                        ExpertFmt::Native => 0,
                    }
                };
                let sc = |byte: &mut dyn FnMut(u8, u8) -> u8| -> u8 {
                    match fmt {
                        ExpertFmt::Nvfp4 => byte(0x28, 0x40),
                        ExpertFmt::Mxfp8 => byte(118, 128),
                        ExpertFmt::Int3 => byte(0, 1),
                        ExpertFmt::Native => 0,
                    }
                };
                for x in &mut b[..p13] { *x = val(&mut byte); }
                for x in &mut b[o_s13..o_s13 + s13] { *x = sc(&mut byte); }
                for x in &mut b[o_p2..o_p2 + p2] { *x = val(&mut byte); }
                for x in &mut b[o_s2..o_s2 + s2] { *x = sc(&mut byte); }
                if fmt == ExpertFmt::Int3 {
                    // f16 scales in 0.02..0.08, the range `loopedtrans_pack` produces.
                    let mut fs = 0x9e37u64 ^ (blobs.len() as u64);
                    for r in [o_s13..o_s13 + s13, o_s2..o_s2 + s2] {
                        for ch in b[r].chunks_mut(2) {
                            let v = 0.05 + 0.03 * rnd(&mut fs);
                            ch.copy_from_slice(&crate::math::f32_to_f16(v).to_le_bytes());
                        }
                    }
                }
                blobs.push(b);
            }
            let mut seed2 = 71u64 + fmt_kind(fmt) as u64;
            let xs: Vec<f32> = (0..d).map(|_| rnd(&mut seed2)).collect();
            let wts: Vec<f32> = (0..ne).map(|e| 0.5 + 0.2 * e as f32).collect();
            let mut want = vec![0.0f32; d];
            for (e, bl) in blobs.iter().enumerate() {
                let (o13, o2) = if fmt == ExpertFmt::Nvfp4 { (ex.outer13[e], ex.outer2[e]) } else { (1.0, 1.0) };
                let mut gu = vec![0.0f32; 2 * inter];
                packed_gemv(fmt, &bl[..p13], &bl[o_s13..o_s13 + s13], 2 * inter, d, o13, &xs, &mut gu);
                let act: Vec<f32> = (0..inter)
                    .map(|q| {
                        let (g, u) = (gu[2 * q], gu[2 * q + 1]);
                        4.0 * (g / 4.0).tanh() * crate::math::sigmoid(g) * (25.0 * (u / 25.0).tanh()) * wts[e]
                    })
                    .collect();
                let mut y = vec![0.0f32; d];
                packed_gemv(fmt, &bl[o_p2..o_p2 + p2], &bl[o_s2..o_s2 + s2], d, inter, o2, &act, &mut y);
                for (o, v) in want.iter_mut().zip(&y) { *o += v; }
            }
            let slots: Vec<u64> = blobs.iter().map(|b| { let a = crate::gpu::alloc(total).unwrap(); assert!(crate::gpu::copy_in(a, b)); a }).collect();
            let tab: Vec<crate::gpu::LoopExpertDev> = (0..ne)
                .map(|e| {
                    let s = slots[e];
                    let (o13, o2) = if fmt == ExpertFmt::Nvfp4 { (ex.outer13[e], ex.outer2[e]) } else { (1.0, 1.0) };
                    crate::gpu::LoopExpertDev { p13: s, s13: s + o_s13 as u64, p2: s + o_p2 as u64, s2: s + o_s2 as u64, o13, o2, w: wts[e] }
                })
                .collect();
            let mut got = vec![0.0f32; d];
            assert!(
                crate::gpu::loop_moe(fmt_kind(fmt) as i32, &tab, d, inter, 4.0, 25.0, &xs, &mut got),
                "loop_moe refused {fmt:?}: {}",
                crate::gpu::last_error()
            );
            let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("decode experts {fmt:?}: worst |delta| {worst:.3e} of {scale:.3e}");
            assert!(worst <= 1e-5 * scale, "{fmt:?}: {worst} vs scale {scale}");
            for a in slots { crate::gpu::free_ptr(a); }
        }
    }

    /// The key-split decode path against the host, at a span long enough to
    /// split (5000 keys = 3 blocks per KV head).
    #[test]
    fn device_attention_split_matches_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_attention_split_matches_host: no GPU");
            return;
        }
        let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        let kv = kvh * hd;
        let mut seed = 11u64;
        let total = 5000usize;
        for &window in &[None, Some(1024usize)] {
            let cap = total;
            let mut app = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let mut dev = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![0.0; 3 * kv], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            assert!(dev.device(kv));
            let k: Vec<f32> = (0..total * kv).map(|_| rnd(&mut seed) * 3.0).collect();
            let v: Vec<f32> = (0..total * kv).map(|_| rnd(&mut seed)).collect();
            for t in 0..total {
                app.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
            }
            assert!(dev.push_device(&k, &v, kv, total));
            let q: Vec<f32> = (0..h * hd).map(|_| rnd(&mut seed)).collect();
            let r: Vec<f32> = (0..h * dr).map(|_| rnd(&mut seed)).collect();
            let sink: Vec<f32> = (0..h).map(|_| rnd(&mut seed) * 4.0).collect();
            let table: Vec<f32> = (0..dr * ext).map(|_| rnd(&mut seed)).collect();
            let mut dev_table = Vec::with_capacity(dr * ext);
            for d in 0..ext {
                for kk in 0..dr {
                    dev_table.push(table[kk * ext + d]);
                }
            }
            let tdev = crate::gpu::alloc(table.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(tdev, &dev_table.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
            let want = attend_host(window, &table, ext, dr, &app, &q, &r, &sink, total - 1, 1, (h, kvh, hd));
            let geom = [h, kvh, hd, dr, ext, window.unwrap_or(0), cap, total - 1, 0, 0];
            let mut got = vec![0.0f32; h * hd];
            // Both the unsplit kernel and the split one, against the host and
            // against each other: a split bug moves the second number.
            std::env::set_var("WEAVER_LOOP_ATTN_KSPLIT", "1");
            let mut one = vec![0.0f32; h * hd];
            assert!(crate::gpu::loop_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, 1, geom, (hd as f32).powf(-0.5), &mut one));
            std::env::remove_var("WEAVER_LOOP_ATTN_KSPLIT");
            assert!(crate::gpu::loop_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, 1, geom, (hd as f32).powf(-0.5), &mut got));
            let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let (wh, wu) = (worst(&got, &want), worst(&one, &want));
            eprintln!(
                "split attention window={window:?} span {total}: split vs host {wh:.3e}, unsplit vs host {wu:.3e}, split vs unsplit {:.3e}",
                worst(&got, &one)
            );
            assert!(worst(&got, &one) < 1e-5, "key-split attention ({window:?}) differs from the unsplit kernel by {}", worst(&got, &one));
            assert!(wh < 1e-3, "key-split attention ({window:?}) differs from host by {wh}");
            crate::gpu::free_ptr(tdev);
        }
    }

    /// The card's attention against the host's on identical f16-exact K/V:
    /// windowed and full, with the ring wrapped. Needs a GPU (under the lock).
    #[test]
    fn device_attention_matches_host() {
        if !crate::gpu::init() {
            eprintln!("SKIP device_attention_matches_host: no GPU");
            return;
        }
        let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 24usize);
        let kv = kvh * hd;
        let mut seed = 7u64;
        // Both kernels; uneven row counts so a block's last query tile is partial.
        for &(tiled, window, cap, total, n) in &[(false, Some(16usize), 24usize, 40usize, 5usize), (false, None, 64, 50, 7), (true, Some(16), 24 + 19, 60, 19), (true, None, 200, 150, 37), (true, Some(40), 40 + 33, 120, 33)] {
            crate::gpu::loop_set_attn_tiled(tiled);
            let mut app = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let mut dev = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![0.0; 3 * kv], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            assert!(dev.device(kv));
            let table: Vec<f32> = (0..dr * ext).map(|_| rnd(&mut seed)).collect();
            let mut dev_table = Vec::with_capacity(dr * ext);
            for d in 0..ext {
                for k in 0..dr {
                    dev_table.push(table[k * ext + d]);
                }
            }
            let tdev = crate::gpu::alloc(table.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(tdev, &dev_table.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
            let mut worst = 0.0f32;
            let mut p0 = 0;
            while p0 < total {
                let n = n.min(total - p0);
                let k: Vec<f32> = (0..n * kv).map(|_| rnd(&mut seed) * 3.0).collect();
                let v: Vec<f32> = (0..n * kv).map(|_| rnd(&mut seed)).collect();
                let q: Vec<f32> = (0..n * h * hd).map(|_| rnd(&mut seed)).collect();
                let r: Vec<f32> = (0..n * h * dr).map(|_| rnd(&mut seed)).collect();
                let sink: Vec<f32> = (0..n * h).map(|_| rnd(&mut seed) * 4.0).collect();
                for t in 0..n {
                    app.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
                }
                let want = attend_host(window, &table, ext, dr, &app, &q, &r, &sink, p0, n, (h, kvh, hd));
                assert!(dev.push_device(&k, &v, kv, n));
                let held = dev.pushed.min(dev.cap);
                let geom = [h, kvh, hd, dr, ext, window.unwrap_or(0), cap, p0, dev.pushed - held, 0];
                let mut got = vec![0.0f32; n * h * hd];
                assert!(crate::gpu::loop_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, n, geom, (hd as f32).powf(-0.5), &mut got));
                for (g, w) in got.iter().zip(&want) {
                    worst = worst.max((g - w).abs());
                }
                p0 += n;
            }
            crate::gpu::free_ptr(tdev);
            crate::gpu::loop_set_attn_tiled(true);
            eprintln!("device attention tiled={tiled} {:?}: worst |delta| {worst:.3e}", window);
            assert!(worst < 1e-4, "device attention ({window:?}) differs from host by {worst}");
        }
    }

    /// The packer: every value within half a step of the block's scale, and a
    /// 128-value row is 576 bytes (against 2560 as f16).
    #[test]
    fn kv_q4_round_trip() {
        let mut seed = 5u64;
        let kv = 1024;
        let x: Vec<f32> = (0..kv).map(|_| rnd(&mut seed) * 4.0).collect();
        let mut p = vec![0u8; kv_q4_row_bytes(kv)];
        kv_q4_pack(&x, &mut p);
        let mut y = vec![0.0f32; kv];
        kv_q4_unpack(&p, &mut y);
        assert_eq!(p.len(), 576);
        for b in 0..kv / 32 {
            let amax = x[b * 32..(b + 1) * 32].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            for i in b * 32..(b + 1) * 32 {
                assert!((y[i] - x[i]).abs() <= amax / 14.0 + 1e-5, "value {i}: {} vs {}", y[i], x[i]);
            }
        }
    }

    fn kvpack(mode: u8, x: &[f32], dst: &mut [u8]) {
        if mode == 2 { kv_q8_pack(x, dst) } else { kv_q4_pack(x, dst) }
    }

    fn kvunpack(mode: u8, src: &[u8], dst: &mut [f32]) {
        if mode == 2 { kv_q8_unpack(src, dst) } else { kv_q4_unpack(src, dst) }
    }

    /// The 8-bit packer: every value within about half a step (`max|v| / 254`, plus the f16 scale) and a 1024-value row is 1088 bytes.
    #[test]
    fn kv_q8_round_trip() {
        let mut seed = 6u64;
        let kv = 1024;
        let x: Vec<f32> = (0..kv).map(|_| rnd(&mut seed) * 4.0).collect();
        let mut p = vec![0u8; kv_row_bytes(2, kv)];
        kv_q8_pack(&x, &mut p);
        let mut y = vec![0.0f32; kv];
        kv_q8_unpack(&p, &mut y);
        assert_eq!(p.len(), 1088);
        for b in 0..kv / 32 {
            let amax = x[b * 32..(b + 1) * 32].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            for i in b * 32..(b + 1) * 32 {
                assert!((y[i] - x[i]).abs() <= amax / 200.0 + 1e-5, "value {i}: {} vs {}", y[i], x[i]);
            }
        }
    }

    /// The packed ring against the same packed values on the host, then against
    /// the unquantized ones: the first checks nibble addressing and scales, the
    /// second measures what 4 bits cost attention.
    #[test]
    fn device_attention_q4_matches_host() {
        attention_matches_host(1);
    }

    #[test]
    fn device_attention_q8_matches_host() {
        attention_matches_host(2);
    }

    fn attention_matches_host(mode: u8) {
        let name = if mode == 2 { "q8" } else { "q4" };
        if !crate::gpu::init() {
            eprintln!("SKIP device_attention_{name}_matches_host: no GPU");
            return;
        }
        let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        let kv = kvh * hd;
        let row = kv_row_bytes(mode, kv);
        let mut seed = 13u64;
        // Chunked pushes with the ring wrapped, both row counts, and the
        // one-warp kernel the prefill path takes on a full layer.
        for &(window, cap, total, n, tiled) in &[
            (None, 64usize, 50usize, 7usize, true),
            (None, 200, 150, 37, true),
            (Some(1024usize), 2048, 300, 96, true),
            (None, 3000, 3000, 1, true),
            (None, 3000, 3000, 1, false),
            (Some(1024usize), 2048, 300, 96, false),
            (None, 200, 150, 37, false),
        ] {
            crate::gpu::loop_set_attn_tiled(tiled);
            let k: Vec<f32> = (0..total * kv).map(|_| rnd(&mut seed) * 3.0).collect();
            let v: Vec<f32> = (0..total * kv).map(|_| rnd(&mut seed)).collect();
            let mut dev = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: mode, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![0.0; 3 * kv], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            assert!(dev.device(kv));
            let mut app = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let mut exact = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let (mut pk, mut pv) = (vec![0u8; total * row], vec![0u8; total * row]);
            let (mut kd, mut vd) = (vec![0.0f32; total * kv], vec![0.0f32; total * kv]);
            for t in 0..total {
                kvpack(mode, &k[t * kv..(t + 1) * kv], &mut pk[t * row..(t + 1) * row]);
                kvpack(mode, &v[t * kv..(t + 1) * kv], &mut pv[t * row..(t + 1) * row]);
                kvunpack(mode, &pk[t * row..(t + 1) * row], &mut kd[t * kv..(t + 1) * kv]);
                kvunpack(mode, &pv[t * row..(t + 1) * row], &mut vd[t * kv..(t + 1) * kv]);
            }
            let table: Vec<f32> = (0..dr * ext).map(|_| rnd(&mut seed)).collect();
            let mut dev_table = Vec::with_capacity(dr * ext);
            for d in 0..ext {
                for kk in 0..dr {
                    dev_table.push(table[kk * ext + d]);
                }
            }
            let tdev = crate::gpu::alloc(table.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(tdev, &dev_table.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
            let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let (mut wq, mut wx, mut sig) = (0.0f32, 0.0f32, 0.0f32);
            let mut p0 = 0usize;
            while p0 < total {
                let m = n.min(total - p0);
                for t in p0..p0 + m {
                    app.push(&kd[t * kv..(t + 1) * kv], &vd[t * kv..(t + 1) * kv], kv);
                    exact.push(&k[t * kv..(t + 1) * kv], &v[t * kv..(t + 1) * kv], kv);
                }
                assert!(dev.push_device(&k[p0 * kv..(p0 + m) * kv], &v[p0 * kv..(p0 + m) * kv], kv, m));
                let q: Vec<f32> = (0..m * h * hd).map(|_| rnd(&mut seed)).collect();
                let r: Vec<f32> = (0..m * h * dr).map(|_| rnd(&mut seed)).collect();
                let sink: Vec<f32> = (0..m * h).map(|_| rnd(&mut seed) * 4.0).collect();
                let want = attend_host(window, &table, ext, dr, &app, &q, &r, &sink, p0, m, (h, kvh, hd));
                let exact_o = attend_host(window, &table, ext, dr, &exact, &q, &r, &sink, p0, m, (h, kvh, hd));
                let held = dev.pushed.min(dev.cap);
                let geom = [h, kvh, hd, dr, ext, window.unwrap_or(0), cap, p0, dev.pushed - held, mode as usize];
                let mut got = vec![0.0f32; m * h * hd];
                assert!(crate::gpu::loop_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, m, geom, (hd as f32).powf(-0.5), &mut got));
                wq = wq.max(worst(&got, &want));
                wx = wx.max(worst(&got, &exact_o));
                sig = sig.max(exact_o.iter().fold(0.0f32, |a, &x| a.max(x.abs())));
                p0 += m;
            }
            eprintln!(
                "{name} attention window={window:?} cap {cap} total {total} n {n} tiled {tiled}: vs packed host {wq:.3e}, vs f32 host {wx:.3e} (signal {sig:.2})",
            );
            assert!(wq < 1e-3, "{name} attention ({window:?} cap {cap} n {n} tiled {tiled}) differs from the packed host by {wq}");
            // Uniform random K over +-3 makes the logits harsher than the
            // model's L2-clipped ones, so this is a ceiling, not the quality
            // number: PPL on real text decides that.
            assert!(wx / sig.max(1e-6) < 0.25, "{name} attention ({window:?} cap {cap} n {n} tiled {tiled}) is {:.1}% off the f32 host", 100.0 * wx / sig.max(1e-6));
            crate::gpu::free_ptr(tdev);
        }
        crate::gpu::loop_set_attn_tiled(true);
    }

    /// The decode kernel over a long 4-bit ring: 100k rows pushed in chunks (the last case
    /// wraps the ring, so `p % cap` and the visible start are exercised), the newest
    /// row attended on a full layer and on a window layer, against the same packed
    /// values on the host.
    #[test]
    fn device_attention_q4_long_span() {
        attention_long_span(1);
    }

    #[test]
    fn device_attention_q8_long_span() {
        attention_long_span(2);
    }

    fn attention_long_span(mode: u8) {
        let name = if mode == 2 { "q8" } else { "q4" };
        if !crate::gpu::init() {
            eprintln!("SKIP device_attention_{name}_long_span: no GPU");
            return;
        }
        let (h, kvh, hd, dr, ext) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        let kv = kvh * hd;
        let mut seed = 29u64;
        for &(window, cap, total) in &[(None, 100_000usize, 100_000usize), (Some(1024usize), 2048, 100_000), (None, 70_000, 100_000)] {
            let mut dev = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: mode, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![0.0; 3 * kv], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            if !dev.device(kv) {
                eprintln!("SKIP device_attention_{name}_long_span: no room for the ring");
                return;
            }
            let mut app = AppState {
                ring: KvRing { cap, pushed: 0, dev_k: 0, dev_v: 0, dev_tried: false, f16: true, kvq: 0, k: Vec::new(), v: Vec::new(), width: kv },
                k_hist: vec![], v_hist: vec![], attn_hist: vec![], mlp_hist: vec![],
            };
            let row = kv_row_bytes(mode, kv);
            let chunk = 500usize;
            let (mut pk, mut pv) = (vec![0u8; row], vec![0u8; row]);
            let (mut kd, mut vd) = (vec![0.0f32; kv], vec![0.0f32; kv]);
            let mut done = 0usize;
            while done < total {
                let m = chunk.min(total - done);
                let k: Vec<f32> = (0..m * kv).map(|_| rnd(&mut seed) * 2.0).collect();
                let v: Vec<f32> = (0..m * kv).map(|_| rnd(&mut seed)).collect();
                for t in 0..m {
                    kvpack(mode, &k[t * kv..(t + 1) * kv], &mut pk);
                    kvpack(mode, &v[t * kv..(t + 1) * kv], &mut pv);
                    kvunpack(mode, &pk, &mut kd);
                    kvunpack(mode, &pv, &mut vd);
                    app.push(&kd, &vd, kv);
                }
                assert!(dev.push_device(&k, &v, kv, m));
                done += m;
            }
            let table: Vec<f32> = (0..dr * ext).map(|_| rnd(&mut seed)).collect();
            let mut dev_table = Vec::with_capacity(dr * ext);
            for d in 0..ext {
                for kk in 0..dr {
                    dev_table.push(table[kk * ext + d]);
                }
            }
            let tdev = crate::gpu::alloc(table.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(tdev, &dev_table.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
            let held = dev.pushed.min(dev.cap);
            let mut worst = 0.0f32;
            let mut sig = 0.0f32;
            for _ in 0..3 {
                let q: Vec<f32> = (0..h * hd).map(|_| rnd(&mut seed)).collect();
                let r: Vec<f32> = (0..h * dr).map(|_| rnd(&mut seed)).collect();
                let sink: Vec<f32> = (0..h).map(|_| rnd(&mut seed) * 4.0).collect();
                let want = attend_host(window, &table, ext, dr, &app, &q, &r, &sink, total - 1, 1, (h, kvh, hd));
                let geom = [h, kvh, hd, dr, ext, window.unwrap_or(0), cap, total - 1, dev.pushed - held, mode as usize];
                let mut got = vec![0.0f32; h * hd];
                assert!(crate::gpu::loop_attn(&q, &r, &sink, dev.dev_k, dev.dev_v, tdev, 1, geom, (hd as f32).powf(-0.5), &mut got));
                worst = worst.max(got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max));
                sig = sig.max(want.iter().fold(0.0f32, |a, &x| a.max(x.abs())));
            }
            eprintln!("{name} long span window={window:?} cap {cap} total {total}: worst |delta| {worst:.3e} (signal {sig:.3})");
            assert!(worst < 1e-4 + 1e-3 * sig, "{name} decode attention ({window:?} cap {cap}) differs from the packed host by {worst}");
            crate::gpu::free_ptr(tdev);
        }
    }
}

/// Parallel expert readers per batch. The reads are independent blobs of one
/// container, and eight left the drive idle: sixteen keeps it near its rate.
pub(crate) fn readers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_LOOP_READERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n: &usize| *n > 0)
            .unwrap_or(8)
    })
}

/// One expert's four tensors, read from the checkpoint into a slot-shaped blob.
pub(crate) fn read_blob(st: &SafeTensors, ex: &Experts, e: usize) -> io::Result<Vec<u8>> {
    let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
    if let Some(q) = nat_store().filter(|_| ex.nat.is_some()) {
        let mut b = vec![0u8; total];
        q.read_at(ex.layer, e, &mut b)?;
        return Ok(b);
    }
    if let Some(q) = q3_store() {
        let mut b = vec![0u8; total];
        q.read_at(ex.layer, e, &mut b)?;
        return Ok(b);
    }
    let (p13, s13) = ex.sizes(ex.rows13, ex.cols13);
    let (p2, s2) = ex.sizes(ex.rows2, ex.cols2);
    let mut b = vec![0u8; total];
    st.read_raw_at(&ex.w13, (e * p13) as u64, &mut b[..p13])?;
    st.read_raw_at(&format!("{}_scale", ex.w13), (e * s13) as u64, &mut b[o_s13..o_s13 + s13])?;
    st.read_raw_at(&ex.w2, (e * p2) as u64, &mut b[o_p2..o_p2 + p2])?;
    st.read_raw_at(&format!("{}_scale", ex.w2), (e * s2) as u64, &mut b[o_s2..o_s2 + s2])?;
    Ok(b)
}

/// Decode read-ahead: reader threads fetch predicted experts from the
/// checkpoint into a small bounded set of blobs, which a later miss takes
/// instead of reading. Only the disk / page-cache read is hidden; the copy to
/// the card still happens at the miss.
pub struct Prefetch {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<(usize, usize)>>>,
    shared: Arc<PfShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct PfShared {
    /// Signalled when a read lands.
    landed: std::sync::Condvar,
    ready: std::sync::Mutex<(std::collections::HashMap<(usize, usize), Vec<u8>>, std::collections::VecDeque<(usize, usize)>)>,
    pending: std::sync::Mutex<std::collections::HashSet<(usize, usize)>>,
    issued: std::sync::atomic::AtomicU64,
    used: std::sync::atomic::AtomicU64,
    dropped: std::sync::atomic::AtomicU64,
}

/// Blobs held at most (about 5-8 MB each).
const PREFETCH_CAP: usize = 48;

/// Blobs held during device prefill, which reads a whole layer ahead (128).
static PREFETCH_CAP_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(PREFETCH_CAP);

pub(crate) fn prefetch_cap(n: usize) {
    PREFETCH_CAP_NOW.store(n.max(PREFETCH_CAP), std::sync::atomic::Ordering::Relaxed);
}

impl Prefetch {
    pub(crate) fn new(st: Arc<SafeTensors>, specs: Vec<Experts>) -> Prefetch {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let rx = Arc::new(std::sync::Mutex::new(rx));
        let shared = Arc::new(PfShared::default());
        let specs = Arc::new(specs);
        let nw = std::env::var("WEAVER_LOOP_PF_WORKERS").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(8);
        let workers = (0..nw)
            .map(|_| {
                let (rx, shared, st, specs) = (rx.clone(), shared.clone(), st.clone(), specs.clone());
                std::thread::spawn(move || loop {
                    let job = { rx.lock().expect("prefetch queue").recv() };
                    let Ok((layer, e)) = job else { return };
                    let blob = read_blob(&st, &specs[layer], e);
                    if let Ok(b) = blob {
                        let mut r = shared.ready.lock().expect("prefetch");
                        if r.0.len() >= PREFETCH_CAP_NOW.load(std::sync::atomic::Ordering::Relaxed) {
                            if let Some(old) = r.1.pop_front() {
                                if r.0.remove(&old).is_some() {
                                    shared.dropped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        r.0.insert((layer, e), b);
                        r.1.push_back((layer, e));
                    }
                    // Pending ends after the blob is in `ready`, so a waiter
                    // never sees neither.
                    shared.pending.lock().expect("prefetch").remove(&(layer, e));
                    shared.landed.notify_all();
                })
            })
            .collect();
        Prefetch { tx: std::sync::Mutex::new(Some(tx)), shared, workers }
    }

    pub(crate) fn request(&self, layer: usize, e: usize) {
        if self.shared.ready.lock().expect("prefetch").0.contains_key(&(layer, e)) {
            return;
        }
        if !self.shared.pending.lock().expect("prefetch").insert((layer, e)) {
            return;
        }
        if let Some(tx) = self.tx.lock().expect("prefetch").as_ref() {
            if tx.send((layer, e)).is_ok() {
                self.shared.issued.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    fn take(&self, layer: usize, e: usize) -> Option<Vec<u8>> {
        // A read still in flight is nearer done than a fresh one: wait for it
        // (bounded) rather than read the same bytes twice.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
        loop {
            let pending = self.shared.pending.lock().expect("prefetch");
            if !pending.contains(&(layer, e)) {
                break;
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                break;
            }
            let _ = self.shared.landed.wait_timeout(pending, left).expect("prefetch");
        }
        let mut r = self.shared.ready.lock().expect("prefetch");
        let b = r.0.remove(&(layer, e))?;
        r.1.retain(|k| *k != (layer, e));
        self.shared.used.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(b)
    }

    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        let g = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
        (g(&self.shared.issued), g(&self.shared.used), g(&self.shared.dropped))
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx.lock().expect("prefetch").take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Background fill of the RAM tier: a low-priority thread that reads the
/// experts the card does not hold from the container (`O_DIRECT`, so the page
/// cache does not keep a second copy) into pinned tier slots while
/// `MemAvailable` allows, hottest (most demand misses) first. Once the tier
/// covers everything off the card, a miss is always a pinned host-to-device
/// copy and the steady state reads no disk. It never evicts: it only takes free
/// slots and chunks the tier's own memory rule (3 GiB headroom) grants.
pub struct Filler {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Filler {
    pub(crate) fn start(g: Arc<std::sync::Mutex<GpuExperts>>, st: Arc<SafeTensors>, specs: Vec<Experts>, n_experts: usize) -> Filler {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::Builder::new()
            .name("ram-tier-fill".into())
            .spawn(move || Self::run(g, st, specs, n_experts, flag))
            .ok();
        Filler { stop, handle }
    }

    fn run(g: Arc<std::sync::Mutex<GpuExperts>>, st: Arc<SafeTensors>, specs: Vec<Experts>, ne: usize, stop: Arc<std::sync::atomic::AtomicBool>) {
        use std::sync::atomic::Ordering::Relaxed;
        let nap = |ms: u64| std::thread::sleep(std::time::Duration::from_millis(ms));
        let class: Vec<usize> = specs.iter().map(fmt_index).collect();
        let size: Vec<usize> = specs.iter().map(|s| slot_layout(s).3).collect();
        while !stop.load(Relaxed) {
            // The experts the tier lacks, hottest (most demand misses) first.
            let mut cands: Vec<(usize, usize)> = Vec::new();
            {
                let gg = g.lock().expect("expert cache");
                if !gg.ram.ready {
                    drop(gg);
                    nap(100);
                    continue;
                }
                for layer in 0..specs.len() {
                    let t = &gg.ram.t[class[layer]];
                    if !t.on() || t.blob != size[layer] {
                        continue;
                    }
                    for e in 0..ne {
                        if !gg.map.contains_key(&(layer, e)) && !t.holds((layer, e)) {
                            cands.push((layer, e));
                        }
                    }
                }
                cands.sort_by_key(|k| (gg.heat.get(k).copied().unwrap_or(0), std::cmp::Reverse(*k)));
            }
            // Pools that have nowhere to put more this pass (no memory to give).
            let mut full = vec![false; g.lock().expect("expert cache").ram.t.len()];
            let mut n = 0usize;
            while let Some((layer, e)) = cands.pop() {
                if stop.load(Relaxed) {
                    return;
                }
                n += 1;
                if n % 32 == 0 {
                    // Give memory back before taking more if the machine is short.
                    let mut gg = g.lock().expect("expert cache");
                    if gg.inflight.held.is_empty() && gg.inflight.saved.is_empty() {
                        gg.ram.watch();
                    }
                }
                let k = class[layer];
                if full[k] {
                    continue;
                }
                // A free slot, or a new chunk built off the lock.
                let plan = {
                    let gg = g.lock().expect("expert cache");
                    if gg.map.contains_key(&(layer, e)) || gg.ram.t[k].holds((layer, e)) {
                        continue;
                    }
                    if gg.ram.t[k].free.is_empty() { Some(gg.ram.t[k].next_chunk()) } else { None }
                };
                if let Some(n) = plan {
                    match if n > 0 { RamTier::make_chunk(n * size[layer]) } else { None } {
                        Some((buf, avail)) => g.lock().expect("expert cache").ram.t[k].adopt(buf, n, avail),
                        None => {
                            full[k] = true;
                            continue;
                        }
                    }
                }
                let Ok(bytes) = read_blob_direct(&st, &specs[layer], e) else { continue };
                let mut gg = g.lock().expect("expert cache");
                let t = &mut gg.ram.t[k];
                if t.holds((layer, e)) {
                    continue;
                }
                let Some(s) = t.free.pop() else { continue };
                let p = t.ptr(s);
                // SAFETY: slot `s` is free (no copy reads it) and `blob` bytes long.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len().min(t.blob)) };
                t.keep(s, (layer, e));
                t.saves -= 1;
                t.filled += 1;
            }
            // Lowest priority: nothing left to add or no room; look again later.
            nap(500);
        }
    }
}

impl Drop for Filler {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// [`read_blob`] through the container's `O_DIRECT` handle when it has one.
fn read_blob_direct(st: &SafeTensors, ex: &Experts, e: usize) -> io::Result<Vec<u8>> {
    if let Some(q) = nat_store().filter(|_| ex.nat.is_some()) {
        let mut b = vec![0u8; slot_layout(ex).3];
        q.read_direct(ex.layer, e, &mut b)?;
        return Ok(b);
    }
    read_blob(st, ex, e)
}
