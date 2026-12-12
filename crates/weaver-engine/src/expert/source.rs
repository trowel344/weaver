//! The [`ExpertSource`] trait and the three sources that implement it.
//!
//! A source answers one question — "give me expert `e` of layer `l`" — and the
//! engine is written against that question alone. Everything else (where the
//! bytes came from, whether they are in VRAM, whether the read is still in
//! flight) is the source's own business, which is what lets the same forward
//! pass run against RAM-resident weights and against a drive.
//!
//! Three sources ship here:
//!
//! * [`NoExperts`] — dense models have no experts at all.
//! * [`ResidentExperts`] — every expert in RAM. The oracle: whatever the pager
//!   serves must equal this.
//! * [`PagedExperts`] — experts on disk, `cap` of them in RAM at a time,
//!   LRU-evicted. The pager as the engine uses it: every distinct
//!   `(layer, expert)` touched by a forward pass costs at most one blob read,
//!   no matter how many tokens route to it — the grouped dispatch asks once and
//!   reuses the slice for every slot.
//!
//! The 4-bit sources are a different family; see `super::paged`.

use weaver_pager::align::AlignedBuf;
use weaver_pager::store::Container;

use super::layout::{blob_bytes, packed_bytes};
use super::q4::Q4Expert;
use super::stats::PagingStats;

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

    /// [`Self::begin_layer`] for a caller that can compute an expert on the CPU
    /// from a 4-bit blob in host memory (`WEAVER_CPU_EXPERTS`). The experts the
    /// source chose to serve from host RAM instead of a device slot are
    /// returned; the caller reads them with [`Self::host_blob`] and must not ask
    /// [`Self::expert`]/[`Self::next_ready`] for them. Default: plain
    /// `begin_layer`, nothing served on the host.
    fn begin_layer_host(&mut self, layer: usize, experts: &[u32]) -> Vec<u32> {
        self.begin_layer(layer, experts);
        Vec::new()
    }

    /// The host blob of an expert [`Self::begin_layer_host`] returned for the
    /// current layer, with its layout. Valid until the next `begin_layer*`.
    fn host_blob(&self, _layer: usize, _expert: u32) -> Option<(&[u8], weaver_pager::q4::Layout)> {
        None
    }

    /// Experts of `layer` that a second card holds and computes in place
    /// (`gpu::peer_moe`): each id with its `[gate q, gate s, up q, up s, down q,
    /// down s]` addresses there and its quantization group. They are not
    /// announced to the main card. Sources without a second card hold none.
    fn peer_take(&mut self, _layer: usize, _experts: &[u32]) -> Vec<(u32, [u64; 6], usize)> {
        Vec::new()
    }

    /// Hand back the next expert whose weights are ready, blocking only when none
    /// are.
    ///
    /// The expert accumulation is order-independent (`out += w_e * expert_e(x)`),
    /// so a source that pages can return them in *arrival* order and let compute
    /// overlap the remaining reads instead of waiting for expert 0, then 1, then 2
    /// in index order. Sources that hold everything return any order.
    /// Start reading `experts` of `layer` ahead of time, before its routing is
    /// known. A prefill chunk needs nearly every expert of every layer, so the
    /// next layer's reads can overlap this layer's compute instead of waiting
    /// for its router. Whatever the layer turns out not to want stays cached.
    /// Sources that do not page ignore it.
    fn prefetch_layer(&mut self, _layer: usize, _experts: &[u32]) {}

    /// Before a device prefill: give back the VRAM the expert cache took from
    /// the card after the last prefill (decode grows into prefill's scratch), so
    /// the prefill's own buffers have the room the cache was first sized to
    /// leave. Returns the bytes freed; sources that never grow return 0.
    fn shrink_for_prefill(&mut self) -> usize {
        0
    }

    /// Whether every expert this source hands out lives in VRAM (a paging
    /// source on the device tier). A prefill chunk keeps its residual stream on
    /// the card only then: its MoE gathers the rows there.
    fn device_tier(&self) -> bool {
        false
    }

    /// The experts the last rows of a prefill chunk routed to at `layer`, with
    /// how many of those rows chose each: the best guess there is at what the
    /// decode that follows the prompt will ask for. Each chunk replaces the last.
    fn note_recent(&mut self, _layer: usize, _experts: &[(u32, u32)]) {}

    /// A prefill is over. A paging source re-admits what [`note_recent`]
    /// recorded, so the first decoded tokens do not start from the cache a
    /// whole-model sweep left behind.
    fn prefill_end(&mut self) {}

    /// Every expert of `pending` that can be computed *now*, without waiting,
    /// removed from `pending`. A prefill batches them into one launch; a source
    /// that holds everything returns all of them.
    fn ready_now(&mut self, _layer: usize, pending: &mut Vec<u32>) -> Vec<u32> {
        std::mem::take(pending)
    }

    fn next_ready(&mut self, _layer: usize, pending: &mut Vec<u32>) -> Option<u32> {
        pending.pop()
    }

    fn stats(&self) -> PagingStats {
        PagingStats::default()
    }

    /// Whether `(layer, expert)` is resident in the fast tier right now, for
    /// instruments that ask "would this have been a miss". `None` when the
    /// source has no notion of residency (everything resident, or not paged).
    fn is_resident(&self, _layer: usize, _expert: usize) -> Option<bool> {
        None
    }

    /// How many distinct experts one `begin_layer` may announce at once (the
    /// slots demand reads can use), or `None` when there is no limit. A layer
    /// that wants more is consumed in chunks of at most this many.
    fn layer_capacity(&self) -> Option<usize> {
        None
    }

    /// Whether this source acts on [`Self::hint_layer`]. When false the model
    /// skips computing the hint at all. Default: no.
    fn wants_hints(&self) -> bool {
        false
    }

    /// A prediction of the experts `layer` will ask for, best first, made before
    /// that layer's input exists. A paging source may read ahead on it; the
    /// layer's own `begin_layer` still names what is actually needed.
    fn hint_layer(&mut self, _layer: usize, _experts: &[u32]) {}

    /// Compute a whole layer's experts against one input row, in as few launches
    /// as the source can manage. `ys[e * hidden .. (e + 1) * hidden]` receives
    /// expert `ids[e]`'s output.
    ///
    /// Decode has one row and `top_k` experts, and every expert costs a launch and
    /// a stream sync; batching the *experts* turns 2 x top_k of those into 2. The
    /// default is `false` (call `expert()` per id), so a source holding f32
    /// weights, and every CPU build, is unaffected.
    /// Run layer `layer`'s routed experts for `n` rows on the card: `ids` and
    /// `weights` are `n * top_k` (row-major), `x_dev` / `out_dev` are `[n][hidden]`
    /// device rows, and `out_dev` is overwritten with each row's weighted sum.
    /// `None`: this source does not (the caller computes them itself).
    fn runs_moe(&self) -> bool {
        false
    }

    /// One row's routed experts on the host, for a source that runs its own
    /// MoE ([`Self::runs_moe`]) when its card path declines: the weighted sum,
    /// or `None` (the caller's generic per-expert path).
    fn host_moe(&mut self, _layer: usize, _ids: &[u32], _weights: &[f32], _x: &[f32]) -> Option<Vec<f32>> {
        None
    }

    fn moe_dev(&mut self, _layer: usize, _ids: &[u32], _weights: &[f32], _x_dev: u64, _out_dev: u64, _n: usize) -> Option<bool> {
        None
    }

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
    /// Visible to the rest of the `expert` module: the container writer needs
    /// the geometry to lay the blobs out, and a public accessor would widen the
    /// API for one caller.
    pub(super) hidden: usize,
    pub(super) inter: usize,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert::container::write_container;
    use crate::expert::fixtures::fixture;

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

/// Experts read on demand from the checkpoint's own tensors (safetensors or a
/// GGUF seen through [`crate::gguf_map`]), dequantized to f32, with a small
/// LRU. The slow, exact source: for checking a model on the host before its
/// experts have a packed container, not for decoding at speed.
pub struct ShardExperts {
    sh: crate::weights::Shards,
    hidden: usize,
    inter: usize,
    cap: usize,
    cache: std::collections::HashMap<(usize, usize), Vec<f32>>,
    order: std::collections::VecDeque<(usize, usize)>,
}

impl ShardExperts {
    pub fn open(dir: &std::path::Path, hidden: usize, inter: usize, cap: usize) -> std::io::Result<Self> {
        Ok(Self {
            sh: crate::weights::Shards::open_dir(dir)?,
            hidden,
            inter,
            cap: cap.max(1),
            cache: Default::default(),
            order: Default::default(),
        })
    }
}

impl ExpertSource for ShardExperts {
    fn hidden(&self) -> usize {
        self.hidden
    }

    fn inter(&self) -> usize {
        self.inter
    }

    fn weights(&mut self, layer: usize, expert: usize) -> &[f32] {
        let key = (layer, expert);
        if !self.cache.contains_key(&key) {
            if self.cache.len() >= self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.cache.remove(&old);
                }
            }
            let p = format!("{}layers.{layer}.mlp.experts.{expert}", self.sh.prefix());
            let mut w = Vec::with_capacity(3 * self.hidden * self.inter);
            for part in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("{p}.{part}.weight");
                let v = self.sh.get(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(v.len(), self.hidden * self.inter, "{name}");
                w.extend_from_slice(&v);
            }
            self.cache.insert(key, w);
            self.order.push_back(key);
        }
        &self.cache[&key]
    }
}
