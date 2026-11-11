//! The per-layer cache, and the epoch that identifies what it holds.
//!
//! Every attention layer keeps its own flat f32 arrays, and the layer index is
//! the only thing that keeps them apart. That is fine for keys and values, but
//! the device KV mirror appends by *length* — and a promoted record can be a
//! different conversation of exactly the same length, so the mirror would
//! happily serve another conversation's keys.
//!
//! Hence the epoch: a counter bumped whenever a layer's cache is created or
//! reset, and part of the mirror's key. Length alone cannot invalidate the
//! mirror; length plus epoch can.

/// Length at which a decode row goes to the card instead of the host scan.
///
/// Below it the scan is a few hundred microseconds and a launch plus two copies
/// costs more than it saves; the host path is also the reference the device path
/// is checked against. A2's decode (64-token prompt, 128 steps) stays under this
/// and is therefore untouched by the device path.
pub const ATTN_GPU_MIN: usize = 512;

#[derive(Clone, Debug, Default)]
pub struct LayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// MLA rope key, shared across heads.
    pub pe: Vec<f32>,
    /// GDN conv history: the last `taps-1` pre-conv projections, `[conv_dim]` each.
    pub conv: Vec<f32>,
    /// GDN recurrent state, `[n_v_heads][k_dim][v_dim]` f32.
    pub state: Vec<f32>,
    /// Identifies the conversation this layer's cache holds. Bumped by
    /// [`KvCache::new`] and [`KvCache::reset`], so the device KV mirror — which
    /// appends by length — cannot serve another conversation's keys when a
    /// promoted record happens to have the same length. 0 means "never filled".
    pub epoch: u64,
    pub len: usize,
}

#[derive(Clone, Debug, Default)]
pub struct KvCache {
    pub layers: Vec<LayerCache>,
    pub max_seq: usize,
}

/// Hand out the next conversation epoch.
///
/// One counter for the whole process: an epoch only has to be different from
/// the epochs of the caches a live mirror might still be holding, so a global
/// counter is both sufficient and cheap.
pub(crate) fn next_epoch() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::Relaxed)
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize) -> Self {
        Self {
            layers: (0..n_layers)
                .map(|_| LayerCache {
                    epoch: next_epoch(),
                    ..Default::default()
                })
                .collect(),
            max_seq,
        }
    }

    pub fn len(&self) -> usize {
        self.layers.first().map(|l| l.len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.epoch = next_epoch();
            l.k.clear();
            l.v.clear();
            l.pe.clear();
            l.conv.clear();
            l.state.clear();
            l.len = 0;
        }
    }
}
