//! Device-resident decode: one token, every layer, on the card.
//!
//! The host-driven decode calls into the GPU once per projection and pays a copy
//! in, a copy out and a stream sync each time — ~950 of them per token on the
//! 35B, which cost more than the arithmetic did. And everything between the
//! projections (norms, rope, the GatedDeltaNet recurrence, the router, the
//! activations) ran on the host, single-threaded, on the critical path.
//!
//! Here the residual stream lives in VRAM for the whole token. A layer is a
//! sequence of enqueued kernels, and the host waits **once per MoE layer**: for
//! the router logits the pager needs to know what to read. The routing decision
//! itself is still [`moe::route_from_logits`] — the host's own code — so the
//! selection, its tie order and its weights are not a second implementation.
//!
//! # Who holds the state
//!
//! The KV cache stays the host's: each step's new K/V rows are copied home after
//! the step and appended there, so parking, the tier and truncation see exactly
//! what they saw before. The device KV mirror (`gpu::kv_decode_append`) follows
//! by append, and refills from the host whenever it is not exactly the host's
//! prefix.
//!
//! The GatedDeltaNet recurrent state does **not** go home every token: it is
//! 2 MiB per layer, 60 MiB on the 35B, and copying it back would cost more than
//! the step. While decode runs the device copy is authoritative and the host
//! copy is stale ([`DevDecode::host_valid`] false). `Model` keeps its cache
//! private for exactly this reason: every way to reach the cache from outside
//! goes through [`DevDecode::sync_host`] first.
//!
//! # When it runs
//!
//! Decode only (`n == 1`), and only when every projection the step touches is
//! already on the card in some form (`gpu::dev::DevW`). Anything else — a CPU
//! build, a weight that was never uploaded, MLA, a trace, a calibration pass —
//! returns `None` and the host path runs, unchanged. `WEAVER_DEVDEC=0` turns
//! it off.

use crate::attn::KvCache;
use crate::cfg::ArchConfig;
use crate::expert::ExpertSource;
use crate::math::W;
use crate::model::Layer;

/// Whether the device-resident decode may run at all (`WEAVER_DEVDEC=0` turns
/// it off, so the two paths stay comparable inside one binary).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_DEVDEC").map(|v| v != "0").unwrap_or(true))
}

static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Device engines that exist right now. The expert-cache budget reserves
/// [`vram_bytes`] only while this is 0: a built engine already holds its memory.
pub fn live_engines() -> usize {
    LIVE.load(std::sync::atomic::Ordering::Relaxed)
}

static STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STEP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PAGER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(steps, total ns, ns blocked on the device, ns in the pager)` of the
/// device-resident decode since the process started.
pub fn prof() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (STEPS.load(Relaxed), STEP_NS.load(Relaxed), SYNC_NS.load(Relaxed), PAGER_NS.load(Relaxed))
}

/// Names of the per-stage GPU times in [`gpu_prof`].
/// The first [`GPU_TOP`] are disjoint and sum to the step's GPU time; the rest
/// are sub-stages of `gdn` (in-projections, conv, recurrent step, out-projection).
pub const GPU_STAGES: [&str; 11] = [
    "gdn", "gqa", "router", "experts", "shared", "dense_mlp", "head", "gdn.proj", "gdn.conv", "gdn.step",
    "gdn.out",
];
/// How many of [`GPU_STAGES`] are top-level (disjoint) stages.
pub const GPU_TOP: usize = 7;
static GPU_NS: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// GPU time per stage (ns, summed over steps), measured with CUDA events around
/// each block of launches when `WEAVER_PROF=1`; zeros otherwise. A block's
/// interval is the GPU's time for it plus any launch gap the host leaves inside.
pub fn gpu_prof() -> [u64; 11] {
    std::array::from_fn(|i| GPU_NS[i].load(std::sync::atomic::Ordering::Relaxed))
}

static FAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// How often the fast shapes ran: `(grouped MoE launches, fused GatedDeltaNet
/// in-projections, split GatedDeltaNet steps)`. For tests that must know the
/// path they compared was the one they meant.
pub fn fast_counts() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (FAST[0].load(Relaxed), FAST[1].load(Relaxed), FAST[2].load(Relaxed))
}

/// How many layers ahead the router hint looks (`WEAVER_HINT_AHEAD`, 1 or 2).
/// At 2 the pager is also handed layer `L+2`'s guess at layer `L`, so its reads
/// start a whole layer earlier (measured recall ~70% against ~78% at `L+1`).
fn hint_ahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WEAVER_HINT_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 2)
    })
}

/// The round-2 shapes (grouped MoE launch, fused GatedDeltaNet projections,
/// split step). `WEAVER_DEVDEC_R2=0` turns them off so the two can be A/B'd in
/// one binary.
fn r2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_DEVDEC_R2").map(|v| v != "0").unwrap_or(true))
}

fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_PROF").map(|v| v == "1").unwrap_or(false))
}

/// VRAM the device-resident decode allocates for a model of this shape, beyond
/// the weights the mirror already holds: the f32 routers, the GatedDeltaNet
/// state and parameters, and the activation arena. Whoever sizes the expert
/// cache subtracts it, so the engine's first build does not find the card full.
pub fn vram_bytes(cfg: &ArchConfig) -> u64 {
    use crate::cfg::LayerKind;
    let h = cfg.hidden as u64;
    let (nkh, dk, nvh, dv) = (cfg.lin_k_heads as u64, cfg.lin_k_dim as u64, cfg.lin_v_heads as u64, cfg.lin_v_dim as u64);
    let conv_dim = 2 * nkh * dk + nvh * dv;
    let taps = cfg.lin_conv.max(1) as u64;
    let mut floats = 0u64;
    for i in 0..cfg.n_layers {
        if cfg.n_experts > 0 {
            floats += cfg.n_experts as u64 * h; // router, f32
        }
        floats += 2 * h; // norms
        if cfg.layer_kind(i) == LayerKind::Linear {
            floats += (taps - 1) * conv_dim + nvh * dk * dv; // history + state
            floats += conv_dim * taps + 2 * nvh + dv; // taps, A_log, dt_bias, norm
        }
    }
    // The arena: activations, the logits, the router logits, scratch.
    floats += cfg.vocab as u64 + 64 * h.max(conv_dim) + 4 * cfg.n_experts as u64;
    floats * 4 + (16 << 20)
}

/// What a step needs from the model, borrowed field by field so the cache can
/// be mutable while the weights are not.
pub struct Parts<'a> {
    pub cfg: &'a ArchConfig,
    pub layers: &'a [Layer],
    pub embed: &'a W,
    pub head: &'a W,
    pub norm: &'a [f32],
    pub cache: &'a mut KvCache,
    /// A hyper-connection model's streams: the head's reduce, the n-gram block
    /// and its state. `None` for a plain residual.
    pub streams: Option<&'a mut crate::model::Streams>,
    /// A depth-mixture model's residual, loop and head (`crate::depth`).
    pub depth: Option<&'a crate::depth::DepthNet>,
}

/// The device-resident decode's state for one `Model`.
pub struct DevDecode {
    /// The host cache's GatedDeltaNet state is current.
    host_valid: bool,
    /// The device's GatedDeltaNet state is current.
    dev_valid: bool,
    /// Turned off for this model (`Model::set_device_decode`).
    off: bool,
    #[cfg(cuda)]
    eng: Option<imp::Engine>,
    /// The mirror signature a build failed at, so a model that cannot run on the
    /// device does not re-try (and re-allocate) every token.
    #[cfg(cuda)]
    failed: Option<(usize, usize)>,
    /// The multi-row verifier's buffers (speculative decoding), built on first use.
    #[cfg(cuda)]
    ver: Option<imp::verify::Verify>,
    /// A depth-mixture model's step (`imp::depth`), and whether building it failed.
    #[cfg(cuda)]
    deng: Option<imp::depth::DepthStep>,
    #[cfg(cuda)]
    dfailed: bool,
}

impl Default for DevDecode {
    fn default() -> Self {
        Self {
            host_valid: true,
            dev_valid: false,
            off: false,
            #[cfg(cuda)]
            eng: None,
            #[cfg(cuda)]
            failed: None,
            #[cfg(cuda)]
            ver: None,
            #[cfg(cuda)]
            deng: None,
            #[cfg(cuda)]
            dfailed: false,
        }
    }
}

impl DevDecode {
    /// Whether the host cache is current (false while decode owns the state).
    pub fn host_valid(&self) -> bool {
        self.host_valid
    }

    /// Bring the host cache's recurrent state up to date. Cheap when it already
    /// is; one 60 MiB copy on the 35B when decode has been running.
    pub fn sync_host(&mut self, cache: &mut KvCache) {
        if self.host_valid {
            return;
        }
        #[cfg(cuda)]
        {
            if let Some(d) = &self.deng {
                assert!(d.download(cache), "device convolution histories could not be read back");
            } else {
                let eng = self.eng.as_ref().expect("device state without an engine");
                assert!(eng.download_states(cache), "device GatedDeltaNet state could not be read back");
            }
        }
        #[cfg(not(cuda))]
        let _ = cache;
        self.host_valid = true;
    }

    /// The host cache is about to change (or has): the device copy of the
    /// recurrent state is no longer the same conversation. Call after
    /// [`Self::sync_host`].
    pub fn invalidate(&mut self) {
        debug_assert!(self.host_valid, "invalidating the only current copy");
        self.dev_valid = false;
    }

    /// The host cache was replaced or cleared: whatever the device holds is
    /// another conversation's. The engine (its weights and buffers) is kept.
    pub fn discard(&mut self) {
        self.host_valid = true;
        self.dev_valid = false;
    }

    /// Allow or forbid the device path for this model. Turning it off brings
    /// nothing home by itself: call through `Model::set_device_decode`.
    pub fn set_enabled(&mut self, on: bool) {
        self.off = !on;
    }

    /// Build the device engine now, if it can be built, instead of on the first
    /// decode step. Call it once the weights are on the card and *before* the
    /// expert cache is sized: the cache is then sized from what the engine left,
    /// and a process that grabs VRAM later cannot make the first step's build
    /// fail (which silently sent decode back to the host path).
    pub fn prepare(&mut self, mut parts: Parts<'_>) -> bool {
        if self.off {
            return false;
        }
        #[cfg(not(cuda))]
        {
            let _ = &mut parts;
            false
        }
        #[cfg(cuda)]
        {
            self.ensure(&mut parts)
        }
    }

    /// The engine for this model's current mirror, built if missing or stale.
    #[cfg(cuda)]
    fn ensure(&mut self, parts: &mut Parts<'_>) -> bool {
        if !enabled() || !crate::gpu::init() {
            return false;
        }
        let sig = (crate::gpu::resident(), crate::gpu::resident_bytes());
        if self.failed == Some(sig) {
            return false;
        }
        let stale = self.eng.as_ref().map_or(true, |e| e.sig != sig || !e.same_model(parts.layers));
        if stale {
            // A rebuild drops the old device state: bring it home first.
            self.sync_host(parts.cache);
            self.eng = None;
            self.dev_valid = false;
            match imp::Engine::build(parts, sig) {
                Some(e) => self.eng = Some(e),
                None => {
                        self.failed = Some(sig);
                        // Silence here would look like "the device path is slow".
                        if std::env::var_os("WEAVER_TUI").is_none() {
                            let free = crate::gpu::mem_info().map_or(0, |(f, _)| f) as f64 / (1 << 20) as f64;
                            eprintln!(
                                "  devdec: device decode unavailable for this model (a weight is not on the card, \
                                 or VRAM ran out: {free:.0} MiB free); decoding on the host path"
                            );
                        }
                        return false;
                    }
                }
            }
        true
    }

    /// One decode token on the device. `None` means "not here": the caller runs
    /// the host path, and nothing observable has changed.
    pub fn step(&mut self, mut parts: Parts<'_>, token: u32, experts: &mut dyn ExpertSource) -> Option<Vec<f32>> {
        if self.off {
            return None;
        }
        #[cfg(not(cuda))]
        {
            let _ = (&mut parts, token, experts);
            None
        }
        #[cfg(cuda)]
        {
            if let Some(net) = parts.depth {
                return self.step_depth(net, parts, token, experts);
            }
            if !self.ensure(&mut parts) {
                return None;
            }
            let eng = self.eng.as_mut().unwrap();
            if !self.dev_valid {
                debug_assert!(self.host_valid);
                if !eng.upload_states(parts.cache) {
                    return None;
                }
                self.dev_valid = true;
            }
            let t0 = std::time::Instant::now();
            let out = eng.step(parts, token, experts);
            use std::sync::atomic::Ordering::Relaxed;
            STEP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            match out {
                Some(l) => {
                    STEPS.fetch_add(1, Relaxed);
                    if eng.has_gdn() {
                        self.host_valid = false;
                    }
                    Some(l)
                }
                None => {
                    // A failed step may have advanced part of the device state;
                    // the host's is still the last good one.
                    self.dev_valid = false;
                    None
                }
            }
        }
    }
}

impl DevDecode {
    /// [`Self::step`] for a depth-mixture model.
    #[cfg(cuda)]
    fn step_depth(&mut self, net: &crate::depth::DepthNet, parts: Parts<'_>, token: u32, experts: &mut dyn ExpertSource) -> Option<Vec<f32>> {
        if !enabled() || self.dfailed || !crate::gpu::init() {
            return None;
        }
        if self.deng.is_none() {
            self.deng = imp::depth::DepthStep::build(net, parts.layers, parts.head, parts.norm, parts.cfg.vocab, parts.cfg.hidden, parts.cache);
            if self.deng.is_none() {
                self.dfailed = true;
                if std::env::var_os("WEAVER_TUI").is_none() {
                    eprintln!("  devdec: device decode unavailable for this depth-mixture model; decoding on the host path");
                }
                return None;
            }
        }
        let d = self.deng.as_mut().expect("depth step");
        if !self.dev_valid {
            debug_assert!(self.host_valid);
            if !d.upload(parts.cache) {
                return None;
            }
            self.dev_valid = true;
        }
        let t0 = std::time::Instant::now();
        let out = d.step(net, parts.layers, parts.cache, parts.cfg.vocab, parts.cfg.hidden, token, experts);
        use std::sync::atomic::Ordering::Relaxed;
        STEP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        if out.is_some() {
            STEPS.fetch_add(1, Relaxed);
            self.host_valid = false;
        }
        out
    }
}

/// What a device verification reads at each row: tokens (the target) or
/// vectors (the MTP head's stack, whose input is a projection).
pub enum VerifyInput<'a> {
    Tokens(&'a [u32]),
    /// `[n x hidden]`.
    Vecs(&'a [f32]),
    /// The MTP head's `[embedding ; hidden]` rows and its `fc` weight.
    Cat { cat: &'a [f32], fc: &'a W },
}

/// Most rows one device verification carries.
pub const VERIFY_MAX: usize = 4;

/// `WEAVER_VPROF=1` stage times of the batched verify, ns:
/// `[projections, attention rows, GatedDeltaNet rows, dense MLP, head]`.
#[cfg(cuda)]
pub fn vprof() -> [u64; 5] {
    std::array::from_fn(|i| imp::verify::VPROF[i].load(std::sync::atomic::Ordering::Relaxed))
}
#[cfg(not(cuda))]
pub fn vprof() -> [u64; 5] {
    [0; 5]
}

static VERIFIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Device verifications that completed since the process started (for tests
/// that must know the path they compared was the device one).
pub fn verify_runs() -> u64 {
    VERIFIES.load(std::sync::atomic::Ordering::Relaxed)
}

impl DevDecode {
    /// Run `n` rows (`1..=VERIFY_MAX`) through every layer on the device in one
    /// step — speculative verification (see `devdec/imp/verify.rs`). Returns
    /// per-row logits (when `want_logits`) and the per-row residual stream
    /// after the last layer. `None`: run it on the host; nothing on the host
    /// has changed.
    pub fn verify_rows(
        &mut self,
        mut parts: Parts<'_>,
        input: VerifyInput<'_>,
        want_logits: bool,
        experts: &mut dyn ExpertSource,
    ) -> Option<(Vec<Vec<f32>>, Vec<f32>)> {
        if self.off {
            return None;
        }
        #[cfg(not(cuda))]
        {
            let _ = (&mut parts, input, want_logits, experts);
            None
        }
        #[cfg(cuda)]
        {
            if !self.prepare_verify(&mut parts) {
                return None;
            }
            let eng = self.eng.as_mut().unwrap();
            if !self.dev_valid {
                debug_assert!(self.host_valid);
                if !eng.upload_states(parts.cache) {
                    return None;
                }
                self.dev_valid = true;
            }
            let ver = self.ver.as_mut().unwrap();
            let inp = match input {
                VerifyInput::Tokens(t) => imp::verify::Input::Tokens(t),
                VerifyInput::Vecs(x) => imp::verify::Input::Vecs(x),
                VerifyInput::Cat { cat, fc } => imp::verify::Input::Cat { cat, fc },
            };
            match imp::verify::run(eng, ver, parts, inp, want_logits, experts) {
                Some(r) => {
                    VERIFIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if eng.has_gdn() {
                        self.host_valid = false;
                    }
                    Some((r.logits, r.hidden))
                }
                None => {
                    self.dev_valid = false;
                    None
                }
            }
        }
    }

    /// Build the engine and the verifier's buffers now (before the expert cache
    /// is sized, like [`Self::prepare`]).
    #[cfg(cuda)]
    fn prepare_verify(&mut self, parts: &mut Parts<'_>) -> bool {
        if parts.layers.iter().any(|l| l.hyper.is_some()) || parts.cfg.lin_gate_sigmoid || !self.ensure(parts) {
            return false;
        }
        let eng = self.eng.as_ref().unwrap();
        if self.ver.as_ref().map_or(true, |v| !v.fits(eng)) {
            self.ver = None;
            self.ver = imp::verify::Verify::new(eng, parts.cfg);
        }
        self.ver.is_some()
    }

    /// [`Self::prepare`] plus the verifier's buffers.
    pub fn prepare_with_verify(&mut self, mut parts: Parts<'_>) -> bool {
        if self.off {
            return false;
        }
        #[cfg(not(cuda))]
        {
            let _ = &mut parts;
            false
        }
        #[cfg(cuda)]
        {
            self.prepare_verify(&mut parts)
        }
    }

    /// Undo the tail of the last device verification: the GatedDeltaNet state
    /// goes back to what it was after row `keep`. The caller cuts the host KV.
    pub fn rollback(&mut self, keep: usize) -> bool {
        #[cfg(not(cuda))]
        {
            let _ = keep;
            false
        }
        #[cfg(cuda)]
        {
            match (self.eng.as_ref(), self.ver.as_mut()) {
                (Some(e), Some(v)) => imp::verify::rollback(e, v, keep),
                _ => false,
            }
        }
    }
}

#[cfg(cuda)]
mod imp {
    pub(crate) mod depth;
    pub(super) mod verify;
    use super::{Parts, FAST, GPU_NS, PAGER_NS, SYNC_NS};
    use crate::attn::{Attn, KvCache};
    use crate::expert::{ExpertSource, ExpertWeights, Q4Mat};
    use crate::gpu::dev::{self, DevW, Pinned};
    use crate::math::W;
    use crate::model::Layer;
    use crate::moe::{self, Mlp};
    use std::sync::atomic::Ordering::Relaxed;

    /// The device form of a projection, chosen the way `math::matvec_w` chooses
    /// at run time: a biased projection never takes the 4-bit copy, because the
    /// host path does not either (its q4 kernel has no bias).
    fn proj(w: &W, rows: usize, cols: usize, biased: bool, perms: &mut Vec<u64>) -> Option<DevW> {
        let d = match w {
            W::F32(v) => dev::weight_f32(v, rows, cols)?,
            W::Bf16(v) => dev::weight_bf16(v, rows, cols)?,
            W::Q4(q) => {
                if q.rows != rows || q.cols != cols {
                    return None;
                }
                let (dq, ds) = q.device()?;
                let perm = if q.perm.is_empty() {
                    0
                } else {
                    let b: Vec<u8> = q.perm.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let p = dev::upload_bytes(&b)?;
                    perms.push(p);
                    p
                };
                return Some(DevW::Q4 { q: dq, s: ds, group: q.group, perm });
            }
        };
        if biased && matches!(d, DevW::Q4 { .. }) {
            return None;
        }
        Some(d)
    }

    struct GqaDev {
        key: usize,
        q: DevW,
        k: DevW,
        v: DevW,
        o: DevW,
        q_b: Option<u64>,
        k_b: Option<u64>,
        v_b: Option<u64>,
        /// `(weight, per_head)`.
        q_norm: Option<(u64, bool)>,
        k_norm: Option<(u64, bool)>,
        /// Offset of this layer's K/V rows in the pinned output (and, with a
        /// selector, its raw indexer key right after them).
        kv_at: usize,
        /// The sparse-attention selector, when the layer has one.
        ix: Option<IxDev>,
    }

    /// One layer's selector on the card: its two projections, the host norms
    /// (query prep and pooling run on the host), and the device copy of the
    /// pooled block keys, valid for `dev_n` blocks of conversation `dev_epoch`.
    struct IxDev {
        qp: DevW,
        kp: DevW,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        blocks: u64,
        cap_blocks: usize,
        dev_n: std::cell::Cell<usize>,
        dev_epoch: std::cell::Cell<u64>,
    }

    /// Scratch shared by the selector layers: the gathered K/V rows (and 8-bit
    /// scales), the index list, the prepared query and the block scores.
    struct QsaBufs {
        k: u64,
        v: u64,
        ks: u64,
        vs: u64,
        idx: u64,
        q: u64,
        scores: u64,
        cap_rows: usize,
        cap_blocks: usize,
        in_q: usize,
        in_idx: usize,
        out_q: usize,
        out_s: usize,
    }

    struct GdnDev {
        in_qkv: DevW,
        in_z: DevW,
        in_b: DevW,
        in_a: DevW,
        out: DevW,
        conv_w: u64,
        dt_bias: u64,
        a_log: u64,
        norm: u64,
        /// Owned: the conv history and the recurrent state.
        hist: u64,
        state: u64,
        /// `in_qkv` and `in_z` as one grouped launch: device arrays of the
        /// matrices' bases (`in_qkv` cut into `vd`-row pieces, then `in_z`),
        /// the matrix count and the shared group. Writes `mixed` then `z`,
        /// which the arena lays out back to back.
        qz: Option<(u64, u64, usize, usize)>,
    }

    enum AttnDev {
        Gqa(GqaDev),
        Gdn(GdnDev),
    }

    struct DenseDev {
        gate: DevW,
        up: DevW,
        down: DevW,
        inter: usize,
    }

    enum MlpDev {
        Dense(DenseDev),
        Moe {
            router: u64,
            shared: Option<DenseDev>,
            shared_gate: Option<u64>,
        },
    }

    /// One hyper-connection on the card (`blocks::hyper::Hyper`).
    struct HcDev {
        /// Per-stream gammas, `hc * hidden`.
        norm: u64,
        /// Mix rows then inject rows, `[rows, hc * hidden]`.
        down: DevW,
        rows: usize,
        /// `[hc * hidden, low]`.
        up: DevW,
    }

    struct LayerDev {
        input_norm: u64,
        post_norm: u64,
        attn: AttnDev,
        mlp: MlpDev,
        /// The streams' connections into the attention and the MLP.
        hyper: Option<(HcDev, HcDev)>,
    }

    /// Addresses of the activation buffers inside the device arena.
    #[derive(Clone, Copy)]
    struct Bufs {
        x: u64,
        normed: u64,
        tmp: u64,
        y: u64,
        q: u64,
        k: u64,
        v: u64,
        att: u64,
        mixed: u64,
        z: u64,
        b: u64,
        a: u64,
        gdn: u64,
        gu: u64,
        h: u64,
        scratch: u64,
        logits: u64,
        rl: u64,
        c: u64,
        cs: u64,
        /// The grouped MoE launch: expert outputs `[m][hidden]`, the device
        /// pointer arrays, and the per-expert weights.
        ys: u64,
        ptrs: u64,
        wts: u64,
        /// Hyper-connection models: the streams, their normed copy, the mix
        /// and inject coefficients, the per-element mix; the n-gram block's
        /// embedding, projections and the add it produces.
        hx: u64,
        hn: u64,
        hm: u64,
        hmix: u64,
        pemb: u64,
        pk: u64,
        pv: u64,
        padd: u64,
    }

    pub(super) struct Engine {
        pub(super) sig: (usize, usize),
        layers_at: usize,
        layers: Vec<LayerDev>,
        head: DevW,
        final_norm: u64,
        arena: u64,
        b: Bufs,
        owned: Vec<u64>,
        pin_in: Pinned,
        pin_out: Pinned,
        /// Staging for the grouped launch's pointer arrays and weights.
        pin_ptr: Pinned,
        /// Most matrices one grouped MoE launch carries: top_k plus the shared expert.
        max_m: usize,
        // Layout of the pinned buffers.
        in_cs: usize,
        in_y: usize,
        out_rl: usize,
        out_normed: usize,
        out_logits: usize,
        // Geometry.
        hidden: usize,
        vocab: usize,
        rope_half: usize,
        conv_dim: usize,
        hist_len: usize,
        state_len: usize,
        taps: usize,
        gdn: bool,
        /// Hyper-connection streams (0: plain residual) and their mixing rank.
        hc: usize,
        hc_low: usize,
        /// The reduce before the head.
        out_hc: Option<HcDev>,
        /// The n-gram block: its layer and its two projections on the card.
        ple: Option<(usize, DevW, DevW)>,
        qsa: Option<QsaBufs>,
        /// Pinned offsets: the n-gram embedding and add going up; the streams
        /// and the projections coming home.
        in_pemb: usize,
        in_padd: usize,
        out_hx: usize,
        out_pk: usize,
        out_pv: usize,
    }

    impl Drop for Engine {
        fn drop(&mut self) {
            super::LIVE.fetch_sub(1, Relaxed);
            dev::sync();
            crate::gpu::free_ptr(self.arena);
            for p in self.owned.drain(..) {
                crate::gpu::free_ptr(p);
            }
        }
    }

    fn align(n: usize) -> usize {
        n.div_ceil(64) * 64
    }

    const CAT_GDN: usize = 0;
    const CAT_GQA: usize = 1;
    const CAT_ROUTER: usize = 2;
    const CAT_EXPERT: usize = 3;
    const CAT_SHARED: usize = 4;
    const CAT_DENSE: usize = 5;
    const CAT_HEAD: usize = 6;
    const CAT_GDN_PROJ: usize = 7;
    const CAT_GDN_CONV: usize = 8;
    const CAT_GDN_STEP: usize = 9;
    const CAT_GDN_OUT: usize = 10;
    const MAX_MARKS: usize = 4096;

    /// CUDA-event marks around launch blocks, read back after the step's sync.
    struct Marks {
        on: bool,
        n: usize,
        pairs: Vec<(usize, usize, usize)>,
    }

    impl Marks {
        fn new(on: bool) -> Self {
            Marks { on, n: 0, pairs: Vec::new() }
        }

        fn start(&mut self) -> usize {
            if !self.on || self.n >= MAX_MARKS || !dev::prof_mark(self.n) {
                return usize::MAX;
            }
            self.n += 1;
            self.n - 1
        }

        fn stop(&mut self, cat: usize, start: usize) {
            if start == usize::MAX || self.n >= MAX_MARKS || !dev::prof_mark(self.n) {
                return;
            }
            self.pairs.push((cat, start, self.n));
            self.n += 1;
        }

        fn flush(&self) {
            for &(c, a, b) in &self.pairs {
                GPU_NS[c].fetch_add((dev::prof_between(a, b) as f64 * 1e6) as u64, Relaxed);
            }
        }
    }

    /// One expert on its own: on the card when its blob is there (gate/up in one
    /// launch when they are contiguous), otherwise computed on the host from the
    /// normed row `xn` and added in through [`fallback`].
    #[allow(clippy::too_many_arguments)]
    fn expert_one(
        ew: ExpertWeights<'_>,
        wt: f32,
        inter: usize,
        hidden: usize,
        b: Bufs,
        pin_in: &mut Pinned,
        in_y: usize,
        nfall: &mut usize,
        xn: &[f32],
        mk: &mut Marks,
    ) -> bool {
        match ew {
            ExpertWeights::Q4(qw) => match (&qw.gate, &qw.up, &qw.down) {
                (Q4Mat::Dev { q: gq, s: gs }, Q4Mat::Dev { q: uq, s: us }, Q4Mat::Dev { q: dq, s: ds })
                    if (qw.layout.hidden, qw.layout.inter) == (hidden, inter) =>
                {
                    let group = qw.layout.group;
                    let ng = qw.layout.n_groups(hidden);
                    let u = b.gu + (inter * 4) as u64;
                    let fused = *uq == gq + (inter * hidden / 2) as u64 && *us == gs + (inter * ng * 4) as u64;
                    let m_ex = mk.start();
                    let gu_ok = if fused {
                        dev::gemv_q4(*gq, *gs, 2 * inter, hidden, group, b.normed, b.gu)
                    } else {
                        dev::gemv_q4(*gq, *gs, inter, hidden, group, b.normed, b.gu)
                            && dev::gemv_q4(*uq, *us, inter, hidden, group, b.normed, u)
                    };
                    let r = gu_ok
                        && dev::silu_mul(b.gu, u, b.h, inter)
                        && dev::gemv_q4(*dq, *ds, hidden, inter, group, b.h, b.y)
                        && dev::axpy(b.x, b.y, wt, hidden);
                    mk.stop(CAT_EXPERT, m_ex);
                    r
                }
                _ => fallback(moe::expert_mlp_q4_rows(xn, 1, &qw, hidden, inter), pin_in, in_y, nfall, b, wt, hidden),
            },
            ExpertWeights::F32(packed) => {
                let per = inter * hidden;
                if packed.len() != 3 * per {
                    return false;
                }
                let y = moe::expert_mlp_f32_rows(
                    xn,
                    1,
                    &packed[..per],
                    &packed[per..2 * per],
                    &packed[2 * per..],
                    hidden,
                    inter,
                );
                fallback(y, pin_in, in_y, nfall, b, wt, hidden)
            }
        }
    }

    /// An expert the host computed (its blob is not on the card): stage its
    /// output in its own pinned slot, copy it over and add it in. Slots are not
    /// reused within a layer, so a copy still in flight is never overwritten.
    fn fallback(
        y: Vec<f32>,
        pin_in: &mut Pinned,
        in_y: usize,
        nfall: &mut usize,
        b: Bufs,
        wt: f32,
        hidden: usize,
    ) -> bool {
        let at = in_y + *nfall * hidden;
        if y.len() < hidden || at + hidden > pin_in.as_slice().len() {
            return false;
        }
        pin_in.as_mut_slice()[at..at + hidden].copy_from_slice(&y[..hidden]);
        *nfall += 1;
        dev::h2d(b.tmp, pin_in, at, hidden) && dev::axpy(b.x, b.tmp, wt, hidden)
    }

    /// The deferred experts of an earlier layer (`defer.rs`): each on the input
    /// row that layer saved, added into the residual with its own gate weight.
    /// Device blobs read the saved device row; a host-held blob is computed on
    /// the host copy and staged like [`fallback`] (with a sync to free the
    /// staging slots if this layer has used them all).
    #[allow(clippy::too_many_arguments)]
    fn late_experts(
        d: &crate::defer::Pending,
        experts: &mut dyn ExpertSource,
        b: Bufs,
        hidden: usize,
        inter: usize,
        pin_in: &mut Pinned,
        in_y: usize,
        nfall: &mut usize,
    ) -> bool {
        let mut ids = d.ids.clone();
        let mut waited = 0u64;
        let mut ok = true;
        while ok && !ids.is_empty() {
            let t0 = std::time::Instant::now();
            let Some(ex) = experts.next_ready(d.layer, &mut ids) else { break };
            waited += t0.elapsed().as_nanos() as u64;
            let Some(wi) = d.ids.iter().position(|&x| x == ex) else { return false };
            let wt = d.w[wi];
            let host_y = match experts.expert(d.layer, ex as usize) {
                ExpertWeights::Q4(qw) => match (&qw.gate, &qw.up, &qw.down) {
                    (Q4Mat::Dev { q: gq, s: gs }, Q4Mat::Dev { q: uq, s: us }, Q4Mat::Dev { q: dq, s: ds })
                        if d.dev_x != 0 && (qw.layout.hidden, qw.layout.inter) == (hidden, inter) =>
                    {
                        let group = qw.layout.group;
                        let u = b.gu + (inter * 4) as u64;
                        ok = dev::gemv_q4(*gq, *gs, inter, hidden, group, d.dev_x, b.gu)
                            && dev::gemv_q4(*uq, *us, inter, hidden, group, d.dev_x, u)
                            && dev::silu_mul(b.gu, u, b.h, inter)
                            && dev::gemv_q4(*dq, *ds, hidden, inter, group, b.h, b.y)
                            && dev::axpy(b.x, b.y, wt, hidden);
                        None
                    }
                    _ => Some(moe::expert_mlp_q4_rows(&d.x, 1, &qw, hidden, inter)),
                },
                ExpertWeights::F32(packed) => {
                    let per = inter * hidden;
                    if packed.len() != 3 * per {
                        return false;
                    }
                    Some(moe::expert_mlp_f32_rows(
                        &d.x,
                        1,
                        &packed[..per],
                        &packed[per..2 * per],
                        &packed[2 * per..],
                        hidden,
                        inter,
                    ))
                }
            };
            if let Some(y) = host_y {
                if in_y + (*nfall + 1) * hidden > pin_in.as_slice().len() {
                    if !dev::sync() {
                        return false;
                    }
                    *nfall = 0;
                }
                ok = fallback(y, pin_in, in_y, nfall, b, wt, hidden);
            }
        }
        crate::defer::add_late_ns(waited);
        ok
    }

    impl Engine {
        pub(super) fn has_gdn(&self) -> bool {
            self.gdn
        }

        pub(super) fn same_model(&self, layers: &[Layer]) -> bool {
            self.layers_at == layers.as_ptr() as usize && self.layers.len() == layers.len()
        }

        pub(super) fn build(parts: &Parts<'_>, sig: (usize, usize)) -> Option<Engine> {
            let cfg = parts.cfg;
            let hidden = cfg.hidden;
            let mut owned: Vec<u64> = Vec::new();
            let mut perms: Vec<u64> = Vec::new();
            // The small vectors (norms, biases, routers, the GatedDeltaNet
            // parameters) are the engine's own copies, never entries in the
            // shared address-keyed mirror: a mirror entry outlives the host
            // tensor it was keyed by, and a later allocation at the same address
            // would be handed the old bytes. Freed with the engine.
            let mine = std::cell::RefCell::new(Vec::<u64>::new());
            let own = |v: &[f32]| -> Option<u64> {
                let p = dev::upload_f32(v)?;
                mine.borrow_mut().push(p);
                Some(p)
            };
            let own_u64 = |v: &[u64]| -> Option<u64> {
                let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let p = dev::upload_bytes(&b)?;
                mine.borrow_mut().push(p);
                Some(p)
            };
            // Everything that can fail runs inside this closure, so a failure
            // frees what was allocated on the way.
            let built = (|| -> Option<Engine> {
                let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
                let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
                let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
                let kdg = nkh * dk;
                let vd = nvh * dv;
                let conv_dim = 2 * kdg + vd;
                let taps = cfg.lin_conv.max(1);
                let mut layers = Vec::with_capacity(parts.layers.len());
                let mut max_inter = 0usize;
                let (mut n_experts, mut top_k) = (0usize, 0usize);
                let mut kv_at = 0usize;
                let mut gdn = false;
                let mut has_gqa = false;
                // Hyper-connections: every layer has them or none does.
                let hc = if parts.layers.first().is_some_and(|l| l.hyper.is_some()) { cfg.hc } else { 0 };
                if hc > 0 && (parts.layers.iter().any(|l| l.hyper.is_none()) || parts.streams.is_none()) {
                    return None;
                }
                let width = hc.max(1) * hidden;
                let hc_low = cfg.hc_low;
                let hc_dev = |c: &crate::blocks::hyper::Hyper, perms: &mut Vec<u64>| -> Option<HcDev> {
                    let rows = c.low + c.inject;
                    Some(HcDev {
                        norm: own(&c.norm)?,
                        down: proj(&c.down, rows, c.hc * c.hidden, false, perms)?,
                        rows,
                        up: proj(&c.up, c.hc * c.hidden, c.low, false, perms)?,
                    })
                };
                let mut ple = None;
                let mut qsa_blocks = 0usize;
                for l in parts.layers {
                    let (input_norm, post_norm) = if hc > 0 { (0, 0) } else { (own(&l.input_norm)?, own(&l.post_norm)?) };
                    let hyper = match &l.hyper {
                        Some(h) => Some((hc_dev(&h.attn, &mut perms)?, hc_dev(&h.mlp, &mut perms)?)),
                        None => None,
                    };
                    if let Some(p) = &l.ple {
                        let at = layers.len();
                        ple = Some((at, proj(&p.key, width, hidden, false, &mut perms)?, proj(&p.value, hidden, hidden, false, &mut perms)?));
                    }
                    let attn = match &l.attn {
                        Attn::Rel(_) => return None,
                        Attn::Gqa(g) => {
                            if nh == 0 || nkv == 0 || nh % nkv != 0 || hd == 0 || hd > 256 || nh / nkv > 32 {
                                return None;
                            }
                            has_gqa = true;
                            let (qw, kd, qd) = (nh * stride, nkv * hd, nh * hd);
                            let norm = |w: &Option<Vec<f32>>, heads_len: usize| -> Option<Option<(u64, bool)>> {
                                match w {
                                    None => Some(None),
                                    Some(w) if w.len() == hd => Some(Some((own(w)?, true))),
                                    Some(w) if w.len() == heads_len => Some(Some((own(w)?, false))),
                                    Some(_) => None,
                                }
                            };
                            let d = GqaDev {
                                key: g as *const crate::attn::Gqa as usize,
                                q: proj(&g.q, qw, hidden, g.q_b.is_some(), &mut perms)?,
                                k: proj(&g.k, kd, hidden, g.k_b.is_some(), &mut perms)?,
                                v: proj(&g.v, kd, hidden, g.v_b.is_some(), &mut perms)?,
                                o: proj(&g.o, hidden, qd, false, &mut perms)?,
                                q_b: match &g.q_b { Some(b) => Some(own(b)?), None => None },
                                k_b: match &g.k_b { Some(b) => Some(own(b)?), None => None },
                                v_b: match &g.v_b { Some(b) => Some(own(b)?), None => None },
                                q_norm: norm(&g.q_norm, qd)?,
                                k_norm: norm(&g.k_norm, kd)?,
                                kv_at,
                                ix: match (&g.indexer, cfg.qsa_spec()) {
                                    (Some(w), Some(sp)) => {
                                        let cap_blocks = crate::gpu::kv_plan_tokens().max(8192) / sp.ratio + 64;
                                        let blocks = dev::zeros(cap_blocks * sp.dim)?;
                                        owned.push(blocks);
                                        qsa_blocks = qsa_blocks.max(cap_blocks);
                                        Some(IxDev {
                                            qp: proj(&w.q_proj, sp.heads * sp.dim, hidden, false, &mut perms)?,
                                            kp: proj(&w.k_proj, sp.dim, hidden, false, &mut perms)?,
                                            q_norm: w.q_norm.clone(),
                                            k_norm: w.k_norm.clone(),
                                            blocks,
                                            cap_blocks,
                                            dev_n: std::cell::Cell::new(0),
                                            dev_epoch: std::cell::Cell::new(0),
                                        })
                                    }
                                    (Some(_), None) => return None,
                                    _ => None,
                                },
                            };
                            kv_at += 2 * kd + d.ix.as_ref().and(cfg.qsa_spec()).map_or(0, |sp| sp.dim);
                            AttnDev::Gqa(d)
                        }
                        Attn::Gdn(d) => {
                            if dv == 0 || dv > 1024 || dk == 0 || nvh == 0 || nkh == 0 {
                                return None;
                            }
                            gdn = true;
                            let hist_n = ((taps - 1) * conv_dim).max(1);
                            let hist = dev::zeros(hist_n)?;
                            owned.push(hist);
                            let state = dev::zeros(nvh * dk * dv)?;
                            owned.push(state);
                            let in_qkv = proj(&d.in_qkv, conv_dim, hidden, false, &mut perms)?;
                            let in_z = proj(&d.in_z, vd, hidden, false, &mut perms)?;
                            let qz = match (in_qkv, in_z) {
                                (
                                    DevW::Q4 { q: q1, s: s1, group: g1, perm: 0 },
                                    DevW::Q4 { q: q2, s: s2, group: g2, perm: 0 },
                                ) if g1 == g2 && g1 % 32 == 0 && hidden % 32 == 0 && vd > 0 && conv_dim % vd == 0 => {
                                    let ng = hidden.div_ceil(g1);
                                    let pieces = conv_dim / vd;
                                    let mut qs: Vec<u64> = (0..pieces).map(|k| q1 + (k * vd * hidden / 2) as u64).collect();
                                    let mut ss: Vec<u64> = (0..pieces).map(|k| s1 + (k * vd * ng * 4) as u64).collect();
                                    qs.push(q2);
                                    ss.push(s2);
                                    Some((own_u64(&qs)?, own_u64(&ss)?, pieces + 1, g1))
                                }
                                _ => None,
                            };
                            AttnDev::Gdn(GdnDev {
                                in_qkv,
                                in_z,
                                qz,
                                in_b: proj(&d.in_b, nvh, hidden, false, &mut perms)?,
                                in_a: proj(&d.in_a, nvh, hidden, false, &mut perms)?,
                                out: proj(&d.out_proj, hidden, vd, false, &mut perms)?,
                                conv_w: own(&d.conv)?,
                                dt_bias: own(&d.dt_bias)?,
                                a_log: own(&d.a_log)?,
                                norm: own(&d.norm)?,
                                hist,
                                state,
                            })
                        }
                        Attn::Mla(_) => return None,
                    };
                    let dense = |m: &crate::moe::DenseMlp, perms: &mut Vec<u64>| -> Option<DenseDev> {
                        let inter = m.gate.len() / hidden;
                        Some(DenseDev {
                            gate: proj(&m.gate, inter, hidden, false, perms)?,
                            up: proj(&m.up, inter, hidden, false, perms)?,
                            down: proj(&m.down, hidden, inter, false, perms)?,
                            inter,
                        })
                    };
                    let mlp = match &l.mlp {
                        Mlp::Dense(m) => {
                            let d = dense(m, &mut perms)?;
                            max_inter = max_inter.max(d.inter);
                            MlpDev::Dense(d)
                        }
                        Mlp::Moe(p) => {
                            if p.gate.len() != p.n_experts * hidden {
                                return None;
                            }
                            n_experts = n_experts.max(p.n_experts);
                            top_k = top_k.max(p.top_k);
                            max_inter = max_inter.max(p.inter);
                            let shared = match &p.shared {
                                Some(s) => {
                                    let d = dense(s, &mut perms)?;
                                    max_inter = max_inter.max(d.inter);
                                    Some(d)
                                }
                                None => None,
                            };
                            let shared_gate = match &p.shared_gate {
                                Some(g) if g.len() == hidden => Some(own(g)?),
                                Some(_) => return None,
                                None => None,
                            };
                            MlpDev::Moe { router: own(&p.gate)?, shared, shared_gate }
                        }
                    };
                    layers.push(LayerDev { input_norm, post_norm, attn, mlp, hyper });
                }
                let vocab = cfg.vocab;
                let head = proj(parts.head, vocab, hidden, false, &mut perms)?;
                let (final_norm, out_hc) = match parts.streams.as_deref() {
                    Some(st) if hc > 0 => (0, Some(hc_dev(&st.out, &mut perms)?)),
                    _ => (own(parts.norm)?, None),
                };

                // One arena for every activation buffer.
                let (qw, kd, qd) = (nh * stride, nkv * hd, nh * hd);
                let hw = if hc > 0 { width } else { 1 };
                let scratch_n = [hidden, qd, vd, max_inter, conv_dim, hw, hc_low + hc].into_iter().max().unwrap_or(hidden);
                let sizes = [
                    hidden,               // x
                    hidden,               // normed
                    hidden,               // tmp
                    hidden,               // y
                    qw.max(1),            // q
                    kd.max(1),            // k
                    kd.max(1),            // v
                    qd.max(1),            // att
                    conv_dim.max(1),      // mixed
                    vd.max(1),            // z
                    nvh.max(1),           // b
                    nvh.max(1),           // a
                    vd.max(1),            // gdn
                    2 * max_inter.max(1) * (top_k + 1), // gu: [2m][inter]
                    max_inter.max(1) * (top_k + 1),     // h: [m][inter]
                    scratch_n,            // scratch
                    vocab,                // logits
                    3 * n_experts.max(1), // rl: this layer, L+1, L+2
                    64,                   // c
                    cfg.rotary_dim.max(2), // cs
                    hidden * (top_k + 1), // ys
                    12 * (top_k + 1),     // ptrs: 6m u64
                    64.max(top_k + 1),    // wts
                    hw,                   // hx
                    hw,                   // hn
                    (hc_low + hc).max(1), // hm
                    hw,                   // hmix
                    if hc > 0 { hidden } else { 1 }, // pemb
                    hw,                   // pk
                    if hc > 0 { hidden } else { 1 }, // pv
                    hw,                   // padd
                ];
                let total: usize = sizes.iter().map(|&n| align(n)).sum();
                let arena = crate::gpu::alloc(total * 4)?;
                let mut at = 0usize;
                let mut off = [0u64; 31];
                for (i, &n) in sizes.iter().enumerate() {
                    off[i] = arena + (at * 4) as u64;
                    at += align(n);
                }
                let b = Bufs {
                    x: off[0],
                    normed: off[1],
                    tmp: off[2],
                    y: off[3],
                    q: off[4],
                    k: off[5],
                    v: off[6],
                    att: off[7],
                    mixed: off[8],
                    z: off[9],
                    b: off[10],
                    a: off[11],
                    gdn: off[12],
                    gu: off[13],
                    h: off[14],
                    scratch: off[15],
                    logits: off[16],
                    rl: off[17],
                    c: off[18],
                    cs: off[19],
                    ys: off[20],
                    ptrs: off[21],
                    wts: off[22],
                    hx: off[23],
                    hn: off[24],
                    hm: off[25],
                    hmix: off[26],
                    pemb: off[27],
                    pk: off[28],
                    pv: off[29],
                    padd: off[30],
                };
                let in_cs = align(hidden);
                let in_y = in_cs + align(cfg.rotary_dim.max(2));
                let in_pemb = in_y + align(top_k.max(1) * hidden);
                let in_padd = in_pemb + align(hidden);
                let sp = cfg.qsa_spec().filter(|_| qsa_blocks > 0);
                let q_n = sp.map_or(0, |s| s.heads * s.dim);
                let cap_rows = sp.map_or(0, |s| s.budget + 2 * s.ratio);
                let in_q = in_padd + align(hw);
                let in_idx = in_q + align(q_n.max(1));
                let pin_in = match Pinned::new(in_idx + cap_rows.max(1)) {
                    Some(p) => p,
                    None => {
                        crate::gpu::free_ptr(arena);
                        return None;
                    }
                };
                let out_rl = align(kv_at.max(1));
                let out_normed = out_rl + align(3 * n_experts.max(1));
                let out_logits = out_normed + align(hidden);
                let out_hx = out_logits + align(vocab);
                let out_pk = out_hx + align(hw);
                let out_pv = out_pk + align(hw);
                let out_q = out_pv + align(hidden);
                let out_s = out_q + align(q_n.max(1));
                let pin_out = match Pinned::new(out_s + qsa_blocks.max(1)) {
                    Some(p) => p,
                    None => {
                        crate::gpu::free_ptr(arena);
                        return None;
                    }
                };
                let _ = has_gqa;
                let max_m = top_k + 1;
                let pin_ptr = match Pinned::new(12 * max_m + max_m.max(64)) {
                    Some(p) => p,
                    None => {
                        crate::gpu::free_ptr(arena);
                        return None;
                    }
                };
                // The selector's scratch: rows gathered at f32 (the widest
                // cache), the 8-bit scales, indices, query and scores.
                let qsa = match sp {
                    Some(_) => {
                        let row = kd * 4;
                        let srow = (kd / 32).max(1) * 2;
                        let mut take = |bytes: usize| -> Option<u64> {
                            let p = crate::gpu::alloc(bytes)?;
                            owned.push(p);
                            Some(p)
                        };
                        Some(QsaBufs {
                            k: take(cap_rows * row)?,
                            v: take(cap_rows * row)?,
                            ks: take(cap_rows * srow)?,
                            vs: take(cap_rows * srow)?,
                            idx: take(cap_rows * 4)?,
                            q: take(q_n * 4)?,
                            scores: take(qsa_blocks * 4)?,
                            cap_rows,
                            cap_blocks: qsa_blocks,
                            in_q,
                            in_idx,
                            out_q,
                            out_s,
                        })
                    }
                    None => None,
                };
                Some(Engine {
                    sig,
                    layers_at: parts.layers.as_ptr() as usize,
                    layers,
                    head,
                    final_norm,
                    arena,
                    b,
                    owned: Vec::new(),
                    pin_in,
                    pin_out,
                    pin_ptr,
                    max_m,
                    in_cs,
                    in_y,
                    out_rl,
                    out_normed,
                    out_logits,
                    hidden,
                    vocab,
                    rope_half: cfg.rotary_dim.min(hd) / 2,
                    conv_dim,
                    hist_len: (taps - 1) * conv_dim,
                    state_len: nvh * dk * dv,
                    taps,
                    gdn,
                    hc,
                    hc_low,
                    out_hc,
                    ple,
                    qsa,
                    in_pemb,
                    in_padd,
                    out_hx,
                    out_pk,
                    out_pv,
                })
            })();
            match built {
                Some(mut e) => {
                    super::LIVE.fetch_add(1, Relaxed);
                    e.owned = owned;
                    e.owned.extend(perms);
                    e.owned.extend(mine.into_inner());
                    Some(e)
                }
                None => {
                    for p in owned.into_iter().chain(perms).chain(mine.into_inner()) {
                        crate::gpu::free_ptr(p);
                    }
                    None
                }
            }
        }

        /// The host's recurrent state (or zeros, for a fresh cache) to the card.
        pub(super) fn upload_states(&self, cache: &KvCache) -> bool {
            for (i, l) in self.layers.iter().enumerate() {
                let AttnDev::Gdn(g) = &l.attn else { continue };
                let c = &cache.layers[i];
                let hist_n = c.conv.len();
                let st_n = c.state.len();
                // Sizes the host forward would allocate; a mismatch is a fresh
                // (empty) cache, which is all zeros.
                let ok = |dst: u64, src: &[f32], want: usize| -> bool {
                    let bytes = if src.len() == want && want > 0 {
                        unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, want * 4) }.to_vec()
                    } else {
                        vec![0u8; want.max(1) * 4]
                    };
                    crate::gpu::copy_in(dst, &bytes)
                };
                let (hist_want, st_want) = self.gdn_sizes();
                if !ok(g.hist, &c.conv[..hist_n], hist_want) || !ok(g.state, &c.state[..st_n], st_want) {
                    return false;
                }
            }
            true
        }

        fn gdn_sizes(&self) -> (usize, usize) {
            // `(taps-1)*conv_dim` and `nvh*dk*dv`, recovered from the layout the
            // build allocated.
            (self.hist_len, self.state_len)
        }

        /// One decode token. Enqueues every layer, waits once per MoE layer for
        /// the router logits, and once at the end for the logits.
        pub(super) fn step(
            &mut self,
            parts: Parts<'_>,
            token: u32,
            experts: &mut dyn ExpertSource,
        ) -> Option<Vec<f32>> {
            let Parts { cfg, layers: mlayers, embed, head: _, norm: _, cache, mut streams, depth: _ } = parts;
            let Engine {
                layers,
                head,
                final_norm,
                b,
                pin_in,
                pin_out,
                pin_ptr,
                max_m,
                in_cs,
                in_y,
                out_rl,
                out_normed,
                out_logits,
                hidden,
                vocab,
                rope_half,
                conv_dim,
                taps,
                hc,
                hc_low,
                out_hc,
                ple,
                qsa,
                in_pemb,
                in_padd,
                out_hx,
                out_pk,
                out_pv,
                ..
            } = self;
            let qspec = cfg.qsa_spec();
            // Selector keys pushed during the step (above the exact range); the
            // rest are pushed from their pinned slots after the final sync.
            let mut pushed = vec![false; layers.len()];
            let (hcn, low) = (*hc, *hc_low);
            let (in_pemb, in_padd, out_hx, out_pk, out_pv) = (*in_pemb, *in_padd, *out_hx, *out_pk, *out_pv);
            let width = hcn.max(1) * (*hidden);
            let (b, hidden, vocab, half, conv_dim, taps) = (*b, *hidden, *vocab, *rope_half, *conv_dim, *taps);
            let max_m = *max_m;
            let (in_cs, in_y, out_rl, out_normed, out_logits) = (*in_cs, *in_y, *out_rl, *out_normed, *out_logits);
            let eps = cfg.rms_eps;
            let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
            let stride = if cfg.attn_output_gate { 2 * hd } else { hd };
            let (qw, kd, qd) = (nh * stride, nkv * hd, nh * hd);
            let group = if nkv > 0 { nh / nkv } else { 1 };
            let inv = cfg.rope_attn_factor() / (hd.max(1) as f32).sqrt();
            let (nkh, dk, nvh, dv) = (cfg.lin_k_heads, cfg.lin_k_dim, cfg.lin_v_heads, cfg.lin_v_dim);
            let vd = nvh * dv;
            let scratch = b.scratch;
            let t = token as usize;
            if t >= cfg.vocab {
                return None;
            }

            // Every full-attention layer sits at the same position: the one the
            // rope table is for.
            let mut pos: Option<usize> = None;
            for (i, l) in layers.iter().enumerate() {
                if let AttnDev::Gqa(_) = l.attn {
                    let c = &cache.layers[i];
                    if c.k.len() != c.len * kd || c.v.len() != c.len * kd {
                        return None;
                    }
                    match pos {
                        None => pos = Some(c.len),
                        Some(p) if p != c.len => return None,
                        _ => {}
                    }
                }
            }

            embed.row_into(t, hidden, &mut pin_in.as_mut_slice()[..hidden]);
            let mut ok = dev::h2d(b.x, pin_in, 0, hidden);
            // Streams start as copies of the embedding.
            for s in 0..hcn {
                ok = ok && dev::h2d(b.hx + (s * hidden * 4) as u64, pin_in, 0, hidden);
            }
            // The n-gram block's embedding depends only on the tokens: look it up
            // now, so its upload is queued with the rest.
            if let (Some(_), Some(st)) = (ple.as_ref(), streams.as_deref()) {
                let at = ple.as_ref().map(|p| p.0).unwrap_or(0);
                let (Some(block), Some(table)) = (mlayers[at].ple.as_ref(), st.table.as_ref()) else { return None };
                let emb = block.embed(table, st.prev, token).ok()?;
                pin_in.as_mut_slice()[in_pemb..in_pemb + hidden].copy_from_slice(&emb);
                ok = ok && dev::h2d(b.pemb, pin_in, in_pemb, hidden);
            }
            if let (Some(p), true) = (pos, half > 0) {
                let rd = 2 * half;
                let tab = &mut pin_in.as_mut_slice()[in_cs..in_cs + rd];
                for i in 0..half {
                    // `math::rope_inplace_yarn`'s own frequencies and angles.
                    let f = match cfg.rope_scaling.as_ref() {
                        Some(y) => y.inv_freq(i, rd, cfg.rope_theta),
                        None => cfg.rope_theta.powf(-2.0 * i as f32 / rd as f32),
                    };
                    let (sin, cos) = (p as f32 * f).sin_cos();
                    tab[i] = cos;
                    tab[half + i] = sin;
                }
                ok &= dev::h2d(b.cs, pin_in, in_cs, rd);
            }
            if !ok {
                return None;
            }

            let dense = |d: &DenseDev, x: u64, out: u64| -> bool {
                let inter = d.inter;
                let u = b.gu + (inter * 4) as u64;
                dev::gemv(d.gate, inter, hidden, x, b.gu, scratch)
                    && dev::gemv(d.up, inter, hidden, x, u, scratch)
                    && dev::silu_mul(b.gu, u, b.h, inter)
                    && dev::gemv(d.down, hidden, inter, b.h, out, scratch)
            };

            // A connection's prepare: the streams, normed per stream, mixed down
            // to the block's input in `normed`; `zero` (the accumulator the
            // block adds into) is cleared. Leaves the inject coefficients at
            // `hm + low`.
            let hc_pre = |c: &HcDev, zero: u64| -> bool {
                let mut ok = true;
                for s in 0..hcn {
                    let o = (s * hidden * 4) as u64;
                    ok = ok && dev::rmsnorm(b.hx + o, b.hn + o, c.norm + o, hidden, 1, hidden, eps);
                }
                ok && dev::gemv(c.down, c.rows, width, b.hn, b.hm, scratch)
                    && dev::hc_mid(b.hm, low, hcn)
                    && dev::gemv(c.up, width, low, b.hm, b.hmix, scratch)
                    && dev::hc_mix(b.hn, b.hmix, b.normed, zero, hcn, hidden)
            };
            let hc_post = || dev::hc_inject(b.hx, b.x, b.hm + (low * 4) as u64, hcn, hidden);

            let hinting = experts.wants_hints();
            let nl = layers.len();
            let mut mk = Marks::new(super::prof_on());
            for i in 0..nl {
                let ld = &layers[i];
                let m_attn = mk.start();
                // The n-gram block: projections on the card, the per-stream gate
                // and dilated conv on the host (one readback), the sum added back.
                if let (Some((at, pk_w, pv_w)), Some(st)) = (ple.as_ref(), streams.as_deref_mut()) {
                    if *at == i {
                        let block = mlayers[i].ple.as_ref()?;
                        if !(dev::gemv(*pk_w, width, hidden, b.pemb, b.pk, scratch)
                            && dev::gemv(*pv_w, hidden, hidden, b.pemb, b.pv, scratch)
                            && dev::d2h(pin_out, out_hx, b.hx, width)
                            && dev::d2h(pin_out, out_pk, b.pk, width)
                            && dev::d2h(pin_out, out_pv, b.pv, hidden)
                            && dev::sync())
                        {
                            return None;
                        }
                        let po = pin_out.as_slice();
                        let add = block.mix(&po[out_pk..out_pk + width], &po[out_pv..out_pv + hidden], &po[out_hx..out_hx + width], &mut st.ple_state);
                        pin_in.as_mut_slice()[in_padd..in_padd + width].copy_from_slice(&add);
                        if !(dev::h2d(b.padd, pin_in, in_padd, width) && dev::axpy(b.hx, b.padd, 1.0, width)) {
                            return None;
                        }
                    }
                }
                let mut ok = match &ld.hyper {
                    Some((ca, _)) => hc_pre(ca, b.x),
                    None => dev::rmsnorm(b.x, b.normed, ld.input_norm, hidden, 1, hidden, eps),
                };
                match &ld.attn {
                    AttnDev::Gqa(g) => {
                        let base = cache.layers[i].len;
                        // The selector: its raw key always; above the exact range,
                        // the query, the block scores and the positions to read.
                        let mut sel: Option<Vec<usize>> = None;
                        if let (Some(ix), Some(sp)) = (g.ix.as_ref(), qspec.as_ref()) {
                            let q_buf = qsa.as_ref()?;
                            let kslot = g.kv_at + 2 * kd;
                            ok = ok
                                && dev::gemv(ix.kp, sp.dim, hidden, b.normed, q_buf.q, scratch)
                                && dev::d2h(pin_out, kslot, q_buf.q, sp.dim);
                            if ok && base + 1 > sp.bound() {
                                let qn = sp.heads * sp.dim;
                                if !(dev::gemv(ix.qp, qn, hidden, b.normed, q_buf.q, scratch)
                                    && dev::d2h(pin_out, q_buf.out_q, q_buf.q, qn)
                                    && dev::sync())
                                {
                                    return None;
                                }
                                let c = &mut cache.layers[i];
                                let raw = pin_out.as_slice()[kslot..kslot + sp.dim].to_vec();
                                crate::blocks::qsa::push_key(sp, &ix.k_norm, &mut c.qsa, &raw, base);
                                pushed[i] = true;
                                // The device copy of the pooled blocks, brought level.
                                let nb = c.qsa.n_blocks(sp.dim);
                                if ix.dev_epoch.get() != c.epoch || ix.dev_n.get() > nb {
                                    ix.dev_n.set(0);
                                    ix.dev_epoch.set(c.epoch);
                                }
                                let dev_n = ix.dev_n.get();
                                if nb > ix.cap_blocks || nb > q_buf.cap_blocks {
                                    return None;
                                }
                                if nb > dev_n {
                                    let src = &c.qsa.blocks[dev_n * sp.dim..nb * sp.dim];
                                    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
                                    if !crate::gpu::copy_in(ix.blocks + (dev_n * sp.dim * 4) as u64, bytes) {
                                        return None;
                                    }
                                    ix.dev_n.set(nb);
                                }
                                let mut q = pin_out.as_slice()[q_buf.out_q..q_buf.out_q + qn].to_vec();
                                crate::blocks::qsa::prep_query(sp, &ix.q_norm, &mut q, base);
                                pin_in.as_mut_slice()[q_buf.in_q..q_buf.in_q + qn].copy_from_slice(&q);
                                if !(dev::h2d(q_buf.q, pin_in, q_buf.in_q, qn)
                                    && dev::qsa_scores(q_buf.q, ix.blocks, nb, sp.heads, sp.dim, q_buf.scores)
                                    && dev::d2h(pin_out, q_buf.out_s, q_buf.scores, nb)
                                    && dev::sync())
                                {
                                    return None;
                                }
                                let s = crate::blocks::qsa::pick(sp, &pin_out.as_slice()[q_buf.out_s..q_buf.out_s + nb], base);
                                if s.len() > q_buf.cap_rows {
                                    return None;
                                }
                                for (j, &t) in s.iter().enumerate() {
                                    pin_in.as_mut_slice()[q_buf.in_idx + j] = f32::from_bits(t as u32);
                                }
                                if !dev::h2d(q_buf.idx, pin_in, q_buf.in_idx, s.len()) {
                                    return None;
                                }
                                sel = Some(s);
                            }
                        }
                        let c = &cache.layers[i];
                        ok = ok
                            && dev::gemv(g.q, qw, hidden, b.normed, b.q, scratch)
                            && g.q_b.map_or(true, |bb| dev::bias(b.q, bb, qw))
                            && dev::gemv(g.k, kd, hidden, b.normed, b.k, scratch)
                            && g.k_b.map_or(true, |bb| dev::bias(b.k, bb, kd))
                            && dev::gemv(g.v, kd, hidden, b.normed, b.v, scratch)
                            && g.v_b.map_or(true, |bb| dev::bias(b.v, bb, kd));
                        ok = ok
                            && match g.q_norm {
                                Some((w, true)) => dev::rmsnorm(b.q, b.q, w, hd, nh, stride, eps),
                                Some((w, false)) => dev::rmsnorm(b.q, b.q, w, qd, 1, qd, eps),
                                None => true,
                            }
                            && match g.k_norm {
                                Some((w, true)) => dev::rmsnorm(b.k, b.k, w, hd, nkv, hd, eps),
                                Some((w, false)) => dev::rmsnorm(b.k, b.k, w, kd, 1, kd, eps),
                                None => true,
                            };
                        if half > 0 {
                            ok = ok && dev::rope(b.q, nh, stride, b.cs, half) && dev::rope(b.k, nkv, hd, b.cs, half);
                        }
                        if !ok {
                            return None;
                        }
                        // The mirror is at the cache's own width (8 bits at a
                        // 128k plan): rebuilt from the host's bytes when stale,
                        // the new row stored on the card.
                        let kv = crate::gpu::kv_decode_append(
                            g.key, c.epoch, nkv, hd, base, b.k, b.v, &c.k, &c.v, c.stable,
                        )?;
                        // 8-bit keys are stored Hadamard-rotated per 32 dims; the
                        // query is rotated to match (`attn::cache::hadamard32`).
                        if kv.width == crate::attn::KvWidth::I8 && !dev::rotq(b.q, nh, stride, hd) {
                            return None;
                        }
                        // Past the selector's exact range: the selected rows,
                        // gathered from the mirror at its own width, are the view.
                        let view = match (&sel, qsa.as_ref()) {
                            (Some(s), Some(qb)) => {
                                use crate::attn::KvWidth;
                                if !matches!(kv.width, KvWidth::F32 | KvWidth::F16 | KvWidth::BF16 | KvWidth::I8) {
                                    return None;
                                }
                                let row = kd * kv.width.bytes();
                                let srow = kd / 32 * 2;
                                let mut g_ok = dev::gather_rows(kv.k, qb.k, qb.idx, s.len(), row)
                                    && dev::gather_rows(kv.v, qb.v, qb.idx, s.len(), row);
                                if kv.width == KvWidth::I8 {
                                    g_ok = g_ok
                                        && dev::gather_rows(kv.ks, qb.ks, qb.idx, s.len(), srow)
                                        && dev::gather_rows(kv.vs, qb.vs, qb.idx, s.len(), srow);
                                }
                                if !g_ok {
                                    return None;
                                }
                                crate::gpu::DevKvView { k: qb.k, v: qb.v, ks: qb.ks, vs: qb.vs, width: kv.width, len: s.len() }
                            }
                            _ => kv,
                        };
                        ok = dev::attn(b.q, &view, nkv, group, hd, stride, inv, cfg.attn_output_gate, b.att)
                            && dev::d2h(pin_out, g.kv_at, b.k, kd)
                            && dev::d2h(pin_out, g.kv_at + kd, b.v, kd)
                            && dev::gemv(g.o, hidden, qd, b.att, b.y, scratch)
                            && dev::axpy(b.x, b.y, 1.0, hidden);
                    }
                    AttnDev::Gdn(g) => {
                        // The split step needs 8 key slices of at most 32 rows.
                        let split = super::r2() && dk % 8 == 0 && dk / 8 <= 32 && dk <= 256;
                        let m = mk.start();
                        ok = ok
                            && match g.qz.filter(|_| super::r2() && b.z == b.mixed + (conv_dim * 4) as u64) {
                                Some((qa, sa, n, grp)) => {
                                    FAST[1].fetch_add(1, Relaxed);
                                    dev::q4_grouped(qa, sa, n, vd, hidden, grp, b.normed, b.mixed)
                                }
                                None => {
                                    dev::gemv(g.in_qkv, conv_dim, hidden, b.normed, b.mixed, scratch)
                                        && dev::gemv(g.in_z, vd, hidden, b.normed, b.z, scratch)
                                }
                            };
                        // bf16 gates are folded into the split step; anything else
                        // is projected here.
                        let ba = match (g.in_b, g.in_a) {
                            (DevW::Bf16(wb), DevW::Bf16(wa)) if split => dev::GdnBa::Weights { wb, wa, xn: b.normed },
                            _ => {
                                ok = ok
                                    && dev::gemv(g.in_b, nvh, hidden, b.normed, b.b, scratch)
                                    && dev::gemv(g.in_a, nvh, hidden, b.normed, b.a, scratch);
                                dev::GdnBa::Vectors { b: b.b, a: b.a }
                            }
                        };
                        mk.stop(CAT_GDN_PROJ, m);
                        let m = mk.start();
                        ok = ok && dev::gdn_conv(b.mixed, g.hist, g.conv_w, conv_dim, taps);
                        mk.stop(CAT_GDN_CONV, m);
                        let m = mk.start();
                        ok = ok
                            && if split {
                                FAST[2].fetch_add(1, Relaxed);
                                dev::gdn_step2(b.mixed, ba, hidden, g.a_log, g.dt_bias, g.state, b.gdn, nkh, dk, nvh, dv)
                                    && dev::gated_norm_ex(b.gdn, b.z, g.norm, nvh, dv, eps, cfg.lin_gate_sigmoid)
                            } else {
                                dev::gdn_step_ex(
                                    b.mixed, b.z, b.b, b.a, g.a_log, g.dt_bias, g.norm, g.state, b.gdn, nkh, dk,
                                    nvh, dv, eps, cfg.lin_gate_sigmoid, false,
                                )
                            };
                        mk.stop(CAT_GDN_STEP, m);
                        let m = mk.start();
                        ok = ok
                            && dev::gemv(g.out, hidden, vd, b.gdn, b.y, scratch)
                            && dev::axpy(b.x, b.y, 1.0, hidden);
                        mk.stop(CAT_GDN_OUT, m);
                    }
                }
                if ok && ld.hyper.is_some() {
                    ok = hc_post();
                }
                if !ok {
                    return None;
                }
                mk.stop(if matches!(ld.attn, AttnDev::Gdn(_)) { CAT_GDN } else { CAT_GQA }, m_attn);
                let m_mlp = mk.start();

                // The router lookahead: layer i+1's router on this residual,
                // normalized the way layer i+1 will normalize it.
                let hint_next = if hinting && i + 1 < nl {
                    match (&mlayers[i + 1].mlp, &layers[i + 1].mlp) {
                        (Mlp::Moe(pn), MlpDev::Moe { router, .. }) => Some((pn, *router)),
                        _ => None,
                    }
                } else {
                    None
                };
                let e_here = match &mlayers[i].mlp {
                    Mlp::Moe(p) => p.n_experts,
                    _ => 0,
                };

                // Two layers ahead (`WEAVER_HINT_AHEAD=2`): layer i+2's router on
                // the same residual, so its reads can start at this layer's
                // `begin_layer` instead of the next one's.
                let hint_next2 = match (hint_next, super::hint_ahead() >= 2 && i + 2 < nl) {
                    (Some((pn, _)), true) => match (&mlayers[i + 2].mlp, &layers[i + 2].mlp) {
                        (Mlp::Moe(p2), MlpDev::Moe { router, .. }) => Some((p2, *router, e_here + pn.n_experts)),
                        _ => None,
                    },
                    _ => None,
                };
                // The routers ahead read the plain residual normed as their own
                // layer will norm it; with streams there is no plain residual,
                // so they read this layer's MoE input (as Inkling's step does).
                let ahead = |src: u64, renorm: bool| -> bool {
                    let mut ok = true;
                    if let Some((pn, r2)) = hint_next {
                        let rl2 = b.rl + (e_here * 4) as u64;
                        let x = if renorm { b.tmp } else { src };
                        ok = ok
                            && (!renorm || dev::rmsnorm(src, b.tmp, layers[i + 1].post_norm, hidden, 1, hidden, eps))
                            && dev::gemv(DevW::F32(r2), pn.n_experts, hidden, x, rl2, scratch)
                            && dev::d2h(pin_out, out_rl + e_here, rl2, pn.n_experts);
                    }
                    if let Some((p2, r3, at)) = hint_next2 {
                        let rl3 = b.rl + (at * 4) as u64;
                        let x = if renorm { b.tmp } else { src };
                        ok = ok
                            && (!renorm || dev::rmsnorm(src, b.tmp, layers[i + 2].post_norm, hidden, 1, hidden, eps))
                            && dev::gemv(DevW::F32(r3), p2.n_experts, hidden, x, rl3, scratch)
                            && dev::d2h(pin_out, out_rl + at, rl3, p2.n_experts);
                    }
                    ok
                };
                if ld.hyper.is_none() && !ahead(b.x, true) {
                    return None;
                }
                let mut ok = match &ld.hyper {
                    Some((_, cm)) => hc_pre(cm, b.x) && ahead(b.normed, false),
                    None => dev::rmsnorm(b.x, b.normed, ld.post_norm, hidden, 1, hidden, eps),
                };
                match (&ld.mlp, &mlayers[i].mlp) {
                    (MlpDev::Dense(d), _) => {
                        ok = ok && dense(d, b.normed, b.y) && dev::axpy(b.x, b.y, 1.0, hidden);
                        if !ok {
                            return None;
                        }
                        mk.stop(CAT_DENSE, m_mlp);
                        if let Some((pn, _)) = hint_next {
                            // A dense layer has no sync of its own; the hint
                            // pays for one.
                            let t0 = std::time::Instant::now();
                            if !dev::sync() {
                                return None;
                            }
                            SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                            let lg = &pin_out.as_slice()[out_rl..out_rl + pn.n_experts];
                            let r = moe::rank_from_logits(pn, lg);
                            experts.hint_layer(i + 1, &r[..pn.top_k.min(r.len())]);
                        }
                    }
                    (MlpDev::Moe { router, shared, shared_gate }, Mlp::Moe(p)) => {
                        let e = p.n_experts;
                        ok = ok
                            && dev::gemv(DevW::F32(*router), e, hidden, b.normed, b.rl, scratch)
                            && dev::d2h(pin_out, out_rl, b.rl, e)
                            && dev::d2h(pin_out, out_normed, b.normed, hidden);
                        mk.stop(CAT_ROUTER, m_mlp);
                        let t0 = std::time::Instant::now();
                        if !ok || !dev::sync() {
                            return None;
                        }
                        SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                        let t0 = std::time::Instant::now();
                        if let Some((pn, _)) = hint_next {
                            let lg = &pin_out.as_slice()[out_rl + e..out_rl + e + pn.n_experts];
                            let r = moe::rank_from_logits(pn, lg);
                            experts.hint_layer(i + 1, &r[..pn.top_k.min(r.len())]);
                            if let Some((p2, _, at)) = hint_next2 {
                                let lg = &pin_out.as_slice()[out_rl + at..out_rl + at + p2.n_experts];
                                let r = moe::rank_from_logits(p2, lg);
                                experts.hint_layer(i + 2, &r[..p2.top_k.min(r.len())]);
                            }
                            crate::lookahead::add_hint_ns(t0.elapsed().as_nanos() as u64);
                        }
                        let (sel, w) = moe::route_from_logits(p, pin_out.as_slice()[out_rl..out_rl + e].to_vec());
                        // `WEAVER_ROUTE_TRACE=<path>`: one `layer id:weight ...` line
                        // per routed row, for studying router skew (dynamic
                        // top-k). Same format as the `moe_block` hook.
                        if std::env::var("WEAVER_ROUTE_TRACE").is_ok() {
                            static TRACE: std::sync::OnceLock<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> =
                                std::sync::OnceLock::new();
                            let path = std::env::var("WEAVER_ROUTE_TRACE").unwrap();
                            let mut t = TRACE
                                .get_or_init(|| {
                                    let f = std::fs::File::create(&path).expect("create route trace");
                                    std::sync::Mutex::new(std::io::BufWriter::new(f))
                                })
                                .lock()
                                .unwrap();
                            use std::io::Write;
                            write!(t, "{i}").ok();
                            for (k, &ex) in sel.iter().enumerate() {
                                write!(t, " {ex}:{:.6}", w[k]).ok();
                            }
                            writeln!(t).ok();
                        }
                        let mut wanted = sel.clone();
                        wanted.sort_unstable();
                        wanted.dedup();
                        // The experts already on the card go out together in one
                        // grouped launch, with the shared expert when it has the
                        // same shape; the misses follow one at a time as they land.
                        let inter = p.inter;
                        let xn = pin_out.as_slice()[out_normed..out_normed + hidden].to_vec();
                        let wt_of = |ex: u32| -> f32 { sel.iter().zip(&w).filter(|(s, _)| **s == ex).map(|(_, w)| *w).sum() };
                        let mut nfall = 0usize;
                        // A layer wanting more experts than the pager can hold at once
                        // (a tiny cache, or a big staging window) is announced and
                        // consumed a chunk at a time, waiting for each chunk's kernels
                        // before the next chunk's reads may reuse their slots.
                        let room = experts.layer_capacity().unwrap_or(usize::MAX);
                        // Expert deferral (`defer.rs`, opt-in): the previous
                        // layer's late experts, and this layer's, chosen before
                        // `begin_layer` makes everything look resident. Not in
                        // the chunked path, whose slots are reused within the layer.
                        let deferred_in = crate::defer::take(i);
                        // A native source runs the layer's routed experts itself:
                        // one call, its own pools and kernels (`expert::native`).
                        let native_ran = experts
                            .moe_dev(i, &sel, &w, b.normed, b.y, 1)
                            .map(|done| done && dev::axpy(b.x, b.y, 1.0, hidden));
                        // Deferral moves a layer's experts into the next layer;
                        // a stream model injects each layer's output first.
                        let (late_ids, late_w) = if wanted.len() > room || hcn > 0 || native_ran.is_some() {
                            (Vec::new(), Vec::new())
                        } else {
                            moe::deferred_of(i, &(sel.clone(), w.clone()), experts)
                        };
                        let shared_in = if let Some(done) = native_ran {
                            ok = ok && done;
                            false
                        } else if wanted.len() > room {
                            if room == 0 {
                                return None;
                            }
                            for chunk in wanted.chunks(room) {
                                experts.begin_layer(i, chunk);
                                let mut rem = chunk.to_vec();
                                while let Some(ex) = experts.next_ready(i, &mut rem) {
                                    let ew = experts.expert(i, ex as usize);
                                    if !expert_one(ew, wt_of(ex), inter, hidden, b, pin_in, in_y, &mut nfall, &xn, &mut mk) {
                                        return None;
                                    }
                                }
                                if !dev::sync() {
                                    return None;
                                }
                            }
                            false
                        } else {
                            // A second card's experts go first, queued at once, so
                            // both cards compute together (`gpu::peer_moe`); card 0
                            // then runs the rest as before and adds the peer's sum at
                            // the end. Deferred experts stay deferred.
                            let peer: Vec<(u32, [u64; 6], usize)> = {
                                let cand: Vec<u32> = wanted.iter().copied().filter(|e| !late_ids.contains(e)).collect();
                                experts.peer_take(i, &cand)
                            };
                            if let Some(&(_, _, pg)) = peer.first() {
                                let tab: Vec<[u64; 6]> = peer.iter().map(|p| p.1).collect();
                                let pw: Vec<f32> = peer.iter().map(|p| wt_of(p.0)).collect();
                                if !crate::gpu::peer_moe(b.normed, &tab, &pw, hidden, inter, pg) {
                                    return None;
                                }
                            }
                            let wanted: Vec<u32> = wanted.iter().copied().filter(|e| !peer.iter().any(|p| p.0 == *e)).collect();
                        let resident: Vec<bool> =
                                wanted.iter().map(|&e| experts.is_resident(i, e as usize) == Some(true)).collect();
                            // CPU experts (on by default; `WEAVER_CPU_EXPERTS=0`): what the RAM tier holds is
                            // computed on the CPU, not promoted to the card.
                            let host_ids: Vec<u32> = if crate::cpu_experts::enabled() {
                                experts.begin_layer_host(i, &wanted)
                            } else {
                                experts.begin_layer(i, &wanted);
                                Vec::new()
                            };
                            let mut ents: Vec<[u64; 6]> = Vec::with_capacity(max_m);
                            let mut ent_w: Vec<f32> = Vec::with_capacity(max_m);
                            let mut grp = 0usize;
                            let mut late: Vec<u32> = Vec::new();
                            let groupable = super::r2() && hidden % 32 == 0 && inter % 32 == 0;
                            for (j, &ex) in wanted.iter().enumerate() {
                                // Served on the CPU below, whatever it looked like
                                // before `begin_layer_host` (a background promotion
                                // can evict a resident expert later in this list).
                                if host_ids.contains(&ex) {
                                    continue;
                                }
                                if !resident[j] {
                                    // A deferred miss is read now, computed one layer late.
                                    if !late_ids.contains(&ex) {
                                        late.push(ex);
                                    }
                                    continue;
                                }
                                let ew = experts.expert(i, ex as usize);
                                if let ExpertWeights::Q4(qw) = &ew {
                                    if let (
                                        Q4Mat::Dev { q: gq, s: gs },
                                        Q4Mat::Dev { q: uq, s: us },
                                        Q4Mat::Dev { q: dq, s: ds },
                                    ) = (&qw.gate, &qw.up, &qw.down)
                                    {
                                        let g0 = qw.layout.group;
                                        if groupable
                                            && (qw.layout.hidden, qw.layout.inter) == (hidden, inter)
                                            && g0 % 32 == 0
                                            && (grp == 0 || grp == g0)
                                            && ents.len() + 1 < max_m
                                        {
                                            grp = g0;
                                            ents.push([*gq, *gs, *uq, *us, *dq, *ds]);
                                            ent_w.push(wt_of(ex));
                                            continue;
                                        }
                                    }
                                }
                                if !expert_one(ew, wt_of(ex), inter, hidden, b, pin_in, in_y, &mut nfall, &xn, &mut mk) {
                                    return None;
                                }
                            }
                            // The shared expert joins the group when it is 4-bit on the
                            // card with the routed experts' shape and group.
                            let shared_in = match shared {
                                Some(DenseDev {
                                    gate: DevW::Q4 { q: gq, s: gs, group: sg, perm: 0 },
                                    up: DevW::Q4 { q: uq, s: us, group: ug, perm: 0 },
                                    down: DevW::Q4 { q: dq, s: ds, group: dg, perm: 0 },
                                    inter: si,
                                }) if !ents.is_empty() && *si == inter && *sg == grp && *ug == grp && *dg == grp => {
                                    ents.push([*gq, *gs, *uq, *us, *dq, *ds]);
                                    ent_w.push(1.0);
                                    true
                                }
                                _ => false,
                            };
                            if !ents.is_empty() {
                                FAST[0].fetch_add(1, Relaxed);
                                let m_ex = mk.start();
                                let m = ents.len();
                                for (e, en) in ents.iter().enumerate() {
                                    pin_ptr.put_u64(2 * e, en[0]);
                                    pin_ptr.put_u64(2 * e + 1, en[2]);
                                    pin_ptr.put_u64(2 * m + 2 * e, en[1]);
                                    pin_ptr.put_u64(2 * m + 2 * e + 1, en[3]);
                                    pin_ptr.put_u64(4 * m + e, en[4]);
                                    pin_ptr.put_u64(5 * m + e, en[5]);
                                }
                                let wofs = 12 * max_m;
                                pin_ptr.as_mut_slice()[wofs..wofs + m].copy_from_slice(&ent_w);
                                let c_last = match (shared_in, shared_gate) {
                                    (true, Some(gv)) => {
                                        ok = ok && dev::gemv(DevW::F32(*gv), 1, hidden, b.normed, b.c, scratch);
                                        Some(b.c)
                                    }
                                    _ => None,
                                };
                                ok = ok
                                    && dev::h2d_raw(b.ptrs, pin_ptr, 0, 12 * m)
                                    && dev::h2d(b.wts, pin_ptr, wofs, m)
                                    && dev::q4_grouped(b.ptrs, b.ptrs + (16 * m) as u64, 2 * m, inter, hidden, grp, b.normed, b.gu)
                                    && dev::silu_mul_pairs(b.gu, b.h, m, inter)
                                    && dev::q4_grouped_x(
                                        b.ptrs + (32 * m) as u64,
                                        b.ptrs + (40 * m) as u64,
                                        m,
                                        hidden,
                                        inter,
                                        grp,
                                        b.h,
                                        b.ys,
                                    )
                                    && dev::wsum(b.x, b.ys, b.wts, m, hidden, c_last);
                                mk.stop(CAT_EXPERT, m_ex);
                                if !ok {
                                    return None;
                                }
                            }
                            // The host-served experts, while the card runs the
                            // grouped launch: one summed row, added in one axpy.
                            let cpu: Vec<u32> = host_ids.iter().copied().filter(|e| !late_ids.contains(e)).collect();
                            if !cpu.is_empty() {
                                let tc = std::time::Instant::now();
                                let src: &dyn ExpertSource = &*experts;
                                let mut blobs: Vec<(&[u8], f32)> = Vec::with_capacity(cpu.len());
                                let mut lay = None;
                                for &ex in &cpu {
                                    let (bl, l) = src.host_blob(i, ex)?;
                                    if (l.hidden, l.inter) != (hidden, inter) {
                                        return None;
                                    }
                                    lay = Some(l);
                                    blobs.push((bl, wt_of(ex)));
                                }
                                let mut y = vec![0.0f32; hidden];
                                crate::cpu_experts::mlp_sum(crate::cpu_experts::pool(), &blobs, &lay?, &xn, &mut y);
                                crate::cpu_experts::note(cpu.len(), tc.elapsed().as_nanos() as u64);
                                if !fallback(y, pin_in, in_y, &mut nfall, b, 1.0, hidden) {
                                    return None;
                                }
                            }
                            let mut remaining = late;
                            loop {
                                let Some(ex) = experts.next_ready(i, &mut remaining) else { break };
                                let ew = experts.expert(i, ex as usize);
                                if !expert_one(ew, wt_of(ex), inter, hidden, b, pin_in, in_y, &mut nfall, &xn, &mut mk) {
                                    return None;
                                }
                            }
                            if !peer.is_empty() && !crate::gpu::peer_join(b.x, hidden) {
                                return None;
                            }
                            shared_in
                        };
                        PAGER_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                        if let (false, Some(s)) = (shared_in, shared) {
                            let m_sh = mk.start();
                            ok = dense(s, b.normed, b.y)
                                && match shared_gate {
                                    Some(gv) => {
                                        dev::gemv(DevW::F32(*gv), 1, hidden, b.normed, b.c, scratch)
                                            && dev::sig_axpy(b.x, b.y, b.c, hidden)
                                    }
                                    None => dev::axpy(b.x, b.y, 1.0, hidden),
                                };
                            mk.stop(CAT_SHARED, m_sh);
                        }
                        if let Some(d) = deferred_in {
                            ok = ok && late_experts(&d, experts, b, hidden, inter, pin_in, in_y, &mut nfall);
                        }
                        if ok && !late_ids.is_empty() {
                            // This layer's input row, kept on the card for the
                            // next layer (same stream, so the late experts queued
                            // above read the old row before this overwrites it).
                            let Some(row) = crate::defer::dev_row(hidden) else { return None };
                            ok = dev::copy(row, b.normed, hidden);
                            crate::defer::push(crate::defer::Pending {
                                layer: i,
                                ids: late_ids,
                                w: late_w,
                                x: pin_out.as_slice()[out_normed..out_normed + hidden].to_vec(),
                                dev_x: row,
                            });
                        }
                    }
                    _ => return None,
                }
                if ok && ld.hyper.is_some() {
                    ok = hc_post();
                }
                if !ok {
                    return None;
                }
            }

            let m_head = mk.start();
            let ok = match out_hc.as_ref() {
                Some(c) => hc_pre(c, 0),
                None => dev::rmsnorm(b.x, b.normed, *final_norm, hidden, 1, hidden, eps),
            } && dev::gemv(*head, vocab, hidden, b.normed, b.logits, scratch);
            mk.stop(CAT_HEAD, m_head);
            let ok = ok && dev::d2h(pin_out, out_logits, b.logits, vocab);
            let t0 = std::time::Instant::now();
            if !ok || !dev::sync() {
                return None;
            }
            SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            mk.flush();

            // The new K/V rows go home: the host cache is the record.
            let out = pin_out.as_slice();
            for (i, l) in layers.iter().enumerate() {
                if let AttnDev::Gqa(g) = &l.attn {
                    let c = &mut cache.layers[i];
                    let krow = &out[g.kv_at..g.kv_at + kd];
                    if c.k.width() == crate::attn::KvWidth::I8 {
                        // Stored the way the card stored it: rotated, then
                        // quantized — the same bits (see `kv_decode_append`).
                        let mut kr = krow.to_vec();
                        crate::attn::rotate_k_i8(&mut kr);
                        c.k.extend_f32(&kr);
                    } else {
                        c.k.extend_f32(krow);
                    }
                    c.v.extend_f32(&out[g.kv_at + kd..g.kv_at + 2 * kd]);
                    if let (Some(ix), Some(sp), false) = (g.ix.as_ref(), qspec.as_ref(), pushed[i]) {
                        let raw = &out[g.kv_at + 2 * kd..g.kv_at + 2 * kd + sp.dim];
                        crate::blocks::qsa::push_key(sp, &ix.k_norm, &mut c.qsa, raw, c.len);
                    }
                    c.len += 1;
                    // The mirror holds exactly these positions now.
                    c.stable = c.len;
                }
            }
            Some(out[out_logits..out_logits + vocab].to_vec())
        }

        /// The device's recurrent state back into the host cache.
        pub(super) fn download_states(&self, cache: &mut KvCache) -> bool {
            if !dev::sync() {
                return false;
            }
            let (hist_want, st_want) = self.gdn_sizes();
            for (i, l) in self.layers.iter().enumerate() {
                let AttnDev::Gdn(g) = &l.attn else { continue };
                let c = &mut cache.layers[i];
                c.conv.resize(hist_want, 0.0);
                c.state.resize(st_want, 0.0);
                let conv = unsafe { std::slice::from_raw_parts_mut(c.conv.as_mut_ptr() as *mut u8, hist_want * 4) };
                let st = unsafe { std::slice::from_raw_parts_mut(c.state.as_mut_ptr() as *mut u8, st_want * 4) };
                if (hist_want > 0 && !crate::gpu::copy_out(conv, g.hist)) || !crate::gpu::copy_out(st, g.state) {
                    return false;
                }
            }
            true
        }
    }
}
