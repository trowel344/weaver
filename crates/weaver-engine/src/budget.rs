//! What the KV cache will cost, before it is allocated.
//!
//! The KV cache is the only thing in this engine that scales with context, so
//! it is the only thing that can be the thing that does not fit. Its size is
//! fixed by the model's geometry — not by the context that was asked for — so
//! the engine can know the number before it allocates anything, and refuse a
//! configuration that cannot be satisfied.
//!
//! The refusal is the point. The OOM killer takes the *process*, not the
//! allocation, so a 32k prefill on the 30B dies half-way through with the
//! cache half-built and no message. A refusal is a sentence with numbers in
//! it:
//!
//! ```text
//! KV cache does not fit: 6.00 GiB needed, 5.85 GiB available.
//! ...
//! ```
//!
//! **Config-driven, always.** The cost is computed from [`ArchConfig`] alone:
//! the layer schedule, the head geometry, the attention kind. There is no
//! `if model_name == ...` anywhere in this module, so a model nobody has seen
//! gets a correct number for free. The three attention kinds are three
//! different *shapes*, not three different models:
//!
//! * **GQA** — per full-attention layer, K and V are each
//!   `n_kv_heads * head_dim` elements per token.
//! * **MLA** — the cache holds the *expanded* latent, because that is what
//!   `attn::mla` stores: `n_heads * qk_nope` of key, `n_heads * v_head` of
//!   value, and one `qk_rope` key shared by every head.
//! * **GatedDeltaNet** — a fixed-size recurrent state and a fixed conv
//!   history. It does not grow with the context, so it is not in the per-token
//!   figure; it is reported separately, as the fixed cost it is.
//!
//! The two directions matter equally, and both are exact:
//!
//! * forward — [`check`] answers "does this configuration fit?", and returns
//!   the numbers if it does not;
//! * inverse — [`KvGeometry::max_ctx`] answers "what context fits in this
//!   many bytes?", which is the question a user actually has.
//!
//! This module computes and checks. It does not allocate, and it does not
//! change how the cache is allocated.

use std::fmt;

use crate::cfg::{ArchConfig, AttnKind, LayerKind};

/// Bytes per element of the KV cache.
///
/// The engine's own type ([`crate::attn::KvWidth`]) is the one that matters:
/// `f32` is 4 bytes, `f16` has 10 mantissa bits and `bf16` has 7 plus the
/// exponent range of `f32` -- and `f16` is what every KV-cache implementation
/// uses (llama.cpp, vLLM, exllamav2), because the range of `f32` is not the
/// problem for a cache of normalised activations.
///
/// This is a re-export rather than a second enum on purpose: the width is one
/// fact about the cache, and two types for it would be two things to keep in
/// step.
pub use crate::attn::KvWidth as CacheWidth;

/// The cache's shape, in elements, computed from the model's geometry.
///
/// Everything here is a pure function of [`ArchConfig`]. The unit is *f32
/// elements*; multiply by [`CacheWidth::bytes`] for bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    /// Elements stored per token, summed over the full-attention layers.
    /// This is the figure that scales with context.
    pub elements_per_token: u64,
    /// Elements that do *not* scale with context: the GatedDeltaNet recurrent
    /// state and its conv history.
    pub fixed_elements: u64,
    /// Layers with a growing KV cache.
    pub full_layers: usize,
    /// Layers with a fixed-size recurrent state instead.
    pub linear_layers: usize,
}

impl KvGeometry {
    /// The geometry of a checkpoint's cache, from its config alone.
    ///
    /// The per-layer counts are the ones the cache actually stores, so this
    /// agrees with `kvtier::KvShape::of` by construction — the test
    /// `geometry_agrees_with_the_tier_shape` says so rather than assuming it.
    pub fn of(cfg: &ArchConfig) -> Self {
        let mut elements_per_token: u64 = 0;
        let mut fixed_elements: u64 = 0;
        let mut full_layers = 0usize;
        let mut linear_layers = 0usize;

        for i in 0..cfg.n_layers {
            match cfg.layer_kind(i) {
                LayerKind::Linear => {
                    linear_layers += 1;
                    // GatedDeltaNet: a state of `[n_v_heads][k_dim][v_dim]`
                    // and a conv history of `taps-1` frames of
                    // `[2*k_dim + v_dim]`. Neither grows with the context.
                    let state = (cfg.lin_v_heads as u64) * (cfg.lin_k_dim as u64)
                        * (cfg.lin_v_dim as u64);
                    let kd = (cfg.lin_k_heads as u64) * (cfg.lin_k_dim as u64);
                    let vd = (cfg.lin_v_heads as u64) * (cfg.lin_v_dim as u64);
                    let conv = (cfg.lin_conv.saturating_sub(1) as u64) * (2 * kd + vd);
                    fixed_elements += state + conv;
                }
                LayerKind::Full => {
                    full_layers += 1;
                    elements_per_token += match cfg.kind {
                        // The expanded latent: per head the `qk_nope` part of
                        // the key and the whole value, plus one rope key
                        // shared by every head.
                        AttnKind::Mla => {
                            (cfg.n_heads as u64) * (cfg.qk_nope as u64)
                                + (cfg.n_heads as u64) * (cfg.v_head as u64)
                                + (cfg.qk_rope as u64)
                        }
                        // K and V, each `n_kv_heads * head_dim`.
                        AttnKind::Gqa => 2 * (cfg.n_kv_heads as u64) * (cfg.head_dim as u64),
                    };
                }
            }
        }

        Self {
            elements_per_token,
            fixed_elements,
            full_layers,
            linear_layers,
        }
    }

    /// Bytes one token of the whole stack costs.
    pub fn bytes_per_token(&self, width: CacheWidth) -> u64 {
        width.bytes_for(self.elements_per_token)
    }

    /// Bytes that do not scale with the context.
    ///
    /// Always `f32`: the recurrent state is not part of the KV cache that can
    /// be narrowed, so it does not shrink with the width.
    pub fn fixed_bytes(&self) -> u64 {
        self.fixed_elements * 4
    }

    /// Bytes the growing part of the cache costs at `ctx` tokens.
    pub fn kv_bytes(&self, ctx: usize, width: CacheWidth) -> u64 {
        self.bytes_per_token(width) * (ctx as u64)
    }

    /// Bytes the whole cache costs at `ctx` tokens, fixed part included.
    pub fn total_bytes(&self, ctx: usize, width: CacheWidth) -> u64 {
        self.kv_bytes(ctx, width) + self.fixed_bytes()
    }

    /// The largest context whose whole cache fits in `budget` bytes.
    ///
    /// Exact at the boundary: the returned context fits, and one more token
    /// does not. A cache that does not grow at all (no full-attention layer)
    /// fits any context.
    pub fn max_ctx(&self, budget: u64, width: CacheWidth) -> usize {
        let per_token = self.bytes_per_token(width);
        if per_token == 0 {
            return usize::MAX;
        }
        let room = budget.saturating_sub(self.fixed_bytes());
        usize::try_from(room / per_token).unwrap_or(usize::MAX)
    }
}

/// The headroom kept by default: an eighth of what the box says it has free,
/// and never less than 512 MiB.
///
/// "Fits on paper" is not a plan. The expert container's page cache, the
/// reader pool's staging buffers, the desktop's browser and compositor, and
/// the allocator's own fragmentation all land on top of the cache, and none of
/// them is in the number the cache needs. An eighth is a modest allowance for
/// all of it.
pub const DEFAULT_SAFETY_FRACTION: u64 = 8;

/// The floor on the headroom, in bytes: 512 MiB.
pub const MIN_SAFETY_BYTES: u64 = 512 << 20;

/// What the box can give, and what is already spoken for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    /// Bytes the kernel says it can hand out now: `/proc/meminfo`'s
    /// `MemAvailable`. **Already net of this process's resident pages** --
    /// the kernel subtracts what is in use, so the weights this process has
    /// already loaded are not in here and must not be subtracted again.
    pub available_bytes: u64,
    /// Bytes this process has *promised* to allocate at peak and has not
    /// allocated yet, so they are not in `available_bytes` either. The expert
    /// cache is the usual one: it is sized from VRAM, but its staging buffers
    /// are host pages.
    ///
    /// **Not** this process's resident size. That is already subtracted from
    /// `MemAvailable`, and subtracting it again is how the arbiter once
    /// refused a 32k context on a 35B with 5.65 GiB free, reporting "276 MiB
    /// available" for a cache that needed 702 MiB on a box with 5.65 GiB
    /// genuinely free.
    pub pending_bytes: u64,
    /// Headroom left for the allocator's fragmentation and the rest of the box.
    pub safety_bytes: u64,
}

impl Memory {
    /// What the box says it has, with no pending allocation and the default
    /// headroom.
    pub fn from_host() -> Option<Self> {
        let available_bytes = mem_available_bytes()?;
        Some(Self {
            available_bytes,
            pending_bytes: 0,
            safety_bytes: default_safety_bytes(available_bytes),
        })
    }

    /// The bytes left for the KV cache.
    pub fn free_for_kv(&self) -> u64 {
        self.available_bytes
            .saturating_sub(self.pending_bytes)
            .saturating_sub(self.safety_bytes)
    }
}

/// The headroom [`Memory::from_host`] keeps: an eighth of what is free, and
/// never less than [`MIN_SAFETY_BYTES`].
pub fn default_safety_bytes(available_bytes: u64) -> u64 {
    (available_bytes / DEFAULT_SAFETY_FRACTION).max(MIN_SAFETY_BYTES)
}

/// `/proc/meminfo`'s `MemAvailable`, in bytes.
///
/// Hand-written, because this repo takes no crates. `MemAvailable` is the
/// kernel's estimate of what a new allocation can get: it counts the page
/// cache as reclaimable, which is right — the expert container's 15 GiB of
/// file cache is not a reason to refuse a 6 GiB KV cache.
///
/// Inside a memory limit (a container's `--memory`, a systemd `MemoryMax`), the
/// host's figure is not what this process can get: a 6 GiB container on a
/// 15 GiB laptop still sees 10 GiB in `MemAvailable`, and a RAM tier sized
/// from that is killed by the limit. So it is the smaller of the two.
pub fn mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    let host = kb * 1024;
    Some(cgroup_memory().map_or(host, |(_, room)| host.min(room)))
}

/// The tightest cgroup v2 memory limit over this process (its own group and
/// every group above it), and the room left under it: `memory.max` less
/// `memory.current`, with the inactive file cache counted back in, as
/// `MemAvailable` counts it. `None` with no limit, or on cgroup v1.
pub fn cgroup_memory() -> Option<(u64, u64)> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = own.lines().find_map(|l| l.strip_prefix("0::"))?.trim().trim_start_matches('/');
    let root = std::path::Path::new("/sys/fs/cgroup");
    let mut dir = root.join(rel);
    let mut best: Option<(u64, u64)> = None;
    loop {
        if let Some(limit) = cgroup_room(&dir) {
            if best.map_or(true, |b| limit.1 < b.1) {
                best = Some(limit);
            }
        }
        if dir == root || !dir.pop() || !dir.starts_with(root) {
            break;
        }
    }
    best
}

/// `(memory.max, room)` of one cgroup directory, when it has a limit.
fn cgroup_room(dir: &std::path::Path) -> Option<(u64, u64)> {
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
    let max: u64 = read("memory.max")?.trim().parse().ok()?; // "max" means none
    let current: u64 = read("memory.current")?.trim().parse().ok()?;
    let inactive: u64 = read("memory.stat")
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("inactive_file ")).and_then(|v| v.trim().parse().ok()))
        .unwrap_or(0);
    Some((max, max.saturating_sub(current).saturating_add(inactive).min(max)))
}

/// Headroom the host-RAM expert tier always leaves to everything else.
pub const RAM_TIER_HEADROOM: u64 = 3 << 30;

/// [`RAM_TIER_HEADROOM`], or `WEAVER_RAM_HEADROOM_MIB` when set.
///
/// The 3 GiB default protects a shared desktop from the tier. When this
/// process already runs under its own memory limit (a cgroup), that limit is
/// the protection and the headroom is counted twice, so the override is how a
/// caller says "the cap is the guard, spend the rest on experts".
pub fn ram_tier_headroom() -> u64 {
    ram_tier_headroom_from(std::env::var("WEAVER_RAM_HEADROOM_MIB").ok().as_deref())
}

/// [`ram_tier_headroom`] on an explicit value: unset or unparseable keeps the
/// 3 GiB default, so a typo can never turn the guard into zero.
fn ram_tier_headroom_from(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|m| m << 20)
        .unwrap_or(RAM_TIER_HEADROOM)
}

/// Bytes for the host-RAM expert tier from a `WEAVER_RAM_GIB` value (`auto` or
/// GiB), never more than `available - RAM_TIER_HEADROOM`.
///
/// An explicit size used to be taken as given. On 2026-12-01 a 6 GiB tier was
/// allocated with less than that spare and the box thrashed hard enough to
/// freeze before the OOM killer acted, so an explicit request is now a ceiling,
/// not a promise. Returns `(granted, requested)`; they differ when clamped.
pub fn ram_tier_bytes(value: &str, available: u64) -> (u64, u64) {
    ram_tier_bytes_after(value, available, 0)
}

/// Host memory the planned context will still allocate: its whole cache, minus
/// what the cache already holds.
///
/// The tier is sized once, before the first prompt, from `MemAvailable`; the
/// host KV (1 GiB at 100k i8 on the 35B) then grows into the headroom the clamp
/// thought it had (measured 2026-12-01: a 3 GiB headroom bottomed out at 1.8).
pub fn pending_host_bytes(cfg: &ArchConfig, ctx: usize, width: CacheWidth, resident_cache: u64) -> u64 {
    KvGeometry::of(cfg).total_bytes(ctx, width).saturating_sub(resident_cache)
}

/// The largest `auto` host-RAM tier, as a share of the machine's RAM: a
/// quarter. A tier is *spare* memory, and the model's own host state, the
/// container's page cache, the desktop and the allocator all have a claim on
/// the rest. Taking everything above the 3 GiB headroom read as ~5.6 GiB on a
/// 15 GiB laptop, and a 16k Qwen4 chat then peaked at 8.1 GiB of anonymous
/// memory -- most of the box, and the machine thrashed. An explicit
/// `WEAVER_RAM_GIB` is still the user's ceiling, clamped only by what is free.
const AUTO_RAM_TIER_FRACTION: u64 = 4;

/// [`auto_ram_cap`] for a machine of `total` bytes (the pure form, for tests).
fn auto_ram_cap_from(total: u64) -> u64 {
    total / AUTO_RAM_TIER_FRACTION
}

/// The `auto` tier's ceiling from this machine's total RAM, or `u64::MAX` when
/// `/proc/meminfo` cannot be read (the availability clamp still applies).
pub fn auto_ram_cap() -> u64 {
    mem_total_bytes().map(auto_ram_cap_from).unwrap_or(u64::MAX)
}

/// `/proc/meminfo`'s `MemTotal`, in bytes.
pub fn mem_total_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// [`ram_tier_bytes`] with `pending` bytes of known future host allocation taken
/// off what is available first.
pub fn ram_tier_bytes_after(value: &str, available: u64, pending: u64) -> (u64, u64) {
    ram_tier_bytes_capped(value, available, pending, auto_ram_cap())
}

/// [`ram_tier_bytes_after`] with the `auto` share passed in, so a test does not
/// depend on the machine it runs on.
fn ram_tier_bytes_capped(value: &str, available: u64, pending: u64, auto_cap: u64) -> (u64, u64) {
    let auto = value == "auto" || value.is_empty();
    let mut ceiling = available.saturating_sub(pending).saturating_sub(ram_tier_headroom());
    let requested = if auto {
        // `auto` fills what is free, but never more than its share of the box.
        let asked = ceiling;
        ceiling = ceiling.min(auto_cap);
        asked
    } else {
        (value.parse::<f64>().unwrap_or(0.0).max(0.0) * (1u64 << 30) as f64) as u64
    };
    (requested.min(ceiling), requested)
}

/// A configuration that fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPlan {
    /// The context that was asked for.
    pub ctx: usize,
    /// The width that was asked for.
    pub width: CacheWidth,
    /// Bytes per token, over the whole stack.
    pub bytes_per_token: u64,
    /// Bytes of the growing part of the cache.
    pub kv_bytes: u64,
    /// Bytes of the fixed part (GatedDeltaNet state).
    pub fixed_bytes: u64,
    /// Bytes of the whole cache.
    pub total_bytes: u64,
    /// Bytes that were available for it.
    pub free_bytes: u64,
    /// The largest context that would fit at this width, which is at least
    /// `ctx`.
    pub max_ctx: usize,
}

/// What one width would do with the same budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidthFit {
    pub width: CacheWidth,
    pub bytes_per_token: u64,
    /// The largest context that fits at this width.
    pub max_ctx: usize,
    /// Whether the requested context fits at this width.
    pub fits: bool,
}

/// A configuration that does not fit, with the numbers that say why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetError {
    /// The context that was asked for.
    pub ctx: usize,
    /// The width that was asked for.
    pub width: CacheWidth,
    /// The geometry the numbers came from.
    pub geometry: KvGeometry,
    /// The memory the numbers were compared against.
    pub memory: Memory,
    /// Bytes the cache needs.
    pub needed_bytes: u64,
    /// Bytes that were available for it.
    pub available_bytes: u64,
    /// What every width would have done.
    pub fits: Vec<WidthFit>,
}

impl BudgetError {
    /// The largest context that fits at the width that was asked for.
    pub fn max_ctx(&self) -> usize {
        self.geometry.max_ctx(self.available_bytes, self.width)
    }

    /// The widest width at which the requested context fits, if any.
    pub fn width_that_fits(&self) -> Option<CacheWidth> {
        self.fits
            .iter()
            .find(|f| f.fits)
            .map(|f| f.width)
    }
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "KV cache does not fit: {} needed, {} available.",
            human_bytes(self.needed_bytes),
            human_bytes(self.available_bytes)
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "  per token:   {} ({} B) over {} full-attention layers",
            human_bytes(self.geometry.bytes_per_token(self.width)),
            self.geometry.bytes_per_token(self.width),
            self.geometry.full_layers
        )?;
        writeln!(
            f,
            "  needed:      {} for {} tokens at {}",
            human_bytes(self.needed_bytes),
            self.ctx,
            self.width.name()
        )?;
        write!(
            f,
            "  available:   {} for the KV cache ({} free",
            human_bytes(self.available_bytes),
            human_bytes(self.memory.available_bytes)
        )?;
        if self.memory.pending_bytes > 0 {
            write!(f, " - {} pending", human_bytes(self.memory.pending_bytes))?;
        }
        if self.memory.safety_bytes > 0 {
            write!(f, " - {} headroom", human_bytes(self.memory.safety_bytes))?;
        }
        writeln!(f, ")")?;
        writeln!(
            f,
            "  fixed:       {} of GatedDeltaNet state and conv history",
            human_bytes(self.geometry.fixed_bytes())
        )?;
        writeln!(f)?;

        for fit in &self.fits {
            let mark = if fit.fits { " - fits" } else { "" };
            writeln!(
                f,
                "  at {:<4}: {} per token, {} context{}",
                fit.width.name(),
                human_bytes(fit.bytes_per_token),
                fit.max_ctx,
                mark
            )?;
        }

        let mut fixes: Vec<String> = Vec::new();
        if let Some(w) = self.width_that_fits() {
            fixes.push(format!("use a {} KV cache", w.name()));
        }
        let max = self.max_ctx();
        // "reduce the context to 0 tokens" is not advice. When the largest
        // context that fits is zero, the problem is not the context: the box
        // has no room for the cache at all, and the fix is memory, not
        // tokens.
        if max == 0 {
            fixes.push(
                "the box has no room for the cache at any width -- free memory, \
                 or a smaller dense half"
                    .to_string(),
            );
        } else if max < self.ctx {
            fixes.push(format!("reduce the context to {} tokens", max));
        }
        if fixes.is_empty() {
            writeln!(
                f,
                "  fix: nothing at this width fits; the smallest cache is {}.",
                human_bytes(self.available_bytes)
            )?;
        } else {
            writeln!(f, "  fix: {}.", fixes.join("; "))?;
        }
        Ok(())
    }
}

impl std::error::Error for BudgetError {}

/// Check a configuration against the memory available.
///
/// Returns the plan when it fits, and the numbers when it does not. The check
/// is pure: it reads no file and allocates nothing, so an engine can call it
/// before it touches the cache.
pub fn check(
    cfg: &ArchConfig,
    ctx: usize,
    width: CacheWidth,
    mem: &Memory,
) -> Result<KvPlan, BudgetError> {
    check_geometry(KvGeometry::of(cfg), ctx, width, mem)
}

/// [`check`], on a geometry that has already been computed.
pub fn check_geometry(
    geometry: KvGeometry,
    ctx: usize,
    width: CacheWidth,
    mem: &Memory,
) -> Result<KvPlan, BudgetError> {
    let free = mem.free_for_kv();
    let needed = geometry.total_bytes(ctx, width);
    let fits = CacheWidth::WIDEST_FIRST
        .iter()
        .map(|w| {
            let max_ctx = geometry.max_ctx(free, *w);
            WidthFit {
                width: *w,
                bytes_per_token: geometry.bytes_per_token(*w),
                max_ctx,
                fits: max_ctx >= ctx,
            }
        })
        .collect();

    if needed <= free {
        return Ok(KvPlan {
            ctx,
            width,
            bytes_per_token: geometry.bytes_per_token(width),
            kv_bytes: geometry.kv_bytes(ctx, width),
            fixed_bytes: geometry.fixed_bytes(),
            total_bytes: needed,
            free_bytes: free,
            max_ctx: geometry.max_ctx(free, width),
        });
    }

    Err(BudgetError {
        ctx,
        width,
        geometry,
        memory: *mem,
        needed_bytes: needed,
        available_bytes: free,
        fits,
    })
}

/// The largest context whose cache fits in `budget` bytes, at `width`.
///
/// This is the inverse of the cost, and the direction a user asks about:
/// "how much context can I have?" The answer is exact at the boundary — the
/// returned context fits in `budget`, and one more token does not.
pub fn ctx_that_fits(cfg: &ArchConfig, budget_bytes: u64, width: CacheWidth) -> usize {
    KvGeometry::of(cfg).max_ctx(budget_bytes, width)
}

/// The widest cache width at which `ctx` fits in `mem`, if any.
///
/// `f32` first, then `f16`, then `bf16`: the widest that fits is the most
/// accurate one, and `f16` is preferred over `bf16` because it has three more
/// mantissa bits for the same size.
pub fn width_that_fits(cfg: &ArchConfig, ctx: usize, mem: &Memory) -> Option<CacheWidth> {
    let geometry = KvGeometry::of(cfg);
    let free = mem.free_for_kv();
    CacheWidth::WIDEST_FIRST
        .iter()
        .copied()
        .find(|w| geometry.total_bytes(ctx, *w) <= free)
}

/// The width to use for a cache of `ctx` tokens, chosen from the memory the
/// box actually has.
///
/// The widest width that fits is chosen: `f32` is the most accurate, and
/// there is no reason to give up accuracy for a context the box could not
/// hold anyway. When nothing fits, the error says what would fit — the
/// largest context at each width — because "it does not fit" is not an
/// answer a user can act on.
pub fn choose_width(cfg: &ArchConfig, ctx: usize) -> Result<CacheWidth, BudgetError> {
    let mem = Memory::from_host().unwrap_or_else(|| Memory {
        available_bytes: 0,
        pending_bytes: 0,
        safety_bytes: 0,
    });
    choose_width_with(cfg, ctx, &mem)
}

/// The width named by `WEAVER_KV_WIDTH`, if it is set and valid.
///
/// An override, because the automatic choice is right *on this box, today* and
/// a user with a different one — or who wants to see what the wider cache
/// would cost — needs to be able to ask for it. An invalid name is ignored
/// rather than fatal: a typo in a flag should not stop a run.
pub fn width_from_env() -> Option<CacheWidth> {
    let v = std::env::var("WEAVER_KV_WIDTH").ok()?;
    match v.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" | "wide" => Some(CacheWidth::F32),
        "f16" | "float16" | "half" => Some(CacheWidth::F16),
        "bf16" | "bfloat16" => Some(CacheWidth::BF16),
        "i8" | "int8" | "q8" | "8bit" => Some(CacheWidth::I8),
        "i4" | "int4" | "4bit" => Some(CacheWidth::I4),
        "k8v4" => Some(CacheWidth::K8V4),
        _ => None,
    }
}

/// The width to use, against a memory reading the caller supplies.
///
/// `mem.pending_bytes` is what this process has already taken and the cache
/// does not own — the dense half, mostly. `MemAvailable` is the kernel's
/// estimate of what a *new* allocation can get, and it does not know that the
/// weights are already resident, so the arbiter has to be told.
pub fn choose_width_with(
    cfg: &ArchConfig,
    ctx: usize,
    mem: &Memory,
) -> Result<CacheWidth, BudgetError> {
    let geometry = KvGeometry::of(cfg);
    for width in CacheWidth::WIDEST_FIRST {
        let needed = geometry.total_bytes(ctx, width);
        if needed <= mem.free_for_kv() {
            return Ok(width);
        }
    }
    // Nothing fits. Report against the narrowest width, because that is the
    // one with the best chance, and its `max_ctx` is the number that answers
    // "how much context can I have?"
    let width = *CacheWidth::WIDEST_FIRST.last().unwrap();
    let needed = geometry.total_bytes(ctx, width);
    let fits = CacheWidth::WIDEST_FIRST
        .iter()
        .map(|w| {
            let max_ctx = geometry.max_ctx(mem.free_for_kv(), *w);
            WidthFit {
                width: *w,
                bytes_per_token: geometry.bytes_per_token(*w),
                max_ctx,
                fits: max_ctx >= ctx,
            }
        })
        .collect();
    Err(BudgetError {
        ctx,
        width,
        geometry,
        memory: *mem,
        needed_bytes: needed,
        available_bytes: mem.free_for_kv(),
        fits,
    })
}

/// A size in bytes, in the unit a human reads.
// --- the card's share --------------------------------------------------------
//
// At a long context the KV is decoded on the card, from a device mirror held
// at the cache's own width (`gpu::kv`). On an 8 GiB card that mirror competes
// with the expert cache for the same bytes, so the width has to fit *two*
// budgets: the host RAM (which holds the authoritative copy) and the VRAM set
// aside for the mirror. The 35B at 128k: 5.0 GiB of f32, 2.5 of f16, 1.33 at
// 8 bits -- only the last leaves the expert cache most of the card.

/// VRAM the device KV mirror needs for `ctx` tokens at `width`: K and V of
/// every full-attention GQA layer (MLA decodes on the host and has no mirror).
pub fn mirror_bytes(cfg: &ArchConfig, ctx: usize, width: CacheWidth) -> u64 {
    if cfg.kind != AttnKind::Gqa {
        return 0;
    }
    let full = (0..cfg.n_layers).filter(|&i| cfg.layer_kind(i) == LayerKind::Full).count() as u64;
    let per_tensor = (ctx as u64) * (cfg.n_kv_heads as u64) * (cfg.head_dim as u64);
    2 * full * width.bytes_for(per_tensor)
}

/// Whether the model's KV rows can be stored at `width` (an 8-bit cache needs
/// whole 32-element scale blocks in every row it stores).
pub fn width_fits_model(cfg: &ArchConfig, width: CacheWidth) -> bool {
    match cfg.kind {
        AttnKind::Gqa => width.fits_rows(cfg.head_dim),
        AttnKind::Mla => {
            width.fits_rows(cfg.qk_nope) && width.fits_rows(cfg.v_head) && width.fits_rows(cfg.qk_rope)
        }
    }
}

/// The default ceiling on the device KV mirror: 1.5 GiB, or
/// `WEAVER_KV_VRAM_MAX_MIB`. It is a trade against the expert cache's hit
/// rate, measured on the 35B (GOALS / the v2 KV report): the 8-bit mirror at
/// 128k is 1.33 GiB and fits under it; f16 at 128k (2.5 GiB) does not.
pub fn mirror_cap_bytes() -> u64 {
    std::env::var("WEAVER_KV_VRAM_MAX_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|m| m << 20)
        .unwrap_or(1536 << 20)
}

/// A width chosen against both budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualChoice {
    pub width: CacheWidth,
    /// Whether the mirror at this width fits under the VRAM ceiling; when it
    /// does not, a long context decodes on the host scan (slow, not fatal).
    pub mirror_fits: bool,
    /// The mirror's VRAM at this width and context.
    pub mirror_bytes: u64,
}

/// The widest width at which `ctx` fits in host RAM *and* (with a card) its
/// device mirror fits under `vram_cap`.
///
/// With no width meeting both, the widest one that fits the host is returned
/// with `mirror_fits = false` rather than an error: the host scan still works,
/// it is only slow. Only a cache that does not fit the host at any width is a
/// refusal, because that is the one that ends in the OOM killer.
pub fn choose_width_dual(
    cfg: &ArchConfig,
    ctx: usize,
    mem: &Memory,
    vram_cap: Option<u64>,
) -> Result<DualChoice, BudgetError> {
    let geometry = KvGeometry::of(cfg);
    let host_ok = |w: CacheWidth| width_fits_model(cfg, w) && geometry.total_bytes(ctx, w) <= mem.free_for_kv();
    if let Some(cap) = vram_cap {
        for w in CacheWidth::WIDEST_FIRST {
            let mb = mirror_bytes(cfg, ctx, w);
            if host_ok(w) && mb <= cap {
                return Ok(DualChoice { width: w, mirror_fits: true, mirror_bytes: mb });
            }
        }
    }
    for w in CacheWidth::WIDEST_FIRST {
        if host_ok(w) {
            let mb = mirror_bytes(cfg, ctx, w);
            return Ok(DualChoice {
                width: w,
                mirror_fits: vram_cap.map_or(false, |c| mb <= c),
                mirror_bytes: mb,
            });
        }
    }
    choose_width_with(cfg, ctx, mem).map(|w| DualChoice {
        width: w,
        mirror_fits: false,
        mirror_bytes: mirror_bytes(cfg, ctx, w),
    })
}

/// Bytes of VRAM left for the expert cache: what the card has free, minus the
/// driver slack, minus whatever of the planned context's device KV mirror is
/// not already allocated (`reserved`: what `Model::reserve_kv_mirrors` took,
/// which `free` no longer contains).
pub fn expert_vram_bytes(
    free: i64,
    cfg: &ArchConfig,
    plan_ctx: usize,
    width: CacheWidth,
    reserved: u64,
) -> usize {
    let mirror = if plan_ctx > 0 {
        mirror_bytes(cfg, plan_ctx, width).saturating_sub(reserved) as i64
    } else {
        0
    };
    // The device-resident decode's own buffers, unless an engine already holds
    // them (`Model::prepare_device_decode`): a caller that sizes the cache first
    // and builds the engine on the first step must not find the card full, or
    // decode silently falls back to the host path.
    let engine = engine_reserve(cfg) as i64;
    // A device-resident prefill keeps the chunk's residual stream and its
    // normed copy on the card. At the default chunk that fits in the fixed
    // slack; at 32k rows on a 2048-wide model it is 512 MiB, and without this
    // reserve the first chunk finds the card full and the whole prompt silently
    // falls back to the host path (measured 3.2x slower on the 35B: 137 vs
    // 445 tok/s). Reserve twice the two streams: the measured working point at
    // 32k on the 35B (2,600 slots of 3,239) is 1 GiB, which is the attention
    // and MoE staging on top of the residual.
    let chunk = if plan_ctx > 0 { crate::model::prefill_chunk().min(plan_ctx) } else { crate::model::prefill_chunk() };
    let prefill = prefill_reserve(chunk, cfg.hidden) as i64;
    (free - (256 << 20) - mirror - engine - prefill).max(0) as usize
}

/// VRAM kept for a prefill chunk's residual stream and normed copy, plus the
/// staging that runs beside them.
fn prefill_reserve(chunk: usize, hidden: usize) -> u64 {
    (chunk as u64) * (hidden as u64) * 16
}

/// VRAM held back from the expert cache for the device-resident decode's own
/// buffers ([`crate::devdec::vram_bytes`]): zero once an engine exists (its
/// memory is already out of `free`) or when the device decode is off.
pub fn engine_reserve(cfg: &ArchConfig) -> u64 {
    if crate::devdec::enabled() && crate::devdec::live_engines() == 0 {
        crate::devdec::vram_bytes(cfg)
    } else {
        0
    }
}

pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [(u64, &str); 4] = [(1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB"), (1, "B")];
    for (scale, name) in UNITS {
        if bytes >= scale {
            return format!("{:.2} {}", bytes as f64 / scale as f64, name);
        }
    }
    format!("{bytes} B")
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_ram_headroom_override_is_a_ceiling_not_a_typo_trap() {
        // Unset or garbage: the 3 GiB default still protects the box.
        assert_eq!(ram_tier_headroom_from(None), RAM_TIER_HEADROOM);
        assert_eq!(ram_tier_headroom_from(Some("lots")), RAM_TIER_HEADROOM);
        assert_eq!(ram_tier_headroom_from(Some("-1")), RAM_TIER_HEADROOM);
        // A number is MiB, and 0 is allowed on purpose (a caller under its own
        // memory limit may want the whole remainder).
        assert_eq!(ram_tier_headroom_from(Some("1024")), 1 << 30);
        assert_eq!(ram_tier_headroom_from(Some(" 512 ")), 512 << 20);
        assert_eq!(ram_tier_headroom_from(Some("0")), 0);
    }

    #[test]
    fn an_explicit_ram_tier_never_eats_the_headroom() {
        let gib = 1u64 << 30;
        // Plenty spare: the request is granted as asked.
        assert_eq!(ram_tier_bytes("6", 12 * gib), (6 * gib, 6 * gib));
        // Tight box: clamped to available minus the headroom.
        assert_eq!(ram_tier_bytes("6", 7 * gib), (4 * gib, 6 * gib));
        // Less than the headroom free: nothing.
        assert_eq!(ram_tier_bytes("6", 2 * gib).0, 0);
        // auto takes the whole ceiling, when its share of the box allows it.
        assert_eq!(ram_tier_bytes_capped("auto", 10 * gib, 0, 8 * gib).0, 7 * gib);
        // Garbage and negatives are off, not a panic.
        assert_eq!(ram_tier_bytes("lots", 10 * gib).0, 0);
        // Known future host growth comes off first: 1 GiB of KV still to come
        // leaves a 6 GiB ask whole at 10 GiB available, but 5 at 9.
        assert_eq!(ram_tier_bytes_after("6", 10 * gib, gib).0, 6 * gib);
        assert_eq!(ram_tier_bytes_after("6", 9 * gib, gib), (5 * gib, 6 * gib));
        assert_eq!(ram_tier_bytes_capped("auto", 4 * gib, 2 * gib, 8 * gib).0, 0);
        assert_eq!(ram_tier_bytes("-2", 10 * gib).0, 0);
    }

    #[test]
    fn auto_takes_at_most_a_quarter_of_the_machine() {
        let gib = 1u64 << 30;
        assert_eq!(auto_ram_cap_from(16 * gib), 4 * gib);
        assert_eq!(auto_ram_cap_from(15 * gib), 15 * gib / 4);
        // auto is held to the share even when more is free...
        assert_eq!(ram_tier_bytes_capped("auto", 10 * gib, 0, 4 * gib).0, 4 * gib);
        // ...while an explicit request is the user's ceiling, not the share's.
        assert_eq!(ram_tier_bytes_capped("6", 10 * gib, 0, 4 * gib), (6 * gib, 6 * gib));
    }

    use super::*;

    use crate::cfg::ArchConfig;
    use weaver_model::json::Json;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;

    fn p(s: &str) -> ArchConfig {
        ArchConfig::from_json(&Json::parse(s).unwrap()).unwrap()
    }

    /// GQA: 4 layers, 2 KV heads of 64. Per layer and per token: 2*64 = 128
    /// elements of K and the same of V, so 256 elements, 1024 bytes of f32.
    fn gqa_cfg() -> ArchConfig {
        p(r#"{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":4,
            "num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"vocab_size":100}"#)
    }

    /// MLA: 3 layers, 2 heads, `qk_nope` 8, `qk_rope` 4, `v_head` 6.
    /// Per layer and per token: 2*8 = 16 of K, 2*6 = 12 of V, 4 of rope.
    fn mla_cfg() -> ArchConfig {
        p(r#"{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":3,
            "num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"vocab_size":100,
            "q_lora_rank":32,"kv_lora_rank":16,"qk_nope_head_dim":8,
            "qk_rope_head_dim":4,"v_head_dim":6}"#)
    }

    /// A hybrid: 4 layers, the 1st and 3rd linear, the 2nd and 4th full.
    fn hybrid_cfg() -> ArchConfig {
        p(r#"{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":4,
            "num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"vocab_size":100,
            "layer_types":["linear_attention","full_attention","linear_attention","full_attention"],
            "linear_num_key_heads":2,"linear_key_head_dim":16,
            "linear_num_value_heads":4,"linear_value_head_dim":8,
            "linear_conv_kernel_dim":4}"#)
    }

    #[test]
    fn gqa_cost_is_two_kv_heads_of_key_and_value() {
        let g = KvGeometry::of(&gqa_cfg());
        assert_eq!(g.full_layers, 4);
        assert_eq!(g.linear_layers, 0);
        // 4 layers x (2*64 K + 2*64 V) = 4 x 256 = 1024 elements per token.
        assert_eq!(g.elements_per_token, 1024);
        assert_eq!(g.bytes_per_token(CacheWidth::F32), 4096);
        assert_eq!(g.bytes_per_token(CacheWidth::F16), 2048);
        assert_eq!(g.bytes_per_token(CacheWidth::BF16), 2048);
        assert_eq!(g.fixed_bytes(), 0, "a GQA model has no fixed state");
        assert_eq!(g.total_bytes(1000, CacheWidth::F32), 4_096_000);
    }

    #[test]
    fn mla_cost_is_the_expanded_latent_that_is_actually_stored() {
        let g = KvGeometry::of(&mla_cfg());
        assert_eq!(g.full_layers, 3);
        // Per layer: n_heads*qk_nope + n_heads*v_head + qk_rope = 16 + 12 + 4 = 32.
        assert_eq!(g.elements_per_token, 3 * 32);
        assert_eq!(g.bytes_per_token(CacheWidth::F32), 3 * 32 * 4);
    }

    #[test]
    fn gdn_state_is_fixed_and_does_not_grow_with_the_context() {
        let g = KvGeometry::of(&hybrid_cfg());
        assert_eq!(g.full_layers, 2);
        assert_eq!(g.linear_layers, 2);
        // Only the two full-attention layers count per token: 2 x 256 elements.
        assert_eq!(g.elements_per_token, 512);
        // Per linear layer: state [4][16][8] = 512 elements, conv (4-1) x
        // (2*2*16 + 4*8) = 3 x 96 = 288 elements. 800 elements per layer.
        assert_eq!(g.fixed_elements, 2 * (512 + 288));
        assert_eq!(g.fixed_bytes(), 2 * 800 * 4);
        // The fixed part is the same at 1 token and at 100k tokens.
        assert_eq!(
            g.total_bytes(100_000, CacheWidth::F32) - g.total_bytes(1, CacheWidth::F32),
            99_999 * g.bytes_per_token(CacheWidth::F32)
        );
    }

    #[test]
    fn the_geometry_agrees_with_the_tier_shape() {
        // The tier knows the per-layer layout of a real cache. If the budget
        // and the tier disagree about what is stored, one of them is wrong and
        // a 32k run pays for it.
        for cfg in [gqa_cfg(), mla_cfg(), hybrid_cfg()] {
            let shape = crate::kvtier::KvShape::of(&cfg);
            let g = KvGeometry::of(&cfg);
            let mut per_token = 0u64;
            let mut fixed = 0u64;
            for (i, l) in shape.layers.iter().enumerate() {
                match cfg.layer_kind(i) {
                    LayerKind::Linear => fixed += (l.conv + l.state) as u64,
                    LayerKind::Full => per_token += (l.k + l.v + l.pe) as u64,
                }
            }
            assert_eq!(g.elements_per_token, per_token, "per-token elements");
            assert_eq!(g.fixed_elements, fixed, "fixed elements");
        }
    }

    #[test]
    fn max_ctx_is_exact_at_the_boundary() {
        let g = KvGeometry::of(&gqa_cfg());
        let per_token = g.bytes_per_token(CacheWidth::F32); // 4096
        // A budget that is not a multiple of the per-token cost.
        let budget = per_token * 100 + per_token / 2;
        let ctx = g.max_ctx(budget, CacheWidth::F32);
        assert_eq!(ctx, 100);
        assert!(g.total_bytes(ctx, CacheWidth::F32) <= budget);
        assert!(g.total_bytes(ctx + 1, CacheWidth::F32) > budget);
        // And exactly on the boundary.
        let exact = per_token * 100;
        assert_eq!(g.max_ctx(exact, CacheWidth::F32), 100);
        assert!(g.total_bytes(101, CacheWidth::F32) > exact);
    }

    #[test]
    fn max_ctx_subtracts_the_fixed_state_before_the_growing_part() {
        let g = KvGeometry::of(&hybrid_cfg());
        let per_token = g.bytes_per_token(CacheWidth::F32);
        let budget = g.fixed_bytes() + per_token * 10;
        assert_eq!(g.max_ctx(budget, CacheWidth::F32), 10);
        // One byte less and the fixed state does not fit at all.
        assert_eq!(g.max_ctx(budget - 1, CacheWidth::F32), 9);
    }

    #[test]
    fn a_fitting_configuration_returns_the_plan() {
        let mem = Memory {
            available_bytes: 10 * GIB,
            pending_bytes: 0,
            safety_bytes: 0,
        };
        let plan = check(&gqa_cfg(), 1000, CacheWidth::F32, &mem).expect("fits");
        assert_eq!(plan.bytes_per_token, 4096);
        assert_eq!(plan.kv_bytes, 4_096_000);
        assert_eq!(plan.total_bytes, 4_096_000);
        assert_eq!(plan.fixed_bytes, 0);
        assert_eq!(plan.max_ctx, (10 * GIB / 4096) as usize);
    }

    #[test]
    fn the_refusal_carries_the_numbers() {
        let mem = Memory {
            available_bytes: 4 * MIB,
            pending_bytes: 0,
            safety_bytes: 0,
        };
        // 4 MiB / 4096 B per token = 1024 tokens; ask for 2000.
        let err = check(&gqa_cfg(), 2000, CacheWidth::F32, &mem).unwrap_err();
        assert_eq!(err.needed_bytes, 8_192_000);
        assert_eq!(err.available_bytes, 4 * MIB);
        let msg = err.to_string();
        assert!(msg.contains("7.81 MiB"), "needed: {msg}");
        assert!(msg.contains("4.00 MiB"), "available: {msg}");
        assert!(msg.contains("4096 B"), "per token: {msg}");
        assert!(msg.contains("1024"), "largest context that fits: {msg}");
        assert!(msg.contains("reduce the context to 1024 tokens"), "fix: {msg}");
    }

    #[test]
    fn a_narrower_cache_is_the_answer_when_f32_does_not_fit() {
        let mem = Memory {
            available_bytes: 4 * MIB,
            pending_bytes: 0,
            safety_bytes: 0,
        };
        let err = check(&gqa_cfg(), 2000, CacheWidth::F32, &mem).unwrap_err();
        assert_eq!(err.width_that_fits(), Some(CacheWidth::F16));
        assert_eq!(width_that_fits(&gqa_cfg(), 2000, &mem), Some(CacheWidth::F16));
        let msg = err.to_string();
        assert!(msg.contains("use a f16 KV cache"), "the fix names the width: {msg}");
        // And f16 really does fit: 4 MiB buys 2048 tokens at 2048 B each.
        let plan = check(&gqa_cfg(), 2000, CacheWidth::F16, &mem).expect("f16 fits");
        assert_eq!(plan.total_bytes, 4_096_000);
        assert_eq!(plan.max_ctx, 2048);
    }

    #[test]
    fn the_inverse_answers_what_context_fits() {
        // The more useful direction: given a byte budget, how much context?
        let cfg = gqa_cfg();
        let ctx = ctx_that_fits(&cfg, 4_096_000, CacheWidth::F32);
        assert_eq!(ctx, 1000);
        assert_eq!(KvGeometry::of(&cfg).total_bytes(ctx, CacheWidth::F32), 4_096_000);
        // At f16 the same budget buys twice the context.
        assert_eq!(ctx_that_fits(&cfg, 4_096_000, CacheWidth::F16), 2000);
    }

    #[test]
    fn mem_available_is_read_from_proc_meminfo() {
        // The box this runs on is Linux; the read has to work, because the
        // refusal is measured against it.
        // MemAvailable moves between two reads on a live box, so the engine's
        // read is bracketed by direct reads taken before and after it rather
        // than compared to one of them exactly.
        let direct = || {
            let text = std::fs::read_to_string("/proc/meminfo").unwrap();
            let line = text.lines().find(|l| l.starts_with("MemAvailable:")).unwrap();
            let kb: u64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            kb * 1024
        };
        let before = direct();
        let avail = mem_available_bytes().expect("/proc/meminfo");
        let after = direct();
        assert!(avail > 0);
        assert!(avail < 1 << 50, "not plausible: {avail}");
        assert_eq!(avail % 1024, 0, "MemAvailable is reported in kB");
        // Allow a little slack beyond the bracket: memory can move away and
        // back between the three reads. 64 MiB is far below anything the
        // budget decides on.
        let slack = 64 << 20;
        let (mut lo, mut hi) = (before.min(after), before.max(after));
        // Inside a memory-limited cgroup (a container, a notebook service) the
        // engine reports the room under the limit when that is smaller.
        if let Some((_, room)) = cgroup_memory() {
            lo = lo.min(room);
            hi = hi.min(room);
        }
        assert!(
            avail + slack >= lo && avail <= hi + slack,
            "engine read {avail} outside direct reads [{lo}, {hi}]"
        );
    }

    // --- the two checkpoints on this box -----------------------------------

    /// The 30B: Qwen3-30B-A3B. 48 full-attention layers, 4 KV heads of 128.
    /// 48 x (4*128 K + 4*128 V) x 4 B = 196608 B = 192 KiB per token, and
    /// 192 KiB x 32768 = 6.00 GiB.
    fn qwen30b_cfg() -> ArchConfig {
        p(r#"{"hidden_size":2048,"intermediate_size":6144,"moe_intermediate_size":768,
            "num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":4,
            "head_dim":128,"vocab_size":151936,"num_experts":128,"num_experts_per_tok":8}"#)
    }

    /// The 35B: Ornith-1.5-35B-A3B. 40 layers, 10 of them full attention
    /// (every 4th), 2 KV heads of 256. 10 x (2*256 K + 2*256 V) x 4 B =
    /// 40960 B = 40 KiB per token, and 40 KiB x 32768 = 1.25 GiB.
    fn ornith35b_cfg() -> ArchConfig {
        let mut layer_types = Vec::new();
        for i in 0..40 {
            layer_types.push(if i % 4 == 3 {
                "\"full_attention\"".to_string()
            } else {
                "\"linear_attention\"".to_string()
            });
        }
        p(&format!(
            r#"{{"hidden_size":2048,"intermediate_size":512,"moe_intermediate_size":512,
            "num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":256,"vocab_size":248320,"num_experts":256,"num_experts_per_tok":8,
            "layer_types":[{}],
            "linear_conv_kernel_dim":4,"linear_num_key_heads":16,"linear_key_head_dim":128,
            "linear_num_value_heads":32,"linear_value_head_dim":128}}"#,
            layer_types.join(",")
        ))
    }

    #[test]
    fn the_30b_costs_192_kib_per_token_and_6_gib_at_32k() {
        let g = KvGeometry::of(&qwen30b_cfg());
        assert_eq!(g.full_layers, 48);
        assert_eq!(g.bytes_per_token(CacheWidth::F32), 196_608);
        assert_eq!(g.bytes_per_token(CacheWidth::F32), 192 * KIB);
        assert_eq!(g.total_bytes(32_768, CacheWidth::F32), 6 * GIB);
        assert_eq!(human_bytes(g.bytes_per_token(CacheWidth::F32)), "192.00 KiB");
        assert_eq!(human_bytes(g.total_bytes(32_768, CacheWidth::F32)), "6.00 GiB");
        // And at 16k it is half.
        assert_eq!(g.total_bytes(16_384, CacheWidth::F32), 3 * GIB);
        // f16 halves it.
        assert_eq!(g.total_bytes(32_768, CacheWidth::F16), 3 * GIB);
    }

    #[test]
    fn the_35b_costs_40_kib_per_token_and_1_25_gib_at_32k() {
        let g = KvGeometry::of(&ornith35b_cfg());
        assert_eq!(g.full_layers, 10);
        assert_eq!(g.linear_layers, 30);
        assert_eq!(g.bytes_per_token(CacheWidth::F32), 40_960);
        assert_eq!(g.bytes_per_token(CacheWidth::F32), 40 * KIB);
        // The part that grows with the context: 40 KiB x 32768 = 1.25 GiB.
        assert_eq!(g.kv_bytes(32_768, CacheWidth::F32), 1_280 * MIB);
        assert_eq!(human_bytes(g.kv_bytes(32_768, CacheWidth::F32)), "1.25 GiB");
        // The GatedDeltaNet state is a fixed cost: 30 layers x
        // (32*128*128 state + 3 * (2*16*128 + 32*128) conv) x 4 B = 62.81 MiB.
        assert_eq!(g.fixed_bytes(), 65_863_680);
        assert_eq!(human_bytes(g.fixed_bytes()), "62.81 MiB");
        // Which the tier already calls 63 MiB.
        assert_eq!(g.total_bytes(32_768, CacheWidth::F32), 1_280 * MIB + 65_863_680);
    }

    #[test]
    fn the_real_checkpoints_agree_with_the_synthetic_ones() {
        // The synthetic configs above carry the published geometry. When the
        // checkpoints are on this box, read the real config.json and check
        // the same numbers come out of it.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        let real30 = root.join("qwen30b/dense");
        let real35 = root.join("ornith35b/dense");
        if real30.join("config.json").exists() {
            let cfg = ArchConfig::from_dir(&real30).expect("30B config");
            let g = KvGeometry::of(&cfg);
            assert_eq!(g.full_layers, 48);
            assert_eq!(g.bytes_per_token(CacheWidth::F32), 192 * KIB);
            assert_eq!(g.total_bytes(32_768, CacheWidth::F32), 6 * GIB);
        } else {
            eprintln!("SKIP 30B: no checkpoint at {}", real30.display());
        }
        if real35.join("config.json").exists() {
            let cfg = ArchConfig::from_dir(&real35).expect("35B config");
            let g = KvGeometry::of(&cfg);
            assert_eq!(g.full_layers, 10);
            assert_eq!(g.linear_layers, 30);
            assert_eq!(g.bytes_per_token(CacheWidth::F32), 40 * KIB);
            assert_eq!(g.kv_bytes(32_768, CacheWidth::F32), 1_280 * MIB);
            assert_eq!(g.fixed_bytes(), 65_863_680);
        } else {
            eprintln!("SKIP 35B: no checkpoint at {}", real35.display());
        }
    }

    #[test]
    fn the_30b_at_32k_is_refused_in_f32_and_told_about_f16() {
        // The case the design exists for: 10 GiB free, the 2.9 GiB dense half
        // still to be allocated, 6.00 GiB of f32 KV.
        let mem = Memory {
            available_bytes: 10 * GIB,
            pending_bytes: 2_900 * MIB,
            safety_bytes: default_safety_bytes(10 * GIB),
        };
        let cfg = qwen30b_cfg();
        let err = check(&cfg, 32_768, CacheWidth::F32, &mem).unwrap_err();
        assert_eq!(err.needed_bytes, 6 * GIB);
        assert_eq!(
            err.available_bytes,
            10 * GIB - 2_900 * MIB - (10 * GIB / 8)
        );
        assert_eq!(err.width_that_fits(), Some(CacheWidth::F16));
        let msg = err.to_string();
        assert!(msg.contains("6.00 GiB needed"), "{msg}");
        assert!(msg.contains("192.00 KiB"), "{msg}");
        assert!(msg.contains("48 full-attention layers"), "{msg}");
        assert!(msg.contains("use a f16 KV cache"), "{msg}");
        // The largest f32 context that does fit, and one more token does not.
        let max = err.max_ctx();
        assert!(max < 32_768);
        assert!(KvGeometry::of(&cfg).total_bytes(max, CacheWidth::F32) <= err.available_bytes);
        assert!(KvGeometry::of(&cfg).total_bytes(max + 1, CacheWidth::F32) > err.available_bytes);
        // At f16 the whole 32k fits.
        let plan = check(&cfg, 32_768, CacheWidth::F16, &mem).expect("f16 fits at 32k");
        assert_eq!(plan.total_bytes, 3 * GIB);
        assert!(plan.total_bytes <= mem.free_for_kv());
    }

    #[test]
    fn the_35b_at_128k_picks_8_bits_to_fit_the_card() {
        let c = ornith35b_cfg();
        let mem = Memory { available_bytes: 12 << 30, pending_bytes: 0, safety_bytes: 1 << 30 };
        // The mirror at each width, 128k: 5.0 / 2.5 / 2.5 / 1.33 GiB.
        assert_eq!(mirror_bytes(&c, 131072, CacheWidth::F32), 5 << 30);
        assert_eq!(mirror_bytes(&c, 131072, CacheWidth::F16), 5 << 29);
        assert_eq!(mirror_bytes(&c, 131072, CacheWidth::I8), (5u64 << 28) + (5u64 << 28) / 16);
        let d = choose_width_dual(&c, 131072, &mem, Some(1536 << 20)).unwrap();
        assert_eq!(d.width, CacheWidth::I8);
        assert!(d.mirror_fits);
        // 32k keeps f32: 1.25 GiB of mirror is under the ceiling.
        let d = choose_width_dual(&c, 32768, &mem, Some(1536 << 20)).unwrap();
        assert_eq!(d.width, CacheWidth::F32);
        // 64k: f32 is 2.5 GiB, f16 1.25 -- f16.
        let d = choose_width_dual(&c, 65536, &mem, Some(1536 << 20)).unwrap();
        assert_eq!(d.width, CacheWidth::F16);
        // No card: the widest that fits the host.
        let d = choose_width_dual(&c, 131072, &mem, None).unwrap();
        assert_eq!(d.width, CacheWidth::F32);
        assert!(!d.mirror_fits);
        // The expert cache gives up exactly the mirror (and the device
        // decode's own buffers, when no engine holds them yet).
        let free = 7i64 << 30;
        let engine = engine_reserve(&c);
        let prefill = prefill_reserve(crate::model::prefill_chunk().min(131072), c.hidden);
        assert_eq!(
            expert_vram_bytes(free, &c, 131072, CacheWidth::I8, 0) as u64,
            (7u64 << 30) - (256 << 20) - mirror_bytes(&c, 131072, CacheWidth::I8) - engine - prefill
        );
        // Once the mirror is reserved it is out of `free` already: no second
        // subtraction.
        let m = mirror_bytes(&c, 131072, CacheWidth::I8);
        assert_eq!(
            expert_vram_bytes(free - m as i64, &c, 131072, CacheWidth::I8, m) as u64,
            (7u64 << 30) - (256 << 20) - m - engine - prefill
        );
        // A longer chunk keeps more of the card for its residual stream.
        assert_eq!(prefill_reserve(4096, 2048), 128 << 20);
        assert_eq!(prefill_reserve(32768, 2048), 1024 << 20);
        assert!(prefill_reserve(32768, 2048) > prefill_reserve(4096, 2048));
    }

    #[test]
    fn a_head_width_that_is_not_whole_blocks_never_gets_8_bits() {
        let c = p(r#"{"hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":32,
            "num_attention_heads":32,"num_key_value_heads":32,"head_dim":80,"vocab_size":51200}"#);
        assert!(!width_fits_model(&c, CacheWidth::I8));
        let mem = Memory { available_bytes: 1 << 30, pending_bytes: 0, safety_bytes: 0 };
        // Too long for anything but 8 bits on the host -- and 8 bits is not allowed.
        let d = choose_width_dual(&c, 32768, &mem, Some(1 << 30));
        assert!(d.is_err() || d.unwrap().width != CacheWidth::I8);
    }

    #[test]
    fn the_35b_at_32k_fits_in_f32_on_the_same_box() {
        let mem = Memory {
            available_bytes: 10 * GIB,
            pending_bytes: 2_400 * MIB,
            safety_bytes: default_safety_bytes(10 * GIB),
        };
        let cfg = ornith35b_cfg();
        let plan = check(&cfg, 32_768, CacheWidth::F32, &mem).expect("the 35B fits");
        assert_eq!(plan.kv_bytes, 1_280 * MIB);
        assert_eq!(plan.fixed_bytes, 65_863_680);
    }
}
