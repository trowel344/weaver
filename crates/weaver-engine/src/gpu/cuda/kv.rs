//! The device KV mirror.
//!
//! One decode row is O(context), and on the host that is one thread doing the
//! whole scan: ~290 ms/token at 16k across the ten full-attention layers. The
//! KV is 640 MiB there, so the card finishes it in milliseconds, but only if
//! the keys and values are already on the card — copying them per token would
//! cost more than the scan saves.
//!
//! So each layer's KV gets a device mirror, keyed by the address of the
//! layer's `q` weight (stable for the life of the model) plus the cache
//! *epoch*. Length alone cannot invalidate it: a promoted record can be a
//! different conversation of exactly the same length, and the mirror would
//! then serve another conversation's keys.
//!
//! # The mirror is at the cache's width
//!
//! The mirror holds the same bytes the host cache holds: `f32`, `f16`, `bf16`,
//! or 8-bit codes plus their bf16 scales. That is what makes a long context fit
//! on an 8 GiB card: the 35B at 128k is 5.0 GiB of `f32` KV and 1.33 GiB at 8
//! bits, and the kernel reads whichever it is given (`wg_attn_decode_kernel<W>`).
//! A mirror at the host's width also means appending is a byte copy of the new
//! rows, never a conversion.
//!
//! # Sized once, at the planned context
//!
//! The card's memory is otherwise spent on the expert cache, which is sized to
//! whatever is free when it is built. A mirror that grows by reallocation would
//! find nothing left at 64k and fall back to the host scan, so the engine
//! announces the context it plans to reach with [`kv_plan`] *before* the expert
//! cache is sized, subtracts [`kv_plan_bytes`] from the expert budget, and each
//! layer's mirror is allocated at that capacity on first use.
//!
//! # Appending from the card: the contract for a device prefill
//!
//! A prefill that computes K and V on the card should not round-trip them
//! through the host to append them. [`kv_append_device`] takes f32 rows that are
//! already in VRAM, writes them into the mirror at the cache's width with the
//! host's own arithmetic (`wg_kv_store`, bit-identical to
//! `KvBuf::extend_f32`), and copies the written bytes back into the host
//! `KvBuf`s, so the host cache stays the authoritative, bit-identical record
//! that the tier, the CPU fallback and spec-decode rewinds read.
//!
//! Layout, per full-attention layer, positions `0..cap`:
//!
//! ```text
//! K codes  [pos][n_kv_heads][head_dim]   at the cache width (4/2/2/1 bytes)
//! V codes  [pos][n_kv_heads][head_dim]   same
//! K scales [pos][n_kv_heads][head_dim/32] bf16, 8-bit caches only
//! V scales same
//! ```
//!
//! which is exactly `KvBuf::raw()` for the host buffers, so offsets agree:
//! element `e` is at byte `e * width.bytes()`, its scale at byte `e / 32 * 2`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::attn::{KvBuf, KvWidth, I8_BLOCK};

use super::ffi::{wg_attn_decode, wg_attn_decode_bench, wg_attn_set_fast, wg_d_kv_store, wg_kv_store};

struct DevKv {
    k: u64,
    v: u64,
    /// Scale arrays, 8-bit only (0 otherwise).
    ks: u64,
    vs: u64,
    cap: usize,
    len: usize,
    epoch: u64,
    nkv: usize,
    hd: usize,
    width: KvWidth,
}

impl DevKv {
    fn bytes(&self) -> usize {
        mirror_bytes(self.width, self.cap, self.nkv, self.hd)
    }

    fn free(&mut self) {
        for p in [self.k, self.v, self.ks, self.vs] {
            if p != 0 {
                super::free_ptr(p);
            }
        }
        self.k = 0;
        self.v = 0;
        self.ks = 0;
        self.vs = 0;
        self.cap = 0;
        self.len = 0;
    }
}

static KV: OnceLock<Mutex<HashMap<usize, DevKv>>> = OnceLock::new();

fn kv_map() -> &'static Mutex<HashMap<usize, DevKv>> {
    KV.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Context (tokens) the mirrors should be sized for; 0 = unplanned (grow by
/// an eighth, the old behaviour).
static PLAN: AtomicUsize = AtomicUsize::new(0);

/// Announce the context the engine plans to reach, before the expert cache is
/// sized: every layer's mirror is then allocated at this capacity on first use
/// rather than grown by reallocation into memory the expert cache took.
pub fn kv_plan(tokens: usize) {
    PLAN.store(tokens, Ordering::Relaxed);
}

/// The planned context, 0 when none was announced.
pub fn kv_plan_tokens() -> usize {
    PLAN.load(Ordering::Relaxed)
}

/// VRAM one layer's mirror takes at `cap` positions: K and V, plus their scales
/// at 8 bits.
pub fn mirror_bytes(width: KvWidth, cap: usize, nkv: usize, hd: usize) -> usize {
    2 * width.bytes_for((cap * nkv * hd) as u64) as usize
}

/// The device code for a width; the same numbering `weaver_gpu.cu` uses.
/// Whether this card's shared memory takes the prefill attention at head size
/// `hd` over a cache of `width` (head size 256 does not fit sm_75's 64 KB).
pub fn fa_fits(hd: usize, width: KvWidth) -> bool {
    let c = code(width);
    c >= 0 && unsafe { super::ffi::wg_fa_fits(hd as i32, c) } != 0
}

fn code(width: KvWidth) -> i32 {
    match width {
        KvWidth::F32 => 0,
        KvWidth::F16 => 1,
        KvWidth::BF16 => 2,
        KvWidth::I8 => 3,
        // 4-bit buffers have no device kernel yet: `sync` refuses them, and
        // the layer decodes on the host scan.
        KvWidth::I4 | KvWidth::K8V4 => -1,
    }
}

/// On by default when the GPU is on; `WEAVER_ATTN_GPU=0` forces the host
/// scan, so the two paths stay comparable inside one binary.
/// `WEAVER_ATTN_KERNEL=group|fast|old` (default group) picks the decode kernel
/// on the card, for A/B inside one binary.
fn attn_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        match std::env::var("WEAVER_ATTN_KERNEL").as_deref() {
            Ok("old") | Ok("0") => set_attn_kernel(0),
            Ok("fast") | Ok("1") => set_attn_kernel(1),
            Ok("group") | Ok("3") => set_attn_kernel(3),
            _ => {}
        }
        std::env::var("WEAVER_ATTN_GPU")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Select the decode kernel: 2 = auto (default: the group kernel for an 8-bit
/// cache, the fast one otherwise), 3 = the group kernel for every width (one
/// warp per KV group), 1 = one warp
/// per query head with contiguous lanes, 0 = the original strided kernel. A
/// shape a kernel does not cover falls to the next one down.
pub fn set_attn_kernel(mode: i32) {
    unsafe { wg_attn_set_fast(mode) }
}

/// Bytes of VRAM the KV mirror holds right now.
pub fn attn_bytes() -> usize {
    let m = kv_map().lock().expect("kv lock");
    m.values().map(|e| e.bytes()).sum()
}

/// Free every KV mirror allocation.
pub(super) fn attn_release() {
    for (_, mut e) in kv_map().lock().expect("kv lock").drain() {
        e.free();
    }
}

/// Says once why long-context decode stayed on the host: it is a VRAM budget
/// problem, not a bug, and silence would look like the kernel did nothing.
fn kv_fail_warn(bytes: usize) {
    static SAID: OnceLock<()> = OnceLock::new();
    if SAID.set(()).is_ok() && std::env::var_os("WEAVER_TUI").is_none() {
        eprintln!(
            "  attn: no room for the KV mirror ({:.0} MiB); decoding on the host",
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
}

/// Make sure `e` can hold `need` positions at `width`; reallocates (dropping
/// its contents, `len = 0`) when it cannot. False when the card refuses.
fn ensure_cap(e: &mut DevKv, need: usize, nkv: usize, hd: usize, width: KvWidth) -> bool {
    if e.cap >= need && e.nkv == nkv && e.hd == hd && e.width == width && e.k != 0 {
        return true;
    }
    e.free();
    let plan = kv_plan_tokens();
    // Sized at the plan when there is one (no reallocation all the way to it),
    // else 1/8 headroom rather than the next power of two: at 18k that
    // distinction is 500 MB of a 8 GB card's VRAM.
    let cap = if plan >= need { plan } else { (need + need / 8 + 63).max(64) };
    let data = width.bytes() * cap * nkv * hd;
    let scales = if width == KvWidth::I8 { cap * nkv * hd / I8_BLOCK * 2 } else { 0 };
    let mut got = Vec::new();
    for b in [data, data, scales, scales] {
        if b == 0 {
            got.push(0);
            continue;
        }
        match super::alloc(b) {
            Some(p) => got.push(p),
            None => {
                for p in got {
                    if p != 0 {
                        super::free_ptr(p);
                    }
                }
                kv_fail_warn(2 * (data + scales));
                return false;
            }
        }
    }
    e.k = got[0];
    e.v = got[1];
    e.ks = got[2];
    e.vs = got[3];
    e.cap = cap;
    e.len = 0;
    e.nkv = nkv;
    e.hd = hd;
    e.width = width;
    true
}

/// Copy host positions `from..to` of `buf` into the mirror tensor at `dst`
/// (codes) and `sdst` (scales, 8-bit only).
fn upload(buf: &KvBuf, dst: u64, sdst: u64, ept: usize, from: usize, to: usize) -> bool {
    let (data, scales) = buf.raw();
    let eb = buf.width().bytes();
    let (a, b) = (from * ept * eb, to * ept * eb);
    if b > data.len() || !super::copy_in(dst + a as u64, &data[a..b]) {
        return false;
    }
    if buf.width() == KvWidth::I8 {
        let (a, b) = (from * ept / I8_BLOCK * 2, to * ept / I8_BLOCK * 2);
        if b > scales.len() || !super::copy_in(sdst + a as u64, &scales[a..b]) {
            return false;
        }
    }
    true
}

/// Bring the mirror for `key` in step with the host buffers at `len`
/// positions: append when it is a pure append, re-copy otherwise.
#[allow(clippy::too_many_arguments)]
fn sync<'m>(
    map: &'m mut HashMap<usize, DevKv>,
    key: usize,
    epoch: u64,
    k: &KvBuf,
    v: &KvBuf,
    len: usize,
    stable: usize,
    need: usize,
    reserve: usize,
    nkv: usize,
    hd: usize,
) -> Option<&'m mut DevKv> {
    let width = k.width();
    if v.width() != width
        || (width == KvWidth::I8 && hd % I8_BLOCK != 0)
        || matches!(width, KvWidth::I4 | KvWidth::K8V4)
    {
        return None;
    }
    let ept = nkv * hd;
    if k.len() < len * ept || v.len() < len * ept {
        return None;
    }
    let e = map.entry(key).or_insert(DevKv {
        k: 0,
        v: 0,
        ks: 0,
        vs: 0,
        cap: 0,
        len: 0,
        epoch,
        nkv,
        hd,
        width,
    });
    let shape = e.nkv == nkv && e.hd == hd && e.width == width && e.k != 0;
    let same = shape && e.epoch == epoch;
    // A rewind inside one epoch only ever cuts the tail (spec-decode drops its
    // rejected drafts; nothing rewrites a kept position), so the prefix below
    // the cache's `stable` mark is still the host's and only the rest is
    // re-sent. At 128k a full re-copy would be 1.3 GB per rejected draft.
    if same {
        // Positions past `stable` may have been cut and rewritten since the
        // last sync, even when the length came back to the same number.
        e.len = e.len.min(len).min(stable);
    }
    if !shape || e.cap < need {
        if !ensure_cap(e, reserve.max(need), nkv, hd, width) {
            return None;
        }
        e.epoch = epoch;
        e.len = 0;
    } else if !same {
        e.epoch = epoch;
        e.len = 0;
    }
    if e.len < len {
        let (from, ek, ev, eks, evs) = (e.len, e.k, e.v, e.ks, e.vs);
        if !upload(k, ek, eks, ept, from, len) || !upload(v, ev, evs, ept, from, len) {
            e.len = 0;
            return None;
        }
        e.len = len;
    }
    Some(e)
}

/// Fused decode attention: `out = softmax(q K^T * scale) V` for one row, over
/// the layer's KV at whatever width the cache is stored at.
///
/// Grows the device mirror by append; anything that is not a pure append
/// (a reset, a different conversation promoted, a shape or width change)
/// re-copies in full, which happens once per conversation switch.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    key: usize,
    epoch: u64,
    q: &[f32],
    k: &KvBuf,
    v: &KvBuf,
    len: usize,
    stable: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    scale: f32,
    out: &mut [f32],
) -> bool {
    let nh = nkv * group;
    if !attn_on() || !super::init() || len == 0 || nh == 0 || hd == 0 || hd > 256 || stride < hd {
        return false;
    }
    if q.len() < nh * stride || out.len() < nh * hd {
        return false;
    }
    let mut map = kv_map().lock().expect("kv lock");
    let Some(e) = sync(&mut map, key, epoch, k, v, len, stable, len, len, nkv, hd) else {
        return false;
    };
    let rc = unsafe {
        wg_attn_decode(
            q.as_ptr(),
            e.k as *const u8,
            e.v as *const u8,
            e.ks as *const u8,
            e.vs as *const u8,
            code(e.width),
            len as i32,
            nh as i32,
            nkv as i32,
            group as i32,
            hd as i32,
            stride as i32,
            scale,
            gated as i32,
            out.as_mut_ptr(),
        )
    };
    rc == 0
}

/// Append `rows` positions of K and V that are already on the card, as f32
/// `[rows][nkv][hd]` at device addresses `k_src` / `v_src`, to the layer's
/// mirror *and* to its host buffers.
///
/// This is the entry point for a device prefill (workstream C):
///
/// * `key`/`epoch` are the same the decode path uses (the `Gqa`'s address and
///   `LayerCache::epoch`), so the decode that follows finds the mirror in step
///   and copies nothing;
/// * `k_src` holds the keys exactly as the host path appends them: after the
///   k-norm and RoPE, *before* any 8-bit rotation. At 8 bits this function
///   rotates them itself (`attn::rotate_k_i8`, bit-identical), and a reader of
///   the mirror must rotate its query with `attn::rotate_q_i8` — see
///   `attn::cache::hadamard32` for why;
/// * `k_host`/`v_host` are `LayerCache::k`/`v` holding `prior` positions; on
///   success each has `prior + rows` positions, bit-identical to what
///   `extend_f32` would have produced from the same f32 rows. The caller then
///   sets `LayerCache::len` and `LayerCache::stable` to `prior + rows`;
/// * `stable` is `LayerCache::stable` (positions unchanged since the mirror
///   last synced this layer; 0 is always safe);
/// * the mirror is (re)built from the host buffers first if it is not already
///   holding exactly `prior` positions of this epoch, and is sized for the
///   planned context ([`kv_plan`]) so a long prefill does not reallocate.
///
/// False (and nothing appended to the host buffers) when there is no device or
/// no room; the caller then appends on the host as before.
/// Make the layer's mirror hold `total` positions before a prefill starts
/// appending its sub-batches. Growing it later, part-way through a prompt, can
/// find the card full (the expert cache takes what is free), and by then the
/// cache already holds part of the chunk, so the only way out is a crash.
/// Reserving first turns that into a clean decline at the start, which the
/// caller answers with the host path. False when the card cannot hold it.
#[allow(clippy::too_many_arguments)]
pub fn kv_reserve_device(
    key: usize,
    epoch: u64,
    k_host: &KvBuf,
    v_host: &KvBuf,
    prior: usize,
    stable: usize,
    total: usize,
    nkv: usize,
    hd: usize,
) -> bool {
    if !attn_on() || !super::init() || nkv == 0 || hd == 0 {
        return false;
    }
    let reserve = kv_plan_tokens().max(total);
    let mut map = kv_map().lock().expect("kv lock");
    sync(&mut map, key, epoch, k_host, v_host, prior, stable, total, reserve, nkv, hd).is_some()
}

#[allow(clippy::too_many_arguments)]
pub fn kv_append_device(
    key: usize,
    epoch: u64,
    k_src: u64,
    v_src: u64,
    rows: usize,
    nkv: usize,
    hd: usize,
    k_host: &mut KvBuf,
    v_host: &mut KvBuf,
    prior: usize,
    stable: usize,
) -> bool {
    if !attn_on() || !super::init() || rows == 0 || nkv == 0 || hd == 0 {
        return rows == 0;
    }
    let width = k_host.width();
    let ept = nkv * hd;
    let total = prior + rows;
    let reserve = kv_plan_tokens().max(total);
    let mut map = kv_map().lock().expect("kv lock");
    let Some(e) = sync(&mut map, key, epoch, k_host, v_host, prior, stable, total, reserve, nkv, hd) else {
        return false;
    };
    let n = rows * ept;
    let eb = width.bytes();
    let off = (prior * ept * eb) as u64;
    let soff = (prior * ept / I8_BLOCK * 2) as u64;
    let w = code(width);
    let (ek, ev, eks, evs) = (e.k, e.v, e.ks, e.vs);
    let i8w = width == KvWidth::I8;
    // At 8 bits the keys are stored Hadamard-rotated per 32-dim block, exactly
    // as the host's `attn::rotate_k_i8` + `extend_f32` would store them.
    let store = |src: u64, dst: u64, sdst: u64, rotate: bool| unsafe {
        wg_kv_store(
            src as *const f32,
            (dst + off) as *mut u8,
            if i8w { (sdst + soff) as *mut u8 } else { std::ptr::null_mut() },
            n,
            w,
            (rotate && i8w) as i32,
        ) == 0
    };
    if !store(k_src, ek, eks, true) || !store(v_src, ev, evs, false) {
        e.len = prior;
        return false;
    }
    // Bring the written bytes home, so the host record is the same bits.
    let back = |dst: u64, sdst: u64, host: &mut KvBuf| -> bool {
        let mut data = vec![0u8; n * eb];
        if !super::copy_out(&mut data, dst + off) {
            return false;
        }
        match host {
            KvBuf::F32(vv) => vv.extend(
                data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            ),
            KvBuf::F16(vv) | KvBuf::BF16(vv) => {
                vv.extend(data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])))
            }
            KvBuf::I8 { .. } => {
                let mut sc = vec![0u8; n / I8_BLOCK * 2];
                if !super::copy_out(&mut sc, sdst + soff) {
                    return false;
                }
                let codes: Vec<i8> = data.into_iter().map(|b| b as i8).collect();
                let scales: Vec<u16> =
                    sc.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                host.extend_i8(&codes, &scales);
            }
            KvBuf::I4 { .. } => return false,
        }
        true
    };
    if !back(ek, eks, k_host) {
        e.len = prior;
        return false;
    }
    if !back(ev, evs, v_host) {
        // K made it home and V did not: undo K, so the two stay in step.
        k_host.truncate(prior * ept);
        e.len = prior;
        return false;
    }
    e.len = total;
    true
}

/// Time the decode kernel alone, over a synthetic mirror of `len` positions at
/// `width` (filled on the card through `wg_kv_store`, so the 8-bit codes and
/// scales are real quantizations of random data). Mean ms per call over
/// `reps`, or `None` without a device or the room.
pub fn attn_kernel_ms(
    width: KvWidth,
    len: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    reps: usize,
) -> Option<f32> {
    if !super::init() {
        return None;
    }
    let mut e = DevKv {
        k: 0,
        v: 0,
        ks: 0,
        vs: 0,
        cap: 0,
        len: 0,
        epoch: 0,
        nkv,
        hd,
        width,
    };
    // Not the planned size: exactly `len`.
    let data = width.bytes() * len * nkv * hd;
    let scales = if width == KvWidth::I8 { len * nkv * hd / I8_BLOCK * 2 } else { 0 };
    let alloc = |b: usize| if b == 0 { Some(0) } else { super::alloc(b) };
    let (Some(k), Some(v), Some(ks), Some(vs)) = (alloc(data), alloc(data), alloc(scales), alloc(scales))
    else {
        return None;
    };
    e.k = k;
    e.v = v;
    e.ks = ks;
    e.vs = vs;
    e.cap = len;
    // Fill in chunks through a device f32 staging buffer.
    let ept = nkv * hd;
    let chunk_tok = (4 << 20) / ept.max(1);
    let chunk_tok = chunk_tok.max(1);
    let stage = super::alloc(chunk_tok * ept * 4)?;
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut ok = true;
    let mut t = 0;
    while t < len && ok {
        let n = chunk_tok.min(len - t);
        for (dst, sdst) in [(e.k, e.ks), (e.v, e.vs)] {
            let xs: Vec<f32> = (0..n * ept)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 33) as f32) / 4.3e9 - 0.25
                })
                .collect();
            let bytes = unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4) };
            ok &= super::copy_in(stage, bytes);
            let off = (t * ept * width.bytes()) as u64;
            let soff = (t * ept / I8_BLOCK * 2) as u64;
            ok &= unsafe {
                wg_kv_store(
                    stage as *const f32,
                    (dst + off) as *mut u8,
                    if width == KvWidth::I8 { (sdst + soff) as *mut u8 } else { std::ptr::null_mut() },
                    n * ept,
                    code(width),
                    0,
                ) == 0
            };
        }
        t += n;
    }
    super::free_ptr(stage);
    let ms = if ok {
        let nh = nkv * group;
        let r = unsafe {
            wg_attn_decode_bench(
                e.k as *const u8,
                e.v as *const u8,
                e.ks as *const u8,
                e.vs as *const u8,
                code(width),
                len as i32,
                nh as i32,
                nkv as i32,
                group as i32,
                hd as i32,
                reps as i32,
            )
        };
        (r >= 0.0).then_some(r)
    } else {
        None
    };
    e.free();
    ms
}


/// Allocate one layer's mirror now, at `cap` positions and `width`, before
/// anything else claims the card.
///
/// The expert cache is sized to whatever VRAM is free when it is built, and
/// the device decode allocates its own buffers after that; a mirror allocated
/// lazily at the first long decode found 136 MiB missing at 128k and decoded
/// on the host at 3.7 tok/s. Reserved here — after the dense half, before the
/// expert cache — it is the allocation that cannot fail later. The entry has
/// no conversation yet (epoch 0); the first decode keeps the allocation and
/// fills it.
pub fn kv_reserve(key: usize, nkv: usize, hd: usize, width: KvWidth, cap: usize) -> bool {
    if !super::init() || cap == 0 || (width == KvWidth::I8 && hd % I8_BLOCK != 0) {
        return false;
    }
    let mut map = kv_map().lock().expect("kv lock");
    let e = map.entry(key).or_insert(DevKv {
        k: 0,
        v: 0,
        ks: 0,
        vs: 0,
        cap: 0,
        len: 0,
        epoch: 0,
        nkv,
        hd,
        width,
    });
    ensure_cap(e, cap, nkv, hd, width)
}

/// The layer's mirror, if it holds exactly this conversation's first `len`
/// positions (what [`kv_append_device`] leaves behind). For the prefill
/// attention, which reads the mirror in place.
pub fn kv_view(key: usize, epoch: u64, len: usize) -> Option<DevKvView> {
    let map = kv_map().lock().expect("kv lock");
    let e = map.get(&key)?;
    (e.k != 0 && e.epoch == epoch && e.len == len)
        .then_some(DevKvView { k: e.k, v: e.v, ks: e.ks, vs: e.vs, width: e.width, len })
}

/// What the device-resident decode needs to read one layer's mirror: the codes,
/// the 8-bit scales (0 otherwise), the width, and the positions it holds.
#[derive(Clone, Copy, Debug)]
pub struct DevKvView {
    pub k: u64,
    pub v: u64,
    pub ks: u64,
    pub vs: u64,
    pub width: KvWidth,
    pub len: usize,
}

impl DevKvView {
    /// The width code the device kernels take.
    pub fn code(&self) -> i32 {
        code(self.width)
    }
}

/// Device-resident decode: append one position whose K and V rows are already
/// on the card (`k_new`, `v_new`, `nkv * hd` f32 each, K after its norm and
/// RoPE), and return the layer's mirror with `len_before + 1` positions.
///
/// The mirror is at the cache's own width. If it is not exactly the host's
/// first `len_before` positions of this conversation (first use, a reset, a
/// promoted record, a rewind past `stable`, growth past its capacity), it is
/// rebuilt from `k_host`/`v_host` — the host buffers' own bytes, no widening —
/// at the planned capacity. The new row is then stored with `wg_d_kv_store`,
/// enqueued on the compute stream with no host sync, so it orders before the
/// attention that reads it. At 8 bits the key is rotated on the way in, and the
/// caller must rotate its query (`dev::rotq`); the row the host appends after
/// the step must be stored the same way (`attn::rotate_k_i8` + `extend_f32`),
/// which gives the same bits as the card's.
#[allow(clippy::too_many_arguments)]
pub fn kv_decode_append(
    key: usize,
    epoch: u64,
    nkv: usize,
    hd: usize,
    len_before: usize,
    k_new: u64,
    v_new: u64,
    k_host: &KvBuf,
    v_host: &KvBuf,
    stable: usize,
) -> Option<DevKvView> {
    if !super::init() || nkv == 0 || hd == 0 {
        return None;
    }
    let width = k_host.width();
    let ept = nkv * hd;
    let len = len_before + 1;
    let reserve = kv_plan_tokens().max(len);
    let mut map = kv_map().lock().expect("kv lock");
    let e = sync(&mut map, key, epoch, k_host, v_host, len_before, stable, len, reserve, nkv, hd)?;
    let eb = width.bytes();
    let off = (len_before * ept * eb) as u64;
    let soff = (len_before * ept / I8_BLOCK * 2) as u64;
    let i8w = width == KvWidth::I8;
    let w = code(width);
    let store = |src: u64, dst: u64, sdst: u64, rotate: bool| unsafe {
        wg_d_kv_store(
            src as *const f32,
            (dst + off) as *mut u8,
            if i8w { (sdst + soff) as *mut u8 } else { std::ptr::null_mut() },
            ept,
            w,
            (rotate && i8w) as i32,
        ) == 0
    };
    if !store(k_new, e.k, e.ks, true) || !store(v_new, e.v, e.vs, false) {
        e.len = 0;
        return None;
    }
    e.len = len;
    Some(DevKvView { k: e.k, v: e.v, ks: e.ks, vs: e.vs, width, len })
}

/// Speculative verification: append the next position to a mirror that is
/// already exactly `len_before` positions of this conversation, with nothing
/// read from the host.
///
/// A verification pass appends `k + 1` rows in one step, and the host cache
/// only receives them when the step ends, so [`kv_decode_append`] (which checks
/// the host holds `len_before` positions) can serve the first row only. The
/// rows after it extend the mirror the first row just synchronized. `None` —
/// the caller falls back — whenever the mirror is not that exact prefix.
#[allow(clippy::too_many_arguments)]
pub fn kv_decode_append_next(
    key: usize,
    epoch: u64,
    nkv: usize,
    hd: usize,
    len_before: usize,
    k_new: u64,
    v_new: u64,
) -> Option<DevKvView> {
    if !super::init() || nkv == 0 || hd == 0 {
        return None;
    }
    let mut map = kv_map().lock().expect("kv lock");
    let e = map.get_mut(&key)?;
    if e.k == 0 || e.epoch != epoch || e.nkv != nkv || e.hd != hd || e.len != len_before || e.cap < len_before + 1 {
        return None;
    }
    let width = e.width;
    let ept = nkv * hd;
    let eb = width.bytes();
    let off = (len_before * ept * eb) as u64;
    let soff = (len_before * ept / I8_BLOCK * 2) as u64;
    let i8w = width == KvWidth::I8;
    let w = code(width);
    let store = |src: u64, dst: u64, sdst: u64, rotate: bool| unsafe {
        wg_d_kv_store(
            src as *const f32,
            (dst + off) as *mut u8,
            if i8w { (sdst + soff) as *mut u8 } else { std::ptr::null_mut() },
            ept,
            w,
            (rotate && i8w) as i32,
        ) == 0
    };
    if !store(k_new, e.k, e.ks, true) || !store(v_new, e.v, e.vs, false) {
        e.len = 0;
        return None;
    }
    e.len = len_before + 1;
    Some(DevKvView { k: e.k, v: e.v, ks: e.ks, vs: e.vs, width, len: e.len })
}
