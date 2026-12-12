//! The CUDA backend: the real device.
//!
//! `build.rs` compiles `bench/weaver_gpu.cu` and defines `cfg(cuda)` only when
//! nvcc is there, so this file exists only in a CUDA build; the CPU-only build
//! gets `super::stub` instead, which answers the same surface with "no GPU".
//!
//! What lives here is the device's *own* machinery: the lifecycle (is there a
//! card, how much memory, allocate, copy, free) and the re-exports of the
//! four pieces that do the work:
//!
//! * `ffi` — the raw C++ shim. One declaration per kernel, one caller each.
//! * `mirror` — the resident-weight mirror: which host tensors are on the card.
//! * `kernels` — the GEMV kernels themselves.
//! * `kv` — the device KV mirror, for long-context decode.
//! * `prof` — where the time goes, by category.

pub mod dev;
mod ffi;
mod kernels;
mod kv;
mod mirror;
mod pf;
mod prefill;
mod prof;

pub use kernels::{
    gemm_min_rows, gemv, gemv_bf16, matmul, matmul_bf16, q4_gemm, q4_gemm_expert, q4_gemm_selftest, q4_gemm_selftest_mode, q4_gemv,
    q4_gemv_batch, q4_gemv_batch_x, q4_gemv_expert, q4_matvec,
    q4_matvec_bf16, q4_matvec_many_bf16, q4_register, q4_register_bf16,
};
pub use pf::*;
pub use kv::{
    attn_bytes, attn_decode, attn_kernel_ms, fa_fits, kv_append_device, kv_reserve_device, kv_decode_append, kv_decode_append_next, kv_plan,
    kv_plan_tokens, kv_reserve, kv_view, mirror_bytes, set_attn_kernel, DevKvView,
};
pub use prefill::{
    attn_prefill, attn_prefill_mirror, attn_prefill_with, expert_mlp_q4_dev, experts_mlp_q4,
    experts_mlp_q4_acc, gdn_layer_prefill, gdn_layer_runs, gqa_layer_prefill, gqa_layer_runs,
    kv_append_rows, q4_device_of, Q4Dev,
    gdn_prefill, gdn_prefill_with, grouped_launches, moe_begin, moe_end, prefill_min_rows,
    prefill_release, router_gemm, HostPin,
    moe_abandon, moe_begin_dev, moe_end_dev, rs_add_host, test_refusal_pending, test_refuse_grouped, rs_begin, rs_download, rs_end, rs_norm, rs_upload, rs_upload_normed, set_gdn_sig,
    rs_normed_host, rs_ptrs, sgemm_xdev, RsIo,
};
pub use mirror::{alias, forget, q4_resident, resident, resident_bytes, to_bf16, upload, upload_bf16, upload_bf16_raw};
pub use prof::{
    prof_names, prof_totals, PROF_BATCH, PROF_BATCH_X, PROF_BF16, PROF_CATS, PROF_COPY, PROF_F32,
    PROF_Q4_DENSE, PROF_Q4_EXPERT,
};

use std::sync::OnceLock;

use ffi::{wg_alloc, wg_copy_in, wg_copy_wait, wg_copy_out, wg_count, wg_free, wg_init, wg_last_error, wg_mem_info, wg_sync};

/// What the CUDA runtime sees, for `weaver doctor`; see [`Probe`].
pub fn probe() -> super::Probe {
    let mut name = [0 as std::ffi::c_char; 256];
    let (mut major, mut minor, mut driver, mut runtime, mut total) = (0, 0, 0, 0, 0i64);
    let n = unsafe {
        ffi::wg_probe(name.as_mut_ptr(), name.len() as i32, &mut major, &mut minor, &mut driver, &mut runtime, &mut total)
    };
    let text = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
    super::Probe {
        built_with_cuda: true,
        devices: n.max(0),
        error: (n <= 0).then_some(text.clone()),
        name: (n > 0).then_some(text),
        sm: (major, minor),
        driver,
        runtime,
        total_bytes: total.max(0) as u64,
    }
}

/// Run this thread's CUDA calls on the chosen card. Every helper thread that
/// touches the GPU calls it first: the current device is per thread.
pub fn bind_thread() {
    if init() {
        unsafe { ffi::wg_bind_thread() }
    }
}

// --- a second card as an expert tier (see `wg_peer_moe`) -------------------

/// Open card `dev` as the expert tier beside the main card. `dev` may be the
/// main card itself (a separate stream and arena: tests the path on one GPU).
pub fn peer_init(dev: i32) -> bool {
    init() && unsafe { ffi::wg_peer_init(dev) } == 0
}

/// Free memory on the peer card, once it is open.
pub fn peer_free_bytes() -> Option<u64> {
    let (mut f, mut t) = (0i64, 0i64);
    (unsafe { ffi::wg_peer_mem_info(&mut f, &mut t) } == 0).then_some(f.max(0) as u64)
}

pub fn peer_alloc(bytes: usize) -> Option<u64> {
    let p = unsafe { ffi::wg_peer_alloc(bytes) };
    (!p.is_null()).then_some(p as u64)
}

/// Host bytes into peer memory.
pub fn peer_copy_in(dst: u64, src: &[u8]) -> bool {
    unsafe { ffi::wg_peer_copy_in(dst as *mut u8, src.as_ptr(), src.len()) == 0 }
}

/// Main-card memory into peer memory, after the main stream's queued work.
pub fn peer_from_main(dst: u64, src: u64, bytes: usize) -> bool {
    unsafe { ffi::wg_peer_from_main(dst as *mut u8, src as *const u8, bytes) == 0 }
}

/// Queue the experts `tab` (per expert: gate q/s, up q/s, down q/s addresses on
/// the peer) on the main-card row `x0`, weighted by `w`. Returns at once.
pub fn peer_moe(x0: u64, tab: &[[u64; 6]], w: &[f32], hidden: usize, inter: usize, group: usize) -> bool {
    if tab.is_empty() || tab.len() != w.len() || !group.is_power_of_two() {
        return false;
    }
    unsafe {
        ffi::wg_peer_moe(
            x0 as *const f32,
            tab.as_ptr() as *const u64,
            w.as_ptr(),
            tab.len() as i32,
            hidden as i32,
            inter as i32,
            group.trailing_zeros() as i32,
        ) == 0
    }
}

/// The main stream waits for the peer's sum and adds it into `acc`.
pub fn peer_join(acc: u64, hidden: usize) -> bool {
    unsafe { ffi::wg_peer_join(acc as *mut f32, hidden as i32) == 0 }
}

/// Whether the card in use has sm_80's tensor-core shapes. False on sm_75
/// (RTX 20, GTX 16, T4), where the int8 GEMM and the TF32 scan are not run.
pub fn has_sm80() -> bool {
    init() && unsafe { ffi::wg_has_sm80() } != 0
}

/// Device count, 0 when there is no usable GPU.
pub fn device_count() -> i32 {
    unsafe { wg_count() }
}

/// Every card the runtime sees. Measuring a card's free memory opens and
/// closes a context on it, so with one card nothing is measured here.
pub fn cards() -> Vec<super::Card> {
    let n = device_count();
    (0..n)
        .filter_map(|i| {
            let mut name = [0 as std::ffi::c_char; 256];
            let (mut major, mut minor, mut total, mut free) = (0, 0, 0i64, -1i64);
            let rc = unsafe {
                ffi::wg_device_info(i, name.as_mut_ptr(), name.len() as i32, &mut major, &mut minor, &mut total, &mut free)
            };
            (rc == 0).then(|| super::Card {
                index: i,
                name: unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned(),
                sm: (major, minor),
                total_bytes: total.max(0) as u64,
                free_bytes: (free >= 0).then_some(free as u64),
            })
        })
        .collect()
}

static READY: OnceLock<bool> = OnceLock::new();
static CHOSEN: OnceLock<i32> = OnceLock::new();

/// The card the engine runs on (see [`super::choose_card`]).
pub fn chosen_card() -> i32 {
    *CHOSEN.get_or_init(|| {
        let wanted = super::wanted_card();
        if wanted.is_some() || device_count() <= 1 {
            return wanted.unwrap_or(0);
        }
        super::choose_card(&cards(), None)
    })
}

pub fn init() -> bool {
    *READY.get_or_init(|| unsafe { wg_init(chosen_card()) == 0 })
}

pub fn last_error() -> String {
    unsafe {
        let p = wg_last_error();
        if p.is_null() {
            "unknown".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// `(free, total)` device memory in bytes.
pub fn mem_info() -> Option<(i64, i64)> {
    let (mut f, mut t) = (0i64, 0i64);
    let rc = unsafe { wg_mem_info(&mut f, &mut t) };
    (rc == 0).then_some((f, t))
}

pub fn sync() {
    unsafe {
        wg_sync();
    }
}

/// Allocate device memory owned by the caller (the pager's expert slots).
///
/// Returns a raw device address. Slots are allocated once and refilled; a
/// `cudaMalloc` per 2.4 MB expert miss would cost more than the disk read.
pub fn alloc(bytes: usize) -> Option<u64> {
    if bytes == 0 || !init() {
        return None;
    }
    let p = unsafe { wg_alloc(bytes) };
    (!p.is_null()).then_some(p as u64)
}

pub fn free_ptr(p: u64) {
    if p != 0 {
        unsafe { wg_free(p as *mut u8) }
    }
}

/// Device → device copy, queued on the compute stream after the current work.
pub fn copy_d2d(dst: u64, src: u64, bytes: usize) -> bool {
    if dst == 0 || src == 0 || bytes == 0 || !init() {
        return false;
    }
    unsafe { ffi::wg_copy_d2d(dst as *mut u8, src as *const u8, bytes) == 0 }
}

/// Host → device copy into an existing slot.
pub fn copy_in(dst: u64, src: &[u8]) -> bool {
    if dst == 0 || src.is_empty() {
        return false;
    }
    let t0 = std::time::Instant::now();
    let rc = unsafe { wg_copy_in(dst as *mut u8, src.as_ptr(), src.len()) };
    prof::prof_add(prof::PROF_COPY, t0.elapsed().as_nanos() as u64, src.len());
    rc == 0
}

/// A pager reader's blocking copy: on this thread's own stream, so readers do
/// not wait for each other. `pinned`: `src` is page-locked and goes straight to
/// DMA (no staging `memcpy`).
pub fn copy_in_reader(dst: u64, src: &[u8], pinned: bool) -> bool {
    if dst == 0 || src.is_empty() {
        return false;
    }
    let t0 = std::time::Instant::now();
    let rc = unsafe { ffi::wg_copy_in_reader(dst as *mut u8, src.as_ptr(), src.len(), pinned as i32) };
    prof::prof_add(prof::PROF_COPY, t0.elapsed().as_nanos() as u64, src.len());
    rc == 0
}

/// Queue a batch of host → device copies, then [`copy_wait`] once. Each copy
/// stages through a pinned ring buffer, so a batch is one DMA queue and one
/// sync instead of a pageable copy and a sync per blob.
pub fn copy_in_async(dst: u64, src: &[u8]) -> bool {
    if dst == 0 || src.is_empty() {
        return false;
    }
    unsafe { ffi::wg_copy_in_async(dst as *mut u8, src.as_ptr(), src.len()) == 0 }
}

/// Page-lock `[p, p+bytes)` (a buffer the caller keeps alive until
/// [`host_unregister`]). Counts against the machine's RAM, not RLIMIT_MEMLOCK.
pub fn host_register(p: *mut u8, bytes: usize) -> bool {
    init() && unsafe { ffi::wg_host_register(p, bytes) == 0 }
}

pub fn host_unregister(p: *mut u8) {
    unsafe { ffi::wg_host_unregister(p) }
}

/// Queue a copy from page-locked `src` (see [`host_register`]) into the slot at
/// `dst`: a straight DMA, no staging. Retire with [`copy_wait`].
///
/// # Safety
/// `src` must stay registered and unmodified until the wait.
pub unsafe fn copy_in_pinned(dst: u64, src: *const u8, bytes: usize) -> bool {
    dst != 0 && bytes != 0 && unsafe { ffi::wg_copy_in_direct(dst as *mut u8, src, bytes) == 0 }
}

/// Queue a copy of the slot at `src` into page-locked `dst`, ordered before any
/// later queued copy. Retire with [`copy_wait`].
///
/// # Safety
/// `dst` must stay registered and unread until the wait.
pub unsafe fn copy_out_pinned(dst: *mut u8, src: u64, bytes: usize) -> bool {
    src != 0 && bytes != 0 && unsafe { ffi::wg_copy_out_async(dst, src as *const u8, bytes) == 0 }
}

/// Wait for the copies queued by [`copy_in_async`].
pub fn copy_wait() -> bool {
    unsafe { wg_copy_wait() == 0 }
}

/// Device → host copy, the return leg of [`copy_in`].
///
/// The KV tier demotes whole conversations into device memory and has to be
/// able to bring them back; without this the "VRAM tier" could only ever be
/// a write-only parking lot, so a promoted blob would silently fall through
/// to the disk copy instead of being fast.
pub fn copy_out(dst: &mut [u8], src: u64) -> bool {
    if src == 0 || dst.is_empty() {
        return false;
    }
    let rc = unsafe { wg_copy_out(dst.as_mut_ptr(), src as *const u8, dst.len()) };
    rc == 0
}

pub fn release_all() {
    mirror::release_mirrors();
    kernels::release_q4();
    kv::attn_release();
    prefill::prefill_release();
}

#[cfg(test)]
mod tests {
    /// A failed allocation is handled by its caller (it returns `None` and the
    /// caller falls back), so it must not linger in CUDA's last-error slot and
    /// make the next, successful, sync report failure. That is what turned a
    /// handled "no room for the KV mirror" into a panic in the GatedDeltaNet
    /// state readback when decoding past the planned context.
    #[test]
    fn a_failed_allocation_does_not_poison_the_next_sync() {
        if !super::init() {
            return; // no device: nothing to poison
        }
        assert!(super::dev::sync(), "the device must be healthy before the test");
        // 64 TiB: no card has it, so this fails with cudaErrorMemoryAllocation.
        assert!(super::alloc(1usize << 46).is_none(), "a 64 TiB allocation succeeded");
        assert!(
            super::dev::sync(),
            "a handled allocation failure was reported by the next sync: {}",
            super::last_error()
        );
    }
}

pub use ffi::{LoopExpertDev, LoopGroupDev};

/// One routed-MoE application of a depth-mixed (Inkling 2) layer on the card:
/// `out = sum_e w_e * down_e(act(gate_up_e(x)))` over `tab`, with the experts
/// in their stored NVFP4 (`fmt` 0) or MXFP8 (`fmt` 1) encoding.
pub fn loop_moe(fmt: i32, tab: &[LoopExpertDev], d: usize, inter: usize, gate_cap: f32, up_cap: f32, x: &[f32], out: &mut [f32]) -> bool {
    if tab.is_empty() || x.len() < d || out.len() < d || !init() {
        return false;
    }
    let rc = unsafe {
        ffi::wg_loop_moe(fmt, tab.as_ptr(), tab.len() as i32, d as i32, inter as i32, gate_cap, up_cap, x.as_ptr(), out.as_mut_ptr())
    };
    rc == 0
}

/// Stage a chunk's rows for grouped expert launches (see `wg_loop_rows_begin`).
#[allow(clippy::too_many_arguments)]
pub fn loop_rows_begin(x: &[f32], n: usize, d: usize, inter: usize, k: usize, x_index: &[i32], wts: &[f32], asg: &[i32]) -> bool {
    if !init() || x.len() < n * d || x_index.len() < n * k || wts.len() < n * k || asg.len() < n * k {
        return false;
    }
    unsafe { ffi::wg_loop_rows_begin(x.as_ptr(), n as i32, d as i32, inter as i32, k as i32, x_index.as_ptr(), wts.as_ptr(), asg.as_ptr()) == 0 }
}

/// Run resident expert groups; synchronises before returning.
pub fn loop_rows_groups(fmt: i32, groups: &[LoopGroupDev], d: usize, inter: usize, gc: f32, uc: f32) -> bool {
    groups.is_empty() || unsafe { ffi::wg_loop_rows_groups(fmt, groups.as_ptr(), groups.len() as i32, d as i32, inter as i32, gc, uc) == 0 }
}

/// Sum each row's assignments in router order and bring the rows home.
pub fn loop_rows_end(n: usize, k: usize, d: usize, out: &mut [f32]) -> bool {
    out.len() >= n * d && unsafe { ffi::wg_loop_rows_end(n as i32, k as i32, d as i32, out.as_mut_ptr()) == 0 }
}

/// Inkling 2 attention for `n` rows over a device KV ring, f16 or 4-bit packed
/// (see `wg_loop_attn`). `geom` is `(heads, kv_heads, head_dim, d_rel, extent,
/// window (0 = full), cap, pos0, first_kept, q4)`.
#[allow(clippy::too_many_arguments)]
pub fn loop_attn(q: &[f32], r: &[f32], sink: &[f32], kc: u64, vc: u64, table: u64, n: usize, geom: [usize; 10], scale: f32, ctx: &mut [f32]) -> bool {
    let [h, kvh, hd, dr, ext, window, cap, pos0, first_kept, q4] = geom;
    if kc == 0 || vc == 0 || table == 0 || ctx.len() < n * h * hd {
        return false;
    }
    let rc = unsafe {
        ffi::wg_loop_attn(
            q.as_ptr(), r.as_ptr(), sink.as_ptr(), kc as *const u8, vc as *const u8, table as *const f32,
            n as i32, h as i32, kvh as i32, hd as i32, dr as i32, ext as i32, window as i32, cap as i32,
            pos0 as i32, first_kept as i32, scale, ctx.as_mut_ptr(), q4 as i32,
        )
    };
    if rc != 0 {
        INK_ATTN_RC.store(rc, std::sync::atomic::Ordering::Relaxed);
    }
    rc == 0
}

/// Copy KV bytes into device memory at `dst` (synchronous).
pub fn loop_kv_put(dst: u64, src: &[u8]) -> bool {
    dst != 0 && (src.is_empty() || unsafe { ffi::wg_loop_kv_put(dst as *mut u8, src.as_ptr(), src.len()) == 0 })
}

static INK_ATTN_RC: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// The last refusal code of [`loop_attn`] (see `wg_loop_attn`).
pub fn loop_attn_rc() -> i32 {
    INK_ATTN_RC.load(std::sync::atomic::Ordering::Relaxed)
}

/// Grouped expert GEMMs on the tensor cores (`true`, the default) or the scalar
/// kernel.
pub fn loop_set_tc(on: bool) {
    if init() {
        unsafe { ffi::wg_loop_set_tc(on as i32) }
    }
}

/// Key-tiled attention everywhere (`true`) or one warp per (row, head).
pub fn loop_set_attn_tiled(on: bool) {
    loop_set_attn_policy(on as i32);
}

/// The streaming decode kernel on 4-bit rings (default on); off runs the tiled / split kernels,
/// for A/B inside one process.
pub fn loop_set_attn_dec(on: bool) {
    if init() {
        unsafe { ffi::wg_loop_set_attn_dec(on as i32) }
    }
}

/// 2: key-tiled on window layers only (the default); 1: everywhere; 0: never.
pub fn loop_set_attn_policy(p: i32) {
    if init() {
        unsafe { ffi::wg_loop_set_attn_tiled(p) }
    }
}
