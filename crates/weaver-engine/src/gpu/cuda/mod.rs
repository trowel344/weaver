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
mod prefill;
mod prof;

pub use kernels::{
    gemm_min_rows, gemv, gemv_bf16, matmul, matmul_bf16, q4_gemm, q4_gemm_expert, q4_gemv,
    q4_gemv_batch, q4_gemv_batch_x, q4_gemv_expert, q4_matvec,
    q4_matvec_bf16, q4_register, q4_register_bf16,
};
pub use kv::{
    attn_bytes, attn_decode, attn_kernel_ms, kv_append_device, kv_decode_append, kv_decode_append_next, kv_plan,
    kv_plan_tokens, kv_reserve, kv_view, mirror_bytes, set_attn_kernel, DevKvView,
};
pub use prefill::{
    attn_prefill, attn_prefill_mirror, attn_prefill_with, expert_mlp_q4_dev, experts_mlp_q4,
    experts_mlp_q4_acc, gdn_layer_prefill, gdn_layer_runs, gqa_layer_prefill, gqa_layer_runs,
    kv_append_rows, q4_device_of, Q4Dev,
    gdn_prefill, gdn_prefill_with, grouped_launches, moe_begin, moe_end, prefill_min_rows,
    prefill_release, router_gemm, HostPin,
    moe_abandon, moe_begin_dev, moe_end_dev, rs_add_host, test_refusal_pending, test_refuse_grouped, rs_begin, rs_download, rs_end, rs_norm,
    rs_normed_host, rs_ptrs, sgemm_xdev, RsIo,
};
pub use mirror::{alias, forget, resident, resident_bytes, to_bf16, upload, upload_bf16, upload_bf16_raw};
pub use prof::{
    prof_names, prof_totals, PROF_BATCH, PROF_BATCH_X, PROF_BF16, PROF_CATS, PROF_COPY, PROF_F32,
    PROF_Q4_DENSE, PROF_Q4_EXPERT,
};

use std::sync::OnceLock;

use ffi::{wg_alloc, wg_copy_in, wg_copy_out, wg_count, wg_free, wg_init, wg_last_error, wg_mem_info, wg_sync};

/// Device count, 0 when there is no usable GPU.
pub fn device_count() -> i32 {
    unsafe { wg_count() }
}

static READY: OnceLock<bool> = OnceLock::new();

pub fn init() -> bool {
    *READY.get_or_init(|| unsafe { wg_init(0) == 0 })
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

pub use ffi::InkExpertDev;

/// One routed-MoE application of a depth-mixed (Inkling 2) layer on the card:
/// `out = sum_e w_e * down_e(act(gate_up_e(x)))` over `tab`, with the experts
/// in their stored NVFP4 (`fmt` 0) or MXFP8 (`fmt` 1) encoding.
pub fn ink_moe(fmt: i32, tab: &[InkExpertDev], d: usize, inter: usize, gate_cap: f32, up_cap: f32, x: &[f32], out: &mut [f32]) -> bool {
    if tab.is_empty() || x.len() < d || out.len() < d || !init() {
        return false;
    }
    let rc = unsafe {
        ffi::wg_ink_moe(fmt, tab.as_ptr(), tab.len() as i32, d as i32, inter as i32, gate_cap, up_cap, x.as_ptr(), out.as_mut_ptr())
    };
    rc == 0
}
