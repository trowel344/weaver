//! The raw FFI shim: the C++ side of the engine.
//!
//! Every function declared here is implemented in the CUDA translation unit
//! `build.rs` compiles (`bench/weaver_gpu.cu`), and nothing in Rust may
//! reinterpret what they promise — a kernel that reads a scale at the wrong
//! offset still returns finite, plausibly-scaled numbers, so the only thing
//! standing between a bug and a bad benchmark day is that each of these has
//! exactly one caller and one documented contract.
//!
//! Hence one file, and the declarations are `pub(crate)` rather than `pub`:
//! the surface the engine programs against is the safe wrapper in
//! `super::kernels` and `super::kv`, not these.

extern "C" {
    pub(crate) fn wg_init(device: i32) -> i32;
    pub(crate) fn wg_count() -> i32;
    pub(crate) fn wg_mem_info(free_bytes: *mut i64, total_bytes: *mut i64) -> i32;
    pub(crate) fn wg_upload(host: *const u8, bytes: usize) -> *mut u8;
    pub(crate) fn wg_upload_bf16(host: *const u16, n: usize) -> *mut u8;
    pub(crate) fn wg_release(p: *mut u8);
    pub(crate) fn wg_gemv_bf16(
        w: *const u16,
        rows: i32,
        cols: i32,
        x: *const f32,
        out: *mut f32,
        bias: *const f32,
    ) -> i32;
    pub(crate) fn wg_gemv(
        w: *const f32,
        rows: i32,
        cols: i32,
        x: *const f32,
        out: *mut f32,
        bias: *const f32,
    ) -> i32;
    pub(crate) fn wg_sync() -> i32;
    pub(crate) fn wg_last_error() -> *const std::ffi::c_char;
    pub(crate) fn wg_alloc(bytes: usize) -> *mut u8;
    pub(crate) fn wg_free(p: *mut u8);
    pub(crate) fn wg_copy_in(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_copy_out(host: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_gemv_q4(
        w: *const u8,
        scales: *const f32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        out: *mut f32,
        bias: *const f32,
    ) -> i32;
    pub(crate) fn wg_gemv_q4_batch(
        q: *const u64,
        s: *const u64,
        n: i32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        out: *mut f32,
    ) -> i32;
    pub(crate) fn wg_gemv_q4_batch_x(
        q: *const u64,
        s: *const u64,
        n: i32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        out: *mut f32,
    ) -> i32;
    pub(crate) fn wg_attn_decode(
        q: *const f32,
        kc: *const u8,
        vc: *const u8,
        len: i32,
        nh: i32,
        nkv: i32,
        group: i32,
        hd: i32,
        stride: i32,
        scale: f32,
        gated: i32,
        out: *mut f32,
    ) -> i32;
}
