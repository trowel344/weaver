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
    pub(crate) fn wg_has_sm80() -> i32;
    pub(crate) fn wg_fa_fits(hd: i32, kvtype: i32) -> i32;
    pub(crate) fn wg_bind_thread();
    pub(crate) fn wg_peer_init(dev: i32) -> i32;
    pub(crate) fn wg_peer_mem_info(free_bytes: *mut i64, total_bytes: *mut i64) -> i32;
    pub(crate) fn wg_peer_alloc(bytes: usize) -> *mut u8;
    pub(crate) fn wg_peer_copy_in(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_peer_from_main(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_peer_moe(
        x0: *const f32,
        tab: *const u64,
        w: *const f32,
        m: i32,
        hidden: i32,
        inter: i32,
        log2group: i32,
    ) -> i32;
    pub(crate) fn wg_peer_join(acc: *mut f32, hidden: i32) -> i32;
    pub(crate) fn wg_device_info(
        i: i32,
        name: *mut std::ffi::c_char,
        name_len: i32,
        major: *mut i32,
        minor: *mut i32,
        total: *mut i64,
        free_bytes: *mut i64,
    ) -> i32;
    pub(crate) fn wg_probe(
        name: *mut std::ffi::c_char,
        name_len: i32,
        major: *mut i32,
        minor: *mut i32,
        driver: *mut i32,
        runtime: *mut i32,
        total_bytes: *mut i64,
    ) -> i32;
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
    pub(crate) fn wg_loop_rows_begin(
        x: *const f32,
        n: i32,
        d: i32,
        inter: i32,
        k: i32,
        x_index: *const i32,
        wts: *const f32,
        asg: *const i32,
    ) -> i32;
    pub(crate) fn wg_loop_rows_groups(fmt: i32, groups: *const LoopGroupDev, g: i32, d: i32, inter: i32, gc: f32, uc: f32) -> i32;
    pub(crate) fn wg_loop_rows_end(n: i32, k: i32, d: i32, out: *mut f32) -> i32;
    pub(crate) fn wg_loop_attn(
        q: *const f32,
        r: *const f32,
        sink: *const f32,
        kc: *const u8,
        vc: *const u8,
        table: *const f32,
        n: i32,
        h: i32,
        kvh: i32,
        hd: i32,
        dr: i32,
        ext: i32,
        window: i32,
        cap: i32,
        pos0: i32,
        first_kept: i32,
        scale: f32,
        ctx: *mut f32,
        q4: i32,
    ) -> i32;
    pub(crate) fn wg_loop_kv_put(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_loop_set_tc(on: i32);
    pub(crate) fn wg_loop_set_attn_tiled(on: i32);
    pub(crate) fn wg_loop_set_attn_dec(on: i32);
    pub(crate) fn wg_loop_moe(
        fmt: i32,
        tab: *const LoopExpertDev,
        n: i32,
        d: i32,
        inter: i32,
        gate_cap: f32,
        up_cap: f32,
        x: *const f32,
        out: *mut f32,
    ) -> i32;
    // Inkling 2 device-resident decode (see the `ink` section of weaver_gpu.cu).
    pub(crate) fn wg_ink_mix(src: *const f32, nsrc: i32, d: i32, queries: *const f32, nq: i32, normv: i32, nw: *const f32, eps: f32, out: *mut f32) -> i32;
    pub(crate) fn wg_ink_rmsw(x: *const f32, w: *const f32, d: i32, nv: i32, eps: f32, out: *mut f32) -> i32;
    pub(crate) fn wg_ink_cat(dest: *const f32, msg: *const f32, d: i32, cat: *mut f32) -> i32;
    pub(crate) fn wg_ink_ctrl_comb(dest: *const f32, msg: *const f32, g: *const f32, f: *const f32, d: i32, nw: *const f32, eps: f32, out: *mut f32) -> i32;
    pub(crate) fn wg_ink_conv_static(x: *const f32, hist: *mut f32, w: *const f32, c: i32, width: i32, mode: i32, out: *mut f32) -> i32;
    pub(crate) fn wg_ink_qkv(
        h: i32, kvh: i32, hd: i32, dr: i32, width: i32, dynamic: i32, q4: i32, value_norm: i32, qk_clip: f32, rel_clip: f32, tau: f32, eps: f32,
        slot: i32, cap: i32, q: *mut f32, qscale: *const f32, r: *mut f32, rscale: *const f32, kraw: *const f32, vraw: *const f32,
        genk: *const f32, genv: *const f32, kw: *const f32, vw: *const f32, khist: *mut f32, vhist: *mut f32, kring: *mut u8, vring: *mut u8,
    ) -> i32;
    pub(crate) fn wg_ink_attn(
        q: *const f32, r: *const f32, sink: *const f32, kc: *const u8, vc: *const u8, table: *const f32, h: i32, kvh: i32, hd: i32, dr: i32,
        ext: i32, window: i32, cap: i32, pos0: i32, first_kept: i32, scale: f32, ctx: *mut f32, q4: i32,
    ) -> i32;
    pub(crate) fn wg_ink_gate(ctx: *mut f32, gate: *const f32, n: i32) -> i32;
    pub(crate) fn wg_ink_route(scores: *const f32, b0: *const f32, b1: *const f32, b2: *const f32, nvec: i32, ne: i32, k: i32, scale: f32, use_bias: i32, out: *mut u32) -> i32;
    pub(crate) fn wg_ink_softcap(x: *mut f32, n: i32, unpadded: i32, cap: f32) -> i32;
    pub(crate) fn wg_ink_moe(fmt: i32, tab: *const LoopExpertDev, n: i32, d: i32, inter: i32, gc: f32, uc: f32, x: *const f32, out: *mut f32) -> i32;
    pub(crate) fn wg_copy_in(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_copy_in_reader(dst: *mut u8, host: *const u8, bytes: usize, pinned: i32) -> i32;
    pub(crate) fn wg_copy_d2d(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_copy_in_async(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_copy_wait() -> i32;
    pub(crate) fn wg_copy_in_direct(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_copy_out_async(host: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_host_register(p: *mut u8, bytes: usize) -> i32;
    pub(crate) fn wg_host_unregister(p: *mut u8);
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
    pub(crate) fn wg_gemv_q4_many(
        n: i32,
        q: *const u64,
        s: *const u64,
        rows: *const i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        out: *mut f32,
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
    pub(crate) fn wg_gemm_q4_selftest(
        rows: i32,
        cols: i32,
        n: i32,
        log2group: i32,
        iters: i32,
        ms_v1: *mut f32,
        ms_v2: *mut f32,
        mismatches: *mut i64,
    ) -> i32;
    pub(crate) fn wg_gemm_q4_selftest_mode(
        rows: i32,
        cols: i32,
        n: i32,
        log2group: i32,
        iters: i32,
        mode: i32,
        outliers: i32,
        ms_v2: *mut f32,
        ms_new: *mut f32,
        err: *mut f64,
    ) -> i32;
    pub(crate) fn wg_gemm_q4(
        w: *const u8,
        scales: *const f32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        n: i32,
        out: *mut f32,
        bias: *const f32,
    ) -> i32;
    pub(crate) fn wg_gemm_bf16(
        w: *const u16,
        rows: i32,
        cols: i32,
        x: *const f32,
        n: i32,
        out: *mut f32,
        bias: *const f32,
    ) -> i32;
    pub(crate) fn wg_attn_decode(
        q: *const f32,
        kc: *const u8,
        vc: *const u8,
        ks: *const u8,
        vs: *const u8,
        width: i32,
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

    // --- device-resident decode: enqueue only, device pointers ---------------
    pub(crate) fn wg_host_alloc(bytes: usize) -> *mut u8;
    pub(crate) fn wg_host_free(p: *mut u8);
    pub(crate) fn wg_d_gemv_q4(
        w: *const u8,
        scales: *const f32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        out: *mut f32,
    ) -> i32;
    pub(crate) fn wg_d_gemv_q4_n(
        w: *const u8,
        scales: *const f32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        xs: i32,
        out: *mut f32,
        os: i32,
        n: i32,
    ) -> i32;
    pub(crate) fn wg_d_gemv_bf16(w: *const u16, rows: i32, cols: i32, x: *const f32, out: *mut f32) -> i32;
    pub(crate) fn wg_d_gemv_f32(w: *const f32, rows: i32, cols: i32, x: *const f32, out: *mut f32) -> i32;
    pub(crate) fn wg_d_bias(out: *mut f32, bias: *const f32, rows: i32) -> i32;
    pub(crate) fn wg_d_rmsnorm(
        x: *const f32,
        out: *mut f32,
        w: *const f32,
        n: i32,
        rows: i32,
        stride: i32,
        eps: f32,
    ) -> i32;
    pub(crate) fn wg_d_rope(x: *mut f32, nheads: i32, stride: i32, cs: *const f32, half: i32) -> i32;
    pub(crate) fn wg_d_axpy(y: *mut f32, x: *const f32, a: f32, n: i32) -> i32;
    pub(crate) fn wg_d_sig_axpy(y: *mut f32, x: *const f32, c: *const f32, n: i32) -> i32;
    pub(crate) fn wg_d_silu_mul(g: *const f32, u: *const f32, h: *mut f32, n: i32) -> i32;
    pub(crate) fn wg_d_gather(x: *const f32, perm: *const u16, out: *mut f32, n: i32) -> i32;
    pub(crate) fn wg_d_gdn_conv(mixed: *mut f32, hist: *mut f32, w: *const f32, conv_dim: i32, taps: i32) -> i32;
    pub(crate) fn wg_d_gdn_step_sig(
        mixed: *const f32,
        z: *const f32,
        b: *const f32,
        a: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        normw: *const f32,
        state: *mut f32,
        out: *mut f32,
        nkh: i32,
        dk: i32,
        nvh: i32,
        dv: i32,
        eps: f32,
    ) -> i32;
    pub(crate) fn wg_d_gdn_step(
        mixed: *const f32,
        z: *const f32,
        b: *const f32,
        a: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        normw: *const f32,
        state: *mut f32,
        out: *mut f32,
        nkh: i32,
        dk: i32,
        nvh: i32,
        dv: i32,
        eps: f32,
    ) -> i32;
    pub(crate) fn wg_d_attn_mq(
        q: *const f32,
        qrs: i32,
        kc: *const u8,
        vc: *const u8,
        ks: *const u8,
        vs: *const u8,
        width: i32,
        len0: i32,
        nq: i32,
        nh: i32,
        nkv: i32,
        group: i32,
        hd: i32,
        stride: i32,
        scale: f32,
        gated: i32,
        out: *mut f32,
        ors: i32,
    ) -> i32;
    pub(crate) fn wg_d_attn(
        q: *const f32,
        kc: *const u8,
        vc: *const u8,
        ks: *const u8,
        vs: *const u8,
        width: i32,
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
    pub(crate) fn wg_d_copy(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_d_h2d(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_d_d2h(host: *mut u8, src: *const u8, bytes: usize) -> i32;
    pub(crate) fn wg_d_sync() -> i32;
    pub(crate) fn wg_d_q4_grouped(
        qb: *const u64,
        sb: *const u64,
        n: i32,
        rows: i32,
        cols: i32,
        log2group: i32,
        x: *const f32,
        out: *mut f32,
    ) -> i32;
    pub(crate) fn wg_d_q4_grouped_x(
        qb: *const u64,
        sb: *const u64,
        n: i32,
        rows: i32,
        cols: i32,
        log2group: i32,
        xs: *const f32,
        out: *mut f32,
    ) -> i32;
    pub(crate) fn wg_d_silu_mul_pairs(gu: *const f32, h: *mut f32, n: i32, inter: i32) -> i32;
    pub(crate) fn wg_d_wsum(x: *mut f32, ys: *const f32, w: *const f32, n: i32, hidden: i32, c_last: *const f32) -> i32;
    pub(crate) fn wg_d_gdn_step2(
        mixed: *const f32,
        b: *const f32,
        a: *const f32,
        wb: *const u16,
        wa: *const u16,
        xn: *const f32,
        hidden: i32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        out: *mut f32,
        nkh: i32,
        dk: i32,
        nvh: i32,
        dv: i32,
    ) -> i32;
    pub(crate) fn wg_d_gated_norm(o: *mut f32, z: *const f32, w: *const f32, nvh: i32, dv: i32, eps: f32) -> i32;
    pub(crate) fn wg_d_gated_norm_ex(o: *mut f32, z: *const f32, w: *const f32, nvh: i32, dv: i32, eps: f32, sig: i32) -> i32;
    pub(crate) fn wg_d_gdn_step_ex(
        mixed: *const f32, z: *const f32, b: *const f32, a: *const f32, a_log: *const f32, dt_bias: *const f32,
        normw: *const f32, state: *mut f32, out: *mut f32, nkh: i32, dk: i32, nvh: i32, dv: i32, eps: f32, sig: i32,
        tiled: i32,
    ) -> i32;
    pub(crate) fn wg_d_hc_mid(m: *mut f32, low: i32, hc: i32) -> i32;
    pub(crate) fn wg_d_qsa_scores(q: *const f32, blocks: *const f32, n: i32, heads: i32, dim: i32, out: *mut f32) -> i32;
    pub(crate) fn wg_d_gather_rows(src: *const u8, dst: *mut u8, idx: *const i32, n: i32, row_bytes: i32) -> i32;
    pub(crate) fn wg_d_hc_mix(hn: *const f32, mix: *const f32, branch: *mut f32, zero: *mut f32, hc: i32, h: i32) -> i32;
    pub(crate) fn wg_d_hc_inject(hx: *mut f32, y: *const f32, coef: *const f32, hc: i32, h: i32) -> i32;
    pub(crate) fn wg_prof_mark(i: i32) -> i32;
    pub(crate) fn wg_prof_between(a: i32, b: i32) -> f32;
    /// Rotate a device query for an 8-bit cache (`attn::rotate_q_i8`).
    pub(crate) fn wg_d_rotq(q: *mut f32, nh: i32, stride: i32, hd: i32) -> i32;
    /// Device f32 rows -> the KV cache's width (codes at `dst`, 8-bit scales
    /// at `sdst`), with the host's own rounding.
    pub(crate) fn wg_attn_set_fast(on: i32);
    pub(crate) fn wg_d_kv_store(
        src: *const f32,
        dst: *mut u8,
        sdst: *mut u8,
        n: usize,
        width: i32,
        rotate: i32,
    ) -> i32;
    pub(crate) fn wg_kv_store(
        src: *const f32,
        dst: *mut u8,
        sdst: *mut u8,
        n: usize,
        width: i32,
        rotate: i32,
    ) -> i32;
    pub(crate) fn wg_attn_decode_bench(
        kc: *const u8,
        vc: *const u8,
        ks: *const u8,
        vs: *const u8,
        width: i32,
        len: i32,
        nh: i32,
        nkv: i32,
        group: i32,
        hd: i32,
        reps: i32,
    ) -> f32;
}

/// One selected expert for `wg_loop_moe`: device addresses of its packed
/// gate/up and down matrices and their block scales, the NVFP4 outer scales
/// (1 for MXFP8), and its routing weight.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoopExpertDev {
    pub p13: u64,
    pub s13: u64,
    pub p2: u64,
    pub s2: u64,
    pub o13: f32,
    pub o2: f32,
    pub w: f32,
}

/// One expert's group of assignments for `wg_loop_rows_groups`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoopGroupDev {
    pub p13: u64,
    pub s13: u64,
    pub p2: u64,
    pub s2: u64,
    pub o13: f32,
    pub o2: f32,
    pub a0: i32,
    pub cnt: i32,
}
