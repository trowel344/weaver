//! Device-resident decode: the launch-only surface.
//!
//! The rest of this backend answers "multiply this host vector by that weight"
//! and pays a copy in, a copy out and a stream sync for it. That is the right
//! contract for a caller that lives on the host, and the wrong one for a decode
//! step, where every activation is consumed by the next kernel: ~950 of those
//! round trips cost the 35B more time than its arithmetic.
//!
//! Everything here takes **device addresses** and only enqueues on the compute
//! stream. Nothing returns data; the caller decides where the host round trips
//! go ([`d2h`] into a [`Pinned`] buffer, then [`sync`]). The projections run the
//! same kernels the staged path picks for the same shapes (`*_dispatch` in the
//! `.cu`), so the only new arithmetic is the glue between them.

use super::ffi::*;
use super::kernels::q4_map;
use super::mirror::{lookup, lookup_f32, mirror_b};

/// Where a projection's weights live on the card, and in what form.
#[derive(Clone, Copy, Debug)]
pub enum DevW {
    /// 4 bits: nibbles, scales, the group, and the column permutation's device
    /// copy (`0` for the natural order).
    Q4 { q: u64, s: u64, group: usize, perm: u64 },
    Bf16(u64),
    F32(u64),
}

/// The device form of a host f32 tensor, in the order the per-call dispatch
/// tries them (4 bits, then the bf16 mirror, then the f32 mirror).
pub fn weight_f32(w: &[f32], rows: usize, cols: usize) -> Option<DevW> {
    let key = (w.as_ptr() as usize, w.len());
    if let Some(d) = q4_map().lock().expect("q4 lock").get(&key).copied() {
        if d.rows == rows && d.cols == cols {
            return Some(DevW::Q4 { q: d.q, s: d.s, group: d.group, perm: 0 });
        }
    }
    if let Some(p) = lookup(w) {
        return Some(DevW::Bf16(p as u64));
    }
    lookup_f32(w).map(|p| DevW::F32(p as u64))
}

/// [`weight_f32`] for a host bf16 tensor.
pub fn weight_bf16(w: &[u16], rows: usize, cols: usize) -> Option<DevW> {
    let key = (w.as_ptr() as usize, w.len());
    if let Some(d) = q4_map().lock().expect("q4 lock").get(&key).copied() {
        if d.rows == rows && d.cols == cols {
            return Some(DevW::Q4 { q: d.q, s: d.s, group: d.group, perm: 0 });
        }
    }
    let m = mirror_b().lock().expect("mirror lock");
    m.get(&key).map(|p| DevW::Bf16(*p as u64))
}


/// A private device copy of an f32 vector, owned by the caller (freed with
/// `free_ptr`) and never entered in the shared mirror.
pub fn upload_f32(v: &[f32]) -> Option<u64> {
    if v.is_empty() {
        return None;
    }
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    upload_bytes(b)
}

/// Device copy of raw bytes, owned by the caller (freed with `free_ptr`).
pub fn upload_bytes(b: &[u8]) -> Option<u64> {
    let p = super::alloc(b.len())?;
    if super::copy_in(p, b) {
        Some(p)
    } else {
        super::free_ptr(p);
        None
    }
}

/// Zeroed device f32 buffer of `n` elements, owned by the caller.
pub fn zeros(n: usize) -> Option<u64> {
    let z = vec![0u8; n * 4];
    upload_bytes(&z)
}

/// Page-locked host memory: what an async copy may read from or write into.
///
/// Must not be touched by the host while a copy that names it is in flight;
/// the decode step writes its staging before the launches of a step and reads
/// its results after the step's [`sync`].
pub struct Pinned {
    p: *mut f32,
    n: usize,
}

// The buffer is plain memory; the decode step is the only user.
unsafe impl Send for Pinned {}

impl Pinned {
    pub fn new(n: usize) -> Option<Self> {
        if !super::init() || n == 0 {
            return None;
        }
        let p = unsafe { wg_host_alloc(n * 4) } as *mut f32;
        (!p.is_null()).then_some(Pinned { p, n })
    }

    pub fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.p, self.n) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.p, self.n) }
    }

    /// Host address of element `i`, for a copy.
    pub fn at(&self, i: usize) -> *mut f32 {
        assert!(i <= self.n);
        unsafe { self.p.add(i) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { wg_host_free(self.p as *mut u8) }
    }
}

#[inline]
fn f(p: u64) -> *mut f32 {
    p as *mut f32
}

/// `out = W x`, `x` and `out` device vectors. A permuted 4-bit payload first
/// gathers `x` into `scratch` (which must hold `cols` floats).
pub fn gemv(w: DevW, rows: usize, cols: usize, x: u64, out: u64, scratch: u64) -> bool {
    let (r, c) = (rows as i32, cols as i32);
    unsafe {
        match w {
            DevW::Q4 { q, s, group, perm } => {
                let xin = if perm != 0 {
                    if wg_d_gather(f(x), perm as *const u16, f(scratch), c) != 0 {
                        return false;
                    }
                    scratch
                } else {
                    x
                };
                wg_d_gemv_q4(q as *const u8, s as *const f32, r, c, group.trailing_zeros() as i32, f(xin), f(out)) == 0
            }
            DevW::Bf16(p) => wg_d_gemv_bf16(p as *const u16, r, c, f(x), f(out)) == 0,
            DevW::F32(p) => wg_d_gemv_f32(p as *const f32, r, c, f(x), f(out)) == 0,
        }
    }
}

/// `n` vectors against one weight: `out_r = W x_r`, `x_r` at `x + r * xs` and
/// `out_r` at `out + r * os` (floats; both multiples of 4 for the batched
/// kernel). A 4-bit weight of a supported shape reads its bytes once for all `n`
/// vectors, each output bit-identical to [`gemv`]'s; anything else runs the
/// vectors one at a time. `scratch` must hold `n * cols` floats (a permuted
/// payload gathers each vector into it first).
#[allow(clippy::too_many_arguments)]
pub fn gemv_n(w: DevW, rows: usize, cols: usize, x: u64, xs: usize, out: u64, os: usize, n: usize, scratch: u64) -> bool {
    if n == 1 {
        return gemv(w, rows, cols, x, out, scratch);
    }
    if let DevW::Q4 { q, s, group, perm } = w {
        let (xin, xstride) = if perm != 0 {
            for r in 0..n {
                let ok = unsafe {
                    wg_d_gather(f(x + (r * xs * 4) as u64), perm as *const u16, f(scratch + (r * cols * 4) as u64), cols as i32)
                };
                if ok != 0 {
                    return false;
                }
            }
            (scratch, cols)
        } else {
            (x, xs)
        };
        let rc = unsafe {
            wg_d_gemv_q4_n(
                q as *const u8,
                s as *const f32,
                rows as i32,
                cols as i32,
                group.trailing_zeros() as i32,
                f(xin),
                xstride as i32,
                f(out),
                os as i32,
                n as i32,
            )
        };
        match rc {
            0 => return true,
            -2 => {}
            _ => return false,
        }
    }
    (0..n).all(|r| gemv(w, rows, cols, x + (r * xs * 4) as u64, out + (r * os * 4) as u64, scratch))
}

/// 4-bit GEMV straight from a pager slot.
pub fn gemv_q4(q: u64, s: u64, rows: usize, cols: usize, group: usize, x: u64, out: u64) -> bool {
    unsafe {
        wg_d_gemv_q4(
            q as *const u8,
            s as *const f32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            f(x),
            f(out),
        ) == 0
    }
}

pub fn bias(out: u64, b: u64, rows: usize) -> bool {
    unsafe { wg_d_bias(f(out), b as *const f32, rows as i32) == 0 }
}

/// RMSNorm of `rows` segments of `n`, segment `r` at offset `r * stride`.
pub fn rmsnorm(x: u64, out: u64, w: u64, n: usize, rows: usize, stride: usize, eps: f32) -> bool {
    unsafe { wg_d_rmsnorm(f(x), f(out), w as *const f32, n as i32, rows as i32, stride as i32, eps) == 0 }
}

/// Rotate `nheads` heads at `stride` by the `[cos; half][sin; half]` table `cs`.
pub fn rope(x: u64, nheads: usize, stride: usize, cs: u64, half: usize) -> bool {
    unsafe { wg_d_rope(f(x), nheads as i32, stride as i32, cs as *const f32, half as i32) == 0 }
}

pub fn axpy(y: u64, x: u64, a: f32, n: usize) -> bool {
    unsafe { wg_d_axpy(f(y), f(x), a, n as i32) == 0 }
}

pub fn sig_axpy(y: u64, x: u64, c: u64, n: usize) -> bool {
    unsafe { wg_d_sig_axpy(f(y), f(x), f(c), n as i32) == 0 }
}

pub fn silu_mul(g: u64, u: u64, h: u64, n: usize) -> bool {
    unsafe { wg_d_silu_mul(f(g), f(u), f(h), n as i32) == 0 }
}

pub fn gdn_conv(mixed: u64, hist: u64, w: u64, conv_dim: usize, taps: usize) -> bool {
    unsafe { wg_d_gdn_conv(f(mixed), f(hist), w as *const f32, conv_dim as i32, taps as i32) == 0 }
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_step(
    mixed: u64,
    z: u64,
    b: u64,
    a: u64,
    a_log: u64,
    dt_bias: u64,
    normw: u64,
    state: u64,
    out: u64,
    nkh: usize,
    dk: usize,
    nvh: usize,
    dv: usize,
    eps: f32,
) -> bool {
    unsafe {
        wg_d_gdn_step(
            f(mixed),
            f(z),
            f(b),
            f(a),
            f(a_log),
            f(dt_bias),
            f(normw),
            f(state),
            f(out),
            nkh as i32,
            dk as i32,
            nvh as i32,
            dv as i32,
            eps,
        ) == 0
    }
}

/// [`gdn_step`] with sigmoid gating, for the Qwen4 checkpoints whose
/// `ssm_out` gate is `sigmoid(z)` rather than `silu(z)`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_sig(
    mixed: u64,
    z: u64,
    b: u64,
    a: u64,
    a_log: u64,
    dt_bias: u64,
    normw: u64,
    state: u64,
    out: u64,
    nkh: usize,
    dk: usize,
    nvh: usize,
    dv: usize,
    eps: f32,
) -> bool {
    unsafe {
        wg_d_gdn_step_sig(
            f(mixed), f(z), f(b), f(a), f(a_log), f(dt_bias), f(normw), f(state), f(out),
            nkh as i32, dk as i32, nvh as i32, dv as i32, eps,
        ) == 0
    }
}

/// Decode attention over a layer's device mirror, at its own width.
#[allow(clippy::too_many_arguments)]
pub fn attn(
    q: u64,
    kv: &super::DevKvView,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    scale: f32,
    gated: bool,
    out: u64,
) -> bool {
    unsafe {
        wg_d_attn(
            f(q),
            kv.k as *const u8,
            kv.v as *const u8,
            kv.ks as *const u8,
            kv.vs as *const u8,
            kv.code(),
            kv.len as i32,
            (nkv * group) as i32,
            nkv as i32,
            group as i32,
            hd as i32,
            stride as i32,
            scale,
            gated as i32,
            f(out),
        ) == 0
    }
}

/// [`attn`] for `nq` rows of one verification block at once: row `r` (queries
/// `q + r * qrs` floats, output `out + r * ors`) attends to the first
/// `len0 + r` positions of the mirror `kv`, which already holds all the rows.
/// One pass over the KV. `Some(false)` when the shape has no such kernel (the
/// caller runs the rows one at a time); `None` on a launch error.
#[allow(clippy::too_many_arguments)]
pub fn attn_mq(
    q: u64,
    qrs: usize,
    kv: &super::DevKvView,
    len0: usize,
    nq: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    scale: f32,
    gated: bool,
    out: u64,
    ors: usize,
) -> Option<bool> {
    let rc = unsafe {
        wg_d_attn_mq(
            f(q),
            qrs as i32,
            kv.k as *const u8,
            kv.v as *const u8,
            kv.ks as *const u8,
            kv.vs as *const u8,
            kv.code(),
            len0 as i32,
            nq as i32,
            (nkv * group) as i32,
            nkv as i32,
            group as i32,
            hd as i32,
            stride as i32,
            scale,
            gated as i32,
            f(out),
            ors as i32,
        )
    };
    match rc {
        0 => Some(true),
        -2 => Some(false),
        _ => None,
    }
}

/// Rotate a device query for an 8-bit cache (`attn::rotate_q_i8`, on the card).
pub fn rotq(q: u64, nh: usize, stride: usize, hd: usize) -> bool {
    unsafe { wg_d_rotq(q as *mut f32, nh as i32, stride as i32, hd as i32) == 0 }
}

/// Device-to-device copy of `n` floats, on the compute stream.
pub fn copy(dst: u64, src: u64, n: usize) -> bool {
    unsafe { wg_d_copy(dst as *mut u8, src as *const u8, n * 4) == 0 }
}

/// Pinned host floats `[at, at+n)` to the device, on the compute stream.
pub fn h2d(dst: u64, src: &Pinned, at: usize, n: usize) -> bool {
    assert!(at + n <= src.n);
    unsafe { wg_d_h2d(dst as *mut u8, src.at(at) as *const u8, n * 4) == 0 }
}

/// Device floats into pinned host `[at, at+n)`, on the compute stream.
pub fn d2h(dst: &Pinned, at: usize, src: u64, n: usize) -> bool {
    assert!(at + n <= dst.n);
    unsafe { wg_d_d2h(dst.at(at) as *mut u8, src as *const u8, n * 4) == 0 }
}

/// `n` 4-bit matrices of `rows x cols` in one grid, all reading `x`. `qb`/`sb`
/// are device arrays of the matrices' base addresses; all share `group`.
#[allow(clippy::too_many_arguments)]
pub fn q4_grouped(qb: u64, sb: u64, n: usize, rows: usize, cols: usize, group: usize, x: u64, out: u64) -> bool {
    unsafe {
        wg_d_q4_grouped(
            qb as *const u64,
            sb as *const u64,
            n as i32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            f(x),
            f(out),
        ) == 0
    }
}

/// [`q4_grouped`] with matrix `e` reading its own input row `xs + e*cols`.
#[allow(clippy::too_many_arguments)]
pub fn q4_grouped_x(qb: u64, sb: u64, n: usize, rows: usize, cols: usize, group: usize, xs: u64, out: u64) -> bool {
    unsafe {
        wg_d_q4_grouped_x(
            qb as *const u64,
            sb as *const u64,
            n as i32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            f(xs),
            f(out),
        ) == 0
    }
}

/// `h[e] = silu(gu[2e]) * gu[2e+1]` for `n` experts of `inter`.
pub fn silu_mul_pairs(gu: u64, h: u64, n: usize, inter: usize) -> bool {
    unsafe { wg_d_silu_mul_pairs(f(gu), f(h), n as i32, inter as i32) == 0 }
}

/// `x += sum_e w[e] * ys[e]`; with `c_last` the last weight is `sigmoid(*c_last)`.
pub fn wsum(x: u64, ys: u64, w: u64, n: usize, hidden: usize, c_last: Option<u64>) -> bool {
    let c = c_last.map_or(std::ptr::null(), |p| p as *const f32);
    unsafe { wg_d_wsum(f(x), f(ys), w as *const f32, n as i32, hidden as i32, c) == 0 }
}

/// The GatedDeltaNet step split across blocks, writing the pre-norm output.
/// `ba` is either the bf16 `in_b`/`in_a` weights plus their input (computed in
/// the kernel) or the already projected `b`/`a` vectors.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step2(
    mixed: u64,
    ba: GdnBa,
    hidden: usize,
    a_log: u64,
    dt_bias: u64,
    state: u64,
    out: u64,
    nkh: usize,
    dk: usize,
    nvh: usize,
    dv: usize,
) -> bool {
    let (b, a, wb, wa, xn) = match ba {
        GdnBa::Weights { wb, wa, xn } => (0, 0, wb, wa, xn),
        GdnBa::Vectors { b, a } => (b, a, 0, 0, 0),
    };
    unsafe {
        wg_d_gdn_step2(
            f(mixed),
            f(b),
            f(a),
            wb as *const u16,
            wa as *const u16,
            f(xn),
            hidden as i32,
            f(a_log),
            f(dt_bias),
            f(state),
            f(out),
            nkh as i32,
            dk as i32,
            nvh as i32,
            dv as i32,
        ) == 0
    }
}

/// Where the GatedDeltaNet step gets its `b`/`a` gates from.
#[derive(Clone, Copy)]
pub enum GdnBa {
    /// bf16 `[nvh][hidden]` weights and the normed input: computed in-kernel.
    Weights { wb: u64, wa: u64, xn: u64 },
    /// Already projected `[nvh]` vectors.
    Vectors { b: u64, a: u64 },
}

/// Per value head: RMSNorm * weight * silu(z), in place on `o`.
/// [`gated_norm`] with the gate explicit: `sig` is `norm(o) * sigmoid(z)`.
pub fn gated_norm_ex(o: u64, z: u64, w: u64, nvh: usize, dv: usize, eps: f32, sig: bool) -> bool {
    unsafe { wg_d_gated_norm_ex(f(o), f(z), f(w), nvh as i32, dv as i32, eps, sig as i32) == 0 }
}

/// The fused GatedDeltaNet decode step with its gate (`sig`: sigmoid, else
/// silu) and head order (`tiled`: llama.cpp's, else HF's) explicit.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_ex(
    mixed: u64, z: u64, b: u64, a: u64, a_log: u64, dt_bias: u64, normw: u64, state: u64, out: u64, nkh: usize,
    dk: usize, nvh: usize, dv: usize, eps: f32, sig: bool, tiled: bool,
) -> bool {
    unsafe {
        wg_d_gdn_step_ex(
            f(mixed), f(z), f(b), f(a), f(a_log), f(dt_bias), f(normw), f(state) as *mut f32, f(out) as *mut f32,
            nkh as i32, dk as i32, nvh as i32, dv as i32, eps, sig as i32, tiled as i32,
        ) == 0
    }
}

/// The selector's block scores: `out[b] = sum_h relu(q_h . blocks[b]) / sqrt(dim)`.
pub fn qsa_scores(q: u64, blocks: u64, n: usize, heads: usize, dim: usize, out: u64) -> bool {
    unsafe { wg_d_qsa_scores(f(q), f(blocks), n as i32, heads as i32, dim as i32, f(out) as *mut f32) == 0 }
}

/// Copy rows `idx[0..n]` of `src` (rows of `row_bytes`) to `dst`, in order.
pub fn gather_rows(src: u64, dst: u64, idx: u64, n: usize, row_bytes: usize) -> bool {
    unsafe { wg_d_gather_rows(src as *const u8, dst as *mut u8, idx as *const i32, n as i32, row_bytes as i32) == 0 }
}

/// Hyper-connection mid activation: `m[:low] = silu(m[:low] / hc)`.
pub fn hc_mid(m: u64, low: usize, hc: usize) -> bool {
    unsafe { wg_d_hc_mid(f(m) as *mut f32, low as i32, hc as i32) == 0 }
}

/// `branch = mean_s hn[s] * sigmoid(mix[s])`; `zero` (0: none) is cleared.
pub fn hc_mix(hn: u64, mix: u64, branch: u64, zero: u64, hc: usize, h: usize) -> bool {
    let z = if zero == 0 { std::ptr::null_mut() } else { f(zero) as *mut f32 };
    unsafe { wg_d_hc_mix(f(hn), f(mix), f(branch) as *mut f32, z, hc as i32, h as i32) == 0 }
}

/// `hx[s] += 2 sigmoid(coef[s] / hc) * y` for every stream.
pub fn hc_inject(hx: u64, y: u64, coef: u64, hc: usize, h: usize) -> bool {
    unsafe { wg_d_hc_inject(f(hx) as *mut f32, f(y), f(coef), hc as i32, h as i32) == 0 }
}

pub fn gated_norm(o: u64, z: u64, w: u64, nvh: usize, dv: usize, eps: f32) -> bool {
    unsafe { wg_d_gated_norm(f(o), f(z), f(w), nvh as i32, dv as i32, eps) == 0 }
}

/// Pinned staging as raw u64 slots, for device pointer arrays.
impl Pinned {
    pub fn put_u64(&mut self, at_u64: usize, v: u64) {
        assert!((at_u64 + 1) * 2 <= self.n);
        unsafe { (self.p as *mut u64).add(at_u64).write_unaligned(v) }
    }
}

/// Pinned host bytes `[at_f32, at_f32 + n_f32)` to the device as-is.
pub fn h2d_raw(dst: u64, src: &Pinned, at_f32: usize, n_f32: usize) -> bool {
    h2d(dst, src, at_f32, n_f32)
}

/// Record profiling event `i` on the compute stream.
pub fn prof_mark(i: usize) -> bool {
    unsafe { wg_prof_mark(i as i32) == 0 }
}

/// Milliseconds between two recorded events (after they have completed).
pub fn prof_between(a: usize, b: usize) -> f32 {
    unsafe { wg_prof_between(a as i32, b as i32) }
}

/// Wait for everything enqueued so far. False if any of it failed.
pub fn sync() -> bool {
    unsafe { wg_d_sync() == 0 }
}

// ---------------------------------------------------------------------------
// Inkling 2 device-resident decode: launch-only wrappers (device pointers in,
// nothing returned; see the `ink` section of `bench/weaver_gpu.cu`).
// ---------------------------------------------------------------------------

#[inline]
fn cf(p: u64) -> *const f32 {
    p as *const f32
}

pub fn ink_mix(src: u64, nsrc: usize, d: usize, queries: u64, nq: usize, normv: bool, nw: u64, eps: f32, out: u64) -> bool {
    unsafe { wg_ink_mix(cf(src), nsrc as i32, d as i32, cf(queries), nq as i32, normv as i32, cf(nw), eps, f(out)) == 0 }
}

pub fn ink_rmsw(x: u64, w: u64, d: usize, nv: usize, eps: f32, out: u64) -> bool {
    unsafe { wg_ink_rmsw(cf(x), cf(w), d as i32, nv as i32, eps, f(out)) == 0 }
}

pub fn ink_cat(dest: u64, msg: u64, d: usize, cat: u64) -> bool {
    unsafe { wg_ink_cat(cf(dest), cf(msg), d as i32, f(cat)) == 0 }
}

#[allow(clippy::too_many_arguments)]
pub fn ink_ctrl_comb(dest: u64, msg: u64, g: u64, fg: u64, d: usize, nw: u64, eps: f32, out: u64) -> bool {
    unsafe { wg_ink_ctrl_comb(cf(dest), cf(msg), cf(g), cf(fg), d as i32, cf(nw), eps, f(out)) == 0 }
}

/// `mode` 0 writes `out`, 1 adds to it.
pub fn ink_conv_static(x: u64, hist: u64, w: u64, c: usize, width: usize, mode: i32, out: u64) -> bool {
    unsafe { wg_ink_conv_static(cf(x), f(hist), cf(w), c as i32, width as i32, mode, f(out)) == 0 }
}

/// Everything `ink_qkv` needs that is not a pointer.
#[derive(Clone, Copy)]
pub struct InkQkv {
    pub h: usize,
    pub kvh: usize,
    pub hd: usize,
    pub dr: usize,
    pub width: usize,
    pub dynamic: bool,
    pub q4: u8,
    pub value_norm: bool,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub tau: f32,
    pub eps: f32,
    pub slot: usize,
    pub cap: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn ink_qkv(
    p: &InkQkv, q: u64, qscale: u64, r: u64, rscale: u64, kraw: u64, vraw: u64, genk: u64, genv: u64, kw: u64, vw: u64,
    khist: u64, vhist: u64, kring: u64, vring: u64,
) -> bool {
    unsafe {
        wg_ink_qkv(
            p.h as i32, p.kvh as i32, p.hd as i32, p.dr as i32, p.width as i32, p.dynamic as i32, p.q4 as i32, p.value_norm as i32,
            p.qk_clip, p.rel_clip, p.tau, p.eps, p.slot as i32, p.cap as i32, f(q), cf(qscale), f(r), cf(rscale), cf(kraw), cf(vraw),
            cf(genk), cf(genv), cf(kw), cf(vw), f(khist), f(vhist), kring as *mut u8, vring as *mut u8,
        ) == 0
    }
}

/// `geom` is `[h, kvh, hd, dr, extent, window (0 = full), cap, pos0, first_kept, q4]`, as `loop_attn`.
#[allow(clippy::too_many_arguments)]
pub fn ink_attn(q: u64, r: u64, sink: u64, kc: u64, vc: u64, table: u64, geom: [usize; 10], scale: f32, ctx: u64) -> bool {
    let [h, kvh, hd, dr, ext, window, cap, pos0, first_kept, q4] = geom;
    let rc = unsafe {
        wg_ink_attn(cf(q), cf(r), cf(sink), kc as *const u8, vc as *const u8, cf(table), h as i32, kvh as i32, hd as i32, dr as i32, ext as i32, window as i32, cap as i32, pos0 as i32, first_kept as i32, scale, f(ctx), q4 as i32)
    };
    rc == 0
}

pub fn ink_gate(ctx: u64, gate: u64, n: usize) -> bool {
    unsafe { wg_ink_gate(f(ctx), cf(gate), n as i32) == 0 }
}

/// Router top-k of `bias.len()` score vectors (`ne` each, back to back) into
/// `out` (per vector `k` indices then `k` weights, 32-bit words), vector `v`
/// selected with `bias[v]`.
pub fn ink_route(scores: u64, bias: &[u64], ne: usize, k: usize, scale: f32, use_bias: bool, out: u64) -> bool {
    let b = |i: usize| cf(bias.get(i).copied().unwrap_or(bias[0]));
    unsafe { wg_ink_route(cf(scores), b(0), b(1), b(2), bias.len() as i32, ne as i32, k as i32, scale, use_bias as i32, out as *mut u32) == 0 }
}

/// `n` 4-bit matrices of one shape (`rows x cols`), outputs back to back; `xs`
/// is the one shared input (`per_x` false) or `n` inputs `cols` apart.
#[allow(clippy::too_many_arguments)]
pub fn q4_group(qb: u64, sb: u64, n: usize, rows: usize, cols: usize, group: usize, x: u64, per_x: bool, out: u64) -> bool {
    if per_x { q4_grouped_x(qb, sb, n, rows, cols, group, x, out) } else { q4_grouped(qb, sb, n, rows, cols, group, x, out) }
}

pub fn ink_softcap(x: u64, n: usize, unpadded: usize, cap: f32) -> bool {
    unsafe { wg_ink_softcap(f(x), n as i32, unpadded as i32, cap) == 0 }
}

#[allow(clippy::too_many_arguments)]
pub fn ink_moe(fmt: i32, tab: &[super::ffi::LoopExpertDev], d: usize, inter: usize, gc: f32, uc: f32, x: u64, out: u64) -> bool {
    !tab.is_empty() && unsafe { wg_ink_moe(fmt, tab.as_ptr(), tab.len() as i32, d as i32, inter as i32, gc, uc, cf(x), f(out)) == 0 }
}

/// Pinned host words `[at, at + n)` viewed as `u32`, for the router's output.
pub fn d2h_words(dst: &Pinned, at: usize, src: u64, n: usize) -> bool {
    d2h(dst, at, src, n)
}
