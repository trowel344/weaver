//! Device-resident prefill ops for the Inkling family (`wg_pf_*` in
//! `weaver_gpu.cu`). Every buffer is a device address of `f32` rows; the ops
//! queue on the compute stream and return without waiting, except the copies
//! out.

use super::kernels::q4_dev_of;
use super::mirror::mirror_b;

extern "C" {
    fn wg_pf_mix(srcs: *const *const f32, s: i32, qs: *const f32, nq: i32, normalize: i32, n: i32, d: i32, out: *mut f32) -> i32;
    fn wg_pf_rms(x: *const f32, ldx: i64, out: *mut f32, ldo: i64, w: *const f32, n: i32, d: i32, eps: f32) -> i32;
    fn wg_pf_ctrl_tail(dest: *const f32, msg: *const f32, g: *const f32, f: *const f32, out: *mut f32, cnt: i64) -> i32;
    fn wg_pf_add(a: *const f32, b: *const f32, out: *mut f32, cnt: i64) -> i32;
    fn wg_pf_gate(ctx: *mut f32, gate: *const f32, cnt: i64) -> i32;
    fn wg_pf_conv(x: *const f32, hist: *const f32, w: *const f32, gen: *const f32, c: i32, w_: i32, heads: i32, n: i32, out: *mut f32, nh: *mut f32) -> i32;
    fn wg_pf_vec(x: *mut f32, n: i32, nvec: i32, vlen: i32, scale: *const f32, thr: f32, mode: i32, tau_on: i32, p0: i32, log_alpha: f32, log_floor: f32, eps: f32) -> i32;
    fn wg_pf_kv_put(k: *const f32, v: *const f32, dk: *mut u8, dv: *mut u8, n: i32, kv: i32, slot0: i64, cap: i32, q4: i32) -> i32;
    fn wg_pf_xprep(x: *const f32, n: i32, cols: i32) -> i32;
    fn wg_pf_gemm(kind: i32, w: *const u8, scales: *const f32, rows: i32, cols: i32, log2group: i32, n: i32, out: *mut f32) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn wg_pf_attn(q: *const f32, r: *const f32, sink: *const f32, kc: *const u8, vc: *const u8, table: *const f32, n: i32, h: i32, kvh: i32, hd: i32, dr: i32, ext: i32, window: i32, cap: i32, pos0: i32, first_kept: i32, scale: f32, ctx: *mut f32, q4: i32) -> i32;
    fn wg_pf_moe_begin(x: *const f32, n: i32, d: i32, inter: i32, k: i32, x_index: *const i32, wts: *const f32, asg: *const i32) -> i32;
    fn wg_pf_moe_end(n: i32, k: i32, d: i32, out: *mut f32) -> i32;
    fn wg_pf_copy(dst: *mut u8, src: *const u8, bytes: usize) -> i32;
    fn wg_pf_h2d(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
    fn wg_pf_d2h(host: *mut u8, src: *const u8, bytes: usize) -> i32;
    fn wg_pf_sync() -> i32;
    fn wg_pf_release();
}

fn p(a: u64) -> *const f32 {
    a as *const f32
}
fn pm(a: u64) -> *mut f32 {
    a as *mut f32
}

pub fn pf_mix(srcs: &[u64], q: u64, nq: usize, normalize: bool, n: usize, d: usize, out: u64) -> bool {
    let v: Vec<*const f32> = srcs.iter().map(|&s| p(s)).collect();
    unsafe { wg_pf_mix(v.as_ptr(), v.len() as i32, p(q), nq as i32, normalize as i32, n as i32, d as i32, pm(out)) == 0 }
}
#[allow(clippy::too_many_arguments)]
pub fn pf_rms(x: u64, ldx: usize, out: u64, ldo: usize, w: u64, n: usize, d: usize, eps: f32) -> bool {
    unsafe { wg_pf_rms(p(x), ldx as i64, pm(out), ldo as i64, p(w), n as i32, d as i32, eps) == 0 }
}
pub fn pf_ctrl_tail(dest: u64, msg: u64, g: u64, f: u64, out: u64, cnt: usize) -> bool {
    unsafe { wg_pf_ctrl_tail(p(dest), p(msg), p(g), p(f), pm(out), cnt as i64) == 0 }
}
pub fn pf_add(a: u64, b: u64, out: u64, cnt: usize) -> bool {
    unsafe { wg_pf_add(p(a), p(b), pm(out), cnt as i64) == 0 }
}
pub fn pf_gate(ctx: u64, gate: u64, cnt: usize) -> bool {
    unsafe { wg_pf_gate(pm(ctx), p(gate), cnt as i64) == 0 }
}
/// `gen == 0`: static taps. `nh` receives the next history.
#[allow(clippy::too_many_arguments)]
pub fn pf_conv(x: u64, hist: u64, w: u64, gen: u64, c: usize, width: usize, heads: usize, n: usize, out: u64, nh: u64) -> bool {
    unsafe { wg_pf_conv(p(x), p(hist), p(w), p(gen), c as i32, width as i32, heads as i32, n as i32, pm(out), pm(nh)) == 0 }
}
/// `mode` 0: scale, L2-clip to `thr`, times tau; 1: RMS-normalise.
#[allow(clippy::too_many_arguments)]
pub fn pf_vec(x: u64, n: usize, nvec: usize, vlen: usize, scale: u64, thr: f32, mode: i32, tau_on: bool, p0: usize, log_alpha: f32, log_floor: f32, eps: f32) -> bool {
    unsafe { wg_pf_vec(pm(x), n as i32, nvec as i32, vlen as i32, p(scale), thr, mode, tau_on as i32, p0 as i32, log_alpha, log_floor, eps) == 0 }
}
#[allow(clippy::too_many_arguments)]
pub fn pf_kv_put(k: u64, v: u64, dk: u64, dv: u64, n: usize, kv: usize, slot0: usize, cap: usize, q4: bool) -> bool {
    unsafe { wg_pf_kv_put(p(k), p(v), dk as *mut u8, dv as *mut u8, n as i32, kv as i32, slot0 as i64, cap as i32, q4 as i32) == 0 }
}
/// fp16 copy of `n x cols` activations for the [`pf_gemm`] calls that follow.
pub fn pf_xprep(x: u64, n: usize, cols: usize) -> bool {
    unsafe { wg_pf_xprep(p(x), n as i32, cols as i32) == 0 }
}
/// `out[n x rows] = W . x` for the activations of the last [`pf_xprep`], with
/// whichever device copy of `w` exists (4-bit, else the bf16 mirror).
pub fn pf_gemm(w: &[u16], rows: usize, cols: usize, n: usize, out: u64) -> bool {
    if let Some(d) = q4_dev_of((w.as_ptr() as usize, w.len()), rows, cols) {
        return unsafe { wg_pf_gemm(0, d.q as *const u8, p(d.s), rows as i32, cols as i32, d.group.trailing_zeros() as i32, n as i32, pm(out)) == 0 };
    }
    let dev = mirror_b().lock().expect("mirror lock").get(&(w.as_ptr() as usize, w.len())).copied();
    match dev {
        Some(dev) => unsafe { wg_pf_gemm(1, dev as *const u8, std::ptr::null(), rows as i32, cols as i32, 0, n as i32, pm(out)) == 0 },
        None => false,
    }
}
/// Whether `w` has a device copy [`pf_gemm`] can use.
pub fn pf_has(w: &[u16], rows: usize, cols: usize) -> bool {
    q4_dev_of((w.as_ptr() as usize, w.len()), rows, cols).is_some() || mirror_b().lock().expect("mirror lock").contains_key(&(w.as_ptr() as usize, w.len()))
}
#[allow(clippy::too_many_arguments)]
pub fn pf_attn(q: u64, r: u64, sink: u64, kc: u64, vc: u64, table: u64, n: usize, geom: [usize; 10], scale: f32, ctx: u64) -> bool {
    let [h, kvh, hd, dr, ext, window, cap, pos0, first_kept, q4] = geom;
    unsafe {
        wg_pf_attn(p(q), p(r), p(sink), kc as *const u8, vc as *const u8, p(table), n as i32, h as i32, kvh as i32, hd as i32, dr as i32, ext as i32, window as i32, cap as i32, pos0 as i32, first_kept as i32, scale, pm(ctx), q4 as i32) == 0
    }
}
#[allow(clippy::too_many_arguments)]
pub fn pf_moe_begin(x: u64, n: usize, d: usize, inter: usize, k: usize, x_index: &[i32], wts: &[f32], asg: &[i32]) -> bool {
    unsafe { wg_pf_moe_begin(p(x), n as i32, d as i32, inter as i32, k as i32, x_index.as_ptr(), wts.as_ptr(), asg.as_ptr()) == 0 }
}
pub fn pf_moe_end(n: usize, k: usize, d: usize, out: u64) -> bool {
    unsafe { wg_pf_moe_end(n as i32, k as i32, d as i32, pm(out)) == 0 }
}
pub fn pf_copy(dst: u64, src: u64, floats: usize) -> bool {
    unsafe { wg_pf_copy(dst as *mut u8, src as *const u8, floats * 4) == 0 }
}
pub fn pf_h2d(dst: u64, src: &[f32]) -> bool {
    unsafe { wg_pf_h2d(dst as *mut u8, src.as_ptr() as *const u8, src.len() * 4) == 0 }
}
pub fn pf_d2h(dst: &mut [f32], src: u64) -> bool {
    unsafe { wg_pf_d2h(dst.as_mut_ptr() as *mut u8, src as *const u8, dst.len() * 4) == 0 }
}
pub fn pf_sync() -> bool {
    unsafe { wg_pf_sync() == 0 }
}
pub fn pf_release() {
    unsafe { wg_pf_release() }
}
