//! The CPU-only backend: no card, but the same surface.
//!
//! `build.rs` only defines `cfg(cuda)` when nvcc is available, so on a machine
//! without CUDA this is the whole of the GPU module. Every entry point answers
//! "there is no GPU", and the engine falls back to the host path: `math::matvec`
//! computes on the CPU, `attn` runs the host scan, and the pager keeps its
//! cache in RAM.
//!
//! The duplication with `cuda` is deliberate. It is not the same code with the
//! bodies swapped out: the CUDA backend has real allocation, real copies and
//! real kernels, and a stub that pretended to be one would have to grow a
//! second implementation of every one of them. What the two *must* agree on is
//! the surface — the same names, the same signatures, the same "it failed"
//! answers — and that is what the callers program against.
//!
//! So the rule is: anything a caller can see has to exist on both sides, and
//! the CPU side always says no.

pub fn bind_thread() {}

pub fn peer_init(_dev: i32) -> bool {
    false
}
pub fn peer_free_bytes() -> Option<u64> {
    None
}
pub fn peer_alloc(_bytes: usize) -> Option<u64> {
    None
}
pub fn peer_copy_in(_dst: u64, _src: &[u8]) -> bool {
    false
}
pub fn peer_from_main(_dst: u64, _src: u64, _bytes: usize) -> bool {
    false
}
pub fn peer_moe(_x0: u64, _tab: &[[u64; 6]], _w: &[f32], _hidden: usize, _inter: usize, _group: usize) -> bool {
    false
}
pub fn peer_join(_acc: u64, _hidden: usize) -> bool {
    false
}

pub fn has_sm80() -> bool {
    false
}

/// No cards in a CPU-only build.
pub fn cards() -> Vec<super::Card> {
    Vec::new()
}

pub fn chosen_card() -> i32 {
    0
}

/// CPU-only builds: every entry point reports "no GPU", so callers fall back.
pub fn probe() -> super::Probe {
    super::Probe {
        built_with_cuda: false,
        devices: 0,
        error: Some("built without CUDA".into()),
        name: None,
        sm: (0, 0),
        driver: 0,
        runtime: 0,
        total_bytes: 0,
    }
}
pub fn device_count() -> i32 {
    0
}
pub fn init() -> bool {
    false
}
pub fn last_error() -> String {
    "built without CUDA".to_string()
}
pub fn mem_info() -> Option<(i64, i64)> {
    None
}
pub fn upload(_w: &[f32]) -> bool {
    false
}
pub fn upload_bf16(_w: &[f32]) -> bool {
    false
}
pub fn q4_register(_w: &[f32], _rows: usize, _cols: usize) -> bool {
    false
}
pub fn q4_register_bf16(_w: &[u16], _rows: usize, _cols: usize) -> bool {
    false
}
pub fn q4_matvec_bf16(
    _w: &[u16],
    _rows: usize,
    _cols: usize,
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}
pub fn q4_matvec_many_bf16(
    _items: &[(&[u16], usize, usize)],
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}

pub fn q4_matvec(
    _w: &[f32],
    _rows: usize,
    _cols: usize,
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}
pub fn to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}
pub fn alias(_alias: &[f32], _original: &[f32]) -> bool {
    false
}
pub fn gemv(
    _w: &[f32],
    _rows: usize,
    _cols: usize,
    _x: &[f32],
    _bias: Option<&[f32]>,
    _out: &mut [f32],
) -> bool {
    false
}
pub fn gemv_bf16(
    _w: &[u16],
    _rows: usize,
    _cols: usize,
    _x: &[f32],
    _bias: Option<&[f32]>,
    _out: &mut [f32],
) -> bool {
    false
}
pub fn upload_bf16_raw(_w: &[u16]) -> bool {
    false
}
pub fn sync() {}
pub fn alloc(_bytes: usize) -> Option<u64> {
    None
}
pub fn free_ptr(_p: u64) {}
pub fn copy_in(_dst: u64, _src: &[u8]) -> bool {
    false
}
pub fn copy_in_reader(_dst: u64, _src: &[u8], _pinned: bool) -> bool {
    false
}
pub fn copy_in_async(_dst: u64, _src: &[u8]) -> bool {
    false
}
pub fn host_register(_p: *mut u8, _bytes: usize) -> bool {
    false
}
pub fn host_unregister(_p: *mut u8) {}
/// # Safety
/// Never dereferences.
pub unsafe fn copy_in_pinned(_dst: u64, _src: *const u8, _bytes: usize) -> bool {
    false
}
/// # Safety
/// Never dereferences.
pub unsafe fn copy_out_pinned(_dst: *mut u8, _src: u64, _bytes: usize) -> bool {
    false
}
pub fn copy_wait() -> bool {
    false
}
pub fn copy_out(_dst: &mut [u8], _src: u64) -> bool {
    false
}
pub fn q4_gemv(
    _w: u64,
    _scales: u64,
    _rows: usize,
    _cols: usize,
    _group: usize,
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}
pub fn q4_gemv_expert(
    _w: u64,
    _scales: u64,
    _rows: usize,
    _cols: usize,
    _group: usize,
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    _key: usize,
    _epoch: u64,
    _q: &[f32],
    _k: &crate::attn::KvBuf,
    _v: &crate::attn::KvBuf,
    _len: usize,
    _stable: usize,
    _nkv: usize,
    _group: usize,
    _hd: usize,
    _stride: usize,
    _gated: bool,
    _scale: f32,
    _out: &mut [f32],
) -> bool {
    false
}
pub fn attn_bytes() -> usize {
    0
}
pub fn kv_plan(_tokens: usize) {}
pub fn kv_reserve(_key: usize, _nkv: usize, _hd: usize, _width: crate::attn::KvWidth, _cap: usize) -> bool {
    false
}
pub fn set_attn_kernel(_mode: i32) {}
pub fn kv_plan_tokens() -> usize {
    0
}
pub fn mirror_bytes(width: crate::attn::KvWidth, cap: usize, nkv: usize, hd: usize) -> usize {
    2 * width.bytes_for((cap * nkv * hd) as u64) as usize
}
#[allow(clippy::too_many_arguments)]
pub fn kv_append_device(
    _key: usize,
    _epoch: u64,
    _k_src: u64,
    _v_src: u64,
    rows: usize,
    _nkv: usize,
    _hd: usize,
    _k_host: &mut crate::attn::KvBuf,
    _v_host: &mut crate::attn::KvBuf,
    _prior: usize,
    _stable: usize,
) -> bool {
    rows == 0
}
pub fn attn_kernel_ms(
    _width: crate::attn::KvWidth,
    _len: usize,
    _nkv: usize,
    _group: usize,
    _hd: usize,
    _reps: usize,
) -> Option<f32> {
    None
}
pub fn prof_names() -> [&'static str; 7] {
    [""; 7]
}
pub fn prof_totals() -> [(u64, u64, u64, usize); 7] {
    [(0, 0, 0, 0); 7]
}
pub fn q4_gemv_batch(
    _bases: &[(u64, u64)],
    _rows: usize,
    _cols: usize,
    _group: usize,
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}
pub fn q4_gemv_batch_x(
    _bases: &[(u64, u64)],
    _rows: usize,
    _cols: usize,
    _group: usize,
    _x: &[f32],
    _out: &mut [f32],
) -> bool {
    false
}
pub fn resident() -> usize {
    0
}

pub fn q4_resident() -> usize {
    0
}
pub fn resident_bytes() -> usize {
    0
}
pub fn release_all() {}
/// CPU-only builds hold no device copies to forget.
pub fn forget(_ptr: usize, _len: usize) {}
pub fn gemm_min_rows() -> usize {
    usize::MAX
}
pub fn matmul(
    _w: &[f32],
    _rows: usize,
    _cols: usize,
    _xs: &[f32],
    _n: usize,
    _bias: Option<&[f32]>,
    _out: &mut [f32],
) -> bool {
    false
}
pub fn matmul_bf16(
    _w: &[u16],
    _rows: usize,
    _cols: usize,
    _xs: &[f32],
    _n: usize,
    _bias: Option<&[f32]>,
    _out: &mut [f32],
) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn q4_gemm(
    _w: u64,
    _scales: u64,
    _rows: usize,
    _cols: usize,
    _group: usize,
    _xs: &[f32],
    _n: usize,
    _bias: Option<&[f32]>,
    _out: &mut [f32],
) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn q4_gemm_expert(
    _w: u64,
    _scales: u64,
    _rows: usize,
    _cols: usize,
    _group: usize,
    _xs: &[f32],
    _n: usize,
    _out: &mut [f32],
) -> bool {
    false
}

/// CPU-only builds: there is no device prefill; every caller keeps its host path.
pub fn prefill_min_rows() -> usize {
    usize::MAX
}
pub fn router_gemm(_w: &[f32], _rows: usize, _cols: usize, _x: &[f32], _n: usize, _out: &mut [f32]) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill(
    _mixed: &[f32],
    _hist: &[f32],
    _conv: &[f32],
    _zo: &mut [f32],
    _b: &[f32],
    _a: &[f32],
    _a_log: &[f32],
    _dt_bias: &[f32],
    _norm: &[f32],
    _state: &mut [f32],
    _n: usize,
    _conv_dim: usize,
    _taps: usize,
    _nkh: usize,
    _nvh: usize,
    _dk: usize,
    _dv: usize,
    _eps: f32,
) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill(
    _q: &[f32],
    _n: usize,
    _qpos0: usize,
    _k: &crate::attn::KvBuf,
    _v: &crate::attn::KvBuf,
    _nh: usize,
    _nkv: usize,
    _hd: usize,
    _stride: usize,
    _gated: bool,
    _scale: f32,
    _out: &mut [f32],
) -> bool {
    false
}
pub fn prefill_release() {}
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill_with(
    _q: &[f32],
    _n: usize,
    _qpos0: usize,
    _k: &crate::attn::KvBuf,
    _v: &crate::attn::KvBuf,
    _nh: usize,
    _nkv: usize,
    _hd: usize,
    _stride: usize,
    _gated: bool,
    _scale: f32,
    _out: &mut [f32],
    _qsub: usize,
    _seg: usize,
) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_with(
    _mixed: &[f32],
    _hist: &[f32],
    _conv: &[f32],
    _zo: &mut [f32],
    _b: &[f32],
    _a: &[f32],
    _a_log: &[f32],
    _dt_bias: &[f32],
    _norm: &[f32],
    _state: &mut [f32],
    _n: usize,
    _conv_dim: usize,
    _taps: usize,
    _nkh: usize,
    _nvh: usize,
    _dk: usize,
    _dv: usize,
    _eps: f32,
    _sub: usize,
) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn expert_mlp_q4_dev(
    _gate: (u64, u64),
    _up: (u64, u64),
    _down: (u64, u64),
    _hidden: usize,
    _inter: usize,
    _group: usize,
    _xs: &[f32],
    _n: usize,
    _y: &mut [f32],
) -> bool {
    false
}
pub fn experts_mlp_q4(
    _ptrs: &[[u64; 6]],
    _counts: &[usize],
    _hidden: usize,
    _inter: usize,
    _group: usize,
    _xs: &[f32],
    _ys: &mut [f32],
) -> bool {
    false
}
pub fn grouped_launches() -> u64 {
    0
}
/// Without CUDA there is nothing to pin; the guard is inert.
pub struct HostPin;

impl HostPin {
    /// # Safety
    /// No-op without CUDA.
    pub unsafe fn new(_p: *mut u8, _bytes: usize) -> HostPin {
        HostPin
    }
    pub fn pinned(&self) -> bool {
        false
    }
}
pub fn moe_begin(_x: &[f32], _n: usize, _hidden: usize) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn experts_mlp_q4_acc(
    _ptrs: &[[u64; 6]],
    _counts: &[usize],
    _rowidx: &[i32],
    _w: &[f32],
    _hidden: usize,
    _inter: usize,
    _group: usize,
) -> bool {
    false
}
pub fn moe_end(_out: &mut [f32]) -> bool {
    false
}
#[allow(clippy::too_many_arguments)]
pub fn kv_append_rows(
    _key: usize,
    _epoch: u64,
    _k: &[f32],
    _v: &[f32],
    _rows: usize,
    _nkv: usize,
    _hd: usize,
    _k_host: &mut crate::attn::KvBuf,
    _v_host: &mut crate::attn::KvBuf,
    _prior: usize,
    _stable: usize,
) -> bool {
    false
}
pub fn kv_view(_key: usize, _epoch: u64, _len: usize) -> Option<DevKvView> {
    None
}
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill_mirror(
    _q: &[f32],
    _n: usize,
    _qpos0: usize,
    _view: &DevKvView,
    _nh: usize,
    _nkv: usize,
    _hd: usize,
    _stride: usize,
    _gated: bool,
    _scale: f32,
    _out: &mut [f32],
) -> bool {
    false
}
/// The CUDA backend's view of a layer's KV mirror. A CPU build never has one;
/// the type exists so the prefill call sites compile unchanged.
#[derive(Clone, Copy, Debug)]
pub struct DevKvView {
    pub k: u64,
    pub v: u64,
    pub ks: u64,
    pub vs: u64,
    pub width: crate::attn::KvWidth,
    pub len: usize,
}
impl DevKvView {
    pub fn code(&self) -> i32 {
        -1
    }
}
pub fn q4_device_of(_w: &crate::math::W, _rows: usize, _cols: usize) -> Option<(u64, u64, usize)> {
    None
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_layer_prefill(
    _x: &[f32],
    _n: usize,
    _hidden: usize,
    _qkv: (u64, u64, usize),
    _z: (u64, u64, usize),
    _out: (u64, u64, usize),
    _hist: &mut [f32],
    _conv: &[f32],
    _b: &[f32],
    _a: &[f32],
    _a_log: &[f32],
    _dt_bias: &[f32],
    _norm: &[f32],
    _state: &mut [f32],
    _conv_dim: usize,
    _taps: usize,
    _nkh: usize,
    _nvh: usize,
    _dk: usize,
    _dv: usize,
    _eps: f32,
    _res: &mut [f32],
    _io: Option<&RsIo>,
) -> bool {
    false
}
pub fn gdn_layer_runs() -> u64 {
    0
}
pub type Q4Dev = (u64, u64, usize);
#[allow(clippy::too_many_arguments)]
pub fn gqa_layer_prefill(
    _x: &[f32],
    _n: usize,
    _hidden: usize,
    _w: [Q4Dev; 4],
    _qn: Option<&[f32]>,
    _kn: Option<&[f32]>,
    _nh: usize,
    _nkv: usize,
    _hd: usize,
    _stride: usize,
    _cs: &[f32],
    _half: usize,
    _eps: f32,
    _key: usize,
    _epoch: u64,
    _k_host: &mut crate::attn::KvBuf,
    _v_host: &mut crate::attn::KvBuf,
    _prior: usize,
    _stable: &mut usize,
    _scale: f32,
    _gated: bool,
    _res: &mut [f32],
    _io: Option<&RsIo>,
) -> bool {
    false
}
pub fn gqa_layer_runs() -> u64 {
    0
}
/// Without CUDA there is no residual stream on a card; every call declines.
pub struct RsIo {
    pub x: u64,
    pub r: u64,
    pub gates: Option<(Vec<f32>, Vec<f32>)>,
}
pub fn rs_begin(_x: &[f32], _n: usize, _hidden: usize) -> bool {
    false
}
pub fn rs_norm(_w: &[f32], _eps: f32) -> bool {
    false
}
pub fn rs_add_host(_res: &[f32]) -> bool {
    false
}
pub fn rs_normed_host(_out: &mut [f32]) -> bool {
    false
}
pub fn rs_download(_out: &mut [f32]) -> bool {
    false
}
pub fn rs_ptrs() -> (u64, u64) {
    (0, 0)
}
pub fn rs_end() {}
pub fn rs_upload(_x: &[f32]) -> bool {
    false
}
pub fn rs_upload_normed(_x: &[f32]) -> bool {
    false
}
pub fn set_gdn_sig(_sig: bool) {}
pub fn sgemm_xdev(_w: &[f32], _rows: usize, _cols: usize, _x_dev: u64, _n: usize, _out: &mut [f32]) -> bool {
    false
}
pub fn moe_begin_dev(_x_dev: u64, _n: usize, _hidden: usize) -> bool {
    false
}
pub fn moe_end_dev(_r_dev: u64) -> bool {
    false
}
pub fn moe_abandon() {}
pub fn test_refuse_grouped(_at: u64) {}
pub fn test_refusal_pending() -> bool {
    false
}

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

pub fn loop_moe(_fmt: i32, _tab: &[LoopExpertDev], _d: usize, _inter: usize, _gc: f32, _uc: f32, _x: &[f32], _out: &mut [f32]) -> bool {
    false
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

#[allow(clippy::too_many_arguments)]
pub fn loop_rows_begin(_x: &[f32], _n: usize, _d: usize, _inter: usize, _k: usize, _xi: &[i32], _w: &[f32], _asg: &[i32]) -> bool {
    false
}
pub fn loop_rows_groups(_fmt: i32, _g: &[LoopGroupDev], _d: usize, _inter: usize, _gc: f32, _uc: f32) -> bool {
    false
}
pub fn loop_rows_end(_n: usize, _k: usize, _d: usize, _out: &mut [f32]) -> bool {
    false
}

#[allow(clippy::too_many_arguments)]
pub fn loop_attn(_q: &[f32], _r: &[f32], _s: &[f32], _kc: u64, _vc: u64, _t: u64, _n: usize, _g: [usize; 10], _sc: f32, _ctx: &mut [f32]) -> bool {
    false
}
pub fn loop_kv_put(_dst: u64, _src: &[u8]) -> bool {
    false
}

pub fn loop_attn_rc() -> i32 {
    0
}

pub fn loop_set_tc(_on: bool) {}

pub fn loop_set_attn_tiled(_on: bool) {}

pub fn loop_set_attn_policy(_p: i32) {}

pub fn loop_set_attn_dec(_on: bool) {}

pub fn q4_gemm_selftest_mode(
    _rows: usize,
    _cols: usize,
    _n: usize,
    _group: usize,
    _iters: usize,
    _mode: i32,
    _outliers: bool,
) -> Option<(f32, f32, [f64; 7])> {
    None
}
pub fn q4_gemm_selftest(_rows: usize, _cols: usize, _n: usize, _group: usize, _iters: usize) -> Option<(f32, f32, i64)> {
    None
}

// --- Inkling device-resident prefill: no card, no ops ----------------------
pub fn pf_mix(_s: &[u64], _q: u64, _nq: usize, _nv: bool, _n: usize, _d: usize, _o: u64) -> bool { false }
#[allow(clippy::too_many_arguments)]
pub fn pf_rms(_x: u64, _ldx: usize, _o: u64, _ldo: usize, _w: u64, _n: usize, _d: usize, _e: f32) -> bool { false }
pub fn pf_ctrl_tail(_a: u64, _b: u64, _c: u64, _d: u64, _o: u64, _n: usize) -> bool { false }
pub fn pf_add(_a: u64, _b: u64, _o: u64, _n: usize) -> bool { false }
pub fn pf_gate(_a: u64, _b: u64, _n: usize) -> bool { false }
#[allow(clippy::too_many_arguments)]
pub fn pf_conv(_x: u64, _h: u64, _w: u64, _g: u64, _c: usize, _wd: usize, _hd: usize, _n: usize, _o: u64, _nh: u64) -> bool { false }
#[allow(clippy::too_many_arguments)]
pub fn pf_vec(_x: u64, _n: usize, _nv: usize, _vl: usize, _s: u64, _t: f32, _m: i32, _tau: bool, _p0: usize, _la: f32, _lf: f32, _e: f32) -> bool { false }
#[allow(clippy::too_many_arguments)]
pub fn pf_kv_put(_k: u64, _v: u64, _dk: u64, _dv: u64, _n: usize, _kv: usize, _s: usize, _c: usize, _q4: u8) -> bool { false }
pub fn pf_xprep(_x: u64, _n: usize, _c: usize) -> bool { false }
pub fn pf_gemm(_w: &[u16], _r: usize, _c: usize, _n: usize, _o: u64) -> bool { false }
pub fn pf_has(_w: &[u16], _r: usize, _c: usize) -> bool { false }
#[allow(clippy::too_many_arguments)]
pub fn pf_attn(_q: u64, _r: u64, _s: u64, _kc: u64, _vc: u64, _t: u64, _n: usize, _g: [usize; 10], _sc: f32, _c: u64) -> bool { false }
#[allow(clippy::too_many_arguments)]
pub fn pf_moe_begin(_x: u64, _n: usize, _d: usize, _i: usize, _k: usize, _xi: &[i32], _w: &[f32], _a: &[i32]) -> bool { false }
pub fn pf_moe_end(_n: usize, _k: usize, _d: usize, _o: u64) -> bool { false }
pub fn pf_copy(_d: u64, _s: u64, _n: usize) -> bool { false }
pub fn pf_h2d(_d: u64, _s: &[f32]) -> bool { false }
pub fn pf_d2h(_d: &mut [f32], _s: u64) -> bool { false }
pub fn pf_sync() -> bool { false }
pub fn pf_release() {}
