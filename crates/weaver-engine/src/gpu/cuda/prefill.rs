//! Prefill on the device: the router, GatedDeltaNet and causal attention for
//! many rows at once.
//!
//! A long prompt was a host problem: the router ran one GEMV per row per layer,
//! the GatedDeltaNet recurrence one token at a time, and the attention an
//! O(n²) scan across the cores. These three move it to the card, each behind a
//! wrapper that answers `false` when it cannot run, so the caller keeps its
//! host path and the CPU-only build is unaffected.
//!
//! None of them needs the KV cache resident in VRAM: attention streams the
//! cache through the card a segment at a time, carrying the softmax state
//! between segments, so the VRAM a prefill borrows is bounded by the segment
//! and sub-batch sizes below rather than by the context. [`prefill_release`]
//! gives it back.

use std::sync::OnceLock;

use crate::attn::KvBuf;

extern "C" {
    fn wg_sgemm_host(w: *const f32, rows: i32, cols: i32, x: *const f32, n: i32, out: *mut f32) -> i32;
    fn wg_gdn_prefill(
        mixed: *const f32,
        histb: *const f32,
        conv: *const f32,
        zo: *mut f32,
        bb: *const f32,
        aa: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        state: *mut f32,
        n: i32,
        cd: i32,
        taps: i32,
        nkh: i32,
        nvh: i32,
        dk: i32,
        dv: i32,
        eps: f32,
    ) -> i32;
    fn wg_attn_prefill(
        q: *const f32,
        n: i32,
        qpos0: i32,
        k: *const u8,
        v: *const u8,
        kvtype: i32,
        nh: i32,
        nkv: i32,
        hd: i32,
        stride: i32,
        scale: f32,
        gated: i32,
        out: *mut f32,
        qsub: i32,
        seg: i32,
    ) -> i32;
    fn wg_prefill_release();
    fn wg_attn_prefill_mirror(
        q: *const f32,
        n: i32,
        qpos0: i32,
        k: *const u8,
        v: *const u8,
        ks: *const u8,
        vs: *const u8,
        kvtype: i32,
        nh: i32,
        nkv: i32,
        hd: i32,
        stride: i32,
        scale: f32,
        gated: i32,
        out: *mut f32,
        qsub: i32,
    ) -> i32;
    fn wg_pf_stage(host: *const u8, bytes: usize, which: i32) -> *mut u8;
    fn wg_gdn_layer_prefill(
        x: *const f32,
        n: i32,
        hidden: i32,
        wq: *const u8,
        ws: *const f32,
        zq: *const u8,
        zs: *const f32,
        oq: *const u8,
        os: *const f32,
        lg_q: i32,
        lg_z: i32,
        lg_o: i32,
        histb: *const f32,
        conv: *const f32,
        bb: *const f32,
        aa: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        state: *mut f32,
        cd: i32,
        taps: i32,
        nkh: i32,
        nvh: i32,
        dk: i32,
        dv: i32,
        eps: f32,
        res: *mut f32,
        tail: *mut f32,
        x_dev: *const f32,
        r_dev: *mut f32,
        wb: *const f32,
        wa: *const f32,
    ) -> i32;
    fn wg_gdn_layer_release();
    fn wg_rs_begin(x: *const f32, n: i32, hidden: i32) -> i32;
    fn wg_rs_norm(w: *const f32, eps: f32) -> i32;
    fn wg_rs_upload(x: *const f32) -> i32;
    fn wg_rs_upload_normed(x: *const f32) -> i32;
    fn wg_set_gdn_sig(sig: i32);
    fn wg_moe_abandon();
    fn wg_rs_normed_host(out: *mut f32) -> i32;
    fn wg_rs_download(out: *mut f32) -> i32;
    fn wg_rs_ptrs(r: *mut *mut f32, nrm: *mut *mut f32);
    fn wg_rs_end();
    fn wg_sgemm_xdev(w: *const f32, rows: i32, cols: i32, x_dev: *const f32, n: i32, out: *mut f32) -> i32;
    fn wg_moe_begin_dev(x_dev: *const f32, n: i32, hidden: i32) -> i32;
    fn wg_moe_end_dev(r_dev: *mut f32) -> i32;
    fn wg_gqa_proj(
        x: *const f32,
        n: i32,
        hidden: i32,
        wq: *const u8,
        sq: *const f32,
        lgq: i32,
        wk: *const u8,
        sk: *const f32,
        lgk: i32,
        wv: *const u8,
        sv: *const f32,
        lgv: i32,
        qn: *const f32,
        kn: *const f32,
        nh: i32,
        nkv: i32,
        hd: i32,
        stride: i32,
        cs: *const f32,
        half: i32,
        eps: f32,
        kdev: *mut *mut f32,
        vdev: *mut *mut f32,
        x_dev: *const f32,
    ) -> i32;
    fn wg_gqa_attn_out(
        n: i32,
        qpos0: i32,
        k: *const u8,
        v: *const u8,
        ks: *const u8,
        vs: *const u8,
        kvtype: i32,
        nh: i32,
        nkv: i32,
        hd: i32,
        stride: i32,
        scale: f32,
        gated: i32,
        rotate: i32,
        wo: *const u8,
        so: *const f32,
        lgo: i32,
        hidden: i32,
        res: *mut f32,
        qsub: i32,
        r_dev: *mut f32,
    ) -> i32;
    fn wg_gqa_layer_release();
    fn wg_pf_failed() -> *const std::ffi::c_char;
    fn wg_expert_mlp_q4(
        gq: *const u8,
        gs: *const f32,
        uq: *const u8,
        us: *const f32,
        dq: *const u8,
        ds: *const f32,
        hidden: i32,
        inter: i32,
        log2group: i32,
        x: *const f32,
        n: i32,
        y: *mut f32,
    ) -> i32;
    fn wg_expert_release();
    fn wg_experts_mlp_q4(
        ptrs: *const u64,
        counts: *const i32,
        ne: i32,
        hidden: i32,
        inter: i32,
        log2group: i32,
        x: *const f32,
        y: *mut f32,
    ) -> i32;
    fn wg_experts_release();
    fn wg_moe_begin(x: *const f32, n: i32, hidden: i32) -> i32;
    fn wg_experts_mlp_q4_acc(
        ptrs: *const u64,
        counts: *const i32,
        ne: i32,
        hidden: i32,
        inter: i32,
        log2group: i32,
        rowidx: *const i32,
        w: *const f32,
    ) -> i32;
    fn wg_moe_end(out: *mut f32) -> i32;
    fn wg_moe_release();
    fn wg_peek_error(msg: *mut *const std::ffi::c_char) -> i32;
    fn wg_host_register(p: *mut u8, bytes: usize) -> i32;
    fn wg_host_unregister(p: *mut u8);
}

/// A host buffer page-locked for as long as this guard lives. The pager's
/// readers copy every expert they read through one; pinned, that copy is a
/// DMA instead of a bounce through the driver's staging. `WEAVER_PIN_READERS=0`
/// leaves them pageable, for an A/B. A refusal leaves the buffer pageable and
/// the guard inert.
pub struct HostPin(*mut u8);

// SAFETY: the guard holds an address, not a reference; it only hands it back to
// the driver on drop.
unsafe impl Send for HostPin {}

impl HostPin {
    /// # Safety
    /// `p` must point to `bytes` bytes that outlive the guard.
    pub unsafe fn new(p: *mut u8, bytes: usize) -> HostPin {
        let off = std::env::var("WEAVER_PIN_READERS").map(|v| v == "0").unwrap_or(false);
        if off || p.is_null() || bytes == 0 || !super::init() || wg_host_register(p, bytes) != 0 {
            return HostPin(std::ptr::null_mut());
        }
        HostPin(p)
    }

    /// Whether the pages are actually locked (registration can be refused).
    pub fn pinned(&self) -> bool {
        !self.0.is_null()
    }
}

impl Drop for HostPin {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { wg_host_unregister(self.0) }
        }
    }
}

/// Says once, per path, why a device prefill fell back to the host: a full
/// card is a budget question, not a bug, but a silent fallback looks like the
/// kernel is slow.
fn declined(what: &'static str, rc: i32) {
    use std::sync::Mutex;
    static SAID: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    let said = SAID.get_or_init(|| Mutex::new(Vec::new()));
    let mut s = said.lock().expect("declined lock");
    // rc -1 is usually a refused allocation, which (cleared at the allocation)
    // is no CUDA error any more: name the buffer instead. Taken on every
    // decline, printed or not, so a name never outlives its own refusal and
    // turns up on someone else's.
    let refused = unsafe {
        let p = wg_pf_failed();
        (!p.is_null()).then(|| std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned())
    };
    if !s.contains(&what) {
        s.push(what);
        if std::env::var_os("WEAVER_TUI").is_none() {
            match refused {
                Some(b) => eprintln!("  prefill: device {what} declined (rc {rc}: no room for {b}); host path"),
                None => eprintln!("  prefill: device {what} declined (rc {rc}: {}); host path", super::last_error()),
            }
        }
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Rows below which the host path is kept. `WEAVER_PREFILL_GPU_MIN=0` turns
/// the device prefill off entirely, so the two paths stay comparable in one
/// binary.
pub fn prefill_min_rows() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| match env_usize("WEAVER_PREFILL_GPU_MIN", 64) {
        0 => usize::MAX,
        n => n,
    })
}

/// Rows per device call. Bounds the staging VRAM: the 35B's gated query row is
/// 32 KiB, so 1024 rows stage 32 MiB of queries and 16 MiB of output.
fn sub_rows() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| env_usize("WEAVER_PREFILL_SUB", 1024).max(16))
}

/// Cache positions per attention segment.
fn seg_rows() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| env_usize("WEAVER_PREFILL_SEG", 8192).max(64))
}

/// `out[t*rows + r] = w[r] . x[t]` for `n` rows, f32 throughout. For the MoE
/// router, where the scores decide a top-k and stay at full width.
pub fn router_gemm(w: &[f32], rows: usize, cols: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool {
    if n < prefill_min_rows() || !super::init() || w.len() < rows * cols || x.len() < n * cols || out.len() < n * rows {
        return false;
    }
    let sub = sub_rows().max(256);
    let mut r0 = 0;
    while r0 < n {
        let m = (n - r0).min(sub);
        let rc = unsafe {
            wg_sgemm_host(
                w.as_ptr(),
                rows as i32,
                cols as i32,
                x[r0 * cols..].as_ptr(),
                m as i32,
                out[r0 * rows..].as_mut_ptr(),
            )
        };
        if rc != 0 {
            declined("router", rc);
            return false;
        }
        r0 += m;
    }
    true
}

/// The GatedDeltaNet scan over `n` tokens on the device.
///
/// `mixed` is the pre-conv projection `[n][conv_dim]`, `hist` the conv history
/// `[taps-1][conv_dim]` before the first row, `zo` holds `z` on entry and the
/// gated, normed output on return, and `state` is advanced in place. The
/// caller rolls the conv history forward; nothing else changes on the host.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill(
    mixed: &[f32],
    hist: &[f32],
    conv: &[f32],
    zo: &mut [f32],
    b: &[f32],
    a: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm: &[f32],
    state: &mut [f32],
    n: usize,
    conv_dim: usize,
    taps: usize,
    nkh: usize,
    nvh: usize,
    dk: usize,
    dv: usize,
    eps: f32,
) -> bool {
    if n < prefill_min_rows() {
        return false;
    }
    gdn_prefill_with(
        mixed, hist, conv, zo, b, a, a_log, dt_bias, norm, state, n, conv_dim, taps, nkh, nvh, dk,
        dv, eps, sub_rows(),
    )
}

/// [`gdn_prefill`] with an explicit sub-batch, and no minimum: the tests use it
/// to cross sub-batch boundaries on small inputs.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_with(
    mixed: &[f32],
    hist: &[f32],
    conv: &[f32],
    zo: &mut [f32],
    b: &[f32],
    a: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm: &[f32],
    state: &mut [f32],
    n: usize,
    conv_dim: usize,
    taps: usize,
    nkh: usize,
    nvh: usize,
    dk: usize,
    dv: usize,
    eps: f32,
    sub: usize,
) -> bool {
    if n == 0 || sub == 0 || !super::init() {
        return false;
    }
    let hist_rows = taps.saturating_sub(1);
    let vd = nvh * dv;
    if mixed.len() < n * conv_dim
        || hist.len() < hist_rows * conv_dim
        || conv.len() < conv_dim * taps
        || zo.len() < n * vd
        || b.len() < n * nvh
        || a.len() < n * nvh
        || state.len() < nvh * dk * dv
    {
        return false;
    }
    // Sub-batches: the state is carried on the host between them, and the
    // conv history of sub-batch i+1 is the tail of sub-batch i's input. A
    // refused allocation halves the sub-batch (down to 64) and carries on.
    let mut sub = sub;
    let mut histbuf = hist[..hist_rows * conv_dim].to_vec();
    let mut r0 = 0;
    while r0 < n {
        let m = (n - r0).min(sub);
        let rc = unsafe {
            wg_gdn_prefill(
                mixed[r0 * conv_dim..].as_ptr(),
                histbuf.as_ptr(),
                conv.as_ptr(),
                zo[r0 * vd..].as_mut_ptr(),
                b[r0 * nvh..].as_ptr(),
                a[r0 * nvh..].as_ptr(),
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                norm.as_ptr(),
                state.as_mut_ptr(),
                m as i32,
                conv_dim as i32,
                taps as i32,
                nkh as i32,
                nvh as i32,
                dk as i32,
                dv as i32,
                eps,
            )
        };
        if rc == -1 && m > 64 {
            sub = (m / 2).max(64);
            continue;
        }
        if rc != 0 {
            declined("gdn", rc);
            return false;
        }
        if hist_rows > 0 {
            roll_history(&mut histbuf, &mixed[r0 * conv_dim..(r0 + m) * conv_dim], conv_dim);
        }
        r0 += m;
    }
    true
}

/// `hist` is the last `hist.len() / conv_dim` frames before `rows`; make it
/// the last that many frames after them, copying only those frames.
pub(crate) fn roll_history(hist: &mut [f32], rows: &[f32], conv_dim: usize) {
    let h = hist.len() / conv_dim;
    let m = rows.len() / conv_dim;
    if m >= h {
        hist.copy_from_slice(&rows[(m - h) * conv_dim..]);
    } else {
        hist.copy_within(m * conv_dim.., 0);
        hist[(h - m) * conv_dim..].copy_from_slice(rows);
    }
}

/// Causal GQA attention for `n` rows at positions `qpos0..` against the whole
/// cache `[0, qpos0 + n)`. `q` is `[n][nh*stride]` after rope and norm; `out`
/// is `[n][nh*hd]`. The cache stays on the host and is streamed through.
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill(
    q: &[f32],
    n: usize,
    qpos0: usize,
    k: &KvBuf,
    v: &KvBuf,
    nh: usize,
    nkv: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    scale: f32,
    out: &mut [f32],
) -> bool {
    if n < prefill_min_rows() {
        return false;
    }
    attn_prefill_with(q, n, qpos0, k, v, nh, nkv, hd, stride, gated, scale, out, sub_rows(), seg_rows())
}

/// [`attn_prefill`] with explicit query sub-batch and cache segment sizes, and
/// no minimum: the tests use it to cross both boundaries on small inputs.
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill_with(
    q: &[f32],
    n: usize,
    qpos0: usize,
    k: &KvBuf,
    v: &KvBuf,
    nh: usize,
    nkv: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    scale: f32,
    out: &mut [f32],
    qsub: usize,
    seg: usize,
) -> bool {
    if n == 0 || qsub == 0 || seg == 0 || !super::init() || !matches!(hd, 64 | 128 | 256) || nkv == 0 || nh % nkv != 0 {
        return false;
    }
    if !super::fa_fits(hd, k.width()) {
        declined("attention shared memory", -1);
        return false;
    }
    let len = qpos0 + n;
    let kv_elems = len * nkv * hd;
    if q.len() < n * nh * stride || out.len() < n * nh * hd || k.len() < kv_elems || v.len() < kv_elems {
        return false;
    }
    let (kp, vp, ty): (*const u8, *const u8, i32) = match (k, v) {
        (KvBuf::F32(a), KvBuf::F32(b)) => (a.as_ptr() as *const u8, b.as_ptr() as *const u8, 0),
        (KvBuf::F16(a), KvBuf::F16(b)) => (a.as_ptr() as *const u8, b.as_ptr() as *const u8, 1),
        (KvBuf::BF16(a), KvBuf::BF16(b)) => (a.as_ptr() as *const u8, b.as_ptr() as *const u8, 2),
        _ => return false,
    };
    // A full card refuses the scratch (rc -1); halve the batch and the segment
    // and try again before giving the whole thing to the host scan, which at
    // 32k is minutes against seconds.
    let (mut qs, mut sg) = (qsub, seg);
    loop {
        let rc = unsafe {
            wg_attn_prefill(
                q.as_ptr(),
                n as i32,
                qpos0 as i32,
                kp,
                vp,
                ty,
                nh as i32,
                nkv as i32,
                hd as i32,
                stride as i32,
                scale,
                gated as i32,
                out.as_mut_ptr(),
                qs as i32,
                sg as i32,
            )
        };
        if rc == 0 {
            return true;
        }
        if rc != -1 || (qs <= 64 && sg <= 512) {
            declined("attention", rc);
            return false;
        }
        qs = (qs / 2).max(64);
        sg = (sg / 2).max(512);
    }
}

/// One routed expert's whole MLP on the card: `y = down(silu(gate x) * up x)`
/// for `n` rows, with the three 4-bit matrices already in VRAM (a pager slot).
/// One upload, one download and one sync per expert, where three GEMM calls
/// cost three of each.
#[allow(clippy::too_many_arguments)]
pub fn expert_mlp_q4_dev(
    gate: (u64, u64),
    up: (u64, u64),
    down: (u64, u64),
    hidden: usize,
    inter: usize,
    group: usize,
    xs: &[f32],
    n: usize,
    y: &mut [f32],
) -> bool {
    if n == 0
        || !super::init()
        || !group.is_power_of_two()
        || group % 32 != 0
        || hidden % 32 != 0
        || inter % 32 != 0
        || xs.len() < n * hidden
        || y.len() < n * hidden
        || [gate.0, gate.1, up.0, up.1, down.0, down.1].contains(&0)
    {
        return false;
    }
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_expert_mlp_q4(
            gate.0 as *const u8,
            gate.1 as *const f32,
            up.0 as *const u8,
            up.1 as *const f32,
            down.0 as *const u8,
            down.1 as *const f32,
            hidden as i32,
            inter as i32,
            group.trailing_zeros() as i32,
            xs.as_ptr(),
            n as i32,
            y.as_mut_ptr(),
        )
    };
    super::prof::prof_add(super::prof::PROF_Q4_EXPERT, t0.elapsed().as_nanos() as u64, n * hidden);
    if rc != 0 {
        declined("expert", rc);
    }
    rc == 0
}

/// Several routed experts' MLPs in one launch per projection. `ptrs[e]` is
/// expert `e`'s device addresses `[gate q, gate s, up q, up s, down q, down s]`,
/// `counts[e]` its row count; `xs`/`ys` hold the experts' rows concatenated in
/// that order. The grid spans every expert at once, which is what an 80-row
/// expert on its own cannot fill.
#[allow(clippy::too_many_arguments)]
pub fn experts_mlp_q4(
    ptrs: &[[u64; 6]],
    counts: &[usize],
    hidden: usize,
    inter: usize,
    group: usize,
    xs: &[f32],
    ys: &mut [f32],
) -> bool {
    let rows: usize = counts.iter().sum();
    if ptrs.is_empty()
        || ptrs.len() != counts.len()
        || ptrs.len() > 1024
        || !super::init()
        || !group.is_power_of_two()
        || group % 32 != 0
        || hidden % 32 != 0
        || inter % 32 != 0
        || xs.len() < rows * hidden
        || ys.len() < rows * hidden
        || ptrs.iter().any(|p| p.contains(&0))
    {
        return false;
    }
    let flat: Vec<u64> = ptrs.iter().flatten().copied().collect();
    let cnt: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_experts_mlp_q4(
            flat.as_ptr(),
            cnt.as_ptr(),
            ptrs.len() as i32,
            hidden as i32,
            inter as i32,
            group.trailing_zeros() as i32,
            xs.as_ptr(),
            ys.as_mut_ptr(),
        )
    };
    super::prof::prof_add(super::prof::PROF_Q4_EXPERT, t0.elapsed().as_nanos() as u64, rows * hidden);
    if rc != 0 {
        declined("grouped experts", rc);
    } else {
        GROUPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    rc == 0
}

/// Stage a MoE layer's `n` input rows on the card and zero its accumulator, for
/// [`experts_mlp_q4_acc`]. `false` means use the host-gather path instead.
pub fn moe_begin(x: &[f32], n: usize, hidden: usize) -> bool {
    if n == 0 || x.len() < n * hidden || !super::init() {
        return false;
    }
    let rc = unsafe { wg_moe_begin(x.as_ptr(), n as i32, hidden as i32) };
    if rc != 0 {
        declined("moe staging", rc);
    }
    rc == 0
}

/// A group of experts against the rows [`moe_begin`] staged: the routed rows
/// are gathered on the card (`rowidx[r]` is the token of the group's r-th row,
/// experts' rows concatenated, `counts` each) and their outputs, times
/// `w[r]`, are added into the layer's accumulator. Nothing comes home until
/// [`moe_end`].
#[allow(clippy::too_many_arguments)]
pub fn experts_mlp_q4_acc(
    ptrs: &[[u64; 6]],
    counts: &[usize],
    rowidx: &[i32],
    w: &[f32],
    hidden: usize,
    inter: usize,
    group: usize,
) -> bool {
    let rows: usize = counts.iter().sum();
    if ptrs.is_empty()
        || ptrs.len() != counts.len()
        || ptrs.len() > 1024
        || rowidx.len() != rows
        || w.len() != rows
        || !group.is_power_of_two()
        || group % 32 != 0
        || ptrs.iter().any(|p| p.contains(&0))
    {
        return false;
    }
    let at = REFUSE_AT.load(std::sync::atomic::Ordering::Relaxed);
    if at > 0 && ACC_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == at {
        REFUSE_AT.store(0, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    let flat: Vec<u64> = ptrs.iter().flatten().copied().collect();
    let cnt: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let rc = unsafe {
        wg_experts_mlp_q4_acc(
            flat.as_ptr(),
            cnt.as_ptr(),
            ptrs.len() as i32,
            hidden as i32,
            inter as i32,
            group.trailing_zeros() as i32,
            rowidx.as_ptr(),
            w.as_ptr(),
        )
    };
    if rc != 0 {
        declined("grouped experts (device rows)", rc);
    } else {
        GROUPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    rc == 0
}

/// The layer's accumulated expert outputs, `[n][hidden]`, from [`moe_begin`]'s
/// rows, **added** into `out` (which already holds the host-computed experts).
pub fn moe_end(out: &mut [f32]) -> bool {
    unsafe { wg_moe_end(out.as_mut_ptr()) == 0 }
}

static GROUPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Grouped expert launches that ran, since the process started. For tests that
/// must know the device path was taken rather than silently declined.
pub fn grouped_launches() -> u64 {
    GROUPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Append a prefill chunk's K and V rows (`[rows][nkv][hd]` f32, K after its
/// norm and RoPE and *not* rotated) to the layer's KV mirror and to its host
/// buffers, through [`super::kv_append_device`]: the mirror then holds the
/// whole context at the cache's width (8-bit included) for the prefill
/// attention to read in place and for the decode that follows. False, with
/// nothing appended, when the card declines; the caller appends on the host.
#[allow(clippy::too_many_arguments)]
pub fn kv_append_rows(
    key: usize,
    epoch: u64,
    k: &[f32],
    v: &[f32],
    rows: usize,
    nkv: usize,
    hd: usize,
    k_host: &mut KvBuf,
    v_host: &mut KvBuf,
    prior: usize,
    stable: usize,
) -> bool {
    let n = rows * nkv * hd;
    if rows == 0 || k.len() < n || v.len() < n || !super::init() {
        return false;
    }
    let bytes = |x: &[f32]| unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, n * 4) };
    let kd = unsafe { wg_pf_stage(bytes(k).as_ptr(), n * 4, 0) };
    let vd = unsafe { wg_pf_stage(bytes(v).as_ptr(), n * 4, 1) };
    if kd.is_null() || vd.is_null() {
        declined("kv staging", -1);
        return false;
    }
    if std::env::var_os("WEAVER_PREFILL_DEBUG").is_some() {
        let mut m: *const std::ffi::c_char = std::ptr::null();
        let e = unsafe { wg_peek_error(&mut m) };
        if e != 0 {
            let text = unsafe { std::ffi::CStr::from_ptr(m) }.to_string_lossy();
            eprintln!("  kv append: a launch left error {e} pending before the store: {text}");
        }
    }
    let (klen, vlen) = (k_host.len(), v_host.len());
    let ok = super::kv_append_device(
        key, epoch, kd as u64, vd as u64, rows, nkv, hd, k_host, v_host, prior, stable,
    );
    if !ok {
        if std::env::var_os("WEAVER_PREFILL_DEBUG").is_some() {
            eprintln!(
                "  kv append refused: key {key:#x} epoch {epoch} prior {prior} stable {stable} rows {rows} \
                 width {:?} host k/v {klen}/{vlen} plan {}",
                k_host.width(),
                super::kv_plan_tokens()
            );
        }
        declined("kv append", -1);
    }
    ok
}

/// Causal GQA attention for `n` rows over the layer's KV mirror, read in
/// place at its own width. `q` is rotated already when the mirror is 8-bit.
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill_mirror(
    q: &[f32],
    n: usize,
    qpos0: usize,
    view: &super::DevKvView,
    nh: usize,
    nkv: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    scale: f32,
    out: &mut [f32],
) -> bool {
    if n == 0 || !super::init() || !matches!(hd, 64 | 128 | 256) || nkv == 0 || nh % nkv != 0 {
        return false;
    }
    if !super::fa_fits(hd, view.width) {
        declined("attention (mirror) shared memory", -1);
        return false;
    }
    if view.len < qpos0 + n || q.len() < n * nh * stride || out.len() < n * nh * hd {
        return false;
    }
    let mut qs = sub_rows();
    loop {
        let rc = unsafe {
            wg_attn_prefill_mirror(
                q.as_ptr(),
                n as i32,
                qpos0 as i32,
                view.k as *const u8,
                view.v as *const u8,
                view.ks as *const u8,
                view.vs as *const u8,
                view.code(),
                nh as i32,
                nkv as i32,
                hd as i32,
                stride as i32,
                scale,
                gated as i32,
                out.as_mut_ptr(),
                qs as i32,
            )
        };
        if rc == 0 {
            return true;
        }
        if rc != -1 || qs <= 64 {
            declined("attention (mirror)", rc);
            return false;
        }
        qs = (qs / 2).max(64);
    }
}

/// A whole GatedDeltaNet layer of a prefill with its rows on the card: the
/// `in_qkv` and `in_z` projections (4-bit device copies `qkv`, `z`, each
/// `(nibbles, scales)`), the conv, the delta-rule scan and the gated norm, and
/// the `out_proj` projection (`out`), for `n` rows of `x`. Only `res`
/// (`[n][hidden]`), the advanced `state` and the rolled conv history `hist`
/// come home. `b`/`a` are the (tiny) gate projections, computed by the caller.
/// False, with `state`/`hist` untouched, if the card declines the first
/// sub-batch; a decline later is fatal (part of the state has advanced).
/// Each weight is `(nibbles, scales, group)`, as [`q4_device_of`] returns it.
#[allow(clippy::too_many_arguments)]
pub fn gdn_layer_prefill(
    x: &[f32],
    n: usize,
    hidden: usize,
    qkv: (u64, u64, usize),
    z: (u64, u64, usize),
    out: (u64, u64, usize),
    hist: &mut [f32],
    conv: &[f32],
    b: &[f32],
    a: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm: &[f32],
    state: &mut [f32],
    conv_dim: usize,
    taps: usize,
    nkh: usize,
    nvh: usize,
    dk: usize,
    dv: usize,
    eps: f32,
    res: &mut [f32],
    io: Option<&RsIo>,
) -> bool {
    let groups_ok = [qkv.2, z.2, out.2].iter().all(|g| g.is_power_of_two() && g % 32 == 0);
    if n < prefill_min_rows() || !super::init() || !groups_ok {
        return false;
    }
    let hist_rows = taps.saturating_sub(1);
    // With device I/O the rows come from the residual stream's normed buffer and
    // the result is added into the stream: the host slices are not used.
    let (gates_dev, host_rows) = match io {
        Some(d) => (d.gates.as_ref(), false),
        None => (None, true),
    };
    if io.is_some() && gates_dev.is_none() {
        return false;
    }
    if (host_rows && (x.len() < n * hidden || res.len() < n * hidden))
        || (!host_rows && (b.len() < n * nvh || a.len() < n * nvh) && gates_dev.is_none())
        || hist.len() != hist_rows * conv_dim
        || (gates_dev.is_none() && (b.len() < n * nvh || a.len() < n * nvh))
        || state.len() < nvh * dk * dv
    {
        return false;
    }
    let mut sub = sub_rows();
    let mut tail = vec![0.0f32; hist_rows.max(1) * conv_dim];
    let mut r0 = 0;
    while r0 < n {
        let m = (n - r0).min(sub);
        let off = (r0 * hidden * 4) as u64;
        let (xd, rd) = io.map_or((std::ptr::null(), std::ptr::null_mut()), |d| {
            ((d.x + off) as *const f32, (d.r + off) as *mut f32)
        });
        let (wb, wa) = gates_dev.map_or((std::ptr::null(), std::ptr::null()), |(wb, wa)| (wb.as_ptr(), wa.as_ptr()));
        let (bp, ap) = if gates_dev.is_some() {
            (std::ptr::null(), std::ptr::null())
        } else {
            (b[r0 * nvh..].as_ptr(), a[r0 * nvh..].as_ptr())
        };
        let xp = if host_rows { x[r0 * hidden..].as_ptr() } else { std::ptr::null() };
        let rp = if host_rows { res[r0 * hidden..].as_mut_ptr() } else { std::ptr::null_mut() };
        let rc = unsafe {
            wg_gdn_layer_prefill(
                xp,
                m as i32,
                hidden as i32,
                qkv.0 as *const u8,
                qkv.1 as *const f32,
                z.0 as *const u8,
                z.1 as *const f32,
                out.0 as *const u8,
                out.1 as *const f32,
                qkv.2.trailing_zeros() as i32,
                z.2.trailing_zeros() as i32,
                out.2.trailing_zeros() as i32,
                hist.as_ptr(),
                conv.as_ptr(),
                bp,
                ap,
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                norm.as_ptr(),
                state.as_mut_ptr(),
                conv_dim as i32,
                taps as i32,
                nkh as i32,
                nvh as i32,
                dk as i32,
                dv as i32,
                eps,
                rp,
                tail.as_mut_ptr(),
                xd,
                rd,
                wb,
                wa,
            )
        };
        if rc == -1 && m > 64 {
            sub = (m / 2).max(64);
            continue;
        }
        if rc != 0 {
            assert!(r0 == 0, "device GDN layer failed part-way: {}", super::last_error());
            declined("gdn layer", rc);
            return false;
        }
        if hist_rows > 0 {
            let t = m.min(hist_rows);
            roll_history(hist, &tail[..t * conv_dim], conv_dim);
        }
        r0 += m;
    }
    GDN_LAYER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

static GDN_LAYER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Device GDN layer passes that ran. For tests.
pub fn gdn_layer_runs() -> u64 {
    GDN_LAYER.load(std::sync::atomic::Ordering::Relaxed)
}

/// One weight's 4-bit device copy as `(nibbles, scales, group)`.
pub type Q4Dev = (u64, u64, usize);

/// A full-attention layer of a prefill with its rows on the card: q/k/v
/// projections, per-head norms (`qn`/`kn`, `hd` weights each, or none), RoPE
/// from `cs` (`[n][2 * half]`, the host's own angles), the KV append to the
/// layer's mirror (and, bit for bit, its host buffers `k_host`/`v_host`), the
/// attention over the mirror and `o_proj`. `res` is `[n][hidden]`.
///
/// Runs in sub-batches of rows; each appends its K/V before it attends, so a
/// row sees every earlier row of the chunk. False, with nothing appended, if
/// the first sub-batch is declined; a decline after that is fatal (the cache
/// already holds part of the chunk). On success `*stable` is `prior + n`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_layer_prefill(
    x: &[f32],
    n: usize,
    hidden: usize,
    w: [Q4Dev; 4],
    qn: Option<&[f32]>,
    kn: Option<&[f32]>,
    nh: usize,
    nkv: usize,
    hd: usize,
    stride: usize,
    cs: &[f32],
    half: usize,
    eps: f32,
    key: usize,
    epoch: u64,
    k_host: &mut KvBuf,
    v_host: &mut KvBuf,
    prior: usize,
    stable: &mut usize,
    scale: f32,
    gated: bool,
    res: &mut [f32],
    io: Option<&RsIo>,
) -> bool {
    if n < prefill_min_rows() || !super::init() || !matches!(hd, 64 | 128 | 256) || nkv == 0 || nh % nkv != 0 {
        return false;
    }
    let host_rows = io.is_none();
    if w.iter().any(|q| !q.2.is_power_of_two() || q.2 % 32 != 0)
        || (host_rows && (x.len() < n * hidden || res.len() < n * hidden))
    {
        return false;
    }
    if cs.len() < n * 2 * half || qn.is_some_and(|v| v.len() != hd) || kn.is_some_and(|v| v.len() != hd) {
        return false;
    }
    let lg = |q: &Q4Dev| q.2.trailing_zeros() as i32;
    // An attention this card cannot launch would fail after the append (head
    // size 256 on sm_75): ask first, while declining is still clean.
    if !super::fa_fits(hd, k_host.width()) {
        declined("attention shared memory", -1);
        return false;
    }
    // Room for the whole chunk first: a mirror that has to grow part-way
    // through can find the card full, and a decline then is fatal.
    if !super::kv_reserve_device(key, epoch, k_host, v_host, prior, *stable, prior + n, nkv, hd) {
        declined("attention kv reserve", -1);
        return false;
    }
    let mut sub = sub_rows();
    let mut r0 = 0;
    while r0 < n {
        let m = (n - r0).min(sub);
        let fail = |what: &'static str, rc: i32, r0: usize| {
            assert!(r0 == 0, "device attention layer failed part-way ({what}): {}", super::last_error());
            declined(what, rc);
            false
        };
        let (mut kd, mut vd): (*mut f32, *mut f32) = (std::ptr::null_mut(), std::ptr::null_mut());
        let off = (r0 * hidden * 4) as u64;
        let (xd, rd) = io.map_or((std::ptr::null(), std::ptr::null_mut()), |d| {
            ((d.x + off) as *const f32, (d.r + off) as *mut f32)
        });
        let xp = if host_rows { x[r0 * hidden..].as_ptr() } else { std::ptr::null() };
        let rp = if host_rows { res[r0 * hidden..].as_mut_ptr() } else { std::ptr::null_mut() };
        let rc = unsafe {
            wg_gqa_proj(
                xp,
                m as i32,
                hidden as i32,
                w[0].0 as *const u8,
                w[0].1 as *const f32,
                lg(&w[0]),
                w[1].0 as *const u8,
                w[1].1 as *const f32,
                lg(&w[1]),
                w[2].0 as *const u8,
                w[2].1 as *const f32,
                lg(&w[2]),
                qn.map_or(std::ptr::null(), |v| v.as_ptr()),
                kn.map_or(std::ptr::null(), |v| v.as_ptr()),
                nh as i32,
                nkv as i32,
                hd as i32,
                stride as i32,
                cs[r0 * 2 * half..].as_ptr(),
                half as i32,
                eps,
                &mut kd,
                &mut vd,
                xd,
            )
        };
        // Nothing of this sub-batch is in the cache yet, so a refused buffer
        // can always be answered with a smaller sub-batch, at any `r0`.
        if rc == -1 && m > 64 {
            sub = (m / 2).max(64);
            continue;
        }
        if rc != 0 {
            return fail("attention projections", rc, r0);
        }
        let pos = prior + r0;
        if !super::kv_append_device(key, epoch, kd as u64, vd as u64, m, nkv, hd, k_host, v_host, pos, *stable) {
            return fail("attention kv append", -1, r0);
        }
        *stable = pos + m;
        let Some(view) = super::kv_view(key, epoch, pos + m) else {
            panic!("the KV mirror lost its rows right after the append");
        };
        let rc = unsafe {
            wg_gqa_attn_out(
                m as i32,
                pos as i32,
                view.k as *const u8,
                view.v as *const u8,
                view.ks as *const u8,
                view.vs as *const u8,
                view.code(),
                nh as i32,
                nkv as i32,
                hd as i32,
                stride as i32,
                scale,
                gated as i32,
                (view.width == crate::attn::KvWidth::I8) as i32,
                w[3].0 as *const u8,
                w[3].1 as *const f32,
                lg(&w[3]),
                hidden as i32,
                rp,
                m as i32,
                rd,
            )
        };
        if rc != 0 {
            // The rows are appended: there is no way back to the host path.
            panic!("device attention failed after the KV append (rc {rc}): {}", super::last_error());
        }
        r0 += m;
    }
    GQA_LAYER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

static GQA_LAYER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Device attention-layer passes that ran. For tests.
pub fn gqa_layer_runs() -> u64 {
    GQA_LAYER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where a device-resident layer reads its rows and adds its result: the
/// residual stream's normed rows `x` and the stream `r` itself (device
/// addresses, `[n][hidden]` f32), plus, for a GatedDeltaNet layer, its two gate
/// projections as host f32 `[nvh][hidden]` to run on the card.
pub struct RsIo {
    pub x: u64,
    pub r: u64,
    pub gates: Option<(Vec<f32>, Vec<f32>)>,
}

/// Put a prefill chunk's residual stream (`[n][hidden]`) on the card. Its
/// normed rows (`rs_norm`) are what the layers read; they add into it.
pub fn rs_begin(x: &[f32], n: usize, hidden: usize) -> bool {
    if n == 0 || x.len() < n * hidden || !super::init() {
        return false;
    }
    let rc = unsafe { wg_rs_begin(x.as_ptr(), n as i32, hidden as i32) };
    if rc != 0 {
        declined("residual stream", rc);
    }
    rc == 0
}

/// The normed rows: `rmsnorm(R) * w`.
pub fn rs_norm(w: &[f32], eps: f32) -> bool {
    unsafe { wg_rs_norm(w.as_ptr(), eps) == 0 }
}

/// `R += res` for a piece of a layer that ran on the host. Done as download,
/// add, upload: it allocates nothing on the card, so the fallback that runs
/// because the card refused memory cannot itself be refused for memory.
pub fn rs_add_host(res: &[f32]) -> bool {
    let mut r = vec![0.0f32; res.len()];
    if !rs_download(&mut r) {
        return false;
    }
    for (a, b) in r.iter_mut().zip(res) {
        *a += b;
    }
    unsafe { wg_rs_upload(r.as_ptr()) == 0 }
}

/// Drop the layer's device MoE accumulation: a launch was refused, nothing of
/// it reached the residual, and the caller reruns the layer's MoE.
pub fn moe_abandon() {
    unsafe { wg_moe_abandon() }
}

static REFUSE_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ACC_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Test hook: refuse the `at`-th grouped expert launch from now (1-based) as
/// the card would under VRAM pressure; 0 turns the hook off.
pub fn test_refuse_grouped(at: u64) {
    ACC_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    REFUSE_AT.store(at, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a refusal armed by [`test_refuse_grouped`] is still waiting (that
/// many grouped launches have not happened yet).
pub fn test_refusal_pending() -> bool {
    REFUSE_AT.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// The normed rows, home, for a piece of a layer that has to run on the host.
pub fn rs_normed_host(out: &mut [f32]) -> bool {
    unsafe { wg_rs_normed_host(out.as_mut_ptr()) == 0 }
}

/// The residual stream, home.
pub fn rs_download(out: &mut [f32]) -> bool {
    unsafe { wg_rs_download(out.as_mut_ptr()) == 0 }
}

/// `(R, N)` device addresses.
pub fn rs_ptrs() -> (u64, u64) {
    let (mut r, mut n) = (std::ptr::null_mut(), std::ptr::null_mut());
    unsafe { wg_rs_ptrs(&mut r, &mut n) };
    (r as u64, n as u64)
}

pub fn rs_end() {
    unsafe { wg_rs_end() }
}

/// Overwrite the residual stream `R` (`[n][hidden]`).
pub fn rs_upload(x: &[f32]) -> bool {
    unsafe { wg_rs_upload(x.as_ptr()) == 0 }
}

/// Overwrite the normed rows `N` the layers read: a stream model writes each
/// block's input here (the connections' mix, not a norm of `R`).
pub fn rs_upload_normed(x: &[f32]) -> bool {
    unsafe { wg_rs_upload_normed(x.as_ptr()) == 0 }
}

/// The GatedDeltaNet prefill output gate: sigmoid(z) when `sig`, else silu(z).
pub fn set_gdn_sig(sig: bool) {
    unsafe { wg_set_gdn_sig(sig as i32) }
}

/// `out[t*rows + r] = w[r] . x[t]` with `x` the residual stream's normed rows on
/// the card. For the router (and the shared-expert gate, as one more row).
pub fn sgemm_xdev(w: &[f32], rows: usize, cols: usize, x_dev: u64, n: usize, out: &mut [f32]) -> bool {
    if w.len() < rows * cols || out.len() < n * rows || x_dev == 0 {
        return false;
    }
    let rc = unsafe { wg_sgemm_xdev(w.as_ptr(), rows as i32, cols as i32, x_dev as *const f32, n as i32, out.as_mut_ptr()) };
    if rc != 0 {
        declined("router (device rows)", rc);
    }
    rc == 0
}

/// [`moe_begin`] over rows already on the card.
pub fn moe_begin_dev(x_dev: u64, n: usize, hidden: usize) -> bool {
    let rc = unsafe { wg_moe_begin_dev(x_dev as *const f32, n as i32, hidden as i32) };
    if rc != 0 {
        declined("moe staging (device rows)", rc);
    }
    rc == 0
}

/// [`moe_end`] into the device residual.
pub fn moe_end_dev(r_dev: u64) -> bool {
    unsafe { wg_moe_end_dev(r_dev as *mut f32) == 0 }
}

/// The 4-bit device copy a dense weight has, as `(nibbles, scales, group)`:
/// a `W::Q4` payload in its natural column order, or the copy
/// `Model::shed_dense_to_q4` registered for an f32 or bf16 host tensor. These
/// are the bytes the batched GEMM already multiplies by; a prefill stage that
/// keeps its rows on the card uses them directly.
pub fn q4_device_of(w: &crate::math::W, rows: usize, cols: usize) -> Option<(u64, u64, usize)> {
    use crate::math::W;
    match w {
        W::Q4(q) => {
            if !q.perm.is_empty() || q.rows != rows || q.cols != cols {
                return None;
            }
            q.device().map(|(dq, ds)| (dq, ds, q.group))
        }
        W::F32(v) => super::kernels::q4_dev_of((v.as_ptr() as usize, v.len()), rows, cols)
            .map(|d| (d.q, d.s, d.group)),
        W::Bf16(v) => super::kernels::q4_dev_of((v.as_ptr() as usize, v.len()), rows, cols)
            .map(|d| (d.q, d.s, d.group)),
    }
}

/// Free the prefill's staging VRAM.
pub fn prefill_release() {
    if super::init() {
        unsafe {
            wg_prefill_release();
            wg_expert_release();
            wg_experts_release();
            wg_moe_release();
            wg_gdn_layer_release();
            wg_gqa_layer_release();
        }
    }
}
