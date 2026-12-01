//! The device GEMV kernels.
//!
//! Four shapes of the same multiplication, and the differences between them are
//! all about *where the weights live*:
//!
//! * `gemv` / `gemv_bf16` — a dense weight matrix, bf16 or f32, mirrored in
//!   VRAM. The bias is mirrored on demand: they are per-layer vectors of a few
//!   KiB, so one upload each, and leaving them out would have sent every biased
//!   projection (Qwen2.5's q/k/v, 72 calls per token) to the CPU.
//! * `q4_gemv` — one weight at 4 bits, addressed by device pointer, so a miss
//!   costs a single copy into a preallocated slot and nothing else.
//! * `q4_gemv_batch` / `q4_gemv_batch_x` — the same, for a whole layer of
//!   experts at once. The point is launch count, not arithmetic: a decode layer
//!   is `top_k` experts and every single-expert GEMV costs a launch plus a
//!   stream sync (~69 us measured), which at 48 layers x 8 experts x 2
//!   projections is 53 ms of a ~100 ms token.
//!
//! And one more, the mirror's own: `q4_register` moves a *dense* tensor to 4
//! bits on the device and frees its wider copy, which is how the expert cache
//! gets bigger on a card this small.

use std::sync::{Mutex, OnceLock};

use super::ffi::{
    wg_gemm_bf16, wg_gemm_q4, wg_gemv, wg_gemv_bf16, wg_gemv_q4, wg_gemv_q4_batch,
    wg_gemv_q4_batch_x, wg_gemv_q4_many,
};
use super::mirror::{lookup, lookup_f32, mirror, mirror_b, upload};
use super::prof::{prof_add, PROF_BATCH, PROF_BATCH_X, PROF_BF16, PROF_F32, PROF_Q4_DENSE, PROF_Q4_EXPERT};

/// Run `out = w * x (+ bias)` on the device when this weight is resident.
///
/// A bias is mirrored on demand: they are per-layer vectors of a few KiB, so
/// one upload each, and leaving them out would have sent every biased
/// projection (Qwen2.5's q/k/v, 72 calls per token) to the CPU.
pub fn gemv(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if rows > i32::MAX as usize || cols > i32::MAX as usize || out.len() < rows {
        return false;
    }
    let bdev = match bias {
        None => std::ptr::null(),
        Some(b) => match lookup_f32(b) {
            Some(p) => p,
            None => {
                if !upload(b) {
                    return false;
                }
                match lookup_f32(b) {
                    Some(p) => p,
                    None => return false,
                }
            }
        },
    };
    if let Some(dev) = lookup(w) {
        let t0 = std::time::Instant::now();
        let rc = unsafe {
            wg_gemv_bf16(
                dev as *const u16,
                rows as i32,
                cols as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
                bdev,
            )
        };
        prof_add(PROF_BF16, t0.elapsed().as_nanos() as u64, rows);
        return rc == 0;
    }
    let Some(dev) = lookup_f32(w) else { return false };
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemv(dev, rows as i32, cols as i32, x.as_ptr(), out.as_mut_ptr(), bdev)
    };
    prof_add(PROF_F32, t0.elapsed().as_nanos() as u64, rows);
    rc == 0
}

/// `out = w * x (+ bias)` when `w` is a *host bf16* buffer mirrored in VRAM.
///
/// `gemv` takes f32 weights and converts at upload; this is the same device
/// kernel for weights that are already bf16 in RAM, which is what lets the
/// 35B's dense half exist at all on a 15 GB box.
pub fn gemv_bf16(
    w: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if rows > i32::MAX as usize || cols > i32::MAX as usize || out.len() < rows {
        return false;
    }
    let dev = {
        let m = mirror_b().lock().expect("mirror lock");
        m.get(&(w.as_ptr() as usize, w.len())).copied()
    };
    let Some(dev) = dev else { return false };
    let bdev = match bias {
        None => std::ptr::null(),
        Some(b) => match lookup_f32(b) {
            Some(p) => p,
            None => {
                if !upload(b) {
                    return false;
                }
                match lookup_f32(b) {
                    Some(p) => p,
                    None => return false,
                }
            }
        },
    };
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemv_bf16(
            dev as *const u16,
            rows as i32,
            cols as i32,
            x.as_ptr(),
            out.as_mut_ptr(),
            bdev,
        )
    };
    prof_add(PROF_BF16, t0.elapsed().as_nanos() as u64, rows);
    rc == 0
}

/// `out = dequant(w) * x` with `w` living in VRAM at 4 bits per weight.
///
/// `w` and `scales` are device addresses inside one expert blob, so a miss
/// costs a single copy into a preallocated slot and nothing else.
pub fn q4_gemv(
    w: u64,
    scales: u64,
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    q4_gemv_cat(PROF_Q4_DENSE, w, scales, rows, cols, group, x, out)
}

/// The same call, counted as an expert projection.
///
/// Identical arithmetic and identical cost per call; the distinction is only
/// for the profile, and it is the one that matters: these read a different blob
/// every layer, and there are ~768 of them per token against ~240 dense ones.
pub fn q4_gemv_expert(
    w: u64,
    scales: u64,
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    q4_gemv_cat(PROF_Q4_EXPERT, w, scales, rows, cols, group, x, out)
}

fn q4_gemv_cat(
    cat: usize,
    w: u64,
    scales: u64,
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    if w == 0
        || scales == 0
        || rows == 0
        || cols == 0
        || out.len() < rows
        || x.len() < cols
        || !group.is_power_of_two()
    {
        return false;
    }
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemv_q4(
            w as *const u8,
            scales as *const f32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            x.as_ptr(),
            out.as_mut_ptr(),
            std::ptr::null(),
        )
    };
    prof_add(cat, t0.elapsed().as_nanos() as u64, rows);
    rc == 0
}

/// `out[e*rows..] = dequant(bases[e]) * x` for every expert, in one launch.
///
/// `bases` are `(nibbles, scales)` device addresses, one pair per expert. The
/// point is launch count, not arithmetic: a decode layer is `top_k` experts and
/// every single-expert GEMV costs a launch plus a stream sync (~69 us measured),
/// which at 48 layers x 8 experts x 2 projections is 53 ms of a ~100 ms token.
/// One grid over the layer is 2 launches and 2 syncs regardless of `top_k`.
pub fn q4_gemv_batch(
    bases: &[(u64, u64)],
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    let n = bases.len();
    if n == 0
        || rows == 0
        || cols == 0
        || out.len() < n * rows
        || x.len() < cols
        || !group.is_power_of_two()
        || bases.iter().any(|b| b.0 == 0 || b.1 == 0)
        || !super::init()
    {
        return false;
    }
    let q: Vec<u64> = bases.iter().map(|b| b.0).collect();
    let s: Vec<u64> = bases.iter().map(|b| b.1).collect();
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemv_q4_batch(
            q.as_ptr(),
            s.as_ptr(),
            n as i32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            x.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    prof_add(PROF_BATCH, t0.elapsed().as_nanos() as u64, n * rows);
    rc == 0
}

/// Same, but expert `e` multiplies its own activation row (`x[e*cols..]`) —
/// the `down` projection, where each expert has its own hidden vector.
pub fn q4_gemv_batch_x(
    bases: &[(u64, u64)],
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    let n = bases.len();
    if n == 0
        || rows == 0
        || cols == 0
        || out.len() < n * rows
        || x.len() < n * cols
        || !group.is_power_of_two()
        || bases.iter().any(|b| b.0 == 0 || b.1 == 0)
        || !super::init()
    {
        return false;
    }
    let q: Vec<u64> = bases.iter().map(|b| b.0).collect();
    let s: Vec<u64> = bases.iter().map(|b| b.1).collect();
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemv_q4_batch_x(
            q.as_ptr(),
            s.as_ptr(),
            n as i32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            x.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    prof_add(PROF_BATCH_X, t0.elapsed().as_nanos() as u64, n * rows);
    rc == 0
}

/// A dense tensor resident in VRAM at 4 bits: nibbles plus per-group scales.
#[derive(Clone, Copy)]
pub(super) struct Q4Dev {
    pub(super) q: u64,
    pub(super) s: u64,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) group: usize,
}

pub(super) fn q4_map() -> &'static Mutex<std::collections::HashMap<(usize, usize), Q4Dev>> {
    type Map = std::collections::HashMap<(usize, usize), Q4Dev>;
    static M: OnceLock<Mutex<Map>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Move one dense tensor to 4 bits on the device, freeing its wider copy.
///
/// This is how the expert cache gets bigger on a card this small: the attention
/// stack and token table are ~2.4 GiB at bf16 and ~0.7 GiB at int4, and what
/// that frees is ~700 more expert slots. Nothing is converted unless asked, so
/// a CPU run and the default GPU run are unchanged.
pub fn q4_register(w: &[f32], rows: usize, cols: usize) -> bool {
    register_q4_rows((w.as_ptr() as usize, w.len()), rows, cols, w.len(), |r, row| {
        row.copy_from_slice(&w[r * cols..(r + 1) * cols])
    })
    .is_some()
}

/// Same, for a host tensor that is already bf16.
///
/// The row is widened into a scratch buffer rather than the tensor, so the
/// largest table in a checkpoint never exists at f32 width: a 248k x 2048
/// embedding would be 2 GB widened whole, and 8 KiB a row. This is what lets
/// host bf16 (the only way this box can hold the model at all) use the 4-bit
/// dense path.
pub fn q4_register_bf16(w: &[u16], rows: usize, cols: usize) -> bool {
    register_q4_rows((w.as_ptr() as usize, w.len()), rows, cols, w.len(), |r, row| {
        for (o, &h) in row.iter_mut().zip(&w[r * cols..(r + 1) * cols]) {
            *o = crate::math::bf16_to_f32(h);
        }
    })
    .is_some()
}

/// Shared body: `row_of` fills one row at f32, `key` is how the tensor will be
/// found again (`q4_matvec*`), and `len` is the element count the key implies.
fn register_q4_rows(
    key: (usize, usize),
    rows: usize,
    cols: usize,
    len: usize,
    row_of: impl Fn(usize, &mut [f32]) + Sync,
) -> Option<Q4Dev> {
    if !super::init() || rows == 0 || cols == 0 || rows * cols != len {
        return None;
    }
    let group = if cols % 128 == 0 {
        128
    } else if cols % 32 == 0 {
        32
    } else {
        return None;
    };
    let ng = cols.div_ceil(group);
    let mut q = vec![0u8; rows * cols / 2];
    let mut s = vec![0f32; rows * ng];
    // Rows are independent, and registering a large checkpoint is the one place
    // the whole model is touched on the CPU: the 4B's 4.2 B weights took ~24 s
    // serially against 1.3 s to read the shards. Split them across the cores.
    // Every row still goes through the same `quantize_row`, so the nibbles and
    // scales are identical to the serial path; only which thread writes them
    // changes. Small tensors stay serial, where spawning costs more than it saves.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let threads = if rows * cols >= (1 << 20) { threads } else { 1 };
    let chunk = rows.div_ceil(threads);
    let quantize = |r: usize, q_row: &mut [u8], s_row: &mut [f32]| {
        let mut row = vec![0f32; cols];
        row_of(r, &mut row);
        weaver_pager::q4::quantize_row(&row, group, q_row, s_row);
    };
    if threads > 1 {
        std::thread::scope(|scope| {
            for (i, (qc, sc)) in q
                .chunks_mut(chunk * (cols / 2))
                .zip(s.chunks_mut(chunk * ng))
                .enumerate()
            {
                let quantize = &quantize;
                scope.spawn(move || {
                    for (j, (q_row, s_row)) in
                        qc.chunks_mut(cols / 2).zip(sc.chunks_mut(ng)).enumerate()
                    {
                        quantize(i * chunk + j, q_row, s_row);
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            quantize(
                r,
                &mut q[r * (cols / 2)..(r + 1) * (cols / 2)],
                &mut s[r * ng..(r + 1) * ng],
            );
        }
    }
    let qd = super::alloc(q.len())?;
    let sd = match super::alloc(s.len() * 4) {
        Some(p) => p,
        None => {
            super::free_ptr(qd);
            return None;
        }
    };
    // SAFETY: `s` is a live f32 slice; this view is exactly its bytes.
    let sb = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    if !super::copy_in(qd, &q) || !super::copy_in(sd, sb) {
        super::free_ptr(qd);
        super::free_ptr(sd);
        return None;
    }

    // Verify the kernel against the CPU over the very nibbles just uploaded.
    // A wrong scale offset or group stride here would damage every logit, and
    // this is the only check that covers the dense path. The bf16 copy is still
    // present, so a bad conversion can be refused instead of used.
    let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let mut got = vec![0.0f32; rows];
    if !q4_gemv(qd, sd, rows, cols, group, &x, &mut got) {
        super::free_ptr(qd);
        super::free_ptr(sd);
        return None;
    }
    // The same check over every row, split the same way: this is a full CPU
    // pass over the matrix, and serial it was a second or more per large tensor.
    let (mut worst, mut scale) = (0.0f32, 0.0f32);
    if threads > 1 {
        let parts: Vec<(f32, f32)> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (i, g) in got.chunks(chunk).enumerate() {
                let (q, s, x) = (&q, &s, &x);
                handles.push(scope.spawn(move || {
                    let (mut worst, mut scale) = (0.0f32, 0.0f32);
                    for (j, &gv) in g.iter().enumerate() {
                        let r = i * chunk + j;
                        let want = weaver_pager::q4::row_dot(
                            &q[r * (cols / 2)..(r + 1) * (cols / 2)],
                            &s[r * ng..(r + 1) * ng],
                            cols,
                            group,
                            x,
                        );
                        worst = worst.max((want - gv).abs());
                        scale = scale.max(want.abs());
                    }
                    (worst, scale)
                }));
            }
            handles.into_iter().map(|h| h.join().expect("q4 verify thread")).collect()
        });
        for (w, sc) in parts {
            worst = worst.max(w);
            scale = scale.max(sc);
        }
    } else {
        for r in 0..rows {
            let want = weaver_pager::q4::row_dot(
                &q[r * (cols / 2)..(r + 1) * (cols / 2)],
                &s[r * ng..(r + 1) * ng],
                cols,
                group,
                &x,
            );
            worst = worst.max((want - got[r]).abs());
            scale = scale.max(want.abs());
        }
    }
    if worst > 1e-4 * scale.max(1.0) {
        super::free_ptr(qd);
        super::free_ptr(sd);
        return None;
    }

    let dev = Q4Dev {
        q: qd,
        s: sd,
        rows,
        cols,
        group,
    };
    // The wider copy is redundant now; freeing it is the point.
    for m in [mirror(), mirror_b()] {
        let mut g = m.lock().expect("mirror lock");
        if let Some(p) = g.remove(&key) {
            super::free_ptr(p as u64);
        }
    }
    q4_map().lock().expect("q4 lock").insert(key, dev);
    Some(dev)
}

/// `out = w * x` when `w` has been registered at 4 bits; false otherwise.
///
/// Deliberately independent of the environment: what a tensor is stored as is
/// a property of the tensor, so whoever registered it gets it back.
pub fn q4_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> bool {
    let key = (w.as_ptr() as usize, w.len());
    let dev = {
        let m = q4_map().lock().expect("q4 lock");
        m.get(&key).copied()
    };
    match dev {
        Some(d) if d.rows == rows && d.cols == cols => {
            q4_gemv(d.q, d.s, rows, cols, d.group, x, out)
        }
        _ => false,
    }
}

/// [`q4_matvec`] for a host tensor held as bf16.
pub fn q4_matvec_bf16(w: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> bool {
    let key = (w.as_ptr() as usize, w.len());
    let dev = {
        let m = q4_map().lock().expect("q4 lock");
        m.get(&key).copied()
    };
    match dev {
        Some(d) if d.rows == rows && d.cols == cols => {
            q4_gemv(d.q, d.s, rows, cols, d.group, x, out)
        }
        _ => false,
    }
}

/// `out = W_i * x` for a group of 4-bit weights that share one input, written
/// back to back: one staging copy and one readback for the group. False when
/// any weight is not registered at 4 bits (the caller falls back to `mm`).
pub fn q4_matvec_many_bf16(items: &[(&[u16], usize, usize)], x: &[f32], out: &mut [f32]) -> bool {
    let n = items.len();
    if n < 2 || !super::init() {
        return false;
    }
    let (mut q, mut s, mut rows) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut cols, mut group, mut total) = (0usize, 0usize, 0usize);
    for (i, &(w, r, c)) in items.iter().enumerate() {
        let dev = {
            let m = q4_map().lock().expect("q4 lock");
            m.get(&(w.as_ptr() as usize, w.len())).copied()
        };
        let Some(d) = dev else { return false };
        if d.rows != r || d.cols != c || c == 0 {
            return false;
        }
        if i == 0 {
            cols = c;
            group = d.group;
        } else if c != cols || d.group != group {
            return false;
        }
        q.push(d.q);
        s.push(d.s);
        rows.push(r as i32);
        total += r;
    }
    if total != out.len() || x.len() != cols {
        return false;
    }
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemv_q4_many(
            n as i32,
            q.as_ptr(),
            s.as_ptr(),
            rows.as_ptr(),
            cols as i32,
            group.trailing_zeros() as i32,
            x.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    prof_add(PROF_Q4_DENSE, t0.elapsed().as_nanos() as u64, total);
    rc == 0
}

/// The two forms of the 4-bit GEMM on the same random `rows x cols` weight and
/// `n` tokens: `(ms first form, ms second form, outputs whose bits differ)`.
pub fn q4_gemm_selftest(rows: usize, cols: usize, n: usize, group: usize, iters: usize) -> Option<(f32, f32, i64)> {
    if !super::init() || !group.is_power_of_two() {
        return None;
    }
    let (mut a, mut b, mut m) = (0f32, 0f32, 0i64);
    let rc = unsafe {
        super::ffi::wg_gemm_q4_selftest(
            rows as i32,
            cols as i32,
            n as i32,
            group.trailing_zeros() as i32,
            iters as i32,
            &mut a,
            &mut b,
            &mut m,
        )
    };
    (rc == 0).then_some((a, b, m))
}

/// The exact second form against a faster, less precise one (`mode` 1 = fp16
/// accumulate per 32-column group, 2 = int8 weights x int8 activations) on the
/// same random data: `(ms exact, ms new, [exact max err, exact mean err, ref rms,
/// new max err, new mean err, max |diff|, mean |diff|])` with errors against an
/// f64 reference on sampled outputs, normalised by the reference's rms.
pub fn q4_gemm_selftest_mode(
    rows: usize,
    cols: usize,
    n: usize,
    group: usize,
    iters: usize,
    mode: i32,
    outliers: bool,
) -> Option<(f32, f32, [f64; 7])> {
    if !super::init() || !group.is_power_of_two() {
        return None;
    }
    let (mut a, mut b, mut e) = (0f32, 0f32, [0f64; 7]);
    let rc = unsafe {
        super::ffi::wg_gemm_q4_selftest_mode(
            rows as i32,
            cols as i32,
            n as i32,
            group.trailing_zeros() as i32,
            iters as i32,
            mode,
            outliers as i32,
            &mut a,
            &mut b,
            e.as_mut_ptr(),
        )
    };
    (rc == 0).then_some((a, b, e))
}

/// Release every 4-bit dense tensor the device holds.
pub(super) fn release_q4() {
    for (_, d) in q4_map().lock().expect("q4 lock").drain() {
        super::free_ptr(d.q);
        super::free_ptr(d.s);
    }
}

// --- batched projections: many tokens, one weight (prefill) -------------------
//
// The per-row entry points above are a launch, two copies and a stream sync per
// token. These take all `n` tokens of a prefill in one call: one copy in, one
// tensor-core GEMM, one copy out, and the weight read once per 64 tokens instead
// of once per token. The arithmetic is fp16 x fp16 -> f32 on the tensor cores,
// so the results agree with the GEMV to a bound (`2^-11` of `sum |w x|`, see the
// kernel's header in weaver_gpu.cu) rather than bit for bit — which is why
// decode (`n == 1`) never comes here, and why below [`gemm_min_rows`] the GEMV
// still runs.

/// Input rows at which a batched projection goes to the tensor-core GEMM.
///
/// `WEAVER_GEMM_MIN=0` turns the GEMM off (every row back on the GEMV); any
/// other value moves the threshold. The default is the crossover measured by
/// `gemm_vs_gemv_probe`.
pub fn gemm_min_rows() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var("WEAVER_GEMM_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(0) => usize::MAX,
            Some(n) => n.max(2),
            None => GEMM_MIN_DEFAULT,
        }
    })
}

/// Measured with `gemm_vs_gemv_probe` (2026-11-17, one session, noisy box): the
/// GEMM overtakes `n` GEMVs between n = 4 and n = 16 depending on shape — wide
/// rows win earliest (4864x896: 1.5x at n=4), a short tall weight latest (896x4864
/// bf16: 0.9x at n=8, 1.6x at n=16, because 14 row tiles leave SMs idle). At 16 it
/// wins on every shape measured, and by 5-8x from n = 64.
const GEMM_MIN_DEFAULT: usize = 16;

/// The device copy of `bias`, uploaded on first use: `Some(null)` for no bias,
/// `None` when the upload failed.
fn bias_dev(bias: Option<&[f32]>) -> Option<*const f32> {
    match bias {
        None => Some(std::ptr::null()),
        Some(b) => lookup_f32(b).or_else(|| if upload(b) { lookup_f32(b) } else { None }),
    }
}

fn gemm_ok(rows: usize, cols: usize, xs: &[f32], n: usize, out: &[f32]) -> bool {
    n >= gemm_min_rows()
        && rows > 0
        && cols > 0
        && cols % 32 == 0
        && n.checked_mul(cols).is_some_and(|v| v <= i32::MAX as usize && xs.len() >= v)
        && n.checked_mul(rows).is_some_and(|v| v <= i32::MAX as usize && out.len() >= v)
        && super::init()
}

/// `out[t*rows + r] = dequant(w)[r] . xs[t] (+ bias[r])` for `t < n`, with the
/// weight at 4 bits in VRAM (device addresses, the [`q4_gemv`] layout).
#[allow(clippy::too_many_arguments)]
pub fn q4_gemm(
    w: u64,
    scales: u64,
    rows: usize,
    cols: usize,
    group: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    q4_gemm_cat(PROF_Q4_DENSE, w, scales, rows, cols, group, xs, n, bias, out)
}

/// [`q4_gemm`], counted as an expert projection.
#[allow(clippy::too_many_arguments)]
pub fn q4_gemm_expert(
    w: u64,
    scales: u64,
    rows: usize,
    cols: usize,
    group: usize,
    xs: &[f32],
    n: usize,
    out: &mut [f32],
) -> bool {
    q4_gemm_cat(PROF_Q4_EXPERT, w, scales, rows, cols, group, xs, n, None, out)
}

#[allow(clippy::too_many_arguments)]
fn q4_gemm_cat(
    cat: usize,
    w: u64,
    scales: u64,
    rows: usize,
    cols: usize,
    group: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if w == 0 || scales == 0 || !group.is_power_of_two() || group % 32 != 0 {
        return false;
    }
    if !gemm_ok(rows, cols, xs, n, out) {
        return false;
    }
    let Some(bdev) = bias_dev(bias) else { return false };
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemm_q4(
            w as *const u8,
            scales as *const f32,
            rows as i32,
            cols as i32,
            group.trailing_zeros() as i32,
            xs.as_ptr(),
            n as i32,
            out.as_mut_ptr(),
            bdev,
        )
    };
    prof_add(cat, t0.elapsed().as_nanos() as u64, n * rows);
    rc == 0
}

fn bf16_gemm_dev(
    dev: *const u16,
    rows: usize,
    cols: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if !gemm_ok(rows, cols, xs, n, out) {
        return false;
    }
    let Some(bdev) = bias_dev(bias) else { return false };
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        wg_gemm_bf16(dev, rows as i32, cols as i32, xs.as_ptr(), n as i32, out.as_mut_ptr(), bdev)
    };
    prof_add(PROF_BF16, t0.elapsed().as_nanos() as u64, n * rows);
    rc == 0
}

pub(super) fn q4_dev_of(key: (usize, usize), rows: usize, cols: usize) -> Option<Q4Dev> {
    let m = q4_map().lock().expect("q4 lock");
    m.get(&key).copied().filter(|d| d.rows == rows && d.cols == cols)
}

/// The batched form of [`q4_matvec`] then [`gemv`]: the device copies a host
/// f32 weight can have, tried in the order the per-row dispatch tries them. A
/// weight mirrored at f32 (the `WEAVER_GPU_F32=1` parity mode) is not taken
/// here, so it stays on its exact per-row kernel.
pub fn matmul(
    w: &[f32],
    rows: usize,
    cols: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if bias.is_none() {
        if let Some(d) = q4_dev_of((w.as_ptr() as usize, w.len()), rows, cols) {
            return q4_gemm(d.q, d.s, rows, cols, d.group, xs, n, None, out);
        }
    }
    match lookup(w) {
        Some(dev) => bf16_gemm_dev(dev as *const u16, rows, cols, xs, n, bias, out),
        None => false,
    }
}

/// [`matmul`] for a host tensor held as bf16.
pub fn matmul_bf16(
    w: &[u16],
    rows: usize,
    cols: usize,
    xs: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    if bias.is_none() {
        if let Some(d) = q4_dev_of((w.as_ptr() as usize, w.len()), rows, cols) {
            return q4_gemm(d.q, d.s, rows, cols, d.group, xs, n, None, out);
        }
    }
    let dev = {
        let m = mirror_b().lock().expect("mirror lock");
        m.get(&(w.as_ptr() as usize, w.len())).copied()
    };
    match dev {
        Some(dev) => bf16_gemm_dev(dev as *const u16, rows, cols, xs, n, bias, out),
        None => false,
    }
}
