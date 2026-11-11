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
    wg_gemv, wg_gemv_bf16, wg_gemv_q4, wg_gemv_q4_batch, wg_gemv_q4_batch_x,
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
    mut row_of: impl FnMut(usize, &mut [f32]),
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
    let mut row = vec![0f32; cols];
    for r in 0..rows {
        row_of(r, &mut row);
        weaver_pager::q4::quantize_row(
            &row,
            group,
            &mut q[r * (cols / 2)..(r + 1) * (cols / 2)],
            &mut s[r * ng..(r + 1) * ng],
        );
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
    let (mut worst, mut scale) = (0.0f32, 0.0f32);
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

/// Release every 4-bit dense tensor the device holds.
pub(super) fn release_q4() {
    for (_, d) in q4_map().lock().expect("q4 lock").drain() {
        super::free_ptr(d.q);
        super::free_ptr(d.s);
    }
}
