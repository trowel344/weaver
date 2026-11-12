//! GPTQ: 4-bit quantization that minimizes a projection's *output* error.
//!
//! Round-to-nearest asks "which of the 16 levels is closest to this weight?".
//! GPTQ asks a different question: "which of the 16 levels makes this layer's
//! *output* wrong by as little as possible?", and the answer needs information
//! the weights do not carry — how the layer's input actually varies. So it is a
//! second-order (Hessian) method: the error of a projection is measured in the
//! metric of its own input,
//!
//! ```text
//!     E = (w - q)^T H (w - q),      H = 2 X X^T
//! ```
//!
//! where `X` holds calibration activations. `H` is estimated once per
//! projection, and the rounding is then chosen by a sequential solve: quantize
//! one column, push the error it made into the columns that are not quantized
//! yet, and carry on. That is the whole difference between round-to-nearest and
//! GPTQ, and it is worth several perplexity points (see `bench/QUALITY.md`).
//!
//! # What is implemented here
//!
//! * [`Hessian`] — `X X^T`, accumulated over calibration batches.
//! * [`Hessian::inverse_cholesky`] — the damped Cholesky factor and its
//!   inverse, which is the matrix the sequential solve needs.
//! * [`quantize`] — the sequential solve, per row, in the pager's `q4` layout.
//!
//! Two details are worth stating because they are what make the result
//! *transportable* rather than merely good:
//!
//! * The scale is GPTQ's: the group's absolute maximum over 7.5, with the
//!   sixteen levels `[-8, 7]`. The positive extreme is clipped by half a step,
//!   which is what the reference implementation does.
//! * The output is the pager's own `q4` payload — nibbles biased by eight, one
//!   f32 scale per group — so the same bytes can be handed to the device
//!   kernel, to the CPU path, or to a GPTQ checkpoint's reader without being
//!   touched again. Nothing downstream re-rounds a weight.
//!
//! The numerics are f64 where they decide the answer (the factorisation, the
//! inverse) and f32 where they only carry it (the accumulation, the sweep), the
//! same split the reference implementation uses.

use std::sync::Mutex;

/// GPTQ's symmetric scale divisor: the group's absolute maximum over 7.5, with
/// the levels `[-8, 7]`. Seven and a half, not seven: the sixteen levels are
/// centred on zero, so the scale that puts the largest magnitude on `+7` is
/// `absmax / 7.5` — and the largest positive weight lands on `+7.5`, which is
/// clipped to `+7`. That half-step clip is the reference behaviour, and the
/// weights it produces are the weights this engine has to reproduce.
pub const SYM_MAX: f32 = 7.5;

/// The damping GPTQ adds to the Hessian: a fraction of the mean diagonal.
///
/// Without it the factorisation fails outright whenever the calibration set is
/// smaller than the input dimension, or when two input columns are nearly
/// collinear — and a projection with a nearly singular Hessian is exactly the
/// one where the error compensation matters most.
pub const DAMP: f64 = 0.01;

/// The damping to use, overridable so the recipe can be swept against the
/// reference implementation's (`gptqmodel` uses 5%).
///
/// The value is a fraction of the mean diagonal, added to the Hessian before
/// the Cholesky. Too small and the factorisation is fragile on a
/// nearly-singular projection; too large and the error compensation is
/// solving for the wrong problem. The reference's 1% and 5% bracket the
/// useful range, so both are worth measuring rather than assuming.
pub fn damp() -> f64 {
    static DAMP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *DAMP.get_or_init(|| {
        std::env::var("WEAVER_DAMP")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| *v > 0.0)
            .unwrap_or(0.01)
    })
}

/// The second-order statistics of a projection's input: `H = X X^T`.
///
/// Stored as f32, because it is big: one 4864-wide projection is 94 MB, and a
/// 24-layer model needs one per projection per layer. The accumulation runs in
/// f32 as well, which is what the reference implementation does; the
/// factorisation that follows is done in f64.
pub struct Hessian {
    /// The input dimension.
    pub n: usize,
    /// `n * n`, row-major, upper triangle used.
    pub h: Vec<f32>,
    /// How many samples went into it.
    pub samples: usize,
}

impl Hessian {
    pub fn new(n: usize) -> Self {
        Hessian { n, h: vec![0.0f32; n * n], samples: 0 }
    }

    /// `H += X^T X` for a `[rows x n]` matrix of input samples.
    ///
    /// Each thread owns a band of rows of `H` and writes only into it, so no
    /// locking is needed and the accumulation is the same whatever the thread
    /// count.
    ///
    /// The samples are blocked: `H` is 94 MB for a 4864-wide projection, so
    /// accumulating one sample at a time would stream the whole matrix once
    /// per sample — 48 GB of traffic for a batch of 512. Blocking the samples
    /// streams it once per block instead, and the block of samples stays in
    /// cache while the matrix is updated.
    pub fn add_batch(&mut self, x: &[f32], rows: usize) {
        let n = self.n;
        assert_eq!(x.len(), rows * n, "hessian batch shape");
        if rows == 0 || n == 0 {
            return;
        }
        // The two block sizes matter for the same reason: the matrix is 94 MB
        // for a 4864-wide projection, so it cannot stay in cache. The samples
        // are blocked so that a band of the matrix is written once per block of
        // samples instead of once per sample (which is 48 GB of traffic for a
        // batch of 512), and the rows are blocked so that the band fits in the
        // cache while the samples stream past it.
        const SB: usize = 32;
        const IB: usize = 64;
        let threads = crate::par::threads().min(n);
        let band = n.div_ceil(threads);
        let h = &mut self.h;
        std::thread::scope(|s| {
            for (t, chunk) in h.chunks_mut(band * n).enumerate() {
                let i0 = t * band;
                let i1 = (i0 + band).min(n);
                if i0 >= i1 {
                    continue;
                }
                s.spawn(move || {
                    for r0 in (0..rows).step_by(SB) {
                        let r1 = (r0 + SB).min(rows);
                        let mut ib = i0;
                        while ib < i1 {
                            let ie = (ib + IB).min(i1);
                            let band_rows = &mut chunk[(ib - i0) * n..(ie - i0) * n];
                            for r in r0..r1 {
                                let xr = &x[r * n..(r + 1) * n];
                                for i in ib..ie {
                                    let xi = xr[i];
                                    let row = &mut band_rows[(i - ib) * n..(i - ib + 1) * n];
                                    for j in i..n {
                                        row[j] += xi * xr[j];
                                    }
                                }
                            }
                            ib = ie;
                        }
                    }
                });
            }
        });
        self.samples += rows;
    }

    /// The matrix the sequential solve runs on: the upper triangle of the
    /// inverse of the damped Hessian.
    ///
    /// This is the matrix the reference implementation uses: the damping is
    /// applied to `H`, `H` is factorized, and the *inverse* of the damped
    /// matrix is what the sweep's rows come from. Only the upper triangle is
    /// needed — the sweep reads a row to the right of the diagonal and never
    /// the other side.
    ///
    /// Returns `None` when the damped matrix is not positive definite, which
    /// means the calibration data says nothing about this projection.
    pub fn inverse_hessian(&self, damp: f64) -> Option<Vec<f32>> {
        let n = self.n;
        if n == 0 {
            return Some(Vec::new());
        }
        let mut a: Vec<f64> = self.h.iter().map(|&v| v as f64).collect();
        // The accumulator keeps the upper triangle; the factorisation wants a
        // full symmetric matrix, so the other half is mirrored in.
        for i in 0..n {
            for j in i + 1..n {
                a[j * n + i] = a[i * n + j];
            }
        }

        // Damp, and rescue the columns the calibration never exercised: a
        // column that never varied carries no information, and leaving its
        // diagonal at zero makes the factorisation impossible.
        let mut mean = 0.0f64;
        for i in 0..n {
            mean += a[i * n + i];
        }
        mean /= n as f64;
        let add = damp * mean;
        for i in 0..n {
            if a[i * n + i] <= 0.0 {
                a[i * n + i] = 1.0;
            }
            a[i * n + i] += add;
        }

        // Cholesky: `A = L L^T`, `L` lower triangular, left in the lower
        // triangle of `a`. Blocked, so the trailing update is a rank-`B`
        // update over the rows rather than a column at a time.
        const B: usize = 64;
        for jb in (0..n).step_by(B) {
            let je = (jb + B).min(n);
            // The diagonal block, factored on its own.
            for j in jb..je {
                for i in j..je {
                    let mut s = a[i * n + j];
                    for k in jb..j {
                        s -= a[i * n + k] * a[j * n + k];
                    }
                    if i == j {
                        if !(s > 0.0) {
                            return None;
                        }
                        a[j * n + j] = s.sqrt();
                    } else {
                        a[i * n + j] = s / a[j * n + j];
                    }
                }
            }
            if je >= n {
                break;
            }
            // The block is copied out so the parallel sections below can read
            // it while writing the rows they own.
            let mut blk = vec![0.0f64; (je - jb) * (je - jb)];
            for (jj, j) in (jb..je).enumerate() {
                for (kk, k) in (jb..je).enumerate() {
                    blk[jj * (je - jb) + kk] = a[j * n + k];
                }
            }
            let rows = n - je;
            let threads = crate::par::threads().min(rows);
            let band = rows.div_ceil(threads);
            // The panel: the columns of `L` below the block.
            let blk = &blk;
            std::thread::scope(|s| {
                for (t, chunk) in a[je * n..].chunks_mut(band * n).enumerate() {
                    let lo = t * band;
                    let hi = (lo + band).min(rows);
                    if lo >= hi {
                        continue;
                    }
                    s.spawn(move || {
                        for r in lo..hi {
                            let lr = r - lo;
                            for (bj, j) in (jb..je).enumerate() {
                                let mut acc = chunk[lr * n + j];
                                for bk in 0..bj {
                                    acc -= chunk[lr * n + jb + bk] * blk[bj * (je - jb) + bk];
                                }
                                chunk[lr * n + j] = acc / blk[bj * (je - jb) + bj];
                            }
                        }
                    });
                }
            });
            // The panel columns, copied out for the trailing update.
            let mut panel = vec![0.0f64; rows * (je - jb)];
            for r in 0..rows {
                for (bk, k) in (jb..je).enumerate() {
                    panel[r * (je - jb) + bk] = a[(je + r) * n + k];
                }
            }
            // The trailing block: `A -= L L^T` over the panel columns.
            let panel = &panel;
            std::thread::scope(|s| {
                for (t, chunk) in a[je * n..].chunks_mut(band * n).enumerate() {
                    let lo = t * band;
                    let hi = (lo + band).min(rows);
                    if lo >= hi {
                        continue;
                    }
                    s.spawn(move || {
                        for r in lo..hi {
                            let lr = r - lo;
                            let i = je + r;
                            for j in je..=i {
                                let mut acc = chunk[lr * n + j];
                                for bk in 0..(je - jb) {
                                    acc -= chunk[lr * n + jb + bk]
                                        * panel[(j - je) * (je - jb) + bk];
                                }
                                chunk[lr * n + j] = acc;
                            }
                        }
                    });
                }
            });
        }

        // `Z = L^{-1}`, stored transposed: `zt[j * n + i] == Z[i][j]`. Column
        // `j` of `Z` depends only on itself, so the columns are independent.
        let mut zt = vec![0.0f64; n * n];
        let threads = crate::par::threads().min(n);
        let band = n.div_ceil(threads);
        let a = &a;
        std::thread::scope(|s| {
            for (t, chunk) in zt.chunks_mut(band * n).enumerate() {
                let j0 = t * band;
                let j1 = (j0 + band).min(n);
                if j0 >= j1 {
                    continue;
                }
                s.spawn(move || {
                    for j in j0..j1 {
                        let zj = &mut chunk[(j - j0) * n..(j - j0 + 1) * n];
                        zj[j] = 1.0 / a[j * n + j];
                        // `L Z = I`, column by column: `Z[i][j]` needs the
                        // entries above it in the same column, so the rows go
                        // down. `Z` is lower triangular, so the entries above
                        // the diagonal stay zero and the sum starts there.
                        for i in j + 1..n {
                            let mut acc = 0.0f64;
                            for k in j..i {
                                acc += a[i * n + k] * zj[k];
                            }
                            zj[i] = -acc / a[i * n + i];
                        }
                    }
                });
            }
        });

        // `H^{-1} = Z^T Z`. The sweep reads a row of it at a time, so it is
        // stored row-major with only the upper triangle filled.
        //
        // The product is tiled: without the tiles every row of `Z` would be
        // re-read once per column of the result, which at 4864 columns is
        // 460 GB of traffic for a matrix that fits in 95 MB.
        let mut m = vec![0.0f32; n * n];
        const TILE: usize = 32;
        let blocks: Vec<(usize, usize)> = (0..n)
            .step_by(TILE)
            .map(|b| (b, (b + TILE).min(n)))
            .collect();
        let tiles: Vec<(usize, usize, usize, usize)> = blocks
            .iter()
            .flat_map(|(ib, ie)| {
                blocks
                    .iter()
                    .filter(|(jb, _)| jb >= ib)
                    .map(move |(jb, je)| (*ib, *ie, *jb, *je))
            })
            .collect();
        let zt32: Vec<f32> = zt.into_iter().map(|v| v as f32).collect();
        let zt = &zt32;
        // The address is carried as a `usize` so it can cross a thread
        // boundary; `m` is not reallocated while the scope runs.
        let mptr = m.as_mut_ptr() as usize;
        let threads = crate::par::threads().max(1);
        let band = tiles.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for chunk in tiles.chunks(band) {
                s.spawn(move || {
                    for &(ib, ie, jb, je) in chunk {
                        for i in ib..ie {
                            let zi = &zt[i * n..(i + 1) * n];
                            for j in jb..je {
                                if j < i {
                                    continue;
                                }
                                let zj = &zt[j * n..(j + 1) * n];
                                // Four accumulators, so the multiply-adds do
                                // not queue up on one dependency chain.
                                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                let mut k = 0;
                                while k + 4 <= n {
                                    a0 += zi[k] * zj[k];
                                    a1 += zi[k + 1] * zj[k + 1];
                                    a2 += zi[k + 2] * zj[k + 2];
                                    a3 += zi[k + 3] * zj[k + 3];
                                    k += 4;
                                }
                                while k < n {
                                    a0 += zi[k] * zj[k];
                                    k += 1;
                                }
                                let acc = (a0 + a1) + (a2 + a3);
                                // SAFETY: the tiles partition the upper
                                // triangle, so no two threads write the same
                                // element, and `m` is alive for the scope.
                                unsafe { *((mptr as *mut f32).add(i * n + j)) = acc; }
                            }
                        }
                    }
                });
            }
        });
        Some(m)
    }
}

/// The scale of one group of one row: the one that minimizes the group's
/// squared reconstruction error.
///
/// `base` is the absolute maximum over 7.5 — the scale that clips nothing but
/// the positive extreme. The candidates walk down from it, and the winner is
/// the one whose reconstruction error is smallest. A group whose largest
/// weight is an outlier wants a smaller scale (the outlier is clipped, and the
/// other 127 weights get a finer step); a group of ordinary weights wants the
/// base.
fn best_scale(row: &[f32], lo: usize, hi: usize, base: f32) -> f32 {
    if !search_scale() {
        return base;
    }
    let mut best = base;
    let mut best_err = f32::MAX;
    for c in 0..SCALE_CANDIDATES {
        let s = base * (1.0 - c as f32 * SCALE_STEP);
        let mut err = 0.0f32;
        for j in lo..hi {
            let l = (row[j] / s).round().clamp(-8.0, 7.0);
            let e = row[j] - l * s;
            err += e * e;
        }
        if err < best_err {
            best_err = err;
            best = s;
        }
    }
    best
}

/// How many candidate scales the search tries.
const SCALE_CANDIDATES: usize = 32;
/// How far down from the base scale the search walks, per candidate.
const SCALE_STEP: f32 = 0.02;
/// Whether the search runs at all.
fn search_scale() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WEAVER_SCALE_SEARCH").map(|v| v != "0").unwrap_or(true))
}

/// The 4-bit payload of one projection: the pager's `q4` layout.
///
/// `q` holds `rows * cols / 2` bytes (two nibbles per weight, low nibble
/// first) and `s` holds `rows * ceil(cols / group)` scales, row-major. The
/// value of a weight is `(nibble - 8) * scale`.
pub struct Payload {
    pub q: Vec<u8>,
    pub s: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    /// The order the columns are in.
    ///
    /// Empty is the natural order. Otherwise it is GPTQ's act-order: the
    /// columns are quantized in the order of how much the layer's output
    /// depends on them, so the important ones are quantized first and their
    /// errors are pushed into the unimportant ones. The groups are formed over
    /// that order too, which concentrates the outlier columns into one group
    /// instead of spreading them over all of them.
    ///
    /// The payload's columns are in this order, so whoever multiplies it has to
    /// put the input in the same order: the dot product is the same dot
    /// product, with the columns relabelled.
    pub perm: Vec<u16>,
}

impl Payload {
    /// Expand one row back to f32, in the natural column order.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let ng = self.cols.div_ceil(self.group);
        if self.perm.is_empty() {
            weaver_pager::q4::dequant_row(
                &self.q[r * self.cols / 2..(r + 1) * self.cols / 2],
                &self.s[r * ng..(r + 1) * ng],
                self.cols,
                self.group,
                out,
            );
            return;
        }
        let mut tmp = vec![0.0f32; self.cols];
        weaver_pager::q4::dequant_row(
            &self.q[r * self.cols / 2..(r + 1) * self.cols / 2],
            &self.s[r * ng..(r + 1) * ng],
            self.cols,
            self.group,
            &mut tmp,
        );
        for (k, &c) in self.perm.iter().enumerate() {
            out[c as usize] = tmp[k];
        }
    }
}

/// Quantize `w` (`rows x cols`) the way GPTQ does, given the inverse Cholesky
/// factor of the input's Hessian (see [`Hessian::inverse_cholesky`]).
///
/// The sweep is per row and sequential in the column: quantize one column,
/// then push the error that column made into every column that is not
/// quantized yet. Rows are independent, so they split over threads; within a
/// row, the columns stay in order because that is the whole algorithm.
///
/// The result is a payload that can be handed to the device kernel, the host
/// path, or a GPTQ reader unchanged: no weight is rounded twice.
pub fn quantize(
    w: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    m: &[f32],
    perm: &[u16],
) -> Payload {
    assert_eq!(w.len(), rows * cols, "gptq weight shape");
    assert_eq!(m.len(), cols * cols, "gptq hessian shape");
    assert!(group > 0 && group.is_power_of_two(), "gptq group must be a power of two");
    let ng = cols.div_ceil(group);
    let mut q = vec![0u8; rows * cols / 2];
    let mut s = vec![0.0f32; rows * ng];

    // Rows are swept in blocks: a block keeps its weights hot while the
    // Hessian row for the current column is read once for the whole block
    // instead of once per row.
    const BLOCK: usize = 64;
    let threads = crate::par::threads().max(1);
    let band = rows.div_ceil(threads).max(BLOCK);
    let qbands = q.chunks_mut(band * cols / 2);
    let sbands = s.chunks_mut(band * ng);
    std::thread::scope(|sc| {
        for (t, (chunk, schunk)) in qbands.zip(sbands).enumerate() {
            let r0 = t * band;
            let r1 = (r0 + band).min(rows);
            if r0 >= r1 {
                continue;
            }
            sc.spawn(move || {
                let nrows = r1 - r0;
                let mut qb = vec![0u8; nrows * cols / 2];
                let mut sb = vec![0.0f32; nrows * ng];
                let mut wr = vec![0.0f32; nrows * cols];
                for r in 0..nrows {
                    let src = &w[(r0 + r) * cols..(r0 + r + 1) * cols];
                    if perm.is_empty() {
                        wr[r * cols..(r + 1) * cols].copy_from_slice(src);
                    } else {
                        for (k, &c) in perm.iter().enumerate() {
                            wr[r * cols + k] = src[c as usize];
                        }
                    }
                }
                for g in 0..ng {
                    let lo = g * group;
                    let hi = (lo + group).min(cols);
                    // The group's scale, per row, from the weights as they stand
                    // now: the previous groups' error has already been folded in.
                    //
                    // The scale is not simply the group's absolute maximum over
                    // 7.5. That choice clips the largest weight of the group by
                    // half a step, and for a group with one outlier the clip is
                    // paid by all 128 weights, because the whole group then
                    // gets the outlier's step. Searching the scale for the
                    // group's own squared error trades the outlier's clip for
                    // everybody else's resolution, which is worth real
                    // perplexity (see `bench/mse_scale_ppl.py`).
                    for r in 0..nrows {
                        let mut max = 0.0f32;
                        for j in lo..hi {
                            let a = wr[r * cols + j].abs();
                            if a > max {
                                max = a;
                            }
                        }
                        let base = if max > 0.0 { max / SYM_MAX } else { 0.0 };
                        sb[r * ng + g] = if base > 0.0 { best_scale(&wr[r * cols..(r + 1) * cols], lo, hi, base) } else { 0.0 };
                    }
                    for i in lo..hi {
                        let d = m[i * cols + i];
                        let hrow = &m[i * cols..(i + 1) * cols];
                        for r in 0..nrows {
                            let scale = sb[r * ng + g];
                            let v = wr[r * cols + i];
                            let level = if scale > 0.0 {
                                (v / scale).round().clamp(-8.0, 7.0)
                            } else {
                                0.0
                            };
                            let qv = level * scale;
                            let nib = (level as i32 + 8) as u8;
                            let slot = r * cols / 2 + i / 2;
                            if i % 2 == 0 {
                                qb[slot] = (qb[slot] & 0xF0) | nib;
                            } else {
                                qb[slot] = (qb[slot] & 0x0F) | (nib << 4);
                            }
                            if d > 0.0 {
                                let err = ((v - qv) as f64 / d as f64) as f32;
                                let row = &mut wr[r * cols..(r + 1) * cols];
                                for j in i + 1..cols {
                                    row[j] -= err * hrow[j];
                                }
                            }
                        }
                    }
                }
                chunk[..nrows * cols / 2].copy_from_slice(&qb);
                schunk[..nrows * ng].copy_from_slice(&sb);
            });
        }
    });
    Payload { q, s, rows, cols, group, perm: perm.to_vec() }
}

/// The column order GPTQ's act-order uses.
///
/// The columns are sorted by how much the layer's output depends on them (the
/// Hessian's diagonal), most important first. The solve then quantizes them in
/// that order, so the errors of the important columns are pushed into the
/// unimportant ones — and the groups, which are formed over the same order,
/// collect the outlier columns together instead of spreading one outlier over
/// every group of the tensor.
pub fn act_order(h: &Hessian) -> Vec<u16> {
    let n = h.n;
    let mut idx: Vec<u16> = (0..n as u16).collect();
    idx.sort_by(|&a, &b| {
        let da = h.h[a as usize * n + a as usize];
        let db = h.h[b as usize * n + b as usize];
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });
    idx
}

/// The Hessian with its columns and rows permuted.
///
/// The solve runs in the permuted basis, so this is the matrix it factorizes.
pub fn permute_hessian(h: &Hessian, perm: &[u16]) -> Hessian {
    let n = h.n;
    let mut out = Hessian::new(n);
    for i in 0..n {
        let pi = perm[i] as usize;
        for j in i..n {
            let pj = perm[j] as usize;
            // The accumulator keeps the upper triangle, so the pair is sorted
            // before it is read.
            let (lo, hi) = if pi <= pj { (pi, pj) } else { (pj, pi) };
            out.h[i * n + j] = h.h[lo * n + hi];
        }
    }
    out.samples = h.samples;
    out
}

/// Round-to-nearest, in the pager's own format.
///
/// The reference the solver is measured against: same groups, same scales, but
/// every weight rounded to the level closest to it.
pub fn rtn_payload(w: &[f32], rows: usize, cols: usize, group: usize, perm: &[u16]) -> Payload {
    let ng = cols.div_ceil(group);
    let mut q = vec![0u8; rows * cols / 2];
    let mut s = vec![0.0f32; rows * ng];
    let mut row = vec![0.0f32; cols];
    for r in 0..rows {
        let src = &w[r * cols..(r + 1) * cols];
        if perm.is_empty() {
            weaver_pager::q4::quantize_row(
                src,
                group,
                &mut q[r * cols / 2..(r + 1) * cols / 2],
                &mut s[r * ng..(r + 1) * ng],
            );
        } else {
            // The same groups as the solve, so the comparison measures the
            // compensation and not the grouping.
            for (k, &c) in perm.iter().enumerate() {
                row[k] = src[c as usize];
            }
            weaver_pager::q4::quantize_row(
                &row,
                group,
                &mut q[r * cols / 2..(r + 1) * cols / 2],
                &mut s[r * ng..(r + 1) * ng],
            );
        }
    }
    Payload { q, s, rows, cols, group, perm: perm.to_vec() }
}

/// The relative *output* error of a payload, estimated on the Hessian.
///
/// This is the metric that matters: `e^T H e / n` is the mean squared error
/// of the layer's output over the calibration set, so it is what a perplexity
/// eventually sees. The weight-space error is a different thing, and GPTQ
/// deliberately makes it worse.
///
/// A subset of the rows is enough to estimate it, and the estimate is what
/// the solver is compared on.
pub fn output_error(w: &[f32], p: &Payload, h: &Hessian, sample_rows: usize) -> f64 {
    let n = h.n;
    let step = (p.rows / sample_rows.max(1)).max(1);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut row = vec![0.0f32; p.cols];
    let mut e = vec![0.0f64; n];
    let mut he = vec![0.0f64; n];
    for r in (0..p.rows).step_by(step) {
        p.dequant_row(r, &mut row);
        for j in 0..p.cols {
            e[j] = (w[r * p.cols + j] - row[j]) as f64;
        }
        // `H e`, using the upper triangle the accumulator keeps.
        for i in 0..n {
            let mut acc = 0.0f64;
            for j in i..n {
                acc += h.h[i * n + j] as f64 * e[j];
            }
            for j in 0..i {
                acc += h.h[j * n + i] as f64 * e[j];
            }
            he[i] = acc;
        }
        let mut dot = 0.0f64;
        for j in 0..n {
            dot += e[j] * he[j];
        }
        num += dot;
        // The energy of the original weights, for the same metric.
        for j in 0..p.cols {
            e[j] = w[r * p.cols + j] as f64;
        }
        for i in 0..n {
            let mut acc = 0.0f64;
            for j in i..n {
                acc += h.h[i * n + j] as f64 * e[j];
            }
            for j in 0..i {
                acc += h.h[j * n + i] as f64 * e[j];
            }
            he[i] = acc;
        }
        let mut dot = 0.0f64;
        for j in 0..n {
            dot += e[j] * he[j];
        }
        den += dot;
    }
    (num / den.max(1e-30)).sqrt()
}

/// The relative weight-space error a payload carries, against the weights it
/// replaced.
pub fn reconstruction_error(w: &[f32], p: &Payload) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut row = vec![0.0f32; p.cols];
    for r in 0..p.rows {
        p.dequant_row(r, &mut row);
        for j in 0..p.cols {
            let d = (row[j] - w[r * p.cols + j]) as f64;
            num += d * d;
            den += (w[r * p.cols + j] as f64) * (w[r * p.cols + j] as f64);
        }
    }
    (num / den.max(1e-30)).sqrt() as f32
}

/// The measured output-error ratios: GPTQ against round-to-nearest, one per
/// projection. The geometric mean is the number that says whether the solver
/// is doing its job.
static RATIOS: Mutex<Vec<f64>> = Mutex::new(Vec::new());

/// Record one projection's ratio.
pub fn record_ratio(r: f64) {
    if let Ok(mut g) = RATIOS.lock() {
        g.push(r);
    }
}

/// The geometric mean of the recorded ratios.
pub fn ratio_report() -> Option<f64> {
    let g = RATIOS.lock().ok()?;
    if g.is_empty() {
        return None;
    }
    let mut sum = 0.0f64;
    for r in g.iter() {
        sum += r.ln();
    }
    Some((sum / g.len() as f64).exp())
}

/// How many projections have been solved in this process.
static SOLVED: Mutex<usize> = Mutex::new(0);

/// Count a solved projection.
pub fn count_solved() {
    if let Ok(mut g) = SOLVED.lock() {
        *g += 1;
    }
}

/// The number of projections solved in this process.
pub fn solved() -> usize {
    SOLVED.lock().map(|g| *g).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let t = i as f32;
                (t * 0.37 + seed).sin() * (1.0 + (i % 13) as f32 * 0.25)
            })
            .collect()
    }

    /// A deterministic pseudo-random matrix.
    ///
    /// The calibration data has to be *uncorrelated* with the weights: a corpus
    /// of samples that are all the same shape makes the Hessian rank-deficient,
    /// and then the test measures the damping rather than the solver.
    fn noise(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..rows * cols)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / 8.0e6) - 1.0
            })
            .collect()
    }

    /// The Hessian of a set of samples, computed the slow way, so the fast
    /// accumulator has something to be checked against.
    fn dense_hessian(x: &[f32], rows: usize, n: usize) -> Vec<f64> {
        let mut h = vec![0.0f64; n * n];
        for r in 0..rows {
            let xr = &x[r * n..(r + 1) * n];
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += xr[i] as f64 * xr[j] as f64;
                }
            }
        }
        h
    }

    #[test]
    fn hessian_matches_the_textbook_product() {
        let (rows, n) = (37usize, 12usize);
        let x = sample(rows * n, 1, 0.7);
        let mut h = Hessian::new(n);
        h.add_batch(&x, rows);
        let want = dense_hessian(&x, rows, n);
        for i in 0..n {
            for j in i..n {
                assert!(
                    (h.h[i * n + j] as f64 - want[i * n + j]).abs()
                        <= 1e-3 * want[i * n + j].abs().max(1e-6),
                    "h[{i}][{j}]: {} vs {}",
                    h.h[i * n + j],
                    want[i * n + j]
                );
            }
        }
        assert_eq!(h.samples, rows);
    }

    #[test]
    fn inverse_hessian_reproduces_the_inverse() {
        // A well-conditioned Hessian: `H = A^T A` for a random `A`.
        let (rows, n) = (400usize, 10usize);
        let x = noise(rows * n, 1, 0xfeed_face);
        let mut h = Hessian::new(n);
        h.add_batch(&x, rows);
        let m = h.inverse_hessian(0.0).expect("factorisation");
        // The accumulator keeps the upper triangle; the matrix is symmetric.
        let mut hs = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                hs[i * n + j] = h.h[i * n + j] as f64;
            }
        }
        for i in 0..n {
            for j in i + 1..n {
                hs[j * n + i] = hs[i * n + j];
            }
        }
        // `M * H` must be the identity, where `M` is the inverse. The sweep
        // reads the upper triangle, which is what is computed; the inverse is
        // symmetric, so the lower half is the same numbers.
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0f64;
                for k in 0..n {
                    let mik = if k >= i {
                        m[i * n + k] as f64
                    } else {
                        m[k * n + i] as f64
                    };
                    acc += mik * hs[k * n + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((acc - want).abs() < 1e-3, "M*H[{i}][{j}] = {acc}, want {want}");
            }
        }
        // The damped factorisation has to work on the same matrix.
        assert!(h.inverse_hessian(DAMP).is_some(), "damped factorisation failed");
    }

    #[test]
    fn quantization_beats_round_to_nearest_in_the_output_metric() {
        // The claim the whole module exists for: on the *output* error, GPTQ's
        // rounding beats round-to-nearest, on the same weights and the same
        // calibration data. Measured as `|| (W - Q) X ||`, which is what a
        // layer's output actually sees.
        let (rows, cols) = (32usize, 128usize);
        let w = noise(rows * cols, 1, 0x1234_5678);
        let (ns, n) = (512usize, cols);
        let x = noise(ns * n, 1, 0x9abc_def0);

        let mut h = Hessian::new(n);
        h.add_batch(&x, ns);
        let m = h.inverse_hessian(DAMP).expect("factorisation");
        let p = quantize(&w, rows, cols, 128, &m, &[]);

        // Round-to-nearest, in the pager's own format.
        let mut rq = vec![0u8; rows * cols / 2];
        let mut rs = vec![0.0f32; rows];
        for r in 0..rows {
            weaver_pager::q4::quantize_row(
                &w[r * cols..(r + 1) * cols],
                128,
                &mut rq[r * cols / 2..(r + 1) * cols / 2],
                &mut rs[r..r + 1],
            );
        }

        let out_err = |q: &[u8], s: &[f32]| -> f64 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut row = vec![0.0f32; cols];
            for r in 0..rows {
                weaver_pager::q4::dequant_row(
                    &q[r * cols / 2..(r + 1) * cols / 2],
                    &s[r..r + 1],
                    cols,
                    128,
                    &mut row,
                );
                for t in 0..ns {
                    let want = math_dot(&w[r * cols..(r + 1) * cols], &x[t * n..(t + 1) * n]);
                    let got = math_dot(&row, &x[t * n..(t + 1) * n]);
                    num += (want - got) * (want - got);
                    den += want * want;
                }
            }
            (num / den).sqrt()
        };

        let e_rtn = out_err(&rq, &rs);
        let e_gptq = out_err(&p.q, &p.s);
        assert!(
            e_gptq < e_rtn,
            "GPTQ's output error {e_gptq:.6} is not below round-to-nearest's {e_rtn:.6}"
        );
    }

    fn math_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    #[test]
    fn payload_is_the_pager_layout() {
        let (rows, cols, group) = (5usize, 64usize, 16usize);
        let w = sample(rows * cols, 1, 5.5);
        let x = sample(256 * cols, 1, 9.0);
        let mut h = Hessian::new(cols);
        h.add_batch(&x, 256);
        let m = h.inverse_hessian(DAMP).expect("factorisation");
        let p = quantize(&w, rows, cols, group, &m, &[]);
        assert_eq!(p.q.len(), rows * cols / 2);
        assert_eq!(p.s.len(), rows * cols / group);
        // Every value is an exact multiple of its group's scale: that is the
        // layout the device kernel and the host path both read.
        //
        // The *distance* to the original weight is deliberately not asserted:
        // GPTQ's rounding is chosen to make the layer's output right, not the
        // weight, so a weight can sit further than half a step from the one it
        // replaced. (The output-error test above is the one that matters.)
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            p.dequant_row(r, &mut row);
            for j in 0..cols {
                let step = p.s[r * (cols / group) + j / group];
                if step <= 0.0 {
                    assert_eq!(row[j], 0.0, "row {r} col {j}: a zero group must be zero");
                    continue;
                }
                let steps = row[j] / step;
                assert!(
                    (steps - steps.round()).abs() < 1e-4,
                    "row {r} col {j}: {steps} is not a whole number of steps"
                );
                assert!(
                    steps >= -8.001 && steps <= 7.001,
                    "row {r} col {j}: level {steps} is outside the sixteen levels"
                );
            }
        }
    }
}
