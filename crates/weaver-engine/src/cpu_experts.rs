//! Experts computed on the CPU, from 4-bit blobs held in host RAM.
//!
//! The KTransformers / Fiddler idea: an expert whose blob is in the host-RAM tier
//! does not have to be copied to the card to be used. Its MLP for one decode row
//! is ~3.1M multiply-adds over 1.6 MB of nibbles, which a handful of AVX2 cores
//! finish in a few tens of microseconds — less than the PCIe promote it replaces,
//! and it costs no VRAM slot (so the slot cache keeps its hot set).
//!
//! # Exactness and order
//!
//! Every output element is produced by exactly one task, and each task sums in a
//! fixed order (groups in order, then experts in the order given), so the result
//! is the same bits at any thread count and on every run. The arithmetic is f32
//! from the same 4-bit weights as the card's kernel; only summation order differs.
//!
//! # The pool
//!
//! `std::thread::scope` costs ~20 us per spawn, which is the whole budget of one
//! expert here, so the workers are persistent: they spin briefly on a generation
//! counter and park when idle. The calling thread works too.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use weaver_pager::q4::{self, Layout};

/// Experts resident in the host-RAM tier are computed on the CPU instead of
/// being promoted to the card. On by default where the CPU has AVX2+FMA (the
/// scalar fallback is too slow to beat a copy); `WEAVER_CPU_EXPERTS=0` turns it
/// off, `=1` forces it on. Without a RAM tier there is nothing for it to do.
///
/// Measured on the 35B through `weaver serve`, an agent-shaped session to 60k
/// tokens: 13.6 -> 16.8 tok/s mean decode, every request answered.
pub fn enabled() -> bool {
    match FORCE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| match std::env::var("WEAVER_CPU_EXPERTS") {
                Ok(v) if !v.is_empty() => v != "0",
                _ => avx2(),
            })
        }
    }
}

/// 0: follow `WEAVER_CPU_EXPERTS`; 1: off; 2: on.
static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Override `WEAVER_CPU_EXPERTS` for this process (tests compare both paths in
/// one run); `None` returns to the environment's setting.
pub fn set_enabled(on: Option<bool>) {
    FORCE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

static N_EXPERTS: AtomicUsize = AtomicUsize::new(0);
static N_CALLS: AtomicUsize = AtomicUsize::new(0);
static NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record one layer's CPU experts: how many, and the wall time they took.
pub fn note(n: usize, ns: u64) {
    N_EXPERTS.fetch_add(n, Ordering::Relaxed);
    N_CALLS.fetch_add(1, Ordering::Relaxed);
    NS.fetch_add(ns, Ordering::Relaxed);
}

/// `(experts computed, layer calls, ns)` since the process started.
pub fn counts() -> (usize, usize, u64) {
    (N_EXPERTS.load(Ordering::Relaxed), N_CALLS.load(Ordering::Relaxed), NS.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

/// The input row rearranged for the kernel: per 16 columns, the 8 even ones then
/// the 8 odd ones (a byte's low nibble is the even column, its high nibble the
/// odd one), plus the per-group sum of the inputs (the nibble bias of 8 is
/// subtracted once per group instead of once per weight).
pub struct Prepared {
    xd: Vec<f32>,
    gsum: Vec<f32>,
}

impl Prepared {
    pub fn new(x: &[f32], group: usize) -> Self {
        let mut p = Prepared { xd: Vec::new(), gsum: Vec::new() };
        p.set(x, group);
        p
    }

    pub fn set(&mut self, x: &[f32], group: usize) {
        let cols = x.len();
        self.xd.resize(cols, 0.0);
        if cols % 16 == 0 {
            for c in 0..cols / 16 {
                for k in 0..8 {
                    self.xd[c * 16 + k] = x[c * 16 + 2 * k];
                    self.xd[c * 16 + 8 + k] = x[c * 16 + 2 * k + 1];
                }
            }
        } else {
            self.xd.copy_from_slice(x);
        }
        let ng = cols.div_ceil(group);
        self.gsum.clear();
        for g in 0..ng {
            let lo = g * group;
            let hi = (lo + group).min(cols);
            self.gsum.push(x[lo..hi].iter().sum());
        }
    }
}

fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `row . x` for one 4-bit row of `cols` columns. `x` is the original row (used
/// only on the scalar path), `p` its prepared form.
#[inline]
fn row_dot(q: &[u8], s: &[f32], cols: usize, group: usize, x: &[f32], p: &Prepared) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if cols % 16 == 0 && group % 32 == 0 && avx2() {
            // SAFETY: AVX2 and FMA were detected; the slices are bounds-checked
            // by the asserts in the callers (q holds cols/2 bytes, s ceil(cols/group)).
            return unsafe { row_dot_avx2(q, s, cols, group, p) };
        }
    }
    let _ = p;
    q4::row_dot(q, s, cols, group, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_dot_avx2(q: &[u8], s: &[f32], cols: usize, group: usize, p: &Prepared) -> f32 {
    use std::arch::x86_64::*;
    debug_assert!(q.len() >= cols / 2 && p.xd.len() >= cols);
    let ng = cols / group;
    let m15 = _mm256_set1_epi32(15);
    let mut tot = _mm256_setzero_ps();
    let mut corr = 0.0f32;
    let qp = q.as_ptr();
    let xp = p.xd.as_ptr();
    for g in 0..ng {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let base = g * group;
        let mut c = 0;
        while c < group {
            // 32 columns: two 8-byte loads, each 8 low + 8 high nibbles.
            let b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qp.add((base + c) / 2) as *const __m128i));
            let b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qp.add((base + c) / 2 + 8) as *const __m128i));
            let l0 = _mm256_cvtepi32_ps(_mm256_and_si256(b0, m15));
            let h0 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b0, 4));
            let l1 = _mm256_cvtepi32_ps(_mm256_and_si256(b1, m15));
            let h1 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b1, 4));
            let x = xp.add(base + c);
            a0 = _mm256_fmadd_ps(l0, _mm256_loadu_ps(x), a0);
            a1 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(x.add(8)), a1);
            a2 = _mm256_fmadd_ps(l1, _mm256_loadu_ps(x.add(16)), a2);
            a3 = _mm256_fmadd_ps(h1, _mm256_loadu_ps(x.add(24)), a3);
            c += 32;
        }
        let a = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        let sc = *s.get_unchecked(g);
        tot = _mm256_fmadd_ps(a, _mm256_set1_ps(sc), tot);
        corr += sc * *p.gsum.get_unchecked(g);
    }
    let hi = _mm256_extractf128_ps(tot, 1);
    let lo = _mm256_castps256_ps128(tot);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) - 8.0 * corr
}

// ---------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------

type Task<'a> = dyn Fn(usize) + Sync + 'a;

struct Shared {
    /// Bumped once per job; workers compare against the last one they ran.
    gen: AtomicUsize,
    /// The current job, lifetime-erased; valid while `gen` is the job's and
    /// `left > 0` (the submitter waits for `left == 0` before returning).
    job: Mutex<Option<(usize, usize)>>, // (fat pointer parts as usize pair)
    next: AtomicUsize,
    n_tasks: AtomicUsize,
    left: AtomicUsize,
    /// Workers holding the current job's closure; `run` waits for 0 before
    /// returning, so no worker can call a closure that has gone away.
    active: AtomicUsize,
    stop: AtomicBool,
    sleepers: Mutex<Vec<std::thread::Thread>>,
}

/// A fixed set of worker threads that run `n` indexed tasks of one closure.
pub struct Pool {
    sh: Arc<Shared>,
    /// One job at a time: the job slot and its counters are shared, so a
    /// second submitter mid-job would overwrite them. Held for a whole `run`.
    turn: Mutex<()>,
    workers: usize,
    joins: Vec<std::thread::JoinHandle<()>>,
}

fn erase(f: &Task<'_>) -> (usize, usize) {
    // SAFETY: a `&dyn Fn` is two words; it is rebuilt with `unerase` only while
    // the submitter is blocked in `run` (so the closure is alive).
    unsafe { std::mem::transmute::<&Task<'_>, (usize, usize)>(f) }
}

unsafe fn unerase<'a>(p: (usize, usize)) -> &'a Task<'a> {
    std::mem::transmute::<(usize, usize), &Task<'a>>(p)
}

fn drain(sh: &Shared, f: &Task<'_>) {
    loop {
        let i = sh.next.fetch_add(1, Ordering::AcqRel);
        if i >= sh.n_tasks.load(Ordering::Acquire) {
            return;
        }
        f(i);
        sh.left.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Pool {
    pub fn new(workers: usize) -> Self {
        let sh = Arc::new(Shared {
            gen: AtomicUsize::new(0),
            job: Mutex::new(None),
            next: AtomicUsize::new(0),
            n_tasks: AtomicUsize::new(0),
            left: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            sleepers: Mutex::new(Vec::new()),
        });
        let mut joins = Vec::new();
        for _ in 0..workers {
            let sh = Arc::clone(&sh);
            joins.push(std::thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    // Spin a little (a decode layer submits every ~1-2 ms), then park.
                    let mut spins = 0u32;
                    loop {
                        if sh.stop.load(Ordering::Acquire) {
                            return;
                        }
                        let g = sh.gen.load(Ordering::Acquire);
                        if g != seen {
                            seen = g;
                            break;
                        }
                        spins += 1;
                        if spins < 20_000 {
                            std::hint::spin_loop();
                        } else {
                            sh.sleepers.lock().unwrap().push(std::thread::current());
                            if sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
                                std::thread::park_timeout(std::time::Duration::from_millis(50));
                            }
                            spins = 0;
                        }
                    }
                    let job = {
                        let j = sh.job.lock().unwrap();
                        if j.is_some() {
                            sh.active.fetch_add(1, Ordering::AcqRel);
                        }
                        *j
                    };
                    if let Some(p) = job {
                        // SAFETY: see `erase`; `active` keeps `run` from returning.
                        let f = unsafe { unerase(p) };
                        drain(&sh, f);
                        sh.active.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            }));
        }
        Pool { sh, turn: Mutex::new(()), workers, joins }
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Run `f(0..n)` across the workers and this thread; returns when all are done.
    /// Waits its turn if another thread is running a job.
    pub fn run(&self, n: usize, f: &Task<'_>) {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.run_now(n, f);
    }

    /// [`Self::run`] unless another thread's job is running, in which case
    /// nothing runs and this returns false (the caller has its own path).
    pub fn try_run(&self, n: usize, f: &Task<'_>) -> bool {
        let Ok(_turn) = self.turn.try_lock() else { return false };
        self.run_now(n, f);
        true
    }

    fn run_now(&self, n: usize, f: &Task<'_>) {
        if n == 0 {
            return;
        }
        if self.workers == 0 || n == 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let sh = &*self.sh;
        // Counters first, job second: a worker that noticed the previous
        // generation late can take the job the moment it is published, and it
        // must not find the last run's `next` against this run's `n_tasks` (it
        // would run tasks twice and wrap `left`). No worker drains while the job
        // is `None`, which it is between runs.
        sh.n_tasks.store(n, Ordering::Release);
        sh.left.store(n, Ordering::Release);
        sh.next.store(0, Ordering::Release);
        *sh.job.lock().unwrap() = Some(erase(f));
        sh.gen.fetch_add(1, Ordering::AcqRel);
        for t in sh.sleepers.lock().unwrap().drain(..) {
            t.unpark();
        }
        drain(sh, f);
        while sh.left.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        // Clear the job, then wait out any worker that took it before the clear
        // (its drain finds no task left and returns without calling `f`).
        *sh.job.lock().unwrap() = None;
        while sh.active.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Release);
        for t in self.sh.sleepers.lock().unwrap().drain(..) {
            t.unpark();
        }
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
    }
}

/// The process's pool: `WEAVER_CPU_EXPERT_THREADS` workers (default 6) plus the
/// caller.
pub fn pool() -> &'static Pool {
    static P: OnceLock<Pool> = OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("WEAVER_CPU_EXPERT_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        Pool::new(n)
    })
}

// ---------------------------------------------------------------------------
// The MLP
// ---------------------------------------------------------------------------

/// Rows of the up/gate phase per task, and of the down phase.
const GU_ROWS: usize = 64;
const DN_ROWS: usize = 128;

/// `y = sum_e w_e * mlp_e(x)` for one input row, each expert's blob a 4-bit
/// container blob in host memory. Experts are summed in the order given.
pub fn mlp_sum(pool: &Pool, blobs: &[(&[u8], f32)], l: &Layout, x: &[f32], y: &mut [f32]) {
    let (hidden, inter, group) = (l.hidden, l.inter, l.group);
    assert!(x.len() >= hidden && y.len() >= hidden);
    let ne = blobs.len();
    if ne == 0 {
        y[..hidden].fill(0.0);
        return;
    }
    let px = Prepared::new(&x[..hidden], group);
    let views: Vec<_> = blobs.iter().map(|(b, _)| q4::view(b, l)).collect();
    let ngh = l.n_groups(hidden);
    let ngi = l.n_groups(inter);
    // Phase 1: h_e = silu(gate_e x) * (up_e x).
    let mut h = vec![0.0f32; ne * inter];
    {
        let per_e = inter.div_ceil(GU_ROWS);
        let hp = h.as_mut_ptr() as usize;
        let views = &views;
        let px = &px;
        pool.run(ne * per_e, &move |t| {
            let (e, c) = (t / per_e, t % per_e);
            let v = &views[e];
            let (r0, r1) = (c * GU_ROWS, ((c + 1) * GU_ROWS).min(inter));
            let rb = hidden / 2;
            for r in r0..r1 {
                let g = row_dot(&v.gate_q[r * rb..(r + 1) * rb], &v.gate_s[r * ngh..(r + 1) * ngh], hidden, group, x, px);
                let u = row_dot(&v.up_q[r * rb..(r + 1) * rb], &v.up_s[r * ngh..(r + 1) * ngh], hidden, group, x, px);
                // SAFETY: each (e, r) is written by exactly one task.
                unsafe { *(hp as *mut f32).add(e * inter + r) = crate::math::silu(g) * u };
            }
        });
    }
    // Phase 2: y[r] = sum_e w_e * (down_e h_e)[r], experts in order.
    let ph: Vec<Prepared> = (0..ne).map(|e| Prepared::new(&h[e * inter..(e + 1) * inter], group)).collect();
    {
        let n = hidden.div_ceil(DN_ROWS);
        let yp = y.as_mut_ptr() as usize;
        let (views, ph, h) = (&views, &ph, &h);
        pool.run(n, &move |c| {
            let (r0, r1) = (c * DN_ROWS, ((c + 1) * DN_ROWS).min(hidden));
            let rb = inter / 2;
            for r in r0..r1 {
                let mut acc = 0.0f32;
                for e in 0..ne {
                    let v = &views[e];
                    let d = row_dot(
                        &v.down_q[r * rb..(r + 1) * rb],
                        &v.down_s[r * ngi..(r + 1) * ngi],
                        inter,
                        group,
                        &h[e * inter..(e + 1) * inter],
                        &ph[e],
                    );
                    acc += blobs[e].1 * d;
                }
                // SAFETY: each r is written by exactly one task.
                unsafe { *(yp as *mut f32).add(r) = acc };
            }
        });
    }
}

/// Rows of a dense 4-bit projection per pool task.
const GEMV_ROWS: usize = 64;

/// `out = W x` for a dense 4-bit projection (`q`: `rows * cols / 2` nibbles,
/// `s`: `ceil(cols / group)` scales per row), on the CPU through the AVX2 row
/// kernel and the persistent pool. The CPU build's dense half went through a
/// scalar table-lookup kernel that spawned fresh threads for every call (the
/// 35B's ~250 projections a token): the main share of its decode time.
/// False, with `out` untouched, when this CPU or the shape is not one the
/// kernel takes, or another thread has the pool; the caller then uses the
/// scalar path.
pub fn gemv(q: &[u8], s: &[f32], rows: usize, cols: usize, group: usize, x: &[f32], out: &mut [f32]) -> bool {
    let ng = cols.div_ceil(group);
    if !avx2()
        || cols % 16 != 0
        || group % 32 != 0
        || q.len() < rows * cols / 2
        || s.len() < rows * ng
        || x.len() < cols
        || out.len() < rows
    {
        return false;
    }
    let px = Prepared::new(&x[..cols], group);
    let rb = cols / 2;
    let op = out.as_mut_ptr() as usize;
    let px = &px;
    pool().try_run(rows.div_ceil(GEMV_ROWS), &move |c| {
        let (r0, r1) = (c * GEMV_ROWS, ((c + 1) * GEMV_ROWS).min(rows));
        for r in r0..r1 {
            let d = row_dot(&q[r * rb..(r + 1) * rb], &s[r * ng..(r + 1) * ng], cols, group, x, px);
            // SAFETY: each r is written by exactly one task.
            unsafe { *(op as *mut f32).add(r) = d };
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_gemv_matches_the_scalar_kernel() {
        let (rows, cols, group) = (300usize, 256usize, 32usize);
        let mut st = 7u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let ng = cols / group;
        let mut q = vec![0u8; rows * cols / 2];
        let mut sc = vec![0f32; rows * ng];
        for r in 0..rows {
            let row: Vec<f32> = (0..cols).map(|_| rnd()).collect();
            q4::quantize_row(&row, group, &mut q[r * cols / 2..(r + 1) * cols / 2], &mut sc[r * ng..(r + 1) * ng]);
        }
        let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        let mut want = vec![0f32; rows];
        q4::gemv(&q, &sc, rows, cols, group, &x, &mut want, 1);
        let mut got = vec![0f32; rows];
        if !gemv(&q, &sc, rows, cols, group, &x, &mut got) {
            return; // no AVX2 here
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{a} vs {b}");
        }
    }

    fn blob(l: &Layout, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let mut b = vec![0u8; l.blob_bytes()];
        l.write_header(&mut b);
        let (h, i, g) = (l.hidden, l.inter, l.group);
        let put = |rows: usize, cols: usize, qo: usize, so: usize, b: &mut Vec<u8>, rnd: &mut dyn FnMut() -> f32| {
            let ng = cols.div_ceil(g);
            for r in 0..rows {
                let row: Vec<f32> = (0..cols).map(|_| rnd() * 0.1).collect();
                let mut q = vec![0u8; cols / 2];
                let mut s = vec![0f32; ng];
                q4::quantize_row(&row, g, &mut q, &mut s);
                b[qo + r * cols / 2..qo + (r + 1) * cols / 2].copy_from_slice(&q);
                for (k, sv) in s.iter().enumerate() {
                    let at = so + (r * ng + k) * 4;
                    b[at..at + 4].copy_from_slice(&sv.to_le_bytes());
                }
            }
        };
        put(i, h, l.gate_q(), l.gate_s(), &mut b, &mut rnd);
        put(i, h, l.up_q(), l.up_s(), &mut b, &mut rnd);
        put(h, i, l.down_q(), l.down_s(), &mut b, &mut rnd);
        b
    }

    /// The pool and the AVX2 kernel against the scalar reference
    /// (`moe::expert_mlp_q4_rows` on host weights), and bit-identical at any
    /// thread count.
    #[test]
    fn cpu_expert_sum_matches_scalar_and_is_thread_invariant() {
        let l = Layout::new(256, 128, 128);
        let bl: Vec<Vec<u8>> = (0..3).map(|s| blob(&l, s + 1)).collect();
        let x: Vec<f32> = (0..l.hidden).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        let ws = [0.5f32, 0.3, 0.2];
        let mut want = vec![0.0f32; l.hidden];
        for (b, &w) in bl.iter().zip(&ws) {
            let e = crate::expert::Q4Expert::from_host(b, &l);
            let y = crate::moe::expert_mlp_q4_rows(&x, 1, &e, l.hidden, l.inter);
            for (a, v) in want.iter_mut().zip(&y) {
                *a += w * v;
            }
        }
        let pairs: Vec<(&[u8], f32)> = bl.iter().map(|b| b.as_slice()).zip(ws).collect();
        let mut first: Option<Vec<f32>> = None;
        for t in [0usize, 1, 3, 7] {
            let p = Pool::new(t);
            let mut y = vec![0.0f32; l.hidden];
            for _ in 0..3 {
                mlp_sum(&p, &pairs, &l, &x, &mut y);
            }
            let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let err = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err <= 1e-5 * scale.max(1.0), "threads {t}: max err {err} (scale {scale})");
            match &first {
                None => first = Some(y.clone()),
                Some(f) => assert!(f.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "threads {t} differ"),
            }
        }
    }
}
