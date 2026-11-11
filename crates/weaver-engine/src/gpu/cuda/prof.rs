//! Where the time goes.
//!
//! The counters are cheap enough to always be there and useless until someone
//! looks: a decode token is ~1000 FFI calls, so "compute is 42 ms" is not an
//! answer. What the answer needs is a *split* — the dense half's projections
//! (attention, router, token table — the same weights every token) against the
//! experts (different weights every layer) — because those two have nothing to
//! do with each other and a single total hides which one moved.
//!
//! `copy_in` is on the reader threads and overlaps compute, so it is reported
//! but kept out of the total: it is real time, but it is not time the decode
//! thread spent waiting.
//!
//! Off unless `WEAVER_PROF=1`.

use std::sync::{Mutex, OnceLock};

pub const PROF_Q4_DENSE: usize = 0;
pub const PROF_Q4_EXPERT: usize = 1;
pub const PROF_BATCH: usize = 2;
pub const PROF_BATCH_X: usize = 3;
pub const PROF_BF16: usize = 4;
pub const PROF_F32: usize = 5;
pub const PROF_COPY: usize = 6;
pub const PROF_CATS: usize = 7;

pub fn prof_names() -> [&'static str; PROF_CATS] {
    [
        "q4_dense",
        "q4_expert",
        "q4_batch",
        "q4_batch_x",
        "bf16_gemv",
        "f32_gemv",
        "copy_in",
    ]
}

/// `(ns, calls, worst call ns, rows of the worst call)`
type ProfTotals = [(u64, u64, u64, usize); PROF_CATS];

fn prof() -> &'static Mutex<ProfTotals> {
    static P: OnceLock<Mutex<ProfTotals>> = OnceLock::new();
    P.get_or_init(|| Mutex::new([(0, 0, 0, 0); PROF_CATS]))
}

fn prof_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("WEAVER_PROF")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

pub(super) fn prof_add(cat: usize, ns: u64, rows: usize) {
    if !prof_on() {
        return;
    }
    let mut g = prof().lock().expect("prof lock");
    let s = &mut g[cat];
    s.0 += ns;
    s.1 += 1;
    if ns > s.2 {
        s.2 = ns;
        s.3 = rows;
    }
}

pub fn prof_totals() -> ProfTotals {
    *prof().lock().expect("prof lock")
}
