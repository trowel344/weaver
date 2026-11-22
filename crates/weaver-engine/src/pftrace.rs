//! Prefill phase timing, `WEAVER_PF_TRACE=1`. Off by default; one relaxed
//! atomic add per phase when on, nothing when off.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

pub const NAMES: [&str; 16] = [
    "gdn_proj", "gdn_scan", "gdn_out", "gqa_proj", "gqa_attn", "gqa_out", "moe_route",
    "moe_wait", "moe_expert", "moe_shared", "ex_gather", "ex_device", "ex_scatter",
    "moe_buckets", "moe_pager", "moe_stage",
];
static NS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WEAVER_PF_TRACE").is_some())
}

#[inline]
pub fn add(slot: usize, t0: std::time::Instant) {
    if on() {
        NS[slot].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
}

pub fn dump() {
    if !on() {
        return;
    }
    let mut line = String::from("PFTRACE");
    for (i, n) in NAMES.iter().enumerate() {
        line += &format!(" {n}={}ms", NS[i].swap(0, Relaxed) / 1_000_000);
    }
    eprintln!("{line}");
}
