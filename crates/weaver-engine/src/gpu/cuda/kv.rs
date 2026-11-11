//! The device KV mirror.
//!
//! One decode row is O(context), and on the host that is one thread doing the
//! whole scan: ~290 ms/token at 16k across the ten full-attention layers. The
//! KV is 640 MiB there, so the card finishes it in milliseconds, but only if
//! the keys and values are already on the card — copying them per token would
//! cost more than the scan saves.
//!
//! So each layer's KV gets a device mirror, keyed by the address of the
//! layer's `q` weight (stable for the life of the model) plus the cache
//! *epoch*. Length alone cannot invalidate it: a promoted record can be a
//! different conversation of exactly the same length, and the mirror would
//! then serve another conversation's keys.
//!
//! The mirror grows by append, because a decode step adds exactly one
//! position. Anything that is not a pure append (a reset, a different
//! conversation promoted, a shape change) re-copies in full, which is 640 MiB
//! at 16k and happens once per conversation switch.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::ffi::wg_attn_decode;

struct DevKv {
    k: u64,
    v: u64,
    cap: usize,
    len: usize,
    epoch: u64,
    nkv: usize,
    hd: usize,
}

static KV: OnceLock<Mutex<HashMap<usize, DevKv>>> = OnceLock::new();

fn kv_map() -> &'static Mutex<HashMap<usize, DevKv>> {
    KV.get_or_init(|| Mutex::new(HashMap::new()))
}

/// On by default when the GPU is on; `WEAVER_ATTN_GPU=0` forces the host
/// scan, so the two paths stay comparable inside one binary.
fn attn_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("WEAVER_ATTN_GPU")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Bytes of VRAM the KV mirror holds right now.
pub fn attn_bytes() -> usize {
    let m = kv_map().lock().expect("kv lock");
    m.values().map(|e| e.cap * e.nkv * e.hd * 4 * 2).sum()
}

/// Free every KV mirror allocation.
pub(super) fn attn_release() {
    for (_, e) in kv_map().lock().expect("kv lock").drain() {
        super::free_ptr(e.k);
        super::free_ptr(e.v);
    }
}

/// Says once why long-context decode stayed on the host: it is a VRAM budget
/// problem, not a bug, and silence would look like the kernel did nothing.
fn kv_fail_warn(bytes: usize) {
    static SAID: OnceLock<()> = OnceLock::new();
    if SAID.set(()).is_ok() {
        eprintln!(
            "  attn: no room for the KV mirror ({:.0} MiB); decoding on the host",
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
}

/// The engine is otherwise safe Rust; this is the one `unsafe` the KV mirror
/// needs, because there is no crates-allowed way to view `&[f32]` as bytes.
fn copy_f32(dst: u64, src: &[f32]) -> bool {
    let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
    super::copy_in(dst, bytes)
}

/// Fused decode attention: `out = softmax(q K^T * scale) V` for one row.
///
/// Grows the device mirror by append; anything that is not a pure append
/// (a reset, a different conversation promoted, a shape change) re-copies in
/// full, which is 640 MiB at 16k and happens once per conversation switch.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    key: usize,
    epoch: u64,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    nkv: usize,
    group: usize,
    hd: usize,
    stride: usize,
    gated: bool,
    scale: f32,
    out: &mut [f32],
) -> bool {
    let nh = nkv * group;
    if !attn_on() || !super::init() || len == 0 || nh == 0 || hd == 0 || hd > 256 || stride < hd {
        return false;
    }
    let n = len * nkv * hd;
    if q.len() < nh * stride || out.len() < nh * hd || k.len() < n || v.len() < n {
        return false;
    }
    let per_tok = nkv * hd * 4; // bytes per token, one tensor
    let mut map = kv_map().lock().expect("kv lock");
    let e = map.entry(key).or_insert(DevKv {
        k: 0,
        v: 0,
        cap: 0,
        len: 0,
        epoch,
        nkv,
        hd,
    });
    let shape_ok = e.nkv == nkv && e.hd == hd;
    let rewind = !shape_ok || e.epoch != epoch || e.len > len;
    if rewind || e.cap < len {
        if !shape_ok || e.cap < len {
            // 1/8 headroom, not the next power of two: at 18k that
            // distinction is 500 MB of a 8 GB card's VRAM.
            let cap = (len + len / 8 + 63).max(64);
            if e.k != 0 {
                super::free_ptr(e.k);
            }
            if e.v != 0 {
                super::free_ptr(e.v);
            }
            e.k = 0;
            e.v = 0;
            e.cap = 0;
            let bytes = cap * per_tok;
            match (super::alloc(bytes), super::alloc(bytes)) {
                (Some(a), Some(b)) => {
                    e.k = a;
                    e.v = b;
                    e.cap = cap;
                }
                (ka, kb) => {
                    if let Some(p) = ka {
                        super::free_ptr(p);
                    }
                    if let Some(p) = kb {
                        super::free_ptr(p);
                    }
                    kv_fail_warn(bytes);
                    return false;
                }
            }
        }
        e.nkv = nkv;
        e.hd = hd;
        e.epoch = epoch;
        if !copy_f32(e.k, &k[..n]) || !copy_f32(e.v, &v[..n]) {
            e.len = 0;
            return false;
        }
        e.len = len;
    } else if e.len < len {
        let old = e.len;
        let (from, to) = (old * nkv * hd, n);
        let off = (old * per_tok) as u64;
        if !copy_f32(e.k + off, &k[from..to]) || !copy_f32(e.v + off, &v[from..to]) {
            e.len = old;
            return false;
        }
        e.len = len;
    }
    let rc = unsafe {
        wg_attn_decode(
            q.as_ptr(),
            e.k as *const u8,
            e.v as *const u8,
            len as i32,
            nh as i32,
            nkv as i32,
            group as i32,
            hd as i32,
            stride as i32,
            scale,
            gated as i32,
            out.as_mut_ptr(),
        )
    };
    rc == 0
}
