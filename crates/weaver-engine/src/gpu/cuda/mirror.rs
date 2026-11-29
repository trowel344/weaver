//! The resident-weight mirror.
//!
//! VRAM is the scarce resource, so the engine cannot pass device handles
//! around: attention, the router and the token table all want "multiply this
//! weight by this vector" and none of them should have to know whether the
//! weight is on the card. So the mirror is keyed by the *address and length* of
//! the host tensor, and `math::matvec` asks the mirror whether a weight is
//! resident before it computes anything.
//!
//! A weight that was never uploaded simply runs on the CPU, which keeps the two
//! paths directly comparable: the same call site, the same numbers, and a
//! benchmark that says "GPU" because the mirror had it, not because the code
//! took a different branch.
//!
//! Two widths are mirrored: bf16, which is the default storage for weight
//! matrices (half the footprint, half the bytes per token), and f32, which is
//! what biases and the `WEAVER_GPU_F32=1` escape hatch use.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::ffi::{wg_release, wg_upload, wg_upload_bf16};

/// f32 mirror: biases, and weights when `WEAVER_GPU_F32=1`.
static MIRROR: OnceLock<Mutex<HashMap<(usize, usize), usize>>> = OnceLock::new();
/// bf16 mirror: the default storage for weight matrices.
static MIRROR_B: OnceLock<Mutex<HashMap<(usize, usize), usize>>> = OnceLock::new();

pub(super) fn mirror() -> &'static Mutex<HashMap<(usize, usize), usize>> {
    MIRROR.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn mirror_b() -> &'static Mutex<HashMap<(usize, usize), usize>> {
    MIRROR_B.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Round-to-nearest-even f32 -> bf16, by hand: no crates, and the CUDA side
/// needs nothing but a shift to read it back.
pub fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return (b >> 16) as u16 | 0x0040;
    }
    let rounded = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    (rounded >> 16) as u16
}

/// Store a weight matrix in VRAM as bf16. Halves both the footprint and the
/// bytes each token has to stream, which is the entire cost at batch 1.
pub fn upload_bf16(w: &[f32]) -> bool {
    if !super::init() || w.is_empty() {
        return false;
    }
    let buf: Vec<u16> = w.iter().map(|v| to_bf16(*v)).collect();
    let p = unsafe { wg_upload_bf16(buf.as_ptr(), buf.len()) };
    if p.is_null() {
        return false;
    }
    mirror_b()
        .lock()
        .expect("mirror lock")
        .insert((w.as_ptr() as usize, w.len()), p as usize);
    true
}

/// Copy one host tensor to the device. Returns false on failure, and the
/// tensor keeps working from the CPU.
pub fn upload(w: &[f32]) -> bool {
    if !super::init() || w.is_empty() {
        return false;
    }
    let p = unsafe { wg_upload(w.as_ptr() as *const u8, std::mem::size_of_val(w)) };
    if p.is_null() {
        return false;
    }
    mirror()
        .lock()
        .expect("mirror lock")
        .insert((w.as_ptr() as usize, w.len()), p as usize);
    true
}

/// Point `alias` at the device copy of `original` instead of uploading its
/// own bytes.
///
/// A tied checkpoint has no `lm_head.weight`, so `Model::load` clones the
/// embedding into `lm_head`. Those two host buffers hold identical data at
/// different addresses, which meant the vocab projection — the single largest
/// GEMV in the model, 544 MiB of Qwen2.5-0.5B's 1.98 GiB per token — missed
/// the mirror and silently ran on the CPU while a duplicate copy sat in VRAM.
pub fn alias(alias: &[f32], original: &[f32]) -> bool {
    if alias.len() != original.len() {
        return false;
    }
    if alias.as_ptr() == original.as_ptr() {
        return true;
    }
    let key = (alias.as_ptr() as usize, alias.len());
    let orig = (original.as_ptr() as usize, original.len());
    // Each lookup guard is scoped to its own statement. Writing this as
    // `if let Some(p) = mirror_b().lock()... { mirror_b().lock()... }`
    // self-deadlocks: the scrutinee's temporary guard lives for the whole
    // `if let` body, and std's Mutex is not reentrant. It only bit tied
    // checkpoints, so it looked like "SmolLM2 hangs, Llama is fine".
    let found_b = {
        let m = mirror_b().lock().expect("mirror lock");
        m.get(&orig).copied()
    };
    if let Some(p) = found_b {
        mirror_b().lock().expect("mirror lock").insert(key, p);
        return true;
    }
    let found_f = {
        let m = mirror().lock().expect("mirror lock");
        m.get(&orig).copied()
    };
    match found_f {
        Some(p) => {
            mirror().lock().expect("mirror lock").insert(key, p);
            true
        }
        None => false,
    }
}

pub(super) fn lookup_f32(w: &[f32]) -> Option<*const f32> {
    let m = mirror().lock().expect("mirror lock");
    m.get(&(w.as_ptr() as usize, w.len()))
        .map(|p| *p as *const f32)
}

pub(super) fn lookup(w: &[f32]) -> Option<*const f32> {
    let m = mirror_b().lock().expect("mirror lock");
    m.get(&(w.as_ptr() as usize, w.len()))
        .map(|p| *p as *const f32)
}

/// Mirror a host bf16 buffer without converting it again.
pub fn upload_bf16_raw(w: &[u16]) -> bool {
    if !super::init() || w.is_empty() {
        return false;
    }
    let p = unsafe { wg_upload_bf16(w.as_ptr(), w.len()) };
    if p.is_null() {
        return false;
    }
    mirror_b()
        .lock()
        .expect("mirror lock")
        .insert((w.as_ptr() as usize, w.len()), p as usize);
    true
}

/// Number of tensors currently mirrored in VRAM.
pub fn resident() -> usize {
    mirror().lock().expect("mirror lock").len()
        + mirror_b().lock().expect("mirror lock").len()
}

/// Device bytes currently held by the mirror.
///
/// Counted per device allocation, not per key: an aliased `lm_head` shares the
/// embedding's bytes and must not be billed twice. bf16 and f32 entries are
/// billed at their own widths.
pub fn resident_bytes() -> usize {
    let mut seen = std::collections::HashSet::new();
    let b: usize = mirror_b()
        .lock()
        .expect("mirror lock")
        .iter()
        .filter(|(_, p)| seen.insert(**p))
        .map(|((_, len), _)| len * std::mem::size_of::<u16>())
        .sum();
    let f: usize = mirror()
        .lock()
        .expect("mirror lock")
        .iter()
        .filter(|(_, p)| seen.insert(**p))
        .map(|((_, len), _)| len * std::mem::size_of::<f32>())
        .sum();
    let q: usize = super::kernels::q4_map()
        .lock()
        .expect("q4 lock")
        .values()
        .map(|d| d.rows * d.cols / 2 + d.rows * d.cols.div_ceil(d.group) * 4)
        .sum();
    b + f + q
}

/// Dense tensors currently registered at 4 bits in VRAM.
///
/// Separate from [`resident`], which counts the two mirror maps only: a model
/// whose dense half has been shed has mirrors freed and lives in the q4 map, so
/// `resident()` alone is not a safe check for "this model holds no device state".
pub fn q4_resident() -> usize {
    super::kernels::q4_map().lock().expect("q4 lock").len()
}

/// Release every device allocation the mirror holds.
///
/// Deduplicated by address: an aliased `lm_head` shares the embedding's
/// allocation, and freeing it twice would be a double free.
pub(super) fn release_mirrors() {
    let mut seen = std::collections::HashSet::new();
    for p in mirror()
        .lock()
        .expect("mirror lock")
        .drain()
        .map(|(_, p)| p)
        .chain(mirror_b().lock().expect("mirror lock").drain().map(|(_, p)| p))
    {
        if seen.insert(p) {
            unsafe { wg_release(p as *mut u8) }
        }
    }
}

/// Forget the device copies keyed by the host tensor at `(ptr, len)`: its bf16
/// and f32 mirrors and its 4-bit registration, each freed unless another key (an
/// alias, like a tied `lm_head`) still points at the same allocation.
///
/// The maps are keyed by host address, so an entry that outlives its tensor is a
/// trap: the allocator hands the address to the next tensor of the same length,
/// and the dispatch then multiplies that tensor by the dead one's weights. A
/// `Model` calls this for every tensor it owns when it is dropped.
pub fn forget(ptr: usize, len: usize) {
    if len == 0 {
        return;
    }
    let key = (ptr, len);
    for m in [mirror(), mirror_b()] {
        let gone = m.lock().expect("mirror lock").remove(&key);
        if let Some(p) = gone {
            let shared = mirror().lock().expect("mirror lock").values().any(|&v| v == p)
                || mirror_b().lock().expect("mirror lock").values().any(|&v| v == p);
            if !shared {
                unsafe { wg_release(p as *mut u8) }
            }
        }
    }
    let q4 = super::kernels::q4_map().lock().expect("q4 lock").remove(&key);
    if let Some(d) = q4 {
        super::free_ptr(d.q);
        super::free_ptr(d.s);
    }
}
