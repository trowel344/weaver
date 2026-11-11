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

/// CPU-only builds: every entry point reports "no GPU", so callers fall back.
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
    _k: &[f32],
    _v: &[f32],
    _len: usize,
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
pub fn resident_bytes() -> usize {
    0
}
pub fn release_all() {}
