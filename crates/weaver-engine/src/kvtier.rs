//! Tiered KV: the cache of a conversation that is not being decoded right now.
//!
//! Attention reads **every** position on the host, every token. That one fact
//! decides the shape of this module: an active conversation's cache cannot be
//! split across tiers, because a token would need the whole thing at ~1.2 GiB of
//! traffic per token and the disk cannot feed that. So the unit of tiering is a
//! **conversation**, not a window inside one:
//!
//! * **RAM** — the hot tier, and the only one attention reads. Taking a record
//!   out of `Ram` hands back the `KvCache` itself, with no copy and no decode.
//! * **VRAM** — the warm tier. Whole blobs parked in device memory, promoted back
//!   at PCIe speed instead of disk speed. It is *not* attention-resident: GQA and
//!   MLA scan the cache on the host, so putting a live cache in VRAM would only
//!   add a copy per token. VRAM here exists to stop a demoted conversation from
//!   having to be re-read from an SSD.
//! * **SSD** — the cold tier, one file per record, in the same exact byte format,
//!   so past conversations survive a restart and are found again on `open`.
//!
//! Promotion is only worth anything if the model can skip the prefill, so the
//! record carries its token ids and `gen::resume_prefix` requires the new prompt
//! to *extend* them. A prefix check is the whole safety story: a blob is f32 KV
//! keyed by position, and splicing it under a different prompt would not error,
//! it would just produce a plausible wrong answer.
//!
//! Format, little-endian, no crates:
//!
//! ```text
//! magic "WKVT0001" | u32 version | u32 shape hash | u32 n_layers
//! u32 n_tokens     | u64 payload bytes
//! n_layers x 5 u64 element counts (k, v, pe, conv, state)
//! n_tokens u32
//! the buffers, in that order: k, v and pe at the record's width,
//! conv and state always as raw f32
//! ```
//!
//! The shape hash covers the config fields that decide the layout, and the
//! per-layer counts are compared exactly, so a checkpoint with a different head
//! count is refused rather than reinterpreted.
//!
//! The version is also the width of the per-position buffers: version 1 is
//! the legacy all-`f32` record, version 2 is `f16`, version 3 is `bf16`. One
//! field rather than two, because the width is a property of the format the
//! record was written in — and because a record written before the cache had a
//! width has to keep loading, as the `f32` record it is.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::attn::{KvBuf, KvCache, KvWidth, LayerCache};
use crate::cfg::{ArchConfig, AttnKind};
use crate::gpu;

const MAGIC: [u8; 8] = *b"WKVT0001";
/// The legacy record: every buffer is `f32`.
const VERSION_F32: u32 = 1;
/// Half width, IEEE binary16.
const VERSION_F16: u32 = 2;
/// Half width, bfloat16.
const VERSION_BF16: u32 = 3;
/// 8-bit records: each per-position buffer is its `i8` codes followed by its
/// bf16 scales, one per `attn::I8_BLOCK` codes.
const VERSION_I8: u32 = 4;
/// Keys at 8 bits, values at 4 (each buffer: codes, then scales).
const VERSION_K8V4: u32 = 5;
/// Keys and values at 4 bits.
const VERSION_I4: u32 = 6;
const HEADER_BYTES: usize = 32;
/// 16 GiB: a guard against a torn header asking for an absurd allocation, not a
/// limit anyone should reach (16k tokens of this model is 640 MiB of KV plus
/// 63 MiB of recurrent state).
const MAX_BLOB_BYTES: u64 = 16 << 30;

/// What one layer of the cache must hold, in f32 elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerShape {
    pub k: usize,
    pub v: usize,
    pub pe: usize,
    pub conv: usize,
    pub state: usize,
}

/// The per-layer layout a checkpoint requires. Two caches with the same shape
/// are interchangeable; anything else is a different model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvShape {
    pub hash: u32,
    pub layers: Vec<LayerShape>,
}

impl KvShape {
    pub fn of(cfg: &ArchConfig) -> Self {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            if cfg.linear_layers.get(i).copied().unwrap_or(false) {
                let kd = cfg.lin_k_heads * cfg.lin_k_dim;
                let vd = cfg.lin_v_heads * cfg.lin_v_dim;
                layers.push(LayerShape {
                    k: 0,
                    v: 0,
                    pe: 0,
                    // Constant-size recurrence state, not per position.
                    conv: cfg.lin_conv.saturating_sub(1) * (2 * kd + vd),
                    state: cfg.lin_v_heads * cfg.lin_k_dim * cfg.lin_v_dim,
                });
            } else if cfg.kind == AttnKind::Mla {
                layers.push(LayerShape {
                    k: cfg.n_heads * cfg.qk_nope,
                    v: cfg.n_heads * cfg.v_head,
                    pe: cfg.qk_rope,
                    conv: 0,
                    state: 0,
                });
            } else {
                layers.push(LayerShape {
                    k: cfg.n_kv_heads * cfg.head_dim,
                    v: cfg.n_kv_heads * cfg.head_dim,
                    pe: 0,
                    conv: 0,
                    state: 0,
                });
            }
        }
        fn fnv(h: &mut u32, x: u64) {
            for b in x.to_le_bytes() {
                *h ^= b as u32;
                *h = h.wrapping_mul(0x0100_0193);
            }
        }
        let mut h = 0x811C_9DC5u32;
        for x in [
            cfg.hidden,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.qk_nope,
            cfg.qk_rope,
            cfg.v_head,
            cfg.lin_k_heads,
            cfg.lin_k_dim,
            cfg.lin_v_heads,
            cfg.lin_v_dim,
            cfg.lin_conv,
        ] {
            fnv(&mut h, x as u64);
        }
        // The kind's spelling is a cheap discriminator for GQA-vs-MLA; the
        // per-layer counts below are the real check.
        for b in format!("{:?}", cfg.kind).bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        for l in &cfg.linear_layers {
            fnv(&mut h, *l as u64);
        }
        Self { hash: h, layers }
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
}

/// The version a record of this width is written with.
fn version_of(width: KvWidth) -> u32 {
    match width {
        KvWidth::F32 => VERSION_F32,
        KvWidth::F16 => VERSION_F16,
        KvWidth::BF16 => VERSION_BF16,
        KvWidth::I8 => VERSION_I8,
        KvWidth::K8V4 => VERSION_K8V4,
        KvWidth::I4 => VERSION_I4,
    }
}

/// The width a version stands for, if it stands for one.
fn width_of(version: u32) -> Option<KvWidth> {
    match version {
        VERSION_F32 => Some(KvWidth::F32),
        VERSION_F16 => Some(KvWidth::F16),
        VERSION_BF16 => Some(KvWidth::BF16),
        VERSION_I8 => Some(KvWidth::I8),
        VERSION_K8V4 => Some(KvWidth::K8V4),
        VERSION_I4 => Some(KvWidth::I4),
        _ => None,
    }
}

/// Exact byte size of a record, which is what every budget is measured in.
pub fn blob_bytes(cache: &KvCache, n_tokens: usize) -> usize {
    HEADER_BYTES
        + cache.layers.len() * 5 * 8
        + n_tokens * 4
        + payload_bytes(cache) as usize
}

/// The bytes the buffers of a cache take on disk.
///
/// The per-position buffers are at the cache's width; the recurrent state and
/// the conv history are always `f32`, because they do not grow with the
/// context and are not what the width is about.
fn payload_bytes(cache: &KvCache) -> u64 {
    cache
        .layers
        .iter()
        .map(|l| {
            (l.k.bytes() + l.v.bytes() + l.pe.bytes() + (l.conv.len() + l.state.len()) * 4)
                as u64
        })
        .sum()
}

// --- f32 <-> bytes, without a crate -------------------------------------

/// Little-endian hosts hand out their f32 slice directly; others pay a copy.
fn f32_bytes(v: &[f32]) -> Bytes<'_> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has no padding, and an LE host's f32 bytes *are* the
        // little-endian encoding this format specifies.
        Bytes::Borrowed(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }
    #[cfg(not(target_endian = "little"))]
    {
        Bytes::Owned(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

enum Bytes<'a> {
    Borrowed(&'a [u8]),
    #[allow(dead_code)]
    Owned(Vec<u8>),
}

impl Bytes<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Bytes::Borrowed(b) => b,
            Bytes::Owned(v) => v,
        }
    }
}

fn write_f32s<W: Write + ?Sized>(w: &mut W, v: &[f32]) -> io::Result<()> {
    w.write_all(f32_bytes(v).as_slice())
}

fn read_f32s<R: Read + ?Sized>(r: &mut R, n: usize) -> io::Result<Vec<f32>> {
    let mut v = vec![0.0f32; n];
    #[cfg(target_endian = "little")]
    {
        // SAFETY: the slice is exactly `n` f32 of writable storage, and an LE
        // host's in-memory layout is the encoding the file uses.
        let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
        r.read_exact(b)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut b = vec![0u8; n * 4];
        r.read_exact(&mut b)?;
        for (i, c) in b.chunks_exact(4).enumerate() {
            v[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
    Ok(v)
}

/// Little-endian `u16`s, in one buffer's worth at a time.
fn write_u16s<W: Write + ?Sized>(w: &mut W, v: &[u16]) -> io::Result<()> {
    let mut chunk: Vec<u8> = Vec::with_capacity(8192);
    for c in v.chunks(4096) {
        chunk.clear();
        for x in c {
            chunk.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&chunk)?;
    }
    Ok(())
}

/// Little-endian `u16`s, read back.
fn read_u16s<R: Read + ?Sized>(r: &mut R, n: usize) -> io::Result<Vec<u16>> {
    let mut v = vec![0u16; n];
    let mut chunk = vec![0u8; 8192];
    let mut done = 0usize;
    while done < n {
        let want = ((n - done) * 2).min(chunk.len());
        r.read_exact(&mut chunk[..want])?;
        for i in 0..want / 2 {
            v[done + i] = u16::from_le_bytes([chunk[2 * i], chunk[2 * i + 1]]);
        }
        done += want / 2;
    }
    Ok(v)
}

/// Write one KV buffer, at whatever width it is stored at.
fn write_buf<W: Write + ?Sized>(w: &mut W, buf: &KvBuf) -> io::Result<()> {
    match buf {
        KvBuf::F32(v) => write_f32s(w, v),
        KvBuf::F16(v) | KvBuf::BF16(v) => write_u16s(w, v),
        KvBuf::I8 { .. } | KvBuf::I4 { .. } => {
            let (codes, scales) = buf.raw();
            w.write_all(codes)?;
            w.write_all(scales)
        }
    }
}

/// Read one KV buffer, at `width`.
fn read_buf<R: Read + ?Sized>(r: &mut R, n: u64, width: KvWidth) -> io::Result<KvBuf> {
    Ok(match width {
        KvWidth::F32 => KvBuf::F32(read_f32s(r, n as usize)?),
        KvWidth::F16 => KvBuf::F16(read_u16s(r, n as usize)?),
        KvWidth::BF16 => KvBuf::BF16(read_u16s(r, n as usize)?),
        KvWidth::I8 => {
            let n = n as usize;
            if n % crate::attn::I8_BLOCK != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("an 8-bit buffer of {n} elements is not whole blocks"),
                ));
            }
            let mut q = vec![0u8; n];
            r.read_exact(&mut q)?;
            let s = read_u16s(r, n / crate::attn::I8_BLOCK)?;
            KvBuf::I8 { q: q.into_iter().map(|b| b as i8).collect(), s }
        }
        KvWidth::I4 => {
            let n = n as usize;
            if n % crate::attn::I8_BLOCK != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("a 4-bit buffer of {n} elements is not whole blocks"),
                ));
            }
            let mut q = vec![0u8; n / 2];
            r.read_exact(&mut q)?;
            let s = read_u16s(r, n / crate::attn::I8_BLOCK)?;
            KvBuf::I4 { q, s }
        }
        KvWidth::K8V4 => {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "k8v4 is not a buffer width"));
        }
    })
}

// --- serialization ------------------------------------------------------

fn check_cache(cache: &KvCache, shape: &KvShape) -> io::Result<usize> {
    if cache.layers.len() != shape.layers.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cache has {} layers, this model has {}",
                cache.layers.len(),
                shape.layers.len()
            ),
        ));
    }
    let width = cache.width();
    for (i, (l, s)) in cache.layers.iter().zip(&shape.layers).enumerate() {
        // Every layer of a record is at the record's width: the version in the
        // header is the width, so a mixed record could not be read back.
        if l.k.width() != width.k_buf() || l.v.width() != width.v_buf() || l.pe.width() != width.k_buf() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("layer {i} is not at the cache's width"),
            ));
        }
        let got = [
            l.k.len() as u64,
            l.v.len() as u64,
            l.pe.len() as u64,
            l.conv.len() as u64,
            l.state.len() as u64,
        ];
        let want = [s.k, s.v, s.pe, s.conv, s.state].map(|x| x as u64);
        // The per-position buffers scale with the token count, the recurrence
        // state does not, so compare widths against the cache's own length.
        let n = l.k.len() / s.k.max(1);
        let per_pos = [
            (s.k * n) as u64,
            (s.v * n) as u64,
            (s.pe * n) as u64,
            s.conv as u64,
            s.state as u64,
        ];
        let want = if s.k == 0 && s.v == 0 && s.pe == 0 { want } else { per_pos };
        if got != want {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("layer {i} cache counts {got:?} do not match shape {want:?}"),
            ));
        }
    }
    // Linear-attention layers never set `len` (their state is not positional),
    // so take the maximum rather than trusting layer 0 to be a full-attention
    // one — a hybrid checkpoint need not start with one.
    Ok(cache.layers.iter().map(|l| l.len).max().unwrap_or(0))
}

/// Write one record. The same function feeds a file and a device buffer.
fn write_blob<W: Write + ?Sized>(
    w: &mut W,
    cache: &KvCache,
    tokens: &[u32],
    shape: &KvShape,
) -> io::Result<u64> {
    let n = check_cache(cache, shape)?;
    if n != tokens.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("cache holds {n} tokens but the record ids {} ", tokens.len()),
        ));
    }
    let payload: u64 = payload_bytes(cache);
    if payload > MAX_BLOB_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("kv payload {payload} bytes is implausible"),
        ));
    }
    w.write_all(&MAGIC)?;
    w.write_all(&version_of(cache.width()).to_le_bytes())?;
    w.write_all(&shape.hash.to_le_bytes())?;
    w.write_all(&(cache.layers.len() as u32).to_le_bytes())?;
    w.write_all(&(n as u32).to_le_bytes())?;
    w.write_all(&payload.to_le_bytes())?;
    for l in &cache.layers {
        for c in [l.k.len(), l.v.len(), l.pe.len(), l.conv.len(), l.state.len()] {
            w.write_all(&(c as u64).to_le_bytes())?;
        }
    }
    for t in tokens {
        w.write_all(&t.to_le_bytes())?;
    }
    for l in &cache.layers {
        write_buf(w, &l.k)?;
        write_buf(w, &l.v)?;
        write_buf(w, &l.pe)?;
        write_f32s(w, &l.conv)?;
        write_f32s(w, &l.state)?;
    }
    Ok(HEADER_BYTES as u64 + cache.layers.len() as u64 * 5 * 8 + n as u64 * 4 + payload)
}

/// Read one record, validating every length against `shape` before allocating.
fn read_blob<R: Read + ?Sized>(r: &mut R, shape: &KvShape) -> io::Result<(KvCache, Vec<u32>)> {
    let mut head = [0u8; HEADER_BYTES];
    r.read_exact(&mut head)?;
    if head[..8] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a weaver kv record"));
    }
    let u32at = |o: usize| u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]);
    let version = u32at(8);
    // The version is the width: version 1 is the legacy all-`f32` record, and
    // it still loads, as the `f32` record it is.
    let Some(width) = width_of(version) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("kv record version {version}, expected {VERSION_F32}..{VERSION_I4}"),
        ));
    };
    let hash = u32at(12);
    if hash != shape.hash {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "kv record was written by a different model shape",
        ));
    }
    let n_layers = u32at(16) as usize;
    let n_tokens = u32at(20) as usize;
    let mut payload = [0u8; 8];
    payload.copy_from_slice(&head[24..32]);
    let payload = u64::from_le_bytes(payload);
    if n_layers != shape.layers.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("kv record has {n_layers} layers, this model has {}", shape.layers.len()),
        ));
    }
    if payload > MAX_BLOB_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "kv record payload implausible"));
    }
    let mut cache = KvCache::new_with_width(n_layers, 0, width);
    let mut counts = vec![0u64; n_layers * 5];
    for c in counts.iter_mut() {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        *c = u64::from_le_bytes(b);
    }
    let mut tokens = vec![0u32; n_tokens];
    for t in tokens.iter_mut() {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        *t = u32::from_le_bytes(b);
    }
    let mut seen: u64 = 0;
    for i in 0..n_layers {
        let c = &counts[i * 5..i * 5 + 5];
        let s = &shape.layers[i];
        // A per-position buffer's length must be a whole number of positions,
        // and those positions must be the token count in the header; the state
        // buffers are constant. This is what stops a corrupt count from making
        // attention read past the end later.
        for (got, want, per_pos, bw) in [
            (c[0], s.k, true, width.k_buf()),
            (c[1], s.v, true, width.v_buf()),
            (c[2], s.pe, true, width.k_buf()),
            (c[3], s.conv, false, width),
            (c[4], s.state, false, width),
        ] {
            if want == 0 {
                if got != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("layer {i}: unexpected {got}-element buffer"),
                    ));
                }
            } else if per_pos {
                if got != (want * n_tokens) as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("layer {i}: {got} elements, expected {}", want * n_tokens),
                    ));
                }
            } else if got != want as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("layer {i}: {got} state elements, expected {want}"),
                ));
            }
            // The per-position buffers are at the record's width; the recurrent
            // state is always `f32`.
            seen += if per_pos { bw.bytes_for(got) } else { got * 4 };
        }
    }
    if seen != payload {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("kv record says {payload} payload bytes but its counts add to {seen}"),
        ));
    }
    for (i, l) in cache.layers.iter_mut().enumerate() {
        let c = &counts[i * 5..i * 5 + 5];
        let lc = LayerCache {
            // A restored record is a conversation the device KV mirror has
            // never seen, even when the length matches.
            epoch: crate::attn::next_epoch(),
            k: read_buf(r, c[0], width.k_buf())?,
            v: read_buf(r, c[1], width.v_buf())?,
            pe: read_buf(r, c[2], width.k_buf())?,
            conv: read_f32s(r, c[3] as usize)?,
            state: read_f32s(r, c[4] as usize)?,
            ring: None,
            hists: Default::default(),
            // Not in the record format: a stream model's selector state is
            // not parked (see `Model::can_park`).
            qsa: Default::default(),
            len: n_tokens,
            stable: 0,
        };
        *l = lc;
    }
    Ok((cache, tokens))
}

// --- tier plumbing ------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Ram,
    Vram,
    Ssd,
}

enum Loc {
    Ram(KvCache),
    Vram(u64),
    Ssd,
}

struct Entry {
    id: String,
    tokens: Vec<u32>,
    bytes: usize,
    loc: Loc,
    last: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub ram_hits: u64,
    pub vram_hits: u64,
    pub ssd_hits: u64,
    pub demoted_vram: u64,
    pub demoted_ssd: u64,
    pub bytes_moved: u64,
    /// Wall time spent promoting, across every `take` that had to copy.
    pub promote_ms: f64,
    pub ram_bytes: usize,
    pub vram_bytes: usize,
    pub ssd_bytes: usize,
    pub records: usize,
}

impl Stats {
    pub fn promotions(&self) -> u64 {
        self.ram_hits + self.vram_hits + self.ssd_hits
    }
}

/// Write the whole cache into a device buffer, one piece at a time, so demoting
/// a 240 MiB conversation never materializes 240 MiB of contiguous host bytes.
struct DevWriter {
    ptr: u64,
    off: usize,
}

impl Write for DevWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if !gpu::copy_in(self.ptr + self.off as u64, buf) {
            return Err(io::Error::new(io::ErrorKind::Other, "kv copy_in failed"));
        }
        self.off += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The same for promotion, reading device memory through one reusable bounce
/// buffer (a `Read` impl cannot be given a device pointer any other way).
struct DevReader {
    ptr: u64,
    off: usize,
    bounce: Vec<u8>,
}

impl Read for DevReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len();
        if self.bounce.len() < n {
            self.bounce.resize(n, 0);
        }
        if !gpu::copy_out(&mut self.bounce[..n], self.ptr + self.off as u64) {
            return Err(io::Error::new(io::ErrorKind::Other, "kv copy_out failed"));
        }
        buf.copy_from_slice(&self.bounce[..n]);
        self.off += n;
        Ok(buf.len())
    }
}

pub struct KvTier {
    dir: PathBuf,
    shape: KvShape,
    ram_budget: usize,
    vram_budget: usize,
    max_records: usize,
    ram_used: usize,
    vram_used: usize,
    entries: Vec<Entry>,
    clock: u64,
    stats: Stats,
}

impl KvTier {
    /// Open a tier directory, registering every record already on disk.
    ///
    /// Records written by a different shape are skipped, not deleted: they are
    /// not this model's, and the next run with that checkpoint will want them.
    pub fn open(
        dir: impl Into<PathBuf>,
        shape: KvShape,
        ram_budget: usize,
        vram_budget: usize,
        max_records: usize,
    ) -> io::Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        let mut tier = Self {
            dir,
            shape,
            ram_budget,
            vram_budget: if gpu::init() { vram_budget } else { 0 },
            max_records: max_records.max(1),
            ram_used: 0,
            vram_used: 0,
            entries: Vec::new(),
            clock: 0,
            stats: Stats::default(),
        };
        // Recovery runs as its own pass, before any record is registered. It
        // renames files into the live namespace, and a file created while
        // `read_dir` is iterating may or may not be returned by that same
        // iteration — so a restored record could silently go unregistered.
        let mut recovered = false;
        for ent in fs::read_dir(&tier.dir)? {
            let path = ent?.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Stale temporaries from a write that was killed part-way. The
            // rename never happened, so this file was never a record; it is
            // safe to remove and must not be mistaken for one.
            if name.ends_with(".kv.tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            // A held copy is the last durable version of a record that was
            // taken (or replaced) and whose newer version never reached the
            // disk. A live record of the same id can only exist if a newer
            // version *was* made durable, and then the held copy is stale.
            // Otherwise the held copy is the newest version there is, so it is
            // restored rather than dropped.
            if let Some(id) = name.strip_suffix(".kv.held") {
                let live = tier.dir.join(format!("{id}.kv"));
                if live.exists() {
                    let _ = fs::remove_file(&path);
                } else if fs::rename(&path, &live).is_ok() {
                    recovered = true;
                }
            }
        }
        if recovered {
            tier.sync_dir();
        }
        let mut found: Vec<(String, Vec<u32>, usize)> = Vec::new();
        for ent in fs::read_dir(&tier.dir)? {
            let ent = ent?;
            let path = ent.path();
            if path.extension().and_then(|e| e.to_str()) != Some("kv") {
                continue;
            }
            let Some(id) = path.file_stem().and_then(|s| s.to_str()).map(str::to_string) else {
                continue;
            };
            let Ok((tokens, bytes)) = tier.peek(&path) else { continue };
            found.push((id, tokens, bytes));
        }
        found.sort_by(|a, b| a.0.cmp(&b.0));
        for (id, tokens, bytes) in found {
            tier.clock += 1;
            let bytes = bytes.max(tokens.len() * 4);
            tier.entries.push(Entry { id, tokens, bytes, loc: Loc::Ssd, last: tier.clock });
        }
        tier.enforce();
        Ok(tier)
    }

    /// Header plus token ids, without touching the buffers.
    ///
    /// The file length is checked against the header, because a record can be
    /// **truncated**: a write that is killed part-way leaves the header intact
    /// and the payload short. A header-only check would register that as a
    /// valid record and the corruption would surface much later, as a panic on
    /// the first read — after the file had already been taken and deleted.
    fn peek(&self, path: &Path) -> io::Result<(Vec<u32>, usize)> {
        let f = File::open(path)?;
        let meta = f.metadata()?;
        let mut r = BufReader::new(f);
        let mut head = [0u8; HEADER_BYTES];
        r.read_exact(&mut head)?;
        if head[..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a kv record"));
        }
        let u32at = |o: usize| u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]);
        let u64at = |o: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&head[o..o + 8]);
            u64::from_le_bytes(b)
        };
        if u32at(12) != self.shape.hash {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "other shape"));
        }
        // The version is the width; an unknown one is not a record of ours.
        if width_of(u32at(8)).is_none() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown record version"));
        }
        let n_layers = u32at(16) as usize;
        let n_tokens = u32at(20) as usize;
        let payload = u64at(24);
        if n_layers != self.shape.n_layers() || n_tokens == 0 || n_tokens > (1 << 26) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad header"));
        }
        if payload > MAX_BLOB_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "payload implausible"));
        }
        // Header + per-layer counts + token ids + payload. The counts and the
        // token ids are read below, so this is the length the file must have
        // once it is whole.
        let expect = HEADER_BYTES as u64
            + n_layers as u64 * 5 * 8
            + n_tokens as u64 * 4
            + payload;
        if meta.len() != expect {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "truncated record: {} bytes on disk, {expect} expected",
                    meta.len()
                ),
            ));
        }
        let skip = (n_layers * 5 * 8) as u64;
        io::copy(&mut (&mut r).take(skip), &mut io::sink())?;
        let mut tokens = vec![0u32; n_tokens];
        for t in tokens.iter_mut() {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            *t = u32::from_le_bytes(b);
        }
        Ok((tokens, meta.len() as usize))
    }

    fn path_of(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.kv"))
    }

    /// Where a record lives between `take` and the next `put`.
    ///
    /// `take` used to *delete* the file, which meant the record's only copy was
    /// gone for the whole time the caller held it, and a crash in between lost
    /// the conversation outright. A rename keeps the bytes on disk without
    /// making them visible to the tier's scan, so an interrupted `take` is
    /// recoverable instead of destructive.
    fn held_path_of(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.kv.held"))
    }

    /// Where a record is written before it is renamed into place.
    fn temp_path_of(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.kv.tmp"))
    }

    /// Make the directory's entries durable. A rename is atomic, but until the
    /// directory itself is synced a power loss can undo it.
    fn sync_dir(&self) {
        if let Ok(d) = File::open(&self.dir) {
            let _ = d.sync_all();
        }
    }

    fn id_ok(id: &str) -> bool {
        !id.is_empty()
            && id.len() <= 96
            && id != "."
            && id != ".."
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    }

    pub fn tokens(&self, id: &str) -> Option<&[u32]> {
        self.entries.iter().find(|e| e.id == id).map(|e| e.tokens.as_slice())
    }

    pub fn tier_of(&self, id: &str) -> Option<Tier> {
        self.entries.iter().find(|e| e.id == id).map(|e| match e.loc {
            Loc::Ram(_) => Tier::Ram,
            Loc::Vram(_) => Tier::Vram,
            Loc::Ssd => Tier::Ssd,
        })
    }

    pub fn ids(&self) -> Vec<(String, Tier, usize)> {
        self.entries
            .iter()
            .map(|e| {
                let t = match e.loc {
                    Loc::Ram(_) => Tier::Ram,
                    Loc::Vram(_) => Tier::Vram,
                    Loc::Ssd => Tier::Ssd,
                };
                (e.id.clone(), t, e.tokens.len())
            })
            .collect()
    }

    pub fn stats(&self) -> Stats {
        Stats {
            ram_bytes: self.ram_used,
            vram_bytes: self.vram_used,
            ssd_bytes: self
                .entries
                .iter()
                .filter(|e| matches!(e.loc, Loc::Ssd))
                .map(|e| e.bytes)
                .sum(),
            records: self.entries.len(),
            ..self.stats
        }
    }

    /// Promote (or hand back) a record and remove it from the tier. The caller
    /// owns it until it is `put` back, which is the active-conversation case: a
    /// cache that is being decoded is not something the tier should also hold.
    pub fn take(&mut self, id: &str) -> io::Result<Option<(KvCache, Vec<u32>, Tier)>> {
        let Some(pos) = self.entries.iter().position(|e| e.id == id) else {
            return Ok(None);
        };
        let e = self.entries.remove(pos);
        match e.loc {
            Loc::Ram(cache) => {
                self.ram_used = self.ram_used.saturating_sub(e.bytes);
                self.stats.ram_hits += 1;
                self.stats.bytes_moved += e.bytes as u64;
                Ok(Some((cache, e.tokens, Tier::Ram)))
            }
            Loc::Vram(ptr) => {
                self.vram_used = self.vram_used.saturating_sub(e.bytes);
                let t0 = Instant::now();
                let mut r = DevReader { ptr, off: 0, bounce: Vec::new() };
                let got = read_blob(&mut r, &self.shape);
                gpu::free_ptr(ptr);
                self.stats.promote_ms += t0.elapsed().as_secs_f64() * 1000.0;
                self.stats.vram_hits += 1;
                self.stats.bytes_moved += e.bytes as u64;
                let (cache, tokens) = got?;
                Ok(Some((cache, tokens, Tier::Vram)))
            }
            Loc::Ssd => {
                let path = self.path_of(&id);
                let t0 = Instant::now();
                let got = File::open(&path).and_then(|f| read_blob(&mut BufReader::new(f), &self.shape));
                self.stats.promote_ms += t0.elapsed().as_secs_f64() * 1000.0;
                self.stats.ssd_hits += 1;
                self.stats.bytes_moved += e.bytes as u64;
                let (cache, tokens) = got?;
                // Rename rather than delete. The caller holds the record now,
                // but the file is still the only copy on disk: if this process
                // dies before the next `put`, the conversation is still there
                // to recover. Deleting it made an interrupted `take` lose the
                // record outright. The `.held` suffix keeps it out of the
                // tier's scan, so it is not counted twice.
                let _ = fs::rename(&path, self.held_path_of(&id));
                Ok(Some((cache, tokens, Tier::Ssd)))
            }
        }
    }

    /// Park a record. It lands in RAM if there is room, otherwise the oldest
    /// records are demoted first to VRAM, then to the disk.
    pub fn put(&mut self, id: &str, cache: KvCache, tokens: Vec<u32>) -> io::Result<Tier> {
        if !Self::id_ok(id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("bad conversation id {id:?}"),
            ));
        }
        let bytes = blob_bytes(&cache, tokens.len());
        // Replace in place, so a re-`put` of the same id does not leave a stale
        // token list behind. An older version on the disk is *not* deleted
        // here: the new one lands in RAM, which does not survive the process,
        // so the old file is moved aside as the held copy and only removed
        // once the new version is itself on the disk (`demote`).
        if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
            let e = self.entries.remove(pos);
            if matches!(e.loc, Loc::Ssd) {
                let _ = fs::rename(self.path_of(id), self.held_path_of(id));
            }
            self.release(e, false);
        }
        // A held copy left by `take` is likewise kept until then: deleting it
        // now would leave the conversation with no durable copy at all.
        self.clock += 1;
        let last = self.clock;
        self.entries.push(Entry { id: id.to_string(), tokens, bytes, loc: Loc::Ram(cache), last });
        self.ram_used += bytes;
        self.enforce();
        Ok(self.tier_of(id).unwrap_or(Tier::Ssd))
    }


    fn release(&mut self, e: Entry, drop_file: bool) {
        match e.loc {
            Loc::Ram(_) => self.ram_used = self.ram_used.saturating_sub(e.bytes),
            Loc::Vram(ptr) => {
                self.vram_used = self.vram_used.saturating_sub(e.bytes);
                gpu::free_ptr(ptr);
            }
            Loc::Ssd => {
                if drop_file {
                    let _ = fs::remove_file(self.path_of(&e.id));
                }
            }
        }
        // A deliberate drop (eviction past `max_records`) drops every copy,
        // whichever tier the record was in: a held copy left behind would
        // resurrect the record on the next `open`.
        if drop_file {
            let _ = fs::remove_file(self.held_path_of(&e.id));
            let _ = fs::remove_file(self.temp_path_of(&e.id));
        }
    }

    /// Bring every budget back inside its limit, oldest first.
    fn enforce(&mut self) {
        while self.ram_used > self.ram_budget {
            let Some(pos) = self.oldest(|e| matches!(e.loc, Loc::Ram(_))) else { break };
            self.demote(pos);
        }
        while self.entries.len() > self.max_records {
            let Some(pos) = self.oldest(|_| true) else { break };
            let e = self.entries.remove(pos);
            self.release(e, true);
        }
    }

    fn oldest(&self, pred: impl Fn(&Entry) -> bool) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| pred(e))
            .min_by_key(|(_, e)| e.last)
            .map(|(i, _)| i)
    }

    fn demote(&mut self, pos: usize) {
        let entry = &mut self.entries[pos];
        let Entry { id, bytes, .. } = entry;
        let (id, bytes) = (id.clone(), *bytes);
        let cache = match std::mem::replace(&mut entry.loc, Loc::Ssd) {
            Loc::Ram(c) => c,
            other => {
                entry.loc = other;
                return;
            }
        };
        self.ram_used = self.ram_used.saturating_sub(bytes);

        let tokens = entry.tokens.clone();
        if self.vram_budget > 0 && self.vram_used + bytes <= self.vram_budget {
            if let Some(ptr) = gpu::alloc(bytes) {
                let mut w = DevWriter { ptr, off: 0 };
                if write_blob(&mut w, &cache, &tokens, &self.shape).is_ok() {
                    self.entries[pos].loc = Loc::Vram(ptr);
                    self.vram_used += bytes;
                    self.stats.demoted_vram += 1;
                    self.stats.bytes_moved += bytes as u64;
                    return;
                }
                gpu::free_ptr(ptr);
            }
        }
        let path = self.path_of(&id);
        // Write to a temporary name and rename it into place. A rename is
        // atomic within a directory, so the record at `path` is either the old
        // one or the complete new one — never a half-written file with a valid
        // header and a truncated payload. Writing in place (File::create +
        // write) is what let a killed process leave a corrupt record behind:
        // the header landed first, and the payload was cut short.
        let tmp = self.temp_path_of(&id);
        let written = File::create(&tmp).and_then(|f| {
            let mut w = BufWriter::with_capacity(1 << 20, f);
            let n = write_blob(&mut w, &cache, &tokens, &self.shape)?;
            w.flush()?;
            // fsync before the rename: without it the rename can land before
            // the data does, which is the same torn-file problem one level down.
            w.get_ref().sync_all()?;
            Ok(n)
        });
        match written {
            Ok(_) => {
                match fs::rename(&tmp, &path) {
                    Ok(()) => {
                        // Sync the rename, then retire the older durable copy:
                        // in that order, there is no instant at which the disk
                        // holds neither version.
                        self.sync_dir();
                        let _ = fs::remove_file(self.held_path_of(&id));
                        self.entries[pos].loc = Loc::Ssd;
                        self.stats.demoted_ssd += 1;
                        self.stats.bytes_moved += bytes as u64;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&tmp);
                        eprintln!("weaver: kv demote {id} failed: {e}; record dropped");
                        let e = self.entries.remove(pos);
                        self.release(e, false);
                    }
                }
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                // Nowhere to put it. Keeping it in RAM past the budget is worse
                // than dropping the record, and the caller still holds nothing.
                eprintln!("weaver: kv demote {id} failed: {e}; record dropped");
                let e = self.entries.remove(pos);
                self.release(e, false);
            }
        }
    }
}

impl Drop for KvTier {
    fn drop(&mut self) {
        for i in 0..self.entries.len() {
            if let Loc::Vram(ptr) = self.entries[i].loc {
                gpu::free_ptr(ptr);
            }
        }
    }
}

/// `WEAVER_KV_RAM_MIB` / `WEAVER_KV_VRAM_MIB`, in bytes.
pub fn budget_from_env(key: &str, default_mib: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default_mib)
        * (1 << 20)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> KvShape {
        KvShape {
            hash: 0x1234_5678,
            layers: vec![
                LayerShape { k: 4, v: 4, pe: 0, conv: 0, state: 0 },
                LayerShape { k: 0, v: 0, pe: 0, conv: 6, state: 8 },
            ],
        }
    }

    fn cache(n: usize) -> KvCache {
        let mut c = KvCache::new(2, 0);
        let val = |i: usize| (i as f32 * 0.25) - 3.0;
        c.layers[0].k = (0..n * 4).map(val).collect();
        c.layers[0].v = (0..n * 4).map(|i| val(i + 1)).collect();
        c.layers[0].len = n;
        c.layers[1].conv = (0..6).map(|i| val(i) * 0.5).collect();
        c.layers[1].state = (0..8).map(|i| val(i) * 2.0).collect();
        c.layers[1].len = n;
        c
    }

    /// The same cache at a given width: the values are rounded on the way in,
    /// which is the whole point of a narrow cache.
    fn narrow_cache(n: usize, width: KvWidth) -> KvCache {
        let mut c = KvCache::new_with_width(2, 0, width);
        let val = |i: usize| (i as f32 * 0.25) - 3.0;
        c.layers[0].k = KvBuf::new(width);
        c.layers[0].k.extend_f32(&(0..n * 4).map(val).collect::<Vec<_>>());
        c.layers[0].v = KvBuf::new(width);
        c.layers[0].v.extend_f32(&(0..n * 4).map(|i| val(i + 1)).collect::<Vec<_>>());
        c.layers[0].len = n;
        c.layers[1].conv = (0..6).map(|i| val(i) * 0.5).collect();
        c.layers[1].state = (0..8).map(|i| val(i) * 2.0).collect();
        c.layers[1].len = n;
        c
    }

    fn tokens(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| i * 7 + 3).collect()
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("weaver-kvtier-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn same(a: &KvCache, b: &KvCache) {
        assert_eq!(a.layers.len(), b.layers.len());
        for (i, (x, y)) in a.layers.iter().zip(&b.layers).enumerate() {
            assert_eq!(x.k, y.k, "layer {i} k");
            assert_eq!(x.v, y.v, "layer {i} v");
            assert_eq!(x.pe, y.pe, "layer {i} pe");
            assert_eq!(x.conv, y.conv, "layer {i} conv");
            assert_eq!(x.state, y.state, "layer {i} state");
        }
    }

    #[test]
    fn ram_tier_hands_back_the_same_cache() {
        let dir = tmp("ram");
        let mut t = KvTier::open(&dir, shape(), 64 << 20, 0, 8).unwrap();
        let want = cache(5);
        assert_eq!(t.put("chat", want.clone(), tokens(5)).unwrap(), Tier::Ram);
        assert_eq!(t.tier_of("chat"), Some(Tier::Ram));
        let (got, toks, tier) = t.take("chat").unwrap().expect("resident");
        assert_eq!(tier, Tier::Ram);
        assert_eq!(toks, tokens(5));
        same(&got, &want);
        assert!(t.take("chat").unwrap().is_none(), "take removes the record");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssd_tier_roundtrips_and_survives_a_reopen() {
        let dir = tmp("ssd");
        let want = cache(7);
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            assert_eq!(t.put("chat", want.clone(), tokens(7)).unwrap(), Tier::Ssd);
            assert!(dir.join("chat.kv").exists(), "budget zero must reach the disk");
            assert_eq!(t.stats().demoted_ssd, 1);
        }
        // A new process sees the directory, not the old object.
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("chat"), Some(Tier::Ssd));
        assert_eq!(t.tokens("chat"), Some(tokens(7).as_slice()));
        let (got, toks, tier) = t.take("chat").unwrap().expect("on disk");
        assert_eq!(tier, Tier::Ssd);
        assert_eq!(toks, tokens(7));
        same(&got, &want);
        // `take` renames the record aside rather than deleting it: the bytes
        // stay on disk until the caller puts the record back, so an
        // interrupted take is recoverable instead of losing the conversation.
        assert!(!dir.join("chat.kv").exists(), "the live name is free while held");
        assert!(dir.join("chat.kv.held").exists(), "the bytes are still on disk");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vram_tier_roundtrips_exactly() {
        if !gpu::init() {
            eprintln!("no CUDA device; skipping");
            return;
        }
        let dir = tmp("vram");
        let mut t = KvTier::open(&dir, shape(), 0, 64 << 20, 8).unwrap();
        let want = cache(9);
        assert_eq!(t.put("chat", want.clone(), tokens(9)).unwrap(), Tier::Vram);
        assert_eq!(t.stats().demoted_vram, 1);
        let (got, toks, tier) = t.take("chat").unwrap().expect("in vram");
        assert_eq!(tier, Tier::Vram);
        assert_eq!(toks, tokens(9));
        same(&got, &want);
        assert_eq!(t.stats().vram_hits, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_from_another_shape_is_refused() {
        let dir = tmp("shape");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(3), tokens(3)).unwrap();
        }
        let mut other = shape();
        other.hash = 0xDEAD_BEEF;
        let t = KvTier::open(&dir, other, 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("chat"), None, "mismatched record must not be registered");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_truncated_record_is_skipped_not_registered() {
        let dir = tmp("truncated");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(4), tokens(4)).unwrap();
        }
        let p = dir.join("chat.kv");
        let bytes = fs::read(&p).unwrap();
        fs::write(&p, &bytes[..bytes.len() - 7]).unwrap();
        // The header is intact and only the payload is short, which is exactly
        // what a write killed part-way leaves behind. A header-only check would
        // register this as a valid record and the corruption would surface
        // later, as a failed read of a file that had already been taken.
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("chat"), None, "a truncated record must not be registered");
        assert!(t.take("chat").unwrap().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_that_goes_bad_after_open_errors_instead_of_panicking() {
        let dir = tmp("corrupt");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(4), tokens(4)).unwrap();
        }
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        // Corrupted after the tier registered it: the read must be an error,
        // not a panic, and the caller must be able to carry on.
        fs::write(dir.join("chat.kv"), b"not a kv record at all").unwrap();
        assert!(t.take("chat").is_err(), "a corrupt record must be an error");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_interrupted_by_a_take_is_recovered_on_reopen() {
        let dir = tmp("interrupted");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(6), tokens(6)).unwrap();
            // Take it and never put it back: the process died here.
            let (got, toks, _) = t.take("chat").unwrap().expect("on disk");
            same(&got, &cache(6));
            assert_eq!(toks, tokens(6));
        }
        // The conversation is still on disk and comes back.
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("chat"), Some(Tier::Ssd), "an interrupted take must not lose the record");
        let (got, toks, _) = t.take("chat").unwrap().expect("recovered");
        same(&got, &cache(6));
        assert_eq!(toks, tokens(6));
        let _ = fs::remove_dir_all(&dir);
    }

    /// The on-disk state a crash between `take` and `put` leaves, built by
    /// hand: no live file, only the held copy. It must be registered on open
    /// (this is what a rename made during the `read_dir` scan could miss).
    #[test]
    fn a_lone_held_copy_is_restored_and_registered() {
        let dir = tmp("lone-held");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("a", cache(3), tokens(3)).unwrap();
            t.put("b", cache(5), tokens(5)).unwrap();
        }
        fs::rename(dir.join("b.kv"), dir.join("b.kv.held")).unwrap();
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("a"), Some(Tier::Ssd));
        assert_eq!(t.tier_of("b"), Some(Tier::Ssd), "the held copy must be registered");
        assert!(dir.join("b.kv").exists() && !dir.join("b.kv.held").exists());
        let (got, toks, _) = t.take("b").unwrap().expect("restored");
        same(&got, &cache(5));
        assert_eq!(toks, tokens(5));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A crash after the newer version's rename but before the held copy was
    /// removed: the live file is the newer one and must win.
    #[test]
    fn a_live_record_wins_over_a_stale_held_copy() {
        let dir = tmp("live-wins");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(3), tokens(3)).unwrap();
        }
        let old = fs::read(dir.join("chat.kv")).unwrap();
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(6), tokens(6)).unwrap();
        }
        fs::write(dir.join("chat.kv.held"), &old).unwrap();
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert!(!dir.join("chat.kv.held").exists(), "the stale held copy is removed");
        assert_eq!(t.tokens("chat"), Some(tokens(6).as_slice()));
        let (got, _, _) = t.take("chat").unwrap().expect("live");
        same(&got, &cache(6));
        let _ = fs::remove_dir_all(&dir);
    }

    /// take, then put back into RAM (which does not survive the process),
    /// then die: the durable copy from before the take must still be there.
    #[test]
    fn a_put_into_ram_keeps_the_durable_copy_until_it_is_replaced_on_disk() {
        let dir = tmp("put-ram");
        let big = 64 << 20;
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(4), tokens(4)).unwrap();
        }
        {
            let mut t = KvTier::open(&dir, shape(), big, 0, 8).unwrap();
            let (c, toks, _) = t.take("chat").unwrap().expect("on disk");
            assert_eq!(t.put("chat", c, toks).unwrap(), Tier::Ram);
            assert!(dir.join("chat.kv.held").exists(), "the only durable copy is kept");
        }
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("chat"), Some(Tier::Ssd), "the record survived the crash");
        // Once a newer version reaches the disk, the held copy is retired.
        let (_, toks, _) = t.take("chat").unwrap().expect("recovered");
        assert_eq!(toks, tokens(4));
        assert_eq!(t.put("chat", cache(7), tokens(7)).unwrap(), Tier::Ssd);
        assert!(dir.join("chat.kv").exists());
        assert!(!dir.join("chat.kv.held").exists(), "superseded by a durable version");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Overwriting a record that is on the disk with a version that lands in
    /// RAM must not delete the disk copy before the new one is durable.
    #[test]
    fn overwriting_an_ssd_record_keeps_it_until_the_new_one_is_durable() {
        let dir = tmp("overwrite");
        let one = blob_bytes(&cache(4), 4);
        {
            let mut t = KvTier::open(&dir, shape(), one, 0, 8).unwrap();
            t.put("chat", cache(4), tokens(4)).unwrap();
            t.put("other", cache(4), tokens(4)).unwrap(); // pushes "chat" to disk
            assert_eq!(t.tier_of("chat"), Some(Tier::Ssd));
            t.put("chat", cache(2), tokens(2)).unwrap(); // the new version is in RAM
            assert_eq!(t.tier_of("chat"), Some(Tier::Ram));
        }
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tokens("chat"), Some(tokens(4).as_slice()), "the durable version survives");
        let (got, _, _) = t.take("chat").unwrap().expect("recovered");
        same(&got, &cache(4));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Eviction past `max_records` is deliberate: it must not leave a held
    /// copy behind to resurrect the record on the next open.
    #[test]
    fn eviction_drops_the_held_copy_too() {
        let dir = tmp("evict-held");
        let big = 64 << 20;
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("old", cache(3), tokens(3)).unwrap();
        }
        {
            let mut t = KvTier::open(&dir, shape(), big, 0, 1).unwrap();
            let (c, toks, _) = t.take("old").unwrap().expect("on disk");
            t.put("old", c, toks).unwrap();
            t.put("new", cache(2), tokens(2)).unwrap(); // evicts "old"
            assert_eq!(t.tier_of("old"), None);
            assert!(!dir.join("old.kv.held").exists());
        }
        let t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert_eq!(t.tier_of("old"), None, "an evicted record stays evicted");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stale_temporary_is_removed_and_never_read_as_a_record() {
        let dir = tmp("stale-tmp");
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("chat", cache(4), tokens(4)).unwrap();
        }
        // A write that was killed before its rename leaves this behind.
        let mut junk = fs::read(dir.join("chat.kv")).unwrap();
        junk.truncate(junk.len() / 2);
        fs::write(dir.join("chat.kv.tmp"), &junk).unwrap();
        let t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        assert!(!dir.join("chat.kv.tmp").exists(), "a stale temporary must be cleaned up");
        assert_eq!(t.tier_of("chat"), Some(Tier::Ssd), "the real record is untouched");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_ids_cannot_escape_the_directory() {
        let dir = tmp("ids");
        let mut t = KvTier::open(&dir, shape(), 1 << 20, 0, 8).unwrap();
        for bad in ["", "..", "../x", "a/b", "a\\b"] {
            assert!(t.put(bad, cache(2), tokens(2)).is_err(), "{bad:?} accepted");
        }
        assert!(t.put("ok-1.x", cache(2), tokens(2)).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_oldest_record_is_the_one_demoted() {
        let dir = tmp("lru");
        // Room for one record of 4 tokens only.
        let one = blob_bytes(&cache(4), 4);
        let mut t = KvTier::open(&dir, shape(), one, 0, 8).unwrap();
        t.put("old", cache(4), tokens(4)).unwrap();
        t.put("new", cache(4), tokens(4)).unwrap();
        assert_eq!(t.tier_of("new"), Some(Tier::Ram));
        assert_eq!(t.tier_of("old"), Some(Tier::Ssd));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A narrow record has to come back narrow.
    ///
    /// The width is in the header — the version *is* the width — so a record
    /// written by a narrow cache is read back by a narrow cache, and the
    /// values are the ones that were rounded on the way in.
    #[test]
    fn a_narrow_record_round_trips_through_the_disk() {
        let dir = tmp("narrow");
        let want = narrow_cache(7, KvWidth::F16);
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            assert_eq!(t.put("chat", want.clone(), tokens(7)).unwrap(), Tier::Ssd);
        }
        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        let (got, toks, tier) = t.take("chat").unwrap().expect("on disk");
        assert_eq!(tier, Tier::Ssd);
        assert_eq!(toks, tokens(7));
        assert_eq!(got.width(), KvWidth::F16);
        assert_eq!(got.layers[0].k.width(), KvWidth::F16);
        same(&got, &want);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A narrow record is half the *keys and values* on the disk, and the
    /// byte count the budget is measured in has to say so.
    ///
    /// The header does not halve — it is the same header either way — and
    /// neither does the recurrent state, which is `f32` at every width because
    /// it does not grow with the context.
    #[test]
    fn a_narrow_record_is_half_the_bytes_on_the_disk() {
        let dir = tmp("narrow-bytes");
        let wide = cache(7);
        let narrow = narrow_cache(7, KvWidth::F16);
        let kv_bytes = (7 * 4 * 2 * 4) as u64; // the keys and the values, as f32
        assert_eq!(
            payload_bytes(&wide) - payload_bytes(&narrow),
            kv_bytes / 2,
            "the keys and the values halve; the state does not"
        );
        {
            let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
            t.put("wide", wide, tokens(7)).unwrap();
            t.put("narrow", narrow, tokens(7)).unwrap();
        }
        let wide_bytes = fs::metadata(dir.join("wide.kv")).unwrap().len() as usize;
        let narrow_bytes = fs::metadata(dir.join("narrow.kv")).unwrap().len() as usize;
        // The difference between the two files is exactly the payload the
        // narrowing saved.
        assert_eq!(
            wide_bytes - narrow_bytes,
            (payload_bytes(&cache(7)) - payload_bytes(&narrow_cache(7, KvWidth::F16))) as usize
        );
        assert!(narrow_bytes < wide_bytes);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A record written before the cache had a width has to keep loading.
    ///
    /// That record is version 1 with every buffer as `f32`, and this writes
    /// one by hand — byte for byte, the way the old code wrote it — and reads
    /// it back. The version is the width, so version 1 is `f32` and nothing
    /// else changes.
    #[test]
    fn a_record_from_before_the_width_existed_still_loads() {
        let dir = tmp("legacy");
        fs::create_dir_all(&dir).unwrap();
        let n = 5usize;
        let val = |i: usize| (i as f32 * 0.25) - 3.0;
        let ks: Vec<f32> = (0..n * 4).map(val).collect();
        let vs: Vec<f32> = (0..n * 4).map(|i| val(i + 1)).collect();
        let conv: Vec<f32> = (0..6).map(|i| val(i) * 0.5).collect();
        let state: Vec<f32> = (0..8).map(|i| val(i) * 2.0).collect();
        let payload = ((ks.len() + vs.len()) * 4 + (conv.len() + state.len()) * 4) as u64;

        let mut f = File::create(dir.join("old.kv")).unwrap();
        f.write_all(&MAGIC).unwrap();
        f.write_all(&VERSION_F32.to_le_bytes()).unwrap();
        f.write_all(&shape().hash.to_le_bytes()).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&(n as u32).to_le_bytes()).unwrap();
        f.write_all(&payload.to_le_bytes()).unwrap();
        for c in [ks.len() as u64, vs.len() as u64, 0u64, 0u64, 0u64] {
            f.write_all(&c.to_le_bytes()).unwrap();
        }
        for c in [0u64, 0u64, 0u64, conv.len() as u64, state.len() as u64] {
            f.write_all(&c.to_le_bytes()).unwrap();
        }
        for t in tokens(n) {
            f.write_all(&t.to_le_bytes()).unwrap();
        }
        for b in [&ks, &vs] {
            for x in b {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        for x in &conv {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
        for x in &state {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
        drop(f);

        let mut t = KvTier::open(&dir, shape(), 0, 0, 8).unwrap();
        let (got, toks, _) = t.take("old").unwrap().expect("on disk");
        assert_eq!(toks, tokens(n));
        assert_eq!(got.width(), KvWidth::F32);
        assert_eq!(got.layers[0].k.as_f32().unwrap(), &ks[..]);
        assert_eq!(got.layers[0].v.as_f32().unwrap(), &vs[..]);
        assert_eq!(got.layers[1].conv, conv);
        assert_eq!(got.layers[1].state, state);
        let _ = fs::remove_dir_all(&dir);
    }
}

