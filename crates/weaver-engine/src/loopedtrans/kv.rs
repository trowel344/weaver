use super::*;

use crate::math::dot;

// ---------------------------------------------------------------------------
// State and small kernels
// ---------------------------------------------------------------------------

/// The depth mixture's running state: one row per sealed block.
#[derive(Clone)]
pub(crate) struct Depth {
    pub(crate) blocks: Vec<Vec<f32>>,
    pub(crate) partial: Vec<f32>,
}

/// Bytes of a packed 4-bit KV row (`kv` values): 18 a 32-value block.
pub(crate) fn kv_q4_row_bytes(kv: usize) -> usize {
    debug_assert!(kv % 32 == 0);
    (kv / 32) * 18
}

/// Bytes of an 8-bit KV row (`kv` values, whole heads of 128): per head 128 int8 values then the
/// 4 f16 scales of its 32-value blocks, 136 bytes.
#[allow(dead_code)]
pub(crate) fn kv_q8_row_bytes(kv: usize) -> usize {
    debug_assert!(kv % 128 == 0);
    (kv / 128) * 136
}

/// Bytes of one device KV row of `kv` values in ring mode `mode` (0 f16, 1 4-bit, 2 8-bit).
pub(crate) fn kv_row_bytes(mode: u8, kv: usize) -> usize {
    match mode {
        1 => kv_q4_row_bytes(kv),
        2 => kv_q8_row_bytes(kv),
        _ => kv * 2,
    }
}

/// Where block `b` of an 8-bit row keeps its 32 int8 values and its f16 scale.
pub(crate) fn kv_q8_at(b: usize) -> (usize, usize) {
    ((b / 4) * 136 + (b % 4) * 32, (b / 4) * 136 + 128 + (b % 4) * 2)
}

/// Pack one KV row into 8-bit blocks: `value = q * d`, `d = max|v| / 127`, `q` in -127..=127, the
/// f16 scale stored per [`kv_q8_at`]. Same numbers on the card.
pub(crate) fn kv_q8_pack(src: &[f32], dst: &mut [u8]) {
    debug_assert!(src.len() % 128 == 0);
    for (b, x) in src.chunks_exact(32).enumerate() {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let (o, so) = kv_q8_at(b);
        for j in 0..32 {
            dst[o + j] = (((x[j] * inv).round() as i32).clamp(-127, 127) as i8) as u8;
        }
        dst[so..so + 2].copy_from_slice(&crate::math::f32_to_f16(d).to_le_bytes());
    }
}

/// [`kv_q8_pack`]'s inverse (tests).
#[cfg(test)]
pub(crate) fn kv_q8_unpack(src: &[u8], dst: &mut [f32]) {
    for (b, x) in dst.chunks_exact_mut(32).enumerate() {
        let (o, so) = kv_q8_at(b);
        let d = crate::math::f16_to_f32(u16::from_le_bytes([src[so], src[so + 1]]));
        for j in 0..32 {
            x[j] = (src[o + j] as i8) as f32 * d;
        }
    }
}

/// Where block `b` of a packed row keeps its 16 nibble bytes and its f16 scale: a
/// head's four blocks form a 72-byte segment of 4 x 16 nibble bytes and then the
/// 4 scales, so the card reads a lane's bytes with aligned 64-bit loads.
pub(crate) fn kv_q4_at(b: usize) -> (usize, usize) {
    ((b / 4) * 72 + (b % 4) * 16, (b / 4) * 72 + 64 + (b % 4) * 2)
}

/// Pack one KV row (a multiple of 128 values) into 4-bit blocks: 16 nibble
/// bytes plus the block's f16 scale, `value = (q - 8) * d`, `d = max|v| / 7`,
/// laid out per [`kv_q4_at`]. Same numbers on the card.
pub(crate) fn kv_q4_pack(src: &[f32], dst: &mut [u8]) {
    debug_assert!(src.len() % 128 == 0);
    for (b, x) in src.chunks_exact(32).enumerate() {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 7.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let q = |v: f32| ((v * inv).round() as i32).clamp(-8, 7) + 8;
        let (o, so) = kv_q4_at(b);
        for j in 0..16 {
            dst[o + j] = (q(x[2 * j]) | (q(x[2 * j + 1]) << 4)) as u8;
        }
        dst[so..so + 2].copy_from_slice(&crate::math::f32_to_f16(d).to_le_bytes());
    }
}

/// [`kv_q4_pack`]'s inverse (tests).
#[cfg(test)]
pub(crate) fn kv_q4_unpack(src: &[u8], dst: &mut [f32]) {
    for (b, x) in dst.chunks_exact_mut(32).enumerate() {
        let (o, so) = kv_q4_at(b);
        let d = crate::math::f16_to_f32(u16::from_le_bytes([src[so], src[so + 1]]));
        for j in 0..16 {
            x[2 * j] = ((src[o + j] & 15) as f32 - 8.0) * d;
            x[2 * j + 1] = ((src[o + j] >> 4) as f32 - 8.0) * d;
        }
    }
}

pub struct AppState {
    pub(crate) cap: usize,
    pub(crate) pushed: usize,
    /// K and V rings on the card (0 = none); decided once, at first use.
    pub(crate) dev_k: u64,
    pub(crate) dev_v: u64,
    pub(crate) dev_tried: bool,
    /// Host KV rounded to f16, as the card stores it (for like-for-like checks).
    pub(crate) f16: bool,
    /// The card's ring format: 0 f16, 1 4-bit packed, 2 8-bit packed.
    pub(crate) kvq: u8,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) k_hist: Vec<f32>,
    pub(crate) v_hist: Vec<f32>,
    pub(crate) attn_hist: Vec<f32>,
    pub(crate) mlp_hist: Vec<f32>,
}

impl AppState {
    /// Append the next position's K and V. Rows live at `position % cap`, so a
    /// local layer's cache is a ring of its window.
    pub(crate) fn push(&mut self, k: &[f32], v: &[f32], kv: usize) {
        if self.f16 {
            let r = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| crate::math::f16_to_f32(crate::math::f32_to_f16(v))).collect() };
            let (k, v) = (r(k), r(v));
            return self.push_exact(&k, &v, kv);
        }
        self.push_exact(k, v, kv)
    }

    fn push_exact(&mut self, k: &[f32], v: &[f32], kv: usize) {
        if self.k.len() / kv < self.cap {
            self.k.extend_from_slice(k);
            self.v.extend_from_slice(v);
        } else {
            let slot = self.pushed % self.cap;
            self.k[slot * kv..(slot + 1) * kv].copy_from_slice(k);
            self.v[slot * kv..(slot + 1) * kv].copy_from_slice(v);
        }
        self.pushed += 1;
    }

    /// Whether this application's KV lives on the card, allocating it on
    /// first use. Refused once means host for the life of the state.
    pub(crate) fn device(&mut self, kv: usize) -> bool {
        if !self.dev_tried {
            self.dev_tried = true;
            if self.pushed == 0 {
                let bytes = self.cap * kv_row_bytes(self.kvq, kv);
                let k = crate::gpu::alloc(bytes);
                let v = crate::gpu::alloc(bytes);
                match (k, v) {
                    (Some(k), Some(v)) => {
                        self.dev_k = k;
                        self.dev_v = v;
                    }
                    (k, v) => {
                        k.map(crate::gpu::free_ptr);
                        v.map(crate::gpu::free_ptr);
                    }
                }
            }
        }
        self.dev_k != 0
    }

    /// Append `n` rows to the device rings, split at the wrap.
    pub(crate) fn push_device(&mut self, k: &[f32], v: &[f32], kv: usize, n: usize) -> bool {
        let (kb, vb, row) = if self.kvq != 0 {
            let row = kv_row_bytes(self.kvq, kv);
            let pack = if self.kvq == 2 { kv_q8_pack } else { kv_q4_pack };
            let (mut kb, mut vb) = (vec![0u8; n * row], vec![0u8; n * row]);
            for i in 0..n {
                pack(&k[i * kv..(i + 1) * kv], &mut kb[i * row..(i + 1) * row]);
                pack(&v[i * kv..(i + 1) * kv], &mut vb[i * row..(i + 1) * row]);
            }
            (kb, vb, row)
        } else {
            let enc = |x: &[f32]| x.iter().flat_map(|&v| crate::math::f32_to_f16(v).to_le_bytes()).collect::<Vec<u8>>();
            (enc(k), enc(v), kv * 2)
        };
        let mut t = 0;
        while t < n {
            let slot = (self.pushed + t) % self.cap;
            let run = (self.cap - slot).min(n - t);
            let off = (slot * row) as u64;
            if !crate::gpu::loop_kv_put(self.dev_k + off, &kb[t * row..(t + run) * row]) || !crate::gpu::loop_kv_put(self.dev_v + off, &vb[t * row..(t + run) * row]) {
                return false;
            }
            t += run;
        }
        self.pushed += n;
        true
    }

    /// Rows held.
    pub(crate) fn len(&self, kv: usize) -> usize {
        self.k.len() / kv
    }

    /// Start of absolute position `p`'s row.
    pub(crate) fn row(&self, p: usize, kv: usize) -> usize {
        (p % self.cap) * kv
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        crate::gpu::free_ptr(self.dev_k);
        crate::gpu::free_ptr(self.dev_v);
    }
}

pub struct LoopState {
    pub(crate) pos: usize,
    pub(crate) apps: Vec<AppState>,
    pub(crate) ctx: usize,
    /// The convolution histories on the card, per application, for the
    /// device-resident decode step (see `devstep`). Empty until it first runs.
    pub(crate) dev: Vec<DevHist>,
}

/// One application's four convolution histories on the card (attention, MoE,
/// K, V; the host's `*_hist` vectors back to back). When `on_dev` the card's
/// copy is current and the host vectors are stale.
#[derive(Clone, Copy, Default)]
pub(crate) struct DevHist {
    pub(crate) ptr: u64,
    pub(crate) on_dev: bool,
}

impl Drop for LoopState {
    fn drop(&mut self) {
        for h in &self.dev {
            crate::gpu::free_ptr(h.ptr);
        }
    }
}

/// A full copy of a [`LoopState`] at one position, for reusing a decoded
/// system prefix across conversations (see `LoopState::snapshot`).
pub(crate) struct LoopSnapshot {
    pos: usize,
    apps: Vec<AppSnapshot>,
}

struct AppSnapshot {
    pushed: usize,
    kvq: u8,
    f16: bool,
    /// Encoded rows, when the application's KV lives on the card.
    k: Vec<u8>,
    v: Vec<u8>,
    /// The host vectors, when it does not.
    host: Option<(Vec<f32>, Vec<f32>)>,
    hists: [Vec<f32>; 4],
}

impl LoopState {
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Copy the whole state. Unlike a self-speculation rewind point, this
    /// copies the KV rows, so it can be restored after later tokens have
    /// overwritten the rings. A conversation's system turn can therefore be
    /// decoded once and reused by the next conversation with that prefix.
    /// `conv_width` is the model's short-convolution width, which recovers
    /// each application's KV row width from its history.
    pub(crate) fn snapshot(&mut self, conv_width: usize) -> Result<LoopSnapshot, String> {
        if conv_width < 2 {
            return Err("bad convolution width".into());
        }
        let mut apps = Vec::with_capacity(self.apps.len());
        for a in &self.apps {
            let kv = a.k_hist.len() / (conv_width - 1);
            let rows = a.pushed.min(a.cap);
            let (k, v, host) = if a.dev_k != 0 {
                let row = kv_row_bytes(a.kvq, kv);
                let mut k = vec![0u8; rows * row];
                let mut v = vec![0u8; rows * row];
                if rows > 0
                    && (!crate::gpu::copy_out(&mut k, a.dev_k)
                        || !crate::gpu::copy_out(&mut v, a.dev_v))
                {
                    return Err("state copy: GPU read failed".into());
                }
                (k, v, None)
            } else {
                (Vec::new(), Vec::new(), Some((a.k.clone(), a.v.clone())))
            };
            apps.push(AppSnapshot {
                pushed: a.pushed,
                kvq: a.kvq,
                f16: a.f16,
                k,
                v,
                host,
                hists: [
                    a.k_hist.clone(),
                    a.v_hist.clone(),
                    a.attn_hist.clone(),
                    a.mlp_hist.clone(),
                ],
            });
        }
        Ok(LoopSnapshot {
            pos: self.pos,
            apps,
        })
    }

    /// Put a [`snapshot`](Self::snapshot) back. The state must have the same
    /// applications and KV encoding; false if it does not.
    pub(crate) fn restore(&mut self, s: &LoopSnapshot) -> bool {
        if s.apps.len() != self.apps.len() {
            return false;
        }
        for (a, p) in self.apps.iter_mut().zip(&s.apps) {
            if a.kvq != p.kvq || a.f16 != p.f16 {
                return false;
            }
            // A snapshot from another checkpoint can have differently wide
            // convolution histories or KV rows; refuse it rather than let the
            // fixed-width copies below panic or overrun the device ring.
            let hist = [&a.k_hist, &a.v_hist, &a.attn_hist, &a.mlp_hist];
            if p.hists.iter().zip(hist).any(|(x, y)| x.len() != y.len()) {
                return false;
            }
            let kv = a.k_hist.len() / 3;
            let rows = p.pushed.min(a.cap);
            if !p.k.is_empty() {
                if kv == 0 || p.k.len() != rows * kv_row_bytes(p.kvq, kv) || p.v.len() != p.k.len() {
                    return false;
                }
                // A fresh state has no rings yet. Allocate them before
                // `pushed` claims rows are there (`device` only allocates an
                // empty ring), then copy the snapshot in. If the card cannot
                // hold the ring, the caller falls back to a prefill.
                if a.dev_k == 0 {
                    a.device(kv);
                }
                if a.dev_k == 0 {
                    return false;
                }
                if !crate::gpu::copy_in(a.dev_k, &p.k) || !crate::gpu::copy_in(a.dev_v, &p.v) {
                    return false;
                }
            } else if let Some((k, v)) = &p.host {
                // A device state cannot take a host-backed snapshot: its rings
                // would stay empty while `pushed` said otherwise.
                if a.dev_k != 0 {
                    return false;
                }
                a.k = k.clone();
                a.v = v.clone();
            } else {
                return false;
            }
            a.pushed = p.pushed;
            a.k_hist.copy_from_slice(&p.hists[0]);
            a.v_hist.copy_from_slice(&p.hists[1]);
            a.attn_hist.copy_from_slice(&p.hists[2]);
            a.mlp_hist.copy_from_slice(&p.hists[3]);
        }
        self.pos = s.pos;
        // The card's copies of the convolution histories are stale now; the
        // next device step re-uploads them.
        for h in self.dev.iter_mut() {
            h.on_dev = false;
        }
        true
    }

}

impl LoopSnapshot {
    /// Write this snapshot for reuse after a restart, tagged with `sig` (the
    /// checkpoint it belongs to) and the exact `ids` it covers. Written to a
    /// sibling `.tmp` and renamed, so an interrupted write cannot corrupt the
    /// previous snapshot.
    pub(crate) fn save(&self, path: &std::path::Path, sig: u64, ids: &[u32]) -> std::io::Result<()> {
        use std::io::Write;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("tmp");
        let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        w.write_all(b"WSYS")?;
        w.write_all(&1u32.to_le_bytes())?;
        w.write_all(&sig.to_le_bytes())?;
        w.write_all(&(ids.len() as u32).to_le_bytes())?;
        for id in ids {
            w.write_all(&id.to_le_bytes())?;
        }
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.apps.len() as u32).to_le_bytes())?;
        for a in &self.apps {
            w.write_all(&(a.pushed as u64).to_le_bytes())?;
            w.write_all(&[a.kvq, a.f16 as u8, a.host.is_some() as u8])?;
            w.write_all(&(a.k.len() as u64).to_le_bytes())?;
            w.write_all(&a.k)?;
            w.write_all(&(a.v.len() as u64).to_le_bytes())?;
            w.write_all(&a.v)?;
            for h in &a.hists {
                w.write_all(&(h.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, h)?;
            }
            if let Some((k, v)) = &a.host {
                w.write_all(&(k.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, k)?;
                w.write_all(&(v.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, v)?;
            }
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)
    }

    /// [`save`](Self::save)'s inverse. `Ok(None)` when the file is absent or
    /// belongs to another checkpoint or another prompt; a corrupt file is an
    /// error the caller can ignore and re-prefill past.
    pub(crate) fn load(path: &std::path::Path, sig: u64, ids: &[u32]) -> std::io::Result<Option<LoopSnapshot>> {
        use std::io::Read;
        let f = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut r = std::io::BufReader::with_capacity(1 << 20, f);
        let dbg = std::env::var_os("WEAVER_SERVE_STATS").is_some();
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"WSYS" {
            if dbg {
                eprintln!("  ink: cache magic {magic:?}");
            }
            return Ok(None);
        }
        let ver = rd_u32(&mut r)?;
        if ver != 1 {
            if dbg {
                eprintln!("  ink: cache version {ver}");
            }
            return Ok(None);
        }
        let stored = rd_u64(&mut r)?;
        if stored != sig {
            if dbg {
                eprintln!("  ink: cache sig {stored:016x} != {sig:016x}");
            }
            return Ok(None);
        }
        let n = rd_u32(&mut r)? as usize;
        if n != ids.len() || n > (1 << 20) {
            if std::env::var_os("WEAVER_SERVE_STATS").is_some() {
                eprintln!("  ink: cached prefix has {n} tokens, this prompt's is {}", ids.len());
            }
            return Ok(None);
        }
        for (i, &want) in ids.iter().enumerate() {
            let got = rd_u32(&mut r)?;
            if got != want {
                if std::env::var_os("WEAVER_SERVE_STATS").is_some() {
                    eprintln!("  ink: cached prefix differs at token {i}: stored {got}, prompt has {want}");
                }
                return Ok(None);
            }
        }
        let pos = rd_u64(&mut r)? as usize;
        let na = rd_u32(&mut r)? as usize;
        if na == 0 || na > 1024 {
            return Ok(None);
        }
        let mut apps = Vec::with_capacity(na);
        for _ in 0..na {
            let pushed = rd_u64(&mut r)? as usize;
            let mut h = [0u8; 3];
            r.read_exact(&mut h)?;
            let (kvq, f16, host) = (h[0], h[1] != 0, h[2] != 0);
            let klen = rd_u64(&mut r)? as usize;
            if klen > (4 << 30) {
                return Ok(None);
            }
            let mut k = vec![0u8; klen];
            r.read_exact(&mut k)?;
            let vlen = rd_u64(&mut r)? as usize;
            if vlen > (4 << 30) {
                return Ok(None);
            }
            let mut v = vec![0u8; vlen];
            r.read_exact(&mut v)?;
            let mut hists = Vec::with_capacity(4);
            for _ in 0..4 {
                let n = rd_u32(&mut r)? as usize;
                hists.push(read_f32s(&mut r, n)?);
            }
            let host = if host {
                let kn = rd_u32(&mut r)? as usize;
                let k = read_f32s(&mut r, kn)?;
                let vn = rd_u32(&mut r)? as usize;
                let v = read_f32s(&mut r, vn)?;
                Some((k, v))
            } else {
                None
            };
            apps.push(AppSnapshot { pushed, kvq, f16, k, v, host, hists: hists.try_into().expect("four histories") });
        }
        Ok(Some(LoopSnapshot { pos, apps }))
    }
}

impl LoopState {
    /// Bytes of KV and convolution history held.
    pub fn bytes(&self) -> usize {
        self.apps
            .iter()
            .map(|a| {
                let kv = a.k_hist.len() / 3;
                let row = kv_row_bytes(a.kvq, kv);
                let dev = if a.dev_k != 0 { 2 * a.pushed.min(a.cap) * row } else { 0 };
                dev + 4 * (a.k.len() + a.v.len() + a.k_hist.len() + a.v_hist.len() + a.attn_hist.len() + a.mlp_hist.len())
            })
            .sum()
    }
}

fn rd_u32(r: &mut impl std::io::Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64(r: &mut impl std::io::Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// The engine's state arrays are native little-endian f32 (x86-64, aarch64).
fn write_f32s(w: &mut impl std::io::Write, v: &[f32]) -> std::io::Result<()> {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    w.write_all(b)
}

fn read_f32s(r: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut v = vec![0.0f32; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(b)?;
    Ok(v)
}

/// `x / rms(x) * w`, with the reference's epsilon placement.
pub(crate) fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

/// `f(row index, row out)` over `out`'s rows of `width`, split over cores
/// when there are enough rows to pay for the threads.
pub(crate) fn par_rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], width: usize, f: F) {
    let n = out.len() / width.max(1);
    let nt = cores().min(n / 16).max(1);
    if nt == 1 {
        for (t, o) in out.chunks_mut(width).enumerate() {
            f(t, o);
        }
        return;
    }
    let per = n.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(per * width).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, o) in part.chunks_mut(width).enumerate() {
                    f(ci * per + k, o);
                }
            });
        }
    });
}

pub(crate) fn rms_rows(x: &[f32], w: Option<&[f32]>, eps: f32, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    par_rows(&mut out, d, |t, o| o.copy_from_slice(&rms(&x[t * d..(t + 1) * d], w, eps)));
    out
}

/// [`mix`] for `n` rows; each returned buffer is `n x d`.
pub(crate) fn mix_rows(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32], nq: usize, normalize_values: bool, n: usize, d: usize) -> Vec<Vec<f32>> {
    // Rows are independent: mix all nq queries per row into one interleaved
    // buffer in parallel, then split it per query.
    let mut joint = vec![0.0f32; n * nq * d];
    par_rows(&mut joint, nq * d, |t, o| {
        let srcs: Vec<&[f32]> = blocks.iter().map(|b| &b[t * d..(t + 1) * d]).chain(std::iter::once(&partial[t * d..(t + 1) * d])).collect();
        for (k, m) in mix_sources(&srcs, queries, nq, normalize_values).into_iter().enumerate() {
            o[k * d..(k + 1) * d].copy_from_slice(&m);
        }
    });
    let mut outs = vec![Vec::with_capacity(n * d); nq];
    for t in 0..n {
        for (k, out) in outs.iter_mut().enumerate() {
            out.extend_from_slice(&joint[(t * nq + k) * d..(t * nq + k + 1) * d]);
        }
    }
    outs
}

/// Clip a head vector to L2 norm `thr` (after an optional per-channel scale),
/// then multiply by `tau`.
pub(crate) fn l2clip(x: &mut [f32], scale: Option<&[f32]>, thr: f32, tau: f32) {
    if let Some(s) = scale {
        for (v, s) in x.iter_mut().zip(s) {
            *v *= s;
        }
    }
    let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (thr / (n + 1e-6)).min(1.0) * tau;
    for v in x.iter_mut() {
        *v *= f;
    }
}

/// The depth mixture: for each of `nq` queries, a softmax over the sources
/// (blocks, then the partial) of `normed · q / sqrt(D)`, applied to the
/// normalised (or raw) sources.
pub(crate) fn mix(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32], nq: usize, normalize_values: bool) -> Vec<Vec<f32>> {
    let sources: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).chain(std::iter::once(partial)).collect();
    mix_sources(&sources, queries, nq, normalize_values)
}

/// [`mix`] over borrowed sources (blocks, then the partial), no copies.
fn mix_sources(sources: &[&[f32]], queries: &[f32], nq: usize, normalize_values: bool) -> Vec<Vec<f32>> {
    let d = sources[sources.len() - 1].len();
    let normed: Vec<Vec<f32>> = sources.iter().map(|s| rms(s, None, 1e-6)).collect();
    let inv = (d as f32).powf(-0.5);
    (0..nq)
        .map(|qi| {
            let q = &queries[qi * d..(qi + 1) * d];
            let mut w: Vec<f32> = normed.iter().map(|n| dot(n, q) * inv).collect();
            crate::math::softmax_inplace(&mut w);
            let mut out = vec![0.0f32; d];
            for (k, wk) in w.iter().enumerate() {
                let src: &[f32] = if normalize_values { &normed[k] } else { sources[k] };
                for (o, s) in out.iter_mut().zip(src) {
                    *o += wk * s;
                }
            }
            out
        })
        .collect()
}
