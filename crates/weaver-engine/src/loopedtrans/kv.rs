

// ---------------------------------------------------------------------------
// State and small kernels
// ---------------------------------------------------------------------------

pub(crate) use crate::blocks::depth::{mix, mix_rows, Depth};
pub(crate) use crate::math::{par_rows, rms, rms_rows};
pub(crate) use crate::blocks::relattn::l2clip;

pub(crate) use crate::attn::ring::{kv_row_bytes, KvRing, RingRows};
#[cfg(test)]
pub(crate) use crate::attn::ring::{kv_q4_pack, kv_q4_row_bytes, kv_q4_unpack, kv_q8_pack, kv_q8_unpack};

/// One layer application's state: its KV ring and its four convolution histories.
pub struct AppState {
    pub(crate) ring: KvRing,
    pub(crate) k_hist: Vec<f32>,
    pub(crate) v_hist: Vec<f32>,
    pub(crate) attn_hist: Vec<f32>,
    pub(crate) mlp_hist: Vec<f32>,
}

impl std::ops::Deref for AppState {
    type Target = KvRing;
    fn deref(&self) -> &KvRing {
        &self.ring
    }
}

impl std::ops::DerefMut for AppState {
    fn deref_mut(&mut self) -> &mut KvRing {
        &mut self.ring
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
    pub(crate) pos: usize,
    pub(crate) apps: Vec<AppSnapshot>,
}

pub(crate) struct AppSnapshot {
    pub(crate) ring: RingRows,
    /// K, V, attention output, MoE output.
    pub(crate) hists: [Vec<f32>; 4],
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
            apps.push(AppSnapshot {
                ring: a.ring.save(kv)?,
                hists: [a.k_hist.clone(), a.v_hist.clone(), a.attn_hist.clone(), a.mlp_hist.clone()],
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
            // A snapshot from another checkpoint can have differently wide
            // convolution histories or KV rows; refuse it rather than let the
            // fixed-width copies below panic or overrun the device ring.
            let hist = [&a.k_hist, &a.v_hist, &a.attn_hist, &a.mlp_hist];
            if p.hists.iter().zip(hist).any(|(x, y)| x.len() != y.len()) {
                return false;
            }
            let kv = a.k_hist.len() / 3;
            if !a.ring.load(&p.ring, kv) {
                return false;
            }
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
            let r = &a.ring;
            w.write_all(&(r.pushed as u64).to_le_bytes())?;
            w.write_all(&[r.kvq, r.f16 as u8, r.host.is_some() as u8])?;
            w.write_all(&(r.k.len() as u64).to_le_bytes())?;
            w.write_all(&r.k)?;
            w.write_all(&(r.v.len() as u64).to_le_bytes())?;
            w.write_all(&r.v)?;
            for h in &a.hists {
                w.write_all(&(h.len() as u32).to_le_bytes())?;
                write_f32s(&mut w, h)?;
            }
            if let Some((k, v)) = &a.ring.host {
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
            apps.push(AppSnapshot { ring: RingRows { pushed, kvq, f16, k, v, host }, hists: hists.try_into().expect("four histories") });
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
                a.ring.bytes(kv) + 4 * (a.k_hist.len() + a.v_hist.len() + a.attn_hist.len() + a.mlp_hist.len())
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

