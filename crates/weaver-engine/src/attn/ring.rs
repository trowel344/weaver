//! The KV ring: one attention layer's keys and values, on the card when it fits.
//!
//! Rows live at `position % cap`, so a sliding-window layer's ring holds just its
//! window and a full layer's ring holds the context. On the card a ring is stored
//! f16, or packed to 8 or 4 bits per value in blocks of 32 with an f16 scale,
//! laid out so the streaming decode kernel (`loop_attn_dec_kernel`) reads a
//! lane's bytes with aligned 64-bit loads. When the card refuses the
//! allocation the ring stays on the host as f32 (optionally rounded to f16, for
//! like-for-like checks against the card).
//!
//! The ring is a block of the shared executor's KV manager; Inkling's
//! applications each own one.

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

/// One layer application's K and V ring.
pub struct KvRing {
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
    /// Values per row.
    pub(crate) width: usize,
}

/// A ring's rows copied out ([`KvRing::save`]), for a state snapshot.
pub(crate) struct RingRows {
    pub(crate) pushed: usize,
    pub(crate) kvq: u8,
    pub(crate) f16: bool,
    /// Encoded rows, when the ring lives on the card.
    pub(crate) k: Vec<u8>,
    pub(crate) v: Vec<u8>,
    /// The host vectors, when it does not.
    pub(crate) host: Option<(Vec<f32>, Vec<f32>)>,
}

impl std::fmt::Debug for KvRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvRing").field("cap", &self.cap).field("pushed", &self.pushed).field("kvq", &self.kvq).field("on_card", &(self.dev_k != 0)).finish()
    }
}

/// A copy of the rows: a card ring gets its own card rings (or, when the card
/// cannot hold a second copy, the copy keeps none and holds no rows).
impl Clone for KvRing {
    fn clone(&self) -> KvRing {
        let mut c = KvRing { dev_k: 0, dev_v: 0, dev_tried: false, k: self.k.clone(), v: self.v.clone(), ..*self };
        if self.dev_k != 0 {
            let kv = self.row_width();
            match self.save(kv) {
                Ok(rows) if c.load(&rows, kv) => {}
                _ => c.pushed = 0,
            }
        }
        c
    }
}

impl KvRing {
    /// Forget every row (the ring and its card copy are kept).
    pub(crate) fn clear(&mut self) {
        self.pushed = 0;
        self.k.clear();
        self.v.clear();
    }

    /// Values per row, as fixed when the ring was made.
    fn row_width(&self) -> usize {
        self.width
    }

    /// An empty ring of `cap` rows of `kv` values, stored on the card as `kvq`.
    pub(crate) fn new(cap: usize, kv: usize, kvq: u8, f16: bool) -> KvRing {
        KvRing {
            cap,
            pushed: 0,
            dev_k: 0,
            dev_v: 0,
            dev_tried: false,
            f16,
            kvq,
            k: Vec::with_capacity(cap.min(4096) * kv),
            v: Vec::with_capacity(cap.min(4096) * kv),
            width: kv,
        }
    }

    /// Rows the ring holds, counted as the card does (`pushed`, capped).
    pub(crate) fn held(&self) -> usize {
        self.pushed.min(self.cap)
    }

    /// The oldest position still in the ring.
    pub(crate) fn first_kept(&self) -> usize {
        self.pushed - self.held()
    }


    /// Copy the rows out (the card's encoded bytes, or the host vectors).
    pub(crate) fn save(&self, kv: usize) -> Result<RingRows, String> {
        let rows = self.held();
        let (k, v, host) = if self.dev_k != 0 {
            let row = kv_row_bytes(self.kvq, kv);
            let mut k = vec![0u8; rows * row];
            let mut v = vec![0u8; rows * row];
            if rows > 0 && (!crate::gpu::copy_out(&mut k, self.dev_k) || !crate::gpu::copy_out(&mut v, self.dev_v)) {
                return Err("state copy: GPU read failed".into());
            }
            (k, v, None)
        } else {
            (Vec::new(), Vec::new(), Some((self.k.clone(), self.v.clone())))
        };
        Ok(RingRows { pushed: self.pushed, kvq: self.kvq, f16: self.f16, k, v, host })
    }

    /// Put [`save`](Self::save)d rows back; false (ring unchanged in `pushed`)
    /// when the encoding or width differs or the card cannot hold the ring.
    pub(crate) fn load(&mut self, p: &RingRows, kv: usize) -> bool {
        if self.kvq != p.kvq || self.f16 != p.f16 {
            return false;
        }
        let rows = p.pushed.min(self.cap);
        if !p.k.is_empty() {
            if kv == 0 || p.k.len() != rows * kv_row_bytes(p.kvq, kv) || p.v.len() != p.k.len() {
                return false;
            }
            // A fresh state has no rings yet. Allocate them before `pushed`
            // claims rows are there (`device` only allocates an empty ring),
            // then copy the rows in. If the card cannot hold the ring, the
            // caller falls back to a prefill.
            if self.dev_k == 0 {
                self.device(kv);
            }
            if self.dev_k == 0 {
                return false;
            }
            if !crate::gpu::copy_in(self.dev_k, &p.k) || !crate::gpu::copy_in(self.dev_v, &p.v) {
                return false;
            }
        } else if let Some((k, v)) = &p.host {
            // A device ring cannot take host-backed rows: it would stay empty
            // while `pushed` said otherwise.
            if self.dev_k != 0 {
                return false;
            }
            self.k = k.clone();
            self.v = v.clone();
        } else {
            return false;
        }
        self.pushed = p.pushed;
        true
    }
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

impl Drop for KvRing {
    fn drop(&mut self) {
        crate::gpu::free_ptr(self.dev_k);
        crate::gpu::free_ptr(self.dev_v);
    }
}


#[cfg(all(test, cuda))]
mod tests {
    use super::*;
    use crate::gpu::dev::{self, InkQkv};

    /// The decode-step KV store against the f16 ring it replaces: the same raw K and V through
    /// `ink_qkv` into an f16, a 4-bit and an 8-bit ring must hold the same values to within the
    /// format's step.
    #[test]
    fn ink_qkv_store_matches_f16() {
        if !crate::gpu::init() {
            eprintln!("SKIP ink_qkv_store_matches_f16: no GPU");
            return;
        }
        let (h, kvh, hd, dr) = (24usize, 8usize, 128usize, 16usize);
        let kv = kvh * hd;
        let mut seed = 77u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let up = |v: &[f32]| {
            let p = crate::gpu::alloc(v.len() * 4).unwrap();
            assert!(crate::gpu::copy_in(p, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
            p
        };
        let ones = |n: usize| up(&vec![1.0f32; n]);
        let q = up(&(0..h * hd).map(|_| rnd()).collect::<Vec<_>>());
        let r = up(&(0..h * dr).map(|_| rnd()).collect::<Vec<_>>());
        let kraw = up(&(0..kv).map(|_| rnd() * 3.0).collect::<Vec<_>>());
        let vraw = up(&(0..kv).map(|_| rnd()).collect::<Vec<_>>());
        let (qs, rs) = (ones(h * hd), ones(h * dr));
        let (kw, vw) = (up(&vec![0.5f32; kv]), up(&vec![0.5f32; kv]));
        let (genk, genv) = (up(&vec![0.0f32; kvh * 2]), up(&vec![0.0f32; kvh * 2]));
        let dummy = up(&vec![0.0f32; 4 * kv]);
        let rows: Vec<(u8, usize)> = vec![(0, kv * 2), (1, kv_row_bytes(1, kv)), (2, kv_row_bytes(2, kv))];
        let mut out: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for &(mode, row) in &rows {
            let (kr, vr) = (crate::gpu::alloc(3 * row).unwrap(), crate::gpu::alloc(3 * row).unwrap());
            let prep = InkQkv { h, kvh, hd, dr, width: 1, dynamic: false, q4: mode, value_norm: true, qk_clip: 6.0, rel_clip: 6.0, tau: 1.0, eps: 1e-6, slot: 1, cap: 3 };
            assert!(dev::ink_qkv(&prep, q, qs, r, rs, kraw, vraw, genk, genv, kw, vw, dummy, dummy, kr, vr));
            assert!(dev::sync());
            let (mut kb, mut vb) = (vec![0u8; 3 * row], vec![0u8; 3 * row]);
            assert!(crate::gpu::copy_out(&mut kb, kr) && crate::gpu::copy_out(&mut vb, vr));
            out.push((kb[row..2 * row].to_vec(), vb[row..2 * row].to_vec()));
        }
        let f16s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|c| crate::math::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect() };
        let (k0, v0) = (f16s(&out[0].0), f16s(&out[0].1));
        let mut bad_modes = 0;
        for (mi, step) in [(1usize, 1.0 / 14.0f32), (2, 1.0 / 250.0)] {
            let (mut kd, mut vd) = (vec![0.0f32; kv], vec![0.0f32; kv]);
            if mi == 1 {
                kv_q4_unpack(&out[1].0, &mut kd);
                kv_q4_unpack(&out[1].1, &mut vd);
            } else {
                kv_q8_unpack(&out[2].0, &mut kd);
                kv_q8_unpack(&out[2].1, &mut vd);
            }
            for (name, a, b) in [("K", &kd, &k0), ("V", &vd, &v0)] {
                let mut worst = 0.0f32;
                for blk in 0..kv / 32 {
                    let amax = b[blk * 32..(blk + 1) * 32].iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    for i in blk * 32..(blk + 1) * 32 {
                        worst = worst.max((a[i] - b[i]).abs() / amax.max(1e-6));
                    }
                }
                eprintln!("ink_qkv mode {mi} {name}: worst error {worst:.4} of the block max (step bound {step:.4})");
                bad_modes += (worst > step * 1.2) as usize;
            }
        }
        assert_eq!(bad_modes, 0, "a packed ring differs from the f16 ring by more than its step");
    }

}
