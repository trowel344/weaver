use super::*;
use std::io;

use weaver_model::safetensors::SafeTensors;

// ---------------------------------------------------------------------------
// Experts: the author's encodings, expanded inside the dot product
// ---------------------------------------------------------------------------

/// OCP E4M3 (bias 7, no infinities; 0x7F/0xFF are NaN).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0x0F) as i32;
    let m = (b & 0x07) as f32;
    if e == 0x0F && (b & 0x07) == 0x07 {
        return f32::NAN;
    }
    if e == 0 {
        sign * (m / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

fn e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (b, v) in t.iter_mut().enumerate() {
            *v = e4m3_to_f32(b as u8);
        }
        t
    })
}

const FP4: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// One packed byte as its two E2M1 values, low nibble first.
fn fp4_pairs() -> &'static [[f32; 2]; 256] {
    static T: std::sync::OnceLock<[[f32; 2]; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0.0f32; 2]; 256];
        for (b, v) in t.iter_mut().enumerate() {
            *v = [FP4[b & 15], FP4[b >> 4]];
        }
        t
    })
}

/// `out[r] = sum_c W[r, c] x[c]` for one expert matrix in its packed encoding.
pub(crate) fn packed_gemv(fmt: ExpertFmt, packed: &[u8], scales: &[u8], rows: usize, cols: usize, outer: f32, x: &[f32], out: &mut [f32]) {
    let e4 = e4m3_table();
    match fmt {
        ExpertFmt::Nvfp4 => {
            let pairs = fp4_pairs();
            let bpr = cols / 2;
            let spr = cols / 16;
            for r in 0..rows {
                let pr = &packed[r * bpr..(r + 1) * bpr];
                let sr = &scales[r * spr..(r + 1) * spr];
                let mut acc = 0.0f32;
                for (bi, s) in sr.iter().enumerate() {
                    let bytes = &pr[bi * 8..bi * 8 + 8];
                    let xs = &x[bi * 16..bi * 16 + 16];
                    let mut blk = 0.0f32;
                    for (j, b) in bytes.iter().enumerate() {
                        let [lo, hi] = pairs[*b as usize];
                        blk += lo * xs[2 * j] + hi * xs[2 * j + 1];
                    }
                    acc += e4[*s as usize] * blk;
                }
                out[r] = acc * outer;
            }
        }
        ExpertFmt::Int3 => {
            let spr = cols / 32;
            for r in 0..rows {
                let pr = &packed[r * spr * 12..(r + 1) * spr * 12];
                let sr = &scales[r * spr * 2..(r + 1) * spr * 2];
                let mut acc = 0.0f32;
                for b in 0..spr {
                    let w = &pr[b * 12..b * 12 + 12];
                    let word = |i: usize| u32::from_le_bytes([w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]]) as u64;
                    let (w0, w1, w2) = (word(0), word(1), word(2));
                    let xs = &x[b * 32..b * 32 + 32];
                    let mut blk = 0.0f32;
                    for (i, xv) in xs.iter().enumerate() {
                        let bit = 3 * i;
                        let code = match bit / 32 {
                            0 => (w0 | (w1 << 32)) >> (bit % 32),
                            1 => (w1 | (w2 << 32)) >> (bit % 32),
                            _ => w2 >> (bit % 32),
                        } & 7;
                        blk += (code as f32 - 4.0) * xv;
                    }
                    let s = u16::from_le_bytes([sr[b * 2], sr[b * 2 + 1]]);
                    acc += crate::math::f16_to_f32(s) * blk;
                }
                out[r] = acc * outer;
            }
        }
        ExpertFmt::Native => unreachable!("native blobs go through native_gemv_host"),
        ExpertFmt::Mxfp8 => {
            let spr = cols / 32;
            for r in 0..rows {
                let pr = &packed[r * cols..(r + 1) * cols];
                let sr = &scales[r * spr..(r + 1) * spr];
                let mut acc = 0.0f32;
                for (bi, s) in sr.iter().enumerate() {
                    let mut blk = 0.0f32;
                    for j in 0..32 {
                        blk += e4[pr[bi * 32 + j] as usize] * x[bi * 32 + j];
                    }
                    acc += 2f32.powi(*s as i32 - 127) * blk;
                }
                out[r] = acc;
            }
        }
    }
}

pub(crate) fn read_expert(st: &SafeTensors, ex: &Experts, name: &str, e: usize, rows: usize, cols: usize) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let (pb, sb) = ex.sizes(rows, cols);
    if q3_store().is_some() {
        let (o_s13, o_p2, o_s2, total) = slot_layout(ex);
        let b = read_blob(st, ex, e)?;
        debug_assert_eq!(b.len(), total);
        let (po, so) = if name == ex.w13 { (0, o_s13) } else { (o_p2, o_s2) };
        return Ok((b[po..po + pb].to_vec(), b[so..so + sb].to_vec()));
    }
    let mut packed = vec![0u8; pb];
    let mut scales = vec![0u8; sb];
    st.read_raw_at(name, (e * pb) as u64, &mut packed)?;
    st.read_raw_at(&format!("{name}_scale"), (e * sb) as u64, &mut scales)?;
    Ok((packed, scales))
}

/// `out[r] = outer * sum_c W[r, c] x[c]` for rows of a GGUF-quantized matrix of
/// ggml type `ty`, decoded by `weaver_model::gguf`.
pub(crate) fn native_gemv_host(ty: u32, data: &[u8], rows: usize, cols: usize, outer: f32, x: &[f32], out: &mut [f32]) -> io::Result<()> {
    let w = weaver_model::gguf::dequantize(ty, data, rows * cols)?;
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = outer * row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    }
    Ok(())
}

pub(crate) fn expert_forward(st: &SafeTensors, ex: &Experts, e: usize, weight: f32, x: &[f32], c: &LoopConfig) -> io::Result<Vec<f32>> {
    expert_forward_caps(st, ex, e, weight, x, c.gate_cap, c.up_cap)
}

/// One expert on the host: the capped SwiGLU `gc tanh(g/gc) sigmoid(g) * uc
/// tanh(u/uc)` (caps of 1e6 are plain SwiGLU), times `weight`.
pub(crate) fn expert_forward_caps(st: &SafeTensors, ex: &Experts, e: usize, weight: f32, x: &[f32], gate_cap: f32, up_cap: f32) -> io::Result<Vec<f32>> {
    if let Some(n) = ex.nat {
        let b = read_blob(st, ex, e)?;
        let hdr = super::gguf::NAT_HDR;
        let mut gu = vec![0.0f32; ex.rows13];
        native_gemv_host(n.ty13, &b[hdr..n.off2], ex.rows13, ex.cols13, ex.outer13.get(e).copied().unwrap_or(1.0), x, &mut gu)?;
        let (gc, uc) = (gate_cap, up_cap);
        let act: Vec<f32> = (0..ex.rows13 / 2)
            .map(|j| {
                let (g, u) = (gu[2 * j], gu[2 * j + 1]);
                gc * (g / gc).tanh() * crate::math::sigmoid(g) * (uc * (u / uc).tanh()) * weight
            })
            .collect();
        let mut y = vec![0.0f32; ex.rows2];
        native_gemv_host(n.ty2, &b[n.off2..], ex.rows2, ex.cols2, ex.outer2.get(e).copied().unwrap_or(1.0), &act, &mut y)?;
        return Ok(y);
    }
    let (p13, s13) = read_expert(st, ex, &ex.w13, e, ex.rows13, ex.cols13)?;
    let o13 = if ex.fmt == ExpertFmt::Nvfp4 { ex.outer13[e] } else { 1.0 };
    let mut gu = vec![0.0f32; ex.rows13];
    packed_gemv(ex.fmt, &p13, &s13, ex.rows13, ex.cols13, o13, x, &mut gu);
    let (gc, uc) = (gate_cap, up_cap);
    let act: Vec<f32> = (0..ex.rows13 / 2)
        .map(|j| {
            // Rows are interleaved: even = gate, odd = up.
            let (g, u) = (gu[2 * j], gu[2 * j + 1]);
            gc * (g / gc).tanh() * crate::math::sigmoid(g) * (uc * (u / uc).tanh()) * weight
        })
        .collect();
    let (p2, s2) = read_expert(st, ex, &ex.w2, e, ex.rows2, ex.cols2)?;
    let o2 = if ex.fmt == ExpertFmt::Nvfp4 { ex.outer2[e] } else { 1.0 };
    let mut y = vec![0.0f32; ex.rows2];
    packed_gemv(ex.fmt, &p2, &s2, ex.rows2, ex.cols2, o2, &act, &mut y);
    Ok(y)
}
