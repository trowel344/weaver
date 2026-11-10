//! GPTQ checkpoints: 4-bit weights packed into int32 words.
//!
//! Layout, from the file itself rather than from a spec:
//!
//! ```text
//! qweight  i32  [in_features / 8, out_features]   eight nibbles per word,
//!                                                 column 8w+k lives at shift 4k
//! scales   f16  [in_features / 128, out_features]
//! qzeros   i32  [...                        ]     unused here (symmetric)
//! g_idx    i32  [...]                             unused here (desc_act: false)
//! ```
//!
//! The value is `(nibble - 8) * scale`: symmetric, no per-group zero point. That
//! is *the same mapping* as `weaver_pager::q4` (`NIBBLE[n] = n - 8`), which is
//! what makes repacking lossless — the payload is transposed, never re-quantized.
//! Re-quantizing would add a second rounding on top of the one the checkpoint
//! author already paid for, and it would show up as a real accuracy loss on 29B
//! expert weights.
//!
//! This lives in the library rather than in `weaver pack-q4` because the packing
//! order is the one thing in the A2 path where a bug produces plausible-looking
//! garbage (a transposed nibble still yields finite logits), so it needs a test
//! that pins it down.

use weaver_pager::q4::NIBBLE;

/// `value[o][i] = (nibble - 8) * scales[i / group][o]`, as f32 rows.
pub fn dequant(qw: &[i32], scales: &[f32], rows: usize, cols: usize, group: usize) -> Vec<f32> {
    let words = cols / 8;
    let ngroups = cols.div_ceil(group);
    assert_eq!(qw.len(), words * rows, "qweight is not [in/8, out]");
    assert!(scales.len() >= ngroups * rows, "scales are not [in/group, out]");
    let mut out = vec![0.0f32; rows * cols];
    for w in 0..words {
        let src = &qw[w * rows..(w + 1) * rows];
        for o in 0..rows {
            let word = src[o] as u32;
            let base = o * cols + w * 8;
            for k in 0..8 {
                let i = w * 8 + k;
                out[base + k] =
                    NIBBLE[((word >> (4 * k)) & 0xF) as usize] * scales[(i / group) * rows + o];
            }
        }
    }
    out
}

/// Transpose into the pager's blob layout.
///
/// `q` is `[rows, cols/2]` and `s` is `[rows, cols/group]`; both nibble order
/// (low nibble = even column) and value encoding already match, so the four bytes
/// of one word are copied to four consecutive byte positions of an output row.
pub fn repack(qw: &[i32], scales: &[f32], rows: usize, cols: usize, q: &mut [u8], s: &mut [f32]) {
    let words = cols / 8;
    let ng = s.len() / rows;
    assert_eq!(qw.len(), words * rows, "qweight is not [in/8, out]");
    assert!(scales.len() >= ng * rows, "scales are not [in/group, out]");
    assert_eq!(cols % ng, 0, "scales do not divide the input width");
    assert_eq!(q.len(), rows * (cols / 2), "nibble destination size");
    let row_bytes = cols / 2;
    for w in 0..words {
        let src = &qw[w * rows..(w + 1) * rows];
        for o in 0..rows {
            let at = o * row_bytes + w * 4;
            q[at..at + 4].copy_from_slice(&src[o].to_le_bytes());
        }
    }
    for g in 0..ng {
        for o in 0..rows {
            s[o * ng + g] = scales[g * rows + o];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weaver_pager::q4::{self, Layout};

    /// Pack f32 rows the way GPTQ does: groupwise absmax, nibble = round(v/s)+8,
    /// eight nibbles per int32 along the input dimension, transposed to [in/8, out].
    fn to_gptq(w: &[f32], rows: usize, cols: usize, group: usize) -> (Vec<i32>, Vec<f32>) {
        let words = cols / 8;
        let ng = cols.div_ceil(group);
        let mut qw = vec![0i32; words * rows];
        let mut scales = vec![0f32; ng * rows];
        for o in 0..rows {
            for g in 0..ng {
                let lo = g * group;
                let hi = (lo + group).min(cols);
                let max = w[o * cols + lo..o * cols + hi]
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()));
                let scale = if max > 0.0 { max / 7.0 } else { 0.0 };
                scales[g * rows + o] = scale;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for i in lo..hi {
                    let v = w[o * cols + i] * inv;
                    let q = ((v + 0.5 * v.signum()) as i32 + 8).clamp(0, 15) as u32;
                    qw[(i / 8) * rows + o] |= (q << (4 * (i % 8))) as i32;
                }
            }
        }
        (qw, scales)
    }

    fn sample(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i as f32) * 0.31).sin() * (1.0 + (i % 11) as f32))
            .collect()
    }

    #[test]
    fn dequant_reads_the_documented_bit_order() {
        // One row, one group: nibbles 0..7 in word 0, 8..15 in word 1.
        let qw = vec![0x7654_3210i32, 0xFEDC_BA98u32 as i32];
        let scales = vec![1.0f32];
        let v = dequant(&qw, &scales, 1, 16, 16);
        for i in 0..16 {
            assert_eq!(v[i], i as f32 - 8.0, "column {i}");
        }
    }

    #[test]
    fn repack_is_lossless_against_the_source_layout() {
        let (rows, cols, group) = (8usize, 64usize, 16usize);
        let w = sample(rows, cols);
        let (qw, scales) = to_gptq(&w, rows, cols, group);
        let want = dequant(&qw, &scales, rows, cols, group);

        let layout = Layout::new(cols, rows, group);
        let mut blob = vec![0u8; layout.blob_bytes()];
        layout.write_header(&mut blob);
        {
            let base = blob.as_mut_ptr();
            let q = &mut blob[layout.gate_q()..layout.gate_q() + rows * cols / 2];
            let s = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(layout.gate_s()) as *mut f32,
                    rows * layout.n_groups(cols),
                )
            };
            repack(&qw, &scales, rows, cols, q, s);
        }

        // Reading the blob back through the pager's own view must reproduce the
        // GPTQ values exactly — no rounding anywhere in between.
        let v = q4::view(&blob, &layout);
        let mut got = vec![0f32; rows * cols];
        q4::dequant_row(v.gate_q, v.gate_s, rows * cols, group, &mut got);
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
        }
    }

    #[test]
    fn repack_handles_a_group_that_is_not_the_whole_row() {
        // 768/128 = 6 groups, the real Qwen3 expert `down_proj` shape.
        let (rows, cols, group) = (5usize, 768usize, 128usize);
        let w = sample(rows, cols);
        let (qw, scales) = to_gptq(&w, rows, cols, group);
        let want = dequant(&qw, &scales, rows, cols, group);
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0f32; rows * (cols / group)];
        repack(&qw, &scales, rows, cols, &mut q, &mut s);
        let mut got = vec![0f32; rows * cols];
        q4::dequant_row(&q, &s, rows * cols, group, &mut got);
        assert_eq!(want, got);
    }
}
