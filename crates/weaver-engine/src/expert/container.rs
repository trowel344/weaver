//! Writing experts back out: the f32 container and the 4-bit one.
//!
//! Two formats, because there are two directions. The f32 container is what a
//! checkpoint is packed into when the experts are still wide, and the 4-bit
//! container is what the pager actually reads at run time.
//!
//! Both are `O_DIRECT` containers with one blob per `(layer, expert)`, in the
//! order [`PagedExperts::blob_index`](super::PagedExperts::blob_index)
//! expects, so a container written here can be read by a pager without a second
//! index file.

use std::io;
use std::path::Path;

use weaver_pager::q4::{self, Layout};
use weaver_pager::store::Container;

use super::layout::{blob_bytes, packed_bytes};
use super::source::ResidentExperts;

/// Serialize resident experts into an `O_DIRECT` container, one blob per
/// `(layer, expert)`, in the order `PagedExperts::blob_index` expects.
pub fn write_container(
    path: impl AsRef<Path>,
    src: &ResidentExperts,
) -> io::Result<Container> {
    let blob = blob_bytes(src.hidden, src.inter);
    let n_layers = src.n_layers();
    let n_experts = src.n_experts();
    let f32_per_blob = packed_bytes(src.hidden, src.inter) / 4;
    // `write_packed` zeroes the slot first, so the padding stays zero.
    Container::write_packed(path.as_ref(), blob, (n_layers * n_experts) as u32, |idx, dst| {
        let (layer, expert) = (idx as usize / n_experts, idx as usize % n_experts);
        let base = expert * f32_per_blob;
        let vals = &src.layer_data(layer)[base..base + f32_per_blob];
        for (i, v) in vals.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    })
}

/// Pack resident f32 experts into a 4-bit container.
///
/// This is how a model that did not arrive quantized gets one: quantize to the
/// same groupwise format the GPTQ repacker writes, so every downstream path (CPU
/// GEMV, GPU kernel, pager) has exactly one layout to understand.
pub fn write_q4_container(
    path: impl AsRef<Path>,
    src: &ResidentExperts,
    group: usize,
) -> io::Result<Container> {
    let l = Layout::new(src.hidden, src.inter, group);
    let n_layers = src.n_layers();
    let n_experts = src.n_experts();
    let per = 3 * src.hidden * src.inter;
    let mut blob = vec![0u8; l.blob_bytes()];
    l.write_header(&mut blob);
    let (hn, gn) = (l.n_groups(l.hidden), l.n_groups(l.inter));
    Container::write_packed(path.as_ref(), l.blob_bytes(), (n_layers * n_experts) as u32, |idx, dst| {
        let (layer, expert) = (idx as usize / n_experts, idx as usize % n_experts);
        let data = &src.layer_data(layer)[expert * per..(expert + 1) * per];
        dst.copy_from_slice(&blob);
        // One base pointer for the scale regions: taking `&mut dst[..]` for the
        // nibbles and a borrowed view for the scales at the same time is the kind
        // of split the borrow checker refuses even though the regions are disjoint.
        let base_ptr = dst.as_mut_ptr();
        for (mat, off_q, off_s, rows, cols, ngroups) in [
            (0usize, l.gate_q(), l.gate_s(), l.inter, l.hidden, hn),
            (1, l.up_q(), l.up_s(), l.inter, l.hidden, hn),
            (2, l.down_q(), l.down_s(), l.hidden, l.inter, gn),
        ] {
            let base = mat * l.inter * l.hidden;
            for r in 0..rows {
                let row = &data[base + r * cols..base + (r + 1) * cols];
                let s = unsafe {
                    std::slice::from_raw_parts_mut(
                        base_ptr.add(off_s + r * ngroups * 4) as *mut f32,
                        ngroups,
                    )
                };
                q4::quantize_row(
                    row,
                    group,
                    &mut dst[off_q + r * (cols / 2)..off_q + (r + 1) * (cols / 2)],
                    s,
                );
            }
        }
    })
}
