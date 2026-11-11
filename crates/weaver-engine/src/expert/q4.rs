//! One expert at 4 bits.
//!
//! The 4-bit path exists because at batch 1 the token rate is the bytes off the
//! drive, and 4 bits is a quarter of the bytes of f32. What it costs is that
//! the weights cannot be read straight out of the blob any more: they are
//! nibbles plus per-group scales, so a consumer needs both, and it needs to
//! know where in the blob each of the three projections starts.
//!
//! Hence the two types here. [`Q4Mat`] is one projection of one expert, in
//! whichever place it happens to live — host memory or a device slot — and
//! [`Q4Expert`] is the three of them plus the layout that says where they sit.
//!
//! The device case is the reason this is not just a `&[u8]`: `Dev` carries
//! device addresses inside a pager slot, so a resident expert is never copied
//! back to the host to be used — that round trip is exactly what the pager
//! exists to avoid.

use weaver_pager::q4::{self, Layout};

/// One projection of one expert at 4 bits.
///
/// `Dev` carries device addresses inside a pager slot, so a resident expert is
/// never copied back to the host to be used — that round trip is exactly what the
/// pager exists to avoid.
pub enum Q4Mat<'a> {
    Host { q: &'a [u8], s: &'a [f32] },
    Dev { q: u64, s: u64 },
}

pub struct Q4Expert<'a> {
    pub layout: Layout,
    pub gate: Q4Mat<'a>,
    pub up: Q4Mat<'a>,
    pub down: Q4Mat<'a>,
}

impl<'a> Q4Expert<'a> {
    /// View a blob held in host memory (`layout.blob_bytes()` long).
    pub fn from_host(blob: &'a [u8], layout: &Layout) -> Self {
        let v = q4::view(blob, layout);
        Self {
            layout: *layout,
            gate: Q4Mat::Host {
                q: v.gate_q,
                s: v.gate_s,
            },
            up: Q4Mat::Host {
                q: v.up_q,
                s: v.up_s,
            },
            down: Q4Mat::Host {
                q: v.down_q,
                s: v.down_s,
            },
        }
    }

    /// View a blob that lives in a device slot starting at `base`.
    pub fn from_dev(base: u64, layout: &Layout) -> Self {
        let at = |off: usize| base + off as u64;
        Self {
            layout: *layout,
            gate: Q4Mat::Dev {
                q: at(layout.gate_q()),
                s: at(layout.gate_s()),
            },
            up: Q4Mat::Dev {
                q: at(layout.up_q()),
                s: at(layout.up_s()),
            },
            down: Q4Mat::Dev {
                q: at(layout.down_q()),
                s: at(layout.down_s()),
            },
        }
    }
}
