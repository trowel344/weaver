//! Synthetic experts, shared by the tests in this module.
//!
//! One shape of fixture serves every test here: a family of `n_experts`
//! experts per layer, `n_layers` layers deep, with values that differ between
//! experts and between layers. The values are a linear ramp rather than
//! random, because a wrong slice of the wrong expert then shows up as a
//! different number instead of a plausible one.

use super::source::ResidentExperts;

pub(super) fn fixture(hidden: usize, inter: usize, n_experts: usize, n_layers: usize) -> ResidentExperts {
    let per = 3 * hidden * inter;
    let layers = (0..n_layers)
        .map(|l| {
            (0..n_experts * per)
                .map(|i| (l * 1000 + i) as f32 * 0.001)
                .collect()
        })
        .collect();
    ResidentExperts::new(hidden, inter, n_experts, layers)
}
