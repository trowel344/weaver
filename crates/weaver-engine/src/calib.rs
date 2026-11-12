//! Calibration: the input statistics a GPTQ solve needs.
//!
//! A projection's rounding can only be chosen well if the engine knows what
//! that projection's input looks like. This module collects that: it runs
//! calibration text through the model, captures the input of every dense
//! projection, and accumulates `H = X X^T` for each of them.
//!
//! # Where it runs
//!
//! The capture is a *forward pass*, so it costs one run over the calibration
//! text — cheap next to the solve it feeds, and the reason the solve belongs
//! at pack time rather than at every startup.
//!
//! # What is captured
//!
//! Four kinds of input per layer, plus one for the head:
//!
//! | role | the input of |
//! |---|---|
//! | [`Role::AttnIn`] | `q_proj`, `k_proj`, `v_proj` (they share it) |
//! | [`Role::AttnOut`] | `o_proj` — the attention's own output |
//! | [`Role::MlpIn`] | `gate_proj`, `up_proj` (they share it) |
//! | [`Role::MlpDown`] | `down_proj` — the MLP's intermediate |
//! | [`Role::Head`] | the logits projection |
//!
//! Projections that share an input share a Hessian, which is why the table
//! above lists them together: the factorization of a 4864-wide Hessian is one
//! of the expensive parts of a solve, and it is done once instead of twice.

use std::sync::{Arc, Mutex};

use crate::gptq_solve::Hessian;

/// Which input a Hessian describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    AttnIn,
    AttnOut,
    MlpIn,
    MlpDown,
    Head,
}

impl Role {
    /// The roles in a fixed order, so a role can index a table.
    pub const ALL: [Role; 5] = [
        Role::AttnIn,
        Role::AttnOut,
        Role::MlpIn,
        Role::MlpDown,
        Role::Head,
    ];

    fn index(self) -> usize {
        match self {
            Role::AttnIn => 0,
            Role::AttnOut => 1,
            Role::MlpIn => 2,
            Role::MlpDown => 3,
            Role::Head => 4,
        }
    }
}

/// Something the forward pass can hand activations to.
pub trait Sink {
    /// The layer the next activations belong to.
    fn layer(&mut self, layer: usize);
    /// The input of the attention's input projections.
    fn attn_in(&mut self, x: &[f32], n: usize);
    /// The input of the attention's output projection.
    fn attn_out(&mut self, x: &[f32], n: usize);
    /// The input of the MLP's input projections.
    fn mlp_in(&mut self, x: &[f32], n: usize);
    /// The input of the MLP's output projection.
    fn mlp_down(&mut self, x: &[f32], n: usize);
    /// The input of the logits projection.
    fn head_in(&mut self, x: &[f32], n: usize);
}

/// The sink the forward pass writes into, if there is one.
static SINK: Mutex<Option<Box<dyn Sink + Send>>> = Mutex::new(None);

/// Install a sink. `None` removes it.
pub fn set_sink(s: Option<Box<dyn Sink + Send>>) {
    if let Ok(mut g) = SINK.lock() {
        *g = s;
    }
}

/// Hand the activations to the installed sink, if there is one.
///
/// Called from the forward pass at the points where a projection's input is
/// known. The sink is a global because the attention computes the input of
/// `o_proj` inside its own scan, and threading a parameter through every
/// family's attention to reach it would be a much bigger change than one
/// indirect call.
pub fn capture<R>(f: impl FnOnce(&mut dyn Sink) -> R) -> Option<R> {
    let mut g = SINK.lock().ok()?;
    let sink = g.as_mut()?;
    Some(f(sink.as_mut()))
}

/// The collected statistics: one Hessian per (role, layer).
#[derive(Clone, Default)]
pub struct Collector {
    inner: Arc<Mutex<Inner>>,
}

#[derive(Default)]
struct Inner {
    layers: usize,
    /// The layer the next activations belong to.
    current: usize,
    /// `role * layers + layer`, empty until the role is first seen.
    h: Vec<Option<Hessian>>,
}

impl Collector {
    pub fn new(layers: usize) -> Self {
        Collector {
            inner: Arc::new(Mutex::new(Inner {
                layers,
                current: 0,
                h: (0..Role::ALL.len() * layers.max(1)).map(|_| None).collect(),
            })),
        }
    }

    /// A sink that writes into this collector.
    pub fn sink(&self) -> Box<dyn Sink + Send> {
        Box::new(Handle(self.inner.clone()))
    }

    /// Take the Hessian of one (role, layer), if it was collected.
    ///
    /// Taken rather than borrowed: the solve needs the matrix to itself, and a
    /// 4864-wide Hessian is 94 MB that the caller wants back.
    pub fn take(&self, role: Role, layer: usize) -> Option<Hessian> {
        let mut g = self.inner.lock().ok()?;
        let layers = g.layers.max(1);
        if layer >= layers {
            return None;
        }
        g.h.get_mut(role.index() * layers + layer)?.take()
    }

    /// How many samples the collector saw.
    pub fn samples(&self) -> usize {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return 0,
        };
        g.h.iter().flatten().map(|h| h.samples).max().unwrap_or(0)
    }
}

/// The sink half of a [`Collector`].
struct Handle(Arc<Mutex<Inner>>);

impl Sink for Handle {
    fn layer(&mut self, layer: usize) {
        if let Ok(mut g) = self.0.lock() {
            g.current = layer;
        }
    }

    fn attn_in(&mut self, x: &[f32], n: usize) {
        self.acc(Role::AttnIn, x, n);
    }

    fn attn_out(&mut self, x: &[f32], n: usize) {
        self.acc(Role::AttnOut, x, n);
    }

    fn mlp_in(&mut self, x: &[f32], n: usize) {
        self.acc(Role::MlpIn, x, n);
    }

    fn mlp_down(&mut self, x: &[f32], n: usize) {
        self.acc(Role::MlpDown, x, n);
    }

    fn head_in(&mut self, x: &[f32], n: usize) {
        self.acc(Role::Head, x, n);
    }
}

impl Handle {
    fn acc(&mut self, role: Role, x: &[f32], n: usize) {
        if n == 0 || x.is_empty() {
            return;
        }
        let dim = x.len() / n;
        let mut g = match self.0.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let layers = g.layers.max(1);
        // The head's input is not a layer's: it is the last hidden state, so
        // it is filed under layer zero whatever layer the capture happened in.
        let layer = match role {
            Role::Head => 0,
            _ => g.current.min(layers - 1),
        };
        let idx = role.index() * layers + layer;
        if g.h.len() < idx + 1 {
            g.h.resize_with(idx + 1, || None);
        }
        let slot = g.h[idx].get_or_insert_with(|| Hessian::new(dim));
        if slot.n != dim {
            // The input changed width under us: the statistics collected so far
            // describe a different projection, so they are dropped.
            *slot = Hessian::new(dim);
        }
        slot.add_batch(x, n);
    }
}

/// Split a token stream into calibration sequences.
///
/// The sequences are contiguous windows of the stream, which is what a
/// calibration corpus wants: consecutive text, cut at a fixed length so every
/// sample costs the same.
pub fn sequences(ids: &[u32], seqlen: usize, samples: usize) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    if seqlen == 0 || ids.is_empty() {
        return out;
    }
    let mut start = 0;
    while out.len() < samples && start + seqlen <= ids.len() {
        out.push(ids[start..start + seqlen].to_vec());
        start += seqlen;
    }
    out
}

/// Random windows of a token stream, the way GPTQ calibrates.
///
/// The reference takes random 2048-token windows of the corpus rather than
/// the first ones: the first window of a corpus is one article, and a Hessian
/// estimated from one article describes that article. The windows are taken
/// with a fixed seed, so a run is reproducible.
pub fn random_sequences(ids: &[u32], seqlen: usize, samples: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    if seqlen == 0 || ids.is_empty() || ids.len() < seqlen {
        return out;
    }
    let span = ids.len() - seqlen;
    let mut s = seed | 1;
    for _ in 0..samples {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let start = (s >> 33) as usize % (span + 1);
        out.push(ids[start..start + seqlen].to_vec());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collector_keeps_one_hessian_per_role_and_layer() {
        let c = Collector::new(2);
        let mut sink = c.sink();
        sink.layer(0);
        sink.attn_in(&[1.0, 2.0, 3.0, 4.0], 2);
        sink.attn_in(&[2.0, 3.0, 4.0, 5.0], 2);
        sink.mlp_in(&[1.0, 1.0, 1.0, 1.0], 2);
        let h = c.take(Role::AttnIn, 0).expect("attn_in");
        assert_eq!(h.n, 2);
        assert_eq!(h.samples, 4);
        // `H = X X^T` over two samples of two dimensions: the accumulator
        // keeps the upper triangle.
        assert!((h.h[0] - 30.0).abs() < 1e-5, "h00 = {}", h.h[0]);
        assert!((h.h[1] - 40.0).abs() < 1e-5, "h01 = {}", h.h[1]);
        // The MLP's Hessian is a different one.
        let m = c.take(Role::MlpIn, 0).expect("mlp_in");
        assert!((m.h[0] - 2.0).abs() < 1e-5);
        // And it is taken, not copied.
        assert!(c.take(Role::AttnIn, 0).is_none());
    }

    #[test]
    fn random_sequences_are_windows_of_the_stream() {
        let ids: Vec<u32> = (0..100).collect();
        let s = random_sequences(&ids, 10, 5, 0x1234_5678);
        assert_eq!(s.len(), 5);
        for w in &s {
            assert_eq!(w.len(), 10);
            // A window, not a copy: it must be contiguous in the stream.
            let start = ids.windows(10).position(|x| x == w.as_slice()).expect("a window");
            assert!(start + 10 <= ids.len());
        }
        // The same seed, the same windows.
        let again = random_sequences(&ids, 10, 5, 0x1234_5678);
        assert_eq!(s, again);
        // A stream shorter than a window has none.
        assert!(random_sequences(&ids[..5], 10, 5, 1).is_empty());
    }

    #[test]
    fn sequences_are_contiguous_windows() {
        let ids: Vec<u32> = (0..10).collect();
        let s = sequences(&ids, 4, 3);
        assert_eq!(s.len(), 2, "only two whole windows fit");
        assert_eq!(s[0], vec![0, 1, 2, 3]);
        assert_eq!(s[1], vec![4, 5, 6, 7]);
        assert!(sequences(&ids, 0, 3).is_empty());
        assert!(sequences(&[], 4, 3).is_empty());
    }
}
