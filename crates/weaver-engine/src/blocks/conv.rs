//! A short causal convolution over a row's channels: Inkling's K/V and output
//! convolutions (and the shape of GatedDeltaNet's and the n-gram block's).
//!
//! Width `W`: each output reads its own input and the `W - 1` before it, kept
//! in a history of `W - 1` rows, oldest first. Taps are either **static**
//! (`w[c * W + j]`, oldest tap first, conv1d order) or **dynamic**: a static
//! part per lag plus, per head, a coefficient the caller projected from the
//! row (`static_w[lag * C + c] + gen[head * W + lag]`). Both are residual and
//! scaled: `(x + sum) / sqrt(W + 1)` static, `/ sqrt(2W + 1)` dynamic.
//!
//! This is the host reference; the card runs `ink_conv_static` / `ink_qkv`
//! (decode) and `pf_conv` (prefill) over the same arithmetic.

use crate::math::par_rows;

/// A convolution's taps, borrowed.
#[derive(Clone, Copy)]
pub(crate) enum Taps<'a> {
    Static(&'a [f32]),
    Dynamic { static_w: &'a [f32], heads: usize },
}

/// `n` rows of `channels` in order, advancing `hist` row by row. `gen` holds
/// each row's projected dynamic coefficients (`n x heads*W`), for dynamic taps.
pub(crate) fn step_rows(taps: Taps<'_>, channels: usize, x: &[f32], hist: &mut [f32], width: usize, gen: Option<&[f32]>, n: usize) -> Vec<f32> {
    let c = channels;
    let gw = gen.map_or(0, |g| g.len() / n);
    let h = width - 1;
    // Row t reads only inputs (its own and the h before it), never an
    // earlier output, so rows are independent given [history ++ x].
    let mut ext = Vec::with_capacity((h + n) * c);
    ext.extend_from_slice(&hist[..h * c]);
    ext.extend_from_slice(&x[..n * c]);
    let mut out = vec![0.0f32; n * c];
    par_rows(&mut out, c, |t, o| {
        let g = gen.map(|g| &g[t * gw..(t + 1) * gw]);
        o.copy_from_slice(&row(taps, c, &ext[(h + t) * c..(h + t + 1) * c], &ext[t * c..(t + h) * c], width, g));
    });
    hist[..h * c].copy_from_slice(&ext[n * c..(n + h) * c]);
    out
}

/// One row, advancing `hist` by it (the reference the batched path is checked against).
#[allow(dead_code)]
pub(crate) fn step(taps: Taps<'_>, channels: usize, x: &[f32], hist: &mut [f32], width: usize, gen: Option<&[f32]>) -> Vec<f32> {
    let out = row(taps, channels, x, hist, width, gen);
    let (c, h) = (channels, width - 1);
    if h > 0 {
        hist.copy_within(c.., 0);
        hist[(h - 1) * c..].copy_from_slice(x);
    }
    out
}

/// One row's output from its input and the `W - 1` inputs before it.
pub(crate) fn row(taps: Taps<'_>, channels: usize, x: &[f32], hist: &[f32], width: usize, gen: Option<&[f32]>) -> Vec<f32> {
    let c = channels;
    let h = width - 1;
    // lagged(l) = x_{t-l}: lag 0 is the current input, lag l >= 1 is
    // hist[(h - l) * C ..].
    let lag = |l: usize, i: usize| -> f32 { if l == 0 { x[i] } else { hist[(h - l) * c + i] } };
    let mut out = vec![0.0f32; c];
    match taps {
        Taps::Static(w) => {
            let scale = ((width + 1) as f32).powf(-0.5);
            for i in 0..c {
                let mut f = 0.0f32;
                for j in 0..width {
                    // tap j multiplies x_{t - (W - 1) + j}
                    f += w[i * width + j] * lag(width - 1 - j, i);
                }
                out[i] = (x[i] + f) * scale;
            }
        }
        Taps::Dynamic { static_w, heads } => {
            let gen = gen.expect("dynamic taps need their generated coefficients");
            let per = c / heads;
            let scale = ((2 * width + 1) as f32).powf(-0.5);
            for i in 0..c {
                let hd = i / per;
                let mut f = 0.0f32;
                for l in 0..width {
                    f += lag(l, i) * (static_w[l * c + i] + gen[hd * width + l]);
                }
                out[i] = (x[i] + f) * scale;
            }
        }
    }
    out
}
