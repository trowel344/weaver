//! Native expert blobs: the card's kernels against `weaver_model::gguf`'s decoders.

use super::cache::{gpu_fmt, slot_layout};
use super::experts::native_gemv_host;
use super::gguf::{GgufModel, NativeLayer, NAT_HDR};
use super::*;
use weaver_model::gguf::{block_size, type_name};

const TYPES: [u32; 17] = [16, 17, 22, 18, 21, 19, 42, 40, 2, 6, 8, 20, 11, 12, 13, 14, 23];

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// `rows x cols` of type `ty` as random blocks, with the f16 scale of each block
/// set to something sane (random bytes would make Inf/NaN scales).
fn rand_rows(ty: u32, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (be, bb) = block_size(ty).expect("type");
    let n = rows * cols / be as usize;
    let mut v = vec![0u8; n * bb as usize];
    for b in v.chunks_mut(bb as usize) {
        for x in b.iter_mut() {
            *x = ((rnd(seed) * 0.5 + 0.5) * 255.99) as u8;
        }
        if ty != 40 {
            let d = 0.01 + 0.05 * (rnd(seed) * 0.5 + 0.5);
            // K-quant super-scales live at the end of the block; Q4_K/Q5_K
            // additionally carry their min at byte 2.
            let at = if ty == 14 { 208 } else if ty == 11 { 108 } else { 0 };
            b[at..at + 2].copy_from_slice(&crate::math::f32_to_f16(d).to_le_bytes());
            if ty == 12 || ty == 13 {
                // dmin, so the offset is of the same size as the scale
                b[2..4].copy_from_slice(&crate::math::f32_to_f16(d * 0.5).to_le_bytes());
            }
        } else {
            for s in &mut b[..4] {
                *s = 0x20 + (*s & 0x1f);
            }
        }
    }
    v
}

fn blob_of(nl: &NativeLayer, d13: &[u8], d2: &[u8]) -> Vec<u8> {
    let mut b = vec![0u8; nl.size];
    b[NAT_HDR..NAT_HDR + d13.len()].copy_from_slice(d13);
    b[nl.off2..nl.off2 + d2.len()].copy_from_slice(d2);
    b
}

fn ex_of(nl: NativeLayer, ne: usize, d: usize, inter: usize) -> Experts {
    Experts {
        fmt: ExpertFmt::Native,
        layer: 0,
        w13: String::new(),
        w2: String::new(),
        outer13: (0..ne).map(|e| 0.7 + 0.1 * e as f32).collect(),
        outer2: (0..ne).map(|e| 1.3 - 0.1 * e as f32).collect(),
        rows13: 2 * inter,
        cols13: d,
        rows2: d,
        cols2: inter,
        nat: Some(NativeSpec { ty13: nl.ty13, ty2: nl.ty2, off2: nl.off2, size: nl.size, pool: 3 }),
    }
}

/// Host reference for one token through one expert.
fn host_expert(nl: &NativeLayer, blob: &[u8], ex: &Experts, e: usize, w: f32, x: &[f32]) -> Vec<f32> {
    let (d, inter) = (ex.cols13, ex.cols2);
    let mut gu = vec![0.0f32; 2 * inter];
    native_gemv_host(nl.ty13, &blob[NAT_HDR..nl.off2], 2 * inter, d, ex.outer13[e], x, &mut gu).unwrap();
    let act: Vec<f32> = (0..inter)
        .map(|q| {
            let (g, u) = (gu[2 * q], gu[2 * q + 1]);
            4.0 * (g / 4.0).tanh() * crate::math::sigmoid(g) * (25.0 * (u / 25.0).tanh()) * w
        })
        .collect();
    let mut y = vec![0.0f32; d];
    native_gemv_host(nl.ty2, &blob[nl.off2..], d, inter, ex.outer2[e], &act, &mut y).unwrap();
    y
}

fn upload(blobs: &[Vec<u8>], total: usize) -> Vec<u64> {
    blobs
        .iter()
        .map(|b| {
            let a = crate::gpu::alloc(total).unwrap();
            assert!(crate::gpu::copy_in(a, b));
            a
        })
        .collect()
}

/// `rows x cols` of real blocks of type `ty` taken from `file`'s first tensor of
/// that type (at `skip` blocks in), or `None` when the file has none.
fn real_rows(file: &weaver_model::gguf::Gguf, ty: u32, rows: usize, cols: usize, skip: usize) -> Option<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let (be, bb) = block_size(ty)?;
    let n = rows * cols / be as usize * bb as usize;
    let t = file.tensors().iter().find(|t| t.ty == ty && t.n_bytes() as usize >= n + skip * bb as usize)?;
    let mut v = vec![0u8; n];
    std::fs::File::open(file.path()).ok()?.read_exact_at(&mut v, t.offset + skip as u64 * bb).ok()?;
    Some(v)
}

/// One token's MoE (decode kernel) with `(ty13, ty2)` against the host decoders.
fn decode_case(ty13: u32, ty2: u32, seed: &mut u64) -> (f32, f32) {
    decode_case_from(ty13, ty2, seed, None).expect("random blocks")
}

fn decode_case_from(ty13: u32, ty2: u32, seed: &mut u64, real: Option<&weaver_model::gguf::Gguf>) -> Option<(f32, f32)> {
    let (d, inter, ne) = (512usize, 256usize, 3usize);
    let nl = NativeLayer::new(ty13, ty2, d, inter).unwrap();
    let ex = ex_of(nl, ne, d, inter);
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    for e in 0..ne {
        let (r13, r2) = match real {
            Some(f) => (real_rows(f, ty13, 2 * inter, d, 1000 * e)?, real_rows(f, ty2, d, inter, 1000 * e + 77)?),
            None => (rand_rows(ty13, 2 * inter, d, seed), rand_rows(ty2, d, inter, seed)),
        };
        blobs.push(blob_of(&nl, &r13, &r2));
    }
    let xs: Vec<f32> = (0..d).map(|_| rnd(seed)).collect();
    let wts: Vec<f32> = (0..ne).map(|e| 0.5 + 0.2 * e as f32).collect();
    let mut want = vec![0.0f32; d];
    for e in 0..ne {
        for (o, v) in want.iter_mut().zip(host_expert(&nl, &blobs[e], &ex, e, wts[e], &xs)) {
            *o += v;
        }
    }
    let (_, _, _, total) = slot_layout(&ex);
    let slots = upload(&blobs, total);
    let tab: Vec<crate::gpu::LoopExpertDev> = (0..ne)
        .map(|e| crate::gpu::LoopExpertDev { p13: slots[e] + NAT_HDR as u64, s13: slots[e], p2: slots[e] + nl.off2 as u64, s2: slots[e], o13: ex.outer13[e], o2: ex.outer2[e], w: wts[e] })
        .collect();
    let mut got = vec![0.0f32; d];
    assert!(crate::gpu::loop_moe(gpu_fmt(&ex), &tab, d, inter, 4.0, 25.0, &xs, &mut got), "{}", crate::gpu::last_error());
    for a in slots {
        crate::gpu::free_ptr(a);
    }
    let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
    Some((worst, scale))
}

/// Real blocks of every type the file has (`WEAVER_TEST_BLOCKS_GGUF`, e.g. the Ornith
/// IQ4_XS GGUF or an Inkling one), through the decode kernel: <= 1e-4 of the output scale.
#[test]
fn native_decode_real_blocks() {
    let Some(path) = std::env::var("WEAVER_TEST_BLOCKS_GGUF").ok().filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: WEAVER_TEST_BLOCKS_GGUF not set");
        return;
    };
    if !crate::gpu::init() {
        eprintln!("SKIP: no GPU");
        return;
    }
    let f = weaver_model::gguf::Gguf::open(&path).expect("gguf");
    let mut seed = 9u64;
    for &t in &TYPES {
        for (t13, t2) in [(t, t)] {
            let Some((worst, scale)) = decode_case_from(t13, t2, &mut seed, Some(&f)) else { continue };
            eprintln!("real blocks decode w13 {:<8} w2 {:<8}: rel {:.2e}", type_name(t13), type_name(t2), worst / scale);
            assert!(scale > 0.0 && worst <= 1e-4 * scale, "{} / {}: {worst} vs {scale}", type_name(t13), type_name(t2));
        }
    }
}

/// Every native type, in both matrix positions, against the host decoders: the
/// decode kernel's output within 1e-4 of the host's (relative to the largest output).
#[test]
fn native_decode_matches_host_every_type() {
    if !crate::gpu::init() {
        eprintln!("SKIP: no GPU");
        return;
    }
    let mut seed = 21u64;
    for &t in &TYPES {
        for (t13, t2) in [(t, if t == 42 { 40 } else { 42 }), (16, t)] {
            let (worst, scale) = decode_case(t13, t2, &mut seed);
            eprintln!("native decode w13 {:<8} w2 {:<8}: worst |delta| {worst:.3e} of {scale:.3e} (rel {:.2e})", type_name(t13), type_name(t2), worst / scale);
            assert!(scale > 0.0 && worst <= 1e-4 * scale, "{} / {}: {worst} vs {scale}", type_name(t13), type_name(t2));
        }
    }
}

/// The grouped (many rows) kernel on the tensor cores, same blobs; fp16 inputs
/// make it a few 1e-3.
#[test]
fn native_grouped_matches_host_every_type() {
    if !crate::gpu::init() {
        eprintln!("SKIP: no GPU");
        return;
    }
    let (d, inter, ne, n, k) = (512usize, 256usize, 3usize, 37usize, 2usize);
    let mut seed = 5u64;
    for &t in &TYPES {
        for (t13, t2) in [(t, if t == 42 { 40 } else { 42 }), (16, t)] {
            let nl = NativeLayer::new(t13, t2, d, inter).unwrap();
            let ex = ex_of(nl, ne, d, inter);
            let blobs: Vec<Vec<u8>> = (0..ne).map(|_| blob_of(&nl, &rand_rows(t13, 2 * inter, d, &mut seed), &rand_rows(t2, d, inter, &mut seed))).collect();
            let xs: Vec<f32> = (0..n * d).map(|_| rnd(&mut seed)).collect();
            let mut picked = Vec::new();
            let mut weights = Vec::new();
            for t in 0..n {
                let (a, b) = (t % ne, (t + 1 + t / 5) % ne);
                let b = if b == a { (a + 1) % ne } else { b };
                picked.extend([a, b]);
                weights.extend([0.6 + 0.1 * (t % 3) as f32, 0.4]);
            }
            let mut want = vec![0.0f32; n * d];
            for t in 0..n {
                for j in 0..k {
                    let (e, w) = (picked[t * k + j], weights[t * k + j]);
                    for (o, v) in want[t * d..(t + 1) * d].iter_mut().zip(host_expert(&nl, &blobs[e], &ex, e, w, &xs[t * d..(t + 1) * d])) {
                        *o += v;
                    }
                }
            }
            let (_, _, _, total) = slot_layout(&ex);
            let slots = upload(&blobs, total);
            let total_a = n * k;
            let mut order: Vec<usize> = (0..total_a).collect();
            order.sort_by_key(|&a| (picked[a], a));
            let (mut xi, mut wt, mut asg) = (vec![0i32; total_a], vec![0f32; total_a], vec![0i32; total_a]);
            for (pos, &a) in order.iter().enumerate() {
                xi[pos] = (a / k) as i32;
                wt[pos] = weights[a];
                asg[a] = pos as i32;
            }
            let mut groups = Vec::new();
            let mut a0 = 0;
            while a0 < total_a {
                let e = picked[order[a0]];
                let mut a1 = a0;
                while a1 < total_a && picked[order[a1]] == e {
                    a1 += 1;
                }
                let s = slots[e];
                groups.push(crate::gpu::LoopGroupDev { p13: s + NAT_HDR as u64, s13: s, p2: s + nl.off2 as u64, s2: s, o13: ex.outer13[e], o2: ex.outer2[e], a0: a0 as i32, cnt: (a1 - a0) as i32 });
                a0 = a1;
            }
            assert!(crate::gpu::loop_rows_begin(&xs, n, d, inter, k, &xi, &wt, &asg));
            assert!(crate::gpu::loop_rows_groups(gpu_fmt(&ex), &groups, d, inter, 4.0, 25.0), "{}", crate::gpu::last_error());
            let mut got = vec![0.0f32; n * d];
            assert!(crate::gpu::loop_rows_end(n, k, d, &mut got));
            for a in slots {
                crate::gpu::free_ptr(a);
            }
            let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("native grouped w13 {:<8} w2 {:<8}: worst |delta| {worst:.3e} of {scale:.3e} (rel {:.2e})", type_name(t13), type_name(t2), worst / scale);
            assert!(worst <= 6e-3 * scale, "{} / {}: {worst} vs {scale}", type_name(t13), type_name(t2));
        }
    }
}

/// Real blocks: every layer of the user's GGUF (when present), packed by
/// `native_blob`, run on the card against the host decoders on the same blob, and
/// the blob's matrices against `GgufModel::expert_matrix` (which decodes the file
/// itself, de-interleave and `.scale` included).
#[test]
fn native_real_gguf_layers() {
    let Some(path) = std::env::var("WEAVER_TEST_GGUF").ok().filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: WEAVER_TEST_GGUF not set");
        return;
    };
    if !crate::gpu::init() {
        eprintln!("SKIP: no GPU");
        return;
    }
    let m = GgufModel::open(std::path::Path::new(&path)).expect("gguf");
    let plan = m.native_plan().expect("native plan");
    let (d, inter) = (m.cfg.hidden, m.cfg.inter);
    let mut seen = std::collections::BTreeSet::new();
    let mut seed = 3u64;
    for (layer, nl) in plan.iter().enumerate() {
        let e = (layer * 37 + 5) % m.cfg.n_experts;
        let (blob, o13, o2) = m.native_blob(layer, e, nl).unwrap();
        // The blob's matrices are the file's, rows interleaved, scales folded out.
        let mut ex = ex_of(*nl, 1, d, inter);
        ex.outer13 = vec![o13];
        ex.outer2 = vec![o2];
        let w13 = m.expert_matrix(layer, true, e).unwrap();
        let dec13 = weaver_model::gguf::dequantize(nl.ty13, &blob[NAT_HDR..nl.off2], 2 * inter * d).unwrap();
        let w2 = m.expert_matrix(layer, false, e).unwrap();
        let dec2 = weaver_model::gguf::dequantize(nl.ty2, &blob[nl.off2..], d * inter).unwrap();
        let worst13 = dec13.iter().zip(&w13).fold(0.0f32, |a, (x, y)| a.max((x * o13 - y).abs()));
        let worst2 = dec2.iter().zip(&w2).fold(0.0f32, |a, (x, y)| a.max((x * o2 - y).abs()));
        let s13 = w13.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        assert!(worst13 <= 1e-6 * s13.max(1e-3) && worst2 <= 1e-6 * w2.iter().fold(0.0f32, |a, x| a.max(x.abs())).max(1e-3), "layer {layer}: blob vs file decode {worst13} {worst2}");
        let xs: Vec<f32> = (0..d).map(|_| rnd(&mut seed)).collect();
        let (_, _, _, total) = slot_layout(&ex);
        let slots = upload(&[blob.clone()], total);
        let tab = [crate::gpu::LoopExpertDev { p13: slots[0] + NAT_HDR as u64, s13: slots[0], p2: slots[0] + nl.off2 as u64, s2: slots[0], o13, o2, w: 0.8 }];
        let mut got = vec![0.0f32; d];
        assert!(crate::gpu::loop_moe(gpu_fmt(&ex), &tab, d, inter, m.cfg.gate_cap, m.cfg.up_cap, &xs, &mut got), "{}", crate::gpu::last_error());
        crate::gpu::free_ptr(slots[0]);
        // The host reference above used 4 / 25 caps; recompute with the model's.
        let mut gu = vec![0.0f32; 2 * inter];
        native_gemv_host(nl.ty13, &blob[NAT_HDR..nl.off2], 2 * inter, d, o13, &xs, &mut gu).unwrap();
        let (gc, uc) = (m.cfg.gate_cap, m.cfg.up_cap);
        let act: Vec<f32> = (0..inter).map(|q| { let (g, u) = (gu[2 * q], gu[2 * q + 1]); gc * (g / gc).tanh() * crate::math::sigmoid(g) * (uc * (u / uc).tanh()) * 0.8 }).collect();
        let mut want = vec![0.0f32; d];
        native_gemv_host(nl.ty2, &blob[nl.off2..], d, inter, o2, &act, &mut want).unwrap();
        let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        let worst = got.iter().zip(&want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
        eprintln!("layer {layer:>2} {:<8}/{:<8} expert {e:>3}: rel {:.2e} (scale {scale:.2e}, o13 {o13:.3} o2 {o2:.3})", type_name(nl.ty13), type_name(nl.ty2), worst / scale.max(1e-30));
        assert!(worst <= 1e-4 * scale.max(1e-12), "layer {layer}: {worst} vs {scale}");
        seen.insert((nl.ty13, nl.ty2));
    }
    eprintln!("type pairs covered: {}", seen.len());
}
