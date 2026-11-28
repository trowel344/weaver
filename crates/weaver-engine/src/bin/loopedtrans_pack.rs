//! Repack an Inkling 2 checkpoint's routed experts at 3 bits.
//!
//! ```text
//! loopedtrans_pack <checkpoint dir> <out prefix>
//! ```
//!
//! Writes `<prefix>.bin` (one fixed-size slot per (layer, expert), in the
//! engine's own slot layout) and `<prefix>.json` (the layout). The dense half is
//! untouched: the engine reads experts from the bin and everything else from
//! the checkpoint. Write it beside the checkpoint as `<checkpoint>-q3` and any
//! load of that directory picks it up; `WEAVER_LOOP_Q3` overrides the prefix,
//! and an empty one turns the tier off.
//!
//! Values are 3-bit offset binary (`q + 4`, so `q` in -4..3) with one f16 scale
//! per 32 weights. The payload packs 32 values into 12 bytes: value `i` at bit
//! `3 * i` of a 96-bit little-endian stream, so a row's stride is a multiple of
//! 4 and every block load is aligned.
//!
//! The code range is lopsided (-4..3), so `amax / 4` would clip the positive
//! tail at `3 * scale`. Instead the block scale is the best of a short grid
//! around `amax / 4` by squared error: the coarse optimum slides up when the
//! tail is clipping and back down when the range is under-used.
//!
//! The source encoding is the checkpoint's own (NVFP4 or MXFP8); it is expanded
//! to f32 and re-quantized, which is the point — this is a lossy cold tier, and
//! `loopedtrans_probe --nll` is how its cost is measured.

use std::fs::File;
use std::io::{self, Write};
use std::path::PathBuf;

use weaver_engine::loopedtrans::e4m3_to_f32;
use weaver_engine::math::{f16_to_f32, f32_to_f16};
use weaver_model::json::Json;
use weaver_model::safetensors::{DType, SafeTensors};

/// Scale multipliers tried per block, on top of `amax / 4`.
const GRID: [f32; 11] = [0.85, 0.925, 1.0, 1.08, 1.16, 1.25, 1.35, 1.45, 1.6, 1.8, 2.0];

const FP4: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
const BLOCK: usize = 32;

fn align256(v: usize) -> usize {
    v.div_ceil(256) * 256
}

fn u(json: &Json, k: &str) -> io::Result<usize> {
    json.get(k)
        .and_then(|v| v.as_usize())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("config: missing {k}")))
}

/// One packed source matrix of one expert, expanded to f32 rows.
struct Src {
    name: String,
    scales: String,
    rows: usize,
    cols: usize,
    fmt: SrcFmt,
}

#[derive(Clone, Copy, PartialEq)]
enum SrcFmt {
    Nvfp4,
    Mxfp8,
}

fn dequant(src: &Src, st: &SafeTensors, e: usize, outer: f32, out: &mut [f32]) -> io::Result<()> {
    let (pbytes, sbytes) = match src.fmt {
        SrcFmt::Nvfp4 => (src.rows * src.cols / 2, src.rows * src.cols / 16),
        SrcFmt::Mxfp8 => (src.rows * src.cols, src.rows * src.cols / 32),
    };
    let mut p = vec![0u8; pbytes];
    let mut s = vec![0u8; sbytes];
    st.read_raw_at(&src.name, (e * pbytes) as u64, &mut p)?;
    st.read_raw_at(&src.scales, (e * sbytes) as u64, &mut s)?;
    match src.fmt {
        SrcFmt::Nvfp4 => {
            let bpr = src.cols / 2;
            for r in 0..src.rows {
                let pr = &p[r * bpr..(r + 1) * bpr];
                let sr = &s[r * (src.cols / 16)..(r + 1) * (src.cols / 16)];
                for (bi, sb) in sr.iter().enumerate() {
                    let sc = e4m3_to_f32(*sb) * outer;
                    for j in 0..8 {
                        let byte = pr[bi * 8 + j];
                        out[r * src.cols + bi * 16 + 2 * j] = FP4[(byte & 15) as usize] * sc;
                        out[r * src.cols + bi * 16 + 2 * j + 1] = FP4[(byte >> 4) as usize] * sc;
                    }
                }
            }
        }
        SrcFmt::Mxfp8 => {
            for r in 0..src.rows {
                let pr = &p[r * src.cols..(r + 1) * src.cols];
                let sr = &s[r * (src.cols / 32)..(r + 1) * (src.cols / 32)];
                for (bi, sb) in sr.iter().enumerate() {
                    let sc = 2f32.powi(*sb as i32 - 127);
                    for j in 0..32 {
                        out[r * src.cols + bi * 32 + j] = e4m3_to_f32(pr[bi * 32 + j]) * sc;
                    }
                }
            }
        }
    }
    Ok(())
}

/// 32 values -> 12 packed bytes plus the block's f16 scale.
fn quant_block(w: &[f32], scale_out: &mut [u8], code_out: &mut [u8]) {
    let amax = w.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    let base = if amax > 0.0 { f32_to_f16(amax / 4.0) } else { 0 };
    // The codes are lopsided (-4..3), so `amax / 4` is not the least-error
    // scale: it clips every positive weight above `3 * scale`. Try a grid and
    // keep the f16 scale whose rounded codes reconstruct `w` best.
    let err = |s16: u16| -> f32 {
        let s = f16_to_f32(s16);
        if s <= 0.0 {
            return w.iter().map(|x| x * x).sum();
        }
        w.iter().map(|&x| { let e = x - ((x / s).round().clamp(-4.0, 3.0)) * s; e * e }).sum()
    };
    let s16 = GRID.iter().map(|f| f32_to_f16(f16_to_f32(base) * f)).chain(std::iter::once(base)).min_by(|&a, &b| err(a).total_cmp(&err(b))).unwrap_or(base);
    let s = f16_to_f32(s16);
    scale_out.copy_from_slice(&s16.to_le_bytes());
    let mut words = [0u32; 3];
    for (i, &x) in w.iter().enumerate() {
        let q = if s > 0.0 { ((x / s).round() as i32).clamp(-4, 3) } else { 0 };
        let code = (q + 4) as u32;
        let bit = 3 * i;
        let k = bit / 32;
        let sh = bit % 32;
        words[k] |= code << sh;
        if sh + 3 > 32 {
            words[k + 1] |= code >> (32 - sh);
        }
    }
    for (i, w) in words.iter().enumerate() {
        code_out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
}

fn quant_matrix(src: &Src, st: &SafeTensors, e: usize, outer: f32) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut f = vec![0.0f32; src.rows * src.cols];
    dequant(src, st, e, outer, &mut f)?;
    let mut packed = vec![0u8; src.rows * src.cols * 3 / 8];
    let mut scales = vec![0u8; src.rows * (src.cols / BLOCK) * 2];
    for r in 0..src.rows {
        for b in 0..src.cols / BLOCK {
            let w = &f[r * src.cols + b * BLOCK..r * src.cols + (b + 1) * BLOCK];
            let so = (r * (src.cols / BLOCK) + b) * 2;
            let co = r * (src.cols / BLOCK) * 12 + b * 12;
            quant_block(w, &mut scales[so..so + 2], &mut packed[co..co + 12]);
        }
    }
    Ok((packed, scales))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).unwrap_or_else(|| {
        eprintln!("usage: loopedtrans_pack <checkpoint dir> <out prefix>");
        std::process::exit(2)
    }));
    let out = PathBuf::from(args.get(2).unwrap_or_else(|| {
        eprintln!("usage: loopedtrans_pack <checkpoint dir> <out prefix>");
        std::process::exit(2)
    }));
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let j = Json::parse(&text).expect("config.json parses");
    let text_cfg = j.get("text_config").unwrap_or(&j);
    let hidden = u(text_cfg, "hidden_size").expect("hidden_size");
    let inter = u(text_cfg, "intermediate_size").expect("intermediate_size");
    let layers = u(text_cfg, "num_hidden_layers").expect("num_hidden_layers");
    let experts = u(text_cfg, "n_routed_experts").expect("n_routed_experts");
    let shard = std::fs::read_dir(&dir)
        .expect("checkpoint dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .expect("a .safetensors in the checkpoint dir");
    let st = SafeTensors::open(&shard).expect("checkpoint");

    let names = [
        "w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale",
    ];
    let mut srcs: Vec<(Src, Src)> = Vec::new();
    for layer in 0..layers {
        let p = format!("model.llm.layers.{layer}.mlp.experts.");
        let info = st.info(&format!("{p}{}", names[0])).expect("expert tensor");
        let fmt = match info.dtype {
            DType::U8 => SrcFmt::Nvfp4,
            DType::F8E4M3 => SrcFmt::Mxfp8,
            d => panic!("expert dtype {d:?}"),
        };
        let widen = |c: usize| if fmt == SrcFmt::Nvfp4 { c * 2 } else { c };
        let (rows13, cols13) = (info.shape[1], widen(info.shape[2]));
        let info2 = st.info(&format!("{p}{}", names[2])).expect("expert tensor");
        let (rows2, cols2) = (info2.shape[1], widen(info2.shape[2]));
        assert_eq!((rows13, cols13), (2 * inter, hidden));
        assert_eq!((rows2, cols2), (hidden, inter));
        let mk = |name: &str, fmt: SrcFmt, rows: usize, cols: usize| Src {
            name: format!("{p}{name}"),
            scales: format!("{p}{name}_scale"),
            rows,
            cols,
            fmt,
        };
        srcs.push((mk(names[0], fmt, rows13, cols13), mk(names[2], fmt, rows2, cols2)));
    }

    // Slot layout, identical to `slot_layout` in inkling.rs.
    let p13 = (2 * inter) * hidden * 3 / 8;
    let s13 = (2 * inter) * (hidden / BLOCK) * 2;
    let p2 = hidden * inter * 3 / 8;
    let s2 = hidden * (inter / BLOCK) * 2;
    let o_s13 = align256(p13);
    let o_p2 = align256(o_s13 + s13);
    let o_s2 = align256(o_p2 + p2);
    let slot = align256(o_s2 + s2);
    eprintln!(
        "int3: expert slot {:.2} MiB, {} experts, {:.2} GiB",
        slot as f64 / 1048576.0,
        layers * experts,
        (slot as f64 * (layers * experts) as f64) / (1u64 << 30) as f64
    );

    let path = out.with_extension("bin");
    let mut f = File::create(&path).expect("create bin");
    let mut buf = vec![0u8; slot];
    for layer in 0..layers {
        let (w13, w2) = &srcs[layer];
        let outer = |name: &str, e: usize| -> f32 {
            let amax = st.read_f32(&format!("{name}_amax")).unwrap_or_default();
            let den = st.read_f32(&format!("{name}_outer_scale_denominator")).unwrap_or_default();
            match (amax.get(e), den.first()) {
                (Some(a), Some(d)) if *d > 0.0 => a / d,
                _ => 1.0,
            }
        };
        let base = format!("model.llm.layers.{layer}.mlp.experts.");
        let nv = srcs[layer].0.fmt == SrcFmt::Nvfp4;
        for e in 0..experts {
            buf.fill(0);
            let (o13, o2) = if nv { (outer(&format!("{base}w13_weight"), e), outer(&format!("{base}w2_weight"), e)) } else { (1.0, 1.0) };
            let (p, s) = quant_matrix(w13, &st, e, o13).expect("q13");
            buf[..p.len()].copy_from_slice(&p);
            buf[o_s13..o_s13 + s.len()].copy_from_slice(&s);
            let (p, s) = quant_matrix(w2, &st, e, o2).expect("q2");
            buf[o_p2..o_p2 + p.len()].copy_from_slice(&p);
            buf[o_s2..o_s2 + s.len()].copy_from_slice(&s);
            f.write_all(&buf).expect("write");
            if (e + 1) % 16 == 0 || e + 1 == experts {
                eprint!("\rlayer {}/{} expert {}/{}", layer + 1, layers, e + 1, experts);
                io::stderr().flush().ok();
            }
        }
    }
    eprintln!();
    let meta = format!(
        "{{\"block\":32,\"slot\":{slot},\"off_s13\":{o_s13},\"off_p2\":{o_p2},\"off_s2\":{o_s2},\
         \"layers\":{layers},\"experts\":{experts},\"rows13\":{},\"cols13\":{hidden},\"rows2\":{hidden},\"cols2\":{inter}}}",
        2 * inter
    );
    std::fs::write(out.with_extension("json"), meta).expect("write json");
    eprintln!("wrote {} and {}", path.display(), out.with_extension("json").display());
}
