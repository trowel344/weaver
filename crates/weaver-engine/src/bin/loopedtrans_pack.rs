//! Repack an Inkling 2 checkpoint's routed experts at 3 bits.
//!
//! ```text
//! loopedtrans_pack <checkpoint dir> <out prefix>
//! ```
//!
//! ```text
//! loopedtrans_pack --gguf <model.gguf> --out <dir>
//! loopedtrans_pack --gguf <model.gguf> --check <checkpoint dir> [--layers 0,6] [--experts 0,1]
//! ```
//!
//! With `--gguf` the source is a llama.cpp GGUF of the same model. `<dir>` gets
//! `config.json`, `tokenizer.json`, the chat template and a `model.safetensors`
//! of the dense tensors (plus expert stubs), and `<dir>-q3.bin` / `<dir>-q3.json`
//! the int3 experts, so `<dir>` loads like the checkpoint it came from.
//! With `--native` (what `weaver import` passes) the experts are the GGUF's own
//! quantized blocks, `<dir>-nat.bin` / `.json`, run as they are on the card; a type
//! without a kernel falls back to int3. `--native-only` writes just that container.
//! `--check` writes nothing: it compares the GGUF-derived tensors with a
//! checkpoint's.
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
use weaver_engine::loopedtrans::gguf::{GgufModel, Xf};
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
    Ok(quant_rows(&f, src.rows, src.cols))
}

/// `rows x cols` f32 -> (3-bit codes, f16 block scales).
fn quant_rows(f: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let mut packed = vec![0u8; rows * cols * 3 / 8];
    let mut scales = vec![0u8; rows * (cols / BLOCK) * 2];
    for r in 0..rows {
        for b in 0..cols / BLOCK {
            let w = &f[r * cols + b * BLOCK..r * cols + (b + 1) * BLOCK];
            let so = (r * (cols / BLOCK) + b) * 2;
            let co = r * (cols / BLOCK) * 12 + b * 12;
            quant_block(w, &mut scales[so..so + 2], &mut packed[co..co + 12]);
        }
    }
    (packed, scales)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|a| a == "--gguf").unwrap_or(false) {
        gguf_main(&args[2..]);
        return;
    }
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

// ---------------------------------------------------------------------------
// GGUF source
// ---------------------------------------------------------------------------

fn gguf_main(args: &[String]) {
    let mut file = None;
    let mut out = None;
    let mut check = None;
    let mut native = false;
    let mut native_only = false;
    let mut layers: Option<Vec<usize>> = None;
    let mut experts: Option<Vec<usize>> = None;
    let list = |s: &str| -> Vec<usize> { s.split(',').filter_map(|x| x.parse().ok()).collect() };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().unwrap_or_else(|| usage());
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(val())),
            "--native" => native = true,
            "--native-only" => native_only = true,
            "--check" => check = Some(PathBuf::from(val())),
            "--layers" => layers = Some(list(&val())),
            "--experts" => experts = Some(list(&val())),
            f if file.is_none() => file = Some(PathBuf::from(f)),
            _ => usage(),
        }
    }
    let file = file.unwrap_or_else(|| usage());
    let m = GgufModel::open(&file).unwrap_or_else(|e| die(&format!("{}: {e}", file.display())));
    if let Some(dir) = check {
        gguf_check(&m, &dir, layers, experts);
        return;
    }
    let out = out.unwrap_or_else(|| usage());
    if native || native_only {
        match m.native_plan() {
            Ok(plan) => {
                if !native_only {
                    eprintln!("writing dense tensors, config and tokenizer to {}", out.display());
                    m.export_dir(&out).unwrap_or_else(|e| die(&format!("export: {e}")));
                }
                pack_native(&m, &plan, &format!("{}-nat", out.display()));
                return;
            }
            Err(why) if native_only => die(&format!("native experts: {why}")),
            Err(why) => eprintln!("native experts unavailable ({why}); packing int3 instead"),
        }
    }
    eprintln!("writing dense tensors, config and tokenizer to {}", out.display());
    m.export_dir(&out).unwrap_or_else(|e| die(&format!("export: {e}")));
    let prefix = format!("{}-q3", out.display());
    pack_gguf(&m, &prefix);
}

fn usage() -> ! {
    eprintln!(
        "usage: loopedtrans_pack <checkpoint dir> <out prefix>\n       loopedtrans_pack --gguf <file.gguf> --out <dir> [--native | --native-only]\n       loopedtrans_pack --gguf <file.gguf> --check <checkpoint dir> [--layers a,b] [--experts a,b]"
    );
    std::process::exit(2)
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}

fn pack_gguf(m: &GgufModel, prefix: &str) {
    let c = &m.cfg;
    let (hidden, inter, layers, experts) = (c.hidden, c.inter, c.n_layers, c.n_experts);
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
    let bin = format!("{prefix}.bin");
    let mut f = File::create(&bin).expect("create bin");
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    for layer in 0..layers {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Vec<u8>>> = (0..experts).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        std::thread::scope(|s| {
            for _ in 0..nt {
                s.spawn(|| loop {
                    let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if e >= experts {
                        break;
                    }
                    let mut buf = vec![0u8; slot];
                    let w13 = m.expert_matrix(layer, true, e).unwrap_or_else(|err| die(&format!("layer {layer} w13: {err}")));
                    let (p, sc) = quant_rows(&w13, 2 * inter, hidden);
                    buf[..p.len()].copy_from_slice(&p);
                    buf[o_s13..o_s13 + sc.len()].copy_from_slice(&sc);
                    let w2 = m.expert_matrix(layer, false, e).unwrap_or_else(|err| die(&format!("layer {layer} w2: {err}")));
                    let (p, sc) = quant_rows(&w2, hidden, inter);
                    buf[o_p2..o_p2 + p.len()].copy_from_slice(&p);
                    buf[o_s2..o_s2 + sc.len()].copy_from_slice(&sc);
                    *slots[e].lock().expect("slot") = buf;
                });
            }
        });
        for s in &slots {
            f.write_all(&s.lock().expect("slot")).expect("write");
        }
        eprint!("\rlayer {}/{}", layer + 1, layers);
        io::stderr().flush().ok();
    }
    eprintln!();
    let meta = format!(
        "{{\"block\":32,\"slot\":{slot},\"off_s13\":{o_s13},\"off_p2\":{o_p2},\"off_s2\":{o_s2},\
         \"layers\":{layers},\"experts\":{experts},\"rows13\":{},\"cols13\":{hidden},\"rows2\":{hidden},\"cols2\":{inter}}}",
        2 * inter
    );
    std::fs::write(format!("{prefix}.json"), meta).expect("write json");
    eprintln!("wrote {bin} and {prefix}.json");
}

fn stats(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let cos = ab / (aa.sqrt() * bb.sqrt()).max(1e-30);
    let rel = ((aa - 2.0 * ab + bb).max(0.0)).sqrt() / bb.sqrt().max(1e-30);
    (cos, rel)
}

/// GGUF-derived tensors against a checkpoint's: dense tensors by relative error,
/// experts by cosine similarity of the dequantized matrices.
fn gguf_check(m: &GgufModel, dir: &PathBuf, layers: Option<Vec<usize>>, experts: Option<Vec<usize>>) {
    let shard = std::fs::read_dir(dir)
        .expect("checkpoint dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .expect("a .safetensors in the checkpoint dir");
    let st = SafeTensors::open(&shard).expect("checkpoint");
    let plan = m.plan();
    let missing = m.missing();
    println!("coverage: {} tensors planned, {} without a GGUF source {:?}", plan.len(), missing.len(), missing);
    let mut absent = Vec::new();
    let mut shape_bad = Vec::new();
    for pl in &plan {
        match st.info(&pl.hf) {
            None => absent.push(pl.hf.clone()),
            Some(i) if !matches!(pl.src, Xf::Stub) && i.shape != pl.shape => shape_bad.push((pl.hf.clone(), i.shape.clone(), pl.shape.clone())),
            _ => {}
        }
    }
    println!("planned tensors absent from the checkpoint: {absent:?}; shape mismatches: {shape_bad:?}");
    println!("GGUF tensors the dense path does not read (experts and .scale go to the packer): {:?}", m.unconsumed());
    let mut worst: std::collections::BTreeMap<String, (f64, f64, String)> = Default::default();
    for pl in &plan {
        if matches!(pl.src, Xf::Stub) || st.info(&pl.hf).is_none() {
            continue;
        }
        let n: usize = pl.shape.iter().product();
        let cnt = n.min(1 << 24);
        let ours = m.read_hf(pl, 0, cnt).expect("gguf read");
        let ours = &ours[..cnt.min(ours.len())];
        let theirs = match st.dtype(&pl.hf) {
            Some(DType::Bf16) => {
                let mut raw = vec![0u8; ours.len() * 2];
                st.read_raw_at(&pl.hf, 0, &mut raw).expect("read");
                raw.chunks_exact(2).map(|c| weaver_engine::math::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect::<Vec<f32>>()
            }
            _ => st.read_f32(&pl.hf).expect("read")[..ours.len()].to_vec(),
        };
        let (cos, rel) = stats(ours, &theirs);
        let kind: String = pl.hf.split('.').filter(|s| s.parse::<usize>().is_err()).collect::<Vec<_>>().join(".");
        let e = worst.entry(kind).or_insert((1.0, 0.0, String::new()));
        if rel >= e.1 {
            e.1 = rel;
            e.2 = pl.hf.clone();
        }
        e.0 = e.0.min(cos);
    }
    println!("dense tensors, worst per kind (cosine, relative L2 error, which); first 16M elements of large tensors:");
    for (k, (cos, rel, which)) in &worst {
        let ty = plan.iter().find(|p| &p.hf == which).and_then(|p| match &p.src {
            Xf::Plain(n) | Xf::Transpose { name: n, .. } | Xf::ConvFlip { name: n, .. } => m.g.tensor(n).map(|t| weaver_model::gguf::type_name(t.ty)),
            _ => None,
        });
        println!("  {k:<52} cos {cos:.6}  rel {rel:.2e}  {which}  {}", ty.unwrap_or(""));
    }
    // Experts.
    let c = &m.cfg;
    let layers = layers.unwrap_or_else(|| (0..c.n_layers).collect());
    let experts = experts.unwrap_or_else(|| vec![0, 1, c.n_experts / 2, c.n_experts - 1]);
    let names = ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"];
    for layer in layers {
        let p = format!("model.llm.layers.{layer}.mlp.experts.");
        let info = st.info(&format!("{p}{}", names[0])).expect("expert tensor");
        let fmt = match info.dtype {
            DType::U8 => SrcFmt::Nvfp4,
            _ => SrcFmt::Mxfp8,
        };
        let widen = |c: usize| if fmt == SrcFmt::Nvfp4 { c * 2 } else { c };
        let mk = |name: &str, rows: usize, cols: usize| Src { name: format!("{p}{name}"), scales: format!("{p}{name}_scale"), rows, cols, fmt };
        let w13 = mk(names[0], 2 * c.inter, widen(info.shape[2]));
        let w2 = mk(names[2], c.hidden, c.inter);
        let outer = |name: &str, e: usize| -> f32 {
            let amax = st.read_f32(&format!("{p}{name}_amax")).unwrap_or_default();
            let den = st.read_f32(&format!("{p}{name}_outer_scale_denominator")).unwrap_or_default();
            match (amax.get(e), den.first()) {
                (Some(a), Some(d)) if *d > 0.0 => a / d,
                _ => 1.0,
            }
        };
        let tys: Vec<&str> = ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"]
            .iter()
            .map(|s| m.g.tensor(&format!("blk.{layer}.{s}")).map(|t| weaver_model::gguf::type_name(t.ty)).unwrap_or("?"))
            .collect();
        let scale_t = m.g.tensor(&format!("blk.{layer}.ffn_gate_up_exps.scale")).is_some();
        let mut line = format!(
            "layer {layer:>2} {:<5} {:<8}/{:<8} scale-tensor {}:",
            if fmt == SrcFmt::Nvfp4 { "nvfp4" } else { "mxfp8" },
            tys[0],
            tys[1],
            if scale_t { "yes" } else { "no " }
        );
        for &e in &experts {
            for (is13, src, key) in [(true, &w13, "w13_weight"), (false, &w2, "w2_weight")] {
                let mut theirs = vec![0.0f32; src.rows * src.cols];
                let o = if fmt == SrcFmt::Nvfp4 { outer(key, e) } else { 1.0 };
                dequant(src, &st, e, o, &mut theirs).expect("hf expert");
                let tag = if is13 { "w13" } else { "w2" };
                match m.expert_matrix(layer, is13, e) {
                    Ok(ours) => {
                        let (cos, rel) = stats(&ours, &theirs);
                        line.push_str(&format!("  e{e}.{tag} cos {cos:.4} rel {rel:.3}"));
                    }
                    Err(err) => line.push_str(&format!("  e{e}.{tag} ERR {err}")),
                }
            }
        }
        println!("{line}");
    }
}

/// The file's own expert blocks, one blob per (layer, expert), layers laid out
/// back to back (a layer's blobs share a size; layers may differ).
/// `<prefix>.json` has the per-layer types and sizes and the per-expert scalars.
fn pack_native(m: &GgufModel, plan: &[weaver_engine::loopedtrans::gguf::NativeLayer], prefix: &str) {
    use weaver_model::gguf::type_name;
    let (layers, experts) = (m.cfg.n_layers, m.cfg.n_experts);
    let slot = plan.iter().map(|p| p.size).max().unwrap_or(0);
    let mut offs = Vec::new();
    let mut at = 0u64;
    for (l, p) in plan.iter().enumerate() {
        offs.push(at);
        eprintln!("layer {l:>2}: {} / {}  {:.3} MiB per expert", type_name(p.ty13), type_name(p.ty2), p.size as f64 / 1048576.0);
        at += (p.size * experts) as u64;
    }
    eprintln!("native: slot {:.3} MiB (largest blob), {:.2} GiB total", slot as f64 / 1048576.0, at as f64 / (1u64 << 30) as f64);
    if std::env::var_os("WEAVER_PACK_DRY").is_some() {
        return;
    }
    let bin = format!("{prefix}.bin");
    let mut f = File::create(&bin).expect("create bin");
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    let mut o13 = vec![0f32; layers * experts];
    let mut o2 = vec![0f32; layers * experts];
    for layer in 0..layers {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<(Vec<u8>, f32, f32)>> = (0..experts).map(|_| std::sync::Mutex::new((Vec::new(), 1.0, 1.0))).collect();
        std::thread::scope(|s| {
            for _ in 0..nt {
                s.spawn(|| loop {
                    let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if e >= experts {
                        break;
                    }
                    let r = m.native_blob(layer, e, &plan[layer]).unwrap_or_else(|err| die(&format!("layer {layer} expert {e}: {err}")));
                    *slots[e].lock().expect("slot") = r;
                });
            }
        });
        for (e, s) in slots.iter().enumerate() {
            let g = s.lock().expect("slot");
            f.write_all(&g.0).expect("write");
            o13[layer * experts + e] = g.1;
            o2[layer * experts + e] = g.2;
        }
        eprint!("\rlayer {}/{}", layer + 1, layers);
        io::stderr().flush().ok();
    }
    eprintln!();
    let arr = |v: Vec<String>| format!("[{}]", v.join(","));
    let meta = format!(
        "{{\"native\":1,\"layers\":{layers},\"experts\":{experts},\"slot\":{slot},\"ty13\":{},\"ty2\":{},\"size\":{},\"off\":{},\"off2\":{},\"o13\":{},\"o2\":{}}}",
        arr(plan.iter().map(|p| p.ty13.to_string()).collect()),
        arr(plan.iter().map(|p| p.ty2.to_string()).collect()),
        arr(plan.iter().map(|p| p.size.to_string()).collect()),
        arr(offs.iter().map(|v| v.to_string()).collect()),
        arr(plan.iter().map(|p| p.off2.to_string()).collect()),
        arr(o13.iter().map(|v| format!("{v:e}")).collect()),
        arr(o2.iter().map(|v| format!("{v:e}")).collect()),
    );
    std::fs::write(format!("{prefix}.json"), meta).expect("write json");
    eprintln!("wrote {bin} and {prefix}.json");
}
