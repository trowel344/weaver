//! `weaver pack-q4` — turn a checkpoint into what the pager reads.
//!
//! Two outputs, because the engine needs two very different things:
//!
//! * `--dense DIR`: every non-expert tensor as f32 safetensors, so
//!   `Model::load_dense` works on it unchanged. Attention, router, norms and the
//!   embedding are small enough to keep resident; experts are not.
//! * `--container FILE`: one `O_DIRECT` blob per expert, ready to page.
//!
//! A GPTQ checkpoint is repacked **losslessly**: its nibbles are already
//! `(v/scale) + 8` with one scale per 128 weights along the input dimension, which
//! is exactly this format. So the packer transposes words and copies them; it
//! never dequantizes and requantizes experts (that would add a rounding on top of
//! the quantization the checkpoint author already paid for). Attention projections
//! *are* dequantized to f32 here, because the dense path wants a real matvec.
//!
//! An unquantized (f16/bf16/f32) checkpoint in the same layout also works: its
//! expert rows are quantized with the same groupwise absmax rule.
//!
//! ```text
//! weaver pack-q4 --src ~/.cache/.../Qwen3-30B-A3B-GPTQ-Int4 \
//!                --dense target/qwen30b/dense --container target/qwen30b/experts.q4
//! ```

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use weaver_engine::cfg::ArchConfig;
use weaver_engine::gptq;
use weaver_engine::weights::Shards;
use weaver_model::safetensors::SafeTensors;
use weaver_pager::q4::{self, Layout};
use weaver_pager::store::Container;

const PROJ: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut src = None;
    let mut dense = None;
    let mut container = None;
    let mut group = q4::DEFAULT_GROUP;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--src" => src = args.get(i + 1).cloned().map(PathBuf::from),
            "--dense" => dense = args.get(i + 1).cloned().map(PathBuf::from),
            "--container" => container = args.get(i + 1).cloned().map(PathBuf::from),
            "--group" => group = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(group),
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    let (Some(src), Some(dense), Some(container)) = (src, dense, container) else {
        eprintln!("usage: weaver pack-q4 --src DIR --dense DIR --container FILE [--group 128]");
        std::process::exit(2);
    };

    if let Err(e) = run(&src, &dense, &container, group) {
        eprintln!("pack-q4: {e}");
        std::process::exit(1);
    }
}

fn run(src: &PathBuf, dense: &PathBuf, container: &PathBuf, group: usize) -> io::Result<()> {
    let cfg = ArchConfig::from_dir(src)?;
    cfg.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if cfg.n_experts == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "this checkpoint has no routed experts; nothing to page",
        ));
    }
    let sh = Shards::open_dir(src)?;
    let layout = Layout::new(cfg.hidden, cfg.moe_intermediate, group);
    let n_exp = cfg.n_experts;
    let quantized =
        sh.has(&format!("{}layers.0.mlp.experts.0.{}.qweight", sh.prefix(), PROJ[0]));
    println!(
        "src {}  hidden {}  inter {}  experts {} x {} layers  group {}\n  source: {}",
        src.display(),
        cfg.hidden,
        cfg.moe_intermediate,
        n_exp,
        cfg.n_layers,
        group,
        if quantized { "GPTQ int4 (repacked losslessly)" } else { "float (quantized here)" }
    );
    println!(
        "  blob {:.2} MiB x {} = {:.2} GiB",
        layout.blob_bytes() as f64 / (1 << 20) as f64,
        n_exp * cfg.n_layers,
        (layout.blob_bytes() * n_exp * cfg.n_layers) as f64 / (1u64 << 30) as f64
    );

    pack_dense(&sh, &cfg, src, dense, quantized)?;
    pack_experts(&sh, &cfg, &layout, container, quantized)?;

    let unused = sh.unused();
    println!("  {} checkpoint tensors consumed", sh.all_names().len() - unused.len());
    Ok(())
}

/// Everything the engine keeps resident, as f32 safetensors.
///
/// Split into one file per layer plus one per root tensor: a single file would
/// need the embedding and the head (1.2 GB each as f32) live at the same time as
/// every attention matrix, and `write_f32` takes them all in memory.
fn pack_dense(
    sh: &Shards,
    cfg: &ArchConfig,
    src: &PathBuf,
    out: &PathBuf,
    quantized: bool,
) -> io::Result<()> {
    std::fs::create_dir_all(out)?;
    std::fs::copy(src.join("config.json"), out.join("config.json"))?;
    let names = dense_names(sh, quantized);

    // Root tensors, individually.
    for n in &names {
        if n.contains(".layers.") || n == "__metadata__" {
            continue;
        }
        let t = load_any(sh, n, quantized)?;
        let file = out.join(format!("{}.safetensors", n.replace('.', "_")));
        SafeTensors::write_f32(&file, &[(n.clone(), vec![t.len()], t)])?;
    }

    let t0 = Instant::now();
    for l in 0..cfg.n_layers {
        let pre = format!("{}layers.{l}.", sh.prefix());
        let mut tensors = Vec::new();
        for n in names.iter().filter(|n| n.starts_with(&pre)) {
            let t = load_any(sh, n, quantized)?;
            let shape = dense_shape(sh, n, t.len());
            tensors.push((n.clone(), shape, t));
        }
        if tensors.is_empty() {
            continue;
        }
        let file = out.join(format!("layer{l:03}.safetensors"));
        SafeTensors::write_f32(&file, &tensors)?;
        if l % 8 == 0 {
            print!("\r  dense: layer {l}/{}  {:.1}s", cfg.n_layers, t0.elapsed().as_secs_f32());
            let _ = io::stdout().flush();
        }
    }
    println!("\r  dense: {} layers written in {:.1}s", cfg.n_layers, t0.elapsed().as_secs_f32());
    Ok(())
}

/// The dense tensors to emit, named the way the engine expects them.
///
/// A GPTQ checkpoint does not contain `self_attn.q_proj.weight` at all — only
/// `q_proj.qweight`. So the output name has to be *synthesized*: enumerate every
/// `.qweight`, emit `<stem>.weight`, and drop its int32 payload companions.
/// Missing that step silently produces a dense dir with the attention matrices
/// absent, which fails much later at `Model::load_dense`.
fn dense_names(sh: &Shards, quantized: bool) -> Vec<String> {
    let mut v = Vec::new();
    for n in sh.all_names() {
        if n.contains(".mlp.experts.") {
            continue;
        }
        if n.contains(".visual.") || n.starts_with("mtp.") {
            continue;
        }
        if quantized {
            if let Some(stem) = n.strip_suffix(".qweight") {
                v.push(format!("{stem}.weight"));
                continue;
            }
            if [".qzeros", ".g_idx", ".scales"].iter().any(|s| n.ends_with(s)) {
                continue;
            }
        }
        v.push(n);
    }
    v.sort();
    v.dedup();
    v
}

/// Shape for a maybe-virtual tensor: `qweight [in/8, out]` means `[out, in]`.
fn dense_shape(sh: &Shards, name: &str, len: usize) -> Vec<usize> {
    if let Some(s) = sh.shape(name) {
        if s.len() > 1 {
            return s;
        }
    }
    if let Some(stem) = name.strip_suffix(".weight") {
        if let Some(q) = sh.shape(&format!("{stem}.qweight")) {
            if q.len() == 2 {
                return vec![q[1], q[0] * 8];
            }
        }
    }
    vec![len]
}

/// One dense tensor as f32, dequantizing a GPTQ projection if that is what it is.
fn load_any(sh: &Shards, name: &str, quantized: bool) -> io::Result<Vec<f32>> {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    let qw = format!("{stem}.qweight");
    if quantized && sh.has(&qw) {
        let info = sh.shape(&qw).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("{qw}: no shape"))
        })?;
        if info.len() != 2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{qw}: not 2-D")));
        }
        let (words, rows) = (info[0], info[1]);
        let cols = words * 8;
        let scales = sh.get(&format!("{stem}.scales"))?;
        let q = sh.get_i32(&qw)?;
        let ngroups = scales.len() / rows;
        let group = cols / ngroups.max(1);
        return Ok(gptq::dequant(&q, &scales, rows, cols, group));
    }
    sh.get(name)
}

fn pack_experts(
    sh: &Shards,
    cfg: &ArchConfig,
    layout: &Layout,
    path: &PathBuf,
    quantized: bool,
) -> io::Result<()> {
    let n_exp = cfg.n_experts;
    let n_blobs = (cfg.n_layers * n_exp) as u32;
    let shapes = [(layout.inter, layout.hidden), (layout.inter, layout.hidden), (layout.hidden, layout.inter)];
    let offs = [
        (layout.gate_q(), layout.gate_s()),
        (layout.up_q(), layout.up_s()),
        (layout.down_q(), layout.down_s()),
    ];
    let (hn, gn) = (layout.n_groups(layout.hidden), layout.n_groups(layout.inter));
    // Qwen3.5-MoE stores every expert of a layer in two fused tensors. Slicing
    // them per expert would re-read ~800 MB for each of the 256 experts, so the
    // current layer's pair is held once; blobs are ordered layer-major.
    struct Fused {
        layer: usize,
        gate_up: Vec<f32>,
        down: Vec<f32>,
    }
    let fused = std::cell::RefCell::new(None::<Fused>);
    let ih = layout.inter * layout.hidden;
    let t0 = Instant::now();
    let mut done = 0u32;
    let c = Container::write_packed(path, layout.blob_bytes(), n_blobs, |idx, dst| {
        let (layer, e) = (idx as usize / n_exp, idx as usize % n_exp);
        layout.write_header(dst);
        let base_ptr = dst.as_mut_ptr();
        let gu_name = format!("{}layers.{layer}.mlp.experts.gate_up_proj", sh.prefix());
        let dn_name = format!("{}layers.{layer}.mlp.experts.down_proj", sh.prefix());
        let is_fused = sh.has(&gu_name);
        for k in 0..3 {
            let (rows, cols) = shapes[k];
            let (oq, os) = offs[k];
            let ngroups = if k == 2 { gn } else { hn };
            let stem = format!("{}layers.{layer}.mlp.experts.{e}.{}", sh.prefix(), PROJ[k]);
            let qslice = &mut dst[oq..oq + rows * cols / 2];
            let sslice = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.add(os) as *mut f32, rows * ngroups)
            };
            if is_fused {
                let mut guard = fused.borrow_mut();
                if guard.as_ref().map_or(true, |f| f.layer != layer) {
                    // Drop the previous layer *before* reading the next one: at
                    // 3.2 GB f32 per layer, constructing the new pair while the
                    // old is still alive doubled the peak and OOM-killed the pack
                    // on the 15 GB box.
                    *guard = None;
                    *guard = Some(Fused {
                        layer,
                        gate_up: sh.get(&gu_name).unwrap_or_else(|err| panic!("{gu_name}: {err}")),
                        down: sh.get(&dn_name).unwrap_or_else(|err| panic!("{dn_name}: {err}")),
                    });
                }
                let f = guard.as_ref().unwrap();
                let src = match k {
                    0 => &f.gate_up[e * 2 * ih..e * 2 * ih + ih],
                    1 => &f.gate_up[e * 2 * ih + ih..(e + 1) * 2 * ih],
                    _ => &f.down[e * ih..(e + 1) * ih],
                };
                assert_eq!(src.len(), rows * cols, "{gu_name} expert {e} slice {k}");
                for r in 0..rows {
                    q4::quantize_row(
                        &src[r * cols..(r + 1) * cols],
                        layout.group,
                        &mut qslice[r * cols / 2..(r + 1) * cols / 2],
                        &mut sslice[r * ngroups..(r + 1) * ngroups],
                    );
                }
            } else if quantized {
                let qw = sh
                    .get_i32(&format!("{stem}.qweight"))
                    .unwrap_or_else(|err| panic!("{stem}.qweight: {err}"));
                let scales = sh
                    .get(&format!("{stem}.scales"))
                    .unwrap_or_else(|err| panic!("{stem}.scales: {err}"));
                gptq::repack(&qw, &scales, rows, cols, qslice, sslice);
            } else {
                let data = sh
                    .get(&format!("{stem}.weight"))
                    .unwrap_or_else(|err| panic!("{stem}.weight: {err}"));
                assert_eq!(data.len(), rows * cols, "{stem} size");
                for r in 0..rows {
                    q4::quantize_row(
                        &data[r * cols..(r + 1) * cols],
                        layout.group,
                        &mut qslice[r * cols / 2..(r + 1) * cols / 2],
                        &mut sslice[r * ngroups..(r + 1) * ngroups],
                    );
                }
            }
        }
        done += 1;
        if done % 256 == 0 {
            print!(
                "\r  experts: {done}/{n_blobs} blobs  {:.1}s",
                t0.elapsed().as_secs_f32()
            );
            let _ = io::stdout().flush();
        }
    })?;
    println!(
        "\r  experts: {n_blobs} blobs written in {:.1}s  ({:.1} GB, {})",
        t0.elapsed().as_secs_f32(),
        std::fs::metadata(c.path())?.len() as f64 / 1e9,
        c.path().display()
    );
    Ok(())
}
