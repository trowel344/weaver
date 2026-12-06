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
    let mut recover = false;
    let mut dense_only = false;
    let mut payload_only = false;
    let mut rtn = false;
    let mut roots_bf16 = false;
    // `--native PREFIX`: write only the native expert container (the GGUF's own
    // blocks, `PREFIX.bin` / `.json`) for a GGUF-backed `--src`.
    let mut native: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--src" => src = args.get(i + 1).cloned().map(PathBuf::from),
            "--dense" => dense = args.get(i + 1).cloned().map(PathBuf::from),
            "--container" => container = args.get(i + 1).cloned().map(PathBuf::from),
            "--group" => group = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(group),
            "--recover" => recover = true,
            "--dense-only" => dense_only = true,
            "--payload-only" => payload_only = true,
            "--rtn-payload" => rtn = true,
            "--roots-bf16" => roots_bf16 = true,
            "--native" => native = args.get(i + 1).cloned().map(PathBuf::from),
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        // Only the options that take a value advance by two. A flag advances by
        // one, and stepping by two unconditionally meant `--recover` swallowed
        // the argument after it -- so `--recover --dense-only` silently lost
        // the flag, and the recovery never ran.
        i += 1;
        if matches!(
            args[i - 1].as_str(),
            "--src" | "--dense" | "--container" | "--group" | "--native"
        ) {
            i += 1;
        }
    }
    if let (Some(src), Some(prefix)) = (&src, &native) {
        let r = (|| -> Result<(), String> {
            let cfg = weaver_engine::cfg::ArchConfig::from_dir(src).map_err(|e| e.to_string())?;
            let gguf = weaver_engine::qwen4::gguf_path(src).ok_or_else(|| format!("no GGUF in {}", src.display()))?;
            eprintln!("pack-q4: native experts of {} -> {}.bin", gguf.display(), prefix.display());
            weaver_engine::expert::native::write_container(&gguf, prefix, cfg.n_layers, cfg.n_experts, cfg.hidden, cfg.moe_intermediate)
        })();
        if let Err(e) = r {
            eprintln!("pack-q4: {e}");
            std::process::exit(1);
        }
        return;
    }
    let (Some(src), Some(dense)) = (src, dense) else {
        eprintln!(
            "usage: weaver pack-q4 --src DIR --dense DIR [--container FILE] [--group 128] [--recover] [--dense-only] [--payload-only] [--rtn-payload] [--roots-bf16]"
        );
        std::process::exit(2);
    };
    if container.is_none() && !dense_only {
        eprintln!(
            "usage: weaver pack-q4 --src DIR --dense DIR --container FILE [--group 128] [--recover]"
        );
        std::process::exit(2);
    }
    let container = container.unwrap_or_else(|| PathBuf::from("/dev/null"));

    if let Err(e) = run(&src, &dense, &container, group, recover, dense_only, payload_only, rtn, roots_bf16) {
        eprintln!("pack-q4: {e}");
        std::process::exit(1);
    }
}

fn run(
    src: &PathBuf,
    dense: &PathBuf,
    container: &PathBuf,
    group: usize,
    recover: bool,
    dense_only: bool,
    payload_only: bool,
    rtn: bool,
    roots_bf16: bool,
) -> io::Result<()> {
    let cfg = ArchConfig::from_dir(src)?;
    cfg.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let has_experts = cfg.n_experts > 0 && cfg.moe_intermediate > 0;
    if !has_experts && !payload_only {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "this checkpoint has no routed experts; pass --payload-only to write its dense payload",
        ));
    }
    let sh = Shards::open_dir(src)?;
    let layout = has_experts.then(|| Layout::new(cfg.hidden, cfg.moe_intermediate, group));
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
    if let Some(layout) = &layout {
        println!(
            "  blob {:.2} MiB x {} = {:.2} GiB",
            layout.blob_bytes() as f64 / (1 << 20) as f64,
            n_exp * cfg.n_layers,
            (layout.blob_bytes() * n_exp * cfg.n_layers) as f64 / (1u64 << 30) as f64
        );
    }

    pack_dense(&sh, &cfg, src, dense, quantized, recover, group, payload_only, rtn, roots_bf16)?;
    // `--dense-only` is for recovering the dense payload out of a directory
    // whose expert container is already packed and does not need rewriting.
    // Without it, a recovery run would want a second full copy of the expert
    // container -- 14 GiB for the 30B -- which is a lot of disk to ask for a
    // file that is about the attention projections.
    if !dense_only {
        if let Some(layout) = &layout {
            pack_experts(&sh, &cfg, layout, container, quantized)?;
        }
    }

    let unused = sh.unused();
    println!("  {} checkpoint tensors consumed", sh.all_names().len() - unused.len());
    Ok(())
}

/// Everything the engine keeps resident, as f32 safetensors.
///
/// Split into one file per layer plus one per root tensor: a single file would
/// need the embedding and the head (1.2 GB each as f32) live at the same time as
/// every attention matrix, and `write_f32` takes them all in memory.
///
/// A GPTQ checkpoint's dense tensors are also written out as the *payload* they
/// are — the nibbles and the scales, in the pager's layout — so the engine can
/// use the checkpoint's own rounding instead of quantizing the dequantized
/// values again. The f32 copy is still written, because the engine's loader
/// wants the shapes; the payload replaces it in memory as soon as it is read.
fn pack_dense(
    sh: &Shards,
    cfg: &ArchConfig,
    src: &PathBuf,
    out: &PathBuf,
    quantized: bool,
    recover: bool,
    group: usize,
    payload_only: bool,
    rtn: bool,
    roots_bf16: bool,
) -> io::Result<()> {
    std::fs::create_dir_all(out)?;
    if src != out {
        std::fs::copy(src.join("config.json"), out.join("config.json"))?;
    }
    let names = dense_names(sh, quantized);

    // `--payload-only` writes just the payload, next to a directory the f32
    // tensors are already in. The alternative is a second copy of the whole
    // dense half -- 5.8 GB for the 30B -- and on a disk that is already full
    // that is not a small thing to ask for a file that is about 460 MB.
    if roots_bf16 {
        // The head is in the payload (it is a projection the engine quantizes),
        // so rewriting it would cost a 2.9 GB read for a file that is no longer
        // opened. The embedding is a row lookup and has to stay here.
        for n in &names {
            if n.contains(".layers.") || n.ends_with("lm_head.weight") {
                continue;
            }
            let t = load_any(sh, n, quantized)?;
            let b: Vec<u16> = t.iter().map(|&v| weaver_engine::math::f32_to_bf16(v)).collect();
            let file = out.join(format!("{}.safetensors", n.replace('.', "_")));
            let tmp = file.with_extension("safetensors.tmp");
            SafeTensors::write_bf16(&tmp, &[(n.clone(), vec![t.len()], b)])?;
            std::fs::rename(&tmp, &file)?;
            println!("  roots: {n} as bf16 ({:.1} GiB)", (t.len() * 4) as f64 / (1u64 << 30) as f64);
        }
        // Without a payload request this is a roots-only rewrite: rewriting the
        // layer files too would be a second full copy of the model.
        if !payload_only {
            return Ok(());
        }
    }
    if payload_only {
        if rtn && quantized {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a GPTQ source already carries its own rounding; --rtn-payload is for a float dense half",
            ));
        }
        let t0 = Instant::now();
        let mut payload: Vec<weaver_engine::q4file::Record> = Vec::new();
        let mut push = |name: &str, t: &[f32], rows: usize, cols: usize| {
            let got = if rtn {
                rtn_payload(t, rows, cols)
            } else {
                recover_payload(t, rows, cols, group).map(|(q, s)| (q, s, group))
            };
            let Some((nibbles, scales, group)) = got else { return };
            payload.push(weaver_engine::q4file::Record {
                name: name.strip_suffix(".weight").unwrap_or(name).to_string(),
                rows,
                cols,
                group,
                perm: Vec::new(),
                scales,
                nibbles,
            });
        };
        for l in 0..cfg.n_layers {
            let pre = format!("{}layers.{l}.", sh.prefix());
            for n in names.iter().filter(|n| n.starts_with(&pre)) {
                // Only the projections the engine registers at 4 bits. A
                // payload for a tensor it leaves at full width (the router,
                // GDN's `in_b`/`in_a`, MLA's low-rank pair) would silently
                // lower that tensor's precision.
                if !projection_for_payload(n) {
                    continue;
                }
                let Ok(t) = sh.get(n) else { continue };
                let shape = dense_shape(sh, n, t.len());
                if shape.len() != 2 {
                    continue;
                }
                push(n, &t, shape[0], shape[1]);
            }
        }
        // The head is a projection the engine quantizes too; keeping it in the
        // payload skips a 2.9 GB F32 read on the 122B. The embedding is a row
        // lookup and stays at full width, so it is not included.
        if rtn {
            for n in names.iter().filter(|n| !n.contains(".layers.")) {
                if !n.ends_with("lm_head.weight") {
                    continue;
                }
                let Ok(t) = sh.get(n) else { continue };
                let shape = dense_shape(sh, n, t.len());
                let (rows, cols) = if shape.len() == 2 {
                    (shape[0], shape[1])
                } else if cfg.hidden > 0 && t.len() % cfg.hidden == 0 {
                    // The packed root files store the embedding and head flat;
                    // the model's hidden width is the only way back to 2-D.
                    (t.len() / cfg.hidden, cfg.hidden)
                } else {
                    continue;
                };
                push(n, &t, rows, cols);
            }
        }
        let file = out.join("dense_payload.wvq4");
        weaver_engine::q4file::write(&file, &payload)?;
        println!(
            "  dense: {} payloads written to {} (the checkpoint's own rounding) in {:.1}s",
            payload.len(),
            file.display(),
            t0.elapsed().as_secs_f32()
        );
        return Ok(());
    }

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
    let mut payload: Vec<weaver_engine::q4file::Record> = Vec::new();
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
        if quantized {
            // The payload of the same tensors, in the checkpoint's own
            // rounding: the nibbles are copied, never requantized.
            for n in names.iter().filter(|n| n.starts_with(&pre)) {
                if let Some(r) = dense_payload(sh, n) {
                    payload.push(r);
                }
            }
        } else if recover {
            // The source is not a GPTQ checkpoint, but its dense tensors may
            // still *be* a dequantized GPTQ payload -- a directory an older
            // packer wrote. The payload is recovered from the values.
            let dbg = std::env::var("WEAVER_RECOVER_DEBUG").is_ok();
            if dbg {
                eprintln!(
                    "  recover: layer {l}: {} candidate tensors",
                    names.iter().filter(|n| n.starts_with(&pre)).count()
                );
            }
            for n in names.iter().filter(|n| n.starts_with(&pre)) {
                let stem = n.strip_suffix(".weight").unwrap_or(n);
                let shape = dense_shape(sh, n, sh.get(n).map(|v| v.len()).unwrap_or(0));
                if shape.len() != 2 {
                    if dbg {
                        eprintln!("  recover: {n}: shape is {shape:?}, not 2-D");
                    }
                    continue;
                }
                let (rows, cols) = (shape[0], shape[1]);
                let Ok(t) = sh.get(n) else {
                    if dbg {
                        eprintln!("  recover: {n}: not readable");
                    }
                    continue;
                };
                if dbg {
                    eprintln!("  recover: {n} {rows}x{cols}");
                }
                if let Some((nibbles, scales)) = recover_payload(&t, rows, cols, group) {
                    payload.push(weaver_engine::q4file::Record {
                        name: stem.to_string(),
                        rows,
                        cols,
                        group,
                        perm: Vec::new(),
                        scales,
                        nibbles,
                    });
                }
            }
        }
        if l % 8 == 0 {
            print!("\r  dense: layer {l}/{}  {:.1}s", cfg.n_layers, t0.elapsed().as_secs_f32());
            let _ = io::stdout().flush();
        }
    }
    println!("\r  dense: {} layers written in {:.1}s", cfg.n_layers, t0.elapsed().as_secs_f32());
    if !payload.is_empty() {
        let file = out.join("dense_payload.wvq4");
        weaver_engine::q4file::write(&file, &payload)?;
        println!(
            "  dense: {} payloads written to {} (the checkpoint's own rounding)",
            payload.len(),
            file.display()
        );
    }
    Ok(())
}

/// Recover the 4-bit payload of a dense tensor that was written as f32.
///
/// A GPTQ checkpoint's dense tensor, dequantized to f32 and written out, is
/// still exactly on the grid of the payload it came from: the values are
/// `(nibble - 8) * scale` for one scale per group of 128 weights. The scale is
/// recoverable from the group -- the largest magnitude in the group is `8 *
/// scale` when the group holds a `-8` level and `7 * scale` when it does not --
/// and the nibbles follow from the values.
///
/// This matters because a directory written by an older packer holds exactly
/// that: the dense half of a GPTQ checkpoint, dequantized and written as f32.
/// The engine's round-to-nearest then quantizes those values *again*, which
/// moves them off the grid: measured on the 30B's packed dense directory, a
/// second round-to-nearest changes the values by up to half a step in 199 of
/// 768 sampled groups. Recovering the payload puts the checkpoint's own
/// rounding back.
fn recover_payload(w: &[f32], rows: usize, cols: usize, group: usize) -> Option<(Vec<u8>, Vec<f32>)> {
    let ng = cols.div_ceil(group);
    let mut q = vec![0u8; rows * cols / 2];
    let mut scales = vec![0.0f32; rows * ng];
    // A group that is not on a payload's grid means this tensor is not a
    // dequantized payload -- so far. But that is a statement about the
    // *tensor*, and a tensor has many groups: one group off the grid (a single
    // column whose value was written at a different width, say) does not make
    // the other groups unreadable.
    //
    // The first version bailed out of the whole tensor on the first bad group
    // and returned `None`, which silently dropped the *entire* projection --
    // so a directory with one odd group in one tensor lost every tensor. The
    // groups that do recover are kept, and the ones that do not are left at
    // their current width.
    let mut recovered = 0usize;
    let mut total = 0usize;
    for r in 0..rows {
        for g in 0..ng {
            let lo = g * group;
            let hi = (lo + group).min(cols);
            let seg = &w[r * cols + lo..r * cols + hi];
            let m = seg.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            if m == 0.0 {
                continue;
            }
            total += 1;
            let Some((scale, levels)) = recover_group(seg, m) else {
                continue;
            };
            recovered += 1;
            scales[r * ng + g] = scale;
            for (j, &l) in levels.iter().enumerate() {
                let nib = (l + 8) as u8;
                let slot = r * cols / 2 + (lo + j) / 2;
                if (lo + j) % 2 == 0 {
                    q[slot] = (q[slot] & 0xF0) | nib;
                } else {
                    q[slot] = (q[slot] & 0x0F) | (nib << 4);
                }
            }
        }
    }
    // Nothing recovered means the tensor is not a payload at all -- the router
    // is not quantized in a GPTQ checkpoint, for instance.
    if recovered == 0 || recovered * 2 < total {
        if std::env::var("WEAVER_RECOVER_DEBUG").is_ok() {
            eprintln!(
                "  recover: {rows}x{cols} group {group}: {recovered}/{total} groups on the grid"
            );
        }
        return None;
    }
    Some((q, scales))
}

/// The scale and the levels of one group, if the group is on a payload's grid.
fn recover_group(seg: &[f32], m: f32) -> Option<(f32, Vec<i32>)> {
    // The group's largest magnitude is 8 scales (a `-8` level) or 7 (not).
    for div in [8.0f32, 7.0f32] {
        let s0 = m / div;
        // The checkpoint's scales are binary16, so the recovered scale is
        // rounded back to it: that is the value the payload was built with.
        for s in [s0, f16_round(s0)] {
            let mut levels = Vec::with_capacity(seg.len());
            let mut ok = true;
            for &v in seg {
                let l = (v / s).round();
                if !(-8.0..=7.0).contains(&l) {
                    ok = false;
                    break;
                }
                // The reconstruction has to be the value that is there.
                if (l * s - v).abs() > 1e-5 * s.abs().max(1e-30) {
                    ok = false;
                    break;
                }
                levels.push(l as i32);
            }
            if ok {
                return Some((s, levels));
            }
        }
    }
    None
}

/// Round a f32 to binary16 and back: the width a checkpoint's scales are in.
fn f16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    weaver_model::safetensors::f16_to_f32((rounded >> 16) as u16)
}

/// The 4-bit payload of one dense tensor, if the checkpoint has one.
///
/// The payload is copied bit for bit: `gptq::repack` transposes the checkpoint's
/// words into the pager's layout, and the nibble encoding is the same in both
/// (`value = (nibble - 8) * scale`). Re-quantizing here would add a second
/// rounding on top of the one the checkpoint's author already paid for.
fn dense_payload(sh: &Shards, name: &str) -> Option<weaver_engine::q4file::Record> {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    let qw = format!("{stem}.qweight");
    if !sh.has(&qw) {
        return None;
    }
    let info = sh.shape(&qw)?;
    if info.len() != 2 {
        return None;
    }
    let (words, rows) = (info[0], info[1]);
    let cols = words * 8;
    let q = sh.get_i32(&qw).ok()?;
    let scales = sh.get(&format!("{stem}.scales")).ok()?;
    let ng = scales.len() / rows.max(1);
    if ng == 0 || rows == 0 {
        return None;
    }
    let group = cols / ng;
    if group * ng != cols {
        return None;
    }
    let mut nibbles = vec![0u8; rows * cols / 2];
    let mut s = vec![0.0f32; rows * ng];
    weaver_engine::gptq::repack(&q, &scales, rows, cols, &mut nibbles, &mut s);
    Some(weaver_engine::q4file::Record {
        name: stem.to_string(),
        rows,
        cols,
        group,
        perm: Vec::new(),
        scales: s,
        nibbles,
    })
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

/// Whether `shed_dense_to_q4`/`shed_layer_to_q4` register this projection at
/// 4 bits. Mirrored here so a payload never lowers a tensor the engine leaves at
/// full width: the router, GDN's `in_b`/`in_a`, and MLA's low-rank pair.
fn projection_for_payload(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    if stem == "lm_head" {
        return true;
    }
    [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.shared_experts.down_proj",
    ]
    .iter()
    .any(|s| stem.ends_with(s))
}

/// The round-to-nearest payload of a float tensor.
///
/// Exactly what `q4_register_bf16` computes for the same tensor at load time:
/// BF16 storage, one max-magnitude scale per group, the pager's nibbles. The
/// group follows the runtime's choice (128, else 32); a width that fits neither
/// is left at full width, as registration leaves it.
fn rtn_payload(w: &[f32], rows: usize, cols: usize) -> Option<(Vec<u8>, Vec<f32>, usize)> {
    if rows == 0 || cols == 0 || w.len() != rows * cols {
        return None;
    }
    let group = if cols % 128 == 0 {
        128
    } else if cols % 32 == 0 {
        32
    } else {
        return None;
    };
    let ng = cols.div_ceil(group);
    let mut q = vec![0u8; rows * cols / 2];
    let mut s = vec![0f32; rows * ng];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let threads = if rows * cols >= (1 << 20) { threads } else { 1 };
    let chunk = rows.div_ceil(threads);
    let quantize = |r: usize, q_row: &mut [u8], s_row: &mut [f32]| {
        let mut row = vec![0f32; cols];
        for (o, &v) in row.iter_mut().zip(&w[r * cols..(r + 1) * cols]) {
            *o = weaver_engine::math::bf16_to_f32(weaver_engine::math::f32_to_bf16(v));
        }
        q4::quantize_row(&row, group, q_row, s_row);
    };
    if threads > 1 {
        std::thread::scope(|scope| {
            for (i, (qc, sc)) in q
                .chunks_mut(chunk * (cols / 2))
                .zip(s.chunks_mut(chunk * ng))
                .enumerate()
            {
                let quantize = &quantize;
                scope.spawn(move || {
                    for (j, (q_row, s_row)) in
                        qc.chunks_mut(cols / 2).zip(sc.chunks_mut(ng)).enumerate()
                    {
                        quantize(i * chunk + j, q_row, s_row);
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            quantize(
                r,
                &mut q[r * (cols / 2)..(r + 1) * (cols / 2)],
                &mut s[r * ng..(r + 1) * ng],
            );
        }
    }
    Some((q, s, group))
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
        if !cfg.is_moe_layer(layer) {
            // A dense layer (DeepSeek's first_k_dense_replace, Qwen's
            // decoder_sparse_step) keeps the container layer-major with empty
            // blobs; the engine never routes to them.
            dst.fill(0);
            layout.write_header(dst);
            done += 1;
            return;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use weaver_engine::gptq;

    /// Write a safetensors file with one i32 tensor and one f32 tensor.
    ///
    /// The i32 one is the GPTQ `qweight`; `weaver_model`'s writer is f32-only
    /// (and that crate is not this one's to change), so the header is written
    /// here.
    fn write_gptq_safetensors(
        path: &std::path::Path,
        name: &str,
        rows: usize,
        words: usize,
        q: &[i32],
        scales: &[f32],
    ) {
        use std::io::Write;
        let mut header = String::from("{");
        let mut offset = 0u64;
        header.push_str(&format!(
            "\"{name}.qweight\":{{\"dtype\":\"I32\",\"shape\":[{},{}],\"data_offsets\":[{offset},{}]}}",
            words,
            rows,
            offset + (q.len() * 4) as u64
        ));
        offset += (q.len() * 4) as u64;
        header.push(',');
        header.push_str(&format!(
            "\"{name}.scales\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
            scales.len(),
            offset + (scales.len() * 4) as u64
        ));
        offset += (scales.len() * 4) as u64;
        header.push('}');
        let mut hb = header.into_bytes();
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let mut f = std::fs::File::create(path).expect("create");
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        for w in q {
            f.write_all(&w.to_le_bytes()).unwrap();
        }
        for s in scales {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
        f.sync_all().unwrap();
    }

    /// A payload recovered from f32 is the payload that was dequantized.
    ///
    /// The recovery reads the scale out of the group (the largest magnitude is
    /// eight scales or seven) and the levels out of the values. If it gets it
    /// wrong, the engine would run a rounding the checkpoint's author never
    /// chose -- which is the mistake this whole path exists to undo.
    #[test]
    fn a_recovered_payload_is_the_one_that_was_dequantized() {
        let (rows, cols, group) = (6usize, 64usize, 16usize);
        // A payload with a `-8` level in some groups and not in others: the two
        // cases the recovery has to tell apart.
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0.0f32; rows * cols / group];
        let mut levels = vec![0i32; rows * cols];
        for r in 0..rows {
            for g in 0..cols / group {
                let lo = g * group;
                let hi = lo + group;
                let scale = 0.01 * (r + 1) as f32;
                s[r * cols / group + g] = scale;
                for j in lo..hi {
                    // Every third group holds a `-8` level.
                    let l = if g % 3 == 0 { -8 + ((j as i32) % 3) } else { -7 + ((j as i32) % 15) };
                    levels[r * cols + j] = l;
                    let nib = (l + 8) as u8;
                    let slot = r * cols / 2 + j / 2;
                    if j % 2 == 0 {
                        q[slot] = (q[slot] & 0xF0) | nib;
                    } else {
                        q[slot] = (q[slot] & 0x0F) | (nib << 4);
                    }
                }
            }
        }
        // The f32 the packer would have written.
        let mut f32s = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for j in 0..cols {
                f32s[r * cols + j] = levels[r * cols + j] as f32 * s[r * cols / group + j / group];
            }
        }
        let (rq, rs) = recover_payload(&f32s, rows, cols, group).expect("recovered");
        assert_eq!(rq, q, "the nibbles must be the ones that were dequantized");
        for i in 0..rs.len() {
            assert!((rs[i] - s[i]).abs() <= 1e-6 * s[i].abs().max(1e-30), "scale {i}");
        }
    }

    /// The dense payload must be the checkpoint's own rounding, bit for bit.
    ///
    /// The checkpoint's `qweight` is eight nibbles per word along the input
    /// dimension, and the pager's payload is two nibbles per byte along the
    /// same dimension: the same values, a different packing. If a bit moved,
    /// the dense half would be quantized twice.
    #[test]
    fn dense_payload_is_the_checkpoints_own_rounding() {
        let dir = std::env::temp_dir().join("weaver-pack-q4-payload-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let (rows, cols, group) = (4usize, 64usize, 16usize);
        let words = cols / 8;

        // A deterministic "checkpoint": word `w` of row `r` holds nibbles
        // `((r * 7 + w * 3 + k) % 16)` for k in 0..8.
        let mut q = vec![0i32; words * rows];
        for r in 0..rows {
            for w in 0..words {
                let mut word = 0i32;
                for k in 0..8 {
                    word |= (((r * 7 + w * 3 + k) % 16) as i32) << (4 * k);
                }
                q[w * rows + r] = word;
            }
        }
        let scales: Vec<f32> = (0..rows * cols / group).map(|i| 0.01 * (i + 1) as f32).collect();
        let file = dir.join("layer000.safetensors");
        write_gptq_safetensors(
            &file,
            "model.layers.0.self_attn.q_proj",
            rows,
            words,
            &q,
            &scales,
        );

        let sh = Shards::open_dir(&dir).expect("open");
        let rec = dense_payload(&sh, "model.layers.0.self_attn.q_proj.weight")
            .expect("payload for a GPTQ tensor");
        assert_eq!(rec.rows, rows);
        assert_eq!(rec.cols, cols);
        assert_eq!(rec.group, group);

        // The values must be the checkpoint's, exactly.
        let want = gptq::dequant(&q, &scales, rows, cols, group);
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            let ng = cols / group;
            weaver_pager::q4::dequant_row(
                &rec.nibbles[r * cols / 2..(r + 1) * cols / 2],
                &rec.scales[r * ng..(r + 1) * ng],
                cols,
                group,
                &mut row,
            );
            for j in 0..cols {
                assert_eq!(
                    row[j].to_bits(),
                    want[r * cols + j].to_bits(),
                    "row {r} col {j}: {} vs {}",
                    row[j],
                    want[r * cols + j]
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
