//! The real 35B hybrid MoE (Ornith, IQ4_XS), when it is on this machine. Only
//! metadata, tensor names and a handful of small dense tensors are touched: the
//! 35B is never loaded.

use super::*;

fn ornith_gguf() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("WEAVER_ORNITH_GGUF") {
        return Some(PathBuf::from(p));
    }
    let snaps = PathBuf::from(std::env::var_os("HOME")?)
        .join(".cache/huggingface/hub/models--bartowski--Ornith-1.5-35B-A3B-GGUF/snapshots");
    for snap in std::fs::read_dir(snaps).ok()?.flatten() {
        for f in std::fs::read_dir(snap.path()).ok()?.flatten() {
            if f.path().extension().is_some_and(|x| x == "gguf") {
                return Some(f.path());
            }
        }
    }
    None
}

#[test]
fn ornith_35b_name_map_covers_every_tensor_and_config_matches_weavers() {
    let Some(f) = ornith_gguf() else {
        eprintln!("skipped: no Ornith GGUF");
        return;
    };
    let dir = std::env::temp_dir().join(format!("weaver-gguf-test-{}-ornith", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let t = std::time::Instant::now();
    let rep = import(&f, &dir).unwrap();
    let secs = t.elapsed().as_secs_f64();
    eprintln!("ornith import {secs:.2}s, warnings {:?}", rep.warnings);
    assert!(secs < 2.0, "import took {secs}s");

    let got = ArchConfig::from_dir(&dir).unwrap();
    got.validate().unwrap();
    // `WEAVER_ORNITH_DENSE` points at a packed dense half elsewhere (a worktree
    // has no `target/ornith35b` of its own).
    let theirs = std::env::var_os("WEAVER_ORNITH_DENSE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join("ornith35b/dense"));
    if theirs.join("config.json").is_file() {
        // `by_name` records where a value came from, not the value: the GGUF
        // states `norm_topk_prob`, Ornith's config.json leaves it to the name.
        let mut theirs_cfg = ArchConfig::from_dir(&theirs).unwrap();
        let mut got = got.clone();
        got.by_name.clear();
        theirs_cfg.by_name.clear();
        assert_eq!(got, theirs_cfg, "config vs target/ornith35b/dense");
        eprintln!("ornith: synthesized config equals {}", theirs.display());
    } else {
        eprintln!("(no ornith35b/dense/config.json to compare with)");
    }
    assert_eq!(got.n_layers, 40);
    assert_eq!(got.linear_layers.iter().filter(|l| **l).count(), 30);

    let sh = Shards::open_dir(&dir).unwrap();
    let store = sh.gguf().unwrap();
    assert!(store.unmapped().is_empty(), "unmapped GGUF tensors: {:?}", store.unmapped());
    let names = sh.all_names();
    eprintln!("ornith: {} GGUF tensors, {} HF names served", store.gguf().tensors().len(), names.len());

    // Every name the engine asks for exists: the dense loader, the experts of
    // every layer, and the MTP head.
    let has = |n: &str| assert!(sh.has(n), "missing {n}");
    has("model.embed_tokens.weight");
    has("model.norm.weight");
    has("lm_head.weight");
    for i in 0..got.n_layers {
        let p = format!("model.layers.{i}");
        has(&format!("{p}.input_layernorm.weight"));
        has(&format!("{p}.post_attention_layernorm.weight"));
        has(&format!("{p}.mlp.gate.weight"));
        has(&format!("{p}.mlp.shared_expert.gate_proj.weight"));
        has(&format!("{p}.mlp.shared_expert_gate.weight"));
        for e in [0, got.n_experts - 1] {
            for pr in ["gate_proj", "up_proj", "down_proj"] {
                has(&format!("{p}.mlp.experts.{e}.{pr}.weight"));
            }
        }
        if got.linear_layers[i] {
            for s in [
                "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
                "conv1d.weight", "dt_bias", "A_log", "norm.weight", "out_proj.weight",
            ] {
                has(&format!("{p}.linear_attn.{s}"));
            }
        } else {
            for s in ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"] {
                has(&format!("{p}.self_attn.{s}"));
            }
        }
    }
    for s in [
        "fc.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "norm.weight",
        "layers.0.self_attn.q_proj.weight", "layers.0.mlp.experts.255.down_proj.weight",
    ] {
        has(&format!("mtp.{s}"));
    }

    // Shapes are the HF ones.
    let h = got.hidden;
    assert_eq!(sh.shape("model.layers.0.linear_attn.conv1d.weight"), Some(vec![8192, 1, 4]));
    assert_eq!(sh.shape("model.layers.0.linear_attn.in_proj_qkv.weight"), Some(vec![8192, h]));
    assert_eq!(sh.shape("model.layers.3.self_attn.q_proj.weight"), Some(vec![8192, h]));
    assert_eq!(sh.shape("model.layers.5.mlp.experts.17.down_proj.weight"), Some(vec![h, 512]));
    assert_eq!(sh.shape("model.layers.5.mlp.shared_expert_gate.weight"), Some(vec![1, h]));

    // Spot-check values: finite and of a plausible size. A tensor type the
    // reader cannot decode is reported rather than failed.
    let mut read = 0;
    for n in [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.norm.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.3.self_attn.k_proj.weight",
        "model.layers.3.self_attn.q_norm.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.7.mlp.experts.200.up_proj.weight",
        "model.layers.7.mlp.experts.200.down_proj.weight",
        "mtp.fc.weight",
        "mtp.norm.weight",
    ] {
        match sh.get(n) {
            Ok(v) => {
                assert!(v.iter().all(|x| x.is_finite()), "{n}: non-finite");
                let rms = (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
                eprintln!("  {n}: {} values, rms {rms:.4} ({})", v.len(), store.source_of(n).unwrap());
                assert!(rms > 1e-6 && rms < 50.0, "{n}: implausible rms {rms}");
                read += 1;
            }
            Err(e) => eprintln!("  {n}: not read ({e})"),
        }
    }
    assert!(read >= 8, "only {read} spot checks could be read");
    // The same model's original tensors are on this machine as safetensors
    // (`target/ornith35b`): the GGUF, through the inverse transforms, must be
    // that checkpoint up to quantization. A wrong V-head regroup, a missed `+1`
    // or a wrong `A_log` shows up here as an error of order one.
    let orig = if theirs.join("layer000.safetensors").is_file() { Some(Shards::open_dir(&theirs).unwrap()) } else { None };
    if let Some(orig) = orig {
        let mut compared = 0;
        let rel = |a: &[f32], b: &[f32]| {
            let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
            (num / den.max(1e-30)).sqrt()
        };
        let mut check = |n: &str, tol: f64| {
            let orig_name = n.replacen("model.", &orig.prefix().to_string(), 1);
            let (Ok(a), Ok(b)) = (sh.get(n), orig.get(&orig_name)) else {
                eprintln!("  vs original: {n}: skipped (not readable)");
                return;
            };
            let e = rel(&a, &b);
            eprintln!("  vs original: {n}: relative error {e:.2e} (limit {tol:.0e})");
            assert!(e <= tol, "{n}: relative error {e} against the original checkpoint");
            compared += 1;
        };
        // Stored as f32 in the GGUF: equal to bf16 precision.
        for n in [
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.norm.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.3.self_attn.q_norm.weight",
            "model.layers.3.self_attn.k_norm.weight",
            "model.layers.17.linear_attn.A_log",
            "model.layers.17.linear_attn.conv1d.weight",
        ] {
            check(n, 1e-5);
        }
        // Q8_0 and below: up to quantization.
        for n in [
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
        ] {
            check(n, 0.01);
        }
        for n in [
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.7.mlp.experts.200.up_proj.weight",
        ] {
            check(n, 0.25);
        }
        assert!(compared >= 15, "only {compared} tensors compared with the original");
    }

    // `A_log` is a log of a positive rate: `exp` of it is a sane decay base.
    let a = sh.get("model.layers.0.linear_attn.A_log").unwrap();
    assert_eq!(a.len(), 32);
    assert!(a.iter().all(|x| x.exp() > 0.0 && x.exp() < 100.0), "A_log {a:?}");
}
