//! Checkpoint access and per-family tensor-name resolution.
//!
//! Names are the only place a family leaks into the engine. Every lookup here is
//! a list of accepted spellings, grounded in what the real checkpoints contain:
//!
//! | role | spellings |
//! |---|---|
//! | router | `mlp.gate.weight`, `mlp.router.weight` |
//! | experts | fused `mlp.experts.gate_up_proj` `[E,2I,H]`, or `mlp.experts.{e}.gate_proj.weight` |
//! | shared expert | `mlp.shared_expert.*`, `mlp.shared_experts.*` |
//! | MLA | `q_a_proj`/`q_b_proj`/`kv_a_proj_with_mqa`/`kv_b_proj` |
//!
//! Anything not consumed is reported by [`Shards::unused`] rather than silently
//! ignored — an unconsumed tensor usually means a mis-detected architecture.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};

use weaver_model::safetensors::SafeTensors;

use crate::attn::{Attn, Gdn, Gqa, Mla};
use crate::cfg::{ArchConfig, AttnKind, LayerKind};
use crate::moe::{DenseMlp, Mlp, MoEParams};
use crate::math::W;
use crate::model::Layer;

pub struct Shards {
    list: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    used: RefCell<HashSet<String>>,
    /// `model.` for a plain checkpoint, `model.language_model.` for a multimodal
    /// one whose text stack is nested. Detected once, in `open_dir`.
    prefix: String,
}

impl Shards {
    pub fn open_dir(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref();
        let mut paths: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("no *.safetensors in {}", dir.display())));
        }
        let mut list = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (i, p) in paths.iter().enumerate() {
            let st = SafeTensors::open(p)?;
            for n in st.names() {
                index.insert(n.to_string(), i);
            }
            list.push(st);
        }
        // A multimodal checkpoint nests the text stack under
        // `model.language_model.`; a plain one keeps it under `model.`. Detect that
        // once here instead of spelling both names at every lookup.
        let prefix = if index.keys().any(|k| k.starts_with("model.language_model.")) {
            "model.language_model."
        } else {
            "model."
        };
        Ok(Self {
            list,
            index,
            used: RefCell::new(HashSet::new()),
            prefix: prefix.to_string(),
        })
    }

    /// Open `dir` but resolve layer names under `prefix` instead of the detected
    /// one. The multi-token-prediction module ships as `mtp.layers.0.*`, the
    /// same suffixes as a decoder layer, so the layer loader reads it unchanged.
    pub fn open_dir_with_prefix(dir: impl AsRef<Path>, prefix: &str) -> io::Result<Self> {
        let mut sh = Self::open_dir(dir)?;
        sh.prefix = prefix.to_string();
        Ok(sh)
    }

    /// Tensor-name prefix of the text stack (`model.` or `model.language_model.`).
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn find(&self, cands: &[String]) -> Option<String> {
        cands.iter().find(|c| self.index.contains_key(*c)).cloned()
    }

    pub fn get(&self, name: &str) -> io::Result<Vec<f32>> {
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        self.used.borrow_mut().insert(name.to_string());
        self.list[i].read_f32(name)
    }

    pub fn opt(&self, cands: &[String]) -> Option<Vec<f32>> {
        self.find(cands).and_then(|n| self.get(&n).ok())
    }

    pub fn require(&self, cands: &[String], what: &str) -> io::Result<Vec<f32>> {
        match self.find(cands) {
            Some(n) => self.get(&n),
            None => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing {what}; tried {cands:?}"),
            )),
        }
    }

    /// Paths of the shard files, sorted.
    pub fn paths(&self) -> Vec<PathBuf> {
        self.list.iter().map(|s| s.path().to_path_buf()).collect()
    }

    /// Every tensor name in the checkpoint, sorted.
    pub fn all_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .list
            .iter()
            .flat_map(|s| s.names().map(|n| n.to_string()))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Integer tensor, verbatim. GPTQ packs its 4-bit weights into int32 words,
    /// so a repacker needs the raw values, not an f32 conversion.
    pub fn get_i32(&self, name: &str) -> io::Result<Vec<i32>> {
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        self.used.borrow_mut().insert(name.to_string());
        self.list[i].read_i32(name)
    }

    pub fn dtype(&self, name: &str) -> Option<weaver_model::safetensors::DType> {
        self.index.get(name).and_then(|&i| self.list[i].dtype(name))
    }

    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.index.get(name).and_then(|&i| self.list[i].info(name)).map(|t| t.shape.clone())
    }

    /// Tensors present in the checkpoint that no lookup asked for.
    pub fn unused(&self) -> Vec<String> {
        let used = self.used.borrow();
        let mut v: Vec<String> = self
            .list
            .iter()
            .flat_map(|s| s.names().map(|n| n.to_string()))
            .filter(|n| !used.contains(n))
            .collect();
        v.sort();
        v.dedup();
        v
    }
}

fn names(sh: &Shards, layer: usize, suffixes: &[&str]) -> Vec<String> {
    suffixes.iter().map(|s| format!("{}layers.{layer}.{s}", sh.prefix())).collect()
}

fn expect(name: &str, got: usize, want: usize) -> io::Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: {got} elements, expected {want}"),
        ))
    }
}

fn shared_mlp(sh: &Shards, cfg: &ArchConfig, i: usize) -> io::Result<Option<DenseMlp>> {
    let g = sh.find(&names(sh, i, &["mlp.shared_expert.gate_proj.weight", "mlp.shared_experts.gate_proj.weight"]));
    let Some(g) = g else { return Ok(None) };
    let stem = if g.contains("shared_experts") { "mlp.shared_experts" } else { "mlp.shared_expert" };
    let gate = W::load(sh.get(&g)?);
    let up = W::load(sh.require(&names(sh, i, &[&format!("{stem}.up_proj.weight")]), "shared up_proj")?);
    let down = W::load(sh.require(&names(sh, i, &[&format!("{stem}.down_proj.weight")]), "shared down_proj")?);
    expect("shared gate", gate.len(), cfg.shared_intermediate * cfg.hidden)?;
    Ok(Some(DenseMlp { gate, up, down }))
}

pub fn load_layer(sh: &Shards, cfg: &ArchConfig, i: usize) -> io::Result<Layer> {
    let input_norm = sh.require(&names(sh, i, &["input_layernorm.weight"]), "input_layernorm")?;
    let post_norm = sh.require(&names(sh, i, &["post_attention_layernorm.weight"]), "post_attention_layernorm")?;

    let attn = match cfg.layer_kind(i) {
        LayerKind::Linear => {
            let in_qkv = W::load(sh.require(&names(sh, i, &["linear_attn.in_proj_qkv.weight"]), "in_proj_qkv")?);
            let in_z = W::load(sh.require(&names(sh, i, &["linear_attn.in_proj_z.weight"]), "in_proj_z")?);
            let in_b = W::load(sh.require(&names(sh, i, &["linear_attn.in_proj_b.weight"]), "in_proj_b")?);
            let in_a = W::load(sh.require(&names(sh, i, &["linear_attn.in_proj_a.weight"]), "in_proj_a")?);
            let conv = sh.require(&names(sh, i, &["linear_attn.conv1d.weight"]), "conv1d")?;
            let dt_bias = sh.require(&names(sh, i, &["linear_attn.dt_bias"]), "dt_bias")?;
            let a_log = sh.require(&names(sh, i, &["linear_attn.A_log"]), "A_log")?;
            let norm = sh.require(&names(sh, i, &["linear_attn.norm.weight"]), "linear norm")?;
            let out_proj =
                W::load(sh.require(&names(sh, i, &["linear_attn.out_proj.weight"]), "linear out_proj")?);
            let kd = cfg.lin_k_heads * cfg.lin_k_dim;
            let vd = cfg.lin_v_heads * cfg.lin_v_dim;
            expect("in_proj_qkv", in_qkv.len(), (2 * kd + vd) * cfg.hidden)?;
            expect("in_proj_z", in_z.len(), vd * cfg.hidden)?;
            expect("in_proj_b", in_b.len(), cfg.lin_v_heads * cfg.hidden)?;
            expect("in_proj_a", in_a.len(), cfg.lin_v_heads * cfg.hidden)?;
            expect("conv1d", conv.len(), (2 * kd + vd) * cfg.lin_conv)?;
            expect("dt_bias", dt_bias.len(), cfg.lin_v_heads)?;
            expect("A_log", a_log.len(), cfg.lin_v_heads)?;
            expect("linear norm", norm.len(), cfg.lin_v_dim)?;
            expect("linear out_proj", out_proj.len(), cfg.hidden * vd)?;
            Attn::Gdn(Gdn { in_qkv, in_z, in_b, in_a, conv, dt_bias, a_log, norm, out_proj })
        }
        LayerKind::Full => match cfg.kind {
        AttnKind::Mla => {
            let q_a = W::load(sh.require(&names(sh, i, &["self_attn.q_a_proj.weight"]), "q_a_proj")?);
            let q_a_norm = sh.require(&names(sh, i, &["self_attn.q_a_layernorm.weight"]), "q_a_layernorm")?;
            let q_b = W::load(sh.require(&names(sh, i, &["self_attn.q_b_proj.weight"]), "q_b_proj")?);
            let kv_a = W::load(sh.require(&names(sh, i, &["self_attn.kv_a_proj_with_mqa.weight"]), "kv_a_proj_with_mqa")?);
            let kv_a_norm = sh.require(&names(sh, i, &["self_attn.kv_a_layernorm.weight"]), "kv_a_layernorm")?;
            let kv_b = W::load(sh.require(&names(sh, i, &["self_attn.kv_b_proj.weight"]), "kv_b_proj")?);
            let o = W::load(sh.require(&names(sh, i, &["self_attn.o_proj.weight"]), "o_proj")?);
            expect("q_a_proj", q_a.len(), cfg.q_lora * cfg.hidden)?;
            expect("q_b_proj", q_b.len(), cfg.n_heads * (cfg.qk_nope + cfg.qk_rope) * cfg.q_lora)?;
            expect("kv_a_proj_with_mqa", kv_a.len(), (cfg.kv_lora + cfg.qk_rope) * cfg.hidden)?;
            expect("kv_b_proj", kv_b.len(), cfg.n_heads * (cfg.qk_nope + cfg.v_head) * cfg.kv_lora)?;
            expect("o_proj", o.len(), cfg.hidden * cfg.n_heads * cfg.v_head)?;
            Attn::Mla(Mla { q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b, o })
        }
        AttnKind::Gqa => {
            let q = W::load(sh.require(&names(sh, i, &["self_attn.q_proj.weight"]), "q_proj")?);
            let k = W::load(sh.require(&names(sh, i, &["self_attn.k_proj.weight"]), "k_proj")?);
            let v = W::load(sh.require(&names(sh, i, &["self_attn.v_proj.weight"]), "v_proj")?);
            let o = W::load(sh.require(&names(sh, i, &["self_attn.o_proj.weight"]), "o_proj")?);
            let qw = if cfg.attn_output_gate { 2 * cfg.q_dim() } else { cfg.q_dim() };
            expect("q_proj", q.len(), qw * cfg.hidden)?;
            expect("k_proj", k.len(), cfg.kv_dim() * cfg.hidden)?;
            expect("v_proj", v.len(), cfg.kv_dim() * cfg.hidden)?;
            expect("o_proj", o.len(), cfg.hidden * cfg.q_dim())?;
            Attn::Gqa(Gqa {
                q_b: sh.opt(&names(sh, i, &["self_attn.q_proj.bias"])),
                k_b: sh.opt(&names(sh, i, &["self_attn.k_proj.bias"])),
                v_b: sh.opt(&names(sh, i, &["self_attn.v_proj.bias"])),
                q_norm: sh.opt(&names(sh, i, &["self_attn.q_norm.weight"])),
                k_norm: sh.opt(&names(sh, i, &["self_attn.k_norm.weight"])),
                q,
                k,
                v,
                o,
            })
        }
        },
    };

    let router = sh.find(&names(sh, i, &["mlp.gate.weight", "mlp.router.weight"]));
    let mlp = if cfg.is_moe_layer(i) && router.is_some() {
        let gate = sh.get(router.as_ref().unwrap())?;
        expect("router", gate.len(), cfg.n_experts * cfg.hidden)?;
        Mlp::Moe(MoEParams {
            gate,
            gate_bias: sh.opt(&names(sh, i, &["mlp.gate.bias", "mlp.e_score_correction_bias"])),
            n_experts: cfg.n_experts,
            top_k: cfg.top_k,
            inter: cfg.moe_intermediate,
            scoring: cfg.scoring,
            norm_topk: cfg.norm_topk_prob,
            scale: cfg.routed_scaling,
            n_group: cfg.n_group,
            topk_group: cfg.topk_group,
            shared: shared_mlp(sh, cfg, i)?,
            shared_gate: sh.opt(&names(sh, i, &["mlp.shared_expert_gate.weight"])),
        })
    } else {
        let gate = W::load(sh.require(&names(sh, i, &["mlp.gate_proj.weight"]), "mlp.gate_proj")?);
        let up = W::load(sh.require(&names(sh, i, &["mlp.up_proj.weight"]), "mlp.up_proj")?);
        let down = W::load(sh.require(&names(sh, i, &["mlp.down_proj.weight"]), "mlp.down_proj")?);
        Mlp::Dense(DenseMlp { gate, up, down })
    };

    let mut layer = Layer { input_norm, post_norm, attn, mlp };
    if cfg.zero_centered_norm {
        // Qwen3.5 stores norm weights around zero and applies `x * (1 + w)`.
        // Folding the 1 in here keeps every consumer at `x * w`. The GDN gated
        // norm is *not* shifted: it is a plain weight initialized to ones.
        fold_one(&mut layer.input_norm);
        fold_one(&mut layer.post_norm);
        if let Attn::Gqa(g) = &mut layer.attn {
            if let Some(w) = &mut g.q_norm {
                fold_one(w);
            }
            if let Some(w) = &mut g.k_norm {
                fold_one(w);
            }
        }
    }
    Ok(layer)
}

fn fold_one(w: &mut [f32]) {
    for v in w.iter_mut() {
        *v += 1.0;
    }
}

/// One layer's routed experts, packed as `gate ++ up ++ down` per expert.
pub fn load_experts(sh: &Shards, cfg: &ArchConfig, i: usize) -> io::Result<Vec<f32>> {
    let (e, hidden, inter) = (cfg.n_experts, cfg.hidden, cfg.moe_intermediate);
    let per = 3 * hidden * inter;

    // Fused layout: gate_up_proj [E, 2I, H] with gate first, then up.
    if let Some(gu_name) = sh.find(&names(sh, i, &["mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight"])) {
        let gu = sh.get(&gu_name)?;
        let dn = sh.require(&names(sh, i, &["mlp.experts.down_proj", "mlp.experts.down_proj.weight"]), "experts.down_proj")?;
        expect("experts.gate_up_proj", gu.len(), e * 2 * inter * hidden)?;
        expect("experts.down_proj", dn.len(), e * hidden * inter)?;
        let mut out = vec![0.0f32; e * per];
        let ih = inter * hidden;
        for x in 0..e {
            let base = x * per;
            out[base..base + ih].copy_from_slice(&gu[x * 2 * ih..x * 2 * ih + ih]);
            out[base + ih..base + 2 * ih].copy_from_slice(&gu[x * 2 * ih + ih..x * 2 * ih + 2 * ih]);
            out[base + 2 * ih..base + per].copy_from_slice(&dn[x * ih..x * ih + ih]);
        }
        return Ok(out);
    }

    // Per-expert layout, e.g. `mlp.experts.3.gate_proj.weight`.
    let mut out = vec![0.0f32; e * per];
    for x in 0..e {
        let suffix = format!("mlp.experts.{x}");
        let gate = sh.require(&names(sh, i, &[&format!("{suffix}.gate_proj.weight")]), "expert gate_proj")?;
        let up = sh.require(&names(sh, i, &[&format!("{suffix}.up_proj.weight")]), "expert up_proj")?;
        let down = sh.require(&names(sh, i, &[&format!("{suffix}.down_proj.weight")]), "expert down_proj")?;
        let base = x * per;
        out[base..base + inter * hidden].copy_from_slice(&gate);
        out[base + inter * hidden..base + 2 * inter * hidden].copy_from_slice(&up);
        out[base + 2 * inter * hidden..base + per].copy_from_slice(&down);
    }
    Ok(out)
}
