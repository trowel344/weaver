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
use crate::gguf_map::GgufStore;
use crate::moe::{DenseMlp, Mlp, MoEParams};
use crate::math::{Q4Weight, W};
use crate::model::Layer;

pub struct Shards {
    list: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    used: RefCell<HashSet<String>>,
    /// Projections carried by `dense_payload.wvq4`, keyed by stem. A payload is
    /// consumed instead of reading the F32 tensor it replaces: the dense half of
    /// the 122B is 23 GB on disk and 3.4 GB as a payload.
    payload: RefCell<HashMap<String, crate::q4file::Record>>,
    /// Bytes read from the shard files since open, for `WEAVER_DEBUG_LOAD`.
    read_bytes: std::cell::Cell<u64>,
    /// `model.` for a plain checkpoint, `model.language_model.` for a multimodal
    /// one whose text stack is nested. Detected once, in `open_dir`.
    prefix: String,
    /// A GGUF file standing in for the safetensors shards: every name below is
    /// then served by inverting the converter's transforms ([`GgufStore`]).
    gguf: Option<GgufStore>,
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
            if let Some(g) = find_gguf(dir)? {
                let store = GgufStore::open(&g)?;
                return Ok(Self {
                    list: Vec::new(),
                    index: HashMap::new(),
                    used: RefCell::new(HashSet::new()),
                    payload: RefCell::new(HashMap::new()),
                    read_bytes: std::cell::Cell::new(0),
                    prefix: "model.".to_string(),
                    gguf: Some(store),
                });
            }
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("no *.safetensors or *.gguf in {}", dir.display())));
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
            payload: RefCell::new(HashMap::new()),
            read_bytes: std::cell::Cell::new(0),
            prefix: prefix.to_string(),
            gguf: None,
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
        self.index.contains_key(name) || self.gguf.as_ref().is_some_and(|g| g.has(name))
    }

    pub fn find(&self, cands: &[String]) -> Option<String> {
        cands.iter().find(|c| self.has(c)).cloned()
    }

    /// The GGUF behind this checkpoint, when it is one.
    pub fn gguf(&self) -> Option<&GgufStore> {
        self.gguf.as_ref()
    }

    fn get_gguf(&self, g: &GgufStore, name: &str) -> io::Result<Vec<f32>> {
        let v = g.get(name)?;
        self.used.borrow_mut().insert(name.to_string());
        self.read_bytes.set(self.read_bytes.get() + (v.len() * 4) as u64);
        Ok(v)
    }

    pub fn get(&self, name: &str) -> io::Result<Vec<f32>> {
        if let Some(g) = &self.gguf {
            return self.get_gguf(g, name);
        }
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        self.used.borrow_mut().insert(name.to_string());
        let v = self.list[i].read_f32(name)?;
        self.read_bytes.set(self.read_bytes.get() + (v.len() * 4) as u64);
        Ok(v)
    }

    /// Bytes read from the shard files, for the load report.
    pub fn read_bytes(&self) -> u64 {
        self.read_bytes.get()
    }

    pub fn opt(&self, cands: &[String]) -> Option<Vec<f32>> {
        self.find(cands).and_then(|n| self.get(&n).ok())
    }

    /// Arm the projections carried by a `dense_payload.wvq4` file.
    ///
    /// The payload is the same 4-bit rounding the loader would compute from the
    /// dense tensors, saved once. Reading it instead of those tensors is the
    /// difference between a 23 GB and a 3.4 GB load on the 122B.
    pub fn use_payload(&self, path: &Path) -> io::Result<usize> {
        let records = crate::q4file::read(path)?;
        let mut p = self.payload.borrow_mut();
        for r in records {
            let name = r.name.clone();
            p.insert(name, r);
        }
        Ok(p.len())
    }

    /// A projection at host storage width, straight from the checkpoint.
    ///
    /// A payload record, when present, replaces the tensor outright. Otherwise,
    /// with `WEAVER_HOST_BF16=1`, a BF16 tensor is copied out as the 16-bit words
    /// it is stored as, instead of widening every value to f32 and narrowing it
    /// back in `W::load`. The round trip is exact, and it was the single largest
    /// cost of loading a large dense half: the 4B spent ~11 s on 9.3 GB of it.
    pub fn get_proj(&self, name: &str) -> io::Result<W> {
        self.used.borrow_mut().insert(name.to_string());
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        if let Some(r) = self.payload.borrow_mut().remove(stem) {
            return Ok(W::Q4(Q4Weight::with_perm(
                r.nibbles, r.scales, r.rows, r.cols, r.group, r.perm,
            )));
        }
        if let Some(g) = &self.gguf {
            return Ok(W::load(self.get_gguf(g, name)?));
        }
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        let st = &self.list[i];
        if crate::math::host_bf16() {
            if let Ok(v) = st.read_bf16(name) {
                self.read_bytes.set(self.read_bytes.get() + (v.len() * 2) as u64);
                return Ok(W::Bf16(v));
            }
        }
        let v = st.read_f32(name)?;
        self.read_bytes.set(self.read_bytes.get() + (v.len() * 4) as u64);
        Ok(W::load(v))
    }

    pub fn require_proj(&self, cands: &[String], what: &str) -> io::Result<W> {
        match self.find(cands) {
            Some(n) => self.get_proj(&n),
            None => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing {what}; tried {cands:?}"),
            )),
        }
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
        if let Some(g) = &self.gguf {
            return vec![g.gguf().path().to_path_buf()];
        }
        self.list.iter().map(|s| s.path().to_path_buf()).collect()
    }

    /// Every tensor name in the checkpoint, sorted.
    pub fn all_names(&self) -> Vec<String> {
        if let Some(g) = &self.gguf {
            return g.names();
        }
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
        if self.gguf.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{name}: a GGUF has no integer tensors")));
        }
        let i = *self
            .index
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        self.used.borrow_mut().insert(name.to_string());
        self.list[i].read_i32(name)
    }

    pub fn dtype(&self, name: &str) -> Option<weaver_model::safetensors::DType> {
        if let Some(g) = &self.gguf {
            // Dequantized on read: callers see f32.
            return g.has(name).then_some(weaver_model::safetensors::DType::F32);
        }
        self.index.get(name).and_then(|&i| self.list[i].dtype(name))
    }

    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        if let Some(g) = &self.gguf {
            return g.shape(name);
        }
        self.index.get(name).and_then(|&i| self.list[i].info(name)).map(|t| t.shape.clone())
    }

    /// Tensors present in the checkpoint that no lookup asked for.
    pub fn unused(&self) -> Vec<String> {
        let used = self.used.borrow();
        if let Some(g) = &self.gguf {
            // The `mtp.*` head has its own loader (`Mtp::load`), as it does in
            // a safetensors checkpoint where it lives in a separate file.
            return g.names().into_iter().filter(|n| !used.contains(n) && !n.starts_with("mtp.")).collect();
        }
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

/// The GGUF that supplies model tensors. Qwen4 keeps its n-gram table in a
/// second GGUF, which its own loader reads separately; other split GGUFs are
/// refused rather than half read.
fn find_gguf(dir: &Path) -> io::Result<Option<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    v.sort();
    if v.len() > 1 && matches!(crate::qwen4::Config::from_dir(dir), Ok(Some(_))) {
        return Ok(crate::qwen4::gguf_path(dir));
    }
    match v.len() {
        0 => Ok(None),
        1 => Ok(v.pop()),
        n => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{n} *.gguf files in {}; split GGUFs are not supported", dir.display()))),
    }
}

pub(crate) fn names(sh: &Shards, layer: usize, suffixes: &[&str]) -> Vec<String> {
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
    let gate = sh.get_proj(&g)?;
    let up = sh.require_proj(&names(sh, i, &[&format!("{stem}.up_proj.weight")]), "shared up_proj")?;
    let down = sh.require_proj(&names(sh, i, &[&format!("{stem}.down_proj.weight")]), "shared down_proj")?;
    expect("shared gate", gate.len(), cfg.shared_intermediate * cfg.hidden)?;
    Ok(Some(DenseMlp { gate, up, down }))
}

/// One hyper-connection: `q` is its tensor prefix (`...attn_hyper_connection`).
/// `inject`: a block's connection (mix in and inject); the head's reduce has
/// only the mix-in half.
pub fn load_hyper(sh: &Shards, cfg: &ArchConfig, q: &str, inject: bool) -> io::Result<crate::blocks::hyper::Hyper> {
    let width = cfg.hc * cfg.hidden;
    let one = |s: &str| vec![format!("{q}.{s}")];
    let norm = sh.require(&one("hc_norm.weight"), "hc_norm")?;
    expect("hc_norm", norm.len(), width)?;
    // Mix rows then inject rows, as one matrix (`blocks::hyper::Hyper::down`).
    let mut down = sh.require(&one("input_mix_weight_down.weight"), "input_mix_weight_down")?;
    expect("input_mix_weight_down", down.len(), cfg.hc_low * width)?;
    if inject {
        let w = sh.require(&one("block_inject_weight.weight"), "block_inject_weight")?;
        expect("block_inject_weight", w.len(), cfg.hc * width)?;
        down.extend_from_slice(&w);
    }
    let up = sh.require_proj(&one("input_mix_weight_up.weight"), "input_mix_weight_up")?;
    expect("input_mix_weight_up", up.len(), width * cfg.hc_low)?;
    Ok(crate::blocks::hyper::Hyper {
        norm,
        down: W::load(down),
        inject: if inject { cfg.hc } else { 0 },
        up,
        hc: cfg.hc,
        hidden: cfg.hidden,
        low: cfg.hc_low,
    })
}

/// Layer `i`'s hashed n-gram block. The hash geometry comes from the table's
/// metadata (`spec`); the projections and norms are ordinary tensors.
pub fn load_ple(sh: &Shards, cfg: &ArchConfig, i: usize, spec: crate::blocks::ple::NgramSpec) -> io::Result<crate::blocks::ple::Ple> {
    let width = cfg.hc * cfg.hidden;
    let get = |s: &str| sh.require(&names(sh, i, &[s]), s);
    let key = sh.require_proj(&names(sh, i, &["ple.key_proj.weight"]), "ple.key_proj")?;
    let value = sh.require_proj(&names(sh, i, &["ple.value_proj.weight"]), "ple.value_proj")?;
    expect("ple.key_proj", key.len(), width * cfg.hidden)?;
    expect("ple.value_proj", value.len(), cfg.hidden * cfg.hidden)?;
    let conv = get("ple.conv1d.weight")?;
    expect("ple.conv1d", conv.len(), width * spec.ple_conv)?;
    Ok(crate::blocks::ple::Ple {
        spec,
        key,
        value,
        conv,
        norm_conv: get("ple.norm_conv.weight")?,
        norm_key: get("ple.norm_key.weight")?,
        norm_query: get("ple.norm_query.weight")?,
    })
}

pub fn load_layer(sh: &Shards, cfg: &ArchConfig, i: usize) -> io::Result<Layer> {
    // A hyper-connection model has no per-layer norms: each connection norms
    // its own streams.
    let hyper = if cfg.hc > 1 {
        let p = format!("{}layers.{i}", sh.prefix());
        Some(Box::new(crate::model::LayerHyper {
            attn: load_hyper(sh, cfg, &format!("{p}.attn_hyper_connection"), true)?,
            mlp: load_hyper(sh, cfg, &format!("{p}.mlp_hyper_connection"), true)?,
        }))
    } else {
        None
    };
    let (input_norm, post_norm) = if hyper.is_some() {
        (Vec::new(), Vec::new())
    } else {
        (
            sh.require(&names(sh, i, &["input_layernorm.weight"]), "input_layernorm")?,
            sh.require(&names(sh, i, &["post_attention_layernorm.weight"]), "post_attention_layernorm")?,
        )
    };

    let attn = match cfg.layer_kind(i) {
        LayerKind::Linear => {
            let in_qkv = sh.require_proj(&names(sh, i, &["linear_attn.in_proj_qkv.weight"]), "in_proj_qkv")?;
            let in_z = sh.require_proj(&names(sh, i, &["linear_attn.in_proj_z.weight"]), "in_proj_z")?;
            let in_b = sh.require_proj(&names(sh, i, &["linear_attn.in_proj_b.weight"]), "in_proj_b")?;
            let in_a = sh.require_proj(&names(sh, i, &["linear_attn.in_proj_a.weight"]), "in_proj_a")?;
            let conv = sh.require(&names(sh, i, &["linear_attn.conv1d.weight"]), "conv1d")?;
            let dt_bias = sh.require(&names(sh, i, &["linear_attn.dt_bias"]), "dt_bias")?;
            let a_log = sh.require(&names(sh, i, &["linear_attn.A_log"]), "A_log")?;
            let norm = sh.require(&names(sh, i, &["linear_attn.norm.weight"]), "linear norm")?;
            let out_proj =
                sh.require_proj(&names(sh, i, &["linear_attn.out_proj.weight"]), "linear out_proj")?;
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
            let q_a = sh.require_proj(&names(sh, i, &["self_attn.q_a_proj.weight"]), "q_a_proj")?;
            let q_a_norm = sh.require(&names(sh, i, &["self_attn.q_a_layernorm.weight"]), "q_a_layernorm")?;
            let q_b = sh.require_proj(&names(sh, i, &["self_attn.q_b_proj.weight"]), "q_b_proj")?;
            let kv_a = sh.require_proj(&names(sh, i, &["self_attn.kv_a_proj_with_mqa.weight"]), "kv_a_proj_with_mqa")?;
            let kv_a_norm = sh.require(&names(sh, i, &["self_attn.kv_a_layernorm.weight"]), "kv_a_layernorm")?;
            let kv_b = sh.require_proj(&names(sh, i, &["self_attn.kv_b_proj.weight"]), "kv_b_proj")?;
            let o = sh.require_proj(&names(sh, i, &["self_attn.o_proj.weight"]), "o_proj")?;
            expect("q_a_proj", q_a.len(), cfg.q_lora * cfg.hidden)?;
            expect("q_b_proj", q_b.len(), cfg.n_heads * (cfg.qk_nope + cfg.qk_rope) * cfg.q_lora)?;
            expect("kv_a_proj_with_mqa", kv_a.len(), (cfg.kv_lora + cfg.qk_rope) * cfg.hidden)?;
            expect("kv_b_proj", kv_b.len(), cfg.n_heads * (cfg.qk_nope + cfg.v_head) * cfg.kv_lora)?;
            expect("o_proj", o.len(), cfg.hidden * cfg.n_heads * cfg.v_head)?;
            Attn::Mla(Mla { q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b, o })
        }
        AttnKind::Gqa => {
            let q = sh.require_proj(&names(sh, i, &["self_attn.q_proj.weight"]), "q_proj")?;
            let k = sh.require_proj(&names(sh, i, &["self_attn.k_proj.weight"]), "k_proj")?;
            let v = sh.require_proj(&names(sh, i, &["self_attn.v_proj.weight"]), "v_proj")?;
            let o = sh.require_proj(&names(sh, i, &["self_attn.o_proj.weight"]), "o_proj")?;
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
                indexer: match cfg.indexer {
                    Some(x) => {
                        let w = crate::blocks::qsa::QsaWeights {
                            q_proj: sh.require_proj(&names(sh, i, &["self_attn.indexer.q_proj.weight"]), "indexer q_proj")?,
                            k_proj: sh.require_proj(&names(sh, i, &["self_attn.indexer.k_proj.weight"]), "indexer k_proj")?,
                            q_norm: sh.require(&names(sh, i, &["self_attn.indexer.q_layernorm.weight"]), "indexer q norm")?,
                            k_norm: sh.require(&names(sh, i, &["self_attn.indexer.k_layernorm.weight"]), "indexer k norm")?,
                        };
                        expect("indexer q_proj", w.q_proj.len(), x.heads * x.dim * cfg.hidden)?;
                        expect("indexer k_proj", w.k_proj.len(), x.dim * cfg.hidden)?;
                        Some(Box::new(w))
                    }
                    None => None,
                },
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
            gate_bias: sh.opt(&names(sh, i, &["mlp.gate.bias"])),
            select_bias: sh.opt(&names(sh, i, &["mlp.e_score_correction_bias", "mlp.gate.e_score_correction_bias"])),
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
        let gate = sh.require_proj(&names(sh, i, &["mlp.gate_proj.weight"]), "mlp.gate_proj")?;
        let up = sh.require_proj(&names(sh, i, &["mlp.up_proj.weight"]), "mlp.up_proj")?;
        let down = sh.require_proj(&names(sh, i, &["mlp.down_proj.weight"]), "mlp.down_proj")?;
        Mlp::Dense(DenseMlp { gate, up, down })
    };

    let mut layer = Layer { input_norm, post_norm, attn, mlp, hyper, ple: None, depth: None };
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
