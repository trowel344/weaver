//! A GGUF file seen as the HuggingFace checkpoint it was converted from.
//!
//! llama.cpp's converter renames tensors, permutes some, fuses and stacks
//! others. [`GgufStore`] inverts all of that lazily: it exposes the HF tensor
//! names [`crate::weights`] asks for, and each read dequantizes the GGUF tensor
//! behind the name and undoes the transform, so the engine sees exactly what the
//! original safetensors held. Nothing is copied to disk.
//!
//! What is inverted, per `convert_hf_to_gguf.py`:
//!
//! | converter | here |
//! |---|---|
//! | `blk.N.attn_q/k/v/output`, `ffn_*`, norms: renames | name map |
//! | Llama `permute` of Q/K rows (RoPE half-split to interleave) | [`Post::Unpermute`] |
//! | `ffn_*_exps` `[in, out, E]`: experts stacked | one element range per expert |
//! | `ffn_gate_up_exps`: gate then up per expert | two ranges |
//! | Qwen3.5/Next norms stored `w + 1` | [`Post::Add`]`(-1)` |
//! | `ssm_a = -exp(A_log)` | [`Post::NegLog`] |
//! | V heads regrouped `[nk, r]` to `[r, nk]` when `nk != nv` | [`Post::Reorder`] |
//! | `ssm_conv1d` `[4, C]` vs HF `[C, 1, 4]` | same element order, shape only |
//! | `blk.{n_layer}` + `nextn.*` (multi-token prediction) | `mtp.*` |
//!
//! GGUF lists dimensions fastest-first, so a GGUF `[in, out]` tensor is an HF
//! `[out, in]` row-major one: the element order already agrees.

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;

use weaver_model::gguf::Gguf;

/// A transform applied to the dequantized GGUF values to recover the HF ones.
#[derive(Clone, Debug)]
pub enum Post {
    /// Add a constant (`-1` for norms the converter stored as `w + 1`).
    Add(f32),
    /// `ln(-x)`: undo `A_log -> -exp(A_log)`.
    NegLog,
    /// Undo `LlamaModel.permute`: rows of each head were split into halves and
    /// interleaved. `row_len` is the number of columns (1 for a bias).
    Unpermute { n_head: usize, row_len: usize },
    /// Undo the V-head regroup. In each row of `row_len` elements, the region
    /// `[off, off + nk * r * unit)` is `[r][nk][unit]` in the GGUF and
    /// `[nk][r][unit]` in HF.
    Reorder { nk: usize, r: usize, unit: usize, off: usize, row_len: usize },
}

#[derive(Clone, Debug)]
struct Entry {
    tensor: String,
    /// Element range inside the GGUF tensor; `None` is the whole tensor.
    range: Option<(u64, u64)>,
    post: Vec<Post>,
    shape: Vec<usize>,
}

pub struct GgufStore {
    g: Gguf,
    arch: String,
    map: HashMap<String, Entry>,
}

/// Tensors a checkpoint may carry that no engine reads.
fn known_unused(name: &str) -> bool {
    // llama3-style frequency factors: the engine computes its own rope.
    name == "rope_freqs.weight"
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// Architectures whose norms are zero-centered (`x * (1 + w)`).
fn zero_centered(arch: &str) -> bool {
    matches!(arch, "qwen35" | "qwen35moe" | "qwen3next")
}

impl GgufStore {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        let arch = g
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad("gguf: no general.architecture"))?
            .to_string();
        let mut s = GgufStore { g, arch, map: HashMap::new() };
        s.build()?;
        Ok(s)
    }

    pub fn gguf(&self) -> &Gguf {
        &self.g
    }

    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    /// Every HF tensor name this file can serve, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.map.keys().cloned().collect();
        v.sort();
        v
    }

    /// HF shape of `name`.
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.map.get(name).map(|e| e.shape.clone())
    }

    /// GGUF tensors no HF name reads (minus the known-unused ones).
    pub fn unmapped(&self) -> Vec<String> {
        let used: HashSet<&str> = self.map.values().map(|e| e.tensor.as_str()).collect();
        self.g
            .tensors()
            .iter()
            .map(|t| t.name.as_str())
            .filter(|n| !used.contains(n) && !known_unused(n))
            .map(|n| n.to_string())
            .collect()
    }

    /// The GGUF tensor behind an HF name.
    pub fn source_of(&self, name: &str) -> Option<&str> {
        self.map.get(name).map(|e| e.tensor.as_str())
    }

    pub fn get(&self, name: &str) -> io::Result<Vec<f32>> {
        let e = self
            .map
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        let mut v = match e.range {
            None => self.g.read_f32(&e.tensor)?,
            Some((s, n)) => self.g.read_f32_range(&e.tensor, s, n)?,
        };
        for p in &e.post {
            apply(p, &mut v);
        }
        Ok(v)
    }

    // ---- name map -------------------------------------------------------

    fn meta_u(&self, key: &str) -> Option<usize> {
        self.g.meta(&format!("{}.{key}", self.arch)).and_then(|v| v.as_u64()).map(|v| v as usize)
    }

    fn add(&mut self, hf: String, tensor: &str, range: Option<(u64, u64)>, post: Vec<Post>, shape: Option<Vec<usize>>) {
        let Some(t) = self.g.tensor(tensor) else { return };
        let shape = shape.unwrap_or_else(|| t.dims.iter().rev().map(|&d| d as usize).collect());
        self.map.insert(hf, Entry { tensor: tensor.to_string(), range, post, shape });
    }

    fn has_t(&self, name: &str) -> bool {
        self.g.tensor(name).is_some()
    }

    fn build(&mut self) -> io::Result<()> {
        let arch = self.arch.clone();
        let supported = ["llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "qwen35", "qwen35moe", "qwen4exp"];
        if !supported.contains(&arch.as_str()) {
            return Err(bad(format!(
                "gguf architecture `{arch}` is not supported (supported: {})",
                supported.join(", ")
            )));
        }
        let n_block = self.meta_u("block_count").ok_or_else(|| bad("gguf: no block_count"))?;
        let nextn = self.meta_u("nextn_predict_layers").unwrap_or(0);
        let n_layer = n_block - nextn;
        let zc = zero_centered(&arch);
        let norm_post = || if zc { vec![Post::Add(-1.0)] } else { vec![] };

        self.add("model.embed_tokens.weight".into(), "token_embd.weight", None, vec![], None);
        self.add("model.norm.weight".into(), "output_norm.weight", None, norm_post(), None);
        self.add("lm_head.weight".into(), "output.weight", None, vec![], None);
        // Hyper-connection models reduce their streams before the head instead
        // of a final norm.
        self.add("model.hyper_connection_mixer.hc_norm.weight".into(), "output_hc_norm.weight", None, vec![], None);
        self.add("model.hyper_connection_mixer.input_mix_weight_down.weight".into(), "output_hc_down.weight", None, vec![], None);
        self.add("model.hyper_connection_mixer.input_mix_weight_up.weight".into(), "output_hc_up.weight", None, vec![], None);

        for b in 0..n_layer {
            self.layer(b, &format!("model.layers.{b}"))?;
        }
        // Multi-token-prediction head: the trailing block(s) plus `nextn.*`.
        for j in 0..nextn {
            let b = n_layer + j;
            let p = format!("mtp.layers.{j}");
            self.layer(b, &p)?;
            let pre = |s: &str| format!("blk.{b}.nextn.{s}.weight");
            self.add("mtp.fc.weight".into(), &pre("eh_proj"), None, vec![], None);
            self.add("mtp.pre_fc_norm_embedding.weight".into(), &pre("enorm"), None, norm_post(), None);
            self.add("mtp.pre_fc_norm_hidden.weight".into(), &pre("hnorm"), None, norm_post(), None);
            self.add("mtp.norm.weight".into(), &pre("shared_head_norm"), None, norm_post(), None);
        }
        Ok(())
    }

    /// Everything one block carries, named by presence rather than by layer
    /// type: a block with `ssm_a` is GatedDeltaNet, one with `ffn_gate_inp` is MoE.
    fn layer(&mut self, b: usize, p: &str) -> io::Result<()> {
        let arch = self.arch.clone();
        let zc = zero_centered(&arch);
        let norm_post = || if zc { vec![Post::Add(-1.0)] } else { vec![] };
        let t = |s: &str| format!("blk.{b}.{s}");
        let hidden = self.meta_u("embedding_length").ok_or_else(|| bad("gguf: no embedding_length"))?;
        let n_head = self.meta_u("attention.head_count").ok_or_else(|| bad("gguf: no head_count"))?;
        let n_kv = self.meta_u("attention.head_count_kv").unwrap_or(n_head);

        self.add(format!("{p}.input_layernorm.weight"), &t("attn_norm.weight"), None, norm_post(), None);
        let post_norm = if self.has_t(&t("post_attention_norm.weight")) { "post_attention_norm.weight" } else { "ffn_norm.weight" };
        self.add(format!("{p}.post_attention_layernorm.weight"), &t(post_norm), None, norm_post(), None);

        // Full attention. Only the Llama converter permutes Q/K.
        let permute = arch == "llama";
        for (hf, g, heads) in [("q_proj", "attn_q", n_head), ("k_proj", "attn_k", n_kv), ("v_proj", "attn_v", 0)] {
            let unperm = |row_len: usize| if permute && heads > 0 { vec![Post::Unpermute { n_head: heads, row_len }] } else { vec![] };
            self.add(format!("{p}.self_attn.{hf}.weight"), &t(&format!("{g}.weight")), None, unperm(hidden), None);
            self.add(format!("{p}.self_attn.{hf}.bias"), &t(&format!("{g}.bias")), None, unperm(1), None);
        }
        self.add(format!("{p}.self_attn.o_proj.weight"), &t("attn_output.weight"), None, vec![], None);
        self.add(format!("{p}.self_attn.q_norm.weight"), &t("attn_q_norm.weight"), None, norm_post(), None);
        self.add(format!("{p}.self_attn.k_norm.weight"), &t("attn_k_norm.weight"), None, norm_post(), None);

        // Hyper-connections. The file fuses each mix-down with its inject rows
        // (`[low + hc, hc * hidden]`, mix rows first); HF keeps them apart.
        for (hf, g) in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")] {
            let down = t(&format!("{g}_down_inject.weight"));
            let Some(d) = self.g.tensor(&down).map(|x| x.dims.clone()) else { continue };
            let hc = self.meta_u("hyper_connection.count").or_else(|| self.meta_u("hc_count")).unwrap_or(0);
            let (cols, rows) = (d[0] as usize, d[1] as usize);
            if hc == 0 || rows <= hc {
                return Err(bad(format!("{down}: dims {d:?} with {hc} streams")));
            }
            let low = rows - hc;
            let q = format!("{p}.{hf}");
            self.add(format!("{q}.hc_norm.weight"), &t(&format!("{g}_norm.weight")), None, vec![], None);
            self.add(format!("{q}.input_mix_weight_down.weight"), &down, Some((0, (low * cols) as u64)), vec![], Some(vec![low, cols]));
            self.add(format!("{q}.block_inject_weight.weight"), &down, Some(((low * cols) as u64, (hc * cols) as u64)), vec![], Some(vec![hc, cols]));
            self.add(format!("{q}.input_mix_weight_up.weight"), &t(&format!("{g}_up.weight")), None, vec![], None);
        }
        // The sparse-attention indexer of a full-attention layer.
        for (hf, g) in [("q_proj", "q_proj"), ("k_proj", "k_proj"), ("q_layernorm", "q_norm"), ("k_layernorm", "k_norm")] {
            self.add(format!("{p}.self_attn.indexer.{hf}.weight"), &t(&format!("indexer.{g}.weight")), None, vec![], None);
        }
        // Hashed n-gram embeddings (the table itself is read by the block).
        for (hf, g) in [
            ("key_proj", "ple_key"),
            ("value_proj", "ple_value"),
            ("norm_key", "ple_norm_key"),
            ("norm_query", "ple_norm_query"),
            ("norm_conv", "ple_norm_conv"),
            ("conv1d", "ple_conv1d"),
        ] {
            self.add(format!("{p}.ple.{hf}.weight"), &t(&format!("{g}.weight")), None, vec![], None);
        }

        // GatedDeltaNet.
        if self.has_t(&t("ssm_a")) {
            let nk = self.meta_u("ssm.group_count").ok_or_else(|| bad("gguf: no ssm.group_count"))?;
            let nv = self.meta_u("ssm.time_step_rank").ok_or_else(|| bad("gguf: no ssm.time_step_rank"))?;
            let hk = self.meta_u("ssm.state_size").ok_or_else(|| bad("gguf: no ssm.state_size"))?;
            let inner = self.meta_u("ssm.inner_size").ok_or_else(|| bad("gguf: no ssm.inner_size"))?;
            let kern = self.meta_u("ssm.conv_kernel").ok_or_else(|| bad("gguf: no ssm.conv_kernel"))?;
            if nk == 0 || nv % nk != 0 {
                return Err(bad(format!("gguf: {nv} value heads is not a multiple of {nk} key heads")));
            }
            let hv = inner / nv;
            let r = nv / nk;
            let qk = nk * hk;
            // `[nk][r][unit]` in HF, `[r][nk][unit]` in the file; identity when r == 1.
            let reorder = |unit: usize, off: usize, row_len: usize| {
                if r > 1 { vec![Post::Reorder { nk, r, unit, off, row_len }] } else { vec![] }
            };
            let n_qkv = 2 * qk + inner;
            let l = format!("{p}.linear_attn");
            if self.has_t(&t("attn_qkv_gate.weight")) {
                // qwen4exp fuses qkv with z, and beta with alpha (beta first).
                let fz = t("attn_qkv_gate.weight");
                let (qkv_n, z_n) = ((n_qkv * hidden) as u64, (inner * hidden) as u64);
                self.add(format!("{l}.in_proj_qkv.weight"), &fz, Some((0, qkv_n)), reorder(hv * hidden, 2 * qk * hidden, n_qkv * hidden), Some(vec![n_qkv, hidden]));
                self.add(format!("{l}.in_proj_z.weight"), &fz, Some((qkv_n, z_n)), reorder(hv * hidden, 0, inner * hidden), Some(vec![inner, hidden]));
                let fb = t("ssm_beta_alpha.weight");
                let nb = (nv * hidden) as u64;
                self.add(format!("{l}.in_proj_b.weight"), &fb, Some((0, nb)), reorder(hidden, 0, nv * hidden), Some(vec![nv, hidden]));
                self.add(format!("{l}.in_proj_a.weight"), &fb, Some((nb, nb)), reorder(hidden, 0, nv * hidden), Some(vec![nv, hidden]));
            } else {
                self.add(format!("{l}.in_proj_qkv.weight"), &t("attn_qkv.weight"), None, reorder(hv * hidden, 2 * qk * hidden, n_qkv * hidden), None);
                self.add(format!("{l}.in_proj_z.weight"), &t("attn_gate.weight"), None, reorder(hv * hidden, 0, inner * hidden), None);
                self.add(format!("{l}.in_proj_a.weight"), &t("ssm_alpha.weight"), None, reorder(hidden, 0, nv * hidden), None);
                self.add(format!("{l}.in_proj_b.weight"), &t("ssm_beta.weight"), None, reorder(hidden, 0, nv * hidden), None);
            }
            self.add(
                format!("{l}.conv1d.weight"),
                &t("ssm_conv1d.weight"),
                None,
                reorder(hv * kern, 2 * qk * kern, n_qkv * kern),
                Some(vec![n_qkv, 1, kern]),
            );
            let mut a = vec![Post::NegLog];
            a.extend(reorder(1, 0, nv));
            self.add(format!("{l}.A_log"), &t("ssm_a"), None, a, None);
            self.add(format!("{l}.dt_bias"), &t("ssm_dt.bias"), None, reorder(1, 0, nv), None);
            self.add(format!("{l}.norm.weight"), &t("ssm_norm.weight"), None, vec![], None);
            self.add(format!("{l}.out_proj.weight"), &t("ssm_out.weight"), None, reorder(hv, 0, inner), None);
        }

        // Dense MLP.
        self.add(format!("{p}.mlp.gate_proj.weight"), &t("ffn_gate.weight"), None, vec![], None);
        self.add(format!("{p}.mlp.up_proj.weight"), &t("ffn_up.weight"), None, vec![], None);
        self.add(format!("{p}.mlp.down_proj.weight"), &t("ffn_down.weight"), None, vec![], None);

        // MoE.
        if self.has_t(&t("ffn_gate_inp.weight")) {
            self.add(format!("{p}.mlp.gate.weight"), &t("ffn_gate_inp.weight"), None, vec![], None);
            // DeepSeek-V3's selection-only router bias (`e_score_correction_bias`),
            // which llama.cpp calls `exp_probs_b`. No architecture this map
            // accepts has one yet; it lands in `MoEParams.select_bias` when one does.
            self.add(format!("{p}.mlp.e_score_correction_bias"), &t("exp_probs_b.bias"), None, vec![], None);
            self.add(format!("{p}.mlp.shared_expert.gate_proj.weight"), &t("ffn_gate_shexp.weight"), None, vec![], None);
            self.add(format!("{p}.mlp.shared_expert.up_proj.weight"), &t("ffn_up_shexp.weight"), None, vec![], None);
            self.add(format!("{p}.mlp.shared_expert.down_proj.weight"), &t("ffn_down_shexp.weight"), None, vec![], None);
            // The gate is `[1, hidden]` in HF and a flat vector in the file.
            self.add(
                format!("{p}.mlp.shared_expert_gate.weight"),
                &t("ffn_gate_inp_shexp.weight"),
                None,
                vec![],
                Some(vec![1, hidden]),
            );
            self.experts(b, p)?;
        }
        Ok(())
    }

    fn experts(&mut self, b: usize, p: &str) -> io::Result<()> {
        let t = |s: &str| format!("blk.{b}.{s}");
        let n_exp = self.meta_u("expert_count").ok_or_else(|| bad("gguf: no expert_count"))?;
        let dims = |s: &GgufStore, n: &str| s.g.tensor(n).map(|x| x.dims.clone());
        // Separate gate/up/down stacks: `[in, out, E]`, element range per expert.
        for (hf, g) in [("gate_proj", "ffn_gate_exps.weight"), ("up_proj", "ffn_up_exps.weight"), ("down_proj", "ffn_down_exps.weight")] {
            let Some(d) = dims(self, &t(g)) else { continue };
            if d.len() != 3 || d[2] as usize != n_exp {
                return Err(bad(format!("{}: expected [in, out, {n_exp}], got {d:?}", t(g))));
            }
            let per = d[0] * d[1];
            for e in 0..n_exp {
                let name = format!("{p}.mlp.experts.{e}.{hf}.weight");
                self.add(name, &t(g), Some((e as u64 * per, per)), vec![], Some(vec![d[1] as usize, d[0] as usize]));
            }
        }
        // Fused gate+up per expert: `[hidden, 2I, E]`, gate rows first.
        if let Some(d) = dims(self, &t("ffn_gate_up_exps.weight")) {
            if d.len() != 3 || d[2] as usize != n_exp || d[1] % 2 != 0 {
                return Err(bad(format!("{}: unexpected shape {d:?}", t("ffn_gate_up_exps.weight"))));
            }
            let (h, i) = (d[0], d[1] / 2);
            for e in 0..n_exp {
                let base = e as u64 * 2 * i * h;
                for (k, hf) in ["gate_proj", "up_proj"].iter().enumerate() {
                    let name = format!("{p}.mlp.experts.{e}.{hf}.weight");
                    self.add(
                        name,
                        &t("ffn_gate_up_exps.weight"),
                        Some((base + k as u64 * i * h, i * h)),
                        vec![],
                        Some(vec![i as usize, h as usize]),
                    );
                }
            }
        }
        Ok(())
    }
}

fn apply(p: &Post, v: &mut Vec<f32>) {
    match *p {
        Post::Add(c) => v.iter_mut().for_each(|x| *x += c),
        Post::NegLog => v.iter_mut().for_each(|x| *x = (-*x).ln()),
        Post::Unpermute { n_head, row_len } => {
            let rows = v.len() / row_len;
            let hd = rows / n_head;
            let half = hd / 2;
            let src = v.clone();
            for h in 0..n_head {
                for i in 0..half {
                    for j in 0..2 {
                        let from = (h * hd + i * 2 + j) * row_len;
                        let to = (h * hd + j * half + i) * row_len;
                        v[to..to + row_len].copy_from_slice(&src[from..from + row_len]);
                    }
                }
            }
        }
        Post::Reorder { nk, r, unit, off, row_len } => {
            let span = nk * r * unit;
            for row in v.chunks_exact_mut(row_len) {
                let region = &mut row[off..off + span];
                let src = region.to_vec();
                for k in 0..nk {
                    for j in 0..r {
                        let to = (k * r + j) * unit;
                        let from = (j * nk + k) * unit;
                        region[to..to + unit].copy_from_slice(&src[from..from + unit]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_inverts_the_converter() {
        // Converter: HF `[nk][r][unit]` -> reshape, swap the first two axes.
        let (nk, r, unit) = (3usize, 2usize, 2usize);
        let hf: Vec<f32> = (0..nk * r * unit).map(|x| x as f32).collect();
        let mut gguf = vec![0.0f32; hf.len()];
        for k in 0..nk {
            for j in 0..r {
                for u in 0..unit {
                    gguf[(j * nk + k) * unit + u] = hf[(k * r + j) * unit + u];
                }
            }
        }
        apply(&Post::Reorder { nk, r, unit, off: 0, row_len: hf.len() }, &mut gguf);
        assert_eq!(gguf, hf);
    }

    #[test]
    fn unpermute_inverts_llama_permute() {
        // permute: reshape(n_head, 2, hd/2, C).swapaxes(1, 2).reshape(R, C)
        let (n_head, hd, c) = (2usize, 8usize, 3usize);
        let hf: Vec<f32> = (0..n_head * hd * c).map(|x| x as f32).collect();
        let mut gguf = vec![0.0f32; hf.len()];
        for h in 0..n_head {
            for j in 0..2 {
                for i in 0..hd / 2 {
                    let from = (h * hd + j * (hd / 2) + i) * c;
                    let to = (h * hd + i * 2 + j) * c;
                    gguf[to..to + c].copy_from_slice(&hf[from..from + c]);
                }
            }
        }
        apply(&Post::Unpermute { n_head, row_len: c }, &mut gguf);
        assert_eq!(gguf, hf);
    }

    #[test]
    fn neg_log_inverts_ssm_a() {
        let a_log = [0.0f32, -1.5, 2.0];
        let mut v: Vec<f32> = a_log.iter().map(|x| -x.exp()).collect();
        apply(&Post::NegLog, &mut v);
        for (x, y) in v.iter().zip(a_log) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}
