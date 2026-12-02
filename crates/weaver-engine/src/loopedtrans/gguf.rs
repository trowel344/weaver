//! Inkling 2 (`inkling2_loop`) from a GGUF file.
//!
//! The GGUF is llama.cpp's conversion of the Hugging Face checkpoint
//! (`conversion/inkling2.py` upstream). This module undoes that conversion
//! tensor by tensor, so everything downstream (the loader, the int3 packer)
//! sees exactly what the safetensors would have given it:
//!
//! * [`GgufModel::config_json`] — `config.json` from the `inkling2_loop.*` keys;
//! * [`GgufModel::tokenizer_json`] — `tokenizer.json` from `tokenizer.ggml.*`;
//! * [`GgufModel::plan`] / [`GgufModel::export_dir`] — every dense tensor under
//!   its checkpoint name and shape, in a `model.safetensors`;
//! * [`GgufModel::expert_matrix`] — one routed expert's `w13` / `w2` as f32 rows
//!   in the checkpoint's layout, for the packer.
//!
//! Inverse transforms (GGUF -> checkpoint), see the table in [`GgufModel::plan`]:
//!
//! * `w13`: the converter de-interleaves the fused gate/up rows
//!   (`[g0 u0 g1 u1 ..]` -> `[g0 g1 .. u0 u1 ..]`); row `k` of the first half is
//!   checkpoint row `2k`, row `k` of the second half is row `2k + 1`.
//! * `ffn_*_exps.scale[e]` is the NVFP4 outer scale (`amax[e] / denominator`).
//!   NVFP4 source layers keep it out of the weights; it multiplies the whole
//!   expert matrix. MXFP8 source layers were dequantized and have no `.scale`.
//! * Full-layer K/V convolution taps (`static_w`, `[lag][channel]`) are stored
//!   flipped and transposed (`[channel][W - 1 - lag]`).
//! * `rel_logits_proj.proj` (`[d_rel][extent]`) is stored transposed.
//! * The four message queries of core layer `start + i` are one tensor
//!   `[q[2i], kv[2i], kv[2i+1], q[2i+1]]`.
//! * `attn_res.attn_queries.{i}` feeds block `i + 1` (stored as `blk.{i+1}`).

use super::*;

use std::io;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use weaver_model::gguf::{self, Gguf, GgufValue};
use weaver_model::json::Json;

use crate::math::f32_to_bf16;

/// The Inkling 2 pre-tokenizer pattern (`tokenizer.ggml.pre == "inkling2"`).
const PRE_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// How a checkpoint tensor is derived from a GGUF one.
#[derive(Clone, Debug)]
pub enum Xf {
    /// Same flat layout; only the dtype may change.
    Plain(String),
    /// GGUF `[extent][d_rel]` -> checkpoint `[d_rel][extent]`.
    Transpose { name: String, rows: usize, cols: usize },
    /// GGUF `[channel][W-1-lag]` -> checkpoint `[lag][channel]`.
    ConvFlip { name: String, w: usize, channels: usize },
    /// Cross-pass queries: `kv == false` the `q` set, else the `kv` set.
    Msg { kv: bool },
    /// A placeholder so the loader sees an expert tensor with `n_experts` rows;
    /// the values live in the int3 container.
    Stub,
}

/// One tensor of the checkpoint to be written.
#[derive(Clone, Debug)]
pub struct Plan {
    pub hf: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub src: Xf,
}

impl Plan {
    fn n(&self) -> usize {
        self.shape.iter().product()
    }
    fn bytes(&self) -> usize {
        self.n() * if self.dtype == "U8" { 1 } else if self.dtype == "F32" { 4 } else { 2 }
    }
}

pub struct GgufModel {
    pub g: Gguf,
    pub cfg: LoopConfig,
    arch: String,
    /// Whole raw tensor, for the types the parser may not decode by range.
    raw: Mutex<BTreeMap<String, Arc<Vec<u8>>>>,
}

fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

impl GgufModel {
    pub fn open(path: &Path) -> io::Result<GgufModel> {
        let g = Gguf::open(path)?;
        let arch = g.meta("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
        // `inkling2` is the same stored network as `inkling2_loop` (core layers stored
        // once) with other key and tensor names; see [`GgufModel::is_v2`].
        if arch != "inkling2_loop" && arch != "inkling2" {
            return Err(bad(format!("{}: architecture '{arch}' is not inkling2 or inkling2_loop", path.display())));
        }
        let mut m = GgufModel { g, cfg: dummy_cfg(), arch, raw: Mutex::new(BTreeMap::new()) };
        let j = Json::parse(&m.config_json()?).map_err(bad)?;
        m.cfg = LoopConfig::from_json(&j).map_err(bad)?.ok_or_else(|| bad("gguf: not a depth-mixed model"))?;
        Ok(m)
    }

    fn key(&self, k: &str) -> String {
        let k = if self.is_v2() {
            match k {
                "loop.count" => "num_loops",
                "loop.start" => "loop.core_start",
                "loop.end" => "loop.core_end",
                k => k,
            }
        } else {
            k
        };
        format!("{}.{k}", self.arch)
    }

    /// `general.architecture == "inkling2"`: `block_count` is the unrolled depth
    /// (`stored + (num_loops - 1) * core`), loop keys are `num_loops` / `loop.core_{start,end}`,
    /// the cross-pass queries are whole tensors `loop_res_query` / `loop_kv_res_query`
    /// and the controllers are `loop_{attn,k,v,mlp}_{down,gain,forget}`. Only the
    /// stored layers `0..n_layers` exist in the file.
    pub fn is_v2(&self) -> bool {
        self.arch == "inkling2"
    }

    /// Stored layer count (the checkpoint's `num_hidden_layers`).
    fn stored_layers(&self) -> io::Result<usize> {
        let b = self.u("block_count")? as usize;
        if !self.is_v2() {
            return Ok(b);
        }
        let (n, s, e) = (self.u("loop.count")? as usize, self.u("loop.start")? as usize, self.u("loop.end")? as usize);
        b.checked_sub((n.max(1) - 1) * (e - s)).ok_or_else(|| bad("gguf: block_count smaller than the unrolled loop"))
    }

    fn u(&self, k: &str) -> io::Result<u64> {
        self.g.meta(&self.key(k)).and_then(|v| v.as_u64()).ok_or_else(|| bad(format!("gguf: missing {}", self.key(k))))
    }

    fn f(&self, k: &str) -> io::Result<f64> {
        self.g.meta(&self.key(k)).and_then(|v| v.as_f64()).ok_or_else(|| bad(format!("gguf: missing {}", self.key(k))))
    }

    fn arr(&self, k: &str) -> io::Result<&[GgufValue]> {
        self.g.meta(&self.key(k)).and_then(|v| v.as_array()).ok_or_else(|| bad(format!("gguf: missing {}", self.key(k))))
    }

    /// `config.json` in the checkpoint's key names.
    pub fn config_json(&self) -> io::Result<String> {
        let n_layers = self.stored_layers()?;
        let pat = self.arr("attention.sliding_window_pattern")?;
        let local: Vec<usize> = pat.iter().take(n_layers).enumerate().filter(|(_, v)| matches!(v, GgufValue::Bool(true))).map(|(i, _)| i).collect();
        let per = |k: &str| -> io::Result<(u64, u64)> {
            // `(full-attention value, sliding-window value)`; a scalar is both.
            match self.g.meta(&self.key(k)) {
                Some(GgufValue::Array(a)) => {
                    let get = |want_local: bool| {
                        a.iter().enumerate().find(|(i, _)| local.contains(i) == want_local).and_then(|(_, v)| v.as_u64())
                    };
                    let first = a.first().and_then(|v| v.as_u64()).unwrap_or(0);
                    Ok((get(false).unwrap_or(first), get(true).unwrap_or(first)))
                }
                Some(v) => {
                    let x = v.as_u64().unwrap_or(0);
                    Ok((x, x))
                }
                None => Err(bad(format!("gguf: missing {}", self.key(k)))),
            }
        };
        let (heads, swa_heads) = per("attention.head_count")?;
        let (kv_heads, swa_kv_heads) = per("attention.head_count_kv")?;
        let head_dim = self.u("attention.key_length")?;
        let swa_head_dim = self.g.meta(&self.key("attention.key_length_swa")).and_then(|v| v.as_u64()).unwrap_or(head_dim);
        let eos = self.g.meta("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).unwrap_or(0);
        let vocab = self.u("vocab_size")?;
        let unpadded = self.g.meta(&self.key("vocab_size_unpadded")).and_then(|v| v.as_u64()).unwrap_or(vocab);
        let ids: Vec<String> = local.iter().map(|i| i.to_string()).collect();
        let loop_cfg = match self.g.meta(&self.key("loop.count")).and_then(|v| v.as_u64()) {
            Some(n) => format!(
                ",\"loop_config\":{{\"core_start\":{},\"core_end\":{},\"num_passes\":{n},\"gate_rank\":{},\"is_varloop\":false}}",
                self.u("loop.start")?,
                self.u("loop.end")?,
                self.u("loop.gate_rank")?
            ),
            None => String::new(),
        };
        let fl = |x: f64| format!("{x:?}");
        Ok(format!(
            "{{\"dtype\":\"bfloat16\",\"architectures\":[\"Inkling2LoopForConditionalGeneration\"],\"model_type\":\"inkling2_loop\",\
\"eos_token_id\":{eos},\"text_config\":{{\"model_type\":\"inkling2_loop_text\",\"model_max_length\":{},\"torch_dtype\":\"bfloat16\",\
\"hidden_size\":{},\"num_hidden_layers\":{n_layers},\"vocab_size\":{vocab},\"unpadded_vocab_size\":{unpadded},\
\"num_attention_heads\":{heads},\"num_key_value_heads\":{kv_heads},\"head_dim\":{head_dim},\
\"swa_num_attention_heads\":{swa_heads},\"swa_num_key_value_heads\":{swa_kv_heads},\"swa_head_dim\":{swa_head_dim},\
\"d_rel\":{},\"rel_extent\":{},\"q_bias\":false,\"o_bias\":false,\"log_scaling_n_floor\":{},\"log_scaling_alpha\":{},\
\"rms_norm_eps\":{},\"use_value_norm_no_gamma\":true,\"qk_l2_clip_threshold\":{},\"rel_l2_clip_threshold\":{},\
\"local_layer_ids\":[{}],\"sconv_kernel_size\":{},\"final_logit_softcapping\":{},\"sliding_window_size\":{},\
\"n_layers_per_attn_res_block\":{},\"attn_res_normalize_values\":true,\"n_routed_experts\":{},\"num_experts_per_tok\":{},\
\"n_shared_experts\":0,\"intermediate_size\":{},\"mlp_gate_softcap\":{},\"mlp_up_softcap\":{},\"route_scale\":{},\
\"use_gate_bias\":true{loop_cfg}}}}}",
            self.u("context_length")?,
            self.u("embedding_length")?,
            self.u("attention.relative_length")?,
            self.u("attention.relative_extent")?,
            self.f("attention.log_scale_floor")?,
            fl(self.f("attention.log_scale_alpha")?),
            fl(self.f("attention.layer_norm_rms_epsilon")?),
            fl(self.f("attention.qk_clip")?),
            fl(self.f("attention.relative_clip")?),
            ids.join(","),
            self.u("shortconv.l_cache")?,
            fl(self.f("final_logit_softcapping")?),
            self.u("attention.sliding_window")?,
            self.u("attn_res.block_size")?,
            self.u("expert_count")?,
            self.u("expert_used_count")?,
            self.u("expert_feed_forward_length")?,
            fl(self.f("activation.situ_beta")?),
            fl(self.f("activation.situ_linear_beta")?),
            fl(self.f("expert_weights_scale")?),
        ))
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.g.meta("tokenizer.chat_template").and_then(|v| v.as_str())
    }

    /// `tokenizer.json` (BPE, byte-level) from `tokenizer.ggml.{tokens,merges,token_type}`.
    /// Normal tokens (type 1) are the vocabulary; every other type is an added token.
    pub fn tokenizer_json(&self) -> io::Result<String> {
        if self.g.meta("tokenizer.ggml.model").and_then(|v| v.as_str()) != Some("gpt2") {
            return Err(bad("gguf: tokenizer.ggml.model is not gpt2"));
        }
        let tokens = self.g.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array()).ok_or_else(|| bad("gguf: no tokenizer.ggml.tokens"))?;
        let merges = self.g.meta("tokenizer.ggml.merges").and_then(|v| v.as_array()).ok_or_else(|| bad("gguf: no tokenizer.ggml.merges"))?;
        let types = self.g.meta("tokenizer.ggml.token_type").and_then(|v| v.as_array());
        let ty = |i: usize| types.and_then(|t| t.get(i)).and_then(|v| v.as_u64()).unwrap_or(1);
        let mut o = String::with_capacity(32 << 20);
        o.push_str("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[");
        let mut first = true;
        for (i, t) in tokens.iter().enumerate() {
            if ty(i) == 1 {
                continue;
            }
            let s = t.as_str().ok_or_else(|| bad("gguf: non-string token"))?;
            if !first {
                o.push(',');
            }
            first = false;
            o.push_str(&format!("{{\"id\":{i},\"content\":{},\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}", jstr(s)));
        }
        o.push_str("],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
        o.push_str(&jstr(PRE_REGEX));
        o.push_str("},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},");
        o.push_str("\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":true},");
        o.push_str("\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},");
        o.push_str("\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":true,\"vocab\":{");
        first = true;
        for (i, t) in tokens.iter().enumerate() {
            if ty(i) != 1 {
                continue;
            }
            if !first {
                o.push(',');
            }
            first = false;
            o.push_str(&format!("{}:{i}", jstr(t.as_str().unwrap_or(""))));
        }
        o.push_str("},\"merges\":[");
        for (i, m) in merges.iter().enumerate() {
            let s = m.as_str().ok_or_else(|| bad("gguf: non-string merge"))?;
            let (a, b) = s.split_once(' ').ok_or_else(|| bad(format!("gguf: merge '{s}' has no space")))?;
            if i > 0 {
                o.push(',');
            }
            o.push_str(&format!("[{},{}]", jstr(a), jstr(b)));
        }
        o.push_str("]}}");
        Ok(o)
    }

    /// `tokenizer_config.json` naming the end-of-turn token.
    pub fn tokenizer_config_json(&self) -> String {
        let eos = self.g.meta("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let tok = self.g.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array()).and_then(|t| t.get(eos)).and_then(|v| v.as_str()).unwrap_or("");
        format!("{{\"tokenizer_class\":\"PreTrainedTokenizerFast\",\"eos_token\":{},\"add_bos_token\":false,\"add_eos_token\":false}}", jstr(tok))
    }

    /// Every tensor of the checkpoint the engine reads, with its source.
    ///
    /// | checkpoint (`model.llm.` prefix)                  | GGUF                      | transform |
    /// |---------------------------------------------------|---------------------------|-----------|
    /// | `embed.weight`, `unembed.weight`                  | `token_embd`, `output`    | none |
    /// | `embed_norm.weight`, `norm.weight`                | `token_embd_norm`, `output_norm` | none |
    /// | `attn_res.output_query`                           | `output_res_query`        | none |
    /// | `attn_res.attn_queries.{i-1}` (i >= 1)            | `blk.{i}.attn_res_query`  | none |
    /// | `attn_res.mlp_queries.{i}`                        | `blk.{i}.ffn_res_query`   | none |
    /// | `middle_cycle_cross_pass_{,kv_}queries`           | `blk.{start+i}.loop_msg_query` | unstack |
    /// | `layers.{i}.attn_norm.weight` (window layers)     | `attn_norm`               | none |
    /// | `layers.{i}.{q,k,v}_input_norm.weight` (full)     | `attn_{q,k,v}_inp_norm`   | none |
    /// | `layers.{i}.mlp_norm.weight`                      | `ffn_norm`                | none |
    /// | `attn.{wq_du,wk_dv,wv_dv,wr_du,wo_ud,gate_attn}`  | `attn_{q,k,v,rel,output,gate}` | none |
    /// | `attn.attn_sink_proj.weight`                      | `attn_sink_proj`          | none |
    /// | `attn.q_l2_clip.scale`, `attn.rel_l2_clip.scale`  | `attn_q_clip`, `attn_rel_clip` | none |
    /// | `attn.rel_logits_proj.proj`                       | `attn_rel_bias`           | transpose |
    /// | `attn.{k,v}_sconv.weight` (window layers)         | `attn_{k,v}_conv`         | none |
    /// | `attn.{k,v}_sconv.static_w` (full layers)         | `attn_{k,v}_conv`         | flip + transpose |
    /// | `attn.{k,v}_sconv.weight_proj` (full layers)      | `attn_{k,v}_conv_proj`    | none |
    /// | `attn_sconv.weight`, `mlp_sconv.weight`           | `attn_post_conv`, `ffn_post_conv` | none |
    /// | `mlp.gate.weight`, `mlp.gate.bias`                | `ffn_gate_inp`, `exp_probs_b.bias` | none |
    /// | `controllers.{attn,k,v,mlp}.{down,gain,forget}_weight` | `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` | none |
    /// | `mlp.experts.{w13,w2}_weight`                     | `ffn_{gate_up,down}_exps` | see module doc |
    pub fn plan(&self) -> Vec<Plan> {
        let c = &self.cfg;
        let d = c.hidden;
        let mut v: Vec<Plan> = Vec::new();
        let mut add = |hf: String, dtype: &'static str, shape: Vec<usize>, src: Xf| v.push(Plan { hf, dtype, shape, src });
        let plain = |n: &str| Xf::Plain(n.to_string());
        let p = "model.llm.";
        add(format!("{p}embed.weight"), "BF16", vec![c.vocab, d], plain("token_embd.weight"));
        add(format!("{p}embed_norm.weight"), "BF16", vec![d], plain("token_embd_norm.weight"));
        add(format!("{p}unembed.weight"), "BF16", vec![c.vocab, d], plain("output.weight"));
        add(format!("{p}norm.weight"), "BF16", vec![d], plain("output_norm.weight"));
        add(format!("{p}attn_res.output_query"), "F32", vec![d], plain("output_res_query.weight"));
        if let Some(l) = &c.looped {
            let n = 2 * (l.end - l.start);
            add(format!("{p}middle_cycle_cross_pass_queries"), "F32", vec![n, d], Xf::Msg { kv: false });
            add(format!("{p}middle_cycle_cross_pass_kv_queries"), "F32", vec![n, d], Xf::Msg { kv: true });
        }
        for i in 0..c.n_layers {
            let b = |s: &str| format!("blk.{i}.{s}.weight");
            let local = c.local[i];
            let (h, kvh, hd) = c.geom(i);
            let kv = kvh * hd;
            if i > 0 {
                let shape = if local { vec![d] } else { vec![3, d] };
                add(format!("{p}attn_res.attn_queries.{}", i - 1), "F32", shape, Xf::Plain(b("attn_res_query")));
            }
            add(format!("{p}attn_res.mlp_queries.{i}"), "F32", vec![d], Xf::Plain(b("ffn_res_query")));
            let l = format!("{p}layers.{i}.");
            let a = format!("{l}attn.");
            if local {
                add(format!("{l}attn_norm.weight"), "BF16", vec![d], Xf::Plain(b("attn_norm")));
            } else {
                for (x, g) in [("q", "attn_q_inp_norm"), ("k", "attn_k_inp_norm"), ("v", "attn_v_inp_norm")] {
                    add(format!("{l}{x}_input_norm.weight"), "BF16", vec![d], Xf::Plain(b(g)));
                }
            }
            add(format!("{l}mlp_norm.weight"), "BF16", vec![d], Xf::Plain(b("ffn_norm")));
            add(format!("{a}wq_du.weight"), "BF16", vec![h * hd, d], Xf::Plain(b("attn_q")));
            add(format!("{a}wk_dv.weight"), "BF16", vec![kv, d], Xf::Plain(b("attn_k")));
            add(format!("{a}wv_dv.weight"), "BF16", vec![kv, d], Xf::Plain(b("attn_v")));
            add(format!("{a}wr_du.weight"), "BF16", vec![h * c.d_rel, d], Xf::Plain(b("attn_rel")));
            add(format!("{a}wo_ud.weight"), "BF16", vec![d, h * hd], Xf::Plain(b("attn_output")));
            add(format!("{a}gate_attn.weight"), "BF16", vec![h * hd, d], Xf::Plain(b("attn_gate")));
            add(format!("{a}attn_sink_proj.weight"), "BF16", vec![h, d], Xf::Plain(b("attn_sink_proj")));
            add(format!("{a}q_l2_clip.scale"), "BF16", vec![h, hd], Xf::Plain(b("attn_q_clip")));
            add(format!("{a}rel_l2_clip.scale"), "BF16", vec![h, c.d_rel], Xf::Plain(b("attn_rel_clip")));
            let ext = if local { c.window } else { c.rel_extent };
            add(format!("{a}rel_logits_proj.proj"), "BF16", vec![c.d_rel, ext], Xf::Transpose { name: b("attn_rel_bias"), rows: c.d_rel, cols: ext });
            for (x, g) in [("k", "attn_k_conv"), ("v", "attn_v_conv")] {
                if local {
                    add(format!("{a}{x}_sconv.weight"), "BF16", vec![kv, 1, c.conv_width], Xf::Plain(b(g)));
                } else {
                    add(format!("{a}{x}_sconv.static_w"), "BF16", vec![c.conv_width, kv], Xf::ConvFlip { name: b(g), w: c.conv_width, channels: kv });
                    add(format!("{a}{x}_sconv.weight_proj"), "BF16", vec![kvh * c.conv_width, d], Xf::Plain(b(&format!("{g}_proj"))));
                }
            }
            add(format!("{l}attn_sconv.weight"), "BF16", vec![d, 1, c.conv_width], Xf::Plain(b("attn_post_conv")));
            add(format!("{l}mlp_sconv.weight"), "BF16", vec![d, 1, c.conv_width], Xf::Plain(b("ffn_post_conv")));
            add(format!("{l}mlp.gate.weight"), "BF16", vec![c.n_experts, d], Xf::Plain(b("ffn_gate_inp")));
            add(format!("{l}mlp.gate.bias"), "F32", vec![c.n_experts], Xf::Plain(b("exp_probs_b").replace(".weight", ".bias")));
            if let Some(lc) = &c.looped {
                if (lc.start..lc.end).contains(&i) {
                    let r = self.u("loop.gate_rank").unwrap_or(64) as usize;
                    let v2 = self.is_v2();
                    for (hf, g, g2) in [("attn", "q", "attn"), ("k", "k", "k"), ("v", "v", "v"), ("mlp", "ffn", "mlp")] {
                        let nm = |w: &str| if v2 { b(&format!("loop_{g2}_{w}")) } else { b(&format!("loop_{g}_ctrl_{w}")) };
                        add(format!("{l}controllers.{hf}.down_weight"), "BF16", vec![r, 2 * d], Xf::Plain(nm("down")));
                        add(format!("{l}controllers.{hf}.gain_weight"), "BF16", vec![d, r], Xf::Plain(nm("gain")));
                        add(format!("{l}controllers.{hf}.forget_weight"), "BF16", vec![d, r], Xf::Plain(nm("forget")));
                    }
                }
            }
            for w in ["w13_weight", "w2_weight"] {
                add(format!("{l}mlp.experts.{w}"), "U8", vec![c.n_experts, 1, 1], Xf::Stub);
            }
        }
        v
    }

    /// Plan entries whose GGUF source is missing, as `(checkpoint name, gguf name)`.
    pub fn missing(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for pl in self.plan() {
            let name = match &pl.src {
                Xf::Plain(n) | Xf::Transpose { name: n, .. } | Xf::ConvFlip { name: n, .. } => n.clone(),
                Xf::Msg { kv } => match &self.cfg.looped {
                    Some(_) if self.is_v2() => (if *kv { "loop_kv_res_query.weight" } else { "loop_res_query.weight" }).to_string(),
                    Some(l) => format!("blk.{}.loop_msg_query.weight", l.start),
                    None => continue,
                },
                Xf::Stub => continue,
            };
            let v2 = self.is_v2();
            let ok = |n: usize| (matches!(pl.src, Xf::Msg { .. }) && !v2) || n == pl.n();
            match self.g.tensor(&name) {
                Some(t) if ok(t.n_elements() as usize) => {}
                _ => out.push((pl.hf.clone(), name)),
            }
        }
        out
    }

    /// GGUF tensors no plan entry reads (experts and `.scale` are consumed by the packer).
    pub fn unconsumed(&self) -> Vec<String> {
        let mut used = std::collections::HashSet::new();
        for pl in self.plan() {
            match pl.src {
                Xf::Plain(n) | Xf::Transpose { name: n, .. } | Xf::ConvFlip { name: n, .. } => {
                    used.insert(n);
                }
                Xf::Msg { .. } if self.is_v2() => {
                    used.insert("loop_res_query.weight".to_string());
                    used.insert("loop_kv_res_query.weight".to_string());
                }
                Xf::Msg { .. } => {
                    if let Some(l) = &self.cfg.looped {
                        for i in l.start..l.end {
                            used.insert(format!("blk.{i}.loop_msg_query.weight"));
                        }
                    }
                }
                Xf::Stub => {}
            }
        }
        for i in 0..self.cfg.n_layers {
            for s in ["ffn_gate_up_exps.weight", "ffn_gate_up_exps.scale", "ffn_down_exps.weight", "ffn_down_exps.scale"] {
                used.insert(format!("blk.{i}.{s}"));
            }
        }
        self.g.tensors().iter().map(|t| t.name.clone()).filter(|n| !used.contains(n)).collect()
    }

    fn deq_range(&self, name: &str, start: u64, count: u64) -> io::Result<Vec<f32>> {
        let t = self.g.tensor(name).ok_or_else(|| bad(format!("gguf has no tensor '{name}'")))?;
        match t.ty {
            // Decoded here so the packer does not depend on the parser knowing them.
            40 | 42 => {
                let (be, bb) = gguf::block_size(t.ty).expect("known type");
                if start % be != 0 || count % be != 0 {
                    return Err(bad(format!("{name}: unaligned range")));
                }
                let raw = {
                    let mut slot = self.raw.lock().expect("raw cache");
                    match slot.get(name) {
                        Some(r) => r.clone(),
                        None => {
                            // Workers hold at most two tensors of one layer; keep a few.
                            if slot.len() >= 4 {
                                slot.clear();
                            }
                            let r = Arc::new(self.g.read_raw(name)?);
                            slot.insert(name.to_string(), r.clone());
                            r
                        }
                    }
                };
                let lo = (start / be * bb) as usize;
                let hi = ((start + count) / be * bb) as usize;
                Ok(if t.ty == 42 { dequant_q2_0(&raw[lo..hi]) } else { dequant_nvfp4(&raw[lo..hi]) })
            }
            _ => self.g.read_f32_range(name, start, count),
        }
    }

    fn deq(&self, name: &str) -> io::Result<Vec<f32>> {
        let n = self.g.tensor(name).ok_or_else(|| bad(format!("gguf has no tensor '{name}'")))?.n_elements();
        self.deq_range(name, 0, n)
    }

    /// Checkpoint values of a plan entry, flat in the checkpoint's layout.
    /// `[start, start + count)` of it for `Plain`; whole tensor otherwise.
    fn read(&self, pl: &Plan, start: usize, count: usize) -> io::Result<Vec<f32>> {
        match &pl.src {
            Xf::Plain(n) => self.deq_range(n, start as u64, count as u64),
            Xf::Transpose { name, rows, cols } => {
                let g = self.deq(name)?; // [cols][rows]
                let mut o = vec![0.0; g.len()];
                for k in 0..*rows {
                    for dd in 0..*cols {
                        o[k * cols + dd] = g[dd * rows + k];
                    }
                }
                Ok(o)
            }
            Xf::ConvFlip { name, w, channels } => {
                let g = self.deq(name)?; // [channel][w - 1 - lag]
                let mut o = vec![0.0; g.len()];
                for lag in 0..*w {
                    for ch in 0..*channels {
                        o[lag * channels + ch] = g[ch * w + (w - 1 - lag)];
                    }
                }
                Ok(o)
            }
            Xf::Msg { kv } if self.is_v2() => self.deq(if *kv { "loop_kv_res_query.weight" } else { "loop_res_query.weight" }),
            Xf::Msg { kv } => {
                let l = self.cfg.looped.as_ref().ok_or_else(|| bad("no loop"))?;
                let d = self.cfg.hidden;
                let mut o = vec![0.0; 2 * (l.end - l.start) * d];
                for i in 0..l.end - l.start {
                    let q = self.deq(&format!("blk.{}.loop_msg_query.weight", l.start + i))?; // [4][d]
                    let (r0, r1) = if *kv { (1, 2) } else { (0, 3) };
                    o[2 * i * d..(2 * i + 1) * d].copy_from_slice(&q[r0 * d..(r0 + 1) * d]);
                    o[(2 * i + 1) * d..(2 * i + 2) * d].copy_from_slice(&q[r1 * d..(r1 + 1) * d]);
                }
                Ok(o)
            }
            Xf::Stub => Ok(vec![0.0; count]),
        }
    }

    /// Write `config.json`, `tokenizer.json`, `tokenizer_config.json`,
    /// `chat_template.jinja` and `model.safetensors` (dense tensors plus
    /// one-byte-per-expert stubs) into `dir`.
    pub fn export_dir(&self, dir: &Path) -> io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("config.json"), self.config_json()?)?;
        std::fs::write(dir.join("tokenizer.json"), self.tokenizer_json()?)?;
        std::fs::write(dir.join("tokenizer_config.json"), self.tokenizer_config_json())?;
        if let Some(t) = self.chat_template() {
            std::fs::write(dir.join("chat_template.jinja"), t)?;
        }
        let missing = self.missing();
        if !missing.is_empty() {
            return Err(bad(format!("gguf lacks {} tensors the engine reads, e.g. {:?}", missing.len(), &missing[..missing.len().min(3)])));
        }
        let plan = self.plan();
        let mut header = BTreeMap::new();
        let mut off = 0usize;
        let mut order = Vec::new();
        for (i, pl) in plan.iter().enumerate() {
            header.insert(pl.hf.clone(), (pl.dtype, pl.shape.clone(), off, off + pl.bytes()));
            order.push(i);
            off += pl.bytes();
        }
        let mut h = String::from("{");
        for (k, (dt, shape, a, b)) in &header {
            if h.len() > 1 {
                h.push(',');
            }
            let dims: Vec<String> = shape.iter().map(|x| x.to_string()).collect();
            h.push_str(&format!("{}:{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{a},{b}]}}", jstr(k), dims.join(",")));
        }
        h.push('}');
        let mut hb = h.into_bytes();
        while hb.len() % 8 != 0 {
            hb.push(b' ');
        }
        let mut f = BufWriter::with_capacity(8 << 20, File::create(dir.join("model.safetensors"))?);
        f.write_all(&(hb.len() as u64).to_le_bytes())?;
        f.write_all(&hb)?;
        const CHUNK: usize = 1 << 24;
        for pl in &plan {
            let n = pl.n();
            match pl.src {
                Xf::Stub => {
                    f.write_all(&vec![0u8; pl.bytes()])?;
                    continue;
                }
                Xf::Plain(_) => {
                    let mut s = 0;
                    while s < n {
                        let c = CHUNK.min(n - s);
                        write_vals(&mut f, pl.dtype, &self.read(pl, s, c)?)?;
                        s += c;
                    }
                }
                _ => write_vals(&mut f, pl.dtype, &self.read(pl, 0, n)?)?,
            }
        }
        f.flush()
    }

    /// Expert `e`'s matrix as f32 rows in the checkpoint's layout: `w13` is
    /// `[2 * inter, hidden]` with gate and up rows interleaved, `w2` is
    /// `[hidden, inter]`. The per-expert `.scale` is applied.
    pub fn expert_matrix(&self, layer: usize, w13: bool, e: usize) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let (stem, rows, cols) = if w13 { ("ffn_gate_up_exps", 2 * c.inter, c.hidden) } else { ("ffn_down_exps", c.hidden, c.inter) };
        let n = (rows * cols) as u64;
        let mut m = self.deq_range(&format!("blk.{layer}.{stem}.weight"), e as u64 * n, n)?;
        if let Some(t) = self.g.tensor(&format!("blk.{layer}.{stem}.scale")) {
            let s = self.g.read_f32_range(&t.name, e as u64, 1)?[0];
            m.iter_mut().for_each(|x| *x *= s);
        }
        if !w13 {
            return Ok(m);
        }
        let half = c.inter;
        let mut o = vec![0.0f32; m.len()];
        for k in 0..half {
            o[2 * k * cols..(2 * k + 1) * cols].copy_from_slice(&m[k * cols..(k + 1) * cols]);
            o[(2 * k + 1) * cols..(2 * k + 2) * cols].copy_from_slice(&m[(half + k) * cols..(half + k + 1) * cols]);
        }
        Ok(o)
    }

    /// Checkpoint values of one dense tensor, or `[start, start + count)` of it
    /// when the tensor is a plain copy (for checks).
    pub fn read_hf(&self, pl: &Plan, start: usize, count: usize) -> io::Result<Vec<f32>> {
        match pl.src {
            Xf::Plain(_) => self.read(pl, start, count),
            _ => self.read(pl, 0, pl.n()),
        }
    }
}

fn write_vals(f: &mut impl Write, dtype: &str, v: &[f32]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(v.len() * 4);
    match dtype {
        "F32" => v.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes())),
        _ => v.iter().for_each(|x| buf.extend_from_slice(&f32_to_bf16(*x).to_le_bytes())),
    }
    f.write_all(&buf)
}

/// GGML `Q2_0`: blocks of 64, an f16 scale then 2-bit codes (`q - 1`) low bits first.
pub fn dequant_q2_0(data: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len() / 18 * 64);
    for b in data.chunks_exact(18) {
        let d = crate::math::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..64 {
            let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 3;
            out.push((q as i32 - 1) as f32 * d);
        }
    }
    out
}

/// GGML `NVFP4`: blocks of 64 = four UE4M3 scales + 32 bytes of E2M1 pairs; within a
/// 16-value sub-block, byte `j` holds element `j` (low nibble) and `j + 8` (high).
pub fn dequant_nvfp4(data: &[u8]) -> Vec<f32> {
    const FP4: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let mut out = vec![0.0f32; data.len() / 36 * 64];
    for (bi, b) in data.chunks_exact(36).enumerate() {
        for s in 0..4 {
            let d = e4m3_to_f32(b[s]);
            for j in 0..8 {
                let byte = b[4 + s * 8 + j];
                out[bi * 64 + s * 16 + j] = FP4[(byte & 15) as usize] * d;
                out[bi * 64 + s * 16 + j + 8] = FP4[(byte >> 4) as usize] * d;
            }
        }
    }
    out
}

fn dummy_cfg() -> LoopConfig {
    LoopConfig {
        hidden: 0, n_layers: 0, vocab: 0, unpadded_vocab: 0, heads: 0, kv_heads: 0, head_dim: 0, local_heads: 0,
        local_kv_heads: 0, local_head_dim: 0, d_rel: 0, rel_extent: 0, window: 0, local: Vec::new(), block: 1,
        normalize_values: true, eps: 0.0, value_norm: true, qk_clip: 0.0, rel_clip: 0.0, log_floor: 0.0, log_alpha: 0.0,
        conv_width: 1, n_experts: 0, top_k: 1, inter: 0, gate_cap: 0.0, up_cap: 0.0, route_scale: 0.0, gate_bias: true,
        softcap: 0.0, max_ctx: 0, looped: None, eos: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q2_0_codes() {
        let mut b = vec![0u8; 18];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        b[2] = 0b11_10_01_00; // -1, 0, +1, +2
        let v = dequant_q2_0(&b);
        assert_eq!(&v[..4], &[-1.0, 0.0, 1.0, 2.0]);
        assert_eq!(v.len(), 64);
    }

    #[test]
    fn nvfp4_layout() {
        let mut b = vec![0u8; 36];
        b[0] = 0x38; // UE4M3 1.0
        b[4] = 0x72; // elem 0 = code 2 (1.0), elem 8 = code 7 (6.0)
        let v = dequant_nvfp4(&b);
        assert_eq!(v[0], 1.0);
        assert_eq!(v[8], 6.0);
        assert_eq!(v[1], 0.0);
    }

    /// `WEAVER_TEST_GGUF=<file> WEAVER_TEST_HF=<checkpoint dir> cargo test --release -p weaver-engine --lib -- --ignored gguf_tokenizer`
    /// The synthesized tokenizer must give the checkpoint's ids on varied text.
    #[test]
    #[ignore]
    fn gguf_tokenizer_matches_checkpoint() {
        let (Ok(g), Ok(hf)) = (std::env::var("WEAVER_TEST_GGUF"), std::env::var("WEAVER_TEST_HF")) else { return };
        let m = GgufModel::open(Path::new(&g)).unwrap();
        let ours = crate::tokenizer::Tokenizer::from_json(&m.tokenizer_json().unwrap()).unwrap();
        let theirs = crate::tokenizer::Tokenizer::open(&hf).unwrap();
        let words = ["the", "Hello", "WORLD", "naïve", "日本語", "🙂", "def f(x):\n", "  ", "\n\n", "'s", "123456", "e=mc^2", "<|message_user|>", "ß", "Привет", "a/b\\c", "\t", "}{"];
        let mut state = 0x2545F491u64;
        let mut n = 0;
        for i in 0..400 {
            let mut s = String::new();
            for _ in 0..(1 + i % 12) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let w = words[(state >> 33) as usize % words.len()];
                s.push_str(w);
                if (state >> 20) & 1 == 1 {
                    s.push(' ');
                }
            }
            assert_eq!(ours.encode(&s), theirs.encode(&s), "{s:?}");
            n += ours.encode(&s).len();
        }
        eprintln!("400 strings, {n} tokens identical");
    }

    #[test]
    fn string_escape() {
        assert_eq!(jstr("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
    }
}

// ---------------------------------------------------------------------------
// Native expert blobs: the file's own quantized blocks, run as they are
// ---------------------------------------------------------------------------

/// ggml types the card's expert kernels decode (`nat_*` in `weaver_gpu.cu`).
pub fn native_type_ok(ty: u32) -> bool {
    matches!(ty, 2 | 6 | 8 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 40 | 42)
}

/// Bytes of the blob header: magic, ggml types, offsets and scales.
pub const NAT_HDR: usize = 256;

fn al256(v: usize) -> usize {
    v.div_ceil(256) * 256
}

/// One layer's native blob layout: every expert of the layer has the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeLayer {
    pub ty13: u32,
    pub ty2: u32,
    /// Bytes of one row of each matrix.
    pub rb13: usize,
    pub rb2: usize,
    /// Offset of the w2 data in the blob (w13 data is at [`NAT_HDR`]).
    pub off2: usize,
    /// Blob bytes, 256-aligned.
    pub size: usize,
}

impl NativeLayer {
    pub fn new(ty13: u32, ty2: u32, hidden: usize, inter: usize) -> Option<NativeLayer> {
        let rb = |ty: u32, cols: usize| -> Option<usize> {
            let (be, bb) = weaver_model::gguf::block_size(ty)?;
            (cols % be as usize == 0).then(|| cols / be as usize * bb as usize)
        };
        let (rb13, rb2) = (rb(ty13, hidden)?, rb(ty2, inter)?);
        let off2 = NAT_HDR + al256(2 * inter * rb13);
        Some(NativeLayer { ty13, ty2, rb13, rb2, off2, size: al256(off2 + hidden * rb2) })
    }
}

impl GgufModel {
    /// Native layouts of every layer, or why the file cannot be run natively.
    pub fn native_plan(&self) -> Result<Vec<NativeLayer>, String> {
        let c = &self.cfg;
        (0..c.n_layers)
            .map(|l| {
                let ty = |stem: &str| self.g.tensor(&format!("blk.{l}.{stem}.weight")).map(|t| t.ty).ok_or_else(|| format!("layer {l}: no {stem}"));
                let (t13, t2) = (ty("ffn_gate_up_exps")?, ty("ffn_down_exps")?);
                for t in [t13, t2] {
                    if !native_type_ok(t) {
                        return Err(format!("layer {l}: expert type {} has no card kernel", weaver_model::gguf::type_name(t)));
                    }
                }
                NativeLayer::new(t13, t2, c.hidden, c.inter).ok_or_else(|| format!("layer {l}: expert shapes do not tile the {} / {} blocks", weaver_model::gguf::type_name(t13), weaver_model::gguf::type_name(t2)))
            })
            .collect()
    }

    /// Per-expert scalar of `stem` (`ffn_*_exps.scale`), 1 when the layer has none.
    pub fn expert_scale(&self, layer: usize, stem: &str, e: usize) -> io::Result<f32> {
        match self.g.tensor(&format!("blk.{layer}.{stem}.scale")) {
            Some(t) => Ok(self.g.read_f32_range(&t.name, e as u64, 1)?[0]),
            None => Ok(1.0),
        }
    }

    /// Expert `e` of `layer` as a native blob plus its `(o13, o2)` scalars:
    /// header, w13 (gate and up rows interleaved as the engine's kernels
    /// expect), w2. The quantized blocks are copied, not decoded.
    pub fn native_blob(&self, layer: usize, e: usize, nl: &NativeLayer) -> io::Result<(Vec<u8>, f32, f32)> {
        use std::os::unix::fs::FileExt;
        let c = &self.cfg;
        let f = File::open(self.g.path())?;
        let mut blob = vec![0u8; nl.size];
        let t13 = self.g.tensor(&format!("blk.{layer}.ffn_gate_up_exps.weight")).ok_or_else(|| io::Error::other("no gate_up"))?;
        let mut m = vec![0u8; 2 * c.inter * nl.rb13];
        let n13 = m.len();
        f.read_exact_at(&mut m, t13.offset + (e * n13) as u64)?;
        let half = c.inter;
        for k in 0..half {
            let (g, u) = (k * nl.rb13, (half + k) * nl.rb13);
            let d0 = NAT_HDR + 2 * k * nl.rb13;
            blob[d0..d0 + nl.rb13].copy_from_slice(&m[g..g + nl.rb13]);
            blob[d0 + nl.rb13..d0 + 2 * nl.rb13].copy_from_slice(&m[u..u + nl.rb13]);
        }
        let t2 = self.g.tensor(&format!("blk.{layer}.ffn_down_exps.weight")).ok_or_else(|| io::Error::other("no down"))?;
        let n2 = c.hidden * nl.rb2;
        f.read_exact_at(&mut blob[nl.off2..nl.off2 + n2], t2.offset + (e * n2) as u64)?;
        let o13 = self.expert_scale(layer, "ffn_gate_up_exps", e)?;
        let o2 = self.expert_scale(layer, "ffn_down_exps", e)?;
        blob[..4].copy_from_slice(b"WNAT");
        for (i, v) in [nl.ty13, nl.ty2, nl.off2 as u32, nl.size as u32].iter().enumerate() {
            blob[4 + 4 * i..8 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        blob[20..24].copy_from_slice(&o13.to_le_bytes());
        blob[24..28].copy_from_slice(&o2.to_le_bytes());
        Ok((blob, o13, o2))
    }
}
