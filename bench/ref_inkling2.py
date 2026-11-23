#!/usr/bin/env python3
"""Independent f32 reference for the Inkling 2 text decoder (`inkling2`, `inkling2_loop`).

Transcribed from NVIDIA NeMo Automodel's eager reference
(`nemo_automodel/components/models/inkling2/{model,layers,attention,state_dict_adapter}.py`
and the common sigmoid `Gate` in `components/moe/layers.py`), with batch 1, one
document, no context parallelism. It reads the released checkpoint directly
(model.llm.* names) and computes in f32 over the stored values, decoding
NVFP4/MXFP8 experts exactly as the NeMo adapter does — the same arithmetic
Weaver's host path performs, so the two agree to float rounding.

Experts are decoded lazily, per (layer, expert) that a token routes to, so the
26B checkpoint runs in a few GB of RAM.

    python bench/ref_inkling2.py --model target/inkling2mini --text "..." \
        --out logits.f32 [--topk 5]
    python bench/ref_inkling2.py --model DIR --ids 1,2,3 --out logits.f32

Writes [tokens, vocab] f32 logits (little endian) and prints NLL/PPL of the
sequence plus the top tokens at the last position.
"""

import argparse
import json
import math
import os
import struct
import sys

import torch
from safetensors import safe_open

torch.set_grad_enabled(False)


class Ckpt:
    def __init__(self, model_dir):
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            files = sorted(set(json.load(open(idx))["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        self.files = [safe_open(os.path.join(model_dir, f), "pt") for f in files]
        self.where = {}
        for fh in self.files:
            for k in fh.keys():
                self.where[k] = fh
        self.cache = {}

    def has(self, k):
        return k in self.where

    def get(self, k):
        if k not in self.cache:
            self.cache[k] = self.where[k].get_tensor(k).float()
        return self.cache[k]

    def raw(self, k):
        return self.where[k].get_tensor(k)

    def slice0(self, k, i):
        return self.where[k].get_slice(k)[i]


MAG = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


def decode_expert(ck, name, e):
    """One expert's [rows, cols] weight, decoded like _QuantizedProjection.finish."""
    w = ck.slice0(name, e)
    s = ck.slice0(name + "_scale", e)
    if w.dtype == torch.uint8:  # NVFP4: low nibble first, bit 3 is the sign
        lo = (w & 15).long()
        hi = (w >> 4).long()
        codes = torch.stack((lo, hi), -1).flatten(-2)
        vals = MAG[codes & 7] * torch.where(codes < 8, 1.0, -1.0)
        mult = s.float()
        rows, cols = vals.shape
        vals = (vals.reshape(rows, cols // 16, 16) * mult.unsqueeze(-1)).reshape(rows, cols)
        amax = ck.slice0(name + "_amax", slice(e, e + 1)).float()[0]
        den = ck.raw(name + "_outer_scale_denominator").float()[0]
        return vals * (amax / den)
    vals = w.float()  # MXFP8: E4M3 values, UE8M0 scale per 32
    rows, cols = vals.shape
    mult = torch.exp2(s.float() - 127)
    return (vals.reshape(rows, cols // 32, 32) * mult.unsqueeze(-1)).reshape(rows, cols)


def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def mix(blocks, partial, q, normalize_values):
    """residual_mix: q [nq, D] over sources -> [nq, T, D]."""
    values = torch.stack((*blocks, partial))  # [n, T, D]
    normed = rms(values)
    scores = torch.einsum("ntd,qd->qtn", normed, q) * q.shape[-1] ** -0.5
    w = scores.softmax(-1)
    return torch.einsum("qtn,ntd->qtd", w, normed if normalize_values else values)


def sconv_static(x, weight):
    """x [T, C], weight [C, 1, W] (oldest tap first)."""
    width = weight.shape[-1]
    hist = torch.cat((x.new_zeros(width - 1, x.shape[1]), x), 0)
    filt = torch.zeros_like(x)
    for j in range(width):
        filt += weight[:, 0, j] * hist[j : j + x.shape[0]]
    return (x + filt) * (width + 1) ** -0.5


def sconv_dynamic(x, static_w, proj, dyn, heads):
    """x [T, C], static_w [W, C], proj [heads*W, hidden], dyn [T, hidden]."""
    width = static_w.shape[0]
    T, C = x.shape
    gen = (dyn @ proj.T).view(T, heads, width)
    hist = torch.cat((x.new_zeros(width - 1, C), x), 0)
    filt = torch.zeros_like(x)
    for lag in range(width):
        lagged = hist[width - 1 - lag : width - 1 - lag + T].view(T, heads, -1)
        tap = static_w[lag].view(heads, -1)
        filt += (lagged * (tap + gen[..., lag, None])).reshape(T, C)
    return (x + filt) * (2 * width + 1) ** -0.5


def l2clip(x, thr, scale=None, tau=None):
    v = x if scale is None else x * scale
    f = (thr / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
    r = v * f
    if tau is not None:
        r = r * tau[:, None, None]
    return r


def controller(ck, p, dest, msg):
    nd = torch.cat((rms(dest), rms(msg)), -1)
    h = nd @ ck.get(p + "down_weight").T
    gain = torch.tanh(h @ ck.get(p + "gain_weight").T)
    forget = torch.tanh(h @ ck.get(p + "forget_weight").T)
    return (1 - forget) * dest + gain * msg


class Model:
    def __init__(self, model_dir):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.c = cfg.get("text_config", cfg)
        self.ck = Ckpt(model_dir)
        self.loop = self.c.get("loop_config")
        self.expert_cache = {}

    def attention(self, i, xq, xk, xv, pos):
        c, ck, p = self.c, self.ck, f"model.llm.layers.{i}.attn."
        local = i in c["local_layer_ids"]
        H = c["swa_num_attention_heads"] if local else c["num_attention_heads"]
        KH = c["swa_num_key_value_heads"] if local else c["num_key_value_heads"]
        hd = c["swa_head_dim"] if local else c["head_dim"]
        rel_extent = c["sliding_window_size"] if local else c["rel_extent"]
        T = xq.shape[0]
        q = xq @ ck.get(p + "wq_du.weight").T
        k = xk @ ck.get(p + "wk_dv.weight").T
        v = xv @ ck.get(p + "wv_dv.weight").T
        r = xq @ ck.get(p + "wr_du.weight").T
        gate = xq @ ck.get(p + "gate_attn.weight").T
        sink = xq @ ck.get(p + "attn_sink_proj.weight").T  # [T, H]
        if local:
            k = sconv_static(k, ck.get(p + "k_sconv.weight"))
            v = sconv_static(v, ck.get(p + "v_sconv.weight"))
            tau = None
        else:
            k = sconv_dynamic(k, ck.get(p + "k_sconv.static_w"), ck.get(p + "k_sconv.weight_proj"), xk, KH)
            v = sconv_dynamic(v, ck.get(p + "v_sconv.static_w"), ck.get(p + "v_sconv.weight_proj"), xv, KH)
            tau = 1 + c["log_scaling_alpha"] * torch.log(((pos.float() + 1) / c["log_scaling_n_floor"]).clamp(min=1))
        q = l2clip(q.view(T, H, hd), c["qk_l2_clip_threshold"], ck.get(p + "q_l2_clip.scale"), tau)
        k = l2clip(k.view(T, KH, hd), c["qk_l2_clip_threshold"])
        r = l2clip(r.view(T, H, c["d_rel"]), c["rel_l2_clip_threshold"], ck.get(p + "rel_l2_clip.scale"), tau)
        v = v.view(T, KH, hd)
        if c["use_value_norm_no_gamma"]:
            v = rms(v, eps=c["rms_norm_eps"])
        g = H // KH
        k = k[:, :, None].expand(-1, -1, g, -1).reshape(T, H, hd)
        v = v[:, :, None].expand(-1, -1, g, -1).reshape(T, H, hd)
        scores = torch.einsum("thd,shd->hts", q, k) * hd ** -0.5
        prof = torch.einsum("thr,re->hte", r, ck.get(p + "rel_logits_proj.proj"))  # [H, T, E]
        dist = pos[:, None] - pos[None, :]
        off = dist.clamp(0, rel_extent - 1)
        rel = prof.gather(-1, off[None].expand(H, -1, -1))
        rel = rel.masked_fill(((dist < 0) | (dist >= rel_extent))[None], 0)
        scores = scores + rel
        allowed = dist >= 0
        if local:
            allowed = allowed & (dist < c["sliding_window_size"])
        scores = scores.masked_fill(~allowed[None], float("-inf"))
        withsink = torch.cat((scores, sink.T.unsqueeze(-1)), -1)
        prob = withsink.softmax(-1)[..., :-1]
        ctx = torch.einsum("hts,shd->thd", prob, v).reshape(T, H * hd)
        att = ctx * torch.sigmoid(gate)
        return att @ ck.get(p + "wo_ud.weight").T

    def expert(self, i, e):
        key = (i, e)
        if key not in self.expert_cache:
            if len(self.expert_cache) > 48:
                self.expert_cache.pop(next(iter(self.expert_cache)))
            p = f"model.llm.layers.{i}.mlp.experts."
            self.expert_cache[key] = (decode_expert(self.ck, p + "w13_weight", e), decode_expert(self.ck, p + "w2_weight", e))
        return self.expert_cache[key]

    def moe(self, i, x):
        c, ck, p = self.c, self.ck, f"model.llm.layers.{i}.mlp."
        logits = x @ ck.get(p + "gate.weight").T
        s = torch.sigmoid(logits)
        choice = s + ck.get(p + "gate.bias") if c.get("use_gate_bias", True) else s
        idx = torch.topk(choice, c["num_experts_per_tok"], dim=-1)[1]
        w = s.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * c["route_scale"]
        out = torch.zeros_like(x)
        gc, uc = c["mlp_gate_softcap"], c["mlp_up_softcap"]
        for e in idx.unique().tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            w13, w2 = self.expert(i, e)
            gu = x[rows] @ w13.T
            gate, up = gu[:, 0::2], gu[:, 1::2]
            act = gc * torch.tanh(gate / gc) * torch.sigmoid(gate) * (uc * torch.tanh(up / uc))
            act = act * w[rows, slot][:, None]
            out.index_add_(0, rows, act @ w2.T)
        return out

    def layer(self, i, state, pos, bank=None, mq=None):
        c, ck = self.c, self.ck
        blocks, partial = state
        local = i in c["local_layer_ids"]
        boundary = i % c["n_layers_per_attn_res_block"] == 0
        pre = f"model.llm.layers.{i}."
        normv = c["attn_res_normalize_values"]
        nq = 1 if local else 3
        if i == 0:
            streams = [partial] * nq
        else:
            aq = ck.get(f"model.llm.attn_res.attn_queries.{i - 1}").reshape(nq, -1)
            streams = list(mix(blocks, partial, aq, normv).unbind(0))
        norms = ["attn_norm"] if local else ["q_input_norm", "k_input_norm", "v_input_norm"]
        messages = None
        if bank is not None:
            messages = mix(bank[0], bank[1], mq, True)
            if local:
                streams, norms = streams * 3, norms * 3
            streams = [controller(ck, pre + f"controllers.{n}.", s, m) for n, s, m in zip(("attn", "k", "v"), streams, messages)]
        normed = [rms(s, ck.get(pre + n + ".weight"), c["rms_norm_eps"]) for n, s in zip(norms, streams)]
        if len(normed) == 1:
            normed = normed * 3
        att = self.attention(i, normed[0], normed[1], normed[2], pos)
        att = sconv_static(att, ck.get(pre + "attn_sconv.weight"))
        if boundary:
            blocks = (*blocks, partial)
            partial = att
        else:
            partial = partial + att
        ms = mix(blocks, partial, ck.get(f"model.llm.attn_res.mlp_queries.{i}").reshape(1, -1), normv)[0]
        if messages is not None:
            ms = controller(ck, pre + "controllers.mlp.", ms, messages[3])
        mi = rms(ms, ck.get(pre + "mlp_norm.weight"), c["rms_norm_eps"])
        mo = sconv_static(self.moe(i, mi), ck.get(pre + "mlp_sconv.weight"))
        return (blocks, partial + mo)

    def forward(self, ids):
        c, ck = self.c, self.ck
        ids = torch.tensor(ids)
        pos = torch.arange(len(ids))
        x = ck.raw("model.llm.embed.weight")[ids].float()
        x = rms(x, ck.get("model.llm.embed_norm.weight"), c["rms_norm_eps"])
        state = ((), x)
        L = c["num_hidden_layers"]
        if self.loop is None:
            for i in range(L):
                state = self.layer(i, state, pos)
        else:
            cs, ce, passes = self.loop["core_start"], self.loop["core_end"], self.loop["num_passes"]
            q = ck.get("model.llm.middle_cycle_cross_pass_queries")
            kvq = ck.get("model.llm.middle_cycle_cross_pass_kv_queries")
            for i in range(cs):
                state = self.layer(i, state, pos)
            prelude, bank = state, None
            for pi in range(passes):
                if pi:
                    bank = (state[0][len(prelude[0]) + 1 :], state[1])
                    state = prelude
                for off, i in enumerate(range(cs, ce)):
                    a, b = 2 * off, 2 * off + 1
                    mq = None if bank is None else torch.stack((q[a], kvq[a], kvq[b], q[b]))
                    state = self.layer(i, state, pos, bank, mq)
            for i in range(ce, L):
                state = self.layer(i, state, pos)
        oq = ck.get("model.llm.attn_res.output_query").reshape(1, -1)
        h = mix(state[0], state[1], oq, c["attn_res_normalize_values"])[0]
        h = rms(h, ck.get("model.llm.norm.weight"), c["rms_norm_eps"])
        un = ck.raw("model.llm.unembed.weight")
        logits = torch.cat([h @ un[r : r + 32768].float().T for r in range(0, un.shape[0], 32768)], -1)
        cap = c["final_logit_softcapping"]
        logits = cap * torch.tanh(logits / cap)
        logits[:, c["unpadded_vocab_size"] :] = float("-inf")
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--text")
    ap.add_argument("--out")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.ids:
        ids = [int(t) for t in a.ids.split(",")]
    else:
        from tokenizers import Tokenizer

        ids = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")).encode(a.text).ids
    print("ids", ",".join(map(str, ids)))
    m = Model(a.model)
    logits = m.forward(ids)
    if a.out:
        with open(a.out, "wb") as f:
            f.write(struct.pack("<II", *logits.shape))
            f.write(logits.contiguous().numpy().astype("<f4").tobytes())
    lp = logits.log_softmax(-1)
    if len(ids) > 1:
        nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).mean().item()
        print(f"nll {nll:.6f} ppl {math.exp(nll):.4f} over {len(ids) - 1} tokens")
    top = lp[-1].topk(a.topk)
    print("top", [(int(i), round(float(v), 4)) for v, i in zip(top.values, top.indices)])
    print("argmax", logits.argmax(-1).tolist())


if __name__ == "__main__":
    sys.exit(main())
