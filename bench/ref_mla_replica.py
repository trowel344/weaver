#!/usr/bin/env python3
"""Independent DeepSeek-V2/V3 MLA layer replica: plain rope vs YaRN.

The engine and `transformers` disagree on the tiny DeepSeek-V3 fixture at the
last position only. This script recomputes layer 0 from the checkpoint with the
engine's *stated* formula and compares against `transformers`' own layer-0
output (`ref_trace_h1.bin`), so it arbitrates without involving engine code.

Two things make this model a nasty reference: hidden=8 with intermediate=2048
and routed_scaling=2.5 leaves hidden states of magnitude ~1e3, and its attention
weights come out exactly one-hot (top1/top2 ratios above 1e21). The softmax is
saturated, so *any* difference in the scores flips the winner and changes the
row by ~100%. That is why an arithmetic-only disagreement cannot stay small here.

The variant that reproduces `transformers` is the convention the engine must
implement.

    python3 bench/ref_mla_replica.py
"""
import json
import math
import os

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig

ROOT = os.environ.get("WEAVER_FIXTURES", "target/hf")
FAMILY = "DeepseekV3ForCausalLM"
N = 8


def yarn_inv_freq(dim, theta, factor, beta_fast, beta_slow, orig_max, dt):
    """transformers' `_compute_yarn_parameters`, written out."""
    inv = theta ** (-torch.arange(0, dim, 2, dtype=dt) / dim)

    def correction_dim(num_rotations):
        return (dim * math.log(orig_max / (num_rotations * 2 * math.pi))) / (2 * math.log(theta))

    low = max(math.floor(correction_dim(beta_fast)), 0)
    high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    # Ramp from 1 (interpolate / low freq) to 0 (extrapolate / high freq).
    ramp = torch.clamp((torch.arange(dim // 2, dtype=dt) - low) / (high - low), 0, 1)
    interp = inv / factor
    return interp * ramp + inv * (1 - ramp)


def main():
    d = os.path.join(ROOT, FAMILY)
    raw = json.load(open(os.path.join(d, "config.json")))
    theta = float(raw.get("rope_theta", 10000.0))
    rs = raw.get("rope_scaling") or {}
    print(f"  rope_scaling: {rs}")
    cfg = AutoConfig.from_pretrained(d, local_files_only=True)
    eps = cfg.rms_norm_eps
    nh, nope, rope, vd = (
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.qk_rope_head_dim,
        cfg.v_head_dim,
    )
    kvl = cfg.kv_lora_rank
    ids = [(i * 37 + 11) % cfg.vocab_size for i in range(N)]

    ref = np.fromfile(os.path.join(d, "ref_trace_h1.bin"), dtype="<f4").copy()
    ref = torch.from_numpy(ref).view(N, -1).float()
    mag = ref.abs().max(dim=-1).values

    for dt in (torch.float64, torch.float32):
        sd = {k: v.to(dt) for k, v in load_file(os.path.join(d, "model.safetensors")).items()}
        L = "model.layers.0."
        A = lambda n: sd[L + "self_attn." + n]

        def rms(v, w):
            return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * w

        x = sd["model.embed_tokens.weight"][torch.tensor(ids)]
        h = rms(x, sd[L + "input_layernorm.weight"])
        qa = rms(h @ A("q_a_proj.weight").T, A("q_a_layernorm.weight"))
        q = (qa @ A("q_b_proj.weight").T).view(N, nh, nope + rope)
        kva = h @ A("kv_a_proj_with_mqa.weight").T
        ckv = rms(kva[:, :kvl], A("kv_a_layernorm.weight"))
        kvb = ckv @ A("kv_b_proj.weight").T
        kn = kvb.view(N, nh, nope + vd)[:, :, :nope]
        v = kvb.view(N, nh, nope + vd)[:, :, nope:]
        kpe = kva[:, kvl:]

        for yarn in (False, True):
            if yarn:
                inv = yarn_inv_freq(
                    rope,
                    theta,
                    float(rs.get("factor", 1.0)),
                    float(rs.get("beta_fast", 32)),
                    float(rs.get("beta_slow", 1)),
                    int(rs.get("original_max_position_embeddings", 4096)),
                    dt,
                )
            else:
                inv = theta ** (-torch.arange(0, rope, 2, dtype=dt) / rope)
            ang = torch.outer(torch.arange(N, dtype=dt), inv)
            cos, sin = ang.cos(), ang.sin()
            half = rope // 2

            def rotate(t):  # t: [N, ..., rope]
                a, b = t[..., :half], t[..., half:]
                c = cos.reshape(N, *([1] * (t.dim() - 2)), half)
                s = sin.reshape(N, *([1] * (t.dim() - 2)), half)
                return torch.cat([a * c - b * s, b * c + a * s], dim=-1)

            qp = rotate(q[..., nope:])
            kp = rotate(kpe.unsqueeze(1)).squeeze(1)
            scale = (nope + rope) ** -0.5
            w = torch.zeros(N, nh, N, dtype=dt)
            for i in range(N):
                for hh in range(nh):
                    sc = torch.stack(
                        [q[i, hh, :nope] @ kn[t, hh] + qp[i, hh] @ kp[t] for t in range(i + 1)]
                    ) * scale
                    w[i, hh, : i + 1] = torch.softmax(sc, dim=-1)

            o = torch.einsum("iht,thd->ihd", w, v)
            x1 = x + o.reshape(N, nh * vd) @ A("o_proj.weight").T
            h2 = rms(x1, sd[L + "post_attention_layernorm.weight"])
            M = lambda n: sd[L + "mlp." + n]
            mlp = (
                torch.nn.functional.silu(h2 @ M("gate_proj.weight").T) * (h2 @ M("up_proj.weight").T)
            ) @ M("down_proj.weight").T
            out = (x1 + mlp).float()
            dev = (out - ref).abs().max(dim=-1).values
            tag = f"{str(dt).split('.')[-1]:7s} yarn={int(yarn)}"
            print(f"  {tag} abs: " + " ".join(f"{x:8.1e}" for x in dev.tolist()))
            print(f"  {tag} rel: " + " ".join(f"{(a / m).item():8.1e}" for a, m in zip(dev, mag)))


if __name__ == "__main__":
    main()
