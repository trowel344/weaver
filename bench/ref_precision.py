#!/usr/bin/env python3
"""How much would *any* f32 implementation differ from the reference?

Runs each fixture twice with HuggingFace's own code — once in float32, once in
float64 — and reports the headroom. This separates two very different
explanations for an engine disagreeing with `ref_logits.bin`:

  * a real convention/implementation bug (divergence exceeds this headroom), or
  * an ill-conditioned model, where f32 rounding alone flips saturated softmax
    decisions (the random tiny DeepSeek has hidden=8 with intermediate=2048 and
    routed_scaling 2.5, so it is wildly ill-conditioned).

Run after `bench/ref_logits.py`; reads the same prompt.
"""
import os

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

FAMILIES = [
    "LlamaForCausalLM",
    "MixtralForCausalLM",
    "OLMoEForCausalLM",
    "Qwen2MoEForCausalLM",
    "Qwen3MoeForCausalLM",
    "DeepseekV3ForCausalLM",
]
ROOT = os.environ.get("WEAVER_FIXTURES", "target/hf")
N = 8


def prompt(vocab):
    return [(i * 37 + 11) % vocab for i in range(N)]


def run(d, dtype):
    cfg = AutoConfig.from_pretrained(d, local_files_only=True)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").to(dtype)
    sd = {k: v.to(dtype) for k, v in load_file(os.path.join(d, "model.safetensors")).items()}
    for k in [k for k in sd if k.endswith(".mlp.router.weight")]:
        sd[k[: -len(".mlp.router.weight")] + ".mlp.gate.weight"] = sd.pop(k)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"missing={missing[:3]} unexpected={unexpected[:3]}")
    model.eval()
    ids = torch.tensor([prompt(model.config.vocab_size)], dtype=torch.long)
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits[0]


def main():
    torch.set_grad_enabled(False)
    print(f"{'family':26s} {'f32 vs f64 (per position)':>12s}   {'logit scale':>10s}")
    for fam in FAMILIES:
        d = os.path.join(ROOT, fam)
        if not os.path.exists(os.path.join(d, "config.json")):
            print(f"SKIP {fam}")
            continue
        a = run(d, torch.float32).double()
        b = run(d, torch.float64)
        per = (a - b).abs().max(dim=-1).values.tolist()
        bar = " ".join(f"{x:.1e}" for x in per)
        print(f"{fam:26s} {bar}   {b.abs().max().item():10.2f}")


if __name__ == "__main__":
    main()
