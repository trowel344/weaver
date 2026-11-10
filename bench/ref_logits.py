#!/usr/bin/env python3
"""Dump HuggingFace reference logits for the tiny fixtures (DESIGN.md §14).

`crates/weaver-engine/tests/reference.rs` compares the engine's own logits
against these files. That is the only test which validates *numerics* against
something other than the engine itself: the four family properties in
`tests/families.rs` are all self-consistency oracles.

Run from the project root:

    python3 bench/ref_logits.py

Writes `target/hf/<Family>/ref_logits.bin` (raw little-endian f32, `[seq][vocab]`)
plus `ref_meta.json`. Attention is forced to `eager` so the comparison is against
plain softmax attention rather than a fused SDPA kernel, and the model is kept in
f32 so quantization is not a confounder.

Guarantee: this script refuses to write a reference it cannot trust. If any
checkpoint tensor is missing from the model (meaning `transformers` invented a
random one), it fails loudly instead of producing logits that disagree with a
correct engine. The Qwen3-MoE tiny fixture is exactly this case: it ships
`mlp.router.weight` while `Qwen3MoeForCausalLM` expects `mlp.gate.weight`, so
`from_pretrained` would silently randomize the router.
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, __version__ as TRANSFORMERS_VERSION

FAMILIES = [
    "LlamaForCausalLM",
    "MixtralForCausalLM",
    "OLMoEForCausalLM",
    "Qwen2MoEForCausalLM",
    "Qwen3MoeForCausalLM",
    "DeepseekV3ForCausalLM",
    # Real trained checkpoints.
    "SmolLM2-135M",
    "Qwen2.5-0.5B",
]

# Checkpoint name -> parameter name, by trailing suffix. Only applied when the
# plain load leaves a tensor unaccounted for.
ALIASES = [(".mlp.router.weight", ".mlp.gate.weight")]

ROOT = os.environ.get("WEAVER_FIXTURES", "target/hf")
N = 8


def prompt(vocab):
    """Must stay in sync with `prompt()` in tests/families.rs and reference.rs."""
    return [(i * 37 + 11) % vocab for i in range(N)]


def remap(state):
    out = dict(state)
    for src, dst in ALIASES:
        for k in [k for k in out if k.endswith(src)]:
            out[k[: -len(src)] + dst] = out.pop(k)
    return out


def load(d):
    """Load exact f32 weights, or raise if the model would invent any parameter."""
    cfg = AutoConfig.from_pretrained(d, local_files_only=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        d,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    missing, unexpected = info.get("missing_keys") or [], info.get("unexpected_keys") or []
    if not missing and not unexpected:
        return model.eval(), "from_pretrained"

    # Retry with the checkpoint's tensor names mapped onto the model's. Anything
    # still missing means the reference would be partly random, so stop.
    sd = load_file(os.path.join(d, "model.safetensors"))
    sd = {k: v.float() for k, v in remap(sd).items()}
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    model = model.to(torch.float32)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"cannot load {os.path.basename(d)} exactly: missing={missing[:4]} "
            f"unexpected={unexpected[:4]}"
        )
    return model.eval(), "remapped"


def dump(family):
    d = os.path.join(ROOT, family)
    if not os.path.exists(os.path.join(d, "config.json")):
        print(f"SKIP {family}: no fixture at {d}")
        return True
    model, how = load(d)
    vocab = model.config.vocab_size
    ids = torch.tensor([prompt(vocab)], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    arr = logits.contiguous().numpy()
    arr.astype("<f4").tofile(os.path.join(d, "ref_logits.bin"))
    json.dump(
        {
            "family": family,
            "ids": prompt(vocab),
            "shape": list(arr.shape),
            "dtype": "float32",
            "attn": "eager",
            "load": how,
            "torch": torch.__version__,
            "transformers": TRANSFORMERS_VERSION,
        },
        open(os.path.join(d, "ref_meta.json"), "w"),
        indent=1,
    )
    print(f"OK   {family:26s} logits{tuple(arr.shape)}  max|logit|={abs(arr).max():.4f}  [{how}]")
    return True


def main():
    torch.set_grad_enabled(False)
    ok = True
    for fam in FAMILIES:
        try:
            ok &= dump(fam)
        except Exception as e:  # one family failing is data, not a reason to stop
            ok = False
            print(f"FAIL {fam}: {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
