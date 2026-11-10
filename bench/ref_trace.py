#!/usr/bin/env python3
"""Dump HuggingFace intermediate tensors to localize a forward-pass mismatch.

`bench/ref_logits.py` says *that* the engine disagrees; this says *where*. It
writes, for each fixture, the token embedding rows and the per-layer
`hidden_states` for the same prompt `tests/reference.rs` uses:

    target/hf/<Family>/ref_trace_<tensor>.bin   raw little-endian f32

Compare the embedding first: if the engine's embedding rows match, the weights
and their layout are read correctly and the disagreement is in the stack.
"""
import os
import sys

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


def dump(family):
    d = os.path.join(ROOT, family)
    if not os.path.exists(os.path.join(d, "config.json")):
        print(f"SKIP {family}")
        return
    cfg = AutoConfig.from_pretrained(d, local_files_only=True)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").to(torch.float32)
    sd = {k: v.float() for k, v in load_file(os.path.join(d, "model.safetensors")).items()}
    # Same alias fix as ref_logits.py (Qwen3-MoE ships mlp.router.weight).
    for k in [k for k in sd if k.endswith(".mlp.router.weight")]:
        sd[k[: -len(".mlp.router.weight")] + ".mlp.gate.weight"] = sd.pop(k)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"FAIL {family}: missing={missing[:3]} unexpected={unexpected[:3]}")
        return
    model.eval()
    ids = torch.tensor([prompt(model.config.vocab_size)], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)

    emb = model.get_input_embeddings()(ids)[0].float()
    emb.numpy().astype("<f4").tofile(os.path.join(d, "ref_trace_embed.bin"))

    # hidden_states: [embed_out, layer0_out, ..., final_norm_out]
    for i, h in enumerate(out.hidden_states):
        h[0].float().contiguous().numpy().astype("<f4").tofile(
            os.path.join(d, f"ref_trace_h{i}.bin")
        )
    print(
        f"OK   {family:26s} embed{tuple(emb.shape)}  "
        f"{len(out.hidden_states)} hidden states of {tuple(out.hidden_states[0].shape[1:])}"
    )


def main():
    torch.set_grad_enabled(False)
    for fam in FAMILIES:
        try:
            dump(fam)
        except Exception as e:
            print(f"FAIL {fam}: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
