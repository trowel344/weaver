#!/usr/bin/env python3
"""Derive a looped Inkling 2 fixture (`inkling2_loop`) from tiny-random/inkling-2.

The published tiny fixture has no loop. This copies its text tensors, adds the
loop's message queries and per-layer controllers (seeded, larger than the
fixture's 0.02 so the later passes visibly change the logits), and writes a
config with `loop_config` over a core that starts on a depth-block boundary,
as the released model's does.

    python bench/make_inkling_loop_fixture.py target/hf/tiny-inkling2 target/hf/tiny-inkling2-loop
"""

import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main(src, dst, core=(6, 11), passes=3, rank=8, window=16, rel_extent=24):
    os.makedirs(dst, exist_ok=True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    t = cfg["text_config"]
    t["model_type"] = "inkling2_loop_text"
    t["loop_config"] = {"core_start": core[0], "core_end": core[1], "num_passes": passes, "gate_rank": rank, "is_varloop": False}
    # Short windows so a 46-token test wraps the local KV ring, passes the
    # relative-bias extent on full layers, and turns length scaling on.
    t["sliding_window_size"] = window
    t["rel_extent"] = rel_extent
    t["log_scaling_n_floor"] = 8
    cfg["model_type"] = "inkling2_loop"
    cfg["architectures"] = ["Inkling2LoopForConditionalGeneration"]
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    out = {}
    with safe_open(os.path.join(src, "model.safetensors"), "pt") as fh:
        for k in fh.keys():
            if k.startswith("model.llm."):
                v = fh.get_tensor(k)
                if k.endswith("attn.rel_logits_proj.proj"):
                    layer = int(k.split(".")[3])
                    v = v[:, : (window if layer in t["local_layer_ids"] else rel_extent)].contiguous()
                out[k] = v
    d = t["hidden_size"]
    g = torch.Generator().manual_seed(1234)
    n = core[1] - core[0]
    out["model.llm.middle_cycle_cross_pass_queries"] = torch.randn(2 * n, d, generator=g)
    out["model.llm.middle_cycle_cross_pass_kv_queries"] = torch.randn(2 * n, d, generator=g)
    for i in range(*core):
        for name in ("attn", "k", "v", "mlp"):
            p = f"model.llm.layers.{i}.controllers.{name}."
            out[p + "down_weight"] = (torch.randn(rank, 2 * d, generator=g) * 0.2).bfloat16()
            out[p + "gain_weight"] = (torch.randn(d, rank, generator=g) * 0.5).bfloat16()
            out[p + "forget_weight"] = (torch.randn(d, rank, generator=g) * 0.5).bfloat16()
    save_file(out, os.path.join(dst, "model.safetensors"))
    print("wrote", dst, len(out), "tensors")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
