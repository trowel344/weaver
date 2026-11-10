#!/usr/bin/env python3
"""The ceiling: the same checkpoints fully resident in VRAM, via PyTorch.

The engine's success metric is decode throughput relative to a fully-resident
baseline, so this prints that baseline on this GPU (RTX 4060 Laptop, 8 GiB) for
the real checkpoints. bf16 here, because that is what a real serving stack uses.

    python3 bench/gpu_baseline.py
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM

MODELS = ["SmolLM2-135M", "Qwen2.5-0.5B"]
ROOT = os.environ.get("WEAVER_FIXTURES", "target/hf")
PROMPT = 64
DECODE = 32


def main():
    if not torch.cuda.is_available():
        print("no CUDA device")
        return
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"{'model':14s} {'vram MiB':>9s} {'TTFT ms':>9s} {'tok/s':>8s}")
    for name in MODELS:
        d = os.path.join(ROOT, name)
        if not os.path.isdir(d):
            print(f"{name:14s} (not downloaded)")
            continue
        m = AutoModelForCausalLM.from_pretrained(
            d, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        ).eval()
        ids = torch.tensor(
            [[(i * 37 + 11) % m.config.vocab_size for i in range(PROMPT)]], device="cuda"
        )
        mask = torch.ones_like(ids)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            # The first call pays CUDA context setup and kernel selection; timing
            # it as TTFT produced a negative tok/s, so burn one call first.
            m.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=1, do_sample=False, use_cache=True
            )
            torch.cuda.synchronize()

            # 1 new token = prefill + one decode step, a stand-in for TTFT.
            t = time.perf_counter()
            m.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=1, do_sample=False, use_cache=True
            )
            torch.cuda.synchronize()
            ttft = (time.perf_counter() - t) * 1e3

            t = time.perf_counter()
            m.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=DECODE + 1,
                do_sample=False,
                use_cache=True,
            )
            torch.cuda.synchronize()
            total = time.perf_counter() - t
        tps = DECODE / (total - ttft / 1e3)
        print(
            f"{name:14s} {torch.cuda.max_memory_allocated() / 2**20:9.0f} "
            f"{ttft:9.1f} {tps:8.1f}"
        )


if __name__ == "__main__":
    main()
