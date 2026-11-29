# Models on this box — the size ladder

What actually decodes here, measured on the target box: RTX 4060 Laptop (8 GiB),
15 GiB DDR4, NVMe, `--no-think`, greedy, a fresh process per run, writers' own
prompts. Every number is wall-clock for the whole generation, prefill included.

| model | total / active | on disk | decode | TTFT | notes |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (dense) | 0.5 B / 0.5 B | 1.0 G (bf16) | **97.2 tok/s** | 48 ms | the quality fixture; runs straight from the HF directory |
| Qwen3.5-4B (dense hybrid) | 4.2 B / 4.2 B | 8.8 G (bf16) | **42–46 tok/s** | 270 ms | GDN + full attention, `attn_output_gate`; no packing step |
| Qwen3-30B-A3B (MoE) | 30 B / 3 B | 21 G packed | **24.5 tok/s** | — | gate A2, 98.8 % disk-free (`GOALS.md`) |
| Qwen3.5-35B-A3B (GPTQ Int4) | 34.7 B / 3 B | 25 G packed | **21.1 tok/s** | 3.2 s | 188 tokens, 88 % hit, 12.9 GB read from the drive |
| Ornith-1.5-35B-A3B (hybrid) | 34.7 B / 3 B | 25 G packed | **15.1 tok/s** | — | gate V3-A, 94.1 % disk-free (`GOALS.md`) |
| Inkling-2-Mini (looped) | 26.4 B / 3.4 B | 19.5 G as released | **8.5 tok/s** | — | at 16k context, i4 KV (`GOALS.md`) |
| Qwen3.5-122B-A10B (GPTQ Int4) | 122 B / 10 B | 81 G packed | **2.0 tok/s** | 8.7 s | 128 tokens greedy, 47 % hit, 139.2 GB read, 2,284 slots (1,000 card + 1,284 RAM), ctx 8192; 10.4 GB peak RSS |

## What each row is for

- **0.5B / 4B** — the dense path, from a plain HuggingFace directory. No packer,
  no container, no tuning: `weaver --model DIR`.
- **30B / 35B** — the reason the project exists. The weights do not fit VRAM, so
  the hot set of experts lives on the card and the rest is streamed from the
  drive behind the compute. 35B-A3B is a *hybrid*: 30 GatedDeltaNet layers and
  10 full-attention layers, dispatched from `layer_types` with no per-family code.
- **Inkling-2-Mini** — the hard case: a depth-mixed, looped decoder whose 48
  layer applications each need their own KV.
- **122B** — the same machinery at four times the resident expert set. Its dense
  half is 5.3 B parameters: 23 GB at f32 on disk, 10.6 GB as bf16 in RAM, 2.8 GB
  as int4 on the card. 10.6 GB does not fit beside a 15 GB box's other work, so
  `WEAVER_SHED_ON_LOAD` registers each layer at 4 bits and releases its host
  pages before the next layer loads; the peak is 5.97 GB without a RAM tier
  (10.4 GB with one), and the run above is the whole model, not a subset of
  layers. The pre-shed bf16 mirror is skipped for the same reason
  (`upload_to_gpu` leaves the projections the 4-bit registration is about to
  replace).
- **Throttling the 122B (measured 2026-11-29).** At the budget's 844 card slots
  it hits 37 % and decodes 1.8 tok/s. The cache is the lever, not context:
  `--slots 1000` plus `WEAVER_RAM_GIB=6` gives 2,284 slots, **46 %** over 64
  tokens and **47 %** over 128 (2.0 tok/s, 139 GB read). 8 GiB of RAM slots
  OOM-kills this 15 GB box; 6 GiB peaks at 10.4 GB RSS. Context 2K vs 8K made
  no difference at 64 tokens, so 8K is used for headroom. Router prefetch
  reports 58 % but reads 88 GB and runs slower (1.9 tok/s) — rejected.
  The command:

  ```bash
  WEAVER_CTX=8192 WEAVER_RAM_GIB=6 WEAVER_NO_TUI=1 WEAVER_GPU=1 \
  WEAVER_HOST_BF16=1 ./target/release/weaver \
    --dense target/qwen35-122b/dense --experts target/qwen35-122b/experts.q4 \
    --slots 1000 --prompt "…" --max 128 --temp 0 --no-think
  ```

## Adding a model

```bash
# 1. fetch (any bf16 safetensors checkpoint)
hf download Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 --local-dir target/qwen35-35b-gptq

# 2. pack: dense half as f32 layers, experts as int4 blobs
./target/release/pack_q4 --src target/qwen35-35b-gptq \
    --dense target/qwen35-35b/dense --container target/qwen35-35b/experts.q4 --recover

# 3. run. A packed checkpoint defaults to bf16 host weights and a 4-bit dense
#    half on the card; those are the settings every number above uses.
WEAVER_NO_TUI=1 WEAVER_GPU=1 WEAVER_HOST_BF16=1 WEAVER_DENSE_Q4=1 \
  ./target/release/weaver --dense target/qwen35-35b/dense \
    --experts target/qwen35-35b/experts.q4 --prompt "…" --max 200 --no-think
```

`--recover` is for a checkpoint that already ships GPTQ int4: its own rounding is
recovered rather than re-quantized. A bf16 source takes the same command without
it. `weaver chat` discovers packed checkpoints on its own; `bench_a2` prints the
per-token breakdown (hit rate, MB/token, wait vs compute).
