# Benchmarks

Every number here was measured on one machine: RTX 4060 Laptop (8 GiB), 15 GiB RAM, NVMe.

## Against llama.cpp

Same laptop, same model (Ornith-1.5-35B-A3B, a 35B mixture of experts), both at
4 bits with an 8-bit KV cache. Decode speed after the context has been filled with
that many tokens:

| context | llama.cpp | Weaver | |
|---|---|---|---|
| short prompt, cold start | **27.5 tok/s** | 24.4 tok/s | llama.cpp 13% ahead |
| short prompt, warmed up | 27.5 tok/s | **51.7 tok/s** | **1.9×** |
| 32k | 11.7 tok/s | **28.3 tok/s** | **2.4×** |
| 98k | 8.3 tok/s | **19.9 tok/s** | **2.4×** |

Reading the 98k-token prompt took Weaver 3.6 minutes; llama.cpp spent roughly half an
hour on its fill (wall clock, so treat it as rough). On a short prompt llama.cpp is
the faster engine. Once an agent has a real working context, Weaver is.

How it was run, so anyone can check it:

- **llama.cpp** (`llama-bench`, CUDA build): `-ngl 99 -fa 1 -t 6 -ctk q8_0 -ctv q8_0
  -d <depth> -p 0 -n 64`, Q4_K_M GGUF, the best of two `-ncmoe` splits at each depth
  (`29` short, `34` at 32k, `37` at 98k; fewer experts on the CPU did not fit).
- **Weaver**: `bench_a2` with `WEAVER_GPU=1 WEAVER_DENSE_Q4=1 WEAVER_HOST_BF16=1
  WEAVER_RAM_GIB=auto WEAVER_KV_WIDTH=i8` (CPU experts on, the default after 0.5.0),
  the prompt being WikiText-2 (real text, no repeats), 64 tokens generated. `bench_a2`
  starts every run with an empty expert cache. The warmed-up row is the same run with a
  64-token prompt and 1,024 steps, averaging steps 512-1024 (`WEAVER_A2_WINDOW=64`);
  its context is 576-1,088 tokens. `llama-bench` runs a warm-up pass before it
  measures, so its numbers are warm in every row.
- llama.cpp: one run per setting, measured 2026-12-02 and not re-run since (its
  code did not change; Weaver's did). Weaver: measured 2026-12-08 on master after
  0.5.0, the mean of three runs at short (24.1-24.6 cold, 51.2-52.2 warm) and 32k
  (27.7-29.3) and of two at 98k (19.9-20.0). Each run in an 11 GiB memory cgroup.
  Expect ~10% run to run on this box.
- A cold short prompt is slower than 32k because a 64-token prompt leaves the cache
  nearly empty, so the first steps read experts from the SSD; a long prompt fills it
  first. The warm-up curve (steps 0-64 to 960-1024: 23.5, 33, 41, 48, 53 tok/s) and a
  saved warm start that was measured and dropped are in GOALS.md (2026-12-08).

The llama.cpp model is ~22 GB and memory-mapped, so on a 15 GiB machine the
desktop stalls while it runs. Weaver reads experts with `O_DIRECT` and its RAM tier
gives memory back when the machine needs it; in these runs the desktop stayed usable
(observed, not measured).

## What runs here

Measured on the box, one fresh process per run, real prompts, prefill included
(the Qwen4 row: `bench_a2`, 64-token prompt, 400 teacher-forced decode tokens):

| model | total / active | on disk | decode |
|---|---|---|---|
| Qwen2.5-0.5B, dense | 0.5 B | 1.0 G | 97 tok/s |
| Qwen3.5-4B, dense hybrid | 4.2 B | 8.8 G | 42–46 tok/s |
| Ornith-1.5-9B, dense hybrid | 9.0 B | 19 G | 46–50 tok/s short, 32–35 at 120k; 58 with `WEAVER_MTP=1` |
| Qwen3.5-35B-A3B, MoE + GDN | 35 B / 3 B | 25 G | 21 tok/s, 88 % disk-free |
| Qwen3.5-122B-A10B, MoE | 122 B / 10 B | 79 G packed | see `bench/MODELS.md` |
| Qwen4-35B-A3B (Q4_K_M), MoE + GDN + hyper-connections + sparse attention | 35 B / 3 B | 17 G experts + 11 G dense | 28–30 tok/s (int4 experts, NLL 1.61); 20 tok/s with its own Q4_K blocks (`WEAVER_EXPERTS=native`, NLL 1.52); 28.9 past its 2k selector bound |

`bench/MODELS.md` has the whole ladder, the exact commands, and what each row
proves.

## Engineering bench

`bench/engbench.py` asks hard problems across electrical, mechanical, materials,
civil, chemical, aerospace, control and manufacturing engineering, plus open design
prompts. Numeric tasks end with a checkable `ANSWER: <value>` line, so a run needs no
human in the loop; design tasks are reported for review and can be scored by a second
model (`--judge-model`). It talks to `weaver serve` over the OpenAI-compatible API and
records the model's `reasoning_content` separately from its answer.

```bash
./target/release/weaver serve --port 8123
python3 bench/engbench.py --model Inkling-2-Mini-UD-IQ2_XXS
python3 bench/engbench.py --only electrical,mechanical --limit 4
python3 bench/engbench.py --list
```

Results land in `bench/engbench-runs/<UTC stamp>/` (`report.md`, `results.json`, one
markdown file per task). A first sample on Inkling 2 Mini UD-IQ2_XXS: the two numeric
tasks tried (buck ripple, gear train) passed, with reasoning streamed on both and the
first reasoning delta at 1.3-1.4 s.

## Gates

`bench/gate.sh` is the single check. It runs the test suite, compares decode speed
against a torch bf16 baseline, measures **quality** as perplexity against the same model
in f32, and — when the large checkpoints are present on disk — decodes a 30B MoE and a
35B hybrid from cold. Gates whose checkpoints are absent print `NOT RUN` and never count
as a pass. It exits non-zero if any gate fails.

Requires no network and no crates.io access: the workspace has **zero external
dependencies**. JSON parsing, safetensors reading, byte-level BPE, f16/bf16 conversion,
and the whole CUDA FFI are hand-written.

### Current state

| gate | result |
|---|---|
| A1 — beat torch bf16 on models that fit | **PASS** — 4.06× / 1.78× |
| B — agree with HF on 8 families | **PASS** — 302 tests, ~3e-7 on fixtures |
| C — quality within the perplexity bar | **PASS** — 10.0323 vs 9.4014 f32, **+6.7%** against +8% (was +33%) |
| D — context: 32k without OOM | **PASS** — 0.009% cost for a narrow cache; attention 0.37 ms/layer at 18k |
| A2 — 30B MoE from disk | **PASS** — 48.0 tok/s at 98.8% disk-free |
| V3-A — 35B hybrid | **PASS** — 26.2 tok/s at 94.3% disk-free |

The bar is set by GPTQ-class 4-bit (+5.3%). Weaver's dense half is solved with the
error-compensated quantizer in `crates/weaver-engine/src/gptq_solve.rs`, at group 32
with 64 calibration windows: +6.7% on Qwen2.5-0.5B, with the token table quantized too
(the GPTQ anchor leaves it in f32, so this comparison is not flattering to us).
`bench/QUALITY.md` has the sweep behind the recipe. The CLI reads the same cached
payload (`WEAVER_DENSE_Q4=1` for `weaver chat`/`serve`, `--dense-payload FILE` for
`weaver generate`), so a served f32 checkpoint is not silently falling back to
round-to-nearest.

For a checkpoint that is *already* GPTQ the question does not arise: the rounding its
author chose is recovered rather than replaced, which took the 30B from 14.4 to
25.8 tok/s and from 93.5% to 98.8% disk-free.

## Context

The KV cache is the only thing that grows with the context, and at 32k on the 30B it
was 6.00 GiB of f32 — enough to get the process OOM-killed mid-prefill. The engine
now sizes the cache against the memory the box actually has and narrows it if it has
to: on the 30B at 32k it picks `f16` by itself, 6.00 → 3.00 GiB.

That costs almost nothing: **-0.02% perplexity at 16384 tokens**, and the
disagreement with the wide cache does not grow with the context (KL slope -1.6e-7
nats/token, r² 0.03). Below ~2k the narrow cache is *slower* — the conversion is not
amortised against a memory stall, because there is none at that length.

The 35B ran **32768 tokens end to end** on this box with no OOM, keeping `f32` — its
whole cache is 1.25 GiB, so nothing was traded. What limits a long context now is
prefill *time*: the 32k prefill took 39 minutes, because the attention scan is
O(context²) on the host. `bench/CONTEXT32K.md` has the whole story.
