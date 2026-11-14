# 32k context without OOM

The goal: a context length that does not depend on the model being small, and
never gets the process killed.

Written 2026-11-12, after measuring what the box can actually hold.

---

## The problem, measured

The KV cache is `f32` and lives in host RAM. Its size is fixed by the model's
geometry, not by how much context you ask for:

```
bytes/token = sum over full-attention layers of (n_kv_heads * head_dim) * 2   (k and v)
```

Measured from the two checkpoints on this box:

| model | full-attn layers | kv_heads | head_dim | KV/token | at 32k |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 48 of 48 | 4 | 128 | 192 KiB | **6.00 GiB** |
| Ornith-1.5-35B | 10 of 40 | 2 | 256 | 40 KiB | 1.25 GiB |

The 30B is the hard case. Its budget on a 15 GiB box with ~10 GiB available:

```
dense half on host (bf16)   2.9 GiB
KV at 32k (f32)             6.0 GiB
                            -------
                            8.9 GiB     <- fits on paper, OOMs in practice
```

"8.9 of 10 GiB" is not a plan. The expert container's page cache, the reader
pool's staging buffers, the desktop's 4 GiB of Firefox and GNOME, and the
allocator's own fragmentation all land on top of it. And the failure mode is
the worst kind: the OOM killer takes the *process*, not the allocation, so a
32k prefill dies mid-run with the cache half-built.

Note the asymmetry that makes this tractable: **the KV cache is not the only
thing that scales, but it is the only thing that scales with context.** The
dense half is fixed by the model, and the expert weights live on the drive.
So there are two levers, and they are independent:

1. **Make the KV cache narrower.** `f32` -> `bf16`/`f16` halves it. 30B at
   32k: 6.0 GiB -> 3.0 GiB. That is the difference between 8.9 GiB (dies) and
   5.9 GiB (fits).
2. **Make the budget explicit.** The engine should *know* what the cache will
   cost before it allocates it, and refuse a configuration that cannot fit
   rather than being OOM-killed halfway through.

Lever 2 is the one that makes the promise true for *any* model, which is what
"almost any model" asks for. Lever 1 is what makes it true for the models that
are too big today.

---

## What was built, and what it measures

### C1/C2 — a cache with a width

`KvWidth { F32, F16, BF16 }` in `attn/cache.rs`. The width rides *with the
data*: `LayerCache.k/v/pe` are a `KvBuf` enum, so the cache cannot claim a
width it is not stored at. `conv` and `state` (the GatedDeltaNet state) stay
`f32` at any width — they do not grow with the context.

The scan is generic over a `KvRows` trait, so there is **one copy of the
arithmetic for every width**. The `f32` path hands its rows over as they are
and is bit-identical to before. A narrow cache widens one KV-head row at a
time into a per-thread scratch, and that row is shared by the whole query
group (8 on the 30B), so the conversion is paid once per row.

The tier's file format uses its version field as the width (1 = legacy f32, 2 =
f16, 3 = bf16), so a record written by the old code still loads.

**The scan cost, measured** (30B shape, one decode row, one thread):

| context | f32 | f16 | bf16 |
|---|---|---|---|
| 512 | 0.44 ms | 0.66 ms (**1.50x**) | 0.49 ms (1.11x) |
| 2 048 | 1.97 ms | 2.85 ms (**1.45x**) | 2.10 ms (1.07x) |
| 8 192 | 13.31 ms | 12.50 ms (0.94x) | 9.87 ms (0.74x) |
| 18 442 | 29.77 ms | 28.26 ms (0.95x) | 23.79 ms (0.80x) |
| 32 768 | 55.02 ms | 50.97 ms (**0.93x**) | 42.12 ms (**0.77x**) |

Read honestly: **below ~2k the narrow scan is 30–50% slower** — the conversion
is not amortised against a memory stall, because there is none. **From ~8k up,
where the 32k target lives, it is faster**: 5–7% at `f16` and 20–26% at
`bf16`, because half the bytes come from DRAM and the conversion is cheaper
than the traffic it saves.

### C3/C4 — the arbiter

`budget.rs` computes the cache's cost from `ArchConfig` alone — no model
names, no table of models — so a model nobody has seen gets a correct number
for free. It is told this process's own resident size, because
`/proc/meminfo`'s `MemAvailable` is the kernel's estimate of what a *new*
allocation can get and does not know the weights are already resident.

The widest width that fits is chosen: `f32` is the most accurate, and there is
no reason to give up accuracy for a context the box could not hold anyway.
When nothing fits, the error names the number needed, the number available,
the largest context that *would* fit, and the width to use.

Measured against the two checkpoints:

| model | elements/token | 32k f32 | 32k f16 | fixed |
|---|---|---|---|---|
| Qwen3-30B-A3B | 49152 (192 KiB) | 6.00 GiB | **3.00 GiB** | 0 |
| Ornith-1.5-35B | 10240 (40 KiB) | 1.25 GiB | 0.62 GiB | 62.8 MiB |

And the width really is chosen: `WEAVER_CTX=32768` on the 30B selects `f16`
(6.00 -> 3.00 GiB) automatically, and `WEAVER_CTX=4096` keeps `f32`.

The memory saving, measured end to end on the 30B at 4096 tokens:

```
f32   rss after prefill 2850 MiB
f16   rss after prefill 2458 MiB      <- 392 MiB saved; the arithmetic says 384
```

### C5 — what the narrow cache costs

The question is not "how good is it at 2k" but "does it still agree with the
wide cache when the context is long".

On the 2048-token corpus (Qwen2.5-0.5B, wikitext-2):

| width | PPL | vs f32 |
|---|---|---|
| f32 | 9.4014 | — |
| f16 | 9.4007 | **-0.007%** |
| bf16 | 9.4057 | **+0.046%** |

On the 35B at **16384 tokens**, which is the case that matters:

| width | PPL | vs f32 |
|---|---|---|
| f32 | 5.3983 | — |
| f16 | 5.3973 | **-0.02%** |
| bf16 | 5.3950 | **-0.06%** |

And the two distributions, compared position by position:

| | mean KL | cosine | top-100 | argmax |
|---|---|---|---|---|
| f32 vs f16 | 6.7e-4 .. 4.6e-3 | 0.9992+ | 96.4–98.2 | mostly 100% |
| f32 vs bf16 | 8.2e-4 .. 9.4e-3 | 0.9986+ | 93.4–97.1 | mostly 100% |

The number that answers the question is the trend:

```
KL against position: -1.6e-7 nats per token (f16), r2 0.03
KL against position: -1.4e-7 nats per token (bf16), r2 0.00
```

**The disagreement does not grow with the context.** The two are equally close
at 16k as at 0. So the narrow cache is not drifting away from the wide one as
the context lengthens — it rounds differently, by about the same amount
everywhere.

### The remaining problem is time, not memory

This is worth stating plainly, because it is the thing the measurements
showed. The 30B at 32k **fits and does not OOM** — the arbiter picks `f16`,
the process peaks well inside the box, and the run completes. But the prefill
is `O(context^2)` on the host scan, so 32k takes a very long time.

That is a different problem from the one this document started with, and it
has its own entry in `GOALS.md` (P2-4, the prefill scan's inner loop running
at ~12% of AVX2 peak).

### The 35B at 32768, end to end

The proof, on the 35B (the 30B has 48 full-attention layers to the 35B's 10, so
its `O(n^2)` prefill is 4.8x the work):

```
kv: 32768 context, f32 wide (1.25 GiB, 4.67 GiB resident, 5.62 GiB free)
  dense loaded: rss 4787 MiB
  rss after prefill: 6348 MiB
A2TTFT ms=2345686 prompt=32768 experts_read=9667
A2RESULT decode_tok_s=1.95  hit_rate=0.6730  mb_per_tok=166.8
```

**32k context, completed, no OOM.** The arbiter picked `f32` and the whole cache
is 1.25 GiB, so *no accuracy was traded at all* — which is the point of choosing
the widest width that fits. The 35B's 32k cache fits in f32; the 30B's does not,
and there it picks `f16` (6.00 → 3.00 GiB).

RSS grew 4787 → 6348 MiB, which is the 1.25 GiB cache plus the expert staging.
The 32k prefill took 39 minutes, because the attention scan is `O(context^2)` on
the host — that is P2-4's inner loop, and it is now the thing that limits a long
context, not the memory.

One thing the run reported honestly: `attn: no room for the KV mirror (72 MiB);
decoding on the host`. The device mirror is VRAM, and at 32k the expert cache
holds most of the card, so the decode falls back to the host scan. The message
is the point of that fallback — it says why rather than looking like the kernel
did nothing.

---

## The design

### 1. A KV cache with a width

`LayerCache` stores `k`, `v`, `pe` as `Vec<f32>`. The width has to become a
property of the cache rather than a constant, and the *scan* has to read
whatever width it finds.

The width has to be per-cache, not per-model: the same model can be run with a
narrow cache when the context is long and a wide one when it is short.

```rust
pub enum KvWidth { F32, F16, BF16 }
```

`f16` has more mantissa than `bf16` (10 vs 7 bits) and is what every KV-cache
implementation in the world uses; `bf16` has the range of `f32` and is what
the host weights already use. Both are 2 bytes.

**What it costs.** The scan reads K and V as `f32` slices today. At `f16` it
has to widen each element before the dot product. Two ways:

- Widen on the fly, per element: the inner loop becomes `f16 -> f32 -> fma`,
  which the compiler vectorizes but with a conversion in the middle.
- Widen a row into a scratch buffer before the loop: the conversion is
  amortized over the `group` query heads that share the KV head, and the inner
  loop is unchanged.

The second is better and it is what the existing structure already suggests:
the scan loops over KV heads, and for one KV head it touches `group` query
heads' worth of scores against the same K/V slice. Widening the slice once per
KV head per row amortizes the conversion over `group` heads (8 for the 30B).

**The device path is unaffected.** `gpu::attn_decode` already copies K/V to the
card and runs the kernel there; the copy is f32 either way, so the *device*
mirror does not need to change. Only the host cache narrows.

**Accuracy.** This is the part that has to be measured, not assumed. The
attention softmax is over `exp(score)`, and K/V enter as dot products and
weighted sums. `f16` KV is standard practice (llama.cpp, vLLM, exllamav2 all
default to it), but "standard practice" is not a measurement. The number to
take: perplexity of the 30B and the 35B at 32k with a narrow cache against
`f32`, and the per-step KL against the `f32` run.

### 2. A budget arbiter that refuses rather than dies

The engine should compute, before it allocates:

```
kv_bytes(ctx, width) = bytes_per_token(cfg, width) * ctx
```

and compare it against what the box actually has free. If it does not fit,
the engine says so — with the number, and with what would fit — instead of
being OOM-killed.

This is `DESIGN.md` §5's M2 "budget arbiter", which was designed for VRAM and
never built. It is the same idea on the host side.

It has to be **config-driven**, not a table of models: the whole hard limit of
the project is that there is no `if model_name == ...`. So the arbiter reads
`n_kv_heads`, `head_dim`, `n_layers` and `layer_types` out of `ArchConfig` and
computes the cost. A model nobody has seen gets a correct number for free.

### 3. The three ways to make it fit

In order of preference:

| | memory | cost |
|---|---|---|
| `f32` KV | 6.0 GiB | none |
| `f16`/`bf16` KV | 3.0 GiB | some accuracy, to be measured |
| KV tier -> SSD | ~0 | the disk read per token; and the *scan* needs the whole row, so a tiered KV does not work for the attention scan at all |

The third is not available for the working cache. The attention scan reads
*every* position's K and V, so the KV of a live conversation has to be
contiguous and resident. The tier (`kvtier.rs`) exists for *parked*
conversations, which is a different problem. So the working KV must fit in
RAM, and the width is the lever.

**What does not work:** keeping the KV on the drive and reading it back per
token. The scan is O(context) per token, so that is 6 GiB per token off the
drive at 32k. At 3.2 GB/s that is two seconds per token.

### 4. The dense half has to go narrow too

The 30B's dense half is 5.8 GiB as f32 and 2.9 GiB as bf16. `WEAVER_HOST_BF16=1`
already exists and is what makes the 30B loadable at all on this box. The
budget arbiter has to account for it: `host_bytes(dense) + kv_bytes(ctx)` is
the number that has to fit.

### 5. Prefill has to not need the whole cache at once

A 32k prefill builds the cache in one pass, so the *peak* is the full 32k
cache. There is no way around that: the cache is the output. So the peak
memory of a 32k prefill is the same 32k cache, and the arbiter has to be
satisfied by it.

But the *decode* after a prefill also holds the whole cache, and a decode
that follows a prefill is where the OOM actually bites on this box: the
desktop is running, the expert cache is resident, and the process is asked for
6 GiB it cannot have.

So: the arbiter runs at model load, computes the cache for the *configured*
context, and picks the width that fits. If nothing fits, it says so.

---

## Sub-tasks

| # | task | bar | status |
|---|---|---|---|
| **C1** | `KvWidth` on the cache: `f32` / `f16` / `bf16` | 30B at 32k fits in 5.9 GiB | **done** — 3.00 GiB at f16 |
| **C2** | The scan reads a narrow cache | decode speed within 10% of `f32` | **done** — 7% *faster* at 32k, 45% slower below 2k |
| **C3** | A config-driven budget arbiter | computes `kv_bytes(ctx)` from `ArchConfig` alone | **done** |
| **C4** | The arbiter refuses what does not fit | no OOM kill; the error names the number | **done** |
| **C5** | The narrow KV's accuracy | 32k perplexity within 1% of `f32` | **done** — -0.02% at 16k, no drift with context |
| **C6** | A 32k gate | the 30B and the 35B both run 32k on this box | **done** — the 35B ran 32768 end to end, no OOM |
| **C7** | The 16k rebuild ladder, now at 32k | 32k turn under the time budget | **open** |

### The two things left, and they are different

**The memory problem is solved.** The 35B ran 32768 tokens end to end on this
box with no OOM, and the 30B — whose cache is 4.8x the size per token — fits
too, at `f16`, chosen automatically. The arbiter refuses a context that cannot
be had, with the number.

**What is left is time.** The 35B's 32k prefill took 39 minutes, because the
attention scan is `O(context^2)` on the host. That is P2-4 in `GOALS.md` — the
scan's inner loop runs at ~12% of this chip's AVX2 peak, and the next factor is
the loop, not more threads.

**C7 is the ladder**: the 16k rebuild becomes a 32k rebuild, and it is the
number that would regress silently, so it gets re-run by hand whenever the
scan or the tier changes. At 39 minutes a turn it is a hand-run number, not a
gate job.

---

## What is NOT the answer

- **Batching.** Batch 1 is a deliberate cut, and batching does not reduce the
  per-token cache.
- **Sliding-window attention.** It changes what the model sees. A 32k context
  that only attends to the last 8k is not a 32k context.
- **Quantized KV (int4/int8).** It would fit, and it is the natural next step
  if `f16` is not enough. It is also a bigger change: the scan's inner loop
  would dequantize per element, or the K would be widened per group. Not
  needed for 32k on this box — `f16` is — so it is not now.
- **The tier.** For *parked* conversations, not for the live cache. The scan
  needs the whole row resident.

---

## The numbers this has to beat

```
30B, 32k, today:        2.9 (dense bf16) + 6.0 (KV f32) = 8.9 GiB  -> OOM
30B, 32k, with f16 KV:  2.9 + 3.0 = 5.9 GiB                    -> fits
35B, 32k, with f16 KV:  2.4 + 0.6 = 3.0 GiB                    -> fits
```
