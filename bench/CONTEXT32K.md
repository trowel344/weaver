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
| **C1** | `KvWidth` on the cache: `f32` / `f16` / `bf16` | 30B at 32k fits in 5.9 GiB | open |
| **C2** | The scan reads a narrow cache | decode speed within 10% of `f32` | open |
| **C3** | A config-driven budget arbiter | computes `kv_bytes(ctx)` from `ArchConfig` alone | open |
| **C4** | The arbiter refuses what does not fit | no OOM kill; the error names the number | open |
| **C5** | The narrow KV's accuracy | 32k perplexity within 1% of `f32` | open |
| **C6** | A 32k gate | the 30B and the 35B both run 32k on this box | open |
| **C7** | The 16k rebuild ladder, now at 32k | 32k turn under the time budget | open |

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
