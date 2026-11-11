# Weaver — architecture

How the engine is put together, and why each piece is shaped the way it is. This is
the map; `DESIGN.md` is the measurements behind it and `GOALS.md` is the arbiter of
what counts as done.

---

## 1. The crate layout

Three crates, strictly layered, no cycles:

```
weaver-pager    storage only: align, store, sink, ring, q4      [zero deps]
     |
weaver-model    json, safetensors, config, router, dispatch      [zero deps]
     |
weaver-engine   the engine: attn, cfg, expert, gen, gpu, kvtier  [depends on both]
```

`weaver-model` does *not* depend on `weaver-pager`. The engine is the only place the
two meet — the model core knows nothing about storage, and the storage tier knows
nothing about models.

**The workspace has zero external crates.** No serde, no `half`, no `libc`, no
`cudarc`. A minimal JSON parser, a safetensors reader, byte-level BPE, f16/bf16
conversion, and a hand-written `extern "C"` CUDA FFI are all in-repo. This is a
deliberate constraint from `GOALS.md` ("external crates are allowed but not currently
used"): it keeps `cargo build --offline` working with no network and no vendoring, and
the parts that would be pulled in are small enough to own.

### Module map

The engine's three biggest modules are directories now. The rule was *group by
concern*, and the split is deliberately uneven: a file that is one concept stays one
file.

| Module | Responsibility |
|---|---|
| `pager/align` | 4096-byte-aligned heap buffers, for `O_DIRECT` and future pinned slots. |
| `pager/store` | The container: one preallocated file, one blob per (layer, expert), `O_DIRECT` reads. |
| `pager/ring` | Reader/consumer pipeline with an explicit access order, plus a serial baseline to compare against. |
| `pager/q4` | The int4 blob format: layout, quantization, and the fused-dequant GEMV. |
| `model/json` | Recursive-descent JSON, for `config.json` and safetensors headers. |
| `model/safetensors` | Header parsing and typed reads. Uses `pread`, never mmaps — a 17 GB file must not become a 17 GB mapping. |
| `model/config` | Normalizes family-specific key spellings into one `MoeConfig`. |
| `model/router` | Gate logits -> stable top-k -> softmax over the selected logits. |
| `model/dispatch` | The **correctness oracle**: naive per-token expert MLP vs grouped-by-expert, proven equal. |
| `model/trace` | Replays a routing trace against an LRU/LFU cache to produce a hit-rate curve. |
| `engine/cfg` | `ArchConfig`: the single config shape every family is described by. |
| `engine/weights` | Tensor-name resolution: every lookup is a list of accepted spellings. |
| `engine/math` | The f32 reference kernels (matvec, RMSNorm, RoPE/YaRN, softmax) the CUDA path must match. |
| `engine/attn/` | `gqa` (the host scan), `mla`, `gdn`, `cache` (LayerCache/KvCache). The `Attn` façade dispatches. |
| `engine/expert/` | `source` (the trait and the resident/paged sources), `q4` (the 4-bit types), `paged` (Q4Paged, Pool, RamTier), `container` (the writers), `stats`. |
| `engine/gpu/` | `cuda/` (ffi, mirror, kernels, kv, prof) and `stub` (the CPU-only backend). Same surface, both sides. |
| `engine/moe` | The MoE block: route, group, announce, compute in arrival order. |
| `engine/kvtier` | The tiered conversation KV: RAM -> VRAM -> SSD. |
| `engine/gen` | Sampling, the decode loop, and the prefix-checked KV resume. |
| `engine/predict` | The cross-layer transition oracle (a first-order Markov model over routing). |

**`gpu` is two backends, not one file with two halves.** `cuda/` and `stub.rs` expose
the same names with the same signatures and the same failure modes — a call that cannot
be served returns `false`/`None`/`0` on both sides. That is what lets the CPU build be
byte-identical in behaviour, and it is checked by the same code path on both.

**`expert/paged.rs` is still the largest file** (1379 lines), deliberately. An inherent
`impl` block in a sibling module cannot reach the type's private fields, so splitting
`Q4Paged` further would mean making its fields `pub(super)` — an encapsulation loss
bought for line count. The one thing that *was* fixed: `Q4Paged` had four separate
`impl` blocks scattered across the file, and it now has one per concern.

---

## 2. Configuration-driven dispatch

This is the constraint `GOALS.md` calls non-negotiable: **architecture-agnostic means
config-driven only. No `if model_name == ...`, ever.**

The mechanism has three parts.

**A flat flag struct, not a family enum.** `ArchConfig` has ~40 boolean and numeric
fields. There is no `ModelFamily` type. A family *is* a set of flags.

```
Scoring::{Softmax, Sigmoid}     x norm_topk_prob x routed_scaling_factor
AttnKind::{Gqa, Mla}             LayerKind::{Full, Linear}   (per layer)
n_group / topk_group             attn_output_gate            zero_centered_norm
```

**Detection by property.** MLA is detected by the *presence* of `kv_lora_rank`, not by
a list of model names. A linear-attention layer is detected by `layer_types` and the
`linear_*` block of the config. A dense-vs-MoE layer schedule is computed from
`first_k_dense_replace` and `moe_layer_freq`, so it is a *schedule*, not a boolean.

The only two `model_type` reads are behavioural defaults, each with a measurement
behind it:

- `renormalizes_by_default` — Mixtral renormalizes its top-k weights and ships
  *without* `norm_topk_prob`. Defaulting to false made the output 49% off, and
  invisible to every self-consistency test. It matches `transformers` to 2.3e-9.
- `zero_centered_norm` — keyed off `qwen3_5*`.

**Alias-list name resolution.** `weights.rs` never asks "what is this model's name";
it asks "what are all the spellings this tensor might have":

```
router      : mlp.gate.weight | mlp.router.weight
experts     : mlp.experts.gate_up_proj  |  mlp.experts.{e}.gate_proj.weight
shared      : mlp.shared_expert.*  |  mlp.shared_experts.*
MLA         : q_a_proj | kv_a_proj_with_mqa | kv_b_proj | ...
```

**The loud failure mode.** `Shards::unused()` returns every tensor the engine did not
consume. An unconsumed tensor usually means a mis-detected architecture, so it is
surfaced rather than ignored. `tests/families.rs` asserts zero unconsumed tensors for
every family.

---

## 3. The compute path

```
tokens -> embed lookup
  for each layer:
      RMSNorm
      attention (GQA | MLA | GDN)  -> update KV cache
      residual
      RMSNorm
      MLP (dense | MoE)
      residual
  final norm -> lm_head GEMV -> logits
```

`Model::forward` is the *same* code path for decode (one token) and prefill (N tokens).
That is deliberate: "incremental decode equals batched prefill" becomes a real
assertion rather than a claim, and it is tested per family.

### The three attention mixers

| Mixer | Used by | KV | Notes |
|---|---|---|---|
| GQA | most families | yes | The scan loops over **KV heads**, not query heads. 16 query heads over 2 KV heads re-read every key 8 times otherwise — 640 MiB of redundant traffic per token at 2048 context. Reordering touches no arithmetic, so results stay bit-identical. |
| MLA | DeepSeek | yes | Expands the compressed latent to `[pos][head][qk_nope]` plus a shared `[pos][qk_rope]`. Equivalent math, more cache bytes than absorption would need. |
| GDN | Qwen3.5 hybrid | **no** | A recurrent delta rule with a fixed `[32][128][128]` f32 state. Context length stops costing memory on these layers — which is why a 35B hybrid can hold a long conversation. |

Rows in the GQA scan are independent (a row reads only keys at or before its own
position and writes only its own slice), so the scan splits across threads by row.
Ranges are balanced on **total positions**, not row count — equal counts leave the
first thread idle and the last with twice the work. `scan_row` is the only copy of the
arithmetic, so a threaded run is bit-identical to a sequential one.

### Long context

Past `ATTN_GPU_MIN = 512` tokens a decode row goes to the GPU, where the KV already
lives. The kernel splits positions into chunks, one block per (KV head, chunk), each
running its own online softmax; a second kernel merges the partials. This is what
turned ~280 ms/token at 18k into ~53 ms.

The device path keeps a **VRAM mirror** of the KV, keyed by the address of the layer's
query weight and by a per-layer epoch. The epoch matters: a promoted record can be a
different conversation of exactly the same length, so length cannot invalidate the
mirror — but the epoch can.

---

## 4. The MoE path

At batch 1 the expert GEMV dominates, so the path is built around bytes.

**Route.** Gate logits -> stable top-k (ties by ascending expert index) -> softmax over
the *selected* logits. Stability matters twice over: the same prompt routes identically
between runs, and the cache statistics stay comparable.

Conventions are four flags, not four code paths: `Scoring::{Softmax,Sigmoid}` x
`norm_topk_prob` x `routed_scaling_factor`, plus DeepSeek's group masking
(`n_group`/`topk_group`, where a group's score is the sum of its two best experts).

**Group, announce, compute in arrival order.** The block routes all rows, buckets the
(token, expert) pairs by expert, publishes the layer's whole expert set to the pager at
once, then consumes experts **as they land**. Grouping is what makes "blobs per token
= distinct experts requested" true. Arrival order is what overlaps compute with the
reads still in flight.

`model/dispatch.rs` exists to prove this arrangement is right: it runs the naive
per-(token, expert) MLP and the grouped-by-expert version and asserts they agree.
`grouped_equals_naive` is the test that protects the whole engine from a subtly wrong
permutation.

**Shared experts** are always resident and never routed. Qwen2's
`shared_expert_gate` is a sigmoid coefficient, applied as such.

---

## 5. The storage path

### The container

One preallocated file. One blob per (layer, expert), indexed
`layer * n_experts + expert`. Reads are `O_DIRECT`, so the page cache is bypassed
entirely.

The rule the format is built around: **if a miss requires any compute, the format is
wrong.** A miss is a pure memcpy — one `pread` for a whole blob, one DMA into a
preallocated VRAM slot.

`O_DIRECT` is not a micro-optimization here. Measured on this drive: a cold 4 KiB
mmap fault runs at 63 MB/s, and eight faulting threads reach 0.40 GB/s. Against the
drive's sustained 3.2 GB/s that is a 50x gap, and it is the single biggest reason
llama.cpp-style engines collapse on memory-starved boxes.

### The int4 blob

```
0            header (512 B): magic "WVQ4", version, group, hidden, inter
HEADER       gate_proj  int4 nibbles, [inter x hidden]
...          up_proj    int4 nibbles, [inter x hidden]
...          down_proj  int4 nibbles, [hidden x inter]
...          gate/up/down scales, f32, one per 128 weights
```

Nibbles are biased by 8 (`value = (nibble - 8) * scale`, range `[-8, 7]`, zero = nibble
8). That is *exactly* GPTQ's encoding for symmetric checkpoints, which is why
`pack-q4` copies a GPTQ payload bit for bit rather than re-quantizing — re-quantizing
would add a second rounding on top of the one the checkpoint's author already paid.

Group size 128 along the input dimension is also the GPTQ convention, so the scales
are already in the shape this format wants; only the order changes.

Dequantization is fused into the dot product, on the CPU and in the CUDA kernel alike.
Materializing f32 weights would double the traffic and throw away the point.

### The hot-set cache

`Q4Paged` holds `cap` slots in one contiguous VRAM allocation (or in host RAM when
there is no GPU — the GPU is a request, not a requirement).

- **Announce** — `begin_layer(layer, &wanted)` publishes the whole layer's expert set,
  so every miss is issued together rather than one at a time.
- **Read** — reader threads `pread` and DMA into slots.
- **Consume in arrival order** — `next_ready` returns whatever has landed.
- **Evict** — LRU by default. Aging-LFU was measured and rejected: at 1,280 slots the
  same decode hit 68.9% with LRU against 36.9% with aging-LFU, because aging halves
  hit counts every 8,192 accesses.

Hit rate is the whole game, and it is *saturated* on this box — the misses are
long-tail routing, not a capacity shortfall. Going from 5 GiB to 6 GiB of cache moved
the hit rate 89.7% -> 89.6%. The lever that actually worked was **fewer resident bytes
for the dense half**, which bought slots rather than trying to out-cache the tail.

---

## 6. The KV path

Two separate problems share the name "KV cache".

### Per-conversation cache

RAM (hot, zero-copy) -> VRAM (warm, promoted over PCIe) -> SSD (cold, survives a
restart). LRU with byte budgets, a config shape hash, and a strict-prefix rule.

Tiering is by *conversation*, not by window: attention reads every position on the
host every token, so a live conversation's cache cannot be split.

The file format is `WKVT0001`: magic, version, shape hash, layer count, token count,
payload size, per-layer element counts, token ids, then raw f32 buffers. The shape
hash covers every config field that decides the layout, and per-layer counts are
compared exactly — a record from a different model shape is **refused, not deleted**.

### Resume safety

A stored record must be a **strict prefix** of the new prompt. This is a correctness
rule, not a preference: the GatedDeltaNet layers carry a rolling recurrent state with
no history, so the only position a stored KV can be resumed from is exactly the one it
was written at. Anything that does not match resets the cache — a stale record must
never be spliced under a different prompt, because that would not error, it would just
answer confidently from the wrong context.

---

## 7. The GPU boundary

`gpu.rs` carries the same API twice: a real `#[cfg(cuda)]` implementation and a
complete `#[cfg(not(cuda))]` stub that returns `false`/`None`/`0`. The CPU build is
therefore byte-identical in behaviour, just slower — and every weight that was never
uploaded simply runs on the CPU, which keeps the two paths directly comparable.

`build.rs` compiles `bench/weaver_gpu.cu` with `nvcc -O3 -arch=sm_89`, archives it,
and only then emits `cargo:rustc-cfg=cuda`. A missing nvcc is a **warning, not an
error** — the build succeeds CPU-only. No `cudarc`, no bindgen, no clang.

**Host-address-keyed dispatch.** The device mirror is keyed by the *(host address,
length)* of a weight slice, so `math::matvec` dispatches to VRAM with no handle
plumbing to thread through the model code.

**Two streams.** `g_stream` carries activations -> GEMV -> result; `g_copy` carries
expert blobs -> VRAM slots. The reader thread's `cudaMemcpyAsync` must not serialize
behind the GEMV's syncs — getting this wrong cost ~120 us against ~40 us of real
compute per expert.

**Tied checkpoints.** `Model::load` clones the embedding into `lm_head`, a *different
host address*, so the largest GEMV in the model (544 MiB, 27% of Qwen's bytes per
token) missed the mirror and silently ran on the CPU. The device pointer is now
aliased, which costs no extra VRAM.

**Storage precision.** bf16 by default in VRAM (`WEAVER_GPU_F32=1` for exact-f32
parity checks). At batch 1 the bytes streamed *are* the cost, so bf16 halves it:
83.5 -> 138.7 tok/s on Qwen2.5-0.5B.

---

## 8. Measurement as a discipline

The engineering here is inseparable from how it is measured, and the rules are worth
stating because they shape what a change is allowed to claim.

- **A gate is a measured number.** Not "it runs".
- **Speed changes are A/B'd back-to-back in one session.** Run-to-run spread on this
  box is wide — the same binary at the same slot count measured 9.2 to 11.4 tok/s —
  and it is clock, page-cache and thermal state, not code. No speed claim rests on two
  separate runs agreeing.
- **Gate B is a floor.** It may never be relaxed to let a speed change land.
- **Gate C is a floor too, and it currently fails.** The 4-bit dense path costs +33%
  perplexity against a +8% bar. A failure here is loud rather than quiet, because the
  alternative — shipping a 4-bit path whose quality nobody measured — is worse.
- **A missing reference dump is a failure, not a skip.** A green suite must never
  mean "nothing was tested".
- **A negative result with a number attached is kept, not deleted.** The prefetch
  predictor that ran at 2% precision and made decode 2.4x slower is still in the tree,
  behind an off-by-default flag, because its staging window, eviction guardrail and
  mispredict accounting are what any better predictor would plug into.

The last rule is the one that makes the rest honest: a project that only records its
successes cannot be trusted about its failures.

### The quality harness

`bench/ref_ppl.py` (the HuggingFace side) and `crates/weaver-engine/src/bin/bench_ppl.rs`
(the engine's side) score the *same* corpus: wikitext-2-raw-v1's test split, first 2048
tokens, written next to the model so the token ids are shared rather than "similar".

`bench_ppl.rs` checks the engine's own tokenizer against the reference ids and reports
the match count, so a vocabulary difference shows up as a number instead of a silently
wrong PPL. It scores the corpus two ways — one token at a time through `forward(&[t])`,
and the whole slice through `forward_trace` — because the two take different paths
through the KV cache's position bookkeeping, and they must agree.

They do: **9.4014 for the engine and 9.4014 for HuggingFace**, to four decimals. That
is the number that says the speed gates are measuring the right thing.

The one measurement that changed the plan was the 4-bit one. See `bench/QUALITY.md`.

---

## 9. Known boundaries

These are real and are not hidden:

- **The 4-bit dense path fails the quality bar.** It costs +33% perplexity against a
  +8% bar, because the dense quantizer is plain round-to-nearest while the bar is set
  by GPTQ-class 4-bit at +5.3%. The fix is known — error compensation in the packer,
  the same discipline the expert container already gets — and it is P2-1 in
  `GOALS.md`. Until then the dense half at 4 bits is a speed experiment, not a
  shippable configuration.
- **Quality is measured on one model and one corpus.** The int4 *expert* path is not
  scored at all (no MoE fixture was measured), and neither is generation quality —
  perplexity is a likelihood, not coherence. `bench/QUALITY.md` lists the gaps.
- **Prefill's scan is the remaining O(context) cost** — 63 s of a 16k turn, running at
  ~12% of this chip's AVX2 peak. The next factor is the inner loop, not more threads.
- **`rope_scaling` covers YaRN only.** `linear`, `dynamic` and `longrope` fall back to
  plain rope and report `None` rather than being guessed at.
- **MLA caches the expanded latent**, not the compressed form with absorption at
  attention time. Equivalent math, more cache bytes.
- **Not portable, not batched, not a server.** Linux, this toolchain, Ada. Batch is 1.
