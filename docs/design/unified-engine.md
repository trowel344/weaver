# One engine for every model: blocks, not models

Status: steps 1, 2 and 4 done (released in 0.4.0, 2026-12-07); step 3 done (Inkling on the shared executor, the looped engine deleted, 2026-12-07); step 5 done for the looped engine, the general engine's own host-first paths remain.

## The goal

A new model release should run on Weaver without anyone touching the engine, and at
the speed its building blocks already run at. If Qwen4 is built from blocks Weaver
knows, it runs on day one; if it introduces a block Weaver does not know, that block is
written once, and every later model that uses it gets it for free.

Today that is not true. Weaver has two engines:

| | general engine (`model.rs`, `expert/paged.rs`, `devdec.rs`) | looped engine (`loopedtrans/`) |
|---|---|---|
| models | Ornith, Qwen3.5, Qwen3/2-MoE, Llama, DeepSeek-style | Inkling (`inkling2_loop`, `inkling2`) |
| GGUF experts on the card | repacked to Weaver's int4 | the GGUF's own blocks (native) |
| decode step | mixed host/device | fully on the card |
| KV | i8 / f16 | f16 / q8 / q4 rings, streaming dp4a attention |
| RAM tier | fills by eviction | per-blob-size, background fill, copy-ahead |

Every speedup of the last week landed in one engine only. Inkling went from 4.9 to 38
tok/s at long context; Ornith did not move. That is the cost of model-shaped code, and
it is what this design removes.

## The idea in one paragraph

A model is a **description**: an ordered list of **blocks** with their sizes, how
layers repeat, and how the residual stream is carried between them. The description
is built from the checkpoint's own metadata (`config.json` or GGUF keys) by matching
*properties*, never model names (the existing rule, taken all the way). One
**executor** runs any description with one device-resident decode step, one prefill
path, one expert pager and one KV manager. Every optimization is a property of a
block (its kernel) or of the executor (scheduling, memory), so it applies to every
model that uses that block.

## The block library

Every model Weaver runs today, plus Qwen4, decomposes into these. "Kernel" is the
fastest implementation Weaver already has; **new** marks what Qwen4 adds.

| block | variants (parameters, not new blocks) | used by | kernel today |
|---|---|---|---|
| **Embedding** | token table; scale; tied unembedding | all | host / device gather |
| **Hashed n-gram embedding** (new) | n-gram order, heads, per-head prime vocab, hash multipliers; table on SSD | Qwen4 (layer 2) | none: 16 lookups x 128 values per token, ~4 KB, streamed like experts |
| **Norm** | RMS / Layer; per-group (`group_size`); +1 offset; gated (RMSNormGated) | all | device |
| **Linear** | bf16 / Weaver q4 / native GGUF blocks; fused (qkv, gate_up) | all | GEMV + tensor-core GEMM |
| **Attention** | GQA/MQA/MHA; MLA; q/k norm; partial / multimodal RoPE; relative-position bias; sinks; log-length scale; L2 clips; sliding window; output gate (sigmoid) | all | `loop_attn_dec_kernel` (Inkling), `attn/` (general) |
| **Sparse attention selector** (new) | indexer heads/dim, compress ratio, token budget | Qwen4 full-attention layers | none: top-k over 4x-compressed keys, then attention over <=2048 selected tokens |
| **Linear attention (GatedDeltaNet)** | heads, key/value dims, conv kernel | Qwen3.5, Ornith, Qwen4 | device, chunked prefill |
| **Short convolution** | kernel size, dilation, depthwise, activation | Inkling, GDN, Qwen4 PLE | device |
| **MoE** | experts, top-k, router bias / scale, shared expert + gate, fused gate_up, per-expert scales | most | native GGUF GEMV (`nat2`), int4, grouped prefill |
| **Dense MLP** | SwiGLU / GELU | dense models, shared experts | device |
| **Residual topology** | plain add; depth mixture (Inkling attn_res); **hyper-connections** (new: k parallel streams, low-rank mix in, gated inject out) | all | plain: device; depth mix: device (Inkling); hyper: none |
| **Loop** | layer range repeated N times; per-pass controllers / message queries | Inkling | device (Inkling) |
| **Head** | final norm, unembedding, softcap | all | device |
| **MTP head** | depth, which layer it reads | Ornith 9B, Qwen4 | device |

Note what is *not* a block: "Inkling layer", "Qwen4 layer". Those are descriptions.

## Qwen4-35B-A3B against the library

Read from its `config.json`, `model.safetensors.index.json` and the reference
`transformers` implementation (`models/qwen4_moe/modeling_qwen4_moe.py`, 2026-12):

- 40 layers, `layer_types` = 3 x linear_attention + 1 x full_attention, repeated 10x.
- hidden 2048; attention 16 heads / 2 KV heads, head_dim 256, q/k norm, sigmoid output
  gate, partial RoPE 0.25 (multimodal sections 11/11/10). **Known.**
- GatedDeltaNet: 16 key / 32 value heads, dims 128, conv 4. **Known** (same as Qwen3.5).
- MoE: 256 experts, top-8 + 1 shared expert with gate, `moe_intermediate_size` 512,
  fused `gate_up_proj`. **Known** (Ornith's shape; fused gate_up like Inkling).
- MTP: 1 hybrid full-attention layer. **Known** (Ornith 9B's).
- **Sparse attention (QSA indexer)** on the 10 full-attention layers: `index_qk_proj`
  -> 4 query heads + 1 key head of 128; keys mean-pooled over groups of 4 tokens, RMS
  normed, RoPE'd; score = sum over heads of relu(q.k) / sqrt(128); attend only to the
  top tokens within a budget of 2048. **New.** Attention cost stops growing with context.
- **Hashed n-gram embedding + PLE** at layer 2: 2-gram and 3-gram hashes (XOR of
  token x per-position multipliers, mod a prime per head), 16 heads x 128 = 2048 values
  per token from a ~20.5B-entry table (41 GB bf16), projected to one value and one key
  per residual stream, gated against the normed streams, dilated depthwise conv (k=4,
  dilation 3). **New.**
- **Hyper-connections**, `hc_count` 4: the residual is 4 x 2048 wide. Before each
  attention and each MLP: group-RMS norm, mix-in weights = sigmoid(up(silu(down(x)/4)))
  with a 256 low-rank, input = mean over streams of weight x stream; after: inject the
  output into each stream with weight 2 x sigmoid(inject(x)/4). **New**, but the same
  family as Inkling's depth mixture.
- Vision tower (27 layers): **out of scope** for this design; text first.

So Qwen4 = 9 known blocks + 3 new ones. Under this design, supporting it is: write the
three blocks, and the description falls out of the config. Under the current design it
would be a third engine.

### Will it run well on 8 GB?

- Experts: 40 layers x 256 experts x (3 x 512 x 2048) = 32B parameters, the same
  expert geometry as Ornith (which runs ~20 tok/s at 32k today on the general engine).
  At ~4.25 bits: ~17 GB on SSD, the pager's normal regime.
- n-gram table: 41 GB bf16 on SSD (or ~11 GB at 4 bits), 4 KB per token read:
  negligible bandwidth; 16 small random reads per token, batched in prefill.
- Attention: sparse, so 1M context costs the indexer pass over compressed keys (cheap)
  plus attention over 2048 tokens, not 1M. KV: 10 full-attention layers x 2 KV heads x
  256 x 2 (K,V) = 20 KB a token at f16 (10 KB at 8-bit) plus the indexer's compressed
  keys (128 values per 4 tokens per layer). 100k context = ~1 GB at 8-bit.
- Hyper-connections: the residual is 4x wider (8192 floats a token), a small cost in
  device memory and a few low-rank GEMVs per layer.

Expectation, to be measured: Ornith-class decode speed at short context, and much
flatter long-context speed than Ornith because attention is sparse.

## The executor

One device-resident step (the looped engine's `devstep`, generalized): residual
streams, norms, routing and block states stay on the card; one small readback per
layer (router picks for the pager). It walks the description; a loop is just a range
walked N times. Prefill is the same walk over row-chunks, layer-major when the prompt
is longer than a chunk (as Inkling's is today).

Shared services, one implementation each:

- **Expert pager**: native GGUF blobs (any ggml type with a kernel), slot pools per
  blob size, pinned RAM tier with background fill and copy-ahead, LRU (measured
  near-optimal on Inkling).
- **KV manager**: per-layer state kinds: full KV ring (f16/q8/q4, chosen by the same
  context-length policy), sliding-window ring, sparse-attention KV + compressed index
  keys, recurrent state (GDN), conv histories, n-gram token history.
- **Table streamer**: large lookup tables (n-gram embeddings; token embeddings for
  huge vocabularies) read by row from SSD with O_DIRECT, cached in RAM.

## The description format

Built in code from metadata, printed by `weaver inspect` so a user can see exactly how
a model was understood. Sketch:

```
residual: hyper(streams=4, lowrank=256)
embed: tokens(248320, 2048)
for i in 0..40:
  if i == 2: ngram_ple(order=3, heads=8, dim=128, conv=4, dilation=3)
  mix_in
  if layer_types[i] == linear: gdn(k_heads=16, v_heads=32, dk=128, dv=128, conv=4)
  else: attention(q=16, kv=2, d=256, qk_norm, rope=partial(0.25, mrope), gate=sigmoid,
                  select=indexer(heads=4, d=128, compress=4, budget=2048))
  inject
  mix_in
  moe(experts=256, k=8, inter=512, shared(inter=512, gate), fused_gate_up)
  inject
head: norm, unembed(248320)
mtp: 1 x (attention + moe), hybrid
```

Inkling's description is the same language with `residual: depth_mix(...)`,
`loop(6..18, x3, controllers)`, and attention options `rel_bias, sinks, log_scale,
clip, window(1024)` on 20 of 24 layers.

## Correctness and the performance contract

- **Per block:** each kernel is checked against a host reference to <=1e-4 relative
  (as the native expert kernels and attention kernels are today), and has a
  microbenchmark with a recorded GB/s or ms figure. A regression in a block's number is
  a failed gate, whichever model noticed it.
- **Per model:** logits against the Hugging Face reference on tiny fixtures (Gate B),
  greedy text and NLL against the current engines on the real checkpoints.
- **The migration is only done when the unified engine matches today's numbers**:
  same text (or NLL within 0.05% where summation order changes) and the same tok/s
  within noise, interleaved, for Ornith-35B, Qwen3.5-4B, Qwen3-30B, Inkling IQ2_XXS and
  the dense fixtures. No model gets slower to make the code shorter.

## Plan

1. **Description + loader** (no execution change): build descriptions for every
   supported family from metadata; `weaver inspect` prints them; tests assert the
   description of each fixture. Cheap, and it exposes every hidden model-specific
   branch.
2. **Executor over the general engine's models**: generalize `devstep` and the pager
   to run descriptions; move Ornith/Qwen3.5/Qwen3/dense onto it, gated on matching
   today's speed and text. This is also where Ornith picks up native experts, the RAM
   tier fill, the streaming attention kernel and the 8-bit KV it never got.
3. **Inkling onto the executor**: loop, depth mixture, its attention options as block
   parameters. Gate: 38 tok/s at 98k and identical text.
4. **Qwen4**: three new blocks (hyper-connections, n-gram PLE + table streamer, sparse
   attention selector), each with its host reference and kernel. Acceptance: Qwen4 runs
   from its own `config.json` / GGUF with no Qwen4 code outside those blocks, matches
   the `transformers` reference on a tiny fixture, and is measured at 4k / 32k / 100k.
5. Delete the two old engines.

Order matters: step 1 is what keeps the rest honest, and steps 2-3 prove the
abstraction costs nothing before anything new is built on it.

## Where it stands (2026-12-07)

- **Step 1 done.** `describe.rs`; `weaver inspect` prints the blocks and lists every
  decision still taken from a model's name.
- **Step 2 done in part.** The general engine's device step (`devdec`) is the shared
  executor; the expert pager is shared (`expert::native` over Inkling's `GpuExperts`, by
  `ExpertGeom`), and import pages whichever expert form is smaller.
- **Step 4 done.** Qwen4 runs on the shared executor from three blocks in
  `crate::blocks` (hyper-connections, hashed n-gram embeddings, the QSA selector) and one
  config property (`output_gate_type`): 28-30 tok/s, against 10.6 for the retired
  host-first decoder, NLL 1.608 against its 1.629.
- **Step 3 (Inkling) is next.** Its layer carries about twenty parts the executor has no
  block for yet (relative-position projection, sinks, per-head query and relative scales,
  K/V convolutions with dynamic taps, attention and MLP convolutions, controllers, the
  depth mixture's queries). Order, each stage gated on identical greedy text and
  decode speed within noise at 4k and 98k (38 tok/s with the 4-bit ring):
  1. KV: the segmented quantized ring and its streaming attention kernel become the
     executor's KV manager option, used by Inkling first, then offered to Ornith/Qwen4.
  2. Residual topology: the depth mixture as a third topology beside plain and hyper.
  3. Inkling's attention options as `Attention` block parameters; its convolutions as a
     short-conv block.
  4. The loop as a range walked N times; controllers as per-pass block inputs.
  5. Inkling's prefill (layer-major over row groups) as the executor's prefill schedule.
  6. Delete `loopedtrans/devstep.rs`, `model/dev.rs` and the duplicated host paths.

### Inkling on the general `Model`: the target

Stages 1-3 (host side) move shared state and arithmetic out of `loopedtrans`
without changing who runs it: the KV ring is `attn::ring::KvRing`, the depth
mixture `blocks::depth`, the short convolution `blocks::conv`, the relative-bias
attention with sinks and clips `blocks::relattn`. Gate (2026-12-07): identical
greedy text at 4k and 98k; 98k decode with the 4-bit ring 40.1 / 40.1 / 40.0 tok/s
before, 40.2 / 40.0 / 40.0 after. From stage 3 on, the port runs **beside** the looped engine
(`WEAVER_INK_UNIFIED=1`) until it matches, then becomes the default, then the old
path is deleted. What Inkling becomes on the general `Model`:

| Inkling part | on the general `Model` |
|---|---|
| attention (relative bias, sinks, q/r scales, L2 clips, log-length tau, value norm, sigmoid gate, window) | a fourth mixer, `Attn::Rel`, state in `LayerCache.ring` (a `KvRing`) |
| K/V convolutions (static or dynamic taps) | `blocks::conv`, histories in the layer cache |
| attention / MoE output convolutions | `blocks::conv` on the block output, before the residual |
| depth mixture (attn_q, mlp_q, output_q, block boundaries) | `Residual::Depth`, beside plain and hyper |
| loop (layer range x passes, message bank, controllers) | a schedule of applications; the cache is per application, not per layer |
| router (bias, scale, on-card top-k with read-ahead) | `Mlp::Moe` options; native experts are already shared |
| prefill (layer-major over row groups, on the card) | the executor's prefill schedule (stage 5) |

Where the port is (2026-12-07):

- **Done:** `LoopModel::into_general` builds the general `Model` (`depth.rs`:
  `DepthNet`, `LayerDepth`, `Ctrl`; `blocks::relattn::RelAttn`; `MoEParams.select_bias`;
  the shared `NativeExperts` over the same pager, with read-ahead and copy-ahead on
  the executor's hints). It runs on the host forward (`Model::forward_depth`), the
  device step (`devdec/imp/depth.rs`, in the executor's `DevDecode` lifecycle) and
  the device prefill (`depth_dev.rs`, layer-major in groups of 16k rows). The chat
  and server sessions use it (mark/rewind and the system-prefix snapshot, in the
  looped engine's snapshot format so caches on disk stay valid).
  Gate (2026-12-07, `loopedtrans_probe --unified`, 4-bit ring, interleaved): identical
  greedy text at 4k and 98k; 4k decode 50.0 / 49.9 / 50.1 tok/s against 49.5 / 49.5 /
  49.3, prefill 7.6 s against 7.5 s; 98k decode 39.9 / 40.0 / 40.0 against 40.1 / 40.0 /
  40.0, prefill 209 s against 208 s.
- **Done since:** `depth::load` is how Inkling loads (the looped engine's loader,
  then `into_general`); the looped engine's device step, device prefill, host
  forward, state and self-speculation are deleted. `loopedtrans` keeps the family's
  loader and the expert pager. The reference tests (`tests/loopedtrans.rs`, against
  `bench/ref_inkling2.py`) run on the general engine: host 8e-7 / 1.2e-6, card 2e-2.
  Final gate against the deleted engine (three interleaved pairs, 4-bit ring):
  identical text; 4k decode 48.9-50.0 tok/s against 48.1-50.4, prefill 7.7-7.9 s
  against 7.5-7.7 s; 98k decode 37.5-37.8 against 37.9-38.3 (about 1% lower),
  prefill 220-226 s on both.

## Risks

- **Abstraction overhead.** A generic executor can be slower than hand-fused code.
  Mitigation: blocks are fused kernels, not micro-ops; the contract above forbids
  regressions; the description is resolved once at load into a flat plan.
- **"Same speed for v2" is a block-level promise, not a physics promise.** A model
  with twice the active parameters is slower; a model whose new block is inherently
  expensive is slower until that block is tuned.
- **Qwen4 GGUFs** may use a llama.cpp layout that changes as support settles; the
  safetensors release is the reference until then.
- **Size of the work.** Steps 2-3 touch most of the engine. Each step is mergeable on
  its own and leaves everything working.
