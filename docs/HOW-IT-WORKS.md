# How Weaver works

## What is in here

| Path | What it is |
|---|---|
| `crates/weaver-pager` | Storage tier. The `O_DIRECT` blob container, the int4 expert format, the reader/consumer ring. |
| `crates/weaver-model` | Model core. Config parsing, safetensors, the router, and the dispatch oracle the kernels are checked against. |
| `crates/weaver-engine` | The engine. Attention (GQA/MLA/GatedDeltaNet), the MoE block, the GPU FFI, the tiered KV cache, and the binaries. |
| `bench/` | The CUDA kernels (`weaver_gpu.cu`), the gate script, the Python reference oracles that produce the HF comparison data, `MODELS.md` (what runs here, and how to pack one), and the head-to-heads (`HEAD2HEAD.md`, `HEAD2HEAD_35B.md`). |
| `DESIGN.md` | *How* it works and why — the mechanics, the measurements, the failed theories. |
| `GOALS.md` | *Whether it is done* — the gates, the bars, the status of each. |

`DESIGN.md` says how; `GOALS.md` says whether. If they disagree, `GOALS.md` is the
arbiter: if a change does not move a number in `GOALS.md`, it is not finished work.

## The two design rules that shape everything

**1. Architecture-agnostic means config-driven.** There is no `if model_name == ...`
anywhere. A family is a set of flags in `ArchConfig`, and tensor names are resolved by
trying every known spelling. MLA is detected by *property* (`kv_lora_rank` present),
not by a list of model names to maintain. `Shards::unused()` surfaces tensors nobody
consumed, because an unconsumed tensor usually means a mis-detected architecture.

**2. The CPU path always works.** Every feature degrades cleanly with no CUDA device
present; `gpu.rs` carries a complete non-CUDA implementation behind `cfg(not(cuda))`.
The GPU is required to be *fast*, never to be *present*.

## How a token gets computed

At batch 1, decode is bandwidth-bound and nothing else matters until the token time
drops below ~10 ms:

```
t_token  =  B_resident / 260 GB/s   +   B_streamed / 12.5 GB/s
```

`B_resident` is weight bytes already in VRAM, `B_streamed` is weight bytes crossing
PCIe. A resident byte costs ~21x less than a streamed one, which makes **hit rate the
only dial that matters** — and hit rate is a property of routing locality, not of cache
size. Everything in the cache policy exists to serve that sentence.

The loop, per layer:

1. **Route.** The router picks `top_k` experts per token, stably (ties broken by
   expert index, so cache statistics do not move between runs).
2. **Announce.** The whole layer's expert set is published to the pager at once, so
   every miss of that layer is issued together rather than one at a time.
3. **Stream.** Reader threads `pread` the missing expert blobs (`O_DIRECT`, one blob
   per layer/expert) and copy them into VRAM slots.
4. **Compute, in arrival order.** The engine consumes experts as they land, so
   compute overlaps the reads still in flight. Experts are grouped by id, so an expert
   is read once per layer no matter how many tokens selected it.
5. **Decode** proceeds when the layer's last expert has arrived.

Attention is one of three mixers, chosen per layer from the config: GQA, MLA, or
GatedDeltaNet (linear attention with a fixed-size recurrent state and no KV cache at
all). Long contexts hand the attention row to the GPU, where the KV already lives.

## The 4-bit format

Experts are stored groupwise-quantized at 4 bits, one blob per (layer, expert), so a
miss is a single `pread` and a single DMA — no scatter-gather, nothing computed on the
miss path.

The nibbles are **biased by 8** (`value = (nibble - 8) * scale`), which is exactly GPTQ's
encoding for symmetric checkpoints. That is deliberate: it lets `pack-q4` copy a GPTQ
payload **bit for bit** without re-quantizing, instead of paying a second rounding on
29 B of expert weights. Dequantization is fused into the dot product — f32 weights are
never materialized.

The dense half is cached the same way. When `dense_payload.wvq4` is beside the
checkpoint, the loader arms its projections from that file **before the layers**
load and never reads the F32 tensors it replaces: the 122B reads 2.7 GB at start
instead of 23 GB. A GPTQ directory's payload is its own rounding; for a float
dense half, `pack_q4 --payload-only --rtn-payload` writes the same round-to-nearest
payload the loader would compute, so the cached bytes are identical.

## Status

v1 is closed — both original gates pass. Phase 2 is open and is tracked in
`GOALS.md`, which is the file to read for what is next.

The interesting part of this repository is not the code, it is the measurement record.
`GOALS.md` and `DESIGN.md` keep theories that were *killed by measurement* — the
prefetch predictor that ran at 2% precision and made decode 2.4x slower, the expert
kernel shapes that lost to the simpler one, the RAM tier that cost more than it saved
until it stopped duplicating the VRAM cache (then it became the biggest 35B win).
They are kept rather than deleted, because the mechanism they left behind is what any
better predictor would plug into, and because a negative result with a number attached
is worth more than a silence.
