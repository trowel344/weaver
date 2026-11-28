# What llama.cpp does better, item by item

Written 2026-11-26, after the claim "llama.cpp runs Inkling 2 Mini better than
Weaver". Each item is a mechanism llama.cpp actually ships, what it buys, and
where Weaver stands. Numbers marked *measured* are from this box, one session,
96-token prompt, 48 decode tokens, release build.

## The headline number is not an algorithm

The public llama.cpp-on-Inkling result is **28.4 tok/s** against 19.2 stock, on
an **NVIDIA L4 (24 GB)** with the 4-bit file and an 8 GB expert cache
([Tensward, 2026-11-21](https://tensward.com/blog/inkling-moe-cache)).

The cause was a bookkeeping bug: llama.cpp's MoE cache had one entry per *layer
application* (48) instead of per layer (24), so one expert could be uploaded and
held three times. Fixed, misses fell 58.3 -> 14.6 a token, bit-identical output.

**Weaver never had that bug.** `GpuExperts` keys residency on `(layer, expert)`
with the checkpoint's layer index, and the loop schedule reuses
`self.layers[i]` for every pass (`loopedtrans/model.rs`, `layer()` / `moe()`), so all
three passes share one entry. Its measured 92.9% hit rate is the dedup'd number.

The remaining gap is mostly the card: an L4 has ~2x a 4060 Laptop's FP32 and
300 GB/s against 256, and 24 GB holds dense + KV + an 8 GB cache without
contending. The 3.3x in the headline is not 3.3x of engine.

## Mechanisms worth copying, and where we stand

| # | llama.cpp mechanism | What it buys | Weaver today |
|---|---|---|---|
| 1 | Shared-weight dedup in the MoE cache | 4x fewer uploads on looped models | **Have it** (keyed per layer, measured 92.9% hit) |
| 2 | Pinned host experts (`--load-mode none`) | uploads at full PCIe; 1.74x in their run | Host-RAM tier **measured slower twice** here (Inkling 4.07 vs 4.42/5.13 tok/s; Ornith 18.11 vs 18.9) and opt-in. DMA already goes through a pinned ring (`WG_STAGE_RING` 8) |
| 3 | One graph per token (CUDA graphs, op fusion) | their own Inkling write-up: 32 ms/token, 8 ms weight reads, **24 ms small kernels**; fusion+graphs +42% on Qwen3-30B | Partly closed: the query-side projections now run as one call (**102.0 -> 99.0 ms/token**, *measured*). Still **17.1 ms in 782-projections-worth of calls**, plus ~23 ms host glue |
| 4 | Upload/read overlap (`--moe-cache-hybrid`, CPU share of misses) | hides miss latency behind compute | Read and DMA were serialized; **pipelining them measured 0** (8.78/8.73 vs 8.69/8.82 tok/s) and was reverted. Host expert compute is ~9 ms an expert, too slow to absorb a miss |
| 5 | KV quant + flash attention | long context fit | **Have it** (f16 and i4 KV, split-k decode attention) |

A same-model A/B against `llama-completion -ngl 16` on this checkpoint is in
[`HEAD2HEAD_35B.md`](HEAD2HEAD_35B.md): 21.6 against 15.0 tok/s, and the disk byte
count that used to favour Weaver by 25x is level here — see that file for why.

## What this box actually spends, per decode token (96 ctx)

```
total 115 ms
  moe 71 (loading 50: read 31, DMA 18; expert compute ~21)
  attention 16 (device call 2.2, the rest is the projection round-trips)
  other host glue 23
  outside layers 3.7
782 dense GEMV calls, 19.7 ms of the 115
29.3 misses/token, 102 MB uploaded
```

Two things follow:

- **The cache is not the problem.** 92.9% hit at 1647 of 3072 experts is already
  at the compulsory-miss floor for a token that touches ~300 distinct experts.
  Bytes per miss (3.49 MB, int3) is below llama.cpp's 4-bit 4.9 MB.
- **The per-token overhead is.** 782 launches with a host round-trip each is the
  exact disease llama.cpp reports (24 of 32 ms as small kernels) and the one
  measured lever left: fuse the query-side projections into one call, then the
  rest of the layer if that pays.

## Also measured here, same session

- Prefetch **on** 9.34 / 9.60 tok/s against **off** 8.42 / 8.48: keep it on
  (+11-13%). It hides ~17 ms of read behind the previous layer.
- Warm page cache moves the same 112 MB at 15-20 GB/s; the demand path reads at
  3.3 GB/s, so a third or more of the misses still reach the drive. No copy or
  staging change fixes that; only fewer bytes per miss would.

## Done here, 2026-11-26: query-projection fusion

`wq, wr, wg, ws` (all six for local layers, where the inputs are the same slice)
now run as one call with one staging copy and one D2H readback.

| 96 ctx, 96 tokens, alternating | before | after |
|---|---|---|
| ms/token | 102.0 | **99.0** |
| attention | 16.4-16.5 | **13.8-14.0** |
| dense GEMVs | 19.3-19.5 | **17.1-17.3** (same 782 projections) |
| text | identical | identical |

That is 3.0 ms, not the 5 ms the bar asked for, but it is consistent at both
contexts, output-identical, and it removes 222 round-trips a token. The rest of
the 19.7 ms was GPU work, not launch overhead: a saved call is worth ~8.5 us, not
the ~25 us the average implied.

What is left for parity with a fused graph: the `wo`, `kconv`, `vconv` and router
calls (four per application, each on a different input, so they cannot join the
same group) and the ~23 ms of host-side norm/clip/conv work.
