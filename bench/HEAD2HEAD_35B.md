# Same model, two engines: Weaver vs llama.cpp on a 35B-A3B

The first head-to-head ([`HEAD2HEAD.md`](HEAD2HEAD.md)) compared a 30B MoE across
two different files. This one removes that objection: **one checkpoint, the same
weights, both engines 4-bit, one box, alternating rounds.**

Written 2026-11-27. Nothing here is a new engine build — this measures the v0.1
binary that ships today.

---

## The setup

| | Weaver | llama.cpp |
|---|---|---|
| build | this repo, `0.1.0`, CUDA `sm_89` | upstream @ `9c92e96a6` (b9285), CUDA |
| weights | `Ornith-1.5-35B-A3B`: dense at 4 bits, experts int4 (`target/ornith35b`) | the same model, `Ornith-1.5-35B-A3B-IQ4_XS.gguf` |
| on disk | 9.2 G dense + 16 G experts | 17.95 GiB |
| placement | whole model on the GPU; 3810 of 10240 expert slots in VRAM, dense 4-bit 988 MiB | `-ngl 16` of 40 layers on the GPU, the rest on the CPU |
| box | RTX 4060 Laptop 8 GiB, 15 GiB DDR4, Gen4 NVMe, 16 threads | the same box |
| prompt | 181 tokens (ChatML), greedy | 169 tokens (raw completion), greedy |

**Why this model.** Weaver does not read GGUF, so "the same GGUF checkpoint" can
only mean "the same weights, each in its own 4-bit container". This one has both
files on disk already, and its config is the same shape as the 35B in
`MODELS.md`: 40 layers, 256 experts, top-8.

**It is also llama.cpp's home turf.** 17.95 GiB against 15 GiB of RAM is the case
the page cache is built for — the model *almost* fits. The 30B in `HEAD2HEAD.md`
does not: ~24 GB of weights against the same 15 GiB. Keep that in mind for the
byte numbers below.

---

## llama.cpp's best split

Swept first, 32 decode tokens each, same prompt. 16 layers is the ceiling; past
it the allocation fails before the first token.

| config | decode tok/s | prefill tok/s |
|---|---|---|
| `-ngl 12` | 11.33 | 14.53 |
| **`-ngl 16`** | **15.53** | **16.49** |
| `-ngl 17, 18, 19` | fails to allocate | — |
| `-ngl 20` | `cudaMalloc failed: out of memory` (8626 MiB) | — |
| `-ngl 99 --n-cpu-moe 40` (all experts on the CPU) | 7.42 | 11.70 |

Everything measured below uses `-ngl 16`.

---

## 128 decode tokens, three alternating rounds

Page cache dropped before every single run (`bench/evict_cache.py`); bytes are
what the device actually moved, from `/proc/diskstats` (`bench/disk_rate.py`).

| | decode tok/s | first token | disk, total | per token |
|---|---|---|---|---|
| **Weaver** | **21.6** (21.3 / 21.6 / 23.6) | **5.97 s** | **25.93 GiB** | 207 MiB |
| llama.cpp `-ngl 16` | 15.00 (14.79 / 15.01 / 15.00) | 10.37 s | 29.26 GiB | 234 MiB |

**1.44× the decode rate, 1.74× faster to the first token, 11% fewer bytes.**

Weaver's expert cache reported 77-78% hit at 3810 slots. That is the whole-run
figure and the cold prefill dominates it: prefill is all misses, so decode alone
runs at 91.9% (25 misses a token, 39.5 MiB). Its own container read was 17.0-17.7
GiB of the 25.9 GiB total; the rest is the 9.2 G dense half loading.

---

## Longer runs, where the two designs separate

Same page-cache reset each time. Weaver stops at EOS, so the 512 run ended at
144 tokens.

| run | decode tok/s | first token | cache hit | disk, total | per token |
|---|---|---|---|---|---|
| Weaver, 240 tok (asked 256, hit EOS) | 18.5 | 5.83 s | 81% | 33.74 GiB | 144 MiB |
| Weaver, 144 tok (asked 512, hit EOS) | 20.7 | 5.80 s | 78% | 27.30 GiB | 194 MiB |
| llama.cpp, 256 tok | 15.95 | 10.39 s | — | 32.19 GiB | 129 MiB |
| llama.cpp, 512 tok | 15.72 | 10.50 s | — | **31.64 GiB** | **63 MiB** |

Read the last two rows against each other. **llama.cpp's 512-token run reads less
than its 256-token run.** Twice the tokens, no more bytes: the page cache held the
model after the first pass, and every token after that is served from RAM.
Weaver cannot do that. Its 25 GiB container is read with `O_DIRECT` precisely so
the kernel cannot decide what to keep, and 8 GiB of VRAM holds 37% of the experts,
so it pays about 40 MiB a token after the prefill, and that marginal figure does
not fall with length the way llama.cpp's does.

The `per token` column above is total disk over a whole run divided by tokens, so
most of it is one-off: 9.2 G of dense weights and a 12.3 GiB cold prefill. The
other 4.9 GiB is the decode — 39.5 MiB a token, against llama.cpp's zero. That
marginal rate is the number that decides a long conversation.

That is the honest result on this checkpoint: **speed to Weaver, bytes to the page
cache, and the gap widens with conversation length** on a model that nearly fits
in RAM.

---

## Would more slots close the byte gap? No

Same prompt, same 128 decode tokens, cold page cache, only the cache size changed.

| slots | whole-run hit | container read | disk total | decode, per token | wall |
|---|---|---|---|---|---|
| 950 | 50% | 37.1 GiB | 45.84 GiB | 212 MiB | 44.5 s |
| 1905 | 64% | 26.8 GiB | 35.53 GiB | 123 MiB | 38.3 s |
| **3810 (shipped)** | **77%** | **17.3 GiB** | **26.42 GiB** | **39.5 MiB** | 32.2 s |
| 7620 asked | 76% | 18.3 GiB | 26.95 GiB | 47.4 MiB | 31.4 s |

`decode, per token` is container read minus a `--max 1` run of the same prompt at
the same capacity (prefill is all misses and costs 10.6-12.3 GiB on its own).

**The last row is the answer.** 8 GiB of card, less 988 MiB of dense half, 170
MiB of KV mirror and the decode buffers, leaves 5.94 GiB for slots — and 5.94 GiB
/ 1.671 MB is 3,810. Asking for 7,620 makes `cudaMalloc` fail and the allocator
shrink by 1/16 per attempt, so it lands near 3,750 slots and moves nothing. There
is no configuration of this binary on this box with more VRAM slots than it
already has.

The curve past the card comes from a replay: `bench_a2` traced 192 decode tokens
(the engine's own greedy reply to this prompt, teacher-forced) and
`bench/slot_curve.py` turns the trace into exact LRU stack distances, which answer
every slot count at once. At 3,810 slots it predicts 89.0% decode hit against the
91.9% measured above.

| slots | VRAM at 1.59 MiB | decode hit | int4, 1.59 MiB | int3, 1.31 MiB | int2, 0.94 MiB |
|---|---|---|---|---|---|
| 2857 | 4.4 GiB | 84.0% | 81.5 MiB/tok | 67.1 | 47.9 |
| 3810 | 5.9 GiB | 89.0% | 56.4 | 46.4 | 33.1 |
| 4500 | 7.0 GiB | 90.6% | 48.1 | 39.6 | 28.3 |
| 5000 | 7.8 GiB | 91.0% | 46.0 | 37.9 | 27.1 |
| 6000 and up | 9.3 GiB+ | 91.1% | 45.6 | 37.5 | 26.8 |

It flattens at about 4,500 slots, and the flat part is not the card: those 192
tokens touch 5,490 distinct experts, which at int4 is 8.6 GiB. The whole model is
10,240 experts — 15.9 GiB at int4, 13.1 at int3, 9.4 at int2 — so no bit width
that still fits in 8 GiB makes the expert set resident, and only residency turns
the marginal read rate into a page cache's zero.

A 3-bit tier would still help: an 18% cut at today's slot count, a third if the
freed VRAM bought ~5,300 slots — and still not zero. It needs a 3-bit kernel and
packer for this paged path, which do not exist (the `loopedtrans` path has one at
3.5 bits; this one is int4 only). The int3 and int2 columns are arithmetic on the
same geometry, not a built tier.

What does reach the page cache's numbers is RAM, and this box does not have it:

- `WEAVER_ODIRECT=0` (kernel page cache, 15 GiB against a 16 GiB container): 27.49
  GiB cold, 26.17 GiB warm, 11.5 then 13.5 tok/s. The container does not fit in
  RAM, so nothing stays cached, and buffered reads cost half the decode rate.
- Host tier `WEAVER_RAM_GIB=2` (1,253 more slots): 18.3 GiB of container read
  against 17.3. Two LRUs of the same working set are not a bigger one.
- `WEAVER_RAM_GIB=6`: OOM-killed 23 s in. The tier is real but this box has ~9 GiB
  free next to a 9.2 GiB mmap'd dense half.

The byte gap here is not a cache-size problem. It is 17.95 GiB of weights in 15 GiB
of RAM on one side, and 16 GiB of experts behind 5.94 GiB of VRAM on the other.
More slots buy ~2 points of hit rate per GiB up to 4,500 and then stop.

---

## Why the 25× in `HEAD2HEAD.md` does not appear here

The 30B A/B found Weaver reading 11.6 MiB a token against llama.cpp's 294. That
was a 128-expert model where the hot set fits comfortably in VRAM, against a
17.28 GiB GGUF in 15 GiB of RAM. Here the expert count doubles and the model
almost fits in RAM, so both of those advantages invert:

- 256 experts a layer means 10240 blobs and 37% of them resident. Decode settles
  at 91-93% hit, about 25 misses a token at 1.6 MiB each, and the curve has
  already flattened by 4,500 slots.
- llama.cpp's page cache has 15 GiB for a 17.95 GiB file — nearly everything, and
  free after the first read.

The lesson is that "hot set in VRAM" is not a property of the engine, it is a
property of the ratio between the expert count and the slots the card affords.
Weaver is still 1.4× faster here because the *compute* path differs — all 40
layers' experts run on the GPU, and only the misses are the host's problem, while
llama.cpp has 24 layers of expert matmuls on 16 CPU threads.

---

## What this does not say

- **Not quality.** `IQ4_XS` (4.25 bpw) and Weaver's int4 are different
  quantizations of the same bf16 source. The two outputs diverge; neither is
  compared for correctness here. (`GOALS.md` gate C measures the dense path on
  its own fixture: +6.7% with the solver, and a GPTQ checkpoint's own payload is
  preferred when it has one.)
- **Not the same prompt text.** Weaver is a chat front end and wrapped the prompt
  in ChatML (181 tokens); `llama-completion -no-cnv` continued it raw (169
  tokens). That is a 7% prompt-length difference on the prefill side.
- **One prompt, one box, one session.** The spread on this box is real: Weaver
  decoded at 18.5 and 23.6 tok/s in the same session at different lengths.
- **Not prefill.** Both first-token numbers are one 169-181 token prompt.
- **One continuation.** The slot curve is 192 tokens of this prompt's reply, and
  the replay is an LRU model of the cache rather than the engine (89.0% where the
  engine measures 91.9%). A different prompt moves the working set.
- **One model.** This is the case most favourable to llama.cpp. The 30B in
  `HEAD2HEAD.md` is not.

---

## Reproducing it

```bash
GGUF=~/.cache/huggingface/hub/models--bartowski--Ornith-1.5-35B-A3B-GGUF/snapshots/*/Ornith-1.5-35B-A3B-IQ4_XS.gguf

# llama.cpp
python3 bench/evict_cache.py "$GGUF"
python3 bench/disk_rate.py --label llama -- \
  ~/llama.cpp/build/bin/llama-completion -m "$GGUF" -ngl 16 -c 4096 \
    --temp 0 -n 128 --no-warmup --perf -no-cnv -f bench/ab_prompt.txt

# Weaver
python3 bench/evict_cache.py "$GGUF"
python3 bench/disk_rate.py --label weaver -- \
  env WEAVER_NO_TUI=1 WEAVER_GPU=1 WEAVER_HOST_BF16=1 WEAVER_DENSE_Q4=1 \
  ./target/release/weaver --dense target/ornith35b/dense \
    --experts target/ornith35b/experts.q4 \
    --prompt "$(cat bench/ab_prompt.txt)" --max 128 --no-think --temp 0

# slot sweep: add --slots 950 | 1905 | 3810, and repeat each with --max 1 to
# subtract the prefill

# trace, then the curve at any slot count or blob size
env WEAVER_GPU=1 WEAVER_DENSE_Q4=1 WEAVER_A2_TOKENS=target/ab_ids.txt \
    WEAVER_A2_TRACE=target/ab.trace ./target/release/bench_a2 \
    target/ornith35b/dense target/ornith35b/experts.q4 auto 181 192
python3 bench/slot_curve.py target/ab.trace \
    --slots 950,1905,3810,4500,5000,10240 --blob 1671680,1376256,983040
```

`target/ab_ids.txt` is the 181-token ChatML prompt plus 192 tokens of the reply,
whitespace-separated ids, which is what `WEAVER_A2_TOKENS` teacher-forces.
