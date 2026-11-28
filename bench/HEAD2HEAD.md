# The head-to-head

Weaver's speed claims until now were against *torch on models that fit* (Gate A1)
or against *a previous version of Weaver*. Neither is a claim about the niche the
project exists for: **running a model that does not fit in this box's RAM or
VRAM, at a speed worth using.**

The tool that does compete in that niche is llama.cpp, and it had never been run
here. This is that measurement.

Written 2026-11-15.

---

## The setup

| | Weaver | llama.cpp |
|---|---|---|
| build | this repo, CUDA, `sm_89` | upstream `ggml-org/llama.cpp` @ `a956a85`, CUDA |
| model | Qwen3-30B-A3B, 30.5 B params | the same model, `Q4_K_M` GGUF |
| weights | 4-bit experts, `O_DIRECT` container | 4-bit GGUF, read through the page cache |
| box | RTX 4060 Laptop 8 GiB, 15 GiB RAM, NVMe | the same box, the same drive |
| prompt / steps | 64 / 128 | 512 / 128 |

Both are 4-bit. Neither fits: Weaver's experts are 15 GB of container, llama.cpp's
GGUF is 17.28 GiB, against 8 GiB of VRAM and 15 GiB of RAM.

---

## The numbers

| | decode tok/s | **disk read per token** | disk rate |
|---|---|---|---|
| llama.cpp, 12 layers on GPU | 13.07 | **294 MiB** | 0.76 GiB/s |
| **Weaver** | **20.19** | **11.6 MiB** | 0.64 GiB/s |

**Weaver is 1.54x the speed and reads 25x fewer bytes from the drive.**

The bytes are the number that matters. In this niche the engine is competing
with the drive, not with the GPU, so bytes-per-token is the axis that decides
whether the thing is usable at all. And the two numbers have very different
meanings:

- **Weaver's 11.6 MiB/token** is the experts the hot-set cache *missed*. 98.7%
  of expert requests are served from VRAM; the drive supplies the rest. The
  cache is what makes the number small.
- **llama.cpp's 294 MiB/token** is the CPU-resident layers being re-read through
  the page cache, which cannot hold 17.28 GiB on a 15 GiB box. There is no
  hot-set cache in that path — every token re-reads what it missed.

llama.cpp's own numbers are *good*, and it should be said plainly: 13 tok/s on a
30B MoE from a drive, on a laptop GPU, is real work. It is also the reason
Weaver exists — that 294 MiB/token is what a page cache does when the model does
not fit.

The layer split is llama.cpp's own choice and it is the best one available to it:
12 of 48 layers on the GPU is what 7.8 GiB of VRAM holds once the compute
buffers are placed.

---

## Why the page cache is the whole difference

llama.cpp reaches a model that does not fit by letting the kernel hold it: the
GGUF is mmapped and read through the page cache. That works while the cache has
room, and it is why the cold and warm runs are *not the same experiment* — a
`posix_fadvise(DONTNEED)` eviction before the run changes nothing measurable,
because the model load faults the file back in.

Weaver reads its expert container with `O_DIRECT`, so the page cache is not
involved at all. The bytes come off the drive at a rate the engine controls, and
the *hot set* decides how many bytes there are.

That is the architectural difference in one number: **294 MiB/token versus
11.6 MiB/token**, on the same drive, in the same box, decoding the same model.

---

## Reproducing it

```bash
# llama.cpp
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama-cpp && cmake -B build -DGGML_CUDA=1 -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release -j 8
curl -L -o Qwen3-30B-A3B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf

python3 bench/evict_cache.py Qwen3-30B-A3B-Q4_K_M.gguf
python3 bench/disk_rate.py --label "llama.cpp" -- \
  ./llama-cpp/build/bin/llama-bench -m Qwen3-30B-A3B-Q4_K_M.gguf -ngl 12 -p 512 -n 128 -r 1

# Weaver
python3 bench/disk_rate.py --label "weaver" -- \
  env WEAVER_CTX=4096 WEAVER_HOST_BF16=1 WEAVER_GPU=1 WEAVER_DENSE_Q4=1 \
  ./target/release/bench_a2 target/qwen30b/dense target/qwen30b/experts.q4 auto 64 128
```

`bench/disk_rate.py` reads `/proc/diskstats` and reports the bytes the device
actually moved, which is the only measurement that is comparable between an
engine that uses the page cache and one that does not. `bench/evict_cache.py` uses
`POSIX_FADV_DONTNEED` on the file, which does not need root.

---

## What this does NOT say

- **Not the whole model.** llama.cpp holds 12 layers in VRAM and streams the rest
  through the page cache. Weaver holds a *hot set of experts* in VRAM and streams
  the cold tail with `O_DIRECT`. Those are different designs, and this measures
  them as they are — not a claim that either is the better design in general.
- **Not the quality.** llama.cpp's `Q4_K_M` and Weaver's int4 experts are
  different quantizations with different quality. Neither was measured against
  the other's here.
- **One model, one box, one run each.** The spread on this box is wide (the
  same llama.cpp binary measured 12.14 and 13.07 tok/s in the same session), so
  the ratio is the claim and the individual numbers are not.
- **Not a batch comparison.** Both are batch 1.

---

## See also

[`HEAD2HEAD_35B.md`](HEAD2HEAD_35B.md) — a second head-to-head on one checkpoint,
both engines 4-bit, alternating rounds. The speed margin there is 1.44x rather than
1.54x, and llama.cpp wins the byte count once the conversation gets long. This file
measures a 128-expert model where the hot set fits in VRAM; that one measures a
256-expert model that nearly fits in RAM, and the two do not generalise to each
other.
