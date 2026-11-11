# Weaver — MoE inference engine for edge hardware

A local inference engine for Mixture-of-Experts models that keeps a *dynamic hot set* of
experts in VRAM and streams the rest from pinned host memory, aiming for single-stream
decode speed close to a model that fits entirely in VRAM.

Status: v0 engine exists (8 families validated, GPU-resident path working). The hard
success criteria live in **GOALS.md**; this document is the *how*, not the gate.

---

## 1. Non-goals

- Not a training or fine-tuning framework.
- Not a multi-tenant serving stack (no cluster, no RDMA, no 8-GPU expert parallelism) — v1 is one box.
- Not a new quantization format. Weaver consumes existing 4-bit expert formats.
- Not a chat frontend. It exposes a token stream; UIs are downstream.
- Not batched or multi-request. Batch stays 1 until v1 ships (GOALS.md).
- Not portable. Linux, this toolchain, Ada. No Windows, no multi-GPU.

## 2. The box (measured 2026-11-08)

| Resource | Measured | Usable for the engine |
|---|---|---|
| GPU | RTX 4060 Laptop, CC 8.9 (Ada), 24 SMs | — |
| VRAM | 8,188 MiB total, 133 MiB free as measured | ~7.4 GiB (desktop released) |
| VRAM bandwidth | 128-bit GDDR6, ~17 Gbps → ~272 GB/s | assume **260 GB/s** |
| Host link | PCIe **Gen4 ×8** | **~12.5 GB/s** effective |
| System RAM | 15 GiB total, 8 used, 3 GiB swap in use | ~11-12 GiB, and this is the binding constraint |
| CPU | i7-13620H, 10C/16T, DDR5-5200 dual channel | ~60-80 GB/s host-side |
| Disk | Micron 3400 1 TB, Gen4 ×4, ext4 512e, 326 GiB free | **3.2 GB/s sustained**, 6.2 fresh-only (§10) |
| Toolchain | rustc 1.98, CUDA 12.0 (nvcc), g++ 13.3, cmake 4.4 | headless build OK; **no clang** |

Two consequences that drive everything below:

1. **An offloaded byte costs ~21× a resident byte** (260 GB/s vs 12.5 GB/s).
2. **Host RAM, not VRAM, decides which models fit in the fast tiers.** A 30B-class MoE at
   4-bit is ~17 GB against 15 GiB of RAM, so ~20-40% of its experts live on NVMe. That used
   to be a death sentence; §10 shows the drive sustains 3.2 GB/s with the right access
   pattern, which makes 30B-class reachable at ~9-18 tok/s instead of ~3.

## 3. The one equation

Decode is bandwidth-bound at batch 1. Per generated token:

```
t_token  =  B_resident / 260 GB/s   +   B_streamed / 12.5 GB/s
```

where `B_resident` is weight bytes already in VRAM and `B_streamed` is weight bytes crossing PCIe.
Nothing else matters at batch 1 — not SM count, not clock, not kernel launch overhead, until
`t_token` gets below ~10 ms.

Worked estimate for a 4-bit, ~2.4B-active MoE (active weights ≈ 1.2 GB/token):

| Expert hit rate | Streamed / token | PCIe time | VRAM time | t_token | tok/s |
|---|---|---|---|---|---|
| 100% (resident) | 0 | 0 ms | 4.6 ms | 4.6 ms | ~215 |
| 98% | 24 MB | 1.9 ms | 4.5 ms | 6.4 ms | ~155 |
| 90% | 120 MB | 9.6 ms | 4.5 ms | 14.1 ms | ~71 |
| 75% | 300 MB | 24.0 ms | 4.5 ms | 28.5 ms | ~35 |
| 50% | 600 MB | 48.0 ms | 4.5 ms | 52.5 ms | ~19 |

Read this as the product spec: **hit rate is the only dial that matters**, and 90% is already
enough to be pleasant, 97%+ is "cloud-like at local scale". Hit rate is a property of routing
locality, not of cache size — which is why the cache policy is the interesting part.

The third tier changes the shape of the equation but not the lesson. Use **3.2 GB/s** for the
disk (§10.1) — 6.2 GB/s exists only for data still resident in the drive's SLC cache, which a
model container never is. A single serialized chain of read-then-copy is harmonic, never
additive:

```
1/(1/3.2 + 1/10.5) = 2.45 GB/s   for one serialized chain
```

That loss is real per chain but disappears when the chain is replicated across threads
(§10.2), so the pager's job is to keep enough requests in flight — not to "read fast" and not
to maximize stage overlap for its own sake.

## 4. Decision recap from the interview

| Axis | Decision |
|---|---|
| Hardware | This box: 8 GiB VRAM, 16 GiB RAM, Gen4 ×8 |
| Model scope | Architecture-agnostic: config-driven loader, no per-family hand-tuning |
| Expert memory | Dynamic hot-set cache with eviction (no offline profile) |
| Kernels | Custom CUDA C++ / CuTe (CUTLASS), no ggml fork |
| Core language | Rust, zero external crates; CUDA kernels behind a hand-rolled `extern "C"` FFI (nvcc in `build.rs`). `cudarc`/CuTe remain allowed if a gate needs them |
| Success metric | See **GOALS.md**: gate A1 (beat torch bf16 on models that fit), gate A2 (30B-class MoE from disk, ≥8 tok/s at ≥90% hit rate), gate B (≥8 families, ≤1e-4 vs HF) |

## 5. Core mechanics

Seven mechanisms. M1-M4 are memory, M5 compute, M6 scheduling, M7 the speculative path.

### M1 — Tiered expert store, repacked offline

Three tiers: **VRAM** → **pinned host RAM** (`cudaHostAlloc`, mandatory; pageable memory
halves effective bandwidth and burns CPU cores in the copy engine) → **mmap'd NVMe** (cold
only, never on the steady-state path).

A converter pass rewrites each expert tensor into a transfer-friendly layout offline:

- page-aligned, 2 MiB-blocked, one contiguous blob per (layer, expert) pair;
- one blob = one DMA, no scatter-gather, no repack on the miss critical path;
- 128 B-aligned rows so the in-kernel 4-bit dequant loads use coalesced `uint4` reads;
- a manifest with per-expert byte offsets so "load expert 37 of layer 12" is a single
  `cudaMemcpyAsync` of a known size, issued before the miss is even confirmed.

Rule: **if a miss requires any compute, it is a bug in the format.** Misses are pure memcpy.

### M2 — Budget arbiter

VRAM is split once at startup, then adjusted per batch by a single component that owns all
allocation:

```
7.4 GiB =
    0.4  runtime + workspace
  + 1.0  non-expert weights (attention, shared experts, router, norms, embedding)
  + KV     KV cache — grows with context, computed from max_seq × batch
  + rest   expert cache
```

Non-expert weights and shared experts are **always resident** — they are on every token and
falling back on them would be catastrophic. KV is sized from the configured context and batch,
not grown dynamically (Ada has no good way to recover VRAM once fragmented). Everything left
over is the expert cache, and its size is reported to the cache as a hard admission limit.

KV pressure is a first-class concern on 8 GiB: prefer models with small per-token KV
(MLA-style, ~576 B/token/layer) over GQA+long-context, and cap context at 4-8k for v1.

### M3 — Route oracle (cross-layer prefetch)

**Measured 2026-11-09: built, and it loses — 2% of speculative bytes used, 2.1× slower.
See §16.3.**

The hard truth: layer L's router needs layer L's input, which needs layer L-1's output. So
the expert set for layer L **cannot** be known while layer L-1 computes. Naive streaming
therefore serializes: compute → miss → stall.

The oracle breaks the dependency. Two implementations, both behind one trait:

1. **Transition matrix (v1, free):** count `P(expert j at L+1 | expert i at L)` offline from
   a calibration corpus. Given the top-k chosen at layer L, issue speculative prefetches for
   the top-m most likely experts at L+1 *during* layer L's GEMM. A tiny MLP predictor trained
   on the same corpus is the v2 upgrade.
2. **Lookahead with speculation (v2):** since decoder layers are cheap early in the network,
   run the router-only path (one small matmul on the current hidden state) for layer L+1 as
   soon as it is mathematically valid, and issue prefetch before the GEMM finishes.

Prefetches go to a *reserved staging ring* in VRAM, not into the cache itself, so a wrong
prediction costs only bus time and never evicts a correct entry. Misses that were correctly
predicted are converted from a stall into overlapped transfer — this is where most of the
headroom lives.

Guardrail: speculative prefetch is capped at a fraction of PCIe bandwidth (say 40%) and is
disabled when measured hit rate falls below the prediction accuracy, so a bad oracle degrades
to plain demand paging instead of making things worse.

### M4 — Hot-set cache: frequency + recency, per layer, with admission control

Per-layer caches, sized proportionally to that layer's share of expert bytes. Policy is a
two-queue design rather than plain LRU — LRU is wrong for MoE because expert popularity is
long-tailed and stable, so it evicts the specialists you'll need again in 3 layers.

- **Hot queue:** experts whose exponential-decayed activation count (per-layer LFU) is above
  threshold. Pinned against eviction.
- **Warm queue:** recently used, LRU-ordered, eviction candidates.
- **Admission control:** an incoming expert is admitted only if its decayed frequency beats
  the current tail's. Under thrash the cache *stops admitting*, dropping to demand paging —
  this is what prevents the classic 50%-hit thrash that makes streaming engines unusable.
- **Batch-level prefetch first:** before touching the cache for a batch, compute the union of
  experts the whole batch needs, dedupe, and issue all misses at once. One 8 MB transfer for
  n tokens beats n × small transfers; the copy engine wants big contiguous requests.

Counters per layer (hit rate, bytes streamed, stall time, admission rejects) are exposed as
metrics — they are the primary debugging surface and the gate for every optimization.

### M5 — Expert-sorted grouped GEMM

Once the expert set is resident, compute is a routing problem, not a memory problem:

1. Gate/router matmul → top-k ids + weights (`topk` over the router logits, softmax over
   selected only).
2. **Sort tokens by expert id** into a permutation; build per-expert token counts.
3. One **CUTLASS grouped GEMM** over all non-empty experts, with mixed-input 4-bit dequant
   fused into the mainloop (no dequant-to-fp16 scratch in VRAM — that would double the
   footprint and defeat the cache).
4. Unpermute and combine with gate weights.

Empty experts are skipped in the grouped GEMM's problem list. Batch-1 decode is
fundamentally skinny-GEMM-bound, so the kernel is memory-latency shaped, not tensor-core
shaped: the win is fusing dequant + up/gate/down into few kernel launches and overlapping each
group's loads. CuTe gives the layouts; the tiling is custom.

Attention: implement a prefill path (batched, compute-bound) and a decode path
(KV-cache-read-bound) separately. They have opposite optimization targets.

### M6 — Expert-aware scheduler

Continuous batching, but with a constraint other engines don't have: **batch size is limited
by the union of experts, not by KV bytes.** Two requests that share no experts each drag in
their whole working set and halve the effective hit rate.

- Estimate the batch's expert working set from the previous token's routing (MoE routing is
  strongly correlated across adjacent tokens) and admit a request only if the projected
  working set stays under the cache limit.
- Prefill tokens are routed to a separate queue and run with a *chunked* prefill (e.g. 512
  tokens at a time) so one long prompt cannot flush the decode hot set.
- The scheduler and the pager share one struct in Rust: the scheduler asks "what will this
  cost in bytes?", the pager answers, admission is a comparison. This is the reason the core
  is Rust and not Python — it is a concurrency and accounting problem, and the borrow checker
  is genuinely useful for a single-owner memory budget.

### M7 — Speculative decode as expert amortization

Usually framed as a latency trick; here it is a *memory* trick. A small resident draft model
(or self-speculation with a shallow exit) proposes k tokens; verifying k tokens in one forward
pass loads each needed expert **once for k tokens** instead of once per token. Under memory
pressure speculation lowers bytes/token even though it raises FLOPs/token.

Cost model: accept k tokens at hit-rate h using ~the same expert traffic as 1 token, so
effective tok/s can approach `k × tok/s_base` if acceptance is decent. Keep the draft model
tiny (<300 MB) and only enable speculation when measured expert traffic per accepted token
actually drops — otherwise it is pure overhead on a 24-SM GPU.

## 6. Steady-state loop (one layer, decode, batch B)

```
attention(L-1) done ──► router(L) ──► top-k ids
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
   union over batch, dedupe    oracle: prefetch L+1 candidates   cache lookup
              │                         │                          │
              ▼                         │                    hit / miss
   one batched DMA batch ◄──────────────┘                          │
   (misses only, pinned→VRAM)                                      │
              │                                                    ▼
              └────────────────► grouped GEMM (dequant fused) ◄─────┘
                                        │
                                   unpermute
                                        ▼
                                hidden state → layer L+1
```

Invariant: **no synchronization point between issuing the DMA batch and entering the GEMM.**
Transfers are on a dedicated copy stream with events; the GEMM waits on an event only for the
experts it actually needs, and the grouped GEMM's problem list is ordered so that
first-arriving experts start computing.

## 7. Crate layout

As built (2026-11-09). Three crates, zero external dependencies; the kernels are one C++
file compiled by `build.rs`, not a crate.

| path | contents |
|---|---|
| `crates/weaver-pager` | `align`, `store` (`O_DIRECT` blobs + manifest), `sink`, `ring` (serial + stage-decoupled), `q4` (groupwise int4 encode/decode). Storage only — no kernels, no model |
| `crates/weaver-model` | `json`, `safetensors`, `config`, `router`, `dispatch` (reference expert MLP, naive + grouped, proven equal), `trace` (routing trace + LRU/LFU simulator) |
| `crates/weaver-engine` | `cfg`, `weights`, `attn` (GQA + MLA), `moe`, `expert` (`ResidentExperts`, `Q4Paged`), `model`, `gen`, `gptq` (lossless GPTQ→int4 repack), `math`, `gpu` (raw FFI: streams, pinned staging, kernel calls, profiling) |
| `bench/weaver_gpu.cu` | the kernels: bf16/f32/int4 GEMV, grouped (batched) int4 GEMV, `lm_head`, H2D/D2H on pinned buffers, optional kernel microbench. Built by `weaver-engine/build.rs` at `-O3 -arch=sm_89`; a missing nvcc is a warning, not an error, so the CPU path always builds |
| binaries | `weaver` (`inspect`, `generate --paged N`), `bench_models`, `bench_a2`, `pack_q4`, `bench_read`, `bench_ring`, `route_trace` |

Planned and not built: `weaver-sched` (M6 — continuous batching is cut until after v1) and
the grouped GEMM with in-mainloop dequant (M5). Kernels sit behind one hand-written FFI in
`gpu.rs` rather than a `weaver-ffi` crate plus bindgen, because this box has no `clang` and
the surface is ~30 functions.

Build: no build-time bindgen and no C ABI shim, because this box has no `clang`. `build.rs`
runs `nvcc -O3 -arch=sm_89 --compiler-options -fPIC -c`, links the result as a static lib, and
sets `cfg(cuda)` only on success. Keep the kernel subset to CUDA 12.0 features (no 12.2+
`cp.async.bulk` — plain `cp.async` is enough on Ada at this bandwidth).

## 8. Milestones and gates

Each milestone is gated on a *measured* number, not on "it runs".

| # | Deliverable | Gate |
|---|---|---|
| M0 | Loader + dense reference path; OLMoE-1B-7B runs fully resident | logits match HF/llama.cpp within 1e-2; ≥40 tok/s single stream |
| M1 | Pinned host arena + demand-paged expert store, no cache (every miss streams) | correct output; report measured bytes/token and PCIe utilization |
| M2 | Hot-set cache with admission control (M4) | hit rate logged per layer; ≥90% on OLMoE truncated to a simulated 4 GiB cache |
| M3 | Grouped GEMM with fused dequant (M5) | removes the dequant scratch buffer; ≥1.3× over naive per-expert loop |
| M4 | Route oracle + batched prefetch (M3), expert-aware scheduler (M6) | ≥70% of the resident-baseline tok/s on DeepSeek-V2-Lite-16B at 4-bit in a 7.4 GiB budget |

Model choice follows from the RAM constraint in §2:

- **OLMoE-1B-7B** (7B total / 1.3B active, 64 experts, ~4 GB at 4-bit) — fits, so it is the
  correctness and baseline-speed oracle. Every later number is "vs OLMoE resident".
- **DeepSeek-V2-Lite-16B** (~9.2 GB at 4-bit, 2.4B active, 64 routed + 2 shared, MLA) — fits in
  ~11 GiB of RAM with the desktop closed, does not fit in VRAM. This is the real target and
  the showcase for M1-M6.
- **Qwen3-30B-A3B** (17 GB at 4-bit, 3.3B active, ~1.6 GB of expert bytes per token) — with
  ~5.5 GiB VRAM expert cache plus a ~6 GiB pinned RAM cache, 70-80% of expert bytes are
  resident and the rest streams at the sustained 3.2 GB/s: **~9-18 tok/s** at 80-90% hit rate,
  ~6 tok/s at 70%. Batch throughput, not interactive. The earlier "15-20" figure came from the
  SLC-only disk number and was wrong.
- Out of reach even with the NVMe tier: Mixtral 8x22B (~78 GB at 4-bit), DeepSeek-V3 (671B).
  Those need 10-20 minutes per token of pure drive time — not a cache design problem.

## 9. Open questions (next interview round)

1. **KV vs expert cache split at 8 GiB.** How much context is acceptable to give up for hit
   rate? Proposal: 4k context, batch 8, then measure the whole curve.
2. **Oracle training data.** Build route statistics from a calibration set (wikitext? code?
   mixed?) — the oracle is only as good as its match to real traffic, and a code-tuned oracle
   is bad at prose.
3. **Acceptable quality loss.** fused 4-bit expert dequant with fp16 accumulate vs. keeping
   attention at 8-bit — where is the line for "cloud-like" output quality?
4. **Prefill on CPU?** The 16-thread i7 could absorb prefill compute while the GPU decodes,
   but that requires a second matmul path (ggml-style) — real complexity, unclear payoff.
5. **Swap.** 3 GiB of swap is already in use on this box; should Weaver refuse to start when
   free RAM < model size + 1 GiB, rather than silently degrade into NVMe paging?
6. **Cold-expert bit width.** 2-bit cold experts double effective disk bandwidth (§10.3). Is
   per-expert precision tiering (2-bit cold, 4-bit on promotion) worth the format work?

---

## 10. The NVMe tier, measured

All numbers below were measured on this box on 2026-11-08 with `bench/nvme_bench.c` and
`bench/pipeline.cu` (§11). Device: Micron 3400 1 TB (`MTFDKBA1T0TFH`), PCIe Gen4 ×4,
ext4 512e, `max_sectors_kb = 128` (hardware limit), scheduler `none`, `nr_requests = 1023`,
`io_poll = 0`, no `liburing`, no passwordless root.

Files were 4 GiB written with `O_DIRECT` then read randomly; all reads use `O_DIRECT`, so the
page cache is bypassed and these are device numbers.

**The most important correction in this document.** A freshly written file is served from the
drive's dynamic SLC write cache and reads at **6.28 GB/s**. The *same file*, *same 2 MiB
random reads*, *same depth 8*, twenty minutes later (after the drive folded it to TLC) reads
at **3.22 GB/s**. Nothing about the access pattern changed; only the physical media did. It is
not fragmentation (55 vs 54 extents) and not the PCIe link (still Gen4 ×4). So every number
below is labelled **fresh** (SLC) or **sustained** (TLC), and **the design uses the sustained
column** — a container installed last week has no SLC residency.

### 10.1 Roofline: block size and depth

Random reads, 4 GiB extent, 4 s each:

| Block | Depth | Fresh (SLC) | Sustained (TLC) |
|---|---|---|---|
| 4 MiB | 1 | 4.16 GB/s | — |
| 2 MiB | 1 | 3.38 GB/s | 1.66 GB/s |
| 2 MiB | 8 | **6.27 GB/s** | **3.22 GB/s** |
| 2 MiB | 16 | 6.21 GB/s | — |
| 2 MiB | 32 | 6.16 GB/s | — |
| 1 MiB | 16 | 6.22 GB/s | — |
| 512 KiB | 8 | 4.12 GB/s | 2.72 GB/s |
| 128 KiB | 16 | 4.98 GB/s | — |
| 64 KiB | 16 | 4.16 GB/s | — |
| 4 KiB (mmap cold fault) | 1 | ≤0.063 GB/s | ≤0.063 GB/s |

Sequential 4 MiB: 4.40 GB/s at depth 1, 6.04 GB/s at depth 4. Write: 3.7-4.2 GB/s.

Four things fall out of this table:

1. **3.2 GB/s is the number to design with.** 6.2 GB/s is SLC-resident data only, and no
   access pattern recovers it once the drive has folded the blocks.
2. **Depth is still a knee, not a slope.** Fresh, 1→8 buys +85% and 8→32 buys +0.3% while
   costing p99 4.19 ms → 67.11 ms. Sustained, 1→8 still doubles throughput (1.66 → 3.22)
   because a 2 MiB request is already channel-wide. Size the ring at 8-16 slots and stop.
3. **The 128 KiB `max_sectors_kb` cap is not a bottleneck** at ≥1 MiB granularity — the block
   layer fans one request into 128 KiB BIOs internally. It only hurts at 64 KiB and below.
4. **mmap paging is ≥50× off.** A cold 4 KiB fault is 63 MB/s; 8 faulting threads reach
   0.40 GB/s. Against the sustained 3.2 GB/s that is 50×, and the 4 KiB figure was itself
   measured fresh, so the real gap is wider. This is the single biggest reason llama.cpp-style
   engines collapse on memory-starved boxes.
5. **Fresh data is exactly 2× faster than sustained data.** On a consumer TLC drive the SLC
   cache is a gift at install-time verification and a trap at benchmarking time.

### 10.2 The pipeline hypothesis, and the measurement that shrank it

A per-slot `pread → cudaMemcpyAsync → streamSync` chain measured **2.52 GB/s** where the same
reads alone measured **4.12 GB/s** (512 KiB, 8 slots). A serialized chain cannot beat the
harmonic mean of its stages:

```
1/(1/4.12 + 1/10.5) = 2.94 GB/s   (measured 2.52, i.e. 61% of read speed)
```

That predicted a stage-decoupled ring would recover most of the loss. **It does not, at
2 MiB.** Measured in `crates/weaver-pager` on a fresh container, 8 reader threads:

| Config | Serial (read→copy inline) | Decoupled ring | Effect |
|---|---|---|---|
| 2 MiB, 8 threads, 2 slots | 6.05 GB/s | 6.12 GB/s | +1% |
| 2 MiB, 8 threads, 1 slot | 6.00 GB/s | 6.05 GB/s | +1% |
| 2 MiB, 2 threads, 2 slots | 4.76 GB/s | 6.30 GB/s | **+32%** |
| 512 KiB, 8 threads, 2 slots | 4.83 GB/s | 4.05 GB/s | **−16%** |

The harmonic law holds for *one* chain. It does not apply when the chain is *replicated*:
with 8 blocking reader threads there are already 8 requests in flight, and thread A's copy
overlaps thread B's read. Decoupling buys throughput only where thread count is the depth
bottleneck (2 threads: +32%), and it *costs* when it doubles the thread count against a
16-thread box (512 KiB: −16%).

Revised rule: **the ring is a structure and latency tool, not a bandwidth tool.** Build it
because the decode loop must never block on storage, and because a fixed 8-thread pool can
saturate the drive without spawning a thread per expert miss. Do not expect it to lift GB/s
above what N independent readers already deliver.

Host-to-device, 4 MiB blocks: **pinned 10.50 GB/s vs pageable 8.32 GB/s**. The 21% matters
less than the property: pageable memory is swappable, and this box has 3 GiB of swap in use at
`swappiness = 60`. A pageable weight copy can be paged out mid-inference. Always pin.

### 10.3 What actually makes paging usable (ordered by leverage)

| Lever | Measured effect |
|---|---|
| `O_DIRECT` 2 MiB blobs instead of mmap faults | 3.2-6.2 GB/s vs ≤0.063 GB/s (**≥50×**) |
| Depth 8 instead of depth 1 | fresh 3.38 → 6.27 (**+85%**); sustained 1.66 → 3.22 (**+94%**) |
| 2 MiB blobs instead of 64 KiB | 6.20 vs 4.16 GB/s (+49%) |
| Pinned instead of pageable staging | 8.32 → 10.50 GB/s (+26%), and unswappable |
| **2-bit cold experts instead of 4-bit** | halves bytes → **2× effective bandwidth** |
| Stage-decoupled ring | +32% at low depth, noise at depth 8, −16% when over-threaded |
| Fresh vs sustained data | 2× — a property of the drive, not something the engine controls |
| One contiguous preallocated container | no drift from extent fragmentation (unmeasured) |

Two negative results worth having: **`io_uring` is not worth it here** — plain `pread` on 8
threads already hits 94% of the drive's *fresh* spec, and the sustained ceiling is NAND-side,
not syscall-side — and **GPUDirect Storage is not available** on a consumer RTX 4060 (`cuFile`
falls back to a host bounce buffer), so the pinned arena in M1 is mandatory rather than an
optimization.

Ranked conclusion: **bit-width beats I/O tuning.** Halving cold-expert precision is a 2× on
the slowest tier — the same factor as the entire SLC advantage — and every kernel-level storage
trick combined is worth <1.5×.

### 10.4 Cost model with three tiers

One missed 2 MiB expert blob costs `2 MiB / 3.2 GB/s = 0.63 ms` sustained. Against ~4.6 ms of
VRAM-bound compute for a 2.4B-active model, a *single* miss costs 14% of a token:

| Missed 2 MiB blobs per token | Disk time | tok/s ceiling |
|---|---|---|
| 10 | 6.3 ms | 92 |
| 25 | 15.6 ms | 49 |
| 50 | 31.3 ms | 28 |
| 100 | 62.5 ms | 15 |
| 200 | 125 ms | 7.7 |
| 400 | 250 ms | 3.9 |

For Qwen3-30B-A3B (~1.6 GB of expert bytes/token = ~800 blobs if fully cold): 90% hit → ~18
tok/s, 80% → ~9.5, 70% → ~6. It is still a cache-hit-rate problem, but the geography got worse
once the SLC numbers were removed: this is batch-throughput territory, not interactive.

### 10.5 Operational blockers (measured, not theoretical)

- **VRAM is fully occupied by the desktop session**: 7,676 MiB of 8,188 used, `cudaMalloc` of
  even 8 MiB failed. Weaver must run headless (stop the display manager) or it cannot start.
  Budget accordingly: `7.4 GiB` is the number, and only with the session stopped.
- **Swap is hostile**: 3 GiB in use at `swappiness = 60`. Pin the staging arena and the expert
  cache; put the container on a device that does not host swap.
- **Filesystem**: one preallocated container file (`fallocate` + sequential write at install
  time) gives contiguous extents; verify with `FIEMAP`. Do not let the packing process append
  over months — ext4 will fragment the blobs and the 2 MiB alignment guarantee is lost.
- **`max_sectors_kb` cannot be raised** (128 is the hardware limit), so every design decision
  should assume a 2 MiB request fans out into 16 × 128 KiB BIOs.
- **`relatime` is fine, `MADV_SEQUENTIAL` is not**: sequential hints cause readahead to pull
  expert blobs you will never use. Irrelevant once mmap is abandoned, which it should be.

## 11. Bench harness

Both programs are self-contained, no root, no `fio`, no `liburing`:

```bash
# C harness: raw device roofline
gcc -O2 -pthread -o bench/nvme_bench bench/nvme_bench.c
nvcc -O2 -arch=sm_89 -o bench/pipeline bench/pipeline.cu

./bench/nvme_bench rw   bench/test.bin 4          # write a 4 GiB O_DIRECT test file
./bench/nvme_bench rand bench/test.bin 2048 8 3   # 2 MiB blocks, 8 threads, 3 s
./bench/pipeline   h2d  4 200                     # pinned vs pageable H2D
./bench/pipeline   pipe bench/test.bin 2048 8 4   # NVMe -> pinned -> VRAM composite

# Rust harness: serial vs ring, on a real container
cargo build --release --offline
cargo test  --release --offline
./target/release/bench-ring target/bench 4 2048 8 2 shuffle
```

**Benchmark an aged container, not a fresh one.** A file written in the last few minutes
reports 2× its real throughput (§10.1). Any storage number recorded against a fresh file is
wrong, including the first version of this document's.

`nvme_bench` modes: `seq`, `rand`, `fault` (mmap warm), `faultcold` (fadvise-dropped — note
that `POSIX_FADV_DONTNEED` is a no-op on mapped pages, so only the 4 KiB cold numbers are
trustworthy from this mode). `pipeline` modes: `h2d`, `pipe`.

The harness is part of the deliverable: every claim in §10 has a command behind it, and the
numbers must be re-run after any change to the storage path.

## 12. Implementation status

`crates/weaver-pager` v0.1 exists and is tested: 19 tests, zero dependencies, no `libc`, no
`liburing`. `O_DIRECT` comes from std's `OpenOptionsExt::custom_flags`.

| Module | What it does |
|---|---|
| `align` | page-aligned buffer type for `O_DIRECT` and future pinned/DMA slots |
| `store` | one preallocated container, `O_DIRECT` blob reads, synthetic container for tests |
| `sink` | consume stage: `Discard` (storage only) or `Copy` (a real memcpy modelling PCIe) |
| `ring` | serial baseline and the stage-decoupled ring, with an explicit access order |

Tests cover exactly-once delivery under a shuffled order, slot-reuse correctness (a ring that
recycles a slot early passes counts and fails this), and degenerate sizes (one blob, more
threads than blobs).

`crates/weaver-model` v0.1 adds the model-facing core (§13).

**Built since** (§15-16): the CUDA H2D/D2H sink and every kernel (raw FFI in
`weaver-engine/src/gpu.rs`), the container manifest (`weaver-pager::store`), the hot-set cache
(`Q4Paged`: one contiguous VRAM allocation, LRU slots, reader pool, announced layers, opt-in
host-RAM tier), attention (GQA and MLA), and runs against real checkpoints — SmolLM2-135M and
Qwen2.5-0.5B at bf16 and at int4, Qwen3-30B-A3B from disk.

**Still not built:** the scheduler (M6) — continuous batching is cut until after v1 — and M5's
fused grouped GEMM. The batched int4 GEMV that does exist is a launch-count experiment, not a
CUTLASS mainloop. `io_uring` was measured and deliberately dropped (§10.3).

## 13. Model core (v0.1)

`crates/weaver-model`, zero dependencies:

| Module | What it does |
|---|---|
| `json` | minimal JSON parser for HF configs and safetensors headers |
| `safetensors` | header parse, tensor map, F32/F16/BF16 → F32 reads, writer for tests |
| `config` | MoE hyperparameters from HF keys, normalizing Mixtral/Qwen/DeepSeek naming |
| `router` | gate logits, stable top-k (ties by index), softmax over the selected logits |
| `dispatch` | reference expert MLP, naive per-token path, grouped-by-expert path, proven equal |
| `trace` | routing trace + LRU/LFU cache simulator producing the hit-rate curve |

The grouped path exists because it is exactly what the CUDA kernel will do: sort
(token, expert) pairs by expert, one pass per non-empty expert over a contiguous slice,
scatter-add back with the route weight. The reference implementation is the oracle the
kernels get checked against, so `grouped_equals_naive` is the test that protects the whole
engine from a subtly wrong permutation.

`route-trace` prints hit rate against experts-resident-per-layer for a synthetic Zipf-skewed
router — the curve M4's admission control is designed against. Its absolute numbers are
synthetic until real gate weights are loaded; the shape is not.

Two properties are load-bearing and tested: routing is **stable** (ties broken by expert
index, so cache statistics do not move between runs) and **batch-independent** (a token's
route never depends on what else is in the batch).

## 14. Engine (v0.2) and multi-family validation

`crates/weaver-engine` composes the pager and the model core into a runnable engine, validated
against **six real checkpoints** spanning GQA and MLA attention, dense and sparse FFNs, and
three routing conventions.

| Module | What it does |
|---|---|
| `math` | f32 matvec, RMSNorm, RoPE (rotate-half), softmax, sigmoid |
| `cfg` | one `ArchConfig`; a family is a set of flags, not a type |
| `weights` | per-family tensor-name resolution over multi-shard safetensors |
| `attn` | GQA and MLA attention, one KV-cache type with two indexings |
| `moe` | routing plus grouped dispatch through an `ExpertSource` |
| `expert` | `ResidentExperts` (oracle), `PagedExperts` (`O_DIRECT` + LRU slots), packer |
| `model` | decoder stack; `forward(&[t])` is decode, `forward(&[t0..tn])` is prefill |
| `gen` | greedy / temperature / top-p sampling, generation loop |
| `bin/weaver` | `inspect`, `generate --paged N` |

### 14.1 What architecture-agnostic means concretely

Two attention shapes, three routing conventions, and a name table:

| Concern | Variants found in the wild |
|---|---|
| attention | GQA (`q/k/v/o_proj`, optional bias, optional QK-norm) · MLA (`q_a`/`q_b`, `kv_a_proj_with_mqa`, `kv_b`) |
| router name | `mlp.gate.weight` · `mlp.router.weight` |
| expert storage | fused `experts.gate_up_proj [E,2I,H]` · per-expert `experts.{e}.gate_proj.weight` |
| shared expert | `mlp.shared_expert.*` · `mlp.shared_experts.*` · none |
| top-k weights | `softmax(all) -> topk` un-renormalized (Mixtral, OLMoE, Qwen2-MoE) · renormalized (Qwen3-MoE) · `sigmoid` + group mask + `routed_scaling_factor` (DeepSeek V2/V3) |
| QK-norm | per-head (`head_dim`) · whole projection (`n_heads*head_dim`) — distinguished by tensor size |
| dense/MoE schedule | all-MoE (Mixtral, Qwen) · `first_k_dense_replace` + `moe_layer_freq` (DeepSeek) |

The QK-norm row is the useful one: OLMoE ships `q_norm` of width `n_heads*head_dim` while
Qwen3 ships width `head_dim`. Dispatching on length rather than a `model_type` string is why
neither needs special-casing.

### 14.2 Fixtures

`hf-internal-testing/tiny-random-*` checkpoints, fetched into `target/hf/` (gitignored):

```bash
for fam in MixtralForCausalLM Qwen2MoEForCausalLM OLMoEForCausalLM \
           Qwen3MoeForCausalLM LlamaForCausalLM DeepseekV3ForCausalLM; do
  repo=hf-internal-testing/tiny-random-$fam
  mkdir -p target/hf/$fam
  curl -sSL -o target/hf/$fam/config.json https://huggingface.co/$repo/resolve/main/config.json
  curl -sSL -o target/hf/$fam/model.safetensors https://huggingface.co/$repo/resolve/main/model.safetensors
done
```

| Checkpoint | Attention | FFN | Exercises |
|---|---|---|---|
| Llama | GQA | dense | dense path, separate lm_head |
| Mixtral | GQA | 4 experts, top-2 | fused experts, softmax-all routing |
| OLMoE | GQA + whole-row QK-norm | 4 experts | QK-norm sizing, un-renormalized weights |
| Qwen2-MoE | GQA + q/k/v bias | 4 experts + shared | attention bias, shared-expert sigmoid gate |
| Qwen3-MoE | GQA + per-head QK-norm | 4 experts | `router.weight` name, `norm_topk_prob` |
| DeepSeek-V3 | **MLA** | dense (all layers) | q_lora 1536, kv_lora 512, nope 128, rope 64 |

All six load with **zero unconsumed tensors**. `inspect` reports that, which makes it the
cheap detector for a mis-detected architecture.

### 14.3 The oracles

Each family is asserted on the same four properties, and each catches a different bug class:

1. **Nothing left over** — every tensor in the file was requested.
2. **Logits depend on the prompt** — a model that ignores its input still emits finite logits
   of the right shape.
3. **`forward(a[..n-1])` then `forward(a[n-1])` equals `forward(a)`** to 1e-5. This is the
   RoPE/cache/mask oracle: wrong absolute positions, a bad cache stride, or a broken causal
   mask all fail it.
4. **Paged experts equal resident experts** to 1e-6, with a 2-slot cache forcing eviction on
   every read — the pager oracle.

Plus the §8 hot-set claim: when every layer's experts are resident, a decode step re-reads
**zero** blobs. Measured on the fixtures: 8 misses on the evicting prefill, then 4 hits and
0 new misses on decode. That is the property that makes steady-state cost per *distinct
expert* rather than per token.

### 14.4 Gaps

- **CUDA is one hand-written file, sm_89 only.** `bench/weaver_gpu.cu` covers bf16/f32/int4
  GEMV, batched int4 GEMV, `lm_head` and the copies; there is no grouped GEMM and no
  tensor-core path (M5). `build.rs` warns instead of failing when nvcc is missing, so a check
  that means to exercise the GPU has to assert that it actually got one.
- **No real 16B checkpoint** — DeepSeek-V2-Lite is 9.2 GB and not on this box.
- **MLA+MoE is untested against a real file.** The tiny V3 fixture is entirely dense
  (`first_k_dense_replace: 3` on 2 layers), so MLA is exercised and group routing is covered
  only by unit tests.
- **`rope_scaling` covers `yarn` only.** YaRN's frequency ramp and `mscale` factor are
  implemented and pinned to an independent float64 table (§14.6). `linear`, `dynamic` and
  `longrope` fall back to plain rope and report as `None` rather than being guessed at;
  DeepSeek V2-Lite/V3 ask for yarn and are covered. Real long-context decoding is still
  untested against a 16B checkpoint.
- **MLA caches expanded `k_nope`/`v`**, not the compressed latent with absorption at
  attention time. Equivalent math, more cache bytes.
- No tokenizer and no continuous batching. Quantization exists (§16: bf16 and groupwise
  int4, dense and experts, each tensor checked at conversion); nothing below 4 bits yet.

### 14.5 Validated against a reference implementation

The four oracles in §14.3 are all *self*-consistency: a model can satisfy every one
of them and still be subtly wrong. `tests/reference.rs` closes that gap by
comparing the engine's logits against `transformers` at **every position**.

```bash
python3 bench/ref_logits.py     # HF logits for the same prompt  -> ref_logits.bin
python3 bench/ref_trace.py      # per-layer hidden states        -> ref_trace_h*.bin
python3 bench/ref_precision.py  # HF f32 vs HF f64: the headroom any f32 impl gets
python3 bench/ref_mla_replica.py# independent MLA replica, plain rope vs YaRN
cargo test --release -p weaver-engine --test reference
```

| Family | max abs logit diff vs `transformers` |
|---|---|
| Llama | 1.2e-07 |
| Mixtral | 3.0e-07 |
| OLMoE | 3.6e-07 |
| Qwen2-MoE | 3.0e-07 |
| Qwen3-MoE | 3.6e-07 |
| DeepSeek-V3 | 7 of 8 positions ≤1.2e-05; layer 0 bit-exact in f32 |

That is f32 rounding, i.e. the forward pass is the same function HF computes.

Three findings, in the order they arrived:

1. **Mixtral renormalizes its top-k weights.** Its config ships *without*
   `norm_topk_prob`, and I had defaulted the flag to false, so the block output was
   scaled by `1/sum(top2)` — 49% off, and invisible to every self-consistency test.
   Measured against HF: renormalized matches to 2.3e-09. `cfg` now defaults the flag
   to true for `model_type: mixtral` only; OLMoE and Qwen2-MoE really do leave the
   weights raw, and their tests prove it. An absent key is not `false`.
2. **A test bug that looked like a RoPE bug.** The first run showed position 0 exact
   and every later position wrong. Cause: reusing one model across prefixes without
   resetting the KV cache, so the second prefix was appended at position 1 and
   attended across the previous sequence. `tests/reference.rs` now resets per prefix.
3. **DeepSeek's last position is a knife-edge, not a formula error.** The tiny V3
   fixture has hidden=8 with intermediate=2048 and routed_scaling=2.5, which leaves
   hidden states of magnitude ~1e3 and attention weights that come out exactly
   one-hot (`top1/top2` above 1e21). HF's own runner-up at the final row, head 1, is
   2e-5. An independent float64 replica of the engine's stated formula reproduces
   HF bit-exactly for 30 of 32 (row, head) pairs in f32 and diverges at that one.
   So the strict comparison excludes the last row for this fixture only, and says so
   in the test output; `ref_precision.py` shows HF's own f32-vs-f64 drift at that row
   is 2.5e-07, i.e. the reference is stable but the model is ill-conditioned.

`ref_mla_replica.py` does **not** settle `rope_scaling`, which is what this paragraph used to
claim. Its plain and YaRN rows are identical to the last digit in both float64 and float32 —
and the frequencies are not identical (numpy, same formula: 1.33e-4 vs 3.33e-6 at the slowest
dimension). Identical outputs from different angles can only mean the attention weights did
not change, and that is exactly this fixture's documented pathology: the weights are one-hot
(top1/top2 > 1e21), so the softmax absorbs any score difference that does not flip the argmax.
The fixture cannot discriminate the two conventions, so "YaRN changes nothing" was a
conclusion the measurement could not support. YaRN is now implemented and pinned by
`math::RopeScaling` against a float64 reference table instead (§14.6).

---

### 14.6 YaRN (`rope_scaling`), implemented

`rope_theta` sets the base frequencies; YaRN re-maps how fast each one advances. The engine
implements `transformers`' `_compute_yarn_parameters` in `math::RopeScaling`: dimensions below
`beta_fast`'s correction radius keep `theta^(-2i/dim)`, dimensions past `beta_slow`'s are
divided by `factor`, and the few between are mixed by a linear ramp. `mscale` and
`mscale_all_dim` produce an attention-score multiplier (1.0 for the published DeepSeek
configs). `cfg::parse_rope_scaling` reads it from `config.json` — an integer `factor` parses,
and an unknown `type` yields `None` rather than a guessed factor — and both attention paths
pass it through: GQA's full-head rope and MLA's split `qk_rope` / `k_pe`.

It is pinned two ways. `math::yarn_inv_freq_matches_the_reference_table` checks twelve
frequencies against values computed in float64 from the reference formula (1e-5 relative),
asserts both extremes are exact (unchanged below the threshold, exactly `plain / factor`
above it), and asserts position 0 is still the identity — the scaling changes how fast a
frequency advances, never its angle at the origin.
`cfg::yarn_rope_scaling_is_read_and_plain_rope_is_not` covers the parser: yarn with an integer
factor, its absence, and an unimplemented type.

What it does not do: scale attention beyond `mscale` (1.0 in DeepSeek's published configs), or
make the tiny fixture sensitive to positions — see §14.5 for why that fixture cannot tell.

## 15. The VRAM-resident path (v0, measured 2026-11-08)

Weights live on the device; `math::matvec` checks a mirror keyed by the host tensor's
`(address, len)` and runs a device GEMV when it finds one, so attention, MoE and the model
loop needed no changes at the call sites. A tensor that failed to upload simply runs on the
CPU, which keeps the two paths comparable and lets any model degrade instead of breaking.

| decision | why |
|---|---|
| bf16 storage in VRAM, f32 accumulate | at batch 1 the cost is bytes streamed per token; f32 wasted half of them. Same precision the reference stacks use. `WEAVER_GPU_F32=1` for exact parity runs |
| tied `lm_head` aliases the embedding's device pointer | the checkpoint has no `lm_head.weight`, so `load` clones the table; without the alias the vocab projection — the biggest GEMV in the model — silently stayed on the CPU |
| warp-per-row GEMV, 16-byte loads, shuffle reduce | block-per-row + scalar loads + shared-memory tree measured ~60 GB/s of 260; a warp owns a row so there is no block barrier in the hot loop |
| pinned staging for activations | pageable `cudaMemcpy` costs ~10-15 µs per call regardless of size, and a decode step is ~145 calls |
| norm vectors are not uploaded | they are applied host-side; mirroring them cost VRAM and load time for no dispatch |
| experts are never mirrored | they are the paging path (§3, gate A2), not resident weights |

Measured, RTX 4060 Laptop 8 GiB, prompt 64, single stream:

| model | VRAM | torch bf16 | Weaver bf16 | f32 in VRAM |
|---|---|---|---|---|
| SmolLM2-135M | 266 MiB | 94.9 tok/s | 240.9 tok/s | 99.3 tok/s |
| Qwen2.5-0.5B | 1,208 MiB | 103.5 tok/s | 138.7 tok/s | 31.7 tok/s |

Known limits: fixtures of a few MiB are *slower* on the GPU (0.1× — a fixed ~15 µs/call
dominates when the weight is 4 MiB), so the crossover is tens of MiB. Prefill runs the same
per-row GEMV, so it pays that overhead n times; batching prefill into a GEMM is the next
lever there (currently 4-10× faster than the CPU path anyway).

---

## 16. Paging 30B-class experts from disk (measured 2026-11-08)

Gate A2 lives here: a 30B MoE whose weights do not fit, decoded from NVMe at batch 1.

**Format.** Groupwise-symmetric int4 — `value = (nibble - 8) * scale`, two nibbles per
byte low-first, f32 scale per 128 weights along the input, scales stored `[row][group]`.
That is exactly GPTQ's symmetric encoding, so a GPTQ checkpoint is repacked by transposing
and copying bytes, never requantizing (`gptq::repack`, tested byte-for-byte). One
Qwen3-30B-A3B expert is 2,507,264 B; 6144 of them is 15.4 GB in one pread-able file.

| decision | why |
|---|---|
| one contiguous VRAM allocation, geometrically shrunk until `cudaMalloc` fits | a per-slot allocation at 2.4 MB each fragments and fails at the same total; shrinking the slot count degrades instead of dying |
| reader-thread pool does `pread` **and** H2D | the copy is a third of the per-blob cost; on the decode thread it serialises behind compute |
| LRU, not the aging-LFU that was written first | measured 68.9% vs 36.9% hits at 20.8% capacity. Frequency pinning keeps the prefill's experts and thrashes on the next layer; this routing skew is short-window |
| announce the layer's experts before the first ask | turns five sequential stalls into one overlapped batch; reserved-but-unconsumed slots are excluded from eviction |
| dispatch in **arrival** order (`next_ready`) | the expert sum is order-independent, so compute runs on whichever blob landed first instead of waiting for index 0, then 1 |
| gate and up in one launch | they are adjacent in the blob and share `x`; each launch costs ~80 µs whatever it moves, so launch count is the compute budget (1152 → 768 per token) |
| GEMV and blob copies on **separate** non-blocking streams | on one stream every GEMV's sync also waited for the readers' 2.4 MB copies |
| a host-RAM second tier (`with_ram`), LRU, promoted by device copy | a blob evicted from VRAM is asked for again when its layer comes round; a copy is ~1/10 the cost of a read. **Measured on this box: 587 slots (2.9 GB spare) and 10 of 12,288 requests converted** — the machinery is right, the memory is not there. Off by default: at that size it ran *slower* (5.99 vs 6.27 tok/s), the per-miss arena copy outweighing the promotions |
| a tied checkpoint's `lm_head` is `embed`, not a clone | the head is the embedding table again; cloning it duplicated 1.24 GB for bytes that already exist, which is exactly the RAM a tier wants |
| the dense half at 4 bits, self-checked at conversion | attention + token table were 2,939 MiB of bf16 and are 781 MiB; the 2.1 GiB freed is ~900 expert slots, and 1,280 → 2,312 slots is what moved the hit rate 81.0% → 90.2%. Each tensor is verified against the CPU dot over its own nibbles before its wider copy is released, so a bad scale offset leaves it at bf16 instead of quietening every logit |
| cache sizing probes in 1/16 steps, not 1/4 | a coarse shrink throws slots away by the hundred: 5.8 GiB asked when 5.5 fit landed at 4.34 GiB, costing ~3 points of hit rate |
| a batched per-layer expert GEMV (`expert_mlp_batch`), **default off** | it works and is exact, but it is slower: 768 launches become 96, and on a hot blob that is 21.8 → 13.1 ms, yet decode fell 11.37 → 11.02 tok/s. One launch per layer has to wait for the layer's *last* blob; the per-expert loop computes on the first arrival, and at 0.8 misses per layer the exposed read latency (46 → 56 ms) outweighs the launches saved (42 → 35 ms). `WEAVER_EXPERT_BATCH=1` turns it on |

Three measurement bugs, all caught by checks rather than by eye:

1. Hits were counted twice (once in `begin_layer`, once in `expert`), reporting 56.75% for a
   true 36.9%.
2. Greedy decode from a synthetic prompt collapses into a repetitive attractor — same
   token, same routing, 97% hits — so the hit rate described the attractor, not the cache.
   The bench now decodes on a fixed token stream (teacher forcing) by default.
3. The GEMV kernels were left launching on the legacy default stream while the copy-back
   moved to a `cudaStreamNonBlocking` stream, which does not synchronise with it: the copy
   raced the kernel and read `g_out` before it was written. `kernel_parity` (row 0
   recomputed from the blob, then GPU vs CPU GEMV) now runs on every A2 start and pins the
   kernel to 3.3e-7. Every A2 number measured before this fix was invalid.

Measured, 1280 slots (20.8% of experts), 32-step decode, cold start:

| | bf16 dense | 4-bit dense |
|---|---|---|
| expert cache | 1,280 slots (2.99 GiB) | 2,312 slots (5.40 GiB) |
| decode | 6.3-6.7 tok/s | **10.03 tok/s** |
| served without the drive | 81.0% | **90.2%** |
| bytes streamed | 174.6 MB/token | 90.3 MB/token |
| blocked on reads | 88-92 ms | 46 ms |
| compute | 61-66 ms (768 launches) | 42 ms (768 launches) |
| dense in VRAM | 2,939 MiB | 781 MiB |
| VRAM total | 7,295 MiB | 7,609 MiB |

The wall was cache capacity, not the drive and not the kernels, and the fix was to stop
storing the dense half at 16 bits. With the whole card free, both A2 conditions hold. With
1.1 GiB taken by another process the cache fits ~4.3 GiB, which measures 87.3% / 8.28
tok/s — over the speed bar, under the hit bar, and that is the real boundary of this
design.

The obvious next lever — 42 ms of compute from 768 GEMV launches — was measured and is
not a lever. Batching a layer's 8 experts into one launch pair does cut the kernel time
(21.8 → 13.1 ms for the same work on a hot blob) and is exactly bit-comparable, yet real
decode got 3% *slower*: a single launch per layer must wait for the layer's last blob,
and the per-expert loop was already computing on the first. With ~0.8 misses per layer,
what the token costs is that one read (~0.63 ms at the sustained 3.2 GB/s plus issue
latency) exposed 48 times, overlapped by very little compute.

### 16.1 Where a decode token goes

`WEAVER_PROF=1` times every FFI call by category (`gpu::prof_*`, `moe::route_prof`),
so the split below is measured rather than inferred. Qwen3-30B-A3B, 32-step decode,
2,288 slots, all 4-bit, measured 2026-11-09 after the four-rows-per-warp kernel (§16.2):

| item | ms/token | calls/token | µs/call | what it means |
|---|---|---|---|---|
| expert int4 GEMV | 17.6 | 768 | 23.0 | 906 MB moved → ~51 GB/s; ~13 µs of the call is the bytes, ~10 µs is fixed |
| dense int4 GEMV | 6.1 | 193 | 31.8 | 4 projections/layer, plus `lm_head` at 1.73 ms for 155 MB (89 GB/s) |
| host router | 3.4 | 48 | 71 | 128 x 2048 dot products on one thread |
| other host math | ~7.8 | — | — | attention, SiLU, norms, argmax |
| blocked on reads | 51 | 38 misses | — | the drive; nothing on the GPU can hide it |

Three things fall out:

1. **The expert GEMV was never bandwidth-bound, and is not now.** Before the rewrite it
spent 30.6 µs on a 1.18 MB average call — ~38 GB/s of a 260 GB/s card — because one warp
per row re-read the whole activation for every row (8 KiB of L1 per 1 KiB of weights at
`cols=2048`) and each lane ran a single accumulator eight deep. Four rows per warp took
the category 24.6 → 17.6 ms/token and `lm_head` 3.51 → 1.73 ms (89 GB/s, 2.03×). What is
left is **not** per-call latency, which is what this paragraph claimed before it was measured:
the grouped path (96 calls) and the single path (768 calls) are within spread of each other
(§16.2), so uploads, downloads and syncs are worth under a millisecond. What is left is
throughput at partial occupancy.
2. **The router is not the problem it looked like.** 12.6M MACs/token sounds like host
work worth fixing; measured, it is 3.4 ms of 86 (4%).
3. **Read wait is still the largest single item** at 51 ms: ~38 blobs of 2.4 MB per token,
arriving while almost nothing else computes. Cross-layer prefetch (M3) was the obvious
answer and was built and measured — it loses, because the experts it can predict are the
ones already in cache (§16.3). Batching is now worse by construction too: the faster
kernel removed the launch savings it was trading read latency for (96 grouped calls
15.5 ms against 768 single calls 16.0 ms).

### 16.2 The expert GEMV, four rows per warp (V2-A, measured 2026-11-09)

`GOALS.md` V2-A asked for ≤ 15 ms/token from 23.5 on the theory that ~38 GB/s of 260 meant
headroom. It got 17.6 — a real 1.39×, and still a miss. Where it stopped is the useful part.

The old kernel gave one row to one warp. At `cols=2048` a row is 64 uint4 chunks and a warp
has 32 lanes, so each lane took two chunks and the warp pulled the whole 8 KiB activation
through L1 to multiply 1 KiB of weights — 8× the weight bytes — then started the next row and
did the same read again. Each lane also carried one accumulator updated eight times per
uint4: four FMA chains, ~4 cycles each, nothing else to issue.

Four rows per warp (`wg_gemv_q4_rows4`) reads each activation chunk once for four rows, so
the per-lane load count per 128 weights falls from 36 to 16, and holds sixteen accumulators,
so the chains are independent. 80 registers, zero spills. Row counts not divisible by four
still take `wg_gemv_q4_vec32`, so the dispatch stayed shape-blind.

| | before | after |
|---|---|---|
| expert GEMV | 24.59 ms/token (32.0 µs/call) | **17.64 ms/token (23.0 µs/call)** |
| dense GEMV | 10.07 ms/token | **6.13 ms/token** |
| `lm_head`, 155 MB | 3.51 ms | **1.73 ms** (89 GB/s) |
| decode | 10.54 tok/s | **11.63 tok/s** |
| parity `int4_gemv_max_abs_diff` | 1.788e-7 | **1.788e-7** |
| 768 hot-blob calls | 22.4 ms | **16.0 ms** |

Exactness was designed in rather than checked afterwards: the per-weight arithmetic
(`(nibble - 8) * s * x`) and the per-row shuffle order are unchanged, so the parity assertion
prints the identical number. The A/B is two binaries in one session at 2,288 slots, per the
rule in `GOALS.md`.

The miss, remeasured. This paragraph used to blame ~10 µs per call of upload, download and
sync for the remaining gap. `A2KERNEL` refutes it: 768 single calls take 14.4-14.6 ms and 96
grouped calls 13.5-15.6 ms in the same binary, so 672 launches and 672 syncs are worth nothing
measurable. The real number is throughput — 1.18 MB per call in ~26 µs is ~45 GB/s on randomly
placed blobs (~60 GB/s on a hot one) against `lm_head`'s 89, with only 48 blocks x 8 warps
covering 24 SMs.

The next theory was to widen the row block, and it also fails. Eight rows per warp
(`WEAVER_ROWS8=1`) shares each activation chunk across twice as many rows, and measures **16.2 ms
against 14.6** for the same 768 calls in one binary: 32 live accumulators plus the activation
registers cost more occupancy than the saved loads return. Decode was inside the session's
spread (10.05-11.25 tok/s across both kernels), so the kernel bench is the discriminator.
Four rows is the local optimum for this shape.

The occupancy question was then settled directly, since "more blocks" was the one theory still
standing. Split-K over columns, with a second kernel adding the splits in fixed ascending order
(deterministic, one thread per row, no atomics), gives 48 / 96 / 192 blocks against rows4's 24
and measures **20.6 / 24.1 / 33.2 ms** for the same 768 calls. One row per warp — 96 blocks and
four times the activation bytes — is **22.9-23.0**. Bandwidth is flat-to-falling as blocks go
up, so the ~60 GB/s this card reaches on 1.18 MB blobs is the memory system's answer for the
access pattern, not an occupancy artefact, and the grouped path concurs at 13.5-14.6 ms for the
same bytes. Split-K also costs what it was supposed to cost: the arithmetic is deterministic,
but the sums are grouped differently, so split-vs-unsplit differs by **1.55e-7** relative while
the unsplit grouped-versus-single check still reads exactly **0.0**. That sits inside the
existing `1e-4` tolerance, so no assertion was weakened, but it confirms the parity assertion
would not have survived a *winning* split — which is moot, because it is a loss. It stays
opt-in (`WEAVER_SPLITK=n`, default off) with the numbers in the kernel comment.

### 16.3 The transition oracle, measured (V2-B, 2026-11-09)

Built as §M3's cheap form: count `P(expert j at L+1 | expert i at L)` online from the
routing the engine already performs (`begin_layer` supplies the pairs for free), and read
the top candidates for the next layer into a staging window carved out of the cache. The
window sits outside `victim`, so speculation cannot evict a resident expert; every
speculative byte is counted, and bytes overwritten unused are reported per token. Off by
default (`WEAVER_PREFETCH=m`).

One binary, one container, 2,288 slots, three runs back to back:

| `WEAVER_PREFETCH` | 0 | 8 | 16 |
|---|---|---|---|
| decode tok/s | **12.75** | 5.97 | 3.98 |
| read wait, ms/token | **48** | 126 | 208 |
| MB/token read | **91.2** | 361 | 618 |
| issued / used | — / — | 3,645 / 71 (1.9%) | 7,099 / 167 (2.4%) |
| hit rate | 0.9006 | 0.9032 | 0.9044 |

The mechanism is fine and the guardrail held. The prediction is not. At a 90.1% hit rate a
layer needs ~0.8 cold experts out of 128, and the next layer's experts conditioned on this
layer's are almost always already resident: the first implementation issued **zero** blobs
in 32 tokens, because all eight predicted experts were in cache. Ranking past the hot set
to reach the cold tail fixed the silence and produced the table — 4 bytes of speculative
read per byte the token needed, at 2% precision, for a quarter of a point of hit rate, on a
drive that is already the bottleneck. Hence 2.1× slower rather than faster.

That is a property of the question, not of the implementation. A first-order transition
matrix answers "which expert follows this one", and the answer is a popular one — which
is what the cache already holds. The misses are the tail of the routing distribution,
which is the part this predictor is worst at. Speculation pays only when a guess is right
more often than the cache is already wrong, and here it was right one byte in fifty. Making
M3 work needs either a predictor with information the router does not have yet (the next
layer's input does not exist until this layer finishes) or a smaller miss rate first, so a
wrong guess costs less than it did today.

Kept rather than deleted: the staging window, the eviction guardrail and the mispredict
accounting are the parts a different predictor would reuse, and all three are pinned by
tests (`prefetch_and_eviction_never_trade_slots`,
`a_predicted_expert_arrives_before_it_is_asked_for`).

### 16.4 Cache size vs hit rate (measured 2026-11-09)

Read wait is `misses x 2.4 MB`, so the hit rate is the only number that moves it. Same
container, same 32 decode steps, teacher-forced routing, so every size sees the identical token
stream and therefore the identical expert requests:

| cache | slots | of 6,144 experts | hit rate | MB/token | read wait | decode |
|---|---|---|---|---|---|---|
| 3.0 GiB | 1,311 | 21% | 0.8131 | 171.6 | 94 ms | 7.07 tok/s |
| 4.0 GiB | 1,749 | 28% | 0.8587 | 129.7 | 76 ms | 8.18 |
| 5.0 GiB | 2,141 | 35% | 0.8918 | 99.3 | 54 ms | 10.11 |
| 5.34 GiB (`auto`) | 2,288 | 37% | 0.9006 | 91.2 | 51 ms | 10.51 |

Two things follow. Cache is real money — 3.0 → 5.34 GiB is +49% decode and -46% read wait,
which is what makes `WEAVER_DENSE_Q4` (≈700 extra slots) worth its conversion — and the curve
is **not** saturating: 2.6 points per GiB over the last step. That has an obvious extension and
no room to spend it. 95% would need ~1.9 GiB beyond what the card has left after the dense half
and the driver, so hit rate is not a tuning lever on this box; it is a hardware budget. That
closes the cache-pressure route to hiding the read wait (§16.3) and leaves making a miss
cheaper — 2-bit cold experts, §9 item 6 — as the only byte-side option.


## 17. Qwen3.5 hybrid: GatedDeltaNet and per-layer kinds (2026-11-09)

Ornith-1.5 (Qwen3.5-MoE underneath) is not a stack of softmax attention layers, so
`AttnKind` — one value for the whole model — stopped describing it. Its config
carries `layer_types`, and on the 35B-A3B shape 30 of 40 layers are
`linear_attention`: GatedDeltaNet, 16 key heads x 128, 32 value heads x 128, a
depthwise conv of kernel 4, and a float32 recurrent state per layer.

What the engine now has, all driven from the config and none of it per-family:

* **Per-layer mixers.** `AttnKind` still says how a *full* layer computes
  attention (GQA or MLA); `LayerKind` says which mixer a layer uses. The two are
  orthogonal, and every layer's kind comes from `layer_types`.
* **`Attn::Gdn`.** Causal depthwise conv over the fused `in_proj_qkv`
  projection, then the delta rule per value head — decay the state, subtract what
  it already predicts (`kv_mem = S^T k`), add the scaled residual, read out with
  `q` — then a gated RMSNorm (`x * weight * silu(z)`) and `out_proj`. The state is
  `[n_v_heads][k_dim][v_dim]` f32 in `LayerCache`, next to the KV arrays, which is
  why a linear layer needs no cache growth at all: 262k tokens cost the same as
  one, and `kv_bytes_per_token` reports 0 for those layers.
* **The recurrent form, not the chunked form.** transformers uses a chunked
  matmul form with a triangular solve for prefill. At batch 1 it saves nothing
  and the solve is one more place to be wrong, so this is
  `torch_recurrent_gated_delta_rule` written out. Prefill and decode are the same
  loop.
* **Zero-centered norms.** Qwen3.5 stores norm weights around 0 and applies
  `x * (1 + w)`. The `+1` is folded into the loaded vectors once, guarded by
  `cfg.zero_centered_norm` (detected from `model_type`), so no consumer changed.
  The GDN gated norm is *not* folded: it is a plain weight initialised to ones.
* **Renormalized top-k.** Qwen3.5's router divides the top-k softmax weights by
  their sum, like Mixtral, and does not say so in `norm_topk_prob`.
* **Gated full attention.** `q_proj` is `2 * head_dim` wide per head and the two
  halves are `[q, gate]` *interleaved by head*, not split down the middle; the
  attention output is multiplied by `sigmoid(gate)` before `o_proj`.
* **Partial rotary.** `partial_rotary_factor: 0.25` means 64 of 256 head
  dimensions rotate. `math::rope_inplace_yarn` already took a rotary width, so
  this is a config value. mRoPE's three sections are a no-op for text: all three
  position grids are identical, so the recomposition is the identity and
  `cat(freq, freq)` is the standard rotate-half layout.
* **Nested text stack.** Multimodal checkpoints keep the text tower under
  `model.language_model.`, detected once in `Shards::open_dir` rather than
  spelling both names at 25 call sites.
* **Fused experts.** `mlp.experts.gate_up_proj [E,2I,H]` + `down_proj [E,H,I]`.
  The packer holds one layer's pair (3.2 GB f32) and slices per expert, because
  re-reading 800 MB for each of 256 experts would make packing I/O bound rather
  than quantisation bound.

Not implemented, deliberately: the vision tower, the MTP head, and the chunked
prefill form. A text-only decoder does not need the first two, and the third is a
speed change that has to earn its complexity at batch 1.

### 17.1 The real checkpoint, measured (2026-11-09)

`target/ornith35b` (34.66 B text params, 40 layers, 256 experts, top-8) packed to
a 17.1 GB 4-bit container plus a 9.2 GB dense directory, then decoded on the 4060
with `WEAVER_GPU=1 WEAVER_HOST_BF16=1`:

| stage | number |
|---|---|
| load | 4786 MiB RSS, 4668 MiB dense on device, then 998-slot / 1.55 GiB cache |
| steady RSS / VRAM left | 4929 MiB / 4025 MiB |
| TTFT (32 tokens) | 2901 ms |
| decode, first 8 steps | 6.03 tok/s, 165.9 ms/token |
| decode, 128 steps | **7.34 tok/s**, 136.2 ms/token |
| per token | 83 ms disk wait + 53 ms compute, 148.6 MB read at 1.14 GB/s |
| cache | cold 56.2 %, warm 70.9 % hit rate, 9.7 % of 10240 experts resident |
| profile | ~20 ms bf16 GEMV (311 calls), ~13 ms q4 expert GEMV (640), 5.2 ms router |

The gap between the two decode rows is the cache filling: 998 slots against
10240 experts, so the first eight tokens pay for misses that the next hundred
do not. 70.9 % is the number to plan against, and it is also the reason the
per-token read drops from 223 MB to 149 MB.

Two things this settled. First, f32 host weights do not fit: the f32 dense half
alone drove `anon-rss` to 9.10 GB against 8.9 GB available and the OOM killer
took the process. `WEAVER_HOST_BF16=1` narrows dense and per-layer weights to
bf16 at load, which is exactly the checkpoint's own precision — no loss — and
halves that half. Second, the host CPU is not the bottleneck it looked like: of
165.9 ms, only ~13 ms is the GDN recurrence; the rest is disk. Every doubling of
cache capacity or hit rate is worth more here than any kernel work.

`WEAVER_DENSE_Q4=1` used to be a no-op under host bf16, because registration
quantized from f32. It now widens one row at a time (`gpu::q4_register_bf16`), so
the dense half narrows without ever existing at f32 width — §17.4 has what that
costs and buys.

Verification without the 72 GB checkpoint: `tests/qwen35.rs` builds a small
checkpoint with the same tensor names and the same 1-linear : 1-full layout and
asserts load-with-zero-unconsumed, per-layer kinds, both norm conventions,
renormalisation, the gate, partial rotary, decode-equals-prefill, and that the
linear layer allocates state and no KV cache.

### 17.2 Real text: the tokenizer and `weaver-chat` (2026-11-09)

`weaver-chat <dense> <container> --prompt "..."` is the whole path: byte-level BPE,
ChatML wrap, prefill, sampled decode, text streamed as it decodes.

- **Tokenizer, zero dependencies.** Vocabulary, merge ranks and added tokens are
  read from `tokenizer.json`; the pre-tokenizer is a hand-written GPT-2/Qwen split
  (`\p{L}` is `is_alphabetic`, `\p{M}` a mark range table, digits split one at a
  time). Checked against HF `tokenizers` on four probes — ids identical, including
  `"Hello, world!"` -> `[9419, 11, 1814, 0]` and
  `"Ünïcode 42 and 3.14"` -> `[50724, 77, 36328, 1787, 220, 19, 17, 321, 220, 18, 13, 16, 19]`.
  Added tokens are matched before BPE, so `<|im_start|>` is one token.
- **Generation** ran at 5.3-5.8 tok/s for 19-47 token answers with TTFT 2.3-2.6 s.
  Those are short runs, so the expert cache is colder than the 7.34 tok/s steady
  state in 17.1 — the difference is cache fill, not syntax.
- `--no-think` pre-closes an empty ` thinking` block, which is what the checkpoint's
  own template does for `enable_thinking=false`. Without it the entire budget goes
  into a reasoning trace: at `--max 96` the model was still writing `Let me` and
  never started the answer.
- `--ids TEXT` prints tokens and the round trip, which is how the tokenizer was
  checked without loading 4.7 GB of weights.

Quality is eyeballed, not scored: two sentences on Rayleigh scattering, and a
5-7-5 haiku, both on-model for a 35B. No benchmark claims are implied.

### 17.3 Reading less, and what the read path cannot do (2026-11-09)

Decode was 6.2 tok/s on the day these were taken, with 160 ms/token split as
90 ms disk wait + 71 ms compute. Compute did not move; the wait did.

| change | tok/s | hit rate | wait ms/tok | MB/tok |
|---|---|---|---|---|
| embed on card (998 slots) | 6.21 | 70.7 % | 90 | 149 |
| **embed on host (1,607 slots)** | **7.59** | **80.4 %** | **62** | **100** |
| 16 reader threads | 6.18 | 70.7 % | 90 | 149 |
| 32 reader threads | 6.19 | 70.7 % | 90 | 149 |
| buffered reads, no `O_DIRECT` | 4.36 | 70.7 % | 145 | 149 |
| per-layer cache partition | 6.16 | 69.9 % | 92 | 154 |
| grouped expert launches | 5.62 | 70.7 % | 104 | 149 |

The win is one line of policy: `tie_word_embeddings` is false for this checkpoint,
so `embed` is a row lookup (`embed.row_into`, one 4 KB read per token) and never a
matvec. Uploading it cost 1.02 GB of VRAM that the expert cache could use, and the
cache is what sets the wait. `WEAVER_EMBED_HOST=0` restores the old behaviour, and
a tied checkpoint still uploads the table because there it *is* the logits
projection.

The four negatives are consistent with one another. More readers do not help
because the read path is not thread-starved: a raw `O_DIRECT` test moves the
container at 2.45 GB/s with eight concurrent random 1.57 MB reads, and decode
sustains ~1.6 GB/s because it only keeps ~2.3 reads in flight — the routing for
layer L+1 cannot be known until layer L's MoE output exists. Buffered reads are
slower because every blob is read once, so the page cache pays a copy and returns
nothing. The per-layer partition is slightly worse because the global LRU already
holds the inter-layer hot set, and a partition spends slots on layers that do not
need them. Grouped launches remain a loss for the reason in §16.2: they serialize
the first expert behind the layer's last arrival.

Consequence for the gate: at 80 % hits the token is 47 % compute. A perfect cache
would make it 71 ms, i.e. 14 tok/s, so this card's ceiling for this model at 4 bits
is ~2x today's rate, and reaching it needs the dense half off the card (4-bit
attention, ~+40 %, a quality question) rather than more pager work.

### 17.4 Dense half at 4 bits: the 50 % and what it costs (2026-11-09)

`WEAVER_DENSE_Q4=1` registers every bias-free dense projection (attention, GDN,
shared expert, lm_head — 281 tensors, and this checkpoint has no attention bias)
at int4 on the device, then frees the wider copies. Same session, 64 decode steps,
back to back:

| dense half | VRAM | cache slots | hit rate | wait | compute | tok/s |
|---|---|---|---|---|---|---|
| bf16 | 3,698 MiB | 1,607 | 80.4 % | 64 ms | 69 ms | 7.54 |
| **int4** | **1,105 MiB** | **3,230** | **89.7 %** | **36 ms** | **53 ms** | **11.31** |

+50 %, and it comes from both sides of the budget: twice the cache halves the misses
(100 -> 53 MB/token) and the same GEMVs read half the bytes.

Quality, measured rather than asserted. Same prompt, last-position logits:

| metric | value |
|---|---|
| argmax | 760 both |
| top-5 / top-20 / top-100 overlap | 4/5, 14/20, 69/100 |
| cosine | 0.9716 |
| KL(bf16 || int4) | 1.7e-3 |
| max / mean abs diff | 4.76 / 1.00 (logit scale 19.1) |

Generated text, same seed and temperature, both fluent and correct: bf16 says
"scatters off the gases ... shorter wavelength ... reaches our eyes from all
directions"; int4 says "scatters off the molecules of air ... travels in shorter,
smaller waves". So the prose changes while staying on topic and on the science —
that is a real distribution shift, not a rounding artefact, which is why this stays
opt-in. `--logits FILE` on `weaver-chat` is how the comparison was made: raw f32
logits for the last prompt position, so two runs can be diffed instead of eyeballed.
That is one prompt at one position. §17.5 runs the same comparison over 200
positions, and the honest range is wider than that single number.

With compute at 53 ms, a perfect cache would put this model at ~19 tok/s on the
card, against the ~14 tok/s floor of the bf16-dense configuration.

### 17.5 Does the 4-bit shift compound over a long generation? (2026-11-09)

`weaver-drift` answers this without loading two checkpoints at once (they cannot
both fit). Run A greedy-decodes N tokens and records the token plus the full
logits behind it; run B makes two passes over that record:

```text
weaver-drift <dense> <container> --save FILE --steps 200      # A: bf16 dense
weaver-drift <dense> <container> --compare FILE --steps 200   # B: WEAVER_DENSE_Q4=1
```

`--compare` first replays A's own tokens (**teacher-forced**: every step sees the
identical context, so the only difference left is precision) and then runs greedy
on its own tokens (**free-running**: what a user sees). EOS is ignored so the
window is a fixed 200 positions.

A control runs first: int4 against an int4 record. It must come out perfect, and
it does — 200/200 argmax, KL ±3e-9, cosine 1.0000, max|d| 0.00. That control was
not academic: the first version of the file format used the tokenizer's table
width (248,070) instead of the head's (248,320), which slid every step by 250
floats and produced a fake 25-nat KL with identical logit maxima. The self-compare
exposed it in one run; a per-step sanity line (`argmax(saved logits) == saved
token`) now refuses to report numbers unless it is 200/200.

Teacher-forced, 200 positions, identical context (`WEAVER_DENSE_Q4=1` vs bf16):

| steps | mean KL | mean cos | top-100 | argmax same | mean max\|d\| | p_B(A's pick) |
|---|---|---|---|---|---|
| 1–50 | 0.216 | 0.970 | 71/100 | 92 % | 5.41 | 0.88 |
| 51–100 | 0.286 | 0.968 | 72/100 | 82 % | 5.45 | 0.78 |
| 101–150 | 0.239 | 0.962 | 67/100 | 90 % | 5.82 | 0.86 |
| 151–200 | 0.202 | 0.964 | 68/100 | 90 % | 5.68 | 0.85 |

KL distribution: **p50 8.5e-3, p90 0.56, p99 2.95, max 4.47, 13/200 steps over
1 nat.** Least-squares slope **-3.5e-5 nats per step, r² 0.00**. So the shift is
stationary: it does not grow with position, it is the same size at token 200 as at
token 2. The mean is carried by a few high-entropy decisions (choosing a heading,
starting a list); ordinary steps sit near zero.

Free-running is where the trajectory gives out: **26/200 tokens identical, first
split at token 26**, and up to the split KL is 0.14 with cosine 0.970 — i.e. the
distributions were already 0.14 nats apart, and once three or four near-ties flip
the two runs are on different sentences. Both continuations stay coherent and cover
the same four components of the cycle; bf16 writes a numbered four-part list, int4
opens with "The Basic Principle" and then "Step 1: The Compressor".

The honest summary of quality: **median 8.5e-3 nats, one position in fifteen above
1 nat, argmax agreeing 82–92 % of the time, 13 % of a 200-token answer shared
verbatim.** The 1.7e-3 KL quoted in §17.4 was one easy prompt at one position and
is the optimistic end of the range, not the typical value.

### 17.6 Why decode sits at 11.5 tok/s and what 20 would cost (2026-11-09)

Chasing a llama.cpp figure (~20 tok/s) needs the budget, so `model.rs` now records
wall time per stage (`STAGE_NS`, printed by `bench_a2` under `WEAVER_PROF=1`).
One 64-step decode, int4 dense, 3,230 slots, 32-token prompt:

| stage | ms/token | what it contains |
|---|---|---|
| wait (pager) | 35–40 | the decode thread blocked on a 1.67 MB blob |
| attn | 20.0 | 10 GQA layers (the other 30 are GatedDeltaNet): 4 q4 GEMVs (~7 ms) + host scores/softmax/AV (~13 ms) |
| mlp | 62.3 | router 5.8, q4 experts 16.7, shared experts 4.0, **wait 35**, SiLU |
| norm | 0.14 | 80 RMSNorms |
| head | 1.8 | final norm + 248k-row lm_head GEMV |
| **device total** | **29.8** | q4_dense 10.75 + q4_expert 16.72 + bf16 2.32 |

`total - wait` is **52 ms = 19.2 tok/s**: the engine's own compute is already at the
number we were chasing. The other 36 ms is read latency, and it is additive, not
overlapped, because a token's 33 misses are spread over 40 layers — roughly one per
layer — so there is nothing to compute while it lands.

That is latency, not bandwidth. `bench_read` on the same container, random order:

| readers | 8 | 16 | 32 |
|---|---|---|---|
| GB/s | 2.21–2.40 | 2.26–2.42 | 2.19–2.29 |

52.6 MB/token at 2.4 GB/s is 22 ms, which would fit inside the 52 ms of compute.
The engine sustains 0.60 GB/s, i.e. ~1.2 ms per miss instead of ~0.7 ms, and
`WEAVER_READERS=16/32` changed end-to-end nothing (10.85 / 10.75 tok/s).

What was ruled out, each measured on this box:

* **Page cache** (`WEAVER_ODIRECT=0`): 0.40 GB/s and slower (7.2 tok/s), unchanged on a
  second pass — the dense half leaves no room for a second expert tier in RAM.
* **Host RAM tier**: `WEAVER_RAM_GIB=4` and `=6` are OOM-killed (exit 137); `auto`
  sizes 917 slots against 1,588 MiB available, converts **zero** requests, and runs
  9.47 tok/s.
* **More slots**: 2 GiB → 74.2 % hits / 6.92 tok/s; 5.03 GiB → 89.7 % / 11.85;
  6 GiB → 89.6 % / 10.37. Hit rate is **saturated**: the misses are long-tail
  routing, not a capacity shortfall, so a smaller blob (3-bit: +33 % slots) buys
  bytes but not hits.
* **Kernel knobs**: `rows8`, split-K and `vec32` were already slower at these shapes
  (§16.2); the grouped path trades launches for a barrier and loses 1 tok/s.

**Host threading was tried and is a wash** (2026-11-09, reverted). Heads and the
router are independent, so both were split across `math::threads()` with
`std::thread::scope`, `nproc` is 16 and the reader pool only owns 8 — and it still
did not pay:

| config | threads 4 | threads 1 |
|---|---|---|
| 32 prompt / 64 steps | 11.43, 10.52 | 10.71 |
| 512 prompt / 32 steps (avg of 2) | 8.03 (compute 69.0) | 7.95 (compute 70.0) |
| 512 prompt / 4 steps | 5.85, 5.37 | 5.28, 5.49 |

Short-prompt decode jitters ±10 % run to run on disk alone (`disk_gbs` 0.58–0.65),
which is wider than the ~4 ms the router could save; at 512 the longer, more
repeatable pair shows compute at 69 vs 70 ms. The host work left after the GEMVs
is small next to the 35–57 ms wait, so there is nothing to win by moving it. Both
edits were removed rather than shipped on one lucky run.

Consequence for 20 tok/s: it needs **two** things, neither of them a knob. The read
latency has to be hidden, which means issuing layer L+k's blob before layer L has
decided its routing — the transition oracle did that at 2 % precision (§16.3) and
lost badly — or fewer bytes per miss (3-bit, ~25 % off the 40 ms), which alone
projects to ~14-15 tok/s. And long context needs attention off the host: at a 512
prompt we are already at **7.96 tok/s / 94.4 MB per token / 81.5 % hits / 57 ms
wait / 69 ms compute**, and the KV scan is O(context) on one thread. At 16k that
scan alone is ~16x the 512 cost, i.e. hundreds of ms per token, so a llama.cpp-class
21-22 tok/s at 16k implies fused attention on the device. Weaver has no such kernel;
this is the one gap on this box that neither a flag nor a thread fixes.

### 17.7 Context management: what the KV cache costs, and one redundant pass removed (2026-11-09)

**The cache, sized honestly.** `full_attention_interval: 4` means every fourth
layer is full attention, so this checkpoint is **10 full-attention + 30
GatedDeltaNet** — the opposite of what "30B-A3B" shorthand suggests, and the count
is visible in a record header: 10 layers with k/v, 30 with only recurrent state.
`n_kv_heads=2`, `head_dim=256`, so k and v are f32 and 4 KiB per layer per token:

| | bytes |
|---|---|
| per layer per token | 4 KiB (2 heads x 256 x 2 x 4 B) |
| per token (10 layers) | **40 KiB** |
| 512 / 2048 / 16k context | 20 MiB / 80 MiB / 640 MiB |
| one conversation's 30 GDN states | **63 MiB**, constant |

Context is therefore not the memory problem on this box: 16k of KV is 640 MiB. The
constant is the surprise — each of the 30 recurrent layers holds conv 24,576 +
state 524,288 f32 (2.1 MiB), so a stored conversation costs 63 MiB before its first
token. Measured against the tier's own records: 516 tokens is 83 MiB, 2048 tokens is
143 MiB, and 63 + 40 KiB/token explains both.

**The scan was reading the cache `group` times.** The GQA loop was per query head:
16 query heads over 2 KV heads, so each position's 512-float key and value were
loaded 8 times per token. At 2048 that is 10 layers x 8 MiB = 640 MiB of KV traffic
per token against 80 MiB of real scan: 87 % of it was redundancy, on a cache that no
longer fits in L3. Restructured to loop over KV heads
with a `[group][len]` score block: each key and value is loaded once per group,
attention is unchanged, and the two per-head passes (`softmax`, then the AV
accumulation in `t` order) keep their summation order. `grouped_kv_sweep_matches_
per_head_attention` recomputes attention one head at a time from the filled cache and
agrees to 1e-6, so this is a reorder, not a new algorithm.

Measured back to back in one session, same container, same cache size:

| config | before | after |
|---|---|---|
| 512 prompt / 32 steps (twice) | 8.01, 8.04 tok/s | 8.64, 8.45 |
| attention @ 512 | 31.7 ms | 27.2 ms |
| 2048 prompt / 8 steps | 5.06 tok/s | 5.32 |
| attention @ 2048 | 61.9 ms | 51.3 ms |
| TTFT @ 2048 | 115.6 s | 104.9 s |

So ~17 % of attention at 2048 was redundant cache reads, and the remaining 51 ms is
the dots and AV themselves — compute, not bytes. That matches §17.6: at this shape
the host attention loops are near one core's issue rate, which is why threading them
was a wash and why longer context needs a different kernel rather than a better loop.
The reorder is kept anyway: it is a free 5 % and it makes KV traffic proportional to
KV heads, which is the part that grows with context.

**What context still costs, measured.** TTFT is quadratic in prompt length and
dominated by expert FLOPs, not by the KV: 2048 rows x 40 layers x 8 experts is
~4.1 TFLOP of int4 work, and the expert path runs one GEMV per row, so the weight
stream repeats per token. Decode also sags with context for a paging reason, not an
attention one: hit rate goes 81.5 % at 512 to **63.2 % at 2048** (187.5 MB/token,
0.99 GB/s), because a longer prompt touches more of the 10,240 experts. Together that
is 8.5 -> 5.3 tok/s.

**Not done, on purpose.** KB format: f32 is 40 KiB/token, and the tier (§17.8)
stores it exactly, one byte for byte. bf16 or q8 would halve or quarter a number that
is already small, while changing numerics on every model and needing a drift run
(§17.5) before it could be judged. The scan is compute-bound at 2048, so there is no
speed argument for it at this context length either.

### 17.8 Tiered KV: conversations in RAM, VRAM and on the SSD (2026-11-09)

**What can be tiered, and what cannot.** Attention reads every position on the host,
every token — 80 MiB of scan at 2048, growing linearly. A window *inside* a live
conversation therefore cannot live on the disk: one token would need the whole thing
back. What can move is a conversation nobody is decoding. So the unit of tiering is
the conversation, not the message, and a request to tier at message granularity is
a request for device attention, which Weaver does not have.

* **RAM** — hot. Attention reads it directly; taking a record out hands back the
  `KvCache` itself, with no copy and no decode.
* **VRAM** — warm. Whole exact blobs parked with `wg_alloc` + `wg_copy_in` and
  brought back with a new `wg_copy_out`. Deliberately not attention-resident:
  putting a live cache in VRAM would add a host round trip per token, because the
  scan is on the CPU.
* **SSD** — cold. One file per record in the same byte format, scanned on `open`, so
  past conversations survive a restart. LRU demotion runs RAM -> VRAM -> disk.

**A record is only worth promoting if the prefill can be skipped.** It carries its
token ids and a config shape hash, and `gen::resume_prefix` requires the new prompt
to *extend* them, otherwise the cache is reset. That rule is not conservatism: the 30
GatedDeltaNet layers hold a rolling recurrent state with no history, so the only
position a stored cache can resume from is the one it was written at. A prompt equal
to the record has no token left to forward and no stored logits, so it takes the full
prefill rather than a duplicated last position.

**Measured, same container and cache, `auto` slots.**

| 2048-token turn | TTFT | experts read | record |
|---|---|---|---|
| cold | 100,013 ms | 8,350 | — |
| stored to SSD | — | — | 143 MiB |
| next turn, 2060 tokens (8 new) | **1,455 ms** | 1,457 | promoted in 58 ms |

That is **69x** off time-to-first-token; 58 ms of the 1.46 s is the disk read
(147 MB, ~2.5 GB/s) and the rest is the 8 new tokens. It pays for itself on the first
revisit. A short conversation pays the 63 MiB of GDN state on every store and every
promotion regardless of its length, which is exactly the case the RAM tier exists
for.

**At 16k, end to end.** Built one turn at a time, each turn resuming the previous
record and prefilling only its 1024-2048 new tokens, so the sum of the turns is the
prefill a cold 16k does anyway — identical scan work, only the per-process expert
re-reads are extra.

| prompt tokens | turn TTFT | record | promote | RSS freed on park |
|---|---|---|---|---|
| 6144 | 219 s | 303 MiB | 101 ms | 432 MiB |
| 8192 | 282 s | 383 MiB | 130 ms | 588 MiB |
| 12288 | 215 s | 543 MiB | 272 ms | 548 MiB |
| 16384 | 225 s | 703 MiB | 253 ms | 708 MiB |
| **16392 (8 new)** | **2.29 s** | 703 MiB | 274 ms | 700 MiB |

* Building 16k cost **2122 s of prefill (35.4 min)** over 11 turns. A single cold
  16k prefill was not run; it is the same scan work and would take about as long, so
  the measured claim is "35 min to build, **2.29 s to resume**" — about 900x off the
  next turn's first token.
* The 2.29 s is 274 ms of disk (703 MiB at ~2.6 GB/s) plus 2.0 s for the 7 new
  tokens at 16,384 of context (~288 ms/token). **The tier removes the prefill, not
  the O(context) scan**: a 16k turn still pays ~290 ms per token however it started.
* 703 MiB is 640 MiB of KV (40 KiB x 16,385) + 62.8 MiB of GDN state, to the byte
  (737,388,164 B for the final 16,393-token file). Peak RSS was 5.9 GiB of 15.7 GiB,
  and parking hands 700-708 MiB back to the OS, so the record is the only copy that
  survives.
* The default 3 GiB RAM tier holds four 16k conversations (2.8 GiB). The §17.7 fear
  that 16k would crowd out the expert cache was wrong by 3x; at 16k the real budget
  pressure is the eight-record cap on disk (5.6 GiB), not RAM.

The VRAM tier roundtrips exactly on this device (unit test, not skipped: 83 MiB for a
516-token record), but a VRAM entry dies with the process and `open` only scans the
disk, so the *persistent* tier is SSD. RAM and VRAM are what a serving loop uses:
RAM is zero-copy, VRAM saves the disk on a demote-then-promote.

**Parity, and a scare worth recording.** Resumed vs full prefill at 2060: mean
|delta| 1.3e-4, max 1.4e-3, cosine 0.999999999, same argmax. That looked like a KV
bug. Two identical full prefills already differ by mean 1.1e-6, so the gap was
chased properly: forcing *both* paths to one row per forward
(`WEAVER_A2_STEPWISE=1`, 128 -> 136 tokens) gives resumed vs full **mean 7.7e-7,
max 5.2e-6** — run-to-run noise. The difference is the expert kernel shape (8 rows
and 2060 rows take different int4 accumulation orders). The KV and the GDN state
resume exactly; the batching does not.

**Costs.** Promotion copies the whole record, 63 MiB of which is length-independent
state. In the SSD tier `put` re-serializes on every turn (143 MiB written per turn at
2048); the RAM tier does not, which is the other reason a serving loop wants it.

### 17.9 Prefill: the scan across cores (2026-11-10)

**The scan was the prefill.** A prefill turn is N rows through 40 layers, and the 10
full-attention layers make it O(N x context), so §17.8's "35 min to build 16k" was
mostly a statement about one host thread: after threading, the attention stage is
74% of a turn at 16k, and it was ~91% of the 260 s turn before.

**What changed.** `attn::scan_row` is now the single body of the GQA scan, and the
rows go out to `std::thread::scope` as contiguous ranges of `out`. Two properties keep
this honest: a row reads only keys at or before its own position and writes only its
own slice, and there is exactly one copy of the arithmetic, so a threaded run is
bit-identical to a sequential one (`threaded_scan_is_bit_identical_to_sequential`,
2048 rows). Ranges are balanced on `sum(len)` — equal row counts would give the first
thread a third of the last one's work — and the split is skipped below 2^19 query-key
pairs, which is why decode (16k pairs per layer) stays sequential and 16k decode is
still ~290 ms/token.

| measured on this box | serial | threaded | |
|---|---|---|---|
| 2048-token cold prefill | 110.0 s | 86.6 s | 1.27x |
| 4096-token cold prefill | 268.1 s | 181.8 s | 1.47x |
| 1,015 new tokens over a 16,393-token record | 260.1 s | **85.9 s** | **3.03x** |
| rebuild 16k, same ladder as §17.8 | 2122 s | **999 s (16.6 min)** | 2.1x |

* At 16k a turn is 63.2 s of scan (73.6%), 22.5 s of MLP (26.1%), 0.19 s of norms,
  and the rest embed and head. The scan is where the time still is, not paging.
* Thread sweep at 2048: 1/4/8/16 threads gave 113.0/95.3/93.4/91.5 s. The flat tail is
  why "all cores" is the default and why more of them would not buy much: at
  46 GFLOP/s aggregate the scan runs at ~12% of this chip's AVX2 peak, so the next
  factor has to come from the inner loop (a wider `acc[d] += w * vt[d]`), not from
  more threads.
* Whole-model parity, 2048 cold, 1 thread against 16: max |delta| 6.6e-6, same argmax.
  Two runs at the *same* thread count differ by 5.7e-6 with only 24,298 of 248,320
  values identical, so that residual is the int4 device path's run-to-run noise
  (§17.8) and not the scan. The scan's own test is exact.
* The rebuild's cold 6144 turn came out 289 s against 219 s serial, with 9184 unique
  expert reads against 7130 — a routing cascade off that same ~1e-6 noise, not a
  slower scan: every other turn in that process was 2.4-3.0x faster. It makes the
  16.6 min total conservative rather than flattering.


### 17.10 Decode attention on the device: 5.3x at 18k (2026-11-10)

**The gap.** §17.9 closed prefill's scan and left the one stated miss: a decode row is
O(context) on one thread, ~290 ms/token at 16k, and it was ~85 % of the token. Threading
cannot help — a decode is one row. The work is 640 MiB of KV against a card that moves
it in milliseconds, so the fix is the one §17.9 named: attention on the device.

**What is built.** `wg_attn_decode` in `bench/weaver_gpu.cu` plus `gpu::attn_decode`:
the query row and the result cross the bus, the KV stays in VRAM. Each full-attention
layer gets a device mirror of its cache, keyed by the address of the layer's `q` weight
and by a per-layer **epoch** that `KvCache::new`/`reset` bump — a promoted record can be
a different conversation of exactly the same length, so length cannot invalidate it, and
the mirror appends only when the epoch matches. `attn::ATTN_GPU_MIN = 512` is where the
device path takes over; below it a launch and two copies cost more than the scan, and
A2's decode (64-token prompt, 128 steps) stays under it, so that gate's numbers are
untouched by design.

**Two shapes that failed, in order.**

| shape | 18k decode attention | why |
|---|---|---|
| one warp per head, whole scan per warp | 284 ms | 16 warps on 24 SMs, and the loop is a dependency chain: load, shuffle-reduce, exponent, next. Nothing hides the latency; it was *slower* than the host scan. |
| + split into (head, chunk) blocks | 63 ms | latency chain broken; 8 query heads sharing a KV head now each re-read the same K/V from DRAM |
| + one block per (KV head, chunk), 8 warps | 61 ms | reads shared inside a block, but it was never bandwidth-bound — this bought 2 ms, so the redundant-read theory was wrong |
| + chunk 1024 / 512 | 1.71 / **0.76 ms per layer** | the real constraint was parallelism: 20 blocks at 2048 tokens per chunk, 72 at 512 |

Chunk sweep at 18,442 tokens, steady state (call 4 of 5), parity against `scan_row` at
that length 1.2e-8 for all three: 2048 -> 2.52 ms, 1024 -> 1.71 ms, 512 -> 0.76 ms.

**Measured, alternating legs in one session, same binary, 8 steps each, 4.0 GiB cache.**

| leg | attention ms/token | decode tok/s |
|---|---|---|
| host (`WEAVER_ATTN_GPU=0`) | 280.9 | 2.50 |
| device | 53.0 | 5.93 |
| host again | 279.0 | 2.51 |
| device again | 53.2 | 4.06 (MLP spike 190 ms, not attention) |

**VRAM is the catch, and it is visible.** The mirror is 850 MiB at 18.4k (10 layers x
2 x 18,442 x 256 x 4 B, +1/8 headroom). The expert cache's `auto` sizing takes
`free - 256 MiB`, which on an idle card leaves ~500 MiB — not enough — so the first
attempt allocated for two layers and fell back to the host scan for the rest while
looking, from the numbers alone, like the kernel did nothing. It now prints one line
when the mirror cannot fit; the measurement above used an explicit cache size (4.0 GiB)
to leave room. Deciding how much VRAM conversations may claim is a policy question this
change does not answer, and `WEAVER_ATTN_GPU=0` is the way back.

**Not fixed by this.** Prefill's scan, which is still 63 s of a 16k turn, and the GDN
state path (unrelated). Quality is untouched: the device path computes the same softmax
in a different order, 1.2e-8 against the host at full length.
