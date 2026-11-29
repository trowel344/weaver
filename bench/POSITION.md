# Where Weaver stands, and what "best" would mean

A strategic read of the project as of 2026-11-11, written down so the next decisions
have a shared reference. Every number here is measured on this box; the commands are
in `bench/QUALITY.md` and `DESIGN.md`.

---

## The niche, stated honestly

Weaver does one thing: **run a Mixture-of-Experts model that does not fit in this
box's RAM or VRAM, at a speed worth using.**

That is a real niche, and it is not the niche llama.cpp or vLLM are trying to win. Both
of those assume the model fits — in VRAM for vLLM, or in RAM for llama.cpp with a GPU
layer split. A 4-bit 30B-class MoE is ~17 GB of expert weights against 8 GiB of VRAM
and 15 GiB of RAM. Neither tool's model of the world covers that.

The competitors in the *adjacent* niches are worth naming anyway, because they set
the bar for what "good" means:

| tool | what it does | how it relates |
|---|---|---|
| llama.cpp | GGUF, mmap, partial GPU offload | The closest cousin. It can run the 30B from disk, but through the page cache, which `DESIGN.md` §10.1 measures at **≤0.063 GB/s** for cold 4 KiB faults against the drive's 3.2 GB/s. Weaver's `O_DIRECT` container with a hot-set cache is the whole point of the difference. |
| vLLM | continuous batching, paged attention, tensor parallel | A server. It needs the weights resident. It is not competing for "does not fit". |
| ExLlamaV2 | very fast exllama kernels, VRAM-resident | Also assumes residency. Its kernels are a benchmark for what a 24-SM card can do when nothing is blocking on I/O. |
| GPTQ / AWQ | the quantization methods | Not competitors but the *quality bar*, and Weaver's dense half is now inside it (+6.7% against +8%, Gate C). |

**So the honest answer to "what does best-in-class mean here" is: beat llama.cpp on
the same model, the same box, and the same disk.** That is a claim that can be
measured, and it is not currently measured by anything in this repository.

---

## The scoreboard

| gate | result | |
|---|---|---|
| A1 — beat torch bf16 on models that fit | **PASS** | 2.36× / 1.26× |
| B — agree with HF on 8 families | **PASS** | 126 tests, ~3e-7 on fixtures |
| C — quality within the perplexity bar | **FAIL** | +33% against a +8% bar |
| A2 — 30B MoE from disk | **PASS** | 14.4 tok/s at 93.5% disk-free |
| V3-A — 35B hybrid | **PASS** | 15.0 tok/s at 94.1% disk-free |

Speed is genuinely good: **14.4 tok/s on a 30B MoE read from an NVMe drive on a
laptop GPU**, at 93.5% of expert requests served without touching the drive.

The 30B token budget, from `WEAVER_PROF=1`:

```
attn   11.5 ms
mlp    56.9 ms   (of which ~34 ms is blocked on the drive)
head    0.9 ms
norm    0.2 ms
----------------
total  69.5 ms  ->  14.4 tok/s
```

**Half the token is still the drive.** 59.6 MB/token from disk, at 0.90 GB/s
effective. The drive itself does 2.2-2.4 GB/s on random 2 MiB reads with 8 readers.
So the read path is running at **~40% of the device's own rate**, and that gap is
worth roughly 20 ms/token — about 40% more speed, for free, if it can be closed.

---

## What is actually left, in leverage order

### 1. The read path is at 40% of the drive's rate (P2-3's real content)

`DESIGN.md` §17.6 measured this: 8 readers give 2.21-2.40 GB/s on random 2 MiB
reads, and the engine sustains 0.90 GB/s. The reason is not the drive and not the
thread count (16 and 32 readers changed nothing) — it is that **a decode keeps only
~1 blob in flight**, because the routing for layer L+1 does not exist until layer L
finishes.

Two ways out, and the second is the interesting one:

- **Fewer bytes.** A 2-bit cold tier halves the bytes and doubles the effective
  bandwidth. `DESIGN.md` §10.3 ranks this above every I/O trick combined. It is a
  format project *and* a quality project, which is why Gate C now exists.
- **More in flight.** Overlap across layers. This needs the routing for layer L+1
  before layer L finishes, which is exactly what the transition oracle (V2-B) tried
  and failed at 2% precision.

### 2. The dense half and the quality band (P2-1)

It was measured, with a cause: +33% perplexity against a +8% bar, because the dense
quantizer was round-to-nearest while the bar is set by GPTQ at +5.3%. The solver plus
a finer group and more calibration windows now lands at +6.7%, inside the bar
(`bench/QUALITY.md`).

There is a shortcut here that the measurements just revealed, and it changes the cost
of P2-1 substantially:

**The 30B checkpoint is already GPTQ.** Its `config.json` says
`quant_method: gptq, bits: 4, group_size: 128, sym: true`. And the dense tensors in
`target/qwen30b/dense/` are *already* multiples of a GPTQ scale — 31 of 40 sampled
groups of 128 are exactly `(nibble-8) * scale` for a single scale, which is what
GPTQ-dequantized weights look like and what plain bf16 weights do not.

So for a GPTQ source checkpoint, the dense half is **not** being re-quantized from
scratch — `pack_q4` dequantized GPTQ weights to f32 and then the engine re-quantized
those to 4 bits with round-to-nearest. The GPTQ rounding was paid for once and then
thrown away and replaced with a worse one.

The fix for the GPTQ case is therefore much cheaper than a calibration pass: **keep
the GPTQ payload for the dense half instead of dequantizing it**, the same trick
`gptq::repack` already does for the experts. The 35B is the harder case — it is a
bf16 checkpoint with no quantization at all, so its dense half genuinely needs a
calibration pass to reach the band.

### 3. The thing nobody has built here yet: M7

`DESIGN.md` §5 M7 is the one mechanism in the design that is still entirely
unbuilt, and it is the one that is *specifically* about the situation Weaver exists
for:

> A small resident draft model proposes k tokens; verifying k tokens in one forward
> pass loads each needed expert **once for k tokens** instead of once per token.
> Under memory pressure speculation lowers bytes/token even though it raises
> FLOPs/token.

On this box that is not a latency trick, it is a **bytes/token** trick — and bytes
per token is the entire cost, because half the token is the drive. If k=4 acceptance
were decent, 59.6 MB/token becomes ~15-20 MB/token, and the read wait collapses.
This is the single largest untapped lever in the project, and it is the one that
turns "we can run this model" into "we can run this model *well*".

It also needs a draft model. The smallest useful one is ~0.5 B params, which at 4 bits
is ~300 MB — it fits in VRAM beside the expert cache, and `Qwen2.5-0.5B` is already
on this disk.

### 4. Long context is prefill-bound, not decode-bound (P2-4)

Decode at 18k is 53 ms/token and closed on 2026-11-10. What remains is the **prefill
scan**: 63 s of a 16k turn, running at ~12% of this chip's AVX2 peak. The next factor
is the inner loop (`acc[d] += w * vt[d]`), not more threads — the thread sweep is flat
from 4 to 16.

### 5. The 16B target has never been run (P2-8)

Blocked on a checkpoint that is not on this disk, and the disk is at **99% full with
12 GB free**. The 67 GB of raw `ornith35b` shards are the *source* for re-packing; the
9.2 GB `dense/` + 16 GB `experts.q4` are what the gates read. So there is a disk
decision here that has not been made.

---

## What is missing that nobody has said out loud

- **No head-to-head against llama.cpp.** Every "we are fast" claim in this repository
  is against *torch on models that fit*, or against a *previous version of Weaver*.
  The competitor that runs the same 30B from the same disk on the same box has never
  been run. This is the measurement that would turn the project from "good" into
  "best in the biz", and it needs the disk space.
- **No model served for a real workload.** Everything measured is synthetic prompts
  and teacher-forced token streams. `weaver-chat` produces coherent English, but
  there is no sustained-use measurement — tokens per minute over a long session, on a
  real task.
- **The batch dimension is 1.** Not a bug — a deliberate cut — but it is the axis
  every serving engine competes on, and a single-user tool on a laptop is a
  legitimate reason to stay there.
- **No prompt cache across conversations.** The tiered KV is per-conversation and
  survives restarts, but two different conversations about the same document each
  pay full prefill. A shared prefix cache is a normal thing for a serving engine to
  have.

---

## The order I would take them in

1. **Keep the dense half inside the band (P2-1).** The solve passes at +6.7% on the
   fixture with 0.12 points of margin; a broader calibration corpus is the next
   quality lever rather than a fix. For a GPTQ checkpoint the payload is recovered,
   not re-solved.
2. **Measure against llama.cpp.** Without it, "best in the biz" is an assertion.
3. **M7, speculative decode as expert amortization.** The biggest untapped lever,
   and the one that is uniquely about this problem.
4. **The 2-bit cold tier (P2-3)**, once Gate C can measure its quality.
5. **The prefill inner loop (P2-4)**, and the 16B target (P2-8) when there is disk.

The first two are prerequisites for the third being worth doing well, and the first
is a prerequisite for shipping anything at 4 bits.
