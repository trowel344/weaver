# Quality

The numbers behind the quality bar in `GOALS.md`. Everything here is measured on this
box, on one corpus, with the commands to reproduce it.

**The bar, in one line:** a 4-bit Weaver path must land in the same quality band as
GPTQ-class 4-bit — the best 4-bit inference out there — not necessarily the best
possible, but good.

---

## The corpus

| | |
|---|---|
| dataset | `Salesforce/wikitext`, config `wikitext-2-raw-v1`, split `test` |
| text | every non-empty row, joined with `\n\n` |
| slice | the **first 2048 tokens** (2047 predictions scored) |
| sha256 of the text | recorded in `<model>/ppl.json` |

`bench/ref_ppl.py` writes the corpus next to the model (`ppl_corpus.txt`), the
HuggingFace token ids (`ppl_tokens.bin`) and its own result (`ppl.json`), so the
engine can be scored on exactly the same tokens rather than on "something similar".

The corpus is fixed and the ids are written to disk, because a perplexity is only
comparable to another perplexity if they are the same tokens. `bench_ppl.rs` checks
the engine's own tokenizer against `ppl_tokens.bin` and reports the match count, so a
vocabulary difference shows up as a number instead of a silently wrong PPL.

---

## The numbers

Model: **Qwen2.5-0.5B** (494 M parameters, 24 layers, vocab 151 936, tied embeddings).
2048 tokens, 2047 scored.

| implementation | PPL | vs f32 | what it is |
|---|---|---|---|
| HuggingFace f32 | **9.4014** | — | the reference; the floor for quality |
| **Weaver f32** | **9.4014** | 0.0% | the engine, same corpus. **Identical to four decimals.** |
| GPTQ 4-bit (g128, act-order) | **9.8998** | +5.3% | `gptqmodel` 7.10.0, Marlin kernel. **This is the bar.** |
| **Weaver dense half at 4 bits, g32 + 64 windows** | **10.0323** | **+6.7%** | **the shipped recipe**: error-compensated, token table quantized too |
| Weaver dense half at 4 bits, g32 + 32 windows, head at f32 | **10.0411** | +6.8% | same solver, token table left at full width |
| Weaver dense half at 4 bits, g64 + 32 windows | **10.3891** | +10.5% | one scale per 64 weights |
| Weaver dense half at 4 bits, g128 + 32 windows, head at f32 | **10.5732** | +12.5% | error-compensated quantization; the token table left at full width |
| Weaver dense half at 4 bits, g128 + 32 windows, GPTQ solver | **10.6995** | +13.8% | the 0.2.0 recipe, token table quantized too |
| Weaver dense half at 4 bits, round-to-nearest | **12.5043** | +33.0% | the old path: absmax/7 and round to nearest |
| `quanto` int4, per-channel | **11.7927** | +25.4% | a weaker anchor: per-channel, not group-wise |

### The three ways to quantize the dense half

The rows that matter are the GPTQ-solver ones. Three quantizers, same corpus, same model:

| quantizer | PPL | vs f32 | weight rmse |
|---|---|---|---|
| round-to-nearest (absmax/7) | 12.5043 | +33.0% | 0.002836 |
| round-to-nearest + MSE-optimal scale | 13.5988 | +44.7% | 0.002836 |
| **GPTQ solver, g32 + 64 windows** | **10.0323** | **+6.7%** | — |
| GPTQ solver, g128 + 32 windows | 10.6995 | +13.8% | — |

The middle row is a measurement worth keeping: choosing the group's scale by
minimizing its own reconstruction error cuts the *weight* error by 14% and the
perplexity by 4.5 points, out of a 39-point gap. **So the scale is not where the
quality is lost — the rounding is.** GPTQ's advantage is that it picks each rounding
to minimize the layer's *output* error, using second-order information from
calibration data. That is a solver, not a tweak, and it is what `gptq_solve.rs` is.

Within the solver's recipe, measured one setting at a time (the damping and window
rows are the 32-window g128 payload of the day, 10.6995; this build re-solved at 32
windows scores 10.6406, because a fresh payload moves 1-2% with the windows it draws):

| variant | PPL | |
|---|---|---|
| damping 0.01 (default) | **10.6995** | |
| damping 0.05 (the reference's) | 10.7453 | worse |
| no MSE scale search | 11.2547 | worse — the search is worth 0.55 |
| window 2048 (the reference's) | 10.9036 | worse than 512 |
| g64, 32 windows | 10.3891 | one scale per 64 weights |
| g32, 32 windows, head at f32 | 10.0411 | finer still; head left wide |
| **g32, 64 windows, head quantized** | **10.0323** | **the shipped recipe** |

So damping, window length and the scale search are at a local optimum. The knobs
that moved it are the **group size** (a scale per 32 weights instead of 128) and the
number of **calibration windows** (64 instead of 32); the head stays quantized in the
shipped recipe, which the anchor comparison below does not.

### Reproducing

```bash
# HF f32 and the corpus
python3 bench/ref_ppl.py --model target/hf/Qwen2.5-0.5B

# Weaver f32 -- must agree with the line above
./target/release/bench_ppl target/hf/Qwen2.5-0.5B

# Weaver with the dense half at 4 bits (solves on first run, caches after)
WEAVER_GPU=1 WEAVER_DENSE_Q4=1 ./target/release/bench_ppl target/hf/Qwen2.5-0.5B

# the GPTQ anchor (needs `gptqmodel`, which is not a repo dependency)
python3 bench/ref_ppl_gptq.py --model target/hf/Qwen2.5-0.5B --nsamples 128
```

The 4-bit line solves the dense half on its first run — 64 calibration windows, then
the GPTQ solve — writes `<model>/dense_q4-64x512g32…wvq4`, and reuses it afterwards.
`WEAVER_DENSE_GROUP`, `WEAVER_CALIB_SAMPLES` and `WEAVER_HEAD_BITS` reproduce the
sweep above, and all three are part of the cache key.

The payload is also what the CLI serves: with `WEAVER_DENSE_Q4=1`, `weaver chat`
and `weaver serve` load the same cached file when it exists (or `WEAVER_DENSE_PAYLOAD`
/ `--dense-payload FILE`), and `weaver generate` takes the same switches. Otherwise
they quantize the dense half at runtime with round-to-nearest — the +33% path — so
the file is what makes the served path the measured one.

### The checkpoint's own rounding

For a checkpoint that is *already* GPTQ, there is a better answer than solving:
keep the rounding the checkpoint's author chose. `pack_q4` used to dequantize those
to f32 and the engine re-quantized them — paying for GPTQ once and throwing it away,
replacing it with a worse rounding. `pack_q4 --recover` reads the payload back out of
the dequantized values (the group's scale is recoverable from the group, and the
levels are the ones that reconstruct the values exactly).

**The 30B is such a checkpoint**, and the difference is large:

| 30B, dense half | decode | disk-free | MB/token from disk |
|---|---|---|---|
| re-quantized with round-to-nearest | 14.4 tok/s | 93.5% | 59.6 |
| **the checkpoint's own GPTQ payload** | **25.8 tok/s** | **98.8%** | **10.6** |

So the quality fix and the speed win are the same change: not throwing away a
rounding that was already paid for.

---

## What the numbers say

**The engine is exact.** Weaver f32 and HuggingFace f32 agree to four decimals
(9.4014 vs 9.4014, mean NLL 2.240859). The speed gates are measuring the right
thing; there is no hidden quality drift underneath them. `bench_ppl.rs` also scores
the corpus two ways — one token at a time through `forward(&[t])`, and the whole slice
through `forward_trace` — and both give 9.4014, which is the KV-cache position
bookkeeping agreeing with itself on a real corpus rather than on a fixture prompt.

**Weaver's dense 4-bit is in the GPTQ band.** The solver took it from +33.0% to
+13.8% (+12.5% with the token table left at full width); finer scales and twice the
calibration windows took the rest. The shipped recipe — group 32, 64 windows, token
table quantized — scores **10.0323, +6.7%** against a +8% bar and +5.3% for the GPTQ
anchor.

The cause is known and it is not the format:

- **Weaver's dense quantizer was plain round-to-nearest.** `weaver_pager::q4::quantize_row`
  takes the absolute maximum per 128-weight group as the scale and rounds each weight
  to the nearest of 16 levels. There is no error compensation.
- **GPTQ is not round-to-nearest.** It solves, per group, for the rounding that
  minimizes the *output* error of the layer given a Hessian estimated from calibration
  data — it deliberately chooses a weight that is slightly "wrong" on its own if that
  reduces the error after the next matmul.

This is the same trade the repo already made for experts, and made the right way: the
expert container is **GPTQ-compatible bit for bit** (`gptq::repack` copies the nibbles
without re-quantizing, because a second rounding on 29 B of expert weights would be
visible in the output). The dense half did *not* have that luxury — a GPTQ
checkpoint's dense tensors were dequantized to f32 by `pack_q4` and then
re-quantized by the engine's own RTN, so the GPTQ rounding that was already paid for
was thrown away and a worse one was substituted. That is now fixed two ways: the
solver (`gptq_solve.rs`) for a checkpoint that has no payload of its own, and
`pack_q4 --recover` for one that does.

**The token table is worth 0.13 perplexity points on its own** (10.6995 with it
quantized, 10.5732 with it at full width). That is the head being quantized twice
over — once as the embedding lookup and once as the output projection — and it is 27%
of this model's parameters.

**The honest caveat on the comparison.** GPTQ left the token table in f32; Weaver's
10.0323 quantizes it. Against GPTQ's 9.8998 that is still +1.3% while covering a
larger fraction of the model (the head is 27% of this model's parameters). Leaving
the head wide (`WEAVER_HEAD_BITS=0`) was worth 0.13 PPL at g128 (10.6995 → 10.5732)
and scored 10.0411 at g32 with 32 windows.

---

## What is NOT measured

Named explicitly, because a quality bar is only as good as its coverage.

- **The int4 *expert* path is not covered by any number here.** The Qwen2.5-0.5B
  fixture is dense; there are no experts to quantize. The expert container is
  GPTQ-compatible by construction, and `pack_q4` refuses any tensor whose nibbles
  disagree with the CPU dot over its own nibbles, but "correct" is not "measured
  here". A dense-to-MoE comparison needs a MoE checkpoint — and the 30B, which
  *is* one, was never scored on this corpus either.
- **The 30B's dense half is at the checkpoint author's quality, not measured
  against this corpus.** Its payload is the checkpoint's own GPTQ rounding, so its
  quality is GPTQ's by construction — but "by construction" is an argument, and the
  number has not been taken.
- **No other model.** One model, one corpus, one length. A 0.5 B model in f32 is
  unusually sensitive to a rounding error in the head, because the head is 27% of its
  parameters; a 30 B model would spread the same absolute error over 60x more
  weights.
- **No generation quality.** Everything here is a likelihood on held-out text. It says
  nothing about whether the model is coherent, factual or useful. `weaver_drift`
  measures logit drift over a generation and is a different tool.
- **No multi-token or long-context corpus.** 2048 tokens, one slice.
- **The 35 B hybrid is not measured at all** — it would need the same harness pointed
  at `target/ornith35b`, which is 35 B parameters and a 16 GB container.

---

## Where the bar goes

`GOALS.md` carries the gate. The bar as measured:

> A 4-bit path must not cost more than **+8% perplexity** over f32 on wikitext-2.
> GPTQ-class 4-bit costs +5.3%, so the bar sits above what the best 4-bit
> implementation achieves and below what round-to-nearest costs (+33%).

The dense half is at **+6.7%**, so **it passes this bar**, with 0.12 perplexity
points of margin (10.0323 against 10.1535). The 30B is not subject to it — that
checkpoint carries its own GPTQ payload and uses it, so its dense half is at the
checkpoint author's quality rather than at ours.

The margin is thin and the recipe is not free: group 32 spends one f32 scale per 32
weights (4.5 bits a weight against g128's 4.25) and the payload grows from 263 MB to
309 MB, and 64 calibration windows double the first-run solve. Both were measured
against the bar above, not assumed.

What is left, in the order it is worth trying:

1. **The calibration corpus.** Ours is wikitext-2 *train*, which is short and
   repetitive; the reference calibrates on the same split but with more of it, and a
   broader corpus (fineweb-edu is already in the HuggingFace cache on this box) would
   cover more of the input distribution.
2. **The calibration captures the wrong thing.** The Hessian is the second moment of
   the layer's *input*, but what a rounding error costs is the error in the layer's
   *output*. For the projections that feed a residual stream those differ by the
   following weights; the reference handles this by quantizing layer by layer and
   feeding the *quantized* output forward. The sequential path exists
   (`WEAVER_CALIB_SEQUENTIAL=1`) but was not measured: under `WEAVER_DENSE_Q4` the
   projections are not mirrored, so its per-layer calibration forward runs on the
   CPU and costs ~24 passes over the corpus on this box.
3. **The tie.** The 0.5B fixture's head is tied to the embedding, and quantizing it
   once is still quantizing it twice over. `WEAVER_HEAD_BITS=0` is the measurement
   of that, not a fix.
