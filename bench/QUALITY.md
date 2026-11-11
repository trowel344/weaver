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
| Weaver dense half at 4 bits, head at f32 | **11.8472** | +26.0% | RTN quantization, token table left at full width |
| Weaver dense half at 4 bits (default) | **12.5043** | +33.0% | RTN quantization, token table quantized too |
| `quanto` int4, per-channel | **11.7927** | +25.4% | a weaker anchor: per-channel, not group-wise |

### Reproducing

```bash
# HF f32 and the corpus
python3 bench/ref_ppl.py --model target/hf/Qwen2.5-0.5B

# Weaver f32 -- must agree with the line above
./target/release/bench_ppl target/hf/Qwen2.5-0.5B

# Weaver with the dense half at 4 bits
WEAVER_GPU=1 WEAVER_DENSE_Q4=1 ./target/release/bench_ppl target/hf/Qwen2.5-0.5B

# the GPTQ anchor (needs `gptqmodel`, which is not a repo dependency)
python3 bench/ref_ppl_gptq.py --model target/hf/Qwen2.5-0.5B --nsamples 128
```

---

## What the numbers say

**The engine is exact.** Weaver f32 and HuggingFace f32 agree to four decimals
(9.4014 vs 9.4014, mean NLL 2.240859). The speed gates are measuring the right
thing; there is no hidden quality drift underneath them. `bench_ppl.rs` also scores
the corpus two ways — one token at a time through `forward(&[t])`, and the whole slice
through `forward_trace` — and both give 9.4014, which is the KV-cache position
bookkeeping agreeing with itself on a real corpus rather than on a fixture prompt.

**Weaver's dense 4-bit is not in the GPTQ band, and it is not close.** 12.5043 against
9.8998 is a gap of 2.6 perplexity points, or 26% over f32 where GPTQ pays 5.3%. That
is a factor of five in the quality cost.

The cause is known and it is not the format:

- **Weaver's dense quantizer is plain round-to-nearest.** `weaver_pager::q4::quantize_row`
  takes the absolute maximum per 128-weight group as the scale and rounds each weight
  to the nearest of 16 levels. There is no error compensation.
- **GPTQ is not round-to-nearest.** It solves, per group, for the rounding that
  minimizes the *output* error of the layer given a Hessian estimated from calibration
  data — it deliberately chooses a weight that is slightly "wrong" on its own if that
  reduces the error after the next matmul. That is the whole difference between 12.50
  and 9.90, and it costs a calibration pass.

This is the same trade the repo already made for experts, and made the right way: the
expert container is **GPTQ-compatible bit for bit** (`gptq::repack` copies the nibbles
without re-quantizing, because a second rounding on 29 B of expert weights would be
visible in the output). The dense half does *not* have that luxury — a GPTQ
checkpoint's dense tensors are dequantized to f32 by `pack_q4` and then re-quantized
by the engine's own RTN, so the GPTQ rounding that was already paid for is thrown
away and a worse one is substituted.

**The token table is worth 0.66 perplexity points on its own.** Leaving the tied
embedding at full width (`WEAVER_HEAD_BITS=0`) moves the dense half from 12.5043 to
11.8472. That is the head being quantized twice over — once as the embedding lookup
and once as the output projection — and it is 27% of this model's parameters.

**The honest caveat on the comparison.** GPTQ left the token table in f32, so the
9.8998 anchor covers a smaller fraction of the model than Weaver's 12.5043 does. The
head-on comparison is the second Weaver row (11.8472, head at f32) against GPTQ
(9.8998, head at f32): still 1.95 points apart, all of it attributable to RTN versus
error compensation.

---

## What is NOT measured

Named explicitly, because a quality bar is only as good as its coverage.

- **The int4 *expert* path is not covered by any number here.** The Qwen2.5-0.5B
  fixture is dense; there are no experts to quantize. The expert container is
  GPTQ-compatible by construction, and `pack_q4` refuses any tensor whose nibbles
  disagree with the CPU dot over its own nibbles, but "correct" is not "measured
  here". A dense-to-MoE comparison needs a MoE checkpoint.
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
> implementation achieves and below what round-to-nearest costs (+26%).

Weaver's dense half is currently at +26%, so **it fails this bar today**, and the
fix is known: quantize the dense half the way the experts are quantized — with error
compensation, not round-to-nearest. `pack_q4` already has a lossless GPTQ path for
experts; the dense half needs the same treatment, which is a calibration pass in the
packer rather than a change to the container format.
