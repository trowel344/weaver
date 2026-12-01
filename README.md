# Weaver

An inference engine for Mixture-of-Experts models that do not fit in this machine's RAM
or VRAM, aimed at one box: an RTX 4060 Laptop (8 GiB), 15 GiB of DDR4, an NVMe drive,
and a Linux/CUDA toolchain.

The problem it exists to solve: a 4-bit 30B-class MoE is ~15 GB of expert weights
against 8 GiB of VRAM and 15 GiB of RAM. Weaver keeps the *hot set* of experts in
VRAM and streams the rest off the drive, then hides the streaming behind the compute.
A 35B hybrid (34.7 B parameters) decodes here at ~26 tok/s on a short prompt and
16-19.5 tok/s with 100k tokens of real text in context; the 30B Qwen3 MoE at ~48 tok/s,
cold, from disk.

It is not portable, and it is not a serving stack: one box, one conversation at a time.
The engine emits tokens, and `weaver` is a small terminal chat front end for them.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/trowel344/weaver/master/install.sh | sh
weaver pull Qwen/Qwen3.5-4B     # any safetensors checkpoint on Hugging Face
weaver
```

The installer picks the CUDA build when it finds an NVIDIA GPU with compute
capability 8.0 or newer (RTX 30-series and later) and the CPU build otherwise, checks
the download against its SHA-256, and puts `weaver` and `pack_q4` in `~/.local/bin`.
The CUDA build has the CUDA runtime linked in, so it needs only the NVIDIA driver
for CUDA 12 (525 or newer), not the CUDA toolkit. Prebuilt binaries are Linux x86_64; anywhere
else, [build from source](#quick-start).

`weaver pull` downloads the files the engine reads into
`~/.local/share/weaver/models`, resumes if interrupted, and checks each large
file's SHA-256. A mixture-of-experts model is then packed for the expert pager (it
needs the original's size again in free disk space while it packs, and the original is
deleted afterwards unless you pass `--keep-source`). Gated models need `HF_TOKEN` or
a token from `hf auth login`. `weaver` then lists the model on its setup screen, or
`weaver --model Qwen/Qwen3.5-4B` starts it directly.

---

## Requirements

Weaver is research software tuned for one machine, and every number in this repository
was measured on it. What it was built and tested on:

- **GPU:** NVIDIA RTX 4060 Laptop, 8 GiB (Ada, `sm_89`). The release binary also
  carries code for `sm_80`/`86`/`90` and PTX for newer cards; those run but are
  untested. A source build targets `sm_89` unless `WEAVER_CUDA_ARCHS` says otherwise
  (`WEAVER_CUDA_ARCHS=80,86,89,90 cargo build --release`). Cards older than `sm_80`
  fall back to the CPU path.
- **RAM / disk:** 15 GiB of RAM and an NVMe drive. The large MoE models stream experts
  from disk with `O_DIRECT`, so a fast SSD matters more than anything else.
- **Software:** Linux and the NVIDIA driver for the prebuilt binary. Building from
  source needs a stable Rust toolchain and the CUDA toolkit (`nvcc` on `PATH`); the
  runtime is linked statically when the toolkit ships `libcudart_static.a`
  (`WEAVER_CUDART=dynamic` links `libcudart.so` instead).

**No GPU?** Without `nvcc` the build prints a warning and produces a CPU-only binary;
every feature still runs, just slowly. That is a design rule (below), checked in CI.

**No weights are included.** `weaver pull <org/name>` fetches a model from Hugging
Face and packs it if it is a mixture of experts; `bench/MODELS.md` lists the ones
measured here and the manual packing commands. The correctness suite needs small fixtures in `target/hf/`, which
`bench/ref_logits.py` builds (it needs Python with `torch` and `transformers`).

---

## Quick start

```bash
# Build (CUDA optional — without nvcc it builds a CPU-only binary)
cargo build --release --offline

# Run every gate that can run on this box
bench/gate.sh
```

`bench/gate.sh` is the single check. It runs the test suite, compares decode speed
against a torch bf16 baseline, measures **quality** as perplexity against the same model
in f32, and — when the large checkpoints are present on disk — decodes a 30B MoE and a
35B hybrid from cold. Gates whose checkpoints are absent print `NOT RUN` and never count
as a pass. It exits non-zero if any gate fails.

Requires no network and no crates.io access: the workspace has **zero external
dependencies**. JSON parsing, safetensors reading, byte-level BPE, f16/bf16 conversion,
and the whole CUDA FFI are hand-written.

### Current state

| gate | result |
|---|---|
| A1 — beat torch bf16 on models that fit | **PASS** — 4.06× / 1.78× |
| B — agree with HF on 8 families | **PASS** — 299 tests, ~3e-7 on fixtures |
| C — quality within the perplexity bar | **PASS** — 10.0323 vs 9.4014 f32, **+6.7%** against +8% (was +33%) |
| D — context: 32k without OOM | **PASS** — 0.009% cost for a narrow cache; attention 0.37 ms/layer at 18k |
| A2 — 30B MoE from disk | **PASS** — 48.0 tok/s at 98.8% disk-free |
| V3-A — 35B hybrid | **PASS** — 26.2 tok/s at 94.3% disk-free |

The bar is set by GPTQ-class 4-bit (+5.3%). Weaver's dense half is solved with the
error-compensated quantizer in `crates/weaver-engine/src/gptq_solve.rs`, at group 32
with 64 calibration windows: +6.7% on Qwen2.5-0.5B, with the token table quantized too
(the GPTQ anchor leaves it in f32, so this comparison is not flattering to us).
`bench/QUALITY.md` has the sweep behind the recipe. The CLI reads the same cached
payload (`WEAVER_DENSE_Q4=1` for `weaver chat`/`serve`, `--dense-payload FILE` for
`weaver generate`), so a served f32 checkpoint is not silently falling back to
round-to-nearest.

For a checkpoint that is *already* GPTQ the question does not arise: the rounding its
author chose is recovered rather than replaced, which took the 30B from 14.4 to
25.8 tok/s and from 93.5% to 98.8% disk-free.

### Context

The KV cache is the only thing that grows with the context, and at 32k on the 30B it
was 6.00 GiB of f32 — enough to get the process OOM-killed mid-prefill. The engine
now sizes the cache against the memory the box actually has and narrows it if it has
to: on the 30B at 32k it picks `f16` by itself, 6.00 → 3.00 GiB.

That costs almost nothing: **-0.02% perplexity at 16384 tokens**, and the
disagreement with the wide cache does not grow with the context (KL slope -1.6e-7
nats/token, r² 0.03). Below ~2k the narrow cache is *slower* — the conversion is not
amortised against a memory stall, because there is none at that length.

The 35B ran **32768 tokens end to end** on this box with no OOM, keeping `f32` — its
whole cache is 1.25 GiB, so nothing was traded. What limits a long context now is
prefill *time*: the 32k prefill took 39 minutes, because the attention scan is
O(context²) on the host. `bench/CONTEXT32K.md` has the whole story.

---

## What runs here

Measured on the box, one fresh process per run, real prompts, prefill included:

| model | total / active | on disk | decode |
|---|---|---|---|
| Qwen2.5-0.5B, dense | 0.5 B | 1.0 G | 97 tok/s |
| Qwen3.5-4B, dense hybrid | 4.2 B | 8.8 G | 42–46 tok/s |
| Ornith-1.5-9B, dense hybrid | 9.0 B | 19 G | 46–50 tok/s short, 32–35 at 120k; 58 with `WEAVER_MTP=1` |
| Qwen3.5-35B-A3B, MoE + GDN | 35 B / 3 B | 25 G | 21 tok/s, 88 % disk-free |
| Qwen3.5-122B-A10B, MoE | 122 B / 10 B | 79 G packed | see `bench/MODELS.md` |

`bench/MODELS.md` has the whole ladder, the exact commands, and what each row
proves.

---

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

---

## The two design rules that shape everything

**1. Architecture-agnostic means config-driven.** There is no `if model_name == ...`
anywhere. A family is a set of flags in `ArchConfig`, and tensor names are resolved by
trying every known spelling. MLA is detected by *property* (`kv_lora_rank` present),
not by a list of model names to maintain. `Shards::unused()` surfaces tensors nobody
consumed, because an unconsumed tensor usually means a mis-detected architecture.

**2. The CPU path always works.** Every feature degrades cleanly with no CUDA device
present; `gpu.rs` carries a complete non-CUDA implementation behind `cfg(not(cuda))`.
The GPU is required to be *fast*, never to be *present*.

---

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

---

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

---

## Running it

```bash
# Pack a checkpoint into what the pager reads
cargo run --release --offline -p weaver-engine --bin pack_q4 -- \
    --src <hf-dir> --dense target/qwen30b/dense --container target/qwen30b/experts.q4

# Cache the dense half's 4-bit rounding (later loads skip the F32 tensors)
cargo run --release --offline -p weaver-engine --bin pack_q4 -- \
    --src <dir> --dense <dir> --dense-only --payload-only --rtn-payload

# Decode a 30B-class MoE from disk, cold
WEAVER_GPU=1 ./target/release/bench_a2 target/qwen30b/dense target/qwen30b/experts.q4 auto 64 32

# Talk to the 35B hybrid
./target/release/weaver_chat target/ornith35b/dense target/ornith35b/experts.q4 --prompt "why is the sky blue"

# Inspect a checkpoint's architecture
./target/release/weaver inspect <hf-dir>
```

### Chat CLI

`weaver` with no subcommand opens a setup screen. Selecting a
checkpoint loads it in place and opens a full-screen chat view without leaving the terminal
UI. The setup screen has three tabs:

| tab | what it does |
|---|---|
| **Models** | local checkpoints found in `target/hf`, `models`, `target/*/dense`, `$WEAVER_MODEL`, `$WEAVER_MODELS`, `~/models`, `~/.local/share/weaver/models` (where `weaver pull` puts them), the HuggingFace cache (`$HF_HUB_CACHE`/`$HF_HOME`/`~/.cache/huggingface/hub`, current revision of each repo), LM Studio/Ollama model dirs, `$WEAVER_PULL_DIR`, or passed with `--model`/`--dense`; `--model` also takes a directory name or repo id that is already installed (`Qwen/Qwen2.5-0.5B`), and nothing is downloaded except by `weaver pull`; shows architecture, context, size, and whether it is a base or instruct checkpoint |
| **Settings** | temperature, top-p, max new tokens, context, and the system prompt |
| **Advanced** | GPU auto/GPU/CPU, sampling seed, expert cache size, and thinking |

`Tab` / `Shift-Tab` changes tabs, arrows move and adjust, `Enter` selects, edits, or starts, `p`
opens a custom checkpoint path, `r` refreshes the scan, and `s` starts from any tab. The
windows have no box borders or top bars: the left side is a two-cell edge, `▌█`, where the
half block fades into the backdrop and the full block stays lit on the inside, and the right
side is left open. That edge runs a vertical fade from burnt blue through dark silver to a
dark grey just above the backdrop. The setup window holds one fixed 55-column width; model
rows stay compact on short terminals and gain a path line with height. It starts alone and
`i` slides a profile window in beside it, taking the room left up to 48 columns in one
centred group so the two never overlap, narrow enough to stay a companion to the setup
window rather than a second screen; the same key closes it. The selector stays live
while the pane is open, so moving up and down walks the checkpoints and the profile follows
along. That pane is a read-only model profile. Four headline numbers lead it as
vertical bars: speed, context, parameters, and memory, labelled compactly — `tok/s`,
`ctxt`, `params`, `mem` — and valued above the
bar and carrying its share of a peak underneath, so a column reads top to bottom as what it
is, how much, and how it compares. Speed is measured against the best rate the device is
assumed to reach, which starts from a nominal 0.5B-model figure and rises if a smaller
checkpoint on disk beats it, so the bar does not sit at 100% just because one checkpoint is
present; the other bars compare against the largest local checkpoint. Checkpoints whose
experts stream from disk — a packed one, or a mixture of experts — report no rate at all:
their throughput follows the storage path and the expert cache, so a figure derived from
the weights alone would be off by an order of magnitude. Parameters count every expert, so
a 128-expert checkpoint reads as the tens of billions it is. The bars are slim columns,
four cells wide and evenly spaced, so the numbers carry the reading; they share a baseline
and each carries its own gradient, bright at the tip and deep at the base. Below them the rest
of the profile —
checkpoint size, KV cache, layers, hidden size, vocabulary, attention, type, tuning, and
device — sits as a two-column spec sheet. Windows too narrow or too short for the chart fall
back to a single stacked table of the same metrics.
The selected model loads behind a loading screen; answers stream into the conversation as
they are sampled, and the conversation's KV cache is kept for the next turn, so a follow-up
prefills only the tokens added since the last reply. The chat view is a single borderless
transcript, scrolling with the arrow keys, per-turn
speed/context details under each reply, and `/clear`, `/help`, and `/quit` commands. When a
checkpoint has a reasoning template (Qwen3-family), its thinking is shown in a dim block
above the answer; `ctrl-t` collapses or expands it. `WEAVER_NO_TUI=1` restores the plain
line-oriented loop for scripts.

```bash
# Install the CLI once so `weaver` is on PATH (pack_q4 is what `weaver pull` packs with)
cargo install --offline --path crates/weaver-engine --bin weaver --bin pack_q4

# A small resident model (auto-detects target/hf/Qwen2.5-0.5B if --model is omitted)
weaver

# Or point it at a checkpoint, or use a packed 30B-class one streamed from disk
weaver --model target/hf/Qwen2.5-0.5B-Instruct
weaver --model Qwen/Qwen2.5-0.5B      # the same, named as the hub knows it
weaver --dense target/qwen30b/dense --experts target/qwen30b/experts.q4
weaver --model target/qwen30b         # packed; experts.q4 comes with it

# One answer, no REPL (the answer is stdout; banner and stats are stderr)
weaver --prompt "Why is the sky blue?" --max 128
```

In the line-oriented loop the prompt is `you>`, the reply is `weaver>`. `/clear` forgets the
conversation and its cache, `/help` lists the commands, and `/quit` or Ctrl-D exits. After
each turn, stderr reports tokens, tok/s, time to first token, context length, prompt tokens
reused, and — for packed models — expert-cache hit rate and bytes read from disk. The
full-screen chat view shows the same statistics under each reply.

ChatML templating is built in (Qwen / SmolLM-style). Checkpoints with the Qwen3 reasoning
delimiters open a thinking block when thinking is enabled; `--no-think` closes it empty, and
`ctrl-t` toggles its display. The checkpoints used by the benchmarks here are base models, so
they continue text rather than follow instructions; point `weaver` at an `-Instruct`
checkpoint for a conversation. The limits are the engine's: one conversation,
batch 1, and a context budget set by `--ctx` (default 4096, or `WEAVER_CTX`). `--no-gpu`
forces the CPU path, `--slots N` sizes the expert cache, `--system TEXT` sets the system
prompt, and `--temp`, `--top-p`, `--max` and `--seed` control sampling.

### Environment knobs

Most of these exist because a measurement forced one.

| Variable | Effect |
|---|---|
| `WEAVER_GPU=1` | Enable the CUDA path. |
| `WEAVER_MODELS=<dirs>` | Colon-separated extra roots the model list scans (up to four levels deep). |
| `WEAVER_MODEL=<dir>` | A checkpoint to list and use when no `--model` is given. |
| `WEAVER_PULL_DIR=<dir>` | Where `weaver pull` downloads to (default `~/.local/share/weaver/models`); the model list scans it too. |
| `HF_TOKEN` | Hugging Face token for `weaver pull` of a gated or private model (passed to curl on stdin, never on the command line). |
| `WEAVER_PROF=1` | Print the per-stage split of a token (where the milliseconds actually go). |
| `WEAVER_DEBUG_LOAD=1` | Print one line per stage of a model load (payload, embedding, layers, mirror, device decode). |
| `WEAVER_DENSE_Q4=1` | Store the dense half at 4 bits instead of bf16. Frees ~2 GiB of VRAM, which buys ~900 expert slots: hit rate 81% -> 90%, decode 6.4 -> 10.0 tok/s. Opt-in because it reshuffles a quarter of the top-100 logits. |
| `WEAVER_SHED_ON_LOAD=1` | Register a packed model's dense projections at 4 bits layer by layer while loading, and release their host pages. Default for a packed GPU run with no dense payload; this is what lets the 122B's 5.3 B-parameter dense half fit in 15 GB. With a `dense_payload.wvq4`, the loader arms that instead and the F32 tensors are never read. A checkpoint whose f32 copy fits is loaded whole, even when the switch is exported. |
| `WEAVER_HOST_BF16=1` | Narrow host weights to bf16 (lossless for a bf16 checkpoint). |
| `WEAVER_ATTN_GPU=0` | Force the host attention scan, so the two paths stay comparable inside one binary. |
| `WEAVER_KV_TIER=<dir>` | Enable the tiered KV cache (RAM -> VRAM -> SSD) for long conversations. |
| `WEAVER_CTX=<n>` | The context length the KV cache is sized for. The width is chosen from it and the memory available. |
| `WEAVER_KV_WIDTH=f32\|f16\|bf16` | Override the KV cache's width. The automatic choice is right on this box; this is for one that is not. |
| `WEAVER_RAM_GIB=auto\|N` | Host-RAM tier for experts. Off by default. Exclusive: an expert evicted from VRAM moves into RAM and leaves it when promoted back, so the two tiers hold different experts. Whatever is asked for, it never takes more than available memory minus 3 GiB, and says so when it clamps. On the 35B at 99.6k of real text: 6 GiB took decode 12.5 -> 19.5 tok/s (95% of expert requests served without the drive); with a desktop running, the clamp gave 3.6 GiB and 16.2 tok/s. |
| `WEAVER_RAM_MODE=inclusive` | The older RAM tier, which keeps a RAM copy of every drive read (19.5 vs 14.3 tok/s for exclusive on the 35B). |
| `WEAVER_MTP=k` | Multi-token-prediction self-speculation for dense models held on the card, on `--temp 0` turns. Output is identical to plain greedy. `k=1` measured +16% on the 9B and +13% on the 4B at short context, +20% on the 9B at 32k and +15% at 90k; larger `k` loses. |
| `WEAVER_VERIFY_MQA=0` | Run MTP's verify attention once per row instead of one shared pass over the KV cache. For comparison only. |
| `WEAVER_GEMM_MODE=w4a8` | Prefill matrix multiplies on int8 tensor cores (activations quantized to int8 per 32 columns). 9B prefill 33-37% faster together with the chunked GDN scan; perplexity unchanged on the 0.5B, logits drift up to 0.57. Opt-in until it has a long-context quality check on a larger model. `f16acc` is a milder, smaller win. |
| `WEAVER_GDN_CHUNK=0` | Use the old token-by-token GatedDeltaNet prefill scan instead of the chunked tensor-core one (on by default, 5-12% faster prefill, matches to fp32 rounding). |
| `WEAVER_PREFETCH=m` | Speculative expert prefetch. Off by default — it measured *slower* (see `GOALS.md` V2-B). |
| `WEAVER_ODIRECT=0` | Bypass `O_DIRECT`. Measured slower; the page cache is a tax here. |
| `WEAVER_THREADS=N` | Host threads for the attention scan and matvecs. |
| `WEAVER_NO_TUI=1` | Skip the setup and chat screens and use the plain line-oriented loop. |

---

## Testing

```bash
cargo test --release --offline
```

294 tests. They need the fixtures in `target/hf/` (see Requirements). The interesting ones are the oracles rather than the unit tests:
- **`tests/reference.rs`** compares the engine's logits against HuggingFace
  `transformers` at *every position*, on 8 families, at ≤1e-4 relative error. The
  reference data comes from `bench/ref_logits.py`. A missing dump is a **failure**,
  not a skip — a green suite must never mean "nothing was tested".
- **`tests/families.rs`** checks four properties per family on real tiny checkpoints:
  loads with zero unconsumed tensors, prefill responds to the prompt, incremental
  decode equals batched prefill, and paged experts equal resident ones.
- **`tests/qwen35.rs`** exercises the GatedDeltaNet hybrid path on a synthetic
  checkpoint, including that a linear layer carries recurrent state and *no* KV cache.

Gate B is a **floor, not a target**: it may never be relaxed to let a speed change
land.

---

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

---

## Reference

- `GOALS.md` — the gates, the bars, the status of each, and what phase 2 still owes.
- `DESIGN.md` — the mechanics and every measurement behind them.
- `bench/gate.sh` — the one command that checks the whole thing.

---

## Contributing

Bug reports and measured improvements are welcome; see
[`CONTRIBUTING.md`](CONTRIBUTING.md) for how a change is measured and gated here.
Security issues: [`SECURITY.md`](SECURITY.md).

---

## License

Apache-2.0. See [`LICENSE`](LICENSE).
