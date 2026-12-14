# Using Weaver

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/trowel344/weaver/master/install.sh | sh
weaver pull Qwen/Qwen3.5-4B     # any safetensors checkpoint on Hugging Face
weaver
```

The installer picks the CUDA build when it finds an NVIDIA GPU with compute
capability 7.5 or newer (RTX 20-series, GTX 16-series, T4 and later) and the CPU build otherwise, checks
the download against its SHA-256, and puts `weaver`, `pack_q4` and `loopedtrans_pack` in
`~/.local/bin`.
The CUDA build has the CUDA runtime linked in, so it needs only the NVIDIA driver
for CUDA 12 (525 or newer), not the CUDA toolkit. Prebuilt binaries are Linux x86_64; anywhere
else, [build from source](#building-from-source).

`weaver doctor` prints what the machine gives Weaver: the GPU and its compute
capability, the driver and the CUDA version this build expects, free VRAM and RAM,
the disks the models live on, and which path the engine will take (GPU or CPU) and
why. When the GPU is not used, it says what is in the way. Paste it into bug reports.

`weaver pull` downloads the files the engine reads into
`~/.local/share/weaver/models`, resumes if interrupted, and checks each large
file's SHA-256. A mixture-of-experts model is then packed for the expert pager (it
needs the original's size again in free disk space while it packs, and the original is
deleted afterwards unless you pass `--keep-source`). Gated models need `HF_TOKEN` or
a token from `hf auth login`. `weaver` then lists the model on its start screen, or
`weaver qwen 4b` starts it directly.

### Starting a model by name

`weaver <words>` starts the model whose name has those words in it, without the
start screen: `weaver ornith 35b`, `weaver qwen 4b`. Case, dots and dashes do not
matter. When the words fit more than one model, the start screen opens on the best
match and says how many matched. `weaver models` lists what is installed. Other
options follow the name: `weaver qwen 4b --ctx 32768`. On the start screen, `h`
hides a model from the list (the files stay where they are) and `H` brings hidden
models back.

### Updating

`weaver update` installs the newest release over the one you have, in the same
folder, through the same installer (download checked against its SHA-256, files
renamed into place). `weaver update --check` only says whether there is a newer
one, and `--force` reinstalls the current release, to repair an install. A
`weaver` built from a source checkout updates that checkout instead: it pulls
(fast-forward only, and only with no uncommitted changes) and rebuilds with
`cargo install`.

## GGUF models

Weaver runs GGUF files, the format llama.cpp uses, as well as safetensors.

```sh
weaver pull unsloth/Inkling-2-Mini-GGUF            # lists the quantizations and sizes
weaver pull unsloth/Inkling-2-Mini-GGUF:IQ2_XXS    # downloads one and makes it runnable
weaver import ~/models/some-model-Q4_K_M.gguf      # a GGUF already on disk
```

A dense model is ready in seconds: its config and tokenizer are read from the file's
own metadata and its weights straight from the GGUF. A mixture of experts is then packed
for the expert pager, one pass over the weights (a 35B model takes about three minutes).
The result appears in the model list. Every llama.cpp quantization type decodes,
including the IQ1/IQ2/IQ3 codebook types. Supported architectures: `llama`, `qwen2`,
`qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp` and `inkling2_loop`;
other GGUFs are refused with a message naming their architecture. `qwen4exp` packs like
any other mixture of experts; its GGUF stays where it is (as `.source/model.gguf`) because
the n-gram block reads its table from it, and Qwen4's split table file
(`-00002-of-00002`) is found and linked automatically. An import made before this
release is packed on first use. Other split GGUFs and tokenizers other than byte-level
BPE are not supported yet.

Models already pulled by Ollama are found too. Weaver reads Ollama's manifest store
(`$OLLAMA_MODELS`, `~/.ollama/models`, or the service's
`/usr/share/ollama/.ollama/models`), lists each local model as `Ollama`, and imports
its raw GGUF blob in place when selected, with `weaver import llama3.2:3b`, or with
`weaver --model llama3.2:3b`. Cloud-only manifests, split GGUFs and pre-GGUF Ollama
blobs are skipped.

## Requirements

Weaver is research software tuned for one machine, and every number in this repository
was measured on it. What it was built and tested on:

- **GPU:** NVIDIA RTX 4060 Laptop, 8 GiB (Ada, `sm_89`), and two Tesla T4s (Turing,
  `sm_75`, 15 GiB each) on Kaggle for the older-card and multi-GPU paths. The release
  binary also carries code for `sm_80`/`86`/`90` and PTX for newer cards; those run but
  are untested. A source build targets `sm_89` unless `WEAVER_CUDA_ARCHS` says otherwise
  (`WEAVER_CUDA_ARCHS=75,80,86,89,90 cargo build --release`). Cards older than `sm_75`
  fall back to the CPU path. On `sm_75` the 8-bit GEMM and the TF32 GatedDeltaNet scan
  are not used, and prompt attention at head size 256 (the Qwen3.5 family) runs on the
  CPU: it needs more shared memory than those cards have.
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

## Several GPUs

With more than one NVIDIA card, `weaver doctor` lists them all and marks the one Weaver
runs on. By default that is the card with the most free memory (a desktop's display card
usually has less); `--device N` or `WEAVER_GPU_DEVICE=N` picks one.

A second usable card becomes more room for experts, and it computes the experts it
holds: only each token's activations cross between the cards, a few kilobytes per
layer. At load a background thread fills it with experts read from the drive, so once
it is full a model that fits across both cards reads nothing from the drive. Settings:

- `WEAVER_PEER_DEVICE=N` picks the second card, `off` turns it off (default: the
  emptiest other card that can run the GPU path);
- `WEAVER_PEER_GIB=G` caps the memory it uses (default: all it has free but 768 MiB);
- `WEAVER_PEER_FILL=0` skips the fill at load (the card then takes only what the main
  card evicts).

Measured on two Tesla T4s (15 GiB each) with Ornith-1.5-35B-A3B: decode after warm-up
went from 41-46 to 47-49 tok/s, with the same output. That gain is small because one T4
already holds 81% of the experts; the second card matters most where one card holds
little of the model and RAM cannot cover the rest. A short chat runs at the same speed
either way while the fill is still going.

## Qwen4 at long context

Qwen4-35B-A3B runs from either of its GGUF forms: one file, or the split pair
(`model.gguf` + `model-00002-of-00002.gguf`, the n-gram table) that some quantizations
ship as. Import either with `weaver import`; the n-gram file is found beside it.

By default the RAM expert cache takes at most a quarter of the machine's RAM, which
keeps a 16 GB laptop responsive: a 16k-token prompt on the IQ3_XXS split GGUF, inside
an 11 GiB memory limit, ran with a 3.8 GiB cache and peaked at 6.6 GiB of process memory
(8.1 GiB before the cap, which thrashed the box).

For the most speed at long context, run weaver inside a memory limit of its own and
let the cache use what the limit leaves:

```bash
systemd-run --user --scope -q -p MemoryMax=11G -p MemorySwapMax=2G -- \
  env WEAVER_RAM_GIB=5 WEAVER_RAM_HEADROOM_MIB=512 WEAVER_CPU_PROMOTE=0 \
  weaver --model <qwen4 model> --ctx 100352
```

The limit, not weaver's 3 GiB of headroom, then protects the rest of the machine.
Measured on this box (RTX 4060 Laptop 8 GiB, 15 GiB RAM) at 100k tokens of real text,
Q4_K_M with 4-bit experts and 8-bit KV, 128 decode steps (`bench_a2`, the same engine):

| RAM cache / settings | decode tok/s | served without the drive |
|---|---|---|
| ~1.9 GiB (the starting point) | 14.68 | 87.2% |
| 3.0 GiB | 15.87 | 89.4% |
| 4.27 GiB | 18.64 | 93.2% |
| 4.74 GiB, `WEAVER_CPU_PROMOTE=0` | **19.31** | **93.7%** |

Quality (mean NLL) stayed in the checkpoint's band throughout.

## Serving: a chat page, and apps

`weaver serve` starts a local server (`--port`, default 8080; `--host`, default
127.0.0.1, so only this computer can reach it). Nothing it is sent leaves the machine.

- **In a browser:** open `http://127.0.0.1:8080/` for a chat page: pick a model, ask,
  watch the answer stream in, stop it, copy code. Conversations stay in the browser.
- **OpenAI's API** at `/v1/chat/completions` and `/v1/models`, streaming and tool calls
  included, for coding agents and anything built on OpenAI's client libraries.
- **Ollama's API** at `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`
  and `/api/version`, so apps written for Ollama (Open WebUI, Continue, notes and editor
  plugins) work when pointed at weaver. Most of them assume Ollama's port:
  `weaver serve --port 11434`, or set the app's Ollama address to weaver's. Weaver manages
  its own models, so pulling, deleting and embeddings through that API are not offered
  (`weaver pull` and `weaver models` do the first two).

One model is loaded at a time, the one the first request asks for; later requests for
another are answered by it unless the server runs with `WEAVER_SERVE_SWITCH=1`, which
swaps models per request (slow: each swap loads a model).

## Building from source

```bash
# Build (CUDA optional — without nvcc it builds a CPU-only binary)
cargo build --release --offline

# Run every gate that can run on this box
bench/gate.sh
```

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
| **Models** | local checkpoints found in `target/hf`, `models`, `target/*/dense`, `$WEAVER_MODEL`, `$WEAVER_MODELS`, `~/models`, `~/.local/share/weaver/models` (where `weaver pull` puts them), the HuggingFace cache (`$HF_HUB_CACHE`/`$HF_HOME`/`~/.cache/huggingface/hub`, current revision of each repo), LM Studio model dirs, `$WEAVER_PULL_DIR`, or passed with `--model`/`--dense`; `--model` also takes a directory name, a repo id that is already installed (`Qwen/Qwen2.5-0.5B`), or an Ollama model name (`llama3.2:3b`); Ollama models are read from its manifest store (`$OLLAMA_MODELS`, `~/.ollama/models`, `/usr/share/ollama/.ollama/models`) and listed as `Ollama` until imported, and nothing is downloaded except by `weaver pull`; shows architecture, context, size, and whether it is a base or instruct checkpoint |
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
transcript, scrolling with the arrow keys or the mouse wheel, per-turn
speed/context details under each reply, and `/clear`, `/help`, and `/quit` commands. Drag
over text to select it and it is copied when you let go (a double click copies a word);
dragging past the top or bottom scrolls that way. Hold Shift for the terminal's own
selection instead. When a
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
| `WEAVER_KV_WIDTH=f32\|f16\|bf16\|i8` | Override the KV cache's width. The automatic choice is right on this box; this is for one that is not. |
| `WEAVER_MEM_GUARD=0` | Turn off the memory guard. By default a thread checks free memory (the machine's, or a container's or cgroup's limit) ten times a second; when it falls under the floor while weaver holds at least 1 GB, weaver stops with a message saying what to try, before the system starts swapping and freezes. weaver also raises its own `oom_score_adj` to 500, so if the kernel must kill something it takes weaver, not the desktop. |
| `WEAVER_MEM_FLOOR_MIB=N` | The guard's floor, in MiB: 4% of RAM by default, at least 512 (627 MiB on a 15.3 GiB laptop). |
| `WEAVER_RAM_HEADROOM_MIB=N` | The headroom the RAM tier leaves the rest of the box, in MiB (default 3072). Lower it only when this process already runs under its own memory limit (a cgroup or container): the limit is then the guard and the default headroom is counted twice. Qwen4-35B-A3B, i8 KV, inside an 11 GiB cgroup: at a 100k planned context and a 16k prompt, a 4.5 GiB tier (1 GiB headroom) decoded 24.3 tok/s against 22.6 at 3 GiB; at 100k of real text the 3 GiB tier decoded 15.9 tok/s at 89.4% disk-free. |
| `WEAVER_RAM_GIB=auto\|N\|0` | Host-RAM tier for experts. `auto` by default for packed checkpoints; `N` caps it at N GiB, `0` turns it off. Exclusive: an expert evicted from VRAM moves into RAM and leaves it when promoted back, so the two tiers hold different experts. Whatever is asked for, it never takes more than available memory minus 3 GiB, and says so when it clamps; `auto` is also capped at a quarter of the machine's RAM (on a 15 GiB laptop that is 3.75 GiB, not the ~5.6 it used to take - which left no room for the desktop and the container's page cache and made a 16k chat thrash); it fills lazily, and if free memory later drops under 3 GiB (a long prefill, other programs) it hands slots back to the OS. On the 35B at 99.6k of real text: 6 GiB took decode 12.5 -> 19.5 tok/s (95% of expert requests served without the drive); with a desktop running, the clamp gave 3.6 GiB and 16.2 tok/s. |
| `WEAVER_CPU_EXPERTS=0` | With the RAM tier on (the default), the experts it holds are computed on the CPU instead of copied to the card; on by default where the CPU has AVX2+FMA, `=0` turns it off. 35B at 99.6k: 18 -> 24 tok/s; at 8k: 25 -> 41; an agent session through `weaver serve` to 60k tokens: 13.5 -> 17.0 tok/s. Uses `WEAVER_CPU_EXPERT_THREADS` workers (default 6) plus the decode thread. Quality within run-to-run noise. Which experts run on the CPU follows what the RAM tier holds, so with `WEAVER_RAM_GIB=auto` two runs can differ in the last bits; for bit-identical runs under `WEAVER_DETERMINISTIC=1`, give the tier a fixed size (`WEAVER_RAM_GIB=4`) or set this to 0. |
| `WEAVER_CPU_PROMOTE=0\|1\|2` | What happens to an expert the CPU computed from the RAM tier: `1` (default) also copies it to the card in the background, `0` leaves it in RAM only, `2` copies it on its second CPU-served hit. `0` keeps card slots for experts the drive must supply: Qwen4-35B-A3B at 100k of real text with a 4.74 GiB tier, 18.6 -> 19.3 tok/s. |
| `WEAVER_RELEASE_HOST=0` | Keep the dense half's host pages. By default a packed checkpoint drops them once the card runs the whole token (nothing reads them again), which is RAM the expert tier gets: about 1 GiB on the 35B. |
| `WEAVER_FA_SPLIT=0` | Prefill attention with the old four-warp kernel. The default splits each key tile across two warps (4% faster at 96k; logits move by rounding only). `WEAVER_FA_DEQ=0` also restores the old int8 widening (the new one is bit-identical). |
| `WEAVER_EMBED_MAP=0` | Keep the untied token table as ordinary memory. By default a packed checkpoint writes it once to `embed_bf16.cache` beside the dense half and maps it, so the kernel can reclaim the 0.95 GiB a row-per-token lookup barely touches. A read-only model folder simply skips it. |
| `WEAVER_RAM_MODE=inclusive` | The older RAM tier, which keeps a RAM copy of every drive read (19.5 vs 14.3 tok/s for exclusive on the 35B). |
| `WEAVER_MTP=k` | Multi-token-prediction self-speculation for dense models held on the card, on `--temp 0` turns. Output is identical to plain greedy. `k=1` measured +16% on the 9B and +13% on the 4B at short context, +20% on the 9B at 32k and +15% at 90k; larger `k` loses. |
| `WEAVER_VERIFY_MQA=0` | Run MTP's verify attention once per row instead of one shared pass over the KV cache. For comparison only. |
| `WEAVER_GEMM_MODE=w4a8` | Prefill matrix multiplies on int8 tensor cores (activations quantized to int8 per 32 columns). 9B prefill 33-37% faster together with the chunked GDN scan; perplexity unchanged on the 0.5B, logits drift up to 0.57. Opt-in until it has a long-context quality check on a larger model. `f16acc` is a milder, smaller win. |
| `WEAVER_GDN_CHUNK=0` | Use the old token-by-token GatedDeltaNet prefill scan instead of the chunked tensor-core one (on by default, 5-12% faster prefill, matches to fp32 rounding). |
| `WEAVER_PREFETCH=m` | Speculative expert prefetch. Off by default — it measured *slower* (see `GOALS.md` V2-B). |
| `WEAVER_ODIRECT=0` | Bypass `O_DIRECT`. Measured slower; the page cache is a tax here. |
| `WEAVER_THREADS=N` | Host threads for the attention scan and matvecs. |
| `WEAVER_INK_EFFORT=n` | Reasoning-effort level the Inkling serve template asks for (default 0). Whatever reasoning the model produces is streamed as `reasoning_content`. |
| `WEAVER_NO_TUI=1` | Skip the setup and chat screens and use the plain line-oriented loop. |

## Testing

```bash
cargo test --release --offline
```

302 tests. They need the fixtures in `target/hf/` (see Requirements). The interesting ones are the oracles rather than the unit tests:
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
