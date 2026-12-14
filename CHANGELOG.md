# Changelog

All notable changes to Weaver are recorded here. Versions follow semantic
versioning; this is pre-1.0 software, so the engine interface and the on-disk
formats may still change between minor releases. `GOALS.md` is the authority on
what actually passes.

## [0.9.2] — 2026-12-14

### Added

- **A memory guard.** Weaver checks free memory ten times a second (the machine's, or
  its container's limit) and, when it falls under a floor (4% of RAM, at least 512 MiB)
  while weaver holds at least 1 GB, stops with a message that says what to try, instead
  of the system swapping until the desktop freezes and the kernel kills it. Weaver also
  raises its own `oom_score_adj`, so if the kernel has to kill something it takes weaver
  and not the desktop. The journal on the development laptop held ~45 such kills between
  2026-11-22 and today, each at 6-12.6 GB and each from a different sizing bug; the guard
  catches the next one whatever its cause. Checked: with Qwen4-35B-A3B answering and
  another program filling memory, weaver stopped with the message and nothing was killed;
  a 16k-token Qwen4 prompt and normal `weaver serve` chats ran untouched (free memory
  never under 5.5 GB). `WEAVER_MEM_GUARD=0` turns it off, `WEAVER_MEM_FLOOR_MIB` sets
  the floor.

## [0.9.1] — 2026-12-14

### Fixed

- **Qwen4 no longer runs the machine out of memory from the model picker or
  `weaver serve`.** An imported model keeps its source config beside its packed form
  (`dense/` + `experts.q4`), and the list both of them use took it for an unpacked
  checkpoint, so choosing Qwen4-35B-A3B read the whole GGUF into RAM: past 11 GB in under
  a minute, then killed by the system. They now load the packed form, as `--model`
  always did. Checked through `weaver serve` inside an 11 GiB limit: both Qwen4
  checkpoints answer, peaking at 6.4-7.4 GiB. The Q4_K_M import, missing from the list
  before, is listed again.

## [0.9.0] — 2026-12-14

Qwen4 runs leaner and faster on a 16 GB machine, and `weaver serve` gains a chat page
and Ollama's API.

### Added

- **A chat page in the browser.** `weaver serve` shows one at its address
  (`http://127.0.0.1:8080/`): pick a model, ask, watch the answer stream in, stop it,
  copy code, and see the speed in words a second. Monochrome, one self-contained page,
  nothing fetched from the internet.
- **Ollama's API.** `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps` and
  `/api/version`, streaming and tool calls included, so apps written for Ollama work when
  pointed at weaver (`weaver serve --port 11434` takes Ollama's port).
- **Plainer words.** Network failures say what went wrong instead of a curl exit code;
  the out-of-GPU-memory error says what to try; the settings say what each one does
  ("low = predictable, high = creative"); an unknown option points at `weaver help`.
- `WEAVER_RAM_HEADROOM_MIB` sets the headroom the RAM expert tier leaves the rest of
  the machine (default 3072). Lower it only under a memory limit of your own (a cgroup
  or container), where the limit is already the guard.

### Changed

- `GET /` on `weaver serve` is the chat page; the health check stays at `/health`.
- The `auto` RAM expert tier takes at most a quarter of the machine's RAM. On a 15 GiB
  laptop it used to take ~5.6 GiB, and a 16k Qwen4 chat then peaked at 8.1 GiB of
  anonymous memory and thrashed the box. An explicit `WEAVER_RAM_GIB` is still the
  user's ceiling. Checked: a 16k-token Qwen4 prompt inside an 11 GiB limit now peaks
  at 6.6 GiB.
- Long-context Qwen4 can run faster inside a memory limit of its own: with the cache at
  4.74 GiB and `WEAVER_CPU_PROMOTE=0`, 100k tokens of real text decode at 19.3 tok/s,
  up from 14.7, with 93.7% of experts served without the drive (was 87.2%). The recipe
  is in `docs/USAGE.md` ("Qwen4 at long context").

### Fixed

- Qwen4 GGUFs split into a model file and an n-gram table file
  (`-00001-of-00002`) load instead of being refused as an unsupported split GGUF, and
  the n-gram file is found beside the path given even when that path is a symlink into a
  download cache.

## [0.8.0] — 2026-12-11

### Added

- **Older NVIDIA cards run on the GPU.** RTX 20-series, GTX 16-series and Tesla T4
  (`sm_75`, Turing) now take the GPU path instead of the CPU one; the installer picks the
  GPU build for them. On those cards the opt-in 8-bit GEMM and the TF32 GatedDeltaNet
  scan are not used, and prompt attention at head size 256 (the Qwen3.5 family) runs on
  the CPU, because it needs more shared memory than they have. Checked on a Tesla T4:
  the test suite passes and the output matches this laptop's (Qwen3-30B-A3B mean NLL
  3.1513 against 3.1506).
- **Several GPUs.** `weaver doctor` lists every card and marks the one in use. Weaver
  runs on the card with the most free memory unless `--device N` (or
  `WEAVER_GPU_DEVICE`) picks one.
- **A second GPU as an expert tier.** Its memory holds more experts, and it computes
  the ones it holds, so only activations cross between the cards. At load a background
  thread fills it from the drive. On two Tesla T4s with Ornith-1.5-35B-A3B, decode after
  warm-up went from 41-46 to 47-49 tok/s with identical output; a short chat runs at the
  same speed. The gain is small there because one T4 already holds 81% of the experts.
  `WEAVER_PEER_DEVICE`, `WEAVER_PEER_GIB`, `WEAVER_PEER_FILL` (see docs/USAGE.md).

### Fixed

- Prompt attention that a card cannot launch (too little shared memory) is refused
  before the layer appends anything, so the host path takes over cleanly instead of
  stopping the program; a refused launch setting no longer leaves an error behind that
  the next GPU step reported as its own.
- With `--device`, the pager's reader threads used card 0 regardless.
- The RAM-limit test failed inside a memory-limited container; the GPU self-test of the
  opt-in 8-bit GEMM no longer runs where that GEMM cannot.

## [0.7.3] — 2026-12-10

### Added

- **The CPU build is about 12× faster on MoE models.** The 35B on a 16 GB laptop with
  no GPU (i7-13620H): 0.7 tok/s in 0.7.2, 8.7 now. With 12 GB of RAM 5.8, with 8 GB 2.8.
  - Experts get a RAM cache in the CPU build too, sized and guarded the way the GPU
    build's is (3 GiB always left free, memory handed back under pressure). Before,
    every token read every expert from the drive (0% hits; now 88%).
  - A layer's experts run through the AVX2, multithreaded expert kernel the GPU build
    already used for RAM-served experts, straight from the RAM cache (no copy), and a
    layer's drive reads go out together.
  - The dense half's 4-bit projections run on the same AVX2 kernel and thread pool,
    instead of a scalar kernel that started new threads for every projection.
  - A prompt's rows use the same path: a 23-token prompt answers after 9.7 s, not 16.4.

## [0.7.2] — 2026-12-10

### Added

- **Lower-end GPUs.** A 35B mixture of experts now runs with as little as 2 GB of free
  VRAM, long prompts included. Measured on the 35B by holding VRAM back on an 8 GB card
  (decode, tok/s, cold / 8k context): 6 GB free 21.3 / 21.5, 4 GB 19.8 / 17.6,
  3 GB 19.0 / 15.6, 2 GB 17.0 / 14.3. With 6 GB of VRAM and an 8 GB machine, 14.4 cold.
  Below about 1.5 GB free, weaver says so and why.
  - A long prompt on a 2-6 GB card reserves the GPU's attention memory for the whole
    prompt up front, and reads it on the host when that does not fit, instead of
    stopping part-way.
  - On a small card the next-layer read-ahead leaves room for the whole current layer.
- `bench_a2` sizes its RAM tier the way `weaver` does (respecting cgroup limits) and
  exits when it has no cache slots instead of waiting.

## [0.7.1] — 2026-12-10

### Added

- **Select and copy in the chat.** Drag over text to select it; letting go copies it
  (through `wl-copy`, `xclip` or `xsel`, and OSC 52 for terminals that take it). A
  double click copies a word. Wrapped paragraphs copy as one line, and markdown
  markup and the reasoning gutter stay out of the copy. Drag above or below the
  conversation and it scrolls that way, faster the further out. Shift-drag still
  gives the terminal's own selection.
- **The mouse wheel scrolls the chat**, also while a reply is being written; scrolled
  back, the text you are reading stays put as new lines arrive.

### Fixed

- **Memory limits are respected.** In a container (`docker run --memory`) or under a
  systemd `MemoryMax`, the RAM expert cache sized itself from the whole machine's free
  memory and could be killed by the limit. Available memory is now the smaller of the
  host's and the room under the tightest cgroup v2 limit; `weaver doctor` shows the
  limit. The 35B under a 9 GiB cap: a 5.4 GiB cache, within it.
- **`weaver <name>` with `--prompt` or a pipe** passed the words to `--model` as a
  path and failed (`weaver ornith 35b --prompt …`); it now matches names as the
  screens do.
- **Pulled models are named properly**: `models--Qwen--Qwen2.5-0.5B-Instruct` read as
  "models Qwen Qwen 2.5", and `weaver models` suggested `weaver models 0.5b`. After a
  pull, weaver now suggests the short name (`weaver qwen 0.5b`); with no models, the
  suggested first download suits the machine (1 GB on a CPU).
- `weaver models | head` and the other print commands end quietly instead of
  panicking on a closed pipe.
- The README gives the `wget` form of the install line, for systems without `curl`.

## [0.7.0] — 2026-12-09

### Added

- **`weaver update`.** Installs the newest release over the current one, in the same
  folder, through the release's own installer (checksum checked, files renamed into
  place, so a running `weaver` is never overwritten). `--check` only looks; `--force`
  reinstalls, to repair. A build from a source checkout pulls and rebuilds instead.
- **`weaver <name>`.** `weaver ornith 35b` starts the model whose name has those words,
  straight to loading; when several fit, the start screen opens on the best one.
  `weaver models` lists what is installed. `weaver --help` now leads with these.
- **Mouse and hiding on the start screen.** Click a model to select it and again to
  start it; the wheel scrolls; the key hints and the settings values are clickable. The
  chat leaves the mouse to the terminal, so text still selects. `h` hides a model from
  the list and `H` brings them back.

### Changed

- **A new start screen.** The terminal opens on the whole model library: each model's
  name as the family and the variant (`Ornith 1.5  35B-A3B`) and its size, with chat
  models, base models (completion only) and files still to import grouped, and a chat
  model selected by default (a base model used to be, and looped in a chat). Beside the
  list, the selected model's plan: what goes on the card (dense weights, KV, hot
  experts), what the RAM cache holds and whether the CPU computes it, what is read from
  the SSD, and how fast it ran here last time. Rows further from the selection fade, a
  long list scrolls with a row of air between models, and the header names the GPU, RAM
  and free disk. In a terminal too narrow for the panel, the list carries those columns.
- **One settings sheet** (`s`) instead of two half-empty tabs: replies (thinking,
  temperature, top-p, reply limit, system prompt), memory (context, RAM cache, CPU
  experts) and run (device, seed), each with a one-line explanation.
- **Loading shows its steps**: weights to the card, 4-bit payload, decode engine, KV
  cache, host copy released, RAM cache sized, expert cache, each with its size and time,
  and the card's memory as it fills.
- **The chat** names the model properly, shows the context used, puts tokens, speed and
  time to first token under each reply, and on the right of the bottom line shows the
  last reply's speed and where its experts came from (card, RAM, SSD).
- A model counts as a chat model when its name says so or its chat template handles
  reasoning; Ornith 1.5 35B-A3B was listed as a base model. Inkling's listed size now
  includes its expert file.

## [0.6.0] — 2026-12-08

### Added

- `weaver doctor`: the GPU and its compute capability, driver and CUDA versions, free
  VRAM and RAM, the disk the models live on, and which path the engine will take, with
  what is in the way when it is not the GPU. The bug report form asks for it.
- `bench/agent_soak.py`: replays an agent-shaped session against `weaver serve` (a
  tool call reading a real source file, then a question with a known answer, turn after
  turn up to a target context) and reports time to first token, decode speed and
  answers per turn.

### Changed

- **The host-RAM expert tier is on by default** for packed checkpoints (`auto`: what
  `MemAvailable` allows, minus the KV the planned context will take and 3 GiB kept
  free, handed back when free memory drops under that). `WEAVER_RAM_GIB=N` caps it,
  `=0` turns it off. Ornith 35B at 99.6k: 12.5 -> 19.5 tok/s. With default settings
  on the reference box, a one-shot 400-token answer ran at 27.0 tok/s from a cold
  start with a 7.4 GiB tier, and free memory stayed at or above 4.9 GiB.
- **Experts on the CPU are on by default** when the RAM tier is on and the CPU has
  AVX2+FMA (`WEAVER_CPU_EXPERTS=0` turns it off). Ornith 35B through `weaver serve`,
  `bench/agent_soak.py` to 60k tokens, two interleaved pairs: mean decode 13.6 / 13.3 ->
  16.8 / 17.1 tok/s, no errors; answers right 40/41 off, 37/40 on, every miss the same
  kind of misread (a type name for the first function), which the off runs make too.
  Bit-identical runs with it need a fixed `WEAVER_RAM_GIB` (measured: identical per-step
  NLL at 4 GiB, different under `auto`).
- When the CUDA runtime cannot reach the card for a reason other than there being none
  (a driver older than the runtime, a broken install), Weaver now says so and names
  `weaver doctor` instead of falling back to the CPU without a word.

### Fixed

- `weaver serve` leaked Inkling's VRAM expert cache when it switched to another model
  (~4.5 GiB on an 8 GiB card): the pools were freed only by the deleted looped engine.
  The next model got one expert slot and the server panicked on its first request. The
  pools now free themselves, and a switch also releases the device KV mirror and
  staging (another 1 GiB after the 35B). Free VRAM after unloading Inkling: 2.9 -> 7.2 GiB.
- A packed model that finds too little VRAM for its expert cache (another program on
  the card) stops with a message saying so, instead of panicking mid-request.
- Inkling in `weaver serve`: from the second request on, the device prefill found the
  card full (decode grows the expert cache into prefill's scratch), panicked, and fell
  back to 128-token slices without its resumed prefix. The cache now gives that growth
  back before a prefill. Eight growing requests to 21k tokens: 1,593 s -> 62 s.
- `weaver serve --model X` warms X, not the model the previous run served.
- The CPU-only build is warning-free (GPU-only helpers compiled but never called).

### Measured on the reference box

Ornith 35B against llama.cpp with default settings (`docs/BENCHMARKS.md`; llama.cpp's
numbers from 2026-12-02, after its warm-up pass): short prompt from a cold start 24.4
tok/s (llama.cpp 27.5), warmed up 51.7 (1.9×), 32k 28.3 (2.4×), 98k 19.9 (2.4×), the 98k
prompt read in 3.6 minutes. 0.5.0 gave 23.7, -, 24.7 and 16.8 with its defaults plus
`WEAVER_RAM_GIB=auto`.

## [0.5.0] — 2026-12-08

### Added

- **Experts computed on the CPU (`WEAVER_CPU_EXPERTS=1`, opt-in).** With the host-RAM
  tier on, an expert the tier holds is computed on the CPU from its 4-bit blob (AVX2,
  six persistent workers plus the caller, `WEAVER_CPU_EXPERT_THREADS`) while the card
  runs the layer's resident experts, instead of being copied over PCIe. Ornith 35B,
  `WEAVER_RAM_GIB=auto`, interleaved: 99,594 real tokens 17.9-18.2 -> 24.2-24.3 tok/s
  (expert wait 36 -> 18 ms/token); 8k 25.2 -> 41.2 tok/s. Teacher-forced NLL over 2,048
  steps 1.6648/1.6643 against 1.6674/1.6630 without it (run-to-run noise). Not
  bit-reproducible under `WEAVER_DETERMINISTIC=1`: which experts run on the CPU follows
  the RAM tier, which follows free memory. Salvaged from unfinished, unmeasured work of 2026-11-30;
  a race in its thread pool (a late worker could rerun tasks) was fixed before merging.

### Changed

- **Inkling runs on the shared engine; the looped engine is gone.** Inkling 2's layers
  are now blocks of the general engine: relative-bias attention with sinks over a
  quantized KV ring (`Attn::Rel`, `attn::ring`), the depth mixture and the loop as a
  residual topology (`crate::depth`), short convolutions (`blocks::conv`), and the
  general MoE with a selection-only router bias. Its decode step and its layer-major
  prefill run in the shared executor; the expert pager was shared already. The
  looped engine's own step, prefill, host forward and state (about 3,500 lines) are
  deleted; its loader stays. Same text; speed interleaved against the deleted engine on an
  RTX 4060 8 GB with the 4-bit KV ring: 4k decode 48.9-50.0 tok/s (before 48.1-50.4),
  prefill 7.7-7.9 s (7.5-7.7 s); 98k decode 37.5-37.8 tok/s (37.9-38.3), prefill
  220-226 s on both. Chat and serve sessions keep their rewind and
  their system-prefix cache (the on-disk format is unchanged).
- The shared native expert source reads ahead on the executor's router hints and
  copies the next layers' guesses up from the RAM tier (`WEAVER_NATIVE_PF=0` turns it
  off). Neutral on Qwen4 (18.3 -> 18.4 tok/s); it is what Inkling's speed relies on.
- **More RAM for the expert tier on packed checkpoints.** Once the card runs the whole
  token, the dense half's host pages and the untied 4-bit head are released by default
  (`WEAVER_RELEASE_HOST=0` keeps them), and the untied token table becomes file-backed
  page cache (`embed_bf16.cache` beside the dense half, checked by a hash of every word;
  `WEAVER_EMBED_MAP=0` turns it off). The RAM tier is also sized net of the KV the
  planned context will still allocate. On the 35B at 99,594 real tokens with
  `WEAVER_RAM_GIB=auto`, interleaved: 1.9 GiB less anonymous memory, the tier grows to
  5.6-5.8 GiB instead of 3.6-3.8, drive misses fall from ~5,800 to 3,700-4,000 per 256
  steps, decode 15.7-16.3 -> 17.0-17.6 tok/s. Output identical under
  `WEAVER_DETERMINISTIC=1`. Salvaged from an unmerged 2026-12-01 branch.
- **Faster prefill attention at long context.** The flash-attention prefill kernel
  widens 8-bit keys and values to fp16 with integer tricks instead of float multiplies
  (bit-identical), and runs eight warps per block, each pair splitting a key tile and
  merging its softmax state once at the end. Ornith-1.5-9B prefill, interleaved: 32k
  36.3-37.0 -> 35.5-35.9 s, 96k 138.5-141.7 -> 131.9-132.0 s (one run 136.8); 4k
  unchanged. The split reorders sums: last-position logits move by at most 0.040
  (range +-16), argmax unchanged, perplexity over 2,048 tokens 8.2647 -> 8.2621.
  `WEAVER_FA_SPLIT=0` and `WEAVER_FA_DEQ=0` restore the old kernel. Salvaged from an
  unmerged 2026-12-01 work-in-progress commit.
- `WEAVER_DEVDEC=0` now also turns off Inkling's device step (`WEAVER_LOOP_DEVSTEP` is
  gone).

### Removed

- Loop self-speculation (`WEAVER_LOOP_SPEC`, `loopedtrans_probe --spec`): measured
  slower than plain decode in every configuration (GOALS.md, 2026-12-02) and off by
  default.

### Fixed

- DeepSeek-V3-style routers: `e_score_correction_bias` chose experts *and* weighted
  them; it now only chooses them, as the reference does. GGUF import maps llama.cpp's
  `exp_probs_b` to the same bias.
- `weaver_chat <dense> <container>` gave the expert cache all free VRAM before the
  device decoder and the KV mirror were placed, left 4 MiB on the 35B, and decoded on
  the host at 3.5 tok/s. It now sizes the cache the way `weaver` does: 12.3 tok/s for
  64 tokens from a cold cache.
- One-shot Inkling chat honours `--no-think`.
- The server's Inkling prefill retries in 128-token slices when a chunk finds no room
  on the card, instead of taking the server down.
- `cargo test` runs the engine's tests serially by default (`.cargo/config.toml`):
  the CUDA layer has one caller per process, and parallel GPU tests segfaulted.
- Inkling's prefill routes rows across cores (same picks; 4k prefill 7.5-7.7 ->
  7.4-7.5 s).
- The build and the test build are warning-free.

### Measured on the reference box

Ornith 35B against llama.cpp, same settings as `docs/BENCHMARKS.md` (llama.cpp's
numbers from 2026-12-02): short prompt 23.7 tok/s (llama.cpp 27.5), 32k 24.7 tok/s
(11.7, 2.1×), 98k 16.8 tok/s (8.3, 2.0×), the 98k prompt read in 3.5 minutes. The table published
on 2026-12-02 gave 23.9, 20.4 and 13.2 tok/s.

## [0.4.0] — 2026-12-07

### Added

- **One engine built from blocks; Qwen4 runs on it.** `weaver inspect` prints any model
  as blocks (residual topology, mixer, feed-forward, loop, head) read from its own
  metadata, and lists any behaviour still decided from a model's name. Qwen4-35B-A3B
  needs three blocks the engine did not have (hyper-connections, hashed n-gram
  embeddings, the QSA sparse-attention selector), now in `crate::blocks`, plus one
  config property it had been assuming (`output_gate_type`: Qwen4's GatedDeltaNet gates
  with sigmoid, Qwen3.5's with silu). Everything else is the engine Ornith runs on. On an
  RTX 4060 8 GB, teacher-forced, 400 decode tokens: **28-30 tok/s** (the retired
  host-first Qwen4 decoder: 10.6), NLL 1.608 (that decoder: 1.629; the checkpoint at full
  precision: 1.463). Past 2,051 tokens the selector reads 2,048 tokens per layer: 28.9
  tok/s with a 2,300-token context, device and host within 0.03% NLL. A 2,000-token prompt
  reads in 16 s. Measured on the way: the hyper-connections' `up` matrix cannot be stored
  at 4 bits (NLL 2.29), so it stays at full width.

- **One expert pager for every model.** Inkling's native pager (slot pools per blob
  size, a pinned RAM tier with background fill, the card kernels for every llama.cpp
  type) now serves the general engine too, so a mixture of experts can keep its GGUF's
  own quantized blocks instead of being re-rounded to Weaver's int4. `weaver import`
  writes whichever form is smaller, since bytes are what limit decode: an IQ2/IQ3
  checkpoint's own blocks (smaller and exact), int4 otherwise; `WEAVER_EXPERTS=native|int4`
  overrides. Measured on Qwen4 Q4_K_M, where its own blocks are the larger form: int4
  28-30 tok/s at NLL 1.608, native 20 tok/s at NLL 1.522 (full precision: 1.463).

- **`weaver serve` streams the model's reasoning.** A ` thinking` block (Qwen3-family
  templates) or Inkling's thinking part used to be discarded by the scanner; it now
  arrives as `reasoning_content` SSE deltas, and a non-streaming reply carries
  `reasoning_content` beside `content`. The server no longer forces the first Inkling
  token to be a text block, so the model chooses whether to think. `WEAVER_INK_EFFORT`
  (default 0) sets the effort level the Inkling template asks for. Measured on
  Inkling 2 Mini UD-IQ2_XXS: first reasoning delta 1.3 s after the reply starts, first
  answer token 12-20 s later when the model thinks, 0.3 s when it does not.

- **`bench/engbench.py`: an engineering bench across nine disciplines.** 27 problems
  with checkable answers (electrical, mechanical, materials, civil, chemical,
  aerospace, control, manufacturing) plus 8 open design problems graded against a
  rubric, optionally by a judge model. The runner streams each task, records reasoning
  separately from the answer, grades `ANSWER: <value>` lines with tolerances, and writes
  `results.json` plus one markdown file per task under `bench/engbench-runs/`. First
  run on Inkling 2 Mini UD-IQ2_XXS: 2/2 sampled numeric tasks pass, reasoning streamed
  on both.

- **Ollama models are discovered and run as raw GGUF.** Ollama stores each pulled
  model as a manifest that names a hash-named, extension-less GGUF blob, so scanning
  for checkpoints or `.gguf` files never found them. `weaver` now reads the manifests
  under `$OLLAMA_MODELS`, `~/.ollama/models`, `/usr/share/ollama/.ollama/models` and
  `/var/lib/ollama/.ollama/models`, lists each local model (for example `qwen4:35b-a3b-q4_K_M`)
  in the picker as `Ollama`, and imports it on selection without copying the weights.
  `weaver --model llama3.2:3b` and `weaver import llama3.2:3b` work the same way, and
  `weaver --model` still prefers a directory of that name when one exists. Cloud-only
  manifests, split GGUFs and pre-GGUF blobs are skipped. `weaver serve` no longer offers
  GGUF or Ollama entries that have not been imported yet.

- **Inkling long context defaults to an 8-bit KV ring.** Up to 16k the KV stays f16; from
  16k to 128k it is 8-bit (within 0.04% of f16 NLL in decode); past 128k, where 8-bit no
  longer leaves the experts room on an 8 GB card, 4-bit. On an RTX 4060 8 GB with the
  UD-IQ2_XXS GGUF: 32k 37-40 tok/s, 98k 28-29 tok/s (4-bit, opt-in with
  `WEAVER_LOOP_KV=q4`: 42-44 and 35-37, for +0.65-1.0% NLL). `WEAVER_LOOP_KV=f16|q8|q4`
  overrides.

- **Inkling native expert decode kernels, 3x faster.** The batch-1 GEMV for IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / Q2_0 / NVFP4 experts was instruction-bound (about 60 instructions a weight, byte loads, a convert per value); the new kernel gives a lane a 32-value unit, stages x once per block in shared memory, decodes with `PRMT` and byte-mask signs, applies scales per unit and folds the activation into the w2 kernel. Per call (8 experts) 398 -> 66 us for IQ2_XXS; decode at 98k 19.3 -> 37.6 tok/s, 16k 28 -> 45 (expert stage 33.7 -> 9.2 ms at 98k). Native tests unchanged at their tolerances, NLL 2.0462 -> 2.0457. `WEAVER_NAT_OLD=1` selects the previous kernel. See GOALS.md, 2026-12-03.

- **Loop-aware expert eviction (opt-in, no gain).** `WEAVER_LOOP_EVICT=loop` weights the age of core-layer expert slots by `WEAVER_LOOP_EVICT_W`; `WEAVER_LOOP_TRACE=path` dumps decode expert accesses. Offline replay (Belady, core-weighted LRU, protected segment, LFU) and interleaved A/B at 98k and 4k show no difference (steady-state misses 0.59/token against an optimum of 0.50), so LRU stays the default. See GOALS.md, 2026-12-03.
- **Inkling 8-bit KV ring.** `WEAVER_LOOP_KV=f16|q8|q4` (`WEAVER_LOOP_KV_Q4` still works; default unchanged). `q8` stores 128 int8 values and four f16 scales per head (136 bytes, symmetric, `d = max|v| / 127` per 32 values) and runs through the streaming decode kernel (`dp4a` on int8 K), the tensor-core prefill attention and the older kernels. Decode-mode NLL against f16: +0.04% at 511 and 8190 tokens (q4: +1.0% / +0.65%). Decode at 32k 26.5 tok/s (f16 19.5, q4 28.6), at 98k 22.0 (q4 25.5); 128k loads and decodes at 19.9. See GOALS.md, 2026-12-03.
- **Fixed: the 4-bit KV ring's decode-step store lost the low byte of every block scale** (`ink_q4_store`), so decode dequantized each block 0-6% small. Decode-mode q4 NLL +2.6% -> +1.0% at 511 tokens, +0.65% at 8k; speed unchanged. A new test (`ink_qkv_store_matches_f16`) compares the decode-step store against the f16 ring.
- **Inkling expert path at long context.** The pinned RAM expert tier now has one tier per blob size (the native container has seven; only one used it before) and is filled by a background `O_DIRECT` reader instead of only by eviction; the next layers' predicted experts are copied from it into card slots on the copy stream while the current layer computes; and card memory prefill no longer needs becomes more expert slots for decode. 98k decode 12.3 -> 15.0 tok/s (expert stage 36 -> 22 ms, host expert loading 17 -> 3 ms/token), 16k 15.6 -> 20.4; output identical. See GOALS.md, 2026-12-02.
- **Inkling decode attention at long context.** A streaming decode kernel for the 4-bit KV ring (one block per KV head and key split, all three query heads sharing each read, `dp4a` K dot, aligned 64-bit loads) replaces the tiled/split kernels for one-row steps: 98k of KV per full layer 3.4 -> 0.52 ms (218 GB/s of 272), window layers 0.21 -> 0.03 ms, attention 33.8 -> 5.6 ms a token at 98k. Decode at 98k 14.2 -> 19.2 tok/s, at 32k 19.0 -> 22.8, at 16k 20.2 -> 22.0 (interleaved A/B, same process). The 4-bit ring stores a head's four blocks as 64 nibble bytes then four scales (same numbers, new order). Decode-mode NLL moves -0.17% (512 tokens) / +0.08% (8k) because the new kernel keeps the exact dequantized values the old ones rounded to f16; `WEAVER_LOOP_ATTN_DEC=0` restores them. See GOALS.md, 2026-12-03.
- **Inkling long context.** Prefill runs layer-major over groups of 16k rows (each layer's experts are read once per group, not per 4096-row chunk), the native expert GEMM decodes weights once per 64 tokens, and the 4-bit KV ring goes through the tensor-core prefill attention. Prefill at 16k 380 -> 540 tok/s, at 64k 384 -> 486 (518 with q4 KV); decode split-K uses 512 keys a split. With `WEAVER_LOOP_KV_Q4=1` (+0.46% NLL at 8k) 64k decodes at 12.6 tok/s and 100k at 11.4. Outputs identical to the previous order. See GOALS.md, 2026-12-02.
- **Q4-class Inkling GGUFs run natively.** `weaver import` accepts the `inkling2` architecture (the same
  stored network as `inkling2_loop` under other key and tensor names; verified against the HF release: NVFP4
  experts cosine 1.0000, dense tensors exact or at their quantization error) and the native expert kernels
  cover Q4_0, Q5_0, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K and IQ4_XS (relative error against the host decoders about 1e-6 on real
  blocks), so Inkling-2-Mini UD-IQ4_XS imports in 30 s to a 14 GB native container and runs with no int3 step:
  9.7 tok/s at 96 tokens, 6.3 at 16k on the 8 GB card (UD-IQ2_XXS: 30, 17), NLL 1.936 against 2.046. See GOALS.md, 2026-12-02.

- **Inkling experts run as the GGUF's own blocks.** `weaver import` of an `inkling2_loop` GGUF whose experts are IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q2_0 / NVFP4 no longer re-packs them to int3: `loopedtrans_pack --native` copies the quantized rows (7.25 GB against 10.7 GB) and new CUDA kernels decode them in the dot product (relative error against the host decoders about 1e-6). Decode on the 8 GB card: 10.5 -> 17.0 tok/s at 96 tokens, 6.5 -> 13.3 at 4k; NLL 2.0458 -> 2.0446. See GOALS.md, 2026-12-02.

- **GGUF models.** `weaver pull org/name-GGUF:QUANT` downloads one GGUF file (without
  `:QUANT` it lists the files and sizes), and `weaver import FILE.gguf` makes any GGUF
  on disk runnable; both put the result in the model list. A dense model is imported in
  seconds: `config.json`, `tokenizer.json` and `tokenizer_config.json` are synthesized
  from the file's metadata and the weights are read straight from the GGUF, with
  llama.cpp's conversion inverted (Q/K unpermute, fused and stacked tensors, `+1` norms,
  `-exp(A_log)`, V-head regroup). A mixture of experts is then packed for the pager
  (Ornith-1.5-35B IQ4_XS: 2 min 42 s, 4 GB peak RSS). Architectures: `llama`, `qwen2`,
  `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, and `inkling2_loop`
  (Inkling-2-Mini, through `loopedtrans_pack --gguf`, now shipped with the release).
  Every ggml quantization type 0..=42 decodes, bit-exact against llama.cpp's reference
  (`gguf-py`) on real blocks, including the IQ1/IQ2/IQ3 codebook types, NVFP4, MXFP4,
  Q1_0 and Q2_0. Checked tensor by tensor against the checkpoints the GGUFs were made
  from, with identical greedy tokens on the small models; Inkling-2-Mini UD-IQ2_XXS
  reaches perplexity 4.39 against 3.98 for its original weights.
- **Inkling-2-Mini and looped models, much faster.** On an 8 GB RTX 4060 with the
  UD-IQ2_XXS GGUF: decode 10.4 -> 28.6 tok/s at short context, 6.0 -> 19.3 at 4k, 4.9 ->
  16.3 at 16k; prefill 58-62 -> ~395 tok/s (a 16k prompt: 283 s -> 42 s). Four changes:
  the GGUF's own IQ1/IQ2/IQ3/Q2_0/NVFP4 expert blocks run on the GPU instead of being
  repacked to 3 bits (2.25 vs 3.5 MB an expert, 2386 vs 1620 resident); expert reads use
  O_DIRECT (3.2 GB/s, was 1.1 through the page cache) and an exclusive pinned host-RAM
  tier serves VRAM evictions; the decode step keeps the residual stream, conv histories,
  controllers and routing on the card (one small readback a layer); prefill runs the
  chunk on the card with tensor-core attention. Measured interleaved against the
  previous build; quality level (NLL 2.0458 vs 2.0459).
- `weaver --version` prints the build (commit, `+dirty`, time).
- README: a measured comparison against llama.cpp at short, 32k and 98k context.

### Changed

- **The terminal UI was redesigned.** Monochrome, to match the project's look; a slowly
  drifting dot-field backdrop; selection, tabs and profile meters move on springs, and
  keys get a short visual response. The conversation sits on the plain backdrop with
  the user's turns as raised bubbles, per-turn numbers under each reply, folded
  reasoning, and a composer that wraps and grows. The model profile now answers "will
  it run here": size against this machine's VRAM and RAM and the loader's own verdict,
  instead of relative bars and speed guesses. `WEAVER_MOTION=0` turns motion off.
  `tui.rs` was split into a module per concern.
- Frames are sent as the cells that changed, not whole screens: VTE terminals (GNOME
  Terminal, Black Box) have no synchronized output and showed torn frames. The screen
  is painted by its own thread during generation, so the clock and spinner no longer
  follow the token rate.

### Fixed

- **A split Qwen4 GGUF is treated as one model.** Qwen4's 20.5B-parameter n-gram
  table is published as part 2 of 2, and GSQ-RCO repositories keep it under
  `ngram/` rather than beside the model. `weaver import` now reads `split.count`,
  refuses to import a lone shard, and links the table beside `model.gguf` as
  `model-00002-of-00002.gguf` (`WEAVER_QWEN4_NGRAM` names one explicitly). Discovery
  finds it in the model directory or the repository's `ngram/` folder, and the
  loader reads `per_layer_token_embd.weight` from it. A checkpoint still missing
  that file stays in the picker as `Incomplete` with the missing filename instead
  of disappearing.

- **The host-RAM expert tier could starve the machine on a long prompt.** Its arena
  was allocated zeroed, which commits every page up front (7.25 GiB at once), and its
  3 GiB headroom was only checked when it was sized. A 98k-token prefill then took the
  memory the headroom had promised and a capped run was killed. The arena is now a
  lazy mapping that fills as experts land, and every 32 claims the tier checks
  `MemAvailable`: under 3 GiB it stops growing and hands its top slots back to the OS
  (`madvise(MADV_DONTNEED)`), growing again only with 512 MiB to spare. On the 35B at
  98k tokens free memory now stays above 3.0 GiB and the run completes at 13.2 tok/s;
  at 32k decode is 20.4 tok/s. A helper thread faults the next 64 slots in ahead of
  use, so first-touch page faults stay off the decode path: without it the lazy arena
  cost 8% on a short prompt (24.2 -> 22.3 tok/s), with it 23.9 (interleaved A/B,
  three rounds). Transparent huge pages were tried and lost (17.9 tok/s).
- **Engine messages could scroll the TUI.** stderr now goes to
  `~/.local/state/weaver/tui.log` while the screens are up (its tail is shown on exit if
  it holds an error), the terminal background is set to the backdrop, and the
  bottom-right cell is no longer cleared to the terminal's colour.
- Checkpoint sizes follow symlinks, so a Hugging Face snapshot no longer reads 0 B.

## [0.3.0] — 2026-12-02

### Added

- **Inkling experts run as the GGUF's own blocks.** `weaver import` of an `inkling2_loop` GGUF whose experts are IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q2_0 / NVFP4 no longer re-packs them to int3: `loopedtrans_pack --native` copies the quantized rows (7.25 GB against 10.7 GB) and new CUDA kernels decode them in the dot product (relative error against the host decoders about 1e-6). Decode on the 8 GB card: 10.5 -> 17.0 tok/s at 96 tokens, 6.5 -> 13.3 at 4k; NLL 2.0458 -> 2.0446. See GOALS.md, 2026-12-02.

- **One-line install.** `install.sh` (`curl -fsSL …/install.sh | sh`) picks the CUDA
  or CPU build from `nvidia-smi`, checks the archive's SHA-256, and installs `weaver`
  and `pack_q4` to `~/.local/bin`. A release workflow builds both archives on every
  version tag.
- **`weaver pull <org/name>`** downloads a safetensors checkpoint from Hugging Face
  into `~/.local/share/weaver/models` (or `$WEAVER_PULL_DIR`): only the files the
  engine reads, resumable, each large file checked against the hub's SHA-256, gated
  repos through `HF_TOKEN` or the `hf auth login` token. A mixture-of-experts model is
  packed for the pager afterwards (`--recover` for GPTQ sources) and its source
  removed unless `--keep-source` is given. It shells out to `curl`; the workspace still
  has no dependencies. Loading a model never touches the network.

- **An exclusive host-RAM expert tier, now the default tier mode.** An expert evicted
  from VRAM moves into RAM (copied off the decode path by a reader thread) and its RAM
  slot is freed when it is promoted back, so VRAM and RAM hold different experts. 35B
  at 99,594 tokens of real text, 6 GiB tier: decode **12.5 -> 19.5 tok/s**, 95.2% of
  expert requests served without the drive, drive traffic 88 -> 24.5 MiB/token.
  `WEAVER_RAM_MODE=inclusive` restores the old copy-on-read tier (14.3 tok/s). The
  tier is still off unless `WEAVER_RAM_GIB` is set.
- **MTP self-speculation for dense models held on the card** (`WEAVER_MTP=1`, greedy
  turns only). The checkpoint's own one-layer multi-token-prediction head drafts a
  token, a batched verify checks it, and the output is identical to plain greedy.
  Ornith-1.5-9B 49.7 -> 57.9 tok/s short and 43.9 -> 49.8 at 32k; Qwen3.5-4B 79.9 ->
  89.9 and 66.0 -> 69.5. A multi-vector 4-bit GEMV reads each weight once for 2-4
  rows. The rows of a verify block share one pass over the KV cache
  (`WEAVER_VERIFY_MQA=0` turns this off), which keeps MTP ahead at long context: 9B
  43.5 -> 52.5 tok/s at 32k and 37.3 -> 42.9 at 90k. Larger `k` measured slower, so
  `k=1` is the recommendation.
- **An int8 tensor-core prefill GEMM** (`WEAVER_GEMM_MODE=w4a8`, opt-in): 4-bit
  weights unpacked exactly to int8, activations quantized per 32 columns. With the
  chunked scan below, 9B prefill 4k 4.24 -> 2.66 s and 32k 37.8 -> 25.2 s. Perplexity
  unchanged on the 0.5B; it stays opt-in until it has a long-context quality check on
  a larger model. `WEAVER_GEMM_MODE=f16acc` is a milder variant.
- `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue forms, a pull request
  template, and CI that builds and tests the CPU-only configuration.

### Changed

- **The GatedDeltaNet prefill scan runs chunkwise on tensor cores** (WY form, 3xTF32,
  64-token chunks) instead of token by token: the kernel goes 6.0 -> 2.0 ms per 1,024
  rows and prefill is 5-12% faster on the 9B and 4B; outputs match the old kernel to
  8.6e-7. `WEAVER_GDN_CHUNK=0` restores the old scan.
- **The host-RAM tier never takes the last 3 GiB of available memory.** An explicit
  `WEAVER_RAM_GIB=N` used to be allocated as given; a 6 GiB tier on a box with less
  spare froze it before the OOM killer acted. Both explicit and `auto` sizes are now
  clamped to `MemAvailable - 3 GiB`, and `weaver` / `bench_a2` say when they clamp.

- **A big checkpoint loads in 2-3.4 s instead of 14-33 s.** The packed dense
  halves are F32 on disk (9.2 GB for the 35B, 22.9 GB for the 122B), so every
  start read and re-quantized them. `pack_q4 --payload-only --rtn-payload` now
  caches that rounding in `dense_payload.wvq4`, and the loader arms it before
  the layers, so the F32 tensors are never read. Large reads are split across
  cores, BF16 tensors are copied as their stored words, and F32 is copied
  rather than decoded element by element. Measured hot, release build: 4B 25.7
  to 2.2 s, 35B 14.0 to 1.9 s, 122B 32.7 to 3.4 s, 30B 2.0 s; the 0.5B keeps
  its 1.3 s load. Greedy 64-token traces with and without the payload are
  identical on the 4B and the 35B.
- **A 100B-class dense half is shed as it loads.** `WEAVER_SHED_ON_LOAD=1` —
  set by `weaver chat`/`serve` for a packed GPU run whose dense half has no
  `dense_payload.wvq4` — registers each layer's projections at 4 bits and
  releases its host pages before the next layer loads. The 122B-A10B's 5.3 B
  dense half is 10.6 GB at bf16 against ~11 GB available on this 15 GB box;
  loading it whole was OOM-killed (12.0 GB peak), while the layer-wise path
  peaks at 5.97 GB. Measured: 122.1 B parameters, 844 expert slots, **1.8
  tok/s** over 64 tokens at ctx 2048, 8.8 s TTFT, 37 % expert hit, 88.8 GB
  read; the answer is coherent. The cache is the lever, not context: at the
  default 844 slots it hits 37 %, while `--slots 1000` with `WEAVER_RAM_GIB=6`
  (2,284 slots) reaches 46 % over 64 tokens and 47 % over 128 at 2.0 tok/s;
  8 GiB of RAM slots OOM-kills this box, and 2K vs 8K context made no
  difference. A model that ships a payload keeps the old path, so the 30B's
  recovered rounding is untouched.
- **Installed checkpoints can be named, not just pathed.** `--model`, `--dense`,
  `weaver inspect` and `weaver generate` accept a directory name or a repo id
  that is already on disk (`Qwen/Qwen2.5-0.5B`, `qwen30b`), matched against
  `target/hf`, `models`, the working tree, `$WEAVER_MODELS`, `~/models`, LM
  Studio's library and the HuggingFace cache (`$HF_HUB_CACHE` is read as well as
  the older spellings). A packed checkpoint found that way brings its
  `experts.q4` with it, so `weaver --model target/qwen30b` and
  `weaver --dense target/qwen30b/dense` start without the second flag. Nothing
  is downloaded; a miss names every place that was searched.
- **`weaver inspect` handles the big checkpoints.** It reads the weights at
  bf16 unless told otherwise (the 4B was OOM-killed loading them as f32 on a
  15 GB box) and accepts a packed checkpoint, reporting the expert geometry
  from the container when only the dense half is loaded.
- **Gate C passes.** The dense half's GPTQ solve now runs at group 32 from 64
  calibration windows: **10.0323** PPL against 9.4014 f32 (**+6.7%**, bar +8%),
  with the token table quantized too. The 0.2.0 recipe scored 10.6406 (+13.18%).
  Group 32 spends one f32 scale per 32 weights (4.5 bits a weight against g128's
  4.25) and grows the payload from 263 MB to 309 MB on the fixture; the extra
  windows double the first-run solve. Measured on Qwen2.5-0.5B/wikitext-2;
  `bench/QUALITY.md` has the sweep.
- **The CLI uses the solved dense payload.** `weaver chat`/`serve` with
  `WEAVER_DENSE_Q4=1` now load the payload `bench_ppl` cached next to a plain
  checkpoint (or `--dense-payload FILE` / `WEAVER_DENSE_PAYLOAD`) instead of
  quantizing the dense half at runtime with round-to-nearest. `weaver generate`
  takes the same switches (`WEAVER_GPU=1 WEAVER_DENSE_Q4=1`, or
  `--dense-payload FILE`); its decode on the 0.5B fixture went from 74.25 to
  4.97 ms/token. A tied checkpoint's separate head payload is uploaded with the
  rest, so its logits run on the card, and the payload's device bytes are now
  reported (294 MiB of the 295 MiB file's 169 projections on the 0.5B fixture).
- **The CUDA runtime is linked statically** when the toolkit ships
  `libcudart_static.a`, so a binary needs only the NVIDIA driver.
  `WEAVER_CUDART=dynamic` restores the shared library.
- **`WEAVER_CUDA_ARCHS`** builds for several GPU generations (`80,86,89,90`; the last
  also embeds PTX). The default stays `sm_89`. A GPU older than `sm_80` is now
  refused at initialisation, so the engine takes the CPU path instead of failing at
  its first kernel launch.

### Fixed

- **A checkpoint that fits is no longer shed.** With `WEAVER_SHED_ON_LOAD=1`
  exported, the 0.5B registered its layers at 4 bits, released their host pages,
  then failed to start the device decoder — so it could not load at all. Shedding
  now needs the f32 copy not to fit (bf16 bytes x2 against `MemAvailable` minus
  1 GiB), and `chat` clears the switch for a checkpoint that fits. The 0.5B loads
  in 1.4 s at 94 tok/s with the switch set; the 4B (9.3 GB, 18.6 GB at f32) still
  sheds and loads.
- **A no-argument run finds its tokenizer.** The checkpoint was auto-detected,
  but the tokenizer was opened under `.`: `weaver --prompt` loaded the 0.5B and
  then died with "no tokenizer.json under .". It now uses the checkpoint that
  was actually opened, including a packed model paired by discovery without
  `--dense`.
- **A raw GPTQ source is not offered as a plain checkpoint.**
  `target/qwen35-122b-gptq` is an 84 GB packer input whose experts are
  `qweight`/`qzeros` tensors the loader does not read; selecting it read tens of
  gigabytes and could never load. The picker hides it, `inspect` refuses it, and
  an explicit `--model` fails at once with "pack it with pack_q4 first".
- **The intermittent device/host parity failure (P2-12) was a staging race, not
  float accumulation.** Every reader thread staged its host→device copy through
  one process-global pinned ring with a plain cursor: two readers could pick the
  same slot, overwrite each other, and one DMA then landed with the other
  expert's bytes — a cache slot holding weights that belonged to a different
  expert, on some timings only. The ring is per thread now (the synchronous path
  has its own buffer), and `Q4Paged::drop` joins the readers before freeing the
  slot arena, so a copy queued for an abandoned layer cannot land in memory the
  allocator has handed out again.
- **A model whose dense half had been shed to 4 bits could leave its q4 payloads
  registered.** `Model::drop` skipped its walk when the bf16/f32 mirrors were
  empty, which is exactly the shed state; the q4 entries stayed keyed by host
  addresses the next model can be given. `gpu::q4_resident()` is part of the
  check now.
- **`dense_is_quantized` treated any untied head as a payload.** `lm_head`
  non-empty meant "already 4-bit", so an untied f32 checkpoint looked pre-solved:
  `bench_ppl` refused to calibrate it and the CLI never looked for a cached
  payload. It now checks for `W::Q4` projections (head, attention, MLP) instead.
- **Typing during a reply froze the TUI.** The streaming cancel check re-queued
  every key it was not using (letters, arrows, Enter) and then polled that same
  queue again, so the first keypress during generation spun forever: painting
  stopped, Ctrl-C was never read, and the process needed SIGKILL. It now drains
  only newly arrived keys and leaves typed-ahead text for the composer.
- **`WEAVER_DETERMINISTIC=1` still depended on the drive in two places.** A
  grouped prefill adds a group's experts to the accumulator as one partial sum,
  so the group boundaries, and with them the bits, followed arrival timing; in
  request order the pager now hands back one expert per group. A chunked prefill
  could also reuse slots whose grouped kernels were still queued — the copy
  stream has no ordering against the compute stream — and now waits for the
  chunk before the next one claims slots.

- Qwen2/3-MoE checkpoints with `decoder_sparse_step > 1` or `mlp_only_layers` treated
  every layer as sparse; the engine and `pack_q4` now follow the config's schedule.
  `pack_q4` also no longer panics on the dense layers of DeepSeek-style models
  (`first_k_dense_replace`): their container blobs are left empty.

## [0.2.0] — 2026-11-28

The first published release. `0.1.0` was the internal v1 baseline (a paged
30B-class MoE engine on one box); this release adds the v2 and v3 work and the
release paperwork. The single release check is `bench/gate.sh`.

### Added

- **Inkling experts run as the GGUF's own blocks.** `weaver import` of an `inkling2_loop` GGUF whose experts are IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q2_0 / NVFP4 no longer re-packs them to int3: `loopedtrans_pack --native` copies the quantized rows (7.25 GB against 10.7 GB) and new CUDA kernels decode them in the dot product (relative error against the host decoders about 1e-6). Decode on the 8 GB card: 10.5 -> 17.0 tok/s at 96 tokens, 6.5 -> 13.3 at 4k; NLL 2.0458 -> 2.0446. See GOALS.md, 2026-12-02.

- **v2 device-resident decode.** Expert sets staged into VRAM, an 8-bit KV cache
  in VRAM, and a GPU prefill path. A 35B hybrid runs 131k tokens end to end,
  prefilling them in 310 s.
- **v3 agent mode.** A stable prefix cache for agent harnesses, compatibility
  with the opencode and pi OpenAI-compatible clients, and conversation resume
  from a shared system prompt.
- **Inkling-2-Mini / LoopedTransformer**, a third model family with an exact
  reference oracle, batched GPU prefill, tensor-core expert kernels, tiled
  full-attention decode, and a key-split decode attention path.
- **Tiered KV cache** (RAM → VRAM → SSD) for conversations longer than VRAM.
- **Crash-safe KV records**: an interrupted take leaves a `.held` record that
  the next open recovers; every record is validated at full length.
- **Deterministic decode, opt-in**: `WEAVER_DETERMINISTIC=1` makes request
  hand-out order stable, which makes the 35B bit-identical end to end.
- **Experiment formats**, measured and not on by default: a 3-bit cold expert
  tier and an FP4 lookup table.
- **Terminal UI**: model picker, profile pane with benchmark bars, streaming
  chat, and a plain line-oriented mode behind `WEAVER_NO_TUI=1`.
- **Apache-2.0 license**, in `LICENSE` and in all three manifests.

### Changed

- The depth-mixed module was renamed from `inkling` to `loopedtrans` and split
  by concern; the `WEAVER_INK_*` variables are now `WEAVER_LOOP_*`, and the
  probe/pack binaries were renamed to match.
- Speculative expert prefetch now reads from the RAM tier and is wired into
  `serve`, after the RAM tier itself measured as a net loss and stayed off by
  default.
- `bench/gate.sh` runs the GPU tests serially, matching the engine's contract of
  one compute thread per process.

### Fixed

- **A prefill could ask a small expert cache for more experts than it had.**
  `moe_block` announced every distinct expert of a chunk at once; the surplus
  were never handed out and the layer silently lost their contribution. It now
  chunks the layer by `layer_capacity()`. `paged_gpu_prefill_matches_stepwise_host`
  passes at 5 and 64 slots.
- **The KV tier could lose a record on an interrupted take.** Records are now
  written to a temporary file, fsynced, and renamed atomically.
- **Grouped prefill used float atomics**, so sums depended on scheduling. It now
  uses a stable per-token sum in group order, with no extra VRAM.
- **Gate C's calibration sample count did not match the corpus**, which made the
  4-bit regression look different from what it is.
- `serve` no longer re-reads a conversation from scratch on every turn, and the
  chat front end loads packed models instead of failing on them.

### Known issues

- **Gate C fails.** Dense 4-bit weights score 10.6406 perplexity against 9.4014
  for f32, **+13.18%** against a +8% bar. The dense quantizer is
  round-to-nearest; `gptq_solve.rs` holds the error-compensated solver (P2-1).
  Checkpoints that are already GPTQ bypass the issue. (At this release the solver
  existed but the recipe did not pass; the fix is under Unreleased.)
- **P2-12: an intermittent device/host parity failure.** The wide hybrid fails
  roughly 1 run in 3 at 64 slots (step 0, 7e-2 against a 6e-3 bound) even with
  request order forced. This is a real timing-dependent bug in a device fast
  path, and Gate B cannot be called green until it is fixed.
- **The CUDA layer is single-caller.** Process-global staging buffers mean the
  GPU tests segfault under the harness's default parallelism; the gate runs them
  serially, which is the engine's real contract.
- **20 tok/s at 100k on the 35B is not met.** The measured rate is 12.2 tok/s;
  the working set is 16 GiB against a ~8.4 GiB cache. Closing it needs more
  VRAM/RAM or a quality-degrading lever.

### Measured on the reference box

| check | result |
|---|---|
| A1 — beat torch bf16 on resident models | 3.87× (SmolLM2), 1.78× (Qwen2.5) |
| A2 — 30B MoE from disk | 45.16 tok/s at 98.75% disk-free, 11.4 MiB/token |
| V3-A — 35B hybrid from disk | 24.51 tok/s at 94.25% disk-free; 2048-token prefill 9.65 s |
| C — quality vs f32 | **FAIL**, +13.18% against +8% |
| D — context cost | narrow KV 0.009% perplexity; attention 0.37 ms/layer at 18k |
| B — agreement with HF | 280 tests, 0 failed (one wide-hybrid flake, P2-12) |
| 35B at 100k, agent mode | 12.2 tok/s |

The box is an RTX 4060 Laptop (8 GiB), 15.6 GiB of RAM, and a Micron 3400 NVMe.
Every number above is measured, not extrapolated; `README.md`, `GOALS.md` and
`bench/` carry the commands and the full records.
