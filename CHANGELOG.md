# Changelog

All notable changes to Weaver are recorded here. Versions follow semantic
versioning; this is pre-1.0 software, so the engine interface and the on-disk
formats may still change between minor releases. `GOALS.md` is the authority on
what actually passes.

## [0.2.0] — 2026-11-28

The first published release. `0.1.0` was the internal v1 baseline (a paged
30B-class MoE engine on one box); this release adds the v2 and v3 work and the
release paperwork. The single release check is `bench/gate.sh`.

### Added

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
  Checkpoints that are already GPTQ bypass the issue.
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
