# Contributing to Weaver

Thanks for looking. Weaver is research software tuned for one machine (see
the Requirements in docs/USAGE.md), so the most useful contributions are bug reports with numbers,
and changes that move a measured number in `GOALS.md` without breaking a gate.

## Setting up

```bash
cargo build --release --offline   # no network, no crates: the workspace has zero dependencies
```

Without `nvcc` on `PATH` you get a CPU-only build. That is supported, not a fallback
to apologise for: every feature must still work on it.

The correctness suite needs small reference fixtures in `target/hf/`. Build them with
`bench/ref_logits.py` (Python with `torch` and `transformers`; it downloads the tiny
fixture checkpoints from Hugging Face). Larger models are listed in `bench/MODELS.md`,
with the command to pack each one.

## The rules a change is held to

These come from `GOALS.md`, and a pull request is reviewed against them:

1. **Config-driven only.** No `if model_name == ...`. A new model family is a set of
   properties in `ArchConfig`, never a special case.
2. **The CPU path always builds and runs.** A feature may need the GPU to be *fast*,
   never to be *present*. Gate CUDA-only code on `cfg(cuda)`.
3. **A speed claim is a measured number,** A/B'd back to back in one session. This box
   spreads ~10% run to run, so two separate runs agreeing proves nothing. Put the
   before/after table in the pull request.
4. **Correctness is a floor.** Gate B (logits against Hugging Face on 8 families) is
   never relaxed to let a speed change land.
5. **Quality changes need Gate C.** Anything that changes the arithmetic of the 4-bit
   path re-runs the perplexity gate and reports the delta.
6. **Negative results are kept.** A measured loss goes into `GOALS.md` or `DESIGN.md`
   with its number, not into the bin. Opt-in flags for mechanisms that lost are fine.

## Checking your change

```bash
cargo test --release --offline -- --test-threads=1   # serial: the CUDA layer is single-caller
bench/gate.sh                                        # every gate this box can run
```

`gate.sh` prints `NOT RUN` for gates whose checkpoints are absent; those never count
as a pass. Say in the pull request which gates you could and could not run.

## Pull requests

- One change per pull request, with the measurement that justifies it.
- Update `GOALS.md` when a number moves, and `CHANGELOG.md` under `[Unreleased]`.
- Keep the zero-dependency rule unless a speed gate needs the dependency; say which
  one in the description.

## Releases

Pushing a `v*` tag runs `.github/workflows/release.yml`: it builds the CUDA
(`WEAVER_CUDA_ARCHS=80,86,89,90`, static runtime) and CPU-only Linux archives,
and publishes them with that version's `CHANGELOG.md` section as the notes.
`install.sh` downloads from the latest release, so move `[Unreleased]` under a version
heading before tagging. To try the installer on local archives first:
`WEAVER_INSTALL_FROM=<dir with the .tar.gz and .sha256> sh install.sh`.

## Reporting bugs

Use the bug report form. The most useful reports include the hardware, the model and
its exact source, the command, and the log lines the engine printed (`WEAVER_PROF=1`
and `WEAVER_DEBUG_LOAD=1` add detail). Security issues go through `SECURITY.md`
instead.
