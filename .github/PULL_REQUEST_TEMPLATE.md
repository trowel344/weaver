## What this changes

<!-- One change per pull request. -->

Closes #

## Measurement

<!-- For a speed change: a before/after table, A/B'd back to back in one session,
     with the command and the hardware. For a quality change: the Gate C delta. -->

## Checks

- [ ] `cargo test --release --offline -- --test-threads=1` passes
- [ ] `bench/gate.sh` run; gates that could not run on my machine are listed below
- [ ] The CPU-only build still compiles (no `nvcc` on `PATH`)
- [ ] No model-specific code paths
- [ ] `GOALS.md` / `CHANGELOG.md` updated if a number or behaviour changed
