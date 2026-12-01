# Security policy

## Supported versions

Only the latest release receives fixes. Weaver is pre-1.0 research software.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Report it privately
through GitHub's private vulnerability reporting: the repository's **Security** tab,
then **Report a vulnerability**.

Include what you found, how to reproduce it, and what an attacker could do with it.
Expect an acknowledgement within a week. This is a single-maintainer project, so a fix
may take longer; you will be told the plan.

## Scope

The parts most worth a look:

- **Model loading.** Weaver parses safetensors headers, JSON configs and tokenizer
  files itself (no external crates). A crafted checkpoint that causes memory
  corruption, an out-of-bounds read, or code execution is in scope.
- **`weaver serve`.** The HTTP server binds `127.0.0.1` by default and is meant for
  one person on one machine. It has no authentication, so `--host 0.0.0.0` (or any
  non-loopback address) exposes the model to anyone who can reach the port; that is
  not a supported configuration. Bugs that let a request crash or corrupt the
  process are in scope either way.
- **The KV tier and packed containers on disk.** Files Weaver writes and reads back.

Out of scope: denial of service by giving the engine a model too large for the
machine, and the behaviour of the models themselves.
