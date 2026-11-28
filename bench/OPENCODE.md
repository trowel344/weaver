# Weaver + opencode

`opencode.json` (repo root) declares a `weaver` provider pointing at the
local server, in both the v1 (`provider`/`npm`/`options`) and v2
(`providers`/`package`/`settings`) shapes, so opencode 2.x picks it up
either way:

| opencode model id | weaver checkpoint | notes |
|---|---|---|
| `weaver/Qwen2.5-0.5B` | `target/hf/Qwen2.5-0.5B` | default; fast, resident, best for iteration |
| `weaver/Qwen3-30B-A3B` | `target/qwen30b` (packed) | 15 GB container, paged from disk |
| `weaver/Ornith-1.5-35B-A3B` | `target/ornith35b` (packed) | 16 GB container, paged from disk |

Ids must match `GET /v1/models` exactly — the packed names come from
`<model>/name.txt`, not the directory. One model is resident at a time;
requesting another swaps the previous one out (so the 30B and 35B are
never resident together).

## Setup

```bash
# 1. serve on the port opencode.json expects (setsid so it survives the shell)
setsid nohup env WEAVER_NO_TUI=1 ./target/release/weaver serve --port 8123 > /tmp/weaver-serve-8123.log 2>&1 < /dev/null &

# 2. in another shell
opencode
# then: /models -> pick a weaver/* model
```

`weaver serve` speaks `GET /v1/models`, `POST /v1/chat/completions`
(non-stream + SSE `stream: true`), tool calls in/out, `stop`, `temperature`,
`top_p`, `seed`, `max_tokens`. No auth is checked; opencode sends
`apiKey: weaver` because the field is required, not verified.

The server plans 100k for a packed checkpoint whose own limit allows it (the
35B: i8 KV, 3,239 expert slots). A model below that keeps the old
expert-cache-favouring cap. `--ctx` overrides either way; what `/v1/models`
advertises is what a harness should budget against.

## Benchmarking the opencode surface

```bash
# One command: boots its own server on 8123, checks models + chat +
# streaming + tools, prints tok/s and TTFT, kills the server.
bench/opencode.sh

# Against a server you started yourself, or a different model:
bench/opencode.sh --no-serve --model Qwen3-30B-A3B --max-tokens 64
```

`bench/opencode.sh` wraps `bench/opencode_bench.py` (stdlib only), which
reports:

- `MODELS` — every id the server advertises, with context windows.
- `NONSTREAM` — wall time and `completion_tokens / wall` tok/s from `usage`.
- `STREAM` — time-to-first-token (first content delta) and streaming tok/s.
- `TOOLS` — informational: whether the model returned structured
  `tool_calls` for a tool prompt (a tiny/base checkpoint may answer in
  prose; that warns, never fails).

It also cross-checks that `opencode.json`'s `baseURL` equals the bench
target and lists the same model ids, so config drift fails loudly instead
of benchmarking a model opencode never offers.

Expect the small model to answer in ~seconds on GPU; the packed 30B/35B
decode at their gate rates (GOALS.md A2 ~8+ tok/s, V3-A ~10+ tok/s) once
warm — the first request after a model swap pays the load + cold-cache
cost, so benchmark the second identical request for steady state.
