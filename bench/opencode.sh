#!/usr/bin/env bash
# Benchmark `weaver serve` through the opencode OpenAI-compatible surface.
#
#   bench/opencode.sh [--model ID] [--port 8123] [--max-tokens 64] [--no-serve]
#
# Default: starts its own `weaver serve --port 8123`, waits for /health, runs
# bench/opencode_bench.py against it, then kills the server it started.
# --no-serve uses an already-running server (e.g. you started one by hand).
#
# opencode itself reads ./opencode.json, whose `weaver` provider points at
# http://127.0.0.1:8123/v1 with the model ids this server advertises
# (GET /v1/models). After this script passes, `opencode` + `/models` shows
# the weaver models.
set -uo pipefail
cd "$(dirname "$0")/.."

PORT=8123
MODEL="Qwen2.5-0.5B"
MAX_TOKENS=64
SERVE=1
for a in "$@"; do
  case "$a" in
    --port=*) PORT="${a#--port=}";;
    --port) shift;;
    --model=*) MODEL="${a#--model=}";;
    --max-tokens=*) MAX_TOKENS="${a#--max-tokens=}";;
    --no-serve) SERVE=0;;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
  esac
done
# Handle space-separated flags too.
i=0; argv=("$@"); while [ $i -lt $# ]; do
  case "${argv[$i]}" in
    --port) PORT="${argv[$((i+1))]}"; i=$((i+1));;
    --model) MODEL="${argv[$((i+1))]}"; i=$((i+1));;
    --max-tokens) MAX_TOKENS="${argv[$((i+1))]}"; i=$((i+1));;
  esac
  i=$((i+1))
done

BASE_URL="http://127.0.0.1:${PORT}/v1"
fail=0

if [ ! -x ./target/release/weaver ]; then
  echo "=== building weaver (release, offline) ==="
  cargo build --release --offline -p weaver-engine --bin weaver || exit 1
fi

# opencode.json must agree with the server this script talks to.
if command -v python3 >/dev/null 2>&1; then
  python3 - "$BASE_URL" <<'EOF' || fail=1
import json, sys
base = sys.argv[1]
cfg = json.load(open("opencode.json"))
urls = set()
for block in (cfg.get("provider", {}), cfg.get("providers", {})):
    w = block.get("weaver", {})
    u = (w.get("options", {}) or {}).get("baseURL") or (w.get("settings", {}) or {}).get("baseURL")
    if u: urls.add(u.rstrip("/"))
ids = set()
for key in ("provider", "providers"):
    for m in (cfg.get(key, {}).get("weaver", {}).get("models", {}) or {}):
        ids.add(m)
print(f"  opencode.json baseURL(s): {sorted(urls)} models: {sorted(ids)}")
if base.rstrip("/") not in urls:
    print(f"  MISMATCH: bench targets {base} but opencode.json points at {sorted(urls)}")
    sys.exit(1)
for want in ("Qwen2.5-0.5B", "Qwen3-30B-A3B", "Ornith-1.5-35B-A3B"):
    if want not in ids:
        print(f"  NOTE: {want} not listed in opencode.json (server still serves it; opencode just won't offer it)")
print("  opencode.json agrees with the bench target")
EOF
fi

PID=""
if [ "$SERVE" -eq 1 ]; then
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "=== server already listening on ${PORT}; reusing it ==="
    SERVE=0
  else
    echo "=== starting: weaver serve --port ${PORT} ==="
    WEAVER_NO_TUI=1 ./target/release/weaver serve --port "$PORT" > /tmp/weaver-opencode-bench.log 2>&1 &
    PID=$!
    for _ in $(seq 1 120); do
      curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
      sleep 1
    done
    if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "server did not come up; log:"; tail -20 /tmp/weaver-opencode-bench.log; kill "$PID" 2>/dev/null
      exit 1
    fi
  fi
fi
trap 'if [ -n "$PID" ]; then kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; fi' EXIT

echo "=== bench: $MODEL via $BASE_URL ==="
python3 bench/opencode_bench.py --base-url "$BASE_URL" --model "$MODEL" --max-tokens "$MAX_TOKENS" || fail=1

if [ "$fail" -eq 0 ]; then echo "VERDICT: PASS (opencode surface: models, chat, stream)"; else echo "VERDICT: FAIL"; fi
exit "$fail"
