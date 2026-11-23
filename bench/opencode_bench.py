#!/usr/bin/env python3
"""Benchmark `weaver serve` through the same OpenAI-compatible surface opencode uses.

Stdlib only (urllib), so it runs with the repo's zero-dependency rule.

Probes, in order:
  1. GET /v1/models            - the picker opencode fills from /models
  2. POST non-streaming chat    - correctness + tok/s via `usage`
  3. POST streaming (SSE)       - TTFT (first content delta) + tok/s
  4. POST with `tools`          - tool_calls shape (informational: a tiny base
                                  checkpoint may answer in prose instead)

Exit 0 when 1-3 pass. The tools probe never fails the run; it reports.
"""
import json
import sys
import time
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8123/v1"


def get(path, base=BASE, timeout=30):
    req = urllib.request.Request(base + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def post(path, payload, base=BASE, timeout=600):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            dt = time.monotonic() - t0
            return r.status, json.loads(raw.decode()), dt
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {e.code} {path}: {raw[:500]}")


def post_stream(path, payload, base=BASE, timeout=600):
    """Returns (chunks, ttft_s, total_s). chunks = list of (t, json-or-'DONE')."""
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    chunks = []
    t0 = time.monotonic()
    ttft = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status} {path}")
        buf = b""
        while True:
            piece = r.read(1)
            if not piece:
                break
            buf += piece
            while b"\n\n" in buf:
                event, buf = buf.split(b"\n\n", 1)
                for line in event.decode(errors="replace").splitlines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        chunks.append((time.monotonic() - t0, "DONE"))
                    else:
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        now = time.monotonic() - t0
                        # TTFT = first event carrying content or tool_calls.
                        if ttft is None:
                            try:
                                d = obj["choices"][0].get("delta", {})
                                if d.get("content") or d.get("tool_calls"):
                                    ttft = now
                            except (KeyError, IndexError):
                                pass
                        chunks.append((now, obj))
    return chunks, (ttft or 0.0), time.monotonic() - t0


def main():
    base = sys.argv[sys.argv.index("--base-url") + 1] if "--base-url" in sys.argv else BASE
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "Qwen2.5-0.5B"
    max_tokens = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 64
    prompt = "Write a one-sentence haiku about packet routing."
    if "--prompt" in sys.argv:
        prompt = sys.argv[sys.argv.index("--prompt") + 1]

    fails = 0

    # 1. models
    status, models = get("/models", base)
    rows = models.get("data", [])
    print(f"MODELS status={status} count={len(rows)}")
    for m in rows:
        print(f"  {m.get('id')} ctx={m.get('context_length')} max_out={m.get('max_completion_tokens')}")
    ids = [m.get("id") for m in rows]
    if model not in ids:
        print(f"BENCH models=FAIL want={model} present={ids}")
        fails += 1
    else:
        print(f"BENCH models=PASS want={model}")

    # 2. non-streaming
    t0 = time.monotonic()
    try:
        status, body, dt = post(
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
            },
            base,
        )
        usage = body.get("usage", {})
        ch = body.get("choices", [{}])[0]
        msg = ch.get("message") or {}
        text = msg.get("content") or ""
        ct, pt, tt = usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0), usage.get("total_tokens", -1)
        # Schema checks: the harness bills on usage, so totals must add up and
        # the message must look like an assistant turn.
        assert body.get("object") == "chat.completion", f"object={body.get('object')!r}"
        assert msg.get("role") == "assistant", f"role={msg.get('role')!r}"
        assert ch.get("finish_reason") in ("stop", "length", "tool_calls"), f"finish={ch.get('finish_reason')!r}"
        assert tt == pt + ct, f"usage total {tt} != {pt}+{ct}"
        assert isinstance(text, str) and len(text) > 0, "empty content"
        text.encode("utf-8")
        tps = ct / dt if dt > 0 and ct else 0
        print(f"NONSTREAM status={status} finish={ch.get('finish_reason')} prompt={pt} completion={ct} wall={dt:.2f}s tok_s={tps:.2f}")
        print(f"  reply: {text[:200]!r}")
        print(f"BENCH nonstream=PASS tok_s={tps:.2f}")
    except Exception as e:
        print(f"BENCH nonstream=FAIL {e}")
        fails += 1

    # 3. streaming
    try:
        chunks, ttft, total = post_stream(
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            base,
        )
        n_content = 0
        finish = None
        seen_done = any(c == "DONE" for _, c in chunks)
        stream_usage = {}
        saw_role = False
        for _, c in chunks:
            if not isinstance(c, dict):
                continue
            if isinstance(c.get("usage"), dict) and c["usage"].get("completion_tokens"):
                stream_usage = c["usage"]
            try:
                ch = (c.get("choices") or [{}])[0]
                d = ch.get("delta", {})
                if d.get("role") == "assistant":
                    saw_role = True
                if d.get("content"):
                    n_content += 1
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
            except (KeyError, IndexError):
                pass
        # Exact tokens when the server reports usage; otherwise chunk count.
        sct = stream_usage.get("completion_tokens", 0)
        basis, unit = (sct, "tok") if sct else (n_content, "delta")
        tps = basis / (total - ttft) if total > ttft and basis else 0
        assert seen_done, "stream did not end with [DONE]"
        assert saw_role, "no role delta in stream"
        assert finish in ("stop", "length", "tool_calls"), f"finish={finish!r}"
        assert n_content > 0, "no content deltas"
        if sct:
            assert stream_usage.get("total_tokens", -1) == stream_usage.get("prompt_tokens", 0) + sct, f"stream usage {stream_usage} does not add up"
        print(f"STREAM events={len(chunks)} content_deltas={n_content} finish={finish} ttft={ttft:.2f}s wall={total:.2f}s {unit}_s={tps:.2f} usage={stream_usage or 'n/a'}")
        print(f"BENCH stream=PASS ttft_s={ttft:.2f} {unit}_s={tps:.2f}")
    except Exception as e:
        print(f"BENCH stream=FAIL {e}")
        fails += 1

    # 4. tools (informational)
    try:
        status, body, _ = post(
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "What is 12 * 13? Use the calculator tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "description": "Multiply two numbers",
                            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
                        },
                    }
                ],
                "max_tokens": max_tokens,
                "temperature": 0,
            },
            base,
        )
        ch = body.get("choices", [{}])[0]
        msg = ch.get("message", {})
        calls = msg.get("tool_calls", [])
        print(f"TOOLS finish={ch.get('finish_reason')} calls={len(calls)} content={str(msg.get('content'))[:120]!r}")
        shape_ok = True
        for c in calls:
            f = (c.get("function") or {})
            try:
                json.loads(f.get("arguments", ""))
            except (json.JSONDecodeError, TypeError):
                shape_ok = False
            shape_ok = shape_ok and c.get("type") == "function" and bool(f.get("name")) and bool(c.get("id"))
            print(f"  call0: {json.dumps(c)[:200]} shape_ok={shape_ok}")
        print(f"BENCH tools={'PASS' if calls and shape_ok else 'WARN-no-tool-call'} (informational)")
    except Exception as e:
        print(f"BENCH tools=WARN {e} (informational)")

    print(f"VERDICT: {'PASS' if fails == 0 else 'FAIL'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
