#!/usr/bin/env python3
"""Replay an agent-shaped session against `weaver serve` and check every answer.

Each turn appends what a coding agent appends: a tool call (`read_file`), its
result (a real source file from this repo), and a question whose answer the
script knows (the first `fn` the file defines), plus a two-sentence summary so
each turn decodes enough tokens to time. The context grows turn by turn,
the way an agent's does, and every request re-sends the whole conversation, so
the server's prefix resume is exercised too.

Per turn it prints the context size, time to first token, decode tok/s and
whether the answer was right. Stdlib only.

    python3 bench/agent_soak.py --port 8123 --turns 16
    python3 bench/agent_soak.py --port 8123 --target-tokens 60000 --json out.json

Exit 0 when every request succeeded; wrong answers are reported, not fatal
(a model can misread a file), but are counted so two configurations can be
compared.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FN = re.compile(r"^\s*(?:pub(?:\([a-z]+\))?\s+)?(?:unsafe\s+)?fn\s+([a-z_][a-z0-9_]*)", re.M)


def files(max_bytes):
    """Rust sources with at least one fn, sorted by path so runs are identical."""
    out = []
    for d, _, names in os.walk(os.path.join(ROOT, "crates")):
        if "/target" in d:
            continue
        for n in sorted(names):
            if not n.endswith(".rs"):
                continue
            p = os.path.join(d, n)
            text = open(p, encoding="utf-8", errors="replace").read()
            m = FN.search(text)
            if m and 2000 <= len(text) <= max_bytes:
                out.append((os.path.relpath(p, ROOT), text, m.group(1)))
    out.sort()
    return out


def stream_chat(base, payload, timeout):
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    text.append(piece)
    return "".join(text), ttft, time.monotonic() - t0, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--model", default=None, help="id from /v1/models (default: the first)")
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--target-tokens", type=int, default=60000, help="stop once the prompt reaches this")
    ap.add_argument("--max-file-bytes", type=int, default=24000)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--json", default=None, help="write per-turn records here")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}/v1"

    with urllib.request.urlopen(base + "/models", timeout=30) as r:
        models = json.loads(r.read().decode())["data"]
    model = a.model or models[0]["id"]

    msgs = [
        {
            "role": "system",
            "content": "You are a coding agent working in a Rust repository. You read files "
            "with the read_file tool and answer questions about them exactly and briefly.",
        }
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    recs = []
    ok_n = 0
    for t, (path, text, want) in enumerate(files(a.max_file_bytes)[: a.turns]):
        msgs.append({"role": "user", "content": f"Open {path}."})
        cid = f"call_{t}"
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": text})
        msgs.append(
            {
                "role": "user",
                "content": f"What is the name of the first function defined in {path}? "
                "Start your reply with the bare name on its own line, then say in two sentences "
                "what the file is for.",
            }
        )
        payload = {
            "model": model,
            "messages": msgs,
            "tools": tools,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "max_tokens": a.max_tokens,
        }
        try:
            reply, ttft, wall, usage = stream_chat(base, payload, a.timeout)
        except Exception as e:  # a failed request is the thing this run looks for
            print(f"turn {t:2d} FAILED: {e}", flush=True)
            sys.exit(1)
        got = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", reply)
        right = want in got[:6]
        ok_n += right
        ptok = (usage or {}).get("prompt_tokens", 0)
        ctok = (usage or {}).get("completion_tokens", 0)
        dec = (ctok - 1) / (wall - ttft) if ttft and ctok > 1 and wall > ttft else 0.0
        rec = dict(turn=t, path=path, prompt_tokens=ptok, completion_tokens=ctok, ttft_s=ttft, wall_s=wall,
                   decode_tok_s=dec, want=want, reply=reply.strip()[:80], right=right)
        recs.append(rec)
        print(
            f"turn {t:2d} ctx {ptok:6d}  ttft {ttft or 0:6.1f}s  decode {dec:5.1f} tok/s  "
            f"{'ok ' if right else 'BAD'} want {want!r} got {reply.strip()[:40]!r}",
            flush=True,
        )
        msgs.append({"role": "assistant", "content": reply})
        if ptok >= a.target_tokens:
            break
    n = len(recs)
    decs = [r["decode_tok_s"] for r in recs if r["decode_tok_s"] > 0]
    print(f"SOAK turns={n} right={ok_n}/{n} final_ctx={recs[-1]['prompt_tokens'] if recs else 0} "
          f"decode_mean={sum(decs) / max(len(decs), 1):.2f} total_s={sum(r['wall_s'] for r in recs):.0f}")
    if a.json:
        json.dump(recs, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
