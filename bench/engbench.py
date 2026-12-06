#!/usr/bin/env python3
"""Engineering bench for `weaver serve`.

Hard problems across electrical, mechanical, materials, civil, chemical,
aerospace, control and manufacturing engineering, plus open design prompts
graded against a rubric. Numeric tasks carry a checkable answer, so a run is
reproducible without a human in the loop; design tasks are reported for
review and optionally scored by a judge model.

Stdlib only, like the rest of bench/.

    ./target/release/weaver serve --port 8123
    python3 bench/engbench.py --model Inkling-2-Mini-UD-IQ2_XXS
    python3 bench/engbench.py --only electrical,mechanical --limit 4
    python3 bench/engbench.py --judge-model <id>          # rubric scoring
    python3 bench/engbench.py --list

Every run writes JSON plus one markdown file per task under
bench/engbench-runs/<UTC stamp>/. Reasoning is captured separately from the
answer so a model's thinking is visible even when its answer is wrong.
"""
import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def list_models(base):
    with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=30) as r:
        return [m.get("id") for m in json.loads(r.read().decode()).get("data", [])]


def stream_chat(base, model, prompt, max_tokens, temperature, timeout):
    """One streaming completion. Returns reasoning and answer separately."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.monotonic()
    first_reason = first_content = None
    reasoning, content = [], []
    finish, usage = None, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    raise RuntimeError(str(obj["error"])[:400])
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("reasoning_content")
                    if piece:
                        reasoning.append(piece)
                        if first_reason is None:
                            first_reason = time.monotonic() - t0
                    piece = delta.get("content")
                    if piece:
                        content.append(piece)
                        if first_content is None:
                            first_content = time.monotonic() - t0
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {e.code}: {detail}")
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "first_reason": first_reason,
        "first_content": first_content,
        "total": time.monotonic() - t0,
        "finish": finish or "?",
        "usage": usage or {},
    }


def judge(base, model, task, answer, timeout):
    rubric = "\n".join(f"- {r}" for r in task.get("rubric", []))
    prompt = (
        "You are a strict senior engineer grading a design answer.\n\n"
        f"Problem:\n{task['prompt']}\n\nRubric:\n{rubric}\n\n"
        f"Answer:\n{answer}\n\n"
        'Reply with JSON only: {"score": 0, "missing": ["..."], "why": "one sentence"} '
        "where score is 0-5 and 5 means every rubric item is covered concretely."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 600,
        "temperature": 0,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode())
    message = obj["choices"][0]["message"]
    # A thinking model may put the verdict in either field.
    text = (message.get("content") or "").strip()
    text = text or (message.get("reasoning_content") or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    # A thinking judge can run out of budget mid-JSON; the score is still there.
    score = re.search(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if score:
        value = float(score.group(1))
        return {"score": int(value) if value.is_integer() else value,
                "why": text[:300], "partial": True}
    return {"score": None, "why": text[:200]}


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------

def to_float(s):
    return float(s.replace(",", ""))


def grade(task, answer):
    """PASS when every check matches, FAIL otherwise, REVIEW for open tasks."""
    checks = task.get("checks") or []
    if not checks:
        return "REVIEW", ["open design: graded against the rubric"]
    span = answer
    at = answer.rfind("ANSWER:")
    if at >= 0:
        span = answer[at + len("ANSWER:"):]
    nums = [to_float(m) for m in NUM_RE.findall(span)]
    if not nums:
        nums = [to_float(m) for m in NUM_RE.findall(answer)]
    ok = True
    details = []
    for c in checks:
        if "expect" in c:
            want = float(c["expect"])
            tol = float(c.get("tol", 0.02))
            alts = [want] + [float(v) for v in c.get("alts", [])]
            hit = any(abs(n - w) <= tol * abs(w) for n in nums for w in alts)
            seen = ", ".join(f"{n:g}" for n in nums[:8]) or "no number"
            details.append(
                f"{'ok' if hit else 'miss'} {want:g} {c.get('unit', '')} (saw {seen})"
            )
            ok = ok and hit
        elif "terms" in c:
            missing = [t for t in c["terms"] if t.lower() not in answer.lower()]
            hit = not missing
            details.append(
                f"{'ok' if hit else 'miss'} terms {c['terms']} (missing: {missing})"
            )
            ok = ok and hit
    return ("PASS" if ok else "FAIL"), details


def fmt_t(x):
    return "-" if x is None else f"{x:.1f}s"


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8123/v1")
    ap.add_argument("--model", help="model id; defaults to the first /v1/models entry")
    ap.add_argument("--tasks", default=str(HERE / "engbench_tasks.json"))
    ap.add_argument("--out", default=str(HERE / "engbench-runs"))
    ap.add_argument("--only", help="comma-separated task ids or disciplines")
    ap.add_argument("--limit", type=int, help="stop after N tasks")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="reasoning and answer share this budget; design tasks "
                         "think for thousands of tokens before answering", )
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--judge-model", help="grade REVIEW tasks with this model")
    ap.add_argument("--require-reasoning", action="store_true",
                    help="count a task as failed when the server streamed none")
    ap.add_argument("--list", action="store_true", help="list tasks and exit")
    args = ap.parse_args()

    suite = json.loads(Path(args.tasks).read_text())
    tasks = suite["tasks"]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        tasks = [t for t in tasks if t["id"] in wanted or t["discipline"] in wanted]
    if args.limit:
        tasks = tasks[: args.limit]

    if args.list:
        for t in tasks:
            kind = "check" if t.get("checks") else "review"
            print(f"{t['discipline']:<14} {t['difficulty']:<7} {kind:<7} {t['id']}")
        return 0
    if not tasks:
        print("no tasks matched", file=sys.stderr)
        return 1

    base = args.base_url.rstrip("/")
    model = args.model
    if not model:
        try:
            model = (list_models(base) or [None])[0]
        except Exception as e:
            print(f"cannot reach {base}: {e}", file=sys.stderr)
            return 1
    if not model:
        print("no model on the server", file=sys.stderr)
        return 1

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = Path(args.out) / stamp
    (outdir / "tasks").mkdir(parents=True, exist_ok=True)

    print(f"engbench {suite.get('version', 1)} · {len(tasks)} tasks · "
          f"model {model} · {base}")
    results = []
    for i, task in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task['id']} ({task['discipline']}) ...",
              flush=True)
        row = {
            "id": task["id"],
            "discipline": task["discipline"],
            "difficulty": task["difficulty"],
            "prompt": task["prompt"],
        }
        try:
            r = stream_chat(base, model, task["prompt"], args.max_tokens,
                            args.temperature, args.timeout)
        except Exception as e:  # a dead server should not lose the earlier rows
            print(f"  ERROR {e}")
            row.update(status="ERROR", detail=str(e), reasoning="", answer="")
            results.append(row)
            continue

        status, details = grade(task, r["content"])
        if r["finish"] == "length":
            status = "TRUNC"
        if args.require_reasoning and not r["reasoning"]:
            status = "NOREASON"
            details.append("server streamed no reasoning_content")
        row.update(
            status=status,
            detail="; ".join(details),
            reasoning=r["reasoning"],
            answer=r["content"],
            reasoned=bool(r["reasoning"]),
            first_reason=r["first_reason"],
            first_content=r["first_content"],
            total=r["total"],
            finish=r["finish"],
            usage=r["usage"],
        )
        if args.judge_model and status == "REVIEW":
            try:
                row["judge"] = judge(base, args.judge_model, task,
                                     r["content"], args.timeout)
            except Exception as e:
                row["judge"] = {"score": None, "why": f"judge failed: {e}"}
        results.append(row)

        note = ""
        if row.get("judge"):
            note = f"  judge={row['judge'].get('score')}"
        print(f"  {status:<8} think {fmt_t(r['first_reason']):>6} "
              f"answer {fmt_t(r['first_content']):>6} "
              f"total {r['total']:.1f}s{note}")
        if status in ("FAIL", "TRUNC"):
            print(f"  {row['detail']}")
        if status == "TRUNC":
            print("  hit --max-tokens; raise it (8192 is the server maximum)")

        path = outdir / "tasks" / f"{task['id']}.md"
        path.write_text(
            f"# {task['id']}\n\n"
            f"**{task['discipline']}** · {task['difficulty']} · **{status}**\n\n"
            f"## Prompt\n\n{task['prompt']}\n\n"
            f"## Reasoning\n\n{r['reasoning'] or '(none streamed)'}\n\n"
            f"## Answer\n\n{r['content'] or '(empty)'}\n"
        )

    # Summary -----------------------------------------------------------------
    by_disc = {}
    for row in results:
        by_disc.setdefault(row["discipline"], []).append(row)
    status_order = ["PASS", "FAIL", "TRUNC", "NOREASON", "REVIEW", "ERROR"]
    counts = {s: sum(1 for r in results if r["status"] == s) for s in status_order}
    firsts = [r["first_content"] for r in results
              if r.get("first_content") is not None]
    reasoned = sum(1 for r in results if r.get("reasoned"))

    lines = [
        "# Engineering bench",
        "",
        f"- model: `{model}`",
        f"- base: `{base}`",
        f"- tasks: {len(results)}",
        f"- streamed reasoning: {reasoned}/{len(results)}",
        f"- median time to first answer token: "
        f"{statistics.median(firsts):.1f}s" if firsts else "- no answer tokens",
        "",
        "| discipline | PASS | FAIL | TRUNC | REVIEW | other |",
        "|---|---|---|---|---|---|",
    ]
    for disc in sorted(by_disc):
        rows = by_disc[disc]
        p = sum(1 for r in rows if r["status"] == "PASS")
        f = sum(1 for r in rows if r["status"] == "FAIL")
        t = sum(1 for r in rows if r["status"] == "TRUNC")
        v = sum(1 for r in rows if r["status"] == "REVIEW")
        o = len(rows) - p - f - t - v
        lines.append(f"| {disc} | {p} | {f} | {t} | {v} | {o} |")
    lines += ["", "| task | discipline | status | think | answer | total |",
              "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['discipline']} | {r['status']} | "
            f"{fmt_t(r.get('first_reason'))} | {fmt_t(r.get('first_content'))} | "
            f"{r.get('total', 0):.1f}s |"
        )
    lines += ["", "## Details", ""]
    for r in results:
        detail = r.get("detail", "")
        lines.append(f"### {r['id']} — {r['status']}")
        lines.append("")
        if detail:
            lines.append(f"{detail}")
            lines.append("")
        if r.get("judge"):
            lines.append(f"judge: {json.dumps(r['judge'])}")
            lines.append("")
    (outdir / "report.md").write_text("\n".join(lines) + "\n")
    (outdir / "results.json").write_text(
        json.dumps({"model": model, "base": base, "stamp": stamp,
                    "results": results}, indent=2)
    )

    print()
    print("  ".join(f"{k} {v}" for k, v in counts.items() if v))
    print(f"results: {outdir}/report.md")
    bad = counts["FAIL"] + counts["TRUNC"] + counts["NOREASON"] + counts["ERROR"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
