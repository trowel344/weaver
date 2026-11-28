#!/usr/bin/env python3
"""Expert cache hit rate as a function of slot count, from a decode trace.

`bench_a2` writes a decode-only trace (`WEAVER_A2_TRACE=<file>`, one
`layer expert` line per demand access). This turns it into the LRU curve the
engine cannot measure on its own, because 8 GiB of VRAM runs out at ~3,800
1.6 MiB slots:

  * **stack distance** — for every access, the number of *distinct* experts
    touched since the previous access to the same one. A plain LRU with `C`
    slots hits exactly when that distance is below `C`, so counting distances
    once answers every slot count at once, with no eviction simulation and no
    GPU.
  * this is the *steady-state* curve: first touches (compulsory misses) are
    counted, but a 128-token run also pays them once, so the curve reads a
    little optimistic against a short run and matches a long one.

    python3 bench/slot_curve.py TRACE --slots 950,1905,3810,5000,10240 \
        --blob 1671680,1376256,983040

Blob sizes are the container's current int4 stride, then what int3 (3.5 bits,
f16 scale per 32) and int2 (2.5 bits) would make of the same expert.
"""
import argparse
import bisect
import sys


def load(path):
    with open(path) as f:
        return [tuple(map(int, line.split())) for line in f if line.strip()]


def stack_distances(trace):
    """Distinct experts touched since each expert's previous access."""
    n = len(trace)
    bit = [0] * (n + 1)
    last = {}
    out = [n] * n  # n = "never seen", i.e. a compulsory miss at any capacity

    def add(i, v):
        i += 1
        while i <= n:
            bit[i] += v
            i += i & -i

    def upto(i):  # sum of [0, i)
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    for i, key in enumerate(trace):
        p = last.get(key)
        if p is not None:
            out[i] = upto(i) - upto(p + 1)
            add(p, -1)
        add(i, 1)
        last[key] = i
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--slots", default="950,1905,3810,5000,7620,9000,10240")
    ap.add_argument("--blob", default="1671680")
    ap.add_argument("--tokens", type=int, default=None, help="decode tokens in the trace")
    args = ap.parse_args()

    trace = load(args.trace)
    tokens = args.tokens or len(trace) // (40 * 8)
    caps = [int(v) for v in args.slots.split(",")]
    blobs = [int(v) for v in args.blob.split(",")]
    dist = stack_distances(trace)
    sorted_d = sorted(dist)

    head = f"{'slots':>6} {'hit%':>5} {'miss/tok':>8}"
    for b in blobs:
        head += f" {'MiB/tok @' + str(round(b / 2**20, 2)):>17}"
    head += "  vram GiB (first blob)"
    print(f"# {args.trace}: {tokens} decode tokens, {len(trace)} accesses, "
          f"{len(set(trace))} distinct experts")
    print(head)
    # Hit rate at capacity C is the share of distances below C; the list is
    # sorted, so a binary search gives it without replaying.
    for cap in caps:
        hits = bisect.bisect_left(sorted_d, cap)
        per_tok = (len(trace) - hits) / tokens
        row = f"{cap:>6} {100 * hits / len(trace):>5.1f} {per_tok:>8.1f}"
        for b in blobs:
            row += f" {per_tok * b / 2**20:>17.1f}"
        row += f"  {cap * blobs[0] / 2**30:>6.1f}"
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
