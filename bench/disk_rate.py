#!/usr/bin/env python3
"""Measure disk read bytes per token, for a command that generates tokens.

The head-to-head against llama.cpp is not a tok/s comparison on its own. Both
engines are reading a model that does not fit in this box's RAM, and they get
there differently:

  * llama.cpp mmaps the model and reads it through the page cache. It gets a
    model it cannot hold by letting the kernel hold it -- which works only while
    the page cache has room, and which is why a cold run and a warm run are
    not the same experiment.
  * Weaver reads its expert container with `O_DIRECT`, so the page cache is not
    involved and the bytes come off the drive at a rate the engine controls.

So the number that says which is better in this niche is not tok/s, it is
**bytes read from the drive per token generated**. That is what a drive-limited
engine is actually competing on, and it is comparable across the two.

    python3 bench/disk_rate.py -- ./target/release/bench_a2 ...
    python3 bench/disk_rate.py -- /tmp/llama-cpp/build/bin/llama-bench ...
"""
import argparse
import os
import subprocess
import sys
import time


def nvme_read_bytes():
    """Bytes read from the device since boot, summed over its partitions."""
    total = 0
    with open("/proc/diskstats") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            name = parts[2]
            # The whole-device node (nvme0n1) and its partitions (nvme0n1p1)
            # would double-count; take the whole device only.
            if not name.startswith("nvme0n1") or "p" in name:
                continue
            total += int(parts[5]) * 512  # sectors read
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("usage: disk_rate.py -- CMD...", file=sys.stderr)
        return 2

    label = args.label or cmd[0]
    before = nvme_read_bytes()
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    after = nvme_read_bytes()

    read = after - before
    print(f"--- {label} ---", file=sys.stderr)
    print(f"  wall         {dt:.1f}s", file=sys.stderr)
    print(f"  disk read    {read / 2**30:.2f} GiB  ({read / 2**20:.0f} MiB)", file=sys.stderr)
    print(f"  disk rate    {read / 2**30 / max(dt, 1e-9):.2f} GiB/s", file=sys.stderr)
    if proc.stdout:
        print(proc.stdout, end="", file=sys.stderr)
    if proc.returncode != 0:
        print(f"  (command exited {proc.returncode})", file=sys.stderr)
        if proc.stderr:
            print(proc.stderr[-2000:], file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
