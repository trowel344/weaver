#!/usr/bin/env python3
"""Evict one file from the page cache, without root.

`/proc/sys/vm/drop_caches` needs root, but `POSIX_FADV_DONTNEED` on a file's
own pages does not: the kernel drops that file's clean page cache and leaves
the rest of the box alone.

This matters for the head-to-head against llama.cpp. llama.cpp reads its
weights through the page cache -- that is how it gets a model that does not fit
in RAM onto a machine with 15 GiB of it -- so a warm cache is not a neutral
starting point for it, it is the mechanism it depends on. Weaver reads its
expert container with `O_DIRECT`, so the page cache is not involved at all.

Measuring the warm case would flatter llama.cpp and measuring the cold case
would flatter neither equally; the honest number is the cold one, for both.

    python3 bench/evict_cache.py /tmp/gguf/Qwen3-30B-A3B-Q4_K_M.gguf
"""
import ctypes
import os
import sys

# Linux x86_64: syscall 221 is posix_fadvise, and DONTNEED is 4.
SYS_POSIX_FADVISE = 221
POSIX_FADV_DONTNEED = 4

libc = ctypes.CDLL("libc.so.6", use_errno=True)


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        rc = libc.syscall(
            ctypes.c_long(SYS_POSIX_FADVISE),
            ctypes.c_int(fd),
            ctypes.c_long(0),
            ctypes.c_long(0),
            ctypes.c_int(POSIX_FADV_DONTNEED),
        )
        if rc != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"posix_fadvise(DONTNEED) on {path}: {os.strerror(err)}")
    finally:
        os.close(fd)


def main():
    if len(sys.argv) < 2:
        print("usage: evict_cache.py FILE [FILE...]", file=sys.stderr)
        return 2
    for p in sys.argv[1:]:
        if not os.path.exists(p):
            print(f"{p}: does not exist", file=sys.stderr)
            continue
        before = os.stat(p)
        evict(p)
        print(f"evicted {p} ({before.st_size / 2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
