#!/usr/bin/env python3
"""Write dequantization fixtures for crates/weaver-model/src/gguf.rs.

For every ggml tensor type 0..=42 this writes target/gguf_ref/<TYPE>.bin (raw
block bytes) and <TYPE>.f32 (reference output, little-endian f32). The Rust
test `dequant_matches_gguf_py_reference` compares against them.

Oracle: llama.cpp's gguf-py (`gguf.quants.dequantize`). Raw bytes come from a
real tensor in the GGUF files below when one of that type exists, else from
gguf-py `quantize` of random data, else random blocks. Types gguf-py has no
dequantizer for (Q8_1, Q8_K, I8..I64, F64, Q1_0, Q2_0) use a numpy transcription
of the C reference in ggml-quants.c.

Run with:  python3 -P bench/gguf_ref.py     (-P keeps the user site, where numpy lives)
"""
import glob, os, struct, sys
import numpy as np

LLAMA = os.path.expanduser("~/llama.cpp/gguf-py")
sys.path.insert(0, LLAMA)
from gguf.quants import dequantize, quantize  # noqa: E402
from gguf import GGMLQuantizationType as T, GGML_QUANT_SIZES  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "gguf_ref")
os.makedirs(OUT, exist_ok=True)
HUB = os.path.expanduser("~/.cache/huggingface/hub")
FILES = glob.glob(HUB + "/models--unsloth--Inkling-2-Mini-GGUF/snapshots/*/*.gguf") + \
        glob.glob(HUB + "/models--bartowski--Ornith-1.5-35B-A3B-GGUF/snapshots/*/*.gguf")

# Sizes from ggml-common.h (gguf-py's Q8_1 entry is off).
SIZES = {t.value: GGML_QUANT_SIZES[t] for t in T if t.value in GGML_QUANT_SIZES}
SIZES[9] = (32, 36)
SIZES[24] = (1, 1); SIZES[25] = (1, 2); SIZES[26] = (1, 4); SIZES[27] = (1, 8); SIZES[28] = (1, 8)
SIZES[41] = (128, 18)
SIZES[42] = (64, 18)
NAMES = {t.value: t.name for t in T}
NAMES[42] = "Q2_0"

# --- minimal GGUF tensor lister (gguf-py's reader rejects type 42) -------------
def list_tensors(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    assert f.read(4) == b"GGUF"
    ver, = rd("I"); nt, nkv = rd("QQ")
    def s():
        n, = rd("Q"); return f.read(n).decode("utf8", "replace")
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def val(t):
        if t == 8: return s()
        if t == 9:
            et, = rd("I"); n, = rd("Q")
            if et in sizes: f.seek(sizes[et] * n, 1)
            else:
                for _ in range(n): val(et)
            return None
        f.seek(sizes[t], 1)
        return None
    align = 32
    for _ in range(nkv):
        k = s(); t, = rd("I")
        if k == "general.alignment":
            align, = rd("I")
        else:
            val(t)
    ts = []
    for _ in range(nt):
        name = s(); nd, = rd("I"); dims = rd("Q" * nd); ty, off = rd("IQ")
        ts.append((name, dims, ty, off))
    start = (f.tell() + align - 1) // align * align
    return ts, start

def real_sample(ty, nbytes=4096):
    be, bb = SIZES[ty]
    nblk = max(2, nbytes // bb)
    for p in FILES:
        ts, start = list_tensors(p)
        for name, dims, t, off in ts:
            n = int(np.prod(dims))
            if t == ty and n // be >= nblk:
                # skip the first blocks of a tensor sometimes zero; take from 1/3 in
                skip = (n // be // 3) // 1
                skip = min(skip, n // be - nblk)
                with open(p, "rb") as f:
                    f.seek(start + off + skip * bb)
                    return np.frombuffer(f.read(nblk * bb), dtype=np.uint8).reshape(nblk, bb).copy(), \
                        f"real:{os.path.basename(p)[:24]}:{name}"
    return None

rng = np.random.default_rng(1234)

def f16_bytes(vals):
    return np.asarray(vals, dtype=np.float16).view(np.uint8).reshape(-1, 2)

def random_blocks(ty, nblk=16):
    be, bb = SIZES[ty]
    raw = rng.integers(0, 256, (nblk, bb), dtype=np.uint8)
    # keep f16 scale fields finite and modest so results are comparable
    fields = {10: [80, 82], 11: [108], 21: [0], 20: [0], 42: [0], 41: [0], 9: [0, 2], 35: [64], 34: [52],
              2: [0], 3: [0, 2], 6: [0], 7: [0, 2], 8: [0], 12: [0, 2], 13: [0, 2], 14: [208],
              16: [0], 17: [0], 18: [0], 19: [0], 22: [0], 23: [0]}.get(ty, [])
    for o in fields:
        raw[:, o:o + 2] = f16_bytes(rng.uniform(-2, 2, nblk).astype(np.float16))
    if ty == 39:
        raw[:, 0] = rng.integers(100, 140, nblk, dtype=np.uint8)
    if ty == 40:
        raw[:, :4] = rng.integers(8, 120, (nblk, 4), dtype=np.uint8)
    if ty == 29:  # IQ1_M: scale f16 is spread over the top nibbles of 4 u16
        sc = raw[:, 48:56].copy().view(np.uint16)
        h = f16_bytes(rng.uniform(0.01, 2, nblk).astype(np.float16)).view(np.uint16).reshape(-1)
        for i in range(4):
            sc[:, i] = (sc[:, i] & 0x0fff) | (((h >> (4 * i)) & 0xf) << 12).astype(np.uint16)
        raw[:, 48:56] = sc.view(np.uint8)
    if ty == 15:
        raw[:, :4] = np.asarray(rng.uniform(-1, 1, nblk), dtype=np.float32).view(np.uint8).reshape(-1, 4)
    return raw

def numpy_ref(ty, raw):
    """Independent numpy transcription of ggml-quants.c for types gguf-py lacks."""
    n = raw.shape[0]
    if ty in (24, 25, 26, 27, 28):
        dt = {24: np.int8, 25: np.int16, 26: np.int32, 27: np.int64, 28: np.float64}[ty]
        return raw.reshape(-1).view(dt).astype(np.float32)
    if ty == 9:
        d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
        return (d * raw[:, 4:36].view(np.int8).astype(np.float32)).reshape(-1)
    if ty == 15:
        d = raw[:, 0:4].copy().view(np.float32)
        return (d * raw[:, 4:260].view(np.int8).astype(np.float32)).reshape(-1)
    if ty == 41:
        d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
        bits = np.unpackbits(raw[:, 2:18], axis=1, bitorder="little")
        return (np.where(bits == 1, d, -d)).astype(np.float32).reshape(-1)
    if ty == 42:
        d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
        q = raw[:, 2:18]
        v = np.stack([(q >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(n, 64).astype(np.int32)
        return ((v - 1).astype(np.float32) * d).reshape(-1)
    raise KeyError(ty)

rows = []
for ty in sorted(SIZES):
    name = NAMES[ty]
    be, bb = SIZES[ty]
    src = None
    got = real_sample(ty)
    if got:
        raw, src = got
    elif ty in (0, 1, 2, 3, 6, 7, 8, 30, 34, 35, 39):
        be_n = max(be, 1) * 16
        raw = quantize(rng.standard_normal((16, max(be, 32))).astype(np.float32), T(ty))
        raw = np.ascontiguousarray(raw).view(np.uint8).reshape(-1, bb)
        src = "gguf-py quantize(random)"
    else:
        raw = random_blocks(ty)
        src = "random blocks"
    raw = np.ascontiguousarray(raw.reshape(-1, bb))
    try:
        ref = dequantize(raw, T(ty)).reshape(-1).astype(np.float32)
        oracle = "gguf-py"
    except (NotImplementedError, ValueError):
        ref = numpy_ref(ty, raw)
        oracle = "numpy(C spec)"
    assert ref.size == raw.shape[0] * be, (name, ref.size)
    raw.tofile(os.path.join(OUT, name + ".bin"))
    ref.astype("<f4").tofile(os.path.join(OUT, name + ".f32"))
    rows.append((ty, name, src, oracle, raw.shape[0] * be))
for r in rows:
    print("%2d %-8s %-70s %-14s n=%d" % r)
