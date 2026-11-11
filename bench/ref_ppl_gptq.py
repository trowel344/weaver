#!/usr/bin/env python3
"""GPTQ-class reference perplexity: the bar a 4-bit dense half is measured against.

`bench/ref_ppl.py` gives the f32 baseline and a plain round-to-nearest int4
number (quanto). This gives the number a *good* 4-bit implementation gives:
GPTQ, which picks each weight's rounding with the second-order information of
the layer's activations (the Hessian), instead of rounding each weight on its
own. If the dense half at 4 bits is going to be called "as good as the best one
out there", this is what it has to be compared with.

It needs `gptqmodel`, which is not a dependency of this repo and lives in its
own environment:

    /tmp/qref/bin/pip install gptqmodel
    PYTHONNOUSERSITE=1 /tmp/qref/bin/python bench/ref_ppl_gptq.py

(`PYTHONNOUSERSITE=1` because the user's site-packages carry a torchvision
built for a different torch than the one the venv installed.)

What it does:

1. Assembles a loadable model directory: the fixture's `config.json` and
   `model.safetensors` (the *same weights* the f32 baseline was measured on)
   plus the tokenizer from the HuggingFace hub cache, which the fixture does
   not ship.
2. Quantizes with GPTQ: 4 bits, group size 128, symmetric, act-order on, the
   standard recipe. Calibration is `--nsamples` random 2048-token windows of
   the wikitext-2 *train* split, seed 0.
3. Scores the *same* tokens the f32 baseline scored: the ids in
   `<model>/ppl_tokens.bin`, written by `bench/ref_ppl.py`. Reading the ids
   rather than re-tokenizing means a tokenizer version difference cannot make
   the two numbers incomparable.
4. Writes the result as JSON, and optionally the quantized checkpoint.

What it does *not* do: quantize the embedding table. GPTQ leaves the token
table and the (tied) output head in f32, while Weaver's dense 4-bit path
quantizes the tied table as well. The comparison in `bench/QUALITY.md` says so.
"""
import argparse
import json
import os
import random
import shutil
import sys
import tempfile

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch

# `score_nll` is shared with `bench/ref_ppl.py` so the two scripts cannot drift
# apart in how a perplexity is computed -- the GPTQ number is only meaningful
# against the f32 number if the arithmetic is the same.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATASET_REPO = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"

# The HuggingFace cache root, captured before anything can change it.
_HF_HOME = os.environ.get("HF_HOME") or os.path.join(
    os.path.expanduser("~"), ".cache", "huggingface"
)


def hub_dir():
    # Captured at import time, before `gptqmodel` is imported: gptqmodel pulls in
    # `tokenicer`, which *defaults* `HF_HOME` to its own directory if the
    # environment does not already set it -- and then the real hub cache is
    # invisible to the dataset and tokenizer lookups below.
    root = _HF_HOME
    return os.path.join(root, "hub")


def find_tokenizer_dir(model_dir):
    """A directory holding `tokenizer.json`, from the hub cache."""
    local = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(local):
        return model_dir
    base = os.path.join(hub_dir(), "models--Qwen--Qwen2.5-0.5B", "snapshots")
    if os.path.isdir(base):
        for snap in sorted(os.listdir(base)):
            d = os.path.join(base, snap)
            if os.path.exists(os.path.join(d, "tokenizer.json")):
                return d
    raise SystemExit(f"no tokenizer found for {model_dir}; pass --tokenizer DIR")


def stage_source(model_dir, tokenizer_dir, work):
    """A directory with the fixture's weights and the tokenizer, for the loader."""
    os.makedirs(work, exist_ok=True)
    for name in ["config.json", "model.safetensors"]:
        src = os.path.join(model_dir, name)
        dst = os.path.join(work, name)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        src = os.path.join(tokenizer_dir, name)
        if os.path.exists(src):
            dst = os.path.join(work, name)
            if not os.path.exists(dst):
                shutil.copy(src, dst)
    return work


def train_split():
    """The wikitext-2 *train* split, as a list of text rows.

    `load_dataset(repo, config)` is tried first, but it only works offline
    when the installed `datasets` version happens to understand the local
    cache layout. When it does not (a newer `datasets` against an older
    cache), the *parquet* files in the HuggingFace hub cache are read
    directly -- same bytes, same split, no network.
    """
    from datasets import load_dataset

    try:
        ds = load_dataset(DATASET_REPO, DATASET_CONFIG, split="train")
        return list(ds["text"]), "load_dataset"
    except Exception as exc:
        print(f"load_dataset failed ({exc}); falling back to the hub cache", flush=True)

    import glob

    pat = os.path.join(
        hub_dir(),
        "datasets--Salesforce--wikitext",
        "snapshots",
        "*",
        DATASET_CONFIG,
        "train-*.parquet",
    )
    files = sorted(glob.glob(pat))
    if not files:
        raise SystemExit(
            f"no cached parquet for {DATASET_REPO}/{DATASET_CONFIG} under {hub_dir()}"
        )
    ds = load_dataset("parquet", data_files=files, split="train")
    return list(ds["text"]), f"parquet cache ({len(files)} file(s))"


def calibration(nsamples, seqlen, seed):
    """`nsamples` random windows of the wikitext-2 *train* split."""
    from transformers import AutoTokenizer

    rows, how = train_split()
    text = "\n\n".join(t for t in rows if t.strip())
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    ids = tok(text, return_tensors="pt").input_ids[0]
    rng = random.Random(seed)
    out = []
    for _ in range(nsamples):
        i = rng.randint(0, max(0, ids.numel() - seqlen - 1))
        out.append({"input_ids": ids[i : i + seqlen]})
    print(
        f"calibration source: {DATASET_REPO}/{DATASET_CONFIG}/train [{how}], "
        f"{len(text)} chars, {ids.numel()} tokens",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="target/hf/Qwen2.5-0.5B")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--nsamples", type=int, default=256)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--desc-act", type=int, default=1)
    ap.add_argument("--sym", type=int, default=1)
    # gptqmodel's own GPTQ default is 0.05, which is what the reference runs
    # used; it is a flag so the number can be reproduced exactly.
    ap.add_argument("--damp-percent", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--ids", default=None, help="token ids to score (default <model>/ppl_tokens.bin)")
    ap.add_argument("--save", default=None, help="write the quantized checkpoint here")
    ap.add_argument("--out", default=None, help="result JSON")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model)
    tok_dir = args.tokenizer or find_tokenizer_dir(model_dir)
    work = tempfile.mkdtemp(prefix="gptq-src-")
    src = stage_source(model_dir, tok_dir, work)
    print(f"source: {src}")

    from gptqmodel import GPTQModel, QuantizeConfig

    qc = QuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        desc_act=bool(args.desc_act),
        sym=bool(args.sym),
        damp_percent=args.damp_percent,
    )
    print(f"quantize config: {qc}")
    model = GPTQModel.load(src, quantize_config=qc, device=args.device)
    print("loaded; calibrating...", flush=True)
    calib = calibration(args.nsamples, args.seqlen, args.seed)
    print(f"calibration: {len(calib)} samples of {args.seqlen} tokens", flush=True)
    model.quantize(calib)
    print("quantized", flush=True)

    save_dir = args.save or os.path.join(work, "quantized")
    model.save(save_dir)
    print(f"saved quantized checkpoint to {save_dir}")

    # ---- score ----------------------------------------------------------
    # The quantized model is loaded again from the checkpoint: the quantizer
    # leaves layers on meta tensors and the host, and the checkpoint is the
    # artifact the number is about anyway.
    model = GPTQModel.load(save_dir, device=args.device)
    ids_path = args.ids or os.path.join(model_dir, "ppl_tokens.bin")
    with open(ids_path, "rb") as f:
        raw = f.read()
    ids = torch.tensor(
        [int.from_bytes(raw[i : i + 4], "little") for i in range(0, min(len(raw), args.tokens * 4), 4)],
        dtype=torch.long,
    )
    print(f"scoring {ids.numel()} tokens")
    with torch.no_grad():
        out = model(input_ids=ids.view(1, -1).to(args.device), use_cache=False)
    # Chunked, for the same reason as `bench/ref_ppl.py`: a full f64
    # log-softmax over 2047 x 151936 is 2.5 GB of intermediate and OOMs an
    # 8 GiB card that already has the quantized model resident.
    from ref_ppl import score_nll

    nll_sum, nll_count = score_nll(out.logits.float(), ids)
    nll_mean = nll_sum / nll_count
    ppl = float(torch.exp(torch.tensor(nll_mean)).item())

    result = {
        "model": model_dir,
        "quant": "gptq",
        "bits": args.bits,
        "group_size": args.group_size,
        "desc_act": bool(args.desc_act),
        "sym": bool(args.sym),
        "damp_percent": args.damp_percent,
        "calibration": {
            "source": f"{DATASET_REPO}/{DATASET_CONFIG}/train",
            "nsamples": args.nsamples,
            "seqlen": args.seqlen,
            "seed": args.seed,
        },
        "tokens": int(ids.numel()),
        "scored": int(nll_count),
        "nll_sum": nll_sum,
        "nll_mean": nll_mean,
        "ppl": ppl,
        "gptqmodel": __import__("gptqmodel").__version__,
        "torch": torch.__version__,
    }
    out_path = args.out or os.path.join(model_dir, "ppl_gptq.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"ppl: {ppl:.4f}   (mean nll {nll_mean:.6f} over {nll_count} tokens)")
    print(f"wrote {out_path}")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
