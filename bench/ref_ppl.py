#!/usr/bin/env python3
"""Wikitext-2 perplexity for a fixture, or for a quantized variant of one.

This is the *reference* side of the quality gate: it measures the same corpus
with HuggingFace's own code, so that a number produced by Weaver's engine
(`crates/weaver-engine/src/bin/bench_ppl.rs`) can be compared against something
that was not written by the same author as the engine.

Corpus (fixed, so the number means something on its own):

    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in rows if t.strip())
    ids  = tokenizer(text).input_ids[:N]          # N = 2048 by default

The first `--tokens` tokens are scored with a single forward pass: the model
sees the whole slice, and the loss is the mean negative log-likelihood of
tokens 1..N-1 given their prefixes. No sliding window — a window would make
the number depend on the window size, and one slice is what the engine's
2048-token prefill can do in one go.

    python3 bench/ref_ppl.py                       # the f32 fixture
    python3 bench/ref_ppl.py --quant quanto        # the same model at int4

Offline: the dataset resolves from the local HuggingFace cache under the *full*
repo id (`Salesforce/wikitext`); the short name `wikitext` is not cached and
fails with `HF_DATASETS_OFFLINE=1`.

Tokenizer: a fixture directory holds weights only — no `tokenizer.json` — so
the tokenizer is found in the HuggingFace hub cache. The search order is:

    1. `--tokenizer DIR_OR_FILE`, if given;
    2. `<model dir>/tokenizer.json`, if the model dir is a hub snapshot;
    3. `$HF_HOME/hub/models--<org>--<name>/snapshots/*/tokenizer.json`, for the
       repo ids in `TOKENIZER_REPOS` below (the fixture's directory name is
       the key);
    4. every `tokenizer.json` in the hub cache, filtered to the ones whose
       `config.json` agrees with the fixture's `config.json` on
       `vocab_size`, `hidden_size` and `num_hidden_layers`.

Whatever is found is printed, so the run says which vocabulary it used.

Writes a machine-readable result (JSON) and, next to it, the corpus text and
the token ids, so the engine can be scored on *exactly* the same tokens.
"""
import argparse
import hashlib
import json
import os
import sys

# The dataset resolves offline only under its full repo id.
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    __version__ as TRANSFORMERS_VERSION,
)

# Fixture directory name -> hub repos whose tokenizer fits it, in order.
TOKENIZER_REPOS = {
    "Qwen2.5-0.5B": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"],
    "SmolLM2-135M": ["HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"],
}

DATASET_REPO = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"


def hub_dir():
    root = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(root, "hub")


def find_tokenizer(model_dir, override=None):
    """Return `(path_to_tokenizer_json, how_it_was_found)`."""
    if override:
        p = os.path.abspath(override)
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if not os.path.exists(p):
            raise SystemExit(f"--tokenizer {override}: no such file")
        return p, "override"

    local = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(local):
        return local, "model dir"

    name = os.path.basename(os.path.normpath(model_dir))
    repos = TOKENIZER_REPOS.get(name, [])
    env_repo = os.environ.get("WEAVER_TOKENIZER_REPO")
    if env_repo:
        repos = [env_repo] + [r for r in repos if r != env_repo]
    for repo in repos:
        base = os.path.join(hub_dir(), "models--" + repo.replace("/", "--"), "snapshots")
        if not os.path.isdir(base):
            continue
        for snap in sorted(os.listdir(base)):
            p = os.path.join(base, snap, "tokenizer.json")
            if os.path.exists(p):
                return p, f"hub cache ({repo})"

    # Last resort: match the fixture's config against every tokenizer in the
    # cache. A wrong vocabulary would silently produce a plausible PPL.
    want = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    hits = []
    cache = hub_dir()
    for repo in sorted(os.listdir(cache)) if os.path.isdir(cache) else []:
        if not repo.startswith("models--"):
            continue
        snaps = os.path.join(cache, repo, "snapshots")
        if not os.path.isdir(snaps):
            continue
        for snap in sorted(os.listdir(snaps)):
            d = os.path.join(snaps, snap)
            if not os.path.exists(os.path.join(d, "tokenizer.json")):
                continue
            cfg_path = os.path.join(d, "config.json")
            if not os.path.exists(cfg_path):
                continue
            try:
                cfg = AutoConfig.from_pretrained(d, local_files_only=True)
            except Exception:
                continue
            if (
                getattr(cfg, "vocab_size", None) == getattr(want, "vocab_size", None)
                and getattr(cfg, "hidden_size", None) == getattr(want, "hidden_size", None)
                and getattr(cfg, "num_hidden_layers", None) == getattr(want, "num_hidden_layers", None)
            ):
                hits.append((os.path.join(d, "tokenizer.json"), repo))
    if len(hits) == 1:
        return hits[0][0], f"hub cache (config match: {hits[0][1]})"
    if not hits:
        raise SystemExit(
            f"no tokenizer found for {model_dir}. Pass --tokenizer DIR, or place\n"
            f"  tokenizer.json next to the fixture."
        )
    raise SystemExit(
        "several tokenizers in the hub cache match this config; pick one with --tokenizer:\n  "
        + "\n  ".join(p for p, _ in hits)
    )


def corpus_text():
    ds = load_dataset(DATASET_REPO, DATASET_CONFIG, split=DATASET_SPLIT)
    rows = ds["text"]
    kept = [t for t in rows if t.strip()]
    return "\n\n".join(kept), len(rows), len(kept)


def score_nll(logits, ids, chunk=64):
    """Sum the negative log-likelihood of `ids[1:]` under `logits[:-1]`.

    The naive form -- one f64 log-softmax over every position -- is
    `[rows, vocab]` in float64, which for a 2048-token slice of a 152k vocab
    is 2.5 GB of *intermediate*, and it OOMs an 8 GiB card with a quantized
    model already resident. It does not have to be materialized: the
    log-softmax of a row is only needed at the target's index, and

        log p(t) = logit[t] - logsumexp(logits)

    so one row at a time is enough. The rows are still summed in f64 -- the
    f32 log-softmax is good to ~1e-4 in the mean NLL, which is visible in the
    fourth digit of the PPL -- but the vocabulary axis is walked in chunks, so
    the peak allocation is `chunk x vocab` rather than `rows x vocab`.

    Returns (sum of NLL, number of scored positions).
    """
    tgt = ids[1:].to(logits.device)
    total = 0.0
    n = tgt.numel()
    rows = logits[0] if logits.dim() == 3 else logits
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = rows[start:stop].double()
        lse = torch.logsumexp(block, dim=-1)
        picked = block.gather(1, tgt[start:stop].view(-1, 1)).squeeze(1)
        total += float((lse - picked).sum().item())
        del block, lse, picked
    return total, n


def load_model(model_dir, quant):
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    missing, unexpected = info.get("missing_keys") or [], info.get("unexpected_keys") or []
    if missing or unexpected:
        raise SystemExit(
            f"cannot load {model_dir} exactly: missing={missing[:4]} unexpected={unexpected[:4]}"
        )
    if quant == "quanto":
        # optimum-quanto: int4 weights, per channel, no group size.
        try:
            from optimum.quanto import freeze, qint4, quantize
        except ImportError:
            from quanto import freeze, qint4, quantize

        quantize(model, weights=qint4, activations=None)
        freeze(model)
    return model.eval(), cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="target/hf/Qwen2.5-0.5B", help="model directory")
    ap.add_argument("--tokens", type=int, default=2048, help="tokens of the corpus to score")
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir or tokenizer.json")
    ap.add_argument("--quant", choices=["none", "quanto"], default="none")
    ap.add_argument("--out", default=None, help="result JSON (default: <model>/ppl.json)")
    ap.add_argument("--corpus-out", default=None, help="corpus text (default: <model>/ppl_corpus.txt)")
    ap.add_argument("--ids-out", default=None, help="token ids, u32 LE (default: <model>/ppl_tokens.bin)")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model)
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        raise SystemExit(f"no model at {model_dir}")

    tok_path, how = find_tokenizer(model_dir, args.tokenizer)
    tok = AutoTokenizer.from_pretrained(os.path.dirname(tok_path), local_files_only=True)
    print(f"tokenizer: {tok_path}  [{how}]")

    text, n_rows, n_kept = corpus_text()
    ids = tok(text, return_tensors="pt").input_ids[0][: args.tokens]
    if ids.numel() < args.tokens:
        raise SystemExit(f"corpus yielded only {ids.numel()} tokens")
    print(
        f"corpus: {DATASET_REPO}/{DATASET_CONFIG}/{DATASET_SPLIT} "
        f"({n_rows} rows, {n_kept} non-empty, joined with '\\n\\n') "
        f"{len(text)} chars, sha256={hashlib.sha256(text.encode()).hexdigest()[:16]}"
    )
    print(f"tokens: {ids.numel()} scored ({ids.numel() - 1} predictions)")

    model, cfg = load_model(model_dir, args.quant)
    maxpos = getattr(cfg, "max_position_embeddings", None)
    if maxpos and ids.numel() > maxpos:
        raise SystemExit(
            f"{ids.numel()} tokens exceed max_position_embeddings={maxpos}; "
            "this script scores one slice, it does not slide a window"
        )

    with torch.no_grad():
        logits = model(input_ids=ids.view(1, -1), use_cache=False).logits.float()
    nll_sum, nll_count = score_nll(logits[0], ids)
    nll_mean = nll_sum / nll_count
    ppl = float(torch.exp(torch.tensor(nll_mean)).item())

    out = args.out or os.path.join(model_dir, "ppl.json")
    corpus_out = args.corpus_out or os.path.join(model_dir, "ppl_corpus.txt")
    ids_out = args.ids_out or os.path.join(model_dir, "ppl_tokens.bin")
    with open(corpus_out, "w") as f:
        f.write(text)
    import struct

    with open(ids_out, "wb") as f:
        f.write(struct.pack(f"<{ids.numel()}I", *ids.tolist()))

    result = {
        "model": model_dir,
        "quant": args.quant,
        "corpus": {
            "repo": DATASET_REPO,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "join": "\n\n",
            "filter": "non-empty",
            "rows": n_rows,
            "rows_kept": n_kept,
            "chars": len(text),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        },
        "tokens": int(ids.numel()),
        "scored": int(nll_count),
        "nll_sum": nll_sum,
        "nll_mean": nll_mean,
        "ppl": ppl,
        "tokenizer": tok_path,
        "tokenizer_source": how,
        "dtype": "float32",
        "attn": "eager",
        "softmax_dtype": "float64 (chunked)",
        "torch": torch.__version__,
        "transformers": TRANSFORMERS_VERSION,
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"ppl: {ppl:.4f}   (mean nll {nll_mean:.6f} over {nll_count} tokens)")
    print(f"wrote {out}")
    print(f"wrote {corpus_out}  {ids_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
