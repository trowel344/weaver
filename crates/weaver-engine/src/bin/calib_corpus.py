#!/usr/bin/env python3
"""Write the calibration corpus a GPTQ solve needs.

The engine's dense half can be quantized the way GPTQ does it: each weight's
rounding is chosen to minimize the *layer's output* error, given the statistics
of the layer's input. Those statistics come from a calibration pass — a forward
run over some text — and this script is what produces that text.

The corpus is **wikitext-2 train**, never the test split: the perplexity in
`bench/QUALITY.md` is measured on test, and a solve that had seen it would be
measuring nothing. The same split, the same join, and the same tokenizer as
`bench/ref_ppl.py`, so the two numbers mean the same thing.

    python3 crates/weaver-engine/src/bin/calib_corpus.py \
        --out target/hf/Qwen2.5-0.5B/calib_corpus.txt

Offline: the dataset resolves from the local HuggingFace cache under the full
repo id (`Salesforce/wikitext`).
"""
import argparse
import os
import sys

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DATASET_REPO = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="where to write the corpus")
    ap.add_argument("--split", default="train", help="which split (train, by default)")
    ap.add_argument(
        "--chars",
        type=int,
        default=2_000_000,
        help="how much of the split to keep (0 = all of it)",
    )
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(DATASET_REPO, DATASET_CONFIG, split=args.split)
    # The same join `bench/ref_ppl.py` uses for the test split.
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    if args.chars:
        text = text[: args.chars]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {len(text)} characters of {args.split} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
