#!/usr/bin/env python3
"""Does an MSE-optimal group scale close the perplexity gap?

The engine's 4-bit dense path uses `weaver_pager::q4::quantize_row`: the group's
absolute maximum divided by 7, then round-to-nearest. GPTQ instead picks each
rounding to minimize the layer's *output* error, which is why it lands at +5.3%
perplexity where round-to-nearest lands at +33%.

This asks a narrower question first: how much of that gap is the *scale* and how
much is the *rounding*? A scale is one number per 128 weights, chosen without any
calibration data; a rounding is one bit per weight, chosen with it.

If choosing the scale by minimizing the group's reconstruction error closes most
of the gap, then P2-1 is a small change to one function rather than a calibration
pass in the packer.

    python3 bench/mse_scale_ppl.py [--model target/hf/Qwen2.5-0.5B]
"""
import argparse, os, sys, time

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASET_REPO, DATASET_CONFIG, DATASET_SPLIT = "Salesforce/wikitext", "wikitext-2-raw-v1", "test"
GROUP = 128


def find_tokenizer(model_dir):
    import glob
    pat = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B*/snapshots/*")
    for d in sorted(glob.glob(pat)):
        if os.path.exists(os.path.join(d, "tokenizer.json")):
            return d
    return model_dir


def quantize_rtn(w, group=GROUP):
    """absmax/7 then round-to-nearest -- what the engine does today.

    The grouping is per *row*: `q4::quantize_row` is called once per output row
    with a window of `group` input columns, so each scale covers one row's
    128 weights and not the whole tensor. That matters -- a scale taken over
    all 151936 rows of a token table is set by the single largest outlier in it.
    """
    r, c = w.shape
    ng = c // group
    v = w.reshape(r, ng, group)
    mx = v.abs().amax(dim=2, keepdim=True)
    s = torch.where(mx > 0, mx / 7.0, torch.full_like(mx, 1e-9))
    q = torch.clamp(torch.round(v / s) + 8, 0, 15)
    return ((q - 8) * s).reshape(r, c)


def quantize_mse(w, group=GROUP, steps=64):
    """The scale that minimizes the group's reconstruction error.

    Per row and per group, like the engine's. The scale is searched downward
    from the absmax scale, which is the value that clips nothing; every
    candidate is tried and the one with the lowest squared error wins. No
    calibration data and no Hessian -- the choice depends only on the weights of
    the group itself.

    Vectorized over the row axis: the search is a loop over `steps`, and each
    step is one pass over the whole tensor, which is seconds rather than
    minutes (a 151936-row token table is 19 M groups).
    """
    r, c = w.shape
    ng = c // group
    # Chunked over the row axis: the token table is 151936 rows, and the
    # search materializes a copy of the tensor per candidate scale, which does
    # not fit in 8 GiB for that one matrix.
    out = torch.empty_like(w)
    step = max(1, 4_000_000 // max(1, ng * group))
    for lo in range(0, r, step):
        hi = min(r, lo + step)
        v = w[lo:hi].reshape(hi - lo, ng, group)
        mx = v.abs().amax(dim=2, keepdim=True)
        base = torch.where(mx > 0, mx / 7.0, torch.full_like(mx, 1e-9))
        best = None
        best_err = None
        for i in range(steps):
            s = base * (1.0 - i * 0.015)
            q = torch.clamp(torch.round(v / s) + 8, 0, 15)
            rec = (q - 8) * s
            err = (rec - v).pow(2).sum(dim=2, keepdim=True)
            if best_err is None:
                best, best_err = rec, err
            else:
                take = err < best_err
                best = torch.where(take, rec, best)
                best_err = torch.where(take, err, best_err)
            del q, rec, err
        out[lo:hi] = best.reshape(hi - lo, c)
        del v, best, best_err
    return out


def rmse(a, b):
    return (a - b).pow(2).mean().sqrt().item()


def untie(model):
    """Break the lm_head/embed_tokens tie, if there is one.

    The engine keeps the *host* embedding at f32 -- it is a row lookup, never a
    projection -- and registers a 4-bit device copy of the same table for the
    logits head. So the engine's behaviour is: lookup at f32, head at 4 bits.
    A tied HF model cannot express that, because both share one storage, so the
    tie is broken here and the head is given its own quantized copy.
    """
    if not getattr(model.config, "tie_word_embeddings", False):
        return None
    w = model.model.embed_tokens.weight.detach().clone()
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    model.model.embed_tokens.weight = torch.nn.Parameter(w, requires_grad=False)
    return "lm_head.weight"


def dense_linear_names(model):
    """Every tensor the engine's dense-at-4-bits path converts.

    Mirrors `Model::shed_dense_to_q4`: the head, and every attention projection
    and MLP projection. Norms and the embedding used for lookup stay at f32.
    """
    names, seen = [], set()
    for n, p in model.named_parameters():
        if p.dim() != 2:
            continue
        if n.endswith("lm_head.weight"):
            key = "lm_head"
        elif any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj")):
            key = n
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        names.append(n)
    return names


def apply_quantized(model, originals, names, fn):
    """Quantize `names` in place and restore them afterwards.

    The tied head is the awkward one: it is the same storage as the embedding
    table, so writing the quantized values back also changes what the embedding
    lookup returns. That is exactly what the engine does at 4 bits, and it is
    why the head is worth 0.66 perplexity points on its own -- so it is
    included here, once.
    """
    with torch.no_grad():
        for n in names:
            q = fn(originals[n])
            model.get_parameter(n).copy_(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="target/hf/Qwen2.5-0.5B")
    ap.add_argument("--tokens", type=int, default=2048)
    args = ap.parse_args()

    tok_dir = find_tokenizer(args.model)
    tok = AutoTokenizer.from_pretrained(tok_dir)
    ds = load_dataset(DATASET_REPO, DATASET_CONFIG, split=DATASET_SPLIT)
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[:, : args.tokens].cuda()

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda().eval()
    with torch.no_grad():
        base_ppl = torch.exp(model(ids, labels=ids).loss).item()
    print(f"f32                       ppl {base_ppl:.4f}")

    names = dense_linear_names(model)
    originals = {n: model.get_parameter(n).detach().clone() for n in names}
    print(f"dense half: {len(names)} 2-D tensors "
          f"({sum(p.numel() for p in originals.values()) / 1e6:.0f} M params)")
    if untie(model) is not None:
        names.append("lm_head.weight")
        originals["lm_head.weight"] = model.get_parameter("lm_head.weight").detach().clone()
        print("  (untied the head so the lookup stays at f32, as the engine does)")

    for label, fn in (("RTN (absmax/7)", quantize_rtn), ("MSE-optimal scale", quantize_mse)):
        t0 = time.time()
        errs = []
        with torch.no_grad():
            for n in names:
                errs.append(rmse(fn(originals[n]), originals[n]))
            apply_quantized(model, originals, names, fn)
            ppl = torch.exp(model(ids, labels=ids).loss).item()
            for n in names:
                model.get_parameter(n).copy_(originals[n])
        mean_rmse = sum(errs) / len(errs)
        print(f"{label:26s} ppl {ppl:.4f}  ({100 * (ppl - base_ppl) / base_ppl:+.2f}%)  "
              f"weight rmse {mean_rmse:.6f}  [{time.time() - t0:.0f}s]")

    print()
    print("reference: GPTQ 4-bit on this model is +5.3%; the bar is +8%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
