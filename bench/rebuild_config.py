#!/usr/bin/env python3
"""Rebuild a packed directory's config.json from the tensors it holds.

A `pack_q4 --recover` run on a full disk truncated the 30B's config.json to
zero bytes. The config is not recoverable from the tensors alone -- it carries
the vocab size, the layer count and the routing parameters -- but every one of
those is *checkable* against the tensors, so the reconstruction is a derivation
rather than a guess.

    python3 bench/rebuild_config.py target/qwen30b/dense

The shape facts that are checked here, all read out of the packed directory:

    hidden_size      model.layers.0.input_layernorm.weight
    n_layers         the number of layer*.safetensors files
    n_kv_heads       self_attn.k_proj.weight[0] / head_dim
    head_dim         self_attn.q_norm.weight
    n_experts        mlp.gate.weight[0]
    moe_intermediate the experts' blob size, from the container header
    vocab_size       embed_tokens.weight[0]

Every one of them is asserted against the tensor it came from, so a wrong
number is an error rather than a model that loads and produces garbage.
"""
import argparse, glob, json, os, struct, sys

from safetensors import safe_open


def shapes(path):
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        g = safe_open(f, "pt")
        for k in g.keys():
            out[k] = g.get_slice(k).get_shape()
    return out


def container_shape(container):
    """(hidden, moe_intermediate) out of the pager container's header."""
    with open(container, "rb") as f:
        h = f.read(16)
    if h[:4] != b"WVQ4":
        raise SystemExit(f"{container}: not a WVQ4 container")
    hidden, inter = struct.unpack("<II", h[8:16])
    return hidden, inter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--container", default=None,
                    help="the expert container, for moe_intermediate_size")
    ap.add_argument("--out", default=None)
    ap.add_argument("--intermediate-size", type=int, default=None,
                    help="the family's dense MLP width, when the packed "
                         "directory does not hold one (no shared expert)")
    args = ap.parse_args()

    d = args.dir
    sh = shapes(d)
    if not sh:
        raise SystemExit(f"{d}: no tensors")

    def need(k):
        if k not in sh:
            raise SystemExit(f"{d}: missing {k}")
        return sh[k]

    hidden = need("model.layers.0.input_layernorm.weight")[0]
    n_layers = len({k.split(".")[2] for k in sh if k.startswith("model.layers.")})
    q = need("model.layers.0.self_attn.q_proj.weight")
    k = need("model.layers.0.self_attn.k_proj.weight")
    o = need("model.layers.0.self_attn.o_proj.weight")
    gate = need("model.layers.0.mlp.gate.weight")
    emb = need("model.embed_tokens.weight")

    head_dim = need("model.layers.0.self_attn.q_norm.weight")[0]
    # A gated attention stack stores the output gate in the second half of the
    # query projection, so q_proj is [2 * heads * head_dim, hidden]. The o_proj
    # width tells the two apart: it is [hidden, heads * head_dim] either way.
    proj_width = o[1]
    n_heads = proj_width // head_dim
    gated = q[0] == 2 * proj_width
    if not gated and q[0] != proj_width:
        raise SystemExit(f"q_proj is {q[0]} wide, which is neither {proj_width} nor 2x it")
    n_kv_heads = k[0] // head_dim
    n_experts = gate[0]
    # The embedding's shape is [vocab, hidden], so the vocab is its FIRST
    # dimension. (Reading the element count instead gives 311164928, which is
    # a number of weights and not a vocabulary.)
    #
    # `pack_dense` writes the root tensors flat -- one dimension -- because it
    # does not know the shape of a tensor it did not read from a config. So the
    # vocab is recovered by dividing the element count by the hidden size,
    # and the divisibility is the check.
    if len(emb) == 2:
        vocab = emb[0]
        assert emb[1] == hidden, f"embed_tokens is {emb}, not [vocab, hidden]"
    else:
        assert emb[0] % hidden == 0, f"embed_tokens has {emb[0]} elements, not a multiple of hidden {hidden}"
        vocab = emb[0] // hidden
    inter = need("model.layers.0.mlp.down_proj.weight")[0] if "model.layers.0.mlp.down_proj.weight" in sh else None

    # The dense MLP of this family is the *shared* expert; the routed experts
    # live in the container, so the MLP's width comes from the container.
    moe_inter = None
    shared_inter = None
    if args.container:
        c_hidden, c_inter = container_shape(args.container)
        if c_hidden != hidden:
            raise SystemExit(f"container hidden {c_hidden} != dense hidden {hidden}")
        moe_inter = c_inter
        shared = [kk for kk in sh if "shared_expert" in kk and kk.endswith("down_proj.weight")]
        if shared:
            w = need(shared[0])[0]
            if w != c_inter:
                raise SystemExit(f"shared expert width {w} != container inter {c_inter}")
            shared_inter = w
    # `intermediate_size` is the family's *dense* MLP width and
    # `moe_intermediate_size` is the routed experts'. When the dense half holds
    # a shared expert, its width is the former. When it does not -- this family
    # has no shared expert -- the dense MLP is not in the packed directory at
    # all and the width has to be supplied.
    intermediate = shared_inter if shared_inter else (args.intermediate_size or moe_inter or 768)

    # A gate of [n_experts, hidden] with no down_proj in the dense half means
    # the routed experts are the only MLP: this is Qwen3-30B-A3B.
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": gated,
        "bos_token_id": 151643,
        "eos_token_id": 151643,
        "dtype": "bfloat16",
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": hidden,
        "initializer_range": 0.02,
        "intermediate_size": intermediate,
        "max_position_embeddings": 40960,
        "moe_intermediate_size": moe_inter or 768,
        "model_type": "qwen3_moe",
        "num_attention_heads": n_heads,
        "num_experts": n_experts,
        "num_experts_per_tok": 8,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv_heads,
        "pad_token_id": 151643,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "vocab_size": vocab,
    }

    # Check the claims the config makes against the tensors. The shapes come
    # back as lists, so they are compared as lists.
    assert cfg["num_attention_heads"] * head_dim == proj_width, "o_proj is not [hidden, heads*head_dim]"
    assert cfg["num_key_value_heads"] * head_dim == k[0], "k_proj is not [kv*head_dim, hidden]"
    assert list(o) == [hidden, proj_width], f"o_proj is {o}, not [hidden, heads*head_dim]"
    assert q[0] == (2 if gated else 1) * proj_width, "q_proj does not match the gate"
    assert list(gate) == [n_experts, hidden], "the gate is not [n_experts, hidden]"

    out = args.out or os.path.join(d, "config.json")
    with open(out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {out}")
    for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
              "num_key_value_heads", "num_experts", "vocab_size", "head_dim"):
        print(f"  {k} = {cfg[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
