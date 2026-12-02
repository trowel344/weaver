#!/usr/bin/env bash
# GGUF fixtures for the round-trip tests in crates/weaver-engine/src/gguf_tests.rs.
# Converts the tiny real checkpoints under target/hf with llama.cpp's converter
# (LLAMA_CPP defaults to ~/llama.cpp), and builds a random tiny Qwen3.5-MoE
# (hybrid GatedDeltaNet, 2 key heads / 4 value heads) as the HF side of the
# hybrid round trip. Needs python3 with torch and transformers.
set -euo pipefail
HF=${HF:-target/hf}
OUT=${OUT:-target/gguf_fixtures}
EXTRA=${EXTRA:-target/hf_extra}
CONV=${LLAMA_CPP:-$HOME/llama.cpp}/convert_hf_to_gguf.py
mkdir -p "$OUT" "$EXTRA"

conv() { python3 "$CONV" "$1" --outtype "$2" --outfile "$OUT/$3.gguf"; }
conv "$HF/Qwen2.5-0.5B" f32 qwen25-f32
conv "$HF/Qwen2.5-0.5B" q8_0 qwen25-q8
conv "$HF/SmolLM2-135M" f32 smollm2-f32

# The MoE fixtures ship without a tokenizer; borrow Qwen2.5's (same vocab size).
stage() {
  d=$(mktemp -d)
  ln -s "$PWD/$HF/$1/config.json" "$d/config.json"
  ln -s "$PWD/$HF/$1/model.safetensors" "$d/model.safetensors"
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do
    ln -s "$PWD/$HF/Qwen2.5-0.5B/$f" "$d/$f"
  done
  echo "$d"
}
conv "$(stage Qwen3MoeForCausalLM)" f32 q3moe-f32
conv "$(stage Qwen2MoEForCausalLM)" f32 q2moe-f32

python3 "$(dirname "$0")/make_gguf_tiny_qwen35moe.py" "$EXTRA/tiny-qwen35moe"
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  cp "$HF/Qwen2.5-0.5B/$f" "$EXTRA/tiny-qwen35moe/$f"
done
conv "$EXTRA/tiny-qwen35moe" f32 tiny-qwen35moe-f32
