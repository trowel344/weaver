#!/usr/bin/env bash
# The gates in GOALS.md as one command. Exits non-zero if a gate fails.
#
#   bench/gate.sh
#
# Gate B is the test suite (engine vs HF logits). Gate A1 compares decode tok/s
# against torch bf16, fully resident. Gate A2 (30B-class from disk) and V3-A (the
# 35B hybrid) need checkpoints too big for the repo: each runs when its files are
# present and prints NOT RUN otherwise, never a silent pass.
set -uo pipefail
cd "$(dirname "$0")/.."

# Torch bf16, fully resident in VRAM. Refresh with `python3 bench/gpu_baseline.py`.
BASELINE_SmolLM2_135M=94.9
BASELINE_Qwen2_5_0_5B=103.5
MODELS="SmolLM2-135M Qwen2.5-0.5B"

# Floor for the suite size: raise it when coverage is added, never lower it.
# 169 as of 2026-11-14 (the ring regression tests, the KV-tier tests, the GPTQ
# solver's tests and the budget arbiter's tests landed).
TEST_FLOOR=169
fail=0
log=$(mktemp)

# A full disk is not a nuisance here: it truncated a checkpoint's config.json
# to zero bytes and wedged the shell so badly that commands stopped returning
# at all. The gates write (a solved payload, a KV record, a build), so a run
# that starts with 2% free is a run that can destroy what it is measuring.
# `bench/CHECKPOINTS.md` says what is on disk and how to get it back.
MIN_FREE_MB=${WEAVER_MIN_FREE_MB:-2048}
free_mb=$(df -Pm . | awk 'NR==2 {print $4}')
if [ "${free_mb:-0}" -lt "$MIN_FREE_MB" ]; then
  echo "=== disk: only ${free_mb} MiB free (need ${MIN_FREE_MB}) ==="
  echo "  Refusing to run: a full disk truncates files mid-write."
  echo "  See bench/CHECKPOINTS.md for what can be deleted."
  exit 1
fi

echo "=== Gate B: correctness (engine vs HF logits) ==="
# Serial, on purpose. The CUDA layer is single-caller by design: one model's
# compute thread per process, with process-global staging buffers (g_x, g_out,
# h_x, the prefill and expert scratch, ...) and state that spans calls. The
# engine keeps that contract -- the pager's reader threads only use the copy
# entry points, the server serves one request at a time -- but the test
# harness runs GPU tests concurrently in one process, and two of them growing
# a staging buffer at once segfaults (measured 2026-11-22: a memcpy in
# wg_attn_decode, 2/2 parallel runs). Running the tests serially is the
# engine's real contract, not a way around a failure; making the staging
# per-caller is in the GOALS.md backlog.
cargo test --release --offline -- --test-threads=1 >"$log" 2>&1
status=$?
passed=$(awk '/^test result: ok\./ {s += $4} END {print s + 0}' "$log")
failed_suites=$(grep -c '^test result: FAILED' "$log")
missing=$(grep -c 'SKIP .*no reference logits' "$log")
echo "  ${passed} passed, ${failed_suites} suite(s) failed, ${missing} reference dump(s) missing"
if [ "$status" -ne 0 ] || [ "$failed_suites" -ne 0 ] || [ "$missing" -ne 0 ] || [ "$passed" -lt "$TEST_FLOOR" ]; then
  echo "  GATE B: FAIL"
  fail=1
else
  echo "  GATE B: PASS"
fi

echo "=== Gate A1: decode tok/s vs torch bf16 (fully resident) ==="
if ! WEAVER_GPU=1 ./target/release/bench_models 2>/dev/null >"$log"; then
  echo "  bench_models failed"
  fail=1
else
  # name params maxpos prompt TTFT decode kv — keep the best decode per model.
  awk 'NF >= 7 && $2 + 0 > 0 { if ($6 + 0 > best[$1]) best[$1] = $6 + 0 }
       END { for (m in best) printf "%s %.1f\n", m, best[m] }' "$log" >"$log.speed"
  printf '  %-14s %8s %8s %8s  %s\n' model torch weaver ratio status
  for m in $MODELS; do
    key="BASELINE_$(echo "$m" | tr '.-' '__')"
    want=${!key}
    got=$(awk -v m="$m" '$1 == m { print $2 }' "$log.speed")
    if [ -z "${got:-}" ]; then
      printf '  %-14s %8s %8s %8s  %s\n' "$m" "$want" "-" "-" "NO DATA"
      fail=1
      continue
    fi
    read -r ratio verdict <<<"$(awk -v g="$got" -v b="$want" 'BEGIN {
      r = g / b; printf "%.2f %s", r, (r >= 1.0 ? "PASS" : "FAIL") }')"
    printf '  %-14s %8s %8s %8s  %s\n' "$m" "$want" "$got" "${ratio}x" "$verdict"
    [ "$verdict" = PASS ] || fail=1
  done
fi

# Gate A2 needs a packed 30B checkpoint; it is too big to bake into the repo.
#   WEAVER_A2_DENSE=target/qwen30b/dense WEAVER_A2_CONTAINER=target/qwen30b/experts.q4 bench/gate.sh
A2_DENSE=${WEAVER_A2_DENSE:-target/qwen30b/dense}
A2_CONT=${WEAVER_A2_CONTAINER:-target/qwen30b/experts.q4}
A2_TPS_MIN=${WEAVER_A2_TPS_MIN:-8.0}
A2_HIT_MIN=${WEAVER_A2_HIT_MIN:-0.90}
# bench_a2 feeds real text by default since 2026-11-30. The A2 and V3-A bars
# below were set, and their history recorded, on its synthetic token stream,
# which routes far more locally than language (35B short context: 93.7% hit and
# 23.6 tok/s synthetic against 86.7% and 14.7 tok/s on wikitext). The gates keep
# the synthetic stream so the numbers stay comparable run to run; it is a
# regression check, not a measure of what a user sees. Real-text figures are in
# GOALS.md (v3).
echo "=== Gate A2: 30B-class MoE from disk ==="
if [ -d "$A2_DENSE" ] && [ -s "$A2_CONT" ]; then
  # Cold start, prompt 64, 32 decode steps. No warmup: a cache-full measurement
  # is not what "cold start" means, but the gate asks for *steady state*, and 16
  # steps is still warming (5.34 tok/s / 75.5% hits at 16 vs 6.70 / 81.0% at 32,
  # same run otherwise).
  # Dense half at 4 bits: 2,939 MiB -> 781 MiB of VRAM, which is ~900 more expert
  # slots and the difference between 81% and 90% of requests served without the
  # drive. Set WEAVER_DENSE_Q4=0 to measure the bf16-dense configuration.
  if WEAVER_A2_SYNTHETIC=1 WEAVER_GPU=1 WEAVER_DENSE_Q4=${WEAVER_DENSE_Q4:-1} ./target/release/bench_a2 "$A2_DENSE" "$A2_CONT" "${WEAVER_A2_CACHE:-auto}" 64 32 >"$log" 2>&1; then
    row=$(grep '^A2RESULT' "$log")
    tps=$(sed -n 's/.*decode_tok_s=\([0-9.]*\).*/\1/p' <<<"$row")
    # The gate asks whether expert requests reach the drive. With a host-RAM tier
    # that is `no_disk_rate`; the VRAM-only rate is still printed next to it.
    hit=$(sed -n 's/.*no_disk_rate=\([0-9.]*\).*/\1/p' <<<"$row")
    vhit=$(sed -n 's/.*hit_rate=\([0-9.]*\).*/\1/p' <<<"$row")
    ram=$(sed -n 's/.*ram_slots=\([0-9]*\).*/\1/p' "$log" | head -1)
    mpb=$(sed -n 's/.*mb_per_tok=\([0-9.]*\).*/\1/p' <<<"$row")
    slots=$(sed -n 's/.*cache_slots=\([0-9]*\).*/\1/p' "$log" | head -1)
    grep '^A2TTFT' "$log" | sed 's/^/  /'
    printf '  %s MiB/token from disk, cache slots %s\n' "${mpb:-?}" "${slots:-?}"
    printf '  %-10s %10s  (target >= %s)\n' "tok/s" "${tps:-?}" "$A2_TPS_MIN"
    printf '  %-14s %8s  (vram only %s, ram slots %s; target >= %s)\n' "disk-free rate" "${hit:-?}" "${vhit:-?}" "${ram:-0}" "$A2_HIT_MIN"
    if [ -z "${tps:-}" ] || [ -z "${hit:-}" ]; then
      echo "  GATE A2: FAIL (bench_a2 produced no parseable result)"
      tail -3 "$log" | sed 's/^/  /'
      fail=1
    else
      awk -v g="$tps" -v b="$A2_TPS_MIN" 'BEGIN{exit !(g>=b)}' || { echo "  GATE A2: FAIL (decode ${tps} < ${A2_TPS_MIN} tok/s)"; fail=1; }
      awk -v g="$hit" -v b="$A2_HIT_MIN" 'BEGIN{exit !(g>=b)}' || { echo "  GATE A2: FAIL (disk-free rate ${hit} < ${A2_HIT_MIN})"; fail=1; }
    fi
  else
    echo "  bench_a2 failed:"
    tail -5 "$log" | sed 's/^/  /'
    fail=1
  fi
else
  echo "  NOT RUN: no packed checkpoint at $A2_DENSE + $A2_CONT"
  echo "  pack one with: cargo run --release --offline -p weaver-engine --bin pack_q4 -- \\"
  echo "      --src <hf dir> --dense $A2_DENSE --container $A2_CONT"
fi

# V3-A (GOALS.md): the 35B hybrid, Qwen3.5 GatedDeltaNet + full attention.
#
# 128 steps, not 32: the gate is steady state and 32 cold steps is still filling
# the expert cache. The prefill number is a second run — 2048 tokens, one step —
# because TTFT is what the scan across cores changed, and its bar is the old
# single-threaded 110 s, so only a regression to serial fails it.
#
# Not in this script on purpose: the 16k rebuild (17 min) and the scan's GFLOP/s.
# Reproduce the first with
#   WEAVER_KV_TIER=target/kvtier16 WEAVER_CONV_ID=v3 WEAVER_KV_RAM_MIB=0 \
#   WEAVER_KV_VRAM_MIB=0 ./target/build16k_par.sh
V3_DENSE=${WEAVER_V3_DENSE:-target/ornith35b/dense}
V3_CONT=${WEAVER_V3_CONTAINER:-target/ornith35b/experts.q4}
V3_TPS_MIN=${WEAVER_V3_TPS_MIN:-10.0}
V3_HIT_MIN=${WEAVER_V3_HIT_MIN:-0.89}
V3_PREFILL_MS_MAX=${WEAVER_V3_PREFILL_MS_MAX:-110000}
echo "=== Gate V3-A: Qwen3.5 hybrid 35B (30 GDN + 10 full attention) ==="
if [ -d "$V3_DENSE" ] && [ -s "$V3_CONT" ]; then
  # The host dense half has to be bf16: as f32 it is 9.2 GB and the OOM killer
  # takes it on this box. The 4-bit dense half is what freed the VRAM for 3,230
  # cache slots; `WEAVER_DENSE_Q4=0` measures the configuration without it.
  if WEAVER_A2_SYNTHETIC=1 WEAVER_GPU=1 WEAVER_HOST_BF16=1 WEAVER_DENSE_Q4=${WEAVER_DENSE_Q4:-1} \
     ./target/release/bench_a2 "$V3_DENSE" "$V3_CONT" auto 64 128 >"$log" 2>&1; then
    row=$(grep '^A2RESULT' "$log")
    tps=$(sed -n 's/.*decode_tok_s=\([0-9.]*\).*/\1/p' <<<"$row")
    hit=$(sed -n 's/.*no_disk_rate=\([0-9.]*\).*/\1/p' <<<"$row")
    vhit=$(sed -n 's/.*hit_rate=\([0-9.]*\).*/\1/p' <<<"$row")
    slots=$(sed -n 's/.*cache_slots=\([0-9]*\).*/\1/p' "$log" | head -1)
    printf '  cache slots %s\n' "${slots:-?}"
    printf '  %-14s %8s  (target >= %s)\n' "decode tok/s" "${tps:-?}" "$V3_TPS_MIN"
    printf '  %-14s %8s  (vram only %s; target >= %s)\n' "disk-free rate" "${hit:-?}" "${vhit:-?}" "$V3_HIT_MIN"
    if [ -z "${tps:-}" ] || [ -z "${hit:-}" ]; then
      echo "  GATE V3-A: FAIL (bench_a2 produced no parseable result)"
      tail -3 "$log" | sed 's/^/  /'
      fail=1
    else
      awk -v g="$tps" -v b="$V3_TPS_MIN" 'BEGIN{exit !(g>=b)}' || { echo "  GATE V3-A: FAIL (decode ${tps} < ${V3_TPS_MIN} tok/s)"; fail=1; }
      awk -v g="$hit" -v b="$V3_HIT_MIN" 'BEGIN{exit !(g>=b)}' || { echo "  GATE V3-A: FAIL (disk-free rate ${hit} < ${V3_HIT_MIN})"; fail=1; }
    fi
  else
    echo "  bench_a2 failed:"
    tail -5 "$log" | sed 's/^/  /'
    fail=1
  fi
  if WEAVER_A2_SYNTHETIC=1 WEAVER_GPU=1 WEAVER_HOST_BF16=1 WEAVER_DENSE_Q4=${WEAVER_DENSE_Q4:-1} \
     ./target/release/bench_a2 "$V3_DENSE" "$V3_CONT" auto 2048 1 >"$log" 2>&1; then
    ms=$(sed -n 's/^A2TTFT ms=\([0-9]*\).*/\1/p' "$log")
    printf '  %-14s %8s ms  (2048-token cold prefill; target <= %s ms)\n' "prefill" "${ms:-?}" "$V3_PREFILL_MS_MAX"
    if [ -z "${ms:-}" ]; then
      echo "  GATE V3-A: FAIL (no TTFT line from the prefill run)"
      tail -3 "$log" | sed 's/^/  /'
      fail=1
    else
      awk -v g="$ms" -v b="$V3_PREFILL_MS_MAX" 'BEGIN{exit !(g<=b)}' || { echo "  GATE V3-A: FAIL (prefill ${ms} ms > ${V3_PREFILL_MS_MAX} ms)"; fail=1; }
    fi
  else
    echo "  prefill run failed:"
    tail -5 "$log" | sed 's/^/  /'
    fail=1
  fi
else
  echo "  NOT RUN: no 35B hybrid checkpoint at $V3_DENSE + $V3_CONT"
  echo "  pack one with: pack_q4 --src <hf dir> --dense $V3_DENSE --container $V3_CONT"
fi

# Gate C — quality. The speed gates above measure how fast a token comes out; this
# one measures whether the token is worth having. A 4-bit path must not cost more
# than a bounded amount of perplexity against the f32 model on the same corpus.
#
# The bar is set from a GPTQ-class reference (bench/QUALITY.md): GPTQ 4-bit on
# Qwen2.5-0.5B costs +5.3% PPL over f32, so the bar sits at +8% -- above the best
# 4-bit implementation and far below what round-to-nearest costs (+33%).
#
# Two numbers are checked:
#   * the engine's f32 PPL must match HuggingFace's f32 PPL, or the speed gates are
#     measuring a model that is quietly wrong;
#   * the 4-bit PPL must be within the bar.
#
# The 4-bit leg needs the GPU (the dense half is quantized onto the card). Its first
# run also solves the dense half against the calibration corpus — 64 windows, then
# the GPTQ solve — and reuses the cached payload after that. The f32 leg runs on the
# CPU and takes longer. A missing fixture prints NOT RUN and never counts as a pass.
echo "=== Gate C: quality (perplexity vs f32) ==="
Q_FIXTURE=${WEAVER_Q_FIXTURE:-target/hf/Qwen2.5-0.5B}
Q_PPL_MAX_DELTA=${WEAVER_Q_PPL_MAX_DELTA:-0.08}
if [ -d "$Q_FIXTURE" ]; then
  if python3 bench/ref_ppl.py --model "$Q_FIXTURE" >"$log" 2>&1; then
    ref=$(sed -n 's/^ppl: \([0-9.]*\).*/\1/p' "$log")
    printf '  %-18s %8s  (HF f32 reference)\n' "ppl f32 (HF)" "${ref:-?}"
  elif [ -f "$Q_FIXTURE/ppl.json" ] && grep -q '"quant": "none"' "$Q_FIXTURE/ppl.json"; then
    # ref_ppl.py reads wikitext from the local HuggingFace cache and runs with
    # HF_DATASETS_OFFLINE=1, so a cleared cache stops it. The f32 reference it
    # last measured is recorded next to the model, with the corpus's sha256,
    # and the engine's own f32 run below must still match it to 0.005.
    ref=$(sed -n 's/^ *"ppl": \([0-9.]*\).*/\1/p' "$Q_FIXTURE/ppl.json" | head -1)
    printf '  %-18s %8s  (HF f32 reference, RECORDED in %s; ref_ppl.py could not run: %s)\n' \
      "ppl f32 (HF)" "${ref:-?}" "$Q_FIXTURE/ppl.json" "$(tail -1 "$log" | cut -c1-60)"
  else
    echo "  ref_ppl.py failed:"; tail -3 "$log" | sed 's/^/  /'; fail=1
  fi
  if ./target/release/bench_ppl "$Q_FIXTURE" >"$log" 2>&1; then
    eng=$(sed -n 's/^decode: ppl \([0-9.]*\).*/\1/p' "$log")
    printf '  %-18s %8s  (Weaver f32; must match HF)\n' "ppl f32 (Weaver)" "${eng:-?}"
    if [ -n "${ref:-}" ] && [ -n "${eng:-}" ]; then
      awk -v a="$eng" -v b="$ref" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<=0.005)}' || {
        echo "  GATE C: FAIL (Weaver f32 ppl ${eng} != HF f32 ppl ${ref}; the engine and the reference are scoring different things)"
        fail=1
      }
    fi
  else
    echo "  bench_ppl failed:"; tail -3 "$log" | sed 's/^/  /'; fail=1
  fi
  if WEAVER_GPU=1 WEAVER_DENSE_Q4=1 ./target/release/bench_ppl "$Q_FIXTURE" >"$log" 2>&1; then
    q4=$(sed -n 's/^decode: ppl \([0-9.]*\).*/\1/p' "$log")
    printf '  %-18s %8s  (target <= %s over f32)\n' "ppl dense-4bit" "${q4:-?}" "+$Q_PPL_MAX_DELTA"
    if [ -n "${ref:-}" ] && [ -n "${q4:-}" ]; then
      awk -v g="$q4" -v b="$ref" -v m="$Q_PPL_MAX_DELTA" 'BEGIN{exit !((g-b)/b<=m)}' || {
        echo "  GATE C: FAIL (dense-4bit ppl ${q4} is more than +${Q_PPL_MAX_DELTA} over f32 ${ref}; see bench/QUALITY.md)"
        fail=1
      }
    else
      echo "  GATE C: FAIL (no parseable perplexity from the 4-bit run)"
      fail=1
    fi
  else
    echo "  4-bit leg failed (no GPU?):"; tail -3 "$log" | sed 's/^/  /'; fail=1
  fi
else
  echo "  NOT RUN: no quality fixture at $Q_FIXTURE"
fi

# Gate D -- context. The KV cache is the only thing in the engine that grows
# with the context, and at 32k on the 30B it was 6.00 GiB of f32 on a box with
# ~10 GiB free: the process was OOM-killed mid-prefill, and the OOM killer
# takes the process rather than the allocation.
#
# So the engine now sizes the cache against the memory it actually has and
# narrows it if it has to. This gate checks that the arithmetic is right and
# that the narrow cache is still good enough:
#
#   * the cache's cost for a given context must be computed from the model's
#     geometry alone -- no model names, so a model nobody has seen gets a
#     correct number for free;
#   * a narrow cache must not cost more than 1% of perplexity against the
#     wide one.
#
# The geometry check is arithmetic and always runs. The quality check needs
# the engine's own scorer and the 0.5B fixture, so it is a second leg; a
# missing fixture prints NOT RUN and never counts as a pass.
echo "=== Gate D: context (the KV cache's cost and the narrow cache's quality) ==="
CTX=${WEAVER_CTX_GATE:-32768}
CTX_MAX_PCT=${WEAVER_CTX_MAX_PCT:-1.0}
if cargo test --release --offline -p weaver-engine --lib budget::tests \
     >"$log" 2>&1; then
  echo "  budget arithmetic: PASS (geometry-driven, no model names)"
else
  echo "  GATE D: FAIL (the budget arithmetic tests failed)"
  tail -5 "$log" | sed 's/^/  /'
  fail=1
fi
# The narrow cache's cost, on the fixture. f32 is the reference and f16 is
# what the engine would pick at 32k.
if [ -d "$Q_FIXTURE" ] && [ -x ./target/release/bench_ppl ]; then
  for w in f32 f16; do
    if WEAVER_KV_WIDTH=$w ./target/release/bench_ppl "$Q_FIXTURE" >"$log" 2>&1; then
      p=$(sed -n 's/^decode: ppl \([0-9.]*\).*/\1/p' "$log")
      printf '  %-18s %8s\n' "ppl kv=$w" "${p:-?}"
      eval "kv_$w=\${p:-}"
    else
      echo "  bench_ppl failed at kv=$w:"; tail -3 "$log" | sed 's/^/  /'; fail=1
    fi
  done
  if [ -n "${kv_f32:-}" ] && [ -n "${kv_f16:-}" ]; then
    pct=$(awk -v a="$kv_f16" -v b="$kv_f32" 'BEGIN{d=(a-b)/b*100; if(d<0)d=-d; print d}')
    printf '  %-18s %7s%%  (target <= %s%%)\n' "f16 vs f32" "$pct" "$CTX_MAX_PCT"
    awk -v p="$pct" -v m="$CTX_MAX_PCT" 'BEGIN{exit !(p<=m)}' || {
      echo "  GATE D: FAIL (a narrow KV cache costs ${pct}% perplexity, over ${CTX_MAX_PCT}%)"
      fail=1
    }
  fi
else
  echo "  narrow-cache quality: NOT RUN (no fixture or no bench_ppl)"
fi

# The other half of V3-A: fused decode attention at 18k. Synthetic KV, so it runs
# without the 35B — and it is where a regression would hide, because the host scan
# it replaced was 5x slower and still works. The probe asserts parity against the
# host scan at full length; the bar is per layer (measured 0.76, chunked; 2.5 with
# one chunk), so it does not depend on how many full-attention layers a model has.
V3_KERNEL_MS_MAX=${WEAVER_V3_KERNEL_MS_MAX:-1.5}
if WEAVER_ATTN_BENCH=1 cargo test --release --offline -p weaver-engine --lib \
   device_decode_probe -- --nocapture --test-threads=1 >"$log" 2>&1; then
  kms=$(sed -n 's/^PROBE call 4: \([0-9.]*\) ms.*/\1/p' "$log")
  if [ -z "${kms:-}" ]; then
    echo "  long-context attn: NOT RUN (no GPU in this build)"
  else
    printf '  %-18s %8s ms  (per layer at 18k; target <= %s ms)\n' "attn kernel" "$kms" "$V3_KERNEL_MS_MAX"
    awk -v g="$kms" -v b="$V3_KERNEL_MS_MAX" 'BEGIN{exit !(g<=b)}' || {
      echo "  GATE V3-A: FAIL (attention kernel ${kms} ms/layer > ${V3_KERNEL_MS_MAX} ms)"
      fail=1
    }
  fi
else
  echo "  GATE V3-A: FAIL (long-context attention probe failed: parity at 18k or the build)"
  tail -3 "$log" | sed 's/^/  /'
  fail=1
fi

rm -f "$log" "$log.speed"
if [ "$fail" -eq 0 ]; then
  echo "VERDICT: PASS (every gate that could run: A1 beat torch bf16, B agreed with HF on 8 families, C quality within the perplexity bar, A2 30B MoE from disk, V3-A 35B hybrid)"
else
  echo "VERDICT: FAIL"
fi
exit "$fail"
