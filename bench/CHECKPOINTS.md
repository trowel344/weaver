# Model checkpoints on this box

What is on disk, where it came from, and what can be deleted. Written
2026-11-12 after the disk hit 100% twice.

The checkpoints themselves live under `target/` (gitignored). This file is the
record of them, so that "the disk is full" is answered by a list rather than by
a filesystem archaeology.

**The rule:** `target/` is gitignored and regenerable. A checkpoint is
regenerable if it can be re-fetched from a public repo with one command. Keep
the packed artifacts, delete the raw sources, and keep this file as the record
of where things came from.

---

## What is here

| path | size | what | source | keep? |
|---|---|---|---|---|
| `target/ornith35b/dense/` | 9.2 G | 35B dense half, f32 per layer | packed from the shards below | **keep** — the gate reads it |
| `target/ornith35b/experts.q4` | 16 G | 35B experts, 4-bit container | packed from the shards below | **keep** — the gate reads it |
| `target/ornith35b/mtp/` | 1.6 G | 35B MTP head (785 `mtp.*` tensors, bf16) + `header.json` | range-fetched from shard 16 of the repo below (one contiguous block, 2026-11-18) | **keep** — `mtp.rs` / `bench_mtp` read it; re-fetchable with two range requests |
| `target/ornith35b/model-*.safetensors` | 67 G | 35B raw bf16 source | `ornith-ai/Ornith-1.5-35B-A3B` | **delete** — re-fetchable |
| `target/qwen30b/dense/` | 5.8 G | 30B dense half, f32 per layer | packed from a GPTQ checkpoint that is **gone from this box** | **keep — irreplaceable** |
| `target/qwen30b/experts.q4` | 15 G | 30B experts, 4-bit container | same | **keep — irreplaceable** |
| `target/qwen30b/tokenizer.json`, `tokenizer_config.json` | 11 M | the 30B's tokenizer, which the packed dir lacked (chat could not load it) | `Qwen/Qwen3-30B-A3B` (fetched 2026-11-22; shared by every Qwen3-30B-A3B variant) | keep — re-fetchable |
| `target/inkling2mini/` | 19.5 G | Inkling-2-Mini (26.4B, 3.4B active; depth-mixed, looped; NVFP4/MXFP8 experts as released), run directly — no packing step | `thinkingmachines/Inkling-2-Mini` (Apache 2.0 + AUP; fetched 2026-11-22, size = `x-linked-size` 19526019168) | keep — re-fetchable |
| `target/qwen35-4b/` | 8.8 G | Qwen3.5-4B (4.2B dense hybrid, GDN + full attention), run directly — no packing step | `Qwen/Qwen3.5-4B` (fetched 2026-11-27) | keep — re-fetchable, the small end of `bench/MODELS.md` |
| `target/qwen35-35b/` | 25 G | Qwen3.5-35B-A3B-GPTQ-Int4 packed: `dense/` 9.2 G f32 + `experts.q4` 16 G (10,240 blobs of 1.59 MiB) | `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` (raw 24 G repacked 2026-11-27, then deleted) | keep — this is the 35B row in `bench/MODELS.md` |
| `target/qwen35-122b/` | 81 G | Qwen3.5-122B-A10B-GPTQ-Int4 packed: `dense/` 23 G f32 (5.3 B params) + `experts.q4` 58 G (48 layers x 256 experts, top-8, 4.78 MiB blobs) + tokenizer | `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` (source below, packed 2026-11-29) | keep — the 100B-class row |
| `target/qwen35-122b-gptq/` | 90 G | the Q4 source: 39 shards plus config/index/tokenizer | `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` (downloaded 2026-11-29) | delete when the disk is needed — re-fetchable; the packed copy is what runs |
| `target/hf/tiny-inkling2/` | 0.2 G | tiny-random/inkling-2 fixture + `ref_inkling.f32` / `tok_ref.json` dumps | `tiny-random/inkling-2` | keep — test fixture |
| `target/hf/tiny-inkling2-loop/` | 0.2 G | looped variant built by `bench/make_inkling_loop_fixture.py` + `ref_inkling.f32` | derived | keep — test fixture |
| `target/qwen30b/dense/dense_payload.wvq4` | 460 M | the 30B's own GPTQ rounding, recovered | recovered from `dense/` | **keep** — this is the 30B's quality |
| `target/qwen35-35b/dense/dense_payload.wvq4` | 970 M | the 35B dense half at RTN 4 bits | `pack_q4 --src target/qwen35-35b/dense --dense target/qwen35-35b/dense --dense-only --payload-only --rtn-payload --roots-bf16` | **keep** — load 1.9 s instead of 14 s |
| `target/ornith35b/dense/dense_payload.wvq4` | 970 M | the same for Ornith-1.5-35B | same command, `--src target/ornith35b/dense` | **keep** — load 1.9 s instead of 14 s |
| `target/qwen35-122b/dense/dense_payload.wvq4` | 2.7 G | the 122B dense half at RTN 4 bits (includes `lm_head`) | same command, `--src target/qwen35-122b/dense` | **keep** — load 3.4 s instead of 33 s |
| `target/qwen35-4b/dense_payload.wvq4` | 1.8 G | the 4B's dense half at RTN 4 bits, beside the plain checkpoint | `pack_q4 --src target/qwen35-4b --dense target/qwen35-4b --dense-only --payload-only --rtn-payload` | **keep** — load 2.2 s instead of 11 s |
| `target/hf/` | 1.3 G | test fixtures | see below | **keep** — the test suite needs them |
| `target/hf/Qwen2.5-0.5B/` | 954 M | the quality fixture | `Qwen/Qwen2.5-0.5B` | **keep** |
| `target/hf/SmolLM2-135M/` | 260 M | the second real fixture | `HuggingFaceTB/SmolLM2-135M` | **keep** |

### The 122B source

The earlier `target/qwen35-122b-raw/` bf16 download was incomplete — 19 of 39
shards and no index — so it could never load. It was deleted on 2026-11-29. The
100B-class row is now the Q4 checkpoint (`Qwen/Qwen3.5-122B-A10B-GPTQ-Int4`,
79 G upstream), packed with `pack_q4 --recover`; only the routed experts are
GPTQ in that checkpoint, so the dense half is plain bf16 and the packer writes
no payload from the source. `pack_q4 --payload-only --rtn-payload` derives one
from that float half using the loader's own round-to-nearest; it is not a
checkpoint rounding, and can be regenerated. The engine arms it before the
layers, so the 5.3 B-parameter dense half's F32 tensors are never read.

### The 35B source

`ornith-ai/Ornith-1.5-35B-A3B` — 16 shards, `model.safetensors.index.json`,
`config.json`, `generation_config.json`, `tokenizer.json`,
`tokenizer_config.json`. The local copy had exactly those 33 files, so a
re-fetch is byte-for-byte the same checkpoint.

```bash
# restore it
cd target/ornith35b
for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
         model.safetensors.index.json; do
  curl -sSL -O https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/resolve/main/$f
done
for i in $(seq -w 1 16); do
  curl -sSL -o model-000$i-of-00016.safetensors \
    https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/resolve/main/model-000$i-of-00016.safetensors
done
```

Re-packing after that:

```bash
cargo run --release --offline -p weaver-engine --bin pack_q4 -- \
    --src target/ornith35b --dense target/ornith35b/dense \
    --container target/ornith35b/experts.q4
```

### The 30B is irreplaceable

`target/qwen30b/` was packed from `Qwen/Qwen3-30B-A3B-GPTQ-Int4` and **that
source is gone from this box** — only the packed artifacts remain. The 30B is
the only checkpoint on this machine whose dense half carries its own GPTQ
payload, and that payload is what took it from 14.4 to 25.8 tok/s
(`bench/QUALITY.md`).

**Do not delete `target/qwen30b/dense/` or `target/qwen30b/experts.q4`.** The
source repo still exists upstream
(`Qwen/Qwen3-30B-A3B-GPTQ-Int4`, a single `model.safetensors`), so it is
re-fetchable in principle — but it is 15 GB and the packed form is smaller,
so there is no reason to.

### The test fixtures

`target/hf/` holds the `hf-internal-testing/tiny-random-*` checkpoints that
`DESIGN.md` §14.2 documents, plus the two real models the reference tests
compare against. All are re-fetchable with the commands in `DESIGN.md` §14.2
and:

```bash
for m in HuggingFaceTB/SmolLM2-135M Qwen/Qwen2.5-0.5B; do
  d=target/hf/$(basename $m); mkdir -p $d
  for f in config.json model.safetensors tokenizer.json tokenizer_config.json \
           vocab.json merges.txt; do
    curl -sSL -f -o $d/$f https://huggingface.co/$m/resolve/main/$f 2>/dev/null || rm -f $d/$f
  done
done
```

The **reference dumps** (`ref_logits.bin`, `ref_meta.json`) are *not*
re-downloadable — they are produced by `bench/ref_logits.py` against
`transformers`, and the test suite fails if they are missing rather than
skipping. Regenerate them with:

```bash
python3 bench/ref_logits.py
```

### The calibration corpus

The quality gate's 4-bit leg needs a **calibration corpus** next to the model:
`target/hf/Qwen2.5-0.5B/calib_corpus.txt`, 2 M characters of wikitext-2
**train** (never the test split — a solve that had seen the scored corpus would
be measuring nothing).

```bash
python3 crates/weaver-engine/src/bin/calib_corpus.py \
    --out target/hf/Qwen2.5-0.5B/calib_corpus.txt
```

**Without it the dense half silently stays at round-to-nearest**, and Gate C
reports 12.5043 instead of 10.0323 — a 2.5-point difference with nothing but a
missing file. That is worth knowing: the degradation itself is quiet, and the
gate's printed number is the only place it shows.

The solved payload itself is cached next to the model as
`dense_q4-<samples>x<seqlen>g<group><act>d<damp><search><seq><head>.wvq4`, and the
CLI reads it too (`WEAVER_DENSE_Q4=1` for `weaver chat`/`serve`, or
`--dense-payload FILE`), so serving a plain checkpoint uses the solved rounding
rather than a runtime round-to-nearest. The cache key carries every setting that
changes the result. A first run spends about
13 minutes (3 min of calibration, 10 min of solve); later runs read the
cached payload.

---

## What was deleted, and why

| deleted | size | why |
|---|---|---|
| `target/ornith35b/model-*.safetensors` | 67 G | re-fetchable from upstream; the packed artifacts are what the gates read |
| `target/kvtier16/`, `target/kvtier16par/`, `target/kvtier*/` | ~1.5 G | KV-tier records, regenerable by re-running a prefill |
| `target/drift_*.bin`, `target/kv_*.bin`, `target/logits16_*.bin` | ~600 M | drift and parity scratch, regenerable |
| `target/doc`, `target/debug`, `target/release/{deps,build,incremental}` | ~1 G | build output |
| `/tmp/qref` | 5.2 G | the gptqmodel venv; reinstallable |
| `~/.triton`, `~/.cache/pip`, `~/.cache/gptqmodel` | ~1 G | caches |
| HF cache: TinyStories, SQuAD, HellaSwag | ~2.7 G | not used by anything here; wikitext and the Qwen tokenizer are |

**The disk filled up twice during this session, and it cost real work**: a
`pack_q4 --recover` run truncated the 30B's `config.json` to zero bytes, and
the shell hung so badly that commands stopped returning. `bench/rebuild_config.py`
rebuilds that config from the tensors it holds, asserting every field against
the tensor it came from; the reconstruction matches the published config on all
14 fields.

**The journal is 4.1 G** and cannot be vacuumed without sudo:
`sudo journalctl --vacuum-size=256M` gives it back.

**The calibration corpus was missed the first time**, and the gate's 4-bit leg
fell back to round-to-nearest — 12.5043 instead of 10.8546 — with only a line
of stderr to say so. The gate still failed, so it was not a silent pass, but the
number was misleading. It is regenerated now, and `bench/gate.sh` refuses to
start at all with less than 2 GiB free, because a full disk truncates files
mid-write rather than failing cleanly.
