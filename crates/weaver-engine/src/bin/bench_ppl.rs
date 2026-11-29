//! Perplexity of a corpus, measured by *this* engine.
//!
//! `bench/ref_ppl.py` measures the same corpus with HuggingFace's code. This
//! binary measures it with Weaver, so the two numbers can be compared: the
//! engine's answer to "what does this model think the next token is" has to
//! agree with the reference's, or the speed gates are measuring garbage.
//!
//! ```text
//! cargo run --release --offline -p weaver-engine --bin bench_ppl -- \
//!     target/hf/Qwen2.5-0.5B
//! ```
//!
//! The corpus is the one `bench/ref_ppl.py` writes: `<model>/ppl_corpus.txt`,
//! the joined wikitext-2 text, and `<model>/ppl_tokens.bin`, the token ids
//! HuggingFace produced for it. This binary tokenizes the text with the
//! engine's own [`Tokenizer`] and then *checks* those ids against the file, so
//! a vocabulary difference shows up as a number instead of a wrong PPL.
//!
//! Two ways to score, both of which must agree:
//!
//! * `--mode decode` (default) feeds the corpus one token at a time. Each
//!   `forward(&[t])` returns the logits of the token that was just consumed,
//!   which is exactly the distribution that predicts the *next* token, so the
//!   token at position `i` is scored with the logits of position `i-1`. This
//!   is the path the engine actually runs in production, KV cache and all.
//! * `--mode prefill` runs the whole slice through `forward` in one call and
//!   takes the per-position hidden states from `forward_trace`. `forward`
//!   returns only the *last* row's logits, so the other rows' logits have to
//!   be projected from the trace — the same final norm and the same head, so
//!   the numbers are the ones `forward` would have produced.
//!
//! The KV cache's position bookkeeping is the reason the two are worth
//! comparing: in the decode mode the cache grows by one token per call and
//! RoPE positions are the cache length, while in the prefill mode a single
//! call places `n` rows at positions `0..n`. `tests/families.rs` asserts the
//! two agree; this binary prints both so the assertion is visible on the real
//! corpus and not only on the fixture prompts.
//!
//! Environment (same names as the rest of the repo):
//!
//! * `WEAVER_GPU=1` — mirror the weights into VRAM. The mirror is f32
//!   (`WEAVER_GPU_F32=1` is forced unless the caller sets it), because a
//!   bf16 mirror changes the logits and this binary is a quality gate.
//! * `WEAVER_DENSE_Q4=1` — put the dense half on the card at 4 bits. Only
//!   meaningful with `WEAVER_GPU=1`; this is the "dense at 4 bits"
//!   configuration the A2 gate measures for speed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use weaver_engine::calib;
use weaver_engine::expert::{ExpertSource, NoExperts};
use weaver_engine::model::{Loaded, Model};
use weaver_engine::tokenizer::Tokenizer;

struct Args {
    model: PathBuf,
    tokenizer: Option<PathBuf>,
    corpus: Option<PathBuf>,
    ids: Option<PathBuf>,
    tokens: Option<usize>,
    json: Option<PathBuf>,
    mode: String,
    both: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: bench_ppl <model dir> [--tokenizer DIR|FILE] [--corpus FILE]\n\
         \x20                [--ids FILE] [--tokens N] [--json FILE]\n\
         \x20                [--mode decode|prefill] [--both]"
    );
    std::process::exit(2);
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        model: PathBuf::new(),
        tokenizer: None,
        corpus: None,
        ids: None,
        tokens: None,
        json: None,
        mode: "decode".into(),
        both: false,
    };
    a.model = match it.next() {
        Some(d) => PathBuf::from(d),
        None => usage(),
    };
    while let Some(flag) = it.next() {
        let mut val = || match it.next() {
            Some(v) => v,
            None => usage(),
        };
        match flag.as_str() {
            "--tokenizer" => a.tokenizer = Some(PathBuf::from(val())),
            "--corpus" => a.corpus = Some(PathBuf::from(val())),
            "--ids" => a.ids = Some(PathBuf::from(val())),
            "--tokens" => a.tokens = Some(val().parse().unwrap_or_else(|_| usage())),
            "--json" => a.json = Some(PathBuf::from(val())),
            "--mode" => a.mode = val(),
            "--both" => a.both = true,
            _ => usage(),
        }
    }
    if a.mode != "decode" && a.mode != "prefill" {
        usage();
    }
    a
}

fn main() {
    let args = parse_args();
    if !args.model.join("config.json").exists() {
        eprintln!("no model at {}", args.model.display());
        std::process::exit(2);
    }

    // ---- tokenizer -------------------------------------------------------
    let (tk_dir, tk_desc) = match find_tokenizer(&args.model, args.tokenizer.as_deref()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let tk = Tokenizer::open(&tk_dir).unwrap_or_else(|e| {
        eprintln!("tokenizer: {e}");
        std::process::exit(2);
    });
    println!("tokenizer: {}  [{tk_desc}]", tk_dir.display());

    // ---- corpus ----------------------------------------------------------
    let corpus_path = args
        .corpus
        .clone()
        .unwrap_or_else(|| args.model.join("ppl_corpus.txt"));
    let text = match std::fs::read_to_string(&corpus_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("corpus {}: {e}", corpus_path.display());
            eprintln!("run `python3 bench/ref_ppl.py` first: it writes the corpus");
            std::process::exit(2);
        }
    };
    let mut ids = tk.encode(&text);
    println!(
        "corpus: {} ({} bytes), engine tokenizer -> {} tokens",
        corpus_path.display(),
        text.len(),
        ids.len()
    );

    // The ids HuggingFace produced for the same text. A difference here means
    // the two sides are scoring different tokens, which makes the two PPLs
    // incomparable — so it is reported, loudly. The file's length is also the
    // default number of tokens to score: the reference scored exactly those,
    // and scoring more would make the two numbers incomparable.
    let ids_path = args.ids.clone().unwrap_or_else(|| args.model.join("ppl_tokens.bin"));
    let mut agree: Option<(usize, usize)> = None;
    let mut ref_len = 0usize;
    if let Ok(bytes) = std::fs::read(&ids_path) {
        if bytes.len() % 4 == 0 {
            let ref_ids: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            ref_len = ref_ids.len();
            let n = ref_ids.len().min(ids.len());
            let same = (0..n).filter(|&i| ref_ids[i] == ids[i]).count();
            agree = Some((same, n));
            println!(
                "tokenizer check vs {}: {same}/{n} ids equal{}",
                ids_path.display(),
                if same == n {
                    ""
                } else {
                    "  <-- MISMATCH: the two sides are scoring different tokens"
                }
            );
        }
    }

    let want = args.tokens.unwrap_or(if ref_len > 0 { ref_len } else { ids.len() });
    if want < ids.len() {
        println!("scoring the first {want} of {} tokens", ids.len());
    }
    ids.truncate(want);
    if ids.len() < 2 {
        eprintln!("need at least two tokens");
        std::process::exit(2);
    }

    // ---- model -----------------------------------------------------------
    let Loaded { mut model, mut experts, params, unused } =
        Model::load(&args.model).unwrap_or_else(|e| {
            eprintln!("load {}: {e}", args.model.display());
            std::process::exit(2);
        });
    if !unused.is_empty() {
        eprintln!("note: {} checkpoint tensors unused: {:?}", unused.len(), &unused[..unused.len().min(4)]);
    }
    let mut noexp = NoExperts;
    let gpu = std::env::var("WEAVER_GPU").map(|v| v != "0").unwrap_or(false);
    let q4 = std::env::var("WEAVER_DENSE_Q4").map(|v| v == "1").unwrap_or(false);
    let mut q4_tensors = 0usize;
    if gpu {
        // The mirror is f32: a bf16 mirror changes the logits, and this is the
        // side of the comparison that decides whether the engine is right.
        if std::env::var("WEAVER_GPU_F32").is_err() {
            std::env::set_var("WEAVER_GPU_F32", "1");
        }
        let n = model.upload_to_gpu();
        eprintln!("gpu: {n} tensors mirrored (f32)");
    }
    let src: &mut dyn ExpertSource = match experts.as_mut() {
        Some(r) => r,
        None => &mut noexp,
    };
    if q4 && gpu {
        // A checkpoint that already carries the dense half at 4 bits keeps its
        // own rounding; a plain one is solved here, against calibration data.
        if model.dense_is_quantized() {
            eprintln!("calibration: the dense half already carries a 4-bit payload");
        } else {
            let cache = payload_cache_path(&args.model);
            if cache.exists() {
                let t0 = Instant::now();
                match model.load_dense_payloads(&cache) {
                    Ok(n) => eprintln!(
                        "calibration: {n} payloads from {} in {:.1}s",
                        cache.display(),
                        t0.elapsed().as_secs_f32()
                    ),
                    Err(e) => eprintln!("calibration: {}: {e}", cache.display()),
                }
                weaver_engine::gpu::release_all();
                model.upload_to_gpu();
            } else if calibrate_dense(&mut model, &tk, &args.model, src) {
                // The mirrors point at weights that have just been replaced by
                // payloads; free them and re-mirror what is still full width.
                weaver_engine::gpu::release_all();
                model.upload_to_gpu();
                match model.save_dense_payloads(&cache) {
                    Ok(n) => eprintln!("  wrote {n} payloads to {}", cache.display()),
                    Err(e) => eprintln!("  could not write {}: {e}", cache.display()),
                }
            }
        }
    }
    if q4 {
        // The dense half at 4 bits. Two ways to get there:
        //
        // * the checkpoint ships the payload (a GPTQ checkpoint, or a directory
        //   packed by `weaver pack-q4`): its rounding is used as it is;
        // * the checkpoint is plain: the dense half is *solved* against
        //   calibration data first, so the rounding is chosen to minimize the
        //   layer's output error rather than each weight's own error.
        //
        // The second path costs a calibration pass — a forward run over the
        // calibration corpus — and a solve. It is the difference between
        // +33% perplexity and the GPTQ band.
        let (n, before) = model.shed_dense_to_q4();
        q4_tensors = n;
        eprintln!(
            "gpu: dense half at 4 bits: {n} tensors, {:.0} -> {:.0} MiB vram",
            before as f64 / (1024.0 * 1024.0),
            weaver_engine::gpu::resident_bytes() as f64 / (1024.0 * 1024.0)
        );
        if !gpu {
            eprintln!("gpu: WEAVER_DENSE_Q4 needs WEAVER_GPU=1; nothing was shed");
        }
    }
    println!("model: {}  ({} params)", args.model.display(), params);

    // ---- scoring ---------------------------------------------------------
    let n = ids.len();
    let mut results: Vec<(&str, f64, f64)> = Vec::new(); // (mode, nll_sum, secs)

    let want_decode = args.both || args.mode == "decode";
    let want_prefill = args.both || args.mode == "prefill";
    if want_decode {
        let t = Instant::now();
        let (sum, scored) = score_decode(&mut model, &ids, src);
        let secs = t.elapsed().as_secs_f64();
        println!(
            "decode: {scored} tokens scored in {secs:.1} s ({:.2} tok/s)",
            scored as f64 / secs
        );
        results.push(("decode", sum, secs));
    }
    if want_prefill {
        let t = Instant::now();
        let (sum, scored) = score_prefill(&mut model, &ids, src);
        let secs = t.elapsed().as_secs_f64();
        println!(
            "prefill: {scored} tokens scored in {secs:.1} s ({:.2} tok/s)",
            scored as f64 / secs
        );
        results.push(("prefill", sum, secs));
    }

    let ppl_of = |sum: f64, scored: usize| -> f64 { (sum / scored as f64).exp() };
    for (mode, sum, secs) in &results {
        let scored = n - 1;
        println!(
            "{mode}: ppl {:.4}  (mean nll {:.6} over {scored} tokens, {secs:.1} s)",
            ppl_of(*sum, scored),
            sum / scored as f64
        );
    }
    if results.len() == 2 {
        let a = ppl_of(results[0].1, n - 1);
        let b = ppl_of(results[1].1, n - 1);
        println!(
            "decode vs prefill: {:.6} vs {:.6}  (delta {:.2e}, {:.4}%)",
            a,
            b,
            (a - b).abs(),
            (a - b).abs() / a * 100.0
        );
    }

    if let Some(path) = &args.json {
        let mut o = String::new();
        let (mode, sum, _) = results[0];
        let scored = n - 1;
        o.push_str(&format!(
            "{{\n \"model\": {:?},\n \"corpus\": {:?},\n \"corpus_bytes\": {},\n \"tokens\": {n},\n \"scored\": {scored},\n \"mode\": {mode:?},\n \"nll_sum\": {sum:.10},\n \"nll_mean\": {:.10},\n \"ppl\": {:.6},\n \"tokenizer\": {:?},\n \"tokenizer_source\": {tk_desc:?},\n \"gpu\": {gpu},\n \"dense_q4_tensors\": {q4_tensors},\n",
            args.model.display().to_string(),
            corpus_path.display().to_string(),
            text.len(),
            sum / scored as f64,
            ppl_of(sum, scored),
            tk_dir.display().to_string(),
        ));
        if let Some((same, tot)) = agree {
            o.push_str(&format!(" \"tokenizer_ids_equal\": {same},\n \"tokenizer_ids_total\": {tot},\n"));
        }
        for (m, s, _) in &results {
            o.push_str(&format!(
                " \"ppl_{m}\": {:.6},\n",
                ppl_of(*s, scored)
            ));
        }
        o.push_str(" \"params\": ");
        o.push_str(&params.to_string());
        o.push_str("\n}\n");
        std::fs::write(path, o).unwrap_or_else(|e| {
            eprintln!("write {}: {e}", path.display());
            std::process::exit(2);
        });
        println!("wrote {}", path.display());
    }
}

/// How many calibration windows the dense solve uses (`WEAVER_CALIB_SAMPLES`,
/// default 64). One function for both the solve and the cache key: the two
/// used to default differently (16 and 32), so a default run solved from 16
/// windows and filed the payload under a name that said 32.
///
/// 64 windows of 512 tokens is 32k calibration tokens: twice what the release
/// candidate used, and still an eighth of the reference GPTQ solve (128 x
/// 2048). With group 32 this is the pair that puts the 4-bit leg inside the
/// bar with the head still quantized (`bench/QUALITY.md`).
fn calib_samples() -> usize {
    std::env::var("WEAVER_CALIB_SAMPLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64)
}

/// Where the solved payload is cached.
///
/// The calibration parameters are in the name: a different corpus size is a
/// different solve, and the cache must not be reused across it.
fn payload_cache_path(model_dir: &Path) -> PathBuf {
    let samples = calib_samples();
    let seqlen: usize = std::env::var("WEAVER_CALIB_SEQLEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let group: usize = std::env::var("WEAVER_DENSE_GROUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(weaver_engine::model::DENSE_GROUP);
    let act = if std::env::var("WEAVER_ACT_ORDER").map(|v| v == "0").unwrap_or(false) {
        "noact"
    } else {
        "act"
    };
    // The cache key has to carry everything that changes the *result*, or a
    // sweep over the recipe would silently reuse the wrong payload and report
    // the same number for every setting. The damping and the scale search are
    // both part of the solve, so both are in the key.
    let damp = std::env::var("WEAVER_DAMP")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(weaver_engine::gptq_solve::DAMP);
    // The calibration mode is part of the key too: a sequential solve and a
    // one-shot solve produce different payloads from the same statistics, and
    // reusing one for the other would make a comparison meaningless.
    let seq = if weaver_engine::calib_seq::sequential_requested() {
        "seq"
    } else {
        "oneshot"
    };
    // And so is the head's width: the head is 27% of a small model's
    // parameters, and whether it is quantized changes the payload. Leaving it
    // out of the key meant a run with the head at f32 could hand its payload
    // to a run that wanted the head quantized.
    let head = match std::env::var("WEAVER_HEAD_BITS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(0) => "h0",
        _ => "h4",
    };
    let search = if std::env::var("WEAVER_SCALE_SEARCH")
        .map(|v| v != "0")
        .unwrap_or(true)
    {
        "s"
    } else {
        "n"
    };
    model_dir.join(format!(
        "dense_q4-{samples}x{seqlen}g{group}{act}d{damp:.4}{search}{seq}{head}.wvq4"
    ))
}

/// Collect the calibration statistics and solve the dense half against them.
///
/// The corpus is a plain text file: `<model>/calib_corpus.txt`, or whatever
/// `WEAVER_CALIB_TEXT` points at. It is *train* text and never the corpus that
/// is being scored — a solve that had seen the test set would be measuring
/// nothing.
///
/// Returns `true` when the dense half was solved. `WEAVER_CALIB=0` skips the
/// whole thing, which leaves the dense half at round-to-nearest.
fn calibrate_dense(
    model: &mut Model,
    tk: &Tokenizer,
    model_dir: &Path,
    src: &mut dyn ExpertSource,
) -> bool {
    if std::env::var("WEAVER_CALIB").map(|v| v == "0").unwrap_or(false) {
        eprintln!("calibration: skipped (WEAVER_CALIB=0)");
        return false;
    }
    let path = std::env::var("WEAVER_CALIB_TEXT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| model_dir.join("calib_corpus.txt"));
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("calibration: {}: {e}", path.display());
            eprintln!("  the dense half stays at round-to-nearest without it.");
            eprintln!(
                "  write one with: python3 crates/weaver-engine/src/bin/calib_corpus.py --out {}",
                path.display()
            );
            eprintln!("  (run that from the repository root)");
            return false;
        }
    };
    let ids = tk.encode(&text);
    let seqlen: usize = std::env::var("WEAVER_CALIB_SEQLEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let samples = calib_samples();
    // Random windows, the way GPTQ calibrates: the first window of a corpus
    // is one article, and a Hessian estimated from one article describes that
    // article.
    let seqs = if std::env::var("WEAVER_CALIB_CONTIGUOUS").is_ok() {
        calib::sequences(&ids, seqlen, samples)
    } else {
        calib::random_sequences(&ids, seqlen, samples, 0x5eed_1234)
    };
    if seqs.is_empty() {
        eprintln!(
            "calibration: {} has {} tokens, not enough for one {seqlen}-token sequence",
            path.display(),
            ids.len()
        );
        return false;
    }
    eprintln!(
        "calibration: {} sequences of {seqlen} tokens from {} ({} tokens)",
        seqs.len(),
        path.display(),
        ids.len()
    );
    let t0 = Instant::now();
    let n = if weaver_engine::calib_seq::sequential_requested() {
        // Sequential: solve a layer, then re-run the calibration forward with
        // that layer quantized, so the next layer is calibrated against the
        // activations it will actually see. The forward is layer-by-layer
        // already, so the passes chain rather than costing one per layer.
        let group = model.dense_group();
        let n_layers = model.layers.len();
        let mut solved = 0usize;
        for layer in 0..n_layers {
            let collector = calib::Collector::new(n_layers);
            calib::set_sink(Some(collector.sink()));
            let t = Instant::now();
            for seq in &seqs {
                model.reset();
                model.forward(seq, src);
            }
            calib::set_sink(None);
            solved += model.quantize_layer_gptq(layer, &collector, group);
            eprintln!(
                "\r  sequential: layer {}/{} solved ({solved} projections, {:.0}s)   ",
                layer + 1,
                n_layers,
                t.elapsed().as_secs_f32()
            );
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
        // The head last: it sees the output of every quantized layer.
        let collector = calib::Collector::new(n_layers);
        calib::set_sink(Some(collector.sink()));
        for seq in &seqs {
            model.reset();
            model.forward(seq, src);
        }
        calib::set_sink(None);
        solved += model.quantize_head_gptq(&collector, group);
        solved
    } else {
        let collector = calib::Collector::new(model.layers.len());
        calib::set_sink(Some(collector.sink()));
        for (i, seq) in seqs.iter().enumerate() {
            model.reset();
            model.forward(seq, src);
            if i % 4 == 3 || i + 1 == seqs.len() {
                eprint!(
                    "\r  calibration: {}/{} sequences  {:.0}s",
                    i + 1,
                    seqs.len(),
                    t0.elapsed().as_secs_f32()
                );
                let _ = std::io::Write::flush(&mut std::io::stderr());
            }
        }
        calib::set_sink(None);
        eprintln!(
            "\r  calibration: {} sequences in {:.1}s",
            seqs.len(),
            t0.elapsed().as_secs_f32()
        );
        let t1 = Instant::now();
        let n = model.quantize_dense_gptq(&collector);
        eprintln!("  solved: {n} projections in {:.1}s", t1.elapsed().as_secs_f32());
        n
    };
    if let Some(r) = weaver_engine::gptq_solve::ratio_report() {
        eprintln!("  output error vs round-to-nearest: {r:.3} (lower is better)");
    }
    n > 0
}

/// `log p(target)` from the logits, in f64.///
/// The softmax is computed the way `torch.log_softmax` computes it on a f64
/// tensor — subtract the max, exponentiate, sum, divide — so the reference
/// script and this binary agree to the last digit instead of differing by the
/// f32 rounding of the reference's own arithmetic.
fn logprob(logits: &[f32], target: u32) -> f64 {
    let mut max = f64::NEG_INFINITY;
    for &v in logits {
        let v = v as f64;
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        sum += ((v as f64) - max).exp();
    }
    ((logits[target as usize] as f64) - max) - sum.ln()
}

/// The negative log-likelihood of `target`: the quantity a perplexity is the
/// exponential of.
fn nll(logits: &[f32], target: u32) -> f64 {
    -logprob(logits, target)
}

/// One token at a time. `forward(&[t])` returns the logits of the token that
/// was consumed, so the token at position `i` is scored with the logits of
/// position `i-1`: the call for `ids[i-1]` is the one that predicts `ids[i]`.
fn score_decode(model: &mut Model, ids: &[u32], src: &mut dyn ExpertSource) -> (f64, usize) {
    model.reset();
    let mut sum = 0.0f64;
    let mut scored = 0usize;
    let t0 = Instant::now();
    for i in 0..ids.len() - 1 {
        let logits = model.forward(&[ids[i]], src);
        if std::env::var("WEAVER_PPL_DEBUG").is_ok() && i < 3 {
            let mut mx = f32::NEG_INFINITY;
            let mut mn = f32::INFINITY;
            for &v in logits.iter() {
                mx = mx.max(v);
                mn = mn.min(v);
            }
            let am = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            eprintln!(
                "  i={i} tok={} next={} argmax={am} max={mx} min={mn} lp={}",
                ids[i],
                ids[i + 1],
                nll(&logits, ids[i + 1])
            );
        }
        sum += nll(&logits, ids[i + 1]);
        scored += 1;
        if scored % 256 == 0 {
            eprintln!(
                "  decode {scored}/{} ({:.1} tok/s)",
                ids.len() - 1,
                scored as f64 / t0.elapsed().as_secs_f64()
            );
        }
    }
    (sum, scored)
}

/// The whole slice in one call. `forward` returns the last row's logits only,
/// so the other rows come from `forward_trace`, which hands back the hidden
/// state after every layer — the last of which is the input to the final norm
/// and the head.
fn score_prefill(model: &mut Model, ids: &[u32], src: &mut dyn ExpertSource) -> (f64, usize) {
    model.reset();
    let hidden = model.cfg.hidden;
    let vocab = model.cfg.vocab;
    let eps = model.cfg.rms_eps;
    let tied = model.tied;
    let (_last, trace) = model.forward_trace(ids, src);
    let states = trace
        .last()
        .expect("forward_trace returned no hidden states")
        .clone();
    let head = if tied { &model.embed } else { &model.lm_head };
    let mut sum = 0.0f64;
    let mut logits = vec![0.0f32; vocab];
    for i in 0..ids.len() - 1 {
        let mut h = states[i * hidden..(i + 1) * hidden].to_vec();
        weaver_engine::math::rmsnorm(&mut h, &model.norm, eps);
        weaver_engine::math::matvec_w(head, vocab, hidden, &h, None, &mut logits);
        sum += nll(&logits, ids[i + 1]);
    }
    (sum, ids.len() - 1)
}

// ---- tokenizer discovery ------------------------------------------------

fn hub_dir() -> PathBuf {
    match std::env::var("HF_HOME") {
        Ok(h) if !h.is_empty() => PathBuf::from(h).join("hub"),
        _ => PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".cache")
            .join("huggingface")
            .join("hub"),
    }
}

fn config_of(dir: &Path) -> Option<HashMap<String, u64>> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let j = weaver_model::json::Json::parse(&text).ok()?;
    let mut out = HashMap::new();
    for k in ["vocab_size", "hidden_size", "num_hidden_layers"] {
        if let Some(v) = j.get(k).and_then(|v| v.as_u64()) {
            out.insert(k.to_string(), v);
        }
    }
    Some(out)
}

/// FNV-1a over the file, so two candidate tokenizers can be compared without a
/// hash crate.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Find a `tokenizer.json` for `model_dir`.
///
/// A fixture directory holds weights only, so the vocabulary comes from the
/// HuggingFace hub cache. Candidates are the snapshots whose `config.json`
/// agrees with the fixture's on `vocab_size`, `hidden_size` and
/// `num_hidden_layers`; if several remain they must be the *same* file
/// (Qwen2.5's base and Instruct snapshots ship identical tokenizers), or the
/// choice is refused rather than guessed.
fn find_tokenizer(
    model_dir: &Path,
    override_dir: Option<&Path>,
) -> Result<(PathBuf, String), String> {
    if let Some(d) = override_dir {
        let p = if d.is_dir() {
            d.join("tokenizer.json")
        } else {
            d.to_path_buf()
        };
        if p.exists() {
            let dir = if d.is_dir() {
                d.to_path_buf()
            } else {
                d.parent().unwrap_or(d).to_path_buf()
            };
            return Ok((dir, "override".into()));
        }
        return Err(format!("--tokenizer {}: no such file", d.display()));
    }
    let local = model_dir.join("tokenizer.json");
    if local.exists() {
        return Ok((model_dir.to_path_buf(), "model dir".into()));
    }
    let want = config_of(model_dir).unwrap_or_default();
    let hub = hub_dir();
    let mut cands: Vec<(PathBuf, String, u64)> = Vec::new();
    if let Ok(repos) = std::fs::read_dir(&hub) {
        for repo in repos.flatten() {
            let name = repo.file_name().to_string_lossy().to_string();
            if !name.starts_with("models--") {
                continue;
            }
            let snaps = repo.path().join("snapshots");
            let Ok(snaps) = std::fs::read_dir(&snaps) else {
                continue;
            };
            for snap in snaps.flatten() {
                let dir = snap.path();
                let tk = dir.join("tokenizer.json");
                if !tk.exists() {
                    continue;
                }
                if let Some(cfg) = config_of(&dir) {
                    let same = want
                        .iter()
                        .all(|(k, v)| cfg.get(k).map_or(true, |c| c == v));
                    if !same {
                        continue;
                    }
                }
                let h = std::fs::read(&tk).map(|b| fnv1a(&b)).unwrap_or(0);
                cands.push((dir.clone(), name.clone(), h));
            }
        }
    }
    if cands.is_empty() {
        return Err(format!(
            "no tokenizer found for {}. Put tokenizer.json next to the fixture,\n\
             or pass --tokenizer DIR.",
            model_dir.display()
        ));
    }
    let h = cands[0].2;
    if cands.iter().any(|c| c.2 != h) {
        let mut list: Vec<String> = cands.iter().map(|c| c.0.display().to_string()).collect();
        list.sort();
        return Err(format!(
            "several different tokenizers match this model; pick one:\n  {}",
            list.join("\n  ")
        ));
    }
    Ok((cands[0].0.clone(), format!("hub cache ({})", cands[0].1)))
}
