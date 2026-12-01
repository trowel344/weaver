//! MTP self-speculation on a real dense checkpoint (Qwen3.5-4B shaped: dense
//! MLP, GatedDeltaNet + attention, a one-layer dense `mtp.*` head).
//!
//! Needs a card and a checkpoint: set `WEAVER_MTP_TEST_MODEL=<dir>` (the test
//! returns quietly without it). Pins that greedy speculative decoding at
//! k = 1..=3 emits the plain greedy sequence token for token, that a block cut
//! short by `unwind` leaves the cache a plain decode of the kept tokens would,
//! and that the batched verify is on.

use std::path::Path;

use weaver_engine::expert::NoExperts;
use weaver_engine::gen::argmax;
use weaver_engine::model::Model;
use weaver_engine::mtp::Mtp;
use weaver_engine::mtpdec::MtpDecoder;
use weaver_engine::tokenizer::Tokenizer;

fn set(name: &str, v: &str) {
    if std::env::var_os(name).is_none() {
        std::env::set_var(name, v);
    }
}

#[test]
fn dense_mtp_speculation_is_the_greedy_sequence() {
    let Some(dir) = std::env::var_os("WEAVER_MTP_TEST_MODEL") else {
        eprintln!("WEAVER_MTP_TEST_MODEL not set; skipping");
        return;
    };
    set("WEAVER_GPU", "1");
    set("WEAVER_HOST_BF16", "1");
    set("WEAVER_DENSE_Q4", "1");
    set("WEAVER_SHED_ON_LOAD", "1");
    set("WEAVER_KV_WIDTH", "i8");
    set("WEAVER_CTX", "2048");
    if !weaver_engine::gpu::init() {
        eprintln!("no GPU; skipping");
        return;
    }
    let dir = Path::new(&dir);
    let tok = Tokenizer::open(dir).expect("tokenizer");
    let prompt = tok.encode(
        "The quick brown fox jumps over the lazy dog. In a hole in the ground there lived a hobbit. \
         Write a short explanation of how a hash map resolves collisions, with an example in Rust:\n",
    );
    let mut model = Model::load(dir).expect("load").model;
    model.upload_to_gpu();
    model.load_solved_dense_payload(dir, None).expect("payload");
    model.shed_dense_to_q4();
    assert!(model.prepare_device_verify(None), "device verify did not start");
    model.reserve_kv_mirrors();
    let mut mtp = Mtp::load(dir, &model.cfg, 128, model.cache_width()).expect("load mtp");
    assert!(mtp.is_dense());
    mtp.upload_to_gpu();
    mtp.shed_to_q4();
    mtp.stack.reserve_kv_mirrors();
    assert!(mtp.prepare_device(model.head()));
    let mut dec = MtpDecoder::new(mtp, 1);
    let mut ex = NoExperts;
    let n = prompt.len();
    const NEW: usize = 80;

    model.reset();
    model.forward(&prompt[..n - 1], &mut ex);
    let mut l = model.forward(&prompt[n - 1..], &mut ex);
    let mut plain = Vec::new();
    loop {
        let x = argmax(&l);
        plain.push(x);
        if plain.len() == NEW {
            break;
        }
        l = model.forward(&[x], &mut ex);
    }

    for k in 1..=3 {
        model.reset();
        dec.reset();
        dec.k = k;
        dec.stats = Default::default();
        let l = dec.prefill(&mut model, &mut ex, &prompt);
        let mut out = vec![argmax(&l)];
        while out.len() < NEW {
            let blk = dec.block(&mut model, &mut ex, *out.last().unwrap());
            out.extend_from_slice(&blk);
        }
        out.truncate(NEW);
        assert_eq!(out, plain, "k={k} diverged from plain greedy");
        eprintln!("k={k}: {:.2} tokens per block, {} blocks", dec.stats.emitted as f64 / dec.stats.blocks as f64, dec.stats.blocks);
    }

    // A block cut short: stop after `keep` of its tokens, then continue with a
    // plain step from the pending token; the continuation must match.
    model.reset();
    dec.reset();
    dec.k = 3;
    let l = dec.prefill(&mut model, &mut ex, &prompt);
    let x = argmax(&l);
    let blk = dec.block(&mut model, &mut ex, x);
    let mut emitted = vec![x];
    emitted.extend_from_slice(&blk);
    if blk.len() >= 2 {
        let keep = 1; // the first token of the block only
        dec.unwind(&mut model, keep);
        assert_eq!(model.cache_len(), prompt.len() + keep, "cache after unwind");
        let pending = emitted[keep];
        let next = argmax(&model.forward(&[pending], &mut ex));
        assert_eq!(&emitted[..keep + 1], &plain[..keep + 1]);
        assert_eq!(next, plain[keep + 1], "continuation after unwind");
    }
}
