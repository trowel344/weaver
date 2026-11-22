//! Router-lookahead prefetch must not change a single logit.
//!
//! The prefetch reads layer `L+1`'s predicted experts into a staging window while
//! layer `L` computes. Whatever it guesses, the layer's own routing decides what
//! is used, and a guessed blob is the same bytes a demand read would have
//! fetched — so decode under the prefetch has to be **bit-identical** to plain
//! demand paging at the same cache size. A double read, a staged blob consumed
//! before it landed, or an overwritten one would all show up here.
//!
//! Runs on the host tier always, and on the device tier when a GPU is present
//! (`Q4Paged` falls back to the host tier when it is not).

use std::path::{Path, PathBuf};

use weaver_engine::expert::{write_q4_container, ExpertSource, PagingStats, Q4Paged};
use weaver_engine::model::Model;
use weaver_pager::q4::Layout;

fn fixture() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf/Qwen3MoeForCausalLM");
    if dir.join("config.json").exists() {
        Some(dir)
    } else {
        eprintln!("SKIP router_prefetch: no fixture at {}", dir.display());
        None
    }
}

/// Prefill 4 tokens, then decode `steps` teacher-forced tokens; every step's logits.
fn decode(dir: &Path, use_gpu: bool, router: bool, steps: usize) -> (Vec<Vec<f32>>, PagingStats, bool) {
    let l = Model::load(dir).expect("load fixture");
    let mut model = l.model;
    let res = l.experts.expect("MoE fixture has experts");
    let c = model.cfg.clone();
    let group = 32;
    // Not `temp_dir()`: the device tier reads with `O_DIRECT`, which tmpfs refuses.
    let mut path = std::env::temp_dir();
    path.push(format!(
        "weaver-router-prefetch-{}-{}-{}.bin",
        std::process::id(),
        use_gpu as u8,
        router as u8
    ));
    let container = write_q4_container(&path, &res, group).expect("write container");
    let layout = Layout::new(c.hidden, c.moe_intermediate, group);
    // 5 slots for 8 blobs (2 layers x 4 experts): demand paging misses all the time,
    // and the router window takes 1 of the 5.
    let mut paged = Q4Paged::new(container, layout, c.n_experts, 5, use_gpu);
    let on_gpu = paged.on_gpu();
    if router {
        paged = paged.with_router_prefetch(2);
        assert_eq!(paged.prefetch_slots(), 1, "window is capped to a slice of the cache");
    }
    let toks: Vec<u32> = (0..4 + steps).map(|i| ((i * 7919 + 13) % c.vocab) as u32).collect();
    let mut out = vec![model.forward(&toks[..4], &mut paged)];
    for &t in &toks[4..] {
        out.push(model.forward(&[t], &mut paged));
    }
    let stats = paged.stats();
    drop(paged);
    std::fs::remove_file(&path).ok();
    (out, stats, on_gpu)
}

#[test]
fn router_prefetch_leaves_logits_bit_identical() {
    let Some(dir) = fixture() else { return };
    // Create the CUDA streams on this thread before the reader pool exists:
    // `wg_streams()` creates them lazily without a lock, and the first device
    // calls in this small process would otherwise be several readers at once
    // (measured: plain demand paging failed `copy_in` in ~half of the runs).
    if weaver_engine::gpu::init() {
        if let Some(p) = weaver_engine::gpu::alloc(4096) {
            assert!(weaver_engine::gpu::copy_in(p, &[0u8; 4096]), "warm-up copy");
            weaver_engine::gpu::free_ptr(p);
        }
    }
    for use_gpu in [false, true] {
        let (plain, ps, on_gpu) = decode(&dir, use_gpu, false, 48);
        let (ahead, s, _) = decode(&dir, use_gpu, true, 48);
        let tier = if on_gpu { "device" } else { "host" };
        eprintln!(
            "{tier}: plain misses {} | router misses {} issued {} used {}",
            ps.misses, s.misses, s.prefetch_issued, s.prefetch_used
        );
        assert!(ps.misses > 0, "{tier}: the cache must be small enough to miss");
        assert!(s.prefetch_issued > 0, "{tier}: the router prefetch never issued a read");
        assert!(s.prefetch_used > 0, "{tier}: no staged blob was ever used");
        assert_eq!(plain.len(), ahead.len());
        for (i, (a, b)) in plain.iter().zip(&ahead).enumerate() {
            assert!(a == b, "{tier}: step {i}: logits differ under router prefetch");
        }
        if use_gpu && !on_gpu {
            eprintln!("no GPU: device tier not exercised");
        }
    }
}
