//! Expert miss deferral (`WEAVER_DEFER`, `defer.rs`) on the Qwen3-MoE fixture.
//!
//! Deferral changes the arithmetic on purpose (a late expert joins the residual
//! one layer late), so the host test cannot be a bit-identity test. Pinned:
//!
//! * deferral actually happens when the cache misses, and nothing is dropped;
//! * a source that never reports a miss (`is_resident` = `None`) runs the
//!   unchanged path — bit-identical logits with the switch on;
//! * the deferred run stays close to the plain one (same top-1 on most steps),
//!   i.e. the late experts are added, not lost;
//! * the device-resident decode defers exactly like the host path: same
//!   decisions, logits within the device decode's own tolerance.
//!
//! This binary sets `WEAVER_DEFER` for its whole process, so it lives in its own
//! test file.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use weaver_engine::expert::{write_q4_container, ExpertSource, ExpertWeights, PagingStats, Q4Paged};
use weaver_engine::gen::argmax;
use weaver_engine::model::Model;
use weaver_pager::q4::Layout;

static SERIAL: Mutex<()> = Mutex::new(());

fn arm() {
    // Rank cut 1: only the top expert is guaranteed immediate.
    std::env::set_var("WEAVER_DEFER", "1");
    assert_eq!(weaver_engine::defer::rank_cut(), Some(1));
}

fn fixture() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/hf/Qwen3MoeForCausalLM");
    if dir.join("config.json").exists() {
        Some(dir)
    } else {
        eprintln!("SKIP defer: no fixture at {}", dir.display());
        None
    }
}

/// The same pager, with residency hidden: deferral can never pick an expert.
struct Blind(Q4Paged);

impl ExpertSource for Blind {
    fn hidden(&self) -> usize {
        self.0.hidden()
    }
    fn inter(&self) -> usize {
        self.0.inter()
    }
    fn weights(&mut self, layer: usize, expert: usize) -> &[f32] {
        self.0.weights(layer, expert)
    }
    fn expert(&mut self, layer: usize, expert: usize) -> ExpertWeights<'_> {
        self.0.expert(layer, expert)
    }
    // The same arithmetic as the pager it wraps (the CPU tier computes a
    // layer's experts here): the two sources may differ only in deferral.
    fn expert_mlp_batch(&mut self, layer: usize, ids: &[u32], x: &[f32], hidden: usize, inter: usize, ys: &mut [f32]) -> bool {
        self.0.expert_mlp_batch(layer, ids, x, hidden, inter, ys)
    }
    fn begin_layer(&mut self, layer: usize, experts: &[u32]) {
        self.0.begin_layer(layer, experts)
    }
    fn next_ready(&mut self, layer: usize, pending: &mut Vec<u32>) -> Option<u32> {
        self.0.next_ready(layer, pending)
    }
    fn stats(&self) -> PagingStats {
        self.0.stats()
    }
}

fn toks(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7919 + 13) % vocab) as u32).collect()
}

fn decode(dir: &Path, blind: bool, steps: usize) -> Vec<Vec<f32>> {
    let l = Model::load(dir).expect("load fixture");
    let mut model = l.model;
    let res = l.experts.expect("MoE fixture has experts");
    let c = model.cfg.clone();
    let group = 32;
    let mut path = std::env::temp_dir();
    path.push(format!("weaver-defer-{}-{}.bin", std::process::id(), blind as u8));
    let container = write_q4_container(&path, &res, group).expect("write container");
    let layout = Layout::new(c.hidden, c.moe_intermediate, group);
    // 3 slots for 8 blobs (2 layers x 4 experts, top-2): misses all the time.
    let paged = Q4Paged::new(container, layout, c.n_experts, 3, false);
    let t = toks(4 + steps, c.vocab);
    let mut out = Vec::new();
    if blind {
        let mut src = Blind(paged);
        out.push(model.forward(&t[..4], &mut src));
        for &x in &t[4..] {
            out.push(model.forward(&[x], &mut src));
        }
    } else {
        let mut src = paged;
        out.push(model.forward(&t[..4], &mut src));
        for &x in &t[4..] {
            out.push(model.forward(&[x], &mut src));
        }
    }
    std::fs::remove_file(&path).ok();
    out
}

#[test]
fn deferral_defers_misses_and_keeps_their_contribution() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    arm();
    let Some(dir) = fixture() else { return };

    let s0 = weaver_engine::defer::stats();
    let plain = decode(&dir, true, 48);
    let s1 = weaver_engine::defer::stats();
    assert_eq!(s1.deferred, s0.deferred, "a blind source must never defer");

    let late = decode(&dir, false, 48);
    let s2 = weaver_engine::defer::stats();
    let deferred = s2.deferred - s1.deferred;
    eprintln!("deferred {deferred} experts over 48 steps, dropped {}", s2.dropped - s1.dropped);
    assert!(deferred > 0, "a 3-slot cache must produce deferrable misses");
    assert_eq!(s2.dropped, s1.dropped, "a deferred expert was dropped instead of added");

    // The prefill (n > 1) never defers: identical.
    assert!(plain[0] == late[0], "prefill logits changed under deferral");
    let mut agree = 0;
    let mut max_rel = 0.0f32;
    for (a, b) in plain.iter().zip(&late).skip(1) {
        if argmax(a) == argmax(b) {
            agree += 1;
        }
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        let den: f32 = a.iter().map(|x| x.abs()).fold(0.0, f32::max).max(1e-6);
        max_rel = max_rel.max(num / den);
        assert!(b.iter().all(|v| v.is_finite()), "non-finite logits under deferral");
    }
    eprintln!("top-1 agreement {agree}/48, max relative logit change {max_rel:.3e}");
    assert!(max_rel > 0.0, "deferral deferred experts but changed nothing");
    // A random tiny fixture is a harsh test of a semantic approximation; the bar
    // is "the late experts are still in there", not production quality.
    assert!(agree >= 36, "top-1 agreement {agree}/48 — late experts look lost");
}

/// The device-resident decode's deferral against the host path's: both sides
/// page 4-bit experts on the device tier with the same 5 slots, so residency —
/// and therefore every deferral decision — evolves identically, and the logits
/// must agree to the device decode's own tolerance (`tests/devdec.rs`).
#[test]
fn device_decode_defers_like_the_host_path() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    arm();
    let Some(dir) = fixture() else { return };
    if !weaver_engine::gpu::init() {
        eprintln!("SKIP defer device: no GPU");
        return;
    }
    // Create the CUDA streams on this thread before any reader pool exists.
    if let Some(p) = weaver_engine::gpu::alloc(4096) {
        assert!(weaver_engine::gpu::copy_in(p, &[0u8; 4096]), "warm-up copy");
        weaver_engine::gpu::free_ptr(p);
    }
    let steps = 32;
    let mut outs = Vec::new();
    let mut counts = Vec::new();
    let mut files = Vec::new();
    for device in [true, false] {
        let l = Model::load(&dir).expect("load fixture");
        let mut m = l.model;
        assert!(m.upload_to_gpu() > 0, "nothing reached the card");
        m.set_device_decode(device);
        let res = l.experts.expect("MoE fixture has experts");
        let c = m.cfg.clone();
        let mut path = std::env::temp_dir();
        path.push(format!("weaver-defer-dev-{}-{}.bin", std::process::id(), device as u8));
        let cont = write_q4_container(&path, &res, 32).expect("container");
        let layout = Layout::new(c.hidden, c.moe_intermediate, 32);
        let mut q = Q4Paged::new(cont, layout, c.n_experts, 5, true);
        let t = toks(4 + steps, c.vocab);
        let d0 = weaver_engine::defer::stats();
        let s0 = weaver_engine::devdec::prof().0;
        let mut o = vec![m.forward(&t[..4], &mut q)];
        for &x in &t[4..] {
            o.push(m.forward(&[x], &mut q));
        }
        let d1 = weaver_engine::defer::stats();
        let ran = weaver_engine::devdec::prof().0 - s0;
        if device {
            assert!(ran >= steps as u64, "device path ran {ran} of {steps} steps");
        } else {
            assert_eq!(ran, 0, "host side ran the device path");
        }
        assert_eq!(d1.dropped, d0.dropped, "device={device}: a deferred expert was dropped");
        counts.push(d1.deferred - d0.deferred);
        outs.push(o);
        drop(q);
        files.push(path);
    }
    for f in files {
        std::fs::remove_file(f).ok();
    }
    eprintln!("deferred: device {} host {}", counts[0], counts[1]);
    assert!(counts[0] > 0, "the device path never deferred");
    assert_eq!(counts[0], counts[1], "device and host deferred different expert counts");
    for (i, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
        let scale = b.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst <= 2e-4 * scale, "step {i}: device vs host differ by {worst:e} (scale {scale})");
    }
}
