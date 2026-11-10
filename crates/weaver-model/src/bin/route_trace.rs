//! route-trace: hit rate vs experts-resident-per-layer, for a synthetic router.
//!
//! The point is not the absolute numbers (they depend on a made-up popularity
//! skew) but the *shape*: how much cache buys 90%, and whether LFU beats LRU on
//! a long-tailed router. Re-run with real gate weights once a checkpoint is
//! available — `gate_logits` + `route` are the same code paths the engine uses.

use weaver_model::router::{gate_logits, route};
use weaver_model::trace::{Policy, RouteTrace};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() % 1_000_000) as f32 / 1_000_000.0
    }

    fn normal(&mut self) -> f32 {
        // Box-Muller, clamped away from log(0)
        let u1 = self.unit().max(1e-6);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let layers: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(27);
    let experts: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let top_k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(512);
    let hidden: usize = 256;

    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_1234);

    // Popularity skew: expert e gets a Zipf-ish bias, which is what real MoE
    // routers look like (a handful of generalists dominate, a long tail fires
    // rarely). Without skew every cache looks the same and the simulator is
    // useless.
    let bias: Vec<f32> = (0..experts)
        .map(|e| 4.0 / ((e + 1) as f32).powf(1.15))
        .collect();

    let gates: Vec<Vec<f32>> = (0..layers)
        .map(|_| (0..experts * hidden).map(|_| rng.normal() * 0.02).collect())
        .collect();

    let mut trace = RouteTrace::new(layers, experts);
    for t in 0..tokens {
        // A hidden state that drifts slowly, so consecutive tokens share experts
        // (real decode looks like this; i.i.d. states would understate locality).
        let mut x: Vec<f32> = (0..hidden).map(|_| rng.normal()).collect();
        for l in 0..layers {
            let logits = gate_logits(&x, &gates[l], experts);
            let logits: Vec<f32> = logits.iter().zip(&bias).map(|(a, b)| a + b).collect();
            let r = route(&logits, top_k);
            trace.push(l as u16, t as u32, &r.experts);
            for (i, v) in x.iter_mut().enumerate() {
                // slow rotation, so the router's choice is correlated token-to-token
                let angle = (i as f32) * 0.01;
                *v = 0.98 * *v + 0.02 * angle.sin();
            }
        }
    }

    // Popularity is a property of the expert, not of a (layer, expert) cell, so
    // aggregate across layers before taking the top 8. Summing cells instead
    // reports "top 8 layer-expert pairs", which is just "whichever cell is in
    // first place in 8 different layers" and hides the skew entirely.
    let freq = trace.frequency();
    let total: u64 = freq.iter().flatten().sum();
    let mut per_expert = vec![0u64; experts];
    for layer in &freq {
        for (e, &c) in layer.iter().enumerate() {
            per_expert[e] += c;
        }
    }
    let mut flat = per_expert.clone();
    flat.sort_unstable_by(|a, b| b.cmp(a));
    let top8: u64 = flat.iter().take(8).sum();
    println!(
        "trace: {layers} layers x {tokens} tokens, {experts} experts, top-{top_k}\n\
         accesses: {total}, top-8 experts carry {:.1}% of them (uniform = 12.5%)\n",
        100.0 * top8 as f64 / total as f64
    );

    println!(
        "{:>6}  {:>10}  {:>10}  {:>12}",
        "res/lyr", "LRU hit%", "LFU hit%", "cache MiB*"
    );
    println!("{}", "-".repeat(44));
    for cap in [2usize, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
        let lru = trace.simulate(cap, Policy::Lru);
        let lfu = trace.simulate(cap, Policy::Lfu);
        println!(
            "{:>6}  {:>9.2}%  {:>9.2}%  {:>12}",
            cap,
            lru.hit_rate() * 100.0,
            lfu.hit_rate() * 100.0,
            cap * layers * 3 * 1408 * 2048 / 2 / (1 << 20) // 4-bit, DeepSeek-V2-Lite dims
        );
    }
    println!(
        "\n*cache MiB assumes 3 x 1408 x 2048 params/expert at 4-bit (DeepSeek-V2-Lite);\n\
         the hit rates themselves depend only on the routing trace."
    );
}
