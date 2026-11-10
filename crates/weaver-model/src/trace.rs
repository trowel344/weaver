//! Routing trace and cache simulator.
//!
//! This is the tool that answers the only question M4 has: **how many experts
//! per layer do we need resident to hit 90%?** It takes a trace of routing
//! decisions and replays it against an LRU or LFU cache of a given capacity,
//! counting expert accesses rather than tokens, because bytes are what the pager
//! pays for.
//!
//! Run it on a real checkpoint's router weights as soon as one is available;
//! until then `route-trace` feeds it a synthetic skewed router.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Lru,
    Lfu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
}

impl CacheStats {
    pub fn accesses(&self) -> u64 {
        self.hits + self.misses
    }

    pub fn hit_rate(&self) -> f64 {
        let n = self.accesses();
        if n == 0 {
            0.0
        } else {
            self.hits as f64 / n as f64
        }
    }
}

#[derive(Clone, Debug)]
pub struct TraceEntry {
    pub layer: u16,
    pub token: u32,
    pub experts: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct RouteTrace {
    pub n_layers: usize,
    pub n_experts: usize,
    pub entries: Vec<TraceEntry>,
}

impl RouteTrace {
    pub fn new(n_layers: usize, n_experts: usize) -> Self {
        Self {
            n_layers,
            n_experts,
            entries: Vec::new(),
        }
    }

    pub fn push(&mut self, layer: u16, token: u32, experts: &[u32]) {
        debug_assert!((layer as usize) < self.n_layers);
        self.entries.push(TraceEntry {
            layer,
            token,
            experts: experts.to_vec(),
        });
    }

    /// Expert access counts per layer.
    pub fn frequency(&self) -> Vec<Vec<u64>> {
        let mut f = vec![vec![0u64; self.n_experts]; self.n_layers];
        for e in &self.entries {
            for &x in &e.experts {
                f[e.layer as usize][x as usize] += 1;
            }
        }
        f
    }

    pub fn simulate(&self, capacity: usize, policy: Policy) -> CacheStats {
        assert!(capacity > 0, "capacity must be positive");
        let mut caches: Vec<LayerCache> = (0..self.n_layers)
            .map(|_| LayerCache::new(capacity.min(self.n_experts), policy))
            .collect();
        let mut stats = CacheStats::default();
        for e in &self.entries {
            let c = &mut caches[e.layer as usize];
            for &x in &e.experts {
                if c.touch(x) {
                    stats.hits += 1;
                } else {
                    stats.misses += 1;
                }
            }
        }
        stats
    }
}

struct LayerCache {
    entries: Vec<(u32, u64)>,
    cap: usize,
    policy: Policy,
    tick: u64,
}

impl LayerCache {
    fn new(cap: usize, policy: Policy) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            cap,
            policy,
            tick: 0,
        }
    }

    fn touch(&mut self, expert: u32) -> bool {
        self.tick += 1;
        if let Some(pos) = self.entries.iter().position(|(e, _)| *e == expert) {
            match self.policy {
                Policy::Lru => self.entries[pos].1 = self.tick,
                Policy::Lfu => self.entries[pos].1 += 1,
            }
            return true;
        }
        if self.entries.len() >= self.cap {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, score))| *score)
                .map(|(i, _)| i)
                .expect("non-empty cache");
            self.entries.swap_remove(victim);
        }
        let score = match self.policy {
            Policy::Lru => self.tick,
            Policy::Lfu => 1,
        };
        self.entries.push((expert, score));
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace_from(layer_entries: &[&[u32]]) -> RouteTrace {
        let mut t = RouteTrace::new(1, 8);
        for (i, e) in layer_entries.iter().enumerate() {
            t.push(0, i as u32, e);
        }
        t
    }

    #[test]
    fn lru_hits_are_counted_exactly() {
        // 0,1 | 0,1 | 2 | 1 | 0  with capacity 2
        let t = trace_from(&[&[0, 1], &[0, 1], &[2], &[1], &[0]]);
        let s = t.simulate(2, Policy::Lru);
        assert_eq!(s.misses, 4, "0,1 then 2 then 0");
        assert_eq!(s.hits, 3, "0,1 then 1");
        assert!((s.hit_rate() - 3.0 / 7.0).abs() < 1e-9);
    }

    #[test]
    fn capacity_one_is_pure_recency() {
        let t = trace_from(&[&[0], &[0], &[1], &[0]]);
        let s = t.simulate(1, Policy::Lru);
        assert_eq!((s.hits, s.misses), (1, 3));
    }

    #[test]
    fn bigger_cache_never_hurts_lru() {
        // Stack property: LRU with a larger cache cannot have a lower hit rate
        // on the same trace (Belady). Guards the simulator against evicting the
        // wrong entry.
        let t = trace_from(&[&[0], &[1], &[2], &[0], &[1], &[3], &[0], &[2], &[1], &[3]]);
        let mut last = -1.0;
        for cap in 1..=8 {
            let r = t.simulate(cap, Policy::Lru).hit_rate();
            assert!(r >= last - 1e-12, "cap {cap}: {r} < {last}");
            last = r;
        }
    }

    #[test]
    fn frequency_counts_per_layer() {
        let mut t = RouteTrace::new(2, 4);
        t.push(0, 0, &[0, 1]);
        t.push(0, 1, &[0]);
        t.push(1, 2, &[3]);
        let f = t.frequency();
        assert_eq!(f[0], vec![2, 1, 0, 0]);
        assert_eq!(f[1], vec![0, 0, 0, 1]);
    }
}
