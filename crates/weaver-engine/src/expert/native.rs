//! Experts as a GGUF's own quantized blocks, for any mixture of experts.
//!
//! The native pager ([`GpuExperts`]: slot pools per blob size, a pinned RAM
//! tier, copy-ahead, and the card kernels for every llama.cpp type) was built
//! for Inkling. Here it serves the general engine too: [`write_container`]
//! packs a GGUF's experts (gate and up fused, or in two tensors) into the
//! container it reads, and [`NativeExperts`] is the [`ExpertSource`] that runs a
//! layer's routed experts on the card through it. A model whose experts stay in
//! their checkpoint blocks is not re-rounded into Weaver's int4.

use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use weaver_model::gguf::Gguf;

use super::source::ExpertSource;
use crate::loopedtrans::cache::{ExpertGeom, GpuExperts};
use crate::loopedtrans::gguf::{native_type_ok, NativeLayer, NAT_HDR};
use crate::loopedtrans::{ExpertFmt, Experts, NativeSpec};

/// Each layer's native layout, or why the file cannot be run natively.
pub fn native_layers(g: &Gguf, n_layers: usize, hidden: usize, inter: usize) -> Result<Vec<NativeLayer>, String> {
    (0..n_layers)
        .map(|l| {
            let ty = |stem: &str| g.tensor(&format!("blk.{l}.{stem}.weight")).map(|t| t.ty);
            let t13 = match (ty("ffn_gate_up_exps"), ty("ffn_gate_exps"), ty("ffn_up_exps")) {
                (Some(t), _, _) => t,
                (None, Some(a), Some(b)) if a == b => a,
                (None, Some(a), Some(b)) => {
                    return Err(format!(
                        "layer {l}: gate and up are {} and {} (one fused matrix needs one type)",
                        weaver_model::gguf::type_name(a),
                        weaver_model::gguf::type_name(b)
                    ))
                }
                _ => return Err(format!("layer {l}: no expert gate/up tensors")),
            };
            let t2 = ty("ffn_down_exps").ok_or_else(|| format!("layer {l}: no ffn_down_exps"))?;
            for t in [t13, t2] {
                if !native_type_ok(t) {
                    return Err(format!("layer {l}: expert type {} has no card kernel", weaver_model::gguf::type_name(t)));
                }
            }
            NativeLayer::new(t13, t2, hidden, inter).ok_or_else(|| format!("layer {l}: expert shapes do not tile the blocks"))
        })
        .collect()
}

/// Expert `e` of `layer` as a native blob: header, w13 with gate and up rows
/// interleaved (the kernels' layout), w2. Blocks are copied, not decoded.
fn blob(g: &Gguf, f: &std::fs::File, layer: usize, e: usize, nl: &NativeLayer, hidden: usize, inter: usize) -> std::io::Result<Vec<u8>> {
    let t = |s: &str| g.tensor(&format!("blk.{layer}.{s}.weight")).ok_or_else(|| std::io::Error::other(format!("layer {layer}: no {s}")));
    let mut out = vec![0u8; nl.size];
    let rb = nl.rb13;
    let (mut gate, mut up) = (vec![0u8; inter * rb], vec![0u8; inter * rb]);
    if let Ok(fused) = t("ffn_gate_up_exps") {
        // Gate rows, then up rows.
        let n = 2 * inter * rb;
        let mut m = vec![0u8; n];
        f.read_exact_at(&mut m, fused.offset + (e * n) as u64)?;
        gate.copy_from_slice(&m[..inter * rb]);
        up.copy_from_slice(&m[inter * rb..]);
    } else {
        let n = inter * rb;
        f.read_exact_at(&mut gate, t("ffn_gate_exps")?.offset + (e * n) as u64)?;
        f.read_exact_at(&mut up, t("ffn_up_exps")?.offset + (e * n) as u64)?;
    }
    for k in 0..inter {
        let d0 = NAT_HDR + 2 * k * rb;
        out[d0..d0 + rb].copy_from_slice(&gate[k * rb..(k + 1) * rb]);
        out[d0 + rb..d0 + 2 * rb].copy_from_slice(&up[k * rb..(k + 1) * rb]);
    }
    let n2 = hidden * nl.rb2;
    f.read_exact_at(&mut out[nl.off2..nl.off2 + n2], t("ffn_down_exps")?.offset + (e * n2) as u64)?;
    out[..4].copy_from_slice(b"WNAT");
    for (i, v) in [nl.ty13, nl.ty2, nl.off2 as u32, nl.size as u32].iter().enumerate() {
        out[4 + 4 * i..8 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    out[20..24].copy_from_slice(&1.0f32.to_le_bytes());
    out[24..28].copy_from_slice(&1.0f32.to_le_bytes());
    Ok(out)
}

/// Write `<prefix>.bin` / `<prefix>.json` from the GGUF at `path`.
pub fn write_container(path: &Path, prefix: &Path, n_layers: usize, n_experts: usize, hidden: usize, inter: usize) -> Result<(), String> {
    let g = Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let plan = native_layers(&g, n_layers, hidden, inter)?;
    let slot = plan.iter().map(|p| p.size).max().unwrap_or(0);
    if std::env::var_os("WEAVER_PACK_DRY").is_some() {
        let total: usize = plan.iter().map(|p| p.size * n_experts).sum();
        let int4 = weaver_pager::q4::Layout::new(hidden, inter, weaver_pager::q4::DEFAULT_GROUP).blob_bytes() * n_layers * n_experts;
        eprintln!("  native {:.2} GB, int4 {:.2} GB (slot {:.2} MiB)", total as f64 / 1e9, int4 as f64 / 1e9, slot as f64 / 1048576.0);
        return Ok(());
    }
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let bin = prefix.with_extension("bin");
    let tmp = prefix.with_extension("bin.part");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
    let mut offs = Vec::with_capacity(n_layers);
    let mut at = 0u64;
    for (layer, nl) in plan.iter().enumerate() {
        offs.push(at);
        for e in 0..n_experts {
            let b = blob(&g, &f, layer, e, nl, hidden, inter).map_err(|e| e.to_string())?;
            out.write_all(&b).map_err(|e| e.to_string())?;
        }
        at += (nl.size * n_experts) as u64;
        eprint!("\r  native experts: layer {}/{n_layers}", layer + 1);
    }
    eprintln!();
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    let arr = |v: Vec<String>| format!("[{}]", v.join(","));
    let ones = arr(vec!["1".to_string(); n_layers * n_experts]);
    let meta = format!(
        "{{\"native\":1,\"layers\":{n_layers},\"experts\":{n_experts},\"slot\":{slot},\"ty13\":{},\"ty2\":{},\"size\":{},\"off\":{},\"off2\":{},\"o13\":{ones},\"o2\":{ones}}}",
        arr(plan.iter().map(|p| p.ty13.to_string()).collect()),
        arr(plan.iter().map(|p| p.ty2.to_string()).collect()),
        arr(plan.iter().map(|p| p.size.to_string()).collect()),
        arr(offs.iter().map(|v| v.to_string()).collect()),
        arr(plan.iter().map(|p| p.off2.to_string()).collect()),
    );
    std::fs::write(prefix.with_extension("json"), meta).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &bin).map_err(|e| e.to_string())?;
    Ok(())
}

/// Bytes of `gguf`'s experts as a native container, or `None` when some layer
/// has no card kernel (or the file cannot be read).
pub fn native_bytes(gguf: &Path, n_layers: usize, n_experts: usize, hidden: usize, inter: usize) -> Option<u64> {
    let g = Gguf::open(gguf).ok()?;
    let plan = native_layers(&g, n_layers, hidden, inter).ok()?;
    Some(plan.iter().map(|p| (p.size * n_experts) as u64).sum())
}

/// The native container beside a packed checkpoint (`<model>/experts-nat`),
/// given its `dense/` directory or the model directory.
pub fn container_beside(dir: &Path) -> Option<std::path::PathBuf> {
    let cands = [dir.join("experts-nat"), dir.parent().map(|p| p.join("experts-nat")).unwrap_or_default()];
    cands.into_iter().find(|p| p.with_extension("json").is_file() && p.with_extension("bin").is_file())
}

/// The general engine's native expert source: [`GpuExperts`] over a native
/// container. Routed experts run on the card in one call per layer
/// ([`ExpertSource::moe_dev`]); the host path gets dequantized f32 weights.
pub struct NativeExperts {
    /// The card pager; `None` without a card (every expert then runs on the
    /// host, `host_moe`).
    gx: Option<std::sync::Arc<std::sync::Mutex<GpuExperts>>>,
    /// Reads experts into the RAM tier's free slots in the background.
    _filler: Option<crate::loopedtrans::cache::Filler>,
    geom: ExpertGeom,
    layers: Vec<Experts>,
    /// Never read for native blobs (they come from the container); the pager's
    /// interface wants one for its other formats.
    st: std::sync::Arc<weaver_model::safetensors::SafeTensors>,
    host: Vec<f32>,
    host_key: Option<(usize, usize)>,
    /// Background reads of hinted experts that are on neither the card nor
    /// the RAM tier (Inkling's read-ahead); `WEAVER_NATIVE_PF=0` turns it off.
    pf: Option<crate::loopedtrans::Prefetch>,
    /// The hinted experts of the layers ahead, copied up from the RAM tier
    /// once the current layer's experts are queued (copy-ahead).
    ahead: Vec<(usize, Vec<usize>)>,
}

impl NativeExperts {
    /// `prefix` is the container (`.json` / `.bin`); `placeholder` any
    /// safetensors file of the checkpoint. `kv_reserve`: VRAM to leave for KV.
    pub fn open(prefix: &Path, geom: ExpertGeom, n_layers: usize, placeholder: &Path, kv_reserve: usize) -> Result<NativeExperts, String> {
        crate::loopedtrans::cache::nat_use(&prefix.to_string_lossy());
        let store = crate::loopedtrans::cache::nat_store().ok_or("native container did not open")?;
        if store.size.len() != n_layers {
            return Err(format!("native container has {} layers, the model {n_layers}", store.size.len()));
        }
        let layers: Vec<Experts> = (0..n_layers)
            .map(|l| {
                let r = l * geom.n_experts..(l + 1) * geom.n_experts;
                Experts {
                    fmt: ExpertFmt::Native,
                    layer: l,
                    w13: String::new(),
                    w2: String::new(),
                    outer13: store.o13[r.clone()].to_vec(),
                    outer2: store.o2[r].to_vec(),
                    rows13: 2 * geom.inter,
                    cols13: geom.hidden,
                    rows2: geom.hidden,
                    cols2: geom.inter,
                    nat: Some(NativeSpec {
                        ty13: store.ty13[l],
                        ty2: store.ty2[l],
                        off2: store.off2[l],
                        size: store.size[l],
                        pool: store.pool(l),
                    }),
                }
            })
            .collect();
        let refs: Vec<&Experts> = layers.iter().collect();
        let gx = GpuExperts::new(&geom, &refs, kv_reserve).ok_or("no VRAM for the native expert pools")?;
        let slots: usize = gx.pools.iter().map(|p| p.slots.len()).sum();
        let gx = std::sync::Arc::new(std::sync::Mutex::new(gx));
        let bytes: usize = gx.lock().expect("pager").pools.iter().map(|p| p.slots.len() * p.slot_bytes).sum();
        eprintln!("  native experts: {slots} card slots ({:.2} GiB) of {} experts", bytes as f64 / (1u64 << 30) as f64, n_layers * geom.n_experts);
        let st = std::sync::Arc::new(weaver_model::safetensors::SafeTensors::open(placeholder).map_err(|e| format!("{}: {e}", placeholder.display()))?);
        let filler = (std::env::var("WEAVER_LOOP_RAM_FILL").map_or(true, |v| v != "0")
            && std::env::var("WEAVER_LOOP_RAM_TIER_MIB").map_or(true, |v| v != "0"))
        .then(|| crate::loopedtrans::cache::Filler::start(gx.clone(), st.clone(), layers.iter().map(|l| l.spec()).collect(), geom.n_experts));
        let pf = std::env::var("WEAVER_NATIVE_PF")
            .map_or(true, |v| v != "0")
            .then(|| crate::loopedtrans::Prefetch::new(st.clone(), layers.iter().map(|l| l.spec()).collect()));
        Ok(NativeExperts { gx: Some(gx), _filler: filler, geom, layers, st, host: Vec::new(), host_key: None, pf, ahead: Vec::new() })
    }

    /// The source over a pager someone else built (a looped model's, moved
    /// into the general engine), with its RAM filler and read-ahead.
    pub(crate) fn from_parts(
        gx: Option<std::sync::Arc<std::sync::Mutex<GpuExperts>>>,
        filler: Option<crate::loopedtrans::cache::Filler>,
        pf: Option<crate::loopedtrans::Prefetch>,
        geom: ExpertGeom,
        layers: Vec<Experts>,
        st: std::sync::Arc<weaver_model::safetensors::SafeTensors>,
    ) -> NativeExperts {
        NativeExperts { gx, _filler: filler, geom, layers, st, host: Vec::new(), host_key: None, pf, ahead: Vec::new() }
    }

    /// For a general-engine model: SwiGLU experts (caps off), the container
    /// beside its `dense/`, any of its safetensors files as the placeholder.
    pub fn for_model(cfg: &crate::cfg::ArchConfig, dense: &Path, kv_reserve: usize) -> Result<NativeExperts, String> {
        let prefix = container_beside(dense).ok_or_else(|| format!("no experts-nat container beside {}", dense.display()))?;
        let placeholder = std::fs::read_dir(dense)
            .map_err(|e| e.to_string())?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .ok_or("no safetensors file in the dense directory")?;
        let geom = ExpertGeom {
            hidden: cfg.hidden,
            inter: cfg.moe_intermediate,
            top_k: cfg.top_k,
            n_experts: cfg.n_experts,
            gate_cap: 1.0e6,
            up_cap: 1.0e6,
            vocab: cfg.vocab,
            attn_width: cfg.n_heads * cfg.head_dim,
            core: (0, 0),
            // The general engine's KV mirror and step buffers are allocated
            // before this; what is left is the prefill's batched scratch.
            // `WEAVER_NATIVE_HEADROOM_MIB` overrides.
            headroom: std::env::var("WEAVER_NATIVE_HEADROOM_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(384)
                << 20,
        };
        Self::open(&prefix, geom, cfg.n_layers, &placeholder, kv_reserve)
    }

    /// `(ram tier bytes held, ram hits, blobs saved from the card)`.
    pub fn ram_stats(&self) -> (usize, u64, u64) {
        let Some(g) = &self.gx else { return (0, 0, 0) };
        let g = g.lock().expect("pager");
        (g.ram.bytes(), g.ram.hits(), g.ram.saves())
    }

    pub fn hits(&self) -> (u64, u64) {
        let Some(g) = &self.gx else { return (0, 0) };
        let g = g.lock().expect("pager");
        (g.hits, g.misses)
    }

    /// `(tier capacity, blobs the background filler read, lowest MemAvailable seen)`.
    pub fn ram_detail(&self) -> (usize, u64, u64) {
        let Some(g) = &self.gx else { return (0, 0, 0) };
        let g = g.lock().expect("pager");
        (g.ram.cap(), g.ram.filled(), g.ram.min_avail())
    }

    /// Card slots in the pager's pools (0 without a card).
    pub fn slots(&self) -> usize {
        self.gx.as_ref().map_or(0, |g| g.lock().expect("pager").pools.iter().map(|p| p.slots.len()).sum())
    }
}

impl ExpertSource for NativeExperts {
    fn hidden(&self) -> usize {
        self.geom.hidden
    }

    fn inter(&self) -> usize {
        self.geom.inter
    }

    /// The host fallback: expert `e` dequantized to `gate ++ up ++ down`.
    fn weights(&mut self, layer: usize, expert: usize) -> &[f32] {
        if self.host_key != Some((layer, expert)) {
            let (h, i) = (self.geom.hidden, self.geom.inter);
            let store = crate::loopedtrans::cache::nat_store().expect("native container");
            let nat = self.layers[layer].nat.expect("native layer");
            let mut b = vec![0u8; nat.size];
            store.read_at(layer, expert, &mut b).expect("read native blob");
            let row13 = (b.len() - NAT_HDR).min(nat.off2 - NAT_HDR) / (2 * i);
            let deq = |ty: u32, bytes: &[u8], n: usize| weaver_model::gguf::dequantize(ty, bytes, n).expect("dequantize native blob");
            let mut gate = Vec::with_capacity(i * h);
            let mut up = Vec::with_capacity(i * h);
            for k in 0..i {
                let d0 = NAT_HDR + 2 * k * row13;
                gate.extend(deq(nat.ty13, &b[d0..d0 + row13], h));
                up.extend(deq(nat.ty13, &b[d0 + row13..d0 + 2 * row13], h));
            }
            let rb2 = (nat.size - nat.off2).min(b.len() - nat.off2) / h;
            let mut down = Vec::with_capacity(h * i);
            for r in 0..h {
                let s = nat.off2 + r * rb2;
                down.extend(deq(nat.ty2, &b[s..s + rb2], i));
            }
            let outer = |v: &[f32]| v.get(expert).copied().unwrap_or(1.0);
            let (o13, o2) = (outer(&self.layers[layer].outer13), outer(&self.layers[layer].outer2));
            self.host = gate.into_iter().chain(up).map(|v| v * o13).chain(down.into_iter().map(|v| v * o2)).collect();
            self.host_key = Some((layer, expert));
        }
        &self.host
    }

    fn device_tier(&self) -> bool {
        true
    }

    fn runs_moe(&self) -> bool {
        true
    }

    /// The pager's own host path, with its capped activation (`expert_forward`).
    fn host_moe(&mut self, layer: usize, ids: &[u32], weights: &[f32], x: &[f32]) -> Option<Vec<f32>> {
        let (gc, uc) = (self.geom.gate_cap, self.geom.up_cap);
        let ex = &self.layers[layer];
        let mut y = vec![0.0f32; self.geom.hidden];
        for (&e, &w) in ids.iter().zip(weights) {
            let o = crate::loopedtrans::expert_forward_caps(&self.st, ex, e as usize, w, x, gc, uc).ok()?;
            for (a, v) in y.iter_mut().zip(&o) {
                *a += v;
            }
        }
        Some(y)
    }

    /// A prefill's next layer: read every expert the card does not hold.
    fn shrink_for_prefill(&mut self) -> usize {
        self.gx.as_ref().map_or(0, |g| g.lock().expect("pager").shrink_grown())
    }

    fn prefetch_layer(&mut self, layer: usize, experts: &[u32]) {
        let Some(pf) = &self.pf else { return };
        if layer >= self.layers.len() {
            return;
        }
        let Some(g) = &self.gx else { return };
        crate::loopedtrans::cache::prefetch_cap(self.geom.n_experts + 32);
        let g = g.lock().expect("pager");
        for &e in experts {
            if !g.map.contains_key(&(layer, e as usize)) {
                pf.request(layer, e as usize);
            }
        }
    }

    fn wants_hints(&self) -> bool {
        self.pf.is_some()
    }

    /// A guess at `layer`'s experts: read the ones held nowhere in the
    /// background, and remember them for the copy-ahead after this layer.
    fn hint_layer(&mut self, layer: usize, experts: &[u32]) {
        let Some(pf) = &self.pf else { return };
        if layer >= self.layers.len() {
            return;
        }
        let es: Vec<usize> = experts.iter().map(|&e| e as usize).collect();
        if let Some(g) = &self.gx {
            let g = g.lock().expect("pager");
            for &e in &es {
                if !g.map.contains_key(&(layer, e)) && !g.ram.holds((layer, e)) {
                    pf.request(layer, e);
                }
            }
        }
        self.ahead.retain(|(l, _)| *l != layer);
        self.ahead.push((layer, es));
    }

    fn moe_dev(&mut self, layer: usize, ids: &[u32], weights: &[f32], x_dev: u64, out_dev: u64, n: usize) -> Option<bool> {
        #[cfg(not(cuda))]
        {
            let _ = (layer, ids, weights, x_dev, out_dev, n);
            return None;
        }
        #[cfg(cuda)]
        let picked: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        #[cfg(cuda)]
        let ex = &self.layers[layer];
        #[cfg(cuda)]
        let Some(g) = &self.gx else { return None };
        #[cfg(cuda)]
        let mut g = g.lock().expect("pager");
        #[cfg(cuda)]
        let r = if n == 1 {
            g.run_dev(&self.st, &self.geom, layer, ex, &picked, weights, x_dev, out_dev, self.pf.as_ref())
        } else {
            g.run_rows_dev(&self.st, &self.geom, layer, ex, &picked, weights, x_dev, out_dev, n, self.pf.as_ref())
        };
        #[cfg(cuda)]
        {
            // Copy the layers ahead's guessed experts up from the RAM tier while
            // this one computes; this layer's own hint is spent. (A loop's next
            // application can be an earlier layer, so it is not `l > layer`.)
            self.ahead.retain(|(l, _)| *l != layer);
            if n == 1 && matches!(r, Ok(true)) && !self.ahead.is_empty() {
                let plan: Vec<(usize, &Experts, &[usize])> = self.ahead.iter().map(|(l, es)| (*l, &self.layers[*l], es.as_slice())).collect();
                g.prefetch_vram(&plan);
            }
        }
        #[cfg(cuda)]
        return Some(r.unwrap_or(false));
    }
}
