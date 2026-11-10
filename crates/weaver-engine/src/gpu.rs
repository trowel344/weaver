//! VRAM-resident weights and a device GEMV, called through a raw FFI shim.
//!
//! The mirror is keyed by `(address, len)` of the host tensor, so `math::matvec`
//! can dispatch to the GPU with no changes at the call sites and no handle
//! plumbing through attention and MoE. A weight that was never uploaded simply
//! runs on the CPU, which keeps the two paths directly comparable.

#[cfg(cuda)]
mod imp {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    extern "C" {
        fn wg_init(device: i32) -> i32;
        fn wg_count() -> i32;
        fn wg_mem_info(free_bytes: *mut i64, total_bytes: *mut i64) -> i32;
        fn wg_upload(host: *const u8, bytes: usize) -> *mut u8;
        fn wg_upload_bf16(host: *const u16, n: usize) -> *mut u8;
        fn wg_release(p: *mut u8);
        fn wg_gemv_bf16(
            w: *const u16,
            rows: i32,
            cols: i32,
            x: *const f32,
            out: *mut f32,
            bias: *const f32,
        ) -> i32;
        fn wg_gemv(
            w: *const f32,
            rows: i32,
            cols: i32,
            x: *const f32,
            out: *mut f32,
            bias: *const f32,
        ) -> i32;
        fn wg_sync() -> i32;
        fn wg_last_error() -> *const std::ffi::c_char;
        fn wg_alloc(bytes: usize) -> *mut u8;
        fn wg_free(p: *mut u8);
        fn wg_copy_in(dst: *mut u8, host: *const u8, bytes: usize) -> i32;
        fn wg_copy_out(host: *mut u8, src: *const u8, bytes: usize) -> i32;
        fn wg_gemv_q4(
            w: *const u8,
            scales: *const f32,
            rows: i32,
            cols: i32,
            log2group: i32,
            x: *const f32,
            out: *mut f32,
            bias: *const f32,
        ) -> i32;
        fn wg_gemv_q4_batch(
            q: *const u64,
            s: *const u64,
            n: i32,
            rows: i32,
            cols: i32,
            log2group: i32,
            x: *const f32,
            out: *mut f32,
        ) -> i32;
        fn wg_gemv_q4_batch_x(
            q: *const u64,
            s: *const u64,
            n: i32,
            rows: i32,
            cols: i32,
            log2group: i32,
            x: *const f32,
            out: *mut f32,
        ) -> i32;
        fn wg_attn_decode(
            q: *const f32,
            kc: *const u8,
            vc: *const u8,
            len: i32,
            nh: i32,
            nkv: i32,
            group: i32,
            hd: i32,
            stride: i32,
            scale: f32,
            gated: i32,
            out: *mut f32,
        ) -> i32;
    }

    // --- where the time goes -------------------------------------------------
    //
    // A decode token is ~1000 FFI calls, so "compute is 42 ms" is not an answer.
    // Each call is timed by category, which separates the two things that look
    // identical from the outside: the dense half's projections (attention, router,
    // token table — same weights every token) and the experts (different weights
    // every layer). `copy_in` is on the reader threads and overlaps compute, so it
    // is reported but kept out of the total. Off unless `WEAVER_PROF=1`.
    pub const PROF_Q4_DENSE: usize = 0;
    pub const PROF_Q4_EXPERT: usize = 1;
    pub const PROF_BATCH: usize = 2;
    pub const PROF_BATCH_X: usize = 3;
    pub const PROF_BF16: usize = 4;
    pub const PROF_F32: usize = 5;
    pub const PROF_COPY: usize = 6;
    pub const PROF_CATS: usize = 7;

    pub fn prof_names() -> [&'static str; PROF_CATS] {
        [
            "q4_dense",
            "q4_expert",
            "q4_batch",
            "q4_batch_x",
            "bf16_gemv",
            "f32_gemv",
            "copy_in",
        ]
    }

    /// `(ns, calls, worst call ns, rows of the worst call)`
    type ProfTotals = [(u64, u64, u64, usize); PROF_CATS];

    fn prof() -> &'static Mutex<ProfTotals> {
        static P: OnceLock<Mutex<ProfTotals>> = OnceLock::new();
        P.get_or_init(|| Mutex::new([(0, 0, 0, 0); PROF_CATS]))
    }

    fn prof_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("WEAVER_PROF")
                .map(|v| v == "1")
                .unwrap_or(false)
        })
    }

    fn prof_add(cat: usize, ns: u64, rows: usize) {
        if !prof_on() {
            return;
        }
        let mut g = prof().lock().expect("prof lock");
        let s = &mut g[cat];
        s.0 += ns;
        s.1 += 1;
        if ns > s.2 {
            s.2 = ns;
            s.3 = rows;
        }
    }

    pub fn prof_totals() -> ProfTotals {
        *prof().lock().expect("prof lock")
    }

    /// f32 mirror: biases, and weights when `WEAVER_GPU_F32=1`.
    static MIRROR: OnceLock<Mutex<HashMap<(usize, usize), usize>>> = OnceLock::new();
    /// bf16 mirror: the default storage for weight matrices.
    static MIRROR_B: OnceLock<Mutex<HashMap<(usize, usize), usize>>> = OnceLock::new();
    static READY: OnceLock<bool> = OnceLock::new();

    fn mirror() -> &'static Mutex<HashMap<(usize, usize), usize>> {
        MIRROR.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn mirror_b() -> &'static Mutex<HashMap<(usize, usize), usize>> {
        MIRROR_B.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Round-to-nearest-even f32 -> bf16, by hand: no crates, and the CUDA side
    /// needs nothing but a shift to read it back.
    pub fn to_bf16(x: f32) -> u16 {
        let b = x.to_bits();
        if x.is_nan() {
            return (b >> 16) as u16 | 0x0040;
        }
        let rounded = b.wrapping_add(0x7fff + ((b >> 16) & 1));
        (rounded >> 16) as u16
    }

    /// Store a weight matrix in VRAM as bf16. Halves both the footprint and the
    /// bytes each token has to stream, which is the entire cost at batch 1.
    pub fn upload_bf16(w: &[f32]) -> bool {
        if !init() || w.is_empty() {
            return false;
        }
        let buf: Vec<u16> = w.iter().map(|v| to_bf16(*v)).collect();
        let p = unsafe { wg_upload_bf16(buf.as_ptr(), buf.len()) };
        if p.is_null() {
            return false;
        }
        mirror_b()
            .lock()
            .expect("mirror lock")
            .insert((w.as_ptr() as usize, w.len()), p as usize);
        true
    }

    /// Device count, 0 when there is no usable GPU.
    pub fn device_count() -> i32 {
        unsafe { wg_count() }
    }

    pub fn init() -> bool {
        *READY.get_or_init(|| unsafe { wg_init(0) == 0 })
    }

    pub fn last_error() -> String {
        unsafe {
            let p = wg_last_error();
            if p.is_null() {
                "unknown".to_string()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    /// `(free, total)` device memory in bytes.
    pub fn mem_info() -> Option<(i64, i64)> {
        let (mut f, mut t) = (0i64, 0i64);
        let rc = unsafe { wg_mem_info(&mut f, &mut t) };
        (rc == 0).then_some((f, t))
    }

    /// Copy one host tensor to the device. Returns false on failure, and the
    /// tensor keeps working from the CPU.
    pub fn upload(w: &[f32]) -> bool {
        if !init() || w.is_empty() {
            return false;
        }
        let p = unsafe { wg_upload(w.as_ptr() as *const u8, std::mem::size_of_val(w)) };
        if p.is_null() {
            return false;
        }
        mirror()
            .lock()
            .expect("mirror lock")
            .insert((w.as_ptr() as usize, w.len()), p as usize);
        true
    }

    /// Point `alias` at the device copy of `original` instead of uploading its
    /// own bytes.
    ///
    /// A tied checkpoint has no `lm_head.weight`, so `Model::load` clones the
    /// embedding into `lm_head`. Those two host buffers hold identical data at
    /// different addresses, which meant the vocab projection — the single largest
    /// GEMV in the model, 544 MiB of Qwen2.5-0.5B's 1.98 GiB per token — missed
    /// the mirror and silently ran on the CPU while a duplicate copy sat in VRAM.
    pub fn alias(alias: &[f32], original: &[f32]) -> bool {
        if alias.len() != original.len() {
            return false;
        }
        if alias.as_ptr() == original.as_ptr() {
            return true;
        }
        let key = (alias.as_ptr() as usize, alias.len());
        let orig = (original.as_ptr() as usize, original.len());
        // Each lookup guard is scoped to its own statement. Writing this as
        // `if let Some(p) = mirror_b().lock()... { mirror_b().lock()... }`
        // self-deadlocks: the scrutinee's temporary guard lives for the whole
        // `if let` body, and std's Mutex is not reentrant. It only bit tied
        // checkpoints, so it looked like "SmolLM2 hangs, Llama is fine".
        let found_b = {
            let m = mirror_b().lock().expect("mirror lock");
            m.get(&orig).copied()
        };
        if let Some(p) = found_b {
            mirror_b().lock().expect("mirror lock").insert(key, p);
            return true;
        }
        let found_f = {
            let m = mirror().lock().expect("mirror lock");
            m.get(&orig).copied()
        };
        match found_f {
            Some(p) => {
                mirror().lock().expect("mirror lock").insert(key, p);
                true
            }
            None => false,
        }
    }

    fn lookup_f32(w: &[f32]) -> Option<*const f32> {
        let m = mirror().lock().expect("mirror lock");
        m.get(&(w.as_ptr() as usize, w.len()))
            .map(|p| *p as *const f32)
    }

    fn lookup(w: &[f32]) -> Option<*const f32> {
        let m = mirror_b().lock().expect("mirror lock");
        m.get(&(w.as_ptr() as usize, w.len()))
            .map(|p| *p as *const f32)
    }

    /// Run `out = w * x (+ bias)` on the device when this weight is resident.
    ///
    /// A bias is mirrored on demand: they are per-layer vectors of a few KiB, so
    /// one upload each, and leaving them out would have sent every biased
    /// projection (Qwen2.5's q/k/v, 72 calls per token) to the CPU.
    pub fn gemv(
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> bool {
        if rows > i32::MAX as usize || cols > i32::MAX as usize || out.len() < rows {
            return false;
        }
        let bdev = match bias {
            None => std::ptr::null(),
            Some(b) => match lookup_f32(b) {
                Some(p) => p,
                None => {
                    if !upload(b) {
                        return false;
                    }
                    match lookup_f32(b) {
                        Some(p) => p,
                        None => return false,
                    }
                }
            },
        };
        if let Some(dev) = lookup(w) {
            let t0 = std::time::Instant::now();
            let rc = unsafe {
                wg_gemv_bf16(
                    dev as *const u16,
                    rows as i32,
                    cols as i32,
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    bdev,
                )
            };
            prof_add(PROF_BF16, t0.elapsed().as_nanos() as u64, rows);
            return rc == 0;
        }
        let Some(dev) = lookup_f32(w) else { return false };
        let t0 = std::time::Instant::now();
        let rc = unsafe {
            wg_gemv(dev, rows as i32, cols as i32, x.as_ptr(), out.as_mut_ptr(), bdev)
        };
        prof_add(PROF_F32, t0.elapsed().as_nanos() as u64, rows);
        rc == 0
    }

    /// `out = w * x (+ bias)` when `w` is a *host bf16* buffer mirrored in VRAM.
    ///
    /// `gemv` takes f32 weights and converts at upload; this is the same device
    /// kernel for weights that are already bf16 in RAM, which is what lets the
    /// 35B's dense half exist at all on a 15 GB box.
    pub fn gemv_bf16(
        w: &[u16],
        rows: usize,
        cols: usize,
        x: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> bool {
        if rows > i32::MAX as usize || cols > i32::MAX as usize || out.len() < rows {
            return false;
        }
        let dev = {
            let m = mirror_b().lock().expect("mirror lock");
            m.get(&(w.as_ptr() as usize, w.len())).copied()
        };
        let Some(dev) = dev else { return false };
        let bdev = match bias {
            None => std::ptr::null(),
            Some(b) => match lookup_f32(b) {
                Some(p) => p,
                None => {
                    if !upload(b) {
                        return false;
                    }
                    match lookup_f32(b) {
                        Some(p) => p,
                        None => return false,
                    }
                }
            },
        };
        let t0 = std::time::Instant::now();
        let rc = unsafe {
            wg_gemv_bf16(
                dev as *const u16,
                rows as i32,
                cols as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
                bdev,
            )
        };
        prof_add(PROF_BF16, t0.elapsed().as_nanos() as u64, rows);
        rc == 0
    }

    /// Mirror a host bf16 buffer without converting it again.
    pub fn upload_bf16_raw(w: &[u16]) -> bool {
        if !init() || w.is_empty() {
            return false;
        }
        let p = unsafe { wg_upload_bf16(w.as_ptr(), w.len()) };
        if p.is_null() {
            return false;
        }
        mirror_b()
            .lock()
            .expect("mirror lock")
            .insert((w.as_ptr() as usize, w.len()), p as usize);
        true
    }

    pub fn sync() {
        unsafe {
            wg_sync();
        }
    }

    /// Allocate device memory owned by the caller (the pager's expert slots).
    ///
    /// Returns a raw device address. Slots are allocated once and refilled; a
    /// `cudaMalloc` per 2.4 MB expert miss would cost more than the disk read.
    pub fn alloc(bytes: usize) -> Option<u64> {
        if bytes == 0 || !init() {
            return None;
        }
        let p = unsafe { wg_alloc(bytes) };
        (!p.is_null()).then_some(p as u64)
    }

    pub fn free_ptr(p: u64) {
        if p != 0 {
            unsafe { wg_free(p as *mut u8) }
        }
    }

    /// Host → device copy into an existing slot.
    pub fn copy_in(dst: u64, src: &[u8]) -> bool {
        if dst == 0 || src.is_empty() {
            return false;
        }
        let t0 = std::time::Instant::now();
        let rc = unsafe { wg_copy_in(dst as *mut u8, src.as_ptr(), src.len()) };
        prof_add(PROF_COPY, t0.elapsed().as_nanos() as u64, src.len());
        rc == 0
    }

    /// Device → host copy, the return leg of [`copy_in`].
    ///
    /// The KV tier demotes whole conversations into device memory and has to be
    /// able to bring them back; without this the "VRAM tier" could only ever be
    /// a write-only parking lot, so a promoted blob would silently fall through
    /// to the disk copy instead of being fast.
    pub fn copy_out(dst: &mut [u8], src: u64) -> bool {
        if src == 0 || dst.is_empty() {
            return false;
        }
        let rc = unsafe { wg_copy_out(dst.as_mut_ptr(), src as *const u8, dst.len()) };
        rc == 0
    }

    // --- attention at long context ------------------------------------------
    //
    // One decode row is O(context), and on the host that is one thread doing the
    // whole scan: ~290 ms/token at 16k across the ten full-attention layers. The
    // KV is 640 MiB there, so the card finishes it in milliseconds, but only if
    // the keys and values are already on the card — copying them per token would
    // cost more than the scan saves.
    //
    // So each layer's KV gets a device mirror, keyed by the address of the
    // layer's `q` weight (stable for the life of the model) plus the cache
    // *epoch*. Length alone cannot invalidate it: a promoted record can be a
    // different conversation of exactly the same length, and the mirror would
    // then serve another conversation's keys.
    struct DevKv {
        k: u64,
        v: u64,
        cap: usize,
        len: usize,
        epoch: u64,
        nkv: usize,
        hd: usize,
    }

    static KV: OnceLock<Mutex<HashMap<usize, DevKv>>> = OnceLock::new();

    fn kv_map() -> &'static Mutex<HashMap<usize, DevKv>> {
        KV.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// On by default when the GPU is on; `WEAVER_ATTN_GPU=0` forces the host
    /// scan, so the two paths stay comparable inside one binary.
    fn attn_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("WEAVER_ATTN_GPU")
                .map(|v| v != "0")
                .unwrap_or(true)
        })
    }

    /// Bytes of VRAM the KV mirror holds right now.
    pub fn attn_bytes() -> usize {
        let m = kv_map().lock().expect("kv lock");
        m.values().map(|e| e.cap * e.nkv * e.hd * 4 * 2).sum()
    }

    fn attn_release() {
        for (_, e) in kv_map().lock().expect("kv lock").drain() {
            free_ptr(e.k);
            free_ptr(e.v);
        }
    }

    /// Says once why long-context decode stayed on the host: it is a VRAM budget
    /// problem, not a bug, and silence would look like the kernel did nothing.
    fn kv_fail_warn(bytes: usize) {
        static SAID: OnceLock<()> = OnceLock::new();
        if SAID.set(()).is_ok() {
            eprintln!(
                "  attn: no room for the KV mirror ({:.0} MiB); decoding on the host",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }

    /// The engine is otherwise safe Rust; this is the one `unsafe` the KV mirror
    /// needs, because there is no crates-allowed way to view `&[f32]` as bytes.
    fn copy_f32(dst: u64, src: &[f32]) -> bool {
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
        copy_in(dst, bytes)
    }

    /// Fused decode attention: `out = softmax(q K^T * scale) V` for one row.
    ///
    /// Grows the device mirror by append; anything that is not a pure append
    /// (a reset, a different conversation promoted, a shape change) re-copies in
    /// full, which is 640 MiB at 16k and happens once per conversation switch.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(
        key: usize,
        epoch: u64,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        len: usize,
        nkv: usize,
        group: usize,
        hd: usize,
        stride: usize,
        gated: bool,
        scale: f32,
        out: &mut [f32],
    ) -> bool {
        let nh = nkv * group;
        if !attn_on() || !init() || len == 0 || nh == 0 || hd == 0 || hd > 256 || stride < hd {
            return false;
        }
        let n = len * nkv * hd;
        if q.len() < nh * stride || out.len() < nh * hd || k.len() < n || v.len() < n {
            return false;
        }
        let per_tok = nkv * hd * 4; // bytes per token, one tensor
        let mut map = kv_map().lock().expect("kv lock");
        let e = map.entry(key).or_insert(DevKv {
            k: 0,
            v: 0,
            cap: 0,
            len: 0,
            epoch,
            nkv,
            hd,
        });
        let shape_ok = e.nkv == nkv && e.hd == hd;
        let rewind = !shape_ok || e.epoch != epoch || e.len > len;
        if rewind || e.cap < len {
            if !shape_ok || e.cap < len {
                // 1/8 headroom, not the next power of two: at 18k that
                // distinction is 500 MB of a 8 GB card's VRAM.
                let cap = (len + len / 8 + 63).max(64);
                if e.k != 0 {
                    free_ptr(e.k);
                }
                if e.v != 0 {
                    free_ptr(e.v);
                }
                e.k = 0;
                e.v = 0;
                e.cap = 0;
                let bytes = cap * per_tok;
                match (alloc(bytes), alloc(bytes)) {
                    (Some(a), Some(b)) => {
                        e.k = a;
                        e.v = b;
                        e.cap = cap;
                    }
                    (ka, kb) => {
                        if let Some(p) = ka {
                            free_ptr(p);
                        }
                        if let Some(p) = kb {
                            free_ptr(p);
                        }
                        kv_fail_warn(bytes);
                        return false;
                    }
                }
            }
            e.nkv = nkv;
            e.hd = hd;
            e.epoch = epoch;
            if !copy_f32(e.k, &k[..n]) || !copy_f32(e.v, &v[..n]) {
                e.len = 0;
                return false;
            }
            e.len = len;
        } else if e.len < len {
            let old = e.len;
            let (from, to) = (old * nkv * hd, n);
            let off = (old * per_tok) as u64;
            if !copy_f32(e.k + off, &k[from..to]) || !copy_f32(e.v + off, &v[from..to]) {
                e.len = old;
                return false;
            }
            e.len = len;
        }
        let rc = unsafe {
            wg_attn_decode(
                q.as_ptr(),
                e.k as *const u8,
                e.v as *const u8,
                len as i32,
                nh as i32,
                nkv as i32,
                group as i32,
                hd as i32,
                stride as i32,
                scale,
                gated as i32,
                out.as_mut_ptr(),
            )
        };
        rc == 0
    }

    /// `out = dequant(w) * x` with `w` living in VRAM at 4 bits per weight.
    ///
    /// `w` and `scales` are device addresses inside one expert blob, so a miss
    /// costs a single copy into a preallocated slot and nothing else.
    pub fn q4_gemv(
        w: u64,
        scales: u64,
        rows: usize,
        cols: usize,
        group: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        q4_gemv_cat(PROF_Q4_DENSE, w, scales, rows, cols, group, x, out)
    }

    /// The same call, counted as an expert projection.
    ///
    /// Identical arithmetic and identical cost per call; the distinction is only
    /// for the profile, and it is the one that matters: these read a different blob
    /// every layer, and there are ~768 of them per token against ~240 dense ones.
    pub fn q4_gemv_expert(
        w: u64,
        scales: u64,
        rows: usize,
        cols: usize,
        group: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        q4_gemv_cat(PROF_Q4_EXPERT, w, scales, rows, cols, group, x, out)
    }

    fn q4_gemv_cat(
        cat: usize,
        w: u64,
        scales: u64,
        rows: usize,
        cols: usize,
        group: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        if w == 0
            || scales == 0
            || rows == 0
            || cols == 0
            || out.len() < rows
            || x.len() < cols
            || !group.is_power_of_two()
        {
            return false;
        }
        let t0 = std::time::Instant::now();
        let rc = unsafe {
            wg_gemv_q4(
                w as *const u8,
                scales as *const f32,
                rows as i32,
                cols as i32,
                group.trailing_zeros() as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
                std::ptr::null(),
            )
        };
        prof_add(cat, t0.elapsed().as_nanos() as u64, rows);
        rc == 0
    }

    /// `out[e*rows..] = dequant(bases[e]) * x` for every expert, in one launch.
    ///
    /// `bases` are `(nibbles, scales)` device addresses, one pair per expert. The
    /// point is launch count, not arithmetic: a decode layer is `top_k` experts and
    /// every single-expert GEMV costs a launch plus a stream sync (~69 us measured),
    /// which at 48 layers x 8 experts x 2 projections is 53 ms of a ~100 ms token.
    /// One grid over the layer is 2 launches and 2 syncs regardless of `top_k`.
    pub fn q4_gemv_batch(
        bases: &[(u64, u64)],
        rows: usize,
        cols: usize,
        group: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        let n = bases.len();
        if n == 0
            || rows == 0
            || cols == 0
            || out.len() < n * rows
            || x.len() < cols
            || !group.is_power_of_two()
            || bases.iter().any(|b| b.0 == 0 || b.1 == 0)
            || !init()
        {
            return false;
        }
        let q: Vec<u64> = bases.iter().map(|b| b.0).collect();
        let s: Vec<u64> = bases.iter().map(|b| b.1).collect();
        let t0 = std::time::Instant::now();
        let rc = unsafe {
            wg_gemv_q4_batch(
                q.as_ptr(),
                s.as_ptr(),
                n as i32,
                rows as i32,
                cols as i32,
                group.trailing_zeros() as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        prof_add(PROF_BATCH, t0.elapsed().as_nanos() as u64, n * rows);
        rc == 0
    }

    /// Same, but expert `e` multiplies its own activation row (`x[e*cols..]`) —
    /// the `down` projection, where each expert has its own hidden vector.
    pub fn q4_gemv_batch_x(
        bases: &[(u64, u64)],
        rows: usize,
        cols: usize,
        group: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        let n = bases.len();
        if n == 0
            || rows == 0
            || cols == 0
            || out.len() < n * rows
            || x.len() < n * cols
            || !group.is_power_of_two()
            || bases.iter().any(|b| b.0 == 0 || b.1 == 0)
            || !init()
        {
            return false;
        }
        let q: Vec<u64> = bases.iter().map(|b| b.0).collect();
        let s: Vec<u64> = bases.iter().map(|b| b.1).collect();
        let t0 = std::time::Instant::now();
        let rc = unsafe {
            wg_gemv_q4_batch_x(
                q.as_ptr(),
                s.as_ptr(),
                n as i32,
                rows as i32,
                cols as i32,
                group.trailing_zeros() as i32,
                x.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        prof_add(PROF_BATCH_X, t0.elapsed().as_nanos() as u64, n * rows);
        rc == 0
    }

    /// A dense tensor resident in VRAM at 4 bits: nibbles plus per-group scales.
    #[derive(Clone, Copy)]
    struct Q4Dev {
        q: u64,
        s: u64,
        rows: usize,
        cols: usize,
        group: usize,
    }

    fn q4_map() -> &'static std::sync::Mutex<std::collections::HashMap<(usize, usize), Q4Dev>> {
        type Map = std::collections::HashMap<(usize, usize), Q4Dev>;
        static M: std::sync::OnceLock<std::sync::Mutex<Map>> = std::sync::OnceLock::new();
        M.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
    }

    /// Move one dense tensor to 4 bits on the device, freeing its wider copy.
    ///
    /// This is how the expert cache gets bigger on a card this small: the attention
    /// stack and token table are ~2.4 GiB at bf16 and ~0.7 GiB at int4, and what
    /// that frees is ~700 more expert slots. Nothing is converted unless asked, so
    /// a CPU run and the default GPU run are unchanged.
    pub fn q4_register(w: &[f32], rows: usize, cols: usize) -> bool {
        register_q4_rows((w.as_ptr() as usize, w.len()), rows, cols, w.len(), |r, row| {
            row.copy_from_slice(&w[r * cols..(r + 1) * cols])
        })
        .is_some()
    }

    /// Same, for a host tensor that is already bf16.
    ///
    /// The row is widened into a scratch buffer rather than the tensor, so the
    /// largest table in a checkpoint never exists at f32 width: a 248k x 2048
    /// embedding would be 2 GB widened whole, and 8 KiB a row. This is what lets
    /// host bf16 (the only way this box can hold the model at all) use the 4-bit
    /// dense path.
    pub fn q4_register_bf16(w: &[u16], rows: usize, cols: usize) -> bool {
        register_q4_rows((w.as_ptr() as usize, w.len()), rows, cols, w.len(), |r, row| {
            for (o, &h) in row.iter_mut().zip(&w[r * cols..(r + 1) * cols]) {
                *o = crate::math::bf16_to_f32(h);
            }
        })
        .is_some()
    }

    /// Shared body: `row_of` fills one row at f32, `key` is how the tensor will be
    /// found again (`q4_matvec*`), and `len` is the element count the key implies.
    fn register_q4_rows(
        key: (usize, usize),
        rows: usize,
        cols: usize,
        len: usize,
        mut row_of: impl FnMut(usize, &mut [f32]),
    ) -> Option<Q4Dev> {
        if !init() || rows == 0 || cols == 0 || rows * cols != len {
            return None;
        }
        let group = if cols % 128 == 0 {
            128
        } else if cols % 32 == 0 {
            32
        } else {
            return None;
        };
        let ng = cols.div_ceil(group);
        let mut q = vec![0u8; rows * cols / 2];
        let mut s = vec![0f32; rows * ng];
        let mut row = vec![0f32; cols];
        for r in 0..rows {
            row_of(r, &mut row);
            weaver_pager::q4::quantize_row(
                &row,
                group,
                &mut q[r * (cols / 2)..(r + 1) * (cols / 2)],
                &mut s[r * ng..(r + 1) * ng],
            );
        }
        let qd = alloc(q.len())?;
        let sd = match alloc(s.len() * 4) {
            Some(p) => p,
            None => {
                free_ptr(qd);
                return None;
            }
        };
        // SAFETY: `s` is a live f32 slice; this view is exactly its bytes.
        let sb = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
        if !copy_in(qd, &q) || !copy_in(sd, sb) {
            free_ptr(qd);
            free_ptr(sd);
            return None;
        }

        // Verify the kernel against the CPU over the very nibbles just uploaded.
        // A wrong scale offset or group stride here would damage every logit, and
        // this is the only check that covers the dense path. The bf16 copy is still
        // present, so a bad conversion can be refused instead of used.
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let mut got = vec![0.0f32; rows];
        if !q4_gemv(qd, sd, rows, cols, group, &x, &mut got) {
            free_ptr(qd);
            free_ptr(sd);
            return None;
        }
        let (mut worst, mut scale) = (0.0f32, 0.0f32);
        for r in 0..rows {
            let want = weaver_pager::q4::row_dot(
                &q[r * (cols / 2)..(r + 1) * (cols / 2)],
                &s[r * ng..(r + 1) * ng],
                cols,
                group,
                &x,
            );
            worst = worst.max((want - got[r]).abs());
            scale = scale.max(want.abs());
        }
        if worst > 1e-4 * scale.max(1.0) {
            free_ptr(qd);
            free_ptr(sd);
            return None;
        }

        let dev = Q4Dev {
            q: qd,
            s: sd,
            rows,
            cols,
            group,
        };
        // The wider copy is redundant now; freeing it is the point.
        for m in [mirror(), mirror_b()] {
            let mut g = m.lock().expect("mirror lock");
            if let Some(p) = g.remove(&key) {
                free_ptr(p as u64);
            }
        }
        q4_map().lock().expect("q4 lock").insert(key, dev);
        Some(dev)
    }

    /// `out = w * x` when `w` has been registered at 4 bits; false otherwise.
    ///
    /// Deliberately independent of the environment: what a tensor is stored as is
    /// a property of the tensor, so whoever registered it gets it back.
    pub fn q4_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> bool {
        let key = (w.as_ptr() as usize, w.len());
        let dev = {
            let m = q4_map().lock().expect("q4 lock");
            m.get(&key).copied()
        };
        match dev {
            Some(d) if d.rows == rows && d.cols == cols => {
                q4_gemv(d.q, d.s, rows, cols, d.group, x, out)
            }
            _ => false,
        }
    }

    /// [`q4_matvec`] for a host tensor held as bf16.
    pub fn q4_matvec_bf16(w: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> bool {
        let key = (w.as_ptr() as usize, w.len());
        let dev = {
            let m = q4_map().lock().expect("q4 lock");
            m.get(&key).copied()
        };
        match dev {
            Some(d) if d.rows == rows && d.cols == cols => {
                q4_gemv(d.q, d.s, rows, cols, d.group, x, out)
            }
            _ => false,
        }
    }

    /// Number of tensors currently mirrored in VRAM.
    pub fn resident() -> usize {
        mirror().lock().expect("mirror lock").len()
            + mirror_b().lock().expect("mirror lock").len()
    }

    /// Device bytes currently held by the mirror.
    ///
    /// Counted per device allocation, not per key: an aliased `lm_head` shares the
    /// embedding's bytes and must not be billed twice. bf16 and f32 entries are
    /// billed at their own widths.
    pub fn resident_bytes() -> usize {
        let mut seen = std::collections::HashSet::new();
        let b: usize = mirror_b()
            .lock()
            .expect("mirror lock")
            .iter()
            .filter(|(_, p)| seen.insert(**p))
            .map(|((_, len), _)| len * std::mem::size_of::<u16>())
            .sum();
        let f: usize = mirror()
            .lock()
            .expect("mirror lock")
            .iter()
            .filter(|(_, p)| seen.insert(**p))
            .map(|((_, len), _)| len * std::mem::size_of::<f32>())
            .sum();
        let q: usize = q4_map()
            .lock()
            .expect("q4 lock")
            .values()
            .map(|d| d.rows * d.cols / 2 + d.rows * d.cols.div_ceil(d.group) * 4)
            .sum();
        b + f + q
    }

    pub fn release_all() {
        let mut seen = std::collections::HashSet::new();
        for p in mirror()
            .lock()
            .expect("mirror lock")
            .drain()
            .map(|(_, p)| p)
            .chain(mirror_b().lock().expect("mirror lock").drain().map(|(_, p)| p))
        {
            if seen.insert(p) {
                unsafe { wg_release(p as *mut u8) }
            }
        }
        for (_, d) in q4_map().lock().expect("q4 lock").drain() {
            free_ptr(d.q);
            free_ptr(d.s);
        }
        attn_release();
    }
}

#[cfg(cuda)]
pub use imp::*;

/// CPU-only builds: every entry point reports "no GPU", so callers fall back.
#[cfg(not(cuda))]
mod imp {
    pub fn device_count() -> i32 {
        0
    }
    pub fn init() -> bool {
        false
    }
    pub fn last_error() -> String {
        "built without CUDA".to_string()
    }
    pub fn mem_info() -> Option<(i64, i64)> {
        None
    }
    pub fn upload(_w: &[f32]) -> bool {
        false
    }
    pub fn upload_bf16(_w: &[f32]) -> bool {
        false
    }
    pub fn q4_register(_w: &[f32], _rows: usize, _cols: usize) -> bool {
        false
    }
    pub fn q4_register_bf16(_w: &[u16], _rows: usize, _cols: usize) -> bool {
        false
    }
    pub fn q4_matvec_bf16(
        _w: &[u16],
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn q4_matvec(
        _w: &[f32],
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn to_bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }
    pub fn alias(_alias: &[f32], _original: &[f32]) -> bool {
        false
    }
    pub fn gemv(
        _w: &[f32],
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _bias: Option<&[f32]>,
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn gemv_bf16(
        _w: &[u16],
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _bias: Option<&[f32]>,
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn upload_bf16_raw(_w: &[u16]) -> bool {
        false
    }
    pub fn sync() {}
    pub fn alloc(_bytes: usize) -> Option<u64> {
        None
    }
    pub fn free_ptr(_p: u64) {}
    pub fn copy_in(_dst: u64, _src: &[u8]) -> bool {
        false
    }
    pub fn copy_out(_dst: &mut [u8], _src: u64) -> bool {
        false
    }
    pub fn q4_gemv(
        _w: u64,
        _scales: u64,
        _rows: usize,
        _cols: usize,
        _group: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn q4_gemv_expert(
        _w: u64,
        _scales: u64,
        _rows: usize,
        _cols: usize,
        _group: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(
        _key: usize,
        _epoch: u64,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _len: usize,
        _nkv: usize,
        _group: usize,
        _hd: usize,
        _stride: usize,
        _gated: bool,
        _scale: f32,
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn attn_bytes() -> usize {
        0
    }
    pub fn prof_names() -> [&'static str; 7] {
        [""; 7]
    }
    pub fn prof_totals() -> [(u64, u64, u64, usize); 7] {
        [(0, 0, 0, 0); 7]
    }
    pub fn q4_gemv_batch(
        _bases: &[(u64, u64)],
        _rows: usize,
        _cols: usize,
        _group: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn q4_gemv_batch_x(
        _bases: &[(u64, u64)],
        _rows: usize,
        _cols: usize,
        _group: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    pub fn resident() -> usize {
        0
    }
    pub fn resident_bytes() -> usize {
        0
    }
    pub fn release_all() {}
}

#[cfg(not(cuda))]
pub use imp::*;
