//! `weaver doctor`: what this machine gives Weaver, in one screen.
//!
//! Every line is a fact read from the system, not a guess, so a bug report
//! that pastes it says which path the engine will take and why. Nothing here
//! loads a model or allocates on the card beyond the CUDA context.

use std::path::Path;

/// One finding: a label, what was found, and whether it is a problem.
struct Line {
    label: &'static str,
    value: String,
    bad: bool,
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

fn read(p: &str) -> Option<String> {
    std::fs::read_to_string(p).ok()
}

fn meminfo(key: &str) -> Option<u64> {
    read("/proc/meminfo")?
        .lines()
        .find(|l| l.starts_with(key) && l[key.len()..].starts_with(':'))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kib| kib * 1024)
}

fn os_name() -> String {
    let pretty = read("/etc/os-release").and_then(|t| {
        t.lines()
            .find_map(|l| l.strip_prefix("PRETTY_NAME=").map(|v| v.trim_matches('"').to_string()))
    });
    let kernel = read("/proc/sys/kernel/osrelease").map(|k| k.trim().to_string());
    match (pretty, kernel) {
        (Some(p), Some(k)) => format!("{p}, kernel {k}"),
        (Some(p), None) => p,
        (None, Some(k)) => format!("Linux {k}"),
        (None, None) => std::env::consts::OS.to_string(),
    }
}

fn cpu_name() -> String {
    read("/proc/cpuinfo")
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_string())
        })
        .unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}
#[cfg(not(target_arch = "x86_64"))]
fn avx2() -> bool {
    false
}

/// Free bytes for an unprivileged user on the filesystem holding `p`.
pub(crate) fn free_bytes(p: &Path) -> Option<u64> {
    #[repr(C)]
    struct StatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: u64,
        f_flag: u64,
        f_namemax: u64,
        spare: [i32; 6],
    }
    extern "C" {
        fn statvfs(path: *const std::ffi::c_char, buf: *mut StatVfs) -> i32;
    }
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut s = std::mem::MaybeUninit::<StatVfs>::zeroed();
    // SAFETY: `c` is a valid C string and `s` is a buffer of the glibc layout
    // for x86_64 Linux, the only platform Weaver builds for.
    let rc = unsafe { statvfs(c.as_ptr(), s.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    let s = unsafe { s.assume_init() };
    Some(s.f_bavail * s.f_frsize)
}

/// "SSD", "spinning disk" or `None` when sysfs does not say, for the block
/// device under `p`. A partition's `queue` lives on its parent disk.
pub(crate) fn media(p: &Path) -> Option<&'static str> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(p).ok()?.dev();
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    let base = format!("/sys/dev/block/{major}:{minor}");
    let rot = read(&format!("{base}/queue/rotational")).or_else(|| read(&format!("{base}/../queue/rotational")))?;
    let nvme = std::fs::canonicalize(&base).ok().is_some_and(|r| r.to_string_lossy().contains("nvme"));
    Some(match (rot.trim(), nvme) {
        ("0", true) => "NVMe SSD",
        ("0", false) => "SSD",
        _ => "spinning disk",
    })
}

/// Other processes holding the card, from `nvidia-smi` when it is installed.
fn gpu_neighbours() -> Option<Vec<String>> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let me = std::process::id().to_string();
    Some(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty() && l.split(',').next().map(str::trim) != Some(me.as_str()))
            .collect(),
    )
}

fn version(v: i32) -> String {
    if v <= 0 {
        "none".into()
    } else {
        format!("{}.{}", v / 1000, (v % 1000) / 10)
    }
}

pub fn run() -> Result<(), String> {
    let mut lines: Vec<Line> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut push = |label, value: String, bad| lines.push(Line { label, value, bad });

    push("weaver", format!("{} (build {})", env!("CARGO_PKG_VERSION"), env!("WEAVER_BUILD")), false);
    push("system", os_name(), false);

    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
    let simd = avx2();
    push(
        "cpu",
        format!("{}, {cores} threads, AVX2+FMA {}", cpu_name(), if simd { "yes" } else { "no" }),
        !simd,
    );
    if !simd {
        notes.push("The CPU has no AVX2+FMA: Weaver's host kernels need it.".into());
    }

    let total = meminfo("MemTotal").unwrap_or(0);
    let swap = meminfo("SwapTotal").unwrap_or(0);
    // Inside a container or a systemd memory cap, the limit is what counts.
    let avail = crate::budget::mem_available_bytes().unwrap_or(0);
    let limit = crate::budget::cgroup_memory().map(|(max, _)| max).filter(|m| *m < total);
    let line = match limit {
        Some(max) => format!("{} total, limited to {} (cgroup), {} available, {} swap", gib(total), gib(max), gib(avail), gib(swap)),
        None => format!("{} total, {} available, {} swap", gib(total), gib(avail), gib(swap)),
    };
    push("memory", line, avail < 4 << 30);
    if avail < 4 << 30 {
        notes.push("Under 4 GiB of RAM available: a large model's RAM expert cache will be small or off.".into());
    }

    let p = crate::gpu::probe();
    let mut gpu_ok = false;
    match (&p.name, &p.error) {
        (Some(name), _) if p.devices > 1 => {
            // Several cards: one line each, the one Weaver runs on marked.
            let chosen = crate::gpu::chosen_card();
            let cards = crate::gpu::cards();
            for c in &cards {
                let free = c.free_bytes.map(|f| format!(", {} free", gib(f))).unwrap_or_default();
                let mark = if c.index == chosen { "  <- used" } else { "" };
                push(
                    "gpu",
                    format!("{}: {}, sm_{}{}, {}{free}{mark}", c.index, c.name, c.sm.0, c.sm.1, gib(c.total_bytes)),
                    !c.usable(),
                );
            }
            gpu_ok = cards.iter().any(|c| c.index == chosen && c.usable());
            if !gpu_ok {
                notes.push(format!(
                    "GPU {chosen} cannot run the GPU path (it needs sm_75 or newer: RTX 20-series, GTX 16-series, T4 or later); pick another with --device N."
                ));
            }
            let _ = name;
        }
        (Some(name), _) => {
            let sm_ok = p.sm.0 * 10 + p.sm.1 >= 75;
            push("gpu", format!("{name}, sm_{}{}, {}", p.sm.0, p.sm.1, gib(p.total_bytes)), !sm_ok);
            if !sm_ok {
                notes.push(format!(
                    "{name} is sm_{}{}; the GPU path needs sm_75 or newer (RTX 20-series, GTX 16-series, T4 or later). Weaver will run on the CPU.",
                    p.sm.0, p.sm.1
                ));
            }
            gpu_ok = sm_ok;
        }
        (None, Some(e)) => {
            push("gpu", format!("not usable: {e}"), p.built_with_cuda);
            if p.built_with_cuda {
                notes.push(format!(
                    "The CUDA runtime reports \"{e}\". If this machine has an NVIDIA card, install or update its driver (`nvidia-smi` should list the card)."
                ));
            } else {
                notes.push("This is the CPU-only build. On an NVIDIA RTX 20-series, GTX 16-series or newer, install the CUDA build (install.sh picks it when `nvidia-smi` finds a card).".into());
            }
        }
        (None, None) => push("gpu", "none".into(), false),
    }
    if p.built_with_cuda {
        let old = p.driver > 0 && p.runtime > 0 && p.driver < p.runtime;
        push("cuda", format!("driver {}, runtime {}", version(p.driver), version(p.runtime)), old);
        if old {
            notes.push(format!(
                "The driver supports CUDA {} but this build uses {}: update the NVIDIA driver.",
                version(p.driver),
                version(p.runtime)
            ));
        }
    }
    if gpu_ok {
        if crate::gpu::init() {
            if let Some((free, _)) = crate::gpu::mem_info() {
                let free = free.max(0) as u64;
                push("vram", format!("{} free of {}", gib(free), gib(p.total_bytes)), free < 2 << 30);
                if free < 2 << 30 {
                    notes.push("Under 2 GiB of VRAM free: another program is using the card.".into());
                }
            }
        } else {
            push("vram", format!("device did not start: {}", crate::gpu::last_error()), true);
            gpu_ok = false;
        }
        if let Some(others) = gpu_neighbours() {
            if !others.is_empty() {
                push("gpu users", others.join("; "), false);
                notes.push("Other processes hold VRAM; Weaver's expert cache gets what they leave.".into());
            }
        }
    }

    let mut seen: Vec<u64> = Vec::new();
    // Where `weaver pull` writes first, then the other places models are found;
    // one line per disk.
    let mut roots = vec![crate::gguf_import::library_dir()];
    roots.extend(crate::locate::roots().into_iter().map(|(r, _)| r));
    for root in roots {
        // The library may not exist before the first pull: report its disk.
        let probe_at = if root.is_dir() { root.clone() } else { root.ancestors().find(|a| a.is_dir()).map(Path::to_path_buf).unwrap_or_default() };
        if probe_at.as_os_str().is_empty() {
            continue;
        }
        use std::os::unix::fs::MetadataExt;
        let dev = std::fs::metadata(&probe_at).map(|m| m.dev()).unwrap_or(0);
        if seen.contains(&dev) {
            continue;
        }
        seen.push(dev);
        let free = free_bytes(&probe_at);
        let kind = media(&probe_at);
        let low = free.is_some_and(|f| f < 20 << 30);
        push(
            "models",
            format!(
                "{} ({}, {} free)",
                root.display(),
                kind.unwrap_or("unknown disk"),
                free.map(gib).unwrap_or_else(|| "?".into())
            ),
            low || kind == Some("spinning disk"),
        );
        if kind == Some("spinning disk") {
            notes.push(format!("{} is on a spinning disk: models bigger than memory stream experts from it, and need an SSD to be usable.", root.display()));
        }
        if low {
            notes.push(format!("{} has under 20 GiB free: a 35B model needs ~25 GB.", root.display()));
        }
    }

    let w = lines.iter().map(|l| l.label.len()).max().unwrap_or(0);
    for l in &lines {
        println!("{}  {:<w$}  {}", if l.bad { "!" } else { " " }, l.label, l.value);
    }
    println!();
    let path = if gpu_ok {
        "GPU (dense half and expert cache on the card)"
    } else if simd {
        "CPU only"
    } else {
        "not supported (no AVX2)"
    };
    println!("   engine path: {path}");
    for n in &notes {
        println!("   - {n}");
    }
    Ok(())
}
