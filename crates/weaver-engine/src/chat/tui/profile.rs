#![allow(unused_imports)]
use super::*;

impl Setup {
    /// 0 to 1 (with a little overshoot) since the selected checkpoint last
    /// changed: the profile's meters grow in on it.
    pub(crate) fn spring_in(&self) -> f64 {
        let (seen, at) = self.bars_at.get();
        if seen != self.model_sel {
            self.bars_at.set((self.model_sel, Instant::now()));
            return if motion::enabled() { 0.0 } else { 1.0 };
        }
        if motion::enabled() {
            motion::spring(at.elapsed().as_secs_f64(), 2.2, 0.6)
        } else {
            1.0
        }
    }
}


/// What the profile measures against: this machine's VRAM and RAM. Read once,
/// off the UI thread (`nvidia-smi` takes a moment and touching CUDA here
/// would start a GPU context before a model is even chosen).
pub(crate) struct Machine {
    pub(crate) vram: Option<u64>,
    pub(crate) ram: Option<u64>,
    /// The GPU's name, for the start screen's header.
    pub(crate) gpu: Option<String>,
}

static MACHINE: std::sync::OnceLock<Machine> = std::sync::OnceLock::new();

/// Start reading the machine in the background; `machine()` answers with
/// what is known so far.
pub(crate) fn probe_machine() {
    if MACHINE.get().is_some() {
        return;
    }
    std::thread::spawn(|| {
        let smi = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total,name", "--format=csv,noheader,nounits"])
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next().map(str::to_string));
        let mut parts = smi.as_deref().unwrap_or("").splitn(2, ',');
        let vram = parts.next().and_then(|v| v.trim().parse::<u64>().ok()).map(|mib| mib << 20);
        let gpu = parts.next().map(|n| n.trim().to_string()).filter(|n| !n.is_empty());
        let ram = fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
            let line = t.lines().find(|l| l.starts_with("MemTotal:"))?;
            line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
        });
        let _ = MACHINE.set(Machine { vram, ram, gpu });
    });
}

pub(crate) fn machine() -> &'static Machine {
    static NONE: Machine = Machine { vram: None, ram: None, gpu: None };
    MACHINE.get().unwrap_or(&NONE)
}

pub(crate) fn kv_bytes(info: &ModelInfo, ctx: usize) -> u64 {
    2 * info.layers as u64 * info.kv_heads as u64 * info.head_dim as u64 * ctx as u64 * 2
}

/// Rough parameter count from the shape in `config.json`. This is only used
/// for the setup screen's estimate, not for loading or scheduling.
pub(crate) fn params_billions(info: &ModelInfo) -> f64 {
    info.params.max(0.05)
}

pub(crate) fn params_label(billions: f64) -> String {
    if billions < 1.0 {
        format!("{:.0}M", billions * 1000.0)
    } else if billions < 10.0 {
        format!("{billions:.2}B")
    } else {
        format!("{billions:.1}B")
    }
}

pub(crate) fn kind_label(arch: &str) -> String {
    match arch.strip_prefix("MoE · ") {
        Some(rest) => {
            let experts = rest.split_whitespace().next().unwrap_or(rest);
            format!("MoE {experts}")
        }
        None => arch.to_string(),
    }
}

pub(crate) fn ctx_label(tokens: usize) -> String {
    // A million-token window is common enough that "1024k" would only invite a
    // second look; the next step up is the clearer label.
    if tokens >= 1024 * 1024 && tokens % (1024 * 1024) == 0 {
        format!("{}M", tokens / (1024 * 1024))
    } else if tokens >= 1024 {
        let k = tokens as f64 / 1024.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{}k", k.round() as usize)
        } else {
            format!("{k:.1}k")
        }
    } else {
        tokens.to_string()
    }
}

pub(crate) fn with_commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

// ---------------------------------------------------------------------------
// Model discovery
// ---------------------------------------------------------------------------
