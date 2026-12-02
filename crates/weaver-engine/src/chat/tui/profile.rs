#![allow(unused_imports)]
use super::*;

impl Setup {
    /// The selected checkpoint, answering the question a picker is for: will
    /// it run on this machine, and how. A line that says what it is, three
    /// headline numbers, meters against this machine's own VRAM and RAM, a
    /// one-line verdict, then the architecture as a quiet two-column sheet.
    /// Nothing here is an estimate: sizes come from the files, capacities from
    /// the machine.
    pub(crate) fn render_bench(&self, c: &mut Canvas, r: Rect) {
        let last = r.last_row();
        let inner = r.inner_w();
        let x0 = r.x + 4;
        let entry = self.models.get(self.model_sel);
        let packed = entry.is_some_and(|e| e.packed.is_some());
        let Some(info) = entry.filter(|e| !e.custom).and_then(|e| e.info.as_ref().ok()) else {
            // Something that cannot load says why, in full: a GGUF download
            // names its format and the command that gets usable weights.
            let why = entry
                .filter(|e| !e.custom)
                .and_then(|e| e.info.as_ref().err())
                .cloned()
                .unwrap_or_else(|| "Pick a checkpoint to see it here.".into());
            let mut y = r.y + 1;
            for (i, part) in why.split(": weaver pull").enumerate() {
                let (text, ink) = if i == 0 { (part.to_string(), GRAY) } else { (format!("weaver pull{part}"), TEXT) };
                for line in wrap(&text, inner) {
                    if y > last {
                        return;
                    }
                    pane_row(c, r, y, PANEL_SOFT, BORDER, |row| row.t(ink, &line));
                    y += 1;
                }
                y += 1;
            }
            return;
        };
        let moe = info.arch.starts_with("MoE");
        let ctx_max = info.max_ctx.unwrap_or(32768);
        let ctx = self.opts.ctx.min(ctx_max);
        let kv = kv_bytes(info, ctx);
        let params = params_billions(info);
        let machine = machine();
        let grow = self.spring_in();
        // A tall pane breathes: wider gaps between sections and between meters.
        let gap = if r.h >= 32 { 2 } else { 1 };
        let meter_step = if r.h >= 38 { 2 } else { 1 };
        let mut y = r.y;

        // What it is, in one line.
        let what = [
            Some(format!("{} parameters", params_label(params))),
            Some(kind_label(&info.arch)),
            Some(if info.instruct { "chat".to_string() } else { "base".to_string() }),
        ];
        let what: Vec<String> = what.into_iter().flatten().collect();
        pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
            row.t(GRAY, &fit(&what.join("  ·  "), inner));
        });
        y += 1 + gap;

        // Three headline numbers, in the card's style: big value, small label.
        let heroes = [
            (params_label(params), "parameters"),
            (ctx_label(ctx_max), "max context"),
            (human_bytes(info.bytes), "on disk"),
        ];
        let col = inner / 3;
        for (k, row_y) in [(0usize, y), (1, y + 1)] {
            if row_y > last {
                return;
            }
            pane_row(c, r, row_y, PANEL_SOFT, BORDER, |row| {
                for (i, (value, label)) in heroes.iter().enumerate() {
                    row.pad(x0 + i * col);
                    if k == 0 {
                        row.t(TEXT_BOLD, &fit(value, col.saturating_sub(1)));
                    } else {
                        row.t(FAINT, &fit(label, col.saturating_sub(1)));
                    }
                }
            });
        }
        y += 2 + gap;
        if y + 4 > last {
            return;
        }

        // Against this machine: the meters spring in when the checkpoint
        // changes, at an eighth of a cell.
        pane_row(c, r, y, PANEL_SOFT, BORDER, |row| row.t(LABEL, "On this machine"));
        y += 1;
        let label_w = 6;
        let mut gauges: Vec<(&str, f64, String)> = Vec::new();
        if let Some(vram) = machine.vram.filter(|_| self.cuda) {
            gauges.push(("VRAM", info.bytes as f64 / vram as f64, format!("{} / {}", human_bytes(info.bytes), human_bytes(vram))));
        }
        if let Some(ram) = machine.ram {
            gauges.push(("RAM", info.bytes as f64 / ram as f64, format!("{} / {}", human_bytes(info.bytes), human_bytes(ram))));
        }
        let kv_cap = machine.vram.filter(|_| self.cuda).or(machine.ram).unwrap_or(1);
        gauges.push(("KV", kv as f64 / kv_cap as f64, format!("{} at {}", human_bytes(kv), ctx_label(ctx))));
        let value_w = gauges.iter().map(|g| width(&g.2)).max().unwrap_or(0);
        let gauge_w = inner.saturating_sub(label_w + value_w + 2);
        for (label, frac, value) in &gauges {
            if y > last {
                return;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                row.t(FAINT, &format!("{label:<label_w$}"));
                gauge(row, *frac, gauge_w, grow);
                let vx = r.x + r.w - 1 - width(value);
                row.pad(vx);
                row.t(GRAY, value);
            });
            y += meter_step;
        }

        // The verdict: what the loader will actually do with it, from the
        // loader's own decision, not a guess from the file size.
        let verdict = if !self.cuda {
            "Runs on the CPU."
        } else if packed || moe {
            "Experts stream from the SSD."
        } else if self.sheds_on_load() {
            "Loads at 4 bits, layer by layer."
        } else {
            "Loads at full precision."
        };
        if y + 1 <= last {
            y += 2 - meter_step;
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                row.t(TEXT, "● ");
                row.t(TEXT, &fit(verdict, inner.saturating_sub(2)));
            });
            y += 1 + gap;
        }

        // The architecture: a quiet two-column sheet.
        let sheet = [
            ("Attention", format!("{} {}/{}", info.attention, info.heads, info.kv_heads)),
            ("Layers", with_commas(info.layers)),
            ("Head size", with_commas(info.head_dim)),
            ("Hidden", with_commas(info.hidden)),
            ("Vocabulary", with_commas(info.vocab)),
        ];
        let half = inner / 2;
        for pair in sheet.chunks(2) {
            if y > last {
                return;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                for (i, (k, v)) in pair.iter().enumerate() {
                    row.pad(x0 + i * half);
                    row.t(FAINT, &format!("{k:<11}"));
                    row.t(TEXT, &fit(v, half.saturating_sub(12)));
                }
            });
            y += meter_step;
        }
    }

    /// `chat::sheds_on_load` for the selected checkpoint, asked once per
    /// selection.
    pub(crate) fn sheds_on_load(&self) -> bool {
        let (seen, shed) = self.sheds.get();
        if seen == self.model_sel {
            return shed;
        }
        let shed = self
            .models
            .get(self.model_sel)
            .is_some_and(|e| crate::chat::sheds_on_load(&e.path).0);
        self.sheds.set((self.model_sel, shed));
        shed
    }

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

/// A one-row meter: `frac` of `w` cells filled at eighth-cell precision, on a
/// thin track. Over 1.0 (bigger than the machine) it fills and the end of the
/// track turns into an arrow, so "far too big" reads at a glance.
pub(crate) fn gauge(row: &mut PaneRow, frac: f64, w: usize, grow: f64) {
    if w < 4 {
        return;
    }
    let over = frac > 1.0;
    let shown = (frac.clamp(0.0, 1.0) * grow).clamp(0.0, 1.06);
    let cells = if over { w - 1 } else { w };
    let mut eighths = ((shown * cells as f64 * 8.0).round() as usize).min(cells * 8);
    if frac > 0.0 {
        eighths = eighths.max(1);
    }
    const PARTIAL: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
    let (full, rem) = (eighths / 8, eighths % 8);
    let ink = motion::fg((168, 172, 178));
    row.t(&ink, &"█".repeat(full));
    let mut used = full;
    if rem > 0 {
        row.t(&ink, PARTIAL[rem]);
        used += 1;
    }
    if used < cells {
        row.t(BORDER, &"─".repeat(cells - used));
    }
    if over {
        row.t(if grow > 0.98 { TEXT } else { FAINT }, "▸");
    }
}

/// What the profile measures against: this machine's VRAM and RAM. Read once,
/// off the UI thread (`nvidia-smi` takes a moment and touching CUDA here
/// would start a GPU context before a model is even chosen).
pub(crate) struct Machine {
    pub(crate) vram: Option<u64>,
    pub(crate) ram: Option<u64>,
}

static MACHINE: std::sync::OnceLock<Machine> = std::sync::OnceLock::new();

/// Start reading the machine in the background; `machine()` answers with
/// what is known so far.
pub(crate) fn probe_machine() {
    if MACHINE.get().is_some() {
        return;
    }
    std::thread::spawn(|| {
        let vram = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
            .map(|mib| mib << 20);
        let ram = fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
            let line = t.lines().find(|l| l.starts_with("MemTotal:"))?;
            line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
        });
        let _ = MACHINE.set(Machine { vram, ram });
    });
}

pub(crate) fn machine() -> &'static Machine {
    static NONE: Machine = Machine { vram: None, ram: None };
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
