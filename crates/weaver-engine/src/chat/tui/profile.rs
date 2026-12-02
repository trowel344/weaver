#![allow(unused_imports)]
use super::*;

impl Setup {
    pub(crate) fn render_bench(&self, c: &mut Canvas, r: Rect) {
        let inner = r.inner_w();
        let last = r.last_row();
        let entry = self.models.get(self.model_sel);
        let packed = entry.is_some_and(|e| e.packed.is_some());
        let info = entry.and_then(|e| e.info.as_ref().ok());
        let usable = info.filter(|_| entry.is_some_and(|e| !e.custom));
        // A mixture-of-experts checkpoint reads its experts from disk, so its
        // rate depends on the storage path and the expert cache rather than on
        // the weights' size; no formula here can predict it usefully.
        let moe = usable.is_some_and(|i| i.arch.starts_with("MoE"));

        let ctx = usable
            .and_then(|i| i.max_ctx.map(|max| self.opts.ctx.min(max)))
            .unwrap_or(self.opts.ctx);
        let ctx_max = usable.and_then(|i| i.max_ctx).unwrap_or(32768);

        let rows = match usable {
            Some(info) => {
                let kv = kv_bytes(info, ctx);
                let total = info.bytes.saturating_add(kv);
                let params = params_billions(info);
                let speed = (!packed && !moe).then(|| speed_estimate(info, self.cuda));
                let scale = self.bench_scale(ctx);
                vec![
                    BenchRow {
                        group: BenchGroup::Runtime,
                        label: "Tok/s",
                        value: speed
                            .map(|s| format!("~{s:.0}"))
                            .unwrap_or_else(|| "n/a".to_string()),
                        note: if packed || moe {
                            "Experts stream from disk"
                        } else if self.cuda {
                            "Single-stream GPU estimate"
                        } else {
                            "Single-stream CPU estimate"
                        },
                        bar: speed.and_then(|s| share(s, scale.speed)),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Runtime,
                        label: "Ctxt",
                        value: format!("{}/{}", ctx_label(ctx), ctx_label(ctx_max)),
                        note: "Selected / maximum context",
                        bar: Some((ctx as f64 / ctx_max.max(1) as f64).clamp(0.0, 1.0)),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: if packed { "Dense" } else { "Params" },
                        value: params_label(params),
                        note: if packed {
                            "Dense component only"
                        } else {
                            "Estimated from config"
                        },
                        bar: share(params, scale.params),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: "Checkpoint",
                        value: human_bytes(info.bytes),
                        note: "Size on disk",
                        bar: share(info.bytes as f64, scale.weights as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: "KV cache",
                        value: human_bytes(kv),
                        note: "Cache at the selected context",
                        bar: share(kv as f64, scale.kv as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: "Mem",
                        value: human_bytes(total),
                        note: if packed {
                            "Checkpoint size + KV cache"
                        } else {
                            "Checkpoint + KV cache"
                        },
                        bar: share(total as f64, scale.total as f64),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Layers",
                        value: with_commas(info.layers),
                        note: "Transformer blocks",
                        bar: share(info.layers as f64, scale.layers as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Hidden size",
                        value: with_commas(info.hidden),
                        note: "Residual stream width",
                        bar: share(info.hidden as f64, scale.hidden as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Vocabulary",
                        value: with_commas(info.vocab),
                        note: "Embedding vocabulary",
                        bar: share(info.vocab as f64, scale.vocab as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Attention",
                        value: format!("{} {}/{}", info.attention, info.heads, info.kv_heads),
                        note: "Query heads / KV heads",
                        bar: None,
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Head size",
                        value: with_commas(info.head_dim),
                        note: "Values per attention head",
                        bar: share(info.head_dim as f64, scale.head_dim as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Type",
                        value: kind_label(&info.arch),
                        note: if info.arch.starts_with("MoE") {
                            "Mixture of experts"
                        } else {
                            "Dense transformer"
                        },
                        bar: None,
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Tuning",
                        value: if info.instruct { "Chat" } else { "Base" }.to_string(),
                        note: "Base completion or chat",
                        bar: None,
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Device",
                        value: if self.cuda { "GPU" } else { "CPU" }.to_string(),
                        note: "Inference device",
                        bar: None,
                        key: false,
                    },
                ]
            }
            None => Vec::new(),
        };

        // The headline numbers lead the pane as four vertical bars, with the
        // rest of the metrics as a spec sheet underneath. A narrow or short
        // pane has room for neither, so it keeps the stacked table.
        let keys: Vec<&BenchRow> = rows.iter().filter(|row| row.key).collect();
        let details: Vec<&BenchRow> = rows.iter().filter(|row| !row.key).collect();
        let col_w = inner / keys.len().max(1);
        let detail_rows = details.len().div_ceil(2);
        let bar_h = (last + 1)
            .saturating_sub(r.y + 10 + detail_rows)
            .min(BAR_H_MAX);
        if !rows.is_empty() && col_w >= BENCH_CELL && bar_h >= 6 {
            self.render_bench_bars(c, r, &keys, &details, packed, moe, last, bar_h);
            return;
        }

        // Bars compare the selected checkpoint with the other local models,
        // except speed, which is measured against the device's own ceiling;
        // the table itself is static, like a process or storage listing.
        let label_w = rows.iter().map(|row| width(row.label)).max().unwrap_or(0);
        let value_w = rows.iter().map(|row| width(&row.value)).max().unwrap_or(0);
        let bar_x = r.x + 4 + label_w + 2;
        let value_x = r.x + r.w - 1 - value_w;
        let bar_w = value_x.saturating_sub(bar_x + 1);
        // Below a few cells a meter carries less information than the space it
        // eats, so the column is dropped and the labels keep the room.
        let show_bars = bar_w >= 8;

        let header_y = r.y;
        pane_row(c, r, header_y, PANEL_SOFT, BORDER, |row| {
            row.t(FAINT, "METRIC");
            if !rows.is_empty() && show_bars {
                row.pad(bar_x);
                row.t(FAINT, "SHARE");
            }
            let x = r.x + r.w - 1 - width("VALUE");
            if x > row.width() + 1 {
                row.pad(x);
            }
            row.t(FAINT, "VALUE");
        });
        let sep_y = header_y + 1;

        if rows.is_empty() {
            if sep_y + 1 < last {
                pane_row(c, r, sep_y + 1, PANEL_SOFT, BORDER, |row| {
                    row.t(FAINT, "No checkpoint inspected");
                });
            }
            return;
        }

        let grouped = r.h >= 24;
        let detailed = r.h >= 40;
        let airy = !detailed && r.h >= 30;
        let step = if detailed { 2 } else { 1 };
        let mut y = sep_y + 1;
        if airy && y < last {
            y += 1;
        }
        let mut group = None;
        for data in &rows {
            let starts_group = grouped && group != Some(data.group);
            if starts_group {
                if airy && group.is_some() {
                    if y + 1 + step > last {
                        break;
                    }
                    y += 1;
                }
                if y + 1 + step > last {
                    break;
                }
                pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                    row.t(LABEL, data.group.title());
                });
                y += 1;
                group = Some(data.group);
            }
            if y + step > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                row.t(FAINT, data.label);
                if let Some(fill) = data.bar {
                    if show_bars {
                        row.pad(bar_x);
                        meter(row, fill, bar_w);
                    }
                }
                let value_x = r.x + r.w - 1 - width(&data.value);
                if value_x > row.width() + 1 {
                    row.pad(value_x);
                    row.t(TEXT, &data.value);
                } else {
                    row.t(FAINT, " ");
                    let avail = (r.x + r.w - 1).saturating_sub(row.width());
                    row.t(TEXT, &fit(&data.value, avail));
                }
            });
            if detailed && y + 1 < last {
                pane_row(c, r, y + 1, PANEL_SOFT, BORDER, |row| {
                    row.t(FAINT, "  ");
                    let note = fit(data.note, inner.saturating_sub(2));
                    row.t(FAINT, &note);
                });
            }
            y += step;
        }

        if y < last {
            if airy {
                y += 1;
            }
            for line in self.bench_footer(packed, moe) {
                if y >= last {
                    break;
                }
                pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                    row.t(FAINT, line);
                });
                y += 1;
            }
        }
    }

    pub(crate) fn bench_footer(&self, packed: bool, moe: bool) -> [&'static str; 2] {
        if packed || moe {
            ["Experts stream from disk.", "Speed is not estimated."]
        } else if self.cuda {
            ["Speed vs device peak.", "Single-stream GPU estimate."]
        } else {
            ["Speed vs device peak.", "Single-stream CPU estimate."]
        }
    }

    /// The headline numbers as four bars standing side by side, each labelled
    /// and valued above and carrying its share underneath, so one column reads
    /// top to bottom: what it is, how much, how it compares. The bars grow from
    /// a common baseline and fade bright at the tip to deep at the base, and
    /// the remaining metrics follow as a two-column spec sheet.
    pub(crate) fn render_bench_bars(
        &self,
        c: &mut Canvas,
        r: Rect,
        bars: &[&BenchRow],
        details: &[&BenchRow],
        packed: bool,
        moe: bool,
        last: usize,
        h: usize,
    ) {
        let inner = r.inner_w();
        let cols = bars.len().max(1);
        // Each metric owns an even column; the bar itself is only a sliver of
        // it, so the labels and numbers keep room to breathe.
        let col_w = inner / cols;
        let text_w = col_w.saturating_sub(1);
        if col_w <= BAR_W || bars.is_empty() {
            return;
        }
        let tile_x = |k: usize| r.x + 4 + k * col_w;
        let ramp = |k: usize| BAR_RAMPS[k % BAR_RAMPS.len()];

        pane_row(c, r, r.y, PANEL_SOFT, BORDER, |row| {
            row.t(LABEL, "BENCHMARKS");
            let right = "SHARE OF PEAK";
            let x = r.x + r.w.saturating_sub(1 + width(right));
            if x > row.width() {
                row.pad(x);
                row.t(FAINT, right);
            }
        });

        // Name, then number: the two lines that make a bar meaningful.
        pane_row(c, r, r.y + 2, PANEL_SOFT, BORDER, |row| {
            for (k, data) in bars.iter().enumerate() {
                row.pad(tile_x(k));
                let label = data.label.to_uppercase();
                row.t(&ramp_ink(ramp(k), 0.3), &fit(&label, text_w));
            }
        });
        pane_row(c, r, r.y + 3, PANEL_SOFT, BORDER, |row| {
            for (k, data) in bars.iter().enumerate() {
                row.pad(tile_x(k));
                row.t(TEXT_BOLD, &fit(&data.value, text_w));
            }
        });

        // The bars spring up whenever the checkpoint changes: a little
        // overshoot, then they settle on the value.
        let (seen, at) = self.bars_at.get();
        if seen != self.model_sel {
            self.bars_at.set((self.model_sel, Instant::now()));
        }
        let grow = if motion::enabled() && seen == self.model_sel {
            motion::spring(at.elapsed().as_secs_f64(), 2.2, 0.55)
        } else if motion::enabled() {
            0.0
        } else {
            1.0
        };

        // One pane row paints every column: a line can only be appended to, so
        // all four bars of a given row go through a single closure.
        for j in 0..h {
            let y = r.y + 4 + j;
            if y > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                for (k, data) in bars.iter().enumerate() {
                    row.pad(tile_x(k));
                    // A share above zero still lights one cell, so a small
                    // value never disappears into the track.
                    let height = data
                        .bar
                        .map(|f| {
                            let cells = f.clamp(0.0, 1.0) * h as f64;
                            cells.max(if f > 0.0 { 1.0 } else { 0.0 }) * grow
                        })
                        .unwrap_or(0.0)
                        .clamp(0.0, h as f64 + 0.6);
                    // Row 0 of the bar is its base; the tip can end inside a
                    // cell, drawn to the eighth.
                    let from_base = (h - 1 - j) as f64;
                    let fill = (height - from_base).clamp(0.0, 1.0);
                    if fill > 0.0 {
                        let t = if height <= 1.0 { 0.0 } else { from_base / (height - 1.0).max(1.0) };
                        let glyph = motion::LOWER[((fill * 8.0).round() as usize).clamp(1, 8)];
                        let ink = ramp_ink(ramp(k), 1.0 - t.clamp(0.0, 1.0));
                        if glyph == "█" {
                            row.t(&ink, &glyph.repeat(BAR_W));
                        } else {
                            row.t(&format!("{ink}{}", motion::bg(PANEL_SOFT_RGB)), &glyph.repeat(BAR_W));
                        }
                    } else {
                        row.t(BORDER, &"░".repeat(BAR_W));
                    }
                }
            });
        }

        let cap_y = r.y + 4 + h;
        pane_row(c, r, cap_y, PANEL_SOFT, BORDER, |row| {
            for (k, data) in bars.iter().enumerate() {
                row.pad(tile_x(k));
                let cap = data
                    .bar
                    .map(|f| {
                        let pct = f * 100.0;
                        if text_w >= 12 {
                            format!("{pct:.0}% of peak")
                        } else {
                            format!("{pct:.0}% peak")
                        }
                    })
                    .unwrap_or_else(|| "no rate".to_string());
                row.t(FAINT, &fit(&cap, text_w));
            }
        });

        let spec_y = cap_y + 1;
        if spec_y < last {
            pane_row(c, r, spec_y, PANEL_SOFT, BORDER, |row| {
                row.t(LABEL, "SPECIFICATIONS");
            });
        }
        let col_gap = 2;
        let spec_col_w = inner.saturating_sub(col_gap) / 2;
        let label_w = details
            .iter()
            .map(|d| width(d.label))
            .max()
            .unwrap_or(0)
            .min(14);
        let per_col = details.len().div_ceil(2);
        for i in 0..per_col {
            let y = spec_y + 1 + i;
            if y > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                for col in 0..2 {
                    let Some(data) = details.get(i + col * per_col) else {
                        continue;
                    };
                    let x = r.x + 4 + col * (spec_col_w + col_gap);
                    row.pad(x);
                    row.t(FAINT, &fit(data.label, label_w));
                    let room = spec_col_w.saturating_sub(label_w + 2);
                    let value = fit(&data.value, room);
                    row.pad(x + label_w + 2);
                    row.t(TEXT, &value);
                }
            });
        }

        let mut y = spec_y + 1 + per_col + 1;
        for line in self.bench_footer(packed, moe) {
            if y > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                row.t(FAINT, line);
            });
            y += 1;
        }
    }

    pub(crate) fn bench_scale(&self, ctx: usize) -> BenchScale {
        let mut scale = BenchScale::default();
        // Speed is measured against the fastest rate this device is known to
        // reach, starting from its nominal peak rather than from the local
        // checkpoints: a lone small model would otherwise always fill the bar
        // to 100%. A sub-0.5B checkpoint on disk can raise that peak, since it
        // shows the device doing better than the nominal figure.
        scale.speed = speed_ceiling(self.cuda);
        for entry in &self.models {
            if entry.custom {
                continue;
            }
            let Some(info) = entry.info.as_ref().ok() else {
                continue;
            };
            let at_ctx = info.max_ctx.map(|max| ctx.min(max)).unwrap_or(ctx);
            let kv = kv_bytes(info, at_ctx);
            scale.params = scale.params.max(params_billions(info));
            scale.weights = scale.weights.max(info.bytes);
            scale.kv = scale.kv.max(kv);
            scale.total = scale.total.max(info.bytes.saturating_add(kv));
            scale.layers = scale.layers.max(info.layers as u64);
            scale.hidden = scale.hidden.max(info.hidden as u64);
            scale.vocab = scale.vocab.max(info.vocab as u64);
            scale.head_dim = scale.head_dim.max(info.head_dim as u64);
            if entry.packed.is_none() && !info.arch.starts_with("MoE") {
                scale.speed = scale.speed.max(speed_estimate(info, self.cuda));
            }
        }
        scale
    }
}


// ---------------------------------------------------------------------------
// Benchmark estimates
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BenchGroup {
    Runtime,
    Memory,
    Architecture,
}

impl BenchGroup {
    pub(crate) fn title(self) -> &'static str {
        match self {
            BenchGroup::Runtime => "RUNTIME",
            BenchGroup::Memory => "MEMORY",
            BenchGroup::Architecture => "ARCHITECTURE",
        }
    }
}

#[derive(Default)]
pub(crate) struct BenchScale {
    pub(crate) speed: f64,
    pub(crate) params: f64,
    pub(crate) weights: u64,
    pub(crate) kv: u64,
    pub(crate) total: u64,
    pub(crate) layers: u64,
    pub(crate) hidden: u64,
    pub(crate) vocab: u64,
    pub(crate) head_dim: u64,
}

/// Narrowest a bar column may get before the profile falls back to a table.
pub(crate) const BENCH_CELL: usize = 9;

pub(crate) struct BenchRow {
    pub(crate) group: BenchGroup,
    pub(crate) label: &'static str,
    pub(crate) value: String,
    pub(crate) note: &'static str,
    pub(crate) bar: Option<f64>,
    /// One of the four headline numbers that get a bar in the chart.
    pub(crate) key: bool,
}

/// A headline bar's ink, head to foot: bright at the tip, deep at the base.
pub(crate) type Ramp = ((u8, u8, u8), (u8, u8, u8));
pub(crate) const BAR_RAMPS: [Ramp; 4] = [
    // Monochrome: the four bars differ by tone, brightest first.
    ((236, 238, 241), (88, 91, 97)), // speed
    ((206, 209, 214), (76, 79, 85)), // context
    ((176, 180, 186), (64, 67, 72)), // parameters
    ((148, 152, 158), (54, 56, 61)), // memory
];

pub(crate) fn ramp_ink(ramp: Ramp, t: f64) -> String {
    let t = t.clamp(0.0, 1.0);
    let mix = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * t).round() as u8;
    format!(
        "\x1b[38;2;{};{};{}m",
        mix(ramp.0 .0, ramp.1 .0),
        mix(ramp.0 .1, ramp.1 .1),
        mix(ramp.0 .2, ramp.1 .2)
    )
}

pub(crate) fn share(value: f64, max: f64) -> Option<f64> {
    (max > 0.0).then(|| (value / max).clamp(0.0, 1.0))
}

pub(crate) fn kv_bytes(info: &ModelInfo, ctx: usize) -> u64 {
    2 * info.layers as u64 * info.kv_heads as u64 * info.head_dim as u64 * ctx as u64 * 2
}

pub(crate) fn meter(row: &mut PaneRow, fill: f64, width: usize) {
    if width == 0 {
        return;
    }
    let fill = fill.clamp(0.0, 1.0);
    let mut eighths = (fill * width as f64 * 8.0).round() as usize;
    if fill > 0.0 {
        eighths = eighths.max(1);
    }
    eighths = eighths.min(width * 8);
    let full = eighths / 8;
    let rem = eighths % 8;
    if full > 0 {
        row.t(ACCENT, &"█".repeat(full));
    }
    if rem > 0 {
        const PARTIAL: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
        row.t(ACCENT, PARTIAL[rem]);
    }
    let used = full + usize::from(rem > 0);
    if used < width {
        row.t(BORDER, &"░".repeat(width - used));
    }
}

/// Rough parameter count from the shape in `config.json`. This is only used
/// for the setup screen's estimate, not for loading or scheduling.
pub(crate) fn params_billions(info: &ModelInfo) -> f64 {
    info.params.max(0.05)
}

/// Best single-stream rate this device is assumed to reach, at the smallest
/// model size the estimate covers (0.5B parameters).
pub(crate) fn speed_ceiling(cuda: bool) -> f64 {
    if cuda {
        90.0
    } else {
        21.0
    }
}

pub(crate) fn speed_estimate(info: &ModelInfo, cuda: bool) -> f64 {
    speed_ceiling(cuda) * (0.5 / params_billions(info)).powf(0.65)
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
