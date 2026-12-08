//! The start screen, the settings sheet and the loading screen.
//!
//! The setup screen used to be a narrow dialog with tabs. This one uses the
//! terminal's width and shows what the engine will do with each model: one
//! line per checkpoint (what it is, its size, where it runs, how fast it ran
//! last time here), and beside it the selected one's memory plan, on the card,
//! in RAM and on the SSD. Monochrome, like the chat: emphasis is brightness.
#![allow(unused_imports)]
use super::*;

use std::cell::RefCell;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

/// `Ornith-1.5-35B-A3B` -> (`Ornith 1.5`, `35B-A3B`); `Inkling-2-Mini-UD-IQ2_XXS`
/// -> (`Inkling 2 Mini`, `UD-IQ2_XXS`). The family reads as words; the variant
/// (size, quantization) stays as written. A Hugging Face `org/` prefix is
/// dropped, and a name that has neither part is left alone.
pub(crate) fn pretty_name(name: &str) -> (String, String) {
    let name = name.rsplit('/').next().unwrap_or(name);
    // A sharded GGUF's first file: `…-00001-of-00002`.
    let name = match name.rfind("-of-") {
        Some(i) if i >= 6 && name[i + 4..].chars().all(|c| c.is_ascii_digit()) && name[i - 6..i].starts_with('-') => &name[..i - 6],
        _ => name,
    };
    if let Some((family, variant)) = name.split_once(" · ") {
        let (f, v) = pretty_name(family);
        let v = if v.is_empty() { variant.to_string() } else { format!("{v} · {variant}") };
        return (f, v);
    }
    let parts: Vec<&str> = name.split('-').collect();
    let is_size = |t: &str| {
        let t = t.trim_end_matches(|c| c == 'B' || c == 'b' || c == 'M' || c == 'm');
        t.len() + 1 <= 7
            && !t.is_empty()
            && t.chars().all(|c| c.is_ascii_digit() || c == '.')
            && t.chars().next().is_some_and(|c| c.is_ascii_digit())
    };
    let is_sized = |t: &str| {
        let last = t.chars().last().unwrap_or(' ');
        matches!(last, 'B' | 'b' | 'M' | 'm') && is_size(t)
    };
    let is_quant = |t: &str| {
        let u = t.to_ascii_uppercase();
        u == "UD" || u.starts_with("IQ") || u.starts_with("GGUF") || (u.starts_with('Q') && u[1..].starts_with(|c: char| c.is_ascii_digit()))
    };
    match parts.iter().position(|t| is_sized(t) || is_quant(t)) {
        Some(i) if i > 0 => (parts[..i].join(" "), parts[i..].join("-")),
        _ => (name.to_string(), String::new()),
    }
}

/// The name a model goes by on screen and in the chat header.
pub(crate) fn display_name(name: &str) -> String {
    match pretty_name(name) {
        (f, v) if v.is_empty() => f,
        (f, v) => format!("{f} · {v}"),
    }
}

// ---------------------------------------------------------------------------
// Last runs
// ---------------------------------------------------------------------------

/// Where each model's last measured speed is kept: one line per checkpoint,
/// `path<TAB>tok/s<TAB>context`, rewritten whole after a reply.
fn runs_file() -> PathBuf {
    crate::locate::cache_root().join("last-runs.tsv")
}

/// The checkpoint a set of options loads, as the key its runs are kept under.
pub(crate) fn run_key(opts: &Opts) -> Option<PathBuf> {
    opts.dense.clone().or_else(|| opts.model.clone())
}

pub(crate) fn entry_key(e: &ModelEntry) -> PathBuf {
    e.packed.as_ref().map(|(d, _)| d.clone()).unwrap_or_else(|| e.path.clone())
}

thread_local! {
    /// The checkpoint the chat is running, for [`record_current_run`].
    static CURRENT: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

pub(crate) fn set_current_run(key: Option<PathBuf>) {
    CURRENT.with(|c| *c.borrow_mut() = key);
}

/// Keep a reply's speed as the running checkpoint's last run.
pub(crate) fn record_current_run(tok_s: f64, ctx: usize) {
    CURRENT.with(|c| {
        if let Some(k) = c.borrow().as_ref() {
            record_run(k, tok_s, ctx);
        }
    });
}

pub(crate) fn last_runs() -> HashMap<PathBuf, (f64, usize)> {
    let Ok(text) = fs::read_to_string(runs_file()) else { return HashMap::new() };
    text.lines()
        .filter_map(|l| {
            let mut it = l.split('\t');
            let p = PathBuf::from(it.next()?);
            let t = it.next()?.parse::<f64>().ok()?;
            let c = it.next().and_then(|c| c.parse::<usize>().ok()).unwrap_or(0);
            Some((p, (t, c)))
        })
        .collect()
}

/// Keep `tok_s` at `ctx` as this checkpoint's last run. Failures are silent: a
/// missing number on the start screen is the only consequence.
pub(crate) fn record_run(key: &Path, tok_s: f64, ctx: usize) {
    if !(tok_s.is_finite() && tok_s > 0.0) {
        return;
    }
    let mut runs = last_runs();
    runs.insert(key.to_path_buf(), (tok_s, ctx));
    let mut out = String::new();
    for (p, (t, c)) in &runs {
        out.push_str(&format!("{}\t{t:.1}\t{c}\n", p.display()));
    }
    let path = runs_file();
    if let Some(dir) = path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    let tmp = path.with_extension("tmp");
    if fs::write(&tmp, out).is_ok() {
        let _ = fs::rename(&tmp, &path);
    }
}

// ---------------------------------------------------------------------------
// The memory plan
// ---------------------------------------------------------------------------

/// Where a checkpoint's bytes will sit, before it is loaded: an estimate from
/// the file sizes, the planned context and this machine, made the way the
/// loader makes it (KV first, then weights on the card, the overflow in the
/// RAM tier, the rest read from the SSD).
#[derive(Clone, Copy, Default)]
pub(crate) struct Plan {
    pub(crate) vram: u64,
    pub(crate) ram: u64,
    pub(crate) card_weights: u64,
    pub(crate) card_kv: u64,
    pub(crate) ram_cache: u64,
    pub(crate) ssd: u64,
    pub(crate) cpu: bool,
}

impl Plan {
    pub(crate) fn runs_on(&self) -> &'static str {
        match (self.cpu, self.ram_cache > 0, self.ssd > 0) {
            (true, _, true) => "CPU · SSD",
            (true, _, false) => "CPU",
            (false, false, false) => "card",
            (false, true, false) => "card · RAM",
            (false, false, true) => "card · SSD",
            (false, true, true) => "card · RAM · SSD",
        }
    }
}

/// `MemAvailable`, read at most once a second: the list asks for every row.
pub(crate) fn mem_available() -> u64 {
    thread_local! {
        static AT: std::cell::Cell<(u64, Option<Instant>)> = const { std::cell::Cell::new((0, None)) };
    }
    AT.with(|c| {
        let (v, at) = c.get();
        if at.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
            return v;
        }
        let v = crate::budget::mem_available_bytes().unwrap_or(0);
        c.set((v, Some(Instant::now())));
        v
    })
}

pub(crate) fn plan_for(e: &ModelEntry, info: &ModelInfo, ctx: usize, cuda: bool, ram_cache_on: bool) -> Plan {
    let m = machine();
    let moe = e.packed.is_some() || info.arch.starts_with("MoE");
    let bytes = info.bytes;
    // Packed checkpoints cache keys at 8 bits; the rest at 16.
    let kv = if e.packed.is_some() { kv_bytes(info, ctx) / 2 } else { kv_bytes(info, ctx) };
    let ram_free = mem_available().saturating_sub(crate::budget::RAM_TIER_HEADROOM);
    let Some(vram) = m.vram.filter(|_| cuda) else {
        return Plan { ram: m.ram.unwrap_or(0), card_kv: 0, ssd: bytes.saturating_sub(ram_free), cpu: true, ..Default::default() };
    };
    let room = vram.saturating_sub(kv).saturating_sub(vram / 16);
    if !moe {
        // A dense model too big for the card at 16 bits loads at 4.
        let w = if bytes <= room { bytes } else { bytes / 4 };
        let on_card = w.min(room);
        return Plan {
            vram,
            ram: m.ram.unwrap_or(0),
            card_weights: on_card,
            card_kv: kv,
            ram_cache: w - on_card,
            ..Default::default()
        };
    }
    let on_card = bytes.min(room);
    let rest = bytes - on_card;
    let ram_cache = if ram_cache_on { rest.min(ram_free) } else { 0 };
    Plan {
        vram,
        ram: m.ram.unwrap_or(0),
        card_weights: on_card,
        card_kv: kv,
        ram_cache,
        ssd: rest - ram_cache,
        cpu: false,
    }
}

// ---------------------------------------------------------------------------
// Layout and rows
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Group {
    Chat,
    Base,
    Import,
    Other,
    Action,
}

impl Group {
    fn title(self) -> &'static str {
        match self {
            Group::Chat => "CHAT",
            Group::Base => "BASE  ·  completion only, no chat template",
            Group::Import => "TO IMPORT  ·  ↵ imports, then it runs",
            Group::Other => "CANNOT LOAD",
            Group::Action => "",
        }
    }
}

pub(crate) fn group_of(e: &ModelEntry) -> Group {
    if e.custom {
        Group::Action
    } else if e.gguf || e.import_name.is_some() {
        Group::Import
    } else {
        match &e.info {
            _ if e.partial => Group::Other,
            Err(_) => Group::Other,
            Ok(i) if i.instruct => Group::Chat,
            Ok(_) => Group::Base,
        }
    }
}

/// The models in the order the list shows them: chat models, base models,
/// files still to import, what cannot load, then the folder action.
pub(crate) fn display_order(models: &[ModelEntry]) -> Vec<usize> {
    let mut out = Vec::with_capacity(models.len());
    for g in [Group::Chat, Group::Base, Group::Import, Group::Other, Group::Action] {
        out.extend((0..models.len()).filter(|&i| group_of(&models[i]) == g));
    }
    out
}

/// One row of the model panel: text at columns, or a bar.
#[derive(Default)]
pub(crate) struct PanelLine {
    pub(crate) segs: Vec<(usize, &'static str, String)>,
    pub(crate) bar: Option<(u64, Vec<(u64, Rgb)>)>,
}

impl PanelLine {
    fn text(segs: Vec<(usize, &'static str, String)>) -> PanelLine {
        PanelLine { segs, bar: None }
    }
    fn bar(total: u64, segs: Vec<(u64, Rgb)>) -> PanelLine {
        PanelLine { segs: Vec::new(), bar: Some((total, segs)) }
    }
}

#[derive(Clone, Copy)]
enum Row {
    Heading(Group),
    Gap,
    Model(usize),
}

fn list_rows(models: &[ModelEntry]) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut last: Option<Group> = None;
    for i in display_order(models) {
        let g = group_of(&models[i]);
        if last != Some(g) {
            if last.is_some() {
                rows.push(Row::Gap);
            }
            if g != Group::Action {
                rows.push(Row::Heading(g));
            }
            last = Some(g);
        }
        rows.push(Row::Model(i));
    }
    rows
}

const INK_WEIGHTS: Rgb = (214, 216, 220);
const INK_KV: Rgb = (150, 154, 162);
const INK_RAM: Rgb = (104, 108, 116);

/// Write `text` at column `x` of a row, in `code`.
fn put(row: &mut PaneRow, x: usize, code: &str, text: &str) {
    row.pad(x);
    row.t(code, text);
}

/// A bar of `w` cells: each segment `(bytes, ink)` takes its share of `total`,
/// the rest is a thin track.
fn bar(row: &mut PaneRow, w: usize, total: u64, segs: &[(u64, Rgb)]) {
    if w == 0 || total == 0 {
        return;
    }
    let mut used = 0usize;
    for (i, (b, ink)) in segs.iter().enumerate() {
        if *b == 0 {
            continue;
        }
        let mut cells = ((*b as f64 / total as f64) * w as f64).round() as usize;
        cells = cells.max(1).min(w - used);
        if cells == 0 {
            break;
        }
        // A one-cell gap between segments keeps them apart without colour.
        let gap = if i + 1 < segs.len() && cells > 2 && segs[i + 1..].iter().any(|s| s.0 > 0) { 1 } else { 0 };
        row.t(&motion::fg(*ink), &"█".repeat(cells - gap));
        if gap == 1 {
            row.t(BORDER, " ");
        }
        used += cells;
    }
    if used < w {
        row.t(BORDER, &"─".repeat(w - used));
    }
}

fn gb(b: u64) -> String {
    format!("{:.1}", b as f64 / (1u64 << 30) as f64)
}

/// The machine, for the header: GPU and its memory, RAM, free disk where the
/// models live.
fn machine_line(cuda: bool) -> String {
    let m = machine();
    let mut parts = Vec::new();
    if cuda {
        match (&m.gpu, m.vram) {
            (Some(name), Some(v)) => parts.push(format!("{}  {} GB", short_gpu(name), gb_round(v))),
            (None, Some(v)) => parts.push(format!("GPU  {} GB", gb_round(v))),
            _ => parts.push("GPU".into()),
        }
    } else {
        parts.push("CPU only".into());
    }
    if let Some(r) = m.ram {
        parts.push(format!("RAM  {} GB", gb_round(r)));
    }
    let lib = crate::gguf_import::library_dir();
    let at = lib.ancestors().find(|a| a.is_dir()).map(Path::to_path_buf).unwrap_or_default();
    if let Some(free) = crate::doctor::free_bytes(&at) {
        let kind = match crate::doctor::media(&at) {
            Some("NVMe SSD") => "NVMe",
            Some("SSD") => "SSD",
            Some(_) => "disk",
            None => "disk",
        };
        parts.push(format!("{kind}  {} GB free", gb_round(free)));
    }
    parts.join("    ")
}

fn gb_round(b: u64) -> String {
    let g = b as f64 / (1u64 << 30) as f64;
    if g >= 10.0 { format!("{g:.0}") } else { format!("{g:.1}") }
}

fn short_gpu(name: &str) -> String {
    name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_string()
}

pub(crate) fn speed_label(tok_s: f64) -> String {
    if tok_s >= 100.0 { format!("{tok_s:.0} tok/s") } else { format!("{tok_s:.0} tok/s") }
}

impl Setup {
    /// The start screen.
    pub(crate) fn render_home(&self, c: &mut Canvas, w: usize, h: usize) {
        let content_w = w.saturating_sub(8).min(150);
        let x0 = w.saturating_sub(content_w) / 2;
        let panel_w = if content_w >= 104 { (content_w * 36 / 100).clamp(42, 54) } else { 0 };
        let gap = if panel_w > 0 { 4 } else { 0 };
        let list_w = content_w - panel_w - gap;
        let px = x0 + list_w + gap;
        let top = 3usize;
        let bottom = h.saturating_sub(4); // last content row
        let sel = self.model_sel;

        // Header: the name and build on the left, the machine on the right.
        {
            let right = machine_line(self.cuda);
            let mut row = PaneRow::at(c, 1, x0, BACKDROP);
            row.t(ACCENT_BOLD, "weaver");
            row.t(FAINT, &format!("   {}", env!("CARGO_PKG_VERSION")));
            let rx = (x0 + content_w).saturating_sub(width(&right));
            if rx > row.width() + 2 {
                put(&mut row, rx, GRAY, &right);
            }
        }

        // Columns: mark, name, size, where it runs, last run.
        let show_last = list_w >= 78;
        let show_runs = list_w >= 60;
        let last_w = if show_last { 10 } else { 0 };
        let runs_w = if show_runs { 18 } else { 0 };
        let size_w = 9;
        let name_w = list_w.saturating_sub(2 + size_w + runs_w + last_w + 2);
        let col_size = x0 + 2 + name_w + 1;
        let col_runs = col_size + size_w;
        let col_last_end = x0 + list_w;

        let ctx = self.opts.ctx;
        let runs = &self.runs;
        let rows = list_rows(&self.models);
        // Keep the selection in view.
        let avail = bottom.saturating_sub(top + 2) + 1;
        let sel_row = rows.iter().position(|r| matches!(r, Row::Model(i) if *i == sel)).unwrap_or(0);
        let start = if rows.len() <= avail { 0 } else { sel_row.saturating_sub(avail / 2).min(rows.len() - avail) };


        // Draw the list and the panel row by row, left first.
        let panel = self.panel_lines(panel_w.saturating_sub(4), ctx);
        for y in top..=bottom.min(h.saturating_sub(1)) {
            let mut row = PaneRow::at(c, y, x0, BACKDROP);
            let li = y - top;
            if li == 0 {
                put(&mut row, x0 + 2, LABEL, "MODEL");
                put(&mut row, col_size, LABEL, "SIZE");
                if show_runs {
                    put(&mut row, col_runs, LABEL, "RUNS ON");
                }
                if show_last {
                    put(&mut row, col_last_end - 8, LABEL, "LAST RUN");
                }
            } else if li >= 2 {
                if let Some(r) = rows.get(start + li - 2) {
                    match *r {
                        Row::Gap => {}
                        Row::Heading(g) => put(&mut row, x0 + 2, FAINT, &fit(g.title(), list_w.saturating_sub(2))),
                        Row::Model(i) => self.model_row(&mut row, i, x0, list_w, name_w, col_size, col_runs, col_last_end, show_runs, show_last, runs, ctx),
                    }
                }
            }
            row.pad(x0 + list_w);
            // The panel, on its own raised fill.
            if panel_w > 0 {
                row.set_bg(BACKDROP);
                row.pad(px);
                row.set_bg(PANEL);
                let pi = y - top;
                row.pad(px + 2);
                if let Some(line) = panel.get(pi) {
                    for (dx, code, text) in &line.segs {
                        put(&mut row, px + 2 + dx, code, text);
                    }
                    if let Some((total, segs)) = &line.bar {
                        bar(&mut row, panel_w.saturating_sub(4), *total, segs);
                    }
                }
                row.pad(px + panel_w);
                row.set_bg(BACKDROP);
            }
        }

        // Status above the keys, then the keys.
        if let Some((msg, err)) = &self.status {
            let mut row = PaneRow::at(c, h.saturating_sub(3), x0, BACKDROP);
            row.t(if *err { RED } else { GRAY }, &fit(msg, content_w));
        }
        let keys: &[(&str, &str)] = &[("↑↓", "choose"), ("↵", "start"), ("s", "settings"), ("o", "open a folder"), ("r", "rescan")];
        let mut row = PaneRow::at(c, h.saturating_sub(2), x0, BACKDROP);
        for (k, v) in keys {
            row.t(TEXT, k);
            row.t(FAINT, &format!(" {v}    "));
        }
        let q = "q quit";
        let qx = (x0 + content_w).saturating_sub(width(q));
        if qx > row.width() {
            row.pad(qx);
            row.t(TEXT, "q");
            row.t(FAINT, " quit");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn model_row(
        &self,
        row: &mut PaneRow,
        i: usize,
        x0: usize,
        list_w: usize,
        name_w: usize,
        col_size: usize,
        col_runs: usize,
        col_last_end: usize,
        show_runs: bool,
        show_last: bool,
        runs: &HashMap<PathBuf, (f64, usize)>,
        ctx: usize,
    ) {
        let e = &self.models[i];
        let selected = i == self.model_sel;
        let bg = if selected {
            motion::bg(mix(mix(RAISED_RGB, (74, 77, 84), self.thump.level()), (92, 95, 102), self.press.level()))
        } else if self.trail_from == Some(i) && self.trail.active() {
            motion::bg(mix(BACKDROP_RGB, RAISED_RGB, self.trail.level()))
        } else {
            BACKDROP.to_string()
        };
        row.set_bg(&bg);
        if selected {
            row.t(&self.marker_ink(), "▌");
        }
        row.pad(x0 + 2);
        if e.custom {
            row.t(if selected { TEXT_BOLD } else { GRAY }, "+ open a folder…");
            row.pad(x0 + list_w);
            row.set_bg(BACKDROP);
            return;
        }
        let (fam, var) = pretty_name(&e.name);
        let fam_w = width(&fam).min(name_w);
        row.t(if selected { TEXT_BOLD } else { TEXT }, &fit(&fam, name_w));
        if !var.is_empty() && fam_w + 2 < name_w {
            row.t(FAINT, "  ");
            row.t(if selected { GRAY } else { FAINT }, &fit(&var, name_w - fam_w - 2));
        }
        match &e.info {
            Ok(info) => {
                put(row, col_size, GRAY, &human_bytes(info.bytes));
                if show_runs {
                    let text = if e.gguf || e.import_name.is_some() {
                        "import first".to_string()
                    } else {
                        plan_for(e, info, ctx.min(info.max_ctx.unwrap_or(ctx)), self.cuda, self.ram_cache).runs_on().to_string()
                    };
                    put(row, col_runs, GRAY, &text);
                }
            }
            Err(_) => {
                if let Some(m) = fs::metadata(&e.path).ok().filter(|m| m.is_file()) {
                    put(row, col_size, GRAY, &human_bytes(m.len()));
                }
                if show_runs {
                    let why = if e.gguf || e.import_name.is_some() { "import first" } else { "see details" };
                    put(row, col_runs, FAINT, why);
                }
            }
        }
        if show_last {
            let (text, ink) = match runs.get(&entry_key(e)) {
                Some((t, _)) => (speed_label(*t), if selected { TEXT_BOLD } else { TEXT }),
                None => ("—".to_string(), FAINT),
            };
            put(row, col_last_end.saturating_sub(width(&text)), ink, &text);
        }
        row.pad(x0 + list_w);
        row.set_bg(BACKDROP);
    }

    /// The selected model's panel, one [`PanelLine`] per row.
    pub(crate) fn panel_lines(&self, w: usize, ctx: usize) -> Vec<PanelLine> {
        let mut out: Vec<PanelLine> = Vec::new();
        if w == 0 {
            return out;
        }
        let Some(e) = self.models.get(self.model_sel) else { return out };
        let blank = PanelLine::default;
        out.push(blank());
        if e.custom {
            out.push(PanelLine::text(vec![(0, TEXT_BOLD, "Open a folder".into())]));
            out.push(blank());
            for l in wrap("Point Weaver at a checkpoint directory it did not find: one with a config.json and safetensors, or a packed dense/ and experts.q4.", w) {
                out.push(PanelLine::text(vec![(0, GRAY, l)]));
            }
            return out;
        }
        let (fam, var) = pretty_name(&e.name);
        out.push(PanelLine::text(vec![(0, TEXT_BOLD, fit(&fam, w))]));
        if !var.is_empty() {
            out.push(PanelLine::text(vec![(0, GRAY, fit(&var, w))]));
        }
        let info = match &e.info {
            Ok(i) => i,
            Err(why) => {
                out.push(blank());
                for (k, part) in why.split(": weaver ").enumerate() {
                    let (text, ink) = if k == 0 { (part.to_string(), GRAY) } else { (format!("weaver {part}"), TEXT) };
                    for l in wrap(&text, w) {
                        out.push(PanelLine::text(vec![(0, ink, l)]));
                    }
                }
                return out;
            }
        };
        let moe = info.arch.starts_with("MoE");
        out.push(PanelLine::text(vec![(0, FAINT, fit(&format!("{} parameters  ·  {}", params_label(params_billions(info)), kind_label(&info.arch)), w))]));
        out.push(PanelLine::text(vec![(0, FAINT, fit(&format!("{} attention  ·  {}", info.attention, if info.instruct { "chat" } else { "base" }), w))]));
        out.push(PanelLine::text(vec![(0, FAINT, fit(&format!("{} layers  ·  {} wide  ·  {} heads", info.layers, with_commas(info.hidden), info.heads), w))]));
        out.push(blank());

        if e.gguf || e.import_name.is_some() {
            for l in wrap("Not imported yet. Enter imports it into the model library: seconds for a dense model, a few minutes for a mixture of experts, which is packed for the pager.", w) {
                out.push(PanelLine::text(vec![(0, GRAY, l)]));
            }
            return out;
        }

        let ctx = ctx.min(info.max_ctx.unwrap_or(ctx));
        let p = plan_for(e, info, ctx, self.cuda, self.ram_cache);
        let grow = self.spring_in().clamp(0.0, 1.0);
        let g = |b: u64| (b as f64 * grow) as u64;
        out.push(PanelLine::text(vec![(0, LABEL, "WHERE IT WILL LIVE".into())]));
        if !p.cpu {
            let used = p.card_weights + p.card_kv;
            out.push(PanelLine::text(vec![(0, TEXT, "card".into()), (w.saturating_sub(width(&format!("{} of {} GB", gb(used), gb(p.vram)))), GRAY, format!("{} of {} GB", gb(used), gb(p.vram)))]));
            out.push(PanelLine::bar(p.vram, vec![(g(p.card_weights), INK_WEIGHTS), (g(p.card_kv), INK_KV)]));
            out.push(PanelLine::text(vec![(0, FAINT, fit(&format!("▪ {} {}   ▪ kv {}", if moe { "weights + hot experts" } else { "weights" }, gb(p.card_weights), gb(p.card_kv)), w))]));
            out.push(blank());
        }
        let ram_note = if p.cpu {
            format!("{} of {} GB", gb(info.bytes.min(p.ram)), gb(p.ram))
        } else if p.ram_cache > 0 {
            format!("{} GB cache  ·  3 GB kept free", gb(p.ram_cache))
        } else if moe && !self.ram_cache {
            "cache off (settings)".to_string()
        } else {
            "not needed".to_string()
        };
        out.push(PanelLine::text(vec![(0, TEXT, "RAM".into()), (w.saturating_sub(width(&ram_note)), GRAY, ram_note)]));
        out.push(PanelLine::bar(p.ram.max(1), if p.cpu { vec![(g(info.bytes.min(p.ram)), INK_RAM)] } else { vec![(g(p.ram_cache), INK_RAM)] }));
        if p.ram_cache > 0 && !p.cpu {
            out.push(PanelLine::text(vec![(0, FAINT, fit(if self.cpu_experts { "▪ warm experts, computed on the CPU" } else { "▪ warm experts, copied to the card" }, w))]));
        }
        out.push(blank());
        let ssd_note = if p.ssd > 0 { format!("{} GB read on demand", gb(p.ssd)) } else { "nothing streamed".to_string() };
        out.push(PanelLine::text(vec![(0, TEXT, "SSD".into()), (w.saturating_sub(width(&ssd_note)), GRAY, ssd_note)]));
        out.push(blank());
        out.push(blank());

        let fact = |k: &str, v: String| PanelLine::text(vec![(0usize, FAINT, k.to_string()), (12usize, TEXT, fit(&v, w.saturating_sub(12)))]);
        let max = info.max_ctx.map(ctx_label).unwrap_or_else(|| "?".into());
        out.push(fact("context", format!("{} of up to {max}", ctx_label(ctx))));
        out.push(fact("on disk", human_bytes(info.bytes)));
        if let Some((t, c)) = self.runs.get(&entry_key(e)) {
            let at = if *c > 0 { format!(" at {} context", ctx_label(*c)) } else { String::new() };
            out.push(fact("last run", format!("{}{at}", speed_label(*t))));
        }
        out
    }

    /// The settings sheet, over the start screen.
    pub(crate) fn render_sheet(&self, c: &mut Canvas, w: usize, h: usize) {
        let sw = w.saturating_sub(8).min(96);
        let rows = self.sheet_rows();
        let body_h = rows.iter().map(|g| g.1.len() + 2).sum::<usize>() + 1;
        let sh = body_h + 2;
        let x = w.saturating_sub(sw) / 2;
        let y0 = h.saturating_sub(sh) / 2;
        let model = self.models.get(self.model_sel).filter(|m| !m.custom).map(|m| display_name(&m.name)).unwrap_or_default();
        {
            let mut row = PaneRow::at(c, 1, x, BACKDROP);
            row.t(ACCENT_BOLD, "weaver");
            row.t(FAINT, "   settings");
            if !model.is_empty() {
                row.t(FAINT, "  ·  ");
                row.t(GRAY, &fit(&model, sw.saturating_sub(24)));
            }
        }
        let card = Rect { x, y: y0, w: sw, h: sh };
        let mut y = y0 + 1;
        let mut idx = 0usize;
        let name_w = 16;
        let val_w = 20;
        for (title, items) in &rows {
            sheet_row(c, card, y, |row| row.t(LABEL, title));
            y += 1;
            for (name, note, value) in items {
                let selected = idx == self.settings_sel;
                let editing = selected && self.edit.is_some();
                sheet_row(c, card, y, |row| {
                    if selected {
                        let bg = motion::bg(mix(RAISED_RGB, (74, 77, 84), self.thump.level().max(self.nudge.level() * 0.5)));
                        row.set_bg(&bg);
                        row.t(&self.marker_ink(), "▌ ");
                    } else {
                        row.t(TEXT, "  ");
                    }
                    row.t(if selected { TEXT_BOLD } else { TEXT }, &fit(name, name_w));
                    row.pad(x + 4 + 2 + name_w + 1);
                    if editing {
                        self.render_editor(row, sw.saturating_sub(name_w + 12));
                    } else {
                        row.t(FAINT, &fit(note, sw.saturating_sub(name_w + val_w + 12)));
                        let vx = (x + sw).saturating_sub(3 + width(value));
                        row.pad(vx);
                        row.t(if selected { TEXT_BOLD } else { TEXT }, value);
                    }
                    row.pad(x + sw - 1);
                    row.set_bg(PANEL);
                });
                y += 1;
                idx += 1;
            }
            y += 1;
        }
        fill_sheet(c, card);
        if let Some((msg, err)) = &self.status {
            let mut row = PaneRow::at(c, h.saturating_sub(3), x, BACKDROP);
            row.t(if *err { RED } else { GRAY }, &fit(msg, sw));
        }
        let mut row = PaneRow::at(c, h.saturating_sub(2), x, BACKDROP);
        for (k, v) in [("↑↓", "choose"), ("←→", "change"), ("↵", "edit")] {
            row.t(TEXT, k);
            row.t(FAINT, &format!(" {v}    "));
        }
        let q = "esc done";
        let qx = (x + sw).saturating_sub(width(q));
        if qx > row.width() {
            row.pad(qx);
            row.t(TEXT, "esc");
            row.t(FAINT, " done");
        }
    }

    /// The sheet's groups: `(title, [(name, note, value)])`, in the order
    /// [`SHEET_ROWS`] numbers them.
    pub(crate) fn sheet_rows(&self) -> Vec<(&'static str, Vec<(&'static str, String, String)>)> {
        let ctx_note = match self.models.get(self.model_sel).and_then(|m| m.info.as_ref().ok()).and_then(|i| i.max_ctx) {
            Some(max) => format!("this model takes up to {}", ctx_label(max)),
            None => "tokens kept in memory".to_string(),
        };
        let toggle = |on: bool| if on { "◂ on ▸".to_string() } else { "◂ off ▸".to_string() };
        let device = match (self.device, self.cuda) {
            (DeviceChoice::Cpu, _) => "◂ CPU ▸",
            (DeviceChoice::Gpu, _) => "◂ GPU ▸",
            (DeviceChoice::Auto, true) => "◂ auto · GPU ▸",
            (DeviceChoice::Auto, false) => "◂ auto · CPU ▸",
        };
        let system = if self.opts.system.trim().is_empty() { "default".to_string() } else { fit(self.opts.system.trim(), 18) };
        let ram = if self.ram_cache {
            let free = mem_available().saturating_sub(crate::budget::RAM_TIER_HEADROOM);
            format!("◂ auto · {} GB ▸", gb(free))
        } else {
            "◂ off ▸".to_string()
        };
        vec![
            ("REPLIES", vec![
                ("Thinking", "reason before answering".into(), toggle(!self.opts.no_think)),
                ("Temperature", "low stays literal, high varies".into(), format!("◂ {:.2} ▸", self.opts.temperature)),
                ("Top-p", "how much of the tail to sample".into(), format!("◂ {:.2} ▸", self.opts.top_p)),
                ("Reply limit", "tokens per reply, thinking included".into(), format!("◂ {} ▸", with_commas(self.opts.max_new))),
                ("System prompt", "↵ to edit".into(), system),
            ]),
            ("MEMORY", vec![
                ("Context", ctx_note, format!("◂ {} ▸", ctx_label(self.opts.ctx))),
                ("RAM cache", "spare RAM for experts, 3 GB kept free".into(), ram),
                ("CPU experts", "compute RAM-held experts on the CPU".into(), toggle(self.cpu_experts)),
            ]),
            ("RUN", vec![
                ("Device", "where the model runs".into(), device.to_string()),
                ("Seed", "fixed repeats replies; ↵ sets it".into(), if self.seed_fixed { self.opts.seed.to_string() } else { "random".into() }),
            ]),
        ]
    }
}

/// Rows in the settings sheet, for navigation.
pub(crate) const SHEET_ROWS: usize = 10;

fn sheet_row<F>(c: &mut Canvas, r: Rect, y: usize, f: F)
where
    F: FnOnce(&mut PaneRow),
{
    if y >= c.h {
        return;
    }
    let mut row = PaneRow::at(c, y, r.x, PANEL);
    row.pad(r.x + 2);
    f(&mut row);
    row.pad(r.x + r.w);
    row.set_bg(BACKDROP);
}

fn fill_sheet(c: &mut Canvas, r: Rect) {
    // Soft half-row edges above and below, in the sheet's own fill.
    let body = PANEL.replacen("[48;", "[38;", 1);
    for (y, half) in [(r.y.checked_sub(1), "▄"), (Some(r.y + r.h), "▀")] {
        let Some(y) = y else { continue };
        if y < c.h && c.lines[y].width <= r.x {
            let mut row = PaneRow::at(c, y, r.x, BACKDROP);
            row.t(&body, &half.repeat(r.w));
        }
    }
    for y in r.y..r.y + r.h {
        if y >= c.h || c.lines[y].width > r.x {
            continue;
        }
        let mut row = PaneRow::at(c, y, r.x, PANEL);
        row.pad(r.x + r.w);
        row.set_bg(BACKDROP);
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// What the loading screen shows: the model, and each step the loader has
/// reported (`chat::progress`), with how long it took.
pub(crate) struct LoadView {
    pub(crate) name: String,
    pub(crate) sub: String,
    pub(crate) since: Instant,
    pub(crate) last: Instant,
    pub(crate) steps: Vec<(String, String, f64)>,
    pub(crate) ram_cache: Option<String>,
    pub(crate) w: usize,
    pub(crate) h: usize,
}

thread_local! {
    pub(crate) static LOADING: RefCell<Option<LoadView>> = const { RefCell::new(None) };
}

/// A loader message, as a step: `(label, detail)`, or `None` to skip it.
pub(crate) fn step_of(msg: &str) -> Option<(String, String)> {
    let m = msg.trim();
    let after = |p: &str| m.strip_prefix(p).map(|s| s.trim().to_string());
    let num = |s: &str| s.split_whitespace().next().unwrap_or("").to_string();
    if m.starts_with("loading ") || m.starts_with("weaver ") || m.starts_with("/help") || m.starts_with("kv:") {
        return None;
    }
    if let Some(r) = after("uploaded ") {
        return Some(("weights to the card".into(), format!("{} tensors", num(&r))));
    }
    if let Some(r) = after("dense half at 4 bits:") {
        return Some(("weights at 4 bits".into(), format!("{} tensors", num(&r))));
    }
    if let Some(r) = after("dense payload on card:") {
        return Some(("4-bit weights on the card".into(), r));
    }
    if let Some(r) = after("dense payload:") {
        return Some(("solved 4-bit weights".into(), num(&r) + " projections"));
    }
    if m.starts_with("device decode: engine ready") {
        return Some(("decode engine on the card".into(), String::new()));
    }
    if let Some(r) = after("kv mirror reserved:") {
        return Some(("KV cache on the card".into(), r));
    }
    if let Some(r) = after("host dense pages released:") {
        return Some(("host copy released to the RAM cache".into(), r));
    }
    if let Some(r) = after("token table file-backed:") {
        return Some(("token table mapped from disk".into(), r));
    }
    if let Some(r) = after("experts: +") {
        if r.contains("ram slots") {
            let gib = r.split('(').nth(1).unwrap_or("").trim_end_matches(')').to_string();
            return Some(("RAM expert cache sized".into(), format!("{gib}, fills as you chat")));
        }
        return Some((format!("experts: {r}"), String::new()));
    }
    if let Some(r) = after("experts:") {
        if let Some(n) = r.strip_suffix(" cache slots") {
            return Some(("expert cache on the card".into(), format!("{} slots", with_commas(n.trim().parse().unwrap_or(0)))));
        }
        return Some((format!("experts: {r}"), String::new()));
    }
    if m.starts_with("GQA") || m.starts_with("depth-mixed") || m.contains(" · 40 layers") {
        return None;
    }
    Some((fit(m, 60), String::new()))
}

/// Start the loading screen for `opts` and route the loader's reports to it.
pub(crate) fn begin_loading(opts: &Opts, w: usize, h: usize) {
    let label = opts.label.clone().unwrap_or_else(|| "model".into());
    let sub = format!(
        "{}  ·  {} context",
        if opts.no_gpu || gpu::device_count() == 0 { "CPU" } else { "GPU" },
        ctx_label(opts.ctx)
    );
    LOADING.with(|l| {
        *l.borrow_mut() = Some(LoadView {
            name: label,
            sub,
            since: Instant::now(),
            last: Instant::now(),
            steps: Vec::new(),
            ram_cache: None,
            w,
            h,
        })
    });
    crate::chat::set_progress(Some(Box::new(|msg: &str| {
        let Some((label, detail)) = step_of(msg) else { return };
        LOADING.with(|l| {
            if let Some(v) = l.borrow_mut().as_mut() {
                let dt = v.last.elapsed().as_secs_f64();
                v.last = Instant::now();
                if label.starts_with("RAM expert cache") {
                    v.ram_cache = Some(detail.clone());
                }
                v.steps.push((label, detail, dt));
            }
        });
        let _ = draw_loading_view();
    })));
    let _ = draw_loading_view();
}

pub(crate) fn end_loading() {
    crate::chat::set_progress(None);
    LOADING.with(|l| *l.borrow_mut() = None);
}

pub(crate) fn draw_loading_view() -> Result<(), String> {
    LOADING.with(|l| {
        let l = l.borrow();
        let Some(v) = l.as_ref() else { return Ok(()) };
        let (w, h) = Terminal::size();
        let _ = (v.w, v.h);
        let pal = Palette::new();
        let mut c = Canvas::new(w, h, pal);
        let cw = w.saturating_sub(8).min(76);
        let x = w.saturating_sub(cw) / 2;
        {
            let mut row = PaneRow::at(&mut c, 1, 4.min(w), BACKDROP);
            row.t(ACCENT_BOLD, "weaver");
            row.t(GRAY, &format!("   {}", fit(&v.name, w.saturating_sub(30))));
            let t = format!("loading  ·  {:.1} s", v.since.elapsed().as_secs_f64());
            let tx = w.saturating_sub(4 + width(&t));
            if tx > row.width() {
                row.pad(tx);
                row.t(FAINT, &t);
            }
        }
        let shown = v.steps.len().min(h.saturating_sub(16));
        let block_h = 3 + shown + 2 + 4;
        let mut y = h.saturating_sub(block_h) / 2;
        let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
        row.t(TEXT_BOLD, &fit(&v.name, cw));
        y += 1;
        let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
        row.t(GRAY, &fit(&v.sub, cw));
        y += 2;
        let first = v.steps.len() - shown;
        for (k, (label, detail, dt)) in v.steps[first..].iter().enumerate() {
            let last = first + k + 1 == v.steps.len();
            let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
            row.t(if last { TEXT } else { FAINT }, if last { "▸ " } else { "✓ " });
            row.t(if last { TEXT } else { GRAY }, &fit(label, cw.saturating_sub(30)));
            let d = fit(detail, 22);
            let tail = format!("{:>5.1} s", dt);
            let dx = (x + cw).saturating_sub(width(&tail) + 2 + width(&d));
            if dx > row.width() + 1 {
                row.pad(dx);
                row.t(GRAY, &d);
            }
            row.pad((x + cw).saturating_sub(width(&tail)));
            row.t(FAINT, &tail);
            y += 1;
        }
        if v.steps.is_empty() {
            let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
            row.t(FAINT, "▸ reading the checkpoint");
            y += 1;
        }
        y += 1;
        // The card as it fills.
        if let Some((free, total)) = gpu::mem_info().filter(|_| gpu::resident() > 0 || !v.steps.is_empty()) {
            let used = (total - free).max(0) as u64;
            let total = total.max(1) as u64;
            let value = format!("{} / {} GB", gb(used), gb(total));
            let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
            row.t(GRAY, "card ");
            row.pad(x + 6);
            let bw = cw.saturating_sub(8 + width(&value));
            bar(&mut row, bw, total, &[(used, INK_WEIGHTS)]);
            row.pad((x + cw).saturating_sub(width(&value)));
            row.t(GRAY, &value);
            y += 1;
        }
        if let Some(rc) = &v.ram_cache {
            let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
            row.t(GRAY, "RAM  ");
            row.pad(x + 6);
            row.t(FAINT, &fit(&format!("cache {rc}"), cw.saturating_sub(6)));
            y += 1;
        }
        y += 1;
        let mut row = PaneRow::at(&mut c, y, x, BACKDROP);
        row.t(FAINT, &fit("The first replies fill the expert cache, so they are the slowest.", cw));
        let mut row = PaneRow::at(&mut c, h.saturating_sub(2), 4.min(w), BACKDROP);
        row.t(FAINT, "ctrl-c cancels");
        c.render()
    })
}
