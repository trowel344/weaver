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
    // A Hugging Face cache folder: `models--Qwen--Qwen2.5-0.5B-Instruct`.
    let name = match name.strip_prefix("models--") {
        Some(rest) => rest.rsplit("--").next().unwrap_or(rest),
        None => name,
    };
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
    let (family, variant) = match parts.iter().position(|t| is_sized(t) || is_quant(t)) {
        Some(i) if i > 0 => (parts[..i].join(" "), parts[i..].join("-")),
        _ => (name.to_string(), String::new()),
    };
    (spaced_version(&family), variant)
}

/// `Qwen3` -> `Qwen 3`, `Qwen2.5` -> `Qwen 2.5`: a capitalised word that runs
/// into its version number. `SmolLM2` (an acronym before the digit) and
/// lower-case directory names are left as they are.
fn spaced_version(family: &str) -> String {
    family
        .split(' ')
        .map(|word| {
            let cut = word.find(|c: char| c.is_ascii_digit());
            match cut {
                Some(i) if i >= 2
                    && word.starts_with(|c: char| c.is_ascii_uppercase())
                    && word[..i].chars().last().is_some_and(|c| c.is_ascii_lowercase())
                    && word[i..].chars().all(|c| c.is_ascii_digit() || c == '.') =>
                {
                    format!("{} {}", &word[..i], &word[i..])
                }
                _ => word.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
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
    opts.dense.clone().or_else(|| opts.model.clone()).map(|p| absolute(&p))
}

pub(crate) fn entry_key(e: &ModelEntry) -> PathBuf {
    e.packed.as_ref().map(|(d, _)| d.clone()).unwrap_or_else(|| e.path.clone())
}

/// A path as the runs file keeps it: absolute, links resolved, so a run
/// started from the repository (`target/ornith35b/dense`) and the start
/// screen's entry for the same checkpoint agree.
pub(crate) fn absolute(p: &Path) -> PathBuf {
    fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// This entry's last run, if one was kept.
pub(crate) fn last_run(runs: &HashMap<PathBuf, (f64, usize)>, e: &ModelEntry) -> Option<(f64, usize)> {
    let k = entry_key(e);
    runs.get(&k).or_else(|| if k.is_relative() { runs.get(&absolute(&k)) } else { None }).copied()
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
            let p = absolute(Path::new(it.next()?));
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

/// Models taken off the list with `h`: one checkpoint path per line.
fn hidden_file() -> PathBuf {
    crate::locate::cache_root().join("hidden-models.txt")
}

pub(crate) fn hidden_keys() -> std::collections::HashSet<PathBuf> {
    fs::read_to_string(hidden_file())
        .map(|t| t.lines().filter(|l| !l.trim().is_empty()).map(|l| absolute(Path::new(l.trim()))).collect())
        .unwrap_or_default()
}

pub(crate) fn save_hidden(keys: &std::collections::HashSet<PathBuf>) {
    let path = hidden_file();
    if keys.is_empty() {
        let _ = fs::remove_file(&path);
        return;
    }
    if let Some(dir) = path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    let mut out: Vec<String> = keys.iter().map(|k| absolute(k).display().to_string()).collect();
    out.sort();
    let _ = fs::write(&path, out.join("\n") + "\n");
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

impl Group {
    /// The heading without the key hints, for `weaver models`.
    pub(crate) fn plain_title(self) -> &'static str {
        match self {
            Group::Chat => "Chat",
            Group::Base => "Base (completion only)",
            Group::Import => "To import (weaver import, or pick it in weaver)",
            Group::Other => "Cannot load",
            Group::Action => "",
        }
    }
}

/// Models whose name has every word of `query` in it (case, spaces, dots and
/// dashes ignored), best first. When some of them match word for word (each
/// query word starts a word of the name: `ornith 35b` in `Ornith 1.5 35B-A3B`,
/// not in `ornith35b gguf`) and are ready to run, only those are returned, so
/// a name that is clear enough starts straight away.
pub(crate) fn find_models(models: &[ModelEntry], query: &str) -> Vec<usize> {
    let norm = |s: &str| s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let words: Vec<String> = query.split(|c: char| c.is_whitespace()).map(norm).filter(|w| !w.is_empty()).collect();
    if words.is_empty() {
        return Vec::new();
    }
    let hay = |e: &ModelEntry| {
        let file = e.path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
        format!("{} {} {}", norm(&display_name(&e.name)), norm(&e.name), norm(&file))
    };
    // Each query word that begins one of the name's own words.
    // Words of the name split at spaces, dashes and dots-between-words, so
    // `0.5B` stays one word (`05b`) and `0.5b` in a query can match it whole.
    let whole = |e: &ModelEntry| {
        let shown = display_name(&e.name);
        let parts: Vec<String> = shown.split(|c: char| c.is_whitespace() || matches!(c, '-' | '_' | '·')).map(norm).filter(|p| !p.is_empty()).collect();
        words.iter().filter(|w| parts.iter().any(|p| p.starts_with(w.as_str()))).count()
    };
    let ready = |e: &ModelEntry| !(e.gguf || e.import_name.is_some()) && e.info.is_ok();
    let mut all: Vec<(usize, usize, bool)> = display_order(models)
        .into_iter()
        .enumerate()
        .filter(|&(_, i)| !models[i].custom && words.iter().all(|w| hay(&models[i]).contains(w.as_str())))
        .map(|(rank, i)| (i, rank, ready(&models[i])))
        .collect();
    let q = norm(query);
    if let Some(&(exact, _, _)) = all.iter().find(|(i, _, _)| norm(&display_name(&models[*i].name)) == q || norm(&models[*i].name) == q) {
        return vec![exact];
    }
    let clear: Vec<usize> = all.iter().filter(|(i, _, r)| *r && whole(&models[*i]) == words.len()).map(|(i, _, _)| *i).collect();
    if !clear.is_empty() {
        return clear;
    }
    all.sort_by_key(|&(i, rank, r)| (!r, words.len() - whole(&models[i]), rank));
    all.into_iter().map(|(i, _, _)| i).collect()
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

/// How one stretch of a bar is drawn.
#[derive(Clone, Copy)]
pub(crate) enum Ink {
    /// A solid block in this colour.
    Solid(Rgb),
    /// The empty track.
    Track,
    /// Room held back (the RAM kept free): a hatch over the track.
    Hatch,
}

/// One row of the model panel: text at columns, a bar, or a dashed outline.
#[derive(Default)]
pub(crate) struct PanelLine {
    pub(crate) segs: Vec<(usize, String, String)>,
    pub(crate) bar: Option<(u64, Vec<(u64, Ink)>)>,
    pub(crate) dashed: bool,
}

impl PanelLine {
    fn text(segs: Vec<(usize, &str, String)>) -> PanelLine {
        PanelLine { segs: segs.into_iter().map(|(x, c, t)| (x, c.to_string(), t)).collect(), ..Default::default() }
    }
    fn bar(total: u64, segs: Vec<(u64, Ink)>) -> PanelLine {
        PanelLine { bar: Some((total, segs)), ..Default::default() }
    }
    /// `left` at the start, `right` flush with the end of `w`.
    fn split(w: usize, left: (&str, &str), right: (&str, String)) -> PanelLine {
        let rx = w.saturating_sub(width(&right.1));
        PanelLine::text(vec![(0, left.0, left.1.to_string()), (rx, right.0, right.1)])
    }
    /// A legend: `▪ label` pairs, each square in its segment's colour.
    fn legend(items: &[(Option<Rgb>, String)], w: usize) -> PanelLine {
        let mut segs = Vec::new();
        let mut x = 0;
        for (ink, text) in items {
            if x + width(text) + 2 > w {
                break;
            }
            if let Some(ink) = ink {
                segs.push((x, motion::fg(*ink), "▪".to_string()));
                x += 2;
            }
            segs.push((x, FAINT.to_string(), text.clone()));
            x += width(text) + 2;
        }
        PanelLine { segs, ..Default::default() }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Row {
    Heading(Group),
    Gap,
    /// Air between two models when the list has room for it; it also carries
    /// the half-row edges of the selection.
    Spacer,
    Model(usize),
}

fn list_rows(models: &[ModelEntry], spaced: bool) -> Vec<Row> {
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
        if spaced {
            rows.push(Row::Spacer);
        }
        rows.push(Row::Model(i));
    }
    if spaced {
        rows.push(Row::Spacer);
    }
    rows
}

const INK_DENSE: Rgb = (214, 216, 220);
const INK_KV: Rgb = (154, 158, 166);
const INK_HOT: Rgb = (110, 114, 122);
const INK_RAM: Rgb = (74, 77, 84);
const TRACK_RGB: Rgb = (30, 31, 35);

/// Write `text` at column `x` of a row, in `code`.
fn put(row: &mut PaneRow, x: usize, code: &str, text: &str) {
    row.pad(x);
    row.t(code, text);
}

/// A bar of `w` cells from the row's current column: each segment takes its
/// share of `total`, solid segments are set apart by a one-cell gap in the
/// panel's fill, and whatever is left is track. Drawn with background colour,
/// so the blocks have no seams between cells.
fn bar(row: &mut PaneRow, w: usize, total: u64, segs: &[(u64, Ink)]) {
    if w == 0 || total == 0 {
        return;
    }
    let x0 = row.width();
    let end = x0 + w;
    let colour = row.colour();
    let mut used = 0usize;
    let live: Vec<(u64, Ink)> = segs.iter().copied().filter(|s| s.0 > 0).collect();
    for (k, (b, ink)) in live.iter().enumerate() {
        if used >= w {
            break;
        }
        let cells = (((*b as f64 / total as f64) * w as f64).round() as usize).max(1).min(w - used);
        let next_solid = matches!(live.get(k + 1), Some((_, Ink::Solid(_))));
        let gap = usize::from(matches!(ink, Ink::Solid(_)) && next_solid && cells > 1 && used + cells < w);
        let to = x0 + used + cells - gap;
        match ink {
            Ink::Solid(c) if colour => {
                row.set_bg(&motion::bg(*c));
                row.pad(to);
            }
            Ink::Solid(c) => row.t(&motion::fg(*c), &"█".repeat(cells - gap)),
            Ink::Track => {
                row.set_bg(&motion::bg(TRACK_RGB));
                row.pad(to);
            }
            Ink::Hatch => {
                row.set_bg(&motion::bg(TRACK_RGB));
                row.t(&motion::fg((58, 60, 66)), &"╱".repeat(cells - gap));
            }
        }
        row.set_bg(PANEL);
        if gap == 1 {
            row.pad(to + 1);
        }
        used += cells;
    }
    if used < w {
        if colour {
            row.set_bg(&motion::bg(TRACK_RGB));
            row.pad(end);
        } else {
            row.t(BORDER, &"─".repeat(w - used));
        }
    }
    row.set_bg(PANEL);
}

fn gb(b: u64) -> String {
    format!("{:.1}", b as f64 / (1u64 << 30) as f64)
}

/// The machine, for the header: `(label, value)` for the GPU and its memory,
/// RAM, and free disk where the models live.
fn machine_parts(cuda: bool) -> Vec<(String, String)> {
    let m = machine();
    let mut parts = Vec::new();
    if cuda {
        match (&m.gpu, m.vram) {
            (Some(name), Some(v)) => parts.push((short_gpu(name), format!("{} GB", gb_round(v)))),
            (None, Some(v)) => parts.push(("GPU".into(), format!("{} GB", gb_round(v)))),
            _ => parts.push(("GPU".into(), String::new())),
        }
    } else {
        parts.push(("CPU only".into(), String::new()));
    }
    if let Some(r) = m.ram {
        parts.push(("RAM".into(), format!("{} GB", gb_round(r))));
    }
    let lib = crate::gguf_import::library_dir();
    let at = lib.ancestors().find(|a| a.is_dir()).map(Path::to_path_buf).unwrap_or_default();
    if let Some(free) = crate::doctor::free_bytes(&at) {
        let kind = match crate::doctor::media(&at) {
            Some("NVMe SSD") => "NVMe",
            Some("SSD") => "SSD",
            _ => "disk",
        };
        parts.push((kind.into(), format!("{} GB free", gb_round(free))));
    }
    parts
}

fn gb_round(b: u64) -> String {
    let g = b as f64 / (1u64 << 30) as f64;
    if g >= 10.0 { format!("{g:.0}") } else { format!("{g:.1}") }
}

fn short_gpu(name: &str) -> String {
    let n = name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ");
    n.strip_suffix(" GPU").unwrap_or(n).to_string()
}

pub(crate) fn speed_label(tok_s: f64) -> String {
    format!("{tok_s:.0} tok/s")
}

/// The bytes of a mixture of experts that are not experts (attention, norms,
/// the token table), where the checkpoint keeps them apart: a packed model's
/// solved 4-bit payload, or Inkling's directory beside its `-nat.bin`.
/// Measured once per path; `None` where it is not known.
fn dense_part(e: &ModelEntry, info: &ModelInfo) -> Option<u64> {
    thread_local! {
        static SEEN: RefCell<HashMap<PathBuf, Option<u64>>> = RefCell::new(HashMap::new());
    }
    let key = entry_key(e);
    if let Some(v) = SEEN.with(|s| s.borrow().get(&key).copied()) {
        return v;
    }
    let v = if let Some((dense, _)) = &e.packed {
        // The dense half goes to the card at 4 bits: its solved payload is
        // what sits there. Without one the size on the card is not known yet.
        fs::metadata(dense.join("dense_payload.wvq4")).map(|m| m.len()).ok().filter(|b| *b > 0 && *b < info.bytes)
    } else {
        let name = e.path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let nat = fs::metadata(e.path.with_file_name(format!("{name}-nat.bin"))).map(|m| m.len()).unwrap_or(0);
        (nat > 0 && nat < info.bytes).then(|| info.bytes - nat)
    };
    SEEN.with(|s| s.borrow_mut().insert(key, v));
    v
}

/// `MoE · 256 experts · hybrid SSM` and `GQA + GatedDeltaNet` as words.
fn describe(info: &ModelInfo) -> (String, String) {
    let first = match info.arch.strip_prefix("MoE · ") {
        Some(rest) => {
            let n = rest.split_whitespace().next().unwrap_or("?");
            if info.active > 0 {
                format!("mixture of experts  ·  {n} experts, {} active", info.active)
            } else {
                format!("mixture of experts  ·  {n} experts")
            }
        }
        None => format!("dense  ·  {} parameters", params_label(params_billions(info))),
    };
    let attn = if info.attention.contains("GatedDeltaNet") || info.arch.contains("hybrid SSM") {
        "hybrid attention"
    } else if info.attention.contains("sliding") {
        "sliding-window attention"
    } else if info.attention.starts_with("MLA") {
        "latent attention"
    } else {
        "grouped-query attention"
    };
    (first, format!("{attn}  ·  {}", if info.instruct { "chat" } else { "base, no chat template" }))
}

impl Setup {
    /// The selection's fill, with its key-press pulse.
    fn sel_rgb(&self) -> Rgb {
        mix(mix(RAISED_RGB, (74, 77, 84), self.thump.level()), (92, 95, 102), self.press.level())
    }

    /// The start screen.
    pub(crate) fn render_home(&self, c: &mut Canvas, w: usize, h: usize) {
        // With the panel, the list is only names and sizes, so it stays
        // narrow and sits beside the panel as one block in the middle of the
        // window; the panel carries where the selected model runs and how fast.
        let room = w.saturating_sub(8).min(150);
        let panel_w = if room >= 96 { (room * 42 / 100).clamp(44, 54) } else { 0 };
        let gap = if panel_w > 0 { 6 } else { 0 };
        let list_w = if panel_w > 0 { (room - panel_w - gap).min(56) } else { room };
        let content_w = list_w + gap + panel_w;
        let x0 = w.saturating_sub(content_w) / 2;
        let px = x0 + list_w + gap;
        let top = 3usize;
        let bottom = h.saturating_sub(4); // last content row
        let sel = self.model_sel;

        // Header: the name and build on the left, the machine on the right,
        // labels quiet and values bright.
        {
            let parts = machine_parts(self.cuda);
            let text_w: usize = parts.iter().map(|(k, v)| width(k) + 1 + width(v)).sum::<usize>() + 4 * parts.len().saturating_sub(1);
            let mut row = PaneRow::at(c, 1, x0, BACKDROP);
            row.t(ACCENT_BOLD, "weaver");
            row.t(FAINT, &format!("   {}", env!("CARGO_PKG_VERSION")));
            let rx = (x0 + content_w).saturating_sub(text_w);
            if rx > row.width() + 2 {
                row.pad(rx);
                for (k, (label, value)) in parts.iter().enumerate() {
                    if k > 0 {
                        row.t(FAINT, "    ");
                    }
                    row.t(GRAY, label);
                    if !value.is_empty() {
                        row.t(TEXT, &format!(" {value}"));
                    }
                }
            }
        }

        // Columns: mark, name, size, where it runs, last run.
        // Beside the panel the list is names and sizes; alone, it keeps the
        // columns the panel would have shown.
        let show_last = panel_w == 0 && list_w >= 60;
        let show_runs = panel_w == 0 && list_w >= 50;
        let last_w = if show_last { 10 } else { 0 };
        let runs_w = if show_runs { 18 } else { 0 };
        let size_w = 9;
        let name_w = list_w.saturating_sub(2 + size_w + runs_w + last_w + 1);
        let col_size = x0 + 2 + name_w + 1;
        let col_runs = col_size + size_w;
        let col_last_end = x0 + list_w;

        let ctx = self.opts.ctx;
        let runs = &self.runs;
        // Rows below the header and its rule. Models keep a row of air between
        // them, and a list longer than the window scrolls with the selection
        // rather than packing tight; only a very short window packs them.
        let avail = bottom.saturating_sub(top + 2) + 1;
        let rows = list_rows(&self.models, avail >= 12);
        let sel_row = rows.iter().position(|r| *r == Row::Model(sel)).unwrap_or(0);
        let start = if rows.len() <= avail { 0 } else { sel_row.saturating_sub(avail / 2).min(rows.len() - avail) };
        // Where rows are cut off, the edge row says how many models are past it.
        let models_in = |r: &[Row]| r.iter().filter(|r| matches!(r, Row::Model(_))).count();
        let above = if start > 0 { models_in(&rows[..=start.min(rows.len() - 1)]) } else { 0 };
        let end = (start + avail).min(rows.len());
        // The "more" line keeps a row of air above it: the last two rows go.
        let below = if end < rows.len() { models_in(&rows[end.saturating_sub(2)..]) } else { 0 };
        let sel_fill = self.sel_rgb();
        // Each model's place in the list, for how far it is from the selection.
        let order_pos: HashMap<usize, usize> = display_order(&self.models).into_iter().enumerate().map(|(k, i)| (i, k)).collect();

        // Draw the list and the panel row by row, left first.
        let pad = 3;
        let panel = self.panel_lines(panel_w.saturating_sub(2 * pad), ctx);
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
            } else if li == 1 {
                row.t(BORDER, &"─".repeat(list_w));
            } else if li == 2 && above > 0 {
                put(&mut row, x0 + 2, FAINT, &format!("↑ {above} more"));
            } else if li + 1 == avail + 2 && below > 0 {
                put(&mut row, x0 + 2, FAINT, &format!("↓ {below} more"));
            } else if li == avail && below > 0 {
                // Air above the "more" line.
            } else if let Some(k) = (start + li).checked_sub(2) {
                match rows.get(k).copied() {
                    Some(Row::Heading(g)) => put(&mut row, x0, LABEL, &fit(g.title(), list_w)),
                    Some(Row::Model(i)) => {
                        let d = order_pos.get(&i).zip(order_pos.get(&sel)).map(|(a, b)| a.abs_diff(*b)).unwrap_or(0);
                        let fade = 0.7 * (d as f64 / 4.0).min(1.0).powf(0.8);
                        self.model_row(&mut row, i, x0, list_w, name_w, col_size, col_runs, col_last_end, show_runs, show_last, runs, ctx, fade);
                        self.hits.borrow_mut().push(Hit { y, x0, x1: x0 + list_w, act: Act::Model(i) });
                    }
                    Some(Row::Spacer) => {
                        // The selection's soft top and bottom edges.
                        let half = if rows.get(k + 1) == Some(&Row::Model(sel)) {
                            Some("▄")
                        } else if k > 0 && rows.get(k - 1) == Some(&Row::Model(sel)) {
                            Some("▀")
                        } else {
                            None
                        };
                        if let Some(half) = half.filter(|_| row.colour()) {
                            row.t(&motion::fg(sel_fill), &half.repeat(list_w));
                        }
                    }
                    Some(Row::Gap) | None => {}
                }
            }
            row.pad(x0 + list_w);
            // The panel, on its own raised fill.
            if panel_w > 0 {
                row.set_bg(BACKDROP);
                row.pad(px);
                row.set_bg(PANEL);
                row.pad(px + pad);
                if let Some(line) = panel.get(y - top) {
                    for (dx, code, text) in &line.segs {
                        put(&mut row, px + pad + dx, code, text);
                    }
                    if let Some((total, segs)) = &line.bar {
                        bar(&mut row, panel_w.saturating_sub(2 * pad), *total, segs);
                    }
                    if line.dashed {
                        row.t(&motion::fg((58, 60, 66)), &"╌".repeat(panel_w.saturating_sub(2 * pad)));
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
        key_hints(
            c,
            &mut self.hits.borrow_mut(),
            h.saturating_sub(2),
            x0,
            content_w,
            &[
                ("↑↓", "choose", Key::Up),
                ("↵", "start", Key::Enter),
                ("s", "settings", Key::Char('s')),
                ("o", "open a folder", Key::Char('o')),
                ("r", "rescan", Key::Char('r')),
                ("h", "hide", Key::Char('h')),
                ("q", "quit", Key::Char('q')),
            ],
        );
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
        fade: f64,
    ) {
        // Rows further from the selection recede toward the backdrop.
        let ink = |style: &str| tint(style, BACKDROP_RGB, fade);
        let e = &self.models[i];
        let selected = i == self.model_sel;
        let bg = if selected {
            motion::bg(self.sel_rgb())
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
            row.t(&ink(if selected { TEXT_BOLD } else { FAINT }), "+ open a folder…");
            row.pad(x0 + list_w);
            row.set_bg(BACKDROP);
            return;
        }
        let (fam, var) = pretty_name(&e.name);
        let fam_w = width(&fam).min(name_w);
        let base = group_of(e) != Group::Chat;
        row.t(&ink(if selected { TEXT_BOLD } else if base { GRAY } else { TEXT }), &fit(&fam, name_w));
        if !var.is_empty() && fam_w + 1 < name_w {
            row.t(FAINT, " ");
            row.t(&ink(if selected { GRAY } else { FAINT }), &fit(&var, name_w - fam_w - 1));
        }
        match &e.info {
            Ok(info) => {
                put(row, col_size, &ink(GRAY), &human_bytes(info.bytes));
                if show_runs {
                    let text = if e.gguf || e.import_name.is_some() {
                        "import first".to_string()
                    } else {
                        plan_for(e, info, ctx.min(info.max_ctx.unwrap_or(ctx)), self.cuda, self.ram_cache).runs_on().to_string()
                    };
                    put(row, col_runs, &ink(GRAY), &text);
                }
            }
            Err(_) => {
                if let Some(m) = fs::metadata(&e.path).ok().filter(|m| m.is_file()) {
                    put(row, col_size, &ink(GRAY), &human_bytes(m.len()));
                }
                if show_runs {
                    let why = if e.gguf || e.import_name.is_some() { "import first" } else { "see details" };
                    put(row, col_runs, &ink(FAINT), why);
                }
            }
        }
        if show_last {
            let (text, style) = match last_run(runs, e) {
                Some((t, _)) => (speed_label(t), if selected { TEXT_BOLD } else { TEXT }),
                None => ("—".to_string(), FAINT),
            };
            put(row, col_last_end.saturating_sub(width(&text)), &ink(style), &text);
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
        out.push(PanelLine::text(vec![(0, TEXT_BOLD, fit(&display_name(&e.name), w))]));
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
        let (mut what, how) = describe(info);
        // Too wide for the panel: the counts say it on their own.
        if width(&what) > w {
            what = what.replacen("mixture of experts  ·  ", "", 1);
        }
        for l in wrap(&what, w).into_iter().chain(wrap(&how, w)) {
            out.push(PanelLine::text(vec![(0, GRAY, l)]));
        }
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
        out.push(blank());
        if !p.cpu {
            let used = p.card_weights + p.card_kv;
            out.push(PanelLine::split(w, (TEXT, "card"), (GRAY, format!("{} of {} GB", gb(used), gb(p.vram)))));
            let dense = if moe { dense_part(e, info).map(|d| d.min(p.card_weights)) } else { None };
            let (segs, legend) = match dense {
                Some(d) => (
                    vec![(g(d), Ink::Solid(INK_DENSE)), (g(p.card_kv), Ink::Solid(INK_KV)), (g(p.card_weights - d), Ink::Solid(INK_HOT))],
                    vec![
                        (Some(INK_DENSE), format!("dense {}", gb(d))),
                        (Some(INK_KV), format!("kv {}", gb(p.card_kv))),
                        (Some(INK_HOT), format!("experts {}", gb(p.card_weights - d))),
                    ],
                ),
                None => (
                    vec![(g(p.card_weights), Ink::Solid(INK_DENSE)), (g(p.card_kv), Ink::Solid(INK_KV))],
                    vec![
                        (Some(INK_DENSE), format!("{} {}", if moe { "weights + hot experts" } else { "weights" }, gb(p.card_weights))),
                        (Some(INK_KV), format!("kv {}", gb(p.card_kv))),
                    ],
                ),
            };
            out.push(PanelLine::bar(p.vram, segs));
            out.push(PanelLine::legend(&legend, w));
            out.push(blank());
        }
        let held = crate::budget::RAM_TIER_HEADROOM;
        let ram_note = if p.cpu {
            format!("{} of {} GB", gb(info.bytes.min(p.ram)), gb_round(p.ram))
        } else if p.ram_cache > 0 {
            format!("{} of {} GB  ·  {} GB kept free", gb(p.ram_cache), gb_round(p.ram), gb_round(held))
        } else if moe && !self.ram_cache {
            "cache off (settings)".to_string()
        } else {
            "not needed".to_string()
        };
        out.push(PanelLine::split(w, (TEXT, "RAM"), (GRAY, ram_note)));
        let ram_total = p.ram.max(1);
        if p.cpu {
            out.push(PanelLine::bar(ram_total, vec![(g(info.bytes.min(p.ram)), Ink::Solid(INK_HOT))]));
        } else if p.ram_cache > 0 {
            let rest = ram_total.saturating_sub(p.ram_cache + held);
            out.push(PanelLine::bar(ram_total, vec![(g(p.ram_cache), Ink::Solid(INK_RAM)), (rest, Ink::Track), (held, Ink::Hatch)]));
            let how = if self.cpu_experts { "computed on the CPU" } else { "copied to the card" };
            out.push(PanelLine::legend(&[(Some(INK_RAM), format!("warm experts {}", gb(p.ram_cache))), (None, how.to_string())], w));
        }
        out.push(blank());
        let ssd_note = if p.ssd > 0 { format!("{} GB, read on demand", gb(p.ssd)) } else { "nothing read while it runs".to_string() };
        out.push(PanelLine::split(w, (TEXT, "SSD"), (GRAY, ssd_note)));
        if p.ssd > 0 {
            out.push(PanelLine { dashed: true, ..Default::default() });
        }
        out.push(blank());
        out.push(blank());

        let vx = 12;
        let fact = |k: &str, v: String| PanelLine::text(vec![(0usize, GRAY, k.to_string()), (vx, TEXT, fit(&v, w.saturating_sub(vx)))]);
        let max = info.max_ctx.map(ctx_label).unwrap_or_else(|| "?".into());
        out.push(fact("context", format!("{} of {max}", ctx_label(ctx))));
        let speed = match last_run(&self.runs, e) {
            Some((t, c)) if c > 0 => format!("{} at {} context", speed_label(t), ctx_label(c)),
            Some((t, _)) => speed_label(t),
            None => "not run here yet".to_string(),
        };
        out.push(fact("last run", speed));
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
                // The row selects; the value's halves step it down and up
                // when it has `◂ ▸`, and act like Enter when it does not.
                let vw = width(value);
                let vx = (x + sw).saturating_sub(3 + vw);
                let mut hits = self.hits.borrow_mut();
                hits.push(Hit { y, x0: x, x1: x + sw, act: Act::Setting(idx, 0) });
                if value.starts_with('◂') {
                    hits.push(Hit { y, x0: vx.saturating_sub(2), x1: vx + vw / 2, act: Act::Setting(idx, -1) });
                    hits.push(Hit { y, x0: vx + vw / 2, x1: x + sw, act: Act::Setting(idx, 1) });
                } else if !editing {
                    hits.push(Hit { y, x0: vx.saturating_sub(2), x1: x + sw, act: Act::Setting(idx, 2) });
                }
                drop(hits);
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
        key_hints(
            c,
            &mut self.hits.borrow_mut(),
            h.saturating_sub(2),
            x,
            sw,
            &[("↑↓", "choose", Key::Up), ("←→", "change", Key::Up), ("↵", "edit", Key::Enter), ("esc", "done", Key::Esc)],
        );
    }

    /// The sheet's groups: `(title, [(name, note, value)])`, in the order
    /// [`SHEET_ROWS`] numbers them.
    pub(crate) fn sheet_rows(&self) -> Vec<(&'static str, Vec<(&'static str, String, String)>)> {
        let ctx_note = match self.models.get(self.model_sel).and_then(|m| m.info.as_ref().ok()).and_then(|i| i.max_ctx) {
            Some(max) => format!("it can remember up to {}", ctx_label(max)),
            None => "how much of the chat it remembers".to_string(),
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
                ("Thinking", "think it through before answering".into(), toggle(!self.opts.no_think)),
                ("Temperature", "low = predictable, high = creative".into(), format!("◂ {:.2} ▸", self.opts.temperature)),
                ("Top-p", "lower = safer word choices".into(), format!("◂ {:.2} ▸", self.opts.top_p)),
                ("Reply limit", "longest reply, in tokens (~¾ word)".into(), format!("◂ {} ▸", with_commas(self.opts.max_new))),
                ("System prompt", "↵ to edit".into(), system),
            ]),
            ("MEMORY", vec![
                ("Context", ctx_note, format!("◂ {} ▸", ctx_label(self.opts.ctx))),
                ("RAM cache", "use spare RAM to run faster".into(), ram),
                ("CPU experts", "let the CPU help with what's in RAM".into(), toggle(self.cpu_experts)),
            ]),
            ("RUN", vec![
                ("Device", "GPU is fast, CPU works anywhere".into(), device.to_string()),
                ("Seed", "same seed, same reply; ↵ sets it".into(), if self.seed_fixed { self.opts.seed.to_string() } else { "random".into() }),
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
// Clicks
// ---------------------------------------------------------------------------

/// What a click on a stretch of the screen does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Act {
    /// Select this model; a click on the selected one starts it.
    Model(usize),
    /// Select this setting; `-1` / `1` also step it (the `◂` and `▸` halves of
    /// its value), `2` (a value with no steps) acts like Enter, and `0` (the
    /// rest of the row) acts like Enter on a row already selected.
    Setting(usize, i8),
    /// The same as pressing this key (the key hints along the bottom).
    Press(Key),
}

/// A clickable stretch: row `y`, columns `x0..x1`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub(crate) y: usize,
    pub(crate) x0: usize,
    pub(crate) x1: usize,
    pub(crate) act: Act,
}

/// Key hints along the bottom, each one clickable: `(key, what, press)`.
/// The last item sits flush right.
fn key_hints(c: &mut Canvas, hits: &mut Vec<Hit>, y: usize, x0: usize, w: usize, items: &[(&str, &str, Key)]) {
    let Some(((lk, lv, lkey), rest)) = items.split_last() else { return };
    let mut row = PaneRow::at(c, y, x0, BACKDROP);
    for (k, v, key) in rest {
        let at = row.width();
        row.t(TEXT, k);
        row.t(FAINT, &format!(" {v}    "));
        // Arrows are a hint, not a button.
        if !matches!(key, Key::Up | Key::Down) {
            hits.push(Hit { y, x0: at.saturating_sub(2), x1: row.width() - 2, act: Act::Press(*key) });
        }
    }
    let last = format!("{lk} {lv}");
    let qx = (x0 + w).saturating_sub(width(&last));
    if qx > row.width() {
        row.pad(qx);
        row.t(TEXT, lk);
        row.t(FAINT, &format!(" {lv}"));
        hits.push(Hit { y, x0: qx, x1: qx + width(&last), act: Act::Press(*lkey) });
    }
}

impl Setup {
    /// What a mouse report does here, as a key for the key loop to handle; or
    /// `None` when it only moved the selection (or did nothing).
    pub(crate) fn click(&mut self, m: Mouse) -> Option<Key> {
        match m.kind {
            MouseKind::WheelUp => return Some(Key::Up),
            MouseKind::WheelDown => return Some(Key::Down),
            MouseKind::Other | MouseKind::Drag | MouseKind::Release => return None,
            MouseKind::Click => {}
        }
        let hit = self.hits.borrow().iter().rev().find(|h| h.y == m.y && (h.x0..h.x1).contains(&m.x)).copied()?;
        match hit.act {
            Act::Press(k) => Some(k),
            Act::Model(i) if self.tab == Tab::Models => {
                if i == self.model_sel {
                    Some(Key::Enter)
                } else {
                    self.model_sel = i;
                    None
                }
            }
            Act::Setting(i, part) if self.tab == Tab::Settings => {
                let was = self.settings_sel == i;
                self.settings_sel = i;
                match part {
                    -1 => Some(Key::Left),
                    1 => Some(Key::Right),
                    2 => Some(Key::Enter),
                    _ if was => Some(Key::Enter),
                    _ => None,
                }
            }
            _ => None,
        }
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
            bar(&mut row, bw, total, &[(used, Ink::Solid(INK_DENSE))]);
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
