#![allow(unused_imports)]
use super::*;

mod render;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tab {
    /// The start screen: the model list and the selected model's plan.
    Models,
    /// The settings sheet.
    Settings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceChoice {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditKind {
    CustomPath,
    System,
    Seed,
}

pub(crate) struct Setup {
    pub(crate) opts: Opts,
    pub(crate) tab: Tab,
    pub(crate) models: Vec<ModelEntry>,
    pub(crate) model_sel: usize,
    pub(crate) settings_sel: usize,
    pub(crate) device: DeviceChoice,
    pub(crate) cuda: bool,
    pub(crate) edit: Option<EditKind>,
    pub(crate) input: Vec<char>,
    pub(crate) cursor: usize,
    pub(crate) status: Option<(String, bool)>,
    /// Each checkpoint's last measured speed here (`home::record_run`).
    pub(crate) runs: std::collections::HashMap<PathBuf, (f64, usize)>,
    /// The RAM expert tier and CPU experts, as the settings sheet has them;
    /// applied to the environment when a model starts.
    pub(crate) ram_cache: bool,
    pub(crate) cpu_experts: bool,
    /// The seed was set by hand; otherwise each start draws a new one.
    pub(crate) seed_fixed: bool,
    /// Haptics: the selection thumps bright and settles (`thump`), the row it
    /// left fades out behind it (`trail`, at `trail_from`), Enter flashes the
    /// row (`press`), a changed value nudges (`nudge`), a new screen pulses.
    pub(crate) thump: Pulse,
    pub(crate) trail: Pulse,
    pub(crate) trail_from: Option<usize>,
    pub(crate) press: Pulse,
    pub(crate) nudge: Pulse,
    pub(crate) tab_pulse: Pulse,
    /// When the panel last changed checkpoint: its bars spring up from it.
    pub(crate) bars_at: std::cell::Cell<(usize, Instant)>,
    /// A GGUF being imported from the picker: its name, when it started, and
    /// the result once the worker thread is done.
    pub(crate) importing: Option<Importing>,
    /// Where the last frame drew what can be clicked.
    pub(crate) hits: std::cell::RefCell<Vec<Hit>>,
    /// Models hidden from the list (`h`), kept out of `models` until `H`.
    pub(crate) hidden: Vec<ModelEntry>,
}

pub(crate) struct Importing {
    pub(crate) name: String,
    pub(crate) file: PathBuf,
    pub(crate) since: Instant,
    pub(crate) done: std::sync::Arc<std::sync::Mutex<Option<Result<PathBuf, String>>>>,
}

/// The last line a packer wrote to the session log: what the import is doing.
pub(crate) fn import_progress() -> String {
    let Ok(text) = fs::read(StderrLog::path()) else { return String::new() };
    let tail = &text[text.len().saturating_sub(4096)..];
    String::from_utf8_lossy(tail)
        .split(['\r', '\n'])
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .last()
        .unwrap_or("")
        .chars()
        .filter(|c| !c.is_control())
        .collect()
}

impl Setup {
    pub(crate) fn new(opts: Opts, models: Vec<ModelEntry>, cuda: bool) -> Setup {
        probe_machine();
        let mut model_sel = selected_model(&opts, &models);
        // Nothing asked for by name: start on a chat model, not a base one
        // (a base model loops in a chat), the first in the list's order.
        let named = opts.model.is_some() || opts.dense.is_some();
        if !named && models.get(model_sel).map(group_of) != Some(Group::Chat) {
            if let Some(&i) = display_order(&models).iter().find(|&&i| group_of(&models[i]) == Group::Chat) {
                model_sel = i;
            }
        }
        let device = if opts.no_gpu { DeviceChoice::Cpu } else { DeviceChoice::Auto };
        let off = |k: &str| std::env::var(k).is_ok_and(|v| v == "0");
        let mut setup = Setup {
            opts,
            tab: Tab::Models,
            models,
            model_sel,
            settings_sel: 0,
            device,
            cuda,
            edit: None,
            input: Vec::new(),
            cursor: 0,
            status: None,
            runs: last_runs(),
            ram_cache: !off("WEAVER_RAM_GIB"),
            cpu_experts: !off("WEAVER_CPU_EXPERTS"),
            seed_fixed: false,
            thump: Pulse::new(380),
            trail: Pulse::new(320),
            trail_from: None,
            press: Pulse::new(260),
            nudge: Pulse::new(280),
            tab_pulse: Pulse::new(300),
            bars_at: std::cell::Cell::new((usize::MAX, Instant::now())),
            importing: None,
            hits: std::cell::RefCell::new(Vec::new()),
            hidden: Vec::new(),
        };
        setup.apply_hidden();
        setup
    }

    /// Move the models listed in the hidden file out of the list, keeping the
    /// selection on the same model where it is still shown.
    pub(crate) fn apply_hidden(&mut self) {
        let keep = hidden_keys();
        if keep.is_empty() {
            return;
        }
        let sel = self.models.get(self.model_sel).map(entry_key);
        let mut all = std::mem::take(&mut self.models);
        all.append(&mut self.hidden);
        let (gone, shown): (Vec<ModelEntry>, Vec<ModelEntry>) =
            all.into_iter().partition(|e| !e.custom && keep.contains(&absolute(&entry_key(e))));
        self.models = shown;
        self.hidden = gone;
        self.model_sel = sel
            .and_then(|k| self.models.iter().position(|e| entry_key(e) == k))
            .or_else(|| display_order(&self.models).iter().copied().find(|&i| group_of(&self.models[i]) == Group::Chat))
            .unwrap_or(0);
    }

    /// `h`: take the selected model off the list (it stays on disk).
    pub(crate) fn hide_selected(&mut self) {
        let Some(e) = self.models.get(self.model_sel).filter(|e| !e.custom) else { return };
        let name = display_name(&e.name);
        let mut keys = hidden_keys();
        keys.insert(entry_key(e));
        save_hidden(&keys);
        let order = display_order(&self.models);
        let at = order.iter().position(|&i| i == self.model_sel).unwrap_or(0);
        let next = order.get(at + 1).or_else(|| at.checked_sub(1).and_then(|p| order.get(p))).map(|&i| entry_key(&self.models[i]));
        self.apply_hidden();
        if let Some(k) = next {
            if let Some(i) = self.models.iter().position(|e| entry_key(e) == k) {
                self.model_sel = i;
            }
        }
        self.status = Some((format!("{name} hidden  ·  H brings back all {}", self.hidden.len()), false));
    }

    /// `H`: bring every hidden model back.
    pub(crate) fn unhide_all(&mut self) {
        if self.hidden.is_empty() {
            self.status = Some(("nothing is hidden".into(), false));
            return;
        }
        let n = self.hidden.len();
        save_hidden(&Default::default());
        // Discover again, so they come back in their places in the list.
        let sel = self.models.get(self.model_sel).map(entry_key);
        self.models = discover(&self.opts);
        self.hidden.clear();
        self.model_sel = sel.and_then(|k| self.models.iter().position(|e| entry_key(e) == k)).unwrap_or(0);
        self.status = Some((format!("{n} hidden model{} back on the list", if n == 1 { "" } else { "s" }), false));
    }

    pub(crate) fn run(mut self, input: &mut Input) -> Result<Option<Opts>, String> {
        let _mouse = MouseOn::new();
        let mut size = Terminal::size();
        self.render(size.0, size.1)?;

        loop {
            let timeout = if self.pulsing() || self.gliding() {
                TICK_FAST
            } else if motion::enabled() {
                TICK
            } else {
                Duration::from_millis(200)
            };
            let key = input.read_key(Some(timeout));
            // An import from the picker runs on its own thread; the screen
            // shows its progress, and only Ctrl-C (quit) is taken meanwhile.
            if self.importing.is_some() {
                if matches!(key, Some(Key::CtrlC)) {
                    return Ok(None);
                }
                self.poll_import();
                size = Terminal::size();
                self.render(size.0, size.1)?;
                continue;
            }
            let Some(key) = key else {
                let now = Terminal::size();
                if now != size || motion::enabled() || self.gliding() {
                    size = now;
                    self.render(size.0, size.1)?;
                }
                continue;
            };

            let before = (self.tab, self.current_sel());
            // A click becomes the key it stands for; one that only moved the
            // selection still gets the selection's pulse below.
            let key = match key {
                Key::Mouse(m) if self.edit.is_none() => self.click(m).unwrap_or(Key::Mouse(m)),
                Key::Mouse(_) => continue,
                k => k,
            };

            if self.edit.is_some() {
                self.handle_edit(key);
                size = Terminal::size();
                self.render(size.0, size.1)?;
                continue;
            }

            match (self.tab, key) {
                (_, Key::CtrlC) | (_, Key::CtrlD) => return Ok(None),
                (_, Key::Char('q')) | (_, Key::Char('Q')) => return Ok(None),
                (Tab::Models, Key::Esc) => return Ok(None),
                (Tab::Models, Key::Char('s')) | (Tab::Models, Key::Char('S')) | (Tab::Models, Key::Tab) => {
                    self.tab = Tab::Settings;
                    self.status = None;
                }
                (Tab::Settings, Key::Esc) | (Tab::Settings, Key::Char('s')) | (Tab::Settings, Key::Tab) | (Tab::Settings, Key::BackTab) => {
                    self.tab = Tab::Models;
                    self.status = None;
                }
                (_, Key::Up) => self.move_by(-1),
                (_, Key::Down) => self.move_by(1),
                (Tab::Settings, Key::Left) => {
                    self.adjust(-1);
                    self.nudge.fire();
                }
                (Tab::Settings, Key::Right) => {
                    self.adjust(1);
                    self.nudge.fire();
                }
                (_, Key::Enter) => {
                    // A press you can feel: the row flashes before it acts.
                    self.press.fire();
                    self.play(input, Duration::from_millis(140))?;
                    if let Some(opts) = self.activate()? {
                        return Ok(Some(opts));
                    }
                }
                (Tab::Models, Key::Char('o')) | (Tab::Models, Key::Char('/')) | (Tab::Models, Key::Char('p')) => {
                    self.begin_edit(EditKind::CustomPath);
                }
                (Tab::Models, Key::Char('r')) | (Tab::Models, Key::Char('R')) => self.rescan(),
                (Tab::Models, Key::Char('h')) => self.hide_selected(),
                (Tab::Models, Key::Char('H')) => self.unhide_all(),
                _ => {}
            }

            let after = (self.tab, self.current_sel());
            if after.0 != before.0 {
                self.tab_pulse.fire();
                self.trail_from = None;
            } else if after.1 != before.1 {
                self.trail_from = Some(before.1);
                self.trail.fire();
                self.thump.fire();
            }

            size = Terminal::size();
            self.render(size.0, size.1)?;
        }
    }

    /// The selected row's index on the current screen.
    pub(crate) fn current_sel(&self) -> usize {
        match self.tab {
            Tab::Models => self.model_sel,
            Tab::Settings => self.settings_sel,
        }
    }

    /// The panel's bars are still growing in.
    pub(crate) fn gliding(&self) -> bool {
        self.bars_at.get().1.elapsed() < Duration::from_millis(900)
    }

    pub(crate) fn pulsing(&self) -> bool {
        [self.thump, self.trail, self.press, self.nudge, self.tab_pulse]
            .iter()
            .any(|p| p.active())
    }

    /// Repaint for `dur` so a pulse plays out before the screen changes.
    pub(crate) fn play(&mut self, _input: &mut Input, dur: Duration) -> Result<(), String> {
        if !motion::enabled() {
            return Ok(());
        }
        let end = Instant::now() + dur;
        while Instant::now() < end {
            let (w, h) = Terminal::size();
            self.render(w, h)?;
            std::thread::sleep(TICK_FAST);
        }
        Ok(())
    }

    /// The selection marker's ink: brighter for a moment after it lands.
    pub(crate) fn marker_ink(&self) -> String {
        tint(ACCENT, (255, 255, 255), self.thump.level().max(self.press.level()))
    }

    /// Move the selection: through the list in the order it is shown, or
    /// through the settings sheet's rows.
    pub(crate) fn move_by(&mut self, d: i32) {
        match self.tab {
            Tab::Models => {
                let order = display_order(&self.models);
                let Some(at) = order.iter().position(|&i| i == self.model_sel) else {
                    self.model_sel = order.first().copied().unwrap_or(0);
                    return;
                };
                let next = (at as i64 + d as i64).clamp(0, order.len().saturating_sub(1) as i64) as usize;
                self.model_sel = order[next];
            }
            Tab::Settings => {
                let next = (self.settings_sel as i64 + d as i64).clamp(0, SHEET_ROWS as i64 - 1);
                self.settings_sel = next as usize;
            }
        }
    }

    /// Change the selected setting one step (`direction` is -1 or 1). Rows
    /// are numbered as [`Setup::sheet_rows`] lists them.
    pub(crate) fn adjust(&mut self, direction: i32) {
        if self.tab != Tab::Settings {
            return;
        }
        match self.settings_sel {
            0 => self.opts.no_think = !self.opts.no_think,
            1 => {
                self.opts.temperature = (self.opts.temperature + 0.05 * direction as f32).clamp(0.0, 2.0);
                self.opts.temperature = (self.opts.temperature * 100.0).round() / 100.0;
            }
            2 => {
                self.opts.top_p = (self.opts.top_p + 0.05 * direction as f32).clamp(0.05, 1.0);
                self.opts.top_p = (self.opts.top_p * 100.0).round() / 100.0;
            }
            // Doubling steps: 32 tokens a press made 512 -> 8k a hundred
            // and fifty presses.
            3 => self.opts.max_new = step_doubling(self.opts.max_new, direction, 64, 32768),
            5 => {
                let max = self
                    .models
                    .get(self.model_sel)
                    .and_then(|m| m.info.as_ref().ok())
                    .and_then(|i| i.max_ctx)
                    .unwrap_or(131072)
                    .max(1024);
                self.opts.ctx = step_doubling(self.opts.ctx, direction, 1024, max);
                self.opts.ctx_set = true;
            }
            6 => self.ram_cache = !self.ram_cache,
            7 => self.cpu_experts = !self.cpu_experts,
            8 => {
                self.device = match (self.device, direction.signum()) {
                    (DeviceChoice::Auto, 1) => DeviceChoice::Gpu,
                    (DeviceChoice::Gpu, 1) => DeviceChoice::Cpu,
                    (DeviceChoice::Cpu, 1) => DeviceChoice::Auto,
                    (DeviceChoice::Auto, -1) => DeviceChoice::Cpu,
                    (DeviceChoice::Cpu, -1) => DeviceChoice::Gpu,
                    (DeviceChoice::Gpu, -1) => DeviceChoice::Auto,
                    _ => self.device,
                };
            }
            9 => self.seed_fixed = !self.seed_fixed,
            _ => {}
        }
    }

    pub(crate) fn activate(&mut self) -> Result<Option<Opts>, String> {
        match self.tab {
            Tab::Models => {
                if self.models.get(self.model_sel).is_some_and(|m| m.custom) {
                    self.begin_edit(EditKind::CustomPath);
                    Ok(None)
                } else {
                    self.start()
                }
            }
            Tab::Settings => {
                match self.settings_sel {
                    4 => self.begin_edit(EditKind::System),
                    9 => self.begin_edit(EditKind::Seed),
                    _ => self.adjust(1),
                }
                Ok(None)
            }
        }
    }

    pub(crate) fn start(&mut self) -> Result<Option<Opts>, String> {
        let Some(model) = self.models.get(self.model_sel).cloned() else {
            self.status = Some(("select a checkpoint first".into(), true));
            return Ok(None);
        };
        if model.custom {
            self.begin_edit(EditKind::CustomPath);
            return Ok(None);
        }
        if model.gguf {
            self.begin_import(&model);
            return Ok(None);
        }
        if let Err(e) = &model.info {
            self.status = Some((format!("cannot use {}: {e}", model.name), true));
            return Ok(None);
        }

        if let Some((dense, experts)) = model.packed {
            self.opts.dense = Some(dense);
            self.opts.experts = Some(experts);
            self.opts.model = None;
        } else {
            self.opts.model = Some(model.path);
            self.opts.dense = None;
            self.opts.experts = None;
        }
        self.opts.no_gpu = self.device == DeviceChoice::Cpu;
        self.opts.label = Some(display_name(&model.name));
        // The sheet's memory switches reach the loader through the
        // environment it already reads.
        std::env::set_var("WEAVER_RAM_GIB", if self.ram_cache { std::env::var("WEAVER_RAM_GIB").ok().filter(|v| v != "0").unwrap_or_else(|| "auto".into()) } else { "0".into() });
        if self.cpu_experts {
            // Weaver's own default: on where the CPU has AVX2.
            if std::env::var("WEAVER_CPU_EXPERTS").is_ok_and(|v| v == "0") {
                std::env::remove_var("WEAVER_CPU_EXPERTS");
            }
        } else {
            std::env::set_var("WEAVER_CPU_EXPERTS", "0");
        }
        if !self.seed_fixed {
            self.opts.seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(self.opts.seed);
        }
        Ok(Some(self.opts.clone()))
    }

    /// Import a GGUF in the background (`gguf_import::install`): seconds for a
    /// dense model, minutes for a mixture of experts, which is packed.
    pub(crate) fn begin_import(&mut self, model: &ModelEntry) {
        let done = std::sync::Arc::new(std::sync::Mutex::new(None));
        let (file, out, import_name) =
            (model.path.clone(), done.clone(), model.import_name.clone());
        std::thread::spawn(move || {
            let library = crate::gguf_import::library_dir();
            let r = match import_name {
                Some(name) => crate::gguf_import::install_as(&file, &library, &name, true),
                None => crate::gguf_import::install_with(&file, &library, true),
            };
            *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        });
        self.importing = Some(Importing { name: model.name.clone(), file: model.path.clone(), since: Instant::now(), done });
        self.status = None;
    }

    /// When the import finishes: the new model is selected, or the failure is
    /// shown in full in the profile.
    pub(crate) fn poll_import(&mut self) {
        let Some(imp) = &self.importing else { return };
        let Some(result) = imp.done.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
        let (name, file) = (imp.name.clone(), imp.file.clone());
        self.importing = None;
        match result {
            Ok(dest) => {
                self.models = discover(&self.opts);
                if let Some(i) = self.models.iter().position(|m| m.path.starts_with(&dest)) {
                    self.model_sel = i;
                }
                let _ = name;
                self.status = Some(("Imported. Press Enter to start.".into(), false));
            }
            Err(e) => {
                if let Some(m) = self.models.iter_mut().find(|m| m.path == file) {
                    m.info = Err(format!("Import failed: {e}"));
                    m.gguf = false;
                }
                self.status = Some(("import failed; the reason is beside the list".into(), true));
            }
        }
    }

    pub(crate) fn begin_edit(&mut self, kind: EditKind) {
        let text = match kind {
            // A path prompt starts empty rather than editing the current
            // model in place: it is for pointing at a checkpoint that the scan
            // did not find, and a prefilled path makes typing a new one append
            // to the old one.
            EditKind::CustomPath => String::new(),
            EditKind::System => self.opts.system.clone(),
            EditKind::Seed => self.opts.seed.to_string(),
        };
        self.input = text.chars().collect();
        self.cursor = self.input.len();
        self.edit = Some(kind);
        self.status = None;
    }

    pub(crate) fn handle_edit(&mut self, key: Key) {
        let Some(kind) = self.edit else {
            return;
        };
        match key {
            Key::Esc => {
                self.edit = None;
                self.status = None;
                return;
            }
            Key::CtrlC | Key::CtrlD => {
                self.edit = None;
                self.status = Some(("edit cancelled".into(), false));
                return;
            }
            Key::Enter => {
                let text: String = self.input.iter().collect();
                match kind {
                    EditKind::System => {
                        self.opts.system = text;
                        self.edit = None;
                        self.status = Some(("system prompt updated".into(), false));
                    }
                    EditKind::Seed => match text.trim().parse::<u64>() {
                        Ok(seed) => {
                            self.opts.seed = seed;
                            self.seed_fixed = true;
                            self.edit = None;
                            self.status = Some(("seed updated".into(), false));
                        }
                        Err(_) => {
                            self.status = Some(("seed must be an unsigned integer".into(), true));
                        }
                    },
                    EditKind::CustomPath => {
                        self.commit_custom_path(text.trim());
                    }
                }
                return;
            }
            Key::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.input.remove(self.cursor);
                }
                return;
            }
            Key::Delete => {
                if self.cursor < self.input.len() {
                    self.input.remove(self.cursor);
                }
                return;
            }
            Key::Left => {
                self.cursor = self.cursor.saturating_sub(1);
                return;
            }
            Key::Right => {
                if self.cursor < self.input.len() {
                    self.cursor += 1;
                }
                return;
            }
            Key::Home => {
                self.cursor = 0;
                return;
            }
            Key::End => {
                self.cursor = self.input.len();
                return;
            }
            Key::Tab => {
                self.insert_text("  ");
                return;
            }
            Key::Char(ch) => {
                if ch != '\n' && ch != '\r' {
                    self.input.insert(self.cursor, ch);
                    self.cursor += 1;
                }
                return;
            }
            _ => {}
        }
    }

    pub(crate) fn insert_text(&mut self, text: &str) {
        for ch in text.chars() {
            self.input.insert(self.cursor, ch);
            self.cursor += 1;
        }
    }

    pub(crate) fn commit_custom_path(&mut self, text: &str) {
        if text.is_empty() {
            self.status = Some(("path is empty".into(), true));
            return;
        }
        let path = PathBuf::from(text);
        if !path.join("config.json").is_file() {
            self.status = Some((
                format!("{} has no config.json", path.display()),
                true,
            ));
            return;
        }

        if let Some(i) = self
            .models
            .iter()
            .position(|m| !m.custom && m.path == path)
        {
            self.model_sel = i;
            self.opts.model = Some(path);
            self.opts.dense = None;
            self.opts.experts = None;
            self.edit = None;
            self.status = Some(("checkpoint selected".into(), false));
            return;
        }

        match inspect_dir(&path, 0) {
            Ok(info) => {
                let entry = ModelEntry {
                    name: model_name(&path),
                    path: path.clone(),
                    packed: None,
                    info: Ok(info),
                    custom: false,
                    gguf: false,
                    import_name: None,
                    partial: false,
                };
                let custom_index = self.models.iter().position(|m| m.custom);
                let insert_at = custom_index.unwrap_or(self.models.len());
                self.models.insert(insert_at, entry);
                self.model_sel = insert_at;
                self.opts.model = Some(path);
                self.opts.dense = None;
                self.opts.experts = None;
                self.edit = None;
                self.status = Some(("checkpoint added".into(), false));
            }
            Err(e) => {
                self.status = Some((format!("cannot read checkpoint: {e}"), true));
            }
        }
    }

    pub(crate) fn rescan(&mut self) {
        let models = discover(&self.opts);
        self.models = models;
        self.model_sel = self.model_sel.min(self.models.len().saturating_sub(1));
        self.apply_hidden();
        self.status = Some(("checkpoint list refreshed".into(), false));
    }

    // -- rendering ---------------------------------------------------------
}
