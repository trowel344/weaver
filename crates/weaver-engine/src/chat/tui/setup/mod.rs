#![allow(unused_imports)]
use super::*;

mod render;

pub(crate) fn draw_loading(w: usize, h: usize, opts: &Opts) -> Result<(), String> {
    let pal = Palette::new();
    let mut c = Canvas::new(w, h, pal);

    if w < 54 || h < 14 {
        c.center(h / 2 - 1, "Loading model…", TEXT);
        c.center(h / 2 + 1, "preparing weights and KV cache", FAINT);
        return c.render();
    }

    let pw = w.saturating_sub(6).min(68);
    let ph = 8.min(h.saturating_sub(4));
    let card = Rect {
        x: (w - pw) / 2,
        y: (h - ph) / 2,
        w: pw,
        h: ph,
    };

    pane_row(&mut c, card, card.y + 1, PANEL, BORDER_LIT, |row| {
        row.t(TEXT_BOLD, "Preparing checkpoint");
    });
    let path = opts
        .model
        .as_deref()
        .or(opts.dense.as_deref())
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    pane_row(&mut c, card, card.y + 2, PANEL, BORDER_LIT, |row| {
        row.t(ACCENT, &fit(path, card.inner_w()));
    });
    pane_row(&mut c, card, card.y + 4, PANEL, BORDER_LIT, |row| {
        row.t(FAINT, "weights, tokenizer, and KV cache");
    });
    let device = if gpu::device_count() > 0 { "CUDA" } else { "CPU" };
    pane_row(&mut c, card, card.y + 5, PANEL, BORDER_LIT, |row| {
        row.t(TEAL, device);
        row.t(FAINT, "  ·  this can take a moment");
    });
    fill_body(&mut c, card, PANEL, BORDER_LIT);
    c.render()
}

// ---------------------------------------------------------------------------
// Setup screen
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tab {
    Models,
    Settings,
    Advanced,
}

/// The setup screen's windows on a dark backdrop: the active pane (model
/// picker or settings) and, beside it, the selected checkpoint's profile.
#[derive(Clone, Copy)]
pub(crate) struct Page {
    pub(crate) h: usize,
    pub(crate) main: Rect,
    pub(crate) profile: Rect,
    pub(crate) header_y: usize,
    pub(crate) footer_y: usize,
}

impl Page {
    /// `t` runs from 0 (one centred setup window) to 1 (setup on the left,
    /// profile beside it on the right). The two share a single centred group,
    /// so the setup pane yields width as the profile takes it and the windows
    /// never overlap.
    pub(crate) fn with_profile(w: usize, h: usize, t: f64) -> Page {
        let (main, profile) = split_rects(w, h, t);
        Page {
            h,
            main,
            profile,
            header_y: 1,
            footer_y: h.saturating_sub(2),
        }
    }

    /// The outer right edge of the window group.
    pub(crate) fn right(&self) -> usize {
        if self.profile.w > 0 {
            self.profile.x + self.profile.w
        } else {
            self.main.x + self.main.w
        }
    }

    pub(crate) fn content_top(&self) -> usize {
        self.main.y + 2
    }

    pub(crate) fn footer_hint_y(&self) -> usize {
        self.footer_y
    }
}

/// One gutter cell between the setup window and the profile beside it.
pub(crate) const SPLIT_GAP: usize = 3;

/// Lay out the setup window and the profile side by side. The setup window
/// holds its fixed width; at `t` 0 the profile has none and that single window
/// sits centred, and at 1 the profile fills the room beside it. Only the
/// profile eases in, so the setup column never reflows mid-animation.
pub(crate) fn split_rects(w: usize, h: usize, t: f64) -> (Rect, Rect) {
    let t = t.clamp(0.0, 1.0);
    let ease = 1.0 - (1.0 - t).powi(3);
    let top = 3;
    let height = h.saturating_sub(4).saturating_sub(top) + 1;
    let main_w = MAIN_W.min(w.saturating_sub(4));
    let room = w.saturating_sub(4).saturating_sub(main_w);
    let open_profile = room.saturating_sub(SPLIT_GAP).min(PROFILE_MAX);
    let gap = (SPLIT_GAP as f64 * ease).round() as usize;
    let profile_w = (open_profile as f64 * ease).round() as usize;
    let total = main_w + gap + profile_w;
    let x = w.saturating_sub(total) / 2;
    (
        Rect {
            x,
            y: top,
            w: main_w,
            h: height,
        },
        Rect {
            x: x + main_w + gap,
            y: top,
            w: profile_w,
            h: height,
        },
    )
}

pub(crate) fn row_step(page: Page) -> usize {
    match page.h {
        0..=31 => 1,
        32..=43 => 2,
        _ => 2,
    }
}

impl Tab {
    pub(crate) fn next(self) -> Tab {
        match self {
            Tab::Models => Tab::Settings,
            Tab::Settings => Tab::Advanced,
            Tab::Advanced => Tab::Models,
        }
    }

    pub(crate) fn prev(self) -> Tab {
        match self {
            Tab::Models => Tab::Advanced,
            Tab::Settings => Tab::Models,
            Tab::Advanced => Tab::Settings,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Tab::Models => "Models",
            Tab::Settings => "Settings",
            Tab::Advanced => "Advanced",
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Tab::Models => 1,
            Tab::Settings => 2,
            Tab::Advanced => 3,
        }
    }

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
    pub(crate) advanced_sel: usize,
    pub(crate) device: DeviceChoice,
    pub(crate) cuda: bool,
    pub(crate) edit: Option<EditKind>,
    pub(crate) input: Vec<char>,
    pub(crate) cursor: usize,
    pub(crate) status: Option<(String, bool)>,
    /// The model profile window is open, and how far its reveal animation has
    /// run (0 closed, 1 fully open). While it is open the selector still
    /// moves, so the profile keeps following the highlighted checkpoint.
    pub(crate) profile_open: bool,
    pub(crate) profile_t: f64,
    pub(crate) frame_clock: Instant,
    /// Haptics: the selection thumps bright and settles (`thump`), the row it
    /// left fades out behind it (`trail`, at `trail_from`), Enter flashes the
    /// row (`press`), a changed value nudges (`nudge`), a new tab pulses (`tab_pulse`).
    pub(crate) thump: Pulse,
    pub(crate) trail: Pulse,
    pub(crate) trail_from: Option<usize>,
    pub(crate) press: Pulse,
    pub(crate) nudge: Pulse,
    pub(crate) tab_pulse: Pulse,
    /// The lit segment on the window's edge that springs to the selection.
    pub(crate) rail: std::cell::Cell<Glide>,
    /// The tab highlight's left edge and width, springing between tabs.
    pub(crate) tab_x: std::cell::Cell<Glide>,
    pub(crate) tab_w: std::cell::Cell<Glide>,
    /// When the profile last changed checkpoint: its bars spring up from it.
    pub(crate) bars_at: std::cell::Cell<(usize, Instant)>,
    /// The loader's own decision for the selected checkpoint (does it load at
    /// 4 bits, layer by layer?), cached per selection: it inspects the files.
    pub(crate) sheds: std::cell::Cell<(usize, bool)>,
    /// A GGUF being imported from the picker: its name, when it started, and
    /// the result once the worker thread is done.
    pub(crate) importing: Option<Importing>,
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
        let model_sel = selected_model(&opts, &models);
        let device = if opts.no_gpu {
            DeviceChoice::Cpu
        } else {
            DeviceChoice::Auto
        };
        Setup {
            opts,
            tab: Tab::Models,
            models,
            model_sel,
            settings_sel: 0,
            advanced_sel: 0,
            device,
            cuda,
            edit: None,
            input: Vec::new(),
            cursor: 0,
            status: None,
            profile_open: false,
            profile_t: 0.0,
            frame_clock: Instant::now(),
            thump: Pulse::new(380),
            trail: Pulse::new(320),
            trail_from: None,
            press: Pulse::new(260),
            nudge: Pulse::new(280),
            tab_pulse: Pulse::new(300),
            rail: std::cell::Cell::new(Glide::new()),
            tab_x: std::cell::Cell::new(Glide::new()),
            tab_w: std::cell::Cell::new(Glide::new()),
            bars_at: std::cell::Cell::new((usize::MAX, Instant::now())),
            sheds: std::cell::Cell::new((usize::MAX, false)),
            importing: None,
        }
    }

    pub(crate) fn run(mut self, input: &mut Input) -> Result<Option<Opts>, String> {
        let mut size = Terminal::size();
        self.render(size.0, size.1)?;

        loop {
            // A quiet setup screen polls slowly; while the profile window is
            // opening or closing it repaints every frame.
            let timeout = if self.animating() || self.pulsing() || self.gliding() {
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
            let animated = self.tick_profile();
            let Some(key) = key else {
                let now = Terminal::size();
                if now != size || animated || motion::enabled() {
                    size = now;
                    self.render(size.0, size.1)?;
                }
                continue;
            };

            if self.edit.is_some() {
                self.handle_edit(key);
                size = Terminal::size();
                self.render(size.0, size.1)?;
                continue;
            }

            let before = (self.tab, self.current_sel());
            match key {
                Key::CtrlC | Key::CtrlD => return Ok(None),
                Key::Char('q') | Key::Char('Q') => return Ok(None),
                Key::Tab => {
                    self.tab = self.tab.next();
                    self.status = None;
                }
                Key::BackTab => {
                    self.tab = self.tab.prev();
                    self.status = None;
                }
                Key::Char('1') => self.tab = Tab::Models,
                Key::Char('2') => self.tab = Tab::Settings,
                Key::Char('3') => self.tab = Tab::Advanced,
                Key::Up => self.move_up(),
                Key::Down => self.move_down(),
                Key::Left => {
                    self.adjust(-1);
                    self.nudge.fire();
                }
                Key::Right => {
                    self.adjust(1);
                    self.nudge.fire();
                }
                Key::Enter => {
                    // A press you can feel: the row flashes before it acts.
                    self.press.fire();
                    self.play(input, Duration::from_millis(140))?;
                    if let Some(opts) = self.activate()? {
                        return Ok(Some(opts));
                    }
                }
                Key::Char('s') | Key::Char('S') => {
                    if let Some(opts) = self.start()? {
                        return Ok(Some(opts));
                    }
                }
                Key::Char('p') | Key::Char('/') => {
                    self.tab = Tab::Models;
                    self.begin_edit(EditKind::CustomPath);
                }
                // The profile stays open while the selector moves, so it can
                // be left up to compare checkpoints; the same key closes it.
                Key::Char('i') | Key::Char('I') | Key::Char('b') | Key::Char('B') => {
                    self.profile_open = !self.profile_open;
                    self.frame_clock = Instant::now();
                    self.status = None;
                }
                Key::Char('r') | Key::Char('R') => self.rescan(),
                Key::Esc => {
                    if self.profile_open {
                        self.profile_open = false;
                    } else if self.tab == Tab::Models {
                        return Ok(None);
                    } else {
                        self.tab = Tab::Models;
                    }
                    self.status = None;
                }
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

    /// The selected row's index in the current tab.
    pub(crate) fn current_sel(&self) -> usize {
        match self.tab {
            Tab::Models => self.model_sel,
            Tab::Settings => self.settings_sel,
            Tab::Advanced => self.advanced_sel,
        }
    }

    pub(crate) fn gliding(&self) -> bool {
        self.rail.get().moving()
            || self.tab_x.get().moving()
            || self.bars_at.get().1.elapsed() < Duration::from_millis(900)
    }

    /// Where the selected row sits on screen, `(row, height in rows)`, so the
    /// rail's mark can be placed before any row is drawn.
    pub(crate) fn sel_span(&self, page: Page) -> Option<(usize, usize)> {
        let r = page.main;
        let top = page.content_top();
        match self.tab {
            Tab::Models => {
                let custom = self.models.get(self.model_sel).is_some_and(|m| m.custom);
                if matches!(self.edit, Some(EditKind::CustomPath)) || custom {
                    return None;
                }
                let (list_top, stride, start, per) = self.model_geometry(page)?;
                let off = self.model_sel.checked_sub(start)?;
                if off >= per {
                    return None;
                }
                let _ = r;
                Some((list_top + off * stride, if stride > 1 { 2 } else { 1 }))
            }
            Tab::Settings | Tab::Advanced => {
                let step = row_step(page);
                let row_y = |i: usize| top + 1 + i * step;
                let (sel, split) = match self.tab {
                    Tab::Settings => (self.settings_sel, 4),
                    _ => (self.advanced_sel, 3),
                };
                let y = if sel < split { row_y(sel) } else { row_y(split - 1) + step + 1 };
                Some((y, 1))
            }
        }
    }

    /// The checkpoint list's geometry: `(first row, rows per entry, first
    /// entry shown, entries shown)`. Shared by drawing and the rail's mark.
    pub(crate) fn model_geometry(&self, page: Page) -> Option<(usize, usize, usize, usize)> {
        let r = page.main;
        let top = page.content_top();
        let bottom = r.last_row().saturating_sub(1);
        if bottom <= top + 2 {
            return None;
        }
        let list_top = top + 2;
        let stride = if r.h >= 40 { 3 } else if r.h >= 24 { 2 } else { 1 };
        let show_path = stride == 1;
        let list_bottom = if show_path { bottom.saturating_sub(1) } else { bottom + 1 };
        let rows = list_bottom.saturating_sub(list_top);
        if rows == 0 {
            return None;
        }
        let per = (rows / stride).max(1);
        let max_start = self.models.len().saturating_sub(per);
        let start = if self.model_sel >= per {
            (self.model_sel + 1 - per).min(max_start)
        } else {
            0
        };
        Some((list_top, stride, start, per))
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

    /// The background of list row `index`: the selection thumps and settles,
    /// a press flashes it, and the row just left fades out behind it.
    pub(crate) fn row_bg(&self, index: usize) -> String {
        if index == self.current_sel() {
            let lit = mix(RAISED_RGB, (74, 77, 84), self.thump.level());
            motion::bg(mix(lit, (92, 95, 102), self.press.level()))
        } else if self.trail_from == Some(index) && self.trail.active() {
            motion::bg(mix(PANEL_RGB, RAISED_RGB, self.trail.level()))
        } else {
            PANEL.to_string()
        }
    }

    /// The selection marker's ink: brighter for a moment after it lands.
    pub(crate) fn marker_ink(&self) -> String {
        tint(ACCENT, (255, 255, 255), self.thump.level().max(self.press.level()))
    }

    pub(crate) fn animating(&self) -> bool {
        let target = if self.profile_open { 1.0 } else { 0.0 };
        (self.profile_t - target).abs() > 0.001
    }

    /// Advance the profile-window reveal. Returns true when the frame changed.
    pub(crate) fn tick_profile(&mut self) -> bool {
        let now = Instant::now();
        let dt = now.duration_since(self.frame_clock).as_secs_f64().min(0.1);
        self.frame_clock = now;
        if !self.animating() {
            return false;
        }
        let target = if self.profile_open { 1.0 } else { 0.0 };
        // Opening is a touch slower than closing so the table has time to
        // register; both ease out through the last few cells.
        let rate = if self.profile_open { 1.0 / 0.24 } else { 1.0 / 0.15 };
        let step = rate * dt;
        self.profile_t = if self.profile_t < target {
            (self.profile_t + step).min(target)
        } else {
            (self.profile_t - step).max(target)
        };
        true
    }

    pub(crate) fn move_up(&mut self) {
        match self.tab {
            Tab::Models => {
                self.model_sel = self.model_sel.saturating_sub(1);
            }
            Tab::Settings => {
                self.settings_sel = self.settings_sel.saturating_sub(1);
            }
            Tab::Advanced => {
                self.advanced_sel = self.advanced_sel.saturating_sub(1);
            }
        }
    }

    pub(crate) fn move_down(&mut self) {
        match self.tab {
            Tab::Models => {
                if self.model_sel + 1 < self.models.len() {
                    self.model_sel += 1;
                }
            }
            Tab::Settings => {
                if self.settings_sel < 4 {
                    self.settings_sel += 1;
                }
            }
            Tab::Advanced => {
                if self.advanced_sel < 3 {
                    self.advanced_sel += 1;
                }
            }
        }
    }

    pub(crate) fn adjust(&mut self, direction: i32) {
        match self.tab {
            Tab::Models => {}
            Tab::Settings => match self.settings_sel {
                0 => {
                    self.opts.temperature =
                        (self.opts.temperature + 0.05 * direction as f32).clamp(0.0, 2.0);
                    self.opts.temperature = (self.opts.temperature * 100.0).round() / 100.0;
                }
                1 => {
                    self.opts.top_p =
                        (self.opts.top_p + 0.05 * direction as f32).clamp(0.05, 1.0);
                    self.opts.top_p = (self.opts.top_p * 100.0).round() / 100.0;
                }
                2 => {
                    // Doubling steps: 32 tokens a press made 512 -> 8k a hundred
                    // and fifty presses.
                    self.opts.max_new = step_doubling(self.opts.max_new, direction, 64, 32768);
                }
                3 => {
                    self.opts.ctx = step_doubling(self.opts.ctx, direction, 1024, 131072);
                    self.opts.ctx_set = true;
                }
                _ => {}
            },
            Tab::Advanced => match self.advanced_sel {
                0 => {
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
                2 => {
                    self.opts.slots = match (self.opts.slots, direction) {
                        (None, 1) => Some(32),
                        (Some(32), 1) => Some(64),
                        (Some(64), 1) => Some(128),
                        (Some(128), 1) => Some(256),
                        (Some(256), 1) => None,
                        (Some(n), 1) => Some(n.saturating_add(32)),
                        (None, -1) => Some(256),
                        (Some(32), -1) => None,
                        (Some(n), -1) => Some(n.saturating_sub(32).max(1)),
                        _ => self.opts.slots,
                    };
                }
                3 => self.opts.no_think = !self.opts.no_think,
                _ => {}
            },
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
            Tab::Settings => match self.settings_sel {
                4 => {
                    self.begin_edit(EditKind::System);
                    Ok(None)
                }
                _ => Ok(None),
            },
            Tab::Advanced => match self.advanced_sel {
                0 => {
                    self.adjust(1);
                    Ok(None)
                }
                1 => {
                    self.begin_edit(EditKind::Seed);
                    Ok(None)
                }
                2 => {
                    self.adjust(1);
                    Ok(None)
                }
                3 => {
                    self.opts.no_think = !self.opts.no_think;
                    Ok(None)
                }
                _ => Ok(None),
            },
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
                self.profile_open = true;
                self.status = Some(("import failed; the reason is in the profile (i)".into(), true));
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
        self.status = Some(("checkpoint list refreshed".into(), false));
    }

    // -- rendering ---------------------------------------------------------
}
