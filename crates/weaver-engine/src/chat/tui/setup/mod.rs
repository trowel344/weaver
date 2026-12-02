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
}

impl Setup {
    pub(crate) fn new(opts: Opts, models: Vec<ModelEntry>, cuda: bool) -> Setup {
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
        }
    }

    pub(crate) fn run(mut self, input: &mut Input) -> Result<Option<Opts>, String> {
        let mut size = Terminal::size();
        self.render(size.0, size.1)?;

        loop {
            // A quiet setup screen polls slowly; while the profile window is
            // opening or closing it repaints every frame.
            let timeout = if self.animating() {
                Duration::from_millis(16)
            } else {
                Duration::from_millis(200)
            };
            let key = input.read_key(Some(timeout));
            let animated = self.tick_profile();
            let Some(key) = key else {
                let now = Terminal::size();
                if now != size || animated {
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
                Key::Left => self.adjust(-1),
                Key::Right => self.adjust(1),
                Key::Enter => {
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

            size = Terminal::size();
            self.render(size.0, size.1)?;
        }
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
