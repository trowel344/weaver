#![allow(unused_imports)]
use super::*;

impl Setup {
    pub(crate) fn render(&self, w: usize, h: usize) -> Result<(), String> {
        let pal = Palette::new();
        let mut c = Canvas::new(w, h, pal);

        if w < MIN_COLS || h < MIN_ROWS {
            c.center(h / 2 - 1, "Terminal too small", TEXT);
            c.center(
                h / 2 + 1,
                &format!("resize to at least {MIN_COLS} × {MIN_ROWS} (now {w} × {h})"),
                GRAY,
            );
            c.center(h / 2 + 3, "q quit", FAINT);
            return c.render();
        }

        let page = Page::with_profile(w, h, self.profile_t);
        self.render_header(&mut c, page);

        self.render_tabs(&mut c, page);

        match self.tab {
            Tab::Models => self.render_models(&mut c, page),
            Tab::Settings => self.render_settings(&mut c, page),
            Tab::Advanced => self.render_advanced(&mut c, page),
        }

        // Fill the setup pane first. `fill_body` skips rows that already have
        // width, so the profile is drawn afterwards in its own columns.
        fill_body(&mut c, page.main, PANEL, BORDER_LIT);
        if self.profile_t > 0.002 {
            self.render_profile(&mut c, page);
        }
        self.render_footer(&mut c, page);
        c.render()
    }

    /// The selected checkpoint's profile, laid out beside the setup pane.
    pub(crate) fn render_profile(&self, c: &mut Canvas, page: Page) {
        let r = page.profile;
        if r.w == 0 {
            return;
        }

        let entry = self.models.get(self.model_sel);
        let name = entry.map(|e| e.name.as_str()).unwrap_or("No checkpoint");
        let tag = entry.map(|e| e.tag().0).unwrap_or("—");
        let right = format!("{tag}  ·  MODEL PROFILE");
        pane_row(c, r, r.y, PANEL_SOFT, BORDER, |row| {
            let name_w = r
                .inner_w()
                .saturating_sub(width(&right) + 6)
                .max(8);
            row.t(ACCENT_BOLD, &fit(name, name_w));
            let x = r.x + r.w.saturating_sub(1 + width(&right));
            if x > row.width() {
                row.pad(x);
                row.t(FAINT, &right);
            }
        });

        let body = Rect {
            x: r.x,
            y: r.y + 1,
            w: r.w,
            h: r.h.saturating_sub(1),
        };
        self.render_bench(c, body);
        fill_body(c, r, PANEL_SOFT, BORDER);
    }

    pub(crate) fn render_header(&self, c: &mut Canvas, page: Page) {
        let end = page.right();
        let device = match (self.device, self.cuda) {
            (DeviceChoice::Cpu, _) => "CPU forced",
            (_, true) => "CUDA ready",
            (_, false) => "CPU only",
        };
        let right = format!("v{}  ·  {device}", env!("CARGO_PKG_VERSION"));

        let mut row = PaneRow::at(c, page.header_y, 0, BACKDROP);
        row.pad(page.main.x);
        row.t(ACCENT_BOLD, "weaver");
        row.t(FAINT, "   local inference");
        let x = end.saturating_sub(width(&right));
        row.pad(x);
        row.t(FAINT, &right);
    }

    pub(crate) fn render_tabs(&self, c: &mut Canvas, page: Page) {
        let r = page.main;
        let compact = r.w < 42;
        pane_row(c, r, r.y, PANEL, BORDER_LIT, |row| {
            for tab in [Tab::Models, Tab::Settings, Tab::Advanced] {
                let selected = tab == self.tab;
                if selected {
                    row.set_bg(SEL_BG);
                    // Every tab, lit or not, reserves the same trailing cell
                    // so the labels sit on one rhythm.
                    row.t(
                        ACCENT_BOLD,
                        &format!("{} {} ", tab.index(), tab.label()),
                    );
                    row.set_bg(PANEL);
                } else {
                    row.t(FAINT, &format!("{} ", tab.index()));
                    row.t(GRAY, &format!("{} ", tab.label()));
                }
                row.t(FAINT, if compact { " " } else { "  " });
            }

            let hint = "tab";
            let x = r.x + r.w.saturating_sub(5 + width(hint));
            if x > row.width() {
                row.pad(x);
                row.t(FAINT, hint);
            }
        });
    }

    pub(crate) fn render_models(&self, c: &mut Canvas, page: Page) {
        let r = page.main;
        let top = page.content_top();
        let bottom = r.last_row().saturating_sub(1);
        let inner = r.inner_w();

        let editing_path = matches!(self.edit, Some(EditKind::CustomPath));
        let custom_selected = self
            .models
            .get(self.model_sel)
            .is_some_and(|m| m.custom);
        if editing_path || custom_selected {
            self.render_custom_path(c, page, top);
            return;
        }

        pane_row(c, r, top, PANEL, BORDER_LIT, |row| {
            row.t(TEXT_BOLD, "Checkpoints");
            let found = self.models.iter().filter(|m| !m.custom).count();
            let right = format!("{found} found");
            let x = r.x + r.w.saturating_sub(1 + width(&right));
            row.pad(x);
            row.t(FAINT, &right);
        });

        if bottom <= top + 2 {
            return;
        }

        let list_top = top + 2;
        let path_y = bottom;
        let stride = if r.h >= 40 {
            3
        } else if r.h >= 24 {
            2
        } else {
            1
        };
        // Airy lists print each row's path underneath it, so the separate
        // bottom path would only repeat the selected row. Keep it for the
        // compact list, where the rows have no room for one.
        let show_path = stride == 1;
        let list_bottom = if show_path {
            path_y.saturating_sub(1)
        } else {
            path_y + 1
        };
        let rows = list_bottom.saturating_sub(list_top);
        if rows == 0 {
            return;
        }
        let per = (rows / stride).max(1);
        let max_start = self.models.len().saturating_sub(per);
        let start = if self.model_sel >= per {
            (self.model_sel + 1 - per).min(max_start)
        } else {
            0
        };

        for (offset, (index, entry)) in self
            .models
            .iter()
            .enumerate()
            .skip(start)
            .take(per)
            .enumerate()
        {
            let y = list_top + offset * stride;
            if y >= list_bottom {
                break;
            }
            let selected = index == self.model_sel;
            let bg = if selected { PANEL_RAISED } else { PANEL };
            let (tag, tag_color) = entry.tag();
            pane_row(c, r, y, bg, BORDER_LIT, |row| {
                row.t(
                    if selected { ACCENT } else { FAINT },
                    if selected { "▎ " } else { "  " },
                );
                let tag_x = r.x + r.w.saturating_sub(1 + width(tag));
                let name_max = tag_x.saturating_sub(row.width() + 1);
                row.t(
                    if selected { TEXT_BOLD } else { GRAY },
                    &fit(&entry.name, name_max),
                );
                row.pad(tag_x);
                row.t(tag_color, tag);
            });

            if stride > 1 && y + 1 < list_bottom {
                pane_row(c, r, y + 1, bg, BORDER_LIT, |row| {
                    row.t(FAINT, "  ");
                    row.t(FAINT, &short_path(&entry.path, inner.saturating_sub(2)));
                });
            }
        }

        if show_path {
            if let Some(entry) = self.models.get(self.model_sel) {
                pane_row(c, r, path_y, PANEL, BORDER_LIT, |row| {
                    row.t(FAINT, &short_path(&entry.path, inner));
                });
            }
        }
    }

    pub(crate) fn render_custom_path(&self, c: &mut Canvas, page: Page, top: usize) {
        let r = page.main;
        let inner = r.inner_w();
        let bottom = r.last_row().saturating_sub(1);

        if top >= bottom {
            return;
        }
        pane_row(c, r, top, PANEL, BORDER_LIT, |row| {
            row.t(TEXT_BOLD, "Add a checkpoint");
        });

        let mut y = top + 2;
        for line in wrap(
            "Point weaver at a local HuggingFace checkpoint directory containing config.json.",
            inner,
        ) {
            if y >= bottom.saturating_sub(2) {
                break;
            }
            pane_row(c, r, y, PANEL, BORDER_LIT, |row| {
                row.t(GRAY, &line);
            });
            y += 1;
        }

        y += 1;
        if y >= bottom {
            return;
        }
        pane_row(c, r, y, PANEL, BORDER_LIT, |row| {
            row.t(FAINT, "PATH");
        });
        y += 1;
        if y >= bottom {
            return;
        }
        pane_row(c, r, y, PANEL, BORDER_LIT, |row| {
            if matches!(self.edit, Some(EditKind::CustomPath)) {
                self.render_editor(row, inner);
                if self.input.is_empty() {
                    row.t(FAINT, "  type a checkpoint path…");
                }
            } else {
                row.t(ACCENT, "press enter or p to type a path");
            }
        });
    }

    pub(crate) fn render_settings(&self, c: &mut Canvas, page: Page) {
        let r = page.main;
        let top = page.content_top();
        let step = row_step(page);

        pane_row(c, r, top, PANEL, BORDER_LIT, |row| {
            row.t(LABEL, "SAMPLING");
        });

        let temp = format!("◀  {:.2}  ▶", self.opts.temperature);
        let top_p = format!("◀  {:.2}  ▶", self.opts.top_p);
        let max_new = format!("◀  {}  ▶", self.opts.max_new);
        let ctx = format!("◀  {}  ▶", self.opts.ctx);
        let row_y = |i: usize| top + 1 + i * step;

        self.setting_row(c, page, row_y(0), "Temperature", &temp, self.settings_sel == 0);
        self.setting_row(c, page, row_y(1), "Top-p", &top_p, self.settings_sel == 1);
        self.setting_row(
            c,
            page,
            row_y(2),
            "Max new tokens",
            &max_new,
            self.settings_sel == 2,
        );
        self.setting_row(c, page, row_y(3), "Context", &ctx, self.settings_sel == 3);

        let convo_y = row_y(3) + step;
        pane_row(c, r, convo_y, PANEL, BORDER_LIT, |row| {
            row.t(LABEL, "CONVERSATION");
        });
        self.system_row(c, page, convo_y + 1, self.settings_sel == 4);

        let note = match self.settings_sel {
            0 => "High values vary; low stay literal.",
            1 => "Nucleus cutoff; 1.00 keeps all.",
            2 => "Upper bound on tokens per reply.",
            3 => "Conversation window; fits the model.",
            _ => "Prepended to every conversation.",
        };
        self.note_row(c, page, convo_y + 2 + step, note);
    }

    pub(crate) fn render_advanced(&self, c: &mut Canvas, page: Page) {
        let r = page.main;
        let top = page.content_top();
        let step = row_step(page);

        pane_row(c, r, top, PANEL, BORDER_LIT, |row| {
            row.t(LABEL, "RUNTIME");
        });

        let device = match self.device {
            DeviceChoice::Auto if self.cuda => "Auto (CUDA)".to_string(),
            DeviceChoice::Auto => "Auto (CPU)".to_string(),
            DeviceChoice::Gpu if self.cuda => "CUDA".to_string(),
            DeviceChoice::Gpu => "CUDA (unavailable)".to_string(),
            DeviceChoice::Cpu => "CPU".to_string(),
        };
        let slots = self
            .opts
            .slots
            .map(|n| format!("{n} expert slots"))
            .unwrap_or_else(|| "Auto (packed)".into());
        let seed = self.opts.seed.to_string();
        let think = if self.opts.no_think { "off" } else { "on" };
        let row_y = |i: usize| top + 1 + i * step;

        self.setting_row(c, page, row_y(0), "Device", &device, self.advanced_sel == 0);
        self.setting_row(c, page, row_y(1), "Seed", &seed, self.advanced_sel == 1);
        self.setting_row(
            c,
            page,
            row_y(2),
            "Expert cache",
            &slots,
            self.advanced_sel == 2,
        );

        let behavior_y = row_y(2) + step;
        pane_row(c, r, behavior_y, PANEL, BORDER_LIT, |row| {
            row.t(LABEL, "BEHAVIOR");
        });
        self.setting_row(
            c,
            page,
            behavior_y + 1,
            "Thinking",
            think,
            self.advanced_sel == 3,
        );

        let note = match self.advanced_sel {
            0 => "Auto picks the GPU when available.",
            1 => "Fixes sampling for repeatable runs.",
            2 => "Auto sizes the packed expert cache.",
            _ => "Reason before answering when the model supports it.",
        };
        self.note_row(c, page, behavior_y + 2 + step, note);
    }

    pub(crate) fn note_row(&self, c: &mut Canvas, page: Page, y: usize, text: &str) {
        let r = page.main;
        let bottom = r.last_row().saturating_sub(1);
        if y >= bottom {
            return;
        }
        let inner = r.inner_w();
        pane_row(c, r, y, PANEL, BORDER_LIT, |row| {
            row.t(FAINT, &fit(text, inner));
        });
    }

    pub(crate) fn setting_row(
        &self,
        c: &mut Canvas,
        page: Page,
        y: usize,
        label: &str,
        value: &str,
        selected: bool,
    ) {
        let r = page.main;
        if y >= r.last_row().saturating_sub(1) {
            return;
        }
        let bg = if selected { PANEL_RAISED } else { PANEL };
        pane_row(c, r, y, bg, BORDER_LIT, |row| {
            if selected {
                row.t(ACCENT, "▎ ");
            } else {
                row.t(FAINT, "  ");
            }
            row.t(if selected { TEXT } else { GRAY }, label);
            let x = r.x + r.w.saturating_sub(1 + width(value));
            if x > row.width() + 1 {
                row.pad(x);
            } else {
                row.t(FAINT, "  ");
            }
            row.t(if selected { TEXT_BOLD } else { GRAY }, value);
        });
    }

    pub(crate) fn system_row(&self, c: &mut Canvas, page: Page, y: usize, selected: bool) {
        let r = page.main;
        if y >= r.last_row().saturating_sub(1) {
            return;
        }
        let inner = r.inner_w();
        let bg = if selected { PANEL_RAISED } else { PANEL };
        pane_row(c, r, y, bg, BORDER_LIT, |row| {
            if selected {
                row.t(ACCENT, "▎ ");
            } else {
                row.t(FAINT, "  ");
            }
            row.t(if selected { TEXT } else { GRAY }, "System prompt");
            row.t(FAINT, "   ");
            if matches!(self.edit, Some(EditKind::System)) {
                let used = r.x + 4 + 16;
                let max = (r.x + r.w - 1).saturating_sub(used);
                self.render_editor(row, max);
                if self.input.is_empty() {
                    row.t(FAINT, "  type a system prompt…");
                }
            } else {
                let system = if self.opts.system.is_empty() {
                    "default template".to_string()
                } else {
                    self.opts.system.clone()
                };
                let max = inner.saturating_sub(18);
                row.t(if selected { TEXT } else { GRAY }, &fit(&system, max));
            }
        });
    }

    pub(crate) fn render_editor(&self, row: &mut PaneRow, max: usize) {
        let avail = max.max(4).saturating_sub(3).max(1);
        let start = self.cursor.saturating_sub(avail);
        let end = (start + avail).min(self.input.len());
        if start > 0 {
            row.t(FAINT, "…");
        }
        let before: String = self.input[start..self.cursor].iter().collect();
        row.t(TEXT, &before);
        if self.cursor < self.input.len() {
            let ch: String = self.input[self.cursor..self.cursor + 1].iter().collect();
            row.t("\x1b[7m", &ch);
            let after: String = self.input[self.cursor + 1..end].iter().collect();
            row.t(TEXT, &after);
        } else {
            row.t("\x1b[7m", " ");
        }
        if end < self.input.len() {
            row.t(FAINT, "…");
        }
    }

    pub(crate) fn render_footer(&self, c: &mut Canvas, page: Page) {
        let end = page.right();
        let right = if self.profile_open {
            "esc close"
        } else {
            match self.tab {
                Tab::Models => "esc quit",
                _ => "esc back",
            }
        };
        // The setup window is one fixed width, so the hints that actually fit
        // are known: keep the profile key in every set, and let the render
        // loop drop anything past the edge.
        let hints: &[(&str, &str)] = if self.profile_open {
            match self.tab {
                Tab::Models => &[("↑↓", "select"), ("↵", "start"), ("i", "close")],
                _ => &[("←→", "adjust"), ("s", "start"), ("i", "close")],
            }
        } else {
            match self.tab {
                Tab::Models => &[
                    ("↑↓", "select"),
                    ("↵", "start"),
                    ("i", "profile"),
                    ("q", "quit"),
                ],
                Tab::Settings => &[
                    ("↑↓", "field"),
                    ("←→", "adjust"),
                    ("s", "start"),
                    ("i", "profile"),
                ],
                Tab::Advanced => &[
                    ("↑↓", "field"),
                    ("←→", "adjust"),
                    ("s", "start"),
                    ("i", "profile"),
                ],
            }
        };
        let avail = end.saturating_sub(page.main.x + width(right) + 4);

        let mut row = PaneRow::at(c, page.footer_hint_y(), 0, BACKDROP);
        row.pad(page.main.x);
        if let Some((status, error)) = &self.status {
            row.t(if *error { RED } else { GREEN }, &fit(status, avail));
        } else {
            // Tighten the spacing when the hints area is narrow so one more
            // binding fits before the edge.
            let gap = if avail >= 60 { 3 } else { 2 };
            let mut used = 0usize;
            for (i, (key, label)) in hints.iter().enumerate() {
                let gap = if i == 0 { 0 } else { gap };
                let need = gap + width(key) + 1 + width(label);
                if used + need > avail {
                    break;
                }
                if gap > 0 {
                    row.t(FAINT, "   ");
                    used += gap;
                }
                row.t(GRAY, key);
                row.t(FAINT, " ");
                row.t(FAINT, label);
                used += need - gap;
            }
        }
        let x = end.saturating_sub(width(right));
        row.pad(x);
        row.t(FAINT, right);
    }
}
