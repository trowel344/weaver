#![allow(unused_imports)]
use super::*;

impl Setup {
    pub(crate) fn render(&self, w: usize, h: usize) -> Result<(), String> {
        let pal = Palette::new();
        let mut c = Canvas::new(w, h, pal);
        self.hits.borrow_mut().clear();
        // The dot field stays on the import screen; the start screen and the
        // settings sheet sit on a plain backdrop, so the list reads cleanly.
        if pal.on && self.importing.is_some() {
            c = c.with_field(Field::new(w, h));
        }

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

        if let Some(imp) = &self.importing {
            return self.render_import(c, imp, w, h);
        }
        match self.tab {
            Tab::Models => {
                self.render_home(&mut c, w, h);
                if matches!(self.edit, Some(EditKind::CustomPath)) {
                    let x0 = w.saturating_sub(w.saturating_sub(8).min(150)) / 2;
                    let mut row = PaneRow::at(&mut c, h.saturating_sub(3), x0, BACKDROP);
                    row.t(TEXT, "folder  ");
                    self.render_editor(&mut row, w.saturating_sub(x0 + 20));
                }
            }
            Tab::Settings => self.render_sheet(&mut c, w, h),
        }
        c.render()
    }

    /// The import screen: one card with what is being imported, how long it
    /// has taken, and the packer's latest line.
    pub(crate) fn render_import(&self, mut c: Canvas, imp: &Importing, w: usize, h: usize) -> Result<(), String> {
        let pw = w.saturating_sub(6).min(72);
        let card = Rect { x: w.saturating_sub(pw) / 2, y: h.saturating_sub(9) / 2, w: pw, h: 9.min(h) };
        let secs = imp.since.elapsed().as_secs();
        let spin = SPIN[(imp.since.elapsed().as_millis() / 90) as usize % SPIN.len()];
        let progress = import_progress();
        pane_row(&mut c, card, card.y + 1, PANEL, BORDER_LIT, |row| {
            row.t(TEXT_BOLD, "Importing ");
            row.t(TEXT, &fit(&imp.name, card.inner_w().saturating_sub(10)));
        });
        pane_row(&mut c, card, card.y + 3, PANEL, BORDER_LIT, |row| {
            row.t(ACCENT, spin);
            row.t(GRAY, &format!("  {}:{:02}", secs / 60, secs % 60));
            row.t(FAINT, "   config, tokenizer, then the experts are packed");
        });
        pane_row(&mut c, card, card.y + 5, PANEL, BORDER_LIT, |row| {
            row.t(FAINT, &fit(&progress, card.inner_w()));
        });
        pane_row(&mut c, card, card.y + 7, PANEL, BORDER_LIT, |row| {
            row.t(FAINT, "a mixture of experts takes a few minutes  ·  ctrl-c quits");
        });
        fill_body(&mut c, card, PANEL, BORDER_LIT);
        c.render()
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

}
