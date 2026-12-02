#![allow(unused_imports)]
use super::*;

pub(crate) struct Line {
    pub(crate) text: String,
    pub(crate) width: usize,
}

impl Line {
    pub(crate) fn new() -> Line {
        Line {
            text: String::new(),
            width: 0,
        }
    }

    /// Append a control sequence. Unlike [`push`](Self::push), this is not
    /// visible text and must not move the layout cursor.
    pub(crate) fn code(&mut self, code: &str) {
        self.text.push_str(code);
    }

    pub(crate) fn styled(&mut self, pal: &Palette, code: &str, text: &str) {
        self.text.push_str(&pal.paint(code, text));
        self.width += width(text);
    }

    pub(crate) fn pad(&mut self, to: usize) {
        if self.width < to {
            self.text.push_str(&" ".repeat(to - self.width));
            self.width = to;
        }
    }

    
}

pub(crate) struct Canvas {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) pal: Palette,
    pub(crate) lines: Vec<Line>,
}

impl Canvas {
    pub(crate) fn new(w: usize, h: usize, pal: Palette) -> Canvas {
        Canvas {
            w,
            h,
            pal,
            lines: (0..h).map(|_| Line::new()).collect(),
        }
    }

    pub(crate) fn line(&mut self, y: usize) -> &mut Line {
        &mut self.lines[y.min(self.h.saturating_sub(1))]
    }

    pub(crate) fn center(&mut self, y: usize, text: &str, code: &str) {
        if y >= self.h {
            return;
        }
        let pal = self.pal;
        let x = self.w.saturating_sub(width(text)) / 2;
        let line = self.line(y);
        line.pad(x);
        line.styled(&pal, code, text);
    }

    pub(crate) fn render(&self) -> Result<(), String> {
        let out = self.frame();
        let mut stdout = io::stdout();
        stdout
            .write_all(out.as_bytes())
            .and_then(|_| stdout.flush())
            .map_err(|e| e.to_string())
    }

    /// One repaint, as the bytes that go to the terminal.
    pub(crate) fn frame(&self) -> String {
        let mut out = String::with_capacity(self.w * self.h + 128);
        // Absolute rows instead of CR/LF: a row that fills the last cell can
        // leave a terminal in a pending-wrap state, and some terminals scroll
        // on the following newline. Positioning each row removes that whole
        // class of frame drift. The synchronized-output pair lets terminals
        // that support it present the frame in one paint.
        out.push_str("\x1b[?2026h");
        for (i, line) in self.lines.iter().enumerate() {
            out.push_str("\x1b[");
            out.push_str(&(i + 1).to_string());
            out.push_str(";1H");
            // Every row sits on the backdrop; panes paint their own fill over
            // it. Resetting before the tail keeps rows that end inside a pane
            // from bleeding their background into the right margin.
            if self.pal.on {
                out.push_str(BACKDROP);
            }
            out.push_str(&line.text);
            if self.pal.on {
                out.push_str(RESET);
                out.push_str(BACKDROP);
            }
            let tail = self.w.saturating_sub(line.width);
            if tail > 0 {
                out.push_str(&" ".repeat(tail));
                // Erase only when cells are left over. On a row that already
                // fills the width the cursor sits in the last column with a
                // wrap pending, and an erase there eats that final cell (the
                // corner of a full-width bar or a right-aligned measurement).
                out.push_str("\x1b[K");
            }
            out.push_str(RESET);
        }
        out.push_str("\x1b[J\x1b[?2026l");
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Rect {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
}

impl Rect {
    pub(crate) fn inner_w(&self) -> usize {
        self.w.saturating_sub(4)
    }

    pub(crate) fn last_row(&self) -> usize {
        self.y + self.h.saturating_sub(1)
    }
}

pub(crate) struct PaneRow<'a> {
    pub(crate) line: &'a mut Line,
    pub(crate) pal: Palette,
    pub(crate) bg: &'static str,
}

impl<'a> PaneRow<'a> {
    pub(crate) fn at(c: &'a mut Canvas, y: usize, x: usize, bg: &'static str) -> PaneRow<'a> {
        let pal = c.pal;
        let line = c.line(y);
        // Any gap before this pane is backdrop, even when another pane on the
        // same row has already drawn its right border.
        if pal.on {
            line.code(BACKDROP);
        }
        line.pad(x);
        if pal.on {
            line.code(bg);
        }
        PaneRow { line, pal, bg }
    }

    pub(crate) fn t(&mut self, fg: &str, text: &str) {
        self.line.styled(&self.pal, fg, text);
        if self.pal.on {
            self.line.code(self.bg);
        }
    }

    pub(crate) fn set_bg(&mut self, bg: &'static str) {
        self.bg = bg;
        if self.pal.on {
            self.line.code(bg);
        }
    }

    pub(crate) fn pad(&mut self, to: usize) {
        self.line.pad(to);
    }

    pub(crate) fn width(&self) -> usize {
        self.line.width
    }
}

/// (half block, full block) colours for a pane edge at row `y`. A secondary
/// pane's rail is mixed toward the backdrop so it stays quieter than the
/// active one.
pub(crate) fn rail_ink(y: usize, r: Rect, dim: bool) -> (String, String) {
    let f = if r.h <= 1 {
        0.0
    } else {
        (y.saturating_sub(r.y) as f64 / (r.h - 1) as f64).clamp(0.0, 1.0)
    };
    let (from, to, u) = if f < 0.5 {
        (RAIL_TOP, RAIL_MID, f * 2.0)
    } else {
        (RAIL_MID, RAIL_END, (f - 0.5) * 2.0)
    };
    let mix = |a: (u8, u8, u8), b: (u8, u8, u8)| {
                // A secondary rail is mixed toward the backdrop instead of brightened.
        let dim_to = (5.0, 6.0, 7.0);
        let cell = |x: u8, y: u8, floor: f64| {
            let v = x as f64 + (y as f64 - x as f64) * u;
            if dim {
                (v * 0.55 + floor * 0.45).round() as u8
            } else {
                v.round() as u8
            }
        };
        format!(
            "\x1b[38;2;{};{};{}m",
            cell(a.0, b.0, dim_to.0),
            cell(a.1, b.1, dim_to.1),
            cell(a.2, b.2, dim_to.2)
        )
    };
    (mix(from.0, to.0), mix(from.1, to.1))
}

pub(crate) fn pane_row<F>(c: &mut Canvas, r: Rect, y: usize, bg: &'static str, border: &str, f: F)
where
    F: FnOnce(&mut PaneRow),
{
    if y < r.y || y > r.last_row() {
        return;
    }
    let (edge, lit) = rail_ink(y, r, border != BORDER_LIT);
    let mut row = PaneRow::at(c, y, r.x, bg);
    row.t(&edge, "▌");
    row.t(&lit, "█");
    row.pad(r.x + 4);
    f(&mut row);
    row.pad(r.x + r.w);
}

/// Paint the empty interior of a pane. Rows already touched by content keep
/// whatever they drew; this is what carries the rails down the empty rows.
pub(crate) fn fill_body(c: &mut Canvas, r: Rect, bg: &'static str, border: &str) {
    for y in r.y..=r.last_row() {
        if y >= c.h {
            break;
        }
        if c.lines[y].width > r.x {
            continue;
        }
        let (edge, lit) = rail_ink(y, r, border != BORDER_LIT);
        let mut row = PaneRow::at(c, y, r.x, bg);
        row.t(&edge, "▌");
        row.t(&lit, "█");
        row.pad(r.x + r.w);
    }
}
