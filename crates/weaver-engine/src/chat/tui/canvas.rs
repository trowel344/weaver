#![allow(unused_imports)]
use super::*;

pub(crate) struct Line {
    pub(crate) text: String,
    pub(crate) width: usize,
    /// The row this line is drawn on, and the frame's backdrop field: gaps
    /// that fall on the backdrop are drawn from it instead of blank.
    pub(crate) y: usize,
    pub(crate) field: Option<Field>,
    /// The background in force is the backdrop (not a pane's fill).
    pub(crate) on_backdrop: bool,
}

impl Line {
    pub(crate) fn new() -> Line {
        Line {
            text: String::new(),
            width: 0,
            y: 0,
            field: None,
            on_backdrop: true,
        }
    }

    /// Append a control sequence. Unlike [`push`](Self::push), this is not
    /// visible text and must not move the layout cursor.
    pub(crate) fn code(&mut self, code: &str) {
        if code == BACKDROP {
            self.on_backdrop = true;
        } else if code.contains("[48;") {
            self.on_backdrop = false;
        }
        self.text.push_str(code);
    }

    pub(crate) fn styled(&mut self, pal: &Palette, code: &str, text: &str) {
        self.text.push_str(&pal.paint(code, text));
        self.width += width(text);
        if pal.on && !code.is_empty() {
            // `paint` ends in a reset: whatever was under the text, the
            // background is no longer a pane's until one is set again.
            self.on_backdrop = true;
        }
    }

    pub(crate) fn pad(&mut self, to: usize) {
        if self.width >= to {
            return;
        }
        match self.field {
            Some(f) if self.on_backdrop => {
                field_run(&mut self.text, &f, self.y, self.width, to);
            }
            _ => self.text.push_str(&" ".repeat(to - self.width)),
        }
        self.width = to;
    }

    
}

pub(crate) struct Canvas {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) pal: Palette,
    pub(crate) lines: Vec<Line>,
    /// A lit segment on one pane's rail, `(pane x, top row, height)` in rows
    /// with fractions: the selection indicator, drawn at eighth-row precision
    /// so it can glide.
    pub(crate) rail_mark: Option<(usize, f64, f64)>,
}

impl Canvas {
    pub(crate) fn new(w: usize, h: usize, pal: Palette) -> Canvas {
        Canvas {
            w,
            h,
            pal,
            lines: (0..h).map(|_| Line::new()).collect(),
            rail_mark: None,
        }
    }

    /// Draw the backdrop from `field`: every gap on the backdrop, from here on.
    pub(crate) fn with_field(mut self, field: Field) -> Canvas {
        for (y, line) in self.lines.iter_mut().enumerate() {
            line.y = y;
            line.field = Some(field);
        }
        self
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
        let out = present::present(&self.frame(), self.w, self.h);
        if out.is_empty() {
            return Ok(());
        }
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
                match line.field {
                    // The last cell is left to the erase below, so nothing
                    // is ever painted flush into the final column.
                    Some(f) => field_run(&mut out, &f, i, line.width, self.w - 1),
                    None => out.push_str(&" ".repeat(tail)),
                }
                // Erase only when cells are left over. On a row that already
                // fills the width the cursor sits in the last column with a
                // wrap pending, and an erase there eats that final cell (the
                // corner of a full-width bar or a right-aligned measurement).
                out.push_str("\x1b[K");
            }
            out.push_str(RESET);
        }
        // No erase-below here: every row is painted edge to edge, and an erase
        // issued after the reset above cleared the bottom-right cell to the
        // terminal's own background, a visible notch in the corner.
        out.push_str("\x1b[?2026l");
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
    pub(crate) bg: String,
}

impl<'a> PaneRow<'a> {
    pub(crate) fn at(c: &'a mut Canvas, y: usize, x: usize, bg: &str) -> PaneRow<'a> {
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
        PaneRow { line, pal, bg: bg.to_string() }
    }

    pub(crate) fn t(&mut self, fg: &str, text: &str) {
        self.line.styled(&self.pal, fg, text);
        if self.pal.on {
            self.line.code(&self.bg);
        }
    }

    pub(crate) fn set_bg(&mut self, bg: &str) {
        self.bg = bg.to_string();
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

    /// Colours are on (not `NO_COLOR` or a dumb terminal).
    pub(crate) fn colour(&self) -> bool {
        self.pal.on
    }
}

/// (half block, full block) colours for a pane edge at row `y`. A secondary
/// pane's rail is mixed toward the backdrop so it stays quieter than the
/// active one.
pub(crate) fn rail_ink(y: usize, r: Rect, dim: bool, field: Option<Field>) -> (String, String) {
    // Where the backdrop's light passes, the edge catches it.
    let glow = field.map(|f| f.glow(r.x, y)).unwrap_or(0.0) * if dim { 0.25 } else { 0.45 };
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
        let dim_to = (BACKDROP_RGB.0 as f64, BACKDROP_RGB.1 as f64, BACKDROP_RGB.2 as f64);
        let cell = |x: u8, y: u8, floor: f64| {
            let v = x as f64 + (y as f64 - x as f64) * u;
            if dim {
                (v * 0.55 + floor * 0.45).round() as u8
            } else {
                v.round() as u8
            }
        };
        let base = (cell(a.0, b.0, dim_to.0), cell(a.1, b.1, dim_to.1), cell(a.2, b.2, dim_to.2));
        motion::fg(motion::mix(base, (246, 247, 249), glow))
    };
    (mix(from.0, to.0), mix(from.1, to.1))
}

pub(crate) fn pane_row<F>(c: &mut Canvas, r: Rect, y: usize, bg: &str, border: &str, f: F)
where
    F: FnOnce(&mut PaneRow),
{
    if y < r.y || y > r.last_row() {
        return;
    }
    let (edge, lit) = rail_ink(y, r, border != BORDER_LIT, c.lines.first().and_then(|l| l.field));
    let mark = c.rail_mark.filter(|m| m.0 == r.x).map(|m| (m.1, m.2));
    let mut row = PaneRow::at(c, y, r.x, bg);
    row.t(&edge, "▌");
    lit_cell(&mut row, &lit, y, mark);
    row.pad(r.x + 4);
    f(&mut row);
    row.pad(r.x + r.w);
}

/// Paint the empty interior of a pane. Rows already touched by content keep
/// whatever they drew; this is what carries the rails down the empty rows.
pub(crate) fn fill_body(c: &mut Canvas, r: Rect, bg: &str, border: &str) {
    caps(c, r, bg, border);
    for y in r.y..=r.last_row() {
        if y >= c.h {
            break;
        }
        if c.lines[y].width > r.x {
            continue;
        }
        let (edge, lit) = rail_ink(y, r, border != BORDER_LIT, c.lines.first().and_then(|l| l.field));
        let mark = c.rail_mark.filter(|m| m.0 == r.x).map(|m| (m.1, m.2));
        let mut row = PaneRow::at(c, y, r.x, bg);
        row.t(&edge, "▌");
        lit_cell(&mut row, &lit, y, mark);
        row.pad(r.x + r.w);
    }
}

/// Backdrop cells `x0..x1` of row `y`, drawn from the field: a dot where the
/// grid has one, a blank elsewhere. Ends on the default foreground so text that
/// follows without a colour of its own is not tinted like a dot.
pub(crate) fn field_run(out: &mut String, f: &Field, y: usize, x0: usize, x1: usize) {
    out.push_str(BACKDROP);
    let mut inked = false;
    for x in x0..x1 {
        // A dot never touches what is drawn beside the gap.
        let edge = (x == x0 && x0 > 0) || x + 1 == x1;
        match if edge { None } else { f.dot(x, y) } {
            Some(c) => {
                out.push_str(&motion::fg(c));
                out.push('·');
                inked = true;
            }
            None => out.push(' '),
        }
    }
    if inked {
        out.push_str("\x1b[39m");
    }
}

/// Half-row caps above and below a pane: `▄` on the row over it and `▀` on the
/// row under it, in the pane's own colours. The window then starts and ends
/// half a row out from its content, which reads as a soft slab floating on the
/// backdrop rather than a block cut out of it. Drawn only where the rows are
/// free (the layout leaves one above and below every pane).
pub(crate) fn caps(c: &mut Canvas, r: Rect, bg: &str, border: &str) {
    if r.w < 3 || !c.pal.on {
        return;
    }
    let field = c.lines.first().and_then(|l| l.field);
    let body = bg.replacen("[48;", "[38;", 1);
    for (y, edge_y, corner, half) in [
        (r.y.checked_sub(1), r.y, "▖", "▄"),
        (Some(r.last_row() + 1), r.last_row(), "▘", "▀"),
    ] {
        let Some(y) = y else { continue };
        if y >= c.h || c.lines[y].width > r.x {
            continue;
        }
        let (edge, lit) = rail_ink(edge_y, r, border != BORDER_LIT, field);
        let mut row = PaneRow::at(c, y, r.x, BACKDROP);
        row.t(&edge, corner);
        row.t(&lit, half);
        row.t(&body, &half.repeat(r.w - 2));
    }
}

/// The rail's inner cell on row `y`. Where the selection mark `(top, height)`
/// covers it the cell is lit white; where the mark's end falls inside the cell
/// a lower block splits it at the right eighth, so the mark moves smoothly
/// rather than a whole row at a time.
pub(crate) fn lit_cell(row: &mut PaneRow, lit: &str, y: usize, mark: Option<(f64, f64)>) {
    const MARK: Rgb = (248, 249, 251);
    let Some((top, h)) = mark else {
        row.t(lit, "█");
        return;
    };
    let (c0, c1) = (y as f64, y as f64 + 1.0);
    let (a, b) = (top.max(c0), (top + h).min(c1));
    if b - a < 1.0 / 16.0 {
        row.t(lit, "█");
        return;
    }
    let lit_bg = lit.replacen("[38;", "[48;", 1);
    let mark_fg = motion::fg(MARK);
    let mark_bg = motion::bg(MARK);
    let eighths = |x: f64| ((x * 8.0).round() as usize).min(8);
    if a <= c0 + 1.0 / 16.0 && b >= c1 - 1.0 / 16.0 {
        row.t(&mark_fg, "█");
    } else if b >= c1 - 1.0 / 16.0 {
        // The mark starts inside this cell and fills its lower part.
        row.t(&format!("{mark_fg}{lit_bg}"), motion::LOWER[eighths(c1 - a)]);
    } else {
        // The mark ends inside this cell: its upper part is lit, so the lower
        // remainder is drawn in the rail's colour over a lit cell.
        let fg = lit;
        row.t(&format!("{fg}{mark_bg}"), motion::LOWER[eighths(c1 - b)]);
    }
}
