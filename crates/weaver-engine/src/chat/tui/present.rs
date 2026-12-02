//! Presenting frames: send the terminal only the cells that changed.
//!
//! Screens are composed as whole frames (a string of rows with SGR colour
//! codes), which keeps drawing simple. Sending every frame whole, though, is
//! tens of kilobytes at up to 60 frames a second, and a terminal that does not
//! implement synchronized output (VTE before 0.80, so GNOME Terminal and Black
//! Box) paints those bytes as they arrive: with motion on, frames tear. So the
//! frame is read back into cells, compared with the last frame sent, and only
//! the runs that differ are written. A moving selection costs a few hundred
//! bytes instead of a full screen.

#![allow(unused_imports)]
use super::*;
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Style {
    fg: Option<Rgb>,
    bg: Option<Rgb>,
    bold: bool,
    italic: bool,
    underline: bool,
    reverse: bool,
}

impl Style {
    fn sgr(&self, out: &mut String) {
        out.push_str("\x1b[0");
        if self.bold {
            out.push_str(";1");
        }
        if self.italic {
            out.push_str(";3");
        }
        if self.underline {
            out.push_str(";4");
        }
        if self.reverse {
            out.push_str(";7");
        }
        if let Some((r, g, b)) = self.fg {
            out.push_str(&format!(";38;2;{r};{g};{b}"));
        }
        if let Some((r, g, b)) = self.bg {
            out.push_str(&format!(";48;2;{r};{g};{b}"));
        }
        out.push('m');
    }

    fn apply(&mut self, params: &str) {
        let p: Vec<u16> = if params.is_empty() {
            vec![0]
        } else {
            params.split(';').map(|v| v.parse().unwrap_or(0)).collect()
        };
        let mut i = 0;
        while i < p.len() {
            match p[i] {
                0 => *self = Style::default(),
                1 => self.bold = true,
                3 => self.italic = true,
                4 => self.underline = true,
                7 => self.reverse = true,
                22 => self.bold = false,
                23 => self.italic = false,
                24 => self.underline = false,
                27 => self.reverse = false,
                39 => self.fg = None,
                49 => self.bg = None,
                38 | 48 if p.get(i + 1) == Some(&2) && i + 4 < p.len() => {
                    let c = (p[i + 2] as u8, p[i + 3] as u8, p[i + 4] as u8);
                    if p[i] == 38 {
                        self.fg = Some(c);
                    } else {
                        self.bg = Some(c);
                    }
                    i += 4;
                }
                _ => {}
            }
            i += 1;
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Cell {
    /// The glyph, with any zero-width marks; empty for the right half of a
    /// wide character.
    text: String,
    style: Style,
}

impl Cell {
    fn blank(style: Style) -> Cell {
        Cell { text: " ".into(), style }
    }
}

struct Screen {
    w: usize,
    h: usize,
    cells: Vec<Cell>,
}

static LAST: Mutex<Option<Screen>> = Mutex::new(None);

/// Forget what is on screen, so the next frame is sent whole. Called whenever
/// something other than a frame touches the terminal.
pub(crate) fn invalidate() {
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Read a composed frame back into cells, the way a terminal would draw it.
fn parse(frame: &str, w: usize, h: usize) -> Vec<Cell> {
    let mut cells = vec![Cell::blank(Style::default()); w * h];
    let (mut x, mut y) = (0usize, 0usize);
    let mut style = Style::default();
    let mut it = frame.chars().peekable();
    while let Some(ch) = it.next() {
        if ch == '\x1b' {
            if it.peek() != Some(&'[') {
                continue;
            }
            it.next();
            let mut params = String::new();
            let mut fin = '\0';
            for c in it.by_ref() {
                if c.is_ascii_alphabetic() {
                    fin = c;
                    break;
                }
                params.push(c);
            }
            match fin {
                'm' => style.apply(&params),
                'H' => {
                    let mut p = params.split(';').map(|v| v.parse::<usize>().unwrap_or(1));
                    y = p.next().unwrap_or(1).saturating_sub(1);
                    x = p.next().unwrap_or(1).saturating_sub(1);
                }
                'K' if y < h => {
                    for cx in x..w {
                        cells[y * w + cx] = Cell::blank(Style { bg: style.bg, ..Style::default() });
                    }
                }
                'J' => {
                    for i in (y * w + x).min(w * h)..w * h {
                        cells[i] = Cell::blank(Style { bg: style.bg, ..Style::default() });
                    }
                }
                _ => {}
            }
            continue;
        }
        let cw = char_width(ch);
        if cw == 0 {
            if x > 0 && y < h && x <= w {
                cells[y * w + x - 1].text.push(ch);
            }
            continue;
        }
        if y < h && x + cw <= w {
            cells[y * w + x] = Cell { text: ch.to_string(), style };
            if cw == 2 {
                cells[y * w + x + 1] = Cell { text: String::new(), style };
            }
        }
        x += cw;
    }
    cells
}

/// The bytes that turn the screen into `frame`: the frame itself the first
/// time (or after a resize), and only the changed cells after that.
pub(crate) fn present(frame: &str, w: usize, h: usize) -> String {
    let cells = parse(frame, w, h);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let out = match last.as_ref() {
        Some(prev) if prev.w == w && prev.h == h => diff(&prev.cells, &cells, w, h),
        _ => frame.to_string(),
    };
    *last = Some(Screen { w, h, cells });
    out
}

fn diff(prev: &[Cell], next: &[Cell], w: usize, h: usize) -> String {
    let mut out = String::new();
    let mut pen: Option<Style> = None;
    for y in 0..h {
        let row = y * w;
        let mut x = 0;
        while x < w {
            if prev[row + x] == next[row + x] {
                x += 1;
                continue;
            }
            // Start a run on a whole glyph, never on a wide character's half.
            let mut start = x;
            if next[row + start].text.is_empty() && start > 0 {
                start -= 1;
            }
            out.push_str(&format!("\x1b[{};{}H", y + 1, start + 1));
            let mut cx = start;
            // Keep writing through short stretches of unchanged cells: a
            // cursor move costs more than a couple of cells.
            let mut same = 0;
            while cx < w {
                let cell = &next[row + cx];
                if prev[row + cx] == *cell {
                    same += 1;
                    if same > 4 {
                        break;
                    }
                } else {
                    same = 0;
                }
                if !cell.text.is_empty() {
                    if pen != Some(cell.style) {
                        cell.style.sgr(&mut out);
                        pen = Some(cell.style);
                    }
                    out.push_str(&cell.text);
                }
                cx += 1;
            }
            x = cx;
        }
    }
    if out.is_empty() {
        return out;
    }
    format!("\x1b[?2026h{out}\x1b[0m\x1b[?2026l")
}
