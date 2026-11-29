//! The terminal start-up flow for `weaver`.
//!
//! Two screens live here: a setup screen with `Model / Settings / Advanced`
//! tabs, and the full-screen conversation view. Selecting a checkpoint keeps
//! the alternate screen alive through loading and drops straight into chat.
//!
//! This is deliberately dependency-free. Terminal raw mode is driven through
//! `stty`; colours are ANSI SGR; layout is built a line at a time. The chat
//! engine is Linux/CUDA-first, so relying on a POSIX `stty` here is in keeping
//! with the rest of the project.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::cfg::{ArchConfig, AttnKind};
use crate::gpu;
use weaver_model::json::Json;

use super::{detect_model, Opts, Session, StreamKind};

const RESET: &str = "\x1b[0m";

// A dark, cool palette: a clean near-black backdrop, neutral graphite windows,
// and a single burnt-blue accent (#658DA6 and its lighter tints). Backgrounds
// are part of the palette because the setup screen is built from floating
// panes rather than rule-separated sections. Truecolor keeps the accent's
// deliberate desaturation; a terminal without it falls back to its default
// foreground, which leaves the layout readable.
const BACKDROP: &str = "\x1b[48;2;5;6;7m";
const PANEL: &str = "\x1b[48;2;11;12;14m";
const PANEL_SOFT: &str = "\x1b[48;2;9;10;12m";
const PANEL_RAISED: &str = "\x1b[48;2;20;22;25m";
const BORDER: &str = "\x1b[38;2;38;47;55m";
const BORDER_LIT: &str = "\x1b[38;2;76;108;130m";
const ACCENT: &str = "\x1b[38;2;101;141;166m";
const ACCENT_BOLD: &str = "\x1b[1m\x1b[38;2;141;181;204m";
const TEAL: &str = "\x1b[38;2;138;175;192m";
const GREEN: &str = "\x1b[38;2;126;168;141m";
const RED: &str = "\x1b[38;2;200;138;128m";
const GRAY: &str = "\x1b[38;2;156;166;172m";
const FAINT: &str = "\x1b[38;2;94;105;112m";
const TEXT: &str = "\x1b[38;2;227;231;233m";
const TEXT_BOLD: &str = "\x1b[1m\x1b[38;2;238;242;244m";
/// Section labels: bold and dim, so headings separate blocks of content by
/// weight alone and never need a colour of their own.
const LABEL: &str = "\x1b[1m\x1b[38;2;107;117;124m";
/// Code and table rows: a cool tint that separates model-formatted blocks from
/// prose without the weight of a background fill.
const CODE: &str = "\x1b[38;2;160;190;205m";
/// Emphasis: italic in the prose colour, so it never outshines the text.
const ITALIC: &str = "\x1b[3m\x1b[38;2;227;231;233m";
/// A link's label: underlined accent. The URL follows it in [`FAINT`].
const LINK: &str = "\x1b[4m\x1b[38;2;141;181;204m";
const CURSOR: &str = "\x1b[7m";
const SEL_BG: &str = PANEL_RAISED;

// Panes have no box borders. The left side is two cells: a half block that
// fades into the backdrop and a full block that stays lit on the inside, so
// the edge reads `▌█`. The right side is left open. The rail fades from top to
// bottom: burnt blue at the head, dark silver through the middle, and a dark
// grey a shade above the backdrop at the foot.
type Ink = ((u8, u8, u8), (u8, u8, u8));
const RAIL_TOP: Ink = ((76, 108, 130), (141, 181, 204));
const RAIL_MID: Ink = ((74, 80, 86), (142, 148, 154));
const RAIL_END: Ink = ((26, 29, 32), (50, 54, 58));

const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

const MIN_COLS: usize = 72;
const MIN_ROWS: usize = 22;
const PAGE_MAX: usize = 116;
/// The setup window keeps one fixed, comfortable column width.
const MAIN_W: usize = 55;
/// The profile beside it takes the rest of the row, up to this. It stays
/// narrower than the setup window so it reads as a companion, not a peer.
const PROFILE_MAX: usize = 48;
/// Width of the headline bars: slim columns, spaced across the pane, so the
/// numbers above them carry the reading and the colour only accents it.
const BAR_W: usize = 4;
/// The bars keep a compact, chart-like height even when the pane is tall; a
/// column that runs the whole profile reads as a wall of colour.
const BAR_H_MAX: usize = 12;

/// Run the terminal screens through setup, loading, and chat. The alternate
/// screen is entered once, so selecting a model does not flash back to the
/// shell while weights are prepared.
pub fn run(opts: Opts) -> Result<(), String> {
    let models = discover(&opts);
    let cuda = gpu::device_count() > 0;
    let _term = Terminal::enter()?;
    let mut input = Input::new();

    let setup = Setup::new(opts, models, cuda);
    let Some(mut opts) = setup.run(&mut input)? else {
        return Ok(());
    };
    opts.quiet = true;
    // The alternate screen owns the terminal now; engine diagnostics must not
    // write over the loading or chat frames.
    std::env::set_var("WEAVER_TUI", "1");

    let (w, h) = Terminal::size();
    draw_loading(w, h, &opts)?;
    let mut session = Session::load(&opts)?;
    Chat::run(&mut session, &mut input)
}

// ---------------------------------------------------------------------------
// Terminal
// ---------------------------------------------------------------------------

struct Terminal {
    saved: Option<String>,
}

impl Terminal {
    fn enter() -> Result<Terminal, String> {
        let saved = Command::new("stty")
            .arg("-g")
            .stdin(Stdio::inherit())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());

        let status = Command::new("stty")
            .args(["raw", "-echo", "min", "0", "time", "0"])
            .status()
            .map_err(|e| format!("start terminal raw mode: {e}"))?;
        if !status.success() {
            return Err("start terminal raw mode: stty failed".into());
        }

        print!("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H\x1b[0m");
        io::stdout().flush().map_err(|e| e.to_string())?;
        Ok(Terminal { saved })
    }

    fn size() -> (usize, usize) {
        let out = Command::new("stty")
            .arg("size")
            .stdin(Stdio::inherit())
            .output()
            .ok();
        if let Some(out) = out.filter(|o| o.status.success()) {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut it = text.split_whitespace();
            if let (Some(rows), Some(cols)) = (it.next(), it.next()) {
                if let (Ok(rows), Ok(cols)) = (rows.parse(), cols.parse()) {
                    if rows >= 10 && cols >= 20 {
                        return (cols, rows);
                    }
                }
            }
        }
        (80, 24)
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        print!("\x1b[0m\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
        if let Some(saved) = self.saved.take() {
            let _ = Command::new("stty").arg(saved).status();
        } else {
            let _ = Command::new("stty").arg("sane").status();
        }
    }
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Up,
    Down,
    Left,
    Right,
    Tab,
    BackTab,
    Enter,
    Esc,
    Backspace,
    Delete,
    Home,
    End,
    Char(char),
    CtrlC,
    CtrlD,
    CtrlT,
}

struct Input {
    stdin: io::Stdin,
    buf: Vec<u8>,
    esc_at: Option<Instant>,
    /// Keys read while a reply was streaming, handed back in order so typed
    /// ahead input is not swallowed by the cancel check.
    pushback: Vec<Key>,
}

impl Input {
    fn new() -> Input {
        Input {
            stdin: io::stdin(),
            buf: Vec::new(),
            esc_at: None,
            pushback: Vec::new(),
        }
    }

    /// Hand a key back to the next [`read_key`](Self::read_key).
    fn unread(&mut self, key: Key) {
        self.pushback.push(key);
    }

    /// Take a key that has just arrived, without sleeping and without touching
    /// keys already queued for the composer.
    ///
    /// This is what the streaming cancel check uses. Handing it a queued key
    /// would put that check back where it started: the sink re-queues every
    /// key except Esc and Ctrl-C, so one letter typed during a reply used to
    /// spin forever and wedge the TUI until it was killed. Queued keys are
    /// typed-ahead text, not input for this check.
    fn poll_new(&mut self) -> Option<Key> {
        let mut stdin = io::stdin();
        self.poll_new_from(&mut stdin)
    }

    /// [`Self::poll_new`] against an arbitrary reader, so tests never read the
    /// real terminal.
    fn poll_new_from(&mut self, stdin: &mut impl io::Read) -> Option<Key> {
        loop {
            if let Some(key) = self.next_key() {
                return Some(key);
            }
            let mut tmp = [0u8; 1];
            match stdin.read(&mut tmp) {
                Ok(0) => return None,
                Ok(n) => self.buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        }
    }

    /// Read one key. `Some(Duration::ZERO)` is a non-blocking poll.
    fn read_key(&mut self, timeout: Option<Duration>) -> Option<Key> {
        if !self.pushback.is_empty() {
            return Some(self.pushback.remove(0));
        }
        let deadline = timeout.map(|t| Instant::now() + t);
        loop {
            if let Some(key) = self.next_key() {
                return Some(key);
            }
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    return None;
                }
            }

            // One byte at a time: bytes the user types ahead must stay in the
            // terminal queue for the chat loop that follows these screens.
            let mut tmp = [0u8; 1];
            match self.stdin.read(&mut tmp) {
                Ok(0) => {}
                Ok(n) => {
                    self.buf.extend_from_slice(&tmp[..n]);
                    continue;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Some(Key::CtrlC),
            }

            match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return None;
                    }
                    std::thread::sleep((deadline - now).min(Duration::from_millis(8)));
                }
                None => std::thread::sleep(Duration::from_millis(8)),
            }
        }
    }

    fn next_key(&mut self) -> Option<Key> {
        if self.buf.is_empty() {
            self.esc_at = None;
            return None;
        }

        match self.buf[0] {
            b'\t' => {
                self.take(1);
                Some(Key::Tab)
            }
            b'\r' | b'\n' => {
                self.take(1);
                Some(Key::Enter)
            }
            0x7f | 0x08 => {
                self.take(1);
                Some(Key::Backspace)
            }
            0x03 => {
                self.take(1);
                Some(Key::CtrlC)
            }
            0x04 => {
                self.take(1);
                Some(Key::CtrlD)
            }
            0x14 => {
                self.take(1);
                Some(Key::CtrlT)
            }
            0x1b => self.escape_key(),
            b if b < 0x20 => {
                self.take(1);
                Some(Key::Char(b as char))
            }
            _ => self.utf8_key(),
        }
    }

    fn escape_key(&mut self) -> Option<Key> {
        let now = Instant::now();
        let first = *self.esc_at.get_or_insert(now);
        let expired = now.duration_since(first) >= Duration::from_millis(30);
        let len = self.buf.len();

        if len >= 3 && self.buf[1] == b'[' {
            let key = match self.buf[2] {
                b'A' => Some(Key::Up),
                b'B' => Some(Key::Down),
                b'C' => Some(Key::Right),
                b'D' => Some(Key::Left),
                b'H' => Some(Key::Home),
                b'F' => Some(Key::End),
                b'Z' => Some(Key::BackTab),
                _ => None,
            };
            if let Some(key) = key {
                self.take(3);
                self.esc_at = None;
                return Some(key);
            }

            if len >= 4 && self.buf[3] == b'~' {
                let key = match self.buf[2] {
                    b'1' | b'7' => Some(Key::Home),
                    b'3' => Some(Key::Delete),
                    b'4' | b'8' => Some(Key::End),
                    _ => None,
                };
                if let Some(key) = key {
                    self.take(4);
                    self.esc_at = None;
                    return Some(key);
                }
            }
        }

        if len >= 3 && self.buf[1] == b'O' {
            let key = match self.buf[2] {
                b'A' => Some(Key::Up),
                b'B' => Some(Key::Down),
                b'C' => Some(Key::Right),
                b'D' => Some(Key::Left),
                b'H' => Some(Key::Home),
                b'F' => Some(Key::End),
                _ => None,
            };
            if let Some(key) = key {
                self.take(3);
                self.esc_at = None;
                return Some(key);
            }
        }

        // Wait for the rest of an escape sequence. Without this, the `[` in
        // `\x1b[A` is treated as a completed (unknown) sequence and the arrow
        // key becomes Escape.
        if !expired
            && (len == 1
                || (len == 2 && (self.buf[1] == b'[' || self.buf[1] == b'O'))
                || (len == 3 && self.buf[1] == b'[' && self.buf[2].is_ascii_digit()))
        {
            return None;
        }

        // A lone Escape, or a sequence this UI does not know. Both mean "back".
        self.buf.clear();
        self.esc_at = None;
        Some(Key::Esc)
    }

    fn utf8_key(&mut self) -> Option<Key> {
        let b = self.buf[0];
        let need = if b < 0x80 {
            1
        } else if b >> 5 == 0b110 {
            2
        } else if b >> 4 == 0b1110 {
            3
        } else if b >> 3 == 0b11110 {
            4
        } else {
            1
        };

        if self.buf.len() < need {
            return None;
        }

        let text = std::str::from_utf8(&self.buf[..need]).ok();
        let ch = text
            .and_then(|s| s.chars().next())
            .unwrap_or(char::REPLACEMENT_CHARACTER);
        self.take(need);
        Some(Key::Char(ch))
    }

    fn take(&mut self, n: usize) {
        self.buf.drain(..n.min(self.buf.len()));
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Palette {
    on: bool,
}

impl Palette {
    fn new() -> Palette {
        Palette {
            on: std::env::var_os("NO_COLOR").is_none(),
        }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.on && !code.is_empty() {
            format!("{code}{text}{RESET}")
        } else {
            text.to_string()
        }
    }
}

struct Line {
    text: String,
    width: usize,
}

impl Line {
    fn new() -> Line {
        Line {
            text: String::new(),
            width: 0,
        }
    }

    /// Append a control sequence. Unlike [`push`](Self::push), this is not
    /// visible text and must not move the layout cursor.
    fn code(&mut self, code: &str) {
        self.text.push_str(code);
    }

    fn styled(&mut self, pal: &Palette, code: &str, text: &str) {
        self.text.push_str(&pal.paint(code, text));
        self.width += width(text);
    }

    fn pad(&mut self, to: usize) {
        if self.width < to {
            self.text.push_str(&" ".repeat(to - self.width));
            self.width = to;
        }
    }

    
}

struct Canvas {
    w: usize,
    h: usize,
    pal: Palette,
    lines: Vec<Line>,
}

impl Canvas {
    fn new(w: usize, h: usize, pal: Palette) -> Canvas {
        Canvas {
            w,
            h,
            pal,
            lines: (0..h).map(|_| Line::new()).collect(),
        }
    }

    fn line(&mut self, y: usize) -> &mut Line {
        &mut self.lines[y.min(self.h.saturating_sub(1))]
    }

    fn center(&mut self, y: usize, text: &str, code: &str) {
        if y >= self.h {
            return;
        }
        let pal = self.pal;
        let x = self.w.saturating_sub(width(text)) / 2;
        let line = self.line(y);
        line.pad(x);
        line.styled(&pal, code, text);
    }

    fn render(&self) -> Result<(), String> {
        let out = self.frame();
        let mut stdout = io::stdout();
        stdout
            .write_all(out.as_bytes())
            .and_then(|_| stdout.flush())
            .map_err(|e| e.to_string())
    }

    /// One repaint, as the bytes that go to the terminal.
    fn frame(&self) -> String {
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
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn inner_w(&self) -> usize {
        self.w.saturating_sub(4)
    }

    fn last_row(&self) -> usize {
        self.y + self.h.saturating_sub(1)
    }
}

struct PaneRow<'a> {
    line: &'a mut Line,
    pal: Palette,
    bg: &'static str,
}

impl<'a> PaneRow<'a> {
    fn at(c: &'a mut Canvas, y: usize, x: usize, bg: &'static str) -> PaneRow<'a> {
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

    fn t(&mut self, fg: &str, text: &str) {
        self.line.styled(&self.pal, fg, text);
        if self.pal.on {
            self.line.code(self.bg);
        }
    }

    fn set_bg(&mut self, bg: &'static str) {
        self.bg = bg;
        if self.pal.on {
            self.line.code(bg);
        }
    }

    fn pad(&mut self, to: usize) {
        self.line.pad(to);
    }

    fn width(&self) -> usize {
        self.line.width
    }
}

/// (half block, full block) colours for a pane edge at row `y`. A secondary
/// pane's rail is mixed toward the backdrop so it stays quieter than the
/// active one.
fn rail_ink(y: usize, r: Rect, dim: bool) -> (String, String) {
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

fn pane_row<F>(c: &mut Canvas, r: Rect, y: usize, bg: &'static str, border: &str, f: F)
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
fn fill_body(c: &mut Canvas, r: Rect, bg: &'static str, border: &str) {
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

fn width(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let mut cells = 0;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i] as u32;
        if c < 0x20 || (0x7F..=0x9F).contains(&c) || c == 0xFE0F {
            i += 1;
            continue;
        }
        if is_regional(c) {
            // A pair of regional indicators is one flag glyph, not two.
            cells += 2;
            if i + 1 < chars.len() && is_regional(chars[i + 1] as u32) {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if is_zero_width(c) {
            i += 1;
            continue;
        }

        let mut w = if is_wide(c) { 2 } else { 1 };
        i += 1;
        let mut emoji_presentation = false;
        while i < chars.len()
            && (chars[i] == '\u{FE0F}'
                || (is_zero_width(chars[i] as u32) && chars[i] != '\u{200D}'))
        {
            emoji_presentation |= chars[i] == '\u{FE0F}';
            i += 1;
        }
        if emoji_presentation && w == 1 {
            w = 2;
        }
        // ZWJ joins the following glyphs into the same two-cell cluster.
        let mut joined = false;
        while i < chars.len() && chars[i] == '\u{200D}' {
            joined = true;
            i += 1;
            if i < chars.len() {
                i += 1;
                while i < chars.len()
                    && (chars[i] == '\u{FE0F}'
                        || (is_zero_width(chars[i] as u32) && chars[i] != '\u{200D}'))
                {
                    i += 1;
                }
            }
        }
        if joined {
            w = 2;
        }
        cells += w;
    }
    cells
}

fn is_regional(c: u32) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&c)
}

/// Terminal cells used by one character. A layout cannot use `chars().count()`
/// here: an emoji or CJK glyph occupies two cells, while combining marks and
/// joiners occupy none. Counting cells is what keeps a painted row from
/// wrapping and shifting every row below it.
fn char_width(ch: char) -> usize {
    let c = ch as u32;
    if c == 0xFE0F {
        // Emoji presentation selector: conservatively reserve a cell. A base
        // emoji then measures 3 instead of 2, which is safe; the reverse error
        // makes the terminal wrap the row.
        return 1;
    }
    if c == 0x20E3 {
        // Combining enclosing keycap turns a digit into a two-cell glyph.
        return 1;
    }
    if c < 0x20 || (0x7F..=0x9F).contains(&c) || is_zero_width(c) {
        return 0;
    }
    if is_wide(c) {
        2
    } else {
        1
    }
}

fn is_zero_width(c: u32) -> bool {
    matches!(
        c,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0730..=0x074A
            | 0x07A6..=0x07B0
            | 0x07EB..=0x07F3
            | 0x0816..=0x082D
            | 0x0859..=0x085B
            | 0x08D3..=0x0902
            | 0x093A
            | 0x093C
            | 0x0941..=0x0948
            | 0x094D
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0x20D0..=0x20F0
            | 0xFE00..=0xFE0E
            | 0xFE20..=0xFE2F
            | 0x1F3FB..=0x1F3FF
            | 0xE0100..=0xE01EF
    )
}

fn is_wide(c: u32) -> bool {
    matches!(
        c,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3041..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xA000..=0xA4CF
            | 0xA960..=0xA97F
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1B000..=0x1B001
            | 0x1F000..=0x1FAFF
    )
}

fn fit(text: &str, max: usize) -> String {
    if width(text) <= max {
        return text.to_string();
    }
    if max == 0 {
        return String::new();
    }
    let content = max - 1;
    let mut out = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let w = char_width(ch);
        if used + w > content {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

fn short_path(path: &Path, max: usize) -> String {
    let text = path.display().to_string();
    if width(&text) <= max {
        return text;
    }
    let budget = max.saturating_sub(1);
    let mut tail = String::new();
    let mut used = 0;
    for ch in text.chars().rev() {
        let w = char_width(ch);
        if used + w > budget {
            break;
        }
        tail.push(ch);
        used += w;
    }
    let tail: String = tail.chars().rev().collect();
    format!("…{tail}")
}

fn human_bytes(n: u64) -> String {
    let (value, unit) = if n >= 1 << 30 || n >= 1000 << 20 {
        (n as f64 / (1u64 << 30) as f64, "GB")
    } else if n >= 1 << 20 {
        (n as f64 / (1u64 << 20) as f64, "MB")
    } else if n >= 1 << 10 {
        (n as f64 / (1u64 << 10) as f64, "KB")
    } else {
        return format!("{n} B");
    };
    if unit == "GB" || (value - value.round()).abs() >= 0.05 {
        format!("{value:.1} {unit}")
    } else {
        format!("{value:.0} {unit}")
    }
}

fn wrap(text: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let mut out = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let add = if line.is_empty() {
            width(word)
        } else {
            width(word) + 1
        };
        if !line.is_empty() && width(&line) + add > max {
            out.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

fn draw_loading(w: usize, h: usize, opts: &Opts) -> Result<(), String> {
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
enum Tab {
    Models,
    Settings,
    Advanced,
}

/// The setup screen's windows on a dark backdrop: the active pane (model
/// picker or settings) and, beside it, the selected checkpoint's profile.
#[derive(Clone, Copy)]
struct Page {
    h: usize,
    main: Rect,
    profile: Rect,
    header_y: usize,
    footer_y: usize,
}

impl Page {
    /// `t` runs from 0 (one centred setup window) to 1 (setup on the left,
    /// profile beside it on the right). The two share a single centred group,
    /// so the setup pane yields width as the profile takes it and the windows
    /// never overlap.
    fn with_profile(w: usize, h: usize, t: f64) -> Page {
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
    fn right(&self) -> usize {
        if self.profile.w > 0 {
            self.profile.x + self.profile.w
        } else {
            self.main.x + self.main.w
        }
    }

    fn content_top(&self) -> usize {
        self.main.y + 2
    }

    fn footer_hint_y(&self) -> usize {
        self.footer_y
    }
}

/// One gutter cell between the setup window and the profile beside it.
const SPLIT_GAP: usize = 3;

/// Lay out the setup window and the profile side by side. The setup window
/// holds its fixed width; at `t` 0 the profile has none and that single window
/// sits centred, and at 1 the profile fills the room beside it. Only the
/// profile eases in, so the setup column never reflows mid-animation.
fn split_rects(w: usize, h: usize, t: f64) -> (Rect, Rect) {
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

fn row_step(page: Page) -> usize {
    match page.h {
        0..=31 => 1,
        32..=43 => 2,
        _ => 2,
    }
}

impl Tab {
    fn next(self) -> Tab {
        match self {
            Tab::Models => Tab::Settings,
            Tab::Settings => Tab::Advanced,
            Tab::Advanced => Tab::Models,
        }
    }

    fn prev(self) -> Tab {
        match self {
            Tab::Models => Tab::Advanced,
            Tab::Settings => Tab::Models,
            Tab::Advanced => Tab::Settings,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Tab::Models => "Models",
            Tab::Settings => "Settings",
            Tab::Advanced => "Advanced",
        }
    }

    fn index(self) -> usize {
        match self {
            Tab::Models => 1,
            Tab::Settings => 2,
            Tab::Advanced => 3,
        }
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceChoice {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone)]
pub(crate) struct ModelInfo {
    pub(crate) arch: String,
    pub(crate) attention: String,
    pub(crate) layers: usize,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) max_ctx: Option<usize>,
    pub(crate) bytes: u64,
    /// Total parameters, in billions, from the shape in `config.json`. Experts
    /// count here even though a token only reads the routed ones.
    pub(crate) params: f64,
    pub(crate) instruct: bool,
}

#[derive(Clone)]
pub(crate) struct ModelEntry {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) packed: Option<(PathBuf, PathBuf)>,
    pub(crate) info: Result<ModelInfo, String>,
    pub(crate) custom: bool,
}

impl ModelEntry {
    fn tag(&self) -> (&'static str, &'static str) {
        if self.custom {
            return ("Custom", GRAY);
        }
        if self.packed.is_some() {
            return ("Packed", TEAL);
        }
        match &self.info {
            Err(_) => ("Error", RED),
            Ok(info) if info.instruct => ("Chat", GREEN),
            Ok(info) if info.arch.starts_with("MoE") => ("MoE", TEAL),
            Ok(_) => ("Base", ACCENT),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditKind {
    CustomPath,
    System,
    Seed,
}

struct Setup {
    opts: Opts,
    tab: Tab,
    models: Vec<ModelEntry>,
    model_sel: usize,
    settings_sel: usize,
    advanced_sel: usize,
    device: DeviceChoice,
    cuda: bool,
    edit: Option<EditKind>,
    input: Vec<char>,
    cursor: usize,
    status: Option<(String, bool)>,
    /// The model profile window is open, and how far its reveal animation has
    /// run (0 closed, 1 fully open). While it is open the selector still
    /// moves, so the profile keeps following the highlighted checkpoint.
    profile_open: bool,
    profile_t: f64,
    frame_clock: Instant,
}

impl Setup {
    fn new(opts: Opts, models: Vec<ModelEntry>, cuda: bool) -> Setup {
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

    fn run(mut self, input: &mut Input) -> Result<Option<Opts>, String> {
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

    fn animating(&self) -> bool {
        let target = if self.profile_open { 1.0 } else { 0.0 };
        (self.profile_t - target).abs() > 0.001
    }

    /// Advance the profile-window reveal. Returns true when the frame changed.
    fn tick_profile(&mut self) -> bool {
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

    fn move_up(&mut self) {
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

    fn move_down(&mut self) {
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

    fn adjust(&mut self, direction: i32) {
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

    fn activate(&mut self) -> Result<Option<Opts>, String> {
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

    fn start(&mut self) -> Result<Option<Opts>, String> {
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

    fn begin_edit(&mut self, kind: EditKind) {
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

    fn handle_edit(&mut self, key: Key) {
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

    fn insert_text(&mut self, text: &str) {
        for ch in text.chars() {
            self.input.insert(self.cursor, ch);
            self.cursor += 1;
        }
    }

    fn commit_custom_path(&mut self, text: &str) {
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

    fn rescan(&mut self) {
        let models = discover(&self.opts);
        self.models = models;
        self.model_sel = self.model_sel.min(self.models.len().saturating_sub(1));
        self.status = Some(("checkpoint list refreshed".into(), false));
    }

    // -- rendering ---------------------------------------------------------

    fn render(&self, w: usize, h: usize) -> Result<(), String> {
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
    fn render_profile(&self, c: &mut Canvas, page: Page) {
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

    fn render_header(&self, c: &mut Canvas, page: Page) {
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

    fn render_tabs(&self, c: &mut Canvas, page: Page) {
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

    fn render_models(&self, c: &mut Canvas, page: Page) {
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

    fn render_custom_path(&self, c: &mut Canvas, page: Page, top: usize) {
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

    fn render_settings(&self, c: &mut Canvas, page: Page) {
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

    fn render_advanced(&self, c: &mut Canvas, page: Page) {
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

    fn note_row(&self, c: &mut Canvas, page: Page, y: usize, text: &str) {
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

    fn setting_row(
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

    fn system_row(&self, c: &mut Canvas, page: Page, y: usize, selected: bool) {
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

    fn render_bench(&self, c: &mut Canvas, r: Rect) {
        let inner = r.inner_w();
        let last = r.last_row();
        let entry = self.models.get(self.model_sel);
        let packed = entry.is_some_and(|e| e.packed.is_some());
        let info = entry.and_then(|e| e.info.as_ref().ok());
        let usable = info.filter(|_| entry.is_some_and(|e| !e.custom));
        // A mixture-of-experts checkpoint reads its experts from disk, so its
        // rate depends on the storage path and the expert cache rather than on
        // the weights' size; no formula here can predict it usefully.
        let moe = usable.is_some_and(|i| i.arch.starts_with("MoE"));

        let ctx = usable
            .and_then(|i| i.max_ctx.map(|max| self.opts.ctx.min(max)))
            .unwrap_or(self.opts.ctx);
        let ctx_max = usable.and_then(|i| i.max_ctx).unwrap_or(32768);

        let rows = match usable {
            Some(info) => {
                let kv = kv_bytes(info, ctx);
                let total = info.bytes.saturating_add(kv);
                let params = params_billions(info);
                let speed = (!packed && !moe).then(|| speed_estimate(info, self.cuda));
                let scale = self.bench_scale(ctx);
                vec![
                    BenchRow {
                        group: BenchGroup::Runtime,
                        label: "Tok/s",
                        value: speed
                            .map(|s| format!("~{s:.0}"))
                            .unwrap_or_else(|| "n/a".to_string()),
                        note: if packed || moe {
                            "Experts stream from disk"
                        } else if self.cuda {
                            "Single-stream GPU estimate"
                        } else {
                            "Single-stream CPU estimate"
                        },
                        bar: speed.and_then(|s| share(s, scale.speed)),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Runtime,
                        label: "Ctxt",
                        value: format!("{}/{}", ctx_label(ctx), ctx_label(ctx_max)),
                        note: "Selected / maximum context",
                        bar: Some((ctx as f64 / ctx_max.max(1) as f64).clamp(0.0, 1.0)),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: if packed { "Dense" } else { "Params" },
                        value: params_label(params),
                        note: if packed {
                            "Dense component only"
                        } else {
                            "Estimated from config"
                        },
                        bar: share(params, scale.params),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: "Checkpoint",
                        value: human_bytes(info.bytes),
                        note: "Size on disk",
                        bar: share(info.bytes as f64, scale.weights as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: "KV cache",
                        value: human_bytes(kv),
                        note: "Cache at the selected context",
                        bar: share(kv as f64, scale.kv as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Memory,
                        label: "Mem",
                        value: human_bytes(total),
                        note: if packed {
                            "Checkpoint size + KV cache"
                        } else {
                            "Checkpoint + KV cache"
                        },
                        bar: share(total as f64, scale.total as f64),
                        key: true,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Layers",
                        value: with_commas(info.layers),
                        note: "Transformer blocks",
                        bar: share(info.layers as f64, scale.layers as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Hidden size",
                        value: with_commas(info.hidden),
                        note: "Residual stream width",
                        bar: share(info.hidden as f64, scale.hidden as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Vocabulary",
                        value: with_commas(info.vocab),
                        note: "Embedding vocabulary",
                        bar: share(info.vocab as f64, scale.vocab as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Attention",
                        value: format!("{} {}/{}", info.attention, info.heads, info.kv_heads),
                        note: "Query heads / KV heads",
                        bar: None,
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Head size",
                        value: with_commas(info.head_dim),
                        note: "Values per attention head",
                        bar: share(info.head_dim as f64, scale.head_dim as f64),
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Type",
                        value: kind_label(&info.arch),
                        note: if info.arch.starts_with("MoE") {
                            "Mixture of experts"
                        } else {
                            "Dense transformer"
                        },
                        bar: None,
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Tuning",
                        value: if info.instruct { "Chat" } else { "Base" }.to_string(),
                        note: "Base completion or chat",
                        bar: None,
                        key: false,
                    },
                    BenchRow {
                        group: BenchGroup::Architecture,
                        label: "Device",
                        value: if self.cuda { "GPU" } else { "CPU" }.to_string(),
                        note: "Inference device",
                        bar: None,
                        key: false,
                    },
                ]
            }
            None => Vec::new(),
        };

        // The headline numbers lead the pane as four vertical bars, with the
        // rest of the metrics as a spec sheet underneath. A narrow or short
        // pane has room for neither, so it keeps the stacked table.
        let keys: Vec<&BenchRow> = rows.iter().filter(|row| row.key).collect();
        let details: Vec<&BenchRow> = rows.iter().filter(|row| !row.key).collect();
        let col_w = inner / keys.len().max(1);
        let detail_rows = details.len().div_ceil(2);
        let bar_h = (last + 1)
            .saturating_sub(r.y + 10 + detail_rows)
            .min(BAR_H_MAX);
        if !rows.is_empty() && col_w >= BENCH_CELL && bar_h >= 6 {
            self.render_bench_bars(c, r, &keys, &details, packed, moe, last, bar_h);
            return;
        }

        // Bars compare the selected checkpoint with the other local models,
        // except speed, which is measured against the device's own ceiling;
        // the table itself is static, like a process or storage listing.
        let label_w = rows.iter().map(|row| width(row.label)).max().unwrap_or(0);
        let value_w = rows.iter().map(|row| width(&row.value)).max().unwrap_or(0);
        let bar_x = r.x + 4 + label_w + 2;
        let value_x = r.x + r.w - 1 - value_w;
        let bar_w = value_x.saturating_sub(bar_x + 1);
        // Below a few cells a meter carries less information than the space it
        // eats, so the column is dropped and the labels keep the room.
        let show_bars = bar_w >= 8;

        let header_y = r.y;
        pane_row(c, r, header_y, PANEL_SOFT, BORDER, |row| {
            row.t(FAINT, "METRIC");
            if !rows.is_empty() && show_bars {
                row.pad(bar_x);
                row.t(FAINT, "SHARE");
            }
            let x = r.x + r.w - 1 - width("VALUE");
            if x > row.width() + 1 {
                row.pad(x);
            }
            row.t(FAINT, "VALUE");
        });
        let sep_y = header_y + 1;

        if rows.is_empty() {
            if sep_y + 1 < last {
                pane_row(c, r, sep_y + 1, PANEL_SOFT, BORDER, |row| {
                    row.t(FAINT, "No checkpoint inspected");
                });
            }
            return;
        }

        let grouped = r.h >= 24;
        let detailed = r.h >= 40;
        let airy = !detailed && r.h >= 30;
        let step = if detailed { 2 } else { 1 };
        let mut y = sep_y + 1;
        if airy && y < last {
            y += 1;
        }
        let mut group = None;
        for data in &rows {
            let starts_group = grouped && group != Some(data.group);
            if starts_group {
                if airy && group.is_some() {
                    if y + 1 + step > last {
                        break;
                    }
                    y += 1;
                }
                if y + 1 + step > last {
                    break;
                }
                pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                    row.t(LABEL, data.group.title());
                });
                y += 1;
                group = Some(data.group);
            }
            if y + step > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                row.t(FAINT, data.label);
                if let Some(fill) = data.bar {
                    if show_bars {
                        row.pad(bar_x);
                        meter(row, fill, bar_w);
                    }
                }
                let value_x = r.x + r.w - 1 - width(&data.value);
                if value_x > row.width() + 1 {
                    row.pad(value_x);
                    row.t(TEXT, &data.value);
                } else {
                    row.t(FAINT, " ");
                    let avail = (r.x + r.w - 1).saturating_sub(row.width());
                    row.t(TEXT, &fit(&data.value, avail));
                }
            });
            if detailed && y + 1 < last {
                pane_row(c, r, y + 1, PANEL_SOFT, BORDER, |row| {
                    row.t(FAINT, "  ");
                    let note = fit(data.note, inner.saturating_sub(2));
                    row.t(FAINT, &note);
                });
            }
            y += step;
        }

        if y < last {
            if airy {
                y += 1;
            }
            for line in self.bench_footer(packed, moe) {
                if y >= last {
                    break;
                }
                pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                    row.t(FAINT, line);
                });
                y += 1;
            }
        }
    }

    fn bench_footer(&self, packed: bool, moe: bool) -> [&'static str; 2] {
        if packed || moe {
            ["Experts stream from disk.", "Speed is not estimated."]
        } else if self.cuda {
            ["Speed vs device peak.", "Single-stream GPU estimate."]
        } else {
            ["Speed vs device peak.", "Single-stream CPU estimate."]
        }
    }

    /// The headline numbers as four bars standing side by side, each labelled
    /// and valued above and carrying its share underneath, so one column reads
    /// top to bottom: what it is, how much, how it compares. The bars grow from
    /// a common baseline and fade bright at the tip to deep at the base, and
    /// the remaining metrics follow as a two-column spec sheet.
    fn render_bench_bars(
        &self,
        c: &mut Canvas,
        r: Rect,
        bars: &[&BenchRow],
        details: &[&BenchRow],
        packed: bool,
        moe: bool,
        last: usize,
        h: usize,
    ) {
        let inner = r.inner_w();
        let cols = bars.len().max(1);
        // Each metric owns an even column; the bar itself is only a sliver of
        // it, so the labels and numbers keep room to breathe.
        let col_w = inner / cols;
        let text_w = col_w.saturating_sub(1);
        if col_w <= BAR_W || bars.is_empty() {
            return;
        }
        let tile_x = |k: usize| r.x + 4 + k * col_w;
        let ramp = |k: usize| BAR_RAMPS[k % BAR_RAMPS.len()];

        pane_row(c, r, r.y, PANEL_SOFT, BORDER, |row| {
            row.t(LABEL, "BENCHMARKS");
            let right = "SHARE OF PEAK";
            let x = r.x + r.w.saturating_sub(1 + width(right));
            if x > row.width() {
                row.pad(x);
                row.t(FAINT, right);
            }
        });

        // Name, then number: the two lines that make a bar meaningful.
        pane_row(c, r, r.y + 2, PANEL_SOFT, BORDER, |row| {
            for (k, data) in bars.iter().enumerate() {
                row.pad(tile_x(k));
                let label = data.label.to_uppercase();
                row.t(&ramp_ink(ramp(k), 0.3), &fit(&label, text_w));
            }
        });
        pane_row(c, r, r.y + 3, PANEL_SOFT, BORDER, |row| {
            for (k, data) in bars.iter().enumerate() {
                row.pad(tile_x(k));
                row.t(TEXT_BOLD, &fit(&data.value, text_w));
            }
        });

        // One pane row paints every column: a line can only be appended to, so
        // all four bars of a given row go through a single closure.
        for j in 0..h {
            let y = r.y + 4 + j;
            if y > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                for (k, data) in bars.iter().enumerate() {
                    row.pad(tile_x(k));
                    // A share above zero still lights one cell, so a small
                    // value never disappears into the track.
                    let filled = data
                        .bar
                        .map(|f| {
                            let n = (f.clamp(0.0, 1.0) * h as f64).round() as usize;
                            n.max(usize::from(f > 0.0))
                        })
                        .unwrap_or(0);
                    // Row 0 is the tip of the bar; the baseline is the bottom.
                    let from_top = h - 1 - j;
                    if from_top < filled {
                        let t = if filled <= 1 {
                            0.0
                        } else {
                            1.0 - from_top as f64 / (filled - 1) as f64
                        };
                        row.t(&ramp_ink(ramp(k), t), &"█".repeat(BAR_W));
                    } else {
                        row.t(BORDER, &"░".repeat(BAR_W));
                    }
                }
            });
        }

        let cap_y = r.y + 4 + h;
        pane_row(c, r, cap_y, PANEL_SOFT, BORDER, |row| {
            for (k, data) in bars.iter().enumerate() {
                row.pad(tile_x(k));
                let cap = data
                    .bar
                    .map(|f| {
                        let pct = f * 100.0;
                        if text_w >= 12 {
                            format!("{pct:.0}% of peak")
                        } else {
                            format!("{pct:.0}% peak")
                        }
                    })
                    .unwrap_or_else(|| "no rate".to_string());
                row.t(FAINT, &fit(&cap, text_w));
            }
        });

        let spec_y = cap_y + 1;
        if spec_y < last {
            pane_row(c, r, spec_y, PANEL_SOFT, BORDER, |row| {
                row.t(LABEL, "SPECIFICATIONS");
            });
        }
        let col_gap = 2;
        let spec_col_w = inner.saturating_sub(col_gap) / 2;
        let label_w = details
            .iter()
            .map(|d| width(d.label))
            .max()
            .unwrap_or(0)
            .min(14);
        let per_col = details.len().div_ceil(2);
        for i in 0..per_col {
            let y = spec_y + 1 + i;
            if y > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                for col in 0..2 {
                    let Some(data) = details.get(i + col * per_col) else {
                        continue;
                    };
                    let x = r.x + 4 + col * (spec_col_w + col_gap);
                    row.pad(x);
                    row.t(FAINT, &fit(data.label, label_w));
                    let room = spec_col_w.saturating_sub(label_w + 2);
                    let value = fit(&data.value, room);
                    row.pad(x + label_w + 2);
                    row.t(TEXT, &value);
                }
            });
        }

        let mut y = spec_y + 1 + per_col + 1;
        for line in self.bench_footer(packed, moe) {
            if y > last {
                break;
            }
            pane_row(c, r, y, PANEL_SOFT, BORDER, |row| {
                row.t(FAINT, line);
            });
            y += 1;
        }
    }

    fn bench_scale(&self, ctx: usize) -> BenchScale {
        let mut scale = BenchScale::default();
        // Speed is measured against the fastest rate this device is known to
        // reach, starting from its nominal peak rather than from the local
        // checkpoints: a lone small model would otherwise always fill the bar
        // to 100%. A sub-0.5B checkpoint on disk can raise that peak, since it
        // shows the device doing better than the nominal figure.
        scale.speed = speed_ceiling(self.cuda);
        for entry in &self.models {
            if entry.custom {
                continue;
            }
            let Some(info) = entry.info.as_ref().ok() else {
                continue;
            };
            let at_ctx = info.max_ctx.map(|max| ctx.min(max)).unwrap_or(ctx);
            let kv = kv_bytes(info, at_ctx);
            scale.params = scale.params.max(params_billions(info));
            scale.weights = scale.weights.max(info.bytes);
            scale.kv = scale.kv.max(kv);
            scale.total = scale.total.max(info.bytes.saturating_add(kv));
            scale.layers = scale.layers.max(info.layers as u64);
            scale.hidden = scale.hidden.max(info.hidden as u64);
            scale.vocab = scale.vocab.max(info.vocab as u64);
            scale.head_dim = scale.head_dim.max(info.head_dim as u64);
            if entry.packed.is_none() && !info.arch.starts_with("MoE") {
                scale.speed = scale.speed.max(speed_estimate(info, self.cuda));
            }
        }
        scale
    }

    fn render_editor(&self, row: &mut PaneRow, max: usize) {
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

    fn render_footer(&self, c: &mut Canvas, page: Page) {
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

// ---------------------------------------------------------------------------
// Benchmark estimates
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchGroup {
    Runtime,
    Memory,
    Architecture,
}

impl BenchGroup {
    fn title(self) -> &'static str {
        match self {
            BenchGroup::Runtime => "RUNTIME",
            BenchGroup::Memory => "MEMORY",
            BenchGroup::Architecture => "ARCHITECTURE",
        }
    }
}

#[derive(Default)]
struct BenchScale {
    speed: f64,
    params: f64,
    weights: u64,
    kv: u64,
    total: u64,
    layers: u64,
    hidden: u64,
    vocab: u64,
    head_dim: u64,
}

/// Narrowest a bar column may get before the profile falls back to a table.
const BENCH_CELL: usize = 9;

struct BenchRow {
    group: BenchGroup,
    label: &'static str,
    value: String,
    note: &'static str,
    bar: Option<f64>,
    /// One of the four headline numbers that get a bar in the chart.
    key: bool,
}

/// A headline bar's ink, head to foot: bright at the tip, deep at the base.
type Ramp = ((u8, u8, u8), (u8, u8, u8));
const BAR_RAMPS: [Ramp; 4] = [
    ((141, 181, 204), (58, 84, 102)), // speed: burnt blue
    ((138, 175, 192), (52, 74, 90)),  // context: cool teal
    ((176, 186, 192), (72, 78, 84)),  // parameters: dark silver
    ((196, 168, 120), (84, 72, 55)),  // memory: warm graphite
];

fn ramp_ink(ramp: Ramp, t: f64) -> String {
    let t = t.clamp(0.0, 1.0);
    let mix = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * t).round() as u8;
    format!(
        "\x1b[38;2;{};{};{}m",
        mix(ramp.0 .0, ramp.1 .0),
        mix(ramp.0 .1, ramp.1 .1),
        mix(ramp.0 .2, ramp.1 .2)
    )
}

fn share(value: f64, max: f64) -> Option<f64> {
    (max > 0.0).then(|| (value / max).clamp(0.0, 1.0))
}

fn kv_bytes(info: &ModelInfo, ctx: usize) -> u64 {
    2 * info.layers as u64 * info.kv_heads as u64 * info.head_dim as u64 * ctx as u64 * 2
}

fn meter(row: &mut PaneRow, fill: f64, width: usize) {
    if width == 0 {
        return;
    }
    let fill = fill.clamp(0.0, 1.0);
    let mut eighths = (fill * width as f64 * 8.0).round() as usize;
    if fill > 0.0 {
        eighths = eighths.max(1);
    }
    eighths = eighths.min(width * 8);
    let full = eighths / 8;
    let rem = eighths % 8;
    if full > 0 {
        row.t(ACCENT, &"█".repeat(full));
    }
    if rem > 0 {
        const PARTIAL: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
        row.t(ACCENT, PARTIAL[rem]);
    }
    let used = full + usize::from(rem > 0);
    if used < width {
        row.t(BORDER, &"░".repeat(width - used));
    }
}

/// Rough parameter count from the shape in `config.json`. This is only used
/// for the setup screen's estimate, not for loading or scheduling.
fn params_billions(info: &ModelInfo) -> f64 {
    info.params.max(0.05)
}

/// Best single-stream rate this device is assumed to reach, at the smallest
/// model size the estimate covers (0.5B parameters).
fn speed_ceiling(cuda: bool) -> f64 {
    if cuda {
        90.0
    } else {
        21.0
    }
}

fn speed_estimate(info: &ModelInfo, cuda: bool) -> f64 {
    speed_ceiling(cuda) * (0.5 / params_billions(info)).powf(0.65)
}

fn params_label(billions: f64) -> String {
    if billions < 1.0 {
        format!("{:.0}M", billions * 1000.0)
    } else if billions < 10.0 {
        format!("{billions:.2}B")
    } else {
        format!("{billions:.1}B")
    }
}

fn kind_label(arch: &str) -> String {
    match arch.strip_prefix("MoE · ") {
        Some(rest) => {
            let experts = rest.split_whitespace().next().unwrap_or(rest);
            format!("MoE {experts}")
        }
        None => arch.to_string(),
    }
}

fn ctx_label(tokens: usize) -> String {
    // A million-token window is common enough that "1024k" would only invite a
    // second look; the next step up is the clearer label.
    if tokens >= 1024 * 1024 && tokens % (1024 * 1024) == 0 {
        format!("{}M", tokens / (1024 * 1024))
    } else if tokens >= 1024 {
        let k = tokens as f64 / 1024.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{}k", k.round() as usize)
        } else {
            format!("{k:.1}k")
        }
    } else {
        tokens.to_string()
    }
}

fn with_commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

// ---------------------------------------------------------------------------
// Model discovery
// ---------------------------------------------------------------------------

pub(crate) fn discover(opts: &Opts) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    if let (Some(dense), Some(experts)) = (&opts.dense, &opts.experts) {
        push_packed(&mut out, &mut seen, dense.clone(), experts.clone());
    }
    if let Some(model) = &opts.model {
        push_dense(&mut out, &mut seen, model.clone());
    }
    if let Some(model) = detect_model() {
        push_dense(&mut out, &mut seen, model);
    }
    // `WEAVER_MODEL` is the user's explicit choice, so it belongs in the list
    // even when it lives outside every scanned root.
    if let Ok(model) = std::env::var("WEAVER_MODEL") {
        let path = PathBuf::from(model);
        if path.join("config.json").is_file() {
            push_dense(&mut out, &mut seen, path);
        }
    }

    for (root, depth) in discovery_roots() {
        scan_root(&root, depth, &mut out, &mut seen);
    }

    // Packed checkpoints keep their dense half at `<dir>/dense` beside the
    // expert container. The generic scan above catches these wherever they
    // live; this keeps the historical `target/*/dense` layout working even
    // when `target` is not itself a discovery root.
    // The packed models live in the source tree's `target/`, which is only
    // "target" when weaver is started from the repository root. An installed
    // binary (cargo install) remembers where it was built, so its own tree's
    // packed models are offered from any directory.
    let built_target = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
    let built_target = fs::canonicalize(&built_target).unwrap_or(built_target);
    let mut targets = vec![PathBuf::from("target")];
    if built_target.is_dir() {
        targets.push(built_target);
    }
    for target in targets {
        // An unpacked checkpoint can sit straight in `target/<name>` rather
        // than under `target/hf`, and `scan_root(".", 1)` stops at `target/`
        // itself. Without this, the depth-mixed family (`target/inkling2mini`)
        // was never offered, while its random-weight test fixture under
        // `target/hf` was.
        scan_root(&target, 1, &mut out, &mut seen);
        if let Ok(entries) = fs::read_dir(&target) {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path().join("dense"))
            .filter(|p| p.join("config.json").is_file())
            .collect();
        dirs.sort();
        for dense in dirs {
            let experts = dense
                .parent()
                .map(|p| p.join("experts.q4"))
                .filter(|p| p.is_file());
            if let Some(experts) = experts {
                push_packed(&mut out, &mut seen, dense, experts);
            }
        }
    }
    }

    // A checkpoint unpacked into the working directory, or one directory
    // below it, is what most people mean by "it is right here".
    scan_root(Path::new("."), 1, &mut out, &mut seen);

    out.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    // Entries that cannot load (test fixtures without a tokenizer, GGUF
    // downloads) made most of the list read "Error" and hid the models that
    // work. They are left out unless WEAVER_SHOW_ALL=1, and the custom entry
    // says how many were.
    let before = out.len();
    if !std::env::var("WEAVER_SHOW_ALL").map(|v| v == "1").unwrap_or(false) {
        out.retain(|e| e.info.is_ok() && !is_test_fixture(&e.path));
    }
    let hidden = before - out.len();
    let hint = if hidden == 0 {
        "enter a checkpoint path".to_string()
    } else {
        format!(
            "enter a checkpoint path ({hidden} unusable checkpoint{} hidden: test fixtures, GGUF; WEAVER_SHOW_ALL=1 lists them)",
            if hidden == 1 { "" } else { "s" }
        )
    };
    out.push(ModelEntry {
        name: "Custom checkpoint…".into(),
        path: PathBuf::new(),
        packed: None,
        info: Err(hint),
        custom: true,
    });
    out
}

/// A random-weight checkpoint kept for the tests (`target/hf/tiny-*`). It
/// carries a real tokenizer and loads like any other model, so `runnable`
/// cannot tell it apart; offered in the picker it answers with token soup.
fn is_test_fixture(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    name.starts_with("tiny-")
        && path.ancestors().skip(1).any(|a| {
            a.file_name().and_then(|s| s.to_str()) == Some("hf")
                && a.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()) == Some("target")
        })
}

/// Roots searched for checkpoints, with how many directory levels below each
/// root to search. Depth 0 checks only the root; depth 1 adds its children.
///
/// The HuggingFace cache needs four levels: `models--org--name/snapshots/<rev>`
/// is where `config.json` actually lives in a downloaded repository.
fn discovery_roots() -> Vec<(PathBuf, usize)> {
    let mut roots: Vec<(PathBuf, usize)> = vec![
        (PathBuf::from("models"), 3),
        (PathBuf::from("target/hf"), 2),
    ];

    // A colon-separated list of extra roots, for a library on another disk.
    if let Some(paths) = std::env::var_os("WEAVER_MODELS") {
        for path in std::env::split_paths(&paths) {
            if !path.as_os_str().is_empty() {
                roots.push((path, 4));
            }
        }
    }

    if let Some(home) = home_dir() {
        for path in [
            home.join("models"),
            home.join(".local/share/weaver/models"),
            home.join(".cache/lm-studio/models"),
            home.join(".lmstudio/models"),
        ] {
            roots.push((path, 4));
        }
    }
    if let Some(ollama) = std::env::var_os("OLLAMA_MODELS") {
        roots.push((PathBuf::from(ollama), 4));
    } else if let Some(home) = home_dir() {
        roots.push((home.join(".ollama/models"), 4));
    }

    let hub = std::env::var_os("HUGGINGFACE_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TRANSFORMERS_CACHE").map(PathBuf::from))
        .or_else(|| std::env::var_os("HF_HOME").map(|p| PathBuf::from(p).join("hub")))
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(|p| PathBuf::from(p).join("huggingface/hub"))
        })
        .or_else(|| home_dir().map(|p| p.join(".cache/huggingface/hub")));
    if let Some(hub) = hub {
        roots.push((hub, 4));
    }

    // Keep the first occurrence of a root that several variables point at, and
    // drop roots that do not exist so a scan never pays for a failed stat.
    let mut unique = HashSet::new();
    roots.retain(|(path, _)| {
        path.is_dir()
            && unique.insert(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()))
    });
    roots
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// Search `root` for directories holding a `config.json`. A directory that
/// looks like a checkpoint is consumed whole: its subdirectories are not
/// searched again, so a snapshot is never listed once per nested folder.
fn scan_root(
    root: &Path,
    depth: usize,
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
) {
    if !root.is_dir() {
        return;
    }
    if push_checkpoint(root, out, seen) || depth == 0 {
        return;
    }

    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        // `blobs` is the HuggingFace content store: every file in it is named
        // by hash and none of them is a config.json. Hidden directories are
        // caches, VCS metadata, or the like.
        if name.starts_with('.') || name == "blobs" || name == "node_modules" {
            continue;
        }
        scan_root(&dir, depth - 1, out, seen);
    }
}

/// Add `dir` if it is a checkpoint, and report whether it was. A packed
/// checkpoint is a `dense` directory with an `experts.q4` beside it.
fn push_checkpoint(
    dir: &Path,
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    if !hf_snapshot_is_current(dir) {
        return true;
    }
    let packed = dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|name| *name == "dense")
        .and_then(|_| dir.parent())
        .map(|p| p.join("experts.q4"))
        .filter(|p| p.is_file());
    match packed {
        Some(experts) => push_packed(out, seen, dir.to_path_buf(), experts),
        None => push_dense(out, seen, dir.to_path_buf()),
    }
    true
}

/// A HuggingFace hub checkout keeps every revision under
/// `models--org--name/snapshots/<rev>`. Only the revision named by `refs/main`
/// is the current one; listing every revision would show stale duplicates.
fn hf_snapshot_is_current(dir: &Path) -> bool {
    let Some(snapshots) = dir.parent() else {
        return true;
    };
    if snapshots.file_name().and_then(|s| s.to_str()) != Some("snapshots") {
        return true;
    }
    let Some(repo) = snapshots.parent() else {
        return true;
    };
    let Ok(main) = fs::read_to_string(repo.join("refs/main")) else {
        return true;
    };
    let rev = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    main.trim() == rev
}

fn push_dense(out: &mut Vec<ModelEntry>, seen: &mut HashSet<PathBuf>, path: PathBuf) {
    let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    if !seen.insert(key) {
        return;
    }
    out.push(ModelEntry {
        name: model_name(&path),
        info: runnable(&path, false).and_then(|()| inspect_dir(&path, 0)),
        path,
        packed: None,
        custom: false,
    });
}

fn push_packed(
    out: &mut Vec<ModelEntry>,
    seen: &mut HashSet<PathBuf>,
    dense: PathBuf,
    experts: PathBuf,
) {
    let key = fs::canonicalize(&dense).unwrap_or_else(|_| dense.clone());
    if !seen.insert(key) {
        return;
    }
    let extra = fs::metadata(&experts).map(|m| m.len()).unwrap_or(0);
    // `<packed dir>/name.txt`, when present, is the model's real name: the
    // directory is named for scripts (`target/ornith35b`), and next to a GGUF
    // download called `ornith-1.5-35b` that short name read as a different,
    // lesser entry than the broken one.
    let label = dense
        .parent()
        .and_then(|p| fs::read_to_string(p.join("name.txt")).ok())
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty() && t.len() <= 80);
    let name = label.unwrap_or_else(|| {
        dense
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("packed model")
            .to_string()
    });
    out.push(ModelEntry {
        name,
        info: runnable(&dense, true).and_then(|()| inspect_dir(&dense, extra)),
        path: dense.clone(),
        packed: Some((dense, experts)),
        custom: false,
    });
}

/// Whether a listed checkpoint can actually be loaded, checked when the list is
/// built rather than after the user picks it. A `config.json` alone is not a
/// checkpoint: the test fixtures under `target/hf` have no tokenizer, a GGUF
/// download has a config beside weights this engine does not read, and a
/// packed model needs its tokenizer next to `dense/`.
fn runnable(dir: &Path, packed: bool) -> Result<(), String> {
    let files: Vec<String> = fs::read_dir(dir)
        .map(|it| it.flatten().filter_map(|e| e.file_name().into_string().ok()).collect())
        .unwrap_or_default();
    // The weights first: a GGUF download usually has no tokenizer.json either,
    // and "no tokenizer" sent people looking for the wrong problem.
    if !files.iter().any(|f| f.ends_with(".safetensors")) {
        if files.iter().any(|f| f.ends_with(".gguf")) {
            return Err("GGUF weights: Weaver reads safetensors (or its own packed format), not GGUF".into());
        }
        return Err(format!("no *.safetensors in {}", dir.display()));
    }
    let tok_dir = if packed { dir.parent().unwrap_or(dir) } else { dir };
    if !dir.join("tokenizer.json").is_file() && !tok_dir.join("tokenizer.json").is_file() {
        return Err(format!(
            "no tokenizer.json in {} (a test fixture, or the tokenizer was not copied next to the weights)",
            tok_dir.display()
        ));
    }
    Ok(())
}

fn inspect_dir(dir: &Path, extra_bytes: u64) -> Result<ModelInfo, String> {
    // The depth-mixed family (Inkling 2) has its own config shape and decoder;
    // `ArchConfig` does not parse it, and should not have to.
    if let Ok(Some(c)) = crate::loopedtrans::LoopConfig::from_dir(dir) {
        // Attention is GQA; the MLP is experts only, so the dense backbone is
        // the projections plus the embedding table.
        let h = c.hidden as f64;
        let attn = 2.0 * h * h + 2.0 * (c.kv_heads * c.head_dim) as f64 * h;
        let expert = 3.0 * h * c.inter as f64;
        let base = c.n_layers as f64 * attn + 2.0 * c.vocab as f64 * h;
        let params = base + c.n_layers as f64 * c.n_experts as f64 * expert;
        return Ok(ModelInfo {
            arch: format!("MoE · {} experts · depth-mixed", c.n_experts),
            attention: "GQA + sliding window".into(),
            layers: c.n_layers,
            hidden: c.hidden,
            vocab: c.vocab,
            heads: c.heads,
            // Only the full-attention layers keep a long KV; the window layers
            // hold at most `window` rows, so the context-cost estimate counts
            // the full layers' applications (loop passes included).
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            max_ctx: Some(c.max_ctx),
            bytes: dir_bytes(dir).saturating_add(extra_bytes),
            params: params / 1e9,
            instruct: true,
        });
    }
    let cfg = ArchConfig::from_dir(dir).map_err(|e| e.to_string())?;
    cfg.validate()?;

    let text = fs::read_to_string(dir.join("config.json")).unwrap_or_default();
    let json = Json::parse(&text).ok();
    let source = json
        .as_ref()
        .and_then(|j| j.get("_name_or_path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let max_ctx = json
        .as_ref()
        .and_then(|j| j.get("max_position_embeddings"))
        .and_then(|v| v.as_usize())
        .or_else(|| {
            json.as_ref()
                .and_then(|j| j.get("text_config"))
                .and_then(|j| j.get("max_position_embeddings"))
                .and_then(|v| v.as_usize())
        });

    let name = format!("{} {source}", dir.display()).to_ascii_lowercase();
    let instruct = ["instruct", "chat", "assistant"]
        .iter()
        .any(|needle| name.contains(needle));
    let attention = match cfg.kind {
        AttnKind::Gqa => "GQA",
        AttnKind::Mla => "MLA",
    };
    let arch = if cfg.n_experts == 0 {
        "Dense".to_string()
    } else {
        format!("MoE · {} experts", cfg.n_experts)
    };

    let h = cfg.hidden as f64;
    let l = cfg.n_layers as f64;
    let v = cfg.vocab as f64;
    // A dense layer holds four attention projections and a gated MLP; a MoE
    // layer swaps that MLP for its experts. Counting every expert keeps a
    // 128-expert checkpoint from looking like a 2B dense one.
    let params = if cfg.n_experts == 0 {
        12.0 * l * h * h + 2.0 * v * h
    } else {
        let expert = 3.0 * h * cfg.moe_intermediate as f64;
        let dense_layers = (cfg.first_dense as f64).min(l);
        let moe_layers = l - dense_layers;
        let always =
            dense_layers * 12.0 * h * h + moe_layers * (4.0 * h * h + cfg.n_shared as f64 * expert);
        always + moe_layers * cfg.n_experts as f64 * expert
    };

    Ok(ModelInfo {
        arch,
        attention: attention.into(),
        layers: cfg.n_layers,
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        heads: cfg.n_heads,
        kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        max_ctx,
        bytes: dir_bytes(dir).saturating_add(extra_bytes),
        params: params / 1e9,
        instruct,
    })
}

fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

fn model_name(dir: &Path) -> String {
    // HuggingFace cache: models--org--name/snapshots/<rev> is the checkpoint,
    // so the friendly name lives two directories up.
    if dir.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()) == Some("snapshots") {
        if let Some(repo) = dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
        {
            if let Some(name) = repo.strip_prefix("models--") {
                return name.replace("--", "/");
            }
        }
    }
    dir.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("checkpoint")
        .to_string()
}

fn selected_model(opts: &Opts, models: &[ModelEntry]) -> usize {
    if let (Some(dense), Some(experts)) = (&opts.dense, &opts.experts) {
        if let Some(i) = models.iter().position(|m| {
            m.packed
                .as_ref()
                .is_some_and(|(d, e)| d == dense && e == experts)
        }) {
            return i;
        }
    }
    if let Some(model) = &opts.model {
        if let Some(i) = models.iter().position(|m| &m.path == model) {
            return i;
        }
    }
    if let Some(default) = detect_model() {
        if let Some(i) = models.iter().position(|m| m.path == default) {
            return i;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Chat screen
// ---------------------------------------------------------------------------

struct ChatMeta {
    name: String,
    ctx: usize,
    thinking: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatRole {
    User,
    Assistant,
    Notice,
    Error,
}

struct ChatMessage {
    role: ChatRole,
    text: String,
    thinking: Option<String>,
    detail: Option<String>,
}

struct ChatLine {
    /// A marker drawn before the text in its own style: `❯` for the user's
    /// turn, `▏` down the side of the model's reasoning.
    lead: Option<(&'static str, &'static str)>,
    text: String,
    style: &'static str,
    /// Prose gets inline `code` and **bold** runs; code rows stay literal.
    rich: bool,
}

impl ChatLine {
    fn plain(text: impl Into<String>, style: &'static str) -> ChatLine {
        ChatLine { lead: None, text: text.into(), style, rich: false }
    }

    fn rich(text: impl Into<String>, style: &'static str) -> ChatLine {
        ChatLine { lead: None, text: text.into(), style, rich: true }
    }

    fn marked(
        glyph: &'static str,
        glyph_style: &'static str,
        text: impl Into<String>,
        style: &'static str,
    ) -> ChatLine {
        ChatLine { lead: Some((glyph, glyph_style)), text: text.into(), style, rich: false }
    }

    /// A marked row that still gets inline `code` / **bold** runs.
    fn marked_rich(
        glyph: &'static str,
        glyph_style: &'static str,
        text: impl Into<String>,
        style: &'static str,
    ) -> ChatLine {
        ChatLine { lead: Some((glyph, glyph_style)), text: text.into(), style, rich: true }
    }
}

struct Chat {
    input: Vec<char>,
    cursor: usize,
    messages: Vec<ChatMessage>,
    scroll: usize,
    streaming: bool,
    show_thinking: bool,
    /// When generation started, for the spinner and elapsed clock.
    streaming_since: Option<Instant>,
    /// When each transcript row first appeared, for the fade-in.
    fade: Vec<Instant>,
}

#[derive(Clone, Copy)]
struct ChatLayout {
    page_w: usize,
    x: usize,
    /// The composer bar is docked to the terminal, so it spans every cell
    /// even when the conversation column is held to a readable width.
    bar_w: usize,
    chat_y: usize,
    chat_h: usize,
    input_gap_y: usize,
    input_y: usize,
    footer_y: usize,
}

fn chat_layout(w: usize, h: usize) -> ChatLayout {
    let page_w = w.saturating_sub(4).min(PAGE_MAX);
    let x = (w.saturating_sub(page_w)) / 2;
    let footer_y = h.saturating_sub(2);
    let input_y = footer_y.saturating_sub(2);
    let input_gap_y = input_y.saturating_sub(1);
    let chat_y = 3;
    ChatLayout {
        page_w,
        x,
        bar_w: w,
        chat_y,
        chat_h: input_gap_y.saturating_sub(chat_y + 1),
        input_gap_y,
        input_y,
        footer_y,
    }
}

impl Chat {
    fn new() -> Chat {
        Chat {
            input: Vec::new(),
            cursor: 0,
            messages: Vec::new(),
            scroll: 0,
            streaming: false,
            show_thinking: true,
            streaming_since: None,
            fade: Vec::new(),
        }
    }

    fn run(session: &mut Session, input: &mut Input) -> Result<(), String> {
        let meta = ChatMeta {
            name: session.name.clone(),
            ctx: session.max_ctx,
            thinking: session.thinking,
        };
        let mut chat = Chat::new();
        let mut size = Terminal::size();
        chat.render(&meta, size.0, size.1, None)?;

        loop {
            let Some(key) = input.read_key(Some(Duration::from_millis(120))) else {
                let now = Terminal::size();
                if now != size {
                    size = now;
                    chat.render(&meta, size.0, size.1, None)?;
                } else if chat.fading() {
                    chat.render(&meta, size.0, size.1, None)?;
                }
                continue;
            };

            match key {
                Key::CtrlC | Key::CtrlD => return Ok(()),
                Key::CtrlT => chat.show_thinking = !chat.show_thinking,
                Key::Enter => {
                    let text = chat.take_input();
                    if !text.is_empty() {
                        match text.as_str() {
                            "/quit" | "/exit" | "/q" => return Ok(()),
                            "/clear" | "/new" => {
                                session.clear();
                                chat.messages.clear();
                                chat.scroll = 0;
                                chat.notice("Conversation cleared.", false);
                            }
                            "/help" | "/?" => chat.notice(
                                "Commands\n/clear  forget the conversation and its KV cache\n/quit   exit (also Ctrl-D)\n/help   this text\nctrl-t  show or hide the model's reasoning",
                                false,
                            ),
                            _ if text.starts_with('/') => chat.notice(
                                &format!("Unknown command {text}; try /help"),
                                true,
                            ),
                            _ => chat.send(session, input, &meta, text, size.0, size.1)?,
                        }
                    }
                }
                Key::Backspace => {
                    if chat.cursor > 0 {
                        chat.cursor -= 1;
                        chat.input.remove(chat.cursor);
                    }
                }
                Key::Delete => {
                    if chat.cursor < chat.input.len() {
                        chat.input.remove(chat.cursor);
                    }
                }
                Key::Left => chat.cursor = chat.cursor.saturating_sub(1),
                Key::Right => {
                    if chat.cursor < chat.input.len() {
                        chat.cursor += 1;
                    }
                }
                Key::Home => chat.cursor = 0,
                Key::End => chat.cursor = chat.input.len(),
                Key::Tab => {
                    for ch in "  ".chars() {
                        chat.input.insert(chat.cursor, ch);
                        chat.cursor += 1;
                    }
                }
                Key::Up => chat.scroll = chat.scroll.saturating_add(1),
                Key::Down => chat.scroll = chat.scroll.saturating_sub(1),
                Key::Char(ch) if !ch.is_control() => {
                    chat.input.insert(chat.cursor, ch);
                    chat.cursor += 1;
                }
                _ => {}
            }

            let now = Terminal::size();
            if now != size {
                size = now;
            }
            chat.clamp_scroll(size.0, size.1);
            chat.render(&meta, size.0, size.1, None)?;
        }
    }

    fn take_input(&mut self) -> String {
        let text: String = self.input.iter().collect();
        self.input.clear();
        self.cursor = 0;
        text.trim().to_string()
    }

    fn notice(&mut self, text: &str, error: bool) {
        self.messages.push(ChatMessage {
            role: if error { ChatRole::Error } else { ChatRole::Notice },
            text: text.to_string(),
            thinking: None,
            detail: None,
        });
        self.scroll = 0;
    }

    fn send(
        &mut self,
        session: &mut Session,
        input: &mut Input,
        meta: &ChatMeta,
        text: String,
        w: usize,
        h: usize,
    ) -> Result<(), String> {
        self.messages.push(ChatMessage {
            role: ChatRole::User,
            text: text.clone(),
            thinking: None,
            detail: None,
        });
        self.scroll = 0;
        self.streaming = true;
        self.streaming_since = Some(Instant::now());

        let mut answer = String::new();
        let mut reasoning = String::new();
        self.render(meta, w, h, Some(("", "")))?;
        let mut last_paint = Instant::now();
        let cancel = session.cancel.clone();
        let result = {
            let mut sink = |kind: StreamKind, chunk: &str| {
                // Esc and Ctrl-C stop the reply at the next token. Any other
                // key read here is put back, so typing ahead still lands in
                // the composer once the turn ends.
                while let Some(key) = input.poll_new() {
                    match key {
                        Key::Esc | Key::CtrlC => cancel.store(true, Ordering::Relaxed),
                        key => input.unread(key),
                    }
                }
                match kind {
                    StreamKind::Thinking => reasoning.push_str(chunk),
                    StreamKind::Answer => answer.push_str(chunk),
                }
                if last_paint.elapsed() >= Duration::from_millis(35) {
                    let _ = self.render(meta, w, h, Some((&reasoning, &answer)));
                    last_paint = Instant::now();
                }
            };
            session.turn_impl(&text, &mut sink)
        };
        self.streaming = false;
        self.streaming_since = None;

        let reasoning = reasoning.trim().to_string();
        let thinking = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        };
        let answer = answer.trim().to_string();

        match result {
            Ok(Some(report)) => {
                self.messages.push(ChatMessage {
                    role: ChatRole::Assistant,
                    text: if answer.is_empty() {
                        if thinking.is_some() {
                            "(no final answer)".to_string()
                        } else {
                            "(empty response)".to_string()
                        }
                    } else {
                        answer
                    },
                    thinking,
                    detail: Some(report.brief()),
                });
            }
            Ok(None) => {}
            Err(e) => {
                if !answer.is_empty() || thinking.is_some() {
                    self.messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        text: if answer.is_empty() {
                            "(no final answer)".to_string()
                        } else {
                            answer
                        },
                        thinking,
                        detail: Some("incomplete".to_string()),
                    });
                }
                self.notice(&e, true);
            }
        }
        self.scroll = 0;
        self.render(meta, w, h, None)
    }

    /// True while a row is still fading in, so the idle loop paints again
    /// instead of leaving the newest text dim until the next keystroke.
    fn fading(&self) -> bool {
        let now = Instant::now();
        self.fade
            .iter()
            .any(|t| now.saturating_duration_since(*t) < FADE)
    }

    fn clamp_scroll(&mut self, w: usize, h: usize) {
        if w < MIN_COLS || h < MIN_ROWS {
            return;
        }
        let layout = chat_layout(w, h);
        let lines = self.transcript(layout.page_w, None).len();
        self.scroll = self.scroll.min(lines.saturating_sub(layout.chat_h));
    }

    fn transcript(&self, width: usize, stream: Option<(&str, &str)>) -> Vec<ChatLine> {
        let width = width.max(4);
        let mut out = Vec::new();

        for (i, message) in self.messages.iter().enumerate() {
            if i > 0 {
                out.push(ChatLine::plain("", TEXT));
            }

            // Reasoning sits in a quiet gutter of its own: a faint bar down the
            // left, the text a step dimmer than an answer. No heading, so it
            // reads as an aside rather than a second voice.
            if let Some(thinking) = &message.thinking {
                if self.show_thinking {
                    let text = thinking.trim_start_matches(['\n', '\r']);
                    for line in wrap_chat(text, width.saturating_sub(2)) {
                        out.push(ChatLine::marked("▏ ", FAINT, line, GRAY));
                    }
                    if !message.text.is_empty() {
                        out.push(ChatLine::plain("", TEXT));
                    }
                } else {
                    out.push(ChatLine::marked(
                        "▏ ",
                        FAINT,
                        format!(
                            "reasoning · {} chars · ctrl-t",
                            with_commas(thinking.chars().count())
                        ),
                        FAINT,
                    ));
                }
            }

            match message.role {
                // The arrow is the only mark a turn needs: it matches the
                // composer, so the eye reads the exchange as one column.
                ChatRole::User => {
                    let rows = wrap_md(&message.text, width.saturating_sub(2));
                    for (n, (line, md)) in rows.into_iter().enumerate() {
                        let (glyph, glyph_style) = if n == 0 { ("❯ ", ACCENT_BOLD) } else { ("  ", FAINT) };
                        let (style, rich) = md_ink(md, TEXT_BOLD);
                        out.push(if rich {
                            ChatLine::marked_rich(glyph, glyph_style, line, style)
                        } else {
                            ChatLine::marked(glyph, glyph_style, line, style)
                        });
                    }
                }
                ChatRole::Assistant => {
                    for (line, md) in wrap_md(&message.text, width) {
                        let (style, rich) = md_ink(md, TEXT);
                        out.push(if rich {
                            ChatLine::rich(line, style)
                        } else {
                            ChatLine::plain(line, style)
                        });
                    }
                }
                ChatRole::Notice => {
                    for line in wrap_chat(&message.text, width) {
                        out.push(ChatLine::plain(line, FAINT));
                    }
                }
                ChatRole::Error => {
                    let rows = wrap_chat(&message.text, width.saturating_sub(2));
                    for (n, line) in rows.into_iter().enumerate() {
                        out.push(ChatLine::marked(
                            if n == 0 { "! " } else { "  " },
                            RED,
                            line,
                            RED,
                        ));
                    }
                }
            }
        }

        if let Some((thinking, answer)) = stream {
            if !self.messages.is_empty() {
                out.push(ChatLine::plain("", TEXT));
            }
            let thinking = thinking.trim_start_matches(['\n', '\r']);
            let answer = answer.trim_start_matches(['\n', '\r']);
            let thinking_shown = self.show_thinking && !thinking.is_empty();

            if thinking_shown {
                for line in wrap_chat(thinking, width.saturating_sub(2)) {
                    out.push(ChatLine::marked("▏ ", FAINT, line, GRAY));
                }
                if !answer.is_empty() {
                    out.push(ChatLine::plain("", TEXT));
                }
            }

            // No placeholder row: the composer already carries the spinner, so
            // an empty answer is an empty column, not a "thinking…" label.
            if !answer.is_empty() {
                for (line, md) in wrap_md(answer, width) {
                    let (style, rich) = md_ink(md, TEXT);
                    out.push(if rich {
                        ChatLine::rich(line, style)
                    } else {
                        ChatLine::plain(line, style)
                    });
                }
            }
        }

        out
    }

    fn render(
        &mut self,
        meta: &ChatMeta,
        w: usize,
        h: usize,
        stream: Option<(&str, &str)>,
    ) -> Result<(), String> {
        self.draw(meta, w, h, stream)?.render()
    }

    /// The frame the next [`render`](Self::render) would paint.
    fn draw(
        &mut self,
        meta: &ChatMeta,
        w: usize,
        h: usize,
        stream: Option<(&str, &str)>,
    ) -> Result<Canvas, String> {
        let pal = Palette::new();
        let mut c = Canvas::new(w, h, pal);

        if w < MIN_COLS || h < MIN_ROWS {
            c.center(h / 2 - 1, "Terminal too small", TEXT);
            c.center(
                h / 2 + 1,
                &format!("resize to at least {MIN_COLS} × {MIN_ROWS} (now {w} × {h})"),
                GRAY,
            );
            c.center(h / 2 + 3, "ctrl-c quit", FAINT);
            return Ok(c);
        }

        let layout = chat_layout(w, h);
        let lines = self.transcript(layout.page_w, stream);
        // Rows that were already on screen keep their age; only new ones start
        // the fade now. This is why scrolling or a repaint never re-animates.
        let now = Instant::now();
        if self.fade.len() != lines.len() {
            self.fade.resize_with(lines.len(), || now);
        }
        let max_scroll = lines.len().saturating_sub(layout.chat_h);
        let scroll = self.scroll.min(max_scroll);
        let end = lines.len().saturating_sub(scroll);
        let start = end.saturating_sub(layout.chat_h);

        // Header: one centred line — the checkpoint, its context and the
        // build. No bar under it; the conversation starts right below.
        let version = format!("v{}", env!("CARGO_PKG_VERSION"));
        let scroll_chip = if scroll > 0 {
            format!("↑{scroll}  ·  ")
        } else {
            String::new()
        };
        let tail = format!("ctx {}  ·  {version}", with_commas(meta.ctx));
        let name = fit(
            &meta.name,
            w.saturating_sub(width(&scroll_chip) + width(&tail) + 12).max(1),
        );
        let head_w = width(&name) + 5 + width(&scroll_chip) + width(&tail);
        {
            let mut row = PaneRow::at(&mut c, 1, w.saturating_sub(head_w) / 2, BACKDROP);
            row.t(TEXT_BOLD, &name);
            row.t(FAINT, "  ·  ");
            row.t(FAINT, &scroll_chip);
            row.t(FAINT, &tail);
        }

        for (i, line) in lines[start..end].iter().enumerate() {
            let y = layout.chat_y + i;
            if y >= layout.input_gap_y {
                break;
            }
            if line.text.is_empty() && line.lead.is_none() {
                continue;
            }
            let age = now.saturating_duration_since(self.fade[start + i]);
            let alpha = (age.as_secs_f32() / FADE.as_secs_f32()).clamp(0.0, 1.0);
            let mut row = PaneRow::at(&mut c, y, layout.x, BACKDROP);
            if let Some((glyph, glyph_style)) = line.lead {
                row.t(&fade_style(glyph_style, alpha), glyph);
            }
            if line.rich {
                for (text, kind) in inline_runs(&line.text) {
                    let style = match kind {
                        Kind::Code => CODE,
                        Kind::Bold => TEXT_BOLD,
                        Kind::Italic => ITALIC,
                        Kind::Link => LINK,
                        Kind::Url => FAINT,
                        Kind::Base => line.style,
                    };
                    row.t(&fade_style(style, alpha), &text);
                }
            } else if !line.text.is_empty() {
                row.t(&fade_style(line.style, alpha), &line.text);
            }
        }

        // Composer: a full-width bar docked to the bottom, so the writing
        // surface always spans the terminal rather than the reading column.
        {
            let mut row = PaneRow::at(&mut c, layout.input_gap_y, 0, BACKDROP);
            row.t(BORDER, &"─".repeat(layout.bar_w));
        }
        let spin = SPIN[(self
            .streaming_since
            .map(|t| t.elapsed().as_millis() / 90)
            .unwrap_or(0) as usize)
            % SPIN.len()];
        {
            let mut row = PaneRow::at(&mut c, layout.input_y, 0, BACKDROP);
            row.t(ACCENT_BOLD, "❯ ");
            if self.streaming {
                row.t(ACCENT, spin);
                row.t(FAINT, " generating");
                if let Some(t0) = self.streaming_since {
                    row.t(FAINT, &format!("  ·  {:.1}s", t0.elapsed().as_secs_f32()));
                }
            } else if self.input.is_empty() {
                // Cursor on the placeholder's first cell: one tight column,
                // no stray block between the arrow and the hint.
                let mut hint = "send a message".chars();
                if let Some(first) = hint.next() {
                    row.t(CURSOR, &first.to_string());
                    row.t(FAINT, hint.as_str());
                }
            } else {
                let visible = layout.bar_w.saturating_sub(4).max(1);
                let (start, end) = input_window(&self.input, self.cursor, visible);
                let split = self.cursor.clamp(start, end);
                let before: String = self.input[start..split].iter().collect();
                if !before.is_empty() {
                    row.t(TEXT, &before);
                }
                if self.cursor < end {
                    let at = self.input[self.cursor].to_string();
                    row.t(CURSOR, &at);
                    let after: String = self.input[self.cursor + 1..end].iter().collect();
                    if !after.is_empty() {
                        row.t(TEXT, &after);
                    }
                } else {
                    row.t(CURSOR, " ");
                }
            }
        }
        {
            let y = layout.input_y + 1;
            if y < layout.footer_y {
                let mut row = PaneRow::at(&mut c, y, 0, BACKDROP);
                row.t(BORDER, &"─".repeat(layout.bar_w));
            }
        }

        // Footer: keys on the left, the last turn's measurements on the right.
        // The measurement is dropped before the keys are shortened twice.
        let mut hint = if self.streaming {
            "generating · esc or ctrl-c stops"
        } else if meta.thinking {
            "↵ send · /help · ↑↓ scroll · ctrl-t reasoning · ctrl-c quit"
        } else {
            "↵ send · /help · ↑↓ scroll · ctrl-c quit"
        };
        let short = "↵ send · /help · ctrl-c quit";
        let mut right = String::new();
        let bar = layout.bar_w.saturating_sub(1);
        if let Some(detail) = self.messages.iter().rev().find_map(|m| m.detail.as_deref()) {
            let d = fit(detail, bar.saturating_sub(18));
            if width(hint) + width(&d) + 3 <= bar {
                right = d;
            } else if width(short) + width(&d) + 3 <= bar {
                hint = short;
                right = d;
            }
        }
        {
            let mut row = PaneRow::at(&mut c, layout.footer_y, 0, BACKDROP);
            // One backdrop cell is kept at the corner: a glyph painted flush
            // into the final column leaves the cursor in a pending wrap, and
            // the next escape can drop its colour.
            row.t(FAINT, &fit(hint, bar));
            if !right.is_empty() {
                row.pad(bar.saturating_sub(width(&right)));
                row.t(GRAY, &right);
            }
        }

        Ok(c)
    }
}

/// How long a row takes to reach full brightness after it first appears.
const FADE: Duration = Duration::from_millis(240);

/// Blend a row's foreground toward the backdrop. Palette styles are fixed
/// truecolor sequences; anything else (reverse video, a terminal default) is
/// returned unchanged, so the fade can never make text disappear.
fn fade_style(style: &str, t: f32) -> String {
    if t >= 1.0 {
        return style.to_string();
    }
    let Some(at) = style.rfind("\x1b[38;2;") else {
        return style.to_string();
    };
    let tail = &style[at + 7..];
    let Some(end) = tail.find('m') else {
        return style.to_string();
    };
    let mut rgb = tail[..end].split(';').filter_map(|v| v.parse::<f32>().ok());
    let (Some(r), Some(g), Some(b)) = (rgb.next(), rgb.next(), rgb.next()) else {
        return style.to_string();
    };
    let mix = |c: f32, floor: f32| (floor + (c - floor) * t).round().clamp(0.0, 255.0) as u8;
    format!(
        "{}\x1b[38;2;{};{};{}m",
        &style[..at],
        mix(r, 5.0),
        mix(g, 6.0),
        mix(b, 7.0)
    )
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Base,
    Code,
    Bold,
    Italic,
    Link,
    Url,
}

/// The markdown block a wrapped row came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Md {
    Prose,
    Code,
    Heading,
    Quote,
    Rule,
}

/// Colour, and whether inline spans apply, for each block kind.
fn md_ink(md: Md, base: &'static str) -> (&'static str, bool) {
    match md {
        Md::Prose => (base, true),
        Md::Heading => (ACCENT_BOLD, true),
        Md::Quote => (GRAY, true),
        Md::Code => (CODE, false),
        Md::Rule => (BORDER, false),
    }
}

/// Split one wrapped prose row into plain, `code`, **bold**, *italic* and link
/// runs. A marker left unclosed (a span the wrapper cut in half) stays literal.
fn inline_runs(line: &str) -> Vec<(String, Kind)> {
    let mut out: Vec<(String, Kind)> = Vec::new();
    let mut plain = String::new();
    let mut i = 0;
    while i < line.len() {
        let rest = &line[i..];
        if let Some((label, url, whole)) = link_at(rest) {
            if !plain.is_empty() {
                out.push((std::mem::take(&mut plain), Kind::Base));
            }
            out.push((label.to_string(), Kind::Link));
            out.push((format!(" {url}"), Kind::Url));
            i += whole;
            continue;
        }
        match span_at(rest) {
            Some((inner, whole, kind)) => {
                if !plain.is_empty() {
                    out.push((std::mem::take(&mut plain), Kind::Base));
                }
                out.push((inner.to_string(), kind));
                i += whole;
            }
            None => {
                let len = rest.chars().next().map_or(1, |c| c.len_utf8());
                plain.push_str(&rest[..len]);
                i += len;
            }
        }
    }
    if !plain.is_empty() {
        out.push((plain, Kind::Base));
    }
    if out.is_empty() {
        out.push((String::new(), Kind::Base));
    }
    out
}

/// The emphasis or code span at the head of `rest`: its text and total length.
fn span_at(rest: &str) -> Option<(&str, usize, Kind)> {
    for (open, close, kind) in [
        ("**", "**", Kind::Bold),
        ("__", "__", Kind::Bold),
        ("`", "`", Kind::Code),
        ("*", "*", Kind::Italic),
        ("_", "_", Kind::Italic),
    ] {
        let Some(after) = rest.strip_prefix(open) else {
            continue;
        };
        let Some(off) = after.find(close) else {
            continue;
        };
        if off > 0 {
            return Some((&after[..off], open.len() + off + close.len(), kind));
        }
    }
    None
}

/// `[label](url)` at the head of `rest`: label, URL and total length.
fn link_at(rest: &str) -> Option<(&str, &str, usize)> {
    let after = rest.strip_prefix('[')?;
    let mid = after.find("](")?;
    let close = after[mid + 2..].find(')')?;
    let label = &after[..mid];
    let url = &after[mid + 2..mid + 2 + close];
    if label.is_empty() || url.is_empty() {
        return None;
    }
    Some((label, url, 1 + mid + 2 + close + 1))
}

fn wrap_chat(text: &str, max: usize) -> Vec<String> {
    wrap_md(text, max).into_iter().map(|(line, _)| line).collect()
}

/// Wrap markdown into rows, tagging each with the block it came from. Fence
/// lines are markup and dropped; their contents are kept verbatim. Inline spans
/// are split later, per row, by [`inline_runs`].
fn wrap_md(text: &str, max: usize) -> Vec<(String, Md)> {
    let max = max.max(1);
    let mut out = Vec::new();
    // Model output is untrusted display text. Drop terminal control bytes so a
    // sampled escape sequence cannot repaint the screen or inject a command.
    // Tabs become spaces so indentation survives.
    let clean: String = text
        .chars()
        .flat_map(|ch| match ch {
            '\n' => vec!['\n'],
            '\t' => vec![' '; 4],
            ch if ch.is_control() => vec![' '],
            ch => vec![ch],
        })
        .collect();
    let mut in_fence = false;
    for line in clean.split('\n') {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        // Code and table rows are laid out by the model: keep every space and
        // cut long lines at the width instead of re-flowing words, which
        // collapsed indentation and misaligned columns.
        if in_fence || line.trim_start().starts_with('|') {
            out.extend(hard_break(line.trim_end(), max).into_iter().map(|row| (row, Md::Code)));
            continue;
        }
        let trimmed = line.trim();
        // `---`, `***`, `___`: a rule, drawn to the column width.
        let marks: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        if marks.len() >= 3
            && (marks.chars().all(|c| c == '-')
                || marks.chars().all(|c| c == '*')
                || marks.chars().all(|c| c == '_'))
        {
            out.push(("─".repeat(max), Md::Rule));
            continue;
        }
        let head = line.trim_start();
        // `### Heading`: the hashes are markup; the row is set bold.
        let hashes = head.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) && head[hashes..].starts_with(' ') {
            for piece in wrap_words(head[hashes..].trim_start(), max) {
                out.push((piece, Md::Heading));
            }
            continue;
        }
        // `> quoted` keeps its own gutter and loses the marker.
        if let Some(rest) = head.strip_prefix('>') {
            let rest = rest.strip_prefix(' ').unwrap_or(rest);
            for piece in wrap_words(rest, max.saturating_sub(2)) {
                out.push((format!("▏ {piece}"), Md::Quote));
            }
            continue;
        }
        let indent = (line.len() - head.len()).min(max / 2);
        let pad = " ".repeat(indent);
        // `- item`: the marker becomes a bullet and a hanging indent.
        let bullet = head
            .strip_prefix("- ")
            .or_else(|| head.strip_prefix("* "))
            .or_else(|| head.strip_prefix("+ "));
        if let Some(rest) = bullet {
            let room = max.saturating_sub(indent + 2).max(1);
            for (i, piece) in wrap_words(rest, room).into_iter().enumerate() {
                let lead = if i == 0 {
                    format!("{pad}• ")
                } else {
                    format!("{pad}  ")
                };
                out.push((format!("{lead}{piece}"), Md::Prose));
            }
            continue;
        }
        // Prose: keep the line's indent (nested lists) on every wrapped row.
        let pieces = wrap_words(line, max.saturating_sub(indent));
        if pieces.is_empty() {
            out.push((String::new(), Md::Prose));
        } else {
            out.extend(pieces.into_iter().map(|p| (format!("{pad}{p}"), Md::Prose)));
        }
    }
    if out.is_empty() {
        out.push((String::new(), Md::Prose));
    }
    out
}

/// Cut `line` into rows of at most `max` cells, keeping every character.
fn hard_break(line: &str, max: usize) -> Vec<String> {
    if line.is_empty() {
        return vec![String::new()];
    }
    let mut out = Vec::new();
    let mut row = String::new();
    for ch in line.chars() {
        let mut buf = [0u8; 4];
        if !row.is_empty() && width(&row) + width(ch.encode_utf8(&mut buf)) > max {
            out.push(std::mem::take(&mut row));
        }
        row.push(ch);
    }
    out.push(row);
    out
}

/// The next value in a doubling series between `lo` and `hi`.
fn step_doubling(value: usize, direction: i32, lo: usize, hi: usize) -> usize {
    let v = if direction > 0 {
        value.saturating_mul(2)
    } else if direction < 0 {
        value / 2
    } else {
        value
    };
    v.clamp(lo, hi)
}

fn wrap_words(text: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let mut out = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let word_w = width(word);
        if word_w > max {
            if !line.is_empty() {
                out.push(std::mem::take(&mut line));
            }
            out.extend(break_word(word, max));
            continue;
        }
        let add = if line.is_empty() { word_w } else { word_w + 1 };
        if !line.is_empty() && width(&line) + add > max {
            out.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

/// Pick the slice of the input that fits, biased around the cursor. Widths are
/// terminal cells so a wide character cannot push the cursor or frame border
/// off the row.
fn input_window(input: &[char], cursor: usize, max: usize) -> (usize, usize) {
    let len = input.len();
    if len == 0 {
        return (0, 0);
    }
    let at_end = cursor >= len;
    // At the end the cursor block itself occupies the final cell.
    let budget = if at_end {
        max.saturating_sub(1)
    } else {
        max
    };
    let mut start = cursor.min(len - 1);
    let mut used = char_width(input[start]);
    while start > 0 {
        let w = char_width(input[start - 1]);
        if used + w > budget {
            break;
        }
        start -= 1;
        used += w;
    }
    let mut end = if at_end { len } else { cursor + 1 };
    while end < len {
        let w = char_width(input[end]);
        if used + w > budget {
            break;
        }
        end += 1;
        used += w;
    }
    (start, end)
}

fn break_word(word: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut line = String::new();
    let mut used = 0;
    for ch in word.chars() {
        let w = char_width(ch);
        if used > 0 && used + w > max {
            out.push(std::mem::take(&mut line));
            used = 0;
        }
        line.push(ch);
        used += w;
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_width_counts_cells_not_chars() {
        assert_eq!(width("abc"), 3);
        assert_eq!(width("😊"), 2);
        assert_eq!(width("漢"), 2);
        assert_eq!(width("❤️"), 2);
        assert_eq!(width("👨‍👩‍👧‍👦"), 2);
        assert_eq!(width("🇺🇸"), 2);
        assert_eq!(width("1️⃣"), 2);
        assert_eq!(width("e\u{301}"), 1);
    }

    #[test]
    fn streaming_cancel_check_leaves_typed_ahead_keys_alone() {
        let mut input = Input::new();
        input.unread(Key::Char('a'));
        input.unread(Key::Enter);
        let mut empty: &[u8] = b"";
        // No new bytes: the check must not hand back the queued keys. Doing so
        // made the sink's unread loop spin forever.
        assert_eq!(input.poll_new_from(&mut empty), None);
        assert_eq!(input.poll_new_from(&mut empty), None);
        assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Char('a')));
        assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Enter));
    }

    #[test]
    fn streaming_cancel_check_reads_bytes_from_the_terminal() {
        let mut input = Input::new();
        let mut bytes: &[u8] = b"z";
        assert_eq!(input.poll_new_from(&mut bytes), Some(Key::Char('z')));
        assert_eq!(input.poll_new_from(&mut bytes), None);
    }

    #[test]
    fn keys_read_while_streaming_come_back_in_order() {
        let mut input = Input::new();
        input.unread(Key::Char('a'));
        input.unread(Key::Char('b'));
        input.unread(Key::Enter);
        assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Char('a')));
        assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Char('b')));
        assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Enter));
    }

    #[test]
    fn fit_and_wrap_never_exceed_the_cell_budget() {
        assert_eq!(fit("abc😊def", 5), "abc…");
        for max in 4..16 {
            for line in wrap_chat("Hello 😊 world 漢字", max) {
                assert!(width(&line) <= max, "{line:?} exceeds {max} cells");
            }
        }
    }

    #[test]
    fn thinking_has_its_own_block_and_can_be_collapsed() {
        let mut chat = Chat::new();
        chat.messages.push(ChatMessage {
            role: ChatRole::Assistant,
            text: "Final answer.".to_string(),
            thinking: Some("private reasoning".to_string()),
            detail: None,
        });

        let shown: Vec<String> = chat
            .transcript(40, None)
            .into_iter()
            .map(|line| line.text)
            .collect();
        // No heading: the reasoning is a gutter, and the answer carries no label.
        assert!(!shown.iter().any(|line| line == "REASONING" || line == "WEAVER"));
        assert!(shown.iter().any(|line| line.contains("private reasoning")));
        assert!(shown.iter().any(|line| line == "Final answer."));

        chat.show_thinking = false;
        let collapsed: Vec<String> = chat
            .transcript(40, None)
            .into_iter()
            .map(|line| line.text)
            .collect();
        assert!(!collapsed.iter().any(|line| line.contains("private reasoning")));
        assert!(collapsed
            .iter()
            .any(|line| line.contains("reasoning · 17 chars · ctrl-t")));
    }

    #[test]
    fn streaming_reasoning_sits_above_a_bare_answer() {
        let chat = Chat::new();
        let lines = chat.transcript(40, Some(("reasoning here", "answer here")));
        assert_eq!(lines[0].text, "reasoning here");
        assert_eq!(lines[0].lead, Some(("▏ ", FAINT)));
        assert_eq!(lines[1].text, "");
        assert_eq!(lines[2].text, "answer here");
        assert!(lines[2].lead.is_none());
    }

    #[test]
    fn user_turns_are_marked_with_the_composer_arrow() {
        let mut chat = Chat::new();
        chat.messages.push(ChatMessage {
            role: ChatRole::User,
            text: "hello there".to_string(),
            thinking: None,
            detail: None,
        });
        let lines = chat.transcript(40, None);
        assert_eq!(lines[0].text, "hello there");
        assert_eq!(lines[0].lead, Some(("❯ ", ACCENT_BOLD)));
        assert!(!lines[0].text.contains("YOU"));
    }


    /// Visible cells only: the palette's SGR sequences carry no layout.
    fn visible(text: &str) -> String {
        let mut out = String::new();
        let mut esc = false;
        for ch in text.chars() {
            if ch == '\x1b' {
                esc = true;
            } else if esc {
                esc = ch != 'm';
            } else {
                out.push(ch);
            }
        }
        out
    }

    #[test]
    fn a_frame_is_one_clean_column() {
        let mut chat = Chat::new();
        chat.messages.push(ChatMessage {
            role: ChatRole::User,
            text: "how do i build it with `cargo`?".to_string(),
            thinking: None,
            detail: None,
        });
        chat.messages.push(ChatMessage {
            role: ChatRole::Assistant,
            text: "## Build\n\nRun **this**:\n\n`cargo build --release`\n\n- one flag\n- another\n\n> it takes a minute\n\n[docs](https://x.dev)".to_string(),
            thinking: Some("the user wants the build command".to_string()),
            detail: Some("64 tok · 9.8 tok/s".to_string()),
        });
        let meta = ChatMeta {
            name: "ornith-35b".to_string(),
            ctx: 96000,
            thinking: true,
        };
        let (w, h) = (88, 28);
        let canvas = chat.draw(&meta, w, h, None).unwrap();
        let rows: Vec<String> = canvas.lines.iter().map(|l| visible(&l.text)).collect();
        for (i, row) in rows.iter().enumerate() {
            println!("{i:>2}|{row}");
        }
        for (i, line) in canvas.lines.iter().enumerate() {
            assert!(line.width <= w, "row {i} is {} cells wide", line.width);
        }
        let all = rows.join("\n");
        // No role headings at all; the arrow and the gutter are the only marks.
        for label in ["YOU", "WEAVER", "REASONING", "MODEL"] {
            assert!(!all.contains(label), "{label} is still on screen:\n{all}");
        }
        assert!(all.contains("❯ how do i build it with cargo?"));
        assert!(all.contains("▏ the user wants the build command"));
        // Markdown: markup is gone, the blocks are there.
        assert!(all.contains("Build") && !all.contains("## Build"), "{all}");
        assert!(all.contains("• one flag"), "{all}");
        assert!(all.contains("▏ it takes a minute"), "{all}");
        assert!(all.contains("docs https://x.dev"), "{all}");
        assert!(all.contains("cargo build --release"));
        // Two rules close the composer bar; the header carries none.
        let bars = rows.iter().filter(|r| r.trim_start().starts_with('─')).count();
        assert_eq!(bars, 2, "{all}");
        // The composer is the same arrow, on the same column.
        assert!(all.lines().any(|r| r.trim_start().starts_with("❯ send a message")), "{all}");
        // The composer bar is docked: its rules span the whole terminal.
        let bars: Vec<&String> = rows.iter().filter(|r| r.starts_with('─')).collect();
        assert_eq!(bars.len(), 2, "{all}");
        for bar in bars {
            assert_eq!(bar.chars().count(), w, "composer bar does not span the terminal");
        }
        // Header keeps only the model, context and build, and is centred.
        let head = &rows[1];
        assert!(!head.contains("weaver"), "{head}");
        assert!(!head.contains('▌'), "{head}");
        assert!(head.contains("ornith-35b"), "{head}");
        assert!(head.contains("ctx 96,000") && head.contains("v"), "{head}");
        let lead = head.chars().count() - head.trim_start().chars().count();
        let centred = (w - head.trim().chars().count()) / 2;
        assert!(lead.abs_diff(centred) <= 1, "header is not centred: {head:?}");
        assert!(!rows[2].contains('─'), "a bar is still above the chat:\n{all}");
        // The footer keeps a backdrop cell at the corner, so nothing is painted
        // into the final column where an erase would drop it.
        assert!(
            canvas.lines[h - 2].width <= w - 1,
            "footer reaches the corner"
        );
        assert!(canvas.lines[h - 2].text.contains(GRAY), "footer stats lost their colour");
    }

    #[test]
    fn markdown_blocks_and_inline_spans() {
        let rows = wrap_md("## Title\n\n- one\n- two\n\n> quoted\n\n---\n\nplain", 40);
        assert!(rows.iter().any(|(t, md)| *md == Md::Heading && t == "Title"), "{rows:?}");
        assert!(rows.iter().any(|(t, md)| *md == Md::Prose && t == "• one"), "{rows:?}");
        assert!(rows.iter().any(|(t, md)| *md == Md::Quote && t == "▏ quoted"), "{rows:?}");
        assert!(rows.iter().any(|(_, md)| *md == Md::Rule), "{rows:?}");
        // Markers never reach the screen.
        let shown: String = rows.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n");
        assert!(!shown.contains("##") && !shown.contains("- one") && !shown.contains("> quoted"));

        let runs = inline_runs("see [docs](https://x.dev) and *soft* dawn");
        assert!(runs.iter().any(|(t, k)| t == "docs" && matches!(k, Kind::Link)), "{runs:?}");
        assert!(runs.iter().any(|(t, k)| t.trim() == "https://x.dev" && matches!(k, Kind::Url)), "{runs:?}");
        assert!(runs.iter().any(|(t, k)| t == "soft" && matches!(k, Kind::Italic)), "{runs:?}");
        assert!(runs.iter().any(|(t, _)| t == "see "), "{runs:?}");
    }

    #[test]
    fn prose_marks_up_code_and_bold_only() {
        let runs = inline_runs("call `foo()` and **stop**");
        let kinds: Vec<Kind> = runs.iter().map(|(_, k)| *k).collect();
        assert!(matches!(kinds[1], Kind::Code));
        assert!(matches!(kinds[3], Kind::Bold));
        assert_eq!(runs[1].0, "foo()");
        assert_eq!(runs[3].0, "stop");
        // An unclosed marker is literal text, not a half-applied style.
        assert_eq!(inline_runs("a `b").len(), 1);
    }

    #[test]
    fn fade_starts_at_the_backdrop_and_keeps_bold() {
        let dim = fade_style(TEXT, 0.0);
        assert!(dim.contains("38;2;5;6;7"), "{dim}");
        assert_eq!(fade_style(TEXT, 1.0), TEXT);
        assert!(fade_style(TEXT_BOLD, 0.0).starts_with("\x1b[1m"));
        // Reverse video has no colour to blend and must survive untouched.
        assert_eq!(fade_style(CURSOR, 0.0), CURSOR);
    }

    #[test]
    fn input_window_stays_within_the_input_row() {
        let input: Vec<char> = "a😊bc".chars().collect();
        for cursor in 0..=input.len() {
            for max in 4..8 {
                let (start, end) = input_window(&input, cursor, max);
                let text: String = input[start..end].iter().collect();
                let cursor_cell = usize::from(cursor >= input.len());
                assert!(
                    width(&text) + cursor_cell <= max,
                    "{text:?} at cursor {cursor} exceeds {max} cells"
                );
            }
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "weaver-tui-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("scratch dir");
        path
    }

    fn checkpoint(dir: &Path) {
        fs::create_dir_all(dir).expect("checkpoint dir");
        fs::write(dir.join("config.json"), "{}").expect("config.json");
    }

    #[test]
    fn chat_wrap_keeps_code_tables_and_list_indent() {
        let text = "Here:\n```python\ndef f(x):\n    return  x  * 2\n```\n| a  | bb |\n|----|----|\n  - a nested item that is long enough to wrap onto a second row";
        let rows = wrap_chat(text, 24);
        assert!(rows.contains(&"    return  x  * 2".to_string()), "{rows:?}");
        assert!(rows.contains(&"| a  | bb |".to_string()), "{rows:?}");
        let item: Vec<&String> = rows.iter().filter(|r| r.contains("nested") || r.contains("second")).collect();
        assert!(item.iter().all(|r| r.starts_with("  ")), "{rows:?}");
        assert!(rows.iter().all(|r| width(r) <= 24), "{rows:?}");
        // A long code line is cut, not dropped.
        let long = wrap_chat("```\nabcdefghijklmnopqrstuvwxyz\n```", 10);
        assert_eq!(long.concat().replace("```", ""), "abcdefghijklmnopqrstuvwxyz");
        // Control bytes are still neutralised.
        assert!(!wrap_chat("a\x1b[2Jb", 20).concat().contains('\x1b'));
    }

    #[test]
    fn profile_window_opens_beside_the_setup_window() {
        for (w, h) in [(80, 24), (100, 30), (120, 40), (160, 48)] {
            let (main, profile) = split_rects(w, h, 0.0);
            assert_eq!(main.w, MAIN_W, "{w}x{h}: setup holds its width at rest");
            assert_eq!(profile.w, 0, "{w}x{h}: profile closed at rest");
            assert_eq!(main.x, (w - main.w) / 2, "{w}x{h}: setup centred at rest");

            let mut prev = (main.w, 0);
            for step in 0..=10 {
                let (main, profile) = split_rects(w, h, step as f64 / 10.0);
                assert_eq!(main.w, MAIN_W, "{w}x{h}: setup width fixed at step {step}");
                assert!(main.x + main.w <= w, "{w}x{h}: setup {main:?} off screen");
                assert!(profile.x + profile.w <= w, "{w}x{h}: profile {profile:?} off screen");
                assert!(main.y + main.h <= h && profile.y + profile.h <= h);
                assert!(profile.w >= prev.1, "profile shrank at step {step}");
                assert!(main.x + main.w <= profile.x, "{w}x{h}: windows overlap at step {step}");
                assert!(profile.w <= PROFILE_MAX, "{w}x{h}: profile too wide");
                prev = (main.w, profile.w);
            }
            let (main, profile) = split_rects(w, h, 1.0);
            assert!(profile.w > 0 && main.w > 0, "{w}x{h}: both windows visible");
            assert_eq!(main.y, profile.y);
            assert_eq!(main.h, profile.h);
            assert_eq!(main.x, (w - (profile.x + profile.w - main.x)) / 2, "group centred");
        }
    }

    #[test]
    fn settings_steps_double() {
        assert_eq!(step_doubling(4096, 1, 1024, 131072), 8192);
        assert_eq!(step_doubling(4096, -1, 1024, 131072), 2048);
        assert_eq!(step_doubling(131072, 1, 1024, 131072), 131072);
        assert_eq!(step_doubling(512, 1, 64, 32768), 1024);
    }

    #[test]
    fn a_listed_checkpoint_must_be_loadable() {
        let root = std::env::temp_dir().join(format!("weaver-runnable-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mk = |name: &str, files: &[&str]| {
            let d = root.join(name);
            fs::create_dir_all(&d).unwrap();
            for f in files {
                fs::write(d.join(f), "").unwrap();
            }
            d
        };
        // A test fixture: config and weights, no tokenizer.
        let fixture = mk("fixture", &["config.json", "model.safetensors"]);
        let e = runnable(&fixture, false).unwrap_err();
        assert!(e.contains("no tokenizer.json"), "{e}");
        // A GGUF download: config and tokenizer, but GGUF weights.
        let gguf = mk("gguf", &["config.json", "tokenizer.json", "m-Q4_K_M.gguf"]);
        let e = runnable(&gguf, false).unwrap_err();
        assert!(e.contains("GGUF"), "{e}");
        // A dense HF checkpoint.
        let hf = mk("hf", &["config.json", "tokenizer.json", "model.safetensors"]);
        assert!(runnable(&hf, false).is_ok());
        // A packed checkpoint: weights in dense/, tokenizer beside dense/.
        mk("packed", &["tokenizer.json"]);
        let dense = mk("packed/dense", &["config.json", "layer000.safetensors"]);
        assert!(runnable(&dense, true).is_ok());
        // ...and without the tokenizer, the reason names the packed directory.
        let bare = mk("bare/dense", &["config.json", "layer000.safetensors"]);
        let e = runnable(&bare, true).unwrap_err();
        assert!(e.contains("bare") && e.contains("no tokenizer.json"), "{e}");
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn discovery_finds_nested_checkpoints_and_skips_cache_noise() {
        let root = scratch("scan");
        checkpoint(&root.join("nested/model"));
        checkpoint(&root.join(".hidden/model"));
        checkpoint(&root.join("blobs/abc123"));

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        scan_root(&root, 4, &mut out, &mut seen);

        let names: Vec<&str> = out.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["model"]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn huggingface_snapshots_use_the_current_revision_and_a_friendly_name() {
        let root = scratch("hf");
        let repo = root.join("models--Qwen--Qwen2.5-0.5B-Instruct");
        checkpoint(&repo.join("snapshots/aaa"));
        checkpoint(&repo.join("snapshots/bbb"));
        fs::create_dir_all(repo.join("refs")).expect("refs");
        fs::write(repo.join("refs/main"), "bbb\n").expect("refs/main");

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        scan_root(&root, 4, &mut out, &mut seen);

        assert_eq!(out.len(), 1, "only the current revision should be listed");
        assert_eq!(out[0].name, "Qwen/Qwen2.5-0.5B-Instruct");
        assert!(out[0].path.ends_with("snapshots/bbb"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_dense_directory_beside_an_expert_container_is_listed_as_packed() {
        let root = scratch("packed");
        checkpoint(&root.join("ornith/dense"));
        fs::write(root.join("ornith/experts.q4"), b"").expect("experts.q4");

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        scan_root(&root, 4, &mut out, &mut seen);

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "ornith");
        assert!(out[0].packed.is_some());
        let _ = fs::remove_dir_all(&root);
    }

}


