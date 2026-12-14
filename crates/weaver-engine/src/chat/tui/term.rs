#![allow(unused_imports)]
use super::*;

pub(crate) struct Terminal {
    pub(crate) saved: Option<String>,
    /// Where stderr went while the screens were up, and the real stderr to
    /// put back. See [`StderrLog`].
    pub(crate) log: Option<StderrLog>,
}

/// stderr, sent to a file while the TUI owns the screen.
///
/// Anything written to the terminal outside a frame lands on top of it, and a
/// line that reaches the bottom row scrolls the whole screen: the engine's
/// load messages did exactly that (`inkling: int3 experts from …`), and since
/// frames are now sent as differences the damage stayed on screen. Muting each
/// message by hand missed some, so the descriptor itself is redirected: the
/// engine, CUDA and any panic all write to the log instead, and the log's tail
/// is shown after exit if something went wrong.
pub(crate) struct StderrLog {
    saved_fd: i32,
    pub(crate) path: PathBuf,
}

extern "C" {
    fn dup(fd: i32) -> i32;
    fn dup2(old: i32, new: i32) -> i32;
    fn close(fd: i32) -> i32;
}

impl StderrLog {
    pub(crate) fn path() -> PathBuf {
        let base = std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
            .unwrap_or_else(std::env::temp_dir);
        base.join("weaver").join("tui.log")
    }

    fn start() -> Option<StderrLog> {
        use std::os::fd::AsRawFd;
        let path = Self::path();
        fs::create_dir_all(path.parent()?).ok()?;
        let file = fs::File::create(&path).ok()?;
        // SAFETY: plain descriptor calls; 2 is stderr, `file` stays open until
        // dup2 has copied it.
        let saved_fd = unsafe { dup(2) };
        if saved_fd < 0 || unsafe { dup2(file.as_raw_fd(), 2) } < 0 {
            if saved_fd >= 0 {
                unsafe { close(saved_fd) };
            }
            return None;
        }
        Some(StderrLog { saved_fd, path })
    }

    fn stop(&mut self) {
        // SAFETY: restores the descriptor saved in `start`.
        unsafe {
            dup2(self.saved_fd, 2);
            close(self.saved_fd);
        }
        // Errors are not swallowed: if the session logged one, show the end.
        if let Ok(text) = fs::read_to_string(&self.path) {
            let lower = text.to_lowercase();
            if lower.contains("panic") || lower.contains("error") {
                let tail: Vec<&str> = text.lines().rev().take(12).collect();
                eprintln!("weaver: messages from the session (full log: {}):", self.path.display());
                for line in tail.iter().rev() {
                    eprintln!("  {line}");
                }
            }
        }
    }
}

impl Terminal {
    pub(crate) fn enter() -> Result<Terminal, String> {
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

        present::invalidate();
        crate::memguard::FULLSCREEN.store(true, std::sync::atomic::Ordering::SeqCst);
        print!("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H\x1b[0m");
        // A terminal window is rarely a whole number of cells, and the pixels
        // left over at the right and bottom show the terminal's own background
        // (Adwaita Dark in Black Box): a lighter band around the backdrop. Set
        // that background to the backdrop while Weaver owns the screen (OSC 11),
        // and give the user's colour back on exit (OSC 111).
        if Palette::new().on {
            let (r, g, b) = BACKDROP_RGB;
            print!("\x1b]11;rgb:{r:02x}/{g:02x}/{b:02x}\x1b\\");
        }
        io::stdout().flush().map_err(|e| e.to_string())?;
        let log = StderrLog::start();
        Ok(Terminal { saved, log })
    }

    pub(crate) fn size() -> (usize, usize) {
        // Ask the terminal driver directly: this runs on every frame, and
        // starting an `stty` process 60 times a second was itself a load.
        #[cfg(target_os = "linux")]
        {
            #[repr(C)]
            struct WinSize {
                rows: u16,
                cols: u16,
                xpixel: u16,
                ypixel: u16,
            }
            extern "C" {
                fn ioctl(fd: i32, request: u64, ...) -> i32;
            }
            const TIOCGWINSZ: u64 = 0x5413;
            let mut ws = WinSize { rows: 0, cols: 0, xpixel: 0, ypixel: 0 };
            for fd in [1, 0, 2] {
                // SAFETY: TIOCGWINSZ fills exactly this struct.
                if unsafe { ioctl(fd, TIOCGWINSZ, &mut ws as *mut WinSize) } == 0
                    && ws.rows >= 10
                    && ws.cols >= 20
                {
                    return (ws.cols as usize, ws.rows as usize);
                }
            }
        }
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
        present::invalidate();
        crate::memguard::FULLSCREEN.store(false, std::sync::atomic::Ordering::SeqCst);
        print!("\x1b]111\x1b\\\x1b[0m\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
        if let Some(mut log) = self.log.take() {
            log.stop();
        }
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
pub(crate) enum Key {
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
    /// A click or wheel turn, where the screen asked for them ([`MouseOn`]).
    Mouse(Mouse),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MouseKind {
    /// The left button went down.
    Click,
    WheelUp,
    WheelDown,
    /// The mouse moved with the left button held (only with [`MouseOn::drag`]).
    Drag,
    /// The left button came up.
    Release,
    /// Any other button: nothing on these screens.
    Other,
}

/// A mouse report, at 0-based cell `x`, `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mouse {
    pub(crate) kind: MouseKind,
    pub(crate) x: usize,
    pub(crate) y: usize,
}

/// Mouse reporting (clicks and the wheel, SGR coordinates) while this lives.
/// The chat asks for drags as well ([`MouseOn::drag`]) and does its own text
/// selection; most terminals still select natively with Shift held.
pub(crate) struct MouseOn;

impl MouseOn {
    pub(crate) fn new() -> MouseOn {
        print!("\x1b[?1000h\x1b[?1006h");
        let _ = io::stdout().flush();
        MouseOn
    }

    /// Clicks, the wheel, and motion while a button is held.
    pub(crate) fn drag() -> MouseOn {
        print!("\x1b[?1000h\x1b[?1002h\x1b[?1006h");
        let _ = io::stdout().flush();
        MouseOn
    }
}

impl Drop for MouseOn {
    fn drop(&mut self) {
        print!("\x1b[?1006l\x1b[?1002l\x1b[?1000l");
        let _ = io::stdout().flush();
    }
}

/// `ESC [ < b ; x ; y M|m`, from just after the `<`: the report and the bytes
/// it took, or `None` while it is still arriving (or is not one).
pub(crate) fn parse_sgr_mouse(rest: &[u8]) -> Option<(Mouse, usize)> {
    let end = rest.iter().position(|&b| b == b'M' || b == b'm')?;
    let text = std::str::from_utf8(&rest[..end]).ok()?;
    let mut it = text.split(';').map(|n| n.parse::<usize>().ok());
    let (b, x, y) = (it.next()??, it.next()??, it.next()??);
    let press = rest[end] == b'M';
    let kind = match (b, press) {
        (0, true) => MouseKind::Click,
        (0, false) => MouseKind::Release,
        (32, true) => MouseKind::Drag,
        (64, _) => MouseKind::WheelUp,
        (65, _) => MouseKind::WheelDown,
        _ => MouseKind::Other,
    };
    Some((Mouse { kind, x: x.saturating_sub(1), y: y.saturating_sub(1) }, end + 1))
}

pub(crate) struct Input {
    pub(crate) stdin: io::Stdin,
    pub(crate) buf: Vec<u8>,
    pub(crate) esc_at: Option<Instant>,
    /// Keys read while a reply was streaming, handed back in order so typed
    /// ahead input is not swallowed by the cancel check.
    pub(crate) pushback: Vec<Key>,
}

impl Input {
    pub(crate) fn new() -> Input {
        Input {
            stdin: io::stdin(),
            buf: Vec::new(),
            esc_at: None,
            pushback: Vec::new(),
        }
    }

    /// Hand a key back to the next [`read_key`](Self::read_key).
    pub(crate) fn unread(&mut self, key: Key) {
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
    pub(crate) fn poll_new(&mut self) -> Option<Key> {
        let mut stdin = io::stdin();
        self.poll_new_from(&mut stdin)
    }

    /// [`Self::poll_new`] against an arbitrary reader, so tests never read the
    /// real terminal.
    pub(crate) fn poll_new_from(&mut self, stdin: &mut impl io::Read) -> Option<Key> {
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
    pub(crate) fn read_key(&mut self, timeout: Option<Duration>) -> Option<Key> {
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

    pub(crate) fn next_key(&mut self) -> Option<Key> {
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

    pub(crate) fn escape_key(&mut self) -> Option<Key> {
        let now = Instant::now();
        let first = *self.esc_at.get_or_insert(now);
        let expired = now.duration_since(first) >= Duration::from_millis(30);
        let len = self.buf.len();

        // A mouse report: `ESC [ <` and up to a dozen more bytes.
        if len >= 3 && self.buf[1] == b'[' && self.buf[2] == b'<' {
            if let Some((m, n)) = parse_sgr_mouse(&self.buf[3..]) {
                self.take(3 + n);
                self.esc_at = None;
                return Some(Key::Mouse(m));
            }
            let partial = self.buf[3..].iter().all(|b| b.is_ascii_digit() || *b == b';') && len < 32;
            if partial && now.duration_since(first) < Duration::from_millis(200) {
                return None;
            }
        }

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

    pub(crate) fn utf8_key(&mut self) -> Option<Key> {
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

    pub(crate) fn take(&mut self, n: usize) {
        self.buf.drain(..n.min(self.buf.len()));
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------
