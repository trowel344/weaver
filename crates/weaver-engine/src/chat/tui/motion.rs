//! Motion: the living backdrop and the small, physical responses to keys.
//!
//! Two things live here. The **field** is the card's dot grid, drawn into every
//! backdrop cell, fading out from the top left, with a soft light drifting
//! slowly across it; window edges catch the same light. **Pulses** are short
//! decays started by a key: a selection that thumps bright and settles, a press
//! that flashes, a value that nudges. Together they make the screens feel like
//! they respond to touch, which is what "haptic" can mean in a terminal.
//!
//! Everything is a pure function of time, so a frame can be drawn at any
//! moment and two frames at the same instant are identical. `WEAVER_MOTION=0`
//! freezes the field and turns pulses off.

#![allow(unused_imports)]
use super::*;

/// Frame interval while something is moving: ~15 fps is smooth for a drifting
/// field and cheap for the terminal (a frame is tens of kilobytes).
pub(crate) const TICK: Duration = Duration::from_millis(66);
/// Frame interval while a pulse is decaying: short pulses need finer steps.
pub(crate) const TICK_FAST: Duration = Duration::from_millis(16);

/// Whether motion is on: colour is on and `WEAVER_MOTION` is not `0`.
pub(crate) fn enabled() -> bool {
    std::env::var_os("NO_COLOR").is_none()
        && std::env::var("WEAVER_MOTION").map(|v| v != "0").unwrap_or(true)
}

/// Seconds since the process's first frame: the field's clock.
pub(crate) fn clock() -> f64 {
    use std::sync::OnceLock;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

pub(crate) fn ease_out(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    let m = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
    (m(a.0, b.0), m(a.1, b.1), m(a.2, b.2))
}

pub(crate) fn fg(c: Rgb) -> String {
    format!("\x1b[38;2;{};{};{}m", c.0, c.1, c.2)
}

pub(crate) fn bg(c: Rgb) -> String {
    format!("\x1b[48;2;{};{};{}m", c.0, c.1, c.2)
}

/// A style's truecolor foreground moved toward `to` by `t`, keeping its other
/// attributes (bold, italic). Styles without a truecolor foreground come back
/// unchanged.
pub(crate) fn tint(style: &str, to: Rgb, t: f64) -> String {
    if t <= 0.0 {
        return style.to_string();
    }
    let Some(at) = style.rfind("\x1b[38;2;") else {
        return style.to_string();
    };
    let tail = &style[at + 7..];
    let Some(end) = tail.find('m') else {
        return style.to_string();
    };
    let mut v = tail[..end].split(';').filter_map(|x| x.parse::<u8>().ok());
    let (Some(r), Some(g), Some(b)) = (v.next(), v.next(), v.next()) else {
        return style.to_string();
    };
    format!("{}{}{}", &style[..at], fg(mix((r, g, b), to, t)), &tail[end + 1..])
}

/// A decay started by a key: 1.0 at the press, easing to 0.0 over `dur`.
#[derive(Clone, Copy)]
pub(crate) struct Pulse {
    at: Option<Instant>,
    dur: Duration,
}

impl Pulse {
    pub(crate) const fn new(ms: u64) -> Pulse {
        Pulse { at: None, dur: Duration::from_millis(ms) }
    }

    pub(crate) fn fire(&mut self) {
        if enabled() {
            self.at = Some(Instant::now());
        }
    }

    /// 1.0 just after `fire`, 0.0 once `dur` has passed (or never fired).
    pub(crate) fn level(&self) -> f64 {
        let Some(at) = self.at else { return 0.0 };
        let t = at.elapsed().as_secs_f64() / self.dur.as_secs_f64();
        if t >= 1.0 {
            0.0
        } else {
            1.0 - ease_out(t)
        }
    }

    pub(crate) fn active(&self) -> bool {
        self.at.is_some_and(|a| a.elapsed() < self.dur)
    }
}

/// The animated backdrop for one frame.
#[derive(Clone, Copy)]
pub(crate) struct Field {
    pub(crate) t: f64,
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// A rectangle `(x0, y0, x1, y1)` (exclusive ends) kept free of dots, for
    /// text that sits directly on the backdrop.
    pub(crate) quiet: Option<(usize, usize, usize, usize)>,
}

/// Brightest a dot gets, as a mix from the backdrop toward this.
const DOT_PEAK: Rgb = (104, 107, 115);

impl Field {
    pub(crate) fn new(w: usize, h: usize) -> Field {
        let t = if enabled() { clock() } else { 0.0 };
        Field { t, w, h, quiet: None }
    }

    /// Where the drifting light is, in cells. A slow Lissajous path (about 26 s
    /// across, 17 s down), so it is always moving but never hurried.
    pub(crate) fn light(&self) -> (f64, f64) {
        let (w, h) = (self.w as f64, self.h as f64);
        (
            w * (0.5 + 0.36 * (self.t * 0.24).sin()),
            h * (0.48 + 0.34 * (self.t * 0.37 + 1.3).sin()),
        )
    }

    /// The light's strength at a cell, 0..1. Rows count double: a cell is about
    /// twice as tall as it is wide.
    pub(crate) fn glow(&self, x: usize, y: usize) -> f64 {
        let (lx, ly) = self.light();
        let r = (self.w as f64 * 0.30).max(12.0);
        let dx = (x as f64 - lx) / r;
        let dy = (y as f64 - ly) * 2.0 / r;
        (-(dx * dx + dy * dy)).exp()
    }

    /// A dot's ink at `(x, y)`, or `None` for a plain backdrop cell.
    pub(crate) fn dot(&self, x: usize, y: usize) -> Option<Rgb> {
        if x % 4 != 2 || y % 2 != 1 {
            return None;
        }
        if let Some((x0, y0, x1, y1)) = self.quiet {
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                return None;
            }
        }
        let (w, h) = (self.w.max(1) as f64, self.h.max(1) as f64);
        // The card's mask: present at the top left, gone by the far corner.
        let dx = (x as f64 / w - 0.22) / 0.70;
        let dy = (y as f64 / h - 0.24) / 0.80;
        let mask = 1.0 - smoothstep(0.15, 1.0, (dx * dx + dy * dy).sqrt());
        // A faint shimmer travelling across the grid.
        let shimmer = 0.86 + 0.14 * ((x as f64) * 0.21 + (y as f64) * 0.33 - self.t * 1.6).sin();
        let level = (0.42 * mask + 0.62 * self.glow(x, y)) * shimmer;
        // Coarse steps: a dot only changes when its level crosses one, so a
        // frame of drifting light touches a few dozen cells, not all of them.
        let level = (level * 12.0).round() / 12.0;
        (level > 0.05).then(|| mix(BACKDROP_RGB, DOT_PEAK, level))
    }
}

/// A damped spring's progress from 0 to 1 after `t` seconds: `freq` sets how
/// quickly it moves, `zeta` < 1 lets it overshoot a little and settle, which
/// is what makes a moving part feel like it has weight.
pub(crate) fn spring(t: f64, freq: f64, zeta: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let w = std::f64::consts::TAU * freq;
    let wd = w * (1.0 - zeta * zeta).sqrt();
    1.0 - (-zeta * w * t).exp() * ((wd * t).cos() + zeta * w / wd * (wd * t).sin())
}

/// Lower block elements by eighths, for drawing edges finer than a cell.
pub(crate) const LOWER: [&str; 9] = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];

/// A value that springs to each new target from wherever it currently is.
#[derive(Clone, Copy)]
pub(crate) struct Glide {
    from: f64,
    to: f64,
    at: Option<Instant>,
}

const GLIDE_FREQ: f64 = 3.4;
const GLIDE_ZETA: f64 = 0.62;

impl Glide {
    pub(crate) const fn new() -> Glide {
        Glide { from: 0.0, to: 0.0, at: None }
    }

    pub(crate) fn pos(&self) -> f64 {
        match self.at {
            None => self.to,
            Some(at) if !enabled() => {
                let _ = at;
                self.to
            }
            Some(at) => {
                let p = spring(at.elapsed().as_secs_f64(), GLIDE_FREQ, GLIDE_ZETA);
                self.from + (self.to - self.from) * p
            }
        }
    }

    /// Head for `to`. The first target is taken as-is (nothing to glide from).
    pub(crate) fn go(&mut self, to: f64) {
        if (to - self.to).abs() < 1e-9 {
            return;
        }
        if self.at.is_none() && self.from == 0.0 && self.to == 0.0 {
            self.from = to;
            self.to = to;
            self.at = Some(Instant::now() - Duration::from_secs(5));
            return;
        }
        self.from = self.pos();
        self.to = to;
        self.at = Some(Instant::now());
    }

    pub(crate) fn moving(&self) -> bool {
        self.at.is_some_and(|a| a.elapsed() < Duration::from_millis(900)) && enabled()
    }
}
