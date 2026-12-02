#![allow(unused_imports)]
use super::*;

pub(crate) const RESET: &str = "\x1b[0m";

// A dark, cool palette: a clean near-black backdrop, neutral graphite windows,
// and a single burnt-blue accent (#658DA6 and its lighter tints). Backgrounds
// are part of the palette because the setup screen is built from floating
// panes rather than rule-separated sections. Truecolor keeps the accent's
// deliberate desaturation; a terminal without it falls back to its default
// foreground, which leaves the layout readable.
pub(crate) const BACKDROP: &str = "\x1b[48;2;5;6;7m";
pub(crate) const PANEL: &str = "\x1b[48;2;11;12;14m";
pub(crate) const PANEL_SOFT: &str = "\x1b[48;2;9;10;12m";
pub(crate) const PANEL_RAISED: &str = "\x1b[48;2;20;22;25m";
pub(crate) const BORDER: &str = "\x1b[38;2;38;47;55m";
pub(crate) const BORDER_LIT: &str = "\x1b[38;2;76;108;130m";
pub(crate) const ACCENT: &str = "\x1b[38;2;101;141;166m";
pub(crate) const ACCENT_BOLD: &str = "\x1b[1m\x1b[38;2;141;181;204m";
pub(crate) const TEAL: &str = "\x1b[38;2;138;175;192m";
pub(crate) const GREEN: &str = "\x1b[38;2;126;168;141m";
pub(crate) const RED: &str = "\x1b[38;2;200;138;128m";
pub(crate) const GRAY: &str = "\x1b[38;2;156;166;172m";
pub(crate) const FAINT: &str = "\x1b[38;2;94;105;112m";
pub(crate) const TEXT: &str = "\x1b[38;2;227;231;233m";
pub(crate) const TEXT_BOLD: &str = "\x1b[1m\x1b[38;2;238;242;244m";
/// Section labels: bold and dim, so headings separate blocks of content by
/// weight alone and never need a colour of their own.
pub(crate) const LABEL: &str = "\x1b[1m\x1b[38;2;107;117;124m";
/// Code and table rows: a cool tint that separates model-formatted blocks from
/// prose without the weight of a background fill.
pub(crate) const CODE: &str = "\x1b[38;2;160;190;205m";
/// Emphasis: italic in the prose colour, so it never outshines the text.
pub(crate) const ITALIC: &str = "\x1b[3m\x1b[38;2;227;231;233m";
/// A link's label: underlined accent. The URL follows it in [`FAINT`].
pub(crate) const LINK: &str = "\x1b[4m\x1b[38;2;141;181;204m";
pub(crate) const CURSOR: &str = "\x1b[7m";
pub(crate) const SEL_BG: &str = PANEL_RAISED;

// Panes have no box borders. The left side is two cells: a half block that
// fades into the backdrop and a full block that stays lit on the inside, so
// the edge reads `▌█`. The right side is left open. The rail fades from top to
// bottom: burnt blue at the head, dark silver through the middle, and a dark
// grey a shade above the backdrop at the foot.
pub(crate) type Ink = ((u8, u8, u8), (u8, u8, u8));
pub(crate) const RAIL_TOP: Ink = ((76, 108, 130), (141, 181, 204));
pub(crate) const RAIL_MID: Ink = ((74, 80, 86), (142, 148, 154));
pub(crate) const RAIL_END: Ink = ((26, 29, 32), (50, 54, 58));

pub(crate) const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub(crate) const MIN_COLS: usize = 72;
pub(crate) const MIN_ROWS: usize = 22;
pub(crate) const PAGE_MAX: usize = 116;
/// The setup window keeps one fixed, comfortable column width.
pub(crate) const MAIN_W: usize = 55;
/// The profile beside it takes the rest of the row, up to this. It stays
/// narrower than the setup window so it reads as a companion, not a peer.
pub(crate) const PROFILE_MAX: usize = 48;
/// Width of the headline bars: slim columns, spaced across the pane, so the
/// numbers above them carry the reading and the colour only accents it.
pub(crate) const BAR_W: usize = 4;
/// The bars keep a compact, chart-like height even when the pane is tall; a
/// column that runs the whole profile reads as a wall of colour.
pub(crate) const BAR_H_MAX: usize = 12;

#[derive(Clone, Copy)]
pub(crate) struct Palette {
    pub(crate) on: bool,
}

impl Palette {
    pub(crate) fn new() -> Palette {
        Palette {
            on: std::env::var_os("NO_COLOR").is_none(),
        }
    }

    pub(crate) fn paint(&self, code: &str, text: &str) -> String {
        if self.on && !code.is_empty() {
            format!("{code}{text}{RESET}")
        } else {
            text.to_string()
        }
    }
}
