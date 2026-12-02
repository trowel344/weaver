#![allow(unused_imports)]
use super::*;

pub(crate) const RESET: &str = "\x1b[0m";

// Monochrome, to match the project's card: a graphite near-black backdrop,
// slightly lifted windows, and text that runs from white to silver. Emphasis is
// brightness and weight, never hue; the only colour is a muted red for errors.
// Truecolor throughout; a terminal without it falls back to its default
// foreground, which leaves the layout readable.
pub(crate) const BACKDROP_RGB: Rgb = (10, 10, 12);
pub(crate) const PANEL_RGB: Rgb = (17, 18, 20);
pub(crate) const PANEL_SOFT_RGB: Rgb = (14, 15, 17);
pub(crate) const RAISED_RGB: Rgb = (30, 31, 35);
pub(crate) const BACKDROP: &str = "\x1b[48;2;10;10;12m";
pub(crate) const PANEL: &str = "\x1b[48;2;17;18;20m";
pub(crate) const PANEL_SOFT: &str = "\x1b[48;2;14;15;17m";
pub(crate) const BORDER: &str = "\x1b[38;2;44;46;50m";
pub(crate) const BORDER_LIT: &str = "\x1b[38;2;84;87;94m";
pub(crate) const ACCENT: &str = "\x1b[38;2;206;209;214m";
pub(crate) const ACCENT_BOLD: &str = "\x1b[1m\x1b[38;2;244;245;247m";
pub(crate) const TEAL: &str = "\x1b[38;2;176;180;186m";
pub(crate) const GREEN: &str = "\x1b[38;2;196;199;204m";
pub(crate) const RED: &str = "\x1b[38;2;204;128;120m";
pub(crate) const GRAY: &str = "\x1b[38;2;150;154;160m";
pub(crate) const FAINT: &str = "\x1b[38;2;92;95;102m";
pub(crate) const TEXT: &str = "\x1b[38;2;226;228;232m";
pub(crate) const TEXT_BOLD: &str = "\x1b[1m\x1b[38;2;244;245;247m";
/// Section labels: bold and dim, so headings separate blocks of content by
/// weight alone.
pub(crate) const LABEL: &str = "\x1b[1m\x1b[38;2;110;113;120m";
/// Code and table rows: a lighter silver, set apart from prose by tone alone.
pub(crate) const CODE: &str = "\x1b[38;2;188;192;198m";
/// Emphasis: italic in the prose colour, so it never outshines the text.
pub(crate) const ITALIC: &str = "\x1b[3m\x1b[38;2;226;228;232m";
/// A link's label: underlined white. The URL follows it in [`FAINT`].
pub(crate) const LINK: &str = "\x1b[4m\x1b[38;2;236;237;240m";
pub(crate) const CURSOR: &str = "\x1b[7m";

pub(crate) type Rgb = (u8, u8, u8);

// Panes have no box borders. The left side is two cells: a half block that
// fades into the backdrop and a full block that stays lit on the inside, so
// the edge reads `▌█`. The right side is left open. The rail fades from a
// bright silver head through graphite to a shade above the backdrop, and it
// catches the backdrop's drifting light as it passes (see `motion`).
pub(crate) type Ink = (Rgb, Rgb);
pub(crate) const RAIL_TOP: Ink = ((96, 99, 106), (214, 216, 220));
pub(crate) const RAIL_MID: Ink = ((58, 60, 65), (122, 125, 131));
pub(crate) const RAIL_END: Ink = ((22, 23, 26), (40, 41, 45));

pub(crate) const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub(crate) const MIN_COLS: usize = 72;
pub(crate) const MIN_ROWS: usize = 22;
/// The conversation window's width: a reading column with room around it.
pub(crate) const CHAT_W: usize = 100;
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
