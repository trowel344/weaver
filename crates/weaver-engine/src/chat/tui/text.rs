#![allow(unused_imports)]
use super::*;

pub(crate) fn width(text: &str) -> usize {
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

pub(crate) fn is_regional(c: u32) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&c)
}

/// Terminal cells used by one character. A layout cannot use `chars().count()`
/// here: an emoji or CJK glyph occupies two cells, while combining marks and
/// joiners occupy none. Counting cells is what keeps a painted row from
/// wrapping and shifting every row below it.
pub(crate) fn char_width(ch: char) -> usize {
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

pub(crate) fn is_zero_width(c: u32) -> bool {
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

pub(crate) fn is_wide(c: u32) -> bool {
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

pub(crate) fn fit(text: &str, max: usize) -> String {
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

pub(crate) fn short_path(path: &Path, max: usize) -> String {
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

pub(crate) fn human_bytes(n: u64) -> String {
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

pub(crate) fn wrap(text: &str, max: usize) -> Vec<String> {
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

/// Cut `line` into rows of at most `max` cells, keeping every character.
pub(crate) fn hard_break(line: &str, max: usize) -> Vec<String> {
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
pub(crate) fn step_doubling(value: usize, direction: i32, lo: usize, hi: usize) -> usize {
    let v = if direction > 0 {
        value.saturating_mul(2)
    } else if direction < 0 {
        value / 2
    } else {
        value
    };
    v.clamp(lo, hi)
}

pub(crate) fn wrap_words(text: &str, max: usize) -> Vec<String> {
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

pub(crate) fn break_word(word: &str, max: usize) -> Vec<String> {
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

/// The composer's lines: `(start, end)` char ranges of `input`, wrapped at
/// word boundaries to `max` cells (a word longer than a line is broken). The
/// cursor block needs a cell too, so a last line that is exactly full gets an
/// empty line after it for the cursor to sit on.
pub(crate) fn wrap_input(input: &[char], max: usize) -> Vec<(usize, usize)> {
    let max = max.max(2);
    let mut lines = Vec::new();
    let mut start = 0;
    while start < input.len() {
        let mut used = 0;
        let mut end = start;
        let mut last_space = None;
        while end < input.len() {
            let w = char_width(input[end]);
            if used + w > max {
                break;
            }
            if input[end] == ' ' {
                last_space = Some(end);
            }
            used += w;
            end += 1;
        }
        if end < input.len() {
            // Break after the last space on the line, if there is one.
            if let Some(sp) = last_space.filter(|&sp| sp > start) {
                end = sp + 1;
            }
        }
        lines.push((start, end));
        start = end;
    }
    let full = lines.last().map(|&(s, e)| input[s..e].iter().map(|&c| char_width(c)).sum::<usize>() >= max);
    if lines.is_empty() || full == Some(true) {
        lines.push((input.len(), input.len()));
    }
    lines
}
