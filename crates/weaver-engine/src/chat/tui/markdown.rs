#![allow(unused_imports)]
use super::*;

/// How long a row takes to reach full brightness after it first appears.
pub(crate) const FADE: Duration = Duration::from_millis(240);

/// Blend a row's foreground toward the backdrop. Palette styles are fixed
/// truecolor sequences; anything else (reverse video, a terminal default) is
/// returned unchanged, so the fade can never make text disappear.
pub(crate) fn fade_style(style: &str, t: f32) -> String {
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
        mix(r, BACKDROP_RGB.0 as f32),
        mix(g, BACKDROP_RGB.1 as f32),
        mix(b, BACKDROP_RGB.2 as f32)
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Base,
    Code,
    Bold,
    Italic,
    Link,
    Url,
}

/// The markdown block a wrapped row came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Md {
    Prose,
    Code,
    Heading,
    Quote,
    Rule,
}

/// Colour, and whether inline spans apply, for each block kind.
pub(crate) fn md_ink(md: Md, base: &'static str) -> (&'static str, bool) {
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
pub(crate) fn inline_runs(line: &str) -> Vec<(String, Kind)> {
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
pub(crate) fn span_at(rest: &str) -> Option<(&str, usize, Kind)> {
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
pub(crate) fn link_at(rest: &str) -> Option<(&str, &str, usize)> {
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

#[cfg(test)]
pub(crate) fn wrap_chat(text: &str, max: usize) -> Vec<String> {
    wrap_md(text, max).into_iter().map(|(line, _)| line).collect()
}

/// Wrap markdown into rows, tagging each with the block it came from. Fence
/// lines are markup and dropped; their contents are kept verbatim. Inline spans
/// are split later, per row, by [`inline_runs`].
#[cfg(test)]
pub(crate) fn wrap_md(text: &str, max: usize) -> Vec<(String, Md)> {
    wrap_md_rows(text, max).into_iter().map(|(line, md, _)| (line, md)).collect()
}

/// [`wrap_md`], also marking each row that only continues the one above it
/// (a wrapped paragraph or a cut code line), so a copy can join them back.
pub(crate) fn wrap_md_rows(text: &str, max: usize) -> Vec<(String, Md, bool)> {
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
            out.extend(hard_break(line.trim_end(), max).into_iter().enumerate().map(|(i, row)| (row, Md::Code, i > 0)));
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
            out.push(("─".repeat(max), Md::Rule, false));
            continue;
        }
        let head = line.trim_start();
        // `### Heading`: the hashes are markup; the row is set bold.
        let hashes = head.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) && head[hashes..].starts_with(' ') {
            for (i, piece) in wrap_words(head[hashes..].trim_start(), max).into_iter().enumerate() {
                out.push((piece, Md::Heading, i > 0));
            }
            continue;
        }
        // `> quoted` keeps its own gutter and loses the marker.
        if let Some(rest) = head.strip_prefix('>') {
            let rest = rest.strip_prefix(' ').unwrap_or(rest);
            for (i, piece) in wrap_words(rest, max.saturating_sub(2)).into_iter().enumerate() {
                out.push((format!("▏ {piece}"), Md::Quote, i > 0));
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
                out.push((format!("{lead}{piece}"), Md::Prose, i > 0));
            }
            continue;
        }
        // Prose: keep the line's indent (nested lists) on every wrapped row.
        let pieces = wrap_words(line, max.saturating_sub(indent));
        if pieces.is_empty() {
            out.push((String::new(), Md::Prose, false));
        } else {
            out.extend(pieces.into_iter().enumerate().map(|(i, p)| (format!("{pad}{p}"), Md::Prose, i > 0)));
        }
    }
    if out.is_empty() {
        out.push((String::new(), Md::Prose, false));
    }
    out
}
