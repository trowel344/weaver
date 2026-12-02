#![allow(unused_imports)]
use super::*;

pub(crate) struct ChatMeta {
    pub(crate) name: String,
    pub(crate) ctx: usize,
    pub(crate) thinking: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChatRole {
    User,
    Assistant,
    Notice,
    Error,
}

pub(crate) struct ChatMessage {
    pub(crate) role: ChatRole,
    pub(crate) text: String,
    pub(crate) thinking: Option<String>,
    pub(crate) detail: Option<String>,
}

pub(crate) struct ChatLine {
    /// A marker drawn before the text in its own style: `❯` for the user's
    /// turn, `▏` down the side of the model's reasoning.
    pub(crate) lead: Option<(&'static str, &'static str)>,
    pub(crate) text: String,
    pub(crate) style: &'static str,
    /// Prose gets inline `code` and **bold** runs; code rows stay literal.
    pub(crate) rich: bool,
}

impl ChatLine {
    pub(crate) fn plain(text: impl Into<String>, style: &'static str) -> ChatLine {
        ChatLine { lead: None, text: text.into(), style, rich: false }
    }

    pub(crate) fn rich(text: impl Into<String>, style: &'static str) -> ChatLine {
        ChatLine { lead: None, text: text.into(), style, rich: true }
    }

    pub(crate) fn marked(
        glyph: &'static str,
        glyph_style: &'static str,
        text: impl Into<String>,
        style: &'static str,
    ) -> ChatLine {
        ChatLine { lead: Some((glyph, glyph_style)), text: text.into(), style, rich: false }
    }

    /// A marked row that still gets inline `code` / **bold** runs.
    pub(crate) fn marked_rich(
        glyph: &'static str,
        glyph_style: &'static str,
        text: impl Into<String>,
        style: &'static str,
    ) -> ChatLine {
        ChatLine { lead: Some((glyph, glyph_style)), text: text.into(), style, rich: true }
    }
}

pub(crate) struct Chat {
    pub(crate) input: Vec<char>,
    pub(crate) cursor: usize,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) scroll: usize,
    pub(crate) streaming: bool,
    pub(crate) show_thinking: bool,
    /// When generation started, for the spinner and elapsed clock.
    pub(crate) streaming_since: Option<Instant>,
    /// When each transcript row first appeared, for the fade-in.
    pub(crate) fade: Vec<Instant>,
}

#[derive(Clone, Copy)]
pub(crate) struct ChatLayout {
    pub(crate) page_w: usize,
    pub(crate) x: usize,
    /// The composer bar is docked to the terminal, so it spans every cell
    /// even when the conversation column is held to a readable width.
    pub(crate) bar_w: usize,
    pub(crate) chat_y: usize,
    pub(crate) chat_h: usize,
    pub(crate) input_gap_y: usize,
    pub(crate) input_y: usize,
    pub(crate) footer_y: usize,
}

pub(crate) fn chat_layout(w: usize, h: usize) -> ChatLayout {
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
    pub(crate) fn new() -> Chat {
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

    pub(crate) fn run(session: &mut Session, input: &mut Input) -> Result<(), String> {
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

    pub(crate) fn take_input(&mut self) -> String {
        let text: String = self.input.iter().collect();
        self.input.clear();
        self.cursor = 0;
        text.trim().to_string()
    }

    pub(crate) fn notice(&mut self, text: &str, error: bool) {
        self.messages.push(ChatMessage {
            role: if error { ChatRole::Error } else { ChatRole::Notice },
            text: text.to_string(),
            thinking: None,
            detail: None,
        });
        self.scroll = 0;
    }

    pub(crate) fn send(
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
    pub(crate) fn fading(&self) -> bool {
        let now = Instant::now();
        self.fade
            .iter()
            .any(|t| now.saturating_duration_since(*t) < FADE)
    }

    pub(crate) fn clamp_scroll(&mut self, w: usize, h: usize) {
        if w < MIN_COLS || h < MIN_ROWS {
            return;
        }
        let layout = chat_layout(w, h);
        let lines = self.transcript(layout.page_w, None).len();
        self.scroll = self.scroll.min(lines.saturating_sub(layout.chat_h));
    }

    pub(crate) fn transcript(&self, width: usize, stream: Option<(&str, &str)>) -> Vec<ChatLine> {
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

    pub(crate) fn render(
        &mut self,
        meta: &ChatMeta,
        w: usize,
        h: usize,
        stream: Option<(&str, &str)>,
    ) -> Result<(), String> {
        self.draw(meta, w, h, stream)?.render()
    }

    /// The frame the next [`render`](Self::render) would paint.
    pub(crate) fn draw(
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
