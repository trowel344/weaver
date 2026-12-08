#![allow(unused_imports)]
use super::*;

#[derive(Clone)]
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

#[derive(Clone)]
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
    /// Drawn on a raised bubble this many cells wide (the user's turns).
    pub(crate) bubble: Option<usize>,
    /// A bubble's soft edge: `▄` above it or `▀` below it, this wide.
    pub(crate) cap: Option<(&'static str, usize)>,
    /// The animated "waiting for the first token" row.
    pub(crate) waiting: bool,
}

impl ChatLine {
    pub(crate) fn plain(text: impl Into<String>, style: &'static str) -> ChatLine {
        ChatLine { lead: None, text: text.into(), style, rich: false, bubble: None, cap: None, waiting: false }
    }

    pub(crate) fn rich(text: impl Into<String>, style: &'static str) -> ChatLine {
        ChatLine { lead: None, text: text.into(), style, rich: true, bubble: None, cap: None, waiting: false }
    }

    pub(crate) fn marked(
        glyph: &'static str,
        glyph_style: &'static str,
        text: impl Into<String>,
        style: &'static str,
    ) -> ChatLine {
        ChatLine { lead: Some((glyph, glyph_style)), text: text.into(), style, rich: false, bubble: None, cap: None, waiting: false }
    }

    pub(crate) fn edge(glyph: &'static str, w: usize) -> ChatLine {
        ChatLine { cap: Some((glyph, w)), ..ChatLine::plain("", TEXT) }
    }

    pub(crate) fn waiting() -> ChatLine {
        ChatLine { waiting: true, ..ChatLine::plain("", TEXT) }
    }

    /// A marked row that still gets inline `code` / **bold** runs.
    pub(crate) fn marked_rich(
        glyph: &'static str,
        glyph_style: &'static str,
        text: impl Into<String>,
        style: &'static str,
    ) -> ChatLine {
        ChatLine { lead: Some((glyph, glyph_style)), text: text.into(), style, rich: true, bubble: None, cap: None, waiting: false }
    }
}

#[derive(Clone)]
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
    /// The last reply's numbers, for the header and the status line:
    /// `(tok/s, context, expert reads served by card, RAM, SSD)`.
    pub(crate) last: Option<(f64, usize, [u64; 3])>,
}

#[derive(Clone, Copy)]
pub(crate) struct ChatLayout {
    /// The conversation window: the same floating pane as the setup screen.
    pub(crate) win: Rect,
    /// How wide the text column inside it wraps.
    pub(crate) page_w: usize,
    pub(crate) chat_y: usize,
    pub(crate) chat_h: usize,
    /// The composer's last row (it grows upward from here), and its height.
    pub(crate) input_y: usize,
    pub(crate) composer_rows: usize,
    /// Keys and the last turn's numbers, under the window on the backdrop.
    pub(crate) footer_y: usize,
}

/// The composer grows upward with what is typed, up to this many lines.
pub(crate) const COMPOSER_MAX: usize = 8;

pub(crate) fn chat_layout(w: usize, h: usize) -> ChatLayout {
    chat_layout_with(w, h, 1)
}

/// Text cells per composer line: the column less the arrow and the hint.
pub(crate) fn composer_text_w(page_w: usize) -> usize {
    page_w.saturating_sub(14).max(4)
}

/// The layout with a composer `rows` lines tall: it grows upward, and the
/// conversation above gives up the room.
pub(crate) fn chat_layout_with(w: usize, h: usize, rows: usize) -> ChatLayout {
    // A reading column, not the whole terminal: lines stay comfortable to
    // read and the backdrop stays visible around the window.
    let win_w = w.saturating_sub(8).min(CHAT_W);
    let win_x = w.saturating_sub(win_w) / 2;
    let footer_y = h.saturating_sub(2);
    // Header on row 1, a cap row above and below the window, then the footer.
    let win = Rect {
        x: win_x,
        y: 3,
        w: win_w,
        h: footer_y.saturating_sub(1).saturating_sub(3),
    };
    // The composer bubble: a cap row, the input row, a cap row, then the
    // window's own last row.
    let input_y = win.last_row().saturating_sub(2);
    let chat_y = win.y + 1;
    let rows = rows.clamp(1, COMPOSER_MAX);
    let top = input_y.saturating_sub(rows - 1);
    ChatLayout {
        win,
        page_w: win_w.saturating_sub(6),
        chat_y,
        chat_h: top.saturating_sub(2).saturating_sub(chat_y),
        composer_rows: rows,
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
            last: None,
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
            let wait = if motion::enabled() {
                TICK
            } else {
                Duration::from_millis(120)
            };
            let Some(key) = input.read_key(Some(wait)) else {
                let now = Terminal::size();
                if now != size {
                    size = now;
                    chat.render(&meta, size.0, size.1, None)?;
                } else if chat.fading() || motion::enabled() {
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

        // The screen is painted by its own thread at a steady rate while the
        // model runs, so the spinner, the clock and the backdrop move with
        // time, not with tokens: a slow model or a long prefill no longer
        // freezes them. The model stays on this thread (the CUDA layer is
        // single-caller); the token callback only appends to the shared text.
        struct Live {
            chat: Chat,
            reasoning: String,
            answer: String,
            done: bool,
        }
        let live = std::sync::Mutex::new(Live {
            chat: self.clone(),
            reasoning: String::new(),
            answer: String::new(),
            done: false,
        });
        let cancel = session.cancel.clone();
        let result = std::thread::scope(|scope| {
            let painter = scope.spawn(|| loop {
                let frame = {
                    let mut l = live.lock().unwrap_or_else(|e| e.into_inner());
                    if l.done {
                        break;
                    }
                    let (w, h) = Terminal::size();
                    let Live { chat, reasoning, answer, .. } = &mut *l;
                    chat.draw(meta, w, h, Some((reasoning.as_str(), answer.as_str())))
                };
                if let Ok(canvas) = frame {
                    let _ = canvas.render();
                }
                std::thread::sleep(Duration::from_millis(33));
            });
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
                let mut l = live.lock().unwrap_or_else(|e| e.into_inner());
                match kind {
                    StreamKind::Thinking => l.reasoning.push_str(chunk),
                    StreamKind::Answer => l.answer.push_str(chunk),
                }
            };
            let result = session.turn_impl(&text, &mut sink);
            live.lock().unwrap_or_else(|e| e.into_inner()).done = true;
            let _ = painter.join();
            result
        });
        let live = live.into_inner().unwrap_or_else(|e| e.into_inner());
        // Rows keep the age the painter gave them, so nothing fades in twice.
        self.fade = live.chat.fade;
        let (reasoning, answer) = (live.reasoning, live.answer);
        self.streaming = false;
        self.streaming_since = None;

        let reasoning = reasoning.trim().to_string();
        let _ = (w, h);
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
                let s = report.stats;
                self.last = Some((report.tok_per_s, report.context, [s.hits, s.ram_hits, s.misses]));
                record_current_run(report.tok_per_s, report.context);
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
        let layout = chat_layout_with(w, h, self.composer_rows(w, h));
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

            match message.role {
                // The user's turn is a raised bubble with soft edges, the
                // same shape as the windows: you can see at a glance who
                // spoke, with no labels.
                ChatRole::User => {
                    let rows = wrap_md(&message.text, width.saturating_sub(6));
                    let bw = rows.iter().map(|(l, _)| super::width(l)).max().unwrap_or(0) + 5;
                    let bw = bw.min(width);
                    out.push(ChatLine::edge("▄", bw));
                    for (line, md) in rows {
                        let (style, rich) = md_ink(md, TEXT_BOLD);
                        let mut row = if rich {
                            ChatLine::marked_rich("▎  ", ACCENT_BOLD, line, style)
                        } else {
                            ChatLine::marked("▎  ", ACCENT_BOLD, line, style)
                        };
                        row.bubble = Some(bw);
                        out.push(row);
                    }
                    out.push(ChatLine::edge("▀", bw));
                }
                ChatRole::Assistant => {
                    self.push_reasoning(&mut out, message.thinking.as_deref(), width, false);
                    for (line, md) in wrap_md(&message.text, width) {
                        let (style, rich) = md_ink(md, TEXT);
                        out.push(if rich {
                            ChatLine::rich(line, style)
                        } else {
                            ChatLine::plain(line, style)
                        });
                    }
                    // The turn's numbers sit quietly under the reply they belong to.
                    if let Some(detail) = &message.detail {
                        out.push(ChatLine::plain(fit(detail, width), FAINT));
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
            self.push_reasoning(&mut out, (!thinking.is_empty()).then_some(thinking), width, answer.is_empty());
            if answer.is_empty() {
                if thinking.is_empty() || !self.show_thinking {
                    out.push(ChatLine::waiting());
                }
            } else {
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

    /// How many lines the composer needs for what is typed, at width `w`.
    pub(crate) fn composer_rows(&self, w: usize, h: usize) -> usize {
        if self.streaming || self.input.is_empty() {
            return 1;
        }
        let page_w = chat_layout(w, h).page_w;
        wrap_input(&self.input, composer_text_w(page_w)).len().min(COMPOSER_MAX)
    }

    /// A reply's reasoning: one quiet line when folded, or the text in a faint
    /// gutter when `ctrl-t` has opened it. `live` marks reasoning still being
    /// written, which reads "reasoning…" rather than giving a final count.
    pub(crate) fn push_reasoning(&self, out: &mut Vec<ChatLine>, thinking: Option<&str>, width: usize, live: bool) {
        let Some(thinking) = thinking else { return };
        let thinking = thinking.trim_start_matches(['\n', '\r']);
        if self.show_thinking {
            out.push(ChatLine::marked("▾ ", FAINT, "reasoning", FAINT));
            for line in wrap_chat(thinking, width.saturating_sub(2)) {
                out.push(ChatLine::marked("▏ ", FAINT, line, GRAY));
            }
        } else {
            let what = if live {
                "reasoning…".to_string()
            } else {
                format!("reasoning · {} chars", with_commas(thinking.chars().count()))
            };
            out.push(ChatLine::marked("▸ ", FAINT, format!("{what}  ·  ctrl-t"), FAINT));
        }
        out.push(ChatLine::plain("", TEXT));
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
        if pal.on {
            // The conversation sits on clean black: the dots keep to the
            // margins outside the reading column.
            let col = chat_layout(w, h).win;
            let mut field = Field::new(w, h);
            field.quiet = Some((col.x.saturating_sub(2), 0, col.x + col.w + 2, h));
            c = c.with_field(field);
        }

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

        let layout = chat_layout_with(w, h, self.composer_rows(w, h));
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

        // Header: the same line as the setup screen. `weaver` and the model on
        // the left, context and build on the right, over the window's edges.
        let version = format!("v{}", env!("CARGO_PKG_VERSION"));
        let scroll_chip = if scroll > 0 { format!("↑{scroll}  ·  ") } else { String::new() };
        let ctx = match self.last.map(|l| l.1) {
            Some(used) => format!("ctx {} / {}", with_commas(used), with_commas(meta.ctx)),
            None => format!("ctx {}", with_commas(meta.ctx)),
        };
        let tail = format!("{scroll_chip}{ctx}  ·  {version}");
        let win = layout.win;
        let text_x = win.x + 4;
        {
            let end = text_x + layout.page_w;
            let name_max = win.w.saturating_sub(width(&tail) + 14).max(1);
            let mut row = PaneRow::at(&mut c, 1, text_x, BACKDROP);
            row.t(ACCENT_BOLD, "weaver");
            row.t(FAINT, "   ");
            row.t(GRAY, &fit(&meta.name, name_max));
            let x = end.saturating_sub(width(&tail));
            row.pad(x);
            row.t(FAINT, &tail);
        }

        let raised_fg = motion::fg(RAISED_RGB);
        let t = motion::clock();
        let visible_rows = end - start;
        for (i, line) in lines[start..end].iter().enumerate() {
            let y = layout.chat_y + i;
            if y >= layout.chat_y + layout.chat_h {
                break;
            }
            if line.text.is_empty() && line.lead.is_none() && line.cap.is_none() && !line.waiting {
                continue;
            }
            let age = now.saturating_duration_since(self.fade[start + i]);
            let alpha = (age.as_secs_f32() / FADE.as_secs_f32()).clamp(0.0, 1.0);
            let last = i + 1 == visible_rows && scroll == 0;
            chat_row(&mut c, text_x, y, |row| {
                if let Some((glyph, w)) = line.cap {
                    row.t(&raised_fg, &glyph.repeat(w));
                    return;
                }
                if line.waiting {
                    // Three dots, lit in turn: the model is working.
                    for k in 0..3 {
                        let lv = ((t * 5.0 - k as f64 * 0.9).sin() * 0.5 + 0.5).powi(2);
                        row.t(&motion::fg(mix((58, 60, 66), (236, 238, 241), lv)), "●");
                        row.t(FAINT, "  ");
                    }
                    return;
                }
                if line.bubble.is_some() {
                    row.set_bg(&motion::bg(RAISED_RGB));
                }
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
                if let Some(bw) = line.bubble {
                    row.pad(text_x + bw);
                    row.set_bg(BACKDROP);
                }
                // The answer being written ends in a softly breathing cursor.
                if last && self.streaming && line.lead.is_none() && line.bubble.is_none() {
                    let lv = (t * 3.2).sin() * 0.5 + 0.5;
                    row.t(&motion::fg(mix((70, 72, 78), (236, 238, 241), lv)), " ▍");
                }
            });
        }

        // An empty conversation: a quiet welcome in the middle of the window.
        if self.messages.is_empty() && !self.streaming {
            let mid = layout.chat_y + layout.chat_h / 2;
            let col = layout.page_w;
            for (dy, text, ink) in [
                (0usize, meta.name.as_str(), TEXT_BOLD),
                (2, "Ask anything.  /help for commands.", FAINT),
            ] {
                let text = fit(text, col);
                let x = text_x + col.saturating_sub(super::width(&text)) / 2;
                chat_row(&mut c, text_x, mid.saturating_sub(1) + dy, |row| {
                    row.pad(x);
                    row.t(ink, &text);
                });
            }
        }

        // Composer: a raised row at the foot of the window. A key press lifts
        // it for a moment, so typing has a feel to it.
        let spin = SPIN[(self
            .streaming_since
            .map(|t| t.elapsed().as_millis() / 90)
            .unwrap_or(0) as usize)
            % SPIN.len()];
        let lift_rgb = RAISED_RGB;
        let lift = motion::bg(lift_rgb);
        let bar_w = layout.page_w;
        let rows = layout.composer_rows;
        let top = layout.input_y + 1 - rows;
        for (y, glyph) in [(top - 1, "▄"), (layout.input_y + 1, "▀")] {
            chat_row(&mut c, text_x, y, |row| {
                row.t(&motion::fg(lift_rgb), &glyph.repeat(bar_w));
            });
        }
        // What is typed wraps to the box, which grows upward line by line;
        // past COMPOSER_MAX lines it scrolls to keep the cursor in view.
        let wrapped = wrap_input(&self.input, composer_text_w(bar_w));
        let cur_line = wrapped
            .iter()
            .rposition(|&(s, _)| s <= self.cursor)
            .unwrap_or(0);
        let first = (cur_line + 1).saturating_sub(rows).min(wrapped.len().saturating_sub(rows));
        let hint = if self.streaming { "esc stop" } else { "↵ send" };
        for k in 0..rows {
            let y = top + k;
            chat_row(&mut c, text_x, y, |row| {
                row.set_bg(&lift);
                row.t(ACCENT_BOLD, if k == 0 { " ❯ " } else { "   " });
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
                } else if let Some(&(s, e)) = wrapped.get(first + k) {
                    let text: String = self.input[s..e].iter().collect();
                    if first + k == cur_line {
                        let at = self.cursor.clamp(s, e);
                        let before: String = self.input[s..at].iter().collect();
                        row.t(TEXT, &before);
                        if at < e {
                            row.t(CURSOR, &self.input[at].to_string());
                            let after: String = self.input[at + 1..e].iter().collect();
                            row.t(TEXT, &after);
                        } else {
                            row.t(CURSOR, " ");
                        }
                    } else {
                        row.t(TEXT, &text);
                    }
                }
                if k == 0 {
                    let hx = (text_x + bar_w).saturating_sub(super::width(hint) + 1);
                    if hx > row.width() + 1 {
                        row.pad(hx);
                        row.t(FAINT, hint);
                    }
                }
                row.pad(text_x + bar_w);
                row.set_bg(BACKDROP);
            });
        }

        // Footer: the keys, under the window. Each turn's numbers now sit
        // under its own reply.
        let hint = if self.streaming {
            "generating  ·  esc or ctrl-c stops"
        } else if meta.thinking {
            "↑↓ scroll  ·  ctrl-t reasoning  ·  /help  ·  ctrl-c quit"
        } else {
            "↑↓ scroll  ·  /help  ·  ctrl-c quit"
        };
        {
            let mut row = PaneRow::at(&mut c, layout.footer_y, text_x, BACKDROP);
            row.t(FAINT, &fit(hint, win.w));
            // On the right, where the last reply's experts came from: the
            // engine's tiers, as shares of the reads it made.
            if let (false, Some((tps, _, [card, ram, ssd]))) = (self.streaming, self.last) {
                let total = (card + ram + ssd).max(1) as f64;
                let pct = |n: u64| format!("{:.0}%", n as f64 * 100.0 / total);
                let mut segs: Vec<(&str, String)> = vec![(TEXT, format!("{tps:.1}")), (FAINT, " tok/s".into())];
                if card + ram + ssd > 0 {
                    for (label, n) in [("card", card), ("RAM", ram), ("SSD", ssd)] {
                        segs.push((FAINT, format!("    {label} ")));
                        segs.push((GRAY, pct(n)));
                    }
                }
                let wtot: usize = segs.iter().map(|s| width(&s.1)).sum();
                let x = (text_x + layout.page_w).saturating_sub(wtot);
                if x > row.width() + 3 {
                    row.pad(x);
                    for (ink, t) in &segs {
                        row.t(ink, t);
                    }
                }
            }
        }

        Ok(c)
    }
}

/// One row of the conversation, drawn straight onto the backdrop from the
/// text column: no window, no edges, just the text on black.
fn chat_row<F>(c: &mut Canvas, x: usize, y: usize, f: F)
where
    F: FnOnce(&mut PaneRow),
{
    if y >= c.h {
        return;
    }
    let mut row = PaneRow::at(c, y, x, BACKDROP);
    f(&mut row);
}
