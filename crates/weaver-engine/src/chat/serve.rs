//! `weaver serve`: an OpenAI-compatible HTTP endpoint for agent harnesses.
//!
//! ```text
//! weaver serve --model target/hf/Qwen2.5-0.5B --port 8080
//! ```
//!
//! The wire format is the Chat Completions API, which is what opencode, pi and
//! most "OpenAI-compatible" clients speak: `GET /v1/models`, `POST
//! /v1/chat/completions`, `stream: true` for SSE. Tool calls are rendered into
//! the prompt in Qwen's ChatML form (`<tools>` block in the system turn,
//! `<tool_call>` blocks in the answer) and parsed back into `tool_calls`, which
//! is the shape the harnesses expect.
//!
//! Everything here is std-only: a small HTTP/1.1 server, one connection at a
//! time, `Connection: close` on every response. The point is a local endpoint
//! for a single agent, not a gateway, so requests queue behind the model rather
//! than interleaving on it.
//!
//! The KV cache is parked between requests, so an agent that resends the whole
//! conversation every turn only prefills what it appended.
//!
//! Reasoning is streamed, not dropped: a ` thinking` block (or Inkling's thinking
//! part) arrives as `reasoning_content` deltas, and a non-streaming reply carries
//! `reasoning_content` next to `content`. `WEAVER_INK_EFFORT` (default 0) sets
//! the effort level the Inkling template asks for.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use weaver_model::json::Json;

use super::{whole_chars, Session};
use crate::attn::KvWidth;
use crate::budget::KvGeometry;
use crate::expert::PagingStats;
use crate::gen::{resume_prefix, sample, GenConfig, Rng};

/// Both limits exist so a harness cannot wedge the server: an idle connection
/// must not block the accept loop, and a body larger than any real conversation
/// is a mistake worth reporting rather than buffering.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 32 * 1024 * 1024;

/// Conversations kept per model: the agent's main thread plus a couple of
/// side requests. Each costs host RAM in proportion to its length (~10 KB a
/// token for the 35B at 8-bit, plus its recurrent state).
const PARKED_MAX: usize = 8;

/// A conversation's cache between requests, with the point a mismatched reply
/// can still resume from: the end of its prompt, and the recurrent state there.
pub(super) struct Parked {
    cache: crate::attn::KvCache,
    /// Prompt plus every generated token the cache covers.
    ctx: Vec<u32>,
    /// Length of the prompt part of `ctx`.
    prompt_len: usize,
    /// Recurrent-layer state at `prompt_len` (see `Model::recurrent_snapshot`).
    snap: Vec<(Vec<f32>, Vec<f32>)>,
    /// End of the system turn (tools + system prompt), and the state there: a
    /// new conversation from the same harness shares exactly this prefix, so
    /// it resumes here instead of re-reading 5-11k tokens of instructions.
    sys_len: usize,
    sys_snap: Vec<(Vec<f32>, Vec<f32>)>,
}

/// Where the leading system turn ends in `ids` (just past its `<|im_end|>\n`),
/// or 0 when the prompt does not open with one.
fn system_end(sess: &Session, ids: &[u32]) -> usize {
    let (Some(start), Some(end)) = (sess.tk.special_id("<|im_start|>"), sess.tk.special_id("<|im_end|>")) else {
        return 0;
    };
    if ids.first() != Some(&start) || !String::from_utf8_lossy(&sess.tk.decode_bytes(&ids[1..ids.len().min(3)])).starts_with("system") {
        return 0;
    }
    let nl = sess.tk.encode("\n");
    match ids.iter().position(|&t| t == end) {
        Some(i) if nl.len() == 1 && ids.get(i + 1) == Some(&nl[0]) => i + 2,
        _ => 0,
    }
}
const CALL_OPEN: &str = "\u{3c}tool_call\u{3e}";
const CALL_CLOSE: &str = "\u{3c}/tool_call\u{3e}";
const FUNC_OPEN: &str = "\u{3c}function=";
const FUNC_CLOSE: &str = "\u{3c}/function\u{3e}";
const THINK_OPEN: &str = "\u{3c}think\u{3e}";
const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

pub(crate) fn run(opts: super::Opts) -> Result<(), String> {
    let mut server = Server::new(opts)?;
    let (host, port) = (server.opts.host.clone(), server.opts.port);
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| format!("bind {host}:{port}: {e}"))?;
    let addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| format!("{host}:{port}"));

    eprintln!("weaver serve · {} models", server.slots.len());
    eprintln!("  chat in your browser:  http://{addr}/");
    eprintln!("  for apps (OpenAI API): http://{addr}/v1");
    eprintln!("  for apps (Ollama API): http://{addr}  (most expect Ollama's port: --port 11434)");
    for slot in &server.slots {
        eprintln!("  {:<28} {:>7} tokens", slot.id, slot.ctx);
    }
    eprintln!("  openai-compatible · one model resident at a time, swapped on request");

    // Load the default up front so the first request does not pay for it.
    // Prefer the model the last run served: an agent comes back to the same
    // one, and reloading it before the first request is what keeps that
    // request's time-to-first-token low after a restart.
    // A model named on the command line wins over the remembered one.
    let named = server.opts.model.is_some() || server.opts.dense.is_some();
    let saved = (!named)
        .then(|| std::fs::read_to_string(crate::locate::cache_root().join("serve-last-model")).ok())
        .flatten();
    let default = saved
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|id| server.pick(Some(id)))
        .unwrap_or_else(|| server.pick(None));
    eprintln!("warming {}…", server.slots[default].id);
    if let Err(e) = server.load(default) {
        eprintln!("  {}", e.lines().next().unwrap_or(&e));
    }

    let mut n: u64 = 0;
    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(e) => {
                eprintln!("weaver serve: accept: {e}");
                continue;
            }
        };
        n += 1;
        let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(600)));
        if let Err(e) = handle(&mut stream, &mut server, n) {
            // A harness that hangs up mid-stream is routine, not an error.
            if e.kind() != io::ErrorKind::BrokenPipe
                && e.kind() != io::ErrorKind::ConnectionReset
                && e.kind() != io::ErrorKind::UnexpectedEof
            {
                eprintln!("weaver serve: {e}");
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn handle(stream: &mut TcpStream, server: &mut Server, seq: u64) -> io::Result<()> {
    let req = match read_request(stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => {
            let _ = write_error(stream, 400, &e);
            return Ok(());
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") | ("GET", "/models") => {
            let body = model_list(server);
            write_json(stream, 200, &body)
        }
        ("GET", "/health") => write_json(stream, 200, "{\"status\":\"ok\"}"),
        // A chat page in the browser, for people who never open a terminal.
        ("GET", "/") | ("GET", "/index.html") => write_html(stream, include_str!("web.html")),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            completions(stream, server, &req.body, seq, Wire::OpenAi)
        }
        // Ollama's API, so apps written for Ollama (Open WebUI, Continue,
        // editor and notes plugins) work when pointed at weaver.
        ("POST", "/api/chat") => completions(stream, server, &req.body, seq, Wire::OllamaChat),
        ("POST", "/api/generate") => completions(stream, server, &req.body, seq, Wire::OllamaGenerate),
        ("GET", "/api/tags") => write_json(stream, 200, &ollama_tags(server)),
        ("GET", "/api/ps") => write_json(stream, 200, &ollama_ps(server)),
        ("GET", "/api/version") => {
            write_json(stream, 200, &format!("{{\"version\":{}}}", quote(env!("CARGO_PKG_VERSION"))))
        }
        ("POST", "/api/show") => ollama_show(stream, server, &req.body),
        ("POST", "/api/pull") | ("POST", "/api/push") | ("POST", "/api/create") | ("POST", "/api/copy")
        | ("DELETE", "/api/delete") => write_ollama_error(
            stream,
            501,
            "weaver manages models itself: `weaver pull <org/name>` downloads one, `weaver models` lists them",
        ),
        ("POST", "/api/embed") | ("POST", "/api/embeddings") => {
            write_ollama_error(stream, 501, "weaver does not compute embeddings")
        }
        ("OPTIONS", _) => write_json(stream, 200, "{}"),
        // A person who opens the API address (`/v1`, printed for apps) or a
        // mistyped one in a browser gets the chat page, not a JSON error.
        ("GET", "/favicon.ico") => write!(stream, "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n"),
        ("GET", p) if !p.starts_with("/api/") && !p.starts_with("/v1/") => {
            write_html(stream, include_str!("web.html"))
        }
        ("GET", _) | ("POST", _) | ("DELETE", _) => {
            write_error(stream, 404, "no such endpoint; try /v1/chat/completions or /api/chat")
        }
        _ => write_error(stream, 405, "method not allowed"),
    }
}

/// Read one request, honouring `Content-Length`. Returns `None` when the client
/// closed the connection without asking for anything.
fn read_request(stream: &mut TcpStream) -> Result<Option<Request>, String> {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 8192];

    let head_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER {
            return Err("request headers are too large".into());
        }
        let n = match stream.read(&mut chunk) {
            Ok(0) => {
                return if buf.is_empty() {
                    Ok(None)
                } else {
                    Err("connection closed mid-request".into())
                }
            }
            Ok(n) => n,
            Err(e) => return Err(format!("read: {e}")),
        };
        buf.extend_from_slice(&chunk[..n]);
    };

    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/");
    let path = path.split('?').next().unwrap_or("/").to_string();

    let mut length = 0usize;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            length = value.trim().parse().map_err(|_| "bad Content-Length")?;
        }
    }
    if length > MAX_BODY {
        return Err("request body is too large".into());
    }

    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < length {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("read body: {e}"))?;
        if n == 0 {
            return Err("connection closed mid-body".into());
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(length);

    Ok(Some(Request {
        method,
        path,
        body,
    }))
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn write_html(stream: &mut TcpStream, body: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    )?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\",\"code\":null}}}}",
        quote(message)
    );
    write_json(stream, status, &body)
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "OK",
    }
}

fn start_sse(stream: &mut TcpStream) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n"
    )?;
    stream.flush()
}

fn sse(stream: &mut TcpStream, data: &str) -> bool {
    write!(stream, "data: {data}\n\n").is_ok() && stream.flush().is_ok()
}

/// One SSE delta. `field` is `content` or `reasoning_content`.
fn sse_delta(stream: &mut TcpStream, meta: &str, field: &str, text: &str) -> bool {
    let chunk = format!(
        "{{{meta},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"{field}\":{}}},\"finish_reason\":null}}]}}",
        quote(text)
    );
    sse(stream, &chunk)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn model_list(server: &Server) -> String {
    let created = now_secs();
    let items: Vec<String> = server
        .slots
        .iter()
        .map(|s| {
            format!(
                "{{\"id\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":\"weaver\",\"context_length\":{},\"max_completion_tokens\":{}}}",
                quote(&s.id),
                s.ctx,
                (s.ctx / 4).min(8192)
            )
        })
        .collect();
    format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","))
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

/// One checkpoint the endpoint offers. `session` is `Some` only while it is the
/// resident one: the packed models are far larger than RAM, so exactly one is
/// loaded at a time and the rest cost nothing.
struct Slot {
    id: String,
    model: Option<std::path::PathBuf>,
    dense: Option<std::path::PathBuf>,
    experts: Option<std::path::PathBuf>,
    tokenizer: Option<std::path::PathBuf>,
    /// Near-max context: the checkpoint's own limit, lowered only if the KV
    /// cache cannot be made to fit at load time.
    ctx: usize,
    /// Vocabulary the checkpoint's embedding matrix has, used to find a
    /// compatible tokenizer when it does not ship one.
    vocab: usize,
    /// How this checkpoint's chat template writes tool calls.
    style: ToolStyle,
    session: Option<Session>,
}

struct Server {
    opts: super::Opts,
    slots: Vec<Slot>,
    resident: Option<usize>,
    /// Slots whose requests were redirected to the loaded model (logged once).
    redirect_noted: Vec<usize>,
    /// Whether the resident model was loaded for a request. The start-up
    /// warm-up only guesses (`pick(None)`, the 0.5B with no `--model`), so the
    /// first request may still replace it; stickiness starts after that. Pinned
    /// to the guess, a 9B request was answered by the 0.5B.
    chosen: bool,
}

impl Server {
    fn new(opts: super::Opts) -> Result<Server, String> {
        let mut slots: Vec<Slot> = Vec::new();
        for e in super::tui::discover(&opts) {
            if e.custom || e.path.as_os_str().is_empty() {
                continue;
            }
            // A GGUF or Ollama entry is listed before its import: its path is
            // a file, not a checkpoint, so a slot could only fail when the
            // first request loads it. It becomes servable after `weaver import`.
            if e.gguf {
                continue;
            }
            let (model, dense, experts) = match &e.packed {
                Some((d, x)) => (None, Some(d.clone()), Some(x.clone())),
                None => (Some(e.path.clone()), None, None),
            };
            let (near_max, vocab) = match &e.info {
                Ok(i) => (i.max_ctx.unwrap_or(4096), i.vocab),
                Err(_) => (4096, 0),
            };
            let near_max = near_max.clamp(1024, 262_144);
            let ctx = planned_ctx(slot_dir(&model, &dense), near_max, dense.is_some());
            // Packed checkpoints keep their weights in `<dir>/dense` but not
            // always a tokenizer; the parent is where the packing tool leaves
            // it when it is not beside the weights.
            let own = slot_dir(&model, &dense).map(|p| p.to_path_buf());
            let mut tokenizer = own
                .as_ref()
                .filter(|p| p.join("tokenizer.json").is_file())
                .cloned();
            if tokenizer.is_none() {
                if let Some(parent) = own.as_ref().and_then(|p| p.parent()) {
                    if parent.join("tokenizer.json").is_file() {
                        tokenizer = Some(parent.to_path_buf());
                    }
                }
            }
            let mut id = e.name.clone();
            let mut k = 2;
            while slots.iter().any(|s| s.id == id) {
                id = format!("{} ({k})", e.name);
                k += 1;
            }
            slots.push(Slot {
                id,
                model,
                dense,
                experts,
                tokenizer,
                ctx,
                vocab: vocab,
                style: ToolStyle::Json,
                session: None,
            });
        }

        // A checkpoint with no tokenizer anywhere of its own can still borrow
        // one: identical vocabulary size means identical token ids, which is
        // how the Qwen family shares a tokenizer across model sizes.
        for i in 0..slots.len() {
            if slots[i].tokenizer.is_some() || slots[i].vocab == 0 {
                continue;
            }
            let vocab = slots[i].vocab;
            let donor = slots
                .iter()
                .enumerate()
                .find(|(j, s)| *j != i && s.vocab == vocab && s.tokenizer.is_some())
                .and_then(|(_, s)| s.tokenizer.clone());
            if let Some(donor) = donor {
                eprintln!(
                    "  {} has no tokenizer; borrowing the {} token from {}",
                    slots[i].id,
                    vocab,
                    donor.display()
                );
                slots[i].tokenizer = Some(donor);
            }
        }

        for slot in &mut slots {
            slot.style = tool_style(slot.tokenizer.as_deref());
        }
        if slots.is_empty() {
            return Err("no checkpoints found; pass --model DIR".into());
        }
        Ok(Server {
            opts,
            slots,
            resident: None,
            redirect_noted: Vec::new(),
            chosen: false,
        })
    }

    /// Which slot a request means. An unknown id falls back to the default, so
    /// a harness that has the model name slightly wrong still gets an answer
    /// instead of a 404.
    fn pick(&self, want: Option<&str>) -> usize {
        // Ollama clients add a tag (`name:latest`); the checkpoints have none.
        let want = want.map(|w| w.strip_suffix(":latest").unwrap_or(w));
        if let Some(w) = want {
            if let Some(i) = self.slots.iter().position(|s| s.id == w) {
                return i;
            }
            if let Some(i) = self.slots.iter().position(|s| s.id.eq_ignore_ascii_case(w)) {
                return i;
            }
            eprintln!("  unknown model {w:?}; using the default");
        }
        if let Some(m) = &self.opts.model {
            if let Some(i) = self
                .slots
                .iter()
                .position(|s| s.model.as_deref() == Some(m.as_path()))
            {
                return i;
            }
        }
        if let Some(d) = &self.opts.dense {
            if let Some(i) = self
                .slots
                .iter()
                .position(|s| s.dense.as_deref() == Some(d.as_path()))
            {
                return i;
            }
        }
        self.slots
            .iter()
            .position(|s| s.id == "Qwen2.5-0.5B")
            .unwrap_or(0)
    }

    fn load(&mut self, idx: usize) -> Result<(), String> {
        if self.resident == Some(idx) {
            return Ok(());
        }
        // Drop the previous model before opening the next one, or a 30B and a
        // 35B are briefly resident together.
        if let Some(prev) = self.resident.take() {
            let gib = |b: i64| b as f64 / (1u64 << 30) as f64;
            let before = crate::gpu::mem_info().map_or(0, |m| m.0);
            self.slots[prev].session = None;
            let dropped = crate::gpu::mem_info().map_or(0, |m| m.0);
            crate::gpu::release_all();
            let after = crate::gpu::mem_info().map_or(0, |m| m.0);
            eprintln!(
                "  unloaded {}: vram free {:.2} -> {:.2} (drop) -> {:.2} GiB (release)",
                self.slots[prev].id,
                gib(before),
                gib(dropped),
                gib(after)
            );
        }
        let s = session_for(&self.slots[idx], &self.opts)?;
        self.slots[idx].ctx = s.max_ctx;
        self.slots[idx].session = Some(s);
        self.resident = Some(idx);
        Ok(())
    }

    /// The slot that will actually serve a request. Once a model is loaded,
    /// a request naming another one is answered by the loaded model: agent
    /// harnesses send side requests (titles, summaries) to a configured "small
    /// model", and swapping a 35B out and back for each of those cost two
    /// loads, a cold expert cache and a full re-read of the conversation.
    /// `WEAVER_SERVE_SWITCH=1` swaps models per request as before.
    fn effective(&mut self, want: Option<&str>) -> usize {
        let idx = self.pick(want);
        let switch = std::env::var("WEAVER_SERVE_SWITCH").map(|v| v == "1").unwrap_or(false);
        match self.resident {
            Some(r) if r != idx && !switch && self.chosen => {
                if !self.redirect_noted.contains(&idx) {
                    eprintln!(
                        "  requests for {:?} are served by the loaded {:?} (set WEAVER_SERVE_SWITCH=1 to swap models per request)",
                        self.slots[idx].id, self.slots[r].id
                    );
                    self.redirect_noted.push(idx);
                }
                r
            }
            _ => idx,
        }
    }

    fn session(&mut self, want: Option<&str>) -> Result<&mut Session, String> {
        let idx = self.effective(want);
        self.load(idx)?;
        self.chosen = true;
        // Remember it for the next start's warm-up (see `run`).
        let _ = std::fs::write(
            crate::locate::cache_root().join("serve-last-model"),
            &self.slots[idx].id,
        );
        Ok(self.slots[idx].session.as_mut().unwrap())
    }
}

fn slot_dir<'a>(
    model: &'a Option<std::path::PathBuf>,
    dense: &'a Option<std::path::PathBuf>,
) -> Option<&'a std::path::Path> {
    dense.as_deref().or(model.as_deref())
}

/// The context a packed checkpoint plans for when its own limit can reach it.
///
/// This is the v3 agent target. It is a *target*, not a universal default: a
/// packed checkpoint whose own limit is below it keeps the expert-cache-
/// favouring cap in [`PACKED_KV_BUDGET`].
const LONG_CTX_TARGET: usize = 100_000;

/// The most KV the server will reserve for a long-context packed model.
///
/// 100k on the 35B costs ~1.08 GiB at the 8-bit width; a model whose 100k
/// cache would need more than this keeps [`PACKED_KV_BUDGET`] instead of
/// starving the expert pager for a context it cannot hold anyway.
const LONG_KV_BUDGET_MAX: u64 = 1280 << 20;

/// The old cap: the KV budget a packed checkpoint gets when it cannot reach
/// [`LONG_CTX_TARGET`].
///
/// A packed checkpoint loads with an 8-bit KV cache (one byte plus a bf16 scale
/// per 32 elements), and its VRAM mirror is reserved before the expert cache is
/// sized, so this is really "how much expert cache to give up for context".
/// 768 MiB is ~15k tokens on the 30B (48 attention layers) and ~68k on the
/// 35B (10), which is why a harness configured for 100k used to fail before its
/// first request. It was 1.5 GiB sized for f32, which capped the 35B at 37,713.
const PACKED_KV_BUDGET: u64 = 768 << 20;

/// Bytes to reserve for a packed checkpoint's KV, capped by what the box has
/// free right now.
fn packed_kv_budget(geo: &KvGeometry, near_max: usize, width: KvWidth, free: u64) -> u64 {
    let want = if near_max >= LONG_CTX_TARGET {
        geo.total_bytes(LONG_CTX_TARGET, width).min(LONG_KV_BUDGET_MAX)
    } else {
        PACKED_KV_BUDGET
    };
    free.min(want)
}

/// The context to ask for: the checkpoint's own limit, reduced to what the box
/// can hold.
///
/// Weights are mmapped and largely resident on the GPU, so they do not come out
/// of the host budget here -- the engine reads `MemAvailable` after loading and
/// picks the widest cache width the remainder allows. This only has to keep the
/// request from being hopeless, and [`suggested_ctx`] catches the rest.
fn planned_ctx(dir: Option<&std::path::Path>, near_max: usize, packed: bool) -> usize {
    let Some(dir) = dir else {
        return near_max;
    };
    let Ok(cfg) = crate::cfg::ArchConfig::from_dir(dir) else {
        return near_max;
    };
    let geo = KvGeometry::of(&cfg);
    let Some(mem) = crate::budget::Memory::from_host() else {
        return near_max;
    };
    // A plain checkpoint too big for RAM at bf16 is loaded at 4 bits with an
    // 8-bit KV (see `sheds_on_load`). It has no expert cache to protect, so its
    // KV may take more VRAM than a packed model's, but its mirror still has to
    // fit beside the weights: Ornith-1.5-9B at 131,072 tokens peaked at 6.8 GB
    // of the 8 GB card. Planned the way it runs, it would otherwise ask for its
    // native 262k at bf16 and fail before the first request.
    if !packed && super::sheds_on_load(dir).0 {
        let cap = geo.max_ctx(SHED_KV_BUDGET, KvWidth::I8);
        return near_max.min(cap).min(131_072).max(512);
    }
    let width = if packed { KvWidth::I8 } else { KvWidth::BF16 };
    let budget = if packed {
        packed_kv_budget(&geo, near_max, width, mem.free_for_kv())
    } else {
        mem.free_for_kv()
    };
    let cap = geo.max_ctx(budget, width);
    near_max.min(cap).max(512)
}

/// KV for a shed plain checkpoint: 2.5 GiB covers Ornith-1.5-9B's 131,072
/// tokens at 8 bits (~2.3 GB), measured to fit beside its 4-bit weights.
const SHED_KV_BUDGET: u64 = 5 << 29;

/// The context a budget refusal says would fit ("fix: reduce the context to
/// 10496 tokens").
fn suggested_ctx(err: &str) -> Option<usize> {
    let at = err.find("reduce the context to ")? + "reduce the context to ".len();
    let digits: String = err[at..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn session_for(slot: &Slot, opts: &super::Opts) -> Result<Session, String> {
    let mut o = opts.clone();
    o.model = slot.model.clone();
    o.dense = slot.dense.clone();
    o.experts = slot.experts.clone();
    o.tokenizer = slot.tokenizer.clone();
    let mut ctx = if opts.ctx_set { opts.ctx } else { slot.ctx };
    loop {
        o.ctx = ctx;
        // The KV width is chosen while the checkpoint loads, so the hint has to
        // be in the environment before the call, not after.
        std::env::set_var("WEAVER_CTX", ctx.to_string());
        match Session::load(&o) {
            Ok(s) => return Ok(s),
            Err(e) => {
                // A near-max context can outgrow the box on the packed models.
                // The refusal names the context that would fit, so take it and
                // load once more rather than serving a smaller window by guess.
                match suggested_ctx(&e) {
                    Some(n) if !opts.ctx_set && n >= 256 && n + 256 < ctx => {
                        eprintln!(
                            "  {} tokens needs more KV than is free; using {} instead",
                            ctx, n
                        );
                        ctx = n;
                        continue;
                    }
                    _ => return Err(e),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Chat Completions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct Call {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone, PartialEq)]
struct Msg {
    role: String,
    content: String,
    calls: Vec<Call>,
    call_id: Option<String>,
}

#[derive(Debug, Default, Clone)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<Msg>,
    tools: Option<Json>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
}

fn parse_request(body: &[u8]) -> Result<ChatRequest, String> {
    let text = std::str::from_utf8(body).map_err(|_| "body is not UTF-8".to_string())?;
    let root = Json::parse(text).map_err(|e| format!("bad JSON: {e}"))?;
    let mut req = ChatRequest {
        model: root.get("model").and_then(|v| v.as_str()).map(|s| s.to_string()),
        tools: root.get("tools").cloned(),
        max_tokens: root
            .get("max_tokens")
            .or_else(|| {
                root.get("max_completion_tokens")
            })
            .and_then(|v| v.as_usize()),
        temperature: root
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        top_p: root.get("top_p").and_then(|v| v.as_f64()).map(|v| v as f32),
        seed: root.get("seed").and_then(|v| v.as_u64()),
        stream: matches!(root.get("stream"), Some(Json::Bool(true))),
        include_usage: matches!(
            root.get_path(&["stream_options", "include_usage"]),
            Some(Json::Bool(true))
        ),
        ..Default::default()
    };

    match root.get("stop") {
        Some(Json::Str(s)) => req.stop.push(s.clone()),
        Some(Json::Arr(a)) => {
            for v in a {
                if let Some(s) = v.as_str() {
                    req.stop.push(s.to_string());
                }
            }
        }
        _ => {}
    }
    req.stop.retain(|s| !s.is_empty());

    let messages = root
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or("messages is required")?;
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content = m.get("content").map(content_text).unwrap_or_default();
        req.messages.push(Msg {
            role: role.to_string(),
            content,
            calls: m.get("tool_calls").map(parse_calls).unwrap_or_default(),
            call_id: m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
        });
    }
    if req.messages.is_empty() {
        return Err("messages is empty".into());
    }
    Ok(req)
}

/// `content` is either a plain string or a list of parts; harnesses send the
/// latter when they attach images, which this engine cannot read, so only text
/// parts survive.
fn content_text(v: &Json) -> String {
    match v {
        Json::Str(s) => s.clone(),
        Json::Arr(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_calls(v: &Json) -> Vec<Call> {
    let mut out = Vec::new();
    for (i, c) in v.as_array().unwrap_or(&[]).iter().enumerate() {
        let Some(f) = c.get("function") else {
            continue;
        };
        let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let arguments = match f.get("arguments") {
            Some(Json::Str(s)) => canonical_args(s),
            Some(other) => dump_sorted(other),
            None => "{}".to_string(),
        };
        out.push(Call {
            id: c
                .get("id")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("call_{i}")),
            name: name.to_string(),
            arguments,
        });
    }
    out
}

/// The tools preamble Qwen2.5-Instruct was trained on. It goes in the system
/// turn, because that is the only place those templates put it.
/// Tool name for prefix-stable ordering: opencode may resend tools in a
/// different order between turns, which used to move 7-11k tokens of system
/// prefix and kill the parked cache every step.
fn tool_name(t: &Json) -> &str {
    t.get("function")
        .and_then(|f| f.get("name"))
        .or_else(|| t.get("name"))
        .and_then(|n| n.as_str())
        .unwrap_or("")
}

fn sorted_tools(tools: &Json) -> Vec<&Json> {
    let mut v: Vec<&Json> = tools.as_array().unwrap_or(&[]).iter().collect();
    v.sort_by(|a, b| tool_name(a).cmp(tool_name(b)));
    v
}

/// Canonical JSON with object keys sorted, so a harness that re-serializes
/// schemas or arguments with different key order still renders byte-identical
/// prompts and the parked prefix keeps matching.
fn dump_sorted(j: &Json) -> String {
    match j {
        Json::Obj(o) => {
            let mut items: Vec<(&String, &Json)> = o.iter().map(|(k, v)| (k, v)).collect();
            items.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = items
                .iter()
                .map(|(k, v)| format!("{}:{}", quote(k), dump_sorted(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Json::Arr(a) => {
            let items: Vec<String> = a.iter().map(dump_sorted).collect();
            format!("[{}]", items.join(","))
        }
        _ => dump(j),
    }
}

fn dump_spaced_sorted(j: &Json) -> String {
    match j {
        Json::Obj(o) => {
            let mut items: Vec<(&String, &Json)> = o.iter().map(|(k, v)| (k, v)).collect();
            items.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = items
                .iter()
                .map(|(k, v)| format!("{}: {}", quote(k), dump_spaced_sorted(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Json::Arr(a) => {
            let items: Vec<String> = a.iter().map(dump_spaced_sorted).collect();
            format!("[{}]", items.join(", "))
        }
        _ => dump(j),
    }
}

/// Canonicalize a tool-call arguments string: parse and re-dump with sorted
/// keys so `{"b":1,"a":2}` and `{"a":2,"b":1}` render identically.
fn canonical_args(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() {
        return "{}".to_string();
    }
    match Json::parse(t) {
        Ok(j) => dump_sorted(&j),
        Err(_) => s.to_string(),
    }
}

fn tools_section(tools: &Json) -> String {
    let mut out = String::new();
    out.push_str(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for t in sorted_tools(tools) {
        out.push('\n');
        out.push_str(&dump_sorted(t));
    }
    out.push_str(
        "\n</tools>\n\nFor each function call, return a json object with function name and \
         arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": \
         <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    out
}

/// Render the request as a ChatML prompt.
///
/// `thinking` says whether the checkpoint has a reasoning template. A server
/// turn always closes the block empty; if the model opens one anyway, the
/// scanner streams it to the client as `reasoning_content`.
/// The tool-call format a checkpoint was trained on, read from its chat
/// template. Qwen2.5 and Qwen3 write `<tool_call>{"name":..,"arguments":..}`;
/// Qwen3.5-family templates (Ornith, Qwen3-Coder) write
/// `<tool_call><function=NAME><parameter=K>V</parameter></function>` and put
/// the tool list *before* the system prompt. Prompting a model in the other
/// family's format made it answer in a shape the scanner could not parse, so
/// agent harnesses received an empty reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolStyle {
    Json,
    Xml,
}

fn tool_style(dir: Option<&std::path::Path>) -> ToolStyle {
    let Some(dir) = dir else {
        return ToolStyle::Json;
    };
    let mut text = std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap_or_default();
    text.push_str(&std::fs::read_to_string(dir.join("chat_template.jinja")).unwrap_or_default());
    if text.contains("<function=") {
        ToolStyle::Xml
    } else {
        ToolStyle::Json
    }
}

fn render_prompt(req: &ChatRequest, thinking: bool, style: ToolStyle) -> String {
    match style {
        ToolStyle::Json => render_chatml(req, thinking),
        ToolStyle::Xml => render_xml(req, thinking),
    }
}

/// Tool specs in the flat shape Inkling 2's template declares: the function's
/// name, description and parameters, plus the wrapper `type`.
fn ink_tools(tools: &Json) -> String {
    let mut out = String::from("[");
    let mut first = true;
    for t in sorted_tools(tools) {
        if !first {
            out.push(',');
        }
        first = false;
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let description = f
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let parameters = f
            .get("parameters")
            .map(dump_sorted)
            .unwrap_or_else(|| "{}".to_string());
        let kind = t.get("type").and_then(|v| v.as_str()).unwrap_or("function");
        out.push_str(&format!(
            "{{\"description\":{},\"name\":{},\"parameters\":{},\"type\":{}}}",
            quote(description),
            quote(name),
            parameters,
            quote(kind)
        ));
    }
    out.push(']');
    out
}

/// Inkling 2's own message format, as `(prefix, rest)`. The template puts tool
/// declarations first, emits a "Thinking effort level" system turn before the
/// first non-system message, and leaves the assistant turn open: the model
/// starts its reply with `<|message_model|>` itself. The split is at the
/// system-prefix boundary: the tools declaration, the leading system turns and
/// the effort turn end at `<|end_message|>`, so tokenizing that prefix on its
/// own gives the ids a later conversation can reuse (see `InkChat::sys_snap`).
fn render_ink_parts(req: &ChatRequest) -> (String, String) {
    let mut head = String::new();
    if let Some(tools) = &req.tools {
        if !tools.as_array().map(|a| a.is_empty()).unwrap_or(true) {
            head.push_str("<|message_system|>tool_declare<|content_xml|>");
            head.push_str(&ink_tools(tools));
            head.push_str("<|end_message|>");
            // The native declaration only lists schemas. Spell out the wire
            // format the scanner understands so a tool turn comes back as a
            // structured call rather than prose.
            head.push_str("<|message_system|><|content_text|>When you call a tool, reply with exactly one <tool_call>{\"name\":\"<tool>\",\"arguments\":{...}}</tool_call> block, then stop.<|end_message|>");
        }
    }
    let mut names = HashMap::new();
    for m in &req.messages {
        if m.role == "assistant" {
            for c in &m.calls {
                names.insert(c.id.as_str(), c.name.as_str());
            }
        }
    }
    let mut body = String::new();
    let mut in_head = true;
    for m in &req.messages {
        if m.role == "system" || m.role == "developer" {
            let out = if in_head { &mut head } else { &mut body };
            out.push_str("<|message_system|><|content_text|>");
            out.push_str(&m.content);
            out.push_str("<|end_message|>");
            continue;
        }
        if in_head {
            // WEAVER_INK_EFFORT lets a caller ask for a deeper reasoning budget;
            // the default keeps agent turns fast. Whatever reasoning the model
            // does produce is streamed as `reasoning_content`.
            let effort = std::env::var("WEAVER_INK_EFFORT")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0);
            head.push_str(&format!(
                "<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
            ));
            in_head = false;
        }
        match m.role.as_str() {
            "assistant" => {
                if !m.content.is_empty() {
                    body.push_str("<|message_model|><|content_text|>");
                    body.push_str(&m.content);
                    body.push_str("<|end_message|>");
                }
                for c in &m.calls {
                    body.push_str("<|message_model|>");
                    body.push_str(&c.name);
                    body.push_str("<|content_invoke_tool_json|>{\"name\":");
                    body.push_str(&quote(&c.name));
                    body.push_str(",\"args\":");
                    body.push_str(&canonical_args(&c.arguments));
                    body.push_str("}<|end_message|>");
                }
                body.push_str("<|content_model_end_sampling|>");
            }
            "tool" => {
                body.push_str("<|message_tool|>");
                if let Some(name) = m
                    .call_id
                    .as_deref()
                    .and_then(|id| names.get(id))
                    .copied()
                {
                    body.push_str(name);
                }
                body.push_str("<|content_text|>");
                body.push_str(&m.content);
                body.push_str("<|end_message|>");
            }
            _ => {
                body.push_str("<|message_user|><|content_text|>");
                body.push_str(&m.content);
                body.push_str("<|end_message|>");
            }
        }
    }
    (head, body)
}

/// Qwen4's tools preamble, verbatim from its chat template.
fn qwen4_tools(tools: &Json) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in sorted_tools(tools) {
        out.push_str(&dump_sorted(t));
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

fn qwen4_tool_call(c: &Call) -> String {
    let mut out = String::from("<tool_call>\n<function=");
    out.push_str(&c.name);
    out.push_str(">\n");
    if let Ok(Json::Obj(o)) = Json::parse(&canonical_args(&c.arguments)) {
        let mut fields: Vec<(&String, &Json)> = o.iter().map(|(k, v)| (k, v)).collect();
        fields.sort_by(|a, b| a.0.cmp(b.0));
        for (k, v) in fields {
            out.push_str("<parameter=");
            out.push_str(k);
            out.push_str(">\n");
            match v {
                Json::Str(s) => out.push_str(s),
                other => out.push_str(&dump(other)),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

/// Qwen4's ChatML template, rendered without a Jinja engine. Its first system
/// turn always carries the reasoning-effort setting and the tool list; later
/// system turns are ordinary messages. The generation prompt closes the
/// reasoning block immediately, because a server turn wants the answer.
fn render_qwen4(req: &ChatRequest) -> String {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.");
    if let Some(tools) = &req.tools {
        if !tools.as_array().map(|a| a.is_empty()).unwrap_or(true) {
            out.push_str("\n\n");
            out.push_str(&qwen4_tools(tools));
        }
    }
    out.push_str("<|im_end|>\n");
    for m in &req.messages {
        match m.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&m.content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                out.push_str(THINK_OPEN);
                out.push_str(THINK_CLOSE);
                out.push_str(m.content.trim());
                for c in &m.calls {
                    out.push_str(&qwen4_tool_call(c));
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&m.content);
                out.push_str("\n<|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&m.content);
                out.push_str("<|im_end|>\n");
            }
        }
    }
    out.push_str("<|im_start|>assistant\n");
    out.push_str(THINK_OPEN);
    out.push_str(THINK_CLOSE);
    out
}

/// The Qwen3.5 template's instructions, verbatim.
const XML_TOOL_RULES: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The Qwen3.5 chat template, rendered without a Jinja engine. Assistant turns
/// after the last user message keep an empty reasoning block, exactly as the
/// generation prompt left it, so the text a tool chain re-sends matches what
/// the model generated and the cached prefix keeps matching step to step.
fn render_xml(req: &ChatRequest, thinking: bool) -> String {
    let mut out = String::new();
    let system: Vec<&str> = req
        .messages
        .iter()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content.as_str())
        .collect();
    let sys_text = system.join("\n\n");
    let sys_text = sys_text.trim();
    let tools: Vec<&Json> = req
        .tools
        .as_ref()
        .and_then(|t| t.as_array())
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    if !tools.is_empty() {
        let mut tools = tools;
        tools.sort_by(|a, b| tool_name(a).cmp(tool_name(b)));
        out.push_str("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in &tools {
            out.push('\n');
            out.push_str(&dump_spaced_sorted(t));
        }
        out.push_str("\n</tools>");
        out.push_str(XML_TOOL_RULES);
        if !sys_text.is_empty() {
            out.push_str("\n\n");
            out.push_str(sys_text);
        }
        out.push_str("<|im_end|>\n");
    } else if !sys_text.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(sys_text);
        out.push_str("<|im_end|>\n");
    }

    let msgs: Vec<&Msg> = req
        .messages
        .iter()
        .filter(|m| m.role != "system" && m.role != "developer")
        .collect();
    for (i, m) in msgs.iter().enumerate() {
        let content = m.content.trim();
        match m.role.as_str() {
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                // The generation prompt opens an empty reasoning block for a
                // thinking checkpoint. Any re-sent assistant turn without its
                // own block must render those exact bytes, even when a new
                // user message follows it: otherwise the parked prefix
                // diverges here and an agent re-prefills the whole
                // conversation. Keep a block the harness supplied instead of
                // adding a second one.
                let has_think = content.trim_start().starts_with(THINK_OPEN);
                if thinking && !has_think {
                    out.push_str("<think>\n\n</think>\n\n");
                }
                out.push_str(content);
                for (k, c) in m.calls.iter().enumerate() {
                    if k == 0 {
                        out.push_str(if content.is_empty() { "<tool_call>\n<function=" } else { "\n\n<tool_call>\n<function=" });
                    } else {
                        out.push_str("\n<tool_call>\n<function=");
                    }
                    out.push_str(&c.name);
                    out.push_str(">\n");
                    if let Ok(Json::Obj(args)) = Json::parse(&canonical_args(&c.arguments)) {
                        let mut fields: Vec<(&String, &Json)> =
                            args.iter().map(|(k, v)| (k, v)).collect();
                        fields.sort_by(|a, b| a.0.cmp(b.0));
                        for (k, v) in fields {
                            out.push_str("<parameter=");
                            out.push_str(k);
                            out.push_str(">\n");
                            match v {
                                Json::Str(s) => out.push_str(s),
                                other => out.push_str(&dump_spaced(other)),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                if i == 0 || msgs[i - 1].role != "tool" {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                if i + 1 == msgs.len() || msgs[i + 1].role != "tool" {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
    }
    out.push_str("<|im_start|>assistant\n");
    if thinking {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

/// JSON with `", "` and `": "` separators, as Jinja's `tojson` writes it.
fn dump_spaced(j: &Json) -> String {
    match j {
        Json::Arr(a) => {
            let items: Vec<String> = a.iter().map(dump_spaced).collect();
            format!("[{}]", items.join(", "))
        }
        Json::Obj(o) => {
            let items: Vec<String> = o
                .iter()
                .map(|(k, v)| format!("{}: {}", quote(k), dump_spaced(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        other => dump(other),
    }
}

/// `<function=NAME><parameter=K>V</parameter>...</function>` to a name and a
/// JSON arguments object. A value is kept as a string when the tool's schema
/// says so (or the schema is unknown and it is not valid JSON); otherwise it is
/// parsed, the way the template wrote non-string values with `tojson`.
fn parse_xml_call(block: &str, types: &HashMap<String, HashMap<String, String>>) -> Option<(String, String)> {
    let rest = block.trim().strip_prefix("<function=")?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut body = &rest[gt + 1..];
    if let Some(end) = body.rfind("</function>") {
        body = &body[..end];
    }
    let schema = types.get(&name);
    let mut fields: Vec<String> = Vec::new();
    while let Some(at) = body.find("<parameter=") {
        let after = &body[at + "<parameter=".len()..];
        let Some(gt) = after.find('>') else { break };
        let key = after[..gt].trim().to_string();
        let val_start = &after[gt + 1..];
        let (raw, next) = match val_start.find("</parameter>") {
            Some(e) => (&val_start[..e], &val_start[e + "</parameter>".len()..]),
            None => (val_start, ""),
        };
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let ty = schema.and_then(|m| m.get(&key)).map(|s| s.as_str());
        let value = match ty {
            Some("string") => quote(raw),
            _ => match Json::parse(raw.trim()) {
                Ok(j) => dump(&j),
                Err(_) => quote(raw),
            },
        };
        fields.push(format!("{}:{}", quote(&key), value));
        body = next;
    }
    Some((name, format!("{{{}}}", fields.join(","))))
}

/// Parameter types per tool, from the request's `tools` schema.
fn param_types(tools: Option<&Json>) -> HashMap<String, HashMap<String, String>> {
    let mut out = HashMap::new();
    for t in tools.and_then(|t| t.as_array()).into_iter().flatten() {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else { continue };
        let mut m = HashMap::new();
        if let Some(Json::Obj(props)) = f.get("parameters").and_then(|p| p.get("properties")) {
            for (k, v) in props.iter() {
                if let Some(ty) = v.get("type").and_then(|t| t.as_str()) {
                    m.insert(k.clone(), ty.to_string());
                }
            }
        }
        out.insert(name.to_string(), m);
    }
    out
}

fn render_chatml(req: &ChatRequest, thinking: bool) -> String {
    let mut out = String::new();

    let mut system: Vec<&str> = Vec::new();
    for m in &req.messages {
        if m.role == "system" || m.role == "developer" {
            system.push(&m.content);
        }
    }
    let mut sys_text = system.join("\n\n");
    if let Some(tools) = &req.tools {
        if !tools.as_array().map(|a| a.is_empty()).unwrap_or(true) {
            if !sys_text.is_empty() {
                sys_text.push_str("\n\n");
            }
            sys_text.push_str(&tools_section(tools));
        }
    }
    if !sys_text.is_empty() {
        push_turn(&mut out, "system", &sys_text);
    }

    for m in &req.messages {
        match m.role.as_str() {
            "system" | "developer" => {}
            "assistant" => {
                let mut body = m.content.clone();
                for c in &m.calls {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(CALL_OPEN);
                    body.push('\n');
                    body.push_str(&call_json(&c.name, &c.arguments));
                    body.push('\n');
                    body.push_str(CALL_CLOSE);
                }
                push_turn(&mut out, "assistant", &body);
            }
            // ChatML has no tool role: Qwen consumes results as a user turn
            // wrapped in <tool_response>, which is what the Instruct templates
            // train on.
            "tool" => push_turn(
                &mut out,
                "user",
                &format!(
                    "\u{3c}tool_response\u{3e}\n{}\n\u{3c}/tool_response\u{3e}",
                    m.content
                ),
            ),
            _ => push_turn(&mut out, "user", &m.content),
        }
    }

    out.push_str("\u{3c}|im_start|\u{3e}assistant\n");
    if thinking {
        out.push_str(THINK_OPEN);
        out.push_str("\n\n");
        out.push_str(THINK_CLOSE);
        out.push_str("\n\n");
    }
    out
}

fn push_turn(out: &mut String, role: &str, body: &str) {
    out.push_str("\u{3c}|im_start|\u{3e}");
    out.push_str(role);
    out.push('\n');
    out.push_str(body);
    out.push_str("\u{3c}|im_end|\u{3e}\n");
}

fn call_json(name: &str, arguments: &str) -> String {
    let args = canonical_args(arguments);
    format!(
        "{{\"name\":{},\"arguments\":{}}}",
        quote(name),
        args
    )
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

struct Params {
    max_new: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    stop: Vec<String>,
    /// Parameter types per tool, for parsing XML-style calls.
    types: HashMap<String, HashMap<String, String>>,
    /// The leading system turn's token ids, when the checkpoint reuses a
    /// system-prefix state (`generate_ink`).
    sys_ids: Option<Vec<u32>>,
}

struct Outcome {
    calls: Vec<Call>,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish: &'static str,
    resumed: usize,
    elapsed_ms: f64,
    /// Time to read the uncached part of the prompt (time to first token).
    prefill_ms: f64,
    /// Expert-cache counters for the prefill and for the decode, separately:
    /// prefill is all misses on a cold turn, and averaging it into decode hides
    /// the number that decides the token rate.
    prefill_cache: PagingStats,
    decode_cache: PagingStats,
}

#[derive(Clone, Copy)]
enum Hit {
    Call,
    Func,
    Think,
    Stop,
}

/// Turns the model's raw text into streamed answer content plus tool calls.
///
/// Two things cannot be streamed as they arrive: a `<tool_call>` block, which a
/// harness must receive as structured `tool_calls` rather than prose, and a
/// short suffix that might still grow into the start of such a block, a
/// reasoning tag, or a stop sequence. Both are held in `buf` until they resolve.
struct Scanner<'a> {
    buf: String,
    calls: Vec<Call>,
    in_call: bool,
    in_func: bool,
    in_think: bool,
    stops: Vec<String>,
    /// Where a ` thinking` block goes as it is read. `None` drops it, which is
    /// what a harness that only wants the answer gets by default.
    reason: Option<&'a mut dyn FnMut(&str) -> bool>,
    stopped: bool,
    /// Parameter types per tool, for XML-style calls.
    types: HashMap<String, HashMap<String, String>>,
}

impl<'a> Scanner<'a> {
    fn new(stops: Vec<String>) -> Scanner<'a> {
        Scanner {
            buf: String::new(),
            calls: Vec::new(),
            in_call: false,
            in_func: false,
            in_think: false,
            stops,
            stopped: false,
            types: HashMap::new(),
            reason: None,
        }
    }

    /// Forward reasoning text when a sink is attached; otherwise drop it.
    fn think(&mut self, text: &str) -> bool {
        match self.reason.as_mut() {
            Some(sink) => sink(text),
            None => true,
        }
    }

    fn feed(&mut self, text: &str, emit: &mut dyn FnMut(&str) -> bool) -> bool {
        self.buf.push_str(text);
        self.drain(false, emit)
    }

    fn finish(&mut self, emit: &mut dyn FnMut(&str) -> bool) -> bool {
        self.drain(true, emit)
    }

    fn drain(&mut self, last: bool, emit: &mut dyn FnMut(&str) -> bool) -> bool {
        loop {
            if self.in_think {
                match self.buf.find(THINK_CLOSE) {
                    Some(p) => {
                        let text: String = self.buf[..p].to_string();
                        self.buf.drain(..p + THINK_CLOSE.len());
                        self.in_think = false;
                        if !text.is_empty() && !self.think(&text) {
                            return false;
                        }
                        continue;
                    }
                    None => {
                        // Keep only enough to recognise a split closing tag;
                        // everything before it is reasoning the client sees.
                        let keep = THINK_CLOSE.len() - 1;
                        if last {
                            let text = std::mem::take(&mut self.buf);
                            if !text.is_empty() && !self.think(&text) {
                                return false;
                            }
                        } else if self.buf.len() > keep {
                            let cut = floor_boundary(&self.buf, self.buf.len() - keep);
                            if cut > 0 {
                                let text: String = self.buf[..cut].to_string();
                                self.buf.drain(..cut);
                                if !self.think(&text) {
                                    return false;
                                }
                            }
                        }
                        return true;
                    }
                }
            }
            if self.in_call {
                let close = if self.in_func { FUNC_CLOSE } else { CALL_CLOSE };
                match self.buf.find(close) {
                    Some(p) => {
                        let block = self.buf[..p].to_string();
                        self.buf.drain(..p + close.len());
                        self.push_call(&block);
                        self.in_call = false;
                        self.in_func = false;
                        continue;
                    }
                    None => {
                        if last {
                            let block = std::mem::take(&mut self.buf);
                            self.push_call(&block);
                            self.in_call = false;
                            self.in_func = false;
                        }
                        return true;
                    }
                }
            }

            // Whatever the buffer is hiding, earliest first.
            let mut next: Option<(usize, Hit)> = None;
            let mut consider = |pos: usize, hit: Hit| {
                if next.is_none_or(|(q, _)| pos < q) {
                    next = Some((pos, hit));
                }
            };
            if let Some(p) = self.buf.find(CALL_OPEN) {
                consider(p, Hit::Call);
            }
            if let Some(p) = self.buf.find(FUNC_OPEN) {
                consider(p, Hit::Func);
            }
            if let Some(p) = self.buf.find(THINK_OPEN) {
                consider(p, Hit::Think);
            }
            for s in &self.stops {
                if let Some(p) = self.buf.find(s.as_str()) {
                    consider(p, Hit::Stop);
                }
            }

            match next {
                Some((pos, hit)) => {
                    let head = self.buf[..pos].to_string();
                    let cut = match hit {
                        Hit::Call => pos + CALL_OPEN.len(),
                        Hit::Func => pos,
                        Hit::Think => pos + THINK_OPEN.len(),
                        Hit::Stop => pos,
                    };
                    self.buf.drain(..cut);
                    let text = match hit {
                        Hit::Stop => {
                            self.stopped = true;
                            self.buf.clear();
                            head
                        }
                        _ => head,
                    };
                    if !text.is_empty() && !emit(&text) {
                        return false;
                    }
                    match hit {
                        Hit::Call => {
                            self.in_call = true;
                            self.in_func = false;
                        }
                        Hit::Func => {
                            self.in_call = true;
                            self.in_func = true;
                        }
                        Hit::Think => self.in_think = true,
                        Hit::Stop => return true,
                    }
                }
                None => {
                    let hold = if last { 0 } else { self.hold() };
                    if self.buf.len() > hold {
                        let cut = floor_boundary(&self.buf, self.buf.len() - hold);
                        if cut > 0 {
                            let head = self.buf[..cut].to_string();
                            self.buf.drain(..cut);
                            if !emit(&head) {
                                return false;
                            }
                        }
                    }
                    return true;
                }
            }
        }
    }

    /// Length of the longest suffix that could still become a marker or a stop.
    fn hold(&self) -> usize {
        let patterns = [CALL_OPEN, FUNC_OPEN, THINK_OPEN, THINK_CLOSE];
        let longest = patterns
            .iter()
            .map(|p| p.len())
            .chain(self.stops.iter().map(|s| s.len()))
            .max()
            .unwrap_or(0);
        let max = longest.min(self.buf.len());
        for n in (1..=max).rev() {
            let start = self.buf.len() - n;
            if !self.buf.is_char_boundary(start) {
                continue;
            }
            let suffix = &self.buf[start..];
            if patterns.iter().any(|p| p.starts_with(suffix))
                || self.stops.iter().any(|s| s.starts_with(suffix))
            {
                return n;
            }
        }
        0
    }

    fn push_call(&mut self, block: &str) {
        let block = block.trim();
        if block.starts_with("<function=") {
            if let Some((name, arguments)) = parse_xml_call(block, &self.types) {
                self.calls.push(Call {
                    id: format!("call_{}", self.calls.len()),
                    name,
                    arguments,
                });
            }
            return;
        }
        let Ok(j) = Json::parse(block) else {
            return;
        };
        let name = j.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() {
            return;
        }
        let arguments = match j.get("arguments").or_else(|| j.get("args")) {
            Some(Json::Str(s)) => canonical_args(s),
            Some(other) => dump_sorted(other),
            None => "{}".to_string(),
        };
        self.calls.push(Call {
            id: format!("call_{}", self.calls.len()),
            name: name.to_string(),
            arguments,
        });
    }
}

/// Largest char boundary at or below `i`.
fn floor_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Run one completion. `emit` receives answer text; returning `false` aborts
/// (the client hung up).
/// The part of an Inkling turn currently being read. Its template has no
/// content-type wrapper around a tool name, so text after
/// `<|message_model|>` is held until the next token says whether it is prose
/// or a tool name.
#[derive(Clone, Copy, PartialEq, Eq)]
enum InkPart {
    None,
    Header,
    Text,
    Thinking,
    Invoke,
}

fn finish_ink_part(
    part: &mut InkPart,
    header: &mut String,
    invoke: &mut String,
    scanner: &mut Scanner,
    emit: &mut dyn FnMut(&str) -> bool,
) -> bool {
    match *part {
        InkPart::Invoke => {
            let raw_name = header.trim();
            if let Ok(j) = Json::parse(invoke.trim()) {
                let name = if raw_name.is_empty() {
                    j.get("name").and_then(|v| v.as_str()).unwrap_or("")
                } else {
                    raw_name
                };
                let arguments = match j.get("args").or_else(|| j.get("arguments")) {
                    Some(Json::Str(s)) => canonical_args(s),
                    Some(other) => dump_sorted(other),
                    None => "{}".to_string(),
                };
                if !name.is_empty() {
                    scanner.calls.push(Call {
                        id: format!("call_{}", scanner.calls.len()),
                        name: name.to_string(),
                        arguments,
                    });
                }
            }
        }
        InkPart::Header => {
            let text = header.trim();
            if !text.is_empty() && !scanner.feed(text, emit) {
                return false;
            }
        }
        _ => {}
    }
    *part = InkPart::None;
    header.clear();
    invoke.clear();
    true
}

/// Read `ids` into a depth-mixed state in slices of `chunk` tokens, appending
/// what was read to `fed`, and return the last row's scores.
fn ink_prefill(
    model: &mut crate::model::Model,
    experts: &mut crate::expert::native::NativeExperts,
    fed: &mut Vec<u32>,
    ids: &[u32],
    chunk: usize,
) -> Result<Vec<f32>, String> {
    let mut scores = Vec::new();
    for part in ids.chunks(chunk) {
        // The device prefill panics when the card has no room for a group's
        // buffers; the caller resets and retries in smaller slices.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.forward(part, experts)));
        scores = r.map_err(|p| {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "prefill failed".into());
            format!("prefill: {msg}")
        })?;
        fed.extend_from_slice(part);
    }
    Ok(scores)
}

/// Decode a depth-mixed (Inkling 2) checkpoint with its own looped-transformer
/// state, which lives in `Session.ink` instead of the paged `Model` cache.
fn generate_ink(
    sess: &mut Session,
    ids: &[u32],
    params: &Params,
    emit: &mut dyn FnMut(&str) -> bool,
    think: &mut dyn FnMut(&str) -> bool,
) -> Result<Outcome, String> {
    let (ink, tk) = {
        let Session { ink, tk, .. } = sess;
        (ink.as_mut().expect("ink session"), &*tk)
    };
    if !ids.starts_with(&ink.fed) || ink.fed.is_empty() {
        // The harness re-sends the reply as text; that does not tokenize to
        // the exact tokens the model generated, so the next prompt diverges
        // inside the assistant turn. When the prompt still shares the last
        // prompt's prefix, rewind and re-read only what follows instead of
        // prefilling an agent's multi-thousand-token system turn again.
        let at = ink.prompt_len;
        let reuse = at > 0
            && at < ids.len()
            && at <= ink.fed.len()
            && ids[..at] == ink.fed[..at]
            && ink.mark.is_some();
        if reuse {
            if let Some(m) = ink.mark.as_ref() {
                ink.model.depth_rewind(m);
            }
            ink.fed.truncate(at);
        } else if let Some(sys) = params.sys_ids.as_deref() {
            // A new conversation that opens with the same system prompt starts
            // from the state cached at the end of that turn, on the resident
            // state (a fresh state would have to allocate its device KV again).
            if ids.starts_with(sys) && sys.len() >= 128 && sys.len() < ids.len() {
                let cached = ink.sys_snap.as_ref().is_some_and(|c| c.ids == sys);
                let mut restored =
                    cached && ink.model.depth_restore(&ink.sys_snap.as_ref().unwrap().snap);
                if !restored {
                    // A fresh process has not seen the prompt yet; the snapshot
                    // an earlier run wrote is still on disk.
                    let tr = Instant::now();
                    match crate::depth::DepthSnapshot::load(&ink.sys_cache, ink.sys_key, sys) {
                        Ok(Some(snap)) => {
                            if ink.model.depth_restore(&snap) {
                                eprintln!(
                                    "  ink: system prefix restored from disk ({} tokens, {:.0} ms)",
                                    sys.len(),
                                    tr.elapsed().as_secs_f64() * 1000.0
                                );
                                ink.sys_snap = Some(super::InkSysSnap { ids: sys.to_vec(), snap });
                                restored = true;
                            } else {
                                eprintln!("  ink: system prefix snapshot does not fit this state");
                            }
                        }
                        Ok(None) => {}
                        Err(e) => eprintln!("  ink: system prefix cache: {e}"),
                    }
                }
                if restored {
                    ink.fed.clear();
                    ink.fed.extend_from_slice(sys);
                } else {
                    ink.model.reset();
                    ink.fed.clear();
                }
            } else {
                ink.model.reset();
                ink.fed.clear();
            }
        } else {
            ink.model.reset();
            ink.fed.clear();
        }
    }
    let mut resumed = ink.fed.len();
    let mut hit = resumed;
    let t0 = Instant::now();
    let mut first_ms = 0.0f64;
    let mut first_seen = false;
    let mut scores = Vec::new();
    if resumed < ids.len() {
        // A 128-token slice keeps the model on its per-chunk path, which reads
        // every expert of every layer again for each slice: an 8k agent prompt
        // meant ~50 passes over the 6 GB expert set. A whole group lets the
        // layer-major path read each layer's experts once for all of it. The
        // group is capped because its depth state waits in host RAM (~108 KB a
        // token); if that allocation fails, fall back to the old slices.
        let mut chunk = std::env::var("WEAVER_INK_PREFILL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n >= 128)
            .unwrap_or(8192);
        // Only a substantial system turn is worth caching: the effort turn of
        // a request without one is ten tokens, and saving it would replace a
        // real harness prefix with noise.
        let sys_len = match params.sys_ids.as_deref() {
            Some(s) if s.len() >= 128 && s.len() > resumed && s.len() < ids.len() && ids.starts_with(s) => s.len(),
            _ => 0,
        };
        // Read the system turn as its own group so its end state can be kept.
        if resumed < sys_len {
            match ink_prefill(
                &mut ink.model,
                &mut ink.experts,
                &mut ink.fed,
                &ids[resumed..sys_len],
                chunk,
            ) {
                Ok(s) => {
                    scores = s;
                    resumed = sys_len;
                    match ink.model.depth_snapshot() {
                        Ok(snap) => {
                            // Keep it across restarts: a harness sends the same
                            // system turn every run, so the first request after
                            // a restart should not read 5k tokens again.
                            if let Err(e) = snap.save(&ink.sys_cache, ink.sys_key, &ids[..sys_len]) {
                                eprintln!("  ink: system prefix not written: {e}");
                            }
                            ink.sys_snap = Some(super::InkSysSnap {
                                ids: ids[..sys_len].to_vec(),
                                snap,
                            });
                        }
                        Err(e) => eprintln!("  ink: system prefix not cached: {e}"),
                    }
                }
                Err(e) if chunk > 128 => {
                    eprintln!(
                        "  ink: {chunk}-token prefill group failed ({e}); reading in 128-token slices"
                    );
                    ink.model.reset();
                    ink.fed.clear();
                    resumed = 0;
                    hit = 0;
                    chunk = 128;
                }
                Err(e) => return Err(e),
            }
        }
        if resumed < ids.len() {
            scores = match ink_prefill(
                &mut ink.model,
                &mut ink.experts,
                &mut ink.fed,
                &ids[resumed..],
                chunk,
            ) {
                Ok(s) => s,
                Err(e) if chunk > 128 => {
                    eprintln!(
                        "  ink: {chunk}-token prefill group failed ({e}); reading in 128-token slices"
                    );
                    ink.model.reset();
                    ink.fed.clear();
                    hit = 0;
                    chunk = 128;
                    ink_prefill(&mut ink.model, &mut ink.experts, &mut ink.fed, ids, chunk)
                        .map_err(|e| e.to_string())?
                }
                Err(e) => return Err(e),
            };
        }
    }
    if scores.is_empty() {
        return Err("nothing to continue from".into());
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // Keep the state at the end of this prompt: the next request's rendering
    // of the reply may not match the generated tokens, and this is where the
    // next prompt is known to share its prefix.
    ink.mark = Some(ink.model.depth_mark());
    ink.prompt_len = ids.len();
    let cfg = GenConfig {
        max_new: params.max_new,
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
    };
    let mut rng = Rng::new(params.seed);
    let mut scanner = Scanner::new(params.stop.clone());
    scanner.types = params.types.clone();
    let message_id = tk.special_id("<|message_model|>");
    let thinking_id = tk.special_id("<|content_thinking|>");
    let text_id = tk.special_id("<|content_text|>");
    let invoke_id = tk.special_id("<|content_invoke_tool_json|>");
    let end_message_id = tk.special_id("<|end_message|>");
    let end_sampling = tk.special_id("<|content_model_end_sampling|>");
    let mut part = InkPart::None;
    let mut header = String::new();
    let mut invoke = String::new();
    let mut gen_ids: Vec<u32> = Vec::with_capacity(params.max_new);
    let mut bytes: Vec<u8> = Vec::new();
    let mut shown = 0usize;
    let mut raw = String::new();
    let mut finish = "length";
    let mut alive = true;

    // Time the first visible text, which is what a harness calls TTFT: the
    // prefill plus however many tokens the template emits before content.
    let base: &mut dyn FnMut(&str) -> bool = emit;
    let mut emit_t = |s: &str| {
        if !first_seen && !s.is_empty() {
            first_seen = true;
            first_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        base(s)
    };
    let emit = &mut emit_t;

    for step in 0..params.max_new {
        // The model picks its own content type. A thinking block is streamed
        // as reasoning, not dropped, so a client can watch the model work
        // instead of waiting for the first answer token.
        let tok = sample(&scores, &cfg, &mut rng);
        gen_ids.push(tok);
        if Some(tok) == end_sampling {
            raw.push_str("<|content_model_end_sampling|>");
            alive = finish_ink_part(&mut part, &mut header, &mut invoke, &mut scanner, emit);
            finish = "stop";
            break;
        }
        if tk.eos.contains(&tok) {
            raw.push_str("<eos>");
            alive = finish_ink_part(&mut part, &mut header, &mut invoke, &mut scanner, emit);
            finish = "stop";
            break;
        }
        if Some(tok) == message_id {
            raw.push_str("<|message_model|>");
            alive = finish_ink_part(&mut part, &mut header, &mut invoke, &mut scanner, emit);
            part = InkPart::Header;
            bytes.clear();
            shown = 0;
        } else if Some(tok) == thinking_id {
            raw.push_str("<|content_thinking|>");
            header.clear();
            invoke.clear();
            bytes.clear();
            shown = 0;
            part = InkPart::Thinking;
        } else if Some(tok) == text_id {
            raw.push_str("<|content_text|>");
            alive = finish_ink_part(&mut part, &mut header, &mut invoke, &mut scanner, emit);
            part = InkPart::Text;
            bytes.clear();
            shown = 0;
        } else if Some(tok) == invoke_id {
            raw.push_str("<|content_invoke_tool_json|>");
            part = InkPart::Invoke;
            invoke.clear();
            bytes.clear();
            shown = 0;
        } else if Some(tok) == end_message_id {
            raw.push_str("<|end_message|>");
            alive = finish_ink_part(&mut part, &mut header, &mut invoke, &mut scanner, emit);
            bytes.clear();
            shown = 0;
        } else if !tk.is_special(tok) {
            let piece = tk.decode_bytes(&[tok]);
            raw.push_str(&String::from_utf8_lossy(&piece));
            match part {
                InkPart::Text => {
                    bytes.extend_from_slice(&piece);
                    if let Some(text) = whole_chars(&bytes, &mut shown) {
                        if !scanner.feed(&text, emit) {
                            alive = false;
                        }
                    }
                }
                InkPart::Thinking => {
                    bytes.extend_from_slice(&piece);
                    if let Some(text) = whole_chars(&bytes, &mut shown) {
                        if !text.is_empty() && !think(&text) {
                            alive = false;
                        }
                    }
                }
                InkPart::Header => header.push_str(&String::from_utf8_lossy(&piece)),
                InkPart::Invoke => invoke.push_str(&String::from_utf8_lossy(&piece)),
                InkPart::None => {}
            }
        } else {
            raw.push_str(&format!("<special {tok}>"));
        }
        if scanner.stopped || !alive {
            finish = "stop";
            break;
        }
        if step + 1 == params.max_new {
            finish = "length";
            break;
        }
        scores = ink.model.forward(&[tok], &mut ink.experts);
        ink.fed.push(tok);
    }
    if alive {
        alive = finish_ink_part(&mut part, &mut header, &mut invoke, &mut scanner, emit);
    }
    if alive {
        scanner.finish(emit);
    }
    if std::env::var_os("WEAVER_SERVE_STATS").is_some() {
        eprintln!(
            "  ink ttft: prefill {:.0} ms, first text {:.0} ms",
            prefill_ms, first_ms
        );
        let (hits, misses) = ink.experts.hits();
        eprintln!("  ink experts: {} slots, {hits} hits, {misses} misses", ink.experts.slots());
        let (held, rh, saves) = ink.experts.ram_stats();
        eprintln!("  ink ram tier: {:.0} MiB held, {rh} hits, {saves} saved", held as f64 / 1048576.0);

    }
    if let Some(dir) = std::env::var_os("WEAVER_SERVE_TRACE") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let _ = std::fs::write(dir.join(format!("ink-{stamp}.txt")), &raw);
    }
    let calls = scanner.calls;
    let finish = if !calls.is_empty() {
        "tool_calls"
    } else {
        finish
    };
    Ok(Outcome {
        calls,
        prompt_tokens: ids.len(),
        completion_tokens: gen_ids.len(),
        finish,
        resumed: hit,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        prefill_ms,
        prefill_cache: PagingStats::default(),
        decode_cache: PagingStats::default(),
    })
}

fn generate(
    sess: &mut Session,
    ids: &[u32],
    params: &Params,
    emit: &mut dyn FnMut(&str) -> bool,
    think: &mut dyn FnMut(&str) -> bool,
) -> Result<Outcome, String> {
    if sess.ink.is_some() {
        return generate_ink(sess, ids, params, emit, think);
    }
    let t0 = Instant::now();
    let cache0 = sess.experts.stats();
    // Resume from the parked conversation that re-reads the least: its whole
    // context when that is a prefix of this prompt, or else the end of its
    // prompt (re-reading only the reply and what follows) when the harness
    // re-sent the model's reply as text that tokenizes differently.
    let sys_len = system_end(sess, ids);
    // 0 = whole context, 1 = end of its prompt, 2 = end of its system turn.
    let mut best: Option<(usize, usize, u8)> = None; // (index, resumed, kind)
    for (i, p) in sess.parked.iter().enumerate() {
        let full = !p.ctx.is_empty() && p.ctx.len() < ids.len() && ids[..p.ctx.len()] == p.ctx[..];
        let (at, kind) = if full {
            (p.ctx.len(), 0)
        } else if p.prompt_len > 0 && p.prompt_len < ids.len() && ids[..p.prompt_len] == p.ctx[..p.prompt_len] {
            (p.prompt_len, 1)
        } else if p.sys_len > 0 && p.sys_len == sys_len && sys_len < ids.len() && ids[..sys_len] == p.ctx[..sys_len] {
            (sys_len, 2)
        } else {
            (0, 0)
        };
        if at > 0 && best.is_none_or(|(_, b, _)| at > b) {
            best = Some((i, at, kind));
        }
    }
    // A conversation resumed past its system turn carries that snapshot on.
    let mut carried_sys: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;
    let resume = match best {
        Some((i, _, 0)) => {
            let p = sess.parked.remove(i);
            if p.sys_len == sys_len && sys_len > 0 {
                carried_sys = Some(p.sys_snap);
            }
            Some((p.cache, p.ctx))
        }
        Some((i, at, kind)) => {
            // A branch or side request (title, summary, a turn whose re-sent
            // reply tokenized differently): clone so the long main
            // conversation stays parked. The old code removed the entry here,
            // so every side request evicted the main thread and forced a full
            // re-prefill on the next agent step.
            let (cache, snap) = {
                let p = &sess.parked[i];
                let snap = if kind == 1 { p.snap.clone() } else { p.sys_snap.clone() };
                (p.cache.clone(), snap)
            };
            if sys_len > 0 && sess.parked[i].sys_len == sys_len {
                carried_sys = Some(sess.parked[i].sys_snap.clone());
            }
            let model = sess.model.as_mut().expect("general model");
            model.set_cache(cache);
            if model.rewind_to(at, &snap) {
                // Hand resume_prefix a cache whose context is exactly `at`.
                Some((model.take_cache(), ids[..at].to_vec()))
            } else {
                carried_sys = None;
                None
            }
        }
        None => None,
    };
    let Some(model) = sess.model.as_mut() else {
        return Err("serve does not support depth-mixed (Inkling 2) checkpoints yet; use the chat".into());
    };
    let resumed = resume_prefix(model, ids, resume);
    // Read the system turn on its own the first time, to keep its end state.
    let mut sys_snap = if resumed >= sys_len { carried_sys.unwrap_or_default() } else { Vec::new() };
    let mut from = resumed;
    if sys_len > 0 && resumed < sys_len {
        match sess.mtp.as_mut() {
            Some(d) if params.temperature <= 0.0 => {
                d.prefill(model, sess.experts.as_mut(), &ids[resumed..sys_len]);
            }
            _ => {
                let _ = model.forward(&ids[resumed..sys_len], sess.experts.as_mut());
            }
        }
        sys_snap = model.recurrent_snapshot();
        from = sys_len;
    }
    let use_mtp = sess.mtp.is_some() && params.temperature <= 0.0 && from < ids.len();
    let mut feed = crate::mtpdec::SpecFeed::default();
    let mut logits = match sess.mtp.as_mut() {
        Some(d) if use_mtp => d.prefill(model, sess.experts.as_mut(), &ids[from..]),
        _ => model.forward(&ids[from..], sess.experts.as_mut()),
    };
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cache_prefill = sess.experts.stats();
    let snap = model.recurrent_snapshot();

    let cfg = GenConfig {
        max_new: params.max_new,
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
    };
    let mut rng = Rng::new(params.seed);
    let mut scanner = Scanner::new(params.stop.clone());
    scanner.types = params.types.clone();
    scanner.reason = Some(think);
    let mut gen_ids: Vec<u32> = Vec::with_capacity(params.max_new);
    let mut bytes: Vec<u8> = Vec::new();
    let mut shown = 0usize;
    let mut finish = "length";
    let mut alive = true;

    for step in 0..params.max_new {
        let tok = match (use_mtp, step) {
            (true, 1..) => feed.pop().expect("a block token"),
            _ => sample(&logits, &cfg, &mut rng),
        };
        gen_ids.push(tok);
        if sess.tk.eos.contains(&tok) {
            finish = "stop";
            break;
        }

        bytes.extend_from_slice(&sess.tk.decode_bytes(&[tok]));
        // A character can straddle two tokens; only whole ones reach the scanner.
        loop {
            match std::str::from_utf8(&bytes[shown..]) {
                Ok(s) => {
                    if !s.is_empty() && !scanner.feed(s, emit) {
                        alive = false;
                    }
                    shown = bytes.len();
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    if good == 0 {
                        break;
                    }
                    if !scanner.feed(
                        std::str::from_utf8(&bytes[shown..shown + good]).unwrap(),
                        emit,
                    ) {
                        alive = false;
                    }
                    shown += good;
                }
            }
        }
        if scanner.stopped || !alive {
            finish = "stop";
            break;
        }

        if step + 1 == params.max_new {
            finish = "length";
            break;
        }
        if use_mtp {
            let (d, m) = (sess.mtp.as_mut().unwrap(), sess.model.as_mut().unwrap());
            feed.refill(d, m, sess.experts.as_mut(), tok);
        } else {
            logits = sess.model.as_mut().expect("general model").forward(&[tok], sess.experts.as_mut());
        }
    }
    if use_mtp {
        feed.finish(sess.mtp.as_mut().unwrap(), sess.model.as_mut().unwrap());
    }
    if alive {
        scanner.finish(emit);
    }
    let prefill_cache = stats_delta(cache_prefill, cache0);
    let decode_cache = stats_delta(sess.experts.stats(), cache_prefill);

    // The cache covers the prompt plus every generated token that was actually
    // forwarded; the last sampled token never is, which is what makes the next
    // request's prefix match land one token early and still be exact.
    let mut ctx_ids = ids.to_vec();
    if !gen_ids.is_empty() {
        ctx_ids.extend_from_slice(&gen_ids[..gen_ids.len() - 1]);
    }
    if let Some(dir) = std::env::var_os("WEAVER_SERVE_TRACE") {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let text = String::from_utf8_lossy(&sess.tk.decode_bytes(&gen_ids)).to_string();
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("gen-{n:04}.txt")), text);
    }
    let parked = sess.take_cache();
    debug_assert_eq!(
        parked.len(),
        ctx_ids.len(),
        "cache and stored context disagree"
    );
    // Most recent first; a cache whose context is a prefix of this one is now
    // redundant (this one resumes everything it could), so it is dropped.
    sess.parked.retain(|p| !(p.ctx.len() <= ctx_ids.len() && ctx_ids[..p.ctx.len()] == p.ctx[..]));
    sess.parked.insert(
        0,
        Parked {
            cache: parked,
            ctx: ctx_ids,
            prompt_len: ids.len(),
            snap,
            sys_len: if sys_snap.is_empty() { 0 } else { sys_len },
            sys_snap,
        },
    );
    // Evict the smallest conversation first, not the oldest: the agent's
    // main thread is usually the longest, while title/summary side requests
    // are short. Truncating the oldest is what let a side request push the
    // main thread out and force a full re-prefill next turn.
    while sess.parked.len() > PARKED_MAX {
        let mut victim = sess.parked.len() - 1;
        let mut best = sess.parked[victim].ctx.len();
        for (idx, p) in sess.parked.iter().enumerate() {
            if idx != 0 && p.ctx.len() < best {
                best = p.ctx.len();
                victim = idx;
            }
        }
        sess.parked.remove(victim);
    }

    let calls = scanner.calls;
    let finish = if !calls.is_empty() {
        "tool_calls"
    } else {
        finish
    };

    Ok(Outcome {
        calls,
        prompt_tokens: ids.len(),
        completion_tokens: gen_ids.len(),
        finish,
        resumed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        prefill_ms,
        prefill_cache,
        decode_cache,
    })
}

/// Counters accumulated between two snapshots of the same source.
fn stats_delta(a: PagingStats, b: PagingStats) -> PagingStats {
    PagingStats {
        hits: a.hits.saturating_sub(b.hits),
        ram_hits: a.ram_hits.saturating_sub(b.ram_hits),
        misses: a.misses.saturating_sub(b.misses),
        bytes_read: a.bytes_read.saturating_sub(b.bytes_read),
        wait_ns: a.wait_ns.saturating_sub(b.wait_ns),
        prefetch_issued: a.prefetch_issued.saturating_sub(b.prefetch_issued),
        prefetch_used: a.prefetch_used.saturating_sub(b.prefetch_used),
        prefetch_wasted_bytes: a.prefetch_wasted_bytes.saturating_sub(b.prefetch_wasted_bytes),
    }
}

fn completions(
    stream: &mut TcpStream,
    server: &mut Server,
    body: &[u8],
    seq: u64,
    wire: Wire,
) -> io::Result<()> {
    let parsed = match wire {
        Wire::OpenAi => parse_request(body),
        Wire::OllamaChat => parse_ollama(body, false),
        Wire::OllamaGenerate => parse_ollama(body, true),
    };
    let req = match parsed {
        Ok(r) => r,
        Err(e) if wire == Wire::OpenAi => return write_error(stream, 400, &e),
        Err(e) => return write_ollama_error(stream, 400, &e),
    };
    // Ollama's way to load a model ahead of use: a request with nothing to say.
    if wire != Wire::OpenAi && req.messages.is_empty() {
        return match server.session(req.model.as_deref()) {
            Ok(sess) => {
                let model = ollama_name(&sess.name);
                let body = if wire == Wire::OllamaChat {
                    format!(
                        "{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":\"\"}},\"done_reason\":\"load\",\"done\":true}}",
                        quote(&model),
                        quote(&iso_now())
                    )
                } else {
                    format!(
                        "{{\"model\":{},\"created_at\":{},\"response\":\"\",\"done_reason\":\"load\",\"done\":true}}",
                        quote(&model),
                        quote(&iso_now())
                    )
                };
                write_json(stream, 200, &body)
            }
            Err(e) => write_ollama_error(stream, 500, &e),
        };
    }
    let fail = |stream: &mut TcpStream, status: u16, e: &str| {
        if wire == Wire::OpenAi {
            write_error(stream, status, e)
        } else {
            write_ollama_error(stream, status, e)
        }
    };

    // `req.model` decides which checkpoint serves this conversation. Switching
    // drops the previous one first; these models do not fit in RAM together.
    let style = {
        let idx = server.effective(req.model.as_deref());
        server.slots[idx].style
    };
    let sess = match server.session(req.model.as_deref()) {
        Ok(s) => s,
        Err(e) => return fail(stream, 500, &e),
    };

    let mut sys_ids: Option<Vec<u32>> = None;
    let prompt = if sess.ink.is_some() {
        let (head, body) = render_ink_parts(&req);
        sys_ids = Some(sess.tk.encode(&head));
        head + &body
    } else if sess.tk.chat_template.contains("Reasoning effort is set to") {
        // Qwen4's own format: the reasoning-effort system turn, its tool
        // syntax, and an empty reasoning block on past replies.
        render_qwen4(&req)
    } else {
        render_prompt(&req, sess.tk.supports_thinking(), style)
    };
    let ids = sess.tk.encode(&prompt);
    if let Some(s) = &sys_ids {
        if s.len() < 8 || s.len() >= ids.len() || !ids.starts_with(s) {
            if sess.ink.is_some() && std::env::var_os("WEAVER_SERVE_STATS").is_some() {
                eprintln!(
                    "  ink: system prefix unusable ({} tokens, prompt {}, starts {})",
                    s.len(),
                    ids.len(),
                    ids.starts_with(s)
                );
            }
            sys_ids = None;
        }
    }
    eprintln!(
        "→ request #{seq} · model {:?} · {} messages · {} tools · {} prompt tokens",
        req.model.as_deref().unwrap_or("-"),
        req.messages.len(),
        req.tools.as_ref().and_then(|t| t.as_array()).map_or(0, |a| a.len()),
        ids.len()
    );
    // WEAVER_SERVE_TRACE=<dir>: keep every rendered prompt, so consecutive
    // requests can be diffed to see why a cached prefix was or was not reused.
    if let Some(dir) = std::env::var_os("WEAVER_SERVE_TRACE") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(format!("req-{seq:04}.txt")), &prompt);
    }

    if ids.len() + 1 > sess.max_ctx {
        return fail(
            stream,
            400,
            &format!(
                "prompt is {} tokens but this server's context is {}; restart weaver serve with a larger --ctx",
                ids.len(),
                sess.max_ctx
            ),
        );
    }
    let room = sess.max_ctx - ids.len();
    let max_new = req.max_tokens.unwrap_or(sess.max_new).clamp(1, 8192).min(room);

    let params = Params {
        max_new,
        temperature: req.temperature.unwrap_or(sess.temperature),
        top_p: req.top_p.unwrap_or(sess.top_p),
        seed: req
            .seed
            .unwrap_or_else(|| now_secs().wrapping_mul(6364136223846793005).wrapping_add(seq)),
        stop: req.stop.clone(),
        types: param_types(req.tools.as_ref()),
        sys_ids,
    };
    let model_id = sess.name.clone();
    if wire != Wire::OpenAi {
        return ollama_reply(stream, sess, &ids, &params, &req, wire);
    }

    if !req.stream {
        let mut content = String::new();
        let mut reasoning = String::new();
        let outcome = {
            let mut emit = |t: &str| {
                content.push_str(t);
                true
            };
            let mut think = |t: &str| {
                reasoning.push_str(t);
                true
            };
            match generate(sess, &ids, &params, &mut emit, &mut think) {
                Ok(o) => o,
                Err(e) => return fail(stream, 500, &e),
            }
        };
        log_turn(&outcome);
        let body = format!(
            "{{\"id\":\"chatcmpl-{seq}\",\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{},\"finish_reason\":{}}}],\"usage\":{}}}",
            now_secs(),
            quote(&model_id),
            message_json(&content, &reasoning, &outcome.calls),
            quote(outcome.finish),
            usage_json(&outcome)
        );
        return write_json(stream, 200, &body);
    }

    start_sse(stream)?;
    let mut content = String::new();
    let create = now_secs();
    let id = format!("chatcmpl-{seq}");
    let meta = format!("\"id\":{},\"created\":{create},\"model\":{}", quote(&id), quote(&model_id));

    let head = format!(
        "{{{meta},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}"
    );
    if !sse(stream, &head) {
        return Ok(());
    }

    // Both sinks write to the same socket, and the borrow checker cannot see
    // that the generators call them one at a time, so the socket sits behind a
    // RefCell and the failure flag behind a Cell.
    let out = std::cell::RefCell::new(stream);
    let write_failed = std::cell::Cell::new(false);
    let mut reasoning = String::new();
    let generated = {
        let mut emit = |t: &str| {
            content.push_str(t);
            let mut s = out.borrow_mut();
            if sse_delta(&mut **s, &meta, "content", t) {
                true
            } else {
                write_failed.set(true);
                false
            }
        };
        let mut think = |t: &str| {
            reasoning.push_str(t);
            let mut s = out.borrow_mut();
            if sse_delta(&mut **s, &meta, "reasoning_content", t) {
                true
            } else {
                write_failed.set(true);
                false
            }
        };
        generate(sess, &ids, &params, &mut emit, &mut think)
    };
    let stream = out.into_inner();
    let write_failed = write_failed.get();
    let outcome = match generated {
        Ok(o) => o,
        Err(e) => {
            // The 200 is already on the wire, so the error has to travel as an
            // event rather than a status.
            let _ = sse(
                stream,
                &format!("{{\"error\":{{\"message\":{}}}}}", quote(&e)),
            );
            return Ok(());
        }
    };

    if write_failed {
        return Ok(());
    }

    if !outcome.calls.is_empty() {
        let calls: Vec<String> = outcome
            .calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                format!(
                    "{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    quote(&c.id),
                    quote(&c.name),
                    quote(&c.arguments)
                )
            })
            .collect();
        let chunk = format!(
            "{{{meta},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}",
            calls.join(",")
        );
        if !sse(stream, &chunk) {
            return Ok(());
        }
    }

    let tail = format!(
        "{{{meta},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}",
        quote(outcome.finish)
    );
    if !sse(stream, &tail) {
        return Ok(());
    }
    if req.include_usage {
        let usage = format!(
            "{{{meta},\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{}}}",
            usage_json(&outcome)
        );
        if !sse(stream, &usage) {
            return Ok(());
        }
    }
    sse(stream, "[DONE]");
    log_turn(&outcome);
    Ok(())
}

/// Which API a request came in on, and so how its answer is written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wire {
    OpenAi,
    OllamaChat,
    OllamaGenerate,
}

/// An Ollama `/api/chat` or `/api/generate` body as a chat request. Ollama
/// streams unless told not to, puts sampling under `options`, gives tool-call
/// arguments as objects, and `/api/generate` sends one prompt (plus `system`).
fn parse_ollama(body: &[u8], generate: bool) -> Result<ChatRequest, String> {
    let text = std::str::from_utf8(body).map_err(|_| "body is not UTF-8".to_string())?;
    let root = Json::parse(text).map_err(|e| format!("bad JSON: {e}"))?;
    let opt = |k: &str| root.get_path(&["options", k]);
    let mut req = ChatRequest {
        model: root.get("model").and_then(|v| v.as_str()).map(|s| s.to_string()),
        tools: root.get("tools").cloned(),
        // -1 and -2 mean "until done" / "fill the context".
        max_tokens: opt("num_predict").and_then(|v| v.as_f64()).filter(|n| *n > 0.0).map(|n| n as usize),
        temperature: opt("temperature").and_then(|v| v.as_f64()).map(|v| v as f32),
        top_p: opt("top_p").and_then(|v| v.as_f64()).map(|v| v as f32),
        seed: opt("seed").and_then(|v| v.as_u64()),
        stream: !matches!(root.get("stream"), Some(Json::Bool(false))),
        ..Default::default()
    };
    if let Some(Json::Arr(a)) = opt("stop") {
        req.stop = a.iter().filter_map(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from).collect();
    }
    let msg = |role: &str, content: String| Msg { role: role.to_string(), content, calls: Vec::new(), call_id: None };
    if generate {
        if let Some(sys) = root.get("system").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            req.messages.push(msg("system", sys.to_string()));
        }
        if let Some(p) = root.get("prompt").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            req.messages.push(msg("user", p.to_string()));
        }
        // A system prompt alone has nothing to answer.
        if req.messages.iter().all(|m| m.role == "system") {
            req.messages.clear();
        }
        return Ok(req);
    }
    for m in root.get("messages").and_then(|v| v.as_array()).into_iter().flatten() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let calls = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .enumerate()
                    .filter_map(|(i, c)| {
                        let f = c.get("function")?;
                        let name = f.get("name")?.as_str()?.to_string();
                        let arguments = match f.get("arguments") {
                            Some(Json::Str(s)) => s.clone(),
                            Some(v) => dump(v),
                            None => "{}".into(),
                        };
                        Some(Call { id: format!("call_{i}"), name, arguments })
                    })
                    .collect()
            })
            .unwrap_or_default();
        req.messages.push(Msg {
            role: role.to_string(),
            content: m.get("content").map(content_text).unwrap_or_default(),
            calls,
            call_id: None,
        });
    }
    Ok(req)
}

/// The name Ollama clients show and send back: the checkpoint and a tag.
fn ollama_name(id: &str) -> String {
    format!("{id}:latest")
}

/// UTC now as RFC 3339, the timestamp Ollama puts on every reply.
fn iso_now() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    iso_time(t.as_secs(), t.subsec_nanos())
}

fn iso_time(secs: u64, nanos: u32) -> String {
    // Days to a civil date (Howard Hinnant's algorithm), no dependencies.
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{nanos:09}Z",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    )
}

fn write_ollama_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    write_json(stream, status, &format!("{{\"error\":{}}}", quote(message)))
}

/// Bytes a checkpoint takes on disk, for `/api/tags`.
fn slot_bytes(s: &Slot) -> u64 {
    fn walk(p: &std::path::Path) -> u64 {
        match std::fs::metadata(p) {
            Ok(m) if m.is_file() => m.len(),
            Ok(m) if m.is_dir() => std::fs::read_dir(p)
                .map(|it| it.flatten().map(|e| walk(&e.path())).sum())
                .unwrap_or(0),
            _ => 0,
        }
    }
    [&s.model, &s.dense, &s.experts].iter().filter_map(|p| p.as_deref()).map(walk).sum()
}

fn ollama_details() -> &'static str {
    "{\"format\":\"weaver\",\"family\":\"\",\"families\":null,\"parameter_size\":\"\",\"quantization_level\":\"Q4\"}"
}

fn ollama_model_entry(s: &Slot, extra: &str) -> String {
    let name = ollama_name(&s.id);
    format!(
        "{{\"name\":{},\"model\":{},\"modified_at\":{},\"size\":{},\"digest\":\"\",\"details\":{}{extra}}}",
        quote(&name),
        quote(&name),
        quote(&iso_now()),
        slot_bytes(s),
        ollama_details()
    )
}

fn ollama_tags(server: &Server) -> String {
    let items: Vec<String> = server.slots.iter().map(|s| ollama_model_entry(s, "")).collect();
    format!("{{\"models\":[{}]}}", items.join(","))
}

fn ollama_ps(server: &Server) -> String {
    let items: Vec<String> = server
        .resident
        .map(|r| &server.slots[r])
        .into_iter()
        .map(|s| ollama_model_entry(s, ",\"expires_at\":\"2100-01-01T00:00:00Z\",\"size_vram\":0"))
        .collect();
    format!("{{\"models\":[{}]}}", items.join(","))
}

/// `/api/show`: what clients read from it is the context length and whether
/// the model takes tools.
fn ollama_show(stream: &mut TcpStream, server: &mut Server, body: &[u8]) -> io::Result<()> {
    let want = std::str::from_utf8(body)
        .ok()
        .and_then(|t| Json::parse(t).ok())
        .and_then(|j| j.get("model").or_else(|| j.get("name")).and_then(|v| v.as_str()).map(String::from));
    let idx = server.pick(want.as_deref());
    let s = &server.slots[idx];
    let body = format!(
        "{{\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"\",\"details\":{},\"model_info\":{{\"general.architecture\":\"weaver\",\"weaver.context_length\":{}}},\"capabilities\":[\"completion\",\"tools\"],\"modified_at\":{}}}",
        ollama_details(),
        s.ctx,
        quote(&iso_now())
    );
    write_json(stream, 200, &body)
}

/// The timing and count fields Ollama ends every answer with (nanoseconds).
fn ollama_stats(o: &Outcome) -> String {
    let ns = |ms: f64| (ms.max(0.0) * 1e6) as u64;
    format!(
        "\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":{},\"eval_count\":{},\"eval_duration\":{}",
        ns(o.elapsed_ms),
        o.prompt_tokens,
        ns(o.prefill_ms),
        o.completion_tokens,
        ns(o.elapsed_ms - o.prefill_ms)
    )
}

/// Tool calls as Ollama writes them: arguments as an object.
fn ollama_calls(calls: &[Call]) -> String {
    let items: Vec<String> = calls
        .iter()
        .map(|c| {
            let args = Json::parse(&c.arguments).map(|j| dump(&j)).unwrap_or_else(|_| quote(&c.arguments));
            format!("{{\"function\":{{\"name\":{},\"arguments\":{args}}}}}", quote(&c.name))
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// Generate and answer in Ollama's shape: one JSON object, or with `stream`
/// (Ollama's default) one object per line as text arrives, then a closing
/// object with `done: true` and the run's numbers.
fn ollama_reply(
    stream: &mut TcpStream,
    sess: &mut Session,
    ids: &[u32],
    params: &Params,
    req: &ChatRequest,
    wire: Wire,
) -> io::Result<()> {
    let model = ollama_name(&sess.name);
    let chat = wire == Wire::OllamaChat;
    // The text-bearing part of one line: answer text or reasoning.
    let piece = |text: &str, thinking: bool| -> String {
        let (c, t) = if thinking { ("", text) } else { (text, "") };
        if chat {
            let think = if t.is_empty() { String::new() } else { format!(",\"thinking\":{}", quote(t)) };
            format!("\"message\":{{\"role\":\"assistant\",\"content\":{}{think}}}", quote(c))
        } else {
            let think = if t.is_empty() { String::new() } else { format!(",\"thinking\":{}", quote(t)) };
            format!("\"response\":{}{think}", quote(c))
        }
    };
    let head = |stream: &mut TcpStream| -> io::Result<()> {
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n"
        )?;
        stream.flush()
    };
    let line = |stream: &mut TcpStream, body: &str| -> bool {
        write!(stream, "{body}\n").is_ok() && stream.flush().is_ok()
    };

    if !req.stream {
        let (mut content, mut reasoning) = (String::new(), String::new());
        let outcome = {
            let mut emit = |t: &str| {
                content.push_str(t);
                true
            };
            let mut think = |t: &str| {
                reasoning.push_str(t);
                true
            };
            match generate(sess, ids, params, &mut emit, &mut think) {
                Ok(o) => o,
                Err(e) => return write_ollama_error(stream, 500, &e),
            }
        };
        log_turn(&outcome);
        let mut text = piece(&content, false);
        if !reasoning.is_empty() {
            // Both fields in one object: put the reasoning beside the answer.
            text = if chat {
                text.trim_end_matches('}').to_string() + &format!(",\"thinking\":{}}}", quote(&reasoning))
            } else {
                text + &format!(",\"thinking\":{}", quote(&reasoning))
            };
        }
        if chat && !outcome.calls.is_empty() {
            text = text.trim_end_matches('}').to_string() + &format!(",\"tool_calls\":{}}}", ollama_calls(&outcome.calls));
        }
        let body = format!(
            "{{\"model\":{},\"created_at\":{},{text},\"done_reason\":{},\"done\":true,{}}}",
            quote(&model),
            quote(&iso_now()),
            quote(outcome.finish),
            ollama_stats(&outcome)
        );
        return write_json(stream, 200, &body);
    }

    head(stream)?;
    let out = std::cell::RefCell::new(stream);
    let failed = std::cell::Cell::new(false);
    // Both sinks write to the one socket; the generator calls them one at a
    // time, so the socket sits behind a RefCell and the failure flag a Cell.
    let send = |t: &str, thinking: bool| -> bool {
        let body = format!(
            "{{\"model\":{},\"created_at\":{},{},\"done\":false}}",
            quote(&model),
            quote(&iso_now()),
            piece(t, thinking)
        );
        let ok = line(&mut out.borrow_mut(), &body);
        if !ok {
            failed.set(true);
        }
        ok
    };
    let generated = {
        let mut answer = |t: &str| send(t, false);
        let mut think = |t: &str| send(t, true);
        generate(sess, ids, params, &mut answer, &mut think)
    };
    let stream = out.into_inner();
    let outcome = match generated {
        Ok(o) => o,
        Err(e) => {
            let _ = line(stream, &format!("{{\"error\":{}}}", quote(&e)));
            return Ok(());
        }
    };
    if failed.get() {
        return Ok(());
    }
    let mut last = piece("", false);
    if chat && !outcome.calls.is_empty() {
        last = last.trim_end_matches('}').to_string() + &format!(",\"tool_calls\":{}}}", ollama_calls(&outcome.calls));
    }
    let tail = format!(
        "{{\"model\":{},\"created_at\":{},{last},\"done_reason\":{},\"done\":true,{}}}",
        quote(&model),
        quote(&iso_now()),
        quote(outcome.finish),
        ollama_stats(&outcome)
    );
    line(stream, &tail);
    log_turn(&outcome);
    Ok(())
}

fn log_turn(o: &Outcome) {
    let decode_ms = (o.elapsed_ms - o.prefill_ms).max(0.0);
    let tps = if decode_ms > 0.0 && o.completion_tokens > 1 {
        (o.completion_tokens - 1) as f64 * 1000.0 / decode_ms
    } else {
        0.0
    };
    eprintln!(
        "  {} + {} tokens · resumed {} · prefill {} tokens in {:.0} ms · decode {:.1} tok/s · {:.0} ms · {}{}",
        o.prompt_tokens,
        o.completion_tokens,
        o.resumed,
        o.prompt_tokens - o.resumed,
        o.prefill_ms,
        tps,
        o.elapsed_ms,
        o.finish,
        if o.calls.is_empty() {
            String::new()
        } else {
            format!(" · {} call(s)", o.calls.len())
        }
    );
    // `WEAVER_SERVE_STATS=1`: what the pager saw, split the way the token rate
    // is split. Prefill on a cold turn is all misses; the decode line is the
    // number that says whether a long context is actually affordable.
    if std::env::var_os("WEAVER_SERVE_STATS").is_some() {
        for (label, s, tokens) in [
            ("prefill", &o.prefill_cache, o.prompt_tokens.saturating_sub(o.resumed)),
            ("decode", &o.decode_cache, o.completion_tokens.saturating_sub(1)),
        ] {
            let n = s.accesses();
            let mib = s.bytes_read as f64 / (1 << 20) as f64;
            let per_tok = if tokens > 0 { mib / tokens as f64 } else { 0.0 };
            eprintln!(
                "  cache {label}: requests={n} hits={} ram={} disk={} hit_rate={:.4} read={:.1} MiB ({:.1} MiB/tok) wait={:.0} ms",
                s.hits,
                s.ram_hits,
                s.misses,
                s.cache_hit_rate(),
                mib,
                per_tok,
                s.wait_ns as f64 / 1e6
            );
        }
        if crate::cpu_experts::enabled() {
            let (n, calls, ns) = crate::cpu_experts::counts();
            eprintln!(
                "  cpu experts (process total): {n} experts in {calls} layer calls, {:.0} ms ({:.3} ms/call)",
                ns as f64 / 1e6,
                ns as f64 / 1e6 / calls.max(1) as f64
            );
        }
    }
}

fn message_json(content: &str, reasoning: &str, calls: &[Call]) -> String {
    let thinking = if reasoning.is_empty() {
        String::new()
    } else {
        format!(",\"reasoning_content\":{}", quote(reasoning))
    };
    if calls.is_empty() {
        return format!(
            "{{\"role\":\"assistant\",\"content\":{}{thinking}}}",
            quote(content)
        );
    }
    let calls: Vec<String> = calls
        .iter()
        .map(|c| {
            format!(
                "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                quote(&c.id),
                quote(&c.name),
                quote(&c.arguments)
            )
        })
        .collect();
    format!(
        "{{\"role\":\"assistant\",\"content\":{},\"tool_calls\":[{}]}}",
        if content.is_empty() {
            "null".to_string()
        } else {
            quote(content)
        },
        calls.join(",")
    )
}

fn usage_json(o: &Outcome) -> String {
    format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
        o.prompt_tokens,
        o.completion_tokens,
        o.prompt_tokens + o.completion_tokens
    )
}

// ---------------------------------------------------------------------------
// JSON output
// ---------------------------------------------------------------------------

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn dump(j: &Json) -> String {
    match j {
        Json::Null => "null".to_string(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Json::Str(s) => quote(s),
        Json::Arr(a) => {
            let items: Vec<String> = a.iter().map(dump).collect();
            format!("[{}]", items.join(","))
        }
        Json::Obj(o) => {
            let items: Vec<String> = o
                .iter()
                .map(|(k, v)| format!("{}:{}", quote(k), dump(v)))
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ollama_chat_body_becomes_a_chat_request() {
        let body = br#"{"model":"qwen:latest","messages":[
            {"role":"system","content":"Be brief."},
            {"role":"user","content":"Weather?"},
            {"role":"assistant","content":"","tool_calls":[{"function":{"name":"weather","arguments":{"city":"Oslo"}}}]},
            {"role":"tool","content":"cold"}],
            "options":{"temperature":0.2,"top_p":0.5,"seed":7,"num_predict":64,"stop":["END",""]},
            "tools":[{"type":"function","function":{"name":"weather"}}]}"#;
        let r = parse_ollama(body, false).unwrap();
        assert_eq!(r.model.as_deref(), Some("qwen:latest"));
        assert!(r.stream, "Ollama streams unless told not to");
        assert_eq!((r.temperature, r.top_p, r.seed, r.max_tokens), (Some(0.2), Some(0.5), Some(7), Some(64)));
        assert_eq!(r.stop, vec!["END".to_string()]);
        assert_eq!(r.messages.len(), 4);
        assert_eq!(r.messages[2].calls.len(), 1);
        assert_eq!(r.messages[2].calls[0].name, "weather");
        assert_eq!(r.messages[2].calls[0].arguments, r#"{"city":"Oslo"}"#);
        assert!(r.tools.is_some());
        // `num_predict: -1` means no limit, and `stream: false` is honoured.
        let r = parse_ollama(br#"{"messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"num_predict":-1}}"#, false).unwrap();
        assert!(!r.stream);
        assert_eq!(r.max_tokens, None);
    }

    #[test]
    fn an_ollama_generate_body_is_a_system_and_a_user_turn() {
        let r = parse_ollama(br#"{"model":"m","prompt":"Why?","system":"Short."}"#, true).unwrap();
        let roles: Vec<&str> = r.messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user"]);
        assert_eq!(r.messages[1].content, "Why?");
        // No prompt: Ollama's "load the model" request, answered without generating.
        assert!(parse_ollama(br#"{"model":"m"}"#, true).unwrap().messages.is_empty());
        assert!(parse_ollama(br#"{"model":"m","system":"x"}"#, true).unwrap().messages.is_empty());
        assert!(parse_ollama(br#"{"model":"m","messages":[]}"#, false).unwrap().messages.is_empty());
    }

    #[test]
    fn ollama_timestamps_are_rfc3339_utc() {
        assert_eq!(iso_time(0, 0), "1970-01-01T00:00:00.000000000Z");
        assert_eq!(iso_time(951_782_400, 5), "2000-02-29T00:00:00.000000005Z");
        assert_eq!(iso_time(1_797_035_445, 123_456_789), "2026-12-12T00:30:45.123456789Z");
    }

    #[test]
    fn ollama_tool_calls_carry_arguments_as_objects() {
        let calls = [Call { id: "call_0".into(), name: "f".into(), arguments: r#"{"a":1}"#.into() }];
        assert_eq!(ollama_calls(&calls), r#"[{"function":{"name":"f","arguments":{"a":1}}}]"#);
        // Arguments that are not JSON travel as a string rather than breaking the reply.
        let bad = [Call { id: "x".into(), name: "f".into(), arguments: "not json".into() }];
        assert_eq!(ollama_calls(&bad), r#"[{"function":{"name":"f","arguments":"not json"}}]"#);
    }

    fn req(body: &str) -> ChatRequest {
        parse_request(body.as_bytes()).unwrap()
    }

    const TOOLS: &str = r#"[{"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}}]"#;

    #[test]
    fn xml_style_puts_tools_first_and_parses_calls_back() {
        let r = req(&format!(
            r#"{{"messages":[{{"role":"system","content":"be brief"}},{{"role":"user","content":"read a"}}],"tools":{TOOLS}}}"#
        ));
        let p = render_xml(&r, true);
        assert!(p.starts_with("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"function\": {\"description\": \"Read a file\""), "{p}");
        assert!(p.contains("</IMPORTANT>\n\nbe brief<|im_end|>\n<|im_start|>user\nread a<|im_end|>\n"), "{p}");
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{p}");

        // What the model writes, scanned back into a structured call. A string
        // parameter that looks like a number stays a string; an integer is typed.
        let mut sc = Scanner::new(Vec::new());
        sc.types = param_types(r.tools.as_ref());
        let mut out = String::new();
        let gen = "Reading it.\n\n<tool_call>\n<function=read>\n<parameter=path>\n007\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>";
        sc.feed(gen, &mut |t| { out.push_str(t); true });
        sc.finish(&mut |t| { out.push_str(t); true });
        assert_eq!(sc.calls.len(), 1);
        assert_eq!(sc.calls[0].name, "read");
        assert_eq!(sc.calls[0].arguments, r#"{"path":"007","limit":20}"#);
        assert_eq!(out.trim(), "Reading it.");
    }

    #[test]
    fn xml_assistant_turn_before_a_user_followup_keeps_the_cached_prefix() {
        // Turn 1: the server's generation prompt plus what it wrote.
        let step1 = req(&format!(
            r#"{{"messages":[{{"role":"system","content":"sys"}},{{"role":"user","content":"explain"}}],"tools":{TOOLS}}}"#
        ));
        let gen = "The expert cache is in paged.rs.";
        let cached = format!("{}{}", render_xml(&step1, true), gen);
        // Turn 2: the harness resends the reply and a *user* follow-up. The
        // assistant turn now sits before the last user message, but it still
        // has to render the same empty reasoning block the generation prompt
        // left, or the cache misses at the first assistant token.
        let step2 = req(&format!(
            r#"{{"messages":[{{"role":"system","content":"sys"}},{{"role":"user","content":"explain"}},{{"role":"assistant","content":"{gen}"}},{{"role":"user","content":"which file?"}}],"tools":{TOOLS}}}"#
        ));
        let p2 = render_xml(&step2, true);
        assert!(p2.starts_with(&cached), "\n--cached--\n{cached}\n--next--\n{p2}");
    }

    #[test]
    fn xml_keeps_a_reasoning_block_the_harness_supplied() {
        let think = format!("{}\nwhy{}\nanswer", THINK_OPEN, THINK_CLOSE);
        let r = req(&format!(
            r#"{{"messages":[{{"role":"system","content":"sys"}},{{"role":"user","content":"q"}},{{"role":"assistant","content":{}}},{{"role":"user","content":"next"}}],"tools":{TOOLS}}}"#,
            quote(&think)
        ));
        let p = render_xml(&r, true);
        assert!(
            p.contains(&format!("<|im_start|>assistant\n{think}<|im_end|>")),
            "{p}"
        );
        assert!(
            !p.contains(&format!(
                "assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n{THINK_OPEN}"
            )),
            "{p}"
        );
    }

    #[test]
    fn xml_tool_chain_rerenders_its_own_generation() {
        // Step 1: the prompt the server sends, plus what the model generated.
        let step1 = req(&format!(
            r#"{{"messages":[{{"role":"system","content":"sys"}},{{"role":"user","content":"read a"}}],"tools":{TOOLS}}}"#
        ));
        let gen = "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
        let cached = format!("{}{}", render_xml(&step1, true), gen);
        // Step 2: the harness sends the call back with its result.
        let step2 = req(&format!(
            r#"{{"messages":[{{"role":"system","content":"sys"}},{{"role":"user","content":"read a"}},{{"role":"assistant","content":"","tool_calls":[{{"id":"c0","type":"function","function":{{"name":"read","arguments":"{{\"path\":\"a\"}}"}}}}]}},{{"role":"tool","tool_call_id":"c0","content":"hello"}},{{"role":"tool","tool_call_id":"c1","content":"world"}}],"tools":{TOOLS}}}"#
        ));
        let p2 = render_xml(&step2, true);
        // Everything the model already saw and wrote is an exact prefix, so the
        // KV cache carries over and only the tool results are new.
        assert!(p2.starts_with(&cached), "\n--cached--\n{cached}\n--next--\n{p2}");
        assert!(p2.contains("</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nhello\n</tool_response>\n<tool_response>\nworld\n</tool_response><|im_end|>\n"), "{p2}");
    }

    #[test]
    fn tool_order_does_not_move_the_prefix() {
        let a = req(r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"zeta","description":"z"}},{"type":"function","function":{"name":"alpha","description":"a"}}]}"#);
        let b = req(r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"alpha","description":"a"}},{"type":"function","function":{"name":"zeta","description":"z"}}]}"#);
        assert_eq!(render_chatml(&a, false), render_chatml(&b, false));
        assert_eq!(render_xml(&a, false), render_xml(&b, false));
    }

    #[test]
    fn argument_key_order_does_not_move_the_prefix() {
        let a = req(r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c0","type":"function","function":{"name":"f","arguments":"{\"b\":1,\"a\":2}"}}]}]}"#);
        let b = req(r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c0","type":"function","function":{"name":"f","arguments":"{\"a\":2,\"b\":1}"}}]}]}"#);
        assert_eq!(render_chatml(&a, false), render_chatml(&b, false));
        assert_eq!(render_xml(&a, false), render_xml(&b, false));
    }

    #[test]
    fn renders_plain_chatml() {
        let r = req(
            r#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(
            render_chatml(&r, false),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn renders_tools_into_the_system_turn_and_parses_calls() {
        let body = r#"{"messages":[
            {"role":"system","content":"be brief"},
            {"role":"user","content":"list files"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}}]},
            {"role":"tool","content":"a.txt"}
        ],"tools":[{"type":"function","function":{"name":"bash","description":"run","parameters":{"type":"object"}}}]}"#;
        let r = req(body);
        let p = render_chatml(&r, false);
        assert!(p.contains("# Tools"));
        assert!(p.contains(r#"{"function":{"description":"run","name":"bash","parameters":{"type":"object"}},"type":"function"}"#));
        assert!(p.contains(
            "<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}\n</tool_call>"
        ));
        assert!(p.contains("<tool_response>\na.txt\n</tool_response>"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn closes_the_reasoning_block_for_models_that_have_one() {
        let r = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        assert!(render_chatml(&r, true)
            .ends_with("<|im_start|>assistant\n\u{3c}think\u{3e}\n\n\u{3c}/think\u{3e}\n\n"));
    }

    #[test]
    fn scanner_turns_tool_call_blocks_into_calls() {
        let mut s = Scanner::new(Vec::new());
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed(
            "Sure.\n\u{3c}tool_call\u{3e}\n{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}\n\u{3c}/tool_call\u{3e}",
            &mut emit,
        );
        s.finish(&mut emit);
        assert_eq!(out, "Sure.\n");
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].name, "read");
        assert_eq!(s.calls[0].arguments, "{\"path\":\"a\"}");
    }

    #[test]
    fn scanner_survives_a_marker_split_across_chunks() {
        let mut s = Scanner::new(Vec::new());
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        for piece in [
            "Hel",
            "lo <tool",
            "_call>\n{\"name\":\"x\"",
            ",\"arguments\":{}}\n</tool",
            "_call>",
        ] {
            s.feed(piece, &mut emit);
        }
        s.finish(&mut emit);
        assert_eq!(out, "Hello ");
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].name, "x");
    }

    #[test]
    fn scanner_honours_stop_sequences() {
        let mut s = Scanner::new(vec!["\n\n".to_string()]);
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed("one\n", &mut emit);
        s.feed("two\n\nthree", &mut emit);
        assert!(s.stopped);
        assert_eq!(out, "one\ntwo");
    }

    #[test]
    fn scanner_drops_reasoning() {
        let mut s = Scanner::new(Vec::new());
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed("pre \u{3c}think\u{3e}secret", &mut emit);
        s.feed(" stuff\u{3c}/think\u{3e}answer", &mut emit);
        s.finish(&mut emit);
        assert_eq!(out, "pre answer");
    }

    #[test]
    fn scanner_streams_reasoning_to_the_think_sink() {
        let mut think = String::new();
        let mut sink = |t: &str| {
            think.push_str(t);
            true
        };
        let mut s = Scanner::new(Vec::new());
        s.reason = Some(&mut sink);
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed("pre \u{3c}think\u{3e}sec", &mut emit);
        s.feed("ret\u{3c}/think\u{3e}answer", &mut emit);
        s.finish(&mut emit);
        drop(s);
        drop(emit);
        assert_eq!(out, "pre answer");
        drop(sink);
        assert_eq!(think, "secret");
    }

    #[test]
    fn scanner_survives_a_marker_split_after_the_first_character() {
        let mut s = Scanner::new(Vec::new());
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed("\u{3c}", &mut emit);
        s.feed(
            "tool_call>{\"name\":\"x\",\"arguments\":{}}\u{3c}/tool_call\u{3e}",
            &mut emit,
        );
        s.finish(&mut emit);
        assert_eq!(out, "");
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].name, "x");
    }

    #[test]
    fn scanner_parses_a_bare_function_block() {
        let mut s = Scanner::new(Vec::new());
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed("\n\u{3c}function=get_time\u{3e}\n", &mut emit);
        s.feed("\u{3c}/function\u{3e}\n", &mut emit);
        s.finish(&mut emit);
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].name, "get_time");
        assert_eq!(s.calls[0].arguments, "{}");
    }

    #[test]
    fn scanner_keeps_text_that_looks_like_a_tag_prefix() {
        let mut s = Scanner::new(Vec::new());
        let mut out = String::new();
        let mut emit = |t: &str| {
            out.push_str(t);
            true
        };
        s.feed("a <too", &mut emit);
        s.feed("l box", &mut emit);
        s.finish(&mut emit);
        assert_eq!(out, "a <tool box");
    }

    #[test]
    fn parses_parts_and_null_content() {
        let r = req(
            r#"{"messages":[
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"assistant","content":null}
        ]}"#,
        );
        assert_eq!(r.messages[0].content, "ab");
        assert_eq!(r.messages[1].content, "");
    }

    #[test]
    fn rejects_missing_messages() {
        assert!(parse_request(br#"{"model":"x"}"#).is_err());
        assert!(parse_request(b"not json").is_err());
    }

    /// The 35B's geometry: 40 layers, 10 full attention (2 KV heads x 256) and
    /// 30 GatedDeltaNet layers with a fixed 2.1 MiB state each.
    fn ornith_geometry() -> KvGeometry {
        let linear = 32 * 128 * 128 + 3 * (2 * 16 * 128 + 32 * 128);
        KvGeometry {
            elements_per_token: 10 * 2 * 2 * 256,
            fixed_elements: 30 * linear,
            full_layers: 10,
            linear_layers: 30,
        }
    }

    #[test]
    fn a_100k_capable_packed_model_plans_100k() {
        let geo = ornith_geometry();
        let budget = packed_kv_budget(&geo, 262_144, KvWidth::I8, 8 << 30);
        assert_eq!(geo.max_ctx(budget, KvWidth::I8), LONG_CTX_TARGET);
    }

    #[test]
    fn a_packed_model_below_the_target_keeps_the_expert_cache_budget() {
        // The 30B: 48 full-attention layers, 4 KV heads x 128, no GDN state.
        let geo = KvGeometry {
            elements_per_token: 48 * 2 * 4 * 128,
            fixed_elements: 0,
            full_layers: 48,
            linear_layers: 0,
        };
        let budget = packed_kv_budget(&geo, 40_960, KvWidth::I8, 8 << 30);
        assert_eq!(budget, PACKED_KV_BUDGET);
        assert!(geo.max_ctx(budget, KvWidth::I8) < LONG_CTX_TARGET);
    }

    #[test]
    fn json_output_escapes_control_and_quotes() {
        assert_eq!(quote("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        let j = Json::parse(r#"{"a":[1,2.5],"b":true,"c":null}"#).unwrap();
        assert_eq!(dump(&j), r#"{"a":[1,2.5],"b":true,"c":null}"#);
    }
}
