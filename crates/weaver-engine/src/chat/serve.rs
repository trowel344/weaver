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

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use weaver_model::json::Json;

use super::Session;
use crate::gen::{resume_prefix, sample, GenConfig, Rng};

/// Both limits exist so a harness cannot wedge the server: an idle connection
/// must not block the accept loop, and a body larger than any real conversation
/// is a mistake worth reporting rather than buffering.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 32 * 1024 * 1024;

const CALL_OPEN: &str = "\u{3c}tool_call\u{3e}";
const CALL_CLOSE: &str = "\u{3c}/tool_call\u{3e}";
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

    eprintln!("weaver serve · http://{addr}/v1 · {} checkpoints", server.slots.len());
    for slot in &server.slots {
        eprintln!("  {:<28} {:>7} tokens", slot.id, slot.ctx);
    }
    eprintln!("  openai-compatible · one model resident at a time, swapped on request");

    // Load the default up front so the first request does not pay for it.
    let default = server.pick(None);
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
        ("GET", "/health") | ("GET", "/") => write_json(stream, 200, "{\"status\":\"ok\"}"),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            completions(stream, server, &req.body, seq)
        }
        ("OPTIONS", _) => write_json(stream, 200, "{}"),
        ("GET", _) | ("POST", _) => {
            write_error(stream, 404, "no such endpoint; try /v1/chat/completions")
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
    session: Option<Session>,
}

struct Server {
    opts: super::Opts,
    slots: Vec<Slot>,
    resident: Option<usize>,
}

impl Server {
    fn new(opts: super::Opts) -> Result<Server, String> {
        let mut slots: Vec<Slot> = Vec::new();
        for e in super::tui::discover(&opts) {
            if e.custom || e.path.as_os_str().is_empty() {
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

        if slots.is_empty() {
            return Err("no checkpoints found; pass --model DIR".into());
        }
        Ok(Server {
            opts,
            slots,
            resident: None,
        })
    }

    /// Which slot a request means. An unknown id falls back to the default, so
    /// a harness that has the model name slightly wrong still gets an answer
    /// instead of a 404.
    fn pick(&self, want: Option<&str>) -> usize {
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
            self.slots[prev].session = None;
        }
        let s = session_for(&self.slots[idx], &self.opts)?;
        self.slots[idx].ctx = s.max_ctx;
        self.slots[idx].session = Some(s);
        self.resident = Some(idx);
        Ok(())
    }

    fn session(&mut self, want: Option<&str>) -> Result<&mut Session, String> {
        let idx = self.pick(want);
        self.load(idx)?;
        Ok(self.slots[idx].session.as_mut().unwrap())
    }
}

fn slot_dir<'a>(
    model: &'a Option<std::path::PathBuf>,
    dense: &'a Option<std::path::PathBuf>,
) -> Option<&'a std::path::Path> {
    dense.as_deref().or(model.as_deref())
}

/// The context to ask for: the checkpoint's own limit, reduced to what the box
/// can hold.
///
/// Weights are mmapped and largely resident on the GPU, so they do not come out
/// of the host budget here -- the engine reads `MemAvailable` after loading and
/// picks the widest cache width the remainder allows. This only has to keep the
/// request from being hopeless, and [`suggested_ctx`] catches the rest.
fn planned_ctx(dir: Option<&std::path::Path>, near_max: usize, packed: bool) -> usize {
    // A packed checkpoint's expert pager allocates staging buffers on top of the
    // KV cache, sized from VRAM, and none of that is visible to the pre-load
    // budget. Asking for a near-max window there does not fail cleanly: the
    // kernel kills the process mid-prefill. So the cache is kept small instead.
    const PACKED_KV_BUDGET: u64 = 1_610_612_736; // 1.5 GiB

    let Some(dir) = dir else {
        return near_max;
    };
    let Ok(cfg) = crate::cfg::ArchConfig::from_dir(dir) else {
        return near_max;
    };
    let geo = crate::budget::KvGeometry::of(&cfg);
    let Some(mem) = crate::budget::Memory::from_host() else {
        return near_max;
    };
    let budget = if packed {
        mem.free_for_kv().min(PACKED_KV_BUDGET)
    } else {
        mem.free_for_kv()
    };
    let width = if packed {
        crate::attn::KvWidth::F32
    } else {
        crate::attn::KvWidth::BF16
    };
    let cap = geo.max_ctx(budget, width);
    near_max.min(cap).max(512)
}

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
            Some(Json::Str(s)) => s.clone(),
            Some(other) => dump(other),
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
fn tools_section(tools: &Json) -> String {
    let mut out = String::new();
    out.push_str(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for t in tools.as_array().unwrap_or(&[]) {
        out.push('\n');
        out.push_str(&dump(t));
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
/// turn always closes the block empty: an agent wants the answer, and a
/// reasoning trace would only burn the token budget and confuse the harness.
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
    format!(
        "{{\"name\":{},\"arguments\":{}}}",
        quote(name),
        if arguments.trim().is_empty() {
            "{}"
        } else {
            arguments
        }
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
}

struct Outcome {
    calls: Vec<Call>,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish: &'static str,
    resumed: usize,
    elapsed_ms: f64,
}

#[derive(Clone, Copy)]
enum Hit {
    Call,
    Think,
    Stop,
}

/// Turns the model's raw text into streamed answer content plus tool calls.
///
/// Two things cannot be streamed as they arrive: a `<tool_call>` block, which a
/// harness must receive as structured `tool_calls` rather than prose, and a
/// short suffix that might still grow into the start of such a block, a
/// reasoning tag, or a stop sequence. Both are held in `buf` until they resolve.
struct Scanner {
    buf: String,
    calls: Vec<Call>,
    in_call: bool,
    in_think: bool,
    stops: Vec<String>,
    stopped: bool,
}

impl Scanner {
    fn new(stops: Vec<String>) -> Scanner {
        Scanner {
            buf: String::new(),
            calls: Vec::new(),
            in_call: false,
            in_think: false,
            stops,
            stopped: false,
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
                        self.buf.drain(..p + THINK_CLOSE.len());
                        self.in_think = false;
                        continue;
                    }
                    None => {
                        // Reasoning never reaches the wire, so the buffer only
                        // has to keep enough to recognise a split closing tag.
                        let keep = THINK_CLOSE.len() - 1;
                        if last {
                            self.buf.clear();
                        } else if self.buf.len() > keep {
                            let cut = floor_boundary(&self.buf, self.buf.len() - keep);
                            self.buf.drain(..cut);
                        }
                        return true;
                    }
                }
            }
            if self.in_call {
                match self.buf.find(CALL_CLOSE) {
                    Some(p) => {
                        let block = self.buf[..p].to_string();
                        self.buf.drain(..p + CALL_CLOSE.len());
                        self.push_call(&block);
                        self.in_call = false;
                        continue;
                    }
                    None => {
                        if last {
                            let block = std::mem::take(&mut self.buf);
                            self.push_call(&block);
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
                        Hit::Call => self.in_call = true,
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
        let patterns = [CALL_OPEN, THINK_OPEN, THINK_CLOSE];
        let longest = patterns
            .iter()
            .map(|p| p.len())
            .chain(self.stops.iter().map(|s| s.len()))
            .max()
            .unwrap_or(0);
        let max = longest.min(self.buf.len());
        for n in (1..max).rev() {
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
        let Ok(j) = Json::parse(block) else {
            return;
        };
        let name = j.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() {
            return;
        }
        let arguments = match j.get("arguments") {
            Some(Json::Str(s)) => s.clone(),
            Some(other) => dump(other),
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
fn generate(
    sess: &mut Session,
    ids: &[u32],
    params: &Params,
    emit: &mut dyn FnMut(&str) -> bool,
) -> Result<Outcome, String> {
    let t0 = Instant::now();
    let resume = sess.cache.take();
    let Some(model) = sess.model.as_mut() else {
        return Err("serve does not support depth-mixed (Inkling 2) checkpoints yet; use the chat".into());
    };
    let resumed = resume_prefix(model, ids, resume);
    let mut logits = model.forward(&ids[resumed..], sess.experts.as_mut());

    let cfg = GenConfig {
        max_new: params.max_new,
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
    };
    let mut rng = Rng::new(params.seed);
    let mut scanner = Scanner::new(params.stop.clone());
    let mut gen_ids: Vec<u32> = Vec::with_capacity(params.max_new);
    let mut bytes: Vec<u8> = Vec::new();
    let mut shown = 0usize;
    let mut finish = "length";
    let mut alive = true;

    for step in 0..params.max_new {
        let tok = sample(&logits, &cfg, &mut rng);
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
        logits = sess.model.as_mut().expect("general model").forward(&[tok], sess.experts.as_mut());
    }
    if alive {
        scanner.finish(emit);
    }

    // The cache covers the prompt plus every generated token that was actually
    // forwarded; the last sampled token never is, which is what makes the next
    // request's prefix match land one token early and still be exact.
    let mut ctx_ids = ids.to_vec();
    if !gen_ids.is_empty() {
        ctx_ids.extend_from_slice(&gen_ids[..gen_ids.len() - 1]);
    }
    let parked = sess.take_cache();
    debug_assert_eq!(
        parked.len(),
        ctx_ids.len(),
        "cache and stored context disagree"
    );
    sess.cache = Some((parked, ctx_ids));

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
    })
}

fn completions(
    stream: &mut TcpStream,
    server: &mut Server,
    body: &[u8],
    seq: u64,
) -> io::Result<()> {
    let req = match parse_request(body) {
        Ok(r) => r,
        Err(e) => return write_error(stream, 400, &e),
    };

    // `req.model` decides which checkpoint serves this conversation. Switching
    // drops the previous one first; these models do not fit in RAM together.
    let sess = match server.session(req.model.as_deref()) {
        Ok(s) => s,
        Err(e) => return write_error(stream, 500, &e),
    };

    let prompt = render_chatml(&req, sess.tk.supports_thinking());
    let ids = sess.tk.encode(&prompt);

    if ids.len() + 1 > sess.max_ctx {
        return write_error(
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
    };
    let model_id = sess.name.clone();

    if !req.stream {
        let mut content = String::new();
        let outcome = {
            let mut emit = |t: &str| {
                content.push_str(t);
                true
            };
            match generate(sess, &ids, &params, &mut emit) {
                Ok(o) => o,
                Err(e) => return write_error(stream, 500, &e),
            }
        };
        log_turn(&outcome);
        let body = format!(
            "{{\"id\":\"chatcmpl-{seq}\",\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{},\"finish_reason\":{}}}],\"usage\":{}}}",
            now_secs(),
            quote(&model_id),
            message_json(&content, &outcome.calls),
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

    let mut write_failed = false;
    let generated = {
        let mut emit = |t: &str| {
            content.push_str(t);
            let chunk = format!(
                "{{{meta},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
                quote(t)
            );
            if sse(stream, &chunk) {
                true
            } else {
                write_failed = true;
                false
            }
        };
        generate(sess, &ids, &params, &mut emit)
    };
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

fn log_turn(o: &Outcome) {
    eprintln!(
        "  {} + {} tokens · resumed {} · {:.0} ms · {}{}",
        o.prompt_tokens,
        o.completion_tokens,
        o.resumed,
        o.elapsed_ms,
        o.finish,
        if o.calls.is_empty() {
            String::new()
        } else {
            format!(" · {} call(s)", o.calls.len())
        }
    );
}

fn message_json(content: &str, calls: &[Call]) -> String {
    if calls.is_empty() {
        return format!("{{\"role\":\"assistant\",\"content\":{}}}", quote(content));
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

    fn req(body: &str) -> ChatRequest {
        parse_request(body.as_bytes()).unwrap()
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
        assert!(p.contains(r#"{"type":"function","function":{"name":"bash","description":"run","parameters":{"type":"object"}}}"#));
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

    #[test]
    fn json_output_escapes_control_and_quotes() {
        assert_eq!(quote("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        let j = Json::parse(r#"{"a":[1,2.5],"b":true,"c":null}"#).unwrap();
        assert_eq!(dump(&j), r#"{"a":[1,2.5],"b":true,"c":null}"#);
    }
}
