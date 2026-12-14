//! `weaver`: an interactive terminal chat loop over the engine.
//!
//! ```text
//! weaver
//! weaver --model target/hf/Qwen2.5-0.5B
//! weaver --dense target/qwen30b/dense --experts target/qwen30b/experts.q4
//! weaver --prompt "Why is the sky blue?" --max 128
//! ```
//!
//! On a terminal, the first three forms open the start-up screens in
//! `tui`, then load the selected checkpoint and continue into the full-screen
//! chat view. `--prompt`, redirected stdin/stdout, and `WEAVER_NO_TUI=1` go
//! straight to the line-oriented loop.
//!
//! The loop keeps the conversation's token ids and KV cache, so a follow-up
//! turn prefills only the tokens added since the last reply. In the line loop,
//! answers stream to stdout and the model banner and per-turn numbers go to
//! stderr, which keeps `weaver --prompt ...` usable in a pipe.
//!
//! ChatML (`<|im_start|>role ... <|im_end|>`) is hard-coded because that is what
//! the checkpoints this engine targets use. The tokenizer matches those special
//! tokens atomically, so building ids one turn at a time is exact.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

mod serve;
mod tui;

use crate::attn::KvCache;
use crate::cfg::AttnKind;
use crate::expert::{ExpertSource, NoExperts, PagingStats, Q4Paged};
use crate::gen::{resume_prefix, sample, GenConfig, Rng};
use crate::gpu;
use crate::loopedtrans::LoopConfig;
use crate::model::Model;
use crate::mtpdec::{MtpDecoder, SpecFeed};
use crate::tokenizer::Tokenizer;
use weaver_pager::q4;
use weaver_pager::store::Container;

const DEFAULT_CTX: usize = 16384;
const DEFAULT_MAX_NEW: usize = 2048;
/// The least room a reply may have before a turn is refused as "context full".
const MIN_REPLY_ROOM: usize = 64;

// Written with escapes so this file never contains a bare delimiter that a
// chat template parser or a wrapping editor could mistake for markup.
const THINK_OPEN: &str = "\u{3c}think\u{3e}";
const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

#[derive(Clone)]
struct Opts {
    model: Option<PathBuf>,
    dense: Option<PathBuf>,
    experts: Option<PathBuf>,
    /// A solved 4-bit payload for the dense half of a plain checkpoint.
    dense_payload: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    system: String,
    prompt: Option<String>,
    no_think: bool,
    no_gpu: bool,
    ctx: usize,
    slots: Option<usize>,
    temperature: f32,
    top_p: f32,
    max_new: usize,
    seed: u64,
    /// TUI mode: the screens own stderr, so loading reports are suppressed.
    quiet: bool,
    /// `serve`: bind address and port for the OpenAI-compatible endpoint.
    host: String,
    port: u16,
    serving: bool,
    /// `--ctx` (or `WEAVER_CTX`) was given, so the context is fixed rather than
    /// sized per checkpoint by `serve`.
    ctx_set: bool,
    /// The model's name as the start screen showed it, for the loading screen
    /// and the chat header.
    label: Option<String>,
}

thread_local! {
    /// Where the loader's reports go while the terminal screens own the
    /// display (`set_progress`): the loading screen turns them into steps.
    static PROGRESS: std::cell::RefCell<Option<Box<dyn FnMut(&str)>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn set_progress(f: Option<Box<dyn FnMut(&str)>>) {
    PROGRESS.with(|p| *p.borrow_mut() = f);
}

/// Hand a loader report to the loading screen, if one is listening.
pub(crate) fn progress(msg: &str) {
    PROGRESS.with(|p| {
        if let Ok(mut p) = p.try_borrow_mut() {
            if let Some(f) = p.as_mut() {
                f(msg);
            }
        }
    });
}

fn usage() -> String {
    "\
weaver — a local chat CLI

USAGE
  weaver [OPTIONS]                 setup screens, then interactive chat
  weaver --prompt TEXT [OPTIONS]   one answer, then exit
  weaver chat [OPTIONS]            explicit subcommand
  weaver serve [OPTIONS]           OpenAI-compatible HTTP endpoint

SERVE
  --host ADDR        bind address (default 127.0.0.1)
  --port N           port (default 8080)

MODEL
  --model DIR|NAME   dense HuggingFace checkpoint; NAME is a directory name or
                     a repo id already installed (Qwen/Qwen2.5-0.5B)
  --dense DIR|NAME   dense half of a packed checkpoint (its experts.q4 is
                     picked up beside it when --experts is omitted)
  --experts FILE     expert container written by pack_q4
  --dense-payload FILE  solved 4-bit dense payload for --model (default: the
                     cached recipe next to the checkpoint)
  --tokenizer DIR    tokenizer.json directory (defaults to the checkpoint)
  --slots N          expert cache slots (packed checkpoints)
  --no-gpu           force the CPU path
  --device N         use GPU N (default: the one with the most free memory)
  WEAVER_DENSE_Q4=1  put the dense half at 4 bits (on by default for packed
                     checkpoints); reads the cached payload when one exists
  WEAVER_DENSE_PAYLOAD=FILE  same as --dense-payload

CHAT
  --system TEXT      system prompt
  --temp F           temperature (default 0.7; 0 is greedy)
  --top-p F          nucleus sampling (default 0.9)
  --max N            max new tokens per turn (default 512)
  --seed N           sampling seed
  --ctx N            context budget (default 16384, or WEAVER_CTX)
  --no-think         close an empty reasoning block
  -h, --help         this text

START / CHAT SCREENS (interactive terminal only)
  tab / shift-tab    switch Model / Settings / Advanced
  up / down          move in setup; scroll the transcript in chat
  left / right       adjust a setting
  enter              select a model, start, or send a message
  p                  custom checkpoint path
  i                  model profile: benchmarks and architecture
                     (stays live while you move the model selection)
  r                  rescan checkpoints
  s                  start chat
  /clear             forget the conversation and its KV cache
  /help              chat commands
  /quit              exit (also Ctrl-D)
  ctrl-t             show or hide the model's reasoning
  ctrl-c             quit
  q                  quit from setup
  WEAVER_NO_TUI=1    skip the screens, use the plain loop

With no checkpoint flags it tries $WEAVER_MODEL, then
target/hf/Qwen2.5-0.5B and target/hf/SmolLM2-135M.

REPL
  /clear             forget the conversation and its KV cache
  /quit              exit (also Ctrl-D)
  /help              commands
"
    .to_string()
}

pub fn run(args: Vec<String>) -> Result<(), String> {
    let opts = parse(&args)?;

    // The KV width is chosen while the model loads, so the budget has to be in
    // the environment before that happens. No other thread exists here.
    std::env::set_var("WEAVER_CTX", opts.ctx.to_string());

    // A terminal session gets the setup and chat screens. `--prompt`, pipes
    // and `WEAVER_NO_TUI=1` keep the original line-oriented path.
    if opts.prompt.is_none()
        && io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && !env_flag("WEAVER_NO_TUI")
    {
        return tui::run(opts);
    }

    let one_shot = opts.prompt.clone();
    let mut chat = Session::load(&opts)?;
    match one_shot {
        Some(prompt) => chat.turn(&prompt, false),
        None => repl(&mut chat),
    }
}

/// `weaver <name> [OPTIONS]`: start the model whose name matches, without
/// the start screen when exactly one does (see `tui::run_named`). Outside a
/// terminal the name goes to `--model`, which takes a directory or a name.
pub fn run_named(query: &str, args: Vec<String>) -> Result<(), String> {
    let opts = parse(&args)?;
    std::env::set_var("WEAVER_CTX", opts.ctx.to_string());
    if opts.prompt.is_none() && io::stdin().is_terminal() && io::stdout().is_terminal() && !env_flag("WEAVER_NO_TUI") {
        return tui::run_named(opts, query);
    }
    // The same matching as the screens; an exact path or hub name still works
    // through `--model` when nothing on the list matches.
    let mut with_model = tui::args_for_name(&opts, query).unwrap_or_else(|| vec!["--model".to_string(), query.to_string()]);
    with_model.extend(args);
    run(with_model)
}

/// `weaver models`: what is installed, by the names `weaver <name>` takes.
pub fn models(args: Vec<String>) -> Result<(), String> {
    let opts = parse(&args)?;
    tui::print_models(&opts);
    Ok(())
}

/// `weaver serve`: the OpenAI-compatible endpoint agent harnesses talk to.
/// Same checkpoint options as the chat loop, plus `--host` and `--port`.
pub fn serve(args: Vec<String>) -> Result<(), String> {
    let mut opts = parse(&args)?;
    opts.serving = true;
    // The KV width is chosen while the model loads, so the budget has to be in
    // the environment before that happens. No other thread exists yet.
    std::env::set_var("WEAVER_CTX", opts.ctx.to_string());
    serve::run(opts)
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let env_ctx = std::env::var("WEAVER_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0);
    let mut o = Opts {
        model: None,
        dense: None,
        experts: None,
        dense_payload: None,
        tokenizer: None,
        system: String::new(),
        prompt: None,
        no_think: false,
        no_gpu: false,
        ctx: env_ctx.unwrap_or(DEFAULT_CTX),
        slots: None,
        temperature: 0.7,
        top_p: 0.9,
        max_new: DEFAULT_MAX_NEW,
        seed: 0x9E37_79B9_7F4A_7C15,
        quiet: false,
        host: "127.0.0.1".to_string(),
        port: 8080,
        serving: false,
        ctx_set: env_ctx.is_some(),
        label: None,
    };

    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{}", usage());
                std::process::exit(0);
            }
            "--model" => {
                o.model = Some(PathBuf::from(value(args, i, "--model")?));
                i += 1;
            }
            "--dense" => {
                o.dense = Some(PathBuf::from(value(args, i, "--dense")?));
                i += 1;
            }
            "--experts" => {
                o.experts = Some(PathBuf::from(value(args, i, "--experts")?));
                i += 1;
            }
            "--dense-payload" => {
                o.dense_payload = Some(PathBuf::from(value(args, i, "--dense-payload")?));
                i += 1;
            }
            "--tokenizer" => {
                o.tokenizer = Some(PathBuf::from(value(args, i, "--tokenizer")?));
                i += 1;
            }
            "--system" => {
                o.system = value(args, i, "--system")?;
                i += 1;
            }
            "--prompt" => {
                o.prompt = Some(value(args, i, "--prompt")?);
                i += 1;
            }
            "--temp" => {
                o.temperature = number(&value(args, i, "--temp")?, "--temp")?;
                i += 1;
            }
            "--top-p" => {
                o.top_p = number(&value(args, i, "--top-p")?, "--top-p")?;
                i += 1;
            }
            "--max" => {
                o.max_new = number(&value(args, i, "--max")?, "--max")?;
                i += 1;
            }
            "--seed" => {
                o.seed = number(&value(args, i, "--seed")?, "--seed")?;
                i += 1;
            }
            "--ctx" => {
                o.ctx = number(&value(args, i, "--ctx")?, "--ctx")?;
                o.ctx_set = true;
                i += 1;
            }
            "--slots" => {
                o.slots = Some(number(&value(args, i, "--slots")?, "--slots")?);
                i += 1;
            }
            "--host" => {
                o.host = value(args, i, "--host")?;
                i += 1;
            }
            "--port" => {
                o.port = number(&value(args, i, "--port")?, "--port")?;
                i += 1;
            }
            "--no-think" => o.no_think = true,
            "--no-gpu" => o.no_gpu = true,
            // Which card, by CUDA's numbering (`weaver doctor` lists them). The
            // choice is read once, when the GPU first starts: set it here,
            // before anything has.
            "--device" => {
                let d: usize = number(&value(args, i, "--device")?, "--device")?;
                std::env::set_var("WEAVER_GPU_DEVICE", d.to_string());
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option {other}; `weaver help` lists them"));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    if o.max_new == 0 {
        return Err("--max must be at least 1".into());
    }
    if o.ctx == 0 {
        return Err("--ctx must be at least 1".into());
    }
    if positional.len() > 1 {
        return Err(format!("unexpected argument {:?}", positional[1]));
    }
    if let Some(p) = positional.pop() {
        if o.model.is_some() || o.dense.is_some() {
            return Err(format!("unexpected argument {p:?} (already have a checkpoint)"));
        }
        o.model = Some(PathBuf::from(p));
    }
    match (&o.dense, &o.experts) {
        (None, Some(_)) => return Err("--experts needs --dense".into()),
        // `--dense` without `--experts` is allowed: the container may sit beside
        // it. It is still a checkpoint choice, so it cannot accompany `--model`.
        (Some(_), _) if o.model.is_some() => {
            return Err("choose either --model or --dense/--experts".into());
        }
        _ => {}
    }
    resolve_checkpoints(&mut o)?;
    Ok(o)
}

/// Turn a checkpoint spec into what the loader wants.
///
/// A `--model` may name a directory, a repo id or a directory name that is
/// already installed; so may `--dense`. A packed checkpoint found either way
/// carries its `experts.q4` with it, so `--model target/qwen30b` and
/// `--dense target/qwen30b/dense` both work alone. Nothing is fetched: the
/// error from `locate::resolve` names the places that were searched.
fn resolve_checkpoints(o: &mut Opts) -> Result<(), String> {
    if let Some(spec) = o.model.take() {
        let cp = crate::locate::resolve(&spec.to_string_lossy())?;
        match cp.experts {
            Some(experts) => {
                o.dense = Some(cp.dir);
                o.experts = Some(experts);
            }
            None => o.model = Some(cp.dir),
        }
    }
    if let Some(spec) = o.dense.take() {
        let cp = crate::locate::resolve(&spec.to_string_lossy())?;
        o.dense = Some(cp.dir);
        if o.experts.is_none() {
            o.experts = cp.experts;
        }
    }
    if o.dense.is_some() && o.experts.is_none() {
        return Err("--dense needs --experts (no experts.q4 beside that dense directory)".into());
    }
    Ok(())
}

fn value(args: &[String], i: usize, flag: &str) -> Result<String, String> {
    args.get(i + 1)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn number<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("{flag} needs a number, got {s:?}"))
}

struct Session {
    /// The engine's general model; `None` when `ink` drives the session.
    model: Option<Model>,
    /// A depth-mixed (Inkling 2) checkpoint, which has its own decoder.
    ink: Option<InkChat>,
    /// A qwen4exp GGUF, which has its own hybrid-SSM decoder.
    experts: Box<dyn ExpertSource>,
    /// `WEAVER_MTP=k`: the model's own MTP head drafts and the model verifies
    /// (greedy only; a dense model on the card).
    mtp: Option<MtpDecoder>,
    tk: Tokenizer,
    name: String,
    system: String,
    /// The model has a reasoning template and the user left it enabled. The
    /// terminal renders reasoning separately from the final answer.
    thinking: bool,
    eos: Option<u32>,
    /// The whole conversation as ids, ending after the newline that follows the
    /// last assistant turn. Empty until the first turn.
    history: Vec<u32>,
    /// A parked cache plus the exact ids it covers.
    cache: Option<(KvCache, Vec<u32>)>,
    /// `weaver serve` only: earlier conversations' caches, most recent first.
    /// An agent harness interleaves side requests (titles, summaries) with its
    /// main conversation; with a single cache each side request evicted the
    /// main one and the next step re-read its whole system prompt.
    parked: Vec<serve::Parked>,
    last_stats: PagingStats,
    max_ctx: usize,
    temperature: f32,
    top_p: f32,
    max_new: usize,
    seed: u64,
    /// Set by the interactive view when the reply should stop: the decode
    /// loops check it between tokens, so Esc and Ctrl-C cut a reply short
    /// instead of waiting for it to finish.
    cancel: Arc<AtomicBool>,
}

/// A depth-mixed checkpoint's decoder plus the exact ids its state covers.
/// The state only ever grows: each turn feeds what the history added since.
struct InkChat {
    /// The checkpoint on the general engine (`crate::depth`); its cache is the
    /// conversation's state.
    model: crate::model::Model,
    experts: crate::expert::native::NativeExperts,
    fed: Vec<u32>,
    /// Length of the last request's prompt (the state does not cover the
    /// reply). A harness re-sends the reply as text, which does not tokenize
    /// to the exact tokens the model generated, so the next prompt diverges
    /// here; rewinding to this point re-reads only the reply and what follows.
    prompt_len: usize,
    /// The state at `prompt_len`, for that rewind.
    mark: Option<crate::depth::DepthMark>,
    /// The decoded state at the end of the leading system turn, keyed by its
    /// ids. A harness starts every conversation with the same multi-thousand-
    /// token system prompt; restoring this skips that prefill.
    sys_snap: Option<InkSysSnap>,
    /// Where that state is kept between runs, and the key tying it to this
    /// checkpoint (a cached state is only valid for the weights that made it).
    sys_cache: PathBuf,
    sys_key: u64,
}

struct InkSysSnap {
    ids: Vec<u32>,
    snap: crate::depth::DepthSnapshot,
}

struct TurnReport {
    n: usize,
    tok_per_s: f64,
    ttft_ms: f64,
    context: usize,
    resumed: usize,
    prompt_tokens: usize,
    stats: PagingStats,
    total_s: f64,
    /// `Some(limit)` when the reply was cut off at the output limit rather
    /// than ended by the model; the reasoning block counts against it.
    limit: Option<usize>,
    /// The user stopped the reply with Esc or Ctrl-C.
    stopped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamKind {
    Thinking,
    Answer,
}

/// Split a generated stream into the reasoning block and the answer. The model
/// can close the block in a later token, so a short suffix is held back until
/// the tag is either completed or ruled out.
struct ThinkSplitter {
    state: StreamKind,
    buf: String,
    at_start: bool,
}

impl ThinkSplitter {
    fn new(thinking: bool) -> ThinkSplitter {
        ThinkSplitter {
            state: if thinking {
                StreamKind::Thinking
            } else {
                StreamKind::Answer
            },
            buf: String::new(),
            at_start: true,
        }
    }

    fn feed<F>(&mut self, chunk: &str, on_text: &mut F)
    where
        F: FnMut(StreamKind, &str),
    {
        self.buf.push_str(chunk);
        self.drain(false, on_text);
    }

    fn finish<F>(&mut self, on_text: &mut F)
    where
        F: FnMut(StreamKind, &str),
    {
        self.drain(true, on_text);
    }

    fn drain<F>(&mut self, final_chunk: bool, on_text: &mut F)
    where
        F: FnMut(StreamKind, &str),
    {
        loop {
            match self.state {
                StreamKind::Thinking => {
                    if self.at_start {
                        // The prompt normally opens the block, but accept a
                        // model that emits the opening tag itself as well.
                        if !final_chunk
                            && self.buf.len() < THINK_OPEN.len()
                            && THINK_OPEN.starts_with(&self.buf)
                        {
                            return;
                        }
                        if self.buf.starts_with(THINK_OPEN) {
                            self.buf.drain(..THINK_OPEN.len());
                            self.at_start = false;
                            continue;
                        }
                        self.at_start = false;
                    }

                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        if pos > 0 {
                            on_text(StreamKind::Thinking, &self.buf[..pos]);
                        }
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        self.state = StreamKind::Answer;
                        continue;
                    }

                    // Hold a full tag's worth: a prefix can begin as early as
                    // the last seven bytes, so a shorter suffix would drop its
                    // first byte and the real closing tag would never match.
                    let keep = if final_chunk { 0 } else { THINK_CLOSE.len() };
                    if self.buf.len() > keep {
                        let mut n = self.buf.len() - keep;
                        while n > 0 && !self.buf.is_char_boundary(n) {
                            n -= 1;
                        }
                        if n > 0 {
                            on_text(StreamKind::Thinking, &self.buf[..n]);
                            self.buf.drain(..n);
                        }
                    }
                    return;
                }
                StreamKind::Answer => {
                    self.at_start = false;
                    if !self.buf.is_empty() {
                        on_text(StreamKind::Answer, &self.buf);
                        self.buf.clear();
                    }
                    return;
                }
            }
        }
    }
}

impl TurnReport {
    /// The one-line status the TUI keeps in its footer: the numbers worth a
    /// glance while writing, not the full log line.
    fn brief(&self) -> String {
        format!(
            "{} tokens  ·  {:.1} tok/s  ·  first token {:.1} s{}",
            self.n,
            self.tok_per_s,
            self.ttft_ms / 1000.0,
            if self.stopped { "  ·  stopped" } else { "" }
        )
    }

    fn summary(&self) -> String {
        let mut line = format!(
            "{} tokens · {:.1} tok/s · ttft {:.0} ms · ctx {} · resumed {}/{}",
            self.n,
            self.tok_per_s,
            self.ttft_ms,
            self.context,
            self.resumed,
            self.prompt_tokens
        );
        if self.stats.accesses() > 0 {
            line.push_str(&format!(
                " · cache {:.0}% · {:.1} MB read",
                self.stats.cache_hit_rate() * 100.0,
                self.stats.bytes_read as f64 / 1e6
            ));
        }
        line.push_str(&format!(" · {:.2}s", self.total_s));
        if let Some(limit) = self.limit {
            line.push_str(&format!(
                " · stopped at the output limit ({limit} tokens, reasoning included): raise it with --max or in Settings"
            ));
        }
        if self.stopped {
            line.push_str(" · stopped by the user");
        }
        line
    }
}

impl Session {
    fn load(opts: &Opts) -> Result<Session, String> {
        // The model plans its KV cache from WEAVER_CTX while it loads. The
        // setup screen can change the context after `run` set the variable, so
        // it is set here, from the value this load will actually use.
        std::env::set_var("WEAVER_CTX", opts.ctx.to_string());
        // A long packed model is the agent case: at 100k a 4k chunk reads the
        // whole expert set 24 times, while 32k needs 3-4 sweeps. The expert
        // budget reserves this chunk's residual stream (`budget`), so the
        // device prefill still fits the card. Set before any model load: the
        // chunk is read once per process.
        if opts.experts.is_some()
            && opts.ctx >= 65_536
            && std::env::var_os("WEAVER_PREFILL_CHUNK").is_none()
        {
            std::env::set_var("WEAVER_PREFILL_CHUNK", "32768");
        }
        macro_rules! note {
            ($($arg:tt)*) => {{
                let line = format!($($arg)*);
                progress(&line);
                if !opts.quiet {
                    eprintln!("{line}");
                }
            }};
        }

        let use_gpu = !opts.no_gpu
            && std::env::var("WEAVER_GPU")
                .map(|v| v != "0")
                .unwrap_or(true);

        if opts.dense.is_none() {
            if let Some(dir) = opts.model.clone().or_else(detect_model) {
                if let Ok(Some(_)) = LoopConfig::from_dir(&dir) {
                    return Self::load_ink(opts, &dir, use_gpu);
                }
            }
        }

        let (model, experts, name, slots, model_dir) =
            if let (Some(dense), Some(container)) = (&opts.dense, &opts.experts) {
                // A packed checkpoint exists because the model does not fit, and
                // its dense half alone is 9.3 GB at f32 on the 35B: loaded that
                // way the CLI was OOM-killed on this box while every gate run,
                // which sets these two, fit. So a packed load defaults to them —
                // host copy at bf16, dense half at 4 bits on the card — and an
                // explicit `=0` still wins. Set before the load: the bf16 switch
                // is read once, on first use.
                default_on("WEAVER_HOST_BF16");
                // The CPU build reads the dense half from RAM every token, so
                // its 4-bit payload is a quarter of the traffic and leaves the
                // RAM tier more room: 35B on the CPU, 4.5 -> 6.7 tok/s (tier
                // 4.4 -> 5.9 GiB). Only with a solved payload: without one it
                // would be round-to-nearest at load, which the GPU path also
                // avoids by default.
                if !use_gpu && dense.join("dense_payload.wvq4").exists() {
                    default_on("WEAVER_DENSE_Q4");
                }
                if use_gpu {
                    default_on("WEAVER_DENSE_Q4");
                    // A dense half with no solved payload cannot be 4-bit until
                    // it is registered, and the 100B-class row's 5.3 B params
                    // do not fit in this box's RAM at bf16 (10.6 GB). Register
                    // and release each layer as it loads instead.
                    if !dense.join("dense_payload.wvq4").exists() {
                        default_on("WEAVER_SHED_ON_LOAD");
                    }
                    // 8-bit KV (rotated keys; +0.013% PPL, GOALS V2-6) keeps a
                    // long context's VRAM mirror from eating the expert cache:
                    // the 30B's 48 attention layers need 3 GiB at f32 for 16k.
                    if std::env::var_os("WEAVER_KV_WIDTH").is_none() {
                        std::env::set_var("WEAVER_KV_WIDTH", "i8");
                    }
                }
                note!("loading {}…", dense.display());
                let phase = Instant::now();
                let loaded = Model::load_dense(dense)
                    .map_err(|e| format!("load {}: {e}", dense.display()))?;
                load_phase("weights", phase);
                let mut model = loaded.model;
                let c = model.cfg.clone();
                if use_gpu {
                    let phase = Instant::now();
                    let n = model.upload_to_gpu();
                    load_phase("mirror", phase);
                    note!("  uploaded {n} tensors to the GPU");
                }
                if env_flag("WEAVER_DENSE_Q4") {
                    // A packed dense dir usually carries its own payload and
                    // this is None; for an unpacked one it is the solved file
                    // `bench_ppl` cached, so the CLI stops falling back to
                    // runtime round-to-nearest.
                    if let Some((path, k)) = model
                        .load_solved_dense_payload(dense, opts.dense_payload.as_deref())
                        .map_err(|e| format!("dense payload: {e}"))?
                    {
                        note!("  dense payload: {k} projections from {}", path.display());
                    }
                    let (n, before) = model.shed_dense_to_q4();
                    note!(
                        "  dense half at 4 bits: {n} tensors, {:.0} -> {:.0} MiB vram",
                        before as f64 / (1u64 << 20) as f64,
                        gpu::resident_bytes() as f64 / (1u64 << 20) as f64
                    );
                    let payload = model.dense_payload_device_bytes();
                    if payload > 0 {
                        note!(
                            "  dense payload on card: {:.0} MiB",
                            payload as f64 / (1u64 << 20) as f64
                        );
                    }
                }
                if use_gpu {
                    // The device decode's buffers, then the planned context's KV
                    // mirror, both before the expert cache is sized: neither may
                    // be the allocation that finds the card full.
                    let phase = Instant::now();
                    let ready = model.prepare_device_decode();
                    load_phase("devdec", phase);
                    if ready {
                        note!("  device decode: engine ready");
                    } else if env_flag("WEAVER_SHED_ON_LOAD") {
                        return Err(
                            "the dense half was shed while loading, but the device decoder did not \
                             start; its host copy has been released, so the CPU path cannot run"
                                .into(),
                        );
                    }
                    let phase = Instant::now();
                    let r = model.reserve_kv_mirrors();
                    load_phase("kv mirror", phase);
                    if r > 0 {
                        note!("  kv mirror reserved: {:.0} MiB", r as f64 / (1u64 << 20) as f64);
                    }
                    // The device q4 map is keyed by the host projection's
                    // address, not its bytes. Once it is registered, the host
                    // pages are dead weight; dropping them here is what lets
                    // WEAVER_RAM_GIB=auto size a real second expert tier.
                    //
                    // On by default once the card runs the whole token (decode
                    // engine ready, KV mirror reserved): nothing reads those pages
                    // again. Otherwise a host fallback could read them as zeros,
                    // so there it stays opt-in (`=1`); `=0` always keeps them.
                    let release = match std::env::var("WEAVER_RELEASE_HOST").as_deref() {
                        Ok("0") | Ok("false") => false,
                        Ok(_) => true,
                        Err(_) => ready && r > 0,
                    };
                    if release {
                        let freed = model.release_host_pages();
                        note!("  host dense pages released: {:.0} MiB", freed as f64 / (1u64 << 20) as f64);
                        // The untied token table is read one row per token; as
                        // page cache the kernel can take it back. Same bytes.
                        let mapped = model.map_embed_from_cache(dense);
                        if mapped > 0 {
                            note!("  token table file-backed: {:.0} MiB", mapped as f64 / (1u64 << 20) as f64);
                        }
                    }
                }
                // Which form of the experts to page: the GGUF's own blocks
                // (`experts-nat`, exact) or Weaver's int4 (`experts.q4`). Bytes
                // are what limit decode, so the smaller one, unless
                // `WEAVER_EXPERTS=native|int4` says otherwise. (Qwen4 Q4_K_M:
                // int4 17.1 GB, 28-30 tok/s, NLL 1.608; native 19.5 GB, 20 tok/s,
                // NLL 1.522. An IQ2/IQ3 GGUF's own blocks are the smaller.)
                let nat = crate::expert::native::container_beside(dense);
                let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX);
                // A checkpoint imported with only its own blocks has no int4.
                let int4 = container.is_file();
                let native = use_gpu
                    && match std::env::var("WEAVER_EXPERTS").as_deref() {
                        Ok("native") => nat.is_some(),
                        Ok("int4") if int4 => false,
                        _ => nat.as_ref().is_some_and(|p| !int4 || size(&p.with_extension("bin")) < size(container)),
                    };
                let native_src = if native {
                    match crate::expert::native::NativeExperts::for_model(&c, dense, 0) {
                        Ok(nx) => {
                            note!("  experts: the checkpoint's own blocks (native pager)");
                            Some(nx)
                        }
                        Err(e) if int4 => {
                            note!("  experts: native pager unavailable ({e}); paging int4");
                            None
                        }
                        Err(e) => return Err(format!("experts: {e}")),
                    }
                } else {
                    None
                };
                let (src, slots): (Box<dyn ExpertSource>, usize) = if let Some(nx) = native_src {
                    (Box::new(nx), 0)
                } else {
                let (layout, blobs) = q4::layout_of_file(container)
                    .map_err(|e| format!("container {}: {e}", container.display()))?;
                if (layout.hidden, layout.inter) != (c.hidden, c.moe_intermediate) {
                    return Err(format!(
                        "container is {}x{}, model is {}x{}",
                        layout.hidden, layout.inter, c.hidden, c.moe_intermediate
                    ));
                }
                if blobs as usize != c.n_layers * c.n_experts {
                    return Err(format!(
                        "container has {blobs} blobs, model needs {}",
                        c.n_layers * c.n_experts
                    ));
                }
                let slots = opts
                    .slots
                    .unwrap_or_else(|| match gpu::mem_info() {
                        Some((free, _)) if use_gpu => crate::budget::expert_vram_bytes(
                            free as i64,
                            &c,
                            gpu::kv_plan_tokens(),
                            model.cache_width(),
                            gpu::attn_bytes() as u64,
                        ) / layout.blob_bytes(),
                        _ => 64,
                    })
                    .max(1);
                // The pager reserves a layer's experts before it computes them,
                // so a cache smaller than a few tokens' worth has no slot to
                // evict and panics mid-request. That only happens when something
                // else holds the card (another model server, a game, a model
                // this process failed to unload): say so and stop cleanly.
                let min_slots = 4 * c.top_k.max(1);
                if use_gpu && opts.slots.is_none() && slots < min_slots {
                    let free = gpu::mem_info().map_or(0, |m| m.0) as f64 / (1u64 << 30) as f64;
                    return Err(format!(
                        "the GPU has too little free memory left for this model: {free:.2} GB after \
                         its core weights, room for {slots} of the {min_slots} expert slots it needs. \
                         Another program may be using the GPU (`nvidia-smi` lists them): close it and \
                         try again, plan a shorter conversation with --ctx 4096, or run on the CPU \
                         with --no-gpu."
                    ));
                }
                let cont = Container::open(container, layout.blob_bytes())
                    .map_err(|e| format!("open {}: {e}", container.display()))?;
                // Host-RAM second tier for experts evicted from VRAM. The pager
                // reads with O_DIRECT, so without it every miss goes to the SSD
                // — and an agent's short tool-result prefills touch nearly every
                // expert, many of them cold. `auto` by default (35B at 99.6k:
                // 12.5 -> 19.5 tok/s); `WEAVER_RAM_GIB=<GiB>` caps it and `=0`
                // turns it off. Either way it leaves 3 GiB of headroom (a fixed
                // 6 GiB froze this box) and hands slots back when free memory
                // drops under that.
                let ram_gib = std::env::var("WEAVER_RAM_GIB").unwrap_or_else(|_| "auto".into());
                // Without a card the tier is the CPU build's cache: its 64
                // working slots are less than one token's experts.
                let ram_slots = match ram_gib {
                    v if v != "0" => {
                        let avail = crate::budget::mem_available_bytes().unwrap_or(0);
                        // The host KV grows into the headroom as the prompt
                        // arrives, so what it will still take comes off first:
                        // the 3 GiB is then kept at the end of a long prompt,
                        // not only when the tier is sized.
                        let pending = crate::budget::pending_host_bytes(
                            &c,
                            gpu::kv_plan_tokens(),
                            model.cache_width(),
                            model.cache().bytes() as u64,
                        );
                        let (bytes, asked) = crate::budget::ram_tier_bytes_after(&v, avail, pending);
                        if bytes < asked {
                            note!(
                                "  experts: ram tier clamped {:.1} -> {:.1} GiB ({:.1} GiB available, {:.1} GiB of KV still to come, 3 GiB kept free)",
                                asked as f64 / (1u64 << 30) as f64,
                                bytes as f64 / (1u64 << 30) as f64,
                                avail as f64 / (1u64 << 30) as f64,
                                pending as f64 / (1u64 << 30) as f64
                            );
                        }
                        ((bytes / layout.blob_bytes() as u64) as usize).min(c.n_layers * c.n_experts)
                    }
                    _ => 0,
                };
                let mut paged =
                    Q4Paged::new(cont, layout, c.n_experts, slots, use_gpu).with_ram(ram_slots);
                // A second card, when there is one: more experts held, and
                // computed where they sit (`WEAVER_PEER_DEVICE`, `WEAVER_PEER_GIB`).
                if use_gpu {
                    if let Some(dev) = gpu::peer_card() {
                        paged = paged.with_peer(dev);
                        if paged.peer_slots() > 0 {
                            note!(
                                "  experts: + {} slots on GPU {dev} ({:.1} GiB), computed there",
                                paged.peer_slots(),
                                (paged.peer_slots() * layout.blob_bytes()) as f64 / (1u64 << 30) as f64
                            );
                        }
                    }
                }
                if ram_slots > 0 {
                    note!(
                        "  experts: + {ram_slots} ram slots ({:.1} GiB)",
                        (ram_slots * layout.blob_bytes()) as f64 / (1u64 << 30) as f64
                    );
                }
                // `WEAVER_PREFETCH=router[:m]`: decode asks the pager to read
                // layer L+1's predicted misses while layer L is still computing.
                // The prediction is layer L+1's own router on the residual after
                // L's attention, so it costs one extra 256-wide GEMV per layer and
                // the window comes out of the VRAM cache.
                let pf = std::env::var("WEAVER_PREFETCH").unwrap_or_default();
                if let Some(rest) = pf.strip_prefix("router") {
                    let m = rest
                        .strip_prefix(':')
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(2 * c.top_k);
                    paged = paged.with_router_prefetch(m);
                    let staged = paged.prefetch_slots();
                    if staged > 0 {
                        note!("  experts: + {staged} prefetch slots (router lookahead)");
                    }
                }
                (Box::new(paged), slots)
                };
                let name = dense
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("packed model")
                    .to_string();
                (
                    model,
                    src,
                    name,
                    slots,
                    Some(dense.clone()),
                )
            } else {
                let dir = opts
                    .model
                    .clone()
                    .or_else(detect_model)
                    .ok_or_else(|| {
                        "no checkpoint found; pass --model DIR or --dense DIR --experts FILE".to_string()
                    })?;
                // A plain checkpoint too big to hold at bf16 (Ornith-1.5-9B is 19
                // GB on a 15 GB box) loads the way a packed dense half does:
                // each layer is registered on the card at 4 bits and its host
                // pages released as it loads, with an 8-bit KV. Whole, it was an
                // OOM kill; this way the 9B peaks at ~6 GB of VRAM and decodes
                // at 35 tok/s with 92k tokens of real context. Explicit settings
                // win, and a checkpoint that fits keeps the old path.
                if crate::model::is_quantized_source(&dir) {
                    return Err(format!(
                        "{} is a raw GPTQ checkpoint; its expert tensors are not readable until `pack_q4` repacks them (see bench/CHECKPOINTS.md)",
                        dir.display()
                    ));
                }
                let (shed, weights, avail) = sheds_on_load(&dir);
                if use_gpu && shed {
                    if std::env::var("WEAVER_DENSE_Q4").map(|v| v == "0").unwrap_or(false) {
                        return Err(
                            "WEAVER_DENSE_Q4=0 cannot be combined with a checkpoint too large \
                             for RAM: its layers are shed at 4 bits while loading"
                                .into(),
                        );
                    }
                    default_on("WEAVER_HOST_BF16");
                    default_on("WEAVER_DENSE_Q4");
                    // A checkpoint with a payload is armed from the payload, not
                    // quantized from its tensors, so it does not need the
                    // shed-as-it-loads path (which also releases the host copy).
                    let has_payload = dir.join("dense_payload.wvq4").is_file();
                    if !has_payload {
                        default_on("WEAVER_SHED_ON_LOAD");
                    }
                    if std::env::var_os("WEAVER_KV_WIDTH").is_none() {
                        std::env::set_var("WEAVER_KV_WIDTH", "i8");
                    }
                    if has_payload {
                        note!(
                            "  {:.1} GB of weights against {:.1} GB of free RAM: loading from the 4-bit payload",
                            weights as f64 / 1e9,
                            avail as f64 / 1e9
                        );
                    } else {
                        note!(
                            "  {:.1} GB of weights against {:.1} GB of free RAM: loading at 4 bits, layer by layer",
                            weights as f64 / 1e9,
                            avail as f64 / 1e9
                        );
                    }
                } else if use_gpu && std::env::var_os("WEAVER_SHED_ON_LOAD").is_some() {
                    // Exported by hand but this checkpoint fits whole. Shedding
                    // would release its pages and then require the device
                    // decoder; loading it normally is faster and exact.
                    std::env::remove_var("WEAVER_SHED_ON_LOAD");
                }
                note!("loading {}…", dir.display());
                let loaded =
                    Model::load(&dir).map_err(|e| format!("load {}: {e}", dir.display()))?;
                if !loaded.unused.is_empty() {
                    note!(
                        "  warning: {} checkpoint tensors were not consumed",
                        loaded.unused.len()
                    );
                }
                let mut model = loaded.model;
                if use_gpu {
                    let n = model.upload_to_gpu();
                    note!("  uploaded {n} tensors to the GPU");
                }
                if env_flag("WEAVER_DENSE_Q4") {
                    // Use the solved payload when one is cached, instead of
                    // quantizing these weights at runtime with round-to-nearest.
                    if let Some((path, k)) = model
                        .load_solved_dense_payload(&dir, opts.dense_payload.as_deref())
                        .map_err(|e| format!("dense payload: {e}"))?
                    {
                        note!("  dense payload: {k} projections from {}", path.display());
                    }
                    let (n, before) = model.shed_dense_to_q4();
                    note!(
                        "  dense half at 4 bits: {n} tensors, {:.0} -> {:.0} MiB vram",
                        before as f64 / (1u64 << 20) as f64,
                        gpu::resident_bytes() as f64 / (1u64 << 20) as f64
                    );
                    let payload = model.dense_payload_device_bytes();
                    if payload > 0 {
                        note!(
                            "  dense payload on card: {:.0} MiB",
                            payload as f64 / (1u64 << 20) as f64
                        );
                    }
                }
                if use_gpu {
                    if model.prepare_device_decode() {
                        note!("  device decode: engine ready");
                    } else if env_flag("WEAVER_SHED_ON_LOAD") {
                        return Err(
                            "the weights were shed to the card while loading, but the device decoder did \
                             not start; their host copy has been released, so the CPU path cannot run"
                                .into(),
                        );
                    }
                    let r = model.reserve_kv_mirrors();
                    if r > 0 {
                        note!("  kv mirror reserved: {:.0} MiB", r as f64 / (1u64 << 20) as f64);
                    }
                    if env_flag("WEAVER_RELEASE_HOST") {
                        let freed = model.release_host_pages();
                        note!("  host dense pages released: {:.0} MiB", freed as f64 / (1u64 << 20) as f64);
                    }
                }
                let experts = match loaded.experts {
                    Some(r) => Box::new(r) as Box<dyn ExpertSource>,
                    None => Box::new(NoExperts) as Box<dyn ExpertSource>,
                };
                // A HuggingFace cache snapshot's own folder is a commit hash;
                // the picker's name is the repo (`ornith-ai/Ornith-1.5-9B`).
                let name = tui::model_name(&dir);
                (model, experts, name, 0, Some(dir))
            };

        let c = model.cfg.clone();
        // The checkpoint the loader actually opened, not the flag that named it:
        // plain `weaver` resolves the 0.5B through `detect_model`, and looking
        // for the tokenizer under `.` failed after the weights were already in
        // RAM. Same for a packed model paired by discovery without `--dense`.
        let tokenizer_dir = opts.tokenizer.clone().or(model_dir.clone());
        let tk = Tokenizer::open(tokenizer_dir.as_deref().unwrap_or(Path::new(".")))
            .map_err(|e| format!("tokenizer: {e}"))?;

        // Thinking is a property of the tokenizer/template, not the attention
        // mixer. Linear-attention checkpoints can reason too; forcing the empty
        // block here made the setting look broken on the hybrid model.
        let thinking = !opts.no_think && tk.supports_thinking();
        let eos = tk.eos.first().copied();
        // A packed model's routed experts live in the container, not in the
        // loaded weights, so `n_params` alone counted only the dense half (the
        // 35B showed as "2.4B"). Add them back from the geometry: gate, up and
        // down per expert per MoE layer.
        let mut params = model.n_params();
        if slots > 0 {
            let moe_layers = (0..c.n_layers).filter(|&i| c.is_moe_layer(i)).count() as u64;
            params += moe_layers * c.n_experts as u64 * 3 * c.hidden as u64 * c.moe_intermediate as u64;
        }
        let kv_width = model.cache_width().name();
        let on_gpu = use_gpu && gpu::resident() > 0;

        note!(
            "weaver {} · {} · {} parameters",
            env!("CARGO_PKG_VERSION"),
            name,
            human_params(params)
        );
        note!(
            "  {} · {} layers · ctx {} · kv {}{}",
            match c.kind {
                AttnKind::Gqa => "GQA",
                AttnKind::Mla => "MLA",
            },
            c.n_layers,
            opts.ctx,
            kv_width,
            if on_gpu { " · GPU" } else { " · CPU" }
        );
        if slots > 0 {
            note!("  experts: {slots} cache slots");
        }
        if opts.prompt.is_none() && !opts.serving {
            note!("  /help for commands; /quit or Ctrl-D to exit");
        }

        let mut model = model;
        let mut mtp = None;
        if let (Some(k), true, Some(dir)) = (MtpDecoder::env_k(), use_gpu && gpu::resident() > 0, model_dir.as_deref()) {
            match crate::mtpdec::attach(&mut model, dir, k) {
                Ok(d) => {
                    note!("  mtp: self-speculation k={k} (greedy turns, --temp 0)");
                    mtp = Some(d);
                }
                Err(e) => note!("  mtp: not used ({e})"),
            }
        }
        Ok(Session {
            model: Some(model),
            ink: None,
            experts,
            mtp,
            tk,
            name: name.clone(),
            system: opts.system.clone(),
            thinking,
            eos,
            history: Vec::new(),
            cache: None,
            parked: Vec::new(),
            last_stats: PagingStats::default(),
            max_ctx: opts.ctx,
            temperature: opts.temperature,
            top_p: opts.top_p,
            max_new: opts.max_new,
            seed: opts.seed,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    /// A depth-mixed checkpoint: its own decoder, its own message format.
    fn load_ink(opts: &Opts, dir: &Path, use_gpu: bool) -> Result<Session, String> {
        if !use_gpu {
            // Read once by the loader, before any thread exists.
            std::env::set_var("WEAVER_GPU", "0");
        }
        if !opts.quiet {
            eprintln!("loading {}…", dir.display());
        }
        let (mut model, experts) = crate::depth::load(dir, use_gpu, opts.ctx).map_err(|e| format!("load {}: {e}", dir.display()))?;
        let tk = Tokenizer::open(opts.tokenizer.as_deref().unwrap_or(dir)).map_err(|e| format!("tokenizer: {e}"))?;
        for want in ["<|message_user|>", "<|content_text|>", "<|end_message|>"] {
            if tk.special_id(want).is_none() {
                return Err(format!("tokenizer: no {want} token; not an Inkling 2 tokenizer"));
            }
        }
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string();
        if !opts.quiet {
            let looped = model.depth.as_ref().and_then(|d| d.looped.clone());
            let slots = experts.slots();
            eprintln!("weaver {} · {} · {} parameters", env!("CARGO_PKG_VERSION"), name, human_params(model.n_params()));
            eprintln!(
                "  depth-mixed · {} layers{} · ctx {} · {}{}",
                model.cfg.n_layers,
                looped.as_ref().map_or(String::new(), |l| format!(" ({}..{} x{})", l.start, l.end, l.passes)),
                opts.ctx,
                if slots > 0 { format!("experts: {slots} VRAM slots, rest read from disk") } else { "experts on host".to_string() },
                if use_gpu && crate::gpu::init() { " · dense on GPU" } else { " · CPU" }
            );
            if opts.prompt.is_none() && !opts.serving {
                eprintln!("  /help for commands; /quit or Ctrl-D to exit");
            }
        }
        if use_gpu && opts.serving && !model.depth_prepare() {
            eprintln!("  ink: device KV not preallocated");
        }
        // One snapshot per checkpoint, named by its canonical path: a harness
        // sends the same multi-thousand-token system turn every run, so a
        // restart should not read it again.
        let abs = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let sys_key = crate::locate::path_hash(&abs);
        let sys_cache = crate::locate::cache_root()
            .join("ink-sys")
            .join(format!("{sys_key:016x}.snap"));
        Ok(Session {
            model: None,
            ink: Some(InkChat {
                model,
                experts,
                fed: Vec::new(),
                prompt_len: 0,
                mark: None,
                sys_snap: None,
                sys_cache,
                sys_key,
            }),
            mtp: None,
            experts: Box::new(NoExperts),
            tk,
            name,
            system: opts.system.clone(),
            thinking: !opts.no_think,
            eos: None,
            history: Vec::new(),
            cache: None,
            parked: Vec::new(),
            last_stats: PagingStats::default(),
            max_ctx: opts.ctx,
            temperature: opts.temperature,
            top_p: opts.top_p,
            max_new: opts.max_new,
            seed: opts.seed,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }


    fn clear(&mut self) {
        self.history.clear();
        self.cache = None;
        if let Some(m) = self.model.as_mut() {
            m.reset();
        }
        if let Some(d) = self.mtp.as_mut() {
            d.reset();
        }
        if let Some(ink) = self.ink.as_mut() {
            ink.model.reset();
            ink.fed.clear();
        }
    }

    /// Park the conversation's cache and leave a usable empty one in its place.
    /// `std::mem::take` would leave a zero-layer cache, and the next forward
    /// pass indexes `cache.layers[i]`.
    fn take_cache(&mut self) -> KvCache {
        self.model.as_mut().expect("general model").take_cache()
    }

    fn append_turn(&self, ids: &mut Vec<u32>, role: &str, content: &str) {
        ids.extend(
            self.tk
                .encode(&format!("<|im_start|>{role}\n{content}<|im_end|>\n")),
        );
    }

    fn turn(&mut self, input: &str, announce: bool) -> Result<(), String> {
        let mut in_think = false;
        let mut answered = false;
        let result = self.turn_impl(input, &mut |kind, text| match kind {
            StreamKind::Thinking => {
                // Reasoning is diagnostic output, so it stays on stderr and
                // `--prompt` keeps a clean answer on stdout.
                if !in_think {
                    eprint!("thinking> ");
                    in_think = true;
                }
                eprint!("{text}");
                let _ = io::stderr().flush();
            }
            StreamKind::Answer => {
                if in_think {
                    eprintln!();
                    in_think = false;
                }
                if announce && !answered {
                    print!("weaver> ");
                    answered = true;
                }
                print!("{text}");
                let _ = io::stdout().flush();
            }
        });
        if in_think {
            eprintln!();
        }
        let report = result?;
        let Some(report) = report else {
            return Ok(());
        };
        println!();
        eprintln!("  {}", report.summary());
        Ok(())
    }

    /// Run one turn, handing typed UTF-8 chunks to `on_text` as they decode.
    /// The terminal chat view uses this to stream into its transcript; the
    /// line-oriented [`turn`](Self::turn) wrapper supplies printing callbacks.
    fn turn_impl<F>(&mut self, input: &str, on_text: &mut F) -> Result<Option<TurnReport>, String>
    where
        F: FnMut(StreamKind, &str),
    {
        let input = input.trim();
        if input.is_empty() {
            return Ok(None);
        }
        if self.ink.is_some() {
            return self.turn_ink(input, on_text);
        }

        let mut ids = self.history.clone();
        if ids.is_empty() && !self.system.is_empty() {
            self.append_turn(&mut ids, "system", &self.system);
        }
        self.append_turn(&mut ids, "user", input);
        ids.extend(self.tk.encode("<|im_start|>assistant\n"));
        if self.thinking {
            ids.extend(self.tk.encode(&format!("{THINK_OPEN}\n")));
        } else if self.tk.supports_thinking() {
            ids.extend(self.tk.encode(&format!("{THINK_OPEN}\n\n{THINK_CLOSE}\n\n")));
        }

        // The output limit is a cap, not a reservation: a reply may use what is
        // left of the context. Refusing whenever prompt + limit exceeded the
        // context turned a long conversation into an error long before it
        // was actually full.
        let room = self.max_ctx.saturating_sub(ids.len());
        if room < MIN_REPLY_ROOM {
            return Err(format!(
                "conversation is {} tokens and the context is {}; use /clear or raise --ctx",
                ids.len(),
                self.max_ctx
            ));
        }
        let max_new = self.max_new.min(room);
        if ids.len() > 4096 * 32 {
            return Err("prompt is implausibly large".into());
        }

        self.cancel.store(false, Ordering::Relaxed);
        let resume = self.cache.take();
        let model = self.model.as_mut().expect("general model");
        let resumed = resume_prefix(model, &ids, resume);
        let t0 = Instant::now();
        let use_mtp = self.mtp.is_some() && self.temperature <= 0.0 && resumed < ids.len();
        let mut feed = SpecFeed::default();
        let mut logits = match self.mtp.as_mut() {
            Some(d) if use_mtp => d.prefill(model, self.experts.as_mut(), &ids[resumed..]),
            _ => model.forward(&ids[resumed..], self.experts.as_mut()),
        };
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_first = Instant::now();

        let cfg = GenConfig {
            max_new,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
        };
        let mut rng = Rng::new(self.seed);
        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_new);
        let mut bytes: Vec<u8> = Vec::new();
        let mut shown = 0usize;
        let mut splitter = ThinkSplitter::new(self.thinking);
        let mut stopped = false;

        for step in 0..max_new {
            if self.cancel.swap(false, Ordering::Relaxed) {
                stopped = true;
                break;
            }
            let tok = match (use_mtp, step) {
                (true, 1..) => feed.pop().expect("a block token"),
                _ => sample(&logits, &cfg, &mut rng),
            };
            gen_ids.push(tok);
            if self.tk.eos.contains(&tok) {
                break;
            }

            bytes.extend_from_slice(&self.tk.decode_bytes(&[tok]));
            // A multi-byte character can straddle two tokens; emit only whole ones.
            loop {
                match std::str::from_utf8(&bytes[shown..]) {
                    Ok(s) => {
                        if !s.is_empty() {
                            splitter.feed(s, on_text);
                        }
                        shown = bytes.len();
                        break;
                    }
                    Err(e) => {
                        let good = e.valid_up_to();
                        if good == 0 {
                            break;
                        }
                        splitter.feed(
                            std::str::from_utf8(&bytes[shown..shown + good]).unwrap(),
                            on_text,
                        );
                        shown += good;
                    }
                }
            }

            if step + 1 == max_new {
                break;
            }
            if use_mtp {
                let (d, m) = (self.mtp.as_mut().unwrap(), self.model.as_mut().unwrap());
                feed.refill(d, m, self.experts.as_mut(), tok);
            } else {
                logits = self.model.as_mut().expect("general model").forward(&[tok], self.experts.as_mut());
            }
        }
        if use_mtp {
            feed.finish(self.mtp.as_mut().unwrap(), self.model.as_mut().unwrap());
        }
        splitter.finish(on_text);

        let decode_s = t_first.elapsed().as_secs_f64();
        let total_s = t0.elapsed().as_secs_f64();

        let now = self.experts.stats();
        let stats = PagingStats {
            hits: now.hits.saturating_sub(self.last_stats.hits),
            ram_hits: now.ram_hits.saturating_sub(self.last_stats.ram_hits),
            misses: now.misses.saturating_sub(self.last_stats.misses),
            bytes_read: now.bytes_read.saturating_sub(self.last_stats.bytes_read),
            wait_ns: now.wait_ns.saturating_sub(self.last_stats.wait_ns),
            prefetch_issued: now
                .prefetch_issued
                .saturating_sub(self.last_stats.prefetch_issued),
            prefetch_used: now
                .prefetch_used
                .saturating_sub(self.last_stats.prefetch_used),
            prefetch_wasted_bytes: now
                .prefetch_wasted_bytes
                .saturating_sub(self.last_stats.prefetch_wasted_bytes),
        };
        self.last_stats = now;

        // The cache covers everything emitted except the last sampled token,
        // which is only fed if another step runs.
        let context = self.model.as_ref().expect("general model").cache_len();
        let prompt_tokens = ids.len();
        let mut ctx_ids = ids.clone();
        if !gen_ids.is_empty() {
            ctx_ids.extend_from_slice(&gen_ids[..gen_ids.len() - 1]);
        }
        debug_assert_eq!(ctx_ids.len(), context, "cache and stored context disagree");
        let parked = self.take_cache();

        let mut next = ids;
        next.extend_from_slice(&gen_ids);
        // Close the assistant turn even if it hit --max. If it already emitted
        // any stop token, do not add a second one.
        if !next
            .last()
            .is_some_and(|t| self.tk.eos.contains(t))
        {
            if let Some(eos) = self.eos {
                next.push(eos);
            }
        }
        next.extend(self.tk.encode("\n"));
        self.history = next;
        self.cache = Some((parked, ctx_ids));

        let n = gen_ids
            .iter()
            .filter(|t| !self.tk.eos.contains(t))
            .count();
        let tok_per_s = if decode_s > 0.0 && n > 1 {
            (n - 1) as f64 / decode_s
        } else {
            0.0
        };

        Ok(Some(TurnReport {
            n,
            tok_per_s,
            ttft_ms,
            context,
            resumed,
            prompt_tokens,
            stats,
            total_s,
            limit: (!stopped
                && gen_ids.len() == max_new
                && !gen_ids.last().is_some_and(|t| self.tk.eos.contains(t)))
                .then_some(max_new),
            stopped,
        }))
    }
}

impl Session {
    /// One turn on a depth-mixed checkpoint, in its own message format:
    /// `<|message_ROLE|><|content_text|>…<|end_message|>`, a "Thinking effort
    /// level" system message before the first non-system turn, and no
    /// generation prompt — the model opens its own reply with
    /// `<|message_model|>` and a `<|content_thinking|>` or `<|content_text|>`
    /// part, and ends it with `<|end_message|><|content_model_end_sampling|>`.
    /// With thinking off the turn opens `<|message_model|><|content_text|>`
    /// for it.
    fn turn_ink<F>(&mut self, input: &str, on_text: &mut F) -> Result<Option<TurnReport>, String>
    where
        F: FnMut(StreamKind, &str),
    {
        let mut ids = self.history.clone();
        if ids.is_empty() {
            if !self.system.is_empty() {
                ids.extend(self.tk.encode(&format!("<|message_system|><|content_text|>{}<|end_message|>", self.system)));
            }
            let effort = if self.thinking { "0.9" } else { "0" };
            ids.extend(self.tk.encode(&format!("<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>")));
        }
        ids.extend(self.tk.encode(&format!("<|message_user|><|content_text|>{input}<|end_message|>")));
        // Thinking off: effort 0 alone still lets the model open a thinking
        // part, so the reply is opened as an answer (the form the template
        // gives an earlier answer turn) and the model writes the text directly.
        if !self.thinking {
            ids.extend(self.tk.encode("<|message_model|><|content_text|>"));
        }
        // The output limit is a cap, not a reservation: a reply may use what is
        // left of the context. Refusing whenever prompt + limit exceeded the
        // context turned a long conversation into an error long before it
        // was actually full.
        let room = self.max_ctx.saturating_sub(ids.len());
        if room < MIN_REPLY_ROOM {
            return Err(format!(
                "conversation is {} tokens and the context is {}; use /clear or raise --ctx",
                ids.len(),
                self.max_ctx
            ));
        }
        let max_new = self.max_new.min(room);
        self.cancel.store(false, Ordering::Relaxed);
        let ink = self.ink.as_mut().expect("ink session");
        if !ids.starts_with(&ink.fed) {
            ink.model.reset();
            ink.fed.clear();
        }
        let resumed = ink.fed.len();
        let t0 = Instant::now();
        let mut scores = Vec::new();
        // The new part of the prompt in batched chunks: every layer sees a
        // chunk's rows together; only the last row is scored.
        if resumed < ids.len() {
            scores = ink.model.forward(&ids[resumed..], &mut ink.experts);
            ink.fed.extend_from_slice(&ids[resumed..]);
        }
        if scores.is_empty() {
            return Err("nothing to continue from".into());
        }
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_first = Instant::now();
        let cfg = GenConfig { max_new, temperature: self.temperature, top_p: self.top_p, seed: self.seed };
        let mut rng = Rng::new(self.seed);
        let thinking_id = self.tk.special_id("<|content_thinking|>");
        let text_id = self.tk.special_id("<|content_text|>");
        let end_sampling = self.tk.special_id("<|content_model_end_sampling|>");
        let mut kind = StreamKind::Answer;
        let mut gen_ids: Vec<u32> = Vec::new();
        let mut bytes: Vec<u8> = Vec::new();
        let mut shown = 0usize;
        let mut stopped = false;
        for step in 0..max_new {
            if self.cancel.swap(false, Ordering::Relaxed) {
                stopped = true;
                break;
            }
            let tok = sample(&scores, &cfg, &mut rng);
            gen_ids.push(tok);
            if Some(tok) == end_sampling || self.tk.eos.contains(&tok) {
                break;
            }
            if Some(tok) == thinking_id {
                kind = StreamKind::Thinking;
            } else if Some(tok) == text_id {
                kind = StreamKind::Answer;
            } else if !self.tk.is_special(tok) {
                bytes.extend_from_slice(&self.tk.decode_bytes(&[tok]));
                if let Some(text) = whole_chars(&bytes, &mut shown) {
                    on_text(kind, &text);
                }
            }
            if step + 1 == max_new {
                break;
            }
            scores = ink.model.forward(&[tok], &mut ink.experts);
            ink.fed.push(tok);
        }
        let decode_s = t_first.elapsed().as_secs_f64();
        let total_s = t0.elapsed().as_secs_f64();
        let mut next = ids.clone();
        next.extend_from_slice(&gen_ids);
        if gen_ids.last() != end_sampling.as_ref() {
            // Close a turn cut off at --max the way the template closes one.
            next.extend(self.tk.encode("<|end_message|><|content_model_end_sampling|>"));
        }
        let context = ink.fed.len();
        self.history = next;
        let n = gen_ids.iter().filter(|t| !self.tk.is_special(**t)).count();
        let tok_per_s = if decode_s > 0.0 && gen_ids.len() > 1 { (gen_ids.len() - 1) as f64 / decode_s } else { 0.0 };
        Ok(Some(TurnReport {
            n,
            tok_per_s,
            ttft_ms,
            context,
            resumed,
            prompt_tokens: ids.len(),
            stats: PagingStats::default(),
            total_s,
            limit: (!stopped
                && gen_ids.len() == max_new
                && gen_ids.last() != end_sampling.as_ref()
                && !gen_ids.last().is_some_and(|t| self.tk.eos.contains(t)))
                .then_some(max_new),
            stopped,
        }))
    }

}

/// The complete UTF-8 characters in `bytes[*shown..]`, advancing `shown`.
fn whole_chars(bytes: &[u8], shown: &mut usize) -> Option<String> {
    let rest = &bytes[*shown..];
    let good = match std::str::from_utf8(rest) {
        Ok(s) => s.len(),
        Err(e) => e.valid_up_to(),
    };
    if good == 0 {
        return None;
    }
    let s = String::from_utf8_lossy(&rest[..good]).into_owned();
    *shown += good;
    Some(s)
}

fn repl(chat: &mut Session) -> Result<(), String> {
    let stdin = io::stdin();
    let interactive = stdin.is_terminal();
    let mut input = stdin.lock();
    let mut line = String::new();

    loop {
        if interactive {
            print!("you> ");
            let _ = io::stdout().flush();
        }
        line.clear();
        match input.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("read stdin: {e}")),
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        match text {
            "/quit" | "/exit" | "/q" => break,
            "/clear" | "/new" => {
                chat.clear();
                println!("conversation cleared");
            }
            "/help" | "/?" => {
                println!(
                    "commands:\n  /clear  forget the conversation and its KV cache\n  /quit   exit (also Ctrl-D)\n  /help   this text"
                );
            }
            _ if text.starts_with('/') => {
                eprintln!("weaver: unknown command {text}; try /help");
            }
            _ => {
                if let Err(e) = chat.turn(text, interactive) {
                    eprintln!("weaver: {e}");
                }
            }
        }
    }
    if interactive {
        println!();
    }
    Ok(())
}

fn detect_model() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("WEAVER_MODEL") {
        let p = PathBuf::from(p);
        if p.join("config.json").exists() {
            return Some(p);
        }
    }
    ["target/hf/Qwen2.5-0.5B", "target/hf/SmolLM2-135M"]
        .into_iter()
        .map(PathBuf::from)
        .find(|p| p.join("config.json").exists())
}

/// Whether a plain checkpoint has to be loaded at 4 bits layer by layer. Its
/// bf16 weights double when materialized as f32, and that copy must not fit
/// with room to spare; a checkpoint that does fit is loaded whole. Returns the
/// verdict, the weight bytes and the available bytes.
pub(crate) fn sheds_on_load(dir: &std::path::Path) -> (bool, u64, u64) {
    let weights = crate::model::checkpoint_weight_bytes(dir);
    let avail = crate::budget::mem_available_bytes().unwrap_or(0);
    (crate::model::needs_layer_shed(weights, avail), weights, avail)
}

/// Turn an opt-in switch on unless the user set it either way. Called while the
/// process is still single-threaded (before any model or reader thread exists).
fn default_on(name: &str) {
    if std::env::var_os(name).is_none() {
        std::env::set_var(name, "1");
    }
}

/// `WEAVER_DEBUG_LOAD=1`: one line per stage of a model load, so a slow load
/// can be answered with numbers rather than a stopwatch on the whole process.
fn load_phase(name: &str, t0: Instant) {
    if std::env::var_os("WEAVER_DEBUG_LOAD").is_some() {
        eprintln!("  load: {name} {:.2}s", t0.elapsed().as_secs_f64());
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false)
}

fn human_params(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1e9)
    } else {
        format!("{:.0}M", n as f64 / 1e6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_flag_cannot_be_paired_with_a_packed_flag() {
        let args = ["--model", "some-model", "--dense", "some-dense"]
            .map(String::from)
            .to_vec();
        let e = match parse(&args) {
            Ok(_) => panic!("a model flag plus a dense flag must be rejected"),
            Err(e) => e,
        };
        assert!(e.contains("choose either"), "{e}");
    }

    fn collect(splitter: &mut ThinkSplitter, chunks: &[&str]) -> (String, String) {
        let mut thinking = String::new();
        let mut answer = String::new();
        let mut take = |kind: StreamKind, text: &str| match kind {
            StreamKind::Thinking => thinking.push_str(text),
            StreamKind::Answer => answer.push_str(text),
        };
        for chunk in chunks {
            splitter.feed(chunk, &mut take);
        }
        splitter.finish(&mut take);
        (thinking, answer)
    }

    #[test]
    fn reasoning_is_split_from_the_answer_even_when_the_tag_is_chunked() {
        let split = THINK_CLOSE.len() / 2;
        let before = format!("Let me think{}", &THINK_CLOSE[..split]);
        let after = format!("{}\n\nThe sky is blue.", &THINK_CLOSE[split..]);
        let mut splitter = ThinkSplitter::new(true);
        let (thinking, answer) = collect(&mut splitter, &[&before, &after]);
        assert_eq!(thinking, "Let me think");
        assert_eq!(answer, "\n\nThe sky is blue.");
    }

    #[test]
    fn an_unclosed_reasoning_block_survives_to_the_end() {
        let mut splitter = ThinkSplitter::new(true);
        let (thinking, answer) = collect(&mut splitter, &["still ", "thinking"]);
        assert_eq!(thinking, "still thinking");
        assert!(answer.is_empty());
    }

    #[test]
    fn a_model_that_emits_its_own_opening_tag_does_not_show_the_tag() {
        let mut splitter = ThinkSplitter::new(true);
        let (thinking, answer) = collect(
            &mut splitter,
            &[THINK_OPEN, "inside", THINK_CLOSE, "outside"],
        );
        assert_eq!(thinking, "inside");
        assert_eq!(answer, "outside");
    }

    #[test]
    fn answer_only_models_do_not_enter_the_reasoning_state() {
        let mut splitter = ThinkSplitter::new(false);
        let (thinking, answer) = collect(&mut splitter, &["Just ", "an answer"]);
        assert!(thinking.is_empty());
        assert_eq!(answer, "Just an answer");
    }
}
