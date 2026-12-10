//! The terminal start-up flow for `weaver`.
//!
//! Two screens live here: a setup screen with `Model / Settings / Advanced`
//! tabs, and the full-screen conversation view. Selecting a checkpoint keeps
//! the alternate screen alive through loading and drops straight into chat.
//!
//! This is deliberately dependency-free. Terminal raw mode is driven through
//! `stty`; colours are ANSI SGR; layout is built a line at a time. The chat
//! engine is Linux/CUDA-first, so relying on a POSIX `stty` here is in keeping
//! with the rest of the project.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::cfg::{ArchConfig, AttnKind};
use crate::gpu;
use crate::locate::{hf_snapshot_is_current, roots as discovery_roots};
use weaver_model::json::Json;

use super::{detect_model, Opts, Session, StreamKind};

mod theme;
mod term;
mod canvas;
mod text;
mod discover;
mod setup;
mod profile;
mod chat;
mod markdown;
mod motion;
mod present;
mod home;
mod clip;
#[cfg(test)]
mod tests;

use theme::*;
use term::*;
use canvas::*;
use text::*;
use discover::*;
pub(crate) use discover::{discover, model_name, ModelEntry, ModelInfo};
use setup::*;
use profile::*;
use chat::*;
use markdown::*;
use motion::*;
use home::*;

/// Run the terminal screens through setup, loading, and chat. The alternate
/// screen is entered once, so selecting a model does not flash back to the
/// shell while weights are prepared.
pub fn run(opts: Opts) -> Result<(), String> {
    run_with(opts, None)
}

/// `weaver <name>`: start the one model whose name has every word of `query`
/// in it, straight to loading. Several matches open the start screen on the
/// first, with the rest a key press away; none opens it with a note.
pub fn run_named(opts: Opts, query: &str) -> Result<(), String> {
    run_with(opts, Some(query))
}

fn run_with(opts: Opts, query: Option<&str>) -> Result<(), String> {
    let models = discover(&opts);
    let cuda = gpu::device_count() > 0;
    let _term = Terminal::enter()?;
    let mut input = Input::new();

    let mut setup = Setup::new(opts, models, cuda);
    let mut chosen = None;
    if let Some(q) = query {
        let hits = find_models(&setup.models, q);
        match hits.as_slice() {
            [] => setup.status = Some((format!("no model matches \"{q}\"; pick one here"), true)),
            [one] => {
                setup.model_sel = *one;
                chosen = setup.start()?;
            }
            [first, ..] => {
                setup.model_sel = *first;
                setup.status = Some((format!("{} models match \"{q}\"; ↵ starts this one", hits.len()), false));
            }
        }
    }
    let opts = match chosen {
        Some(o) => Some(o),
        None => setup.run(&mut input)?,
    };
    let Some(mut opts) = opts else {
        return Ok(());
    };
    opts.quiet = true;
    // The alternate screen owns the terminal now; engine diagnostics must not
    // write over the loading or chat frames.
    std::env::set_var("WEAVER_TUI", "1");

    let (w, h) = Terminal::size();
    set_current_run(run_key(&opts));
    begin_loading(&opts, w, h);
    let loaded = Session::load(&opts);
    end_loading();
    let mut session = loaded?;
    if let Some(label) = &opts.label {
        session.name = label.clone();
    }
    // Loading is the longest stretch with the engine in charge; start the chat
    // from a clean, fully painted screen.
    present::invalidate();
    Chat::run(&mut session, &mut input)
}

// ---------------------------------------------------------------------------
// Terminal
// ---------------------------------------------------------------------------

/// `weaver models`: the list from the start screen, as text, with the short
/// names `weaver <name>` takes.
pub fn print_models(opts: &Opts) {
    let models = discover(opts);
    let hidden = hidden_keys();
    let mut shown = 0;
    let mut last = None;
    for i in display_order(&models) {
        let e = &models[i];
        if e.custom || hidden.contains(&absolute(&entry_key(e))) {
            continue;
        }
        let g = group_of(e);
        if last != Some(g) {
            println!("{}{}", if last.is_some() { "\n" } else { "" }, g.plain_title());
            last = Some(g);
        }
        let size = e.info.as_ref().map(|i| human_bytes(i.bytes)).unwrap_or_default();
        println!("  {:<44} {size:>9}", display_name(&e.name));
        shown += 1;
    }
    if shown == 0 {
        // The installer's suggestion: a model that suits this machine.
        let first = if gpu::device_count() > 0 { "Qwen/Qwen3.5-4B" } else { "Qwen/Qwen2.5-0.5B-Instruct" };
        println!("No models yet. Download one with: weaver pull {first}");
    } else {
        println!("\nStart one by name, e.g.  weaver {}", short_query(&models));
    }
}

/// A short query that picks the first chat model, for the hint above.
fn short_query(models: &[ModelEntry]) -> String {
    display_order(models)
        .into_iter()
        .map(|i| &models[i])
        .filter(|e| group_of(e) == Group::Chat)
        .map(|e| {
            let (fam, var) = pretty_name(&e.name);
            let first = fam.split(' ').next().unwrap_or("").to_lowercase();
            // A size (`35B`) tells models of one family apart; a quant tag does not read well.
            let size = var.split('-').next().filter(|v| v.ends_with(['B', 'b']) && v.starts_with(|c: char| c.is_ascii_digit()));
            match size {
                Some(v) => (0, format!("{first} {}", v.to_lowercase())),
                None => (1, first),
            }
        })
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, q)| q)
        .unwrap_or_else(|| "qwen".into())
}

/// `weaver <name>` outside the terminal screens (`--prompt`, a pipe): the
/// options that load the best match, `--model DIR` or `--dense DIR --experts
/// FILE`. Several matches take the first, and say which on stderr.
pub fn args_for_name(opts: &Opts, query: &str) -> Option<Vec<String>> {
    let models = discover(opts);
    let hidden = hidden_keys();
    let shown: Vec<ModelEntry> = models.into_iter().filter(|e| !hidden.contains(&absolute(&entry_key(e)))).collect();
    let hits = find_models(&shown, query);
    let e = &shown[*hits.first()?];
    if hits.len() > 1 {
        eprintln!("weaver: {} models match \"{query}\"; using {}", hits.len(), display_name(&e.name));
    }
    Some(match &e.packed {
        Some((dense, experts)) => vec![
            "--dense".into(),
            dense.display().to_string(),
            "--experts".into(),
            experts.display().to_string(),
        ],
        None => vec!["--model".into(), e.path.display().to_string()],
    })
}
