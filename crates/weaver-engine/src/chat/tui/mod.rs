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
    let models = discover(&opts);
    let cuda = gpu::device_count() > 0;
    let _term = Terminal::enter()?;
    let mut input = Input::new();

    let setup = Setup::new(opts, models, cuda);
    let Some(mut opts) = setup.run(&mut input)? else {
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
