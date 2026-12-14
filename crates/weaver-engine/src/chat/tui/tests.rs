use super::*;

#[test]
fn terminal_width_counts_cells_not_chars() {
    assert_eq!(width("abc"), 3);
    assert_eq!(width("😊"), 2);
    assert_eq!(width("漢"), 2);
    assert_eq!(width("❤️"), 2);
    assert_eq!(width("👨‍👩‍👧‍👦"), 2);
    assert_eq!(width("🇺🇸"), 2);
    assert_eq!(width("1️⃣"), 2);
    assert_eq!(width("e\u{301}"), 1);
}

#[test]
fn streaming_cancel_check_leaves_typed_ahead_keys_alone() {
    let mut input = Input::new();
    input.unread(Key::Char('a'));
    input.unread(Key::Enter);
    let mut empty: &[u8] = b"";
    // No new bytes: the check must not hand back the queued keys. Doing so
    // made the sink's unread loop spin forever.
    assert_eq!(input.poll_new_from(&mut empty), None);
    assert_eq!(input.poll_new_from(&mut empty), None);
    assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Char('a')));
    assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Enter));
}

#[test]
fn streaming_cancel_check_reads_bytes_from_the_terminal() {
    let mut input = Input::new();
    let mut bytes: &[u8] = b"z";
    assert_eq!(input.poll_new_from(&mut bytes), Some(Key::Char('z')));
    assert_eq!(input.poll_new_from(&mut bytes), None);
}

#[test]
fn keys_read_while_streaming_come_back_in_order() {
    let mut input = Input::new();
    input.unread(Key::Char('a'));
    input.unread(Key::Char('b'));
    input.unread(Key::Enter);
    assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Char('a')));
    assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Char('b')));
    assert_eq!(input.read_key(Some(Duration::ZERO)), Some(Key::Enter));
}

#[test]
fn fit_and_wrap_never_exceed_the_cell_budget() {
    assert_eq!(fit("abc😊def", 5), "abc…");
    for max in 4..16 {
        for line in wrap_chat("Hello 😊 world 漢字", max) {
            assert!(width(&line) <= max, "{line:?} exceeds {max} cells");
        }
    }
}

#[test]
fn thinking_has_its_own_block_and_can_be_collapsed() {
    let mut chat = Chat::new();
    chat.messages.push(ChatMessage {
        role: ChatRole::Assistant,
        text: "Final answer.".to_string(),
        thinking: Some("private reasoning".to_string()),
        detail: None,
    });

    let shown: Vec<String> = chat
        .transcript(40, None)
        .into_iter()
        .map(|line| line.text)
        .collect();
    // No heading: the reasoning is a gutter, and the answer carries no label.
    assert!(!shown.iter().any(|line| line == "REASONING" || line == "WEAVER"));
    assert!(shown.iter().any(|line| line.contains("private reasoning")));
    assert!(shown.iter().any(|line| line == "Final answer."));

    chat.show_thinking = false;
    let collapsed: Vec<String> = chat
        .transcript(40, None)
        .into_iter()
        .map(|line| line.text)
        .collect();
    assert!(!collapsed.iter().any(|line| line.contains("private reasoning")));
    assert!(collapsed
        .iter()
        .any(|line| line.contains("reasoning · 17 chars  ·  ctrl-t")));
}

#[test]
fn streaming_reasoning_sits_above_a_bare_answer() {
    let chat = Chat::new();
    let lines = chat.transcript(40, Some(("reasoning here", "answer here")));
    assert_eq!(lines[0].text, "reasoning");
    assert_eq!(lines[0].lead, Some(("▾ ", FAINT)));
    assert_eq!(lines[1].text, "reasoning here");
    assert_eq!(lines[1].lead, Some(("▏ ", FAINT)));
    assert_eq!(lines[2].text, "");
    assert_eq!(lines[3].text, "answer here");
    assert!(lines[3].lead.is_none());
    // Before the first token there is a live "working" row, not a blank.
    let waiting = chat.transcript(40, Some(("", "")));
    assert!(waiting.iter().any(|l| l.waiting));
}

#[test]
fn user_turns_are_raised_bubbles() {
    let mut chat = Chat::new();
    chat.messages.push(ChatMessage {
        role: ChatRole::User,
        text: "hello there".to_string(),
        thinking: None,
        detail: None,
    });
    let lines = chat.transcript(40, None);
    // A soft cap, the text on the raised bubble with its bright edge, a cap.
    assert_eq!(lines[0].cap.map(|c| c.0), Some("▄"));
    assert_eq!(lines[1].text, "hello there");
    assert_eq!(lines[1].lead, Some(("▎  ", ACCENT_BOLD)));
    let bw = lines[1].bubble.expect("bubble");
    assert!(bw >= width("hello there") + 3 && bw <= 40);
    assert_eq!(lines[2].cap, Some(("▀", bw)));
    assert!(!lines[1].text.contains("YOU"));
}


/// Visible cells only: the palette's SGR sequences carry no layout.
fn visible(text: &str) -> String {
    let mut out = String::new();
    let mut esc = false;
    for ch in text.chars() {
        if ch == '\x1b' {
            esc = true;
        } else if esc {
            esc = ch != 'm';
        } else {
            out.push(ch);
        }
    }
    out
}

#[test]
fn a_frame_is_one_clean_column() {
    let mut chat = Chat::new();
    chat.messages.push(ChatMessage {
        role: ChatRole::User,
        text: "how do i build it with `cargo`?".to_string(),
        thinking: None,
        detail: None,
    });
    chat.messages.push(ChatMessage {
        role: ChatRole::Assistant,
        text: "## Build\n\nRun **this**:\n\n`cargo build --release`\n\n- one flag\n- another\n\n> it takes a minute\n\n[docs](https://x.dev)".to_string(),
        thinking: Some("the user wants the build command".to_string()),
        detail: Some("64 tok · 9.8 tok/s".to_string()),
    });
    let meta = ChatMeta {
        name: "ornith-35b".to_string(),
        ctx: 96000,
        thinking: true,
    };
    let (w, h) = (88, 36);
    let canvas = chat.draw(&meta, w, h, None).unwrap();
    let rows: Vec<String> = canvas.lines.iter().map(|l| visible(&l.text)).collect();
    for (i, row) in rows.iter().enumerate() {
        println!("{i:>2}|{row}");
    }
    for (i, line) in canvas.lines.iter().enumerate() {
        assert!(line.width <= w, "row {i} is {} cells wide", line.width);
    }
    let all = rows.join("\n");
    // No role headings at all; the arrow and the gutter are the only marks.
    for label in ["YOU", "WEAVER", "REASONING", "MODEL"] {
        assert!(!all.contains(label), "{label} is still on screen:\n{all}");
    }
    // The user's turn is a raised bubble: soft caps above and below, a bright edge.
    let ask = rows.iter().position(|r| r.contains("▎  how do i build it with cargo?")).expect(&all);
    assert!(rows[ask - 1].contains("▄▄▄") && rows[ask + 1].contains("▀▀▀"), "{all}");
    assert!(all.contains("▏ the user wants the build command"));
    // The turn's numbers sit under its reply, not in the footer.
    assert!(all.contains("64 tok · 9.8 tok/s"), "{all}");
    // Markdown: markup is gone, the blocks are there.
    assert!(all.contains("Build") && !all.contains("## Build"), "{all}");
    assert!(all.contains("• one flag"), "{all}");
    assert!(all.contains("▏ it takes a minute"), "{all}");
    assert!(all.contains("docs https://x.dev"), "{all}");
    assert!(all.contains("cargo build --release"));
    // The conversation sits on the backdrop itself: no window, no edges.
    assert!(!all.contains("▌█") && !all.contains('▖') && !all.contains('▘'), "{all}");
    // The composer is inside the window: the same arrow, on the same column.
    assert!(all.lines().any(|r| r.contains("❯ send a message")), "{all}");
    // The header names the tool and the model, with context and build.
    let head = &rows[1];
    assert!(head.contains("weaver") && head.contains("ornith-35b"), "{head}");
    assert!(head.contains("ctx 96,000") && head.contains("v"), "{head}");
    // The footer keeps a backdrop cell at the corner, so nothing is painted
    // into the final column where an erase would drop it.
    assert!(
        canvas.lines[h - 2].width <= w - 1,
        "footer reaches the corner"
    );
}

#[test]
fn markdown_blocks_and_inline_spans() {
    let rows = wrap_md("## Title\n\n- one\n- two\n\n> quoted\n\n---\n\nplain", 40);
    assert!(rows.iter().any(|(t, md)| *md == Md::Heading && t == "Title"), "{rows:?}");
    assert!(rows.iter().any(|(t, md)| *md == Md::Prose && t == "• one"), "{rows:?}");
    assert!(rows.iter().any(|(t, md)| *md == Md::Quote && t == "▏ quoted"), "{rows:?}");
    assert!(rows.iter().any(|(_, md)| *md == Md::Rule), "{rows:?}");
    // Markers never reach the screen.
    let shown: String = rows.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n");
    assert!(!shown.contains("##") && !shown.contains("- one") && !shown.contains("> quoted"));

    let runs = inline_runs("see [docs](https://x.dev) and *soft* dawn");
    assert!(runs.iter().any(|(t, k)| t == "docs" && matches!(k, Kind::Link)), "{runs:?}");
    assert!(runs.iter().any(|(t, k)| t.trim() == "https://x.dev" && matches!(k, Kind::Url)), "{runs:?}");
    assert!(runs.iter().any(|(t, k)| t == "soft" && matches!(k, Kind::Italic)), "{runs:?}");
    assert!(runs.iter().any(|(t, _)| t == "see "), "{runs:?}");
}

#[test]
fn prose_marks_up_code_and_bold_only() {
    let runs = inline_runs("call `foo()` and **stop**");
    let kinds: Vec<Kind> = runs.iter().map(|(_, k)| *k).collect();
    assert!(matches!(kinds[1], Kind::Code));
    assert!(matches!(kinds[3], Kind::Bold));
    assert_eq!(runs[1].0, "foo()");
    assert_eq!(runs[3].0, "stop");
    // An unclosed marker is literal text, not a half-applied style.
    assert_eq!(inline_runs("a `b").len(), 1);
}

#[test]
fn fade_starts_at_the_backdrop_and_keeps_bold() {
    let dim = fade_style(TEXT, 0.0);
    assert!(dim.contains("38;2;10;10;12"), "{dim}");
    assert_eq!(fade_style(TEXT, 1.0), TEXT);
    assert!(fade_style(TEXT_BOLD, 0.0).starts_with("\x1b[1m"));
    // Reverse video has no colour to blend and must survive untouched.
    assert_eq!(fade_style(CURSOR, 0.0), CURSOR);
}

#[test]
fn the_composer_wraps_at_words_and_leaves_room_for_the_cursor() {
    let text: Vec<char> = "the quick brown fox jumps over the lazy dog".chars().collect();
    let lines = wrap_input(&text, 12);
    let rows: Vec<String> = lines.iter().map(|&(s, e)| text[s..e].iter().collect()).collect();
    // Every line fits, breaks fall after spaces, and nothing is lost.
    for r in &rows {
        assert!(width(r) <= 12, "{r:?}");
    }
    assert_eq!(rows.concat(), "the quick brown fox jumps over the lazy dog");
    let text_rows: Vec<&String> = rows.iter().filter(|r| !r.is_empty()).collect();
    assert!(text_rows[..text_rows.len() - 1].iter().all(|r| r.ends_with(' ')), "{rows:?}");
    // A word longer than the line is broken rather than overflowing.
    let long: Vec<char> = "a".repeat(30).chars().collect();
    assert!(wrap_input(&long, 12).iter().all(|&(s, e)| e - s <= 12));
    // Wide characters count as two cells.
    let wide: Vec<char> = "😊😊😊😊😊😊😊".chars().collect();
    assert!(wrap_input(&wide, 6).iter().all(|&(s, e)| e - s <= 3));
    // An exactly full last line gets an empty one for the cursor.
    let full: Vec<char> = "abcdefghijkl".chars().collect();
    assert_eq!(wrap_input(&full, 12).last(), Some(&(12, 12)));
    assert_eq!(wrap_input(&[], 12), vec![(0, 0)]);
}

#[test]
fn the_composer_grows_upward_and_the_chat_gives_way() {
    let mut chat = Chat::new();
    let (w, h) = (100, 40);
    let one = chat_layout_with(w, h, chat.composer_rows(w, h));
    chat.input = "word ".repeat(60).chars().collect();
    chat.cursor = chat.input.len();
    let rows = chat.composer_rows(w, h);
    assert!(rows > 1 && rows <= COMPOSER_MAX, "{rows}");
    let tall = chat_layout_with(w, h, rows);
    assert_eq!(tall.input_y, one.input_y, "the composer grows up, not down");
    assert_eq!(one.chat_h - tall.chat_h, rows - 1);
    // Drawn, every row stays inside the terminal and the text is all there.
    let meta = ChatMeta { name: "m".into(), ctx: 4096, thinking: false };
    let canvas = chat.draw(&meta, w, h, None).unwrap();
    for (i, line) in canvas.lines.iter().enumerate() {
        assert!(line.width <= w, "row {i} is {} cells wide", line.width);
    }
}

fn scratch(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "weaver-tui-{name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("scratch dir");
    path
}

fn checkpoint(dir: &Path) {
    fs::create_dir_all(dir).expect("checkpoint dir");
    fs::write(dir.join("config.json"), "{}").expect("config.json");
}

#[test]
fn chat_wrap_keeps_code_tables_and_list_indent() {
    let text = "Here:\n```python\ndef f(x):\n    return  x  * 2\n```\n| a  | bb |\n|----|----|\n  - a nested item that is long enough to wrap onto a second row";
    let rows = wrap_chat(text, 24);
    assert!(rows.contains(&"    return  x  * 2".to_string()), "{rows:?}");
    assert!(rows.contains(&"| a  | bb |".to_string()), "{rows:?}");
    let item: Vec<&String> = rows.iter().filter(|r| r.contains("nested") || r.contains("second")).collect();
    assert!(item.iter().all(|r| r.starts_with("  ")), "{rows:?}");
    assert!(rows.iter().all(|r| width(r) <= 24), "{rows:?}");
    // A long code line is cut, not dropped.
    let long = wrap_chat("```\nabcdefghijklmnopqrstuvwxyz\n```", 10);
    assert_eq!(long.concat().replace("```", ""), "abcdefghijklmnopqrstuvwxyz");
    // Control bytes are still neutralised.
    assert!(!wrap_chat("a\x1b[2Jb", 20).concat().contains('\x1b'));
}

#[test]
fn model_names_read_as_family_and_variant() {
    assert_eq!(pretty_name("Ornith-1.5-35B-A3B"), ("Ornith 1.5".into(), "35B-A3B".into()));
    assert_eq!(pretty_name("ornith-ai/Ornith-1.5-9B"), ("Ornith 1.5".into(), "9B".into()));
    assert_eq!(pretty_name("Inkling-2-Mini-UD-IQ2_XXS"), ("Inkling 2 Mini".into(), "UD-IQ2_XXS".into()));
    assert_eq!(pretty_name("Qwen2.5-0.5B"), ("Qwen 2.5".into(), "0.5B".into()));
    assert_eq!(pretty_name("SmolLM2-135M"), ("SmolLM2".into(), "135M".into()));
    assert_eq!(pretty_name("Ornith-1.5-35B-A3B · IQ4_XS"), ("Ornith 1.5".into(), "35B-A3B · IQ4_XS".into()));
    assert_eq!(pretty_name("inkling2mini"), ("inkling2mini".into(), String::new()));
    assert_eq!(pretty_name("models--Qwen--Qwen2.5-0.5B-Instruct"), ("Qwen 2.5".into(), "0.5B-Instruct".into()));
    assert_eq!(display_name("Qwen3-30B-A3B"), "Qwen 3 · 30B-A3B");
    assert_eq!(pretty_name("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002"), ("Qwen 4".into(), "35B-A3B-GSQ-RCO-IQ3_XXS".into()));
}

#[test]
fn loader_reports_become_steps() {
    assert_eq!(step_of("  kv mirror reserved: 1038 MiB"), Some(("KV cache on the card".into(), "1038 MiB".into())));
    assert_eq!(step_of("  experts: 3729 cache slots"), Some(("expert cache on the card".into(), "3,729 slots".into())));
    assert_eq!(step_of("  experts: + 4741 ram slots (7.4 GiB)").map(|s| s.0), Some("RAM expert cache sized".into()));
    assert_eq!(step_of("loading target/ornith35b/dense…"), None);
}

#[test]
fn settings_steps_double() {
    assert_eq!(step_doubling(4096, 1, 1024, 131072), 8192);
    assert_eq!(step_doubling(4096, -1, 1024, 131072), 2048);
    assert_eq!(step_doubling(131072, 1, 1024, 131072), 131072);
    assert_eq!(step_doubling(512, 1, 64, 32768), 1024);
}

#[test]
fn a_listed_checkpoint_must_be_loadable() {
    let root = std::env::temp_dir().join(format!("weaver-runnable-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mk = |name: &str, files: &[&str]| {
        let d = root.join(name);
        fs::create_dir_all(&d).unwrap();
        for f in files {
            fs::write(d.join(f), "").unwrap();
        }
        d
    };
    // A test fixture: config and weights, no tokenizer.
    let fixture = mk("fixture", &["config.json", "model.safetensors"]);
    let e = runnable(&fixture, false).unwrap_err();
    assert!(e.contains("no tokenizer.json"), "{e}");
    // A GGUF download: config and tokenizer, but GGUF weights.
    // (The file is empty, so it fails as a GGUF that cannot be read; a real
    // non-qwen4exp GGUF fails with the "GGUF weights" message.)
    let gguf = mk("gguf", &["config.json", "tokenizer.json", "m-Q4_K_M.gguf"]);
    let e = runnable(&gguf, false).unwrap_err();
    assert!(e.to_ascii_lowercase().contains("gguf"), "{e}");
    // A dense HF checkpoint.
    let hf = mk("hf", &["config.json", "tokenizer.json", "model.safetensors"]);
    assert!(runnable(&hf, false).is_ok());
    // A packed checkpoint: weights in dense/, tokenizer beside dense/.
    mk("packed", &["tokenizer.json"]);
    let dense = mk("packed/dense", &["config.json", "layer000.safetensors"]);
    assert!(runnable(&dense, true).is_ok());
    // ...and without the tokenizer, the reason names the packed directory.
    let bare = mk("bare/dense", &["config.json", "layer000.safetensors"]);
    let e = runnable(&bare, true).unwrap_err();
    assert!(e.contains("bare") && e.contains("no tokenizer.json"), "{e}");
    fs::remove_dir_all(&root).ok();
}

#[test]
fn discovery_finds_nested_checkpoints_and_skips_cache_noise() {
    let root = scratch("scan");
    checkpoint(&root.join("nested/model"));
    checkpoint(&root.join(".hidden/model"));
    checkpoint(&root.join("blobs/abc123"));

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    scan_root(&root, 4, &mut out, &mut seen);

    let names: Vec<&str> = out.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["model"]);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn huggingface_snapshots_use_the_current_revision_and_a_friendly_name() {
    let root = scratch("hf");
    let repo = root.join("models--Qwen--Qwen2.5-0.5B-Instruct");
    checkpoint(&repo.join("snapshots/aaa"));
    checkpoint(&repo.join("snapshots/bbb"));
    fs::create_dir_all(repo.join("refs")).expect("refs");
    fs::write(repo.join("refs/main"), "bbb\n").expect("refs/main");

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    scan_root(&root, 4, &mut out, &mut seen);

    assert_eq!(out.len(), 1, "only the current revision should be listed");
    assert_eq!(out[0].name, "Qwen/Qwen2.5-0.5B-Instruct");
    assert!(out[0].path.ends_with("snapshots/bbb"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_dense_directory_beside_an_expert_container_is_listed_as_packed() {
    let root = scratch("packed");
    checkpoint(&root.join("ornith/dense"));
    fs::write(root.join("ornith/experts.q4"), b"").expect("experts.q4");

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    scan_root(&root, 4, &mut out, &mut seen);

    assert_eq!(out.len(), 1);
    assert_eq!(out[0].name, "ornith");
    assert!(out[0].packed.is_some());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn an_imported_model_with_a_packed_form_is_listed_packed() {
    // `weaver import` of a mixture of experts: the source config at the top,
    // the packed form in `dense/` + `experts.q4`. Listed as a plain checkpoint,
    // the picker and `weaver serve` read the whole GGUF into RAM.
    let root = scratch("imported");
    checkpoint(&root.join("qwen4"));
    checkpoint(&root.join("qwen4/dense"));
    fs::write(root.join("qwen4/experts.q4"), b"").expect("experts.q4");

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    scan_root(&root, 4, &mut out, &mut seen);

    assert_eq!(out.len(), 1, "listed once");
    assert_eq!(out[0].name, "qwen4");
    let (dense, experts) = out[0].packed.as_ref().expect("listed packed");
    assert!(dense.ends_with("qwen4/dense"));
    assert!(experts.ends_with("qwen4/experts.q4"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn ollama_models_are_listed_until_they_are_imported() {
    let root = std::env::temp_dir().join(format!("weaver-ollama-list-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let lib = root.join("library");
    let models = vec![crate::ollama::OllamaModel {
        name: "smol:135m".into(),
        blob: root.join("blob"),
        size: 4 << 30,
    }];
    let (mut out, mut seen) = (Vec::new(), HashSet::new());
    push_ollama_models(models.clone(), &lib, &mut out, &mut seen);
    assert_eq!(out.len(), 1);
    let e = &out[0];
    assert_eq!(e.name, "smol:135m (Ollama)");
    assert_eq!(group_of(&e), Group::Import);
    assert_eq!(e.import_name.as_deref(), Some("smol:135m"));
    assert!(e.gguf);
    let why = e.info.as_ref().err().expect("not imported yet");
    assert!(why.contains("weaver import smol:135m"), "{why}");
    assert!(why.contains("4.0 GiB"), "{why}");
    // Once the import has written config.json, the scan lists that instead.
    fs::create_dir_all(lib.join("smol-135m")).unwrap();
    fs::write(lib.join("smol-135m/config.json"), b"{}").unwrap();
    let (mut out, mut seen) = (Vec::new(), HashSet::new());
    push_ollama_models(models, &lib, &mut out, &mut seen);
    assert!(out.is_empty());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn presenting_sends_only_what_changed() {
    let frame = |text: &str| {
        let mut c = Canvas::new(40, 12, Palette { on: true });
        c.center(5, text, TEXT);
        c.frame()
    };
    present::invalidate();
    let first = present::present(&frame("hello"), 40, 12);
    assert!(first.contains("hello"), "the first frame goes out whole");
    assert_eq!(present::present(&frame("hello"), 40, 12), "", "an unchanged frame sends nothing");
    let next = present::present(&frame("hullo"), 40, 12);
    assert!(next.contains('u') && !next.contains("hello"), "{next:?}");
    assert!(next.len() < first.len() / 4, "a one-letter change is a small update");
    // A new size is sent whole again.
    assert!(present::present(&frame("hullo"), 40, 12).is_empty());
    present::invalidate();
}

#[test]
fn checkpoint_size_follows_symlinks() {
    // A Hugging Face snapshot is links into a blob store: the size must be the
    // blobs', not the links'.
    let root = std::env::temp_dir().join(format!("weaver-size-{}", std::process::id()));
    let (blobs, snap) = (root.join("blobs"), root.join("snap"));
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snap).unwrap();
    fs::write(blobs.join("w"), vec![0u8; 4096]).unwrap();
    std::os::unix::fs::symlink(blobs.join("w"), snap.join("model.safetensors")).unwrap();
    assert_eq!(dir_bytes(&snap), 4096);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_gguf_download_is_listed_and_explains_itself() {
    // The Hugging Face cache layout of a `*-GGUF` repository: a snapshot that
    // holds only the .gguf file, no config.json.
    let root = std::env::temp_dir().join(format!("weaver-gguf-{}", std::process::id()));
    let snap = root.join("models--unsloth--Inkling-2-Mini-GGUF/snapshots/abc123");
    fs::create_dir_all(&snap).unwrap();
    fs::write(snap.join("Inkling-2-Mini-UD-IQ2_XXS.gguf"), b"GGUF").unwrap();
    // A private library, so the user's own imports do not change the result.
    let lib = root.join("library");
    std::env::set_var("WEAVER_PULL_DIR", &lib);
    let (mut out, mut seen) = (Vec::new(), HashSet::new());
    scan_root(&root, 4, &mut out, &mut seen);
    assert_eq!(out.len(), 1, "the GGUF file is listed, not skipped");
    let e = &out[0];
    assert_eq!(e.name, "Inkling-2-Mini · UD-IQ2_XXS");
    assert!(e.gguf && group_of(&e) == Group::Import);
    let why = e.info.as_ref().err().expect("a GGUF entry cannot load");
    assert!(why.contains("weaver import") && why.contains("Inkling-2-Mini-UD-IQ2_XXS.gguf"), "{why}");
    // Once imported, the runnable copy is what the list shows.
    fs::create_dir_all(lib.join("Inkling-2-Mini-UD-IQ2_XXS")).unwrap();
    fs::write(lib.join("Inkling-2-Mini-UD-IQ2_XXS/config.json"), b"{}").unwrap();
    let (mut out, mut seen) = (Vec::new(), HashSet::new());
    scan_root(&root.join("models--unsloth--Inkling-2-Mini-GGUF"), 4, &mut out, &mut seen);
    assert!(out.iter().all(|e| !e.gguf), "an imported GGUF is not listed again");
    std::env::remove_var("WEAVER_PULL_DIR");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn mouse_reports_become_clicks_and_wheel_turns() {
    let mut input = Input::new();
    input.buf.extend_from_slice(b"\x1b[<0;12;22M\x1b[<32;14;22M\x1b[<0;12;22m\x1b[<65;3;4Mx");
    assert_eq!(input.next_key(), Some(Key::Mouse(Mouse { kind: MouseKind::Click, x: 11, y: 21 })));
    assert_eq!(input.next_key(), Some(Key::Mouse(Mouse { kind: MouseKind::Drag, x: 13, y: 21 })));
    assert_eq!(input.next_key(), Some(Key::Mouse(Mouse { kind: MouseKind::Release, x: 11, y: 21 })));
    assert_eq!(input.next_key(), Some(Key::Mouse(Mouse { kind: MouseKind::WheelDown, x: 2, y: 3 })));
    assert_eq!(input.next_key(), Some(Key::Char('x')));
    // Half a report waits for the rest instead of turning into Escape.
    input.buf.extend_from_slice(b"\x1b[<0;1");
    assert_eq!(input.next_key(), None);
    input.buf.extend_from_slice(b"0;5M");
    assert_eq!(input.next_key(), Some(Key::Mouse(Mouse { kind: MouseKind::Click, x: 9, y: 4 })));
}

#[test]
fn a_model_is_found_by_any_part_of_its_name() {
    let entry = |name: &str, path: &str| ModelEntry {
        name: name.into(),
        path: PathBuf::from(path),
        packed: None,
        info: Err("not inspected".into()),
        custom: false,
        gguf: false,
        import_name: None,
        partial: false,
    };
    let ok = |name: &str, path: &str| ModelEntry { info: Ok(info_stub()), ..entry(name, path) };
    let mut gguf = ok("ornith35b-gguf", "/m/ornith35b-gguf");
    gguf.name = "ornith35b · gguf".into();
    let models = vec![
        ok("Ornith-1.5-35B-A3B", "/m/ornith35b"),
        ok("Ornith-1.5-9B", "/m/Ornith-1.5-9B"),
        ok("Qwen3-30B-A3B", "/m/qwen3"),
        gguf,
    ];
    assert_eq!(find_models(&models, "ornith 35b"), vec![0]);
    assert_eq!(find_models(&models, "ORNITH 9b"), vec![1]);
    assert_eq!(find_models(&models, "ornith").len(), 3);
    assert_eq!(find_models(&models, "qwen 3"), vec![2]);
    assert!(find_models(&models, "llama").is_empty());
    // A folder named `ornith35b` matches the words, but not word for word.
    assert_eq!(find_models(&models, "ornith 35b"), vec![0]);
    assert_eq!(find_models(&models, "gguf"), vec![3]);
    let small = vec![ok("models--Qwen--Qwen2.5-0.5B-Instruct", "/m/q05"), ok("Qwen2.5-7B-Instruct", "/m/q7")];
    assert_eq!(find_models(&small, "qwen 0.5b"), vec![0]);
}

fn info_stub() -> ModelInfo {
    ModelInfo {
        arch: "Dense".into(),
        attention: "GQA".into(),
        layers: 1,
        vocab: 1,
        kv_heads: 1,
        head_dim: 1,
        max_ctx: None,
        bytes: 1,
        params: 0.0,
        active: 0,
        instruct: true,
    }
}

#[test]
fn base64_matches_the_standard_alphabet() {
    assert_eq!(clip::base64(b""), "");
    assert_eq!(clip::base64(b"f"), "Zg==");
    assert_eq!(clip::base64(b"fo"), "Zm8=");
    assert_eq!(clip::base64(b"foo"), "Zm9v");
    assert_eq!(clip::base64("héllo wörld".as_bytes()), "aMOpbGxvIHfDtnJsZA==");
}

fn chat_with_reply(text: &str) -> Chat {
    let mut chat = Chat::new();
    chat.messages.push(ChatMessage { role: ChatRole::Assistant, text: text.into(), thinking: None, detail: None });
    chat
}

#[test]
fn a_selection_copies_a_wrapped_paragraph_as_one_line() {
    let (w, h) = (100, 40);
    let long = "word ".repeat(60);
    let mut chat = chat_with_reply(&format!("{}\n\nsecond paragraph\n```\n  indented code\n```", long.trim()));
    let rows = chat.transcript(chat_layout(w, h).page_w, None);
    assert!(rows.len() > 4, "the paragraph should wrap");
    chat.sel = Some((At { line: 0, col: 0 }, At { line: rows.len() - 1, col: usize::MAX }));
    let text = chat.selected_text(w, h);
    assert_eq!(text, format!("{}\n\nsecond paragraph\n  indented code", long.trim()));
}

#[test]
fn a_selection_takes_only_the_cells_dragged_over() {
    let (w, h) = (100, 40);
    let mut chat = chat_with_reply("alpha **beta** gamma");
    // Markup is not on screen, so it is not copied either.
    chat.sel = Some((At { line: 0, col: 6 }, At { line: 0, col: 9 }));
    assert_eq!(chat.selected_text(w, h), "beta");
    // Dragged right to left, the same cells.
    chat.sel = Some((At { line: 0, col: 9 }, At { line: 0, col: 6 }));
    assert_eq!(chat.selected_text(w, h), "beta");
    chat.select_word(At { line: 0, col: 13 }, w, h);
    assert_eq!(chat.selected_text(w, h), "gamma");
    // Indentation every copied line shares is dropped; relative indent stays.
    let mut chat = chat_with_reply("    one\n      two\n    three");
    chat.sel = Some((At { line: 0, col: 0 }, At { line: 2, col: usize::MAX }));
    assert_eq!(chat.selected_text(w, h), "one\n  two\nthree");
}

#[test]
fn a_drag_selects_and_scrolls_at_the_edge() {
    let (w, h) = (100, 30);
    let body: Vec<String> = (0..80).map(|i| format!("line {i}")).collect();
    let mut chat = chat_with_reply(&body.join("\n"));
    let layout = chat_layout(w, h);
    let x = layout.win.x + 4;
    let y = layout.chat_y + 3;
    chat.mouse(Mouse { kind: MouseKind::Click, x, y }, w, h);
    chat.mouse(Mouse { kind: MouseKind::Drag, x: x + 3, y: y + 1 }, w, h);
    assert!(chat.sel.is_some());
    // Held above the conversation, it scrolls back and the selection grows.
    chat.mouse(Mouse { kind: MouseKind::Drag, x, y: 0 }, w, h);
    let before = chat.selected_text(w, h).lines().count();
    let mut moved = 0;
    for _ in 0..50 {
        chat.edge_scrolled = None;
        if chat.edge_scroll(w, h) {
            moved += 1;
        }
    }
    assert!(moved > 10, "scrolled {moved}");
    assert!(chat.scroll > 10);
    assert!(chat.selected_text(w, h).lines().count() > before);
    chat.mouse(Mouse { kind: MouseKind::Release, x, y: 0 }, w, h);
    assert!(chat.pointer.is_none() && chat.press.is_none());
    assert!(chat.copied.is_some());

    // A double click takes the word under it; a single one lets go.
    let mut chat = chat_with_reply("alpha beta gamma");
    // A short conversation starts at the top of the window.
    let y = layout.chat_y;
    let click = Mouse { kind: MouseKind::Click, x: x + 7, y };
    let up = Mouse { kind: MouseKind::Release, ..click };
    for m in [click, up, click, up] {
        chat.mouse(m, w, h);
    }
    assert_eq!(chat.selected_text(w, h), "beta");
    chat.mouse(click, w, h);
    assert!(chat.sel.is_none());
}
