//! Stops weaver before it runs the machine out of memory.
//!
//! The kernel's own answer to a full machine comes late: first it swaps the
//! desktop out and the box freezes for a minute or more, then the OOM killer
//! takes the largest process. The journal on the development laptop holds ~45
//! such kills of weaver and its tools between 2026-11-22 and 2026-12-14, each
//! at 6-12.6 GB, from different causes (a whole GGUF read into RAM, a bench at
//! the wrong size, a KV cache planned too long) -- every one of them a sizing
//! bug, and every one of them took the machine down with it.
//!
//! Sizing can be wrong again, so this guard does not trust it. A thread reads
//! what the machine (or this process's cgroup, via
//! [`crate::budget::mem_available_bytes`]) still has free, ten times a second.
//! When that falls under a floor while weaver itself holds a real share of the
//! memory, weaver stops with a message that says what happened and what to try,
//! instead of being killed silently after the box has frozen.
//!
//! It also raises weaver's `oom_score_adj`, so if something does get past the
//! guard the kernel kills weaver and not the desktop or the browser.
//!
//! `WEAVER_MEM_GUARD=0` turns it off; `WEAVER_MEM_FLOOR_MIB=N` sets the floor.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;
use std::time::Duration;

/// How often the guard looks. Loading a model can grow by ~1 GB a second, so
/// at this rate the floor is crossed by at most ~100 MB before it acts.
const PERIOD: Duration = Duration::from_millis(100);

/// Below this much of its own anonymous memory weaver is not the cause of a
/// full machine, and stopping it would not save the machine either.
const MIN_OWN_ANON: u64 = 1 << 30;

/// The smallest floor, whatever the machine's size.
const MIN_FLOOR: u64 = 512 << 20;

/// The `oom_score_adj` weaver asks for: above every desktop process (0), so
/// the kernel picks weaver first. Raising one's own score needs no privilege.
const OOM_SCORE_ADJ: i32 = 500;

static START: Once = Once::new();

/// Set while the terminal chat owns the screen, so a stop can hand the
/// terminal back before printing why.
pub(crate) static FULLSCREEN: AtomicBool = AtomicBool::new(false);

/// Start the guard (once per process; later calls do nothing).
pub fn start() {
    START.call_once(|| {
        raise_oom_score();
        if std::env::var("WEAVER_MEM_GUARD").is_ok_and(|v| v == "0") {
            return;
        }
        let floor = floor_from(
            std::env::var("WEAVER_MEM_FLOOR_MIB").ok().as_deref(),
            crate::budget::mem_total_bytes(),
        );
        let _ = std::thread::Builder::new().name("weaver-memguard".into()).spawn(move || loop {
            std::thread::sleep(PERIOD);
            let (Some(free), Some(own)) = (crate::budget::mem_available_bytes(), own_anon_bytes()) else {
                continue;
            };
            if should_stop(free, own, floor) {
                stop(free, own, floor);
            }
        });
    });
}

/// The floor: `WEAVER_MEM_FLOOR_MIB` when it parses, else 4% of the machine's
/// RAM and never under 512 MiB (627 MiB on a 15.3 GiB laptop).
fn floor_from(value: Option<&str>, total: Option<u64>) -> u64 {
    if let Some(mib) = value.and_then(|v| v.trim().parse::<u64>().ok()) {
        return mib << 20;
    }
    total.map_or(MIN_FLOOR, |t| (t / 25).max(MIN_FLOOR))
}

/// Whether to stop: the machine is under the floor and weaver is a real part
/// of why.
fn should_stop(free: u64, own_anon: u64, floor: u64) -> bool {
    free < floor && own_anon >= MIN_OWN_ANON
}

/// This process's anonymous resident memory (`RssAnon`): its own allocations,
/// not the model files the page cache can drop.
fn own_anon_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|l| l.starts_with("RssAnon:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

fn raise_oom_score() {
    let path = "/proc/self/oom_score_adj";
    let now: i32 = std::fs::read_to_string(path).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    if now < OOM_SCORE_ADJ {
        let _ = std::fs::write(path, OOM_SCORE_ADJ.to_string());
    }
}

fn stop(free: u64, own: u64, floor: u64) -> ! {
    use std::io::Write;
    if FULLSCREEN.load(Ordering::SeqCst) {
        // The same sequence the terminal chat's own exit writes.
        print!("\x1b]111\x1b\\\x1b[0m\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l");
        let _ = std::io::stdout().flush();
        let _ = std::process::Command::new("stty").arg("sane").status();
    }
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let msg = format!(
        "\nweaver stopped: the computer was about to run out of memory.\n\
         weaver was using {:.1} GB and only {:.1} GB was left (it stops below {:.1} GB, before \
         the system freezes).\n\
         To fit: plan a shorter conversation (--ctx 8192), turn the RAM cache down \
         (WEAVER_RAM_GIB=2) or off (WEAVER_RAM_GIB=0), or close other programs.\n\
         If this keeps happening with the same model, please report it with this message.\n",
        gb(own),
        gb(free),
        gb(floor),
    );
    // stderr is the TUI's log file while the chat is open; the user sees stdout.
    if FULLSCREEN.load(Ordering::SeqCst) {
        print!("{msg}");
        let _ = std::io::stdout().flush();
    }
    eprint!("{msg}");
    let _ = std::io::stderr().flush();
    std::process::exit(3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_floor_scales_with_the_machine_and_takes_an_override() {
        let gib = 1u64 << 30;
        assert_eq!(floor_from(None, Some(16 * gib)), 16 * gib / 25);
        assert_eq!(floor_from(None, Some(4 * gib)), MIN_FLOOR, "small machines keep 512 MiB");
        assert_eq!(floor_from(None, None), MIN_FLOOR);
        assert_eq!(floor_from(Some("2048"), Some(16 * gib)), 2 * gib);
        assert_eq!(floor_from(Some("lots"), Some(16 * gib)), 16 * gib / 25, "a typo keeps the default");
    }

    #[test]
    fn it_stops_only_when_weaver_is_part_of_the_problem() {
        let (gib, floor) = (1u64 << 30, 600u64 << 20);
        assert!(should_stop(500 << 20, 9 * gib, floor), "weaver is big and the box is full");
        assert!(!should_stop(2 * gib, 9 * gib, floor), "room left");
        assert!(!should_stop(500 << 20, 200 << 20, floor), "another program filled the box");
    }

    #[test]
    fn this_process_can_read_its_own_memory() {
        assert!(own_anon_bytes().is_some_and(|b| b > 0));
    }
}
