//! Copying selected chat text to the clipboard.
//!
//! Two routes, both taken: an OSC 52 sequence, which asks the terminal itself
//! to set the clipboard (and works over SSH), and a local clipboard program
//! (`wl-copy`, `xclip` or `xsel`), because VTE terminals such as GNOME
//! Terminal ignore OSC 52.

#![allow(unused_imports)]
use super::*;

/// Put `text` on the clipboard. True if a local clipboard program took it;
/// false means only the terminal was asked, which may or may not honour it.
pub(crate) fn copy(text: &str) -> bool {
    // Tests drive selections end to end; they must not touch the real clipboard.
    if cfg!(test) {
        return false;
    }
    print!("\x1b]52;c;{}\x07", base64(text.as_bytes()));
    let _ = io::stdout().flush();

    let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
    let x11 = std::env::var_os("DISPLAY").is_some();
    let mut tools: Vec<(&str, &[&str])> = Vec::new();
    if wayland {
        tools.push(("wl-copy", &[]));
    }
    if x11 {
        tools.push(("xclip", &["-selection", "clipboard"]));
        tools.push(("xsel", &["--clipboard", "--input"]));
    }
    for (cmd, args) in tools {
        let Ok(mut child) = Command::new(cmd)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(text.as_bytes()).is_err() {
                let _ = child.kill();
                let _ = child.wait();
                continue;
            }
        }
        // The program forks a copy that keeps serving the clipboard; reap the
        // parent off this thread so a slow one never stalls the screen.
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        return true;
    }
    false
}

pub(crate) fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ABC[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}
