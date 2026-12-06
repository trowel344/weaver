//! Byte-level BPE, read from a HuggingFace `tokenizer.json`.
//!
//! No dependency: the whole tokenizer is a vocabulary, a merge rank table and
//! GPT-2's byte-to-unicode table. Everything that can differ between families is
//! read out of the file — the vocabulary, the merge order, and the added tokens
//! (which are matched before BPE, so `<|im_start|>` is one token and not a pile
//! of punctuation).
//!
//! The pre-tokenizer is a hand-written approximation of the GPT-2/Qwen regex
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
//! `\p{L}` is `char::is_alphabetic` and `\p{N}` is `char::is_numeric`; `\p{M}`
//! (combining marks) has no `std` predicate, so a range table stands in for it.
//! For ASCII — which is what a prompt is — the split is exact, and it is exact
//! for the digit rule that matters most here: Qwen splits digits one at a time.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use weaver_model::json::Json;

/// GPT-2's byte↔unicode table, derived rather than typed out: the bytes that are
/// printable stay themselves, the rest are remapped above U+0100 so that every
/// token is valid UTF-8 inside the vocabulary.
fn byte_table() -> ([char; 256], HashMap<char, u8>) {
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
        enc[b as usize] = c;
        dec.insert(c, b as u8);
    }
    (enc, dec)
}

/// `\p{M}`: the combining-mark blocks a prompt realistically hits.
fn is_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

fn is_lm(c: char) -> bool {
    c.is_alphabetic() || is_mark(c)
}

fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_lm(c) && !c.is_numeric()
}

const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

/// Split text the way the pre-tokenizer does. Each piece then goes through BPE
/// independently, which is why `" world"` and `"world"` are different tokens.
pub fn split_pieces(s: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = cs[i].0;
        let mut j = i;
        let c = cs[i].1;

        // 1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — alternatives in order, as written.
        if c == '\'' {
            let mut tail = String::new();
            for &(_, ch) in cs.iter().take((i + 4).min(n)).skip(i) {
                tail.push(ch.to_ascii_lowercase());
            }
            if let Some(p) = CONTRACTIONS.iter().find(|p| tail.starts_with(**p)) {
                j = i + p.chars().count();
            }
        }

        // 2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` — an optional non-letter prefix
        //    (a space, a quote, a `#`) glued to the following word.
        if j == i {
            if is_lm(c) {
                j = i;
                while j < n && is_lm(cs[j].1) {
                    j += 1;
                }
            } else if !matches!(c, '\r' | '\n') && !c.is_numeric() && i + 1 < n && is_lm(cs[i + 1].1) {
                j = i + 1;
                while j < n && is_lm(cs[j].1) {
                    j += 1;
                }
            }
        }

        // 3. `\p{N}` — one digit at a time. This is the Qwen rule, not GPT-2's.
        if j == i && c.is_numeric() {
            j = i + 1;
        }

        // 4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` — punctuation, with a leading space
        //    if one is attached and trailing newlines captured.
        if j == i {
            let mut k = i;
            if c == ' ' && i + 1 < n && is_punct(cs[i + 1].1) {
                k = i + 1;
            }
            if k < n && is_punct(cs[k].1) {
                j = k + 1;
                while j < n && is_punct(cs[j].1) {
                    j += 1;
                }
                while j < n && matches!(cs[j].1, '\r' | '\n') {
                    j += 1;
                }
            }
        }

        // 5. Whitespace. `\s*[\r\n]+|\s+(?!\S)|\s+`: a run ending in a newline is
        //    cut at the newline; anything else is one piece.
        if j == i {
            j = i;
            while j < n && cs[j].1.is_whitespace() {
                j += 1;
            }
            if j == i {
                j = i + 1; // unreachable in practice, but never loop forever
            } else if let Some(last) = (i..j).rev().find(|&k| matches!(cs[k].1, '\r' | '\n')) {
                // `\s*[\r\n]+`: greedy, then backtracked to the last newline.
                j = last + 1;
            } else if j < n && j - i >= 2 {
                // `\s+(?!\S)`: a run before a word leaves its last space to the
                // word, which then takes it as its prefix (`"  x"` is `" "`, `" x"`).
                j -= 1;
            }
        }

        let end = cs.get(j).map(|&(b, _)| b).unwrap_or(s.len());
        out.push(&s[start..end]);
        i = j;
    }
    out
}

/// Which pre-tokenizer regex the file carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitKind {
    /// GPT-2 / Qwen: contractions first, `[\p{L}\p{M}]+` words, one digit at a time.
    Qwen,
    /// GPT-4o (`o200k`): case-split words with contractions glued on, digits in
    /// threes, punctuation runs that keep a trailing `/` or newline.
    O200k,
}

impl SplitKind {
    /// Chosen from the `Split` pattern in the file: only the o200k shape
    /// distinguishes upper- from lower-case letter classes.
    fn from_json(j: &Json) -> SplitKind {
        fn find(j: &Json) -> Option<String> {
            match j {
                Json::Obj(kv) => {
                    if let Some(Json::Str(r)) = j.get("pattern").and_then(|p| p.get("Regex")) {
                        return Some(r.clone());
                    }
                    kv.iter().find_map(|(_, v)| find(v))
                }
                Json::Arr(a) => a.iter().find_map(find),
                _ => None,
            }
        }
        match j.get("pre_tokenizer").and_then(find) {
            Some(r) if r.contains(r"\p{Lu}") && r.contains(r"\p{Ll}") => SplitKind::O200k,
            _ => SplitKind::Qwen,
        }
    }
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !is_mark(c)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: a letter that is not lower case, or a mark.
fn is_upperish(c: char) -> bool {
    (is_letter(c) && !c.is_lowercase()) || is_mark(c)
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: a letter that is not upper case, or a mark.
fn is_lowerish(c: char) -> bool {
    (is_letter(c) && !c.is_uppercase()) || is_mark(c)
}

/// Split the way the o200k regex does:
/// `[^\r\n\p{L}\p{N}]?[U]*[L]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
/// `|[^\r\n\p{L}\p{N}]?[U]+[L]*(?i:...)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*`
/// `|\s*[\r\n]+|\s+(?!\S)|\s+`, alternatives in order with the regex's
/// greedy-then-backtrack semantics.
pub fn split_pieces_o200k(s: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let ch = |k: usize| cs[k].1;
    let run = |k: usize, f: &dyn Fn(char) -> bool| -> usize {
        let mut e = k;
        while e < n && f(cs[e].1) {
            e += 1;
        }
        e - k
    };
    let contraction = |k: usize| -> usize {
        if k >= n || ch(k) != '\'' {
            return 0;
        }
        let tail: String = cs[k..(k + 3).min(n)].iter().map(|&(_, c)| c.to_ascii_lowercase()).collect();
        CONTRACTIONS.iter().find(|p| tail.starts_with(**p)).map_or(0, |p| p.chars().count())
    };
    let prefix_ok = |c: char| !matches!(c, '\r' | '\n') && !is_letter(c) && !c.is_numeric();
    // Alternatives 1 and 2 from start `k`.
    let word = |k: usize, upper_first: bool| -> Option<usize> {
        if k >= n {
            return None;
        }
        let a_max = run(k, &is_upperish);
        let end = if upper_first {
            if a_max == 0 {
                return None;
            }
            k + a_max + run(k + a_max, &is_lowerish)
        } else {
            let mut found = None;
            for a in (0..=a_max).rev() {
                let l = run(k + a, &is_lowerish);
                if l >= 1 {
                    found = Some(k + a + l);
                    break;
                }
            }
            found?
        };
        Some(end + contraction(end))
    };
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = ch(i);
        let mut j = None;
        for upper_first in [false, true] {
            if j.is_some() {
                break;
            }
            if prefix_ok(c) {
                j = word(i + 1, upper_first);
            }
            if j.is_none() {
                j = word(i, upper_first);
            }
        }
        if j.is_none() && c.is_numeric() {
            j = Some(i + run(i, &|c: char| c.is_numeric()).min(3));
        }
        if j.is_none() {
            let punct = |c: char| !c.is_whitespace() && !is_letter(c) && !c.is_numeric();
            for k in [if c == ' ' { Some(i + 1) } else { None }, Some(i)].into_iter().flatten() {
                let p = if k < n { run(k, &punct) } else { 0 };
                if p >= 1 {
                    let e = k + p;
                    j = Some(e + run(e, &|c: char| matches!(c, '\r' | '\n' | '/')));
                    break;
                }
            }
        }
        if j.is_none() && c.is_whitespace() {
            let r = run(i, &|c: char| c.is_whitespace());
            if let Some(last) = (i..i + r).rev().find(|&k| matches!(ch(k), '\r' | '\n')) {
                j = Some(last + 1);
            } else if i + r == n {
                j = Some(n);
            } else if r >= 2 {
                j = Some(i + r - 1);
            } else {
                j = Some(i + r);
            }
        }
        let j = j.unwrap_or(i + 1).max(i + 1);
        let end = cs.get(j).map(|&(b, _)| b).unwrap_or(s.len());
        out.push(&s[cs[i].0..end]);
        i = j;
    }
    out
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// `(a, b) -> (rank, merged)`, keyed by ids so a merge is two integer lookups.
    merges: HashMap<(u32, u32), (u32, u32)>,
    id_bytes: Vec<Vec<u8>>,
    byte_id: [u32; 256],
    /// Added tokens, longest first, matched before BPE.
    special: Vec<(String, u32)>,
    /// Stop tokens: `<|im_end|>` and `<|endoftext|>` when the file has them,
    /// and `tokenizer_config.json`'s `eos_token`.
    pub eos: Vec<u32>,
    split: SplitKind,
    /// `ignore_merges`: a piece that is itself in the vocabulary is one token.
    ignore_merges: bool,
    byte_char: [char; 256],
    /// `tokenizer_config.json`'s `chat_template` (empty without one): what a
    /// server consults for a family's own prompt format.
    pub chat_template: String,
}

impl Tokenizer {
    /// `dir/tokenizer.json`, or the parent directory's when a dense subdirectory
    /// is passed (the packed layout puts weights in `dense/` and the tokenizer
    /// next to it).
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Tokenizer> {
        let dir = dir.as_ref();
        let mut candidates = vec![dir.join("tokenizer.json")];
        if let Some(p) = dir.parent() {
            candidates.push(p.join("tokenizer.json"));
        }
        for path in candidates {
            if let Ok(text) = std::fs::read_to_string(&path) {
                let mut tk = Self::from_json(&text)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e}", path.display())))?;
                let cfg = path.with_file_name("tokenizer_config.json");
                if let Some(j) = std::fs::read_to_string(cfg).ok().and_then(|t| Json::parse(&t).ok()) {
                    if let Some(eos) = j.get("eos_token").and_then(|e| e.as_str().or_else(|| e.get("content").and_then(|c| c.as_str()))) {
                        tk.add_eos(eos);
                    }
                    if let Some(t) = j.get("chat_template").and_then(|t| t.as_str()) {
                        tk.chat_template = t.to_string();
                    }
                }
                return Ok(tk);
            }
        }
        Err(io::Error::new(io::ErrorKind::NotFound, format!("no tokenizer.json under {}", dir.display())))
    }

    pub fn from_json(text: &str) -> Result<Tokenizer, String> {
        let j = Json::parse(text)?;
        let model = j.get("model").ok_or("tokenizer.json: no `model`")?;
        let ty = model.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if ty != "BPE" {
            return Err(format!("tokenizer: model type `{ty}` unsupported (BPE only)"));
        }
        let (enc, dec) = byte_table();

        let mut vocab = HashMap::new();
        let mut max_id = 0u32;
        let obj = model.get("vocab").and_then(|v| v.as_object()).ok_or("tokenizer.json: no `vocab`")?;
        for (k, v) in obj {
            let id = v.as_u64().ok_or("tokenizer.json: non-integer id")? as u32;
            vocab.insert(k.clone(), id);
            max_id = max_id.max(id);
        }

        let mut special = Vec::new();
        if let Some(arr) = j.get("added_tokens").and_then(|a| a.as_array()) {
            for a in arr {
                let content = a.get("content").and_then(|c| c.as_str()).unwrap_or("");
                let id = a.get("id").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
                if !content.is_empty() {
                    special.push((content.to_string(), id));
                    max_id = max_id.max(id);
                }
            }
        }
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut tk = Tokenizer {
            vocab,
            merges: HashMap::new(),
            id_bytes: vec![Vec::new(); max_id as usize + 1],
            byte_id: [0; 256],
            special,
            eos: Vec::new(),
            split: SplitKind::from_json(&j),
            ignore_merges: matches!(model.get("ignore_merges"), Some(Json::Bool(true))),
            byte_char: enc,
            chat_template: String::new(),
        };

        for b in 0..256usize {
            let s = enc[b].to_string();
            tk.byte_id[b] = tk.vocab.get(&s).copied().unwrap_or(0);
        }
        let entries: Vec<(String, u32)> = tk.vocab.iter().map(|(k, &v)| (k.clone(), v)).collect();
        for (k, id) in entries {
            let mut bytes = Vec::with_capacity(k.len());
            for c in k.chars() {
                match dec.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            tk.id_bytes[id as usize] = bytes;
        }
        for (content, id) in tk.special.clone() {
            if tk.id_bytes[id as usize].is_empty() {
                tk.id_bytes[id as usize] = content.into_bytes();
            }
        }

        let mut raw: Vec<(String, String)> = Vec::new();
        if let Some(arr) = model.get("merges").and_then(|m| m.as_array()) {
            for m in arr {
                match m {
                    Json::Str(s) => {
                        if let Some((a, b)) = s.split_once(' ') {
                            raw.push((a.to_string(), b.to_string()));
                        }
                    }
                    Json::Arr(pair) if pair.len() == 2 => {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            raw.push((a.to_string(), b.to_string()));
                        }
                    }
                    _ => {}
                }
            }
        }
        for (rank, (a, b)) in raw.iter().enumerate() {
            let (Some(&ia), Some(&ib)) = (tk.vocab.get(a.as_str()), tk.vocab.get(b.as_str())) else {
                continue;
            };
            let Some(&im) = tk.vocab.get(&format!("{a}{b}")) else {
                continue;
            };
            tk.merges.insert((ia, ib), (rank as u32, im));
        }

        for want in ["<|im_end|>", "<|endoftext|>"] {
            let id = tk
                .vocab
                .get(want)
                .copied()
                .or_else(|| tk.special.iter().find(|(c, _)| c == want).map(|&(_, id)| id));
            if let Some(id) = id {
                if !tk.eos.contains(&id) {
                    tk.eos.push(id);
                }
            }
        }
        Ok(tk)
    }

    /// Add `content` (an added token or a vocabulary entry) to the stop set.
    pub fn add_eos(&mut self, content: &str) {
        let id = self.special.iter().find(|(c, _)| c == content).map(|&(_, id)| id).or_else(|| self.vocab.get(content).copied());
        if let Some(id) = id {
            if !self.eos.contains(&id) {
                self.eos.push(id);
            }
        }
    }

    /// Whether `id` is an added (control) token.
    pub fn is_special(&self, id: u32) -> bool {
        self.special.iter().any(|&(_, s)| s == id)
    }

    /// The id of an added token, by its text.
    pub fn special_id(&self, content: &str) -> Option<u32> {
        self.special.iter().find(|(c, _)| c == content).map(|&(_, id)| id)
    }

    pub fn vocab_len(&self) -> usize {
        self.id_bytes.len()
    }

    /// True when the tokenizer has both reasoning delimiters as atomic
    /// tokens. Qwen3-family checkpoints advertise thinking this way, and the
    /// chat template opens the block for them; other families do not have it.
    pub fn supports_thinking(&self) -> bool {
        ["\u{3c}think\u{3e}", "\u{3c}/think\u{3e}"].iter().all(|want| {
            self.special.iter().any(|(content, _)| content == want)
                || self.vocab.contains_key(*want)
        })
    }

    pub fn encode(&self, s: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = s;
        while !rest.is_empty() {
            if let Some((content, id)) = self.special.iter().find(|(c, _)| rest.starts_with(c.as_str())) {
                out.push(*id);
                rest = &rest[content.len()..];
                continue;
            }
            // Plain text up to the next added token (checked at char boundaries).
            let mut end = rest.len();
            for (bi, _) in rest.char_indices().skip(1) {
                if self.special.iter().any(|(c, _)| rest[bi..].starts_with(c.as_str())) {
                    end = bi;
                    break;
                }
            }
            let pieces = match self.split {
                SplitKind::Qwen => split_pieces(&rest[..end]),
                SplitKind::O200k => split_pieces_o200k(&rest[..end]),
            };
            for piece in pieces {
                out.extend(self.bpe(piece));
            }
            rest = &rest[end..];
        }
        out
    }

    fn bpe(&self, piece: &str) -> Vec<u32> {
        if self.ignore_merges {
            let mapped: String = piece.bytes().map(|b| self.byte_char[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&mapped) {
                return vec![id];
            }
        }
        let mut ids: Vec<u32> = piece.bytes().map(|b| self.byte_id[b as usize]).collect();
        while ids.len() > 1 {
            // Lowest-rank pair, then merge every occurrence of it, as BPE does.
            let mut best: Option<(u32, (u32, u32))> = None;
            for w in ids.windows(2) {
                let pair = (w[0], w[1]);
                if let Some(&(rank, _)) = self.merges.get(&pair) {
                    if best.map_or(true, |(r, _)| rank < r) {
                        best = Some((rank, pair));
                    }
                }
            }
            let Some((_, pair)) = best else { break };
            let merged = self.merges[&pair].1;
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
        }
        ids
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(b) = self.id_bytes.get(id as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tokenizer {
        // `a`, `b`, `ab`, `c`, space and a newline, with one merge: `a b -> ab`.
        let json = r#"{
          "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3, "\u0120": 4, "\u010a": 5},
            "merges": ["a b"]
          },
          "added_tokens": [{"id": 6, "content": "<|im_end|>", "special": true}]
        }"#;
        Tokenizer::from_json(json).unwrap()
    }

    #[test]
    fn byte_table_round_trips_every_byte() {
        let (enc, dec) = byte_table();
        for b in 0..256u32 {
            assert_eq!(dec[&enc[b as usize]], b as u8);
        }
        // Printable ASCII is itself; control bytes are remapped above U+00FF.
        assert_eq!(enc[b'a' as usize], 'a');
        assert_eq!(enc[b'\n' as usize], '\u{010a}');
    }

    #[test]
    fn merges_apply_in_rank_order() {
        let tk = tiny();
        assert_eq!(tk.encode("ab"), vec![2]);
        assert_eq!(tk.encode("ac"), vec![0, 3], "no merge for a c");
        assert_eq!(tk.decode(&[0, 1, 3]), "abc");
    }

    #[test]
    fn added_tokens_are_atomic_and_are_stops() {
        let tk = tiny();
        assert_eq!(tk.encode("<|im_end|>"), vec![6]);
        assert_eq!(tk.encode("a<|im_end|>b"), vec![0, 6, 1]);
        assert!(tk.eos.contains(&6));
    }

    #[test]
    fn reasoning_tokens_are_recognised() {
        let json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"a":0}},"merges":[]}},"added_tokens":[{{"id":1,"content":"{}"}},{{"id":2,"content":"{}"}}]}}"#,
            "\u{3c}think\u{3e}",
            "\u{3c}/think\u{3e}"
        );
        assert!(Tokenizer::from_json(&json).unwrap().supports_thinking());
        assert!(!tiny().supports_thinking());
    }

    #[test]
    fn split_is_the_gpt2_shape() {
        assert_eq!(split_pieces("Hello, world!"), vec!["Hello", ",", " world", "!"]);
        assert_eq!(split_pieces("don't"), vec!["don", "'t"]);
        assert_eq!(split_pieces("x 42"), vec!["x", " ", "4", "2"], "digits split one by one");
        assert_eq!(split_pieces("a\nb"), vec!["a", "\n", "b"]);
    }

    #[test]
    fn never_splits_inside_a_multibyte_char() {
        // The pre-tokenizer must return slices on char boundaries; `ü` is 2 bytes
        // and a bad `end` would panic the slice above.
        let pieces = split_pieces("grüße, welt");
        assert_eq!(pieces.concat(), "grüße, welt");
        for p in pieces {
            assert!(!p.is_empty());
        }
    }
}
