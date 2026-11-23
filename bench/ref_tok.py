#!/usr/bin/env python3
"""Dump HuggingFace `tokenizers` encodings of a fixed battery of strings.

    python bench/ref_tok.py <dir with tokenizer.json> <out.json>

The output is a JSON list of {"text", "ids"}; `tests/tokenizer_ref.rs` checks
Weaver's tokenizer reproduces every one.
"""

import json
import sys

from tokenizers import Tokenizer

CASES = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "don't, I'm, they're, we've, you'll, she'd, IT'S, DON'T",
    "x 42 1234567 3.14159 -0.5e10 2026-11-22",
    "  leading spaces and   inner   runs  ",
    "line one\nline two\r\n\n\nline five\n",
    "tabs\tand\t\tmore\t",
    "camelCaseWord PascalCase HTTPServer getHTTPResponseCode iPhone",
    "def f(x):\n    return x**2 + 1  # comment\n",
    "path/to/file.rs and https://example.com/a/b?c=d&e=f",
    "{\"key\": [1, 2, 3], \"nested\": {\"a\": null}}",
    "grüße, welt — naïve café résumé",
    "Ελληνικά και русский текст",
    "中文分词测试，日本語のテキスト、한국어 문장",
    "emoji 🙂👍🏽 and symbols ©®™ ∑∫√",
    "<|message_user|><|content_text|>Hi there<|end_message|>",
    "!!! ??? ... --- *** ///",
    "Á combining é marks",
    "",
    " ",
    "\n",
    "1,000,000 dollars; 12:30pm; v2.0.1",
]


def main(d, out):
    tk = Tokenizer.from_file(d + "/tokenizer.json")
    rows = [{"text": t, "ids": tk.encode(t, add_special_tokens=False).ids} for t in CASES]
    json.dump(rows, open(out, "w"), ensure_ascii=False)
    print(len(rows), "cases")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
