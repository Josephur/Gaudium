#!/usr/bin/env python3
"""The engine's tokenizer against the Hugging Face `tokenizers` library, with no card.

    uv run --with tokenizers tools/api_check/hf_tokenizer_check.py --gaudium <bin> <model dir>...

For every model directory (its tokenizer.json) and every text of a fixed set (English, code, several
scripts, emoji, numbers, runs of whitespace, chat markup with added tokens), the token ids of
`gaudium --tokenize <dir> <text>` are compared with `Tokenizer.encode(text, add_special_tokens=False)`
(added tokens in the text are matched, nothing is prepended), and the engine's decoding of its ids with
`Tokenizer.decode(ids, skip_special_tokens=False)`. Extra texts: --text (repeatable) or --text-file
(one text per line, `\\n` for a newline). Exit status 0 when every comparison is equal.

    uv run --with tokenizers tools/api_check/hf_tokenizer_check.py --write-ids <file.json> <model dir>

writes the library's ids of every text instead, for a host test that compares the engine with them
where no Python is at hand. It runs no engine and takes one model directory.
"""

import argparse
import json
import re
import subprocess
import sys

from tokenizers import Tokenizer

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "I'm you're we've they'll she'd IT'S WE'RE",
    "iPhone McDonald's NASA's JavaScript XMLHttpRequest",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n",
    "fn main() {\n\tlet v: Vec<u32> = (0..10).collect();\n\tprintln!(\"{v:?}\");\n}\n",
    "SELECT id, name FROM users WHERE age >= 21 ORDER BY name;",
    "<div class=\"a\">&nbsp;&lt;tag&gt;</div>",
    "1234567890 3.14159 -2.5e-10 1,000,000 0x1F 2026-12-02",
    "   leading spaces, trailing spaces   ",
    "tabs\tand\t\tnewlines\n\n\nand\r\nCRLF",
    "Grüße aus München, ça va? ¿Qué tal? Ελληνικά",
    "Привет, как дела? Добро пожаловать.",
    "今日はいい天気ですね。東京タワーに行きましょう。",
    "你好，世界！这是一个测试。",
    "안녕하세요, 반갑습니다.",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "สวัสดีครับ",
    "emoji 😀👍🏽👨‍👩‍👧‍👦 🇳🇴 and ✓ ★",
    "e\u0301 a\u0308 combining marks, \u200bzero width\u200d joiner",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nreasoning\n</think>\n\nanswer",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
    "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n",
    "a" * 300,
    "word " * 120,
    "!!!???...,,,;;;:::",
    "",
]


def rust_debug_string(s):
    """The value of a Rust `{:?}` string literal."""
    assert s.startswith('"') and s.endswith('"'), s
    body = s[1:-1]
    out, i = [], 0
    simple = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t", "0": "\0", "'": "'"}
    while i < len(body):
        c = body[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        nxt = body[i + 1]
        if nxt == "u":
            m = re.match(r"u\{([0-9a-fA-F]+)\}", body[i + 1:])
            out.append(chr(int(m.group(1), 16)))
            i += 1 + m.end()
        else:
            out.append(simple[nxt])
            i += 2
    return "".join(out)


def reference(model_dir):
    """The library's tokenizer of a model directory, of either generation of the library."""
    spec = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    # (since version 1 the loaded file is a description, and its compiled form encodes and decodes)
    return spec.compile() if hasattr(spec, "compile") else spec


def engine(binary, model_dir, text):
    p = subprocess.run([binary, "--tokenize", model_dir, text], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip() or f"exit {p.returncode}")
    ids, decoded = None, None
    for line in p.stdout.splitlines():
        if line.startswith("ids="):
            ids = [int(x) for x in line[4:].strip("[]").split(",") if x.strip()]
        elif line.startswith("decoded="):
            decoded = rust_debug_string(line[len("decoded="):])
    return ids, decoded


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaudium", help="the gaudium binary")
    ap.add_argument("--write-ids", metavar="FILE", help="write the library's ids of every text as JSON, and compare nothing")
    ap.add_argument("model_dirs", nargs="+", help="model directories with a tokenizer.json")
    ap.add_argument("--text", action="append", default=[], help="an extra text")
    ap.add_argument("--text-file", help="extra texts, one per line (\\n for a newline)")
    a = ap.parse_args()
    texts = TEXTS + a.text
    if a.text_file:
        with open(a.text_file, encoding="utf-8") as f:
            texts += [line.rstrip("\n").replace("\\n", "\n") for line in f if line.strip()]
    if a.write_ids:
        if a.gaudium or len(a.model_dirs) != 1:
            ap.error("--write-ids takes one model directory and no --gaudium")
        ref = reference(a.model_dirs[0])
        cases = []
        for t in texts:
            ids = ref.encode(t, add_special_tokens=False).ids
            cases.append({"text": t, "ids": ids, "decoded": ref.decode(ids, skip_special_tokens=False)})
        with open(a.write_ids, "w", encoding="utf-8") as f:
            # (one text per line, so that a change of the file shows which texts it is about)
            lines = ",\n".join(json.dumps(c, ensure_ascii=True, separators=(",", ":")) for c in cases)
            f.write('{"cases":[\n' + lines + "\n]}\n")
        print(f"{len(cases)} texts written to {a.write_ids}")
        return 0
    if not a.gaudium:
        ap.error("--gaudium is required without --write-ids")
    failed = passed = 0
    for d in a.model_dirs:
        ref = reference(d)
        print(d)
        for t in texts:
            want = ref.encode(t, add_special_tokens=False).ids
            try:
                got, decoded = engine(a.gaudium, d, t)
            except RuntimeError as e:
                failed += 1
                print(f"  FAIL {t[:40]!r}: {e}")
                continue
            want_text = ref.decode(got, skip_special_tokens=False)
            if got == want and decoded == want_text:
                passed += 1
                continue
            failed += 1
            if got != want:
                first = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                print(f"  FAIL ids {t[:40]!r}: first difference at {first}: "
                      f"engine {got[first:first + 6]} reference {want[first:first + 6]} "
                      f"({len(got)} vs {len(want)} tokens)")
            else:
                print(f"  FAIL decode {t[:40]!r}: engine {decoded[:60]!r} reference {want_text[:60]!r}")
    print(f"{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
