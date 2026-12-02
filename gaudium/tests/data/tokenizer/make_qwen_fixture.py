#!/usr/bin/env python3
"""Writes `qwen_cases.json`: what the reference tokenizer library makes of a fixed text set with the
Qwen tokenizers' NFC normalizer and their two split patterns (the Qwen2 / Qwen3 one, and the
Qwen3.5 one whose letter runs take marks). The texts cover scripts whose vowel signs are marks
(Devanagari, Bengali, Tamil, Thai, Khmer, Myanmar, Tibetan), Arabic and Hebrew points, decomposed
accents, Hangul jamo, emoji sequences, numbers, whitespace and punctuation. No model file is needed.

Usage (in a venv with the `tokenizers` package):
  python3 make_qwen_fixture.py <output .json>
"""
import json
import sys

from tokenizers import Regex, normalizers, pre_tokenizers

QWEN2 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN35 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

TEXTS = [
    "Hello, world! I'm here; they'll see.",
    "नमस्ते दुनिया, आप कैसे हैं?",
    "হ্যালো বিশ্ব",
    "வணக்கம் உலகம்",
    "สวัสดีครับ ยินดีที่ได้รู้จัก",
    "សួស្តី​ពិភពលោក",
    "မင်္ဂလာပါ",
    "བཀྲ་ཤིས་བདེ་ལེགས།",
    "مَرْحَبًا بِالْعَالَمِ",
    "שָׁלוֹם עוֹלָם",
    "e\u0301te\u0301 a\u0308 o\u0302 n\u0303 c\u0327",
    "Tie\u0302\u0301ng Vie\u0323\u0302t",
    "\u1100\u1161\u11a8 \u1112\u1161\u11ab\u1100\u1173\u11af",
    "Å vs \u212b, ﬁ ligature, ｆｕｌｌ width",
    "x\u20dd y\u20e3 1\ufe0f\u20e3",
    "emoji 😀👍🏽👨\u200d👩\u200d👧 🇳🇴",
    "a\u0300\u0301\u0302\u0303\u0304 combining stack",
    "q\u0301\u0323 and q\u0323\u0301",
    "Numbers ٣٤٥ ४५६ ๗๘๙ 12345",
    "  spaces\t\ttabs\n\nnewlines\r\n",
    "!!!???... --- \"quoted\" (paren)",
    "def f(x):\n    return x * 2  # comment\n",
    "\u0915\u093c\u093f\u0924\u093e\u092c",
]


def main():
    nfc = normalizers.NFC()
    split = {name: pre_tokenizers.Split(Regex(rx), behavior="isolated") for name, rx in (("qwen2", QWEN2), ("qwen35", QWEN35))}
    cases = []
    for t in TEXTS:
        c = {"text": t, "nfc": nfc.normalize_str(t)}
        for name, sp in split.items():
            c[name] = [p for p, _ in sp.pre_tokenize_str(t)]
        cases.append(c)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
