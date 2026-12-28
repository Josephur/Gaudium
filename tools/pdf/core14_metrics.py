#!/usr/bin/env python3
"""Writes third_party/pdf-core14-metrics/metrics.rs: the advance widths of the 14 standard PDF
fonts and the built-in encodings of Symbol and ZapfDingbats, for the PDF text reader
(gaudium/pictures/src/pdf/font.rs).

Inputs (not vendored; see third_party/pdf-core14-metrics/LICENSE):
  - the 14 Adobe Core14 AFM files (Courier*, Helvetica*, Times*, Symbol, ZapfDingbats)
  - glyphlist.txt and zapfdingbats.txt of the Adobe Glyph List (BSD-3-Clause)

    python3 tools/pdf/core14_metrics.py <dir with the inputs> > third_party/pdf-core14-metrics/metrics.rs
"""
import hashlib
import os
import sys

LATIN = [
    ("COURIER", "Courier"), ("COURIER_BOLD", "Courier-Bold"),
    ("COURIER_OBLIQUE", "Courier-Oblique"), ("COURIER_BOLD_OBLIQUE", "Courier-BoldOblique"),
    ("HELVETICA", "Helvetica"), ("HELVETICA_BOLD", "Helvetica-Bold"),
    ("HELVETICA_OBLIQUE", "Helvetica-Oblique"), ("HELVETICA_BOLD_OBLIQUE", "Helvetica-BoldOblique"),
    ("TIMES_ROMAN", "Times-Roman"), ("TIMES_BOLD", "Times-Bold"),
    ("TIMES_ITALIC", "Times-Italic"), ("TIMES_BOLD_ITALIC", "Times-BoldItalic"),
]


def afm(path):
    """(code, name, width) of each glyph of an AFM file (code -1: not encoded)."""
    out = []
    for line in open(path, encoding="latin-1"):
        if not line.startswith("C "):
            continue
        f = {}
        for part in line.split(";"):
            w = part.split()
            if len(w) >= 2:
                f[w[0]] = w[1]
        out.append((int(f["C"]), f["N"], int(f["WX"])))
    return out


def glyph_list(path):
    m = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or ";" not in line:
            continue
        name, codes = line.strip().split(";")
        m.setdefault(name, int(codes.split()[0], 16))
    return m


def main(src):
    agl = glyph_list(os.path.join(src, "glyphlist.txt"))
    zapf_u = glyph_list(os.path.join(src, "zapfdingbats.txt"))
    sums = []
    fonts = {}
    for _, name in LATIN + [("", "Symbol"), ("", "ZapfDingbats")]:
        p = os.path.join(src, name + ".afm")
        sums.append((name, hashlib.sha256(open(p, "rb").read()).hexdigest()))
        fonts[name] = afm(p)
    names = sorted({g[1] for g in fonts["Helvetica"]})
    for _, f in LATIN:
        assert sorted(g[1] for g in fonts[f]) == names, f"{f}: another glyph set"
    for n in names:
        assert n in agl, f"{n}: not in the glyph list"
    o = []
    o.append("// The advance widths of the 14 standard PDF fonts (ISO 32000-1, section 9.6.2.2) and the")
    o.append("// built-in encodings of Symbol and ZapfDingbats, in glyph space units (1000 per em).")
    o.append("// Derived from the Adobe Core14 AFM files (widths, built-in codes) and the Adobe Glyph List")
    o.append("// (Unicode of each glyph name): modified from the AFM files by keeping only these values.")
    o.append("// See LICENSE in this directory and THIRD_PARTY_NOTICES.md. Do not edit: regenerate with")
    o.append("// tools/pdf/core14_metrics.py. SHA-256 of the AFM files read:")
    for n, h in sums:
        o.append(f"// {h}  {n}.afm")
    o.append("")
    o.append("/// The glyph names of the Latin standard fonts (Courier, Helvetica, Times: one glyph set),")
    o.append("/// sorted, with the Unicode scalar of each (Adobe Glyph List).")
    o.append(f"pub const LATIN_NAMES: [(&str, u32); {len(names)}] = [")
    for n in names:
        o.append(f'    ("{n}", 0x{agl[n]:04X}),')
    o.append("];")
    o.append("")
    by_char = sorted((agl[n], i) for i, n in enumerate(names))
    o.append("/// The entries of `LATIN_NAMES` sorted by Unicode scalar: (scalar, index).")
    o.append(f"pub const LATIN_BY_CHAR: [(u32, u16); {len(by_char)}] = [")
    for i in range(0, len(by_char), 6):
        o.append("    " + " ".join(f"(0x{u:04X}, {k})," for u, k in by_char[i:i + 6]))
    o.append("];")
    for const, f in LATIN:
        w = {g[1]: g[2] for g in fonts[f]}
        ws = [w[n] for n in names]
        if const.startswith("COURIER"):
            assert set(ws) == {600}, f
            continue
        o.append("")
        o.append(f"/// {f}: the width of each glyph of `LATIN_NAMES`.")
        o.append(f"pub const {const}: [u16; {len(ws)}] = [")
        for i in range(0, len(ws), 16):
            o.append("    " + " ".join(f"{x}," for x in ws[i:i + 16]))
        o.append("];")
    o.append("")
    o.append("/// Every glyph of the four Courier fonts is 600 units wide.")
    o.append("pub const COURIER_WIDTH: u16 = 600;")
    sym = sorted((g for g in fonts["Symbol"] if g[0] >= 0), key=lambda g: g[0])
    o.append("")
    o.append("/// Symbol: (code of its built-in encoding, glyph name, width), sorted by code.")
    o.append(f"pub const SYMBOL: [(u8, &str, u16); {len(sym)}] = [")
    for c, n, w in sym:
        o.append(f'    ({c}, "{n}", {w}),')
    o.append("];")
    zd = sorted((g for g in fonts["ZapfDingbats"] if g[0] >= 0), key=lambda g: g[0])
    zapf_u.setdefault("space", 0x20)
    for _, n, _ in zd:
        assert n in zapf_u, f"{n}: not in the Zapf Dingbats glyph list"
    o.append("")
    o.append("/// ZapfDingbats: (code of its built-in encoding, glyph name, Unicode scalar of the ITC Zapf")
    o.append("/// Dingbats Glyph List, width), sorted by code.")
    o.append(f"pub const ZAPF_DINGBATS: [(u8, &str, u32, u16); {len(zd)}] = [")
    for c, n, w in zd:
        o.append(f'    ({c}, "{n}", 0x{zapf_u[n]:04X}, {w}),')
    o.append("];")
    print("\n".join(o))


if __name__ == "__main__":
    main(sys.argv[1])
