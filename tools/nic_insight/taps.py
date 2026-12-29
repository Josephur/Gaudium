#!/usr/bin/env python3
"""Reader of a tap capture (`gaudium --tap-capture <dir>`: `<dir>/taps.bin`), and the token helpers the
other tools here share. Needs numpy only.

File layout (little endian):
  header   b"GDMTAPS1", u32 hidden, u32 kv heads, u32 query heads per kv head, u32 head dim,
           u32 bytes per K/V element, u32 tensors; per tensor: u32 name length, name, u32 kind
           (0 = a layer's output rows, 1 = an attention layer's query block), u32 layer
  records  u32 tag:
    1  request begins: u32 prompt length, i32 ids
    2  one decode step: u32 path (0 non-speculative, 1 verify), u32 step parity, u32 rows of the step,
       u32 accepted rows, u64 position of row 0; per accepted row: i32 token read, i32 token given,
       f32 log-probability of the token given (NaN: not asked); per tensor: u32 bytes, then the accepted
       rows (output rows: [row][hidden] BF16, kept here as their bit patterns; query block:
       [row][kv head][query head][head dim], decoded to float32)
    3  request ends: u32 key dumps; per dump: u32 layer, u32 positions, u32 bytes per element, then the
       layer's keys as [position][kv head][head dim]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np


def capture_path(location):
    """Keep the original directory shorthand and allow choosing a numbered capture."""
    path = Path(location)
    if not path.is_dir():
        return path
    if any(path.glob("taps-[0-9]*.bin")):
        print(f"{path}: reading taps.bin. Pass a numbered file to select another capture.", file=sys.stderr)
    return path / "taps.bin"


def bf16_to_f32(raw):
    """BF16 bytes (or a uint16 array) as float32."""
    u = np.frombuffer(raw, dtype="<u2") if isinstance(raw, (bytes, bytearray, memoryview)) else raw
    return (u.astype(np.uint32) << 16).view(np.float32)


def e4m3_table():
    """The value of each Gaudi 2 `fp8_143` code (E4M3, IEEE style: exponent 15 is Inf / NaN)."""
    t = np.zeros(256, dtype=np.float32)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        if e == 0:
            v = m / 8.0 * 2.0 ** -6
        elif e == 15:
            v = 0.0
        else:
            v = (1 + m / 8.0) * 2.0 ** (e - 7)
        t[c] = -v if s else v
    return t


class Capture:
    """One capture file: `.requests`, each `{"prompt": ids, "steps": [...], "keys": {layer: array}}`."""

    def __init__(self, path):
        with open(path, "rb") as source:
            b = source.read()
        assert b[:8] == b"GDMTAPS1", "not a tap capture"
        self.hidden, self.nkv, self.gq, self.dh, self.elem, n = struct.unpack_from("<6I", b, 8)
        at = 32
        self.tensors = []
        for _ in range(n):
            (ln,) = struct.unpack_from("<I", b, at)
            name = b[at + 4:at + 4 + ln].decode()
            kind, layer = struct.unpack_from("<2I", b, at + 4 + ln)
            self.tensors.append((name, kind, layer))
            at += 12 + ln
        self.requests = []
        cur = None
        while at < len(b):
            (tag,) = struct.unpack_from("<I", b, at)
            at += 4
            if tag == 1:
                (n,) = struct.unpack_from("<I", b, at)
                cur = {"prompt": np.frombuffer(b, "<i4", n, at + 4).copy(), "steps": [], "keys": {}}
                self.requests.append(cur)
                at += 4 + 4 * n
            elif tag == 2:
                path, parity, trows, nacc = struct.unpack_from("<4I", b, at)
                (cursor,) = struct.unpack_from("<Q", b, at + 16)
                at += 24
                rows = np.frombuffer(b, np.dtype([("tin", "<i4"), ("tout", "<i4"), ("lp", "<f4")]), nacc, at).copy()
                at += 12 * nacc
                data = {}
                for name, kind, _layer in self.tensors:
                    (nb,) = struct.unpack_from("<I", b, at)
                    raw = b[at + 4:at + 4 + nb]
                    at += 4 + nb
                    if nb == 0:
                        continue
                    if kind == 0:
                        # the BF16 bit patterns (a probe's inputs are made from the bits, as on the card)
                        data[name] = np.frombuffer(raw, dtype="<u2").reshape(nacc, self.hidden)
                    else:
                        data[name] = self._elems(raw).reshape(nacc, self.nkv, self.gq, self.dh)
                cur["steps"].append({"path": path, "parity": parity, "trows": trows, "cursor": cursor, "rows": rows, "data": data})
            elif tag == 3:
                (nd,) = struct.unpack_from("<I", b, at)
                at += 4
                for _ in range(nd):
                    layer, pos, elem = struct.unpack_from("<3I", b, at)
                    nb = pos * self.nkv * self.dh * elem
                    cur["keys"][layer] = self._elems(b[at + 12:at + 12 + nb]).reshape(pos, self.nkv, self.dh)
                    at += 12 + nb
            else:
                raise ValueError(f"unknown record tag {tag} at byte {at - 4}")

    def _elems(self, raw):
        if self.elem == 2:
            return bf16_to_f32(raw)
        return e4m3_table()[np.frombuffer(raw, np.uint8)]


def _byte_decoder():
    # the byte-level BPE alphabet: every byte as one printable character
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Tokens:
    """Token ids to text, from a model directory's `tokenizer.json` (a byte-level BPE vocabulary)."""

    def __init__(self, model_dir):
        t = json.load(open(f"{model_dir}/tokenizer.json", encoding="utf-8"))
        dec = _byte_decoder()
        self.piece = {}
        for s, i in t["model"]["vocab"].items():
            self.piece[i] = bytes(dec.get(ch, 63) for ch in s)
        self.special = {}
        for a in t["added_tokens"]:
            self.special[a["id"]] = a["content"]
            self.piece[a["id"]] = a["content"].encode()
        self.id_of = {v: k for k, v in self.special.items()}

    def bytes_of(self, tid):
        return self.piece.get(int(tid), b"")

    def text(self, ids):
        return b"".join(self.bytes_of(i) for i in ids).decode("utf-8", "replace")


def dec16(bits, base, maxk):
    """The firmware's fixed-point value of BF16 bit patterns (numpy, any shape): the 8-bit significand shifted
    left by (exponent field - base), rounded when the shift is to the right, saturated at (0x100 << maxk) - 1.
    The same integers as `nic::twin::dec16` and the firmware compute."""
    b = bits.astype(np.int64)
    e = (b >> 7) & 0xFF
    m = (b & 0x7F) | 0x80
    k = e - base
    up = m << np.clip(k, 0, maxk)
    dn = (m + (1 << np.clip(-k - 1, 0, 62))) >> np.clip(-k, 0, 63)
    v = np.where(k >= 0, up, np.where(k < -8, 0, dn))
    v = np.where(k > maxk, (0x100 << maxk) - 1, v)
    v = np.where(e == 0, 0, v)
    return np.where(b & 0x8000, -v, v).astype(np.int32)

