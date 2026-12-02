#!/usr/bin/env python3
"""Compares the engine's audio soft tokens (`--dump-audio-emb`) with a reference
(`make_encoder_refs.py`): both raw little-endian BF16, tokens x width. Prints the share of values
equal as BF16, the relative error of the whole block and per row, and the cosine of each row.

Usage: python3 compare_audio_emb.py <engine.bf16> <reference.bf16>[,<reference.bf16>...] <width>
(several references: the clips of one request, in prompt order)
"""
import json
import sys

import numpy as np


def load(path, width):
    raw = np.fromfile(path, dtype="<u2").astype(np.uint32) << 16
    return raw.view(np.float32).reshape(-1, width), np.fromfile(path, dtype="<u2").reshape(-1, width)


def main():
    width = int(sys.argv[3])
    got, got_bits = load(sys.argv[1], width)
    refs = [load(p, width) for p in sys.argv[2].split(",")]
    want = np.concatenate([r[0] for r in refs])
    want_bits = np.concatenate([r[1] for r in refs])
    if got.shape != want.shape:
        print(json.dumps({"error": f"shapes differ: engine {got.shape}, reference {want.shape}"}))
        sys.exit(1)
    d = got.astype(np.float64) - want.astype(np.float64)
    rel = float(np.linalg.norm(d) / np.linalg.norm(want))
    row_rel = np.linalg.norm(d, axis=1) / np.maximum(np.linalg.norm(want, axis=1), 1e-30)
    cos = np.sum(got * want, axis=1) / np.maximum(np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1), 1e-30)
    print(json.dumps({
        "tokens": int(got.shape[0]),
        "bf16_equal": float(np.mean(got_bits == want_bits)),
        "rel_err": rel,
        "row_rel_err_max": float(row_rel.max()),
        "cos_min": float(cos.min()),
        "cos_mean": float(cos.mean()),
        "finite": bool(np.isfinite(got).all()),
    }))


if __name__ == "__main__":
    main()
