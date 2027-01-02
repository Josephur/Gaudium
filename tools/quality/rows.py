#!/usr/bin/env python3
"""Compares the logits rows two loads gave at the same forced positions.

    tools/quality/rows.py <reference rows> <candidate rows> [--forced <ids file>] [--vocab 248320] [--parts name:count,...]

The files are those of `gaudium --generate --force-tokens-file ... --score-rows <file>`: one BF16 row a position. Row by
row it reports, reference against candidate:

  same top      the share of positions with the same greedy token
  ties          of the others, how many the reference itself held for a near tie: its top token leads the candidate's
                choice by at most `--tie` logits (default 0.25). Rows are BF16, whose steps are 0.125 between 16 and 32.
  KL            KL(reference || candidate) of the full softmax in nats: mean, median, 99th percentile
  delta NLL     candidate minus reference NLL of the forced tokens, and the perplexity ratio exp(delta) (with --forced)

The standard errors of the KL and the delta are those between stretches of text, not between tokens: a load that misreads
one passage errs on many of its tokens at once. `--block` tokens (default 800) are one stretch.

`--parts` splits the positions by text, in file order. The result is a Markdown table and, with --json, a file.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BLOCK = 800


def rows(path, vocab):
    data = np.memmap(path, dtype="<u2", mode="r")
    if data.size == 0 or data.size % vocab:
        raise SystemExit(f"rows: {path} is not a whole number of rows of {vocab}")
    return data.reshape(-1, vocab)


def log_softmax(bits):
    x = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if not np.isfinite(x).all():
        raise SystemExit("rows: a row has a NaN or an infinity")
    m = x.max(axis=1, keepdims=True)
    return x, x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def compare(ref, cand, forced=None, batch=32):
    """Per position: top tokens of both, the reference's lead over the candidate's choice, KL, NLL of the forced token."""
    if ref.shape != cand.shape or (forced is not None and len(forced) != len(ref)):
        raise SystemExit(f"rows: {ref.shape} and {cand.shape} rows, {None if forced is None else len(forced)} forced tokens")

    def part(i):
        out = {}
        x, p = log_softmax(np.asarray(ref[i:i + batch]))
        _, q = log_softmax(np.asarray(cand[i:i + batch]))
        at = np.arange(len(x))
        a, b = x.argmax(axis=1), q.argmax(axis=1)
        two = np.partition(x, -2, axis=1)[:, -2:]
        out["a"], out["b"] = a, b
        out["lead"] = x[at, a] - x[at, b]
        out["margin"] = two[:, 1] - two[:, 0]
        out["kl"] = (np.exp(p) * (p - q)).sum(axis=1)
        if forced is not None:
            f = np.asarray(forced[i:i + batch])
            out["nll_a"], out["nll_b"] = -p[at, f], -q[at, f]
        return out

    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        parts = list(pool.map(part, range(0, len(ref), batch)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def nll(ref, forced, batch=32):
    """NLL of each forced token under one file of rows."""
    if len(forced) != len(ref):
        raise SystemExit(f"rows: {len(ref)} rows, {len(forced)} forced tokens")

    def part(i):
        f = np.asarray(forced[i:i + batch])
        return -log_softmax(np.asarray(ref[i:i + batch]))[1][np.arange(len(f)), f]

    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        return np.concatenate(list(pool.map(part, range(0, len(ref), batch))))


def block_error(d, blocks):
    """Standard error of the mean of `d` whose errors go together within a block; None for a single block."""
    _, at = np.unique(blocks, return_inverse=True)
    sums = np.bincount(at, weights=d - d.mean())
    return float((len(sums) / (len(sums) - 1) * (sums ** 2).sum()) ** .5 / len(d)) if len(sums) > 1 else None


def summary(r, tie, blocks=None):
    """`blocks`: the stretch of text each position belongs to (default: every BLOCK positions are one)."""
    differ = r["a"] != r["b"]
    blocks = np.arange(len(differ)) // BLOCK if blocks is None else np.asarray(blocks)
    s = {"positions": len(differ), "same_top": 1 - float(differ.mean()), "differ": int(differ.sum()),
         "ties": int((differ & (r["lead"] <= tie)).sum()), "above_1": int((differ & (r["lead"] > 1)).sum()),
         "kl_mean": float(r["kl"].mean()), "kl_stderr": block_error(r["kl"], blocks), "kl_median": float(np.median(r["kl"])), "kl_p99": float(np.percentile(r["kl"], 99))}
    if "nll_a" in r:
        d = r["nll_b"] - r["nll_a"]
        s |= {"nll_ref": float(r["nll_a"].mean()), "delta_nll": float(d.mean()), "ppl_ratio": float(np.exp(d.mean())),
              "blocks": len(np.unique(blocks)), "delta_nll_stderr": block_error(d, blocks)}
    return s


def table(parts):
    head = ["part", "positions", "same top", "differ", "near ties", "lead > 1", "KL mean (std. error)", "KL median", "KL p99", "reference NLL", "delta NLL (std. error)", "PPL ratio"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for name, s in parts.items():
        nll = ["–"] * 3
        error = lambda x: "one stretch" if x is None else f"{x:.4f}"  # noqa: E731
        if "delta_nll" in s:
            nll = [f"{s['nll_ref']:.3f}", f"{s['delta_nll']:+.4f} ({error(s['delta_nll_stderr'])})", f"{s['ppl_ratio']:.4f}"]
        lines.append("| " + " | ".join([name, str(s["positions"]), f"{s['same_top']:.1%}", str(s["differ"]), str(s["ties"]), str(s["above_1"]),
                                         f"{s['kl_mean']:.4f} ({error(s['kl_stderr'])})", f"{s['kl_median']:.4f}", f"{s['kl_p99']:.3f}"] + nll) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("--forced", help="the forced token ids of all parts, comma or whitespace separated")
    p.add_argument("--vocab", type=int, default=248320)
    p.add_argument("--parts", help="name:count,... in file order")
    p.add_argument("--tie", type=float, default=0.25)
    p.add_argument("--block", type=int, default=BLOCK, help=f"tokens of one stretch of text (default {BLOCK})")
    p.add_argument("--json")
    a = p.parse_args()
    forced = [int(x) for x in open(a.forced, encoding="utf-8").read().replace(",", " ").split()] if a.forced else None
    r = compare(rows(a.reference, a.vocab), rows(a.candidate, a.vocab), forced)
    n = len(r["a"])
    parts, at = {}, 0
    for item in a.parts.split(",") if a.parts else []:
        name, count = item.rsplit(":", 1)
        parts[name] = summary({k: v[at:at + int(count)] for k, v in r.items()}, a.tie, np.arange(int(count)) // a.block)
        at += int(count)
    if a.parts and at != n:
        raise SystemExit(f"rows: --parts name {at} of {n} positions")
    parts["all"] = summary(r, a.tie, np.arange(n) // a.block)
    print(table(parts))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(parts, f, indent=1)


if __name__ == "__main__":
    main()
