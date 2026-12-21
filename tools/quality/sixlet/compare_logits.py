#!/usr/bin/env python3
"""Compare aligned teacher-forced vocabulary rows. Needs only Python 3 and NumPy.

Inputs are headerless BF16 little-endian arrays [number of labels, vocabulary].
Row zero predicts the first label given the prefix. Each successive row is
conditioned on one additional forced label. All logarithms are natural.
Use two Direct logs with --sample-check and --verbose to bind every row.
An explicit --raw comparison cannot establish that the inputs were aligned.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from contextlib import ExitStack

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_direct import HOST, PROMPT, hashes, require, sequences
from quality import FORCED_RE, NLL_RE

import numpy as np


def parse_ids(text, vocab):
    require(re.fullmatch(r"\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*", text), "expected nonempty comma-separated integer IDs")
    ids = [int(x) for x in text.split(",")]
    require(all(i < vocab for i in ids), "ID outside vocabulary")
    return ids


def log_info(path, labels, prefix):
    raw = path.read_bytes()
    text = raw.decode("utf8", errors="replace")
    n = len(labels)
    require("no libSynapse.so" in text or "Direct-SCAL" in text, f"{path}: missing Direct marker")
    require(re.findall(r"^\s*Exit status: (\d+)\s*$", text, re.M) in ([], ["0"]), f"{path}: failed run")
    require(sequences(text, 1, PROMPT) == [prefix], f"{path}: wrong prompt")
    require(sequences(text, 1) == [labels], f"{path}: forced IDs differ")
    require(HOST.findall(text) == [(str(n), "0")], f"{path}: missing or failed sample check")
    forcings, losses = FORCED_RE.findall(text), NLL_RE.findall(text)
    require(len(forcings) == len(losses) == 1, f"{path}: missing or duplicate teacher scores")
    count, differences = map(int, forcings[0])
    nll, ppl, scored, agree = map(float, losses[0])
    require(count == scored == n and 0 <= differences <= n, f"{path}: invalid row count")
    require(0 <= nll < 710 and math.isfinite(ppl) and ppl >= 1 and abs(math.log(ppl) - nll) < 1.1e-6,
            f"{path}: invalid loss")
    require(abs(100 * (1 - differences / n) - agree) < 0.00501, f"{path}: invalid agreement")
    require(text.count("qwen4 row sha256 @") == n, f"{path}: malformed row hashes")
    return dict(sha256=hashlib.sha256(raw).hexdigest(), hashes=hashes(text, n), nll=nll, different=differences)


def bf16(blob, row, side):
    words = np.frombuffer(blob, dtype="<u2")
    x = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    bad = ~np.isfinite(x)
    if bad.any():
        raise ValueError(f"{side} row {row} ID {bad.argmax()}: nonfinite BF16")
    return x


def normalize(x, label):
    """Return centered logits, shifts, first-ID argmax and unrounded target loss."""
    top = int(np.argmax(x))
    raw, x = x, x - x[top]
    p = np.exp(x)
    # Separate one maximum so even the loss of a near-certain token survives.
    p[top] = 0
    logz = math.log1p(float(p.sum(dtype=np.float64)))
    p[top] = 1
    p *= math.exp(-logz)
    return x, p, logz, top, logz - float(x[label]), raw


def divergences(left, right):
    """Compute both KLs as sums of nonnegative terms without probability ratios.

    KL(p,q) = sum_i (p_i*log(p_i/q_i) - p_i + q_i). For h=|log(p/q)|,
    the larger-mass term is max(p,q)*(h + exp(-h) - 1) and the reverse
    term is max(p,q)*(1 - (1+h)*exp(-h)). Taylor expansion near zero
    avoids cancellation. The weight is always the larger probability, so
    representable tail contributions survive when the smaller underflows.
    """
    a, p, za, ia, _, xa = left
    b, q, zb, ib, _, xb = right
    # A tiny perturbation may disappear on subtracting a shared maximum.
    # Use the raw difference when the centering terms cancel exactly.
    delta = xb - xa if xa[ia] == xb[ib] else b - a
    if not delta.any():
        return 0.0, 0.0
    if np.max(np.abs(delta)) < 0.5:
        # log(Z_b/Z_a) directly, including sub-ulp distribution changes.
        scale = math.log1p(float((p * np.expm1(delta)).sum(dtype=np.float64)))
    else:
        scale = zb - za
    delta -= scale
    h = np.abs(delta)
    m = np.expm1(-h)
    larger = h + m
    smaller = -m - h * np.exp(-h)
    tiny = h < .002
    if tiny.any():
        t = h[tiny]
        larger[tiny] = t * t * (.5 + t * (-1 / 6 + t * (1 / 24 + t * (-1 / 120 + t * (1 / 720 - t / 5040)))))
        smaller[tiny] = t * t * (.5 + t * (-1 / 3 + t * (1 / 8 + t * (-1 / 30 + t * (1 / 144 - t / 840)))))
    mass = np.maximum(p, q)
    bigger = delta <= 0
    forward = float((mass * np.where(bigger, larger, smaller)).sum(dtype=np.float64))
    reverse = float((mass * np.where(bigger, smaller, larger)).sum(dtype=np.float64))
    require(0 <= forward < math.inf and 0 <= reverse < math.inf, "nonfinite or negative KL")
    return forward, reverse


def exp_or_null(x):
    try:
        return math.exp(x)
    except OverflowError:
        return None


def compare(reference, candidate, labels_path, *, vocab=248320, prefix_path=None,
            reference_log=None, candidate_log=None, rows_out=None):
    require(1 <= vocab <= 248320, "invalid vocabulary size")
    labels_bytes = labels_path.read_bytes()
    labels = parse_ids(labels_bytes.decode("ascii"), vocab)
    n = len(labels)
    expected_bytes = n * vocab * 2
    paths = (reference, candidate)
    names = ("reference", "candidate")
    for path in paths:
        require(path.is_file() and path.stat().st_size == expected_bytes,
              f"{path}: expected exactly {expected_bytes} bytes ({n} rows of {vocab} BF16 logits)")
    logs = [None, None]
    prefix_bytes = prefix_path.read_bytes() if prefix_path else None
    prefix = parse_ids(prefix_bytes.decode("ascii"), vocab) if prefix_bytes is not None else None
    if reference_log or candidate_log or prefix_path:
        require(reference_log and candidate_log and prefix, "pass --reference-log, --candidate-log and --prefix together")
        logs = [log_info(p, labels, prefix) for p in (reference_log, candidate_log)]
    alignment = "prompt_labels_teacher_scores_and_per_row_sha256" if logs[0] else "unverified_raw_rows"
    details = []
    digests = [hashlib.sha256(), hashlib.sha256()]
    sums = [[], []]
    kls = [[], []]
    correct = [0, 0]
    argmax_equal = same_rows = words_different = 0
    first = None
    with ExitStack() as stack, np.errstate(under="ignore", over="raise", invalid="raise", divide="raise"):
        streams = [stack.enter_context(p.open("rb")) for p in paths]
        for i, label in enumerate(labels):
            blobs = [f.read(vocab * 2) for f in streams]
            normalized = []
            for j, blob in enumerate(blobs):
                require(len(blob) == 2 * vocab, f"{names[j]} row {i}: short read")
                digests[j].update(blob)
                if logs[j]:
                    require(hashlib.sha256(blob).hexdigest() == logs[j]["hashes"][i],
                          f"{names[j]} row {i}: SHA256 differs from engine trace")
                y = normalize(bf16(blob, i, names[j]), label)
                normalized.append(y)
                sums[j].append(y[4])
                correct[j] += int(y[3] == label)
            a, b = normalized
            argmax_equal += int(a[3] == b[3])
            if blobs[0] == blobs[1]:
                same_rows += 1
                differing = 0
                forward = reverse = 0.0
            else:
                mask = np.frombuffer(blobs[0], "<u2") != np.frombuffer(blobs[1], "<u2")
                differing = int(mask.sum())
                words_different += differing
                if first is None:
                    first = dict(row=i, vocab_id=int(mask.argmax()))
                forward, reverse = divergences(a, b)
            kls[0].append(forward)
            kls[1].append(reverse)
            if rows_out:
                details.append(json.dumps(dict(row=i, label=label, reference_top1=a[3], candidate_top1=b[3],
                                      reference_nll=a[4], candidate_nll=b[4], delta_nll=b[4] - a[4],
                                      forward_kl=forward, reverse_kl=reverse, differing_logits=differing),
                                 allow_nan=False))
        require(all(f.read(1) == b"" for f in streams), "extra row data")
    result = dict(format="row-major BF16 little-endian full vocabulary", units="nats per forced token",
                  alignment=alignment, vocabulary=vocab, rows=n, bytes_each=expected_bytes,
                  labels_sha256=hashlib.sha256(labels_bytes).hexdigest(),
                  prefix_sha256=hashlib.sha256(prefix_bytes).hexdigest() if prefix_bytes is not None else None,
                  prefix_tokens=len(prefix) if prefix else None, identical_rows=same_rows, differing_logits=words_different,
                  first_difference=first, matching_argmax=argmax_equal, argmax_agreement=argmax_equal / n)
    for j, name in enumerate(names):
        total = math.fsum(sums[j])
        mean = total / n
        side = dict(sha256=digests[j].hexdigest(), summed_nll=total, nll=mean, ppl=exp_or_null(mean),
                    top1_correct=correct[j], top1_accuracy=correct[j] / n)
        if logs[j]:
            require(abs(mean - logs[j]["nll"]) <= 5.01e-7,
                  f"{name}: computed NLL {mean} does not match log {logs[j]['nll']}")
            require(n - correct[j] == logs[j]["different"], f"{name}: argmax agreement differs from K0 log")
            side.update(log_sha256=logs[j]["sha256"], verified_row_hashes=len(logs[j]["hashes"]))
        result[name] = side
    delta = math.fsum(b - a for a, b in zip(*sums)) / n
    result.update(delta_nll=delta, ppl_ratio=exp_or_null(delta))
    for key, data in zip(("kl_reference_to_candidate", "kl_candidate_to_reference"), kls):
        peak = max(data)
        result[key] = dict(mean=math.fsum(data) / n, maximum=peak, max_row=data.index(peak))
    if rows_out:
        with rows_out.open("x", encoding="utf-8") as out:
            out.write("\n".join(details) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--reference-log", type=Path)
    parser.add_argument("--candidate-log", type=Path)
    parser.add_argument("--raw", action="store_true", help="explicitly skip trace alignment")
    parser.add_argument("--require-identical", action="store_true", help="return status 1 if any BF16 bit differs")
    parser.add_argument("--rows-out", type=Path, help="write individual losses to a new JSONL file")
    a = parser.parse_args()
    evidence = (a.reference_log, a.candidate_log, a.prefix)
    if (a.raw and any(evidence)) or (not a.raw and not all(evidence)):
        parser.error("pass --reference-log, --candidate-log and --prefix together, or --raw")
    try:
        result = compare(a.reference, a.candidate, a.labels, vocab=a.vocab, prefix_path=a.prefix,
                         reference_log=a.reference_log, candidate_log=a.candidate_log,
                         rows_out=a.rows_out)
    except (ValueError, OSError, ArithmeticError) as exc:
        print(f"compare_logits: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(a.require_identical and result["differing_logits"] != 0)


if __name__ == "__main__":
    sys.exit(main())
