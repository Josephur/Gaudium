#!/usr/bin/env python3
"""Offline Qwen4 BF16 Direct-SCAL comparisons. Reads two completed CLI logs, never opens a card."""

import argparse
from pathlib import Path
import re

from quality import FORCED_RE, NLL_RE, TOKENS_RE

ROW = re.compile(r"\[gaudium\] qwen4 row sha256 @(\d+): ([a-f0-9]{64})$", re.M)
HOST = re.compile(r"\[gaudium\] sample-check: (\d+) rows sampled again on the host, (\d+) mismatches")
SAVED = re.compile(r"\[gaudium\] saved private prefill for (\d+) tokens \((\d+) state bytes\)")
RESTORED = re.compile(r"\[gaudium\] restored (\d+) prompt tokens from (\d+) private state bytes")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sequences(log, expected):
    lines = TOKENS_RE.findall(log)
    require(len(lines) == expected, f"expected {expected} token sequences, found {len(lines)}")
    result = []
    for line in lines:
        ids = [int(part) for part in line.split(",")] if line.strip() else []
        require(ids and all(0 <= token < 248320 for token in ids), "missing or invalid generated IDs")
        result.append(ids)
    return result


def compare(reference, direct, *, prompts=None, rows=None):
    """The caller must also check both process exit codes, including teardown."""
    require((prompts is None) != (rows is None), "choose one comparison")
    n = 1 if rows is not None else prompts
    require(n > 0, "expected a positive prompt count")
    require("no libSynapse.so" in direct and "no libSynapse.so" not in reference,
            "expected a Synapse reference followed by a Direct-SCAL run")
    left, right = sequences(reference, n), sequences(direct, n)
    for i, (a, b) in enumerate(zip(left, right)):
        require(len(a) == len(b), f"prompt {i} generated {len(a)} vs {len(b)} tokens")
        for j, (x, y) in enumerate(zip(a, b)):
            require(x == y, f"prompt {i} differs at generated position {j}")
    checked = HOST.findall(direct)
    if checked or rows is not None:
        require(checked == [(str(len(ids)), "0") for ids in right],
                "missing argmax checks or host/device mismatches")
    if rows is None:
        require(all(not FORCED_RE.search(log) and not ROW.search(log) for log in (reference, direct)),
                "teacher forcing cannot validate free generation")
        saved = SAVED.findall(reference)
        require(len(saved) == n and saved == RESTORED.findall(direct),
                "missing or mismatched prefill transfers")
        return f"{n} prompts and {sum(map(len, left))} greedy tokens match after prefill transfer"

    require(rows > 0 and len(left[0]) == rows, "unexpected forced sequence length")
    expected_positions = list(range(rows))
    hashes = []
    for log in (reference, direct):
        found = ROW.findall(log)
        require([int(i) for i, _ in found] == expected_positions, "missing, duplicate or unordered logit digests")
        hashes.append([digest for _, digest in found])
    for i, (a, b) in enumerate(zip(*hashes)):
        require(a == b, f"full BF16 vocabulary differs at forced row {i}")
    scores = NLL_RE.findall(reference)
    forks = FORCED_RE.findall(reference)
    require(len(forks) == 1 and int(forks[0][0]) == rows and forks == FORCED_RE.findall(direct),
            "forced position or top-1 disagreement count mismatch")
    require(len(scores) == 1 and int(scores[0][2]) == rows and scores == NLL_RE.findall(direct),
            "missing or different quality scores")
    nll, ppl, _, top1 = scores[0]
    return f"{rows} full BF16 vocabulary rows match, NLL {nll}, PPL {ppl}, top-1 {top1}%"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompts", type=int, help="expected count of saved and restored greedy prompts")
    mode.add_argument("--rows", type=int, help="expected forced positions, one prompt")
    parser.add_argument("reference", type=Path)
    parser.add_argument("direct", type=Path)
    args = parser.parse_args()
    try:
        print(compare(args.reference.read_text(errors="replace"), args.direct.read_text(errors="replace"),
                      prompts=args.prompts, rows=args.rows))
    except (OSError, ValueError) as problem:
        parser.exit(1, f"comparison failed: {problem}\n")
