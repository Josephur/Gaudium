#!/usr/bin/env python3
"""Offline Qwen4 BF16 Direct-SCAL comparisons. Reads two completed CLI logs, never opens a card."""

import argparse
from pathlib import Path
import re

from quality import FORCED_RE, NLL_RE, TOKENS_RE

PROMPT = re.compile(r"^PROMPT_IDS: \[(.*)\]$", re.M)
FORK = re.compile(r"^FORK @(\d+): engine \d+ .* vs forced \d+ ", re.M)
ROW = re.compile(r"\[gaudium\] qwen4 row sha256 @(\d+): ([a-f0-9]{64})$", re.M)
HOST = re.compile(r"\[gaudium\] sample-check: (\d+) rows sampled again on the host, (\d+) mismatches")
SAVED = re.compile(r"\[gaudium\] saved private prefill for (\d+) tokens \((\d+) state bytes\)")
RESTORED = re.compile(r"\[gaudium\] restored (\d+) prompt tokens from (\d+) private state bytes")
PREFILL = re.compile(r"^\[gaudium\] qwen4 prefill sha256: ([a-f0-9]{64})$", re.M)
STEPS = re.compile(r"^\[gaudium\] qwen4 step prefill: (\d+) prompt rows, (\d+) K=0 launches$", re.M)
REQUEST = re.compile(r"^\[gaudium\] request \d+: prompt_tokens=(\d+) sampling: (.+)$", re.M)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sequences(log, expected, pattern=TOKENS_RE):
    lines = pattern.findall(log)
    require(len(lines) == expected, f"expected {expected} token sequences, found {len(lines)}")
    result = []
    for line in lines:
        ids = [int(part) for part in line.split(",")] if line.strip() else []
        require(ids and all(0 <= token < 248320 for token in ids), "missing or invalid token IDs")
        result.append(ids)
    return result


def hashes(log, rows):
    found = ROW.findall(log)
    require([int(i) for i, _ in found] == list(range(rows)), "missing, duplicate or unordered logit digests")
    return [digest for _, digest in found]


def compare_states(wave, direct, n):
    a, b = PREFILL.findall(wave), PREFILL.findall(direct)
    require(len(a) == len(b) == n, "expected one prefill digest per prompt on both backends")
    require(len(set(a)) == n, "duplicate prefill digest")
    for i, (x, y) in enumerate(zip(a, b)):
        require(x == y, f"checkpoint, prompt or prefill state differs at prompt {i}")


def check_transfer(wave, direct, n):
    """Both logs use the same argument order, whichever backend saved the state."""
    source, destination = (direct, wave) if SAVED.search(direct) else (wave, direct)
    saved = SAVED.findall(source)
    require(len(saved) == n and saved == RESTORED.findall(destination)
            and not RESTORED.search(source) and not SAVED.search(destination)
            and all(int(length) > 0 and int(size) > 0 for length, size in saved),
            "missing, ambiguous or mismatched prefill transfers")
    lengths = [int(length) for length, _ in saved]
    for log in (wave, direct):
        requests = REQUEST.findall(log)
        if requests:
            require([int(count) for count, _ in requests] == lengths
                    and all(method == "greedy" for _, method in requests),
                    "expected one greedy request per saved prompt")
    if PROMPT.search(wave) or PROMPT.search(direct):
        prompts = sequences(wave, n, PROMPT)
        require(prompts == sequences(direct, n, PROMPT) and list(map(len, prompts)) == lengths,
                "prompt IDs or lengths differ from the prefill comparison")
    if PREFILL.search(wave) and PREFILL.search(direct):
        compare_states(wave, direct, n)


def check_fresh(wave, direct, n):
    """Both backends ran their own prefill. No archived state entered either launch."""
    prompts = sequences(wave, n, PROMPT)
    require(prompts == sequences(direct, n, PROMPT), "different prompt IDs")
    lengths = [str(len(ids)) for ids in prompts]
    require(STEPS.findall(wave) == [(k, k) for k in lengths] and not STEPS.search(direct),
            "expected Wave to execute one K=0 launch per prompt row")
    saved = SAVED.findall(wave)
    require(saved == SAVED.findall(direct) and [k for k, _ in saved] == lengths
            and all(int(size) > 0 for _, size in saved), "missing or different prefill captures")
    for log in (wave, direct):
        require(not RESTORED.search(log), "expected independent prompt processing")
        require(REQUEST.findall(log) == [(k, "greedy") for k in lengths],
                "expected one greedy request per prompt")
    compare_states(wave, direct, n)
    return sum(int(size) for _, size in saved)


def compare_completion(reference, direct, left, right, rows):
    """The reference forces the prompt suffix through decode before the same completion."""
    first, = sequences(reference, 1, PROMPT)
    prompt, = sequences(direct, 1, PROMPT)
    require(len(first) == 1 and len(prompt) > 1 and first + left == prompt + right,
            "expected one reference prompt token and identical full input and output IDs")
    require(rows > 0 and len(right) == rows, "unexpected completion length")
    skip = len(prompt) - 1
    for log, offset in ((reference, skip), (direct, 0)):
        forks = list(map(int, FORK.findall(log)))
        require(FORCED_RE.findall(log) == [(str(offset + rows), str(len(forks)))],
                "missing or inconsistent forced position or fork count")
        require(forks == sorted(set(forks)) and all(i < offset for i in forks),
                "duplicate, unordered or non-greedy completion fork")
    # A row predicts the token at its own forced index. Keep the first
    # prediction immediately after the final prompt token.
    expected = hashes(reference, skip + rows)[skip:]
    for i, (a, b) in enumerate(zip(expected, hashes(direct, rows))):
        require(a == b, f"full BF16 vocabulary differs at completion row {i}")
    return f"{rows} full BF16 completion rows match after independent single-row prefill"


def compare(reference, direct, *, prompts=None, rows=None, completion_rows=None, fresh=None):
    """The caller must also check both process exit codes, including teardown."""
    modes = (prompts, rows, completion_rows, fresh)
    require(sum(x is not None for x in modes) == 1, "choose one comparison")
    n = fresh if fresh is not None else (1 if prompts is None else prompts)
    require(n > 0, "expected a positive prompt count")
    require("no libSynapse.so" in direct and "no libSynapse.so" not in reference,
            "expected a Synapse reference followed by a Direct-SCAL run")
    left, right = sequences(reference, n), sequences(direct, n)
    for log, outputs, mandatory in ((reference, left, fresh is not None), (direct, right, prompts is None)):
        checked = HOST.findall(log)
        if checked or mandatory:
            require(checked == [(str(len(ids)), "0") for ids in outputs],
                    "missing argmax checks or host/device mismatches")
    if prompts is None and fresh is None:
        require(all(not SAVED.search(log) and not RESTORED.search(log) for log in (reference, direct)),
                "expected independent prompts")
    if completion_rows is not None:
        return compare_completion(reference, direct, left[0], right[0], completion_rows)
    for i, (a, b) in enumerate(zip(left, right)):
        require(len(a) == len(b), f"prompt {i} generated {len(a)} vs {len(b)} tokens")
        for j, (x, y) in enumerate(zip(a, b)):
            require(x == y, f"prompt {i} differs at generated position {j}")
    if rows is None:
        require(all(not pattern.search(log) for pattern in (FORCED_RE, NLL_RE, FORK, ROW)
                    for log in (reference, direct)),
                "teacher forcing cannot validate free generation")
        if fresh is not None:
            size = check_fresh(reference, direct, n)
            return (f"{n} independent prompts, {size} state bytes and "
                    f"{sum(map(len, left))} greedy tokens match")
        check_transfer(reference, direct, n)
        return f"{n} prompts and {sum(map(len, left))} greedy tokens match after prefill transfer"

    if PROMPT.search(reference) or PROMPT.search(direct):
        require(sequences(reference, 1, PROMPT) == sequences(direct, 1, PROMPT),
                "different forced prompt IDs")
    require(rows > 0 and len(left[0]) == rows, "unexpected forced sequence length")
    for i, (a, b) in enumerate(zip(hashes(reference, rows), hashes(direct, rows))):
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
    mode.add_argument("--fresh", type=int, help="independent greedy captures with Wave step prefill")
    mode.add_argument("--rows", type=int, help="expected forced positions, one prompt")
    mode.add_argument("--completion-rows", type=int,
                      help="forced completion length after independent one-row prompt processing")
    parser.add_argument("reference", type=Path, help="Wave log, including when Wave restores the prompt")
    parser.add_argument("direct", type=Path, help="Direct-SCAL log, including when Direct saves the prompt")
    args = parser.parse_args()
    try:
        print(compare(args.reference.read_text(errors="replace"), args.direct.read_text(errors="replace"),
                      prompts=args.prompts, rows=args.rows, completion_rows=args.completion_rows,
                      fresh=args.fresh))
    except (OSError, ValueError) as problem:
        parser.exit(1, f"comparison failed: {problem}\n")
