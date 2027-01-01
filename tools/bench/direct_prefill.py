#!/usr/bin/env python3
"""Screen a Direct DSpine change and qualify survivors on long synthetic prompts.

Use one JSONL file per run. An optional prior run enables bounded early
cancellation at matched prompt positions. Only completed rows count.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from bisect import bisect_left
from pathlib import Path

from needle import DAY, digest, post, read_json


SIZES = (8181, 8192, 32768, 131072, 262144)
REPLY = 32
KEYS = {"Falcon": "594238", "Sunrise": "731964", "Fern": "286157"}


def sizes(max_input):
    if max_input < 1024:
        raise ValueError("this fixture needs 1024 or more input tokens")
    return sorted({min(n, max_input) for n in SIZES})


SUFFIX = ("\nEnd of log. In order, what are the unique six digit verification codes for "
          "the Falcon, Sunrise, and Fern teams? Give all three codes on the first line, "
          "then repeat them with their teams in three numbered full sentences.")


def fixture(n, count, suffix=SUFFIX):
    rng = random.Random(1669 + n)
    prefix = "Read these log entries and use them to answer the request after the log.\n"
    colors = ["red", "cyan", "coral", "cobalt", "jade", "navy", "gray"]
    status = ["ship", "hold", "test", "ready", "wait", "received", "tagged"]
    lines = [
        f"Line {i}: station {rng.randrange(10, 9000)}, team {rng.choice(colors)}, "
        f"count {rng.randrange(2, 881)}, {rng.choice(status)}.\n"
        for i in range(n // 18 + 1)
    ]
    keep, extra = n // 24, 0
    for _ in range(20):
        if not 3 <= keep <= len(lines):
            break
        data = lines[:keep]
        for (team, key), fraction in zip(KEYS.items(), (.02, .50, .96)):
            data[int(keep * fraction)] = (
                f"\nStation bulletin. The unique verification code for the {team} team is {key}.\n\n"
            )
        subject = prefix + "".join(data) + " next" * extra + suffix
        delta = n - count(subject)
        if not delta:
            return subject
        if abs(delta) > 256:
            keep += round(delta / 23)
            extra = 0
        elif extra + delta >= 0:
            extra += delta
        else:
            keep -= 1
            extra = 0
    raise ValueError(f"could not fit the synthetic prompt to {n} tokens")


class Screen:
    """Compare cumulative engine times without load, queue or client delays."""

    def __init__(self, reference, slack):
        self.history = []
        self.late = None
        self.slack = slack
        self.ref = [[k, ms] for k, ms in reference]
        if not math.isfinite(slack) or slack < 0:
            raise ValueError("invalid regression tolerance")
        last = (0, 0)
        for k, ms in self.ref:
            if not isinstance(k, int) or k <= last[0] or not math.isfinite(ms) or ms <= 0 or ms < last[1]:
                raise ValueError("invalid timing reference")
            last = k, ms

    def slow(self, k, ms):
        if not isinstance(k, int) or not math.isfinite(ms) or ms < 0 or k < 0:
            raise ValueError("invalid prompt progress")
        if self.history:
            p, t = self.history[-1]
            if k < p or ms < t:
                raise ValueError("prompt progress moved backwards")
            if k == p:
                return False
        if k == 0:
            return False
        self.history.append([k, ms])
        if k < 8192 or not self.ref:
            return False
        i = bisect_left(self.ref, [k])
        if i == len(self.ref):
            return False
        a, b = self.ref[i - 1] if i else (0, 0)
        c, d = self.ref[i]
        expected = b + (d - b) * (k - a) / (c - a)
        if ms <= expected * (1 + self.slack):
            self.late = None
        elif self.late is None:
            self.late = k
        return self.late is not None and k - self.late >= 2048


def measure(stream, n, screen):
    if screen.ref and screen.ref[-1][0] != n:
        raise ValueError(f"reference must cover all {n} tokens")
    tokens = []
    end = None
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(event["error"])
        if progress := event.get("prompt_progress"):
            k = progress["processed"]
            ms = progress["time_ms"]
            if progress["total"] != n or progress["cache"] or k > n:
                raise ValueError(f"expected a fresh {n}-token prompt, received {progress}")
            if screen.slow(k, ms) and k < n:
                return dict(status="cancelled", processed=k, elapsed_ms=ms)
        for choice in event.get("choices", []):
            tokens.append(choice["delta"].get("content") or "")
        if "gaudium" in event:
            end = event
    else:
        raise ValueError("stream ended before [DONE]")
    if not end or not screen.history or screen.history[-1][0] != n:
        raise ValueError("incomplete prefill or missing final measurements")
    stats = end["gaudium"]
    timing = end["timings"]
    if (timing["prompt_n"] != n or timing["cache_n"]
            or not math.isfinite(stats["prefill_ms"]) or stats["prefill_ms"] <= 0):
        raise ValueError("server reported an unexpected prompt length or cache hit")
    ids = stats["tokens"]
    if not ids or len(ids) != timing["predicted_n"]:
        raise ValueError("missing output token IDs")
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", "".join(tokens))
    hits = {team: code in codes for team, code in KEYS.items()}
    return dict(
        status="pass" if all(hits.values()) else "miss",
        hits=hits,
        ids=ids,
        method=stats["engine_method"],
        ttft_ms=stats["ttft_ms"],
        prefill_ms=stats["prefill_ms"],
        prefill_tok_s=1000 * n / stats["prefill_ms"],
        decode_tok_s=stats["decode_tok_s"],
        steps=stats["steps"],
        decode_ms=stats["decode_loop_ms"],
        step_ms=stats["ms_per_step"],
        accepted=timing.get("draft_n_accepted", 0),
        drafted=timing.get("draft_n", 0),
        queued_ms=stats["queued_ms"],
    )


def run(base, model, n, insight, previous, slack):
    def message(text):
        return dict(model=model, max_tokens=REPLY, chat_template_kwargs={"enable_thinking": False, "current_date": DAY},
                    messages=[dict(role="user", content=text)])

    def count(text):
        return read_json(base, "/gaudium/count_tokens", message(text))["n_prompt_tokens"]

    prompt = fixture(n, count)
    body = dict(message(prompt), stream=True, temperature=0, seed=2745, top_k=32, top_p=.93,
                gaudium_return_tokens=True, gaudium_insight=insight, gaudium_ghost=insight,
                timings_per_token=True, cache_prompt=False, return_progress=True)
    identity = digest(json.dumps({k: v for k, v in body.items() if k != "model"}, sort_keys=True))
    if previous and (previous["request"] != identity or previous["status"] != "pass"):
        raise ValueError(f"reference for {n} has a different request or did not pass")
    screen = Screen(previous["progress"] if previous else [], slack)
    start = time.monotonic()
    # Closing the response cancels only our request. The worker drains
    # issued device work before reusing any state.
    with post(base, "/v1/chat/completions", body) as stream:
        row = measure(stream, n, screen)
    row.update(model=model, prompt=n, request=identity, progress=screen.history,
               wall_ms=(time.monotonic() - start) * 1000)
    if "ids" in row:
        row["wall_tok_s"] = len(row["ids"]) * 1000 / row["wall_ms"]
        if previous:
            row["same_ids"] = row["ids"] == previous["ids"]
            if row["status"] == "pass" and row["prefill_ms"] > previous["prefill_ms"] * (1 + slack):
                row["status"] = "slower"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="prior JSONL from the same test settings")
    parser.add_argument("--slack", type=float, default=.08, help="allowed fractional regression")
    parser.add_argument("--insight", action="store_true", help="enable probes, Radar and previews")
    parser.add_argument("--max-input", type=int, default=262144 - 128 - REPLY,
                        help="largest admitted input after reserving 32 reply tokens")
    args = parser.parse_args()
    references = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            if row["prompt"] in references:
                parser.error("duplicate reference length")
            references[row["prompt"]] = row
    with args.output.open("x") as out:
        for n in sizes(args.max_input):
            if args.reference and n not in references:
                parser.error(f"missing reference for {n}")
            row = run(args.server, args.model, n, args.insight, references.get(n), args.slack)
            print(json.dumps(row), file=out, flush=True)
            print(n, row["status"], round(row.get("prefill_tok_s", 0)), "tok/s",
                  row.get("hits", row.get("processed")), flush=True)
            if row["status"] != "pass":
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
