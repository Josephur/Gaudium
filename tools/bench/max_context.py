#!/usr/bin/env python3
"""Ask a served model the longest prompt its context takes, without drafts and with them, and judge the replies.

    max_context.py run --server http://127.0.0.1:8090 --model q38 --context 262144 --log server.log --output q38.jsonl
                       --weights FP8 --cache "BF16 keys, FP8 values" --head FP8 --drafter DSpine --draft-format FP8
    max_context.py judge q38.jsonl q38-other-head.jsonl ...

`run` sends one synthetic prompt twice, greedy and uncached. Its length is the context less the reply and the
128 positions the engine keeps back, so prompt, reply and reserve fill the context to the last position. It carries
three codes near the start, the middle and the end. The formats must be those the engine wrote to its log for
this load: another format, or none, ends the run before a prompt is sent. A short or cached prompt, a short
reply and a reply without drafts where they were asked for end it too, with exit code 1. `judge` needs no server. It
fails when a reply with drafts differs from the one without, when nothing was drafted, when a prompt was cached or
short, or when a code is missing. Loads of one model with another output layer have another reply: `judge` says where they part.
Times are recorded and are no speed result: that needs a quiet host and repeats.
Standard library only.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from direct_prefill import KEYS, fixture
from needle import DAY, digest, read_json

MISSED = "a missing code"
RESERVE = 128  # gaudium/decisions/src/token_budget.rs, ctx_reserve
SUFFIX = ("\nEnd of log. In order, what are the unique six digit verification codes for the Falcon, Sunrise, and Fern "
          "teams? Give the three codes on the first line. Then tell a detailed story about a lighthouse keeper who finds an old map.")
LOADED = re.compile(r"^\[gaudium\] Direct (\S+): (\S+) weights.*?, K/V: (.+), output layer: (\w+)(?:, drafter: (\w+))?$", re.M)
PLAN = re.compile(r"^\[gaudium\] HBM plan by part: ([\d.]+) GiB", re.M)
MATRIX = re.compile(r"^\[gaudium\] +(W_lm8?) +([\d.]+) MiB", re.M)


def longest(context, reply):
    if reply < 1 or context <= RESERVE + reply:
        raise ValueError(f"a context of {context} has no room for a reply of {reply} and {RESERVE} positions in reserve")
    return context - RESERVE - reply


def loaded(log, wanted):
    """The formats the engine wrote for its load, which must be the wanted ones."""
    found = set(LOADED.findall(log))
    if len(found) != 1:
        raise ValueError(f"expected one line with the loaded formats, found {sorted(found)}")
    formats = dict(zip(("drafter", "weights", "cache", "head", "draft_format"), found.pop()))
    if formats != wanted:
        raise ValueError(f"the engine loaded {formats}, not {wanted}")
    matrices = {name: float(size) for name, size in MATRIX.findall(log)}
    if matrices and set(matrices) != {"W_lm8" if formats["head"] == "FP8" else "W_lm"}:
        raise ValueError(f"an output layer in {formats['head']} beside the matrices {matrices}")
    plans = PLAN.findall(log)
    return dict(formats, matrix_mib=matrices, plan_gib=float(plans[-1]) if plans else None)


def summary(reply, prompt, drafts):
    timing, engine = reply["timings"], reply["gaudium"]
    text = reply["choices"][0]["message"]["content"] or ""
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    return dict(
        drafts=drafts, prompt=timing["prompt_n"], cached=timing["cache_n"], expected_prompt=prompt,
        ids=engine["tokens"], hits={team: code in codes for team, code in KEYS.items()},
        drafted=timing.get("draft_n") or 0, accepted=timing.get("draft_n_accepted") or 0,
        steps=engine.get("steps"), ttft_ms=engine.get("ttft_ms"), prompt_tok_s=timing["prompt_per_second"],
        token_ms=timing["predicted_per_token_ms"], text=text)


def run(args):
    wanted = dict(drafter=args.drafter, weights=args.weights, cache=args.cache, head=args.head, draft_format=args.draft_format)
    formats = loaded(args.log.read_text(errors="replace"), wanted)
    prompt = longest(args.context, args.reply)

    def message(text):
        return dict(model=args.model, messages=[dict(role="user", content=text)], max_tokens=args.reply,
                    chat_template_kwargs={"enable_thinking": False, "current_date": DAY})

    text = fixture(prompt, lambda t: read_json(args.server, "/gaudium/count_tokens", message(t))["n_prompt_tokens"], SUFFIX)
    body = dict(message(text), temperature=0, seed=0, cache_prompt=False, ignore_eos=True, gaudium_return_tokens=True)
    with args.output.open("x") as out:
        for drafts in (False, True):
            reply = read_json(args.server, "/v1/chat/completions", body if drafts else dict(body, gaudium_draft_tokens="off"))
            row = dict(model=args.model, build=args.build, context=args.context, reply=args.reply, request=digest(text),
                       formats=formats, **summary(reply, prompt, drafts))
            print(json.dumps(row), file=out, flush=True)
            print(args.model, "drafts" if drafts else "no drafts", *(f"{k}={row[k]}" for k in
                  ("prompt", "cached", "drafted", "accepted", "hits", "ttft_ms", "token_ms")), len(row["ids"]), "tokens", flush=True)
            if partial := [name for name in faults(row) if name != MISSED]:
                raise SystemExit(f"a partial run: {', '.join(partial)}")


def faults(row):
    ids = row["ids"]
    checks = {
        "another prompt length": row["prompt"] == row["expected_prompt"] == longest(row["context"], row["reply"]),
        "a cached prompt": row["cached"] == 0,
        "another reply length": len(ids) == row["reply"],
        "no drafts" if row["drafts"] else "drafts in the run without them": (row["drafted"] > 0) == row["drafts"],
        MISSED: all(row["hits"].values()) and set(row["hits"]) == set(KEYS),
    }
    return [name for name, ok in checks.items() if not ok]


def apart(a, b):
    """The first place where two replies differ, or None."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def judge(rows):
    """The lines of the verdict and whether every load passed."""
    loads, lines, good = {}, [], bool(rows)
    for row in rows:
        f = row["formats"]
        key = (row["model"], row["context"], f["head"], f["drafter"], f["draft_format"], f["weights"], f["cache"], row["build"])
        pair = loads.setdefault(key, {})
        if row["drafts"] in pair:
            raise ValueError(f"two runs of {key}")
        pair[row["drafts"]] = row
    for key, pair in loads.items():
        bad = [f"{'drafts' if d else 'no drafts'}: {name}" for d, row in sorted(pair.items()) for name in faults(row)]
        if set(pair) != {False, True}:
            bad.append("one of the two runs is missing")
        else:
            plain, drafted = pair[False], pair[True]
            if plain["request"] != drafted["request"]:
                bad.append("the prompts differ")
            if (at := apart(plain["ids"], drafted["ids"])) is not None:
                bad.append(f"the replies part at token {at}")
        good &= not bad
        lines.append(f"{'FAIL' if bad else 'pass'} {' | '.join(map(str, key))}{': ' if bad else ''}{'; '.join(bad)}")
    plain = [(key, pair[False]) for key, pair in loads.items() if False in pair]
    for i, (a, x) in enumerate(plain):
        for b, y in plain[i + 1:]:
            if a[:2] != b[:2]:
                continue
            at = apart(x["ids"], y["ids"])
            where = "the same reply" if at is None else f"the replies part at token {at}"
            if x["request"] != y["request"]:
                good, where = False, "FAIL: another prompt"
            elif a[2] == b[2] and a[5:] == b[5:] and at is not None:
                good, where = False, f"FAIL: one output layer, {where}"
            lines.append(f"{a[0]}, {'/'.join(a[2:5])} against {'/'.join(b[2:5])}: {where}")
    return lines, good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = parser.add_subparsers(dest="todo", required=True)
    ask = todo.add_parser("run", help="ask a loaded server")
    ask.add_argument("--server", required=True)
    ask.add_argument("--model", required=True)
    ask.add_argument("--context", type=int, required=True, help="the context the load was given, here the model's maximum")
    ask.add_argument("--reply", type=int, default=160)
    ask.add_argument("--log", type=Path, required=True, help="the log of this load")
    ask.add_argument("--output", type=Path, required=True)
    ask.add_argument("--build", default="", help="the commit of the engine, kept in the rows")
    ask.add_argument("--drafter", required=True, help="as the log names it: DSpine or DFlash2")
    ask.add_argument("--weights", required=True, choices=("BF16", "FP8"))
    ask.add_argument("--cache", required=True, help='as the log names it: BF16, or "BF16 keys, FP8 values"')
    ask.add_argument("--head", required=True, choices=("BF16", "FP8"), help="the output layer")
    ask.add_argument("--draft-format", required=True, choices=("BF16", "FP8"))
    todo.add_parser("judge", help="compare saved runs").add_argument("rows", type=Path, nargs="+")
    args = parser.parse_args()
    if args.todo == "run":
        run(args)
        return 0
    lines, good = judge([json.loads(line) for path in args.rows for line in path.read_text().splitlines()])
    print(*lines, sep="\n")
    return not good


if __name__ == "__main__":
    sys.exit(main())
