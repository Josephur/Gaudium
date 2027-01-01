#!/usr/bin/env python3
"""Ask a served model the longest prompt its context takes, without drafts and with them, and judge the replies.

    max_context.py run --plan qwen3_head_max.json --load q38-fp8-dspine-fp8 --server http://127.0.0.1:8090
                       --build <full commit> --log server.log --output q38-fp8-dspine-fp8.jsonl
    max_context.py judge --plan qwen3_head_max.json --build <full commit> *.jsonl

The plan names every load: its alias, checkpoint, context, formats and drafter. `run` sends one synthetic prompt twice,
greedy and uncached. Its length is the context less the reply and the 128 positions the engine keeps back, so prompt,
reply and reserve fill the context to the last position. It carries three codes near the start, the middle and the end.

Before the prompt, and again behind the replies, the server must say that the planned load is the resident one: alias, checkpoint, build,
context, one slot, formats and drafter. The log must be of a server at that port with that alias, and must show the same
formats and the output matrix on the card. `run` ends with exit code 1 when any of this or a reply is not as planned, except for
missing codes and unequal replies, which are findings for `judge`.

The rows hold what the server, the log and the replies said. `judge` needs no server. It checks all of it again from there,
with the same rules, and compares the replies token for token. It passes only when every planned load is there once, and each
has its partner: the same load, prompt and build with the other output layer. `--models` narrows the plan to some models.
Times are recorded and are no speed result: that needs a quiet host and repeats.
Standard library only.
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from direct_prefill import KEYS, fixture
from needle import DAY, digest, read_json

RESERVE = 128  # gaudium/decisions/src/token_budget.rs, ctx_reserve
MISSED = "the first line is not the three codes in their order"
CODES = r"\s*" + r"[\s,]+".join(KEYS.values()) + r"[\s,.]*"  # nothing but the codes and what separates them
SUFFIX = ("\nEnd of log. In order, what are the unique six digit verification codes for the Falcon, Sunrise, and Fern "
          "teams? Write only the three codes, in this order and separated by commas, on the first line. "
          "Then tell a detailed story about a lighthouse keeper who finds an old map.")
LOADED = re.compile(r"^\[gaudium\] Direct (\S+): (\S+) weights.*?, K/V: (.+), output layer: (\w+)(?:, drafter: (\w+))?$")
MATRIX = re.compile(r"^\[gaudium\] +(W_lm8?) +([\d.]+) MiB +x1$")
PLAN = re.compile(r"^\[gaudium\] HBM plan by part: ([\d.]+) GiB")
SERVES = re.compile(r"^\[server\] listening on http://[^/]*:(\d+)/\S* \(models: ([^)]*?), lazy=")
METHOD = {"DSpine": "ds", "DFlash2": "df"}  # gaudium/src/server/readout.rs, method_label


def longest(context, reply):
    if reply < 1 or context <= RESERVE + reply:
        raise ValueError(f"a context of {context} has no room for a reply of {reply} and {RESERVE} positions in reserve")
    return context - RESERVE - reply


def live(server):
    """What the server says of the engine it runs."""
    with urllib.request.urlopen(server.rstrip("/") + "/gaudium/engine", timeout=60) as response:
        said = json.load(response)
    info = said.get("info") or {}
    return dict({k: said.get(k) for k in ("state", "mock", "resident")},
                **{k: info.get(k) for k in ("model", "build", "n_ctx", "context_budget", "startup_s", "model_desc")})


def live_faults(said, load, build):
    """Where the server's own description is not the planned load."""
    desc = said.get("model_desc") or {}
    precision, drafter = desc.get("precision") or {}, desc.get("drafter") or {}
    head = "FP8 readout (--lm-head fp8), BF16 embedding" if load["head"] == "FP8" else "BF16 embedding and readout"
    commit = re.search(r"\(([0-9a-f]{12,40})\b", said.get("build") or "")
    if load["weights"] == load["head"] == "BF16":
        head = None
    said_and_planned = {
        "state": (said.get("state"), "ready"),
        "mock engine": (bool(said.get("mock")), False),
        "resident model": (said.get("resident"), load["model"]),
        "alias": (said.get("model"), load["model"]),
        "build": (commit[1] if commit else None, build[:len(commit[1])] if commit else build),
        "context": (said.get("n_ctx"), load["context"]),
        "slots": ((said.get("context_budget") or {}).get("slots"), 1),
        "checkpoint": (desc.get("checkpoint"), load["checkpoint"]),
        "weights and output layer": (re.sub(r" \((re|de)quantised from .* on disk\)$", "", precision.get("weights") or ""),
                                     f"{load['weights']} matrices, {head}" if head else "BF16"),
        "K/V": (precision.get("kv"), load["cache"]),
        "drafter": (drafter.get("kind"), load["drafter"].lower()),
        "drafter's checkpoint": (drafter.get("checkpoint"), load["draft_checkpoint"]),
        "drafter's format": (precision.get("drafter"), load["draft_format"]),
    }
    return [f"the server's {what} is {a!r}, not {b!r}" for what, (a, b) in said_and_planned.items() if a != b]


def evidence(log):
    """The lines of the log that say what was loaded and served."""
    return sorted({line for line in log.splitlines() if any(p.match(line) for p in (LOADED, MATRIX, PLAN, SERVES))})


def log_faults(lines, load, server):
    """Where the log is not of the planned load at this server."""
    def found(pattern):
        return [m.groups() for m in map(pattern.match, lines) if m]
    bad = []
    formats = (load["drafter"], load["weights"], load["cache"], load["head"], load["draft_format"])
    if found(LOADED) != [formats]:
        bad.append(f"the log has the formats {found(LOADED)}, not {formats}")
    if [name for name, _ in found(MATRIX)] != ["W_lm8" if load["head"] == "FP8" else "W_lm"]:
        bad.append(f"the log has the output matrices {found(MATRIX)} for one in {load['head']}")
    if found(SERVES) != [(str(urllib.parse.urlsplit(server).port), load["model"])]:
        bad.append(f"the log is of a server {found(SERVES)}, not of {load['model']} at {server}")
    return bad


def reply_faults(row, load, reply):
    """What is wrong with one saved reply."""
    timing, engine, drafts = row["timings"], row["gaudium"], row["drafts"]
    prompt = longest(load["context"], reply)
    cache = "BF16 K/V" if load["cache"] == "BF16" else load["cache"]
    label = f"Direct {load['weights']} ({cache})" if load["weights"] == "FP8" else "Direct BF16"
    method, ran = engine.get("method") or "", engine.get("engine_method") or ""
    asked = method.startswith(METHOD[load["drafter"]]) and ran.startswith(load["drafter"].lower() + " K=") if drafts \
        else method == "0" and ran.startswith("K=0 ")
    first = next((line for line in (row["text"] or "").splitlines() if line.strip()), "")
    checks = {
        f"a prompt of {timing.get('prompt_n')} tokens, not {prompt}": timing.get("prompt_n") == prompt,
        "a cached prompt": timing.get("cache_n") == 0,
        f"a reply of {len(engine.get('tokens') or [])} tokens, not {reply}": len(engine.get("tokens") or []) == timing.get("predicted_n") == reply,
        "no drafts" if drafts else "drafts in the run without them": bool(timing.get("draft_n")) == drafts,
        f"the decode method {method!r}, {ran!r}": asked and ran.endswith(label),
        MISSED: re.fullmatch(CODES, first) is not None,
    }
    return [name for name, ok in checks.items() if not ok]


def faults(row, load, reply, build):
    """Everything wrong with one saved row, read again from what the server, the log and the reply said."""
    bad = [f"{when}: {f}" for when, said in row["live"].items() for f in live_faults(said, load, build)]
    if row["live"]["before"] != row["live"]["after"]:
        bad.append("the server's engine changed during the run")
    return bad + log_faults(row["log"], load, row["server"]) + reply_faults(row, load, reply)


def run(args, plan):
    load, reply = plan["loads"][args.load], plan["reply"]
    before, lines = live(args.server), evidence(args.log.read_text(errors="replace"))
    if bad := live_faults(before, load, args.build) + log_faults(lines, load, args.server):
        raise SystemExit("not the planned load: " + "; ".join(bad))

    def message(text):
        return dict(model=load["model"], messages=[dict(role="user", content=text)], max_tokens=reply,
                    chat_template_kwargs={"enable_thinking": False, "current_date": DAY})

    text = fixture(longest(load["context"], reply),
                   lambda t: read_json(args.server, "/gaudium/count_tokens", message(t))["n_prompt_tokens"], SUFFIX)
    body = dict(message(text), temperature=0, seed=0, cache_prompt=False, ignore_eos=True, gaudium_return_tokens=True)
    with args.output.open("x") as out:
        for drafts in (False, True):
            said = read_json(args.server, "/v1/chat/completions", body if drafts else dict(body, gaudium_draft_tokens="off"))
            row = dict(load=args.load, drafts=drafts, request=digest(json.dumps(body, sort_keys=True)), server=args.server, log=lines,
                       live=dict(before=before, after=live(args.server)), timings=said["timings"], gaudium=said["gaudium"],
                       text=said["choices"][0]["message"]["content"])
            print(json.dumps(row), file=out, flush=True)
            t, bad = said["timings"], faults(row, load, reply, args.build)
            print(args.load, "drafts" if drafts else "no drafts", f"prompt={t['prompt_n']} reply={t['predicted_n']} drafted={t.get('draft_n')}",
                  f"accepted={t.get('draft_n_accepted')} method={said['gaudium'].get('engine_method')!r}", *bad, sep=" | ", flush=True)
            if partial := [f for f in bad if f != MISSED]:
                raise SystemExit(f"not the planned run: {'; '.join(partial)}")


def apart(a, b):
    """The first place where two replies differ, or None."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def judge(rows, plan, build, models=None):
    """The lines of the verdict and whether every planned load passed."""
    wanted = {name: load for name, load in plan["loads"].items() if not models or load["model"] in models}
    got, lines, good = {}, [], True

    def say(name, bad, note=""):
        nonlocal good
        good &= not bad
        lines.append(f"{'FAIL' if bad else 'pass'} {name}{': ' if bad or note else ''}{'; '.join(bad) or note}")

    if not wanted or set(models or ()) - {load["model"] for load in wanted.values()}:
        say("plan", ["it has no load for the models named"])
    for row in rows:
        if row["load"] not in wanted:
            say(row["load"], ["not a load of this plan"])
        elif row["drafts"] in got.setdefault(row["load"], {}):
            say(row["load"], ["one run twice"])
        else:
            got[row["load"]][row["drafts"]] = row
    for name, load in wanted.items():
        pair = got.get(name, {})
        bad = [f"{'drafts' if d else 'no drafts'}: {f}" for d, row in sorted(pair.items()) for f in faults(row, load, plan["reply"], build)]
        if set(pair) != {False, True}:
            bad.append("not run with drafts and without them")
        else:
            if pair[False]["request"] != pair[True]["request"]:
                bad.append("the prompts differ")
            if pair[False]["live"] != pair[True]["live"]:
                bad.append("two loads of the engine")
            if (at := apart(pair[False]["gaudium"]["tokens"], pair[True]["gaudium"]["tokens"])) is not None:
                bad.append(f"the replies part at token {at}")
        say(name, bad)

    def but(load, *names):
        return {k: v for k, v in load.items() if k not in names}

    plain = {name: got[name][False] for name in wanted if False in got.get(name, {})}
    for name, load in wanted.items():
        partners = [other for other, l in wanted.items() if l["head"] != load["head"] and but(l, "head") == but(load, "head")]
        if len(partners) != 1 or partners[0] not in plain or name not in plain:
            say(f"{name} against the other output layer", ["unpaired"])
        elif load["head"] == "BF16":
            a, b = plain[name], plain[partners[0]]
            at = apart(a["gaudium"]["tokens"], b["gaudium"]["tokens"])
            say(f"{name} against {partners[0]}", ["the prompts differ"] if a["request"] != b["request"] else [],
                "the same reply" if at is None else f"the replies part at token {at}, as two output layers may")
        for other, l in wanted.items():
            if other > name and but(l, "draft_format") == but(load, "draft_format") and name in plain and other in plain:
                a, b = plain[name], plain[other]
                at = apart(a["gaudium"]["tokens"], b["gaudium"]["tokens"])
                bad = ["the prompts differ"] if a["request"] != b["request"] else [] if at is None else [f"the replies part at token {at}"]
                say(f"{name} against {other}, both without drafts", bad, "the same reply")
    return lines, good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = parser.add_subparsers(dest="todo", required=True)
    ask, verdict = todo.add_parser("run", help="ask a loaded server"), todo.add_parser("judge", help="judge saved runs")
    for p in (ask, verdict):
        p.add_argument("--plan", type=Path, required=True, help="JSON with the loads, as qwen3_head_max.json")
        p.add_argument("--build", required=True, help="the full commit the engine must have")
    ask.add_argument("--server", required=True)
    ask.add_argument("--load", required=True, help="the name of the load in the plan")
    ask.add_argument("--log", type=Path, required=True, help="the log of this server")
    ask.add_argument("--output", type=Path, required=True)
    verdict.add_argument("--models", help="only these aliases of the plan, with commas")
    verdict.add_argument("rows", type=Path, nargs="+")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.build):
        parser.error("--build takes the full commit")
    plan = json.loads(args.plan.read_text())
    if args.todo == "run":
        run(args, plan)
        return 0
    rows = [json.loads(line) for path in args.rows for line in path.read_text().splitlines()]
    lines, good = judge(rows, plan, args.build, args.models and args.models.split(","))
    print(*lines, sep="\n")
    return not good


if __name__ == "__main__":
    sys.exit(main())
