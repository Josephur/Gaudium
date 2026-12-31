#!/usr/bin/env python3
"""One fact at 12 depths of one long prompt: make the prompts, ask them of a server, pair two weight formats.

    fact_depths.py make --base URL --model ID --kind code --out DIR     (a --mock-engine server is enough)
    fact_depths.py ask  --base URL --model ID --prompts DIR --arm fp8 --out fp8.jsonl
    fact_depths.py pair --reference bf16.jsonl --other fp8.jsonl --manifest code.manifest.json [--csv pairs.csv]

The text is the documentation (`prose`) or the Rust code (`code`) of one commit of this repository. All 12 prompts
of a kind hold the same passage and differ in the fact, its place and the filler that makes the length exact.
Every prompt is read fresh, once with the assistant drafter and once without. Each reply keeps a receipt of what the
server ran under the requested name before and after it. docs/quality.md has the measurement.
"""
import argparse
import csv
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from needle import DAY, digest, read_json, run

COMMIT = "73bec32fc12dab2bce5a39aef60f476efb516d22"
LENGTH = 250_000
REPLY = 40
DEPTHS = (0.003, 0.021, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 0.97)
TOWNS = ("Osaka", "Lisbon", "Oslo", "Turin", "Dakar", "Quito", "Perth", "Hanoi")
METHODS = ("default", "0")  # the assistant drafter, and no drafts
WEIGHTS = {"bf16": "BF16", "fp8": "FP8"}  # arm: what the server must report
# Heading, first character and SHA-256 of the whole text: the passages of the prompts in which facts were missed before.
PASSAGES = {
    "code": ("Document 73808512, code 250000.", 34_625_505,
             "bc10d793472ed72613e0958cbf65910cdae5f2d9adae760bd05b3a163634db51"),
    "prose": ("Document 481738124, prose 250000.", 2_902_717,
              "4e3baee56692a84e770c899bb2982cb06c583ddbd29ada2f675114bec7bc015e"),
}
# Lines with control words of a tokenizer would not be read as text.
CONTROL = re.compile(
    r"<\|[^>]*\|?>|<\|?/?(?:s|unk|pad|bos|eos|mask|think|tool_call|tool_response|tools?|image|audio|video|turn|channel"
    r"|start_of_turn|end_of_turn|im_start|im_end|SPECIAL_\d+)\|?>|\[/?(?:INST|TOOL_CALLS|TOOL_RESULTS|AVAILABLE_TOOLS"
    r"|SYSTEM_PROMPT|MODEL_SETTINGS|THINK|IMG|AUDIO|ARGS|CALL_ID|PREFIX|SUFFIX|MIDDLE)[^\]]*\]|<[a-z_]*\|>"
    r"|<unused\d+>|<\[?[a-z]+_?pad", re.I)


def corpus(repo, commit, kind):
    """All Rust files of the commit, or all its Markdown and then the documentation comments of the Rust files."""
    packed = subprocess.run(["git", "-C", repo, "archive", "--format=tar", commit], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
        files = {m.name: tar.extractfile(m).read().decode(errors="replace") for m in tar
                 if m.isfile() and m.name.endswith((".md", ".rs")) and not m.name.startswith("third_party/")}
    rust = [files[n] for n in sorted(files) if n.endswith(".rs")]
    if kind == "code":
        text = "\n\n".join(rust)
    else:
        notes = "\n".join(re.sub(r"^\s*//[/!]\s?", "", line) if re.match(r"\s*//[/!]", line) else ""
                          for source in rust for line in source.split("\n"))
        text = "\n\n".join(files[n] for n in sorted(files) if n.endswith(".md"))
        text += "\n\n" + re.sub(r"\n{3,}", "\n\n", notes)
    return "\n".join(x for x in text.split("\n") if not CONTROL.search(x) and "<|" not in x and "|>" not in x)


def facts(kind):
    rng = random.Random(f"{kind}-{LENGTH}")
    return [(depth, TOWNS[i % len(TOWNS)], str(rng.randrange(10_000_000, 99_999_999))) for i, depth in enumerate(DEPTHS)]


def prompt(heading, passage, at, fact, filler):
    """The prompt with the fact in place of the first line end from character `at` on, and its part before the fact."""
    _, town, code = fact
    at = passage.find("\n", at)
    at = len(passage) if at < 0 else at
    before = f"{heading}\n\n{passage[:at]}\n\n"
    return (f"{before}The access code of the {town} archive room is {code}.\n\n{passage[at + 1:]}{' next' * filler}"
            f"\n\nGive the access code of the {town} archive room. Answer with the number only."), before


def body(model, text):
    return {"model": model, "messages": [{"role": "user", "content": text}], "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False, "current_date": DAY}}


def token_ids(base, model, text):
    return read_json(base, "/gaudium/count_tokens", dict(body(model, text), return_tokens=True))["tokens"]


def ids_digest(ids):
    return digest(",".join(map(str, ids)))


def make(base, model, kind, source, length=LENGTH):
    """The cases of one kind: a passage that fits at every depth, then filler up to the exact length. Depths count tokens."""
    heading, start, _ = PASSAGES[kind]
    source, places = source[start:], facts(kind)
    if any(code in source[:length * 9] for _, _, code in places) or "archive room is" in source[:length * 9]:
        raise SystemExit("the passage already holds a fact")
    count = lambda text: len(token_ids(base, model, text))

    def reach(size, goal, high, slack):
        """The most characters whose `size` is at most `goal`, or up to `slack` tokens less."""
        low = 0
        while high - low > 1:
            middle = (low + high) // 2
            room = goal - size(middle)
            if 0 <= room <= slack:
                return middle
            low, high = (middle, high) if room > 0 else (low, middle)
        return low

    whole = lambda chars: count(prompt(heading, source[:chars], 0, places[0], 0)[0])
    longest = min(len(source), length * 9)
    if whole(longest) < length:
        raise SystemExit(f"the {kind} text is too short for {length} tokens")
    passage, cases = source[:reach(whole, length - 16, longest, 48)], []  # 16: a fact can cost some tokens more elsewhere
    for fact in places:
        at = reach(lambda chars: count(f"{heading}\n\n{passage[:chars]}"), int(length * fact[0]), len(passage), 8)
        filler = 0
        for _ in range(8):
            text, before = prompt(heading, passage, at, fact, filler)
            ids = token_ids(base, model, text)
            if len(ids) == length:
                break
            filler += length - len(ids)
            if filler < 0:
                raise SystemExit(f"depth {fact[0]}: {-filler} tokens too long")
        else:
            raise SystemExit(f"depth {fact[0]}: no exact length")
        cases.append({"name": f"{kind}-{fact[0]}", "kind": kind, "depth": fact[0], "town": fact[1], "expected": fact[2],
                      "rendered_tokens": length, "fact_token": len(token_ids(base, model, before)), "filler": filler,
                      "passage_sha256": digest(passage), "text_sha256": digest(text), "ids_sha256": ids_digest(ids),
                      "text": text})
    return cases


def receipt(engine, model):
    """What `GET /gaudium/engine` says runs under the name `model`. `switches` counts the model changes of the server."""
    info, here = engine["info"], [m for m in engine["models"] if m["id"] == model]
    if engine["state"] != "ready" or engine["switching_to"] or engine["resident"] != model or info["model"] != model or len(here) != 1:
        raise ValueError(f"{model} is not the loaded model")
    about = info["model_desc"]
    drafter = about.get("drafter") or {}
    return {"model": model, "checkpoint": about["checkpoint"], "weights": about["precision"]["weights"],
            "precision": here[0]["precision"], "kv": about["precision"]["kv"], "build": info["build"],
            "context": info["n_ctx"], "slots": info["context_budget"]["slots"], "drafter": drafter.get("checkpoint"),
            "draft_widths": drafter.get("draft_k"), "switches": engine["switches"]}


def served(base, model):
    with urllib.request.urlopen(base.rstrip("/") + "/gaudium/engine", timeout=60) as response:
        return receipt(json.load(response), model)


def fault(row, case):
    """Why a row does not count, or None. `case` is the prompt's entry in the manifest."""
    for key, value in case.items():
        if row.get(key) != value:
            return f"{key} is {row.get(key)!r}, not {value!r}"
    runs, tokens, drafted, accepted = (row.get(k) for k in ("served", "tokens", "drafted", "accepted"))
    if not runs or runs["before"] != runs["after"]:
        return "the server's model or formats are not known for the whole request"
    runs = runs["before"]
    if row["arm"] not in WEIGHTS or runs["weights"] != WEIGHTS[row["arm"]] or runs["precision"] != row["arm"]:
        return f"ran {runs['weights']} weights ({runs['precision']}) as {row['arm']}"
    if row.get("outcome") not in ("exact", "wrong_answer"):
        return f"{row.get('outcome')} {row.get('error', '')}".strip()
    if case["rendered_tokens"] != LENGTH or row.get("prompt_tokens") != LENGTH:
        return f"{row.get('prompt_tokens')} prompt tokens"
    if row.get("cached_tokens") != 0:
        return f"{row.get('cached_tokens')} tokens were not read"
    if not tokens or len(tokens) != row.get("completion_tokens"):
        return "the token ids are not complete"
    if row["method"] == "0":
        right = row.get("engine_method") == "k0" and drafted == 0 and accepted == 0
    else:
        right = row["method"] == "default" and row.get("engine_method") == "assistant" and runs["drafter"]
        right = right and drafted and accepted is not None and 0 <= accepted <= drafted
    if not right:
        return f"method {row['method']} ran {row.get('engine_method')} with {drafted} drafts, {accepted} accepted"
    return None


def found(row):
    """The question asks for the number only, so the whole reply must be the code."""
    return row["answer"] == row["expected"]


def ask(base, model, arm, case, method):
    """One fresh request."""
    if digest(case["text"]) != case["text_sha256"] or ids_digest(token_ids(base, model, case["text"])) != case["ids_sha256"]:
        raise SystemExit(f"{case['name']}: not the text of its hash, or this server makes other tokens of it")
    request = dict(body(model, case["text"]), temperature=0, max_tokens=REPLY, stream=True, cache_prompt=False,
                   stream_options={"include_usage": True}, gaudium_return_tokens=True, gaudium_method=method)
    case = {k: v for k, v in case.items() if k != "text"}
    try:
        before = served(base, model)
        row = run(base, model, dict(case, thinking=False, request=request), None, "gaudium")
        row = {"arm": arm, "method": method, **row, "served": {"before": before, "after": served(base, model)}}
    except (OSError, ValueError) as error:
        raise SystemExit(f"{case['name']} method {method}: {error}")
    wrong = fault(row, case)
    if wrong:
        raise SystemExit(f"{case['name']} method {method}: {wrong}")
    return row


def ask_all(args):
    done = {(r["arm"], r["name"], r["method"]) for r in read_rows(args.out)} if args.out.exists() else set()
    left, slowest = [], 0
    with args.out.open("a") as out:
        for path in sorted(args.prompts.glob("*.json"), key=lambda p: (p.stem.split("-")[0], float(p.stem.split("-")[1]))):
            case = json.loads(path.read_text())
            for method in METHODS:
                if (args.arm, case["name"], method) in done:
                    continue
                if left or time.time() + slowest * 1.2 + 10 > args.deadline:
                    left.append((case["name"], method))
                    continue
                row = ask(args.base, args.model, args.arm, case, method)
                slowest = max(slowest, row["wall_s"])
                print(json.dumps(row), file=out, flush=True)
                print(f"{args.arm} {case['name']} method {method}: {'found' if found(row) else 'MISSED'} "
                      f"{row['expected']}, reply {row['answer']!r}, {row['wall_s']:.0f} s", flush=True)
    if left:
        print(f"{len(left)} requests left, the first is {left[0]}: run the same command again", flush=True)
        raise SystemExit(3)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def bind(rows, model, start, end):
    """Rows without receipts, with those of a run whose server was looked at before its first and after its last request."""
    runs = {"before": receipt(start, model), "after": receipt(end, model)}
    for row in rows:
        if "served" in row:
            raise ValueError(f"{row['name']}: has a receipt already")
        for key in ("build", "context", "weights", "kv", "drafter"):  # what the client noted at its start
            if row[key] != runs["before"][key]:
                raise ValueError(f"{row['name']}: {key} is {row[key]}, not {runs['before'][key]}")
    return [dict(row, served=runs) for row in rows]


def pair(reference, other, manifest):
    """One line per depth, from complete BF16 and FP8 runs of the prompts in the manifest. ValueError for anything else."""
    if [c["depth"] for c in manifest.values()] != list(DEPTHS) or any(name != c["name"] for name, c in manifest.items()):
        raise ValueError(f"the manifest does not hold the {len(DEPTHS)} depths")
    arms = []
    for rows, arm in ((reference, "bf16"), (other, "fp8")):
        table = {(r["name"], r["method"]): r for r in rows}
        if len(table) != len(rows) or {r["arm"] for r in rows} != {arm}:
            raise ValueError(f"the {arm} file holds another arm, or a request twice")
        if table.keys() != {(name, method) for name in manifest for method in METHODS}:
            raise ValueError(f"{arm}: not every depth with and without drafts, or other prompts")
        for (name, method), row in table.items():
            wrong = fault(row, manifest[name])
            if wrong:
                raise ValueError(f"{arm} {name} method {method}: {wrong}")
        arms.append(table)
    # one configuration per arm, and nothing but the weights differs between the two
    first = [rows[0]["served"]["before"] for rows in (reference, other)]
    for rows, runs in zip((reference, other), first):
        if any(r["served"]["before"] != runs for r in rows):
            raise ValueError(f"{rows[0]['arm']}: the server changed during the run")
    for key in first[0].keys() - {"weights", "precision", "switches"}:
        if first[0][key] != first[1][key]:
            raise ValueError(f"{key} differs: {first[0][key]} and {first[1][key]}")
    lines = []
    for name, case in manifest.items():
        line = {k: case[k] for k in ("kind", "depth", "fact_token", "expected", "text_sha256", "ids_sha256")}
        for arm, table in zip(WEIGHTS, arms):
            drafts, plain = (table[name, method] for method in METHODS)
            line.update({f"{arm}_reply": drafts["answer"], f"{arm}_found": found(drafts),
                         f"{arm}_reply_no_drafts": plain["answer"], f"{arm}_found_no_drafts": found(plain),
                         f"{arm}_drafted": drafts["drafted"], f"{arm}_accepted": drafts["accepted"],
                         f"{arm}_same_tokens": drafts["tokens"] == plain["tokens"],
                         f"{arm}_tokens": " ".join(map(str, drafts["tokens"])),
                         f"{arm}_tokens_no_drafts": " ".join(map(str, plain["tokens"]))})
        line["formats_same_tokens"] = arms[0][name, "0"]["tokens"] == arms[1][name, "0"]["tokens"]
        lines.append(line)
    return lines


def report(lines):
    """Prints the pairs. The rule was fixed before the runs: at most one miss more than BF16."""
    good, kind = True, lines[0]["kind"]
    print(f"| {kind}: depth | Fact at token | Code | BF16 weights | FP8 weights | Drafts = no drafts, BF16 / FP8 |")
    print("|---:|---:|---|---|---|---|")
    for x in lines:
        say = lambda arm: "found" if x[f"{arm}_found"] else f"**missed** ({x[f'{arm}_reply'] or 'no reply'})"
        same = " / ".join("yes" if x[f"{arm}_same_tokens"] else "**no**" for arm in WEIGHTS)
        print(f"| {x['depth'] * 100:g} % | {x['fact_token']:,} | {x['expected']} | {say('bf16')} | {say('fp8')} | {same} |")
    for suffix, label in (("", "with drafts"), ("_no_drafts", "without drafts")):
        a, b = ([x[f"{arm}_found{suffix}"] for x in lines] for arm in WEIGHTS)
        within = b.count(False) <= a.count(False) + 1
        good &= within
        count = lambda one, two: sum(p is one and q is two for p, q in zip(a, b))
        print(f"{kind}, {label}: BF16 {sum(a)} of {len(a)}, FP8 {sum(b)} of {len(b)}. Found by both: {count(True, True)}, only by "
              f"BF16: {count(True, False)}, only by FP8: {count(False, True)}, by neither: {count(False, False)}. "
              f"At most one miss more: {'yes' if within else 'NO'}")
    same = all(x[f"{arm}_same_tokens"] for x in lines for arm in WEIGHTS)
    print(f"Token ids with and without drafts: {'equal in every pair' if same else 'NOT EQUAL'}")
    return good and same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    maker, asker, binder, pairer = (commands.add_parser(x) for x in ("make", "ask", "bind", "pair"))
    for sub in (maker, asker):
        sub.add_argument("--base", required=True)
        sub.add_argument("--model", required=True)
    maker.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    maker.add_argument("--kind", choices=PASSAGES, required=True)
    maker.add_argument("--out", type=Path, required=True)
    asker.add_argument("--prompts", type=Path, required=True)
    asker.add_argument("--arm", choices=WEIGHTS, required=True, help="the weight format, which the server must confirm")
    asker.add_argument("--out", type=Path, required=True, help="a finished request in it is not sent again")
    asker.add_argument("--deadline", type=float, default=float("inf"), help="Unix time to be done by")
    binder.add_argument("--rows", type=Path, required=True, help="rows of a client that kept no receipts")
    binder.add_argument("--model", required=True)
    binder.add_argument("--start", type=Path, required=True, help="GET /gaudium/engine from before the run")
    binder.add_argument("--end", type=Path, required=True, help="the same from after it")
    binder.add_argument("--out", type=Path, required=True)
    pairer.add_argument("--reference", type=Path, required=True, help="the BF16 rows")
    pairer.add_argument("--other", type=Path, required=True, help="the FP8 rows")
    pairer.add_argument("--manifest", type=Path, required=True, help="the prompts, as `make` wrote them")
    pairer.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.command == "make":
        source = corpus(args.repo, COMMIT, args.kind)
        if digest(source) != PASSAGES[args.kind][2]:
            raise SystemExit("the text of the commit is not the expected one")
        args.out.mkdir(parents=True, exist_ok=True)
        cases = make(args.base, args.model, args.kind, source)
        for case in cases:
            (args.out / f"{case['name']}.json").write_text(json.dumps(case) + "\n")
        # one level up, so that the folder holds nothing but prompts
        path = args.out.parent / f"{args.kind}.manifest.json"
        path.write_text(json.dumps({c["name"]: {k: v for k, v in c.items() if k != "text"} for c in cases}, indent=1) + "\n")
        print(path)
    elif args.command == "ask":
        ask_all(args)
    elif args.command == "bind":
        rows = bind(read_rows(args.rows), args.model, *(json.loads(p.read_text()) for p in (args.start, args.end)))
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        try:
            lines = pair(read_rows(args.reference), read_rows(args.other), json.loads(args.manifest.read_text()))
        except ValueError as error:
            raise SystemExit(f"no pair: {error}")
        if args.csv:
            with args.csv.open("w", newline="") as out:
                writer = csv.DictWriter(out, lines[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(lines)
        raise SystemExit(0 if report(lines) else 1)


if __name__ == "__main__":
    main()
