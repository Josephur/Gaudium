#!/usr/bin/env python3
"""One fact at 12 depths of one long prompt: make the prompts, ask them of a server, pair two weight formats.

    fact_depths.py make --base URL --model ID --kind code --out DIR     (a --mock-engine server is enough)
    fact_depths.py ask  --base URL --model ID --prompts DIR --arm fp8 --out fp8.jsonl
    fact_depths.py pair --reference bf16.jsonl --other fp8.jsonl [--manifest prompts.json] [--csv pairs.csv]

The text is the documentation (`prose`) or the Rust code (`code`) of one commit of this repository. All 12 prompts
of a kind hold the same passage and differ in the fact, its place and the filler that makes the length exact.
Every prompt is read fresh, once with the server's drafter and once without. docs/quality.md has the measurement.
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
METHODS = ("default", "0")  # the server's drafter, and no drafts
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


def load(base):
    """What the server says it runs: the build and the format of each part."""
    with urllib.request.urlopen(base.rstrip("/") + "/gaudium/engine", timeout=60) as response:
        info = json.load(response)["info"]
    precision = info["model_desc"]["precision"]
    return {"build": info["build"], "context": info["n_ctx"], "weights": precision["weights"], "kv": precision["kv"],
            "drafter": (info["model_desc"].get("drafter") or {}).get("checkpoint")}


def ask(base, model, arm, case, method):
    """One fresh request. `fault` says why the row does not count."""
    served = token_ids(base, model, case["text"])
    if ids_digest(served) != case["ids_sha256"]:
        raise SystemExit(f"{case['name']}: this server makes other tokens of the prompt")
    request = dict(body(model, case["text"]), temperature=0, max_tokens=REPLY, stream=True, cache_prompt=False,
                   stream_options={"include_usage": True}, gaudium_return_tokens=True, gaudium_method=method)
    row = {k: v for k, v in case.items() if k != "text"}
    row = {"arm": arm, "method": method, **run(base, model, dict(row, thinking=False, request=request), None, "gaudium")}
    numbers = re.findall(r"\d{8}", row.get("answer", ""))
    row["returned"] = numbers[0] if numbers else None
    row["found"] = row["returned"] == case["expected"]
    if row["outcome"] not in ("exact", "wrong_answer"):
        row["fault"] = f"{row['outcome']} {row.get('error', '')}".strip()
    elif row["cached_tokens"] != 0:
        row["fault"] = f"{row['cached_tokens']} tokens were not read"
    elif not row.get("tokens"):
        row["fault"] = "no token ids"
    elif (row["engine_method"] == "k0") != (method == "0"):
        row["fault"] = f"ran {row['engine_method']}"
    return row


def ask_all(args):
    done = {(r["arm"], r["name"], r["method"]) for r in read_rows(args.out)} if args.out.exists() else set()
    left, slowest, runs = [], 0, load(args.base)
    print(f"{args.arm}: {runs}", flush=True)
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
                if "fault" in row:
                    raise SystemExit(f"{case['name']} method {method}: {row['fault']}")
                row.update(runs)
                slowest = max(slowest, row["wall_s"])
                print(json.dumps(row), file=out, flush=True)
                print(f"{args.arm} {case['name']} method {method}: {'found' if row['found'] else 'MISSED'} "
                      f"{row['expected']}, reply {row['answer']!r}, {row['wall_s']:.0f} s", flush=True)
    if left:
        print(f"{len(left)} requests left, the first is {left[0]}: run the same command again", flush=True)
        raise SystemExit(3)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def pair(reference, other, manifest=None):
    """One line per depth, from complete runs of the same prompts. Raises ValueError for anything that is not a pair."""
    arms = []
    for rows in (reference, other):
        table = {(r["name"], r["method"]): r for r in rows}
        if len(table) != len(rows) or len({r["arm"] for r in rows}) != 1:
            raise ValueError("a file holds one arm and each request once")
        if len({(r["build"], r["context"], r["weights"], r["kv"], r["drafter"]) for r in rows}) != 1:
            raise ValueError(f"{rows[0]['arm']}: more than one build or format")
        arms.append(table)
    for key in ("build", "context", "kv", "drafter"):
        if reference[0][key] != other[0][key]:
            raise ValueError(f"{key} differs: {reference[0][key]} and {other[0][key]}")
    if reference[0]["weights"] == other[0]["weights"]:
        raise ValueError(f"both ran {other[0]['weights']} weights")
    if arms[0].keys() != arms[1].keys():
        raise ValueError(f"not in both: {sorted(arms[0].keys() ^ arms[1].keys())}")
    names = list(dict.fromkeys(name for name, _ in arms[0]))
    for kind in {arms[0][n, METHODS[0]]["kind"] for n in names}:
        have = [arms[0][n, METHODS[0]]["depth"] for n in names if arms[0][n, METHODS[0]]["kind"] == kind]
        if sorted(have) != sorted(DEPTHS):
            raise ValueError(f"{kind}: {len(have)} of {len(DEPTHS)} depths")
    lines = []
    for name in names:
        four = [arm.get((name, method)) for arm in arms for method in METHODS]
        if None in four:
            raise ValueError(f"{name}: a method is missing")
        for key in ("text_sha256", "ids_sha256", "expected", "depth", "prompt_tokens"):
            if len({r[key] for r in four}) != 1:
                raise ValueError(f"{name}: {key} differs")
        if manifest is not None and manifest[name]["ids_sha256"] != four[0]["ids_sha256"]:
            raise ValueError(f"{name}: not the prompt of the manifest")
        if any(r["cached_tokens"] != 0 for r in four):
            raise ValueError(f"{name}: not read fresh")
        first = four[0]
        line = {k: first[k] for k in ("kind", "depth", "fact_token", "expected", "text_sha256", "ids_sha256")}
        for arm, (drafts, plain) in zip(("reference", "other"), (four[:2], four[2:])):
            line.update({f"{arm}": drafts["arm"], f"{arm}_returned": drafts["returned"], f"{arm}_found": drafts["found"],
                         f"{arm}_returned_no_drafts": plain["returned"], f"{arm}_found_no_drafts": plain["found"],
                         f"{arm}_drafted": drafts["drafted"], f"{arm}_accepted": drafts["accepted"],
                         f"{arm}_same_tokens": drafts["tokens"] == plain["tokens"],
                         f"{arm}_tokens": " ".join(map(str, drafts["tokens"]))})
        line["formats_same_tokens"] = four[1]["tokens"] == four[3]["tokens"]
        lines.append(line)
    return lines


def report(lines):
    """Prints the pairs. The rule was fixed before the runs: at most one miss more than the reference."""
    good = True
    for kind in dict.fromkeys(x["kind"] for x in lines):
        rows = [x for x in lines if x["kind"] == kind]
        names = rows[0]["reference"], rows[0]["other"]
        print(f"| {kind}: depth | token | expected | {names[0]} | {names[1]} | drafts = no drafts, {names[0]} / {names[1]} |")
        print("|---:|---:|---|---|---|---|")
        for x in rows:
            say = lambda arm: "found" if x[f"{arm}_found"] else f"**missed** ({x[f'{arm}_returned'] or 'no code'})"
            same = " / ".join("yes" if x[f"{arm}_same_tokens"] else "**no**" for arm in ("reference", "other"))
            print(f"| {x['depth'] * 100:g} % | {x['fact_token']:,} | {x['expected']} | {say('reference')} | {say('other')} | {same} |")
        for suffix, label in (("", "with drafts"), ("_no_drafts", "without drafts")):
            a, b = ([x[f"{arm}_found{suffix}"] for x in rows] for arm in ("reference", "other"))
            only_a, only_b = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b))
            within = b.count(False) <= a.count(False) + 1
            good &= within
            print(f"{kind}, {label}: {names[0]} {sum(a)} of {len(a)}, {names[1]} {sum(b)} of {len(b)}. Found only by "
                  f"{names[0]}: {only_a}, only by {names[1]}: {only_b}, by neither: {sum(not p and not q for p, q in zip(a, b))}. "
                  f"At most one miss more: {'yes' if within else 'NO'}")
    same = all(x[f"{arm}_same_tokens"] for x in lines for arm in ("reference", "other"))
    print(f"Token ids with and without drafts: {'equal in every pair' if same else 'NOT EQUAL'}")
    return good and same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    maker, asker, pairer = (commands.add_parser(x) for x in ("make", "ask", "pair"))
    for sub in (maker, asker):
        sub.add_argument("--base", required=True)
        sub.add_argument("--model", required=True)
    maker.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    maker.add_argument("--kind", choices=PASSAGES, required=True)
    maker.add_argument("--out", type=Path, required=True)
    asker.add_argument("--prompts", type=Path, required=True)
    asker.add_argument("--arm", required=True, help="name of the weight format this server runs")
    asker.add_argument("--out", type=Path, required=True, help="a finished request in it is not sent again")
    asker.add_argument("--deadline", type=float, default=float("inf"), help="Unix time to be done by")
    pairer.add_argument("--reference", type=Path, required=True)
    pairer.add_argument("--other", type=Path, required=True)
    pairer.add_argument("--manifest", type=Path, help="hashes that `make` wrote")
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
    else:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else None
        try:
            lines = pair(read_rows(args.reference), read_rows(args.other), manifest)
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
