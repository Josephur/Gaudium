#!/usr/bin/env python3
"""Prepare Qwen4 prompt-lookup inputs or check saved BF16 Direct greedy CLI logs."""
import argparse
import json
from pathlib import Path
import re
import shlex
import statistics
import sys

from screen import EOS, compact, digest, host, quality, require, save, valid

LIMIT, CAP = 4096 - 128, 320
MODES = {
    "k0": "K=0 BF16 Direct-SCAL greedy",
    "draft": "dflash2 K=1,3,7 BF16 Direct-SCAL greedy",
    "lookup": "dflash2+lookup K=1,3,7 BF16 Direct-SCAL greedy",
}
CORE = ("ledger", "passage", "edit", "forks", "series")
NAMES = ("warm", *CORE, "edge")
SYSTEM = ("Return only the requested answer. Do not explain, add a title, or wrap it in quotes "
          "or a code block. Preserve every requested line, space, letter, digit and punctuation mark.")


def lines(prefix, text):
    return f"{prefix} Omit the BEGIN and END markers.\nBEGIN\n{text}\nEND"


def ingredients():
    ports = "Alder Bluff Cedar Drift Elm Frost Glen Hazel Iris Jetty Kite Lime Maple North Opal Pine Quartz Ridge".split()
    ledger = "\n".join(f"{n:02d}|{port}|{107 + (n*43)%801}|{['red','gold','blue'][n%3]}"
                       for n, port in enumerate(ports, 1))
    passage = (
        "On Tuesday the tide uncovered a brass bell beside the landing. Elise turned it over "
        "with the toe of her boot. Inside, under a layer of salt and two small stones, a folded "
        "ticket still carried the number of the last train to Merewick. She wrote the number "
        "in her field book and put the ticket back where she had found it.\n\n"
        "At noon she took the bell to the station. The clerk held it by the rim and tapped it "
        "with a pencil. No sound came out. He handed Elise a roll of cotton thread, a wooden "
        "button and the address of a woman who repaired clocks above the bakery.\n\n"
        "The clock maker asked for a glass of water. She lowered the bell until only its "
        "handle remained dry. A thin copper pin rose from a slot near the handle. She tied "
        "the button to the pin and raised the bell over the table. This time a single clear "
        "note reached the street, and every pigeon on the roof lifted one wing."
    )
    code = "\n".join(f'    "{port.lower()}": ({100+n}, {17*n+3}, "open"),'
                     for n, port in enumerate(ports[:13], 1))
    code = "routes = {\n" + code + "\n}"
    edit = code.replace('"cedar": (103, 54, "open")', '"cedar": (103, 54, "closed")')
    edit = edit.replace('"kite": (111, 190, "open")', '"kite": (111, 901, "open")')
    require(edit.count("closed") == 1 and "901" in edit, "edit anchors changed")
    forks = "\n".join(f"{i:02d} When the tower bell rings twice, carry the blue folder to {port}."
                      for i, port in enumerate(ports[:13], 1))
    edge = "\n".join(["Alder 814 red, bay 3", "Birch 521 blue, bay 1",
                      "Cedar 708 green, bay 7", "Drift 402 white, bay 4"])
    warm = "A warm window overlooks the wharf. Three boats are tied to the rail."
    return {
        "warm": (lines("Copy this passage exactly.", warm), warm),
        "ledger": (lines("Reproduce this entire ledger verbatim, one record per line.", ledger), ledger),
        "passage": (lines("Copy all three paragraphs exactly, including the blank lines.", passage), passage),
        "edit": (lines("Return the complete Python assignment below with exactly two edits. "
                       'In the "cedar" row change "open" to "closed". In the "kite" row '
                       "change 190 to 901. Keep every other character unchanged.", code), edit),
        "forks": (lines("Copy this list of instructions exactly. Keep the different destination "
                        "at the end of each numbered line.", forks), forks),
        "series": ("Return a JSON array containing every integer from 120 through 164 inclusive "
                   "in ascending order. Use a comma and one space between entries. Output the array only.",
                   json.dumps(list(range(120, 165)))),
        "edge": (lines("Copy only the four lines in the final block exactly.", edge), edge),
    }


def messages(user):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]


def edge_prompt(tok, request, expected):
    # Leave one EOS position and three spare positions at the served limit.
    n = LIMIT - len(expected) - 1 - 3
    rows = [f"Archive row {i}: cable {1000+i*29}, reel {1+i%7}.\n" for i in range(256)]
    first = "The following inventory is background only. Do not copy the archive.\n"

    def build(count, tail=0):
        return first + "".join(rows[:count]) + "End of inventory." + " detail" * tail + "\n\n" + request

    def length(text):
        return len(tok("chat", messages=messages(text)))

    lo, hi = 0, len(rows)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if length(build(mid)) <= n:
            lo = mid
        else:
            hi = mid
    delta = n - length(build(lo))
    require(0 <= delta < 32, f"unexpected padding {delta}")
    user = build(lo, delta)
    require(length(user) == n, "edge prompt alignment failed")
    return user


def fixtures(tok):
    for name, (user, target) in ingredients().items():
        expected = tok("raw", text=target)
        if name == "edge":
            user = edge_prompt(tok, user, expected)
        chat = messages(user)
        ids = tok("chat", messages=chat)
        reserve = min(CAP, LIMIT - len(ids))
        require(valid(ids) and valid(expected) and not set(expected).intersection(EOS), "bad fixture IDs")
        require(tok("decode", ids=ids[-2:]) == "<think></think>", "thinking must be disabled")
        require(tok("decode", ids=expected) == target, f"{name} target round-trip failed")
        require(len(expected) + 1 <= reserve, f"{name}: need {len(expected)+1} reply tokens, have {reserve}")
        data = dict(messages=chat, target=target, prompt_tokens=len(ids), reserve=reserve,
                    ids_sha256=digest(compact(ids)), target_tokens=len(expected),
                    target_ids_sha256=digest(compact(expected)))
        yield name, data, ids


def goal(name, target, observed):
    if name == "series":
        try:
            a = json.loads(observed)
        except ValueError:
            return False
        return (type(a) is list and all(type(x) is int for x in a) and a == json.loads(target))
    return observed in (target, target + "\n")


def difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


# The first generated token is charged to prefill. Each later K=0 token
# costs a launch, or a speculative launch plus its accepted draft prefix.
REQUEST = re.compile(r"\[gaudium\] request (\d+): prompt_tokens=(\d+) sampling: greedy")
TIME = re.compile(r"\[gaudium\] prefill: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| "
                  r"decode: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s, ([\d.]+) ms/step\) \| eos=(true|false)")
METHOD = re.compile(r"\[gaudium\] method: (.*?) \| launches: (\d+) \| tokens/launch: ([\d.]+) "
                    r"\| ms/launch: ([\d.]+)(?: \| drafts accepted: (\d+)/(\d+) \(([\d.]+)%\)"
                    r"(?: \| accept/pos: ([\d. ]+))?)?")


def schedule(layout):
    """Return the exact request order, with adjacent AB and BA pairs."""
    if layout in MODES:
        return [(name, layout) for name in NAMES]
    require(layout in ("initial", "revised"), "unknown paired schedule")
    revised = layout == "revised"
    names = ["warm"] * (2 if revised else 1)
    block = (*CORE, "edge", "series") if revised else CORE
    for i in range(4):
        names.extend(block[::-1] if i % 2 else block)
    if not revised:
        names.append("edge")
    arms = ("draft", "lookup")
    return [(name, arm) for i, name in enumerate(names) for arm in (arms[::-1] if i % 2 else arms)]


def prepare(tok, out):
    out.mkdir()
    cases = {}
    for name, data, ids in fixtures(tok):
        cases[name] = data
        quality.write_ids(out / f"{name}.ids", ids)
    save(out / "manifest.json", dict(max_new=CAP, served=LIMIT, cases=cases))
    save(out / "lookup.order", "\n".join(NAMES) + "\n")
    for layout in ("initial", "revised"):
        save(out / f"{layout}.tsv", "".join(f"{name}\t{arm}\n" for name, arm in schedule(layout)))


def provenance(log, speculative):
    """Check optional command echoes, retaining no paths in the report."""
    require("teacher-forced" not in log and "--force-tokens" not in log, "forced generation")
    statuses = [line.strip() for line in log.splitlines() if line.lstrip().startswith("Exit status:")]
    require(not statuses or statuses == ["Exit status: 0"], "failed or repeated CLI exit")
    commands = [line.strip() for line in log.splitlines() if line.lstrip().startswith("--generate ")]
    if not commands:
        return None
    require(len(commands) == 1, "multiple CLI invocations")
    args = [part for arg in shlex.split(commands[0])
            for part in (arg.split("=", 1) if arg.startswith("--") else [arg])]

    def value(flag):
        i = args.index(flag) + 1 if flag in args else len(args)
        require(args.count(flag) == 1 and i < len(args) and not args[i].startswith("--"),
                f"missing or ambiguous {flag}")
        return args[i]

    for flag, expected in (("--precision", "bf16"), ("--max-ctx", "4096"), ("--max-new", str(CAP))):
        require(value(flag) == expected, f"unexpected {flag}")
    require(float(value("--temperature")) == 0, "expected greedy")
    incompatible = {"--draft-k", "--no-eos", "--compare-k0", "--prefix-cache", "--lm-head"}
    require(not incompatible.intersection(args), "incompatible generation controls")
    require(args.count("--spec") == args.count("--draft-model") == int(speculative),
            "incorrect speculation controls")
    if speculative:
        require(value("--spec") == "dflash2", "expected DFlash2")
    return (value("--model"), value("--kernels"), value("--draft-model") if speculative else None)


def records(log):
    prompts, rows, current = [], [], {}
    for line in log.splitlines():
        line = line.strip()
        if line.startswith("PROMPT_IDS:"):
            require(not rows and not current, "late prompt ID list")
            prompts.append(json.loads(line.partition(":")[2]))
        elif line.startswith("[gaudium] request "):
            m = REQUEST.fullmatch(line)
            require(not current and m and int(m[1]) == len(rows), "unexpected request index or sampling")
            current["n_prompt"] = int(m[2])
        elif line.startswith("TOKENS:"):
            require(set(current) == {"n_prompt"}, "out of order or duplicate TOKENS")
            current["ids"] = json.loads(line.partition(":")[2])
        elif line.startswith("[gaudium] prefill:"):
            m = TIME.fullmatch(line)
            require(m and set(current) == {"n_prompt", "ids"}, "bad prefill record")
            require(int(m[1]) == current["n_prompt"], "prompt count changed")
            current.update(prefill_ms=float(m[2]), prefill_tps=float(m[3]), decode_n=int(m[4]),
                           decode_ms=float(m[5]), decode_tps=float(m[6]), ms_step=float(m[7]),
                           eos=m[8] == "true")
        elif line.startswith("[gaudium] method:"):
            m = METHOD.fullmatch(line)
            require(m and "decode_ms" in current, "bad method record")
            require(float(m[4]) == current["ms_step"], "inconsistent ms/launch")
            current.update(method=m[1], steps=int(m[2]), tokens_per_step=float(m[3]),
                           accepted=int(m[5] or 0), drafted=int(m[6] or 0))
            if m[7]:
                require(current["drafted"] > 0 and
                        abs(float(m[7]) - 100*current["accepted"]/current["drafted"]) <= .051,
                        "inconsistent draft acceptance rate")
            if m[8]:
                require(all(0 <= float(x) <= 1 for x in m[8].split()), "invalid positional acceptance")
            rows.append(current)
            current = {}
    require(not current and len(rows) == len(prompts) > 0, "missing prompt or incomplete request")
    return list(zip(prompts, rows))


def validate(mode, meta, prompt, r):
    require(valid(prompt) and prompt == meta["input"] and len(prompt) == r["n_prompt"],
            "prompt IDs differ from regenerated input")
    ids = r["ids"]
    require(valid(ids) and len(ids) <= meta["reserve"], "empty, invalid or overlong output")
    require(r["method"] == MODES[mode], f"expected {MODES[mode]}")
    emitted, steps, accepted, drafted = r["decode_n"], r["steps"], r["accepted"], r["drafted"]
    require(steps > 0 and emitted == len(ids)-1 == steps+accepted and 0 <= accepted <= drafted <= 7*steps,
            "inconsistent launch and acceptance accounting")
    require((mode == "k0") == (drafted == 0), "unexpected speculation or K=0 fallback")
    require(min(r["prefill_ms"], r["decode_ms"], r["prefill_tps"], r["decode_tps"]) > 0,
            "invalid time or throughput")
    # The CLI rounds ms and prefill rates to tenths, decode rates and ms/step to hundredths.
    require(abs(r["prefill_ms"]*r["prefill_tps"] - 1000*len(prompt)) <=
            .051*(r["prefill_ms"]+r["prefill_tps"]) + .01, "prefill clock and rate disagree")
    require(abs(r["decode_ms"]*r["decode_tps"] - 1000*emitted) <=
            .051*r["decode_tps"] + .0051*r["decode_ms"] + .01, "decode clock and rate disagree")
    require(abs(r["tokens_per_step"] - emitted/steps) <= .00051, "invalid tokens/launch")
    require(abs(r["ms_step"] - r["decode_ms"]/steps) <= .0051 + .051/steps, "invalid ms/step")


def grade(tok, name, meta, row, reference):
    ids = row["ids"]
    end = next((i for i, t in enumerate(ids) if t in EOS), len(ids))
    answer = ids[:end]
    observed = tok("decode", ids=answer) if answer else ""
    stop_ok = row["eos"] and end == len(ids)-1
    diff = difference(reference["ids"], ids)
    row.update(output_tokens=len(ids), token_sha256=digest(compact(ids)), stop_ok=stop_ok,
               stop_id=ids[end] if end < len(ids) else None,
               goal_ok=goal(name, meta["target"], observed), verbatim=observed == meta["target"],
               target_ids_equal=digest(compact(answer)) == meta["target_ids_sha256"],
               first_difference=diff, token_exact=diff is None, eos_exact=row["eos"] == reference["eos"])


def total(rows):
    def count(key):
        return sum(r[key] for r in rows)

    n, prompt = count("output_tokens"), count("n_prompt")
    steps, acc, drafts = count("steps"), count("accepted"), count("drafted")
    ms, pre, decoded = count("decode_ms"), count("prefill_ms"), count("decode_n")
    return dict(requests=len(rows), prompt_tokens=prompt, output_tokens=n, decode_tokens=decoded,
                steps=steps, accepted=acc, drafted=drafts, acceptance=acc/drafts if drafts else None,
                al=decoded/steps, accepted_per_step=acc/steps, ms_step=ms/steps,
                ttft_ms_mean=pre/len(rows), prefill_ms=pre, prefill_tps=1000*prompt/pre,
                decode_ms=ms, decode_tps=1000*decoded/ms, engine_e2e_tps=1000*n/(pre+ms))


def summarize(rows, scope):
    def arm(mode):
        return [r for r in rows if r["mode"] == mode and r["name"] in scope]

    def e2e(row):
        return row["prefill_ms"] + row["decode_ms"]

    draft, lookup = arm("draft"), arm("lookup")
    pairs = list(zip(draft, lookup, strict=True))
    require(all(a["name"] == b["name"] for a, b in pairs), "unmatched prompts")
    ratios = [a["decode_ms"]/b["decode_ms"] for a, b in pairs]
    wall = [e2e(a)/e2e(b) for a, b in pairs]
    return dict(latency_ratios=ratios, e2e_ratios=wall, wins=sum(x > 1 for x in ratios),
                paired_median=statistics.median(ratios), e2e_median=statistics.median(wall),
                k0=total(arm("k0")), draft=total(draft), lookup=total(lookup))


def compare(tok, logs):
    separate = set(logs) == set(MODES)
    require(separate or set(logs) == {"k0", "paired"}, "expected K=0 and both speculative arms")
    commands = {mode: provenance(log, mode != "k0") for mode, log in logs.items()}
    if any(commands.values()):
        require(all(commands.values()), "incomplete CLI command evidence")
        require(len({cmd[:2] for cmd in commands.values()}) == 1, "different model or kernel arguments")
        require(not separate or commands["draft"] == commands["lookup"], "different draft arguments")

    cases = {name: dict(meta, input=ids) for name, meta, ids in fixtures(tok)}
    rows, controls = [], {}
    layout = "separate"
    for source in (("k0", "draft", "lookup") if separate else ("k0", "paired")):
        parsed = records(logs[source])
        if source == "paired":
            layout = "initial" if len(parsed) == len(schedule("initial")) else "revised"
        plan = schedule(layout if source == "paired" else source)
        require(len(plan) == len(parsed), f"{source}: unexpected number of requests")
        for i, ((name, mode), (prompt, row)) in enumerate(zip(plan, parsed)):
            try:
                validate(mode, cases[name], prompt, row)
                row.update(index=i, mode=mode, name=name)
                if mode == "k0":
                    controls[name] = row
                grade(tok, name, cases[name], row, controls[name])
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{source}/{name} request {i}: {exc}") from exc

    exact = all(r["token_exact"] and r["eos_exact"] and r["stop_ok"] for r in rows)
    goals = all(r["goal_ok"] for r in rows)
    scopes = dict(copy_edit=CORE[:-1], noncopy=("series",), edge=("edge",), core=CORE)
    summary = {key: summarize(rows, scope) for key, scope in scopes.items()} if exact and goals else {}
    for row in rows:
        del row["ids"]
    return dict(passed=exact and goals, lossless=exact, all_goals_met=goals, layout=layout,
                command_echoes_checked=bool(commands["k0"]), summary=summary, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="write seven prompts and request orders")
    grade_logs = sub.add_parser("compare", help="score separate or alternating saved logs")
    for cmd in (prep, grade_logs):
        cmd.add_argument("--host", type=Path, required=True, help="compiled host.rs helper")
        cmd.add_argument("--model", type=Path, required=True, help="Qwen4 tokenizer directory")
    prep.add_argument("--out", type=Path, required=True, help="new directory")
    grade_logs.add_argument("--k0", type=Path, required=True, help="K=0 control log")
    group = grade_logs.add_mutually_exclusive_group(required=True)
    group.add_argument("--draft", type=Path, help="DFlash2 log")
    group.add_argument("--paired", type=Path, help="single alternating DFlash2 and lookup log")
    grade_logs.add_argument("--lookup", type=Path, help="lookup log, required with --draft")
    args = parser.parse_args()
    if args.command == "compare" and bool(args.draft) != bool(args.lookup):
        parser.error("use --draft and --lookup together")
    try:
        with host(args.host, args.model) as tok:
            if args.command == "prepare":
                prepare(tok, args.out)
                return 0
            paths = {name: getattr(args, name) for name in (*MODES, "paired")}
            report = compare(tok, {name: p.read_text(encoding="utf-8") for name, p in paths.items() if p})
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(not report["passed"])
    except (ValueError, OSError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
