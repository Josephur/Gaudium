"""Matched greedy chat requests for precision comparisons. See docs/quality.md.

Keep the requests and raw replies so a comparison can be graded again offline.
Only offline grading runs generated code, using the bar.py sandbox. Tools are never invoked.
"""
import json
import random
import re
from pathlib import Path

import bar
import quality
import tasks


def schema(example):
    """The shape of a JSON task, without its answer values."""
    if isinstance(example, dict):
        return {"type": "object", "properties": {k: schema(v) for k, v in example.items()},
                "required": list(example), "additionalProperties": False}
    if isinstance(example, list):
        return {"type": "array", "items": schema(example[0])}
    return {"type": {str: "string", int: "integer", bool: "boolean"}[type(example)]}


def case(name, prompt, want, limit, **fields):
    return name, {
        "messages": [{"role": "user", "content": prompt}], "temperature": 0,
        "max_tokens": limit, "cache_prompt": False, "gaudium_method": "0",
        "chat_template_kwargs": {"enable_thinking": False, "current_date": quality.DAY}, **fields,
    }, want


def cases():
    """Return (case name, chat fields, grading target) in a fixed order."""
    for name, prompt, answer in [
        ("note", "The library moved its Tuesday workshop to Thursday. The Saturday reading is unchanged. "
         "Which day should I come for the workshop? Reply with the weekday alone.", "Thursday"),
        ("route", "The ferry leaves from Mill Pier but arrives at Willow Quay. My friend is meeting me "
         "when I get off. Where should she wait? Give only the place name.", "Willow Quay"),
        ("order", "Ava finished before Theo. Maya finished after Theo. Who finished second? "
         "Reply with just the name.", "Theo"),
    ]:
        yield case("reading-" + name, prompt, answer, 24)
    for name, ask, (kind, want), tools in tasks.all_tasks():
        if kind == "code":
            if name in ("code-balanced", "code-merge", "code-longest_run", "code-coins"):
                yield case(name, ask, want, 384)
            continue
        if int(name.split("-")[1]) >= {"answer": 6, "json": 3, "tool": 4}[kind]:
            continue
        if kind == "answer":
            yield case(name, ask, want, 256)
        elif kind == "json":
            fmt = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema(want)}}
            yield case(name, ask, want, 256, response_format=fmt)
        else:
            yield case(name, ask, want, 128, tools=tools, tool_choice="required", parallel_tool_calls=False)
    for i, depth in enumerate((.05, .5, .95)):
        seed = 872 + i
        key = str(random.Random(seed).randrange(1000000, 10000000))
        body = quality.needle_text(27000, depth, key, seed)
        yield case(f"retrieval-{round(100 * depth)}", quality.needle_prompt(body), key, 24)


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def equal(got, want):
    if isinstance(want, dict):
        return isinstance(got, dict) and got.keys() == want.keys() and all(equal(got[k], v) for k, v in want.items())
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(equal(a, b) for a, b in zip(got, want))
    return type(got) is type(want) and got == want


def passed(name, want, choice):
    msg = choice["message"]
    calls = msg.get("tool_calls") or []
    kind = name.split("-")[0]
    if kind == "tool":
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1 or calls[0]["type"] != "function":
            return False
        fn = calls[0]["function"]
        try:
            args = json.loads(fn["arguments"], object_pairs_hook=unique_object)
        except (TypeError, ValueError):
            return False
        if fn["name"] != want[0] or not isinstance(args, dict) or args.keys() != want[1].keys():
            return False
        types = next(t["function"]["parameters"]["properties"] for t in tasks.TOOLS if t["function"]["name"] == fn["name"])
        return all((type(args[k]) in (float, int) and args[k] == v) if types[k]["type"] == "number"
                   else equal(args[k], v) for k, v in want[1].items())
    if calls or choice["finish_reason"] != "stop":
        return False
    text = (msg.get("content") or "").strip()
    if kind == "json":
        try:
            return equal(json.loads(text, object_pairs_hook=unique_object), want)
        except ValueError:
            return False
    if kind == "math":
        answer = re.fullmatch(r"ANSWER\s*=\s*(-?\d+|-?\d{1,3}(?:,\d{3})+)", text.split("\n")[-1])
        return bool(answer) and int(answer[1].replace(",", "")) == want
    if kind == "code":
        function, checks = want
        return bar.good(("program", ("", f"f = {function}\nassert {checks}")), {"content": text})
    return text.casefold() == want.casefold()


def run(base, alias, folder, *, requests=None):
    """Save a fresh archive. By default use the full strict screen."""
    folder = Path(folder)
    folder.mkdir()
    for name, fields, _ in (cases() if requests is None else requests):
        body = dict(fields, model=alias)
        reply = bar.post_chat(base, body, timeout=180)
        (folder / (name + ".json")).write_text(json.dumps({"request": body, "reply": reply}))
        print(name, reply.get("usage"), flush=True)


def read_reply(folder, name, fields, alias):
    """Validate one archived request and its uncached greedy response."""
    record = json.loads((Path(folder) / (name + ".json")).read_text())
    reply = record["reply"]
    usage = reply["usage"]
    n = usage["prompt_tokens"]
    if (not equal(record["request"], dict(fields, model=alias)) or reply["model"] != alias
            or reply.get("gaudium", {}).get("ignored") or len(reply["choices"]) != 1
            or reply["gaudium"]["method"] != "0" or reply["gaudium"]["sampling"]["greedy"] is not True
            or reply["choices"][0]["message"]["role"] != "assistant"
            or n <= 0 or not 0 < usage["completion_tokens"] <= fields["max_tokens"]
            or usage["prompt_tokens_details"]["cached_tokens"] != 0):
        raise ValueError(f"{folder}/{name}: mismatched or incomplete request")
    return reply


def compare(alias, folders):
    """Refuse an incomplete or unmatched pair before reporting gains or losses."""
    if len(folders) < 2:
        raise ValueError("need a reference and a candidate")
    if len({Path(f).resolve() for f in folders.values()}) != len(folders):
        raise ValueError("use separate reply directories for each load")
    bar.check_sandbox()
    scores = {}
    for name, fields, want in cases():
        lengths, outcomes = set(), {}
        for mode, folder in folders.items():
            reply = read_reply(folder, name, fields, alias)
            n = reply["usage"]["prompt_tokens"]
            lengths.add(n)
            outcomes[mode] = passed(name, want, reply["choices"][0])
        if len(lengths) != 1:
            raise ValueError(f"{name}: different prompt lengths")
        scores[name] = {"prompt_tokens": lengths.pop(), "passed": outcomes}
    ref = next(iter(folders))
    result = {}
    for mode in folders:
        good = {k: v["passed"][mode] for k, v in scores.items()}
        result[mode] = {"passed": sum(good.values()), "total": len(good),
                        "lost": [k for k in scores if scores[k]["passed"][ref] and not good[k]],
                        "gained": [k for k in scores if not scores[k]["passed"][ref] and good[k]]}
    return {"reference": ref, "results": result, "cases": scores}
