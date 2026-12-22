#!/usr/bin/env python3
"""Prepare exact Qwen4 prompts or score saved greedy outputs without inference."""
import argparse
import contextlib
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import tasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality
from check_direct import PROMPT, REQUEST, require, sequences

LENGTHS = (3944, 4064, 8192, 32768, 131072, 262144, 1048544)
DEPTHS = (10, 50, 90)
EOS = (248044, 248046)


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, data):
    if not isinstance(data, str):
        data = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(data)


@contextlib.contextmanager
def host(binary, model):
    with subprocess.Popen([binary.resolve(), model], text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        def call(op, **kw):
            child.stdin.write(compact({"op": op, **kw}) + "\n")
            child.stdin.flush()
            line = child.stdout.readline()
            require(line, f"Qwen4 host failed during {op}")
            return json.loads(line)
        yield call
        child.stdin.close()
        require(child.wait() == 0, "Qwen4 host exited unsuccessfully")


def valid(ids):
    return isinstance(ids, list) and bool(ids) and all(type(i) is int and 0 <= i < 248320 for i in ids)


def needle(tok, n, depth):
    seed = n * 100 + depth
    rng = random.Random(seed)
    key = str(rng.randint(10000, 99999))
    if key == "77777":
        key = "73777"  # The archive tag may contain five sevens.
    head = (f"Record {chr(65 + depth // 10)}-{n // 512}. "
            "Below is a long record of a market town. Somewhere in it is a passkey.\n\n")
    body = "".join(quality.haystack_sentence(rng) + "\n" for _ in range(n // 16 + 4))
    result = tok("needle", tokens=n, depth=depth, key=key, head=head, body=body)
    user, ids, at = result["user"], result["ids"], result["key_at"]
    require(len(ids) == n and user.count(key) == 2, "bad length or ambiguous passkey")
    require(ids == tok("chat", messages=[dict(role="user", content=user)]), "chat re-encoding differs")
    meta = dict(id=f"niah-{n}-{depth}", seed=seed, target_positions=1048576 if n == 1048544 else n,
                requested_fraction=depth / 100, prompt_tokens=n, max_new=32,
                min_configured_ctx=((n + 32 + 4095) // 4096) * 4096, key=key, first_key_token=at,
                actual_fraction=round(at / n, 7), records=result["records"])
    return meta, ids, user


def prepare(tok, out, lengths):
    """Match quality.py's document order and 16-token prefix. Keep each NIAH depth independent."""
    out.mkdir(parents=True, exist_ok=False)
    doc = []
    for name in ("prose.txt", "code.rs"):
        text = (Path(quality.DATA) / name).read_text(encoding="utf-8") + "\n\n"
        doc.extend(tok("raw", text=text)[:1024])
    quality.write_ids(out / "texts.prefix.ids", doc[:quality.PREFIX_TOKENS])
    quality.write_ids(out / "texts.rest.ids", doc[quality.PREFIX_TOKENS:])
    v2 = out / "v2"
    v2.mkdir()
    meta, rows = [], []
    for tag in tasks.CASES:
        req = tasks.request(tag)
        ids = tok("chat", messages=req["messages"], tools=req.get("tools", []))
        require(valid(ids) and len(ids) + tasks.RESERVE <= 4096, f"bad prompt for {tag}")
        row = compact(dict(id=tag, prompt_ids=ids, max_new=tasks.RESERVE)) + "\n"
        rows.append(row)
        meta.append(dict(id=tag, prompt_tokens=len(ids), max_new=tasks.RESERVE,
                         ids_sha256=digest(compact(ids)), row_sha256=digest(row),
                         request_sha256=digest(compact(req))))
        quality.write_ids(v2 / f"{tag}.ids", ids)
        save(v2 / f"{tag}.request.json", req)
    save(v2 / "tasks.meta.json", meta)
    save(v2 / "tasks.jsonl", "".join(rows))
    save(v2 / "tasks.order", "\n".join(tasks.CASES) + "\n")
    for n in lengths:
        meta, rows = [], []
        for depth in DEPTHS:
            record, ids, user = needle(tok, n, depth)
            tag = record["id"]
            require(valid(ids), f"bad prompt for {tag}")
            row = compact(dict(id=tag, prompt_ids=ids, max_new=32)) + "\n"
            record.update(ids_sha256=digest(compact(ids)), input_sha256=digest(row), text_sha256=digest(user))
            rows.append(row)
            meta.append(record)
            save(out / f"{tag}.jsonl", row)
            save(out / f"{tag}.txt", user)
            if n <= 4096:
                quality.write_ids(out / f"{tag}.ids", ids)
        save(out / f"niah-{n}.jsonl", "".join(rows))
        save(out / f"niah-{n}.meta.json", meta)
        print(f"{n} input tokens, 3 depths, 32 reply tokens", flush=True)


def expected(tok, args):
    """Recreate the prompt IDs independently of the candidate and any archived manifest."""
    if args.command == "tasks":
        for tag in tasks.CASES:
            req = tasks.request(tag)
            ids = tok("chat", messages=req["messages"], tools=req.get("tools", []))
            yield dict(id=tag, prompt_ids=ids, max_new=tasks.RESERVE), req
    else:
        for d in (args.depth,) if args.depth else DEPTHS:
            meta, ids, _ = needle(tok, args.length, d)
            yield dict(id=meta["id"], prompt_ids=ids, max_new=args.reserve), meta


def replies(path, requests, batch):
    text = path.read_text(encoding="utf-8")
    if not batch:
        require("Direct-SCAL" in text, "missing Direct CLI marker")
        require("teacher-forced" not in text and "--force-tokens" not in text, "teacher-forced output")
        require(re.findall(r"^\s*Exit status: (\d+)\s*$", text, re.M) in ([], ["0"]), "failed CLI run")
        limits = set(re.findall(r"(?:^|\s)--max-new\s+(\d+)(?=\s|$)", text))
        require(not limits or limits == {str(requests[0]["max_new"])}, "different reply reserve")
        prompts = sequences(text, len(requests), PROMPT)
        require(prompts == [r["prompt_ids"] for r in requests], "prompt ID mismatch")
        require(REQUEST.findall(text) == [(str(len(ids)), "greedy") for ids in prompts], "expected greedy requests")
        return {r["id"]: (ids, None) for r, ids in zip(requests, sequences(text, len(requests)))}
    by_id = {r["id"]: len(r["prompt_ids"]) for r in requests}
    found = {}
    for line in text.splitlines():
        row = tasks.read_json(line)
        tag = row["id"]
        require(tag in by_id and tag not in found, "unexpected or duplicate response")
        require(type(row["prompt_tokens"]) is int and row["prompt_tokens"] == by_id[tag], "wrong prompt length")
        require(type(row["stopped_by_eos"]) is bool, "missing or malformed EOS flag")
        found[tag] = row["generated_ids"], row["stopped_by_eos"]
    require(found.keys() == by_id.keys(), "missing responses")
    return found


def retrieval(text, key):
    """Accept one matched Markdown wrapper. Additional prose or numbers never count."""
    bare = text == key
    wrapped = any(text == marker + key + marker for marker in ("*", "**", "_", "__", "`"))
    return dict(answer=text, expected=key, bare=bare, wrapped=wrapped, retrieved=bare or wrapped)


def score(tok, request, info, ids, stopped):
    limit = request["max_new"]
    require(valid(ids) and len(ids) <= limit, "empty, invalid or over-budget output")
    first = next((i for i, t in enumerate(ids) if t in EOS), None)
    require(first is not None or len(ids) == limit, "short response without EOS")
    end = len(ids) if first is None else first + 1
    stop_ok = stopped is None or stopped == (first is not None)
    result = dict(id=request["id"], prompt_tokens=len(request["prompt_ids"]), reserve=limit,
                  token_count=len(ids), generated_ids=ids, first_eos=first,
                  stop_flag_ok=stop_ok, trailing_ids_after_eos=ids[end:],
                  protocol_ok=stop_ok and first is not None and len(ids) == end)
    if "key" in info:
        text = tok("decode", ids=ids[:first])
        result.update(retrieval(text, info["key"]), first_key_token=info["first_key_token"])
    else:
        parsed = tok("parse", ids=ids[:end], tools=info.get("tools", []))
        result.update(parsed=parsed, strict=False, content=False)
        if first is None or parsed["used"] != end:
            result["reason"] = "truncated response or early parser stop"
        else:
            try:
                strict, content = tasks.answer(request["id"], parsed)
                result.update(strict=strict and result["protocol_ok"], content=content)
            except (ValueError, SyntaxError, RecursionError) as exc:
                result["reason"] = str(exc)[:200]
    return result


def outcome(rows, reference, metrics, exact=False, require_bare=False):
    """One successful task cannot compensate for another task's regression."""
    def summary(seq):
        return {key: sum(r[key] for r in seq) for key in (*metrics, "protocol_ok")}

    is_needle = "retrieved" in metrics
    report = dict(candidate=summary(rows), cases=rows)
    passed = all(r["protocol_ok"] for r in rows)
    if is_needle:
        passed &= all(r["bare" if require_bare else "retrieved"] for r in rows)
    if reference is None:
        passed &= is_needle or all(r["strict"] for r in rows)
    else:
        require([r["id"] for r in reference] == [r["id"] for r in rows], "different cases")
        require(all(r["protocol_ok"] for r in reference), "reference failed stop integrity")
        report["reference"] = summary(reference)
        report["reference_cases"] = reference
        report["regressions"] = {
            key: [a["id"] for a, b in zip(reference, rows) if a[key] and not b[key]]
            for key in metrics if key != "wrapped"
        }
        changed = [a["id"] for a, b in zip(reference, rows) if a["generated_ids"] != b["generated_ids"]]
        report["different_token_ids"] = changed
        if not is_needle:
            passed &= not any(report["regressions"].values())
        if exact:
            passed &= not changed
    report["passed"] = passed
    return report


def grade(tok, args):
    cases = list(expected(tok, args))
    requests = [r for r, _ in cases]
    if args.batch:
        with args.prompts.open(encoding="utf-8") as stream:
            for r in requests:
                row = tasks.read_json(next(stream, ""))
                require(valid(row["prompt_ids"]) and type(row["max_new"]) is int and row == r,
                        "archived batch input differs")
            require(not stream.read().strip(), "unexpected batch inputs")

    def read(path, batch):
        found = replies(path, requests, batch)
        return [score(tok, r, info, *found[r["id"]]) for r, info in cases]

    metrics = ("strict", "content") if args.command == "tasks" else ("bare", "wrapped", "retrieved")
    reference = args.reference_cli or args.reference
    batch = bool(args.batch)
    ref_batch = batch and not args.reference_cli
    result = outcome(read(args.batch or args.cli, batch), read(reference, ref_batch) if reference else None,
                     metrics, args.require_identical, getattr(args, "require_bare", False))
    result["prompt_evidence"] = "archived batch input, response ID and length" if args.batch else "CLI prompt IDs"
    if reference:
        result["reference_format"] = "batch" if ref_batch else "cli"
    result["suite"] = "tasks-v2" if args.command == "tasks" else f"niah-{args.length}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "tasks", "niah"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--host", type=Path, required=True, help="compiled host.rs helper")
        cmd.add_argument("--model", type=Path, required=True, help="Qwen4 tokenizer directory")
        if name == "prepare":
            cmd.add_argument("--out", type=Path, required=True, help="new directory")
            cmd.add_argument("--lengths", type=int, nargs="*", choices=LENGTHS, default=LENGTHS,
                             help="omit for all, pass no values for tasks and text only")
            continue
        form = cmd.add_mutually_exclusive_group(required=True)
        form.add_argument("--cli", type=Path, help="verbose greedy stderr with both token dumps")
        form.add_argument("--batch", type=Path, help="batch output JSONL")
        cmd.add_argument("--prompts", type=Path, help="archived batch input JSONL")
        reference = cmd.add_mutually_exclusive_group()
        reference.add_argument("--reference", type=Path, help="reference outputs in the same format")
        reference.add_argument("--reference-cli", type=Path, help="compare batch responses with a CLI run")
        cmd.add_argument("--require-identical", action="store_true", help="also gate on exact generated IDs")
        if name == "niah":
            cmd.add_argument("--length", type=int, choices=LENGTHS, required=True)
            cmd.add_argument("--depth", type=int, choices=DEPTHS, help="grade one fresh depth")
            cmd.add_argument("--reserve", type=int, choices=range(1, 33), default=32)
            cmd.add_argument("--require-bare", action="store_true")
    args = parser.parse_args()
    if args.command != "prepare":
        if bool(args.batch) != bool(args.prompts):
            parser.error("use --batch and --prompts together")
        if args.reference_cli and not args.batch:
            parser.error("--reference-cli needs --batch")
        if args.require_identical and not (args.reference or args.reference_cli):
            parser.error("--require-identical needs --reference or --reference-cli")
    try:
        with host(args.host, args.model) as tok:
            if args.command == "prepare":
                prepare(tok, args.out, args.lengths)
                return 0
            result = grade(tok, args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(not result["passed"])
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
