#!/usr/bin/env python3
"""Check a running Gaudium server with short, synthetic requests.

The enabled requests can train the selected checkpoint. Use a disposable file
for experiments. This client never changes the server's training settings.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median
import time
import urllib.error
import urllib.request

from check_serving import require, token_arrays


CODE = ("Write a compact Rust function to merge two sorted vectors of integers and add "
        "tests for duplicates and empty inputs. Return only Rust code.")
PROSE = ("Write four vivid paragraphs about discovering a sleeping city under a lake. "
         "Describe the evening, the dive and the return at dawn.")
RECORDS = ("Return a valid JSON array of ten records, with fields id (integer), status "
           "(queued), enabled (false) and amount (zero). Start the ids at 501 and increment "
           "by one. No commentary.")
IMAGE = Path(__file__).resolve().parents[2] / "gaudium/tests/data/vision/inkling2/img_200x120.png"


def illustrated(text):
    png = base64.b64encode(IMAGE.read_bytes()).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
        {"type": "text", "text": text},
    ]


def cases(image, records):
    if records:
        yield "json", RECORDS, False, "json"
        yield "json_sample", RECORDS, True, "json"
    else:
        yield "code", CODE, False, "code"
        yield "prose", PROSE, True, "prose"
    if image:
        yield "image", illustrated("Describe this image. Which colors are visible?"), False, "prose"
        yield "after_image", RECORDS if records else CODE, False, "json" if records else "code"


def retrieval(call, base, image, length):
    """Fit one synthetic prompt, including template and optional image, before generation."""
    rng = random.Random(1729)
    colors = ("red", "green", "blue")
    codes = rng.sample(range(11000, 95000), 3)
    clues = [f"The {c} vault code is {v}. Remember the {c} vault code {v}.\n"
             for c, v in zip(colors, codes)]
    names = "Evan Ella Jason Rosa Ana Rachel Paul Helen John".split()
    goods = "oranges books lemons pencils baskets boards gloves".split()
    places = ("town hall", "library", "farm", "market", "house", "store")
    lines = []
    rows, pad = length // 22, 0
    for _ in range(14):
        while len(lines) < rows:
            lines.append(f"{rng.choice(names)} delivered {rng.randrange(1, 500)} "
                         f"{rng.choice(goods)} to the {rng.choice(places)} "
                         f"on day {rng.randrange(1, 366)} of the season.\n")
        a, b, c = rows // 10, rows // 2, rows * 9 // 10
        text = ("Read the following market log. Three different vault codes were recorded "
                "separately. Ignore the picture and other entries.\n\n"
                + "".join(lines[:a]) + clues[0] + "".join(lines[a:b]) + clues[1]
                + "".join(lines[b:c]) + clues[2] + "".join(lines[c:rows]) + " y" * pad
                + "\n\nReport the three vault codes in this order: red, green, blue. "
                "Give only the three numbers separated by spaces.")
        body = dict(base, messages=[dict(role="user", content=illustrated(text) if image else text)])
        budget = call("/gaudium/count_tokens", body)
        got = budget["n_prompt_tokens"]
        if got == length:
            require(budget["fits"] and budget["max_tokens"] == base["max_tokens"],
                    "the requested context would truncate the prompt or reply")
            return body, codes
        # Estimate the row count using this server's tokenizer, then fill a short tail.
        delta = length - got
        if 0 <= pad + delta <= 240:
            pad += delta
        else:
            rows = int(rows * (length - 80) / max(1, got - pad))
            require(5 <= rows <= length // 3, "cannot fit the retrieval prompt")
            pad = 0
    raise ValueError(f"could not fit {length} tokens with this tokenizer")


def variants(on, args):
    target = ("target", dict(gaudium_method="0"))
    bypass = ("bypass", dict(gaudium_dfusion=False))
    enabled = ("enabled", on)
    if not args.retrieval or args.compare_k0:
        yield None, *target
    if not args.retrieval:
        yield None, *bypass
    yield None, *enabled
    for i in range(args.pairs):
        for variant in ((enabled, bypass) if i % 2 else (bypass, enabled)):
            yield i, *variant


def latency(name, pairs):
    """Compare requests next to one another so load and warm-up stay out."""
    for metric in ("wall", "decode"):
        off = [p["bypass"][metric] for p in pairs]
        on = [p["enabled"][metric] for p in pairs]
        deltas = [100 * (b / a - 1) for a, b in zip(off, on)]
        print(f"{name} {metric} over {len(pairs)} pairs · bypass {median(off):.2f} ms, "
              f"enabled {median(on):.2f} ms, median change {median(deltas):+.2f}% "
              f"(range {min(deltas):+.2f}% to {max(deltas):+.2f}%)")


def streamed_result(response):
    """Find the final telemetry frame, including the Responses API envelope."""
    require(response.headers.get_content_type() == "text/event-stream", "expected an event stream")
    result = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            continue
        event = json.loads(data)
        require(isinstance(event, dict) and not event.get("error")
                and event.get("type") not in ("error", "response.failed"), "stream failed")
        frame = event.get("response", event)
        if isinstance(frame, dict) and "gaudium" in frame:
            require(result is None, "multiple final token frames")
            result = frame
    require(result is not None, "missing final token frame")
    return result


def proposals(timings, name, mode, teacher_only):
    n, k = timings["draft_n"], timings["draft_n_accepted"]
    require(type(n) is int and type(k) is int and 0 <= k <= n, "invalid proposal counts")
    if mode == "target" or teacher_only:
        require(n == 0, f"{name} {mode} unexpectedly drafted tokens")
    return n, k


def compare_ids(reference, ids, name, mode):
    if ids != reference:
        first = next((i for i, pair in enumerate(zip(reference, ids))
                      if pair[0] != pair[1]), min(len(reference), len(ids)))
        raise ValueError(f"{name} {mode} diverged from target at token index {first}")


def check_buffer(start, end, args):
    """Measure new losses independently of progress or proposal acceptance."""
    before, after = start["dropped"], end["dropped"]
    require(type(before) is int and type(after) is int and 0 <= before <= after,
            "invalid or reset DFusion drop counter")
    print(f"Training queue has {end['buffer']} pending examples, {after - before} dropped during check.")
    if getattr(args, "require_no_drops", False):
        require(after == before, f"DFusion dropped {after - before} training examples")


def api_requests(limit):
    text = "Write an eight-line Rust function to print every third digit of pi."
    chat = dict(messages=[dict(role="user", content=text)], max_tokens=limit)
    prompt = "Write a short Python function.\n\ndef sum_odd(xs):\n"
    yield "/v1/chat/completions", chat
    yield "/v1/messages", chat
    yield "/v1/responses", dict(input=text, max_output_tokens=limit, store=False)
    yield "/v1/completions", dict(prompt=prompt, max_tokens=limit)
    yield "/completion", dict(prompt=prompt, n_predict=limit)


def check_apis(call, args, status, model, start):
    """Isolate each opt-out. Never change modes or source permissions."""
    def current():
        selected, state = status()
        require(model == selected, "the selected model changed during the check")
        return state

    def drained(after=None):
        deadline = time.monotonic() + args.wait_steps
        while True:
            state = current()
            if not state["buffer"] and (after is None or state["steps"] > after):
                return state
            require(time.monotonic() < deadline, "training did not advance and drain before the deadline")
            time.sleep(0.25)

    labels = {g["category"] for g in start["goals"]}
    require(labels, "missing DFusion goals")
    on = dict(gaudium_dfusion=True)
    if "code" in labels:
        on["gaudium_dfusion_category"] = "code"
    if args.wait_steps:
        require(start["source"] in ("assistant", "both") and not start["read_only"]
                and start["lock"] != "frozen"
                and set(start["modes"].split(",")) <= {"passive", "idle"},
                "progress checks need writable passive or idle training with assistant replies")
    total = 0
    for path, query in api_requests(args.max_tokens):
        body = dict(query, model=model, temperature=0, seed=182, gaudium_return_tokens=True,
                    stream=False)
        before = drained()["steps"] if args.wait_steps else None
        for fields in (dict(gaudium_dfusion_category="unknown category"), dict(gaudium_dfusion=None),
                       dict(gaudium_dfusion=False, gaudium_dfusion_category=min(labels))):
            try:
                call(path, body | fields)
            except urllib.error.HTTPError as exc:
                with exc:
                    require(exc.code == 400 and b"dfusion" in exc.read(1024).lower(),
                            f"{path} expected a DFusion error, received HTTP {exc.code}")
            else:
                raise ValueError(f"{path} accepted an invalid DFusion control")
        reference = None
        for mode, flags in (("target", dict(gaudium_method="0")),
                            ("bypass", dict(stream=True, gaudium_dfusion=False)),
                            ("enabled", dict(stream=True, **on))):
            reply = call(path, body | flags)
            detail = reply["gaudium"]
            require("gaudium_dfusion" not in str(detail.get("ignored", [])),
                    f"{path} ignored DFusion controls")
            ids = detail["tokens"]
            require(isinstance(ids, list) and 0 < len(ids) <= args.max_tokens
                    and all(type(i) is int and i >= 0 for i in ids), f"{path} invalid token IDs")
            n, _ = proposals(reply["timings"], path, mode, start["teacher_only"])
            if mode == "target":
                reference = ids
            else:
                compare_ids(reference, ids, path, mode)
            if mode == "enabled":
                total += n
            elif args.wait_steps:
                state = current()
                require(state["steps"] == before and state["buffer"] == 0,
                        f"{path} {mode} unexpectedly contributed training examples")
        progress = ""
        if args.wait_steps:
            progress = f", steps {before} -> {drained(before)['steps']}"
        print(f"{path} matched {len(reference)} tokens, rejected invalid controls{progress}", flush=True)
    if args.require_proposals:
        require(total > 0, "enabled requests made no proposals")
    check_buffer(start, current(), args)


def check_clients(call, args, status, model, start):
    """Run the same clients three times, reversing opt-ins after the first mixed group."""
    require(start["teacher_only"], "--clients needs a parallel Direct teacher")
    if args.wait_steps:
        require(start["source"] == "assistant" and not start["buffer"]
                and start["phase"] == "learning"
                and set(start["modes"].split(",")) <= {"passive", "idle"},
                "use an empty queue and an assistant-only passive or idle teacher")
    categories = {g["category"]: g["trained"] for g in start["goals"]}
    labelled = {"code", "prose"} <= categories.keys()
    expected = start["steps"]

    def category(i):
        return "prose" if i % 2 else "code"

    def request(i, group):
        text = (f"Write a Python function to multiply even values in a list by {11 + i}."
                if i % 2 == 0 else f"Write a story about a traveler who visits {11 + i} islands.")
        body = dict(model=model, messages=[dict(role="user", content=text)], stream=False,
                    seed=8120 + i, temperature=0, max_tokens=args.max_tokens, gaudium_return_tokens=True)
        if args.effort:
            body["reasoning_effort"] = args.effort
        else:
            body["chat_template_kwargs"] = dict(enable_thinking=False)
        if i % 4 in (1, 2):
            body.update(temperature=0.65, top_p=0.92, min_p=0.07, top_k=30)
        if group is None:
            body["gaudium_method"] = "0"
        else:
            body["gaudium_dfusion"] = i % 2 == group
            if body["gaudium_dfusion"] and labelled:
                body["gaudium_dfusion_category"] = category(i)
        reply = call("/v1/chat/completions", body)
        ids, = token_arrays(reply)
        require(1 < len(ids) <= args.max_tokens, "need at least two reply tokens per client")
        proposals(reply["timings"], f"client {i}", "teacher", True)
        return ids

    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        for group in (None, 0, 1):
            jobs = [pool.submit(request, i, group) for i in range(args.clients)]
            replies = [job.result() for job in jobs]
            if group is None:
                reference = replies
            else:
                for i, ids in enumerate(replies):
                    compare_ids(reference[i], ids, f"client {i}", "mixed")
                    if i % 2 == group:
                        # Every independent reply starts with its own anchor.
                        expected += len(ids) - 1
                        if labelled:
                            categories[category(i)] += len(ids) - 1
            deadline = time.monotonic() + args.wait_steps
            while True:
                selected, state = status()
                require(selected == model, "the selected model changed during the check")
                if not args.wait_steps:
                    break
                require(state["dropped"] == start["dropped"], "teacher dropped training examples")
                require(state["steps"] + state["buffer"] <= expected,
                        "teacher collected more than the opted-in replies")
                if state["steps"] == expected:
                    if labelled:
                        counts = {g["category"]: g["trained"] for g in state["goals"]}
                        require(counts == categories, "teacher attributed examples to the wrong category")
                    break
                require(time.monotonic() < deadline,
                        f"expected {expected} teacher steps, got {state['steps']}")
                time.sleep(0.25)
            name = "target" if group is None else f"mixed group {group + 1}"
            print(f"{name} · {args.clients} clients · {sum(map(len, replies))} tokens · "
                  f"{state['steps']} steps", flush=True)
    check_buffer(start, state, args)
    print("All client token IDs matched their target controls.")


def check(call, args):
    def status():
        data = call("/gaudium/dfusion")
        require(data.get("enabled"), "DFusion is disabled")
        state = data["state"]
        require(not state["error"], f"training failed: {state['error']}")
        return data["model"], state

    model, start = status()
    if args.model:
        require(args.model == model, f"requested {args.model}, DFusion belongs to {model}")
    labels = {g["category"] for g in start["goals"]}
    print(f"{model} backend={start['backend']} teacher_only={start['teacher_only']} "
          f"steps={start['steps']} active_rank={start['active_rank']}", flush=True)
    if getattr(args, "apis", False):
        return check_apis(call, args, status, model, start)
    if getattr(args, "clients", None) is not None:
        return check_clients(call, args, status, model, start)
    total = 0
    tasks = ([("retrieval", "", False, "retrieval")] if args.retrieval
             else cases(args.image, args.records))
    for name, content, sample, label in tasks:
        body = dict(model=model, messages=[dict(role="user", content=content)], stream=False,
                    max_tokens=args.max_tokens, gaudium_return_tokens=True, seed=91234,
                    temperature=0.6 if sample else 0)
        if args.effort:
            body.update(reasoning_effort=args.effort)
        else:
            body.update(chat_template_kwargs=dict(enable_thinking=False))
        if sample:
            body.update(top_p=0.92, min_p=0.07, top_k=30)
        on = dict(gaudium_dfusion=True)
        if label in labels:
            on["gaudium_dfusion_category"] = label
        if args.retrieval:
            body, codes = retrieval(call, body, args.image, args.retrieval)
            print(f"Prompt fits {args.retrieval:,} tokens. Checking codes at 10%, 50% and 90%.",
                  flush=True)
        reference = None
        pairs = []
        for index, mode, flags in variants(on, args):
            then = time.monotonic()
            reply = call("/v1/chat/completions", body | flags)
            elapsed = time.monotonic() - then
            ids, = token_arrays(reply)
            require(len(ids) <= args.max_tokens, "reply exceeds the requested limit")
            t = reply["timings"]
            n, k = proposals(t, name, mode, start["teacher_only"])
            if mode == "enabled":
                total += n
            if reference is None:
                reference = ids
            else:
                compare_ids(reference, ids, name, mode)
            if index is not None:
                require(t["cache_n"] == 0, "cached prefix detected. Use --prefix-cache 0")
                ms = t["predicted_ms"]
                require(math.isfinite(ms) and ms > 0 and elapsed > 0, "missing decode or wall time")
                if index == len(pairs):
                    pairs.append({})
                pairs[index][mode] = dict(wall=elapsed * 1000, decode=ms)
                continue
            text = reply["choices"][0]["message"].get("content") or ""
            print(f"{name:12} {mode:7} {len(ids):4} tokens {len(text):4} visible chars "
                  f"{k:4}/{n:<4} accepted {elapsed * 1000:8.1f} ms", flush=True)
            if args.retrieval:
                require(reply["usage"]["prompt_tokens"] == args.retrieval,
                        "server used a different prompt length")
                require(not t["cache_n"], "cached prefix detected. Use --prefix-cache 0")
                require(re.findall(r"\b\d{5}\b", text) == list(map(str, codes)),
                        f"{mode} failed to return the three codes in order")
        if pairs:
            latency(name, pairs)

    if args.require_proposals:
        require(total > 0, "enabled requests made no proposals")
    deadline = time.monotonic() + args.wait_steps
    while True:
        selected, end = status()
        require(selected == model, "the selected model changed during the check")
        if args.wait_steps == 0 or end["steps"] > start["steps"]:
            break
        require(time.monotonic() < deadline, "no training progress before the deadline")
        time.sleep(0.5)
    check_buffer(start, end, args)
    result = "Retrieval passed." if args.retrieval else "Token IDs matched."
    if args.retrieval and args.compare_k0:
        result += " Token IDs matched."
    print(f"{result} Steps {start['steps']} -> {end['steps']}, "
          f"trials={end['trials']} active_rank={end['active_rank']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="server URL without /v1")
    parser.add_argument("--model", help="require this DFusion model ID")
    parser.add_argument("--api-key-env", help="environment variable holding the API key")
    parser.add_argument("--image", action="store_true", help="check the bundled PNG, then text again")
    parser.add_argument("--records", action="store_true",
                        help="try the JSON practice schema with a new starting ID, greedy and sampled")
    parser.add_argument("--effort", help="explicit reasoning effort, e.g. low for Muse Glimmer")
    parser.add_argument("--max-tokens", type=int, default=64)
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--apis", action="store_true",
                       help="check streaming opt-in, opt-out and invalid controls on all generation APIs")
    tests.add_argument("--clients", type=int, metavar="N",
                       help="mix N opt-ins and opt-outs on a parallel teacher and compare with K=0")
    tests.add_argument("--pairs", type=int, default=0, metavar="N",
                       help="time N uncached bypass/enabled pairs per case after warm-up")
    tests.add_argument("--retrieval", type=int, metavar="N",
                       help="instead check three codes in one uncached N-token prompt")
    parser.add_argument("--compare-k0", action="store_true",
                        help="also compare the retrieval reply with a target-only generation")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per request")
    parser.add_argument("--wait-steps", type=float, default=0,
                        help="require training progress within this many seconds, per endpoint for --apis")
    parser.add_argument("--require-proposals", action="store_true")
    parser.add_argument("--require-no-drops", action="store_true",
                        help="fail if the server drops training examples during the check")
    args = parser.parse_args()
    if args.apis and (args.image or args.records or args.effort):
        parser.error("--apis uses short text requests with each API's default template")
    if args.clients is not None:
        if not 2 <= args.clients <= 64 or args.max_tokens < 2:
            parser.error("--clients needs 2 to 64 clients and at least two output tokens")
        if args.image or args.records or args.require_proposals:
            parser.error("--clients uses a text-only K=0 teacher with code and prose requests")
    if args.pairs < 0:
        parser.error("use a nonnegative number of pairs")
    if args.records and args.retrieval:
        parser.error("choose one of --records and --retrieval")
    if args.retrieval is not None and not 1024 <= args.retrieval <= 1_048_576:
        parser.error("retrieval length must be between 1,024 and 1,048,576 tokens")
    if args.compare_k0 and not args.retrieval:
        parser.error("the short checks already compare K=0. Use --compare-k0 with --retrieval")
    if (not math.isfinite(args.timeout) or not math.isfinite(args.wait_steps)
            or args.timeout <= 0 or args.wait_steps < 0 or args.max_tokens <= 0):
        parser.error("use positive timeout and token counts and a nonnegative wait")
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            parser.error("the API key environment variable is empty")

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(args.base.rstrip("/") + path, data=data, headers=headers)
        if args.api_key_env:
            req.add_unredirected_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            if body and body.get("stream"):
                return streamed_result(response)
            return json.load(response)

    try:
        check(call, args)
    except urllib.error.HTTPError as exc:
        parser.error(f"{exc} {exc.read(512).decode(errors='replace')}")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
