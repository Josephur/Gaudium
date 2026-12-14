#!/usr/bin/env python3
"""Compare saved Gaudium HTTP replies offline. Never open a device or contact a server."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def token_arrays(reply, streamed=False):
    """The top-level array aliases choice zero when the server also returns all choices."""
    detail = reply["gaudium"]
    first = detail["tokens"]
    choices = reply["choices"]
    extra = detail.get("choices", [])
    # Gaudium finishes each streaming choice in its own frame. Only the last
    # one carries usage and the complete set of choice IDs.
    indices = list(range(len(extra) or 1))
    require(all(type(c["index"]) is int for c in choices)
            and [c["index"] for c in choices] == (indices[-1:] if streamed else indices),
            "missing or unordered choices")
    if extra:
        require(all(type(c["index"]) is int for c in extra) and [c["index"] for c in extra] == indices,
                "incomplete or unordered choice IDs")
        arrays = [c["tokens"] for c in extra]
        require(arrays[0] == first, "primary IDs differ from choice zero")
    else:
        arrays = [first]
    for ids in [first, *arrays]:
        require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids),
                "missing or invalid token IDs")
    usage = reply["usage"]
    require(all(type(usage[k]) is int and usage[k] >= 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")), "invalid usage")
    for c, ids in zip(extra, arrays):
        require(c.get("completion_tokens", len(ids)) == len(ids), "wrong per-choice token count")
    count = sum(map(len, arrays))
    require(count == usage["completion_tokens"] and count + usage["prompt_tokens"] == usage["total_tokens"],
            "completion count differs from returned IDs")
    return arrays


def add_tool(calls, fragment):
    """A function header starts a call. Further deltas append to that index."""
    i = fragment["index"]
    fn = fragment["function"]
    require(type(i) is int and 0 <= i <= len(calls) and isinstance(fn["arguments"], str),
            "invalid tool fragment")
    if i == len(calls):
        require(fragment.get("type") == "function" and isinstance(fragment.get("id"), str)
                and fragment["id"] and isinstance(fn.get("name"), str) and fn["name"],
                "missing tool header")
        calls.append([fn["name"], ""])
    else:
        require("id" not in fragment and "type" not in fragment and "name" not in fn,
                "duplicate tool header")
    calls[i][1] += fn["arguments"]


def probability_rows(request, chunks, length):
    """Concatenate the wire entries in token order, preserving text offsets."""
    setting = request.get("logprobs")
    if setting is None or setting is False:
        require(not chunks, "unexpected logprobs")
        return None
    chat = setting is True
    fields = ("content",) if chat else ("tokens", "token_logprobs", "top_logprobs", "text_offset")
    rows = []
    for chunk in chunks:
        require(all(isinstance(chunk.get(k), list) for k in fields)
                and len({len(chunk[k]) for k in fields}) == 1, "incomplete logprobs")
        if chat:
            require(chunk.get("refusal") is None, "unexpected refusal logprobs")
            rows.extend(chunk["content"])
        else:
            rows.extend(zip(*(chunk[k] for k in fields)))
    require(len(rows) == length, "logprobs count differs from returned IDs")
    for row in rows:
        if chat:
            values = [entry["logprob"] for entry in (row, *row["top_logprobs"])]
        else:
            values = [row[1], *row[2].values()]
        require(all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in values),
                "invalid log probability")
    return rows


def check_steps(request, events):
    """Check a complete single-choice launch feed, including optional ghost events."""
    require(request.get("n", 1) == 1 and events, "expected one streamed choice")
    final = events[-1]["gaudium"]
    ids = final["tokens"]
    require(not final.get("thinking", {}).get("forced_close"), "expected one uninterrupted generation")
    limit = request.get("max_completion_tokens", request.get("max_tokens"))
    seq = final.get("aseq", "")
    require(all(c in "0123456789abcdefghijklmnopqrstuv" for c in seq), "invalid step digit")
    require(type(final["steps"]) is int and final["steps"] == len(seq), "decode steps differ from the launch log")
    require(sum(int(c, 32) + 1 for c in seq) + 1 == len(ids), "step log does not cover the reply")
    asked = request.get("gaudium_ghost") is True
    shown = 0
    pending = None
    previous = (0, 0, 0, 0)
    for event in events:
        ghost = event.get("gaudium_ghost", {})
        require(not ghost or asked, "unsolicited preview")
        settle = ghost.get("settle")
        t = event.get("timings", {})
        if "launches" in t:
            step, total = t["launches"], t["predicted_n"]
            drafted, accepted = t["draft_n"], t["draft_n_accepted"]
            old, tokens, drafts, kept = previous
            require(all(type(n) is int and n >= 0 for n in (step, total, drafted, accepted)),
                    "invalid launch counters")
            require(0 <= accepted - kept <= drafted - drafts, "invalid draft totals")
            if step != old:
                require(step == old + 1 and step <= len(seq)
                        and total - tokens == int(seq[old], 32) + 1, "wrong launch boundary")
                if pending:
                    width, count = pending
                    require(drafted - drafts == width, "preview width differs from launch")
                    solid = min(count, accepted - kept, total - tokens)
                    require(settle == {"solid": solid, "faded": count - solid}
                            and all(type(value) is int for value in settle.values()),
                            "incorrect preview settlement")
                    pending = settle = None
            else:
                require((total, drafted, accepted) == (tokens, drafts, kept)
                        or (step == 0 and tokens == drafts == kept == 0
                            and (total, drafted, accepted) == (1, 0, 0)), "tokens without a launch")
            previous = step, total, drafted, accepted
        require(settle is None, "settlement without a pending preview")
        if "draft" in ghost:
            d = ghost["draft"]
            width, pieces = d["width"], d["tokens"]
            require(pending is None and type(width) is int and isinstance(pieces, list)
                    and 0 < len(pieces) <= width
                    and (limit is None or limit < 0 or len(pieces) <= limit - previous[1])
                    and all(isinstance(v, str) for v in pieces), "invalid preview window")
            pending = width, len(pieces)
            shown += len(pieces)
    require(pending is None, "unsettled preview")
    require(previous[:2] == (len(seq), len(ids)), "incomplete launch feed")
    if "spec" in final:
        spec = final["spec"]
        require((spec["steps"], spec["drafted"], spec["accepted"]) ==
                (len(seq), *previous[2:]), "speculative totals differ")
        require(not asked or shown, "expected speculative previews")
    else:
        require(previous[2:] == (0, 0) and not shown, "undeclared drafts")
    return shown


def stream_choices(path, reply, arrays, trace=None):
    """Reconstruct each choice independently of chunk boundaries and interleaving."""
    parts = [dict(content="", reasoning="", calls=[], finish=None) for _ in arrays]
    probabilities = [[] for _ in arrays]
    wire_text = []
    done = False
    frames = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(":"):
            continue
        require(line.startswith("data:") and not done, "unexpected SSE line or data after [DONE]")
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            continue
        event = json.loads(payload)
        if trace is not None:
            trace.append(event)
        require(event["id"] == reply["id"] and event.get("model") == reply.get("model"),
                "stream contains a different response")
        frames += 1
        for choice in event.get("choices", []):
            i = choice["index"]
            require(type(i) is int and 0 <= i < len(parts), "invalid streamed choice index")
            part = parts[i]
            require(part["finish"] is None, "data after choice finished")
            delta = choice.get("delta", {})
            text = delta.get("content") or choice.get("text") or ""
            wire_text.append(text)
            part["content"] += text
            part["reasoning"] += delta.get("reasoning_content") or ""
            require(not delta.get("refusal"), "unexpected streaming refusal")
            for fragment in delta.get("tool_calls", []):
                add_tool(part["calls"], fragment)
            if choice.get("logprobs") is not None:
                probabilities[i].append(choice["logprobs"])
            part["finish"] = choice.get("finish_reason")
    require(done and frames, "empty or incomplete SSE stream")
    require(all(part["finish"] for part in parts), "unfinished streamed choice")
    for part, choice in zip(parts, reply["gaudium"].get("choices", [])):
        require(part["finish"] == choice.get("finish_reason", part["finish"]),
                "stream finish reason differs")
    saved = {k: v for k, v in reply.items() if k not in ("streamed_content", "frames")}
    require(event == saved and token_arrays(event, True) == arrays,
            "saved reply differs from final SSE event")
    if "frames" in reply:
        require(reply["frames"] == frames, "stream frame count differs")
    if "streamed_content" in reply:
        require(reply["streamed_content"] == "".join(wire_text),
                "saved stream text differs from SSE")
    return parts, probabilities


def choice_content(choice):
    message = choice.get("message", {})
    calls = [(c["type"], c["function"]) for c in message.get("tool_calls") or []]
    for _, fn in calls:
        require(isinstance(fn["name"], str) and fn["name"] and isinstance(fn["arguments"], str),
                "invalid tool call")
    return (choice.get("finish_reason"), choice.get("text"), message.get("content"),
            message.get("reasoning_content"), message.get("refusal"), calls)


def record(request, reply, stream, counts, verify_steps=False):
    require(isinstance(request, dict) and isinstance(reply, dict), "expected JSON objects")
    require(not reply.get("error") and reply.get("usage"), "error or missing usage")
    require(bool(request.get("stream")) == stream.exists(), "missing or unexpected .sse file")
    counts["requests"] += 1
    if "choices" in reply:
        arrays = token_arrays(reply, stream.exists())
        require(len(arrays) == request.get("n", 1), "unexpected number of choices")
        counts["primary_ids"] += len(arrays[0])
        counts["extra_ids"] += sum(map(len, arrays[1:]))
        if stream.exists():
            trace = [] if verify_steps else None
            text, probabilities = stream_choices(stream, reply, arrays, trace)
            if trace is not None:
                check_steps(request, trace)
            choices = None
            counts["streams"] += 1
            counts["stream_ids_rechecked"] += sum(map(len, arrays))
        else:
            text = None
            choices = [choice_content(c) for c in reply["choices"]]
            probabilities = [[c["logprobs"]] if c.get("logprobs") is not None else []
                             for c in reply["choices"]]
        return dict(ids=arrays, prompt=reply["usage"]["prompt_tokens"], stream=text,
                    choices=choices, logprobs=[probability_rows(request, chunks, len(ids))
                                              for chunks, ids in zip(probabilities, arrays)])
    require(not stream.exists(), "expected a chat or completion stream")
    if "data" in reply:
        items = reply["data"]
        require(items and [v["index"] for v in items] == list(range(len(items)))
                and all(v["embedding"] for v in items), "missing or unordered vectors")
        counts["vectors"] += len(items)
        return dict(embeddings=items, usage=reply["usage"])
    if "output" in reply:
        content = [{k: v for k, v in item.items() if k != "id"} for item in reply["output"]]
    else:
        content = reply["content"]
    require(content and "tokens" not in reply.get("gaudium", {}), "unexpected text response")
    counts["text_only"] += 1
    return dict(content=content, usage=reply["usage"], stop=reply.get("stop_reason"),
                status=reply.get("status"))


def archive(root, verify_steps=False):
    files = sorted(root.glob("*.request.json"))
    require(files, f"{root} has no requests")
    records = {}
    counts = Counter()
    for path in files:
        key = path.name.removesuffix(".request.json")
        try:
            request = read(path)
            reply = read(root / (key + ".json"))
            result = record(request, reply, root / (key + ".sse"), counts, verify_steps)
            records[key] = dict(request=request, model=reply.get("model"), **result)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError, OSError) as err:
            raise ValueError(f"{root.name}/{key} {err}") from err
    require(all(f.stem in records for f in root.glob("*.sse")), "orphan SSE stream")
    if verify_steps:
        require(counts["streams"] > 0, "expected a streamed launch feed")
    counts["returned_ids"] = counts["primary_ids"] + counts["extra_ids"]
    return records, counts


def check_stream_pairs(records):
    """Also compare -ref and -sse requests against each other within one run."""
    names = {k.removesuffix("-sse") for k in records if k.endswith("-sse")}
    require(names and {n + suffix for n in names for suffix in ("-ref", "-sse")} == records.keys(),
            "expected a -ref and -sse request for every case")

    def body(record):
        return {k: v for k, v in record["request"].items() if k not in ("stream", "stream_options")}

    for name in sorted(names):
        plain, live = records[name + "-ref"], records[name + "-sse"]
        require(plain.get("choices") and live.get("stream"), f"{name} expected regular and streamed choices")
        require(body(plain) == body(live), f"{name} request differs across transports")
        for field in ("model", "prompt", "ids", "logprobs"):
            require(plain[field] == live[field], f"{name} {field} differs across transports")
        for i, (ref, part) in enumerate(zip(plain["choices"], live["stream"])):
            finish, text, content, reasoning, refusal, calls = ref
            require(not refusal and all(kind == "function" for kind, _ in calls),
                    f"{name} unsupported refusal or tool type")
            expected = dict(content=text or content or "", reasoning=reasoning or "", finish=finish,
                            calls=[[fn["name"], fn["arguments"]] for _, fn in calls])
            require(expected == part, f"{name} streamed choice {i} differs from regular reply")


def compare(control, candidates, stream_pairs=False, verify_steps=False):
    baseline, totals = archive(control, verify_steps)
    if stream_pairs:
        check_stream_pairs(baseline)
    for directory in candidates:
        current, counts = archive(directory, verify_steps)
        require(current.keys() == baseline.keys(), f"{directory.name} request set differs")
        for key, expected in baseline.items():
            actual = current[key]
            require(actual.keys() == expected.keys(), f"{key} reply format differs")
            for field, value in expected.items():
                if value == actual[field]:
                    continue
                message = f"{directory.name}/{key} has different {field}"
                if field == "ids":
                    message = f"{directory.name}/{key} token IDs differ"
                    for i, (left, right) in enumerate(zip(value, actual[field])):
                        if left != right:
                            start = next((j for j, (a, b) in enumerate(zip(left, right)) if a != b),
                                         min(len(left), len(right)))
                            raise ValueError(f"{message} at choice {i}, token offset {start}")
                raise ValueError(message)
        require(counts == totals, f"{directory.name} totals differ")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-pairs", action="store_true",
                        help="also compare each NAME-ref request with its NAME-sse counterpart")
    parser.add_argument("--check-steps", action="store_true",
                        help="validate complete single-choice launch feeds and requested draft previews")
    parser.add_argument("control", type=Path)
    parser.add_argument("candidates", type=Path, nargs="*")
    args = parser.parse_args()
    if not (args.candidates or args.stream_pairs or args.check_steps):
        parser.error("provide a candidate archive or use --stream-pairs or --check-steps")
    try:
        totals = compare(args.control, args.candidates, args.stream_pairs, args.check_steps)
    except ValueError as err:
        parser.error(str(err))
    print(json.dumps(dict(totals), sort_keys=True))


if __name__ == "__main__":
    main()
