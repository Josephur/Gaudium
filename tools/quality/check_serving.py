#!/usr/bin/env python3
"""Compare saved Gaudium HTTP replies offline. Never open a device or contact a server."""

import argparse
import json
from collections import Counter
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def token_arrays(reply):
    """The top-level array aliases choice zero when the server also returns all choices."""
    detail = reply["gaudium"]
    first = detail["tokens"]
    choices = reply["choices"]
    extra = detail.get("choices", [])
    require(choices and [c["index"] for c in choices] == list(range(len(choices))),
            "missing or unordered choices")
    if extra:
        require([c["index"] for c in extra] == list(range(len(choices))),
                "incomplete or unordered choice IDs")
        arrays = [c["tokens"] for c in extra]
        require(arrays[0] == first, "primary IDs differ from choice zero")
    else:
        require(len(choices) == 1, "missing IDs for extra choices")
        arrays = [first]
    for ids in [first, *arrays]:
        require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids),
                "missing or invalid token IDs")
    usage = reply["usage"]
    count = sum(map(len, arrays))
    require(count == usage["completion_tokens"] and count + usage["prompt_tokens"] == usage["total_tokens"],
            "completion count differs from returned IDs")
    return arrays


def stream_text(path, reply):
    """Reconstruct text by choice without requiring equal chunk boundaries across runs."""
    parts = [["", ""] for _ in reply["choices"]]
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
        require(event["id"] == reply["id"], "stream contains a different response")
        frames += 1
        for choice in event.get("choices", []):
            i = choice["index"]
            require(type(i) is int and 0 <= i < len(parts), "invalid streamed choice index")
            delta = choice.get("delta", {})
            require(not delta.get("tool_calls") and not choice.get("logprobs"),
                    "streamed tools and streamed logprobs are unsupported")
            parts[i][0] += delta.get("content") or choice.get("text") or ""
            parts[i][1] += delta.get("reasoning_content") or ""
    require(done and frames, "empty or incomplete SSE stream")
    saved = {k: v for k, v in reply.items() if k not in ("streamed_content", "frames")}
    require(event == saved and token_arrays(event) == token_arrays(reply),
            "saved reply differs from final SSE event")
    if "frames" in reply:
        require(reply["frames"] == frames, "stream frame count differs")
    if "streamed_content" in reply:
        require(reply["streamed_content"] == "".join(p[0] for p in parts),
                "saved stream text differs from SSE")
    return parts


def choice_content(choice):
    message = choice.get("message", {})
    calls = [(c["type"], c["function"]) for c in message.get("tool_calls") or []]
    return (choice.get("finish_reason"), choice.get("text"), message.get("content"),
            message.get("reasoning_content"), message.get("refusal"), calls)


def record(request, reply, stream, counts):
    require(isinstance(request, dict) and isinstance(reply, dict), "expected JSON objects")
    require(not reply.get("error") and reply.get("usage"), "error or missing usage")
    require(bool(request.get("stream")) == stream.exists(), "missing or unexpected .sse file")
    counts["requests"] += 1
    if "choices" in reply:
        arrays = token_arrays(reply)
        require(len(arrays) == request.get("n", 1), "unexpected number of choices")
        counts["primary_ids"] += len(arrays[0])
        counts["extra_ids"] += sum(map(len, arrays[1:]))
        text = None
        if stream.exists():
            text = stream_text(stream, reply)
            counts["streams"] += 1
            counts["stream_ids_rechecked"] += sum(map(len, arrays))
        return dict(ids=arrays, prompt=reply["usage"]["prompt_tokens"], stream=text,
                    choices=[choice_content(c) for c in reply["choices"]],
                    logprobs=[c.get("logprobs") for c in reply["choices"]])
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


def archive(root):
    files = sorted(root.glob("*.request.json"))
    require(files, f"{root} has no requests")
    records = {}
    counts = Counter()
    for path in files:
        key = path.name.removesuffix(".request.json")
        try:
            request = read(path)
            reply = read(root / (key + ".json"))
            result = record(request, reply, root / (key + ".sse"), counts)
            records[key] = dict(request=request, model=reply.get("model"), **result)
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as err:
            raise ValueError(f"{root.name}/{key} {err}") from err
    require(all(f.stem in records for f in root.glob("*.sse")), "orphan SSE stream")
    counts["returned_ids"] = counts["primary_ids"] + counts["extra_ids"]
    return records, counts


def compare(control, candidates):
    baseline, totals = archive(control)
    for directory in candidates:
        current, counts = archive(directory)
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
    parser.add_argument("control", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        totals = compare(args.control, args.candidates)
    except ValueError as err:
        parser.error(str(err))
    print(json.dumps(dict(totals), sort_keys=True))


if __name__ == "__main__":
    main()
