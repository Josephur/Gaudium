#!/usr/bin/env python3
"""Run a reproducible Qwen4 needle grid, or replay its chat fixtures."""
import argparse
import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


# The day every request names: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day.
DAY = "2026-12-24"
CAPACITY = 1_048_576
LENGTHS = (4096, 131072, 524288, CAPACITY)
DEPTHS = (0, 25, 50, 75, 100)
PLACES = ("inlet", "observatory", "summit", "marsh", "field station", "ridge")
OBSERVATIONS = (
    "recorded light rain and a falling barometer",
    "reported frost along the north trail",
    "noted a strong crosswind above the tree line",
    "replaced the batteries in both instruments",
    "logged a brief drop in river temperature",
    "verified the sensor calibration after sunset",
    "observed dense fog spreading over the valley",
    "reported clear skies with low humidity",
)


def post(base, path, body):
    request = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=3600)


def read_json(base, path, body):
    with post(base, path, body) as response:
        return json.load(response)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture(base, model, length, depth, thinking):
    budget = 16384 if thinking else 256
    target = length - budget
    seed = f"gaudium-317:{length}:{depth}:{int(thinking)}"
    rng = random.Random(seed)
    code = digest(seed)[:12].upper()
    # The needle names a single project. The surrounding entries never refer to it.
    needle = f"Archive note: the verification code for project Northglass is {code}.\n"
    header = f"Field station archive, catalog {digest(seed)[12:24]}.\n"
    question = (
        "\nWhat is the verification code for project Northglass? "
        "Return only the code, with no explanation."
    )
    request = {
        "model": model,
        "messages": [{"role": "user", "content": ""}],
        "chat_template_kwargs": {"current_date": DAY},
        "reasoning_effort": "low" if thinking else "none",
        "temperature": 0,
        "max_tokens": budget,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    lines = [
        f"Log {index:06}: the {rng.choice(PLACES)} crew {rng.choice(OBSERVATIONS)}.\n"
        for index in range(target // 13 + 100)
    ]

    def size(line_count, padding):
        split = line_count * depth // 100
        before = header + "".join(lines[:split])
        after = "".join(lines[split:line_count])
        pad = " sediment" * padding + "\n" if padding else ""
        body = before + (pad if depth == 100 else "") + needle + after
        body += (pad if depth < 100 else "") + question
        request["messages"][0]["content"] = body
        rendered = read_json(base, "/apply-template", request)["prompt"]
        tokens = read_json(
            base, "/tokenize", {"model": model, "content": rendered}
        )["tokens"]
        return len(tokens), digest(rendered)

    # Use two measured counts to estimate line density, then fill the remaining
    # gap with a short run of an ordinary token. Verify the full rendered count.
    empty, _ = size(0, 0)
    sample_lines = min(128, len(lines))
    sample, _ = size(sample_lines, 0)
    line_count = min(len(lines), int((target - empty) * sample_lines / (sample - empty)))
    for _ in range(12):
        count, _ = size(line_count, 0)
        if target - 48 <= count <= target:
            break
        line_count += (target - count - 24) // 15 or (-1 if count > target else 1)
    else:
        raise ValueError(f"could not size the haystack at {target} tokens")
    if count == target:
        count, prompt_hash = size(line_count, 0)
    else:
        padding = max(0, target - count - 1)
        count, prompt_hash = size(line_count, padding)
        for _ in range(8):
            if count == target or padding == 0:
                break
            padding = max(0, padding + target - count)
            count, prompt_hash = size(line_count, padding)
    if not target - 2 <= count <= target:
        raise ValueError(f"rendered length {count}, expected near {target}")
    return {
        "context": length,
        "depth_pct": depth,
        "thinking": thinking,
        "expected": code,
        "rendered_tokens": count,
        "rendered_sha256": prompt_hash,
        "request": request,
    }


def run(base, model, case, pid, backend):
    request = dict(case["request"], model=model)
    if backend == "replay":
        request.pop("cache_prompt")
    result = {key: value for key, value in case.items() if key != "request"}
    started = time.monotonic()
    first = None
    last = None
    content = []
    reasoning = []
    usage = {}
    timings = {}
    details = {}
    finish = None
    try:
        with post(base, "/v1/chat/completions", request) as stream:
            for line in stream:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ValueError(chunk["error"])
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                details = chunk.get("gaudium") or details
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    answer = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or ""
                    if answer or thought:
                        last = time.monotonic()
                        if first is None:
                            first = last
                    content.append(answer)
                    reasoning.append(thought)
                    finish = choice.get("finish_reason") or finish
        answer = "".join(content).strip()
        prompt_count = usage.get("prompt_tokens")
        completion_count = usage.get("completion_tokens")
        exact = answer == case["expected"]
        outcome = "exact" if exact else "wrong_answer"
        if not answer and finish == "length" and case["thinking"]:
            outcome = "exhausted_thinking_budget"
        if finish is None:
            outcome = "incomplete_stream"
        if backend == "gaudium" and prompt_count != case["rendered_tokens"]:
            outcome = "prompt_count_mismatch"
        result.update(
            outcome=outcome,
            answer=answer,
            reasoning_chars=sum(map(len, reasoning)),
            finish_reason=finish,
            prompt_tokens=prompt_count,
            completion_tokens=completion_count,
            client_ttft_s=first - started if first is not None else None,
            engine_ttft_s=timings["prompt_ms"] / 1000 if "prompt_ms" in timings else None,
            engine_decode_tok_s=timings.get("predicted_per_second"),
            client_decode_tok_s=(
                (completion_count - 1) / (last - first)
                if completion_count and first is not None and last > first
                else None
            ),
            cached_tokens=timings.get("cache_n"),
        )
        if "tokens" in details:  # only when the request asks for its token ids
            result.update(
                tokens=details["tokens"],
                engine_method=details.get("engine_method"),
                drafted=timings.get("draft_n"),
                accepted=timings.get("draft_n_accepted"),
            )
    except urllib.error.HTTPError as exc:
        result.update(outcome="http_error", status=exc.code, error=exc.read().decode())
    except (OSError, ValueError) as exc:
        result.update(outcome="error", error=str(exc))
    result["wall_s"] = time.monotonic() - started
    if pid is not None:
        try:
            fields = Path(f"/proc/{pid}/status").read_text().splitlines()
            result["server_ram_kib"] = {
                key: int(value.split()[0])
                for key, value in (line.split(":", 1) for line in fields)
                if key in {"VmRSS", "VmHWM", "VmLck"}
            }
        except FileNotFoundError:
            pass
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--backend", choices=("gaudium", "replay"), default="gaudium")
    parser.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    parser.add_argument("--depths", type=int, nargs="+", choices=DEPTHS, default=DEPTHS)
    parser.add_argument("--skip-thinking", action="store_true")
    args = parser.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)
    cases = [(length, depth, False) for length in args.lengths for depth in args.depths]
    if not args.skip_thinking:
        cases.append((CAPACITY, 50, True))
    completed = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["context"], row["depth_pct"], row["thinking"]))
    with args.out.open("a") as output:
        for length, depth, thinking in cases:
            if (length, depth, thinking) in completed:
                continue
            path = args.fixtures / f"{length}-{depth}-{int(thinking)}.json"
            if path.exists():
                case = json.loads(path.read_text())
            elif args.backend == "gaudium":
                case = fixture(args.base, args.model, length, depth, thinking)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(case) + "\n")
                temporary.replace(path)
            else:
                raise FileNotFoundError(f"Missing replay fixture {path}")
            print(f"Start {path.stem}: {case['rendered_tokens']} prompt tokens", flush=True)
            row = run(args.base, args.model, case, args.server_pid, args.backend)
            print(json.dumps(row), file=output, flush=True)
            print(
                f"{row['outcome']} in {row['wall_s']:.1f}s, "
                f"prompt {row.get('prompt_tokens')}, answer {row.get('answer', '')[:100]!r}",
                flush=True,
            )
            if row["outcome"] in {"prompt_count_mismatch", "incomplete_stream", "error"}:
                raise SystemExit("Interrupted grid. Review the last case before resuming.")


if __name__ == "__main__":
    main()
