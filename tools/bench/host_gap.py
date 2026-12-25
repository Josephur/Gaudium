#!/usr/bin/env python3
"""Streaming runs for the host-gap baseline (docs/measurements/host-gap/README.md).

Against a running `gaudium --serve --verbose`, for every sampling mode: one untimed warm-up, then
`--repeats` timed rounds. A round sends `--concurrency` streaming chat requests at once (distinct
prompts) and waits for all of them. One JSON line per request goes to the output file:

  - the client's clock: request sent, first and last content chunk, end of the stream, and the
    client's decode rate (tokens after the first over first-to-last content);
  - the server's own timings and details of the request (decode loop time, steps, ms per step);
  - the engine's `profile` block read from `/gaudium/live` after the round (the launches of about
    the round's last second: step time, launch-outstanding time, host gap between launches).

The generated token ids of every request are kept, so two files can be compared for identity.
Only the Python standard library is used.
"""

import argparse
import json
import threading
import time
import urllib.request

PROMPTS = [
    "Write a detailed 2000-word story about a botanist on a remote island.",
    "Write a detailed 2000-word story about a clockmaker in a mountain village.",
]
# `--short`: answers that end by themselves well inside the token limit
SHORT_PROMPTS = [
    "Name the four seasons in order.",
    "Name the primary colours of light.",
]
SAMPLED = {"temperature": 0.8, "top_k": 40, "top_p": 0.95}


def stream(base, model, prompt, mode, seed, limit, out, slot):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "max_tokens": limit, "cache_prompt": False, "gaudium_return_tokens": True,
            # a fixed day: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day
            "chat_template_kwargs": {"enable_thinking": False, "current_date": "2026-12-24"}, "seed": seed}
    body.update({"temperature": 0} if mode == "greedy" else SAMPLED)
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    # the wall clock is what a flight-recorder file's records are aligned with
    start = time.monotonic_ns()
    wall0 = time.time_ns()
    first = last = None
    details = timings = reason = rid = None
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                # the request's id: the server's log names its lines by it
                rid = rid or ev.get("id")
                if ev.get("error") is not None:
                    # a generation that failed after the stream started
                    out[slot] = {"error": f"stream error: {json.dumps(ev['error'])}", "request_id": rid}
                    return
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    if d.get("content") or d.get("reasoning_content"):
                        last = time.monotonic_ns()
                        chunks += 1
                        first = first or last
                    reason = ch.get("finish_reason") or reason
                details = ev.get("gaudium") or details
                timings = ev.get("timings") or timings
    except Exception as e:  # noqa: BLE001 (recorded, the round goes on)
        out[slot] = {"error": repr(e), "request_id": rid}
        return
    end = time.monotonic_ns()
    if reason is None or timings is None:
        # a stream cut short: nothing to measure
        out[slot] = {"error": f"stream ended without its completion (finish_reason {reason!r}, "
                              f"timings {'present' if timings else 'missing'}, {chunks} chunks)",
                     "request_id": rid}
        return
    n = (timings or {}).get("predicted_n", 0)
    span_s = (last - first) / 1e9 if first and last and last > first else 0.0
    out[slot] = {
        "prompt": prompt, "mode": mode, "seed": seed, "finish_reason": reason, "request_id": rid,
        "client_ttft_ms": (first - start) / 1e6 if first else None,
        "client_decode_s": span_s, "client_chunks": chunks,
        "client_decode_tok_s": (n - 1) / span_s if n > 1 and span_s > 0 else None,
        "client_total_ms": (end - start) / 1e6,
        # last content chunk to the end of the stream: the final chunks, and before them whatever
        # the engine waited for after the last token (a step enqueued ahead of an EOS)
        "client_tail_ms": (end - last) / 1e6 if last else None,
        "start_unix_ns": wall0,
        "first_unix_ns": wall0 + (first - start) if first else None,
        "last_unix_ns": wall0 + (last - start) if last else None,
        "timings": timings, "gaudium": details,
    }


def profile(base):
    try:
        with urllib.request.urlopen(base + "/gaudium/live", timeout=10) as r:
            return json.loads(r.read()).get("live", {}).get("record", {}).get("profile")
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("model")
    ap.add_argument("output")
    ap.add_argument("--label", required=True, help="the configuration these runs belong to")
    ap.add_argument("--modes", default="greedy,sampled")
    ap.add_argument("--concurrency", type=int, default=1, choices=range(1, len(PROMPTS) + 1))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--short", action="store_true",
                    help="short questions that end at an end-of-sequence token, in place of the long stories")
    ap.add_argument("--prompt", action="append", default=[],
                    help="a prompt of your own in place of the built-in ones (repeat it for --concurrency 2)")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    prompts = args.prompt or (SHORT_PROMPTS if args.short else PROMPTS)
    if len(prompts) < args.concurrency:
        ap.error("--concurrency needs as many --prompt options")
    failed = False
    with open(args.output, "a", encoding="utf-8") as f:
        for mode in args.modes.split(","):
            for rep in range(args.repeats + 1):
                res = [None] * args.concurrency
                ts = [threading.Thread(target=stream, args=(base, args.model, prompts[i], mode,
                                                            args.seed + i, args.max_tokens, res, i))
                      for i in range(args.concurrency)]
                t0 = time.monotonic_ns()
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
                wall_s = (time.monotonic_ns() - t0) / 1e9
                prof = profile(base)
                for i, r in enumerate(res):
                    # (a failed request's record names its mode, prompt and seed too: the report
                    # groups by them)
                    r = dict(r or {"error": "no result"}, mode=mode, prompt=prompts[i], seed=args.seed + i,
                             label=args.label, concurrency=args.concurrency,
                             short=args.short, repeat=rep, warmup=rep == 0, stream=i, round_wall_s=wall_s, profile=prof)
                    failed |= "error" in r
                    f.write(json.dumps(r) + "\n")
                f.flush()
                ok = [r for r in res if r and "error" not in r]
                rate = sum(r["client_decode_tok_s"] or 0 for r in ok)
                eng = [(r["gaudium"] or {}).get("decode_tok_s") for r in ok]
                gap = (prof or {}).get("gap_ms_mean")
                tail = [round(r["client_tail_ms"], 2) for r in ok if r["client_tail_ms"] is not None]
                ends = [r["finish_reason"] for r in ok]
                print(f"{args.label} c={args.concurrency} {mode} rep={rep}{' (warm-up)' if rep == 0 else ''}: "
                      f"client {rate:.2f} tok/s, engine {eng}, gap_ms_mean {gap}, end {ends}, tail ms {tail}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
