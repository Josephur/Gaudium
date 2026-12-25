#!/usr/bin/env python3
"""Token identity of the enqueue-ahead K=0 loop against the plain loop, for the requests that a
step queued behind another could disturb (docs/measurements/step-ahead/README.md).

  step_ahead_check.py <base> <model> --write-ref ref.json    against a `--k0-pipeline 0` server
  step_ahead_check.py <base> <model> --check ref.json        against the server under test

Every case runs greedy and sampled (seeded), and compares the token arrays and the text:

  short-<mode>      an answer that ends at an end-of-sequence token
  think-<mode>      thinking on with `thinking_budget_tokens` 48 (the budget cuts the thinking off)
  cancel<N>-<mode>  the client closes the stream after N content chunks: what it read is a prefix of
                    the reference's text; then the same request runs to its end and equals the
                    reference (the engine is intact after the cancel)
  <name>-<mode>-turn<k>
                    conversations of three turns with `cache_prompt` on: every turn's prompt extends
                    the previous turn's prompt and answer, so the engine takes over the rows it
                    holds. `log` opens with a prompt of several prefill tiles.

Only the Python standard library is used. `tools/lanes_check.py --serial` covers plain text and
image prompts the same way.
"""
import argparse
import json
import socket
import sys
import time
import urllib.request

STORY = "Write a detailed 2000-word story about a lighthouse keeper and a storm."
THINK = "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Think it through step by step."
SHORT = "Name the four seasons in order."
LOG = " ".join(f"Entry {i}: the ship logged a wind of {7 + (i * 5) % 23} knots and a swell of {1 + (i * 3) % 6} metres."
               for i in range(1, 91))
OPENERS = {
    "seasons": SHORT,
    "capital": "What is the capital of France? Answer with the name only.",
    "log": LOG + " Which entry number comes last? Answer in one short sentence.",
}
FOLLOW = ["Now say the same in reverse order.", "Which of them do you like best, and why? Two sentences."]
SAMPLED = {"temperature": 0.8, "top_k": 40, "top_p": 0.95}


def body(model, messages, mode, seed, limit, think=None, cache=False):
    b = {"model": model, "messages": messages, "stream": True, "max_tokens": limit,
         "cache_prompt": cache, "gaudium_return_tokens": True, "seed": seed,
         # a fixed day: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day
         "chat_template_kwargs": {"enable_thinking": think is not None, "current_date": "2026-12-24"}}
    if think is not None:
        b["thinking_budget_tokens"] = think
    b.update({"temperature": 0} if mode == "greedy" else SAMPLED)
    return b


def stream(base, b, stop_after=None):
    """One streaming request; with `stop_after`, the connection is closed after that many content
    chunks. Returns ({tokens, reasoning, text, reason}, content chunks read)."""
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(b).encode(),
                                 {"Content-Type": "application/json"})
    reasoning, content, details, reason, chunks = [], [], None, None, 0
    resp = urllib.request.urlopen(req, timeout=600)
    try:
        for line in resp:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    content.append(d["content"])
                    chunks += 1
                reason = ch.get("finish_reason") or reason
            details = ev.get("gaudium") or details
            if stop_after is not None and chunks >= stop_after:
                # an abrupt close: the server's next write fails and the request is cancelled
                try:
                    resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                except Exception:  # noqa: BLE001
                    pass
                break
    finally:
        resp.close()
    return {"tokens": (details or {}).get("tokens"), "reasoning": "".join(reasoning),
            "text": "".join(content), "reason": reason}, chunks


def user(text):
    return [{"role": "user", "content": text}]


def run_cases(base, model, ref=None):
    out, ok = {}, True
    for mode in ("greedy", "sampled"):
        out[f"short-{mode}"], _ = stream(base, body(model, user(SHORT), mode, 77, 128))
        out[f"think-{mode}"], _ = stream(base, body(model, user(THINK), mode, 78, 320, think=48))
        b = body(model, user(STORY), mode, 79, 200)
        if ref is None:
            out[f"story-{mode}"], _ = stream(base, b)
        else:
            full = ref[f"story-{mode}"]["text"]
            for n in (20, 100):
                part, chunks = stream(base, b, stop_after=n)
                good = chunks >= n and full.startswith(part["text"]) and len(part["text"]) < len(full)
                ok &= good
                print(f"cancel{n}-{mode}: {'PASS' if good else 'FAIL'} ({chunks} chunks, "
                      f"{len(part['text'])} of {len(full)} characters)", flush=True)
                time.sleep(0.5)
                out[f"story-{mode}-after-cancel{n}"], _ = stream(base, b)
        for name, opener in OPENERS.items():
            messages = user(opener)
            for turn in range(1 + len(FOLLOW)):
                r, _ = stream(base, body(model, messages, mode, 91 + turn, 160, cache=True))
                out[f"{name}-{mode}-turn{turn + 1}"] = r
                if turn < len(FOLLOW):
                    messages = messages + [{"role": "assistant", "content": r["text"]}] + user(FOLLOW[turn])
    for k, v in out.items():
        n = len(v["tokens"] or [])
        if ref is None:
            print(f"ref {k}: {n} tokens, finish {v['reason']}", flush=True)
            continue
        want = ref[k.split("-after-")[0]]
        good = v["tokens"] is not None and v == want
        ok &= good
        print(f"{k}: {'PASS' if good else 'FAIL'} ({n} tokens, finish {v['reason']})", flush=True)
        if not good:
            rt, vt = want["tokens"] or [], v["tokens"] or []
            first = next((i for i, (x, y) in enumerate(zip(rt, vt)) if x != y), min(len(rt), len(vt)))
            print(f"   first difference at token {first}: reference {len(rt)} tokens, here {len(vt)}", flush=True)
    return out, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("model")
    ap.add_argument("--write-ref", help="write the reference streams to this file")
    ap.add_argument("--check", help="compare with the reference streams of this file")
    a = ap.parse_args()
    if bool(a.write_ref) == bool(a.check):
        ap.error("give --write-ref or --check")
    base = a.base.rstrip("/")
    if a.write_ref:
        out, _ = run_cases(base, a.model)
        if any(v["tokens"] is None for v in out.values()):
            sys.exit("a reference request returned no token array")
        with open(a.write_ref, "w", encoding="utf-8") as f:
            json.dump(out, f)
        return
    with open(a.check, encoding="utf-8") as f:
        ref = json.load(f)
    _, ok = run_cases(base, a.model, ref)
    print("STEP-AHEAD CHECK", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
