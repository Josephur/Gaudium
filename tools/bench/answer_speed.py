#!/usr/bin/env python3
"""Measure fresh concurrent chat streams and score three facts in each visible answer.

Usage: answer_speed.py PORT MODEL 1:8192,2:8192 3,0 NEW_DIRECTORY
Each pair names an independent prompt seed and its exact chat input length.
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

LIMIT = 2048
clock = time.monotonic


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def make_prompt(n, lane, count, keys_only=False):
    tag = f"F1192-U{lane:02d}-{n}"
    keys = {
        key: str(100000 + int(digest(tag + key)[:8], 16) % 900000)
        for key in ("ALPHA", "BRAVO", "CHARLIE")
    }

    question = (
        "\nPrint only the three passkeys as ALPHA=digits BRAVO=digits CHARLIE=digits. "
        "Do not summarize the log or add commentary."
        if keys_only else
        "\nPrint the three passkeys first as ALPHA=digits BRAVO=digits CHARLIE=digits. "
        "Then summarize trends and propose follow-up checks in 300 words."
    )

    def build(lines, pad, extra=""):
        marks = {
            int(lines * f): f"Remember {k}={v}.\n"
            for (k, v), f in zip(keys.items(), (0.1, 0.5, 0.9))
        }
        log = "".join(
            marks.get(i, "")
            + f"[{i}] Sector {(17 * i + lane) % 167} reported {i % 991} queued records and {(37 * i) % 113} retries.\n"
            for i in range(lines)
        )
        return (
            f"{tag} Field log. Remember three passkeys.\n"
            + log
            + " word" * pad
            + extra
            + question
        )

    # Monotonic binary search for largest `lines` with count(build(lines, 0)) <= n.
    lo, hi = 1, max(16, n // 10)
    while count(build(hi, 0)) <= n:
        lo = hi
        hi *= 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if count(build(mid, 0)) <= n:
            lo = mid
        else:
            hi = mid
    lines = lo
    got = count(build(lines, 0))
    if got == n:
        return build(lines, 0), keys

    # Monotonic binary search on `pad` (" word" * pad), then single-token adjustment if needed.
    p_lo, p_hi = 0, max(16, (n - got) * 2 + 8)
    while count(build(lines, p_hi)) < n:
        p_lo = p_hi
        p_hi *= 2
    while p_lo < p_hi:
        mid = (p_lo + p_hi) // 2
        c = count(build(lines, mid))
        if c == n:
            return build(lines, mid), keys
        if c < n:
            p_lo = mid + 1
        else:
            p_hi = mid
    for p in range(max(0, p_lo - 3), p_lo + 4):
        c = count(build(lines, p))
        if c == n:
            return build(lines, p), keys
        if c < n:
            for tok in (" a", " x", " 0", " 1", " ok", "."):
                for k in range(1, 5):
                    t = build(lines, p, tok * k)
                    if count(t) == n:
                        return t, keys
    raise ValueError(f"cannot align prompt to {n} tokens for lane {lane} (lines={lines}, got={got}, p_lo={p_lo})")


def stream_sse(response):
    tail = first = None
    done = False
    visible = None
    parts = []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        check(not done, "data after DONE")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        check(tail is None, "event after finish")
        chunk = json.loads(data)
        check("error" not in chunk, chunk.get("error"))
        t = chunk.get("timings") or {}
        if t.get("predicted_n") and first is None:
            first = clock()
        choice = chunk["choices"][0]
        for key in ("reasoning_content", "content"):
            part = choice["delta"].get(key)
            if part:
                first = first or clock()
                if key == "content":
                    visible = visible or clock()
                    parts.append(part)
        if choice.get("finish_reason") is not None:
            check(tail is None and choice["finish_reason"] in ("length", "stop"), choice)
            tail = chunk
    check(done and tail and first, "incomplete stream")
    return tail, first, visible, "".join(parts)


def poll_live(port, stop_ev, samples):
    url = f"http://127.0.0.1:{port}/gaudium/live"
    while not stop_ev.is_set():
        ts = clock()
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            samples.append({"t": ts, "live": data})
        except Exception:
            pass
        stop_ev.wait(1.0)


def grade(text, keys, finish):
    if finish != "stop" or not text.strip() or re.search(r"\[/?THINK\]|</?think>", text, re.I):
        return "incomplete", None
    hits = {}
    for label, expected in keys.items():
        values = re.findall(r"\b" + re.escape(label) + r"\b\s*[:=]\s*(\d+)\b", text, re.I)
        hits[label] = bool(values) and all(value == expected for value in values)
    return ("correct" if all(hits.values()) else "wrong"), hits


def measure(tail, n, k, start, first, visible, end, text, keys):
    t, g = tail["timings"], tail["gaudium"]
    ids = g["tokens"]
    generated = len(ids)
    check(1 < generated <= LIMIT, "invalid reply length")
    finish = tail["choices"][0]["finish_reason"]
    outcome, hits = grade(text, keys, finish)
    check(str(g["method"]) == str(k), f"method changed: {g['method']} vs {k}")
    check(
        t["cache_n"] == 0 and t["prompt_n"] == tail["usage"]["prompt_tokens"] == n,
        f"cache or prompt mismatch: {t}",
    )
    check(
        len(ids) == t["predicted_n"] == tail["usage"]["completion_tokens"] == generated
        and all(type(i) is int and i >= 0 for i in ids),
        "incomplete token IDs",
    )
    check(not re.search(r"\b(?:nan|inf|infinity)\b", text, re.I), "nonfinite text")
    steps = t["launches"]
    check(steps > 0, "no steps")
    return {
        "start": start,
        "first": first,
        "end": end,
        "ttft_ms": 1000.0 * (first - start),
        "wall_s": end - start,
        "wall_tps": generated / (end - start),
        "prefill_tps": t["prompt_per_second"],
        "decode_tps": (generated - 1) * 1000.0 / t["predicted_ms"],
        "api_tps": t["predicted_per_second"],
        "ms_step": t["predicted_ms"] / steps,
        "launches": steps,
        "draft_n": t.get("draft_n", 0),
        "draft_n_accepted": t.get("draft_n_accepted", 0),
        "accepted_per_step": t.get("draft_n_accepted", 0) / steps,
        "tokens_per_cycle": (generated - 1) / steps,
        "ids_sha256": digest(",".join(map(str, ids))),
        "tokens": ids,
        "timings": t,
        "finish": finish,
        "visible_ms": None if visible is None else (visible - start) * 1000,
        "answer": text,
        "expected": keys,
        "retrieval": hits,
        "outcome": outcome,
    }


def aggregate(rows):
    generated = sum(len(r["tokens"]) for r in rows)
    begin = min(r["start"] for r in rows)
    end = max(r["end"] for r in rows)
    first = min(r["first"] for r in rows)
    last = max(r["first"] for r in rows)
    return {
        "users": len(rows),
        "elapsed_s": end - begin,
        "prefill_window_s": last - begin,
        "decode_window_s": end - first,
        "wall_tps": generated / (end - begin),
        "decode_window_tps": (generated - len(rows)) / (end - first),
        "prefill_window_tps": sum(r["timings"]["prompt_n"] for r in rows) / (last - begin),
        "overlapping_requests": max(r["start"] for r in rows) < min(r["end"] for r in rows),
        "overlapping_outputs": last < min(r["end"] for r in rows),
    }


def run_batch(port, model, specs, ks, out_dir, thinking_budget=None, keys_only=False):
    """specs: list of (lane_prompt_id, prompt_len) tuples; one concurrent request per entry."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    slots = len(specs)

    def req(path, payload):
        r = urllib.request.Request(
            f"http://127.0.0.1:{port}/{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            return urllib.request.urlopen(r, timeout=7100)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{path} HTTP {e.code}: {body}") from e

    def chat(text):
        return {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "reasoning_effort": "low",
        }

    def count(text):
        with req("gaudium/count_tokens", chat(text)) as r:
            return json.load(r)["n_prompt_tokens"]

    prompts = [(pid, length, *make_prompt(length, pid, count, keys_only)) for pid, length in specs]

    batches = {}
    live_by_k = {}
    for k in ks:
        stop_ev = threading.Event()
        live_samples = []
        poller = threading.Thread(target=poll_live, args=(port, stop_ev, live_samples), daemon=True)
        poller.start()
        barrier = threading.Barrier(slots, timeout=30)

        def send(idx):
            pid, length, text, keys = prompts[idx]
            body = dict(
                chat(text),
                cache_prompt=False,
                gaudium_method=str(k),
                temperature=0.0,
                max_tokens=LIMIT,
                ignore_eos=False,
                timings_per_token=True,
                gaudium_return_tokens=True,
                stream=True,
                stream_options={"include_usage": True},
            )
            if thinking_budget is not None:
                body["thinking_budget_tokens"] = thinking_budget
            barrier.wait()
            start = clock()
            with req("v1/chat/completions", body) as resp:
                tail, first, visible, out_text = stream_sse(resp)
            end = clock()
            row = measure(tail, length, k, start, first, visible, end, out_text, keys)
            row["lane"] = idx
            row["prompt_id"] = pid
            row["prompt_sha256"] = digest(text)
            return row

        t0 = clock()
        try:
            with futures.ThreadPoolExecutor(slots) as pool:
                rows = list(pool.map(send, range(slots)))
        finally:
            stop_ev.set()
            poller.join(timeout=3.0)
        final_live = None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/gaudium/live", timeout=3.0) as resp:
                final_live = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            pass
        t1 = clock()
        batches[str(k)] = rows
        live_by_k[str(k)] = {"t0": t0, "t1": t1, "samples": live_samples, "final_live": final_live}
        (out / f"mode{k}.json").write_text(json.dumps(rows))
        for row in rows:
            print("QUALITY", model, row["prompt_id"], k, len(row["tokens"]), row["finish"],
                  row["outcome"], row["retrieval"], flush=True)
        agg = aggregate(rows)
        print(
            f"BATCH specs={specs} k={k} elapsed={agg['elapsed_s']:.2f}s "
            f"read={agg['prefill_window_tps']:.1f} write={agg['decode_window_tps']:.1f} "
            f"wall={agg['wall_tps']:.2f} live_samples={len(live_samples)}",
            flush=True,
        )

    parity = None
    if "3" in batches and "0" in batches:
        parity = all(
            a[field] == b[field]
            for a, b in zip(batches["3"], batches["0"])
            for field in ("tokens", "answer", "finish", "prompt_sha256")
        )

    summary = {
        "model": model,
        "slots": slots,
        "specs": specs,
        "length": specs[0][1] if len({s[1] for s in specs}) == 1 else "mixed",
        "parity": parity,
        "thinking_budget_tokens": thinking_budget,
        "keys_only": keys_only,
        "max_tokens": LIMIT,
        "aggregate": {k: aggregate(v) for k, v in batches.items()},
        "batches": batches,
    }
    (out / "result.json").write_text(json.dumps(summary, indent=2))
    (out / "live_samples.json").write_text(json.dumps(live_by_k))
    print(f"DONE specs={specs} parity={parity}", flush=True)


    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("prompts", help="comma-separated seed:length pairs")
    parser.add_argument("modes", choices=["0", "3", "3,0", "0,3"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--thinking-budget", type=int, help="bound reasoning within the 2048-token reply")
    parser.add_argument("--keys-only", action="store_true", help="request just the three keys, without a summary")
    args = parser.parse_args()
    try:
        specs = [tuple(map(int, pair.split(":"))) for pair in args.prompts.split(",")]
        if len(set(i for i, n in specs)) != len(specs) or min(n for i, n in specs) < 1024:
            raise ValueError
    except ValueError:
        parser.error("use distinct integer seeds and at least 1024 input tokens per request")
    if args.thinking_budget is not None and not 0 < args.thinking_budget < LIMIT:
        parser.error("thinking budget must leave room for an answer")
    result = run_batch(args.port, args.model, specs, list(map(int, args.modes.split(","))),
                       args.output, args.thinking_budget, args.keys_only)
    if result["parity"] is False or any(
        r["outcome"] != "correct" for v in result["batches"].values() for r in v
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
