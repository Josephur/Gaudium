"""Replay chat histories and capture client latency, output IDs and model restore events.

Start a single-lane K=0 server and run with --base, --server-log and a new --out
path to record the cold reference. Run against each comparison server with the
same arguments plus --reference pointing to that file. Reference responses
supply the next turn's assistant message even if a comparison produces different
tokens. All profiles issue individual HTTP requests; a queued pair has two
independent streams. Each JSONL line holds the trace of its entire wave, so count
transfer events once per (epoch, profile, turn, group).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import threading
import time
from urllib.request import Request, urlopen


PROFILES = {
    "two-alternating": (2, 1, False),
    "six-queued": (6, 2, False),
    "six-shared": (6, 2, True),
}
QUESTIONS = (
    "Summarize the reported problem and give a next step for ticket",
    "Which component and site does the log name for ticket",
    "Draft a short handoff to the next technician for ticket",
)


def history(epoch, profile, chat):
    shared = PROFILES[profile][2]
    book = chat // 2 if shared else chat
    seed = 1000 * epoch + 100 * list(PROFILES).index(profile) + book
    rng = random.Random(seed)
    lines = [f"Maintenance log {seed}. Use the following inspection records as evidence."]
    for i in range((24, 40, 62)[book % 3]):
        part = rng.choice(["inlet valve", "belt tensioner", "coolant pump", "pressure relay"])
        site = rng.choice(["North yard", "East depot", "Hill station", "Lake facility"])
        fault = rng.choice(["slow response", "intermittent vibration", "temperature drift", "uneven wear"])
        lines.append(f"Ticket {i+1}: {site}, {part}. Technician recorded {fault} after {rng.randrange(30,400)} operating hours. Reinspect during the next service window.")
    return [{"role": "system", "content": "\n".join(lines)}]


def generate(base, model, messages, cache, gate):
    body = dict(model=model, messages=messages, stream=True, max_tokens=32,
                temperature=0, seed=4242, cache_prompt=cache, gaudium_return_tokens=True,
                chat_template_kwargs={"enable_thinking": False})
    req = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    gate.wait()
    start = time.monotonic_ns()
    first = None
    output = []
    final = None
    with urlopen(req, timeout=900) as stream:
        for line in stream:
            s = line.decode().strip()
            if not s.startswith("data: ") or s == "data: [DONE]":
                continue
            event = json.loads(s[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    if first is None:
                        first = time.monotonic_ns()
                    output.append(delta)
            if "usage" in event:
                final = event
    end = time.monotonic_ns()
    if final is None or first is None or not final["gaudium"]["tokens"]:
        raise RuntimeError("missing final usage, visible delta or token ids")
    return dict(start_ns=start, end_ns=end, ttft_ms=(first-start)/1e6,
                e2e_ms=(end-start)/1e6, content="".join(output), response=final)


def load_reference(file):
    with file.open() as fp:
        return {r["id"]: r for r in map(json.loads, fp)}


def run(args):
    ref = load_reference(args.reference) if args.reference else {}
    with ThreadPoolExecutor(max_workers=2) as pool, args.out.open("x") as out:
        # Warm model load, tokenizer, and both lanes before starting the measured epochs.
        for size in (1, 2):
            gate = threading.Barrier(size)
            jobs = [pool.submit(generate, args.base, args.model,
                                [{"role":"user","content":"List three common colors."}],
                                False, gate) for _ in range(size)]
            for job in jobs:
                job.result()
        for epoch in range(args.epoch_offset, args.epoch_offset + args.epochs):
            for profile in args.profiles:
                count, width, _ = PROFILES[profile]
                histories = [history(epoch, profile, i) for i in range(count)]
                for turn, question in enumerate(QUESTIONS):
                    for group in range(0, count, width):
                        if args.pause_ms:
                            time.sleep(args.pause_ms / 1000)
                        offset = args.server_log.stat().st_size
                        jobs = []
                        gate = threading.Barrier(width)
                        for cid in range(group, group+width):
                            ident = f"{epoch}/{profile}/{cid}/{turn}"
                            histories[cid].append({"role":"user","content":f"{question} {2+cid+turn}. Answer briefly."})
                            if ref and histories[cid] != ref[ident]["messages"]:
                                raise ValueError(f"history differs from reference for {ident}")
                            jobs.append((cid, ident, pool.submit(generate, args.base, args.model,
                                                                 histories[cid], bool(ref), gate)))
                        replies = [(c, ident, job.result()) for c,ident,job in jobs]
                        with args.server_log.open("rb") as fp:
                            fp.seek(offset)
                            trace = [line for line in fp.read().decode(errors="replace").splitlines()
                                     if "prompt rows from lane" in line or "prefix transport=" in line]
                        for cid, ident, reply in replies:
                            data = dict(id=ident, epoch=epoch, profile=profile, chat=cid, turn=turn,
                                        group=group, wave_trace=trace, messages=histories[cid], **reply)
                            if ref:
                                data["exact"] = (reply["response"]["gaudium"]["tokens"] ==
                                                  ref[ident]["response"]["gaudium"]["tokens"])
                            print(json.dumps(data), file=out, flush=True)
                            canonical = ref[ident]["content"] if ref else reply["content"]
                            histories[cid].append({"role":"assistant","content":canonical})
                print(epoch, profile, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--epoch-offset", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    run(parser.parse_args())
