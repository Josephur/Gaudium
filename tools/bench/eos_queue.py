"""Matched pairs of streaming requests for the Qwen EOS scheduling experiment."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import urllib.request


def stream(url, model, content, limit, first_chunk):
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "stream": True, "temperature": 0, "seed": 2026, "max_tokens": limit,
            "cache_prompt": False, "gaudium_return_tokens": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic_ns()
    first = last = None
    details = reason = None
    answer = []
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    last = time.monotonic_ns()
                    answer.append(text)
                    if first is None:
                        first = last
                        first_chunk.set()
                reason = choice.get("finish_reason") or reason
            details = event.get("gaudium") or details
    end = time.monotonic_ns()
    if first is None or not details or not details.get("tokens"):
        raise RuntimeError(f"missing content or terminal token array: {details}")
    return dict(start_ns=start, first_ns=first, last_ns=last, end_ns=end, reason=reason,
                text="".join(answer), client_ttft_ms=(first-start)/1e6,
                answer_ms=(last-start)/1e6, response_ms=(end-start)/1e6, engine=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('model')
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeats', type=int, default=6)
    args = parser.parse_args()
    img = base64.b64encode(args.image.read_bytes()).decode()
    workloads = {
        "text": ("Explain why a triangle has three sides in two sentences.", 128),
        "vision": ([{"type": "text", "text": "Name the color and shape of each object in exactly one short sentence."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,"+img}}], 128),
        "long": ("Write a detailed 2000-word story about a botanist on a remote island.", 384),
    }
    with ThreadPoolExecutor(2) as pool, args.output.open('x') as out:
        for repeat in range(args.repeats+1):
            for label, (prompt, cap) in workloads.items():
                first = threading.Event()
                prior = pool.submit(stream, args.url, args.model, prompt, cap, first)
                while not first.wait(0.1):
                    if prior.done():
                        prior.result()
                        raise RuntimeError("prior response finished without visible content")
                successor = stream(args.url, args.model, "Name the four seasons in order.", 64, threading.Event())
                a = prior.result()
                row = dict(workload=label, repeat=repeat, warmup=repeat==0, prior=a, successor=successor)
                out.write(json.dumps(row)+"\n")
                out.flush()
                if label in ("text", "vision") and a["reason"] != "stop":
                    raise RuntimeError(f"{label} predecessor did not reach EOS")
                if successor["start_ns"] >= a["last_ns"] or successor["engine"]["queued_ms"] <= 1:
                    raise RuntimeError("successor did not queue behind a generating request")


if __name__ == "__main__":
    main()
