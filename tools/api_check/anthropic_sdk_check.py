#!/usr/bin/env python3
"""The official Anthropic Python SDK against the server's Messages API, with no card.

    uv run --with anthropic tools/api_check/anthropic_sdk_check.py --gaudium <bin> --model-dir <dir>
    uv run --with anthropic tools/api_check/anthropic_sdk_check.py --base-url http://127.0.0.1:8090

With --gaudium the script starts `gaudium --serve --mock-engine` itself on free loopback ports (one
server without and one with an API key) for the model directory, a Qwen3.5 / 3.8 checkpoint (only its
config.json, tokenizer and chat template are read), and stops them with SIGTERM at the end. With
--base-url it checks a server that is already running (the auth checks are then skipped); against a real
engine the reply checks are structural only (--engine).

Checks: a plain and a streamed message, and that the SDK's stream accumulator rebuilds the plain one;
thinking blocks; a tool loop (tool_use, then an answer from the tool_result) plain and streamed;
count_tokens against the usage of the same request; stop_sequences and max_tokens; an image block; the
error shapes of a bad request and of a missing key. Exit status 0 when every check passed.
"""

import argparse
import base64
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

import anthropic

PASSED = 0
FAILED = 0


def check(cond, what, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  ok   {what}")
    else:
        FAILED += 1
        print(f"  FAIL {what} {detail}")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(binary, model_dir, model_id, port, extra, log):
    cmd = [binary, "--serve", "--mock-engine", "--mock-speed", "2000", "--host", "127.0.0.1",
           "--port", str(port), "--model", f"{model_id}={model_dir}", "--idle-park", "0",
           "--cache-ram", "0"] + extra
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"the server exited early ({proc.returncode}); see {log.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc
        except OSError:
            time.sleep(0.3)
    stop(proc)
    raise SystemExit(f"the server did not answer /health in 60 s; see {log.name}")


def stop(proc):
    # SIGTERM only: the server drains and exits on its own
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print(f"  note: server {proc.pid} did not exit 30 s after SIGTERM; left running")


def tiny_png(w=32, h=32, rgb=(200, 40, 40)):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


WEATHER = {
    "name": "get_weather",
    "description": "The weather in a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def text_of(msg):
    return "".join(b.text for b in msg.content if b.type == "text")


def run_checks(client, model, engine, key_url, key):
    user = [{"role": "user", "content": "Say hello."}]

    print("plain and streamed text")
    msg = client.messages.create(model=model, max_tokens=512, messages=user)
    check(msg.type == "message" and msg.role == "assistant", "a message from the assistant")
    check(msg.stop_reason == "end_turn", "stop_reason end_turn", msg.stop_reason)
    check(bool(text_of(msg)), "a text block")
    check(msg.usage.input_tokens > 0 and msg.usage.output_tokens > 0, "usage counts tokens")
    if not engine:
        check(text_of(msg).startswith("## Mock reply"), "the mock's reply", repr(text_of(msg)[:60]))
    with client.messages.stream(model=model, max_tokens=512, messages=user) as s:
        deltas = "".join(s.text_stream)
        final = s.get_final_message()
    check(text_of(final) == deltas, "the accumulated message equals its text deltas")
    if not engine:
        check(text_of(final) == text_of(msg), "the streamed message equals the plain one")
    check(final.stop_reason == msg.stop_reason, "same stop_reason streamed", final.stop_reason)

    print("thinking")
    # the Messages API asks for a budget of at least 1024 tokens, below max_tokens
    th = client.messages.create(model=model, max_tokens=2048, messages=user,
                                thinking={"type": "enabled", "budget_tokens": 1024})
    kinds = [b.type for b in th.content]
    check(kinds[:1] == ["thinking"], "the reply opens with a thinking block", kinds)
    if kinds[:1] == ["thinking"]:
        again = client.messages.create(model=model, max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 1024},
                                       messages=user + [{"role": "assistant", "content": th.content},
                                                        {"role": "user", "content": "Again."}])
        check(again.stop_reason in ("end_turn", "max_tokens"), "a thinking block sent back in history is taken")

    print("tool loop")
    q = [{"role": "user", "content": "What is the weather in Oslo?"}]
    call = client.messages.create(model=model, max_tokens=512, tools=[WEATHER], messages=q)
    uses = [b for b in call.content if b.type == "tool_use"]
    check(call.stop_reason == "tool_use" and len(uses) == 1, "stop_reason tool_use with one call",
          f"{call.stop_reason} {[b.type for b in call.content]}")
    if uses:
        u = uses[0]
        check(u.name == "get_weather" and u.id.startswith("toolu_"), "the call names the tool", f"{u.name} {u.id}")
        follow = q + [{"role": "assistant", "content": call.content},
                      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": u.id,
                                                    "content": "sunny, 21 C"}]}]
        ans = client.messages.create(model=model, max_tokens=512, tools=[WEATHER], messages=follow)
        check(ans.stop_reason == "end_turn", "the turn after the result ends", ans.stop_reason)
        if not engine:
            check("sunny, 21 C" in text_of(ans), "the answer quotes the tool result", repr(text_of(ans)[:80]))
    with client.messages.stream(model=model, max_tokens=512, tools=[WEATHER], messages=q) as s:
        events = [e.type for e in s]
        streamed = s.get_final_message()
    check("content_block_start" in events and "message_stop" in events, "a streamed call has its events")
    check([b.type for b in streamed.content] == [b.type for b in call.content],
          "the streamed call rebuilds the same blocks", [b.type for b in streamed.content])
    for kind in ("any", "tool"):
        choice = {"type": kind} if kind == "any" else {"type": "tool", "name": "get_weather"}
        forced = client.messages.create(model=model, max_tokens=512, tools=[WEATHER], tool_choice=choice,
                                        messages=q)
        check(any(b.type == "tool_use" for b in forced.content), f"tool_choice {kind} gives a call")

    print("count_tokens")
    n = client.messages.count_tokens(model=model, messages=user)
    check(n.input_tokens == msg.usage.input_tokens, "count_tokens equals the request's input tokens",
          f"{n.input_tokens} vs {msg.usage.input_tokens}")

    print("limits")
    short = client.messages.create(model=model, max_tokens=3, messages=user)
    check(short.stop_reason == "max_tokens", "max_tokens ends the reply", short.stop_reason)
    if not engine:
        stopped = client.messages.create(model=model, max_tokens=512, messages=user, stop_sequences=["engine"])
        check(stopped.stop_reason == "stop_sequence" and stopped.stop_sequence == "engine",
              "a stop sequence ends the reply", f"{stopped.stop_reason} {stopped.stop_sequence}")
        check("engine" not in text_of(stopped), "the stop sequence is not in the text")

    print("image")
    png = base64.b64encode(tiny_png()).decode()
    img = client.messages.create(model=model, max_tokens=256, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}},
        {"type": "text", "text": "What colour is this?"}]}])
    check(img.stop_reason in ("end_turn", "max_tokens") and bool(text_of(img)), "an image block is taken")
    if not engine:
        check("one image" in text_of(img), "the image reached the engine", repr(text_of(img)[:120]))

    print("errors")
    try:
        client.messages.create(model=model, max_tokens=16, messages=[])
        check(False, "an empty message list is refused")
    except anthropic.BadRequestError as e:
        check(e.status_code == 400 and e.body.get("type") == "error", "a bad request is a 400 error object",
              e.body)
    if key_url:
        bad = anthropic.Anthropic(base_url=key_url, api_key="wrong", max_retries=0)
        try:
            bad.messages.create(model=model, max_tokens=8, messages=user)
            check(False, "a wrong key is refused")
        except anthropic.AuthenticationError as e:
            check(e.status_code == 401, "a wrong key is a 401", e.status_code)
        good = anthropic.Anthropic(base_url=key_url, api_key=key, max_retries=0)
        check(good.messages.create(model=model, max_tokens=8, messages=user).type == "message",
              "the right key is taken")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaudium", help="the gaudium binary: start mock-engine servers for the check")
    ap.add_argument("--model-dir", help="with --gaudium: a Qwen3.5 / 3.8 checkpoint directory")
    ap.add_argument("--model", default="Qwen3.8-27B", help="the model id to ask for")
    ap.add_argument("--base-url", help="check a running server instead")
    ap.add_argument("--api-key", default="unused", help="the key for --base-url")
    ap.add_argument("--engine", action="store_true", help="a real engine: structural reply checks only")
    ap.add_argument("--log", default="anthropic_sdk_check.log", help="the servers' log (with --gaudium)")
    a = ap.parse_args()
    procs = []
    try:
        if a.gaudium:
            if not a.model_dir:
                ap.error("--gaudium needs --model-dir")
            key = "k-test"
            log = open(a.log, "w")
            p1, p2 = free_port(), free_port()
            procs.append(start_server(a.gaudium, a.model_dir, a.model, p1, [], log))
            procs.append(start_server(a.gaudium, a.model_dir, a.model, p2, ["--api-key", key], log))
            base, key_url, api_key = f"http://127.0.0.1:{p1}", f"http://127.0.0.1:{p2}", "unused"
        elif a.base_url:
            base, key_url, key, api_key = a.base_url, None, None, a.api_key
        else:
            ap.error("give --gaudium and --model-dir, or --base-url")
        client = anthropic.Anthropic(base_url=base, api_key=api_key, max_retries=0, timeout=600)
        run_checks(client, a.model, a.engine, key_url, key)
    finally:
        for p in procs:
            stop(p)
    print(f"{PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
