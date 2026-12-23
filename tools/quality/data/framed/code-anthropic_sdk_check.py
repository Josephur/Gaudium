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
import struct
import sys
import zlib

import anthropic

from mock_server import free_port, start_server, stop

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
