#!/usr/bin/env python3
"""Check over HTTP that every request feature works on one served model (docs/api-checks.md).

    request_features.py --url http://127.0.0.1:8080 --model ID [--audio clip.wav --audio-word WORD] [--out r.json]
    request_features.py --url ... --model ID --log server.log -- gaudium --serve ...     # starts and stops that server

Each check proves the effect of a field, not just HTTP 200: a penalised reply must differ from the plain one and equal the
same request without speculation, a banned token must be absent, a schema reply must parse. Results:

  works         the field has its documented effect
  refused       a 400 that says why
  missing       the server says it does not offer it (/props, `gaudium.ignored`)
  inapplicable  the model itself has no such thing (no audio part, no effort levels in its template)
  broken        a wrong reply, a silently dropped field, a crash, a 5xx

`~` before the method means that a drafter is loaded and the request ran without it. Standard library only.
"""
import argparse
import base64
import concurrent.futures
import http.client
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import traceback
import urllib.parse
import zlib


class Refused(Exception):
    pass


class Missing(Exception):
    pass


class Inapplicable(Exception):
    pass


class Broken(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Broken(why)


# ---- pictures: seven-segment numbers, so no image library and no font is needed ----
SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
            "8": "abcdefg", "9": "abcdfg"}
# (The checks draw no 7. Here it is a 1 with one more bar: Qwen4 takes it for a 1 with up to 10 %, and in a video, like
# Qwen3.6, always. It reads the other digits with certainty, so a wrong one is the engine's.)


def number_png(text, scale=8):
    w, h = (12 * len(text) + 8) * scale, 28 * scale
    rows = [bytearray(b"\xff" * (3 * w)) for _ in range(h)]
    boxes = {"a": (1, 0, 8, 2), "b": (7, 1, 9, 10), "c": (7, 10, 9, 19), "d": (1, 18, 8, 20), "e": (0, 10, 2, 19),
             "f": (0, 1, 2, 10), "g": (1, 9, 8, 11)}
    for i, ch in enumerate(text):
        for s in SEGMENTS[ch]:
            x0, y0, x1, y1 = boxes[s]
            for y in range((y0 + 4) * scale, (y1 + 4) * scale):
                a, b = (12 * i + 5 + x0) * scale, (12 * i + 5 + x1) * scale
                rows[y][3 * a:3 * b] = b"\x10\x10\x60" * (b - a)
    return png(b"".join(rows), w, h)


def png(rgb, w, h):
    raw = b"".join(b"\0" + rgb[3 * w * y:3 * w * (y + 1)] for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def data_url(data, kind="image/png"):
    return f"data:{kind};base64," + base64.b64encode(data).decode()


def image(text, scale=16):
    """A number of four digits is 896x448. At half that size the original Qwen3.6 misreads several of them itself."""
    return {"type": "image_url", "image_url": {"url": data_url(number_png(text, scale))}}


def user(*parts):
    if len(parts) == 1 and isinstance(parts[0], str):
        return [{"role": "user", "content": parts[0]}]
    return [{"role": "user", "content": [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]}]


# ---- the client ----
class Client:
    def __init__(self, url, model, timeout, key=None):
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.model, self.timeout = u.hostname, u.port or 80, model, timeout
        self.headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
        self.methods, self.drafter, self.think_kw = [], False, {}
        self.slots = 1
        self.seen = []      # methods of the running check
        # a model that always reasons: its lowest reasoning_effort, and the tokens an answer gets more for the reasoning
        self.effort, self.room = None, 0

    def open(self, path, body=None, timeout=None):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), self.headers)
        return c, c.getresponse()

    def raw(self, path, body=None, timeout=None):
        c, r = self.open(path, body, timeout)
        try:
            data = r.read()
        finally:
            c.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data.decode(errors="replace")

    def call(self, path, body=None, timeout=None):
        status, o = self.raw(path, body, timeout)
        self.judge(status, o)
        return o

    @staticmethod
    def judge(status, o):
        if status != 200:
            e = o.get("error", o) if isinstance(o, dict) else o
            text = e.get("message", str(e)) if isinstance(e, dict) else str(e)
            raise (Refused if status == 400 else Broken)(("" if status == 400 else f"HTTP {status}: ") + text[:400])

    def body(self, messages, fields):
        if isinstance(messages, str):
            messages = user(messages)
        b = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 48, "gaudium_return_tokens": True,
             "chat_template_kwargs": {"enable_thinking": False}}
        b.update(fields)
        if self.effort and b["chat_template_kwargs"] == {"enable_thinking": False}:
            b["chat_template_kwargs"] = None
            b.setdefault("reasoning_effort", self.effort)
            # (the story is only compared token by token, and the exact lengths of the others below are the check's own)
            if messages != user(STORY) and b["max_tokens"] > 12 and not {"ignore_eos", "gaudium_loop_guard"} & set(fields):
                b["max_tokens"] += self.room
        if b["chat_template_kwargs"]:
            # a fixed day: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day
            b["chat_template_kwargs"] = {"current_date": "2026-12-24", **b["chat_template_kwargs"]}
        return {k: v for k, v in b.items() if v is not None}

    def learn_thinking(self):
        """Whether the model can answer without reasoning. If not, the checks ask for its lowest effort."""
        status, o = self.raw("/apply-template", self.body("Say hello.", {}))
        if status != 400 or "enable_thinking" not in str(o):
            return
        levels = (self.call("/props?model=" + urllib.parse.quote(self.model, safe="")).get("chat_template_caps") or {}).get("reasoning_effort_levels")
        need(levels, f"no reasoning can be switched off, and /props names no reasoning_effort_levels: {str(o)[:200]}")
        self.effort, self.room = levels[0], 1024

    def note(self, o, body):
        g = o.get("gaudium") or {}
        self.seen.append(str(g.get("method", "?")))
        lost = [i for i in g.get("ignored") or [] if i.split(" ")[0] in body or i.split(" ")[0] == "image"]
        if lost:
            raise Missing("ignored: " + "; ".join(lost)[:300])

    def chat(self, messages, **fields):
        """A finished reply as a Reply. Streams when `stream` is set, and then checks the stream's own form."""
        b = self.body(messages, fields)
        if not b.get("stream"):
            o = self.call("/v1/chat/completions", b)
            self.note(o, b)
            return Reply(o)
        c, r = self.open("/v1/chat/completions", b)
        try:
            if r.status != 200:
                data = r.read()
                try:
                    data = json.loads(data)
                except ValueError:
                    data = data.decode(errors="replace")
                self.judge(r.status, data)
            events, done = [], False
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                need(not done, "data after [DONE]")
                if line[5:].strip() == b"[DONE]":
                    done = True
                    continue
                e = json.loads(line[5:])
                need("error" not in e, f"stream error: {e.get('error')}")
                events.append(e)
            need(done and events, "the stream has no [DONE]")
        finally:
            c.close()
        out = Reply(join(events))
        out.events = events
        self.note(out.o, b)
        return out

    def k0(self, messages, **fields):
        """The same request without speculation, or None on a model that offers no such choice."""
        if "0" not in self.methods or not self.drafter:
            return None
        keep = list(self.seen)
        out = self.chat(messages, **{**fields, "gaudium_method": "0"})
        self.seen = keep
        return out


def join(events):
    """The final event with the streamed pieces put together as a finished reply has them."""
    parts = {}
    for e in events:
        for c in e.get("choices", []):
            p = parts.setdefault(c["index"], {"content": "", "reasoning_content": "", "tool_calls": [], "finish": None, "lp": []})
            d = c.get("delta", {})
            p["content"] += d.get("content") or ""
            p["reasoning_content"] += d.get("reasoning_content") or ""
            for t in d.get("tool_calls") or []:
                while len(p["tool_calls"]) <= t["index"]:
                    p["tool_calls"].append({"function": {"name": "", "arguments": ""}})
                f = p["tool_calls"][t["index"]]["function"]
                f["name"] += t.get("function", {}).get("name") or ""
                f["arguments"] += t.get("function", {}).get("arguments") or ""
            p["lp"] += (c.get("logprobs") or {}).get("content") or []
            p["finish"] = c.get("finish_reason") or p["finish"]
    o = dict(events[-1])
    o["choices"] = [{"index": i, "finish_reason": p["finish"], "logprobs": {"content": p["lp"]} if p["lp"] else None,
                     "message": {k: p[k] for k in ("content", "reasoning_content", "tool_calls")}} for i, p in sorted(parts.items())]
    return o


class Reply:
    def __init__(self, o):
        self.o = o
        c = o["choices"][0]
        m = c["message"]
        self.text, self.reasoning = m.get("content") or "", m.get("reasoning_content") or ""
        self.calls, self.finish = [t["function"] for t in m.get("tool_calls") or []], c.get("finish_reason")
        self.logprobs = (c.get("logprobs") or {}).get("content") or []
        self.g, self.timings, self.usage = o.get("gaudium") or {}, o.get("timings") or {}, o.get("usage") or {}
        self.ids = self.g.get("tokens") or []
        self.events = []

    def same(self, other, what):
        """Token for token, and the same words outside a stream."""
        if other is None or self.ids == other.ids:
            return
        n = next((i for i, (a, b) in enumerate(zip(self.ids, other.ids)) if a != b), min(len(self.ids), len(other.ids)))
        raise Broken(f"differs from {what} at token {n} of {len(self.ids)}/{len(other.ids)}: {self.text[:60]!r} / {other.text[:60]!r}")


# ---- the checks ----
STORY = "Write a short story about a lighthouse keeper who finds a map."
REPEAT = "Write the word apple thirty times in a row, separated by single spaces, and nothing else."
COUNT = "Count from 1 to 20, separated by commas, and write nothing else."
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["name", "legs", "wild", "colours"], "properties": {
    "name": {"type": "string"}, "legs": {"type": "integer"}, "wild": {"type": "boolean"},
    "colours": {"type": "array", "items": {"type": "string", "enum": ["black", "white", "orange", "grey"]}, "minItems": 1, "maxItems": 3}}}
FORMAT = {"type": "json_schema", "json_schema": {"name": "animal", "strict": True, "schema": SCHEMA}}
ANIMAL = "Describe a tiger. Answer in JSON with name, legs, wild and colours."
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather now in a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["city", "unit"], "additionalProperties": False}}}
STRICT = {"type": "function", "function": {**WEATHER["function"], "strict": True}}
ASK_WEATHER = "What is the weather in Paris right now, in celsius? Use the tool."
CHECKS = []


def check(name):
    def add(f):
        CHECKS.append((name, f))
        return f
    return add


def animal(text):
    try:
        v = json.loads(text)
    except ValueError:
        raise Broken(f"not JSON ({len(text)} characters): {text[:120]!r} ... {text[-80:]!r}") from None
    need(isinstance(v, dict) and set(v) == set(SCHEMA["required"]) and isinstance(v["name"], str) and type(v["legs"]) is int
         and type(v["wild"]) is bool and 1 <= len(v["colours"]) <= 3
         and set(v["colours"]) <= {"black", "white", "orange", "grey"}, f"outside the schema: {text[:120]!r}")


def near_greedy(c, what, **fields):
    """A sampler cut down to the best token: the greedy reply, up to the first exact tie (either token is right there)."""
    r, g = c.chat(STORY, **fields), c.chat(STORY, logprobs=True, top_logprobs=5)
    for i, (a, b) in enumerate(zip(r.ids, g.ids)):
        if a != b:
            top = g.logprobs[i]["top_logprobs"]
            need(top[1]["logprob"] == top[0]["logprob"], f"{what} differs from the greedy reply at token {i}, which is no tie")
            return
    need(len(r.ids) == len(g.ids), f"{what} ends elsewhere than the greedy reply")


def effect(c, plain, messages, what, **fields):
    """The field changes the reply, and the reply is the one without speculation."""
    r = c.chat(messages, **fields)
    need(r.ids != plain.ids, f"{what} changes nothing: dropped silently?")
    r.same(c.k0(messages, **fields), "the run without speculation")
    return r


@check("greedy")
def greedy(c):
    a, b = c.chat(STORY, max_tokens=96), c.chat(STORY, max_tokens=96)
    a.same(b, "its repeat")
    a.same(c.k0(STORY, max_tokens=96), "the run without speculation")
    need(a.g.get("sampling", {}).get("greedy"), "not reported as greedy")
    need(len(a.text + a.reasoning) > 100, f"short reply {a.text!r}")


@check("seeded sampling")
def seeded(c):
    f = dict(temperature=1.0, seed=11, max_tokens=64)
    a = c.chat(STORY, **f)
    a.same(c.chat(STORY, **f), "its repeat")
    a.same(c.k0(STORY, **f), "the run without speculation")
    need(a.ids != c.chat(STORY, **{**f, "seed": 12}).ids, "another seed gives the same reply")
    r = c.chat(STORY, temperature=1.0, max_tokens=64)
    r.same(c.chat(STORY, temperature=1.0, max_tokens=64, seed=r.g["sampling"]["seed"]), "a replay of the reported seed")


@check("temperature")
def temperature(c):
    f = dict(seed=5, max_tokens=48, top_p=1.0, top_k=0)
    cold, hot = c.chat(STORY, temperature=0.05, **f), c.chat(STORY, temperature=1.4, **f)
    need(cold.ids != hot.ids, "0.05 and 1.4 give the same reply")
    hot.same(c.k0(STORY, temperature=1.4, **f), "the run without speculation")


@check("top_p")
def top_p(c):
    f = dict(temperature=1.4, seed=5, max_tokens=48, top_k=0)
    plain = c.chat(STORY, top_p=1.0, **f)
    effect(c, plain, STORY, "top_p 0.5", top_p=0.5, **f)
    near_greedy(c, "top_p near 0", top_p=1e-6, **f)


@check("top_k")
def top_k(c):
    f = dict(temperature=1.4, seed=5, max_tokens=48, top_p=1.0)
    near_greedy(c, "top_k 1", top_k=1, **f)
    f = dict(f, temperature=1.9, max_tokens=120)
    r = effect(c, c.chat(STORY, top_k=0, **f), STORY, "top_k 3", top_k=3, **f)
    lp = c.chat(STORY, top_k=3, logprobs=True, top_logprobs=5, **f)
    lp.same(r, "the reply without log probabilities")
    # (a model's own min_p can leave fewer than three)
    bad = [t["token"] for t in lp.logprobs if t["logprob"] < sorted((x["logprob"] for x in t["top_logprobs"]), reverse=True)[:3][-1] - 1e-4]
    need(not bad, f"tokens outside the best three: {bad[:5]}")


@check("min_p")
def min_p(c):
    f = dict(temperature=1.4, seed=5, max_tokens=48, top_p=1.0, top_k=0)
    effect(c, c.chat(STORY, **f), STORY, "min_p 0.3", min_p=0.3, **f)
    near_greedy(c, "min_p 1", min_p=1.0, **f)


def penalty(name, value):
    def run(c):
        r = effect(c, c.chat(STORY, max_tokens=120), STORY, name, max_tokens=120, **{name: value})
        c.chat(STORY, max_tokens=120, stream=True, **{name: value}).same(r, "the reply that is not streamed")
        if name == "frequency_penalty":     # grows with every repeat, so it ends any run of one word
            t = c.chat(REPEAT, max_tokens=80, **{name: value}).text
            need("apple " * 28 not in t, f"still repeats: {t[:80]!r}")
        f = dict(temperature=0.9, seed=3, **{name: value})
        c.chat(STORY, **f).same(c.k0(STORY, **f), "the sampled run without speculation")
    CHECKS.append((name, run))


penalty("presence_penalty", 2.0)
penalty("frequency_penalty", 2.0)
penalty("repetition_penalty", 1.6)


@check("logit_bias")
def logit_bias(c):
    plain = c.chat(STORY)
    banned = sorted(set(plain.ids))[:3] + [plain.ids[0]]
    r = effect(c, plain, STORY, "a ban", logit_bias={str(t): -100 for t in banned})
    need(not set(banned) & set(r.ids), "a banned token is in the reply")
    t = c.call("/tokenize", {"model": c.model, "content": " banana"})["tokens"][-1]
    r = c.chat(STORY, logit_bias={str(t): 100}, max_tokens=12)
    need(set(r.ids) == {t}, f"+100 does not force the token: {r.ids}")


@check("json schema")
def json_schema(c):
    f = dict(response_format=FORMAT, max_tokens=200)
    r = c.chat(ANIMAL, **f)
    animal(r.text)
    r.same(c.k0(ANIMAL, **f), "the run without speculation")
    s = c.chat(ANIMAL, temperature=1.2, seed=4, stream=True, **f)
    animal(s.text)
    s.same(c.k0(ANIMAL, temperature=1.2, seed=4, **f), "the sampled run without speculation")
    # a request that does not ask for JSON: only the grammar can make this one
    animal(c.chat("Tell me about the tiger in one sentence.", **f).text)


@check("json schema after thinking")
def json_thinking(c):
    r = c.chat(ANIMAL, response_format=FORMAT, max_tokens=3000, chat_template_kwargs={"enable_thinking": True})
    need(r.finish == "stop", f"ended with {r.finish}")
    animal(r.text)


@check("json object")
def json_object(c):
    r = c.chat("What are the capital and the currency of Italy? Answer with a JSON object with the keys capital and currency.", response_format={"type": "json_object"}, max_tokens=300)
    try:
        need("Rom" in str(json.loads(r.text)["capital"]), f"wrong answer {r.text!r}")
    except ValueError:
        raise Broken(f"not JSON: {r.text[:120]!r}") from None


def weather_call(r):
    need(r.calls, f"no tool call: {r.text[:120]!r}")
    need(r.calls[0]["name"] == "get_weather" and r.finish == "tool_calls", f"{r.calls[0]['name']}, finish {r.finish}")
    try:
        a = json.loads(r.calls[0]["arguments"])
    except ValueError:
        raise Broken(f"arguments are not JSON: {r.calls[0]['arguments'][:120]!r}") from None
    need("paris" in str(a.get("city", "")).lower(), f"arguments {a}")
    return a


@check("tool calls")
def tools(c):
    f = dict(tools=[WEATHER], max_tokens=400)
    r = c.chat(ASK_WEATHER, **f)
    weather_call(r)
    r.same(c.k0(ASK_WEATHER, **f), "the run without speculation")
    weather_call(c.chat(ASK_WEATHER, stream=True, **f))
    turn = user(ASK_WEATHER) + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": r.calls[0]}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temperature\": 31, \"sky\": \"clear\"}"}]
    need("31" in c.chat(turn, **f).text, "the tool's result is not in the answer")
    need(not c.chat(ASK_WEATHER, tool_choice="none", **f).calls, "a call with tool_choice none")


@check("tool_choice required / named")
def tool_choice(c):
    f = dict(tools=[WEATHER], max_tokens=400)
    weather_call(c.chat("Paris, celsius.", tool_choice="required", **f))
    weather_call(c.chat("Paris, celsius.", tool_choice={"type": "function", "function": {"name": "get_weather"}}, **f))


@check("strict tools")
def strict_tools(c):
    f = dict(tools=[STRICT], max_tokens=400)
    r = c.chat(ASK_WEATHER, **f)
    a = weather_call(r)
    need(set(a) == {"city", "unit"} and a["unit"] in ("celsius", "fahrenheit"), f"outside the schema: {a}")
    r.same(c.k0(ASK_WEATHER, **f), "the run without speculation")


@check("logprobs")
def logprobs(c):
    plain = c.chat(STORY)
    r = c.chat(STORY, logprobs=True, top_logprobs=5)
    r.same(plain, "the reply without log probabilities")
    need(len(r.logprobs) == len(r.ids), f"{len(r.logprobs)} rows for {len(r.ids)} tokens")
    for t in r.logprobs:
        top = [x["logprob"] for x in t["top_logprobs"]]
        need(len(top) == 5 and all(x <= 0 for x in top) and top == sorted(top, reverse=True), f"bad row {t}")
        need(abs(t["logprob"] - top[0]) < 1e-3, f"the greedy token {t['token']!r} is not the best one")
    f = dict(temperature=0.9, seed=8)
    s = c.chat(STORY, logprobs=True, top_logprobs=2, stream=True, **f)
    s.same(c.chat(STORY, **f), "the sampled reply without log probabilities")
    need(len(s.logprobs) == len(s.ids), f"streamed: {len(s.logprobs)} rows for {len(s.ids)} tokens")


@check("n > 1")
def choices(c):
    f = dict(temperature=1.0, max_tokens=40)
    o = c.chat(STORY, n=3, seed=21, **f).o
    need([x["index"] for x in o["choices"]] == [0, 1, 2], "not three choices")
    each = o["gaudium"]["choices"]
    need(len({tuple(x["tokens"]) for x in each}) == 3, "the choices are equal")
    for x in each[:2]:
        need(c.chat(STORY, seed=x["seed"], **f).ids == x["tokens"], f"choice with seed {x['seed']} is not that request alone")
    r = c.chat(STORY, n=2, stream=True)
    need(len(r.o["choices"]) == 2 and r.o["choices"][0]["message"]["content"] == r.o["choices"][1]["message"]["content"], "greedy choices differ")
    c.chat(ANIMAL, n=2, seed=2, response_format=FORMAT, temperature=1.0, max_tokens=200, presence_penalty=0.2)


@check("ignore_eos")
def ignore_eos(c):
    # A short greedy reply supplies a real end token even on a model with
    # several chat terminators. The longer run must keep that exact prefix.
    ask = "Reply with just the word OK."
    settings = dict(max_tokens=96, cache_prompt=False, gaudium_loop_guard=False)
    plain = c.chat(ask, **settings)
    need(plain.finish == "stop" and 0 < len(plain.ids) < 96, "control did not reach a model end token")
    c.chat(ask, **settings, ignore_eos=False).same(plain, "implicit EOS handling")
    body = c.body(ask, settings)
    body["ignore_eos"] = None
    unset = Reply(c.call("/v1/chat/completions", body))
    unset.same(plain, "the reply with ignore_eos omitted")
    need(unset.finish == plain.finish, "null changed the finish reason")
    settings["ignore_eos"] = True
    continued = c.chat(ask, **settings)
    need(continued.ids[:len(plain.ids)] == plain.ids, "the run changed before the end token")
    continued.same(c.k0(ask, **settings), "the run without drafts")
    stream = c.chat(ask, **settings, stream=True)
    stream.same(continued, "the non-streamed reply")
    for r in (continued, stream):
        need(r.finish == "length" and len(r.ids) == r.usage["completion_tokens"] == 96,
             f"expected 96 tokens, got {len(r.ids)} with finish reason {r.finish}")
    for bad in ("yes", 1):
        body = c.body(ask, {})
        body["ignore_eos"] = bad
        status, error = c.raw("/v1/chat/completions", body)
        need(status == 400 and "ignore_eos" in str(error), f"invalid ignore_eos {bad!r} returned {status}")
    return f"continued past token {len(plain.ids)} to 96, {continued.timings.get('draft_n', 0)} proposals"


@check("stop strings")
def stop(c):
    word = "13"
    for f in ({}, {"stream": True}, {"presence_penalty": 0.01}):
        f = dict(f, max_tokens=80)
        plain = c.chat(COUNT, **f)
        if word in plain.reasoning:
            # (a stop string is matched on the raw reply: it ends one in its reasoning, which has to end there exactly)
            r = c.chat(COUNT, stop=word, **f)
            want = plain.reasoning[:plain.reasoning.index(word)]
            need(r.finish == "stop" and not r.text and r.reasoning.strip() == want.strip(), f"{f}, in the reasoning: {r.finish}, {r.reasoning!r}, {r.text!r} for {want!r}")
            # and in the answer: a thought too short to write the whole answer down in
            f["thinking_budget_tokens"] = 8
            plain = c.chat(COUNT, **f)
        need(word in plain.text and word not in plain.reasoning, f"unexpected reply {plain.text!r}, reasoning {plain.reasoning!r}")
        r = c.chat(COUNT, stop=["zebra", word] if len(f) > 1 else word, **f)
        want = plain.text[:plain.text.index(word)]
        need(r.finish == "stop" and r.text.rstrip() == want.rstrip(), f"{f}, stop {word!r}: {r.finish}, {r.text!r} for {want!r}")


@check("streaming")
def streaming(c):
    for f in ({}, {"temperature": 0.8, "seed": 9}):
        a, s = c.chat(STORY, max_tokens=96, **f), c.chat(STORY, max_tokens=96, stream=True, **f)
        s.same(a, "the reply that is not streamed")
        need(s.text == a.text, f"the text differs: {s.text[-60:]!r}, {a.text[-60:]!r}")
        count = lambda r: (r.finish, r.usage["prompt_tokens"], r.usage["completion_tokens"])
        need(count(s) == count(a), f"finish reason or usage differ: {count(s)}, {count(a)}")
        need(len(s.events) > 5, f"only {len(s.events)} chunks")
        n = [e["timings"]["predicted_n"] for e in s.events if "predicted_n" in e.get("timings", {})]
        need(n == sorted(n) and n and n[-1] == len(s.ids), "the running token count is wrong")


@check("prompt progress")
def progress(c):
    r = c.chat(long_text(400, "P") + "Summarise.", stream=True, return_progress=True, max_tokens=4, cache_prompt=False)
    seen = [e["prompt_progress"] for e in r.events if "prompt_progress" in e]
    if not seen:
        raise Missing("no chunk reports how much of the prompt is read")
    # (the first chunk may come before anything is read)
    if all(p["processed"] <= p["cache"] for p in seen):
        raise Missing(f"no chunk tells how much of the prompt is read: {seen[-3:]}")
    done = [p["processed"] for p in seen]
    need(done == sorted(done) and done[-1] <= seen[-1]["total"] == r.usage["prompt_tokens"], f"wrong counts: {seen[-3:]}")


SUM = "What is 17 * 23? Give the number."
TRAIN = "A train leaves at 14:35 and drives 3 hours 50 minutes. When does it arrive? Think it through carefully."


@check("thinking on")
def think_on(c):
    for ask, answer in ((SUM, "391"), (TRAIN, "25")):       # a small model may answer an easy question at once
        r = c.chat(ask, max_tokens=4000, chat_template_kwargs={"enable_thinking": True})
        need(answer in r.text and r.finish == "stop", f"{r.finish}: {r.text[:100]!r}")
        if r.reasoning:
            return
    raise Missing("no reasoning_content with enable_thinking true")


@check("thinking off")
def think_off(c):
    if c.effort:
        raise Inapplicable(f"the model always reasons, its lowest reasoning_effort is {c.effort!r}")
    r = c.chat(SUM, max_tokens=4000)
    need("391" in r.text, f"wrong answer {r.text[:100]!r}")
    if r.reasoning:
        raise Missing(f"still reasons with enable_thinking false ({len(r.reasoning)} characters)")


@check("thinking budget")
def budget(c):
    f = dict(max_tokens=2000, thinking_budget_tokens=24, chat_template_kwargs={"enable_thinking": True})
    for extra in ({}, {"stream": True}, {"presence_penalty": 0.1}, {"temperature": 0.7, "seed": 1}):
        r = c.chat(TRAIN, **f, **extra)
        t = r.g.get("thinking") or {}
        need(t.get("cap") == 24, f"{extra}: the reply reports no budget: {t}")
        need(t.get("forced_close") or t.get("reasoning_tokens", 99) <= 24, f"{extra}: budget not kept: {t}")
        need(r.text.strip(), f"{extra}: no answer after the budget")


@check("reasoning_effort")
def effort(c):
    a = c.call("/apply-template", c.body(SUM, {"reasoning_effort": "low", "chat_template_kwargs": None}))["prompt"]
    b = c.call("/apply-template", c.body(SUM, {"reasoning_effort": "high", "chat_template_kwargs": None}))["prompt"]
    if a == b:
        raise Inapplicable("low and high render the same prompt: the model's template has no levels")


def modality(c, kind):
    p = c.call("/props?model=" + urllib.parse.quote(c.model, safe=""))
    if not (p.get("modalities") or {}).get(kind):
        try:
            with open(p["model_path"] + "/config.json") as f:
                part = json.load(f).get(kind + "_config")
        except (OSError, KeyError, ValueError):     # a server on another machine
            part = True
        raise Missing(f"/props offers no {kind}") if part else Inapplicable(f"the model has no {kind} part")
    return p


@check("image")
def images(c):
    modality(c, "vision")
    q = "Which number does the picture show? Answer with the digits only."
    ask = user(image("4826"), q)
    r = c.chat(ask)
    need("4826" in r.text, f"read {r.text[:60]!r}")
    r.same(c.k0(ask), "the run without speculation")
    two = c.chat(user(image("382"), image("956"), "Write both numbers, first picture first, separated by a space."))
    need("382" in two.text and "956" in two.text, f"two pictures: {two.text[:60]!r}")


@check("images alone and together")
def image_rows(c):
    """An image has the same rows whatever is encoded along with it. The server keeps those of the last request, so the
    second time only the later pictures are encoded: every log probability has to be the same number."""
    modality(c, "vision")
    small = lambda n: image(n, 8)       # so that they share a run
    ask, seen = user(small("4826"), small("382"), small("60482"), "Write the numbers in order, separated by spaces."), []
    for before in ("956", "4826"):
        c.chat(user(small(before), "Which number does the picture show?"), max_tokens=2, cache_prompt=False)
        r = c.chat(ask, max_tokens=16, logprobs=True, top_logprobs=20, cache_prompt=False)
        seen.append([[(t["token"], t["logprob"]) for t in [row, *row["top_logprobs"]]] for row in r.logprobs])
    one, two = seen
    need(one and one == two, f"other values from token {next((i for i, (a, b) in enumerate(zip(one, two)) if a != b), len(one))} of {len(one)} on")


@check("image + sampling, penalties, schema, logprobs, stream")
def image_mix(c):
    modality(c, "vision")
    ask = user(image("4826"), "Which number does the picture show?")
    num = {"type": "json_schema", "json_schema": {"name": "n", "schema": {
        "type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"], "additionalProperties": False}}}
    r = c.chat(ask, response_format=num)
    need(json.loads(r.text) == {"number": 4826}, f"schema: {r.text!r}")
    for f in ({"temperature": 0.5, "seed": 2}, {"presence_penalty": 0.3}, {"logprobs": True, "top_logprobs": 2}, {"stream": True}):
        r = c.chat(ask, **f)
        need("4826" in r.text, f"{f}: {r.text[:60]!r}")


@check("image, follow-up turn")
def image_turn(c):
    modality(c, "vision")
    ask = user(image("60482"), "Which number does the picture show? Answer with the digits only.")
    a = c.chat(ask)
    r = c.chat(ask + [{"role": "assistant", "content": a.text}] + user("Now write only the last digit of that number."))
    need("2" in r.text and "60482" not in r.text, f"read {r.text[:60]!r}")


@check("video (frames)")
def video(c):
    p = modality(c, "vision")
    if (p.get("modalities") or {}).get("video") is False:
        raise Missing("/props offers no video")
    # (as large as `image` draws them)
    clip = {"type": "video", "video": {"frames": [data_url(number_png(n, 16)) for n in ("24", "24", "58", "58", "35", "35")], "fps": 1}}
    r = c.chat(user(clip, "The video shows three different numbers, one after the other. List them in order."), max_tokens=120)
    need(all(n in r.text for n in ("24", "58", "35")), f"read {r.text[:400]!r} ({r.finish})")


@check("video and JPEG files")
def video_files(c):
    """A file gives what its pictures give when they are sent one by one: every log probability is the same number, whether
    the processor or the card decodes it. The files are those of make_video_clips.py."""
    p = modality(c, "vision")
    if (p.get("modalities") or {}).get("video") is False:
        raise Missing("/props offers no video")
    if not c.videos:
        raise Missing("left out: no --videos folder given")
    read = lambda path: open(os.path.join(c.videos, path), "rb").read()
    names = sorted(n for n in os.listdir(c.videos) if n.endswith((".mp4", ".webm")))
    need(names, f"no clip in {c.videos}")
    done, refused = [], []
    for name in names:
        def ask(v):
            r = c.chat(user({"type": "video", "video": v}, "The video shows three different numbers, one after the other. List them in order."),
                       max_tokens=120, logprobs=True, top_logprobs=20, cache_prompt=False)
            return r, [[(t["token"], t["logprob"]) for t in [row, *row["top_logprobs"]]] for row in r.logprobs]
        try:
            r, got = ask(data_url(read(name), "video/" + name.rsplit(".", 1)[1]))
        except Refused as e:        # a format this server has switched off, or has no decoder for
            refused.append(f"{name}: {e}")
            continue
        need(all(n in r.text for n in ("24", "58", "35")), f"{name}: read {r.text[:200]!r} ({r.finish})")
        folder = name.rsplit(".", 1)[0]
        if os.path.isdir(os.path.join(c.videos, folder)):
            pictures = sorted(os.listdir(os.path.join(c.videos, folder)))
            _, same = ask({"frames": [data_url(read(os.path.join(folder, f))) for f in pictures], "fps": 4})
            need(got and got == same, f"{name}: other values than its pictures give from token "
                 f"{next((i for i, (a, b) in enumerate(zip(got, same)) if a != b), min(len(got), len(same)))} of {len(got)} on")
        done.append(name)
    r = c.chat(user({"type": "image_url", "image_url": {"url": data_url(read("4826.jpg"), "image/jpeg")}}, "Which number does the picture show?"))
    need("4826" in r.text, f"4826.jpg: read {r.text[:60]!r}")
    print("    files: " + "; ".join([*done, "4826.jpg", *(f"refused {x[:120]}" for x in refused)]), flush=True)
    need("h264.mp4" in done, f"no H.264 file was taken: {refused}")
    need(not c.all_videos or not refused, f"refused: {refused}")


@check("images beside text")
def image_mixed(c):
    """Requests with and without pictures at once. One cancelled while its pictures are read leaves the others alone."""
    modality(c, "vision")
    both = "Write both numbers, first picture first, separated by a space."
    asks = [(user(image("382"), image("956"), both), dict(max_tokens=24)), (STORY, dict(max_tokens=96)),
            (user(long_text(60, "V"), image("60482"), "Which number does the picture show?"), dict(max_tokens=32, presence_penalty=0.2)),
            (long_text(120, "W") + "Which platform has record W77?", dict(max_tokens=40)),
            (user(image("956"), image("382"), both), dict(max_tokens=24, temperature=0.5, seed=4))]
    together(c, asks)
    b = c.body(user(*[image(str(n), 8) for n in range(2000, 2012)], "Add these numbers."), {"stream": True, "max_tokens": 400})
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        beside = pool.submit(c.chat, STORY, max_tokens=96)
        conn = http.client.HTTPConnection(c.host, c.port, timeout=c.timeout)
        conn.request("POST", "/v1/chat/completions", json.dumps(b), c.headers)
        time.sleep(0.4)
        conn.close()
        ref = beside.result()
    c.chat(STORY, max_tokens=96).same(ref, "the reply beside the cancelled one")
    c.chat(asks[0][0], **asks[0][1]).same(c.chat(asks[0][0], cache_prompt=False, **asks[0][1]), "the reply without reuse")


@check("audio")
def audio(c):
    modality(c, "audio")
    if not c.audio:
        raise Missing("not tested: no --audio clip given")
    wav, word = c.audio
    clip = {"type": "input_audio", "input_audio": {"data": base64.b64encode(open(wav, "rb").read()).decode(), "format": "wav"}}
    for f in ({}, {"temperature": 0.3, "seed": 1, "presence_penalty": 0.1}):
        r = c.chat(user(clip, "Write down the exact words the speaker says, all of them, and nothing else."), max_tokens=120, **f)
        need(word.lower() in r.text.lower(), f"{f}: heard {r.text[:100]!r}")


def long_text(lines, salt="A"):
    return "".join(f"Record {salt}{i}: the blue train carried {17 * i + 3} crates to platform {i % 9}.\n" for i in range(lines))


@check("cancel, then a normal request")
def cancel(c):
    ref = c.chat(STORY)
    cases = [("decoding", dict(messages=STORY, max_tokens=4000), 6),
             ("decoding with a schema", dict(messages=ANIMAL, max_tokens=4000, response_format=FORMAT, presence_penalty=0.2), 3),
             ("reading the prompt", dict(messages=long_text(1500, "C") + "Summarise.", max_tokens=4000), 0)]
    for what, f, lines in cases:
        b = c.body(f.pop("messages"), {**f, "stream": True})
        conn, r = None, None
        conn = http.client.HTTPConnection(c.host, c.port, timeout=c.timeout)
        conn.request("POST", "/v1/chat/completions", json.dumps(b), c.headers)
        if lines:
            r = conn.getresponse()
            got = 0
            while got < lines:
                line = r.readline()
                if not line:
                    break
                got += line.startswith(b"data:")
            r.close()
        else:
            time.sleep(0.4)
        conn.close()
        t = time.time()
        c.chat(STORY).same(ref, f"the reply before the cancel ({what})")
        need(time.time() - t < 60, f"{what}: the next request took {time.time() - t:.0f} s")
    b = c.body(STORY, {"stream": True, "max_tokens": 4000})
    conn, r = c.open("/v1/chat/completions", b)
    rid = None
    while rid is None:
        line = r.readline()
        need(line, "the stream ended before its first chunk")
        if line.startswith(b"data:"):
            rid = json.loads(line[5:])["id"]
    need(c.call("/v1/chat/completions/control", {"id": rid}).get("ok"), "control did not find the reply")
    t = time.time()
    r.read()
    conn.close()
    need(time.time() - t < 30, "the stopped stream went on")


@check("prompt longer than the context")
def too_long(c):
    n = c.call("/props?model=" + urllib.parse.quote(c.model, safe=""))["default_generation_settings"]["n_ctx"]
    text = "one two three four five six seven eight nine ten " * (n // 10 + 200)
    status, o = c.raw("/v1/chat/completions", c.body(text, {}))
    need(status == 400, f"HTTP {status} instead of 400: {str(o)[:200]}")
    msg = o["error"]["message"]
    need(str(n) in msg.replace(",", ""), f"the message does not name the context {n}: {msg[:200]}")
    r = c.chat(SUM, max_tokens=4000)
    need("391" in r.text, f"the next request is wrong: {r.text[:200]!r}")


@check("two at once")
def two(c):
    card, host = (STORY, dict(max_tokens=96)), (STORY, dict(max_tokens=96, presence_penalty=0.3, logprobs=True, top_logprobs=2))
    for other in (COUNT, dict(max_tokens=80, temperature=0.6, seed=3)), host:
        together(c, [card, other])
    together(c, [(COUNT, dict(max_tokens=80, frequency_penalty=0.4)), host])


def together(c, asks):
    """Requests at the same time reply as each does alone, and as it does without speculation."""
    solo = [c.chat(m, **f) for m, f in asks]
    with concurrent.futures.ThreadPoolExecutor(len(asks)) as pool:
        got = list(pool.map(lambda a: c.chat(a[0], **a[1]), asks))
    for (m, f), g, s in zip(asks, got, solo):
        g.same(s, f"the reply alone ({', '.join(f)})")
        g.same(c.k0(m, **f), f"the run without speculation ({', '.join(f)})")
        need(len(g.logprobs) == len(s.logprobs), "log probabilities missing beside other requests")


@check("mixed requests at once")
def mixed(c):
    asks = [(STORY, dict(max_tokens=96)), (STORY, dict(max_tokens=64, temperature=1.0, seed=11)),
            (REPEAT, dict(frequency_penalty=2.0)), (ANIMAL, dict(max_tokens=200, response_format=FORMAT)),
            (STORY, dict(logprobs=True, top_logprobs=3)), (ASK_WEATHER, dict(max_tokens=400, tools=[STRICT])),
            (COUNT, dict(max_tokens=80, stop=["13"])), (long_text(120, "M") + "Which platform has record M77?", dict(max_tokens=40, stream=True))]
    together(c, asks)


def crates(text):
    """The reply holds a number of the records. Which one is the model's own reading."""
    n = [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", text)]
    need(any(x > 999 and x % 17 == 3 for x in n), f"read {text[:60]!r}")


@check("prompt reuse")
def reuse(c):
    first = user(long_text(150, "R") + "How many crates did record R77 carry? Number only.")
    a = c.chat(first)
    crates(a.text)
    for f in ({}, {"temperature": 0.7, "seed": 6}, {"presence_penalty": 0.2}, {"response_format": {"type": "json_object"}}):
        q = first + [{"role": "assistant", "content": a.text}] + user("And record R88? Answer as JSON with one key, crates.")
        fresh = c.chat(q, cache_prompt=False, **f)
        need(not fresh.timings.get("cache_n"), "cache_prompt false reused a prompt")
        c.chat(first)
        r = c.chat(q, **f)
        crates(r.text)
        if not r.timings.get("cache_n") and "response_format" in f:
            # (a template that writes the format ahead of the messages shares nothing with a turn without it)
            c.chat(first, **f)
            r = c.chat(q, **f)
        if not r.timings.get("cache_n"):
            raise Missing(f"nothing was reused ({f or 'greedy'})")
        r.same(fresh, f"the reply without reuse ({f or 'greedy'}, {r.timings['cache_n']} reused)")


def insight(c, key, prop):
    p = c.call("/props?model=" + urllib.parse.quote(c.model, safe=""))
    part = (p.get("insight") or {}).get(prop) or {}
    ask = long_text(260, "I") + "Summarise the first eight records in numbered sentences."
    base = c.chat(ask, stream=True, max_tokens=64)
    for f in ({}, {"temperature": 0.8, "seed": 4}, {"presence_penalty": 0.4}):
        r = c.chat(ask, stream=True, max_tokens=64, gaudium_insight=True, **f)
        frames = [e["gaudium_insight"] for e in r.events if "gaudium_insight" in e]
        n = sum(1 for x in frames if x.get(key))
        if not n:
            why = next((x["unavailable"] for x in frames if "unavailable" in x), None) or part.get("unavailable") or part or "the server runs without it"
            raise (Missing if not part.get("enabled") else Broken)(f"no readout{f' with {f}' if f else ''}: {why}")
        if not f:
            r.same(base, "the reply without the readout")


@check("context radar")
def radar(c):
    insight(c, "radar", "radar")


@check("mind reader")
def mind(c):
    insight(c, "probes", "probes")


def silent_layers(c, stream, since):
    """The layers nobody wrote in the observatory's records behind `since`: at 0 in one, or alike in more than 8."""
    peaks = []
    while True:
        p = c.call(f"/gaudium/observatory?stream={stream}&since={since}&limit=1024")
        peaks += [f["bf16_peaks"] for f in p["frames"] if f.get("bf16_peaks")]
        since = p["next"]
        if since >= p["latest"]:
            layers = ([v for f in peaks for v in f[i]] for i in range(len(peaks[0]) if peaks else 0))
            return [i for i, seen in enumerate(layers) if 0 in seen or len(peaks) > 8 and len(set(seen)) < 2]


@check("observatory")
def observatory(c):
    _, at = c.raw("/gaudium/observatory?limit=1")
    r = c.chat(STORY)
    for _ in range(30):         # the last records of a reply may follow it
        status, o = c.raw("/gaudium/observatory?view=report&run=latest&limit=256")
        need(status == 200 and isinstance(o, dict), f"HTTP {status}: {str(o)[:200]}")
        run = (o.get("runs") or [{}])[-1]
        if not o.get("enabled") or run.get("decode_steps") and run.get("prompt") == r.usage["prompt_tokens"]:
            break
        time.sleep(0.1)
    if not o.get("enabled"):
        raise Missing("the server runs without it")
    if not o["runs"]:
        p = c.call("/props?model=" + urllib.parse.quote(c.model, safe=""))
        off = [u["why"] for u in p.get("options_off") or [] if u["flag"] == "--observatory"]
        raise Missing(off[0]) if off else Broken("it is on, records nothing and /props gives no reason")
    need(run.get("decode_steps") and run["prompt"] == r.usage["prompt_tokens"],
         f"no record of this request ({r.usage['prompt_tokens']} prompt tokens): {str(run)[:200]}")
    silent = silent_layers(c, at["stream"], at["latest"])
    need(not silent, f"it shows nothing of layers {silent}")


@check("activation steering")
def steering(c):
    p = c.call("/props?model=" + urllib.parse.quote(c.model, safe=""))
    st = (p.get("insight") or {}).get("steer") or {}
    if not st.get("enabled"):
        raise Missing(st.get("unavailable") or "the server runs without --steer")
    if not (st.get("apply") or {}).get("wired"):
        raise Missing((st.get("apply") or {}).get("why") or "steering projection is not wired")
    lo, hi = st.get("alpha_range") or [-4.0, 4.0]
    dose = min(hi, max(1.0, hi * 0.5)) if hi > 0 else max(lo, -1.0)
    base = c.chat(STORY, max_tokens=48, gaudium_steer={"enabled": False})
    zero = c.chat(STORY, max_tokens=48, gaudium_steer={"enabled": True, "mode": "manual", "alpha": 0.0})
    zero.same(base, "steering at dose 0 must equal unsteered")
    steered = c.chat(STORY, max_tokens=48, gaudium_steer={"enabled": True, "mode": "manual", "alpha": dose})
    if steered.ids == base.ids:         # a small dose may leave the greedy tokens, never their scores
        def scores(steer):
            return [t["logprob"] for t in c.chat(STORY, max_tokens=48, logprobs=True, gaudium_steer=steer).logprobs]
        need(scores({"enabled": True, "mode": "manual", "alpha": dose}) != scores({"enabled": False}),
             f"steering dose {dose} changes neither tokens nor scores")
    if c.drafter:
        k0 = c.k0(STORY, max_tokens=48, gaudium_steer={"enabled": True, "mode": "manual", "alpha": dose})
        if k0 is not None:
            steered.same(k0, f"drafted steered reply at dose {dose} must match K=0")
    # Prefix reuse isolation: unsteered reply after steered must match original unsteered.
    after = c.chat(STORY, max_tokens=48, gaudium_steer={"enabled": False})
    after.same(base, "steered prefix leaked into subsequent unsteered request")
    # Live control route POST /gaudium/patch toggles dose without reload, then restores original.
    orig = st.get("control") or {"enabled": False, "mode": "manual", "alpha": 0.0}
    try:
        updated = c.call("/gaudium/patch", {"model": c.model, "enabled": True, "mode": "manual", "alpha": dose})
        ctrl = (updated.get("steer") or updated).get("control") or {}
        need(ctrl.get("enabled") is True, f"POST /gaudium/patch did not enable: {updated}")
        live = c.chat(STORY, max_tokens=48)
        live.same(steered, "live POST /gaudium/patch dose must match per-request gaudium_steer")
    finally:
        c.call("/gaudium/patch", {"model": c.model, "enabled": bool(orig.get("enabled", False)),
                                  "mode": orig.get("mode", "manual"), "alpha": float(orig.get("alpha", 0.0))})


def preview_counts(r, *, lanes=False):
    """Count visible pieces and those that became text. A fully rejected preview still settles."""
    tried, accepted = r.timings.get("draft_n"), r.timings.get("draft_n_accepted")
    need(type(tried) is int and type(accepted) is int and 0 <= accepted <= tried, "invalid draft counters")
    pending = shown = kept = widths = 0
    for event in r.events:
        g = event.get("gaudium_ghost", {})
        # A single chunk can settle the last preview and start the next one.
        if "settle" in g:
            solid, faded = g["settle"]["solid"], g["settle"]["faded"]
            need(pending and type(solid) is int and type(faded) is int and min(solid, faded) >= 0
                 and solid + faded == pending, "settlement differs from the preview")
            kept += solid
            pending = 0
        if "draft" in g:
            d = g["draft"]
            need(not pending and isinstance(d["tokens"], list) and type(d["width"]) is int
                 and 0 < len(d["tokens"]) <= d["width"] and all(isinstance(p, str) for p in d["tokens"]),
                 "invalid or overlapping draft")
            pending = len(d["tokens"])
            shown += pending
            widths += d["width"]
    need(not pending, "unsettled draft")
    need(widths <= tried and bool(shown) == bool(tried), f"showed {shown} pieces of {tried} attempts")
    # A preview can stop at a special token. On a single stream the last accepted
    # piece can count as the model's own token at the reply limit.
    need(accepted - (tried - shown) <= kept <= accepted + (0 if lanes else 1),
         f"{kept} of the drafts shown became text, the model took {accepted}")
    if accepted:
        need(kept >= (0.8 * accepted if lanes else 1), f"only {kept} of {accepted} accepted drafts shown")
    return shown, kept


@check("ghost drafts")
def ghosts(c):
    r = c.chat(STORY, stream=True, gaudium_ghost=True)
    if not r.timings.get("draft_n") and not any("gaudium_ghost" in e for e in r.events):
        raise Missing("no chunk carries drafts" + ("" if c.drafter else " (no drafter loaded)"))
    preview_counts(r)
    need(r.ids == c.chat(STORY, stream=True).ids, "another reply than without the drafts shown")


@check("lanes show their drafts")
def lane_ghosts(c):
    if c.slots < 2:
        raise Inapplicable("one lane")
    if not c.drafter or "0" not in c.methods:
        raise Missing("need a drafter and K=0")
    topics = ("a lighthouse", "a lost map", "two brothers", "a winter market",
              "a clockmaker", "a river ferry", "an old bridge", "a night train")
    languages = ("Python", "Rust", "Go")
    prompts = [f"Write a short story about {topics[i % len(topics)]}." if i % 4 < 2 else
               f"Write a function in {languages[i % len(languages)]} that merges overlapping intervals. Only the code."
               for i in range(c.slots)]

    def group(ask, **extra):
        def run(i):
            fields = {"gaudium_ghost": True} if ask(i) else {}
            return c.chat(prompts[i], stream=True, max_tokens=160, cache_prompt=False, **fields, **extra)
        with concurrent.futures.ThreadPoolExecutor(c.slots) as pool:
            return list(pool.map(run, range(c.slots)))

    group(lambda i: False)  # warm up before comparing the three ways to request previews
    quiet = group(lambda i: False)
    half = group(lambda i: i % 2 == 0)
    every = group(lambda i: True)
    # As in Client.k0, exclude the explicit reference from the automatic method report.
    seen = list(c.seen)
    try:
        plain = group(lambda i: False, gaudium_method="0")
    finally:
        c.seen = seen
    visible = 0
    for i, (off, mixed, on, ref) in enumerate(zip(quiet, half, every, plain)):
        need(ref.ids and off.ids == mixed.ids == on.ids == ref.ids, f"request {i} differs from K=0")
        need(ref.g.get("method") == "0" and ref.timings["draft_n"] == ref.timings["draft_n_accepted"] == 0,
             f"request {i} did not run at K=0")
        for r in (off, ref, mixed) if i % 2 else (off, ref):
            need(not any("gaudium_ghost" in e for e in r.events), f"request {i} got unsolicited drafts")
        try:
            if i % 2 == 0:
                preview_counts(mixed, lanes=True)
            shown, kept = preview_counts(on, lanes=True)
        except Broken as exc:
            raise Broken(f"request {i}: {exc}") from exc
        accepted = on.timings["draft_n_accepted"]
        visible += shown > 0
        print(f"request {i}: {shown} shown, {kept} solid, {on.timings['draft_n']} tried, {accepted} accepted")
    # The shared scheduler can choose plain steps for some requests.
    need(2 * visible >= c.slots, f"only {visible}/{c.slots} requests showed drafts")
    return f"{visible}/{c.slots} requests showed drafts"


@check("token counters")
def counters(c):
    for m, f in ((STORY, {}), (STORY, {"temperature": 0.8, "seed": 2, "presence_penalty": 0.5}), (long_text(100, "K") + "Summarise.", {"stream": True})):
        r = c.chat(m, **f)
        n = c.call("/gaudium/count_tokens", c.body(m, {}))["n_prompt_tokens"]
        t = r.timings
        need(r.usage["prompt_tokens"] == n, f"usage says {r.usage['prompt_tokens']} prompt tokens, count_tokens {n}")
        need(t.get("cache_n", 0) + t.get("prompt_n", 0) == n, f"cache_n {t.get('cache_n')} + prompt_n {t.get('prompt_n')} is not {n}")
        need(r.usage["completion_tokens"] == len(r.ids) == t.get("predicted_n"), f"{len(r.ids)} tokens, usage {r.usage}, timings {t.get('predicted_n')}")
        # a prompt the cache holds in full reads nothing, so it has no reading speed
        need(t.get("predicted_per_second", 0) > 0 and (t.get("prompt_per_second", 0) > 0 or not t["prompt_n"]), f"no speeds: {t}")
        need(t.get("draft_n", 0) >= t.get("draft_n_accepted", 0), f"draft counters {t}")
        need("launches" in t, "no launch count")
        a = r.g.get("aseq")
        need(a is None or sum(int(x, 32) + 1 for x in a) + 1 == len(r.ids), "the step log does not add up")


@check("live events")
def live(c):
    conn, r = c.open("/gaudium/events", timeout=60)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        job = pool.submit(c.chat, STORY, max_tokens=400)
        kinds, last, ended = {}, None, False
        t = time.time()
        while time.time() - t < 50 and not ended:
            line = r.readline()
            if line.startswith(b"data:") and len(line) > 10:
                e = json.loads(line[5:])
                kinds[e.get("type")] = kinds.get(e.get("type"), 0) + 1
                if e.get("type") == "live":
                    last = e["record"]
                ended = e.get("type") == "request" and e.get("phase") in ("stop", "length", "error")
        job.result()
    conn.close()
    need(ended and kinds.get("hello") and kinds.get("live"), f"events seen: {kinds}")
    empty = [k for k in ("gen_tokens", "decode_tok_s", "hbm") if not last.get(k)]
    need(not empty, f"the last live record has no {', '.join(empty)}")
    p = last.get("profile")
    if not p:
        raise Missing("live records carry no profile (time split and HBM traffic of a launch)")
    split, step, hbm = p.get("split_ms"), p.get("step_ms"), p.get("hbm")
    if not hbm:
        raise Missing(f"no HBM traffic: {p.get('hbm_why') or 'and no reason'}")
    need(step and split, f"no time of a step or no split: {p}")
    need(split["verify"] > 0 and abs(sum(split.values()) - step) < 0.02 * step + 0.01, f"the split {split} is not the step's {step} ms")
    if p.get("hbm_basis"):      # counted by the card, of the whole reply
        need(p["window_steps"] == last["launches"], f"a profile of {p['window_steps']} steps, a reply of {last['launches']}")
        need(100 < hbm["gbps"] < 2450 * hbm.get("cards", 1) and (hbm["gb_per_step"] or 0) > 0, f"HBM traffic: {hbm}")
        need(abs(hbm["gb_per_step"] * 1000 / step - hbm["gbps"]) < 0.1 * hbm["gbps"], f"{hbm} in steps of {step} ms")
    return (f"step {step:.2f} ms: " + ", ".join(f"{k} {v:.2f}" for k, v in split.items()) + f"; HBM {hbm['gbps']:.0f} GB/s"
            f"{'' if p.get('hbm_basis') else ' (modelled)'}, {hbm['gb_per_step'] or 0:.1f} GB a step")


@check("repetition guard")
def loop_guard(c):
    t = c.call("/tokenize", {"model": c.model, "content": " banana"})["tokens"][-1]
    r = c.chat(STORY, logit_bias={str(t): 100}, max_tokens=600, gaudium_loop_guard={"repeats": 4, "tokens": 64})
    need((r.g.get("loop_guard") or {}).get("cut") and r.finish == "length" and len(r.ids) < 200, f"not cut: {len(r.ids)} tokens")


@check("small fields")
def small(c):
    r = c.chat(STORY, stream=True, return_progress=True)
    need("prompt_progress" in str(r.events[:20]) or r.usage["prompt_tokens"] < 200, "no progress")
    ref = c.chat(STORY)
    c.chat(STORY, seed=1, coupled=False, draft_trunc=False).same(ref, "the greedy reply")
    st, o = c.raw("/v1/chat/completions", c.body(STORY, {"frobnicate": 3, "max_tokens": 4}))
    need(st == 200 and any("frobnicate" in i for i in o["gaudium"].get("ignored", [])), "an unknown field is not reported")
    r = c.chat(user("What is the capital of France? Answer in one sentence.") + [{"role": "assistant", "content": "The capital of France is"}],
               continue_final_message=True, add_generation_prompt=False, max_tokens=8)
    need("Paris" in r.text, f"continue_final_message: {r.text!r}")
    r = c.chat(SUM, reasoning_format="none", max_tokens=3000, chat_template_kwargs={"enable_thinking": True})
    need(not r.reasoning and "391" in r.text, "reasoning_format none still splits the reasoning")


@check("Messages, Responses, completions")
def other_apis(c):
    m = c.call("/v1/messages", {"model": c.model, "max_tokens": 3000, "temperature": 0, "stop_sequences": ["zebra"],
                                "system": "Answer briefly.", "messages": user(SUM)})
    need("391" in "".join(b.get("text", "") for b in m["content"]), f"Messages: {str(m)[:200]}")
    m = c.call("/v1/messages", {"model": c.model, "max_tokens": 3000, "messages": user(ASK_WEATHER), "tool_choice": {"type": "any"},
                                "tools": [{"name": "get_weather", "input_schema": WEATHER["function"]["parameters"]}]})
    need(any(b["type"] == "tool_use" and "paris" in str(b["input"]).lower() for b in m["content"]), f"Messages tool: {str(m)[:200]}")
    r = c.call("/v1/responses", {"model": c.model, "max_output_tokens": 3000, "temperature": 0, "input": ANIMAL,
                                 "text": {"format": {"type": "json_schema", "name": "animal", "schema": SCHEMA}}})
    animal("".join(p.get("text", "") for i in r["output"] if i["type"] == "message" for p in i["content"]))
    # a prompt the client rendered itself, then plain text (which a chat model need not continue sensibly)
    chat = c.call("/apply-template", c.body("What is the capital of France? Answer in one short sentence.", {}))["prompt"]
    f = {"model": c.model, "max_tokens": 32 + c.room, "temperature": 0}
    a = c.call("/v1/completions", {**f, "prompt": chat, "add_special_tokens": False, "logprobs": 2, "frequency_penalty": 0.1})
    need("Paris" in a["choices"][0]["text"] and a["choices"][0]["logprobs"], f"completions: {str(a)[:200]}")
    a = c.call("/v1/completions", {**f, "prompt": "Rome is the capital of Italy.\nMadrid is the capital of", "max_tokens": 8})
    need(a["choices"][0]["text"].strip(), f"completions, plain text: {str(a)[:200]}")


# ---- running them ----
def run(c, only):
    rows = []
    for name, f in CHECKS:
        if only and not any(o in name for o in only):
            continue
        c.seen, t = [], time.time()
        for attempt in (1, 2):
            try:
                res, why = "works", f(c) or ""
            except (Refused, Missing, Inapplicable, Broken) as e:
                res, why = type(e).__name__.lower(), str(e)
            except (OSError, http.client.HTTPException) as e:
                res, why = "broken", f"connection: {e!r}"
                if attempt == 1 and isinstance(e, ConnectionRefusedError):
                    time.sleep(5)
                    continue
            except Exception as e:      # a reply without the expected parts
                at = traceback.extract_tb(e.__traceback__)[-1]
                res, why = "broken", f"{e!r} at line {at.lineno}"
            break
        used = sorted(set(c.seen))
        slow = c.drafter and "0" in used
        rows.append({"check": name, "result": res, "why": why, "methods": used, "lost_drafter": slow, "seconds": round(time.time() - t, 1)})
        print(f"{res:12} | {name} | {'~' if slow else ''}{','.join(used)} | {rows[-1]['seconds']} s | {why}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key")
    p.add_argument("--timeout", type=float, default=600, help="seconds one reply may take")
    p.add_argument("--load-timeout", type=float, default=1200, help="seconds the first reply may take (it loads the model)")
    p.add_argument("--only", help="comma-separated parts of check names")
    p.add_argument("--audio", help="a WAV clip of speech")
    p.add_argument("--audio-word", default="country", help="a word its transcript must hold")
    p.add_argument("--videos", help="the folder that make_video_clips.py wrote")
    p.add_argument("--all-videos", action="store_true", help="the server has to take every one of them (--vdec gaudi2)")
    p.add_argument("--out", help="write the result as JSON")
    p.add_argument("--log", default="request-features-server.log", help="the started server's output")
    argv, command = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    a = p.parse_args(argv)
    c = Client(a.url, a.model, a.timeout, a.api_key)
    c.audio = (a.audio, a.audio_word) if a.audio else None
    c.videos, c.all_videos = a.videos, a.all_videos
    # stopped from outside: still stop the server and wait for it, so that it leaves the card clean
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    server = subprocess.Popen(command, stdout=open(a.log, "wb"), stderr=subprocess.STDOUT) if command else None
    out = {"model": a.model, "rows": []}
    try:
        t = time.time()
        while True:
            try:
                if c.raw("/health", timeout=10)[0] == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            if server and server.poll() is not None or time.time() - t > a.load_timeout:
                raise SystemExit(f"the server does not answer (exit {server and server.poll()}); see {a.log}")
            time.sleep(1)
        first = Client(a.url, a.model, a.load_timeout, a.api_key)
        first.learn_thinking()
        c.effort, c.room = first.effort, first.room
        first.chat("Say hello.", max_tokens=4)
        info = c.call("/gaudium/engine").get("info") or {}
        props = c.call("/props?model=" + urllib.parse.quote(a.model, safe=""))
        methods = info.get("methods") or {}
        c.methods = info.get("selectable") or methods.get("selectable") or []
        c.drafter = any(m != "0" for m in c.methods)
        c.slots = props.get("total_slots") or 1
        out.update(load_s=round(time.time() - t, 1), methods=c.methods, n_ctx=props["default_generation_settings"]["n_ctx"],
                   slots=props.get("total_slots"), modalities=props.get("modalities"), options_off=props.get("options_off"))
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
        out["rows"] = run(c, a.only.split(",") if a.only else None)
    finally:
        if server:
            server.send_signal(signal.SIGTERM)
            try:
                out["server_exit"] = server.wait(300)
            except subprocess.TimeoutExpired:
                out["server_exit"] = "still running 300 s after TERM"
            print("server exit", out["server_exit"], flush=True)
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)
    bad = sum(r["result"] == "broken" for r in out["rows"])
    print(f"{len(out['rows'])} checks, {bad} broken", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
