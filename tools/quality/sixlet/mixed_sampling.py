#!/usr/bin/env python3
"""Local Qwen4 Direct K=0 request-isolation test. Python 3.9+, standard library.
Run --serial-only on a K=0 alias to write serial.json. On eight lanes, --reference
PATH adds that cross-run comparison to the warm serial, cancellation and reuse
checks. The server assigns IDs at admission. The client keeps stable case names
and compares the complete sampler inputs, token IDs and logprobs, never the
order in which parallel requests happen to arrive. --dry-run performs no I/O.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit


EOS = (248044, 248046)
SEED = 8589934905  # Exercise both halves of the seed.
CHAT = "/v1/chat/completions"
FORMAT = "q4-mixed-v1"
CANCEL = "penalty"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def unique(items):
    check(len(items) == len(dict(items)), "duplicate JSON key")
    return dict(items)


def parse(text):
    return json.loads(text, object_pairs_hook=unique,
                      parse_constant=lambda s: check(False, "invalid number " + s))


def digest(data):
    wire = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def address(base):
    url = urlsplit(base)
    check(url.scheme == "http" and url.hostname and url.port and url.username is None
          and url.password is None and url.path in ("", "/") and not url.query and not url.fragment,
          "expected http://127.0.0.1:PORT")
    host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
    check(ipaddress.ip_address(host).is_loopback and "%" not in host, "loopback only")
    return host, url.port


def cases(model):
    def case(text, cap, t, k, p=1., m=0., lp=0, **kw):
        q = dict(model=model, messages=[dict(role="user", content=text)], max_tokens=cap,
                 temperature=t, top_k=k, top_p=p, min_p=m, seed=SEED, gaudium_method="0",
                 stream=True, cache_prompt=False, return_progress=True, timings_per_token=True,
                 gaudium_return_tokens=True, gaudium_insight=False,
                 chat_template_kwargs={"enable_thinking": False}, **kw)
        if lp:
            q.update(logprobs=True, top_logprobs=lp)
        return q

    schema = dict(type="object", properties={"key": {"const": "pine"}, "count": {"const": 4}},
                  required=["key", "count"], additionalProperties=False)
    # The schema overrides the values in the prompt. Qwen4 '0' and '1'
    # are individual IDs 15 and 16. A pair of strong biases makes penalty state visible.
    return {
        "greedy": case("Return the first 30 Fibonacci numbers separated by commas.", 20, 0., 0),
        "open": case("Write a short bedtime story about a lonely owl and a helpful mouse.",
                     21, 1.25, 0),
        "k32": case("Make a numbered list of fifteen unusual names for a gray cat. Be creative.",
                    19, .85, 32, .9, .08, lp=6),
        "k128": case("Write a Python function accepting a stream of rows and returning the first "
                     "nonempty row. Include comments and an example.", 18, .9, 128, .96, .025,
                     coupled=False, draft_trunc=False),
        "k129": case("Records:\n" + "".join(f"City {i} shipped {i+3} crates.\n" for i in range(6))
                     + "Continue for twenty new cities.", 17, 1.15, 129),
        "min1": case("List the English names of the planets in order from the Sun.",
                     16, 1.25, 0, m=1.),
        "penalty": case("Print a long row of zeros and ones beginning with zero and no spaces.",
                        16, 0., 0, lp=4, logit_bias={"15": 100, "16": 100, "11": -100},
                        presence_penalty=2., frequency_penalty=2., repetition_penalty=2.),
        "grammar": case('Write exactly this JSON object: {"key":"elm","count":7}', 32, .65, 32,
                        .95, lp=5, response_format=dict(type="json_schema", json_schema=dict(
                            name="forced", strict=True, schema=schema))),
    }


def settings(req):
    return digest({k: v for k, v in req.items() if k != "model"})


def stream(lines, capture=None, each=None):
    events, ended = [], False
    for line in lines:
        if capture is not None:
            capture.write(line)
        if not line.strip() or line.startswith(b":"):
            continue
        check(line.startswith(b"data:") and not ended, "unexpected frame or data after DONE")
        data = line[5:].strip()
        if data == b"[DONE]":
            ended = True
            continue
        e = parse(data)
        check(isinstance(e, dict) and "error" not in e, f"failed SSE event {str(e)[:500]}")
        events.append(e)
        if each:
            each(e)
    check(ended and events, "missing data or [DONE]")
    return events


def job_id(value):
    match = re.fullmatch(r"chatcmpl-gaudium-([1-9][0-9]*)", value)
    check(match, f"invalid request ID {value!r}")
    return int(match.group(1))


def lp_value(x):
    lp, raw = x["logprob"], x["bytes"]
    check(type(lp) in (int, float) and math.isfinite(lp) and -9999 < lp <= 0,
          f"invalid or missing logprob {lp}")
    check(isinstance(raw, list) and all(type(n) is int and 0 <= n < 256 for n in raw),
          "bad logprob bytes")
    try:
        word = bytes(raw).decode()
    except UnicodeDecodeError:
        word = "bytes:" + "".join(f"\\x{x:02x}" for x in raw)
    check(x["token"] == word, "logprob token and bytes disagree")
    return lp


def validate_lp(req, entries, ids):
    if not req.get("logprobs"):
        check(not entries, "unrequested logprob rows")
        return
    check(len(entries) == len(ids), f"got {len(entries)} logprobs for {len(ids)} IDs")
    for i, row in enumerate(entries):
        selected = lp_value(row)
        tops = row["top_logprobs"]
        check(not row.get("gaudium_forced") and 0 < len(tops) <= req["top_logprobs"],
              f"missing alternatives or forced token at {i}")
        vals = [lp_value(x) for x in tops]
        check(vals == sorted(vals, reverse=True) and selected <= vals[0],
              f"unordered logprobs at {i}")
        mass = sum(math.exp(x) for x in vals)
        check(mass <= 1 + 1e-9, f"invalid probability mass at {i}")
        if len(tops) < req["top_logprobs"]:
            check(abs(mass - 1) < 1e-9, f"missing alternatives at {i}")
        if len(tops) < req["top_logprobs"] or selected > vals[-1]:
            check(any(x["bytes"] == row["bytes"] and x["logprob"] == selected for x in tops),
                  f"emitted token absent from reported support at {i}")
        if req["temperature"] == 0:
            check(selected == vals[0], f"greedy pick is not maximal at {i}")
        else:
            if req["min_p"]:
                check(min(vals + [selected]) >= vals[0] + math.log(req["min_p"]) - 1e-5,
                      f"min_p support violation at {i}")
            if req["top_k"] == 1 or req["min_p"] == 1:
                # BF16 ties at the threshold are retained.
                check(selected == vals[0] == vals[-1], f"non-maximal support at {i}")
        if ids[i] in (15, 16):
            check(row["bytes"] == [48 + ids[i] - 15], f"logprob ID/byte mismatch at {i}")


def analyze(tag, req, events, *, cancelled=False, batch=True):
    last = events[-1]
    rid = last["id"]
    job = job_id(rid)
    content, reasoning, lps, progress = [], [], [], []
    for i, e in enumerate(events):
        final = i + 1 == len(events)
        check(e["id"] == rid and e["model"] == req["model"]
              and e["object"] == "chat.completion.chunk" and e["created"] == last["created"],
              f"SSE identity changed at frame {i}")
        check(len(e["choices"]) == 1 and e["choices"][0]["index"] == 0, "unexpected choice")
        choice = e["choices"][0]
        check((choice["finish_reason"] is not None) == final and ("gaudium" in e) == final,
              "misplaced terminal event")
        delta = choice["delta"]
        check(not delta.get("tool_calls"), "unexpected tool calls")
        content.append(delta.get("content") or "")
        reasoning.append(delta.get("reasoning_content") or "")
        lps.extend((choice.get("logprobs") or {}).get("content") or [])
        if not final and "timings" in e:
            progress.append(e["timings"]["predicted_n"])
    g, t, u = last["gaudium"], last["timings"], last["usage"]
    check(not g.get("ignored"), f"unapplied fields {g.get('ignored')}")
    engine = g["engine_method"]
    check(engine == "q4-direct-batch" or (not batch and engine.startswith("K=0 BF16 Direct-SCAL ")),
          f"unexpected engine {engine}")
    ids = g["tokens"]
    n, prompt = len(ids), u["prompt_tokens"]
    check(0 < n == t["predicted_n"] == u["completion_tokens"] <= req["max_tokens"]
          and u["total_tokens"] == prompt + n and t["cache_n"] == 0 and t["prompt_n"] == prompt > 0,
          "bad usage, cache hit or output length")
    check(all(type(x) is int and 0 <= x < 248320 for x in ids)
          and not any(x in EOS for x in ids[:-1]), "invalid ID or internal EOS")
    check(g["method"] == "0" and t["launches"] == g["steps"] == n - 1
          and t["draft_n"] == t["draft_n_accepted"] == 0, "not K=0")
    check(progress and progress == sorted(progress) and 0 < progress[0] <= progress[-1] <= n,
          "missing or inconsistent streamed progress")
    finish = last["choices"][0]["finish_reason"]
    if cancelled:
        check(finish == "cancelled" and 3 <= n < req["max_tokens"] and ids[-1] not in EOS,
              f"cancellation did not stop generation ({finish}, {n})")
    else:
        check((finish == "length" and n == req["max_tokens"] and ids[-1] not in EOS)
              or (finish == "stop" and ids[-1] in EOS), f"unexpected stop ({finish}, {n})")
    sampled = g["sampling"]
    greedy = req["temperature"] == 0
    check(sampled["greedy"] is greedy and sampled["seed"] == (None if greedy else req["seed"])
          and sampled["top_k"] == req["top_k"]
          and all(abs(sampled[k] - req[k]) <= .00051 for k in ("temperature", "top_p", "min_p")),
          f"sampler differs from request {sampled}")
    validate_lp(req, lps, ids)
    answer = "".join(content)
    if tag == "grammar":
        value = parse(answer)
        check(value == {"key": "pine", "count": 4} and type(value["count"]) is int,
              f"grammar not applied: {answer!r}")
    if tag == "penalty":
        check(all(t in (15, 16) for t in ids), f"bias not applied: {ids}")
    return dict(case=tag, settings=settings(req), id=rid, job=job, model=req["model"],
                engine=engine, prompt=prompt, ids=ids, finish=finish, content=answer,
                reasoning="".join(reasoning), logprobs=lps, ttft_ms=g["ttft_ms"],
                decode_ms=g["decode_loop_ms"], queued_ms=g["queued_ms"])


# Verified with the Qwen4 chat tokenizer, one user turn, thinking disabled.
PROMPTS = dict(greedy=35, open=37, k32=39, k128=46, k129=86, min1=36, penalty=38, grammar=38)


def same(a, b, *, prefix=False, mirror=False):
    check(a["case"] == b["case"] and a["prompt"] == b["prompt"], "case or prompt mismatch")
    if not mirror:
        check(a["settings"] == b["settings"], "input, seed or sampler changed")
    n = len(b["ids"])
    if prefix:
        check(n < len(a["ids"]), "cancel did not shorten output")
    for name in (["ids"] if mirror else ["ids", "logprobs"]):
        x = a[name][:n] if prefix else a[name]
        y = b[name]
        if x != y:
            i = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            raise ValueError(f"{name} mismatch at index {i}: "
                             f"{str(x[i:i+1])[:300]} vs {str(y[i:i+1])[:300]}")
    for key in ("content", "reasoning"):
        check(a[key].startswith(b[key]) if prefix else a[key] == b[key], f"{key} mismatch")
    check(prefix or a["finish"] == b["finish"], "finish reason differs")


def slots_ok(view, rows):
    check(len(view) == 8 and {v["id"] for v in view} == set(range(8)), "expected eight slots")
    by_job = {r["job"]: r for r in rows.values()}
    check(len(by_job) == 8 and {v["job"] for v in view} == set(by_job),
          "simultaneous slot jobs do not match SSE request IDs")
    for v in view:
        r = by_job[v["job"]]
        check(v["model"] == r["model"] and v["is_processing"] and v["loaded"]
              and v["state"] in ("prefill", "decode") and v["prompt_tokens"] == r["prompt"]
              and v["precision"] == "bf16" and v.get("kv_cache") == "bf16"
              and not v["speculative"], "slot settings or request assignment mismatch")
        r["lane"] = v["id"]


class TestRun:
    def __init__(self, args):
        self.a = args
        self.endpoint = address(args.base)
        self.requests = cases(args.model)
        self.errors = []
        self.used = set()
        self.summary = dict(format=FORMAT, model=args.model, errors=self.errors, waves={})

    def failure(self, name, err):
        self.errors.append([name, str(err)])
        print("FAIL", name, str(err), flush=True)

    def check_step(self, name, fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except Exception as e:
            self.failure(name, e)
            return None

    def query(self, path, body=None):
        conn = http.client.HTTPConnection(*self.endpoint, timeout=self.a.timeout)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, parse(response.read(1 << 20))
        finally:
            conn.close()

    def call(self, phase, key, req, gate=None, cancel=False):
        base = self.a.out / (phase + "-" + key)
        write(base.with_suffix(".request.json"), req)
        conn = http.client.HTTPConnection(*self.endpoint, timeout=self.a.timeout)
        first_ms = None
        cut = None
        rid = None

        def each(e):
            nonlocal first_ms, cut, rid
            rid = rid or e["id"]
            check(rid == e["id"] and e["model"] == req["model"], "wrong stream identity")
            job_id(rid)
            t = e.get("timings", {})
            if first_ms is None and t.get("predicted_n", 0):
                first_ms = (time.monotonic() - begin) * 1000
            if cancel and not cut and "gaudium" not in e and t.get("launches", 0) >= 2:
                # Send cancellation to the active request ID, then read its own final SSE.
                status, result = self.query(CHAT + "/control", {"id": rid})
                cut = dict(id=rid, after=t["predicted_n"], status=status, result=result)
                write(base.with_suffix(".control.json"), cut)
                check(status == 200 and result.get("ok") is True, f"cancel refused {cut}")

        try:
            with base.with_suffix(".sse").open("xb") as log:
                if gate is not None:
                    gate.wait(timeout=10)
                begin = time.monotonic()
                conn.request("POST", CHAT, json.dumps(req), {"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    data = response.read(65536)
                    base.with_suffix(".error").write_bytes(data)
                    raise ValueError(f"HTTP {response.status}: {data[:400]!r}")
                check(response.getheader("Content-Type", "").startswith("text/event-stream"),
                      "expected SSE response")
                events = stream(response, log, each)
                wall_ms = 1000 * (time.monotonic() - begin)
        finally:
            conn.close()
        write(base.with_suffix(".wire.json"), dict(first_ms=first_ms, wall_ms=wall_ms))
        row = analyze(key, req, events, cancelled=cancel, batch=not self.a.serial_only)
        check(row["prompt"] == PROMPTS[key], f"prompt token count {row['prompt']} != {PROMPTS[key]}")
        if cancel:
            check(cut and cut["after"] <= len(row["ids"]), "missing acknowledged cancel")
            row["cancel"] = cut
        row.update(wall_ms=wall_ms, first_ms=first_ms)
        return row

    def record(self, label, row):
        check(row["id"] not in self.used, f"reused SSE ID {row['id']}")
        self.used.add(row["id"])
        print(label, row["id"], f"{row['prompt']}+{len(row['ids'])} tokens",
              row["finish"], f"{row['wall_ms']:.1f} ms", flush=True)
        with (self.a.out / "rows.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(label=label, **row), allow_nan=False) + "\n")

    def single(self, phase, key, req):
        row = self.call(phase, key, req)
        self.record(phase + "/" + key, row)
        return row

    def group(self, phase, refs, cancel=False):
        names = list(self.requests)
        if phase == "recovery":
            names.reverse()
        gate = threading.Barrier(9)
        rows, peak = {}, []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = {k: pool.submit(self.call, phase, k, self.requests[k], gate,
                                      cancel and k == CANCEL) for k in names}
            start = time.monotonic()
            gate.wait(timeout=10)
            # A thread barrier alone does not prove eight lanes ran together.
            while time.monotonic() - start < 3 and not all(f.done() for f in futures.values()):
                status, view = self.query("/slots")
                check(status == 200 and isinstance(view, list), "GET /slots failed")
                active = [v for v in view if v.get("is_processing") and "job" in v]
                if len(active) > len(peak):
                    peak = active
                if len(peak) == 8:
                    break
                time.sleep(.02)
            write(self.a.out / (phase + ".slots.json"), peak)
            concurrent.futures.wait(futures.values())
            elapsed = time.monotonic() - start
            for k, future in futures.items():
                r = self.check_step(phase + "/" + k, future.result)
                if r is not None:
                    rows[k] = r
        self.check_step(phase + "/slots", slots_ok, peak, rows)
        for key, row in rows.items():
            label = phase + "/" + key
            self.check_step(label, self.record, label, row)
            self.check_step(label, same, refs[key], row, prefix=cancel and key == CANCEL)
        count = sum(len(r["ids"]) for r in rows.values())
        self.summary["waves"][phase] = dict(
            elapsed_s=elapsed, peak_slots=len(peak), generated=count, client_tok_s=count / elapsed,
            requests={k: dict(id=r["id"], lane=r.get("lane"), n=len(r["ids"]),
                              finish=r["finish"], token_hash=digest(r["ids"]),
                              logprob_hash=digest(r["logprobs"])) for k, r in rows.items()})
        return rows

    def probe(self, label, change, marker, statuses=(400,)):
        req = dict(self.requests["greedy"], stream=False, max_tokens=2, **change)
        status, body = self.query(CHAT, req)
        record = dict(request=req, status=status, response=body)
        write(self.a.out / ("reject-" + label + ".json"), record)
        message = body.get("error", {}).get("message", "")
        check(status in statuses and marker in message and "choices" not in body,
              f"expected explicit {marker} error, got HTTP {status}: {str(body)[:400]}")
        return dict(status=status, message=message)

    def probes(self):
        # HTTP validates these fields before engine admission. The sampler range is
        # checked later and may be reported as a generation error by this server.
        for label, change, marker in [
            ("method", dict(gaudium_method="df-ap"), "df-ap"),
            ("logprobs", dict(logprobs=True, top_logprobs=21), "top_logprobs"),
            ("bias", dict(logit_bias={"248320": 1}), "logit_bias"),
            ("penalty", dict(presence_penalty=2.01), "presence_penalty"),
            ("grammar", dict(response_format=dict(type="json_schema", json_schema=dict(
                name="bad", strict=True, schema=dict(type="string", pattern="a")))), "pattern"),
        ]:
            self.check_step("reject/" + label, self.probe, label, change, marker)
        self.summary["invalid_min_p"] = self.check_step(
            "reject/min_p", self.probe, "min_p", {"min_p": 1.01, "temperature": .75},
            "min_p", (400, 500, 503))

    def mirror(self, key, ref):
        # Turning logprobs on sends a sampled row to the request owner's picker.
        # Without the readout, the same seeded draw runs in the batch worker.
        req = self.requests[key].copy()
        if req.pop("logprobs", None):
            req.pop("top_logprobs")
        else:
            req.update(logprobs=True, top_logprobs=6)
        same(ref, self.single("mirror", key, req), mirror=True)

    def truncation(self, ref):
        # Role zero obeys target sampling rules. Both top_p=0 and top_p=1
        # disable nucleus truncation. Draft-only switches have no effect at K=0.
        req = dict(self.requests["open"], top_p=0., coupled=False, draft_trunc=False)
        same(ref, self.single("no-draft", "open", req), mirror=True)
        req = dict(self.requests["open"], max_tokens=4, logprobs=True, top_logprobs=6)
        self.single("top1", "open", dict(req, top_k=1))
        nucleus = self.single("nucleus", "open", dict(req, top_p=.000001))
        for row in nucleus["logprobs"]:
            check(row["logprob"] == row["top_logprobs"][0]["logprob"], "nucleus cut ignored")
        # Same unmodified first row at each width. More eligible IDs can
        # only reduce the top token's probability. Ties can straddle 128.
        heads = {}
        for k in (0, 32, 128, 129):
            row = self.single(f"width{k}", "open", dict(req, top_k=k, max_tokens=2))
            heads[k] = row["logprobs"][0]["top_logprobs"][0]
        self.summary["boundary_top_logprobs"] = heads
        check(len({tuple(x["bytes"]) for x in heads.values()}) == 1,
              "top token changed for the same first row")
        a, b, c, d = (heads[k]["logprob"] for k in (32, 128, 129, 0))
        check(a > b >= c > d, f"top_k support inconsistent: {a}, {b}, {c}, {d}")

    def penalty(self, base, field, neutral):
        # All penalties count generated IDs only. With the first ID held fixed,
        # removing one must change its relative score on row two.
        req = dict(self.requests["penalty"], max_tokens=2)
        first = base["ids"][0]

        def odds(row):
            scores = {e["token"]: e["logprob"] for e in row["logprobs"][1]["top_logprobs"]}
            return scores[str(first - 15)] - scores[str(16 - first)]

        alt = self.single("without-" + field, "penalty", dict(req, **{field: neutral}))
        check(alt["ids"][0] == first and alt["logprobs"][0] == base["logprobs"][0],
              f"{field} changed the first row before generation")
        check(odds(alt) > odds(base), f"{field} had no effect on the repeated ID")

    def ban(self, first):
        req = dict(self.requests["penalty"], max_tokens=2)
        banned = {**req["logit_bias"], str(first): -100}
        alt = self.single("ban", "penalty", dict(req, logit_bias=banned))
        check(first not in alt["ids"] and all(e["token"] != str(first - 15)
              for r in alt["logprobs"] for e in r["top_logprobs"]), "banned ID still present")

    def controls(self, refs):
        for key in ("open", "k32", "k128", "k129", "min1"):
            self.check_step("mirror/" + key, self.mirror, key, refs[key])
        self.check_step("truncation", self.truncation, refs["open"])
        for field, neutral in (("presence_penalty", 0.), ("frequency_penalty", 0.),
                               ("repetition_penalty", 1.)):
            self.check_step(field, self.penalty, refs["penalty"], field, neutral)
        self.check_step("ban", self.ban, refs["penalty"]["ids"][0])

    def compare_file(self, rows):
        path = self.a.reference
        ref = parse((path / "serial.json" if path.is_dir() else path).read_bytes())
        check(ref["format"] == FORMAT and set(ref["rows"]) == set(self.requests),
              "wrong reference schema or case set")
        self.summary["reference"] = dict(model=ref["model"], sha256=digest(ref))
        for name in self.requests:
            self.check_step("reference/" + name, same, ref["rows"][name], rows[name])

    def run(self):
        start = time.monotonic()
        try:
            self.single("warm", "greedy", dict(self.requests["greedy"], max_tokens=4))
            refs = {k: self.single("serial", k, req) for k, req in self.requests.items()}
            write(self.a.out / "serial.json", dict(format=FORMAT, model=self.a.model, rows=refs))
            if self.a.reference:
                self.check_step("reference", self.compare_file, refs)
            self.check_step("controls", self.controls, refs)
            self.probes()
            if not self.a.serial_only:
                self.group("mixed", refs)
                cut = self.group("cancel", refs, cancel=True)
                recovery = self.group("recovery", refs)
                if CANCEL in cut and "lane" in cut[CANCEL]:
                    lane = cut[CANCEL]["lane"]
                    owner = next((k for k, r in recovery.items() if r.get("lane") == lane), None)
                    check(owner is not None, "cancelled slot was not reused")
                    self.summary["cancelled_lane"] = dict(lane=lane, reused_by=owner)
        except Exception as e:
            self.failure("run", e)
        self.summary.update(ok=not self.errors, wall_s=time.monotonic() - start,
                            checked_request_ids=len(self.used))
        write(self.a.out / "summary.json", self.summary)
        print("MIXED", "PASS" if not self.errors else "FAIL", len(self.used), "IDs",
              f"{self.summary['wall_s']:.1f}s", flush=True)
        return int(bool(self.errors))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base")
    ap.add_argument("--model", default="q4")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--dry-run", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--serial-only", action="store_true")
    mode.add_argument("--reference", type=Path, help="serial.json file or its containing directory")
    a = ap.parse_args()
    plan = dict(format=FORMAT, model=a.model, prompts=PROMPTS, requests=cases(a.model),
                serial_only=a.serial_only, cancel_case=CANCEL if not a.serial_only else None)
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not a.base or not a.out or not 0 < a.timeout < math.inf:
        ap.error("provide --base, --out and a positive timeout")
    runner = TestRun(a)
    os.umask(0o077)
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "plan.json", plan)
    return runner.run()


if __name__ == "__main__":
    sys.exit(main())
