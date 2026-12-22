#!/usr/bin/env python3
"""Qwen4 Direct K=0 mixed-length ITL screen. No dependencies outside mixed_sampling.

Use an existing loopback test alias. --dry-run, --rescore DIR and --compare A B
are offline. Capture clocks are client monotonic ns at complete SSE data lines.
Adjacent unit increments yield token receipt intervals, never inferred model
compute times. Keep prompt and queue events, visible content, server counters
and coalesced frames separate. Summary percentiles use nearest rank.
"""
import argparse
import concurrent.futures as futures
import http.client
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

from mixed_sampling import (CHAT, EOS, address, analyze, check, digest, job_id, parse,
                            same, settings, stream, write)

VERSION = "mixed-itl-v1"
LANES = 8
SHORT = (
    (47, "Beginning at 120, list the next eighty consecutive integers. Separate them "
         "with commas. Return the numbers only."),
    (48, "List the English words for the numbers one through one hundred, in order, one word "
         "per line. Write the list now."),
    (56, "Write a Python function to merge two sorted lists into a new sorted list. Include a docstring, "
         "six tests, and explanations of the running time and space costs."),
    (55, "Write a story in twelve paragraphs about a blue sailboat on a mountain lake "
         "and the pilot trying to deliver the mail before a storm. Start with the story."),
)
COLORS = "red blue brown green white gold black violet".split()


def long_text(size):
    # The offline chat tokenizer gives 43 tokens of scaffolding and 20 per
    # fixed-width row. Verify the actual prompt count on every reply, too.
    check(256 <= size <= 1048544, "long prompt length outside supported test range")
    count, tail = divmod(size-43, 20)
    table = "".join(f"Row {i+10000}: {COLORS[i%8]} cable, bin {10000+(37*i)%85000}.\n"
                    for i in range(count))
    pad = ("", "Please ", "End\n")[tail] if tail < 3 else (
        "Tags:" + "".join(" "+COLORS[i%8] for i in range(tail-3)) + "\n")
    return ("Inventory for this shift.\n" + table + pad +
            "Continue this list for twenty more rows. Give only the new rows.")


def make_plan(model, long_tokens=3500, short_new=64, long_new=16, rounds=2, overflow=4,
              inject_at=3, cancel=False, serial_only=False, external=False, slots=True):
    check(isinstance(model, str) and model.strip(), "missing model alias")
    check(all(type(v) is int for v in (long_tokens, short_new, long_new, rounds, overflow, inject_at))
          and all(type(v) is bool for v in (cancel, serial_only, external, slots))
          and not (external and serial_only), "invalid plan settings")
    check(1 <= rounds <= 20 and 0 <= overflow <= 8 and 8 <= short_new <= 512
          and 2 <= long_new <= 256 and 0 <= inject_at < short_new-2, "invalid screen settings")

    def case(n, text, cap):
        req = dict(model=model, messages=[dict(role="user", content=text)],
                   stream=True, cache_prompt=False, gaudium_method="0", gaudium_return_tokens=True,
                   gaudium_insight=False, timings_per_token=True, return_progress=True,
                   temperature=0., top_k=0, top_p=1., min_p=0., seed=42, max_tokens=cap,
                   chat_template_kwargs={"enable_thinking": False})
        return dict(n=n, req=req)

    cases = {f"s{i}": case(n, text, short_new) for i, (n, text) in enumerate(SHORT)}
    cases["long"] = case(long_tokens, long_text(long_tokens), long_new)
    waves = []

    def add(label, kind, count, offset, purpose="timing"):
        names = [f"s{(i+offset)%len(SHORT)}" for i in range(count)]
        if kind == "mixed":
            names[7] = "long"
        waves.append(dict(label=label, kind=kind, cases=names, purpose=purpose,
                          inject_at=inject_at if purpose == "timing" else 0))

    if not serial_only:
        for r in range(rounds):
            for kind in (("control", "mixed") if r%2 == 0 else ("mixed", "control")):
                add(f"r{r+1}-{kind}", kind, LANES, r)
        if overflow:
            for kind in ("control", "mixed"):
                add("over-"+kind, kind, LANES+overflow, rounds)
        if cancel:
            add("cancel", "short", LANES, 0, "cancel")
            add("recovery", "short", LANES, 1, "recovery")
    return dict(version=VERSION, model=model, cases=cases, waves=waves, external=external,
                serial_only=serial_only, slots=slots)


def verify_plan(plan):
    """Regenerate the schedule and requests before trusting any archived file names."""
    waves, cases = plan["waves"], plan["cases"]
    count = sum(w["purpose"] == "timing" and len(w["cases"]) == LANES for w in waves)
    overflow = max((len(w["cases"])-LANES for w in waves), default=0)
    rebuilt = make_plan(plan["model"], cases["long"]["n"], cases["s0"]["req"]["max_tokens"],
                        cases["long"]["req"]["max_tokens"], count//2 if waves else 1,
                        overflow, waves[0]["inject_at"] if waves else 0,
                        any(w["purpose"] == "cancel" for w in waves), plan["serial_only"],
                        plan["external"], plan["slots"])
    check(digest(rebuilt) == digest(plan), "unknown or altered plan, prompts or wave order")


def stats(values):
    seq = sorted(values)
    check(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in seq),
          "invalid latency measurement")
    def quantile(q):
        return seq[math.ceil(len(seq)*q)-1] if seq else None
    return dict(n=len(seq), p50=quantile(.5), p95=quantile(.95), max=seq[-1] if seq else None)


def gaps(points):
    return [(b-a)/1e6 for a, b in zip(points, points[1:])]


def timeline(events, wire, n):
    times = wire["data_ns"]
    start = wire["start_ns"]
    ordered = [start, wire["headers_ns"], *times, wire["done_ns"], wire["end_ns"]]
    check(len(times) == len(events) > 0 and all(type(v) is int and v >= 0 for v in ordered)
          and ordered == sorted(ordered), "timestamps incomplete or out of order")
    content = []
    progress = []
    arrivals = [None]*n
    server = [None]*n
    previous = duplicates = combined = 0
    for t, e in zip(times, events):
        if e["choices"][0]["delta"].get("content"):
            content.append(t)
        p = e.get("prompt_progress")
        if p is not None:
            check(p.get("cache", 0) == 0, "prompt progress reports a prefix hit")
        tick = e.get("timings")
        if not tick:
            continue
        check(tick.get("cache_n", 0) == 0, "token event reports a prefix hit")
        if "gaudium" in e:
            continue  # Usage never supplies an arrival, even if the last token lacks a frame.
        count = tick["predicted_n"]
        check(type(count) is int and previous <= count <= n, "nonmonotonic token counter")
        if "predicted_ms" in tick:
            ms = tick["predicted_ms"]
            check(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0, "invalid server clock")
        if count == previous:
            duplicates += 1
        elif count == previous+1:
            arrivals[count-1] = t
            server[count-1] = tick.get("predicted_ms")
        else:
            combined += 1
        if count > previous:
            progress.append((count, t))
        previous = count
    exact = [(b-a)/1e6 if a is not None and b is not None else None for a, b in zip(arrivals, arrivals[1:])]
    server_deltas = [b-a if a is not None and b is not None else None for a, b in zip(server, server[1:])]
    def first(points):
        return (points[0]-start)/1e6 if points and points[0] is not None else None
    return dict(start_ns=start, headers_ns=wire["headers_ns"], done_ns=wire["done_ns"],
                client_ms=(wire["done_ns"]-start)/1e6,
                headers_ms=(wire["headers_ns"]-start)/1e6, first_sse_ms=first(times),
                first_content_ms=first(content), first_token_ms=first(arrivals),
                token_ns=arrivals, token_itl_ms=exact, progress_ns=progress, server_counter_deltas_ms=server_deltas,
                sse_frames=len(times), visible_frames=len(content), combined_frames=combined,
                duplicate_counters=duplicates, unobserved_tokens=arrivals.count(None),
                token_gaps_missing=exact.count(None), content_gap_ms=stats(gaps(content)),
                sse_gap_ms=stats(gaps(times)), client_token_ms=stats(t for t in exact if t is not None),
                server_token_ms=stats(t for t in server_deltas if t is not None))


def measure(name, case, events, wire, cancelled=False, batch=True):
    row = analyze(name, case["req"], events, cancelled=cancelled, batch=batch)
    check(row["prompt"] == case["n"], f"{name}: actual prompt {row['prompt']} != {case['n']}")
    final = events[-1]["gaudium"]
    row.update(prefill_ms=final["prefill_ms"], reset_ms=final.get("reset_ms"))
    stats(row[k] for k in ("prefill_ms", "ttft_ms", "queued_ms", "decode_ms"))
    row.update(timeline(events, wire, len(row["ids"])))
    check(("cancel" in wire) == cancelled, "unexpected or missing cancellation control")
    if cancelled:
        ack = wire["cancel"]
        trigger = next(((n, t) for n, t in row["progress_ns"] if n >= 3), None)
        check(ack["id"] == row["id"] and ack["status"] == 200 and ack["result"].get("ok") is True
              and trigger and type(ack["after"]) is int and ack["after"] == trigger[0],
              "missing or inconsistent cancellation acknowledgement")
        row.update(cancel_after=trigger[0], cancel_trigger_ns=trigger[1])
    return row


def summarize(rows):
    check(rows, "empty cohort")
    def finite(key):
        return stats(r[key] for r in rows if r[key] is not None)
    exact = [t for r in rows for t in r["token_itl_ms"] if t is not None]
    measured = [t for r in rows for t in r["server_counter_deltas_ms"] if t is not None]
    return dict(requests=len(rows), generated=sum(len(r["ids"]) for r in rows),
                first_content_ms=finite("first_content_ms"), first_token_ms=finite("first_token_ms"),
                server_queue_ms=finite("queued_ms"), server_ttft_ms=finite("ttft_ms"),
                client_token_ms=stats(exact), server_token_ms=stats(measured),
                missing_intervals=sum(r["token_gaps_missing"] for r in rows),
                max_gap_by_request_ms=stats(r["client_token_ms"]["max"] for r in rows
                                            if r["client_token_ms"]["n"]),
                client_wall_ms=finite("client_ms"))


def overlaps(rows, injected):
    # Client-visible interval includes transport and queueing. A complete stall
    # can straddle both boundaries, so retain touching and enclosed gaps apart.
    left = injected["start_ns"]
    right = injected["token_ns"][0]
    if right is None:
        return None
    touching, inside = [], []
    for row in rows:
        points = row["token_ns"]
        hit = [(a, b) for a, b in zip(points, points[1:]) if a is not None and b is not None
             and a < right and b > left]
        samples = [(b-a)/1e6 for a, b in hit]
        row["gaps_touching_injection_ms"] = samples
        row["touching_injection_ms"] = stats(samples)
        touching.extend(samples)
        inside.extend((b-a)/1e6 for a, b in hit if a >= left and b <= right)
    return dict(wait_first_token_ms=(right-left)/1e6, queued_ms=injected["queued_ms"],
                touching_ms=stats(touching), enclosed_ms=stats(inside),
                affected_requests=sum(bool(r["touching_injection_ms"]["n"]) for r in rows))


def slot_proof(snapshots, rows, kind):
    by_job = {r["job"]: r for r in rows}
    check(len(by_job) == len(rows), "duplicate SSE job")
    original = {r["job"] for r in rows[:LANES]}
    first_seven = {r["job"] for r in rows[:LANES-1]}
    latest_header = max(r["headers_ns"] for r in rows)
    earliest_done = min(r["done_ns"] for r in rows)
    peak = overlap = previous_end = 0
    full = full_with_clients = False
    for shot in snapshots:
        start, end, slots = shot["start_ns"], shot["end_ns"], shot["slots"]
        check(type(start) is int and type(end) is int and previous_end <= start <= end,
              "out-of-order slot samples")
        previous_end = end
        check(len(slots) == LANES and all(type(s["id"]) is int and type(s["is_processing"]) is bool
                                          for s in slots) and {s["id"] for s in slots} == set(range(LANES)),
              "expected eight distinct slots")
        active = [s for s in slots if s["is_processing"]]
        jobs = {s["job"] for s in active}
        check(len(jobs) == len(active) and all(type(j) is int and j in by_job for j in jobs),
              "repeated or unrelated active job")
        peak = max(peak, len(jobs))
        for slot in active:
            row = by_job[slot["job"]]
            check(slot["model"] == row["model"] and slot["prompt_tokens"] == row["prompt"]
                  and slot["precision"] == slot["kv_cache"] == "bf16" and slot["loaded"] is True
                  and slot["state"] in ("prefill", "decode") and slot["speculative"] is False
                  and slot.get("reused_tokens", 0) == 0, "unexpected slot configuration")
            check(row["start_ns"] <= end and start <= row["done_ns"], "slot outside request lifetime")
            check(row.get("lane", slot["id"]) == slot["id"], "job changed slots")
            row["lane"] = slot["id"]
        if len(jobs) == LANES:
            full |= jobs == original
            full_with_clients |= latest_header <= start and end <= earliest_done
        if kind == "mixed" and any(s["job"] == rows[7]["job"] and s["state"] == "prefill" for s in active):
            overlap = max(overlap, sum(s["state"] == "decode" and s["job"] in first_seven for s in active))
    return dict(peak_slots=peak, original_eight_observed_together=full,
                full_during_all_responses=full_with_clients,
                overflow_jobs_observed=sum("lane" in r for r in rows[LANES:]),
                shorts_decoding_during_long_prefill=overlap)


def wave_stats(spec, rows, snapshots):
    sent = min(r["start_ns"] for r in rows)
    end = max(r["done_ns"] for r in rows)
    check(end > sent, "empty wave clock")
    # Overlapping HTTP responses prove outstanding clients. Only /slots identifies active jobs.
    shared = min(r["done_ns"] for r in rows) - max(r["headers_ns"] for r in rows)
    first = rows[:7]
    short = [r for r in rows if r["case"] != "long"]
    proof = slot_proof(snapshots, rows, spec["kind"]) if snapshots else None
    result = dict(purpose=spec["purpose"], kind=spec["kind"], concurrency=len(rows),
                  wall_ms=(end-sent)/1e6, client_tps=sum(len(r["ids"]) for r in rows)*1e9/(end-sent),
                  all_responses_open_ms=max(0, shared)/1e6, slots=proof, short=summarize(short),
                  matched_first_seven=summarize(first))
    if spec["purpose"] == "timing":
        result.update(injection=overlaps(first, rows[7]), eighth=summarize(rows[7:8]))
        if len(rows) > LANES:
            extra = rows[LANES:]
            result["overflow"] = summarize(extra)
            result["overflow"].update(min_queue_ms=min(r["queued_ms"] for r in extra),
                                      all_reported_queue=all(r["queued_ms"] > 0 for r in extra))
    return result


def cancellation(cancel, recovery):
    cut = cancel[0]
    trigger = cut["cancel_trigger_ns"]
    check(max(r["done_ns"] for r in cancel) <= min(r["start_ns"] for r in recovery),
          "recovery preceded completion of cancellation wave")
    slot = cut.get("lane")
    owner = next((r for r in recovery if slot is not None and r.get("lane") == slot), None)
    return dict(acknowledged_after=cut["cancel_after"], exact_prefix_tokens=len(cut["ids"]),
                other_responses_open=sum(r["headers_ns"] <= trigger <= r["done_ns"] for r in cancel[1:]),
                other_streams_with_tokens_before_and_after=sum(
                    any(t < trigger for _, t in r["progress_ns"]) and any(t > trigger for _, t in r["progress_ns"])
                    for r in cancel[1:]),
                peers_completed_later=sum(r["done_ns"] > cut["done_ns"] for r in cancel[1:]),
                cancelled_slot=slot, reused_by=owner["label"] if owner else None,
                reused_by_case=owner["case"] if owner else None, cancelled_case=cut["case"],
                same_case_replays=sum(r["case"] == cut["case"] for r in recovery),
                exact_recovery_requests=len(recovery))


def read(path):
    return parse(path.read_bytes())


def refs_ok(plan, refs):
    check(refs["version"] == VERSION and refs["source"] == "serial" and
          set(plan["cases"]) == set(refs["rows"]), "wrong serial reference set")
    for name, c in plan["cases"].items():
        row = refs["rows"][name]
        seq = row["ids"]
        check(isinstance(seq, list) and row["settings"] == settings(c["req"]) and row["prompt"] == c["n"]
              and row["case"] == name and len(seq) > 0 and all(type(t) is int and 0 <= t < 248320 for t in seq)
              and not any(t in EOS for t in seq[:-1]), f"{name}: invalid reference")
        check((row["finish"] == "length" and len(seq) == c["req"]["max_tokens"] and seq[-1] not in EOS)
              or (row["finish"] == "stop" and len(seq) <= c["req"]["max_tokens"] and seq[-1] in EOS),
              f"{name}: invalid reference finish")


class Capture:
    def __init__(self, a, plan):
        self.args = a
        self.plan = plan
        self.root = a.out
        self.endpoint = address(a.base)
        self.used = set()

    def connection(self):
        return http.client.HTTPConnection(*self.endpoint, timeout=self.args.timeout)

    def query(self, path, body=None):
        conn = self.connection()
        try:
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, parse(response.read(1<<20))
        finally:
            conn.close()

    def call(self, label, name, gate=None, i=0, cancel=False):
        case = self.plan["cases"][name]
        req = case["req"]
        path = self.root/label
        write(path.with_suffix(".request.json"), req)
        payload = json.dumps(req).encode()
        conn = self.connection()
        wire = dict(data_ns=[])
        stream_id = None

        def frame(e):
            nonlocal stream_id
            if stream_id is None:
                stream_id = e["id"]
                job_id(stream_id)
                check(stream_id not in self.used, "reused SSE job ID")
            check(e["id"] == stream_id and e["model"] == req["model"] and
                  e["object"] == "chat.completion.chunk", "stream identity changed")
            tick = e.get("timings", {})
            count = tick.get("predicted_n", 0)
            if gate and "gaudium" not in e:
                gate.progress(i, count)
            if cancel and count >= 3 and "gaudium" not in e and "cancel" not in wire:
                status, reply = self.query(CHAT+"/control", dict(id=stream_id))
                wire["cancel"] = dict(id=stream_id, after=count, status=status, result=reply)

        def timestamp(response):
            for line in response:
                now = time.monotonic_ns()
                if line.startswith(b"data:"):
                    if line[5:].strip() == b"[DONE]":
                        wire["done_ns"] = now
                    else:
                        wire["data_ns"].append(now)
                yield line
        try:
            with path.with_suffix(".sse").open("xb") as capture:
                if gate:
                    gate.enter(i)
                wire["start_ns"] = time.monotonic_ns()
                conn.request("POST", CHAT, payload, {"Content-Type": "application/json"})
                if gate and i == 7:
                    gate.sent.set()
                response = conn.getresponse()
                wire["headers_ns"] = time.monotonic_ns()
                if response.status != 200:
                    data = response.read(65536)
                    path.with_suffix(".error").write_bytes(data)
                    raise ValueError(f"{label}: HTTP {response.status}: {data[:400]!r}")
                check(response.getheader("Content-Type", "").startswith("text/event-stream"),
                      "non-SSE response")
                events = stream(timestamp(response), capture, frame)
                wire["end_ns"] = time.monotonic_ns()
                return measure(name, case, events, wire, cancel, batch=not self.plan["serial_only"])
        finally:
            conn.close()
            write(path.with_suffix(".wire.json"), wire)

    def validate(self, row, ref=None, cancelled=False):
        check(row["id"] not in self.used, "reused SSE job ID")
        self.used.add(row["id"])
        if ref:
            same(ref, row, prefix=cancelled)

    def wave(self, spec, refs):
        names = spec["cases"]
        label = spec["label"]
        gate = Gate(len(names), spec["inject_at"], self.args.timeout)
        cancel = spec["purpose"] == "cancel"
        shots = []
        with futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
            def task(i, name):
                try:
                    return self.call(f"{label}-{i:02d}", name, gate, i, cancel and i == 0)
                except BaseException:
                    gate.abort()
                    raise
            jobs = [pool.submit(task, i, k) for i, k in enumerate(names)]
            gate.first.wait(timeout=self.args.timeout)
            check(gate.sent.wait(self.args.timeout), "no injection")
            # One complete synchronized view usually suffices. Never infer
            # scheduler overlap just from simultaneous client sockets.
            if self.plan["slots"] and not gate.failed.is_set():
                for _ in range(12):
                    if all(f.done() for f in jobs):
                        break
                    t0 = time.monotonic_ns()
                    status, slots = self.query("/slots")
                    check(status == 200 and isinstance(slots, list), "cannot verify /slots")
                    shots.append(dict(start_ns=t0, end_ns=time.monotonic_ns(), slots=slots))
                    active = [s for s in slots if s.get("is_processing")]
                    if len(active) == LANES and (spec["kind"] != "mixed" or
                       (any(s["state"] == "prefill" and s["prompt_tokens"] == self.plan["cases"]["long"]["n"]
                            for s in active) and any(s["state"] == "decode" for s in active))):
                        break
                    time.sleep(.025)
            write(self.root/(label+".slots.json"), shots)
            futures.wait(jobs)
            for j in jobs:
                if j.exception() and not isinstance(j.exception(), threading.BrokenBarrierError):
                    raise j.exception()
            rows = [f.result() for f in jobs]
        for i, row in enumerate(rows):
            self.validate(row, refs[names[i]], cancel and i == 0)
        result = wave_stats(spec, rows, shots)
        print(label, "first seven ITL ms", result["matched_first_seven"]["client_token_ms"],
              "slots", result["slots"], flush=True)

    def run(self):
        p = self.plan
        write(self.root/"plan.json", p)
        if p["external"]:
            f = self.args.reference
            refs = read(f/"serial.json" if f.is_dir() else f)
            refs_ok(p, refs)
            # Keep lazy model initialization out of every measured wave.
            self.validate(self.call("startup", "s0"), refs["rows"]["s0"])
        else:
            refs = dict(version=VERSION, source="serial", rows={})
            for name in p["cases"]:
                row = self.call("ref-"+name, name)
                self.validate(row)
                refs["rows"][name] = row
                print("reference", name, row["prompt"], len(row["ids"]), row["finish"], flush=True)
            refs_ok(p, refs)
        write(self.root/"serial.json", refs)
        for spec in p["waves"]:
            self.wave(spec, refs["rows"])


class Gate:
    def __init__(self, count, at, timeout):
        self.first = threading.Barrier(count+1)
        self.at, self.timeout = at, timeout
        self.ready, self.sent, self.failed = threading.Event(), threading.Event(), threading.Event()
        self.observed = set()
        self.lock = threading.Lock()

    def enter(self, i):
        self.first.wait(timeout=self.timeout)
        if self.at and i >= 7:
            start = self.ready if i == 7 else self.sent
            check(start.wait(self.timeout), "timed out waiting for short decode")
        check(not self.failed.is_set(), "another request failed")

    def progress(self, i, count):
        if i < 7 and self.at and count >= self.at and not self.ready.is_set():
            with self.lock:
                self.observed.add(i)
                if len(self.observed) == 7:
                    self.ready.set()

    def abort(self):
        self.failed.set()
        self.first.abort()
        self.ready.set()
        self.sent.set()


def replay(root):
    plan = read(root / "plan.json")
    verify_plan(plan)
    refs = read(root / "serial.json")
    refs_ok(plan, refs)
    used, rows, waves, groups, warnings = set(), [], {}, {}, []

    def load(label, name, cancel=False):
        c = plan["cases"][name]
        request = read(root / (label+".request.json"))
        check(digest(request) == digest(c["req"]), f"{label} request changed")
        with (root / (label+".sse")).open("rb") as log:
            events = stream(log)
        r = measure(name, c, events, read(root / (label+".wire.json")), cancel, batch=not plan["serial_only"])
        check(r["id"] not in used, f"{label} duplicate SSE ID")
        used.add(r["id"])
        same(refs["rows"][name], r, prefix=cancel)
        r["label"] = label
        rows.append(r)
        return r

    if plan["external"]:
        load("startup", "s0")
    else:
        for k in plan["cases"]:
            load("ref-"+k, k)
    initial = len(rows)
    cancelled = recovery = None
    last_done = max(r["done_ns"] for r in rows)
    for w in plan["waves"]:
        label = w["label"]
        batch = [load(f"{label}-{i:02d}", name, w["purpose"] == "cancel" and i == 0)
                 for i, name in enumerate(w["cases"])]
        check(min(r["start_ns"] for r in batch) >= last_done, "overlapping or reordered waves")
        last_done = max(r["done_ns"] for r in batch)
        shots = read(root / (label+".slots.json"))
        check(isinstance(shots, list) and (plan["slots"] or not shots), "unexpected slot samples")
        item = waves[label] = wave_stats(w, batch, shots)
        proof = item["slots"]
        if not proof or proof["peak_slots"] < LANES:
            warnings.append(f"{label} has no full eight-slot snapshot")
        elif not proof["original_eight_observed_together"]:
            warnings.append(f"{label} has no simultaneous sample of the initial eight jobs")
        if w["purpose"] == "cancel":
            cancelled = batch
            continue
        if w["purpose"] == "recovery":
            recovery = cancellation(cancelled, batch)
            if not recovery["reused_by"]:
                warnings.append("No sample proves reuse of the cancelled slot")
            if recovery["other_responses_open"] != LANES-1:
                warnings.append("Fewer than seven peers had open responses at cancellation")
            continue
        at = w["inject_at"]
        if at:
            check(all(any(n >= at and t <= batch[7]["start_ns"] for n, t in r["progress_ns"])
                      for r in batch[:7]), "injection preceded short decode")
            check(all(r["start_ns"] >= batch[7]["start_ns"] for r in batch[LANES:]),
                  "overflow preceded the eighth request")
        if w["kind"] == "mixed":
            if not proof or not proof["shorts_decoding_during_long_prefill"]:
                warnings.append(f"{label} has no simultaneous long prefill and initial short decode sample")
            if not item["injection"] or not item["injection"]["affected_requests"]:
                warnings.append(f"{label} has no exact short intervals intersecting the long request")
        if len(batch) > LANES:
            if not item["all_responses_open_ms"] or not proof or not proof["full_during_all_responses"]:
                warnings.append(f"{label} lacks proof of full slots during overlapping HTTP responses")
            if not item["overflow"]["all_reported_queue"]:
                warnings.append(f"{label} has extra clients without measured queue time")
        key = f'b{len(batch)}-{w["kind"]}'
        groups.setdefault(key, []).extend(batch[:7])

    summaries = {key: summarize(items) for key, items in groups.items()}
    for key, items in groups.items():
        summaries[key]["injection_gap_ms"] = stats(
            g for r in items for g in r.get("gaps_touching_injection_ms", []))
        if summaries[key]["missing_intervals"]:
            warnings.append(f"{key} has partial token interval coverage")
    return dict(version=VERSION, identity_checked=len(used), initialization_requests=initial,
                wave_requests=len(rows)-initial, generated_ids=sum(len(r["ids"]) for r in rows),
                wave_ids=sum(len(r["ids"]) for r in rows[initial:]), cancellation=recovery,
                groups=summaries, waves=waves, warnings=warnings,
                quantiles="Nearest rank over pooled, exact intervals from the first seven short streams.",
                clock="Client SSE line arrival. Server deltas use predicted_ms. Injection wait includes queueing.",
                initialization="Serial references or startup are excluded from waves. Cache hits are rejected.",
                external_references=plan["external"]), rows, plan, refs


def evidence(summary):
    result = {}
    for name, wave in summary["waves"].items():
        record = dict(clients=wave["concurrency"], all_responses_open_ms=wave["all_responses_open_ms"],
                      slots=wave["slots"])
        if "overflow" in wave:
            record["overflow_queue_ms"] = wave["overflow"]["server_queue_ms"]
        result[name] = record
    return result


def compare(a, b):
    sa, _, pa, ra = a
    sb, _, pb, rb = b
    check(pa["waves"] and pa["waves"] == pb["waves"] and pa["slots"] == pb["slots"],
          "different wave schedule or slot sampling")
    refs_ok(pa, rb)
    for k, row in ra["rows"].items():
        same(row, rb["rows"][k])
    diffs = {}
    for key, base in sa["groups"].items():
        cc = sb["groups"][key]
        diffs[key] = {}
        for metric in ("first_content_ms", "server_queue_ms", "client_token_ms", "server_token_ms",
                       "max_gap_by_request_ms", "client_wall_ms", "injection_gap_ms"):
            diffs[key][metric] = {q:cc[metric][q]-base[metric][q]
                                if None not in (cc[metric][q], base[metric][q]) else None
                                for q in ("p50", "p95", "max")}
    return dict(version=VERSION, reference=sa["groups"], candidate=sb["groups"],
                delta_ms=diffs, warnings=[sa["warnings"], sb["warnings"]],
                wave_evidence=[evidence(sa), evidence(sb)],
                cancellation=[sa["cancellation"], sb["cancellation"]])


def cli(args=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base")
    ap.add_argument("--model", default="q4")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--long-tokens", type=int, default=3500)
    ap.add_argument("--long-new", type=int, default=16)
    ap.add_argument("--short-new", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=2, help="alternating AB then BA control/mixed pairs")
    ap.add_argument("--overflow", type=int, default=4, help="extra clients for one additional pair, 0 to skip")
    ap.add_argument("--inject-at", type=int, default=3,
                    help="tokens on each of seven shorts before injection, 0 for simultaneous")
    ap.add_argument("--no-slots", action="store_true", help="skip active slot evidence")
    ap.add_argument("--cancel", action="store_true", help="additional short cancellation and exact recovery waves")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path, help="serial.json or a previous capture directory")
    mode.add_argument("--serial-only", action="store_true", help="produce serial references, including one long")
    mode.add_argument("--rescore", type=Path, help="read-only replay of a capture")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BASE", "CANDIDATE"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(args)
    if a.rescore or a.compare:
        check(not a.dry_run and not a.base, "offline only")
        if a.compare:
            doc = compare(*(replay(path) for path in a.compare))
            if a.out:
                a.out.mkdir(parents=True, exist_ok=False)
                write(a.out/"comparison.json", doc)
            print(json.dumps(doc, indent=2, allow_nan=False))
            return 0
        report, rows, _, _ = replay(a.rescore)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=False)
    else:
        plan = make_plan(a.model, a.long_tokens, a.short_new, a.long_new, a.rounds, a.overflow, a.inject_at,
                         a.cancel, a.serial_only, bool(a.reference), not a.no_slots)
        if a.dry_run:
            print(json.dumps(dict(prompts={k: (c["n"], c["req"]["max_tokens"]) for k, c in plan["cases"].items()},
                                  waves=plan["waves"]), indent=2))
            return 0
        if not a.base or not a.out or not 0 < a.timeout < math.inf:
            ap.error("capture requires --base http://localhost:PORT --out NEW_DIRECTORY")
        runner = Capture(a, plan)
        a.out.mkdir(parents=True, exist_ok=False)
        try:
            runner.run()
            report, rows, _, _ = replay(a.out)
        except Exception as exc:
            write(a.out/"failure.json", dict(error=str(exc)))
            raise
    if a.out:
        write(a.out/"summary.json", report)
        with (a.out/"rows.jsonl").open("x", encoding="utf8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    public = {k: v for k, v in report.items() if k != "waves"}
    public["wave_evidence"] = evidence(report)
    print(json.dumps(public, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(cli())
    except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
            RecursionError, http.client.HTTPException, threading.BrokenBarrierError) as exc:
        sys.exit("FAILED: "+str(exc))
