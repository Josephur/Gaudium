#!/usr/bin/env python3
"""Verify sampled Qwen4 Direct lookup against K=0 on loopback, or replay saved SSE offline."""
import argparse
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

import lookup
from screen import EOS, compact, digest, host, require, save, tasks, valid

FORMAT = "sampled-lookup-v1"
CHAT = "/v1/chat/completions"
WIDTH = {"df-ap": "1,3,7", "df3p": "3", "df7p": "7"}
FALLBACK = {"penalty", "logs"}


def load(path):
    return tasks.read_json(path.read_bytes())


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def signature(req):
    # Only the alias and explicit method may differ across matching control and candidate.
    return fingerprint({k: v for k, v in req.items() if k not in ("model", "gaudium_method")})


def cases(tok, model):
    original = {key: row for key, row, _ in lookup.fixtures(tok)}
    suite = {}

    def add(name, messages, cap, seed, k, temp=.7, target=None, **kw):
        req = dict(model=model, messages=messages, max_tokens=cap, stream=True, cache_prompt=False,
                   temperature=temp, top_k=k, top_p=.95, min_p=0., seed=seed, return_progress=True,
                   timings_per_token=True, gaudium_return_tokens=True, gaudium_insight=False,
                   chat_template_kwargs={"enable_thinking": False}, **kw)
        n = len(tok("chat", messages=messages))
        require(n + cap <= lookup.LIMIT, "fixture exceeds served context")
        suite[name] = dict(n=n, req=req, target=target)

    for i, (key, cap, k) in enumerate((("warm", 32, 32), ("ledger", 256, 32), ("edit", 272, 128),
                                        ("forks", 256, 0), ("series", 256, 129), ("edge", 51, 32))):
        c = original[key]
        require(c["target_tokens"] < cap <= c["reserve"], "invalid fixture reserve")
        add(key, c["messages"], cap, 8589934905+i, k, target=c["target"])
    periodic = ("Repeat the phrase red oak blue sail exactly 24 times, on a single line with one "
                "space between phrases. Do not number them.")
    add("periodic", lookup.messages(periodic), 112, 8589934912, 32, target=" ".join(["red oak blue sail"]*24))
    # The two seeds have identical low 32 bits. The logprob mirror uses the same draw as seed-a.
    story = [dict(role="user", content="Write a short bedtime story about a lonely owl and a helpful mouse.")]
    for key, seed, extra in (("seed-a", 313, {}), ("seed-b", 8589934905, {}),
                             ("logs", 313, dict(logprobs=True, top_logprobs=4)),
                             ("penalty", 313, dict(frequency_penalty=.75, presence_penalty=.5,
                                                   repetition_penalty=1.2))):
        add(key, story, 32, seed, 0, 1.25, **extra)
    return suite


def address(base):
    require(all(32 < ord(x) < 127 for x in base), "invalid base URL")
    url = urlsplit(base)
    require(url.scheme == "http" and url.hostname and url.port and url.username is None
            and url.password is None and url.path in ("", "/") and not url.query and not url.fragment,
            "expected http://localhost:PORT")
    name = "127.0.0.1" if url.hostname == "localhost" else url.hostname
    ip = ipaddress.ip_address(name)
    require(ip.is_loopback and "%" not in name, "loopback only")
    return str(ip), url.port


def job_id(value):
    require(isinstance(value, str) and re.fullmatch(r"chatcmpl-gaudium-[1-9][0-9]*", value),
            "invalid completion ID")


def stream(lines, capture=None, each=None):
    events, ended = [], False
    for line in lines:
        if capture is not None:
            capture.write(line)
        if not line.strip() or line.startswith(b":"):
            continue
        require(line.startswith(b"data:") and not ended, "unexpected frame or data after DONE")
        data = line[5:].strip()
        if data == b"[DONE]":
            ended = True
            continue
        event = tasks.read_json(data)
        require(isinstance(event, dict) and "error" not in event, "failed SSE event")
        events.append(event)
        if each:
            each(event)
    require(ended and events, "missing data or [DONE]")
    return events


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def lp_value(entry):
    lp, raw = entry["logprob"], entry["bytes"]
    require(number(lp) and -9999 < lp <= 0, "invalid or missing logprob")
    require(isinstance(raw, list) and all(type(n) is int and 0 <= n < 256 for n in raw),
            "invalid logprob bytes")
    try:
        word = bytes(raw).decode()
    except UnicodeDecodeError:
        word = "bytes:" + "".join(f"\\x{x:02x}" for x in raw)
    require(entry["token"] == word, "logprob token and bytes disagree")
    return lp


def validate_lp(tok, req, entries, ids):
    if not req.get("logprobs"):
        require(not entries, "unrequested logprob rows")
        return
    require(len(entries) == len(ids), "expected one logprob per generated ID")
    for row, token in zip(entries, ids):
        selected = lp_value(row)
        require(bytes(row["bytes"]).decode(errors="replace") == tok("decode", ids=[token]),
                "selected logprob bytes disagree with token ID")
        top = row["top_logprobs"]
        require(not row.get("gaudium_forced") and 0 < len(top) <= req["top_logprobs"],
                "missing alternatives or forced token")
        values = [lp_value(x) for x in top]
        require(values == sorted(values, reverse=True) and selected <= values[0], "unordered logprobs")
        mass = sum(math.exp(x) for x in values)
        full = len(top) < req["top_logprobs"]
        require(mass <= 1+1e-9 and (not full or abs(mass-1) < 1e-9), "invalid alternative mass")
        if full or selected > values[-1]:
            require(any(x["bytes"] == row["bytes"] and x["logprob"] == selected for x in top),
                    "selected token absent from reported support")


def cancel_at(event):
    t = event.get("timings", {})
    require(isinstance(t, dict), "invalid timing record")
    if ("gaudium" not in event and type(t.get("launches")) is int and t["launches"] >= 2
            and type(t.get("predicted_n")) is int and t["predicted_n"] >= 3):
        return t["predicted_n"]


def analyze(tok, case, req, events, wire, method, cancel):
    last = events[-1]
    rid = last["id"]
    job_id(rid)
    content, reasoning, lps = [], [], []
    progress = prefilled = 0
    trigger = None
    for i, event in enumerate(events):
        final = i == len(events)-1
        require(event["id"] == rid and event["model"] == req["model"] and event["created"] == last["created"]
                and event["object"] == "chat.completion.chunk" and len(event["choices"]) == 1,
                "stream identity changed")
        choice = event["choices"][0]
        require(type(choice["index"]) is int and choice["index"] == 0 and
                (choice["finish_reason"] is not None) == ("gaudium" in event) == ("usage" in event) == final,
                "misplaced finish or metadata")
        delta = choice["delta"]
        require(isinstance(delta, dict) and not delta.get("tool_calls") and
                all(delta.get(k) is None or isinstance(delta[k], str) for k in ("content", "reasoning_content")),
                "invalid text delta or unexpected tool call")
        content.append(delta.get("content") or "")
        reasoning.append(delta.get("reasoning_content") or "")
        lps.extend((choice.get("logprobs") or {}).get("content") or [])
        if "prompt_progress" in event:
            p = event["prompt_progress"]
            require(p["cache"] == 0 and p["total"] == case["n"] and
                    prefilled <= p["processed"] <= p["total"], "prompt progress mismatch")
            prefilled = p["processed"]
        t = event.get("timings")
        if t is not None:
            require(all(type(t[k]) is int for k in ("predicted_n", "cache_n", "prompt_n"))
                    and progress <= t["predicted_n"]
                    and t["cache_n"] == 0 and t["prompt_n"] == case["n"],
                    "cache hit, incorrect prompt or regressing counter")
            progress = t["predicted_n"]
        trigger = trigger or cancel_at(event)

    g, t, u = last["gaudium"], last["timings"], last["usage"]
    ids, s = g["tokens"], g["sampling"]
    require(valid(ids) and 2 <= len(ids) <= req["max_tokens"] and not set(ids[:-1]).intersection(EOS),
            "invalid output IDs or early EOS")
    n = len(ids)
    require(g["method"] == method and not g.get("ignored"), "wrong method or ignored controls")
    require(s["greedy"] is False and type(s["seed"]) is int and s["seed"] == req["seed"]
            and type(s["top_k"]) is int and s["top_k"] == req["top_k"]
            and all(number(s[k]) and abs(s[k]-req[k]) <= .00051 for k in ("temperature", "top_p", "min_p")),
            "sampler or seed mismatch")
    counts = dict(completion_tokens=n, prompt_tokens=case["n"], total_tokens=n+case["n"])
    require(n == progress and all(type(u[k]) is int and u[k] == v for k, v in counts.items()) and
            u.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0, "invalid usage")

    steps, drafted, accepted = g["steps"], t["draft_n"], t["draft_n_accepted"]
    require(all(type(v) is int for v in (steps, t["launches"], drafted, accepted))
            and steps == t["launches"] > 0 and steps+accepted == n-1 and 0 <= accepted <= drafted,
            "inconsistent launch accounting")
    engine = g["engine_method"]
    if method == "0":
        require(engine == f'K=0 BF16 Direct-SCAL host T={req["temperature"]:.2f}' and drafted == 0
                and "spec" not in g, "expected plain sampled K=0")
    else:
        require(engine == f'dflash2+lookup K={WIDTH[method]} BF16 Direct-SCAL sampled'
                and 0 < drafted <= int(WIDTH[method][-1])*steps, "missing lookup route or draft evidence")
        spec = g["spec"]
        require(tasks.typed_equal([spec[k] for k in ("steps", "drafted", "accepted")],
                                  [steps, drafted, accepted]), "speculation counters disagree")
    if "aseq" in g:
        width = 0 if method == "0" else int(WIDTH[method][-1])
        require(isinstance(g["aseq"], str) and len(g["aseq"]) == steps and
                all(int(v, 32) <= width for v in g["aseq"]) and sum(int(v, 32) for v in g["aseq"]) == accepted,
                "invalid acceptance sequence")
    parsed = tok("parse", ids=ids)
    require(parsed["used"] == n and not parsed["calls"] and parsed["content"] == "".join(content)
            and parsed["reasoning"] == "".join(reasoning), "stream text disagrees with token replay")
    validate_lp(tok, req, lps, ids)

    finish = last["choices"][0]["finish_reason"]
    if cancel:
        require(finish == "cancelled" and n < req["max_tokens"] and ids[-1] not in EOS and trigger is not None,
                "missed cancellation")
        ack = dict(id=rid, after=trigger, status=200, ok=True)
        require(tasks.typed_equal(wire["cancel"], ack), "unacknowledged or misdirected cancellation")
    else:
        require("cancel" not in wire and ((finish == "stop" and ids[-1] in EOS) or
                (finish == "length" and n == req["max_tokens"] and ids[-1] not in EOS)),
                "wrong EOS or truncation")
    require(all(number(x) and x > 0 for x in (g["ttft_ms"], g["decode_loop_ms"], g["decode_tok_s"],
                                              wire["client_ms"])), "invalid timing")
    return dict(id=rid, signature=signature(req), ids=ids, finish=finish, content=parsed["content"],
                reasoning=parsed["reasoning"], logprobs=lps, method=method, engine=engine, steps=steps,
                drafted=drafted, accepted=accepted, ttft_ms=g["ttft_ms"], decode_tps=g["decode_tok_s"],
                client_ms=wire["client_ms"])


def equivalent(ref, row, *, prefix=False, mirror=False):
    if not mirror:
        require(row["signature"] == ref["signature"], "unmatched sampler inputs")
    if prefix:
        require(row["finish"] == "cancelled" and len(row["ids"]) < len(ref["ids"]),
                "cancelled stream is not a shorter prefix")
    else:
        require(row["finish"] == ref["finish"], "finish reason mismatch")
    for key in ("ids", "content", "reasoning") if mirror else ("ids", "content", "reasoning", "logprobs"):
        expected, actual = ref[key], row[key]
        if prefix:
            expected = expected[:len(actual)]
        if expected != actual:
            raise ValueError(f"{key} mismatch at position {lookup.difference(expected, actual)}")


def method_of(model, view, external):
    require(view["id"] == model and view["state"] == "ready" and view["resident"] is True
            and view["precision"] == "bf16" and view["n_ctx"] >= lookup.LIMIT, "resident BF16 model required")
    require(view["speculative"] is True and view["sampled"] in WIDTH and
            isinstance(view["selectable"], list) and view["sampled"] in view["selectable"],
            "sampled Direct DFlash2 required")
    require(external or "0" in view["selectable"], "use a separately captured K=0 reference")
    return view["sampled"]


class Capture:
    """The same verifier consumes live requests and archived records."""

    def __init__(self, root, base=None, timeout=300):
        self.root = root
        self.endpoint = address(base) if base is not None else None
        self.timeout = timeout

    def connect(self):
        require(self.endpoint, "network disabled during replay")
        return http.client.HTTPConnection(*self.endpoint, timeout=self.timeout)

    def query(self, path, body=None):
        conn = self.connect()
        try:
            conn.request("POST" if body else "GET", path, compact(body).encode() if body else None,
                         {"Content-Type": "application/json"})
            res = conn.getresponse()
            return res.status, tasks.read_json(res.read(2 << 20))
        finally:
            conn.close()

    def capabilities(self, model):
        path = self.root / "resident.json"
        if not self.endpoint:
            return load(path)
        status, raw = self.query("/gaudium/engine")
        require(status == 200 and raw["available"] is True and raw["mock"] is False and raw["resident"] == model,
                "resident engine unavailable")
        selected, = [r for r in raw["models"] if r["id"] == model]
        fields = ("id", "state", "resident", "precision", "speculative", "sampled", "selectable", "n_ctx")
        view = {k: selected[k] for k in fields}
        save(path, view)
        return view

    def exchange(self, label, req, cancel, seen):
        request = self.root / f"{label}.request.json"
        capture = self.root / f"{label}.sse"
        timing = self.root / f"{label}.wire.json"
        if not self.endpoint:
            require(tasks.typed_equal(load(request), req), "archived request changed")
            wire = load(timing)
            if wire["status"] != 200:
                require(not capture.exists(), "unexpected SSE on HTTP error")
                return [], wire
            with capture.open("rb") as raw:
                return stream(raw), wire

        save(request, req)
        conn = self.connect()
        wire = dict(first_content_ms=None)
        begin = time.monotonic_ns()
        rid = None

        def now():
            return (time.monotonic_ns()-begin)/1e6

        def each(event):
            nonlocal rid
            if rid is None:
                rid = event["id"]
                job_id(rid)
                require(rid not in seen, "duplicate stream ID")
            require(event["id"] == rid and event["model"] == req["model"] and
                    event["object"] == "chat.completion.chunk", "wrong stream")
            if wire["first_content_ms"] is None and event["choices"][0]["delta"].get("content"):
                wire["first_content_ms"] = now()
            if cancel and "cancel" not in wire and (after := cancel_at(event)):
                status, reply = self.query(CHAT + "/control", dict(id=rid))
                wire["cancel"] = dict(id=rid, after=after, status=status, ok=reply.get("ok"))

        try:
            conn.request("POST", CHAT, compact(req).encode(), {"Content-Type": "application/json"})
            res = conn.getresponse()
            wire["status"] = res.status
            if res.status != 200:
                wire["error"] = tasks.read_json(res.read(65536))["error"]
                return [], wire
            require(res.getheader("Content-Type", "").split(";")[0] == "text/event-stream", "expected SSE")
            with capture.open("xb") as raw:
                events = stream(res, raw, each)
            wire["client_ms"] = now()
            return events, wire
        finally:
            conn.close()
            save(timing, wire)


def run(io, tok, plan, refs=None):
    model, serial, external = plan["model"], plan["serial_only"], plan["external"]
    require(type(model) is str and model.strip() and all(type(x) is bool for x in (serial, external, plan["cancel"]))
            and not (serial and (external or plan["cancel"])) and external == (refs is not None),
            "invalid plan or missing reference directory")
    suite = cases(tok, model)
    require(plan["format"] == FORMAT and plan["cases_digest"] == fingerprint(suite), "fixture or schema changed")
    if refs is None:
        refs = {}
    seen = set()

    def obtain(label, key, expected, selector=None, *, cancel=False, denied=False):
        case = suite[key]
        req = case["req"].copy()
        if selector:
            req["gaudium_method"] = selector
        try:
            events, wire = io.exchange(label, req, cancel, seen)
            require(type(wire["status"]) is int, "invalid HTTP status")
            if denied:
                error = wire.get("error") or {}
                require(wire["status"] == 400 and not events and error.get("type") == "invalid_request_error"
                        and f"method '{selector}' is not available for this request" in error.get("message", ""),
                        "expected explicit method refusal")
                return None
            require(wire["status"] == 200, f"HTTP {wire['status']}")
            row = analyze(tok, case, req, events, wire, expected, cancel)
            require(row["id"] not in seen, "duplicate stream ID")
            seen.add(row["id"])
            return row
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError(f"{label}: {exc}") from exc

    if external:
        equivalent(refs["penalty"], obtain("startup", "penalty", "0"))
    else:
        refs["warm"] = obtain("ref-warm", "warm", "0", "0")
    view = None if serial else io.capabilities(model)
    selected = None if serial else method_of(model, view, external)
    observed, results = {}, {}
    for i, (key, case) in enumerate(suite.items()):
        expected = "0" if key in FALLBACK else selected
        selector = selected if key in ("ledger", "forks", "edge") else None
        if not serial and i % 2:
            observed[key] = obtain("candidate-" + key, key, expected, selector)
        if not external and key != "warm":
            refs[key] = obtain("ref-" + key, key, "0", "0")
        if serial:
            continue
        if key not in observed:
            observed[key] = obtain("candidate-" + key, key, expected, selector)
        row = observed[key]
        try:
            equivalent(refs[key], row)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        req, target = case["req"], case["target"]
        n = len(row["ids"])
        results[key] = dict(method=row["method"], engine=row["engine"], requested=selector or "default",
                            prompt=case["n"], cap=req["max_tokens"], n=n, seed=req["seed"], top_k=req["top_k"],
                            finish=row["finish"], logprob_rows=len(row["logprobs"]), same_ids_and_finish=True,
                            task_content=lookup.goal(key, target, row["content"]) if target else None,
                            drafted=row["drafted"], accepted=row["accepted"], steps=row["steps"],
                            al=(n-1)/row["steps"], ref_decode_tps=refs[key]["decode_tps"],
                            decode_tps=row["decode_tps"], ttft_ms=row["ttft_ms"], client_ms=row["client_ms"])

    for arm in ([refs] if serial else [refs, observed]):
        require(arm["seed-a"]["ids"] != arm["seed-b"]["ids"], "no observed sensitivity to high seed bits")
        equivalent(arm["seed-a"], arm["logs"], mirror=True)

    pinned, cancelled = {}, None
    if not serial:
        for method in ("df3p", "df7p"):
            denied = method not in view["selectable"]
            row = obtain("pin-" + method, "seed-a", method, method, denied=denied)
            if row:
                equivalent(refs["seed-a"], row)
                pinned[method] = dict(outcome="exercised", engine=row["engine"], drafted=row["drafted"])
            else:
                pinned[method] = dict(outcome="rejected", status=400)
        if plan["cancel"]:
            cut = obtain("cancel", "ledger", selected, selected, cancel=True)
            equivalent(refs["ledger"], cut, prefix=True)
            recovered = obtain("recovery", "ledger", selected, selected)
            equivalent(refs["ledger"], recovered)
            cancelled = dict(prefix_tokens=len(cut["ids"]), finish=cut["finish"], exact_prefix=True,
                             recovered_tokens=len(recovered["ids"]), recovered_finish=recovered["finish"])
    report = dict(format=FORMAT, serial_only=serial, external=external, selected=selected, pinned=pinned,
                  requests_checked=len(seen), lossless=True if not serial else None, pairs=len(results),
                  speculative_pairs=sum(row["method"] != "0" for row in results.values()),
                  tests=results, cancel=cancelled, high_seed_bits_changed_output=True, logprob_mirror_equal=True,
                  penalty_changed_output=refs["seed-a"]["ids"] != refs["penalty"]["ids"], lookup_hits=None,
                  evidence="The route reports combined draft counts. Individual lookup hits are unavailable.")
    return report, refs


def run_cli(args, tok):
    refs = None
    if args.reference:
        source = load(args.reference / "plan.json")
        require(source["serial_only"] is True, "expected a --serial-only capture directory")
        _, refs = run(Capture(args.reference), tok, source)
    if args.rescore:
        report, _ = run(Capture(args.rescore), tok, load(args.rescore / "plan.json"), refs)
        return report

    suite = cases(tok, args.alias)
    plan = dict(format=FORMAT, model=args.alias, serial_only=args.serial_only, external=bool(args.reference),
                cancel=not args.skip_cancel and not args.serial_only, cases_digest=fingerprint(suite))
    if args.dry_run:
        return dict(plan=plan, prompts={k: [c["n"], c["req"]["max_tokens"]] for k, c in suite.items()})
    io = Capture(args.out, args.base, args.timeout)
    args.out.mkdir(parents=True)
    save(args.out / "plan.json", plan)
    try:
        report, _ = run(io, tok, plan, refs)
        save(args.out / "summary.json", report)
        return report
    except Exception as exc:
        save(args.out / "failure.json", dict(error=str(exc)))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True, help="compiled host.rs helper")
    parser.add_argument("--model", type=Path, required=True, help="local Qwen4 tokenizer directory")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--base", help="existing loopback server, http://localhost:PORT")
    action.add_argument("--dry-run", action="store_true", help="print the plan without connecting")
    action.add_argument("--rescore", type=Path, help="replay a capture directory offline")
    parser.add_argument("--alias", help="served model ID, required for live runs and dry runs")
    parser.add_argument("--out", type=Path, help="new private directory for live captures")
    parser.add_argument("--timeout", type=float, default=300, help="socket timeout in seconds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serial-only", action="store_true", help="collect only forced K=0 controls")
    mode.add_argument("--reference", type=Path, help="replay a --serial-only control directory")
    parser.add_argument("--skip-cancel", action="store_true")
    args = parser.parse_args(argv)
    if args.rescore and (args.alias or args.serial_only or args.skip_cancel):
        parser.error("--rescore uses the archived plan")
    if not args.rescore and not (args.alias and args.alias.strip()):
        parser.error("provide --alias")
    if bool(args.base) != bool(args.out) or args.base == "" or not 0 < args.timeout < math.inf:
        parser.error("use --base with --out and a positive timeout")
    old_mask = os.umask(0o077)
    try:
        with host(args.host, args.model) as tok:
            result = run_cli(args, tok)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
            RecursionError, http.client.HTTPException) as exc:
        print(f"Verification failed. {exc}", file=sys.stderr)
        return 1
    finally:
        os.umask(old_mask)


if __name__ == "__main__":
    sys.exit(main())
