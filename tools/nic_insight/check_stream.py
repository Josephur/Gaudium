#!/usr/bin/env python3
"""Check live NIC readouts on a Gaudium server with a synthetic prompt.

Run after the server takes its normal card lease. The first stream asks for
readouts. A second greedy stream declines them and must return identical IDs.
Only counts and timings are printed. No requests or responses are recorded.
"""
import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import math
import ssl
import sys
import urllib.parse


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(x):
    return type(x) is int and x >= 0


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def parse(lines):
    events = []
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            require(events and "gaudium" in events[-1], "missing final generation report")
            return events
        event = json.loads(data)
        require(isinstance(event, dict) and "error" not in event, "stream reported an error")
        events.append(event)
    raise ValueError("incomplete SSE stream")


def inspect(events, expected, probes, dspine):
    report = events[-1]["gaudium"]
    timings = events[-1]["timings"]
    ids = report["tokens"]
    require(len(ids) >= 2 and all(map(uint, ids)), "no decoded token IDs")
    require(timings["predicted_n"] == len(ids), "token count differs from reported total")
    if dspine:
        require(report["method"].startswith("ds") and timings.get("draft_n", 0) > 0,
                "DSpine did not draft any tokens")
    radar, ranges, values, jobs = [], set(), set(), set()
    frames = 0
    for event in events:
        if "gaudium_insight" not in event:
            continue
        require(expected, "unexpected readouts on a request without active taps")
        item = event["gaudium_insight"]
        require("unavailable" not in item, "stream marked a readout unavailable")
        require(uint(item["job"]), "invalid readout job")
        jobs.add(item["job"])
        if "radar" in item:
            f = item["radar"]
            require("radar" in expected and uint(f["step"]), "unexpected radar")
            require(uint(f["from"]) and uint(f["to"]) and f["from"] < f["to"] <= len(ids),
                    "radar token range is invalid")
            require(number(f["core_us"]) and f["core_us"] > 0, "no radar core time")
            require(uint(f["n"]) and 0 < f["n"] <= 1024, "bad summary count")
            require(f["chunk_tokens"] in (32, 64, 128, 256, 512, 1024), "bad chunk size")
            heat = base64.b64decode(f["heat"], validate=True)
            require(len(heat) == f["n"], "heat size differs from summary count")
            top = sorted(([i, v] for i, v in enumerate(heat) if v), key=lambda x: (-x[1], x[0]))[:8]
            require(top == f["top"], "top chunks disagree with heat")
            radar.append(heat)
        for f in item.get("probes", []):
            require("probes" in expected and uint(f["step"]), "unexpected probes")
            require(number(f["core_us"]) and f["core_us"] > 0, "no probe core time")
            require(uint(f["from"]) and 0 < len(f["v"]) <= 32, "invalid probe range")
            frames += 1
            for i, row in enumerate(f["v"], f["from"]):
                require(i < len(ids) and i not in ranges, "duplicate or excess probe token")
                require(len(row) == probes and all(map(number, row)), "invalid probe values")
                ranges.add(i)
                values.add(tuple(row))
    require(len(jobs) == int(bool(expected)), "missing or mixed readout jobs")
    if "radar" in expected:
        require(radar and any(len(set(h)) > 1 for h in radar),
                "no distinct radar heat values; use a longer prompt")
    if "probes" in expected:
        require(len(values) > 1, "probe rows missing or constant")
    return ids, dict(method=report["method"], tokens=len(ids), drafted=timings.get("draft_n", 0),
                     accepted=timings.get("draft_n_accepted", 0), radar_frames=len(radar),
                     max_chunks=max(map(len, radar), default=0), probe_frames=frames,
                     probe_tokens=len(ranges), decode_tok_s=report.get("decode_tok_s"),
                     token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


def run(args):
    url = urllib.parse.urlsplit(args.url)
    require(url.scheme in ("http", "https") and url.hostname and not url.username
            and not url.password and not url.query and not url.fragment and url.path in ("", "/"),
            "use a server origin without credentials or a path")
    kwargs = dict(host=url.hostname, port=url.port, timeout=args.timeout)
    if args.insecure_local:
        require(url.scheme == "https" and ipaddress.ip_address(url.hostname).is_loopback,
                "--insecure-local requires a loopback HTTPS address")
        kwargs["context"] = ssl._create_unverified_context()

    def request(path, data=None):
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        c = cls(**kwargs)
        try:
            c.request("GET" if data is None else "POST", path,
                      body=None if data is None else json.dumps(data),
                      headers={"Content-Type": "application/json"})
            reply = c.getresponse()
            require(reply.status == 200, f"server returned HTTP {reply.status}")
            return json.load(reply) if data is None else parse(reply)
        finally:
            c.close()

    expected = {"both": {"radar", "probes"}, "off": set()}.get(args.expect, {args.expect})
    model = urllib.parse.quote(args.model, safe="")
    prompt = "".join(f"Record {i}: the blue train carried {17*i+3} crates.\n"
                     for i in range(args.lines))
    body = dict(model=args.model, temperature=0, stream=True, max_tokens=args.max_tokens,
                messages=[dict(role="user", content=prompt +
                    "Summarize the first eight records in numbered sentences.")],
                gaudium_return_tokens=True, gaudium_insight=True)
    events = request("/v1/chat/completions", body)
    props = request("/props?model=" + model)
    require(props["model_alias"] == args.model, "wrong model in /props")
    meta = request("/v1/models/" + model)["meta"]
    if args.precision:
        require(meta["precision"] == args.precision, "incorrect target precision")
    caps = props.get("insight", {})
    if expected or args.declined:
        require(caps.get("decided") is True, "model load has not decided NIC availability")
    for key, name in [("radar", "radar"), ("probes", "mind_reader")]:
        feature = caps.get(name, {})
        require(feature.get("enabled", False) == (key in expected), f"{key} status disagrees")
        if key in args.declined:
            require(feature.get("unavailable"), f"no reason for declining {key}")
    count = len(caps.get("mind_reader", {}).get("probes", []))
    require("probes" not in expected or count > 0, "missing model probe metadata")
    ids, stats = inspect(events, expected, count, args.dspine)
    stats.update(precision=meta["precision"], probe_width=count)
    if expected:
        body["gaudium_insight"] = False
        control, _ = inspect(request("/v1/chat/completions", body), set(), 0, args.dspine)
        require(control == ids, "opting out changed generated token IDs")
        stats["opt_out_exact"] = True
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expect", choices=["both", "radar", "probes", "off"], default="both")
    parser.add_argument("--declined", choices=["radar", "probes"], action="append", default=[])
    parser.add_argument("--precision", choices=["fp8", "bf16", "hybrid-moe-fp8"])
    parser.add_argument("--dspine", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--lines", type=int, default=96)
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--insecure-local", action="store_true")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
        sys.exit(f"NIC stream check failed: {error}")
