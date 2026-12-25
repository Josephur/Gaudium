#!/usr/bin/env python3
"""Gaudium bench client: one JSONL record per timed run, in the format of docs/bench.md.

Two ways to drive the engine:

  server    requests to a running `gaudium --serve` (OpenAI chat API). Each request names its
            method (`gaudium_method`, e.g. `0` for the plain K=0 loop), asks for its token ids
            (`gaudium_return_tokens`) and a cold prefill (`cache_prompt: false`). Prefill and
            decode come from the server's own timings; the client's time to first token is
            recorded beside them. The configuration (weight / K/V / state / drafter precision,
            context, drafter) is read from the server's model description (`/props`).

              tools/bench/bench.py server --base http://localhost:8090 --model <id> \\
                  --methods 0 --sampling greedy --sampling 1.0:20:0.95:0:7 \\
                  --repeats 3 --out results.jsonl --note "nothing else on the card"

            A server runs one method per model and sampling kind: a model with a drafter runs
            only its drafter's method and refuses `0`, so a speculative server's K=0
            reference comes from `generate --compare-k0`.

  generate  one `gaudium --generate` process per call (the engine with no server around it):
            the four prompts as requests of one loaded engine, every one R times after a
            warm-up, parsed from the engine's report lines. Options after `--` go to the
            engine as they are (model, kernels, --spec, --precision, --kv-cache, --max-ctx...).

              tools/bench/bench.py generate --gaudium ./gaudium --repeats 3 --out results.jsonl \\
                  -- --model <dir> --kernels <dir> --spec dspine --draft-model <dir> --compare-k0

The exactness reference of every record is stated in it: in server mode the run of the
reference method (`--ref-method`, default `0`, when it is among `--methods`) in the same process
with the same sampling (seed included); in generate mode the engine's own `--compare-k0` run when it was asked for.

Only the Python standard library is used. Exit status: 1 when a request failed, or when a run
that has a reference differs from it (`--allow-divergence` reports it without failing).
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import http.client
import shlex
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 1


# ---------------------------------------------------------------------------------- shared
def load_prompts(path, names):
    with open(path, encoding="utf-8") as f:
        prompts = json.load(f)["prompts"]
    if names:
        want = [n.strip() for n in names.split(",") if n.strip()]
        by = {p["name"]: p for p in prompts}
        missing = [n for n in want if n not in by]
        if missing:
            raise SystemExit(f"bench: unknown prompt(s) {missing}; known: {sorted(by)}")
        prompts = [by[n] for n in want]
    return prompts


def parse_sampling(spec):
    """`greedy`, or `T:top_k:top_p:min_p:seed` (missing fields: top_k 0, top_p 1, min_p 0, seed 0)."""
    if spec in ("greedy", "0"):
        return "greedy"
    parts = spec.split(":")
    if len(parts) > 5:
        raise argparse.ArgumentTypeError(f"--sampling {spec!r}: at most T:top_k:top_p:min_p:seed")
    try:
        t = float(parts[0])
        top_k = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        top_p = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        min_p = float(parts[3]) if len(parts) > 3 and parts[3] else 0.0
        seed = int(parts[4]) if len(parts) > 4 and parts[4] else 0
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--sampling {spec!r}: {e}") from None
    if t <= 0:
        return "greedy"
    return {"temperature": t, "top_k": top_k, "top_p": top_p, "min_p": min_p, "seed": seed}


def sampling_key(s):
    return "greedy" if s == "greedy" else json.dumps(s, sort_keys=True)


def host_load():
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def tokens_digest(tokens):
    return hashlib.sha256(",".join(str(t) for t in tokens).encode()).hexdigest()[:16]


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def decode_numbers(n_tokens, decode_ms, launches):
    """Decode rate with the first token excluded (it comes from the prefill), per launch figures."""
    steps_tokens = max(0, n_tokens - 1)
    out = {
        "decode_ms": round(decode_ms, 2) if decode_ms is not None else None,
        "decode_tok_s": round(1e3 * steps_tokens / decode_ms, 2) if decode_ms and steps_tokens else None,
        "launches": launches,
        "tok_per_launch": round(steps_tokens / launches, 3) if launches else None,
        "ms_per_launch": round(decode_ms / launches, 3) if launches and decode_ms else None,
    }
    return out


def base_record(args, mode):
    return {
        "schema": SCHEMA,
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "system": "gaudium",
        "variant": mode,
        "label": args.label,
        "notes": args.note,
    }


class Writer:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def write(self, rec):
        if self.f:
            self.f.write(json.dumps(rec, sort_keys=True) + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def summary_line(rec):
    agree = rec.get("agreement") or {}
    tag = "ref" if agree.get("is_reference") else (
        "same" if agree.get("identical") else
        ("DIFF@%s" % agree.get("first_divergence") if agree.get("identical") is False else "-"))
    samp = "greedy" if rec["sampling"] == "greedy" else "T=%g seed=%d" % (rec["sampling"]["temperature"], rec["sampling"]["seed"])
    return ("%-8s %-10s %-14s rep %d | ctx %5s | prefill %8s ms %9s tok/s | decode %4s tok %8s tok/s | %6s tok/launch | %s" % (
        rec["prompt_name"], rec.get("method") or rec.get("requested_method") or "-", samp, rec["repeat"],
        rec.get("context_tokens"), _f(rec.get("prefill_ms"), 1), _f(rec.get("prefill_tok_s"), 1),
        rec.get("gen_tokens"), _f(rec.get("decode_tok_s"), 2), _f(rec.get("tok_per_launch"), 3), tag))


def _f(v, d):
    return "-" if v is None else f"{v:.{d}f}"


# ---------------------------------------------------------------------------------- server mode
class Server:
    def __init__(self, base, api_key, timeout, insecure=False):
        self.base = base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        # --insecure: TLS without a certificate check, for a server reached by a name its certificate does not carry
        self.ssl = ssl._create_unverified_context() if insecure and self.base.startswith("https:") else None

    def _req(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        if self.api_key:
            req.add_header("Authorization", "Bearer " + self.api_key)
        return urllib.request.urlopen(req, timeout=self.timeout, context=self.ssl)

    @staticmethod
    def error_text(e):
        """An HTTP error with the server's own message, when it sent one."""
        if isinstance(e, urllib.error.HTTPError):
            try:
                body = json.loads(e.read() or b"{}")
                msg = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("error")
            except (ValueError, OSError, AttributeError):
                msg = None
            if msg:
                return f"HTTP {e.code}: {msg}"
        return str(e)

    def get(self, path):
        with self._req(path) as r:
            return json.loads(r.read())

    def chat(self, body, stream):
        """One chat request. Returns (final JSON-like dict with timings / gaudium / content, client TTFT ms, wall ms)."""
        t0 = time.monotonic()
        ttft = None
        with self._req("/v1/chat/completions", dict(body, stream=stream)) as r:
            if not stream:
                resp = json.loads(r.read())
                return resp, None, 1e3 * (time.monotonic() - t0)
            final = {"content": ""}
            buf = b""
            for chunk in iter(lambda: r.read1(65536) if hasattr(r, "read1") else r.read(65536), b""):
                buf += chunk
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    for line in event.split(b"\n"):
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            continue
                        j = json.loads(data)
                        if "error" in j:
                            raise RuntimeError(f"server error mid-stream: {j['error']}")
                        for ch in j.get("choices") or []:
                            d = ch.get("delta") or {}
                            text = (d.get("content") or "") + (d.get("reasoning_content") or "")
                            if text and ttft is None:
                                ttft = 1e3 * (time.monotonic() - t0)
                            final["content"] += d.get("content") or ""
                            if ch.get("finish_reason"):
                                final["finish_reason"] = ch["finish_reason"]
                        for k in ("timings", "gaudium", "usage"):
                            if k in j:
                                final[k] = j[k]
            return final, ttft, 1e3 * (time.monotonic() - t0)


def model_config(props, model):
    """What the server says about how the model runs: from /props `model_desc`, else nothing."""
    desc = props.get("model_desc") or {}
    prec = desc.get("precision") or {}
    drafter = desc.get("drafter") or {}
    return {
        "model": model or props.get("model_alias"),
        "precision": prec.get("weights"),
        "kv_cache_precision": prec.get("kv"),
        "state_precision": prec.get("state"),
        "draft_precision": prec.get("drafter"),
        "drafters": desc.get("drafters"),
        "draft_model": drafter.get("checkpoint"),
        "draft_k": ",".join(str(k) for k in drafter["draft_k"]) if isinstance(drafter.get("draft_k"), list) else drafter.get("draft_k"),
        "n_ctx": desc.get("n_ctx") or (props.get("default_generation_settings") or {}).get("n_ctx"),
        "server_build": props.get("build_info") or props.get("version"),
        "model_desc": desc or None,
    }


def run_server(args):
    srv = Server(args.base, args.api_key or os.environ.get("GAUDIUM_API_KEY", ""), args.timeout, args.insecure)
    prompts = load_prompts(args.prompts, args.only)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] or [""]
    samplings = args.sampling or ["greedy"]
    ref_method = args.ref_method if args.ref_method in methods else None
    if ref_method is not None:  # the reference runs first, so every other run of the same prompt has it
        methods = [ref_method] + [m for m in methods if m != ref_method]
    props_path = "/props" + (f"?model={urllib.request.quote(args.model)}" if args.model else "")
    model = args.model or srv.get(props_path).get("model_alias")
    check_methods(served_methods(srv, model), methods, samplings, ref_method)
    out = Writer(args.out)
    failed = diverged = 0
    refs = {}
    try:
        # warm-up: every method and prompt once, short, so no timed prefill loads or compiles a recipe for its length
        for m in methods:
            for p in prompts:
                for _ in range(args.warmup):
                    body = dict(request_body(args, p, m, samplings[0]), max_tokens=min(args.max_tokens, 16))
                    try:
                        srv.chat(body, args.stream)
                    except REQUEST_ERRORS as e:
                        print(f"bench: warm-up of {p['name']} method {m!r} failed: {Server.error_text(e)}", file=sys.stderr)
        # the configuration once the model is loaded: a parked model's description leaves out what only loading tells
        cfg = model_config(srv.get(props_path), args.model)
        for rep in range(1, args.repeats + 1):
            for p in prompts:
                for s in samplings:
                    for m in methods:
                        rec = base_record(args, "server")
                        rec.update({k: v for k, v in cfg.items() if k != "model_desc"})
                        rec.update({"prompt_name": p["name"], "prompt_type": p["type"], "requested_method": m or None,
                                    "sampling": s, "max_tokens": args.max_tokens, "repeat": rep,
                                    "think": not args.no_think, "cold_prefill": True})
                        rec["host_load"] = {"start": host_load()}
                        try:
                            resp, ttft, wall = srv.chat(request_body(args, p, m, s), args.stream)
                        except REQUEST_ERRORS as e:
                            resp, err = None, Server.error_text(e)
                        else:
                            err = response_problem(resp)
                        if err:
                            failed += 1
                            rec["error"] = err
                            out.write(rec)
                            print(f"bench: {p['name']} method {m!r}: {err}", file=sys.stderr)
                            continue
                        rec["host_load"]["end"] = host_load()
                        fill_server_record(rec, resp, ttft, wall)
                        key = (p["name"], sampling_key(s))
                        toks = resp["gaudium"]["tokens"]
                        if m == ref_method and rep == 1:
                            refs[key] = toks
                        rec["agreement"] = agreement(toks, refs.get(key), m == ref_method and rep == 1,
                                                     f"method {ref_method!r} in the same server, same sampling" if ref_method is not None else None)
                        if rec["agreement"].get("identical") is False:
                            diverged += 1
                        if args.keep_tokens:
                            rec["tokens"] = toks
                        out.write(rec)
                        print(summary_line(rec), flush=True)
    finally:
        out.close()
    return report_exit(failed, diverged, args.allow_divergence)


# what a request can fail with: HTTP and socket errors, a stream cut short, a body that is not JSON, a server error event
REQUEST_ERRORS = (urllib.error.URLError, http.client.HTTPException, RuntimeError, OSError, ValueError)


def response_problem(resp):
    """Why a reply that came back can not be a record (None when it can): it must carry timings and its token ids."""
    if not isinstance(resp.get("timings"), dict):
        return "the reply has no timings"
    toks = (resp.get("gaudium") or {}).get("tokens")
    if not isinstance(toks, list) or not toks:
        return "the reply has no token ids (gaudium.tokens): no identity can be checked"
    return None


def served_methods(srv, model):
    """{"greedy": method, "sampled": method, "selectable": [method, ...]} the server runs for `model` (from
    /gaudium/engine), or None if it does not say. `selectable` lists every method a request may name, `0` (no
    speculation) among them when the model's drafter can be left out of a request; an older server does not say."""
    try:
        eng = srv.get("/gaudium/engine")
    except REQUEST_ERRORS:
        return None
    for m in eng.get("models") or []:
        if str(m.get("id", "")).lower() == str(model or "").lower() and m.get("greedy") and m.get("sampled"):
            return {"greedy": m["greedy"], "sampled": m["sampled"], "selectable": list(m.get("selectable") or [])}
    return None


def check_methods(served, methods, samplings, ref_method):
    """A server runs one method per model and sampling kind, and `0` (no speculation) where it lists `0` among the
    selectable methods: stop before the first request when a named method is not one of those."""
    if served is None:
        return
    off_ok = "0" in served.get("selectable", [])
    bad = sorted({(m, "greedy" if s == "greedy" else "sampled") for m in methods if m for s in samplings
                  if m != served["greedy" if s == "greedy" else "sampled"] and not (m == "0" and off_ok)})
    if not bad:
        return
    lines = [f"method {m!r} ({kind} requests): this server runs {served[kind]!r}" for m, kind in bad]
    hint = ""
    if ref_method is not None and any(m == ref_method for m, _ in bad):
        hint = ("\n  The reference method is not served: this server can not leave the model's drafter out of a "
                "request (an older server, or Gemma 4 in lanes). For the K=0 reference use `generate` with "
                "--compare-k0, or a server whose model has no drafter; --ref-method <served method> checks that "
                "repeats agree, not exactness.")
    raise SystemExit("bench: " + "\n  ".join(lines) + hint)


def request_body(args, prompt, method, sampling):
    body = {
        "messages": [{"role": "user", "content": prompt["prompt"]}],
        "max_tokens": args.max_tokens,
        "cache_prompt": False,
        "gaudium_return_tokens": True,
        # a fixed day: a template that writes the date (Muse Glimmer's) then gives the same prompt on every day
        "chat_template_kwargs": {"current_date": "2026-12-24"},
    }
    if args.model:
        body["model"] = args.model
    if method:
        body["gaudium_method"] = method
    if args.no_think:
        body["chat_template_kwargs"]["enable_thinking"] = False
    if sampling == "greedy":
        body["temperature"] = 0.0
    else:
        body.update(sampling)
    return body


def fill_server_record(rec, resp, ttft_ms, wall_ms):
    t = resp.get("timings") or {}
    g = resp.get("gaudium") or {}
    prompt_n, cache_n = t.get("prompt_n"), t.get("cache_n") or 0
    n = t.get("predicted_n") or len(g.get("tokens") or [])
    rec["method"] = g.get("engine_method") or g.get("method")
    rec["context_tokens"] = (prompt_n or 0) + cache_n if prompt_n is not None else None
    rec["reused_tokens"] = cache_n
    rec["gen_tokens"] = n
    rec["prefill_ms"] = t.get("prompt_ms")
    rec["prefill_tok_s"] = round(1e3 * prompt_n / t["prompt_ms"], 1) if prompt_n and t.get("prompt_ms") else None
    rec["ttft_client_ms"] = round(ttft_ms, 1) if ttft_ms is not None else None
    rec["wall_ms"] = round(wall_ms, 1)
    rec["queued_ms"] = g.get("queued_ms")
    rec.update(decode_numbers(n, t.get("predicted_ms"), t.get("launches")))
    if t.get("draft_n"):
        rec["drafted"] = t["draft_n"]
        rec["accepted"] = t.get("draft_n_accepted", 0)
        rec["acceptance"] = round(rec["accepted"] / rec["drafted"], 4)
    if g.get("aseq") is not None:
        rec["accept_sequence"] = g["aseq"]
    rec["finish_reason"] = resp.get("finish_reason") or ((resp.get("choices") or [{}])[0].get("finish_reason"))
    rec["tokens_sha256"] = tokens_digest(g.get("tokens") or [])


def agreement(tokens, ref, is_reference, reference_desc):
    if is_reference:
        return {"reference": reference_desc, "is_reference": True}
    if not ref or not reference_desc:  # no reference run, or it failed: nothing to compare with
        return {"reference": None}
    d = first_divergence(tokens, ref)
    return {"reference": reference_desc, "identical": d is None, "first_divergence": d}


def report_exit(failed, diverged, allow_div):
    if failed:
        print(f"bench: {failed} request(s) failed", file=sys.stderr)
    if diverged:
        print(f"bench: {diverged} run(s) differ from their reference", file=sys.stderr)
    return 1 if failed or (diverged and not allow_div) else 0


# ---------------------------------------------------------------------------------- generate mode
PREFILL_RE = re.compile(r"\[gaudium\] prefill: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| decode: (\d+) tok in ([\d.]+) ms "
                        r"\(([\d.]+) tok/s, ([\d.]+) ms/step\) \| eos=(\w+)")
METHOD_RE = re.compile(r"\[gaudium\] method: (.+?) \| launches: (\d+) \| tokens/launch: ([\d.]+) \| ms/launch: ([\d.]+)"
                       r"(?: \| drafts accepted: (\d+)/(\d+) \([\d.]+%\))?(?: \| accept/pos: ([\d. ]+))?")
IDENT_RE = re.compile(r"\[gaudium\] IDENTITY vs K=0 \(([^)]*)\): (.*)")
DIVERGE_RE = re.compile(r"FIRST DIVERGENCE at generated index (\d+)")
LENGTH_RE = re.compile(r"LENGTH DIFFERS \(K=0 (\d+) tokens, speculative (\d+)\)")  # equal up to the shorter: forks there
PRECISION_RE = re.compile(r"\[gaudium\] precision: (\S+) weights")  # printed with --verbose
TOKENS_RE = re.compile(r"^TOKENS: \[(.*)\]$")
RECIPE_RE = re.compile(r"\[gaudium\] prefill includes ([\d.]+) ms loading / compiling")


def parse_generate_log(text):
    """The engine's report lines -> one dict per request, in request order."""
    reqs, pending_tokens = [], None
    for line in text.splitlines():
        line = line.rstrip()
        m = TOKENS_RE.match(line)
        if m:
            pending_tokens = [int(x) for x in m.group(1).split(",") if x.strip()]
            continue
        m = PREFILL_RE.search(line)
        if m:
            reqs.append({"context_tokens": int(m.group(1)), "prefill_ms": float(m.group(2)), "prefill_tok_s": float(m.group(3)),
                         "decode_tokens": int(m.group(4)), "decode_ms": float(m.group(5)), "eos": m.group(8) == "true",
                         "tokens": pending_tokens})
            pending_tokens = None
            continue
        if not reqs:
            continue
        cur = reqs[-1]
        m = RECIPE_RE.search(line)
        if m:
            cur["recipe_ms"] = float(m.group(1))
            continue
        m = METHOD_RE.search(line)
        if m:
            cur.update({"method": m.group(1), "launches": int(m.group(2)), "tok_per_launch": float(m.group(3)),
                        "ms_per_launch": float(m.group(4))})
            if m.group(5):
                cur["accepted"], cur["drafted"] = int(m.group(5)), int(m.group(6))
            if m.group(7):
                cur["accept_per_pos"] = [float(x) for x in m.group(7).split()]
            continue
        m = IDENT_RE.search(line)
        if m:
            verdict = m.group(2)
            d, n = DIVERGE_RE.search(verdict), LENGTH_RE.search(verdict)
            first = int(d.group(1)) if d else (min(int(n.group(1)), int(n.group(2))) if n else None)
            cur["identity"] = {"sampling": m.group(1), "identical": verdict.startswith("identical"),
                               "first_divergence": first, "text": verdict}
    return reqs


def public_args(argv):
    """The engine's options as a record keeps them: a path is reduced to its last part (no site paths in records)."""
    return [os.path.basename(os.path.normpath(a)) if a.startswith("/") else
            (a.split("=", 1)[0] + "=" + os.path.basename(os.path.normpath(a.split("=", 1)[1]))
             if "=" in a and a.split("=", 1)[1].startswith("/") else a) for a in argv]


def generate_value(argv, flag, default=None):
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


# engine options that give one prompt more or fewer requests than the plan, or take the plan's place
PLAN_OPTIONS = ("--prompt", "--prompt-file", "--also-prompt-file", "--prompt-ids-file", "--also-prompt-ids-file", "--repeat",
                "--sweep-draft-k", "--width-sweep", "--sampling", "--max-new", "--after-ids-file", "--after-prompt-file",
                "--parallel")


def run_generate(args, engine_args):
    given = sorted({a.split("=", 1)[0] for a in engine_args if a.split("=", 1)[0] in PLAN_OPTIONS})
    if given:
        raise SystemExit(f"bench: the harness plans the requests (--prompts, --repeats, --max-tokens); do not pass {given} "
                         "to the engine")
    prompts = load_prompts(args.prompts, args.only)
    sampling = parse_sampling(generate_value(engine_args, "--temperature", "0") + ":" +
                              generate_value(engine_args, "--top-k", "0") + ":" + generate_value(engine_args, "--top-p", "1") +
                              ":" + generate_value(engine_args, "--min-p", "0") + ":" + generate_value(engine_args, "--seed", "0"))
    plan = [(p, 0) for p in prompts[:1]] * args.warmup + [(p, r) for r in range(1, args.repeats + 1) for p in prompts]
    with tempfile.TemporaryDirectory(prefix="gaudium-bench-") as tmp:
        files = []
        for p in prompts:
            path = os.path.join(tmp, p["name"] + ".txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(p["prompt"])
            files.append(path)
        by_name = dict(zip((p["name"] for p in prompts), files))
        cmd = [args.gaudium, "--generate", "--chat", "--max-new", str(args.max_tokens), "--dump-tokens"]
        if args.no_think:
            cmd.append("--no-think")
        cmd += ["--prompt-file", by_name[plan[0][0]["name"]]]
        for p, _ in plan[1:]:
            cmd += ["--also-prompt-file", by_name[p["name"]]]
        cmd += engine_args
        print("bench: " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr, flush=True)
        load0 = host_load()
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except OSError as e:
            raise SystemExit(f"bench: can not run the engine {args.gaudium!r}: {e}")
        load1 = host_load()
    log = proc.stderr
    if args.log:
        with open(args.log, "w", encoding="utf-8") as f:
            f.write(log)
    reqs = parse_generate_log(log)
    printed = PRECISION_RE.search(log)
    k0 = "--compare-k0" in engine_args or "--k0-first" in engine_args
    if len(reqs) != len(plan):  # a short or unexpected log: pairing its lines with the plan would misattribute numbers
        print(f"bench: expected {len(plan)} requests in the engine's log, found {len(reqs)}; no records written"
              + (f"; the engine exited with status {proc.returncode}" if proc.returncode else "") + "; its last lines:\n"
              + "\n".join(log.splitlines()[-15:]), file=sys.stderr)
        return 1
    out = Writer(args.out)
    diverged = 0
    # an opt-in FP8 readout matrix is a precision of its own: its rows never merge with the BF16 head's
    lm_head = generate_value(engine_args, "--lm-head", "bf16")
    lm_head = "" if lm_head == "bf16" else f" (lm-head {lm_head})"
    try:
        for (p, rep), r in zip(plan, reqs):
            if rep == 0:
                continue
            rec = base_record(args, "generate")
            rec.update({
                "model": os.path.basename(os.path.normpath(generate_value(engine_args, "--model", "") or "")) or None,
                "precision": (printed.group(1) if printed else generate_value(engine_args, "--precision", "auto")) + lm_head,
                "kv_cache_precision": generate_value(engine_args, "--kv-cache", "bf16"),
                "drafter": generate_value(engine_args, "--spec"),
                "draft_model": os.path.basename(os.path.normpath(generate_value(engine_args, "--draft-model", "") or "")) or None,
                "draft_k": generate_value(engine_args, "--draft-k"),
                "n_ctx": int(generate_value(engine_args, "--max-ctx", "4096")),
                "engine_args": public_args(engine_args),
                "prompt_name": p["name"], "prompt_type": p["type"], "sampling": sampling,
                "max_tokens": args.max_tokens, "repeat": rep, "think": not args.no_think, "cold_prefill": True,
                "host_load": {"start": load0, "end": load1},
                "method": r.get("method") or "0",
                "context_tokens": r["context_tokens"], "gen_tokens": r["decode_tokens"] + 1,
                "prefill_ms": r["prefill_ms"], "prefill_tok_s": r["prefill_tok_s"],
                "recipe_ms_in_prefill": r.get("recipe_ms"),
            })
            rec.update(decode_numbers(r["decode_tokens"] + 1, r["decode_ms"], r.get("launches")))
            if r.get("drafted"):
                rec.update({"drafted": r["drafted"], "accepted": r["accepted"],
                            "acceptance": round(r["accepted"] / r["drafted"], 4), "accept_per_pos": r.get("accept_per_pos")})
            if r.get("tokens") is not None:
                rec["tokens_sha256"] = tokens_digest(r["tokens"])
                if args.keep_tokens:
                    rec["tokens"] = r["tokens"]
            ident = r.get("identity")
            if ident:
                rec["agreement"] = {"reference": "the engine's own K=0 run (--compare-k0), same sampling",
                                    "identical": ident["identical"], "first_divergence": ident["first_divergence"]}
                if not ident["identical"]:
                    diverged += 1
            else:
                rec["agreement"] = {"reference": None if not k0 else "missing: no IDENTITY line"}
            out.write(rec)
            print(summary_line(rec), flush=True)
    finally:
        out.close()
    failed = 0
    if proc.returncode != 0:
        print(f"bench: the engine exited with status {proc.returncode}; its last lines:\n" + "\n".join(log.splitlines()[-15:]),
              file=sys.stderr)
        failed += 1
    return report_exit(failed, diverged, args.allow_divergence)


# ---------------------------------------------------------------------------------- main
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    engine_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, engine_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="docs/bench.md describes the record format and the comparison script.")
    sub = ap.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prompts", default=os.path.join(HERE, "prompts.json"), help="prompt file (default: the four standard prompts)")
    common.add_argument("--only", help="comma-separated prompt names to run (default: all)")
    common.add_argument("--max-tokens", type=int, default=256, help="tokens to generate per request (default: 256)")
    common.add_argument("--repeats", type=int, default=3, help="timed repeats of every run (default: 3)")
    common.add_argument("--warmup", type=int, default=1, help="untimed warm-up requests first (default: 1)")
    common.add_argument("--no-think", action="store_true", help="render the prompts with thinking off")
    common.add_argument("--out", help="append the records to this JSONL file")
    common.add_argument("--label", help="a name for this configuration in comparisons (e.g. the branch)")
    common.add_argument("--note", default="", help="what else ran on the card or the host, and anything not like-for-like")
    common.add_argument("--keep-tokens", action="store_true", help="store the generated token ids in each record")
    common.add_argument("--allow-divergence", action="store_true", help="report runs that differ from their reference, exit 0")
    s = sub.add_parser("server", parents=[common], help="drive a running gaudium --serve")
    s.add_argument("--base", default="http://localhost:8090")
    s.add_argument("--model", help="served model id (default: the server's default model)")
    s.add_argument("--api-key", help="API key (default: GAUDIUM_API_KEY from the environment)")
    s.add_argument("--insecure", action="store_true", help="https without a certificate check (a local server whose certificate names another host)")
    s.add_argument("--methods", default="", help="comma-separated gaudium_method values (e.g. 0,ds-ap); default: the model's default")
    s.add_argument("--ref-method", default="0", help="the method every other run is compared with (default: 0, the K=0 loop)")
    s.add_argument("--sampling", action="append", type=parse_sampling,
                   help="greedy, or T:top_k:top_p:min_p:seed (repeatable; default greedy)")
    s.add_argument("--no-stream", dest="stream", action="store_false", help="plain requests (no client time to first token)")
    s.add_argument("--timeout", type=float, default=900.0)
    g = sub.add_parser("generate", parents=[common], help="run gaudium --generate (options after -- go to the engine)")
    g.add_argument("--gaudium", default="gaudium", help="the engine binary (default: gaudium on PATH)")
    g.add_argument("--log", help="keep the engine's stderr in this file")
    args = ap.parse_args(argv)
    if args.mode == "server":
        if engine_args:
            ap.error("options after -- are for generate mode")
        return run_server(args)
    return run_generate(args, engine_args)


if __name__ == "__main__":
    sys.exit(main())
