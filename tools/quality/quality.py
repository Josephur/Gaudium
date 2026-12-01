#!/usr/bin/env python3
"""Quality suite: how far a precision variant (FP8 weights, FP8 K/V cache) moves from the BF16 reference (docs/quality.md).

    tools/quality/quality.py --models <dir> --kernels <dir> --cache-dir <dir> [--gaudium <bin>] [--full] [--out <dir>]

Every variant of tools/quality/variants.json runs the same inputs at K = 0 (greedy, non-speculative), three engine
processes each, one after another:

  gen     the agreement prompt (its greedy stream) and the needle prompts (a passkey hidden in a long synthetic text,
          at a few context lengths; the answer must contain it)
  ppl     the committed texts (tools/quality/data/, one document) teacher-forced after a short prefix: perplexity and
          top-1 accuracy
  agree   the reference's greedy stream of the agreement prompt teacher-forced: top-1 agreement with the reference (the
          positions where the variant's own greedy choice differs) and its mean NLL (the reference scores its own stream,
          so the difference is how much less likely the variant finds the reference's tokens)

The first variant is the reference. The scores go to stdout as a Markdown table and to <out>/score.json; the exit status
is 1 when a variant is outside the bars of variants.json (perplexity ratio, agreement, every needle found) or a process
failed. --build-cache compiles every process's recipes without the card; --dry-run prints the commands.

This opens the card: run it under the card lock of your site, with nothing else holding the device, by hand.
"""

import argparse
import datetime
import json
import math
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

NLL_RE = re.compile(r"teacher-forced NLL: ([\d.]+) \| PPL: ([\d.]+) \((\d+) tokens, top-1 agree: ([\d.]+)%\)")
FORCED_RE = re.compile(r"teacher-forced (\d+) positions: (\d+) disagree with greedy K=0")
TOKENS_RE = re.compile(r"^TOKENS: \[(.*)\]$", re.M)
PREFILL_RE = re.compile(r"\[gaudium\] prefill: (\d+) tok in")
IDS_RE = re.compile(r"^ids=\[(.*)\]$", re.M)

PREFIX_TOKENS = 16

# ------------------------------------------------------------------------------------------ inputs
WORDS = ("amber basalt cedar delta ember fjord garnet harbor indigo juniper kestrel lagoon meadow nickel orchard pebble "
         "quarry russet sable tundra umber valley willow xenon yarrow zephyr").split()
VERBS = "counted carried painted measured traded sorted mended weighed planted gathered".split()
NOUNS = "barrels lanterns ropes baskets bells crates nets saddles kettles ladders".split()


def haystack_sentence(rng):
    # numbers everywhere, so the passkey is not the only number in the text (decoys)
    return (f"In the {rng.choice(WORDS)} district the {rng.choice(WORDS)} guild {rng.choice(VERBS)} "
            f"{rng.randint(2, 9999)} {rng.choice(NOUNS)} on day {rng.randint(1, 365)}.")


def needle_text(n_chars, depth, passkey, seed):
    """A synthetic text of about n_chars characters with the passkey sentence at `depth` (0..1) of it."""
    rng = random.Random(seed)
    parts, size = [], 0
    while size < n_chars:
        s = haystack_sentence(rng)
        parts.append(s)
        size += len(s) + 1
    at = int(len(parts) * depth)
    parts.insert(at, f"Remember this: the passkey is {passkey}. The passkey is {passkey}.")
    return " ".join(parts)


def needle_prompt(body):
    return ("Below is a long record of a market town. Somewhere in it is a passkey.\n\n" + body +
            "\n\nWhat is the passkey stated in the record above? Answer with the number only.")


def tokenize(gaudium, model_dir, text):
    p = subprocess.run([gaudium, "--tokenize", model_dir, text], capture_output=True, text=True, timeout=600)
    m = IDS_RE.search(p.stdout)
    if p.returncode != 0 or not m:
        raise SystemExit(f"quality: --tokenize failed ({p.returncode}): {p.stderr.strip()[-300:]}")
    return [int(x) for x in m.group(1).split(",") if x.strip()]


def write_ids(path, ids):
    with open(path, "w") as f:
        f.write(",".join(str(i) for i in ids) + "\n")


def contains(seq, sub):
    return any(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1)) if sub else False


# ------------------------------------------------------------------------------------------ runner
STOP_WAIT_S = 300   # how long an engine may take to drain and exit after SIGTERM


def stop_engine(proc):
    """SIGTERM, so the engine drains what it queued on the card before it exits (AGENTS.md section 8). False when it is
    still running after STOP_WAIT_S: it is left running, and the caller must start nothing else on the card."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            return False
    return True


class Suite:
    def __init__(self, a, cfg):
        self.a, self.cfg = a, cfg
        self.model_dir = os.path.join(a.models, cfg["model"])
        self.common = ["--model", self.model_dir, "--kernels", a.kernels] + (["--cache-dir", a.cache_dir] if a.cache_dir else [])
        self.inp = os.path.join(a.out, "inputs")
        os.makedirs(self.inp, exist_ok=True)

    def prepare(self):
        """Token-id files of the texts and the needle prompts (host only: the model's tokenizer, no card)."""
        a, cfg = self.a, self.cfg
        prep = {"texts": [], "needles": []}
        # the texts as one document (one engine process scores them all): each one's first ppl_tokens tokens
        ids, names = [], []
        for name in cfg["texts"]:
            with open(os.path.join(DATA, name), encoding="utf-8") as f:
                part = tokenize(a.gaudium, self.model_dir, f.read() + "\n\n")
            ids += part[:a.ppl_tokens]
            names.append(name)
        pre, rest = os.path.join(self.inp, "texts.prefix.ids"), os.path.join(self.inp, "texts.rest.ids")
        write_ids(pre, ids[:PREFIX_TOKENS])
        write_ids(rest, ids[PREFIX_TOKENS:])
        prep["texts"].append({"name": "+".join(names), "prefix": pre, "rest": rest, "scored": len(ids) - PREFIX_TOKENS})
        # the chars per token of this tokenizer on the haystack, measured on a sample
        sample = needle_text(20000, 0.5, 11111, 0)
        cpt = len(sample) / max(1, len(tokenize(a.gaudium, self.model_dir, sample)))
        lengths = cfg["needle_tokens_full"] if a.full else cfg["needle_tokens"]
        rng = random.Random(1234)
        for n in lengths:
            for depth in (0.1, 0.5, 0.9):
                key = rng.randint(10000, 99999)
                body = needle_text(int(n * cpt), depth, key, seed=n * 10 + int(depth * 10))
                path = os.path.join(self.inp, f"needle-{n}-{int(depth * 100)}.txt")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(needle_prompt(body))
                # the passkey as the tokenizer writes it after a space and alone (digits may be split either way)
                forms = [tokenize(a.gaudium, self.model_dir, s) for s in (str(key), f" {key}")]
                prep["needles"].append({"tokens": n, "depth": depth, "passkey": key, "path": path, "forms": forms})
        agree = os.path.join(self.inp, "agree.txt")
        with open(agree, "w", encoding="utf-8") as f:
            f.write(cfg["agreement_prompt"])
        prep["agree"] = agree
        longest = max(lengths) + 512
        prep["max_ctx"] = int(math.ceil(longest / 4096.0) * 4096)
        with open(os.path.join(self.inp, "prepared.json"), "w") as f:
            json.dump(prep, f, indent=1)
        return prep

    def run(self, cmd, name):
        log = os.path.join(self.a.out, name + ".log")
        print("  $ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        if self.a.dry_run:
            return 0, ""
        t0 = time.monotonic()
        with open(log, "w", encoding="utf-8") as err, open(os.path.join(self.a.out, name + ".out"), "w", encoding="utf-8") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=err)
            try:
                rc = p.wait(timeout=self.a.timeout)
            except subprocess.TimeoutExpired:
                # never SIGKILL an engine that may have launches queued (AGENTS.md section 8): SIGTERM, wait for it
                rc = "timeout"
                if not stop_engine(p):
                    raise SystemExit(f"quality: {cmd[0]} (pid {p.pid}) did not exit {STOP_WAIT_S} s after SIGTERM; it is "
                                     "left running (stop it by hand, never with SIGKILL); stopping here")
            except BaseException:
                # cancelled (Ctrl-C, or SIGTERM to the suite): the engine drains and exits before the suite does
                print(f"quality: cancelled; stopping {cmd[0]} (pid {p.pid}) with SIGTERM and waiting for it", file=sys.stderr)
                if not stop_engine(p):
                    print(f"quality: pid {p.pid} did not exit {STOP_WAIT_S} s after SIGTERM; it is left running: stop it by "
                          "hand, never with SIGKILL", file=sys.stderr)
                raise
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
        print(f"  exit {rc} after {time.monotonic() - t0:.0f} s", flush=True)
        return rc, text

    def engine(self, variant, extra):
        mode = "--build-cache" if self.a.build_cache else "--generate"
        args = [x.replace("{models}", self.a.models) for x in variant["args"]]
        return [self.a.gaudium, mode] + self.common + args + extra + self.a.extra

    def variant(self, v, prep, ref_stream):
        res = {"variant": v["name"], "failures": []}
        # gen: the agreement prompt, then every needle prompt
        gen = ["--chat", "--no-think", "--max-new", str(self.a.gen_tokens), "--dump-tokens", "--max-ctx", str(prep["max_ctx"]),
               "--prompt-file", prep["agree"]] + [x for n in prep["needles"] for x in ("--also-prompt-file", n["path"])]
        rc, log = self.run(self.engine(v, gen), f"{v['name']}-gen")
        streams = [[int(x) for x in m.split(",") if x.strip()] for m in TOKENS_RE.findall(log)]
        if rc != 0 or (not self.a.dry_run and not self.a.build_cache and len(streams) != 1 + len(prep["needles"])):
            res["failures"].append(f"gen: exit {rc}, {len(streams)} streams for {1 + len(prep['needles'])} prompts")
        if streams:
            res["stream"] = streams[0]
            res["needles"] = []
            for n, s in zip(prep["needles"], streams[1:]):
                found = any(contains(s, f) for f in n["forms"])
                res["needles"].append({"tokens": n["tokens"], "depth": n["depth"], "found": found})
        # ppl: each text teacher-forced after its prefix
        res["ppl"] = []
        for t in prep["texts"]:
            rc, log = self.run(self.engine(v, ["--prompt-ids-file", t["prefix"], "--force-tokens-file", t["rest"],
                                               "--max-new", str(t["scored"]), "--no-eos", "--max-ctx", "4096"]),
                               f"{v['name']}-ppl")
            m = NLL_RE.search(log)
            if self.a.dry_run:
                pass
            elif self.a.build_cache:
                if rc != 0:
                    res["failures"].append(f"ppl {t['name']}: exit {rc}")
            elif m and rc == 0 and int(m.group(3)) == t["scored"]:
                res["ppl"].append({"text": t["name"], "nll": float(m.group(1)), "ppl": float(m.group(2)), "tokens": int(m.group(3)),
                                   "top1": float(m.group(4)) / 100})
            else:
                # a score counts only from a complete run: a timed-out or failed one may report an easy prefix
                res["failures"].append(f"ppl {t['name']}: exit {rc}, "
                                       + (f"{m.group(3)} of {t['scored']} tokens scored" if m else "no NLL line"))
        # agree: the reference's greedy stream teacher-forced (the reference scores its own stream too)
        stream = ref_stream if ref_stream is not None else res.get("stream")
        if stream or self.a.dry_run or self.a.build_cache:
            path = os.path.join(self.inp, "reference-stream.ids")
            write_ids(path, stream or [0])
            rc, log = self.run(self.engine(v, ["--chat", "--no-think", "--prompt-file", prep["agree"], "--force-tokens-file", path,
                                               "--max-new", str(len(stream or [0])), "--no-eos", "--max-ctx", "4096"]),
                               f"{v['name']}-agree")
            m, f = NLL_RE.search(log), FORCED_RE.search(log)
            want = len(stream or [0])
            if self.a.dry_run:
                pass
            elif self.a.build_cache:
                if rc != 0:
                    res["failures"].append(f"agree: exit {rc}")
            elif m and f and rc == 0 and int(f.group(1)) == want and int(m.group(3)) == want:
                res["agree"] = {"positions": int(f.group(1)), "disagree": int(f.group(2)),
                                "agreement": 1 - int(f.group(2)) / max(1, int(f.group(1))), "nll": float(m.group(1))}
            else:
                res["failures"].append(f"agree: exit {rc}, " + (f"{f.group(1)} of {want} positions forced, {m.group(3)} scored"
                                                                if m and f else "no teacher-forced report"))
        return res


def score(results, bars):
    ref = results[0]
    rows, bad = [], []
    ref_ppl = {p["text"]: p for p in ref.get("ppl", [])}
    for r in results:
        row = {"variant": r["variant"], "failures": list(r["failures"])}
        for p in r.get("ppl", []):
            base = ref_ppl.get(p["text"])
            row[f"ppl {p['text']}"] = p["ppl"]
            row[f"top1 {p['text']}"] = p["top1"]
            if base and r is not ref:
                ratio = p["ppl"] / base["ppl"]
                row[f"ppl ratio {p['text']}"] = ratio
                if ratio > bars["ppl_ratio_max"]:
                    row["failures"].append(f"perplexity of {p['text']} is {ratio:.4f} x the reference's (bar {bars['ppl_ratio_max']})")
        if r.get("agree"):
            row["agreement"] = r["agree"]["agreement"]
            row["nll on the reference stream"] = r["agree"]["nll"]
            if ref.get("agree"):
                row["nll delta"] = r["agree"]["nll"] - ref["agree"]["nll"]
            if r is not ref and r["agree"]["agreement"] < bars["agreement_min"]:
                row["failures"].append(f"top-1 agreement {r['agree']['agreement']:.3f} < {bars['agreement_min']}")
        if r.get("needles") is not None:
            found = sum(n["found"] for n in r["needles"])
            row["needles"] = f"{found}/{len(r['needles'])}"
            if bars.get("needles_all") and found < len(r["needles"]):
                miss = [f"{n['tokens']}@{int(n['depth'] * 100)}%" for n in r["needles"] if not n["found"]]
                row["failures"].append("needles missed: " + ", ".join(miss))
        if row["failures"]:
            bad.append(r["variant"])
        rows.append(row)
    return rows, bad


def table(rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in ("variant", "failures") and k not in cols:
                cols.append(k)
    out = ["| variant | " + " | ".join(cols) + " | verdict |", "|---|" + "---:|" * len(cols) + "---|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("–" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        out.append(f"| {r['variant']} | " + " | ".join(cells) + " | " + ("pass" if not r["failures"] else "FAIL") + " |")
    return "\n".join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--models", required=True)
    ap.add_argument("--kernels", default=os.environ.get("GAUDIUM_KERNELS"))
    ap.add_argument("--cache-dir", default=os.environ.get("GAUDIUM_RECIPE_CACHE"))
    ap.add_argument("--gaudium", default="gaudium")
    ap.add_argument("--config", default=os.path.join(HERE, "variants.json"))
    ap.add_argument("--variants", help="comma-separated variant names (default: all of the mode; the first is the reference)")
    ap.add_argument("--full", action="store_true", help="the full variants and needle lengths too")
    ap.add_argument("--ppl-tokens", type=int, default=1024, help="tokens scored per text (default 1024)")
    ap.add_argument("--gen-tokens", type=int, default=256, help="greedy tokens of the agreement prompt (default 256)")
    ap.add_argument("--out", help="output directory (default: quality-out/<UTC time>)")
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timeout", type=float, default=2400)
    a = ap.parse_args(argv)
    a.extra = extra
    if not a.kernels:
        ap.error("--kernels (or GAUDIUM_KERNELS) is needed")
    a.models = os.path.abspath(a.models)
    a.out = os.path.abspath(a.out or os.path.join("quality-out", datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    os.makedirs(a.out, exist_ok=True)
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    variants = [v for v in cfg["variants"] if a.full or not v.get("full")]
    if a.variants:
        want = a.variants.split(",")
        by = {v["name"]: v for v in cfg["variants"]}
        if any(w not in by for w in want):
            ap.error(f"unknown variant in {want}; known: {sorted(by)}")
        variants = [by[w] for w in want]
    suite = Suite(a, cfg)
    prep = suite.prepare()
    print(f"quality: {len(variants)} variant(s) of {cfg['model']}, reference {variants[0]['name']}; "
          f"{len(prep['texts'])} texts, {len(prep['needles'])} needles up to {max(n['tokens'] for n in prep['needles'])} tokens; out {a.out}")
    results, ref_stream = [], None
    for v in variants:
        print(f"\n== {v['name']}", flush=True)
        r = suite.variant(v, prep, ref_stream)
        if ref_stream is None:
            ref_stream = r.get("stream")
        results.append(r)
    if a.dry_run or a.build_cache:
        return 0 if all(not r["failures"] for r in results) else 1
    rows, bad = score(results, cfg["bars"])
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump({"model": cfg["model"], "reference": variants[0]["name"], "bars": cfg["bars"], "rows": rows,
                   "raw": [{k: v for k, v in r.items() if k != "stream"} for r in results]}, f, indent=1)
    print("\n" + table(rows))
    for r in rows:
        for f in r["failures"]:
            print(f"FAIL {r['variant']}: {f}")
    return 1 if bad else 0


def cancel_on_sigterm(*_):
    """SIGTERM to the suite cancels it like Ctrl-C, so a running engine is drained before the suite exits."""
    raise KeyboardInterrupt("SIGTERM")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancel_on_sigterm)
    sys.exit(main())
